#include <math.h>
#include <mma.h>
// Input layout: readout count, (token, sequence start, end, question) per row,
// then (answer row, vocabulary id) per logit. Question zero is shared state.
#include <cuda_bf16.h>
#include <type_traits>
using B = __nv_bfloat16;

__device__ float warp_sum(float x) {
    for (int i = 16; i; i /= 2)
        x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}

__device__ float sum256(float x) {
    __shared__ float partial[8];
    int t = threadIdx.x;
    x = warp_sum(x);
    if (!(t & 31))
        partial[t / 32] = x;
    __syncthreads();
    return warp_sum((t & 31) < 8 ? partial[t & 31] : 0.f);
}

__global__ void embed(const int *ids, const B *table, B *h) {
    int r = blockIdx.x;
    for (int j = threadIdx.x; j < 2048; j += 256)
        h[r * 2048 + j] = table[ids[1 + 4 * r] * 2048 + j];
}

// Four or eight BF16 values through one 8- or 16-byte access: the scalar loops reached about a quarter of the
// Orin's memory bandwidth.
template <int N>
__device__ __forceinline__ void load_bf16(const B *p, float *v) {
    using V = std::conditional_t<N == 8, uint4, uint2>;
    V u = *reinterpret_cast<const V *>(p);
    auto h = reinterpret_cast<const __nv_bfloat162 *>(&u);
#pragma unroll
    for (int i = 0; i < N / 2; ++i) {
        float2 f = __bfloat1622float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
    }
}
template <int N>
__device__ __forceinline__ void store_bf16(B *p, const float *v) {
    using V = std::conditional_t<N == 8, uint4, uint2>;
    V u;
    auto h = reinterpret_cast<__nv_bfloat162 *>(&u);
#pragma unroll
    for (int i = 0; i < N / 2; ++i)
        h[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
    *reinterpret_cast<V *>(p) = u;
}

__global__ void residual(B *h, const B *x, const B *gain) {
    int base = blockIdx.x * 2048 + threadIdx.x * 8;
    float v[8], a[8], g[8], ss = 0;
    load_bf16<8>(x + base, v);
#pragma unroll
    for (int i = 0; i < 8; ++i)
        ss += v[i] * v[i];
    float inv = rsqrtf(sum256(ss) / 2048.f + 1.e-5f);
    load_bf16<8>(h + base, a);
    load_bf16<8>(gain + threadIdx.x * 8, g);
#pragma unroll
    for (int i = 0; i < 8; ++i)
        a[i] += v[i] * inv * g[i];
    store_bf16<8>(h + base, a);
}

__global__ void convolution(const B *x, const B *w, const int *ids, int start, B *out) {
    int r = blockIdx.x, j = blockIdx.y * 256 + threadIdx.x;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 7; ++i) {
        int t = r + i - 6;
        if (t >= 0 && start + t >= ids[1 + 4 * (start + r) + 1]) {
            const B *p = x + t * 6144 + j;
            sum += float(p[0]) * float(p[4096]) * float(w[j * 7 + i]);
        }
    }
    out[r * 2048 + j] = float(x[r * 6144 + 2048 + j]) * sum;
}

// Four warps normalize and rotate four heads in place. Full attention
// rotates the first 32 pairs, sliding attention rotates all 64.
__global__ void rotate(B *x, const B *qg, const B *kg, const int *ids, bool sliding) {
    int head = blockIdx.y * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    B *p = x + blockIdx.x * 3088 + head * 128;
    const B *g = head < 16 ? qg : kg;
    float ss = 0;
    for (int j = lane; j < 128; j += 32)
        ss += float(p[j]) * float(p[j]);
    float inv = rsqrtf(warp_sum(ss) / 128.f + 1.e-5f);
    for (int j = lane; j < 64; j += 32) {
        float a = float(p[j]) * inv * float(g[j]), b = float(p[j + 64]) * inv * float(g[j + 64]);
        float c = 1, s = 0;
        if (sliding || j < 32) {
            float angle = float(blockIdx.x - ids[1 + 4 * blockIdx.x + 1]) /
                          powf(sliding ? 1.e4f : 1.e6f, j / 64.f);
            sincosf(angle, &s, &c);
            s = float(B(s));
            c = float(B(c));
        }
        p[j] = a * c - b * s;
        p[j + 64] = b * c + a * s;
    }
}

// Each query tile streams keys in chunks of at most 256. Keep a running
// maximum, denominator and weighted values across chunks.
template <bool Vision = false>
__global__ void attend(const B *x, const int *ids, bool sliding, B *out, int valid = 0, int start = 0) {
    constexpr int dim = Vision ? 64 : 128, stride = Vision ? 2048 : 3088;
    using namespace nvcuda::wmma;
    extern __shared__ __align__(32) unsigned char storage[];
    __shared__ float peak[16], sum[16], rescale[16];
    float *scores = reinterpret_cast<float *>(storage);
    int m = start + gridDim.x * 16, width = min(m, 256), base = start + blockIdx.x * 16, h = blockIdx.y;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    B *prob = reinterpret_cast<B *>(scores + 16 * max(width, 64));
    const B *q = x + base * stride + h * dim, *k = x + 16 * dim + (h / (Vision ? 2 : 4)) * dim;
    float acc[dim / 64][8] = {};
    if (threadIdx.x < 16) {
        peak[threadIdx.x] = -INFINITY;
        sum[threadIdx.x] = 0;
    }
    int first = Vision ? 0 : ids[1 + 4 * base + 1],
        last = Vision ? valid : ids[1 + 4 * (base + 15) + 2];
    if (sliding) {
        first = max(first, base - 255);
        last = min(last, base + 16);
    }
    // Keep the original softmax chunks and lane assignments. Trim only keys
    // masked for all 16 queries, in whole WMMA tiles (32 keys on the left).
    for (int chunk = first / width * width; chunk < last; chunk += width) {
        int offset = Vision ? chunk : max(chunk, first / 32 * 32);
        int end = Vision ? m : (last + 15) / 16 * 16;
        int span = min(chunk + width, end) - offset;
        for (int key = warp * 16; key < span; key += 64) {
            fragment<accumulator, 16, 16, 16, float> dot;
            fill_fragment(dot, 0.f);
            for (int j = 0; j < dim; j += 16) {
                fragment<matrix_a, 16, 16, 16, B, row_major> a;
                fragment<matrix_b, 16, 16, 16, B, col_major> b;
                load_matrix_sync(a, q + j, stride);
                load_matrix_sync(b, k + (offset + key) * stride + j, stride);
                mma_sync(dot, a, b, dot);
            }
            store_matrix_sync(scores + key, dot, width, mem_row_major);
        }
        __syncthreads();
        for (int i = warp; i < 16; i += 4) {
            int r = base + i;
            const int *meta = Vision ? nullptr : ids + 1 + 4 * r;
            float high = peak[i];
            for (int j = lane; j < span; j += 32) {
                int key = offset + j, other = Vision ? 0 : ids[1 + 4 * key + 3];
                bool visible = Vision ? key < valid
                                      : key >= meta[1] && key < meta[2] &&
                                            (sliding ? key <= r && key > r - 256
                                                     : !meta[3] || !other || meta[3] == other);
                float v = visible ? scores[i * width + j] * (Vision ? 0.125f : 0.08838834764831845f)
                                  : -INFINITY;
                scores[i * width + j] = v;
                high = fmaxf(high, v);
            }
            for (int d = 16; d; d /= 2)
                high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, d));
            float factor = high == peak[i] ? 1.f : expf(peak[i] - high), mass = 0;
            for (int j = lane; j < span; j += 32) {
                float v = high == -INFINITY ? 0.f : expf(scores[i * width + j] - high);
                prob[i * width + j] = B(v);
                mass += v;
            }
            mass = warp_sum(mass);
            __syncwarp();
            if (!lane) {
                rescale[i] = factor;
                sum[i] = sum[i] * factor + mass;
                peak[i] = high;
            }
        }
        __syncthreads();
        float *tile = scores + warp * 256;
        for (int part = 0; part < dim / 64; ++part) {
            int col = warp * 16 + part * 64;
            fragment<accumulator, 16, 16, 16, float> value;
            fill_fragment(value, 0.f);
            for (int j = 0; j < span; j += 16) {
                fragment<matrix_a, 16, 16, 16, B, row_major> a;
                fragment<matrix_b, 16, 16, 16, B, row_major> b;
                load_matrix_sync(a, prob + j, width);
                load_matrix_sync(b, k + 512 + (offset + j) * stride + col, stride);
                mma_sync(value, a, b, value);
            }
            store_matrix_sync(tile, value, 16, mem_row_major);
            __syncwarp();
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int i = lane + 32 * j;
                acc[part][j] = acc[part][j] * rescale[i / 16] + tile[i];
            }
            __syncwarp();
        }
        __syncthreads();
    }
    for (int part = 0; part < dim / 64; ++part)
        for (int j = 0; j < 8; ++j) {
            int i = lane + 32 * j, r = base + i / 16;
            float gate = Vision ? 1.f : 1.f / (1.f + expf(-float(x[r * stride + 3072 + h])));
            if (!Vision || r < valid)
                out[(r - start) * (16 * dim) + h * dim + warp * 16 + part * 64 + i % 16] =
                    float(B(acc[part][j] / sum[i / 16])) * gate;
        }
}

__global__ void readout(int m, const B *h, const B *g, const B *table, const int *ids,
                        float *scores) {
    for (int slot = blockIdx.x; slot < ids[0]; slot += gridDim.x) {
        const int *pair = ids + 1 + 4 * m + 2 * slot;
        const B *last = h + pair[0] * 2048;
        // Negative targets select a hidden state for span extraction.
        bool pointer = pair[1] < 0;
        const B *w = pointer ? h + (-1 - pair[1]) * 2048 : table + pair[1] * 2048;
        float ss = 0, ws = 0;
        for (int j = threadIdx.x; j < 2048; j += 256) {
            ss += float(last[j]) * float(last[j]);
            if (pointer)
                ws += float(w[j]) * float(w[j]);
        }
        float inv = rsqrtf(sum256(ss) / 2048.f + 1.e-5f);
        __syncthreads();
        float winv = pointer ? rsqrtf(sum256(ws) / 2048.f + 1.e-5f) : 1.f;
        float dot = 0;
        for (int j = threadIdx.x; j < 2048; j += 256) {
            float key = pointer ? float(B(float(w[j]) * winv * float(g[j]))) : float(w[j]);
            dot += float(B(float(last[j]) * inv * float(g[j]))) * key;
        }
        __syncthreads();
        dot = sum256(dot);
        if (!threadIdx.x)
            scores[slot] = pointer ? dot * 0.02209708691207961f : float(B(dot));
        __syncthreads();
    }
}

__global__ void rms_bf16(const B *x, const B *gain, B *out) {
    int base = blockIdx.x * 2048;
    float ss = 0;
    for (int j = threadIdx.x; j < 2048; j += 256) {
        float v = x[base + j];
        ss += v * v;
    }
    float inv = rsqrtf(sum256(ss) / 2048.f + 1.e-5f);
    for (int j = threadIdx.x; j < 2048; j += 256)
        out[base + j] = B(float(x[base + j]) * inv * float(gain[j]));
}

__global__ void gate_bf16(const B *x, B *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int j = i + (i / 7680) * 7680;
    float gate = x[j];
    out[i] = B((gate / (1.f + expf(-gate))) * float(x[j + 7680]));
}

extern "C" {
int text_device(int *sm) {
    int device;
    cudaDeviceProp prop;
    cudaError_t rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return rc;
    rc = cudaGetDeviceProperties(&prop, device);
    if (rc == cudaSuccess) *sm = prop.major * 10 + prop.minor;
    return rc;
}
void text_rms_bf16(int m, const B *x, const B *gain, B *out, cudaStream_t s) {
    rms_bf16<<<m, 256, 0, s>>>(x, gain, out);
}
void text_gate_bf16(int m, const B *x, B *out, cudaStream_t s) {
    gate_bf16<<<m * 30, 256, 0, s>>>(x, out);
}
void text_embed(int m, const int *ids, const B *table, B *h, cudaStream_t s) {
    embed<<<m, 256, 0, s>>>(ids, table, h);
}
void text_residual(int m, B *h, const B *x, const B *gain, cudaStream_t s) {
    residual<<<m, 256, 0, s>>>(h, x, gain);
}
void text_conv(int m, const B *x, const B *w, const int *ids, int start, B *out, cudaStream_t s) {
    convolution<<<dim3(m, 8), 256, 0, s>>>(x, w, ids, start, out);
}
void text_attention(int m, B *x, const B *qg, const B *kg, const int *ids, int sliding, int start, B *out,
                    cudaStream_t s) {
    rotate<<<dim3(m, 5), 128, 0, s>>>(x, qg, kg, ids, sliding);
    attend<false><<<dim3((m - start) / 16, 16), 128, 16 * (4 * max(min(m, 256), 64) + 2 * min(m, 256)), s>>>(
        x, ids, sliding, out, 0, start);
}
void text_readout(int n, const B *h, const B *g, const B *table, const int *ids, float *out,
                  cudaStream_t s) {
    readout<<<64, 256, 0, s>>>(n, h, g, table, ids, out);
}
}

#include "vision.cu"

// Portable W8A8. One symmetric scale per token and per output channel.
// The MLP down projection consumes SwiGLU directly.
template<bool Gate>
__global__ void int8_rows(const B *x, const B *gain, signed char *q, float *scales) {
    // Eight values per access; a thread takes every 256th group of eight.
    constexpr int width = Gate ? 7680 : 2048, groups = (width / 8 + 255) / 256;
    int r = blockIdx.x, t = threadIdx.x;
    x += r * (Gate ? 2 * width : width);
    float values[groups][8] = {}, ss = 0;
#pragma unroll
    for (int i = 0; i < groups; ++i) {
        int j = (t + 256 * i) * 8;
        if (j >= width) continue;
        load_bf16<8>(x + j, values[i]);
        float up[8];
        if (Gate) load_bf16<8>(x + j + width, up);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float v = values[i][e];
            // BF16 where the model rounds (SwiGLU, then RMSNorm below): on the Orin's boxes this matched the
            // checkpoint's presence answers where FP32 here changed one in 52.
            if (Gate)
                v = float(B(float(B(v / (1.f + expf(-v)))) * up[e]));
            values[i][e] = v;
            if (gain) ss += v * v;
        }
    }
    float inv = gain ? rsqrtf(sum256(ss) / width + 1.e-5f) : 1.f;
    float peak = 0;
#pragma unroll
    for (int i = 0; i < groups; ++i) {
        int j = (t + 256 * i) * 8;
        if (j >= width) continue;
        float g[8];
        if (gain) load_bf16<8>(gain + j, g);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (gain) values[i][e] = float(B(float(B(values[i][e] * inv)) * g[e]));
            peak = fmaxf(peak, fabsf(values[i][e]));
        }
    }
    __shared__ unsigned maxima[8];
    unsigned m = __reduce_max_sync(0xffffffff, __float_as_uint(peak));
    if (!(t & 31)) maxima[t / 32] = m;
    __syncthreads();
    m = __reduce_max_sync(0xffffffff, (t & 31) < 8 ? maxima[t & 31] : 0u);
    float scale = fmaxf(__uint_as_float(m), 1.e-12f) / 127.f;
    if (!t) scales[r] = scale;
#pragma unroll
    for (int i = 0; i < groups; ++i) {
        int j = (t + 256 * i) * 8;
        if (j >= width) continue;
        unsigned word[2] = {};
#pragma unroll
        for (int e = 0; e < 8; ++e)
            word[e / 4] |= unsigned(__float2int_rn(values[i][e] / scale) & 0xff) << 8 * (e % 4);
        *reinterpret_cast<uint2 *>(q + r * width + j) = make_uint2(word[0], word[1]);
    }
}

extern "C" void text_int8(int m, const B *x, const B *gain, bool gate, signed char *q,
                           float *scales, cudaStream_t s) {
    if (gate) int8_rows<true><<<m, 256, 0, s>>>(x, nullptr, q, scales);
    else int8_rows<false><<<m, 256, 0, s>>>(x, gain, q, scales);
}
// project_int8, the INT8 projection itself, is in int8.cu.
