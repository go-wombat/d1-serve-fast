#include <algorithm>
#include <math.h>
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

// A thread takes eight channels: their 56 weights are contiguous, and each tap reads eight values at once.
__global__ void convolution(const B *x, const B *w, const int *ids, int start, B *out) {
    int r = blockIdx.x, j = threadIdx.x * 8, first = ids[1 + 4 * (start + r) + 1];
    float taps[56], sum[8] = {};
    for (int i = 0; i < 7; ++i)
        load_bf16<8>(w + j * 7 + 8 * i, taps + 8 * i);
#pragma unroll
    for (int i = 0; i < 7; ++i) {
        int t = r + i - 6;
        if (t >= 0 && start + t >= first) {
            float a[8], b[8];
            load_bf16<8>(x + t * 6144 + j, a);
            load_bf16<8>(x + t * 6144 + 4096 + j, b);
            for (int c = 0; c < 8; ++c)
                sum[c] += a[c] * b[c] * taps[c * 7 + i];
        }
    }
    float gate[8];
    load_bf16<8>(x + r * 6144 + 2048 + j, gate);
    for (int c = 0; c < 8; ++c)
        sum[c] = gate[c] * sum[c];
    store_bf16<8>(out + r * 2048 + j, sum);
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

// One m16n8k16 BF16 tensor-core product with FP32 sums, and a BF16 pair packed for its operands.
__device__ __forceinline__ void mma16816(float *c, const unsigned *a, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned bf16x2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<unsigned *>(&v);
}

// ldmatrix: four 8x8 BF16 matrices from shared memory into m16n8k16 fragments, as stored or transposed;
// and an asynchronous 16-byte copy from global to shared memory, zero-filled when invalid.
__device__ __forceinline__ void ldsm4(unsigned *r, const B *p) {
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm4t(unsigned *r, const B *p) {
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void copy16(B *dst, const B *src, bool valid) {
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src),
                 "r"(valid ? 16 : 0));
}

// XOR the 16-byte column with the low row bits so ldmatrix reads distinct banks.
__device__ __forceinline__ int kv_index(int row, int col) {
    return row * 128 + (col ^ ((row & 7) * 8));
}

// FlashAttention-2 for the language layers on BF16 tensor cores, with head size 128 and 16 query
// heads over 4 key/value heads. A query sees the keys of its sequence; in sliding layers only itself
// and the 255 before it, in full layers all but other questions' rows. The sigmoid gate scales the
// output.
__global__ void __launch_bounds__(128)
    text_flash(const B *x, const int *ids, bool sliding, B *out, int m, int start) {
    constexpr int T = 64;
    __shared__ __align__(16) B ks[T * 128], vs[T * 128];
    int h = blockIdx.y, kv = h / 4, warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4,
        t = lane % 4;
    int base = start + blockIdx.x * 64, row[2] = {base + warp * 16 + g, base + warp * 16 + g + 8};
    const unsigned *words = reinterpret_cast<const unsigned *>(x);
    unsigned q[8][4]; // the warp's 16 queries as the A operand, one register set per 16 of the 128
                      // dimensions
    int first[2], end[2], group[2];
    for (int i = 0; i < 2; ++i) {
        bool valid = row[i] < m;
        first[i] = valid ? ids[1 + 4 * row[i] + 1] : 0;
        end[i] = valid ? ids[1 + 4 * row[i] + 2] : 0;
        group[i] = valid ? ids[1 + 4 * row[i] + 3] : 0;
    }
    for (int j = 0; j < 8; ++j) {
        int col = h * 128 + 16 * j + 2 * t;
        for (int i = 0; i < 2; ++i) {
            q[j][i] = row[i] < m ? words[(row[i] * 3088 + col) / 2] : 0;
            q[j][i + 2] = row[i] < m ? words[(row[i] * 3088 + col + 8) / 2] : 0;
        }
    }
    // Packed sequences are contiguous. Only the first and last row determine the tile bounds.
    int from = ids[1 + 4 * base + 1], to = ids[1 + 4 * min(base + 63, m - 1) + 2];
    if (sliding) {
        from = max(from, base - 255);
        to = min(to, base + 64);
    }
    float o[16][4] = {}, peak[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    const float scale = 0.08838834764831845f * 1.4426950408889634f; // 1 / sqrt(128), for exp2
    // Stage V while computing QK, then stage the next K during softmax and PV.
    auto load = [&](B *tile, int key0, int col) {
        for (int i = threadIdx.x; i < T * 16; i += 128) {
            int r = i / 16, c = i % 16 * 8, key = key0 + r;
            copy16(tile + kv_index(r, c), x + min(key, to - 1) * 3088 + col + kv * 128 + c, key < to);
        }
        asm volatile("cp.async.commit_group;");
    };
    load(ks, from, 2048);
    for (int key0 = from; key0 < to; key0 += T) {
        // Finish reading the previous V before replacing it.
        __syncthreads();
        load(vs, key0, 2560);
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        float s[8][4] =
            {}; // scores for keys 8b..8b+7: rows g (0, 1) and g + 8 (2, 3), keys 2t and 2t + 1
        for (int b = 0; b < 8; ++b)
            for (int j = 0; j < 8; j += 2) {
                unsigned k[4]; // keys 8b..8b+7: dimensions 16j.., 16j+8.., 16(j+1).., 16(j+1)+8..
                ldsm4(k, ks + kv_index(8 * b + lane % 8, 16 * (j + lane / 16) + 8 * (lane / 8 % 2)));
                mma16816(s[b], q[j], k[0], k[1]);
                mma16816(s[b], q[j + 1], k[2], k[3]);
            }
        __syncthreads();
        if (key0 + T < to)
            load(ks, key0 + T, 2048);
        else
            asm volatile("cp.async.commit_group;");
        float high[2] = {peak[0], peak[1]};
        // Shared state sees every key in its sequence, including question rows.
        bool dense = !sliding && first[0] <= key0 && key0 + T <= end[0] && first[1] == first[0] &&
                     end[1] == end[0] && !group[0] && !group[1];
        if (!dense) {
            for (int b = 0; b < 8; ++b)
                for (int e = 0; e < 4; ++e) {
                    int i = e / 2, r = row[i], local = 8 * b + 2 * t + (e & 1), key = key0 + local;
                    int other = !sliding && group[i] && key < to ? ids[1 + 4 * key + 3] : 0;
                    if (key >= to || key < first[i] || key >= end[i] ||
                        (sliding ? key > r || key <= r - 256 : group[i] && other && group[i] != other))
                        s[b][e] = -INFINITY;
                }
        }
        for (int b = 0; b < 8; ++b)
            for (int e = 0; e < 4; ++e) {
                s[b][e] *= scale;
                high[e / 2] = fmaxf(high[e / 2], s[b][e]);
            }
        float factor[2];
        for (int r = 0; r < 2; ++r) {
            high[r] = fmaxf(high[r], __shfl_xor_sync(0xffffffff, high[r], 1));
            high[r] = fmaxf(high[r], __shfl_xor_sync(0xffffffff, high[r], 2));
            if (high[r] == -INFINITY)
                high[r] = 0; // nothing visible yet: zero weights, not NaN
            factor[r] = exp2f(peak[r] - high[r]);
            peak[r] = high[r];
            sum[r] *= factor[r];
        }
        unsigned p[4][4]; // probabilities as the A operand over keys 16j..16j+15
        for (int b = 0; b < 8; ++b) {
            float v0 = exp2f(s[b][0] - high[0]), v1 = exp2f(s[b][1] - high[0]);
            float v2 = exp2f(s[b][2] - high[1]), v3 = exp2f(s[b][3] - high[1]);
            sum[0] += v0 + v1;
            sum[1] += v2 + v3;
            p[b / 2][b % 2 * 2] = bf16x2(v0, v1);
            p[b / 2][b % 2 * 2 + 1] = bf16x2(v2, v3);
        }
        for (int d = 0; d < 16; ++d) {
            o[d][0] *= factor[0];
            o[d][1] *= factor[0];
            o[d][2] *= factor[1];
            o[d][3] *= factor[1];
        }
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        for (int d = 0; d < 16; d += 2)
            for (int j = 0; j < 4; ++j) {
                unsigned v[4]; // keys 16j.. and 16j+8.. for dimensions 8d.. and 8(d+1)..
                ldsm4t(v, vs + kv_index(16 * j + 8 * (lane / 8 % 2) + lane % 8, 8 * (d + lane / 16)));
                mma16816(o[d], p[j], v[0], v[1]);
                mma16816(o[d + 1], p[j], v[2], v[3]);
            }
    }
    for (int i = 0; i < 2; ++i) {
        sum[i] += __shfl_xor_sync(0xffffffff, sum[i], 1);
        sum[i] += __shfl_xor_sync(0xffffffff, sum[i], 2);
        if (row[i] >= m)
            continue;
        float gate = 1.f / (1.f + expf(-float(x[row[i] * 3088 + 3072 + h])));
        float total = sum[i] > 0 ? sum[i] : 1.f; // rows that see no key stay zero
        for (int d = 0; d < 16; ++d) {
            int col = h * 128 + 8 * d + 2 * t;
            *reinterpret_cast<__nv_bfloat162 *>(out + (row[i] - start) * 2048 + col) =
                __floats2bfloat162_rn(float(B(o[d][2 * i] / total)) * gate,
                                      float(B(o[d][2 * i + 1] / total)) * gate);
        }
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

#ifdef D1_FROST
#include "attention.cuh"
#else
extern "C" void *attention_open(cudaStream_t) { return nullptr; }
extern "C" void attention_close(void *) {}
#endif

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
// Keep short-lived activations in L2 while the larger FP8 weights stream through.
int text_cache_workspace(cudaStream_t stream, int device, void *base, size_t bytes) {
    int limit;
    auto rc = cudaDeviceGetAttribute(&limit, cudaDevAttrMaxPersistingL2CacheSize, device);
    if (rc != cudaSuccess || !limit) return rc;
    cudaStreamAttrValue attr{};
    if (bytes) {
        attr.accessPolicyWindow.base_ptr = base;
        attr.accessPolicyWindow.num_bytes = bytes;
        attr.accessPolicyWindow.hitRatio = 1.f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    } else {
        rc = cudaCtxResetPersistingL2Cache();
        if (rc != cudaSuccess) return rc;
    }
    rc = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, std::min(bytes, size_t(limit)));
    if (rc != cudaSuccess) return rc;
    return cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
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
    convolution<<<m, 256, 0, s>>>(x, w, ids, start, out);
}
void text_attention(int m, B *x, const B *qg, const B *kg, const int *ids, int sliding, int start, B *out,
                    cudaStream_t s, void *attention, int n, int shared) {
    rotate<<<dim3(m, 5), 128, 0, s>>>(x, qg, kg, ids, sliding);
#ifdef D1_FROST
    if (shared && !sliding && !start) {
        attention_dense<false>(attention, n, shared, x, out, s);
        start = shared;
        if (start == m) return;
        out += start * 2048;
    }
#endif
    text_flash<<<dim3((m - start + 63) / 64, 16), 128, 0, s>>>(x, ids, sliding, out, m, start);
}
void text_readout(int n, const B *h, const B *g, const B *table, const int *ids, float *out,
                  cudaStream_t s) {
    readout<<<64, 256, 0, s>>>(n, h, g, table, ids, out);
}
}

#include "audio.cu"
#include "vision.cu"

// Portable W8A8. One symmetric scale per token and per output channel.
// The MLP down projection consumes SwiGLU directly.
template<bool Gate>
__global__ void int8_rows(const B *x, const B *gain, signed char *q, float *scales) {
    // Eight values per access; a thread takes every 256th group of eight. All of a row's loads are issued before
    // any arithmetic, which keeps enough memory requests in flight.
    constexpr int width = Gate ? 7680 : 2048, groups = (width / 8 + 255) / 256;
    int r = blockIdx.x, t = threadIdx.x;
    x += r * (Gate ? 2 * width : width);
    uint4 raw[groups], up[Gate ? groups : 1];
#pragma unroll
    for (int i = 0; i < groups; ++i) {
        int j = (t + 256 * i) * 8;
        if (j < width) {
            raw[i] = *reinterpret_cast<const uint4 *>(x + j);
            if (Gate) up[i] = *reinterpret_cast<const uint4 *>(x + j + width);
        }
    }
    float values[groups][8] = {}, ss = 0;
#pragma unroll
    for (int i = 0; i < groups; ++i) {
        if ((t + 256 * i) * 8 >= width) continue;
        load_bf16<8>(reinterpret_cast<const B *>(&raw[i]), values[i]);
        float u[8];
        if (Gate) load_bf16<8>(reinterpret_cast<const B *>(&up[i]), u);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float v = values[i][e];
            // BF16 where the model rounds (SwiGLU, then RMSNorm below): on the Orin's boxes this matched the
            // checkpoint's presence answers where FP32 here changed one in 52.
            if (Gate)
                v = float(B(float(B(v / (1.f + expf(-v)))) * u[e]));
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

// Coalesced reads of pinned projection weights. On SM120 short batches leave
// enough SM capacity to fetch the next block faster than the copy engine.
static __global__ void fetch_weights(const uint4* __restrict__ host, uint4* __restrict__ gpu, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        gpu[i] = host[i];
}

extern "C" int d1_fetch_weights(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    if (bytes % sizeof(uint4)) return cudaErrorInvalidValue;
    fetch_weights<<<32, 256, 0, stream>>>(static_cast<const uint4*>(src), static_cast<uint4*>(dst), bytes / sizeof(uint4));
    return cudaGetLastError();
}
