#include <math.h>
#include <mma.h>
// Single-sequence d1-2B. The first input word is the true sequence length.
// Padding never contributes to attention or to the final answer.
#include <cuda_bf16.h>
#include "swiglu.cu"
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
        h[r * 2048 + j] = table[ids[1 + r] * 2048 + j];
}

__global__ void residual(B *h, const B *x, const B *gain) {
    int base = blockIdx.x * 2048;
    float ss = 0;
    for (int j = threadIdx.x; j < 2048; j += 256) {
        float v = x[base + j];
        ss += v * v;
    }
    float inv = rsqrtf(sum256(ss) / 2048.f + 1.e-5f);
    for (int j = threadIdx.x; j < 2048; j += 256)
        h[base + j] = float(h[base + j]) + float(x[base + j]) * inv * float(gain[j]);
}

__global__ void convolution(const B *x, const B *w, B *out) {
    int r = blockIdx.x, j = blockIdx.y * 256 + threadIdx.x;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 7; ++i) {
        int t = r + i - 6;
        if (t >= 0) {
            const B *p = x + t * 6144 + j;
            sum += float(p[0]) * float(p[4096]) * float(w[j * 7 + i]);
        }
    }
    out[r * 2048 + j] = float(x[r * 6144 + 2048 + j]) * sum;
}

// Four warps normalize and rotate four heads in place. Full attention
// rotates the first 32 pairs, sliding attention rotates all 64.
__global__ void rotate(B *x, const B *qg, const B *kg, bool sliding) {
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
            float angle = float(blockIdx.x) / powf(sliding ? 1.e4f : 1.e6f, j / 64.f);
            sincosf(angle, &s, &c);
            s = float(B(s));
            c = float(B(c));
        }
        p[j] = a * c - b * s;
        p[j + 64] = b * c + a * s;
    }
}

// Each block handles 16 queries from one head. Store only this tile of
// scores and probabilities in shared memory (at most 48 KiB at 512 tokens).
__global__ void attend(const B *x, const int *ids, bool sliding, B *out) {
    using namespace nvcuda::wmma;
    extern __shared__ __align__(32) unsigned char storage[];
    float *scores = reinterpret_cast<float *>(storage);
    int m = gridDim.x * 16, base = blockIdx.x * 16, h = blockIdx.y;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    B *prob = reinterpret_cast<B *>(scores + 16 * max(m, 64));
    const B *q = x + base * 3088 + h * 128, *k = x + 2048 + (h / 4) * 128;
    for (int key = warp * 16; key < m; key += 64) {
        fragment<accumulator, 16, 16, 16, float> dot;
        fill_fragment(dot, 0.f);
        for (int j = 0; j < 128; j += 16) {
            fragment<matrix_a, 16, 16, 16, B, row_major> a;
            fragment<matrix_b, 16, 16, 16, B, col_major> b;
            load_matrix_sync(a, q + j, 3088);
            load_matrix_sync(b, k + key * 3088 + j, 3088);
            mma_sync(dot, a, b, dot);
        }
        store_matrix_sync(scores + key, dot, m, mem_row_major);
    }
    __syncthreads();
    for (int i = warp; i < 16; i += 4) {
        int r = base + i, start = sliding ? max(0, r - 255) : 0;
        int end = sliding ? min(r + 1, ids[0]) : ids[0];
        float peak = -INFINITY;
        for (int j = lane; j < m; j += 32)
            if (j >= start && j < end)
                peak = fmaxf(peak, scores[i * m + j]);
        for (int d = 16; d; d /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
        float sum = 0;
        for (int j = lane; j < m; j += 32) {
            float v = j >= start && j < end
                          ? expf((scores[i * m + j] - peak) * 0.08838834764831845f)
                          : 0.f;
            scores[i * m + j] = v;
            sum += v;
        }
        sum = warp_sum(sum);
        for (int j = lane; j < m; j += 32)
            prob[i * m + j] = B(scores[i * m + j] / fmaxf(sum, 1.f));
    }
    __syncthreads();
    // Reuse the score tile as a row-major staging area for each warp's output.
    float *tile = scores + warp * 256;
    for (int col = warp * 16; col < 128; col += 64) {
        fragment<accumulator, 16, 16, 16, float> value;
        fill_fragment(value, 0.f);
        for (int j = 0; j < m; j += 16) {
            fragment<matrix_a, 16, 16, 16, B, row_major> a;
            fragment<matrix_b, 16, 16, 16, B, row_major> b;
            load_matrix_sync(a, prob + j, m);
            load_matrix_sync(b, k + 512 + j * 3088 + col, 3088);
            mma_sync(value, a, b, value);
        }
        store_matrix_sync(tile, value, 16, mem_row_major);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) {
            int r = base + i / 16;
            float gate = 1.f / (1.f + expf(-float(x[r * 3088 + 3072 + h])));
            out[r * 2048 + h * 128 + col + i % 16] = float(B(tile[i])) * gate;
        }
        __syncwarp();
    }
}

__global__ void readout(const B *h, const B *g, const B *table, const int *ids, float *scores) {
    const B *last = h + (ids[0] - 1) * 2048;
    const B *w = table + ids[513 + blockIdx.x] * 2048;
    float ss = 0;
    for (int j = threadIdx.x; j < 2048; j += 256)
        ss += float(last[j]) * float(last[j]);
    float inv = rsqrtf(sum256(ss) / 2048.f + 1.e-5f);
    float dot = 0;
    for (int j = threadIdx.x; j < 2048; j += 256)
        dot += float(B(float(last[j]) * inv * float(g[j]))) * float(w[j]);
    __syncthreads();
    dot = sum256(dot);
    if (!threadIdx.x)
        scores[blockIdx.x] = float(B(dot));
}

extern "C" {
void text_embed(int m, const int *ids, const B *table, B *h, cudaStream_t s) {
    embed<<<m, 256, 0, s>>>(ids, table, h);
}
void text_residual(int m, B *h, const B *x, const B *gain, cudaStream_t s) {
    residual<<<m, 256, 0, s>>>(h, x, gain);
}
void text_conv(int m, const B *x, const B *w, B *out, cudaStream_t s) {
    convolution<<<dim3(m, 8), 256, 0, s>>>(x, w, out);
}
void text_attention(int m, B *x, const B *qg, const B *kg, const int *ids, int sliding, B *out,
                    cudaStream_t s) {
    rotate<<<dim3(m, 5), 128, 0, s>>>(x, qg, kg, sliding);
    attend<<<dim3(m / 16, 16), 128, 16 * (4 * max(m, 64) + 2 * m), s>>>(x, ids, sliding, out);
}
void text_swiglu(int m, const unsigned *x, unsigned short *q, float *scales, cudaStream_t s) {
    swiglu<<<m, 256, 0, s>>>(x, q, scales);
}
void text_readout(int n, const B *h, const B *g, const B *table, const int *ids, float *out,
                  cudaStream_t s) {
    readout<<<n, 256, 0, s>>>(h, g, table, ids, out);
}
}
