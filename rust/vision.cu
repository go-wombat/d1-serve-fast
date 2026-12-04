// Included by text.cu to share block reductions.
#include <cublas_v2.h>

__device__ int patch_row(int y, int x, int w) {
    return ((y / 2) * (w / 2) + x / 2) * 4 + 2 * (y % 2) + x % 2;
}
__global__ void patchify(const unsigned char *rgb, B *out, int w, int second) {
    int r = blockIdx.x, i = threadIdx.x;
    int y = (r / 4 / (w / 2) * 2 + r / 2 % 2) * 16 + i / 16;
    int x = (r / 4 % (w / 2) * 2 + r % 2) * 16 + i % 16;
    for (int c = 0; c < 3; c++) {
        int pixel = (y * w * 16 + x) * 3 + c;
        int dst = r * 1536 + c * 512 + i;
        out[dst] = B((float(rgb[pixel]) - 127.5f) / 127.5f);
        out[dst + 256] = B((float(rgb[pixel + second]) - 127.5f) / 127.5f);
    }
}
__global__ void vision_norm(const B *x, const B *gain, const B *bias, B *out) {
    int base = blockIdx.x * 1024, t = threadIdx.x;
    float mean = 0, ss = 0;
    if (bias) {
        for (int i = t; i < 1024; i += 256)
            mean += float(x[base + i]);
        mean = sum256(mean) / 1024.f;
        __syncthreads();
    }
    for (int i = t; i < 1024; i += 256) {
        float v = float(x[base + i]) - mean;
        ss += v * v;
    }
    float inv = rsqrtf(sum256(ss) / 1024.f + (bias ? 1e-6f : 1e-5f));
    for (int i = t; i < 1024; i += 256) {
        float v = (float(x[base + i]) - mean) * inv;
        out[base + i] =
            bias ? B(v * float(gain[i]) + float(bias[i])) : B(float(B(v)) * float(gain[i]));
    }
}
__global__ void vision_conv(const B *x, const B *weight, B *out, int h, int w) {
    int r = blockIdx.x, y = r / 4 / (w / 2) * 2 + r / 2 % 2, col = r / 4 % (w / 2) * 2 + r % 2;
    for (int i = threadIdx.x; i < 1024; i += 256) {
        float sum = 0;
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                if (y + dy < 0 || y + dy >= h || col + dx < 0 || col + dx >= w)
                    continue;
                const B *p = x + 3072 * patch_row(y + dy, col + dx, w) + i;
                sum += float(B(float(p[0]) * float(p[2048]))) *
                       float(weight[i * 9 + (dy + 1) * 3 + dx + 1]);
            }
        out[r * 1024 + i] = B(float(B(sum)) * float(x[r * 3072 + 1024 + i]));
    }
}
__global__ void vision_rotate(B *qkv, const B *qg, const B *kg, int w) {
    int r = blockIdx.x, head = threadIdx.x / 32 + blockIdx.y * 8, i = threadIdx.x % 32;
    B *p = qkv + r * 2048 + head * 64 + i;
    const B *g = (head < 16 ? qg : kg) + i;
    float a = p[0], b = p[32], inv = rsqrtf(warp_sum(a * a + b * b) / 64.f + 1e-5f);
    a = float(B(float(B(a * inv)) * float(g[0])));
    b = float(B(float(B(b * inv)) * float(g[32])));
    int pos = i < 16 ? r / 4 / (w / 2) * 2 + r / 2 % 2 : r / 4 % (w / 2) * 2 + r % 2;
    float sn, cs;
    sincosf(pos * powf(1e6f, -float(i % 16) / 16.f), &sn, &cs);
    p[0] = B(a * cs - b * sn);
    p[32] = B(b * cs + a * sn);
}
__global__ void vision_gate(B *gate, const B *up) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float v = gate[i];
    gate[i] = B(float(B(v / (1.f + expf(-v)))) * float(up[i]));
}
__global__ void vision_bias(B *x, const B *bias, int width, bool gelu) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float v = float(B(float(x[i]) + float(bias[i % width])));
    x[i] = gelu ? B(.5f * v * (1.f + erff(v * .7071067811865475f))) : B(v);
}

// Each query tile streams keys in chunks of at most 256. Keep a running
// maximum, denominator and weighted values across chunks.
__global__ void vision_attend(const B *x, B *out, int valid) {
    constexpr int dim = 64, stride = 2048;
    using namespace nvcuda::wmma;
    extern __shared__ __align__(32) unsigned char storage[];
    __shared__ float peak[16], sum[16], rescale[16];
    float *scores = reinterpret_cast<float *>(storage);
    int m = gridDim.x * 16, width = min(m, 256), base = blockIdx.x * 16, h = blockIdx.y;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    B *prob = reinterpret_cast<B *>(scores + 16 * max(width, 64));
    const B *q = x + base * stride + h * dim, *k = x + 16 * dim + (h / 2) * dim;
    float acc[8] = {};
    if (threadIdx.x < 16) {
        peak[threadIdx.x] = -INFINITY;
        sum[threadIdx.x] = 0;
    }
    for (int offset = 0; offset < valid; offset += width) {
        int span = min(width, m - offset);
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
            float high = peak[i];
            for (int j = lane; j < span; j += 32) {
                float v = offset + j < valid ? scores[i * width + j] * 0.125f : -INFINITY;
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
        int col = warp * 16;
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
            acc[j] = acc[j] * rescale[i / 16] + tile[i];
        }
        __syncthreads();
    }
    for (int j = 0; j < 8; ++j) {
        int i = lane + 32 * j, r = base + i / 16;
        if (r < valid)
            out[r * 1024 + h * dim + warp * 16 + i % 16] = B(acc[j] / sum[i / 16]);
    }
}

extern "C" {
int blas_open(cublasHandle_t *handle, cudaStream_t s) {
    auto rc = cublasCreate(handle);
    return rc == CUBLAS_STATUS_SUCCESS ? cublasSetStream(*handle, s) : rc;
}
void blas_close(cublasHandle_t handle) { cublasDestroy(handle); }
int blas_mm(cublasHandle_t handle, int m, int n, int k, const B *x, const B *w, B *out,
              int stride, bool add) {
    float alpha = 1, beta = add ? 1 : 0;
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, w, CUDA_R_16BF, k, x,
                        CUDA_R_16BF, k, &beta, out, CUDA_R_16BF, stride, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT);
}
void vision_input(int n, int w, const unsigned char *rgb, int second, B *out, cudaStream_t s) {
    patchify<<<n, 256, 0, s>>>(rgb, out, w, second);
}
void vision_normalize(int n, const B *x, const B *g, const B *b, B *out, cudaStream_t s) {
    vision_norm<<<n, 256, 0, s>>>(x, g, b, out);
}
void vision_spatial(int h, int w, const B *x, const B *g, B *out, cudaStream_t s) {
    vision_conv<<<h * w, 256, 0, s>>>(x, g, out, h, w);
}
void vision_attention(int n, int w, B *x, const B *qg, const B *kg, B *out, cudaStream_t s) {
    int m = (n + 15) / 16 * 16;
    if (n < m)
        cudaMemsetAsync(x + n * 2048, 0, (m - n) * 2048 * sizeof(B), s);
    vision_rotate<<<dim3(n, 3), 256, 0, s>>>(x, qg, kg, w);
    vision_attend<<<dim3(m / 16, 16), 128, 16 * (4 * max(min(m, 256), 64) + 2 * min(m, 256)), s>>>(
        x, out, n);
}
void vision_silu(int n, B *gate, const B *up, cudaStream_t s) {
    vision_gate<<<n * 10, 256, 0, s>>>(gate, up);
}
void vision_project(int n, B *x, const B *bias, int width, bool gelu, cudaStream_t s) {
    vision_bias<<<n * width / 256, 256, 0, s>>>(x, bias, width, gelu);
}
}
