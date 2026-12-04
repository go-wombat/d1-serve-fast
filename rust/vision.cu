// Included by text.cu to share tiled attention and block reductions.
#include <cublas_v2.h>

__device__ int patch_row(int y, int x, int w) {
    return ((y / 2) * (w / 2) + x / 2) * 4 + 2 * (y % 2) + x % 2;
}
__global__ void patchify(const unsigned char *rgb, B *out, int w) {
    int r = blockIdx.x, i = threadIdx.x;
    int y = (r / 4 / (w / 2) * 2 + r / 2 % 2) * 16 + i / 16;
    int x = (r / 4 % (w / 2) * 2 + r % 2) * 16 + i % 16;
    for (int c = 0; c < 3; c++) {
        B v = B((float(rgb[(y * w * 16 + x) * 3 + c]) - 127.5f) / 127.5f);
        out[r * 1536 + c * 512 + i] = out[r * 1536 + c * 512 + 256 + i] = v;
    }
}
__global__ void vision_norm(const B *x, const B *gain, const B *bias, B *out) {
    int c = threadIdx.x * 4, base = blockIdx.x * 1024 + c;
    float v[4], g[4], b[4], mean = 0, ss = 0;
    load_bf16<4>(x + base, v);
    if (bias) {
        for (int i = 0; i < 4; ++i)
            mean += v[i];
        mean = sum256(mean) / 1024.f;
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i)
        ss += (v[i] - mean) * (v[i] - mean);
    float inv = rsqrtf(sum256(ss) / 1024.f + (bias ? 1e-6f : 1e-5f));
    load_bf16<4>(gain + c, g);
    if (bias)
        load_bf16<4>(bias + c, b);
    for (int i = 0; i < 4; ++i) {
        float n = (v[i] - mean) * inv;
        v[i] = bias ? n * g[i] + b[i] : float(B(n)) * g[i];
    }
    store_bf16<4>(out + base, v);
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
__global__ void vision_gate(B *gate, const B *up, int groups) {
    int i = (blockIdx.x * 256 + threadIdx.x) * 8;
    if (i >= groups * 8)
        return;
    float g[8], u[8];
    load_bf16<8>(gate + i, g);
    load_bf16<8>(up + i, u);
    for (int e = 0; e < 8; ++e)
        g[e] = float(B(g[e] / (1.f + expf(-g[e])))) * u[e];
    store_bf16<8>(gate + i, g);
}
__global__ void vision_bias(B *x, const B *bias, int width, bool gelu) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float v = float(B(float(x[i]) + float(bias[i % width])));
    x[i] = gelu ? B(.5f * v * (1.f + erff(v * .7071067811865475f))) : B(v);
}

// The tower's attention as FlashAttention-2 (head size 64, 16 query heads over 8 key/value heads, no mask): four
// warps take 64 queries, 16 each; tiles of 64 keys and values pass through shared memory once per block; scores,
// probabilities and outputs stay in registers in the layout of the BF16 m16n8k16 tensor-core instruction. The same
// arithmetic as attend<true>: FP32 scores and sums, BF16 probabilities, output rounded to BF16.
__device__ __forceinline__ void mma16816(float *c, const unsigned *a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned bf16x2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<unsigned *>(&v);
}
__device__ __forceinline__ unsigned bf16x2(B lo, B hi) {
    return unsigned(__bfloat16_as_ushort(lo)) | unsigned(__bfloat16_as_ushort(hi)) << 16;
}
__global__ void __launch_bounds__(128) vision_flash(const B *x, B *out, int n) {
    constexpr int T = 64, P = 72;  // keys per tile; padded rows keep the fragment reads free of bank conflicts
    __shared__ __align__(16) B ks[T * P], vs[T * P];
    int h = blockIdx.y, kv = h / 2, warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    int r0 = blockIdx.x * 64 + warp * 16 + g, r1 = r0 + 8;
    const unsigned *words = reinterpret_cast<const unsigned *>(x);
    unsigned q[4][4];  // the warp's 16 queries as the A operand, one register set per 16 of the 64 dimensions
    for (int j = 0; j < 4; ++j) {
        int col = h * 64 + 16 * j + 2 * t;
        q[j][0] = r0 < n ? words[(r0 * 2048 + col) / 2] : 0;
        q[j][1] = r1 < n ? words[(r1 * 2048 + col) / 2] : 0;
        q[j][2] = r0 < n ? words[(r0 * 2048 + col + 8) / 2] : 0;
        q[j][3] = r1 < n ? words[(r1 * 2048 + col + 8) / 2] : 0;
    }
    float o[8][4] = {}, peak[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    const float scale = 0.125f * 1.4426950408889634f;  // 1 / sqrt(64), for exp2
    for (int base = 0; base < n; base += T) {
        __syncthreads();
        for (int i = threadIdx.x; i < T * 8; i += 128) {
            int r = i / 8, c = i % 8 * 8, key = base + r;
            uint4 k = make_uint4(0, 0, 0, 0), v = k;
            if (key < n) {
                k = *reinterpret_cast<const uint4 *>(x + key * 2048 + 1024 + kv * 64 + c);
                v = *reinterpret_cast<const uint4 *>(x + key * 2048 + 1536 + kv * 64 + c);
            }
            *reinterpret_cast<uint4 *>(ks + r * P + c) = k;
            *reinterpret_cast<uint4 *>(vs + r * P + c) = v;
        }
        __syncthreads();
        float s[8][4] = {};  // scores for keys 8b..8b+7: rows g (0, 1) and g + 8 (2, 3), keys 2t and 2t + 1
        for (int b = 0; b < 8; ++b)
            for (int j = 0; j < 4; ++j) {
                const unsigned *k = reinterpret_cast<const unsigned *>(ks + (8 * b + g) * P + 16 * j + 2 * t);
                mma16816(s[b], q[j], k[0], k[4]);
            }
        float high[2] = {peak[0], peak[1]};
        for (int b = 0; b < 8; ++b)
            for (int e = 0; e < 4; ++e) {
                s[b][e] = base + 8 * b + 2 * t + (e & 1) < n ? s[b][e] * scale : -INFINITY;
                high[e / 2] = fmaxf(high[e / 2], s[b][e]);
            }
        float factor[2];
        for (int r = 0; r < 2; ++r) {
            high[r] = fmaxf(high[r], __shfl_xor_sync(0xffffffff, high[r], 1));
            high[r] = fmaxf(high[r], __shfl_xor_sync(0xffffffff, high[r], 2));
            factor[r] = exp2f(peak[r] - high[r]);
            peak[r] = high[r];
            sum[r] *= factor[r];
        }
        unsigned p[4][4];  // probabilities as the A operand over keys 16j..16j+15
        for (int b = 0; b < 8; ++b) {
            float v0 = exp2f(s[b][0] - high[0]), v1 = exp2f(s[b][1] - high[0]);
            float v2 = exp2f(s[b][2] - high[1]), v3 = exp2f(s[b][3] - high[1]);
            sum[0] += v0 + v1;
            sum[1] += v2 + v3;
            p[b / 2][b % 2 * 2] = bf16x2(v0, v1);
            p[b / 2][b % 2 * 2 + 1] = bf16x2(v2, v3);
        }
        for (int d = 0; d < 8; ++d) {
            o[d][0] *= factor[0];
            o[d][1] *= factor[0];
            o[d][2] *= factor[1];
            o[d][3] *= factor[1];
            for (int j = 0; j < 4; ++j) {
                const B *v = vs + (16 * j + 2 * t) * P + 8 * d + g;
                mma16816(o[d], p[j], bf16x2(v[0], v[P]), bf16x2(v[8 * P], v[9 * P]));
            }
        }
    }
    for (int r = 0; r < 2; ++r) {
        sum[r] += __shfl_xor_sync(0xffffffff, sum[r], 1);
        sum[r] += __shfl_xor_sync(0xffffffff, sum[r], 2);
    }
    for (int d = 0; d < 8; ++d) {
        int col = h * 64 + 8 * d + 2 * t;
        if (r0 < n)
            *reinterpret_cast<__nv_bfloat162 *>(out + r0 * 1024 + col) =
                __floats2bfloat162_rn(o[d][0] / sum[0], o[d][1] / sum[0]);
        if (r1 < n)
            *reinterpret_cast<__nv_bfloat162 *>(out + r1 * 1024 + col) =
                __floats2bfloat162_rn(o[d][2] / sum[1], o[d][3] / sum[1]);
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
void vision_input(int n, int w, const unsigned char *rgb, B *out, cudaStream_t s) {
    patchify<<<n, 256, 0, s>>>(rgb, out, w);
}
void vision_normalize(int n, const B *x, const B *g, const B *b, B *out, cudaStream_t s) {
    vision_norm<<<n, 256, 0, s>>>(x, g, b, out);
}
void vision_spatial(int h, int w, const B *x, const B *g, B *out, cudaStream_t s) {
    vision_conv<<<h * w, 256, 0, s>>>(x, g, out, h, w);
}
void vision_attention(int n, int w, B *x, const B *qg, const B *kg, B *out, cudaStream_t s) {
    vision_rotate<<<dim3(n, 3), 256, 0, s>>>(x, qg, kg, w);
    vision_flash<<<dim3((n + 63) / 64, 16), 128, 0, s>>>(x, out, n);
}
void vision_silu(int n, B *gate, const B *up, cudaStream_t s) {
    vision_gate<<<(n * 320 + 255) / 256, 256, 0, s>>>(gate, up, n * 320);
}
void vision_project(int n, B *x, const B *bias, int width, bool gelu, cudaStream_t s) {
    vision_bias<<<n * width / 256, 256, 0, s>>>(x, bias, width, gelu);
}
}
