// Included by text.cu to share reductions and tensor-core helpers.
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
// D1_VISION_INT8: rows quantized as the language model's (BF16 values, one symmetric scale per row, |q| <= 127).
template <int Threads>
__device__ float row_scale(float peak) {
    __shared__ unsigned maxima[32];
    unsigned m = __reduce_max_sync(0xffffffff, __float_as_uint(peak));
    if (!(threadIdx.x & 31)) maxima[threadIdx.x / 32] = m;
    __syncthreads();
    m = __reduce_max_sync(0xffffffff, (threadIdx.x & 31) < Threads / 32 ? maxima[threadIdx.x & 31] : 0u);
    return fmaxf(__uint_as_float(m), 1.e-12f) / 127.f;
}
template <int N>
__device__ __forceinline__ void store_int8(signed char *q, const float *v, float scale) {
    unsigned word[N / 4] = {};
    for (int e = 0; e < N; ++e)
        word[e / 4] |= unsigned(__float2int_rn(v[e] / scale) & 0xff) << 8 * (e % 4);
    if constexpr (N == 4) *reinterpret_cast<unsigned *>(q) = word[0];
    else *reinterpret_cast<uint2 *>(q) = make_uint2(word[0], word[1]);
}
// With Quantize, the norm writes what an INT8 projection reads: INT8 rows and their scales.
template <bool Quantize = false>
__global__ void vision_norm(const B *x, const B *gain, const B *bias, B *out, signed char *q = nullptr,
                            float *scales = nullptr) {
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
    if constexpr (Quantize) {
        float peak = 0;
        for (int i = 0; i < 4; ++i)
            peak = fmaxf(peak, fabsf(v[i] = float(B(v[i]))));
        float scale = row_scale<256>(peak);
        if (!threadIdx.x) scales[blockIdx.x] = scale;
        store_int8<4>(q + base, v, scale);
    } else {
        store_bf16<4>(out + base, v);
    }
}
__global__ void vision_quantize(const B *x, signed char *q, float *scales) {
    int base = blockIdx.x * 1024 + threadIdx.x * 8;
    float v[8], peak = 0;
    load_bf16<8>(x + base, v);
    for (int e = 0; e < 8; ++e)
        peak = fmaxf(peak, fabsf(v[e]));
    float scale = row_scale<128>(peak);
    if (!threadIdx.x) scales[blockIdx.x] = scale;
    store_int8<8>(q + base, v, scale);
}
// A thread takes four channels: their 36 weights are contiguous, and each tap reads four values at
// once.
__global__ void vision_conv(const B *x, const B *weight, B *out, int h, int w) {
    int r = blockIdx.x, y = r / 4 / (w / 2) * 2 + r / 2 % 2, col = r / 4 % (w / 2) * 2 + r % 2;
    int i = threadIdx.x * 4;
    float taps[36], sum[4] = {};
    for (int j = 0; j < 9; ++j)
        load_bf16<4>(weight + i * 9 + 4 * j, taps + 4 * j);
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
            if (y + dy < 0 || y + dy >= h || col + dx < 0 || col + dx >= w)
                continue;
            const B *p = x + 3072 * patch_row(y + dy, col + dx, w) + i;
            float a[4], b[4];
            load_bf16<4>(p, a);
            load_bf16<4>(p + 2048, b);
            for (int c = 0; c < 4; ++c)
                sum[c] += float(B(a[c] * b[c])) * taps[c * 9 + (dy + 1) * 3 + dx + 1];
        }
    float gate[4];
    load_bf16<4>(x + r * 3072 + 1024 + i, gate);
    for (int c = 0; c < 4; ++c)
        sum[c] = float(B(sum[c])) * gate[c];
    store_bf16<4>(out + r * 1024 + i, sum);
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

__global__ void vision_gate(const B *both, B *out) {
    int i = (blockIdx.x * 256 + threadIdx.x) * 8;
    int src = i + i / 2560 * 2560;
    float g[8], u[8];
    load_bf16<8>(both + src, g);
    load_bf16<8>(both + src + 2560, u);
    for (int j = 0; j < 8; j++)
        g[j] = float(B(g[j] / (1.f + expf(-g[j])))) * u[j];
    store_bf16<8>(out + i, g);
}
// SwiGLU for an INT8 down projection: a row of 2,560 products, eight per thread.
__global__ void vision_gate_int8(const B *both, signed char *q, float *scales) {
    int r = blockIdx.x, c = threadIdx.x * 8;
    float g[8], u[8], peak = 0;
    load_bf16<8>(both + r * 5120 + c, g);
    load_bf16<8>(both + r * 5120 + 2560 + c, u);
    for (int e = 0; e < 8; ++e)
        peak = fmaxf(peak, fabsf(g[e] = float(B(float(B(g[e] / (1.f + expf(-g[e])))) * u[e]))));
    float scale = row_scale<320>(peak);
    if (!threadIdx.x) scales[r] = scale;
    store_int8<8>(q + r * 2560 + c, g, scale);
}
__global__ void vision_bias(B *x, const B *bias, int width, bool gelu) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float v = float(B(float(x[i]) + float(bias[i % width])));
    x[i] = gelu ? B(.5f * v * (1.f + erff(v * .7071067811865475f))) : B(v);
}

// The tower's attention as FlashAttention-2 (head size 64, 16 query heads over 8 key/value heads, no
// mask): four warps take 64 queries, 16 each. Tiles of 64 keys and values pass through shared memory
// once per block, the next copied while the current one is read into fragments with ldmatrix. Scores,
// probabilities and outputs stay in registers in the layout of the BF16 m16n8k16 tensor-core
// instruction. FP32 scores and sums, BF16 probabilities, output rounded to BF16.
__global__ void __launch_bounds__(128) vision_flash(const B *x, B *out, int n) {
    constexpr int T = 64, P = 72; // keys per tile; padded rows keep ldmatrix free of bank conflicts
    __shared__ __align__(16) B ks[2][T * P], vs[2][T * P];
    int h = blockIdx.y, kv = h / 2, warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4,
        t = lane % 4;
    int r0 = blockIdx.x * 64 + warp * 16 + g, r1 = r0 + 8;
    const unsigned *words = reinterpret_cast<const unsigned *>(x);
    unsigned
        q[4][4]; // the warp's 16 queries as the A operand, one register set per 16 of the 64 dimensions
    for (int j = 0; j < 4; ++j) {
        int col = h * 64 + 16 * j + 2 * t;
        q[j][0] = r0 < n ? words[(r0 * 2048 + col) / 2] : 0;
        q[j][1] = r1 < n ? words[(r1 * 2048 + col) / 2] : 0;
        q[j][2] = r0 < n ? words[(r0 * 2048 + col + 8) / 2] : 0;
        q[j][3] = r1 < n ? words[(r1 * 2048 + col + 8) / 2] : 0;
    }
    auto load = [&](int buffer, int base) {
        for (int i = threadIdx.x; i < T * 8; i += 128) {
            int r = i / 8, c = i % 8 * 8, key = base + r;
            const B *src = x + min(key, n - 1) * 2048 + 1024 + kv * 64 + c;
            copy16(ks[buffer] + r * P + c, src, key < n);
            copy16(vs[buffer] + r * P + c, src + 512, key < n);
        }
        asm volatile("cp.async.commit_group;");
    };
    float o[8][4] = {}, peak[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    const float scale = 0.125f * 1.4426950408889634f; // 1 / sqrt(64), for exp2
    int tiles = (n + T - 1) / T;
    load(0, 0);
    for (int tile = 0; tile < tiles; ++tile) {
        int base = tile * T, buffer = tile & 1;
        if (tile + 1 < tiles) {
            load(buffer ^ 1, base + T);
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();
        const B *kt = ks[buffer], *vt = vs[buffer];
        float s[8][4] =
            {}; // scores for keys 8b..8b+7: rows g (0, 1) and g + 8 (2, 3), keys 2t and 2t + 1
        for (int b = 0; b < 8; ++b)
            for (int j = 0; j < 4; j += 2) {
                unsigned k[4]; // keys 8b..8b+7: dimensions 16j.., 16j+8.., 16(j+1).., 16(j+1)+8..
                ldsm4(k, kt + (8 * b + lane % 8) * P + 16 * (j + lane / 16) + 8 * (lane / 8 % 2));
                mma16816(s[b], q[j], k[0], k[1]);
                mma16816(s[b], q[j + 1], k[2], k[3]);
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
        unsigned p[4][4]; // probabilities as the A operand over keys 16j..16j+15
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
        }
        for (int d = 0; d < 8; d += 2)
            for (int j = 0; j < 4; ++j) {
                unsigned v[4]; // keys 16j.. and 16j+8.. for dimensions 8d.. and 8(d+1)..
                ldsm4t(v, vt + (16 * j + 8 * (lane / 8 % 2) + lane % 8) * P + 8 * (d + lane / 16));
                mma16816(o[d], p[j], v[0], v[1]);
                mma16816(o[d + 1], p[j], v[2], v[3]);
            }
        __syncthreads();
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
int blas_mm(cublasHandle_t handle, int m, int n, int k, const B *x, const B *w, B *out, int stride,
            bool add) {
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
void *vision_frost_open() {
#ifdef D1_FROST
    int sm = 0;
    if (text_device(&sm) == cudaSuccess && sm == 120) {
        auto *module = new vision_frost_Kernel_Module_t{};
        vision_frost_Kernel_Module_Load(module);
        return module;
    }
#endif
    return nullptr;
}
void vision_frost_close(void *handle) {
#ifdef D1_FROST
    if (!handle) return;
    auto *module = static_cast<vision_frost_Kernel_Module_t *>(handle);
    vision_frost_Kernel_Module_Unload(module);
    delete module;
#endif
}
void vision_attention(int n, int w, B *x, const B *qg, const B *kg, B *out, cudaStream_t s, void *frost) {
    vision_rotate<<<dim3(n, 3), 256, 0, s>>>(x, qg, kg, w);
#ifdef D1_FROST
    if (frost && n >= 2048) {
        attention_dense<true>(frost, n, n, x, out, s);
        return;
    }
#endif
    vision_flash<<<dim3((n + 63) / 64, 16), 128, 0, s>>>(x, out, n);
}
void vision_silu(int n, const B *both, B *out, cudaStream_t s) {
    // The 2x2 merge grid makes n a multiple of four. Each thread handles eight channels.
    vision_gate<<<n * 5 / 4, 256, 0, s>>>(both, out);
}
void vision_project(int n, B *x, const B *bias, int width, bool gelu, cudaStream_t s) {
    vision_bias<<<n * width / 256, 256, 0, s>>>(x, bias, width, gelu);
}
void vision_normalize_int8(int n, const B *x, const B *g, signed char *q, float *scales, cudaStream_t s) {
    vision_norm<true><<<n, 256, 0, s>>>(x, g, nullptr, nullptr, q, scales);
}
void vision_quantize_rows(int n, const B *x, signed char *q, float *scales, cudaStream_t s) {
    vision_quantize<<<n, 128, 0, s>>>(x, q, scales);
}
void vision_silu_int8(int n, const B *both, signed char *q, float *scales, cudaStream_t s) {
    vision_gate_int8<<<n, 320, 0, s>>>(both, q, scales);
}
}
