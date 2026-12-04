#include <cublasLt.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

using F8 = __nv_fp8_e4m3;
using Pair = __nv_fp4x2_e2m1;

// One thread packs 16 values. Try both 4 and 6 as the largest code
// and minimize squared error after rounding the block scale to E4M3.
template<bool Weight>
__global__ void pack4(const void *src, const float *row_scale, int rows, int k,
                      unsigned long long *out, F8 *scales) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows * (k / 16))
        return;
    int row = t / (k / 16), group = t % (k / 16);
    // Fixed powers of two keep small block scales representable. GEMM undoes both.
    float mul = Weight ? 1024.f : 16.f * row_scale[row];
    float x[16], peak = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int j = 16 * t + i;
        x[i] = mul * (Weight ? float(static_cast<const __nv_bfloat16 *>(src)[j])
                             : float(static_cast<const F8 *>(src)[j]));
        peak = fmaxf(peak, fabsf(x[i]));
    }
    float best = INFINITY;
    unsigned long long bits = 0;
    F8 chosen(0.f);
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        F8 f(fmaxf(peak / (a ? 4.f : 6.f), 1.f / 512));
        float scale = float(f), inv = 1.f / scale, error = 0;
        unsigned long long packed = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            Pair p(make_float2(x[2*i] * inv, x[2*i+1] * inv));
            float2 y = float2(p);
            float u = x[2*i] - scale * y.x, v = x[2*i+1] - scale * y.y;
            error += u*u + v*v;
            packed |= static_cast<unsigned long long>(p.__x) << (8*i);
        }
        if (error < best) {
            best = error;
            bits = packed;
            chosen = f;
        }
    }
    out[t] = bits;
    // cuBLASLt stores scales in swizzled tiles of 128 rows by four groups.
    int tile = (row / 128) * (k / 64) + group / 4;
    scales[tile * 512 + (row % 32) * 16 + (row % 128 / 32) * 4 + group % 4] = chosen;
}

extern "C" int pack_weight4(const void *src, unsigned char *dst, int rows, int k,
                            int total, int offset) {
    // Both halves of gate/up start at a 128-row tile boundary.
    auto data = reinterpret_cast<unsigned long long *>(dst) + offset * k / 16;
    auto scales = reinterpret_cast<F8 *>(dst + total * k / 2) + offset * k / 16;
    pack4<true><<<rows * k / 4096, 256>>>(src, nullptr, rows, k, data, scales);
    return cudaGetLastError();
}

// Descriptors are needed only during graph capture. The engine owns every
// device pointer used on replay, including the shared workspace.
struct Layouts {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    ~Layouts() {
        if (op) cublasLtMatmulDescDestroy(op);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
    }
};

#define TRY(call) do { int status = (call); if (status) return status; } while (0)
extern "C" int project4(cublasLtHandle_t handle, int m, int n, int k, const void *x,
                        const float *sc, const unsigned char *w, void *y, unsigned char *packed,
                        void *work, size_t bytes, cudaStream_t stream) {
    auto ws = w + n * k / 2;
    auto xs = reinterpret_cast<F8 *>(packed + m * k / 2);
    pack4<false><<<(m * k + 4095) / 4096, 256, 0, stream>>>(
        x, sc, m, k, reinterpret_cast<unsigned long long *>(packed), xs);
    TRY(cudaGetLastError());
    Layouts l;
    TRY(cublasLtMatmulDescCreate(&l.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    auto trans = CUBLAS_OP_T;
    auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    auto set = [&](cublasLtMatmulDescAttributes_t attr, const auto &value) {
        return cublasLtMatmulDescSetAttribute(l.op, attr, &value, sizeof(value));
    };
    TRY(set(CUBLASLT_MATMUL_DESC_TRANSA, trans));
    TRY(set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, mode));
    TRY(set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, mode));
    TRY(set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, ws));
    TRY(set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, xs));
    TRY(cublasLtMatrixLayoutCreate(&l.a, CUDA_R_4F_E2M1, k, n, k));
    TRY(cublasLtMatrixLayoutCreate(&l.b, CUDA_R_4F_E2M1, k, m, k));
    TRY(cublasLtMatrixLayoutCreate(&l.c, CUDA_R_16BF, n, m, n));
    float alpha = 1.f / (1024 * 16), beta = 0;
    return cublasLtMatmul(handle, l.op, &alpha, w, l.a, packed, l.b, &beta, y, l.c,
                          y, l.c, nullptr, work, bytes, stream);
}
