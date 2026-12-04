// The vision tower's BF16 projections in the Jetson Orin build (D1_ARCH=sm87): Y[m,n] (+)= X[m,k] W[n,k]^T with FP32
// sums, as cuBLAS computes them. On the Orin's 8 SMs, cuBLAS's own choices ran d1's shapes at 5 to 10 TFLOPS. Each tile
// below was the fastest or within 5% of the fastest of ten for every shape of a 640x512 frame and a 384x384 crop.
// Blocks visited in groups of four (the swizzle) reuse the weights in L2.
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>

using B = cutlass::bfloat16_t;

template <int M, int N, int K, int WM, int WN, int Stages, int Swizzle>
int multiply(int m, int n, int k, const B *x, const B *w, B *y, int stride, bool add, cudaStream_t s) {
    using Gemm = cutlass::gemm::device::Gemm<
        B, cutlass::layout::RowMajor, B, cutlass::layout::ColumnMajor, B, cutlass::layout::RowMajor, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, cutlass::gemm::GemmShape<M, N, K>,
        cutlass::gemm::GemmShape<WM, WN, K>, cutlass::gemm::GemmShape<16, 8, 16>,
        cutlass::epilogue::thread::LinearCombination<B, 8, float, float>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<Swizzle>, Stages>;
    typename Gemm::Arguments args({m, n, k}, {x, k}, {w, k}, {y, stride}, {y, stride}, {1.f, add ? 1.f : 0.f});
    Gemm op;
    auto status = op.can_implement(args);
    if (status == cutlass::Status::kSuccess) status = op.initialize(args, nullptr, s);
    if (status == cutlass::Status::kSuccess) status = op(s);
    return int(status);
}

extern "C" int bf16_mm(int m, int n, int k, const B *x, const B *w, B *y, int stride, bool add, cudaStream_t s) {
    if (k == 4096)  // the projector, a quarter of the patches
        return m >= 256 ? multiply<128, 256, 32, 64, 64, 4, 1>(m, n, k, x, w, y, stride, add, s)
                        : multiply<256, 128, 64, 64, 64, 3, 4>(m, n, k, x, w, y, stride, add, s);
    if (m >= 1024)
        return n >= 2048 ? multiply<128, 128, 64, 64, 64, 4, 4>(m, n, k, x, w, y, stride, add, s)
                         : multiply<256, 128, 64, 64, 64, 3, 4>(m, n, k, x, w, y, stride, add, s);
    return n == 1024 && k != 1024 ? multiply<256, 128, 64, 64, 64, 3, 4>(m, n, k, x, w, y, stride, add, s)
                                   : multiply<128, 128, 32, 64, 64, 5, 1>(m, n, k, x, w, y, stride, add, s);
}
