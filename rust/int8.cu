// W8A8 projections for every GPU from SM80: Y[i,j] = BF16((dot(X[i], W[j]) * xs[i]) * ws[j]), INT8 tensor cores
// with INT32 sums and the row and channel scales applied in CUTLASS's epilogue. The same values as cuBLAS INT32
// output followed by a rescaling pass (the sums are exact: 7,680 x 127 x 127 fits INT32), without writing and
// reading the INT32 matrix.
#include <cuda_bf16.h>
#include <type_traits>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm_universal.h>  // before the visitors, which use its declarations
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>

using namespace cute;
namespace tb = cutlass::epilogue::threadblock;

template <int M, int N, int K, int WM, int WN, int Stages>
int project(int m, int n, int k, const int8_t *x, const int8_t *w, const float *xs, const float *ws,
            cutlass::bfloat16_t *y, cudaStream_t stream) {
    using Tile = cutlass::gemm::GemmShape<M, N, K>;
    using Warp = cutlass::gemm::GemmShape<WM, WN, K>;
    using Map = tb::OutputTileThreadLayout<Tile, Warp, float, 4, 1>;
    using Rows = tb::VisitorColBroadcast<Map, float, Stride<_1, _0, int32_t>>;
    using Cols = tb::VisitorRowBroadcast<Map, float, Stride<_0, _1, int32_t>>;
    using Mul = tb::VisitorCompute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>;
    using Store = tb::VisitorCompute<cutlass::multiplies, cutlass::bfloat16_t, float,
                                     cutlass::FloatRoundStyle::round_to_nearest>;
    using Scaled = tb::Sm80EVT<Store, tb::Sm80EVT<Mul, tb::VisitorAccFetch, Rows>, Cols>;
    using Out = tb::VisitorAuxStore<Map, cutlass::bfloat16_t, cutlass::FloatRoundStyle::round_to_nearest,
                                    Stride<int64_t, _1, int64_t>>;
    using Epilogue = tb::Sm80EVT<Out, Scaled>;
    using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        int8_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 16,
        int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 16,
        float, cutlass::layout::RowMajor, 4, int32_t, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        Tile, Warp, cutlass::gemm::GemmShape<16, 8, 32>, Epilogue,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>, Stages,
        cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    typename Epilogue::Arguments epilogue{
        {{{}, {xs, 0.f, {_1{}, _0{}, m}}, {}}, {ws, 0.f, {_0{}, _1{}, n}}, {}},
        {y, {int64_t(n), _1{}, int64_t(m) * n}}};
    typename Gemm::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1, epilogue, x, w,
                                  nullptr, nullptr, int64_t(m) * k, int64_t(n) * k, 0, 0, k, k, 0, 0);
    Gemm op;
    if (Gemm::get_workspace_size(args)) return -1;  // none in this mode
    auto status = op.can_implement(args);
    if (status == cutlass::Status::kSuccess) status = op.initialize(args, nullptr, stream);
    if (status == cutlass::Status::kSuccess) status = op.run(stream);
    return int(status);
}

// The fastest of six tiles on the 8-SM Jetson Orin Nano for 48, 240, 416 and 1,024 rows of d1's five shapes.
extern "C" int project_int8(int m, int n, int k, const int8_t *x, const int8_t *w, const float *xs,
                            const float *ws, cutlass::bfloat16_t *y, cudaStream_t s) {
    if (m <= 64)
        return n == 6144 ? project<128, 128, 64, 64, 64, 4>(m, n, k, x, w, xs, ws, y, s)
                         : project<64, 128, 64, 32, 64, 4>(m, n, k, x, w, xs, ws, y, s);
    if (n == 15360) return project<256, 128, 64, 64, 64, 3>(m, n, k, x, w, xs, ws, y, s);
    if (k == 7680) return project<128, 256, 64, 64, 64, 3>(m, n, k, x, w, xs, ws, y, s);
    if (m <= 512) return project<128, 128, 64, 64, 64, 4>(m, n, k, x, w, xs, ws, y, s);
    return project<256, 128, 64, 64, 64, 3>(m, n, k, x, w, xs, ws, y, s);
}

// D1_VISION_INT8: the vision tower's projections. Y rows are ldy apart; with add, Y = BF16(BF16(projection) + Y), as
// a BF16 projection followed by the residual sum.
template <int M, int N, int K, int WM, int WN, int Stages, bool Add>
int vision_project(int m, int n, int k, const int8_t *x, const int8_t *w, const float *xs, const float *ws,
                   cutlass::bfloat16_t *y, int ldy, cudaStream_t stream) {
    using B = cutlass::bfloat16_t;
    using Tile = cutlass::gemm::GemmShape<M, N, K>;
    using Warp = cutlass::gemm::GemmShape<WM, WN, K>;
    using Map = tb::OutputTileThreadLayout<Tile, Warp, float, 4, 1>;
    using Rows = tb::VisitorColBroadcast<Map, float, Stride<_1, _0, int32_t>>;
    using Cols = tb::VisitorRowBroadcast<Map, float, Stride<_0, _1, int32_t>>;
    using Mul = tb::VisitorCompute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>;
    using Store = tb::VisitorCompute<cutlass::multiplies, B, float, cutlass::FloatRoundStyle::round_to_nearest>;
    using Scaled = tb::Sm80EVT<Store, tb::Sm80EVT<Mul, tb::VisitorAccFetch, Rows>, Cols>;
    using YStride = Stride<int64_t, _1, int64_t>;
    using Sum = tb::Sm80EVT<tb::VisitorCompute<cutlass::plus, B, float, cutlass::FloatRoundStyle::round_to_nearest>,
                            Scaled, tb::VisitorAuxLoad<Map, B, YStride>>;
    using Value = std::conditional_t<Add, Sum, Scaled>;
    using Epilogue = tb::Sm80EVT<tb::VisitorAuxStore<Map, B, cutlass::FloatRoundStyle::round_to_nearest, YStride>,
                                 Value>;
    using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        int8_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 16,
        int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 16,
        float, cutlass::layout::RowMajor, 4, int32_t, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        Tile, Warp, cutlass::gemm::GemmShape<16, 8, 32>, Epilogue,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>, Stages,
        cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    YStride dy{int64_t(ldy), _1{}, int64_t(m) * ldy};
    typename Scaled::Arguments scaled{{{}, {xs, 0.f, {_1{}, _0{}, m}}, {}}, {ws, 0.f, {_0{}, _1{}, n}}, {}};
    typename Value::Arguments value;
    if constexpr (Add) value = {scaled, {y, B(0), dy}, {}};
    else value = scaled;
    typename Epilogue::Arguments epilogue{value, {y, dy}};
    typename Gemm::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1, epilogue, x, w,
                                  nullptr, nullptr, int64_t(m) * k, int64_t(n) * k, 0, 0, k, k, 0, 0);
    Gemm op;
    if (Gemm::get_workspace_size(args)) return -1;
    auto status = op.can_implement(args);
    if (status == cutlass::Status::kSuccess) status = op.initialize(args, nullptr, stream);
    if (status == cutlass::Status::kSuccess) status = op.run(stream);
    return int(status);
}

template <bool Add>
int vision_tile(int m, int n, int k, const int8_t *x, const int8_t *w, const float *xs, const float *ws,
                cutlass::bfloat16_t *y, int ldy, cudaStream_t s) {
    // The fastest of eight tiles for 576, 1,280, 2,160 and 3,600 patches on the Orin.
    if (m > 1536 || (m > 768 && k == 2560))
        return vision_project<128, 256, 64, 64, 64, 3, Add>(m, n, k, x, w, xs, ws, y, ldy, s);
    return vision_project<128, 128, 64, 64, 64, 4, Add>(m, n, k, x, w, xs, ws, y, ldy, s);
}

extern "C" int vision_int8(int m, int n, int k, const int8_t *x, const int8_t *w, const float *xs, const float *ws,
                           cutlass::bfloat16_t *y, int ldy, bool add, cudaStream_t s) {
    return add ? vision_tile<true>(m, n, k, x, w, xs, ws, y, ldy, s)
               : vision_tile<false>(m, n, k, x, w, xs, ws, y, ldy, s);
}
