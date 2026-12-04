// W8A8 projections for every GPU from SM80: Y[i,j] = BF16((dot(X[i], W[j]) * xs[i]) * ws[j]), INT8 tensor cores
// with INT32 sums and the row and channel scales applied in CUTLASS's epilogue. The same values as cuBLAS INT32
// output followed by a rescaling pass (the sums are exact: 7,680 x 127 x 127 fits INT32), without writing and
// reading the INT32 matrix. With add, Y = BF16(BF16(projection) + Y), as a BF16 projection followed by the residual
// sum.
#include <cuda_bf16.h>
#include <type_traits>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm_universal.h>  // before the visitors, which use its declarations
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>

using namespace cute;
namespace tb = cutlass::epilogue::threadblock;

template <int M, int N, int K, int WM, int WN, int Stages, bool Add = false>
int project(int m, int n, int k, const int8_t *x, const int8_t *w, const float *xs, const float *ws,
            cutlass::bfloat16_t *y, cudaStream_t stream) {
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
    YStride dy{int64_t(n), _1{}, int64_t(m) * n};
    typename Scaled::Arguments scaled{{{}, {xs, 0.f, {_1{}, _0{}, m}}, {}}, {ws, 0.f, {_0{}, _1{}, n}}, {}};
    typename Value::Arguments value;
    if constexpr (Add) value = {scaled, {y, B(0), dy}, {}};
    else value = scaled;
    typename Epilogue::Arguments epilogue{value, {y, dy}};
    typename Gemm::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1, epilogue, x, w,
                                  nullptr, nullptr, int64_t(m) * k, int64_t(n) * k, 0, 0, k, k, 0, 0);
    Gemm op;
    if (Gemm::get_workspace_size(args)) return -1;  // none in this mode
    auto status = op.can_implement(args);
    if (status == cutlass::Status::kSuccess) status = op.initialize(args, nullptr, stream);
    if (status == cutlass::Status::kSuccess) status = op.run(stream);
    return int(status);
}

// The tile is the fastest of six on the 8-SM Jetson Orin Nano for 48, 240, 416 and 1,024 rows of d1's five shapes.
// A GPU with many more SMs gets too few blocks from it for short inputs; when it leaves more than a quarter of the
// SMs idle, the largest smaller tile that does not is used instead (fastest within 5-12% on an A40, RTX 4090, A100,
// H100 NVL and RTX PRO 6000 up to 512 rows). The Orin's own choices always fill its eight SMs.
extern "C" int project_int8(int m, int n, int k, const int8_t *x, const int8_t *w, const float *xs,
                            const float *ws, cutlass::bfloat16_t *y, cudaStream_t s) {
    static const int sms = [] {
        int device, count;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
        return count;
    }();
    const int tiles[5][2] = {{256, 128}, {128, 256}, {128, 128}, {64, 128}, {64, 64}};
    auto fills = [&](int t) {
        return 4 * ((m + tiles[t][0] - 1) / tiles[t][0]) * ((n + tiles[t][1] - 1) / tiles[t][1]) >= 3 * sms;
    };
    int t = m <= 64 ? (n == 6144 ? 2 : 3) : n == 15360 ? 0 : k == 7680 ? 1 : m <= 512 ? 2 : 0;
    if (!fills(t))
        for (t = t < 2 ? 2 : t + 1; t < 4 && !fills(t); ++t) {
        }
    switch (t) {
    case 0: return project<256, 128, 64, 64, 64, 3>(m, n, k, x, w, xs, ws, y, s);
    case 1: return project<128, 256, 64, 64, 64, 3>(m, n, k, x, w, xs, ws, y, s);
    case 2: return project<128, 128, 64, 64, 64, 4>(m, n, k, x, w, xs, ws, y, s);
    case 3: return project<64, 128, 64, 32, 64, 4>(m, n, k, x, w, xs, ws, y, s);
    default: return project<64, 64, 64, 32, 32, 6>(m, n, k, x, w, xs, ws, y, s);
    }
}

// The vision tower's projections. The fastest of eight tiles for 576, 1,280, 2,160 and 3,600 patches on the Orin.
template <bool Add>
int vision_tile(int m, int n, int k, const int8_t *x, const int8_t *w, const float *xs, const float *ws,
                cutlass::bfloat16_t *y, cudaStream_t s) {
    if (m > 1536 || (m > 768 && k == 2560))
        return project<128, 256, 64, 64, 64, 3, Add>(m, n, k, x, w, xs, ws, y, s);
    return project<128, 128, 64, 64, 64, 4, Add>(m, n, k, x, w, xs, ws, y, s);
}

extern "C" int vision_int8(int m, int n, int k, const int8_t *x, const int8_t *w, const float *xs, const float *ws,
                           cutlass::bfloat16_t *y, bool add, cudaStream_t s) {
    return add ? vision_tile<true>(m, n, k, x, w, xs, ws, y, s) : vision_tile<false>(m, n, k, x, w, xs, ws, y, s);
}
