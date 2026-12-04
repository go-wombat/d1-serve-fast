#include <cuda_bf16.h>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/util/packed_stride.hpp>

using namespace cutlass;
namespace ef = epilogue::fusion;

// Y[i,j] = BF16((dot(X[i], W[j]) * xs[i]) * ws[j]).
template<int Rows, int Cols, int Depth = 128>
int project(int m, int n, int k, const float_e4m3_t *x, const float_e4m3_t *w,
            const float *xs, const float *ws, bfloat16_t *y, void *scratch,
            size_t bytes, cudaStream_t stream) {
    using Tile = cute::Shape<cute::Int<Rows>, cute::Int<Cols>, cute::Int<Depth>>;
    using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
    using Row = layout::RowMajor;
    using Col = layout::ColumnMajor;
    using Arch = arch::Sm120;
    using Op = arch::OpClassTensorOp;
    using Mul = ef::Sm90Compute<cutlass::multiplies, float, float, FloatRoundStyle::round_to_nearest>;
    using Store = ef::Sm90Compute<cutlass::multiplies, bfloat16_t, float, FloatRoundStyle::round_to_nearest>;
    using Scaled = ef::Sm90EVT<Store, ef::Sm90RowBroadcast<0, Tile, float>,
        ef::Sm90EVT<Mul, ef::Sm90ColBroadcast<0, Tile, float>, ef::Sm90AccFetch>>;
    using Ep = typename epilogue::collective::CollectiveBuilder<Arch, Op, Tile, Cluster,
        epilogue::collective::EpilogueTileAuto, float, float, void, Row, 8, bfloat16_t, Row, 8,
        epilogue::collective::EpilogueScheduleAuto, Scaled>::CollectiveOp;
    using Schedule = std::conditional_t<Rows == 64, gemm::KernelTmaWarpSpecializedPingpong,
                                        gemm::collective::KernelScheduleAuto>;
    using Main = typename gemm::collective::CollectiveBuilder<Arch, Op, float_e4m3_t, Row, 16,
        float_e4m3_t, Col, 16, float, Tile, Cluster,
        gemm::collective::StageCountAutoCarveout<sizeof(typename Ep::SharedStorage)>, Schedule>::CollectiveOp;
    using Kernel = gemm::kernel::GemmUniversal<cute::Shape<int,int,int>, Main, Ep>;
    using Gemm = gemm::device::GemmUniversalAdapter<Kernel>;
    auto a = make_cute_packed_stride(typename Kernel::StrideA{}, cute::make_shape(m,k,1));
    auto b = make_cute_packed_stride(typename Kernel::StrideB{}, cute::make_shape(n,k,1));
    auto d = make_cute_packed_stride(typename Kernel::StrideD{}, cute::make_shape(m,n,1));
    typename Gemm::Arguments args{gemm::GemmUniversalMode::kGemm, {m,n,k},
        {x,a,w,b}, {{{ws}, {{xs}, {}, {}}, {}}, nullptr,d,y,d}};
    Gemm op;
    if (Gemm::get_workspace_size(args) > bytes) return -1;
    auto status = op.can_implement(args);
    if (status == Status::kSuccess) status = op.initialize(args, scratch, stream);
    if (status == Status::kSuccess) status = op.run(stream);
    return int(status);
}

extern "C" int d1_project(int rows, int cols, int m, int n, int k, const float_e4m3_t *x,
    const float_e4m3_t *w, const float *xs, const float *ws, bfloat16_t *y,
    void *scratch, size_t bytes, cudaStream_t stream) {
    auto launch = rows == 64
        ? (cols == 64 ? project<64,64> : project<64,128>)
        : (cols == 64 ? project<128,64> : project<128,128>);
    if (m > 64 && m <= 128 && n == 15360) launch = project<64,128,64>;
    return launch(m,n,k,x,w,xs,ws,y,scratch,bytes,stream);
}

// One block per 2048-wide row. A null gain selects plain output-projection quantization.
template<bool Max>
__device__ float reduce_warp(float x) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) {
        float y = __shfl_xor_sync(0xffffffff, x, i);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

template<bool Max>
__device__ float reduce_row(float x) {
    __shared__ float partial[8];
    int t = threadIdx.x;
    x = reduce_warp<Max>(x);
    if (!(t & 31)) partial[t / 32] = x;
    __syncthreads();
    return reduce_warp<Max>((t & 31) < 8 ? partial[t & 31] : 0.f);
}

template<bool Norm>
__global__ void convert(const __nv_bfloat162 *x, const __nv_bfloat162 *gain,
                        float eps, unsigned short *q, float *scales) {
    float2 v[4];
    float sum = 0, peak = 0;
    int base = blockIdx.x * 1024 + threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat1622float2(x[base + i * 256]);
        if (Norm) sum += v[i].x * v[i].x + v[i].y * v[i].y;
    }
    float inv = Norm ? rsqrtf(reduce_row<false>(sum) * (1.f / 2048) + eps) : 1.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (Norm) {
            float2 g = __bfloat1622float2(gain[threadIdx.x + i * 256]);
            v[i].x = (v[i].x * inv) * g.x;
            v[i].y = (v[i].y * inv) * g.y;
        }
        peak = fmaxf(peak, fmaxf(fabsf(v[i].x), fabsf(v[i].y)));
    }
    float scale = fmaxf(reduce_row<true>(peak), 1.e-12f) * (1.f / 448.f);
    if (!threadIdx.x) scales[blockIdx.x] = scale;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned short bits;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(bits)
            : "f"(__fdividef(v[i].y, scale)), "f"(__fdividef(v[i].x, scale)));
        q[base + i * 256] = bits;
    }
}

extern "C" int d1_convert(int m, const __nv_bfloat162 *x, const __nv_bfloat162 *gain,
                          float eps, unsigned short *q, float *scales, cudaStream_t stream) {
    if (gain) convert<true><<<m,256,0,stream>>>(x,gain,eps,q,scales);
    else convert<false><<<m,256,0,stream>>>(x,gain,eps,q,scales);
    return int(cudaGetLastError());
}

#include "swiglu.cu"
extern "C" void text_swiglu(int m, const unsigned *x, unsigned short *q, float *scales, cudaStream_t s) {
    swiglu<<<m, 256, 0, s>>>(x, q, scales);
}
