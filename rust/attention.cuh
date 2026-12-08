#include <cuda_fp8.h>

#include "frost.h"
#include "vision_frost.h"

// Per-tensor E4M3 scales. Each block reduces one row before updating the maximum.
template<int Width, int Stride>
__global__ void attention_max(const B *x, int shared, float *scales) {
    int r = blockIdx.x, t = blockIdx.y;
    if (!t && r >= shared)
        return;
    x += r * Stride + (t ? Width + (t - 1) * 512 : 0);
    float v = 0;
    for (int i = threadIdx.x; i < (t ? 512 : Width); i += 128)
        v = fmaxf(v, fabsf(float(x[i])));
    for (int d = 16; d; d >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, d));
    if (!(threadIdx.x & 31))
        atomicMax(reinterpret_cast<int *>(scales + t), __float_as_int(v));
}

__global__ void attention_scales(float *s) {
    for (int i = 0; i < 3; ++i)
        s[i] = fmaxf(s[i], 1e-8f) / 448.f;
    s[3] = 1.f;
}

template<int Width, int Stride>
__global__ void attention_pack(const B *x, int n, int shared, unsigned char *buf, const float *scales) {
    int r = blockIdx.x, t = blockIdx.y;
    if (!t && r >= shared)
        return;
    x += r * Stride + (t ? Width + (t - 1) * 512 : 0);
    buf += t ? shared * Width + ((t - 1) * n + r) * 512 : r * Width;
    for (int i = threadIdx.x; i < (t ? 512 : Width); i += 128)
        buf[i] = __nv_cvt_float_to_fp8(float(x[i]) / scales[t], __NV_SATFINITE, __NV_E4M3);
}

__global__ void attention_gate(const B *x, B *out) {
    int r = blockIdx.x, h = blockIdx.y, i = r * 2048 + h * 128 + threadIdx.x;
    float gate = 1.f / (1.f + expf(-float(x[r * 3088 + 3072 + h])));
    out[i] = B(float(out[i]) * gate);
}

extern "C" void *attention_open(cudaStream_t) {
    auto *module = new frost_Kernel_Module_t{};
    frost_Kernel_Module_Load(module);
    return module;
}

extern "C" void attention_close(void *handle) {
    if (!handle) return;
    auto *module = static_cast<frost_Kernel_Module_t *>(handle);
    frost_Kernel_Module_Unload(module);
    delete module;
}

// Both towers have 16 query heads and 512 key/value channels.
// Text also stores gate values after QKV and has a separately masked question suffix.
template<bool Vision>
static void attention_dense(void *handle, int n, int shared, const B *x, B *out, cudaStream_t s) {
    constexpr int dim = Vision ? 64 : 128, width = 16 * dim, stride = Vision ? 2048 : 3088;
    unsigned char *q;
    size_t bytes = size_t(shared) * width + size_t(n) * 1024;
    if (cudaMallocAsync(&q, bytes + 16, s) != cudaSuccess) abort();
    auto *k = q + shared * width, *v = k + n * 512;
    auto *scales = reinterpret_cast<float *>(q + bytes);
    cudaMemsetAsync(scales, 0, 3 * sizeof(float), s);
    attention_max<width, stride><<<dim3(n, 3), 128, 0, s>>>(x, shared, scales);
    attention_scales<<<1, 1, 0, s>>>(scales);
    attention_pack<width, stride><<<dim3(n, 3), 128, 0, s>>>(x, n, shared, q, scales);

    int32_t shape[] = {1, 16, 512 / dim, shared, n, dim};
    int64_t qs[] = {shared * width, width, dim}, ks[] = {n * 512, 512, dim}, unused[3] = {};
    using Module = std::conditional_t<Vision, vision_frost_Kernel_Module_t, frost_Kernel_Module_t>;
    auto launch = [] {
        if constexpr (Vision) return cute_dsl_vision_frost_wrapper;
        else return cute_dsl_frost_wrapper;
    }();
    constexpr float scale = Vision ? 0.18033688011112042f : 0.12751743082459868f;
    int rc = launch(static_cast<Module *>(handle), q, k, v, out, nullptr, nullptr, nullptr,
        shape, qs, ks, ks, qs, unused, 0, scale, 0, 0, scales, scales + 1, scales + 2, scales + 3, nullptr, s);
    if (rc) abort();
    if constexpr (!Vision) attention_gate<<<dim3(shared, 16), 128, 0, s>>>(x, out);
    cudaFreeAsync(q, s);
}
