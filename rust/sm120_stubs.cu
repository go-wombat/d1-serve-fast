// The Jetson Orin build (D1_ARCH=sm87, CUDA 12) has no SM120a FP8 or NVFP4 units. The engine selects INT8 on any
// GPU but SM120 and refuses FP8 and NVFP4 before loading weights, so these only satisfy the linker and fail if called.
#include <cuda_runtime.h>
#include <cstddef>

extern "C" {
int d1_project(int, int, int, int, int, const void *, const void *, const float *, const float *, void *, void *,
               size_t, cudaStream_t) {
    return cudaErrorNotSupported;
}
int d1_convert(int, const void *, const void *, float, unsigned short *, float *, cudaStream_t) {
    return cudaErrorNotSupported;
}
void text_swiglu(int, const unsigned *, unsigned short *, float *, cudaStream_t) {}
int pack_weight4(const void *, unsigned char *, int, int, int, int) { return cudaErrorNotSupported; }
int project4(void *, int, int, int, const void *, const float *, const unsigned char *, void *, unsigned char *,
             void *, size_t, cudaStream_t) {
    return cudaErrorNotSupported;
}
}
