// d1 gate/up projection, 7680 BF16 pairs per row. Keep the products
// live across the row maximum so neither input needs a second read.
extern "C" __global__ void swiglu(const unsigned *x, unsigned short *q, float *scales) {
    constexpr int pairs = 3840, threads = 256;
    const int t = threadIdx.x;
    x += blockIdx.x * (2 * pairs);
    q += blockIdx.x * pairs;
    float2 values[pairs / threads];
    float peak = 0;
    #pragma unroll
    for (int i = 0; i < pairs / threads; ++i) {
        int j = t + i * threads;
        unsigned g = x[j], u = x[j + pairs];
        float a = __uint_as_float(g << 16), b = __uint_as_float(g & 0xffff0000u);
        float v = __fdividef(a, 1.f + expf(-a)) * __uint_as_float(u << 16);
        float w = __fdividef(b, 1.f + expf(-b)) * __uint_as_float(u & 0xffff0000u);
        values[i] = make_float2(v, w);
        peak = fmaxf(peak, fmaxf(fabsf(v), fabsf(w)));
    }
    // Positive IEEE floats have the same ordering as unsigned integers.
    __shared__ unsigned maxima[threads / 32];
    __shared__ float scale;
    unsigned m = __reduce_max_sync(0xffffffff, __float_as_uint(peak));
    if ((t & 31) == 0) maxima[t / 32] = m;
    __syncthreads();
    if (t < 32) {
        m = __reduce_max_sync(0xffffffff, t < threads / 32 ? maxima[t] : 0u);
        if (t == 0) {
            scale = fmaxf(__uint_as_float(m), 1.e-12f) * (1.f / 448.f);
            scales[blockIdx.x] = scale;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < pairs / threads; ++i) {
        float lo = __fdividef(values[i].x, scale);
        float hi = __fdividef(values[i].y, scale);
        unsigned short bits;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(bits) : "f"(hi), "f"(lo));
        q[t + i * threads] = bits;
    }
}
