// d1-Omni BF16 audio encoder. Included by text.cu for its reduction helpers.
namespace audio {
__global__ void down(const B *x, const B *w, const B *bias, B *out, int frames, int bins, bool first) {
    int t = blockIdx.x, f = blockIdx.y, c = threadIdx.x;
    float sum = float(bias[c]);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            int y = 2 * f + i - 1, u = 2 * t + j - 1;
            if (y >= 0 && y < bins && u >= 0 && u < frames) {
                int p = u * bins + y;
                sum += float(x[first ? p : p * 256 + c]) * float(w[c * 9 + i * 3 + j]);
            }
        }
    float v = float(B(sum));
    out[(t * (bins / 2) + f) * 256 + c] = B(first ? v / (1.f + expf(-v)) : v);
}

__global__ void bias_act(B *x, const B *bias, int count, int width, int act) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count)
        return;
    float v = float(B(float(x[i]) + float(bias[i % width])));
    if (act == 1)
        v /= 1.f + expf(-v);
    if (act == 2)
        v *= 0.5f * (1.f + erff(v * 0.7071067811865475f));
    x[i] = B(v);
}

// The checkpoint flattens channels before frequency.
__global__ void flatten(const B *x, B *out) {
    int t = blockIdx.x, c = threadIdx.x;
    for (int f = 0; f < 16; ++f)
        out[t * 4096 + c * 16 + f] = x[t * 4096 + f * 256 + c];
}

__global__ void norm(const B *x, const B *g, const B *bias, B *out) {
    int base = blockIdx.x * 768;
    float avg = 0, ss = 0;
    if (bias) {
        for (int j = threadIdx.x; j < 768; j += 256)
            avg += float(x[base + j]);
        avg = sum256(avg) / 768.f;
        __syncthreads();
    }
    for (int j = threadIdx.x; j < 768; j += 256) {
        float a = float(x[base + j]) - avg;
        ss += a * a;
    }
    float inv = rsqrtf(sum256(ss) / 768.f + 1.e-5f);
    for (int j = threadIdx.x; j < 768; j += 256) {
        float a = (float(x[base + j]) - avg) * inv;
        out[base + j] = bias ? B(a * float(g[j]) + float(bias[j])) : B(float(B(a)) * float(g[j]));
    }
}

__global__ void conv(const B *x, const B *w, B *out) {
    int r = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += 256) {
        float sum = 0;
        for (int i = 0; i < 3; i++)
            if (r + i >= 2) {
                const B *p = x + (r + i - 2) * 2304 + j;
                sum += float(B(float(p[0]) * float(p[1536]))) * float(w[j * 3 + i]);
            }
        out[r * 768 + j] = B(float(B(sum)) * float(x[r * 2304 + 768 + j]));
    }
}

__global__ void rotate(B *x, const B *g, int heads) {
    int t = blockIdx.x, j = threadIdx.x;
    B *p = x + (t * heads + blockIdx.y) * 96;
    float ss = 0;
    for (int i = j; i < 96; i += 32)
        ss += float(p[i]) * float(p[i]);
    float inv = rsqrtf(warp_sum(ss) / 96.f + 1.e-5f);
    for (int i = j; i < 48; i += 32) {
        float a = float(B(float(B(float(p[i]) * inv)) * float(g[i])));
        float b = float(B(float(B(float(p[i + 48]) * inv)) * float(g[i + 48])));
        float s, c;
        sincosf(t / powf(1.e6f, i / 48.f), &s, &c);
        s = float(B(s));
        c = float(B(c));
        p[i] = B(float(B(a * c)) - float(B(b * s)));
        p[i + 48] = B(float(B(b * c)) + float(B(a * s)));
    }
}

// One warp per query head. Eight heads share four KV heads and see 32 causal positions.
__global__ void attend(const B *q, const B *k, const B *v, B *out) {
    int t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x, base = (t * 8 + h) * 96;
    // Keep one score per lane instead of a dynamically indexed array per thread.
    float score = 0, peak = -INFINITY, den = 0;
    int count = min(t + 1, 32);
    for (int i = 0; i < count; i++) {
        int p = ((t - i) * 4 + h / 2) * 96;
        float dot = 0;
        for (int j = lane; j < 96; j += 32)
            dot += float(q[base + j]) * float(k[p + j]);
        float value = warp_sum(dot) * 0.102062072616f;
        if (lane == i)
            score = value;
        peak = fmaxf(peak, value);
    }
    score = expf(score - peak);
    float acc[3] = {};
    for (int i = 0; i < count; i++) {
        float weight = __shfl_sync(0xffffffff, score, i);
        den += weight;
        int p = ((t - i) * 4 + h / 2) * 96 + lane;
        for (int j = 0; j < 3; j++)
            acc[j] += weight * float(v[p + 32 * j]);
    }
    for (int j = 0; j < 3; j++)
        out[base + lane + 32 * j] = B(acc[j] / den);
}
__global__ void gate(B *x, const B *up) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float a = x[i];
    x[i] = B(float(B(a / (1.f + expf(-a)))) * float(up[i]));
}
} // namespace audio
extern "C" {
void audio_down(int t, int f, const B *x, const B *w, const B *b, B *y, cudaStream_t s) {
    audio::down<<<dim3((t + 1) / 2, f / 2), 256, 0, s>>>(x, w, b, y, t, f, f == 128);
}
void audio_bias(int n, int d, B *x, const B *b, int act, cudaStream_t s) {
    audio::bias_act<<<(n * d + 255) / 256, 256, 0, s>>>(x, b, n * d, d, act);
}
void audio_flatten(int n, const B *x, B *y, cudaStream_t s) { audio::flatten<<<n, 256, 0, s>>>(x, y); }
void audio_norm(int n, const B *x, const B *g, const B *b, B *y, cudaStream_t s) {
    audio::norm<<<n, 256, 0, s>>>(x, g, b, y);
}
void audio_conv(int n, const B *x, const B *w, B *y, cudaStream_t s) {
    audio::conv<<<n, 256, 0, s>>>(x, w, y);
}
void audio_attention(int n, B *q, B *k, const B *v, const B *qg, const B *kg, B *y, cudaStream_t s) {
    audio::rotate<<<dim3(n, 8), 32, 0, s>>>(q, qg, 8);
    audio::rotate<<<dim3(n, 4), 32, 0, s>>>(k, kg, 4);
    audio::attend<<<dim3(n, 8), 32, 0, s>>>(q, k, v, y);
}
void audio_gate(int n, B *x, const B *up, cudaStream_t s) { audio::gate<<<n * 7, 256, 0, s>>>(x, up); }
}
