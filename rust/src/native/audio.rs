// BF16 d1-Omni audio tower. The language and picture weights use the d1 layout.
mod features;
use super::*;

pub struct Clip {
    mel: Vec<u16>,
    pub(super) frames: usize,
}
impl Clip {
    pub fn tokens(&self) -> usize {
        self.frames.div_ceil(8)
    }
    pub fn markup(&self) -> String {
        format!(
            "<|vision_start|>{}<|vision_end|>",
            "<|audio|>".repeat(self.tokens())
        )
    }
}

extern "C" {
    fn audio_down(t: i32, f: i32, x: P, w: P, b: P, y: P, s: P);
    fn audio_bias(n: i32, d: i32, x: P, b: P, act: i32, s: P);
    fn audio_flatten(n: i32, x: P, y: P, s: P);
    fn audio_norm(n: i32, x: P, g: P, b: P, y: P, s: P);
    fn audio_conv(n: i32, x: P, w: P, y: P, s: P);
    fn audio_attention(n: i32, q: P, k: P, v: P, qg: P, kg: P, y: P, s: P);
    fn audio_gate(n: i32, x: P, up: P, s: P);
}
struct Affine {
    w: Device,
    b: Device,
}
enum Mix {
    Conv {
        input: Device,
        kernel: Device,
    },
    Attention {
        q: Device,
        k: Device,
        v: Device,
        qg: Device,
        kg: Device,
    },
}
struct Layer {
    norm: Device,
    mix: Mix,
    out: Device,
    ffn: Device,
    gate: Device,
    up: Device,
    down: Device,
}
const TILE: usize = 256;
struct Workspace {
    frames: usize,
    mel: Device,
    a: Device,
    b: Device,
    h: Device,
}
impl Workspace {
    fn new(frames: usize) -> Self {
        // Reuse the two largest downsampling buffers for the transformer and projector.
        let n = frames.div_ceil(8);
        let front = frames.min((TILE + 2) * 8);
        Self {
            frames,
            mel: Device::new(frames * 128 * 2),
            a: Device::new((front.div_ceil(2) * 64 * 256).max(n * 3584) * 2),
            b: Device::new((front.div_ceil(4) * 32 * 256).max(n * 2048) * 2),
            h: Device::new(n * 768 * 2),
        }
    }
}
pub(super) struct Audio {
    handle: P,
    stream: P,
    work: Workspace,
    conv: [Affine; 3],
    linear: [Affine; 2],
    flatten: Affine,
    layers: Vec<Layer>,
    norm: Device,
    project_norm: Affine,
    first: Affine,
    last: Affine,
}
impl Drop for Audio {
    fn drop(&mut self) {
        unsafe { blas_close(self.handle) }
    }
}
impl Audio {
    pub(super) fn load(path: &CString, stream: P, frames: usize) -> Self {
        let f = File(unsafe { gpu::weights_open(path.as_ptr()) });
        assert!(!f.0.is_null(), "cannot open audio checkpoint");
        let mut handle = null_mut();
        unsafe { check(blas_open(&mut handle, stream)) }
        let affine = |name: &str, shape: &[usize]| Affine {
            w: f.named(&format!("model.audio_{name}.weight"), shape),
            b: f.named(&format!("model.audio_{name}.bias"), &shape[..1]),
        };
        let mut layers = Vec::new();
        for i in 0..17 {
            let w = |name: &str, shape: &[usize]| {
                f.named(
                    &format!("model.audio_encoder.lfm.layers.{i}.{name}.weight"),
                    shape,
                )
            };
            let (mix, out) = if i % 3 == 2 || i >= 15 {
                (
                    Mix::Attention {
                        q: w("self_attn.q_proj", &[768, 768]),
                        k: w("self_attn.k_proj", &[384, 768]),
                        v: w("self_attn.v_proj", &[384, 768]),
                        qg: w("self_attn.q_layernorm", &[96]),
                        kg: w("self_attn.k_layernorm", &[96]),
                    },
                    w("self_attn.out_proj", &[768, 768]),
                )
            } else {
                (
                    Mix::Conv {
                        input: w("conv.in_proj", &[2304, 768]),
                        kernel: w("conv.conv", &[768, 1, 3]),
                    },
                    w("conv.out_proj", &[768, 768]),
                )
            };
            layers.push(Layer {
                norm: w("operator_norm", &[768]),
                mix,
                out,
                ffn: w("ffn_norm", &[768]),
                gate: w("feed_forward.w1", &[1792, 768]),
                up: w("feed_forward.w3", &[1792, 768]),
                down: w("feed_forward.w2", &[768, 1792]),
            });
            unsafe { gpu::discard_pages(f.0) }
        }
        Self {
            handle,
            stream,
            work: Workspace::new(frames),
            conv: ["conv_in", "conv_mid", "conv_end"]
                .map(|name| affine(&format!("encoder.downsample.{name}"), &[256, 1, 3, 3])),
            linear: ["lin_mid", "lin_end"]
                .map(|name| affine(&format!("encoder.downsample.{name}"), &[256, 256, 1, 1])),
            flatten: affine("encoder.downsample.lin_out", &[768, 4096, 1]),
            layers,
            norm: f.named("model.audio_encoder.lfm.embedding_norm.weight", &[768]),
            project_norm: affine("projector.layer_norm", &[768]),
            first: affine("projector.linear_1", &[2048, 768]),
            last: affine("projector.linear_2", &[2048, 2048]),
        }
    }

    // dst holds one language embedding per eight spectrogram frames.
    pub(super) unsafe fn encode(&mut self, clip: &Clip, dst: P) {
        if clip.frames > self.work.frames {
            self.work = Workspace::new(clip.frames)
        }
        let s = self.stream;
        let (mel, a, b, h) = (self.work.mel.0, self.work.a.0, self.work.b.0, self.work.h.0);
        let mm = |m, n, k, x, w: &Device, y, add| {
            check(blas_mm(self.handle, m, n, k, x, w.0, y, n, add))
        };
        check(cudaMemcpyAsync(
            mel,
            clip.mel.as_ptr().cast(),
            clip.mel.len() * 2,
            1,
            s,
        ));
        // Three stride-two convolutions see seven frames on either side.
        // Include one neighboring token on each side and discard its output.
        for start in (0..clip.tokens()).step_by(TILE) {
            let end = (start + TILE).min(clip.tokens());
            let left = start.saturating_sub(1);
            let mut t = (((end + 1) * 8).min(clip.frames) - left * 8) as i32;
            let mel = mel.byte_add(left * 8 * 128 * 2);
            let mut bins = 128;
            audio_down(t, bins, mel, self.conv[0].w.0, self.conv[0].b.0, a, s);
            for i in 0..2 {
                t = (t + 1) / 2;
                bins /= 2;
                let conv = &self.conv[i + 1];
                audio_down(t, bins, a, conv.w.0, conv.b.0, b, s);
                let rows = ((t + 1) / 2) * (bins / 2);
                mm(rows, 256, 256, b, &self.linear[i].w, a, false);
                audio_bias(rows, 256, a, self.linear[i].b.0, 1, s);
            }
            let count = (end - start) as i32;
            audio_flatten(count, a.byte_add((start - left) * 4096 * 2), b, s);
            mm(
                count,
                768,
                4096,
                b,
                &self.flatten.w,
                h.byte_add(start * 768 * 2),
                false,
            );
        }
        let n = clip.tokens() as i32;
        audio_bias(n, 768, h, self.flatten.b.0, 0, s);
        for l in &self.layers {
            audio_norm(n, h, l.norm.0, null_mut(), b, s);
            match &l.mix {
                Mix::Conv { input, kernel } => {
                    mm(n, 2304, 768, b, input, a, false);
                    audio_conv(n, a, kernel.0, b, s);
                }
                Mix::Attention { q, k, v, qg, kg } => {
                    let keys = a.byte_add(n as usize * 768 * 2);
                    let values = keys.byte_add(n as usize * 384 * 2);
                    mm(n, 768, 768, b, q, a, false);
                    mm(n, 384, 768, b, k, keys, false);
                    mm(n, 384, 768, b, v, values, false);
                    audio_attention(n, a, keys, values, qg.0, kg.0, b, s);
                }
            }
            mm(n, 768, 768, b, &l.out, h, true);
            audio_norm(n, h, l.ffn.0, null_mut(), b, s);
            let up = a.byte_add(n as usize * 1792 * 2);
            mm(n, 1792, 768, b, &l.gate, a, false);
            mm(n, 1792, 768, b, &l.up, up, false);
            audio_gate(n, a, up, s);
            mm(n, 768, 1792, a, &l.down, h, true);
        }
        audio_norm(n, h, self.norm.0, null_mut(), a, s);
        audio_norm(n, a, self.project_norm.w.0, self.project_norm.b.0, b, s);
        mm(n, 2048, 768, b, &self.first.w, a, false);
        audio_bias(n, 2048, a, self.first.b.0, 2, s);
        mm(n, 2048, 2048, a, &self.last.w, dst, false);
        audio_bias(n, 2048, dst, self.last.b.0, 0, s);
    }
}
