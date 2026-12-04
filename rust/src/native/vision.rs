// BF16 d1-2B vision tower. One frame at a time on the language stream.
use super::*;

extern "C" {
    fn vision_input(n: i32, w: i32, rgb: P, out: P, s: P);
    fn vision_normalize(n: i32, x: P, g: P, b: P, out: P, s: P);
    fn vision_spatial(h: i32, w: i32, x: P, g: P, out: P, s: P);
    fn vision_attention(n: i32, w: i32, x: P, qg: P, kg: P, out: P, s: P);
    fn vision_silu(n: i32, gate: P, up: P, s: P);
    fn vision_project(n: i32, x: P, bias: P, width: i32, gelu: bool, s: P);
    fn vision_normalize_int8(n: i32, x: P, g: P, q: P, scales: P, s: P);
    fn vision_quantize_rows(n: i32, x: P, q: P, scales: P, s: P);
    fn vision_silu_int8(n: i32, gate: P, up: P, q: P, scales: P, s: P);
    fn vision_int8(m: i32, n: i32, k: i32, x: P, w: P, xs: P, ws: P, y: P, ldy: i32, add: bool, s: P) -> i32;
    #[cfg(d1_orin)]
    fn bf16_mm(m: i32, n: i32, k: i32, x: P, w: P, out: P, stride: i32, add: bool, s: P) -> i32;
}

pub struct Picture {
    rgb: Vec<u8>,
    h: i32,
    w: i32,
}
impl Picture {
    pub fn tokens(&self) -> usize {
        (self.h * self.w / 4) as usize
    }
    pub fn decode(item: &Value) -> Result<Self, String> {
        use base64::{engine::general_purpose::STANDARD, Engine as _};
        use image::{
            imageops::{resize, FilterType::CatmullRom},
            DynamicImage, ImageDecoder, ImageFormat, ImageReader,
        };
        let (mime, data) = if let Some(url) = item.as_str() {
            url.strip_prefix("data:")
                .and_then(|s| s.split_once(";base64,"))
                .ok_or("Expected an embedded image data URL")?
        } else {
            (
                item["content_type"]
                    .as_str()
                    .ok_or("Missing image content_type")?,
                item["base64"].as_str().ok_or("Missing image base64")?,
            )
        };
        let fmt = match mime {
            "image/jpeg" => ImageFormat::Jpeg,
            "image/png" => ImageFormat::Png,
            "image/webp" => ImageFormat::WebP,
            _ => return Err("Expected JPEG, PNG or WebP".into()),
        };
        let bytes = STANDARD.decode(data).map_err(|e| e.to_string())?;
        let mut decoder = ImageReader::with_format(std::io::Cursor::new(&bytes), fmt)
            .into_decoder()
            .map_err(|e| e.to_string())?;
        let (w, h) = decoder.dimensions();
        if w.min(h) == 0
            || u64::from(w) * u64::from(h) > 64_000_000
            || w.max(h) as f64 / w.min(h) as f64 > 200.
        {
            return Err("Invalid image dimensions".into());
        }
        let orientation = decoder.orientation().map_err(|e| e.to_string())?;
        let mut decoded = DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
        decoded.apply_orientation(orientation);
        let mut rgb = decoded.into_rgb8();
        let (w, h) = rgb.dimensions();
        // The checkpoint caps RGB area first, then rounds to 2x2 merge blocks.
        let scale = (1_638_400. / (w as f64 * h as f64)).sqrt().min(1.);
        let (w, h) = ((w as f64 * scale) as u32, (h as f64 * scale) as u32);
        if rgb.dimensions() != (w, h) {
            rgb = resize(&rgb, w, h, CatmullRom)
        }
        let round = |d: u32| ((d as f64 / 32.).round_ties_even() as u32) * 32;
        let (mut ow, mut oh) = (round(w), round(h));
        if ow * oh < 65536 {
            let scale = (65536. / (w as f64 * h as f64)).sqrt();
            let up = |d: u32| ((d as f64 * scale / 32.).ceil() as u32) * 32;
            (ow, oh) = (up(w), up(h));
        }
        if rgb.dimensions() != (ow, oh) {
            rgb = resize(&rgb, ow, oh, CatmullRom)
        }
        Ok(Self {
            rgb: rgb.into_raw(),
            h: (oh / 16) as i32,
            w: (ow / 16) as i32,
        })
    }
}
// D1_VISION_INT8 quantizes the tower's projections, not the patchifier or the projector: 1 for all, 0 for none, or a
// comma-separated list of groups among in, qkv, out, gateup and down. The Orin build quantizes the MLP by default.
enum Linear {
    Bf16(Device),
    Int8(Matrix),
}
impl Linear {
    fn int8(&self) -> bool {
        matches!(self, Linear::Int8(_))
    }
}
enum Operator {
    Conv {
        input: Linear,
        kernel: Device,
    },
    Attention {
        q: Linear,
        k: Linear,
        v: Linear,
        qg: Device,
        kg: Device,
    },
}
struct Layer {
    norm: Device,
    op: Operator,
    out: Linear,
    ffn: Device,
    gate: Linear,
    up: Linear,
    down: Linear,
}
struct Workspace {
    capacity: usize,
    rgb: Device,
    h: Device,
    x: Device,
    a: Device,
    b: Device,
    q: Device,
    scales: Device,
}
impl Workspace {
    fn new(n: usize) -> Self {
        let n = n.next_multiple_of(16);
        Self {
            capacity: n,
            rgb: Device::new(n * 768),
            h: Device::new(n * 1024 * 2),
            x: Device::new(n * 1024 * 2),
            a: Device::new(n * 3072 * 2),
            b: Device::new(n * 2560 * 2),
            q: Device::new(n * 2560),
            scales: Device::new(n * 4),
        }
    }
}
pub(super) struct Vision {
    handle: P,
    stream: P,
    work: Workspace,
    patch: Device,
    norm: Device,
    layers: Vec<Layer>,
    gain: Device,
    bias: Device,
    w1: Device,
    b1: Device,
    w2: Device,
    b2: Device,
}
impl Drop for Vision {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { blas_close(self.handle) }
        }
    }
}
impl Vision {
    pub(super) fn load(path: &CString, stream: P, n: usize) -> Self {
        let f = File(unsafe { gpu::weights_open(path.as_ptr()) });
        assert!(!f.0.is_null(), "cannot open vision checkpoint");
        // The Orin build multiplies in CUTLASS (bf16.cu) and does not load cuBLAS.
        let handle = if cfg!(d1_orin) {
            null_mut()
        } else {
            let mut handle = null_mut();
            unsafe { check(blas_open(&mut handle, stream)) };
            handle
        };
        let tower = |name: &str, shape: &[usize]| {
            f.named(&format!("model.vision_tower.{name}.weight"), shape)
        };
        let proj = |name: &str, shape: &[usize]| {
            f.named(&format!("model.multi_modal_projector.{name}"), shape)
        };
        let default = if cfg!(d1_orin) { "gateup,down" } else { "0" };
        let groups = std::env::var("D1_VISION_INT8").unwrap_or_else(|_| default.into());
        let int8 = |group: &str| groups == "1" || groups.split(',').any(|g| g == group);
        let mut layers = vec![];
        for i in 0..14 {
            let t = |name: &str, shape: &[usize]| tower(&format!("layers.{i}.{name}"), shape);
            let l = |group: &str, name: &str, n: usize, k: usize| {
                if int8(group) {
                    let name = format!("model.vision_tower.layers.{i}.{name}.weight");
                    Linear::Int8(f.matrix_named(&[name], n as i32, k as i32, Precision::Int8))
                } else {
                    Linear::Bf16(t(name, &[n, k]))
                }
            };
            let (op, out) = if i >= 2 && i % 2 == 0 {
                (
                    Operator::Attention {
                        q: l("qkv", "self_attn.q_proj", 1024, 1024),
                        k: l("qkv", "self_attn.k_proj", 512, 1024),
                        v: l("qkv", "self_attn.v_proj", 512, 1024),
                        qg: t("self_attn.q_layernorm", &[64]),
                        kg: t("self_attn.k_layernorm", &[64]),
                    },
                    l("out", "self_attn.out_proj", 1024, 1024),
                )
            } else {
                (
                    Operator::Conv {
                        input: l("in", "conv.in_proj", 3072, 1024),
                        kernel: t("conv.spatial_conv", &[1024, 1, 3, 3]),
                    },
                    l("out", "conv.out_proj", 1024, 1024),
                )
            };
            layers.push(Layer {
                norm: t("operator_norm", &[1024]),
                op,
                out,
                ffn: t("ffn_norm", &[1024]),
                gate: l("gateup", "feed_forward.w1", 2560, 1024),
                up: l("gateup", "feed_forward.w3", 2560, 1024),
                down: l("down", "feed_forward.w2", 1024, 2560),
            });
            unsafe { gpu::discard_pages(f.0) }
        }
        Self {
            handle,
            stream,
            work: Workspace::new(n),
            layers,
            patch: tower("patchifier", &[1024, 1536]),
            norm: tower("embedding_norm", &[1024]),
            gain: proj("layer_norm.weight", &[1024]),
            bias: proj("layer_norm.bias", &[1024]),
            w1: proj("linear_1.weight", &[4096, 4096]),
            b1: proj("linear_1.bias", &[4096]),
            w2: proj("linear_2.weight", &[2048, 4096]),
            b2: proj("linear_2.bias", &[2048]),
        }
    }
    // Destination is the contiguous run of image placeholders in the language hidden state.
    pub(super) unsafe fn encode(&mut self, p: &Picture, dst: P) {
        let n = p.h * p.w;
        if self.work.capacity < n as usize {
            self.work = Workspace::new(n as usize)
        }
        let s = self.stream;
        let (rgb, h, x, a, b, q, sc) = (
            self.work.rgb.0,
            self.work.h.0,
            self.work.x.0,
            self.work.a.0,
            self.work.b.0,
            self.work.q.0,
            self.work.scales.0,
        );
        let mm = |m, n, k, input, w: &Device, out, stride, add| {
            #[cfg(d1_orin)]
            let rc = bf16_mm(m, n, k, input, w.0, out, stride, add, self.stream);
            #[cfg(not(d1_orin))]
            let rc = blas_mm(self.handle, m, n, k, input, w.0, out, stride, add);
            check(rc)
        };
        // In INT8 mode a projection reads the rows last quantized into q, not its BF16 input.
        let project = |m, n, k, input, w: &Linear, out, stride, add| match w {
            Linear::Bf16(w) => mm(m, n, k, input, w, out, stride, add),
            Linear::Int8(w) => check(vision_int8(
                m, n, k, q, w.data.0, sc, w.data.0.byte_add((n * k) as usize), out, stride, add, s,
            )),
        };
        // Each norm or activation writes what its consumer reads: BF16 rows, or INT8 rows and scales.
        let norm = |gain: &Device, int8: bool| {
            if int8 {
                vision_normalize_int8(n, h, gain.0, q, sc, s)
            } else {
                vision_normalize(n, h, gain.0, null_mut(), x, s)
            }
        };
        check(cudaMemcpyAsync(
            rgb,
            p.rgb.as_ptr().cast(),
            p.rgb.len(),
            1,
            s,
        ));
        vision_input(n, p.w, rgb, a, s);
        mm(n, 1024, 1536, a, &self.patch, h, 1024, false);
        vision_normalize(n, h, self.norm.0, null_mut(), h, s);
        for layer in &self.layers {
            let mix_int8 = match &layer.op {
                Operator::Conv { input, .. } => input.int8(),
                Operator::Attention { q, .. } => q.int8(),
            };
            norm(&layer.norm, mix_int8);
            match &layer.op {
                Operator::Conv { input, kernel } => {
                    project(n, 3072, 1024, x, input, a, 3072, false);
                    vision_spatial(p.h, p.w, a, kernel.0, x, s);
                }
                Operator::Attention {
                    q: wq,
                    k: wk,
                    v: wv,
                    qg,
                    kg,
                } => {
                    project(n, 1024, 1024, x, wq, a, 2048, false);
                    project(n, 512, 1024, x, wk, a.byte_add(1024 * 2), 2048, false);
                    project(n, 512, 1024, x, wv, a.byte_add(1536 * 2), 2048, false);
                    vision_attention(n, p.w, a, qg.0, kg.0, x, s);
                }
            }
            if layer.out.int8() {
                vision_quantize_rows(n, x, q, sc, s);
            }
            project(n, 1024, 1024, x, &layer.out, h, 1024, true);
            norm(&layer.ffn, layer.gate.int8());
            project(n, 2560, 1024, x, &layer.gate, a, 2560, false);
            project(n, 2560, 1024, x, &layer.up, b, 2560, false);
            if layer.down.int8() {
                vision_silu_int8(n, a, b, q, sc, s);
            } else {
                vision_silu(n, a, b, s);
            }
            project(n, 1024, 2560, a, &layer.down, h, 1024, true);
        }
        vision_normalize(n, h, self.gain.0, self.bias.0, x, s);
        mm(n / 4, 4096, 4096, x, &self.w1, a, 4096, false);
        vision_project(n / 4, a, self.b1.0, 4096, true, s);
        mm(n / 4, 2048, 4096, a, &self.w2, dst, 2048, false);
        vision_project(n / 4, dst, self.b2.0, 2048, false, s);
    }
}
