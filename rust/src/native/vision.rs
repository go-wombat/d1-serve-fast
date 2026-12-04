// d1 vision tower. One frame at a time on the language stream.
use super::*;

extern "C" {
    fn vision_pack(n: i32, k: i32, x: P, q: P, sc: P, s: P);
    fn vision_int8(m: i32, n: i32, k: i32, x: P, w: P, xs: P, ws: P, y: P, add: bool, s: P) -> i32;
    fn vision_input(n: i32, w: i32, rgb: P, second: i32, out: P, s: P);
    fn vision_normalize(n: i32, x: P, g: P, b: P, out: P, s: P);
    fn vision_spatial(h: i32, w: i32, x: P, g: P, out: P, s: P);
    fn vision_attention(n: i32, w: i32, x: P, qg: P, kg: P, out: P, s: P);
    fn vision_silu(n: i32, both: P, out: P, s: P);
    fn vision_project(n: i32, x: P, bias: P, width: i32, gelu: bool, s: P);
}

fn resize(rgb: &image::RgbImage, w: u32, h: u32) -> Result<image::RgbImage, String> {
    use fast_image_resize::{
        images::{Image, ImageRef},
        FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    };
    let src = ImageRef::new(rgb.width(), rgb.height(), rgb.as_raw(), PixelType::U8x3)
        .map_err(|e| e.to_string())?;
    let mut dst = Image::new(w, h, PixelType::U8x3);
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom));
    Resizer::new()
        .resize(&src, &mut dst, &opts)
        .map_err(|e| e.to_string())?;
    Ok(image::RgbImage::from_raw(w, h, dst.into_vec()).unwrap())
}

pub struct Picture {
    rgb: Vec<u8>,
    h: i32,
    w: i32,
}
impl Picture {
    pub(super) fn pair(rgb: Vec<u8>, w: usize, h: usize) -> Self {
        Self {
            rgb,
            w: (w / 16) as i32,
            h: (h / 16) as i32,
        }
    }
    pub fn tokens(&self) -> usize {
        (self.h * self.w / 4) as usize
    }
    pub fn decode(item: &Value) -> Result<Self, String> {
        use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader};
        let (mime, bytes) = media::embedded(item)?;
        let fmt = match mime {
            "image/jpeg" => ImageFormat::Jpeg,
            "image/png" => ImageFormat::Png,
            "image/webp" => ImageFormat::WebP,
            _ => return Err("Expected JPEG, PNG or WebP".into()),
        };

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
            rgb = resize(&rgb, w, h)?
        }
        let round = |d: u32| ((d as f64 / 32.).round_ties_even() as u32) * 32;
        let (mut ow, mut oh) = (round(w), round(h));
        if ow * oh < 65536 {
            let scale = (65536. / (w as f64 * h as f64)).sqrt();
            let up = |d: u32| ((d as f64 * scale / 32.).ceil() as u32) * 32;
            (ow, oh) = (up(w), up(h));
        }
        if rgb.dimensions() != (ow, oh) {
            rgb = resize(&rgb, ow, oh)?
        }
        Ok(Self {
            rgb: rgb.into_raw(),
            h: (oh / 16) as i32,
            w: (ow / 16) as i32,
        })
    }
}
enum Operator {
    Conv { input: Matrix, kernel: Device },
    Attention { qkv: Matrix, qg: Device, kg: Device },
}
struct Layer {
    norm: Device,
    op: Operator,
    out: Matrix,
    ffn: Device,
    gate_up: Matrix,
    down: Matrix,
}
struct Int8Work {
    q: Device,
    scales: Device,
}
struct Workspace {
    int8: Option<Int8Work>,
    capacity: usize,
    rgb: Device,
    h: Device,
    x: Device,
    a: Device,
    b: Device,
}
impl Workspace {
    fn new(n: usize, int8: bool) -> Self {
        let n = n.next_multiple_of(16);
        Self {
            int8: int8.then(|| Int8Work {
                q: Device::new(n * 2560),
                scales: Device::new(n * 4),
            }),
            capacity: n,
            rgb: Device::new(n * 1536),
            h: Device::new(n * 1024 * 2),
            x: Device::new(n * 1024 * 2),
            a: Device::new(n * 5120 * 2),
            b: Device::new(n * 2560 * 2),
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
        unsafe { blas_close(self.handle) }
    }
}
impl Vision {
    pub(super) fn load(path: &CString, stream: P, n: usize, int8: bool) -> Self {
        let f = File(unsafe { gpu::weights_open(path.as_ptr()) });
        assert!(!f.0.is_null(), "cannot open vision checkpoint");
        let mut handle = null_mut();
        unsafe { check(blas_open(&mut handle, stream)) }
        let tower = |name: &str, shape: &[usize]| {
            f.named(&format!("model.vision_tower.{name}.weight"), shape)
        };
        let proj = |name: &str, shape: &[usize]| {
            f.named(&format!("model.multi_modal_projector.{name}"), shape)
        };
        let precision = if int8 {
            Precision::Int8
        } else {
            Precision::Bf16
        };
        let mut layers = vec![];
        for i in 0..14 {
            let t = |name: &str, shape: &[usize]| tower(&format!("layers.{i}.{name}"), shape);
            let matrix = |names: &[&str], rows, cols| {
                f.matrix(
                    &format!("model.vision_tower.layers.{i}"),
                    names,
                    rows,
                    cols,
                    precision,
                )
            };
            let (op, out) = if i >= 2 && i % 2 == 0 {
                (
                    Operator::Attention {
                        qkv: matrix(
                            &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                            2048,
                            1024,
                        ),
                        qg: t("self_attn.q_layernorm", &[64]),
                        kg: t("self_attn.k_layernorm", &[64]),
                    },
                    matrix(&["self_attn.out_proj"], 1024, 1024),
                )
            } else {
                (
                    Operator::Conv {
                        input: matrix(&["conv.in_proj"], 3072, 1024),
                        kernel: t("conv.spatial_conv", &[1024, 1, 3, 3]),
                    },
                    matrix(&["conv.out_proj"], 1024, 1024),
                )
            };
            layers.push(Layer {
                norm: t("operator_norm", &[1024]),
                op,
                out,
                ffn: t("ffn_norm", &[1024]),
                gate_up: matrix(&["feed_forward.w1", "feed_forward.w3"], 5120, 1024),
                down: matrix(&["feed_forward.w2"], 1024, 2560),
            });
            unsafe { gpu::discard_pages(f.0) }
        }
        Self {
            handle,
            stream,
            work: Workspace::new(n, int8),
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
    // Destination is the contiguous run of image or video placeholders.
    pub(super) unsafe fn encode(&mut self, p: &Picture, dst: P) {
        let n = p.h * p.w;
        if self.work.capacity < n as usize {
            self.work = Workspace::new(n as usize, self.work.int8.is_some())
        }
        let s = self.stream;
        let (rgb, h, x, a, b) = (
            self.work.rgb.0,
            self.work.h.0,
            self.work.x.0,
            self.work.a.0,
            self.work.b.0,
        );
        let mm = |m, n, k, input, w: &Device, out, stride, add| {
            check(blas_mm(self.handle, m, n, k, input, w.0, out, stride, add))
        };
        let project = |w: &Matrix, input: P, out: P, add: bool| {
            let Some(work) = &self.work.int8 else {
                return mm(n, w.n, w.k, input, &w.data, out, w.n, add);
            };
            vision_pack(n, w.k, input, work.q.0, work.scales.0, s);
            check(vision_int8(
                n,
                w.n,
                w.k,
                work.q.0,
                w.data.0,
                work.scales.0,
                w.data.0.byte_add((w.n * w.k) as usize),
                out,
                add,
                s,
            ));
        };
        check(cudaMemcpyAsync(
            rgb,
            p.rgb.as_ptr().cast(),
            p.rgb.len(),
            1,
            s,
        ));
        vision_input(
            n,
            p.w,
            rgb,
            if p.rgb.len() == n as usize * 768 {
                0
            } else {
                n * 768
            },
            a,
            s,
        );
        mm(n, 1024, 1536, a, &self.patch, h, 1024, false);
        vision_normalize(n, h, self.norm.0, null_mut(), h, s);
        for layer in &self.layers {
            vision_normalize(n, h, layer.norm.0, null_mut(), x, s);
            match &layer.op {
                Operator::Conv { input, kernel } => {
                    project(input, x, a, false);
                    vision_spatial(p.h, p.w, a, kernel.0, x, s);
                }
                Operator::Attention { qkv, qg, kg } => {
                    project(qkv, x, a, false);
                    vision_attention(n, p.w, a, qg.0, kg.0, x, s);
                }
            }
            project(&layer.out, x, h, true);
            vision_normalize(n, h, layer.ffn.0, null_mut(), x, s);
            project(&layer.gate_up, x, a, false);
            vision_silu(n, a, b, s);
            project(&layer.down, b, h, true);
        }
        vision_normalize(n, h, self.gain.0, self.bias.0, x, s);
        mm(n / 4, 4096, 4096, x, &self.w1, a, 4096, false);
        vision_project(n / 4, a, self.b1.0, 4096, true, s);
        mm(n / 4, 2048, 4096, a, &self.w2, dst, 2048, false);
        vision_project(n / 4, dst, self.b2.0, 2048, false, s);
    }
}
