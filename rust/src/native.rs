//! Single-request d1-2B text inference. One stream owns the shared workspace.
use crate::{gpu, projections};
use gpu::{cudaMalloc, cudaMemcpyAsync, cudaStreamSynchronize};
use serde_json::Value;
use std::{
    collections::HashMap,
    ffi::{c_void, CString},
    fs,
    path::Path,
    ptr::null_mut,
};
type P = *mut c_void;
const MAX: usize = 512;
const FORMS: usize = 6;
extern "C" {
    fn cudaStreamCreateWithFlags(s: *mut P, flags: u32) -> i32;
    fn cudaStreamDestroy(s: P) -> i32;
    fn cudaStreamBeginCapture(s: P, mode: i32) -> i32;
    fn cudaStreamEndCapture(s: P, g: *mut P) -> i32;
    fn cudaGraphInstantiate(exec: *mut P, g: P, flags: u64) -> i32;
    fn cudaGraphLaunch(exec: P, s: P) -> i32;
    fn cudaGraphDestroy(g: P) -> i32;
    fn cudaGraphExecDestroy(g: P) -> i32;
    fn text_embed(m: i32, ids: P, table: P, h: P, s: P);
    fn text_residual(m: i32, h: P, x: P, gain: P, s: P);
    fn text_conv(m: i32, x: P, w: P, out: P, s: P);
    fn text_attention(m: i32, x: P, qg: P, kg: P, ids: P, sliding: i32, out: P, s: P);
    fn text_swiglu(m: i32, x: P, q: P, scales: P, s: P);
    fn text_readout(n: i32, h: P, g: P, table: P, ids: P, out: P, s: P);
}
#[track_caller]
fn check(status: i32) {
    assert_eq!(status, 0, "CUDA or CUTLASS failure");
}
struct Device(P);
impl Device {
    fn new(n: usize) -> Self {
        let mut p = null_mut();
        unsafe { check(cudaMalloc(&mut p, n)) };
        Self(p)
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        unsafe { gpu::weights_free(self.0) }
    }
}
struct File(P);
impl Drop for File {
    fn drop(&mut self) {
        unsafe { gpu::weights_close(self.0) }
    }
}
impl File {
    fn tensor(&self, name: &str, shape: &[usize]) -> Device {
        let key = CString::new(format!("model.language_model.{name}.weight")).unwrap();
        let p = unsafe { gpu::weights_upload(self.0, key.as_ptr(), shape.as_ptr(), shape.len()) };
        assert!(!p.is_null(), "cannot load {name}");
        Device(p)
    }
    fn matrix(&self, prefix: &str, names: &[&str], n: i32, k: i32) -> Matrix {
        let keys: Vec<_> = names
            .iter()
            .map(|name| {
                CString::new(format!("model.language_model.{prefix}.{name}.weight")).unwrap()
            })
            .collect();
        let names: Vec<_> = keys.iter().map(|s| s.as_ptr()).collect();
        let p = unsafe {
            gpu::weights_fp8(self.0, names.as_ptr(), names.len(), n as usize, k as usize)
        };
        assert!(!p.is_null(), "cannot load {prefix}");
        Matrix {
            data: Device(p),
            n,
            k,
        }
    }
}
struct Matrix {
    data: Device,
    n: i32,
    k: i32,
}
enum Mixer {
    Conv(Device),
    Attention { q: Device, k: Device, sliding: bool },
}
struct Block {
    mix: Mixer,
    input: Matrix,
    output: Matrix,
    up: Matrix,
    down: Matrix,
    norms: [Device; 4],
}
impl Block {
    fn load(f: &File, i: usize, kind: &str) -> Self {
        let prefix = format!("layers.{i}");
        let weight = |name: &str, shape: &[usize]| f.tensor(&format!("{prefix}.{name}"), shape);
        let mat = |names: &[&str], n, k| f.matrix(&prefix, names, n, k);
        let (mix, input, output) = match kind {
            "conv" => (
                Mixer::Conv(weight("conv.conv", &[2048, 1, 7])),
                mat(&["conv.in_proj"], 6144, 2048),
                mat(&["conv.out_proj"], 2048, 2048),
            ),
            "full_attention" | "sliding_attention" => (
                Mixer::Attention {
                    q: weight("self_attn.q_norm", &[128]),
                    k: weight("self_attn.k_norm", &[128]),
                    sliding: kind == "sliding_attention",
                },
                mat(
                    &[
                        "self_attn.q_proj",
                        "self_attn.k_proj",
                        "self_attn.v_proj",
                        "self_attn.gate_proj",
                    ],
                    3088,
                    2048,
                ),
                mat(&["self_attn.o_proj"], 2048, 2048),
            ),
            _ => panic!("unsupported layer {kind}"),
        };
        Self {
            mix,
            input,
            output,
            up: mat(&["feed_forward.w1", "feed_forward.w3"], 15360, 2048),
            down: mat(&["feed_forward.w2"], 2048, 7680),
            norms: [
                "operator_norm",
                "post_operator_norm",
                "ffn_norm",
                "post_ffn_norm",
            ]
            .map(|n| weight(n, &[2048])),
        }
    }
}

// Every captured graph refers to these same allocations. Requests run serially.
pub struct Engine {
    stream: P,
    graphs: HashMap<i32, P>,
    table: Device,
    norm: Device,
    layers: Vec<Block>,
    ids: Device,
    h: Device,
    wide: Device,
    tmp: Device,
    q: Device,
    scale: Device,
    scratch: Device,
    logits: Device,
}
impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            cudaStreamSynchronize(self.stream);
            for &g in self.graphs.values() {
                cudaGraphExecDestroy(g);
            }
            cudaStreamDestroy(self.stream);
        }
    }
}
impl Engine {
    pub fn load(dir: &Path) -> Self {
        let config: Value =
            serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
        let cfg = &config["text_config"];
        assert!(
            cfg["hidden_size"] == 2048
                && cfg["sliding_window"] == 256
                && cfg["num_hidden_layers"] == 24
                && cfg["use_sandwich_norm"] == true,
            "expected LiquidAI d1-2B"
        );
        let path =
            CString::new(dir.join("model.safetensors").as_os_str().as_encoded_bytes()).unwrap();
        let f = File(unsafe { gpu::weights_open(path.as_ptr()) });
        assert!(!f.0.is_null(), "cannot open checkpoint");
        let layers = cfg["layer_types"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, k)| {
                let layer = Block::load(&f, i, k.as_str().unwrap());
                unsafe { gpu::discard_pages(f.0) };
                layer
            })
            .collect();
        let mut stream = null_mut();
        unsafe { check(cudaStreamCreateWithFlags(&mut stream, 1)) };
        Self {
            stream,
            graphs: HashMap::new(),
            layers,
            table: f.tensor("embed_tokens", &[128000, 2048]),
            norm: f.tensor("embedding_norm", &[2048]),
            ids: Device::new(4 * (1 + MAX + FORMS)),
            h: Device::new(MAX * 2048 * 2),
            wide: Device::new(MAX * 15360 * 2),
            tmp: Device::new(MAX * 2048 * 2),
            q: Device::new(MAX * 7680),
            scale: Device::new(MAX * 4),
            scratch: Device::new(1 << 20),
            logits: Device::new(FORMS * 4),
        }
    }
    unsafe fn forward(&self, m: i32) {
        let s = self.stream;
        let (h, tmp, wide, q, sc) = (self.h.0, self.tmp.0, self.wide.0, self.q.0, self.scale.0);
        let convert = |x, gain| check(projections::quantize_rows(m, x, gain, 1e-5, q, sc, s));
        let mm = |w: &Matrix, out| {
            let scales = w.data.0.add((w.n * w.k) as usize);
            check(projections::project(
                m,
                w.n,
                w.k,
                q,
                w.data.0,
                sc,
                scales,
                out,
                self.scratch.0,
                1 << 20,
                s,
            ));
        };
        text_embed(m, self.ids.0, self.table.0, h, s);
        for l in &self.layers {
            convert(h, l.norms[0].0);
            mm(&l.input, wide);
            match &l.mix {
                Mixer::Conv(w) => text_conv(m, wide, w.0, tmp, s),
                Mixer::Attention { q, k, sliding } => {
                    text_attention(m, wide, q.0, k.0, self.ids.0, *sliding as i32, tmp, s)
                }
            }
            convert(tmp, null_mut());
            mm(&l.output, tmp);
            text_residual(m, h, tmp, l.norms[1].0, s);
            convert(h, l.norms[2].0);
            mm(&l.up, wide);
            text_swiglu(m, wide, q, sc, s);
            mm(&l.down, tmp);
            text_residual(m, h, tmp, l.norms[3].0, s);
        }
        text_readout(
            FORMS as i32,
            h,
            self.norm.0,
            self.table.0,
            self.ids.0,
            self.logits.0,
            s,
        );
    }
    unsafe fn capture(&self, m: i32) -> P {
        let s = self.stream;
        // Initialize CUTLASS and CUDA modules before the first capture.
        if self.graphs.is_empty() {
            self.forward(m);
            check(cudaStreamSynchronize(s));
        }
        check(cudaStreamBeginCapture(s, 0));
        self.forward(m);
        let (mut graph, mut exec) = (null_mut(), null_mut());
        check(cudaStreamEndCapture(s, &mut graph));
        check(cudaGraphInstantiate(&mut exec, graph, 0));
        check(cudaGraphDestroy(graph));
        exec
    }
    pub fn score(
        &mut self,
        ids: &[u32],
        forms: &[u32; FORMS],
        temperature: f64,
    ) -> Result<f64, String> {
        if ids.is_empty() || ids.len() >= MAX || ids.iter().chain(forms).any(|&x| x >= 128000) {
            return Err("Expected 1..511 d1 tokens".into());
        }
        let m = (((ids.len() / 16 + 1) * 16).max(48)) as i32;
        let mut input = [0u32; 1 + MAX + FORMS];
        input[0] = ids.len() as u32;
        input[1..1 + ids.len()].copy_from_slice(ids);
        input[1 + MAX..].copy_from_slice(forms);
        let mut logits = [0f32; FORMS];
        let mut probs = [0f64; 2];
        unsafe {
            check(cudaMemcpyAsync(
                self.ids.0,
                input.as_mut_ptr().cast(),
                std::mem::size_of_val(&input),
                1,
                self.stream,
            ));
            if !self.graphs.contains_key(&m) {
                let g = self.capture(m);
                self.graphs.insert(m, g);
            }
            check(cudaGraphLaunch(self.graphs[&m], self.stream));
            check(cudaMemcpyAsync(
                logits.as_mut_ptr().cast(),
                self.logits.0,
                4 * FORMS,
                2,
                self.stream,
            ));
            check(cudaStreamSynchronize(self.stream));
            if !crate::probabilities(
                logits.as_ptr(),
                FORMS,
                [0i64, 1, 2, 3, 4, 5].as_ptr(),
                2,
                3,
                temperature,
                probs.as_mut_ptr(),
            ) {
                return Err("Invalid d1 scores".into());
            }
        }
        Ok(probs[0])
    }
}
