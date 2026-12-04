//! Packed d1-2B text inference. One stream owns the shared workspace.
mod vision;
use crate::{gpu, projections};
use gpu::Precision;
use gpu::{cudaMalloc, cudaMemcpyAsync, cudaStreamSynchronize};
use serde_json::Value;
use std::{
    collections::HashMap,
    ffi::{c_void, CString},
    fs,
    path::Path,
    ptr::null_mut,
};
pub use vision::Picture;
type P = *mut c_void;
const INT8_WORK: usize = 256 * 15360 * 4;
pub const MAX: usize = 8192;
pub const MAX_LOGITS: usize = 262144;
extern "C" {
    fn blas_open(handle: *mut P, s: P) -> i32;
    fn blas_close(handle: P);
    fn blas_mm(
        handle: P,
        m: i32,
        n: i32,
        k: i32,
        x: P,
        w: P,
        out: P,
        stride: i32,
        add: bool,
    ) -> i32;
    fn text_int8(m: i32, x: P, gain: P, gate: bool, q: P, sc: P, s: P);
    fn project_int8(
        handle: P,
        m: i32,
        n: i32,
        k: i32,
        x: P,
        w: P,
        xs: P,
        ws: P,
        out: P,
        acc: P,
        bytes: usize,
        s: P,
    ) -> i32;
    fn text_device(sm: *mut i32) -> i32;
    fn text_rms_bf16(m: i32, x: P, gain: P, out: P, s: P);
    fn text_gate_bf16(m: i32, x: P, out: P, s: P);
    fn cublasLtCreate(handle: *mut P) -> i32;
    fn cublasLtDestroy(handle: P) -> i32;
    fn pack_weight4(src: P, dst: P, rows: i32, k: i32, total: i32, offset: i32) -> i32;
    fn project4(
        handle: P,
        m: i32,
        n: i32,
        k: i32,
        x: P,
        sc: P,
        w: P,
        y: P,
        packed: P,
        work: P,
        bytes: usize,
        stream: P,
    ) -> i32;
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
    fn text_conv(m: i32, x: P, w: P, ids: P, start: i32, out: P, s: P);
    fn text_attention(m: i32, x: P, qg: P, kg: P, ids: P, sliding: i32, start: i32, out: P, s: P);
    fn text_swiglu(m: i32, x: P, q: P, scales: P, s: P);
    fn text_readout(n: i32, h: P, g: P, table: P, ids: P, out: P, s: P);
}
#[track_caller]
fn check(status: i32) {
    assert_eq!(status, 0, "GPU operation failed");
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
        self.named(&format!("model.language_model.{name}.weight"), shape)
    }
    fn named(&self, name: &str, shape: &[usize]) -> Device {
        let key = CString::new(name).unwrap();
        let p = unsafe { gpu::weights_upload(self.0, key.as_ptr(), shape.as_ptr(), shape.len()) };
        assert!(!p.is_null(), "cannot load {name}");
        Device(p)
    }
    fn mlp4(&self, prefix: &str, names: &[&str], n: i32, k: i32) -> Matrix {
        // Two values per byte and one scale per group of 16.
        let data = Device::new((n * k * 9 / 16) as usize);
        let rows = n / names.len() as i32;
        for (i, name) in names.iter().enumerate() {
            let w = self.tensor(&format!("{prefix}.{name}"), &[rows as usize, k as usize]);
            unsafe {
                check(pack_weight4(w.0, data.0, rows, k, n, i as i32 * rows));
                check(cudaStreamSynchronize(null_mut()));
            }
        }
        Matrix { data, n, k }
    }
    fn matrix(&self, prefix: &str, names: &[&str], n: i32, k: i32, precision: Precision) -> Matrix {
        let keys: Vec<_> = names
            .iter()
            .map(|name| {
                CString::new(format!("model.language_model.{prefix}.{name}.weight")).unwrap()
            })
            .collect();
        let names: Vec<_> = keys.iter().map(|s| s.as_ptr()).collect();
        let p = unsafe {
            gpu::weights_matrix(
                self.0,
                names.as_ptr(),
                names.len(),
                n as usize,
                k as usize,
                precision,
            )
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
    fn load(f: &File, i: usize, kind: &str, precision: Precision, nvfp4: bool) -> Self {
        let prefix = format!("layers.{i}");
        let weight = |name: &str, shape: &[usize]| f.tensor(&format!("{prefix}.{name}"), shape);
        let mat = |names: &[&str], n, k| f.matrix(&prefix, names, n, k, precision);
        let mlp = |names: &[&str], n, k| {
            if nvfp4 {
                f.mlp4(&prefix, names, n, k)
            } else {
                mat(names, n, k)
            }
        };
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
            up: mlp(&["feed_forward.w1", "feed_forward.w3"], 15360, 2048),
            down: mlp(&["feed_forward.w2"], 2048, 7680),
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

struct Nvfp4 {
    handle: P,
    packed: Device,
}
impl Nvfp4 {
    const WORK: usize = 32 << 20;
    fn new() -> Self {
        let mut handle = null_mut();
        unsafe { check(cublasLtCreate(&mut handle)) };
        // The largest MLP input is 7680 wide. MAX is a multiple of the 128-row scale tile.
        Self {
            handle,
            packed: Device::new(MAX * 7680 * 9 / 16),
        }
    }
}
impl Drop for Nvfp4 {
    fn drop(&mut self) {
        unsafe {
            cublasLtDestroy(self.handle);
        }
    }
}

// Every captured graph refers to these same allocations. Requests run serially.
pub struct Engine {
    stream: P,
    graphs: HashMap<(i32, bool, i32), P>,
    path: CString,
    vision: Option<vision::Vision>,
    table: Device,
    norm: Device,
    layers: Vec<Block>,
    ids: Device,
    capacity: usize,
    h: Device,
    wide: Device,
    tmp: Device,
    q: Device,
    scale: Device,
    scratch: Device,
    nvfp4: Option<Nvfp4>,
    blas: P,
    pub sm: i32,
    precision: Precision,
    logits: Device,
}
impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            cudaStreamSynchronize(self.stream);
            for &g in self.graphs.values() {
                cudaGraphExecDestroy(g);
            }
            drop(self.vision.take());
            if !self.blas.is_null() {
                blas_close(self.blas);
            }
            cudaStreamDestroy(self.stream);
        }
    }
}
impl Engine {
    pub fn precision(&self) -> &'static str {
        match self.precision {
            Precision::Bf16 => "BF16",
            Precision::Int8 => "INT8",
            Precision::Fp8 if self.nvfp4.is_some() => "FP8+NVFP4",
            Precision::Fp8 => "FP8",
        }
    }
    pub fn recipe(&self) -> &'static str {
        match self.precision {
            Precision::Bf16 => "d1-rust-bf16-cublas",
            Precision::Int8 => "d1-rust-int8-row",
            Precision::Fp8 if self.nvfp4.is_some() => "d1-rust-fp8-row-nvfp4-mlp-4over6",
            Precision::Fp8 => "d1-rust-fp8-e4m3fn-row",
        }
    }
    pub fn load(dir: &Path) -> Self {
        let nvfp4 = std::env::var("D1_NVFP4_MLP").as_deref() == Ok("1");
        let mut sm = 0;
        unsafe { check(text_device(&mut sm)) };
        assert!(
            sm >= 80,
            "d1 needs NVIDIA compute capability 8.0 or later, found SM{sm}"
        );
        let precision = match std::env::var("D1_PRECISION").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("auto") => {
                if sm == 120 {
                    Precision::Fp8
                } else {
                    Precision::Int8
                }
            }
            Ok("bf16") => Precision::Bf16,
            Ok("int8") => Precision::Int8,
            Ok("fp8") if sm == 120 => Precision::Fp8,
            Ok("fp8") => {
                panic!("The CUTLASS FP8 kernel requires SM120, found SM{sm}. Use D1_PRECISION=auto")
            }
            _ => panic!("D1_PRECISION must be auto, bf16, int8 or fp8"),
        };
        assert!(
            !nvfp4 || precision == Precision::Fp8,
            "D1_NVFP4_MLP requires the SM120 FP8 path"
        );
        eprintln!("d1 SM{sm}, {precision:?}, NVFP4 MLP={nvfp4}");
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
                let layer = Block::load(&f, i, k.as_str().unwrap(), precision, nvfp4);
                unsafe { gpu::discard_pages(f.0) };
                layer
            })
            .collect();
        let mut stream = null_mut();
        unsafe { check(cudaStreamCreateWithFlags(&mut stream, 1)) };
        let mut blas = null_mut();
        if precision != Precision::Fp8 {
            unsafe { check(blas_open(&mut blas, stream)) };
        }
        Self {
            sm,
            precision,
            blas,
            stream,
            graphs: HashMap::new(),
            path,
            vision: None,
            layers,
            table: f.tensor("embed_tokens", &[128000, 2048]),
            norm: f.tensor("embedding_norm", &[2048]),
            ids: Device::new(4 * (1 + 4 * MAX + 2 * MAX_LOGITS)),
            capacity: 512,
            h: Device::new(512 * 2048 * 2),
            wide: Device::new(512 * 15360 * 2),
            tmp: Device::new(512 * 2048 * 2),
            q: Device::new(512 * 7680 * if precision == Precision::Bf16 { 2 } else { 1 }),
            scale: Device::new(512 * 4),
            scratch: Device::new(if nvfp4 {
                Nvfp4::WORK
            } else if precision == Precision::Int8 {
                INT8_WORK
            } else {
                1 << 20
            }),
            nvfp4: nvfp4.then(Nvfp4::new),
            logits: Device::new(MAX_LOGITS * 4),
        }
    }
    unsafe fn forward(&self, m: i32, embed: bool, start: i32) {
        let s = self.stream;
        let (h, tmp, wide, q, sc) = (self.h.0, self.tmp.0, self.wide.0, self.q.0, self.scale.0);
        let bf16 = self.precision == Precision::Bf16;
        let convert = |m, x: P, gain: P| {
            if bf16 {
                text_rms_bf16(m, x, gain, q, s);
            } else if self.precision == Precision::Int8 {
                text_int8(m, x, gain, false, q, sc, s);
            } else {
                check(projections::quantize_rows(m, x, gain, 1e-5, q, sc, s));
            }
        };
        let mm = |m, w: &Matrix, out| {
            if bf16 {
                return check(blas_mm(
                    self.blas, m, w.n, w.k, q, w.data.0, out, w.n, false,
                ));
            }
            let scales = w.data.0.add((w.n * w.k) as usize);
            if self.precision == Precision::Int8 {
                return check(project_int8(
                    self.blas,
                    m,
                    w.n,
                    w.k,
                    q,
                    w.data.0,
                    sc,
                    scales,
                    out,
                    self.scratch.0,
                    INT8_WORK,
                    s,
                ));
            }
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
        let mlp = |m, w: &Matrix, out| {
            if let Some(fp4) = &self.nvfp4 {
                check(project4(
                    fp4.handle,
                    m,
                    w.n,
                    w.k,
                    q,
                    sc,
                    w.data.0,
                    out,
                    fp4.packed.0,
                    self.scratch.0,
                    Nvfp4::WORK,
                    s,
                ));
            } else {
                mm(m, w, out);
            }
        };
        if embed {
            text_embed(m, self.ids.0, self.table.0, h, s);
        }
        for (i, l) in self.layers.iter().enumerate() {
            // The penultimate attention still needs every key and value.
            let input_start = if i + 1 == self.layers.len() { start } else { 0 };
            let output_start = if i + 2 >= self.layers.len() { start } else { 0 };
            let rows = m - input_start;
            convert(rows, h.byte_add(input_start as usize * 4096), l.norms[0].0);
            mm(rows, &l.input, wide);
            let mixed = if bf16 { q } else { tmp };
            match &l.mix {
                Mixer::Conv(w) => text_conv(rows, wide, w.0, self.ids.0, input_start, mixed, s),
                Mixer::Attention { q, k, sliding } => text_attention(
                    rows,
                    wide,
                    q.0,
                    k.0,
                    self.ids.0,
                    *sliding as i32,
                    output_start,
                    mixed,
                    s,
                ),
            }
            let m = m - output_start;
            let h = h.byte_add(output_start as usize * 4096);
            if !bf16 {
                convert(m, tmp, null_mut());
            }
            mm(m, &l.output, tmp);
            text_residual(m, h, tmp, l.norms[1].0, s);
            convert(m, h, l.norms[2].0);
            mlp(m, &l.up, wide);
            if bf16 {
                text_gate_bf16(m, wide, q, s);
            } else if self.precision == Precision::Int8 {
                text_int8(m, wide, null_mut(), true, q, sc, s);
            } else {
                text_swiglu(m, wide, q, sc, s);
            }
            mlp(m, &l.down, tmp);
            text_residual(m, h, tmp, l.norms[3].0, s);
        }
        text_readout(
            m,
            h,
            self.norm.0,
            self.table.0,
            self.ids.0,
            self.logits.0,
            s,
        );
    }
    unsafe fn capture(&self, m: i32, embed: bool, start: i32) -> P {
        let s = self.stream;
        check(cudaStreamBeginCapture(s, 0));
        self.forward(m, embed, start);
        let (mut graph, mut exec) = (null_mut(), null_mut());
        check(cudaStreamEndCapture(s, &mut graph));
        check(cudaGraphInstantiate(&mut exec, graph, 0));
        check(cudaGraphDestroy(graph));
        exec
    }
    fn reserve(&mut self, m: usize) {
        if m <= self.capacity {
            return;
        }
        // Captured graphs retain device addresses. Retire them before growing.
        for (_, g) in self.graphs.drain() {
            unsafe {
                check(cudaGraphExecDestroy(g));
            }
        }
        let n = m.next_power_of_two();
        self.h = Device::new(n * 2048 * 2);
        self.tmp = Device::new(n * 2048 * 2);
        self.wide = Device::new(n * 15360 * 2);
        self.q = Device::new(
            n * 7680
                * if self.precision == Precision::Bf16 {
                    2
                } else {
                    1
                },
        );
        self.scale = Device::new(n * 4);
        self.capacity = n;
    }
    pub fn logits(&mut self, seqs: &[&Sequence]) -> Vec<f32> {
        let len: usize = seqs.iter().map(|s| s.tokens.len()).sum();
        let count: usize = seqs.iter().map(|s| s.reads.len()).sum();
        assert!((1..=MAX).contains(&len) && (1..=MAX_LOGITS).contains(&count));
        let m = if len < 512 {
            (len.div_ceil(16) * 16).max(48)
        } else {
            len.div_ceil(128) * 128
        };
        self.reserve(m);
        let mut input = Vec::with_capacity(1 + 4 * m + 2 * count);
        input.push(count as u32);
        let mut start = 0;
        for seq in seqs {
            let end = start + seq.tokens.len() as u32;
            for &[id, group] in &seq.tokens {
                assert!(id < 128000);
                input.extend([id, start, end, group]);
            }
            start = end;
        }
        for _ in len..m {
            input.extend([0, len as u32, m as u32, 0]);
        }
        start = 0;
        for seq in seqs {
            for &[row, id] in &seq.reads {
                assert!((row as usize) < seq.tokens.len());
                let target = if id < 128000 {
                    id
                } else {
                    let local = !id;
                    assert!((local as usize) < seq.tokens.len());
                    !(start + local)
                };
                input.extend([start + row, target]);
            }
            start += seq.tokens.len() as u32;
        }
        let mut logits = vec![0f32; count];
        let m = m as i32;
        unsafe {
            check(cudaMemcpyAsync(
                self.ids.0,
                input.as_ptr().cast(),
                4 * input.len(),
                1,
                self.stream,
            ));
            // Text-only graphs retain their fused launch path. Image graphs start
            // after embedding so replay cannot overwrite projected image rows.
            let embed = seqs.iter().all(|s| s.pictures.is_empty());
            // Keep six predecessors for the final seven-tap convolution.
            // Fixed suffix sizes share graphs across all padding lengths.
            // Span pointers can read arbitrary hidden rows and need the full pass.
            let suffix = if m < 512 { 32 } else { 144 };
            let start = if m > suffix
                && seqs.len() == 1
                && matches!(self.layers.last().unwrap().mix, Mixer::Conv(_))
                && matches!(
                    self.layers[self.layers.len() - 2].mix,
                    Mixer::Attention { .. }
                )
                && seqs[0]
                    .reads
                    .iter()
                    .all(|&[row, id]| id < 128000 && row >= (m - suffix + 6) as u32)
            {
                m - suffix
            } else {
                0
            };
            let key = (m, embed, start);
            if !self.graphs.contains_key(&key) {
                let g = self.capture(m, embed, start);
                self.graphs.insert(key, g);
            }
            if !embed {
                text_embed(m, self.ids.0, self.table.0, self.h.0, self.stream);
                let mut base = 0;
                for seq in seqs {
                    for (row, picture) in &seq.pictures {
                        let tower = self.vision.get_or_insert_with(|| {
                            vision::Vision::load(&self.path, self.stream, picture.tokens() * 4)
                        });
                        tower.encode(picture, self.h.0.byte_add((base + row) * 2048 * 2));
                    }
                    base += seq.tokens.len();
                }
            }
            check(cudaGraphLaunch(self.graphs[&key], self.stream));
            check(cudaMemcpyAsync(
                logits.as_mut_ptr().cast(),
                self.logits.0,
                4 * count,
                2,
                self.stream,
            ));
            check(cudaStreamSynchronize(self.stream));
        }
        logits
    }
}

/// Tokens carry a question number (zero for shared state). Each read selects
/// a hidden row and either a vocabulary ID or a complemented local state row.
#[derive(Default)]
pub struct Sequence {
    pub pictures: Vec<(usize, std::sync::Arc<Picture>)>,
    pub tokens: Vec<[u32; 2]>,
    pub reads: Vec<[u32; 2]>,
}
