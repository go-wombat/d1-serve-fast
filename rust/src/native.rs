//! Packed d1-2B text inference. One stream owns the shared workspace.
mod audio;
pub use audio::Clip;
mod input;
mod media;
mod offload;
mod settings;
mod vision;
use offload::{Pager, Vocabulary};
pub use settings::SETTINGS;
use crate::{gpu, projections};
use gpu::{cudaMemcpyAsync, cudaStreamSynchronize, Checkpoint, Device, Precision};
pub use input::Sequence;
use input::VOCAB;
use serde_json::Value;
use std::{
    collections::HashMap,
    ffi::c_void,
    fs,
    path::{Path, PathBuf},
    ptr::null_mut,
};
pub use vision::Picture;
type P = *mut c_void;
pub const MAX: usize = 128_000;
const MLP_ROWS: usize = 8192;
const CONV_ROWS: usize = 4096;
const CONV_HISTORY: usize = 6;
pub const MAX_LOGITS: usize = 262144;
const HIDDEN_BYTES: usize = 2048 * size_of::<u16>();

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
    fn project_int8(m: i32, n: i32, k: i32, x: P, w: P, xs: P, ws: P, out: P, s: P) -> i32;
    fn cudaSetDevice(device: i32) -> i32;
    fn text_device(sm: *mut i32) -> i32;
    fn text_cache_workspace(stream: P, device: i32, base: P, bytes: usize) -> i32;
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
    fn attention_open(stream: P) -> P;
    fn attention_close(attention: P);
    fn text_attention(
        m: i32,
        x: P,
        qg: P,
        kg: P,
        ids: P,
        sliding: i32,
        start: i32,
        out: P,
        s: P,
        attention: P,
        n: i32,
        shared: i32,
    );
    fn text_swiglu(m: i32, x: P, q: P, scales: P, s: P);
    fn text_readout(n: i32, h: P, g: P, table: P, ids: P, out: P, s: P);
}
#[track_caller]
fn check(status: i32) {
    assert_eq!(status, 0, "GPU operation failed");
}
impl Checkpoint {
    fn tensor(&self, name: &str, shape: &[usize]) -> Device {
        self.named(&format!("model.language_model.{name}.weight"), shape)
    }
    fn named(&self, name: &str, shape: &[usize]) -> Device {
        unsafe { gpu::weights_upload(self, name, shape) }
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
            .map(|name| format!("{prefix}.{name}.weight"))
            .collect();
        let data = unsafe { gpu::weights_matrix(self, &keys, n as usize, k as usize, precision) };
        Matrix { data, n, k }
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
    fn load(f: &Checkpoint, i: usize, kind: &str, precision: Precision, nvfp4: bool) -> Self {
        let prefix = format!("layers.{i}");
        let weight = |name: &str, shape: &[usize]| f.tensor(&format!("{prefix}.{name}"), shape);
        let mat = |names: &[&str], n, k| {
            f.matrix(
                &format!("model.language_model.{prefix}"),
                names,
                n,
                k,
                precision,
            )
        };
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
    fn new(tile: usize) -> Self {
        let mut handle = null_mut();
        unsafe { check(cublasLtCreate(&mut handle)) };
        // The largest MLP input is 7680 wide. The chunk is a multiple of the 128-row scale tile.
        Self {
            handle,
            packed: Device::new(tile * 7680 * 9 / 16),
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

fn mlp_chunk(compact: bool) -> usize {
    SETTINGS.chunk.unwrap_or(if compact { 2048 } else { MLP_ROWS })
}

fn capacity(rows: usize, compact: bool) -> usize {
    if compact { rows.next_multiple_of(512) } else { rows.next_power_of_two() }.min(MAX)
}

// The placement estimate and the actual allocations use the same buffer sizes.
fn workspace(n: usize, tile: usize, compact: bool, precision: Precision) -> [usize; 5] {
    let tile = n.min(tile);
    let conv = if compact { n.min(CONV_ROWS + CONV_HISTORY) } else { n };
    let width = if precision == Precision::Bf16 { 2 } else { 1 };
    [
        n * HIDDEN_BYTES,
        n * HIDDEN_BYTES,
        (conv * 6144).max(n * 3088).max(tile * 15360) * 2,
        (n * 2048).max(tile * 7680) * width,
        n * 4,
    ]
}

// Only the first two convolutions are independent of the questions.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum Prefix {
    None,
    Save(usize),
    Reuse(usize),
}

// Each field changes the kernels or buffer offsets recorded during capture.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct GraphKey {
    rows: i32,
    has_media: bool,
    suffix_start: i32,
    prefix: Prefix,
}

// Every captured graph refers to these same allocations. Requests run serially.
pub struct Engine {
    attention: P,
    stream: P,
    graphs: HashMap<GraphKey, P>,
    path: PathBuf,
    vision: Option<vision::Vision>,
    audio: Option<audio::Audio>,
    table: Vocabulary,
    pager: Option<Pager>,
    pub tile: usize,
    pub compact: bool,
    pub ram_layers: usize,
    pub idle_secs: u64,
    norm: Device,
    layers: Vec<Block>,
    ids: Device,
    capacity: usize,
    storage: Device,
    cached: bool,
    saved: Device,
    prefix: Vec<[u32; 2]>,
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
            drop(self.audio.take());
            attention_close(self.attention);
            if !self.blas.is_null() {
                blas_close(self.blas);
            }
            cudaStreamDestroy(self.stream);
        }
    }
}
impl Engine {
    // D1_VISION_INT8 picks the vision tower's INT8 projections: 1 for all, 0 for none, or a comma-separated list of
    // groups among in, qkv, out, gateup and down. SM80, SM86, SM89 and SM120 quantize all of them by default (pictures
    // 10-25% faster on an A100, A40 and RTX 4090; no gain on an H100), the Orin build its MLP.
    pub fn vision_int8(&self) -> String {
        std::env::var("D1_VISION_INT8").unwrap_or_else(|_| {
            if cfg!(d1_orin) {
                "gateup,down".into()
            } else if matches!(self.sm, 80 | 86 | 89 | 120) && self.precision != Precision::Bf16 {
                "1".into()
            } else {
                "0".into()
            }
        })
    }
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
        unsafe {
            check(cudaSetDevice(SETTINGS.gpu));
            check(text_device(&mut sm));
        }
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
        let path = dir.join("model.safetensors");
        let f = Checkpoint::open(&path).expect("cannot open checkpoint");
        let omni = config["audio_encoder_config"].is_object();
        assert!(omni || SETTINGS.audio != "preload", "D1_AUDIO=preload requires d1-Omni-2B");
        let (compact, ram_layers) = offload::placement(&f, precision, nvfp4);
        let tile = mlp_chunk(compact);
        let idle_secs = SETTINGS.idle_secs.unwrap_or(if compact { 10 } else { 0 });
        eprintln!("d1 GPU {}, compact={compact}, RAM layers={ram_layers}, MLP chunk={tile}", SETTINGS.gpu);
        let mut pager = Pager::new(ram_layers, precision, nvfp4);
        let table = Vocabulary::load(&f, compact);
        let layers = cfg["layer_types"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, k)| {
                let mut layer = Block::load(&f, i, k.as_str().unwrap(), precision, nvfp4);
                if let Some(p) = &mut pager {
                    unsafe { p.store(i, &mut layer) };
                }
                f.discard_pages();
                layer
            })
            .collect();
        let mut stream = null_mut();
        unsafe { check(cudaStreamCreateWithFlags(&mut stream, 1)) };
        let mut blas = null_mut();
        if precision == Precision::Bf16 {
            unsafe { check(blas_open(&mut blas, stream)) };
        }
        let attention = if std::env::var("D1_FP8_ATTENTION").as_deref() == Ok("1") {
            assert_eq!(sm, 120, "D1_FP8_ATTENTION requires SM120");
            let handle = unsafe { attention_open(stream) };
            assert!(!handle.is_null(), "Build with D1_FROST_DIR for D1_FP8_ATTENTION");
            eprintln!("d1 cuDNN FROST FP8 attention enabled for long single requests");
            handle
        } else {
            null_mut()
        };
        let mut engine = Self {
            attention,
            sm,
            precision,
            blas,
            stream,
            graphs: HashMap::new(),
            path,
            vision: None,
            audio: None,
            layers,
            table,
            pager,
            tile,
            compact,
            ram_layers,
            idle_secs,
            norm: f.tensor("embedding_norm", &[2048]),
            ids: Device::new(size_of::<u32>() * input::words(MAX, MAX_LOGITS)),
            capacity: 0,
            storage: Device::view(null_mut()),
            cached: false,
            saved: Device::view(null_mut()),
            prefix: Vec::new(),
            h: Device::view(null_mut()),
            wide: Device::view(null_mut()),
            tmp: Device::view(null_mut()),
            q: Device::view(null_mut()),
            scale: Device::view(null_mut()),
            scratch: Device::new(if nvfp4 { Nvfp4::WORK } else { 1 << 20 }),
            nvfp4: nvfp4.then(|| Nvfp4::new(tile)),
            logits: Device::new(MAX_LOGITS * 4),
        };
        engine.reserve(512);
        if SETTINGS.vision == "preload" {
            engine.vision = Some(vision::Vision::load(&engine.path, stream, 16, &engine.vision_int8()));
        }
        if SETTINGS.audio == "preload" {
            engine.audio = Some(audio::Audio::load(&engine.path, stream, 8));
        }
        if SETTINGS.warmup {
            engine.warmup();
        }
        engine
    }

    // Capture the common short text shapes with and without suffix pruning.
    fn warmup(&mut self) {
        for rows in (48usize..=128).step_by(16) {
            let len = rows.min(SETTINGS.max_tokens);
            let mut seq = Sequence {
                tokens: vec![[0, 1]; len],
                reads: vec![[0, 0]],
                ..Sequence::default()
            };
            self.logits(&[&seq]);
            if len > 16 {
                seq.reads[0][0] = (len - 1) as u32;
                self.logits(&[&seq]);
            }
            if len == SETTINGS.max_tokens {
                break;
            }
        }
    }
    unsafe fn convert(&self, rows: i32, x: P, gain: P) {
        let (q, sc, s) = (self.q.0, self.scale.0, self.stream);
        match self.precision {
            Precision::Bf16 => text_rms_bf16(rows, x, gain, q, s),
            Precision::Int8 => text_int8(rows, x, gain, false, q, sc, s),
            Precision::Fp8 => check(projections::quantize_rows(rows, x, gain, 1e-5, q, sc, s)),
        }
    }

    unsafe fn gate(&self, rows: i32) {
        let (wide, q, sc, s) = (self.wide.0, self.q.0, self.scale.0, self.stream);
        match self.precision {
            Precision::Bf16 => text_gate_bf16(rows, wide, q, s),
            Precision::Int8 => text_int8(rows, wide, null_mut(), true, q, sc, s),
            Precision::Fp8 => text_swiglu(rows, wide, q, sc, s),
        }
    }

    unsafe fn project(&self, m: i32, w: &Matrix, out: P, fp4: Option<&Nvfp4>) {
        let (q, sc, s) = (self.q.0, self.scale.0, self.stream);
        if let Some(fp4) = fp4 {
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
        } else if self.precision == Precision::Bf16 {
            check(blas_mm(
                self.blas, m, w.n, w.k, q, w.data.0, out, w.n, false,
            ));
        } else {
            let scales = w.data.0.add((w.n * w.k) as usize);
            if self.precision == Precision::Int8 {
                return check(project_int8(m, w.n, w.k, q, w.data.0, sc, scales, out, s));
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
        }
    }

    unsafe fn forward(&self, key: GraphKey, dense: (i32, i32)) {
        let rows = key.rows;
        let start = key.suffix_start;
        let s = self.stream;
        let (h, tmp, wide, q) = (self.h.0, self.tmp.0, self.wide.0, self.q.0);
        let bf16 = self.precision == Precision::Bf16;
        if !key.has_media {
            text_embed(rows, self.ids.0, self.table.data.0, h, s);
        }
        if let Some(p) = &self.pager {
            p.first(s);
        }
        // Two seven-tap convolutions need 12 preceding rows. Keep 16 for alignment.
        let overlap_start = match key.prefix {
            Prefix::Reuse(n) => n as i32 - 16,
            _ => 0,
        };
        for (i, l) in self.layers.iter().enumerate() {
            if let Some(p) = &self.pager {
                p.begin(2 * i, s);
            }
            if i == 2 {
                match key.prefix {
                    Prefix::Save(n) => {
                        check(cudaMemcpyAsync(self.saved.0, h, n * HIDDEN_BYTES, 3, s))
                    }
                    Prefix::Reuse(n) => {
                        check(cudaMemcpyAsync(h, self.saved.0, n * HIDDEN_BYTES, 3, s))
                    }
                    Prefix::None => (),
                }
            }
            let skip = if i < 2 { overlap_start } else { 0 };
            // The penultimate attention still needs every key and value.
            let input_start = if i + 1 == self.layers.len() {
                start
            } else {
                skip
            };
            let output_start = if i + 2 >= self.layers.len() {
                start
            } else {
                skip
            };
            let input_rows = rows - input_start;
            let mixed = if bf16 { q } else { tmp };
            let chunk = if self.compact && matches!(l.mix, Mixer::Conv(_)) {
                CONV_ROWS as i32
            } else {
                input_rows
            };
            // A convolution needs six earlier rows. Work backwards so the next
            // tile overwrites the incomplete results at the left edge.
            let mut end = input_rows;
            while end > 0 {
                let first = (end - chunk).max(0);
                let lo = (first - CONV_HISTORY as i32).max(0);
                let n = end - lo;
                self.convert(
                    n,
                    h.byte_add((input_start + lo) as usize * HIDDEN_BYTES),
                    l.norms[0].0,
                );
                self.project(n, &l.input, wide, None);
                match &l.mix {
                    Mixer::Conv(w) => text_conv(
                        n,
                        wide,
                        w.0,
                        self.ids.0,
                        input_start + lo,
                        mixed.byte_add(lo as usize * HIDDEN_BYTES),
                        s,
                    ),
                    Mixer::Attention { q, k, sliding } => text_attention(
                        n,
                        wide,
                        q.0,
                        k.0,
                        self.ids.0,
                        *sliding as i32,
                        output_start,
                        mixed,
                        s,
                        self.attention,
                        dense.0,
                        dense.1,
                    ),
                }
                end = first;
            }
            let output_rows = rows - output_start;
            let output_h = h.byte_add(output_start as usize * HIDDEN_BYTES);
            if !bf16 {
                self.convert(output_rows, tmp, null_mut());
            }
            self.project(output_rows, &l.output, tmp, None);
            text_residual(output_rows, output_h, tmp, l.norms[1].0, s);
            if let Some(p) = &self.pager {
                p.end(2 * i, s);
                p.begin(2 * i + 1, s);
            }
            // Only the mixer needs all rows at once. Reuse its scratch for each MLP tile.
            for offset in (0..output_rows as usize).step_by(self.tile) {
                let n = self.tile.min(output_rows as usize - offset) as i32;
                let dst = output_h.byte_add(offset * HIDDEN_BYTES);
                self.convert(n, dst, l.norms[2].0);
                self.project(n, &l.up, wide, self.nvfp4.as_ref());
                self.gate(n);
                self.project(n, &l.down, tmp, self.nvfp4.as_ref());
                text_residual(n, dst, tmp, l.norms[3].0, s);
            }
            if let Some(p) = &self.pager {
                p.end(2 * i + 1, s);
            }
        }
        text_readout(
            rows,
            h,
            self.norm.0,
            self.table.data.0,
            self.ids.0,
            self.logits.0,
            s,
        );
    }
    fn graph(&mut self, key: GraphKey) -> P {
        if let Some(&exec) = self.graphs.get(&key) {
            return exec;
        }
        let (mut graph, mut exec) = (null_mut(), null_mut());
        unsafe {
            check(cudaStreamBeginCapture(self.stream, 0));
            self.forward(key, (0, 0));
            check(cudaStreamEndCapture(self.stream, &mut graph));
            check(cudaGraphInstantiate(&mut exec, graph, 0));
            check(cudaGraphDestroy(graph));
        }
        self.graphs.insert(key, exec);
        exec
    }
    pub fn mlp_cache_bytes(&self) -> usize {
        self.pager.as_ref().map_or(0, Pager::cache_bytes)
    }

    fn large_workspace(&self) -> bool {
        self.capacity >= 8192 && (self.compact || self.idle_secs > 0)
    }

    pub fn can_trim(&self) -> bool {
        self.large_workspace() || self.mlp_cache_bytes() != 0
    }

    pub fn trim_workspace(&mut self) {
        if self.mlp_cache_bytes() != 0 {
            self.clear_graphs();
            self.pager.as_mut().unwrap().bind_cache(&mut self.layers, false);
        }
        if self.large_workspace() {
            self.reserve(512);
        }
    }

    // Captured graphs retain both weight and workspace addresses.
    fn clear_graphs(&mut self) {
        for (_, g) in self.graphs.drain() {
            unsafe { check(cudaGraphExecDestroy(g)); }
        }
    }

    fn reserve(&mut self, m: usize) {
        let cache = m <= 512 && self.precision == Precision::Fp8
            && self.nvfp4.is_none() && self.ram_layers == 0;
        if m > self.capacity || (self.large_workspace() && m <= 512) {
            self.clear_graphs();
            if self.capacity < SETTINGS.prefix_tokens || m < self.capacity {
                self.saved = Device::view(null_mut());
                self.prefix.clear();
            }
            self.capacity = capacity(m, self.compact);
            let sizes = workspace(self.capacity, self.tile, self.compact, self.precision);
            self.storage = Device::view(null_mut());
            self.storage = Device::new(sizes.iter().sum());
        } else if cache == self.cached {
            return;
        }
        // Pack short graphs into the same L2 window even after a long input.
        // Each graph captures its own offsets. Only reallocation invalidates them.
        let n = if cache { 512 } else { self.capacity };
        let mut bytes = 0;
        [self.h, self.tmp, self.wide, self.q, self.scale] =
            workspace(n, self.tile, self.compact, self.precision).map(|size| {
                let view = Device::view(self.storage.0.wrapping_byte_add(bytes));
                bytes += size;
                view
            });
        if cache || self.cached {
            let window = if cache { bytes } else { 0 };
            unsafe { check(text_cache_workspace(self.stream, SETTINGS.gpu, self.storage.0, window)) };
        }
        self.cached = cache;
    }
    fn suffix_start(&self, rows: usize, seqs: &[&Sequence]) -> i32 {
        // Only the final attention + convolution pair can use this shortcut.
        let [.., attention, conv] = self.layers.as_slice() else {
            return 0;
        };
        if !matches!(attention.mix, Mixer::Attention { .. }) || !matches!(conv.mix, Mixer::Conv(_))
        {
            return 0;
        }
        // Keep the six rows of convolution history before the earliest read
        // across the packed sequences. Span pointers still need the full pass.
        let mut base = 0;
        let mut first = rows;
        for seq in seqs {
            for &[row, id] in &seq.reads {
                if id >= VOCAB {
                    return 0;
                }
                first = first.min(base + row as usize);
            }
            base += seq.tokens.len();
        }
        let step = if rows < 512 { 16 } else { 128 };
        (first.saturating_sub(6) / step * step) as i32
    }

    fn embed_media(&mut self, rows: i32, seqs: &[&Sequence]) {
        // Media graphs start after embedding so replay preserves projected rows.
        unsafe { text_embed(rows, self.ids.0, self.table.data.0, self.h.0, self.stream) };
        let mut base = 0;
        for seq in seqs {
            for (row, picture) in &seq.pictures {
                let int8 = self.vision_int8();
                let tower = self.vision.get_or_insert_with(|| {
                    vision::Vision::load(&self.path, self.stream, picture.tokens() * 4, &int8)
                });
                let dst = unsafe { self.h.0.byte_add((base + row) * HIDDEN_BYTES) };
                unsafe { tower.encode(picture, dst, seq.binary_only) };
            }
            for (row, clip) in &seq.audio {
                let encoder = self.audio.get_or_insert_with(|| {
                    audio::Audio::load(&self.path, self.stream, clip.frames)
                });
                unsafe { encoder.encode(clip, self.h.0.byte_add((base + row) * HIDDEN_BYTES)) };
            }
            base += seq.tokens.len();
        }
    }

    fn text_prefix(&mut self, seqs: &[&Sequence]) -> Prefix {
        let [seq] = seqs else { return Prefix::None };
        if !seq.pictures.is_empty()
            || !seq.audio.is_empty()
            || !self.layers[..2]
                .iter()
                .all(|l| matches!(l.mix, Mixer::Conv(_)))
        {
            return Prefix::None;
        }
        let shared = seq
            .tokens
            .iter()
            .take(SETTINGS.prefix_tokens)
            .take_while(|row| row[1] == 0)
            .count();
        let n = shared / 128 * 128;
        if n < 512 {
            return Prefix::None;
        }
        if self.prefix == seq.tokens[..n] {
            return Prefix::Reuse(n);
        }
        if self.saved.0.is_null() {
            self.saved = Device::new(self.capacity.min(SETTINGS.prefix_tokens) * HIDDEN_BYTES);
        }
        self.prefix.clear();
        self.prefix.extend_from_slice(&seq.tokens[..n]);
        Prefix::Save(n)
    }

    pub fn logits(&mut self, seqs: &[&Sequence]) -> Vec<f32> {
        let (rows, read_count, input) = input::pack(seqs);
        self.reserve(rows);
        // Only a single sequence has one dense state prefix. Keep packed masks intact.
        let dense = match seqs {
            [seq] if !self.attention.is_null() && seq.tokens.len() >= 16384 => (
                seq.tokens.len() as i32,
                seq.tokens.iter().take_while(|row| row[1] == 0).count() as i32,
            ),
            _ => (0, 0),
        };
        let key = GraphKey {
            rows: rows as i32,
            has_media: seqs
                .iter()
                .any(|s| !s.pictures.is_empty() || !s.audio.is_empty()),
            suffix_start: self.suffix_start(rows, seqs),
            prefix: self.text_prefix(seqs),
        };
        // Fill on the ordinary first forward pass. Only capture replays once
        // all cached projections are valid, so the graph contains no MLP copies.
        let filling = SETTINGS.mlp_cache && self.ram_layers > 1 && self.mlp_cache_bytes() == 0;
        if let Some(pager) = &mut self.pager {
            if filling {
                pager.bind_cache(&mut self.layers, true);
            }
            // Larger GEMMs overlap better with DMA. Filling the cache is more
            // transfer-bound than replay, which only reads the mixer weights.
            let copy_limit = if filling { 512 } else { 128 };
            pager.sm_copy = SETTINGS.mlp_cache && self.sm == 120 && rows <= copy_limit;
        }
        // The FROST launch depends on exact document and question boundaries.
        let graph = (SETTINGS.graphs && !filling && dense.1 == 0).then(|| self.graph(key));
        let mut logits = vec![0f32; read_count];
        // Both host buffers live until the stream finishes the copies.
        unsafe {
            check(cudaMemcpyAsync(
                self.ids.0,
                input.as_ptr().cast(),
                input.len() * size_of::<u32>(),
                1,
                self.stream,
            ));
        }
        if key.has_media {
            self.embed_media(key.rows, seqs);
        }
        unsafe {
            if let Some(graph) = graph {
                check(cudaGraphLaunch(graph, self.stream));
            } else {
                self.forward(key, dense);
            }
            check(cudaMemcpyAsync(
                logits.as_mut_ptr().cast(),
                self.logits.0,
                logits.len() * size_of::<f32>(),
                2,
                self.stream,
            ));
            check(cudaStreamSynchronize(self.stream));
        }
        if filling {
            self.pager.as_mut().unwrap().warm = true;
        }
        logits
    }
}
