//! Stream selected d1 projections from pinned RAM.
use super::*;

extern "C" {
    fn d1_fetch_weights(dst: P, src: P, bytes: usize, stream: P) -> i32;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn cudaFreeHost(p: P) -> i32;
    fn cudaMallocHost(p: *mut P, n: usize) -> i32;
    fn cudaMemcpy(dst: P, src: *const c_void, n: usize, kind: i32) -> i32;
    fn cudaEventCreateWithFlags(e: *mut P, flags: u32) -> i32;
    fn cudaEventRecord(e: P, s: P) -> i32;
    fn cudaStreamWaitEvent(s: P, e: P, flags: u32) -> i32;
    fn cudaEventDestroy(e: P) -> i32;
}
// One slot for each half of the largest layer, including row scales.
fn slots(precision: Precision, nvfp4: bool) -> [usize; 2] {
    let matrix = |n: usize, k: usize| match precision {
        Precision::Bf16 => n * k * 2,
        _ => n * (k + 4),
    };
    let mixer = matrix(6144, 2048) + matrix(2048, 2048);
    let mlp = if nvfp4 {
        3 * 7680 * 2048 * 9 / 16
    } else {
        matrix(15360, 2048) + matrix(2048, 7680)
    };
    [mixer, mlp]
}

fn streamed(i: usize, count: usize) -> bool {
    (i + 1) * count / 24 != i * count / 24
}

// Try full GPU, then a host vocabulary, then the fewest streamed layers.
// Budget for the configured context and enabled encoder weights at startup.
pub(super) fn placement(f: &Checkpoint, precision: Precision, nvfp4: bool) -> (bool, usize) {
    let preset = match SETTINGS.memory.as_str() {
        "auto" | "gpu" | "fast" => 0,
        "balanced" => 12,
        "minimal" => 24,
        _ => panic!("D1_MEMORY must be auto, gpu, fast, balanced or minimal"),
    };
    if SETTINGS.memory != "auto" || SETTINGS.layers.is_some() {
        let layers = SETTINGS.layers.unwrap_or(preset);
        return (layers > 0 || !matches!(SETTINGS.memory.as_str(), "auto" | "gpu"), layers);
    }
    // On Jetson, pinned RAM and GPU buffers use the same physical memory.
    if cfg!(d1_orin) && SETTINGS.vram_mib == 0 {
        return (false, 0);
    }
    let (mut free, mut total) = (0, 0);
    unsafe { check(cudaMemGetInfo(&mut free, &mut total)) };
    // Leave room for CUDA graphs and library allocations outside d1's buffers.
    let mut budget = free.saturating_sub(64 << 20);
    if SETTINGS.vram_mib != 0 {
        budget = budget.min(SETTINGS.vram_mib * (1 << 20));
    }
    let mut fixed = 4 * (input::words(MAX, MAX_LOGITS) + MAX_LOGITS);
    let mut weights = [0usize; 24];
    for (name, t) in f.metadata.tensors() {
        let bytes = t.data_offsets.1 - t.data_offsets.0;
        if let Some(key) = name.strip_prefix("model.language_model.layers.") {
            if let &[n, k] = t.shape.as_slice() {
                let i: usize = key.split('.').next().unwrap().parse().unwrap();
                weights[i] += if nvfp4 && key.contains(".feed_forward.") {
                    n * k * 9 / 16
                } else if precision == Precision::Bf16 {
                    bytes
                } else {
                    n * (k + 4)
                };
                continue;
            }
        } else if name == "model.language_model.embed_tokens.weight"
            || (SETTINGS.audio == "off" && name.starts_with("model.audio_"))
            || (SETTINGS.vision == "off" && (name.starts_with("model.vision_")
                || name.starts_with("model.multi_modal_projector.")))
        {
            continue;
        }
        fixed += bytes;
    }
    let slot_sizes = slots(precision, nvfp4);
    let staging: usize = slot_sizes.iter().sum();
    let mut minimum = usize::MAX;
    for compact in [false, true] {
        let tile = mlp_chunk(compact);
        let n = capacity(SETTINGS.max_tokens.max(512), compact);
        let buffers: usize = workspace(n, tile, compact, precision).iter().sum();
        let scratch = if nvfp4 { Nvfp4::WORK + tile * 7680 * 9 / 16 } else { 1 << 20 };
        let vocab = if compact { 0 } else { VOCAB as usize * HIDDEN_BYTES };
        let max_layers = if compact { 24 } else { 0 };
        for count in 0..=max_layers {
            let resident: usize = weights.iter().enumerate()
                .filter(|(i, _)| !streamed(*i, count)).map(|(_, &size)| size).sum();
            let runtime = buffers + scratch + SETTINGS.prefix_tokens * HIDDEN_BYTES;
            // Loading briefly holds a full layer before copying it into pinned RAM.
            let peak = if count == 0 { runtime } else { staging + runtime.max(staging) };
            let cache = if SETTINGS.mlp_cache && count > 1 { (count - 1) * slot_sizes[1] } else { 0 };
            let needed = fixed + vocab + resident + peak + cache;
            minimum = minimum.min(needed);
            if needed <= budget {
                return (compact, count);
            }
        }
    }
    panic!("D1_MEMORY=auto needs about {} MiB, available {} MiB. Reduce D1_MAX_TOKENS or disable unused encoders",
        minimum.div_ceil(1 << 20), budget >> 20);
}

struct Pinned(P);
impl Pinned {
    fn new(bytes: usize) -> Self {
        let mut p = null_mut();
        unsafe { check(cudaMallocHost(&mut p, bytes)) };
        Self(p)
    }
}
impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe { cudaFreeHost(self.0) };
    }
}

pub(super) struct Vocabulary {
    pub(super) data: Device,
    _host: Option<Pinned>,
}
impl Vocabulary {
    pub(super) fn load(f: &Checkpoint, compact: bool) -> Self {
        let shape = [VOCAB as usize, 2048];
        if !compact {
            return Self { data: f.tensor("embed_tokens", &shape), _host: None };
        }
        let (actual, src) = f.bf16_tensor("model.language_model.embed_tokens.weight");
        assert_eq!(actual, shape);
        // cudaMallocHost memory shares its device address under unified addressing.
        let host = Pinned::new(src.len());
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), host.0.cast(), src.len()) };
        Self { data: Device::view(host.0), _host: Some(host) }
    }
}

struct Transfer {
    host: Pinned,
    dst: P,
    bytes: usize,
    layer: usize,
    split: usize,
}
pub(super) struct Pager {
    slots: [Device; 2],
    cache: Option<Device>,
    pub(super) warm: bool,
    pub(super) sm_copy: bool,
    ready: [P; 2],
    jobs: Vec<Transfer>,
    stream: P,
    event: P,
    count: usize,
}
impl Drop for Pager {
    fn drop(&mut self) {
        unsafe {
            for e in self.ready {
                cudaEventDestroy(e);
            }
            cudaEventDestroy(self.event);
            cudaStreamDestroy(self.stream);
        }
    }
}
impl Pager {
    pub(super) fn new(count: usize, precision: Precision, nvfp4: bool) -> Option<Self> {
        if count == 0 {
            return None;
        }
        let (mut stream, mut event) = (null_mut(), null_mut());
        unsafe {
            check(cudaStreamCreateWithFlags(&mut stream, 1));
            check(cudaEventCreateWithFlags(&mut event, 2))
        }
        Some(Self {
            slots: slots(precision, nvfp4).map(Device::new),
            cache: None,
            warm: false,
            sm_copy: false,
            ready: std::array::from_fn(|_| {
                let mut e = null_mut();
                unsafe { check(cudaEventCreateWithFlags(&mut e, 2)) };
                e
            }),
            jobs: vec![],
            stream,
            event,
            count,
        })
    }
    // Spread transfers across the 24 blocks so resident layers can hide PCIe latency.
    pub(super) unsafe fn store(&mut self, i: usize, b: &mut Block) {
        if !streamed(i, self.count) {
            return;
        }
        for (part, matrices) in [[&mut b.input, &mut b.output], [&mut b.up, &mut b.down]]
            .into_iter()
            .enumerate()
        {
            let dst = self.slots[part].0;
            let split = matrices[0].data.bytes();
            let bytes = matrices[0].data.bytes() + matrices[1].data.bytes();
            assert!(bytes <= self.slots[part].bytes());
            let host = Pinned::new(bytes);
            let mut off = 0;
            for m in matrices {
                let len = m.data.bytes();
                check(cudaMemcpy(host.0.byte_add(off), m.data.0, len, 2));
                m.data = Device::view(dst.byte_add(off));
                off += len;
            }
            self.jobs.push(Transfer {
                host,
                dst,
                bytes,
                layer: 2 * i + part,
                split,
            });
        }
    }
    pub(super) fn cache_bytes(&self) -> usize {
        self.cache.as_ref().map_or(0, Device::bytes)
    }

    // The first offloaded MLP already owns a staging slot. Give the others
    // disjoint destinations for the duration of a burst. Mixer weights still stream.
    pub(super) fn bind_cache(&mut self, blocks: &mut [Block], enabled: bool) {
        let bytes = self.jobs.iter().skip(3).step_by(2).map(|job| job.bytes).sum();
        let cache = enabled.then(|| Device::new(bytes));
        let mut offset = 0;
        for job in self.jobs.iter_mut().skip(3).step_by(2) {
            let b = &mut blocks[job.layer / 2];
            job.dst = match &cache {
                Some(buf) => unsafe { buf.0.byte_add(offset) },
                None => self.slots[1].0,
            };
            b.up.data = Device::view(job.dst);
            b.down.data = Device::view(unsafe { job.dst.byte_add(job.split) });
            offset += job.bytes;
        }
        self.cache = cache;
        self.warm = false;
    }

    // Copy the next mixer while the MLP runs, then the next MLP during the mixer.
    // Each half has its own completion event. The graph owns the dependencies.
    unsafe fn send(&self, j: usize, s: P) {
        if self.warm && j % 2 == 1 { return; }
        let x = &self.jobs[j];
        check(cudaEventRecord(self.event, s));
        check(cudaStreamWaitEvent(self.stream, self.event, 0));
        if self.sm_copy {
            check(d1_fetch_weights(x.dst, x.host.0, x.bytes, self.stream));
        } else {
            check(cudaMemcpyAsync(x.dst, x.host.0, x.bytes, 1, self.stream));
        }
        check(cudaEventRecord(self.ready[j % 2], self.stream));
    }
    pub(super) unsafe fn first(&self, s: P) {
        self.send(0, s);
        self.send(1, s)
    }
    pub(super) unsafe fn begin(&self, part: usize, s: P) {
        if self.warm && part % 2 == 1 { return; }
        if self.jobs.iter().any(|x| x.layer == part) {
            check(cudaStreamWaitEvent(s, self.ready[part % 2], 0));
        }
    }
    pub(super) unsafe fn end(&self, part: usize, s: P) {
        if let Some(j) = self.jobs.iter().position(|x| x.layer == part) {
            if j + 2 < self.jobs.len() {
                self.send(j + 2, s)
            }
        }
    }
}
