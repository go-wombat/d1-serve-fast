//! CUDA storage for desktop text weights and graph inputs.
use memmap2::Mmap;
use safetensors::{tensor::Metadata, Dtype, SafeTensors};
use std::{
    ffi::c_void,
    fs::File,
    os::fd::AsRawFd,
    path::Path,
    ptr,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

#[cfg_attr(
    not(d1_orin),
    link(name = "libcudart.so.13", kind = "dylib", modifiers = "+verbatim")
)]
#[cfg_attr(
    d1_orin,
    link(name = "libcudart.so.12", kind = "dylib", modifiers = "+verbatim")
)]
extern "C" {
    pub(super) fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: i32,
        stream: *mut c_void,
    ) -> i32;
    fn cudaMalloc(data: *mut *mut c_void, bytes: usize) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
    fn cudaFree(data: *mut c_void) -> i32;
    pub(super) fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
}

// Count only buffers allocated by d1. CUDA context, library and graph
// allocations are outside this budget.
static LIVE: AtomicUsize = AtomicUsize::new(0);

pub(super) struct Device(pub(super) *mut c_void, usize);
impl Device {
    pub(super) fn new(bytes: usize) -> Self {
        let limit = crate::native::SETTINGS.vram_mib;
        LIVE.fetch_update(Relaxed, Relaxed, |used| {
            let total = used + bytes;
            (limit == 0 || total.div_ceil(1 << 20) <= limit).then_some(total)
        }).unwrap_or_else(|used| {
            panic!("D1_VRAM_MIB={limit} exceeded, {used} bytes allocated, {bytes} requested")
        });
        let mut p = ptr::null_mut();
        let status = unsafe { cudaMalloc(&mut p, bytes) };
        if status != 0 {
            LIVE.fetch_sub(bytes, Relaxed);
            panic!("cudaMalloc failed for {bytes} bytes with CUDA status {status}");
        }
        Self(p, bytes)
    }

    // A view into the pager's slot never owns or frees the slot.
    pub(super) fn view(p: *mut c_void) -> Self {
        Self(p, 0)
    }

    pub(super) fn bytes(&self) -> usize {
        self.1
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if self.1 != 0 {
            unsafe { cudaFree(self.0) };
            LIVE.fetch_sub(self.1, Relaxed);
        }
    }
}

pub(super) struct Checkpoint {
    source: File,
    file: Mmap,
    start: usize,
    pub(super) metadata: Metadata,
}

impl Checkpoint {
    pub(super) fn open(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let source = File::open(path)?;
        // The checkpoint stays immutable while the loader maps it.
        let file = unsafe { Mmap::map(&source)? };
        let (header, metadata) = SafeTensors::read_metadata(&file)?;
        Ok(Self {
            source,
            file,
            start: 8 + header,
            metadata,
        })
    }

    pub(super) fn bf16_tensor(&self, name: &str) -> (&[usize], &[u8]) {
        let t = self.metadata.info(name).unwrap_or_else(|| panic!("missing tensor {name}"));
        assert_eq!(t.dtype, Dtype::BF16, "{name} must contain BF16 weights");
        let (a, b) = t.data_offsets;
        (&t.shape, &self.file[self.start + a..self.start + b])
    }

    // After synchronous uploads no tensor slice is live. On Jetson the file
    // cache shares memory with the GPU, so release both mappings and cached pages.
    pub(super) fn discard_pages(&self) {
        unsafe {
            let _ = self.file.unchecked_advise(memmap2::UncheckedAdvice::DontNeed);
            libc::posix_fadvise(self.source.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        self.discard_pages();
    }
}

pub(super) unsafe fn weights_upload(w: &Checkpoint, name: &str, shape: &[usize]) -> Device {
    let (actual, bytes) = w.bf16_tensor(name);
    assert_eq!(actual, shape, "wrong shape for {name}");
    upload(name, bytes)
}

unsafe fn upload(name: &str, src: &[u8]) -> Device {
    let dst = Device::new(src.len());
    const HOST_TO_DEVICE: i32 = 1;
    let copy = cudaMemcpy(dst.0, src.as_ptr().cast(), src.len(), HOST_TO_DEVICE);
    // Finish the transfer before releasing the mapped pages.
    let (op, status) = if copy == 0 {
        ("cudaStreamSynchronize", cudaStreamSynchronize(ptr::null_mut()))
    } else {
        ("cudaMemcpy", copy)
    };
    if status != 0 {
        panic!("{op} failed for {name} with CUDA status {status}");
    }
    dst
}

// E4M3FN, round to nearest even. Subnormals have a fixed step of 2^-9.
fn e4m3(x: f32) -> u8 {
    let sign = ((x.to_bits() >> 24) & 128) as u8;
    let a = x.abs().min(448.);
    let code = if a < 0.015625 {
        (a * 512.).round_ties_even() as u8
    } else {
        let bits = a.to_bits();
        let rounded = bits + 0x7ffff + ((bits >> 20) & 1);
        ((rounded >> 20) - ((127 - 7) << 3)) as u8
    };
    sign | code
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Precision {
    Bf16,
    Int8,
    Fp8,
}

fn quantize_row(src: &[u8], dst: &mut [u8], precision: Precision) -> f32 {
    let values = || {
        src.chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
    };
    let peak = values().map(|v| v & 0x7fff).max().unwrap_or(0);
    if precision == Precision::Int8 {
        let scale = (f32::from_bits((peak as u32) << 16) / 127.).max(1.0e-12);
        for (out, v) in dst.iter_mut().zip(values()) {
            *out = (f32::from_bits((v as u32) << 16) / scale).round_ties_even() as i8 as u8;
        }
        return scale;
    }
    // TorchAO divides the BF16 peak by 448 in BF16 before expanding to FP32.
    let bits = (f32::from_bits((peak as u32) << 16) / 448.).to_bits();
    let scale = f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
    if scale == 0. {
        dst.fill(0);
        return scale;
    }
    for (out, v) in dst.iter_mut().zip(values()) {
        *out = e4m3(f32::from_bits((v as u32) << 16) / scale);
    }
    scale
}

pub(super) unsafe fn weights_matrix(
    w: &Checkpoint,
    names: &[String],
    rows: usize,
    cols: usize,
    precision: Precision,
) -> Device {
    let bf16 = precision == Precision::Bf16;
    let first = &names[0];
    assert!(cols > 0 && cols % 4 == 0, "invalid width {cols} for {first}");
    let stride = if bf16 { cols * 2 } else { cols + 4 };
    let size = stride.checked_mul(rows).expect("weight matrix too large");
    let mut bytes = vec![0u8; size];
    let (q, scales) = bytes.split_at_mut(if bf16 { size } else { rows * cols });
    let mut row = 0;
    for name in names {
        let (shape, data) = w.bf16_tensor(name);
        assert!(
            shape.len() == 2 && shape[1] == cols && shape[0] <= rows - row,
            "{name} has shape {shape:?}, expected {cols} columns and at most {} rows",
            rows - row
        );
        if bf16 {
            let start = row * cols * 2;
            q[start..start + data.len()].copy_from_slice(data);
            row += shape[0];
            continue;
        }
        for src in data.chunks_exact(2 * cols) {
            let scale = quantize_row(src, &mut q[row * cols..(row + 1) * cols], precision);
            scales[row * 4..row * 4 + 4].copy_from_slice(&scale.to_le_bytes());
            row += 1;
        }
    }
    assert_eq!(row, rows, "wrong total row count for {names:?}");
    upload(first, &bytes)
}
