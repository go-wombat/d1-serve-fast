//! CUDA storage for desktop text weights and graph inputs.
use memmap2::Mmap;
use safetensors::{tensor::Metadata, Dtype, SafeTensors};
use std::{
    ffi::{c_char, c_void, CStr, OsStr},
    fs::File,
    os::{fd::AsRawFd, unix::ffi::OsStrExt},
    ptr, slice,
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
    fn cudaMallocHost(data: *mut *mut c_void, bytes: usize) -> i32;
    fn cudaFreeHost(data: *mut c_void) -> i32;
    pub(super) fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: i32,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn cudaMalloc(data: *mut *mut c_void, bytes: usize) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
    fn cudaFree(data: *mut c_void) -> i32;
    pub(super) fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
}

extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

struct Checkpoint {
    source: File,
    file: Mmap,
    start: usize,
    metadata: Metadata,
}

// The native loader calls this between layers after synchronous uploads.
// No tensor slice is live, and the read-only checkpoint remains immutable.
// Unmapping leaves the pages in the file cache; drop them there too. On a
// Jetson the cache shares memory with the GPU, and CUDA allocations failed
// with gigabytes "available" while the checkpoint's pages filled the cache.
#[cfg(feature = "native")]
pub(super) unsafe fn discard_pages(handle: *mut c_void) {
    const POSIX_FADV_DONTNEED: i32 = 4;
    let checkpoint = &*handle.cast::<Checkpoint>();
    let _ = checkpoint
        .file
        .unchecked_advise(memmap2::UncheckedAdvice::DontNeed);
    posix_fadvise(checkpoint.source.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
}

/// # Safety
/// The path must be a valid C string. Keep the file immutable until weights_close.
#[no_mangle]
pub unsafe extern "C" fn weights_open(path: *const c_char) -> *mut c_void {
    let open = || -> Result<Checkpoint, Box<dyn std::error::Error>> {
        let source = File::open(OsStr::from_bytes(CStr::from_ptr(path).to_bytes()))?;
        let file = Mmap::map(&source)?;
        let (header, metadata) = SafeTensors::read_metadata(&file)?;
        Ok(Checkpoint {
            source,
            file,
            start: 8 + header,
            metadata,
        })
    };
    match open() {
        Ok(w) => Box::into_raw(Box::new(w)).cast(),
        Err(e) => {
            eprintln!("d1 checkpoint: {e}");
            ptr::null_mut()
        }
    }
}

/// # Safety
/// Pass a live checkpoint, a C tensor name and a valid shape array. Use the
/// returned pointer on the current CUDA device and release it with weights_free.
#[no_mangle]
pub unsafe extern "C" fn weights_upload(
    handle: *const c_void,
    name: *const c_char,
    shape: *const usize,
    rank: usize,
) -> *mut c_void {
    let w = &*handle.cast::<Checkpoint>();
    let Ok(name) = CStr::from_ptr(name).to_str() else {
        return ptr::null_mut();
    };
    let Some(t) = w.metadata.info(name) else {
        return ptr::null_mut();
    };
    if t.dtype != Dtype::BF16 || t.shape != slice::from_raw_parts(shape, rank) {
        return ptr::null_mut();
    }
    let (a, b) = t.data_offsets;
    let src = &w.file[w.start + a..w.start + b];
    upload(src)
}

unsafe fn upload(src: &[u8]) -> *mut c_void {
    let mut dst = ptr::null_mut();
    let mut status = cudaMalloc(&mut dst, src.len());
    if status == 0 {
        const HOST_TO_DEVICE: i32 = 1;
        status = cudaMemcpy(dst, src.as_ptr().cast(), src.len(), HOST_TO_DEVICE);
        // Pageable host transfers may return before DMA finishes. The caller
        // can close the mapping and consume the tensor on any stream on return.
        if status == 0 {
            status = cudaStreamSynchronize(ptr::null_mut());
        }
    }
    if status != 0 {
        if !dst.is_null() {
            cudaFree(dst);
        }
        eprintln!("CUDA upload status {status}");
        return ptr::null_mut();
    }
    dst
}

/// # Safety
/// Release each successful upload once, after its final use.
#[no_mangle]
pub unsafe extern "C" fn weights_free(data: *mut c_void) {
    cudaFree(data);
}

/// # Safety
/// Close a live checkpoint once, after all uploads have returned.
#[no_mangle]
pub unsafe extern "C" fn weights_close(handle: *mut c_void) {
    drop(Box::from_raw(handle.cast::<Checkpoint>()));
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

/// Concatenate sibling projections in checkpoint order supplied by the caller.
/// Return one CUDA allocation holding E4M3 bytes followed by FP32 row scales.
///
/// # Safety
/// Supply a live checkpoint and n valid C names. Release with weights_free.
#[no_mangle]
pub unsafe extern "C" fn weights_fp8(
    handle: *const c_void,
    names: *const *const c_char,
    n: usize,
    rows: usize,
    cols: usize,
) -> *mut c_void {
    weights_matrix(handle, names, n, rows, cols, Precision::Fp8)
}

pub(super) unsafe fn weights_matrix(
    handle: *const c_void,
    names: *const *const c_char,
    n: usize,
    rows: usize,
    cols: usize,
    precision: Precision,
) -> *mut c_void {
    let bf16 = precision == Precision::Bf16;
    let w = &*handle.cast::<Checkpoint>();
    if cols == 0 || cols % 4 != 0 {
        return ptr::null_mut();
    }
    let stride = if bf16 {
        cols.checked_mul(2)
    } else {
        cols.checked_add(4)
    };
    let Some(size) = stride.and_then(|r| r.checked_mul(rows)) else {
        return ptr::null_mut();
    };
    let mut bytes = vec![0u8; size];
    let (q, scales) = bytes.split_at_mut(if bf16 { size } else { rows * cols });
    let mut row = 0;
    for &name in slice::from_raw_parts(names, n) {
        let Ok(name) = CStr::from_ptr(name).to_str() else {
            return ptr::null_mut();
        };
        let Some(t) = w.metadata.info(name) else {
            return ptr::null_mut();
        };
        if t.dtype != Dtype::BF16
            || t.shape.len() != 2
            || t.shape[1] != cols
            || t.shape[0] > rows - row
        {
            return ptr::null_mut();
        }
        let (a, b) = t.data_offsets;
        let data = &w.file[w.start + a..w.start + b];
        if bf16 {
            let start = row * cols * 2;
            q[start..start + data.len()].copy_from_slice(data);
            row += t.shape[0];
            continue;
        }
        for src in data.chunks_exact(2 * cols) {
            let scale = quantize_row(src, &mut q[row * cols..(row + 1) * cols], precision);
            scales[row * 4..row * 4 + 4].copy_from_slice(&scale.to_le_bytes());
            row += 1;
        }
    }
    if row != rows {
        return ptr::null_mut();
    }
    upload(&bytes)
}

/// Allocate stable addresses for one graph. Release the host and device
/// allocations separately so tensor views can retain the device storage.
///
/// # Safety
/// host must point to a writable pointer. Release successful allocations
/// with inputs_free_host and weights_free after their last use.
#[no_mangle]
pub unsafe extern "C" fn inputs_alloc(bytes: usize, host: *mut *mut c_void) -> *mut c_void {
    let mut device = ptr::null_mut();
    if cudaMalloc(&mut device, bytes) != 0 {
        return ptr::null_mut();
    }
    if cudaMallocHost(host, bytes) != 0 {
        cudaFree(device);
        return ptr::null_mut();
    }
    (*host).write_bytes(0, bytes);
    device
}

/// # Safety
/// Release the pinned host buffer from inputs_alloc exactly once.
#[no_mangle]
pub unsafe extern "C" fn inputs_free_host(host: *mut c_void) {
    cudaFreeHost(host);
}

/// Fill the existing graph input buffer: IDs, positions, absolute slots and segment ends.
///
/// # Safety
/// Input arrays must contain the indicated element counts. Output must be an
/// exclusive, i64-aligned pinned allocation of exactly the specified layout.
/// device must have the same capacity. Pass the graph replay stream.
#[no_mangle]
pub unsafe extern "C" fn inputs_copy(
    tokens: *const i64,
    count: usize,
    lengths: *const usize,
    rows: usize,
    at: *const [usize; 2],
    slots: usize,
    pad: i64,
    output: *mut i64,
    width: usize,
    max_slots: usize,
    ends_len: usize,
    device: *mut c_void,
    stream: *mut c_void,
) -> bool {
    if width > i32::MAX as usize || count >= width || rows + 2 > ends_len || slots > max_slots {
        return false;
    }
    let words = slice::from_raw_parts_mut(output, 2 * width + max_slots);
    let ends = slice::from_raw_parts_mut(output.add(2 * width + max_slots).cast::<i32>(), ends_len);
    let (ids, rest) = words.split_at_mut(width);
    let (positions, answers) = rest.split_at_mut(width);
    ids[..count].copy_from_slice(slice::from_raw_parts(tokens, count));
    ids[count..].fill(pad);
    ends.fill(width as i32);
    ends[0] = 0;
    let mut start = 0;
    for (i, &len) in slice::from_raw_parts(lengths, rows).iter().enumerate() {
        if len > count - start {
            return false;
        }
        start += len;
        ends[i + 1] = start as i32;
    }
    if start != count {
        return false;
    }
    for pair in ends[..rows + 2].windows(2) {
        for (i, p) in positions[pair[0] as usize..pair[1] as usize]
            .iter_mut()
            .enumerate()
        {
            *p = i as i64
        }
    }
    answers.fill(0);
    for (dst, &[row, pos]) in answers.iter_mut().zip(slice::from_raw_parts(at, slots)) {
        if row >= rows || pos >= (ends[row + 1] - ends[row]) as usize {
            return false;
        }
        *dst = ends[row] as i64 + pos as i64;
    }
    let bytes = 8 * (2 * width + max_slots) + 4 * ends_len;
    const HOST_TO_DEVICE: i32 = 1;
    // Keep the blocking copy contract. The caller may refill the host buffer on return.
    cudaMemcpyAsync(device, output.cast(), bytes, HOST_TO_DEVICE, stream) == 0
        && cudaStreamSynchronize(stream) == 0
}
