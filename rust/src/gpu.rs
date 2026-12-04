//! Upload one BF16 tensor at a time. The caller owns each returned allocation.
use memmap2::Mmap;
use safetensors::{tensor::Metadata, Dtype, SafeTensors};
use std::{
    ffi::{c_char, c_void, CStr, OsStr},
    fs::File,
    os::unix::ffi::OsStrExt,
    ptr, slice,
};

#[link(name = "libcudart.so.13", kind = "dylib", modifiers = "+verbatim")]
extern "C" {
    fn cudaMalloc(data: *mut *mut c_void, bytes: usize) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
    fn cudaFree(data: *mut c_void) -> i32;
    fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
}

struct Checkpoint {
    file: Mmap,
    start: usize,
    metadata: Metadata,
}

/// # Safety
/// The path must be a valid C string. Keep the file immutable until weights_close.
#[no_mangle]
pub unsafe extern "C" fn weights_open(path: *const c_char) -> *mut c_void {
    let open = || -> Result<Checkpoint, Box<dyn std::error::Error>> {
        let file = Mmap::map(&File::open(OsStr::from_bytes(
            CStr::from_ptr(path).to_bytes(),
        ))?)?;
        let (header, metadata) = SafeTensors::read_metadata(&file)?;
        Ok(Checkpoint {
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
        eprintln!("CUDA status {status} loading {name}");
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
