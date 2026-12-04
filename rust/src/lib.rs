//! Borrow only the requested BF16 vocabulary rows from an immutable checkpoint.
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::{
    ffi::{c_char, CStr},
    fs::File,
    os::unix::ffi::OsStrExt,
    path::Path,
    slice,
};

struct Rows {
    file: Mmap,
    offset: usize,
    count: usize,
    stride: usize,
}

impl Rows {
    fn open(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        // The caller must keep the checkpoint file immutable for the mapping lifetime.
        let file = unsafe { Mmap::map(&File::open(path)?)? };
        let tensors = SafeTensors::deserialize(&file)?;
        let t = tensors.tensor("model.language_model.embed_tokens.weight")?;
        let [count, width] = *t.shape() else {
            return Err("expected a matrix".into());
        };
        if t.dtype() != Dtype::BF16 || width != 2048 || count == 0 {
            return Err("expected d1 BF16 vocabulary".into());
        }
        let offset = t.data().as_ptr() as usize - file.as_ptr() as usize;
        Ok(Self {
            file,
            offset,
            count,
            stride: width * 2,
        })
    }
}

/// # Safety
/// Pass a valid C path to an immutable checkpoint. Close the returned handle once.
#[no_mangle]
pub unsafe extern "C" fn rows_open(path: *const c_char) -> *mut std::ffi::c_void {
    let path = Path::new(std::ffi::OsStr::from_bytes(CStr::from_ptr(path).to_bytes()));
    match Rows::open(path) {
        Ok(r) => Box::into_raw(Box::new(r)).cast(),
        Err(e) => {
            eprintln!("d1 embeddings: {e}");
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// The handle must be live. IDs and output must be disjoint valid host buffers
/// of the given lengths. Each row contains 2048 little-endian BF16 values.
#[no_mangle]
pub unsafe extern "C" fn rows_copy(
    handle: *const std::ffi::c_void,
    ids: *const i64,
    n: usize,
    out: *mut u8,
    bytes: usize,
) -> bool {
    let r = &*handle.cast::<Rows>();
    if n.checked_mul(r.stride) != Some(bytes) {
        return false;
    }
    for (&id, dst) in slice::from_raw_parts(ids, n)
        .iter()
        .zip(slice::from_raw_parts_mut(out, bytes).chunks_exact_mut(r.stride))
    {
        if id < 0 || id as usize >= r.count {
            return false;
        }
        let start = r.offset + id as usize * r.stride;
        dst.copy_from_slice(&r.file[start..start + r.stride]);
    }
    true
}

/// # Safety
/// Pass a live handle with no outstanding calls.
#[no_mangle]
pub unsafe extern "C" fn rows_close(handle: *mut std::ffi::c_void) {
    drop(Box::from_raw(handle.cast::<Rows>()));
}

/// Convert one slot's compact logits to probabilities over answer groups.
///
/// # Safety
/// Supply cols logits, groups * width form indices and groups writable doubles.
/// All three buffers must be valid, aligned and disjoint for the call.
#[no_mangle]
pub unsafe extern "C" fn probabilities(
    logits: *const f32,
    cols: usize,
    forms: *const i64,
    groups: usize,
    width: usize,
    temperature: f64,
    out: *mut f64,
) -> bool {
    let Some(n) = groups.checked_mul(width) else {
        return false;
    };
    if width == 0 || groups == 0 || !temperature.is_finite() || temperature <= 0.0 {
        return false;
    }
    let logits = slice::from_raw_parts(logits, cols);
    let forms = slice::from_raw_parts(forms, n);
    let scores = slice::from_raw_parts_mut(out, groups);
    let mut peak = f64::NEG_INFINITY;
    for (score, group) in scores.iter_mut().zip(forms.chunks_exact(width)) {
        let mut best = f32::NEG_INFINITY;
        for &idx in group {
            let Some(&value) = logits.get(idx as usize) else {
                return false;
            };
            if !value.is_finite() {
                return false;
            }
            best = best.max(value);
        }
        *score = f64::from(best) / temperature;
        peak = peak.max(*score);
    }
    let mut sum = 0.0;
    for score in scores.iter_mut() {
        *score = (*score - peak).exp();
        sum += *score;
    }
    for score in scores {
        *score /= sum;
    }
    true
}

#[cfg(feature = "cuda")]
mod gpu;

#[cfg(feature = "sm120")]
mod projections;

#[cfg(feature = "native")]
pub mod native;
