//! Launch desktop d1 projections on the caller's CUDA graph stream.
use std::ffi::c_void;
type Ptr = *mut c_void;

extern "C" {
    fn d1_convert(m: i32, x: Ptr, gain: Ptr, eps: f32, q: Ptr, scales: Ptr, stream: Ptr) -> i32;
    fn d1_project(
        rows: i32,
        cols: i32,
        m: i32,
        n: i32,
        k: i32,
        x: Ptr,
        w: Ptr,
        xs: Ptr,
        ws: Ptr,
        y: Ptr,
        scratch: Ptr,
        bytes: usize,
        stream: Ptr,
    ) -> i32;
}

/// # Safety
/// Supply contiguous, aligned CUDA buffers for m BF16 rows of width 2048,
/// optional BF16 gain, FP8 output and m FP32 scales on the given stream.
#[no_mangle]
pub unsafe extern "C" fn quantize_rows(
    m: i32,
    x: Ptr,
    gain: Ptr,
    eps: f32,
    q: Ptr,
    scales: Ptr,
    stream: Ptr,
) -> i32 {
    d1_convert(m, x, gain, eps, q, scales, stream)
}

/// # Safety
/// X and W are contiguous E4M3 matrices [m,k] and [n,k]. Supply FP32
/// row scales (X padded to a tile), BF16 Y [m,n] and private scratch.
/// All allocations must outlive the queued work and any graph replays.
#[no_mangle]
pub unsafe extern "C" fn project(
    m: i32,
    n: i32,
    k: i32,
    x: Ptr,
    w: Ptr,
    xs: Ptr,
    ws: Ptr,
    y: Ptr,
    scratch: Ptr,
    bytes: usize,
    stream: Ptr,
) -> i32 {
    // Measured on the 34-SM RTX PRO 2000. Split narrow outputs across
    // more blocks for short inputs. Avoid a half-empty tile at 129..192 rows.
    let (rows, cols) = match (m, n) {
        (..=64, 2048 | 15360) => (64, 64),
        (..=64, _) => (64, 128),
        (65..=128, 2048 | 3088) => (64, 64),
        (65..=128, 6144) => (128, 64),
        (129..=192, n) if n > 2048 => (64, 128),
        _ => (128, 128),
    };
    d1_project(rows, cols, m, n, k, x, w, xs, ws, y, scratch, bytes, stream)
}
