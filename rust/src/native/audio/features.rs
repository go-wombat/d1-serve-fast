// d1-Omni's 16 kHz, uncentered 400-sample STFT and Slaney mel filters.
use super::Clip;
use crate::native::MAX;
use base64::{engine::general_purpose::STANDARD, Engine as _};
use rustfft::{num_complex::Complex32, FftPlanner};
use serde_json::Value;
use std::{f32::consts::PI, sync::OnceLock};

const RATE: usize = 16000;
const FFT: usize = 400;
const HOP: usize = 160;

fn wav(bytes: &[u8]) -> Result<(Vec<f32>, usize), String> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("Expected a WAV file".into());
    }
    let mut rest = &bytes[12..];
    let (mut fmt, mut data) = (&[][..], &[][..]);
    while rest.len() >= 8 {
        let n = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
        let body = rest.get(8..8 + n).ok_or("Truncated WAV chunk")?;
        match &rest[..4] {
            b"fmt " => fmt = body,
            b"data" => data = body,
            _ => {}
        }
        rest = rest.get(8 + n + n % 2..).unwrap_or_default();
    }
    if fmt.len() < 16 {
        return Err("Missing WAV format".into());
    }
    let word = |i: usize| u16::from_le_bytes([fmt[i], fmt[i + 1]]);
    let code = if word(0) == 0xfffe && fmt.len() >= 26 {
        word(24)
    } else {
        word(0)
    };
    let channels = word(2) as usize;
    let rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap()) as usize;
    let bits = word(14);
    let width = bits as usize / 8;
    if !matches!((code, bits), (1, 8 | 16 | 24 | 32) | (3, 32 | 64)) {
        return Err("Expected PCM or floating-point WAV".into());
    }
    let stride = channels * width;
    if rate == 0 || stride == 0 || data.is_empty() || data.len() % stride != 0 {
        return Err("Invalid WAV samples".into());
    }
    let samples = data.len() / stride;
    if (samples * RATE).div_ceil(rate) > FFT + (MAX * 8 - 1) * HOP {
        return Err("Audio exceeds context size".into());
    }
    let mut mono = Vec::with_capacity(samples);
    for frame in data.chunks_exact(stride) {
        let mut sum = 0.;
        for b in frame.chunks_exact(width) {
            sum += match (code, bits) {
                (1, 8) => (b[0] as f32 - 128.) / 128.,
                (1, 16) => i16::from_le_bytes(b.try_into().unwrap()) as f32 / 32768.,
                (1, 24) => i32::from_le_bytes([0, b[0], b[1], b[2]]) as f32 / 2147483648.,
                (1, 32) => i32::from_le_bytes(b.try_into().unwrap()) as f32 / 2147483648.,
                (3, 32) => f32::from_le_bytes(b.try_into().unwrap()),
                (3, 64) => f64::from_le_bytes(b.try_into().unwrap()) as f32,
                _ => unreachable!(),
            };
        }
        if !sum.is_finite() {
            return Err("Non-finite WAV sample".into());
        }
        mono.push(sum / channels as f32);
    }
    Ok((mono, rate))
}

// Hann-windowed sinc, six zero crossings at 99% of the lower Nyquist.
fn resample(x: Vec<f32>, rate: usize) -> Vec<f32> {
    if rate == RATE {
        return x;
    }
    let cut = 0.99 * RATE.min(rate) as f32 / rate as f32;
    let radius = (6. / cut).ceil() as usize;
    // All outputs one period apart use the same filter. Keep only that filter.
    let (mut a, mut b) = (rate, RATE);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let period = RATE / a;
    let mut out = vec![0.; (x.len() * RATE).div_ceil(rate)];
    let mut kernel = vec![0.; 2 * radius + 1];
    for first in 0..period.min(out.len()) {
        let phase = (first * rate % RATE) as f32 / RATE as f32;
        for (j, w) in kernel.iter_mut().enumerate() {
            let t = (j as f32 - radius as f32 - phase) * cut;
            *w = if t.abs() >= 6. {
                0.
            } else if t == 0. {
                cut
            } else {
                let angle = t * PI;
                cut * angle.sin() / angle * (angle / 12.).cos().powi(2)
            };
        }
        for i in (first..out.len()).step_by(period) {
            let center = i * rate / RATE;
            out[i] = (center.saturating_sub(radius)..x.len().min(center + radius + 1))
                .map(|j| x[j] * kernel[j + radius - center])
                .sum();
        }
    }
    out
}

fn filters() -> Vec<Vec<(usize, f32)>> {
    let step = 6.4_f64.ln() / 27.;
    let max_mel = 15. + 8_f64.ln() / step;
    let hz = |i: usize| {
        let m = i as f64 * max_mel / 129.;
        if m < 15. {
            m * 1000. / 15.
        } else {
            1000. * ((m - 15.) * step).exp()
        }
    };
    (0..128)
        .map(|i| {
            let (l, c, r) = (hz(i), hz(i + 1), hz(i + 2));
            (0..=FFT / 2)
                .filter_map(|j| {
                    let f = (j * RATE) as f64 / FFT as f64;
                    let w = ((f - l) / (c - l)).min((r - f) / (r - c));
                    (w > 0.).then_some((j, (2. * w / (r - l)) as f32))
                })
                .collect()
        })
        .collect()
}

impl Clip {
    pub fn decode(item: &Value) -> Result<Self, String> {
        let (mime, data) = if let Some(url) = item.as_str() {
            url.strip_prefix("data:")
                .and_then(|s| s.split_once(";base64,"))
                .ok_or("Expected a WAV data URL")?
        } else {
            (
                item["content_type"].as_str().unwrap_or(""),
                item["base64"].as_str().ok_or("Missing audio base64")?,
            )
        };
        if !matches!(mime, "audio/wav" | "audio/x-wav" | "audio/wave") {
            return Err("Expected audio/wav".into());
        }
        let (samples, rate) = wav(&STANDARD.decode(data).map_err(|e| e.to_string())?)?;
        let mut x = resample(samples, rate);
        let frames = 1 + x.len().saturating_sub(FFT).div_ceil(HOP);
        x.resize(FFT + (frames - 1) * HOP, 0.);
        static FILTERS: OnceLock<Vec<Vec<(usize, f32)>>> = OnceLock::new();
        let filters = FILTERS.get_or_init(filters);
        let fft = FftPlanner::new().plan_fft_forward(FFT);
        let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
        let window: [f32; FFT] =
            std::array::from_fn(|j| 0.5 - 0.5 * (2. * PI * j as f32 / FFT as f32).cos());
        let mut mel = Vec::with_capacity(frames * 128);
        for frame in x.windows(FFT).step_by(HOP) {
            let mut z: [Complex32; FFT] =
                std::array::from_fn(|j| Complex32::new(frame[j] * window[j], 0.));
            fft.process_with_scratch(&mut z, &mut scratch);
            for filter in filters {
                let power: f32 = filter.iter().map(|&(j, w)| z[j].norm_sqr() * w).sum();
                let bits = ((power.log10().max(-12.) + 4.) / 4.).to_bits();
                mel.push(((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16);
            }
        }
        Ok(Self { mel, frames })
    }
}
