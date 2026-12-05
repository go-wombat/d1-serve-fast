// Seekable, anonymous input also handles MP4 files with the index at the end.
use super::Picture;
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::Value;
use std::{
    fs::File,
    io::{Read, Seek, Write},
    os::fd::FromRawFd,
    process::{Command, Stdio},
};

pub(super) fn embedded(item: &Value) -> Result<(&str, Vec<u8>), String> {
    let (mime, data) = if let Some(url) = item.as_str() {
        url.strip_prefix("data:")
            .and_then(|s| s.split_once(";base64,"))
            .ok_or("Expected an embedded media data URL")?
    } else {
        (
            item["content_type"]
                .as_str()
                .ok_or("Missing content_type")?,
            item["base64"].as_str().ok_or("Missing base64")?,
        )
    };
    Ok((mime, STANDARD.decode(data).map_err(|e| e.to_string())?))
}

struct Input(File);
impl Input {
    fn new(bytes: &[u8]) -> std::io::Result<Self> {
        let fd = unsafe { libc::memfd_create(c"d1-media".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let mut file = unsafe { File::from_raw_fd(fd) };
        file.write_all(bytes)?;
        Ok(Self(file))
    }
    fn run(
        &mut self,
        program: &str,
        format: &str,
        options: &[&str],
        args: &[&str],
        limit: usize,
    ) -> Result<Vec<u8>, String> {
        self.0.rewind().map_err(|e| e.to_string())?;
        let mut child = Command::new(program)
            .args(["-v", "error", "-protocol_whitelist", "fd", "-f", format])
            .args(options)
            .args(["-i", "fd:"])
            .args(args)
            .stdin(self.0.try_clone().map_err(|e| e.to_string())?)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("{program}: {e}"))?;
        let mut bytes = Vec::new();
        let read = child
            .stdout
            .take()
            .unwrap()
            .take(limit as u64 + 1)
            .read_to_end(&mut bytes);
        if read.is_err() || bytes.len() > limit {
            let _ = child.kill();
        }
        let status = child.wait().map_err(|e| e.to_string())?;
        read.map_err(|e| e.to_string())?;
        if bytes.len() > limit {
            return Err("Decoded media exceeds limit".into());
        }
        if !status.success() || bytes.is_empty() {
            return Err(format!("Cannot decode {format} input"));
        }
        Ok(bytes)
    }
}

pub(super) fn audio(mime: &str, bytes: &[u8], max_samples: usize) -> Result<Vec<f32>, String> {
    let format = match mime {
        "video/mp4" | "audio/mp4" => "mov",
        "audio/mpeg" | "audio/mp3" => "mp3",
        "audio/ogg" | "application/ogg" | "audio/opus" => "ogg",
        "audio/flac" | "audio/x-flac" => "flac",
        _ => return Err("Expected WAV, MP3, Ogg, FLAC or MP4 audio".into()),
    };
    let pcm = Input::new(bytes).map_err(|e| e.to_string())?.run(
        "ffmpeg",
        format,
        &[],
        &[
            "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
        ],
        max_samples * 4,
    )?;
    Ok(pcm
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect())
}

// LiquidAI's video processor shares a 24 Mi-pixel budget across sampled frames.
fn dimensions(w: usize, h: usize, n: usize) -> Result<(usize, usize), String> {
    if w.min(h) == 0 || w.max(h) > 16384 || w.max(h) > 200 * w.min(h) {
        return Err("Invalid video dimensions".into());
    }
    let scale = (32. / w.min(h) as f64).max(1.);
    let (w, h) = ((w as f64 * scale).floor(), (h as f64 * scale).floor());
    let round = |x: f64| (x / 32.).round_ties_even() as usize * 32;
    let (a, b) = (round(w), round(h));
    let area = (n as f64 / 2.).round_ties_even() as usize * 2 * a * b;
    let budget = 25_165_824;
    if (4096..=budget).contains(&area) {
        return Ok((a, b));
    }
    let factor = (area.clamp(4096, budget) as f64 / (n as f64 * w * h)).sqrt();
    let resize = |x: f64| {
        let d = x * factor / 32.;
        (if area > budget { d.floor() } else { d.ceil() }).max(1.) as usize * 32
    };
    Ok((resize(w), resize(h)))
}

fn samples(total: usize, fps: f64, limit: usize) -> Result<Vec<usize>, String> {
    if total < 2 || !fps.is_finite() || fps <= 0. {
        return Err("Video needs at least two frames and positive fps".into());
    }
    let n = ((2. * total as f64 / fps) as usize)
        .clamp(4, limit)
        .min(total);
    Ok((0..n)
        .map(|i| ((i * (total - 1)) as f64 / (n - 1) as f64).round_ties_even() as usize)
        .collect())
}

// Clockwise quarter turns that show a video's stored frames upright. ffprobe reports the display matrix's rotation
// counterclockwise, in degrees.
fn quarter_turns(stream: &Value) -> usize {
    let degrees = stream["side_data_list"]
        .as_array()
        .into_iter()
        .flatten()
        .find_map(|d| d["rotation"].as_f64())
        .unwrap_or(0.);
    ((-degrees / 90.).round() as i64).rem_euclid(4) as usize
}

// Turn each w x h RGB frame clockwise by the given quarter turns.
fn turn(rgb: Vec<u8>, w: usize, h: usize, quarters: usize) -> (Vec<u8>, usize, usize) {
    if quarters == 0 {
        return (rgb, w, h);
    }
    let (tw, th) = if quarters == 2 { (w, h) } else { (h, w) };
    let mut out = vec![0; rgb.len()];
    for (src, dst) in rgb
        .chunks_exact(w * h * 3)
        .zip(out.chunks_exact_mut(w * h * 3))
    {
        for y in 0..h {
            for x in 0..w {
                let (tx, ty) = match quarters {
                    1 => (h - 1 - y, x),
                    2 => (w - 1 - x, h - 1 - y),
                    _ => (y, w - 1 - x),
                };
                let (s, d) = (3 * (y * w + x), 3 * (ty * tw + tx));
                dst[d..d + 3].copy_from_slice(&src[s..s + 3]);
            }
        }
    }
    (out, tw, th)
}

impl Picture {
    pub fn video(item: &Value, limit: usize) -> Result<Vec<(f64, Self)>, String> {
        if let Some(frames) = item["frames"].as_array() {
            let fps = item["fps"].as_f64().ok_or("Missing video fps")?;
            let indices = samples(frames.len(), fps, limit)?;
            let first = Self::rgb(&frames[0])?;
            let (width, height) = first.dimensions();
            let (w, h) = dimensions(width as usize, height as usize, indices.len())?;
            let mut rgb = Vec::with_capacity(w * h * 3 * indices.len());
            let mut first = Some(first);
            for &i in &indices {
                let frame = match first.take() {
                    Some(frame) => frame,
                    None => Self::rgb(&frames[i])?,
                };
                if frame.dimensions() != (width, height) {
                    return Err("Video frames must have matching dimensions".into());
                }
                if (w, h) == (width as usize, height as usize) {
                    rgb.extend_from_slice(&frame);
                } else {
                    rgb.extend_from_slice(&super::vision::resize(&frame, w as u32, h as u32)?);
                }
            }
            return Ok(Self::pairs(&rgb, w, h, &indices, fps));
        }
        let (mime, bytes) = embedded(item)?;
        if mime != "video/mp4" {
            return Err("Expected video/mp4".into());
        }
        let mut input = Input::new(&bytes).map_err(|e| e.to_string())?;
        let info = input.run(
            "ffprobe",
            "mov",
            &[],
            &[
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,nb_frames:stream_side_data=rotation",
                "-of",
                "json",
            ],
            65536,
        )?;
        let metadata: Value = serde_json::from_slice(&info).map_err(|e| e.to_string())?;
        let v = &metadata["streams"][0];
        let total = v["nb_frames"]
            .as_str()
            .and_then(|x| x.parse::<u32>().ok())
            .filter(|&n| n >= 2)
            .ok_or("MP4 needs a frame count and at least two frames")? as usize;
        let (a, b) = v["avg_frame_rate"]
            .as_str()
            .and_then(|s| s.split_once('/'))
            .ok_or("Missing video fps")?;
        let fps = a.parse::<f64>().unwrap_or_default() / b.parse::<f64>().unwrap_or_default();
        let indices = samples(total, fps, limit)?;
        let n = indices.len();
        let (w, h) = dimensions(
            v["width"].as_u64().unwrap_or_default() as usize,
            v["height"].as_u64().unwrap_or_default() as usize,
            n,
        )?;
        let select = indices
            .iter()
            .map(|i| format!("eq(n,{i})"))
            .collect::<Vec<_>>()
            .join("+");
        let filter = format!("select='{select}',scale={w}:{h}:flags=bicubic");
        let size = w * h * 3;
        // Phones store a portrait video as landscape frames with a rotation to display them. ffmpeg's own rotation
        // would need filters the image's ffmpeg leaves out and frames of the displayed size: scale the stored frames,
        // then turn them here.
        let rgb = input.run(
            "ffmpeg",
            "mov",
            &["-noautorotate"],
            &[
                "-map",
                "0:v:0",
                "-vf",
                &filter,
                "-fps_mode",
                "passthrough",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ],
            n * size,
        )?;
        if rgb.len() != n * size {
            return Err("Incomplete video frames".into());
        }
        let (rgb, w, h) = turn(rgb, w, h, quarter_turns(v));
        Ok(Self::pairs(&rgb, w, h, &indices, fps))
    }

    fn pairs(rgb: &[u8], w: usize, h: usize, indices: &[usize], fps: f64) -> Vec<(f64, Self)> {
        let size = w * h * 3;
        let n = indices.len();
        let mut pairs = Vec::new();
        for i in (0..n).step_by(2) {
            let j = (i + 1).min(n - 1);
            let time = (indices[i] + indices[j]) as f64 / (2. * fps);
            let mut pixels = Vec::with_capacity(2 * size);
            for k in [i, j] {
                pixels.extend_from_slice(&rgb[k * size..(k + 1) * size]);
            }
            pairs.push((time, Self::pair(pixels, w, h)));
        }
        pairs
    }
}
