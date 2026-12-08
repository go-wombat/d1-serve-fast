use crate::boxes;
use d1_rows::native::{Clip, Picture, Sequence, MAX_LOGITS, SETTINGS};
use fastokens::Tokenizer;
use serde_json::{json, Map, Value};
use std::{fs, path::Path};

type Result<T> = std::result::Result<T, String>;
pub struct Prompt {
    pub omni: bool,
    tokenizer: Tokenizer,
    specials: Vec<String>,
    calibration: Value,
    yes_no: Vec<Vec<u32>>,
    edges: Vec<Vec<u32>>,
    pub set_size: usize,
    numeric_tokens: bool,
}
pub struct Request {
    pub sequences: Vec<Sequence>,
    questions: Vec<(String, Question)>,
    state: String,
    paths: Vec<(usize, usize, String)>,
    positions: Vec<(u32, usize, usize)>,
}
// d1 uses untrimmed byte-level BPE. Each vocabulary character represents one
// byte. A UTF-8 character split across tokens belongs to both source spans.
fn offsets(tok: &Tokenizer, text: &str, ids: &[u32]) -> Result<Vec<(usize, usize)>> {
    let mut end = 0;
    let mut spans = Vec::with_capacity(ids.len());
    for &id in ids {
        let token = tok.id_to_token(id).ok_or("Unknown token")?;
        let start = end;
        end += token.chars().count();
        spans.push((
            text.floor_char_boundary(start),
            text.ceil_char_boundary(end),
        ));
    }
    if end != text.len() {
        return Err("Expected d1 byte-level token offsets".into());
    }
    Ok(spans)
}

fn reads_span(kind: &str) -> bool {
    matches!(kind, "text" | "date" | "number")
}
struct Question {
    blocks: usize,
    grid: Vec<f64>,
    unit: Option<String>,
    kind: String,
    labels: Vec<String>,
    groups: Vec<Vec<u32>>,
    temperature: f64,
}

impl Prompt {
    pub fn load(dir: &Path) -> Result<Self> {
        let tokenizer =
            Tokenizer::from_file(&dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
        let mut specials: Vec<_> = tokenizer
            .added_token_configs()
            .iter()
            .filter(|v| {
                v.special && v.content.chars().count() > 1 && !v.content.contains('\u{200b}')
            })
            .map(|v| v.content.clone())
            .collect();
        specials.sort_by_key(|s| std::cmp::Reverse(s.len()));
        let read = |file: &str| -> Result<Value> {
            serde_json::from_slice(&fs::read(dir.join(file)).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())
        };
        let config = read("config.json")?;
        let set_size = config["d1_set_size"].as_u64().unwrap_or(4) as usize;
        let mut p = Self {
            omni: config["audio_encoder_config"].is_object(),
            tokenizer,
            specials,
            calibration: read("calibration.json")?,
            yes_no: vec![],
            edges: vec![],
            set_size: set_size.max(1),
            numeric_tokens: config["d1_numbers"] == true,
        };
        for words in [["yes", "Yes", "YES"], ["no", "No", "NO"]] {
            let ids: Vec<_> = words.iter().filter_map(|s| p.single(s)).collect();
            if ids.is_empty() {
                return Err("Missing yes/no tokens".into());
            }
            p.yes_no.push(ids);
        }
        if p.numeric_tokens
            && config["d1_prompt"].as_u64().unwrap_or(1) == 1
            && config["d1_box_edges"].as_str().unwrap_or("median") == "median"
        {
            p.edges = (0..1000)
                .map(|i| {
                    let label = i.to_string();
                    p.single(&label).map(|id| p.ids(&label, id))
                })
                .collect::<Option<Vec<_>>>()
                .unwrap_or_default();
        }
        // Return temporary vocabulary-loading allocations before serving.
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        unsafe {
            libc::malloc_trim(0);
        }
        Ok(p)
    }
    fn plain(&self, text: &str) -> String {
        let mut out = text.to_owned();
        for name in &self.specials {
            if out.contains(name) {
                let mut escaped = name.clone();
                escaped.insert(name.chars().next().unwrap().len_utf8(), '\u{200b}');
                out = out.replace(name, &escaped);
            }
        }
        out
    }
    fn single(&self, s: &str) -> Option<u32> {
        match self.tokenizer.encode(s).ok()?.as_slice() {
            [id] => Some(*id),
            _ => None,
        }
    }
    fn ids(&self, label: &str, id: u32) -> Vec<u32> {
        let mut ids = vec![id];
        if let Some(extra) = self.single(&format!(" {label}")) {
            if extra != id {
                ids.push(extra)
            }
        }
        ids
    }
    fn aliases(&self) -> impl FnMut(String) -> Result<(String, Vec<u32>)> + '_ {
        let mut used = std::collections::HashSet::new();
        let mut fallback = (b'A'..=b'Z')
            .map(|x| (x as char).to_string())
            .chain((0..100).map(|i| format!("{i:02}")))
            .chain((b'a'..=b'z').map(|x| (x as char).to_string()))
            .chain((0..200).map(|i| format!("#{i}")))
            .chain((26..702).map(code));
        move |preferred| {
            let (alias, id) = std::iter::once(preferred)
                .chain(&mut fallback)
                .find_map(|s| {
                    let id = self.single(&s)?;
                    used.insert(id).then_some((s, id))
                })
                .ok_or("Too many choices")?;
            let ids = self.ids(&alias, id);
            Ok((alias, ids))
        }
    }
    fn clip(&self, item: &Value) -> Result<std::sync::Arc<Clip>> {
        if !self.omni {
            return Err("Audio requires d1-Omni-2B".into());
        }
        if SETTINGS.audio == "off" {
            return Err("Audio disabled by D1_AUDIO".into());
        }
        Clip::decode(item).map(std::sync::Arc::new)
    }
    fn question(&self, q: &Value, spoken: Option<&Clip>) -> Result<(Question, String)> {
        let instruction = match spoken {
            Some(_) => "",
            None => q["instructions"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or("Expected text or spoken instructions")?,
        };
        let c = &q["criteria"];
        let multiple = q["multiple"].as_bool().unwrap_or(false);
        let mut kind = q["type"].as_str().unwrap_or("choice").to_owned();
        let unit = match &q["unit"] {
            Value::Null => None,
            Value::String(s) => Some(s.clone()),
            _ => return Err("Expected a string unit".into()),
        };
        let blocks = match (kind.as_str(), q.get("max")) {
            ("box", None) => 1,
            ("boxes", None) => boxes::LIMIT,
            ("boxes", Some(n)) => {
                n.as_u64()
                    .filter(|&n| (1..=boxes::LIMIT as u64).contains(&n))
                    .ok_or("boxes.max must be an integer from 1 to 16")? as usize
            }
            (_, Some(_)) => return Err("max is only valid for boxes".into()),
            _ => 0,
        };
        let mut grid = vec![];
        if q.get("range").is_some() {
            if kind != "number" || multiple {
                return Err("Only number estimates accept range".into());
            }
            kind = "estimate".into();
        } else if q.get("step").is_some() {
            return Err("step requires range".into());
        }
        let mut labels = vec![];
        let mut groups = vec![];
        let mut body = instruction.to_owned();
        let bucket = match kind.as_str() {
            "box" | "boxes" if !multiple => {
                if self.edges.is_empty() {
                    return Err("Expected the d1-2B numeric edge vocabulary and prompt v1".into());
                }
                body += &boxes::instructions(kind == "boxes");
                String::new()
            }
            "estimate" => {
                let bounds = q["range"]
                    .as_array()
                    .filter(|v| v.len() == 2)
                    .ok_or("Expected [low, high]")?;
                let low = bounds[0].as_f64().ok_or("Invalid low")?;
                let high = bounds[1].as_f64().ok_or("Invalid high")?;
                let width = high - low;
                if !width.is_finite() || width <= 0. {
                    return Err("Expected increasing finite bounds".into());
                }
                let n = if let Some(step) = q.get("step") {
                    let k = width / step.as_f64().ok_or("Invalid step")?;
                    if !k.is_finite() || k < 0.5 || (k - k.round()).abs() > 1e-9 * k {
                        return Err("Positive step must divide range".into());
                    }
                    k.round().min(127.) as usize + 1
                } else {
                    128
                };
                let step = width / (n - 1) as f64;
                grid = (0..n - 1)
                    .map(|i| low + i as f64 * step)
                    .chain([high])
                    .collect();
                let numbers = grid
                    .iter()
                    .map(|&v| {
                        if (v - v.round_ties_even()).abs() > 1e-6_f64.max(v.abs() * 1e-9) {
                            return None;
                        }
                        let label = format!("{:.0}", v.round_ties_even() + 0.);
                        Some(self.ids(&label, self.single(&label)?))
                    })
                    .collect::<Option<Vec<_>>>();
                let suffix = unit.as_ref().map(|s| format!(" {s}")).unwrap_or_default();
                body += &format!(
                    "\n\nEstimate from {} to {}{suffix}",
                    general(low),
                    general(high)
                );
                if let Some(ids) = numbers.filter(|_| self.numeric_tokens) {
                    groups = ids;
                    body += &format!(
                        ", in steps of {}. Reply with the number only.",
                        general(step)
                    );
                } else {
                    let mut aliases = self.aliases();
                    for i in 0..n {
                        let (label, ids) = if n <= 10 {
                            let digit = i.to_string();
                            let id = self.single(&digit).ok_or("Missing digit token")?;
                            (digit, vec![id])
                        } else {
                            aliases(code(i))?
                        };
                        labels.push(label);
                        groups.push(ids);
                    }
                    body+=&format!(" on {n} equally spaced values, step {}: {} is {}, {} is {}. Reply with the code only.",general(step),labels[0],general(low),labels[n-1],general(high));
                }
                choice_bucket(n).into()
            }
            "noul" if !multiple => {
                if !c.is_null() && !c.is_object() {
                    return Err("Expected yes/no criteria".into());
                }
                if c.as_object().is_some_and(|m| !m.is_empty()) {
                    body += &format!(
                        "\nYes: {}\nNo: {}",
                        c["true"].as_str().unwrap_or("None"),
                        c["false"].as_str().unwrap_or("None")
                    );
                }
                body += "\n\nReply with yes or no only.";
                groups = self.yes_no.clone();
                "noul".into()
            }
            "score" if !multiple => {
                let levels = c
                    .as_array()
                    .filter(|v| (2..=10).contains(&v.len()))
                    .ok_or("Score needs 2 to 10 levels")?;
                body.push('\n');
                for (i, v) in levels.iter().enumerate() {
                    let label = v.as_str().ok_or("Expected score label")?;
                    labels.push(label.into());
                    body += &format!("\n{i} {label}");
                    groups.push(vec![self
                        .single(&i.to_string())
                        .ok_or("Missing digit token")?]);
                }
                body += &format!("\n\nReply with a single digit 0-{} only.", levels.len() - 1);
                format!("score:{}", levels.len())
            }
            "choice" => {
                let options = c
                    .as_object()
                    .filter(|v| !v.is_empty())
                    .ok_or("Expected named choices")?;
                labels = options.keys().cloned().collect();
                let letters = labels.iter().all(|s| {
                    s.trim().chars().count() == 1 && s.trim().chars().all(char::is_alphabetic)
                });
                body += "\n\nOptions:";
                let mut aliases = self.aliases();
                for (i, (name, desc)) in options.iter().enumerate() {
                    if !desc.is_null() && !desc.is_string() {
                        return Err("Expected a string or null choice description".into());
                    }
                    let desc = desc.as_str().filter(|s| !s.is_empty());
                    if multiple {
                        body += &format!("\n{}: {}", json!(name), desc.unwrap_or(name));
                    } else {
                        let preferred = if letters {
                            name.trim().to_owned()
                        } else {
                            code(i)
                        };
                        let (alias, ids) = aliases(preferred)?;
                        body += &format!(
                            "\n{alias} {}",
                            desc.map(str::to_owned)
                                .unwrap_or_else(|| name.replace('_', " "))
                        );
                        groups.push(ids);
                    }
                }
                if multiple {
                    kind = "multiple".into();
                    body += "\n\nReply with yes or no for each option.";
                    groups = self.yes_no.clone();
                } else {
                    body += "\n\nReply with the option code only.";
                }
                choice_bucket(labels.len()).into()
            }
            "text" | "date" | "number" if !multiple => {
                let suffix = unit
                    .as_deref()
                    .filter(|s| kind == "number" && !s.is_empty())
                    .map(|s| format!(" (unit: {s})"))
                    .unwrap_or_default();
                body += &format!(
                    "\n\nRead the {kind}{suffix} from the state, or nothing if it is absent."
                );
                "text".into()
            }
            _ => return Err("Unsupported question type or multiple flag".into()),
        };
        // Typed estimates use raw logits and the inverse quantile table.
        let temperature = if multiple || kind == "estimate" {
            1.0
        } else {
            self.calibration["temperatures"][&bucket]
                .as_f64()
                .or_else(|| self.calibration["default"].as_f64())
                .unwrap_or(1.)
        };
        Ok((
            Question {
                blocks,
                grid,
                unit,
                kind,
                labels,
                groups,
                temperature,
            },
            format!(
                "{}<|im_end|>\n<|im_start|>assistant\n<think></think>",
                spoken.map(Clip::markup).unwrap_or_default() + &self.plain(&body)
            ),
        ))
    }

    pub fn prepare(&self, v: &Value) -> Result<Request> {
        let limit = SETTINGS.max_tokens;
        let set_size = match &v["set_size"] {
            Value::Null => self.set_size,
            n => n
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or("set_size must be a positive integer")?,
        };
        let audio = match &v["audio"] {
            Value::Null => &[][..],
            Value::Array(items) => items.as_slice(),
            _ => return Err("Expected an audio array".into()),
        };
        let images = match &v["images"] {
            Value::Null => &[][..],
            Value::Array(items) => items.as_slice(),
            _ => return Err("Expected an images array".into()),
        };
        let videos = match &v["videos"] {
            Value::Null => &[][..],
            Value::Array(items) => items.as_slice(),
            _ => return Err("Expected a videos array".into()),
        };
        if SETTINGS.vision == "off" && (!images.is_empty() || !videos.is_empty()) {
            return Err("Images and video disabled by D1_VISION".into());
        }
        let qs = v["questions"]
            .as_object()
            .filter(|v| !v.is_empty())
            .ok_or("Expected named questions")?;
        let header = if v["state"].is_null() {
            ""
        } else {
            "QUESTION:\n"
        };
        let mut prefix = "<|startoftext|><|im_start|>user\n".to_owned();
        let mut pictures = vec![];
        let mut total = 0;
        for item in images {
            let picture = std::sync::Arc::new(Picture::decode(item)?);
            total += picture.tokens() + 2;
            if total > limit {
                return Err("Images exceed context size".into());
            }
            prefix.push_str("<|vision_start|>");
            prefix.push_str(&"<|image|>".repeat(picture.tokens()));
            prefix.push_str("<|vision_end|>");
            pictures.push((125030, picture));
        }
        let mut soundtracks = Vec::new();
        for video in videos {
            if video["include_audio"] == true {
                if !self.omni {
                    return Err("Video audio requires d1-Omni-2B".into());
                }
                if SETTINGS.audio == "off" {
                    return Err("Audio disabled by D1_AUDIO".into());
                }
                soundtracks.push(video);
            }
            prefix.push_str("<|vision_start|>");
            for (time, pair) in Picture::video(video, if self.omni { 384 } else { 768 })? {
                total += pair.tokens() + 2;
                if total > limit {
                    return Err("Videos exceed context size".into());
                }
                prefix.push_str(&format!("<{time:.1} seconds><|vision_start|>"));
                prefix.push_str(&"<|video|>".repeat(pair.tokens()));
                prefix.push_str("<|vision_end|>");
                pictures.push((125029, std::sync::Arc::new(pair)));
            }
            prefix.push_str("<|vision_end|>");
        }
        let mut clips = vec![];
        for item in soundtracks.into_iter().chain(audio) {
            let clip = self.clip(item)?;
            total += clip.tokens() + 2;
            if total > limit {
                return Err("Media exceed context size".into());
            }
            prefix.push_str(&clip.markup());
            clips.push(clip);
        }
        let state_start = prefix.len();
        let mut positions = vec![(0, 0, 0)];
        let extract = qs
            .values()
            .any(|q| q.get("range").is_none() && reads_span(q["type"].as_str().unwrap_or("")));
        let state = match &v["state"] {
            Value::String(s) => s.clone(),
            Value::Null => String::new(),
            other => serde_json::to_string_pretty(other).map_err(|e| e.to_string())?,
        };
        let paths = if extract && !v["state"].is_string() {
            crate::values::paths(&v["state"], &state)
        } else {
            vec![]
        };
        if !header.is_empty() {
            prefix += &format!("{}\n\n\n{header}", self.plain(&state))
        }
        let binary_only = qs.values().all(|q| q["type"] == "noul");
        let mut sequences = vec![];
        let mut questions = vec![];
        for (i, (name, q)) in qs.iter().enumerate() {
            let spoken = if q["instructions"]["type"] == "audio" {
                Some(self.clip(&q["instructions"]["audio"])?)
            } else {
                None
            };
            let (question, mut suffix) = self.question(q, spoken.as_deref())?;
            let first = i % set_size == 0;
            if first {
                sequences.push(Sequence { binary_only, ..Sequence::default() })
            }
            let seq = sequences.last_mut().unwrap();
            let mut markers = vec![];
            let head = if first { prefix.as_str() } else { header };
            if question.blocks != 0 {
                boxes::markers(
                    &mut suffix,
                    head.len(),
                    question.kind == "boxes",
                    question.blocks,
                    &mut markers,
                );
                if question.kind == "boxes" && question.blocks < boxes::LIMIT {
                    let with_newline = format!("{suffix}\n");
                    let enc = self
                        .tokenizer
                        .encode(&with_newline)
                        .map_err(|e| e.to_string())?;
                    if offsets(&self.tokenizer, &with_newline, &enc)?
                        .last()
                        .is_some_and(|&(a, b)| a < suffix.len() && b == with_newline.len())
                    {
                        suffix = with_newline
                    }
                }
            }
            if reads_span(&question.kind) {
                suffix += "start:";
                markers.push(head.len() + suffix.len() - 1);
                suffix += "\nend:";
                markers.push(head.len() + suffix.len() - 1);
            }
            if question.kind == "multiple" {
                for (j, label) in question.labels.iter().enumerate() {
                    if j > 0 {
                        suffix.push('\n')
                    }
                    suffix += &self.plain(&json!(label).to_string());
                    suffix.push(':');
                    markers.push(head.len() + suffix.len() - 1);
                }
            }
            let encode = |s: &str| self.tokenizer.encode(s).map_err(|e| e.to_string());
            let text = format!("{head}{suffix}");
            let enc = encode(&text)?;
            let shared = if first {
                enc.len()
                    .checked_sub(encode(&suffix)?.len())
                    .ok_or("Invalid state boundary")?
            } else {
                0
            };
            let base = seq.tokens.len();
            for (j, &id) in enc.iter().enumerate() {
                seq.tokens.push([
                    id,
                    if j < shared {
                        0
                    } else {
                        (i % set_size + 1) as u32
                    },
                ]);
            }
            if first && !pictures.is_empty() {
                let ids = &enc;
                let mut pos = 0;
                for (token, picture) in &pictures {
                    pos += ids[pos..]
                        .iter()
                        .position(|&id| id == *token)
                        .ok_or("Missing vision placeholder")?;
                    let end = pos + picture.tokens();
                    if end > shared || ids[pos..end].iter().any(|&id| id != *token) {
                        return Err("Invalid vision placeholder layout".into());
                    }
                    seq.pictures.push((pos, picture.clone()));
                    pos = end;
                }
            }
            let mut pos = 0;
            for clip in clips.iter().filter(|_| first).chain(spoken.iter()) {
                let ids = &enc;
                pos += ids[pos..]
                    .iter()
                    .position(|&id| id == 125031)
                    .ok_or("Missing audio placeholder")?;
                let end = pos + clip.tokens();
                if end > ids.len() || ids[pos..end].iter().any(|&id| id != 125031) {
                    return Err("Invalid audio placeholder layout".into());
                }
                seq.audio.push((base + pos, clip.clone()));
                pos = end;
            }
            let offsets = if (i == 0 && extract) || !markers.is_empty() {
                offsets(&self.tokenizer, &text, &enc)?
            } else {
                Vec::new()
            };
            if i == 0 && extract {
                // Tokenizer offsets are bytes in the escaped prompt. Map inserted
                // zero-width separators back to the caller's original text.
                let escaped = self.plain(&state);
                let mut original = 0;
                let mut boundaries = vec![0; escaped.len() + 1];
                for (at, ch) in escaped.char_indices() {
                    boundaries[at] = original;
                    if state[original..].starts_with(ch) {
                        original += ch.len_utf8();
                    }
                }
                boundaries[escaped.len()] = original;
                for (j, &(a, b)) in offsets.iter().enumerate() {
                    let lo = a.saturating_sub(state_start).min(escaped.len());
                    let hi = b.saturating_sub(state_start).min(escaped.len());
                    if lo < hi {
                        let (a, b) = (boundaries[lo], boundaries[hi]);
                        if a < b && !state[a..b].trim().is_empty() {
                            positions.push((j as u32, a, b));
                        }
                    }
                }
            }
            let mut slots = vec![];
            for marker in markers {
                let slot = offsets.partition_point(|&(_, end)| end <= marker);
                if !offsets.get(slot).is_some_and(|&(start, _)| start <= marker) {
                    return Err("Missing choice marker".into());
                }
                slots.push(slot);
            }
            if slots.is_empty() {
                slots.push(enc.len() - 1)
            }
            for (i, slot) in slots.into_iter().enumerate() {
                if reads_span(&question.kind) {
                    seq.reads.extend(
                        positions
                            .iter()
                            .map(|&(row, _, _)| [(base + slot) as u32, !row]),
                    );
                }
                let groups = if question.blocks == 0 {
                    &question.groups
                } else if i % 5 == 0 {
                    &self.yes_no
                } else {
                    &self.edges
                };
                for &id in groups.iter().flatten() {
                    seq.reads.push([(base + slot) as u32, id]);
                }
            }
            if seq.tokens.len() > limit || seq.reads.len() > MAX_LOGITS {
                return Err(format!(
                    "Question set exceeds {limit} tokens or {MAX_LOGITS} answer logits"
                ));
            }
            questions.push((name.clone(), question));
        }
        Ok(Request {
            sequences,
            questions,
            state,
            paths,
            positions,
        })
    }

    pub fn answer(&self, req: &Request, scores: &[f32]) -> Value {
        let mut answers = Map::new();
        let mut scores = scores.iter();
        for (name, q) in &req.questions {
            if reads_span(&q.kind) {
                let n = req.positions.len();
                let (a, b) = scores.as_slice()[..2 * n].split_at(n);
                answers.insert(name.clone(), self.extract(req, q, a, b));
                scores = scores.as_slice()[2 * n..].iter();
                continue;
            }
            let mut read = |groups: &[Vec<u32>], temperature: f64| {
                let mut p: Vec<f64> = groups
                    .iter()
                    .map(|g| {
                        g.iter()
                            .map(|_| *scores.next().unwrap() as f64)
                            .fold(f64::NEG_INFINITY, f64::max)
                            / temperature
                    })
                    .collect();
                let peak = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                for x in &mut p {
                    *x = (*x - peak).exp();
                }
                let sum: f64 = p.iter().sum();
                for x in &mut p {
                    *x /= sum;
                }
                p
            };
            if q.blocks != 0 {
                let value = boxes::answer(
                    q.kind == "boxes",
                    q.blocks,
                    |present| read(if present { &self.yes_no } else { &self.edges }, 1.),
                    |key, p| self.calibrate(key, p),
                );
                answers.insert(name.clone(), value);
                continue;
            }
            let mut distribution = || read(&q.groups, q.temperature);
            let value = if q.kind == "multiple" {
                let mut choices = vec![];
                let mut probs = Map::new();
                for label in &q.labels {
                    let p = self.calibrate("multiple", distribution()[0]);
                    if p >= 0.5 {
                        choices.push(label)
                    }
                    probs.insert(label.clone(), json!(p));
                }
                json!({"type":"choice","choices":choices,"probabilities":probs})
            } else {
                let p = distribution();
                let best = (1..p.len()).fold(0, |a, b| if p[b] > p[a] { b } else { a });
                match q.kind.as_str() {
                    "estimate" => {
                        let quantile = |share| {
                            let level = self.interpolate("estimate", share, true);
                            let mut mass = 0.;
                            let i = p
                                .iter()
                                .position(|v| {
                                    mass += v;
                                    mass >= level
                                })
                                .unwrap_or(p.len() - 1);
                            q.grid[i]
                        };
                        json!({"type":"number","number":quantile(0.5),"interval":[quantile(0.1),quantile(0.9)],"unit":q.unit})
                    }
                    "noul" => json!({"type":"noul","noul":p[0]}),
                    "choice" => {
                        let probs: Map<_, _> = q
                            .labels
                            .iter()
                            .cloned()
                            .zip(p.iter().map(|v| json!(v)))
                            .collect();
                        json!({"type":"choice","choice":q.labels[best],"confidence":p[best],"probabilities":probs})
                    }
                    _ => {
                        let mut mass = 0.;
                        let level = p
                            .iter()
                            .position(|x| {
                                mass += x;
                                mass >= 0.5
                            })
                            .unwrap_or(p.len() - 1);
                        let probs: Map<_, _> = p
                            .iter()
                            .enumerate()
                            .map(|(i, x)| (i.to_string(), json!(x)))
                            .collect();
                        let legend: Map<_, _> = q
                            .labels
                            .iter()
                            .enumerate()
                            .map(|(i, x)| (i.to_string(), json!(x)))
                            .collect();
                        json!({"type":"score","score":level as f64,"confidence":p[best],"probabilities":probs,"legend":legend})
                    }
                }
            };
            answers.insert(name.clone(), value);
        }
        let count: usize = req.sequences.iter().map(|s| s.tokens.len()).sum();
        json!({"answers":answers,"usage":{"input_tokens":count,"output_tokens":0}})
    }
    fn extract(&self, req: &Request, q: &Question, start: &[f32], end: &[f32]) -> Value {
        let peak = start.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mass: f64 = start.iter().map(|&v| f64::from(v - peak).exp()).sum();
        let raw = 1. - f64::from(start[0] - peak).exp() / mass;
        let found = self.calibrate(&format!("found:{}", q.kind), raw);
        let mut result = json!({"type":q.kind,"text":null,"span":null,"found":found});
        let span = self.span(
            req,
            start,
            end,
            if q.kind == "text" { 512 } else { 32 },
            raw,
            found,
        );
        if let Some((mut a, mut b)) = span {
            let mut hits = req.paths.iter().filter(|(lo, hi, _)| *lo < b && a < *hi);
            let first = hits.next();
            let text = if let (Some((lo, hi, path)), None) = (first, hits.next()) {
                a = a.max(*lo);
                b = b.min(*hi);
                result["path"] = json!(path);
                let slice = &req.state[a..b];
                serde_json::from_str::<String>(&format!("\"{slice}\""))
                    .unwrap_or_else(|_| slice.into())
            } else {
                req.state[a..b].to_owned()
            };
            let begin = req.state[..a].chars().count();
            result["text"] = json!(text);
            result["span"] = json!([begin, begin + req.state[a..b].chars().count()]);
        }
        let text = result["text"].as_str().map(str::to_owned);
        let text = text.as_deref();
        match q.kind.as_str() {
            "date" => result["date"] = json!(text.and_then(|s| crate::values::date(s, &req.state))),
            "number" => {
                result["unit"] = json!(q
                    .unit
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .or_else(|| text.and_then(crate::values::unit)));
                result["number"] = text
                    .and_then(|s| crate::values::number(s, &req.state, q.unit.as_deref()))
                    .unwrap_or(Value::Null);
            }
            _ => (),
        }
        result
    }
    fn span(
        &self,
        req: &Request,
        start: &[f32],
        end: &[f32],
        cap: u32,
        raw: f64,
        found: f64,
    ) -> Option<(usize, usize)> {
        if raw < 0.5 || found < 0.5 || start.len() == 1 {
            return None;
        }
        let mut best = (f32::NEG_INFINITY, 0, 0);
        for i in 1..start.len() {
            for j in i..start.len() {
                if req.positions[j].0 - req.positions[i].0 >= cap {
                    break;
                }
                let score = start[i] + end[j];
                if score > best.0 {
                    best = (score, req.positions[i].1, req.positions[j].2)
                }
            }
        }
        let raw = &req.state[best.1..best.2];
        let a = best.1 + raw.len() - raw.trim_start().len();
        Some((a, a + raw.trim().len()))
    }
    fn calibrate(&self, name: &str, p: f64) -> f64 {
        self.interpolate(name, p, false)
    }
    fn interpolate(&self, name: &str, p: f64, inverse: bool) -> f64 {
        let Some(knots) = self.calibration["tables"][name].as_array() else {
            return p;
        };
        let mut prev = None;
        for knot in knots {
            let i = inverse as usize;
            let (x, y) = (knot[i].as_f64().unwrap(), knot[1 - i].as_f64().unwrap());
            if p <= x {
                return prev.map_or(y, |(a, b): (f64, f64)| b + (p - a) * (y - b) / (x - a));
            }
            prev = Some((x, y));
        }
        prev.map_or(p, |(_, y)| y)
    }
}
fn code(i: usize) -> String {
    if i < 26 {
        return ((b'A' + i as u8) as char).to_string();
    }
    let j = i - 26;
    if j >= 676 {
        return String::new();
    }
    format!(
        "{}{}",
        (b'A' + (j / 26) as u8) as char,
        (b'A' + (j % 26) as u8) as char
    )
}

fn choice_bucket(n: usize) -> &'static str {
    match n {
        0..=3 => "choice:small",
        4..=8 => "choice:mid",
        9..=26 => "choice:large",
        _ => "choice:inventory",
    }
}
// Match the checkpoint's six-significant-digit general format in estimate prompts.
fn general(v: f64) -> String {
    let scientific = format!("{v:.5e}");
    let (m, e) = scientific.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    if !(-4..6).contains(&e) {
        return format!("{}e{e:+03}", m.trim_end_matches('0').trim_end_matches('.'));
    }
    let fixed = format!("{v:.prec$}", prec = (5 - e) as usize);
    if fixed.contains('.') {
        fixed.trim_end_matches('0').trim_end_matches('.').into()
    } else {
        fixed
    }
}
