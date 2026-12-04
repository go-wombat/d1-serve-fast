//! JSON lines for one d1-2B yes/no question per text.
use d1_rows::native::Engine;
use serde_json::{json, Value};
use std::{
    fs,
    io::{self, BufRead},
    path::PathBuf,
};
use tokenizers::Tokenizer;

fn plain(text: &str, specials: &[String]) -> String {
    let mut out = text.to_owned();
    for name in specials {
        if out.contains(name) {
            let mut escaped = name.clone();
            escaped.insert(name.chars().next().unwrap().len_utf8(), '\u{200b}');
            out = out.replace(name, &escaped);
        }
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("Usage: d1-text CHECKPOINT")?,
    );
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let mut specials: Vec<_> = tokenizer
        .get_added_tokens_decoder()
        .into_values()
        .filter(|v| v.special && v.content.chars().count() > 1 && !v.content.contains('\u{200b}'))
        .map(|v| v.content)
        .collect();
    specials.sort_by_key(|s| std::cmp::Reverse(s.len()));
    let calibration: Value = serde_json::from_slice(&fs::read(dir.join("calibration.json"))?)?;
    let temperature = calibration["temperatures"]["noul"]
        .as_f64()
        .or_else(|| calibration["default"].as_f64())
        .ok_or("Missing calibration temperature")?;
    let mut forms = [0; 6];
    for (dst, words) in forms
        .chunks_mut(3)
        .zip([["yes", "Yes", "YES"], ["no", "No", "NO"]])
    {
        let mut n = 0;
        for word in words {
            if let &[id] = tokenizer.encode(word, false)?.get_ids() {
                dst[n] = id;
                n += 1;
            }
        }
        if n == 0 {
            return Err("Missing single-token answer".into());
        }
        // Repeating a spelling leaves the group's maximum unchanged.
        let first = dst[0];
        dst[n..].fill(first);
    }
    let mut engine = Engine::load(&dir);
    let mut answer = |line: &str| -> Result<Value, String> {
        let v: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
        let state = v["state"].as_str().ok_or("Expected string state")?;
        let qs = v["questions"]
            .as_object()
            .filter(|q| q.len() == 1)
            .ok_or("Expected one question")?;
        let (name, q) = qs.iter().next().unwrap();
        if v.as_object().unwrap().len() != 2
            || q["type"] != "noul"
            || q.as_object().unwrap().len() != 2
        {
            return Err(
                "Only text state and one noul question with instructions are supported".into(),
            );
        }
        let question = q["instructions"]
            .as_str()
            .ok_or("Expected string instructions")?;
        let state = plain(state, &specials);
        let question = plain(question, &specials);
        let prompt = format!(
            "<|startoftext|><|im_start|>user\n{state}\n\n\nQUESTION:\n{question}\n\n\
             Reply with yes or no only.<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        let tokens = tokenizer.encode(prompt, false).map_err(|e| e.to_string())?;
        let p = engine.score(tokens.get_ids(), &forms, temperature)?;
        Ok(
            json!({"answers":{(name):{"type":"noul","noul":p}},"usage":{"input_tokens":tokens.len(),"output_tokens":0}}),
        )
    };
    for line in io::stdin().lock().lines() {
        println!(
            "{}",
            answer(&line?).unwrap_or_else(|error| json!({"error":error}))
        );
    }
    Ok(())
}
