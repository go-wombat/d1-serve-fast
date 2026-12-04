//! Desktop d1 worker. One GPU stream serves JSON lines or HTTP.
mod boxes;
mod prompt;
mod values;
use d1_rows::native::{Engine, MAX, MAX_LOGITS};
use prompt::{Prompt, Request};
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, Read, Write},
    net::TcpStream,
    path::PathBuf,
    time::{Duration, Instant},
};
use tiny_http::{Header, Method, Response, Server};

const MAX_BATCH: usize = 4;

fn infer(engine: &mut Engine, prompt: &Prompt, requests: &[Request]) -> Vec<(Value, usize)> {
    let seqs: Vec<_> = requests
        .iter()
        .enumerate()
        .flat_map(|(i, r)| r.sequences.iter().map(move |s| (i, s)))
        .collect();
    let mut scores = vec![vec![]; requests.len()];
    let mut sizes = vec![1; requests.len()];
    let mut start = 0;
    while start < seqs.len() {
        let (mut tokens, mut reads) = (0, 0);
        let mut packed = vec![];
        for &(_, s) in &seqs[start..] {
            if tokens + s.tokens.len() > MAX
                || reads + s.reads.len() > MAX_LOGITS
                || packed.len() == MAX_BATCH
            {
                break;
            }
            tokens += s.tokens.len();
            reads += s.reads.len();
            packed.push(s);
        }
        let logits = engine.logits(&packed);
        let mut offset = 0;
        let group = &seqs[start..start + packed.len()];
        // Flattening preserves request order, so each client's sequences are contiguous.
        let clients = group.chunk_by(|a, b| a.0 == b.0).count();
        for &(i, s) in group {
            let end = offset + s.reads.len();
            scores[i].extend_from_slice(&logits[offset..end]);
            sizes[i] = sizes[i].max(clients);
            offset = end;
        }
        start += packed.len();
    }
    requests
        .iter()
        .enumerate()
        .map(|(i, r)| (prompt.answer(r, &scores[i]), sizes[i]))
        .collect()
}

fn reply(req: tiny_http::Request, status: u16, value: Value, batch: Option<usize>) {
    let mut res = Response::from_string(value.to_string())
        .with_status_code(status)
        .with_header(Header::from_bytes("Content-Type", "application/json").unwrap())
        .with_header(Header::from_bytes("Cache-Control", "no-store").unwrap());
    if let Some(n) = batch {
        res.add_header(Header::from_bytes("X-D1-Batch-Size", n.to_string()).unwrap());
    }
    let _ = req.respond(res);
}

fn serve(
    addr: &str,
    engine: &mut Engine,
    prompt: &Prompt,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let server = Server::http(addr)?;
    eprintln!("Ready: native d1 on {addr}");
    let mut recent = 0u32;
    loop {
        let mut clients = vec![];
        let mut requests = vec![];
        let mut next = Some(server.recv()?);
        let deadline = Instant::now()
            + if recent != 0 {
                Duration::from_millis(1)
            } else {
                Duration::ZERO
            };
        while let Some(mut req) = next {
            if req.method() == &Method::Get && req.url() == "/health" {
                reply(
                    req,
                    200,
                    json!({
                        "status": "ok",
                        "model": if prompt.omni {"d1-Omni-2B"} else {"d1"},
                        "audio_formats": if prompt.omni {vec!["wav","mp3","ogg","flac","mp4"]} else {vec![]},
                        "video_formats": if prompt.omni {vec!["mp4"]} else {vec![]},
                        "precision": engine.precision(),
                        "vision_projection_precision": match engine.vision_int8().as_str() {"1" => "INT8".into(), "0" => "BF16".into(), groups => format!("INT8 {groups}")},
                        "engine": "rust",
                        "sm": engine.sm,
                        "max_tokens": MAX,
                        "max_batch": MAX_BATCH,
                        "image_formats": ["jpeg", "png", "webp"],
                        "question_types": ["noul", "choice", "score", "text", "number", "date", "box", "boxes"],
                        "max_boxes": boxes::LIMIT
                    }),
                    None,
                );
            } else if req.method() != &Method::Post
                || !matches!(req.url(), "/v1/systemone" | "/decisions/v1/systemone")
            {
                reply(req, 404, json!({"error":"Not found"}), None);
            } else {
                let mut body = String::new();
                let parsed = match req.as_reader().take(43_000_001).read_to_string(&mut body) {
                    Ok(n) if n <= 43_000_000 => prompt.prepare(&body),
                    _ => Err("Invalid request body".into()),
                };
                match parsed {
                    Ok(r) => {
                        clients.push(req);
                        requests.push(r);
                    }
                    Err(e) => reply(req, 400, json!({"error":e}), None),
                }
            }
            if clients.len() == MAX_BATCH {
                break;
            }
            next = if !clients.is_empty() && Instant::now() < deadline {
                server.recv_timeout(deadline.saturating_duration_since(Instant::now()))?
            } else {
                server.try_recv()?
            };
        }
        if clients.is_empty() {
            continue;
        }
        recent = (recent << 1) | u32::from(clients.len() > 1);
        let start = Instant::now();
        let results = infer(engine, prompt, &requests);
        let ms = start.elapsed().as_secs_f64() * 1000.;
        for (req, (mut value, n)) in clients.into_iter().zip(results) {
            value["runtime_ms"] = json!(ms);
            value["precision"] = json!(engine.precision());
            value["quantization_recipe"] = json!(engine.recipe());
            reply(req, 200, value, Some(n));
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("Usage: d1-text CHECKPOINT [--listen ADDRESS]")?;
    if path == "--health" {
        let mut stream = TcpStream::connect(args.next().ok_or("Expected address")?)?;
        stream.set_read_timeout(Some(Duration::from_secs(3)))?;
        stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")?;
        let mut status = String::new();
        io::BufReader::new(stream).read_line(&mut status)?;
        if status.split_whitespace().nth(1) != Some("200") {
            return Err("Unhealthy worker".into());
        }
        return Ok(());
    }
    let dir = PathBuf::from(path);
    let prompt = Prompt::load(&dir)?;
    let mut engine = Engine::load(&dir);
    if let Some(flag) = args.next() {
        if flag != "--listen" {
            return Err("Expected --listen ADDRESS".into());
        }
        return serve(
            &args.next().ok_or("Expected address")?,
            &mut engine,
            &prompt,
        );
    }
    for line in io::stdin().lock().lines() {
        let value = match prompt.prepare(&line?) {
            Ok(r) => infer(&mut engine, &prompt, &[r]).remove(0).0,
            Err(e) => json!({"error":e}),
        };
        println!("{value}");
    }
    Ok(())
}
