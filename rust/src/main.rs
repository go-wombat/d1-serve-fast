//! Desktop d1 worker. One GPU stream serves JSON lines or HTTP.
mod boxes;
mod prompt;
mod values;
use d1_rows::native::{Engine, MAX_LOGITS, SETTINGS};
use http_body_util::{BodyExt, Full, Limited};
use hyper::{body::Bytes, server::conn::http1, service::service_fn, Method};
use hyper_util::rt::TokioIo;
use prompt::{Prompt, Request};
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, Write},
    net::TcpStream,
    path::PathBuf,
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, oneshot};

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
            if tokens + s.tokens.len() > SETTINGS.max_tokens
                || reads + s.reads.len() > MAX_LOGITS
                || packed.len() == SETTINGS.max_batch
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

/// A request a connection hands to the batching loop, with the channel for its status, body and batch size.
enum Call {
    Health,
    Ask(Value),
}
type Answer = (u16, Value, Option<usize>);
struct Job {
    call: Call,
    done: oneshot::Sender<Answer>,
}

async fn handle(
    req: hyper::Request<hyper::body::Incoming>,
    jobs: mpsc::UnboundedSender<Job>,
) -> Result<hyper::Response<Full<Bytes>>, oneshot::error::RecvError> {
    let call = if *req.method() == Method::GET && req.uri() == "/health" {
        Some(Call::Health)
    } else if *req.method() != Method::POST
        || !(req.uri() == "/v1/systemone" || req.uri() == "/decisions/v1/systemone")
    {
        None
    } else {
        let body = Limited::new(req.into_body(), 43_000_000).collect().await;
        match body.map(|b| serde_json::from_slice(&b.to_bytes())) {
            Ok(Ok(Value::Array(items))) => return batch(items, &jobs).await,
            Ok(Ok(body)) => Some(Call::Ask(body)),
            _ => {
                return Ok(response((
                    400,
                    json!({"error":"Invalid request body"}),
                    None,
                )))
            }
        }
    };
    let Some(call) = call else {
        return Ok(response((404, json!({"error":"Not found"}), None)));
    };
    let (done, answer) = oneshot::channel();
    let _ = jobs.send(Job { call, done });
    Ok(response(answer.await?))
}

// Feed the existing queue in bounded groups. Each receiver keeps its input position.
async fn batch(
    items: Vec<Value>,
    jobs: &mpsc::UnboundedSender<Job>,
) -> Result<hyper::Response<Full<Bytes>>, oneshot::error::RecvError> {
    if items.is_empty() {
        return Ok(response((400, json!({"error":"Empty batch"}), None)));
    }
    let mut results = Vec::with_capacity(items.len());
    let mut largest = 1;
    let mut items = items.into_iter();
    while items.len() > 0 {
        let mut pending = Vec::new();
        for item in items.by_ref().take(SETTINGS.max_batch) {
            let (done, answer) = oneshot::channel();
            let _ = jobs.send(Job {
                call: Call::Ask(item),
                done,
            });
            pending.push(answer);
        }
        for answer in pending {
            let (status, mut value, size) = answer.await?;
            if status != 200 {
                value["index"] = json!(results.len());
                return Ok(response((status, value, None)));
            }
            largest = largest.max(size.unwrap_or(1));
            results.push(value);
        }
    }
    Ok(response((200, Value::Array(results), Some(largest))))
}

fn response((status, value, batch): Answer) -> hyper::Response<Full<Bytes>> {
    let mut res = hyper::Response::builder()
        .status(status)
        .header("Content-Type", "application/json")
        .header("Cache-Control", "no-store");
    if let Some(n) = batch {
        res = res.header("X-D1-Batch-Size", n);
    }
    res.body(Full::new(Bytes::from(value.to_string()))).unwrap()
}

/// One task per connection, each passing its requests to the batching loop.
async fn accept(listener: tokio::net::TcpListener, jobs: mpsc::UnboundedSender<Job>) {
    loop {
        let Ok((stream, _)) = listener.accept().await else {
            continue;
        };
        let _ = stream.set_nodelay(true);
        let jobs = jobs.clone();
        tokio::spawn(async move {
            let service = service_fn(move |req| handle(req, jobs.clone()));
            let _ = http1::Builder::new()
                .serve_connection(TokioIo::new(stream), service)
                .await;
        });
    }
}

fn serve(
    addr: &str,
    engine: &mut Engine,
    prompt: &Prompt,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()?
        .block_on(batches(addr, engine, prompt))
}

/// HTTP and the GPU share one thread: a batch runs in place, its answers go out as soon as it ends, and the requests
/// that arrived meanwhile are read then, as the next batch forms.
async fn batches(
    addr: &str,
    engine: &mut Engine,
    prompt: &Prompt,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let (jobs, mut queue) = mpsc::unbounded_channel();
    tokio::spawn(accept(listener, jobs));
    eprintln!("Ready: native d1 on {addr}");
    let mut recent = 0u32;
    let idle = Duration::from_secs(engine.idle_secs);
    let mut last_inference = Instant::now();
    loop {
        let mut asks = vec![];
        let first = if !idle.is_zero() && engine.can_trim() {
            let remaining = idle.saturating_sub(last_inference.elapsed());
            if remaining.is_zero() {
                engine.trim_workspace();
                continue;
            }
            match tokio::time::timeout(remaining, queue.recv()).await {
                Ok(job) => job,
                Err(_) => {
                    engine.trim_workspace();
                    continue;
                }
            }
        } else {
            queue.recv().await
        };
        let mut next = Some(first.ok_or("HTTP stopped")?);
        let wait_ms = SETTINGS.wait_ms.unwrap_or(if recent != 0 { 1.0 } else { 0.0 });
        let deadline = Instant::now() + Duration::from_secs_f64(wait_ms / 1000.);
        while let Some(job) = next {
            match job.call {
                Call::Health => {
                    let _ = job.done.send((
                        200,
                        json!({
                            "status": "ok",
                            "model": if prompt.omni {"d1-Omni-2B"} else {"d1"},
                            "audio": if prompt.omni { SETTINGS.audio } else { "off" },
                            "vision": SETTINGS.vision,
                            "audio_formats": if prompt.omni && SETTINGS.audio != "off" {vec!["wav","mp3","ogg","flac","mp4"]} else {vec![]},
                            "video_formats": if SETTINGS.vision == "off" { vec![] } else { vec!["mp4","frames"] },
                            "set_size": prompt.set_size,
                            "batch_requests": true,
                            "precision": engine.precision(),
                            "vision_projection_precision": match engine.vision_int8().as_str() {"1" => "INT8".into(), "0" => "BF16".into(), groups => format!("INT8 {groups}")},
                            "engine": "rust",
                            "sm": engine.sm,
                            "max_tokens": SETTINGS.max_tokens,
                            "cuda_device": SETTINGS.gpu,
                            "memory_requested": SETTINGS.memory,
                            "memory": match (engine.compact, engine.ram_layers) {
                                (false, _) => "gpu",
                                (true, 0) => "fast",
                                (true, 12) => "balanced",
                                (true, 24) => "minimal",
                                _ => "custom",
                            },
                            "ram_layers": engine.ram_layers,
                            "mlp_cache": SETTINGS.mlp_cache,
                            "mlp_cache_bytes": engine.mlp_cache_bytes(),
                            "prefix_cache": SETTINGS.prefix_tokens > 0,
                            "prefix_cache_tokens": SETTINGS.prefix_tokens,
                            "mlp_chunk_size": engine.tile,
                            "warmup": SETTINGS.warmup,
                            "vram_mib": SETTINGS.vram_mib,
                            "idle_secs": engine.idle_secs,
                            "graphs": SETTINGS.graphs,
                            "batch_wait_ms": SETTINGS.wait_ms,
                            "adaptive_batching": SETTINGS.wait_ms.is_none(),
                            "max_batch": SETTINGS.max_batch,
                            "image_formats": if SETTINGS.vision == "off" { vec![] } else { vec!["jpeg", "png", "webp"] },
                            "question_types": ["noul", "choice", "score", "text", "number", "date", "box", "boxes"],
                            "max_boxes": boxes::LIMIT
                        }),
                        None,
                    ));
                }
                Call::Ask(body) => asks.push((job.done, body)),
            }
            if asks.len() == SETTINGS.max_batch {
                break;
            }
            // Each turn lets the connections with data waiting read their requests. Polling until the deadline keeps
            // its microseconds: Tokio's timers round up to whole milliseconds.
            next = loop {
                tokio::task::yield_now().await;
                if let Ok(job) = queue.try_recv() {
                    break Some(job);
                }
                if asks.is_empty() || Instant::now() >= deadline {
                    break None;
                }
            };
        }
        // Preparing a request takes about 0.4 ms on a desktop CPU, mostly tokenizing: the batch's requests are
        // prepared at once, the first on this thread and each other one on its own.
        let prepared: Vec<_> = std::thread::scope(|s| {
            let others: Vec<_> = asks
                .iter()
                .skip(1)
                .map(|(_, body)| s.spawn(|| prompt.prepare(body)))
                .collect();
            let first = asks.first().map(|(_, body)| prompt.prepare(body));
            first
                .into_iter()
                .chain(others.into_iter().map(|t| t.join().unwrap()))
                .collect()
        });
        let mut clients = vec![];
        let mut requests = vec![];
        for ((done, _), r) in asks.into_iter().zip(prepared) {
            match r {
                Ok(r) => {
                    clients.push(done);
                    requests.push(r);
                }
                Err(e) => {
                    let _ = done.send((400, json!({"error":e}), None));
                }
            }
        }
        if clients.is_empty() {
            continue;
        }
        recent = (recent << 1) | u32::from(clients.len() > 1);
        let start = Instant::now();
        let results = infer(engine, prompt, &requests);
        last_inference = Instant::now();
        let ms = last_inference.duration_since(start).as_secs_f64() * 1000.;
        for (done, (mut value, n)) in clients.into_iter().zip(results) {
            value["runtime_ms"] = json!(ms);
            value["precision"] = json!(engine.precision());
            value["quantization_recipe"] = json!(engine.recipe());
            let _ = done.send((200, value, Some(n)));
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
        let request = serde_json::from_str(&line?).map_err(|e| e.to_string());
        let value = match request.and_then(|v| prompt.prepare(&v)) {
            Ok(r) => infer(&mut engine, &prompt, &[r]).remove(0).0,
            Err(e) => json!({"error":e}),
        };
        println!("{value}");
    }
    Ok(())
}
