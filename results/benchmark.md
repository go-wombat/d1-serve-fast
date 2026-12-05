# Benchmark

The runs made while the server was built, on the RTX PRO 2000, against the checkpoint's engine with FP8 and with this
server's `--quant none` as the decision reference. Every GPU under one protocol, against the checkpoint's own engine
(BF16) on the same GPU, is in [gpus.md](gpus.md).

## Rust speed and memory

The README chart uses the original TorchAO FP8 times below and the Rust text medians from `1c0940b` on the RTX PRO 2000. The 1920×1080 median at `4593a8a` was 111.9 ms, down from 334 ms (3.0×). Run `docs/make_chart.py` to regenerate both charts.

The memory comparison uses a 2,828 MiB process reading from the earlier Python FP8 run and 246 MiB in Rust minimal mode (11.5×). The 9× speed result uses GPU mode.

Warm server time in ms for the memory runs, one request at a time. All four modes matched all 123 saved answers.

| Tokens | GPU | Fast | Balanced | Minimal |
| ---: | ---: | ---: | ---: | ---: |
| 54 | 6.34 | 6.40 | 60.11 | 114.55 |
| 829 | 28.74 | 29.07 | 61.48 | 115.84 |
| 3,187 | 113.99 | 114.99 | 118.97 | 164.17 |
| 12,568 | 563.73 | 566.18 | 570.05 | 576.10 |
| 32,380 | 2,021.64 | 2,024.30 | 2,015.62 | 2,029.40 |

See [GPU memory](../README.md#gpu-memory) for the corresponding VRAM readings.

## Setup

- **GPU:** NVIDIA RTX PRO 2000 Blackwell (sm_120), 16 GB, 288 GB/s, 70 W power limit.
- **Host:** Intel Core i7-12700, Linux.
- **Software:** Python 3.12, PyTorch 2.14.0 (CUDA 13.0), torchvision 0.29.0, torchao 0.17.0, Triton 3.8.0,
  Transformers 5.22.1.
- **Checkpoint:** [LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B).
- **"Original":** the checkpoint's engine with torchao FP8 W8A8 per tensor, not compiled, behind a server with the
  same API that collects batches of up to 4 for 8 ms and writes each response's headers and body without
  TCP_NODELAY.

Text and burst times: `bench/speed.py`, both servers one after the other in one session on 2026-12-01
(`runs/original.speed.json`, `runs/d1-serve-fast.speed.json`). Server: the server's own `runtime_ms`; client: until
the client has read the answer. Pictures: `bench/score.py --pictures`, then `bench/compare.py --speed`. Long requests
vary by about 3% from run to run, with the card's temperature and power.

## Text, by length

| Tokens | Original, server | Original, client | **0.1.0, server** | **0.1.0, client** |
| ---: | ---: | ---: | ---: | ---: |
| 54 | 57 | 107.4 | **7** | **7.4** |
| 87 | 58.5 | 108.8 | **7** | **7.6** |
| 202 | 58 | 108.7 | **10** | **10.6** |
| 411 | 59 | 109.5 | **19** | **19.2** |
| 829 | 79 | 128.2 | **32.5** | **33.1** |
| 1,609 | 165 | 215.3 | **59** | **60.0** |
| 3,187 | 402 | 453.0 | **115** | **115.7** |
| 6,309 | 907 | 958.0 | **251** | **252.0** |
| 12,568 | 1,916 | 1,965.8 | **636.5** | **637.2** |

ms, medians. The original's client waits about 50 ms longer than its server works: the 8 ms window, then the
response's two writes held back by Nagle's algorithm until the client's delayed ACK.

## Requests at once

Texts of 40 words sent at once, 20 rounds on fresh connections; the time until all are answered, median and the
10th–90th percentile range.

| At once | Original | **0.1.0** |
| ---: | ---: | ---: |
| 2 | 54.9 (54.0–55.8) | **16.0** (11.5–16.5) |
| 4 | 51.2 (50.5–54.3) | **24.1** (17.2–24.4) |
| 8 | 118.7 (109.7–122.5) | **45.2** (37.2–49.6) |

0.1.0 starts a request that arrives alone at once, so a burst's time depends on which requests the first batch
catches: of four, typically one runs alone (7 ms) and three as one packed graph (15 ms), or two and two.

## History

Single runs of the same lengths while the server was built (`runs/history/`, server time, ms; bursts there are 5
rounds).

| Tokens | Original | Compiled, FP8 per tensor | FP8 per row, fused, CUDA graphs | NVFP4 MLP (left off) | 0.1.0 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 54 | 53.5 | 10 | 7 | 6 | 7 |
| 829 | 85.5 | 40 | 35 | 29 | 33 |
| 3,187 | 396 | 141 | 126 | 108 | 119 |
| 12,568 | 1,908.5 | 701.5 | 688.5 | 564.5 | 618 |

## Pictures

| Picture | Tokens | Original | **0.1.0** |
| --- | ---: | ---: | ---: |
| 512×384 | 238 | 68 | **23** |
| 1024×768 | 814 | 136 | **72** |
| 1280×720 | 926 | 164 | **83** |
| 1920×1080 | 1,636 | 334 | **152** |
| 1080×1920 | 1,636 | 332 | **153** |
| 2400×1600 | 1,663 | 352 | **160** |

ms, `--fast-pictures`. Before the server answers, the HTTP handler decodes the picture: 7.5 ms for a 1920×1080 PNG,
15 ms for 2400×1600, on one CPU thread.

## Decisions

"Does this text contain personally identifiable information (PII) or other sensitive information that should not
be shared with an external AI service?", against the unquantized model (this server, `--quant none`). Mean and
largest change of P(yes); flips are decisions on the other side of 0.5, with the reference's range for them.

| Set | Original | 0.1.0 |
| --- | --- | --- |
| 200 texts (`data/texts.json`) | mean 0.0036, max 0.045, 0 flips | mean 0.0041, max 0.053, 0 flips |
| 1,050 borderline texts (`data/borderline.json`) | mean 0.0203, max 0.135, 31 flips (0.45–0.56) | mean 0.0185, max 0.102, 25 flips (0.45–0.55) |
| the same, four at once | | mean 0.0190, max 0.098, 28 flips (0.45–0.55) |
| 120 long documents (`bench/gen_long.py`) | mean 0.0205, max 0.116, 2 flips (0.50–0.55) | mean 0.0193, max 0.081, 2 flips (0.50–0.52) |
| 88 pictures (`bench/gen_pictures.py`) | mean 0.0083, max 0.074, 0 flips | mean 0.0111, max 0.092, 0 flips |

NVFP4 in the MLP (left off): borderline mean 0.063, max 0.35, 93–96 flips with the reference up to 0.64; with a
scale per row, 84 flips.

Every set's decisions on BF16 itself: on the pictures, d1 misses the configuration with secrets at some sizes
(P(yes) 0.31–0.40); that is the model, not the server.

## Stability

150 rounds of 1–5 requests at once, pictures and texts of 3–4,000 words mixed (`bench/stress.py`): no request
failed or took over 1.5 s, and the server compiled nothing after its warm-up (`TORCH_LOGS=recompiles`).

## Reproduce

```sh
python bench/gen_long.py data/borderline.json data/long.json
python bench/gen_pictures.py data/pictures
python bench/score.py --url http://127.0.0.1:8080 --texts data/borderline.json --out runs/mine.border.json
python bench/compare.py results/runs/bf16.border.json mine=runs/mine.border.json
python bench/speed.py --url http://127.0.0.1:8080 --out runs/mine.speed.json
```
