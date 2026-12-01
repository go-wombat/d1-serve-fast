# Benchmark

## Setup

- **GPU:** NVIDIA RTX PRO 2000 Blackwell (sm_120), 16 GB, 288 GB/s, 70 W power limit.
- **Host:** Intel Core i7-12700, Linux.
- **Software:** Python 3.12, PyTorch 2.14.0 (CUDA 13.0), torchvision 0.29.0, torchao 0.17.0, Triton 3.8.0,
  Transformers 5.22.1.
- **Checkpoint:** [LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B).
- **"Original":** the checkpoint's engine with torchao FP8 W8A8 per tensor, not compiled, behind the same HTTP API.

Times are the server's `runtime_ms`, the median of each set's repetitions after warm calls (`bench/speed.py`;
pictures: `bench/score.py --pictures`, then `bench/compare.py --speed`). The raw runs are in [runs/](runs).

## Text, by length

| Tokens | Original | Compiled, FP8 per row | + fused, graphs, no batch wait | NVFP4 MLP (left off) | **0.1.0** |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 54 | 53.5 | 10 | 7 | 6 | **7** |
| 87 | 58 | 11 | 7 | 6 | **7** |
| 202 | 59 | 15 | 10.5 | 8 | **11** |
| 411 | 55 | 25 | 19 | 14 | **19** |
| 829 | 85.5 | 40 | 35 | 29 | **33** |
| 1,609 | 164 | 74 | 63 | 52 | **60** |
| 3,187 | 396 | 141 | 126 | 108 | **119** |
| 6,309 | 906 | 307 | 271 | 293 | **257** |
| 12,568 | 1,908.5 | 701.5 | 688.5 | 564.5 | **618** |

ms. Runs: `original.speed.json`, `phase2.speed.json` (third column), `nvfp4-mlp.speed.json`,
`d1-serve-fast.speed.json`.

## Requests at once

Short texts (40 words), the median time until all are answered.

| At once | Original | Compiled | + graphs | **0.1.0** |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 58.1 | 25.0 | 16.3 | **12.3** |
| 4 | 52.5 | 32.3 | 25.0 | **22.8** |
| 8 | 113.8 | 60.4 | 55.2 | **49.5** |

A lone request starts at once, so of four sent together the first usually runs alone (7 ms) and the other three
as one packed graph (10 ms); four packed together take 15 ms.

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
