# d1-serve-fast

A fast HTTP server for [LiquidAI d1-2B](https://huggingface.co/LiquidAI/d1-2B) on one NVIDIA GPU. It loads the
checkpoint's own `trust_remote_code` model and engine, so prompts, picture processing, the API and the answers stay
the checkpoint's. It replaces what the profile showed was slow.

d1 answers typed questions about a text or a picture in one forward pass (`noul`, `choice`, `score`, span reads),
with nothing decoded. This server answers them 2–8× faster than the checkpoint's engine with FP8, and its decisions
stay about as close to the unquantized model as before.

## Speed

NVIDIA RTX PRO 2000 Blackwell (16 GB, 70 W). Server time per request, median. "Before" is the checkpoint's engine
with torchao FP8 per tensor, not compiled.

| Request | Before | d1-serve-fast |
| --- | ---: | ---: |
| Short text, 54 tokens | 54 ms | **7 ms** |
| Text, 829 tokens | 86 ms | **33 ms** |
| Text, 3,187 tokens | 396 ms | **119 ms** |
| Text, 12,568 tokens | 1.91 s | **0.62 s** |
| 4 short texts at once, until all answered | 52 ms | **23 ms** |
| 8 short texts at once | 114 ms | **50 ms** |
| Picture, 512×384 | 68 ms | **23 ms** |
| Picture, 1280×720 | 164 ms | **83 ms** |
| Picture, 1920×1080 | 334 ms | **152 ms** |
| Picture, 2400×1600 | 352 ms | **160 ms** |

Short requests read every weight once and run close to the card's memory bandwidth. Long ones hold the card at its
70 W power cap, where the matmuls run at about 1.6 GHz. Full tables, history and method:
[results/benchmark.md](results/benchmark.md).

## Decisions

Four synthetic sets in English, Dutch, French and Danish, scored for "does this contain personal or sensitive
data?", compared with the unquantized BF16 model. A flip is a decision on the other side of 0.5.

| Set | Before | d1-serve-fast |
| --- | ---: | ---: |
| 200 texts with and without personal data | 0 flips | 0 flips |
| 1,050 borderline texts (a first name, an internal address, an order number, a condition without a name) | 31 | 25 (28 when sent four at once) |
| 120 long documents, 600–6,000 tokens, around borderline sentences | 2 | 2 |
| 88 pictures: ID cards, emails, invoices, medical notes, a configuration with secrets, charts, screens | 0 | 0 |

Every flip lies where BF16 itself gives 0.45–0.55. The sets, their generators and the scored runs are in
[data/](data), [bench/](bench) and [results/runs/](results/runs).

## Quick start

```sh
hf download LiquidAI/d1-2B --local-dir models/d1-2B
docker compose -f docker/compose.yaml up -d --build
```

The first start compiles every request shape the server takes, about 20–25 minutes; with the compile cache in the
`d1-cache` volume a restart takes about 5. Until then `/health` does not answer.

```sh
curl -s http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "Please forward the contract to Sophie de Vries, sophie.devries@example.com.",
  "questions": {"pii": {"type": "noul", "instructions": "Does this text contain personal data?"}}
}'
# {"answers": {"pii": {"type": "noul", "noul": 0.9376}}, "usage": {"input_tokens": 44, "output_tokens": 0},
#  "runtime_ms": 7, ...}
```

Without Docker: Python 3.12, a CUDA 13 driver, and the packages pinned in [docker/Dockerfile](docker/Dockerfile),
then `python -m d1_serve_fast --checkpoint models/d1-2B --port 8080 --fast-pictures`.

## API

`POST /v1/systemone` takes a named `questions` object, an optional `state` (text or JSON) and at most one picture
in `images`, as a `data:image/jpeg`, `png` or `webp` base64 URL. Question types and their fields are the
checkpoint's, see its [model card](https://huggingface.co/LiquidAI/d1-2B). The response adds `runtime_ms`, and the
header `X-D1-Batch-Size` tells how many requests ran together. `GET /health` returns the precision and the active
options. A request too large for the GPU's memory gets `503`.

## Options

| Flag | Default | |
| --- | --- | --- |
| `--fast-pictures` | off | Picture downscaling on four threads, the processor's resize and normalization on the GPU |
| `--graph-max-tokens` | 512 | Longest lone text that replays a CUDA graph |
| `--batch-wait-ms` | 0 | Time to collect a batch when a request arrives alone |
| `--quant` | `row` | FP8 scale per `row` or per `tensor`, or `none` for BF16 |
| `--no-graphs`, `--no-warm`, `--compile none` | | Turn off CUDA graphs, the startup warm-up, compilation |
| `--fp4 mlp`, `--fp8-attention`, `--vision-fp8` | off | Experiments; see [why they are off](docs/design.md#tested-and-left-off) |

## How it works

In short (details, measurements and sources in [docs/design.md](docs/design.md)):

- FP8 weights and activations with a scale per row, and the linears that read one input fused into one matmul.
- The language model and the vision encoder compiled, and every request shape compiled at startup, so no request
  waits for a compile.
- One-question texts replay CUDA graphs, and up to four that arrive together are packed back to back into one
  graph, each its own segment.
- The last two layers run only for the last tokens when only the last token's answer is read.
- Only the answer options' logits are computed, not the vocabulary's.
- Pictures go through the vision encoder one at a time, without a CPU–GPU sync mid-forward.
- Fixed on the way: in a batch of different lengths, FP8 turned an all-zero padded row into NaN, which reached the
  real answers.

## Requirements and limits

- An NVIDIA GPU with FP8 tensor cores (Ada, Hopper, Blackwell). Measured on one Blackwell workstation card
  (sm_120) on Linux only.
- About 3 GB of GPU memory at rest, plus room for the longest request or batch.
- Batches of up to four requests. Graphs serve one-question texts; anything else runs the compiled engine.

## License

The code is under the [Apache License 2.0](LICENSE). The d1-2B checkpoint is not part of this repository; Liquid AI
licenses it under the LFM Open License v1.0. See [NOTICE](NOTICE).
