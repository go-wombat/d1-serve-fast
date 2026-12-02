# d1-serve-fast

A fast HTTP server for [LiquidAI d1-2B](https://huggingface.co/LiquidAI/d1-2B) on one NVIDIA GPU. It loads the
checkpoint's own `trust_remote_code` model and engine, so prompts, picture processing, the API and the answers stay
the checkpoint's. It replaces what the profile showed was slow.

d1 answers typed questions about a text or a picture in one forward pass (`noul`, `choice`, `score`, span reads),
with nothing decoded. On an RTX PRO 2000 this server spends 2–8× less time on them than the checkpoint's engine with
FP8, and its decisions stay about as close to the unquantized model as before.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark.svg">
  <img src="docs/speed-light.svg" width="820" alt="How many times faster than the checkpoint's engine with FP8, the server's own time: short text 8.1 times (57 to 7 ms), 829 tokens 2.4 times, 3,187 tokens 3.5 times, 12,568 tokens 3.0 times, a 1920 by 1080 picture 2.2 times.">
</picture>

## Speed

How many times faster than the checkpoint's own engine on the same card:

| | H100 | RTX 4090 | A40 | RTX PRO 2000 |
| --- | :---: | :---: | :---: | :---: |
| Short text | **7.3×**<br><sub>22 → 3 ms</sub> | **4.7×**<br><sub>14 → 3 ms</sub> | **3.9×**<br><sub>35 → 9 ms</sub> | **8.1×**<br><sub>57 → 7 ms</sub> |
| Text, 3,000 words | **2.2×**<br><sub>44 → 20 ms</sub> | **2.0×**<br><sub>92 → 45 ms</sub> | **1.6×**<br><sub>177 → 108 ms</sub> | **3.5×**<br><sub>402 → 115 ms</sub> |
| Text, 12,000 words | **2.2×**<br><sub>178 → 80 ms</sub> | **2.2×**<br><sub>470 → 210 ms</sub> | **1.6×**<br><sub>722 → 450 ms</sub> | **3.4×**<br><sub>1,916 → 565 ms</sub> |
| Picture, 1920×1080 | **2.4×**<br><sub>106 → 44 ms</sub> | **2.2×**<br><sub>134 → 62 ms</sub> | **1.6×**<br><sub>236 → 152 ms</sub> | **2.2×**<br><sub>334 → 152 ms</sub> |

On the RTX PRO 2000 against the engine with FP8, as in the chart. All runs: [results/gpus.md](results/gpus.md).

How many times faster than [SGLang](docs/design.md#against-sglang) on the same RTX 4090, with the same weights:

| | RTX 4090 |
| --- | :---: |
| Short text | **12×**<br><sub>36 → 3 ms</sub> |
| Text, 750 words | **2.8×**<br><sub>36 → 13 ms</sub> |
| 8 texts at once | **4.2×**<br><sub>85 → 20 ms</sub> |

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

The server answers once the CUDA graphs for short texts are captured; the other request shapes then compile in the
background, between requests, and `/health` says `warming` until they are done (`ok`). From an empty compile cache
that takes about 20 minutes on the RTX PRO 2000; with the cache in the `d1-cache` volume a restart takes a few. A
request of a shape not compiled yet waits for its compile.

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
| `--graph-max-tokens` | [by GPU](docs/design.md#settings-by-gpu) | Longest lone text that replays a CUDA graph |
| `--batch-wait-ms` | 0 | Time to collect a batch when a request arrives alone |
| `--max-batch` | 4 | Requests answered in one pass, and packed into one CUDA graph |
| `--graph-buckets` | [by GPU](docs/design.md#settings-by-gpu) | Token lengths of the CUDA graphs |
| `--fuse-mlp` | [by GPU](docs/design.md#settings-by-gpu) | The MLP's gate and up projections as one matmul (`--no-fuse-mlp`: two) |
| `--cpu-threads` | 4 | PyTorch's CPU threads and the picture resize threads |
| `--quant` | `row` | FP8 scale per `row` or per `tensor`, or `none` for BF16; lowered to what the GPU runs |
| `--no-graphs`, `--no-warm`, `--compile none` | | Turn off CUDA graphs, the startup warm-up, compilation |
| `--fp4 mlp`, `--fp8-attention`, `--vision-fp8` | off | Experiments; see [why they are off](docs/design.md#tested-and-left-off) |

## How it works

In short (details, measurements and sources in [docs/design.md](docs/design.md)):

- FP8 weights and activations with a scale per row, and the linears that read one input fused into one matmul.
- The language model and the vision encoder compiled, and every request shape compiled at startup: short texts
  before the server answers, the rest in the background.
- Settings measured per GPU in [one table](docs/design.md#settings-by-gpu); on the RTX PRO 2000 a long input's MLP
  runs in two halves, where torch's FP8 matmul for it is a third slower.
- One-question texts replay CUDA graphs, and up to four that arrive together are packed back to back into one
  graph, each its own segment.
- The last two layers run only for the last tokens when only the last token's answer is read.
- Only the answer options' logits are computed, not the vocabulary's.
- Pictures go through the vision encoder one at a time, without a CPU–GPU sync mid-forward.
- Fixed on the way: in a batch of different lengths, FP8 turned an all-zero padded row into NaN, which reached the
  real answers.

## Requirements and limits

- An NVIDIA GPU from Ampere on, on Linux (PyTorch's FlashAttention 2). FP8 needs FP8 tensor cores (Ada, Hopper,
  Blackwell); on an older GPU the server falls back to BF16, and to a scale per tensor where torch has no rowwise
  FP8 matmul, and says so at startup. Tested on an H100, an RTX 4090, an A40 and an RTX PRO
  2000 ([Speed](#speed)).
- About 3 GB of GPU memory at rest, plus room for the longest request or batch.
- [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B), d1-2B with audio, runs too (`--checkpoint` pointed at it):
  text and pictures 2.2–3.1× faster than its own engine on the RTX PRO 2000
  ([measured](docs/design.md#d1-omni-2b)). Audio is not taken yet.
- Batches of up to `--max-batch` requests. Graphs serve one-question texts; anything else runs the compiled engine.
- Waiting requests run shortest first, and a request joins a batch only if it is short or at most twice as long as
  the batch's first, so a long document is not padded together with short texts. A batch that cannot be packed into
  a graph (pictures, several questions) runs padded to its longest row.

## License

The code is under the [Apache License 2.0](LICENSE). The d1-2B checkpoint is not part of this repository; Liquid AI
licenses it under the LFM Open License v1.0. See [NOTICE](NOTICE).
