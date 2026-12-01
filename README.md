# d1-serve-fast

A fast HTTP server for [LiquidAI d1-2B](https://huggingface.co/LiquidAI/d1-2B) on one NVIDIA GPU. It loads the
checkpoint's own `trust_remote_code` model and engine, so prompts, picture processing, the API and the answers stay
the checkpoint's. It replaces what the profile showed was slow.

d1 answers typed questions about a text or a picture in one forward pass (`noul`, `choice`, `score`, span reads),
with nothing decoded. This server answers them 1.5–7× sooner than the checkpoint's own engine on the same GPU (a short
text 2.4–7×, 12,568 tokens 1.6–2.6×), measured on four GPUs from a 70 W RTX PRO 2000 to an H100. Its FP8 moves
decisions only where the model itself is close to 0.5.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark.svg">
  <img src="docs/speed-light.svg" width="820" alt="How many times sooner the answer arrives than with the checkpoint's engine with FP8: short text 14.5 times (107 to 7.4 ms), 829 tokens 3.9 times, 3,187 tokens 3.9 times, 12,568 tokens 3.1 times, 4 texts at once 2.1 times, a 1920 by 1080 picture 2.5 times.">
</picture>

The chart is the RTX PRO 2000 against the engine it replaced there: the checkpoint's engine with FP8, behind a server
that collected batches for 8 ms ([results/benchmark.md](results/benchmark.md)). The tables below compare every GPU
with the checkpoint's own engine as it ships.

## Speed

The checkpoint's own engine (BF16, not compiled) → this server, on the same GPU, server ms; four at once: until the
client has all four answers. Medians, every GPU through the same scripts ([protocol](bench/README.md#protocol)).

| Request | RTX PRO 2000 (70 W) | RTX 4090 | A40 (BF16) | H100 |
| --- | ---: | ---: | ---: | ---: |
| Short text, 54 tokens | 17 → **7** | 14 → **3** | 35 → **9** | 22 → **3** |
| Text, 829 tokens | 82 → **32** | 27 → **13** | 53 → **32** | 23 → **8** |
| Text, 3,187 tokens | 355 → **116** | 92 → **45** | 177 → **108** | 44 → **20** |
| Text, 12,568 tokens | 1,646 → **642** | 470 → **210** | 722 → **450** | 178 → **80** |
| 4 short texts at once | 55 → **23** | 32 → **12** | 69 → **28** | 52 → **10** |
| Picture, 1920×1080 | 339 → **156** | 134 → **62** | 236 → **152** | 106 → **44** |

The A40 has no FP8 tensor cores, so the server runs BF16 there. Short requests read every weight once, or wait on
the CPU that launches the kernels; long ones are compute-bound, on the RTX PRO 2000 at its 70 W power cap. All
tables, other flags and the hosts: [results/gpus.md](results/gpus.md); the runs while the server was built:
[results/benchmark.md](results/benchmark.md).

## Decisions

Four synthetic sets in English, Dutch, French and Danish, scored for "does this contain personal or sensitive
data?", against the checkpoint's own engine (BF16) on the same GPU. A flip is a decision on the other side of 0.5.

| Set | RTX PRO 2000 | RTX 4090 | A40 (BF16) | H100 |
| --- | ---: | ---: | ---: | ---: |
| 200 texts with and without personal data | 0 | 0 | 0 | 0 |
| 1,050 borderline texts (a first name, an internal address, an order number, a condition without a name) | 28 | 27 | 5 | 29 |
| the same, four at once | 27 | 37 | 3 | 29 |
| 120 long documents, 600–6,000 tokens, around borderline sentences | 5 | 3 | 1 | 4 |
| 88 pictures: ID cards, emails, invoices, medical notes, a configuration with secrets, charts, screens | 0 | 2 | 0 | 1 |

Every flip lies where the checkpoint's engine gives 0.44–0.57, except one picture on the H100 (0.40, a configuration
with secrets). For scale: the checkpoint's engine on two GPUs differs by 3–4 borderline decisions. The sets, their
generators and the scored runs are in [data/](data), [bench/](bench) and [results/gpus/](results/gpus).

## Quick start

```sh
hf download LiquidAI/d1-2B --local-dir models/d1-2B
docker compose -f docker/compose.yaml up -d --build
```

The first start compiles every request shape the server takes, mostly on one CPU thread: 5–11 minutes on the RTX PRO
2000, RTX 4090 and A40 hosts. With the compile cache in the `d1-cache` volume a restart takes a few minutes. Until then `/health` does not
answer.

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
| `--graph-max-tokens` | 512 | Longest lone text that replays a CUDA graph; on an H100, 4097 with buckets up to 4096 is 18–30% faster from 512 tokens on |
| `--batch-wait-ms` | 0 | Time to collect a batch when a request arrives alone |
| `--max-batch` | 4 | Requests answered in one pass, and packed into one CUDA graph; 8 is a little faster for bursts on an RTX 4090 or H100 |
| `--graph-buckets` | `64,128,…,1024` | Token lengths of the CUDA graphs; tune them on another GPU |
| `--cpu-threads` | 4 | PyTorch's CPU threads and the picture resize threads |
| `--quant` | `row` | FP8 scale per `row` or per `tensor`, or `none` for BF16; lowered to what the GPU runs |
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

- An NVIDIA GPU from Ampere on, on Linux (PyTorch's FlashAttention 2). FP8 needs FP8 tensor cores (Ada, Hopper,
  Blackwell); on an older GPU the server falls back to BF16, and to a scale per tensor where torch has no rowwise
  FP8 matmul, and says so at startup. Measured on an RTX PRO 2000 Blackwell (sm_120), an RTX 4090 (sm_89), an A40
  (sm_86, BF16) and an H100 (sm_90); the defaults suit the first three, an H100 gains from longer graphs (above).
- About 3 GB of GPU memory at rest, plus room for the longest request or batch.
- Batches of up to `--max-batch` requests. Graphs serve one-question texts; anything else runs the compiled engine.
- A batch that cannot be packed into a graph (pictures, several questions, texts over 1,024 tokens together) runs
  padded to its longest row. Texts of very different lengths then take longer together than one by one: four texts
  of 65 to 1,218 tokens took 182 ms as one batch against 88 ms one after another (`tests/check_batches.py`).

## License

The code is under the [Apache License 2.0](LICENSE). The d1-2B checkpoint is not part of this repository; Liquid AI
licenses it under the LFM Open License v1.0. See [NOTICE](NOTICE).
