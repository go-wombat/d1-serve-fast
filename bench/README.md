# Bench

Everything the results in [results/](../results) were measured with. Run from the repository root against a
running server.

| Script | |
| --- | --- |
| `typed_decisions.py ENGINE CHECKPOINT OUT.jsonl` | Standard d1 quality and latency benchmark. Run in Docker with DuckDB and the local Rust executable. Downloads the pinned [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) test split, 400 cases and 2,000 decisions. Use `--binary` only for single yes/no experiments and compare with the matching binary baseline. |
| `gen_texts.py OUT.json` | 200 texts with and without personal data, in English, Dutch, French and Danish (`data/texts.json`) |
| `gen_borderline.py OUT.json [count]` | candidates with weak or partial identifiers: a first name, an internal address, an order number |
| `select_borderline.py CANDIDATES SCORED OUT` | keep the candidates a scored run puts between 0.1 and 0.9 (`data/borderline.json`) |
| `gen_long.py data/borderline.json OUT.json` | 120 documents of 600–6,000 tokens around borderline sentences |
| `gen_pictures.py OUT_DIR [FONT_DIR]` | 88 pictures: documents, screens, charts, notes, at 512×384 to 2400×1600 |
| `gen_boxes.py OUT_DIR` | 50 box pictures with the true box: thermal-camera frames (640×512) and coloured shapes (640×480) |
| `compare_boxes.py NAME=RUN...` | box answers against the truth and against the first run |
| `gen_audio.py OUT_DIR` | 62 spoken clips of 3–30 s in six languages and the question spoken, for d1-Omni-2B (macOS's `say`) |
| `score.py --url --texts/--pictures/--audio/--boxes [--spoken WAV] [--concurrency N] --out` | P(yes) per item from a server |
| `compare.py REFERENCE NAME=RUN...` | changes and flips against a reference run; `--speed` for picture and clip times |
| `speed.py --url --out` | server time by text length, and bursts of 2, 4 and 8 requests |
| `stress.py URL ROUNDS PICTURE_DIR` | random mixes of pictures and texts at once; flags slow or failed rounds |
| `profile_requests.py OUT [--pictures DIR] -- server args` | where each kind of request spends its time, in-process |
| `sweep.py --url --out` | server time of lone texts on a dense grid of 367 to 3,789 tokens, to tune the graph flags |
| `kernels.py` | attention backends, FP8 (or BF16) matmuls and the power cap, without the model |
| `run_gpu.sh [PHASE...]` | the protocol below on one GPU, into `results/gpus/<GPU>/` |
| `report.py` | `results/gpus.md` from every GPU's runs |

All data is synthetic; names, numbers and addresses are made up. The generators are seeded, so they write the same
sets again. The pictures also depend on the fonts and Pillow: `run_gpu.sh` records a checksum of the set
(`pictures.sha256`), and decisions on pictures compare across GPUs only when it matches.

## Protocol

Every GPU in [results/gpus.md](../results/gpus.md) ran these steps, in the Dockerfile's packages (`run_gpu.sh setup`
installs them in a venv; the Docker image has them). The Runpod GPUs ran them with the scripts `run_gpu.sh` was made
from:

1. **stock**: the checkpoint's own engine as it ships, through this server's HTTP layer: `--quant none --compile none
   --no-graphs --no-fuse --no-shifted-conv --no-warm` (BF16, eager). It is the speed baseline and the reference for
   the decisions, on the same GPU, so a GPU's numerics never enter a comparison.
2. **release**: this server with its defaults, from an empty compile cache; the time until `/health` answers
   (`ready-s`) and until it says `ok` (`warmup-s`) are a first start's.
3. On every run but stock: `sweep.py`; then on every run `speed.py` (bursts: 10 rounds), `score.py` on the five sets
   (texts, borderline, borderline four at once, long, pictures); then `stress.py` (30 rounds) and the compiles after
   the warm-up in the server's log (`TORCH_LOGS=recompiles`).
4. `kernels.py`.

Other flags run the same steps as another named run: `bash bench/run_gpu.sh -- run NAME FLAGS...`. Then
`python bench/report.py`.

Before this protocol, the development runs on the RTX PRO 2000 (`results/runs/`, `results/benchmark.md`) used
another reference, this server with `--quant none`, and another baseline, the checkpoint's engine with FP8.
