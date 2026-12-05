# Changelog

## Rust + CUDA — 2026-12-05

**Up to 9× faster. Up to 11.5× less VRAM.**

We rewrote the d1-2B and d1-Omni-2B server in Rust and CUDA. No Python. No PyTorch.

- **9× faster on short text** (57 → 6.35 ms) and **3× faster on Full HD images** (334 → 111.9 ms) on the RTX PRO 2000.
- **As little as 246 MiB of VRAM.** The engine can stream weights from RAM automatically. In minimal mode, a 32K-token request takes 2.03 seconds and 742 MiB of VRAM.
- **128K context** with faster long-document attention and prefix reuse across requests.
- **Video input** from MP4 files or frame sequences. Omni also handles soundtracks, spoken questions, MP3, FLAC and Ogg.
- **Automatic GPU tuning** from Jetson Orin Nano to Blackwell, with INT8, FP8 and BF16 kernels and optional NVFP4 on Blackwell.
- **Request arrays** with answers in the original order, adaptive batching and per-request `set_size`.

## 0.1.9 — 2026-12-03

- A box question's answers, all in its prompt's last 9 tokens, get the last two layers' shortcut too (the last 16
  tokens): on the Jetson Orin 230 → 223 ms a 640×512 frame in INT8, the boxes the same bits.
- A picture that needs no resizing goes to the GPU without the processor's call (the processor's own normalize and
  patchify, its markup reused, checked against the processor's pixels once a size), and the prompt's tokens are
  cached: 223 → 212 ms on the Orin.

## 0.1.8 — 2026-12-02

- Jetson Orin (JetPack 6): `docker/Dockerfile.jetson`, and a start that fits an 8 GB Orin Nano: the weights straight to
  the GPU (with accelerate, now in both images), their files out of the page cache, the projections fused without a
  copy, no BF16 picture check before fusing unless the model goes FP8. A thermal 640×512 frame's box: 399 → 295 ms.
- `--quant int8`: W8A8 on INT8 tensor cores for GPUs without FP8 (Ampere); on the Orin 230 ms a frame, half the
  language model's memory, the same boxes within 0.022 of the picture.
- torchao is needed only for FP8 and NVFP4. `--vision-int8` (an experiment, off): the picture tower INT8 too, 4%
  more on the Orin.
- `bench/gen_boxes.py` (box pictures with the truth), `bench/score.py --boxes`, `bench/compare_boxes.py`.

## 0.1.7 — 2026-12-02

- Requests as Liquid's API takes them: pictures and clips also as `{"content_type": ..., "base64": ...}`, the path
  `/decisions/v1/systemone` beside `/v1/systemone`, WAV of 8, 16, 24 or 32-bit PCM or float samples, and its error
  text for audio a model does not take. The same clip in every one of these forms gets the same answer.

## 0.1.6 — 2026-12-02

- d1-Omni-2B takes audio: one clip in `audio` and spoken questions (`instructions` as a clip), 16-bit PCM WAV at any
  rate. On the RTX PRO 2000 a clip runs about 2× faster than with its own engine (5 s: 32 → 16 ms), a text with the
  question spoken 2.2×; no decision moved on 62 spoken clips or on 200 texts with the question spoken. The warm-up
  covers clips and spoken questions.
- Docker picks the checkpoint with `D1_MODEL` (`d1-2B` by default): it is mounted at `/models/checkpoint`.
- `bench/gen_audio.py` (spoken clips, on a Mac), `bench/score.py --audio` and `--spoken`, `bench/compare.py --speed`
  by clip length.
- The README named the option `--fuse-mlp`, which 0.1.4 does not have; it is `--mlp-halves-above`.

## 0.1.5 — 2026-12-02

- d1-Omni-2B (d1-2B with audio) runs with `--checkpoint`: text and pictures, 2.2–3.1× faster than its own engine on
  the RTX PRO 2000. Audio is not taken yet.

## 0.1.4 — 2026-12-02

- On the RTX PRO 2000, an MLP input of more than 8,192 tokens runs in two halves: torch's FP8 matmul for the gate
  and up projections drops from 105 to 63–68 TFLOPS from some 12,000 rows. 12,568 tokens 641 → 565 ms; shorter
  requests as before, decisions as before.
- The warm-up: the server answers once the CUDA graphs for short texts are captured; the other request shapes compile
  in the background, between requests. `/health` says `warming` until they are done, then `ok`.
- The settings by GPU are one table (`GPU_DEFAULTS`) with a row for each GPU measured, matched by its exact name; any
  other GPU takes the defaults (an H100 other than the 80 GB HBM3 no longer takes its graph settings). New flag
  `--mlp-halves-above`; `/health` names the row.
- `bench/run_gpu.sh` records the time until the server answers and until it is warmed up.

## 0.1.3 — 2026-12-01

- Waiting requests run shortest first, and a request joins a batch only if it is short or at most twice as long as
  the batch's first. On the RTX PRO 2000, three short texts that arrived behind a 12,500-token document waited 0.5 to
  1.2 s (their batch with a second long document ran out of memory); now they finish 11 ms after the first document.
- The graph settings are chosen by GPU: on an H100, lone texts up to 4,096 tokens replay graphs (18–30% faster from
  512 tokens on); elsewhere as before. `--graph-max-tokens` and `--graph-buckets` still override them.
- The server: a listen queue of 256 connections, no host-name lookup at bind, no log line per request, and the process
  ends on a broken CUDA context so a supervisor starts it again. JPEGs are turned upright by their EXIF orientation.

## 0.1.2 — 2026-12-01

- The CUDA graphs' forward is compiled once for every length instead of once per bucket: a first start's warm-up
  946 → 401 s on an RTX 4090, 522 → 296 s on an A40, at the same speed.
- On a GPU without FP8, `/health`, the responses and the startup log say BF16 (they said FP8).
- `bench/kernels.py` runs BF16 matmuls on a GPU without FP8 (it failed on Ampere), and FP8 matmuls with fast
  accumulation, as torchao runs them (without it the RTX 4090 showed a third of its rate).
- One test protocol for every GPU (`bench/run_gpu.sh`, `bench/sweep.py`, `bench/report.py`), and its results on an
  RTX 4090, an A40, an H100 and the RTX PRO 2000 in `results/gpus.md`.

## 0.1.1 — 2026-12-01

- `--quant` lowered to what the GPU runs: BF16 below compute capability 8.9, a scale per tensor where torch has no
  rowwise FP8 matmul; clear errors for `--fp4` without Blackwell and the FP8 experiments without Ada.
- `--max-batch`, `--graph-buckets` and `--cpu-threads` instead of constants tuned on one card.
- The README's speed chart (`docs/make_chart.py`, from `results/runs`).

## 0.1.0 — 2026-12-01

First release, as run on an RTX PRO 2000 Blackwell.

- FP8 W8A8 with a scale per row; fused q/k/v/gate and w1/w3 projections.
- The language model and the vision encoder compiled; every request shape compiled at startup.
- CUDA graphs for one-question texts up to 511 tokens, and up to four of them packed into one graph.
- The last two layers for the last 8 tokens when the answer is the last token.
- Only the answer options' logits.
- Pictures: one at a time through the vision encoder, no mid-forward sync, `--fast-pictures`.
- Fix: NaN answers in batches of different lengths (FP8 activation scale lower bound).
- Experimental, off: NVFP4 MLP (`--fp4`), FP8 attention (`--fp8-attention`), FP8 vision encoder (`--vision-fp8`).
