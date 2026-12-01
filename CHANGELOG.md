# Changelog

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
