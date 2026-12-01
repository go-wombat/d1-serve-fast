# Changelog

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
