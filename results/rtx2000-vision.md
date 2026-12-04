# d1-Omni-2B image latency on RTX PRO 2000 Blackwell

The desktop worker uses INT8 for vision projections on SM120 and keeps text in FP8 by default. Patch embedding, attention and the final image projector stay in BF16. Other GPUs and explicit BF16 runs keep BF16 vision projections.

## Single-image requests

Median local HTTP latency in milliseconds. One client, keep-alive, one request at a time. Each run used the same 88 synthetic PNGs and the PII question in [score.py](../bench/score.py). The first two columns of timings come from earlier runs on this GPU. The deployed build was warmed at each resolution.

| Input | Images | [LiquidAI BF16](d1-omni-2b/stock.pictures.json) | [Previous native](https://github.com/go-wombat/d1-serve-fast/tree/d80394e) | Deployed | Speedup vs previous |
|---|---:|---:|---:|---:|---:|
| 512×384 | 12 | 47 | 21 | **15.6** | 1.35× |
| 1024×768 | 13 | 142 | 94 | **55.0** | 1.71× |
| 1280×720 | 15 | 167 | 139 | **64.1** | 2.17× |
| 1920×1080 | 10 | 349 | 359.5 | **126.8** | 2.83× |
| 1080×1920 | 18 | 349 | 366.5 | **125.9** | 2.91× |
| 2400×1600 | 20 | 371 | 377 | **129.8** | 2.90× |

## What changed

Each row below is a separate experimental configuration. The first five rows build up the BF16 vision path. The last four branch from the packed gate/up row. Small differences include clock and timing variation.

| Configuration | 720p ms | 1080p ms | Decision |
|---|---:|---:|---|
| SIMD bicubic resize | 113.4 | 263.6 | Keep both resize steps used by LiquidAI. Full HD time outside inference fell from 110 to 9 ms. |
| Add vision FlashAttention-2 | 80.4 | 156.9 | Keep. Largest GPU gain. |
| Vectorize normalization, convolution and gating | 79.2 | 155.4 | Keep. Small gain. |
| Pack QKV | 79.4 | 155.6 | Keep for INT8. One input quantization feeds all three projections. |
| Pack gate and up | 79.6 | 156.7 | Keep for the same reason. Packing alone gave no BF16 speedup. |
| Capture vision CUDA graphs | 80.2 | 157.4 | Skip. No gain on replay. Text graphs stay enabled. |
| BF16 CUTLASS | 74.0 | 144.6 | Skip. Smaller tiles ran on RTX after the Orin settings failed. |
| FP8 CUTLASS | 67.7 | 134.1 | Skip. Slower than INT8 on all six sizes. |
| INT8 CUTLASS | 65.5 | 129.4 | Ship. Apply scales and residuals in the projection epilogue. |

A single resize saved about 2 ms of Full HD preparation. End-to-end medians were 114.5/265.1 ms at 720p/1080p with the original BF16 kernels and 68.1/133.8 ms with FP8. With FP8, switching to one resize changed agreement with LiquidAI from 87/88 to 86/88. We kept the two-step resize.

The deployed build removes the experimental paths and uses a warp reduction for the INT8 scale. Its 88 probabilities matched the INT8 trial exactly. The MP4 smoke test also distinguished reversed color sequences and answered separate audio and visual questions on a clip with speech.

The vision kernels build on the [Orin work](https://github.com/go-wombat/d1-serve-fast/tree/73e622f/rust) and [FlashAttention-2](https://arxiv.org/abs/2307.08691). The Rust image path uses [fast_image_resize](https://docs.rs/fast_image_resize/5.3.0/fast_image_resize/).

## Decisions at 0.5

All 88 decisions matched the previous native worker. All 40 positive and 32 negative images were classified correctly. Of the 16 borderline images, three whiteboard examples differed from LiquidAI BF16, the same three as before. Token counts matched on every image.

Mean absolute probability difference from LiquidAI rose from 0.0086 to 0.0137. The largest difference was 0.0735. This set measures image PII classification only.
