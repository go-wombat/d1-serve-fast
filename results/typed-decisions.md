# d1-2B on Typed Decisions

[Dataset and leaderboard](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/blob/6e446bafd4e8031e7f60021dd79e49ab5cbb8fde/README.md) · [Scorer](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/blob/6e446bafd4e8031e7f60021dd79e49ab5cbb8fde/bench/score_with_jobs.py)

RTX PRO 2000, Rust engine, one request at a time over local JSON lines. Eight warmup requests precede each run. Timings include tokenization and inference. Model loading and HTTP are excluded. Each track uses a fixed shuffled order and the original criteria. The stock modes used the deployed binary. Experimental builds compiled on the CPU during part of the stock runs. No fitting on this dataset.

## Full test split

400 requests with five questions each. FP8 input lengths range from 444 to 946 tokens with a median of 604. Agreement measures top-label matches against the average distribution of three teacher samples. KL and Brier measure distance from that distribution. ECE uses ten confidence bins. The last two columns compare each run with FP8. Per-decision scores were cross-checked against the dataset scorer.

| Engine | Matches | Agreement | KL ↓ | Brier ↓ | ECE ↓ | Median ms | Mean ms | Changed labels | Changed distributions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP8 | 1250 | 62.50% | 0.2833 | 0.1370 | 0.0453 | 22.94 | 23.21 | 0 | 0 |
| BF16 | 1258 | 62.90% | 0.2817 | 0.1371 | 0.0452 | 51.28 | 52.15 | 94 | 1966 |
| INT8 | 1259 | 62.95% | 0.2839 | 0.1378 | 0.0534 | 25.53 | 24.29 | 123 | 1974 |
| FP8 + NVFP4 MLP | 1243 | 62.15% | 0.3068 | 0.1458 | 0.0486 | 16.44 | 17.14 | 266 | 1975 |
| CUTLASS + SwiGLU | 1250 | 62.50% | 0.2833 | 0.1370 | 0.0453 | 25.81 | 26.00 | 0 | 0 |
| Custom MMA 64×128 | 1250 | 62.50% | 0.2833 | 0.1370 | 0.0453 | 45.59 | 46.47 | 0 | 0 |
| Custom MMA 64×64 | 1250 | 62.50% | 0.2833 | 0.1370 | 0.0453 | 46.24 | 47.11 | 0 | 0 |
| Custom MMA + row quantization | 1250 | 62.50% | 0.2833 | 0.1370 | 0.0453 | 52.60 | 53.38 | 0 | 0 |

## FP8 by task

| Group | Decisions | Agreement |
|---|---:|---:|
| agent_trace_observability | 500 | 55.60% |
| customer_service | 500 | 63.40% |
| invoice_processing | 500 | 70.60% |
| security_incidents | 500 | 60.40% |
| choice | 600 | 61.67% |
| noul | 600 | 76.50% |
| score | 800 | 52.62% |

## Binary subset

600 separate requests, each with one original yes/no question. Compare only within this table. The learned exits use the earlier frozen weights and thresholds. The strict variant requires an absolute margin above 2. The full model handles uncertain cases.

| Engine | Matches | Agreement | KL ↓ | Brier ↓ | ECE ↓ | Median ms | Mean ms | Changed labels | Changed distributions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP8 | 440 | 73.33% | 0.2476 | 0.1608 | 0.0499 | 14.19 | 14.26 | 0 | 0 |
| Exit 12 | 430 | 71.67% | 0.3012 | 0.1979 | 0.0983 | 8.89 | 9.96 | 46 | 377 |
| Exit 14 | 421 | 70.17% | 0.2552 | 0.1957 | 0.1092 | 8.89 | 9.46 | 35 | 508 |
| Exit 19 | 408 | 68.00% | 0.2922 | 0.2139 | 0.1029 | 11.86 | 11.97 | 40 | 560 |
| Strict exit 19 | 440 | 73.33% | 0.2384 | 0.1619 | 0.0465 | 14.20 | 13.74 | 0 | 149 |

## Run

Inside the CUDA container with DuckDB installed, run the following from the repository root.

```sh
python bench/typed_decisions.py /usr/local/bin/d1-text /models/checkpoint fp8.jsonl
```

Set `D1_PRECISION=bf16`, `D1_PRECISION=int8` or `D1_NVFP4_MLP=1` for the other stock modes. Add `--binary` for a separate single-question baseline. The fusion and early-exit variants use experimental builds.
