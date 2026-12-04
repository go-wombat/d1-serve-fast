# d1 desktop Rust experiment

This branch moves two parts of short text inference to Rust. It gathers BF16 input and answer rows from the shared vocabulary in an immutable SafeTensors file. It also selects the best spelling of each answer and computes temperature-scaled probabilities in FP64. Python still supplies the tokenizer, question format and temperature. PyTorch and CUDA still run the model and the final linear projection.

The experimental text command accepts one JSON object per input line. It supports the compact CUDA graph path only. Long inputs, media and questions requiring the general readout remain outside this experiment. The regular server keeps its existing GPU table.

## Run

From the repository root in the d1 Linux environment, with Rust installed and the checkpoint mounted read-only:

```sh
cargo build --release --locked --manifest-path rust/Cargo.toml
printf '%s\n' '{"state":"Please send the invoice tomorrow.","questions":{"q":{"type":"noul","instructions":"Does this text contain personally identifiable information?"}}}' |
  python -m rust.text --checkpoint /models/checkpoint
```

Keep the checkpoint unchanged for the lifetime of the mapping. The loader initially loads the full model. The text command releases both references to the tied table before graph capture. It still has the original startup memory requirement.

For a paired comparison, use `python -m rust.compare --checkpoint /models/checkpoint` instead. This keeps the original weights available for comparison. Run from the checkout so Python can find the experimental modules and the benchmark can read `data/texts.json`.

## Memory on RTX PRO 2000 Blackwell

* The vocabulary is 128,000 × 2,048 BF16 values, exactly 500 MiB. The reusable GPU buffer for 1,024 tokens costs 4 MiB. PyTorch reported **496 MiB fewer live CUDA tensor allocations** immediately after the replacement, before graph capture. This excludes host pages, allocator reserves and graph workspaces.
* A separate process ran `python -S rust/cuda_memory.py` with CUDA 13 libraries on the loader path. GPU usage rose 127 MiB after CUDA initialization and 139 MiB in total after cuBLAS initialization and a small SGEMM. Final process RSS was 415 MiB including mapped libraries. This probe uses no PyTorch, model or TensorRT. It measures the change in device-wide usage while other processes are idle.

## Single-request measurements

The paired run uses 116 synthetic texts up to 400 characters and one PII question. It alternates the order of the two paths. Timing includes tokenization and excludes HTTP. The first request in each graph size is excluded from latency and included in score comparisons.

| Path | Median over 108 warm requests | Different probabilities out of 116 | Largest absolute difference | Decisions changed at 0.5 |
|---|---:|---:|---:|---:|
| Original GPU vocabulary | 6.77 ms | Reference | — | — |
| Mapped rows and Rust probabilities | 7.72 ms | 105 | 0.00949 | 0 |

The desktop experiment trades about 14% more latency for lower GPU allocation. Six sampled vocabulary rows matched both GPU uses bit for bit. The source of the probability drift has not been isolated. The table measures agreement on these texts only. The ordinary HTTP worker remains the faster default.

An earlier version passed gathered embeddings directly into the graph and retained Python scoring. Its median was 7.71 ms versus 6.76 ms, with a maximum probability difference of 0.00984. The current version keeps an embedding lookup in the graph over a small reusable table.

The measurements used the existing d1 container, Rust 1.88, CUDA 13 and the RTX PRO 2000. The memory check ran a short request with the full GPU table released. The paired latency run kept the reference table alive so both paths could share the same model.
