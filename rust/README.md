# d1 desktop Rust experiment

## GPU-resident text weights

For desktop CUDA 13, build with the CUDA feature and use the GPU text command. Set `CUDA_LIB` to the directory containing `libcudart.so.13`. The commands below use the path from the test container.

```sh
export CUDA_LIB=/opt/runtime/nvidia/cu13/lib
export LD_LIBRARY_PATH="$CUDA_LIB:${LD_LIBRARY_PATH:-}"
RUSTFLAGS="-L native=$CUDA_LIB" cargo build --release --locked --manifest-path rust/Cargo.toml --features cuda
printf '%s\n' '{"state":"Please send the invoice tomorrow.","questions":{"q":{"type":"noul","instructions":"Does this text contain personally identifiable information?"}}}' |
  python -m rust.gpu --checkpoint /models/checkpoint
```

Rust maps the checkpoint once and uploads all 286 language tensors (3,297.4 MiB in BF16) to CUDA. Each PyTorch view shares its allocation. Input embeddings and the answer projection share one GPU table. The loader skips the 138 vision and projector tensors. Python still builds the model structure and tokenizes requests. Projection fusion and TorchAO FP8 conversion replace some original BF16 allocations. PyTorch still owns those replacements, graph buffers and inference. This is an experimental text command. The normal HTTP worker is unchanged.

On RTX PRO 2000, the original loader took **6.86 ms** and the Rust GPU path took **6.85 ms** per short request. Both used the same 116 texts in separate runs in the same container. The medians exclude the first request for each graph size, leaving 108 timings per run. No decision changed at 0.5. Probabilities differed on 86 texts, by at most 0.01240.

A diagnostic compared 333 tensor fingerprints after fusion and quantization, including weights, scales and rotary buffers. All matched. On identical logits, Rust and Python returned identical compact probabilities for all 116 inputs. In that separate launch, 57 probabilities differed from the saved reference by up to 0.02147, again with zero threshold flips. The source of the run-to-run variation before scoring remains unresolved.

During graph preparation, process samples showed about 6,310 MiB GPU usage for the regular model and 3,096 MiB for the text loader. These snapshots include allocator reserves and different initialization work. They are neither peak measurements nor a steady-state saving attributable to Rust. In particular, the regular loader also initializes vision. Use device-level accounting since PyTorch's allocator counters omit the Rust CUDA allocations.

## File-backed vocabulary experiment

This branch moves two parts of short text inference to Rust. It gathers BF16 input and answer rows from the shared vocabulary in an immutable SafeTensors file. It also selects the best spelling of each answer and computes temperature-scaled probabilities in FP64. Python still supplies the tokenizer, question format and temperature. PyTorch and CUDA still run the model and the final linear projection.

The experimental text command accepts one JSON object per input line. It supports the compact CUDA graph path only. Long inputs, media and questions requiring the general readout remain outside this experiment. The regular server keeps its existing GPU table.

### Run

From the repository root in the d1 Linux environment, with Rust installed and the checkpoint mounted read-only:

```sh
cargo build --release --locked --manifest-path rust/Cargo.toml
printf '%s\n' '{"state":"Please send the invoice tomorrow.","questions":{"q":{"type":"noul","instructions":"Does this text contain personally identifiable information?"}}}' |
  python -m rust.text --checkpoint /models/checkpoint
```

Keep the checkpoint unchanged for the lifetime of the mapping. The loader initially loads the full model. The text command releases both references to the tied table before graph capture. It still has the original startup memory requirement.

For a paired comparison, use `python -m rust.compare --checkpoint /models/checkpoint` instead. This keeps the original weights available for comparison. Run from the checkout so Python can find the experimental modules and the benchmark can read `data/texts.json`.

### Memory on RTX PRO 2000 Blackwell

* The vocabulary is 128,000 × 2,048 BF16 values, exactly 500 MiB. The reusable GPU buffer for 1,024 tokens costs 4 MiB. PyTorch reported **496 MiB fewer live CUDA tensor allocations** immediately after the replacement, before graph capture. This excludes host pages, allocator reserves and graph workspaces.
* A separate process ran `python -S rust/cuda_memory.py` with CUDA 13 libraries on the loader path. GPU usage rose 127 MiB after CUDA initialization and 139 MiB in total after cuBLAS initialization and a small SGEMM. Final process RSS was 415 MiB including mapped libraries. This probe uses no PyTorch, model or TensorRT. It measures the change in device-wide usage while other processes are idle.

### Single-request measurements

The paired run uses 116 synthetic texts up to 400 characters and one PII question. It alternates the order of the two paths. Timing includes tokenization and excludes HTTP. The first request in each graph size is excluded from latency and included in score comparisons.

| Path | Median over 108 warm requests | Different probabilities out of 116 | Largest absolute difference | Decisions changed at 0.5 |
|---|---:|---:|---:|---:|
| Original GPU vocabulary | 6.77 ms | Reference | — | — |
| Mapped rows and Rust probabilities | 7.72 ms | 105 | 0.00949 | 0 |

The desktop experiment trades about 14% more latency for lower GPU allocation. Six sampled vocabulary rows matched both GPU uses bit for bit. The source of the probability drift has not been isolated. The table measures agreement on these texts only. The ordinary HTTP worker remains the faster default.

An earlier version passed gathered embeddings directly into the graph and retained Python scoring. Its median was 7.71 ms versus 6.76 ms, with a maximum probability difference of 0.00984. The current version keeps an embedding lookup in the graph over a small reusable table.

The measurements used the existing d1 container, Rust 1.88, CUDA 13 and the RTX PRO 2000. The memory check ran a short request with the full GPU table released. The paired latency run kept the reference table alive so both paths could share the same model.
