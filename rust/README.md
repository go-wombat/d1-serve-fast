# d1 desktop Rust experiment

## GPU-resident text weights

For desktop CUDA 13, build with the CUDA feature and use the GPU text command. Set `CUDA_LIB` to the directory containing `libcudart.so.13`. The commands below use the path from the test container.

```sh
export CUDA_HOME=/opt/runtime/nvidia/cu13
export CUDA_LIB="$CUDA_HOME/lib"
export LD_LIBRARY_PATH="$CUDA_LIB:${LD_LIBRARY_PATH:-}"
RUSTFLAGS="-L native=$CUDA_LIB" cargo build --release --locked --manifest-path rust/Cargo.toml --features cuda
printf '%s\n' '{"state":"Please send the invoice tomorrow.","questions":{"q":{"type":"noul","instructions":"Does this text contain personally identifiable information?"}}}' |
  python -m rust.gpu --checkpoint /models/checkpoint
```

Rust maps the checkpoint and converts linear weights on the CPU to rowwise E4M3FN. It uploads fused projections with their FP32 scales in shared CUDA allocations. The tied 500 MiB BF16 vocabulary stays on the GPU. The loader skips vision. The upload is **1,901.3 MiB** for 229 text parameters including scales, down from **3,297.4 MiB** for 286 BF16 parameters before fusion. These figures measure weight transfers only. Both paths ultimately use FP8 projections.

Python tokenizes and identifies answer slots. Rust allocates a pinned host buffer and a GPU input buffer for each graph size. It packs token IDs, positions, answer offsets and segment boundaries, then copies them on the current CUDA stream. The copy finishes before the worker can reuse the host buffer. PyTorch views retain the GPU allocation at the same address across replays. PyTorch still captures and runs the forward pass with TorchAO activation quantization except at the MLP down projection, where the CUDA kernel below supplies FP8 inputs. Rust scores compact answers. The regular HTTP worker is unchanged.

See [CUDA memory management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html) for pinned transfers and [FlashInfer](https://arxiv.org/html/2501.01005v1) for the fixed-address constraint during graph replay.

### Desktop results

RTX PRO 2000, CUDA 13, Rust 1.88. Each run used the same 116 short synthetic texts in the existing container. Medians exclude startup, HTTP and the first request per graph size, leaving 108 timings.

| Path | Median |
|---|---:|
| Original loader | 6.865 ms |
| Earlier Rust BF16 upload with TorchAO conversion | 6.854 ms |
| Rust FP8 upload and input packing | 6.858 ms |
| Rust also allocates and copies graph inputs | 6.895 ms |
| Single-pass CUDA SwiGLU and FP8 conversion | 6.853 ms |

The last change reduced the measured median by 0.042 ms (0.6%). This small difference is from separate runs. In the earlier loader check, all 333 tensor fingerprints matched the original, including scales and rotary buffers. On a separate CUDA stream, all four input views matched the Python reference for two packed rows with reordered slots and again after reusing the buffers for one shorter row. At a threshold of 0.5 all 116 decisions matched the reference. Probabilities differed on 107 texts by up to 0.02146. Earlier runs also showed variation before scoring. Its cause remains unresolved.

### Single-pass SwiGLU

The desktop text command uses [swiglu.cu](swiglu.cu) in all 24 MLPs. The generated Triton kernel already fused SwiGLU and quantization but evaluated SwiGLU twice. The CUDA kernel keeps 30 products per thread across the row maximum. It writes E4M3 values and one FP32 scale per row. The down projection still uses the same scaled matrix multiplication.

The Python wrapper uses PyTorch 2.14's private `torch.cuda._compile_kernel` with NVRTC before graph capture. The kernel assumes d1's 7,680-wide MLP and was tested on SM 120. It is separate from the HTTP worker and the Orin implementation.

Isolated GPU time per call in microseconds, using CUDA events around graph replays of the compiled reference expression and the new kernel.

| Rows | Compiled reference | CUDA |
|---:|---:|---:|
| 64 | 4.09 | 2.65 |
| 128 | 7.48 | 4.28 |
| 256 | 14.22 | 7.73 |

On 64 synthetic BF16 rows including a zero row, all 491,520 FP8 bytes and 64 scales matched the compiled FP32 expression. The full model retained all 116 reference decisions at 0.5, with the same maximum probability difference of 0.02146.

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
