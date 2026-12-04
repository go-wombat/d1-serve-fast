# d1 desktop Rust experiment

## Standalone NVIDIA text and image inference

`d1-text` serves text and images over HTTP or JSON lines. The process uses Rust and CUDA throughout, including the health check. It requires neither Python nor PyTorch. It reads LiquidAI/d1-2B weights, tokenizer, configuration and calibration from the checkpoint directory. Keep that directory immutable while loading. The binary needs the NVIDIA driver, CUDA 13 runtime, cuBLAS 13 (including cuBLASLt) and system libraries.

### GPU selection

One Linux x86-64 image selects its language kernels from the visible GPU at startup. `GET /health` reports `sm` (for example, 86 means compute capability 8.6) and `precision`. The vision encoder stays BF16. Choose a mode with `D1_PRECISION` in the worker environment or the supplied Compose file.

| Setting | Execution |
|---|---|
| `auto` (default) | FP8 on SM120, rowwise INT8 elsewhere from SM80 onward |
| `int8` | CUTLASS W8A8 with INT32 accumulation and per-row scales applied in the epilogue |
| `bf16` | Unquantized checkpoint matrices with cuBLAS and FP32 accumulation |
| `fp8` | SM120 only, with optional `D1_NVFP4_MLP=1` |

The shared kernels include native code for SM80, SM89, SM90, SM100 and SM120 plus compute_80 PTX. Under [NVIDIA's binary compatibility rules](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html), SM86 can use SM80 code. The specialized CUTLASS and NVFP4 objects remain SM120a-only. Explicitly incompatible precision settings fail before weight loading. A CUDA 13 compatible driver and enough GPU memory are required. This image does not cover pre-Ampere GPUs, AMD, Apple Silicon or ARM hosts.

**Hardware verification:** RTX PRO 2000 Blackwell only for this native build. The binary targets above were inspected with CUDA 13 cuobjdump. A forced PTX JIT INT8 request also succeeded on the RTX. Cross-generation timings in the older Python benchmarks do not verify the Rust worker.

### Build

Build with Rust 1.88, CUDA 13 nvcc on PATH, matching cuBLAS headers and [CUTLASS 4.3.3](https://github.com/NVIDIA/cutlass/tree/v4.3.3). Run from the repository root.

```sh
export CUTLASS=/path/to/cutlass-4.3.3
export CUDA_LIB=/opt/runtime/nvidia/cu13/lib
export LD_LIBRARY_PATH="$CUDA_LIB:${LD_LIBRARY_PATH:-}"
RUSTFLAGS="-L native=$CUDA_LIB" cargo build --release --locked --manifest-path rust/Cargo.toml --features native --bin d1-text
printf '%s\n' '{"state":"Please send the invoice tomorrow.","questions":{"q":{"type":"noul","instructions":"Is this a payment request?"}}}' |
  rust/target/release/d1-text /models/checkpoint
```

Keep stdin open for repeated JSON lines, or start the HTTP server.

```sh
rust/target/release/d1-text /models/checkpoint --listen 127.0.0.1:18080
```

POST the same JSON to `/v1/systemone` or `/decisions/v1/systemone`. GET `/health` reports engine limits. HTTP supports keep-alive. The server packs up to four sequences, isolates attention and convolution across requests, and waits up to 1 ms after recent batches. The response header `X-D1-Batch-Size` reports the largest number of clients sharing a pass for this request.

| Question | Native support |
|---|---|
| `noul` | Yes/no probability with optional criteria |
| `choice` | Named options, including multiple selections |
| `score` | Two to ten ordered levels |
| `text` | One source substring, Unicode character offsets and presence probability, or null |
| `date` | Source text and normalized ISO date or timestamp |
| `number` | Written value and unit, or a range estimate with an interval |
| `box` | One normalized rectangle or null, presence and confidence |
| `boxes` | Ordered rectangles, count, presence by rank and a truncation flag |

Mix questions in one request with a string or JSON state. A span inside one JSON string includes its [JSON Pointer](https://www.rfc-editor.org/rfc/rfc6901). Character offsets refer to the formatted state, including escapes. The returned text is unescaped. The span limit is 512 tokens for text and 32 for dates and numbers.

For example, POST this body to extract an amount and a date.

```json
{
  "state": {"invoice": "Balance EUR 725.40 due 17 December 2026"},
  "questions": {
    "balance": {"type": "number", "instructions": "Extract the outstanding balance.", "unit": "EUR"},
    "due": {"type": "date", "instructions": "Extract the payment deadline."}
  }
}
```

Extraction keeps the source text when normalization returns null. Units are labels. No conversion is performed. Locale heuristics can differ from the checkpoint parser. Whole numbers must fit a signed or unsigned 64-bit integer. Fractional values use double precision.

For an estimate, add `"range": [0, 40], "step": 1` to a number question. The worker scores up to 128 evenly spaced values and returns the median and calibrated 10th and 90th percentiles. Omitting the step uses 128 values.

Each question set shares the state prefix. The checkpoint sets the number of questions per set. Each set must fit 8,192 tokens including prompt formatting and 262,144 output logits. Tiled attention streams keys. The GPU workspace grows on demand and stays allocated for reuse.

### Jetson Orin Nano

The same worker runs on a Jetson Orin Nano 8 GB (SM87, JetPack 6, L4T R36.4, CUDA 12.6) with INT8 language projections and the BF16 vision encoder. Build on the device with Rust 1.88 and CUTLASS 4.3.3. `D1_ARCH=sm87` compiles for SM87 alone, links the CUDA 12 libraries, multiplies the vision tower in CUTLASS instead of cuBLAS and replaces the SM120a FP8 and NVFP4 units with stubs that fail if called.

```sh
export CUTLASS=/path/to/cutlass-4.3.3 D1_ARCH=sm87 PATH="/usr/local/cuda/bin:$PATH"
RUSTFLAGS="-L native=/usr/local/cuda/lib64" cargo build --release --locked --manifest-path rust/Cargo.toml --features native --bin d1-text
LD_LIBRARY_PATH=/usr/local/cuda/lib64 rust/target/release/d1-text /models/checkpoint --listen 127.0.0.1:18080
```

Measured on 2026-12-04 against the Python server on the same device: stock is the checkpoint's own engine, the recipe is d1-serve-fast 0.1.9 INT8 with the Orin changes of branch `orin-recipe` (inductor's autotuned INT8 kernels, the vision tower in TensorRT FP16). Box questions over loopback HTTP, one at a time, inference time as the server reports it.

| Box question | Stock | Recipe | Rust |
|---|---:|---:|---:|
| 60 thermal frames, 640×512 (413 tokens), median | 399 ms | 191 ms | **132 ms** |
| 3 frames, 960×576 (633 tokens), median | 610 ms | 398 ms | **216 ms** |
| 20 frames, 1280×720 (973 tokens), median | 888 ms | 489 ms | **358 ms** |
| 52 synthetic crops, 384×384 (237 tokens), median | 233 ms | 117 ms | **70 ms** |
| Memory used by d1 | | 5.6 GB | **2.7 GB** |

Rust's memory is the process's resident size: 2.68 GB after a 640×512 frame and a crop, 2.75 GB after 1280×720 frames, unchanged over 1,152 further requests. The weights alone take 2.26 GiB. The recipe's figure is the drop in MemAvailable while serving; measured that way the Rust worker showed 1.9 to 2.4 GB, less than its weights, because on the Jetson part of the GPU memory comes from nvmap's page pool, which MemAvailable does not count. On 2026-12-04 the recipe no longer loaded on the same device: nvmap refused an allocation while fusing its BF16 weights.

| 52 synthetic crops with true boxes | Stock | Recipe | Rust |
|---|---:|---:|---:|
| IoU with the true box | 0.557 | 0.560 | 0.542 |
| Presence answers differing from stock | | 0 | 1 |
| Mean change of the presence probability from stock | | 0.011 | 0.014 |
| IoU with stock where both found the object (lowest) | | 0.969 (0.880) | 0.970 (0.874) |

The crop that differs sits on the threshold, 0.508 with stock and 0.496 with Rust; its missing box is the drop in IoU with the true box. On the 90 frames no presence answer differed from stock (the recipe's differed on one of the 83 it was run on), the probability changed by 0.011 on average and IoU against stock was 0.978 where both found the object.

Changes made for the Orin. They apply to every build; the RTX PRO 2000 has not been measured again since:

- INT8 projections in CUTLASS with both scales applied in the epilogue ([int8.cu](int8.cu)), in place of cuBLAS INT32 output and a rescaling pass. The values are the same: INT32 sums are exact at these sizes. On the Orin, d1's shapes for a frame ran at about 20 TOPS, against 15.4 for PyTorch's cuBLAS INT8 at 8192³. Tiles are the fastest of six for each shape on the Orin.
- INT8 activations are rounded to BF16 where the model rounds, after RMSNorm and after SwiGLU. With FP32 there, one crop's presence answer differed from stock.
- The vision tower's attention uses FlashAttention-2 on BF16 tensor cores ([vision.cu](vision.cu)). For a frame it takes 1.3 ms per layer instead of 10.4 ms with the earlier tiled kernel. On random inputs the outputs stayed within one BF16 step of it. Reading fragments with `ldmatrix` and copying the next tile while the current one is used took a 1280×720 frame from 375 to 366 ms with bit-identical answers.
- The language layers' attention uses the same scheme for head size 128 with d1's visibility rules and output gate ([text.cu](text.cu)). At 413 tokens a full-attention layer takes 0.52 ms instead of 3.1 ms and a sliding one 0.34 ms instead of 0.85. On random inputs with two packed sequences and question groups, the outputs stayed within one BF16 step of the tiled kernel. A frame went from 144 to 138 ms. Reading its fragments with `ldmatrix` as well kept outputs bit-identical and took a 1280×720 frame from 361 to 358 ms.
- Row and elementwise kernels (residual, INT8 rows, vision norm and gate, both convolutions) read and write four or eight BF16 values per access. One value per access ran at about a quarter of the Orin's memory bandwidth. A frame went from 168 to 154 ms, and with the convolutions from 138 to 134 ms. The SwiGLU rows issue all their loads before the arithmetic: 0.26 ms instead of 0.38 at 416 rows, about the Orin's copy bandwidth.
- The vision tower's BF16 projections use CUTLASS on the Orin ([bf16.cu](bf16.cu)), four tiles chosen by shape and blocks visited in groups of four for L2 reuse. cuBLAS ran these shapes at 5 to 10 TFLOPS. A frame went from 154 to 148 ms and a crop from 85 to 75 ms. Without cuBLAS the process is about 115 MB smaller.
- The loader drops the checkpoint's pages from the file cache with `posix_fadvise`, not only from the mapping. On the Jetson the cache shares memory with the GPU: while it held the checkpoint, a 32 MB CUDA allocation failed with 4.5 GB available.

The device ran in MAXN_SUPER mode with the default clock governor; under back-to-back frames the GPU stayed at its top 1,020 MHz. Answering a frame is GPU-bound: kernels fill the inference time without gaps, three quarters of it in matrix products at about 60% of the Orin's tensor-core peak (21 INT8 TOPS, 10 BF16 TFLOPS).

`D1_VISION_INT8=1`, an experiment and off by default, quantizes the vision tower's projections as the language model's: INT8 rows rounded from BF16 with one scale per row and per output channel, the residual added in the epilogue. The patchifier and the projector stay BF16. Against the default build on the Orin:

| Box question | BF16 vision | `D1_VISION_INT8=1` |
|---|---:|---:|
| 640×512 frame, median | 132 ms | **113 ms** |
| 960×576 frame, median | 217 ms | **189 ms** |
| 1280×720 frame, median | 358 ms | **314 ms** |
| 384×384 crop, median | 69 ms | **60 ms** |
| Presence answers differing from stock, of 142 pictures | 1 | 3 |
| Mean change of the presence probability from stock, crops / frames | 0.014 / 0.011 | 0.018 / 0.013 |
| IoU with stock where both found the object, crops / frames | 0.970 / 0.978 | 0.971 / 0.980 |
| Memory | | about 135 MB less |

The three differing answers sit at the threshold: 0.508 → 0.469, 0.52 → 0.485 and 0.491 → 0.52. It has been measured on the Orin only.

Loading takes about 46 s, nearly all of it reading the 3.84 GB checkpoint from the SD card at about 88 MB/s; quantizing the weights takes about 2 s.

### Images

Add an `images` array to the same request. Supply JPEG, PNG or WebP as data URLs or objects with `content_type` and `base64`. The worker decodes in memory, applies EXIF orientation, caps RGB area at 1,638,400 pixels before grid rounding and aligns dimensions to 32 pixels. Inputs above 64 megapixels or a 200:1 aspect ratio are rejected. Resampling and decoder rounding can differ from Pillow and torchvision.

```json
{
  "images": ["data:image/png;base64,<encoded bytes>"],
  "questions": {
    "color": {
      "type": "choice",
      "instructions": "What color is the background?",
      "criteria": {"blue": "Blue", "white": "White"}
    }
  }
}
```

The first image loads the BF16 vision weights from the same checkpoint. CUDA normalizes RGB, packs patches, runs the 14 vision layers and projects each 2×2 block into one language embedding. Image requests replay the language graph after those rows have been filled. Text-only graphs still include the embedding lookup. The worker retains vision weights and reuses scratch memory. Keep the checkpoint available throughout the process lifetime.

Multiple images can share a request within the context limit. The native worker supports the question types listed above. Span extraction reads the text state. Audio and video are unsupported.

### Image coordinates

Use the d1-2B checkpoint with prompt version 1, numeric edge tokens and median readout. For example, pass an image and these questions.

```json
{
  "circle": {"type": "box", "instructions": "The blue circle."},
  "rectangles": {"type": "boxes", "instructions": "All red rectangles.", "max": 3}
}
```

Coordinates are fractions of the image dimensions. Each result has `top`, `bottom`, `left` and `right` inside `box`. A missing single object returns `box: null`. For `boxes`, the optional integer `max` is 1–16 and defaults to 16. When `at_least` is true, the count reached that limit. The worker uses the checkpoint calibration tables and 512 deterministic samples for confidence.

### Native Docker service

Build the release binary above on Linux x86-64. With `CUDA_LIB` still set, run the following from the repository root. Set `MODEL_DIR` to the parent of the `checkpoint` directory.

```sh
export MODEL_DIR=/path/to/model-directory
rust/build-image.sh
docker compose --project-directory "$MODEL_DIR" -f "$PWD/rust/compose.native.yaml" up -d --no-build d1
```

The script packages the binary, dynamic loader and runtime libraries in a scratch image tagged `wombat/d1-serve-fast:current`. Set `D1_IMAGE` to override the tag for both commands. The NVIDIA container runtime supplies the driver. Compose mounts the weights, tokenizer, configuration and calibration read-only. The service and its health check run without Python. The external `model-private` network must already exist. Port 18080 has no host binding.

On the desktop, the replacement image was 612 MB versus 6.17 GB previously, excluding checkpoint files. After image and text requests the native process used 529 MiB RSS and 2,664 MiB GPU memory. Container memory also includes the file cache for the mapped checkpoint.

### Portable projection measurements

One RTX PRO 2000, one loopback HTTP client with keep-alive, 108 warm timings on the same short PII set. GPU memory is the process allocation reported by nvidia-smi after an 8,192-token request and before loading vision.

| Language path | Median ms | p95 ms | GPU MiB | Decisions differing from BF16 on 1,050 borderline texts |
|---|---:|---:|---:|---:|
| BF16 | 13.09 | 16.64 | 3,920 | reference |
| INT8 | 7.62 | 9.94 | 2,626 | 20 |
| FP8 | 7.23 | 8.92 | 2,586 | 12 |

All three matched 116/116 synthetic labels, extracted the four invoice values, identified a blue test image and served 8,192 tokens. The borderline texts have no labels. Counts measure disagreement at 0.5. The FP8 answers matched the preceding build on all 119 text requests. INT8 is the portable default to reduce memory. Use BF16 to compare against unquantized weights.

### Optional NVFP4 MLP on RTX PRO 2000

FP8 remains the default. Set `D1_NVFP4_MLP=1` in the worker environment to use NVFP4 for the gate, up and down projections in all 24 layers. With the same image and checkpoint, run:

```sh
D1_NVFP4_MLP=1 docker compose --project-directory "$MODEL_DIR" -f "$PWD/rust/compose.native.yaml" up -d --no-build d1
```

Use `0` to switch back. Health and HTTP responses report `FP8+NVFP4` when enabled. Building requires the CUDA 13 cuBLASLt header and library. The loader packs MLP weights directly from BF16. Activations pass through the existing rowwise FP8 conversion before packing. Each group of 16 gets an E4M3 scale. Following [Four Over Six](https://arxiv.org/abs/2512.02010), the kernel tries peak divisors 4 and 6 and keeps the lower squared reconstruction error. [cuBLASLt](https://docs.nvidia.com/cuda/cublas/index.html) runs the block-scaled products inside the CUDA graph.

| One local HTTP client | FP8 | FP8 + NVFP4 MLP |
|---|---:|---:|
| Warm median | 7.072 ms | 5.446 ms |
| Warm p95 | 8.880 ms | 6.809 ms |
| GPU process memory after text fixtures | 2,250 MiB | 1,840 MiB |
| Short PII labels correct | 116/116 | 116/116 |
| Decisions differing from FP8 on 1,050 borderline texts | 0 | 70 |

The same short workload described below supplied 108 warm timings per mode. Memory was sampled before the 8,192-token check, which passed in both modes. The borderline set has no ground truth. At a 0.5 threshold, 6.7% of decisions changed. Absolute probability drift had median 0.0417 and p95 0.1370. The percentage fixture moved from 14.17 to 30.71 on a stated 30 percent. These results cover text only.

A CUPTI trace of one warm 80-row pass attributed 6.00 of 6.72 ms of kernel time to projections, including 4.56 ms in the MLP. A gate/up-only NVFP4 prototype took 5.85 ms and changed 55 borderline decisions. Reducing the FP8 CUTLASS K tile from 128 to 64 slowed the short median from 7.06 to 7.15 ms. Neither variant is shipped.

Short inputs already divisible by 16 now avoid an extra 16 rows. On 27 aligned 64-token requests the warm median fell from 7.12 to 6.84 ms. Across the full short set the FP8 median was effectively unchanged. All 1,166 FP8 probabilities matched the preceding build exactly.

### HTTP results on RTX PRO 2000

#### Coordinate checks

Three requests on one synthetic 256×256 image covered a single circle, an absent triangle, two rectangles, the default limit and truncation at one. Counts, null results, truncation flags and token counts matched Python. Across 24 edge coordinates the mean absolute difference was 0.76 pixels and the largest was 3.33 pixels. This measures agreement with the reference worker. It does not measure accuracy against the drawing.

#### Native image worker

All five choices and token counts matched the Python worker on three synthetic images. The largest absolute difference in winning confidence was 0.00146. A separate two-image request identified both colors in order. A packed pass kept four different images separate. These are functional checks on simple colors and shapes.

| Input | Tokens | Native HTTP median |
|---|---:|---:|
| PNG, 256×256 | 104 | 10.60 ms |
| JPEG, 351×233 | 145 | 14.85 ms |
| WebP, 320×192 with text | 153 | 14.79 ms |

Each median covers five warm sequential requests over loopback HTTP with keep-alive. The first PNG took 274 ms including lazy vision loading. The Python PNG median was 60.96 ms during a session with compiler activity. The other Python timing runs did not finish. These numbers do not establish a general speedup.

| Process snapshot | Host PSS | GPU memory |
|---|---:|---:|
| Native after text, before first image | 403 MiB | 2,246 MiB |
| Native after small images | 521 MiB | 2,668 MiB |
| Python after image requests and compilation | 3,035 MiB | 3,782 MiB |

The native binary now links cuBLAS even for text. The following earlier measurements predate image support.

#### Earlier text worker

The classification build took **7.270 ms** median over 108 warm loopback HTTP requests with keep-alive. All 116 binary decisions matched the Python reference at 0.5. The largest absolute probability difference was 0.02625. Five additional requests matched decisions and token counts, including mixed questions and multiple selections. Two batches of four preserved the decisions.

After adding extraction, a synthetic invoice matched the Python worker on four values, all offsets, a missing email and payment status. Probabilities differed slightly. Six distinct invoice IDs stayed separate in batches of four and two. A single 8,192-token request took 1.38 s inside inference, including first use of that size. The worker rejected 8,193 tokens and answered the invoice again.

| Native HTTP process | Host PSS | GPU memory |
|---|---:|---:|
| After 238-token invoice | 251 MiB | 2,246 MiB |
| After growing to 8,192 tokens | 251 MiB | 2,586 MiB |

### Desktop attention and graph capture

On RTX PRO 2000 Blackwell, the text kernel now skips key tiles hidden from all 16 queries. It preserves the original softmax chunks and warp reduction order. Inputs of 512 tokens or more round up to 128 rows instead of 256. This can retain more graph sizes. Capturing a graph no longer runs an extra forward pass when the workspace grows.

One client used loopback HTTP with keep-alive. The short set uses `data/texts.json` through 400 characters, shuffled with Python seed 12, and asks whether the text contains personally identifiable information. Excluding the first request per native size leaves 108 timings. Median latency moved from 7.119 to 7.084 ms and p95 from 8.873 to 8.947 ms. Treat short latency as unchanged. All 116 probabilities, eight longer text answers and the three-question numeric fixture matched the previous native build exactly.

| Input tokens | Previous FP8 ms | Current FP8 ms | llama.cpp Q8_0 ms |
|---:|---:|---:|---:|
| 552 | 29.78 | 24.68 | 43.80 |
| 679 | 31.99 | 30.95 | 57.52 |
| 852 | 43.11 | 37.49 | 68.61 |
| 1,062 | 55.86 | 49.51 | 88.09 |
| 1,532 | 71.84 | 69.96 | 122.02 |
| 2,079 | 115.74 | 105.24 | 175.35 |
| 3,107 | 186.96 | 173.47 | 285.59 |
| 4,122 | 270.66 | 256.51 | 438.48 |

For comparison, we ran [llama.cpp b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977) on the same GPU with [LiquidAI Q8_0](https://huggingface.co/LiquidAI/d1-2B-GGUF), full GPU offload, one slot and 8,192 for context, batch and microbatch. On the same 108 short requests it took **12.576 ms median and 17.597 ms p95**. Both configurations matched all 116 synthetic labels at 0.5. The median absolute probability difference was 0.00244 and the maximum was 0.0280. Quantization differs, so this compares deployments and cannot isolate engine overhead.

Long timings average two warm calls per synthetic length. Savings depend on padding. The first call that grew the workspace for 4,122 tokens took 537.62 → 259.15 ms in this run. This includes graph creation and excludes server startup.

We also tried combining 47 residual updates with the following RMSNorm and rowwise FP8 conversion, preserving BF16 rounding. Median short latency was 7.153 ms with fusion alone. We dropped it. Adding tile skipping to that experiment reduced warm latency at 4,122 tokens from 271.85 to 262.58 ms.

Related work includes [FlashAttention-2](https://arxiv.org/abs/2307.08691), [vLLM operator fusion](https://github.com/vllm-project/vllm/blob/main/docs/design/fusions.md) and [Mirage persistent kernels](https://arxiv.org/abs/2512.22219). These measurements use the local CUDA implementation.

### Typed extraction checks

The Rust worker matched the reference on invoice fields, offsets, missing date and payment decision. Nested JSON also matched, including an escaped quote and the path `/invoices/0/a~1b~0c`. Confidence values differed. The process used 252 MiB host PSS and 2,246 MiB GPU memory during these short requests.

The three-question fixture says that three of ten seats are occupied (30%). The temperature and coarse fraction estimates agreed across runs. The percentage question used 128 evenly spaced values from 0 through 100.

| RTX PRO 2000 FP8 run | Calibrated median (%) | Interval (%) |
|---|---:|---:|
| Archived Python HTTP response | 21.26 | 0–47.24 |
| Reconstructed Python, torch.compile | 14.17 | 0–47.24 |
| Native Rust and CUDA | 14.17 | 0–46.46 |

All 165 input IDs and 295 readout entries matched. Replaying each current score vector through both readers gave identical answers and intervals. Calibration maps the median to a cumulative probability of 0.3075. Both current runs cross it at index 18 (14.17%). The archived response has no saved scores, so the reason it selected index 27 remains unresolved.

The first projection had identical FP8 input bytes. Eight of 165 row scales differed by at most 1.52e-7 relative, and two of 1,013,760 BF16 outputs differed. After the first convolution, Inductor takes the row maximum in FP32 before storing BF16 values. Native CUDA takes the maximum from the stored BF16 values. We measured differences in 4,991 of 337,920 FP8 inputs to the next projection across the two runs. Recomputing the scale before rounding on the captured native convolution inputs reduced that mismatch to one byte.

Replacing only the second projection’s FP8 inputs and scales in the compiled Python run with the native tensors moved its median from 14.17% to 23.62%. This demonstrates sensitivity to intermediate rounding on this fixture. It does not establish which implementation is more accurate overall. The serving kernels are unchanged.

### Earlier single-question CLI baseline (511-token limit, commit 19333f9)

The same 116 synthetic texts used eight buckets from 48 to 160 tokens. Latency excludes the first request per bucket. Native timing includes the JSON pipe round trip. The previous Python measurement timed the in-process model call. Memory covers the inference process after warm-up. The peak is Linux VmHWM during the run, including checkpoint loading.

| Metric | Python with Rust projections | Standalone Rust and CUDA |
|---|---:|---:|
| Median over 108 warm requests | 6.907 ms | 7.004 ms |
| GPU memory | 2,358 MiB | 2,244 MiB |
| Host memory (PSS) | 1,237 MiB | 263 MiB |
| Peak resident host memory | 4,219 MiB | 768 MiB |

The native run took 3.79 seconds from process launch to the first answer. Releasing mapped checkpoint pages after each layer reduced peak RSS from 3,566 MiB in the first native build. All 116 decisions matched the original Python reference at 0.5. The largest absolute probability difference was 0.03635 (rounded up). This measures agreement on this workload only. At 511 tokens the native probability was 0.94032 and the HTTP worker returned 0.93764. The next token triggered the native length error. A separate Unicode request containing a literal special token matched the HTTP worker to displayed precision.

## Python-driven GPU text experiment

The desktop text command targets SM120 (RTX PRO 2000 Blackwell). Build with CUDA 13 `nvcc` on PATH, Rust 1.88 and [CUTLASS 4.3.3](https://github.com/NVIDIA/cutlass/tree/v4.3.3). Set `CUTLASS` to the checkout root and `CUDA_LIB` to the directory containing `libcudart.so.13`. The runtime paths below are from the test container. The compiler and CUTLASS headers are only needed at build time.

```sh
export CUTLASS=/path/to/cutlass-4.3.3
export CUDA_HOME=/opt/runtime/nvidia/cu13
export CUDA_LIB="$CUDA_HOME/lib"
export LD_LIBRARY_PATH="$CUDA_LIB:${LD_LIBRARY_PATH:-}"
RUSTFLAGS="-L native=$CUDA_LIB" cargo build --release --locked --manifest-path rust/Cargo.toml --features sm120
printf '%s\n' '{"state":"Please send the invoice tomorrow.","questions":{"q":{"type":"noul","instructions":"Does this text contain personally identifiable information?"}}}' |
  python -m rust.gpu --checkpoint /models/checkpoint
```

Rust maps the checkpoint and converts linear weights on the CPU to rowwise E4M3FN. It uploads fused projections with their FP32 scales in shared CUDA allocations. The tied 500 MiB BF16 vocabulary stays on the GPU. The loader skips vision. The upload is **1,901.3 MiB** for 229 text parameters including scales, down from **3,297.4 MiB** for 286 BF16 parameters before fusion. These figures measure weight transfers only. Both paths ultimately use FP8 projections.

Python tokenizes and identifies answer slots. Rust allocates a pinned host buffer and a GPU input buffer for each graph size. It packs token IDs, positions, answer offsets and segment boundaries, then copies them on the current CUDA stream. The copy finishes before the worker can reuse the host buffer. PyTorch views retain the GPU allocation at the same address across replays. PyTorch still captures and replays the forward pass, manages temporary tensors and runs attention, convolutions, residual operations and the final answer projection. TorchAO still wraps the loaded weights. Rust scores compact answers. The regular HTTP worker is unchanged.

See [CUDA memory management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html) for pinned transfers and [FlashInfer](https://arxiv.org/html/2501.01005v1) for the fixed-address constraint during graph replay.

### Native FP8 projections

Each of the 24 layers has four FP8 matrix multiplications. Rust selects the tile and launches [CUTLASS](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html) on the graph stream. The epilogue applies both row scales before writing BF16. The 48 input projections combine [RMSNorm](https://arxiv.org/abs/1910.07467) and E4M3 conversion in one CUDA kernel. The operator output uses plain row conversion. The MLP down projection takes the single-pass SwiGLU output. Other normalizations remain in PyTorch.

A direct cuBLASLt outer-vector scaling probe returned NOT_SUPPORTED on this setup. The final CUTLASS dispatch matched PyTorch exactly on five synthetic (M, N, K) cases covering all four tile shapes. These were (48, 2048, 7680), (96, 6144, 2048), (96, 2048, 2048), (96, 15360, 2048) and (160, 3088, 2048). Against an FP32 RMSNorm reference on synthetic BF16 inputs, 19 of 425,984 FP8 bytes differed. The largest absolute scale difference was 3.73e-9.

### Desktop results

RTX PRO 2000, CUDA 13, Rust 1.88. Each run used the same 116 short synthetic texts in the existing container. Medians exclude startup, HTTP and the first request per graph size, leaving 108 timings.

| Path | Median |
|---|---:|
| Original loader | 6.865 ms |
| Earlier Rust BF16 upload with TorchAO conversion | 6.854 ms |
| Rust FP8 upload and input packing | 6.858 ms |
| Rust also allocates and copies graph inputs | 6.895 ms |
| Single-pass CUDA SwiGLU and FP8 conversion | 6.853 ms |
| Native RMSNorm and CUTLASS, tile height selected by row count | 7.050 ms |
| Select height by row count and output width | 6.936 ms |
| Also select tile width (current SM120 build) | 6.907 ms |

The native port moves all 96 FP8 projections out of PyTorch's scaled matrix multiplication. Its median was 0.054 ms higher than the [previous SwiGLU build](https://github.com/go-wombat/d1-serve-fast/tree/0807cfb/rust) in separate runs. There was no measured end-to-end speedup. All 116 decisions matched the original reference at 0.5. Probabilities differed on 106 texts by up to 0.02625. This comparison measures agreement on one workload.

In the earlier loader check, all 333 tensor fingerprints matched the original, including scales and rotary buffers. On a separate CUDA stream, all four input views matched the Python reference for two packed rows with reordered slots and again after reusing the buffers for one shorter row. Before the native projection port, all 116 decisions matched the reference at 0.5. Probabilities differed on 107 texts by up to 0.02146. Earlier runs also showed variation before scoring. Its cause remains unresolved.

### Single-pass SwiGLU

The desktop text command uses [swiglu.cu](swiglu.cu) in all 24 MLPs. The generated Triton kernel already fused SwiGLU and quantization but evaluated SwiGLU twice. The CUDA kernel keeps 30 products per thread across the row maximum. It writes E4M3 values and one FP32 scale per row. The down projection consumes both outputs directly.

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
