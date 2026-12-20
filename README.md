![d1-serve-fast: fast multimodal inference on one GPU](docs/banner.png)

A fast Rust and CUDA inference server for [LiquidAI d1-2B](https://huggingface.co/LiquidAI/d1-2B) and
[d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) on NVIDIA GPUs, from Jetson Orin Nano to Blackwell.

Text, images, video and audio. Multiple decisions in a single forward pass. No Python or PyTorch required.

**Up to 12× faster. [Up to 11.5× less VRAM.](#gpu-memory)**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark.svg">
  <img src="docs/speed-light.svg" width="820" alt="Speedup over TorchAO FP8 on RTX PRO 2000. Short text 9.0×, 829 tokens 2.6×, 3,187 tokens 3.5×, 12,568 tokens 3.4×, 1920×1080 picture 3.0×.">
</picture>

## Speed

How many times faster than the checkpoint's own engine on the same card:

| | H100 | RTX 4090 | A40 | RTX PRO 2000 |
| --- | :---: | :---: | :---: | :---: |
| Short text | **12.2×**<br><sub>23 → 1.9 ms</sub> | **6.2×**<br><sub>14 → 2.3 ms</sub> | **8.8×**<br><sub>35 → 4.0 ms</sub> | **9.0×**<br><sub>57 → 6.35 ms</sub> |
| Text, 3,000 words | **2.5×**<br><sub>44 → 17.6 ms</sub> | **3.7×**<br><sub>92 → 25 ms</sub> | **2.9×**<br><sub>177 → 61.3 ms</sub> | **3.5×**<br><sub>402 → 113.64 ms</sub> |
| Text, 12,000 words | **1.8×**<br><sub>178 → 101 ms</sub> | **3.5×**<br><sub>470 → 136 ms</sub> | **2.3×**<br><sub>722 → 316 ms</sub> | **3.4×**<br><sub>1,916 → 563.76 ms</sub> |
| Picture, 1920×1080 | **5.8×**<br><sub>114 → 19.6 ms</sub> | **5.1×**<br><sub>134 → 26.2 ms</sub> | **3.6×**<br><sub>236 → 64.8 ms</sub> | **3.0×**<br><sub>334 → 111.9 ms</sub> |

On the RTX PRO 2000 against the engine with FP8, as in the chart.

How many times faster than SGLang on the same RTX 4090, with the same weights:

| | RTX 4090 |
| --- | :---: |
| Short text | **13.8×**<br><sub>36 → 2.6 ms</sub> |
| Text, 750 words | **4.1×**<br><sub>36 → 8.9 ms</sub> |
| 8 texts at once | **8.5×**<br><sub>85 → 10 ms</sub> |

On the [Jetson Orin Nano 8 GB](docs/jetson.md), d1-2B runs **up to 3.8× faster** and uses **2.58 GB of memory**.

d1-Omni-2B, how many times faster than its own engine on the same card:

| | RTX PRO 2000 |
| --- | :---: |
| Short text | **2.6×**<br><sub>18 → 7 ms</sub> |
| Text, 12,000 words | **2.9×**<br><sub>1,649 → 562 ms</sub> |
| Picture, 1920×1080 | **2.2×**<br><sub>336 → 153 ms</sub> |
| Audio clip, 5 s | **2.0×**<br><sub>32 → 16 ms</sub> |
| Audio clip, 30 s | **1.9×**<br><sub>58 → 31 ms</sub> |
| Text with the question spoken | **2.2×**<br><sub>37 → 17 ms</sub> |

## GPU memory

Set `D1_MEMORY` to trade speed for lower VRAM use.

| Request | All GPU | `fast` | `balanced` | `minimal` |
| --- | ---: | ---: | ---: | ---: |
| 54 tokens | 2,248 MiB · 6.3 ms | 1,748 MiB · 6.4 ms | 996 MiB · 60 ms | **246 MiB** · 115 ms |
| 12,568 tokens | 2,652 MiB · 564 ms | 1,926 MiB · 566 ms | 1,174 MiB · 570 ms | **424 MiB** · 576 ms |
| 32,380 tokens | 2,926 MiB · 2.02 s | 2,244 MiB · 2.02 s | 1,488 MiB · 2.02 s | **742 MiB** · 2.03 s |

On the RTX PRO 2000, `minimal` handles 32K tokens in **2.03 s with 742 MiB of VRAM**.

```sh
D1_MEMORY=minimal docker compose -f docker/compose.yaml up -d --build
```

## Supported hardware

From a Jetson Orin Nano to a data center GPU. The engine automatically selects kernels for your GPU and adjusts memory use to fit the available VRAM.

| Hardware | Support |
| --- | :---: |
| NVIDIA GeForce RTX 30 / 40 / 50 series | ✅ |
| NVIDIA RTX workstation GPUs, Ampere and newer | ✅ |
| NVIDIA data center GPUs, including A40, A100 and H100 | ✅ |
| NVIDIA Jetson Orin Nano | ✅ |

For **desktops and servers**, use Linux, Docker Compose with GPU support and an NVIDIA driver compatible with CUDA 13.

For **Jetson Orin Nano**, follow the [JetPack 6 Docker guide](docs/jetson.md#quick-start).

Short text requests use as little as **246 MiB of VRAM**. See [GPU memory](#gpu-memory) for speed and memory use in each mode.

## Quick start

```sh
hf download LiquidAI/d1-2B --local-dir models/d1-2B
docker compose -f docker/compose.yaml up -d --build
```

For audio, d1-Omni-2B instead:

```sh
hf download LiquidAI/d1-Omni-2B --local-dir models/d1-Omni-2B
D1_MODEL=d1-Omni-2B docker compose -f docker/compose.yaml up -d --build
```

```sh
curl -s http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "Please forward the contract to Sophie de Vries, sophie.devries@example.com.",
  "questions": {"pii": {"type": "noul", "instructions": "Does this text contain personal data?"}}
}'
# {"answers": {"pii": {"type": "noul", "noul": 0.9376}}, "usage": {"input_tokens": 44, "output_tokens": 0},
#  "runtime_ms": 7, ...}
```

A clip with d1-Omni-2B:

```sh
curl -s http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "audio": ["data:audio/wav;base64,'"$(base64 < call.wav | tr -d '\n')"'"],
  "questions": {"pii": {"type": "noul", "instructions": "Does the caller give personal data?"}}
}'
```

## API

The server follows [Liquid's decision API](https://docs.liquid.ai/lfm/models/d1). Ask multiple questions about the same input in a single forward pass.

| Endpoint | Description |
|---|---|
| `POST /v1/systemone` | Run inference |
| `POST /decisions/v1/systemone` | Liquid API alias |
| `GET /health` | Model, precision, supported formats and active settings |

### Inputs

| Input | d1-2B | d1-Omni-2B |
|---|:---:|:---:|
| Text and JSON | ✓ | ✓ |
| Images (JPEG, PNG, WebP) | ✓ | ✓ |
| Video (MP4 or frame sequences) | ✓ | ✓ |
| Audio (WAV, MP3, FLAC, Ogg, MP4) | | ✓ |
| Video soundtracks | | ✓ |
| Spoken questions | | ✓ |

Pass text or JSON in `state` and media in `images`, `videos` or `audio` arrays. Combine multiple inputs within the 128K context window.

Media accepts base64 data URLs or `{"content_type": "image/jpeg", "base64": "..."}` objects.

### Questions

| Type | Returns |
|---|---|
| `noul` | Yes/no probability |
| `choice` | Classification or multiple selection |
| `score` | Numeric score |
| `text` | Extracted text |
| `number` | Extracted number |
| `date` | Extracted date |
| `box` | Single bounding box |
| `boxes` | Multiple bounding boxes |

See the [d1-2B](https://huggingface.co/LiquidAI/d1-2B) and [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) model cards for question schemas.

### Video

Send an MP4 file or a sequence of frames with its frame rate.

```json
{
  "videos": [
    {
      "fps": 30,
      "frames": [
        "data:image/jpeg;base64,...",
        "data:image/jpeg;base64,..."
      ]
    }
  ],
  "questions": {
    "movement": {
      "type": "noul",
      "instructions": "Is the person walking?"
    }
  }
}
```

Set `include_audio` to `true` on an MP4 object to process its soundtrack with Omni.

### Batching

Send a JSON array of requests to process them together. Responses preserve the input order. Independent HTTP requests are batched automatically.

Use `set_size` to control how many questions the model evaluates together.

Each response includes `answers`, `usage`, `runtime_ms`, `precision` and `quantization_recipe`. The `X-D1-Batch-Size` header reports the batch size.

## Options

Set these variables in `.env` or pass them to Docker Compose. Check `GET /health` for the active settings.

```sh
D1_MEMORY=balanced D1_MAX_TOKENS=32768 docker compose -f docker/compose.yaml up -d
```

### Model and GPU

| Variable | Default | What it does |
| --- | --- | --- |
| `D1_MODEL` | `d1-2B` | Checkpoint directory under `models/`. Use `d1-Omni-2B` for audio. |
| `D1_GPU` | `0` | Select the GPU by index or UUID. |
| `D1_PRECISION` | `auto` | FP8 on SM120, INT8 elsewhere. Override with `bf16`, `int8` or `fp8` (SM120 only). |
| `D1_NVFP4_MLP` | `0` | Set to `1` for NVFP4 MLP layers with the FP8 engine on SM120. |
| `D1_IMAGE` | `wombat/d1-serve-fast:current` | Docker image tag. |

### Memory

`D1_MEMORY=auto` keeps as much as possible on the GPU. If VRAM is tight, it moves the vocabulary to RAM first, then streams layer weights as needed. On Orin, it defaults to `gpu` unless you set a VRAM budget.

| Manual mode | What lives in RAM |
| --- | --- |
| `gpu` | Nothing. All weights stay on the GPU. |
| `fast` | Vocabulary |
| `balanced` | Vocabulary and projection weights for 12 layers |
| `minimal` | Vocabulary and projection weights for 24 layers |

| Variable | Default | What it does |
| --- | --- | --- |
| `D1_RAM_LAYERS` | By mode | Stream projection weights for 0–24 layers. Any positive value also moves the vocabulary to RAM. |
| `D1_VRAM_MIB` | `0` | Limit GPU buffers to this many MiB. `0` leaves them uncapped. |
| `D1_IDLE_SECS` | `0` on GPU, `10` with offload | Free temporary buffers after this many idle seconds. Weights stay loaded. `0` disables the timer. |
| `D1_MLP_CACHE` | `0` | Set to `1` to cache offloaded MLP weights in VRAM until the `D1_IDLE_SECS` timer expires. In Compose, add `D1_MLP_CACHE: "1"` under `services.d1.environment`. |
| `D1_MLP_CHUNK_SIZE` | `8192` on GPU, `2048` with offload | Tokens per MLP chunk. Smaller chunks use less VRAM. Use multiples of 128 up to 128000. |

### Inference

| Variable | Default | What it does |
| --- | --- | --- |
| `D1_MAX_TOKENS` | `128000` | Token limit per question set and per GPU pass, including prompt formatting. |
| `D1_MAX_BATCH` | `4` | Maximum sequences per GPU pass. |
| `D1_BATCH_WAIT_MS` | Adaptive | Wait 0 or 1 ms based on recent traffic. Set a fixed delay in ms or `0` to skip waiting. |
| `D1_GRAPHS` | `1` | Replay CUDA graphs. |
| `D1_WARMUP` | `0` | Warm up short text requests at startup. |
| `D1_PREFIX_CACHE` | `1` | Reuse the first two convolution layers’ outputs for a shared text prefix. |
| `D1_PREFIX_CACHE_TOKENS` | `8192` | Maximum cached prefix length. Use multiples of 128 starting at 512. |

### Vision and audio

| Variable | Default | What it does |
| --- | --- | --- |
| `D1_VISION` | `lazy` | Load the vision encoder on first use (`lazy`), at startup (`preload`) or never (`off`). |
| `D1_AUDIO` | `lazy` | Same options for the Omni audio encoder. |
| `D1_VISION_INT8` | By GPU | Quantize all projections (`1`), none (`0`) or a comma-separated selection of `in`, `qkv`, `out`, `gateup`, `down`. |

## How it works

- **Native Rust + CUDA.** No Python, no PyTorch, no intermediate inference framework.
- **Hardware-aware kernels.** Automatically selects optimized CUDA kernels for your GPU.
- **Fused operations.** Multiple projections sharing the same input run as a single matrix multiplication.
- **Selective computation.** The final layers skip unnecessary tokens and score only the requested answer options.
- **CUDA Graphs and automatic batching.** Less CPU overhead and better GPU utilization.
- **Memory management.** Configurable weight offloading and on-demand loading of vision and audio encoders.

## License

The code is under the [Apache License 2.0](LICENSE). The d1-2B and d1-Omni-2B checkpoints are not part of this
repository; Liquid AI licenses them under the LFM Open License v1.0. See [NOTICE](NOTICE).
