![d1-serve-fast: fast multimodal inference on one GPU](docs/banner.png)

A fast Rust and CUDA inference server for [LiquidAI d1-2B](https://huggingface.co/LiquidAI/d1-2B) and
[d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) on NVIDIA GPUs, from Jetson Orin Nano to Blackwell.

Text, images, video and audio. Multiple decisions in a single forward pass. No Python or PyTorch required.

**Up to 9× faster. [Up to 11.5× less VRAM.](#gpu-memory)**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark.svg">
  <img src="docs/speed-light.svg" width="820" alt="Speedup over TorchAO FP8 on RTX PRO 2000. Short text 9.0×, 829 tokens 2.6×, 3,187 tokens 3.5×, 12,568 tokens 3.4×, 1920×1080 picture 3.0×.">
</picture>

## Speed

How many times faster than the checkpoint's own engine on the same card:

| | H100 | RTX 4090 | A40 | RTX PRO 2000 |
| --- | :---: | :---: | :---: | :---: |
| Short text | **7.3×**<br><sub>22 → 3 ms</sub> | **4.7×**<br><sub>14 → 3 ms</sub> | **3.9×**<br><sub>35 → 9 ms</sub> | **9.0×**<br><sub>57 → 6.35 ms</sub> |
| Text, 3,000 words | **2.2×**<br><sub>44 → 20 ms</sub> | **2.0×**<br><sub>92 → 45 ms</sub> | **1.6×**<br><sub>177 → 108 ms</sub> | **3.5×**<br><sub>402 → 113.64 ms</sub> |
| Text, 12,000 words | **2.2×**<br><sub>178 → 80 ms</sub> | **2.2×**<br><sub>470 → 210 ms</sub> | **1.6×**<br><sub>722 → 450 ms</sub> | **3.4×**<br><sub>1,916 → 563.76 ms</sub> |
| Picture, 1920×1080 | **2.4×**<br><sub>106 → 44 ms</sub> | **2.2×**<br><sub>134 → 62 ms</sub> | **1.6×**<br><sub>236 → 152 ms</sub> | **3.0×**<br><sub>334 → 111.9 ms</sub> |

On the RTX PRO 2000 against the engine with FP8, as in the chart. All runs: [results/gpus.md](results/gpus.md).

How many times faster than [SGLang](docs/design.md#against-sglang) on the same RTX 4090, with the same weights:

| | RTX 4090 |
| --- | :---: |
| Short text | **12×**<br><sub>36 → 3 ms</sub> |
| Text, 750 words | **2.8×**<br><sub>36 → 13 ms</sub> |
| 8 texts at once | **4.2×**<br><sub>85 → 20 ms</sub> |

On a [Jetson Orin Nano](docs/design.md#jetson-orin-nano) (8 GB, JetPack 6), a thermal camera's 640×512 frame with a
`box` question, how many times faster than the checkpoint's own engine:

| | BF16 | INT8 (`--quant int8`) |
| --- | :---: | :---: |
| Frame, 640×512 | **1.35×**<br><sub>399 → 295 ms</sub> | **1.88×**<br><sub>399 → 212 ms</sub> |
| Crop, 384×384 | **1.37×**<br><sub>233 → 170 ms</sub> | **1.80×**<br><sub>233 → 129 ms</sub> |

[d1-Omni-2B](docs/design.md#d1-omni-2b), how many times faster than its own engine on the same card:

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

## Decisions

Four synthetic sets in English, Dutch, French and Danish, scored for "does this contain personal or sensitive
data?", compared with the unquantized BF16 model. A flip is a decision on the other side of 0.5.

| Set | Before | d1-serve-fast |
| --- | ---: | ---: |
| 200 texts with and without personal data | 0 flips | 0 flips |
| 1,050 borderline texts (a first name, an internal address, an order number, a condition without a name) | 31 | 25 (28 when sent four at once) |
| 120 long documents, 600–6,000 tokens, around borderline sentences | 2 | 2 |
| 88 pictures: ID cards, emails, invoices, medical notes, a configuration with secrets, charts, screens | 0 | 0 |

Every flip lies where BF16 itself gives 0.45–0.55. The sets, their generators and the scored runs are in
[data/](data), [bench/](bench) and [results/runs/](results/runs).

d1-Omni-2B against its own engine: 62 spoken clips in six languages, 0 flips (also four at once); the 200 texts with
the question spoken, 0; the 200 texts, 0; the borderline set, 43, all where its engine gives 0.495–0.551
([results/d1-omni-2b](results/d1-omni-2b)).

On [Typed Decisions](results/typed-decisions.md), d1-2B in FP8 matched the reference label on 1,250 of 2,000 decisions (62.5%).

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

- Rust loads the checkpoint and runs [CUDA kernels selected for the GPU](rust/README.md#gpu-selection).
- Projections that share an input run as one matrix multiplication.
- The server batches requests automatically and replays CUDA graphs.
- The last two layers can skip tokens that don't contribute to the answer.
- The engine scores only the answer options it needs.
- The vision and audio encoders load on first use.

## Requirements and limits

- Linux and an NVIDIA GPU with compute capability 8.0 or newer.
- Desktop builds need a CUDA 13 compatible driver. For Jetson Orin, use JetPack 6 and the SM87 build.
- Docker Compose with NVIDIA GPU support for the quick start.
- Up to 128,000 tokens per question set, including the formatted prompt, subject to available GPU memory.
- Up to four sequences per GPU pass. Larger request arrays are split automatically.

## License

The code is under the [Apache License 2.0](LICENSE). The d1-2B and d1-Omni-2B checkpoints are not part of this
repository; Liquid AI licenses them under the LFM Open License v1.0. See [NOTICE](NOTICE).
