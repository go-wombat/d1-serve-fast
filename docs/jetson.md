# d1 on Jetson Orin Nano

**Up to 3.8× faster. 2.58 GB of memory.**

Run [d1-2B](https://huggingface.co/LiquidAI/d1-2B) locally on the 8 GB Orin Nano. The Rust engine selects INT8 automatically and serves the same [HTTP API](../README.md#api) as the desktop build.

[Quick start](#quick-start) · [Settings](#settings) · [Back to d1-serve-fast](../README.md)

## Performance

Time per image for a single `box` question on the Jetson Orin Nano 8 GB with JetPack 6.

| Image | Original d1 | d1-serve-fast | Speedup |
| --- | ---: | ---: | ---: |
| 384 × 384 | 233 ms | **62 ms** | **3.8×** |
| 640 × 512 | 399 ms | **118 ms** | **3.4×** |
| 960 × 576 | 610 ms | **195 ms** | **3.1×** |
| 1280 × 720 | 888 ms | **325 ms** | **2.7×** |

## Requirements

- Jetson Orin Nano 8 GB with [JetPack 6.2](https://developer.nvidia.com/embedded/jetpack-sdk-62) and CUDA 12.6.
- Docker with the NVIDIA runtime, Git, curl and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).

## Quick start

Run these commands on the Jetson. The build tools stay inside Docker.

### 1. Get the code and model

```sh
git clone https://github.com/go-wombat/d1-serve-fast.git
cd d1-serve-fast
hf download LiquidAI/d1-2B config.json calibration.json tokenizer.json model.safetensors \
  --local-dir models/d1-2B
```

### 2. Build the Jetson image

Build once using NVIDIA's ARM64 JetPack image. Run the command from the repository root.

<details>
<summary>Show Docker build command</summary>

```sh
docker build -t d1-jetson -f - rust <<'DOCKERFILE'
FROM nvcr.io/nvidia/l4t-jetpack:r36.4.0 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl pkg-config
RUN curl -fsSL https://sh.rustup.rs -o /tmp/rustup.sh && \
    sh /tmp/rustup.sh -y --profile minimal --default-toolchain 1.95.0
ENV PATH=/root/.cargo/bin:$PATH D1_ARCH=sm87 CUTLASS=/opt/cutlass
ADD https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/v4.3.3 /tmp/cutlass.tar.gz
RUN mkdir -p "$CUTLASS" && tar -xzf /tmp/cutlass.tar.gz -C "$CUTLASS" --strip-components=1
WORKDIR /src
COPY Cargo.toml Cargo.lock build.rs *.cu ./
COPY src/ src/
RUN RUSTFLAGS="-L native=/usr/local/cuda/lib64" cargo build -j 2 --release --locked --bin d1-text

FROM nvcr.io/nvidia/l4t-jetpack:r36.4.0
COPY --from=mwader/static-ffmpeg:7.1.1 /ffmpeg /ffprobe /usr/local/bin/
COPY --from=build /src/target/release/d1-text /usr/local/bin/
CMD ["/usr/local/bin/d1-text", "/model", "--listen", "0.0.0.0:18080"]
DOCKERFILE
```

</details>

### 3. Start the server

```sh
docker run -d --name d1 --runtime nvidia \
  -p 127.0.0.1:8080:18080 \
  -v "$PWD/models/d1-2B:/model:ro" \
  d1-jetson
```

Loading from an SD card took about 46 seconds. Check readiness with `curl http://127.0.0.1:8080/health`. Look for `"status":"ok"` and `"precision":"INT8"`.

### 4. Ask a question

```sh
curl -s http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "state": "Please refund my last order.",
    "questions": {
      "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"}
    }
  }'
```

The response includes the probability in `answers.refund.noul` and inference time in `runtime_ms`.
Use `docker stop d1` and `docker start d1` to stop and restart the server.

## Settings

The CPU and GPU share the same 8 GB of memory. Leave `D1_MEMORY=auto` at its default. On Orin this keeps the weights on the GPU without copying layers back and forth.

Pass settings before the image name in `docker run`.

| Option | When to use it |
| --- | --- |
| `-e D1_VISION=off` | Text only |
| `-e D1_VISION=preload` | Load the image encoder at startup instead of on the first image |
| `-e D1_MAX_TOKENS=8192` | Limit the context when processing short documents |
| `-e D1_MAX_BATCH=1` | Process one sequence at a time |

See [all server options](../README.md#options).
