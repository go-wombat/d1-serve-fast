# Jetson Orin Nano: a frame in 181 ms (recipe)

Four changes on top of 0.1.9 with `--quant int8`, measured on a Jetson Orin Nano Super 8 GB (JetPack 6, L4T R36.4,
TensorRT 10.3) on 2026-12-03. Same weights and quantization, boxes as accurate (below). Not in the server yet:
the switches live in [experiments/orin/orin_split.py](../experiments/orin/orin_split.py), which runs the server
in-process with them.

| Request, back to back | 0.1.9 INT8 | With the recipe |
| --- | ---: | ---: |
| Frame, 640×512 | 214 ms | **181 ms** |
| Crop, 384×384 (median of 52) | 129 ms | **117 ms** |

Frame, step by step (vision tower with projector, language layers and the rest, server):

| Step | Vision | Language | Server |
| --- | ---: | ---: | ---: |
| 0.1.9 | 73.4 | 133.3 | 214 ms |
| + inductor's matmul templates, autotuned | 69.7 | 123.2 | 200 ms |
| + vision tower in TensorRT FP16 | 59.4 | 123.3 | 190 ms |
| + the MLP's gate/up as one INT8 matmul | 59.4 | 114.1 | **181 ms** |

Boxes on the 52 synthetic thermal crops ([gen_crops.py](../experiments/orin/gen_crops.py)), against the truth and
against the checkpoint's own engine (stock):

| | Median | IoU with the truth | IoU with stock | Found differs from stock |
| --- | ---: | ---: | ---: | ---: |
| Stock | 233 ms | 0.557 | — | — |
| 0.1.9 INT8 | 129 ms | 0.555 | 0.974 | 0 |
| Recipe | **117 ms** | **0.560** | 0.969 | 0 |

## The four changes

1. **Inductor's matmul templates on 8 SMs.** PyTorch turns off its Triton GEMM templates on GPUs with fewer than 68
   SMs (`torch._inductor.utils.is_big_gpu`); the Orin has 8. With the check overridden and
   `force_fuse_int_mm_with_mul`, `--compile autotune` (max-autotune without CUDA graphs) autotunes Triton INT8 and
   FP16 kernels for the model's shapes and fuses the dequantization into the INT8 ones. Switch: `BIG_GPU=1`.
   The first compile of a picture size takes 10+ minutes; keep `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` on a
   volume (about 0.8 GB).
2. **One matmul for gate/up.** The server splits the MLP's gate/up INT8 weight (N 15,360) in two halves for cuBLAS
   and joins the outputs with a `torch.cat`. With Triton's kernels the cat cost 12.7 ms a frame and kept the scaling
   out of the matmul. Switch: `INT8_WHOLE=1`.
3. **The vision tower in TensorRT.** The tower with its projector exported to ONNX in FP16 with the model's own FP32
   casts (`HALF=1`), built `--stronglyTyped` so each layer keeps its type, one engine per picture grid: 640×512 is
   grid 32×40 (59.2 ms, cosine 0.99994 against FP32), 384×384 is 24×24 (27.6 ms, cosine 0.99977). Pictures of other
   sizes go through PyTorch. Each engine holds its own FP16 copy of the tower, about 385 MB. Switch:
   `TRT_VISION="32,40=vision_h.plan;24,24=vision_crop_h.plan"`.
4. **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.** The allocator's fragmentation held about 1.2 GB (reserved
   3.7 GB for 2.3 GB allocated, 2.5 GB with it). Without it the TensorRT engines do not fit beside the server.

## Run it

On the Orin, with the [Jetson image](../docker/Dockerfile.jetson) (it has TensorRT and `trtexec` from JetPack),
`$REPO` this checkout, `$MODEL` the d1-2B checkpoint, `$WORK` a directory for exports, engines and caches.

Once, the ONNX exporter's packages into `$WORK/pylib` (the image's torch exports with them):

```bash
docker run --rm --runtime nvidia -v "$WORK":/work --entrypoint pip3 d1-serve-fast:jetson install -q \
  --target /work/pylib --no-deps onnx==1.19.1 onnxscript==0.5.6 onnx_ir==0.1.12 ml_dtypes==0.5.3 protobuf==6.32.1
```

Once per picture size, the engines (any picture of the size will do; the float32 exports are only for the check):

```bash
docker run --rm --runtime nvidia -v "$REPO":/repo -v "$MODEL":/models/d1-2B:ro -v "$WORK":/work \
  -e PYTHONPATH=/work/pylib -w /repo/experiments/orin --entrypoint bash d1-serve-fast:jetson -c '
  VISION_NAME=vision python3 trt_export.py /models/d1-2B /work/frame.jpg /work/onnx
  VISION_NAME=vision_crop python3 trt_export.py /models/d1-2B /work/crop.png /work/onnx
  HALF=1 VISION_NAME=vision_h python3 trt_export.py /models/d1-2B /work/frame.jpg /work/onnx
  HALF=1 VISION_NAME=vision_crop_h python3 trt_export.py /models/d1-2B /work/crop.png /work/onnx
  bash build_vision.sh /work vision_h vision_crop_h'
```

The server with all four, timing a frame (add `SCORE_BOXES=DIR SCORE_OUT=FILE` to score a box set after):

```bash
docker run --rm --runtime nvidia -v "$REPO":/repo -v "$MODEL":/models/d1-2B:ro -v "$WORK":/work \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e BIG_GPU=1 -e INT8_WHOLE=1 \
  -e "TRT_VISION=32,40=/work/engines/vision_h.plan;24,24=/work/engines/vision_crop_h.plan" \
  -e TORCHINDUCTOR_CACHE_DIR=/work/cache/inductor -e TRITON_CACHE_DIR=/work/cache/triton \
  --entrypoint python d1-serve-fast:jetson /repo/experiments/orin/orin_split.py /work/frame.jpg -- \
  --checkpoint /models/d1-2B --port 8080 --no-warm --fast-pictures --quant int8 --compile autotune \
  --graph-buckets 64 --graph-max-tokens 64
```

It prints `server X ms; forward Y ms = vision with projector V ms + language layers and the rest L ms`.

## Things to know

- **Compile every picture size before the engines load.** A 960×576 frame compiled for the first time beside the
  TensorRT engines ran out of memory (NvMap ENOMEM); compiled sizes are fine. A fixed camera size avoids it.
- **Free the page cache after building engines.** On a Jetson the page cache competes with the GPU: after the builds
  the model failed to load until the ONNX files, engines and weights were dropped from the cache
  (`posix_fadvise(DONTNEED)`).
- **Engines are built on the device**, for its TensorRT version and GPU.
- **A frame after an idle second took ~300 ms in 0.1.9** (210 back to back): the GPU's clock drops while idle.
  `sudo jetson_clocks` holds it at the maximum; it is the device owner's choice (more power at idle).
- On 90 frames from sample videos (60 of them 640×512, through TensorRT), steps 1 and 3 with an engine built without
  `--stronglyTyped` gave IoU 0.986 with stock (0.980 for 0.1.9 INT8) and the same presence answers but one, as 0.1.9;
  the full recipe was scored on the crops only.

## Why not under 100 ms a frame

The language model's matmul weights are 1.47 B: a 413-token frame is 1.2 TOP of INT8, 78 ms at 15.4 TOPS, the best
rate this GPU reached on any INT8 matmul (8192³). The vision tower is 0.16 B over 1,280 patches, 0.42 TFLOP of FP16,
44 ms at the GPU's ~9.5 TFLOPS. That is ~120 ms of matmuls at peak rates, before attention and the rest: a whole
640×512 frame does not go under 100 ms on this GPU with these weights, whatever the engine.

## Tried and left off

| Change | Result |
| --- | --- |
| TensorRT for the language layers (one layer of each kind, FP16 and INT8) | Slower than ours: the layers would sum to 160–190 ms against 133. |
| Skipping layers | Boxes move from the first skipped layer. |
| The vision tower's 3×3 depthwise convolution as nine shifted products | Slower: 75.7 against 69.7 ms. |
| Pruning the picture's tokens | Changes the answers. |
| Reusing the prompt's prefix | Not possible: in `set` attention the tokens before the picture see the questions. |
| HiRE (arXiv 2402.09360) | Approximate top-k for step-by-step decoding; d1 answers in one forward. |

The scripts were tidied for the repo after the runs (paths, switch names); the numbers are from the runs before that.
