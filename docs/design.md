# Design notes

What d1-serve-fast changes in the checkpoint's engine, why, and what was measured. The numbers are from an NVIDIA
RTX PRO 2000 Blackwell (sm_120, 16 GB, 288 GB/s, 70 W) with PyTorch 2.14, torchao 0.17 and Triton 3.8
([results/benchmark.md](../results/benchmark.md)), except [On other GPUs](#on-other-gpus)
([results/gpus.md](../results/gpus.md)).

## Where the time goes

`bench/profile_requests.py` serves each kind of request in-process and splits its time between the GPU's kernels and the
engine's stages. On the served configuration:

| Request | Server | Matmuls | Attention | Element-wise | GPU idle | Picture prep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text, 90 tokens (graph) | 8 ms | 5.9 | 0.1 | 0.5 | 1.4 | — |
| Text, 859 tokens | 34 ms | 25.1 | 1.3 | 4.0 | 3.4 | — |
| Text, 3,297 tokens | 131 ms | 91.6 | 11.6 | 20.5 | 7.0 | — |
| Text, 13,047 tokens | 740 ms | 466 | 154 | 100 | 20 | — |
| Picture, 1920×1080 (1,636 tokens) | 154 ms | 92 | 20 | 21 | 16 | 15 |

(Before the last-layers change below; ms.)

Three limits follow from it, and `bench/kernels.py` measures them without the model:

- **Short requests read every weight once.** About 1.5 GB of FP8 weights at 288 GB/s is 5.1 ms; the matmuls take
  5.9.
- **Long requests run into the power cap.** The FP8 matmuls reach 88–123 TFLOPS on their own, but sustained for
  seconds the card sits at 70 W, its SM clock at about 1.6 GHz (throttle reason: SW power cap), and the same
  matmul gives 101 TFLOPS; inside the model about 82.
- **Attention is at the card's BF16 rate.** FlashAttention 2 does 57 TFLOPS on the 13k-token layers.

So what is left without changing precision is less work, fewer launches and less waiting on the CPU.

## What the server changes

### FP8 with a scale per row, fused projections

The language model's linears run torchao's FP8 W8A8 with a scale per row (per token for activations, per output
channel for weights), on Blackwell's FP8 tensor cores through `torch._scaled_mm`. The linears that read one input
are one matmul (attention q/k/v/gate, MLP w1/w3), so each input is quantized once. The vision encoder and the
output head stay BF16.

### Compiled, every shape at startup

The language model and the vision encoder are compiled (d1's own `compile`, inductor with `freezing`), with the
short convolution as shifted sums inductor fuses with the gates around it. Every shape a request can bring is
compiled during the startup warm-up: lone texts of several lengths, batches of 2–4 padded and unpadded, pictures
alone at three sizes, beside a text, several in one batch, of one size and of several. Duck sizing is off, so no
size is tied to another by an accidental equality. In a mixed picture and text stress test, no request compiled
after the warm-up; before, the first picture after a start waited 21 s and some picture batches 16–36 s.

The server answers once the CUDA graphs below are captured and a startup check has run, so short texts, most
requests, run at full speed from the first. The other shapes compile in the background: the batch worker runs the
warm-up a step at a time while no request waits, and `/health` says `warming` until the last step. A request of a
shape not compiled yet compiles it, which its step then finds done; no request waits longer than it would have for
the whole warm-up before. Strata does the same with its warm-up [10].

### CUDA graphs, alone and packed

A one-question text replays a CUDA graph for its length bucket (64 to 512 tokens). Up to four such requests that
arrive together are packed back to back into one row of up to 1,024 tokens, in buckets of 128, and replay one
graph: one pass over the weights for all of them. This is block-diagonal prefill, as in Prepacking [1] and
nano-vllm-prefillonly [2]. Each request, and the padding, is its own segment:

- full attention reads within the segment both ways, through FlashAttention's varlen interface;
- sliding-window attention reads causally within the segment and its window;
- the short convolution never reads across a segment's start (its shifted-sum terms are masked);
- rotary positions restart at each segment.

Four short texts at once take 10–15 ms instead of four times 7. A lone text above 511 tokens runs the engine's
compiled pass instead: its padding to a bucket cost more than the launches a graph saves (1,609 tokens: 78 ms in a
graph, 64 ms without). On other GPUs the balance differs; see [On other GPUs](#on-other-gpus).

The graphs' forward is compiled once with the length dynamic, and each bucket captures a graph of that one compile.
Compiled per bucket, as in 0.1.1, every bucket was another compile of about a minute on an RTX 4090, most of a
first start's warm-up (946 against 401 s, at the same speed).

Requests that cannot be packed (pictures, several questions, more than 1,024 tokens together) still run as one
padded batch of the engine. With very different lengths that was slower than running them one by one (four texts of
65 to 1,218 tokens: 182 against 88 ms), and three short texts beside a 12,500-token one ran out of memory on the
RTX PRO 2000. So waiting requests run shortest first, and a request joins a batch only if it is short (up to 3,000
characters) or at most twice as long as the batch's first; one that has waited a second runs next whatever its
size.

### Only what the answer reads

A prefill-only request has no KV cache to fill and reads one hidden state, the answer slot's [3]. Two changes
follow:

- **The options' logits only.** The readout softmaxes over the options' tokens, so only their rows of the output
  embedding are projected, not the 128,000-token vocabulary.
- **The last two layers for the last tokens.** When the answer is the row's last token (a long text, a picture),
  the last layer, a convolution with a window of 7, runs on the last 8 tokens. The full-attention layer before it
  still projects every token's keys and values, but attends, gates, projects and runs its MLP for those 8 queries
  only. This is 8% of the linear layers' work and a sixth of the attention: in back-to-back runs 12,568 tokens went
  from 689 to 629 ms and 3,187 from 127 to 116, pictures 4% faster.

### A long input's MLP in halves

On the RTX PRO 2000, torch's rowwise FP8 matmul for the MLP's gate and up projections (K 2,048, N 15,360) runs at
about 105 TFLOPS up to some 11,000 rows and at 63–68 from 12,000. Torch picks the CUTLASS configuration from M and
N, and from M 4,096 and N 4,096 takes one with a cluster of 2 and a swizzle of 8; for this shape it falls off at
that size. The other matmuls stay at 100–111 TFLOPS at any length. Inside d1's MLP, 22 layers, by rows
(`bench/kernels.py` shapes, the SwiGLU and its FP8 quantization between the two matmuls):

| Rows | 8,192 | 11,264 | 12,288 | 13,047 | 16,384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate/up TFLOPS | 106 | 100 | 78 | 67 | 62 |

So an MLP input of more than 8,192 rows (all the batch's tokens) runs in two halves, each at 105 TFLOPS:
12,568 tokens 641 → 565 ms, shorter requests as before. Under torch.compile the row count is a guard, so the warm-up
sends a long text alone, in batches and beside a picture; that is four more compiles, 652 → 1,304 s from an empty
cache, which the background warm-up keeps off the start. The answers move in the last bits at every length (another
compile), the decisions as before: 27 flips on the borderline set against BF16, as 0.1.3.
[results/gpus/rtx-pro-2000-blackwell](../results/gpus/rtx-pro-2000-blackwell), runs `mlp-halves` and
`gate-up-apart`. The other GPUs are not measured for it and keep the MLP whole ([Settings by GPU](#settings-by-gpu)).

### Pictures

- Pictures in one batch go through the vision encoder one at a time. The compiled encoder compares the pictures'
  sizes with each other, so each pattern of equal sizes in a batch was another graph to compile; one at a time
  it always runs its one-picture graph, and each picture's features are the same.
- The model's placeholder check formatted a GPU count into its message before checking, which read the count back
  and made the CPU wait for the vision encoder mid-forward. The masks are now made without that read.
- `--fast-pictures`: the downscale to the pixel cap (PIL bicubic, single-threaded) runs in four bands on threads,
  each band resized from the whole picture through PIL's `box`; 17 against 5 ms at 1920×1080, a few values in
  millions one level apart. The processor's resize and normalization run on the GPU, so only the decoded picture
  crosses to it. 1920×1080 went from 188 to 154 ms.

### The server

A lone request starts at once, without a collection window; requests that arrive while the GPU is busy join the
next batch. Responses are written without Nagle's delay and without a log line each. The listen queue holds 256
connections (Python's default is 5), binding skips the host-name lookup, and a broken CUDA context ends the process,
so a supervisor starts it again instead of every later request failing. A JPEG taken turned is turned upright by its
EXIF orientation before the model sees it.

### A bug on the way: NaN in batches

In a batch of requests of different lengths, most answers were NaN. torchao's FP8 activation scale has no lower
bound, the convolution layers zero the padded positions, and an all-zero row got the scale 0 and the values 0/0.
The NaN in a padded value reached the real tokens through the sliding-window attention, where a masked
probability of 0 still multiplies it. Activation scales now have a lower bound of 1e-12, which no real row reaches.

## On other GPUs

The same tests on an RTX 4090 (Ada, sm_89), an A40 (Ampere, sm_86, so BF16) and an H100 (Hopper, sm_90), against the
checkpoint's own engine on each: [results/gpus.md](../results/gpus.md). What differs from GPU to GPU:

- **Fast accumulation in the FP8 matmuls.** On the RTX 4090, torch's rowwise FP8 matmul runs at 80 TFLOPS without
  it and at 275 with it (BF16: 161); on sm_120 it makes no difference. torchao turns it on by default, so the server
  runs at the fast rate; `bench/kernels.py` measured without it before 0.1.2.
- **Attention.** On the H100, cuDNN's attention takes 2.3 ms at 13k tokens against FlashAttention 2's 3.9 (on the
  RTX 4090 and the A40 the two are level). PyTorch would pick cuDNN for SDPA there, but this server turns cuDNN
  attention off at startup, as it was slower for the vision encoder on sm_120, so on an H100 it runs FlashAttention 2.
  Letting an H100 use cuDNN is untested.
- **Where a lone text's graph pays.** A graph saves the engine's kernel launches and costs its bucket's padding and
  the last two layers for every token. A faster GPU or a slower host CPU makes the launches weigh more. Lone texts by
  length (`bench/sweep.py`):
  - on the RTX 4090 and the A40, as on the RTX PRO 2000, graphs above 512 tokens gain nothing: 0 to 3% from 512 to
    1,023 tokens, and 2–7% slower above;
  - on the H100 they win at every length up to 4,096 (`--graph-max-tokens 4097` and buckets up to 4096): 30% from
    512 to 1,023 tokens, 18% above (517 tokens 7 → 5 ms, 1,015 tokens 9.5 → 7, 2,035 tokens 14 → 11). The server
    sets these on an H100 by default ([Settings by GPU](#settings-by-gpu)).

  Choosing this at startup from timings was tried and is not reliable yet: on the RTX 4090 it took graphs for
  1,100–2,500 tokens, where the sweep then measured them slower.
- **Batches of eight** (`--max-batch 8`): eight texts at once 20 → 17 ms on the RTX 4090 and 16.7 → 15.5 ms on the
  H100; no change on the A40, which is compute-bound.
- **The warm-up** is compilation, mostly on one CPU thread, so it follows the host: from an empty cache 401 s on the
  RTX 4090's Ryzen 9 7950X and 296 s on the A40's Xeon Gold 6342 (0.1.1: 946 and 522 s); 0.1.1 took 1,629 s on the
  H100's Xeon Platinum 8468.

On the FP8 GPUs the borderline set moves 27–37 decisions against BF16 on the same GPU, all where BF16 gives 0.42 to
0.57. For scale: BF16 on two GPUs differs by 3–4 decisions there, two kernel variants of the same FP8 server by 23–26,
and the same server sent the set four at once twice by 7, as different requests meet in a batch (alone it repeats
exactly). The largest change on a picture is on the H100: 0.13, one picture of a configuration with secrets from
0.40 to above 0.5.

## Against SGLang

d1's language model is LFM3, which SGLang serves (the build at commit 47361c5). On one RTX 4090 pod, SGLang ran
d1's language weights as `Lfm3ForCausalLM` with FP8 (`--quantization fp8`), one output token with the two option
tokens' logprobs, the lengths and bursts of `bench/speed.py` (`bench/sglang_speed.py`), against this server's
defaults. Client ms ([results/sglang-rtx-4090](../results/sglang-rtx-4090)):

| Tokens | This server | SGLang FP8 | SGLang BF16 |
| ---: | ---: | ---: | ---: |
| 54 | **4.7** | 36 | 29 |
| 411 | **10** | 36 | 30 |
| 829 | **18** | 36 | 33 |
| 1,609 | **29** | 40 | 47 |
| 3,187 | **52** | 57 | 80 |
| 6,309 | **106** | 108 | 153 |
| 12,568 | **225** | 239 | 317 |
| 8 texts at once | **26** | 85 | 71 |

SGLang turns its prefill CUDA graphs off for LFM3 ("some layers do not apply Standard GQA"), so every pass launches
its kernels from Python: 33 ms for 54 tokens in its own one-batch benchmark, without the HTTP server. On long texts
the matmuls dominate both. Pictures and several questions in one request it does not serve for d1.

## d1-Omni-2B

[d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) is d1-2B with an audio encoder: the same language model, the
same picture tower and the same engine files. The server runs it with two changes for its model class: its
placeholder masks come one kind a call, and its picture features come back as one tensor. A clip or a spoken
question comes as a 16-bit PCM WAV, decoded with Python's `wave` into the waveform d1 takes (it averages channels and
resamples to 16 kHz, 12.5 audio tokens a second); the waiting queue counts a second of audio as 63 characters of
text. The audio encoder is compiled as the checkpoint names it (`compiled_parts`), in BF16, and the warm-up sends
clips of 3 and 20 s alone, beside a text, beside a picture, two in a batch, and a spoken question. On the RTX PRO
2000, against its own engine (BF16, eager), the same protocol ([results/d1-omni-2b](../results/d1-omni-2b)), server
ms:

| Request | Its engine | This server |
| --- | ---: | ---: |
| Text, 54 tokens | 18 | **7** |
| Text, 1,609 tokens | 162 | **59** |
| Text, 12,568 tokens | 1,649 | **562** |
| 8 texts at once (client) | 96 | **35** |
| Picture, 1920×1080 | 336 | **153** |
| Clip, 3–5 s | 32 | **16** |
| Clip, 25–30 s | 58 | **31** |
| Text with the question spoken | 37.5 | **17** |

Clips run the engine's pass (no CUDA graph), so their gain is the compile's and FP8's, about 2×. The clips are 62
synthetic calls and voice notes, half with personal data, in English (six accents), German, French, Spanish, Italian
and Russian, 3–30 s, spoken by macOS's `say` (`bench/gen_audio.py`); both engines answer all 62 right, and the
200 texts with the question spoken all 200, as written.

From an empty compile cache it answered after 119 s and was warmed up after 574 s; no request compiled after, nor
after the audio warm-up when clips came one by one, four at once and as spoken questions.
Against its own engine the borderline set moves 43 decisions (d1-2B: 28), all where its engine gives 0.495 to
0.551; the 200 texts none, the long documents 3, the pictures 2; the 62 clips none, alone and four at once (mean
change 0.005), the 200 texts with the question spoken none.

## Jetson Orin Nano

A Jetson Orin Nano Super (Ampere, sm_87, 8 SMs; 8 GB that the CPU and the GPU share; JetPack 6, CUDA 12.6) with a
thermal camera's frames, asked where the aircraft is (`box`), one at a time. It needs its own image
([docker/Dockerfile.jetson](../docker/Dockerfile.jetson)): torch 2.11, torchvision and Triton for Jetson from the Jetson
AI Lab index, transformers 5.20 (later ones need Python 3.11, Jetson's torch is 3.10), cuDSS from PyPI without its
dependencies (its cuBLAS for aarch64 servers fails on a Jetson), JetPack's CUDA headers and ptxas for Triton, and one
compile thread (inductor's worker processes do not fit beside the model).

The memory was the work. The model in BF16 is 3.6 GB; at rest the system leaves the GPU about 5 GB. The server now
loads the weights straight to the GPU (a copy in host memory first needed both), drops the weight files from the page
cache before and after (the GPU's allocations do not reclaim it on a Jetson), fuses the projections without a
concatenated copy and returns each original's memory at once, and runs the BF16 picture check before fusing only when
it quantizes to FP8 (run there, it fragmented 0.7 GB). With it the server starts in BF16 with some 150 MB to spare.

Server ms (the checkpoint's own engine eager; this server with its defaults), and the boxes against the engine's:

| Request | Its engine | BF16 | INT8 |
| --- | ---: | ---: | ---: |
| Thermal frame, 640×512 (413 tokens) | 399 | **295** | **212** |
| Frame, 960×576 | 606 | **439** | **330** |
| Frame, 1280×720 | 888 | **633** | **507** |
| Crop, 384×384 | 233 | **170** | **129** |

(INT8 with the three changes below; BF16 before them.)

Where a 640×512 frame's 306 ms go (BF16): matmuls 226 ms, at about 9.8 TFLOPS, this GPU's BF16 rate; fused
element-wise 25, attention 10; the GPU waits on the CPU 35 ms (600 kernels). So the rest is the precision: Ampere's
INT8 tensor cores run these shapes 1.6–2.8× faster than BF16 (the MLP's gate/up only as two matmuls of 7,680), and
`--quant int8` takes the language model's linears to W8A8 (weights INT8 with a scale per output channel, inputs with a
scale per row, `torch._int_mm`), half the memory too. The picture tower stays BF16. With INT8 a frame's 236 ms go to
the INT8 matmuls 103 ms (about 11.6 TOPS), the picture tower's and projector's BF16 matmuls 53, element-wise (the
activations' quantization in it) 34, the GPU waiting 26: a CUDA graph of the picture path is what is left, some 10%.

Boxes, on 52 synthetic thermal crops with the true box and 90 frames of sample videos: BF16 moves an edge by 0.003 of
the picture at most, finds the same (28 of 39 with IoU ≥ 0.5, all 13 empty ones empty), and agrees on the frames but 2
whose presence is about even; INT8 moves an edge by 0.022 at most (IoU with the engine's box 0.974), finds the same 28,
and differs on one frame's presence. A frame of a size not compiled yet takes up to 5 minutes once.

Three changes then took a 640×512 frame from 230 to 212 ms in INT8, the boxes the same bits:

- **The last two layers for a box question's tail.** A box question's five answer slots (its presence and four
  edges) sit in the prompt's last 9 tokens, so the last two layers run for the last 16 (`TAIL_NEAR_END`: the
  convolution reads the 6 tokens before each slot), as an answer at the end does for 8. 230 → 223 ms.
- **The picture's way to the GPU.** A picture that needs no resizing (sides multiples of 32 within the pixel bounds,
  as 640×512) skips the processor's call: its bytes go to the GPU through the processor's own rescale-and-normalize
  and patchify, and its expanded markup, the same for every picture of its grid, is reused; the first picture of each
  size goes both ways and keeps the short one only if its pixel values are the same bits. 7.5 → 2.1 ms.
- **The prompt's tokens cached** (`tokenizer.encode` of a text seen before): the same question over frames of one
  size is the same text.

The GPU's clock and the memory's drop while the device idles: a frame sent a second after the last took 301 ms
against 211 back to back (0.2 s after: 248). `jetson_clocks`, which holds them at their maximum, is the device's
owner's choice (it draws more power idle). Where a back-to-back frame's 210 ms go now: 204 ms in the forward, of which
the GPU waits some 7; 4 ms prompt and picture.

Not in the server yet: [a recipe](orin-recipe.md) that takes the frame to 181 ms and a crop to 117 (inductor's matmul
templates on 8 SMs, the MLP's gate/up as one INT8 matmul, the vision tower in TensorRT, expandable segments).

## Settings by GPU

What differs from GPU to GPU is one table in the server, `GPU_DEFAULTS`, with a row for each GPU it was measured
on, matched by the GPU's exact name. Any other GPU takes the defaults, and a flag overrides any value. Nothing in it
changes an answer beyond the last bits.

| GPU | Lone texts in a graph up to | Graph buckets up to | MLP in halves above | Measured |
| --- | ---: | ---: | ---: | --- |
| RTX PRO 2000 Blackwell | 512 tokens | 1,024 | 8,192 rows | [results](../results/gpus/rtx-pro-2000-blackwell) |
| RTX 4090 | 512 tokens | 1,024 | never | [results](../results/gpus/rtx-4090) |
| A40 | 512 tokens | 1,024 | never | [results](../results/gpus/a40) |
| H100 80GB HBM3 | 4,096 tokens | 4,096 | never | [results](../results/gpus/h100-80gb-hbm3) |
| Any other | 512 tokens | 1,024 | never | |

The flags: `--graph-max-tokens`, `--graph-buckets`, `--mlp-halves-above`. `/health` names the row
(`gpu_defaults`). Strata keeps its settings by GPU the same way: rows measured on a card, matched by its name,
SM count, memory and compute capability, and unmeasured cards on the defaults [10].

## Tested and left off

| Change | Speed | Why it is off |
| --- | --- | --- |
| NVFP4 (FP4 values, FP8 scale per 16) for the MLP's weights and activations, with our own Triton quantizer (bit-exact with torchao) and the SwiGLU fused into it | 12,568 tokens 0.52–0.56 s | Moved borderline decisions three times as much as FP8: 84–96 flips, BF16 up to 0.67. A scale per row instead of per tensor barely helped (84 against 93–96). |
| FP8 attention: Q and K per token, V per channel, P × 448 to FP8, in our own Triton kernel | 17.7 vs 23.7 ms a layer at 12.6k tokens, about 7% of the request (estimated, not measured end to end) | Accurate on short texts; nothing for pictures, little below 5k tokens. |
| FP8 vision encoder | pictures 15% faster | Twice the probability change on pictures. |
| cuDNN attention (SDPA) | 24.5 vs 24.3 ms at 13k tokens | No faster than FlashAttention 2 on sm_120; slower for the vision encoder. |
| CUDA graphs for lone texts above 511 tokens | 829 tokens 38 vs 34 ms | The padding to a bucket costs more than the launches saved. |
| Programmatic dependent launch in inductor's kernels (`TORCHINDUCTOR_ENABLE_PDL`), as Strata, Basalt and Maya use it | RTX PRO 2000: the same speed, bursts of 2–4 slower (12.5 → 16.1 ms) | No gain on sm_120, and the answers were not the same bits (another compile); not measured on an H100. |
| Block-scaled FP8 (MXFP8 with every block scale 1, the same products), which Basalt found at full rate on an RTX 5090 where plain FP8 with FP32 accumulation runs at half | RTX PRO 2000: 5–13% slower than the FP8 matmul the server runs (sustained 96 against 100 TFLOPS) | Plain FP8 is not half-rate on this card, which is bound by its 70 W; a kernel of our own would gain nothing here. Untested on a GeForce RTX 5090. |
| The MLP's gate and up projections as two matmuls (N 7,680 each) instead of halves, on the RTX PRO 2000 | 12,568 tokens 641 → 603 ms; short texts 7 → 8 ms | Each runs at 104 TFLOPS at any length alone, but in the model the gain was half the halves' and short texts got slower. |
| Attention kernels for sm_120 published lately: a FlashAttention 4 fork, cuDNN's ahead-of-time kernel, b12x, BlackFlash | not measured | On the RTX PRO 2000 FlashAttention 2 does 57 TFLOPS, where a BF16 matmul sustains 40 at the card's 70 W; the FlashAttention 4 fork reports itself 4–10% slower than FlashAttention 2. |
| The picture tower's linears INT8 too, on the Jetson Orin Nano (`--vision-int8`, an experiment) | 640×512 frame 230 → 221 ms | 4%: the tower's matmuls are a small part of a frame; the boxes move a little more (IoU with the engine's 0.965 against 0.974). |
| Triton FP8 matmuls autotuned by inductor (`max-autotune`, Triton backend only) | — | Inductor offered no choice for the rowwise FP8 matmul here (`NoValidChoicesError`); not pursued, since torch's CUTLASS kernel already runs at 88–123 TFLOPS. |

NVFP4 and FP8 attention stay in `d1_serve_fast/experimental` behind their flags.

## How decisions are checked

Every change ran the same four sets (generators in `bench/`), scored for "does this text contain personal or
sensitive information that should not be shared with an external AI service?", against the unquantized BF16 model
run by this server with `--quant none`. The borderline set keeps the 1,050 of 1,200 candidates that an earlier build
(NVFP4 MLP) put between 0.1 and 0.9, so most of it sits where quantization can move a decision; the long set embeds those sentences in
600–6,000 tokens of ordinary text. A change was kept when its changes and flips stayed at
the previous server's level. Pictures move a little more than before (mean 0.011 against 0.008, largest 0.09
against 0.07), with no flip.

## Sources

1. Zhao et al., *Prepacking: A Simple Method for Fast Prefilling and Increased Throughput in Large Language Models*,
   PMLR 258. https://raw.githubusercontent.com/mlresearch/v258/main/assets/zhao25e/zhao25e.pdf
2. nano-vllm-prefillonly. https://github.com/86MaxCao/nano-vllm-prefillonly
3. Du et al., *PrefillOnly: An Inference Engine for Prefill-only Workloads in Large Language Model Applications*,
   SOSP 2025. https://arxiv.org/abs/2505.07203
4. Castro et al., *Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization*, ICLR 2026.
   https://arxiv.org/abs/2509.23202
5. Cook et al., *Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling*.
   https://arxiv.org/abs/2512.02010
6. Shah et al., *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*.
   https://arxiv.org/abs/2407.08608
7. Zhang et al., *SageAttention3: Microscaling FP4 Attention for Inference*. https://arxiv.org/abs/2505.11594
8. FlashAttention on the RTX 5090 (sm_120). https://gau-nernst.github.io/fa-5090
9. d1-fast-cuda, a CUDA engine for d1 with the same goal. https://github.com/Shannon-toppo/d1-fast-cuda
10. Strata, an inference engine: its warm-up on a thread (commit f3be9743) and its table of measured cards
    (commit 6a121e1e). https://github.com/Niko1221/Strata
