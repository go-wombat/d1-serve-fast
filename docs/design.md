# Design notes

What d1-serve-fast changes in the checkpoint's engine, why, and what was measured. All numbers are from an NVIDIA
RTX PRO 2000 Blackwell (sm_120, 16 GB, 288 GB/s, 70 W) with PyTorch 2.14, torchao 0.17 and Triton 3.8; see
[results/benchmark.md](../results/benchmark.md) for the full tables.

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
graph, 64 ms without).

Requests that cannot be packed (pictures, several questions, more than 1,024 tokens together) still run as one
padded batch of the engine. With very different lengths that is slower than running them one by one (four texts of
65 to 1,218 tokens: 182 against 88 ms), so splitting such batches is an open improvement.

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
next batch. Responses are written without Nagle's delay.

### A bug on the way: NaN in batches

In a batch of requests of different lengths, most answers were NaN. torchao's FP8 activation scale has no lower
bound, the convolution layers zero the padded positions, and an all-zero row got the scale 0 and the values 0/0.
The NaN in a padded value reached the real tokens through the sliding-window attention, where a masked
probability of 0 still multiplies it. Activation scales now have a lower bound of 1e-12, which no real row reaches.

## Tested and left off

| Change | Speed | Why it is off |
| --- | --- | --- |
| NVFP4 (FP4 values, FP8 scale per 16) for the MLP's weights and activations, with our own Triton quantizer (bit-exact with torchao) and the SwiGLU fused into it | 12,568 tokens 0.52–0.56 s | Moved borderline decisions three times as much as FP8: 84–96 flips, BF16 up to 0.67. A scale per row instead of per tensor barely helped (84 against 93–96). |
| FP8 attention: Q and K per token, V per channel, P × 448 to FP8, in our own Triton kernel | 17.7 vs 23.7 ms a layer at 12.6k tokens, about 7% of the request (estimated, not measured end to end) | Accurate on short texts; nothing for pictures, little below 5k tokens. |
| FP8 vision encoder | pictures 15% faster | Twice the probability change on pictures. |
| cuDNN attention (SDPA) | 24.5 vs 24.3 ms at 13k tokens | No faster than FlashAttention 2 on sm_120; slower for the vision encoder. |
| CUDA graphs for lone texts above 511 tokens | 829 tokens 38 vs 34 ms | The padding to a bucket costs more than the launches saved. |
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
