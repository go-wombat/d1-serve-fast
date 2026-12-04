"""d1-serve-fast: an HTTP server for LiquidAI d1-2B with the checkpoint's own API and decisions, faster on one
NVIDIA GPU.

- FP8 W8A8 language linears (torchao, a scale per row), the linears that read one input fused into one quantized
  matmul (q/k/v/gate, w1/w3): each input is quantized once.
- The language model and the vision tower compiled (d1's own `compile`), the short convolution as shifted sums
  inductor fuses.
- CUDA graphs for one-question text requests, alone or up to four packed into one row (`graphs.GraphPath`); the last
  two layers only for the last tokens when the answer is the last token.
- Pictures: every shape compiled at startup, prepared on threads and the GPU.
- GPU-specific batch collection window; responses written without Nagle's delay.

Request images are decoded in memory; no request payloads are saved or logged.
"""
import argparse
import base64
import binascii
import functools
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import heapq
import inspect
import itertools
import hashlib
import io
import json
from pathlib import Path
import os
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import socketserver

SHARED_INPUT = {"Lfm3Attention": ("q_proj", "k_proj", "v_proj", "gate_proj"), "Lfm3MLP": ("w1", "w3"),
                "Lfm3VlVisionAttention": ("q_proj", "k_proj", "v_proj"), "Lfm3VlMLP": ("w1", "w3")}
# picture sizes the warm-up sends: one per size class the vision tower and the language model compile for
WARM_PICTURES = ((512, 384), (1024, 768), (1920, 1080))
WARM_QUESTION = {"q": {"type": "noul", "instructions": "Does this text contain personally identifiable information?"}}
WARM_WORDS = ("project schedule budget review planning meeting agenda roadmap release feature customer feedback "
              "design testing deployment server network report summary analysis forecast revenue").split()


def warm_text(words: int) -> str:
    return " ".join(WARM_WORDS[i % len(WARM_WORDS)] for i in range(words)) + "."


RESIZE_THREADS = 4  # set from --cpu-threads
RESIZE_BANDS = None


def banded_cap_pixels(image, max_pixels: int):
    """d1's `media.cap_pixels` (at most `max_pixels`, bicubic) as bands resized on threads (`--cpu-threads`), each from
    the whole picture through PIL's `box`: 17 against 5 ms at 1920x1080 on four; a few values in millions differ by
    one level."""
    import math
    from PIL import Image
    image = image.convert('RGB') if hasattr(image, 'convert') else image
    w, h = image.size
    if w * h <= max_pixels:
        return image
    scale = math.sqrt(max_pixels / (w * h))
    ow, oh = max(1, int(w * scale)), max(1, int(h * scale))
    sy = h / oh
    bands = RESIZE_THREADS
    edges = [round(oh * i / bands) for i in range(bands + 1)]

    def band(i):
        y0, y1 = edges[i], edges[i + 1]
        return image.resize((ow, y1 - y0), Image.Resampling.BICUBIC, box=(0, y0 * sy, w, y1 * sy))

    out = Image.new(image.mode, (ow, oh))
    for i, part in enumerate(RESIZE_BANDS.map(band, range(bands))):
        out.paste(part, (0, edges[i]))
    return out


def warm_picture(width: int, height: int):
    from PIL import Image, ImageDraw
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    for y in range(10, height, 40):
        draw.text((10, y), warm_text(12), fill='black')
    return image


def warm_clip(seconds: float, rate: int = 16000) -> dict:
    """A clip for the warm-up: a rising tone with noise, as d1 takes a decoded clip."""
    import numpy as np
    t = np.arange(int(seconds * rate), dtype=np.float32) / rate
    wave_ = 0.3 * np.sin(2 * np.pi * (200 + 300 * t / seconds) * t) + 0.05 * np.random.default_rng(0).standard_normal(len(t))
    return {'type': 'audio', 'audio': wave_.astype(np.float32), 'sampling_rate': rate}


IMAGE_TYPES = ('image/jpeg', 'image/png', 'image/webp')
AUDIO_TYPES = ('audio/wav', 'audio/x-wav', 'audio/wave')


def media_bytes(item, kinds: tuple, what: str) -> bytes:
    """An embedded picture or clip as Liquid's API takes it: a data URL ("data:image/jpeg;base64,...") or
    {"content_type": "image/jpeg", "base64": "..."}; its bytes."""
    if isinstance(item, str) and item.startswith('data:') and ';base64,' in item:
        kind, data = item[5:].split(';base64,', 1)
    elif isinstance(item, dict) and isinstance(item.get('content_type'), str) and isinstance(item.get('base64'), str):
        kind, data = item['content_type'], item['base64']
    else:
        raise ValueError(f'{what} must be a base64 data URL or {{"content_type": ..., "base64": ...}}')
    if kind not in kinds:
        raise ValueError(f'{what}: {kind} is not supported, only {", ".join(kinds)}')
    try:
        return base64.b64decode(data, validate=True)
    except binascii.Error:
        raise ValueError(f'{what}: invalid base64') from None


def decode_wav(raw: bytes) -> dict:
    """A WAV's samples by channel as floats, and its rate, as d1 takes a clip (it averages the channels and resamples
    to 16 kHz): PCM of 8, 16, 24 or 32 bits, or float of 32 or 64 (Python's `wave` reads PCM only)."""
    import numpy as np
    if len(raw) < 12 or raw[:4] != b'RIFF' or raw[8:12] != b'WAVE':
        raise ValueError('Invalid WAV')
    fmt, data, at = None, None, 12
    while at + 8 <= len(raw):
        name, size = raw[at:at + 4], int.from_bytes(raw[at + 4:at + 8], 'little')
        body = raw[at + 8:at + 8 + size]
        if name == b'fmt ' and len(body) >= 16:
            fmt = body
        elif name == b'data':
            data = body
        at += 8 + size + size % 2
    if fmt is None or data is None:
        raise ValueError('Invalid WAV: no fmt or data chunk')
    code, channels, rate = (int.from_bytes(fmt[i:j], 'little') for i, j in ((0, 2), (2, 4), (4, 8)))
    bits = int.from_bytes(fmt[14:16], 'little')
    if code == 0xFFFE and len(fmt) >= 26:  # WAVE_FORMAT_EXTENSIBLE: the format code leads its subformat
        code = int.from_bytes(fmt[24:26], 'little')
    width = bits // 8
    if not channels or not rate or not width or len(data) < channels * width:
        raise ValueError('Invalid WAV: empty or malformed')
    data = data[:len(data) // (channels * width) * channels * width]
    if code == 3 and bits in (32, 64):
        wave_ = np.frombuffer(data, dtype=f'<f{width}').astype(np.float32)
    elif code == 1 and bits == 8:
        wave_ = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif code == 1 and bits == 24:
        b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        wave_ = ((b[:, 0] | b[:, 1] << 8 | b[:, 2] << 16) << 8 >> 8).astype(np.float32) / 2 ** 23
    elif code == 1 and bits in (16, 32):
        wave_ = np.frombuffer(data, dtype=f'<i{width}').astype(np.float32) / 2 ** (bits - 1)
    else:
        raise ValueError(f'WAV format {code} with {bits}-bit samples is not supported, only PCM or float')
    return {'type': 'audio', 'audio': wave_.reshape(-1, channels), 'sampling_rate': rate}


# Settings measured on each GPU (results/gpus.md), by the GPU's exact name; any other GPU takes DEFAULTS, and a flag
# overrides a value. None of them changes an answer.
#   graph_max_tokens: the longest lone text that replays a CUDA graph; graph_buckets: the graphs' lengths
#   mlp_halves_above: an MLP input of more rows (the batch's tokens) runs in two halves (`halve_long_mlps`); 0, never
SHORT_BUCKETS = '64,128,256,384,512,640,768,896,1024'
DEFAULTS = {'graph_max_tokens': 512, 'graph_buckets': SHORT_BUCKETS, 'mlp_halves_above': 0, 'batch_wait_ms': 0.0}
GPU_DEFAULTS = {
    # graphs above 512 tokens lose; the MLP's gate/up FP8 matmul drops from 105 to 63-68 TFLOPS from some 12,000
    # rows (torch's CUTLASS configuration for that shape): 12,568 tokens 641 -> 564 ms in halves
    'NVIDIA RTX PRO 2000 Blackwell': {
        **DEFAULTS, 'mlp_halves_above': 8192, 'batch_wait_ms': 0.5,
        'graph_buckets': ','.join(map(str, [*range(48, 513, 16), *range(544, 1025, 32)])),
    },
    # graphs above 512 tokens gain nothing (0 to 3%) or lose (2 to 7%)
    'NVIDIA GeForce RTX 4090': DEFAULTS,
    'NVIDIA A40': DEFAULTS,
    # the host CPU makes the engine's pass launch-bound: graphs win at every length up to 4,096 (18 to 30%)
    'NVIDIA H100 80GB HBM3': {**DEFAULTS, 'graph_max_tokens': 4097,
                              'graph_buckets': SHORT_BUCKETS + ',1280,1536,1792,2048,2560,3072,3584,4096'},
}


def choose_quant(requested: str, capability: tuple[int, int], rowwise_ok: bool) -> str:
    """The FP8 scaling this GPU can run: FP8 needs FP8 tensor cores (compute capability 8.9, Ada, or newer), else
    BF16; a scale per row needs torch's rowwise FP8 matmul for this GPU, else a scale per tensor. INT8, asked for,
    needs INT8 tensor cores (8.0, Ampere)."""
    if requested == 'int8':
        return 'int8' if capability >= (8, 0) else 'none'
    if requested == 'none' or capability < (8, 9):
        return 'none'
    if requested == 'row' and not rowwise_ok:
        return 'tensor'
    return requested


def fp8_rowwise_works(torch) -> bool:
    """Whether torch's FP8 matmul with a scale per row runs on this GPU."""
    try:
        a = torch.ones(16, 32, device='cuda').to(torch.float8_e4m3fn)
        b = torch.ones(16, 32, device='cuda').to(torch.float8_e4m3fn)
        torch._scaled_mm(a, b.t(), torch.ones(16, 1, device='cuda'), torch.ones(1, 16, device='cuda'),
                         out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        return True
    except RuntimeError:
        return False


def main(text_experiment=None, text_loader=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=text_experiment is None)
    parser.add_argument('--quant', choices=['none', 'tensor', 'row', 'int8'], default='row')
    parser.add_argument('--fp4', choices=['none', 'mlp', 'all'], default='none')  # NVFP4 W4A4 for these linears
    parser.add_argument('--fp8-attention', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--vision-fp8', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--vision-int8', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--fast-pictures', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--fuse', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--compile', choices=['none', 'default', 'autotune'], default='default')
    parser.add_argument('--freezing', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--shifted-conv', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--graphs', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--mlp-halves-above', type=int, help='an MLP input of more rows runs in two halves, 0 never; '
                                                             'by GPU')
    parser.add_argument('--graph-max-tokens', type=int, help='longest lone text that replays a graph; by GPU')
    parser.add_argument('--adaptive-batching', action='store_true',
                        help='RTX PRO 2000 only: collect for 0, 0.5 or 1 ms from dequeue based on recent concurrency')
    parser.add_argument('--batch-wait-ms', type=float, help='maximum batch collection time in milliseconds; by GPU')
    parser.add_argument('--max-batch', type=int, default=4, help='requests answered in one pass, at most')
    parser.add_argument('--graph-buckets', help='token lengths of the CUDA graphs; packed requests use any, a lone '
                                                 'text those below --graph-max-tokens; by GPU')
    parser.add_argument('--cpu-threads', type=int, default=4, help="PyTorch's CPU threads and picture resize threads")
    parser.add_argument('--warm', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    import torch
    try:  # FP8 and NVFP4 need torchao; BF16 does not (the Jetson image has none)
        import torchao
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow, PerTensor, quantize_
    except ImportError:
        torchao = None
    from PIL import Image, ImageOps

    torch.set_num_threads(args.cpu_threads)
    global RESIZE_THREADS, RESIZE_BANDS
    RESIZE_THREADS = max(1, args.cpu_threads)
    RESIZE_BANDS = ThreadPoolExecutor(RESIZE_THREADS, thread_name_prefix='d1-resize')
    capability = torch.cuda.get_device_capability()
    if capability < (8, 0):
        raise SystemExit('d1-serve-fast needs an NVIDIA GPU of the Ampere generation or newer (FlashAttention 2)')
    if args.fp4 != 'none' and capability < (10, 0):
        raise SystemExit('--fp4 needs NVFP4 tensor cores (Blackwell)')
    if (args.fp8_attention or args.vision_fp8) and capability < (8, 9):
        raise SystemExit('--fp8-attention and --vision-fp8 need FP8 tensor cores (Ada or newer)')
    quant = choose_quant(args.quant, capability, args.quant == 'row' and capability >= (8, 9) and fp8_rowwise_works(torch))
    if torchao is None and (quant in ('row', 'tensor') or args.fp4 != 'none' or args.vision_fp8):
        raise SystemExit('FP8 and NVFP4 need torchao, which is not installed: pip install torchao, or --quant none')
    if quant != args.quant:
        print(f"--quant {args.quant} is not available on this GPU (compute capability {capability[0]}.{capability[1]}): "
              f"--quant {quant}", flush=True)
        args.quant = quant
    precision = {'none': 'BF16', 'int8': 'INT8'}.get(args.quant, 'FP8')
    gpu_name = torch.cuda.get_device_name()
    for key, value in GPU_DEFAULTS.get(gpu_name, DEFAULTS).items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    # Every shape a request can bring is compiled during the warm-up, never during a request (a runtime compile
    # held a batch for 44 s): no size tied to another by an accidental equality (duck sizing tied the batch size
    # to a two-element plan tensor), and room for every warmed graph before dynamo would fall back to eager.
    import torch._dynamo
    import torch.fx.experimental._config
    torch.fx.experimental._config.use_duck_shape = False
    torch._dynamo.config.recompile_limit = 64
    torch.backends.cuda.enable_cudnn_sdp(False)
    from transformers import AutoModel
    # straight to the GPU where accelerate is there (transformers needs it for that): a copy in host memory first needs
    # twice the weights where the CPU and the GPU share one memory (3.6 + 3.6 GB did not fit an 8 GB Orin Nano)
    import importlib.util
    straight = {'device_map': 'cuda'} if importlib.util.find_spec('accelerate') else {}
    drop_file_cache(args.checkpoint)
    if text_loader is None:
        model = AutoModel.from_pretrained(str(args.checkpoint), trust_remote_code=True, dtype=torch.bfloat16,
                                          attn_implementation='sdpa', **straight).eval().to('cuda')
    else:
        if args.quant != 'row' or not args.fuse or args.fp4 != 'none':
            raise ValueError('The Rust CUDA loader uses fused rowwise FP8 weights')
        model = text_loader(args.checkpoint)
    drop_file_cache(args.checkpoint)
    model.fuse_projections = lambda: None  # fused below, as linears torchao quantizes
    _ = model.engine  # its lazy initialization calls model.to(), outside inference_mode
    cache_encode(model.engine.tokenizer)
    package = type(model).__module__.rsplit('.', 1)[0]

    def image_question(state, questions, images):
        return model.system_one(state, questions, media=images)

    color = {'color': {'type': 'choice', 'instructions': 'What color is the image?',
                       'criteria': {'blue': 'Blue', 'red': 'Red'}}}
    if text_loader is None and args.quant in ('row', 'tensor'):  # the unquantized answer, to compare with the FP8 model's below (BF16 and INT8
        # check there alone: run here, before fusing, it fragmented the memory of an 8 GB Jetson by 0.7 GB, and fusing
        # ran out)
        print('BF16 image sanity:', json.dumps(image_question(None, color, [Image.new('RGB', (256, 256), 'blue')])['answers']),
              flush=True)
    backbone = model.model.language_model

    if args.fuse and text_loader is None:
        torch.cuda.empty_cache()  # the sanity check's blocks back first: on an 8 GB Jetson the fusing ran out of memory
        fuse_linears(torch, backbone)
    linears = [(name, module) for name, module in backbone.named_modules() if isinstance(module, torch.nn.Linear)]

    def eligible(module, name):
        return (isinstance(module, torch.nn.Linear) and name.split('.')[-1] not in ('lm_head', 'readout')
                and module.in_features % 16 == 0 and module.out_features % 16 == 0)

    eligible_names = {name for name, module in linears if eligible(module, name)}
    def fp4(module, name):
        return eligible(module, name) and (args.fp4 == 'all' or (args.fp4 == 'mlp' and '.feed_forward.' in name))

    fp4_names = {name for name, module in linears if fp4(module, name)}
    if args.quant == 'int8':
        int8_linears(torch, backbone, eligible_names)
    elif args.quant != 'none' and text_loader is None:
        if fp4_names:  # NVFP4 (FP4 values, an FP8 scale for each 16), weights and activations; FP8 elsewhere
            from .experimental.fp4 import NVFP4Linear
            modules = dict(backbone.named_modules())
            for name in fp4_names:
                owner_name, attr = name.rsplit('.', 1)
                owner, old = modules[owner_name], modules[name]
                new = NVFP4Linear(old)
                setattr(owner, attr, new)
                for part in owner.children():  # a fused group's parts call the new linear
                    if type(part).__name__ == 'Part' and part.group[0] is old:
                        part.group[0] = new
                del old
            torch.cuda.empty_cache()
        # an activation row of zeros (a padded position, which the convolution layers zero) needs a scale above
        # zero: torchao's default has no lower bound, so such a row quantized to 0/0 = NaN, and the NaN in a padded
        # value reached the real tokens through the sliding-window attention (0 * NaN): batches of different lengths
        # answered NaN. No real activation row has its largest value below 1e-12, so their scales are unchanged.
        quantize_(backbone, Float8DynamicActivationFloat8WeightConfig(
            activation_dtype=torch.float8_e4m3fn, weight_dtype=torch.float8_e4m3fn,
            granularity=PerRow() if args.quant == 'row' else PerTensor(), activation_value_lb=1e-12),
            filter_fn=eligible)
        modules = dict(backbone.named_modules())
        for name in eligible_names:
            module = modules[name]
            if name in fp4_names:
                if type(module).__name__ != 'NVFP4Linear':
                    raise RuntimeError(f'NVFP4 conversion failed at {name}')
            elif type(module.weight).__name__ != 'Float8Tensor':
                raise RuntimeError(f'FP8 conversion failed at {name}')
        for m in backbone.modules():  # the parts must call the quantized module, not a replaced original
            if type(m).__name__ == 'Part' and not (type(m.group[0]).__name__ == 'NVFP4Linear'
                                                   or type(m.group[0].weight).__name__ == 'Float8Tensor'):
                raise RuntimeError('A fused projection is not quantized')
        if fp4_names:  # the MLP's SwiGLU inside the kernel that quantizes w2's input
            from .experimental.fp4 import NVFP4Linear, nvfp4_mlp_forward
            fused_mlps = 0
            for m in backbone.modules():
                if (type(m).__name__ == 'Lfm3MLP' and isinstance(m.w2, NVFP4Linear)
                        and type(m.w1).__name__ == 'Part' and isinstance(m.w1.group[0], NVFP4Linear)):
                    m.forward = types.MethodType(nvfp4_mlp_forward, m)
                    fused_mlps += 1
            if fused_mlps != backbone.config.num_hidden_layers:
                raise RuntimeError(f'NVFP4 MLP path on {fused_mlps} layers')
    vision_linears = 0
    if args.vision_int8:  # experiment: the vision tower's linears (not its patchifier) fused and W8A8 INT8, as --quant int8
        tower = model.model.vision_tower
        fuse_linears(torch, tower)
        names = [n for n, m in tower.named_modules() if isinstance(m, torch.nn.Linear) and n != 'patchifier'
                 and m.in_features % 16 == 0 and m.out_features % 16 == 0]
        int8_linears(torch, tower, names)
        vision_linears = len(names)
    if args.vision_fp8:  # the vision tower's linears (not its patchifier) fused and FP8 per row, as the language's
        tower = model.model.vision_tower
        fuse_linears(torch, tower)

        def vision_eligible(module, name):
            return (isinstance(module, torch.nn.Linear) and name != 'patchifier'
                    and module.in_features % 16 == 0 and module.out_features % 16 == 0)

        vision_linears = sum(vision_eligible(m, n) for n, m in tower.named_modules())
        quantize_(tower, Float8DynamicActivationFloat8WeightConfig(
            activation_dtype=torch.float8_e4m3fn, weight_dtype=torch.float8_e4m3fn, granularity=PerRow(),
            activation_value_lb=1e-12), filter_fn=vision_eligible)
        torch.cuda.empty_cache()
    if text_loader is None:
        print(f'{precision} image sanity:', json.dumps(image_question(None, color, [Image.new('RGB', (256, 256), 'blue')])['answers']),
              flush=True)

    if args.fp8_attention:
        # a lone unpadded request's full-attention layers (plain bidirectional SDPA in d1) in FP8 (d1_attn)
        from .experimental.fp8_attention import quantized_attention
        attention = sys.modules[package + '.attention']
        attend = attention.Sees.attend

        def fp8_attend(self, q, k, v, scale, window=None):
            if window is None and attention._fused(q) and q.device in self._calls and self._calls[q.device] is None:
                return quantized_attention(q, k, v, scale)
            return attend(self, q, k, v, scale, window)

        attention.Sees.attend = fp8_attend
    # The compiled vision tower compares the pictures' sizes with each other, and torch.compile makes a graph for
    # every pattern of equal sizes in a batch (23 for up to 4 pictures; each compiled at its first request, 16-36 s):
    # pictures go through the tower one at a time instead, always its one-picture graph. The tower reads each
    # picture on its own (attention within a picture, per-token layers), so the features are the batch's.
    vl = model.model
    batched_features = vl.get_image_features

    def get_image_features(pixel_values, image_grid_thw, **kwargs):
        if image_grid_thw.shape[0] == 1:
            return batched_features(pixel_values, image_grid_thw, **kwargs)
        sizes = image_grid_thw.prod(-1).tolist()
        outs = [batched_features(pv, grid[None], **kwargs) for pv, grid in zip(pixel_values.split(sizes), image_grid_thw)]
        if isinstance(outs[0], torch.Tensor):  # d1-Omni-2B: the projected features themselves
            return torch.cat(outs)
        joined = outs[0]
        joined.last_hidden_state = torch.cat([o.last_hidden_state for o in outs])
        joined.pooler_output = tuple(f for o in outs for f in o.pooler_output)
        return joined

    vl.get_image_features = get_image_features

    # The picture placeholders' masks without the model's sanity check, whose message is an f-string formatting a
    # GPU count: built before the check runs, it read the count back (`.item()`) and made the CPU wait for the vision
    # encoder mid-forward on every picture, so the language model's kernels were queued only after it, the GPU idle
    # meanwhile. The masks are the same.
    placeholder_mask = vl.get_placeholder_mask

    def get_placeholder_mask(input_ids, inputs_embeds, image_features=None, video_features=None):
        if input_ids is None:
            return placeholder_mask(input_ids, inputs_embeds, image_features, video_features)
        return tuple((input_ids == token).unsqueeze(-1).to(inputs_embeds.device)
                     for token in (vl.config.image_token_id, vl.config.video_token_id))

    if 'token_id' in inspect.signature(placeholder_mask).parameters:  # d1-Omni-2B: one kind of placeholder a call
        def get_placeholder_mask(input_ids, inputs_embeds, token_id, num_features):
            if input_ids is None:
                return placeholder_mask(input_ids, inputs_embeds, token_id, num_features)
            return (input_ids == token_id).unsqueeze(-1).to(inputs_embeds.device)

    vl.get_placeholder_mask = get_placeholder_mask
    if args.fast_pictures:
        # d1's picture cap (one bicubic downscale with PIL, single-threaded) in four bands on threads, each band
        # resized from the whole picture (PIL's `box`), and the processor's resize, rescale and normalization on
        # the GPU: only the decoded picture crosses to the GPU, as bytes rather than float32 patches
        media = sys.modules[package + '.media']
        media.cap_pixels = banded_cap_pixels
        processor = model.engine.media.processor.image_processor
        preprocess = processor.preprocess
        processor.preprocess = lambda images, *a, **kw: preprocess(images, *a, **{'device': 'cuda', **kw})
        install_fast_picture_encode(torch, model.engine.media, sys.modules[package + '.image_processing_lfm3_vl'])
    if args.shifted_conv:
        # under torch.compile the short convolution is d1's `depthwise`; as shifted sums inductor fuses it with
        # the gates around it (eager inference keeps d1's Triton kernel)
        depthwise = sys.modules[package + '.depthwise']
        sys.modules[package + '.lfm3'].depthwise = lambda padded, weight: depthwise.shifted_sum(padded, weight)
    if args.mlp_halves_above:
        halve_long_mlps(torch, backbone, args.mlp_halves_above)
    if args.compile != 'none':
        if not args.freezing:
            model.compile_options = None
        model.engine.compile('max-autotune-no-cudagraphs' if args.compile == 'autotune' else None)

    graphs = None
    if args.graphs:
        from .graphs import GraphPath
        buckets = sorted(int(b) for b in args.graph_buckets.split(','))
        graphs = GraphPath(model, torch, buckets=buckets, lone_max=args.graph_max_tokens, max_rows=args.max_batch,
                           compile=args.compile != 'none')
        graphs.install()

    if text_experiment is not None:
        if graphs is None:
            raise ValueError('The text experiment requires CUDA graphs')
        return text_experiment(model, graphs, args.checkpoint / 'model.safetensors')

    has_audio = hasattr(model.model, 'audio_encoder')  # d1-Omni-2B

    def prepare_d1_request(request):
        media = []
        for item in request.get('images', []):
            raw = media_bytes(item, IMAGE_TYPES, 'An image')
            with Image.open(io.BytesIO(raw)) as image:
                if image.getexif().get(0x0112, 1) != 1:  # a photo taken turned: upright, as it is seen
                    image = ImageOps.exif_transpose(image)
                media.append(image.convert('RGB'))
        clips = request.get('audio', [])
        spoken = [name for name, q in request['questions'].items()
                  if isinstance(q, dict) and isinstance(q.get('instructions'), dict)]
        if (clips or spoken) and not has_audio:
            raise ValueError('Audio input is not available for this model')
        if not isinstance(clips, list) or len(clips) > 1:
            raise ValueError('Expected one audio clip at most')
        media += [decode_wav(media_bytes(item, AUDIO_TYPES, 'Audio')) for item in clips]
        questions = dict(request['questions'])
        for name in spoken:  # a spoken question (beyond Liquid's API): its instructions {"type": "audio", "audio": clip}
            if questions[name]['instructions'].get('type') != 'audio':
                raise ValueError('Spoken instructions must be {"type": "audio", "audio": <a clip as in "audio">}')
            clip = media_bytes(questions[name]['instructions'].get('audio'), AUDIO_TYPES, 'Spoken instructions')
            questions[name] = {**questions[name], 'instructions': decode_wav(clip)}
        return request.get('state'), questions, media

    def warm_steps():
        """Every kind of request once, so that none compiles when it arrives (a compile during a request held a batch
        for 44 s). The batch worker runs them after the start, one at a time while no request waits; a request of a
        kind not yet warmed compiles it, and its step then finds it done."""
        steps = []

        def one(state, media=None):
            steps.append(lambda: model.system_one(state, WARM_QUESTION, media=media))

        def batch(requests):
            steps.append(lambda: model.system_one_batch(requests))

        for words in (5, 60, 150, 300, 600, 1200, 2500, 5000):
            one(warm_text(words))
        # batches take other paths than one request: padded rows (different lengths) attend through d1's varlen
        # plan, unpadded ones (equal lengths) without it; both, short and long, at every batch size
        for size in range(2, args.max_batch + 1):
            for words in (20, 400, 1500):
                batch([(warm_text(words + 37 * i), WARM_QUESTION) for i in range(size)])
                batch([(warm_text(words), WARM_QUESTION)] * size)
        pictures = [warm_picture(w, h) for w, h in WARM_PICTURES]
        if has_audio:  # clips: alone at two lengths, beside a text, by a picture, two in a batch; a spoken question
            clips = [warm_clip(3), warm_clip(20)]
            for clip in clips:
                one(None, [clip])
            one(warm_text(60), [clips[0]])
            batch([(warm_text(60), WARM_QUESTION, [clips[0]]), (None, WARM_QUESTION, [clips[1]])])
            batch([(None, WARM_QUESTION, [clips[0]])] * 2)
            batch([(None, WARM_QUESTION, [pictures[0]]), (None, WARM_QUESTION, [clips[0]])])
            steps.append(lambda: model.system_one(warm_text(60), {'q': {'type': 'noul', 'instructions': clips[0]}}))
        if args.mlp_halves_above:  # the MLP's halves are a branch of their own: a long text alone, in batches, by a
            words = args.mlp_halves_above * 11 // 10  # picture (about 1.05 tokens a word)
            one(warm_text(words))
            if args.max_batch > 1:
                each = words // args.max_batch + 200
                batch([(warm_text(each + 37 * i), WARM_QUESTION) for i in range(args.max_batch)])
                batch([(warm_text(each), WARM_QUESTION)] * args.max_batch)
                batch([(warm_text(words), WARM_QUESTION, []), (None, WARM_QUESTION, [pictures[0]])])
        # pictures compile the vision tower and the language model's picture path: one alone at each size class,
        # then beside a text and beside another picture
        for picture in pictures:
            one(None, [picture])
        for picture in pictures:
            batch([(None, WARM_QUESTION, [picture]), (warm_text(60), WARM_QUESTION, [])])
            batch([(warm_text(400), WARM_QUESTION, []), (None, WARM_QUESTION, [picture])])
        # the vision tower compiles for each number of pictures a batch holds (1 to --max-batch), and takes another
        # branch when they all have one size
        for count in range(2, args.max_batch + 1):
            batch([(None, WARM_QUESTION, [pictures[i % len(pictures)]]) for i in range(count)])
            batch([(None, WARM_QUESTION, [pictures[1]])] * count)
        batch([(None, WARM_QUESTION, [p]) for p in pictures[:args.max_batch - 1]] + [(warm_text(60), WARM_QUESTION, [])])
        return steps

    # Before the port opens: the CUDA graphs, so short texts, most requests, run at full speed from the first, and the
    # startup check below. The rest of the warm-up follows in the background (`warm_steps`).
    started = time.perf_counter()
    if args.warm and graphs is not None:
        with torch.inference_mode():
            graphs.capture_all()

    # Verify actual FP8 GEMM in this model, rather than relying on a dtype label.
    probe = {'state': 'The sky is blue.', 'questions': {'check': {'type': 'choice',
             'instructions': 'What color is the sky in the statement?', 'criteria': {'blue': 'Blue', 'red': 'Red'}}}}
    with torch.inference_mode():
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as trace:
            response = model.system_one(probe['state'], probe['questions'])
        torch.cuda.synchronize()
    fp8_ops = {event.key: event.count for event in trace.key_averages()
               if 'scaled_mm' in event.key or 'f8f8' in event.key or 'fp8' in event.key.lower()}
    if args.quant in ('row', 'tensor') and not fp8_ops and not (graphs is not None and graphs.replays):
        raise RuntimeError('No real FP8 GEMM was observed in the model')
    if response['answers']['check']['choice'] != 'blue':
        raise RuntimeError(f'{precision} startup decision check failed')
    gc.collect()
    torch.cuda.empty_cache()
    steps = warm_steps() if args.warm else []
    warmed = [0]  # steps done
    recipe = ('bf16' if args.quant == 'none' else
              f"int8-w8a8-perrow{'-fused' if args.fuse else ''}-language" if args.quant == 'int8' else
              f"torchao-fp8-e4m3fn-w8a8-{'perrow' if args.quant == 'row' else 'pertensor'}"
              f"{'-fused' if args.fuse else ''}{'' if args.fp4 == 'none' else '-nvfp4-' + args.fp4 + '-rowscale'}"
              f"{'-fp8attn' if args.fp8_attention else ''}{'-visionfp8' if args.vision_fp8 else ''}-language-v2")
    report = {
        'recipe': recipe, 'weight_dtype': {'none': 'bfloat16', 'int8': 'int8'}.get(args.quant, 'float8_e4m3fn'),
        'activation_dtype': {'none': 'bfloat16', 'int8': 'int8'}.get(args.quant, 'float8_e4m3fn'),
        'scaling': {'none': None, 'row': 'per-row', 'tensor': 'per-tensor', 'int8': 'per-row'}[args.quant],
        'quantized_scope': 'language-model Linear layers',
        'linear_layers': len(linears), 'fp8_linear_layers': len(eligible_names) if args.quant != 'none' else 0,
        'nvfp4_linear_layers': len(fp4_names) if args.quant != 'none' else 0, 'vision_fp8_linear_layers': vision_linears, 'fp8_attention': args.fp8_attention, 'fast_pictures': args.fast_pictures, 'fused_projections': args.fuse, 'compiled': args.compile, 'cuda_graphs': graphs is not None,
        'graph_max_tokens': args.graph_max_tokens if graphs is not None else None,
        'graph_buckets': graphs.buckets if graphs is not None else None, 'max_batch': args.max_batch,
        'mlp_halves_above': args.mlp_halves_above, 'gpu_defaults': gpu_name if gpu_name in GPU_DEFAULTS else 'other GPU',
        'compute_capability': f'{capability[0]}.{capability[1]}',
        'verified_fp8_ops': fp8_ops, 'torch': torch.__version__, 'torchao': torchao.__version__ if torchao else None,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'native_max_pixels': model.engine.max_pixels, 'checkpoint': 'LiquidAI/d1-2B',
    }
    print(json.dumps({'model': 'd1', 'precision': precision, 'quantization': report}), flush=True)
    # Waiting requests run shortest first, so a short text does not wait behind several long ones; one that has
    # waited a second runs next whatever its size. A request joins a batch if it is short (texts up to 3,000
    # characters pack into one graph) or at most twice as long as the batch's first: rows of very different lengths
    # padded together took longer than one by one, and three short texts padded to a 12,500-token one ran out of
    # memory on a 16 GB card.
    waiting, arrived, order = [], threading.Condition(), itertools.count()
    batch_wait = args.batch_wait_ms / 1000

    def size(inputs):  # in characters of text: a picture as 8,000, a clip (12.5 tokens a second) as 63 a second
        state, _, media = inputs
        clips = [m for m in media if isinstance(m, dict)]
        return (len(state if isinstance(state, str) else json.dumps(state)) + 8000 * (len(media) - len(clips))
                + sum(63 * len(m['audio']) // m['sampling_rate'] for m in clips))

    def take(timeout=None, longest=None):
        with arrived:
            if not arrived.wait_for(lambda: waiting, timeout):
                return None
            if longest is None:
                oldest = min(waiting, key=lambda job: job[1])
                job = oldest if time.monotonic() - oldest[1] > 1 else waiting[0]
            elif waiting[0][0] <= longest:
                job = waiting[0]
            else:
                return None
            waiting.remove(job)
            heapq.heapify(waiting)
            return job

    def timed_inference(inference, request):
        with torch.inference_mode():
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = inference(request)
            torch.cuda.synchronize()
        return result, round((time.perf_counter() - start) * 1000)

    def complete_batch(batch):
        inputs = [request for _, request, _ in batch]
        try:
            answers, runtime_ms = timed_inference(model.system_one_batch, inputs)
            if len(answers) != len(batch):
                raise RuntimeError('Wrong number of batch answers')
        except Exception as exc:
            try:
                torch.cuda.synchronize()
            except Exception:  # the CUDA context is broken: every later request would fail
                print('The GPU failed:', type(exc).__name__, '- exiting so the server can be started again', flush=True)
                os._exit(1)
            if len(batch) == 1:
                batch[0][2].set_exception(exc.with_traceback(None))
                return
            out_of_memory = isinstance(exc, torch.cuda.OutOfMemoryError)
            print('Batch inference error:', type(exc).__name__, flush=True)
        else:
            for (_, _, future), answer in zip(batch, answers, strict=True):
                future.set_result((answer, runtime_ms, len(batch)))
            return

        if out_of_memory:
            torch.cuda.empty_cache()
        # A bad question or a batch too large for VRAM should not fail other requests.
        for job in batch:
            complete_batch([job])

    def warm_step():
        try:
            with torch.inference_mode():
                steps[warmed[0]]()
        except Exception as exc:  # a request of that kind compiles it instead
            print('Warm-up step failed:', type(exc).__name__, flush=True)
        warmed[0] += 1
        if warmed[0] == len(steps):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            print(f'Warm-up: {time.perf_counter() - started:.1f} s', flush=True)

    from collections import deque
    recent = deque([1], maxlen=6)
    active = 0
    adaptive = args.adaptive_batching and gpu_name == "NVIDIA RTX PRO 2000 Blackwell" and args.max_batch == 4

    def batch_worker():
        while True:
            if warmed[0] < len(steps):
                with arrived:
                    idle = not waiting
                if idle:
                    warm_step()
                    continue
            first = take()
            batch = [first]
            deadline = first[1] + batch_wait
            if adaptive:
                with arrived:
                    peak = max(recent)
                # When another request arrived during inference, its original deadline
                # may have expired. Give the previous client time to submit its next one.
                wait = 0.0 if peak == 1 or peak > 4 else 0.0005 if peak == 2 else 0.001
                deadline = time.monotonic() + wait
            while len(batch) < args.max_batch:
                # what is already waiting joins at once; with a wait, what arrives before the deadline
                job = take(max(0.0, deadline - time.monotonic()), longest=max(2 * first[0], 3000))
                if job is None:
                    break
                batch.append(job)
            complete_batch([(arrival, inputs, future) for _, arrival, _, inputs, future in batch])

    def submit_d1_request(request):
        inputs = prepare_d1_request(request)
        nonlocal active
        future = Future()
        with arrived:
            if adaptive:
                active += 1
                recent.append(active)
            heapq.heappush(waiting, (size(inputs), time.monotonic(), next(order), inputs, future))
            arrived.notify()
        if not adaptive:
            return future.result()
        try:
            return future.result()
        finally:
            with arrived:
                active -= 1

    threading.Thread(target=batch_worker, name='d1-batch', daemon=True).start()
    wait_label = 'adaptive, up to 1 ms after dequeue' if adaptive else f'up to {args.batch_wait_ms:g} ms to collect'
    print(f'd1 batching: up to {args.max_batch} requests, {wait_label}', flush=True)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        disable_nagle_algorithm = True  # the headers and the body are separate writes

        def log_request(self, code='-', size='-'):  # no line on stderr for every request
            pass

        def respond(self, status, data, batch_size=None):
            payload = json.dumps(data).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            if batch_size is not None:
                self.send_header('X-D1-Batch-Size', str(batch_size))
            if self.close_connection:
                self.send_header('Connection', 'close')
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if 'Transfer-Encoding' in self.headers or self.headers.get('Content-Length', '0') != '0':
                self.close_connection = True
            if self.path == '/health':  # warming: the warm-up's later steps still run (a request may compile)
                self.respond(200, {'status': 'ok' if warmed[0] == len(steps) else 'warming',
                                   'warm_up_steps': f'{warmed[0]}/{len(steps)}', 'model': 'd1', 'precision': precision,
                                   'quantization': report})
            else:
                self.respond(404, {'error': 'Not found'})

        def do_POST(self):
            if self.path not in ('/v1/systemone', '/decisions/v1/systemone'):  # this server's, Liquid's API's
                self.close_connection = True
                self.respond(404, {'error': 'Not found'})
                return
            consumed_body = False
            try:
                lengths = self.headers.get_all('Content-Length', [])
                if 'Transfer-Encoding' in self.headers or len(lengths) != 1:
                    raise ValueError('Expected one Content-Length and no Transfer-Encoding')
                size = int(lengths[0])
                if not 0 < size <= 43_000_000:
                    raise ValueError('Request too large')
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError('Incomplete request body')
                consumed_body = True
                request = json.loads(body)
                if not isinstance(request, dict) or not isinstance(request.get('questions'), dict):
                    raise ValueError('Invalid decision request')
                images = request.get('images', [])
                if not isinstance(images, list) or len(images) > 1:
                    raise ValueError('Expected one image at most')
                response, runtime_ms, batch_size = submit_d1_request(request)
                response.update(runtime_ms=runtime_ms, precision=precision, quantization_recipe=recipe)
                self.respond(200, response, batch_size)
            except ValueError as exc:
                if not consumed_body:
                    self.close_connection = True
                self.respond(400, {'error': str(exc)})
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self.respond(503, {'error': 'Not enough GPU memory for this request.'})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                print('Inference error:', type(exc).__name__, flush=True)
                self.respond(502, {'error': 'Inference failed: ' + type(exc).__name__})

    class Server(ThreadingHTTPServer):
        request_queue_size = 256  # a burst of clients is not refused (the default is 5)

        def server_bind(self):  # without HTTPServer's host-name lookup, which can stall a start
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = self.server_address[:2]

    server = Server((args.host, args.port), Handler)
    print(f'Ready: d1 {precision} on {args.host}:{args.port} after {time.perf_counter() - started:.1f} s; '
          f'{len(steps)} warm-up steps follow', flush=True)
    server.serve_forever()


def cache_encode(tokenizer) -> None:
    """The tokenizer's `encode` of a text it has seen: a prompt repeats (the same question over a camera's frames of
    one size, whose markup is the same), and its tokens took some 3 ms of a frame on a Jetson Orin."""
    encode = tokenizer.encode

    @functools.lru_cache(maxsize=1024)
    def cached(text, add_special_tokens):
        return tuple(encode(text, add_special_tokens=add_special_tokens))

    def encode_cached(text, *args, add_special_tokens=True, **kwargs):
        if args or kwargs or not isinstance(text, str):
            return encode(text, *args, add_special_tokens=add_special_tokens, **kwargs)
        return list(cached(text, add_special_tokens))

    tokenizer.encode = encode_cached


def install_fast_picture_encode(torch, reader, processing) -> None:
    """A picture that needs no resizing (its sides multiples of the processor's 32 and its pixels within bounds, as a
    camera's 640x512 frame) skips the processor's call: its bytes go to the GPU and through the processor's own
    rescale-and-normalize and patchify, and its expanded markup, the same for every picture of its grid, is reused. On
    a Jetson Orin the processor's call took 7.5 ms of a frame. The first picture of each size goes both ways, and the
    short way is kept for that size only if its pixel values are the same bits."""
    import numpy as np

    original = reader._encode
    ip = reader.processor.image_processor
    factor = ip.patch_size * ip.merge_size
    bounds = {k: ip.size[k] if isinstance(ip.size, dict) else getattr(ip.size, k) for k in ('shortest_edge', 'longest_edge')}
    markup = {}  # (width, height) -> the expanded markup and the processor's outputs but the pixels', or None

    def pixels(image):
        x = torch.from_numpy(np.asarray(image)).permute(2, 0, 1)[None].to('cuda')
        x = ip.rescale_and_normalize(x, ip.do_rescale, ip.rescale_factor, ip.do_normalize, ip.image_mean, ip.image_std)
        patches, grid_h, grid_w = ip.patchify(x, patch_size=ip.patch_size, merge_size=ip.merge_size,
                                              temporal_patch_size=ip.temporal_patch_size)
        return patches[0], torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)

    def encode(item):
        if item.type != 'image':
            return original(item)
        image = reader._decoded(item)
        if image.mode != 'RGB':
            return original(item)
        w, h = image.size
        if processing.smart_resize(h, w, factor=factor, min_pixels=bounds['shortest_edge'],
                                   max_pixels=bounds['longest_edge']) != (h, w):
            return original(item)
        if (w, h) not in markup:
            text, out = original(item)
            mine, grid = pixels(image)
            same = (torch.equal(mine, out['pixel_values'].to(mine.device))
                    and torch.equal(grid, out['image_grid_thw'].cpu()))
            markup[(w, h)] = (text, {k: v for k, v in out.items() if k not in ('pixel_values', 'image_grid_thw')},
                              out['pixel_values'].dtype, out['pixel_values'].device) if same else None
            return text, out
        if markup[(w, h)] is None:
            return original(item)
        text, rest, dtype, device = markup[(w, h)]
        values, grid = pixels(image)
        return text, {**rest, 'pixel_values': values.to(device=device, dtype=dtype), 'image_grid_thw': grid}

    reader._encode = encode


def int8_linears(torch, backbone, names) -> None:
    """W8A8 INT8 for a GPU without FP8 (Ampere, such as a Jetson Orin), asked for with --quant int8: each named linear's
    weights INT8 with a scale per output channel, its input INT8 with a scale per row, multiplied on the INT8 tensor
    cores (torch._int_mm, INT32 sums), at half the weights' memory. An output wider than 8,192 (the MLP's gate/up)
    is two matmuls, faster on an Orin; an input of 16 rows or fewer is padded, as torch._int_mm needs more."""
    modules = dict(backbone.named_modules())
    for name in names:
        lin = modules[name]
        w = lin.weight.detach()
        scale = torch.empty(w.shape[0], 1, device=w.device, dtype=torch.float32)
        q = torch.empty(w.shape, device=w.device, dtype=torch.int8)
        for i in range(0, w.shape[0], 2048):  # in row blocks: a float32 copy of a whole weight is memory a Jetson lacks
            block = w[i:i + 2048].float()
            scale[i:i + 2048] = block.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
            q[i:i + 2048] = (block / scale[i:i + 2048]).round().clamp(-127, 127).to(torch.int8)
        half = w.shape[0] // 2 if w.shape[0] > 8192 else w.shape[0]
        lin.int8_parts = [q[:half], q[half:]] if half < w.shape[0] else [q]
        lin.int8_scale = scale.t().contiguous()
        lin.weight = None
        lin.forward = types.MethodType(int8_forward, lin)
        del w, q
        torch.cuda.empty_cache()


def int8_forward(self, x):
    import torch
    shape = x.shape
    x = x.reshape(-1, shape[-1])
    rows = x.shape[0]
    if rows <= 16:
        x = torch.nn.functional.pad(x, (0, 0, 0, 32 - rows))
    scale = x.abs().amax(-1, keepdim=True).float().clamp(min=1e-12) / 127  # a row of zeros keeps a scale above zero
    q = (x.float() / scale).round().clamp(-127, 127).to(torch.int8)
    y = torch.cat([torch._int_mm(q, part.t()) for part in self.int8_parts], dim=1) if len(self.int8_parts) > 1 \
        else torch._int_mm(q, self.int8_parts[0].t())
    y = (y.float() * scale * self.int8_scale).to(torch.bfloat16)
    return y[:rows].reshape(*shape[:-1], -1)


def drop_file_cache(checkpoint: Path) -> None:
    """The checkpoint's weight files out of the page cache, before and after they are read. Where the CPU and the GPU
    share one memory (a Jetson), the GPU's allocations do not reclaim it: a second start right after a first, the
    3.6 GB file still cached, ran out of memory loading the model on an 8 GB Orin Nano."""
    for path in Path(checkpoint).glob('*.safetensors'):
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except (OSError, AttributeError):  # not Linux, or not readable: nothing to drop
            pass


def halve_long_mlps(torch, backbone, above: int) -> None:
    """Each language-model MLP takes an input of more than `above` rows as two halves. On the RTX PRO 2000 torch's
    rowwise FP8 matmul for the gate/up projection (N 15,360) runs at about 105 TFLOPS up to some 11,000 rows and at
    63 to 68 from 12,000 (another CUTLASS configuration); a half's runs at 105. Under torch.compile the row count is a
    guard, so the warm-up sends inputs above it."""
    for m in backbone.modules():
        if type(m).__name__ != 'Lfm3MLP':
            continue

        def forward(x, whole=m.forward):
            rows = x.numel() // x.shape[-1]
            if rows <= above:
                return whole(x)
            flat = x.reshape(rows, x.shape[-1])
            return torch.cat([whole(flat[:rows // 2]), whole(flat[rows // 2:])]).reshape(*x.shape[:-1], -1)

        m.forward = forward


def fuse_linears(torch, backbone) -> None:
    """Each module's linears on one input (`SHARED_INPUT`) as one `nn.Linear`, called by the first and split: torchao
    quantizes it as one weight, so the input is quantized once. The original linears are freed."""
    nn = torch.nn

    class Part(nn.Module):
        """One projection of a fused group: the first computes the group's matmul, the last drops the parts."""

        def __init__(self, fused, index, sizes):
            super().__init__()
            self.group, self.index, self.sizes, self.last = [fused], index, sizes, index == len(sizes) - 1

        def forward(self, x):
            fused = self.group[0]
            if self.index == 0:
                fused.parts = fused(x).split(self.sizes, dim=-1)
            out = fused.parts[self.index]
            if self.last:
                fused.parts = None
            return out

    for m in list(backbone.modules()):
        names = SHARED_INPUT.get(type(m).__name__)
        if not names:
            continue
        linears = [getattr(m, n) for n in names]
        if not all(type(lin) is nn.Linear and lin.bias is None for lin in linears):
            continue
        sizes = [lin.out_features for lin in linears]
        w = linears[0].weight
        fused = nn.Linear(linears[0].in_features, sum(sizes), bias=False, device=w.device, dtype=w.dtype)
        with torch.no_grad():  # part by part, without a concatenated copy beside the fused weight
            for lin, start in zip(linears, itertools.accumulate([0, *sizes])):
                fused.weight[start:start + lin.out_features].copy_(lin.weight)
        fused.requires_grad_(False)
        m.fused_linear = fused
        for i, n in enumerate(names):
            setattr(m, n, Part(fused, i, sizes))
        del linears, w  # the originals' memory back to the device at once: on a Jetson the next fused weight needs it
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
