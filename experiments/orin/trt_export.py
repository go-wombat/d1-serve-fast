"""TensorRT feasibility, step 1: d1-2B's vision tower with its projector for one 640x512 frame, and one language layer
of each kind (conv, full attention, sliding attention) over a frame prompt's 413 tokens, exported to ONNX in float32
with a reference input and output each (OUT/NAME.onnx, OUT/NAME.in.npy, OUT/NAME.out.npy).
python3 trt_export.py CHECKPOINT FRAME.jpg OUT_DIR"""
import os
import sys

import numpy as np
import torch
import transformers
from PIL import Image

ckpt, frame, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
TOKENS = 413


def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """The same attention as matmuls and a softmax, which the ONNX exporter takes with grouped heads."""
    b, hk, n, d = k.shape
    if hk != q.shape[1]:
        k, v = (t[:, :, None].expand(b, hk, q.shape[1] // hk, n, d).reshape(b, q.shape[1], n, d) for t in (k, v))
    s = (q @ k.transpose(-1, -2)) * (scale if scale is not None else d ** -0.5)
    if attn_mask is not None:
        s = s.masked_fill(~attn_mask, -30000.0) if attn_mask.dtype == torch.bool else s + attn_mask
    return s.softmax(-1) @ v


torch.nn.functional.scaled_dot_product_attention = sdpa
torch.manual_seed(0)
model = transformers.AutoModel.from_pretrained(ckpt, trust_remote_code=True, dtype=torch.bfloat16,
                                               attn_implementation="eager").eval()
named = dict(model.named_modules())
vision = next(m for m in named.values() if hasattr(m, "patchifier"))
projector = next(m for n, m in named.items() if n.endswith("multi_modal_projector"))
lm = next(m for m in named.values() if hasattr(m, "layers") and len(m.layers) == 24)
types = lm.config.layer_types
print("modules:", type(vision).__name__, type(projector).__name__, type(lm).__name__, flush=True)


HALF = bool(os.environ.get("HALF"))  # float16 weights and activations, the model's own float32 casts kept


def export(name, module, x):
    module = (module.half() if HALF else module.float()).eval()
    x = x.half() if HALF else x
    with torch.no_grad():
        y = module(x)
        torch.onnx.export(module, (x,), f"{out}/{name}.onnx", input_names=["x"], output_names=["y"],
                          opset_version=18, dynamo=False, do_constant_folding=True)
    np.save(f"{out}/{name}.in.npy", x.float().numpy())
    np.save(f"{out}/{name}.out.npy", y.float().numpy())
    print(name, tuple(x.shape), "->", tuple(y.shape), flush=True)


processor = transformers.AutoProcessor.from_pretrained(ckpt, trust_remote_code=True)
pictures = processor.image_processor(images=[Image.open(frame).convert("RGB")], return_tensors="pt")
grid = pictures["image_grid_thw"]
print("grid", grid.tolist(), "pixel values", tuple(pictures["pixel_values"].shape), flush=True)


class Vision(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vision, self.projector = vision, projector

    def forward(self, pixels):
        return self.projector(self.vision(pixels, grid_thw=grid).last_hidden_state)


export(os.environ.get("VISION_NAME", "vision"), Vision(), pictures["pixel_values"].float())
if os.environ.get("VISION_NAME"):  # the vision tower only, for another picture size
    sys.exit(0)

positions = torch.arange(TOKENS)[None]
h = torch.randn(1, TOKENS, lm.config.hidden_size)
causal = torch.full((TOKENS, TOKENS), -30000.0).triu(1)
window = causal + torch.full((TOKENS, TOKENS), -30000.0).tril(-lm.config.sliding_window)


class Layer(torch.nn.Module):
    def __init__(self, index):
        super().__init__()
        self.layer, kind = lm.layers[index], types[index]
        self.mask = None if kind == "conv" else (causal if kind == "full_attention" else window)[None, None]
        cos, sin = lm.rotary_emb(h, positions, kind) if kind != "conv" else (torch.zeros(1), torch.zeros(1))
        self.register_buffer("cos", cos.float())
        self.register_buffer("sin", sin.float())

    def forward(self, x):
        return self.layer(x, position_embeddings=(self.cos, self.sin), attention_mask=self.mask)


for kind in ("conv", "full_attention", "sliding_attention"):
    export(kind, Layer(types.index(kind)), h)
