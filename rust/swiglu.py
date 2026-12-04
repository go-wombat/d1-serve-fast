"""Single-pass desktop d1 SwiGLU and rowwise FP8 conversion."""

from functools import cache
from pathlib import Path
from types import MethodType

import torch


@cache
def kernel():
    return torch.cuda._compile_kernel(
        Path(__file__).with_suffix(".cu").read_text(), "swiglu"
    )


def outputs(x):
    return (
        x.new_empty((x.shape[0], 7680), dtype=torch.float8_e4m3fn),
        x.new_empty((x.shape[0], 1), dtype=torch.float32),
    )


@torch.library.custom_op("d1_native::swiglu", mutates_args=(), device_types="cuda")
def quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[1] != 15360
        or not x.is_contiguous()
    ):
        raise ValueError("Expected contiguous d1 BF16 gate/up rows")
    q, scale = outputs(x)
    kernel()(grid=(x.shape[0], 1, 1), block=(256, 1, 1), args=[x, q, scale])
    return q, scale


quantize.register_fake(outputs)


def forward(self, x):
    gate_up = self.fused_linear(x)
    q, scale = quantize(gate_up.reshape(-1, 15360))
    w = self.w2.weight
    y = torch._scaled_mm(
        q,
        w.qdata.t(),
        scale,
        w.scale.t(),
        out_dtype=x.dtype,
        use_fast_accum=w.mm_config.use_fast_accum,
    )
    return y.view_as(x)


def enable(lm):
    kernel()
    for layer in lm.layers:
        mlp = layer.feed_forward
        mlp.forward = MethodType(forward, mlp)
