"""Desktop d1 FP8 projections. PyTorch owns graph temporaries, Rust launches CUDA."""

import ctypes as c
from functools import cache
from pathlib import Path
from types import MethodType

import torch


@cache
def library():
    lib = c.CDLL(str(Path(__file__).parent / "target/release/libd1_rows.so"))
    p, i = c.c_void_p, c.c_int
    lib.quantize_rows.argtypes = [i, p, p, c.c_float, p, p, p]
    lib.project.argtypes = [i, i, i, p, p, p, p, p, p, c.c_size_t, p]
    return lib


def scales(x):
    # CUTLASS can load scales for the whole final tile.
    return x.new_empty(((x.shape[0] + 127) // 128 * 128,), dtype=torch.float32)


def outputs(x, gain, eps):
    return x.new_empty(x.shape, dtype=torch.float8_e4m3fn), scales(x)


@torch.library.custom_op("d1_native::rows", mutates_args=(), device_types="cuda")
def rows(
    x: torch.Tensor, gain: torch.Tensor | None, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        x.ndim != 2
        or x.shape[1] != 2048
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        raise ValueError("Expected contiguous BF16 rows of width 2048")
    if gain is not None and (
        gain.shape != (2048,)
        or gain.dtype != x.dtype
        or gain.device != x.device
        or not gain.is_contiguous()
    ):
        raise ValueError("Invalid RMSNorm gain")
    q, s = outputs(x, gain, eps)
    status = library().quantize_rows(
        len(x),
        x.data_ptr(),
        None if gain is None else gain.data_ptr(),
        eps,
        q.data_ptr(),
        s.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"CUDA row conversion failed ({status})")
    return q, s


rows.register_fake(outputs)


def result(x, w, xs, ws):
    return x.new_empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op("d1_native::mm", mutates_args=(), device_types="cuda")
def mm(
    x: torch.Tensor, w: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor
) -> torch.Tensor:
    m, k = x.shape
    n, kw = w.shape
    if (
        kw != k
        or k % 16
        or n % 16
        or x.dtype != torch.float8_e4m3fn
        or w.dtype != x.dtype
        or xs.dtype != torch.float32
        or ws.dtype != torch.float32
        or xs.numel() < (m + 127) // 128 * 128
        or ws.numel() < n
        or any(t.device != x.device or not t.is_contiguous() for t in (x, w, xs, ws))
    ):
        raise ValueError("Invalid d1 FP8 projection layout")
    y = result(x, w, xs, ws)
    scratch = x.new_empty(1 << 20, dtype=torch.uint8)
    status = library().project(
        m,
        n,
        k,
        x.data_ptr(),
        w.data_ptr(),
        xs.data_ptr(),
        ws.data_ptr(),
        y.data_ptr(),
        scratch.data_ptr(),
        scratch.numel(),
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"CUTLASS projection failed ({status})")
    return y


mm.register_fake(result)


def project(linear, x):
    norm = linear.input_norm
    q, s = rows(
        x.reshape(-1, 2048).contiguous(),
        None if norm is None else norm.weight,
        0.0 if norm is None else norm.variance_epsilon,
    )
    w = linear.weight
    return mm(q, w.qdata, s, w.scale).view(*x.shape[:-1], linear.out_features)


def enable(lm):
    library()
    for layer in lm.layers:
        if layer.is_attention_layer:
            first, last = layer.self_attn.fused_linear, layer.self_attn.o_proj
        else:
            first, last = layer.conv.in_proj, layer.conv.out_proj
        # Move each input norm into its only consumer. Post-residual norms stay intact.
        first.input_norm = layer.operator_norm
        layer.operator_norm = torch.nn.Identity()
        mlp = layer.feed_forward.fused_linear
        mlp.input_norm = layer.ffn_norm
        layer.ffn_norm = torch.nn.Identity()
        last.input_norm = None
        for linear in (first, last, mlp):
            linear.forward = MethodType(project, linear)
