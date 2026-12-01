"""NVFP4 linears for d1 (experimental, off by default): FP4 (e2m1) values with an FP8 (e4m3) scale for each 16 along
the reduction dimension and a scale per row (token) over both, on Blackwell's block-scaled FP4 tensor cores
(`torch._scaled_mm`). Weights keep torchao's per-tensor scale.

The activations are quantized by `nvfp4_quantize_rows`, one Triton kernel that holds a whole row in registers and
writes the packed values, the scales already in the swizzled layout the GEMM reads, and the row's scale, which
multiplies that row of the GEMM's output: the input is read once.
For the MLP it also computes the SwiGLU of the first GEMM's output on the way in (`nvfp4_mlp_forward`): that output
is read once, and the SwiGLU result never goes to memory in BF16.

Numerics follow torchao's `nvfp4_quantize` with the row's scale in place of the tensor's: block scale
amax / 6 / row scale rounded to e4m3, values times (1 / row scale) / block scale, clamped to +-6 and rounded to
nearest even on the e2m1 grid, two values a byte, the first in the low nibble. The row scale is the row's
amax / (448 * 6), so the block scales use e4m3's whole range in every row.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

F4_MAX = 6.0
F8_MAX = 448.0
E4M3_TINY = torch.finfo(torch.float8_e4m3fn).tiny


@triton.jit
def _rows(pid, M, col_blocks, BLOCK_M: tl.constexpr):
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    r = rows % 128
    swizzled_row = (rows // 128).to(tl.int64) * col_blocks * 512 + (r % 32) * 16 + (r // 32) * 4
    return rows, rows.to(tl.int64), rows < M, swizzled_row


@triton.jit
def _quantize_rows(x_ptr, factor_ptr, data_ptr, scale_ptr, rs_ptr, M, K, stride_m, col_blocks,
                        SWIGLU: tl.constexpr, BLOCK_M: tl.constexpr, KP2: tl.constexpr, E4M3_TINY: tl.constexpr):
    """BLOCK_M whole rows in registers (KP2: K rounded up to a power of two, the rest masked): read once, their
    amax, scales and values in one pass."""
    rows, rows64, real, swizzled_row = _rows(tl.program_id(0), M, col_blocks, BLOCK_M)
    cols = tl.arange(0, KP2)
    ok = real[:, None] & (cols < K)[None, :]
    at = x_ptr + rows64[:, None] * stride_m + cols[None, :]
    if SWIGLU:
        factor = tl.load(factor_ptr + rows, mask=real, other=0.0)
        a = tl.load(at, mask=ok, other=0.0).to(tl.float32) * factor[:, None]
        b = tl.load(at + K, mask=ok, other=0.0).to(tl.float32) * factor[:, None]
        v = (a * tl.sigmoid(a) * b).to(tl.bfloat16).to(tl.float32)
    else:
        v = tl.load(at, mask=ok, other=0.0).to(tl.float32)
    # torchao's `nvfp4_quantize` bit for bit: a division by a constant as PyTorch does it (times the reciprocal),
    # a division by a tensor IEEE-rounded (Triton's `/` is approximate)
    rs = tl.maximum(tl.max(tl.abs(v), axis=1) * (1.0 / (448.0 * 6.0)), 1e-12)
    tl.store(rs_ptr + rows, rs, mask=real)
    groups = tl.reshape(v, (BLOCK_M, KP2 // 16, 16))
    scale = tl.minimum(tl.maximum(tl.div_rn(tl.max(tl.abs(groups), axis=2) * (1.0 / 6.0), rs[:, None]),
                                  E4M3_TINY), 448.0)
    scale8 = scale.to(tl.float8e4nv)
    q = groups * tl.div_rn(tl.div_rn(1.0, rs)[:, None], scale8.to(tl.float32))[:, :, None]
    q = tl.reshape(q, (BLOCK_M, KP2))
    a = tl.minimum(tl.abs(q), 6.0)
    # round to nearest even on 0, 0.5, 1, 1.5, 2, 3, 4, 6 (codes 0-7): ties go to the even code
    code = ((a > 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a > 1.25).to(tl.int32)
            + (a >= 1.75).to(tl.int32) + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32)
            + (a > 5.0).to(tl.int32))
    code = code | tl.where(q < 0, 8, 0)
    lo, hi = tl.split(tl.reshape(code, (BLOCK_M, KP2 // 2, 2)))
    half = tl.arange(0, KP2 // 2)
    tl.store(data_ptr + rows64[:, None] * (K // 2) + half[None, :], (lo | (hi << 4)).to(tl.uint8),
             mask=real[:, None] & (half < K // 2)[None, :])
    # swizzled scales: tile (row block, 4-scale column block) is 512 bytes; row r, scale column c of the tile
    # sits at (r % 32) * 16 + (r // 32) * 4 + c. Rows past M (up to the next 128) get zero scales.
    j = tl.arange(0, KP2 // 16)
    at_s = swizzled_row[:, None] + (j // 4)[None, :] * 512 + (j % 4)[None, :]
    tl.store(scale_ptr + at_s, tl.where(real[:, None], scale8.to(tl.uint8, bitcast=True), 0),
             mask=(j < K // 16)[None, :])


@torch.library.custom_op("d1::nvfp4_quantize_rows", mutates_args=())
def nvfp4_quantize_rows(x: torch.Tensor, factor: torch.Tensor | None, swiglu: bool
                        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(M, K) bfloat16, or (M, 2K) with `swiglu` (silu(first half * factor) * second half * factor quantized) ->
    packed values (M, K / 2) uint8, swizzled scales (ceil(M / 128) * 32, K / 64 * 16) uint8, row scales (M,) fp32."""
    m, k = x.shape
    if swiglu:
        k //= 2
    data = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty((triton.cdiv(m, 128) * 32, k // 64 * 16), dtype=torch.uint8, device=x.device)
    rs = torch.empty((m,), dtype=torch.float32, device=x.device)
    launch_rows(x, factor if swiglu else rs, data, scales, rs, m, k, swiglu)
    return data, scales, rs


# one row a program, 8 warps: on the RTX PRO 2000 Blackwell within 10% of the DRAM floor from 1,000 rows up, and
# faster than two-pass or split-K variants at every size from 16 to 12,568 rows (fp4_rows_bench.py)
BLOCK_M, WARPS = 1, 8


def launch_rows(x, factor, data, scales, rs, m, k, swiglu, block_m=BLOCK_M, warps=WARPS):
    _quantize_rows[(triton.cdiv(m, 128) * 128 // block_m,)](x, factor, data, scales, rs, m, k, x.stride(0), k // 64,
                                                           swiglu, block_m, triton.next_power_of_2(k), E4M3_TINY,
                                                           num_warps=warps)


@nvfp4_quantize_rows.register_fake
def _(x, factor, swiglu):
    m, k = x.shape
    if swiglu:
        k //= 2
    return (x.new_empty((m, k // 2), dtype=torch.uint8),
            x.new_empty((triton.cdiv(m, 128) * 32, k // 64 * 16), dtype=torch.uint8),
            x.new_empty((m,), dtype=torch.float32))


def per_tensor_scale(x: torch.Tensor) -> torch.Tensor:
    """torchao's per-tensor scale (the weights'): amax / (448 * 6), so the block scales use e4m3's whole range."""
    return (x.abs().amax().float() / (F8_MAX * F4_MAX)).clamp(min=1e-12).reshape(1)


class NVFP4Linear(torch.nn.Module):
    """A bias-free linear in NVFP4, weights and activations."""

    def __init__(self, linear: torch.nn.Linear):
        super().__init__()
        from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

        assert linear.bias is None and linear.in_features % 256 == 0 and linear.out_features % 16 == 0
        w = linear.weight.detach()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        pts = per_tensor_scale(w)
        q = NVFP4Tensor.to_nvfp4(w.contiguous(), per_tensor_scale=pts, is_swizzled_scales=True)
        self.register_buffer("w_data", q.qdata.contiguous())  # (N, K / 2)
        self.register_buffer("w_scale", q.scale.contiguous().view(torch.uint8))  # swizzled
        self.register_buffer("w_pts", pts)

    def mm(self, data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        """The GEMM on quantized activations, before the row and weight scales."""
        return torch._scaled_mm(data.view(torch.float4_e2m1fn_x2), self.w_data.t().view(torch.float4_e2m1fn_x2),
                                scales.view(torch.float8_e4m3fn), self.w_scale.view(torch.float8_e4m3fn),
                                out_dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        data, scales, rs = nvfp4_quantize_rows(x.reshape(-1, shape[-1]).contiguous(), None, False)
        y = self.mm(data, scales).float() * (rs * self.w_pts)[:, None]
        return y.to(x.dtype).view(*shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, nvfp4"


def nvfp4_mlp_forward(mlp: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """LFM3's MLP, w2(silu(w1(x)) * w3(x)), over the fused w1/w3 and w2 as `NVFP4Linear`s: the SwiGLU is computed
    by the kernel that quantizes w2's input, reading the first GEMM's output once."""
    w13, w2 = mlp.w1.group[0], mlp.w2
    shape = x.shape
    data, scales, rs = nvfp4_quantize_rows(x.reshape(-1, shape[-1]).contiguous(), None, False)
    data, scales, rs = nvfp4_quantize_rows(w13.mm(data, scales), rs * w13.w_pts, True)
    y = w2.mm(data, scales).float() * (rs * w2.w_pts)[:, None]
    return y.to(x.dtype).view(*shape[:-1], w2.out_features)
