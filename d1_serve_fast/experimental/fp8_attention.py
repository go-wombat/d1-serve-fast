"""FP8 attention for d1's full-attention layers (experimental, off by default): a lone unpadded request, where d1's
`Sees.attend` calls plain bidirectional SDPA over the whole sequence (16 query heads, 4 key/value heads, head size 128).

Q and K are e4m3 with a scale per token and head (their amax over the head size / 448), V e4m3 with a scale per head
and channel (its amax over the tokens / 448), stored channel-major so both matmuls read their operands K-major. One
Triton kernel, flash-style: Q K^T on FP8 tensor cores times the two scales, the online softmax in fp32, P times 448
to e4m3, P V on FP8 tensor cores, the output divided by the softmax sum and 448 and times V's channel scale.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _attention(Q, SQ, K, SK, VT, SV, O, L, H: tl.constexpr, HKV: tl.constexpr, qk_scale,
               s_qb, s_qh, s_qm, s_kb, s_kh, s_kn, s_vb, s_vh, s_vd, s_ob, s_om, s_oh,
               QK8: tl.constexpr, PV8: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
               D: tl.constexpr):
    """Queries BLOCK_M of one (batch, head) over every key. Q (B, H, L, D), K (B, HKV, L, D), VT (B, HKV, D, L), each
    with its head size (or L for VT) contiguous; SQ (B, H, L) and SK (B, HKV, L) fp32; SV (B, HKV, D) fp32; O (B, L, H, D)."""
    start_m = tl.program_id(0)
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    hk = h // (H // HKV)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    q_ok = offs_m < L
    q = tl.load(Q + b * s_qb + h * s_qh + offs_m[:, None] * s_qm + offs_d[None, :], mask=q_ok[:, None], other=0.0)
    if QK8:
        row = tl.load(SQ + (b * H + h) * L + offs_m, mask=q_ok, other=0.0) * qk_scale
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    k_base = K + b * s_kb + hk * s_kh
    v_base = VT + b * s_vb + hk * s_vh
    for start_n in range(0, L, BLOCK_N):
        n = start_n + offs_n
        n_ok = n < L
        k = tl.load(k_base + n[:, None] * s_kn + offs_d[None, :], mask=n_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k))
        if QK8:
            col = tl.load(SK + (b * HKV + hk) * L + n, mask=n_ok, other=0.0)
            s = s * row[:, None] * col[None, :]
        else:
            s = s * qk_scale
        s = tl.where(n_ok[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        vt = tl.load(v_base + offs_d[:, None] * s_vd + n[None, :], mask=n_ok[None, :], other=0.0)
        if PV8:
            acc = tl.dot((p * 448.0).to(tl.float8e4nv), tl.trans(vt), acc)
        else:
            acc = tl.dot(p.to(tl.bfloat16), tl.trans(vt), acc)
        m_i = m_new
    if PV8:
        sv = tl.load(SV + (b * HKV + hk) * D + offs_d)
        out = acc * (1.0 / (l_i * 448.0))[:, None] * sv[None, :]
    else:
        out = acc / l_i[:, None]
    tl.store(O + b * s_ob + offs_m[:, None] * s_om + h * s_oh + offs_d[None, :], out.to(tl.bfloat16),
             mask=q_ok[:, None])


def _launch(q, sq, k, sk, vt, sv, scale, qk8, pv8, block_m=128, block_n=128, warps=8, stages=2):
    b, h, length, d = q.shape
    hkv = k.shape[1]
    out = torch.empty((b, length, h, d), dtype=torch.bfloat16, device=q.device)
    grid = (triton.cdiv(length, block_m), b * h)
    _attention[grid](q, sq, k, sk, vt, sv, out, length, h, hkv, scale * LOG2E,
                     q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
                     vt.stride(0), vt.stride(1), vt.stride(2), out.stride(0), out.stride(1), out.stride(2),
                     qk8, pv8, block_m, block_n, d, num_warps=warps, num_stages=stages)
    return out


@torch.library.custom_op("d1::fp8_attention", mutates_args=())
def fp8_attention(q: torch.Tensor, sq: torch.Tensor, k: torch.Tensor, sk: torch.Tensor, vt: torch.Tensor,
                  sv: torch.Tensor, scale: float) -> torch.Tensor:
    """e4m3 q (B, H, L, D), k (B, HKV, L, D), vt (B, HKV, D, L) with their fp32 scales sq (B, H, L), sk (B, HKV, L),
    sv (B, HKV, D) -> bfloat16 (B, L, H, D)."""
    return _launch(q, sq.contiguous(), k, sk.contiguous(), vt, sv.contiguous(), scale, True, True)


@fp8_attention.register_fake
def _(q, sq, k, sk, vt, sv, scale):
    b, h, length, d = q.shape
    return q.new_empty((b, length, h, d), dtype=torch.bfloat16)


def quantized_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """Bidirectional attention of bfloat16 q (B, H, L, D) over k, v (B, HKV, L, D), in FP8 -> (B, H, L, D). The scales
    and casts are plain torch ops, so under torch.compile they fuse into the kernels that produce q, k and v."""
    f8 = torch.float8_e4m3fn
    sq = (q.abs().amax(-1).float() / 448.0).clamp(min=1e-12)
    sk = (k.abs().amax(-1).float() / 448.0).clamp(min=1e-12)
    sv = (v.abs().amax(-2).float() / 448.0).clamp(min=1e-12)
    q8 = (q.float() / sq[..., None]).to(f8)
    k8 = (k.float() / sk[..., None]).to(f8)
    vt8 = (v.float() / sv[..., None, :]).to(f8).transpose(-1, -2).contiguous()
    return fp8_attention(q8, sq, k8, sk, vt8, sv, scale).transpose(1, 2)
