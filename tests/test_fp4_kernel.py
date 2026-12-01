"""The experimental NVFP4 activation quantizer (d1_serve_fast/experimental/fp4.py) against torchao, on a GPU with FP4
tensor cores (Blackwell): row by row bit-exact (plain and with the SwiGLU on the way in), zero scales on the padded
rows, and the fused MLP's error against BF16 next to torchao's per-tensor NVFP4. python tests/test_fp4_kernel.py"""
import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig
from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor
from torchao.quantization import quantize_

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the repository root, for d1_serve_fast

from d1_serve_fast.experimental import fp4  # noqa: E402

torch.manual_seed(0)


def unswizzle(scales, m, k):
    col_blocks = k // 64
    r = torch.arange(m, device=scales.device)[:, None]
    j = torch.arange(k // 16, device=scales.device)[None, :]
    return scales.reshape(-1)[((r // 128) * col_blocks + j // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + j % 4]


def check_rows(v, data, scales, rs, label, allowed=0):
    m, k = v.shape
    ref_rs = (v.abs().amax(dim=1) / (448 * 6)).clamp(min=1e-12)
    assert torch.equal(rs, ref_rs.float()), f"{label}: row scales differ"
    mine = unswizzle(scales, m, k)
    bad = 0
    for i in sorted(set([0, m - 1] + torch.randint(0, m, (min(m, 48),)).tolist())):
        ref = NVFP4Tensor.to_nvfp4(v[i:i + 1].to(torch.bfloat16), per_tensor_scale=ref_rs[i:i + 1],
                                   is_swizzled_scales=False)
        rd, rsc = ref.qdata.view(torch.uint8)[0], ref.scale.view(torch.uint8).reshape(-1)
        d = data[i]
        zero_sign = (((d & 0x77) == 0) & ((rd & 0x77) == 0)) | (((d & 0x70) == 0) & ((rd & 0x70) == 0)
                                                               & ((d & 0x07) == (rd & 0x07)))
        bad += int((mine[i] != rsc).sum()) + int(((d != rd) & ~zero_sign).sum())
    assert bad <= allowed, f"{label}: {bad} bytes differ"
    if m % 128:
        assert bool((unswizzle(scales, (m + 127) // 128 * 128, k)[m:] == 0).all()), f"{label}: padded rows"
    print(f"{label}: ok ({bad} bytes differ)")


with torch.inference_mode():
    for m, k in ((1, 2048), (96, 2048), (300, 7680), (5504, 2048)):
        x = (torch.randn(m, k, device="cuda") * torch.rand(m, 1, device="cuda") * 4).to(torch.bfloat16)
        x[0, 5] = 90.0
        check_rows(x.float(), *fp4.nvfp4_quantize_rows(x, None, False), f"quantize M={m} K={k}")
    for m in (7, 300, 2000):  # PyTorch's silu and the kernel's may round a value to the other side of a tie
        h = (torch.randn(m, 2 * 7680, device="cuda") * 3).to(torch.bfloat16)
        factor = torch.rand(m, device="cuda") * 2 + 0.1
        a, b = h.float()[:, :7680] * factor[:, None], h.float()[:, 7680:] * factor[:, None]
        check_rows((F.silu(a) * b).to(torch.bfloat16).float(), *fp4.nvfp4_quantize_rows(h, factor, True),
                   f"SwiGLU M={m}", allowed=8)

    w1, w3, w2 = (torch.nn.Linear(i, o, bias=False, dtype=torch.bfloat16, device="cuda")
                  for i, o in ((2048, 7680), (2048, 7680), (7680, 2048)))
    for lin in (w1, w3, w2):
        torch.nn.init.normal_(lin.weight, std=0.02)
    w13 = torch.nn.Linear(2048, 15360, bias=False, dtype=torch.bfloat16, device="cuda")
    w13.weight.copy_(torch.cat([w1.weight, w3.weight]))

    class Part:
        def __init__(self, fused):
            self.group = [fused]

    class MLP:
        pass

    mlp = MLP()
    mlp.w1, mlp.w2 = Part(fp4.NVFP4Linear(w13)), fp4.NVFP4Linear(w2)
    tao13, tao2 = copy.deepcopy(w13), copy.deepcopy(w2)
    for lin in (tao13, tao2):
        quantize_(lin, NVFP4DynamicActivationNVFP4WeightConfig(use_triton_kernel=False))
    x = (torch.randn(1024, 2048, device="cuda") * torch.rand(1024, 1, device="cuda") * 3).to(torch.bfloat16)
    a, b = w13(x).split(7680, dim=-1)
    ref = w2(F.silu(a) * b).float()
    a, b = tao13(x).split(7680, dim=-1)
    torchao_err = ((tao2(F.silu(a) * b).float() - ref).norm() / ref.norm()).item()
    ours_err = ((fp4.nvfp4_mlp_forward(mlp, x).float() - ref).norm() / ref.norm()).item()
    print(f"MLP rel. error against BF16: torchao per-tensor NVFP4 {torchao_err:.4f}, row-scaled fused {ours_err:.4f}")
    assert ours_err <= torchao_err * 1.05
