"""The GPU's own limits at d1-2B's shapes, without the model: the attention backends PyTorch's SDPA offers
(FlashAttention 2, cuDNN, memory-efficient), the FP8 rowwise matmul the language model's linears run, and a
sustained matmul for a few seconds, to show a power cap (watch `nvidia-smi --query-gpu=power.draw,clocks.sm
--format=csv -lms 500` alongside). python bench/kernels.py"""
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

f8 = torch.float8_e4m3fn


def timed(fn, reps=7):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t = []
    for _ in range(reps):
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        t.append(a.elapsed_time(b))
    return sorted(t)[reps // 2]


print("== bidirectional attention, ms (heads 16, kv heads 4, head size 128; vision: 16 x 64)")
for name, (h, hkv, length, d) in {"language 13k tokens": (16, 4, 13047, 128), "language 3.3k": (16, 4, 3297, 128),
                                  "language 860": (16, 4, 859, 128), "vision 6,360 patches": (16, 16, 6360, 64)}.items():
    q = torch.randn(1, h, length, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, hkv, length, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, hkv, length, d, device="cuda", dtype=torch.bfloat16)
    row = []
    for backend in (SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION):
        try:
            with sdpa_kernel([backend]):
                ms = timed(lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=hkv != h))
            row.append(f"{backend.name.lower()} {ms:.3f}")
        except RuntimeError as exc:
            row.append(f"{backend.name.lower()} n/a ({str(exc)[:40]})")
    print(f"{name}: " + ", ".join(row))

print("== FP8 rowwise matmul (torch._scaled_mm, as torchao runs the linears), ms and TFLOPS")
shapes = {"q/k/v/gate": (2048, 3088), "conv in_proj": (2048, 6144), "o_proj, out_proj": (2048, 2048),
          "MLP w1/w3": (2048, 15360), "MLP w2": (7680, 2048)}
for m in (13047, 3297, 859, 90):
    for name, (kdim, n) in shapes.items():
        a, w = torch.randn(m, kdim, device="cuda").to(f8), torch.randn(n, kdim, device="cuda").to(f8)
        sa, sw = torch.rand(m, 1, device="cuda") + 0.5, torch.rand(1, n, device="cuda") + 0.5
        ms = timed(lambda: torch._scaled_mm(a, w.t(), sa, sw, out_dtype=torch.bfloat16))
        print(f"M={m:5d} {name:<16} {ms:7.3f} ms  {2 * m * kdim * n / ms / 1e9:6.1f} TFLOPS  "
              f"{(m * kdim + n * kdim + 2 * m * n) / ms / 1e6:6.1f} GB/s")

print("== the MLP's w1/w3 matmul at 13k tokens for 6 s, TFLOPS each 0.5 s")
a, w = torch.randn(13047, 2048, device="cuda").to(f8), torch.randn(15360, 2048, device="cuda").to(f8)
sa, sw = torch.rand(13047, 1, device="cuda") + 0.5, torch.rand(1, 15360, device="cuda") + 0.5
flops, end = 2 * 13047 * 2048 * 15360, time.time() + 6
while time.time() < end:
    t, n = time.perf_counter(), 0
    while time.perf_counter() - t < 0.5:
        for _ in range(10):
            torch._scaled_mm(a, w.t(), sa, sw, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        n += 10
    print(f"{n * flops / (time.perf_counter() - t) / 1e12:.0f}", end=" ", flush=True)
print("TFLOPS")
