"""Measure a fresh CUDA process without importing a model or PyTorch."""

import ctypes as c
import subprocess
from pathlib import Path

cuda = c.CDLL("libcudart.so.13")
blas = c.CDLL("libcublas.so.13")


def check(code):
    if code:
        raise RuntimeError(f"CUDA or cuBLAS status {code}")


def memory(stage):
    used = int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ]
        )
    )
    rss = next(
        line
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith("VmRSS:")
    )
    print(stage, rss, "GPU total MiB", used, flush=True)
    return used


base = memory("Libraries loaded")
check(cuda.cudaFree(None))
memory("CUDA context")
handle = c.c_void_p()
check(blas.cublasCreate_v2(c.byref(handle)))
memory("cuBLAS handle")
a, b = c.c_void_p(), c.c_void_p()
for ptr in (a, b):
    check(cuda.cudaMalloc(c.byref(ptr), 128 * 128 * 4))
check(cuda.cudaMemset(a, 0, 128 * 128 * 4))
one, zero = c.c_float(1), c.c_float(0)
check(
    blas.cublasSgemm_v2(
        handle, 0, 0, 128, 128, 128, c.byref(one), a, 128, a, 128, c.byref(zero), b, 128
    )
)
check(cuda.cudaDeviceSynchronize())
print("GPU delta MiB", memory("First SGEMM") - base)
check(blas.cublasDestroy_v2(handle))
for ptr in (a, b):
    check(cuda.cudaFree(ptr))
