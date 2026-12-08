"""Cross-compile NVIDIA's SM120 FP8 attention kernels for the Rust binary."""
import ctypes
import sys
from pathlib import Path

import cutlass
import cutlass.cute as cute
from cutlass.runtime import find_runtime_libraries
from cudnn.frost.template_loader import load_template
from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_E4M3
from cudnn.sdpa.fwd import config_sm120
from cudnn.sdpa.fwd.kernels.sm120 import prepared_host


def export(host, *args, **kwargs):
    # The Python launcher passes plain integers. Keep the six shape fields
    # dynamic in the C ABI so one kernel handles every document length.
    args = list(args)
    args[8] = (cutlass.Int32(0),) * 6
    compiled = cute.compile(host, *args, options="--gpu-arch sm_120a")
    compiled.export_to_c(sys.argv[1], name, function_prefix=name)


for lib in find_runtime_libraries(enable_tvm_ffi=False):
    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)

params = config_sm120.TemplateParams(
    dtype_qkv=DTYPE_E4M3, dtype_o=DTYPE_BF16, window_left=None, window_right=None,
    bottom_right=False, q_tile=128, kv_tile=128,
)
path = Path(config_sm120.__file__).parent / "kernels/sm120/fp8_general/kernel.py"
# Use the template's own argument builder and export instead of caching a Python callable.
prepared_host.compile_cached = export
for name, dim in [("frost", 128), ("vision_frost", 64)]:
    module = load_template(str(path), params, tag=name)
    module.compile.__wrapped__((12, 0), qh=16, kh=512 // dim, d_qk=dim, d_v=dim,
                               has_lse=False, has_amax=False)
