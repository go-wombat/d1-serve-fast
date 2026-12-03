"""A TensorRT engine's output for the reference input against PyTorch's float32 output.
python3 trt_check.py ENGINE.plan ONNX_DIR/NAME (reads NAME.in.npy and NAME.out.npy there, trt_export.py's)"""
import sys

import numpy as np
import tensorrt as trt
import torch

plan, ref_prefix = sys.argv[1:3]
engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(plan, "rb").read())
context = engine.create_execution_context()
dtypes = {trt.float32: torch.float32, trt.float16: torch.float16}
x = torch.from_numpy(np.load(f"{ref_prefix}.in.npy")).cuda().to(dtypes[engine.get_tensor_dtype("x")]).contiguous()
ref = np.load(f"{ref_prefix}.out.npy")
y = torch.empty(tuple(engine.get_tensor_shape("y")), dtype=dtypes[engine.get_tensor_dtype("y")], device="cuda")
context.set_tensor_address("x", x.data_ptr())
context.set_tensor_address("y", y.data_ptr())
context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
y = y.float().cpu().numpy().astype(np.float64)
ref = ref.astype(np.float64)
cos = (y * ref).sum() / np.linalg.norm(y) / np.linalg.norm(ref)
print(f"{plan}: relative error {np.linalg.norm(y - ref) / np.linalg.norm(ref):.5f}, cosine {cos:.6f}")
