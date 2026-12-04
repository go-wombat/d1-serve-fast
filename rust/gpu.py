"""Desktop d1 text inference with Rust-owned CUDA checkpoint tensors."""

import ctypes as c
import json
import os
import sys
import weakref
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModel

from d1_serve_fast.graphs import input_views
from d1_serve_fast.server import SHARED_INPUT, fuse_linears, main

from .mapped import Scores


class Allocation:
    """PyTorch retains this CUDA array owner until its last storage view dies."""

    def __init__(self, lib, ptr, size):
        weakref.finalize(self, lib.weights_free, ptr).atexit = False
        # Import bytes and reinterpret the shared storage without a device copy.
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


class NativeText(Scores):
    def __init__(self):
        super().__init__()
        lib = self.lib = c.CDLL(
            str(Path(__file__).parent / "target/release/libd1_rows.so")
        )
        p, n = c.c_void_p, c.c_size_t
        lib.inputs_alloc.argtypes = [n, c.POINTER(p)]
        lib.inputs_alloc.restype = p
        for release in (lib.inputs_free_host, lib.weights_free):
            release.argtypes = [p]
            release.restype = None
        lib.inputs_copy.argtypes = [p, n, p, n, p, n, c.c_int64, p, n, n, n, p, p]
        lib.inputs_copy.restype = c.c_bool

    def inputs(self, length, max_rows, max_slots):
        return NativeInputs(self.lib, length, max_rows, max_slots)


class NativeInputs:
    def __init__(self, lib, length, max_rows, max_slots):
        self.layout = length, max_slots, max_rows + 2
        size = 8 * (2 * length + max_slots) + 4 * (max_rows + 2)
        self.host = c.c_void_p()
        self.ptr = lib.inputs_alloc(size, c.byref(self.host))
        if not self.ptr:
            raise MemoryError("Cannot allocate CUDA graph inputs")
        weakref.finalize(self, lib.inputs_free_host, self.host).atexit = False
        device = storage(lib, self.ptr, size, "graph inputs")
        self.views = input_views(torch, device, length, max_slots)
        self.fill = lib.inputs_copy

    def copy(self, rows, at, pad, text_rows=None):
        if text_rows is not None:
            raise ValueError("Native inputs require GPU embeddings")
        tokens = np.asarray(
            rows[0] if len(rows) == 1 else [v for row in rows for v in row],
            dtype=np.int64,
        )
        lengths = np.asarray([len(row) for row in rows], dtype=np.uintp)
        slots = np.asarray(at, dtype=np.uintp).reshape(-1, 2)
        if not self.fill(
            tokens.ctypes.data,
            tokens.size,
            lengths.ctypes.data,
            len(rows),
            slots.ctypes.data,
            len(slots),
            pad,
            self.host,
            *self.layout,
            self.ptr,
            torch.cuda.current_stream().cuda_stream,
        ):
            raise RuntimeError("Cannot pack or upload graph inputs")


def storage(lib, ptr, size, name):
    if not ptr:
        raise RuntimeError(f"Cannot upload {name}")
    value = torch.as_tensor(Allocation(lib, ptr, size), device="cuda")
    if value.data_ptr() != ptr:
        raise RuntimeError("Unexpected CUDA tensor copy")
    return value


def projection(lib, handle, lm, parent, shape, config):
    from torchao.quantization.quantize_.workflows.float8.float8_tensor import (
        Float8Tensor,
        QuantizeTensorToFloat8Kwargs,
    )

    rows, cols = shape
    prefix = "model.language_model."
    names = [parent]
    if parent.endswith(".fused_linear"):
        group = parent.removesuffix(".fused_linear")
        names = [
            group + "." + key
            for key in SHARED_INPUT[type(lm.get_submodule(group)).__name__]
        ]
    keys = (c.c_char_p * len(names))(
        *[(prefix + name + ".weight").encode() for name in names]
    )
    ptr = lib.weights_fp8(handle, keys, len(names), rows, cols)
    data = storage(lib, ptr, rows * (cols + 4), parent)
    q = data[: rows * cols].view(torch.float8_e4m3fn).reshape(shape)
    scales = data[rows * cols :].view(torch.float32).reshape(rows, 1)
    activation = QuantizeTensorToFloat8Kwargs(
        config.activation_dtype,
        config.granularity[0],
        hp_value_lb=config.activation_value_lb,
        kernel_preference=config.kernel_preference,
    )
    return Float8Tensor(
        q,
        scales,
        block_size=[1, cols],
        mm_config=config.mm_config,
        act_quant_kwargs=activation,
        kernel_preference=config.kernel_preference,
        dtype=torch.bfloat16,
    )


def load(checkpoint):
    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    config._name_or_path = str(checkpoint)
    with torch.device("meta"):
        model = AutoModel.from_config(
            config,
            trust_remote_code=True,
            attn_implementation="d1",
            dtype=torch.bfloat16,
        )
    model.model.vision_tower = model.model.multi_modal_projector = None
    model.compiled_parts = ()
    lm = model.model.language_model
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow

    quant = Float8DynamicActivationFloat8WeightConfig(
        activation_dtype=torch.float8_e4m3fn,
        weight_dtype=torch.float8_e4m3fn,
        granularity=PerRow(),
        activation_value_lb=1e-12,
    )
    fuse_linears(torch, lm)
    # Rotary frequencies are derived buffers, absent from the checkpoint.
    lm.rotary_emb = type(lm.rotary_emb)(lm.config).cuda()
    lib = c.CDLL(str(Path(__file__).parent / "target/release/libd1_rows.so"))
    ptr = c.c_void_p
    lib.weights_open.argtypes = [c.c_char_p]
    lib.weights_open.restype = ptr
    lib.weights_upload.argtypes = [ptr, c.c_char_p, c.POINTER(c.c_size_t), c.c_size_t]
    lib.weights_upload.restype = ptr
    lib.weights_fp8.argtypes = [
        ptr,
        c.POINTER(c.c_char_p),
        c.c_size_t,
        c.c_size_t,
        c.c_size_t,
    ]
    lib.weights_fp8.restype = ptr
    for release in (lib.weights_close, lib.weights_free):
        release.argtypes = [ptr]
        release.restype = None
    handle = lib.weights_open(os.fsencode(checkpoint / "model.safetensors"))
    if not handle:
        raise ValueError("Cannot open d1 checkpoint")
    count = total = 0
    try:
        for name, parameter in list(lm.named_parameters()):
            parent, _, key = name.rpartition(".")
            module = lm.get_submodule(parent)
            if isinstance(module, torch.nn.Linear):
                value = projection(lib, handle, lm, parent, parameter.shape, quant)
                total += value.qdata.nbytes + value.scale.nbytes
            else:
                shape = parameter.shape
                dims = (c.c_size_t * len(shape))(*shape)
                ptr = lib.weights_upload(
                    handle, ("model.language_model." + name).encode(), dims, len(shape)
                )
                value = (
                    storage(lib, ptr, parameter.nbytes, name)
                    .view(torch.bfloat16)
                    .reshape(shape)
                )
                total += value.nbytes
            setattr(module, key, torch.nn.Parameter(value, requires_grad=False))
            count += 1
    finally:
        lib.weights_close(handle)
    model.get_output_embeddings().weight = lm.embed_tokens.weight
    print(
        f"Rust uploaded {count} text tensors ({total / 2**20:.1f} MiB including scales)",
        file=sys.stderr,
    )
    return model.eval()


@torch.inference_mode()
def run(model, graphs, checkpoint):
    from .swiglu import enable

    graphs.native_text = NativeText()
    enable(graphs.lm)
    for line in sys.stdin:
        request = json.loads(line)
        result = model.system_one(request["state"], request["questions"])
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main(run, text_loader=load)
