"""Desktop d1 text inference with Rust-owned CUDA checkpoint tensors."""

import ctypes as c
import json
import os
import sys
import weakref
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel

from d1_serve_fast.server import main

from .mapped import Scores


class Allocation:
    """PyTorch retains this CUDA array owner until its last storage view dies."""

    def __init__(self, lib, handle, name, shape):
        dims = (c.c_size_t * len(shape))(*shape)
        ptr = lib.weights_upload(handle, name.encode(), dims, len(shape))
        if not ptr:
            raise RuntimeError(f"Cannot upload BF16 tensor {name} {tuple(shape)}")
        weakref.finalize(self, lib.weights_free, ptr).atexit = False
        # The CUDA array interface has no BF16 code. Import the same bits as int16.
        self.__cuda_array_interface__ = {
            "shape": tuple(shape),
            "typestr": "<i2",
            "data": (ptr, False),
            "version": 3,
        }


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
    # Rotary frequencies are derived buffers, absent from the checkpoint.
    lm.rotary_emb = type(lm.rotary_emb)(lm.config).cuda()
    lib = c.CDLL(str(Path(__file__).parent / "target/release/libd1_rows.so"))
    ptr = c.c_void_p
    lib.weights_open.argtypes = [c.c_char_p]
    lib.weights_open.restype = ptr
    lib.weights_upload.argtypes = [ptr, c.c_char_p, c.POINTER(c.c_size_t), c.c_size_t]
    lib.weights_upload.restype = ptr
    for release in (lib.weights_close, lib.weights_free):
        release.argtypes = [ptr]
        release.restype = None
    handle = lib.weights_open(os.fsencode(checkpoint / "model.safetensors"))
    if not handle:
        raise ValueError("Cannot open d1 checkpoint")
    count = total = 0
    try:
        for name, parameter in list(lm.named_parameters()):
            owner = Allocation(
                lib, handle, "model.language_model." + name, parameter.shape
            )
            value = torch.as_tensor(owner, device="cuda").view(torch.bfloat16)
            if value.data_ptr() != owner.__cuda_array_interface__["data"][0]:
                raise RuntimeError("Unexpected CUDA tensor copy")
            parent, _, key = name.rpartition(".")
            setattr(
                lm.get_submodule(parent),
                key,
                torch.nn.Parameter(value, requires_grad=False),
            )
            count += 1
            total += value.nbytes
    finally:
        lib.weights_close(handle)
    model.get_output_embeddings().weight = lm.embed_tokens.weight
    print(
        f"Rust uploaded {count} text tensors ({total / 2**20:.1f} MiB BF16)",
        file=sys.stderr,
    )
    return model.eval()


@torch.inference_mode()
def run(model, graphs, checkpoint):
    graphs.native_scores = Scores()
    for line in sys.stdin:
        request = json.loads(line)
        result = model.system_one(request["state"], request["questions"])
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main(run, text_loader=load)
