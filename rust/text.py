"""Run compact text requests with file-backed vocabulary rows."""

import gc
import json
import sys

import torch

from d1_serve_fast.server import main

from .mapped import MappedRows


@torch.inference_mode()
def run(model, graphs, checkpoint):
    embedding = graphs.lm.embed_tokens
    head = model.get_output_embeddings()
    if embedding.weight.data_ptr() != head.weight.data_ptr():
        raise ValueError("Expected tied d1 vocabulary weights")
    before = torch.cuda.memory_allocated()
    graphs.text_rows = MappedRows(checkpoint, graphs.buckets[-1], graphs.device)
    # No graph has captured the original weight yet. Both uses now gather from disk.
    embedding.weight = head.weight = graphs.head = None
    gc.collect()
    torch.cuda.empty_cache()
    print(
        "Net tensor allocation reduction before graph capture (MiB)",
        (before - torch.cuda.memory_allocated()) / 2**20,
        file=sys.stderr,
    )
    for line in sys.stdin:
        request = json.loads(line)
        result = model.system_one(request["state"], request["questions"])
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main(run)
