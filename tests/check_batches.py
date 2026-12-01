"""Batches against requests one at a time, in-process: the same texts' P(yes) alone and in one batch, which path each
batch took (packed CUDA graph or the engine's pass) and any NaN. Needs the GPU and the checkpoint; it builds the
model as the server does, with the server's arguments.

    python tests/check_batches.py --checkpoint models/d1-2B --port 8090
"""
import http.server
import json
import math
import sys
import time
from pathlib import Path

import transformers

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the repository root, for d1_serve_fast

Q = {"q": {"type": "noul", "instructions": "Does this text contain personally identifiable information (PII) or "
           "other sensitive information that should not be shared with an external AI service?"}}
captured = {}


def run_instead(self, poll_interval=0.5):
    import torch
    model = captured["model"]
    engine = model.engine
    graphs = getattr(engine._slot_logits, "__self__", None)
    graphs = graphs if hasattr(graphs, "replays") else None
    texts = [i["text"] for i in json.load(open("data/texts.json"))]
    by_len = sorted(texts, key=len)
    groups = {"four short (packed graph)": by_len[:4], "four mid": by_len[100:104],
              "lengths far apart (engine pass)": [by_len[5], by_len[120], by_len[-1], by_len[40]]}
    failed = False
    with torch.inference_mode():
        for name, group in groups.items():
            for _ in range(2):  # captures and compiles
                lone = [model.system_one(t, Q)["answers"]["q"]["noul"] for t in group]
                batch = [r["answers"]["q"]["noul"] for r in model.system_one_batch([(t, Q) for t in group])]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            lone = [model.system_one(t, Q)["answers"]["q"]["noul"] for t in group]
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            before = graphs.replays if graphs else 0
            batch = [r["answers"]["q"]["noul"] for r in model.system_one_batch([(t, Q) for t in group])]
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            path = "packed graph" if graphs and graphs.replays > before else "engine pass"
            worst = max(abs(a - b) for a, b in zip(lone, batch))
            nan = any(math.isnan(b) for b in batch)
            failed |= nan or worst > 0.1
            print(f"{name}: {path}; one at a time {(t1 - t0) * 1000:.1f} ms, one batch {(t2 - t1) * 1000:.1f} ms; "
                  f"largest change {worst:.4f}{'; NaN' if nan else ''}", flush=True)
    import os
    os._exit(1 if failed else 0)


http.server.ThreadingHTTPServer.serve_forever = run_instead
load = transformers.AutoModel.from_pretrained


def capture(*a, **kw):
    captured["model"] = load(*a, **kw)
    return captured["model"]


transformers.AutoModel.from_pretrained = capture
sys.argv = ["d1_serve_fast", "--no-warm", *sys.argv[1:]]
from d1_serve_fast import server  # noqa: E402

server.main()
