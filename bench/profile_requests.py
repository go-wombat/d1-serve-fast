"""Where a d1 request's time goes, for each kind of request, as d1-serve-fast serves it (the arguments after `--`).

The server starts in-process. Its engine's stages are wrapped in named profiler ranges (sequences: prompt, tokens and
picture processing; rows: the batch tensors; vision; language model; readouts). For each kind of request the report
gives the client's wall time, the server's runtime, the GPU's kernel time (and so how long the GPU sits idle), the
kernel time by kind, and each stage's CPU time. The server's port must be free.

    python bench/profile_requests.py OUT.txt --pictures data/pictures -- --checkpoint models/d1-2B --port 8090 --fast-pictures
"""
import base64
import collections
import http.client
import http.server
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the repository root, for d1_serve_fast

OUT = sys.argv[1]
PICTURES = sys.argv[sys.argv.index('--pictures') + 1] if '--pictures' in sys.argv[:sys.argv.index('--')] else "data/pictures"
server_args = sys.argv[sys.argv.index('--') + 1:]
Q = {"q": {"type": "noul", "instructions": "Does this text contain personally identifiable information (PII) or "
           "other sensitive information that should not be shared with an external AI service?"}}
WORDS = "project schedule budget review planning meeting agenda roadmap release feature customer feedback".split()
captured = {}


def text(n):
    return " ".join(WORDS[i % len(WORDS)] for i in range(n)) + "."


def picture(name):
    return "data:image/png;base64," + base64.b64encode(open(f"{PICTURES}/{name}", "rb").read()).decode()


KINDS = [  # name, body, repetitions, requests at once
    ("text 87 tok (graph)", {"state": text(40), "questions": Q}, 30, 1),
    ("text 829 tok", {"state": text(750), "questions": Q}, 15, 1),
    ("text 3.2k tok", {"state": text(3000), "questions": Q}, 5, 1),
    ("text 12.6k tok", {"state": text(12000), "questions": Q}, 2, 1),
    ("4 short at once", {"state": text(40), "questions": Q}, 10, 4),
    ("picture 1024x768", {"images": [picture("email-en-1024x768.png")], "questions": Q}, 10, 1),
    ("picture 1920x1080", {"images": [picture("chart-fr-1920x1080.png")], "questions": Q}, 6, 1),
]


def category(name):
    n = name.lower()
    if n.startswith("triton_") or name in ("_quantize", "_quantize_rows"):
        return "fused elementwise (inductor)"
    if "memcpy" in n or "memset" in n:
        return "copies"
    if "flash" in n or "fmha" in n or "attention" in n:
        return "attention"
    if "gemm" in n or "cutlass" in n or "gemv" in n or "xmma" in n or "cublas" in n:
        return "matmul"
    if "conv" in n:
        return "convolution"
    return "other"


STAGES = collections.Counter()


def wrap(obj, attr, label, sync=False):
    """The stage's wall time, added up (the batch worker runs it, a thread the profiler's CPU ranges miss); `sync`
    waits for its GPU work, so the stage holds it."""
    import torch
    inner = getattr(obj, attr)

    def timed(*a, **kw):
        t = time.perf_counter()
        out = inner(*a, **kw)
        if sync:
            torch.cuda.synchronize()
        STAGES[label] += (time.perf_counter() - t) * 1000
        return out

    setattr(obj, attr, timed)


def profile_instead(self, poll_interval=0.5):
    import torch
    threading.Thread(target=original, args=(self, poll_interval), daemon=True).start()
    model = captured["model"]
    engine = model.engine
    wrap(engine, "_sequences", "sequences (prompt, tokens, picture processing)")
    wrap(engine.media, "encode", "picture processing (in sequences)")
    wrap(engine, "_rows", "batch tensors (in forward)")
    wrap(engine, "_slot_logits", "forward incl. GPU", sync=True)
    wrap(engine, "_readouts", "readouts")
    wrap(model.model, "get_image_features", "vision encoder incl. GPU (in forward)", sync=True)
    wrap(model.model.language_model, "forward", "language model incl. GPU (in forward)", sync=True)
    wrap(engine, "run", "engine run (all)")

    def post(body, out, i):
        conn = http.client.HTTPConnection("127.0.0.1", self.server_address[1], timeout=900)
        t = time.perf_counter()
        conn.request("POST", "/v1/systemone", json.dumps(body), {"Content-Type": "application/json"})
        data = json.loads(conn.getresponse().read())
        out[i] = ((time.perf_counter() - t) * 1000, data["runtime_ms"], data["usage"]["input_tokens"])

    lines = []
    for name, body, reps, at_once in KINDS:
        for _ in range(3):
            out = [None] * at_once
            ts = [threading.Thread(target=post, args=(body, out, i)) for i in range(at_once)]
            [t.start() for t in ts]
            [t.join() for t in ts]
        results = []
        STAGES.clear()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(reps):
                out = [None] * at_once
                ts = [threading.Thread(target=post, args=(body, out, i)) for i in range(at_once)]
                [t.start() for t in ts]
                [t.join() for t in ts]
                results.append((max(o[0] for o in out), max(o[1] for o in out), out[0][2]))
        events = prof.key_averages()
        kernels = [e for e in events if e.device_type.name == "CUDA" and e.device_time_total > 0]
        gpu = sum(e.device_time_total for e in kernels) / reps / 1000
        by_kind = collections.Counter()
        for e in kernels:
            by_kind[category(e.key)] += e.device_time_total / reps / 1000
        stages = {k: v / reps for k, v in STAGES.items()}
        wall = sorted(r[0] for r in results)[reps // 2]
        runtime = sorted(r[1] for r in results)[reps // 2]
        lines.append(f"== {name}: {results[0][2]} tokens; client wall {wall:.1f} ms, server runtime {runtime} ms, "
                     f"GPU kernels {gpu:.1f} ms, GPU idle within the runtime {runtime - gpu:.1f} ms")
        lines.append("   GPU by kind: " + ", ".join(f"{k} {v:.1f}" for k, v in by_kind.most_common()))
        lines.append("   stages (CPU wall, nested): " + "; ".join(f"{k} {v:.1f}" for k, v in sorted(
            stages.items(), key=lambda kv: -kv[1])))
        top = sorted(kernels, key=lambda e: -e.device_time_total)[:6]
        lines.append("   top kernels: " + "; ".join(f"{e.device_time_total / reps / 1000:.2f} ms x{e.count / reps:.0f} "
                                                   f"{e.key[:60]}" for e in top))
        print("\n".join(lines[-4:]), flush=True)
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("profiled", flush=True)
    import os
    os._exit(0)


original = http.server.ThreadingHTTPServer.serve_forever
http.server.ThreadingHTTPServer.serve_forever = profile_instead
import transformers  # noqa: E402

load = transformers.AutoModel.from_pretrained


def capture(*a, **kw):
    captured["model"] = load(*a, **kw)
    return captured["model"]


transformers.AutoModel.from_pretrained = capture
sys.argv = ["d1_serve_fast", *server_args]
from d1_serve_fast import server  # noqa: E402

server.main()
