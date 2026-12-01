"""Random mixes of pictures and texts at once against a warmed server; prints every round where a request failed or
took over 1.5 s of server time (a compile at runtime). Count the compiles in the server's log alongside
(TORCH_LOGS=recompiles). python bench/stress.py URL ROUNDS PICTURE_DIR"""
import base64
import http.client
import json
import os
import random
import sys
import threading
import time
from urllib.parse import urlparse

URL, ROUNDS, DIR = urlparse(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
Q = {"s": {"type": "noul", "instructions": "Does this text contain personally identifiable information?"}}
WORDS = "alpha budget client design export forecast growth harbor invoice journey kernel ledger".split()
PICTURES = [f"{DIR}/{f}" for f in sorted(os.listdir(DIR)) if f.endswith(".png")]
g = random.Random(11)


def text(n, seed):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n)) + "."


def post(body, out, i):
    c = http.client.HTTPConnection(URL.hostname, URL.port or 80, timeout=600)
    t = time.perf_counter()
    c.request("POST", "/v1/systemone", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = json.loads(r.read())
    out[i] = (body.get("kind"), r.status, data.get("runtime_ms"), r.getheader("X-D1-Batch-Size"),
              round((time.perf_counter() - t) * 1000))


slow = 0
for k in range(ROUNDS):
    bodies = []
    for i in range(g.choice([1, 2, 2, 3, 4, 5])):
        if g.random() < 0.5:
            path = g.choice(PICTURES)
            uri = "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()
            bodies.append({"questions": Q, "images": [uri], "kind": os.path.basename(path)[:-4]})
        else:
            n = g.choice([g.randint(3, 400), g.randint(400, 1500), g.randint(1500, 4000)])
            bodies.append({"state": text(n, k * 10 + i), "questions": Q, "kind": f"text{n}"})
    out = [None] * len(bodies)
    threads = [threading.Thread(target=post, args=(b, out, i)) for i, b in enumerate(bodies)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if any(o[1] != 200 for o in out) or max(o[2] or 0 for o in out) > 1500:
        slow += 1
        print(f"SLOW or failed round {k}: {out}", flush=True)
print(f"rounds {ROUNDS}, slow or failed {slow}", flush=True)
