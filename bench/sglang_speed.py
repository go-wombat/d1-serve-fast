"""SGLang's /generate on token ids, the lengths and bursts of bench/speed.py: one output token with the two option
tokens' logprobs (the d1 readout), fresh random ids per request (no prefix reuse).

    python bench/sglang_speed.py http://127.0.0.1:30000 OUT.json

The server: python -m sglang.launch_server --model-path LFM3_DIR --skip-tokenizer-init --quantization fp8
--context-length 16384 --chunked-prefill-size 16384 --disable-radix-cache --max-running-requests 8, where LFM3_DIR
holds d1-2B's `model.language_model.*` weights renamed to `model.*` and LFM3-1.7B's config."""
import http.client, json, random, statistics, sys, threading, time
from urllib.parse import urlparse
url = urlparse(sys.argv[1])
LENGTHS = ((54, 20), (87, 20), (202, 20), (411, 15), (829, 10), (1609, 8), (3187, 5), (6309, 3), (12568, 2))
OPTIONS = [9906, 2822]
seed = iter(range(10**9))

def body(n):
    g = random.Random(next(seed))
    return json.dumps({"input_ids": [g.randrange(1000, 120000) for _ in range(n)],
                       "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                       "return_logprob": True, "token_ids_logprob": OPTIONS}).encode()

def connect():
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=300); c.connect(); return c

def post(conn, payload):
    t = time.perf_counter()
    conn.request("POST", "/generate", payload, {"Content-Type": "application/json"})
    r = conn.getresponse(); data = r.read()
    if r.status != 200: raise RuntimeError(f"{r.status} {data[:300]}")
    return (time.perf_counter() - t) * 1000

result = {"speed": {}, "burst": {}}
conn = connect()
for n, reps in LENGTHS:
    for _ in range(3): post(conn, body(n))
    ms = [post(conn, body(n)) for _ in range(reps)]
    result["speed"][n] = round(statistics.median(ms), 2)
    print(n, result["speed"][n], flush=True)
for k in (2, 4, 8):
    walls = []
    for _ in range(12):
        payloads = [body(87) for _ in range(k)]
        conns = [connect() for _ in range(k)]
        done = []
        start = time.perf_counter()
        th = [threading.Thread(target=lambda c=c, p=p: done.append(post(c, p))) for c, p in zip(conns, payloads)]
        for t in th: t.start()
        for t in th: t.join()
        walls.append((time.perf_counter() - start) * 1000)
    walls = walls[2:]
    result["burst"][k] = round(statistics.median(walls), 2)
    print("burst", k, result["burst"][k], flush=True)
json.dump(result, open(sys.argv[2], "w"), indent=1)
