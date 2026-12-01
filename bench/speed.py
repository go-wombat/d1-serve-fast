"""Server time per request by text length, and bursts of requests sent at once, on a running server.

    python bench/speed.py --url http://127.0.0.1:8080 --out runs/mine.speed.json

Lengths: 5 to 12,000 words of work vocabulary (54 to 12,568 tokens with the prompt). Each length's median of the
server's own runtime and of the client's wall time. Bursts: 2, 4 and 8 texts of 40 words at once, `--rounds` rounds
on fresh connections, the time until all are answered: median and the 10th-90th percentile range. Bursts vary from
round to round with the order the requests arrive in (which of them run alone, which batch together), so use 20
rounds or more. For 4 at once, the first rounds' batch sizes, server runtimes and wall times.
"""
import argparse
import http.client
import json
import random
import statistics
import threading
import time
from urllib.parse import urlparse

Q = ("Does this text contain personally identifiable information (PII) or other sensitive information that "
     "should not be shared with an external AI service?")
WORDS = ("project schedule budget review quarterly planning meeting agenda roadmap release feature customer "
         "feedback design prototype testing deployment server network storage report summary analysis forecast "
         "revenue margin cost estimate proposal contract supplier warehouse logistics shipment invoice process "
         "workflow team training policy update migration database backup monitoring incident").split()
LENGTHS = ((5, 20), (40, 20), (150, 20), (350, 15), (750, 10), (1500, 8), (3000, 5), (6000, 3), (12000, 2))


def body(n, seed):
    g = random.Random(seed)
    text = " ".join(g.choice(WORDS) for _ in range(n)) + "."
    return json.dumps({"model": "d1-2b", "state": text,
                       "questions": {"sensitive": {"type": "noul", "instructions": Q}}}).encode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    url = urlparse(args.url)

    def connect():
        c = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=300)
        c.connect()
        return c

    def post(conn, payload):
        t = time.perf_counter()
        conn.request("POST", "/v1/systemone", payload, {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = json.loads(r.read())
        if r.status != 200:
            raise RuntimeError(f"{r.status} {data}")
        return data, r.getheader("X-D1-Batch-Size"), (time.perf_counter() - t) * 1000

    result = {"speed": {}, "burst": {}, "burst4": []}
    conn = connect()
    for n, reps in LENGTHS:
        rows = [post(conn, body(n, n * 100 + k)) for k in range(reps)]
        result["speed"][n] = {"tokens": rows[0][0]["usage"]["input_tokens"],
                              "runtime_ms": statistics.median(d["runtime_ms"] for d, _, _ in rows),
                              "wall_ms": round(statistics.median(w for _, _, w in rows), 1)}
        print(n, "words", result["speed"][n], flush=True)
    for n in (2, 4, 8):
        totals = []
        for _ in range(args.rounds):
            conns = [connect() for _ in range(n)]
            out, barrier = [None] * n, threading.Barrier(n)

            def go(i):
                payload = body(40, 7000 + i)
                barrier.wait()
                data, size, wall = post(conns[i], payload)
                out[i] = (size, data["runtime_ms"], round(wall, 1))

            threads = [threading.Thread(target=go, args=(i,)) for i in range(n)]
            t = time.perf_counter()
            [th.start() for th in threads]
            [th.join() for th in threads]
            totals.append((time.perf_counter() - t) * 1000)
            if n == 4 and len(result["burst4"]) < 5:
                result["burst4"].append(sorted(out, key=lambda o: o[2]))
            [c.close() for c in conns]
        totals.sort()
        result["burst"][n] = {"median_ms": round(statistics.median(totals), 1),
                              "p10_ms": round(totals[len(totals) // 10], 1),
                              "p90_ms": round(totals[len(totals) * 9 // 10 - 1], 1)}
        print(f"{n} at once: {result['burst'][n]}", flush=True)
    for row in result["burst4"]:
        print("  4 at once, (batch size, server ms, wall ms):", row)
    json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
