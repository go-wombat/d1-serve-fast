"""Lone texts on a dense grid of lengths, 300 to 3,600 words (367 to 3,789 tokens): the server's median runtime per
length, to see where a CUDA graph beats the engine's compiled pass on this GPU (`--graph-max-tokens`,
`--graph-buckets`). python bench/sweep.py --url http://127.0.0.1:8080 --out runs/mine.sweep.json"""
import argparse
import http.client
import json
import random
import statistics
from urllib.parse import urlparse

Q = ("Does this text contain personally identifiable information (PII) or other sensitive information that "
     "should not be shared with an external AI service?")
WORDS = ("project schedule budget review quarterly planning meeting agenda roadmap release feature customer "
         "feedback design prototype testing deployment server network storage report summary analysis forecast "
         "revenue margin cost estimate proposal contract supplier warehouse logistics shipment invoice process "
         "workflow team training policy update migration database backup monitoring incident").split()
ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--out", required=True)
args = ap.parse_args()
url = urlparse(args.url)
conn = http.client.HTTPConnection(url.hostname, url.port, timeout=120)
out = {}
for words in (300, 400, 450, 520, 580, 640, 700, 760, 820, 880, 940, 1050, 1200, 1400, 1650, 1900, 2300, 2900, 3600):
    times, tokens = [], None
    for k in range(7):
        g = random.Random(words * 10 + k)
        body = json.dumps({"state": " ".join(g.choice(WORDS) for _ in range(words)) + ".",
                           "questions": {"q": {"type": "noul", "instructions": Q}}})
        conn.request("POST", "/v1/systemone", body, {"Content-Type": "application/json"})
        r = json.loads(conn.getresponse().read())
        tokens = r["usage"]["input_tokens"]
        times.append(r["runtime_ms"])
    out[tokens] = statistics.median(times[1:])
    print(tokens, out[tokens], flush=True)
json.dump(out, open(args.out, "w"), indent=1)
