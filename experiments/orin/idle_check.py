"""One frame's time back to back and after an idle second, against a running server: does the GPU's clock, dropping
while idle, slow a lone request? python3 idle_check.py URL FRAME"""
import base64, http.client, json, statistics, sys, time
from urllib.parse import urlparse
url = urlparse(sys.argv[1])
body = json.dumps({"images": ["data:image/jpeg;base64," + base64.b64encode(open(sys.argv[2], "rb").read()).decode()],
                   "questions": {"w": {"type": "box", "instructions": "Where is the aircraft or drone?"}}})


def post():
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=300)
    t = time.perf_counter()
    c.request("POST", "/v1/systemone", body, {"Content-Type": "application/json"})
    d = json.loads(c.getresponse().read())
    return (time.perf_counter() - t) * 1000, d["runtime_ms"]


for _ in range(3):
    post()
for pause in (0, 1.0, 0.2, 0):
    rows = []
    for _ in range(12):
        time.sleep(pause)
        rows.append(post())
    print(f"pause {pause} s: client {statistics.median(r[0] for r in rows):.0f} ms, server {statistics.median(r[1] for r in rows):.0f} ms",
          flush=True)
