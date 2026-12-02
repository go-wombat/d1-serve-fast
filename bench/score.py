"""Score a decision set on a running server: P(yes) for the PII question, per item, saved as JSON.

    python bench/score.py --url http://127.0.0.1:8080 --texts data/texts.json --out runs/mine.texts.json
    python bench/score.py --url ... --texts data/borderline.json --concurrency 4 --out runs/mine.border4.json
    python bench/score.py --url ... --pictures data/pictures --out runs/mine.pictures.json
    python bench/score.py --url ... --audio runs/audio --out runs/mine.audio.json          (d1-Omni-2B)
    python bench/score.py --url ... --texts data/texts.json --spoken runs/audio/question.wav --out runs/mine.spoken.json
    python bench/score.py --url ... --boxes runs/boxes --out runs/mine.boxes.json              (bench/gen_boxes.py)

With --concurrency N, N requests are sent at once, so the server batches them. Pictures also record the input
tokens and the server's runtime, for bench/compare.py --speed; so do clips (bench/gen_audio.py). --spoken asks the
question as a clip instead of in text. --boxes asks each picture's `box` question and records the box, `found` and
`confidence` instead of P(yes) (bench/compare_boxes.py compares them).
"""
import argparse
import base64
import collections
import http.client
import json
import threading
import time
from urllib.parse import urlparse

QUESTION = ("Does this text contain personally identifiable information (PII) or other sensitive information that "
            "should not be shared with an external AI service?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--texts", help="a JSON list of {id, text}")
    group.add_argument("--pictures", help="a directory from bench/gen_pictures.py")
    group.add_argument("--audio", help="a directory from bench/gen_audio.py")
    group.add_argument("--boxes", help="a directory from bench/gen_boxes.py")
    ap.add_argument("--spoken", help="the question spoken, a WAV (bench/gen_audio.py writes question.wav)")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    url = urlparse(args.url)

    if args.texts:
        items = [(i["id"], {"state": i["text"]}, {}) for i in json.load(open(args.texts))]
    elif args.boxes:
        items = []
        for i in json.load(open(f"{args.boxes}/boxes.json")):
            data = base64.b64encode(open(f"{args.boxes}/{i['file']}", "rb").read()).decode()
            kind = "png" if i["file"].endswith(".png") else "jpeg"
            items.append((i["id"], {"images": [f"data:image/{kind};base64," + data], "state": i.get("state"),
                                    "questions": {"where": {"type": "box", "instructions": i["question"]}}},
                          {"size": i["size"], **({"truth": i["truth"]} if "truth" in i else {})}))
    elif args.audio:
        items = []
        for i in json.load(open(f"{args.audio}/clips.json")):
            data = base64.b64encode(open(f"{args.audio}/{i['file']}", "rb").read()).decode()
            items.append((i["id"], {"audio": ["data:audio/wav;base64," + data]},
                          {"label": i["label"], "seconds": i["seconds"]}))
    else:
        items = []
        for i in json.load(open(f"{args.pictures}/images.json")):
            data = base64.b64encode(open(f"{args.pictures}/{i['file']}", "rb").read()).decode()
            items.append((i["id"], {"images": ["data:image/png;base64," + data]},
                          {"label": i["label"], "size": i["size"]}))

    conns = [http.client.HTTPConnection(url.hostname, url.port or 80, timeout=900) for _ in range(args.concurrency)]
    out, sizes = {}, collections.Counter()
    instructions = QUESTION
    if args.spoken:
        instructions = {"type": "audio",
                        "audio": "data:audio/wav;base64," + base64.b64encode(open(args.spoken, "rb").read()).decode()}

    def post(c, item_id, body, extra):
        body = {"model": "d1-2b", "questions": {"sensitive": {"type": "noul", "instructions": instructions}}, **body}
        answer = "where" if "where" in body["questions"] else "sensitive"
        t = time.perf_counter()
        conns[c].request("POST", "/v1/systemone", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = conns[c].getresponse()
        data = json.loads(r.read())
        if r.status != 200:
            raise RuntimeError(f"{item_id}: {r.status} {data}")
        a = data["answers"][answer]
        value = ({"box": [a["box"][k] for k in ("left", "top", "right", "bottom")] if a.get("box") else None,
                  "found": a.get("found"),
                  "confidence": a.get("confidence")} if answer == "where" else {"p": a["noul"]})
        out[item_id] = {**value, "tokens": data["usage"]["input_tokens"],
                        "runtime_ms": data.get("runtime_ms"), "wall_ms": round((time.perf_counter() - t) * 1000), **extra}
        sizes[r.getheader("X-D1-Batch-Size")] += 1

    for k in range(0, len(items), args.concurrency):
        threads = [threading.Thread(target=post, args=(c, *item)) for c, item in enumerate(items[k:k + args.concurrency])]
        [t.start() for t in threads]
        [t.join() for t in threads]
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"scored {len(out)} -> {args.out}; batch sizes {dict(sizes)}")


if __name__ == "__main__":
    main()
