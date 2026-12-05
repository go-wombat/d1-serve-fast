"""Run inside Docker with duckdb installed.

python bench/typed_decisions.py /path/to/d1-text /models/checkpoint results.jsonl
Add --binary for one yes/no question per request. Compare binary runs separately.
"""
import argparse
import hashlib
import json
import math
import random
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

import duckdb

REV = "6e446bafd4e8031e7f60021dd79e49ab5cbb8fde"
URL = f"https://huggingface.co/datasets/LocalLLaMA/typed-decisions/resolve/{REV}/all/test-00000-of-00001.parquet"
SHA = "4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c"


def cases(binary):
    path = Path("/tmp") / f"typed-decisions-{REV}.parquet"
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError(f"Unexpected dataset checksum at {path}")
    jobs = []
    for row in duckdb.read_parquet(str(path)).project("id, workflow, state, questions, gold").fetchall():
        key, workflow, state, questions, gold = row
        questions = json.loads(questions)
        groups = [{k: q} for k, q in questions.items() if q["type"] == "noul"] if binary else [questions]
        for group in groups:
            body = json.dumps(dict(state=json.loads(state), questions=group))
            jobs.append((key, workflow, body, json.loads(gold), list(group)))
    if len(jobs) != (600 if binary else 400):
        raise ValueError("Unexpected test split")
    random.Random(13).shuffle(jobs)
    return jobs


def score(answer, gold):
    # Match the dataset scorer, including its tie order and KL floor.
    target = gold["probabilities"]
    if gold["type"] == "noul" and "noul" in answer:
        p = answer["noul"]
        probs = {"false": 1 - p, "true": p}
    else:
        probs = answer["probabilities"]
    if set(probs) != set(target) or any(not 0 <= p <= 1 for p in probs.values()):
        raise ValueError(f"Invalid distribution {probs} for {list(target)}")
    total = sum(probs.values())
    pred = {k: probs[k] / total for k in target}
    label = max(pred, key=pred.get)
    return dict(type=gold["type"], probabilities=pred, label=label,
                correct=label == max(target, key=target.get), confidence=pred[label],
                kl=sum(g * math.log(g / max(pred[k], 1e-9)) for k, g in target.items() if g),
                brier=sum((pred[k] - g) ** 2 for k, g in target.items()))


def summary(rows):
    bins = [0.0] * 10
    for r in rows:
        bins[min(9, int(10 * r["confidence"]))] += r["correct"] - r["confidence"]
    return dict(decisions=len(rows), accuracy=statistics.mean(r["correct"] for r in rows),
                kl=statistics.mean(r["kl"] for r in rows), brier=statistics.mean(r["brier"] for r in rows),
                ece=sum(map(abs, bins)) / len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    parser.add_argument("--binary", action="store_true")
    args = parser.parse_args()
    jobs = cases(args.binary)
    times, rows = [], []
    with open(args.output, "w") as out, subprocess.Popen(
        [args.engine, args.checkpoint], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            for i, (key, workflow, body, gold, names) in enumerate(jobs[:8] + jobs):
                start = time.perf_counter_ns()
                proc.stdin.write(body + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                ms = (time.perf_counter_ns() - start) / 1e6
                reply = json.loads(line)
                if "answers" not in reply:
                    raise ValueError(reply)
                if i < 8:
                    continue
                times.append(ms)
                for name in names:
                    row = dict(id=key, workflow=workflow, question=name, request_ms=ms,
                               tokens=reply["usage"]["input_tokens"],
                               **score(reply["answers"][name], gold[name]))
                    rows.append(row)
                    print(json.dumps(row), file=out)
        finally:
            proc.terminate()
    print(json.dumps(dict(requests=len(times), median_ms=statistics.median(times),
                          mean_ms=statistics.mean(times), **summary(rows))))


if __name__ == "__main__":
    main()
