"""Run once inside the loaded d1 worker, before accepting requests."""

import gc
import random
import statistics
import time

import torch

from d1_serve_fast.graphs import GraphPath

from .mapped import MappedRows


@torch.inference_mode()
def compare(model, original, checkpoint, texts, question):
    # Only short, single-question requests enter this experiment.
    buckets = [n for n in original.buckets if n <= 160]
    rows = MappedRows(checkpoint, max(buckets), original.device)
    trial = GraphPath(
        model,
        torch,
        buckets=buckets,
        lone_max=original.lone_max,
        max_rows=original.max_rows,
        text_rows=rows,
    )
    random.Random(12).shuffle(texts)
    times = [[], []]
    differences = []
    seen = set()
    flips = 0
    try:
        for i, text in enumerate(texts):
            scores = [None, None]
            for k in (i % 2, 1 - i % 2):
                path = (original, trial)[k]
                model.engine._slot_logits = path._slot_logits
                model.engine._readouts = path._readouts
                start = time.perf_counter()
                out = model.system_one(text, question)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                bucket = path.bucket(out["usage"]["input_tokens"])
                if k and (bucket is None or trial.replays != i + 1):
                    raise RuntimeError("Input outside the experiment")
                if bucket in seen:
                    times[k].append(elapsed)
                scores[k] = out["answers"]["q"]["noul"]
            seen.add(bucket)
            flips += (scores[0] >= 0.5) != (scores[1] >= 0.5)
            differences.append(abs(scores[0] - scores[1]))
        print(
            "Mapped rows",
            len(texts),
            "timed",
            len(times[0]),
            "median ms",
            [statistics.median(t) for t in times],
            "max delta",
            max(differences),
            "different",
            sum(d != 0 for d in differences),
            "threshold flips",
            flips,
            "replays",
            trial.replays,
        )
    finally:
        model.engine._slot_logits = original._slot_logits
        model.engine._readouts = original._readouts
    del trial, rows
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    import json
    from pathlib import Path

    from d1_serve_fast.server import WARM_QUESTION, main

    def run(model, graphs, checkpoint):
        data = json.loads(Path("data/texts.json").read_text())
        texts = [row["text"] for row in data if len(row["text"]) <= 400]
        compare(model, graphs, checkpoint, texts, WARM_QUESTION)

    main(run)
