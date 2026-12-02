"""Box answers (bench/score.py --boxes) against the truth, where the set has it (bench/gen_boxes.py), and against the first run: the IoU with
the true box where the shape is there, the share found (IoU >= 0.5), the absent shapes answered as absent, and how far
each run's boxes are from the first's.

    python bench/compare_boxes.py stock=runs/stock.boxes.json ours=runs/release.boxes.json
"""
import json
import sys


def iou(a, b):
    if not a or not b:  # no box answered
        return 0.0
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def present(v):
    found = v["found"]
    return found if isinstance(found, bool) else found >= 0.5


runs = [r.split("=", 1) for r in sys.argv[1:]]
data = {name: json.load(open(path)) for name, path in runs}
ref_name = runs[0][0]
ref = data[ref_name]
for name, run in data.items():
    there = [v for v in run.values() if v.get("truth")]
    absent = [v for v in run.values() if "truth" in v and not v["truth"]]
    ious = [iou(v["box"], v["truth"]) for v in there]
    line = f"{name:<10} {len(run)} pictures, found {sum(present(v) for v in run.values())}"
    if there:  # a set with the truth (bench/gen_boxes.py)
        line += (f"; IoU with the truth {sum(ious) / len(ious):.3f}, found {sum(i >= 0.5 for i in ious)}/{len(ious)}, "
                 f"absent answered absent {sum(not present(v) for v in absent)}/{len(absent)}")
    if name != ref_name:
        ids = [i for i in run if i in ref]
        both = [i for i in ids if present(run[i]) and present(ref[i])]  # where both found the thing
        to_ref = [iou(run[i]["box"], ref[i]["box"]) for i in both] or [1.0]
        edges = max((abs(a - b) for i in ids if run[i]["box"] and ref[i]["box"]
                     for a, b in zip(run[i]["box"], ref[i]["box"])), default=0.0)
        flips = sum(present(run[i]) != present(ref[i]) for i in ids)
        line += (f"; against {ref_name}, where both found it: IoU {sum(to_ref) / len(to_ref):.3f} (lowest "
                 f"{min(to_ref):.3f}); largest edge "
                 f"change {edges:.3f}, found differs on {flips}")
    print(line)
