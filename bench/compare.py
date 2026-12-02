"""Compare scored runs (bench/score.py) with a reference run, usually the unquantized BF16 model.

    python bench/compare.py results/runs/bf16.border.json old=results/runs/original.border.json \\
        new=results/runs/d1-serve-fast.border.json
    python bench/compare.py --speed old=results/runs/original.pictures.json new=results/runs/d1-serve-fast.pictures.json

Decisions: the mean and largest change of P(yes) against the reference, and the items on the other side of 0.5
("flips"), with the reference's P(yes) for each. --speed: the median server runtime per picture size, or per clip
length in 5-second steps.
"""
import argparse
import collections
import json


def decisions(reference, runs):
    ref = json.load(open(reference))
    near = sum(0.3 <= v["p"] <= 0.7 for v in ref.values())
    print(f"{len(ref)} items, {near} with the reference between 0.3 and 0.7")
    for name, path in runs:
        other = json.load(open(path))
        ids = [i for i in ref if i in other]
        d = sorted(abs(other[i]["p"] - ref[i]["p"]) for i in ids)
        flips = sorted(ref[i]["p"] for i in ids if (other[i]["p"] >= 0.5) != (ref[i]["p"] >= 0.5))
        nan = sum(other[i]["p"] != other[i]["p"] for i in ids)
        print(f"  {name:<16} mean |dp| {sum(d) / len(d):.4f}  p95 {d[int(0.95 * len(d))]:.4f}  max {d[-1]:.4f}  "
              f"flips {len(flips)}" + (f" (reference {flips[0]:.2f}-{flips[-1]:.2f})" if flips else "")
              + (f"  NaN {nan}" if nan else ""))


def speed(runs):
    table, sizes = {}, set()
    for name, path in runs:
        by = collections.defaultdict(list)
        for v in list(json.load(open(path)).values())[1:]:  # the first request may include a warm-up
            # a picture by its size, a clip by its length in 5-second steps
            by[tuple(v["size"]) if "size" in v else (int(v["seconds"] // 5 * 5), 0)].append(v["runtime_ms"])
        table[name] = {s: sorted(t)[len(t) // 2] for s, t in by.items()}
        sizes |= set(by)
    label = lambda s: f"{s[0]}x{s[1]}" if s[1] else f"{s[0]}-{s[0] + 5} s"
    print(f"{'input':<12}" + "".join(f"{n:>14}" for n, _ in runs))
    for s in sorted(sizes, key=lambda s: s[0] * (s[1] or 1)):
        print(f"{label(s):<12}" + "".join(f"{table[n].get(s, float('nan')):>11} ms" for n, _ in runs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("runs", nargs="+", help="[REFERENCE] NAME=PATH...")
    args = ap.parse_args()
    if args.speed:
        speed([r.split("=", 1) for r in args.runs])
    else:
        decisions(args.runs[0], [r.split("=", 1) for r in args.runs[1:]])


if __name__ == "__main__":
    main()
