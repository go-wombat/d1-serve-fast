"""results/gpus.md from the runs in results/gpus/<GPU>/ (bench/run_gpu.sh): for every GPU, this server's defaults
(`release`) against the checkpoint's own engine (`stock`, BF16, eager) on the same GPU, then the other runs.
python bench/report.py"""
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GPUS = ROOT / "results" / "gpus"
SETS = (("texts", "200 texts"), ("border", "1,050 borderline texts"), ("border4", "the same, four at once"),
        ("long", "120 long documents"), ("pictures", "88 pictures"))


def load(gpu, run, test):
    path = gpu / f"{run}.{test}.json"
    return json.loads(path.read_text()) if path.exists() else None


def text(gpu, name):
    path = gpu / name
    return path.read_text().strip() if path.exists() else None


def ms(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:g}"


def decisions(reference, run):
    """Mean and largest change of P(yes) against the reference, and decisions on the other side of 0.5."""
    ids = [i for i in reference if i in run]
    d = [abs(run[i]["p"] - reference[i]["p"]) for i in ids]
    flips = sum((run[i]["p"] >= 0.5) != (reference[i]["p"] >= 0.5) for i in ids)
    return f"{statistics.mean(d):.4f} / {max(d):.3f} / {flips}"


def pictures_by_size(run):
    sizes = {}
    for v in list(run.values())[1:]:  # the first picture pays for the cold start
        sizes.setdefault(tuple(v["size"]), []).append(v["runtime_ms"])
    return {f"{w}×{h}": statistics.median(t) for (w, h), t in sorted(sizes.items(), key=lambda s: s[0][0] * s[0][1])}


def runs_of(gpu):
    """The runs besides stock and release, from their result files' names (RUN.TEST.json)."""
    tests = ("speed", "sweep", "texts", "border", "border4", "long", "pictures")
    names = {p.name.rsplit(".", 2)[0] for p in gpu.glob("*.json") if p.name.rsplit(".", 2)[1] in tests}
    return sorted(names - {"stock", "release"})


def section(gpu):
    row = text(gpu, "gpu.csv").splitlines()[1].split(", ")
    out = [f"## {row[0]}", "",
           f"Compute capability {row[1]}, {row[2]}, power limit {row[3]}; {text(gpu, 'host.txt').splitlines()[0]}. "
           f"Precision: {load(gpu, 'release', 'health')['precision']}. Pictures set `{text(gpu, 'pictures.sha256') or 'not recorded'}`."]
    warm = [f"{run} {text(gpu, run + '.warmup-s.txt')} s" + (f" (answering after {text(gpu, run + '.ready-s.txt')} s)"
                                                           if text(gpu, run + ".ready-s.txt") else "")
            for run in ["release"] + runs_of(gpu) if text(gpu, run + ".warmup-s.txt")]
    compiles = [f"{run} {text(gpu, run + '.recompiles.txt')}" for run in ["release"] + runs_of(gpu)
                if text(gpu, run + ".recompiles.txt")]
    out += ["", f"Warm-up from an empty compile cache: {', '.join(warm) or 'not measured'}. "
                f"Compiles after the warm-up in the stress test: {', '.join(compiles)}."]

    stock, release = load(gpu, "stock", "speed"), load(gpu, "release", "speed")
    out += ["", "| Request | Stock, server | Release, server | Stock, client | Release, client |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for k, v in stock["speed"].items():
        r = release["speed"][k]
        out.append(f"| Text, {v['tokens']:,} tokens | {ms(v['runtime_ms'])} | **{ms(r['runtime_ms'])}** | "
                   f"{ms(v['wall_ms'])} | **{ms(r['wall_ms'])}** |")
    for k, v in stock["burst"].items():
        r = release["burst"][k]
        out.append(f"| {k} texts at once, until all answered | | | {ms(v['median_ms'])} | **{ms(r['median_ms'])}** "
                   f"({ms(r['p10_ms'])}–{ms(r['p90_ms'])}) |")
    a, b = pictures_by_size(load(gpu, "stock", "pictures")), pictures_by_size(load(gpu, "release", "pictures"))
    for size in a:
        out.append(f"| Picture, {size} | {ms(a[size])} | **{ms(b[size])}** | | |")

    out += ["", "Decisions against the stock engine on this GPU: mean change of P(yes) / largest / decisions on the "
                "other side of 0.5.", "",
            "| " + " | ".join(["Set", "Release"] + runs_of(gpu)) + " |", "| --- |" + " ---: |" * (1 + len(runs_of(gpu)))]
    for name, label in SETS:
        reference = load(gpu, "stock", "border" if name == "border4" else name)
        cells = [decisions(reference, r) if (r := load(gpu, run, name)) else "" for run in ["release"] + runs_of(gpu)]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    if load(gpu, "stock", "border4"):
        out.append(f"| stock, four at once | {decisions(load(gpu, 'stock', 'border'), load(gpu, 'stock', 'border4'))} |"
                   + " |" * len(runs_of(gpu)))

    sweeps = {run: s for run in ["release"] + runs_of(gpu) if (s := load(gpu, run, "sweep"))}
    if sweeps:
        out += ["", "Lone texts by length (`bench/sweep.py`), server ms:", "",
                "| Tokens | " + " | ".join(sweeps) + " |", "| ---: |" + " ---: |" * len(sweeps)]
        for tokens in next(iter(sweeps.values())):
            out.append(f"| {int(tokens):,} | " + " | ".join(ms(s.get(tokens, float('nan'))) for s in sweeps.values())
                       + " |")
    speeds = {run: s for run in runs_of(gpu) if (s := load(gpu, run, "speed"))}
    if speeds:
        out += ["", "Other runs, server ms (bursts: client):", "",
                "| Request | Release | " + " | ".join(speeds) + " |", "| --- | ---: |" + " ---: |" * len(speeds)]
        for k, v in release["speed"].items():
            out.append(f"| {v['tokens']:,} tokens | {ms(v['runtime_ms'])} | "
                       + " | ".join(ms(s['speed'][k]['runtime_ms']) for s in speeds.values()) + " |")
        for k, v in release["burst"].items():
            out.append(f"| {k} at once | {ms(v['median_ms'])} | "
                       + " | ".join(ms(s['burst'][k]['median_ms']) for s in speeds.values()) + " |")

    kernels = text(gpu, "kernels.txt") or ""
    attention = re.search(r"language 13k tokens: (.*)", kernels)
    matmul = re.findall(r"(\d+) TFLOPS", kernels.split("for 6 s")[-1]) if "for 6 s" in kernels else []
    if attention:
        out += ["", f"`bench/kernels.py`: attention at 13k tokens, ms: {attention.group(1)}; "
                    f"the MLP matmul sustained for 6 s: {statistics.median(map(int, matmul)) if matmul else '?'} TFLOPS "
                    f"({'FP8' if 'FP8 rowwise' in kernels else 'BF16'})."]
    return "\n".join(out)


def main():
    gpus = sorted(p for p in GPUS.iterdir() if (p / "release.speed.json").exists())
    head = ["# Results by GPU", "",
            "Every GPU ran the same protocol: the same sets, scripts and settings, in the same order "
            "([bench/README.md](../bench/README.md#protocol)); the Runpod GPUs with the scripts `bench/run_gpu.sh` was "
            "made from, which did not record the pictures' checksum. **Stock** is the checkpoint's own engine as it ships "
            "(BF16, not compiled, no graphs) on the same GPU: the speed baseline and the reference for the decisions. "
            "**Release** is this server with its defaults. Medians; server: the server's own `runtime_ms`; client: "
            "until the client has the answer. Decisions compare within a GPU: the Runpod GPUs' pictures, drawn with "
            "other fonts, differ from the RTX PRO 2000's (the stock engine's answers on one picture by 0.13). Generated "
            "by `bench/report.py` from the files in [results/gpus/](gpus).", ""]
    (ROOT / "results" / "gpus.md").write_text("\n".join(head + ["\n\n".join(section(g) for g in gpus)]) + "\n")
    print("\n".join(g.name for g in gpus))


if __name__ == "__main__":
    main()
