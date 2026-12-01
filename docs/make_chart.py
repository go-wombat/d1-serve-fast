"""The README's speed chart, from the RTX PRO 2000's runs in results/gpus (bench/run_gpu.sh): for each kind of
request, how many times sooner the client has the answer than with the checkpoint's own engine on the same GPU.
Writes docs/speed-light.svg and docs/speed-dark.svg. python docs/make_chart.py"""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "gpus" / "rtx-pro-2000-blackwell"

THEMES = {  # GitHub's own light and dark page colors, so the chart sits on the page
    "light": {"bg": "#ffffff", "bar": "#0969da", "text": "#1f2328", "muted": "#59636e", "grid": "#d1d9e0"},
    "dark": {"bg": "#0d1117", "bar": "#4493f8", "text": "#f0f6fc", "muted": "#9198a1", "grid": "#3d444d"},
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def rows():
    before, after = (json.load(open(RUNS / f"{name}.speed.json")) for name in ("stock", "release"))
    out = []
    for words, label in (("5", "Short text, 54 tokens"), ("750", "Text, 829 tokens"), ("3000", "Text, 3,187 tokens"),
                         ("12000", "Text, 12,568 tokens")):
        out.append((label, before["speed"][words]["wall_ms"], after["speed"][words]["wall_ms"]))
    out.append(("4 texts at once", before["burst"]["4"]["median_ms"], after["burst"]["4"]["median_ms"]))

    def picture(name):
        runs = list(json.load(open(RUNS / f"{name}.pictures.json")).values())[1:]
        return statistics.median(v["wall_ms"] for v in runs if v["size"] == [1920, 1080])

    out.append(("Picture, 1920×1080", picture("stock"), picture("release")))
    return out


def ms(v):
    return f"{v / 1000:.2f} s" if v >= 1000 else f"{v:.0f} ms" if v >= 20 else f"{v:.1f} ms"


def svg(theme, data):
    c = THEMES[theme]
    width, left, right, top, row = 820, 200, 610, 92, 42
    height = top + row * len(data) + 34
    top_x = 5 * math.ceil(max(b / a for _, b, a in data) / 5 + 0.15)
    x = lambda v: left + (right - left) * v / top_x  # noqa: E731
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           f'role="img" aria-labelledby="t d" font-family="{FONT}">',
           '<title id="t">d1-serve-fast: how many times sooner the answer arrives</title>',
           '<desc id="d">' + "; ".join(f"{label}: {b / a:.1f} times faster, {ms(b)} before, {ms(a)} now"
                                       for label, b, a in data) + "</desc>",
           f'<rect width="{width}" height="{height}" fill="{c["bg"]}"/>',
           f'<text x="24" y="36" font-size="20" font-weight="600" fill="{c["text"]}">How many times sooner the answer '
           f'arrives</text>',
           f'<text x="24" y="60" font-size="13" fill="{c["muted"]}">d1-serve-fast against the checkpoint\'s engine '
           f'(BF16, eager), time until the client has the answer, RTX PRO 2000 Blackwell (70 W)</text>']
    for t in [1] + list(range(5, top_x + 1, 5)):
        out.append(f'<line x1="{x(t):.1f}" y1="{top - 10}" x2="{x(t):.1f}" y2="{top + row * len(data) - 8}" '
                   f'stroke="{c["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{x(t):.1f}" y="{top + row * len(data) + 10}" font-size="12" fill="{c["muted"]}" '
                   f'text-anchor="middle">{t}×</text>')
    for i, (label, before, after) in enumerate(data):
        y = top + i * row
        speedup = before / after
        end, h, r = x(speedup), 18, 4
        out.append(f'<text x="{left - 14}" y="{y + 13}" font-size="14" fill="{c["text"]}" '
                   f'text-anchor="end">{label}</text>')
        out.append(f'<path d="M{left},{y} H{end - r:.1f} A{r},{r} 0 0 1 {end:.1f},{y + r} V{y + h - r} '
                   f'A{r},{r} 0 0 1 {end - r:.1f},{y + h} H{left} Z" fill="{c["bar"]}"/>')
        out.append(f'<text x="{end + 10:.1f}" y="{y + 13}" font-size="14" fill="{c["text"]}" '
                   f'stroke="{c["bg"]}" stroke-width="6" stroke-linejoin="round" paint-order="stroke">'
                   f'<tspan font-weight="600">{speedup:.1f}×</tspan>'
                   f'<tspan fill="{c["muted"]}" font-size="13">   {ms(before)} → {ms(after)}</tspan></text>')
    out.append(f'<line x1="{left}" y1="{top - 10}" x2="{left}" y2="{top + row * len(data) - 8}" '
               f'stroke="{c["muted"]}" stroke-width="1"/>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    data = rows()
    for theme in THEMES:
        (ROOT / "docs" / f"speed-{theme}.svg").write_text(svg(theme, data))
    for label, before, after in data:
        print(f"{label}: {before:.1f} -> {after:.1f} ms, {before / after:.1f}x")
