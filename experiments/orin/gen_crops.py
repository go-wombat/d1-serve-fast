"""Thermal zoom-crops around a candidate: a 96-144 px window of a 640x512 white-hot frame, upscaled (bicubic) to
384x384, with a small flying wing in it or only clutter; and 2x2 mosaics of four 192x192 crops. Each asks where the
aircraft is; the truth is the wing's box as fractions.
python3 gen_crops.py OUT_DIR (writes OUT_DIR/*.png and OUT_DIR/boxes.json for bench/score.py --boxes)."""
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(1204)
QUESTION = "Where is the aircraft or drone?"
MOSAIC = "Four thermal crops in a 2x2 grid."


def window(side):
    """A side x side window of a white-hot scene: sky, maybe a horizon with ground clutter below."""
    sky = rng.randrange(40, 110)
    img = Image.new("L", (side, side), sky)
    d = ImageDraw.Draw(img)
    horizon = rng.choice([None, None, rng.randrange(side // 2, side)])
    if horizon is not None:
        d.rectangle((0, horizon, side, side), fill=rng.randrange(90, 150))
        for _ in range(rng.randrange(1, 5)):  # roads and buildings, some warm
            if rng.random() < 0.5:
                y = rng.randrange(horizon, side)
                d.line((0, y, side, y + rng.randrange(-20, 20)), fill=rng.randrange(120, 200), width=rng.randrange(1, 4))
            else:
                x, y = rng.randrange(side), rng.randrange(horizon, side)
                d.rectangle((x, y, x + rng.randrange(4, 18), y + rng.randrange(3, 12)), fill=rng.randrange(130, 230))
    if rng.random() < 0.3:  # an unrelated bright spot
        x, y, r = rng.randrange(side), rng.randrange(side), rng.uniform(1, 2.5)
        d.ellipse((x - r, y - r, x + r, y + r), fill=rng.randrange(200, 255))
    return img, horizon


def wing(d, cx, cy, span, bright):
    """A flying wing seen from below: swept wings and a pointed middle, dark with a hot spot, or bright."""
    sweep, chord = span * rng.uniform(0.25, 0.4), span * rng.uniform(0.12, 0.2)
    angle = rng.uniform(-0.5, 0.5)
    pts = [(0, -sweep * 0.6), (span / 2, sweep * 0.4), (span / 2 - chord * 0.6, sweep * 0.4 + chord * 0.5),
           (0, -sweep * 0.6 + chord * 1.4), (-span / 2 + chord * 0.6, sweep * 0.4 + chord * 0.5), (-span / 2, sweep * 0.4)]
    pts = [(cx + x * math.cos(angle) - y * math.sin(angle), cy + x * math.sin(angle) + y * math.cos(angle)) for x, y in pts]
    d.polygon(pts, fill=rng.randrange(200, 250) if bright else rng.randrange(10, 35))
    if not bright:  # the exhaust under the centre
        r = max(1.0, span * 0.06)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def crop(target, out_side):
    side = rng.randrange(96, 145)
    img, horizon = window(side)
    box = None
    if target:
        d = ImageDraw.Draw(img)
        span = rng.uniform(6, 40)
        limit = horizon if horizon is not None and horizon > side * 0.6 else side
        cx, cy = rng.uniform(span, side - span), rng.uniform(span, max(span + 1, limit - span))
        box = wing(d, cx, cy, span, bright=rng.random() < 0.35)
    img = img.filter(ImageFilter.GaussianBlur(0.7))
    noise = Image.effect_noise((side, side), 14)
    img = Image.blend(img, noise, 0.1).resize((out_side, out_side), Image.BICUBIC).convert("RGB")
    if box:
        box = [max(0.0, min(1.0, v / side)) for v in box]
    return img, box


items = []
for k in range(40):
    target = k % 4 != 3
    img, box = crop(target, 384)
    name = f"c{k:03d}.png"
    img.save(OUT / name)
    items.append({"id": f"c{k:03d}", "file": name, "size": [384, 384], "state": None,
                  "question": QUESTION, "truth": [round(v, 4) for v in box] if box else None})
for k in range(12):
    mosaic = Image.new("RGB", (384, 384))
    where = rng.randrange(4) if k % 4 != 3 else None
    truth = None
    for q in range(4):
        img, box = crop(q == where, 192)
        ox, oy = (q % 2) * 192, (q // 2) * 192
        mosaic.paste(img, (ox, oy))
        if box:
            truth = [round((ox + box[0] * 192) / 384, 4), round((oy + box[1] * 192) / 384, 4),
                     round((ox + box[2] * 192) / 384, 4), round((oy + box[3] * 192) / 384, 4)]
    name = f"m{k:03d}.png"
    mosaic.save(OUT / name)
    items.append({"id": f"m{k:03d}", "file": name, "size": [384, 384], "state": MOSAIC, "question": QUESTION, "truth": truth})
json.dump(items, open(OUT / "boxes.json", "w"), indent=1)
print(f"{len(items)} pictures ({sum(i['truth'] is None for i in items)} without a target) -> {OUT}")
