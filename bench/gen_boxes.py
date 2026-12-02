"""Synthetic pictures for d1's `box` question: thermal-camera frames (640x512, white hot: people, cars and animals
warm on a cool, noisy ground) and coloured shapes on a noisy, uneven background (640x480), each asked where one thing
is; some ask for a thing that is not there. The truth is each target's box as fractions of the picture. python bench/gen_boxes.py OUT_DIR (writes OUT_DIR/*.jpg and
OUT_DIR/boxes.json)."""
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(1203)
COLOURS = {"red": (214, 40, 40), "blue": (40, 90, 220), "yellow": (240, 200, 30), "green": (40, 160, 70),
           "orange": (245, 130, 30), "purple": (130, 60, 170), "white": (245, 245, 245), "black": (20, 20, 20)}
SHAPES = ("circle", "square", "triangle", "star")


def background(w, h):
    a, b = [tuple(rng.randrange(60, 200) for _ in range(3)) for _ in range(2)]
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        t = y / (h - 1)
        row = tuple(int(a[c] * (1 - t) + b[c] * t) for c in range(3))
        for x in range(0, w, 8):
            for dx in range(min(8, w - x)):
                px[x + dx, y] = row
    noise = Image.effect_noise((w, h), 40).convert("RGB")
    return Image.blend(img, noise, 0.25)


def draw(d, shape, box, colour):
    l, t, r, b = box
    if shape == "circle":
        d.ellipse(box, fill=colour)
    elif shape == "square":
        d.rectangle(box, fill=colour)
    elif shape == "triangle":
        d.polygon([((l + r) / 2, t), (r, b), (l, b)], fill=colour)
    else:
        cx, cy, ro = (l + r) / 2, (t + b) / 2, (r - l) / 2
        d.polygon([(cx + (ro if k % 2 == 0 else ro * 0.45) * math.sin(k * math.pi / 5),
                    cy - (ro if k % 2 == 0 else ro * 0.45) * math.cos(k * math.pi / 5)) for k in range(10)],
                  fill=colour)


def free_box(w, h, side, taken):
    for _ in range(200):
        l, t = rng.randrange(0, w - side), rng.randrange(0, h - side)
        box = (l, t, l + side, t + side)
        if all(box[2] < o[0] - 10 or box[0] > o[2] + 10 or box[3] < o[1] - 10 or box[1] > o[3] + 10 for o in taken):
            return box
    return None


def thermal_frame(w, h):
    """A white-hot frame: a cool ground with warmer patches and sensor noise, and up to three warm things."""
    img = Image.new("L", (w, h), rng.randrange(35, 70))
    d = ImageDraw.Draw(img)
    for _ in range(rng.randrange(3, 8)):  # warmer ground: roads, sunlit patches
        x, y, r = rng.randrange(w), rng.randrange(h), rng.randrange(30, 160)
        d.ellipse((x - r, y - r // 2, x + r, y + r // 2), fill=rng.randrange(55, 100))
    img = img.filter(ImageFilter.GaussianBlur(12))
    d = ImageDraw.Draw(img)
    things, taken = [], []
    for kind in rng.sample(["person", "car", "animal"], rng.randrange(1, 4)):
        size = int(h * rng.uniform(0.08, 0.3))
        bw, bh = {"person": (size * 0.4, size), "car": (size * 1.6, size * 0.7), "animal": (size * 1.2, size * 0.6)}[kind]
        box = free_box(w, h, int(max(bw, bh)) + 1, taken)
        if not box:
            continue
        taken.append(box)
        l, t = box[0], box[1]
        r, b = l + int(bw), t + int(bh)
        hot = rng.randrange(190, 250)
        if kind == "person":
            head = (r - l) * 0.55
            d.ellipse(((l + r - head) / 2, t, (l + r + head) / 2, t + head), fill=hot)
            d.rounded_rectangle((l, t + head * 0.9, r, b - (b - t) * 0.35), radius=(r - l) / 3, fill=hot - 10)
            d.rectangle((l + (r - l) * 0.15, b - (b - t) * 0.4, l + (r - l) * 0.45, b), fill=hot - 25)
            d.rectangle((l + (r - l) * 0.55, b - (b - t) * 0.4, l + (r - l) * 0.85, b), fill=hot - 25)
        elif kind == "car":
            d.rounded_rectangle((l, t + (b - t) * 0.3, r, b - (b - t) * 0.15), radius=(b - t) / 6, fill=hot - 60)
            d.rounded_rectangle((l + (r - l) * 0.25, t, l + (r - l) * 0.75, t + (b - t) * 0.45), radius=(b - t) / 8, fill=hot - 80)
            d.ellipse((l + (r - l) * 0.05, b - (b - t) * 0.35, l + (r - l) * 0.3, b), fill=hot)
            d.ellipse((r - (r - l) * 0.3, b - (b - t) * 0.35, r - (r - l) * 0.05, b), fill=hot)
            d.rectangle((l, t + (b - t) * 0.35, l + (r - l) * 0.15, t + (b - t) * 0.65), fill=hot)  # engine
        else:
            d.ellipse((l + (r - l) * 0.15, t + (b - t) * 0.2, r - (r - l) * 0.15, b - (b - t) * 0.35), fill=hot - 20)
            d.ellipse((r - (r - l) * 0.3, t, r, t + (b - t) * 0.45), fill=hot)
            for x0 in (0.22, 0.38, 0.58, 0.72):
                d.rectangle((l + (r - l) * x0, b - (b - t) * 0.45, l + (r - l) * (x0 + 0.06), b), fill=hot - 30)
        things.append((kind, (l, t, r, b)))
    img = img.filter(ImageFilter.GaussianBlur(1.2))
    noise = Image.effect_noise((w, h), 18)
    return Image.blend(img, noise, 0.12).convert("RGB"), things


items = []
for k in range(30):
    w, h = 640, 512
    img, things = thermal_frame(w, h)
    name = f"b{len(items):03d}-thermal-{w}x{h}.jpg"
    img.save(OUT / name, quality=90)
    kinds = {kind for kind, _ in things}
    if k % 5 == 4 and len(kinds) < 3:  # a thing that is not in the frame
        kind, truth = next(x for x in ("person", "car", "animal") if x not in kinds), None
    else:
        kind, box = things[0]
        truth = [round(box[0] / w, 4), round(box[1] / h, 4), round(box[2] / w, 4), round(box[3] / h, 4)]
    items.append({"id": f"b{len(items):03d}", "file": name, "size": [w, h], "truth": truth,
                  "question": f"Where is the {kind}?"})
for w, h in ((640, 480),):
    for k in range(20):
        img = background(w, h)
        d = ImageDraw.Draw(img)
        objects, taken = [], []
        names = rng.sample([(c, s) for c in COLOURS for s in SHAPES], 4)
        for colour, shape in names:
            side = int(min(w, h) * rng.uniform(0.06, 0.35))
            box = free_box(w, h, side, taken)
            if box:
                taken.append(box)
                objects.append((colour, shape, box))
                draw(d, shape, box, COLOURS[colour])
        img = img.filter(ImageFilter.GaussianBlur(0.6))
        name = f"b{len(items):03d}-{w}x{h}.jpg"
        img.save(OUT / name, quality=90)
        if k % 5 == 4:  # a shape that is not in the picture
            present = {(c, s) for c, s, _ in objects}
            colour, shape = next((c, s) for c in COLOURS for s in SHAPES if (c, s) not in present)
            truth = None
        else:
            colour, shape, box = objects[0]
            truth = [round(box[0] / w, 4), round(box[1] / h, 4), round(box[2] / w, 4), round(box[3] / h, 4)]
        items.append({"id": f"b{len(items):03d}", "file": name, "size": [w, h], "truth": truth,
                      "question": f"Where is the {colour} {shape}?"})
json.dump(items, open(OUT / "boxes.json", "w"), indent=1)
print(f"{len(items)} pictures, {sum(i['truth'] is None for i in items)} asking for an absent shape -> {OUT}")
