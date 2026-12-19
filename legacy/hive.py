"""Honeycomb version of flock.py: every bird lives behind a hexagon, and hexagons merge and split.

uv run legacy/hive.py out/flock/hive1            # 360 generations = 30 s at 12fps, flat 5120 fulldome circle
uv run legacy/hive.py out/flock/hive1 --dry      # only draw the merge/split plan

Each block (1, 3, 7, 19 or 37 hexagons, or the whole dome) keeps its own square feedback picture, big enough to
cover its outline; the hexagons are the window that cuts it. A new block starts from what is on the canvas.
"""
import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from flock import BIG, BIG_END, Reader, mood

SIZE = 5120
HIGH = 512  # corner to corner, so a single hexagon is cut from a native 512 picture
WIDE = HIGH * math.sqrt(3) / 2
# Side of the square picture of each block, and the size the model reads it at (the rest is Real-ESRGAN).
SIDE = {1: (512, 512), 3: (896, 896), 7: (1344, 1344), 19: (2240, 1024), 37: (3136, 1024), 0: (5120, 1024)}


def centre(q, r):
    return SIZE / 2 + WIDE * (q + r / 2), SIZE / 2 + HIGH * 0.75 * r


def touches(q, r):
    """Does this hexagon reach into the dome circle?"""
    x, y = centre(q, r)
    corners = [(x + HIGH / 2 * math.sin(a * math.pi / 3), y + HIGH / 2 * math.cos(a * math.pi / 3)) for a in range(6)]
    best = 1e9
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        ax, ay, bx, by = ax - SIZE / 2, ay - SIZE / 2, bx - SIZE / 2, by - SIZE / 2
        t = max(0, min(1, -(ax * (bx - ax) + ay * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2)))
        best = min(best, math.hypot(ax + t * (bx - ax), ay + t * (by - ay)))
    return best < SIZE / 2


HEXES = [(q, r) for q in range(-12, 13) for r in range(-9, 10) if touches(q, r)]


def shape(q, r, n):
    if n == 3:
        return [(q, r), (q + 1, r), (q, r + 1)]
    ring = {7: 1, 19: 2, 37: 3}[n]
    return [(q + a, r + b) for a in range(-ring, ring + 1) for b in range(-ring, ring + 1) if abs(a + b) <= ring]


def plan(n, seed):
    """Blocks per generation as (id, kind, hexes); kind 0 is the whole dome."""
    rng = random.Random(seed)
    home, count = set(HEXES), 0
    blocks, out = [], []

    def add(kind, hexes, life=0):
        nonlocal count
        blocks.append(dict(id=count, kind=kind, hexes=hexes, age=0, life=life))
        count += 1

    def split(b):
        blocks.remove(b)
        for h in b["hexes"]:
            add(1, [h])

    def merge(kind, hexes, life, force=False):
        hexes = [h for h in hexes if h in home]
        want = set(hexes)
        hit = [b for b in blocks if want & set(b["hexes"])]
        if not force and any(not want >= set(b["hexes"]) or b["kind"] >= kind or b["age"] < 8 for b in hit):
            return False
        for b in hit:
            blocks.remove(b)
            for h in set(b["hexes"]) - want:
                add(1, [h])
        add(kind, hexes, life)
        return True

    for h in HEXES:
        add(1, [h])
    for b in blocks:
        b["age"] = 99
    for g in range(n):
        for b in [b for b in blocks if b["kind"] != 1 and b["age"] >= b["life"]]:
            split(b)
        share, sizes = mood(g)
        for _ in range(80):
            if not sizes or sum(len(b["hexes"]) for b in blocks if b["kind"] != 1) >= share * len(HEXES):
                break
            kind = {2: 3, 3: 7, 4: 19}[rng.choice(sizes)]
            spot = rng.choice(HEXES)
            if sum(h in home for h in shape(*spot, kind)) >= 0.7 * kind and merge(kind, shape(*spot, kind), rng.randint(14, 42)):
                break  # at most one merge per generation
        for start, q, r in ((234, 3, -4), (240, 0, 3), (246, -4, 0)):
            if g == start:
                merge(37, shape(q, r, 37), 99, force=True)
        if g == BIG:
            merge(0, HEXES, BIG_END - BIG, force=True)
        out.append([(b["id"], b["kind"], b["hexes"]) for b in blocks])
        for b in blocks:
            b["age"] += 1
    return out


def hexagon(h, scale=1, inset=0):
    x, y = centre(*h)
    R = HIGH / 2 - inset
    return [((x + R * math.sin(a * math.pi / 3)) * scale, (y + R * math.cos(a * math.pi / 3)) * scale) for a in range(6)]


def draw(layouts, path):
    gens = range(0, len(layouts), 15)
    sheet = Image.new("RGB", (8 * 210, (len(gens) + 7) // 8 * 225), "black")
    tint = {1: "#444", 3: "#7a7", 7: "#cc5", 19: "#e83", 37: "#e44", 0: "#a4e"}
    for i, g in enumerate(gens):
        im = Image.new("RGB", (800, 800))
        d = ImageDraw.Draw(im)
        for _, kind, hexes in layouts[g]:
            for h in hexes:
                d.polygon(hexagon(h, 800 / SIZE, 12), fill=tint[kind])
        disc = Image.new("L", (800, 800))
        ImageDraw.Draw(disc).ellipse((0, 0, 799, 799), fill=255)
        x, y = i % 8 * 210, i // 8 * 225
        sheet.paste(Image.composite(im, Image.new("RGB", im.size), disc).resize((200, 200), Image.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x + 2, y + 203), f"{g / 12:.1f}s", fill="white")
    sheet.save(path)


class Block:
    def __init__(self, kind, hexes, owner):
        """owner: for every pixel of the padded canvas, which hexagon it belongs to."""
        self.kind, (side, self.read) = kind, SIDE[kind]
        if kind == 0:
            cx = cy = SIZE / 2
        else:  # centred on the part that is inside the dome
            xs, ys = zip(*(centre(*h) for h in hexes))
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        self.x, self.y, self.side = round(cx - side / 2) + PAD, round(cy - side / 2) + PAD, side
        ids = torch.tensor([INDEX[h] for h in hexes], device="cuda")
        self.mask = torch.isin(self.cut(owner), ids)
        self.picture = None

    def cut(self, canvas):
        return canvas[..., self.y:self.y + self.side, self.x:self.x + self.side]


PAD = 1024
INDEX = {h: i for i, h in enumerate(HEXES)}


def owners():
    """Nearest hexagon centre per pixel: exactly the honeycomb."""
    n = SIZE + 2 * PAD
    v = torch.arange(n, device="cuda", dtype=torch.float32) - PAD + 0.5
    best = torch.full((n, n), 1e12, device="cuda")
    who = torch.full((n, n), -1, device="cuda", dtype=torch.int16)
    # Hexagons outside the dome still claim their own ground, so edge cells keep their true outline.
    for q in range(-18, 19):
        for r in range(-12, 13):
            x, y = centre(q, r)
            x0, x1 = (int(max(0, min(n, x + PAD + s * HIGH * 0.6))) for s in (-1, 1))
            y0, y1 = (int(max(0, min(n, y + PAD + s * HIGH * 0.6))) for s in (-1, 1))
            if x0 >= x1 or y0 >= y1:
                continue
            d = (v[None, x0:x1] - x) ** 2 + (v[y0:y1, None] - y) ** 2
            near = d < best[y0:y1, x0:x1]
            best[y0:y1, x0:x1][near] = d[near]
            who[y0:y1, x0:x1][near] = INDEX.get((q, r), -1)
    return who


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("--n", type=int, default=360)
    a.add_argument("--start", type=int, default=0, help="first generation of the plan to run (for tests)")
    a.add_argument("--strength", type=float, default=0.75)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--batch", type=int, default=12)
    a.add_argument("--dry", action="store_true")
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    layouts = plan(360, a.seed)
    (a.out / "plan.json").write_text(json.dumps(layouts))
    draw(layouts, a.out / "plan.png")
    print(len(HEXES), "hexagons", flush=True)
    if a.dry:
        raise SystemExit

    torch.cuda.set_per_process_memory_fraction(0.95)
    reader = Reader(a.strength, a.seed)

    def read(x, kind):
        side, size = SIDE[kind]
        if size == side:
            return reader.read(x)
        y = reader.enlarge(reader.read(F.interpolate(x, size=size, mode="area")))
        return F.interpolate(y, size=side, mode="bicubic", antialias=True).clamp(0, 1)

    full = SIZE + 2 * PAD
    noise = torch.rand(1, 3, full // 32, full // 32, device="cuda", generator=reader.gen)
    canvas = (F.interpolate(noise, size=full, mode="bicubic").clamp(0, 1)[0] * 255).byte()
    owner = owners()
    v = (torch.arange(SIZE, device="cuda") + 0.5) / SIZE * 2 - 1
    circle = ((1 - (v[None] ** 2 + v[:, None] ** 2).sqrt()) * SIZE / 2 + 0.5).clamp(0, 1)
    pool, jobs, live = ThreadPoolExecutor(4), [], {}

    def save(i):
        im = (canvas[:, PAD:-PAD, PAD:-PAD] * circle + 0.5).byte().permute(1, 2, 0).contiguous().cpu().numpy()
        jobs.append(pool.submit(lambda: Image.fromarray(im).save(a.out / f"{i:04d}.jpg", quality=95, subsampling=0)))
        if len(jobs) > 8:
            jobs.pop(0).result()

    with torch.inference_mode():
        for i, layout in enumerate(layouts[a.start:a.start + a.n]):
            t = time.time()
            now = {}
            for id_, kind, hexes in layout:
                b = live.get(id_)
                if b is None:
                    b = Block(kind, hexes, owner)
                    b.picture = b.cut(canvas).clone()
                now[id_] = b
            live = now
            for kind in sorted({b.kind for b in live.values()}):
                same = [b for b in live.values() if b.kind == kind]
                batch = {1: a.batch, 3: max(1, a.batch // 3)}.get(kind, 1)
                for s in range(0, len(same), batch):
                    part = same[s:s + batch]
                    y = (read(torch.stack([b.picture for b in part]).float() / 255, kind) * 255 + 0.5).byte()
                    for b, im in zip(part, y):
                        b.picture = im
                        b.cut(canvas)[:, b.mask] = im[:, b.mask]
            save(i)
            if i % 10 == 0 or i < 3:
                print(f"{i} blocks={len(live)} {time.time() - t:.1f}s vram={torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
    for j in jobs:
        j.result()
    print("done", flush=True)
