"""A 10x10 grid of SDXL-Turbo feedbacks on one 5120 canvas, whose cells merge and split.

uv run legacy/flock.py out/flock/run1            # 360 generations = 30 s at 12fps
uv run legacy/flock.py out/flock/run1 --dry      # only draw the merge/split plan

The canvas itself is the feedback state. Every generation each block (1x1 up to 10x10 cells) is cut out,
re-read by the model as one picture and put back, so a merge fuses the birds it contains, and a split
hands each cell a piece of the big picture to grow from.
"""
import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

GRID, CELL = 10, 512
SIZE = GRID * CELL
BATCH = {1: 12, 2: 3, 3: 1}
BIG, BIG_END = 258, 278  # the whole dome is one picture between these generations


def visible(r, c, k=1):
    """Does this block touch the dome circle?"""
    near = [min(abs(v - 5), abs(v + k - 5)) if not v < 5 < v + k else 0 for v in (r, c)]
    return near[0] ** 2 + near[1] ** 2 < 25 - 1e-6


def mood(g):
    """(share of the dome that should be merged, block sizes to choose from) at generation g."""
    if g < 40: return 0, []
    if g < 100: return 0.15 + 0.5 * (g - 40) / 60, [2, 2, 2, 3]
    if g < 150: return 0.65, [2, 2, 3, 3]
    if g < 185: return 0.12, [2]
    if g < 232: return 0.2 + 0.6 * (g - 185) / 47, [2, 3, 3, 4]
    if g < 300: return 0, []
    return 0.3, [2, 2, 3]


def plan(n, seed):
    """The list of blocks (row, column, size) for every generation."""
    rng = random.Random(seed)
    blocks = [dict(r=r, c=c, k=1, age=99, life=0) for r in range(GRID) for c in range(GRID)]
    out = []

    def merge(r, c, k, life):
        inside = [b for b in blocks if r < b["r"] + b["k"] and b["r"] < r + k and c < b["c"] + b["k"] and b["c"] < c + k]
        whole = all(b["r"] >= r and b["c"] >= c and b["r"] + b["k"] <= r + k and b["c"] + b["k"] <= c + k for b in inside)
        if not whole or any(b["k"] >= k or b["age"] < 8 for b in inside):
            return False
        for b in inside:
            blocks.remove(b)
        blocks.append(dict(r=r, c=c, k=k, age=0, life=life))
        return True

    def split(b):
        blocks.remove(b)
        blocks.extend(dict(r=b["r"] + i, c=b["c"] + j, k=1, age=0, life=0) for i in range(b["k"]) for j in range(b["k"]))

    for g in range(n):
        for b in [b for b in blocks if b["k"] > 1 and b["age"] >= b["life"]]:
            split(b)
        share, sizes = mood(g)
        for _ in range(60):
            if not sizes or sum(b["k"] ** 2 for b in blocks if b["k"] > 1) >= share * GRID**2:
                break
            k = rng.choice(sizes)
            r, c = rng.randint(0, GRID - k), rng.randint(0, GRID - k)
            if (r + k / 2 - 5) ** 2 + (c + k / 2 - 5) ** 2 < 20 and merge(r, c, k, rng.randint(14, 42)):
                break  # at most one merge per generation, so they ripple instead of jumping together
        # Build-up to one picture: the four quarters one after another, then everything.
        for start, r, c in ((234, 0, 0), (239, 5, 5), (244, 0, 5), (249, 5, 0)):
            if g == start:
                for b in [b for b in blocks if b["k"] < 5 and b["k"] > 1 and r < b["r"] + b["k"] and b["r"] < r + 5
                          and c < b["c"] + b["k"] and b["c"] < c + 5]:
                    split(b)
                for b in blocks:
                    b["age"] = max(b["age"], 8)
                assert merge(r, c, 5, 99)
        if g == BIG:
            for b in blocks:
                b["age"] = 99
            assert merge(0, 0, 10, BIG_END - BIG)
        out.append([(b["r"], b["c"], b["k"]) for b in blocks])
        for b in blocks:
            b["age"] += 1
    return out


def draw(layouts, path):
    gens = range(0, len(layouts), 15)
    sheet = Image.new("RGB", (8 * 210, (len(gens) + 7) // 8 * 225), "black")
    d = ImageDraw.Draw(sheet)
    tint = {1: "#444", 2: "#7a7", 3: "#cc5", 4: "#e83", 5: "#e44", 10: "#a4e"}
    for i, g in enumerate(gens):
        x, y = i % 8 * 210, i // 8 * 225
        for r, c, k in layouts[g]:
            if visible(r, c, k):
                d.rectangle((x + c * 20, y + r * 20, x + (c + k) * 20 - 2, y + (r + k) * 20 - 2), fill=tint[k])
        d.text((x + 2, y + 203), f"{g / 12:.1f}s", fill="white")
    sheet.save(path)


class Reader:
    """Re-reads pictures of any block size with Turbo; blocks over 3x3 are read at 1024 and enlarged."""

    def __init__(self, strength, seed):
        from spandrel import ModelLoader

        from feedback import load

        step = load("turbo")
        self.pipe, self.cond, self.strength = step.pipe, step.cond, strength
        self.gen = torch.Generator("cuda").manual_seed(seed)
        self.esrgan = ModelLoader(device="cuda").load_from_file("out/weights/RealESRGAN_x4plus.pth").eval().half()

    def read(self, x):
        n = len(x)
        return self.pipe(
            image=x, strength=self.strength, num_inference_steps=4, generator=self.gen, output_type="pt", guidance_scale=1.0,
            prompt_embeds=self.cond["prompt_embeds"].repeat(n, 1, 1),
            pooled_prompt_embeds=self.cond["pooled_prompt_embeds"].repeat(n, 1),
        ).images.float().clamp(0, 1)

    def enlarge(self, x, pad=32, t=512):
        """Real-ESRGAN 4x in overlapping tiles."""
        out = torch.zeros(1, 3, x.shape[2] * 4, x.shape[3] * 4, device="cuda")
        p = F.pad(x, (pad,) * 4, mode="reflect").half()
        for r in range(0, x.shape[2], t):
            for c in range(0, x.shape[3], t):
                y = self.esrgan(p[:, :, r:r + t + 2 * pad, c:c + t + 2 * pad]).float()
                out[:, :, r * 4:(r + t) * 4, c * 4:(c + t) * 4] = y[:, :, pad * 4:-pad * 4, pad * 4:-pad * 4]
        return out.clamp(0, 1)

    @torch.inference_mode()
    def __call__(self, x, k):
        if k <= 3:
            return self.read(x)
        y = self.enlarge(self.read(F.interpolate(x, size=1024, mode="area")))
        return F.interpolate(y, size=k * CELL, mode="bicubic", antialias=True).clamp(0, 1)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("--n", type=int, default=360)
    a.add_argument("--start", type=int, default=0, help="first generation of the plan to run (for tests)")
    a.add_argument("--strength", type=float, default=0.75)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--dry", action="store_true")
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    layouts = plan(360, a.seed)
    (a.out / "plan.json").write_text(json.dumps(layouts))
    draw(layouts, a.out / "plan.png")
    if a.dry:
        raise SystemExit

    torch.cuda.set_per_process_memory_fraction(0.95)
    reader = Reader(a.strength, a.seed)
    noise = torch.rand(GRID**2, 3, 16, 16, device="cuda", generator=reader.gen)
    cells = F.interpolate(noise, size=CELL, mode="bicubic").clamp(0, 1)
    canvas = cells.view(GRID, GRID, 3, CELL, CELL).permute(2, 0, 3, 1, 4).reshape(3, SIZE, SIZE)
    canvas = (canvas * 255).byte()
    v = (torch.arange(SIZE, device="cuda") + 0.5) / SIZE * 2 - 1
    circle = ((1 - (v[None] ** 2 + v[:, None] ** 2).sqrt()) * SIZE / 2 + 0.5).clamp(0, 1)
    pool, jobs = ThreadPoolExecutor(4), []

    def save(i):
        im = (canvas * circle + 0.5).byte().permute(1, 2, 0).contiguous().cpu().numpy()
        jobs.append(pool.submit(lambda: Image.fromarray(im).save(a.out / f"{i:04d}.jpg", quality=95, subsampling=0)))
        if len(jobs) > 8:
            jobs.pop(0).result()

    for i, blocks in enumerate(layouts[a.start:a.start + a.n]):
        t = time.time()
        # Cells outside the circle only need the first few generations, so merges never swallow raw noise.
        todo = [b for b in blocks if i < 8 or visible(*b)]
        for k in sorted({b[2] for b in todo}):
            same, size = [b for b in todo if b[2] == k], k * CELL
            for s in range(0, len(same), BATCH.get(k, 1)):
                part = same[s:s + BATCH.get(k, 1)]
                x = torch.stack([canvas[:, r * CELL:r * CELL + size, c * CELL:c * CELL + size] for r, c, _ in part])
                y = (reader(x.float() / 255, k) * 255 + 0.5).byte()
                for (r, c, _), im in zip(part, y):
                    canvas[:, r * CELL:r * CELL + size, c * CELL:c * CELL + size] = im
        save(i)
        if i % 10 == 0 or i < 3:
            print(f"{i} blocks={len(todo)} {time.time() - t:.1f}s vram={torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
    for j in jobs:
        j.result()
    print("done", flush=True)
