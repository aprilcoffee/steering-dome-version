"""Merging and splitting feedback mosaic for any model, in squares or hexagons, saved at 1920.

uv run legacy/mosaic.py out/mosaic/sd15_square --model sd15 --shape square --strength 0.6 --steps 55
uv run legacy/mosaic.py out/mosaic/x --shape hex --dry      # only draw the merge/split plan

Every block, single or merged, is its own 512x512 feedback: the model never sees another size, so all models and
all blocks are comparable. Only the display is scaled: singles are shrunk (6x6 squares = 320 px, 37 hexagons =
384 px high at 1920), merged blocks enlarged (with Real-ESRGAN when that is more than 1.3x).
"""
import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from flock import BIG, BIG_END, Reader, mood

READ, CELL, SAVE, PAD, WHOLE = 512, 512, 1920, 1024, 99
WIDE = CELL * math.sqrt(3) / 2
SD = {"sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5", "sd21": "sd2-community/stable-diffusion-2-1-base",
      "sdturbo": "stabilityai/sd-turbo"}
MODELS = [*SD, "turbo", "sdxl", "refiner", "sana"]
BATCHES = (12, 4)  # only these batch sizes ever run, so compiled models are not recompiled


class Squares:
    size = 6 * CELL  # working canvas
    side = {1: 512, 2: 1024, 3: 1536, 4: 2048, WHOLE: size}
    kinds = {2: 2, 3: 3, 4: 4}  # mood size -> kind of block
    finale = [(234, 3, (0, 0)), (239, 3, (3, 3)), (244, 3, (0, 3)), (249, 3, (3, 0))]
    cells = [(r, c) for r in range(6) for c in range(6)]

    @staticmethod
    def centre(cell):
        return (cell[1] + 0.5) * CELL, (cell[0] + 0.5) * CELL

    @staticmethod
    def block(cell, k):
        return [(cell[0] + i, cell[1] + j) for i in range(k) for j in range(k)]

    @classmethod
    def outline(cls, cell, inset):
        (x, y), h = cls.centre(cell), CELL / 2 - inset
        return [(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]


class Hexagons:
    size = 5 * CELL
    side = {1: 512, 3: 896, 7: 1344, 19: 2240, WHOLE: size}
    kinds = {2: 3, 3: 7, 4: 19}
    finale = [(234, 7, (1, -2)), (240, 7, (0, 1)), (246, 7, (-2, 0))]

    @staticmethod
    def centre(cell):
        return Hexagons.size / 2 + WIDE * (cell[0] + cell[1] / 2), Hexagons.size / 2 + CELL * 0.75 * cell[1]

    @staticmethod
    def block(cell, n):
        q, r = cell
        if n == 3:
            return [(q, r), (q + 1, r), (q, r + 1)]
        ring = {7: 1, 19: 2}[n]
        return [(q + a, r + b) for a in range(-ring, ring + 1) for b in range(-ring, ring + 1) if abs(a + b) <= ring]

    @classmethod
    def outline(cls, cell, inset):
        (x, y), R = cls.centre(cell), CELL / 2 - inset
        return [(x + R * math.sin(a * math.pi / 3), y + R * math.cos(a * math.pi / 3)) for a in range(6)]


def in_dome(shape, cell):
    """Does this cell reach into the circle? (closest point of its outline to the centre)"""
    pts = [(x - shape.size / 2, y - shape.size / 2) for x, y in shape.outline(cell, 0)]
    for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
        t = max(0, min(1, -(ax * (bx - ax) + ay * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2)))
        if math.hypot(ax + t * (bx - ax), ay + t * (by - ay)) < shape.size / 2 - 2:
            return True
    return False


Hexagons.cells = [(q, r) for q in range(-8, 9) for r in range(-5, 6) if in_dome(Hexagons, (q, r))]


def plan(shape, n, seed):
    """Blocks per generation as (id, kind, cells)."""
    rng = random.Random(seed)
    home, count = set(shape.cells), 0
    blocks, out = [], []

    def add(kind, cells, life=0, age=0):
        nonlocal count
        blocks.append(dict(id=count, kind=kind, cells=cells, age=age, life=life))
        count += 1

    def merge(kind, cells, life, force=False):
        cells = [c for c in cells if c in home]
        want = set(cells)
        hit = [b for b in blocks if want & set(b["cells"])]
        if not force and any(not want >= set(b["cells"]) or b["kind"] >= kind or b["age"] < 8 for b in hit):
            return False
        for b in hit:
            blocks.remove(b)
            for c in set(b["cells"]) - want:
                add(1, [c])
        add(kind, cells, life)
        return True

    for c in shape.cells:
        add(1, [c], age=99)
    for g in range(n):
        for b in [b for b in blocks if b["kind"] != 1 and b["age"] >= b["life"]]:
            blocks.remove(b)
            for c in b["cells"]:
                add(1, [c])
        share, sizes = mood(g)
        # Far fewer cells than the 5120 version, so at most one merge every third generation.
        for _ in range(60 if g % 3 == 0 else 0):
            if not sizes or sum(len(b["cells"]) for b in blocks if b["kind"] != 1) >= share * len(home):
                break
            kind = shape.kinds[rng.choice(sizes)]
            cells = shape.block(rng.choice(shape.cells), kind)
            inside = sum(c in home for c in cells)
            if inside >= (1 if shape is Squares else 0.7) * len(cells) and merge(kind, cells, rng.randint(14, 42)):
                break
        for start, kind, cell in shape.finale:
            if g == start:
                merge(kind, shape.block(cell, kind), 99, force=True)
        if g == BIG:
            merge(WHOLE, shape.cells, BIG_END - BIG, force=True)
        out.append([(b["id"], b["kind"], b["cells"]) for b in blocks])
        for b in blocks:
            b["age"] += 1
    return out


NEIGHBOURS = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
# Slow plan for hexagons: (generation, mover, what, kind, generations between moves). Only one or two merged
# blocks at a time; each one walks one cell at a time across the dome, and grows or shrinks in place.
CALM = [
    (36, "a", "on", 7, 18),     # 3 s: the first 7-block appears and starts walking
    (96, "b", "on", 3, 14),     # 8 s: a small 3-block joins
    (150, "c", "on", 7, 20),    # 12.5 s: a second 7-block
    (204, "b", "off", 0, 0),    # 17 s: the small one dissolves
    (240, "b", "on", 3, 14),    # 20 s: and comes back elsewhere
    (300, "c", "off", 0, 0),    # 25 s
    (348, "a", "off", 0, 0),    # 29 s
]


def plan_calm(shape, n, seed, carry=False):
    """Blocks per generation as (id, kind, cells), with slowly walking merged blocks (hexagons only).

    carry: a walking block keeps its id (and so its picture) instead of restarting at every step."""
    rng = random.Random(seed)
    home = set(shape.cells)
    fits = {k: [c for c in shape.cells if all(x in home for x in shape.block(c, k))] for k in (3, 7, 19)}
    count = 0

    def new_id():
        nonlocal count
        count += 1
        return count

    single = {c: new_id() for c in shape.cells}
    movers, out, waiting = {}, [], set()

    def taken(name):
        return {c for m, v in movers.items() if m != name for c in shape.block(v["at"], v["kind"])}

    def place(name, kind, near=None):
        """A free position for this block, near a given cell if possible."""
        free = [c for c in fits[kind] if not set(shape.block(c, kind)) & taken(name)]
        if not free:
            return None
        if near is None:
            return rng.choice(free)
        return min(free, key=lambda c: (c[0] - near[0]) ** 2 + (c[1] - near[1]) ** 2 + (c[0] - near[0]) * (c[1] - near[1]) + rng.random() * 0.1)

    for g in range(n):
        for start, name, what, kind, every in CALM:
            if g < start or (g > start and not (what == "on" and name not in movers and name in waiting)):
                continue
            waiting.discard(name)
            if what == "on":
                at = place(name, kind)
                if at is None:
                    waiting.add(name)  # no room yet: try again next generation
                else:
                    movers[name] = dict(at=at, kind=kind, every=every, next=g + every, id=new_id(), dir=rng.randrange(6))
            elif what == "grow" and name in movers:
                at = place(name, kind, near=movers[name]["at"])
                if at is not None:
                    movers[name].update(at=at, kind=kind, every=every, next=g + every, id=new_id())
            elif what == "off":
                movers.pop(name, None)
        for name, m in movers.items():
            if g < m["next"]:
                continue
            m["next"] = g + m["every"]
            # Keep going the same way if possible, else turn a little, else stay.
            for turn in [0, 1, -1, 2, -2, 3]:
                d = (m["dir"] + turn) % 6
                to = (m["at"][0] + NEIGHBOURS[d][0], m["at"][1] + NEIGHBOURS[d][1])
                if to in fits[m["kind"]] and not set(shape.block(to, m["kind"])) & taken(name) and (turn == 0 or rng.random() < 0.8):
                    m.update(at=to, dir=d, **({} if carry else {"id": new_id()}))
                    break
        covered = {}
        for m in movers.values():
            for c in shape.block(m["at"], m["kind"]):
                covered[c] = m
        layout = []
        for c in shape.cells:
            if c in covered:
                single.pop(c, None)
            else:
                if c not in single:
                    single[c] = new_id()  # released from a block: starts from what is on the canvas
                layout.append((single[c], 1, [c]))
        layout += [(m["id"], m["kind"], shape.block(m["at"], m["kind"])) for m in movers.values()]
        out.append(layout)
    return out


def draw(shape, layouts, path):
    gens = range(0, len(layouts), 15)
    sheet = Image.new("RGB", (8 * 210, (len(gens) + 7) // 8 * 225), "black")
    order = sorted(shape.side)
    for i, g in enumerate(gens):
        im = Image.new("RGB", (800, 800))
        for _, kind, cells in layouts[g]:
            for c in cells:
                ImageDraw.Draw(im).polygon([(x * 800 / shape.size, y * 800 / shape.size) for x, y in shape.outline(c, 8)],
                                           fill=["#444", "#7a7", "#cc5", "#e83", "#a4e"][order.index(kind)])
        disc = Image.new("L", (800, 800))
        ImageDraw.Draw(disc).ellipse((0, 0, 799, 799), fill=255)
        x, y = i % 8 * 210, i // 8 * 225
        sheet.paste(Image.composite(im, Image.new("RGB", im.size), disc).resize((200, 200), Image.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x + 2, y + 203), f"{g / 12:.1f}s", fill="white")
    sheet.save(path)


class Model:
    """read(pictures) -> pictures, as float tensors in [0, 1]."""

    enlarge = Reader.enlarge

    def __init__(self, name, strength, steps, seed, fast=True):
        from spandrel import ModelLoader

        self.name, self.gen = name, torch.Generator("cuda").manual_seed(seed)
        self.args = dict(strength=strength, num_inference_steps=steps, generator=self.gen, output_type="pt")
        if name in SD:
            from diffusers import StableDiffusionImg2ImgPipeline

            self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                SD[name], variant="fp16", torch_dtype=torch.float16, safety_checker=None, feature_extractor=None,
                requires_safety_checker=False,
            ).to("cuda")
            # Dummy content filter: passes every picture through unchanged.
            self.pipe.run_safety_checker = lambda image, device, dtype: (image, None)
            with torch.no_grad():
                embeds, _ = self.pipe.encode_prompt("", "cuda", 1, False)
            self.cond, self.args["guidance_scale"] = dict(prompt_embeds=embeds), 1.0
            self.pipe.text_encoder = None
            self.pipe.set_progress_bar_config(disable=True)
        else:
            from feedback import load

            step = load(name)
            self.pipe = step.pipe
            self.cond = {k: v for k, v in step.cond.items() if torch.is_tensor(v)}
            self.args.update({k: v for k, v in step.cond.items() if not torch.is_tensor(v)})
            if name == "sana" and steps != 2:
                self.args["intermediate_timesteps"] = None
        self.esrgan = ModelLoader(device="cuda").load_from_file("out/weights/RealESRGAN_x4plus.pth").eval().half()
        self.esrgan.model.to(memory_format=torch.channels_last)
        if fast:
            net = "transformer" if name == "sana" else "unet"
            torch.backends.cudnn.benchmark = torch.backends.cuda.matmul.allow_tf32 = True
            for part in (getattr(self.pipe, net), self.pipe.vae):
                part.to(memory_format=torch.channels_last)
            getattr(self.pipe, net).compile()
            self.pipe.vae.encoder.compile()
            self.pipe.vae.decoder.compile()

    def read(self, x):
        cond = {k: v.repeat(len(x), *[1] * (v.dim() - 1)) for k, v in self.cond.items()}
        size = dict(width=READ, height=READ) if self.name == "sana" else {}
        return self.pipe(image=x, **self.args, **cond, **size).images.float().clamp(0, 1)

    def read_all(self, x):
        """Any number of 512 pictures, in fixed-size batches (the last one is padded)."""
        out = []
        while len(x):
            b = BATCHES[0] if len(x) > 2 * BATCHES[1] else BATCHES[1]
            part, x = x[:b], x[b:]
            pad = torch.cat([part, part[:1].expand(b - len(part), -1, -1, -1)])
            out.append(self.read(pad)[:len(part)])
        return torch.cat(out)

    def show(self, picture, side, shape):
        """A 512 picture at its size on the canvas."""
        if side * SAVE / shape.size > 1.3 * READ:
            picture = self.enlarge(picture)
        return F.interpolate(picture, size=side, mode="bicubic", antialias=True).clamp(0, 1)


def owners(shape):
    """Which cell each pixel of the padded canvas belongs to: the one with the nearest centre."""
    n = shape.size + 2 * PAD
    v = torch.arange(n, device="cuda", dtype=torch.float32) - PAD + 0.5
    best, who = torch.full((n, n), 1e12, device="cuda"), torch.full((n, n), -1, device="cuda", dtype=torch.int16)
    index = {c: i for i, c in enumerate(shape.cells)}
    for cell in [(a, b) for a in range(-12, 13) for b in range(-12, 13)]:
        x, y = shape.centre(cell)
        d = (v[None] - x) ** 2 + (v[:, None] - y) ** 2
        near = d < best
        best[near], who[near] = d[near], index.get(cell, -1)
    return who, index


class Block:
    def __init__(self, shape, kind, cells, who, index):
        self.kind, self.side = kind, shape.side[kind]
        xs, ys = ([shape.size / 2], [shape.size / 2]) if kind == WHOLE else zip(*(shape.centre(tuple(c)) for c in cells))
        self.x = round((min(xs) + max(xs) - self.side) / 2) + PAD
        self.y = round((min(ys) + max(ys) - self.side) / 2) + PAD
        self.mask = torch.isin(self.cut(who), torch.tensor([index[tuple(c)] for c in cells], device="cuda"))

    def cut(self, canvas):
        return canvas[..., self.y:self.y + self.side, self.x:self.x + self.side]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("--model", choices=MODELS, default="turbo")
    a.add_argument("--shape", choices=["square", "hex"], required=True)
    a.add_argument("--strength", type=float, default=0.75)
    a.add_argument("--steps", type=int, default=4)
    a.add_argument("--n", type=int, default=360)
    a.add_argument("--start", type=int, default=0, help="first generation of the plan to run (for tests)")
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--slow", action="store_true", help="no channels-last / torch.compile")
    a.add_argument("--dry", action="store_true")
    a.add_argument("--plan", choices=["mix", "calm"], default="mix", help="calm: one or two slowly walking blocks (hex)")
    a = a.parse_args()
    shape = dict(square=Squares, hex=Hexagons)[a.shape]
    a.out.mkdir(parents=True, exist_ok=True)
    layouts = (plan_calm if a.plan == "calm" else plan)(shape, 360, a.seed)
    draw(shape, layouts, a.out / "plan.png")
    print(a.out.name, len(shape.cells), "cells", flush=True)
    if a.dry:
        raise SystemExit

    torch.cuda.set_per_process_memory_fraction(0.95)
    model = Model(a.model, a.strength, a.steps, a.seed, fast=not a.slow)
    full = shape.size + 2 * PAD
    noise = torch.rand(1, 3, full // 32, full // 32, device="cuda", generator=model.gen)
    canvas = (F.interpolate(noise, size=full, mode="bicubic").clamp(0, 1)[0] * 255).byte()
    who, index = owners(shape)
    v = (torch.arange(SAVE, device="cuda") + 0.5) / SAVE * 2 - 1
    circle = ((1 - (v[None] ** 2 + v[:, None] ** 2).sqrt()) * SAVE / 2 + 0.5).clamp(0, 1)
    pool, jobs, live, times = ThreadPoolExecutor(4), [], {}, []

    def save(i):
        flat = canvas[None, :, PAD:-PAD, PAD:-PAD].float()
        im = F.interpolate(flat, size=SAVE, mode="bicubic", antialias=True)[0].clamp(0, 255) * circle
        im = (im + 0.5).byte().permute(1, 2, 0).contiguous().cpu().numpy()
        jobs.append(pool.submit(lambda: Image.fromarray(im).save(a.out / f"{i:04d}.jpg", quality=96, subsampling=0)))

    with torch.no_grad():
        for i, layout in enumerate(layouts[a.start:a.start + a.n]):
            t = time.time()
            now = {}
            for id_, kind, cells in layout:
                if id_ not in live:
                    live[id_] = Block(shape, kind, cells, who, index)
                    x = live[id_].cut(canvas)[None].float() / 255
                    live[id_].picture = F.interpolate(x, size=READ, mode="bicubic", antialias=True).clamp(0, 1)
                now[id_] = live[id_]
            live = now
            blocks = list(live.values())
            pictures = model.read_all(torch.cat([b.picture for b in blocks]))
            for b, y in zip(blocks, pictures):
                b.picture = y[None]
                shown = (model.show(b.picture, b.side, shape)[0] * 255 + 0.5).byte()
                b.cut(canvas)[:, b.mask] = shown[:, b.mask]
            save(i)
            times.append(time.time() - t)
            if i % 20 == 0:
                print(f"{i} blocks={len(live)} {times[-1]:.1f}s vram={torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
    for j in jobs:
        j.result()
    info = {**vars(a), "out": str(a.out), "seconds_total": round(sum(times)), "seconds_per_generation": round(sum(times) / len(times), 2)}
    (a.out / "info.json").write_text(json.dumps(info, indent=2))
    print("done", json.dumps(info), flush=True)
