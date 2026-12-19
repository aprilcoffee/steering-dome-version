"""The 37 outward-facing hexagon cells on a canvas, for scripts that decide which cells move when.

Each cell is a Spot (sound.py) with: picture (its own 512 feedback, upright), style (index into the models),
age (generations since it was lit), plus whatever the script adds.
"""
import math
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
from PIL import Image

from mosaic import PAD, SAVE, Hexagons, Model, owners
from sound import Spot

RING = lambda c: max(abs(c[0]), abs(c[1]), abs(c[0] + c[1]))  # 0 centre, 1, 2, 3 at the rim


class Stage:
    def __init__(self, out, styles, seed, dim=0.6):
        torch.cuda.set_per_process_memory_fraction(0.95)
        self.out, self.styles = out, styles
        self.models = [Model(m, s, st, seed, fast=False) for m, s, st in styles]
        self.gen = self.models[0].gen
        full = Hexagons.size + 2 * PAD
        noise = torch.rand(1, 3, full // 32, full // 32, device="cuda", generator=self.gen)
        self.canvas = (F.interpolate(noise, size=full, mode="bicubic").clamp(0, 1)[0] * 255 * dim).byte()
        who, index = owners(Hexagons)
        self.cells = {}
        for c in Hexagons.cells:
            s = self.cells[c] = Spot(1, [c], who, index, True)
            s.cell, s.ring, s.picture, s.style, s.age = c, RING(c), s.grab(self.canvas), 0, 99
            s.angle = math.atan2(s.cy - Hexagons.size / 2, s.cx - Hexagons.size / 2)
        v = (torch.arange(SAVE, device="cuda") + 0.5) / SAVE * 2 - 1
        self.circle = ((1 - (v[None] ** 2 + v[:, None] ** 2).sqrt()) * SAVE / 2 + 0.5).clamp(0, 1)
        self.pool, self.jobs = ThreadPoolExecutor(4), []

    def ring(self, r):
        """Cells of one ring, clockwise from the top."""
        return sorted((s for s in self.cells.values() if s.ring == r), key=lambda s: (s.angle + math.pi / 2) % (2 * math.pi))

    def run(self, work):
        """work: [(cell, strength)]. One feedback step for each, batched by style and strength."""
        groups = {}
        for s, strength in work:
            groups.setdefault((s.style, round(strength, 3)), []).append(s)
        for (k, strength), part in groups.items():
            m = self.models[k]
            m.args["strength"] = strength
            for s, y in zip(part, m.read_all(torch.cat([s.picture for s in part]))):
                s.picture = y[None]

    def paint(self, s, alpha=1.0):
        shown = s.turn(self.models[s.style].show(s.picture, s.side, Hexagons))[0] * 255
        region = s.cut(self.canvas)
        old = region[:, s.mask].float()
        region[:, s.mask] = (old + (shown[:, s.mask] - old) * alpha + 0.5).clamp(0, 255).byte()

    def noise(self, s, amount):
        """Push soft colour noise into a cell's picture (an accent the eye catches at once)."""
        x = torch.rand(1, 3, 12, 12, device="cuda", generator=self.gen)
        s.picture = torch.lerp(s.picture, F.interpolate(x, size=s.picture.shape[-1], mode="bicubic").clamp(0, 1), amount)

    def save(self, i, gain=None):
        """gain: {cell: brightness factor}, applied only to what is saved, never fed back into the pictures."""
        flat = self.canvas[None, :, PAD:-PAD, PAD:-PAD].float()
        if gain:
            g = torch.ones(1, *self.canvas.shape[1:], device="cuda")
            for s, v in gain.items():
                s.cut(g)[:, s.mask] = v
            flat = flat * g[None, :, PAD:-PAD, PAD:-PAD]
        im = F.interpolate(flat, size=SAVE, mode="bicubic", antialias=True)[0].clamp(0, 255) * self.circle
        im = (im + 0.5).byte().permute(1, 2, 0).contiguous().cpu().numpy()
        path = self.out / f"{i:04d}.jpg"
        self.jobs.append(self.pool.submit(lambda: Image.fromarray(im).save(path, quality=96, subsampling=0)))

    def close(self):
        for j in self.jobs:
            j.result()
