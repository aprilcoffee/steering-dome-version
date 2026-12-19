"""Sound lights one small cell at a time; a new style grows across the dome until it is full, then the next style.

.venv/Scripts/python legacy/bloom.py out/bloom/test out/audio/test.wav --gps 6
bash legacy/encode_sound.sh out/bloom/test out/audio/test.wav out/share/<name>.mp4 6

- Only lit cells change; every other cell holds still.
- A hit lights one cell; steady sound also lights cells, faster when louder (--rate cells per second at full volume).
- A lit cell continues its own picture with the current style's model for a short while (longer for stronger
  sounds), then rests. The next cell is taken next to the cells already in the current style, so each style
  grows as a patch.
- When every cell has the current style, the next style starts (the styles go round).
- Pictures face outward, as in sound.py.
"""
import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from mosaic import NEIGHBOURS, PAD, SAVE, Hexagons, Model, owners
from sound import FADE, RAMP, Spot, chart, features

# (model, strength, steps): picked from the earlier tests for how different they look.
STYLES = [("sdturbo", 0.8, 4), ("sd15", 0.85, 40), ("sd21", 0.65, 50)]

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("audio", type=Path)
    a.add_argument("--gps", type=int, default=6, choices=[12, 6, 4, 3, 2])
    a.add_argument("--rate", type=float, default=4.0, help="cells lit per second by steady sound at full volume")
    a.add_argument("--life", type=float, nargs=2, default=[0.7, 2.0], help="seconds a lit cell runs: weakest, strongest")
    a.add_argument("--n", type=int, default=0)
    a.add_argument("--seed", type=int, default=1)
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    loud, hits = features(a.audio, a.gps)
    n = a.n or len(loud)
    chart(loud, loud, hits, a.out / "sound.png", a.gps)

    torch.cuda.set_per_process_memory_fraction(0.95)
    models = [Model(m, s, st, a.seed, fast=False) for m, s, st in STYLES]
    full = Hexagons.size + 2 * PAD
    noise = torch.rand(1, 3, full // 32, full // 32, device="cuda", generator=models[0].gen)
    canvas = (F.interpolate(noise, size=full, mode="bicubic").clamp(0, 1)[0] * 255 * 0.6).byte()  # dim start
    who, index = owners(Hexagons)
    v = (torch.arange(SAVE, device="cuda") + 0.5) / SAVE * 2 - 1
    circle = ((1 - (v[None] ** 2 + v[:, None] ** 2).sqrt()) * SAVE / 2 + 0.5).clamp(0, 1)
    pool, jobs, times, log = ThreadPoolExecutor(4), [], [], []
    rng = np.random.default_rng(a.seed)

    cells = {}
    for c in Hexagons.cells:
        s = cells[c] = Spot(1, [c], who, index, True)
        s.picture, s.style, s.left, s.age = s.grab(canvas), -1, 0, 0
    current, acc, lit_total = 0, 0.0, 0

    def light(strength, g):
        """Light one cell in the current style, next to the patch already in it."""
        global current
        todo = [c for c, s in cells.items() if s.style != current]
        if not todo:
            current = (current + 1) % len(STYLES)
            log.append(dict(gen=g, second=round(g / a.gps, 2), style=STYLES[current][0]))
            todo = list(cells)
        edge = [c for c in todo if any((c[0] + dq, c[1] + dr) in cells and cells[(c[0] + dq, c[1] + dr)].style == current
                                       for dq, dr in NEIGHBOURS)]
        c = (edge or todo)[rng.integers(len(edge or todo))]
        s = cells[c]
        s.style, s.age = current, 0
        s.left = max(1, round((a.life[0] + (a.life[1] - a.life[0]) * strength) * a.gps))

    def save(i):
        flat = canvas[None, :, PAD:-PAD, PAD:-PAD].float()
        im = F.interpolate(flat, size=SAVE, mode="bicubic", antialias=True)[0].clamp(0, 255) * circle
        im = (im + 0.5).byte().permute(1, 2, 0).contiguous().cpu().numpy()
        jobs.append(pool.submit(lambda: Image.fromarray(im).save(a.out / f"{i:04d}.jpg", quality=96, subsampling=0)))

    with torch.no_grad():
        for g in range(n):
            t = time.time()
            if hits[g] > 0:
                light(float(hits[g]), g)
                lit_total += 1
            acc += loud[g] * a.rate / a.gps
            while acc >= 1:
                acc -= 1
                light(float(loud[g]), g)
                lit_total += 1
            active = [s for s in cells.values() if s.left > 0]
            for k in sorted({s.style for s in active}):
                group = [s for s in active if s.style == k]
                m = models[k]
                # A newly lit cell runs softer for its first generations: it continues its own picture.
                strengths = sorted({RAMP[s.age] if s.age < len(RAMP) else 1 for s in group})
                for f in strengths:
                    part = [s for s in group if (RAMP[s.age] if s.age < len(RAMP) else 1) == f]
                    m.args["strength"] = STYLES[k][1] * f
                    for s, y in zip(part, m.read_all(torch.cat([s.picture for s in part]))):
                        s.picture = y[None]
            for s in active:
                shown = s.turn(models[s.style].show(s.picture, s.side, Hexagons))[0] * 255
                alpha = FADE[s.age] if s.age < len(FADE) else 1.0
                region = s.cut(canvas)
                old = region[:, s.mask].float()
                region[:, s.mask] = (old + (shown[:, s.mask] - old) * alpha + 0.5).clamp(0, 255).byte()
                s.age += 1
                s.left -= 1
            save(g)
            times.append(time.time() - t)
            if g % 20 == 0:
                done = sum(s.style == current for s in cells.values())
                print(f"{g} style={STYLES[current][0]} filled={done}/{len(cells)} active={len(active)} lit={lit_total} "
                      f"{times[-1]:.1f}s vram={torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
    for j in jobs:
        j.result()
    info = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, "styles": STYLES, "generations": n,
            "cells_lit": lit_total, "style_changes": log, "seconds_total": round(sum(times))}
    (a.out / "info.json").write_text(json.dumps(info, indent=2))
    print("done", json.dumps(info), flush=True)
