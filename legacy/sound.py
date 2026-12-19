"""Sound-driven hexagon mosaic: loudness sets the feedback strength, hits put noise back into a few cells.

.venv/Scripts/python legacy/sound.py out/sound/test out/audio/test.wav --model sdturbo --steps 8 --low 0.35 --high 0.95

- Every block is still its own 512 feedback, but its picture is drawn rotated so that its "up" points away from
  the dome centre (the centre cell stays upright): the images all grow outward.
- Splices continue the picture instead of restarting it: a new block starts from what is on the canvas (turned
  back into its own frame), runs at reduced strength for its first generations and fades in over the old canvas.
  A walking block takes its own picture with it.
"""
import argparse
import json
import math
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from mosaic import PAD, READ, SAVE, Hexagons, Model, owners, plan_calm, draw

PLAN_RATE = 12  # the splice plan is written in 1/12 s steps
RAMP = (0.5, 0.7, 0.85)   # strength factor for a new block's first generations, then 1
FADE = (0.35, 0.6, 0.85)  # how much of a new block is drawn over the old canvas, then 1


def ffmpeg():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def features(path, gps, n_gen=None):
    """Loudness (0..1) and hits (0..1, mostly 0) per generation, from any audio file ffmpeg can read."""
    rate = 48000
    raw = subprocess.run([ffmpeg(), "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(rate), "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32)
    per = rate // gps
    n = n_gen or len(x) // per
    x = np.pad(x, (0, max(0, n * per - len(x))))[:n * per]
    # Loudness: RMS in dB per generation, scaled between quiet and loud parts, quick up and slow down.
    db = 20 * np.log10(np.sqrt((x.reshape(n, per) ** 2).mean(1)) + 1e-5)
    lo, hi = np.percentile(db, 5), np.percentile(db, 98)
    raw_loud = np.clip((db - lo) / max(hi - lo, 1e-3), 0, 1)
    loud, v = np.zeros(n), raw_loud[0]
    up, down = 1 - 0.4 ** (12 / gps), 1 - 0.88 ** (12 / gps)  # same smoothing in seconds at any rate
    for i, r in enumerate(raw_loud):
        v += (r - v) * (up if r > v else down)
        loud[i] = v
    # Hits: spectral flux peaks (hop 1/120 s), at most one per generation.
    hop, win = rate // 120, 2048
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (win // 2, win)), win)[::hop][:n * 120 // gps]
    mag = np.log1p(np.abs(np.fft.rfft(frames * np.hanning(win), axis=1)) * 10)
    flux = np.maximum(mag[1:] - mag[:-1], 0).sum(1)
    flux = np.concatenate([[0], flux]) / (flux.max() + 1e-9)
    hits, last = np.zeros(n), -99
    for i in range(1, len(flux) - 1):
        local = np.median(flux[max(0, i - 60):i + 60])
        if flux[i] >= flux[i - 1] and flux[i] > flux[i + 1] and flux[i] > local + 0.12 and i - last >= 18:
            g = min(i * gps // 120, n - 1)
            hits[g], last = max(hits[g], flux[i]), i
    if hits.max() > 0:
        hits /= hits.max()
    return loud, hits


def chart(loud, strength, hits, path, gps):
    w, h = 1800, 300
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    n = len(loud)
    X = lambda i: 40 + i * (w - 60) / n
    for i in np.nonzero(hits)[0]:
        d.line([(X(i), h - 30), (X(i), h - 30 - hits[i] * 230)], fill="#e33", width=2)
    for series, colour in [(loud, "#999"), (strength, "#06c")]:
        d.line([(X(i), h - 30 - v * 230) for i, v in enumerate(series)], fill=colour, width=3)
    for s in range(0, n // gps + 1, 5):
        d.text((X(s * gps) - 6, h - 22), f"{s}s", fill="black")
    d.text((45, 5), "grey: loudness   blue: strength   red: hits (noise into cells)", fill="black")
    im.save(path)


class Spot:
    """Where a block sits on the canvas: centre, turn, square of `side` canvas pixels, and the mask of its cells."""

    def __init__(self, kind, cells, who, index, outward):
        S = Hexagons
        xs, ys = zip(*(S.centre(tuple(c)) for c in cells))
        self.cx, self.cy = sum(xs) / len(xs), sum(ys) / len(ys)
        far = max(math.hypot(x - self.cx, y - self.cy) for c in cells for x, y in S.outline(tuple(c), 0))
        # Big enough that the turned square still covers every cell, whatever the angle.
        self.side = max(S.side[kind], 2 * math.ceil(far) + 4)
        dx, dy = self.cx - S.size / 2, self.cy - S.size / 2
        self.phi = math.atan2(dx, -dy) if outward and math.hypot(dx, dy) > 1 else 0.0
        self.x, self.y = round(self.cx - self.side / 2) + PAD, round(self.cy - self.side / 2) + PAD
        self.cells = sorted(tuple(c) for c in cells)
        self.mask = torch.isin(self.cut(who), torch.tensor([index[c] for c in self.cells], device="cuda"))

    def cut(self, canvas):
        return canvas[..., self.y:self.y + self.side, self.x:self.x + self.side]

    def grab(self, canvas):
        """The canvas under this block, turned back into the block's own upright frame, at 512."""
        full, c, s, k = canvas.shape[-1], math.cos(self.phi), math.sin(self.phi), self.side / canvas.shape[-1]
        cx, cy = self.x + self.side / 2, self.y + self.side / 2
        theta = torch.tensor([[[c * k, -s * k, 2 * cx / full - 1], [s * k, c * k, 2 * cy / full - 1]]], device="cuda")
        grid = F.affine_grid(theta, (1, 3, self.side, self.side), align_corners=False)
        x = F.grid_sample(canvas[None].float() / 255, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return F.interpolate(x, size=READ, mode="bicubic", antialias=True).clamp(0, 1)

    def turn(self, shown):
        """A picture already at `side`, turned to face outward."""
        if self.phi == 0:
            return shown
        c, s = math.cos(self.phi), math.sin(self.phi)
        theta = torch.tensor([[[c, s, 0.0], [-s, c, 0.0]]], device="cuda")
        grid = F.affine_grid(theta, shown.shape, align_corners=False)
        return F.grid_sample(shown, grid, mode="bicubic", padding_mode="border", align_corners=False).clamp(0, 1)


def blobs(gen):
    """Soft colour noise, like the starting canvas."""
    x = torch.rand(1, 3, 12, 12, device="cuda", generator=gen)
    return F.interpolate(x, size=READ, mode="bicubic").clamp(0, 1)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("audio", type=Path)
    a.add_argument("--model", default="sdturbo")
    a.add_argument("--steps", type=int, default=8)
    a.add_argument("--low", type=float, default=0.35, help="strength when silent")
    a.add_argument("--high", type=float, default=0.95, help="strength when loudest")
    a.add_argument("--hit", type=float, default=6, help="cells hit by the strongest hit")
    a.add_argument("--gps", type=int, default=12, choices=[12, 6, 4, 3, 2], help="generations per second")
    a.add_argument("--n", type=int, default=0, help="generations (default: length of the audio)")
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--no-outward", dest="outward", action="store_false")
    a.add_argument("--slow", action="store_true")
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    loud, hits = features(a.audio, a.gps)
    n = a.n or len(loud)
    loud, hits = loud[:n], hits[:n]
    strength = a.low + (a.high - a.low) * loud
    chart(loud, (strength - a.low) / max(a.high - a.low, 1e-6), hits, a.out / "sound.png", a.gps)
    step = PLAN_RATE // a.gps  # same splice timing in seconds, fewer generations
    layouts = plan_calm(Hexagons, max(n * step, 360), a.seed, carry=True)[::step][:n]
    draw(Hexagons, layouts, a.out / "plan.png")
    print(a.out.name, n, "generations", int((hits > 0).sum()), "hits", flush=True)

    torch.cuda.set_per_process_memory_fraction(0.95)
    model = Model(a.model, a.high, a.steps, a.seed, fast=not a.slow)
    full = Hexagons.size + 2 * PAD
    noise = torch.rand(1, 3, full // 32, full // 32, device="cuda", generator=model.gen)
    canvas = (F.interpolate(noise, size=full, mode="bicubic").clamp(0, 1)[0] * 255).byte()
    who, index = owners(Hexagons)
    v = (torch.arange(SAVE, device="cuda") + 0.5) / SAVE * 2 - 1
    circle = ((1 - (v[None] ** 2 + v[:, None] ** 2).sqrt()) * SAVE / 2 + 0.5).clamp(0, 1)
    pool, jobs, live, times, log = ThreadPoolExecutor(4), [], {}, [], []
    rng = np.random.default_rng(a.seed)

    def save(i):
        flat = canvas[None, :, PAD:-PAD, PAD:-PAD].float()
        im = F.interpolate(flat, size=SAVE, mode="bicubic", antialias=True)[0].clamp(0, 255) * circle
        im = (im + 0.5).byte().permute(1, 2, 0).contiguous().cpu().numpy()
        jobs.append(pool.submit(lambda: Image.fromarray(im).save(a.out / f"{i:04d}.jpg", quality=96, subsampling=0)))

    with torch.no_grad():
        for g, layout in enumerate(layouts):
            t = time.time()
            now = {}
            for id_, kind, cells in layout:
                b = live.get(id_)
                if b is None:  # new block: continue from the canvas
                    b = live[id_] = Spot(kind, cells, who, index, a.outward)
                    b.picture, b.age = b.grab(canvas), 0
                elif b.cells != sorted(tuple(c) for c in cells):  # walked: same picture, new place
                    picture = b.picture
                    b = live[id_] = Spot(kind, cells, who, index, a.outward)
                    b.picture, b.age = picture, 0
                now[id_] = b
            live = now
            blocks = list(live.values())
            # A hit puts colour noise into a patch of neighbouring cells around a random point.
            if hits[g] > 0:
                count = max(1, round(hits[g] * a.hit))
                px, py = rng.uniform(0.2, 0.8, 2) * Hexagons.size
                near = sorted(blocks, key=lambda b: math.hypot(b.cx - px, b.cy - py))[:count]
                for b in near:
                    b.picture = torch.lerp(b.picture, blobs(model.gen), 0.4 + 0.45 * float(hits[g]))
                log.append(dict(gen=g, hit=round(float(hits[g]), 2), cells=count))
            # Group by the number of denoising steps the strength gives, one call per group.
            groups = {}
            for b in blocks:
                s = strength[g] * (RAMP[b.age] if b.age < len(RAMP) else 1)
                groups.setdefault(max(1, min(a.steps, int(a.steps * s))), []).append(b)
            for k, group in groups.items():
                model.args["strength"] = min(1.0, (k + 0.5) / a.steps)
                for b, y in zip(group, model.read_all(torch.cat([b.picture for b in group]))):
                    b.picture = y[None]
            for b in blocks:
                shown = b.turn(model.show(b.picture, b.side, Hexagons))[0] * 255
                alpha = FADE[b.age] if b.age < len(FADE) else 1.0
                region = b.cut(canvas)
                old = region[:, b.mask].float()
                region[:, b.mask] = (old + (shown[:, b.mask] - old) * alpha + 0.5).clamp(0, 255).byte()
                b.age += 1
            save(g)
            times.append(time.time() - t)
            if g % 20 == 0:
                print(f"{g} blocks={len(live)} strength={strength[g]:.2f} groups={sorted(groups)} {times[-1]:.1f}s "
                      f"vram={torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
    for j in jobs:
        j.result()
    info = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, "generations": n,
            "seconds_total": round(sum(times)), "seconds_per_generation": round(sum(times) / len(times), 2), "hits": log}
    (a.out / "info.json").write_text(json.dumps(info, indent=2))
    print("done", info["seconds_total"], "s", flush=True)
