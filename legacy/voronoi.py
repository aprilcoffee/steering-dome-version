"""Composite independent square feedback runs into a moving Voronoi diagram inside the dome circle.

uv run legacy/voronoi.py out/dome/voronoi.mp4 run1 run2 ... [--size 1024] [--still 5 15 25]

The first run starts near the centre, the rest in a ring. Each run is a square carried by its cell's
point; the cell is the window that cuts it. Images change at 12fps, the cell borders move at 60fps.
"""
import argparse
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

FPS, IMAGE_FPS = 60, 12


def points(t, n, seconds, motion):
    """Cell points at time t, in dome units (circle radius 1)."""
    out = []
    w = 2 * math.pi * t / seconds
    for i in range(n):
        if i == 0:
            x = y = 0.0
        else:
            a = 2 * math.pi * (i - 1) / (n - 1) + 0.35 * math.sin(w)
            x, y = 0.62 * math.cos(a), 0.62 * math.sin(a)
        p = 2.4 * i
        x += motion * (math.sin(w * (1 + i % 2) + p) + 0.5 * math.sin(3 * w + 1.7 * p))
        y += motion * (math.cos(w * (1 + (i + 1) % 2) + 1.3 * p) + 0.5 * math.cos(2 * w + 0.6 * p))
        out.append((x, y))
    return torch.tensor(out, device="cuda", dtype=torch.float32)


def grid(size):
    c = (torch.arange(size, device="cuda", dtype=torch.float32) + 0.5) / size * 2 - 1
    y, x = torch.meshgrid(c, c, indexing="ij")
    return x, y


def edge_distance(x, y, pts, i):
    """Distance from each pixel to cell i's border; positive inside the cell."""
    best = None
    d_i = (x - pts[i, 0]) ** 2 + (y - pts[i, 1]) ** 2
    for j in range(len(pts)):
        if j != i:
            d = ((x - pts[j, 0]) ** 2 + (y - pts[j, 1]) ** 2 - d_i) / (2 * (pts[i] - pts[j]).norm())
            best = d if best is None else torch.minimum(best, d)
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--motion", type=float, default=0.15)
    p.add_argument("--cover", type=float, nargs="+",
                   help="picture area as a share of the frame (0.25 = half its width), one value or one per run; "
                        "what it does not reach stays black. Default: big enough to fill the cell")
    p.add_argument("--still", type=float, nargs="*", help="save PNGs at these seconds instead of a video")
    a = p.parse_args()
    n = len(a.runs)

    # One fixed square size per cell, just big enough to fill it for the whole film (no zooming).
    half = [0.0] * n
    x, y = grid(256)
    disc = x**2 + y**2 <= 1
    for k in range(int(a.seconds * 10)):
        pts = points(k / 10, n, a.seconds, a.motion)
        for i in range(n):
            inside = disc & (edge_distance(x, y, pts, i) > -0.01)
            if inside.any():
                reach = torch.maximum((x - pts[i, 0]).abs(), (y - pts[i, 1]).abs())[inside].max().item()
                half[i] = max(half[i], reach * 1.02)
    if a.cover:
        half = [math.sqrt(c) for c in (a.cover * n if len(a.cover) == 1 else a.cover)]
    for r, h in zip(a.runs, half):
        src = Image.open(r / "0001.png").width
        print(f"{r.name}: square {h * a.size:.0f}px from {src}px = {h * a.size / src:.2f}x", flush=True)

    @lru_cache(maxsize=n)
    def picture(i, frame):
        im = np.asarray(Image.open(a.runs[i] / f"{frame:04d}.png").convert("RGB"))
        im = torch.from_numpy(im.copy()).cuda().permute(2, 0, 1)[None].float() / 255
        shrink = int(im.shape[-1] / (half[i] * a.size))
        return F.avg_pool2d(im, shrink) if shrink > 1 else im  # avoid aliasing when the source is larger

    x, y = grid(a.size)
    px = 2 / a.size
    circle = ((1 - (x**2 + y**2).sqrt()) / px + 0.5).clamp(0, 1)

    def render(t):
        pts = points(t, n, a.seconds, a.motion)
        frame = int(t * IMAGE_FPS + 1e-6) + 1
        total = torch.zeros(3, a.size, a.size, device="cuda")
        weight = torch.zeros(a.size, a.size, device="cuda")
        for i in range(n):
            alpha = (edge_distance(x, y, pts, i) / px + 0.5).clamp(0, 1)
            where = torch.stack([(x - pts[i, 0]) / half[i], (y - pts[i, 1]) / half[i]], -1)[None]
            im = F.grid_sample(picture(i, frame), where, mode="bicubic", padding_mode="border", align_corners=False)
            window = 1
            if a.cover:
                reach = torch.maximum((x - pts[i, 0]).abs(), (y - pts[i, 1]).abs())
                window = ((half[i] - reach) / px + 0.5).clamp(0, 1)
            total += im[0].clamp(0, 1) * alpha * window
            weight += alpha
        rgb = total / weight.clamp(min=1e-4) * circle
        return (rgb * 255 + 0.5).byte().permute(1, 2, 0).contiguous().cpu().numpy()

    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.still is not None:
        for s in a.still:
            Image.fromarray(render(s)).save(a.out.with_name(f"{a.out.stem}_{s:g}s.png"))
    else:
        codec = (
            ["-c:v", "libx264", "-b:v", "6500k", "-maxrate", "9000k", "-bufsize", "14000k"]
            if a.size <= 2048
            else ["-c:v", "hevc_nvenc", "-preset", "p5", "-cq", "20", "-tag:v", "hvc1"]
        )
        ff = subprocess.Popen([
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.size}x{a.size}", "-r", str(FPS), "-i", "-",
            *codec, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(a.out),
        ], stdin=subprocess.PIPE)
        for k in range(round(a.seconds * FPS)):
            ff.stdin.write(render(k / FPS).tobytes())
        ff.stdin.close()
        if ff.wait():
            raise SystemExit("ffmpeg failed")
        print(a.out, round(a.out.stat().st_size / 1e6), "MB")
