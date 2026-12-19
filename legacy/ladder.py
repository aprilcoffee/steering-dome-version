"""Grow a frame in stages, running a few feedback generations at each size so new detail forms there.

uv run legacy/ladder.py --model sana --image out/sana_1024_s0.5_1min/0100.png --strength 0.5 0.7
"""
import argparse
import time
from pathlib import Path

import torch
from PIL import Image

from feedback import MODELS, STEPS, load

p = argparse.ArgumentParser()
p.add_argument("--model", choices=MODELS, required=True)
p.add_argument("--image", type=Path, nargs="+", required=True)
p.add_argument("--stages", nargs="+", default=["2048:4", "5120:2"], help="size:generations")
p.add_argument("--strength", type=float, nargs="+", default=[0.5])
a = p.parse_args()

torch.cuda.set_per_process_memory_fraction(0.95)
out = Path("out/ladder")
out.mkdir(parents=True, exist_ok=True)
step = load(a.model)
for path in a.image:
    for s in a.strength:
        im = Image.open(path).convert("RGB")
        gen = torch.Generator("cuda").manual_seed(0)
        t = time.perf_counter()
        for stage in a.stages:
            size, n = map(int, stage.split(":"))
            im = im.resize((size, size), Image.LANCZOS)
            for i in range(1, n + 1):
                im = step(im, s, STEPS[a.model], gen)
                im.save(out / f"{a.model}_{path.stem}_s{s}_{size}_{i}.png", compress_level=1)
        print(f"{a.model} {path.stem} s{s}: {time.perf_counter() - t:.0f}s", flush=True)
