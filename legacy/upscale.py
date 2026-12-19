"""Enlarge a feedback frame: plain Lanczos, then the same model re-reads it once at low strength.

uv run legacy/upscale.py --model sana --image out/sana_1024_s0.5_long/0100.png --size 5120
"""
import argparse
import time
from pathlib import Path

import torch
from PIL import Image

from feedback import MODELS, STEPS, load

p = argparse.ArgumentParser()
p.add_argument("--model", choices=MODELS, required=True)
p.add_argument("--image", type=Path, required=True)
p.add_argument("--size", type=int, default=5120)
p.add_argument("--strength", type=float, nargs="+", default=[0.3])
a = p.parse_args()

torch.cuda.set_per_process_memory_fraction(0.95)
out = Path("out/upscale")
out.mkdir(parents=True, exist_ok=True)
name = f"{a.model}_{a.image.stem}_{a.size}"
big = Image.open(a.image).convert("RGB").resize((a.size, a.size), Image.LANCZOS)
big.save(out / f"{name}_lanczos.png", compress_level=1)
step = load(a.model)
for s in a.strength:
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    im = step(big, s, STEPS[a.model], torch.Generator("cuda").manual_seed(0))
    print(f"{name} s{s}: {time.perf_counter() - t:.1f}s, {torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
    im.save(out / f"{name}_s{s}.png", compress_level=1)
