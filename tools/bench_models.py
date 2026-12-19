"""Seconds per feedback step for each model, batch size and number of denoising steps, at 512.

.venv/Scripts/python tools/bench_models.py sdturbo turbo sd15 sd21
"""
import sys
import time

import torch

sys.path.insert(0, ".")
from steering.models import get

for name in sys.argv[1:] or ["sdturbo", "turbo", "sd15", "sd21"]:
    m = get(name)
    g = torch.Generator("cuda").manual_seed(0)
    for b in (1, 8):
        x = torch.rand(b, 3, 512, 512, device="cuda")
        for real in (1, 4):
            m(x, 0.5, 2 * real, g)  # warm up
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(3):
                m(x, 0.5, 2 * real, g)
            torch.cuda.synchronize()
            s = (time.time() - t) / 3
            print(f"{name:8s} batch {b}  {real} denoising steps: {s:.3f} s  ({s / b:.3f} s per picture)", flush=True)
