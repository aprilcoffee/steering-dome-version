"""Enlarge every frame of a run 4x with Real-ESRGAN: out/RUN -> out/RUN_x4

uv run legacy/upscale_run.py out/run1 out/run2 ...
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from spandrel import ModelLoader

model = ModelLoader(device="cuda").load_from_file("out/weights/RealESRGAN_x4plus.pth").eval().half()

for run in map(Path, sys.argv[1:]):
    out = run.with_name(run.name + "_x4")
    out.mkdir(exist_ok=True)
    start = time.time()
    frames = sorted(run.glob("[0-9]*.png"))
    for f in frames:
        if (out / f.name).exists():
            continue
        x = torch.from_numpy(np.array(Image.open(f).convert("RGB"))).cuda().permute(2, 0, 1)[None].half() / 255
        with torch.inference_mode():
            y = model(x)[0].float().clamp(0, 1)
        Image.fromarray((y * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()).save(out / f.name, compress_level=1)
    print(f"{out.name}: {len(frames)} frames, {time.time() - start:.0f}s", flush=True)
