"""Single-picture feedback at 512, the way the paper's Figure 6 was made: same start pictures, 75 iterations.

uv run legacy/paper_grid.py out/paper
Each setting runs every start picture in one batch; the picture is rounded to 8 bits between iterations,
as a PIL loop would. Writes out/paper/<setting>/<start>/<iteration>.jpg and sheets.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from mosaic import Model

N = 75
SHOW = np.linspace(0, N, 20).round().astype(int)
# (model, strength, steps, vae): settings from the paper's Figure 6 that we have models for, plus ours.
RUNS = [
    ("sd15", 0.6, 40, ""), ("sd15", 0.6, 55, ""), ("sd15", 0.7, 40, ""), ("sd15", 0.7, 55, ""),
    ("sd15", 0.8, 40, ""), ("sd15", 0.9, 40, ""),
    ("sd21", 0.45, 55, ""), ("sd21", 0.55, 55, ""),
    ("sdxl", 0.7, 6, "orig"), ("sdxl", 0.7, 25, "orig"), ("sdxl", 0.8, 25, "orig"), ("sdxl", 0.5, 20, "orig"),
    ("sdxl", 0.7, 25, "fix"),
    ("turbo", 0.7, 4, "orig"), ("turbo", 0.75, 25, "orig"), ("turbo", 0.95, 8, "orig"),
    ("turbo", 0.8, 25, "orig"), ("turbo", 0.75, 8, "orig"), ("turbo", 0.75, 25, "fix"),
]


def starts(fig4):
    """The paper's four start pictures (Figure 4, first column) and our colour noise."""
    im = Image.open(fig4).convert("RGB")
    out = {}
    for name, top in zip(["arch", "waterfall", "diver", "strawberry"], [8, 222, 435, 648]):
        out[name] = im.crop((0, top, 205, top + 204)).resize((512, 512), Image.LANCZOS)
    rng = np.random.default_rng(1)
    small = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(1))
    noise = torch.nn.functional.interpolate(small, size=512, mode="bicubic").clamp(0, 1)[0]
    out["noise"] = Image.fromarray((noise.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
    return out


def label(m, s, n, vae):
    return f"{m}_s{s}_{n}steps" + (f"_{vae}vae" if m in ("sdxl", "turbo", "refiner") else "")


def main(out, fig4):
    out = Path(out)
    pics = starts(fig4)
    names = list(pics)
    x0 = torch.stack([torch.from_numpy(np.asarray(p)).permute(2, 0, 1).float() / 255 for p in pics.values()]).cuda().half()
    model = None
    for m, s, n, vae in RUNS:
        name = label(m, s, n, vae)
        if (out / name / "done").exists():
            continue
        if model is None or model.name != m:
            model = None
            torch.cuda.empty_cache()
            model = Model(m, s, n, seed=1, fast=False)
            model.fix_vae = model.pipe.vae
        if m in ("sdxl", "turbo", "refiner"):
            if vae == "orig":
                from diffusers import AutoencoderKL
                from feedback import MODELS
                if not hasattr(model, "orig_vae"):
                    model.orig_vae = AutoencoderKL.from_pretrained(MODELS[m], subfolder="vae", variant="fp16",
                                                                   torch_dtype=torch.float16).to("cuda")
                model.pipe.vae = model.orig_vae
            else:
                model.pipe.vae = model.fix_vae
        model.gen.manual_seed(1)
        model.args.update(strength=s, num_inference_steps=n)
        x = x0
        for i in range(N + 1):
            if i:
                x = (model.read(x) * 255).round() / 255  # 8-bit between iterations, like saving a PIL image
                x = x.half()
            for k, nm in enumerate(names):
                d = out / name / nm
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray((x[k].float().permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(d / f"{i:03d}.jpg", quality=95)
        (out / name / "done").write_text("")
        print(name, flush=True)
    sheets(out, names)


def sheets(out, names):
    font = ImageFont.truetype("arial.ttf", 22)
    T, lab = 128, 330
    for start in names:
        rows = [label(*r) for r in RUNS]
        im = Image.new("RGB", (lab + T * len(SHOW), 40 + T * len(rows)), "white")
        d = ImageDraw.Draw(im)
        for j, i in enumerate(SHOW):
            d.text((lab + j * T + 4, 8), str(i), fill="black", font=font)
        for r, name in enumerate(rows):
            d.text((8, 40 + r * T + T // 2 - 12), name, fill="black", font=font)
            for j, i in enumerate(SHOW):
                im.paste(Image.open(out / name / start / f"{i:03d}.jpg").resize((T - 4, T - 4), Image.LANCZOS),
                         (lab + j * T, 40 + r * T))
        im.save(out / f"sheet_{start}.jpg", quality=90)


if __name__ == "__main__":
    if len(sys.argv) > 3:  # e.g. sdturbo:0.8:4,refiner:0.75:30
        RUNS[:] = [(m, float(s), int(n), "orig") for m, s, n in (r.split(":") for r in sys.argv[3].split(","))]
    main(sys.argv[1], sys.argv[2])
