"""Promptless feedback: a diffusion model repeatedly re-reads its own output.

uv run legacy/feedback.py --model sdxl --size 1024 --n 40
uv run legacy/feedback.py --model sana --size 5120 --n 8 --init out/x/0040.png
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # use cached weights only

import numpy as np
import torch
from PIL import Image

from dome import mask

MODELS = {
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    "turbo": "stabilityai/sdxl-turbo",
    "refiner": "stabilityai/stable-diffusion-xl-refiner-1.0",
    "sana": "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
}
STEPS = {"sdxl": 20, "turbo": 4, "sana": 4}


def load(name):
    """Return step(image, strength, steps, generator) -> image, with the empty prompt pre-encoded."""
    if name in ("sdxl", "turbo", "refiner"):
        from diffusers import AutoencoderKL, StableDiffusionXLImg2ImgPipeline

        vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            MODELS[name], vae=vae, variant="fp16", torch_dtype=torch.float16
        ).to("cuda")
        with torch.no_grad():
            embeds, _, pooled, _ = pipe.encode_prompt("", device="cuda", do_classifier_free_guidance=False)
        pipe.text_encoder = pipe.text_encoder_2 = None
        cond = dict(prompt_embeds=embeds, pooled_prompt_embeds=pooled, guidance_scale=1.0)
    else:
        from diffusers import SanaSprintImg2ImgPipeline

        pipe = SanaSprintImg2ImgPipeline.from_pretrained(MODELS[name], torch_dtype=torch.bfloat16).to("cuda")
        with torch.no_grad():
            # No "enhance this prompt" instruction: the prompt has to be really empty.
            embeds, mask = pipe.encode_prompt("", device="cuda", complex_human_instruction=None)
        pipe.text_encoder = None
        cond = dict(prompt_embeds=embeds, prompt_attention_mask=mask, use_resolution_binning=False)
    torch.cuda.empty_cache()
    pipe.set_progress_bar_config(disable=True)

    def step(image, strength, steps, generator):
        # Tile only the VAE, and only when large; the diffusion model always sees the whole image.
        (pipe.vae.enable_tiling if max(image.size) > 1536 else pipe.vae.disable_tiling)()
        extra = dict(cond)
        if name == "sana":
            extra.update(width=image.width, height=image.height)
            if steps != 2:
                extra["intermediate_timesteps"] = None
        return pipe(image=image, strength=strength, num_inference_steps=steps, generator=generator, **extra).images[0]

    step.pipe, step.cond = pipe, cond  # for batched use (flock.py)
    return step


def first_image(init, size, seed):
    if init == "noise":  # soft colour noise, the same picture at every size
        rng = np.random.default_rng(seed)
        small = Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))
        return small.resize((size, size), Image.BICUBIC)
    im = Image.open(init).convert("RGB")
    side = min(im.size)
    left, top = (im.width - side) // 2, (im.height - side) // 2
    return im.crop((left, top, left + side, top + side)).resize((size, size), Image.LANCZOS)


def run(step, name, size, n, strength, steps, init, seed, out, circle=False):
    out.mkdir(parents=True, exist_ok=True)
    image = first_image(init, size, seed)
    if circle:  # black outside the dome circle, inside the loop, so the model reacts to the edge
        black = Image.open(mask(size))
        image.paste(black, (0, 0), black)
    image.save(out / "0000.png")
    gen = torch.Generator("cuda").manual_seed(seed)
    times = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(1, n + 1):
        t = time.perf_counter()
        image = step(image, strength, steps, gen)
        times.append(time.perf_counter() - t)
        if circle:
            image.paste(black, (0, 0), black)
        image.save(out / f"{i:04d}.png", compress_level=1)
    info = dict(
        model=name, size=size, n=n, strength=strength, steps=steps, init=str(init), seed=seed, circle=circle,
        sec_first=round(times[0], 2), sec_per_image=round(float(np.median(times)), 2),
        peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
        std=round(float(np.asarray(image).std()), 1),
    )
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)
    return image


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--size", type=int, nargs="+", default=[1024], help="multiples of 32")
    p.add_argument("--n", type=int, default=20, help="feedback generations")
    p.add_argument("--strength", type=float, default=0.5)
    p.add_argument("--steps", type=int)
    p.add_argument("--init", default="noise", help="'noise' or an image path")
    p.add_argument("--seed", type=int, nargs="+", default=[0], help="several seeds = several independent runs")
    p.add_argument("--circle", action="store_true", help="keep only the fulldome circle, every generation")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    # Fail with an out-of-memory error instead of silently spilling into slow system RAM.
    torch.cuda.set_per_process_memory_fraction(0.95)
    step = load(a.model)
    for size in a.size:
        for seed in a.seed:
            tag = a.tag + (f"_seed{seed}" if len(a.seed) > 1 else "")
            out = Path("out") / f"{a.model}_{size}_s{a.strength}{tag and '_' + tag}"
            try:
                run(step, a.model, size, a.n, a.strength, a.steps or STEPS[a.model], a.init, seed, out, a.circle)
            except torch.cuda.OutOfMemoryError as e:
                print(f"OOM {a.model} {size}: {str(e)[:160]}", flush=True)
                torch.cuda.empty_cache()
