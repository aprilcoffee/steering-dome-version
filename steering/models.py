"""Promptless img2img models that feed back in latent space.

    m = get("sdturbo")
    z = m.encode(pictures)               # pictures [B, 3, 512, 512] in [0, 1] -> latents [B, 4, 64, 64]
    z = m.step(z, strength, steps, gen)  # one feedback step, latent in, latent out
    pictures = m.decode(z)               # TAESD (fast) by default; m.decode(z, full=True) for the real VAE

The prompt is empty and CFG is off (guidance 1.0), so the model only ever sees its own picture. The safety
checker is a pass-through (it would cut the loop off). Feeding back latents skips the VAE encode, which costs
more than a one-step turbo update; decoding with TAESD costs a tenth of the real VAE. `roundtrip` puts a
picture through the real VAE when a layer wants the pixel loop of the paper back.
"""
import math
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # cached weights only; see README for the download commands

import torch

REPOS = {
    "sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "sd21": "sd2-community/stable-diffusion-2-1-base",
    "sdturbo": "stabilityai/sd-turbo",
    "turbo": "stabilityai/sdxl-turbo",
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    "refiner": "stabilityai/stable-diffusion-xl-refiner-1.0",
}
XL = {"turbo", "sdxl", "refiner"}
_loaded, _tiny = {}, {}


def tiny(xl):
    """TAESD decoder for SD (xl=False) or SDXL latents; shared by all models of that family."""
    if xl not in _tiny:
        from diffusers import AutoencoderTiny

        _tiny[xl] = AutoencoderTiny.from_pretrained("madebyollin/taesdxl" if xl else "madebyollin/taesd",
                                                    torch_dtype=torch.float16).to("cuda")
    return _tiny[xl]


class Model:
    def __init__(self, name):
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        self.name, self.xl = name, name in XL
        if self.xl:
            from diffusers import AutoencoderKL, StableDiffusionXLImg2ImgPipeline

            vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
            self.pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                REPOS[name], vae=vae, variant="fp16", torch_dtype=torch.float16).to("cuda")
            with torch.no_grad():
                e, _, pooled, _ = self.pipe.encode_prompt("", device="cuda", do_classifier_free_guidance=False)
            self.cond = dict(prompt_embeds=e, pooled_prompt_embeds=pooled)
            self.pipe.text_encoder = self.pipe.text_encoder_2 = None
        else:
            from diffusers import StableDiffusionImg2ImgPipeline

            self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                REPOS[name], variant="fp16", torch_dtype=torch.float16, safety_checker=None,
                feature_extractor=None, requires_safety_checker=False).to("cuda")
            self.pipe.run_safety_checker = lambda image, device, dtype: (image, None)
            if name in ("sd15", "sd21"):
                # Their default PNDM never finishes its warm-up in 1 to 4 steps and blows up in a latent loop.
                from diffusers import DDIMScheduler

                self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
            with torch.no_grad():
                e, _ = self.pipe.encode_prompt("", "cuda", 1, False)
            self.cond = dict(prompt_embeds=e)
            self.pipe.text_encoder = None
        self.pipe.unet.to(memory_format=torch.channels_last)
        self.pipe.set_progress_bar_config(disable=True)
        self.scale = self.pipe.vae.config.scaling_factor
        self.tiny = tiny(self.xl)
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def encode(self, x):
        return self.pipe.vae.encode(x.half() * 2 - 1).latent_dist.mean * self.scale

    @torch.inference_mode()
    def decode(self, z, full=False):
        if full:
            return (self.pipe.vae.decode(z / self.scale).sample.float() / 2 + 0.5).clamp(0, 1)
        return (self.tiny.decode(z.half()).sample.float() / 2 + 0.5).clamp(0, 1)

    @torch.inference_mode()
    def roundtrip(self, z):
        """Through the real VAE and back, as the pixel loop does every step."""
        return self.encode(self.decode(z, full=True))

    @torch.inference_mode()
    def step(self, z, strength, steps, generator):
        """One feedback step for every latent in z. At least one denoising step always runs."""
        steps = max(steps, math.ceil(1 / max(strength, 1e-3)))
        cond = {k: v.expand(len(z), *v.shape[1:]) for k, v in self.cond.items()}
        return self.pipe(image=z.half(), strength=strength, num_inference_steps=steps, generator=generator,
                         guidance_scale=1.0, output_type="latent", **cond).images


def get(name):
    """Load once, share between layers."""
    if name not in _loaded:
        _loaded[name] = Model(name)
    return _loaded[name]
