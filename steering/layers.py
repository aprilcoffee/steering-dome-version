"""A layer = one feedback system drawn on the dome: 37 hexagon cells or one whole-dome picture.

Every parameter can be a number or a function of the frame index i (see scenes/ for examples). For hexagon
layers, rate, alpha and noise may also return one value per cell (an array of 37).

    Layer("ground", shape="whole", model="sd21", strength=0.6, steps=20,
          rate=lambda i: 0.2 + a.level[i],   # generations per second
          alpha=lambda i: a.level[i],        # how visible
          noise=lambda i: a.noise[i] * 0.3,  # latent noise mixed in before each generation
          mask=Blobs(...), grade=lambda i: dict(sat=..., gain=...))

Smoothness: between two generations a cell shows a blend of the last two pictures, eased, at the video
frame rate. A slow layer (0.2 generations a second) morphs over five seconds; a fast one (8 a second) reacts
within a frame or two. Cells that are invisible do not generate, so black costs nothing.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from . import models
from .dome import TILE, Band, Blobs, grade, smoothstep


def at(x, i):
    return x(i) if callable(x) else x


class Luma:
    """Mask from another layer's brightness: where that layer is bright, this one shows. The source layer
    renders first; it can be hidden (show=False) and still generate. lo and hi may be functions of i and apply
    to the source's brightness rescaled to 0..1 within each frame."""

    def __init__(self, of, lo=0.3, hi=0.7, blur=0, invert=False):
        self.of, self.lo, self.hi, self.blur, self.invert = of, lo, hi, blur, invert


class Layer:
    def __init__(self, name, shape="hex", model="sdturbo", strength=0.5, steps=2, rate=2.0, alpha=1.0,
                 noise=0.0, mask=None, grade=None, models_by_section=None, blend="over", spin=0.0, zoom=1.0,
                 show=True, seed=1, start="noise", full_decode=None, roundtrip_every=0, warmup=0):
        self.name, self.shape, self.model_name = name, shape, model
        self.strength, self.steps, self.rate, self.alpha, self.noise = strength, steps, rate, alpha, noise
        self.mask, self.grade, self.blend, self.show = mask, grade, blend, show
        self.by_section = models_by_section  # [(model, strength, steps), ...] cycled at each new section
        self.spin, self.zoom, self.seed, self.start = spin, zoom, seed, start
        self.full_decode = (shape == "whole") if full_decode is None else full_decode
        self.roundtrip_every, self.warmup = roundtrip_every, warmup
        self.angle = 0.0
        self.last = None  # last composited picture, for Luma masks

    def setup(self, dome, sound):
        self.dome, self.sound, self.fps = dome, sound, sound.fps
        self.n = dome.n if self.shape == "hex" else 1
        self.section = -1
        self._use(self.model_name, self.strength, self.steps, section=0)
        g = torch.Generator("cuda").manual_seed(self.seed)
        if self.start == "black":
            x = torch.zeros(self.n, 3, TILE, TILE, device="cuda")
        else:  # soft colour noise, different in every cell
            x = F.interpolate(torch.rand(self.n, 3, 12, 12, device="cuda", generator=g), size=TILE, mode="bicubic").clamp(0, 1)
        self.z = self.m.encode(x)
        # Pre-roll: the world already exists in the dark before the sound reveals it.
        strength = self.strength(0) if callable(self.strength) else self.strength
        for _ in range(self.warmup):
            self.z = self.m.step(self.z, strength, self.steps, self.gen)
        x = self.m.decode(self.z, full=self.full_decode) if self.warmup else x
        self.prev, self.next = x.half(), x.half().clone()
        self.phase = torch.zeros(self.n, device="cuda")
        self.generations = 0

    def _use(self, name, strength, steps, section):
        old = getattr(self, "m", None)
        self.m = models.get(name)
        self.cur = (strength, steps)
        # A new model gets a new seed: a fresh noise stream helps it leave the old model's attractor.
        self.gen = torch.Generator("cuda").manual_seed(self.seed + 1000 * section)
        if old is not None and old.xl != self.m.xl:  # SD and SDXL latents differ: go through pixels
            self.z = self.m.encode(old.decode(self.z, full=True))

    def _vec(self, x, i):
        v = at(x, i)
        return torch.as_tensor(np.broadcast_to(np.asarray(v, np.float32), (self.n,)).copy(), device="cuda")

    def update(self, i):
        """Advance the clocks; generate for the cells whose time has come. Returns how many were generated."""
        if self.by_section:
            s = int(self.sound.section[i])
            if s != self.section:
                self.section = s
                self._use(*self.by_section[s % len(self.by_section)], section=s)
        strength, steps = at(self.strength, i) if self.by_section is None else self.cur[0], self.cur[1]
        alpha, rate = self._vec(self.alpha, i), self._vec(self.rate, i)
        live = (alpha > 0.003) | (not self.show)
        self.phase = torch.where(live, self.phase + rate / self.fps, self.phase)
        due = (self.phase >= 1).nonzero()[:, 0]
        if len(due) == 0:
            return 0
        self.phase[due] = (self.phase[due] - 1).clamp(max=0.5)
        z = self.z[due]
        amount = self._vec(self.noise, i)[due]
        if float(amount.max()) > 0:
            eps = torch.randn(z.shape, device="cuda", generator=self.gen, dtype=z.dtype)
            z = z + (eps - z) * amount.view(-1, 1, 1, 1).to(z.dtype)
        z = self.m.step(z, float(strength), int(steps), self.gen)
        self.generations += 1
        if self.roundtrip_every and self.generations % self.roundtrip_every == 0:
            z = self.m.roundtrip(z)
        self.z[due] = z
        self.prev[due] = self.next[due]
        self.next[due] = self.m.decode(z, full=self.full_decode).half()
        return len(due)

    def picture(self, i):
        """The layer's picture on the dome, [3, S, S], and its alpha [S, S]."""
        w = smoothstep(0, 1, self.phase.clamp(0, 1)).half().view(-1, 1, 1, 1)
        tex = self.prev + (self.next - self.prev) * w
        if self.shape == "hex":
            rgb = self.dome.hex_image(tex)
            a = self.dome.per_cell(self._vec(self.alpha, i)) * self.dome.edge
        else:
            self.angle += float(at(self.spin, i)) / self.fps
            rgb = self.dome.whole_image(tex, self.angle, float(at(self.zoom, i)))
            a = torch.full_like(self.dome.r, float(self._vec(self.alpha, i)[0]))
        if self.grade is not None:
            rgb = grade(rgb, **at(self.grade, i))
        return rgb, a

    def mask_for(self, i, layers):
        if self.mask is None:
            return 1.0
        if isinstance(self.mask, (Blobs, Band)):
            return self.mask(self.dome, i, self.fps)
        src = layers[self.mask.of].last
        if src is None:
            return 0.0
        luma = (src.float() * torch.tensor([0.299, 0.587, 0.114], device="cuda")[:, None, None]).sum(0)
        # relative to this frame's own range, so lo/hi mean "the brightest part" whatever the model's palette
        luma = (luma - luma.min()) / (luma.max() - luma.min()).clamp(min=1e-3)
        if self.mask.blur:
            k = self.mask.blur
            luma = F.avg_pool2d(luma[None, None], k * 2 + 1, 1, k)[0, 0]
        m = smoothstep(float(at(self.mask.lo, i)), float(at(self.mask.hi, i)), luma)
        return 1 - m if self.mask.invert else m
