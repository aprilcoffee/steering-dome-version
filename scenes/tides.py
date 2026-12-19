"""Tides: three speeds at once, and colour as the main response to the sound.

- deep: a whole-dome SD1.5 loop that changes model with every section of the sound (and gets a new seed each
  time). Very slow: one generation every 2 to 5 seconds, blended at 30 fps, so it morphs like weather.
  Colour: a drone keeps it dark, warm and desaturated; as the sound brightens it cools and saturates;
  noise bleaches it towards white. Its visibility follows the slow level, so silences go black.
- swell: hexagons in the outer two rings, SDXL-Turbo at a medium pace, rising and falling with the mid
  and high bands as a ring of light around the deep layer.
- sparks: SD-Turbo hexagons added on top (glow), only on attacks: a cell flares and fades over a second.
"""
import numpy as np

from steering.drive import by_ring, ease, reveal, smooth, sparks
from steering.layers import Layer


def build(a, dome):
    slow = smooth(a, a.level, 2.5, 5.0)
    bright = smooth(a, a.bright, 2.0, 4.0)
    noise = smooth(a, a.noise, 0.5, 2.0)
    ring = dome.ring.cpu().numpy()
    bands = by_ring(a, ring, *(smooth(a, b, 0.4, 2.0) for b in (a.low, a.mid, a.high)))
    outer = reveal(bands, seed=8, lo=0.4, hi=0.95) * (ring >= 2)
    hits = sparks(a, a.onset, n=dome.n, seed=9, threshold=0.3, decay=0.9)
    warm, cool = np.array([1.15, 0.92, 0.72]), np.array([0.78, 0.95, 1.2])

    def colour(i):
        b, n = ease(bright[i], 0.05, 0.4), noise[i]
        tint = warm + (cool - warm) * b
        return dict(sat=(0.35 + 0.9 * b) * (1 - 0.7 * n), gain=0.45 + 0.55 * slow[i] + 0.5 * n,
                    tint=tuple(tint * (1 - n) + n), tint_amount=0.8)

    return [
        Layer("deep", shape="whole", model="sd15", strength=0.7, steps=16, warmup=30, seed=11,
              models_by_section=[("sd15", 0.7, 16), ("sd21", 0.7, 20), ("turbo", 0.75, 4), ("sd15", 0.8, 16)],
              rate=lambda i: 0.2 + 0.3 * slow[i],
              alpha=lambda i: ease(slow[i], 0.03, 0.5),
              noise=lambda i: 0.4 * noise[i],
              grade=colour, spin=0.006),
        Layer("swell", shape="hex", model="turbo", strength=0.75, steps=4, warmup=10, seed=12,
              rate=lambda i: 0.8 + 3 * bands[i],
              alpha=lambda i: outer[i] * 0.8,
              noise=0.15,  # SDXL-Turbo collapses to flat colour in the latent loop without it
              grade=colour),
        Layer("sparks", shape="hex", model="sdturbo", strength=0.75, steps=4, warmup=10, seed=13, blend="add",
              rate=lambda i: 2 + 10 * hits[i],
              alpha=lambda i: hits[i] * 0.9,
              noise=lambda i: 0.5 * hits[i]),
    ]
