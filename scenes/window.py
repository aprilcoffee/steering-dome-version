"""Window: one model's big shapes become the window onto another model's world.

- shape (hidden): a whole-dome SDXL-Turbo loop at low strength. It settles into large smooth colour fields and
  turns slowly. It is never shown; its brightness is the mask. (SD-Turbo here gave small dashes: confetti.)
- world: a whole-dome SD1.5 loop, rich scenes, morphing slowly. Seen only where `shape` is bright, so its
  rooms and figures appear through moving holes in the black. The louder, the wider the holes open.
- grain: SD-Turbo hexagons at high strength (figures) seen only where `shape` is dark (the inverse window), and only when the sound
  is noisy. Noise in the sound turns into a second texture filling the gaps.
"""
from steering.drive import ease, smooth
from steering.layers import Layer, Luma


def build(a, dome):
    slow = smooth(a, a.level, 1.5, 3.5)
    noise = smooth(a, a.noise, 0.3, 1.5)
    bright = smooth(a, a.bright, 1.0, 3.0)
    return [
        # SDXL-Turbo at low strength settles into large smooth colour fields: big soft windows. A little latent
        # noise with the level keeps the fields moving instead of freezing flat.
        Layer("shape", shape="whole", model="turbo", strength=0.5, steps=2, warmup=30, show=False,
              rate=lambda i: 0.4 + 2.5 * slow[i] + 4 * noise[i], spin=lambda i: 0.015 + 0.05 * slow[i], seed=4,
              noise=lambda i: 0.15 + 0.3 * noise[i]),
        Layer("world", shape="whole", model="sd15", strength=0.75, steps=16, warmup=30, seed=5,
              rate=lambda i: 0.2 + 0.8 * slow[i],
              alpha=lambda i: ease(slow[i], 0.02, 0.5),
              mask=Luma("shape", lo=lambda i: 0.8 - 0.55 * slow[i], hi=lambda i: 0.95 - 0.4 * slow[i]),
              grade=lambda i: dict(sat=0.5 + 0.7 * ease(bright[i], 0.1, 0.5), gain=0.6 + 0.6 * slow[i])),
        Layer("grain", shape="hex", model="sdturbo", strength=0.8, steps=4, warmup=8, seed=6,
              rate=lambda i: 2 + 8 * noise[i],
              alpha=lambda i: ease(noise[i], 0.1, 0.7) * 0.85,
              noise=lambda i: 0.4 * noise[i],
              mask=Luma("shape", lo=0.35, hi=0.6, invert=True),
              grade=lambda i: dict(sat=0.3 + 0.5 * bright[i], gain=0.7 + 0.4 * noise[i])),
    ]
