"""Horizon: the brightness of the sound moves the image between horizon and zenith.

- sky: a whole-dome SDXL-Turbo loop seen through a soft ring. A dark, low sound keeps the ring down at the
  horizon, thin, like dusk around the audience; as the sound brightens the ring rises towards the zenith
  and widens with the level. Noise turns into latent noise and a faster pace.
- sun: the centre cells (rings 0 and 1), SD1.5, slow. They glow only when the sound is bright, as if the
  zenith opened.
"""
from steering.dome import Band
from steering.drive import ease, smooth
from steering.layers import Layer


def build(a, dome):
    slow = smooth(a, a.level, 1.5, 4.0)
    bright = smooth(a, a.bright, 1.5, 3.0)
    noise = smooth(a, a.noise, 0.3, 1.5)
    up = ease(bright, 0.05, 0.6)
    near = (dome.ring.cpu().numpy() <= 1).astype(float)
    return [
        Layer("sky", shape="whole", model="turbo", strength=0.7, steps=4, warmup=20, seed=21,
              rate=lambda i: 0.6 + 2.5 * slow[i] + 5 * noise[i],
              alpha=lambda i: ease(slow[i], 0.03, 0.45),
              noise=lambda i: 0.15 + 0.3 * noise[i],  # 0.15 floor: SDXL-Turbo goes flat without it
              mask=Band(centre=lambda i: 0.92 - 0.7 * up[i], width=lambda i: 0.05 + 0.35 * slow[i], softness=0.18),
              grade=lambda i: dict(sat=0.4 + 0.8 * up[i], gain=0.5 + 0.6 * slow[i]), spin=0.01),
        Layer("sun", shape="hex", model="sd15", strength=0.7, steps=16, warmup=20, seed=22,
              rate=lambda i: 0.3 + 0.5 * up[i],
              alpha=lambda i: near * ease(bright[i], 0.25, 0.7),
              grade=lambda i: dict(sat=0.8, gain=0.7 + 0.5 * up[i])),
    ]
