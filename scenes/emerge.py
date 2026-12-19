"""Emerge: from black, the sound grows a slow world in soft blobs; cells open where the sound changes.

- ground: one whole-dome SD2.1 picture, morphing slowly (0.15 to 0.8 generations a second). Seen only
  through large soft blobs whose size follows the slow level, so the dome starts black and fills as the sound
  builds. Colour opens with brightness: grey and dark for a low drone, saturated when the sound brightens.
- cells: SD-Turbo hexagons, fast. Each ring follows its band (centre = low, rim = high), measured against the
  last 8 seconds: a steady sound, however loud, leaves few cells; a swell or a new layer opens many.
  Strength follows the same change: abstract stripes while the sound holds, figures and rooms when it moves.
  Noise in the sound becomes latent noise in the cells.
"""
from steering.dome import Blobs
from steering.drive import by_ring, contrast, ease, reveal, smooth
from steering.layers import Layer


def build(a, dome):
    slow = smooth(a, a.level, 2.0, 4.0)
    bright = smooth(a, a.bright, 1.0, 2.0)
    noise = smooth(a, a.noise, 0.2, 1.0)
    moves = smooth(a, contrast(a, slow, 8.0), 0.5, 2.0)
    bands = [contrast(a, smooth(a, b, 0.15, 1.2), 8.0) for b in (a.low, a.mid, a.high)]
    rings = by_ring(a, dome.ring.cpu().numpy(), *bands)
    cells = reveal(rings, seed=3, lo=0.35, hi=0.95)
    return [
        Layer("ground", shape="whole", model="sd21", strength=0.7, steps=20, warmup=60,
              rate=lambda i: 0.15 + 0.65 * slow[i],
              alpha=lambda i: ease(slow[i], 0.05, 0.6),
              mask=Blobs(size=lambda i: slow[i], count=5, speed=0.02, softness=0.3, seed=1),
              grade=lambda i: dict(sat=0.25 + 1.0 * ease(bright[i], 0.1, 0.5), gain=0.55 + 0.5 * slow[i]),
              spin=0.01),
        Layer("cells", shape="hex", model="sdturbo", strength=lambda i: 0.6 + 0.25 * moves[i], steps=4, warmup=12,
              rate=lambda i: 1.5 + 6 * noise[i] + 4 * rings[i],
              alpha=lambda i: cells[i] * 0.9,
              noise=lambda i: 0.35 * noise[i],
              grade=lambda i: dict(sat=0.4 + 0.8 * ease(bright[i], 0.1, 0.6), gain=0.8 + 0.3 * noise[i])),
    ]
