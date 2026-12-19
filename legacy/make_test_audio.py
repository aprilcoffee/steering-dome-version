"""A 30 s synthetic test track (drone, swells, hits, a sudden silence), until a real sound piece exists.

.venv/Scripts/python legacy/make_test_audio.py out/audio/test.wav
"""
import sys
import wave
from pathlib import Path

import numpy as np

RATE, LENGTH = 48000, 30.0
rng = np.random.default_rng(3)
t = np.arange(int(RATE * LENGTH)) / RATE


def env(points):
    """Piecewise-linear loudness curve from (time, level) points."""
    x, y = zip(*points)
    return np.interp(t, x, y)


def lowpass(x, k):
    return np.convolve(x, np.ones(k) / k, mode="same")


# Drone: two detuned low tones and filtered noise, following a loudness curve.
level = env([(0, 0.08), (6, 0.12), (11, 0.55), (17, 0.7), (18, 0.03), (21.5, 0.05), (27, 0.9), (29, 0.6), (30, 0)])
drone = (np.sin(2 * np.pi * 55 * t) + 0.6 * np.sin(2 * np.pi * 82.7 * t + np.sin(2 * np.pi * 0.2 * t))
         + 0.5 * lowpass(rng.standard_normal(len(t)), 40))
out = level * drone * 0.35

# Hits: short noise bursts with a pitched thump; sparse, then denser, then almost none, then fastest.
hits = list(np.arange(1.5, 6, 2.2)) + list(np.arange(6, 12, 1.0)) + list(np.arange(12, 18, 0.5))
hits += [19.2, 20.8] + list(np.arange(22, 27, 0.75)) + list(np.arange(27, 29.2, 0.375))
for h in hits:
    i, n = int(h * RATE), int(0.35 * RATE)
    k = np.arange(min(n, len(t) - i)) / RATE
    loud = 0.25 + 0.75 * level[i] + rng.uniform(-0.1, 0.1)
    thump = np.sin(2 * np.pi * (45 + 120 * np.exp(-k * 30)) * k) * np.exp(-k * 9)
    hiss = rng.standard_normal(len(k)) * np.exp(-k * 25) * 0.5
    out[i:i + len(k)] += loud * (thump + hiss) * 0.6

out = np.tanh(out * 1.4) * 0.8
stereo = np.stack([out, np.roll(out, 240)], 1)  # 5 ms apart, a little width
path = Path(sys.argv[1])
path.parent.mkdir(parents=True, exist_ok=True)
with wave.open(str(path), "wb") as w:
    w.setnchannels(2), w.setsampwidth(2), w.setframerate(RATE)
    w.writeframes((stereo * 32767).astype("<i2").tobytes())
print(path, f"{LENGTH}s", len(hits), "hits")
