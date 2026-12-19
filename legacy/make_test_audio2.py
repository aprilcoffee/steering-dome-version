"""A 30 s test track with separate layers and a clear form, to judge sound-to-picture mappings by.

.venv/Scripts/python legacy/make_test_audio2.py out/audio/test2.wav

Layers: low drone, kick (low), plucked notes (mid, 300-1500 Hz), ticks (high, 6-12 kHz).
Form:   0-6 s    drone alone, a few plucks
        6-12 s   kick enters every 1 s, plucks every 0.5 s
        12-18 s  ticks enter (every 0.25 s), kick every 0.5 s: densest
        18-21 s  real silence
        21-26 s  plucks alone, slow, and a long swell of the drone
        26-30 s  everything, then a cut at 29.5 s
"""
import sys
import wave
from pathlib import Path

import numpy as np

RATE = 48000
t = np.arange(RATE * 30) / RATE
rng = np.random.default_rng(7)
out = np.zeros_like(t)


def env(points):
    x, y = zip(*points)
    return np.interp(t, x, y)


def add(at, sound, gain):
    i = int(at * RATE)
    n = min(len(sound), len(out) - i)
    out[i:i + n] += gain * sound[:n]


drone = env([(0, 0.15), (6, 0.2), (12, 0.25), (18, 0.25), (18.05, 0), (21, 0), (23, 0.15), (26, 0.45), (29.5, 0.4), (29.55, 0), (30, 0)])
out += drone * (np.sin(2 * np.pi * 55 * t) + 0.5 * np.sin(2 * np.pi * 110.3 * t)) * 0.6

k = np.arange(int(0.4 * RATE)) / RATE
kick = np.sin(2 * np.pi * (40 + 110 * np.exp(-k * 35)) * k) * np.exp(-k * 8)
p = np.arange(int(0.6 * RATE)) / RATE
tk = np.arange(int(0.05 * RATE)) / RATE
tick_noise = rng.standard_normal(len(tk))
tick = np.diff(np.concatenate([[0], tick_noise])) * np.exp(-tk * 90)  # differenced noise: mostly high
notes = [330, 392, 440, 523, 587, 659, 784, 880]


def pluck(f):
    return (np.sin(2 * np.pi * f * p) + 0.3 * np.sin(4 * np.pi * f * p)) * np.exp(-p * 7)


for s in np.arange(6, 18, 1.0):
    add(s, kick, 0.9)
for s in np.arange(12.5, 18, 1.0):
    add(s, kick, 0.9)
for s in np.arange(26, 29.5, 0.5):
    add(s, kick, 1.0)
plucks = [1.0, 2.5, 4.2] + list(np.arange(6.25, 12, 0.5)) + list(np.arange(12.25, 18, 0.5)) + [21.5, 23.0, 24.0, 24.75, 25.5] \
    + list(np.arange(26.25, 29.5, 0.25))
for s in plucks:
    add(s, pluck(notes[rng.integers(len(notes))]), 0.35)
for s in list(np.arange(12, 18, 0.25)) + list(np.arange(26.125, 29.5, 0.25)):
    add(s, tick, 0.5)

out = np.tanh(out * 1.3) * 0.85
stereo = np.stack([out, np.roll(out, 240)], 1)
path = Path(sys.argv[1])
path.parent.mkdir(parents=True, exist_ok=True)
with wave.open(str(path), "wb") as w:
    w.setnchannels(2), w.setsampwidth(2), w.setframerate(RATE)
    w.writeframes((stereo * 32767).astype("<i2").tobytes())
print(path)
