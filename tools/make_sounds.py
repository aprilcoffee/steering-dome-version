"""Test tracks for the visuals: drone, noise and ambient, 60 s each, with a form (black opening, build, peak,
silence, return). They are for testing the image's response, not for listening; the real sound comes later.

.venv/Scripts/python tools/make_sounds.py audio/
-> audio/drone.wav, audio/noise.wav, audio/ambient.wav, and audio/README.md with the timeline of each
"""
import sys
import wave
from pathlib import Path

import numpy as np

R, D = 44100, 60.0
t = np.arange(int(R * D)) / R
rng = np.random.default_rng(7)


def env(points):
    """Piecewise-linear envelope from (second, value) points."""
    s, v = zip(*points)
    return np.interp(t, s, v)


def tone(f, detune=0.0):
    return np.sin(2 * np.pi * np.cumsum(np.broadcast_to(f, t.shape) * (1 + detune)) / R)


def colour(x, cutoff, q=0.0):
    """Low-pass x with a cutoff in Hz that changes over time (STFT mask), optional resonant bump at the cutoff."""
    n, hop = 4096, 1024
    w = np.hanning(n)
    freqs = np.fft.rfftfreq(n, 1 / R)
    out, norm = np.zeros(len(x) + n), np.zeros(len(x) + n)
    xp = np.pad(x, (0, n))
    for i in range(0, len(x), hop):
        c = cutoff[min(i + n // 2, len(x) - 1)]
        mask = 1 / (1 + (freqs / c) ** 4) * (1 + q * np.exp(-((freqs - c) / (0.15 * c)) ** 2))
        out[i:i + n] += np.fft.irfft(np.fft.rfft(xp[i:i + n] * w) * mask) * w
        norm[i:i + n] += w ** 2
    return out[:len(x)] / np.maximum(norm[:len(x)], 1e-6)


def drone():
    lo = sum(tone(55 * k, 0.002 * np.sin(2 * np.pi * 0.05 * k * t)) / k for k in range(1, 7))
    fifth = sum(tone(82.5 * k) / k for k in range(1, 6))
    shimmer = sum(tone(55 * k) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.3 * k * t)) / 6 for k in range(9, 17))
    x = lo * env([(0, 0), (3, 0), (13, 0.6), (40, 0.7), (45, 1.0), (46, 0), (50, 0), (53, 0.35), (58, 0.25), (60, 0)])
    x += fifth * env([(0, 0), (20, 0), (28, 0.45), (44, 0.7), (46, 0), (60, 0)])
    x += shimmer * env([(0, 0), (34, 0), (44, 0.6), (46, 0), (60, 0)])
    return colour(x, env([(0, 120), (20, 300), (40, 2500), (45, 6000), (46, 200), (60, 150)]), q=1.5)


def noise():
    w = rng.standard_normal(len(t))
    wash = colour(w, env([(0, 300), (10, 4000), (16, 600), (20, 1500)]), q=2) * env([(0, 0), (2, 0), (8, 0.5), (20, 0.4), (21, 0)])
    clicks = np.zeros(len(t))
    for s in np.sort(rng.uniform(20, 30, 70) ** 1.0):  # density rises: more clicks towards 30 s
        if rng.random() < (s - 20) / 10 + 0.2:
            i = int(s * R)
            clicks[i:i + 400] += rng.standard_normal(400) * np.exp(-np.arange(400) / 60) * rng.uniform(0.4, 1)
    wall = w * env([(0, 0), (30, 0), (30.5, 0.9), (38, 0.9), (38.2, 0), (60, 0)])
    breathe = colour(w, env([(0, 800), (42, 800), (60, 3000)]), q=1) * env([(0, 0), (42, 0), (45, 0.4), (60, 0.5)])
    breathe *= 0.55 + 0.45 * np.sin(2 * np.pi * 0.1 * (t - 42))
    rumble = colour(w, np.full(len(t), 90.0)) * env([(0, 0), (42, 0), (48, 1.2), (60, 1.2)])
    return wash + clicks + wall + breathe + rumble


def ambient():
    pad = sum(tone(f, 0.003 * np.sin(2 * np.pi * 0.07 * t + f)) for f in (110, 138.6, 164.8, 220, 277.2))
    x = colour(pad, env([(0, 300), (20, 900), (30, 400), (45, 2500), (60, 600)])) * \
        env([(0, 0), (2, 0), (10, 0.5), (29, 0.5), (30, 0), (33, 0), (38, 0.6), (56, 0.6), (60, 0)])
    for s in np.concatenate([np.cumsum(rng.uniform(3.5, 7, 6)) + 6, np.cumsum(rng.uniform(1.2, 3, 12)) + 34]):
        if s < 30 or 33 < s < 58:
            i, f = int(s * R), rng.choice([440, 523.3, 659.3, 880, 1046.5, 1318.5])
            k = np.arange(min(int(4 * R), len(t) - i)) / R
            x[i:i + len(k)] += 0.5 * np.sin(2 * np.pi * f * k) * np.exp(-k * 1.5) * (1 + 0.5 * np.sin(2 * np.pi * 2.76 * f * k))
    wind = colour(rng.standard_normal(len(t)), 1200 + 900 * np.sin(2 * np.pi * 0.04 * t), q=3)
    x += wind * env([(0, 0), (12, 0), (18, 0.35), (24, 0.1), (29, 0.4), (30, 0), (44, 0), (50, 0.5), (60, 0)])
    return x


TIMELINES = {
    "drone": "0-3 s silence; 3-13 low drone fades in; 20-28 a fifth joins; 20-45 filter opens (darker to brighter); "
             "34-45 high shimmer; 45 peak; 46-50 silence; 50-60 low drone returns quietly and fades",
    "noise": "0-2 silence; 2-20 filtered noise wash, filter sweeps up (10 s) and down; 20-30 crackle, getting denser; "
             "30.5-38 white-noise wall; 38-42 silence; 42-60 breathing filtered noise over a low rumble",
    "ambient": "0-2 silence; 2-30 soft chord with sparse bell tones, wind comes and goes; 30-33 silence; "
               "33-58 brighter chord, denser bells, wind; fades out at 60",
}

if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "audio")
    out.mkdir(parents=True, exist_ok=True)
    for name, make in (("drone", drone), ("noise", noise), ("ambient", ambient)):
        x = make()
        x = x / (np.abs(x).max() + 1e-9) * 0.8
        with wave.open(str(out / f"{name}.wav"), "wb") as f:
            f.setnchannels(1), f.setsampwidth(2), f.setframerate(R)
            f.writeframes((x * 32767).astype("<i2").tobytes())
        print(name, flush=True)
    (out / "README.md").write_text("# Test tracks\n\nMade by `tools/make_sounds.py`. For testing the visuals only.\n\n"
                                   + "\n".join(f"- **{k}.wav**: {v}" for k, v in TIMELINES.items()) + "\n")
