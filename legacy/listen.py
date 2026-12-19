"""What the pictures listen to: per-band loudness and hits, and the sections of the piece.

bands(path, gps) -> dict(env=[3, n], hits=[3, n], total=[n]) for low / mid / high, all 0..1, one value per generation.
sections(b, gps) -> [(start generation, end generation, silent)]
"""
import subprocess

import numpy as np

RATE, HOP_RATE, WIN = 48000, 120, 2048
EDGES = [(20, 200), (200, 2500), (2500, 16000)]  # low, mid, high in Hz


def decode(path):
    import imageio_ffmpeg

    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1",
                          "-ar", str(RATE), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def peaks(curve, min_gap, rise=0.1, floor=0.0):
    """Indices of local maxima clearly above their surroundings, at least min_gap apart."""
    out, last = [], -min_gap
    for i in range(1, len(curve) - 1):
        local = np.median(curve[max(0, i - 60):i + 60])
        if curve[i] >= curve[i - 1] and curve[i] > curve[i + 1] and curve[i] > local + rise and curve[i] >= floor and i - last >= min_gap:
            out.append(i)
            last = i
    return out


def bands(path, gps):
    x = decode(path)
    n = len(x) * gps // RATE
    hop = RATE // HOP_RATE
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (WIN // 2, WIN)), WIN)[::hop][:n * HOP_RATE // gps]
    spec = np.abs(np.fft.rfft(frames * np.hanning(WIN), axis=1))
    freqs = np.fft.rfftfreq(WIN, 1 / RATE)
    env, hits = np.zeros((3, n)), np.zeros((3, n))
    for b, (lo, hi) in enumerate(EDGES):
        part = spec[:, (freqs >= lo) & (freqs < hi)]
        db = 10 * np.log10((part ** 2).sum(1) + 1e-10)
        top = np.percentile(db, 99)
        e = np.clip((db - (top - 45)) / 45, 0, 1)
        env[b] = e.reshape(n, -1).max(1)
        if b == 0:  # low: a sudden rise in level (a kick), which a steady drone never makes.
            # A new kick climbs above everything of the last 0.25 s; the ringing after one does not.
            recent = np.array([e[max(0, i - 30):max(1, i - 2)].max() for i in range(len(e))])
            flux = np.maximum(e - recent, 0)
        else:
            flux = np.maximum(np.diff(np.log1p(part * 10), axis=0, prepend=np.log1p(part[:1] * 10)), 0).sum(1)
        flux /= flux.max() + 1e-9
        gap = int(HOP_RATE * (0.3 if b == 0 else 0.12))  # a kick rings longer than a pluck or a tick
        for i in peaks(flux, gap, floor=0.4 if b == 0 else 0.25):  # only clear hits, not the drone wobbling
            g = min(i * gps // HOP_RATE, n - 1)
            hits[b, g] = max(hits[b, g], flux[i])
        if hits[b].max() > 0:
            hits[b] /= hits[b].max()
    db = 20 * np.log10(np.sqrt((np.pad(x, (0, n * RATE // gps - len(x)))[:n * RATE // gps].reshape(n, -1) ** 2).mean(1)) + 1e-6)
    total = np.clip((db - (np.percentile(db, 99) - 45)) / 45, 0, 1)
    return dict(env=env, hits=hits, total=total)


def sections(b, gps, window=1.5, min_len=3.0):
    """Cut where the sound changes most (loudness and band balance before vs after), then mark silent parts."""
    w = max(1, int(window * gps))
    feats = np.vstack([b["total"], b["env"], [(b["hits"][k] > 0).astype(float) for k in range(3)]])
    n = feats.shape[1]
    novelty = np.zeros(n)
    for g in range(w, n - w):
        novelty[g] = np.abs(feats[:, g:g + w].mean(1) - feats[:, g - w:g].mean(1)).sum()
    cuts, gap = [], int(min_len * gps)
    for g in np.argsort(-novelty):
        if novelty[g] < 0.3 * novelty.max():
            break
        if all(abs(g - c) >= gap for c in cuts) and gap <= g <= n - gap:
            cuts.append(int(g))
    edges = [0] + sorted(cuts) + [n]
    return [(s, e, bool(b["total"][s:e].mean() < 0.15)) for s, e in zip(edges, edges[1:])]
