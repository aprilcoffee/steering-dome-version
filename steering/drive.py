"""Ways to turn sound features into layer controls. Each returns a numpy array over frames ([T] or [T, cells]),
so a scene can pass `lambda i: x[i]`.

    s = smooth(a, a.level, 1.5, 4.0)                 # slow: rises over 1.5 s, falls over 4 s
    c = contrast(a, s, 8.0)                          # the same against the last 8 s: change, not loudness
    rings = by_ring(a, dome_rings, a.low, a.mid, a.high)   # [T, 37]: each ring follows its band
    show = reveal(rings, seed=1)                     # cells appear one by one as their band gets louder
    hits = sparks(a, a.onset, n=37, seed=2)          # random cells flash on attacks and fade
"""
import numpy as np


def smooth(a, x, attack, release):
    return a.follow(x, attack, release)


def ease(x, lo=0.0, hi=1.0):
    t = np.clip((np.asarray(x) - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def contrast(a, x, window=8.0, floor=0.15):
    """x against its own recent past: 0 at the lowest value of the last `window` seconds, 1 at the highest.
    A steady sound, however loud, stays near 0; a swell or a new layer in the sound goes towards 1.
    `floor` keeps tiny wobbles in a flat stretch from looking like big changes."""
    x = np.asarray(x, float)
    k = max(1, int(window * a.fps))
    lo = np.array([x[max(0, i - k):i + 1].min() for i in range(len(x))])
    hi = np.array([x[max(0, i - k):i + 1].max() for i in range(len(x))])
    return np.clip((x - lo) / np.maximum(hi - lo, floor), 0, 1)


def by_ring(a, rings, low, mid, high):
    """[T, n] band level per cell: rings 0 and 1 follow low, ring 2 mid, ring 3 high."""
    band = np.stack([low, mid, high], 1)            # T, 3
    which = np.clip(np.asarray(rings) - 1, 0, 2)    # ring 0,1 -> 0; 2 -> 1; 3 -> 2
    return band[:, which]


def reveal(level, seed=0, lo=0.25, hi=0.95, width=0.12):
    """Each cell gets its own threshold between lo and hi; it fades in as level passes it.
    level: [T] or [T, n]. Returns [T, n] in [0, 1]. Louder = more cells, quiet = few or none."""
    level = np.asarray(level)
    n = level.shape[1] if level.ndim == 2 else 37
    thr = np.random.default_rng(seed).uniform(lo, hi, n)
    lv = level if level.ndim == 2 else level[:, None]
    return ease(lv, thr - width / 2, thr + width / 2)


def sparks(a, onset, n=37, seed=0, threshold=0.35, decay=0.8, gap=0.12):
    """[T, n]: on each onset peak above threshold, one random cell jumps to the onset strength and fades
    with time constant `decay` seconds."""
    rng = np.random.default_rng(seed)
    out = np.zeros((len(onset), n))
    k, last = np.exp(-1 / (decay * a.fps)), -10 ** 9
    for i in range(1, len(onset) - 1):
        out[i] = out[i - 1] * k
        if onset[i] > threshold and onset[i] >= onset[i - 1] and onset[i] >= onset[i + 1] and i - last >= gap * a.fps:
            out[i, rng.integers(n)] = onset[i]
            last = i
    return np.clip(out, 0, 1)
