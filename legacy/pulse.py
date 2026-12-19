"""Version C: A and B together, with the sound made visible as light as well as change.

.venv/Scripts/python legacy/pulse.py out/pulse/test out/audio/test2.wav
bash legacy/encode_sound.sh out/pulse/test out/audio/test2.wav out/share/<name>.mp4 12

- Form = style (B): each non-silent section sends a new model spiralling out from the centre. A wave that follows
  a silence first pushes noise into each cell, so a model that cannot grow out of a flat colour gets material.
- Band = ring (A): low acts on centre + ring 1, mid on ring 2, high on the rim; each hit takes the next cell of its
  ring clockwise, with noise and a strong step that decays. A mid hit on a kick's frame is the kick's attack: dropped.
- Light: each ring's brightness follows its band's level (fast attack, slow release), and a hit cell flashes and
  fades. The eye reads light at once; a change of picture takes a few generations. Silence goes dim and drifts.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from form import STYLES
from listen import bands, sections
from sound import FADE
from stage import Stage

BAND = {0: 0, 1: 0, 2: 1, 3: 2}  # ring -> band

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("audio", type=Path)
    a.add_argument("--gps", type=int, default=12)
    a.add_argument("--wave", type=float, default=1.5, help="seconds for a new style to reach the rim")
    a.add_argument("--drift", type=float, default=0.45, help="strength factor of the drift in silence")
    a.add_argument("--hit", type=float, nargs=2, default=[0.95, 0.3], help="strength at a hit, and where it falls to")
    a.add_argument("--decay", type=float, default=0.4, help="seconds for a hit's strength to fall by e")
    a.add_argument("--light", type=float, nargs=2, default=[0.35, 0.9], help="ring brightness at silence and at full level")
    a.add_argument("--flash", type=float, default=0.45, help="extra brightness of a hit cell, fading with --decay")
    a.add_argument("--release", type=float, default=0.35, help="seconds for a ring's light to fall by e")
    a.add_argument("--seed", type=int, default=1)
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    b = bands(a.audio, a.gps)
    n = b["total"].shape[0]
    parts = sections(b, a.gps)
    st = Stage(a.out, STYLES, a.seed)
    rng = np.random.default_rng(a.seed)
    rings = [[st.cells[(0, 0)]] + st.ring(1), st.ring(2), st.ring(3)]
    for s in st.cells.values():
        s.left, s.kind, s.h, s.lit = 0, None, 0.0, 99

    # Waves, as in form.py; a wave after silence also carries noise.
    starts, style, log, was_silent = {}, -1, [], False
    for s0, e0, silent in parts:
        if silent:
            log.append(dict(second=round(s0 / a.gps, 2), what="silence"))
            was_silent = True
            continue
        style = (style + 1) % len(STYLES)
        log.append(dict(second=round(s0 / a.gps, 2), what=STYLES[style][0]))
        for c in st.cells.values():
            turn = ((c.angle + math.pi / 2) % (2 * math.pi)) / (2 * math.pi)
            g = s0 + round((c.ring + turn) / 4 * a.wave * a.gps)
            starts.setdefault(g, []).append((c, style, was_silent))
        was_silent = False
    silent_at = np.zeros(n, bool)
    for s0, e0, silent in parts:
        silent_at[s0:e0] = silent

    hits = b["hits"].copy()
    kick = hits[0] > 0
    hits[1, kick | np.roll(kick, 1)] = 0  # the kick's attack leaks into mid
    cursor, level, times, dropped = [0, 0, 0], np.zeros(3), [], int(((b["hits"][1] > 0) & ~(hits[1] > 0)).sum())
    fall = math.exp(-1 / (a.release * a.gps))

    def q(style, strength):
        """Round strength to what the style's steps can do, so cells batch together."""
        steps = STYLES[style][2]
        return min(1.0, (max(1, min(steps, int(steps * strength))) + 0.5) / steps)

    for g in range(n):
        t = time.time()
        for c, k, after_silence in starts.get(g, []):
            if after_silence:
                st.noise(c, 0.4)
            c.style, c.age, c.left, c.kind = k, 0, round(1.5 * a.gps), "wave"
        level = np.maximum(b["env"][:, g] * (not silent_at[g]), level * fall)
        if not silent_at[g]:
            for band in range(3):
                if hits[band, g] > 0:
                    r = rings[band]
                    c = r[cursor[band] % len(r)]
                    cursor[band] += 1
                    c.h = float(hits[band, g])
                    st.noise(c, 0.35 + 0.3 * c.h)
                    c.age, c.left, c.kind, c.lit = 0, round(1.0 * a.gps), "hit", 0
        work = []
        for c in st.cells.values():
            k = STYLES[c.style][1]
            if silent_at[g]:
                work.append((c, q(c.style, k * a.drift)))
            elif c.left > 0 and c.kind == "hit":
                lo, hi = a.hit[1], a.hit[0] * (0.7 + 0.3 * c.h)
                work.append((c, q(c.style, lo + (hi - lo) * math.exp(-c.age / (a.decay * a.gps)))))
            elif c.left > 0:
                work.append((c, q(c.style, k * (0.5, 0.7, 0.85)[c.age] if c.age < 3 else k)))
        st.run(work)
        for c, _ in work:
            if silent_at[g]:
                st.paint(c, 0.5)
            else:
                st.paint(c, 1.0 if c.kind == "hit" else (FADE[c.age] if c.age < len(FADE) else 1.0))
                c.age += 1
                c.left -= 1
        lo, hi = a.light
        gain = {}
        for c in st.cells.values():
            flash = a.flash * c.h * math.exp(-c.lit / (a.decay * a.gps))
            gain[c] = lo + (hi - lo) * level[BAND[c.ring]] + flash
            c.lit += 1
        st.save(g, gain)
        times.append(time.time() - t)
        if g % 60 == 0:
            print(f"{g} {'silent' if silent_at[g] else ''} active={len(work)} {times[-1]:.2f}s", flush=True)
    st.close()
    info = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, "styles": STYLES,
            "generations": n, "sections": log, "mid_hits_dropped_as_kick": dropped,
            "hits_per_band": [int((hits[k] > 0).sum()) for k in range(3)], "seconds_total": round(sum(times))}
    (a.out / "info.json").write_text(json.dumps(info, indent=2))
    print("done", json.dumps(info), flush=True)
