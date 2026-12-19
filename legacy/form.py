"""Version B: the form of the piece decides the pictures' form; silence is where the system speaks for itself.

.venv/Scripts/python legacy/form.py out/form/test out/audio/test2.wav
bash legacy/encode_sound.sh out/form/test out/audio/test2.wav out/share/<name>.mp4 6

- The sound is cut into sections where it changes most (listen.sections). Each section that is not silent gets
  the next style; on its first beat a wave of that style spirals out from the centre to the rim (about 1.5 s),
  each cell continuing its own picture in the new model.
- Inside a section, each hit nudges one random cell, softly and in the same style: variation, not change.
- A silent section reverses the roles: no sound, so every cell drifts slowly on its own (the promptless loop with
  nothing steering it), and stops when the sound comes back.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from listen import bands, sections
from sound import FADE, RAMP
from stage import Stage

STYLES = [("sdturbo", 0.8, 4), ("sd15", 0.85, 40), ("turbo", 0.75, 8), ("sd21", 0.65, 50)]

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("audio", type=Path)
    a.add_argument("--gps", type=int, default=6)
    a.add_argument("--wave", type=float, default=1.5, help="seconds for a new style to reach the rim")
    a.add_argument("--drift", type=float, default=0.45, help="strength factor of the drift in silence")
    a.add_argument("--seed", type=int, default=1)
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    b = bands(a.audio, a.gps)
    n = b["total"].shape[0]
    parts = sections(b, a.gps)
    st = Stage(a.out, STYLES, a.seed)
    rng = np.random.default_rng(a.seed)
    for s in st.cells.values():
        s.left, s.soft = 0, False

    # Plan the waves: (generation, cell, style). The spiral order: ring first, then clockwise within the ring.
    starts, style, log = {}, -1, []
    for s0, e0, silent in parts:
        if silent:
            log.append(dict(second=round(s0 / a.gps, 2), what="silence"))
            continue
        style = (style + 1) % len(STYLES)
        log.append(dict(second=round(s0 / a.gps, 2), what=STYLES[style][0]))
        for c in st.cells.values():
            turn = ((c.angle + math.pi / 2) % (2 * math.pi)) / (2 * math.pi)
            g = s0 + round((c.ring + turn) / 4 * a.wave * a.gps)
            starts.setdefault(g, []).append((c, style))
    silent_at = np.zeros(n, bool)
    for s0, e0, silent in parts:
        silent_at[s0:e0] = silent

    times = []
    for g in range(n):
        t = time.time()
        for c, k in starts.get(g, []):
            c.style, c.age, c.left, c.soft = k, 0, round(1.5 * a.gps), False
        if not silent_at[g]:
            for band in range(3):
                if b["hits"][band, g] > 0:
                    c = list(st.cells.values())[rng.integers(len(st.cells))]
                    if c.left <= 0:
                        c.age, c.left, c.soft = 0, round(0.5 * a.gps), True
        work = []
        for c in st.cells.values():
            k = STYLES[c.style][1]
            if silent_at[g]:
                work.append((c, k * a.drift))
            elif c.left > 0:
                work.append((c, k * (0.5 if c.soft else (RAMP[c.age] if c.age < len(RAMP) else 1))))
        st.run(work)
        for c, _ in work:
            if silent_at[g]:
                st.paint(c, 0.5)
            else:
                st.paint(c, FADE[c.age] if c.age < len(FADE) else 1.0)
                c.age += 1
                c.left -= 1
        st.save(g)
        times.append(time.time() - t)
        if g % 30 == 0:
            print(f"{g} {'silent' if silent_at[g] else ''} active={len(work)} {times[-1]:.1f}s", flush=True)
    st.close()
    info = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, "styles": STYLES,
            "generations": n, "sections": log, "seconds_total": round(sum(times))}
    (a.out / "info.json").write_text(json.dumps(info, indent=2))
    print("done", json.dumps(info), flush=True)
