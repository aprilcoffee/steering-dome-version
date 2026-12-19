"""Version A: where a sound is in the spectrum decides where on the dome it acts, and a hit lands on its frame.

.venv/Scripts/python legacy/rings.py out/rings/test out/audio/test2.wav
bash legacy/encode_sound.sh out/rings/test out/audio/test2.wav out/share/<name>.mp4 12

- Low (kick, drone) acts on the centre and the first ring, mid (plucked notes) on the second ring, high (ticks)
  on the rim. Each hit lights the next cell of its ring clockwise, so a rhythm becomes a rotation.
- Attack and decay: on the hit's own frame the cell gets noise and a full-strength step, then its strength falls
  off over about a second, and it rests. One sound, one cell.
- Steady sound in a band (a held drone) slowly lights cells of its ring at low strength.
- Silence: nothing moves.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from listen import bands
from stage import Stage

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("audio", type=Path)
    a.add_argument("--model", default="sdturbo")
    a.add_argument("--steps", type=int, default=8)
    a.add_argument("--hit", type=float, nargs=2, default=[0.95, 0.25], help="strength at the hit, and where it falls to")
    a.add_argument("--decay", type=float, default=0.4, help="seconds for the strength to fall by e")
    a.add_argument("--life", type=float, default=1.0, help="seconds a hit cell runs")
    a.add_argument("--held", type=float, default=1.5, help="cells per second a fully held band lights, softly")
    a.add_argument("--gps", type=int, default=12)
    a.add_argument("--seed", type=int, default=1)
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    b = bands(a.audio, a.gps)
    n = b["total"].shape[0]
    st = Stage(a.out, [(a.model, a.hit[0], a.steps)], a.seed)
    rings = [[st.cells[(0, 0)]] + st.ring(1), st.ring(2), st.ring(3)]
    cursor, acc, log, times = [0, 0, 0], np.zeros(3), [], []
    q = lambda s: min(1.0, (max(1, min(a.steps, int(a.steps * s))) + 0.5) / a.steps)  # strength the steps can do
    for s in st.cells.values():
        s.left, s.kind = 0, None

    def take(band):
        r = rings[band]
        s = r[cursor[band] % len(r)]
        cursor[band] += 1
        return s

    for g in range(n):
        t = time.time()
        for band in range(3):
            if b["hits"][band, g] > 0:
                h = float(b["hits"][band, g])
                s = take(band)
                st.noise(s, 0.35 + 0.3 * h)
                s.left, s.age, s.kind, s.h = round(a.life * a.gps), 0, "hit", h
                log.append((g, band))
            acc[band] += b["env"][band, g] * a.held / a.gps
            if acc[band] >= 1:
                acc[band] -= 1
                s = take(band)
                if s.left <= 0:
                    s.left, s.age, s.kind = round(0.6 * a.gps), 0, "held"
        work = []
        for s in st.cells.values():
            if s.left <= 0:
                continue
            if s.kind == "hit":
                lo, hi = a.hit[1], a.hit[0] * (0.7 + 0.3 * s.h)
                strength = lo + (hi - lo) * math.exp(-s.age / (a.decay * a.gps))
            else:
                strength = 0.4
            work.append((s, q(strength)))
        st.run(work)
        for s, _ in work:
            st.paint(s, 1.0 if s.kind == "hit" else min(1.0, 0.35 + 0.25 * s.age))
            s.age += 1
            s.left -= 1
        st.save(g)
        times.append(time.time() - t)
        if g % 60 == 0:
            print(f"{g} active={len(work)} {times[-1]:.2f}s", flush=True)
    st.close()
    info = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, "generations": n,
            "hits_per_band": [int((b["hits"][k] > 0).sum()) for k in range(3)], "seconds_total": round(sum(times))}
    (a.out / "info.json").write_text(json.dumps(info, indent=2))
    print("done", json.dumps(info), flush=True)
