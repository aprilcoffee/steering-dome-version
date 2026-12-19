"""Contact sheet of renders: one row per run, its stills left to right (every `--every` seconds).

.venv/Scripts/python tools/sheet.py out/exp/sheet.jpg out/exp/emerge_drone out/exp/emerge_noise --every 4
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

p = argparse.ArgumentParser()
p.add_argument("out", type=Path)
p.add_argument("runs", type=Path, nargs="+")
p.add_argument("--every", type=float, default=4.0)
p.add_argument("--tile", type=int, default=240)
a = p.parse_args()
rows = []
for run in a.runs:
    stills = sorted((run / "stills").glob("*.jpg"), key=lambda f: float(f.stem))
    picked, next_t = [], -1e9
    for f in stills:
        if float(f.stem) >= next_t:
            picked.append(f)
            next_t = float(f.stem) + a.every
    rows.append((run.name, picked))
T, label = a.tile, 160
sheet = Image.new("RGB", (label + T * max(len(p) for _, p in rows), T * len(rows) + 20), (20, 20, 20))
d = ImageDraw.Draw(sheet)
for y, (name, picked) in enumerate(rows):
    d.text((8, y * T + T // 2), name, fill=(220, 220, 220))
    for x, f in enumerate(picked):
        sheet.paste(Image.open(f).resize((T, T)), (label + x * T, y * T))
        if y == 0:
            d.text((label + x * T + 4, T * len(rows) + 4), f"{float(f.stem):.0f} s", fill=(180, 180, 180))
sheet.save(a.out, quality=88)
print(a.out)
