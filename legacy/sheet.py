"""Contact sheet: uv run legacy/sheet.py out.jpg "dir1:0,1,5" "dir2:0,1,5" (one row per directory)"""
import sys
from PIL import Image, ImageDraw
T = 320
rows = [(d, f.split(",")) for d, f in (a.rsplit(":", 1) for a in sys.argv[2:])]
sheet = Image.new("RGB", (T * max(len(f) for _, f in rows), (T + 18) * len(rows)), "white")
draw = ImageDraw.Draw(sheet)
for y, (d, frames) in enumerate(rows):
    for x, f in enumerate(frames):
        im = Image.open(f"{d}/{int(f):04d}.png").resize((T, T), Image.LANCZOS)
        sheet.paste(im, (x * T, y * (T + 18) + 18))
        draw.text((x * T + 4, y * (T + 18) + 3), f"{d.split('/')[-1]} #{f}", fill="black")
sheet.save(sys.argv[1], quality=90)
