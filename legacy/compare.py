"""Size comparison: uv run legacy/compare.py sana 12 out/sizes_sana.jpg 512 1024 2048 ...
Top row: whole image. Bottom row: 1:1 crop of 400 px from the centre."""
import sys
from PIL import Image, ImageDraw, ImageFont
model, frame, out, sizes = sys.argv[1], int(sys.argv[2]), sys.argv[3], [int(s) for s in sys.argv[4:]]
T = 400
sheet = Image.new("RGB", (T * len(sizes), 2 * T + 60), "white")
d = ImageDraw.Draw(sheet)
f = ImageFont.load_default(20)
for x, s in enumerate(sizes):
    im = Image.open(f"out/{model}_{s}_s0.5_sweep/{frame:04d}.png")
    sheet.paste(im.resize((T, T), Image.LANCZOS), (x * T, 30))
    c = (s - T) // 2
    sheet.paste(im.crop((c, c, c + T, c + T)), (x * T, T + 60))
    d.text((x * T + 6, 3), f"{model} {s} gen {frame}", fill="black", font=f)
    d.text((x * T + 6, T + 33), "1:1 crop", fill="black", font=f)
sheet.save(out, quality=92)
