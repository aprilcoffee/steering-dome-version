"""Cut a feedback run into a fulldome circle (black outside), 12fps rhythm in a 60fps file.

uv run legacy/dome.py out/sana_1024_s0.5_1min out/dome/sana.mp4 --size 5120 [--codec hevc|h264] [--frames 60]
"""
import argparse
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw


def mask(size):
    """Black square with an anti-aliased transparent circle touching all four edges."""
    big = Image.new("L", (size * 2, size * 2), 255)
    ImageDraw.Draw(big).ellipse((2, 2, size * 2 - 3, size * 2 - 3), fill=0)
    im = Image.new("RGBA", (size, size), (0, 0, 0, 255))
    im.putalpha(big.resize((size, size), Image.LANCZOS))
    path = Path(f"out/dome/mask_{size}.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


CODECS = {
    "hevc": ["-c:v", "hevc_nvenc", "-preset", "p5", "-cq", "20", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"],
    "h264": ["-c:v", "libx264", "-b:v", "3200k", "-maxrate", "5000k", "-bufsize", "8000k", "-pix_fmt", "yuv420p"],
}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--size", type=int, default=5120)
    p.add_argument("--codec", choices=CODECS, default="hevc")
    p.add_argument("--frames", type=int, help="only the first N generations")
    a = p.parse_args()
    limit = ["-t", str(a.frames / 12)] if a.frames else []
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-framerate", "12", "-start_number", "1", "-i", f"{a.run}/%04d.png", "-i", str(mask(a.size)),
        "-filter_complex", f"[0]scale={a.size}:{a.size}:flags=lanczos,format=gbrp[v];[v][1]overlay=format=gbrp",
        "-r", "60", *limit, *CODECS[a.codec], out := a.out,
    ], check=True)
    print(out, round(Path(out).stat().st_size / 1e6), "MB")
