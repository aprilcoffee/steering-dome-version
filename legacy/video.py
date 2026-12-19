"""Frames to H.264: uv run legacy/video.py out/sana_1024_s0.5_1min out/sana_1min.mp4 [fps]

Each frame is repeated so the file plays at 60fps (the dome accepts 30 or 60) while keeping the 12fps rhythm.
"""
import subprocess
import sys

import imageio_ffmpeg

frames, out = sys.argv[1], sys.argv[2]
fps = sys.argv[3] if len(sys.argv) > 3 else "12"
subprocess.run([
    imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
    "-framerate", fps, "-start_number", "1", "-i", f"{frames}/%04d.png",
    "-r", "60", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out,
], check=True)
