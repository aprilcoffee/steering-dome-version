"""Render a scene against a sound file, straight to an mp4 with the sound.

.venv/Scripts/python -m steering.render scenes/emerge.py audio/drone.wav out/exp/emerge_drone
    [--size 1920] [--fps 30] [--seconds 20] [--start 10]

Writes <out>.mp4, <out>/stills/*.jpg (one every 2 s), and <out>/info.json with the scene's source code, the
settings and timings, so any run can be repeated exactly. A scene is a Python file with build(sound, dome)
that returns a list of layers, drawn first to last over black.
"""
import argparse
import importlib.util
import json
import subprocess
import threading
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image

from .audio import Sound
from .dome import Dome


def load_scene(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene", type=Path)
    p.add_argument("audio", type=Path)
    p.add_argument("out", type=Path, help="output name without extension")
    p.add_argument("--size", type=int, default=1920)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--start", type=float, default=0, help="seconds into the sound to start at")
    p.add_argument("--seconds", type=float, default=None, help="render only this long")
    p.add_argument("--still-every", type=float, default=2.0)
    a = p.parse_args()
    t0 = time.time()

    sound = Sound(a.audio, a.fps)
    dome = Dome(a.size)
    scene = load_scene(a.scene)
    layers = scene.build(sound, dome)
    by_name = {L.name: L for L in layers}
    for L in layers:
        L.setup(dome, sound)
    first = int(a.start * a.fps)
    last = sound.n if a.seconds is None else min(sound.n, first + int(a.seconds * a.fps))

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "stills").mkdir(exist_ok=True)
    mp4 = a.out.with_suffix(".mp4")
    ff = subprocess.Popen([
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.size}x{a.size}", "-r", str(a.fps), "-i", "-",
        "-ss", str(a.start), "-i", str(a.audio),
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)

    writer, gen_time, made = None, 0.0, {L.name: 0 for L in layers}
    every = max(1, int(a.still_every * a.fps))
    for i in range(first, last):
        tg = time.time()
        for L in layers:
            made[L.name] += L.update(i)
        torch.cuda.synchronize()
        gen_time += time.time() - tg
        canvas = torch.zeros(3, a.size, a.size, device="cuda", dtype=torch.float16)
        for L in layers:
            rgb, alpha = L.picture(i)
            L.last = rgb
            if not L.show:
                continue
            alpha = (alpha * L.mask_for(i, by_name)).half()
            canvas = canvas + rgb * alpha if L.blend == "add" else canvas + (rgb - canvas) * alpha
        frame = ((canvas.float() * dome.circle).clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).contiguous().cpu().numpy()
        if writer:
            writer.join()
        writer = threading.Thread(target=ff.stdin.write, args=(frame.tobytes(),))
        writer.start()
        if (i - first) % every == 0:
            Image.fromarray(frame).resize((960, 960), Image.LANCZOS).save(a.out / "stills" / f"{i / a.fps:06.1f}.jpg", quality=90)
        if (i - first) % (5 * a.fps) == 0:
            print(f"{i / a.fps:6.1f} s  {time.time() - t0:6.0f} s elapsed  generated {made}", flush=True)
    if writer:
        writer.join()
    ff.stdin.close()
    ff.wait()

    info = dict(scene=str(a.scene), audio=str(a.audio), size=a.size, fps=a.fps, start=a.start, frames=last - first,
                commit=git_commit(), seconds_total=round(time.time() - t0), seconds_generating=round(gen_time),
                generations_per_layer=made, scene_source=a.scene.read_text(encoding="utf-8"))
    (a.out / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("done", mp4, {k: v for k, v in info.items() if k != "scene_source"}, flush=True)


if __name__ == "__main__":
    main()
