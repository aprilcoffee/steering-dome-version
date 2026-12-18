"""Still dome mock-ups from fisheye frames: the shader of dome_preview.html, ported to numpy.

.venv/Scripts/python dome_shots.py out/dome_shots out/form/test2/0060.jpg out/rings/test2/0300.jpg ...
Writes <name>_out.jpg (outside, the front shell see-through) and <name>_in.jpg (a seat near the middle, looking up),
plus sheet.jpg with all of them.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

W, H = 1600, 1000


def norm(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-9)


def film(tex, d):
    """Fisheye lookup: centre = zenith, rim = horizon (as the shader, with the texture flipped in y)."""
    r = np.arccos(d[..., 1].clip(0, 1)) / (np.pi / 2)
    h = norm(np.stack([d[..., 0], d[..., 2]], -1))
    u, v = 0.5 + 0.499 * r * h[..., 0], 0.5 + 0.499 * r * h[..., 1]
    th, tw = tex.shape[:2]
    return tex[((1 - v) * (th - 1)).round().astype(int).clip(0, th - 1), (u * (tw - 1)).round().astype(int).clip(0, tw - 1)]


def smooth(e0, e1, x):
    t = ((x - e0) / (e1 - e0)).clip(0, 1)
    return t * t * (3 - 2 * t)


def render(tex, inside, yaw=0.5):
    p, fov = (0.75, 1.0) if inside else (-0.32, 0.5)
    dist = 0 if inside else 2.5
    eye = np.array([-np.sin(yaw) * np.cos(p) * dist, max(0.06, (0.2 if inside else 0.3) - np.sin(p) * dist), np.cos(yaw) * np.cos(p) * dist])
    y, x = np.mgrid[H - 1:-1:-1, 0:W] + 0.5
    sx, sy = (2 * x - W) / min(W, H) * fov, (2 * y - H) / min(W, H) * fov
    cy, sny, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(p), np.sin(p)
    f, r = np.array([sny * cp, sp, -cy * cp]), np.array([cy, 0, sny])
    d = norm(f + sx[..., None] * r + sy[..., None] * np.cross(r, f))
    col = np.broadcast_to(np.array([0.02, 0.02, 0.023]), d.shape).copy()
    b = d @ eye
    q = b * b - eye @ eye + 1
    far, near = -b + np.sqrt(q.clip(0)), -b - np.sqrt(q.clip(0))
    hit = (q > 0) & (far > 0)
    best = np.full(b.shape, 1e5)
    m = hit & (eye[1] + far * d[..., 1] > 0)
    best[m] = far[m]
    col[m] = film(tex, norm(eye + far[m, None] * d[m]))
    with np.errstate(divide="ignore", invalid="ignore"):  # floor, lit by the film
        t = np.where(d[..., 1] < 0, -eye[1] / d[..., 1], 1e5)
    m = t < best
    pt = eye + t[m, None] * d[m]
    R = np.hypot(pt[:, 0], pt[:, 2])
    glow = film(tex, norm(np.stack([pt[:, 0], np.full_like(R, 0.45), pt[:, 2]], -1))) * 0.5 \
        + film(tex, norm(np.stack([pt[:, 2], np.full_like(R, 0.7), -pt[:, 0]], -1))) * 0.2
    c = np.where((R < 1)[:, None], 0.03 + glow * 0.13, (0.02 + 0.025 * np.exp(-3 * (R - 1)))[:, None])
    col[m] = c + 0.5 * smooth(0.012, 0.0, np.abs(R - 1))[:, None]
    best[m] = t[m]
    for k in range(18):  # seated people, upright capsules
        a, rad = k * 2.39996 + 0.5, 0.45 + 0.12 * ((k * 1.7) % 3.6)
        base, hh, cr = np.array([rad * np.cos(a), 0, rad * np.sin(a)]), 0.15 + 0.02 * np.sin(k * 5), 0.032
        oa = eye - base
        A = d[..., 0] ** 2 + d[..., 2] ** 2
        B = oa[0] * d[..., 0] + oa[2] * d[..., 2]
        disc = B * B - A * (oa[0] ** 2 + oa[2] ** 2 - cr * cr)
        tt = (-B - np.sqrt(disc.clip(0))) / A.clip(1e-9)
        yy = oa[1] + tt * d[..., 1]
        side = (disc >= 0) & (tt > 0) & (yy > 0) & (yy < hh)
        oc = oa - np.array([0, hh, 0])
        bb = d @ oc
        kk = bb * bb - oc @ oc + cr * cr
        t2 = -bb - np.sqrt(kk.clip(0))
        cap = (kk > 0) & (t2 > 0) & (oc[1] + t2 * d[..., 1] > 0)
        tp = np.where(side, tt, np.where(cap, t2, 1e5))
        m = tp < best
        best[m], col[m] = tp[m], 0.012
    m = hit & (near > 0) & (eye[1] + near * d[..., 1] > 0)  # front shell: see-through, brighter at its edge
    n = norm(eye + near[m, None] * d[m])
    e = (1 - np.abs((n * d[m]).sum(-1))) ** 4
    col[m] = col[m] * 0.9 + film(tex, n) * 0.1 + 0.16 * e[:, None]
    return Image.fromarray((col.clip(0, 1) * 255 + 0.5).astype(np.uint8))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    shots = []
    for f in map(Path, sys.argv[2:]):
        tex = np.asarray(Image.open(f).convert("RGB"), np.float32) / 255
        name = f"{f.parent.parent.name}_{f.parent.name}_{f.stem}"
        for inside in (False, True):
            im = render(tex, inside)
            im.save(out / f"{name}_{'in' if inside else 'out'}.jpg", quality=92)
            shots.append(im)
        print(name, flush=True)
    T = (W // 2, H // 2)
    sheet = Image.new("RGB", (T[0] * 2, T[1] * (len(shots) // 2)))
    for i, im in enumerate(shots):
        sheet.paste(im.resize(T, Image.LANCZOS), (i % 2 * T[0], i // 2 * T[1]))
    sheet.save(out / "sheet.jpg", quality=90)
