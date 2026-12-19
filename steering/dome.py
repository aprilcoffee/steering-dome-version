"""The fisheye canvas: hexagon cells, whole-dome mapping, soft blob masks, colour grading. All on the GPU.

The output is a square fulldome master: centre = zenith, rim = horizon. Coordinates below are in pixels of
that square, origin at the top left.
"""
import math

import torch
import torch.nn.functional as F

TILE, COLS = 512, 8  # textures are 512; hexagon textures live side by side in an atlas, 8 per row


def smoothstep(e0, e1, x):
    t = ((x - e0) / (e1 - e0)).clamp(0, 1)
    return t * t * (3 - 2 * t)


class Dome:
    def __init__(self, size=1920, rings=3, seam=3.0, feather=6.0):
        """rings=3 gives 37 hexagons. seam: black gap between cells in pixels; feather: soft edge width."""
        self.size, self.rings = size, rings
        S = size
        v = torch.arange(S, device="cuda", dtype=torch.float32) + 0.5
        self.y, self.x = torch.meshgrid(v, v, indexing="ij")
        dx, dy = self.x - S / 2, self.y - S / 2
        self.r = (dx ** 2 + dy ** 2).sqrt() / (S / 2)          # 0 centre, 1 rim
        self.circle = smoothstep(1.0, 1.0 - 2.0 / S, self.r)   # anti-aliased dome edge

        # Hexagon centres (axial coordinates), circumradius R chosen so the 37 cover the whole disc.
        axial = [(q, s) for q in range(-rings - 2, rings + 3) for s in range(-rings - 2, rings + 3)
                 if max(abs(q), abs(s), abs(q + s)) <= rings + 2]
        member = torch.tensor([max(abs(q), abs(s), abs(q + s)) <= rings for q, s in axial], device="cuda")
        unit = torch.tensor([[math.sqrt(3) * (q + s / 2), 1.5 * s] for q, s in axial], device="cuda")
        R = self._cover(unit, member)
        centres = unit * R
        d = ((dx[..., None] - centres[:, 0]) ** 2 + (dy[..., None] - centres[:, 1]) ** 2).sqrt()  # S,S,K
        two = d.topk(2, dim=-1, largest=False)
        near = two.indices[..., 0]
        order = torch.cumsum(member.long(), 0) - 1                 # member index of each centre
        self.cell = torch.where(member[near], order[near], torch.full_like(near, -1))  # S,S cell index or -1
        self.edge = smoothstep(seam, seam + feather, (two.values[..., 1] - two.values[..., 0]) / 2)
        keep = member.nonzero()[:, 0]
        self.centres = centres[keep]
        self.n = len(keep)
        q_s = [axial[k] for k in keep.tolist()]
        self.ring = torch.tensor([max(abs(q), abs(s), abs(q + s)) for q, s in q_s], device="cuda")
        self.angle = torch.atan2(self.centres[:, 1], self.centres[:, 0])  # direction from the zenith
        self.R = R
        self._atlas_grid()
        del d, two

    def _cover(self, unit, member, lo=50.0, hi=2000.0):
        """Smallest circumradius at which every pixel of the disc is nearest to one of the member cells."""
        s = 241
        v = (torch.arange(s, device="cuda") + 0.5) / s * 2 - 1
        yy, xx = torch.meshgrid(v, v, indexing="ij")
        inside = xx ** 2 + yy ** 2 <= 1
        for _ in range(30):
            R = (lo + hi) / 2
            px, py = xx * self.size / 2, yy * self.size / 2
            d = (px[..., None] - unit[:, 0] * R) ** 2 + (py[..., None] - unit[:, 1] * R) ** 2
            ok = member[d.argmin(-1)][inside].all()
            lo, hi = (lo, R) if ok else (R, hi)
        return hi

    def _atlas_grid(self):
        """For every pixel: where to read in the atlas, so that each cell's picture faces outward (up = rim)."""
        c = self.cell.clamp(min=0)
        cx, cy = self.centres[c, 0], self.centres[c, 1]
        px, py = self.x - self.size / 2 - cx, self.y - self.size / 2 - cy
        a = self.angle[c]
        centre = (self.ring[c] == 0)
        # outward unit vector; the centre cell keeps the image's own up
        ox, oy = torch.where(centre, 0.0, torch.cos(a)), torch.where(centre, -1.0, torch.sin(a))
        u = (px * -oy + py * ox) / self.R          # across: perpendicular to outward
        w = -(px * ox + py * oy) / self.R          # down the picture: towards the zenith
        u, w = u * 0.98, w * 0.98                  # stay off the texture border
        rows = math.ceil(self.n / COLS)
        col, row = (c % COLS).float(), (c // COLS).float()
        gx = (col + (u + 1) / 2) / COLS * 2 - 1
        gy = (row + (w + 1) / 2) / rows * 2 - 1
        self.grid = torch.stack([gx, gy], -1)[None].half()
        self.atlas_shape = (rows * TILE, COLS * TILE)

    def hex_image(self, tex):
        """tex [n, 3, 512, 512] -> [3, S, S], each cell's picture on its hexagon."""
        rows = self.atlas_shape[0] // TILE
        pad = torch.zeros(rows * COLS - self.n, 3, TILE, TILE, device="cuda", dtype=tex.dtype)
        t = torch.cat([tex, pad]).view(rows, COLS, 3, TILE, TILE).permute(2, 0, 3, 1, 4).reshape(1, 3, *self.atlas_shape)
        return F.grid_sample(t.half(), self.grid, mode="bilinear", padding_mode="border", align_corners=False)[0]

    def whole_image(self, tex, spin=0.0, zoom=1.0):
        """tex [1, 3, H, W] stretched over the whole disc, turned by `spin` radians."""
        S = self.size
        dx, dy = (self.x - S / 2) / (S / 2) / zoom, (self.y - S / 2) / (S / 2) / zoom
        c, s = math.cos(spin), math.sin(spin)
        g = torch.stack([c * dx - s * dy, s * dx + c * dy], -1)[None].half()
        return F.grid_sample(tex.half(), g, mode="bicubic", padding_mode="reflection", align_corners=False)[0].clamp(0, 1)

    def per_cell(self, values):
        """[n] values -> [S, S], zero outside the cells."""
        v = torch.as_tensor(values, device="cuda", dtype=torch.float32).reshape(-1)
        v = torch.cat([v, torch.zeros(1, device="cuda")])
        return v[self.cell.where(self.cell >= 0, self.n)]


class Blobs:
    """A few large soft shapes drifting over the dome; their size follows the sound. A mask in [0, 1].

    size(i) -> 0..1 (0 = nothing, 1 = the blobs merge over most of the dome). count, speed (dome radii per
    second) and softness shape the look. Drawn at 1/8 resolution and smoothed up, so it costs nothing.
    """

    def __init__(self, size, count=5, speed=0.03, softness=0.25, seed=0):
        self.size, self.count, self.speed, self.softness = size, count, speed, softness
        g = torch.Generator().manual_seed(seed)
        self.freq = (torch.rand(count, 2, generator=g) * 0.6 + 0.4)
        self.phase = torch.rand(count, 2, generator=g) * 2 * math.pi
        self.weight = torch.rand(count, generator=g) * 0.6 + 0.7

    def __call__(self, dome, i, fps):
        t = i / fps * self.speed * 2 * math.pi
        pos = 0.6 * torch.sin(self.freq * t + self.phase)               # count x 2, inside the disc
        s = dome.size // 8
        v = (torch.arange(s, device="cuda") + 0.5) / s * 2 - 1
        yy, xx = torch.meshgrid(v, v, indexing="ij")
        size = float(self.size(i)) if callable(self.size) else float(self.size)
        rad = 0.05 + 0.55 * size
        field = sum(w * torch.exp(-((xx - p[0]) ** 2 + (yy - p[1]) ** 2) / rad ** 2)
                    for p, w in zip(pos.cuda(), self.weight.cuda()))
        m = smoothstep(0.5 - self.softness, 0.5 + self.softness, field) * min(1.0, size * 8)
        return F.interpolate(m[None, None], size=dome.size, mode="bilinear", align_corners=False)[0, 0]


class Band:
    """A soft ring on the dome: radius 0 = zenith, 1 = horizon. centre and width may be functions of i."""

    def __init__(self, centre, width, softness=0.12):
        self.centre, self.width, self.softness = centre, width, softness

    def __call__(self, dome, i, fps):
        c = float(self.centre(i)) if callable(self.centre) else float(self.centre)
        w = float(self.width(i)) if callable(self.width) else float(self.width)
        return smoothstep(w + self.softness, w, (dome.r - c).abs())


def grade(rgb, sat=1.0, gain=1.0, tint=(1.0, 1.0, 1.0), tint_amount=0.0, gamma=1.0):
    """Saturation, exposure, colour tint and gamma on a [3, S, S] picture."""
    luma = (rgb * torch.tensor([0.299, 0.587, 0.114], device="cuda", dtype=rgb.dtype)[:, None, None]).sum(0, keepdim=True)
    out = luma + (rgb - luma) * sat
    if tint_amount:
        t = torch.tensor(tint, device="cuda", dtype=rgb.dtype)[:, None, None]
        out = out + (out * t - out) * tint_amount
    out = (out * gain).clamp(0, 1)
    return out ** gamma if gamma != 1.0 else out
