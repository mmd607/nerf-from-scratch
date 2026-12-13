"""An analytic scene and an exact ray tracer, so every rendered view has a ground-truth image and depth map.

The scene: a checkerboard floor (a 4 x 4 square at z = 0, high-frequency texture), a matte sphere, a glossy sphere with
a strong specular highlight (view-dependent colour) and an axis-aligned box, lit by one directional light with hard
shadows and Blinn-Phong shading. Rays that miss everything see a white background.

Cameras look at the origin from a hemisphere of radius 4 (OpenGL convention: the camera looks down its -z axis).
"""
from __future__ import annotations

import math

import torch

LIGHT = torch.tensor([0.4, -0.5, 0.75])
LIGHT = LIGHT / LIGHT.norm()
BACKGROUND = 1.0

# (center, radius, rgb, specular strength, shininess)
SPHERES = [((-0.6, -0.5, 0.55), 0.55, (0.85, 0.25, 0.2), 0.05, 8.0),
           ((0.75, 0.4, 0.45), 0.45, (0.2, 0.35, 0.85), 0.9, 64.0)]
BOX = ((-0.1, 0.6, 0.0), (0.5, 1.3, 0.7), (0.95, 0.8, 0.25), 0.1, 16.0)   # (min corner, max corner, rgb, spec, shininess)
FLOOR = 2.0                                                               # floor is [-2, 2]^2 at z = 0


def _hit_sphere(o, d, c, r):
    oc = o - torch.tensor(c, dtype=o.dtype)
    b = (oc * d).sum(-1)
    disc = b * b - ((oc * oc).sum(-1) - r * r)
    s = torch.sqrt(disc.clamp_min(0))
    t0, t1 = -b - s, -b + s
    t = torch.where(t0 > 1e-4, t0, t1)
    t = torch.where((disc > 0) & (t > 1e-4), t, torch.full_like(t, math.inf))
    n = (o + t[..., None] * d - torch.tensor(c, dtype=o.dtype)) / r
    return t, n


def _hit_box(o, d, lo, hi):
    lo, hi = torch.tensor(lo, dtype=o.dtype), torch.tensor(hi, dtype=o.dtype)
    inv = 1.0 / torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
    ta, tb = (lo - o) * inv, (hi - o) * inv
    tmin, tmax = torch.minimum(ta, tb), torch.maximum(ta, tb)
    t0, t1 = tmin.max(-1).values, tmax.min(-1).values
    t = torch.where(t0 > 1e-4, t0, t1)
    ok = (t1 >= t0) & (t > 1e-4)
    t = torch.where(ok, t, torch.full_like(t, math.inf))
    p = o + t[..., None] * d
    c, h = (lo + hi) / 2, (hi - lo) / 2
    q = (p - c) / h
    ax = q.abs().argmax(-1)
    n = torch.zeros_like(p).scatter_(-1, ax[..., None], torch.sign(q.gather(-1, ax[..., None])))
    return t, n


def _hit_floor(o, d):
    t = -o[..., 2] / torch.where(d[..., 2].abs() < 1e-12, torch.full_like(d[..., 2], 1e-12), d[..., 2])
    p = o + t[..., None] * d
    ok = (t > 1e-4) & (p[..., 0].abs() <= FLOOR) & (p[..., 1].abs() <= FLOOR)
    t = torch.where(ok, t, torch.full_like(t, math.inf))
    n = torch.zeros_like(p); n[..., 2] = 1.0
    return t, n


def intersect(o, d):
    """Nearest hit: (t, normal, object id) with id -1 for a miss; 0 floor, 1-2 spheres, 3 box."""
    hits = [_hit_floor(o, d)] + [_hit_sphere(o, d, c, r) for c, r, *_ in SPHERES] + [_hit_box(o, d, BOX[0], BOX[1])]
    T = torch.stack([h[0] for h in hits], -1)
    N = torch.stack([h[1] for h in hits], -2)
    t, idx = T.min(-1)
    n = N.gather(-2, idx[..., None, None].expand(*idx.shape, 1, 3)).squeeze(-2)
    idx = torch.where(torch.isinf(t), torch.full_like(idx, -1), idx)
    return t, n, idx


def trace(o, d):
    """o, d: (..., 3) float64 rays (d unit). Returns rgb (..., 3) and depth (..., ) (inf for background)."""
    o, d = o.double(), d.double()
    t, n, idx = intersect(o, d)
    p = o + torch.where(torch.isinf(t), torch.zeros_like(t), t)[..., None] * d
    L = LIGHT.double()
    base = torch.zeros_like(p)
    spec = torch.zeros_like(t)
    shin = torch.ones_like(t)
    # floor: checkerboard of 0.25-unit squares
    chk = ((torch.floor(p[..., 0] / 0.25) + torch.floor(p[..., 1] / 0.25)) % 2 == 0)
    floor_rgb = torch.where(chk[..., None], torch.tensor([0.9, 0.9, 0.88], dtype=p.dtype), torch.tensor([0.25, 0.3, 0.3], dtype=p.dtype))
    base = torch.where((idx == 0)[..., None], floor_rgb, base)
    for k, (_, _, rgb, s, sh) in enumerate(SPHERES, start=1):
        base = torch.where((idx == k)[..., None], torch.tensor(rgb, dtype=p.dtype), base)
        spec = torch.where(idx == k, torch.full_like(spec, s), spec)
        shin = torch.where(idx == k, torch.full_like(shin, sh), shin)
    base = torch.where((idx == 3)[..., None], torch.tensor(BOX[2], dtype=p.dtype), base)
    spec = torch.where(idx == 3, torch.full_like(spec, BOX[3]), spec)
    shin = torch.where(idx == 3, torch.full_like(shin, BOX[4]), shin)
    # hard shadows
    ts, _, _ = intersect(p + 1e-4 * n, L.expand_as(p))
    lit = torch.isinf(ts).double()
    diff = (n * L).sum(-1).clamp_min(0) * lit
    h = L - d
    h = h / h.norm(dim=-1, keepdim=True)
    specular = spec * (n * h).sum(-1).clamp_min(0) ** shin * lit
    rgb = base * (0.25 + 0.75 * diff[..., None]) + specular[..., None]
    rgb = torch.where((idx == -1)[..., None], torch.full_like(rgb, BACKGROUND), rgb.clamp(0, 1))
    return rgb.float(), t.float()


# ---------------------------------------------------------------- cameras
def look_at(eye, target=(0.0, 0.0, 0.3), up=(0.0, 0.0, 1.0)):
    """Camera-to-world 4x4 (columns: right, up, back, position)."""
    eye, target, up = torch.tensor(eye, dtype=torch.float64), torch.tensor(target, dtype=torch.float64), torch.tensor(up, dtype=torch.float64)
    back = eye - target; back = back / back.norm()
    right = torch.linalg.cross(up, back); right = right / right.norm()
    up2 = torch.linalg.cross(back, right)
    M = torch.eye(4, dtype=torch.float64)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, up2, back, eye
    return M


def hemisphere_poses(n, radius=4.0, elev=(15, 60), seed=0, golden=True):
    """n camera poses on a hemisphere: a golden-angle spiral (training) or random (seeded) positions."""
    g = torch.Generator().manual_seed(seed)
    poses = []
    for i in range(n):
        if golden:
            az = i * math.pi * (3 - math.sqrt(5))
            el = math.radians(elev[0] + (elev[1] - elev[0]) * (i + 0.5) / n)
        else:
            az = float(torch.rand(1, generator=g)) * 2 * math.pi
            el = math.radians(elev[0] + (elev[1] - elev[0]) * float(torch.rand(1, generator=g)))
        eye = (radius * math.cos(el) * math.cos(az), radius * math.cos(el) * math.sin(az), radius * math.sin(el))
        poses.append(look_at(eye))
    return torch.stack(poses)


def rays(pose, H, W, focal):
    """World-space rays through pixel centres: origins and unit directions, (H, W, 3) each, float64."""
    j, i = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
    dirs = torch.stack([(i + 0.5 - W / 2) / focal, -(j + 0.5 - H / 2) / focal, -torch.ones_like(i)], -1)
    d = dirs @ pose[:3, :3].T
    d = d / d.norm(dim=-1, keepdim=True)
    o = pose[:3, 3].expand_as(d)
    return o, d


def dataset(n_views, H=80, W=80, fov_deg=40.0, seed=0, golden=True):
    """Ground-truth views: dict(images (V, H, W, 3), depths (V, H, W), poses (V, 4, 4), focal, H, W)."""
    focal = 0.5 * W / math.tan(math.radians(fov_deg) / 2)
    poses = hemisphere_poses(n_views, seed=seed, golden=golden)
    ims, ds = [], []
    for P in poses:
        o, d = rays(P, H, W, focal)
        rgb, t = trace(o, d)
        ims.append(rgb); ds.append(t)
    return dict(images=torch.stack(ims), depths=torch.stack(ds), poses=poses.float(), focal=focal, H=H, W=W)
