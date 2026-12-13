"""Volume rendering (Max 1995; Mildenhall et al. 2020) and hierarchical sampling.

C(r) = sum_i T_i (1 - exp(-sigma_i delta_i)) c_i  +  T_N * background,   T_i = exp(-sum_{j<i} sigma_j delta_j).

One network serves both the coarse and the fine pass (as in mip-NeRF), and both renders are supervised.
Raw network outputs become densities through softplus(raw - 1), also as in mip-NeRF. The original ReLU can die: if
the network's first guesses are negative everywhere, no gradient reaches the density and the field stays empty.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .scene import BACKGROUND

NEAR, FAR = 1.0, 7.0


def stratified(n_rays, n, device, perturb, gen=None):
    t = torch.linspace(0, 1, n + 1, device=device)[:-1]
    if perturb:
        t = t + torch.rand(n_rays, n, device=device, generator=gen) / n
    else:
        t = t.expand(n_rays, n) + 0.5 / n
    return NEAR + (FAR - NEAR) * t


def sample_pdf(t, w, n, perturb, gen=None):
    """Draw n depths per ray from the piecewise-constant pdf given by weights w at depths t (inverse-CDF)."""
    mids = 0.5 * (t[:, 1:] + t[:, :-1])
    w = w[:, 1:-1] + 1e-5
    pdf = w / w.sum(-1, keepdim=True)
    cdf = torch.cat([torch.zeros_like(pdf[:, :1]), torch.cumsum(pdf, -1)], -1)
    if perturb:
        u = torch.rand(len(t), n, device=t.device, generator=gen)
    else:
        u = torch.linspace(0, 1, n, device=t.device).expand(len(t), n).contiguous()
    i = torch.searchsorted(cdf, u, right=True).clamp(1, cdf.shape[-1] - 1)
    c0, c1 = cdf.gather(1, i - 1), cdf.gather(1, i)
    b0, b1 = mids.gather(1, i - 1), mids.gather(1, i)
    frac = (u - c0) / (c1 - c0).clamp_min(1e-5)
    return b0 + frac * (b1 - b0)


def composite(sigma, rgb, t):
    delta = torch.cat([t[:, 1:] - t[:, :-1], torch.full_like(t[:, :1], 1e10)], -1)
    alpha = 1 - torch.exp(-F.softplus(sigma - 1) * delta)
    trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha + 1e-10], -1), -1)[:, :-1]
    w = alpha * trans
    acc = w.sum(-1)
    color = (w[..., None] * rgb).sum(1) + (1 - acc[:, None]) * BACKGROUND
    depth = (w * t).sum(-1) / acc.clamp_min(1e-5)
    return color, depth, acc, w


def render(model, o, d, n_coarse=64, n_fine=64, perturb=True, gen=None):
    """o, d: (R, 3). Returns dict(coarse, fine colours; depth; acc). n_fine = 0 means a single stratified pass."""
    R = o.shape[0]
    t = stratified(R, n_coarse, o.device, perturb, gen)
    x = o[:, None] + t[..., None] * d[:, None]
    s, c = model(x, d[:, None].expand_as(x))
    col_c, dep, acc, w = composite(s, c, t)
    out = dict(coarse=col_c, depth=dep, acc=acc)
    if n_fine:
        tf = sample_pdf(t, w.detach(), n_fine, perturb, gen).detach()
        t2, _ = torch.sort(torch.cat([t, tf], -1), -1)
        x = o[:, None] + t2[..., None] * d[:, None]
        s, c = model(x, d[:, None].expand_as(x))
        col_f, dep, acc, _ = composite(s, c, t2)
        out.update(fine=col_f, depth=dep, acc=acc)
    else:
        out["fine"] = col_c
    return out
