"""Radiance-field models: each maps a 3-D point (and a view direction) to a density and an RGB colour.

    NeRF         (Mildenhall et al. 2020) frequency positional encoding gamma(p) = (sin 2^k pi p, cos 2^k pi p),
                 k < L (L = 10 for positions, 4 for directions), an MLP with a skip connection, density from the
                 position only and colour from position features + direction.
    no PE        the same MLP on raw coordinates: shows the spectral bias that positional encoding fixes.
    no view dir  the same NeRF without the direction input: colour cannot depend on the viewpoint.
    Hash grid    (Muller et al. 2022, Instant-NGP) a multiresolution hash encoding: 16 levels of trainable feature
                 tables indexed by a spatial hash of the grid-cell corners, trilinearly interpolated, followed by a
                 tiny MLP. Written in plain PyTorch, so it shows the method's sample efficiency, not its CUDA speed.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

BOUND = 3.0          # the scene lives in [-BOUND, BOUND]^3


def posenc(x, L):
    """(..., D) -> (..., D + 2 D L): x itself plus sin/cos at L octaves."""
    if L == 0:
        return x
    f = (2.0 ** torch.arange(L, device=x.device, dtype=x.dtype)) * math.pi
    xf = x[..., None] * f                                          # (..., D, L)
    return torch.cat([x, torch.sin(xf).flatten(-2), torch.cos(xf).flatten(-2)], -1)


class NeRF(nn.Module):
    def __init__(self, L_pos=10, L_dir=4, width=128, depth=6, skip=3, use_dir=True):
        super().__init__()
        self.L_pos, self.L_dir, self.skip, self.use_dir = L_pos, L_dir, skip, use_dir
        din = 3 + 6 * L_pos
        ddir = (3 + 6 * L_dir) if use_dir else 0
        self.layers = nn.ModuleList()
        for i in range(depth):
            inp = din if i == 0 else width + (din if i == skip else 0)
            self.layers.append(nn.Linear(inp, width))
        self.sigma = nn.Linear(width, 1)
        self.feat = nn.Linear(width, width)
        self.rgb = nn.Sequential(nn.Linear(width + ddir, width // 2), nn.ReLU(), nn.Linear(width // 2, 3))

    def forward(self, x, d):
        e = posenc(x / BOUND, self.L_pos)
        h = e
        for i, l in enumerate(self.layers):
            if i == self.skip:
                h = torch.cat([h, e], -1)
            h = torch.relu(l(h))
        sigma = self.sigma(h)[..., 0]
        f = self.feat(h)
        if self.use_dir:
            f = torch.cat([f, posenc(d, self.L_dir)], -1)
        return sigma, torch.sigmoid(self.rgb(f))


PRIMES = (1, 2654435761, 805459861)


class HashGrid(nn.Module):
    """Multiresolution hash encoding + tiny MLPs (density: 1 hidden layer; colour: 2, with SH-free direction PE)."""

    def __init__(self, levels=16, feats=2, log2_T=17, base_res=16, max_res=512, width=64, L_dir=4):
        super().__init__()
        self.levels, self.feats, self.T = levels, feats, 2 ** log2_T
        b = math.exp((math.log(max_res) - math.log(base_res)) / (levels - 1))
        self.register_buffer("res", torch.tensor([math.floor(base_res * b ** l) for l in range(levels)], dtype=torch.float32))
        self.tables = nn.Parameter(torch.empty(levels, self.T, feats).uniform_(-1e-4, 1e-4))
        self.L_dir = L_dir
        self.density = nn.Sequential(nn.Linear(levels * feats, width), nn.ReLU(), nn.Linear(width, 16))
        self.color = nn.Sequential(nn.Linear(16 + 3 + 6 * L_dir, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 3))
        corners = torch.tensor([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)])
        self.register_buffer("corners", corners)

    def encode(self, x):
        u = (x / BOUND * 0.5 + 0.5).clamp(0, 1)                        # (N, 3) in [0, 1]
        N = u.shape[0]
        out = []
        for l in range(self.levels):
            p = u * self.res[l]
            p0 = torch.floor(p).long()
            w = p - p0                                                  # (N, 3)
            c = p0[:, None, :] + self.corners[None]                     # (N, 8, 3)
            idx = (c[..., 0] * PRIMES[0]) ^ (c[..., 1] * PRIMES[1]) ^ (c[..., 2] * PRIMES[2])
            idx = idx % self.T
            f = self.tables[l][idx]                                     # (N, 8, F)
            cw = torch.where(self.corners[None].bool(), w[:, None, :], 1 - w[:, None, :]).prod(-1)   # (N, 8)
            out.append((f * cw[..., None]).sum(1))
        return torch.cat(out, -1)

    def forward(self, x, d):
        shape = x.shape[:-1]
        h = self.density(self.encode(x.reshape(-1, 3)))
        sigma = h[:, 0]
        rgb = torch.sigmoid(self.color(torch.cat([h, posenc(d.reshape(-1, 3), self.L_dir)], -1)))
        return sigma.reshape(shape), rgb.reshape(*shape, 3)


def make(name):
    return {"NeRF": lambda: NeRF(),
            "NeRF, no positional encoding": lambda: NeRF(L_pos=0, L_dir=0),
            "NeRF, no view direction": lambda: NeRF(use_dir=False),
            "Hash grid (Instant-NGP)": lambda: HashGrid()}[name]()


def n_params(m):
    return sum(p.numel() for p in m.parameters())
