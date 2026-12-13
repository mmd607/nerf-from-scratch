import math

import torch

from nerflab.models import BOUND, HashGrid, NeRF, posenc
from nerflab.render import composite, render, sample_pdf
from nerflab.scene import dataset, look_at, rays, trace
from nerflab.train import psnr, ssim, train


def test_tracer_hits_floor_at_known_depth_and_misses_to_background():
    o = torch.tensor([[1.9, -1.9, 3.0]], dtype=torch.float64)         # above a floor corner, away from objects
    d = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float64)
    rgb, t = trace(o, d)
    assert abs(float(t[0]) - 3.0) < 1e-6
    rgb, t = trace(o, torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64))
    assert torch.isinf(t[0]) and torch.allclose(rgb, torch.ones(1, 3))


def test_camera_rays_point_at_target():
    P = look_at((4.0, 0.0, 0.3))
    o, d = rays(P, 9, 9, focal=10.0)
    assert torch.allclose(d[4, 4], torch.tensor([-1.0, 0.0, 0.0], dtype=torch.float64), atol=1e-9)
    assert torch.allclose(d.norm(dim=-1), torch.ones(9, 9, dtype=torch.float64))


def test_specular_highlight_makes_colour_view_dependent():
    """The same surface point seen from two directions has different colour on the glossy sphere."""
    c, r = torch.tensor([0.75, 0.4, 0.45], dtype=torch.float64), 0.45
    p = c + r * torch.tensor([0.4, -0.5, 0.75], dtype=torch.float64) / math.sqrt(0.4 ** 2 + 0.5 ** 2 + 0.75 ** 2)
    n = (p - c) / r                                     # here the normal equals the light direction
    side = torch.tensor([0.6, 0.6, 0.2], dtype=torch.float64)
    cols = []
    for v in (n, (n + side) / (n + side).norm()):       # mirror direction (highlight) and an oblique view
        o = (p + 2.0 * v)[None]
        d = (p - o) / (p - o).norm()
        rgb, t = trace(o, d)
        assert abs(float(t[0]) - float((p - o).norm())) < 1e-6
        cols.append(rgb[0])
    assert (cols[0] - cols[1]).abs().max() > 0.1


def test_posenc_shape_and_values():
    x = torch.tensor([[0.25, 0.0, -0.5]])
    e = posenc(x, 3)
    assert e.shape == (1, 3 + 18)
    assert abs(float(e[0, 3]) - math.sin(math.pi * 0.25)) < 1e-6


def test_composite_opaque_sample_and_empty_ray():
    t = torch.linspace(1, 2, 8)[None]
    sigma = torch.full((1, 8), -100.0); sigma[0, 3] = 1e6               # raw outputs: softplus(-101) ~ 0
    rgb = torch.zeros(1, 8, 3); rgb[0, 3] = torch.tensor([0.2, 0.4, 0.6])
    col, depth, acc, w = composite(sigma, rgb, t)
    assert torch.allclose(col, torch.tensor([[0.2, 0.4, 0.6]]), atol=1e-4) and abs(float(depth) - float(t[0, 3])) < 1e-4
    col, _, acc, _ = composite(torch.full((1, 8), -100.0), rgb, t)
    assert torch.allclose(col, torch.ones(1, 3)) and float(acc) < 1e-6           # white background


def test_importance_sampling_concentrates_where_weights_are():
    t = torch.linspace(1, 7, 65)[None]
    w = torch.zeros(1, 65); w[0, 40] = 1.0
    s = sample_pdf(t, w, 200, perturb=True, gen=torch.Generator().manual_seed(0))
    assert ((s > t[0, 39]) & (s < t[0, 41])).float().mean() > 0.9


def test_hash_grid_is_continuous_and_differentiable():
    torch.manual_seed(0)
    m = HashGrid(levels=4, log2_T=10, max_res=64)
    with torch.no_grad():
        m.tables.normal_()
    x = torch.rand(10, 3) * BOUND
    e1, e2 = m.encode(x), m.encode(x + 1e-5)
    assert (e1 - e2).abs().max() < 1e-2
    m.encode(x).sum().backward()
    assert m.tables.grad.abs().sum() > 0


def test_metrics():
    a = torch.rand(16, 16, 3)
    assert abs(ssim(a, a) - 1) < 1e-6
    b = (a + 0.1).clamp(0, 1)
    assert abs(psnr(a, a + 0.1) - 20.0) < 1e-3 and ssim(a, b) < 1


def test_tiny_nerf_learns_a_few_views():
    data = dataset(4, H=12, W=12)
    test = dataset(1, H=12, W=12, seed=3, golden=False)
    torch.manual_seed(0)
    m = NeRF(L_pos=4, L_dir=2, width=32, depth=3, skip=2)
    o, d = rays(data["poses"][0].double(), 12, 12, data["focal"])
    before = render(m, o.reshape(-1, 3).float(), d.reshape(-1, 3).float(), n_coarse=16, n_fine=16, perturb=False)["fine"]
    gt = data["images"][0].reshape(-1, 3)
    train(m, data, test, steps=150, batch=256, lr=5e-3, lr_end=1e-3, n_coarse=16, n_fine=16)
    after = render(m, o.reshape(-1, 3).float(), d.reshape(-1, 3).float(), n_coarse=16, n_fine=16, perturb=False)["fine"]
    assert psnr(after, gt) > psnr(before, gt) + 3
