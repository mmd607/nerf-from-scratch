"""Training on random rays from the training views, evaluation by PSNR, SSIM and depth error on held-out views."""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from .render import render
from .scene import rays


def device_default():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def all_rays(data):
    os_, ds = [], []
    for P in data["poses"]:
        o, d = rays(P.double(), data["H"], data["W"], data["focal"])
        os_.append(o.float()); ds.append(d.float())
    return torch.stack(os_), torch.stack(ds)


def psnr(a, b):
    return -10 * math.log10(F.mse_loss(a, b).item())


def ssim(a, b, C1=0.01 ** 2, C2=0.03 ** 2):
    """SSIM with an 11x11 Gaussian window (sigma 1.5), averaged over channels; a, b: (H, W, 3) in [0, 1]."""
    x, y = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    g = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / (2 * 1.5 ** 2))
    g = (g[:, None] * g[None]) / g.sum() ** 2
    k = g.expand(3, 1, 11, 11)
    f = lambda z: F.conv2d(z, k, groups=3)                                       # noqa: E731
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))
    return m.mean().item()


@torch.no_grad()
def render_image(model, o, d, chunk=4096, **kw):
    H, W = o.shape[:2]
    o, d = o.reshape(-1, 3), d.reshape(-1, 3)
    cols, deps, accs = [], [], []
    for i in range(0, len(o), chunk):
        r = render(model, o[i:i + chunk], d[i:i + chunk], perturb=False, **kw)
        cols.append(r["fine"]); deps.append(r["depth"]); accs.append(r["acc"])
    return torch.cat(cols).reshape(H, W, 3).clamp(0, 1), torch.cat(deps).reshape(H, W), torch.cat(accs).reshape(H, W)


def evaluate(model, test, test_rays, n_views=None, **kw):
    o, d = test_rays
    V = len(o) if n_views is None else n_views
    ps, ss, de = [], [], []
    renders = []
    for v in range(V):
        img, dep, _ = render_image(model, o[v], d[v], **kw)
        gt, gd = test["images"][v].to(img.device), test["depths"][v].to(img.device)
        ps.append(psnr(img, gt)); ss.append(ssim(img, gt))
        hit = torch.isfinite(gd)
        de.append((dep[hit] - gd[hit]).abs().mean().item())
        renders.append((img.cpu(), dep.cpu()))
    return dict(psnr=sum(ps) / V, ssim=sum(ss) / V, depth_mae=sum(de) / V), renders


def train(model, data, test, steps=5000, batch=2048, lr=5e-4, lr_end=5e-5, n_coarse=64, n_fine=64, eps=1e-8,
          seed=0, log=None, label="", eval_every=None):
    dev = next(model.parameters()).device
    torch.manual_seed(seed)
    o, d = all_rays(data)
    o, d = o.reshape(-1, 3).to(dev), d.reshape(-1, 3).to(dev)
    target = data["images"].reshape(-1, 3).to(dev)
    test_rays = tuple(t.to(dev) for t in all_rays(test))
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=eps)
    g = torch.Generator(device=dev).manual_seed(seed)
    curve, t0, train_time = [], time.time(), 0.0
    for s in range(steps):
        for gr in opt.param_groups:
            gr["lr"] = lr * (lr_end / lr) ** (s / steps)
        ts = time.time()
        i = torch.randint(0, len(o), (batch,), device=dev, generator=g)
        r = render(model, o[i], d[i], n_coarse=n_coarse, n_fine=n_fine, perturb=True, gen=g)
        loss = F.mse_loss(r["fine"], target[i]) + (F.mse_loss(r["coarse"], target[i]) if n_fine else 0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        train_time += time.time() - ts
        if eval_every and ((s + 1) % eval_every == 0 or s == 0):
            ev, _ = evaluate(model, test, test_rays, n_views=2, n_coarse=n_coarse, n_fine=n_fine)
            curve.append(dict(step=s + 1, train_seconds=train_time, psnr=ev["psnr"]))
            if log:
                log(f"    {label} step {s + 1}/{steps}  loss {loss.item():.5f}  test PSNR (2 views) {ev['psnr']:.2f}  ({train_time:.0f}s)")
    return dict(train_seconds=train_time, curve=curve, wall_seconds=time.time() - t0), test_rays
