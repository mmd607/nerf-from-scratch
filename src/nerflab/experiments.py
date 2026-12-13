"""The benchmark behind the README.

    main      four radiance fields trained on 100 views, scored on 20 unseen views: PSNR, SSIM, depth error,
              test PSNR over training time
    views     NeRF and the hash grid trained on 5, 10, 25 and 100 views
    sampling  hierarchical (64 stratified + 64 importance) vs 128 stratified samples per ray
"""
from __future__ import annotations

import time

import torch

from .models import make, n_params
from .scene import dataset
from .train import device_default, evaluate, train

STAGES = ["main", "views", "sampling"]
MODELS = ["NeRF", "NeRF, no positional encoding", "NeRF, no view direction", "Hash grid (Instant-NGP)"]


def _hp(name, quick):
    if name.startswith("Hash"):
        return dict(lr=1e-2, lr_end=1e-3, eps=1e-15)
    return dict(lr=5e-4, lr_end=5e-5)


def run(quick=False, device=None, log=print, only=None):
    dev = device or device_default()
    stages = only or STAGES
    S = 200 if quick else 6000
    HW = 32 if quick else 80
    res = dict(config=dict(device=str(dev), steps=S, image=HW, quick=quick), seconds={})
    full = dataset(20 if quick else 100, H=HW, W=HW, seed=0, golden=True)
    test = dataset(3 if quick else 20, H=HW, W=HW, seed=1, golden=False)
    kw_r = dict(n_coarse=16, n_fine=16) if quick else {}

    def fit(name, data, **kw):
        torch.manual_seed(0)
        m = make(name).to(dev)
        info, test_rays = train(m, data, test, steps=S, batch=512 if quick else 2048, eval_every=max(1, S // 12), log=log,
                                label=name, **_hp(name, quick), **{**kw_r, **kw})
        ev, renders = evaluate(m, test, test_rays, **{**kw_r, **kw})
        return m, dict(params=n_params(m), **info, **ev), renders

    if "main" in stages:
        t0 = time.time(); log("== main")
        rows, gallery = [], {}
        for name in MODELS:
            _, r, renders = fit(name, full)
            rows.append(dict(model=name, **r))
            gallery[name] = [renders[i][0].tolist() for i in (0, 1)]
            gallery[name + " depth"] = [renders[i][1].tolist() for i in (0, 1)]
            log(f"  {name:30s} PSNR {r['psnr']:.2f}  SSIM {r['ssim']:.3f}  depth MAE {r['depth_mae']:.3f}  "
                f"params {r['params']:,}  train {r['train_seconds']:.0f}s")
        gallery["ground truth"] = [test["images"][i].tolist() for i in (0, 1)]
        res["main"] = rows
        res["gallery"] = gallery
        res["seconds"]["main"] = time.time() - t0

    if "views" in stages:
        t0 = time.time(); log("== views")
        rows = []
        for V in ((5, 20) if quick else (5, 10, 25, 100)):
            sub = dataset(V, H=HW, W=HW, seed=0, golden=True)            # V views spread evenly on the hemisphere
            for name in ("NeRF", "Hash grid (Instant-NGP)"):
                _, r, _ = fit(name, sub)
                rows.append(dict(model=name, views=V, **{k: r[k] for k in ("psnr", "ssim", "depth_mae", "train_seconds")}))
                log(f"  {V:3d} views  {name:26s} PSNR {r['psnr']:.2f}  SSIM {r['ssim']:.3f}  depth MAE {r['depth_mae']:.3f}")
        res["views"] = rows
        res["seconds"]["views"] = time.time() - t0

    if "sampling" in stages:
        t0 = time.time(); log("== sampling")
        rows = []
        n = 16 if quick else 64
        for label, kw in (("hierarchical: 64 stratified + 64 importance", dict(n_coarse=n, n_fine=n)),
                          ("uniform: 128 stratified", dict(n_coarse=2 * n, n_fine=0))):
            _, r, _ = fit("NeRF", full, **kw)
            rows.append(dict(sampling=label, **{k: r[k] for k in ("psnr", "ssim", "depth_mae", "train_seconds")}))
            log(f"  {label:44s} PSNR {r['psnr']:.2f}  SSIM {r['ssim']:.3f}  depth MAE {r['depth_mae']:.3f}")
        res["sampling"] = rows
        res["seconds"]["sampling"] = time.time() - t0

    res["total_seconds"] = sum(res["seconds"].values())
    return res
