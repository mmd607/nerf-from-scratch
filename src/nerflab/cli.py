"""nerflab: NeRF, its ablations and a hash-grid radiance field, scored against an exact ray tracer.

    python -m nerflab benchmark [--quick] [--out docs] [--only main views sampling]
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experiments import MODELS, STAGES, run  # noqa: E402

COL = dict(zip(MODELS, ["#2563eb", "#9ca3af", "#ea580c", "#16a34a"]))


def plot(res, path):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ax = axes[0, 0]
    for r in res["main"]:
        c = r["curve"]
        ax.plot([p["train_seconds"] for p in c], [p["psnr"] for p in c], "o-", ms=3, color=COL[r["model"]], label=r["model"])
    ax.set(xlabel="training time (s)", ylabel="test PSNR (dB, 2 views)", title="(a) Test PSNR during training")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    rows = res["main"]
    x = np.arange(len(rows))
    ax.bar(x, [r["psnr"] for r in rows], color=[COL[r["model"]] for r in rows])
    for i, r in enumerate(rows):
        ax.text(i, r["psnr"], f"{r['psnr']:.2f} dB\nSSIM {r['ssim']:.3f}\ndepth err {r['depth_mae']:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [r["model"].replace(", no positional encoding", "\nno pos. enc.").replace(", no view direction", "\nno view dir.").replace(" (", "\n(") for r in rows], fontsize=8)
    ax.set(ylabel="PSNR on 20 unseen views (dB)", title="(b) Final quality", ylim=(0, max(r["psnr"] for r in rows) * 1.25))

    ax = axes[0, 2]
    if "views" in res:
        for m in ("NeRF", "Hash grid (Instant-NGP)"):
            rr = [r for r in res["views"] if r["model"] == m]
            ax.plot([r["views"] for r in rr], [r["psnr"] for r in rr], "o-", color=COL[m], label=m)
        ax.set(xscale="log", xlabel="training views", ylabel="test PSNR (dB)", title="(c) How many views are needed")
        ax.set_xticks([r["views"] for r in rr], [str(r["views"]) for r in rr])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.legend(fontsize=8)

    gal = res["gallery"]
    cols = ["ground truth"] + MODELS
    for k, ax in enumerate(axes[1]):
        ax.axis("off")
    H = len(gal["ground truth"][0])
    big = np.ones((2 * (H + 2), len(cols) * (H + 2), 3))
    for j, c in enumerate(cols):
        for i in range(2):
            big[i * (H + 2):i * (H + 2) + H, j * (H + 2):j * (H + 2) + H] = np.array(gal[c][i])
    a = fig.add_axes([0.03, 0.04, 0.94, 0.4])
    a.imshow(big); a.axis("off")
    for j, c in enumerate(cols):
        a.text((j + 0.5) * (H + 2), -3, c, ha="center", va="bottom", fontsize=9)
    a.set_title("(d) Two unseen test views", fontsize=11, pad=18)
    fig.suptitle("Radiance fields trained on 100 views of an analytic scene, scored against the exact ray tracer", fontsize=13)
    fig.subplots_adjust(top=0.92, bottom=0.04, hspace=0.35)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nerflab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--out", default="docs")
    b.add_argument("--only", nargs="+", choices=STAGES)
    a = ap.parse_args(argv)
    res = run(quick=a.quick, only=a.only)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.json")
    if a.only and os.path.exists(path):
        old = json.load(open(path))
        old.setdefault("seconds", {}).update(res["seconds"])
        for k in res:
            if k not in ("config", "seconds", "total_seconds"):
                old[k] = res[k]
        old["total_seconds"] = sum(old["seconds"].values())
        res = old
    with open(path, "w") as f:
        json.dump(res, f)
    if "main" in res:
        plot(res, os.path.join(a.out, "benchmark.png"))
    print(f"total {res['total_seconds']:.0f}s")
    return 0
