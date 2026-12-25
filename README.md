<p align="center"><img src="docs/banner.svg" width="100%" alt="NeRF from Scratch: A 3D scene learned from photos, scored against an exact ray tracer"></p>

# nerflab: neural radiance fields from scratch, scored against an exact ray tracer

[![tests](https://github.com/mmd607/nerf-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/mmd607/nerf-from-scratch/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Licence](https://img.shields.io/badge/licence-MIT-2f7a54)

[Four radiance fields](#1-four-radiance-fields-on-100-views) · [How many views](#2-how-many-views-are-needed) · [A bug worth knowing about](#a-bug-worth-knowing-about-dead-density) · [Caveats](#caveats) · [Run it](#run-it)

> **In short:** with 100 training views a hash grid reaches 24.93 dB on unseen views and a plain NeRF 21.18 dB. With 10 views the order flips: 9.97 dB against 17.84 dB. The model with the best images also has the worst depth.

A neural radiance field (NeRF, Mildenhall et al. 2020) learns a 3-D scene from photographs taken at known camera poses. A network maps a point and a viewing direction to a density and a colour. Volume rendering integrates them along each camera ray, and the network is trained so that the rendered pixels match the photographs. New views are then rendered from cameras that were never photographed.

Benchmarks on real captures have one problem: the true scene is unknown. Only the held-out photos can be compared. This repository renders its own scene with an analytic ray tracer, so every unseen view, and its exact depth map, is known.

Everything is pure PyTorch:

- **The scene** (`src/nerflab/scene.py`): a checkerboard floor, a matte red sphere, a glossy blue sphere with a strong specular highlight (the one view-dependent effect) and a yellow box. One directional light casts hard shadows. Shading is Blinn–Phong on a white background.
- **Rendering** (`render.py`): stratified sampling, volume compositing, and hierarchical sampling (64 coarse samples, then 64 more drawn by inverse-CDF from the coarse weights).
- **Models** (`models.py`):
  - **NeRF**: an MLP (6 layers of 128 with a skip connection), positional encoding with 10 frequencies for position and 4 for direction.
  - **NeRF, no positional encoding**: raw coordinates in.
  - **NeRF, no view direction**: colour depends on position only.
  - **Hash grid (Instant-NGP**, Müller et al. 2022): a 16-level multiresolution hash encoding (2¹⁷ entries per level, resolution 16 → 512) feeding a small MLP.
- **Metrics** (`train.py`): PSNR and SSIM against the ray-traced image, and the mean absolute error of the rendered depth on pixels that hit geometry (scene units; the cameras sit 4 units from the centre).

Training uses 100 views at 80 × 80 pixels on a golden-spiral hemisphere. Testing uses 20 different views at random poses. Every model trains for 6,000 Adam steps of 2,048 rays with an exponentially decaying learning rate (5 × 10⁻⁴ → 5 × 10⁻⁵ for the MLPs, 10⁻² → 10⁻³ for the hash grid).

![Benchmark](docs/benchmark.png)

## 1. Four radiance fields on 100 views

| Model | Parameters | PSNR (dB) | SSIM | Depth error | Training time |
|---|---|---|---|---|---|
| NeRF | 126 k | 21.18 | 0.837 | 0.080 | 762 s |
| NeRF, no positional encoding | 109 k | 16.07 | 0.555 | 0.095 | 705 s |
| NeRF, no view direction | 124 k | 22.88 | 0.880 | **0.050** | 730 s |
| **Hash grid (Instant-NGP)** | 4.2 M | **24.93** | **0.941** | 0.099 | 1,174 s |

- **Positional encoding is what lets an MLP draw edges.** Without it the network still finds the geometry (depth error 0.095, close to NeRF's), but the checkerboard dissolves into grey and the objects blur (panel d). MLPs are biased towards low frequencies, and the sines and cosines of the encoding are what lift that bias.
- **The hash grid is the best, and the fastest to learn.** It passes 23 dB after 500 steps; the best MLP needs 5,500. Its large table stores detail locally instead of asking one MLP to represent everything. In this pure-PyTorch version each step is slower than the MLP's (1,174 s vs 762 s in total). The original's speed comes from fused CUDA kernels, which are not reproduced here.
- **Dropping the view direction helped.** Only the blue sphere's highlight depends on the view. Without the direction input the model cannot render that highlight, but it also cannot use direction to explain away colour it has not placed correctly in 3-D. The result here is better images and the best depth. The gallery shows the cost: the highlight is smeared.
- **Good images do not guarantee good geometry.** The hash grid's depth error (0.099) is the worst of the four even though its images are the best.

## 2. How many views are needed

| Training views | 5 | 10 | 25 | 100 |
|---|---|---|---|---|
| NeRF | 10.12 dB | 17.84 dB | **21.33 dB** | 21.18 dB |
| Hash grid | 9.89 dB | 9.97 dB | 12.78 dB | **24.93 dB** |

Depth error: NeRF 0.79 / 0.20 / 0.12 / 0.08; hash grid 1.20 / 1.19 / 0.88 / 0.10.

- **With few views, the MLP's smoothness is a strength.** NeRF already reaches 17.8 dB from 10 views and saturates at 25. The hash grid can fit every training ray with entries that no other view constrains. With 10 views it learns almost nothing that transfers (10 dB, depth error 1.2). It overtakes NeRF only when views are plentiful.
- **NeRF's images do not improve from 25 to 100 views** at this budget (its depth does: 0.12 → 0.08). The 126 k-parameter MLP is limited by capacity, not by data.
- With 5 views neither model works.

## 3. Hierarchical vs uniform sampling

| Samples per ray | PSNR (dB) | SSIM | Depth error |
|---|---|---|---|
| Hierarchical: 64 stratified + 64 importance | 21.18 | 0.837 | 0.080 |
| Uniform: 128 stratified | 21.28 | 0.831 | 0.065 |

**No difference on this scene.** Hierarchical sampling puts samples near surfaces so that a fixed budget resolves thin structures. Here the rays are short (from distance 1 to 7) and the scene is small, so 128 uniform samples are already 0.047 units apart, finer than any object. The benefit would show on large or unbounded scenes, or with fewer samples.

## A bug worth knowing about: dead density

The first full run used ReLU on the density, as in the original paper. The model without positional encoding scored 4.6 dB: it rendered an empty white scene for all 6,000 steps. Its initial raw densities were all negative, where ReLU passes no gradient, so nothing could ever appear. Densities now go through softplus(raw − 1), as in mip-NeRF, which always passes gradient. All three stages were rerun after the fix. The full NeRF with ReLU had scored 22.6 dB (now 21.2), so the change is not free for every model, but it removes a failure that depends on the initialisation.

## Caveats

- **Small images and one seed.** 80 × 80 pixels, one training run per configuration, a fixed 6,000-step budget and shared hyperparameters. Differences under about 0.5 dB should not be read as real.
- **A synthetic scene**, simpler than real captures: exact poses, no noise, no exposure changes, simple materials.
- **No few-view regularisation.** The section-2 results are for plain models. Methods such as RegNeRF or FreeNeRF, or simply a smaller hash table, would change the few-view numbers.
- **Pure-PyTorch hash grid.** Its accuracy matches the method, but not its speed.

## Run it

```bash
pip install -e .
python -m pytest -q                       # 9 tests: tracer, camera rays, compositing, importance sampling, hash grid, metrics
python -m nerflab benchmark --quick       # about a minute on CPU
python -m nerflab benchmark --out docs    # full run: about 3.5 hours on a laptop GPU (RTX 4050)
python -m nerflab benchmark --only views  # rerun one stage, merging into docs/results.json
```

## References

- Mildenhall et al. (2020), *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*.
- Müller, Evans, Schied & Keller (2022), *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding*.
- Barron et al. (2021), *Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields*.
- Tancik et al. (2020), *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains*.
- Wang, Bovik, Sheikh & Simoncelli (2004), *Image Quality Assessment: From Error Visibility to Structural Similarity*.

## License

MIT
