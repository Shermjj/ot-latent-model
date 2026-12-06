# Local Manifold Identification with Latent Linear Models and OT Flows

This repository contains the code and manuscript for an extended version of our
[NeurIPS 2026 paper](https://neurips.cc/virtual/2026/loc/sydney/poster/152505).

Given observations near a query point `q` and a pretrained OT flow `G`
(trained with OT-CFM), the method estimates the local manifold around `q`. It
fits an affine subspace in the flow's latent space and pushes it through `G`, which
gives a curved manifold in data space:

```text
z0 = G^{-1}(q)
x ~ N(0, I_m)
y = G(z0 + W x) + sigma (I - Q Q^T) eps + tau Q eta
```

`W` is the only fitted parameter, `m` is the intrinsic dimension, and `Q` is the tangent subspace at each simulated point. The likelihood is intractable but the model is easy to simulate, so `W` is fitted by Fisher score matching (FSM).

FSM is compared with four baseline methods: Local PCA, Pullback PCA (PCA on
inverse-mapped observations), Jacobian-SVD (the flow's leading singular
directions at the query, using no local observations), and manifold moving
least squares (MMLS).

## Install

Requires Python 3.12 or later.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
pip install -e '.[test]'
```

## Experiments

```bash
python -m ot_latent_model list
python -m ot_latent_model run --study synthetic/circle2d --smoke --device cpu --output runs/smoke
python -m ot_latent_model run --study images/coil20 --full --device cuda --output runs/coil20
```

`list` shows the studies: synthetic manifolds, image data (MNIST, Frey Faces,
COIL-20, head turning), ablations, and illustrations. Each is a folder under
[experiments/](experiments/) with its settings and the saved results of its
full run. `--smoke` runs one case as a quick check; `--full` reruns the whole
study.

## Figures

The figures in [figures/](figures/) are redrawn from the saved results:

```bash
python scripts/plot_synthetic.py
python scripts/plot_images.py
python scripts/plot_supplementary.py
python scripts/plot_manifold_traversals.py
```

## Data

[data/](data/) holds the pretrained flows and the image data, which come from
public sources:

- **MNIST** — LeCun, Cortes, and Burges.
- **Frey Faces** — [Sam Roweis's data page](https://cs.nyu.edu/home/people/in_memoriam/roweis/data.html),
  courtesy of Brendan Frey.
- **COIL-20** — Nene, Nayar, and Murase, 1996
  ([Columbia CAVE](https://www.cs.columbia.edu/CAVE/software/softlib/coil-20.php)).
- **Head turning** — the [manifold-fitting repository](https://github.com/zhigang-yao/manifold-fitting)
  of Yao and Xia, 2025; originally from Happy, Dasgupta, George, and Routray, 2012.

## Layout

```text
ot_latent_model/   the package
experiments/       settings and saved results
data/              pretrained flows and image data
figures/           figures
scripts/           figure scripts
tests/             tests
```
