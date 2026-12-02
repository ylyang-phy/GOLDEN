<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/golden-banner-dark.svg">
    <img src="assets/golden-banner.svg" alt="GOLDEN" width="480">
  </picture>
</p>

# Gauged Optimization of Locally purified DENsity operator (GOLDEN)

This is the GitHub repository for

> Y. Yang, R. Chi, H.-E. Li, and L. Lin, "Gauged optimization of locally purified density operators," [arXiv:2612.01220](https://arxiv.org/abs/2612.01220) (2026).

The package contains 27 runnable simulation cases and the scripts that rebuild the manuscript's data figures. Our code is MIT licensed.

## Usage

Install the dependencies, choosing the PyTorch build that matches your CPU or GPU (validated with Python 3.12):

```bash
python -m pip install -r requirements.txt
```

List the cases with the figure panels they belong to, and run one from the package root. Here `--limit 1` stops after the first layer or round, and `--device cuda:0` selects a GPU instead:

```bash
python reproduce.py list
python reproduce.py run --case random_global --device cpu --limit 1 --output outputs/example
```

Each case's parameters are in `data/figure*/*/parameters/<case>.json`. To change them, copy that file, edit it, and pass `--config path/to/case.json` in place of `--case`; [runners](runners/README.md) covers outputs, stopping and `--resume`. To rebuild the data figures from the bundled data, which also requires LaTeX and the Times New Roman font, run:

```bash
python reproduce.py plot --output outputs/figures
```
