# Data and plot scripts

Each `figureN/` folder holds the plot script for one manuscript figure, the data it draws and the runnable parameters of the simulations behind it. `style/` holds the plotting style shared by all figures. `published/` holds the manuscript PDFs of the three figures, for comparison with regenerated ones; they are not inputs for plotting.

| Figure | Script | Data | Included trajectories |
| --- | --- | --- | --- |
| 3(a,c) | `figure3/noisy_channels.py` | [Random circuits](figure3/random_circuits/README.md) | GOLDEN (32,2); local disentangler and local SVD at (32,2) and (128,2); 16 layers |
| 3(b,d) | `figure3/noisy_channels.py` | [Dephasing](figure3/dephasing/README.md) | GOLDEN (32,2); local disentangler and local SVD at (32,2) and (128,2); 20 layers |
| 4(a,b) | `figure4/cooling.py`, `figure4/free_fermion.py` | [Free fermions](figure4/free_fermion/README.md) | LPDO D=50/100, K=2; density MPO chi=50/100 |
| 4(c,d) | `figure4/cooling.py`, `figure4/interacting.py` | [Interacting cooling](figure4/interacting/README.md) | Jz=0.1/1, LPDO D=50/100, K=2; supplied MPO references |
| 5 | `figure5/gibbs.py` | [Gibbs sampling](figure5/gibbs/README.md) | alpha=0.25/0.5/1, D=100, K=4 |

## Rebuilding the figures

From the package root:

```bash
python reproduce.py plot --output outputs/figures
python reproduce.py plot --figure noisy_channels --output outputs/figures
```

The first command produces `noisy_channels.pdf` (Fig. 3), `cooling.pdf` (Fig. 4) and `gibbs_preparation.pdf` (Fig. 5). Each script writes a Matplotlib PDF with placeholder colors, plus a PNG preview, to `<output>/raw/`. `style/restyle_plots.py` then produces the manuscript version in `<output>/`: it maps the placeholder colors to the palette in `style/colors.tex`, sets the labels in Times New Roman and rebuilds the legends with TeX. It checks that the styling leaves every plotted path unchanged. Pass `--raw` to stop after the first step. `style/figure_style.py` holds the shared colors, markers and text sizes.

Dependencies: Matplotlib, NumPy, PyMuPDF and pikepdf; `pdflatex` with Computer Modern fonts, the `standalone` class and TikZ/PGF for the raw plots; `xelatex` with `fontspec`, the Times New Roman font and `fc-match` for the styling step. `mutool` is used for PNG previews when available. A TeX Live installation with the standard recommended/extra LaTeX and picture packages provides the LaTeX requirements; the REVTeX sources are not needed.

Scripts read only the data in this folder and write to the selected output directory. Run commands in separate processes; `style/figure_style.py` sets the Matplotlib PGF backend globally. Rebuilding with the recorded environment gives the same rendered figures; PDF metadata need not be byte-identical.

## Data

`cases.json` maps simulation identifiers to complete runnable parameter files in the `parameters/` folder of each data set. JSON files contain plot coordinates, observable values, parameter settings and data origins. NPZ files contain non-pickled arrays: physical circuit gates or reduced density matrices.

Settings embedded in plot JSONs document the source run; their requested horizons can exceed the displayed window. Origin paths beginning `workspace:` describe the original workspace and are not read by the standalone programs. Device histories are likewise descriptive. No production logs or large tensor checkpoints are needed.

The manuscript's table lists algorithmic costs and contains no simulation data. Data and protocols from other work are attributed in [ATTRIBUTION.md](ATTRIBUTION.md).

The `benchmarks/` folders in `figure3/random_circuits/` and `figure3/dephasing/` hold six completed trajectories plotted in Fig. 3 that are not in the runnable-case catalog. Only data read by the figures are included.
