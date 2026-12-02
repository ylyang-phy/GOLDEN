"""Noisy-channel benchmarks (Fig. 3) at p = 0.05.

Single-column 2x2 layout. Columns: depolarizing circuit (a, c) and dephasing (b, d); rows:
pseudo-fidelity and full-state trace distance. One color per method: GOLDEN at h = 2 and
(D, K) = (32, 2) (solid with circles: local-disentangler initialization; dashed, lighter, with
squares: simple initialization),
the local disentangler with 16 sweeps, and local SVD, each baseline at (D, K) = (32, 2) and
(128, 2), distinguished by marker and drawn lighter at the smaller D. h and the sweep count are stated in
the caption; (D, K) in the legend.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'style'))   # figure_style.py
import json
import os

from figure_style import save_figure, COLUMN_WIDTH, unify_text, legend_text, legend_key
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, VPacker

ROOT = Path(__file__).resolve().parents[2]
DEPOLARIZING_DATA = Path(__file__).resolve().parent/'random_circuits'
DEPHASING_DATA = Path(__file__).resolve().parent/'dephasing'
MAX_LAYER = 16
OUTPUT = Path(os.environ.get('GOLDEN_FIGURE_OUTPUT', ROOT/'outputs/figures'))
OUTPUT.mkdir(parents=True, exist_ok=True)
P_SHOWN = .05
SWEEPS = 16
# Placeholder colors; restyle_plots.py maps them to the palette (GOLDEN gold, disentangler green, SVD blue).
COLORS = {'golden': '#4C72B0', 'disentangler': '#3B8D5A', 'svd': '#C44E52'}
LIGHTER = {('disentangler', (32, 2)): '#17BECF', ('svd', (32, 2)): '#9467BD'}   # smaller D, lighter shade
GOLDEN_SIMPLE = '#FF7F0E'                                                       # simple init, lighter gold
MARKERS = {'golden': {(32, 2): 'o'}, 'disentangler': {(32, 2): 'v', (128, 2): '^'},
           'svd': {(32, 2): 'D', (128, 2): 'x'}}
INIT_LINESTYLES = {'local_disentangler': '-', 'simple': '--'}


def load(path):
    return json.loads(Path(path).read_text())


def benchmark(directory):
    """Trajectory and recorded settings of one completed 21 November 2026 benchmark."""
    return load(directory/'parameters.json')['settings'], load(directory/'trajectory.json')


def golden_style(init, ms, DK=(32, 2)):
    return dict(color=GOLDEN_SIMPLE if init == 'simple' else COLORS['golden'],
                marker='s' if init == 'simple' else MARKERS['golden'][DK], linestyle=INIT_LINESTYLES[init],
                lw=1.05, ms=ms, mfc='none', mew=.8, zorder=3)


def baseline_style(method, DK, ms):
    marker = MARKERS[method][DK]
    return dict(color=LIGHTER.get((method, DK), COLORS[method]), marker=marker, linestyle='-', lw=.95,
                ms=.85*ms if marker == 'D' else ms, mfc='none', mew=.8, zorder=2)


def plot(fid_ax, distance_ax, rows, style, start=None):
    """f_HS and trace distance per layer; `start` prepends the exact initial state at layer 0."""
    x = [r['layer'] for r in rows]
    f = [1-r['hs_infidelity'] for r in rows]
    t = [r['trace_distance'] for r in rows]
    if start is not None:
        x, f, t = [start]+x, [1.]+f, [0.]+t
    fid_ax.plot(x, f, markevery=1, **style)
    distance_ax.plot(x, t, markevery=1, **style)


def draw_depolarizing(ax, distance_ax):
    """Panels (a, c): layer 0 is the exact product state, as in (b, d)."""
    data = load(DEPOLARIZING_DATA/'muller_circuits.json')
    case = lambda method: next(c for c in data['cases'] if c['method'] == method)
    larger = load(DEPOLARIZING_DATA/'muller_larger_bonds.json')['cases']
    layers = lambda rows: [r for r in rows if 1 <= r['layer'] <= MAX_LAYER]
    methods = {'local_disentangler': 'global_sequential_coupled_ipd2', 'simple': 'global_depth4'}
    golden = {(32, init): case(method) for init, method in methods.items()}
    assert all((c['settings']['D'], c['settings']['K']) == (32, 2) for c in golden.values())
    assert golden[32, 'local_disentangler']['settings']['h'] == golden[32, 'simple']['settings']['mpu_periods'] == 2
    golden = {key: c['rows'] for key, c in golden.items()}
    disentangler = {(D, 2): next(c for c in larger if (c['D'], c['K'], c['sweeps']) == (D, 2, SWEEPS))['rows']
                    for D in (32, 128)}
    assert (case('lc')['settings']['D'], case('lc')['settings']['K']) == (32, 2)
    svd = {(32, 2): case('lc')['rows']}
    settings, svd[128, 2] = benchmark(DEPOLARIZING_DATA/'benchmarks/random_lc_D128_K2')
    assert (settings['D'], settings['K'], settings['method'], settings['p']) == (128, 2, 'lc', .05)
    for method, cases in (('disentangler', disentangler), ('svd', svd)):
        for DK, rows in cases.items():
            plot(ax, distance_ax, layers(rows), baseline_style(method, DK, 3.2), start=0)
    for (D, init), rows in golden.items():
        plot(ax, distance_ax, layers(rows), golden_style(init, 3.2, (D, 2)), start=0)
    for panel in (ax, distance_ax):
        panel.set_xlim(-.6, MAX_LAYER+.6)
        panel.set_xticks([0, 4, 8, 12, 16])
        panel.set_xlabel('Circuit layer')
    ax.set_ylim(.68, 1.02)
    distance_ax.set_ylim(-.01, .16)
    distance_ax.set_yticks([0, .05, .1, .15])


def draw_dephasing(ax, distance_ax, p=P_SHOWN):
    """Panels (b, d): layer 0 is the exact Neel state."""
    bench = DEPHASING_DATA/'benchmarks'
    tag = f"p{str(p).replace('.', 'p')}"
    def run(name, D, h=None, sweeps=None):
        settings, rows = benchmark(bench/f'dephasing_{tag}_D{D}_K2_{name}')
        assert (settings['parameters']['D'], settings['parameters']['K'], settings['parameters']['p']) == (D, 2, p)
        assert len(rows) == 20 and (h is None or settings['h'] == h)
        assert sweeps is None or settings['local_sweeps'] == sweeps
        return rows
    golden = {(32, init): run(name, 32, h=2)
              for init, name in (('local_disentangler', 'ipd2_h2'), ('simple', 'simple_h2'))}
    comparison = load(DEPHASING_DATA/'dephasing_sweep_comparison.json')['cases']
    disentangler = {(32, 2): next(c for c in comparison if (c['D'], c['K'], c['p'], c['sweeps']) == (32, 2, p, SWEEPS))['rows'],
                    (128, 2): run('local16', 128, sweeps=SWEEPS)}
    svd = {(D, 2): run('svd', D) for D in (32, 128)}
    for method, cases in (('disentangler', disentangler), ('svd', svd)):
        for DK, rows in cases.items():
            plot(ax, distance_ax, rows, baseline_style(method, DK, 3.0), start=0)
    for (D, init), rows in golden.items():
        plot(ax, distance_ax, rows, golden_style(init, 3.0, (D, 2)), start=0)
    ax.set_ylim(.84, 1.01)
    distance_ax.set_ylim(-.008, .33)
    distance_ax.set_yticks([0, .1, .2, .3])
    for panel in (ax, distance_ax):
        panel.set_xlim(-.6, 20.6)
        panel.set_xticks([0, 5, 10, 15, 20])
        panel.set_xlabel('Circuit layer')


def table_legend(fig, top, size=8):
    """Key table: method names in a fixed left column; each method's keys on the same row.
    (The manuscript figure replaces it by the TeX legend of restyle_plots.py.)"""
    key = lambda *a, **k: legend_key(*a, size=size, **{'width': 12, 'ms': 3.8, 'mew': .8, **k})
    def row(name, items):
        name_box = DrawingArea(70, .8*size, 0, 0)
        label = Text(0, 0, name, fontsize=size, va='baseline'); label.set_gid('keep-size')
        name_box.add_artist(label)
        return HPacker(children=[name_box, HPacker(children=items, align='center', pad=0, sep=6)],
                       align='center', pad=0, sep=2)
    rows = [row('  Initialization', [key('disentangler init', COLORS['golden'], 'o'),
                                     key('simple init', GOLDEN_SIMPLE, 's', linestyle='--')])]
    for name, method in (('GOLDEN', 'golden'), ('Disentangler', 'disentangler'), ('Local SVD', 'svd')):
        rows.append(row(name, [key(r'$(D,K)=(32,2)$' if DK == (32, 2) else f'$({DK[0]},{DK[1]})$',
                                   LIGHTER.get((method, DK), COLORS[method]), marker)
                               for DK, marker in MARKERS[method].items()]))
    fig.add_artist(AnchoredOffsetbox(loc='upper left', child=VPacker(children=rows, align='left', pad=0, sep=3),
                                     pad=0, borderpad=0, frameon=False, bbox_to_anchor=(.01, top),
                                     bbox_transform=fig.transFigure))


def main():
    size = 8                                   # whole figure, legend included, at 8 pt
    plt.rcParams.update({'font.size': size, 'axes.labelsize': size, 'xtick.labelsize': size,
                         'ytick.labelsize': size, 'legend.fontsize': size, 'axes.linewidth': .6})
    # Built at the printed column width, so the sizes above are the printed sizes.
    # Columns: depolarizing (a, c) and dephasing (b, d); rows: f_HS (a, b) and trace distance (c, d).
    # Each column shares its x label and each row its y label. Margins are kept to what the
    # tick and axis labels need, so the panels use the full column width.
    W = COLUMN_WIDTH
    left_margin, gap, right_margin = .40, .31, .04      # left fits the 0.05 tick labels of (c) and the y label; gap the 0.85 of (b)
    panel_w = (W - left_margin - gap - right_margin)/2
    panel_h, title_h, row_gap, xlabel_h, legend_h = 1.0, .155, .21, .31, .60   # row_gap holds the (c), (d) titles
    H = title_h + 2*panel_h + row_gap + xlabel_h + legend_h
    xs = (left_margin, left_margin + panel_w + gap)
    tops = (H - title_h, H - title_h - panel_h - row_gap)
    fig = plt.figure(figsize=(W, H))
    axes = [[fig.add_axes([x/W, (top - panel_h)/H, panel_w/W, panel_h/H]) for x in xs] for top in tops]
    (fid_dep, fid_deph), (td_dep, td_deph) = axes
    draw_depolarizing(fid_dep, td_dep)
    draw_dephasing(fid_deph, td_deph)
    for top_panel in (fid_dep, fid_deph):
        top_panel.set_xlabel('')
        top_panel.tick_params(labelbottom=False)
    fid_dep.set_ylabel(r'$f_{\mathrm{HS}}$', labelpad=1)
    td_dep.set_ylabel('Trace distance', labelpad=1)
    fid_dep.set_title('(a) Depolarizing', loc='left', pad=3)   # p = 0.05 in the caption
    fid_deph.set_title('(b) Dephasing', loc='left', pad=3)
    td_dep.set_title('(c)', loc='left', pad=3)                 # outside the plots, as (a) and (b)
    td_deph.set_title('(d)', loc='left', pad=3)
    fid_dep.set_yticks([.7, .8, .9, 1]); fid_dep.set_yticklabels(['0.7', '0.8', '0.9', '1.0'])
    fid_deph.set_yticks([.85, .9, .95, 1]); fid_deph.set_yticklabels(['0.85', '0.9', '0.95', '1.0'])
    for panel in (fid_dep, fid_deph, td_dep, td_deph):
        panel.grid(alpha=.17, lw=.4, which='both')
        panel.tick_params(length=2.5, pad=1.5)
        panel.xaxis.labelpad = 1.5
    plots_bottom = tops[1] - panel_h - xlabel_h + .04
    table_legend(fig, (plots_bottom - .05)/H)
    unify_text(fig, size)
    save_figure(fig, OUTPUT/'noisy_channels.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
