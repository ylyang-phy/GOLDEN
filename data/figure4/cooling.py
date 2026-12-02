"""Cooling figure (Fig. 4): free fermions and the interacting XXZ chain.

Single-column 2x2 layout: free fermions at Jz = 0 (a: energy, b: system entropy) and the
interacting chain at Jz = 0.1 (c) and Jz = 1 (d), with a key table below. Each y label is part
of the panel title. Main axes show the first five cooling rounds; every inset keeps its original
round range. GOLDEN uses open squares (D = 50) and circles (D = 100) as in Fig. 3. Each MPO bond
dimension has its own marker, shared by shade between the density MPOs and the
Heisenberg-picture MPOs (all open); the exact reference keeps its filled
black circles.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'style'))   # figure_style.py
import os

import figure_style
from figure_style import (save_figure, COOLING_COLORS, DENSITY_MPO_COLORS, REFERENCE_BLUES, TEXT_SIZE,
                          COLUMN_WIDTH, unify_text, legend_key)
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, VPacker
import free_fermion
import interacting

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(os.environ.get('GOLDEN_FIGURE_OUTPUT', ROOT/'outputs/figures'))
OUTPUT.mkdir(parents=True, exist_ok=True)
MAX_ROUND = 5
SIZE = 8                  # whole figure, legend included
PANEL_H = 1.25
# Inset boxes (axes fractions), placed so their tick labels clear the curves and the frame.
ERROR_INSET = [.46, .45, .48, .40]
INTERACTING_INSETS = {0.1: [.42, .36, .52, .49], 1.0: [.44, .58, .51, .28]}

# Marker conventions for this figure: GOLDEN = open squares (D = 50) and circles (D = 100), as in
# Fig. 3; MPOs = one marker per shade (light: up triangle, mid: down triangle, dark: diamond).
GOLDEN_MARKERS = {50: 's', 100: 'o'}
MPO_MARKERS = {64: '^', 128: 'v', 256: 'D'}
MARKER_SCALE = 1.35   # marker enlargement in panel (a), copied to (b)-(d)
figure_style.BOND_MARKERS.update(GOLDEN_MARKERS)
for d, marker in GOLDEN_MARKERS.items():
    interacting.LPDO_STYLES[(d, 2)]['marker'] = marker
free_fermion.DENSITY_MPO_MARKERS.update({50: '^', 100: 'D'})
for chi, marker in MPO_MARKERS.items():
    interacting.MPO_STYLES[chi]['marker'] = marker
free_fermion.DENSITY_MPO_OPEN = True        # all MPO markers are open
for chi in interacting.MPO_STYLES:
    interacting.MPO_STYLES[chi]['markerfacecolor'] = 'none'


def key_table(fig, top, size=8):
    """Key table in the spirit of Fig. 3: method names in a fixed left column, keys on the same row."""
    key = lambda *a, **k: legend_key(*a, size=size, **{'width': 12, 'ms': 3.6, 'mew': .8, **k})
    def row(name, items):
        name_box = DrawingArea(92, .8*size, 0, 0)
        label = Text(0, 0, name, fontsize=size, va='baseline'); label.set_gid('keep-size')
        name_box.add_artist(label)
        return HPacker(children=[name_box, HPacker(children=items, align='center', pad=0, sep=6)],
                       align='center', pad=0, sep=2)
    rows = [row('GOLDEN', [key(rf'$D={d}$', COOLING_COLORS[d], GOLDEN_MARKERS[d]) for d in (50, 100)]),   # K = 2 (caption)
            row('Exact', [key('same Trotter steps', 'k', 'o', filled=True, ms=3.2)]),
            row('Density MPO (a,b)', [key(rf'$\chi={d}$', DENSITY_MPO_COLORS[d], free_fermion.DENSITY_MPO_MARKERS[d], '--', False, ms=3.2)
                                      for d in (50, 100)]),
            row('Heisenberg MPO (c,d)', [key(rf'${chi}$' if k else rf'$\chi={chi}$', color, MPO_MARKERS[chi], '--', False, ms=3.2)
                                         for k, (chi, color) in enumerate(zip(interacting.CHIS, REFERENCE_BLUES))])]
    fig.add_artist(AnchoredOffsetbox(loc='upper left', child=VPacker(children=rows, align='left', pad=0, sep=3),
                                     pad=0, borderpad=0, frameon=False, bbox_to_anchor=(.01, top),
                                     bbox_transform=fig.transFigure))


def main():
    plt.rcParams.update({'font.size': SIZE, 'axes.labelsize': SIZE,
                         'xtick.labelsize': SIZE, 'ytick.labelsize': SIZE})
    # Single column at the printed width, all text 8 pt as in Fig. 3. Rows: free fermions (a, b) and the
    # interacting chain (c, d). Each y label moves into the panel title (left), with Jz at the
    # right, so the margins only hold tick labels and the panels take the remaining width.
    W = COLUMN_WIDTH
    left_margin, gap, right_margin = .21, .30, .035
    panel_w = (W - left_margin - gap - right_margin)/2
    panel_h, title_h, row_gap, xlabel_h, legend_h = PANEL_H, .16, .24, .30, .59
    H = title_h + 2*panel_h + row_gap + xlabel_h + legend_h
    xs = (left_margin, left_margin + panel_w + gap)
    tops = (H - title_h, H - title_h - panel_h - row_gap)
    fig = plt.figure(figsize=(W, H))
    box = lambda x, top: [x/W, (top - panel_h)/H, panel_w/W, panel_h/H]
    energy_ax, joint_ax = (fig.add_axes(box(x, tops[0])) for x in xs)
    weak_ax, strong_ax = (fig.add_axes(box(x, tops[1])) for x in xs)
    # The free-fermion script also draws the ZZ panel; give it throwaway axes and drop them.
    zz_ax, cax = fig.add_axes([0, 0, .01, .01]), fig.add_axes([0, 0, .01, .01])
    free_fermion.main(layout=(fig, energy_ax, joint_ax, zz_ax, cax), max_round=MAX_ROUND,
                      error_inset=ERROR_INSET)
    fig.delaxes(zz_ax); fig.delaxes(cax)
    error_ax = energy_ax.child_axes[0]
    error_ax.set_yticks([1e-4, 1]); error_ax.set_xticks([0, 5, 10])
    error_ax.set_ylabel('')
    error_ax.set_title(r'$|E-E_{\rm exact}|/L$', pad=3.5)
    interacting.main(axes=[weak_ax, strong_ax], max_round=MAX_ROUND, panel_labels='cd',
                     inset_boxes=INTERACTING_INSETS)
    for ax, top in ((weak_ax, .04), (strong_ax, .02)):
        inset = ax.child_axes[0]
        inset.set_yticks([0, top], ['0', f'{top:g}']); inset.set_xticks([3, 6, 10])
        inset.set_xlim(2.4, 10.6); inset.set_ylim(-.12*top, None)
        inset.set_title(inset.get_title(), pad=2)
    for inset in (error_ax, weak_ax.child_axes[0], strong_ax.child_axes[0]):
        inset.tick_params(length=2, pad=1)
    for ax in (energy_ax, weak_ax, strong_ax):          # panel labels and Jz move to the titles
        for label in list(ax.texts):
            if label.get_text() in (r'$E_0/L$', '(c)', '(d)') or label.get_text().startswith('$J_z'):
                label.remove()
    for ax, quantity, jz in ((energy_ax, r'$E/L$', '0'), (joint_ax, r'$\mathrm{Re}\,S_2(\rho_S)$', '0'),
                             (weak_ax, r'$E/L$', '0.1'), (strong_ax, r'$E/L$', '1')):
        ax.set_ylabel('')
        ax.set_title(f'({"abcd"[(energy_ax, joint_ax, weak_ax, strong_ax).index(ax)]}) {quantity}',
                     loc='left', pad=3)
        ax.set_title(rf'$J_z={jz}$', loc='right', pad=3)
    # Integer energy ticks only (no -0.5, -1.5): short labels leave more width for the panels.
    # (c) takes the y range of (a), so the left column shares the ticks 0 and -1.
    weak_ax.set_ylim(energy_ax.get_ylim())
    for ax, ticks, half in ((energy_ax, [-1, 0], -.5), (weak_ax, [-1, 0], -.5), (strong_ax, [-2, -1], -1.5)):
        ax.set_yticks(ticks)
        # Grid line, without tick or label, at the half-integer value, styled as the major grid.
        major = ax.yaxis.get_gridlines()[0]
        ax.set_yticks([half], minor=True)
        ax.grid(True, axis='y', which='minor', color=major.get_color(), alpha=major.get_alpha(),
                lw=major.get_linewidth())
        ax.tick_params(axis='y', which='minor', length=0)
    # E0/L labels just below the dashed ground-state lines at the left, where no curve runs;
    # the left column gets a little extra room below so the label clears the frame.
    for ax in (energy_ax, weak_ax):
        ax.set_ylim(-1.52, ax.get_ylim()[1])
    for ax in (energy_ax, weak_ax, strong_ax):
        ground = next(line.get_ydata()[0] for line in ax.lines
                      if line.get_linestyle() == '--' and len(set(line.get_ydata())) == 1)
        ax.annotate(r'$E_0/L$', xy=(.1, ground), xytext=(0, -1.5), textcoords='offset points',
                    va='top', ha='left', color='.55')   # same gray as the dashed lines
    for top_panel in (energy_ax, joint_ax):
        top_panel.set_xlabel(''); top_panel.tick_params(labelbottom=False)
    for ax in (energy_ax, joint_ax, weak_ax, strong_ax):
        ax.tick_params(length=2.5, pad=1.5)
        ax.xaxis.labelpad = 1.5
    # Larger markers in panel (a) (insets keep their sizes); panels (b)-(d) then use the
    # marker size and edge width of (a) for each method: GOLDEN, MPO, and exact.
    golden = {to_hex(c) for c in COOLING_COLORS.values()}
    kind = lambda line: ('golden' if to_hex(line.get_color()) in golden
                         else 'exact' if to_hex(line.get_color()) == '#000000' else 'mpo')
    marked = lambda ax: [l for l in ax.lines if l.get_marker() not in (None, 'None', '', ' ')]
    reference = {}
    for line in marked(energy_ax):
        line.set_markersize(line.get_markersize()*MARKER_SCALE)
        line.set_markeredgewidth(line.get_markeredgewidth()*1.2)
        size = (line.get_markersize(), line.get_markeredgewidth())
        reference[kind(line)] = max(reference.get(kind(line), size), size)
    for ax in (joint_ax, weak_ax, strong_ax):
        for line in marked(ax):
            line.set_markersize(reference[kind(line)][0])
            line.set_markeredgewidth(reference[kind(line)][1])
    key_table(fig, (tops[1] - panel_h - xlabel_h - .03)/H)
    unify_text(fig, SIZE)
    save_figure(fig, OUTPUT/'cooling.pdf', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    main()
