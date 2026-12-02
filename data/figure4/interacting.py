"""Compare L40 Heisenberg-picture MPO and LPDO cooling from bundled data."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'style'))   # figure_style.py
from figure_style import save_figure, this_work_style, COOLING_COLORS, REFERENCE_BLUES
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
CHIS = (64,128,256)

ROOT = Path(__file__).resolve().parents[2]
MPO_STYLES = {
    64: dict(color=REFERENCE_BLUES[0], marker='o'),
    128: dict(color=REFERENCE_BLUES[1], marker='o'),
    256: dict(color=REFERENCE_BLUES[2], marker='o'),
}
LPDO_STYLES = {
    (50, 2): dict(**this_work_style(2,'local_disentangler',D=50,color=COOLING_COLORS[50]),ms=3.0),
    (100, 2): dict(**this_work_style(2,'local_disentangler',D=100,color=COOLING_COLORS[100]),ms=3.5),
    (100, 4): dict(color='#003B00', linestyle='-', marker='s', ms=3.0),
    (200, 4): dict(color='#8B0000', linestyle='-', marker='x', ms=3.5),
}
INTERACTIONS = (0.1, 1.0)


import os
DATA=Path(__file__).resolve().parent/'interacting'
OUTPUT=Path(os.environ.get('GOLDEN_FIGURE_OUTPUT',Path(__file__).resolve().parents[2]/'outputs/figures'))
OUTPUT.mkdir(parents=True,exist_ok=True)

def lpdo_style(case):
    return dict(**LPDO_STYLES[(case['D'], case['K'])], markerfacecolor='none',
                markeredgewidth=.4, lw=1.0, zorder=5)


def mpo_style(case):
    return dict(**MPO_STYLES[case['chi']], linestyle='--',
                ms=2.5, markeredgewidth=.35, lw=.75, zorder=3)


def main(axes=None, max_round=10, panel_labels='ab', inset_boxes=None):
    """axes=[ax_weak, ax_strong] draws side by side into supplied axes and returns
    legend entries. max_round limits the main x axes; insets keep rounds 3-10."""
    data = json.loads((DATA/'weak_interacting_mpo.json').read_text())
    lpdo = json.loads((DATA/'weak_interacting_lpdo.json').read_text())
    visible_lpdo = [case for case in lpdo['cases']
                    if (case['D'],case['K']) in LPDO_STYLES
                    and case['jz'] in INTERACTIONS]
    ground_energies = dict(data['ground_energy'], **lpdo.get('ground_energy', {}))
    n_sites = data['settings']['L']
    plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.labelsize': 9,
                         'legend.fontsize': 7, 'axes.linewidth': .6, 'lines.linewidth': .65})
    standalone = axes is None
    if standalone:
        fig = plt.figure(figsize=(3.4, 4.2))
        axes = [fig.add_axes([.17, .52, .79, .325])]
        axes.append(fig.add_axes([.17, .10, .79, .325], sharex=axes[0]))
    for panel, (ax, jz) in enumerate(zip(axes, INTERACTIONS)):
        ground = ground_energies[str(jz)] / n_sites
        mpo_cases = [c for c in data['cases'] if c['jz'] == jz and c['chi'] in CHIS]
        lpdo_cases = [c for c in visible_lpdo if c['jz'] == jz]
        has_late_data = any(r['round']>=3 for c in mpo_cases+lpdo_cases for r in c['rounds'])
        # At Jz = 1 the MPO curves run far below E0 and fill the lower half of the panel;
        # the inset moves into the empty upper right.
        box = [.4, .5, .56, .38] if jz == 1.0 else [.4, .3, .56, .58]
        if inset_boxes and jz in inset_boxes:
            box = inset_boxes[jz]
        inset = ax.inset_axes(box) if has_late_data else None
        for case in mpo_cases:
            rows = case['rounds']
            x = [r['round'] for r in rows]
            e = [r['energy'] / n_sites for r in rows]
            label = rf"$\chi={case['chi']}$"
            style = mpo_style(case)
            ax.plot(x, e, label=label, **style)
            if inset is not None:
                inset.plot(x[3:], [v - ground for v in e[3:]], **dict(style, ms=2.2, lw=.7))
        for case in (c for c in lpdo_cases if c['rounds']):
            rows = case['rounds']
            ax.plot([r['round'] for r in rows], [r['energy']/n_sites for r in rows],
                    **lpdo_style(case))
            late = [r for r in rows if r['round'] >= 3]
            if inset is not None:
                inset.plot([r['round'] for r in late],
                           [r['energy']/n_sites-ground for r in late], **lpdo_style(case))
        ax.axhline(ground, color='.55', ls='--', lw=.8, zorder=0)
        ax.annotate(r'$E_0/L$', xy=(.2, ground), xytext=(0, -3), textcoords='offset points',
                    color='.4', fontsize=6.5, va='top')
        if inset is not None:
            inset.axhline(0, color='.55', ls='--', lw=.6, zorder=0)
            inset.set_xlim(2.6, 10.4)
            inset.set_xticks([3, 6, 10])
            if jz == 1.0:
                inset.set_ylim(-.002, .025)
                inset.set_yticks([0, .01, .02])
            else:
                inset.set_ylim(-.002, .043)
                inset.set_yticks([0, .02, .04])
            inset.set_title(r'$(E-E_0)/L$', fontsize=6.5, pad=2)
            inset.tick_params(labelsize=6, length=2, pad=1)
        ax.set_ylabel(r'$E/L$')
        ax.set_xlim(0, max_round)
        if max_round != 10:
            ax.set_xticks(range(0, max_round+1))
        ax.set_ylim(min(ground, *(r['energy'] / n_sites for c in mpo_cases+lpdo_cases
                                  for r in c['rounds'] if r['round'] <= max_round)) - .12, None)
        ax.grid(alpha=.25, lw=.4)
        ax.text(.01, 1.02, f'({panel_labels[panel]})', transform=ax.transAxes, va='bottom')
        ax.text(.99, 1.02, rf'$J_z={jz:g}$', transform=ax.transAxes, va='bottom', ha='right')
    if standalone:
        for ax in axes[:-1]:ax.tick_params(labelbottom=False)
        axes[-1].set_xlabel('Cooling round')
    else:
        for ax in axes: ax.set_xlabel('Cooling round')
    handles, labels = axes[0].get_legend_handles_labels()
    caps = sorted({(c['D'], c['K']) for c in visible_lpdo if c['rounds']})
    if not standalone:
        return handles, labels, [(Line2D([], [], **lpdo_style(dict(D=d, K=k))), rf'GOLDEN $({d},{k})$') for d, k in caps]
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False,
               title='Heisenberg picture MPO', title_fontsize=7,
               bbox_to_anchor=(.56, 1.02), handlelength=2.2,
               handletextpad=.35, columnspacing=.8)
    caps = sorted({(c['D'], c['K']) for c in visible_lpdo if c['rounds']})
    fig.legend([Line2D([], [], **lpdo_style(dict(D=d, K=k))) for d, k in caps],
               [rf'GOLDEN $({d},{k})$' for d, k in caps],
               loc='upper center', bbox_to_anchor=(.56, .935), frameon=False,
               ncol=len(caps), fontsize=6.5, handlelength=2.2,
               handletextpad=.35, columnspacing=.8)
    save_figure(fig, OUTPUT/'weak_interacting_mpo', dpi=220, bbox_inches='tight')


if __name__ == '__main__':
    main()
