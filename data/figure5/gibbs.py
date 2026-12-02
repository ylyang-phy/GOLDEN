"""Plot the saved Gibbs-pilot diagnostics without GPU or production dependencies."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'style'))   # figure_style.py
from figure_style import save_figure, this_work_style, GIBBS_COLORS, TEXT_SIZE, COLUMN_WIDTH, unify_text
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import MaxNLocator

PAPER=Path(__file__).resolve().parents[2]
DISPLAYED_ALPHAS=(0.25,0.5,1.0)
ALPHA_MARKERS={0.25:'s',0.5:'o',1.0:'^'}
ALPHA_MARKER_SIZES={0.25:1.5,0.5:2,1.0:3}
ALPHA_COLORS=GIBBS_COLORS

import os
DATA=Path(__file__).resolve().parent/'gibbs'
OUTPUT=Path(os.environ.get('GOLDEN_FIGURE_OUTPUT',Path(__file__).resolve().parents[2]/'outputs/figures'))
OUTPUT.mkdir(parents=True,exist_ok=True)

def maximum_four_site_distances(case, rdms, length):
    """Maximum over the recorded left, central and right four-site blocks."""
    starts=rdms['reference__block4_starts']
    assert np.array_equal(starts, [0, (length-4)//2, length-4])
    reference=rdms['reference__block4']
    distances=[]
    for row in case['post']:
        case_prefix=case.get('rdm_prefix',f"seed{case['seed']}")
        prefix=f"{case_prefix}_round{row['round']:04d}_post__"
        assert np.array_equal(rdms[prefix+'block4_starts'], starts)
        distance=row['metrics']['block4_max']
        delta=rdms[prefix+'block4']-reference
        hermitian=(delta+delta.conj().swapaxes(-1,-2))/2
        measured=float((np.abs(np.linalg.eigvalsh(hermitian)).sum(axis=-1)/2).max())
        assert abs(distance-measured)<1e-10, 'Maximum four-site trace-distance mismatch'
        distances.append(distance)
    return distances

def main():
    parallel=json.loads((DATA/'gibbs_parallel.json').read_text())
    length=parallel['settings']['model']['L']
    cases=[case for case in parallel['cases'] if case.get('plot_visible',True)
           and case.get('alpha',parallel['settings']['model']['alpha']) in DISPLAYED_ALPHAS]
    with np.load(DATA/'gibbs_parallel_rdms.npz',allow_pickle=False) as rdms:
        maximum=[maximum_four_site_distances(case,rdms,length)
                 for case in cases]
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':TEXT_SIZE,
                         'axes.labelsize':TEXT_SIZE,'legend.fontsize':TEXT_SIZE,'axes.linewidth':.6,'pdf.fonttype':42})
    # Built at the printed column width so all text is 10 pt, as in the main text.
    width,height=COLUMN_WIDTH,4.3
    fig,axes=plt.subplots(2,1,figsize=(width,height),sharex=True)
    fig.subplots_adjust(left=.6/width,right=1-.06/width,bottom=.46/height,top=1-.62/height,hspace=.28)
    default_alpha=parallel['settings']['model']['alpha']
    alphas=sorted({c.get('alpha',default_alpha) for c in cases})
    markers={alpha:ALPHA_MARKERS.get(alpha,('x','o','s')[i % 3])
             for i,alpha in enumerate(alphas)}
    colors={alpha:ALPHA_COLORS.get(alpha,plt.get_cmap('tab10')(i % 10))
            for i,alpha in enumerate(alphas)}
    alpha_handles={alpha:[] for alpha in alphas}
    for case,maximum_distances in zip(cases,maximum,strict=True):
        alpha=case.get('alpha',default_alpha)
        selected=[i for i,r in enumerate(case['post'])
                  if r['round']>=case.get('plot_start_round',0)]
        rows=[case['post'][i] for i in selected]
        maximum_distances=[maximum_distances[i] for i in selected]
        x=[alpha**2*r['round'] for r in rows]
        label=rf"$\alpha={alpha:g}$"
        curve_style=this_work_style(1,'simple',color=colors[alpha],marker=markers[alpha])
        curve_style['linestyle']='-'
        style=dict(**curve_style,lw=.85,
                   ms=case.get('plot_marker_size',ALPHA_MARKER_SIZES.get(alpha,1.5)),
                   markerfacecolor='none',markeredgewidth=.4)
        alpha_handles[alpha].append(Line2D([],[],label=label,**style))
        distances=[r['metrics']['block2_max'] for r in rows]
        for index,values in enumerate((distances,maximum_distances)):
            axes[index].plot(x,values,**style)
    for index,(ax,block_size) in enumerate(zip(axes,(2,4),strict=True)):
        ax.set_ylabel(rf'Trace distance $d_{block_size}$')
        ax.set_yscale('log',nonpositive='mask')
        ax.set_title(f'({chr(97+index)})',loc='left',fontsize=TEXT_SIZE,pad=3)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
        ax.grid(alpha=.18,axis='y');ax.set_axisbelow(True)
    axes[-1].set_xlabel(r'$\alpha^2 n$ (rounds $n$)')
    handles=[tuple(alpha_handles[alpha]) if len(alpha_handles[alpha])>1
             else alpha_handles[alpha][0] for alpha in alphas]
    labels=[rf'$\alpha={alpha:g}$' for alpha in alphas]
    fig.legend(handles=handles,labels=labels,handler_map={tuple:HandlerTuple(ndivide=None,pad=.3)},
               loc='upper center',bbox_to_anchor=(.55,1.0),
               ncol=len(handles),frameon=False,fontsize=TEXT_SIZE,
               handlelength=1.8,handletextpad=.4,columnspacing=.9,
               title=r'GOLDEN, simple init, $h=1$',title_fontsize=TEXT_SIZE)
    unify_text(fig)
    save_figure(fig, OUTPUT/'gibbs_preparation', dpi=220)
    plt.close(fig)

if __name__=='__main__':main()
