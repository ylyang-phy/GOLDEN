"""Endpoint-only reporting for the local-disentangler cooling comparison."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lpdo.gpu_production import atomic_json


def report(root):
    root=Path(root)
    read=lambda p: json.loads(p.read_text())
    settings=read(root/'settings.json')
    exact=read(root/'reference/reference.json')['endpoints']
    folders=[p for p in sorted((root/'channels').glob('*')) if (p/'complete.json').exists()]
    rows=[read(root/'initial.json')]+[read(p/'postcompression.json') for p in folders]
    fits=[read(p/'compression.json') for p in folders]
    summary=dict(method='ipd2_sequential_h2_coupled',completed_channels=len(folders),
                 requested_channels=2*settings['rounds'],complete=len(folders)==2*settings['rounds'],
                 latest=rows[-1],compression=[dict(channel_index=i+1,passes=f['passes_completed'],
                 relative_cost=f['relative_cost'],
                 initial_relative_cost=f['initial_relative_cost'],stop_reason=f['stop_reason'])
                 for i,f in enumerate(fits)])
    atomic_json(root/'SUMMARY.json',summary)
    fig,axes=plt.subplots(1,2,figsize=(8,3.3),layout='constrained')
    color={50:'#0072B2',100:'#D62728'}.get(settings['D'],'#0072B2')
    x=[r['paired_round'] for r in rows]
    for ax,key,divisor,label in ((axes[0],'energy',settings['L'],'Energy per site'),
                                 (axes[1],'entropy',1,'System Renyi-2 entropy (bits)')):
        value=lambda r: (r[key]['renyi2_bits'] if key=='entropy' else r[key])/divisor
        ax.plot([r['paired_round'] for r in exact],[value(r) for r in exact],'k-',lw=.8,label='Exact, same Trotter steps')
        ax.plot(x,[value(r) for r in rows],color=color,ls='-.',marker='x',ms=3,lw=.8,label='IPD2 + sequential coupled polar')
        ax.set(xlabel='Paired round',ylabel=label,xlim=(0,settings['rounds']))
        ax.grid(alpha=.2);ax.legend(fontsize=7)
    plots=root/'plots';plots.mkdir(exist_ok=True)
    for suffix in ('png','pdf'):fig.savefig(plots/f'benchmark.{suffix}',dpi=170)
    plt.close(fig)
    return summary
