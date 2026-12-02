"""Direct density MPO versus LPDO, using completed channel endpoints only."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):return json.loads(path.read_text())


def report(root):
    root=Path(root);settings=read(root/'settings.json');plan=read(root/'benchmark.json')
    reference=read(root/'reference/reference.json')
    selections=[]
    for path,marker,label,color in [(root,'complete.json',rf'Density MPO $\chi={settings["D"]}$','#0072B2')]:
        channels=sorted(c for c in (path/'channels').glob('*') if (c/marker).exists())
        if not channels:continue
        rows=[read(path/'initial.json')]+[read(c/'postcompression.json') for c in channels]
        assert [r['channel_index'] for r in rows]==list(range(len(rows)))
        if len(channels)<2*settings['rounds']:label+=f" (partial: {rows[-1]['paired_round']:g})"
        selections.append(dict(root=str(path),channels=len(channels),rows=rows,label=label,color=color))
    if not selections:return
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    fig.subplots_adjust(left=.075,right=.985,bottom=.10,top=.86,wspace=.34,hspace=.32)
    n=settings['L'];exact=reference['endpoints'];x=[r['paired_round'] for r in exact]
    getters=[lambda r:r['energy']/n,lambda r:r['particle_number']/n,lambda r:r['entropy']['renyi2_bits']]
    for ax,get,ylabel in zip(axes[0],getters,['Energy per site','Filling',r'$S_2(\rho_S)$ (bits)']):
        ax.plot(x,[get(r) for r in exact],color='black',label='Exact Gaussian (same Trotter steps)')
        ax.set_ylabel(ylabel)
    errors=[('energy_per_site',r'$|\Delta E|/L$'),('correlation_maximum',r'$\max_{ij}|\Delta C_{ij}|$'),
            ('renyi2_bits',r'$|\Delta S_2|$ (bits)')]
    for case in selections:
        rows=case['rows'];xm=[r['paired_round'] for r in rows]
        for ax,get in zip(axes[0],getters):
            ax.plot(xm,[get(r) for r in rows],color=case['color'],marker='o',ms=3,label=case['label'])
        for ax,(key,label) in zip(axes[1],errors):
            y=np.array([np.nan if r['errors'][key] is None else abs(r['errors'][key]) for r in rows[1:]])
            ax.semilogy(xm[1:],np.where(y>0,y,np.nan),color=case['color'],marker='o',ms=3)
            ax.set_ylabel(label)
    for i,ax in enumerate(axes.flat):
        ax.set(xlim=(0,settings['rounds']),xlabel='Paired round')
        ax.set_title(f'({chr(97+i)})',loc='left');ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.945),ncol=3,frameon=False)
    fig.suptitle('Direct density MPO and LPDO: identical fermionic bulk-bath protocol',y=.99)
    for ext in ('pdf','png'):fig.savefig(root/f'comparison.{ext}',dpi=180)
    plt.close(fig)
    costs=[]
    for c in selections:
        directory=Path(c['root']);steps=[];compressions=[]
        for row in c['rows'][1:]:
            index=row['channel_index'];channel=directory/'channels'/f"{index:03d}_{'forward' if index%2 else 'backward'}"
            steps.extend(read(p) for p in channel.glob('step_*.json'))
            compressions.append(read(channel/'compression.json'))
        peaks=[s.get(key) or 0 for s in steps for key in ('evolution_peak_cuda_gib','measurement_peak_cuda_gib')]
        peaks.extend(s.get(key) or 0 for s in compressions for key in ('compression_peak_allocated_gib','peak_cuda_allocated_gib'))
        costs.append(dict(root=c['root'],completed_channels=c['channels'],
            evolution_seconds=sum(s.get('evolution_seconds',0) for s in steps),
            compression_seconds=sum(s.get('seconds',0) for s in compressions),
            peak_allocated_cuda_gib=max(peaks,default=0),
            latest_endpoint_errors=c['rows'][-1]['errors']))
    payload=dict(snapshot_utc=datetime.now(timezone.utc).isoformat(),
        included=[dict(root=c['root'],completed_channels=c['channels'],last_paired_round=c['rows'][-1]['paired_round']) for c in selections],
        completed_channel_costs=costs,
        comparison='Matched model/filter/Trotter factors and initial state; bond caps are not a claim of equal runtime or memory')
    (root/'comparison_sources.json').write_text(json.dumps(payload,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    report(p.parse_args().root)
