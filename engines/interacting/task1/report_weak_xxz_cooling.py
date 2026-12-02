"""Compare completed backward endpoints with the local note's energy table."""
import csv
import json
import os
from pathlib import Path
from datetime import datetime, timezone

import numpy as np


def report(root):
    root = Path(root)
    reference = json.loads((root/'comparison_reference.json').read_text())
    settings = json.loads((root/'settings.json').read_text())
    endpoints = []
    for directory in sorted((root/'channels').glob('*')):
        if (directory/'complete.pt').exists():
            endpoints.append(json.loads((directory/'postcompression.json').read_text()))
    backward = {int(x['paired_round']): x for x in endpoints if x['direction']=='backward'}
    rows = []
    for row in reference['energy_table']:
        item = dict(round=row['round'], reference_energy_density=row['energy_density'],
                    lpdo_energy_density=None, lpdo_excess_energy_density=None,
                    differences_from_reference=None, status='pending')
        if row['round'] in backward:
            actual = backward[row['round']]
            item.update(lpdo_energy_density=actual['energy_density'],
                        lpdo_excess_energy_density=actual['excess_energy_density'],
                        differences_from_reference={k:actual['energy_density']-v
                                                    for k,v in row['energy_density'].items()},
                        status='complete')
        rows.append(item)
    if not reference['energy_table']:
        rows=[dict(round=n,reference_energy_density={},
                   lpdo_energy_density=row['energy_density'],
                   lpdo_excess_energy_density=row['excess_energy_density'],
                   differences_from_reference=None,status='complete')
              for n,row in sorted(backward.items())]
    result = dict(updated_utc=datetime.now(timezone.utc).isoformat(),
                  completed_channels=len(endpoints), requested_channels=2*settings['rounds'],
                  reference_source=reference['source'], rows=rows,
                  reference_is_exact=False, reference_rounding_half_width=5e-6,
                  comparison=('Energy density after each completed forward/backward pair; '
                              'differences use the rounded, coefficient-truncated note values'
                              if reference['energy_table'] else
                              'Energy trajectory with a DMRG ground-state baseline; no cooling reference for these parameters'))
    tmp=root/'comparison.json.tmp';tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(root/'comparison.json')
    tmp=root/'comparison.csv.tmp'
    with tmp.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['round','note_eps_1e-5','note_eps_1e-6','note_eps_1e-7',
                                              'LPDO_E_per_site','LPDO_excess_E_per_site',
                                              'LPDO_minus_note_1e-5','LPDO_minus_note_1e-6','LPDO_minus_note_1e-7'])
        for row in rows:
            delta=row['differences_from_reference'] or {}
            writer.writerow([row['round'],*[row['reference_energy_density'].get(key) for key in ('1e-5','1e-6','1e-7')],
                             row['lpdo_energy_density'],row['lpdo_excess_energy_density'],
                             *[delta.get(key) for key in ('1e-5','1e-6','1e-7')]])
    tmp.replace(root/'comparison.csv')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':9})
    fig,axes=plt.subplots(1,2,figsize=(7.0,2.9))
    ground=reference['ground_energy']/reference['parameters']['L']
    for key,color in [('1e-5','#56B4E9'),('1e-6','#0072B2'),('1e-7','#332288')]:
        if not reference['energy_table']:break
        x=[x['round'] for x in reference['energy_table']]
        y=np.array([x['energy_density'][key] for x in reference['energy_table']])
        axes[0].plot(x,y,'s--',ms=3,lw=.9,color=color,label=rf'Note $\varepsilon={key}$')
        axes[1].plot(x,y-ground,'s--',ms=3,lw=.9,color=color)
    initial=-settings['jz']*(settings['L']-1)/settings['L']
    x=[0.]+[p['paired_round'] for p in endpoints];y=np.array([initial]+[p['energy_density'] for p in endpoints])
    axes[0].plot(x,y,'o-',ms=3,color='#D55E00',label=f"LPDO ({settings['D']},{settings['K']})" if endpoints else 'LPDO pending')
    axes[1].plot(x,y-ground,'o-',ms=3,color='#D55E00')
    axes[0].axhline(ground,color='.5',ls=':',lw=1,
                   label=reference.get('ground_energy_label','DMRG ground state (note)'))
    axes[0].set(ylabel=r'$E/L$',xlabel='Paired round',xlim=(0,settings['rounds']))
    axes[1].set(ylabel=r'$(E-E_0)/L$',xlabel='Paired round',xlim=(0,settings['rounds']),yscale='log')
    for ax in axes:ax.grid(alpha=.2)
    axes[0].legend(fontsize=6.5,frameon=False);fig.tight_layout()
    for suffix in ('pdf','png'):
        tmp=root/f'.energy_comparison_{os.getpid()}.{suffix}';fig.savefig(tmp,dpi=180,bbox_inches='tight');tmp.replace(root/f'energy_comparison.{suffix}')
    plt.close(fig)
    return result
