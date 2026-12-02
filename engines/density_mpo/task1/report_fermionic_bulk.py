"""Refresh measured LPDO/analytic-reference plots without extrapolating data."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):return json.loads(path.read_text())


def report(root):
    root=Path(root);plots=root/'plots';plots.mkdir(exist_ok=True)
    settings=read(root/'settings.json');reference=read(root/'reference/reference.json')
    adaptive=(root/'adaptive_policy.json').exists()
    exact=reference['endpoints'];n=settings['L']
    measured=[read(root/'initial.json')] if (root/'initial.json').exists() else []
    complete=[];evolution=[];compression=[];local=[];intra=[];decisions=[]
    for directory in sorted((root/'channels').glob('*')) if (root/'channels').exists() else []:
        decisions.extend(dict(channel_index=int(directory.name.split('_')[0]),**read(p))
                         for p in sorted(directory.glob('attempts/*/energy_guard.json')))
        rows=[read(p) for p in sorted(directory.glob('step_*.json'))]
        if rows:evolution.append(dict(channel_index=rows[0]['channel_index'],steps=len(rows),
            infidelity_sum=sum(r['evolution_infidelity'] for r in rows),
            infidelity_max=max(r['evolution_infidelity'] for r in rows),
            seconds=sum(r['evolution_seconds'] for r in rows)))
        intra.extend(read(p) for p in sorted(directory.glob('observation_*.json')))
        if (directory/'complete.pt').exists() and (directory/'postcompression.json').exists():
            row=read(directory/'postcompression.json');measured.append(row)
            complete.append(row['channel_index'])
            fit=read(directory/'compression.json')
            compression.append(dict(channel_index=row['channel_index'],relative_cost=fit['relative_cost'],
                converged=fit['converged'],cycles=fit['polar_passes'],seconds=fit['seconds'],K=fit.get('K',settings['K'])))
            local.append(dict(channel_index=row['channel_index'],**read(directory/'local_physical_audit.json')))
    summary=dict(completed_channels=len(complete),requested_channels=2*settings['rounds'],
        complete=len(complete)==2*settings['rounds'],initial_system_entropy_bits=exact[0]['entropy']['renyi2_bits'],
        evolution=evolution,compression=compression,local_physical_errors=local,
        adaptive_K=adaptive,energy_guard_decisions=decisions,
        initial=measured[0] if measured else None,latest=measured[-1] if measured else None)
    (root/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    x=[r['paired_round'] for r in exact];xm=[r['paired_round'] for r in measured]
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for ax,key,label,divisor in [(axes[0,0],'energy','System energy per site',n),
                                (axes[0,1],'particle_number','System filling',n)]:
        ax.plot(x,[r[key]/divisor for r in exact],'k-',label='Exact Gaussian, same Trotter steps')
        ax.plot(x[1:],[r['continuum'][key]/divisor for r in exact[1:]],'--',color='tab:orange',label='Continuous-time reference')
        if measured:ax.plot(xm,[r[key]/divisor for r in measured],'o-',color='tab:blue',label='LPDO after compression',ms=4)
        ax.set_ylabel(label)
    axes[1,0].plot(x,[r['entropy']['renyi2_bits'] for r in exact],'k-',label='Exact Gaussian')
    if measured:axes[1,0].plot(xm,[r['entropy']['renyi2_bits'] for r in measured],'o-',color='tab:blue',label='LPDO, direct purity',ms=4)
    axes[1,0].set_ylabel('Global system Rényi-2 entropy (bits)')
    for key,label,color in [('energy_per_site','Energy per site','tab:blue'),('renyi2_bits','S₂ (bits)','tab:green'),
                           ('correlation_maximum','Maximum |ΔCᵢⱼ|','tab:red')]:
        if measured:axes[1,1].semilogy(xm,[max(1e-16,abs(r['errors'][key])) for r in measured], 'o-',color=color,label=label,ms=4)
    axes[1,1].set_ylabel('Absolute error against Trotter reference')
    for ax in axes.flat:ax.set_xlabel('Paired round');ax.grid(alpha=.25);ax.legend(fontsize=8);ax.set_xlim(0,settings['rounds'])
    kraus_label='adaptive K=2–16' if adaptive else f'K={settings["K"]}'
    fig.suptitle(f'Quadratic bulk bath, L={n}, D={settings["D"]}, {kraus_label}; {len(complete)}/{2*settings["rounds"]} channels complete')
    for extension in ('png','pdf'):fig.savefig(plots/f'benchmark.{extension}',dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    ex=reference['steps'];xi=[r['paired_round'] for r in ex]
    for ax,key,title in [(axes[0],'entropy','Global system density matrix'),(axes[1],'joint_entropy','Joint system + current baths')]:
        ax.plot(xi,[r[key]['renyi2_bits'] for r in ex],color='k',label='Exact Gaussian')
        if intra:ax.plot([r['paired_round'] for r in intra],[r[key]['renyi2_bits'] for r in intra],'o',ms=3,label='LPDO, direct purity')
        if key=='entropy' and measured:ax.plot(xm,[r[key]['renyi2_bits'] for r in measured],'s',ms=4,fillstyle='none',label='After compression')
        ax.set(xlabel='Paired round',ylabel='Rényi-2 entropy (bits)',title=title,xlim=(0,settings['rounds']))
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    for extension in ('png','pdf'):fig.savefig(plots/f'global_entropy.{extension}',dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
    if evolution:axes[0].plot([r['channel_index']/2 for r in evolution],[r['infidelity_sum'] for r in evolution],'o-')
    axes[0].set(ylabel='Sum of step purification infidelities',title='Evolution diagnostic')
    if compression:axes[1].semilogy([r['channel_index']/2 for r in compression],[max(1e-16,r['relative_cost']) for r in compression],'o-')
    axes[1].axhline(settings['mpu_tolerance'],ls=':',c='k');axes[1].set(ylabel='Relative squared purification loss',title='Bath compression')
    for key,label in [('precompression_reference_mean','Before compression vs exact'),
                      ('postcompression_reference_mean','After compression vs exact'),
                      ('compression_induced_mean','Compression change')]:
        if local:axes[2].plot([r['channel_index']/2 for r in local],[r[key] for r in local],'o-',label=label)
    axes[2].set(ylabel='Mean adjacent-pair trace distance',title='Local physical accuracy')
    if local:axes[2].legend(fontsize=8)
    for ax in axes:ax.set_xlabel('Paired round');ax.grid(alpha=.25);ax.set_xlim(0,settings['rounds'])
    for extension in ('png','pdf'):fig.savefig(plots/f'errors.{extension}',dpi=170)
    plt.close(fig)
    if complete:
        channel=complete[-1];directory=next(p for p in (root/'channels').glob(f'{channel:03d}_*'))
        matrices=np.load(directory/'postcompression.npz');c=matrices['correlation'];ce=matrices['exact_correlation']
        fig,axes=plt.subplots(1,3,figsize=(13,4.3),layout='constrained')
        scale=max(np.max(np.abs(ce.real)),np.max(np.abs(c.real)))
        for ax,matrix,title in zip(axes[:2],[ce,c],['Exact Gaussian: Re C','LPDO: Re C']):
            im=ax.imshow(matrix.real,cmap='coolwarm',vmin=-scale,vmax=scale,origin='lower');ax.set_title(title)
        fig.colorbar(im,ax=list(axes[:2]),shrink=.8)
        im=axes[2].imshow(np.abs(c-ce),cmap='magma',origin='lower',vmin=0);axes[2].set_title('|C(LPDO) − C(exact)|')
        fig.colorbar(im,ax=axes[2],shrink=.8)
        for ax in axes:ax.set(xlabel='System site j',ylabel='System site i')
        fig.suptitle(f'After channel {channel}, paired round {channel/2:g}')
        for extension in ('png','pdf'):fig.savefig(plots/f'correlation_latest.{extension}',dpi=170)
        plt.close(fig)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    print(json.dumps(report(p.parse_args().root),indent=2))
