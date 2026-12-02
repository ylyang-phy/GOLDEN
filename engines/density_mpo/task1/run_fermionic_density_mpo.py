"""Checkpointed direct density-MPO comparison with the fermionic LPDO grid."""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'code_clean')]
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from lpdo import portable
from lpdo.gpu_production import atomic_json, utc_now
from lpdo.gpu_lpdo import cuda_svd_driver_torch, active_cuda_svd_driver_torch
from lpdo.system_model import complex_filter, midpoint_times
from task1.fermionic_bulk import Model, build_free_mpo, factor_mpo
from task1 import density_mpo as mpo
from task1.fermionic_initial import density_mpo as initial_density_mpo


class PauseRequested(Exception):pass


def adopt_source(root,manifest_path):
    """Record a validated implementation change, while holding worker.lock."""
    expected=json.loads(manifest_path.read_text())
    for name,digest in expected.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('New source snapshot changed: '+name)
    old=json.loads((root/'SOURCE_SNAPSHOT.json').read_text())
    if old!=expected:
        archive=root/'source_transitions';archive.mkdir(exist_ok=True)
        atomic_json(archive/f'{time.time_ns()}.json',dict(utc=utc_now(),
            previous_source_manifest=old,new_source_manifest=expected,new_source_root=str(ROOT),
            checkpoint_status=json.loads((root/'status.json').read_text()),
            reason='Use exact CUDA gesvd in zip-up, variational updates and trace compression; retain physical-index slicing, objective, cutoffs and bond caps'))
        atomic_json(root/'SOURCE_SNAPSHOT.json',expected)
    settings=json.loads((root/'settings.json').read_text())
    settings['checkpoint_interval']=1
    atomic_json(root/'settings.json',settings)
    benchmark=json.loads((root/'benchmark.json').read_text())
    benchmark.update(source_snapshot=str(ROOT),
        svd_driver='gesvd',svd_method='Exact reduced SVD, with local CPU fallback on CUDA convergence failure',
        overlap_contraction='Exact physical-index slices; 64 MiB target per slice, minimum one physical index',
        checkpoints='Every completed evolution step; latest joint state and latest completed channel retained')
    atomic_json(root/'benchmark.json',benchmark)


def save(path,cores,**metadata):
    temporary=path.with_suffix('.tmp')
    torch.save(dict(cores=[a.cpu() for a in cores],**metadata),temporary)
    temporary.replace(path)


def load(path,device):
    data=torch.load(path,map_location=device,weights_only=False)
    return data['cores'],data


def run(root,pilot_steps=0):
    settings=portable.Settings(**json.loads((root/'settings.json').read_text()))
    benchmark=json.loads((root/'benchmark.json').read_text())
    if settings.dtype!='complex128' or settings.jx!=settings.jy or any(
            (settings.jz,settings.hx,settings.hy,settings.hz)):
        raise ValueError('Expected complex128 and the same field-free XX model')
    if shutil.disk_usage(root).free < benchmark.get('minimum_free_disk_gib',4)*2**30:
        raise OSError('Insufficient free disk for atomic MPO checkpoints')
    for name,expected in json.loads((root/'SOURCE_SNAPSHOT.json').read_text()).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('Frozen source changed: '+name)
    torch.set_num_threads(settings.cpu_threads)
    torch.manual_seed(settings.seed)
    cuda=str(settings.device).startswith('cuda')
    if cuda:torch.cuda.set_per_process_memory_fraction(.88)
    started=time.perf_counter()
    def status(**fields):
        row=dict(utc=utc_now(),pid=os.getpid(),elapsed_seconds=time.perf_counter()-started,
                 svd_driver=active_cuda_svd_driver_torch() if cuda else 'cpu_lapack',**fields)
        atomic_json(root/'status.json',row);print(json.dumps(row),flush=True)
    def stop():
        if (root/'STOP_REQUEST').exists():raise PauseRequested()
    status(stage='building_operators')
    model=Model(L=settings.L,J=settings.jx,alpha=settings.alpha,tau=settings.tau,
                coupling=benchmark.get('coupling','hopping'))
    free=build_free_mpo(model)
    amplitudes=complex_filter(midpoint_times(settings),settings)
    reference=json.loads((root/'reference/reference.json').read_text())
    correlations=np.load(root/'reference/correlations.npz')
    def observe(state,path,channel,step,*,paired,stage):
        before=time.perf_counter()
        if cuda:torch.cuda.empty_cache()
        values,c=mpo.observe(state,paired=paired,J=model.J)
        if paired:
            exact=reference['steps'][(channel-1)*len(amplitudes)+step-1]
            ec=correlations['steps'][channel-1,step]
        else:
            exact=reference['endpoints'][channel];ec=correlations['endpoints'][channel]
        s2=values['entropy']['renyi2_bits']
        values.update(channel_index=channel,step=step,stage=stage,
            paired_round=(channel-1)/2+step/(2*len(amplitudes)) if paired else channel/2,
            reference=exact,errors=dict(energy=values['energy']-exact['energy'],
                energy_per_site=(values['energy']-exact['energy'])/settings.L,
                particle_number=values['particle_number']-exact['particle_number'],
                renyi2_bits=s2-exact['entropy']['renyi2_bits'] if s2 is not None else None,
                correlation_maximum=float(np.max(np.abs(c-ec))),
                correlation_frobenius=float(np.linalg.norm(c-ec)),
                zz_maximum=float(np.max(np.abs(np.array(values['zz_correlations'])-exact['zz_correlations'])))),
            measurement_seconds=time.perf_counter()-before)
        atomic_json(path,values)
        temp=path.with_suffix('.npz.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,correlation=c,exact_correlation=ec)
        temp.replace(path.with_suffix('.npz'))
        return values
    initial_state=benchmark.get('initial_state','maximally_mixed')
    if initial_state=='I / 2**40':initial_state='maximally_mixed'
    system=initial_density_mpo(settings.L,initial_state,device=settings.device)
    if not (root/'initial.json').exists():observe(system,root/'initial.json',0,0,paired=False,stage='initial')
    last_channel=0
    if (root/'completed.pt').exists():
        system,metadata=load(root/'completed.pt',settings.device)
        last_channel=metadata['channel_index']
        # The atomic state save precedes the completion marker. Repair that
        # final metadata operation if a process died between the two writes.
        last=root/'channels'/f"{last_channel:03d}_{'forward' if last_channel%2 else 'backward'}"
        atomic_json(last/'complete.json',dict(channel_index=last_channel,step=len(amplitudes)))
        (last/'checkpoint.pt').unlink(missing_ok=True)
    for channel in range(1,2*settings.rounds+1):
        if channel<=last_channel:continue
        stop();direction='forward' if channel%2 else 'backward'
        directory=root/'channels'/f'{channel:03d}_{direction}';directory.mkdir(parents=True,exist_ok=True)
        if (directory/'checkpoint.pt').exists():
            state,metadata=load(directory/'checkpoint.pt',settings.device);completed=metadata['step']
        else:state=mpo.attach_baths(system);completed=0
        values=amplitudes if channel%2 else amplitudes[::-1]
        for step,g in enumerate(values,1):
            if step<=completed:continue
            stop();status(stage='evolution',channel_index=channel,direction=direction,step=step)
            if cuda:torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            operator=factor_mpo(free,g,model,adjoint=channel%2==0,device=settings.device)
            superoperator=mpo.conjugation_mpo(operator)
            before=time.perf_counter()
            state,diagnostic=mpo.evolve(state,superoperator,max_bond=settings.D,
                sweeps=settings.spatial_sweeps,cutoff=settings.cutoff,
                zipup_cutoff=settings.zipup_cutoff,workspace_gib=settings.workspace_gib)
            if cuda:torch.cuda.synchronize()
            row=dict(step=step,channel_index=channel,direction=direction,
                evolution_seconds=time.perf_counter()-before,diagnostic=diagnostic,
                normalized_hs_infidelity=diagnostic['normalized_hs_infidelity'],
                evolution_peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if cuda else None)
            del operator,superoperator
            if step==len(values):
                status(stage='physical_measurement',channel_index=channel,direction=direction,step=step)
                measured=observe(state,directory/f'observation_{step:03d}.json',channel,step,paired=True,stage='evolution')
                row['measurement_seconds']=measured['measurement_seconds']
                row['measurement_peak_cuda_gib']=torch.cuda.max_memory_allocated()/2**30 if cuda else None
            atomic_json(directory/f'step_{step:03d}.json',row)
            if step==1 or step%settings.checkpoint_interval==0 or step==len(values) or pilot_steps:
                save(directory/'checkpoint.pt',state,step=step,channel_index=channel)
            status(stage='step_complete',channel_index=channel,direction=direction,step=step,
                   seconds=row['evolution_seconds'],normalized_hs_infidelity=row['normalized_hs_infidelity'])
            if pilot_steps and channel==1 and step>=pilot_steps:
                status(stage='pilot_complete',channel_index=channel,step=step);return
        stop();status(stage='bath_trace_compression',channel_index=channel,direction=direction)
        atomic_json(directory/'precompression.json',json.loads((directory/f'observation_{len(values):03d}.json').read_text()))
        if cuda:torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        target,system,info=mpo.compress_trace(state,max_bond=settings.D,cutoff=settings.cutoff)
        info['peak_cuda_allocated_gib']=torch.cuda.max_memory_allocated()/2**30 if cuda else None
        atomic_json(directory/'compression.json',info)
        after=observe(system,directory/'postcompression.json',channel,len(values),paired=False,stage='postcompression')
        exact_f=None
        if model.coupling=='majorana':
            from task1.majorana_bulk import normal_anomalous
            _,exact_f=normal_anomalous(correlations['majorana_endpoints'][channel])
        atomic_json(directory/'local_physical_audit.json',mpo.local_audit(target,system,correlations['endpoints'][channel],exact_f))
        save(root/'completed.pt',system,step=len(values),channel_index=channel)
        atomic_json(directory/'complete.json',dict(channel_index=channel,step=len(values)))
        (directory/'checkpoint.pt').unlink(missing_ok=True)
        status(stage='channel_complete',channel_index=channel,paired_round=channel/2,
               energy=after['energy'],renyi2_bits=after['entropy']['renyi2_bits'])
        del target,state
        from task1.report_density_mpo import report
        report(root)
    status(stage='complete',completed_channels=2*settings.rounds)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--pilot-steps',type=int,default=0)
    p.add_argument('--source-manifest',type=Path)
    args=p.parse_args();root=args.root.resolve()
    with (root/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if args.source_manifest:adopt_source(root,args.source_manifest)
            with threadpool_limits(limits=1), cuda_svd_driver_torch('gesvd'):
                run(root,args.pilot_steps)
        except PauseRequested:
            atomic_json(root/'status.json',dict(stage='paused',utc=utc_now(),reason='STOP_REQUEST'))
        except BaseException as error:
            atomic_json(root/'FAILED.json',dict(error=str(error),traceback=traceback.format_exc(),utc=utc_now()))
            raise
