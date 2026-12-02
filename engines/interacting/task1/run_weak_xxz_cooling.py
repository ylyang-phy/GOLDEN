"""Checkpointed LPDO reproduction of the L20 weakly interacting cooling note."""
from dataclasses import asdict
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'code_clean'),str(ROOT/'task1')]
import torch
from threadpoolctl import threadpool_limits
from lpdo import portable
from lpdo.gpu_production import atomic_json,utc_now
from lpdo.gpu_lpdo import (attach_paired_zero_baths_torch,
    variational_compress_mpo_two_site_torch,cuda_svd_driver_torch)
from lpdo.system_model import midpoint_times,complex_filter
from task1.benchmark_evolution_mpu import save,load
from task1.fermionic_bulk import factor_mpo,fermionic_fold
from task1.fermionic_initial import purification
from task1.sequential_coupled_adapter import compress_joint
from task1.run_fermionic_bulk_adaptive import link_checkpoint
from task1.weak_xxz_cooling import Model,build_system_mpo,energy_observables
from task1.report_weak_xxz_cooling import report


class PauseRequested(Exception):pass


def run(root, pilot_steps=0):
    root=Path(root)
    settings=portable.Settings(**json.loads((root/'settings.json').read_text()))
    settings.validate();portable.bulk_config(settings).validate()
    if settings.jx!=settings.jy or any((settings.hx,settings.hy,settings.hz)):
        raise ValueError('This benchmark uses XXZ without onsite fields')
    if settings.K<2 or settings.mpu_optimizer!='polar' or settings.mpu_depth!=2:
        raise ValueError('Expected K>=2 and two sequential rows of coupled polar compression')
    for name,digest in json.loads((root/'SOURCE_SNAPSHOT.json').read_text()).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Frozen source changed: '+name)
    torch.set_num_threads(settings.cpu_threads);torch.manual_seed(settings.seed)
    cuda=str(settings.device).startswith('cuda')
    if cuda:torch.cuda.set_per_process_memory_fraction(settings.maximum_cuda_fraction)
    began=time.perf_counter()
    def status(stage,**fields):
        record=dict(stage=stage,utc=utc_now(),pid=os.getpid(),elapsed_seconds=time.perf_counter()-began,**fields)
        atomic_json(root/'status.json',record);print(json.dumps(record),flush=True)
    def stop_check():
        if (root/'STOP_REQUEST').exists():raise PauseRequested()
    status('building_operators')
    model=Model(L=settings.L,J=settings.jx,Jz=settings.jz,alpha=settings.alpha,tau=settings.tau)
    free=build_system_mpo(model);amplitudes=complex_filter(midpoint_times(settings),settings)
    forward=[factor_mpo(free,g,model,device=settings.device) for g in amplitudes]
    backward=[[a.conj().permute(0,1,3,2).contiguous() for a in op] for op in forward[::-1]]
    atomic_json(root/'operators.json',dict(model=asdict(model),steps=len(forward),
        midpoint_times=midpoint_times(settings).tolist(),
        maximum_mpo_bond=max(a.shape[1] for op in forward for a in op),
        order='Forward: increasing midpoints; backward: reverse factors with literal adjoints'))
    def observe(state,path,channel,*,paired,stage):
        t=time.perf_counter()
        result=energy_observables(state,model,paired=paired,ground_energy=settings.ground_energy)
        result.update(channel_index=channel,paired_round=channel/2,
                      direction=('initial' if channel==0 else 'forward' if channel%2 else 'backward'),
                      stage=stage,measurement_seconds=time.perf_counter()-t)
        atomic_json(path,result);return result
    system,parities=purification(settings.L,'neel',device=settings.device)
    if not (root/'initial.json').exists():
        initial=observe(system,root/'initial.json',0,paired=False,stage='initial')
        if abs(initial['energy']+settings.jz*(settings.L-1))>1e-12:
            raise FloatingPointError('Initial Neel energy does not match the note convention')
    for channel in range(1,2*settings.rounds+1):
        stop_check();direction='forward' if channel%2 else 'backward'
        directory=root/'channels'/f'{channel:03d}_{direction}';directory.mkdir(parents=True,exist_ok=True)
        if (directory/'complete.json').exists() and not (directory/'complete.pt').exists():continue
        if (directory/'complete.pt').exists():
            system,meta=load(directory/'complete.pt',settings.device);parities=meta['kraus_parities'];continue
        operators=forward if channel%2 else backward
        if (directory/'checkpoint.pt').exists():
            state,meta=load(directory/'checkpoint.pt',settings.device);completed=meta['step'];parities=meta['kraus_parities']
        else:state=attach_paired_zero_baths_torch(system);completed=0
        for step,operator in enumerate(operators,1):
            if step<=completed:continue
            stop_check();status('evolution',channel_index=channel,direction=direction,step=step)
            if cuda:torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            with cuda_svd_driver_torch('gesvd' if cuda else None):
                state,diag=variational_compress_mpo_two_site_torch(state,operator,
                    max_bond=settings.D,sweeps=settings.spatial_sweeps,relative_cutoff=settings.cutoff,
                    global_check=True,maximum_workspace_bytes=int(settings.workspace_gib*2**30),
                    zipup_max_bond=int(1.5*settings.D),zipup_relative_cutoff=settings.zipup_cutoff)
            if cuda:torch.cuda.synchronize()
            row=dict(step=step,channel_index=channel,direction=direction,
                evolution_seconds=time.perf_counter()-t,evolution_infidelity=diag.final_normalized_infidelity,
                diagnostic=asdict(diag),evolution_kernel='layered_two_site_qr_gesvd',
                cuda_svd_driver='gesvd' if cuda else None,
                peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if cuda else None)
            atomic_json(directory/f'step_{step:03d}.json',row)
            save(directory/'checkpoint.pt',state,step=step,channel_index=channel,kraus_parities=parities)
            status('step_complete',channel_index=channel,step=step,infidelity=row['evolution_infidelity'])
            if pilot_steps and channel==1 and step>=pilot_steps:
                status('pilot_complete',channel_index=channel,step=step);return
        link_checkpoint(directory/'checkpoint.pt',directory/'pretrace.pt')
        status('endpoint_measurement',channel_index=channel,direction=direction)
        before=observe(state,directory/'pretrace.json',channel,paired=True,stage='before_trace')
        source=fermionic_fold(state)
        traced=observe(source,directory/'precompression.json',channel,paired=False,stage='after_exact_trace')
        discrepancy=abs(traced['energy']-before['energy'])
        atomic_json(directory/'trace_validation.json',dict(energy_difference=discrepancy,source_truncated=False))
        if discrepancy>1e-8*max(1.,abs(before['energy'])):
            raise FloatingPointError('Exact fermionic bath trace changed the system energy')
        del source
        def progress(row):
            atomic_json(directory/'compression_progress.json',dict(utc=utc_now(),**row))
            if row.get('cycle',0)%10==0 and row.get('stage')=='candidate_als':
                status('bath_compression',channel_index=channel,direction=direction,
                       cycle=row['cycle'],loss=row['best_relative_cost'])
            stop_check()
        stop_check();status('bath_compression',channel_index=channel,direction=direction)
        if all((directory/name).exists() for name in ('compressed.pt','compression.json','compression_circuit.pt')):
            system,meta=load(directory/'compressed.pt',settings.device);parities=meta['kraus_parities']
        else:
            old_parities=parities
            if cuda:torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            system,circuit,parities,info=compress_joint(state,old_parities,settings,progress)
            if info.get('numerical_failure') is not None:
                raise FloatingPointError(str(info['numerical_failure']))
            info.update(source_truncated=False,fermionic_trace=True,
                        peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if cuda else None)
            atomic_json(directory/'compression.json',info)
            save(directory/'compressed.pt',system,channel_index=channel,kraus_parities=parities)
            payload=dict(gates=[g.cpu() for g in circuit.gates],embeddings=[e.cpu() for e in circuit.embeddings],
                         bonds=circuit.bonds,jw_mpu_bond=2,old_kraus_parities=old_parities,output_kraus_parities=parities)
            temp=directory/'compression_circuit.tmp';torch.save(payload,temp);temp.replace(directory/'compression_circuit.pt')
            del circuit
        after=observe(system,directory/'postcompression.json',channel,paired=False,stage='after_compression')
        atomic_json(directory/'compression_energy_change.json',dict(
            before=traced['energy'],after=after['energy'],change=after['energy']-traced['energy'],
            change_per_site=(after['energy']-traced['energy'])/settings.L))
        link_checkpoint(directory/'compressed.pt',directory/'complete.pt')
        from retention import complete_channel
        complete_channel(root,directory)
        report(root)
        status('channel_complete',channel_index=channel,paired_round=channel/2,energy=after['energy'],energy_density=after['energy_density'])
        del state
    report(root);status('complete',completed_channels=2*settings.rounds)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--pilot-steps',type=int,default=0);args=parser.parse_args();root=args.root.resolve()
    with (root/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            with threadpool_limits(limits=1):run(root,args.pilot_steps)
        except PauseRequested:
            atomic_json(root/'status.json',dict(stage='paused',utc=utc_now(),resume='Saved evolution checkpoint; interrupted compression restarts from pretrace'))
        except BaseException as exc:
            atomic_json(root/'FAILED.json',dict(error=str(exc),traceback=traceback.format_exc(),utc=utc_now()))
            atomic_json(root/'status.json',dict(stage='failed',utc=utc_now(),error=str(exc)))
            raise
