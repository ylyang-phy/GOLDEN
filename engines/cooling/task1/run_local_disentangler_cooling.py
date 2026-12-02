"""Free-fermion cooling with bounded local Renyi-2 disentangling and Kraus SVD."""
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
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from lpdo import portable
from lpdo.gpu_production import atomic_json, utc_now
from lpdo.gpu_lpdo import attach_paired_zero_baths_torch, variational_compress_mpo_two_site_torch, cuda_svd_driver_torch
from lpdo.system_model import midpoint_times, complex_filter
from lpdo.collision_lpdo import LocalMeasurements
from task1.benchmark_evolution_mpu import save, load
from task1.fermionic_bulk import (Model, build_free_mpo, factor_mpo,
    parity_reorder, fermionic_fold, physical_observables)
from task1.sequential_coupled_adapter import compress, Options
from task1.run_fermionic_bulk_adaptive import link_checkpoint
from task1.fermionic_initial import purification as initial_purification


class PauseRequested(Exception):pass


def gaussian_pair(c, i, anomalous=None):
    n,m=float(c[i,i].real),float(c[i+1,i+1].real)
    f=0j if anomalous is None else anomalous[i,i+1]
    double=n*m-abs(c[i,i+1])**2+abs(f)**2
    rho=np.diag([1-n-m+double,m-double,n-double,double]).astype(complex)
    rho[1,2]=c[i+1,i];rho[2,1]=c[i,i+1]
    rho[3,0]=-f;rho[0,3]=-f.conjugate()
    return rho


def local_audit(before, after, exact_c, exact_f=None):
    indices=sorted({max(0,min(i,len(before)-2)) for i in
                    (0,len(before)//4,len(before)//2-1,3*len(before)//4,len(before)-2)})
    before_cache=LocalMeasurements(before);after_cache=LocalMeasurements(after)
    result=dict(bonds_zero_based=indices,precompression_reference_distances=[],
                postcompression_reference_distances=[],compression_induced_distances=[])
    def distance(x,y):
        d=x-y;return float(torch.linalg.eigvalsh((d+d.mH)/2).abs().sum()/2)
    for i in indices:
        a=before_cache.rdm((i,i+1));b=after_cache.rdm((i,i+1))
        exact=torch.as_tensor(gaussian_pair(exact_c,i,exact_f),dtype=a.dtype,device=a.device)
        result['precompression_reference_distances'].append(distance(a,exact))
        result['postcompression_reference_distances'].append(distance(b,exact))
        result['compression_induced_distances'].append(distance(a,b))
    for name in ('precompression_reference','postcompression_reference','compression_induced'):
        values=result[name+'_distances'];result[name+'_mean']=sum(values)/len(values);result[name+'_max']=max(values)
    result['scope']='Adjacent two-system-site physical density matrices; trace distance includes 1/2'
    return result


def run(root,pilot_steps=0):
    settings=portable.Settings(**json.loads((root/'settings.json').read_text()))
    config=portable.bulk_config(settings);config.validate()
    if settings.jx!=settings.jy or settings.jz or settings.hx or settings.hy or settings.hz:
        raise ValueError('Quadratic benchmark requires XX couplings and zero configured fields')
    options=Options(**json.loads((root/'compression_options.json').read_text()))
    if settings.K<2:
        raise ValueError('Expected Kraus cap at least two')
    for name, expected in json.loads((root/'SOURCE_SNAPSHOT.json').read_text()).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('Frozen source changed: '+name)
    torch.set_num_threads(settings.cpu_threads);torch.manual_seed(settings.seed)
    cuda=str(settings.device).startswith('cuda')
    if cuda:torch.cuda.set_per_process_memory_fraction(.88)
    began=time.perf_counter()
    def status(**fields):
        record=dict(utc=utc_now(),pid=os.getpid(),elapsed_seconds=time.perf_counter()-began,**fields)
        atomic_json(root/'status.json',record);print(json.dumps(record),flush=True)
    def stop_check():
        if (root/'STOP_REQUEST').exists():raise PauseRequested()
    status(stage='building_operators')
    benchmark=json.loads((root/'benchmark.json').read_text())
    model=Model(L=settings.L,J=settings.jx,alpha=settings.alpha,tau=settings.tau,
                coupling=benchmark.get('coupling','hopping'))
    free=build_free_mpo(model)
    amplitudes=complex_filter(midpoint_times(settings),settings)
    forward=[factor_mpo(free,g,model,device=settings.device) for g in amplitudes]
    backward=[[a.conj().permute(0,1,3,2).contiguous() for a in operator] for operator in forward[::-1]]
    atomic_json(root/'operators.json',dict(model=asdict(model),steps=len(forward),
        maximum_mpo_bond=max(a.shape[1] for op in forward for a in op)))
    reference=json.loads((root/'reference/reference.json').read_text())
    reference_c=np.load(root/'reference/correlations.npz')
    def observe(state,path,channel,step,*,paired,stage):
        t=time.perf_counter()
        # Release unused blocks left by a different contraction phase. This
        # changes only allocator caching, not tensors or measurement accuracy.
        if cuda:torch.cuda.empty_cache()
        values,c=physical_observables(state,paired=paired,J=model.J)
        if channel==0:
            exact=reference['endpoints'][0];ec=reference_c['endpoints'][0]
        elif paired:
            exact=reference['steps'][(channel-1)*len(forward)+step-1]
            ec=reference_c['steps'][channel-1,step]
        else:
            exact=reference['endpoints'][channel];ec=reference_c['endpoints'][channel]
        values.update(channel_index=channel,step=step,stage=stage,
            paired_round=channel/2 if not paired else (channel-1)/2+step/(2*len(forward)),
            reference=exact,errors=dict(energy=values['energy']-exact['energy'],
                energy_per_site=(values['energy']-exact['energy'])/settings.L,
                particle_number=values['particle_number']-exact['particle_number'],
                renyi2_bits=values['entropy']['renyi2_bits']-exact['entropy']['renyi2_bits'],
                correlation_maximum=float(np.max(np.abs(c-ec))),
                correlation_frobenius=float(np.linalg.norm(c-ec)),
                zz_maximum=float(np.max(np.abs(np.array(values['zz_correlations'])-exact['zz_correlations'])))),
            measurement_seconds=time.perf_counter()-t)
        atomic_json(path,values)
        temp=path.with_suffix('.npz.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,correlation=c,exact_correlation=ec)
        temp.replace(path.with_suffix('.npz'))
        return values
    initial_state=json.loads((root/'benchmark.json').read_text()).get('initial_state','maximally_mixed')
    system,kraus_parities=initial_purification(settings.L,initial_state,device=settings.device)
    if not (root/'initial.json').exists():observe(system,root/'initial.json',0,0,paired=False,stage='initial')
    for channel in range(1,2*settings.rounds+1):
        stop_check()
        direction='forward' if channel%2 else 'backward'
        directory=root/'channels'/f'{channel:03d}_{direction}';directory.mkdir(parents=True,exist_ok=True)
        if (directory/'complete.json').exists() and not (directory/'complete.pt').exists():continue
        if (directory/'complete.pt').exists():
            system,meta=load(directory/'complete.pt',settings.device)
            kraus_parities=meta['kraus_parities']
            continue
        operators=forward if channel%2 else backward
        if (directory/'checkpoint.pt').exists():
            state,meta=load(directory/'checkpoint.pt',settings.device);completed=meta['step']
            kraus_parities=meta['kraus_parities']
        else:
            state=attach_paired_zero_baths_torch(system);completed=0
        for step,operator in enumerate(operators,1):
            if step<=completed:continue
            stop_check();status(stage='evolution',channel_index=channel,direction=direction,step=step)
            if cuda:torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            with cuda_svd_driver_torch('gesvd' if cuda else None):
                state,diagnostic=variational_compress_mpo_two_site_torch(state,operator,
                    max_bond=settings.D,sweeps=settings.spatial_sweeps,relative_cutoff=settings.cutoff,
                    global_check=True,maximum_workspace_bytes=int(settings.workspace_gib*2**30),
                    zipup_max_bond=int(1.5*settings.D),zipup_relative_cutoff=settings.zipup_cutoff)
            if cuda:torch.cuda.synchronize()
            seconds=time.perf_counter()-t
            row=dict(step=step,channel_index=channel,direction=direction,evolution_seconds=seconds,
                evolution_infidelity=diagnostic.final_normalized_infidelity,diagnostic=asdict(diagnostic),
                evolution_kernel='layered_two_site_qr_gesvd',
                evolution_peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if cuda else None)
            if step==len(operators):
                status(stage='physical_measurement',channel_index=channel,direction=direction,step=step)
                observed=observe(state,directory/f'observation_{step:03d}.json',channel,step,paired=True,stage='evolution')
                row['measurement_seconds']=observed['measurement_seconds']
                row['system_renyi2_bits']=observed['entropy']['renyi2_bits']
                row['joint_renyi2_bits']=observed['joint_entropy']['renyi2_bits']
                row['measurement_peak_cuda_gib']=torch.cuda.max_memory_allocated()/2**30 if cuda else None
            atomic_json(directory/f'step_{step:03d}.json',row)
            save(directory/'checkpoint.pt',state,step=step,channel_index=channel,kraus_parities=kraus_parities)
            status(stage='step_complete',channel_index=channel,direction=direction,step=step,
                infidelity=row['evolution_infidelity'],seconds=seconds)
            if pilot_steps and channel==1 and step>=pilot_steps:
                status(stage='pilot_complete',channel_index=channel,step=step);return
        link_checkpoint(directory/'checkpoint.pt',directory/'pretrace.pt')
        source=fermionic_fold(state)
        # Source stays fixed, including the exact parity-bond factor; no source truncation.
        before=json.loads((directory/f'observation_{len(operators):03d}.json').read_text())
        atomic_json(directory/'precompression.json',before)
        stop_check();status(stage='bath_compression',channel_index=channel,direction=direction,
                            maximum_source_bond=max(a.shape[1] for a in source))
        fingerprint=hashlib.sha256((root/'settings.json').read_bytes()+(root/'compression_options.json').read_bytes()).hexdigest()
        def progress(row):
            atomic_json(directory/'compression_progress.json',dict(utc=utc_now(),**row))
            if False:  # full progress is recorded in compression_progress.json
                status(stage='bath_compression',channel_index=channel,direction=direction,
                       sweep=row['sweep'],bond=row.get('bond'),entropy=row.get('entropy_after'))
            stop_check()
        def checkpoint(payload):
            payload=dict(payload,cores=[a.cpu() for a in payload['cores']],fingerprint=fingerprint)
            tmp=directory/'compression_checkpoint.tmp'
            torch.save(payload,tmp);tmp.replace(directory/'compression_checkpoint.pt')
        if all((directory/name).exists() for name in ('compressed.pt','compression.json')):
            system,meta=load(directory/'compressed.pt',settings.device)
        else:
            if cuda:torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            saved=None
            if (directory/'compression_checkpoint.pt').exists():
                saved=torch.load(directory/'compression_checkpoint.pt',map_location=settings.device,weights_only=False)
                if saved['fingerprint']!=fingerprint:raise ValueError('Compression checkpoint settings changed')
            t=time.perf_counter()
            system,info=compress(source,settings.D,settings.K,options,progress,checkpoint,saved)
            info.update(seconds_this_invocation=time.perf_counter()-t,fermionic_trace=True,
                compression_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if cuda else None,
                compression_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30 if cuda else None,
                source_maximum_spatial_bond=max(a.shape[1] for a in source),
                source_truncated=False,evolution_extra_unitary=False,symmetry_constraints=False,
                input_gauge='Exact fermionic_fold, with uncompressed physical Jordan-Wigner parity bond',
                parity_labels_required=False)
            atomic_json(directory/'compression.json',info)
            # Unrestricted local Kraus rotations need no diagonal parity labels:
            # subsequent channels use the exact physical JW fold directly.
            kraus_parities=None
            save(directory/'compressed.pt',system,step=len(operators),channel_index=channel,kraus_parities=None)
        status(stage='channel_measurement',channel_index=channel,direction=direction)
        after=observe(system,directory/'postcompression.json',channel,len(operators),paired=False,stage='postcompression')
        exact_f=None
        if model.coupling=='majorana':
            from task1.majorana_bulk import normal_anomalous
            _,exact_f=normal_anomalous(reference_c['majorana_endpoints'][channel])
        atomic_json(directory/'local_physical_audit.json',local_audit(source,system,reference_c['endpoints'][channel],exact_f))
        link_checkpoint(directory/'compressed.pt',directory/'complete.pt')
        from retention import complete_channel
        complete_channel(root,directory)
        status(stage='channel_complete',channel_index=channel,paired_round=channel/2,
            energy=after['energy'],renyi2_bits=after['entropy']['renyi2_bits'])
        # Plotting is deterministic and read-only with respect to the simulation.
        from task1.report_local_disentangler_cooling import report
        report(root)
        del source,state
    status(stage='complete',completed_channels=2*settings.rounds)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--pilot-steps',type=int,default=0);args=p.parse_args();root=args.root.resolve()
    with (root/'worker.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            with threadpool_limits(limits=1):run(root,args.pilot_steps)
        except PauseRequested:
            atomic_json(root/'status.json',dict(stage='paused',utc=utc_now(),reason='STOP_REQUEST',
                resume='Rerun frozen worker after removing STOP_REQUEST; unfinished compression restarts from saved pretrace input'))
        except BaseException as exc:
            atomic_json(root/'FAILED.json',dict(error=str(exc),traceback=traceback.format_exc(),utc=utc_now()))
            atomic_json(root/'status.json',dict(stage='failed',utc=utc_now(),error=str(exc)))
            raise
