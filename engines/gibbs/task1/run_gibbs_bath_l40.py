"""Checkpointed LPDO Gibbs-sampler pilot and independently converged reference.

Run from a frozen source snapshot. The deferred supervisor is responsible for
waiting for the existing GPU queue. This worker never forms a full density
matrix and uses one thermal bath qubit at one random site per collision.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'code_clean')]
import numpy as np
import torch

from task1.gibbs_bath import Config,bath_probabilities
from task1.gibbs_bath_lpdo import (maximally_mixed,attach_thermal_bath,fold_bath,
                                  system_mpo,factor_mpo)
from task1.gibbs_bath_thermal import thermal_purification,local_rdms,local_metrics,compare_rdms
from lpdo.gpu_lpdo import (canonicalize_lpdo_torch,variational_compress_mpo_two_site_torch,
                           cuda_svd_driver_torch)
from lpdo.gpu_production import atomic_json,utc_now
from lpdo.mpu_compression import fit_mpu

COMPRESSION_KERNEL = 'embedded_cached_polar_final_stationarity_reused_als'


class PauseRequested(Exception):
    pass


def save_state(path,cores,**metadata):
    temporary = path.with_suffix('.tmp')
    torch.save(dict(cores=[a.detach().cpu() for a in cores],**metadata),temporary)
    temporary.replace(path)


def save_rdms(path,data):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream,**data)
    temporary.replace(path)


def schedule(c,rounds,seed):
    rng = np.random.default_rng(seed)
    # Signs need not be sampled: +/- A induce identical reduced channels for
    # a diagonal thermal bath (bath Z conjugation proves this exactly).
    return [dict(site=int(rng.integers(c.L)),pauli=int(rng.integers(3)),
                 omega=float(rng.uniform(0,c.frequency_cutoff))) for _ in range(rounds)]


def settings_fingerprint(settings):
    return hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()


def enforce_uncoupled_control(root, seed, collisions, tolerance, *, control='alpha0'):
    """Reject production after a failed maximally-mixed invariance control.

    Check every saved collision, including on resume. The reference-convergence
    tolerance is the default local accuracy threshold, not a global bound.
    """
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Control local tolerance must be finite and positive')
    if control not in ('alpha0','beta0'):
        raise ValueError('Unknown maximally-mixed invariance control')
    records = []
    for n in range(1, collisions+1):
        path = root/f'seed_{seed}/observations/round_{n:04d}_post.json'
        measured = json.loads(path.read_text())['metrics']
        values = {key: measured[key] for key in ('block1_max','block2_max','block4_max')
                  if key in measured}
        if not values or not all(math.isfinite(v) and v >= 0 for v in values.values()):
            raise ValueError('Missing or invalid zero-coupling control distances')
        records.append(dict(collision=n, distances=values))
    if not records:
        raise ValueError('At least one zero-coupling control collision is required')
    maximum = max(v for row in records for v in row['distances'].values())
    report = dict(accepted=maximum <= tolerance, tolerance=tolerance,control=control,
                  maximum_local_distance=maximum, collisions=records,
                  reference=('Maximally mixed state; exactly invariant at alpha=0' if control=='alpha0'
                             else 'Maximally mixed system and bath; invariant at beta=0 even with coupling'),
                  interpretation='Numerical invariance check, not a long-time error bound')
    atomic_json(root/'validation.json',report)
    if not report['accepted']:
        label = 'Zero-coupling' if control=='alpha0' else 'Infinite-temperature'
        raise RuntimeError(f'{label} control failed: maximum local trace distance '
                           f'{maximum:.6g} exceeds {tolerance:.6g}; refusing Gibbs production')
    return report


def compress_polar(state,**kwargs):
    """Same polar objective with early embedding and reusable ALS environments."""
    from functools import partial
    import lpdo.isometry_alternating_polar as polar
    from task1.cached_brickwall_pass import gate_pass
    old_gate,old_candidate = polar.gate_pass,polar.candidate_two_site_sweep
    try:
        polar.gate_pass = partial(gate_pass,absorb_embeddings=True)
        polar.candidate_two_site_sweep = partial(old_candidate,reuse_forward_environments=True)
        kwargs.setdefault('stationarity_policy','final')
        if state[0].is_cuda:
            kwargs.setdefault('svd_driver','gesvd')
        result,circuit,info = fit_mpu(state,**kwargs)
        info.update(compression_kernel=COMPRESSION_KERNEL,
                    embeddings_absorbed_in_exterior_mpo=True,
                    reuse_forward_environments=True)
        return result,circuit,info
    finally:
        polar.gate_pass,polar.candidate_two_site_sweep = old_gate,old_candidate


def prepare_reference(root,c,settings,status,stop_check):
    directory = root/'reference'
    directory.mkdir(exist_ok=True)
    signature = settings_fingerprint(dict(model=asdict(c),reference=settings['reference']))
    report_path = directory/'validation.json'
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report.get('fingerprint') != signature:
            raise ValueError('Existing reference belongs to a different configuration')
        if report['accepted']:
            return dict(np.load(directory/'local_rdms.npz'))
        raise RuntimeError('Thermal reference failed its convergence check')
    variants = settings['reference']['variants']
    data = []
    diagnostics = []
    for index,variant in enumerate(variants):
        stop_check()
        label = f"D{variant['D']}_dbeta{variant['beta_step']:g}"
        path = directory/(label+'.npz')
        diagnostic_path = directory/(label+'.json')
        if path.exists() and diagnostic_path.exists():
            diag = json.loads(diagnostic_path.read_text())
            if diag['fingerprint'] != signature:
                raise ValueError('Reference checkpoint configuration mismatch')
            data.append(dict(np.load(path)));diagnostics.append(diag)
            continue
        def progress(row):
            stop_check()
            status(stage='thermal_reference',variant=label,**row)
        state,diag = thermal_purification(c,max_bond=variant['D'],
            beta_step=variant['beta_step'],device=settings['device'],progress=progress)
        rdms = local_rdms(state)
        diag.update(fingerprint=signature,variant=variant)
        save_rdms(path,rdms);atomic_json(diagnostic_path,diag)
        if index == len(variants)-1:
            save_state(directory/'purification.pt',state,fingerprint=signature)
        data.append(rdms);diagnostics.append(diag)
        del state
    # The last variant is the selected (finer-time, larger-bond) reference.
    comparisons = [compare_rdms(previous,data[-1]) for previous in data[:-1]]
    maximum = max(value for comparison in comparisons for value in comparison.values())
    accepted = maximum <= settings['reference']['local_tolerance']
    report = dict(fingerprint=signature,accepted=accepted,variants=diagnostics,
                  maximum_local_difference=maximum,comparisons_to_finest=comparisons,
                  tolerance=settings['reference']['local_tolerance'],
                  interpretation='Empirical bond/time-step convergence, not a rigorous error certificate')
    save_rdms(directory/'local_rdms.npz',data[-1]);atomic_json(report_path,report)
    if not accepted:
        raise RuntimeError('Reference convergence exceeds tolerance; refusing unvalidated Gibbs distances')
    return data[-1]


def run_schedule(root,c,settings,seed,reference,status,stop_check,completed=None):
    parallel=settings.get('bath_layout','single')=='parallel'
    if settings.get('bath_layout','single') not in ('single','parallel'):
        raise ValueError('Unknown bath layout')
    evolution_method = settings.get('evolution_method','mpo_als')
    if evolution_method not in ('mpo_als','gauge_tebd'):
        raise ValueError('Unknown Gibbs evolution method')
    bath_compression = settings.get('bath_compression','polar')
    if bath_compression not in ('polar','history_then_polar'):
        raise ValueError('Unknown Gibbs bath compression method')
    if bath_compression == 'history_then_polar' and evolution_method != 'gauge_tebd':
        raise ValueError('Bath-history compression requires the preserved auxiliary reference basis')
    if parallel and (evolution_method!='gauge_tebd' or bath_compression!='polar'):
        raise ValueError('Parallel baths require gauge TEBD and global polar compression')
    if evolution_method == 'gauge_tebd':
        if settings['integrator'] != 'exact_local' or settings['K'] < 2 or settings['K']%2:
            raise ValueError('Auxiliary TEBD requires exact_local and an even Kraus cap >= 2')
        from task1.gibbs_bath_gauge import (prepare_gauge_gates,gauge_tebd_step,
                                           align_reference_qubits,compress_bath_history)
        gates = prepare_gauge_gates(c,device=settings['device'])
    directory = root/f'seed_{seed}'
    directory.mkdir(exist_ok=True)
    records = directory/'observations';records.mkdir(exist_ok=True)
    signature = settings_fingerprint(settings)
    draws = schedule(c,settings['collisions'],seed)
    if parallel:
        from task1 import gibbs_parallel
        from task1.gibbs_tebd_reduced import parallel_step as gauge_tebd_parallel_step
        draws=gibbs_parallel.schedule(c,settings['collisions'],seed)
    atomic_json(directory/'schedule.json',draws)
    checkpoint = directory/'checkpoint.pt'
    free = system_mpo(c) if evolution_method == 'mpo_als' else None
    if checkpoint.exists():
        saved = torch.load(checkpoint,map_location=settings['device'],weights_only=False)
        if saved['fingerprint'] != signature:
            raise ValueError('Checkpoint settings do not match the requested run')
        state = saved.pop('cores')
    else:
        state = maximally_mixed(c.L,settings['device'])
        saved = dict(round=0,phase='complete_round',step=0,info={},fingerprint=signature)
        initial = local_rdms(state)
        save_rdms(records/'round_0000_post.npz',initial)
        atomic_json(records/'round_0000_post.json',dict(round=0,seed=seed,
            metrics=local_metrics(initial,reference,c),phase='post'))
        save_state(checkpoint,state,**saved)
    def commit(state,round_number,phase,step,info):
        save_state(checkpoint,state,round=round_number,phase=phase,step=step,info=info,
                   fingerprint=signature)
    first = saved['round']+(saved['phase']=='complete_round')
    for n in range(first,settings['collisions']+1):
        stop_check()
        choice = draws[n-1]
        resume = saved['round']==n and saved['phase']!='complete_round'
        info = saved['info'] if resume else dict(evolution=[],choice=choice)
        raw_resume = resume and saved['phase']=='compression'
        if not raw_resume:
            joint = (state if resume else gibbs_parallel.attach_baths(state,c,choice) if parallel
                     else attach_thermal_bath(state,choice['site'],c.beta,choice['omega']))
            start_step = saved['step'] if resume else 0
            for m in range(start_step,c.steps):
                stop_check()
                before = time.perf_counter()
                now = -c.t_max+(m+.5)*c.step_size
                if evolution_method == 'gauge_tebd':
                    with cuda_svd_driver_torch('gesvd'):
                        options=dict(time=now,max_bond=settings['D'],
                                     auxiliary_coupling=settings.get('auxiliary_coupling',False))
                        if parallel:
                            joint,details=gauge_tebd_parallel_step(joint,c,gates,choice,**options)
                        else:
                            joint,details=gauge_tebd_step(joint,c,gates,**choice,**options)
                else:
                    mpo = factor_mpo(free,c,**choice,time=now,
                                     device=settings['device'],integrator=settings['integrator'])
                    joint,diag = variational_compress_mpo_two_site_torch(joint,mpo,
                        max_bond=settings['D'],sweeps=2,relative_cutoff=1e-12,global_check=True,
                        maximum_workspace_bytes=settings['workspace_gib']*1024**3)
                    details = dict(infidelity=diag.final_normalized_infidelity)
                info['evolution'].append(dict(step=m+1,seconds=time.perf_counter()-before,**details))
                status(stage='evolution',seed=seed,round=n,step=m+1,total_steps=c.steps,**details)
                if (m+1)%settings['checkpoint_stride']==0 or m+1==c.steps:
                    commit(joint,n,'evolution',m+1,info)
            state,diag = canonicalize_lpdo_torch(gibbs_parallel.trace_baths(joint) if parallel
                                               else fold_bath(joint,choice['site']))
            info['precompression_norm'] = diag.norm_squared_before_normalization
            del joint
        pre = local_rdms(state)
        save_rdms(records/f'round_{n:04d}_pre.npz',pre)
        atomic_json(records/f'round_{n:04d}_pre.json',dict(round=n,seed=seed,phase='pre',
            choice=choice,metrics=local_metrics(pre,reference,c),evolution=info['evolution']))
        commit(state,n,'compression',c.steps,info)
        stop_check()
        status(stage='compression',seed=seed,round=n,cycle=0)
        before = time.perf_counter()
        def progress(row):
            stop_check()
            status(stage='compression',seed=seed,round=n,cycle=row['cycle'],
                   relative_cost=row['relative_cost'],optimization_stage=row['stage'],
                   compression_kernel=COMPRESSION_KERNEL)
        used_history = False
        if bath_compression == 'history_then_polar':
            with cuda_svd_driver_torch('gesvd'):
                redistributed,history_fit = compress_bath_history(state,choice['site'],
                    bath_probabilities(c.beta,choice['omega']),
                    max_spatial=settings['D'],max_kraus=settings['K'])
            if redistributed is not None:
                state,fit = redistributed,history_fit
                used_history = True
                info['bath_history_compression'] = history_fit
        if used_history:
            pass
        elif max(a.shape[-1] for a in state) <= settings['K']:
            fit = dict(relative_cost=0.,converged=True,stop_reason='already_within_caps',
                       polar_passes=0,objective_evaluations=0)
        else:
            state,_,fit = compress_polar(state,optimizer='polar',layout='brickwall',
                max_spatial=settings['D'],max_kraus=settings['K'],depth=1,
                polar_sweeps=settings['polar_cycles'],polar_als_sweeps=1,
                max_evaluations=2*settings['polar_cycles']+2,tolerance=1e-10,
                inner_tolerance=1e-10,seed=seed+n,max_auxiliary_bond=256,
                max_workspace_bytes=settings['workspace_gib']*1024**3,progress=progress)
        post = local_rdms(state)
        if evolution_method == 'gauge_tebd' and not used_history:
            # Kraus compression rotates the auxiliary basis. Restore its local
            # reference-qubit convention without changing the physical state.
            state = align_reference_qubits(state)
            aligned_post = local_rdms(state)
            info['reference_basis_alignment_local_change'] = compare_rdms(post,aligned_post)
            if max(info['reference_basis_alignment_local_change'].values()) > 1e-10:
                raise RuntimeError('Auxiliary basis alignment changed the physical density matrix')
            post = aligned_post
        info['compression'] = {key:fit[key] for key in ('relative_cost','converged',
                             'stop_reason','polar_passes','objective_evaluations')}
        for key in ('compression_kernel','stationarity_policy','inner_stationarity_checks',
                    'embeddings_absorbed_in_exterior_mpo','reuse_forward_environments',
                    'candidate_svd_driver','gate_pass_seconds','inner_fit_seconds',
                    'stationarity_seconds','runtime_seconds','outer_rounds_completed',
                    'plateau_reached','plateau_window','plateau_relative_tolerance',
                    'plateau_relative_improvement','plateau_checks','cycle_best_relative_costs'):
            if key in fit:
                info['compression'][key] = fit[key]
        info['compression']['seconds'] = time.perf_counter()-before
        info['compression']['local_change'] = compare_rdms(pre,post)
        info['evolution_method'] = evolution_method
        info['bath_layout']='parallel' if parallel else 'single'
        info['bath_interactions_per_round']=c.L if parallel else 1
        # Canonical TEBD tails are distinct from the old global purification
        # fit infidelity. Do not relabel or sum them into a global error.
        info['maximum_evolution_infidelity'] = max(
            (x['infidelity'] for x in info['evolution'] if 'infidelity' in x),default=None)
        if evolution_method == 'gauge_tebd':
            info['maximum_gate_discarded_weight'] = max(
                x['maximum_gate_discarded_weight'] for x in info['evolution'])
        info['shapes'] = [list(a.shape) for a in state]
        save_rdms(records/f'round_{n:04d}_post.npz',post)
        atomic_json(records/f'round_{n:04d}_post.json',dict(round=n,seed=seed,phase='post',
            metrics=local_metrics(post,reference,c),diagnostics=info))
        commit(state,n,'complete_round',0,info)
        atomic_json(directory/'status.json',dict(stage='complete' if n==settings['collisions'] else 'running',
            seed=seed,completed_collisions=n,utc=utc_now()))
        status(stage='collision_complete',seed=seed,round=n,
               max_two_site_distance=local_metrics(post,reference,c)['block2_max'])
        if completed: completed()
    atomic_json(directory/'status.json',dict(stage='complete',seed=seed,
        completed_collisions=settings['collisions'],utc=utc_now()))


def plot_results(root,c,settings,reference):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = []
    fig,axes = plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for phase in ('pre','post'):
        phase_rows = []
        for n in range(0 if phase=='post' else 1,settings['collisions']+1):
            samples = []
            for seed in settings['seeds']:
                path = root/f'seed_{seed}/observations/round_{n:04d}_{phase}.npz'
                if path.exists(): samples.append(dict(np.load(path)))
            if not samples: continue
            keys = [k for k in samples[0] if not k.endswith('_starts')]
            averaged = {k:np.mean([s[k] for s in samples],axis=0) for k in keys}
            metrics = local_metrics(averaged,reference,c)
            # RMS Frobenius SEM of the *matrix mean*, not a trace-distance
            # confidence interval (trace norm is nonlinear and positively biased).
            sem = {}
            if len(samples)>1:
                for key in keys:
                    a = np.stack([s[key] for s in samples])
                    variance = np.sum(np.abs(a-averaged[key])**2,axis=(0,2,3))/(len(samples)-1)
                    sem[key+'_frobenius_sem_max'] = float(np.sqrt(variance/len(samples)).max())
            row = dict(round=n,phase=phase,replicas=len(samples),metrics=metrics,sampling=sem)
            rows.append(row);phase_rows.append(row)
        if phase_rows:
            x = [r['round'] for r in phase_rows]
            axes[0,0].plot(x,[r['metrics']['block2_max'] for r in phase_rows],label=phase+' compression')
            axes[0,1].plot(x,[r['metrics']['energy_density_error'] for r in phase_rows],label=phase+' compression')
    for seed in settings['seeds']:
        paths = sorted((root/f'seed_{seed}/observations').glob('round_*_post.json'))
        data = [json.loads(p.read_text()) for p in paths]
        axes[1,0].plot([r['round'] for r in data],[r['metrics']['block2_max'] for r in data],label=f'seed {seed}')
        data = [r for r in data if r['round']>0]
        axes[1,1].semilogy([r['round'] for r in data],
            [max(1e-16,r['diagnostics']['compression']['relative_cost']) for r in data],label=f'seed {seed}')
    parallel=settings.get('bath_layout','single')=='parallel'
    titles = ['(a) Mean local RDM across available schedules','(b) Energy density of schedule mean',
              '(c) Individual schedules (not the mean channel)','(d) Bath-compression fit loss']
    labels = ['Max adjacent-pair trace distance to Gibbs','Energy density minus Gibbs',
              'Max adjacent-pair trace distance to Gibbs','Relative squared purification loss']
    for ax,title,label in zip(axes.flat,titles,labels):
        ax.set(title=title,xlabel='Parallel bath round' if parallel else 'Single-bath collision',ylabel=label)
        ax.grid(alpha=.25)
        if ax.lines: ax.legend(fontsize=8)
    fig.suptitle(f'Gibbs pilot: L={c.L}, D={settings["D"]}, K={settings["K"]}, '
                 f'alpha={c.alpha:g}, T={c.t_max:g}, beta={c.beta:g}\n'
                 f'{settings["collisions"]} rounds per schedule; {c.L if parallel else 1} bath(s) per round: feasibility test')
    fig.savefig(root/'benchmark.pdf');fig.savefig(root/'benchmark.png',dpi=150);plt.close(fig)
    atomic_json(root/'ensemble.json',dict(rows=rows,
        definition='Trace distance of arithmetic mean local RDM; not mean of trace distances',
        sampling='Finite-schedule estimate; matrix Frobenius SEM is not a confidence interval',
        four_site_scope='Left edge, central block, right edge only'))


def run(root):
    settings = json.loads((root/'settings.json').read_text())
    c = Config(**settings['model'])
    for name,digest in json.loads((root/'SOURCE_SNAPSHOT.json').read_text()).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Frozen source changed: '+name)
    torch.set_num_threads(1)
    if settings['device'].startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(.85)
    began = time.perf_counter()
    def status(**fields):
        record = dict(utc=utc_now(),pid=os.getpid(),elapsed_seconds=time.perf_counter()-began,**fields)
        atomic_json(root/'status.json',record);print(json.dumps(record),flush=True)
    def stop_check():
        if (root/'STOP_REQUEST').exists(): raise PauseRequested()
    try:
        if settings.get('bath_layout','single')=='parallel':
            from task1.gibbs_parallel import metadata
            model_metadata=metadata(c)
        else:
            model_metadata=c.metadata()
        status(stage='starting',model=model_metadata)
        reference = prepare_reference(root,c,settings,status,stop_check)
        if settings.get('uncoupled_control_collisions',0):
            from dataclasses import replace
            control_root = root/'control_alpha0';control_root.mkdir(exist_ok=True)
            control_c = replace(c,alpha=0.)
            control_settings = dict(settings,model=asdict(control_c),
                                    collisions=settings['uncoupled_control_collisions'])
            atomic_json(control_root/'settings.json',control_settings)
            control_reference = local_rdms(maximally_mixed(c.L,settings['device']))
            def control_status(**fields):
                status(control='alpha0_invariance_of_maximally_mixed_state',**fields)
            run_schedule(control_root,control_c,control_settings,settings['seeds'][0],
                         control_reference,control_status,stop_check)
            atomic_json(control_root/'README.json',dict(
                reference='Maximally mixed state, exactly invariant when alpha=0',
                purpose='Measure spurious physical evolution caused by tensor truncation',
                scope='Short control only; does not bound accumulated main-run errors'))
            enforce_uncoupled_control(control_root,settings['seeds'][0],
                settings['uncoupled_control_collisions'],
                settings.get('control_local_tolerance',settings['reference']['local_tolerance']))
        if settings.get('infinite_temperature_control_collisions',0):
            from dataclasses import replace
            control_root = root/'control_beta0';control_root.mkdir(exist_ok=True)
            control_c = replace(c,beta=0.)
            control_settings = dict(settings,model=asdict(control_c),
                                    collisions=settings['infinite_temperature_control_collisions'])
            atomic_json(control_root/'settings.json',control_settings)
            control_reference = local_rdms(maximally_mixed(c.L,settings['device']))
            def beta_control_status(**fields):
                status(control='beta0_invariance_with_nonzero_coupling',**fields)
            run_schedule(control_root,control_c,control_settings,settings['seeds'][0],
                         control_reference,beta_control_status,stop_check)
            enforce_uncoupled_control(control_root,settings['seeds'][0],
                settings['infinite_temperature_control_collisions'],
                settings.get('control_local_tolerance',settings['reference']['local_tolerance']),control='beta0')
        for seed in settings['seeds']:
            run_schedule(root,c,settings,seed,reference,status,stop_check,
                         completed=lambda:plot_results(root,c,settings,reference))
            plot_results(root,c,settings,reference)
        status(stage='complete',collisions_per_schedule=settings['collisions'],seeds=settings['seeds'])
    except PauseRequested:
        status(stage='paused',checkpoint='Last saved evolution step or pre-compression target')
    except BaseException as exc:
        status(stage='failed',error=repr(exc),traceback=traceback.format_exc())
        raise


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args = parser.parse_args()
    with (args.root/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.root.resolve())
