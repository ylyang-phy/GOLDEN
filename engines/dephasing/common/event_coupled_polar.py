"""Fixed-layout global norm fit with coupled gate/pair updates.

The original target is immutable. Each trial gate is scored after its exact
rank-D pair refit in canonical exterior bases. No density matrix enters the fit.
This small-L implementation retains the exact event-network contractor used
in the validated fixed-target probes.
"""
from robust_linalg import svd as robust_svd
import copy
import math
import time
import torch
from event_polar import EventContraction, certificate
from rank_projection import split_pair, split_weight, split_trial_weights, STATS as projection_stats
from polar_retraction import extrapolate, extrapolate_trials
from memory_safety import allocation_guard, STATS as memory_stats
from lpdo_sim._kernels.local_trace_fit import _move_left, _move_right
from lpdo_sim._kernels.fixed_target_isometry_tn import norm_squared



@torch.no_grad()
@allocation_guard
def fit(target,initial,initial_events,*,D=32,max_passes=200,plateau_relative=1e-6,
        plateau_window=5,tolerance=1e-8,omegas=(1.,1.5,2.),workspace_bytes=4*2**30,
        progress=None,validate_local=False):
    start=time.perf_counter();b=[x.clone() for x in initial]
    projection_start=dict(projection_stats)
    memory_start=dict(memory_stats)
    events=copy.deepcopy(initial_events);engine=EventContraction(workspace_bytes)
    gate_indices=[j for j,e in enumerate(events) if e['kind']=='unitary']
    assert gate_indices and all(events[j]['sites'][1]==events[j]['sites'][0]+1 for j in gate_indices)
    na=float(norm_squared(target));assert na>0
    def loss(cores,bond=None):
        if bond is None:
            overlap=complex(engine.network(target,cores,events))
        else:
            from tracked_ipd import pair_tensor
            theta=engine.network(target,cores,events,pair=bond)
            overlap=complex((pair_tensor(cores[bond],cores[bond+1]).conj()*theta).sum())
        return (na+float(norm_squared(cores))-2*overlap.real)/na
    initial_loss=loss(b);history=[max(0.,initial_loss)];records=[];checks=[]
    best=dict(loss=history[0],cores=copy.deepcopy(b),events=copy.deepcopy(events))
    selected={str(float(w)):0 for w in (0.,)+tuple(omegas)}
    maximum_formula_error=0.;trial_evaluations=0;pair_refits=0;gate_updates=0
    # Move the orthogonality center only between successive active pairs.
    # Re-canonicalizing all L sites per gate is algebraically redundant.
    center=None
    reason='pass_limit';completed=0
    for step in range(max_passes):
        if history[-1]<=tolerance:reason='target_tolerance';break
        order=list(gate_indices)
        if step%2:order.reverse()
        for j in order:
            bond=events[j]['sites'][0]
            if center is None:
                for i in range(bond):_move_right(b,i)
                for i in range(len(b)-1,bond+1,-1):_move_left(b,i)
            else:
                while center<bond:_move_right(b,center);center+=1
                while center>bond+1:_move_left(b,center);center-=1
            theta=engine.network(target,b,events,pair=bond)
            b[bond],b[bond+1],base_weight=split_weight(theta,D);pair_refits+=1
            # The left factor is isometric; the right norm is retained SVD weight.
            shape=events[j]['tensor'].shape;dim=math.prod(shape[:2])
            H=engine.network(target,b,events,gate=j).conj().reshape(dim,dim)
            x,_,yh=robust_svd(H,full_matrices=False);star=x@yh
            old=events[j]['tensor'].reshape(dim,dim)
            gates=extrapolate_trials(old,star,omegas)
            thetas=[]
            for gate in gates:
                events[j]['tensor']=gate.reshape(shape)
                thetas.append(engine.network(target,b,events,pair=bond))
            trials=split_trial_weights(thetas,D)
            costs=((na-torch.stack([base_weight]+[x[2] for x in trials]))/na).cpu().tolist()
            pair_refits+=len(trials);trial_evaluations+=len(trials)
            chosen=(costs[0],old,b[bond],b[bond+1],0.)
            for omega,gate,(left,right,_),f in zip(omegas,gates,trials,costs[1:]):
                if validate_local:
                    events[j]['tensor']=gate.reshape(shape)
                    test=[x.clone() for x in b];test[bond],test[bond+1]=left,right
                    error=abs(loss(test)-f);maximum_formula_error=max(maximum_formula_error,error)
                    assert error<1e-10,(error,bond,step)
                if f<chosen[0]:chosen=(f,gate,left,right,float(omega))
            value,gate,left,right,omega=chosen
            # Do not let a selected view keep all rejected batch members alive.
            if right.untyped_storage().nbytes()>right.numel()*right.element_size():right=right.clone()
            if left.untyped_storage().nbytes()>left.numel()*left.element_size():left=left.clone()
            if gate.untyped_storage().nbytes()>gate.numel()*gate.element_size():gate=gate.clone()
            events[j]['tensor']=gate.reshape(shape);b[bond],b[bond+1]=left,right
            center=bond+1
            del thetas,trials,gates,theta,H,x,yh
            selected[str(omega)]+=1;gate_updates+=1
            assert math.isfinite(value) and value>=-1e-9
            if progress:progress(dict(stage='coupled_pair',pass_index=step+1,bond=bond,gate_index=j,
                relative_cost=max(0.,value),omega=omega,seconds=time.perf_counter()-start))
        # The accepted pair is the exact rank-D projection in isometric
        # exterior bases. Its retained norm already gives the GLOBAL cost:
        # ||A||^2 + ||B||^2 - 2 Re<B,AV> = ||A||^2 - ||B||^2.
        # Do not rebuild an unrelated whole-chain overlap after every pass.
        assert math.isfinite(value) and value>=-1e-9
        assert value<=history[-1]+1e-9,(history[-1],value)
        value=max(0.,value);history.append(value);completed=step+1
        if value<best['loss']:
            best=dict(loss=value,cores=copy.deepcopy(b),events=copy.deepcopy(events))
        row=dict(pass_index=completed,relative_cost=value,best_relative_cost=best['loss'],
                 direction='forward' if step%2==0 else 'reverse',seconds=time.perf_counter()-start)
        records.append(row)
        if progress:progress(dict(stage='coupled_pass',**row))
        if value<=tolerance:reason='target_tolerance';break
        if completed>=plateau_window:
            previous=history[-plateau_window-1]
            gain=(previous-value)/max(previous,1e-30)
            checks.append(dict(pass_index=completed,relative_improvement=gain))
            if 0<=gain<plateau_relative:reason='relative_plateau';break
    b=best['cores'];events=best['events']
    verified_loss=loss(b,bond=events[gate_indices[0]]['sites'][0])
    final_cost_check_error=abs(verified_loss-best['loss'])
    assert final_cost_check_error<1e-9,(verified_loss,best['loss'])
    before_norm=float(norm_squared(b));assert before_norm>0
    cert=certificate(events);assert cert['global_operator_defect_bound']<1e-8
    b[0]/=math.sqrt(before_norm)
    info=dict(method='coupled_sequential_global_polar',initialization='IPD_B_and_collected_sequential_isometry',
        initial_relative_cost=max(0.,initial_loss),relative_cost=best['loss'],
        candidate_norm_squared_before_normalization=before_norm,
        passes_completed=completed,max_passes=max_passes,stop_reason=reason,
        plateau_relative=plateau_relative,plateau_window=plateau_window,plateau_checks=checks,
        target_tolerance=tolerance,history=history,pass_records=records,
        extrapolation_omegas=list(omegas),selected_omega_counts=selected,
        gate_updates=gate_updates,pair_refits=pair_refits,trial_evaluations=trial_evaluations,
        maximum_local_formula_error=maximum_formula_error,certificate=cert,
        h=len(gate_indices)//(len(b)-1),circuit_bonds=[events[j]['sites'][0] for j in gate_indices],
        optimized_unitary_count=len(gate_indices),target_norm_squared=na,
        path_seconds=engine.path_seconds,contraction_seconds=engine.contraction_seconds,
        maximum_intermediate_elements=engine.max_intermediate_elements,
        exact_cache_hits=engine.tree_cache.hits,exact_cache_misses=engine.tree_cache.misses,
        host_environment_cache_gib=engine.tree_cache.host/2**30,
        device_environment_cache_gib=engine.tree_cache.gpu/2**30,
        seconds=time.perf_counter()-start)
    info['pair_factorization']={k:projection_stats[k]-projection_start[k] for k in projection_stats}
    info['memory_checks']={k:memory_stats[k]-memory_start[k] for k in memory_stats}
    info['contraction_backend']='exact_streamed_einsum'
    info['execution_plan_cache']=dict(engine.tree_cache.plan_stats)
    info['execution_backend']='batched_trials_compiled_exact_torch_contractions'
    info['final_independent_cost_check_error']=final_cost_check_error
    info['pass_cost_evaluation']='exact canonical pair projection identity'
    info['embedding_contraction']='exact final-gate absorption and full reduced QR; no rank truncation'
    info['extrapolation_retraction']='bounded-condition Newton-Schulz with SVD fallback'
    info['memory_policy']=dict(device_cache_gib=engine.tree_cache.gpu_limit/2**30,
        host_cache_gib=engine.tree_cache.host_limit/2**30,tile_workspace_gib=2,
        device_reserve_gib=2,host_reserve_gib=16)
    return b,events,info
