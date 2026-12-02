"""Fixed-layout global norm fit with coupled gate/pair updates.

The original target is immutable. Each trial gate is scored after its exact
rank-D pair refit in canonical exterior bases. No density matrix enters the fit.
This small-L implementation retains the exact event-network contractor used
in the validated fixed-target probes.
"""
import copy
import math
import time
import torch
from event_polar import EventContraction, certificate
from tracked_ipd import split_pair
from lpdo_sim._kernels.local_trace_fit import _move_left, _move_right
from lpdo_sim._kernels.fixed_target_isometry_tn import norm_squared



@torch.no_grad()
def fit(target,initial,initial_events,*,D=32,max_passes=100,plateau_relative=1e-6,
        plateau_window=5,tolerance=1e-8,omegas=(1.,1.5,2.),workspace_bytes=4*2**30,
        progress=None,validate_local=False):
    start=time.perf_counter();b=[x.clone() for x in initial]
    events=copy.deepcopy(initial_events);engine=EventContraction(workspace_bytes)
    gate_indices=[j for j,e in enumerate(events) if e['kind']=='unitary']
    assert gate_indices and all(events[j]['sites'][1]==events[j]['sites'][0]+1 for j in gate_indices)
    na=float(norm_squared(target));assert na>0
    def loss(cores):
        return (na+float(norm_squared(cores))-2*complex(engine.network(target,cores,events)).real)/na
    initial_loss=loss(b);history=[max(0.,initial_loss)];records=[];checks=[]
    best=dict(loss=history[0],cores=copy.deepcopy(b),events=copy.deepcopy(events))
    selected={str(float(w)):0 for w in (0.,)+tuple(omegas)}
    maximum_formula_error=0.;trial_evaluations=0;pair_refits=0;gate_updates=0
    reason='pass_limit';completed=0
    for step in range(max_passes):
        if history[-1]<=tolerance:reason='target_tolerance';break
        order=list(gate_indices)
        if step%2:order.reverse()
        for j in order:
            bond=events[j]['sites'][0]
            # Preserve the validated canonicalization convention of the probes.
            for i in range(bond):_move_right(b,i)
            for i in range(len(b)-1,bond+1,-1):_move_left(b,i)
            theta=engine.network(target,b,events,pair=bond)
            b[bond],b[bond+1],_=split_pair(theta,D,0.,True);pair_refits+=1
            # The left factor is isometric; the right norm is retained SVD weight.
            base_loss=(na-float(b[bond+1].abs().square().sum()))/na
            shape=events[j]['tensor'].shape;dim=math.prod(shape[:2])
            H=engine.network(target,b,events,gate=j).conj().reshape(dim,dim)
            x,_,yh=torch.linalg.svd(H,full_matrices=False);star=x@yh
            old=events[j]['tensor'].reshape(dim,dim).clone()
            chosen=(base_loss,old,b[bond].clone(),b[bond+1].clone(),0.)
            for omega in omegas:
                gate=star
                if omega!=1:
                    x,_,yh=torch.linalg.svd((1-omega)*old+omega*star,full_matrices=False)
                    gate=x@yh
                events[j]['tensor']=gate.reshape(shape)
                theta=engine.network(target,b,events,pair=bond)
                left,right,_=split_pair(theta,D,0.,True);pair_refits+=1
                f=(na-float(right.abs().square().sum()))/na;trial_evaluations+=1
                if validate_local:
                    test=[x.clone() for x in b];test[bond],test[bond+1]=left,right
                    error=abs(loss(test)-f);maximum_formula_error=max(maximum_formula_error,error)
                    assert error<1e-10,(error,bond,step)
                if f<chosen[0]:chosen=(f,gate.clone(),left,right,float(omega))
            value,gate,left,right,omega=chosen
            events[j]['tensor']=gate.reshape(shape);b[bond],b[bond+1]=left,right
            selected[str(omega)]+=1;gate_updates+=1
            assert math.isfinite(value) and value>=-1e-9
            if progress:progress(dict(stage='coupled_pair',pass_index=step+1,bond=bond,gate_index=j,
                relative_cost=max(0.,value),omega=omega,seconds=time.perf_counter()-start))
        value=loss(b)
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
        seconds=time.perf_counter()-start)
    return b,events,info
