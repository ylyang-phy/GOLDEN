"""Experimental adjacent-gate variable projection with exact one-core refits.

For full LPDO spatial capacity, eliminating B gives 1-||Theta U||².
Each local gate is optimized on the unitary manifold by a Cayley chart and
L-BFGS, or a polar update with an accepted doubled step. Every reduced
objective evaluation includes an explicitly counted exact center ALS
projection. No physical density objective or multi-gate optimization is used.
All contractions retain cubic spatial bond scaling at fixed Kraus/auxiliary
dimensions; constants can be large. Complete candidate capacity is required.
"""
from __future__ import annotations
import copy
import math
import time
import torch
from .fixed_target_isometry_tn import (
    _circuit_base, _identity_mpo, _kraus_right_apply, _advance_mpo,
    gate_environment, single_site_svd_initialization,
    norm_squared, cost, overlap, compile_circuit, _physical_workspace_guard,
)
from .local_trace_fit import _move_left, _move_right
from .uhlmann_tn import _overlap_step, _overlap_right_step


@torch.no_grad()
def full_capacity_projection(source, candidate, auxiliary, *, max_workspace_bytes=2*1024**3):
    """One center ALS update suffices only when both exterior bases are full."""
    _physical_workspace_guard(source,candidate,auxiliary,max_workspace_bytes)
    work=[a.clone() for a in candidate]
    center=len(work)//2
    dims=[a.shape[2]*a.shape[3] for a in work]
    if (work[center].shape[0] != math.prod(dims[:center]) or
            work[center].shape[1] != math.prod(dims[center+1:])):
        raise ValueError('The mixed-canonical center does not span the full purification')
    for i in range(center):
        _move_right(work,i)
    for i in range(len(work)-1,center,-1):
        _move_left(work,i)
    left=source[0].new_ones((1,1,1))
    for i in range(center):
        left=_overlap_step(left,source[i],work[i],auxiliary[i])
    right=source[0].new_ones((1,1,1))
    for i in range(len(work)-1,center,-1):
        right=_overlap_right_step(right,source[i],work[i],auxiliary[i])
    first=torch.einsum('acm,abpq->cmpbq',left,source[center].conj())
    second=torch.einsum('cmpbq,mnqk->cpbnk',first,auxiliary[center].conj())
    work[center]=torch.einsum('cpbnk,bdn->cdpk',second,right).conj()
    return work


@torch.no_grad()
def fit_variable_projection(source, *, sweeps=20, local_iterations=5, loss_scale=1.,
                            method='lbfgs',
                            max_spatial=16, max_kraus=2, depth=6,
                            tolerance=2e-5, max_workspace_bytes=2*1024**3,
                            max_auxiliary_bond=256, max_alignment_bond=256,
                            progress=None):
    if any(a.dtype != torch.complex128 for a in source):
        raise ValueError('complex128 is required')
    started=time.perf_counter()
    source=[a.detach().clone() for a in source]
    candidate,circuit=single_site_svd_initialization(source,max_spatial,max_kraus,depth,0)
    dims=[a.shape[2]*a.shape[3] for a in candidate]
    if any(candidate[i].shape[1] < min(math.prod(dims[:i+1]),math.prod(dims[i+1:]))
           for i in range(len(candidate)-1)):
        raise ValueError('This variable-projection prototype requires complete candidate capacity')
    options=dict(max_auxiliary_bond=max_auxiliary_bond,max_workspace_bytes=max_workspace_bytes)
    target_norm=float(norm_squared(source))
    identity=_identity_mpo(circuit.dimensions,source[0])
    auxiliary,_=compile_circuit(circuit,**options)
    history=[cost(source,candidate,auxiliary)]
    records=[]
    evaluations=0
    for sweep in range(sweeps):
        if history[-1] <= tolerance*target_norm:
            break
        # Always sweep in circuit order: the fixed suffix is rebuilt once;
        # the updated prefix advances once per gate.
        suffix=[None]*(len(circuit.gates)+1)
        suffix[-1]=[a.clone() for a in source]
        for j in range(len(circuit.gates)-1,-1,-1):
            suffix[j],_= _kraus_right_apply(suffix[j+1],circuit.gates[j],circuit.bonds[j],
                max_bond=max_alignment_bond,max_workspace_bytes=max_workspace_bytes)
        prefix=_circuit_base(circuit)
        for j,bond in enumerate(circuit.bonds):
            aligned=suffix[j+1]
            base=circuit.gates[j].clone()
            one=torch.eye(base.shape[0],dtype=base.dtype,device=base.device)
            local_calls=0
            last={}
            local_scale=(1/max(target_norm-float(norm_squared(candidate)),1e-8)
                         if loss_scale=='residual' else float(loss_scale))
            def evaluate(gate, *, gradient):
                nonlocal candidate,evaluations,local_calls
                moved,_=_kraus_right_apply(aligned,gate,bond,max_bond=max_alignment_bond,
                                           max_workspace_bytes=max_workspace_bytes)
                fitted=full_capacity_projection(moved,candidate,prefix,max_workspace_bytes=max_workspace_bytes)
                value=-float(norm_squared(fitted))
                candidate=fitted
                evaluations+=1
                local_calls+=1
                last.update(gate=gate.clone(),candidate=[a.clone() for a in fitted],value=value)
                if not gradient:
                    return value
                env,_=gate_environment(aligned,fitted,prefix,identity,gate,bond,
                                       max_workspace_bytes=max_workspace_bytes)
                return value,-2*env
            if method=='polar':
                env,_=gate_environment(aligned,candidate,prefix,identity,base,bond,
                                       max_workspace_bytes=max_workspace_bytes)
                u,_,vh=torch.linalg.svd(env,full_matrices=False)
                proposed=u@vh
                first=evaluate(proposed,gradient=False)
                first_state=copy.deepcopy(last)
                doubled=proposed@base.mH@proposed
                second=evaluate(doubled,gradient=False)
                if second>first:
                    last=first_state
                gate=last['gate']
            elif method=='lbfgs':
                with torch.enable_grad():
                    coordinate=torch.zeros_like(base,requires_grad=True)
                    optimizer=torch.optim.LBFGS([coordinate],lr=1.,max_iter=local_iterations,
                        max_eval=local_iterations*2,history_size=local_iterations,
                        line_search_fn='strong_wolfe',tolerance_grad=1e-11,tolerance_change=1e-14)
                    def current():
                        skew=(coordinate-coordinate.mH)/2
                        return torch.linalg.solve(one-skew/2,one+skew/2)@base
                    def closure():
                        optimizer.zero_grad()
                        gate=current()
                        with torch.no_grad():
                            value,gradient=evaluate(gate.detach(),gradient=True)
                        surrogate=local_scale*(gate.conj()*gradient).real.sum()
                        surrogate.backward()
                        return gate.real.new_tensor(local_scale*value)
                    optimizer.step(closure)
                    gate=current().detach()
            else:
                raise ValueError('Expected polar or lbfgs')
            if not torch.allclose(gate,last['gate'],rtol=0.,atol=1e-15):
                evaluate(gate,gradient=False)
            circuit.gates[j]=gate
            candidate=last['candidate']
            prefix=_advance_mpo(prefix,gate,bond,on_left=True,**options)
            records.append(dict(sweep=sweep+1,gate=j,bond=bond,
                reduced_objective_evaluations=local_calls,
                relative_projection_loss=1+last['value']/target_norm))
        auxiliary=prefix
        value=cost(source,candidate,auxiliary)
        history.append(value)
        if history[-1]>history[-2]+1e-9*target_norm:
            raise FloatingPointError('Variable projection sweep increased objective')
        if progress:
            progress(dict(sweep=sweep+1,relative_cost=value/target_norm,
                          reduced_objective_evaluations=evaluations,
                          seconds=time.perf_counter()-started))
    cnorm=float(norm_squared(candidate))
    raw_overlap=float(overlap(source,candidate,auxiliary).real)
    candidate[0]/=math.sqrt(cnorm)
    info=dict(method='adjacent_gate_variable_projection_'+method,
        sweeps_completed=len(history)-1,local_iterations=local_iterations,loss_scale=loss_scale,
        reduced_objective_evaluations=evaluations,
        full_capacity_center_refits=evaluations,
        target_norm_squared=target_norm,initial_cost=history[0],final_cost=history[-1],
        cost_history=history,relative_cost=history[-1]/target_norm,
        converged=history[-1]<=tolerance*target_norm,
        positive_projection_trace_bound=max(0.,1-cnorm/target_norm),
        projection_mismatch=abs(cnorm-raw_overlap)/target_norm,
        runtime_seconds=time.perf_counter()-started,blocks=records)
    return candidate,circuit,info
