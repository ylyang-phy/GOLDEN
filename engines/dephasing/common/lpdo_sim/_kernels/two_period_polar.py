"""Exact depth-four polar/ALS with W = U2 U1 E kept in two MPO factors.

Each U has two disjoint gate rows. Neither W nor the four-row square U is
compiled. Lower-period updates use the conjugate overlap with the networks
reversed vertically: <A|B W†>* = <B E†|A (U1† U2†)†>. This permits the
same cached two-row gate environment for either period. No Kraus/spatial
truncation, gate restriction, or singular-value cutoff is added here.
"""
import copy
import math
import time
import torch

from .fixed_target_isometry_tn import norm_squared, single_site_svd_initialization
from .local_trace_fit import _move_left, _move_right
from .causal_brickwall import _identity, _compose_site, factor_gate, gate_row_sweep
from .two_layer_candidate import (overlap, overlap_step, overlap_right_step,
    open_left, _candidate_two_site_sweep_certified)


@torch.no_grad()
def compile_period(dimensions, reference, bonds, gates, embeddings=None):
    rows=[]; diagnostics=[]
    for bs, gs in zip(bonds, gates):
        cores=[_identity(q,reference) for q in dimensions]; records=[]
        for i,g in zip(bs,gs):
            left,right,info=factor_gate(g,*dimensions[i:i+2])
            cores[i:i+2]=[left,right];records.append(info)
        rows.append(cores);diagnostics.append(records)
    first=rows[0]
    if embeddings is not None:
        first=[_compose_site(u,e.reshape(1,1,*e.shape)) for u,e in zip(first,embeddings)]
    return dict(dimensions=list(dimensions),bonds=copy.deepcopy(bonds),
        gates=[[g.clone() for g in row] for row in gates],rows=rows,
        mpo=[_compose_site(v,u) for u,v in zip(first,rows[1])],
        right_embeddings=embeddings,factorization_diagnostics=diagnostics)


def compile_periods(circuit):
    dims=circuit.dimensions;bs=[list(range(j,len(dims)-1,2)) for j in (0,1)]
    if circuit.bonds!=(bs[0]+bs[1])*2 or circuit.base_alignment is not None:
        raise ValueError('Two standard brickwall periods and product embeddings required')
    n=len(bs[0])+len(bs[1]);split=len(bs[0]);periods=[]
    for p in (0,1):
        gates=[circuit.gates[p*n:p*n+split],circuit.gates[p*n+split:(p+1)*n]]
        periods.append(compile_period(dims,circuit.embeddings[0],bs,gates,
            circuit.embeddings if p==0 else None))
    return periods


def certificate(circuit,periods):
    values=[float(torch.linalg.matrix_norm(e.mH@e-torch.eye(e.shape[1],
        dtype=e.dtype,device=e.device))) for e in circuit.embeddings]
    values.extend(d['reconstructed_gate_gram_frobenius_defect']
        for p in periods for row in p['factorization_diagnostics'] for d in row)
    return dict(maximum_local_frobenius_defect=max(values,default=0.),
        global_operator_defect_upper_bound=math.expm1(sum(math.log1p(v) for v in values)),
        certificate_method='product_embeddings_and_all_exact_unitary_gate_factors')


def sync_gates(circuit,periods):
    circuit.gates=[g for p in periods for row in p['gates'] for g in row]


@torch.no_grad()
def polar_pass(source,candidate,circuit,periods,*,forward,max_workspace_bytes,
               row_progress=None,unitary_solver=None):
    events=[]
    for p in ((0,1) if forward else (1,0)):
        if p==0:
            lower=periods[0]
            # The inverse period reverses both row order and each gate.
            state=compile_period(circuit.dimensions,source[0],lower['bonds'][::-1],
                [[g.mH.contiguous() for g in row] for row in lower['gates'][::-1]])
            aa=[torch.einsum('lrpk,qk->lrpq',b,e.conj())
                for b,e in zip(candidate,circuit.embeddings)]
            bb=source
            first=[u.transpose(2,3).conj() for u in periods[1]['mpo']]
        else:
            state=periods[1];aa=source;bb=candidate;first=periods[0]['mpo']
        for row in ((0,1) if forward else (1,0)):
            actual_row=1-row if p==0 else row
            updates=gate_row_sweep(aa,bb,first,state,actual_row,forward=forward,
                max_workspace_bytes=max_workspace_bytes,
                unitary_solver=unitary_solver)
            for event in updates:
                event.update(period=p,row=row,adjoint_environment=(p==0))
            events.extend(updates)
            if row_progress:row_progress(p,row,updates)
        if p==0:
            gates=[[g.mH.contiguous() for g in row] for row in state['gates'][::-1]]
            periods[0]=compile_period(circuit.dimensions,source[0],lower['bonds'],
                gates,circuit.embeddings)
    sync_gates(circuit,periods)
    return events


@torch.no_grad()
def stationarity(source,candidate,first,second,target_norm):
    """Same mixed-canonical one-site gradient diagnostic, without a fused W."""
    b=[x.clone() for x in candidate];n=len(b)
    for i in range(n-1,0,-1):_move_left(b,i)
    boundary=source[0].new_ones(1,1,1,1);right=[None]*(n+1);right[n]=boundary
    for i in range(n-1,-1,-1):
        right[i]=overlap_right_step(right[i+1],source[i],b[i],first[i],second[i])
    left=boundary;maximum=0.
    for i in range(n):
        half=open_left(left,source[i],first[i],second[i])
        rhs=torch.einsum('cbztpk,bdzt->cdpk',half,right[i+1]).conj()
        maximum=max(maximum,2*float(torch.linalg.vector_norm(b[i]-rhs))/math.sqrt(target_norm))
        if i<n-1:
            _move_right(b,i)
            left=overlap_step(left,source[i],b[i],first[i],second[i])
    return maximum


@torch.no_grad()
def fit(source,*,max_spatial,max_kraus,sweeps=100,tolerance=1e-8,seed=2718,
        max_workspace_bytes=56*2**30,max_auxiliary_bond=4096,progress=None,
        plateau_window=5,plateau_relative_tolerance=1e-6,initial_pair=None):
    started=time.perf_counter()
    target=[torch.nn.functional.pad(a.detach().clone(),(0,max(0,max_kraus-a.shape[-1]))) for a in source]
    na=float(norm_squared(target))
    if not math.isfinite(na) or na<=0:raise ValueError('Positive target norm required')
    bonds=list(range(0,len(source)-1,2))+list(range(1,len(source)-1,2))
    if initial_pair is None:
        b,circuit=single_site_svd_initialization(target,max_spatial,max_kraus,2,seed,active_bonds=bonds)
    else:
        b,circuit=copy.deepcopy(initial_pair)
        if len(b)!=len(target) or circuit.dimensions!=[a.shape[-1] for a in target]:
            raise ValueError('Warm-start dimensions do not match the fixed target')
        for i,(a,z,e) in enumerate(zip(target,b,circuit.embeddings)):
            if z.shape[2]!=a.shape[2] or z.shape[-1]>max_kraus or max(z.shape[:2])>max_spatial:
                raise ValueError('Warm candidate exceeds physical/Kraus/spatial caps')
            if tuple(e.shape)!=(a.shape[-1],z.shape[-1]):
                raise ValueError('Embedding does not match warm candidate')
            if (i==0 and z.shape[0]!=1) or (i==len(b)-1 and z.shape[1]!=1):
                raise ValueError('Invalid open boundary')
            if i and b[i-1].shape[1]!=z.shape[0]:
                raise ValueError('Warm candidate has inconsistent spatial bonds')
    periods=compile_periods(circuit);caps=[x.shape[1] for x in b[:-1]]
    records=[];best=None;cycle_losses=[];plateau_checks=[];all_events=[];inner_records=[]
    passes=completed=total_updates=0;gate_seconds=inner_seconds=0.;max_bond=max_factor_bond=1
    stop_reason='sweep_limit'

    def evaluate(stage,cycle):
        nonlocal best,max_bond,max_factor_bond
        first,second=[p['mpo'] for p in periods]
        max_factor_bond=max(max_factor_bond,max(x.shape[1] for net in (first,second) for x in net))
        max_bond=max(max_bond,max(u.shape[1]*v.shape[1] for u,v in zip(first,second)))
        if max_bond>max_auxiliary_bond:raise MemoryError('Implicit auxiliary product bond exceeds cap')
        nb=float(norm_squared(b));ov=complex(overlap(target,b,first,second))
        raw=(na+nb-2*ov.real)/na
        if not math.isfinite(raw) or raw < -1e-9:
            raise FloatingPointError('Invalid factorized purification objective')
        value=max(0.,raw)
        if records and value>records[-1]['relative_cost']+1e-9:
            raise FloatingPointError('Factorized polar/ALS increased the objective')
        improved=best is None or value<best['relative_cost']
        if improved:
            best=dict(relative_cost=value,candidate=[a.clone() for a in b],
                circuit=copy.deepcopy(circuit),candidate_norm_squared=nb,overlap=ov,
                certificate=certificate(circuit,periods),evaluation=len(records)+1,stage=stage)
        row=dict(stage=stage,cycle=cycle,evaluation=len(records)+1,relative_cost=value,
            best_relative_cost=best['relative_cost'],loss=value*na,accepted=True,improved=improved,
            seconds=time.perf_counter()-started,factorized_brickwall_periods=True)
        records.append(row)
        if progress:progress(dict(row))
        return value

    value=evaluate('initial',0);cycle_losses.append(best['relative_cost'])
    for cycle in range(1,sweeps+1):
        if value<=tolerance:stop_reason='target_tolerance';break
        def row_progress(p,row,updates):
            if progress:progress(dict(stage='polar_gate_row',cycle=cycle,period=p,row=row,
                gate_updates=len(updates),best_relative_cost=best['relative_cost'],
                seconds=time.perf_counter()-started))
        t=time.perf_counter()
        events=polar_pass(target,b,circuit,periods,forward=bool(cycle%2),
            max_workspace_bytes=max_workspace_bytes,row_progress=row_progress)
        gate_seconds+=time.perf_counter()-t;passes+=1;total_updates+=len(events)
        all_events.extend(dict(cycle=cycle,**e) for e in events)
        value=evaluate('polar_gate_pass',cycle)
        if value<=tolerance:stop_reason='target_tolerance';break
        t=time.perf_counter()
        b,events=_candidate_two_site_sweep_certified(target,b,periods[0]['mpo'],periods[1]['mpo'],
            bond_caps=caps,max_workspace_bytes=max_workspace_bytes,candidate_solver='exact',
            svd_driver='gesvd',certificate=certificate(circuit,periods))
        inner_seconds+=time.perf_counter()-t
        inner_records.extend(dict(cycle=cycle,**e) for e in events);completed+=1
        value=evaluate('candidate_als',cycle);cycle_losses.append(best['relative_cost'])
        if value<=tolerance:stop_reason='target_tolerance';break
        if plateau_relative_tolerance is not None and cycle>=plateau_window:
            earlier=cycle_losses[-plateau_window-1]
            improvement=(earlier-best['relative_cost'])/earlier if earlier>0 else 0.
            reached=improvement<plateau_relative_tolerance
            plateau_checks.append(dict(cycle=cycle,relative_improvement=improvement,reached=reached))
            if reached:stop_reason='relative_plateau';break
    answer=best['candidate'];nb=best['candidate_norm_squared'];best_circuit=best['circuit']
    if not math.isfinite(nb) or nb<=0:raise FloatingPointError('Invalid optimized candidate norm')
    del periods
    best_periods=compile_periods(best_circuit)
    residual=stationarity(target,answer,*[p['mpo'] for p in best_periods],na)
    answer[0]=answer[0]/math.sqrt(nb)
    normalized=max(0.,2-2*best['overlap'].real/math.sqrt(na*nb))
    if best['relative_cost']<=tolerance:stop_reason='target_tolerance'
    info=dict(method='alternating_polar_two_site_als_exact_mpu',mode='alternating_polar',
        optimizer='polar',mpu_layout='brickwall',mpu_depth=2,mpu_gate_rows=4,
        factorized_brickwall_periods=True,composed_isometry_mpo_formed=False,
        warm_start_used=initial_pair is not None,
        source_truncated=False,fixed_target=True,dense_contractions=False,
        cached_environments=True,embeddings_absorbed=True,reused_als_environments=False,
        gate_environment_backend='factorized_two_periods_cached_rows_adjoint_lower',
        polar_passes=passes,polar_gate_passes=passes,polar_gate_updates=total_updates,
        outer_rounds_completed=completed,polar_sweep_limit=sweeps,polar_als_sweeps=1,
        relative_cost=best['relative_cost'],normalized_purification_residual_squared=normalized,
        trace_distance_upper_bound=math.sqrt(normalized),converged=best['relative_cost']<=tolerance,
        stop_reason=stop_reason,numerical_failure=None,plateau_checks=plateau_checks,
        plateau_window=plateau_window,plateau_relative_tolerance=plateau_relative_tolerance,
        initial_cost=records[0]['loss'],final_cost=best['relative_cost']*na,
        target_norm_squared=na,candidate_norm_squared_before_normalization=nb,
        unnormalized_overlap_real=best['overlap'].real,
        maximum_factor_isometry_defect=best['certificate']['maximum_local_frobenius_defect'],
        maximum_auxiliary_bond=max_bond,maximum_compilation_removed_weight=0.,
        maximum_auxiliary_factor_bond=max_factor_bond,
        circuit_bonds=list(best_circuit.bonds),spatial_caps=caps,
        objective_evaluations=len(records),stage_records=records,evaluations=records,
        cost_history=[r['loss'] for r in records],polar_events=all_events,
        inner_evaluation_records=inner_records,candidate_sweeps=completed,
        inner_pair_updates=len(inner_records),candidate_svd_driver='gesvd',
        returned_evaluation=best['evaluation'],returned_stage=best['stage'],
        returned_candidate_inner_stationarity_norm=residual,
        returned_candidate_inner_stationary=residual<=1e-10,stationarity_policy='final',
        gate_pass_seconds=gate_seconds,inner_fit_seconds=inner_seconds,
        seconds=time.perf_counter()-started,
        limitation='Depth four retains both full two-row period MPOs; no full four-row MPO is formed.')
    return answer,best_circuit,info
