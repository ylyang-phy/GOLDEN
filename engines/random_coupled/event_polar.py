"""Exact global polar/ALS on the complete IPD auxiliary event network.

Each event acts on the RIGHT of the purification matrix: A -> A W.
Pair unitaries and intervening rectangular embeddings are retained in order.
The original A is never projected or replaced by the IPD approximation.
No dense purification, density, or global auxiliary isometry is constructed.
"""
import copy
import math
import time
import numpy as np
import opt_einsum as oe
from opt_einsum.path_random import RandomGreedy
import torch

from lpdo_sim._kernels.fixed_target_isometry_tn import norm_squared
from lpdo_sim._kernels.local_trace_fit import _move_left, _move_right
from tracked_ipd import pair_tensor, split_pair


def certificate(events):
    defects=[]
    for event in events:
        tensor=event['tensor']
        n=len(event['sites'])
        matrix=tensor.reshape(math.prod(tensor.shape[:n]),-1)
        defect=float(torch.linalg.matrix_norm(matrix.mH@matrix-torch.eye(
            matrix.shape[1],dtype=matrix.dtype,device=matrix.device)))
        defects.append(defect)
    return dict(maximum_factor_defect=max(defects,default=0.),
        global_operator_defect_bound=math.expm1(sum(math.log1p(x) for x in defects)),
        unitary_factors=sum(e['kind']=='unitary' for e in events),
        embedding_factors=sum(e['kind']=='embedding' for e in events))


def output_dimensions(source,events):
    dimensions=[a.shape[-1] for a in source]
    for event in events:
        n=len(event['sites']);shape=event['tensor'].shape
        assert tuple(dimensions[i] for i in event['sites'])==shape[:n]
        for i,q in zip(event['sites'],shape[n:]):dimensions[i]=q
    return dimensions


@torch.no_grad()
def pad_spatial(cores,D):
    cores=[a.clone() for a in cores]
    # Remove redundant boundary dimensions left by the final Kraus SVD.
    for i in range(len(cores)-1,0,-1):_move_left(cores,i)
    for i in range(len(cores)-1):_move_right(cores,i)
    local=[a.shape[2]*a.shape[3] for a in cores];L=len(cores)
    left=[1];right=[1]*(L+1)
    for q in local:left.append(min(D,left[-1]*q))
    for i in reversed(range(L)):right[i]=min(D,right[i+1]*local[i])
    caps=[min(a,b) for a,b in zip(left,right)]
    out=[]
    for i,a in enumerate(cores):
        b=a.new_zeros(caps[i],caps[i+1],*a.shape[2:])
        assert a.shape[0]<=b.shape[0] and a.shape[1]<=b.shape[1]
        b[:a.shape[0],:a.shape[1]]=a
        out.append(b)
    center=L//2
    for i in range(L-1,center,-1):_move_left(out,i)
    for i in range(center):_move_right(out,i)
    return out


class EventContraction:
    """Cached exact contraction paths; no intermediate tensor truncation."""
    def __init__(self,workspace_bytes=4*2**30):
        self.cache={};self.workspace_bytes=workspace_bytes
        self.path_seconds=0.;self.contraction_seconds=0.;self.calls=0
        self.max_intermediate_elements=0;self.paths=[]

    def contract(self,arrays,indices,output):
        equation=','.join(''.join(oe.get_symbol(i) for i in ix) for ix in indices)
        equation+='->'+''.join(oe.get_symbol(i) for i in output)
        shapes=tuple(tuple(a.shape) for a in arrays)
        key=(equation,shapes)
        if key not in self.cache:
            started=time.perf_counter()
            plans=[]
            for optimizer in ('greedy',RandomGreedy(max_repeats=32,max_time=.3,minimize='flops')):
                path,info=oe.contract_path(equation,*shapes,shapes=True,optimize=optimizer)
                plans.append((path,info))
            allowed=[p for p in plans if int(p[1].largest_intermediate)*16*8<=self.workspace_bytes]
            if not allowed:
                optimizer=RandomGreedy(max_repeats=64,max_time=.7,minimize='size')
                path,info=oe.contract_path(equation,*shapes,shapes=True,optimize=optimizer)
                plans.append((path,info))
                allowed=[p for p in plans if int(p[1].largest_intermediate)*16*8<=self.workspace_bytes]
            if not allowed:
                smallest=min(int(p[1].largest_intermediate) for p in plans)
                raise MemoryError(f'Exact event contraction needs estimated {smallest*16*8/2**30:.2f} GiB, above guard')
            path,info=min(allowed,key=lambda p:p[1].opt_cost)
            self.cache[key]=path
            self.path_seconds+=time.perf_counter()-started
            self.max_intermediate_elements=max(self.max_intermediate_elements,int(info.largest_intermediate))
            self.paths.append(dict(nodes=len(arrays),output_shape=[
                next(a.shape[ix.index(i)] for a,ix in zip(arrays,indices) if i in ix) for i in output],
                largest_intermediate_elements=int(info.largest_intermediate),flops=float(info.opt_cost)))
        started=time.perf_counter()
        result=oe.contract(equation,*arrays,optimize=self.cache[key],backend='torch')
        self.contraction_seconds+=time.perf_counter()-started;self.calls+=1
        return result

    def network(self,source,candidate,events,*,gate=None,pair=None):
        """<B|A W>, or its linear coefficient with a gate/B-pair removed."""
        next_label=0
        def labels(n):
            nonlocal next_label
            result=list(range(next_label,next_label+n));next_label+=n;return result
        L=len(source);alpha=labels(L+1);beta=labels(L+1);physical=labels(L)
        q=labels(L);arrays=[];indices=[]
        for index in (alpha[0],alpha[-1],beta[0],beta[-1]):
            arrays.append(source[0].new_ones(1));indices.append([index])
        for i,a in enumerate(source):
            arrays.append(a);indices.append([alpha[i],alpha[i+1],physical[i],q[i]])
        output=None
        for j,event in enumerate(events):
            sites=event['sites'];new=labels(len(sites));ix=[q[i] for i in sites]+new
            if j==gate:output=ix
            else:arrays.append(event['tensor']);indices.append(ix)
            for i,n in zip(sites,new):q[i]=n
        for i,b in enumerate(candidate):
            if pair is not None and i in (pair,pair+1):continue
            arrays.append(b.conj());indices.append([beta[i],beta[i+1],physical[i],q[i]])
        if pair is not None:
            i=pair;output=[beta[i],physical[i],q[i],beta[i+2],physical[i+1],q[i+1]]
        return self.contract(arrays,indices,[] if output is None else output)


@torch.no_grad()
def fit(source,initial,events,*,D=32,cycles=100,tolerance=1e-8,
        plateau_relative=1e-6,plateau_window=5,workspace_bytes=4*2**30,
        progress=None,checkpoint=None,alignment_passes=10):
    started=time.perf_counter();target=[a.detach().clone() for a in source]
    b=pad_spatial(initial,D);events=copy.deepcopy(events)
    assert output_dimensions(target,events)==[a.shape[-1] for a in b]
    cert=certificate(events);assert cert['global_operator_defect_bound']<1e-8,cert
    engine=EventContraction(workspace_bytes)
    na=float(norm_squared(target));nb=float(norm_squared(b))
    z=complex(engine.network(target,b,events))
    original_initial_cost=max(0.,(na+nb-2*z.real)/na)
    # All retained IPD tensors and gates initialize the fit; no initial reset.
    scale=1.+0.j  # Preserve the normalized IPD B during the fixed-B stage.
    records=[];cycle_losses=[];plateau_checks=[];gate_events=[];best=None
    gate_seconds=als_seconds=0.;reason='cycle_limit';completed=0
    bond_caps=[a.shape[1] for a in b[:-1]]
    selected=[i for i,e in enumerate(events) if e['kind']=='unitary']

    def evaluate(stage,cycle):
        nonlocal best
        nb=float(norm_squared(b));z=complex(engine.network(target,b,events))
        raw=(na+nb-2*z.real)/na
        if not math.isfinite(raw) or raw < -1e-9:raise FloatingPointError(f'Invalid loss: {raw}')
        loss=max(0.,raw)
        if records and loss>records[-1]['relative_cost']+1e-9:
            raise FloatingPointError(f'Objective increased from {records[-1]["relative_cost"]} to {loss}')
        if best is None or loss<best['relative_cost']:
            best=dict(relative_cost=loss,cores=[a.clone() for a in b],events=copy.deepcopy(events),
                      norm_squared=nb,overlap=z,cycle=cycle,stage=stage)
        row=dict(stage=stage,cycle=cycle,relative_cost=loss,best_relative_cost=best['relative_cost'],
                 seconds=time.perf_counter()-started)
        records.append(row)
        if progress:progress(row)
        return loss

    def gate_pass(index,stage):
        nonlocal gate_seconds
        t=time.perf_counter()
        for j in (selected if index%2 else selected[::-1]):
            event=events[j];shape=event['tensor'].shape;n=len(event['sites'])
            env=engine.network(target,b,events,gate=j)
            h=env.conj().reshape(math.prod(shape[:n]),-1)
            u,s,vh=torch.linalg.svd(h,full_matrices=False)
            old=event['tensor'];updated=(u@vh).reshape(shape)
            old_overlap=float((env*old).sum().real);new_overlap=float((env*updated).sum().real)
            if new_overlap<old_overlap-1e-10:raise FloatingPointError('Polar gate descent failed')
            event['tensor']=updated
            gate_events.append(dict(stage=stage,pass_index=index,event=j,bond=event['sites'][0],
                                    overlap_before=old_overlap,overlap_after=new_overlap))
            if progress:progress(dict(stage=stage+'_gate',cycle=index,event=j,
                                      bond=event['sites'][0],seconds=time.perf_counter()-started))
        gate_seconds+=time.perf_counter()-t

    value=evaluate('initial',0)
    fixed_before=[a.clone() for a in b];alignment_records=[value];alignment_checks=[]
    alignment_started=time.perf_counter();alignment_count=0;alignment_reason='pass_limit'
    for index in range(1,alignment_passes+1):
        if value<=tolerance:alignment_reason='target_tolerance';break
        gate_pass(index,'u_alignment');alignment_count=index
        value=evaluate('u_alignment',index);alignment_records.append(value)
        if value<=tolerance:alignment_reason='target_tolerance';break
        if index>=plateau_window:
            old=alignment_records[-plateau_window-1]
            improvement=(old-value)/old if old>0 else 0.
            alignment_checks.append(dict(pass_index=index,relative_improvement=improvement))
            if improvement<plateau_relative:alignment_reason='relative_plateau';break
    assert all(torch.equal(a,c) for a,c in zip(b,fixed_before))
    alignment=dict(passes=alignment_count,max_passes=alignment_passes,
        initial_relative_cost=alignment_records[0],final_relative_cost=value,
        B_unchanged=True,gate_updates=alignment_count*len(selected),stop_reason=alignment_reason,
        loss_history=alignment_records,plateau_checks=alignment_checks,
        seconds=time.perf_counter()-alignment_started)
    cycle_losses.append(value)
    for cycle in range(1,cycles+1):
        if value<=tolerance:reason='target_tolerance';break
        gate_pass(cycle,'alternating_polar')
        value=evaluate('polar_gate_pass',cycle)
        if value<=tolerance:reason='target_tolerance';break
        t=time.perf_counter()
        for forward in (True,False):
            if forward:
                for i in range(len(b)-1,0,-1):_move_left(b,i)
                order=range(len(b)-1)
            else:
                for i in range(len(b)-1):_move_right(b,i)
                order=range(len(b)-2,-1,-1)
            for i in order:
                rhs=engine.network(target,b,events,pair=i)
                b[i],b[i+1],discard=split_pair(rhs,bond_caps[i],0.,forward)
                if progress:progress(dict(stage='candidate_pair',cycle=cycle,bond=i,
                    forward=forward,discarded_weight=discard,seconds=time.perf_counter()-started))
        als_seconds+=time.perf_counter()-t;completed=cycle
        value=evaluate('candidate_als',cycle);cycle_losses.append(value)
        if checkpoint:checkpoint(dict(cycle=cycle,best=best,records=records))
        if value<=tolerance:reason='target_tolerance';break
        if cycle>=plateau_window:
            old=cycle_losses[-plateau_window-1]
            improvement=(old-best['relative_cost'])/old if old>0 else 0.
            plateau_checks.append(dict(cycle=cycle,relative_improvement=improvement))
            if improvement<plateau_relative:reason='relative_plateau';break
    b=best['cores'];events=best['events'];b[0]/=math.sqrt(float(norm_squared(b)))
    info=dict(method='IPD_isometry_initialized_global_polar',
        original_initial_relative_cost=original_initial_cost,initial_relative_cost=records[0]['relative_cost'],
        initial_scalar=[scale.real,scale.imag],relative_cost=best['relative_cost'],
        cycles_completed=completed,stop_reason=reason,records=records,plateau_checks=plateau_checks,
        u_alignment=alignment,initial_B_preserved_during_alignment=True,
        gate_events=gate_events,certificate=certificate(events),
        global_target_unchanged=all(torch.equal(a,c) for a,c in zip(source,target)),
        global_max_cycles=cycles,plateau_relative=plateau_relative,plateau_window=plateau_window,
        gate_seconds=gate_seconds,als_seconds=als_seconds,seconds=time.perf_counter()-started,
        path_seconds=engine.path_seconds,contraction_seconds=engine.contraction_seconds,
        contraction_calls=engine.calls,contraction_paths=engine.paths,
        maximum_intermediate_elements=engine.max_intermediate_elements,
        initial_norm_squared=nb,retained_auxiliary_layout='sequential IPD gates lifted to full auxiliary spaces, followed by fixed product embeddings',
        final_K_profile=[a.shape[-1] for a in b],optimized_unitary_count=len(selected))
    return b,events,info
