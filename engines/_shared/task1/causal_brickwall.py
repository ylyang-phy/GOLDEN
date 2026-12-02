"""Exact causal isometry followed by an independently optimized brickwall.

W = V_odd V_even W0. W0 has forward Stiefel cores; every gate of V is
unitary. Only V is compiled to an MPO, with bond at most q**2 for one
brickwall period. W0 and V remain separate in every physical contraction.
No complete composed isometry, density matrix, or target truncation is used.
"""
from __future__ import annotations

import math
from numbers import Integral
import time

import torch
from .environment_cache import EnvironmentCache

from lpdo.fixed_target_isometry_tn import norm_squared
from . import sequential_isometry as seq
from .bidirectional_isometry import polar_layer_sweep
from .two_layer_candidate import (
    _candidate_two_site_sweep_certified, _validate, overlap, overlap_step,
    overlap_right_step, remove_redundant_spatial_dimensions, workspace_estimate)


def _identity(q,reference):
    return torch.eye(q,dtype=reference.dtype,device=reference.device).reshape(1,1,q,q)


def _compose_site(after,before):
    core=torch.einsum('abqm,cdmk->acbdqk',after,before)
    return core.reshape(after.shape[0]*before.shape[0],after.shape[1]*before.shape[1],
                        after.shape[2],before.shape[3]).contiguous()


@torch.no_grad()
def factor_gate(gate,q,r):
    """Exact identity factorization, otherwise retain every singular value."""
    if gate.shape!=(q*r,q*r) or not bool(torch.isfinite(gate).all()):
        raise ValueError('Invalid square Kraus gate')
    identity=torch.eye(q*r,dtype=gate.dtype,device=gate.device)
    if torch.equal(gate,identity):
        # This equality is exact: a nearly identity gate takes the unchanged
        # full-SVD path. No singular-value threshold or approximation is used.
        return _identity(q,gate),_identity(r,gate),dict(bond_dimension=1,
            discarded_singular_values=0,reconstruction_frobenius_error=0.,
            reconstructed_gate_gram_frobenius_defect=0.,
            original_gate_gram_frobenius_defect=0.,exact_identity_factorization=True)
    matrix=gate.reshape(q,r,q,r).permute(0,2,1,3).reshape(q*q,r*r)
    u,s,vh=torch.linalg.svd(matrix,full_matrices=False)
    rank=s.numel();root=s.sqrt()
    left=(u*root).T.reshape(1,rank,q,q).contiguous()
    right=(root[:,None]*vh).reshape(rank,1,r,r).contiguous()
    reconstructed=torch.einsum('amij,mbkl->abikjl',left,right).reshape(q*r,q*r)
    defect=float(torch.linalg.matrix_norm(reconstructed.mH@reconstructed-identity))
    original=float(torch.linalg.matrix_norm(gate.mH@gate-identity))
    if max(defect,original)>1e-9:
        raise ValueError('The brickwall requires unitary gates')
    return left,right,dict(bond_dimension=rank,discarded_singular_values=0,
        reconstruction_frobenius_error=float(torch.linalg.matrix_norm(reconstructed-gate)),
        reconstructed_gate_gram_frobenius_defect=defect,
        original_gate_gram_frobenius_defect=original,exact_identity_factorization=False)


@torch.no_grad()
def compile_unitary(dimensions,reference,initial_gates=None,*,right_embeddings=None):
    """Return mutable row state; composing V with W0 is never necessary."""
    dimensions=list(dimensions);bonds=[list(range(j,len(dimensions)-1,2)) for j in (0,1)]
    if initial_gates is not None and (len(initial_gates)!=2 or any(
            len(gs)!=len(bs) for gs,bs in zip(initial_gates,bonds))):
        raise ValueError('One gate per even/odd brickwall bond is required')
    gates=[];rows=[];diagnostics=[]
    for row,bs in enumerate(bonds):
        cores=[_identity(q,reference) for q in dimensions];gg=[];dd=[]
        for j,i in enumerate(bs):
            gate=(torch.eye(dimensions[i]*dimensions[i+1],dtype=reference.dtype,device=reference.device)
                if initial_gates is None else initial_gates[row][j].detach().clone())
            left,right,info=factor_gate(gate,dimensions[i],dimensions[i+1])
            cores[i:i+2]=[left,right];gg.append(gate);dd.append(info)
        gates.append(gg);rows.append(cores);diagnostics.append(dd)
    if right_embeddings is not None:
        if len(right_embeddings)!=len(dimensions) or any(
                e.ndim!=2 or e.shape[0]!=q for e,q in zip(right_embeddings,dimensions)):
            raise ValueError('One matching local right embedding is required per site')
        # Form V_odd (V_even E) directly. The full square V MPO can be much
        # larger than the rectangular alignment actually used by the fit.
        mpo=[_compose_site(o,_compose_site(e,w.reshape(1,1,*w.shape)))
             for e,o,w in zip(rows[0],rows[1],right_embeddings)]
    else:
        mpo=[_compose_site(o,e) for e,o in zip(rows[0],rows[1])]
    return dict(dimensions=dimensions,bonds=bonds,gates=gates,rows=rows,mpo=mpo,
        right_embeddings=right_embeddings,factorization_diagnostics=diagnostics)


def isometry_certificate(first,unitary):
    first_info=seq.isometry_defects(first,orientation='forward')
    values=first_info['local_defects']+[x['reconstructed_gate_gram_frobenius_defect']
        for row in unitary['factorization_diagnostics'] for x in row]
    delta=math.expm1(sum(math.log1p(x) for x in values))
    return dict(maximum_local_frobenius_defect=max(values,default=0.),
        global_operator_defect_upper_bound=delta,first_layer=first_info,
        certificate_method='forward_Stiefel_and_reconstructed_unitary_gate_product',
        gate_factorizations=unitary['factorization_diagnostics'])


def open_gate_workspace(a,b,w,prefix,suffix,element_size=16,max_intermediate_bytes=2**30):
    """Chunk the open B-right index; no factorized W0/V bond is squared."""
    al,ar,p,q=a;bl,br,_,k=b;wl,wr,m,_=w
    pl,pr,n,_=prefix;sl,sr,_,u=suffix
    per=[al*wl*pl*sl*p*k,al*pl*sl*p*wr*m,al*sl*p*wr*pr*n,
         al*p*wr*pr*n*sr*q*u,ar*wr*pr*sr*u*n]
    chunk=max(1,min(br,max_intermediate_bytes//(element_size*max(per))))
    return dict(chunk_size=chunk,chunks=(br+chunk-1)//chunk,
        maximum_chunk_intermediate_bytes=max(per)*chunk*element_size,
        half_bytes=per[-1]*br*element_size)


@torch.no_grad()
def _open_gate_half(environment,a,b,w,prefix,suffix,*,max_intermediate_bytes=2**30):
    """Open gate half axes: (A right,B right,W0 right,P right,S right,out,in)."""
    if not isinstance(max_intermediate_bytes,Integral) or max_intermediate_bytes<1:
        raise ValueError('A positive intermediate byte budget is required')
    plan=open_gate_workspace(a.shape,b.shape,w.shape,prefix.shape,suffix.shape,
                             a.element_size(),max_intermediate_bytes)
    result=None
    for start in range(0,b.shape[1],plan['chunk_size']):
        stop=min(b.shape[1],start+plan['chunk_size'])
        work=torch.einsum('acxyz,cdpk->axyzdpk',environment,b[:,start:stop])
        work=torch.einsum('axyzdpk,xrmk->ayzdprm',work,w.conj())
        work=torch.einsum('ayzdprm,ytnm->azdprtn',work,prefix.conj())
        work=torch.einsum('azdprtn,zvqu->adprtnvqu',work,suffix.conj())
        work=torch.einsum('adprtnvqu,abpq->bdrtvun',work,a.conj())
        if plan['chunks']==1:return work
        if result is None:
            shape=list(work.shape);shape[1]=b.shape[1]
            result=work.new_empty(shape)
        result[:,start:stop]=work
    return result


@torch.no_grad()
def gate_environment(left,right,source,candidate,first,unitary,row,index,*,
                     max_intermediate_bytes=2**30):
    """Exact real-overlap gradient of one gate, with cached exterior networks."""
    bond=unitary['bonds'][row][index];q,r=unitary['dimensions'][bond:bond+2]
    even,odd=unitary['rows']
    prefix=[_identity(z,source[0]) for z in (q,r)] if row==0 else even[bond:bond+2]
    suffix=odd[bond:bond+2] if row==0 else [_identity(z,source[0]) for z in (q,r)]
    # The compiled V bond is ordered (odd,even), whereas the open contraction
    # uses (prefix=even,suffix=odd). No gauge transformation is performed.
    le=left.reshape(*left.shape[:3],suffix[0].shape[0],prefix[0].shape[0]).transpose(3,4)
    re=right.reshape(*right.shape[:3],suffix[1].shape[1],prefix[1].shape[1]).transpose(3,4)
    h1=_open_gate_half(le,source[bond],candidate[bond],first[bond],prefix[0],suffix[0],
        max_intermediate_bytes=max_intermediate_bytes)
    h2=_open_gate_half(re,*[x.transpose(0,1) for x in (
        source[bond+1],candidate[bond+1],first[bond+1],prefix[1],suffix[1])],
        max_intermediate_bytes=max_intermediate_bytes)
    return torch.einsum('abijkuv,abijkxy->uxvy',h1,h2).reshape(q*r,q*r)


@torch.no_grad()
def gate_row_sweep(source,candidate,first,unitary,row,*,forward=True,
        deadline=None,max_workspace_bytes=32*2**30,max_intermediate_bytes=2**30,
        unitary_solver=None):
    """Sweep a disjoint row; only its two V cores change at each gate update."""
    if row not in (0,1):raise ValueError('Brickwall row must be zero or one')
    def expired():return deadline is not None and time.perf_counter()>=deadline
    if expired():return []
    v=unitary['mpo'];length=len(source);boundary=source[0].new_ones((1,1,1,1))
    embedded=unitary.get('right_embeddings')
    # Exterior contractions may absorb E; the open gate environment below
    # still uses the original E and the original two unitary rows.
    exterior_first=([_identity(e.shape[1],source[0]) for e in embedded]
                    if embedded is not None else first)
    estimate=workspace_estimate(source,candidate,exterior_first,v)
    if estimate['estimated_workspace_bytes']>max_workspace_bytes:
        raise MemoryError('Causal brickwall physical contraction workspace exceeds guard')
    if forward:
        fixed=EnvironmentCache([None]*(length+1),boundary,estimate['cache_offloaded']);fixed[-1]=boundary
        for i in range(length-1,-1,-1):
            if expired():return []
            fixed[i]=overlap_right_step(fixed[i+1],source[i],candidate[i],exterior_first[i],v[i])
        order=range(len(unitary['bonds'][row]));position=0
    else:
        fixed=EnvironmentCache([boundary],boundary,estimate['cache_offloaded'])
        for a,b,u,x in zip(source,candidate,exterior_first,v):
            if expired():return []
            fixed.append(overlap_step(fixed[-1],a,b,u,x))
        order=range(len(unitary['bonds'][row])-1,-1,-1);position=length
    running=boundary;events=[]
    for j in order:
        if expired():break
        i=unitary['bonds'][row][j]
        if forward:
            while position<i:
                if expired():return events
                running=overlap_step(running,source[position],candidate[position],exterior_first[position],v[position]);position+=1
            left,right=running,fixed[i+2]
        else:
            while position>i+2:
                if expired():return events
                position-=1
                running=overlap_right_step(running,source[position],candidate[position],exterior_first[position],v[position])
            left,right=fixed[i],running
        environment=gate_environment(left,right,source,candidate,first,unitary,row,j,
            max_intermediate_bytes=max_intermediate_bytes)
        old=unitary['gates'][row][j]
        before=float(torch.vdot(environment.flatten(),old.flatten()).real)
        if unitary_solver is None:
            u,_,vh=torch.linalg.svd(environment,full_matrices=False);proposed=u@vh
        else:
            proposed=unitary_solver(environment,old,i)
        after=float(torch.vdot(environment.flatten(),proposed.flatten()).real)
        if after<before-1e-11*max(1.,abs(before),abs(after)):
            raise FloatingPointError('Unitary gate polar update decreased the exact overlap')
        lc,rc,info=factor_gate(proposed,*unitary['dimensions'][i:i+2])
        unitary['gates'][row][j]=proposed;unitary['rows'][row][i:i+2]=[lc,rc]
        unitary['factorization_diagnostics'][row][j]=info
        for site in (i,i+1):
            lower=unitary['rows'][0][site]
            if embedded is not None:
                lower=_compose_site(lower,embedded[site].reshape(1,1,*embedded[site].shape))
            v[site]=_compose_site(unitary['rows'][1][site],lower)
        events.append(dict(row=row,gate=j,bond=i,forward=forward,
            overlap_before=before,overlap_after=after,**info))
    return events


@torch.no_grad()
def audit(source,candidate,first,unitary):
    na=float(norm_squared(source));nb=float(norm_squared(candidate))
    if min(na,nb)<=0:raise FloatingPointError('Positive source and candidate norms required')
    ov=complex(overlap(source,candidate,first,unitary['mpo']))
    cert=isometry_certificate(first,unitary);delta=cert['global_operator_defect_upper_bound']
    raw=(na+nb-2*ov.real)/na;normalized=2-2*ov.real/math.sqrt(na*nb)
    if min(raw,normalized)<-max(1e-10,2*delta):
        raise FloatingPointError('Materially negative isometric objective')
    correction=delta/(1+math.sqrt(max(0.,1-delta)))
    return dict(relative_purification_loss=max(0.,raw),normalized_purification_loss=max(0.,normalized),
        normalized_purification_squared_error_upper_bound=(math.sqrt(max(0.,normalized+delta))+correction)**2,
        source_norm_squared=na,candidate_norm_squared=nb,overlap_real=ov.real,overlap_imag=ov.imag,
        global_operator_isometry_defect_upper_bound=delta,
        maximum_local_isometry_defect=cert['maximum_local_frobenius_defect'],
        unitary_mpo_bonds=[1]+[int(c.shape[1]) for c in unitary['mpo']],
        sequential_bonds=[1]+[int(c.shape[1]) for c in first],
        composed_isometry_formed=False)


@torch.no_grad()
def fit_causal_brickwall(source,initial,initial_sequential,*,max_spatial,
        initial_gates=None,sweeps=10,max_seconds=300,tolerance=1e-4,
        candidate_solver='subspace',svd_driver=None,power_iterations=0,
        optimize_sequential=True,update_candidate=True,max_workspace_bytes=32*2**30,
        progress=None,checkpoint_callback=None):
    """Bounded prototype returning raw B, W0, two rows of gates, and metrics."""
    if (not isinstance(max_spatial,Integral) or max_spatial<1 or sweeps<0
            or not 0<max_seconds<=3600 or not math.isfinite(tolerance) or tolerance<0):
        raise ValueError('Invalid causal brickwall fit budget')
    started=time.perf_counter();deadline=started+max_seconds
    a=[c.detach().clone() for c in source]
    b,gauge=remove_redundant_spatial_dimensions(initial)
    first=[c.detach().clone() for c in initial_sequential]
    unitary=compile_unitary([c.shape[3] for c in a],a[0],initial_gates)
    _validate(a,b,first,unitary['mpo'])
    if max(max(c.shape[:2]) for c in b)>max_spatial:raise ValueError('Initial candidate exceeds spatial cap')
    if isometry_certificate(first,unitary)['maximum_local_frobenius_defect']>1e-9:
        raise ValueError('The initial sequential map is not isometric')
    dims=[c.shape[2]*c.shape[3] for c in b]
    caps=[min(max_spatial,math.prod(dims[:i+1]),math.prod(dims[i+1:])) for i in range(len(b)-1)]
    history=[]
    def record(stage,cycle,updates=0):
        row=dict(audit(a,b,first,unitary),stage=stage,cycle=cycle,updates=updates,
            elapsed_seconds=time.perf_counter()-started)
        if history and row['relative_purification_loss']>history[-1]['relative_purification_loss']+1e-9:
            raise FloatingPointError('Causal brickwall fit increased its global objective')
        history.append(row)
        if progress:progress(row)
        if checkpoint_callback:checkpoint_callback(row,b,first,unitary['gates'])
        return row
    record('initial',0)
    for cycle in range(1,sweeps+1):
        if time.perf_counter()>=deadline or history[-1]['normalized_purification_squared_error_upper_bound']<=tolerance:break
        for row in (0,1):
            if time.perf_counter()>=deadline:break
            events=gate_row_sweep(a,b,first,unitary,row,forward=bool(cycle%2),
                deadline=deadline,max_workspace_bytes=max_workspace_bytes)
            record('gate_even' if row==0 else 'gate_odd',cycle,len(events))
        if optimize_sequential and time.perf_counter()<deadline:
            first,_,events=polar_layer_sweep(a,b,first,unitary['mpo'],layer=0,forward=bool(cycle%2),
                deadline=deadline,max_workspace_bytes=max_workspace_bytes)
            record('sequential_polar',cycle,len(events))
        if update_candidate and time.perf_counter()<deadline:
            b,events=_candidate_two_site_sweep_certified(a,b,first,unitary['mpo'],bond_caps=caps,
                max_workspace_bytes=max_workspace_bytes,deadline=deadline,direction='right' if cycle%2 else 'left',
                candidate_solver=candidate_solver,svd_driver=svd_driver,power_iterations=power_iterations,
                certificate=isometry_certificate(first,unitary))
            record('candidate',cycle,len(events))
    return b,first,unitary['gates'],dict(method='causal_isometry_plus_one_brickwall_period',
        history=history,initial=history[0],final=history[-1],initial_gauge_preparation=gauge,
        candidate_is_normalized=False,compiled_composed_isometry=False,
        elapsed_seconds=time.perf_counter()-started,candidate_solver=candidate_solver,
        svd_driver=svd_driver,power_iterations=power_iterations)
