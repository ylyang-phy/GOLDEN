"""Factorized candidate ALS for two opposite-causal isometry layers.

W1[left,right,intermediate,input] maps K to r; W2[left,right,output,
intermediate] maps r to q. No composed MPO is formed. Overlap environments
have axes (source, candidate, W1, W2). The candidate normal matrix is the
identity in canonical exterior gauges because W2 W1 is an isometry.
"""
from __future__ import annotations

import math
from numbers import Integral
import time

import torch
from .environment_cache import EnvironmentCache,storage_plan

try:
    from lpdo.local_trace_fit import _move_left,_move_right
except ModuleNotFoundError as error:
    if error.name not in ('lpdo','lpdo.local_trace_fit'):
        raise
    from code_clean.lpdo.local_trace_fit import _move_left,_move_right


def _validate(source, candidate, first, second):
    networks=(source,candidate,first,second)
    if not source or any(len(net)!=len(source) for net in networks):
        raise ValueError('Four nonempty networks with the same length are required')
    for net in networks:
        if any(c.ndim!=4 or min(c.shape)<1 or c.dtype!=torch.complex128
               or c.device!=source[0].device for c in net):
            raise ValueError('Positive complex128 rank-four cores on one device are required')
        if net[0].shape[0]!=1 or net[-1].shape[1]!=1:
            raise ValueError('Open boundary bonds must equal one')
        if any(a.shape[1]!=b.shape[0] for a,b in zip(net,net[1:])):
            raise ValueError('Neighboring virtual bonds must match')
        if any(not bool(torch.isfinite(c).all()) for c in net):
            raise ValueError('Nonfinite network tensor')
    for a,b,u,v in zip(*networks):
        if a.shape[2]!=b.shape[2] or u.shape[3]!=b.shape[3] or v.shape[2]!=a.shape[3] or u.shape[2]!=v.shape[3]:
            raise ValueError('Physical, input, intermediate, or output dimensions disagree')


@torch.no_grad()
def remove_redundant_spatial_dimensions(candidate):
    """Remove only dimension-forced edge redundancy by exact QR gauge moves.

    At cut i the purification Schmidt rank is at most the product of local
    physical*Kraus dimensions on either side. Reduced QR can remove virtual
    columns beyond that bound without truncating any singular value. Interior
    bond caps and numerical rank thresholds are deliberately not applied.
    """
    if not candidate or any(c.ndim!=4 or min(c.shape)<1 for c in candidate):
        raise ValueError('A nonempty network of positive rank-four cores is required')
    if candidate[0].shape[0]!=1 or candidate[-1].shape[1]!=1:
        raise ValueError('Open boundary bonds must equal one')
    if any(a.shape[1]!=b.shape[0] for a,b in zip(candidate,candidate[1:])):
        raise ValueError('Neighboring virtual bonds must match')
    work=[c.detach().clone() for c in candidate]
    before=[1]+[int(c.shape[1]) for c in work]
    dimensions=[int(c.shape[2]*c.shape[3]) for c in work]
    left_limits=[math.prod(dimensions[:i+1]) for i in range(len(work)-1)]
    right_limits=[math.prod(dimensions[i+1:]) for i in range(len(work)-1)]
    right_moves=[];left_moves=[]
    last=max((i for i,(c,cap) in enumerate(zip(work,left_limits)) if c.shape[1]>cap),default=-1)
    for i in range(last+1):
        _move_right(work,i);right_moves.append(i)
    first=min((i for i,(c,cap) in enumerate(zip(work,right_limits)) if c.shape[1]>cap),default=len(work)-1)
    for i in range(len(work)-1,first,-1):
        _move_left(work,i);left_moves.append(i)
    limits=[min(l,r) for l,r in zip(left_limits,right_limits)]
    if any(c.shape[1]>cap for c,cap in zip(work,limits)):
        raise AssertionError('Exact QR failed to remove dimension-forced redundancy')
    after=[1]+[int(c.shape[1]) for c in work]
    return work,dict(method='dimension_forced_reduced_QR_only',
        original_bond_profile=before,bond_profile=after,
        rightward_qr_sites=right_moves,leftward_qr_sites=left_moves,
        changed=before!=after,svd_truncation_performed=False,
        numerical_rank_threshold_used=False,normalization_changed=False)


DEFAULT_HALF_BYTES=2**30
STREAM_THRESHOLD_BYTES=2*2**30
STREAM_HALF_BYTES=2**29


def _open_left_order(environment_shape,source_shape,first_shape,second_shape):
    """Contract the layer that removes the larger incoming memory first."""
    _,bl,ul,vl=environment_shape
    al,ar,p,q=source_shape
    _,ur,r,k=first_shape
    _,vr,_,_=second_shape
    second_first=[ul*vl*ar*p*q,ul*ar*p*vr*r,ar*ur*vr*p*k]
    first_first=[al*vl*ur*r*k,vl*ur*r*k*ar*p*q,ar*ur*vr*p*k]
    return ('first',first_first) if max(first_first)<max(second_first) else ('second',second_first)


def open_left_workspace(environment_shape,source_shape,first_shape,second_shape,
                        element_size=16,max_intermediate_bytes=DEFAULT_HALF_BYTES):
    """Storage model for the staged half, including optional B-bond chunks.

    This counts tensor storage and a packing copy of each einsum input; vendor
    BLAS workspace and allocator fragmentation are not exact byte guarantees.
    """
    _,bl,ul,vl=environment_shape
    _,ar,p,q=source_shape
    _,ur,r,k=first_shape
    _,vr,_,_=second_shape
    order,per=_open_left_order(environment_shape,source_shape,first_shape,second_shape)
    chunk=max(1,min(bl,max_intermediate_bytes//(element_size*max(per))))
    stages=[x*chunk*element_size for x in per]
    environment_chunk=math.prod(environment_shape)*element_size*chunk//bl
    final=per[-1]*bl*element_size
    peak=max(2*environment_chunk+stages[0],2*stages[0]+stages[1],2*stages[1]+stages[2])
    if chunk<bl:peak+=final
    return dict(chunk_size=chunk,chunks=(bl+chunk-1)//chunk,contraction_order=order,
                final_half_bytes=final,packed_live_bytes=peak,
                maximum_chunk_intermediate_bytes=max(stages))


def _open_left_full(environment, source_core, first_core, second_core):
    order,_=_open_left_order(environment.shape,source_core.shape,first_core.shape,second_core.shape)
    if order=='first':
        half=torch.einsum('acxy,xzmk->acyzmk',environment,first_core.conj())
        half=torch.einsum('acyzmk,abpq->cyzmkbpq',half,source_core.conj())
        return torch.einsum('cyzmkbpq,ytqm->cbztpk',half,second_core.conj())
    half=torch.einsum('acxy,abpq->cxybpq',environment,source_core.conj())
    half=torch.einsum('cxybpq,ytqr->cxbptr',half,second_core.conj())
    return torch.einsum('cxbptr,xzrk->cbztpk',half,first_core.conj())


def open_left(environment, source_core, first_core, second_core,*,
              max_intermediate_bytes=DEFAULT_HALF_BYTES):
    """Half RHS, axes (B_left,A_right,W1_right,W2_right,p,K).

    Consume one source core and the two layer cores separately. In particular,
    neither the two layer memories nor two neighboring source cores are fused
    into an operator to be stored along the chain.
    """
    if isinstance(max_intermediate_bytes,bool) or not isinstance(max_intermediate_bytes,Integral) or max_intermediate_bytes<1:
        raise ValueError('A positive integer half-intermediate budget is required')
    plan=open_left_workspace(environment.shape,source_core.shape,first_core.shape,
        second_core.shape,source_core.element_size(),max_intermediate_bytes)
    if plan['chunks']==1:
        return _open_left_full(environment,source_core,first_core,second_core)
    bl=environment.shape[1]
    result=source_core.new_empty((bl,source_core.shape[1],first_core.shape[1],
        second_core.shape[1],source_core.shape[2],first_core.shape[3]))
    for start in range(0,bl,plan['chunk_size']):
        stop=min(bl,start+plan['chunk_size'])
        result[start:stop]=_open_left_full(environment[:,start:stop],source_core,first_core,second_core)
    return result


def overlap_workspace(environment_shape,a_shape,b_shape,u_shape,v_shape,element_size=16):
    final=environment_shape[1]*a_shape[1]*u_shape[1]*v_shape[1]*a_shape[2]*u_shape[3]*element_size
    chunk=environment_shape[1]
    if final>STREAM_THRESHOLD_BYTES:
        chunk=max(1,min(chunk,STREAM_HALF_BYTES*chunk//final))
    shape=list(environment_shape);shape[1]=chunk
    plan=open_left_workspace(shape,a_shape,u_shape,v_shape,element_size)
    output=a_shape[1]*b_shape[1]*u_shape[1]*v_shape[1]*element_size
    return dict(chunk_size=chunk,packed_live_bytes=max(plan['packed_live_bytes'],
                2*plan['final_half_bytes']+2*output))


def overlap_step(environment, source_core, candidate_core, first_core, second_core):
    plan=overlap_workspace(environment.shape,source_core.shape,candidate_core.shape,
                           first_core.shape,second_core.shape,source_core.element_size())
    if plan['chunk_size']<environment.shape[1]:
        result=None
        for start in range(0,environment.shape[1],plan['chunk_size']):
            stop=min(environment.shape[1],start+plan['chunk_size'])
            half=open_left(environment[:,start:stop],source_core,first_core,second_core)
            value=torch.einsum('cbztpk,cdpk->bdzt',half,candidate_core[start:stop])
            result=value if result is None else result+value
        return result
    half=open_left(environment,source_core,first_core,second_core)
    return torch.einsum('cbztpk,cdpk->bdzt',half,candidate_core)


def overlap_right_step(environment, source_core, candidate_core, first_core, second_core):
    return overlap_step(environment,source_core.transpose(0,1),candidate_core.transpose(0,1),
                        first_core.transpose(0,1),second_core.transpose(0,1))


def overlap(source, candidate, first, second):
    environment=source[0].new_ones((1,1,1,1))
    for a,b,u,v in zip(source,candidate,first,second):
        environment=overlap_step(environment,a,b,u,v)
    return environment.squeeze()


def pair_workspace(left_shape,right_shape,source_pair,first_pair,second_pair,element_size=16):
    a,b=source_pair;u,v=first_pair;x,y=second_pair
    bp=(b[1],b[0],b[2],b[3]);vp=(v[1],v[0],v[2],v[3]);yp=(y[1],y[0],y[2],y[3])
    lp=open_left_workspace(left_shape,a,u,x,element_size)
    rp=open_left_workspace(right_shape,bp,vp,yp,element_size)
    largest=max(lp['final_half_bytes'],rp['final_half_bytes']);chunk=x[1]
    if largest>STREAM_THRESHOLD_BYTES:chunk=max(1,min(chunk,STREAM_HALF_BYTES*chunk//largest))
    xx=list(x);xx[1]=chunk;yy=list(yp);yy[1]=chunk
    lp=open_left_workspace(left_shape,a,u,xx,element_size)
    rp=open_left_workspace(right_shape,bp,vp,yy,element_size)
    output=left_shape[1]*right_shape[1]*a[2]*u[3]*b[2]*v[3]*element_size
    live=max(lp['packed_live_bytes'],lp['final_half_bytes']+rp['packed_live_bytes'],
             2*(lp['final_half_bytes']+rp['final_half_bytes'])+3*output)
    return dict(chunk_size=chunk,packed_live_bytes=live)


def candidate_pair_rhs(left, right, source_pair, first_pair, second_pair):
    """Exact linear RHS in orthonormal pair exteriors, axes (l,r,p,K,p',K')."""
    a,b=source_pair
    u,v=first_pair
    x,y=second_pair
    plan=pair_workspace(left.shape,right.shape,[z.shape for z in source_pair],
        [z.shape for z in first_pair],[z.shape for z in second_pair],a.element_size())
    if plan['chunk_size']<x.shape[1]:
        result=None
        # Slice a summed MPO-memory index on both halves. Every component is
        # retained exactly once; this changes storage only, not the objective.
        for start in range(0,x.shape[1],plan['chunk_size']):
            stop=min(x.shape[1],start+plan['chunk_size'])
            lh=open_left(left,a,u,x[:,start:stop])
            rh=open_left(right,b.transpose(0,1),v.transpose(0,1),y[start:stop].transpose(0,1))
            value=torch.einsum('cbztpk,dbztrh->cdpkrh',lh,rh).conj()
            result=value if result is None else result+value
        return result
    first_half=open_left(left,a,u,x)
    second_half=open_left(right,b.transpose(0,1),v.transpose(0,1),y.transpose(0,1))
    return torch.einsum('cbztpk,dbztrh->cdpkrh',first_half,second_half).conj()


@torch.no_grad()
def isometry_certificate(first, second):
    """Dimension-free operator-defect bound from local Stiefel Frobenius defects.

    The analytical bound also includes the sequential composition of the two
    layers. Computed defects have ordinary floating-point error; this routine
    is not interval arithmetic. It never substitutes a normalized Gram RMS.
    """
    defects=[]
    for layer,reverse in ((first,False),(second,True)):
        for core in layer:
            work=core.transpose(0,1) if reverse else core
            l,r,q,k=work.shape
            matrix=work.permute(2,1,0,3).reshape(q*r,l*k)
            if matrix.shape[0]<matrix.shape[1]:
                raise ValueError('Infeasible local Stiefel dimensions')
            identity=torch.eye(matrix.shape[1],dtype=matrix.dtype,device=matrix.device)
            defects.append(float(torch.linalg.matrix_norm(matrix.mH@matrix-identity)))
    upper=math.expm1(sum(math.log1p(d)for d in defects))
    lower=1. if any(d>=1. for d in defects) else -math.expm1(sum(math.log1p(-d)for d in defects))
    return dict(local_frobenius_defects=defects,maximum_local_frobenius_defect=max(defects,default=0.),
                global_operator_defect_upper_bound=max(upper,lower),
                norm_identity_is_exact_in_exact_arithmetic=True)


def workspace_estimate(source, candidate, first, second, bond_caps=None):
    """Storage estimate for chunked halves, full exterior cache, and pair SVDs."""
    caps=([b.shape[1]for b in candidate[:-1]] if bond_caps is None else list(bond_caps))
    profile=[1]+caps+[1]
    cache=1
    maximum_half=1
    maximum_pair=1
    maximum_svd=1
    plans=[]
    for i,(a,b,u,v) in enumerate(zip(source,candidate,first,second)):
        cache+=a.shape[1]*profile[i+1]*u.shape[1]*v.shape[1]
        local_plans=[]
        for reverse in (False,True):
            aa,uu,vv=(a.transpose(0,1),u.transpose(0,1),v.transpose(0,1)) if reverse else (a,u,v)
            bl=profile[i+1] if reverse else profile[i]
            ar,p,q=aa.shape[1:]
            _,per=_open_left_order((aa.shape[0],bl,uu.shape[0],vv.shape[0]),aa.shape,uu.shape,vv.shape)
            maximum_half=max(maximum_half,bl*max(per))
            local_plans.append(open_left_workspace((aa.shape[0],bl,uu.shape[0],vv.shape[0]),
                aa.shape,uu.shape,vv.shape,source[0].element_size()))
        plans.append(local_plans)
        if i+1<len(source):
            rows=profile[i]*b.shape[2]*b.shape[3]
            cols=profile[i+2]*candidate[i+1].shape[2]*candidate[i+1].shape[3]
            maximum_pair=max(maximum_pair,rows*cols)
            maximum_svd=max(maximum_svd,(rows+cols)*min(rows,cols))
    networks=sum(c.numel()for net in (source,candidate,first,second)for c in net)
    element_size=source[0].element_size()
    temporary=1
    for i,(a,b,u,v) in enumerate(zip(source,candidate,first,second)):
        for reverse in (False,True):
            aa,bb,uu,vv=(z.transpose(0,1) for z in (a,b,u,v)) if reverse else (a,b,u,v)
            bl=profile[i+1] if reverse else profile[i]
            bs=list(bb.shape);bs[:2]=[bl,profile[i] if reverse else profile[i+1]]
            plan=overlap_workspace((aa.shape[0],bl,uu.shape[0],vv.shape[0]),aa.shape,bs,uu.shape,vv.shape,element_size)
            temporary=max(temporary,plan['packed_live_bytes'])
    for i in range(len(source)-1):
        left=(source[i].shape[0],profile[i],first[i].shape[0],second[i].shape[0])
        right=(source[i+1].shape[1],profile[i+2],first[i+1].shape[1],second[i+1].shape[1])
        plan=pair_workspace(left,right,[x.shape for x in source[i:i+2]],
            [x.shape for x in first[i:i+2]],[x.shape for x in second[i:i+2]],element_size)
        temporary=max(temporary,plan['packed_live_bytes'])
    storage=storage_plan(source,candidate,first,second,profile)
    estimated=(4*networks+16*maximum_pair+8*maximum_svd)*element_size+temporary+storage['resident_cache_allowance_bytes']
    return dict(estimated_workspace_bytes=estimated,**storage,
        maximum_open_half_bytes=maximum_half*element_size,
        packed_temporary_bytes=temporary,half_intermediate_budget_bytes=DEFAULT_HALF_BYTES,
        maximum_half_chunks=max(x['chunks'] for pair in plans for x in pair),
        compiled_isometry_formed=False)


@torch.no_grad()
def candidate_two_site_sweep(source,candidate,first,second,*,
        bond_caps=None,max_workspace_bytes=32*2**30,deadline=None,direction='both',
        candidate_solver='exact',svd_driver=None,power_iterations=0):
    """Fit B using two locally certified opposite-causal isometry layers."""
    return _candidate_two_site_sweep_certified(source,candidate,first,second,
        bond_caps=bond_caps,max_workspace_bytes=max_workspace_bytes,deadline=deadline,
        direction=direction,candidate_solver=candidate_solver,svd_driver=svd_driver,
        power_iterations=power_iterations)


@torch.no_grad()
def _candidate_two_site_sweep_certified(source,candidate,first,second,*,
        bond_caps=None,max_workspace_bytes=32*2**30,deadline=None,direction='both',
        candidate_solver='exact',svd_driver=None,power_iterations=0,certificate=None):
    """Canonical right/left B sweeps with monotone rank-capped updates.

    The raw B amplitude is optimized, not normalized after each update. Only
    candidate spatial bonds can change; all local Kraus dimensions are fixed.
    Inputs remain unchanged. Local Stiefel identities are checked before using
    the identity normal matrix. No MPO approximation is performed. An optional
    absolute perf_counter deadline returns the accepted partial candidate;
    gauge moves and completed pair updates preserve the same guarantees.
    direction selects both passes, a single rightward pass, or a single
    leftward pass. The initial canonical gauge is chosen for that direction.
    The default exact solver uses the unrestricted pair SVD. The optional
    subspace solver preserves the old column space and performs a smaller SVD;
    its reported discarded weight includes the residual outside that space.
    """
    if direction not in ('both','right','left'):
        raise ValueError('Candidate direction must be both, right, or left')
    if candidate_solver not in ('exact','subspace'):
        raise ValueError('Candidate solver must be exact or subspace')
    if svd_driver not in (None,'gesvd','gesvdj'):
        raise ValueError('Only exact SVD drivers gesvd/gesvdj are supported')
    if isinstance(power_iterations,bool) or not isinstance(power_iterations,Integral) or power_iterations<0:
        raise ValueError('The subspace power count must be a nonnegative integer')
    _validate(source,candidate,first,second)
    if isinstance(max_workspace_bytes,bool) or not isinstance(max_workspace_bytes,Integral) or max_workspace_bytes<1:
        raise ValueError('A positive integer workspace limit is required')
    caps=([b.shape[1]for b in candidate[:-1]] if bond_caps is None else list(bond_caps))
    if len(caps)!=len(candidate)-1 or any(isinstance(c,bool) or not isinstance(c,Integral) or c<1 for c in caps):
        raise ValueError('One positive integer spatial cap per internal cut is required')
    if any(c.shape[1]>cap for c,cap in zip(candidate,caps)):
        raise ValueError('Input candidate exceeds a requested spatial cap')
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError('The optional wall deadline must be finite')
    def expired():return deadline is not None and time.perf_counter()>=deadline
    work=[b.detach().clone()for b in candidate]
    if expired():return work,[]
    # Private callers may provide a certificate from another exact network
    # construction (e.g. a forward Stiefel layer followed by unitary gates).
    # The public entry point always computes the opposite-causal certificate.
    certificate=isometry_certificate(first,second) if certificate is None else dict(certificate)
    if certificate['maximum_local_frobenius_defect']>1e-9:
        raise ValueError('Candidate ALS requires exact-isometry layers')
    estimate=workspace_estimate(source,candidate,first,second,caps)
    if estimate['estimated_workspace_bytes']>max_workspace_bytes:
        raise MemoryError('Factorized two-layer candidate workspace estimate exceeds guard')
    boundary=source[0].new_ones((1,1,1,1))
    if expired():return work,[]
    if len(work)==1:
        half=open_left(boundary,source[0],first[0],second[0])
        rhs=torch.einsum('cbztpk,bdzt->cdpk',half,boundary).conj()
        before=float(work[0].abs().square().sum()-2*torch.vdot(rhs.flatten(),work[0].flatten()).real)
        after=-float(rhs.abs().square().sum())
        return [rhs],[dict(block='candidate',site=0,before=before,after=after,
                          **estimate,**certificate)]
    if direction=='left':
        for i in range(len(work)-1):
            if expired():return work,[]
            _move_right(work,i)
    else:
        for i in range(len(work)-1,0,-1):
            if expired():return work,[]
            _move_left(work,i)
    events=[]
    for direction in (('right','left') if direction=='both' else (direction,)):
        if expired():return work,events
        if direction=='right':
            fixed=EnvironmentCache([None]*(len(work)+1),boundary,estimate['cache_offloaded'])
            fixed[-1]=boundary
            for i in range(len(work)-1,-1,-1):
                if expired():return work,events
                fixed[i]=overlap_right_step(fixed[i+1],source[i],work[i],first[i],second[i])
            bonds=range(len(work)-1)
        else:
            fixed=EnvironmentCache([boundary],boundary,estimate['cache_offloaded'])
            for a,b,u,v in zip(source,work,first,second):
                if expired():return work,events
                fixed.append(overlap_step(fixed[-1],a,b,u,v))
            bonds=range(len(work)-2,-1,-1)
        running=boundary
        for i in bonds:
            if expired():return work,events
            left,right=(running,fixed[i+2]) if direction=='right' else (fixed[i],running)
            rhs=candidate_pair_rhs(left,right,source[i:i+2],first[i:i+2],second[i:i+2])
            old=torch.einsum('cmpk,mdrh->cdpkrh',work[i],work[i+1])
            before=float(old.abs().square().sum()-2*torch.vdot(rhs.flatten(),old.flatten()).real)
            l,r,p,k,q,h=rhs.shape
            matrix=rhs.permute(0,2,3,1,4,5).reshape(l*p*k,r*q*h)
            diagnostics={}
            if candidate_solver=='subspace':
                from .subspace_candidate import subspace_svd_update
                old_left=work[i].permute(0,2,3,1).reshape(l*p*k,-1)
                old_right=work[i+1].reshape(old_left.shape[1],r*q*h)
                u,s,vh,diagnostics=subspace_svd_update(matrix,old_left,old_right,int(caps[i]),
                    power_iterations=power_iterations,svd_driver=svd_driver)
                keep=s.numel()
                before=diagnostics['before'];after=diagnostics['after']
                discarded=diagnostics['discarded_pair_weight']
            else:
                svd_options=dict(full_matrices=False)
                if matrix.is_cuda and svd_driver is not None:svd_options['driver']=svd_driver
                u,s,vh=torch.linalg.svd(matrix,**svd_options)
                keep=min(int(caps[i]),s.numel())
                retained=float(s[:keep].square().sum())
                discarded=float(s[keep:].square().sum())
                after=-retained
            if after>before+1e-10*max(1.,abs(before),abs(after)):
                raise FloatingPointError('Canonical factorized candidate update increased the objective')
            if direction=='right':
                left_factor,right_factor=u[:,:keep],s[:keep,None]*vh[:keep]
            else:
                left_factor,right_factor=u[:,:keep]*s[:keep],vh[:keep]
            work[i]=left_factor.reshape(l,p,k,keep).permute(0,3,1,2).contiguous()
            work[i+1]=right_factor.reshape(keep,r,q,h).contiguous()
            event=dict(block='candidate_pair',bond=i,direction=direction,
                before=before,after=after,spatial_cap=int(caps[i]),retained_rank=keep,
                discarded_pair_weight=discarded,source_block_premerged=False,
                estimated_workspace_bytes=estimate['estimated_workspace_bytes'],
                compiled_isometry_formed=False,
                global_isometry_operator_defect_upper_bound=certificate['global_operator_defect_upper_bound'],
                candidate_solver=candidate_solver,power_iterations=int(power_iterations),
                svd_driver=svd_driver if matrix.is_cuda else None,requested_svd_driver=svd_driver)
            event.update(diagnostics)
            events.append(event)
            if expired():return work,events
            if direction=='right':
                running=overlap_step(running,source[i],work[i],first[i],second[i])
            else:
                running=overlap_right_step(running,source[i+1],work[i+1],first[i+1],second[i+1])
    return work,events
