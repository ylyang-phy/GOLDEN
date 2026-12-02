"""Numerical kernels selected from the validated LPDO implementation."""

from __future__ import annotations

import math

from numbers import Integral

import torch

from lpdo_sim._kernels.environment_cache import storage_plan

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

