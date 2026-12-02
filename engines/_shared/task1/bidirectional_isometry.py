"""Oppositely directed sequential isometries with exact local polar updates.

W=W2 W1, where W1 maps K to an intermediate site dimension in the forward
direction and W2 maps that dimension to q in reverse. Each layer is exactly
isometric by its local Stiefel constraints and unit boundary memories.
"""
import math
from numbers import Integral
import time

import torch
from .environment_cache import EnvironmentCache,storage_plan

from . import sequential_isometry as sequential
from lpdo.fixed_target_isometry_tn import (norm_squared,overlap,
    single_site_svd_initialization)
from .two_layer_candidate import (candidate_two_site_sweep,overlap_step,
    overlap_right_step,overlap as layer_overlap,_validate as validate_layers,
    DEFAULT_HALF_BYTES,open_left_workspace)


def intermediate_dimensions(source,kdims,pattern):
    q=[int(x.shape[3]) for x in source]
    if isinstance(pattern,str):
        if pattern=='staggered':r=[k if i%2==0 else z for i,(k,z) in enumerate(zip(kdims,q))]
        elif pattern=='half':r=list(kdims[:len(q)//2])+q[len(q)//2:]
        else:raise ValueError('Intermediate pattern must be staggered, half, or a dimension list')
    else:r=list(pattern)
    if len(r)!=len(q) or any(isinstance(x,bool) or not isinstance(x,Integral) or
            not k<=x<=z for x,k,z in zip(r,kdims,q)):
        raise ValueError('Intermediate dimensions must satisfy K<=r<=q at each site')
    return [int(x) for x in r]


@torch.no_grad()
def compose_core(first,second):
    if first.shape[2]!=second.shape[3]:raise ValueError('Layer physical dimensions do not match')
    core=torch.einsum('abtk,cdqt->acbdqk',first,second)
    return core.reshape(first.shape[0]*second.shape[0],first.shape[1]*second.shape[1],
                        second.shape[2],first.shape[3]).contiguous()


@torch.no_grad()
def compose_layers(first,second,*,max_workspace_bytes=32*2**30):
    if len(first)!=len(second) or not first:raise ValueError('Layer lengths must match')
    size=sum(a.shape[0]*b.shape[0]*a.shape[1]*b.shape[1]*b.shape[2]*a.shape[3]
             for a,b in zip(first,second))*first[0].element_size()
    if 2*size>max_workspace_bytes:raise MemoryError('Composed layer storage exceeds guard')
    return [compose_core(a,b) for a,b in zip(first,second)]


@torch.no_grad()
def random_layers(source,input_dimensions,intermediate_dimensions,chi_first,chi_second,*,seed=2718):
    placeholders=[a.new_zeros((1,1,1,r)) for a,r in zip(source,intermediate_dimensions)]
    first=sequential.random_isometry(placeholders,input_dimensions,chi_first,seed=seed,orientation='forward')
    second=sequential.random_isometry(source,intermediate_dimensions,chi_second,seed=seed+1,orientation='reverse')
    return first,second


@torch.no_grad()
def _complete_columns(fixed,columns,generator=None):
    rows,known=fixed.shape
    if not known<=columns<=rows:raise ValueError('Infeasible Stiefel completion')
    if columns==known:return fixed.clone()
    basis,_=torch.linalg.qr(fixed,mode='complete')
    complement=basis[:,known:]
    if generator is not None:
        random=torch.randn((rows-known,columns-known),dtype=fixed.dtype,
            device=fixed.device,generator=generator)
        rotation,_=torch.linalg.qr(random,mode='reduced')
        complement=complement@rotation
    else:complement=complement[:,:columns-known]
    return torch.cat((fixed,complement),dim=1)


@torch.no_grad()
def product_embedding_layers(embeddings,intermediate,chi_first,chi_second,*,seed=2718):
    """Complete unused memories while preserving the exact product embedding."""
    q=[e.shape[0] for e in embeddings];k=[e.shape[1] for e in embeddings]
    if len(intermediate)!=len(q) or any(not x<=r<=y for x,r,y in zip(k,intermediate,q)):
        raise ValueError('Require K<=intermediate<=q')
    one=sequential.bond_profile(intermediate,k,chi_first,orientation='forward')
    two=sequential.bond_profile(q,intermediate,chi_second,orientation='reverse')
    generator=torch.Generator(device=embeddings[0].device).manual_seed(seed)
    first,second=[],[]
    for i,(e,r) in enumerate(zip(embeddings,intermediate)):
        local_first=e.new_zeros((r,k[i]));local_first[:k[i]]=torch.eye(k[i],dtype=e.dtype,device=e.device)
        local_second=_complete_columns(e,r,generator)
        fixed=e.new_zeros((r,one[i+1],k[i]));fixed[:,0,:]=local_first
        matrix=_complete_columns(fixed.reshape(r*one[i+1],k[i]),one[i]*k[i],generator)
        first.append(matrix.reshape(r,one[i+1],one[i],k[i]).permute(2,1,0,3).contiguous())
        fixed=e.new_zeros((q[i],two[i],r));fixed[:,0,:]=local_second
        matrix=_complete_columns(fixed.reshape(q[i]*two[i],r),two[i+1]*r,generator)
        second.append(matrix.reshape(q[i],two[i],two[i+1],r).permute(1,2,0,3).contiguous())
    return first,second


@torch.no_grad()
def _layer_environment(total_environment,first,second,layer):
    tensor=total_environment.reshape(first.shape[0],second.shape[0],
        first.shape[1],second.shape[1],second.shape[2],first.shape[3])
    if layer==0:return torch.einsum('acbdqk,cdqt->abtk',tensor,second.conj())
    if layer==1:return torch.einsum('acbdqk,abtk->cdqt',tensor,first.conj())
    raise ValueError('Layer must be zero or one')


def polar_environment_workspace(a_shape,b_shape,first_shape,second_shape,layer,
        element_size=16,max_intermediate_bytes=DEFAULT_HALF_BYTES):
    """Live tensor estimate for exact two-sided, candidate-bond-chunked halves."""
    al,ar,p,q=a_shape;bl,br,_,k=b_shape
    ul,ur,r,_=first_shape;vl,vr,_,_=second_shape
    if layer==0:
        extent=bl
        sizes=[ul*vl*ar*p*q,ul*ar*p*vr*r,p*k*ar*ur*vr]
        output=ul*ur*r*k
    elif layer==1:
        extent=br
        sizes=[al*ul*vl*p*k,al*vl*p*ur*r,al*ur*vr*p*q]
        output=vl*vr*q*r
    else:raise ValueError('Layer must be zero or one')
    chunk=max(1,min(extent,max_intermediate_bytes//(element_size*max(sizes))))
    s1,s2,other=[s*chunk*element_size for s in sizes]
    left=al*(chunk if layer==0 else bl)*ul*vl*element_size
    right=ar*(chunk if layer==1 else br)*ur*vr*element_size
    peak=max(2*left+s1,2*s1+s2,s2+2*right+other,2*(s2+other))+3*output*element_size
    return dict(chunk_size=chunk,chunks=(extent+chunk-1)//chunk,
        packed_live_bytes=peak,maximum_chunk_intermediate_bytes=max(s1,s2,other))


def _layer_environment_halves(left,right,a,b,first,second,layer):
    if layer==0:
        work=torch.einsum('aclu,abpq->clubpq',left,a.conj())
        work=torch.einsum('clubpq,uvqt->clbpvt',work,second.conj())
        other=torch.einsum('cdpk,bdmv->cpkbmv',b,right)
        return torch.einsum('clbpvt,cpkbmv->lmtk',work,other)
    if layer==1:
        work=torch.einsum('aclu,cdpk->aludpk',left,b)
        work=torch.einsum('aludpk,lmtk->audpmt',work,first.conj())
        other=torch.einsum('abpq,bdmv->admvpq',a.conj(),right)
        return torch.einsum('audpmt,admvpq->uvqt',work,other)
    raise ValueError('Layer must be zero or one')


@torch.no_grad()
def _factorized_layer_environment(left,right,a,b,first,second,layer,*,
        max_intermediate_bytes=DEFAULT_HALF_BYTES):
    if isinstance(max_intermediate_bytes,bool) or not isinstance(max_intermediate_bytes,Integral) or max_intermediate_bytes<1:
        raise ValueError('A positive integer half-intermediate budget is required')
    plan=polar_environment_workspace(a.shape,b.shape,first.shape,second.shape,layer,
        a.element_size(),max_intermediate_bytes)
    if plan['chunks']==1:
        return _layer_environment_halves(left,right,a,b,first,second,layer)
    extent=b.shape[0 if layer==0 else 1]
    result=torch.zeros_like(first if layer==0 else second)
    for start in range(0,extent,plan['chunk_size']):
        stop=min(extent,start+plan['chunk_size'])
        if layer==0:
            value=_layer_environment_halves(left[:,start:stop],right,a,b[start:stop],first,second,layer)
        else:
            value=_layer_environment_halves(left,right[:,start:stop],a,b[:,start:stop],first,second,layer)
        result.add_(value)
    return result


def polar_workspace_estimate(source,candidate,first,second):
    cache=1+sum(a.shape[1]*b.shape[1]*u.shape[1]*v.shape[1]
                for a,b,u,v in zip(source,candidate,first,second))
    maximum=1
    temporary=1;chunks=1
    for a,b,u,v in zip(source,candidate,first,second):
        maximum=max(maximum,max(a.shape[:2])*max(b.shape[:2])*max(u.shape[:2])*
                    max(v.shape[:2])*a.shape[2]*max(a.shape[3],b.shape[3],u.shape[2]))
        for layer in (0,1):
            plan=polar_environment_workspace(a.shape,b.shape,u.shape,v.shape,layer,a.element_size())
            temporary=max(temporary,plan['packed_live_bytes']);chunks=max(chunks,plan['chunks'])
        for reverse in (False,True):
            aa,bb,uu,vv=(x.transpose(0,1) for x in (a,b,u,v)) if reverse else (a,b,u,v)
            from .two_layer_candidate import overlap_workspace
            plan=overlap_workspace((aa.shape[0],bb.shape[0],uu.shape[0],vv.shape[0]),
                aa.shape,bb.shape,uu.shape,vv.shape,a.element_size())
            temporary=max(temporary,plan['packed_live_bytes'])
    networks=sum(x.numel() for cores in (source,candidate,first,second) for x in cores)
    storage=storage_plan(source,candidate,first,second)
    return dict(estimated_workspace_bytes=4*networks*source[0].element_size()+storage['resident_cache_allowance_bytes']+temporary,
        **storage,maximum_intermediate_bytes=maximum*source[0].element_size(),
        packed_temporary_bytes=temporary,half_intermediate_budget_bytes=DEFAULT_HALF_BYTES,
        maximum_local_chunks=chunks,
        compiled_isometry_formed=False)


@torch.no_grad()
def local_layer_environment(source,candidate,first,second,site,layer,*,max_workspace_bytes=32*2**30):
    if polar_workspace_estimate(source,candidate,first,second)['estimated_workspace_bytes']>max_workspace_bytes:
        raise MemoryError('Layer environment workspace exceeds guard')
    left=source[0].new_ones((1,1,1,1));right=left.clone()
    for i in range(site):left=overlap_step(left,source[i],candidate[i],first[i],second[i])
    for i in range(len(source)-1,site,-1):right=overlap_right_step(right,source[i],candidate[i],first[i],second[i])
    return _factorized_layer_environment(left,right,source[site],candidate[site],first[site],second[site],layer)


@torch.no_grad()
def _polar_core(environment,core,layer):
    l,r,q,k=core.shape
    axes=(2,1,0,3) if layer==0 else (2,0,1,3)
    rows,columns=(q*r,l*k) if layer==0 else (q*l,r*k)
    matrix=environment.permute(axes).reshape(rows,columns)
    u,_,vh=torch.linalg.svd(matrix,full_matrices=False)
    shape=(q,r,l,k) if layer==0 else (q,l,r,k)
    permutation=(2,1,0,3) if layer==0 else (1,2,0,3)
    proposed=(u@vh).reshape(shape).permute(permutation).contiguous()
    before=float(torch.vdot(environment.flatten(),core.flatten()).real)
    after=float(torch.vdot(environment.flatten(),proposed.flatten()).real)
    if after<before-1e-11*max(1.,abs(before),abs(after)):
        raise FloatingPointError('Layer polar update decreased the global overlap')
    return proposed,dict(overlap_before=before,overlap_after=after,rows=rows,columns=columns)


@torch.no_grad()
def polar_layer_sweep(source,candidate,first,second,*,layer,forward=True,
        max_workspace_bytes=32*2**30,deadline=None):
    if layer not in (0,1):raise ValueError('Layer must be zero or one')
    first=[x.detach().clone() for x in first];second=[x.detach().clone() for x in second]
    estimate=polar_workspace_estimate(source,candidate,first,second)
    if estimate['estimated_workspace_bytes']>max_workspace_bytes:
        raise MemoryError('Layer polar workspace exceeds guard')
    boundary=source[0].new_ones((1,1,1,1));length=len(source)
    if forward:
        fixed=EnvironmentCache([None]*(length+1),boundary,estimate['cache_offloaded']);fixed[-1]=boundary
        for i in range(length-1,-1,-1):
            if deadline is not None and time.perf_counter()>=deadline:return first,second,[]
            fixed[i]=overlap_right_step(fixed[i+1],source[i],candidate[i],first[i],second[i])
        sites=range(length)
    else:
        fixed=EnvironmentCache([boundary],boundary,estimate['cache_offloaded'])
        for a,b,u,v in zip(source,candidate,first,second):
            if deadline is not None and time.perf_counter()>=deadline:return first,second,[]
            fixed.append(overlap_step(fixed[-1],a,b,u,v))
        sites=range(length-1,-1,-1)
    running=boundary;events=[]
    for i in sites:
        if deadline is not None and time.perf_counter()>=deadline:break
        left,right=(running,fixed[i+1]) if forward else (fixed[i],running)
        environment=_factorized_layer_environment(left,right,source[i],candidate[i],first[i],second[i],layer)
        cores=first if layer==0 else second
        cores[i],event=_polar_core(environment,cores[i],layer)
        event.update(site=i,layer=layer,direction='right' if forward else 'left',**estimate);events.append(event)
        running=(overlap_step(running,source[i],candidate[i],first[i],second[i]) if forward else
                 overlap_right_step(running,source[i],candidate[i],first[i],second[i]))
    return first,second,events


@torch.no_grad()
def audit(source,candidate,first,second,*,max_workspace_bytes=32*2**30):
    na=float(norm_squared(source));nb=float(norm_squared(candidate))
    if min(na,nb)<=0:raise FloatingPointError('Source and candidate must have positive norms')
    ov=complex(layer_overlap(source,candidate,first,second))
    defects=[sequential.isometry_defects(first,orientation='forward'),
             sequential.isometry_defects(second,orientation='reverse')]
    values=defects[0]['local_defects']+defects[1]['local_defects']
    delta=math.expm1(sum(math.log1p(x) for x in values))
    relative=(na+nb-2*ov.real)/na
    normalized=2-2*ov.real/math.sqrt(na*nb)
    if min(relative,normalized)<-max(1e-10,2*delta):
        raise FloatingPointError('Materially negative isometric fit residual')
    residual_upper=max(0.,normalized+delta)
    correction=delta/(1+math.sqrt(max(0.,1-delta)))
    return dict(relative_purification_loss=max(0.,relative),
        normalized_purification_loss=max(0.,normalized),
        normalized_purification_squared_error_upper_bound=(math.sqrt(residual_upper)+correction)**2,
        source_norm_squared=na,candidate_norm_squared=nb,overlap_real=ov.real,overlap_imag=ov.imag,
        layer_defects=defects,global_operator_isometry_defect_upper_bound=delta,
        compiled_bonds=[1]+[int(u.shape[1]*v.shape[1]) for u,v in zip(first,second)],
        compiled_isometry_formed=False)


@torch.no_grad()
def fit_bidirectional(source,initial=None,*,chi_first=8,chi_second=8,
        intermediate='staggered',sweeps=100,max_spatial=50,max_kraus=2,
        max_seconds=600,tolerance=1e-4,seed=2718,progress=None,
        checkpoint_callback=None,initial_layers=None,max_workspace_bytes=32*2**30,
        hold_candidate_cycles=0,fixed_candidate=False,candidate_directions='both',
        candidate_solver='exact',svd_driver=None,power_iterations=0):
    """Fit both layers, optionally delaying or disabling candidate updates.

    With hold_candidate_cycles=N>0, the first B solve follows N complete
    two-layer polar cycles. fixed_candidate=True disables every B solve.
    Supplied layers define their actual intermediate dimensions and may route
    information between sites with dimensions outside the on-site [K,q] range.
    candidate_directions='alternating' uses one B pass per cycle, alternating
    its direction. Every local update still checks the same global objective.
    candidate_solver='subspace' uses a smaller monotone pair SVD; the default
    remains the unrestricted exact SVD. svd_driver only selects CUDA backends.
    """
    if (min(chi_first,chi_second,max_spatial,max_kraus)<1 or sweeps<0 or
            not 0<max_seconds<=3600 or not math.isfinite(tolerance) or tolerance<0):
        raise ValueError('Invalid bidirectional fit parameters')
    if (isinstance(hold_candidate_cycles,bool) or not isinstance(hold_candidate_cycles,Integral)
            or hold_candidate_cycles<0 or not isinstance(fixed_candidate,bool)):
        raise ValueError('Candidate hold cycles must be a nonnegative integer and fixed_candidate boolean')
    if candidate_directions not in ('both','alternating'):
        raise ValueError('Candidate directions must be both or alternating')
    if candidate_solver not in ('exact','subspace'):
        raise ValueError('Candidate solver must be exact or subspace')
    if svd_driver not in (None,'gesvd','gesvdj'):
        raise ValueError('Only exact SVD drivers gesvd/gesvdj are supported')
    if isinstance(power_iterations,bool) or not isinstance(power_iterations,Integral) or power_iterations<0:
        raise ValueError('The subspace power count must be a nonnegative integer')
    started=time.perf_counter();deadline=started+max_seconds
    sequential._validate_network(source,'source')
    a=[x.detach().clone() for x in source]
    circuit=None
    if initial is None:
        b,circuit=single_site_svd_initialization(a,max_spatial,max_kraus,1,seed,active_bonds=[])
    else:b=[x.detach().clone() for x in initial]
    if any(x.shape[3]!=max_kraus or max(x.shape[:2])>max_spatial for x in b):
        raise ValueError('Initial candidate exceeds the fixed D/K spaces')
    if initial_layers is None:
        if circuit is None:
            _,circuit=single_site_svd_initialization(a,max_spatial,max_kraus,1,seed,active_bonds=[])
        r=intermediate_dimensions(a,[max_kraus]*len(a),intermediate)
        first,second=product_embedding_layers(circuit.embeddings,r,chi_first,chi_second,seed=seed)
    else:
        if len(initial_layers)!=2:raise ValueError('Exactly two initial layers are required')
        first,second=[[x.detach().clone() for x in layer] for layer in initial_layers]
        r=[int(x.shape[2]) for x in first]
        if not isinstance(intermediate,str) and list(intermediate)!=r:
            raise ValueError('Supplied layers and intermediate dimension list disagree')
    sequential._validate_network(b,'candidate')
    validate_layers(a,b,first,second)
    for layers,orientation,cap in ((first,'forward',chi_first),(second,'reverse',chi_second)):
        if max(x.shape[1] for x in layers)>cap:raise ValueError('Initial layer exceeds its cap')
        if sequential.isometry_defects(layers,orientation=orientation)['maximum_local_defect']>1e-9:
            raise ValueError('Initial layer is not sequentially isometric')
    caps=[]
    for i in range(len(b)-1):
        caps.append(min(max_spatial,math.prod(x.shape[2]*x.shape[3] for x in b[:i+1]),
                        math.prod(x.shape[2]*x.shape[3] for x in b[i+1:])))
    history=[]
    def record(stage,cycle,**extra):
        row=dict(stage=stage,cycle=cycle,**audit(a,b,first,second,max_workspace_bytes=max_workspace_bytes),
            elapsed_seconds=time.perf_counter()-started,**extra)
        if history and row['relative_purification_loss']>history[-1]['relative_purification_loss']+1e-9:
            raise FloatingPointError('Bidirectional fit objective increased')
        history.append(row)
        if progress:progress(row)
        if checkpoint_callback:checkpoint_callback(row,b,[first,second])
        return row
    record('initial',0)
    for cycle in range(sweeps+1):
        if time.perf_counter()>=deadline:break
        if cycle:
            for layer in (0,1):
                if time.perf_counter()>=deadline:break
                first,second,events=polar_layer_sweep(a,b,first,second,layer=layer,
                    forward=bool(cycle%2),max_workspace_bytes=max_workspace_bytes,deadline=deadline)
                record('polar_first' if layer==0 else 'polar_second',cycle,updates=len(events))
        if time.perf_counter()>=deadline:break
        if fixed_candidate or cycle<hold_candidate_cycles:
            if history[-1]['normalized_purification_squared_error_upper_bound']<=tolerance:break
            continue
        b,events=candidate_two_site_sweep(a,b,first,second,max_workspace_bytes=max_workspace_bytes,
            bond_caps=caps,deadline=deadline,direction=('both' if candidate_directions=='both'
                else 'right' if cycle%2==0 else 'left'),candidate_solver=candidate_solver,
            svd_driver=svd_driver,power_iterations=power_iterations)
        row=record('candidate_als',cycle,updates=len(events),candidate_directions=candidate_directions,
            candidate_solver=candidate_solver,svd_driver=svd_driver,power_iterations=int(power_iterations))
        if row['normalized_purification_squared_error_upper_bound']<=tolerance:break
    return b,[first,second],dict(method='two_opposite_sequential_isometries',
        intermediate_dimensions=r,chi_first=chi_first,chi_second=chi_second,
        initial=history[0],final=history[-1],history=history,candidate_is_normalized=False,
        hold_candidate_cycles=int(hold_candidate_cycles),fixed_candidate=fixed_candidate,
        candidate_directions=candidate_directions,candidate_solver=candidate_solver,
        svd_driver=svd_driver,power_iterations=int(power_iterations),
        candidate_sweeps_completed=sum(row['stage']=='candidate_als' for row in history),
        elapsed_seconds=time.perf_counter()-started)
