"""Diagnostic compression with an exactly isometric sequential Kraus MPO.

In its chosen orientation each core is an isometry
``(left_memory, input_K) -> (output_q, right_memory)``. Boundary memories
equal one, so contracting the local identities from the final site backward
proves W†W=I. This is a directional sequential ansatz, not a canonical gauge
for every globally isometric MPO. Finite memory provides no accuracy bound.

All optimization contractions use cached three-layer environments. No dense
global purification, density matrix, or isometry is formed by this module.
"""
from __future__ import annotations

import math
from numbers import Integral
import time

import torch

from lpdo.fixed_target_isometry_tn import (
    cost,norm_squared,overlap,single_site_svd_initialization,
)
from lpdo.global_mpu_variational_als import candidate_two_site_sweep,candidate_stationarity
from lpdo.uhlmann_tn import (_overlap_step,_overlap_right_step,
                            estimate_overlap_contraction_cost)


def _orientation(value):
    if value not in ('forward','reverse'):
        raise ValueError('orientation must be forward or reverse')
    return value


def _positive_integer(value,name):
    if isinstance(value,bool) or not isinstance(value,Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _dimensions(values,name):
    return [_positive_integer(value,name) for value in values]


def _input_dimensions(value,length):
    if isinstance(value,Integral) and not isinstance(value,bool):
        return [_positive_integer(value,'max_kraus')]*length
    dimensions = _dimensions(value,'K dimension')
    if len(dimensions) != length:
        raise ValueError('One input Kraus dimension is required per site')
    return dimensions


def _orient(cores,orientation):
    return list(cores) if orientation == 'forward' else [a.transpose(0,1) for a in reversed(cores)]


def bond_profile(qdims,kdims,chi,*,orientation='forward'):
    """Return feasible, nonredundant memory caps in physical site order.

    Backward recurrence enforces K_i*chi_left <= q_i*chi_right, including
    integer rounding at EVERY site. Forward caps remove unreachable memory
    dimensions beyond chi_left*q_i*K_i. Reverse orientation mirrors the
    construction, not merely the coordinate-update order.
    """
    _orientation(orientation)
    cap = _positive_integer(chi,'chi')
    q,k = _dimensions(qdims,'q dimension'),_dimensions(kdims,'K dimension')
    if not q or len(q) != len(k):
        raise ValueError('Nonempty equally sized q and K lists are required')
    if orientation == 'reverse':
        return list(reversed(bond_profile(q[::-1],k[::-1],cap)))
    right = [1]*(len(q)+1)
    for i in range(len(q)-1,-1,-1):
        right[i] = min(cap,q[i]*right[i+1]//k[i])
        if right[i] < 1:
            raise ValueError('No sequential isometry satisfies the requested local dimensions')
    profile = [1]
    for i in range(len(q)):
        profile.append(min(cap,right[i+1],profile[-1]*q[i]*k[i]))
    assert profile[-1] == 1
    if any(k[i]*profile[i] > q[i]*profile[i+1] for i in range(len(q))):
        raise AssertionError('Constructed memory profile violates Stiefel feasibility')
    return profile


def _validate_network(cores,name):
    if not cores or any(a.ndim != 4 or min(a.shape) < 1 for a in cores):
        raise ValueError(f'{name} must be a nonempty list of positive rank-four cores')
    if any(a.dtype != torch.complex128 or a.device != cores[0].device for a in cores):
        raise ValueError(f'{name} requires complex128 cores on one device')
    if cores[0].shape[0] != 1 or cores[-1].shape[1] != 1:
        raise ValueError(f'{name} requires open boundary bonds equal to one')
    if any(a.shape[1] != b.shape[0] for a,b in zip(cores,cores[1:])):
        raise ValueError(f'{name} has inconsistent neighboring bonds')
    if any(not bool(torch.isfinite(a).all()) for a in cores):
        raise ValueError(f'{name} contains nonfinite entries')


@torch.no_grad()
def random_isometry(source,max_kraus,chi,*,seed=2718,orientation='forward'):
    """Construct independent complex Stiefel cores, returned in physical order."""
    _orientation(orientation)
    _validate_network(source,'source')
    if isinstance(seed,bool) or not isinstance(seed,Integral) or not 0 <= seed < 2**64:
        raise ValueError('seed must be an integer in [0,2**64)')
    k = _input_dimensions(max_kraus,len(source))
    q = [a.shape[3] for a in source]
    if orientation == 'reverse':
        q,k = q[::-1],k[::-1]
    profile = bond_profile(q,k,chi)
    generator = torch.Generator(device=source[0].device).manual_seed(int(seed))
    cores = []
    for i,(output,input_dim) in enumerate(zip(q,k)):
        rows,columns = output*profile[i+1],input_dim*profile[i]
        raw = torch.randn(rows,columns,dtype=source[0].dtype,device=source[0].device,
                          generator=generator)
        basis,r = torch.linalg.qr(raw,mode='reduced')
        diagonal = torch.diagonal(r)
        phase = torch.where(diagonal.abs()>0,diagonal/diagonal.abs(),torch.ones_like(diagonal))
        basis = basis*phase
        core = basis.reshape(output,profile[i+1],profile[i],input_dim).permute(2,1,0,3)
        cores.append(core.contiguous())
    return [a.contiguous() for a in _orient(cores,orientation)]


@torch.no_grad()
def isometry_defects(cores,*,orientation='forward'):
    _orientation(orientation)
    _validate_network(cores,'isometry')
    work = _orient(cores,orientation)
    defects,shapes = [],[]
    for core in work:
        left,right,q,k = core.shape
        matrix = core.permute(2,1,0,3).reshape(q*right,left*k)
        if matrix.shape[0] < matrix.shape[1]:
            raise ValueError('A sequential Stiefel core has fewer rows than columns')
        identity = torch.eye(matrix.shape[1],dtype=core.dtype,device=core.device)
        defects.append(float(torch.linalg.matrix_norm(matrix.mH@matrix-identity)))
        shapes.append(list(matrix.shape))
    if orientation == 'reverse':
        defects,shapes = defects[::-1],shapes[::-1]
    return dict(maximum_local_defect=max(defects),local_defects=defects,local_shapes=shapes,
        bond_profile=[cores[0].shape[0]]+[a.shape[1] for a in cores],orientation=orientation,
        global_isometry_certificate='Sequential Stiefel identities with unit boundary memories')


def _validate_triplet(source,candidate,isometry,orientation):
    for network,name in ((source,'source'),(candidate,'candidate'),(isometry,'isometry')):
        _validate_network(network,name)
    if not len(source) == len(candidate) == len(isometry):
        raise ValueError('Source, candidate and isometry lengths must match')
    if any(a.device != source[0].device for a in list(candidate)+list(isometry)):
        raise ValueError('All networks must use the same device')
    for a,b,w in zip(source,candidate,isometry):
        if a.shape[2] != b.shape[2] or w.shape[2:] != (a.shape[3],b.shape[3]):
            raise ValueError('Source/candidate/isometry physical or Kraus dimensions do not match')
    defect = isometry_defects(isometry,orientation=orientation)['maximum_local_defect']
    if defect > 1e-9:
        raise ValueError('Initial MPO does not satisfy the sequential Stiefel constraints')


def _network_workspace(source,candidate,isometry,max_workspace_bytes):
    _positive_integer(max_workspace_bytes,'max_workspace_bytes')
    estimate = estimate_overlap_contraction_cost(source,candidate,isometry)
    cache = 1+sum(a.shape[1]*b.shape[1]*w.shape[1] for a,b,w in zip(source,candidate,isometry))
    networks = sum(a.numel() for a in list(source)+list(candidate)+list(isometry))
    required = (4*networks+4*cache+16*estimate['maximum_intermediate_elements'])*source[0].element_size()
    if required > max_workspace_bytes:
        raise MemoryError(f'Sequential-isometry environment workspace {required} exceeds guard {max_workspace_bytes}')
    return required


def _local_workspace(left,right,a,b,w,max_workspace_bytes):
    al,ar,d,q = a.shape
    bl,br,_,k = b.shape
    ml,mr = w.shape[:2]
    ta = bl*ml*ar*d*q
    tb = ar*mr*bl*d*k
    environment = ml*mr*q*k
    rows,columns = q*mr,k*ml
    # Store both open endpoint intermediates, the environment/SVD factors,
    # and conservative BLAS/SVD work buffers. No D^4 block is assembled.
    elements = 16*(ta+tb)+16*environment+8*(rows+columns)*min(rows,columns)
    elements += left.numel()+right.numel()+a.numel()+b.numel()+w.numel()
    required = elements*a.element_size()
    if required > max_workspace_bytes:
        raise MemoryError(f'Sequential local polar workspace {required} exceeds guard {max_workspace_bytes}')
    return required


@torch.no_grad()
def _local_environment(left,right,a,b,w,max_workspace_bytes):
    _local_workspace(left,right,a,b,w,max_workspace_bytes)
    first = torch.einsum('acx,abpq->cxbpq',left,a.conj())
    second = torch.einsum('bey,cepk->bycpk',right,b)
    return torch.einsum('cxbpq,bycpk->xyqk',first,second)


@torch.no_grad()
def _update_core(left,right,a,b,w,max_workspace_bytes):
    required = _local_workspace(left,right,a,b,w,max_workspace_bytes)
    environment = _local_environment(left,right,a,b,w,max_workspace_bytes)
    l,r,q,k = w.shape
    matrix = environment.permute(2,1,0,3).reshape(q*r,l*k)
    if matrix.shape[0] < matrix.shape[1]:
        raise ValueError('Requested local Stiefel dimensions are infeasible')
    u,_,vh = torch.linalg.svd(matrix,full_matrices=False)
    proposal = (u@vh).reshape(q,r,l,k).permute(2,1,0,3).contiguous()
    before = float(torch.vdot(environment.reshape(-1),w.reshape(-1)).real)
    after = float(torch.vdot(environment.reshape(-1),proposal.reshape(-1)).real)
    if after < before-1e-10*max(1.,abs(before),abs(after)):
        raise FloatingPointError('Exact sequential polar update decreased the overlap')
    return proposal,dict(overlap_before=before,overlap_after=after,
        rows=matrix.shape[0],columns=matrix.shape[1],estimated_workspace_bytes=required)


def _physical_site(site,length,orientation):
    if isinstance(site,bool) or not isinstance(site,Integral) or not 0 <= site < length:
        raise ValueError('site must be a valid physical site index')
    return int(site) if orientation == 'forward' else length-1-int(site)


@torch.no_grad()
def local_environment(source,candidate,isometry,site,*,orientation='forward',max_workspace_bytes=32*2**30):
    """Core-shaped C, so Re overlap = Re sum(C*conj(W_site))."""
    _orientation(orientation)
    _validate_triplet(source,candidate,isometry,orientation)
    a,b,w = [_orient(network,orientation) for network in (source,candidate,isometry)]
    _network_workspace(a,b,w,max_workspace_bytes)
    index = _physical_site(site,len(a),orientation)
    left = a[0].new_ones((1,1,1))
    right = a[0].new_ones((1,1,1))
    for i in range(index):
        left = _overlap_step(left,a[i],b[i],w[i])
    for i in range(len(a)-1,index,-1):
        right = _overlap_right_step(right,a[i],b[i],w[i])
    environment = _local_environment(left,right,a[index],b[index],w[index],max_workspace_bytes)
    return environment if orientation == 'forward' else environment.transpose(0,1)


@torch.no_grad()
def local_polar_update(source,candidate,isometry,site,*,orientation='forward',max_workspace_bytes=32*2**30):
    environment = local_environment(source,candidate,isometry,site,
        orientation=orientation,max_workspace_bytes=max_workspace_bytes)
    core = isometry[site]
    oriented = environment if orientation == 'forward' else environment.transpose(0,1)
    old = core if orientation == 'forward' else core.transpose(0,1)
    l,r,q,k = old.shape
    matrix = oriented.permute(2,1,0,3).reshape(q*r,l*k)
    u,_,vh = torch.linalg.svd(matrix,full_matrices=False)
    proposal = (u@vh).reshape(q,r,l,k).permute(2,1,0,3).contiguous()
    before = float(torch.vdot(environment.reshape(-1),core.reshape(-1)).real)
    after = float(torch.vdot(oriented.reshape(-1),proposal.reshape(-1)).real)
    result = [a.clone() for a in isometry]
    result[site] = proposal if orientation == 'forward' else proposal.transpose(0,1).contiguous()
    return result,dict(site=int(site),oriented_site=_physical_site(site,len(source),orientation),
        overlap_before=before,overlap_after=after,rows=matrix.shape[0],columns=matrix.shape[1])


@torch.no_grad()
def _polar_sweep_oriented(source,candidate,isometry,*,forward,max_workspace_bytes):
    _network_workspace(source,candidate,isometry,max_workspace_bytes)
    work = [a.clone() for a in isometry]
    length = len(work)
    fixed = [None]*(length+1)
    boundary = source[0].new_ones((1,1,1))
    if forward:
        fixed[length] = boundary
        for i in range(length-1,-1,-1):
            fixed[i] = _overlap_right_step(fixed[i+1],source[i],candidate[i],work[i])
        sites = range(length)
    else:
        fixed[0] = boundary
        for i in range(length):
            fixed[i+1] = _overlap_step(fixed[i],source[i],candidate[i],work[i])
        sites = range(length-1,-1,-1)
    running = boundary
    events = []
    for i in sites:
        left,right = (running,fixed[i+1]) if forward else (fixed[i],running)
        work[i],event = _update_core(left,right,source[i],candidate[i],work[i],max_workspace_bytes)
        event.update(site=i,oriented_site=i,direction='forward' if forward else 'reverse')
        events.append(event)
        if forward:
            running = _overlap_step(running,source[i],candidate[i],work[i])
        else:
            running = _overlap_right_step(running,source[i],candidate[i],work[i])
    return work,events


@torch.no_grad()
def polar_sweep(source,candidate,isometry,*,orientation='forward',forward=True,max_workspace_bytes=32*2**30):
    """One cached-environment coordinate pass; orientation fixes the ansatz."""
    _orientation(orientation)
    _validate_triplet(source,candidate,isometry,orientation)
    a,b,w = [_orient(network,orientation) for network in (source,candidate,isometry)]
    fitted,events = _polar_sweep_oriented(a,b,w,forward=forward,max_workspace_bytes=max_workspace_bytes)
    if orientation == 'reverse':
        for event in events:
            event['site'] = len(source)-1-event['oriented_site']
    return [core.contiguous() for core in _orient(fitted,orientation)],events


@torch.no_grad()
def fit_sequential(source,*,max_spatial,max_kraus,chi,orientation='forward',seed=2718,
                   sweeps=200,als_sweeps=1,tolerance=1e-6,inner_tolerance=1e-8,
                   max_workspace_bytes=32*2**30,initial=None,initial_isometry=None,progress=None):
    """Alternate exact local Stiefel polar updates with capped two-site B fits.

    One initial B sweep aligns its scale/bases to the random isometry. It is
    counted separately from the requested polar-cycle budget. Further cycles
    alternate coordinate pass direction while the sequential ansatz direction
    stays fixed. Returned B is normalized; losses use its fitted raw amplitude.
    Supplied warm starts must have the same dimensions/profile as this solve.
    """
    started = time.perf_counter()
    _orientation(orientation)
    _validate_network(source,'source')
    for value,name in ((max_spatial,'max_spatial'),(max_kraus,'max_kraus'),(chi,'chi'),
                       (als_sweeps,'als_sweeps'),(max_workspace_bytes,'max_workspace_bytes')):
        _positive_integer(value,name)
    if isinstance(sweeps,bool) or not isinstance(sweeps,Integral) or sweeps < 0:
        raise ValueError('sweeps must be a nonnegative integer')
    if not math.isfinite(tolerance) or tolerance < 0 or not math.isfinite(inner_tolerance) or inner_tolerance <= 0:
        raise ValueError('Finite nonnegative loss tolerance and positive inner tolerance are required')
    original = [a.detach().clone() for a in source]
    physical_target = [torch.nn.functional.pad(a,(0,max(0,max_kraus-a.shape[3]))) for a in original]
    target = _orient(physical_target,orientation)
    target_norm = float(norm_squared(target))
    if not math.isfinite(target_norm) or target_norm <= 0:
        raise ValueError('The target purification must have finite positive norm')
    candidate,_ = single_site_svd_initialization(target,max_spatial,max_kraus,1,seed,active_bonds=[])
    isometry = random_isometry(target,max_kraus,chi,seed=seed)
    for given,expected,name in ((initial,candidate,'candidate'),(initial_isometry,isometry,'isometry')):
        if given is None:
            continue
        work = _orient(given,orientation)
        if len(work) != len(expected) or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                                           for a,b in zip(work,expected)):
            raise ValueError(f'Initial {name} dimensions, dtype and device must match this solve')
        if name == 'candidate':
            candidate = [a.detach().clone() for a in work]
        else:
            isometry = [a.detach().clone() for a in work]
    _validate_triplet(target,candidate,isometry,'forward')
    _network_workspace(target,candidate,isometry,max_workspace_bytes)
    caps = [a.shape[1] for a in candidate[:-1]]
    records,history,events = [],[],[]
    best = None
    last_value = None
    polar_passes = core_updates = candidate_sweeps = pair_updates = completed = 0
    polar_seconds = als_seconds = 0.

    def evaluate(stage,cycle,**extra):
        nonlocal best,last_value
        raw = cost(target,candidate,isometry)
        if not math.isfinite(raw) or raw < -1e-10*max(1.,target_norm):
            raise FloatingPointError('Nonfinite or materially negative sequential objective')
        value = max(0.,raw)
        if last_value is not None and value > last_value+1e-10*max(1.,target_norm,abs(last_value)):
            raise FloatingPointError(f'{stage} increased the sequential global objective')
        last_value = value
        improved = best is None or value < best['value']
        if improved:
            best = dict(value=value,candidate=[a.clone() for a in candidate],
                        isometry=[a.clone() for a in isometry],evaluation=len(records)+1)
            history.append(value)
        row = dict(stage=stage,cycle=cycle,evaluation=len(records)+1,loss=value,
            unclipped_cost=raw,relative_cost=value/target_norm,
            best_relative_cost=best['value']/target_norm,improved=improved,
            seconds=time.perf_counter()-started,**extra)
        records.append(row)
        if progress is not None:
            progress(dict(row))
        return value

    initial_unprojected = evaluate('initial_seed',0)

    def refit_candidate(stage,cycle):
        nonlocal candidate,candidate_sweeps,pair_updates,als_seconds
        before = time.perf_counter()
        candidate,updates = candidate_two_site_sweep(target,candidate,isometry,
            max_workspace_bytes=max_workspace_bytes,bond_caps=caps)
        elapsed = time.perf_counter()-before
        als_seconds += elapsed
        candidate_sweeps += 1
        pairs = sum(update['block'] == 'candidate_pair' for update in updates)
        pair_updates += pairs
        return evaluate(stage,cycle,stage_seconds=elapsed,stage_updates=len(updates),pair_updates=pairs)

    initial_cost = refit_candidate('initial_candidate_als',0)
    stop_reason = 'target_tolerance' if best['value'] <= tolerance*target_norm else 'sweep_limit'
    for cycle in range(1,sweeps+1):
        if best['value'] <= tolerance*target_norm:
            stop_reason = 'target_tolerance'
            break
        before = time.perf_counter()
        isometry,updates = _polar_sweep_oriented(target,candidate,isometry,forward=bool(cycle%2),
                                                 max_workspace_bytes=max_workspace_bytes)
        elapsed = time.perf_counter()-before
        polar_seconds += elapsed
        polar_passes += 1
        core_updates += len(updates)
        for event in updates:
            event.update(cycle=cycle)
            if orientation == 'reverse':
                event['site'] = len(source)-1-event['oriented_site']
        events.extend(updates)
        evaluate('polar_core_pass',cycle,direction='forward' if cycle%2 else 'reverse',
                 stage_seconds=elapsed,stage_updates=len(updates))
        for _ in range(als_sweeps):
            refit_candidate('candidate_als',cycle)
        completed += 1
    if best['value'] <= tolerance*target_norm:
        stop_reason = 'target_tolerance'
    candidate,isometry = best['candidate'],best['isometry']
    stationarity = candidate_stationarity(target,candidate,isometry,source_norm_squared=target_norm,
                                          max_workspace_bytes=max_workspace_bytes)
    candidate_norm = float(norm_squared(candidate))
    if not math.isfinite(candidate_norm) or candidate_norm <= 0:
        raise FloatingPointError('The fitted candidate has invalid norm')
    raw_overlap = float(overlap(target,candidate,isometry).real)
    residual = max(0.,2-2*raw_overlap/math.sqrt(target_norm*candidate_norm))
    candidate[0] = candidate[0]/math.sqrt(candidate_norm)
    output = [a.contiguous() for a in _orient(candidate,orientation)]
    physical_isometry = [a.contiguous() for a in _orient(isometry,orientation)]
    defects = isometry_defects(physical_isometry,orientation=orientation)
    unchanged = all(torch.equal(a,b) for a,b in zip(source,original))
    if not unchanged:
        raise AssertionError('Sequential compression changed its source')
    info = dict(method='sequential_stiefel_polar_two_site_als',optimizer='polar',orientation=orientation,
        chi=chi,bond_profile=defects['bond_profile'],maximum_auxiliary_bond=max(defects['bond_profile']),
        initial_unprojected_cost=initial_unprojected,initial_cost=initial_cost,
        final_cost=best['value'],relative_cost=best['value']/target_norm,
        target_norm_squared=target_norm,candidate_norm_squared_before_normalization=candidate_norm,
        unnormalized_overlap_real=raw_overlap,normalized_purification_residual_squared=residual,
        trace_distance_upper_bound=math.sqrt(residual),
        converged=best['value']<=tolerance*target_norm,stop_reason=stop_reason,
        polar_sweep_limit=sweeps,outer_rounds_completed=completed,polar_passes=polar_passes,
        polar_core_updates=core_updates,inner_candidate_sweeps=candidate_sweeps,
        candidate_sweeps=candidate_sweeps,initialization_candidate_sweeps=1,inner_pair_updates=pair_updates,
        objective_evaluations=len(records),stage_records=records,evaluations=len(records),cost_history=history,
        polar_update_records=events,returned_evaluation=best['evaluation'],
        returned_candidate_inner_stationarity_norm=stationarity,
        returned_candidate_inner_stationary=stationarity<=inner_tolerance,
        maximum_local_isometry_defect=defects['maximum_local_defect'],local_isometry_defects=defects,
        source_unchanged=unchanged,source_norm_preserved=True,
        maximum_candidate_bond=max(a.shape[1] for a in output),spatial_caps=caps,
        polar_pass_seconds=polar_seconds,inner_fit_seconds=als_seconds,
        runtime_seconds=time.perf_counter()-started,fixed_target=True,dense_contractions=False,
        initialization='Random sequential Stiefel cores plus one candidate two-site ALS sweep',
        counting_note='Initial candidate ALS is separate from the polar cycle budget; candidate_sweeps includes it. One polar pass visits each core once, followed by als_sweeps bidirectional candidate sweeps.',
        limitation='Directional sequential/causal isometry family; finite chi has no approximation-error guarantee; alternating local minima remain possible')
    return output,physical_isometry,info
