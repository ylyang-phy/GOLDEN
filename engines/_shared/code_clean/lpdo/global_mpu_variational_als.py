"""Bounded finite-bond candidate solves for simultaneous MPU optimization.

Stationarity is measured after canonical ALS, by moving the gauge center
over the same finished physical candidate. No core is optimized during
this check. It never constructs a complete candidate basis. A small norm
is not a global inner-optimum or an outer-gradient-error certificate.
"""
from __future__ import annotations

import math
import time
import torch

from .fixed_target_isometry_tn import (
    _physical_workspace_guard, candidate_sweep, norm_squared, overlap,
)
from .local_trace_fit import _move_left, _move_right
from .uhlmann_tn import _overlap_step, _overlap_right_step


def _validate_candidate_networks(source, candidate, auxiliary):
    if not source or len(source) != len(candidate) or len(source) != len(auxiliary):
        raise ValueError('Source, candidate, and alignment must have the same nonzero length')
    device = source[0].device
    for network in (source,candidate,auxiliary):
        if any(a.dtype != torch.complex128 for a in network):
            raise ValueError('complex128 is required')
        if any(a.ndim != 4 or min(a.shape) < 1 or a.device != device for a in network):
            raise ValueError('Positive rank-four cores on one device are required')
        if network[0].shape[0] != 1 or network[-1].shape[1] != 1:
            raise ValueError('Open-boundary bonds must equal one')
        if any(a.shape[1] != b.shape[0] for a,b in zip(network,network[1:])):
            raise ValueError('Neighboring virtual bonds must match')
    for a,b,u in zip(source,candidate,auxiliary):
        if a.shape[2] != b.shape[2] or u.shape[2:] != (a.shape[3],b.shape[3]):
            raise ValueError('Source, candidate, and alignment local dimensions do not match')


def _pair_workspace_guard(source_pair, candidate_pair, auxiliary_pair,
                          max_workspace_bytes):
    a,b = source_pair
    x,y = candidate_pair
    u,v = auxiliary_pair
    rows = x.shape[0]*x.shape[2]*x.shape[3]
    columns = y.shape[1]*y.shape[2]*y.shape[3]
    intermediates = (
        x.shape[0]*u.shape[0]*a.shape[1]*a.shape[2]*a.shape[3],
        x.shape[0]*a.shape[1]*u.shape[1]*a.shape[2]*x.shape[3],
        b.shape[0]*b.shape[2]*b.shape[3]*y.shape[1]*v.shape[1],
        b.shape[0]*y.shape[1]*v.shape[0]*b.shape[2]*y.shape[3],
    )
    # Conservative local-storage allowance for contraction temporaries, old
    # and new pair tensors, and reduced SVD factors/workspace. This is not an
    # allocator-level peak-memory guarantee.
    elements = (8*sum(intermediates)+16*rows*columns
                +4*(rows+columns)*min(rows,columns))
    estimated = elements*a.element_size()
    if estimated > max_workspace_bytes:
        raise MemoryError('Two-site candidate ALS workspace estimate exceeds guard')
    return estimated


def _candidate_pair_rhs(left, right, source_pair, auxiliary_pair):
    """Project the unchanged global target into canonical pair exteriors.

    Contract each target core into its adjacent exterior first. All stored
    intermediates have at most one source and one candidate spatial bond.
    Joining the two halves therefore costs cubic spatial work at fixed local
    and auxiliary dimensions; no merged two-source block is constructed.
    """
    a,b = source_pair
    u,v = auxiliary_pair
    first = torch.einsum('acm,abpq->cmpbq',left,a.conj())
    first = torch.einsum('cmpbq,mnqk->cbnpk',first,u.conj())
    second = torch.einsum('bers,edo->brsdo',b.conj(),right)
    second = torch.einsum('brsdo,nosh->bdnrh',second,v.conj())
    return torch.einsum('cbnpk,bdnrh->cdpkrh',first,second).conj()


@torch.no_grad()
def candidate_two_site_sweep(source, candidate, auxiliary, *,
                             max_workspace_bytes=2*1024**3, bond_caps=None,
                             svd_driver=None, reuse_forward_environments=False):
    """Forward/backward optimal adjacent-pair updates at fixed spatial caps.

    The global purification objective reduces to ||T-H||_F^2 plus a constant
    in mixed-canonical exterior bases. A capped SVD of H is its exact pair
    minimizer. Local Kraus dimensions never change. By default every cut is
    capped at the input candidate's dimension; an inner fit supplies its
    original cap profile to every sweep, preserving available zero-weight
    directions across sweeps. No numerical singular-value cutoff is used.

    This assumes the supplied alignment is an isometry, as does one-site
    candidate_sweep. It neither compiles nor approximates that alignment.

    With ``reuse_forward_environments``, consumed right environments are
    replaced in place by forward prefixes. These prefixes contain finalized
    left cores and remain valid for the backward sweep. This removes one
    environment-building traversal without a second cache or approximation.
    """
    _validate_candidate_networks(source,candidate,auxiliary)
    if svd_driver not in (None,'gesvd','gesvdj'):
        raise ValueError('Only exact SVD drivers gesvd/gesvdj are supported')
    if max_workspace_bytes < 1:
        raise ValueError('A positive workspace limit is required')
    caps = ([b.shape[1] for b in candidate[:-1]] if bond_caps is None
            else list(bond_caps))
    if len(caps) != len(candidate)-1 or any(not isinstance(c,int) or c < 1 for c in caps):
        raise ValueError('One positive integer spatial cap per internal cut is required')
    if any(b.shape[1] > cap for b,cap in zip(candidate,caps)):
        raise ValueError('The candidate already exceeds a requested spatial cap')
    _physical_workspace_guard(source,candidate,auxiliary,max_workspace_bytes)
    if len(candidate) == 1:
        return candidate_sweep(source,candidate,auxiliary,
                               max_workspace_bytes=max_workspace_bytes)
    work = [b.detach().clone() for b in candidate]
    for i in range(len(work)-1,0,-1):
        _move_left(work,i)
    events = []
    for direction in ('right','left'):
        if direction == 'right':
            fixed = [None]*(len(work)+1)
            fixed[-1] = source[0].new_ones((1,1,1))
            for i in range(len(work)-1,-1,-1):
                fixed[i] = _overlap_right_step(fixed[i+1],source[i],work[i],auxiliary[i])
            running = source[0].new_ones((1,1,1))
            bonds = range(len(work)-1)
        elif not reuse_forward_environments:
            fixed = [source[0].new_ones((1,1,1))]
            for a,b,u in zip(source,work,auxiliary):
                fixed.append(_overlap_step(fixed[-1],a,b,u))
        if direction == 'left':
            running = source[0].new_ones((1,1,1))
            bonds = range(len(work)-2,-1,-1)
        for i in bonds:
            if direction == 'right' and reuse_forward_environments:
                # The next right exterior is fixed[i+2]; fixed[i] is dead.
                # Saving the prefix before this pair excludes both cores
                # about to change and is therefore valid on the return pass.
                fixed[i] = running
            estimated = _pair_workspace_guard(source[i:i+2],work[i:i+2],
                auxiliary[i:i+2],max_workspace_bytes)
            left,right = ((running,fixed[i+2]) if direction == 'right'
                          else (fixed[i],running))
            rhs = _candidate_pair_rhs(left,right,source[i:i+2],auxiliary[i:i+2])
            old = torch.einsum('cmpk,mdrh->cdpkrh',work[i],work[i+1])
            before = float(old.abs().square().sum()
                           -2*torch.vdot(rhs.reshape(-1),old.reshape(-1)).real)
            l,r,p,k,q,h = rhs.shape
            matrix = rhs.permute(0,2,3,1,4,5).reshape(l*p*k,r*q*h)
            options = dict(full_matrices=False)
            if matrix.is_cuda and svd_driver is not None:
                options['driver'] = svd_driver
            u,s,vh = torch.linalg.svd(matrix,**options)
            keep = min(caps[i],len(s))
            retained = float(s[:keep].square().sum())
            discarded = float(s[keep:].square().sum())
            after = -retained
            if after > before+1e-10*max(1.,abs(before),abs(after)):
                raise FloatingPointError('Canonical two-site candidate update increased the objective')
            if direction == 'right':
                first,second = u[:,:keep],s[:keep,None]*vh[:keep]
            else:
                first,second = u[:,:keep]*s[:keep],vh[:keep]
            work[i] = first.reshape(l,p,k,keep).permute(0,3,1,2).contiguous()
            work[i+1] = second.reshape(keep,r,q,h).contiguous()
            events.append(dict(block='candidate_pair',bond=i,direction=direction,
                before=before,after=after,spatial_cap=caps[i],retained_rank=keep,
                discarded_pair_weight=discarded,estimated_workspace_bytes=estimated,
                source_block_premerged=False))
            if direction == 'right':
                running = _overlap_step(running,source[i],work[i],auxiliary[i])
            else:
                running = _overlap_right_step(running,source[i+1],work[i+1],auxiliary[i+1])
    return work,events


@torch.no_grad()
def candidate_stationarity(source, candidate, auxiliary, *,
                           source_norm_squared=None,
                           max_workspace_bytes=2*1024**3,
                           return_site_norms=False):
    """Return max_i 2||B_i-rhs_i|| / sqrt(P_source), in canonical center gauges.

    At each site both exterior candidate bases are orthonormal, so the center
    derivative is exactly 2(B_i-rhs_i). Gauge-only QR moves leave the physical
    candidate unchanged. This checks the same B at every site, without
    differentiating QR or silently performing another optimization sweep.
"""
    if not source or len(source) != len(candidate) or len(source) != len(auxiliary):
        raise ValueError('Source, candidate, and alignment must have the same nonzero length')
    if any(a.dtype != torch.complex128 for a in list(source)+list(candidate)+list(auxiliary)):
        raise ValueError('complex128 is required')
    _physical_workspace_guard(source,candidate,auxiliary,max_workspace_bytes)
    source_norm_squared = (float(norm_squared(source)) if source_norm_squared is None
                           else float(source_norm_squared))
    if not math.isfinite(source_norm_squared) or source_norm_squared <= 0:
        raise ValueError('The source squared norm must be finite and positive')
    work = [b.detach().clone() for b in candidate]
    for i in range(len(work)-1,0,-1):
        _move_left(work,i)
    fixed = [None]*(len(work)+1)
    fixed[-1] = source[0].new_ones((1,1,1))
    for i in range(len(work)-1,-1,-1):
        fixed[i] = _overlap_right_step(fixed[i+1],source[i],work[i],auxiliary[i])
    running = source[0].new_ones((1,1,1))
    site_norms = []
    for i in range(len(work)):
        first = torch.einsum('acm,abpq->cmpbq',running,source[i].conj())
        second = torch.einsum('cmpbq,mnqk->cpbnk',first,auxiliary[i].conj())
        rhs = torch.einsum('cpbnk,bdn->cdpk',second,fixed[i+1]).conj()
        site_norms.append(2*float(torch.linalg.vector_norm(work[i]-rhs))
                          /math.sqrt(source_norm_squared))
        if i < len(work)-1:
            _move_right(work,i)
        running = _overlap_step(running,source[i],work[i],auxiliary[i])
    value = max(site_norms)
    if not all(math.isfinite(v) for v in site_norms):
        raise FloatingPointError('Non-finite candidate stationarity norm')
    return (value,site_norms) if return_site_norms else value


@torch.no_grad()
def fit_candidate_to_stationarity(source, candidate, auxiliary, *, max_sweeps=8,
                                  tolerance=1e-8, source_norm_squared=None,
                                  max_workspace_bytes=2*1024**3, update_sites=2,
                                  record_losses=False):
    """Fixed-cap adjacent-pair ALS, stopping at measured core stationarity.

One forward/backward ALS sweep is performed before each check. No center
projection, full-capacity inspection, bond growth, or dense state is used.
The returned state is useful even when the bounded inner solve fails; the
caller must not supply an envelope derivative in that case.

``update_sites=1`` explicitly selects the historical one-core sweep. The
stationarity diagnostic remains the canonical one-core tangent gradient:
an unconstrained two-site residual generally cannot vanish because its SVD
tail is discarded at an active spatial cap. Initial per-cut capacities are
conservative fixed limits; unused capacity beyond the seed is not created.
``record_losses=True`` adds diagnostic global-loss scans at each sweep;
the default avoids those scans because the outer optimizer evaluates loss.
"""
    if max_sweeps < 1 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Positive inner sweep count and stationarity tolerance are required')
    if update_sites not in (1,2):
        raise ValueError('Candidate updates must involve one or two adjacent sites')
    _validate_candidate_networks(source,candidate,auxiliary)
    started = time.perf_counter()
    source_norm_squared = (float(norm_squared(source)) if source_norm_squared is None
                           else float(source_norm_squared))
    if not math.isfinite(source_norm_squared) or source_norm_squared <= 0:
        raise ValueError('The source squared norm must be finite and positive')
    work = [b.detach().clone() for b in candidate]
    caps = [tuple(b.shape) for b in candidate]
    bond_caps = [b.shape[1] for b in candidate[:-1]]
    records = []
    pair_updates = 0
    maximum_discarded_pair_weight = summed_discarded_pair_weight = 0.
    for sweep in range(1,max_sweeps+1):
        if update_sites == 2:
            work,events = candidate_two_site_sweep(source,work,auxiliary,
                max_workspace_bytes=max_workspace_bytes,bond_caps=bond_caps)
        else:
            work,events = candidate_sweep(source,work,auxiliary,
                                         max_workspace_bytes=max_workspace_bytes)
        pair_events = [e for e in events if e['block'] == 'candidate_pair']
        pair_updates += len(pair_events)
        discarded = [e['discarded_pair_weight'] for e in pair_events]
        maximum_discarded_pair_weight = max(maximum_discarded_pair_weight,max(discarded,default=0.))
        summed_discarded_pair_weight += sum(discarded)
        if any(any(now > cap for now,cap in zip(b.shape,shape))
               for b,shape in zip(work,caps)):
            raise AssertionError('A finite-bond ALS solve increased a candidate dimension')
        stationarity = candidate_stationarity(source,work,auxiliary,
            source_norm_squared=source_norm_squared,
            max_workspace_bytes=max_workspace_bytes)
        record = dict(sweep=sweep,stationarity_norm=stationarity,
            seconds=time.perf_counter()-started,
            update_sites=update_sites,pair_updates=len(pair_events),
            maximum_discarded_pair_weight=max(discarded,default=0.))
        if record_losses:
            loss = source_norm_squared+float(norm_squared(work)-2*overlap(source,work,auxiliary).real)
            record.update(loss=loss,relative_loss=loss/source_norm_squared,
                          seconds=time.perf_counter()-started)
        records.append(record)
        if stationarity <= tolerance:
            break
    return work,dict(sweeps=len(records),stationarity_checks=len(records),
        stationarity_norm=stationarity,stationary=stationarity<=tolerance,
        update_sites=update_sites,
        sweep_method='two_site_capped_svd' if update_sites==2 else 'single_site_als',
        diagnostic_loss_scans=bool(record_losses),
        spatial_caps=bond_caps,pair_updates=pair_updates,
        maximum_discarded_pair_weight=maximum_discarded_pair_weight,
        summed_discarded_pair_weight=summed_discarded_pair_weight,
        records=records,
        criterion='Maximum over sites of the mixed-canonical center gradient norm 2||B_i-rhs_i||/sqrt(source norm squared), with the same physical candidate at every site',
        limitation='A small value neither proves a global inner minimum nor bounds the outer envelope-gradient error or guarantees a smooth inner branch')
