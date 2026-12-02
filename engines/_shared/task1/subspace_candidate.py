"""Optional monotone candidate ALS using a small left search subspace.

For H the exact canonical pair RHS and X=L R the old pair, let
Q=orth([orth(L), H orth(R†)]). X belongs to col(Q); consequently the best
rank-D approximation within that subspace cannot be worse than X. The SVD
has at most 2*old_bond rows rather than d*K*D rows. This is a restricted
pair update, not the unrestricted best rank-D approximation of H.
No production default or global objective is changed by importing this file.
"""
from __future__ import annotations

from numbers import Integral
import math
import time

import torch

from lpdo.fixed_target_isometry_tn import _physical_workspace_guard, candidate_sweep
from lpdo.global_mpu_variational_als import (
    _candidate_pair_rhs, _pair_workspace_guard, _validate_candidate_networks)
from lpdo.local_trace_fit import _move_left
from lpdo.uhlmann_tn import _overlap_step, _overlap_right_step


def _svd(matrix, driver):
    kwargs = dict(full_matrices=False)
    if matrix.is_cuda and driver is not None:
        kwargs['driver'] = driver
    return torch.linalg.svd(matrix, **kwargs)


def _objective(matrix, rhs):
    return float(matrix.abs().square().sum()
                 - 2*torch.vdot(rhs.reshape(-1), matrix.reshape(-1)).real)


@torch.no_grad()
def subspace_svd_update(rhs, old_left, old_right, rank, *, power_iterations=0,
                        svd_driver=None, fallback_full=True):
    """Return U,s,Vh for a checked rank-capped pair and objective diagnostics.

    old_left/old_right use the matrix grouping (left bond,p,K) and
    (right bond,p,K), respectively. All their existing column directions
    are retained, even when a core is rank deficient. CUDA may opt into
    gesvd or gesvdj; CPU always uses its unchanged default SVD backend.
    """
    if (rhs.ndim!=2 or old_left.ndim!=2 or old_right.ndim!=2
            or old_left.shape[0]!=rhs.shape[0] or old_right.shape[1]!=rhs.shape[1]
            or old_left.shape[1]!=old_right.shape[0]):
        raise ValueError('RHS and old factors have incompatible matrix dimensions')
    if (not isinstance(rank,Integral) or isinstance(rank,bool) or rank<old_left.shape[1]
            or not isinstance(power_iterations,Integral) or isinstance(power_iterations,bool)
            or power_iterations<0):
        raise ValueError('Rank must preserve the old bond; power count must be nonnegative')
    if svd_driver not in (None,'gesvd','gesvdj'):
        raise ValueError('Only exact SVD drivers gesvd/gesvdj are supported')
    if any(x.device!=rhs.device or x.dtype!=rhs.dtype for x in (old_left,old_right)):
        raise ValueError('All matrices must share device and dtype')
    if any(not bool(torch.isfinite(x).all()) for x in (rhs,old_left,old_right)):
        raise FloatingPointError('Nonfinite local pair data')
    started=time.perf_counter()
    old=old_left@old_right
    before=_objective(old,rhs)
    rhs_squared=float(rhs.abs().square().sum())
    old_basis=torch.linalg.qr(old_left,mode='reduced').Q
    right_basis=torch.linalg.qr(old_right.mH,mode='reduced').Q
    search=rhs@right_basis
    for _ in range(power_iterations):
        search_basis=torch.linalg.qr(search,mode='reduced').Q
        trial_right=torch.linalg.qr(rhs.mH@search_basis,mode='reduced').Q
        search=rhs@trial_right
    basis=torch.linalg.qr(torch.cat((old_basis,search),dim=1),mode='reduced').Q
    small=basis.mH@rhs
    sub_u,s,vh=_svd(small,svd_driver)
    keep=min(int(rank),len(s))
    u=basis@sub_u[:,:keep];s=s[:keep];vh=vh[:keep]
    proposed=(u*s)@vh
    after=_objective(proposed,rhs)
    allowance=1e-10*max(1.,abs(before),abs(after),rhs_squared)
    used_fallback=False
    if not math.isfinite(after) or after>before+allowance:
        if not fallback_full:
            raise FloatingPointError('Restricted pair update increased the canonical objective')
        u,s,vh=_svd(rhs,svd_driver)
        keep=min(int(rank),len(s));u=u[:,:keep];s=s[:keep];vh=vh[:keep]
        proposed=(u*s)@vh
        after=_objective(proposed,rhs)
        used_fallback=True
        if not math.isfinite(after) or after>before+allowance:
            raise FloatingPointError('Full-SVD fallback increased the canonical objective')
    retained=float(s.square().sum())
    discarded_unclipped=rhs_squared-retained
    if discarded_unclipped < -allowance:
        raise FloatingPointError('Retained singular weight exceeds the exact RHS norm')
    residual_squared=float((rhs-proposed).abs().square().sum())
    if abs(residual_squared-(rhs_squared-retained))>allowance:
        raise FloatingPointError('Subspace singular weight disagrees with actual pair residual')
    return u,s,vh,dict(before=before,after=after,retained_rank=keep,
        requested_rank=int(rank),old_bond=old_left.shape[1],
        subspace_dimension=basis.shape[1],svd_shape=list(rhs.shape if used_fallback else small.shape),
        restricted_svd_shape=list(small.shape),
        full_rhs_shape=list(rhs.shape),power_iterations=int(power_iterations),
        svd_driver=svd_driver if rhs.is_cuda else None,
        requested_svd_driver=svd_driver,full_svd_fallback=used_fallback,
        rhs_norm_squared=rhs_squared,retained_pair_weight=retained,
        discarded_pair_weight=max(0.,discarded_unclipped),
        unclipped_discarded_pair_weight=discarded_unclipped,
        actual_pair_residual_squared=residual_squared,
        old_pair_residual_squared=float((rhs-old).abs().square().sum()),
        pair_update_seconds=time.perf_counter()-started,
        update_method='old_subspace_plus_rhs_right_basis')


@torch.no_grad()
def candidate_two_site_sweep(source,candidate,auxiliary,*,
        max_workspace_bytes=2*1024**3,bond_caps=None,power_iterations=0,
        svd_driver=None,fallback_full=True):
    """Baseline-compatible forward/backward ALS with restricted pair SVDs.

    The alignment must be an isometry, exactly as in the existing baseline.
    No numerical-zero cutoff is used. Every accepted pair has its actual
    canonical global objective checked. Saved discarded weights include
    error outside the entire search subspace.
    """
    _validate_candidate_networks(source,candidate,auxiliary)
    if max_workspace_bytes<1:raise ValueError('Positive workspace limit required')
    caps=([b.shape[1] for b in candidate[:-1]] if bond_caps is None else list(bond_caps))
    if (len(caps)!=len(candidate)-1 or
            any(not isinstance(c,int) or isinstance(c,bool) or c<1 for c in caps)):
        raise ValueError('One positive integer cap per internal cut is required')
    if any(b.shape[1]>cap for b,cap in zip(candidate,caps)):
        raise ValueError('Candidate already exceeds a requested spatial cap')
    _physical_workspace_guard(source,candidate,auxiliary,max_workspace_bytes)
    if len(candidate)==1:
        return candidate_sweep(source,candidate,auxiliary,max_workspace_bytes=max_workspace_bytes)
    work=[b.detach().clone() for b in candidate]
    for i in range(len(work)-1,0,-1):_move_left(work,i)
    events=[]
    for direction in ('right','left'):
        boundary=source[0].new_ones((1,1,1))
        if direction=='right':
            fixed=[None]*(len(work)+1);fixed[-1]=boundary
            for i in range(len(work)-1,-1,-1):
                fixed[i]=_overlap_right_step(fixed[i+1],source[i],work[i],auxiliary[i])
            bonds=range(len(work)-1)
        else:
            fixed=[boundary]
            for a,b,w in zip(source,work,auxiliary):
                fixed.append(_overlap_step(fixed[-1],a,b,w))
            bonds=range(len(work)-2,-1,-1)
        running=boundary
        for i in bonds:
            estimated=_pair_workspace_guard(source[i:i+2],work[i:i+2],
                auxiliary[i:i+2],max_workspace_bytes)
            left,right=((running,fixed[i+2]) if direction=='right' else (fixed[i],running))
            rhs=_candidate_pair_rhs(left,right,source[i:i+2],auxiliary[i:i+2])
            l,r,p,k,q,h=rhs.shape
            matrix=rhs.permute(0,2,3,1,4,5).reshape(l*p*k,r*q*h)
            old_left=work[i].permute(0,2,3,1).reshape(l*p*k,-1)
            old_right=work[i+1].reshape(old_left.shape[1],r*q*h)
            u,s,vh,row=subspace_svd_update(matrix,old_left,old_right,caps[i],
                power_iterations=power_iterations,svd_driver=svd_driver,
                fallback_full=fallback_full)
            keep=len(s)
            first,second=((u,s[:,None]*vh) if direction=='right' else (u*s,vh))
            work[i]=first.reshape(l,p,k,keep).permute(0,3,1,2).contiguous()
            work[i+1]=second.reshape(keep,r,q,h).contiguous()
            row.update(block='candidate_pair',bond=i,direction=direction,
                spatial_cap=caps[i],estimated_workspace_bytes=estimated,
                source_block_premerged=False)
            events.append(row)
            if direction=='right':running=_overlap_step(running,source[i],work[i],auxiliary[i])
            else:running=_overlap_right_step(running,source[i+1],work[i+1],auxiliary[i+1])
    return work,events
