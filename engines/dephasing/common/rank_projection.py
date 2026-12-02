"""Rank-D pair projection using a Hermitian eigensolve, with SVD fallback.

Only the retained left singular subspace is needed: Q Q^dagger M is the
Eckart--Young projection. Computing V and all singular values is redundant.
Ill-conditioned retained spectra and small/strongly rectangular matrices
use the original SVD. No randomized or approximate low-rank solver is used.
"""
import time
import torch
from tracked_ipd import split_pair as svd_split

STATS = dict(eigh_calls=0, svd_calls=0, seconds=0.)


@torch.no_grad()
def split_weight(theta, cap):
    """Forward rank projection and retained weight, kept on the input device.

    The coupled objective does not consume a discarded-weight diagnostic.
    Avoid both its extra norm reduction and its scalar device-to-host copy.
    """
    start = time.perf_counter()
    l,s,a,r,t,b = theta.shape
    m = theta.reshape(l*s*a, r*t*b)
    rows,cols = m.shape
    if m.is_cuda and rows>=64 and rows<=2*cols and 0<cap<min(rows,cols):
        values,vectors = torch.linalg.eigh(m@m.mH)
        if bool(values[-cap] > 1e-12*values[-1]):
            q = vectors[:,-cap:].flip(1).contiguous()
            right = q.mH@m
            weight = right.abs().square().sum()
            STATS['eigh_calls'] += 1
            STATS['seconds'] += time.perf_counter()-start
            return (q.reshape(l,s,a,cap).permute(0,3,1,2).contiguous(),
                    right.reshape(cap,r,t,b).contiguous(), weight)
    left,right,_ = svd_split(theta,cap,0.,True)
    STATS['svd_calls'] += 1
    STATS['seconds'] += time.perf_counter()-start
    return left,right,right.abs().square().sum()


@torch.no_grad()
def split_trial_weights(thetas, cap):
    """Batch independent trial projections; retain the same spectral guard.

    Only three same-shaped pair matrices are batched. All contraction tiles
    and caches retain their existing bounds. Fall back per unresolved matrix.
    """
    shape = thetas[0].shape
    assert all(x.shape==shape for x in thetas)
    l,s,a,r,t,b = shape
    rows,cols = l*s*a,r*t*b
    if not (thetas[0].is_cuda and rows>=64 and rows<=2*cols and 0<cap<min(rows,cols)):
        return [split_weight(x,cap) for x in thetas]
    # Budget all batch temporaries and eigensolver work before allocating them.
    from memory_safety import device_headroom
    estimate = len(thetas)*16*(6*rows*cols+8*rows*rows)
    if estimate>min(512*2**20,device_headroom(thetas[0].device,refresh=estimate>64*2**20)):
        return [split_weight(x,cap) for x in thetas]
    start=time.perf_counter()
    m=torch.stack(thetas).reshape(len(thetas),rows,cols)
    values,vectors=torch.linalg.eigh(m@m.mH)
    resolved=(values[:,-cap]>1e-12*values[:,-1]).cpu().tolist()
    q=vectors[:,:,-cap:].flip(2).contiguous()
    right=q.mH@m
    weights=right.abs().square().sum(dim=(-1,-2))
    result=[]
    for i,good in enumerate(resolved):
        if good:
            result.append((q[i].reshape(l,s,a,cap).permute(0,3,1,2).contiguous(),
                           right[i].reshape(cap,r,t,b).contiguous(),weights[i]))
            STATS['eigh_calls']+=1
        else:
            left,rhs,_=svd_split(thetas[i],cap,0.,True)
            result.append((left,rhs,rhs.abs().square().sum()))
            STATS['svd_calls']+=1
    STATS['seconds']+=time.perf_counter()-start
    return result


@torch.no_grad()
def split_pair(theta, cap, cutoff=0., forward=True):
    start = time.perf_counter()
    l, s, a, r, t, b = theta.shape
    m = theta.reshape(l*s*a, r*t*b)
    rows, cols = m.shape
    eligible = (m.is_cuda and cutoff == 0 and forward and rows >= 64
                and rows <= 2*cols and 0 < cap < min(rows, cols))
    if eligible:
        values, vectors = torch.linalg.eigh(m @ m.mH)
        # Squaring the condition number is harmless for the leading subspace
        # only while its retained spectrum remains resolved in float64.
        if bool(values[-cap] > 1e-12*values[-1]):
            q = vectors[:, -cap:].flip(1).contiguous()
            right = q.mH @ m
            total = m.abs().square().sum()
            discarded = float(((total-right.abs().square().sum())/total).clamp_min(0.))
            left = q.reshape(l, s, a, cap).permute(0, 3, 1, 2).contiguous()
            right = right.reshape(cap, r, t, b).contiguous()
            STATS['eigh_calls'] += 1
            STATS['seconds'] += time.perf_counter()-start
            return left, right, discarded
    result = svd_split(theta, cap, cutoff, forward)
    STATS['svd_calls'] += 1
    STATS['seconds'] += time.perf_counter()-start
    return result
