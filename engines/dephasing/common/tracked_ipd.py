"""Bounded Müller-style local Renyi-2 purification disentangling.

Alternating adjacent-pair CG optimizations; canonical spatial SVD after each
pair and canonical Kraus SVD after each sweep. Intermediate Kraus truncation
uses a small relative singular-value threshold, not the final K cap. The
requested D/K caps are imposed at the end. Intermediate D is explicitly
bounded by intermediate_bond_factor * D (this experiment: D=32).
All tensor algebra, SVDs and differentiation run on the input device. Only
the small Hermitian-chart vector/gradient goes to SciPy's CPU CG controller.
"""
from robust_linalg import svd as robust_svd
from dataclasses import dataclass, asdict
import math
import time
import numpy as np
import torch
from scipy.optimize import minimize
from renyi_gradient import entropy2 as matrix_entropy2
from entropy_chart import EntropyChart
from memory_safety import device_headroom,release_caches,ensure_host
from lpdo_sim._kernels.local_trace_fit import _move_left, _move_right


@dataclass(frozen=True)
class Options:
    sweeps: int = 8
    cg_maxiter: int = 500
    cg_gtol: float = 1e-5
    relative_svd_cutoff: float = 1e-6
    intermediate_bond_factor: int = 2
    plateau_window: int = 5
    plateau_relative_tolerance: float = 1e-3
    workspace_gib: float = 32.


def svd(matrix):
    return robust_svd(matrix, full_matrices=False,
                            **({'driver': 'gesvd'} if matrix.is_cuda else {}))


def pair_tensor(a, b):
    return torch.einsum('lmsa,mrtb->lsartb', a, b)


def transform(theta, unitary):
    l, s, a, r, t, b = theta.shape
    flat = theta.permute(0, 1, 3, 4, 2, 5).reshape(l*s*r*t, a*b)
    return (flat @ unitary).reshape(l, s, r, t, a, b).permute(0, 1, 4, 2, 3, 5).contiguous()


def entropy2(theta):
    l, s, a, r, t, b = theta.shape
    matrix = theta.reshape(l*s*a, r*t*b)
    return matrix_entropy2(matrix)


def hermitian(x, n):
    z = x.reshape(n, n)
    return (z + z.T)/2 + .5j*(z-z.T)


def optimize_pair(theta, options, progress=None, record_unitary=None):
    theta = theta.detach()
    n = theta.shape[2]*theta.shape[5]
    before = float(entropy2(theta))
    best = [before, np.zeros(n*n)]
    evaluations = 0
    chart = EntropyChart(theta)
    best_unitary = [torch.eye(n,device=theta.device,dtype=theta.dtype)]

    def objective(x):
        nonlocal evaluations
        loss,grad,unitary = chart.evaluate(x)
        # A single transfer supplies both value and gradient to unchanged SciPy CG.
        packed = torch.cat((loss.reshape(1),grad)).cpu().numpy()
        value = float(packed[0])
        gradient = packed[1:].copy()
        if not math.isfinite(value) or not np.isfinite(gradient).all():
            raise FloatingPointError('Nonfinite local entropy or CG gradient')
        if value < best[0]:
            best[:] = [value, x.copy()]
            best_unitary[0] = unitary.clone()
        evaluations += 1
        if progress and (evaluations == 1 or evaluations % 20 == 0):
            progress(dict(stage='local_cg', evaluations=evaluations, entropy=value))
        return value, gradient

    result = minimize(objective, best[1], jac=True, method='CG',
                      options=dict(gtol=options.cg_gtol, maxiter=options.cg_maxiter))
    with torch.no_grad():
        unitary = best_unitary[0]
        updated = transform(theta, unitary)
        after = float(entropy2(updated))
        defect = float(torch.linalg.matrix_norm(unitary.mH@unitary-torch.eye(n, device=theta.device)))
        if after > before + 1e-10 or defect > 1e-9:
            raise FloatingPointError('Local disentangler failed descent/unitarity check')
    if record_unitary is not None:
        record_unitary(unitary.detach().clone())
    return updated, dict(entropy_before=before, entropy_after=after,
                        cg_iterations=int(result.nit), evaluations=evaluations,
                        cg_success=bool(result.success), cg_message=str(result.message),
                        unitarity_defect=defect, best_evaluated_iterate=True,
                        initialization="identity", initial_parameter_norm=0., restart_count=0)


def retained_rank(s, cap, cutoff):
    if len(s) == 0 or not torch.isfinite(s).all() or s[0] <= 0:
        raise FloatingPointError('Invalid canonical singular spectrum')
    keep = max(1, min(cap, int((s > s[0]*cutoff).sum())))
    discarded = float(s[keep:].square().sum()/s.square().sum())
    return keep, discarded


@torch.no_grad()
def split_pair(theta, cap, cutoff, forward):
    l, s, a, r, t, b = theta.shape
    u, z, vh = svd(theta.reshape(l*s*a, r*t*b))
    rank, discarded = retained_rank(z, cap, cutoff)
    if forward:
        left, right = u[:, :rank], z[:rank, None]*vh[:rank]
    else:
        left, right = u[:, :rank]*z[:rank], vh[:rank]
    left = left.reshape(l, s, a, rank).permute(0, 3, 1, 2).contiguous()
    right = right.reshape(rank, r, t, b).contiguous()
    return left, right, discarded


@torch.no_grad()
def truncate_kraus(cores, cap, cutoff, events=None):
    """Canonical one-site SVD; discarded weights are global, not local-gauge artifacts."""
    work = [a.clone() for a in cores]
    for i in range(len(work)-1, 0, -1):
        _move_left(work, i)
    losses = []
    for i, a in enumerate(work):
        u, s, vh = svd(a.reshape(-1, a.shape[-1]))
        keep, loss = retained_rank(s, min(cap, a.shape[-1]), cutoff)
        if events is not None:
            events.append(dict(kind="embedding", sites=[i], tensor=vh.mH[:, :keep].detach().clone()))
        work[i] = (u[:, :keep]*s[:keep]).reshape(*a.shape[:-1], keep)
        losses.append(loss)
        work[i] /= torch.linalg.vector_norm(work[i])
        if i < len(work)-1:
            _move_right(work, i)
    return work, losses


@torch.no_grad()
def truncate_spatial(cores, cap, cutoff):
    """One-site canonical bond SVD avoids an unnecessary two-site final tensor."""
    work = [a.clone() for a in cores]
    for i in range(len(work)-1, 0, -1):
        _move_left(work, i)
    losses = []
    for i in range(len(work)-1):
        a = work[i]
        l, r, s, k = a.shape
        u, z, vh = svd(a.permute(0, 2, 3, 1).reshape(l*s*k, r))
        keep, loss = retained_rank(z, cap, cutoff)
        work[i] = u[:, :keep].reshape(l, s, k, keep).permute(0, 3, 1, 2).contiguous()
        transfer = z[:keep, None]*vh[:keep]
        work[i+1] = torch.einsum('ab,brsk->arsk', transfer, work[i+1])
        work[i+1] /= torch.linalg.vector_norm(work[i+1])
        losses.append(loss)
    work[-1] /= torch.linalg.vector_norm(work[-1])
    return work, losses


@torch.no_grad()
def spatial_entropy_mean(cores):
    """Canonical bond entropies for the five-sweep plateau diagnostic."""
    work = [a.clone() for a in cores]
    for i in range(len(work)-1, 0, -1):
        _move_left(work, i)
    values = []
    for i in range(len(work)-1):
        a = work[i]
        l, r, s, k = a.shape
        m = a.permute(0, 2, 3, 1).reshape(l*s*k, r)
        gram = m.mH@m
        values.append(float(-torch.log(gram.abs().square().sum()/m.abs().square().sum().square())))
        _move_right(work, i)
    return sum(values)/max(1, len(values))


@torch.no_grad()
def compress(source, D, K, options=None, progress=None, checkpoint=None, resume=None, events=None):
    options = options or Options()
    if options.sweeps < 1 or D < 1 or K < 1:
        raise ValueError('Positive sweep and bond limits are required')
    started = time.perf_counter()
    work = [a.clone() for a in (resume['cores'] if resume else source)]
    history = list(resume['history']) if resume else []
    summaries = list(resume['sweep_summaries']) if resume else []
    start = resume['completed_sweeps'] if resume else 0
    cap = options.intermediate_bond_factor*D
    already_plateau = bool(resume and resume.get('plateau'))
    stop_reason = 'relative_entropy_plateau' if already_plateau else 'sweep_limit'
    for sweep in range(start, start if already_plateau else options.sweeps):
        forward = sweep % 2 == 0
        if forward:
            for i in range(len(work)-1, 0, -1): _move_left(work, i)
            bonds = range(len(work)-1)
        else:
            for i in range(len(work)-1): _move_right(work, i)
            bonds = range(len(work)-2, -1, -1)
        sweep_losses = []
        for i in bonds:
            a, b = work[i:i+2]
            rows, cols = a.shape[0]*a.shape[2]*a.shape[3], b.shape[1]*b.shape[2]*b.shape[3]
            estimate = 16*(16*rows*cols+12*min(rows, cols)**2)
            if estimate > options.workspace_gib*2**30:
                raise MemoryError(f'Local entropy workspace {estimate/2**30:.2f} GiB exceeds {options.workspace_gib}')
            if a.is_cuda:
                if estimate>device_headroom(a.device):release_caches()
                if estimate>device_headroom(a.device):
                    raise MemoryError('IPD workspace exceeds live GPU headroom; saved target retained')
            else:ensure_host(estimate)
            def report(event):
                if progress: progress(dict(sweep=sweep+1, bond=i, **event))
            began = time.perf_counter()
            def record_unitary(unitary):
                if events is not None:
                    events.append(dict(kind="unitary", sites=[i,i+1], tensor=unitary.reshape(a.shape[-1],b.shape[-1],a.shape[-1],b.shape[-1])))
            theta, info = optimize_pair(pair_tensor(a, b), options, report, record_unitary)
            work[i], work[i+1], loss = split_pair(theta, cap, options.relative_svd_cutoff, forward)
            center = i+1 if forward else i
            work[center] /= torch.linalg.vector_norm(work[center])
            info.update(sweep=sweep+1, bond=i, spatial_discarded=loss,
                        retained_D=work[i].shape[1], workspace_estimate_bytes=estimate,
                        seconds=time.perf_counter()-began)
            history.append(info)
            sweep_losses.append(loss)
            report(dict(stage='pair_complete', **{k:v for k,v in info.items() if k not in ('sweep','bond')}))
        # Threshold only between sweeps: do not prematurely impose the final K.
        work, losses = truncate_kraus(work, max(a.shape[-1] for a in work), options.relative_svd_cutoff, events)
        mean = spatial_entropy_mean(work)
        summaries.append(dict(sweep=sweep+1, mean_spatial_renyi2_nats=mean,
                              spatial_discarded=sweep_losses, kraus_discarded=losses,
                              max_D=max(a.shape[1] for a in work), max_K=max(a.shape[3] for a in work)))
        plateau = False
        window = options.plateau_window
        if window > 0 and len(summaries) > window:
            old = summaries[-window-1]['mean_spatial_renyi2_nats']
            gain = (old-mean)/max(abs(old), 1e-15)
            plateau = 0 <= gain < options.plateau_relative_tolerance
            summaries[-1]['window_relative_entropy_improvement'] = gain
        if checkpoint:
            checkpoint(dict(cores=work, history=history, sweep_summaries=summaries,
                            completed_sweeps=sweep+1, plateau=plateau))
        if progress: progress(dict(stage='sweep_complete', **summaries[-1]))
        if plateau:
            stop_reason = 'relative_entropy_plateau'
            break
    work, final_spatial = truncate_spatial(work, D, options.relative_svd_cutoff)
    work, final_kraus = truncate_kraus(work, K, options.relative_svd_cutoff, events)
    losses = [r['spatial_discarded'] for r in history]
    losses += [v for r in summaries for v in r['kraus_discarded']]
    losses += final_spatial + final_kraus
    # Triangle bound across normalized projected purifications. This is NOT
    # the global-fit objective; entropy reduction itself is gauge-only.
    trace_distance_bound = min(1., sum(math.sqrt(2-2*math.sqrt(max(0., 1-w))) for w in losses))
    return work, dict(method='local_renyi2_disentangler', options=asdict(options),
                      sweeps=len(summaries), history=history, sweep_summaries=summaries,
                      final_spatial_discarded=final_spatial, final_kraus_discarded=final_kraus,
                      discarded_weight_sum=sum(losses), trace_distance_upper_bound=trace_distance_bound,
                      stop_reason=stop_reason, plateau_reached=stop_reason=='relative_entropy_plateau',
                      seconds=time.perf_counter()-started, final_max_D=max(a.shape[1] for a in work),
                      final_max_K=max(a.shape[3] for a in work),
                      scope=f'Muller Sec II.2 threshold sweeps with intermediate spatial cap {cap}; final D,K caps',
                      objective='mean/bond spatial Renyi-2 entropy; no global purification loss reported')
