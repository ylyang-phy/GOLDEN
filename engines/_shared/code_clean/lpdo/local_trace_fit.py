"""Fixed-target local trace-distance fitting with two-layer environments.

This research compressor optimizes normalized physical RDMs on fixed-width
windows, holding the post-trace target fixed.  Only one candidate LPDO core is
varied at a time.  Every transfer below is explicitly split into two binary
contractions, so no four-spatial-index environment is constructed.

For fixed physical dimension, window width, and optimizer iteration count,
the contractions cost O(L D**3 K); open window indices multiply this by a
constant exponential in the window width.  Outside environments have D**2
entries.  A three-site window is the full physical density only when L=3.
Matching local windows on longer chains does not certify global trace error.
"""
from __future__ import annotations

import time
import torch


def left_transfer(environment, core):
    partial = torch.einsum("ab,arpk->brpk", environment, core)
    return torch.einsum("brpk,bspk->rs", partial, core.conj())


def right_transfer(environment, core):
    partial = torch.einsum("rs,arpk->aspk", environment, core)
    return torch.einsum("aspk,bspk->ab", partial, core.conj())


def trace_environments(cores):
    one = torch.ones((1, 1), dtype=cores[0].dtype, device=cores[0].device)
    left = [one]
    for core in cores:
        left.append(left_transfer(left[-1], core))
    right = [None]*(len(cores)+1)
    right[-1] = one
    for i in range(len(cores)-1, -1, -1):
        right[i] = right_transfer(right[i+1], cores[i])
    return left, right


def window_density(cores, left, right):
    """Normalized contiguous RDM; no product of Kraus legs is formed."""
    environment = left[:, :, None, None]
    for core in cores:
        partial = torch.einsum("abij,arpk->brijpk", environment, core)
        environment = torch.einsum("brijpk,bsqk->rsipjq", partial, core.conj())
        r, s, i, p, j, q = environment.shape
        environment = environment.reshape(r, s, i*p, j*q)
    rho = torch.einsum("rsij,rs->ij", environment, right)
    rho = (rho+rho.mH)/2
    return rho/torch.trace(rho).real


def trace_distance(actual, target):
    difference = actual-target
    return torch.linalg.eigvalsh((difference+difference.mH)/2).abs().sum()/2


def local_jacobian_memory(candidate, site, active, chunk_size):
    """Conservative workspace estimate; excludes stored source/candidate cores."""
    real_bytes = candidate[site].real.element_size()
    complex_bytes = candidate[site].element_size()
    rows, elements = 0, 0
    for start, stop, _ in active:
        physical = 1
        for a in candidate[start:stop]:
            physical *= a.shape[2]
        bond = max(max(a.shape[:2]) for a in candidate[start:stop])
        kraus = max(a.shape[-1] for a in candidate[start:stop])
        rows += 2*physical**2
        elements += physical**2*bond**2*kraus
    columns = 2*candidate[site].numel()
    chunk = min(chunk_size, rows)
    jacobian_bytes = rows*columns*real_bytes
    gram_bytes = 4*rows**2*real_bytes
    differentiation_bytes = (8*(chunk+1)*elements*complex_bytes
                             +chunk*columns*real_bytes)
    return dict(residual_rows=rows, parameter_columns=columns,
        jacobian_chunk_size=chunk, jacobian_bytes=jacobian_bytes,
        estimated_gram_workspace_bytes=gram_bytes,
        estimated_differentiation_workspace_bytes=differentiation_bytes,
        estimated_workspace_bytes=jacobian_bytes+gram_bytes+differentiation_bytes)


def _chunked_jacobian(function, vector, chunk_size):
    """Batched reverse-mode derivatives with bounded residual-row batches."""
    variable = vector.detach().requires_grad_()
    output = function(variable)
    rows = output.numel()
    jacobian = torch.empty((rows,variable.numel()),dtype=variable.dtype,device=variable.device)
    for start in range(0,rows,chunk_size):
        stop = min(rows,start+chunk_size)
        cotangents = torch.zeros((stop-start,rows),dtype=output.dtype,device=output.device)
        indices = torch.arange(stop-start,device=output.device)
        cotangents[indices,indices+start] = 1
        derivative, = torch.autograd.grad(output,variable,grad_outputs=cotangents,
            is_grads_batched=True,retain_graph=stop < rows)
        jacobian[start:stop] = derivative.detach()
    return jacobian


@torch.no_grad()
def _move_right(cores, site):
    a = cores[site]
    l, r, d, k = a.shape
    q, transfer = torch.linalg.qr(a.permute(0, 2, 3, 1).reshape(l*d*k, r))
    cores[site] = q.reshape(l, d, k, -1).permute(0, 3, 1, 2).contiguous()
    cores[site+1] = torch.einsum("ab,brpk->arpk", transfer, cores[site+1])


@torch.no_grad()
def _move_left(cores, site):
    a = cores[site]
    l, r, d, k = a.shape
    q, transfer = torch.linalg.qr(a.reshape(l, -1).mH)
    cores[site] = q.mH.reshape(-1, r, d, k).contiguous()
    cores[site-1] = torch.einsum("lrpk,ra->lapk", cores[site-1], transfer.mH)


@torch.no_grad()
def _initial_candidate(source, max_spatial, max_kraus, seed, jitter):
    """On-site Kraus SVD, fixed-cap padding, and exact spatial QR gauges."""
    length = len(source)
    cores = []
    for a in source:
        matrix = a.reshape(-1, a.shape[-1])
        u, s, _ = torch.linalg.svd(matrix, full_matrices=False)
        keep = min(max_kraus, len(s))
        cores.append((u[:, :keep]*s[:keep]).reshape(*a.shape[:-1], keep))
    # A post-trace source may have edge bonds larger than d*K. Shrink only
    # this seed, keeping the exact target intact. All factorizations have
    # at most one composite (D*d*K) side; no two-site tensor is assembled.
    for i in range(length-1, 0, -1):
        _move_left(cores, i)
    for i in range(length-1):
        a = cores[i]
        l, r, d, k = a.shape
        matrix = a.permute(0,2,3,1).reshape(l*d*k,r)
        if min(matrix.shape) > max_spatial:
            u,s,vh = torch.linalg.svd(matrix,full_matrices=False)
            q,transfer = u[:,:max_spatial],s[:max_spatial,None]*vh[:max_spatial]
        else:
            q,transfer = torch.linalg.qr(matrix)
        cores[i] = q.reshape(l,d,k,-1).permute(0,3,1,2).contiguous()
        cores[i+1] = torch.einsum("ab,brpk->arpk",transfer,cores[i+1])
    # Allow Kraus degrees of freedom on sites without a freshly reset bath.
    dims = [int(a.shape[2])*max_kraus for a in cores]
    left_cap, right_cap = [1], [1]*(length+1)
    for d in dims:
        left_cap.append(min(max_spatial, left_cap[-1]*d))
    for i in range(length-1, -1, -1):
        right_cap[i] = min(max_spatial, right_cap[i+1]*dims[i])
    bonds = [min(a, b) for a, b in zip(left_cap, right_cap)]
    result = []
    for i, a in enumerate(cores):
        b = torch.zeros((bonds[i], bonds[i+1], a.shape[2], max_kraus),
                        dtype=a.dtype, device=a.device)
        b[:a.shape[0], :a.shape[1], :, :a.shape[-1]] = a
        result.append(b)
    # Put a complete local basis on either side of the initial center, even
    # when the current state has zero Schmidt values in padded directions.
    center = length//2
    for i in range(length-1, center, -1):
        _move_left(result, i)
    for i in range(center):
        _move_right(result, i)
    generator = torch.Generator(device=result[0].device).manual_seed(seed)
    if jitter:
        noise = torch.randn(result[center].shape, dtype=result[0].dtype,
                            device=result[0].device, generator=generator)
        result[center] += jitter*torch.linalg.vector_norm(result[center])*noise/torch.linalg.vector_norm(noise)
    result[center] /= torch.linalg.vector_norm(result[center])
    return result, center


@torch.enable_grad()
def _fit_core(candidate, site, windows, targets, left, right, *, iterations,
              objective, smoothness, gradient_tolerance, gn_iterations,
              jacobian_chunk_size, max_workspace_bytes):
    parameter = torch.nn.Parameter(candidate[site].clone().contiguous())
    active = [(start, stop, target) for (start, stop), target in zip(windows, targets)
              if start <= site < stop]
    evaluations = 0
    memory = local_jacobian_memory(candidate,site,active,jacobian_chunk_size)
    if gn_iterations and memory["estimated_workspace_bytes"] > max_workspace_bytes:
        raise MemoryError(f"Local-RDM Gauss-Newton estimated workspace {memory['estimated_workspace_bytes']} "
                          f"bytes exceeds guard {max_workspace_bytes}; lower jacobian_chunk_size or "
                          "explicitly choose gn_iterations=0 for trace-only LBFGS")

    def distances(core):
        values = []
        for start, stop, target in active:
            local = [core if i == site else candidate[i] for i in range(start, stop)]
            rho = window_density(local, left[start], right[stop])
            if objective == "hs":
                value = (rho-target).abs().square().sum()
            else:
                delta = rho-target
                spectrum = torch.linalg.eigvalsh((delta+delta.mH)/2)
                magnitudes = ((spectrum.square()+smoothness**2).sqrt()
                              if smoothness else spectrum.abs())
                value = (magnitudes.sum()/2).square()
            values.append(value)
        return torch.stack(values).mean()

    initial_cost = float(distances(parameter).detach())

    def residual(vector):
        core = torch.view_as_complex(vector.reshape(*parameter.shape, 2).contiguous())
        values = []
        for start, stop, target in active:
            local = [core if i == site else candidate[i] for i in range(start, stop)]
            rho = window_density(local, left[start], right[stop])
            values.append(torch.view_as_real((rho-target).contiguous()).reshape(-1))
        return torch.cat(values)

    vector = torch.view_as_real(parameter.detach()).reshape(-1)
    damping = 1e-8
    gn_records = []
    for gn_step in range(gn_iterations):
        value = residual(vector).detach()
        norm = float(value.square().sum())
        if norm < 1e-24:
            break
        jacobian = _chunked_jacobian(residual,vector,jacobian_chunk_size)
        # Residual-space solve: matrix size depends on physical window, not D.
        gram = jacobian@jacobian.T
        identity = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
        accepted = False
        for attempt in range(8):
            step = -jacobian.T@torch.linalg.solve(gram+damping*identity, value)
            trial = vector+step
            after = float(residual(trial).detach().square().sum())
            if after < norm:
                vector = trial
                damping = max(damping/3, 1e-14)
                accepted = True
                break
            damping *= 10
        gn_records.append(dict(before=norm, after=after if accepted else norm,
                               accepted=accepted, damping=damping))
        if not accepted:
            break
    with torch.no_grad():
        parameter.copy_(torch.view_as_complex(vector.reshape(*parameter.shape, 2).contiguous()))
    gn_candidate = parameter.detach().clone()
    before = float(distances(parameter).detach())
    optimizer = torch.optim.LBFGS([parameter], lr=1., max_iter=iterations,
        max_eval=iterations*2, tolerance_grad=gradient_tolerance,
        tolerance_change=1e-22, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad()
        cost = distances(parameter)
        cost.backward()
        return cost

    optimizer.step(closure)
    after = float(distances(parameter).detach())
    if not bool(torch.isfinite(parameter).all()) or not after <= before:
        parameter = gn_candidate
        after = before
    accepted = bool(torch.isfinite(parameter).all()) and after <= initial_cost+1e-18
    if accepted:
        candidate[site] = parameter.detach()/torch.linalg.vector_norm(parameter.detach())
    return dict(site=site, before=initial_cost, after=after if accepted else initial_cost,
                after_hs_initializer=before,
                evaluations=evaluations, accepted=accepted, objective=objective,
                smoothness=smoothness, gauss_newton=gn_records, memory=memory)


@torch.no_grad()
def fit_local_trace(source, *, max_spatial, max_kraus, window_size=3,
        sweeps=3, local_iterations=100, tolerance=1e-7, jitter=.01, seed=2718,
        objective="trace", smoothness=0., gradient_tolerance=1e-12, gn_iterations=20,
        jacobian_chunk_size=8, max_workspace_bytes=2*1024**3):
    """Refine fixed-target RDMs by single-core coordinate minimization.

    The default uses HS Gauss--Newton initialization followed by minimizing
    the mean squared true trace distance of windows containing the active
    core. Squaring preserves the single-window optimum; it changes weighting
    when several imperfectly fitted windows compete. ``hs`` is a comparison.
    For L > window_size these incident-window updates are local surrogates:
    changing a core can also affect other RDMs through their environments.
    The best maximum-window error at sweep boundaries is retained.
    Untouched half-chain environments are cached for each directional sweep.
    For fixed window width and optimization budget, a sweep costs O(L D**3 K)
    with no D**4 term.  The optional Gauss--Newton initializer materializes a
    local Jacobian with O(d**(2w)) residual rows and O(D**2 K) columns; its
    residual-space linear solve therefore introduces no D**4 operations.
    Reverse derivatives use at most ``jacobian_chunk_size`` cotangents at a
    time. A conservative workspace guard is checked before Jacobian allocation;
    ``gn_iterations=0`` explicitly disables the GN initializer.
    """
    if objective not in ("trace", "hs") or min(max_spatial,max_kraus,window_size,sweeps,local_iterations) < 1:
        raise ValueError("Invalid objective or nonpositive dimensions/iteration budgets")
    if jacobian_chunk_size < 1 or max_workspace_bytes < 1 or gn_iterations < 0:
        raise ValueError("Jacobian chunk size/workspace must be positive; GN iterations must be nonnegative")
    started = time.perf_counter()
    target = [a.detach().clone() for a in source]
    length = len(target)
    width = min(window_size, length)
    windows = [(i, i+width) for i in range(length-width+1)]
    left, right = trace_environments(target)
    targets = [window_density(target[start:stop], left[start], right[stop]).detach()
               for start, stop in windows]
    candidate, center = _initial_candidate(target, max_spatial, max_kraus, seed, 0.)

    def errors():
        l, r = trace_environments(candidate)
        return [float(trace_distance(window_density(candidate[a:b], l[a], r[b]), t))
                for (a,b),t in zip(windows,targets)]

    initial = errors()
    history, records = [max(initial)], []
    best_error = max(initial)
    best = [a.clone() for a in candidate]
    best_center = center
    if max(initial) > tolerance and jitter:
        generator = torch.Generator(device=candidate[0].device).manual_seed(seed)
        noise = torch.randn(candidate[center].shape, dtype=candidate[0].dtype,
                            device=candidate[0].device, generator=generator)
        candidate[center] += jitter*torch.linalg.vector_norm(candidate[center])*noise/torch.linalg.vector_norm(noise)
        candidate[center] /= torch.linalg.vector_norm(candidate[center])
    sweep = -1
    for sweep in range(0 if max(initial) <= tolerance else sweeps):
        # Start at the canonical center; at L=3 the center spans the entire
        # purification when both boundary physical-Kraus spaces are full.
        converged = False
        for direction, order in (("right", range(center, length)),
                                 ("left", range(length-2, -1, -1))):
            left, right = trace_environments(candidate)
            for site in order:
                while center < site:
                    _move_right(candidate, center)
                    left[center+1] = left_transfer(left[center], candidate[center])
                    center += 1
                while center > site:
                    _move_left(candidate, center)
                    right[center] = right_transfer(right[center+1], candidate[center])
                    center -= 1
                record = _fit_core(candidate, site, windows, targets, left, right,
                    iterations=local_iterations, objective=objective, smoothness=smoothness,
                    gradient_tolerance=gradient_tolerance, gn_iterations=gn_iterations,
                    jacobian_chunk_size=jacobian_chunk_size,max_workspace_bytes=max_workspace_bytes)
                record.update(sweep=sweep+1, direction=direction)
                records.append(record)
                # A full window has only constant width, so this early-stop
                # check does not introduce an extra chain-length factor.
                if width == length and max(errors()) <= tolerance:
                    converged = True
                    break
            if converged:
                break
        history.append(max(errors()))
        if history[-1] < best_error:
            best_error = history[-1]
            best = [a.clone() for a in candidate]
            best_center = center
        if history[-1] <= tolerance:
            break
    candidate, center = best, best_center
    candidate[center] /= torch.linalg.vector_norm(candidate[center])
    return candidate, dict(method="single_site_fixed_target_local_trace",
        objective=objective, optimizer="hs_gauss_newton_then_trace_lbfgs" if objective == "trace" else "hs_gauss_newton_then_hs_lbfgs",
        local_surrogate=width < length, window_size=width, normalized=True,
        target_unchanged=True, full_state_objective=width==length,
        initial_max_window_trace_distance=max(initial),
        final_max_window_trace_distance=best_error, history=history,
        sweeps_completed=sweep+1, updates=records,
        elapsed_seconds=time.perf_counter()-started,
        environment_layers=2, environment_spatial_rank=2)
