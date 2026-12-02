"""Local fixed-target LPDO fitting using physical Hilbert--Schmidt error.

Research prototype, independent of the production compressor. The variables
are one LPDO core or two adjacent cores with fixed shapes. The objective is
||rho(candidate)-rho(source)||_F^2, *not* the pair-center Bures objective.
Source tensors remain fixed throughout every sweep. Density MPO transfers
provide the environments; no full-chain density or purification is formed.

The four-layer environments have D^4 entries for equal source/candidate
bonds. This is considerably more costly than a purification overlap and is
not a claim that large-bond, long-chain fitting will be cheap or converge.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from scipy.optimize import least_squares

from .gpu_lpdo import lpdo_norm_squared_torch
from .uhlmann_tn import right_canonicalize_lpdo


def density_core(core):
    left, right, physical, _ = core.shape
    return torch.einsum("lrpa,LRqa->lLrRpq", core, core.conj()).reshape(
        left*left, right*right, physical, physical)


def left_step(env, first, second):
    return torch.einsum("ab,acpq,bdpq->cd", env, first.conj(), second)


def right_step(env, first, second):
    return torch.einsum("acpq,bdpq,cd->ab", first.conj(), second, env)


def hs_overlap(first, second):
    """Tr(rho(first)^dagger rho(second)), without normalization."""
    if len(first) != len(second):
        raise ValueError("Source and candidate lengths must agree")
    env = torch.ones((1, 1), device=first[0].device, dtype=first[0].dtype)
    for a, b in zip(first, second):
        env = left_step(env, density_core(a), density_core(b))
    return env.squeeze().real


def _right_environments(first, second):
    env = [None]*(len(first)+1)
    env[-1] = torch.ones((1, 1), device=first[0].device, dtype=first[0].dtype)
    for site in range(len(first)-1, -1, -1):
        env[site] = right_step(env[site+1], first[site], second[site])
    return env


def _left_environments(first, second):
    env = [torch.ones((1, 1), device=first[0].device, dtype=first[0].dtype)]
    for a, b in zip(first, second):
        env.append(left_step(env[-1], a, b))
    return env


def _block_overlap(left, right, first, second):
    env = left
    for a, b in zip(first, second):
        env = left_step(env, a, b)
    return (env*right).sum().real


def _join_mpo(cores):
    result = cores[0]
    for core in cores[1:]:
        result = torch.einsum("abpq,bcrt->acprqt", result, core).reshape(
            result.shape[0], core.shape[1], result.shape[2]*core.shape[2],
            result.shape[3]*core.shape[3])
    return result


def _metric_factor(gram):
    values, vectors = torch.linalg.eigh((gram+gram.mH)/2)
    cutoff = 64*torch.finfo(values.dtype).eps*max(float(values[-1]), 1e-300)
    keep = values > cutoff
    values, vectors = values[keep], vectors[:, keep]
    return vectors.mH, values.sqrt()


def _local_residual_map(source_block, environments):
    """Complete the local density quadratic as a stable squared residual.

    Eigenfactors of the left/right self environments remove null directions
    and avoid subtracting three O(1) traces to resolve an O(1e-20) error.
    The omitted constant is independent of the active cores. Eigenvalues
    below 64 eps times the largest value are treated as numerical zeros.
    """
    left_self, right_self, left_cross, right_cross = environments
    ul, sl = _metric_factor(left_self)
    ur, sr = _metric_factor(right_self)
    coefficient = torch.einsum("ab,acpq,cd->bdpq", left_cross, source_block.conj(), right_cross)
    weights = sl[:, None, None, None]*sr[None, :, None, None]
    target = torch.einsum("ia,acpq,jc->ijpq", ul, coefficient.conj(), ur)/weights
    wl, wr = sl[:, None]*ul, sr[:, None]*ur

    def residual(block):
        return torch.einsum("ia,acpq,jc->ijpq", wl, block, wr)-target

    return residual, float(target.abs().square().sum())


@torch.enable_grad()
def _fit_block(candidate, source_mpo, start, width, environments, *,
               purity, iterations, gradient_tolerance, solver):
    stop = start+width
    parameters = [torch.nn.Parameter(a.detach().clone().contiguous()) for a in candidate[start:stop]]
    residual, projected_norm = _local_residual_map(_join_mpo(source_mpo[start:stop]), environments)
    constant = (float(purity)-projected_norm)/float(purity)
    evaluations = 0

    def loss():
        block = _join_mpo([density_core(a) for a in parameters])
        return residual(block).abs().square().sum()/purity

    before = float(loss().detach())
    if solver == "gauss_newton":
        if candidate[0].device.type != "cpu":
            raise ValueError("The explicit-Jacobian Gauss--Newton prototype requires CPU tensors")
        shapes = [p.shape for p in parameters]
        sizes = [2*p.numel() for p in parameters]
        initial = torch.cat([torch.view_as_real(p.detach()).reshape(-1) for p in parameters]).numpy()

        def unpack(vector):
            return [torch.view_as_complex(part.reshape(*shape, 2).contiguous())
                    for part, shape in zip(torch.split(vector, sizes), shapes)]

        def residual_real(vector):
            block = _join_mpo([density_core(a) for a in unpack(vector)])
            r = residual(block)/purity.sqrt()
            return torch.view_as_real(r.contiguous()).reshape(-1)

        def fun(vector):
            return residual_real(torch.from_numpy(vector)).detach().numpy()

        def jac(vector):
            return torch.autograd.functional.jacobian(residual_real,
                torch.from_numpy(vector), vectorize=True).detach().numpy()

        result = least_squares(fun, initial, jac=jac, max_nfev=iterations,
            gtol=gradient_tolerance, ftol=1e-13, xtol=1e-13, method="trf")
        after = 2*float(result.cost)
        accepted = np.isfinite(after) and after <= before+2e-15
        if accepted:
            candidate[start:stop] = [a.detach().clone() for a in unpack(torch.from_numpy(result.x))]
        return dict(start=start, width=width, before=before+constant, after=after+constant,
            stable_residual_before=before, stable_residual_after=after, local_constant=constant,
            accepted=bool(accepted), iterations=int(result.njev), evaluations=int(result.nfev),
            gradient_max=2*float(result.optimality), solver=solver,
            solver_success=bool(result.success), solver_message=result.message,
            jacobian_shape=list(result.jac.shape))
    optimizer = torch.optim.LBFGS(parameters, lr=1., max_iter=iterations,
        max_eval=max(iterations*2, 2), tolerance_grad=gradient_tolerance,
        tolerance_change=0., history_size=20, line_search_fn="strong_wolfe")

    def closure():
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad(set_to_none=True)
        objective = loss()
        objective.backward()
        for parameter in parameters:
            parameter.grad = parameter.grad.contiguous()
        return objective

    optimizer.step(closure)
    after_tensor = closure()
    after = float(after_tensor.detach())
    gradient = max(float(p.grad.abs().max()) for p in parameters)
    accepted = bool(torch.isfinite(after_tensor)) and after <= before+2e-15
    if accepted:
        candidate[start:stop] = [p.detach().clone() for p in parameters]
    state = optimizer.state[parameters[0]]
    return dict(start=start, width=width, before=before+constant, after=after+constant,
        stable_residual_before=before, stable_residual_after=after,
        local_constant=constant,
        accepted=accepted, iterations=int(state.get("n_iter", 0)),
        evaluations=evaluations, gradient_max=gradient, solver=solver)


@torch.no_grad()
def _move_right(candidate, site):
    a = candidate[site]
    left, right, physical, kraus = a.shape
    q, r = torch.linalg.qr(a.permute(0, 2, 3, 1).reshape(-1, right), mode="reduced")
    rank = q.shape[1]
    candidate[site] = q.reshape(left, physical, kraus, rank).permute(0, 3, 1, 2).contiguous()
    candidate[site+1] = torch.einsum("ab,brpk->arpk", r, candidate[site+1])


@torch.no_grad()
def _move_left(candidate, site):
    a = candidate[site]
    left, right, physical, kraus = a.shape
    q, r = torch.linalg.qr(a.reshape(left, -1).mT, mode="reduced")
    candidate[site] = q.mT.reshape(-1, right, physical, kraus).contiguous()
    candidate[site-1] = torch.einsum("lrpk,ra->lapk", candidate[site-1], r.mT)


def fit_physical_density(source, initial, *, block_size=1, sweeps=2,
                         local_iterations=100, gradient_tolerance=1e-10,
                         relative_tolerance=1e-15, jitter=1e-5, seed=2718,
                         solver="lbfgs"):
    """Fit fixed-shape cores by bidirectional local optimization sweeps.

    ``initial`` supplies spatial and Kraus dimensions; there is no dimension
    allocation search. A seeded perturbation of the canonical center can
    activate zero singular directions in a rank-deficient initial factor.
    A rejected fit is rolled back. The output is normalized.
    ``gauss_newton`` uses a dense *local* residual Jacobian and a trust-region
    least-squares solver; it is intended for small local parameter counts.
    """
    started = time.perf_counter()
    if block_size not in (1, 2) or len(source) < block_size:
        raise ValueError("Use one-site or adjacent two-site blocks")
    if local_iterations < 1 or sweeps < 1 or jitter < 0:
        raise ValueError("Iterations/sweeps must be positive and jitter nonnegative")
    if solver not in ("lbfgs", "gauss_newton"):
        raise ValueError("Choose lbfgs or gauss_newton")
    target = right_canonicalize_lpdo(source)
    candidate = right_canonicalize_lpdo(initial)
    seed_state = [a.clone() for a in candidate]
    with torch.no_grad():
        source_mpo = [density_core(a) for a in target]
        purity = hs_overlap(target, target).detach()
        initial_error = float((hs_overlap(candidate, candidate)
            -2*hs_overlap(target, candidate)+purity)/purity)
        already_exact = initial_error <= relative_tolerance
        if jitter and not already_exact:
            # Bring the center to a middle site before activating null modes.
            center = len(candidate)//2
            for site in range(center):
                _move_right(candidate, site)
            generator = torch.Generator(device=candidate[0].device).manual_seed(seed)
            noise = torch.randn(candidate[center].shape, dtype=candidate[0].dtype,
                                device=candidate[0].device, generator=generator)
            noise *= jitter*torch.linalg.vector_norm(candidate[center])/torch.linalg.vector_norm(noise)
            candidate[center] += noise
            candidate = right_canonicalize_lpdo(candidate)
    records, history = [], [initial_error]
    length = len(candidate)
    sweep = -1
    for sweep in range(0 if already_exact else sweeps):
        for direction in ("right", "left"):
            with torch.no_grad():
                current_mpo = [density_core(a) for a in candidate]
                if direction == "right":
                    self_env = _right_environments(current_mpo, current_mpo)
                    cross_env = _right_environments(source_mpo, current_mpo)
                    running_self = running_cross = torch.ones_like(self_env[-1])
                    sites = range(length-block_size+1)
                else:
                    self_env = _left_environments(current_mpo, current_mpo)
                    cross_env = _left_environments(source_mpo, current_mpo)
                    running_self = running_cross = torch.ones_like(self_env[0])
                    sites = range(length-block_size, -1, -1)
            for site in sites:
                stop = site+block_size
                envs = ((running_self, self_env[stop], running_cross, cross_env[stop])
                        if direction == "right" else
                        (self_env[site], running_self, cross_env[site], running_cross))
                event = _fit_block(candidate, source_mpo, site, block_size, envs,
                    purity=purity, iterations=local_iterations,
                    gradient_tolerance=gradient_tolerance, solver=solver)
                event.update(sweep=sweep+1, direction=direction)
                records.append(event)
                with torch.no_grad():
                    if direction == "right" and site < length-block_size:
                        _move_right(candidate, site)
                        core = density_core(candidate[site])
                        running_self = left_step(running_self, core, core)
                        running_cross = left_step(running_cross, source_mpo[site], core)
                    elif direction == "left" and site > 0:
                        last = stop-1
                        _move_left(candidate, last)
                        core = density_core(candidate[last])
                        running_self = right_step(running_self, core, core)
                        running_cross = right_step(running_cross, source_mpo[last], core)
            with torch.no_grad():
                error = float((hs_overlap(candidate, candidate)
                    -2*hs_overlap(target, candidate)+purity)/purity)
                history.append(error)
            if error <= relative_tolerance:
                break
        if error <= relative_tolerance:
            break
    with torch.no_grad():
        norm = lpdo_norm_squared_torch(candidate)
        candidate[0] /= norm**.5
        final_error = float((hs_overlap(candidate, candidate)
            -2*hs_overlap(target, candidate)+purity)/purity)
        normalized_fit_error = final_error
        returned_initial = final_error > initial_error+1e-14
        if returned_initial:
            candidate, final_error = seed_state, initial_error
    return candidate, dict(objective="full_physical_relative_squared_Hilbert_Schmidt",
        block_size=block_size, solver=solver, fixed_source=True, initial_relative_error=initial_error,
        final_relative_error=final_error, relative_error_history=history,
        normalized_fit_relative_error=normalized_fit_error, returned_initial=returned_initial,
        jitter=jitter, seed=seed, sweeps_completed=sweep+1, blocks=records,
        local_iterations=sum(e["iterations"] for e in records),
        objective_evaluations=sum(e["evaluations"] for e in records),
        runtime_seconds=time.perf_counter()-started)
