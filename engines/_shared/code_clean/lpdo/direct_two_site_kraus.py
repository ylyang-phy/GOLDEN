"""Fixed-dimension, direct minimization of the local purification Bures cost.

The variables are the entries of two factors X and Y, with fixed spatial
dimension min(D, left*d1*K, d2*right*K) and exactly K auxiliary entries per
site. There is one deterministic SVD initialization and no dimension search.
Analytic gradients, real-inner-product L-BFGS, and an Armijo line search act
on the exact nuclear-norm objective. No differentiation through SVD vectors
or spatial SVD projection occurs during optimization. At singular overlap
matrices the SVD polar factor selects a nuclear-norm subgradient.
"""
from __future__ import annotations

import math
import time

import torch

from .gpu_lpdo import _svd_torch_robust


def _to_pair(matrix, shape, kraus):
    left, d1, d2, right = shape
    return (matrix.reshape(left, d1, kraus, d2, right, kraus)
            .permute(0, 1, 3, 4, 2, 5).reshape(math.prod(shape), kraus**2))


def _to_spatial(matrix, shape, kraus):
    left, d1, d2, right = shape
    return (matrix.reshape(left, d1, d2, right, kraus, kraus)
            .permute(0, 1, 4, 2, 3, 5)
            .reshape(left*d1*kraus, d2*right*kraus))


def _value_gradient(target, x, y, shape, kraus, norm_target):
    """Real differential dC=Re <gx,dx>+Re <gy,dy> for complex factors."""
    candidate = _to_pair(x @ y, shape, kraus)
    u, singular, vh = _svd_torch_robust(target.mH @ candidate)
    overlap = float(singular.sum().item())
    norm = float(candidate.abs().square().sum().item())
    cost = norm_target + norm - 2.*overlap
    gradient = 2.*(candidate - target @ (u @ vh))
    spatial_gradient = _to_spatial(gradient, shape, kraus)
    gx, gy = spatial_gradient @ y.mH, x.mH @ spatial_gradient
    fidelity = min(1., max(0., overlap**2 / max(norm_target*norm, 1e-300)))
    return cost, gx, gy, fidelity, norm


def _inner(first, second):
    return float(torch.vdot(first, second).real.item())


def _minimize(target, x, y, shape, kraus, norm_target, *, iterations,
              tolerance, gradient_tolerance, stop_on_exact, history_size=10):
    nx, sx, sy = x.numel(), x.shape, y.shape
    parameters = torch.cat((x.reshape(-1), y.reshape(-1)))
    evaluations = 0

    def evaluate(p):
        nonlocal evaluations
        evaluations += 1
        cost, gx, gy, fidelity, norm = _value_gradient(
            target, p[:nx].reshape(sx), p[nx:].reshape(sy), shape, kraus, norm_target)
        return cost, torch.cat((gx.reshape(-1), gy.reshape(-1))), fidelity, norm

    cost, gradient, fidelity, norm = evaluate(parameters)
    costs, gradients, memory = [cost], [], []
    epsilon = torch.finfo(target.real.dtype).eps
    accepted, converged, reason = 0, False, "iteration_limit"
    for step in range(iterations+1):
        gradient_norm = math.sqrt(max(0., _inner(gradient, gradient)))
        gradients.append(gradient_norm)
        if not math.isfinite(cost) or not math.isfinite(gradient_norm):
            raise FloatingPointError("Nonfinite direct Bures objective/gradient")
        if (stop_on_exact and cost <= 8*epsilon*norm_target
                and fidelity >= 1.-8*epsilon):
            converged, reason = True, "roundoff_exact"
            break
        small_gradient = gradient_norm <= gradient_tolerance*max(1., math.sqrt(norm_target))
        small_change = (len(costs) == 1 or
                        abs(costs[-1]-costs[-2]) <= tolerance*max(norm_target, 1e-300))
        if small_gradient and small_change:
            converged, reason = True, "cost_and_gradient"
            break
        if step == iterations:
            break
        # L-BFGS two-loop recursion with real inner products on complex arrays.
        q, alphas = gradient.clone(), []
        for displacement, delta_gradient, inverse_curvature in reversed(memory):
            alpha = inverse_curvature*_inner(displacement, q)
            alphas.append(alpha)
            q = q-alpha*delta_gradient
        if memory:
            s, g, _ = memory[-1]
            q = q*(_inner(s, g)/max(_inner(g, g), 1e-300))
        for (s, g, rho), alpha in zip(memory, reversed(alphas)):
            q = q+s*(alpha-rho*_inner(g, q))
        direction = -q
        slope = _inner(gradient, direction)
        if not math.isfinite(slope) or slope >= 0.:
            memory.clear()
            direction, slope = -gradient, -gradient_norm**2
        # Every trial recomputes the nuclear norm and its derivative. The polar
        # factor is not held fixed while judging a step's objective decrease.
        step_size, found = 1., False
        for _ in range(40):
            proposed = parameters+step_size*direction
            new_cost, new_gradient, new_fidelity, new_norm = evaluate(proposed)
            if math.isfinite(new_cost) and new_cost <= cost+1e-4*step_size*slope:
                found = True
                break
            step_size *= .5
        if not found:
            reason = "line_search_failed"
            break
        displacement, delta_gradient = proposed-parameters, new_gradient-gradient
        curvature = _inner(displacement, delta_gradient)
        if curvature > 1e-12*math.sqrt(max(0., _inner(displacement, displacement)
                                         *_inner(delta_gradient, delta_gradient))):
            memory.append((displacement, delta_gradient, 1./curvature))
            memory = memory[-history_size:]
        parameters, cost, gradient = proposed, new_cost, new_gradient
        fidelity, norm = new_fidelity, new_norm
        accepted += 1
        costs.append(cost)
    return parameters[:nx].reshape(sx), parameters[nx:].reshape(sy), dict(
        cost=max(0., cost), fidelity=fidelity, norm=norm,
        objective_history=[max(0., v)/norm_target for v in costs],
        gradient_norm_history=gradients, iterations=accepted,
        objective_evaluations=evaluations, converged=converged, stop_reason=reason)


@torch.no_grad()
def _compress_pair_direct(first, second, *, max_spatial, max_kraus, cutoff,
                          iterations, tolerance, direction, max_workspace_bytes,
                          stop_on_exact, gradient_tolerance=1e-8):
    started = time.perf_counter()
    left, _, d1, old_q1 = map(int, first.shape)
    _, right, d2, old_q2 = map(int, second.shape)
    shape, kraus = (left, d1, d2, right), max_kraus
    rows, old_auxiliary = math.prod(shape), old_q1*old_q2
    rank = min(max_spatial, left*d1*kraus, d2*right*kraus)
    smaller = min(rows, old_auxiliary)
    # Includes L-BFGS history; vendor SVD workspaces are not strictly bounded.
    parameter_count = rank*(left*d1*kraus+d2*right*kraus)
    estimated_bytes = first.element_size()*(
        6*rows*old_auxiliary+8*smaller**2+6*rows*kraus**2
        +6*smaller*kraus**2+48*parameter_count)
    if estimated_bytes > max_workspace_bytes:
        raise MemoryError(f"Direct two-site workspace estimate {estimated_bytes} bytes "
                          f"exceeds guard {max_workspace_bytes}")
    target = torch.einsum("lmpa,mrtb->lptrab", first, second).reshape(rows, old_auxiliary)
    norm_target = float(target.abs().square().sum().item())
    if not math.isfinite(norm_target) or norm_target <= 0.:
        raise FloatingPointError("Nonpositive two-site input norm")
    u, singular, _ = _svd_torch_robust(target)
    rank_lower_bound = float(singular[kraus**2:].square().sum().item())
    # Exact auxiliary change of basis: retain every economy-SVD column. No
    # numerical-rank cutoff or dimension allocation is used for the target.
    target = (u*singular).contiguous()
    initial = torch.zeros((rows, kraus**2), dtype=target.dtype, device=target.device)
    copied = min(target.shape[1], kraus**2)
    initial[:, :copied] = target[:, :copied]
    a, s, bh = _svd_torch_robust(_to_spatial(initial, shape, kraus))
    x, y = a[:, :rank], s[:rank, None]*bh[:rank]
    initialization_seconds = time.perf_counter()-started
    x, y, result = _minimize(target, x, y, shape, kraus, norm_target,
        iterations=iterations, tolerance=tolerance, gradient_tolerance=gradient_tolerance,
        stop_on_exact=stop_on_exact)
    if result["norm"] <= 0. or not math.isfinite(result["norm"]):
        raise FloatingPointError("Nonpositive optimized purification norm")
    # QR shifts the canonical center exactly. It does not truncate or project
    # the optimized B, and the K-sized auxiliary legs never change shape.
    if direction == "right":
        x, transfer = torch.linalg.qr(x, mode="reduced")
        y = (transfer@y)*math.sqrt(norm_target/result["norm"])
    else:
        q, transfer = torch.linalg.qr(y.mH, mode="reduced")
        x = (x@transfer.mH)*math.sqrt(norm_target/result["norm"])
        y = q.mH
    a = x.reshape(left, d1, kraus, rank).permute(0, 3, 1, 2).contiguous()
    b = y.reshape(rank, d2, right, kraus).permute(0, 2, 1, 3).contiguous()
    diagnostic = dict(result, direction=direction, input_kraus=[old_q1, old_q2],
        output_kraus=[kraus, kraus], input_spatial=int(first.shape[1]), output_spatial=rank,
        exterior_spatial=[left, right], seed="fixed_dimension_joint_svd",
        optimizer="direct_lbfgs", relative_bures_cost=result["cost"]/norm_target,
        retained_norm_fraction=result["norm"]/norm_target,
        fidelity_lower_bound=result["fidelity"],
        trace_distance_upper_bound=math.sqrt(max(0., 1.-result["fidelity"])),
        gradient_tolerance=gradient_tolerance, cutoff_used=False,
        spatial_constraint_inactive=(max_spatial >= min(left*d1*kraus, d2*right*kraus)),
        relative_rank_lower_bound=rank_lower_bound/norm_target,
        relative_cost_gap_to_rank_lower_bound=(result["cost"]-rank_lower_bound)/norm_target,
        estimated_workspace_bytes=estimated_bytes,
        initialization_seconds=initialization_seconds,
        runtime_seconds=time.perf_counter()-started)
    return a, b, diagnostic
