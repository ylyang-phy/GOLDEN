"""Fixed-K alternating two-site tensor and Kraus-isometry optimization.

For T[physical/exterior, old Kraus] and B[physical/exterior, K*K],
minimize ||T - B U^H||_F^2 subject to U^H U = I and spatial rank(B) <= D.
The isometry U embeds the candidate Kraus space into the target Kraus space.
Zero columns extend T only when needed to make this embedding possible.
The target is otherwise unchanged throughout each pair fit.

Each block step is exact: polar(T^H B) for U, then the best spatial rank-D
approximation of T U for B. Eliminating U gives the usual local Bures cost;
this is an alternative solver, not a different physical objective.
"""
from __future__ import annotations

import math
import time

import torch

from .gpu_lpdo import _svd_torch_robust
from .two_site_kraus import _spatial_split


def _align(target, candidate):
    """Return a column isometry and the stable, explicit residual norm."""
    u, singular, vh = _svd_torch_robust(target.mH @ candidate)
    isometry = u @ vh
    residual = target - candidate @ isometry.mH
    cost = float(residual.abs().square().sum())
    norm = float(candidate.abs().square().sum())
    overlap = float(singular.sum())
    return isometry, cost, norm, overlap


@torch.no_grad()
def _compress_pair_isometry(first, second, *, max_spatial, max_kraus,
        cutoff, iterations, tolerance, direction, max_workspace_bytes,
        stop_on_exact):
    started = time.perf_counter()
    left, _, d1, old_q1 = map(int, first.shape)
    _, right, d2, old_q2 = map(int, second.shape)
    shape = (left, d1, d2, right)
    rows, columns = math.prod(shape), max_kraus**2
    old_columns = old_q1*old_q2
    padded_columns = max(old_columns, columns)
    spatial_rows, spatial_columns = left*d1*max_kraus, d2*right*max_kraus
    smaller = min(rows, padded_columns)
    estimated_bytes = first.element_size() * (
        8*rows*padded_columns + 8*padded_columns*columns
        + 8*rows*columns + 8*smaller**2
        + 4*min(spatial_rows, spatial_columns)**2)
    if estimated_bytes > max_workspace_bytes:
        raise MemoryError(f"Isometry two-site workspace estimate {estimated_bytes} bytes "
                          f"exceeds guard {max_workspace_bytes}")
    target = torch.einsum("lmpa,mrtb->lptrab", first, second).reshape(rows, old_columns)
    if padded_columns > old_columns:
        target = torch.nn.functional.pad(target, (0, padded_columns-old_columns))
    norm_target = float(target.abs().square().sum())
    if not math.isfinite(norm_target) or norm_target <= 0:
        raise FloatingPointError("Nonpositive two-site target norm")
    # SVD is used only to seed B and measure its unrestricted rank floor.
    # No target singular values or target Kraus columns are discarded.
    u, singular, _ = _svd_torch_robust(target)
    lower_bound = float(singular[columns:].square().sum())
    initial = target.new_zeros((rows, columns))
    copied = min(columns, singular.numel())
    initial[:, :copied] = u[:, :copied]*singular[:copied]
    candidate, a, b, tail = _spatial_split(
        initial, shape, max_kraus, max_kraus, max_spatial, 0., direction)
    isometry, cost, norm, overlap = _align(target, candidate)
    history, block_history = [cost/norm_target], []
    eps = torch.finfo(target.real.dtype).eps
    slack = 128*eps*norm_target
    accepted, converged, reason = 0, False, "iteration_limit"
    for _ in range(iterations):
        if stop_on_exact and cost <= 8*eps*norm_target:
            converged, reason = True, "roundoff_exact"
            break
        proposed, next_a, next_b, next_tail = _spatial_split(
            target @ isometry, shape, max_kraus, max_kraus, max_spatial, 0., direction)
        fixed_isometry_cost = float((target-proposed@isometry.mH).abs().square().sum())
        next_isometry, next_cost, next_norm, next_overlap = _align(target, proposed)
        if fixed_isometry_cost > cost+slack or next_cost > fixed_isometry_cost+slack:
            reason = "numerical_nonmonotonicity"
            break
        block_history.append(dict(before=cost/norm_target,
            after_tensor=fixed_isometry_cost/norm_target, after_isometry=next_cost/norm_target))
        gain = cost-next_cost
        candidate, a, b, tail = proposed, next_a, next_b, next_tail
        isometry, cost, norm, overlap = next_isometry, next_cost, next_norm, next_overlap
        history.append(cost/norm_target)
        accepted += 1
        if gain <= tolerance*norm_target:
            converged, reason = True, "alternating_cost_tolerance"
            break
    if stop_on_exact and cost <= 8*eps*norm_target:
        converged, reason = True, "roundoff_exact"
    if not math.isfinite(norm) or norm <= 0:
        raise FloatingPointError("Nonpositive fitted purification norm")
    fidelity = min(1., max(0., overlap**2/(norm_target*norm)))
    isometry_error = float(torch.linalg.matrix_norm(
        isometry.mH@isometry-torch.eye(columns, dtype=target.dtype, device=target.device)))
    # Restore the input trace while preserving the sweep's canonical direction.
    scale = math.sqrt(norm_target/norm)
    if direction == "right":
        b = b*scale
    else:
        a = a*scale
    diagnostic = dict(optimizer="alternating_kraus_isometry", direction=direction,
        input_kraus=[old_q1, old_q2], output_kraus=[max_kraus, max_kraus],
        input_spatial=int(first.shape[1]), output_spatial=int(a.shape[1]),
        exterior_spatial=[left, right], isometry_shape=list(isometry.shape),
        isometry_orthogonality_error=isometry_error,
        target_zero_columns=padded_columns-old_columns, target_truncated=False,
        seed="fixed_dimension_joint_svd", cutoff_used=False,
        relative_bures_cost=cost/norm_target, retained_norm_fraction=norm/norm_target,
        fidelity_lower_bound=fidelity,
        trace_distance_upper_bound=math.sqrt(max(0., 1.-fidelity)),
        spatial_constraint_inactive=max_spatial >= min(spatial_rows, spatial_columns),
        relative_rank_lower_bound=lower_bound/norm_target,
        relative_cost_gap_to_rank_lower_bound=(cost-lower_bound)/norm_target,
        final_spatial_discarded_weight=tail,
        iterations=accepted, converged=converged, stop_reason=reason,
        objective_history=history, block_objective_history=block_history,
        estimated_workspace_bytes=estimated_bytes,
        runtime_seconds=time.perf_counter()-started)
    return a.contiguous(), b.contiguous(), diagnostic
