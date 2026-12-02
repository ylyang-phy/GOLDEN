"""Experimental two-site LPDO compression with a joint auxiliary gauge.

Each canonical two-site center is treated as a purification T[row, auxiliary],
where row includes its two physical legs and its exterior spatial bonds.
We optimize another purification B with bounded spatial and local Kraus
dimensions using the local Bures objective

    ||T||_F**2 + ||B||_F**2 - 2 ||T.conj().T @ B||_*.

Alternating a rectangular polar factor with a spatial rank-D SVD updates the
two Kraus legs and the intervening spatial bond together. This differs from
product-projector HOOI: an auxiliary gauge may entangle adjacent Kraus legs
and redistribute their dimensions. Outside tensors are isometries, so the
local fidelity gives a valid lower bound on full-state fidelity. No full-chain
density matrix or purification is formed.

This first implementation deliberately uses dense *two-site* centers and a
workspace guard. For exterior bonds D and old local Kraus dimension Q, the
center has O(d**2 D**2 Q**2) entries. Polar factors have at most
min(d**2 D**2, Q**2) by K**2 entries. This is polynomial in the bond dimensions,
but can be expensive at production caps; the guard is not a memory guarantee
for arbitrary BLAS/LAPACK implementations.
"""

from __future__ import annotations

import math
import time

import torch

from .gpu_lpdo import (
    _retained_rank_torch, _right_canonicalize_torch, _svd_torch_robust,
    lpdo_norm_squared_torch, validate_torch_lpdo,
)


def _spatial_split(matrix, shape, q1, q2, maximum, cutoff, direction):
    """Project a pair purification to spatial rank D and return its cores."""
    left, d1, d2, right = shape
    grouped = (matrix.reshape(left, d1, d2, right, q1, q2)
               .permute(0, 1, 4, 2, 3, 5)
               .reshape(left * d1 * q1, d2 * right * q2))
    u, s, vh = _svd_torch_robust(grouped)
    rank = _retained_rank_torch(s, max_bond=maximum, relative_cutoff=cutoff)
    weight = float(s.square().sum().item())
    tail = float(s[rank:].square().sum().item()) / max(weight, 1e-300)
    u, s, vh = u[:, :rank], s[:rank], vh[:rank]
    reconstructed = ((u * s) @ vh).reshape(left, d1, q1, d2, right, q2)
    reconstructed = (reconstructed.permute(0, 1, 3, 4, 2, 5)
                     .reshape(left * d1 * d2 * right, q1 * q2))
    if direction == "right":
        first = u
        second = s[:, None] * vh
    else:
        first = u * s
        second = vh
    first = first.reshape(left, d1, q1, rank).permute(0, 3, 1, 2).contiguous()
    second = second.reshape(rank, d2, right, q2).permute(0, 2, 1, 3).contiguous()
    return reconstructed, first, second, tail


def _polar_and_metrics(target, candidate, norm_target):
    cross = target.mH @ candidate
    u, s, vh = _svd_torch_robust(cross)
    polar = u @ vh
    overlap = float(s.sum().item())
    norm_candidate = float(candidate.abs().square().sum().item())
    cost = max(0., norm_target + norm_candidate - 2. * overlap)
    fidelity = min(1., max(0., overlap**2 / max(norm_target * norm_candidate, 1e-300)))
    return polar, cost, fidelity, norm_candidate


def _dimension_candidates(rank, cap, shape, direction):
    """Allow auxiliary dimensions to move across the spatial cut."""
    retained = min(rank, cap * cap)
    narrow = max(1, math.ceil(retained / cap))
    wide = max(1, math.ceil(retained / narrow))
    balanced = max(narrow, min(cap, math.ceil(math.sqrt(retained))))
    other = math.ceil(retained / balanced)
    preferred = (narrow, wide) if direction == "right" else (wide, narrow)
    proposed = [preferred, preferred[::-1], (balanced, other), (other, balanced)]
    left, d1, d2, right = shape
    # A local square-root purification has a natural spatial factorization.
    # At an L=3 boundary with exterior D=4, these dimensions are (2,8)/(8,2).
    proposed.append((left * d1, d2 * right))
    return list(dict.fromkeys(pair for pair in proposed
                              if min(pair) >= 1 and max(pair) <= cap))


def _optimize_seed(target, initial, shape, q1, q2, max_spatial, cutoff,
                   direction, iterations, tolerance, norm_target, stop_on_exact):
    candidate, first, second, tail = _spatial_split(
        initial, shape, q1, q2, max_spatial, cutoff, direction)
    polar, cost, fidelity, norm_candidate = _polar_and_metrics(target, candidate, norm_target)
    history = [cost]
    accepted_iterations = 0
    exact_tolerance = 8 * torch.finfo(target.real.dtype).eps
    exact_stop = (stop_on_exact and cost <= exact_tolerance * norm_target
                  and fidelity >= 1. - exact_tolerance)
    for _ in range(iterations):
        if exact_stop:
            break
        proposed, a, b, proposed_tail = _spatial_split(
            target @ polar, shape, q1, q2, max_spatial, cutoff, direction)
        q, new_cost, new_fidelity, new_norm = _polar_and_metrics(target, proposed, norm_target)
        slack = 128 * torch.finfo(target.real.dtype).eps * max(norm_target, 1.)
        if new_cost > cost + slack:
            break
        gain = cost - new_cost
        candidate, first, second = proposed, a, b
        polar, cost, fidelity, norm_candidate = q, new_cost, new_fidelity, new_norm
        tail = proposed_tail
        accepted_iterations += 1
        history.append(cost)
        exact_stop = (stop_on_exact and cost <= exact_tolerance * norm_target
                      and fidelity >= 1. - exact_tolerance)
        if gain <= tolerance * max(norm_target, 1e-300):
            break
    return dict(candidate=candidate, first=first, second=second, cost=cost,
                fidelity=fidelity, norm=norm_candidate, spatial_tail=tail,
                objective_history=history, iterations=accepted_iterations,
                exact_stop=bool(exact_stop))


def _compress_pair(first, second, *, max_spatial, max_kraus, cutoff,
                   iterations, tolerance, direction, max_workspace_bytes,
                   stop_on_exact):
    started = time.perf_counter()
    left, _, d1, old_q1 = map(int, first.shape)
    _, right, d2, old_q2 = map(int, second.shape)
    shape = (left, d1, d2, right)
    rows = math.prod(shape)
    old_auxiliary = old_q1 * old_q2
    smaller = min(rows, old_auxiliary)
    # Conservative array estimate; vendor SVD internals can allocate extra.
    estimated_bytes = first.element_size() * (
        6 * rows * old_auxiliary + 8 * smaller * smaller
        + 6 * rows * max_kraus**2 + 6 * smaller * max_kraus**2)
    if estimated_bytes > max_workspace_bytes:
        raise MemoryError(
            f"Two-site Kraus workspace estimate {estimated_bytes} bytes exceeds "
            f"guard {max_workspace_bytes}; exterior bonds {(left, right)}, "
            f"input Kraus dimensions {(old_q1, old_q2)}.")
    target = torch.einsum("lmpa,mrtb->lptrab", first, second).reshape(rows, old_auxiliary)
    norm_target = float(target.abs().square().sum().item())
    if not math.isfinite(norm_target) or norm_target <= 0.:
        raise FloatingPointError("Nonpositive two-site input norm")
    u, singular, _ = _svd_torch_robust(target)
    required = _retained_rank_torch(singular, max_bond=singular.numel(), relative_cutoff=cutoff)
    # Removing only numerical null columns is a joint auxiliary gauge change,
    # not the hard local Kraus truncation this routine is intended to replace.
    numerical_threshold = 32 * torch.finfo(singular.dtype).eps * float(singular[0])
    numerical_rank = max(1, int((singular > numerical_threshold).sum().item()))
    u, singular = u[:, :numerical_rank], singular[:numerical_rank]
    target = (u * singular).contiguous()
    numerical_tail = max(0., 1. - float(singular.square().sum().item()) / norm_target)
    best = None
    candidates = _dimension_candidates(required, max_kraus, shape, direction)
    minimum_auxiliary_product = min(q1 * q2 for q1, q2 in candidates)
    evaluated = []
    candidate_search_stopped_exactly = False
    for q1, q2 in candidates:
        columns = q1 * q2
        initial = torch.zeros((rows, columns), dtype=target.dtype, device=target.device)
        copied = min(columns, numerical_rank)
        initial[:, :copied] = target[:, :copied]
        seeds = [("joint_svd", initial)]
        if q1 == left * d1 and q2 == d2 * right:
            seeds.append(("local_square_root", (u * singular) @ u.mH))
        for seed_name, seed in seeds:
            result = _optimize_seed(
                target, seed, shape, q1, q2, max_spatial, cutoff, direction,
                iterations, tolerance, norm_target, stop_on_exact)
            result.update(q1=q1, q2=q2, seed=seed_name)
            evaluated.append(dict(output_kraus=[q1, q2], seed=seed_name,
                                  fidelity_lower_bound=result["fidelity"],
                                  final_cost=result["cost"], iterations=result["iterations"],
                                  exact_stop=result["exact_stop"]))
            # Prefer a smaller purification when fidelity agrees to roundoff.
            tie = 256 * torch.finfo(target.real.dtype).eps
            if (best is None or result["fidelity"] > best["fidelity"] + tie
                    or (abs(result["fidelity"] - best["fidelity"]) <= tie
                        and q1 * q2 < best["q1"] * best["q2"])):
                best = result
            # Fidelity cannot exceed one. Skip other seeds/dimensions only
            # after reaching it to strict roundoff AND the least auxiliary
            # storage among every proposed dimension arrangement.
            if (result["exact_stop"] and q1 * q2 == minimum_auxiliary_product):
                # The ordinary roundoff tie-break above can prefer an earlier
                # nearly exact candidate. Return the candidate that actually
                # satisfied this stricter stopping certificate.
                best = result
                candidate_search_stopped_exactly = True
                break
        if candidate_search_stopped_exactly:
            break
    if best is None or best["norm"] <= 0. or not math.isfinite(best["norm"]):
        raise FloatingPointError("Two-site optimization produced no positive-norm candidate")
    # Restore the input norm without disturbing the outward isometry.
    scale = math.sqrt(norm_target / best["norm"])
    a, b = best["first"], best["second"]
    if direction == "right":
        b = b * scale
    else:
        a = a * scale
    fidelity = best["fidelity"]
    diagnostic = dict(
        direction=direction, input_kraus=[old_q1, old_q2],
        output_kraus=[best["q1"], best["q2"]],
        input_spatial=int(first.shape[1]), output_spatial=int(a.shape[1]),
        exterior_spatial=[left, right], joint_auxiliary_required_rank=required,
        joint_auxiliary_numerical_rank=numerical_rank,
        numerical_joint_tail=numerical_tail,
        fidelity_lower_bound=fidelity,
        trace_distance_upper_bound=math.sqrt(max(0., 1. - fidelity)),
        relative_bures_cost=best["cost"] / norm_target,
        retained_norm_fraction=best["norm"] / norm_target,
        spatial_relative_discarded_weight=best["spatial_tail"],
        objective_history=[v / norm_target for v in best["objective_history"]],
        iterations=best["iterations"], seed=best["seed"], candidates=evaluated,
        candidate_search_stopped_exactly=candidate_search_stopped_exactly,
        minimum_candidate_auxiliary_product=minimum_auxiliary_product,
        estimated_workspace_bytes=estimated_bytes,
        runtime_seconds=time.perf_counter() - started)
    return a.contiguous(), b.contiguous(), diagnostic


@torch.no_grad()
def compress_two_site_kraus(cores, *, max_spatial, max_kraus,
                            relative_cutoff=1e-6, sweeps=2,
                            local_iterations=10, tolerance=1e-10,
                            max_workspace_bytes=512 * 1024**2,
                            stop_on_exact=True, optimizer="polar_svd",
                            direct_gradient_tolerance=1e-8):
    """Joint auxiliary/spatial compression by canonical bidirectional sweeps.

    ``sweeps`` counts complete left-to-right plus right-to-left passes. Each
    update fits the current two-site reduced purification; successive passes
    are local gauge/compression sweeps, not a global fixed-target optimizer.
    The returned trace-distance bound sums local fidelity bounds by the
    triangle inequality. Local objective histories are monotone up to floating
    point slack. All decisions are deterministic, with no dense-chain fallback.
    Set ``stop_on_exact=False`` to disable the roundoff-precision early exit
    and reproduce the exhaustive candidate/iteration path.
    ``optimizer='direct'`` instead fixes both Kraus legs to max_kraus and
    optimizes tensor entries using analytic-gradient L-BFGS with line search.
    For this method relative_cutoff is not used in the pair fit.
    ``optimizer='isometry'`` fixes both Kraus legs and alternates an explicit
    Kraus isometry with an exact spatial rank-D tensor update, without a
    dimension-allocation search or target truncation.
    """
    validate_torch_lpdo(cores)
    if len(cores) < 2:
        raise ValueError("Two-site compression requires at least two sites")
    for name, value in (("max_spatial", max_spatial), ("max_kraus", max_kraus),
                        ("sweeps", sweeps), ("max_workspace_bytes", max_workspace_bytes)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(local_iterations, bool) or not isinstance(local_iterations, int) or local_iterations < 0:
        raise ValueError("local_iterations must be a nonnegative integer")
    if not math.isfinite(relative_cutoff) or relative_cutoff < 0. or relative_cutoff >= 1.:
        raise ValueError("relative_cutoff must lie in [0,1)")
    if not math.isfinite(tolerance) or tolerance < 0.:
        raise ValueError("tolerance must be finite and nonnegative")
    if not isinstance(stop_on_exact, bool):
        raise ValueError("stop_on_exact must be boolean")
    if optimizer not in ("polar_svd", "direct", "isometry"):
        raise ValueError("optimizer must be 'polar_svd', 'direct', or 'isometry'")
    if not math.isfinite(direct_gradient_tolerance) or direct_gradient_tolerance < 0.:
        raise ValueError("direct_gradient_tolerance must be finite and nonnegative")
    pair_optimizer, extra = _compress_pair, {}
    if optimizer == "direct":
        from .direct_two_site_kraus import _compress_pair_direct
        pair_optimizer = _compress_pair_direct
        extra = dict(gradient_tolerance=direct_gradient_tolerance)
    elif optimizer == "isometry":
        from .isometry_two_site_kraus import _compress_pair_isometry
        pair_optimizer = _compress_pair_isometry
    started = time.perf_counter()
    norm_input = lpdo_norm_squared_torch(cores)
    if norm_input <= 0. or not math.isfinite(norm_input):
        raise FloatingPointError("Nonpositive LPDO input norm")
    work = _right_canonicalize_torch(cores)
    work[0] = work[0] / math.sqrt(norm_input)
    events = []
    for sweep in range(sweeps):
        for direction, bonds in (("right", range(len(work) - 1)),
                                 ("left", range(len(work) - 2, -1, -1))):
            for site in bonds:
                a, b, diagnostic = pair_optimizer(
                    work[site], work[site + 1], max_spatial=max_spatial,
                    max_kraus=max_kraus, cutoff=relative_cutoff,
                    iterations=local_iterations, tolerance=tolerance,
                    direction=direction, max_workspace_bytes=max_workspace_bytes,
                    stop_on_exact=stop_on_exact, **extra)
                work[site], work[site + 1] = a, b
                diagnostic.update(sweep=sweep, bond=site)
                events.append(diagnostic)
    validate_torch_lpdo(work)
    norm_final = lpdo_norm_squared_torch(work)
    if not math.isfinite(norm_final) or norm_final <= 0.:
        raise FloatingPointError("Nonpositive LPDO norm after joint compression")
    work[0] = work[0] / math.sqrt(norm_final)
    bound = min(1., sum(event["trace_distance_upper_bound"] for event in events))
    return work, dict(
        method={"polar_svd": "two_site_joint_auxiliary_bures",
                "direct": "two_site_fixed_dimension_direct_bures",
                "isometry": "two_site_fixed_dimension_alternating_isometry"}[optimizer],
        requested_sweeps=sweeps,
        completed_sweeps=sweeps, local_iterations=local_iterations,
        stop_on_exact=stop_on_exact,
        input_norm_squared=norm_input, norm_before_final_normalization=norm_final,
        max_spatial=max(int(a.shape[1]) for a in work),
        max_kraus=max(int(a.shape[3]) for a in work),
        trace_distance_upper_bound=bound,
        maximum_local_trace_distance_bound=max(event["trace_distance_upper_bound"] for event in events),
        estimated_peak_workspace_bytes=max(event["estimated_workspace_bytes"] for event in events),
        runtime_seconds=time.perf_counter() - started, pairs=events)
