"""Fixed-target MPU compression by polar gate passes and capped two-site ALS.

Each gate update exactly minimizes the full-chain purification objective with
the other factors fixed. Candidate updates use the same objective and fixed
spatial/Kraus caps. No derivative, line search, stationary inner solve, or
complete-capacity projection is required. Stationarity is only a diagnostic.
"""
from __future__ import annotations

import copy
import math
from numbers import Integral
import time

import torch

from .fixed_target_isometry_tn import (
    _validate_warm_circuit, compile_circuit, cost, gate_pass, norm_squared,
    overlap, single_site_svd_initialization,
)
from .global_mpu_variational_als import (
    candidate_stationarity, candidate_two_site_sweep,
)
from .mpu_layout import brickwall_bonds, brickwall_layers, outside_in_bonds


def _swap_brickwall_rows(circuit):
    """Swap the two circuit rows, preserving each gate's bond and matrix.

    This changes the represented map. It is an exploratory proposal, not a
    gauge transformation and not a reversal of the gate-update traversal.
    """
    layers = brickwall_layers(len(circuit.dimensions))
    if len(layers) != 2 or circuit.base_alignment is not None:
        raise ValueError('Row alternation requires one complete two-row brickwall period')
    forward = [bond for layer in layers for bond in layer]
    reverse = [bond for layer in reversed(layers) for bond in layer]
    if circuit.bonds not in (forward, reverse):
        raise ValueError('Row alternation requires one complete two-row brickwall period')
    changed = copy.deepcopy(circuit)
    changed.bonds = reverse if circuit.bonds == forward else forward
    changed.gates = [circuit.gates[circuit.bonds.index(bond)].clone()
                     for bond in changed.bonds]
    return changed


def _validate_source(source):
    if not source:
        raise ValueError('A nonempty complex128 source is required')
    device = source[0].device
    if any(a.dtype != torch.complex128 for a in source):
        raise ValueError('A nonempty complex128 source is required')
    if any(a.ndim != 4 or min(a.shape) < 1 or a.device != device for a in source):
        raise ValueError('Source cores must have positive rank-four shapes on one device')
    if source[0].shape[0] != 1 or source[-1].shape[1] != 1:
        raise ValueError('Source open-boundary bonds must equal one')
    if any(a.shape[1] != b.shape[0] for a, b in zip(source, source[1:])):
        raise ValueError('Source neighboring spatial bonds must match')
    if any(not bool(torch.isfinite(a).all()) for a in source):
        raise ValueError('Source cores must be finite')


@torch.no_grad()
def fit_alternating_polar(source, *, max_spatial=16, max_kraus=2, depth=1,
                          sweeps=200, als_sweeps=1, max_evaluations=600,
                          tolerance=1e-6, inner_tolerance=1e-8, initial=None,
                          initial_circuit=None, seed=2718, active_bonds=None,
                          max_auxiliary_bond=64,
                          max_workspace_bytes=32*1024**3, progress=None,
                          svd_driver=None, alternate_circuit_rows=False,
                          circuit_row_swap_interval=1, stationarity_policy='every_sweep',
                          plateau_window=5, plateau_relative_tolerance=1e-3):
    """Return normalized candidate, fixed-embedding circuit, and diagnostics.

    A cycle consists of one full polar gate pass followed by ``als_sweeps``
    bidirectional two-site ALS sweeps. Gate passes alternate forward/reverse
    through the circuit's fixed gate list. Every ALS sweep warm-starts the
    current candidate; its one-core stationarity residual never gates the
    next update. The consistent single-site SVD initialization projects only
    a copy of the immutable source and fixes the embeddings throughout.

    ``max_evaluations`` counts the initial global loss and one loss after
    every gate pass and every ALS sweep. It is a hard budget: a stage is not
    started without an available evaluation. The best *paired* candidate and
    circuit from all measured stages is retained, including an intermediate
    gate stage when the budget ends or a subsequent numerical update fails.
    Source norm, candidate norm, overlap, and stationarity diagnostics are
    not objective evaluations. Raw candidate normalization is preserved
    during the solve and recorded before normalizing only the returned LPDO.

    ``stationarity_policy='final'`` measures this diagnostic only for the
    returned best pair. It leaves all updates, loss checks, and stopping
    decisions unchanged; unmeasured intermediate diagnostics are None.

    After every complete cycle, stop if the best paired loss has improved
    by less than ``plateau_relative_tolerance`` relative to its value
    ``plateau_window`` cycles earlier. Initialization is cycle zero. Thus
    the default checks a total relative improvement below 1e-4 over five
    cycles, not a per-cycle average. This uses existing loss evaluations.
    Set ``plateau_relative_tolerance=None`` to disable this criterion.
    A plateau is recorded separately from achieving the absolute target;
    ``converged`` continues to mean that the target tolerance was reached.

    A supplied candidate must match the seed's dimensions, dtype and device;
    a supplied circuit must match its layout and have isometric factors.
    Both are copied. With only ``initial_circuit``, the SVD seed candidate is
    still used; it is a valid starting pair, but need not be that circuit's
    best fixed-circuit candidate. Explicit ``active_bonds`` overrides the
    default brick-wall circuit product, including an empty list. Each depth
    period applies disjoint even bonds, then disjoint odd bonds.

    Experimental ``alternate_circuit_rows=True`` swaps the two physical MPU
    rows every ``circuit_row_swap_interval`` cycles, while retaining the usual alternating update
    traversal. It requires one complete two-row period. The working loss may
    increase at a swap; subsequent polar/ALS steps still obey their descent
    guards. The globally best paired LPDO and circuit is retained for output.
    Every swap invalidates auxiliary caches and consumes one extra objective
    evaluation: 100 complete cycles need 300 evaluations for interval 1,
    or 250 for interval 2, instead of 201 with a fixed circuit product.
    """
    _validate_source(source)
    if stationarity_policy not in ('every_sweep', 'final'):
        raise ValueError('Stationarity policy must be every_sweep or final')
    if not isinstance(alternate_circuit_rows, bool):
        raise ValueError('alternate_circuit_rows must be boolean')
    if (not isinstance(circuit_row_swap_interval, Integral)
            or isinstance(circuit_row_swap_interval, bool) or circuit_row_swap_interval < 1):
        raise ValueError('circuit_row_swap_interval must be a positive integer')
    if svd_driver not in (None, 'gesvd', 'gesvdj'):
        raise ValueError('Only exact SVD drivers gesvd/gesvdj are supported')
    positive = dict(max_spatial=max_spatial, max_kraus=max_kraus, depth=depth,
                    als_sweeps=als_sweeps, max_evaluations=max_evaluations,
                    max_auxiliary_bond=max_auxiliary_bond,
                    max_workspace_bytes=max_workspace_bytes)
    if any(not isinstance(v, Integral) or isinstance(v, bool) or v < 1
           for v in positive.values()):
        raise ValueError('Positive integer caps, depth, ALS sweeps and evaluation budget are required')
    if not isinstance(sweeps, Integral) or isinstance(sweeps, bool) or sweeps < 0:
        raise ValueError('A nonnegative integer sweep count is required')
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('The target tolerance must be finite and nonnegative')
    if not math.isfinite(inner_tolerance) or inner_tolerance <= 0:
        raise ValueError('The diagnostic stationarity tolerance must be finite and positive')
    if (not isinstance(plateau_window, Integral) or isinstance(plateau_window, bool)
            or plateau_window < 1):
        raise ValueError('The plateau window must be a positive integer')
    if plateau_relative_tolerance is not None and (
            not math.isfinite(plateau_relative_tolerance) or plateau_relative_tolerance < 0):
        raise ValueError('The plateau relative tolerance must be finite and nonnegative, or None')
    started = time.perf_counter()
    target = [torch.nn.functional.pad(a.detach().clone(),
              (0, max(0, max_kraus-a.shape[-1]))) for a in source]
    target_norm = float(norm_squared(target))
    if not math.isfinite(target_norm) or target_norm <= 0:
        raise ValueError('Source norm must be finite and positive')
    selected = brickwall_bonds(len(target)) if active_bonds is None else list(active_bonds)
    candidate, circuit = single_site_svd_initialization(target, max_spatial,
        max_kraus, depth, seed, active_bonds=selected)
    if initial is not None:
        if len(initial) != len(candidate) or any(
                a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                for a, b in zip(initial, candidate)):
            raise ValueError('Initial candidate shapes, dtype, and device must match the seed')
        if any(not bool(torch.isfinite(a).all()) for a in initial):
            raise ValueError('Initial candidate must be finite')
        candidate = [a.detach().clone() for a in initial]
    if initial_circuit is not None:
        _validate_warm_circuit(initial_circuit, circuit)
        circuit = copy.deepcopy(initial_circuit)
    if alternate_circuit_rows:
        # Validate the topology before starting optimization or progress writes.
        _swap_brickwall_rows(circuit)
    options = dict(max_auxiliary_bond=max_auxiliary_bond,
                   max_workspace_bytes=max_workspace_bytes)
    alignment, removed = compile_circuit(circuit, **options)
    maximum_auxiliary = max(a.shape[1] for a in alignment)
    maximum_removed = removed
    bond_caps = [b.shape[1] for b in candidate[:-1]]
    evaluations = polar_passes = polar_updates = completed_sweeps = 0
    candidate_sweeps = pair_updates = stationarity_checks = 0
    stationarity_seconds = inner_seconds = gate_seconds = 0.
    maximum_discarded_pair_weight = summed_discarded_pair_weight = 0.
    records, best_history, history, inner_records = [], [], [], []
    best = None
    failure = None
    row_swaps = 0

    def diagnose(fitted, auxiliary):
        nonlocal stationarity_checks, stationarity_seconds
        before = time.perf_counter()
        value = candidate_stationarity(target, fitted, auxiliary,
            source_norm_squared=target_norm, max_workspace_bytes=max_workspace_bytes)
        stationarity_checks += 1
        stationarity_seconds += time.perf_counter()-before
        return value

    def evaluate(fitted, trial, auxiliary, *, stage, cycle, direction=None,
                 previous=None, stationarity=None, elapsed=0., updates=0):
        nonlocal evaluations, best
        if evaluations >= max_evaluations:
            raise AssertionError('An optimization stage exceeded the objective budget')
        raw = cost(target, fitted, auxiliary)
        evaluations += 1
        if not math.isfinite(raw):
            raise FloatingPointError('Non-finite alternating polar objective')
        slack = 1e-10*target_norm
        if raw < -slack:
            raise FloatingPointError('Alternating polar objective is significantly negative')
        # Only negative numerical roundoff is clipped; the measured value is
        # retained in each record for direct objective consistency checks.
        value = max(0., raw)
        accepted = previous is None or value <= previous+slack
        improved = accepted and (best is None or value < best['value'])
        if improved:
            best = dict(value=value, candidate=[a.clone() for a in fitted],
                        circuit=copy.deepcopy(trial), alignment=[a.clone() for a in auxiliary],
                        stationarity=stationarity, evaluation=evaluations, stage=stage)
            history.append(value)
        row = dict(evaluation=evaluations, cycle=cycle, outer_round=cycle,
                   stage=stage, direction=direction, loss=value, unclipped_cost=raw,
                   relative_cost=value/target_norm,
                   best_relative_cost=best['value']/target_norm,
                   accepted=accepted, improved=improved,
                   seconds=time.perf_counter()-started, stage_seconds=elapsed,
                   stage_updates=updates, inner_stationarity_norm=stationarity,
                   inner_stationary=None if stationarity is None else stationarity <= inner_tolerance,
                   circuit_bonds=list(trial.bonds),
                   exploratory=(stage == 'circuit_row_swap'))
        records.append(row)
        if improved:
            best_history.append(dict(row))
        if progress is not None:
            progress(dict(row))
        if not accepted:
            raise FloatingPointError(f'{stage} increased the global objective beyond roundoff')
        return value

    stationarity = diagnose(candidate, alignment) if stationarity_policy == 'every_sweep' else None
    value = evaluate(candidate, circuit, alignment, stage='initial', cycle=0,
                     stationarity=stationarity)
    initial_cost = value
    cycle_best_losses = [best['value']]
    plateau_checks = []
    stop_reason = 'sweep_limit'
    cache = None
    for cycle in range(1, sweeps+1):
        if value <= tolerance*target_norm:
            stop_reason = 'target_tolerance'
            break
        if evaluations >= max_evaluations:
            stop_reason = 'evaluation_budget'
            break
        direction = 'forward' if cycle % 2 else 'reverse'
        try:
            if (alternate_circuit_rows and cycle > 1
                    and (cycle-1) % circuit_row_swap_interval == 0):
                # A row swap can raise the working objective. Keep the best
                # pair intact while exploring, and rebuild all environments.
                # Do not consume the last evaluation merely rearranging gates.
                if max_evaluations-evaluations < 2+als_sweeps:
                    stop_reason = 'evaluation_budget'
                    break
                circuit = _swap_brickwall_rows(circuit)
                alignment, removed = compile_circuit(circuit, **options)
                cache = None
                maximum_removed = max(maximum_removed, removed)
                maximum_auxiliary = max(maximum_auxiliary, max(a.shape[1] for a in alignment))
                row_swaps += 1
                value = evaluate(candidate, circuit, alignment,
                    stage='circuit_row_swap', cycle=cycle, direction='swap_rows')
                if value <= tolerance*target_norm:
                    stop_reason = 'target_tolerance'
                    break
            if circuit.gates:
                # Isolate the last accepted pair from partial in-place gate
                # mutations when a later polar update fails numerically.
                trial = copy.deepcopy(circuit)
                stage_started = time.perf_counter()
                events, auxiliary, next_cache, removed = gate_pass(target, candidate,
                    trial, forward=direction == 'forward', fixed_cache=cache,
                    return_cache=True, **options)
                elapsed = time.perf_counter()-stage_started
                gate_seconds += elapsed
                polar_passes += 1
                polar_updates += len(events)
                maximum_auxiliary = max(maximum_auxiliary, max(a.shape[1] for a in auxiliary))
                maximum_removed = max(maximum_removed, removed)
                value = evaluate(candidate, trial, auxiliary, stage='polar_gate_pass',
                    cycle=cycle, direction=direction, previous=value,
                    elapsed=elapsed, updates=len(events))
                circuit, alignment, cache = trial, auxiliary, next_cache
                if value <= tolerance*target_norm:
                    stop_reason = 'target_tolerance'
                    break
            for sweep in range(1, als_sweeps+1):
                if evaluations >= max_evaluations:
                    stop_reason = 'evaluation_budget'
                    break
                stage_started = time.perf_counter()
                fitted, events = candidate_two_site_sweep(target, candidate, alignment,
                    max_workspace_bytes=max_workspace_bytes, bond_caps=bond_caps,
                    svd_driver=svd_driver)
                elapsed = time.perf_counter()-stage_started
                inner_seconds += elapsed
                candidate_sweeps += 1
                pairs = [e for e in events if e['block'] == 'candidate_pair']
                pair_updates += len(pairs)
                discarded = [e['discarded_pair_weight'] for e in pairs]
                maximum_discarded_pair_weight = max(maximum_discarded_pair_weight,
                                                      max(discarded, default=0.))
                summed_discarded_pair_weight += sum(discarded)
                stationarity = diagnose(fitted, alignment) if stationarity_policy == 'every_sweep' else None
                value = evaluate(fitted, circuit, alignment, stage='candidate_als',
                    cycle=cycle, direction='bidirectional', previous=value,
                    stationarity=stationarity, elapsed=elapsed, updates=len(pairs))
                inner_records.append(dict(evaluation=evaluations, outer_round=cycle,
                    sweep=sweep, sweeps=1, pair_updates=len(pairs),
                    stationarity_checks=int(stationarity is not None), stationarity_norm=stationarity,
                    stationary=None if stationarity is None else stationarity <= inner_tolerance,
                    update_sites=2, runtime_seconds=elapsed,
                    loss=value, relative_cost=value/target_norm,
                    spatial_caps=list(bond_caps), sweep_method='two_site_capped_svd'))
                candidate = fitted
                if sweep == als_sweeps:
                    completed_sweeps += 1
                    cycle_best_losses.append(best['value'])
                if value <= tolerance*target_norm:
                    stop_reason = 'target_tolerance'
                    break
            else:
                # Only complete cycles enter the window: multiple ALS sweeps
                # and gate-stage evaluations do not count as extra cycles.
                if plateau_relative_tolerance is not None and cycle >= plateau_window:
                    earlier = cycle_best_losses[-plateau_window-1]
                    improvement = ((earlier-best['value'])/earlier if earlier > 0. else 0.)
                    reached = improvement < plateau_relative_tolerance
                    plateau_checks.append(dict(cycle=cycle, start_cycle=cycle-plateau_window,
                        start_relative_cost=earlier/target_norm,
                        end_relative_cost=best['value']/target_norm,
                        relative_improvement=improvement, reached=reached))
                    if reached:
                        stop_reason = 'relative_plateau'
            if stop_reason in ('target_tolerance', 'evaluation_budget', 'relative_plateau'):
                break
        except (FloatingPointError, torch.linalg.LinAlgError) as error:
            stop_reason = 'numerical_failure'
            failure = str(error)
            break
    if best['value'] <= tolerance*target_norm:
        stop_reason = 'target_tolerance'
    elif evaluations >= max_evaluations and stop_reason != 'relative_plateau':
        stop_reason = 'evaluation_budget' if failure is None else stop_reason
    candidate = [a.clone() for a in best['candidate']]
    circuit, alignment = best['circuit'], best['alignment']
    stationarity = best['stationarity']
    if stationarity is None:
        stationarity = diagnose(candidate, alignment)
    candidate_norm = float(norm_squared(candidate))
    if not math.isfinite(candidate_norm) or candidate_norm <= 0:
        raise FloatingPointError('Optimized candidate has invalid norm')
    raw_overlap = float(overlap(target, candidate, alignment).real)
    candidate[0] /= math.sqrt(candidate_norm)
    normalized_residual = max(0., 2-2*raw_overlap/math.sqrt(target_norm*candidate_norm))
    defect = max((float(torch.linalg.matrix_norm(g.mH@g-torch.eye(g.shape[1],
        dtype=g.dtype, device=g.device))) for g in circuit.gates+circuit.embeddings), default=0.)
    info = dict(method='alternating_polar_two_site_als_exact_mpu', optimizer='polar',
        candidate_svd_driver=svd_driver,
        mode='alternating_polar', initial_guess='single_site_svd',
        gradient_backend='none', chart_preconditioner='none',
        initial_unprojected_cost=initial_cost, initial_cost=initial_cost,
        final_cost=best['value'], relative_cost=best['value']/target_norm,
        target_norm_squared=target_norm, candidate_norm_squared_before_normalization=candidate_norm,
        unnormalized_overlap_real=raw_overlap,
        converged=best['value'] <= tolerance*target_norm,
        stop_reason=stop_reason, numerical_failure=failure,
        plateau_reached=stop_reason == 'relative_plateau',
        plateau_window=plateau_window, plateau_relative_tolerance=plateau_relative_tolerance,
        plateau_relative_improvement=(plateau_checks[-1]['relative_improvement']
                                      if plateau_checks else None),
        plateau_checks=plateau_checks,
        cycle_best_relative_costs=[v/target_norm for v in cycle_best_losses],
        objective_evaluations=evaluations, optimizer_iterations=0,
        gradient_evaluations=0, total_gradient_evaluations=0,
        preconditioner_gradient_evaluations=0,
        global_steps=polar_passes, polar_passes=polar_passes,
        polar_gate_passes=polar_passes, polar_gate_updates=polar_updates,
        polar_sweep_limit=sweeps, polar_als_sweeps=als_sweeps,
        outer_rounds_completed=completed_sweeps, full_capacity_center_refits=0,
        inner_sweeps=als_sweeps, inner_tolerance=inner_tolerance, inner_update_sites=2,
        inner_candidate_sweeps=candidate_sweeps, candidate_sweeps=candidate_sweeps,
        inner_pair_updates=pair_updates, inner_stationarity_checks=stationarity_checks,
        stationarity_policy=stationarity_policy,
        inner_evaluation_records=inner_records,
        maximum_discarded_pair_weight=maximum_discarded_pair_weight,
        summed_discarded_pair_weight=summed_discarded_pair_weight,
        returned_candidate_inner_stationarity_norm=stationarity,
        returned_candidate_inner_stationary=stationarity <= inner_tolerance,
        inner_stationarity_applies_to='Unnormalized least-squares candidate before final output normalization',
        inner_stationarity_criterion='Maximum mixed-canonical center gradient norm 2||B_i-rhs_i||/sqrt(target norm squared), measured on the same physical candidate at every site; diagnostic only',
        envelope_gradient_status='Not applicable: exact local polar and two-site ALS updates use no envelope gradient',
        cost_history=history, evaluations=records, stage_records=records,
        monotone_best_history=best_history, returned_evaluation=best['evaluation'],
        returned_stage=best['stage'],
        counting_note='One objective evaluation at initialization, after each complete polar gate pass and each bidirectional ALS sweep, and after each optional circuit row swap. global_steps counts polar passes; optimizer_iterations and gradient_evaluations are zero. Stationarity scans are diagnostics, never stopping gates. The lowest measured paired candidate and circuit is returned.',
        maximum_auxiliary_bond=maximum_auxiliary,
        maximum_compilation_removed_weight=maximum_removed,
        maximum_factor_isometry_defect=defect,
        complete_candidate_capacity=None, exact_projection_by_complete_candidate_capacity=False,
        projection_norm_overlap_mismatch=abs(candidate_norm-raw_overlap)/target_norm,
        positive_projection_trace_distance_bound=None,
        normalized_purification_residual_squared=normalized_residual,
        trace_distance_upper_bound=math.sqrt(normalized_residual),
        fixed_target=True, dense_contractions=False, physical_rdm_windows=0,
        gate_support_sites=2, simultaneously_optimized_gates=0,
        update_scope='one full-chain polar gate update at a time, alternating with capped two-site candidate ALS',
        circuit_bonds=list(circuit.bonds), spatial_caps=list(bond_caps),
        default_order='brickwall' if active_bonds is None else 'explicit',
        gate_pass_seconds=gate_seconds, inner_fit_seconds=inner_seconds,
        alternate_circuit_rows=alternate_circuit_rows, circuit_row_swaps=row_swaps,
        circuit_row_swap_interval=circuit_row_swap_interval,
        row_swap_policy=('Swap actual rows between cycles; exploratory working state may worsen; return globally best pair'
                         if alternate_circuit_rows else 'Fixed circuit product'),
        stationarity_seconds=stationarity_seconds, runtime_seconds=time.perf_counter()-started,
        limitation='Nonconvex block-coordinate descent; target tolerance does not certify a global optimum. Whole-chain gate environments have quadratic chain-length overhead at fixed depth. Circuit topology does not enforce reflection symmetry of fitted parameters.')
    return candidate, circuit, info
