"""Simultaneous global gate optimization of an exactly isometric circuit MPO.

The ansatz is the original FullKrausCircuit, U = G_m ... G_1 (tensor E_i).
Every G_j acts on two adjacent Kraus legs, but a global optimizer changes all
gates together. This is deliberately distinct from adjacent block descent.
Only the global purification objective is contracted; no physical density
matrix or full purification is formed by this module.

Full-capacity mode eliminates B exactly at each trial with one center ALS
refit. Alternating mode holds a spatially capped B fixed during each global
gate solve, then performs a candidate ALS sweep. The latter is not exact
variable projection. Variational-ALS mode refits a spatially capped B with
bounded two-site ALS at every trial (one-site remains an explicit control),
and supplies an approximate envelope
gradient only after mixed-canonical center stationarity passes its tolerance.
No complete-capacity inspection or exact center projection is used in that
mode. Prefix/suffix environments avoid differentiating SVDs,
but still require a whole-chain contraction per gate: at fixed depth and
auxiliary bonds this prototype has O(L**2) chain-length work per gradient.
"""
from __future__ import annotations

import copy
import math
import time
import torch

from .fixed_target_isometry_tn import (
    FullKrausCircuit, _advance_mpo, _circuit_base, _identity_mpo,
    _validate_warm_circuit, candidate_sweep, compile_circuit, cost,
    gate_environment, initialize_circuit, norm_squared, overlap,
    single_site_svd_initialization,
)
from .isometry_variable_projection import full_capacity_projection
from .local_trace_fit import _initial_candidate


def cayley_gate(coordinate, base, preconditioner=None):
    """An exact unitary chart; base is fixed and already unitary."""
    skew = (coordinate-coordinate.mH)/2
    if preconditioner is not None:
        basis, weights = preconditioner['basis'], preconditioner['weights']
        skew = basis @ (weights*(basis.mH @ skew @ basis)) @ basis.mH
    identity = torch.eye(base.shape[0], dtype=base.dtype, device=base.device)
    return torch.linalg.solve(identity-skew/2, identity+skew/2) @ base


@torch.no_grad()
def polar_chart_preconditioner(base, euclidean_gradient, *, ridge=1e-3):
    """Frozen block curvature scaling for the left-unitary Cayley chart.

    For F=-2 Re Tr(C†G), the fixed-B left-chart curvature uses
    H=Herm(C G†). Its positive part gives weights proportional to
    1/sqrt(h_i+h_j+ridge). An RMS normalization preserves the average chart
    scale. This is not the Hessian of the reduced variable-projection loss:
    it omits cross-gate couplings and the response of the optimal B.
    """
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError('Preconditioner ridge must be finite and positive')
    environment = -euclidean_gradient/2
    raw = environment @ base.mH
    eigenvalues,basis = torch.linalg.eigh((raw+raw.mH)/2)
    scale = float(eigenvalues.abs().max())
    if scale > torch.finfo(eigenvalues.dtype).tiny:
        positive = eigenvalues.clamp_min(0)/scale
        weights = (positive[:,None]+positive[None,:]+ridge).rsqrt()
        weights /= weights.square().mean().sqrt()
    else:
        weights = torch.ones_like(raw.real)
    return dict(basis=basis,weights=weights,
        curvature_scale=scale,minimum_curvature=float(eigenvalues.min()),
        minimum_weight=float(weights.min()),maximum_weight=float(weights.max()))


@torch.no_grad()
def global_gate_gradients(source, candidate, circuit, *, max_auxiliary_bond=256,
                          max_workspace_bytes=2*1024**3):
    """Euclidean gradients dF/dG_j at one common, frozen global iterate."""
    count = len(circuit.gates)
    options = dict(max_auxiliary_bond=max_auxiliary_bond,
                   max_workspace_bytes=max_workspace_bytes)
    prefixes = [_circuit_base(circuit)]
    suffixes = [None]*(count+1)
    suffixes[count] = _identity_mpo(circuit.dimensions, source[0])
    cache_bytes = 0

    def record(cores):
        nonlocal cache_bytes
        cache_bytes += sum(a.numel()*a.element_size() for a in cores)
        if cache_bytes > max_workspace_bytes:
            raise MemoryError('Global MPU prefix/suffix cache exceeds workspace guard')
        return cores

    record(prefixes[0])
    record(suffixes[count])
    for j in range(count):
        prefixes.append(record(_advance_mpo(prefixes[j], circuit.gates[j],
            circuit.bonds[j], on_left=True, **options)))
    for j in range(count-1, -1, -1):
        suffixes[j] = record(_advance_mpo(suffixes[j+1], circuit.gates[j],
            circuit.bonds[j], on_left=False, **options))
    gradients = []
    for j, gate in enumerate(circuit.gates):
        environment, _ = gate_environment(source, candidate, prefixes[j],
            suffixes[j+1], gate, circuit.bonds[j],
            max_workspace_bytes=max_workspace_bytes)
        gradients.append(-2*environment)
    return gradients, dict(cache_bytes=cache_bytes,
        maximum_prefix_bond=max(a.shape[1] for cores in prefixes for a in cores),
        maximum_suffix_bond=max(a.shape[1] for cores in suffixes for a in cores))


def _complete_capacity(candidate):
    dimensions = [a.shape[2]*a.shape[3] for a in candidate]
    return all(candidate[i].shape[1] >= min(math.prod(dimensions[:i+1]),
        math.prod(dimensions[i+1:])) for i in range(len(candidate)-1))


class _StopSolve(Exception):
    pass


def fit_global_mpu(source, *, max_spatial=16, max_kraus=2, depth=6,
                   iterations=50, max_evaluations=150, outer_rounds=1,
                   mode='variational_als', tolerance=2e-5, initial=None,
                   initial_circuit=None, initial_guess='single_site_svd',
                   seed=2718, gate_noise=.05, active_bonds=None,
                   max_auxiliary_bond=256, max_workspace_bytes=2*1024**3,
                   progress=None, chart_preconditioner='none', ridge=1e-3,
                   gradient_backend='mpo', max_alignment_bond=256,
                   inner_sweeps=8, inner_tolerance=1e-8, inner_update_sites=2):
    """Globally optimize all unitary gates, returning normalized B,circuit,info.

    ``max_evaluations`` is a hard total objective-call budget, including the
    initial objective and post-ALS evaluations. ``iterations`` caps L-BFGS
    iterations per outer round. All accepted or exploratory line-search
    points compete with the initial point for best actual global loss.
    Embeddings remain fixed. A supplied candidate/circuit is copied intact;
    full-capacity mode then refits B exactly before its first gate update.
    Variational ALS uses the same frozen candidate seed throughout an outer
    gate solve. Failure to reach its measured inner stationarity stops the
    outer solve before a gate derivative is supplied; the best measured
    actual objective is still retained. A successful bounded inner solve
    does not establish a global minimum or a smooth stationary branch.
    Two-site inner updates split the optimal adjacent-pair center by SVD,
    retaining the seed's per-cut spatial caps and each site's Kraus dimension.
    """
    if (not source or any(a.dtype != torch.complex128 for a in source)):
        raise ValueError('A nonempty complex128 source is required')
    if mode not in ('full_capacity', 'alternating', 'variational_als'):
        raise ValueError('mode must be full_capacity, alternating, or variational_als')
    if initial_guess not in ('single_site_svd', 'legacy'):
        raise ValueError('Unknown initial_guess')
    if chart_preconditioner not in ('none','polar'):
        raise ValueError('chart_preconditioner must be none or polar')
    if gradient_backend not in ('mpo','aligned'):
        raise ValueError('gradient_backend must be mpo or aligned')
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError('Preconditioner ridge must be finite and positive')
    if inner_sweeps < 1 or not math.isfinite(inner_tolerance) or inner_tolerance <= 0:
        raise ValueError('Positive inner sweep count and stationarity tolerance are required')
    if inner_update_sites not in (1, 2):
        raise ValueError('inner_update_sites must be one or two')
    if min(max_spatial, max_kraus, depth, max_evaluations,
           max_auxiliary_bond, max_workspace_bytes, max_alignment_bond) < 1 or min(iterations, outer_rounds, tolerance) < 0:
        raise ValueError('Invalid optimization caps or tolerance')
    started = time.perf_counter()
    target = [torch.nn.functional.pad(a.detach().clone(),
        (0,max(0,max_kraus-a.shape[-1]))) for a in source]
    target_norm = float(norm_squared(target))
    if not math.isfinite(target_norm) or target_norm <= 0:
        raise ValueError('Source norm must be finite and positive')
    with torch.no_grad():
        if initial_guess == 'single_site_svd':
            candidate, circuit = single_site_svd_initialization(target,
                max_spatial,max_kraus,depth,seed,active_bonds=active_bonds)
        else:
            candidate,_ = _initial_candidate(target,max_spatial,max_kraus,seed,0.)
            candidate[0] *= math.sqrt(target_norm)
            circuit = initialize_circuit(target,max_kraus,depth,seed,gate_noise,
                                         active_bonds=active_bonds)
        if initial is not None:
            if len(initial) != len(candidate) or any(a.shape != b.shape or a.dtype != b.dtype
                or a.device != b.device for a,b in zip(initial,candidate)):
                raise ValueError('Initial candidate shapes, dtype, and device must match the seed')
            candidate = [a.detach().clone() for a in initial]
        if initial_circuit is not None:
            _validate_warm_circuit(initial_circuit,circuit)
            circuit = copy.deepcopy(initial_circuit)
    complete = None if mode == 'variational_als' else _complete_capacity(candidate)
    if mode == 'full_capacity' and not complete:
        raise ValueError('Full-capacity variable projection requires complete candidate capacity')
    options = dict(max_auxiliary_bond=max_auxiliary_bond,
                   max_workspace_bytes=max_workspace_bytes)
    evaluations = gradient_evaluations = center_refits = candidate_sweeps = 0
    optimizer_iterations = 0
    preconditioner_gradient_evaluations = 0
    preconditioner_seconds = 0.
    preconditioner_records = []
    history, records, best_history = [], [], []
    initial_unprojected_cost = None
    best = None
    maximum_cache_bytes = maximum_auxiliary = 0
    maximum_prefix = maximum_suffix = 1
    maximum_temporary_spatial = 1
    inner_candidate_sweeps = inner_stationarity_checks = 0
    inner_evaluation_records = []
    maximum_qualified_inner_stationarity_norm = 0.
    last_inner_stationary = True

    def gradients_at(fitted,trial):
        nonlocal maximum_cache_bytes,maximum_prefix,maximum_suffix,maximum_temporary_spatial
        if gradient_backend == 'mpo':
            gradients,diagnostic = global_gate_gradients(target,fitted,trial,**options)
        else:
            from .global_mpu_aligned_gradient import aligned_global_gate_gradients
            gradients,diagnostic = aligned_global_gate_gradients(target,fitted,trial,
                max_alignment_bond=max_alignment_bond,max_workspace_bytes=max_workspace_bytes)
        maximum_cache_bytes = max(maximum_cache_bytes,diagnostic.get('cache_bytes',0))
        maximum_prefix = max(maximum_prefix,diagnostic.get('maximum_prefix_bond',1))
        maximum_suffix = max(maximum_suffix,diagnostic.get('maximum_suffix_bond',1))
        maximum_temporary_spatial = max(maximum_temporary_spatial,
                                        diagnostic.get('maximum_temporary_spatial_bond',1))
        return gradients

    @torch.no_grad()
    def evaluate(gates, fitted, *, project, round_index):
        nonlocal evaluations, center_refits, best, initial_unprojected_cost, maximum_auxiliary
        nonlocal candidate_sweeps,inner_candidate_sweeps,inner_stationarity_checks
        nonlocal maximum_qualified_inner_stationarity_norm,last_inner_stationary
        if evaluations >= max_evaluations:
            raise _StopSolve('evaluation_budget')
        trial = FullKrausCircuit(circuit.embeddings,[g.detach().clone() for g in gates],
            list(circuit.bonds),list(circuit.dimensions),circuit.base_alignment)
        alignment,_ = compile_circuit(trial,**options)
        maximum_auxiliary = max(maximum_auxiliary,max(a.shape[1] for a in alignment))
        if initial_unprojected_cost is None:
            initial_unprojected_cost = cost(target,fitted,alignment)
        inner = None
        if mode == 'variational_als':
            from .global_mpu_variational_als import fit_candidate_to_stationarity
            fitted,inner = fit_candidate_to_stationarity(target,fitted,alignment,
                max_sweeps=inner_sweeps,tolerance=inner_tolerance,
                update_sites=inner_update_sites,
                source_norm_squared=target_norm,max_workspace_bytes=max_workspace_bytes)
            inner_candidate_sweeps += inner['sweeps']
            candidate_sweeps += inner['sweeps']
            inner_stationarity_checks += inner['stationarity_checks']
            last_inner_stationary = inner['stationary']
            if inner['stationary']:
                maximum_qualified_inner_stationarity_norm = max(
                    maximum_qualified_inner_stationarity_norm,inner['stationarity_norm'])
            inner_evaluation_records.append(dict(evaluation=evaluations+1,
                                                 outer_round=round_index,**inner))
            value = cost(target,fitted,alignment)
        elif project:
            fitted = full_capacity_projection(target,fitted,alignment,
                                              max_workspace_bytes=max_workspace_bytes)
            center_refits += 1
            value = target_norm-float(norm_squared(fitted))
        else:
            value = cost(target,fitted,alignment)
        if not math.isfinite(value):
            raise FloatingPointError('Non-finite global MPU objective')
        evaluations += 1
        improved = best is None or value < best['value']
        if improved:
            best = dict(value=value,candidate=[a.clone() for a in fitted],
                        circuit=trial,alignment=alignment,
                        inner_stationary=last_inner_stationary,
                        inner_stationarity_norm=None if inner is None else inner['stationarity_norm'])
            history.append(value)
        row = dict(evaluation=evaluations,outer_round=round_index,
                   relative_cost=value/target_norm,best_relative_cost=best['value']/target_norm,
                   improved=improved,seconds=time.perf_counter()-started)
        if inner is not None:
            row.update(inner_sweeps=inner['sweeps'],
                       inner_update_sites=inner_update_sites,
                       inner_stationarity_norm=inner['stationarity_norm'],
                       inner_stationary=inner['stationary'])
        records.append(row)
        if improved:
            best_history.append(dict(row,loss=value))
        if progress is not None:
            progress(row)
        return value,fitted,trial

    value,candidate,circuit = evaluate(circuit.gates,candidate,
                                      project=mode=='full_capacity',round_index=0)
    initial_cost = value
    stop_reason = 'outer_round_limit' if last_inner_stationary else 'inner_stationarity_limit'
    completed_rounds = 0
    for round_index in range(1,(outer_rounds if last_inner_stationary else 0)+1):
        if best['value'] <= tolerance*target_norm:
            stop_reason = 'target_tolerance'
            break
        if not circuit.gates or iterations == 0:
            stop_reason = 'iteration_limit'
            break
        if evaluations >= max_evaluations:
            stop_reason = 'evaluation_budget'
            break
        bases = [g.detach().clone() for g in circuit.gates]
        preconditioners = [None]*len(bases)
        if chart_preconditioner == 'polar':
            build_started = time.perf_counter()
            curvature_gradients = gradients_at(candidate,circuit)
            preconditioner_gradient_evaluations += 1
            preconditioners = [polar_chart_preconditioner(g,d,ridge=ridge)
                               for g,d in zip(bases,curvature_gradients)]
            elapsed = time.perf_counter()-build_started
            preconditioner_seconds += elapsed
            preconditioner_records.append(dict(outer_round=round_index,seconds=elapsed,
                factors=[{k:v for k,v in p.items() if k not in ('basis','weights')}
                         for p in preconditioners]))
        coordinates = [torch.nn.Parameter(torch.zeros_like(g)) for g in bases]
        optimizer = torch.optim.LBFGS(coordinates,lr=1.,max_iter=iterations,
            max_eval=max_evaluations-evaluations,history_size=min(50,iterations),
            tolerance_grad=1e-12,tolerance_change=1e-15,line_search_fn='strong_wolfe')
        fixed_candidate = [a.detach().clone() for a in candidate]

        def closure():
            nonlocal gradient_evaluations
            optimizer.zero_grad()
            gates = [cayley_gate(z,g,p) for z,g,p in zip(coordinates,bases,preconditioners)]
            value,fitted,trial = evaluate(gates,fixed_candidate,
                project=mode=='full_capacity',round_index=round_index)
            if not last_inner_stationary:
                raise _StopSolve('inner_stationarity_limit')
            if value <= tolerance*target_norm:
                raise _StopSolve('target_tolerance')
            gradients = gradients_at(fitted,trial)
            gradient_evaluations += 1
            # This is the exact fixed-B gate derivative. It is also the
            # exact envelope derivative in full-capacity mode, and only an
            # approximate stationary-branch derivative in variational ALS.
            # Its value is replaced by the independently contracted loss.
            surrogate = sum((g.conj()*d).real.sum() for g,d in zip(gates,gradients))/target_norm
            surrogate.backward()
            return gates[0].real.new_tensor(value/target_norm)

        try:
            optimizer.step(closure)
        except _StopSolve as reason:
            stop_reason = str(reason)
        optimizer_iterations += optimizer.state[coordinates[0]].get('n_iter',0)
        candidate = [a.clone() for a in best['candidate']]
        circuit = copy.deepcopy(best['circuit'])
        completed_rounds += 1
        if stop_reason == 'inner_stationarity_limit':
            break
        if mode == 'alternating' and evaluations < max_evaluations:
            with torch.no_grad():
                candidate,_ = candidate_sweep(target,candidate,best['alignment'],
                                               max_workspace_bytes=max_workspace_bytes)
            candidate_sweeps += 1
            evaluate(circuit.gates,candidate,project=False,round_index=round_index)
            candidate = [a.clone() for a in best['candidate']]
            circuit = copy.deepcopy(best['circuit'])
        if best['value'] <= tolerance*target_norm:
            stop_reason = 'target_tolerance'
            break
        if evaluations >= max_evaluations:
            stop_reason = 'evaluation_budget'
            break
    candidate = [a.clone() for a in best['candidate']]
    circuit = copy.deepcopy(best['circuit'])
    alignment = best['alignment']
    candidate_norm = float(norm_squared(candidate))
    if candidate_norm <= 0 or not math.isfinite(candidate_norm):
        raise FloatingPointError('Optimized candidate has invalid norm')
    raw_overlap = float(overlap(target,candidate,alignment).real)
    candidate[0] /= math.sqrt(candidate_norm)
    normalized_residual = max(0.,2-2*raw_overlap/math.sqrt(candidate_norm*target_norm))
    defect = max((float(torch.linalg.matrix_norm(g.mH@g-torch.eye(g.shape[1],
        dtype=g.dtype,device=g.device))) for g in circuit.gates+circuit.embeddings),default=0.)
    info = dict(method='global_cayley_lbfgs_exact_mpu',mode=mode,
        gradient_backend=gradient_backend,max_alignment_bond=max_alignment_bond,
        maximum_temporary_spatial_bond=maximum_temporary_spatial,
        chart_preconditioner=chart_preconditioner,preconditioner_ridge=ridge,
        preconditioner_gradient_evaluations=preconditioner_gradient_evaluations,
        preconditioner_gate_environment_evaluations=preconditioner_gradient_evaluations*len(circuit.gates),
        preconditioner_seconds=preconditioner_seconds,preconditioner_records=preconditioner_records,
        total_gradient_evaluations=gradient_evaluations+preconditioner_gradient_evaluations,
        initial_guess=initial_guess,initial_unprojected_cost=initial_unprojected_cost,
        initial_cost=initial_cost,final_cost=best['value'],relative_cost=best['value']/target_norm,
        target_norm_squared=target_norm,candidate_norm_squared_before_normalization=candidate_norm,
        converged=best['value']<=tolerance*target_norm and best['inner_stationary'],
        stop_reason=stop_reason,objective_evaluations=evaluations,
        gradient_evaluations=gradient_evaluations,optimizer_iterations=optimizer_iterations,
        global_steps=optimizer_iterations,
        outer_rounds_completed=completed_rounds,full_capacity_center_refits=center_refits,
        inner_sweeps=inner_sweeps,inner_tolerance=inner_tolerance,
        inner_update_sites=inner_update_sites,
        inner_candidate_sweeps=inner_candidate_sweeps,
        inner_pair_updates=sum(r.get('pair_updates',0) for r in inner_evaluation_records),
        inner_stationarity_checks=inner_stationarity_checks,
        inner_evaluation_records=inner_evaluation_records,
        maximum_qualified_inner_stationarity_norm=maximum_qualified_inner_stationarity_norm,
        returned_candidate_inner_stationarity_norm=best['inner_stationarity_norm'],
        returned_candidate_inner_stationary=best['inner_stationary'],
        inner_stationarity_applies_to='Unnormalized least-squares candidate before final output normalization',
        inner_stationarity_criterion='Maximum mixed-canonical center gradient norm 2||B_i-rhs_i||/sqrt(target norm squared), measured on the same physical candidate at every site',
        envelope_gradient_status=('Approximate stationary-branch envelope derivative; finite stationarity tolerance does not bound outer-gradient error or prove a global inner minimum or a smooth branch'
                                  if mode=='variational_als' else 'Not applicable to finite-bond variational ALS'),
        candidate_sweeps=candidate_sweeps,cost_history=history,evaluations=records,
        monotone_best_history=best_history,
        counting_note='Objective calls include the initial point, line-search trials, repeated closure points, and post-ALS evaluations; global_steps is the L-BFGS n_iter counter, not a count of Wolfe-accepted steps. The returned point is the lowest evaluated loss, including exploratory trials.',
        maximum_auxiliary_bond=maximum_auxiliary,maximum_prefix_bond=maximum_prefix,
        maximum_suffix_bond=maximum_suffix,maximum_cache_bytes=maximum_cache_bytes,
        maximum_factor_isometry_defect=defect,
        complete_candidate_capacity=complete,
        exact_projection_by_complete_candidate_capacity=mode=='full_capacity',
        projection_norm_overlap_mismatch=abs(candidate_norm-raw_overlap)/target_norm,
        positive_projection_trace_distance_bound=max(0.,1-candidate_norm/target_norm) if mode=='full_capacity' else None,
        trace_distance_upper_bound=math.sqrt(normalized_residual),
        fixed_target=True,dense_contractions=False,physical_rdm_windows=0,
        gate_support_sites=2,simultaneously_optimized_gates=len(circuit.gates),
        update_scope='all MPU gates simultaneously; local gate support does not mean block coordinate updates',
        runtime_seconds=time.perf_counter()-started,
        limitation='Exact variable projection only in full_capacity mode; variational_als uses a bounded finite-bond stationary-branch approximation; whole-chain gate environments give quadratic L overhead at fixed depth; no convergence guarantee')
    return candidate,circuit,info
