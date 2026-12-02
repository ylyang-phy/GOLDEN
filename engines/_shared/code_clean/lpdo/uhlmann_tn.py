"""Scalable tensor-network lower-bound optimization for LPDO fidelity.

The exact squared Uhlmann fidelity between purifications ``X`` and ``Y`` is

``max_R |<X | Y R^dagger>|^2 / (||X||^2 ||Y||^2)``,

where ``R`` is an isometry from the local-Kraus space of ``Y`` into that of
``X``.  Forming the polar isometry of ``X^dagger Y`` is exponential in the
chain length.  This module replaces it by an exactly isometric, bounded-bond
auxiliary circuit and contracts only one-dimensional tensor networks.

The variational isometry starts from product embeddings ``E_i: K -> Q`` and
applies nearest-neighbour projector-phase gates

``U = exp(i theta P tensor S) = I + (exp(i theta)-1) P tensor S``.

``P`` and ``S`` are Hermitian projectors.  Each gate is exactly unitary and
has operator-Schmidt rank two, so one gate layer raises the auxiliary MPO
bond by only a factor two.  No dense purification, density matrix, or global
fidelity matrix is constructed.

This is an isolated research prototype.  It intentionally does not alter the
production LPDO compressor.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch


Tensor = torch.Tensor
TorchLPDO = list[Tensor]
AuxiliaryMPO = list[Tensor]


@dataclass
class ProjectorPhaseGate:
    """Exactly unitary rank-two ancillary entangler on one spatial bond."""

    left_subspace: Tensor
    right_subspace: Tensor
    phase: Tensor

    def clone(self) -> "ProjectorPhaseGate":
        return ProjectorPhaseGate(
            self.left_subspace.clone(),
            self.right_subspace.clone(),
            self.phase.clone(),
        )


@dataclass
class AuxiliaryIsometryCircuit:
    """Product embeddings followed by structured nearest-neighbour gates."""

    embeddings: list[Tensor]
    gate_layers: list[list[ProjectorPhaseGate]]

    def clone(self) -> "AuxiliaryIsometryCircuit":
        return AuxiliaryIsometryCircuit(
            [embedding.clone() for embedding in self.embeddings],
            [[gate.clone() for gate in layer] for layer in self.gate_layers],
        )

    @property
    def length(self) -> int:
        return len(self.embeddings)

    @property
    def depth(self) -> int:
        return len(self.gate_layers)


@dataclass(frozen=True)
class TNOverlapDiagnostic:
    lower_fidelity_bound: float
    log_lower_fidelity_bound: float
    log_overlap_absolute_value: float
    log_source_norm_squared: float
    log_candidate_norm_squared: float
    maximum_auxiliary_bond: int


@dataclass(frozen=True)
class UhlmannTNSweepDiagnostic:
    lower_fidelity_history: tuple[float, ...]
    log_lower_fidelity_history: tuple[float, ...]
    sweeps_completed: int
    converged: bool
    runtime_seconds: float
    block_updates: tuple[dict[str, Any], ...]
    maximum_auxiliary_bond: int
    estimated_full_overlap_pass_complex_multiply_adds: int
    estimated_maximum_intermediate_elements: int


@dataclass(frozen=True)
class SVDIsometryInitializationDiagnostic:
    retained_norm_fraction: float
    local_retained_dimensions: tuple[int, ...]
    local_relative_discarded_weights: tuple[float, ...]


def _validate_lpdo(cores: Sequence[Tensor]) -> None:
    if not cores:
        raise ValueError("An LPDO must contain at least one core.")
    device = cores[0].device
    dtype = cores[0].dtype
    if not dtype.is_complex:
        raise TypeError("LPDO tensors must have a complex dtype.")
    if int(cores[0].shape[0]) != 1 or int(cores[-1].shape[1]) != 1:
        raise ValueError("LPDO boundary bonds must equal one.")
    for site, core in enumerate(cores):
        if core.ndim != 4:
            raise ValueError(f"LPDO core {site} is not rank four.")
        if core.device != device or core.dtype != dtype:
            raise ValueError("All LPDO cores must share device and dtype.")
        if min(map(int, core.shape)) < 1:
            raise ValueError("LPDO dimensions must be positive.")
        if site and int(cores[site - 1].shape[1]) != int(core.shape[0]):
            raise ValueError(f"Spatial bond mismatch before site {site}.")


@torch.no_grad()
def right_canonicalize_lpdo(cores: Sequence[Tensor]) -> TorchLPDO:
    """Right-canonicalize and normalize without changing any dimensions."""
    _validate_lpdo(cores)
    work = [core.clone() for core in cores]
    for site in range(len(work) - 1, 0, -1):
        core = work[site]
        left, right, physical, kraus = map(int, core.shape)
        matrix = core.reshape(left, right * physical * kraus)
        q_matrix, r_matrix = torch.linalg.qr(matrix.mT, mode="reduced")
        rank = int(q_matrix.shape[1])
        work[site] = q_matrix.mT.reshape(
            rank, right, physical, kraus
        ).contiguous()
        work[site - 1] = torch.einsum(
            "lrpq,rs->lspq", work[site - 1], r_matrix.mT
        ).contiguous()
    norm_squared = torch.vdot(work[0].reshape(-1), work[0].reshape(-1)).real
    if not bool(torch.isfinite(norm_squared)) or float(norm_squared) <= 0.0:
        raise FloatingPointError("Cannot canonicalize a zero-norm LPDO.")
    work[0] = (work[0] / torch.sqrt(norm_squared)).contiguous()
    _validate_lpdo(work)
    return work


def _orthonormal_columns(matrix: Tensor) -> Tensor:
    q_matrix, _ = torch.linalg.qr(matrix, mode="reduced")
    return q_matrix.contiguous()


def initialize_auxiliary_circuit(
    *,
    length: int,
    input_kraus: int,
    output_kraus: int,
    depth: int,
    projector_rank: int,
    device: torch.device | str,
    dtype: torch.dtype,
    seed: int = 1234,
) -> AuxiliaryIsometryCircuit:
    """Create deterministic product embeddings and rank-two gate layers."""
    if length < 1 or input_kraus < output_kraus or output_kraus < 1:
        raise ValueError("Require length>=1 and Q>=K>=1.")
    if depth < 0:
        raise ValueError("Circuit depth must be nonnegative.")
    if not 1 <= projector_rank <= input_kraus:
        raise ValueError("projector_rank must lie in [1,Q].")
    device = torch.device(device)
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    embeddings = [
        torch.eye(input_kraus, dtype=dtype, device=device)[:, :output_kraus].clone()
        for _ in range(length)
    ]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    layers: list[list[ProjectorPhaseGate]] = []
    for layer in range(depth):
        gates: list[ProjectorPhaseGate] = []
        for bond in range(max(0, length - 1)):
            left_random = torch.randn(
                input_kraus,
                projector_rank,
                dtype=dtype,
                generator=generator,
            ).to(device)
            right_random = torch.randn(
                input_kraus,
                projector_rank,
                dtype=dtype,
                generator=generator,
            ).to(device)
            gates.append(
                ProjectorPhaseGate(
                    _orthonormal_columns(left_random),
                    _orthonormal_columns(right_random),
                    torch.zeros((), dtype=real_dtype, device=device),
                )
            )
        layers.append(gates)
    return AuxiliaryIsometryCircuit(embeddings, layers)


@torch.no_grad()
def svd_isometry_initializer_torch(
    source: Sequence[Tensor],
    *,
    max_mixedness: int,
    relative_cutoff: float = 0.0,
) -> tuple[
    TorchLPDO,
    list[Tensor],
    SVDIsometryInitializationDiagnostic,
]:
    """Return the ST-HOSVD candidate and its retained local ``V`` columns.

    The source is first right-canonicalized.  At every site the local Kraus
    covariance is diagonalized in the complete projected-prefix environment;
    its leading eigenvectors are precisely the retained right-singular-vector
    columns of the sequential q-SVD.  Applying all returned isometries to the
    source and canonicalizing reproduces the direct-SVD candidate up to MPS
    gauge.  Consequently a product auxiliary circuit initialized by these
    columns has zero-sweep fidelity lower bound equal to the SVD retained
    purification weight.
    """
    if max_mixedness < 1 or relative_cutoff < 0.0:
        raise ValueError("Invalid mixedness cap or cutoff.")
    work = right_canonicalize_lpdo(source)
    left_environment = torch.ones(
        (1, 1), dtype=work[0].dtype, device=work[0].device
    )
    embeddings: list[Tensor] = []
    projected: TorchLPDO = []
    tails: list[float] = []
    for core in work:
        right = int(core.shape[1])
        right_environment = torch.eye(
            right, dtype=core.dtype, device=core.device
        )
        covariance = torch.einsum(
            "ab,arxq,bsxu,rs->uq",
            left_environment,
            core,
            core.conj(),
            right_environment,
        )
        covariance = 0.5 * (covariance + covariance.mH)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        order = torch.argsort(eigenvalues.real, descending=True)
        eigenvalues = torch.clamp_min(eigenvalues.real[order], 0.0)
        eigenvectors = eigenvectors[:, order]
        if eigenvalues.numel():
            threshold = relative_cutoff * torch.sqrt(eigenvalues[0])
            numerical = int(
                torch.count_nonzero(torch.sqrt(eigenvalues) > threshold).item()
            )
        else:
            numerical = 1
        keep = max(1, min(max_mixedness, numerical, int(core.shape[3])))
        embedding = eigenvectors[:, :keep].contiguous()
        projected_core = torch.einsum(
            "lrpq,qk->lrpk", core, embedding
        ).contiguous()
        total = float(torch.sum(eigenvalues).item())
        discarded = float(torch.sum(eigenvalues[keep:]).item())
        tails.append(discarded / max(total, torch.finfo(core.real.dtype).tiny))
        embeddings.append(embedding)
        projected.append(projected_core)
        # The ST-HOSVD covariance uses the ket-first prefix convention
        # E[r,s] = sum E[a,b] B[a,r] conj(B[b,s]).  The generic norm
        # transfer below uses the conjugate convention (equivalent for a
        # closed scalar), so retain this orientation explicitly here.
        next_environment = torch.einsum(
            "ab,arpk,bspk->rs",
            left_environment,
            projected_core,
            projected_core.conj(),
        )
        left_environment, _ = _normalize_environment(
            0.5 * (next_environment + next_environment.mH)
        )
    log_retained = float(_log_norm_squared(projected).detach().cpu())
    retained = math.exp(max(-745.0, min(0.0, log_retained)))
    candidate = right_canonicalize_lpdo(projected)
    diagnostic = SVDIsometryInitializationDiagnostic(
        retained_norm_fraction=retained,
        local_retained_dimensions=tuple(int(item.shape[1]) for item in embeddings),
        local_relative_discarded_weights=tuple(tails),
    )
    return candidate, embeddings, diagnostic


def _apply_q_operator(core: Tensor, operator: Tensor) -> Tensor:
    return torch.einsum("Qq,abqk->abQk", operator, core).contiguous()


def build_auxiliary_mpo(circuit: AuxiliaryIsometryCircuit) -> AuxiliaryMPO:
    """Build the exact bounded-bond MPO map ``R[q...,k...]``."""
    cores = [
        embedding.unsqueeze(0).unsqueeze(0).contiguous()
        for embedding in circuit.embeddings
    ]
    if not cores:
        raise ValueError("The auxiliary circuit is empty.")
    q_dimension = int(cores[0].shape[2])
    identity = torch.eye(
        q_dimension, dtype=cores[0].dtype, device=cores[0].device
    )
    for layer in circuit.gate_layers:
        if len(layer) != max(0, circuit.length - 1):
            raise ValueError("Every gate layer needs one gate per spatial bond.")
        for bond, gate in enumerate(layer):
            left = cores[bond]
            right = cores[bond + 1]
            if int(left.shape[1]) != int(right.shape[0]):
                raise ValueError("Auxiliary MPO bond mismatch.")
            left_projector = gate.left_subspace @ gate.left_subspace.mH
            right_projector = gate.right_subspace @ gate.right_subspace.mH
            coefficient = torch.exp(1.0j * gate.phase) - 1.0
            left_terms = torch.stack(
                (left, _apply_q_operator(left, left_projector)), dim=2
            )
            # Bond ordering is ``(old bond, Schmidt term)`` on both cores.
            new_left = left_terms.reshape(
                int(left.shape[0]),
                2 * int(left.shape[1]),
                int(left.shape[2]),
                int(left.shape[3]),
            )
            right_terms = torch.stack(
                (
                    _apply_q_operator(right, identity),
                    coefficient * _apply_q_operator(right, right_projector),
                ),
                dim=1,
            )
            new_right = right_terms.reshape(
                2 * int(right.shape[0]),
                int(right.shape[1]),
                int(right.shape[2]),
                int(right.shape[3]),
            )
            cores[bond] = new_left.contiguous()
            cores[bond + 1] = new_right.contiguous()
    return cores


def _overlap_step(environment: Tensor, source: Tensor, candidate: Tensor, auxiliary: Tensor) -> Tensor:
    """Advance ``<X|Y R^dagger>`` by one site with bounded intermediates."""
    temporary = torch.einsum(
        "acm,abpq->bpqcm", environment, source.conj()
    )
    temporary = torch.einsum(
        "bpqcm,mnqk->bpcnk", temporary, auxiliary.conj()
    )
    return torch.einsum("bpcnk,cdpk->bdn", temporary, candidate)


def _overlap_right_step(
    environment: Tensor, source: Tensor, candidate: Tensor, auxiliary: Tensor
) -> Tensor:
    temporary = torch.einsum(
        "bdn,abpq->apqdn", environment, source.conj()
    )
    temporary = torch.einsum(
        "apqdn,mnqk->apdmk", temporary, auxiliary.conj()
    )
    return torch.einsum("apdmk,cdpk->acm", temporary, candidate)


def _norm_step(environment: Tensor, core: Tensor) -> Tensor:
    temporary = torch.einsum("ac,abpq->bpqc", environment, core.conj())
    return torch.einsum("bpqc,cdpq->bd", temporary, core)


def _norm_right_step(environment: Tensor, core: Tensor) -> Tensor:
    temporary = torch.einsum("bd,abpq->apqd", environment, core.conj())
    return torch.einsum("apqd,cdpq->ac", temporary, core)


def _normalize_environment(environment: Tensor) -> tuple[Tensor, Tensor]:
    scale = torch.linalg.norm(environment)
    tiny = torch.finfo(environment.real.dtype).tiny
    if not bool(torch.isfinite(scale)) or float(scale) <= tiny:
        raise FloatingPointError("Tensor-network environment vanished.")
    return environment / scale, torch.log(scale)


def _log_norm_squared(cores: Sequence[Tensor]) -> Tensor:
    environment = torch.ones(
        (1, 1), dtype=cores[0].dtype, device=cores[0].device
    )
    log_scale = torch.zeros((), dtype=cores[0].real.dtype, device=cores[0].device)
    for core in cores:
        environment, increment = _normalize_environment(
            _norm_step(environment, core)
        )
        log_scale = log_scale + increment
    scalar = environment.reshape(()).real
    return log_scale + torch.log(torch.clamp_min(scalar, torch.finfo(scalar.dtype).tiny))


def _log_overlap_absolute(
    source: Sequence[Tensor], candidate: Sequence[Tensor], auxiliary: Sequence[Tensor]
) -> Tensor:
    environment = torch.ones(
        (1, 1, 1), dtype=source[0].dtype, device=source[0].device
    )
    log_scale = torch.zeros((), dtype=source[0].real.dtype, device=source[0].device)
    for source_core, candidate_core, auxiliary_core in zip(
        source, candidate, auxiliary, strict=True
    ):
        environment, increment = _normalize_environment(
            _overlap_step(
                environment, source_core, candidate_core, auxiliary_core
            )
        )
        log_scale = log_scale + increment
    scalar = torch.abs(environment.reshape(()))
    return log_scale + torch.log(
        torch.clamp_min(scalar, torch.finfo(scalar.dtype).tiny)
    )


def evaluate_uhlmann_lower_bound(
    source: Sequence[Tensor],
    candidate: Sequence[Tensor],
    circuit: AuxiliaryIsometryCircuit,
) -> TNOverlapDiagnostic:
    """Contract the rigorous structured-isometry fidelity lower bound."""
    _validate_compatible(source, candidate)
    auxiliary = build_auxiliary_mpo(circuit)
    log_overlap = _log_overlap_absolute(source, candidate, auxiliary)
    log_source_norm = _log_norm_squared(source)
    log_candidate_norm = _log_norm_squared(candidate)
    log_bound = 2.0 * log_overlap - log_source_norm - log_candidate_norm
    log_bound_float = float(log_bound.detach().cpu())
    # Use host float64 for reporting so a complex64 L=40 contraction retains
    # a meaningful value below the float32 exponential underflow threshold.
    # Roundoff can put a rigorous bound a few ulps above one.
    bound = math.exp(max(-745.0, min(0.0, log_bound_float)))
    maximum_bond = max(int(core.shape[1]) for core in auxiliary[:-1]) if len(auxiliary) > 1 else 1
    return TNOverlapDiagnostic(
        lower_fidelity_bound=bound,
        log_lower_fidelity_bound=log_bound_float,
        log_overlap_absolute_value=float(log_overlap.detach().cpu()),
        log_source_norm_squared=float(log_source_norm.detach().cpu()),
        log_candidate_norm_squared=float(log_candidate_norm.detach().cpu()),
        maximum_auxiliary_bond=maximum_bond,
    )


def _validate_compatible(source: Sequence[Tensor], candidate: Sequence[Tensor]) -> None:
    _validate_lpdo(source)
    _validate_lpdo(candidate)
    if len(source) != len(candidate):
        raise ValueError("Source and candidate lengths differ.")
    if source[0].device != candidate[0].device or source[0].dtype != candidate[0].dtype:
        raise ValueError("Source and candidate device/dtype must match.")
    for site, (source_core, candidate_core) in enumerate(
        zip(source, candidate, strict=True)
    ):
        if int(source_core.shape[2]) != int(candidate_core.shape[2]):
            raise ValueError(f"Physical dimension mismatch at site {site}.")


def _overlap_left_environments(
    source: Sequence[Tensor], candidate: Sequence[Tensor], auxiliary: Sequence[Tensor]
) -> list[Tensor]:
    environments = [
        torch.ones((1, 1, 1), dtype=source[0].dtype, device=source[0].device)
    ]
    for source_core, candidate_core, auxiliary_core in zip(
        source, candidate, auxiliary, strict=True
    ):
        environment, _ = _normalize_environment(
            _overlap_step(
                environments[-1], source_core, candidate_core, auxiliary_core
            )
        )
        environments.append(environment.detach())
    return environments


def _overlap_right_environments(
    source: Sequence[Tensor], candidate: Sequence[Tensor], auxiliary: Sequence[Tensor]
) -> list[Tensor]:
    length = len(source)
    environments: list[Tensor | None] = [None] * (length + 1)
    environments[length] = torch.ones(
        (1, 1, 1), dtype=source[0].dtype, device=source[0].device
    )
    for site in range(length - 1, -1, -1):
        environment, _ = _normalize_environment(
            _overlap_right_step(
                environments[site + 1],
                source[site],
                candidate[site],
                auxiliary[site],
            )
        )
        environments[site] = environment.detach()
    return [environment for environment in environments if environment is not None]


def _norm_left_environments(cores: Sequence[Tensor]) -> list[Tensor]:
    environments = [
        torch.ones((1, 1), dtype=cores[0].dtype, device=cores[0].device)
    ]
    for core in cores:
        environment, _ = _normalize_environment(
            _norm_step(environments[-1], core)
        )
        environments.append(environment.detach())
    return environments


def _norm_right_environments(cores: Sequence[Tensor]) -> list[Tensor]:
    length = len(cores)
    environments: list[Tensor | None] = [None] * (length + 1)
    environments[length] = torch.ones(
        (1, 1), dtype=cores[0].dtype, device=cores[0].device
    )
    for site in range(length - 1, -1, -1):
        environment, _ = _normalize_environment(
            _norm_right_step(environments[site + 1], cores[site])
        )
        environments[site] = environment.detach()
    return [environment for environment in environments if environment is not None]


def _local_overlap(
    left: Tensor,
    source: Tensor,
    candidate: Tensor,
    auxiliary: Tensor,
    right: Tensor,
) -> Tensor:
    advanced = _overlap_step(left, source, candidate, auxiliary)
    return torch.einsum("bdn,bdn->", advanced, right)


def _two_site_overlap(
    left: Tensor,
    source_left: Tensor,
    candidate_left: Tensor,
    auxiliary_left: Tensor,
    source_right: Tensor,
    candidate_right: Tensor,
    auxiliary_right: Tensor,
    right: Tensor,
) -> Tensor:
    environment = _overlap_step(
        left, source_left, candidate_left, auxiliary_left
    )
    environment = _overlap_step(
        environment, source_right, candidate_right, auxiliary_right
    )
    return torch.einsum("bdn,bdn->", environment, right)


def _local_norm(left: Tensor, core: Tensor, right: Tensor) -> Tensor:
    advanced = _norm_step(left, core)
    return torch.einsum("bd,bd->", advanced, right).real


def _unitary_increment(generator: Tensor) -> Tensor:
    return torch.matrix_exp(0.5 * (generator - generator.mH))


def _run_lbfgs(
    parameters: Sequence[torch.nn.Parameter],
    evaluate_log_objective,
    *,
    iterations: int,
) -> tuple[float, float, bool]:
    with torch.no_grad():
        before = float(evaluate_log_objective().detach().cpu())
    optimizer = torch.optim.LBFGS(
        list(parameters),
        lr=0.8,
        max_iter=iterations,
        max_eval=max(iterations + 2, iterations * 5 // 4),
        tolerance_grad=1.0e-8,
        tolerance_change=1.0e-11,
        history_size=min(12, iterations),
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        optimizer.zero_grad(set_to_none=True)
        objective = evaluate_log_objective()
        loss = -objective
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        after = float(evaluate_log_objective().detach().cpu())
    accepted = bool(np.isfinite(after) and after >= before - 2.0e-9)
    return before, (max(before, after) if accepted else before), accepted


def _replace_embedding(
    circuit: AuxiliaryIsometryCircuit, site: int, embedding: Tensor
) -> AuxiliaryIsometryCircuit:
    embeddings = list(circuit.embeddings)
    embeddings[site] = embedding
    return AuxiliaryIsometryCircuit(embeddings, circuit.gate_layers)


def _replace_gate(
    circuit: AuxiliaryIsometryCircuit,
    layer: int,
    bond: int,
    gate: ProjectorPhaseGate,
) -> AuxiliaryIsometryCircuit:
    layers = [list(values) for values in circuit.gate_layers]
    layers[layer][bond] = gate
    return AuxiliaryIsometryCircuit(circuit.embeddings, layers)


def _embedding_sweep(
    source: Sequence[Tensor],
    candidate: Sequence[Tensor],
    circuit: AuxiliaryIsometryCircuit,
    *,
    forward: bool,
    iterations: int,
    sweep_index: int,
    updates: list[dict[str, Any]],
) -> AuxiliaryIsometryCircuit:
    auxiliary = build_auxiliary_mpo(circuit)
    length = len(source)
    if forward:
        rights = _overlap_right_environments(source, candidate, auxiliary)
        left = torch.ones(
            (1, 1, 1), dtype=source[0].dtype, device=source[0].device
        )
        sites = range(length)
        for site in sites:
            base = circuit.embeddings[site]
            generator = torch.nn.Parameter(torch.zeros_like(base @ base.mH))

            def evaluate() -> Tensor:
                trial_embedding = _unitary_increment(generator) @ base
                trial = _replace_embedding(circuit, site, trial_embedding)
                trial_core = build_auxiliary_mpo(trial)[site]
                overlap = _local_overlap(
                    left, source[site], candidate[site], trial_core, rights[site + 1]
                )
                return 2.0 * torch.log(torch.clamp_min(torch.abs(overlap), 1.0e-30))

            before, after, accepted = _run_lbfgs(
                [generator], evaluate, iterations=iterations
            )
            if accepted:
                circuit = _replace_embedding(
                    circuit,
                    site,
                    (_unitary_increment(generator).detach() @ base).contiguous(),
                )
            auxiliary = build_auxiliary_mpo(circuit)
            updates.append(
                {"sweep": sweep_index, "block": "embedding", "site": site,
                 "log_objective_before": before, "log_objective_after": after,
                 "accepted": accepted}
            )
            left, _ = _normalize_environment(
                _overlap_step(
                    left, source[site], candidate[site], auxiliary[site]
                )
            )
            left = left.detach()
        return circuit

    lefts = _overlap_left_environments(source, candidate, auxiliary)
    right = torch.ones(
        (1, 1, 1), dtype=source[0].dtype, device=source[0].device
    )
    for site in range(length - 1, -1, -1):
        base = circuit.embeddings[site]
        generator = torch.nn.Parameter(torch.zeros_like(base @ base.mH))

        def evaluate() -> Tensor:
            trial_embedding = _unitary_increment(generator) @ base
            trial = _replace_embedding(circuit, site, trial_embedding)
            trial_core = build_auxiliary_mpo(trial)[site]
            overlap = _local_overlap(
                lefts[site], source[site], candidate[site], trial_core, right
            )
            return 2.0 * torch.log(torch.clamp_min(torch.abs(overlap), 1.0e-30))

        before, after, accepted = _run_lbfgs(
            [generator], evaluate, iterations=iterations
        )
        if accepted:
            circuit = _replace_embedding(
                circuit,
                site,
                (_unitary_increment(generator).detach() @ base).contiguous(),
            )
        auxiliary = build_auxiliary_mpo(circuit)
        updates.append(
            {"sweep": sweep_index, "block": "embedding", "site": site,
             "log_objective_before": before, "log_objective_after": after,
             "accepted": accepted}
        )
        right, _ = _normalize_environment(
            _overlap_right_step(
                right, source[site], candidate[site], auxiliary[site]
            )
        )
        right = right.detach()
    return circuit


def _gate_sweep(
    source: Sequence[Tensor],
    candidate: Sequence[Tensor],
    circuit: AuxiliaryIsometryCircuit,
    *,
    layer_index: int,
    forward: bool,
    iterations: int,
    sweep_index: int,
    updates: list[dict[str, Any]],
) -> AuxiliaryIsometryCircuit:
    length = len(source)
    if length < 2:
        return circuit
    auxiliary = build_auxiliary_mpo(circuit)
    if forward:
        rights = _overlap_right_environments(source, candidate, auxiliary)
        left = torch.ones(
            (1, 1, 1), dtype=source[0].dtype, device=source[0].device
        )
        bonds = range(length - 1)
        for bond in bonds:
            base = circuit.gate_layers[layer_index][bond]
            left_generator = torch.nn.Parameter(
                torch.zeros_like(base.left_subspace @ base.left_subspace.mH)
            )
            right_generator = torch.nn.Parameter(
                torch.zeros_like(base.right_subspace @ base.right_subspace.mH)
            )
            phase_increment = torch.nn.Parameter(torch.zeros_like(base.phase))

            def trial_gate() -> ProjectorPhaseGate:
                return ProjectorPhaseGate(
                    _unitary_increment(left_generator) @ base.left_subspace,
                    _unitary_increment(right_generator) @ base.right_subspace,
                    base.phase + phase_increment,
                )

            def evaluate() -> Tensor:
                trial = _replace_gate(
                    circuit, layer_index, bond, trial_gate()
                )
                trial_auxiliary = build_auxiliary_mpo(trial)
                overlap = _two_site_overlap(
                    left,
                    source[bond], candidate[bond], trial_auxiliary[bond],
                    source[bond + 1], candidate[bond + 1], trial_auxiliary[bond + 1],
                    rights[bond + 2],
                )
                return 2.0 * torch.log(torch.clamp_min(torch.abs(overlap), 1.0e-30))

            before, after, accepted = _run_lbfgs(
                [left_generator, right_generator, phase_increment],
                evaluate,
                iterations=iterations,
            )
            if accepted:
                gate = trial_gate()
                circuit = _replace_gate(
                    circuit,
                    layer_index,
                    bond,
                    ProjectorPhaseGate(
                        gate.left_subspace.detach().contiguous(),
                        gate.right_subspace.detach().contiguous(),
                        gate.phase.detach(),
                    ),
                )
            auxiliary = build_auxiliary_mpo(circuit)
            updates.append(
                {"sweep": sweep_index, "block": "gate", "layer": layer_index,
                 "site": bond, "log_objective_before": before,
                 "log_objective_after": after, "accepted": accepted}
            )
            left, _ = _normalize_environment(
                _overlap_step(
                    left, source[bond], candidate[bond], auxiliary[bond]
                )
            )
            left = left.detach()
        return circuit

    lefts = _overlap_left_environments(source, candidate, auxiliary)
    right = torch.ones(
        (1, 1, 1), dtype=source[0].dtype, device=source[0].device
    )
    for bond in range(length - 2, -1, -1):
        base = circuit.gate_layers[layer_index][bond]
        left_generator = torch.nn.Parameter(
            torch.zeros_like(base.left_subspace @ base.left_subspace.mH)
        )
        right_generator = torch.nn.Parameter(
            torch.zeros_like(base.right_subspace @ base.right_subspace.mH)
        )
        phase_increment = torch.nn.Parameter(torch.zeros_like(base.phase))

        def trial_gate() -> ProjectorPhaseGate:
            return ProjectorPhaseGate(
                _unitary_increment(left_generator) @ base.left_subspace,
                _unitary_increment(right_generator) @ base.right_subspace,
                base.phase + phase_increment,
            )

        def evaluate() -> Tensor:
            trial = _replace_gate(circuit, layer_index, bond, trial_gate())
            trial_auxiliary = build_auxiliary_mpo(trial)
            overlap = _two_site_overlap(
                lefts[bond],
                source[bond], candidate[bond], trial_auxiliary[bond],
                source[bond + 1], candidate[bond + 1], trial_auxiliary[bond + 1],
                right,
            )
            return 2.0 * torch.log(torch.clamp_min(torch.abs(overlap), 1.0e-30))

        before, after, accepted = _run_lbfgs(
            [left_generator, right_generator, phase_increment],
            evaluate,
            iterations=iterations,
        )
        if accepted:
            gate = trial_gate()
            circuit = _replace_gate(
                circuit,
                layer_index,
                bond,
                ProjectorPhaseGate(
                    gate.left_subspace.detach().contiguous(),
                    gate.right_subspace.detach().contiguous(),
                    gate.phase.detach(),
                ),
            )
        auxiliary = build_auxiliary_mpo(circuit)
        updates.append(
            {"sweep": sweep_index, "block": "gate", "layer": layer_index,
             "site": bond, "log_objective_before": before,
             "log_objective_after": after, "accepted": accepted}
        )
        right, _ = _normalize_environment(
            _overlap_right_step(
                right,
                source[bond + 1],
                candidate[bond + 1],
                auxiliary[bond + 1],
            )
        )
        right = right.detach()
    return circuit


def _candidate_sweep(
    source: Sequence[Tensor],
    candidate: TorchLPDO,
    circuit: AuxiliaryIsometryCircuit,
    *,
    forward: bool,
    iterations: int,
    sweep_index: int,
    updates: list[dict[str, Any]],
) -> TorchLPDO:
    auxiliary = build_auxiliary_mpo(circuit)
    length = len(source)
    if forward:
        overlap_rights = _overlap_right_environments(source, candidate, auxiliary)
        norm_rights = _norm_right_environments(candidate)
        overlap_left = torch.ones(
            (1, 1, 1), dtype=source[0].dtype, device=source[0].device
        )
        norm_left = torch.ones(
            (1, 1), dtype=source[0].dtype, device=source[0].device
        )
        for site in range(length):
            parameter = torch.nn.Parameter(candidate[site].clone())

            def evaluate() -> Tensor:
                overlap = _local_overlap(
                    overlap_left,
                    source[site],
                    parameter,
                    auxiliary[site],
                    overlap_rights[site + 1],
                )
                norm = _local_norm(norm_left, parameter, norm_rights[site + 1])
                return (
                    2.0 * torch.log(torch.clamp_min(torch.abs(overlap), 1.0e-30))
                    - torch.log(torch.clamp_min(norm, 1.0e-30))
                )

            before, after, accepted = _run_lbfgs(
                [parameter], evaluate, iterations=iterations
            )
            if accepted:
                candidate[site] = parameter.detach().contiguous()
            updates.append(
                {"sweep": sweep_index, "block": "candidate", "site": site,
                 "log_objective_before": before, "log_objective_after": after,
                 "accepted": accepted}
            )
            overlap_left, _ = _normalize_environment(
                _overlap_step(
                    overlap_left,
                    source[site],
                    candidate[site],
                    auxiliary[site],
                )
            )
            norm_left, _ = _normalize_environment(
                _norm_step(norm_left, candidate[site])
            )
            overlap_left = overlap_left.detach()
            norm_left = norm_left.detach()
        return candidate

    overlap_lefts = _overlap_left_environments(source, candidate, auxiliary)
    norm_lefts = _norm_left_environments(candidate)
    overlap_right = torch.ones(
        (1, 1, 1), dtype=source[0].dtype, device=source[0].device
    )
    norm_right = torch.ones(
        (1, 1), dtype=source[0].dtype, device=source[0].device
    )
    for site in range(length - 1, -1, -1):
        parameter = torch.nn.Parameter(candidate[site].clone())

        def evaluate() -> Tensor:
            overlap = _local_overlap(
                overlap_lefts[site],
                source[site],
                parameter,
                auxiliary[site],
                overlap_right,
            )
            norm = _local_norm(norm_lefts[site], parameter, norm_right)
            return (
                2.0 * torch.log(torch.clamp_min(torch.abs(overlap), 1.0e-30))
                - torch.log(torch.clamp_min(norm, 1.0e-30))
            )

        before, after, accepted = _run_lbfgs(
            [parameter], evaluate, iterations=iterations
        )
        if accepted:
            candidate[site] = parameter.detach().contiguous()
        updates.append(
            {"sweep": sweep_index, "block": "candidate", "site": site,
             "log_objective_before": before, "log_objective_after": after,
             "accepted": accepted}
        )
        overlap_right, _ = _normalize_environment(
            _overlap_right_step(
                overlap_right,
                source[site],
                candidate[site],
                auxiliary[site],
            )
        )
        norm_right, _ = _normalize_environment(
            _norm_right_step(norm_right, candidate[site])
        )
        overlap_right = overlap_right.detach()
        norm_right = norm_right.detach()
    return candidate


def estimate_overlap_contraction_cost(
    source: Sequence[Tensor],
    candidate: Sequence[Tensor],
    auxiliary: Sequence[Tensor],
) -> dict[str, int]:
    """Estimate the explicit three-stage forward contraction used above."""
    total = 0
    maximum = 1
    for source_core, candidate_core, auxiliary_core in zip(
        source, candidate, auxiliary, strict=True
    ):
        dlx, drx, physical, q = map(int, source_core.shape)
        dly, dry, _, k = map(int, candidate_core.shape)
        mul, mur = map(int, auxiliary_core.shape[:2])
        first = drx * physical * q * dly * mul
        second = drx * physical * dly * mur * k
        output = drx * dry * mur
        # Complex multiply-add counts; conventional FLOP counts are about 2x.
        total += first * dlx + second * q * mul + output * dly * physical * k
        maximum = max(maximum, first, second, output)
    return {
        "complex_multiply_adds": int(total),
        "maximum_intermediate_elements": int(maximum),
    }


def _validate_initial_circuit(
    circuit: AuxiliaryIsometryCircuit,
    *,
    length: int,
    input_kraus: int,
    output_kraus: int,
    reference: Tensor,
) -> None:
    if circuit.length != length:
        raise ValueError("Initial circuit length does not match the LPDO.")
    tolerance = 2.0e-5 if reference.dtype == torch.complex64 else 2.0e-11
    identity = torch.eye(
        output_kraus, dtype=reference.dtype, device=reference.device
    )
    for site, embedding in enumerate(circuit.embeddings):
        if embedding.shape != (input_kraus, output_kraus):
            raise ValueError(f"Initial embedding {site} has the wrong shape.")
        if embedding.device != reference.device or embedding.dtype != reference.dtype:
            raise ValueError("Initial circuit device/dtype does not match the LPDO.")
        defect = torch.linalg.norm(embedding.mH @ embedding - identity)
        if float(defect.detach().cpu()) > tolerance:
            raise ValueError(f"Initial embedding {site} is not isometric.")
    for layer in circuit.gate_layers:
        if len(layer) != max(0, length - 1):
            raise ValueError("Initial circuit gate-layer length is invalid.")
        for gate in layer:
            for subspace in (gate.left_subspace, gate.right_subspace):
                if int(subspace.shape[0]) != input_kraus:
                    raise ValueError("Initial gate projector has the wrong Q.")
                if subspace.device != reference.device or subspace.dtype != reference.dtype:
                    raise ValueError("Initial gate device/dtype does not match.")


def optimize_uhlmann_tn(
    source: Sequence[Tensor],
    initial_candidate: Sequence[Tensor],
    *,
    circuit_depth: int = 1,
    projector_rank: int = 1,
    sweeps: int = 2,
    local_iterations: int = 4,
    relative_tolerance: float = 1.0e-6,
    optimize_candidate: bool = True,
    seed: int = 1234,
    initial_embeddings: Sequence[Tensor] | None = None,
    initial_circuit: AuxiliaryIsometryCircuit | None = None,
) -> tuple[TorchLPDO, AuxiliaryIsometryCircuit, UhlmannTNSweepDiagnostic]:
    """Alternate structured alignment and one-site LPDO fitting sweeps.

    Each accepted block update is monotone in the locally exact logarithmic
    overlap objective.  The reported global quantity is a rigorous fidelity
    lower bound because the auxiliary circuit is exactly isometric.
    """
    _validate_compatible(source, initial_candidate)
    if sweeps < 0 or local_iterations < 1 or relative_tolerance < 0.0:
        raise ValueError("Invalid sweep/iteration/tolerance control.")
    source_work = right_canonicalize_lpdo(source)
    candidate = right_canonicalize_lpdo(initial_candidate)
    q_values = {int(core.shape[3]) for core in source_work}
    k_values = {int(core.shape[3]) for core in candidate}
    if len(q_values) != 1 or len(k_values) != 1:
        raise ValueError("The prototype currently requires uniform local Q and K.")
    q_dimension = next(iter(q_values))
    k_dimension = next(iter(k_values))
    if initial_embeddings is not None and initial_circuit is not None:
        raise ValueError("Pass initial_embeddings or initial_circuit, not both.")
    if initial_circuit is not None:
        circuit = initial_circuit.clone()
    else:
        circuit = initialize_auxiliary_circuit(
            length=len(source_work),
            input_kraus=q_dimension,
            output_kraus=k_dimension,
            depth=circuit_depth,
            projector_rank=projector_rank,
            device=source_work[0].device,
            dtype=source_work[0].dtype,
            seed=seed,
        )
        if initial_embeddings is not None:
            if len(initial_embeddings) != len(source_work):
                raise ValueError("Need one initial embedding per LPDO site.")
            circuit.embeddings = [
                embedding.to(
                    device=source_work[0].device,
                    dtype=source_work[0].dtype,
                ).clone().contiguous()
                for embedding in initial_embeddings
            ]
    _validate_initial_circuit(
        circuit,
        length=len(source_work),
        input_kraus=q_dimension,
        output_kraus=k_dimension,
        reference=source_work[0],
    )
    initial = evaluate_uhlmann_lower_bound(source_work, candidate, circuit)
    history = [initial.lower_fidelity_bound]
    log_history = [initial.log_lower_fidelity_bound]
    updates: list[dict[str, Any]] = []
    started = time.perf_counter()
    converged = False
    completed = 0
    stalled = 0
    for sweep in range(sweeps):
        forward = sweep % 2 == 0
        previous_candidate = [core.clone() for core in candidate]
        previous_circuit = circuit.clone()
        circuit = _embedding_sweep(
            source_work,
            candidate,
            circuit,
            forward=forward,
            iterations=local_iterations,
            sweep_index=sweep + 1,
            updates=updates,
        )
        layers = range(circuit.depth) if forward else range(circuit.depth - 1, -1, -1)
        for layer in layers:
            circuit = _gate_sweep(
                source_work,
                candidate,
                circuit,
                layer_index=layer,
                forward=forward,
                iterations=local_iterations,
                sweep_index=sweep + 1,
                updates=updates,
            )
        if optimize_candidate:
            candidate = _candidate_sweep(
                source_work,
                candidate,
                circuit,
                forward=forward,
                iterations=local_iterations,
                sweep_index=sweep + 1,
                updates=updates,
            )
            candidate = right_canonicalize_lpdo(candidate)
        result = evaluate_uhlmann_lower_bound(source_work, candidate, circuit)
        monotonic_slack = 2.0e-8 if source_work[0].dtype == torch.complex64 else 2.0e-11
        if result.log_lower_fidelity_bound + monotonic_slack < log_history[-1]:
            candidate = previous_candidate
            circuit = previous_circuit
            result = evaluate_uhlmann_lower_bound(source_work, candidate, circuit)
            updates.append(
                {"sweep": sweep + 1, "block": "global_rollback",
                 "accepted": False}
            )
        history.append(result.lower_fidelity_bound)
        log_history.append(result.log_lower_fidelity_bound)
        completed += 1
        relative_gain = math.expm1(
            min(50.0, max(-50.0, log_history[-1] - log_history[-2]))
        )
        if relative_gain <= relative_tolerance:
            stalled += 1
        else:
            stalled = 0
        if stalled >= 2:
            converged = True
            break
    auxiliary = build_auxiliary_mpo(circuit)
    cost = estimate_overlap_contraction_cost(source_work, candidate, auxiliary)
    diagnostic = UhlmannTNSweepDiagnostic(
        lower_fidelity_history=tuple(history),
        log_lower_fidelity_history=tuple(log_history),
        sweeps_completed=completed,
        converged=converged,
        runtime_seconds=time.perf_counter() - started,
        block_updates=tuple(updates),
        maximum_auxiliary_bond=max(
            [1] + [int(core.shape[1]) for core in auxiliary[:-1]]
        ),
        estimated_full_overlap_pass_complex_multiply_adds=cost[
            "complex_multiply_adds"
        ],
        estimated_maximum_intermediate_elements=cost[
            "maximum_intermediate_elements"
        ],
    )
    return candidate, circuit, diagnostic


__all__ = [
    "AuxiliaryIsometryCircuit",
    "ProjectorPhaseGate",
    "SVDIsometryInitializationDiagnostic",
    "TNOverlapDiagnostic",
    "UhlmannTNSweepDiagnostic",
    "build_auxiliary_mpo",
    "estimate_overlap_contraction_cost",
    "evaluate_uhlmann_lower_bound",
    "initialize_auxiliary_circuit",
    "optimize_uhlmann_tn",
    "right_canonicalize_lpdo",
    "svd_isometry_initializer_torch",
]
