"""Four-index LPDO tensors and the literal bath-trace contraction.

Every tensor is stored as ``A[left, right, physical, mixedness]``.  Spatial
compression acts only on the left/right bonds, while local mixedness
compression acts only on the final index at a spatial orthogonality center.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy.linalg import svd


Array = np.ndarray
LPDOCores = list[Array]
BATH_TRACE_STRATEGY = "direct_physical_kraus_fusion_v1"


@dataclass(frozen=True)
class SpatialCompressionDiagnostic:
    norm_squared_before_normalization: float
    maximum_bond: int
    maximum_relative_discarded_weight: float
    sum_relative_discarded_weight: float
    cut_relative_discarded_weights: tuple[float, ...]


@dataclass(frozen=True)
class KrausCutDiagnostic:
    """Conditional Schmidt data at a local Kraus compression cut.

    The surrounding spatial tensors are canonical. Earlier sites have already
    been truncated, so these are conditional spectra of the current
    purification, not the physical density spectrum or a globally minimal
    Kraus representation. ``required_rank`` applies the relative singular-value
    cutoff without the configured dimension cap.

    HOOI records the sequential cuts of its final optimized projectors. Its
    discarded weight and retained entropy are evaluated in those subspaces,
    which need not be the leading singular subspaces of each sequential cut.
    """

    site: int
    input_dimension: int
    required_rank: int
    retained_rank: int
    cap_limited: bool
    relative_discarded_weight: float
    entropy_before_bits: float
    entropy_after_bits: float
    normalized_squared_singular_values: tuple[float, ...]


@dataclass(frozen=True)
class MixednessCompressionDiagnostic:
    """Diagnostics for a local-Kraus compression.

    ``objective_history`` contains globally retained purification-norm
    fractions.  For HOOI its first entry is the sequential-SVD initializer
    and every subsequent entry is one completed bidirectional sweep.
    """

    method: str
    input_norm_squared: float
    norm_squared_before_normalization: float
    retained_norm_fraction: float
    local_relative_discarded_weights: tuple[float, ...]
    sweeps_completed: int
    objective_history: tuple[float, ...]
    maximum_projected_residual: float
    converged: bool
    uhlmann_fidelity_lower_bound: float | None = None
    uhlmann_certified_tail: float | None = None
    uhlmann_initial_svd_retained_norm_fraction: float | None = None
    uhlmann_maximum_auxiliary_bond: int | None = None
    uhlmann_runtime_seconds: float | None = None
    kraus_cuts: tuple[KrausCutDiagnostic, ...] = ()


@dataclass(frozen=True)
class BathTraceDiagnostic:
    """Diagnostics for direct bath-to-mixedness absorption.

    ``v_dimensions`` is retained as a compatibility name for the dimensions
    of the fused ``(bath physical, bath mixedness)`` indices before the final
    local mixedness compression.  The bath-factor discarded-weight fields are
    likewise retained for historical result readers, but are identically zero
    because this trace path performs no bath-tensor SVD.
    """

    norm_squared_before_normalization: float
    v_dimensions: tuple[int, ...]
    q_dimensions: tuple[int, ...]
    maximum_bath_factor_relative_discarded_weight: float
    maximum_local_q_relative_discarded_weight: float
    bath_factor_relative_discarded_weights: tuple[float, ...]
    local_q_relative_discarded_weights: tuple[float, ...]
    maximum_bond: int
    strategy: str = BATH_TRACE_STRATEGY
    mixedness_method: str = "svd"
    mixedness_retained_norm_fraction: float = 1.0
    mixedness_sweeps_completed: int = 0
    mixedness_objective_history: tuple[float, ...] = ()
    mixedness_maximum_projected_residual: float = 0.0
    mixedness_converged: bool = True
    uhlmann_fidelity_lower_bound: float | None = None
    uhlmann_certified_tail: float | None = None
    uhlmann_initial_svd_retained_norm_fraction: float | None = None
    uhlmann_maximum_auxiliary_bond: int | None = None
    uhlmann_runtime_seconds: float | None = None
    kraus_cuts: tuple[KrausCutDiagnostic, ...] = ()


def _copy_cores(cores: Sequence[Array]) -> LPDOCores:
    return [np.ascontiguousarray(core, dtype=np.complex128) for core in cores]


def validate_lpdo(cores: Sequence[Array]) -> None:
    if not cores:
        raise ValueError("An LPDO must contain at least one tensor.")
    previous_right = 1
    for site, core in enumerate(cores):
        core = np.asarray(core)
        if core.ndim != 4:
            raise ValueError(
                f"LPDO tensor {site} must have four indices, got {core.shape}."
            )
        left, right, physical, mixedness = core.shape
        if left != previous_right:
            raise ValueError(
                f"LPDO bond mismatch before site {site}: "
                f"expected {previous_right}, found {left}."
            )
        if physical != 2 or mixedness < 1:
            raise ValueError(
                f"Invalid physical/mixedness dimensions at site {site}: "
                f"{physical}, {mixedness}."
            )
        previous_right = right
    if cores[0].shape[0] != 1 or cores[-1].shape[1] != 1:
        raise ValueError("Only open-boundary LPDOs are supported.")


def product_lpdo(bits: Sequence[int]) -> LPDOCores:
    """Return a pure computational product state as an LPDO purification."""
    cores: LPDOCores = []
    for bit in bits:
        bit = int(bit)
        if bit not in (0, 1):
            raise ValueError("Product-state bits must be zero or one.")
        core = np.zeros((1, 1, 2, 1), dtype=np.complex128)
        core[0, 0, bit, 0] = 1.0
        cores.append(core)
    validate_lpdo(cores)
    return cores


def max_spatial_bond(cores: Sequence[Array]) -> int:
    validate_lpdo(cores)
    return max(
        [1]
        + [int(cores[site].shape[1]) for site in range(len(cores) - 1)]
    )


def lpdo_norm_squared(cores: Sequence[Array]) -> float:
    """Contract ``<S|S> = Tr(rho)`` without forming the density matrix."""
    validate_lpdo(cores)
    environment = np.ones((1, 1), dtype=np.complex128)
    for core in cores:
        environment = np.einsum(
            "ab,arxy,bsxy->rs",
            environment,
            core,
            core.conj(),
            optimize=True,
        )
    value = complex(environment[0, 0])
    if abs(value.imag) > 1.0e-9 * max(1.0, abs(value.real)):
        raise FloatingPointError(f"LPDO norm has imaginary residue {value.imag}.")
    return float(value.real)


def attach_interleaved_zero_baths(system: Sequence[Array]) -> LPDOCores:
    """Insert ``|0>`` bath tensors immediately after every system tensor."""
    validate_lpdo(system)
    joint: LPDOCores = []
    for core in system:
        # Keep the existing LPDO payload as a view/reference.  Zip-up output
        # is often non-contiguous, and copying every system tensor while the
        # old list is still live can transiently duplicate a very large
        # production state.
        core = np.asarray(core, dtype=np.complex128)
        outgoing = int(core.shape[1])
        bath = np.zeros((outgoing, outgoing, 2, 1), dtype=np.complex128)
        bath[np.arange(outgoing), np.arange(outgoing), 0, 0] = 1.0
        joint.extend((core, bath))
    validate_lpdo(joint)
    return joint


def apply_physical_mpo(
    purification: Sequence[Array], mpo_cores: Sequence[Array]
) -> LPDOCores:
    """Apply an MPO to the physical legs, leaving every mixedness leg intact."""
    validate_lpdo(purification)
    if len(purification) != len(mpo_cores):
        raise ValueError("The LPDO and MPO lengths do not match.")
    output: LPDOCores = []
    for site, (core, operator) in enumerate(
        zip(purification, mpo_cores, strict=True)
    ):
        core = np.asarray(core)
        operator = np.asarray(operator)
        if operator.ndim != 4 or operator.shape[2:] != (2, 2):
            raise ValueError(f"Invalid MPO tensor at site {site}: {operator.shape}.")
        left, right, _, mixedness = core.shape
        op_left, op_right = operator.shape[:2]
        # Axis order before reshaping is (l, a, r, b, p_out, q), so the
        # spatial products are exactly (l a) and (r b).
        applied = np.einsum(
            "lriq,aboi->larboq", core, operator, optimize=True
        )
        output.append(
            np.ascontiguousarray(
                applied.reshape(
                    left * op_left,
                    right * op_right,
                    2,
                    mixedness,
                )
            )
        )
    validate_lpdo(output)
    return output


def _right_canonicalize(
    cores: Sequence[Array], *, consume: bool = False
) -> LPDOCores:
    """Return an equivalent LPDO with its spatial center at site zero.

    With ``consume=True``, ``cores`` must be a list and its entries are
    replaced during the sweep.  The caller must regard that input list as
    invalid even if canonicalization raises.  This mode avoids a complete
    state copy in memory-critical production paths.
    """
    if consume:
        if not isinstance(cores, list):
            raise TypeError("consume=True requires a mutable LPDO core list.")
        work = cores
    else:
        work = _copy_cores(cores)
    validate_lpdo(work)
    for site in range(len(work) - 1, 0, -1):
        core = work[site]
        left, right, physical, mixedness = core.shape
        matrix = core.reshape(left, right * physical * mixedness)
        q_matrix, r_matrix = np.linalg.qr(matrix.T, mode="reduced")
        rank = q_matrix.shape[1]
        work[site] = np.ascontiguousarray(
            q_matrix.T.reshape(rank, right, physical, mixedness)
        )
        transfer = r_matrix.T
        work[site - 1] = np.ascontiguousarray(
            np.einsum(
                "lrpq,rs->lspq", work[site - 1], transfer, optimize=True
            )
        )
    validate_lpdo(work)
    return work


def _retained_rank(
    singular_values: Array, *, max_bond: int, relative_cutoff: float
) -> int:
    if max_bond < 1:
        raise ValueError("A retained dimension must be positive.")
    if singular_values.size == 0:
        return 1
    threshold = float(relative_cutoff) * float(singular_values[0])
    numerical = int(np.count_nonzero(singular_values > threshold))
    return max(1, min(int(max_bond), numerical))


def compress_spatial_bonds(
    cores: Sequence[Array],
    *,
    max_bond: int,
    relative_cutoff: float,
) -> tuple[LPDOCores, SpatialCompressionDiagnostic]:
    """Canonicalize, truncate every spatial Schmidt cut, and normalize."""
    if not np.isfinite(relative_cutoff) or relative_cutoff < 0.0:
        raise ValueError("The spatial relative cutoff must be nonnegative.")
    work = _right_canonicalize(cores)
    discarded: list[float] = []
    for site in range(len(work) - 1):
        core = work[site]
        left, right, physical, mixedness = core.shape
        matrix = core.transpose(0, 2, 3, 1).reshape(
            left * physical * mixedness, right
        )
        u_matrix, singular, vh_matrix = svd(
            matrix,
            full_matrices=False,
            check_finite=False,
            lapack_driver="gesdd",
        )
        keep = _retained_rank(
            singular,
            max_bond=max_bond,
            relative_cutoff=relative_cutoff,
        )
        total_weight = float(np.sum(singular**2))
        tail_weight = float(np.sum(singular[keep:] ** 2))
        discarded.append(tail_weight / max(total_weight, np.finfo(float).tiny))
        work[site] = np.ascontiguousarray(
            u_matrix[:, :keep]
            .reshape(left, physical, mixedness, keep)
            .transpose(0, 3, 1, 2)
        )
        center = singular[:keep, None] * vh_matrix[:keep]
        work[site + 1] = np.ascontiguousarray(
            np.einsum(
                "ab,brpq->arpq", center, work[site + 1], optimize=True
            )
        )

    norm_squared = float(np.vdot(work[-1], work[-1]).real)
    if not np.isfinite(norm_squared) or norm_squared <= np.finfo(float).tiny:
        raise FloatingPointError("Spatial compression produced a zero norm.")
    work[-1] = np.ascontiguousarray(work[-1] / np.sqrt(norm_squared))
    validate_lpdo(work)
    diagnostic = SpatialCompressionDiagnostic(
        norm_squared_before_normalization=norm_squared,
        maximum_bond=max_spatial_bond(work),
        maximum_relative_discarded_weight=max(discarded, default=0.0),
        sum_relative_discarded_weight=float(sum(discarded)),
        cut_relative_discarded_weights=tuple(discarded),
    )
    return work, diagnostic


def apply_mpo_and_compress(
    purification: Sequence[Array],
    mpo_cores: Sequence[Array],
    *,
    max_bond: int,
    relative_cutoff: float,
) -> tuple[LPDOCores, SpatialCompressionDiagnostic]:
    raw = apply_physical_mpo(purification, mpo_cores)
    return compress_spatial_bonds(
        raw,
        max_bond=max_bond,
        relative_cutoff=relative_cutoff,
    )


def _truncate_local_mixedness(
    cores: Sequence[Array],
    *,
    max_mixedness: int,
    relative_cutoff: float,
    consume: bool = False,
) -> tuple[LPDOCores, tuple[float, ...], float]:
    """Truncate each q leg at its spatial orthogonality center.

    ``consume=True`` has the same invalidation contract as
    :func:`_right_canonicalize` and is intended for checkpoint-backed runs.
    """
    work = _right_canonicalize(cores, consume=consume)
    discarded: list[float] = []
    for site in range(len(work)):
        core = work[site]
        left, right, physical, mixedness = core.shape
        matrix = core.reshape(left * right * physical, mixedness)
        u_matrix, singular, _ = svd(
            matrix,
            full_matrices=False,
            check_finite=False,
            lapack_driver="gesdd",
        )
        keep = _retained_rank(
            singular,
            max_bond=max_mixedness,
            relative_cutoff=relative_cutoff,
        )
        total_weight = float(np.sum(singular**2))
        tail_weight = float(np.sum(singular[keep:] ** 2))
        discarded.append(tail_weight / max(total_weight, np.finfo(float).tiny))
        work[site] = np.ascontiguousarray(
            (u_matrix[:, :keep] * singular[:keep]).reshape(
                left, right, physical, keep
            )
        )

        # Move the spatial orthogonality center one site to the right.  The
        # right suffix remains right-canonical, so the next q-SVD sees the
        # complete spatial environment.
        if site < len(work) - 1:
            current = work[site]
            matrix = current.transpose(0, 2, 3, 1).reshape(
                left * physical * keep, right
            )
            q_matrix, r_matrix = np.linalg.qr(matrix, mode="reduced")
            new_right = q_matrix.shape[1]
            work[site] = np.ascontiguousarray(
                q_matrix.reshape(left, physical, keep, new_right).transpose(
                    0, 3, 1, 2
                )
            )
            work[site + 1] = np.ascontiguousarray(
                np.einsum(
                    "ab,brpq->arpq",
                    r_matrix,
                    work[site + 1],
                    optimize=True,
                )
            )

    norm_squared = float(np.vdot(work[-1], work[-1]).real)
    if not np.isfinite(norm_squared) or norm_squared <= np.finfo(float).tiny:
        raise FloatingPointError("Mixedness compression produced a zero norm.")
    work[-1] = np.ascontiguousarray(work[-1] / np.sqrt(norm_squared))
    validate_lpdo(work)
    return work, tuple(discarded), norm_squared


def _normalize_environment(environment: Array) -> Array:
    """Hermitize and rescale a double-layer environment.

    Positive rescaling has no effect on any HOOI eigenspace.  Rescaling every
    transfer prevents long products from underflowing during large-L sweeps.
    """
    environment = 0.5 * (environment + environment.conj().T)
    scale = float(np.max(np.abs(environment), initial=0.0))
    if not np.isfinite(scale) or scale <= np.finfo(float).tiny:
        raise FloatingPointError("A mixedness environment has zero norm.")
    return np.ascontiguousarray(environment / scale)


def _project_local_mixedness(core: Array, isometry: Array | None) -> Array:
    if isometry is None:
        return core
    return np.ascontiguousarray(
        np.einsum("lrpq,qk->lrpk", core, isometry, optimize=True)
    )


def _left_mixedness_transfer(
    environment: Array,
    core: Array,
    isometry: Array | None,
) -> Array:
    projected = _project_local_mixedness(core, isometry)
    transferred = np.einsum(
        "ab,arxk,bsxk->rs",
        environment,
        projected,
        projected.conj(),
        optimize=True,
    )
    return _normalize_environment(transferred)


def _right_mixedness_transfer(
    core: Array,
    isometry: Array | None,
    environment: Array,
) -> Array:
    projected = _project_local_mixedness(core, isometry)
    transferred = np.einsum(
        "arxk,bsxk,rs->ab",
        projected,
        projected.conj(),
        environment,
        optimize=True,
    )
    return _normalize_environment(transferred)


def _right_mixedness_environments(
    cores: Sequence[Array],
    isometries: Sequence[Array | None],
) -> list[Array]:
    right: list[Array] = [np.empty((0, 0)) for _ in range(len(cores) + 1)]
    right[-1] = np.ones((1, 1), dtype=np.complex128)
    for site in range(len(cores) - 1, -1, -1):
        right[site] = _right_mixedness_transfer(
            np.asarray(cores[site]), isometries[site], right[site + 1]
        )
    return right


def _left_mixedness_environments(
    cores: Sequence[Array],
    isometries: Sequence[Array | None],
) -> list[Array]:
    left: list[Array] = [np.empty((0, 0)) for _ in range(len(cores) + 1)]
    left[0] = np.ones((1, 1), dtype=np.complex128)
    for site, core in enumerate(cores):
        left[site + 1] = _left_mixedness_transfer(
            left[site], np.asarray(core), isometries[site]
        )
    return left


def _local_mixedness_environment(
    left: Array,
    core: Array,
    right: Array,
) -> Array:
    """Return the PSD q-space environment with bra index first."""
    environment = np.einsum(
        "ab,arxq,bsxu,rs->uq",
        left,
        core,
        core.conj(),
        right,
        optimize=True,
    )
    return np.ascontiguousarray(0.5 * (environment + environment.conj().T))


def _dominant_mixedness_isometry(
    environment: Array,
    *,
    max_mixedness: int | None = None,
    relative_cutoff: float = 0.0,
    retained_dimension: int | None = None,
    align_to: Array | None = None,
) -> tuple[Array, Array]:
    eigenvalues, eigenvectors = np.linalg.eigh(environment)
    eigenvalues = np.asarray(eigenvalues.real)
    spectral_scale = max(float(np.max(np.abs(eigenvalues), initial=0.0)), 1.0)
    if float(np.min(eigenvalues, initial=0.0)) < -1.0e-10 * spectral_scale:
        raise FloatingPointError("A HOOI local environment is not positive.")
    eigenvalues = np.maximum(eigenvalues, 0.0)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    if retained_dimension is None:
        if max_mixedness is None:
            raise TypeError("max_mixedness is required for HOOI initialization.")
        retained_dimension = _retained_rank(
            np.sqrt(eigenvalues),
            max_bond=max_mixedness,
            relative_cutoff=relative_cutoff,
        )
    retained_dimension = min(int(retained_dimension), environment.shape[0])
    isometry = np.ascontiguousarray(eigenvectors[:, :retained_dimension])

    # The projector is unchanged by a rotation within its retained space.
    # Aligning that basis to the preceding iterate avoids arbitrary jumps at
    # clustered eigenvalues and improves reproducibility.
    if align_to is not None and align_to.shape == isometry.shape:
        overlap = isometry.conj().T @ align_to
        u_matrix, _, vh_matrix = np.linalg.svd(overlap, full_matrices=False)
        isometry = np.ascontiguousarray(isometry @ (u_matrix @ vh_matrix))
    return isometry, eigenvalues


def _projected_norm_squared(
    cores: Sequence[Array], isometries: Sequence[Array | None]
) -> float:
    """Contract a projected purification norm with transfer rescaling."""
    environment = np.ones((1, 1), dtype=np.complex128)
    logarithmic_scale = 0.0
    for core, isometry in zip(cores, isometries, strict=True):
        projected = _project_local_mixedness(np.asarray(core), isometry)
        environment = np.einsum(
            "ab,arxk,bsxk->rs",
            environment,
            projected,
            projected.conj(),
            optimize=True,
        )
        environment = 0.5 * (environment + environment.conj().T)
        scale = float(np.max(np.abs(environment), initial=0.0))
        if not np.isfinite(scale) or scale <= np.finfo(float).tiny:
            return 0.0
        environment /= scale
        logarithmic_scale += float(np.log(scale))
    boundary = float(environment[0, 0].real)
    if boundary <= 0.0 or not np.isfinite(boundary):
        return 0.0
    return float(np.exp(logarithmic_scale + np.log(boundary)))


def _sequential_mixedness_initializer(
    cores: Sequence[Array],
    *,
    max_mixedness: int,
    relative_cutoff: float,
) -> tuple[list[Array], tuple[float, ...]]:
    """Reproduce the direct sequential-SVD projectors using environments."""
    identity_maps: list[Array | None] = [None] * len(cores)
    right = _right_mixedness_environments(cores, identity_maps)
    left = np.ones((1, 1), dtype=np.complex128)
    isometries: list[Array] = []
    discarded: list[float] = []
    for site, core in enumerate(cores):
        local = _local_mixedness_environment(
            left, np.asarray(core), right[site + 1]
        )
        isometry, eigenvalues = _dominant_mixedness_isometry(
            local,
            max_mixedness=max_mixedness,
            relative_cutoff=relative_cutoff,
        )
        total = float(np.sum(eigenvalues))
        retained = float(np.sum(eigenvalues[: isometry.shape[1]]))
        tail = max(0.0, min(1.0, 1.0 - retained / max(total, np.finfo(float).tiny)))
        discarded.append(tail)
        isometries.append(isometry)
        left = _left_mixedness_transfer(left, np.asarray(core), isometry)
    return isometries, tuple(discarded)


def _fixed_projector_sequential_tails(
    cores: Sequence[Array], isometries: Sequence[Array]
) -> tuple[float, ...]:
    """Return telescoping left-to-right losses for fixed local projectors."""
    identity_maps: list[Array | None] = [None] * len(cores)
    right = _right_mixedness_environments(cores, identity_maps)
    left = np.ones((1, 1), dtype=np.complex128)
    discarded: list[float] = []
    for site, (core, isometry) in enumerate(
        zip(cores, isometries, strict=True)
    ):
        local = _local_mixedness_environment(
            left, np.asarray(core), right[site + 1]
        )
        total = float(np.trace(local).real)
        retained = float(
            np.trace(isometry.conj().T @ local @ isometry).real
        )
        tail = max(0.0, min(1.0, 1.0 - retained / max(total, np.finfo(float).tiny)))
        discarded.append(tail)
        left = _left_mixedness_transfer(left, np.asarray(core), isometry)
    return tuple(discarded)


def _hooi_bidirectional_sweep(
    cores: Sequence[Array], isometries: list[Array]
) -> None:
    """Perform one left/right pair of exact HOOI coordinate sweeps."""
    right = _right_mixedness_environments(cores, list(isometries))
    left = np.ones((1, 1), dtype=np.complex128)
    for site, core in enumerate(cores):
        local = _local_mixedness_environment(
            left, np.asarray(core), right[site + 1]
        )
        isometries[site], _ = _dominant_mixedness_isometry(
            local,
            retained_dimension=isometries[site].shape[1],
            align_to=isometries[site],
        )
        left = _left_mixedness_transfer(
            left, np.asarray(core), isometries[site]
        )

    left_environments = _left_mixedness_environments(cores, list(isometries))
    right_environment = np.ones((1, 1), dtype=np.complex128)
    for site in range(len(cores) - 1, -1, -1):
        core = np.asarray(cores[site])
        local = _local_mixedness_environment(
            left_environments[site], core, right_environment
        )
        isometries[site], _ = _dominant_mixedness_isometry(
            local,
            retained_dimension=isometries[site].shape[1],
            align_to=isometries[site],
        )
        right_environment = _right_mixedness_transfer(
            core, isometries[site], right_environment
        )


def _maximum_hooi_residual(
    cores: Sequence[Array], isometries: Sequence[Array]
) -> float:
    left = _left_mixedness_environments(cores, list(isometries))
    right = _right_mixedness_environments(cores, list(isometries))
    maximum = 0.0
    for site, (core, isometry) in enumerate(
        zip(cores, isometries, strict=True)
    ):
        local = _local_mixedness_environment(
            left[site], np.asarray(core), right[site + 1]
        )
        tangent = local @ isometry - isometry @ (
            isometry.conj().T @ local @ isometry
        )
        denominator = max(float(np.linalg.norm(local)), np.finfo(float).tiny)
        maximum = max(maximum, float(np.linalg.norm(tangent)) / denominator)
    return maximum


def _apply_mixedness_isometries(
    cores: Sequence[Array],
    isometries: Sequence[Array],
    *,
    consume: bool,
) -> tuple[LPDOCores, float]:
    if consume:
        if not isinstance(cores, list):
            raise TypeError("consume=True requires a mutable LPDO core list.")
        work = cores
        for site, isometry in enumerate(isometries):
            work[site] = _project_local_mixedness(
                np.asarray(work[site]), isometry
            )
    else:
        work = [
            _project_local_mixedness(np.asarray(core), isometry)
            for core, isometry in zip(cores, isometries, strict=True)
        ]

    # Projection changes the spatial canonical gauge.  Restore a right
    # canonical LPDO so downstream channels inherit a stable representation.
    work = _right_canonicalize(work, consume=True)
    norm_squared = float(np.vdot(work[0], work[0]).real)
    if not np.isfinite(norm_squared) or norm_squared <= np.finfo(float).tiny:
        raise FloatingPointError("Mixedness compression produced a zero norm.")
    work[0] = np.ascontiguousarray(work[0] / np.sqrt(norm_squared))
    validate_lpdo(work)
    return work, norm_squared


def compress_local_mixedness(
    cores: Sequence[Array],
    *,
    max_mixedness: int,
    relative_cutoff: float,
    mixedness_method: Literal["svd", "hooi"] = "svd",
    hooi_max_sweeps: int = 2,
    hooi_relative_tolerance: float = 1.0e-7,
    consume: bool = False,
) -> tuple[LPDOCores, MixednessCompressionDiagnostic]:
    """Compress local Kraus legs by direct SVD or product-isometry HOOI.

    HOOI maximizes the globally retained purification norm for fixed local
    output dimensions.  Its sequential-SVD initializer is algebraically the
    legacy direct pass, while each following coordinate update is the exact
    Ky-Fan optimum with every other local projector held fixed.
    """
    validate_lpdo(cores)
    if max_mixedness < 1:
        raise ValueError("The maximum mixedness dimension must be positive.")
    if not np.isfinite(relative_cutoff) or relative_cutoff < 0.0:
        raise ValueError("The mixedness relative cutoff must be nonnegative.")
    if mixedness_method not in ("svd", "hooi"):
        raise ValueError(
            "mixedness_method must be either 'svd' or 'hooi', got "
            f"{mixedness_method!r}."
        )
    if int(hooi_max_sweeps) != hooi_max_sweeps or hooi_max_sweeps < 0:
        raise ValueError("hooi_max_sweeps must be a nonnegative integer.")
    if (
        not np.isfinite(hooi_relative_tolerance)
        or hooi_relative_tolerance < 0.0
    ):
        raise ValueError("hooi_relative_tolerance must be nonnegative.")

    if mixedness_method == "svd":
        work, discarded, norm_squared = _truncate_local_mixedness(
            cores,
            max_mixedness=max_mixedness,
            relative_cutoff=relative_cutoff,
            consume=consume,
        )
        retained_fraction = float(
            np.prod([max(0.0, 1.0 - tail) for tail in discarded])
        )
        input_norm_squared = norm_squared / max(
            retained_fraction, np.finfo(float).tiny
        )
        return work, MixednessCompressionDiagnostic(
            method="svd",
            input_norm_squared=input_norm_squared,
            norm_squared_before_normalization=norm_squared,
            retained_norm_fraction=retained_fraction,
            local_relative_discarded_weights=discarded,
            sweeps_completed=0,
            objective_history=(retained_fraction,),
            maximum_projected_residual=0.0,
            converged=True,
        )

    input_norm_squared = lpdo_norm_squared(cores)
    if (
        not np.isfinite(input_norm_squared)
        or input_norm_squared <= np.finfo(float).tiny
    ):
        raise FloatingPointError("Cannot compress a zero-norm LPDO.")
    isometries, _ = _sequential_mixedness_initializer(
        cores,
        max_mixedness=max_mixedness,
        relative_cutoff=relative_cutoff,
    )
    initial_norm = _projected_norm_squared(cores, list(isometries))
    objective_history = [initial_norm / input_norm_squared]
    stalled_sweeps = 0
    sweeps_completed = 0
    converged = False
    for _ in range(int(hooi_max_sweeps)):
        previous_maps = [np.array(isometry, copy=True) for isometry in isometries]
        previous_objective = objective_history[-1]
        _hooi_bidirectional_sweep(cores, isometries)
        candidate_norm = _projected_norm_squared(cores, list(isometries))
        candidate_objective = candidate_norm / input_norm_squared
        monotonic_slack = 256.0 * np.finfo(float).eps * max(
            1.0, abs(previous_objective)
        )
        if candidate_objective + monotonic_slack < previous_objective:
            # A coordinate sweep is analytically monotone; a measurable
            # decrease can only be numerical.  Keep the certified best maps.
            isometries = previous_maps
            candidate_objective = previous_objective
        elif candidate_objective < previous_objective:
            isometries = previous_maps
            candidate_objective = previous_objective
        objective_history.append(float(candidate_objective))
        sweeps_completed += 1
        gain = candidate_objective - previous_objective
        relative_gain = gain / max(abs(previous_objective), np.finfo(float).tiny)
        if relative_gain <= hooi_relative_tolerance:
            stalled_sweeps += 1
        else:
            stalled_sweeps = 0
        if stalled_sweeps >= 2:
            converged = True
            break

    residual = _maximum_hooi_residual(cores, isometries)
    if objective_history and len(objective_history) >= 2:
        final_gain = (objective_history[-1] - objective_history[-2]) / max(
            abs(objective_history[-2]), np.finfo(float).tiny
        )
        residual_tolerance = max(
            10.0 * hooi_relative_tolerance, 256.0 * np.finfo(float).eps
        )
        converged = converged or (
            final_gain <= hooi_relative_tolerance
            and residual <= residual_tolerance
        )
    elif hooi_max_sweeps == 0:
        converged = residual <= max(
            10.0 * hooi_relative_tolerance, 256.0 * np.finfo(float).eps
        )

    discarded = _fixed_projector_sequential_tails(cores, isometries)
    work, norm_squared = _apply_mixedness_isometries(
        cores, isometries, consume=consume
    )
    retained_fraction = norm_squared / input_norm_squared
    # The canonicalized output norm is the authoritative value; replace the
    # last history entry only within roundoff of its environment contraction.
    if abs(retained_fraction - objective_history[-1]) <= 2.0e-11 * max(
        1.0, abs(retained_fraction)
    ):
        objective_history[-1] = retained_fraction
    return work, MixednessCompressionDiagnostic(
        method="hooi",
        input_norm_squared=input_norm_squared,
        norm_squared_before_normalization=norm_squared,
        retained_norm_fraction=retained_fraction,
        local_relative_discarded_weights=discarded,
        sweeps_completed=sweeps_completed,
        objective_history=tuple(objective_history),
        maximum_projected_residual=residual,
        converged=converged,
    )


def trace_interleaved_baths(
    joint: Sequence[Array],
    *,
    max_v: int,
    relative_cutoff: float,
    mixedness_method: Literal["svd", "hooi"] = "svd",
    hooi_max_sweeps: int = 2,
    hooi_relative_tolerance: float = 1.0e-7,
    consume: bool = False,
) -> tuple[LPDOCores, BathTraceDiagnostic]:
    """Trace every bath by relabeling its local indices as mixedness.

    For an adjacent pair ``S[l,r,p,q] B[r,s,b,k]``, the exact reduced
    purification is

    ``C[l,s,p,(q,b,k)] = sum_r S[l,r,p,q] B[r,s,b,k]``.

    Thus the bath physical index ``b`` is fused directly with the pre-existing
    bath mixedness index ``k`` and the system mixedness index ``q``.  Only the
    resulting large local mixedness leg is SVD-compressed; the bath tensor is
    never SVD-factorized separately.

    If ``consume=True``, ``joint`` must be a mutable list.  It is
    released pair-by-pair, then left invalid.  The caller must have a
    checkpoint if it might need to retry the trace with a larger mixedness
    cutoff.
    """
    validate_lpdo(joint)
    if len(joint) % 2:
        raise ValueError("An interleaved system--bath LPDO has even length.")
    if consume:
        if not isinstance(joint, list):
            raise TypeError("consume=True requires a mutable joint LPDO list.")
    joint_work = joint
    system: LPDOCores = []
    v_dimensions: list[int] = []
    for pair in range(len(joint_work) // 2):
        system_core = np.asarray(joint_work[2 * pair])
        bath_core = np.asarray(joint_work[2 * pair + 1])
        if system_core.shape[1] != bath_core.shape[0]:
            raise ValueError(f"System--bath bond mismatch in pair {pair}.")
        bath_auxiliary = bath_core.shape[2] * bath_core.shape[3]
        absorbed = np.einsum(
            "lrpq,rsbk->lspqbk", system_core, bath_core, optimize=True
        )
        system.append(
            np.ascontiguousarray(
                absorbed.reshape(
                    system_core.shape[0],
                    bath_core.shape[1],
                    system_core.shape[2],
                    system_core.shape[3] * bath_auxiliary,
                )
            )
        )
        v_dimensions.append(bath_auxiliary)
        if consume:
            # ``system_core`` and ``bath_core`` go out of scope at the next
            # iteration; dropping the list references prevents joint and
            # reduced LPDO payloads from coexisting in full.
            joint_work[2 * pair] = None  # type: ignore[assignment]
            joint_work[2 * pair + 1] = None  # type: ignore[assignment]

    validate_lpdo(system)
    system, mixedness_diagnostic = compress_local_mixedness(
        system,
        max_mixedness=max_v,
        relative_cutoff=relative_cutoff,
        mixedness_method=mixedness_method,
        hooi_max_sweeps=hooi_max_sweeps,
        hooi_relative_tolerance=hooi_relative_tolerance,
        consume=consume,
    )
    q_tails = mixedness_diagnostic.local_relative_discarded_weights
    diagnostic = BathTraceDiagnostic(
        norm_squared_before_normalization=(
            mixedness_diagnostic.norm_squared_before_normalization
        ),
        v_dimensions=tuple(v_dimensions),
        q_dimensions=tuple(int(core.shape[3]) for core in system),
        maximum_bath_factor_relative_discarded_weight=0.0,
        maximum_local_q_relative_discarded_weight=max(q_tails, default=0.0),
        bath_factor_relative_discarded_weights=(0.0,) * len(v_dimensions),
        local_q_relative_discarded_weights=q_tails,
        maximum_bond=max_spatial_bond(system),
        mixedness_method=mixedness_diagnostic.method,
        mixedness_retained_norm_fraction=(
            mixedness_diagnostic.retained_norm_fraction
        ),
        mixedness_sweeps_completed=mixedness_diagnostic.sweeps_completed,
        mixedness_objective_history=mixedness_diagnostic.objective_history,
        mixedness_maximum_projected_residual=(
            mixedness_diagnostic.maximum_projected_residual
        ),
        mixedness_converged=mixedness_diagnostic.converged,
    )
    return system, diagnostic


def lpdo_to_purification_matrix(
    cores: Sequence[Array], *, maximum_entries: int = 4_000_000
) -> Array:
    """Return dense ``S[physical configuration, purification configuration]``.

    This diagnostic is intentionally guarded.  It is suitable for the first
    L=8 channel, where every q dimension is at most two, but refuses the
    exponentially larger matrices generated by repeated channels.
    """
    validate_lpdo(cores)
    physical_dimension = 2 ** len(cores)
    purification_dimension = int(np.prod([core.shape[3] for core in cores]))
    entries = physical_dimension * purification_dimension
    if entries > maximum_entries:
        raise MemoryError(
            f"Dense purification would contain {entries:,} entries; "
            f"the configured guard is {maximum_entries:,}."
        )

    tensor = cores[0][0].transpose(1, 2, 0)
    for core in cores[1:]:
        tensor = np.tensordot(tensor, core, axes=([-1], [0]))
        tensor = np.moveaxis(tensor, -3, -1)
    tensor = np.take(tensor, 0, axis=-1)
    physical_axes = tuple(range(0, 2 * len(cores), 2))
    mixedness_axes = tuple(range(1, 2 * len(cores), 2))
    matrix = tensor.transpose(physical_axes + mixedness_axes).reshape(
        physical_dimension, purification_dimension
    )
    return np.ascontiguousarray(matrix)


def lpdo_to_dense_density(
    cores: Sequence[Array], *, maximum_entries: int = 4_000_000
) -> Array:
    purification = lpdo_to_purification_matrix(
        cores, maximum_entries=maximum_entries
    )
    return np.ascontiguousarray(purification @ purification.conj().T)


__all__ = (
    "Array",
    "BATH_TRACE_STRATEGY",
    "BathTraceDiagnostic",
    "LPDOCores",
    "MixednessCompressionDiagnostic",
    "SpatialCompressionDiagnostic",
    "apply_mpo_and_compress",
    "apply_physical_mpo",
    "attach_interleaved_zero_baths",
    "compress_spatial_bonds",
    "compress_local_mixedness",
    "lpdo_norm_squared",
    "lpdo_to_dense_density",
    "lpdo_to_purification_matrix",
    "max_spatial_bond",
    "product_lpdo",
    "trace_interleaved_baths",
    "validate_lpdo",
)
