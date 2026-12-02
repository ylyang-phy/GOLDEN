"""Memory-bounded observables for a locally purified density operator.

The LPDO cores have order ``A[left, right, physical, mixedness]`` and
represent a rectangular operator ``S`` with ``rho = S S^dagger``.  All local
observables below contract the double layer one site at a time.  They never
form either ``S`` or ``rho`` densely, nor the density MPO with bond
``chi_rho**2``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import quimb.tensor as qtn

from .lpdo import Array, validate_lpdo
from .system_model import X, Y, Z


@dataclass(frozen=True)
class LPDOObservableResult:
    """Trace-normalized nearest-neighbor energy and central ZZ correlations."""

    trace: float
    energy: float
    zz_distances: np.ndarray
    zz_correlations: np.ndarray
    maximum_imaginary_residue: float


@dataclass(frozen=True)
class LocalPhysicalityDiagnostic:
    """Necessary local checks, supplementing structural LPDO positivity.

    Global positivity and Hermiticity follow algebraically from
    ``rho = S S^dagger``.  The one- and two-site checks here are intended to
    catch contraction, normalization, or non-finite arithmetic failures.
    They are not a replacement for the structural guarantee.
    """

    trace: float
    trace_imaginary_residue: float
    all_finite: bool
    one_site_minimum_eigenvalues: tuple[float, ...]
    two_site_bonds: tuple[int, ...]
    two_site_minimum_eigenvalues: tuple[float, ...]
    minimum_local_eigenvalue: float
    maximum_one_site_hermiticity_defect: float
    maximum_two_site_hermiticity_defect: float
    maximum_one_site_trace_defect: float
    maximum_two_site_trace_defect: float
    maximum_left_environment_isometry_defect: float
    tolerance: float
    passed: bool


@dataclass(frozen=True)
class GroundStateFidelityDiagnostic:
    """Result of the compressed ``S^dagger |psi>`` contraction."""

    fidelity: float
    numerator: float
    trace: float
    target_norm_squared: float
    output_max_bond: int
    configured_max_bond: int
    configured_oversample_bond: int
    raw_product_bond_upper_bound: int
    cutoff: float
    cutoff_oversample: float
    maximum_imaginary_residue: float


def _left_transfer(
    environment: Array,
    core: Array,
    operator: Array | None = None,
) -> Array:
    """Advance a ket/bra spatial-bond environment by one LPDO core."""
    if operator is None:
        return np.ascontiguousarray(
            np.einsum(
                "ab,arpq,bspq->rs",
                environment,
                core,
                core.conj(),
                optimize="greedy",
            )
        )
    operator = np.asarray(operator, dtype=np.complex128)
    if operator.shape != (2, 2):
        raise ValueError(f"A one-site operator must have shape (2, 2), got {operator.shape}.")
    # O[bra, ket], so this is <S| O |S> with the q legs identified.
    return np.ascontiguousarray(
        np.einsum(
            "ab,arpq,bsuq,up->rs",
            environment,
            core,
            core.conj(),
            operator,
            optimize="greedy",
        )
    )


def _right_transfer(environment: Array, core: Array) -> Array:
    """Move an identity-observable suffix environment one site left."""
    return np.ascontiguousarray(
        np.einsum(
            "arpq,bspq,rs->ab",
            core,
            core.conj(),
            environment,
            optimize="greedy",
        )
    )


def _right_trace_environments(cores: Sequence[Array]) -> list[Array]:
    """Return suffix identity environments at every spatial cut."""
    right: list[Array] = [np.empty(0)] * (len(cores) + 1)
    right[-1] = np.ones((1, 1), dtype=np.complex128)
    for site in range(len(cores) - 1, -1, -1):
        right[site] = _right_transfer(right[site + 1], np.asarray(cores[site]))
    return right


def _close(left: Array, right: Array) -> complex:
    """Close two environments without conjugating either one."""
    if left.shape != right.shape:
        raise ValueError(
            f"Environment shapes do not match: {left.shape} and {right.shape}."
        )
    return complex(np.einsum("rs,rs->", left, right, optimize=True))


def _checked_real(value: complex, *, label: str, tolerance: float) -> float:
    value = complex(value)
    if not np.isfinite(value.real) or not np.isfinite(value.imag):
        raise FloatingPointError(f"{label} is not finite: {value}.")
    scale = max(1.0, abs(value.real))
    if abs(value.imag) > tolerance * scale:
        raise FloatingPointError(
            f"{label} has an excessive imaginary residue {value.imag:.3e}."
        )
    return float(value.real)


def _checked_trace(value: complex, *, tolerance: float) -> float:
    trace = _checked_real(value, label="LPDO trace", tolerance=tolerance)
    if trace <= np.finfo(float).tiny:
        raise FloatingPointError(f"LPDO trace must be positive, got {trace}.")
    return trace


def lpdo_trace(
    cores: Sequence[Array], *, imaginary_tolerance: float = 1.0e-9
) -> float:
    """Return ``Tr(S S^dagger) = <S|S>`` without forming ``rho``."""
    validate_lpdo(cores)
    environment = np.ones((1, 1), dtype=np.complex128)
    for core in cores:
        environment = _left_transfer(environment, np.asarray(core))
    return _checked_trace(complex(environment[0, 0]), tolerance=imaginary_tolerance)


def _raw_system_energy(
    cores: Sequence[Array],
    right: Sequence[Array],
    *,
    system_jx: float,
    system_jy: float,
    system_jz: float,
) -> complex:
    """Contract the unnormalized configured nearest-neighbor energy."""
    if len(cores) < 2:
        return 0.0 + 0.0j
    left = np.ones((1, 1), dtype=np.complex128)
    energy = 0.0 + 0.0j
    for site in range(len(cores) - 1):
        first = np.asarray(cores[site])
        second = np.asarray(cores[site + 1])
        for coefficient, pauli in (
            (system_jx, X),
            (system_jy, Y),
            (system_jz, Z),
        ):
            if coefficient == 0.0:
                continue
            carrier = _left_transfer(left, first, pauli)
            carrier = _left_transfer(carrier, second, pauli)
            energy += coefficient * _close(carrier, right[site + 2])
        left = _left_transfer(left, first)
    return complex(energy)


def xx_yy_energy(
    cores: Sequence[Array], *, imaginary_tolerance: float = 1.0e-8
) -> float:
    """Return ``sum_i <X_i X_{i+1} + Y_i Y_{i+1}>``."""
    validate_lpdo(cores)
    right = _right_trace_environments(cores)
    trace_value = complex(right[0][0, 0])
    trace = _checked_trace(trace_value, tolerance=imaginary_tolerance)
    value = _raw_system_energy(
        cores,
        right,
        system_jx=1.0,
        system_jy=1.0,
        system_jz=0.0,
    ) / trace_value
    return _checked_real(value, label="XX+YY energy", tolerance=imaginary_tolerance)


def _validated_zz_support(
    length: int,
    center: int | None,
    distances: Sequence[int] | None,
) -> tuple[int, tuple[int, ...]]:
    if center is None:
        center = (length - 1) // 2
    center = int(center)
    if not 0 <= center < length:
        raise ValueError(f"Central site {center} is outside a length-{length} chain.")
    if distances is None:
        selected = tuple(range(1, length - center))
    else:
        selected = tuple(int(distance) for distance in distances)
    if len(set(selected)) != len(selected):
        raise ValueError("ZZ distances must not contain duplicates.")
    for distance in selected:
        if distance < 1 or center + distance >= length:
            raise ValueError(
                f"ZZ distance {distance} from site {center} is outside the chain."
            )
    return center, selected


def _raw_central_zz(
    cores: Sequence[Array],
    right: Sequence[Array],
    *,
    center: int,
    distances: Sequence[int],
) -> np.ndarray:
    if not distances:
        return np.empty(0, dtype=np.complex128)
    targets = {center + int(distance): position for position, distance in enumerate(distances)}
    left = np.ones((1, 1), dtype=np.complex128)
    for site in range(center):
        left = _left_transfer(left, np.asarray(cores[site]))
    carrier = _left_transfer(left, np.asarray(cores[center]), Z)
    values = np.empty(len(distances), dtype=np.complex128)
    for site in range(center + 1, len(cores)):
        if site in targets:
            closed = _left_transfer(carrier, np.asarray(cores[site]), Z)
            values[targets[site]] = _close(closed, right[site + 1])
        carrier = _left_transfer(carrier, np.asarray(cores[site]))
    return values


def central_zz_correlations(
    cores: Sequence[Array],
    *,
    center: int | None = None,
    distances: Sequence[int] | None = None,
    imaginary_tolerance: float = 1.0e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(<r>, <Z_center Z_(center+r)>)`` for selected distances."""
    validate_lpdo(cores)
    center, selected = _validated_zz_support(len(cores), center, distances)
    right = _right_trace_environments(cores)
    trace_value = complex(right[0][0, 0])
    _checked_trace(trace_value, tolerance=imaginary_tolerance)
    values = _raw_central_zz(
        cores,
        right,
        center=center,
        distances=selected,
    ) / trace_value
    maximum_imaginary = float(np.max(np.abs(values.imag), initial=0.0))
    scale = max(1.0, float(np.max(np.abs(values.real), initial=0.0)))
    if maximum_imaginary > imaginary_tolerance * scale:
        raise FloatingPointError(
            "ZZ correlations have an excessive imaginary residue: "
            f"{maximum_imaginary:.3e}."
        )
    return np.asarray(selected, dtype=np.int64), np.ascontiguousarray(values.real)


def measure_lpdo(
    cores: Sequence[Array],
    *,
    center: int | None = None,
    distances: Sequence[int] | None = None,
    imaginary_tolerance: float = 1.0e-8,
    system_jx: float = 1.0,
    system_jy: float = 1.0,
    system_jz: float = 0.0,
) -> LPDOObservableResult:
    """Measure trace, configured system energy, and central ZZ correlations."""
    validate_lpdo(cores)
    center, selected = _validated_zz_support(len(cores), center, distances)
    right = _right_trace_environments(cores)
    trace_value = complex(right[0][0, 0])
    trace = _checked_trace(trace_value, tolerance=imaginary_tolerance)
    energy_value = _raw_system_energy(
        cores,
        right,
        system_jx=float(system_jx),
        system_jy=float(system_jy),
        system_jz=float(system_jz),
    ) / trace_value
    zz_values = _raw_central_zz(
        cores,
        right,
        center=center,
        distances=selected,
    ) / trace_value
    energy = _checked_real(
        energy_value,
        label="system energy",
        tolerance=imaginary_tolerance,
    )
    maximum_imaginary = max(
        abs(trace_value.imag),
        abs(energy_value.imag),
        float(np.max(np.abs(zz_values.imag), initial=0.0)),
    )
    scale = max(
        1.0,
        abs(trace),
        abs(energy),
        float(np.max(np.abs(zz_values.real), initial=0.0)),
    )
    if maximum_imaginary > imaginary_tolerance * scale:
        raise FloatingPointError(
            "LPDO observables have an excessive imaginary residue: "
            f"{maximum_imaginary:.3e}."
        )
    return LPDOObservableResult(
        trace=trace,
        energy=energy,
        zz_distances=np.asarray(selected, dtype=np.int64),
        zz_correlations=np.ascontiguousarray(zz_values.real),
        maximum_imaginary_residue=float(maximum_imaginary),
    )


def _one_site_reduced_density(
    left: Array,
    core: Array,
    right: Array,
) -> Array:
    # Output order is rho[ket, bra].
    return np.ascontiguousarray(
        np.einsum(
            "ab,arpq,bsuq,rs->pu",
            left,
            core,
            core.conj(),
            right,
            optimize="greedy",
        )
    )


def _adjacent_two_site_reduced_density(
    left: Array,
    first: Array,
    second: Array,
    right: Array,
) -> Array:
    # Keep the two physical ket/bra indices open while tracing both q legs.
    first_open = np.einsum(
        "ab,ampq,bnuq->mnpu",
        left,
        first,
        first.conj(),
        optimize="greedy",
    )
    reduced = np.einsum(
        "mnpu,mrvk,nswk,rs->pvuw",
        first_open,
        second,
        second.conj(),
        right,
        optimize="greedy",
    )
    return np.ascontiguousarray(reduced.reshape(4, 4))


def one_site_reduced_density_matrices(cores: Sequence[Array]) -> tuple[Array, ...]:
    """Return all normalized one-site reduced density matrices."""
    validate_lpdo(cores)
    right = _right_trace_environments(cores)
    trace = _checked_trace(complex(right[0][0, 0]), tolerance=1.0e-9)
    left = np.ones((1, 1), dtype=np.complex128)
    reduced = []
    for site, core in enumerate(cores):
        core = np.asarray(core)
        reduced.append(_one_site_reduced_density(left, core, right[site + 1]) / trace)
        left = _left_transfer(left, core)
    return tuple(reduced)


def adjacent_two_site_reduced_density_matrices(
    cores: Sequence[Array],
    *,
    bonds: Sequence[int] | None = None,
) -> dict[int, Array]:
    """Return normalized RDMs for selected adjacent bonds.

    A bond is named by its left site.  By default every adjacent bond is
    returned.  Passing an explicit subset is useful for cheap monitoring of a
    long production run.
    """
    validate_lpdo(cores)
    if bonds is None:
        selected = tuple(range(len(cores) - 1))
    else:
        selected = tuple(sorted(set(int(bond) for bond in bonds)))
    for bond in selected:
        if not 0 <= bond < len(cores) - 1:
            raise ValueError(f"Adjacent bond {bond} is outside the chain.")
    selected_set = set(selected)
    right = _right_trace_environments(cores)
    trace = _checked_trace(complex(right[0][0, 0]), tolerance=1.0e-9)
    left = np.ones((1, 1), dtype=np.complex128)
    reduced: dict[int, Array] = {}
    for site, core in enumerate(cores):
        core = np.asarray(core)
        if site in selected_set:
            reduced[site] = _adjacent_two_site_reduced_density(
                left,
                core,
                np.asarray(cores[site + 1]),
                right[site + 2],
            ) / trace
        left = _left_transfer(left, core)
    return reduced


def _matrix_diagnostics(matrix: Array) -> tuple[float, float, float, bool]:
    finite = bool(np.all(np.isfinite(matrix)))
    if not finite:
        return float("nan"), float("inf"), float("inf"), False
    norm = float(np.linalg.norm(matrix))
    hermiticity = float(
        np.linalg.norm(matrix - matrix.conj().T)
        / max(norm, np.finfo(float).tiny)
    )
    hermitian = 0.5 * (matrix + matrix.conj().T)
    minimum_eigenvalue = float(np.linalg.eigvalsh(hermitian)[0])
    trace_defect = float(abs(complex(np.trace(matrix)) - 1.0))
    return minimum_eigenvalue, hermiticity, trace_defect, True


def local_physicality_report(
    cores: Sequence[Array],
    *,
    two_site_bonds: Sequence[int] | None = None,
    tolerance: float = 1.0e-10,
) -> LocalPhysicalityDiagnostic:
    """Check all one-site and selected adjacent two-site reduced states.

    ``two_site_bonds=None`` checks every adjacent pair.  For a low-overhead
    production monitor, pass a representative subset such as the two edge
    bonds and the central bond.
    """
    validate_lpdo(cores)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("The physicality tolerance must be nonnegative.")
    if two_site_bonds is None:
        selected = tuple(range(len(cores) - 1))
    else:
        selected = tuple(sorted(set(int(bond) for bond in two_site_bonds)))
    for bond in selected:
        if not 0 <= bond < len(cores) - 1:
            raise ValueError(f"Adjacent bond {bond} is outside the chain.")
    selected_set = set(selected)

    right = _right_trace_environments(cores)
    trace_value = complex(right[0][0, 0])
    trace_imaginary = float(abs(trace_value.imag))
    trace = _checked_trace(trace_value, tolerance=max(tolerance, 1.0e-12))
    left = np.ones((1, 1), dtype=np.complex128)
    one_eigenvalues: list[float] = []
    two_eigenvalues: list[float] = []
    one_hermiticity: list[float] = []
    two_hermiticity: list[float] = []
    one_trace_defects: list[float] = []
    two_trace_defects: list[float] = []
    isometry_defects: list[float] = []
    all_finite = True

    for site, core in enumerate(cores):
        core = np.asarray(core)
        one_rdm = _one_site_reduced_density(left, core, right[site + 1]) / trace
        eigenvalue, hermiticity, trace_defect, finite = _matrix_diagnostics(one_rdm)
        one_eigenvalues.append(eigenvalue)
        one_hermiticity.append(hermiticity)
        one_trace_defects.append(trace_defect)
        all_finite &= finite

        if site in selected_set:
            two_rdm = _adjacent_two_site_reduced_density(
                left,
                core,
                np.asarray(cores[site + 1]),
                right[site + 2],
            ) / trace
            eigenvalue, hermiticity, trace_defect, finite = _matrix_diagnostics(two_rdm)
            two_eigenvalues.append(eigenvalue)
            two_hermiticity.append(hermiticity)
            two_trace_defects.append(trace_defect)
            all_finite &= finite

        left = _left_transfer(left, core)
        if site < len(cores) - 1:
            identity = np.eye(left.shape[0], dtype=np.complex128)
            isometry_defects.append(
                float(np.linalg.norm(left - identity) / np.sqrt(left.shape[0]))
            )

    minimum_local = min((*one_eigenvalues, *two_eigenvalues), default=float("nan"))
    maximum_one_hermiticity = max(one_hermiticity, default=0.0)
    maximum_two_hermiticity = max(two_hermiticity, default=0.0)
    maximum_one_trace = max(one_trace_defects, default=0.0)
    maximum_two_trace = max(two_trace_defects, default=0.0)
    maximum_isometry = max(isometry_defects, default=0.0)
    passed = bool(
        all_finite
        and trace > 0.0
        and trace_imaginary <= tolerance * max(1.0, abs(trace))
        and minimum_local >= -tolerance
        and maximum_one_hermiticity <= tolerance
        and maximum_two_hermiticity <= tolerance
        and maximum_one_trace <= tolerance
        and maximum_two_trace <= tolerance
    )
    return LocalPhysicalityDiagnostic(
        trace=trace,
        trace_imaginary_residue=trace_imaginary,
        all_finite=all_finite,
        one_site_minimum_eigenvalues=tuple(one_eigenvalues),
        two_site_bonds=selected,
        two_site_minimum_eigenvalues=tuple(two_eigenvalues),
        minimum_local_eigenvalue=float(minimum_local),
        maximum_one_site_hermiticity_defect=float(maximum_one_hermiticity),
        maximum_two_site_hermiticity_defect=float(maximum_two_hermiticity),
        maximum_one_site_trace_defect=float(maximum_one_trace),
        maximum_two_site_trace_defect=float(maximum_two_trace),
        maximum_left_environment_isometry_defect=float(maximum_isometry),
        tolerance=float(tolerance),
        passed=passed,
    )


def _lpdo_transpose_mpo(cores: Sequence[Array]) -> qtn.MatrixProductOperator:
    """View ``S.T`` as a rectangular MPO without copying LPDO core data."""
    arrays = []
    for site, core in enumerate(cores):
        # S.T maps the target's physical index p to the LPDO mixedness q.
        array = np.asarray(core).transpose(0, 1, 3, 2)
        if len(cores) == 1:
            array = array[0, 0]
        elif site == 0:
            array = array[0]
        elif site == len(cores) - 1:
            array = array[:, 0]
        arrays.append(array)
    return qtn.MatrixProductOperator(
        arrays,
        shape="lrud",
        site_tag_id="I{}",
        upper_ind_id="k{}",
        lower_ind_id="b{}",
    )


def ground_state_fidelity(
    cores: Sequence[Array],
    ground_state: qtn.MatrixProductState,
    *,
    max_bond: int,
    max_bond_oversample: int | None = None,
    cutoff: float = 1.0e-12,
    cutoff_oversample: float | None = None,
    trace: float | None = None,
    imaginary_tolerance: float = 1.0e-8,
) -> GroundStateFidelityDiagnostic:
    """Estimate ``<psi|rho|psi> / (Tr(rho) <psi|psi>)`` without ``rho``.

    The numerator is ``||S^dagger |psi>||**2``.  Directly forming that state
    has spatial bond ``chi_rho * D_psi``; instead this routine applies the
    rectangular MPO with Quimb's zip-up-first compression.  Thus ``max_bond``
    is an independent fidelity-contraction bond and should be convergence
    checked.  The implementation applies ``S.T`` to ``conj(psi)``, whose norm
    is identical, so the large LPDO cores need not be conjugate-copied.
    """
    validate_lpdo(cores)
    if ground_state.L != len(cores):
        raise ValueError(
            f"Ground-state length {ground_state.L} does not match LPDO length {len(cores)}."
        )
    for site in range(ground_state.L):
        if ground_state.phys_dim(site) != 2:
            raise ValueError(
                f"Ground-state site {site} has physical dimension "
                f"{ground_state.phys_dim(site)} rather than 2."
            )
    max_bond = int(max_bond)
    if max_bond < 1:
        raise ValueError("The fidelity contraction bond must be positive.")
    if max_bond_oversample is None:
        max_bond_oversample = max_bond + max(16, max_bond // 2)
    max_bond_oversample = int(max_bond_oversample)
    if max_bond_oversample < max_bond:
        raise ValueError("The fidelity oversample bond cannot be below max_bond.")
    if not np.isfinite(cutoff) or cutoff < 0.0:
        raise ValueError("The fidelity cutoff must be nonnegative.")
    if cutoff_oversample is None:
        cutoff_oversample = min(float(cutoff), 1.0e-13)
    if not np.isfinite(cutoff_oversample) or cutoff_oversample < 0.0:
        raise ValueError("The fidelity oversample cutoff must be nonnegative.")

    if trace is None:
        trace_real = lpdo_trace(cores, imaginary_tolerance=imaginary_tolerance)
    else:
        trace_real = _checked_trace(complex(trace), tolerance=imaginary_tolerance)
    target_norm_value = complex(ground_state.H @ ground_state)
    target_norm = _checked_trace(target_norm_value, tolerance=imaginary_tolerance)

    if len(cores) == 1:
        # Quimb's 1D zip-up routine expects at least one spatial bond.
        target_dense = np.asarray(ground_state.to_dense()).reshape(2)
        projected_dense = np.asarray(cores[0])[0, 0].T @ target_dense.conj()
        numerator_value = complex(np.vdot(projected_dense, projected_dense))
        output_max_bond = 1
    else:
        transpose_mpo = _lpdo_transpose_mpo(cores)
        projected = ground_state.conj().gate_with_mpo(
            transpose_mpo,
            method="zipup-first",
            max_bond=max_bond,
            max_bond_oversample=max_bond_oversample,
            cutoff=float(cutoff),
            cutoff_oversample=float(cutoff_oversample),
            optimize="greedy",
        )
        numerator_value = complex(projected.H @ projected)
        output_max_bond = int(projected.max_bond())
    numerator = _checked_real(
        numerator_value,
        label="ground-state fidelity numerator",
        tolerance=imaginary_tolerance,
    )
    if numerator < -imaginary_tolerance:
        raise FloatingPointError(f"Fidelity numerator is negative: {numerator}.")
    fidelity = numerator / (trace_real * target_norm)
    raw_product_bond = max(
        int(np.asarray(core).shape[1]) for core in cores[:-1]
    ) if len(cores) > 1 else 1
    raw_product_bond *= int(ground_state.max_bond()) if ground_state.L > 1 else 1
    return GroundStateFidelityDiagnostic(
        fidelity=float(fidelity),
        numerator=float(numerator),
        trace=float(trace_real),
        target_norm_squared=float(target_norm),
        output_max_bond=output_max_bond,
        configured_max_bond=max_bond,
        configured_oversample_bond=max_bond_oversample,
        raw_product_bond_upper_bound=int(raw_product_bond),
        cutoff=float(cutoff),
        cutoff_oversample=float(cutoff_oversample),
        maximum_imaginary_residue=float(
            max(abs(target_norm_value.imag), abs(numerator_value.imag))
        ),
    )


__all__ = (
    "GroundStateFidelityDiagnostic",
    "LPDOObservableResult",
    "LocalPhysicalityDiagnostic",
    "adjacent_two_site_reduced_density_matrices",
    "central_zz_correlations",
    "ground_state_fidelity",
    "local_physicality_report",
    "lpdo_trace",
    "measure_lpdo",
    "one_site_reduced_density_matrices",
    "xx_yy_energy",
)
