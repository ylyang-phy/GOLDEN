"""Shared system Hamiltonian and channel-factor construction.

The sequential LPDO code historically imported these helpers from the now
removed ``algorithm_alt_cpu_mpo`` package.  This module keeps the surviving
implementation self-contained and, importantly, makes the Pauli couplings in

    H_S = sum_i (Jx X_i X_{i+1} + Jy Y_i Y_{i+1} + Jz Z_i Z_{i+1})
          + sum_i (hx X_i + hy Y_i + hz Z_i)

explicit.  The system--bath scale ``alpha`` remains independent of these
three system couplings.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import numpy as np
import quimb.tensor as qtn
from scipy.linalg import expm


Array = np.ndarray
MPOCores = list[Array]

I2 = np.eye(2, dtype=np.complex128)
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
XX = np.kron(X, X)
YY = np.kron(Y, Y)
ZZ = np.kron(Z, Z)
XX_PLUS_YY = XX + YY


class ChannelConfig(Protocol):
    L: int
    tau: float
    time_half_width: float
    alpha: float
    filter_a: float
    filter_b: float
    filter_delta_a: float
    filter_delta_b: float
    factor_cutoff: float
    factor_workers: int
    system_jx: float
    system_jy: float
    system_jz: float
    system_hx: float
    system_hy: float
    system_hz: float
    ground_state_bond: int


def midpoint_times(config: ChannelConfig) -> np.ndarray:
    count = int(round(2.0 * config.time_half_width / config.tau))
    return (
        -config.time_half_width
        + (np.arange(count, dtype=float) + 0.5) * config.tau
    )


def complex_filter(times: np.ndarray, config: ChannelConfig) -> np.ndarray:
    """Evaluate the complex difference-of-Gaussians filter."""

    times = np.asarray(times, dtype=float)
    numerator = (
        np.exp(
            -(config.filter_delta_a**2) * times**2 / 4.0
            + 1.0j * config.filter_a * times
        )
        - np.exp(
            -(config.filter_delta_b**2) * times**2 / 4.0
            + 1.0j * config.filter_b * times
        )
    )
    values = np.empty(times.shape, dtype=np.complex128)
    zero = times == 0.0
    values[zero] = (config.filter_a - config.filter_b) / (2.0 * np.pi)
    values[~zero] = numerator[~zero] / (2.0j * np.pi * times[~zero])
    return values


def _system_field_hamiltonian(config: ChannelConfig) -> Array:
    """Return the one-site field Hamiltonian in the Pauli convention."""

    return (
        float(getattr(config, "system_hx", 0.0)) * X
        + float(getattr(config, "system_hy", 0.0)) * Y
        + float(getattr(config, "system_hz", 0.0)) * Z
    )


def system_bond_hamiltonian(
    config: ChannelConfig, left_site: int | None = None
) -> Array:
    """Return one bond term whose sum is the configured open Hamiltonian.

    Onsite fields are shared equally by the two adjacent bond terms in the
    bulk and assigned fully to the only adjacent bond at either boundary.
    This lets the existing ordered-bond Strang sequence handle mixed fields
    without introducing a separate compressed global unitary.
    """

    interaction = (
        float(config.system_jx) * XX
        + float(config.system_jy) * YY
        + float(config.system_jz) * ZZ
    )
    field = _system_field_hamiltonian(config)
    if not np.any(field):
        return interaction
    if left_site is None:
        raise ValueError("left_site is required when onsite fields are nonzero.")
    left_site = int(left_site)
    if not 0 <= left_site < config.L - 1:
        raise ValueError("The requested Hamiltonian bond is outside the chain.")
    left_weight = 1.0 if left_site == 0 else 0.5
    right_weight = 1.0 if left_site == config.L - 2 else 0.5
    return (
        interaction
        + left_weight * np.kron(field, I2)
        + right_weight * np.kron(I2, field)
    )


def _mpo_bond(mpo: qtn.MatrixProductOperator, left_site: int) -> str:
    bonds = tuple(mpo[left_site].bonds(mpo[left_site + 1]))
    if len(bonds) != 1:
        raise ValueError(f"Expected one MPO bond after site {left_site}.")
    return bonds[0]


def quimb_to_cores(mpo: qtn.MatrixProductOperator) -> MPOCores:
    """Return open MPO cores ordered as ``(left,right,output,input)``."""

    if mpo.cyclic:
        raise ValueError("Only open-boundary MPOs are supported.")
    cores: MPOCores = []
    for site, tensor in enumerate(mpo):
        indices: list[str] = []
        if site > 0:
            indices.append(_mpo_bond(mpo, site - 1))
        if site < mpo.L - 1:
            indices.append(_mpo_bond(mpo, site))
        indices.extend((mpo.upper_ind(site), mpo.lower_ind(site)))
        array = np.asarray(tensor.transpose(*indices).data)
        if site == 0:
            array = array[None, ...]
        if site == mpo.L - 1:
            array = array[:, None, ...]
        cores.append(np.ascontiguousarray(array, dtype=np.complex128))
    return cores


def build_system_free_cores(
    config: ChannelConfig, *, duration: float | None = None
) -> MPOCores:
    """Build one ordered-bond Strang step of the configured system model."""

    if duration is None:
        duration = config.tau
    duration = float(duration)
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("System-evolution duration must be finite and positive.")
    unitary = qtn.MPO_identity(config.L, phys_dim=2, dtype=np.complex128)
    pairs = tuple((site, site + 1) for site in range(config.L - 1))
    sequence = (
        tuple((pair, duration / 2.0) for pair in pairs[:-1])
        + ((pairs[-1], duration),)
        + tuple((pair, duration / 2.0) for pair in reversed(pairs[:-1]))
    )
    has_fields = bool(np.any(_system_field_hamiltonian(config)))
    gate_cache: dict[tuple[int, float], Array] = {}
    for pair, gate_duration in sequence:
        # Preserve the old shared-gate path exactly when fields vanish.  With
        # fields, boundary weights make the bond Hamiltonians site dependent.
        key = (pair[0] if has_fields else -1, float(gate_duration))
        if key not in gate_cache:
            gate_cache[key] = expm(
                -1.0j
                * float(gate_duration)
                * system_bond_hamiltonian(
                    config, pair[0] if has_fields else None
                )
            )
        unitary.gate_upper_(
            gate_cache[key].reshape(2, 2, 2, 2),
            pair,
            contract="split",
            cutoff=config.factor_cutoff,
        )
    unitary.fuse_multibonds_()
    return quimb_to_cores(unitary)


def interaction_half_gate(amplitude: complex, config: ChannelConfig) -> Array:
    quadrature = float(np.real(amplitude)) * X + float(np.imag(amplitude)) * Y
    hamiltonian = float(config.alpha) * np.kron(Z, quadrature)
    return expm(-0.5j * config.tau * hamiltonian)


def _split_paired_operator_core(
    paired_core: Array, cutoff: float
) -> tuple[Array, Array]:
    left, right = paired_core.shape[:2]
    tensor = paired_core.reshape(left, right, 2, 2, 2, 2)
    matrix = tensor.transpose(0, 2, 4, 1, 3, 5).reshape(left * 4, right * 4)
    u, singular, vh = np.linalg.svd(matrix, full_matrices=False)
    if singular.size:
        keep = max(1, int(np.count_nonzero(singular > cutoff * singular[0])))
    else:
        keep = 1
    u = u[:, :keep]
    right_factor = singular[:keep, None] * vh[:keep]
    system_core = u.reshape(left, 2, 2, keep).transpose(0, 3, 1, 2)
    bath_core = right_factor.reshape(keep, right, 2, 2)
    return np.ascontiguousarray(system_core), np.ascontiguousarray(bath_core)


def build_trotter_factor(
    system_free_cores: Sequence[Array],
    amplitude: complex,
    config: ChannelConfig,
) -> MPOCores:
    """Build one exact-in-factor-bond system--bath Strang factor."""

    gate = interaction_half_gate(amplitude, config)
    interleaved: MPOCores = []
    for system_core in system_free_cores:
        system_core = np.asarray(system_core)
        left, right = system_core.shape[:2]
        paired = (
            system_core[:, :, :, None, :, None]
            * I2[None, None, None, :, None, :]
        ).reshape(left, right, 4, 4)
        sandwiched = np.einsum(
            "oa,lrab,bi->lroi", gate, paired, gate, optimize=True
        )
        system_site, bath_site = _split_paired_operator_core(
            sandwiched, config.factor_cutoff
        )
        interleaved.extend((system_site, bath_site))
    return interleaved


def build_trotter_factors(
    amplitudes: Sequence[complex], config: ChannelConfig
) -> list[MPOCores]:
    """Build the independent time factors, optionally in CPU threads."""

    system_free = build_system_free_cores(config)
    values = tuple(complex(value) for value in amplitudes)
    workers = min(int(config.factor_workers), len(values))

    def build(value: complex) -> MPOCores:
        return build_trotter_factor(system_free, value, config)

    if workers <= 1:
        return [build(value) for value in values]
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="trotter-factor-cpu"
    ) as executor:
        return list(executor.map(build, values))


def build_system_mpo(config: ChannelConfig) -> qtn.MatrixProductOperator:
    """Build the configured open-chain Hamiltonian as a Quimb MPO."""

    builder = qtn.SpinHam1D(S=0.5, cyclic=False)
    # SpinHam1D uses sigma/2, whereas the public coefficients multiply Pauli.
    builder += 4.0 * float(config.system_jx), "X", "X"
    builder += 4.0 * float(config.system_jy), "Y", "Y"
    builder += 4.0 * float(config.system_jz), "Z", "Z"
    builder += 2.0 * float(getattr(config, "system_hx", 0.0)), "X"
    builder += 2.0 * float(getattr(config, "system_hy", 0.0)), "Y"
    builder += 2.0 * float(getattr(config, "system_hz", 0.0)), "Z"
    return builder.build_mpo(config.L)


def exact_xx_ground_energy(length: int, *, coupling: float = 1.0) -> float:
    """Exact open XX energy for equal X/Y Pauli couplings."""

    if length < 2 or length % 2:
        raise ValueError("The half-filled reference requires even L >= 2.")
    single_particle = 4.0 * float(coupling) * np.cos(
        np.pi * np.arange(1, length + 1) / (length + 1)
    )
    return float(np.sum(np.sort(single_particle)[: length // 2]))


def ground_energy_reference(config: Any) -> float:
    """Return the configured diagnostic ground-energy reference."""

    supplied = getattr(config, "ground_energy_reference", None)
    if supplied is not None:
        return float(supplied)
    if (
        np.isclose(config.system_jx, config.system_jy)
        and np.isclose(config.system_jz, 0.0)
        and np.isclose(getattr(config, "system_hx", 0.0), 0.0)
        and np.isclose(getattr(config, "system_hy", 0.0), 0.0)
        and np.isclose(getattr(config, "system_hz", 0.0), 0.0)
    ):
        return exact_xx_ground_energy(config.L, coupling=config.system_jx)
    raise ValueError(
        "A DMRG ground_energy_reference is required for this system model."
    )


@dataclass
class GroundStateResult:
    state: qtn.MatrixProductState
    energy: float
    exact_energy: float
    variance: float
    converged: bool
    sweep_energies: np.ndarray


def find_ground_state(config: ChannelConfig) -> GroundStateResult:
    """Find and verify the configured open-chain ground state with DMRG."""

    hamiltonian = build_system_mpo(config)
    initial = qtn.MPS_rand_state(
        config.L,
        bond_dim=min(32, config.ground_state_bond),
        phys_dim=2,
        dtype="complex128",
        normalize=True,
        seed=17,
    )
    bond_dims = tuple(
        sorted(
            {
                min(32, config.ground_state_bond),
                min(64, config.ground_state_bond),
                config.ground_state_bond,
            }
        )
    )
    dmrg = qtn.DMRG2(
        hamiltonian,
        bond_dims=bond_dims,
        cutoffs=(1.0e-10, 1.0e-12, 1.0e-13),
        p0=initial,
    )
    converged = bool(dmrg.solve(tol=1.0e-11, max_sweeps=12, verbosity=0))
    state = dmrg.state
    state.normalize()
    norm = float(np.real(state.H @ state))
    h_state = hamiltonian.apply(state, compress=False)
    energy = float(np.real((state.H @ h_state) / norm))
    energy_squared = float(np.real((h_state.H @ h_state) / norm))
    return GroundStateResult(
        state=state,
        energy=energy,
        exact_energy=ground_energy_reference(config),
        variance=max(0.0, energy_squared - energy**2),
        converged=converged,
        sweep_energies=np.real(np.asarray(dmrg.energies)),
    )


def _mps_bond(psi: qtn.MatrixProductState, left_site: int) -> str:
    bonds = tuple(psi[left_site].bonds(psi[left_site + 1]))
    if len(bonds) != 1:
        raise ValueError(f"Expected one MPS bond after site {left_site}.")
    return bonds[0]


def mps_to_cores(psi: qtn.MatrixProductState) -> list[Array]:
    """Return open MPS cores ordered as ``(left,right,physical)``."""

    if psi.cyclic:
        raise ValueError("Only open-boundary MPSs are supported.")
    cores: list[Array] = []
    for site, tensor in enumerate(psi):
        indices: list[str] = []
        if site > 0:
            indices.append(_mps_bond(psi, site - 1))
        if site < psi.L - 1:
            indices.append(_mps_bond(psi, site))
        indices.append(psi.site_ind(site))
        array = np.asarray(tensor.transpose(*indices).data)
        if site == 0:
            array = array[None, ...]
        if site == psi.L - 1:
            array = array[:, None, ...]
        cores.append(np.ascontiguousarray(array, dtype=np.complex128))
    return cores


__all__ = (
    "GroundStateResult",
    "I2",
    "X",
    "XX",
    "XX_PLUS_YY",
    "Y",
    "YY",
    "Z",
    "ZZ",
    "build_system_free_cores",
    "build_system_mpo",
    "build_trotter_factor",
    "build_trotter_factors",
    "complex_filter",
    "exact_xx_ground_energy",
    "find_ground_state",
    "ground_energy_reference",
    "interaction_half_gate",
    "midpoint_times",
    "mps_to_cores",
    "quimb_to_cores",
    "system_bond_hamiltonian",
)
