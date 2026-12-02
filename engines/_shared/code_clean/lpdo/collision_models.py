"""Gate definitions for the boundary-reset XXZ and Rydberg benchmarks.

Pauli matrices, open boundaries, and zero-based stored sites are used.
XXZ: https://arxiv.org/html/2502.06731v1, Eqs. (1)-(5).
Rydberg: https://arxiv.org/html/2603.24225v1, Eqs. (2),(3),(S3).
The even-L XXZ schedule and the explicit distribution of onsite Rydberg
fields over bonds are specified in notes/lpdo/benchmark_plan_xxz_reset_rydberg.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.linalg import expm


I = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.diag([1, -1]).astype(np.complex128)
N = (I - Z) / 2
MODEL_VERSION = "collision_lpdo_v1"


@dataclass(frozen=True)
class CollisionConfig:
    model: str
    L: int = 4
    delta: float = 0.5
    lam: float = 1.3
    z: complex = 1.0 + 0j
    w: complex = 0.4 + 0j
    omega: float = 1.0
    V: float = 2.0
    gamma: float = 3.0
    collision_time: float = 1.25
    substeps: int = 10
    chi_spatial: int = 100
    chi_kraus: int = 20
    cutoff: float = 1e-6
    spatial_sweeps: int = 2
    mixedness_method: str = "svd"
    hooi_max_sweeps: int = 2
    hooi_relative_tolerance: float = 1e-7
    two_site_sweeps: int = 1
    two_site_iterations: int = 10
    two_site_tolerance: float = 1e-10
    two_site_workspace_gib: float = 16.0
    initial: str = "auto"
    device: str = "cpu"
    dtype: str = "complex128"

    def validate(self):
        if self.model not in ("xxz_reset", "rydberg"):
            raise ValueError("model must be xxz_reset or rydberg")
        for name, lower in (("L", 2), ("substeps", 1), ("chi_spatial", 1),
                            ("chi_kraus", 1), ("spatial_sweeps", 1), ("hooi_max_sweeps", 0),
                            ("two_site_sweeps", 1), ("two_site_iterations", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < lower:
                raise ValueError(f"{name} must be an integer >= {lower}")
        for name in ("delta", "lam", "omega", "V", "gamma", "collision_time", "cutoff"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not -1 < self.delta < 1 or self.lam <= 0:
            raise ValueError("The implemented XXZ easy-plane gate requires -1 < delta < 1 and lambda > 0")
        if self.gamma < 0 or self.collision_time <= 0 or not 0 <= self.cutoff < 1:
            raise ValueError("Require gamma >= 0, collision_time > 0 and 0 <= cutoff < 1")
        for spinor in (self.z, self.w):
            if not np.isfinite(spinor):
                raise ValueError("Boundary spinor parameters must be finite")
        if self.initial not in ("auto", "zero", "neel", "mixed"):
            raise ValueError("initial must be auto, zero, neel, or mixed")
        if self.dtype not in ("complex64", "complex128"):
            raise ValueError("dtype must be complex64 or complex128")
        if self.mixedness_method not in ("svd", "hooi", "two_site"):
            raise ValueError("mixedness_method must be svd, hooi, or two_site")
        if not math.isfinite(self.hooi_relative_tolerance) or self.hooi_relative_tolerance < 0:
            raise ValueError("hooi_relative_tolerance must be finite and nonnegative")
        if not math.isfinite(self.two_site_tolerance) or self.two_site_tolerance < 0:
            raise ValueError("two_site_tolerance must be finite and nonnegative")
        if not math.isfinite(self.two_site_workspace_gib) or self.two_site_workspace_gib <= 0:
            raise ValueError("two_site_workspace_gib must be finite and positive")

    @property
    def initial_state(self):
        if self.initial != "auto":
            return self.initial
        return "neel" if self.model == "xxz_reset" else "zero"

    @property
    def g_bath(self):
        return math.sqrt(self.gamma / self.collision_time)

    def metadata(self):
        result = asdict(self)
        for name in ("z", "w"):
            value = complex(result[name])
            result[name] = [value.real, value.imag]
        result.update(version=MODEL_VERSION, initial_state=self.initial_state,
                      basis="Pauli Z|0>=|0>; paired physical index=2*system+bath",
                      boundary_conditions="open", site_indexing="zero_based",
                      cutoff_semantics="singular_value > cutoff * largest_singular_value",
                      spatial_method="exact_layered_two_site_dmrg_v1",
                      spatial_initialization="zipup_svd_v1",
                      kraus_method={"svd": "sequential_canonical_svd", "hooi": "variational_hooi",
                                    "two_site": "two_site_joint_auxiliary_bures"}[self.mixedness_method],
                      rydberg_field_allocation="Omega X_i / number_of_incident_bonds",
                      bath_reset="boundary_only" if self.model == "xxz_reset" else "once_after_all_substeps",
                      source=("https://arxiv.org/html/2502.06731v1" if self.model == "xxz_reset"
                              else "https://arxiv.org/html/2603.24225v1"))
        if self.mixedness_method == "svd":
            # Keep existing SVD configurations/checkpoints exactly compatible.
            for name in ("mixedness_method", "hooi_max_sweeps", "hooi_relative_tolerance"):
                result.pop(name)
        if self.mixedness_method != "two_site":
            # New controls must not invalidate existing SVD/HOOI checkpoints.
            for name in ("two_site_sweeps", "two_site_iterations", "two_site_tolerance",
                         "two_site_workspace_gib"):
                result.pop(name)
        else:
            for name in ("hooi_max_sweeps", "hooi_relative_tolerance"):
                result.pop(name)
            result.update(two_site_sweep_semantics="one_left_to_right_and_one_right_to_left_pass",
                          two_site_stop_on_exact=True,
                          kraus_spectrum_semantics="independent_canonical_raw_and_optimized_spectra",
                          local_kraus_discarded_weights_applicable=False,
                          compression_target="current_canonical_pair_not_global_fixed_target")
        return result


def xxz_gate(config: CollisionConfig):
    config.validate()
    q = np.exp(1j * np.arccos(config.delta))
    denominator = q * config.lam - 1 / (q * config.lam)
    a = (q - 1 / q) / denominator
    b = (config.lam - 1 / config.lam) / denominator
    return np.array([[1, 0, 0, 0], [0, a, b, 0], [0, b, a, 0], [0, 0, 0, 1]], complex)


def boundary_spinor(parameter: complex):
    vector = np.array([1, np.conj(parameter)], dtype=np.complex128)
    return vector / np.linalg.norm(vector)


def boundary_kraus(config: CollisionConfig, side: str):
    """Return F[mu,out,in], with channel sum_mu F rho F^dagger."""
    gate = xxz_gate(config).reshape(2, 2, 2, 2)
    if side == "left":
        return np.einsum("abij,i->abj", gate, boundary_spinor(config.z))
    if side == "right":
        return np.einsum("abij,j->bai", gate, boundary_spinor(config.w))
    raise ValueError("side must be left or right")


def xxz_schedule(length: int, phase: str):
    if phase not in ("A", "B"):
        raise ValueError("XXZ phase must be A or B")
    bonds = tuple(range(0 if phase == "A" else 1, length - 1, 2))
    boundaries = []
    if phase == "B":
        boundaries.append("left")
    if (length % 2 and phase == "A") or (not length % 2 and phase == "B"):
        boundaries.append("right")
    return bonds, tuple(boundaries)


def rydberg_bond_hamiltonian(config: CollisionConfig, site: int):
    if not 0 <= site < config.L - 1:
        raise ValueError("Invalid bond")
    left_degree = 1 if site == 0 else 2
    right_degree = 1 if site + 1 == config.L - 1 else 2
    return (config.V * np.kron(N, N)
            + config.omega * np.kron(X, I) / left_degree
            + config.omega * np.kron(I, X) / right_degree)


def lift_system_gate(gate):
    """(s0,s1) gate -> paired sites ((s0,b0),(s1,b1)), identity on baths."""
    tensor = np.einsum("acik,bj,dl->abcdijkl", gate.reshape(2, 2, 2, 2), I, I)
    return tensor.reshape(16, 16)


def rydberg_gates(config: CollisionConfig):
    config.validate()
    dt = config.collision_time / config.substeps
    bonds = [lift_system_gate(expm(-1j * dt * rydberg_bond_hamiltonian(config, i)))
             for i in range(config.L - 1)]
    interaction = expm(-1j * dt * config.g_bath * np.kron(I - N, X))
    return bonds, interaction


def brickwork_mpo(length: int, physical: int, gates: dict[int, np.ndarray]):
    """Exact operator-Schmidt MPO of disjoint nearest-neighbor gates.

    Only machine-zero operator singular values are removed here. State
    truncation, with its independently configured cutoff, occurs in the LPDO.
    """
    cores = [np.eye(physical, dtype=complex).reshape(1, 1, physical, physical)
             for _ in range(length)]
    occupied = set()
    for site, gate in sorted(gates.items()):
        if not 0 <= site < length - 1 or site in occupied or site + 1 in occupied:
            raise ValueError("A brickwork MPO requires disjoint valid bonds")
        occupied.update((site, site + 1))
        matrix = np.asarray(gate).reshape(physical, physical, physical, physical)
        matrix = matrix.transpose(0, 2, 1, 3).reshape(physical**2, physical**2)
        u, s, vh = np.linalg.svd(matrix, full_matrices=False)
        keep = max(1, int(np.count_nonzero(s > 1e-14 * s[0])))
        cores[site] = u[:, :keep].reshape(physical, physical, keep).transpose(2, 0, 1)[None]
        cores[site + 1] = (s[:keep, None] * vh[:keep]).reshape(keep, 1, physical, physical)
    return [np.ascontiguousarray(core) for core in cores]
