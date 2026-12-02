"""CUDA-native locally purified density-operator primitives.

The CPU reference implementation in :mod:`lpdo.lpdo` is kept
unchanged.  This module implements the same tensor conventions and the same
literal algorithm with ``torch.Tensor`` payloads:

``A[left, right, physical, mixedness]`` and ``rho = S S^dagger``.

Every small physical MPO is applied independently with a bounded-memory
zip-up sweep.  No product/global unitary MPO is formed.  Bath removal directly
relabels each bath physical index as local mixedness before the single Kraus
compression sweep, and all QR/SVD/einsum operations stay on the selected Torch
device.
"""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
import math
import time
from typing import Literal, Sequence
import warnings

import numpy as np
import quimb.tensor as qtn
from quimb.tensor import decomp as qtn_decomp
from quimb.tensor import tensor_core as qtn_core
import torch

from .lpdo import (
    BathTraceDiagnostic,
    KrausCutDiagnostic,
    MixednessCompressionDiagnostic,
    SpatialCompressionDiagnostic,
)
from .observables import GroundStateFidelityDiagnostic, LPDOObservableResult
from .zipup import ZipupCompressionDiagnostic, ZipupMemoryEstimate


Tensor = torch.Tensor
TorchLPDOCores = list[Tensor]
TorchMPOCores = list[Tensor]
_QUIMB_ABSORB_BOTH = getattr(qtn_decomp, "get_Usq_sqVH", 0)
_QUIMB_CUTOFF_RSUM2 = getattr(qtn_decomp, "cutoff_mode_rsum2", 4)
_CUDA_SVD_DRIVER = ContextVar("lpdo_cuda_svd_driver", default=None)


@contextmanager
def cuda_svd_driver_torch(driver: str | None):
    """Select an exact CUDA SVD backend for this context, retaining CPU fallback."""
    if driver not in (None, "gesvd", "gesvdj"):
        raise ValueError("Only exact CUDA SVD drivers gesvd/gesvdj are supported")
    token = _CUDA_SVD_DRIVER.set(driver)
    try:
        yield
    finally:
        _CUDA_SVD_DRIVER.reset(token)


def active_cuda_svd_driver_torch() -> str | None:
    return _CUDA_SVD_DRIVER.get()


@dataclass(frozen=True)
class CanonicalizationDiagnostic:
    """Diagnostics for a purified-MPS spatial canonicalization sweep.

    The physical and local purification indices are treated as one effective
    MPS site index.  All sites to the left of ``orthogonality_center`` are
    left isometries; the normalized center tensor is stored at the final site.
    """

    orthogonality_center: int
    norm_squared_before_normalization: float
    maximum_left_isometry_residual: float
    left_isometry_residuals: tuple[float, ...]
    maximum_effective_local_dimension: int
    maximum_bond: int


@dataclass(frozen=True)
class TwoSiteVariationalWorkspaceEstimate:
    """Conservative storage estimate for an exact-target two-site sweep.

    The target is kept as two tensor layers, ``MPO @ purification``.  Thus this
    estimate contains no globally applied target MPS.  It also does not form
    the dense projected two-site center.  Instead that center is represented
    exactly as ``X @ Y`` across the source-times-MPO middle bond and split via
    two thin QR decompositions followed by a small middle-matrix SVD.

    ``maximum_peak_nbytes_upper_bound`` counts all explicit Torch tensor
    outputs, including staged-einsum temporaries.  CUDA solver libraries can
    additionally reserve opaque QR/SVD workspace whose size depends on the
    installed Torch/CUDA versions; callers should retain device headroom.
    """

    maximum_matrix_rows: int
    maximum_matrix_columns: int
    maximum_retained_rank: int
    maximum_dense_center_nbytes_avoided: int
    maximum_projected_center_nbytes: int
    maximum_layered_intermediate_nbytes: int
    environment_nbytes_upper_bound: int
    target_norm_environment_nbytes_upper_bound: int
    candidate_copy_nbytes_upper_bound: int
    maximum_svd_factor_nbytes: int
    maximum_peak_nbytes_upper_bound: int
    cut_peak_nbytes_upper_bounds: tuple[int, ...]


@dataclass(frozen=True)
class TwoSiteVariationalDiagnostic:
    """Diagnostics for exact layered MPO-times-LPDO two-site fitting."""

    sweeps_requested: int
    sweeps_completed: int
    accepted: bool
    rollback_count: int
    runtime_seconds: float
    initial_normalized_infidelity: float | None
    final_normalized_infidelity: float | None
    sweep_normalized_infidelities: tuple[float, ...]
    sweep_maximum_relative_discarded_weights: tuple[float, ...]
    sweep_sum_relative_discarded_weights: tuple[float, ...]
    maximum_relative_discarded_weight: float
    sum_relative_discarded_weight: float
    maximum_bond: int
    maximum_dense_center_nbytes_avoided: int
    maximum_projected_center_nbytes: int
    maximum_workspace_nbytes_upper_bound: int
    variational_sweeps_requested: int
    variational_sweeps_completed: int
    variational_accepted: bool
    variational_runtime_seconds: float
    variational_initial_normalized_infidelity: float | None
    variational_final_normalized_infidelity: float | None
    target_representation: str = "exact_layered_mpo_times_lpdo"
    initialization: str = "provided"
    initialization_details: dict | None = None


def _real_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in (torch.complex64, torch.float32):
        return torch.float32
    if dtype in (torch.complex128, torch.float64):
        return torch.float64
    raise TypeError(f"Unsupported LPDO dtype {dtype}.")


def _tiny(like: Tensor) -> float:
    return float(torch.finfo(_real_dtype(like.dtype)).tiny)


def _cpu_svd_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in (torch.complex64, torch.complex128):
        return torch.complex128
    return torch.float64


def _move_decomposition_to_input(
    result: tuple[Tensor | None, Tensor | None, Tensor | None], like: Tensor
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    moved: list[Tensor | None] = []
    for factor in result:
        if factor is None:
            moved.append(None)
        else:
            dtype = like.dtype if factor.is_complex() else _real_dtype(like.dtype)
            moved.append(factor.to(device=like.device, dtype=dtype))
    return moved[0], moved[1], moved[2]


def _svd_torch_robust(matrix: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Use CUDA SVD first, then retry the one local matrix on CPU/float64."""
    try:
        options = {}
        driver = active_cuda_svd_driver_torch()
        if matrix.is_cuda and driver is not None:
            options["driver"] = driver
        return torch.linalg.svd(matrix, full_matrices=False, **options)
    except torch.linalg.LinAlgError:
        if matrix.device.type != "cuda":
            raise
        warnings.warn(
            "CUDA SVD did not converge; retrying this local decomposition "
            "on CPU in double precision.",
            RuntimeWarning,
            stacklevel=2,
        )
        cpu = matrix.detach().to(device="cpu", dtype=_cpu_svd_dtype(matrix.dtype))
        result = torch.linalg.svd(cpu, full_matrices=False)
        moved = _move_decomposition_to_input(result, matrix)
        return moved[0], moved[1], moved[2]


def _eigh_torch_robust(matrix: Tensor) -> tuple[Tensor, Tensor]:
    """Use CUDA Hermitian eigensolve first, then retry on CPU/double."""
    try:
        return torch.linalg.eigh(matrix)
    except torch.linalg.LinAlgError:
        if matrix.device.type != "cuda":
            raise
        warnings.warn(
            "CUDA Hermitian eigensolve did not converge; retrying this local "
            "mixedness environment on CPU in double precision.",
            RuntimeWarning,
            stacklevel=2,
        )
        cpu = matrix.detach().to(device="cpu", dtype=_cpu_svd_dtype(matrix.dtype))
        eigenvalues, eigenvectors = torch.linalg.eigh(cpu)
        return (
            eigenvalues.to(device=matrix.device, dtype=_real_dtype(matrix.dtype)),
            eigenvectors.to(device=matrix.device, dtype=matrix.dtype),
        )


def _register_split_driver(name: str):
    """Register a Quimb split driver across the 1.12 and development APIs."""

    if hasattr(qtn_decomp, "register_split_driver"):
        return qtn_decomp.register_split_driver(name, default_absorb=_QUIMB_ABSORB_BOTH)

    def register(function):
        # Quimb 1.12 keeps these registries in tensor_core rather than
        # exposing the public decorator used by newer development versions.
        qtn_core._SPLIT_FNS[name] = function
        qtn_core._FULL_SPLIT_METHODS.add(name)
        qtn_core._DENSE_ONLY_METHODS.add(name)
        qtn_core._BOTH_ISOM_METHODS.add(name)
        qtn_core._parse_split_opts.cache_clear()
        qtn_core._check_left_right_isom.cache_clear()
        return function

    return register


@_register_split_driver("svd:gpu_robust")
def _quimb_svd_gpu_robust(
    matrix: Tensor,
    cutoff: float = -1.0,
    cutoff_mode: int = _QUIMB_CUTOFF_RSUM2,
    max_bond: int = -1,
    absorb: int | None = _QUIMB_ABSORB_BOTH,
    renorm: int = 0,
    info: dict | None = None,
):
    """Quimb split driver used for the primary CUDA decomposition."""
    options = {
        "cutoff": cutoff,
        "cutoff_mode": cutoff_mode,
        "max_bond": max_bond,
        "absorb": absorb,
        "renorm": renorm,
        "info": info,
    }
    return qtn_decomp.svd_truncated(matrix, **options)


@_register_split_driver("svd:cpu_double")
def _quimb_svd_cpu_double(
    matrix: Tensor,
    cutoff: float = -1.0,
    cutoff_mode: int = _QUIMB_CUTOFF_RSUM2,
    max_bond: int = -1,
    absorb: int | None = _QUIMB_ABSORB_BOTH,
    renorm: int = 0,
    info: dict | None = None,
):
    """Perform one Quimb split on CPU/double, returning factors to CUDA."""
    if not torch.is_tensor(matrix):
        raise TypeError("The robust GPU split driver requires a Torch tensor.")
    cpu = matrix.detach().to(device="cpu", dtype=_cpu_svd_dtype(matrix.dtype))
    result = qtn_decomp.svd_truncated(
        cpu,
        cutoff=cutoff,
        cutoff_mode=cutoff_mode,
        max_bond=max_bond,
        absorb=absorb,
        renorm=renorm,
        info=info,
    )
    return _move_decomposition_to_input(result, matrix)


def tensor_nbytes(array: Tensor) -> int:
    return int(array.numel() * array.element_size())


def lpdo_nbytes_torch(cores: Sequence[Tensor]) -> int:
    validate_torch_lpdo(cores)
    return int(sum(tensor_nbytes(core) for core in cores))


def validate_torch_lpdo(cores: Sequence[Tensor]) -> None:
    if not cores:
        raise ValueError("An LPDO must contain at least one tensor.")
    previous_right = 1
    reference = cores[0]
    if not torch.is_tensor(reference):
        raise TypeError("The CUDA LPDO backend requires torch.Tensor cores.")
    if not reference.dtype.is_complex:
        raise TypeError("LPDO tensors must have a complex dtype.")
    for site, core in enumerate(cores):
        if not torch.is_tensor(core):
            raise TypeError(f"LPDO tensor {site} is not a torch.Tensor.")
        if core.device != reference.device or core.dtype != reference.dtype:
            raise ValueError("All LPDO tensors must share one dtype and device.")
        if core.ndim != 4:
            raise ValueError(
                f"LPDO tensor {site} must have four indices, got {tuple(core.shape)}."
            )
        left, right, physical, mixedness = map(int, core.shape)
        if left != previous_right:
            raise ValueError(
                f"LPDO bond mismatch before site {site}: expected "
                f"{previous_right}, found {left}."
            )
        if physical < 1 or mixedness < 1:
            raise ValueError(
                f"Invalid physical/mixedness dimensions at site {site}: "
                f"{physical}, {mixedness}."
            )
        previous_right = right
    if int(cores[0].shape[0]) != 1 or int(cores[-1].shape[1]) != 1:
        raise ValueError("Only open-boundary LPDOs are supported.")


def validate_torch_mpo(cores: Sequence[Tensor], length: int) -> None:
    if len(cores) != length:
        raise ValueError("The LPDO and MPO lengths do not match.")
    if not cores:
        raise ValueError("An MPO must contain at least one tensor.")
    reference = cores[0]
    previous_right = 1
    for site, core in enumerate(cores):
        if not torch.is_tensor(core):
            raise TypeError(f"MPO tensor {site} is not a torch.Tensor.")
        if core.device != reference.device or core.dtype != reference.dtype:
            raise ValueError("All MPO tensors must share one dtype and device.")
        if (
            core.ndim != 4
            or int(core.shape[2]) < 1
            or int(core.shape[2]) != int(core.shape[3])
        ):
            raise ValueError(f"Invalid MPO tensor at site {site}: {tuple(core.shape)}.")
        if int(core.shape[0]) != previous_right:
            raise ValueError(
                f"MPO bond mismatch before site {site}: expected "
                f"{previous_right}, found {int(core.shape[0])}."
            )
        previous_right = int(core.shape[1])
    if int(cores[0].shape[0]) != 1 or previous_right != 1:
        raise ValueError("Only open-boundary MPOs are supported.")


def validate_torch_mps(cores: Sequence[Tensor]) -> None:
    """Validate open-boundary ``(left, right, physical)`` MPS cores."""
    if not cores:
        raise ValueError("An MPS must contain at least one tensor.")
    reference = cores[0]
    previous_right = 1
    for site, core in enumerate(cores):
        if not torch.is_tensor(core):
            raise TypeError(f"MPS tensor {site} is not a torch.Tensor.")
        if core.device != reference.device or core.dtype != reference.dtype:
            raise ValueError("All MPS tensors must share one dtype and device.")
        if core.ndim != 3:
            raise ValueError(
                f"MPS tensor {site} must have three indices, got {tuple(core.shape)}."
            )
        left, right, physical = map(int, core.shape)
        if left != previous_right or physical != 2:
            raise ValueError(
                f"Invalid MPS dimensions at site {site}: {tuple(core.shape)}."
            )
        previous_right = right
    if int(cores[0].shape[0]) != 1 or previous_right != 1:
        raise ValueError("Only open-boundary MPSs are supported.")


def numpy_cores_to_torch(
    cores: Sequence[np.ndarray],
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> TorchMPOCores:
    target = torch.device(device)
    return [
        torch.as_tensor(np.ascontiguousarray(core), dtype=dtype, device=target)
        for core in cores
    ]


def adjoint_torch_cores(cores: Sequence[Tensor]) -> TorchMPOCores:
    validate_torch_mpo(cores, len(cores))
    return [core.conj().transpose(2, 3).contiguous() for core in cores]


def product_lpdo_torch(
    bits: Sequence[int],
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> TorchLPDOCores:
    target = torch.device(device)
    cores: TorchLPDOCores = []
    for bit_value in bits:
        bit = int(bit_value)
        if bit not in (0, 1):
            raise ValueError("Product-state bits must be zero or one.")
        core = torch.zeros((1, 1, 2, 1), dtype=dtype, device=target)
        core[0, 0, bit, 0] = 1.0
        cores.append(core)
    validate_torch_lpdo(cores)
    return cores


def max_spatial_bond_torch(cores: Sequence[Tensor]) -> int:
    validate_torch_lpdo(cores)
    return max([1] + [int(cores[site].shape[1]) for site in range(len(cores) - 1)])


@torch.no_grad()
def lpdo_norm_squared_torch(cores: Sequence[Tensor]) -> float:
    validate_torch_lpdo(cores)
    reference = cores[0]
    environment = torch.ones((1, 1), dtype=reference.dtype, device=reference.device)
    for core in cores:
        partial = torch.einsum("ab,arpq->brpq", environment, core)
        environment = torch.einsum("brpq,bspq->rs", partial, core.conj())
    value = complex(environment[0, 0].item())
    if abs(value.imag) > 1.0e-6 * max(1.0, abs(value.real)):
        raise FloatingPointError(f"LPDO norm has imaginary residue {value.imag}.")
    return float(value.real)


@torch.no_grad()
def attach_interleaved_zero_baths_torch(
    system: Sequence[Tensor],
) -> TorchLPDOCores:
    validate_torch_lpdo(system)
    joint: TorchLPDOCores = []
    for core in system:
        outgoing = int(core.shape[1])
        bath = torch.zeros(
            (outgoing, outgoing, 2, 1),
            dtype=core.dtype,
            device=core.device,
        )
        diagonal = torch.arange(outgoing, device=core.device)
        bath[diagonal, diagonal, 0, 0] = 1.0
        joint.extend((core, bath))
    validate_torch_lpdo(joint)
    return joint


@torch.no_grad()
def attach_paired_zero_baths_torch(
    system: Sequence[Tensor],
) -> TorchLPDOCores:
    """Attach reset baths while storing each ``(system, bath)`` as one site.

    The paired physical index is ``P = 2 * system + bath``.  Since every
    fresh bath is in ``|0>``, only ``P=0`` and ``P=2`` are populated.  No
    spatial bond is introduced and no decomposition is performed.
    """
    validate_torch_lpdo(system)
    paired: TorchLPDOCores = []
    for site, core in enumerate(system):
        if int(core.shape[2]) != 2:
            raise ValueError(f"System tensor {site} must have physical dimension two.")
        left, right, _, mixedness = map(int, core.shape)
        output = torch.zeros(
            (left, right, 2, 2, mixedness),
            dtype=core.dtype,
            device=core.device,
        )
        output[:, :, :, 0, :] = core
        paired.append(output.reshape(left, right, 4, mixedness).contiguous())
    validate_torch_lpdo(paired)
    return paired


@torch.no_grad()
def fuse_interleaved_mpo_pairs_torch(
    cores: Sequence[Tensor],
) -> TorchMPOCores:
    """Exactly fuse adjacent system--bath MPO cores into physical dimension 4.

    This is the inverse contraction of the compiler's system--bath core split.
    It preserves the represented, already-compiled MPO and performs no SVD.
    """
    if len(cores) == 0 or len(cores) % 2:
        raise ValueError("An interleaved system--bath MPO must have even length.")
    validate_torch_mpo(cores, len(cores))
    paired: TorchMPOCores = []
    for pair in range(len(cores) // 2):
        system = cores[2 * pair]
        bath = cores[2 * pair + 1]
        if tuple(map(int, system.shape[2:])) != (2, 2):
            raise ValueError("System MPO cores must act on qubits.")
        if tuple(map(int, bath.shape[2:])) != (2, 2):
            raise ValueError("Bath MPO cores must act on qubits.")
        if int(system.shape[1]) != int(bath.shape[0]):
            raise ValueError(f"MPO pair {pair} has an incompatible internal bond.")
        fused = torch.einsum("lmoi,mrbc->lrobic", system, bath)
        paired.append(
            fused.reshape(int(system.shape[0]), int(bath.shape[1]), 4, 4).contiguous()
        )
    validate_torch_mpo(paired, len(paired))
    return paired


def _retained_rank_torch(
    singular_values: Tensor,
    *,
    max_bond: int,
    relative_cutoff: float,
) -> int:
    if max_bond < 1:
        raise ValueError("A retained dimension must be positive.")
    if singular_values.numel() == 0:
        return 1
    threshold = float(relative_cutoff) * singular_values[0]
    numerical = int(torch.count_nonzero(singular_values > threshold).item())
    return max(1, min(int(max_bond), numerical))


@torch.no_grad()
def _right_canonicalize_torch(
    cores: Sequence[Tensor], *, consume: bool = False
) -> TorchLPDOCores:
    if consume:
        if not isinstance(cores, list):
            raise TypeError("consume=True requires a mutable LPDO core list.")
        work = cores
    else:
        work = [core.clone() for core in cores]
    validate_torch_lpdo(work)
    for site in range(len(work) - 1, 0, -1):
        core = work[site]
        left, right, physical, mixedness = map(int, core.shape)
        matrix = core.reshape(left, right * physical * mixedness)
        q_matrix, r_matrix = torch.linalg.qr(matrix.mT, mode="reduced")
        rank = int(q_matrix.shape[1])
        work[site] = q_matrix.mT.reshape(rank, right, physical, mixedness).contiguous()
        work[site - 1] = torch.einsum(
            "lrpq,rs->lspq", work[site - 1], r_matrix.mT
        ).contiguous()
    validate_torch_lpdo(work)
    return work


@torch.no_grad()
def canonicalize_lpdo_torch(
    cores: Sequence[Tensor], *, consume: bool = False
) -> tuple[TorchLPDOCores, CanonicalizationDiagnostic]:
    """Put an LPDO purification into normalized left-canonical MPS form.

    Each four-index LPDO core ``A[l, r, p, q]`` is viewed as an MPS core with
    effective local index ``a=(p,q)``.  A left-to-right reduced-QR sweep makes
    every tensor except the last a left isometry and leaves the orthogonality
    center on the final site.  No singular values are discarded, so this is a
    gauge transformation followed only by global normalization.

    With ``consume=True``, the input must be a list and is replaced in place.
    This bounds peak GPU memory to the state plus one local QR workspace.
    """

    if consume:
        if not isinstance(cores, list):
            raise TypeError("consume=True requires a mutable LPDO core list.")
        work = cores
    else:
        work = [core.clone() for core in cores]
    validate_torch_lpdo(work)

    residuals: list[float] = []
    maximum_effective_local_dimension = 1
    for site in range(len(work) - 1):
        core = work[site]
        left, right, physical, mixedness = map(int, core.shape)
        maximum_effective_local_dimension = max(
            maximum_effective_local_dimension, physical * mixedness
        )
        matrix = core.permute(0, 2, 3, 1).reshape(left * physical * mixedness, right)
        q_matrix, r_matrix = torch.linalg.qr(matrix, mode="reduced")
        new_right = int(q_matrix.shape[1])

        gram = q_matrix.mH @ q_matrix
        identity = torch.eye(new_right, dtype=q_matrix.dtype, device=q_matrix.device)
        residuals.append(float(torch.max(torch.abs(gram - identity)).item()))

        work[site] = (
            q_matrix.reshape(left, physical, mixedness, new_right)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        work[site + 1] = torch.einsum(
            "ab,brpq->arpq", r_matrix, work[site + 1]
        ).contiguous()

    last = work[-1]
    maximum_effective_local_dimension = max(
        maximum_effective_local_dimension,
        int(last.shape[2]) * int(last.shape[3]),
    )
    flattened = last.reshape(-1)
    norm_squared = float(torch.vdot(flattened, flattened).real.item())
    if not math.isfinite(norm_squared) or norm_squared <= _tiny(last):
        raise FloatingPointError("Canonicalization produced a zero norm.")
    work[-1] = (last / math.sqrt(norm_squared)).contiguous()
    validate_torch_lpdo(work)
    return work, CanonicalizationDiagnostic(
        orthogonality_center=len(work) - 1,
        norm_squared_before_normalization=norm_squared,
        maximum_left_isometry_residual=max(residuals, default=0.0),
        left_isometry_residuals=tuple(residuals),
        maximum_effective_local_dimension=maximum_effective_local_dimension,
        maximum_bond=max_spatial_bond_torch(work),
    )


@torch.no_grad()
def apply_physical_mpo_torch(
    purification: Sequence[Tensor], mpo_cores: Sequence[Tensor]
) -> TorchLPDOCores:
    validate_torch_lpdo(purification)
    validate_torch_mpo(mpo_cores, len(purification))
    if purification[0].device != mpo_cores[0].device:
        raise ValueError("LPDO and MPO must be on the same Torch device.")
    output: TorchLPDOCores = []
    for site, (core, operator) in enumerate(zip(purification, mpo_cores, strict=True)):
        left, right, physical_in, mixedness = map(int, core.shape)
        op_left, op_right = map(int, operator.shape[:2])
        physical_out = int(operator.shape[2])
        if int(operator.shape[3]) != physical_in:
            raise ValueError(
                f"MPO input dimension at site {site} does not match the LPDO."
            )
        applied = torch.einsum("lriq,aboi->larboq", core, operator)
        output.append(
            applied.reshape(
                left * op_left,
                right * op_right,
                physical_out,
                mixedness,
            ).contiguous()
        )
    validate_torch_lpdo(output)
    return output


@torch.no_grad()
def compress_spatial_bonds_torch(
    cores: Sequence[Tensor],
    *,
    max_bond: int,
    relative_cutoff: float,
) -> tuple[TorchLPDOCores, SpatialCompressionDiagnostic]:
    if not math.isfinite(relative_cutoff) or relative_cutoff < 0.0:
        raise ValueError("The spatial relative cutoff must be nonnegative.")
    work = _right_canonicalize_torch(cores)
    discarded: list[float] = []
    for site in range(len(work) - 1):
        core = work[site]
        left, right, physical, mixedness = map(int, core.shape)
        matrix = core.permute(0, 2, 3, 1).reshape(left * physical * mixedness, right)
        u_matrix, singular, vh_matrix = _svd_torch_robust(matrix)
        keep = _retained_rank_torch(
            singular,
            max_bond=max_bond,
            relative_cutoff=relative_cutoff,
        )
        total_weight = float(torch.sum(singular.square()).item())
        tail_weight = float(torch.sum(singular[keep:].square()).item())
        discarded.append(tail_weight / max(total_weight, _tiny(core)))
        work[site] = (
            u_matrix[:, :keep]
            .reshape(left, physical, mixedness, keep)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        center = singular[:keep, None] * vh_matrix[:keep]
        work[site + 1] = torch.einsum(
            "ab,brpq->arpq", center, work[site + 1]
        ).contiguous()

    flattened = work[-1].reshape(-1)
    norm_squared = float(torch.vdot(flattened, flattened).real.item())
    if not math.isfinite(norm_squared) or norm_squared <= _tiny(work[-1]):
        raise FloatingPointError("Spatial compression produced a zero norm.")
    work[-1] = (work[-1] / math.sqrt(norm_squared)).contiguous()
    validate_torch_lpdo(work)
    return work, SpatialCompressionDiagnostic(
        norm_squared_before_normalization=norm_squared,
        maximum_bond=max_spatial_bond_torch(work),
        maximum_relative_discarded_weight=max(discarded, default=0.0),
        sum_relative_discarded_weight=float(sum(discarded)),
        cut_relative_discarded_weights=tuple(discarded),
    )


@torch.no_grad()
def apply_mpo_and_compress_torch(
    purification: Sequence[Tensor],
    mpo_cores: Sequence[Tensor],
    *,
    max_bond: int,
    relative_cutoff: float,
) -> tuple[TorchLPDOCores, SpatialCompressionDiagnostic]:
    raw = apply_physical_mpo_torch(purification, mpo_cores)
    return compress_spatial_bonds_torch(
        raw, max_bond=max_bond, relative_cutoff=relative_cutoff
    )


class _TorchDiscardedNormCollector(dict):
    def __init__(self) -> None:
        super().__init__()
        self.values: list[float] = []

    def __setitem__(self, key: object, value: object) -> None:
        super().__setitem__(key, value)
        if key == "error" and value is not None:
            if torch.is_tensor(value):
                scalar = float(value.detach().real.item())
            else:
                scalar = float(value)
            self.values.append(scalar)


def _layered_network_torch(
    purification: Sequence[Tensor], mpo_cores: Sequence[Tensor]
) -> tuple[qtn.TensorNetwork, tuple[str, ...]]:
    tensors: list[qtn.Tensor] = []
    length = len(purification)
    site_tags = tuple(f"__GPU_LPDO_ZIP_SITE_{site}" for site in range(length))
    for site, (core, operator) in enumerate(zip(purification, mpo_cores, strict=True)):
        physical_in = f"__gpu_lpdo_zip_pin_{site}"
        physical_out = f"__gpu_lpdo_zip_pout_{site}"
        mixedness = f"__gpu_lpdo_zip_q_{site}"
        if length == 1:
            core_data = core[0, 0]
            core_inds = (physical_in, mixedness)
            operator_data = operator[0, 0]
            operator_inds = (physical_out, physical_in)
        elif site == 0:
            core_data = core[0]
            core_inds = (
                f"__gpu_lpdo_zip_a_{site}",
                physical_in,
                mixedness,
            )
            operator_data = operator[0]
            operator_inds = (
                f"__gpu_lpdo_zip_w_{site}",
                physical_out,
                physical_in,
            )
        elif site == length - 1:
            core_data = core[:, 0]
            core_inds = (
                f"__gpu_lpdo_zip_a_{site - 1}",
                physical_in,
                mixedness,
            )
            operator_data = operator[:, 0]
            operator_inds = (
                f"__gpu_lpdo_zip_w_{site - 1}",
                physical_out,
                physical_in,
            )
        else:
            core_data = core
            core_inds = (
                f"__gpu_lpdo_zip_a_{site - 1}",
                f"__gpu_lpdo_zip_a_{site}",
                physical_in,
                mixedness,
            )
            operator_data = operator
            operator_inds = (
                f"__gpu_lpdo_zip_w_{site - 1}",
                f"__gpu_lpdo_zip_w_{site}",
                physical_out,
                physical_in,
            )
        # Quimb's pseudo-canonicalization is in-place at the TensorNetwork
        # level.  Own the layer buffers so a failed CUDA factorization cannot
        # contaminate the checkpoint-derived LPDO or the reusable MPO factor
        # before a clean retry is built.
        core_data = core_data.clone()
        operator_data = operator_data.clone()
        tensors.append(qtn.Tensor(core_data, inds=core_inds, tags=(site_tags[site],)))
        tensors.append(
            qtn.Tensor(
                operator_data,
                inds=operator_inds,
                tags=(site_tags[site],),
            )
        )
    return qtn.TensorNetwork(tensors), site_tags


def _single_bond_torch(left: qtn.Tensor, right: qtn.Tensor, cut: int) -> str:
    bonds = tuple(left.bonds(right))
    if len(bonds) != 1:
        raise RuntimeError(
            f"Zip-up output has {len(bonds)} bonds across cut {cut}; expected one."
        )
    return bonds[0]


def _extract_cores_torch(
    network: qtn.TensorNetwork, site_tags: Sequence[str]
) -> TorchLPDOCores:
    cores: TorchLPDOCores = []
    length = len(site_tags)
    for site, tag in enumerate(site_tags):
        tensor = network[tag]
        order: list[str] = []
        if site > 0:
            order.append(
                _single_bond_torch(network[site_tags[site - 1]], tensor, site - 1)
            )
        if site < length - 1:
            order.append(_single_bond_torch(tensor, network[site_tags[site + 1]], site))
        order.extend((f"__gpu_lpdo_zip_pout_{site}", f"__gpu_lpdo_zip_q_{site}"))
        data = tensor.transpose(*order).data
        if not torch.is_tensor(data):
            raise TypeError("Quimb moved a CUDA zip-up tensor off Torch.")
        if site == 0:
            data = data.unsqueeze(0)
        if site == length - 1:
            data = data.unsqueeze(1)
        cores.append(data)
    validate_torch_lpdo(cores)
    return cores


def _purification_infidelity_torch(
    target: Sequence[Tensor],
    candidate: Sequence[Tensor],
) -> float:
    """Stable normalized infidelity between two purification MPSs.

    Both arguments are normalized first by their callers.  Rescaling the
    rectangular overlap environment after every site avoids complex64
    overflow/underflow for long chains.
    """
    validate_torch_lpdo(target)
    validate_torch_lpdo(candidate)
    if len(candidate) != len(target):
        raise ValueError("Variational candidate length does not match the target.")
    reference = target[0]
    environment = torch.ones((1, 1), dtype=reference.dtype, device=reference.device)
    log_scale = 0.0
    for source, fitted in zip(target, candidate, strict=True):
        environment = torch.einsum(
            "ab,arpq,bspq->rs",
            environment,
            source,
            fitted.conj(),
        )
        scale = float(torch.linalg.vector_norm(environment).real.item())
        if not math.isfinite(scale) or scale <= _tiny(reference):
            raise FloatingPointError(
                "Variational overlap environment became zero or non-finite."
            )
        environment = environment / scale
        log_scale += math.log(scale)
    terminal = complex(environment[0, 0].item())
    magnitude = abs(terminal)
    if not math.isfinite(magnitude) or magnitude <= _tiny(reference):
        return 1.0
    log_fidelity = 2.0 * (log_scale + math.log(magnitude))
    fidelity = math.exp(min(0.0, log_fidelity))
    return max(0.0, min(1.0, 1.0 - fidelity))


def _normalize_cross_environment_torch(environment: Tensor) -> Tensor:
    scale = torch.linalg.vector_norm(environment).real
    if not bool(torch.isfinite(scale).item()) or float(scale.item()) <= _tiny(
        environment
    ):
        raise FloatingPointError(
            "Variational overlap environment became zero or non-finite."
        )
    return environment / scale


def _cross_left_step_torch(
    environment: Tensor, candidate: Tensor, target: Tensor
) -> Tensor:
    return _normalize_cross_environment_torch(
        torch.einsum(
            "ac,abpq,cdpq->bd",
            environment,
            candidate.conj(),
            target,
        )
    )


def _cross_right_step_torch(
    environment: Tensor, candidate: Tensor, target: Tensor
) -> Tensor:
    return _normalize_cross_environment_torch(
        torch.einsum(
            "abpq,cdpq,bd->ac",
            candidate.conj(),
            target,
            environment,
        )
    )


def _project_variational_center_torch(
    left_environment: Tensor,
    target: Tensor,
    right_environment: Tensor,
) -> Tensor:
    return torch.einsum(
        "ac,cdpq,bd->abpq",
        left_environment,
        target,
        right_environment,
    ).contiguous()


def _variational_sweep_left_to_right_torch(
    target: Sequence[Tensor], candidate: Sequence[Tensor]
) -> tuple[TorchLPDOCores, float]:
    """One stable fixed-bond ALS sweep from the left edge to the right."""
    target_right = _right_canonicalize_torch(target)
    work = _right_canonicalize_torch(candidate)
    length = len(work)
    right_environments: list[Tensor | None] = [None] * (length + 1)
    right_environments[-1] = torch.ones(
        (1, 1), dtype=work[0].dtype, device=work[0].device
    )
    for site in range(length - 1, -1, -1):
        right_environments[site] = _cross_right_step_torch(
            right_environments[site + 1],  # type: ignore[arg-type]
            work[site],
            target_right[site],
        )

    left_environment = torch.ones((1, 1), dtype=work[0].dtype, device=work[0].device)
    for site in range(length):
        center = _project_variational_center_torch(
            left_environment,
            target_right[site],
            right_environments[site + 1],  # type: ignore[arg-type]
        )
        if site == length - 1:
            work[site] = center
            break
        left, right, physical, mixedness = map(int, center.shape)
        matrix = center.permute(0, 2, 3, 1).reshape(left * physical * mixedness, right)
        q_matrix, transfer = torch.linalg.qr(matrix, mode="reduced")
        new_right = int(q_matrix.shape[1])
        work[site] = (
            q_matrix.reshape(left, physical, mixedness, new_right)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        work[site + 1] = torch.einsum(
            "ab,brpq->arpq", transfer, work[site + 1]
        ).contiguous()
        left_environment = _cross_left_step_torch(
            left_environment, work[site], target_right[site]
        )

    work, canonical = canonicalize_lpdo_torch(work, consume=True)
    return work, canonical.norm_squared_before_normalization


def _variational_sweep_right_to_left_torch(
    target: Sequence[Tensor], candidate: Sequence[Tensor]
) -> tuple[TorchLPDOCores, float]:
    """One stable fixed-bond ALS sweep from the right edge to the left."""
    target_left, _ = canonicalize_lpdo_torch(target)
    work, _ = canonicalize_lpdo_torch(candidate)
    length = len(work)
    left_environments: list[Tensor | None] = [None] * (length + 1)
    left_environments[0] = torch.ones(
        (1, 1), dtype=work[0].dtype, device=work[0].device
    )
    for site in range(length):
        left_environments[site + 1] = _cross_left_step_torch(
            left_environments[site],  # type: ignore[arg-type]
            work[site],
            target_left[site],
        )

    right_environment = torch.ones((1, 1), dtype=work[0].dtype, device=work[0].device)
    for site in range(length - 1, -1, -1):
        center = _project_variational_center_torch(
            left_environments[site],  # type: ignore[arg-type]
            target_left[site],
            right_environment,
        )
        if site == 0:
            work[site] = center
            break
        left, right, physical, mixedness = map(int, center.shape)
        matrix = center.reshape(left, right * physical * mixedness)
        q_matrix, transfer = torch.linalg.qr(matrix.mT, mode="reduced")
        new_left = int(q_matrix.shape[1])
        work[site] = q_matrix.mT.reshape(
            new_left, right, physical, mixedness
        ).contiguous()
        work[site - 1] = torch.einsum(
            "lrpq,rs->lspq", work[site - 1], transfer.mT
        ).contiguous()
        right_environment = _cross_right_step_torch(
            right_environment, work[site], target_left[site]
        )

    work, canonical = canonicalize_lpdo_torch(work, consume=True)
    return work, canonical.norm_squared_before_normalization


def _variational_fit_purification_torch(
    target: Sequence[Tensor],
    initial: Sequence[Tensor],
    *,
    sweeps: int,
) -> tuple[TorchLPDOCores, float]:
    """Fit a fixed-bond purification with alternating stable one-site sweeps."""
    work = [core.clone() for core in initial]
    last_norm_squared = 1.0
    for sweep in range(sweeps):
        if sweep % 2 == 0:
            work, last_norm_squared = _variational_sweep_left_to_right_torch(
                target, work
            )
        else:
            work, last_norm_squared = _variational_sweep_right_to_left_torch(
                target, work
            )
        if not all(bool(torch.isfinite(core).all().item()) for core in work):
            raise FloatingPointError(
                "Variational spatial compression produced non-finite data."
            )
    return work, last_norm_squared


def _validate_two_site_variational_inputs_torch(
    purification: Sequence[Tensor],
    mpo_cores: Sequence[Tensor],
    initial: Sequence[Tensor],
) -> None:
    validate_torch_lpdo(purification)
    validate_torch_mpo(mpo_cores, len(purification))
    validate_torch_lpdo(initial)
    if len(initial) != len(purification):
        raise ValueError("The variational candidate length does not match the target.")
    reference = purification[0]
    if mpo_cores[0].device != reference.device:
        raise ValueError("The source LPDO and MPO must share one Torch device.")
    if mpo_cores[0].dtype != reference.dtype:
        raise ValueError("The source LPDO and MPO must share one Torch dtype.")
    if initial[0].device != reference.device or initial[0].dtype != reference.dtype:
        raise ValueError(
            "The source LPDO, MPO, and variational candidate must share one "
            "Torch dtype and device."
        )
    for site, (source, operator, candidate) in enumerate(
        zip(purification, mpo_cores, initial, strict=True)
    ):
        if int(operator.shape[3]) != int(source.shape[2]):
            raise ValueError(
                f"MPO input dimension at site {site} does not match the source LPDO."
            )
        if int(candidate.shape[2]) != int(operator.shape[2]):
            raise ValueError(
                f"Candidate physical dimension at site {site} does not match "
                "the MPO output."
            )
        if int(candidate.shape[3]) != int(source.shape[3]):
            raise ValueError(
                f"Candidate Kraus dimension at site {site} does not match the "
                "source LPDO."
            )


def estimate_two_site_variational_workspace_torch(
    purification: Sequence[Tensor],
    mpo_cores: Sequence[Tensor],
    initial: Sequence[Tensor],
    *,
    max_bond: int,
) -> TwoSiteVariationalWorkspaceEstimate:
    """Estimate incremental storage for an exact layered two-site sweep.

    This deliberately assumes every internal candidate bond can reach
    ``max_bond``.  The estimate includes one complete side-environment list,
    the two factorized projection intermediates, thin-QR and middle-SVD
    outputs, and two candidate copies.  It excludes the caller-owned source,
    MPO, and initial candidate tensors.
    """

    _validate_two_site_variational_inputs_torch(purification, mpo_cores, initial)
    if len(purification) < 2:
        raise ValueError(
            "Two-site variational compression requires at least two sites."
        )
    if int(max_bond) != max_bond or max_bond < 1:
        raise ValueError("The two-site maximum bond must be a positive integer.")

    length = len(purification)
    itemsize = int(purification[0].element_size())
    source_bonds = [1] + [int(core.shape[1]) for core in purification]
    mpo_bonds = [1] + [int(core.shape[1]) for core in mpo_cores]
    candidate_bonds = [1]
    for site in range(length - 1):
        candidate_bonds.append(max(int(max_bond), int(initial[site].shape[1])))
    candidate_bonds.append(1)

    environment_entries = [
        candidate_bonds[boundary] * source_bonds[boundary] * mpo_bonds[boundary]
        for boundary in range(length + 1)
    ]
    environment_nbytes = itemsize * (
        sum(environment_entries) + max(environment_entries, default=1)
    )
    target_norm_environment_nbytes = itemsize * max(
        (
            source_bonds[boundary]
            * source_bonds[boundary]
            * mpo_bonds[boundary]
            * mpo_bonds[boundary]
            for boundary in range(length + 1)
        ),
        default=1,
    )
    candidate_state_nbytes = itemsize * sum(
        candidate_bonds[site]
        * candidate_bonds[site + 1]
        * int(mpo_cores[site].shape[2])
        * int(purification[site].shape[3])
        for site in range(length)
    )
    # The outer accepted candidate and the independently canonicalized trial
    # sweep coexist until its objective has been checked.
    candidate_copy_nbytes = 2 * candidate_state_nbytes

    maximum_cross_staged_nbytes = 0
    maximum_target_norm_staged_nbytes = 0
    maximum_candidate_norm_staged_nbytes = 0
    for site in range(length):
        candidate_left = candidate_bonds[site]
        candidate_right = candidate_bonds[site + 1]
        source_left = source_bonds[site]
        source_right = source_bonds[site + 1]
        mpo_left = mpo_bonds[site]
        mpo_right = mpo_bonds[site + 1]
        physical_out = int(mpo_cores[site].shape[2])
        physical_in = int(mpo_cores[site].shape[3])
        mixedness = int(purification[site].shape[3])

        cross_left_first = (
            candidate_right * physical_out * mixedness * source_left * mpo_left
        )
        cross_left_second = (
            candidate_right * physical_out * source_right * physical_in * mpo_left
        )
        cross_left_output = candidate_right * source_right * mpo_right
        cross_right_first = (
            candidate_left * physical_out * mixedness * source_right * mpo_right
        )
        cross_right_second = (
            candidate_left * physical_out * source_left * physical_in * mpo_right
        )
        cross_right_output = candidate_left * source_left * mpo_left
        maximum_cross_staged_nbytes = max(
            maximum_cross_staged_nbytes,
            itemsize
            * max(
                cross_left_first + cross_left_second,
                cross_left_second + cross_left_output,
                cross_right_first + cross_right_second,
                cross_right_second + cross_right_output,
            ),
        )

        target_first = (
            source_left * mpo_left * mpo_left * source_right * physical_in * mixedness
        )
        target_second = (
            mpo_left
            * mpo_left
            * source_right
            * physical_in
            * source_right
            * physical_in
        )
        target_third = (
            mpo_left
            * source_right
            * source_right
            * physical_in
            * mpo_right
            * physical_out
        )
        target_output = source_right * source_right * mpo_right * mpo_right
        maximum_target_norm_staged_nbytes = max(
            maximum_target_norm_staged_nbytes,
            itemsize
            * max(
                target_first + target_second,
                target_second + target_third,
                target_third + target_output,
            ),
        )

        candidate_partial = candidate_left * candidate_right * physical_out * mixedness
        candidate_output = candidate_right * candidate_right
        maximum_candidate_norm_staged_nbytes = max(
            maximum_candidate_norm_staged_nbytes,
            itemsize * (candidate_partial + candidate_output),
        )

    maximum_rows = 0
    maximum_columns = 0
    maximum_rank = 0
    maximum_dense_center_nbytes = 0
    maximum_projection_nbytes = 0
    maximum_intermediate_nbytes = 0
    maximum_factor_nbytes = 0
    cut_peaks: list[int] = []
    for cut in range(length - 1):
        left_candidate = candidate_bonds[cut]
        right_candidate = candidate_bonds[cut + 2]
        first_local = int(mpo_cores[cut].shape[2]) * int(purification[cut].shape[3])
        second_local = int(mpo_cores[cut + 1].shape[2]) * int(
            purification[cut + 1].shape[3]
        )
        rows = left_candidate * first_local
        columns = second_local * right_candidate
        shared_source = int(purification[cut].shape[1])
        shared_mpo = int(mpo_cores[cut].shape[1])
        middle = shared_source * shared_mpo
        left_qr_rank = min(rows, middle)
        right_qr_rank = min(columns, middle)
        retained = min(int(max_bond), left_qr_rank, right_qr_rank)
        dense_center_nbytes = rows * columns * itemsize
        left_intermediate_entries = (
            left_candidate * shared_source * shared_mpo * first_local
        )
        right_intermediate_entries = (
            shared_source * shared_mpo * right_candidate * second_local
        )
        intermediate_nbytes = (
            left_intermediate_entries + right_intermediate_entries
        ) * itemsize
        left_projection_stage_entries = (
            left_candidate
            * mpo_bonds[cut]
            * shared_source
            * int(mpo_cores[cut].shape[3])
            * int(purification[cut].shape[3])
        )
        right_projection_stage_entries = (
            right_candidate
            * mpo_bonds[cut + 2]
            * shared_source
            * int(mpo_cores[cut + 1].shape[3])
            * int(purification[cut + 1].shape[3])
        )
        projection_staged_nbytes = itemsize * max(
            left_projection_stage_entries + left_intermediate_entries,
            left_intermediate_entries
            + right_projection_stage_entries
            + right_intermediate_entries,
        )
        left_qr_nbytes = (rows * left_qr_rank + left_qr_rank * middle) * itemsize
        right_qr_nbytes = (columns * right_qr_rank + right_qr_rank * middle) * itemsize
        middle_nbytes = left_qr_rank * right_qr_rank * itemsize
        # Count singular values at the complex item size as a conservative
        # upper bound even though Torch stores them in the corresponding real
        # dtype.  The lifted U and Vh are the actual two output cores.
        factor_nbytes = (
            left_qr_rank * retained
            + retained
            + retained * right_qr_rank
            + rows * retained
            + retained * columns
        ) * itemsize
        # This sum deliberately overcounts buffers that are explicitly deleted
        # between QR, middle SVD, and lifting.  It remains far below allocating
        # the dense rows-by-columns center for the large-d*q regime.
        factorized_peak = (
            candidate_copy_nbytes
            + environment_nbytes
            + max(
                projection_staged_nbytes,
                maximum_cross_staged_nbytes,
                intermediate_nbytes + left_qr_nbytes + right_qr_nbytes,
                left_qr_nbytes + right_qr_nbytes + middle_nbytes + factor_nbytes,
            )
        )
        cut_peaks.append(factorized_peak)

        maximum_rows = max(maximum_rows, rows)
        maximum_columns = max(maximum_columns, columns)
        maximum_rank = max(maximum_rank, retained)
        maximum_dense_center_nbytes = max(
            maximum_dense_center_nbytes, dense_center_nbytes
        )
        maximum_projection_nbytes = max(maximum_projection_nbytes, intermediate_nbytes)
        maximum_intermediate_nbytes = max(
            maximum_intermediate_nbytes,
            projection_staged_nbytes,
            maximum_cross_staged_nbytes,
            maximum_target_norm_staged_nbytes,
            maximum_candidate_norm_staged_nbytes,
        )
        maximum_factor_nbytes = max(maximum_factor_nbytes, factor_nbytes)

    return TwoSiteVariationalWorkspaceEstimate(
        maximum_matrix_rows=maximum_rows,
        maximum_matrix_columns=maximum_columns,
        maximum_retained_rank=maximum_rank,
        maximum_dense_center_nbytes_avoided=maximum_dense_center_nbytes,
        maximum_projected_center_nbytes=maximum_projection_nbytes,
        maximum_layered_intermediate_nbytes=maximum_intermediate_nbytes,
        environment_nbytes_upper_bound=environment_nbytes,
        target_norm_environment_nbytes_upper_bound=(target_norm_environment_nbytes),
        candidate_copy_nbytes_upper_bound=candidate_copy_nbytes,
        maximum_svd_factor_nbytes=maximum_factor_nbytes,
        maximum_peak_nbytes_upper_bound=max(
            max(cut_peaks, default=environment_nbytes),
            candidate_copy_nbytes
            + target_norm_environment_nbytes
            + maximum_target_norm_staged_nbytes,
            candidate_copy_nbytes + maximum_candidate_norm_staged_nbytes,
        ),
        cut_peak_nbytes_upper_bounds=tuple(cut_peaks),
    )


def _normalize_layered_environment_torch(
    environment: Tensor,
) -> tuple[Tensor, float]:
    scale = float(torch.linalg.vector_norm(environment).real.item())
    if not math.isfinite(scale) or scale <= _tiny(environment):
        raise FloatingPointError(
            "Exact layered variational environment became zero or non-finite."
        )
    return environment / scale, math.log(scale)


def _layered_cross_left_raw_torch(
    environment: Tensor,
    candidate: Tensor,
    source: Tensor,
    operator: Tensor,
    *, maximum_intermediate_bytes: int = 64 * 2**20,
) -> Tensor:
    # E[x,a,u] C*[x,y,o,q] A[a,b,i,q] W[u,v,o,i] -> E'[y,b,v].
    # The unsliced source projection costs O(chi^2 * d^2 * mpo_bond).
    # Slice only the summed output index; the contraction remains exact.
    per_output = candidate.shape[1] * environment.shape[2] * max(
        candidate.shape[3] * source.shape[0], source.shape[1] * source.shape[2])
    chunk = max(1, maximum_intermediate_bytes // (per_output * source.element_size()))
    updated = None
    for start in range(0, candidate.shape[2], chunk):
        fitted = candidate[:, :, start:start+chunk, :]
        gate = operator[:, :, start:start+chunk, :]
        projected = torch.einsum("xau,xyoq->yoqau", environment, fitted.conj())
        applied = torch.einsum("yoqau,abiq->yobiu", projected, source)
        del projected
        piece = torch.einsum("yobiu,uvoi->ybv", applied, gate)
        del applied
        if updated is None:
            updated = piece
        else:
            updated = updated + piece
    return updated


def _layered_cross_left_step_torch(
    environment: Tensor, candidate: Tensor, source: Tensor, operator: Tensor,
) -> Tensor:
    return _normalize_layered_environment_torch(
        _layered_cross_left_raw_torch(environment, candidate, source, operator))[0]


def _layered_cross_right_step_torch(
    environment: Tensor,
    candidate: Tensor,
    source: Tensor,
    operator: Tensor,
    *, maximum_intermediate_bytes: int = 64 * 2**20,
) -> Tensor:
    # C*[x,y,o,q] A[a,b,i,q] W[u,v,o,i] E'[y,b,v] -> E[x,a,u].
    per_output = candidate.shape[0] * environment.shape[2] * max(
        candidate.shape[3] * source.shape[1], source.shape[0] * source.shape[2])
    chunk = max(1, maximum_intermediate_bytes // (per_output * source.element_size()))
    updated = None
    for start in range(0, candidate.shape[2], chunk):
        fitted = candidate[:, :, start:start+chunk, :]
        gate = operator[:, :, start:start+chunk, :]
        projected = torch.einsum("ybv,xyoq->xoqbv", environment, fitted.conj())
        applied = torch.einsum("xoqbv,abiq->xoaiv", projected, source)
        del projected
        piece = torch.einsum("xoaiv,uvoi->xau", applied, gate)
        del applied
        if updated is None:
            updated = piece
        else:
            updated = updated + piece
    return _normalize_layered_environment_torch(updated)[0]


def _lpdo_log_norm_squared_torch(cores: Sequence[Tensor]) -> float:
    environment = torch.ones((1, 1), dtype=cores[0].dtype, device=cores[0].device)
    log_scale = 0.0
    for core in cores:
        partial = torch.einsum("ab,arpq->brpq", environment, core)
        environment = torch.einsum("brpq,bspq->rs", partial, core.conj())
        del partial
        environment, increment = _normalize_layered_environment_torch(environment)
        log_scale += increment
    terminal = complex(environment[0, 0].item())
    magnitude = abs(terminal)
    if not math.isfinite(magnitude) or magnitude <= _tiny(environment):
        raise FloatingPointError("Candidate LPDO norm became zero or non-finite.")
    return log_scale + math.log(magnitude)


def _exact_layered_target_log_norm_squared_torch(
    purification: Sequence[Tensor], mpo_cores: Sequence[Tensor]
) -> float:
    """Contract ``||MPO @ purification||^2`` without forming applied cores."""

    reference = purification[0]
    environment = torch.ones(
        (1, 1, 1, 1), dtype=reference.dtype, device=reference.device
    )
    log_scale = 0.0
    for source, operator in zip(purification, mpo_cores, strict=True):
        ket_projection = torch.einsum("acuw,abiq->cuwbiq", environment, source)
        source_projection = torch.einsum(
            "cuwbiq,cdjq->uwbidj", ket_projection, source.conj()
        )
        del ket_projection
        operator_projection = torch.einsum(
            "uwbidj,uvoi->wbdjvo", source_projection, operator
        )
        del source_projection
        environment = torch.einsum(
            "wbdjvo,wxoj->bdvx", operator_projection, operator.conj()
        )
        del operator_projection
        environment, increment = _normalize_layered_environment_torch(environment)
        log_scale += increment
    terminal = complex(environment[0, 0, 0, 0].item())
    magnitude = abs(terminal)
    if not math.isfinite(magnitude) or magnitude <= _tiny(environment):
        raise FloatingPointError("Exact MPO-times-LPDO target has zero norm.")
    return log_scale + math.log(magnitude)


def _exact_layered_overlap_log_magnitude_torch(
    purification: Sequence[Tensor],
    mpo_cores: Sequence[Tensor],
    candidate: Sequence[Tensor],
) -> float | None:
    reference = purification[0]
    environment = torch.ones((1, 1, 1), dtype=reference.dtype, device=reference.device)
    log_scale = 0.0
    for fitted, source, operator in zip(
        candidate, purification, mpo_cores, strict=True
    ):
        environment = _layered_cross_left_raw_torch(environment, fitted, source, operator)
        scale = float(torch.linalg.vector_norm(environment).real.item())
        if not math.isfinite(scale):
            raise FloatingPointError("Exact layered target overlap became non-finite.")
        if scale <= _tiny(environment):
            return None
        environment = environment / scale
        log_scale += math.log(scale)
    magnitude = abs(complex(environment[0, 0, 0].item()))
    if not math.isfinite(magnitude):
        raise FloatingPointError("Exact layered target overlap became non-finite.")
    if magnitude <= _tiny(environment):
        return None
    return log_scale + math.log(magnitude)


def _exact_layered_normalized_infidelity_torch(
    purification: Sequence[Tensor],
    mpo_cores: Sequence[Tensor],
    candidate: Sequence[Tensor],
    *,
    target_log_norm_squared: float,
) -> float:
    overlap_log_magnitude = _exact_layered_overlap_log_magnitude_torch(
        purification, mpo_cores, candidate
    )
    if overlap_log_magnitude is None:
        return 1.0
    candidate_log_norm_squared = _lpdo_log_norm_squared_torch(candidate)
    log_fidelity = (
        2.0 * overlap_log_magnitude
        - target_log_norm_squared
        - candidate_log_norm_squared
    )
    fidelity = math.exp(min(0.0, log_fidelity))
    return max(0.0, min(1.0, 1.0 - fidelity))


def _project_exact_layered_two_site_factors_torch(
    left_environment: Tensor,
    first_source: Tensor,
    first_operator: Tensor,
    second_source: Tensor,
    second_operator: Tensor,
    right_environment: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return an exact factorization of the projected two-site center.

    If ``r`` is the product of the source and MPO bonds between the sites, the
    returned matrices have shapes ``(chi_left*d_i*q_i, r)`` and
    ``(r, d_j*q_j*chi_right)``.  Their product is the dense optimal two-site
    center, but that quadratic matrix is never allocated.
    """

    # Contract from both outside boundaries before joining the shared source
    # and MPO bonds.  This never constructs either raw applied one-site core.
    left_source_projection = torch.einsum(
        "xau,abiq->xubiq", left_environment, first_source
    )
    left_projection = torch.einsum(
        "xubiq,uvoi->xbvoq", left_source_projection, first_operator
    )
    del left_source_projection
    right_source_projection = torch.einsum(
        "ycw,bcjr->ywbjr", right_environment, second_source
    )
    right_projection = torch.einsum(
        "ywbjr,vwpj->bvypr", right_source_projection, second_operator
    )
    del right_source_projection
    left, source_middle, mpo_middle, first_physical, first_q = map(
        int, left_projection.shape
    )
    checked_source, checked_mpo, right, second_physical, second_q = map(
        int, right_projection.shape
    )
    if checked_source != source_middle or checked_mpo != mpo_middle:
        raise RuntimeError("Two-site exact layered projection bonds do not match.")
    left_factor = (
        left_projection.permute(0, 3, 4, 1, 2)
        .reshape(left * first_physical * first_q, source_middle * mpo_middle)
        .contiguous()
    )
    right_factor = (
        right_projection.permute(0, 1, 3, 4, 2)
        .reshape(
            source_middle * mpo_middle,
            second_physical * second_q * right,
        )
        .contiguous()
    )
    del left_projection, right_projection
    if not bool(torch.isfinite(left_factor).all().item()) or not bool(
        torch.isfinite(right_factor).all().item()
    ):
        raise FloatingPointError(
            "Exact layered two-site projection produced non-finite data."
        )
    return left_factor, right_factor


def _split_variational_two_site_factors_torch(
    left_factor: Tensor,
    right_factor: Tensor,
    *,
    left_bond: int,
    right_bond: int,
    first_physical: int,
    first_q: int,
    second_physical: int,
    second_q: int,
    max_bond: int,
    relative_cutoff: float,
    direction: Literal["left_to_right", "right_to_left"],
) -> tuple[Tensor, Tensor, float]:
    """SVD ``left_factor @ right_factor`` without forming that product."""

    rows, middle = map(int, left_factor.shape)
    checked_middle, columns = map(int, right_factor.shape)
    if checked_middle != middle:
        raise RuntimeError("Factorized two-site center has incompatible middle bonds.")
    if rows != left_bond * first_physical * first_q:
        raise RuntimeError("Factorized two-site center has an invalid row dimension.")
    if columns != second_physical * second_q * right_bond:
        raise RuntimeError(
            "Factorized two-site center has an invalid column dimension."
        )

    # X = Qx Rx and Y^H = Qy Ry imply X Y = Qx (Rx Ry^H) Qy^H.
    # Only the middle matrix is SVD-decomposed.  Its dimensions are bounded by
    # the exact source-times-MPO bond, not by (chi*d*q)^2.
    q_left, r_left = torch.linalg.qr(left_factor, mode="reduced")
    del left_factor
    q_right, r_right = torch.linalg.qr(right_factor.mH, mode="reduced")
    del right_factor
    middle_matrix = r_left @ r_right.mH
    del r_left, r_right
    middle_u, singular, middle_vh = _svd_torch_robust(middle_matrix)
    del middle_matrix
    if not bool(torch.isfinite(singular).all().item()):
        raise FloatingPointError(
            "Two-site variational SVD produced non-finite singular values."
        )
    keep = _retained_rank_torch(
        singular, max_bond=max_bond, relative_cutoff=relative_cutoff
    )
    total_weight = float(torch.sum(singular.square()).item())
    if not math.isfinite(total_weight) or total_weight <= _tiny(q_left):
        raise FloatingPointError("Two-site variational center has zero norm.")
    discarded_weight = float(torch.sum(singular[keep:].square()).item())
    relative_tail = discarded_weight / total_weight

    u_matrix = q_left @ middle_u[:, :keep]
    vh_matrix = middle_vh[:keep] @ q_right.mH
    singular = singular[:keep]
    del q_left, q_right, middle_u, middle_vh

    if direction == "left_to_right":
        first = (
            u_matrix.reshape(left_bond, first_physical, first_q, keep)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        second_matrix = singular[:, None] * vh_matrix
        second = (
            second_matrix.reshape(keep, second_physical, second_q, right_bond)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
    elif direction == "right_to_left":
        first_matrix = u_matrix * singular
        first = (
            first_matrix.reshape(left_bond, first_physical, first_q, keep)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        second = (
            vh_matrix.reshape(keep, second_physical, second_q, right_bond)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
    else:  # pragma: no cover - private callers use the literal values above.
        raise ValueError(f"Unknown two-site sweep direction {direction!r}.")
    return first, second, relative_tail


def _variational_two_site_sweep_torch(
    purification: Sequence[Tensor],
    mpo_cores: Sequence[Tensor],
    candidate: Sequence[Tensor],
    *,
    max_bond: int,
    relative_cutoff: float,
    direction: Literal["left_to_right", "right_to_left"],
) -> tuple[TorchLPDOCores, tuple[float, ...]]:
    length = len(candidate)
    discarded: list[float] = []
    if direction == "left_to_right":
        work = _right_canonicalize_torch(candidate)
        right_environments: list[Tensor | None] = [None] * (length + 1)
        right_environments[-1] = torch.ones(
            (1, 1, 1), dtype=work[0].dtype, device=work[0].device
        )
        for site in range(length - 1, -1, -1):
            right_environments[site] = _layered_cross_right_step_torch(
                right_environments[site + 1],  # type: ignore[arg-type]
                work[site],
                purification[site],
                mpo_cores[site],
            )
        left_environment = torch.ones(
            (1, 1, 1), dtype=work[0].dtype, device=work[0].device
        )
        for cut in range(length - 1):
            left_factor, right_factor = _project_exact_layered_two_site_factors_torch(
                left_environment,
                purification[cut],
                mpo_cores[cut],
                purification[cut + 1],
                mpo_cores[cut + 1],
                right_environments[cut + 2],  # type: ignore[arg-type]
            )
            work[cut], work[cut + 1], tail = _split_variational_two_site_factors_torch(
                left_factor,
                right_factor,
                left_bond=int(work[cut].shape[0]),
                right_bond=int(work[cut + 1].shape[1]),
                first_physical=int(mpo_cores[cut].shape[2]),
                first_q=int(purification[cut].shape[3]),
                second_physical=int(mpo_cores[cut + 1].shape[2]),
                second_q=int(purification[cut + 1].shape[3]),
                max_bond=max_bond,
                relative_cutoff=relative_cutoff,
                direction=direction,
            )
            discarded.append(tail)
            left_environment = _layered_cross_left_step_torch(
                left_environment,
                work[cut],
                purification[cut],
                mpo_cores[cut],
            )
    elif direction == "right_to_left":
        work, _ = canonicalize_lpdo_torch(candidate)
        left_environments: list[Tensor | None] = [None] * (length + 1)
        left_environments[0] = torch.ones(
            (1, 1, 1), dtype=work[0].dtype, device=work[0].device
        )
        for site in range(length):
            left_environments[site + 1] = _layered_cross_left_step_torch(
                left_environments[site],  # type: ignore[arg-type]
                work[site],
                purification[site],
                mpo_cores[site],
            )
        right_environment = torch.ones(
            (1, 1, 1), dtype=work[0].dtype, device=work[0].device
        )
        for cut in range(length - 2, -1, -1):
            left_factor, right_factor = _project_exact_layered_two_site_factors_torch(
                left_environments[cut],  # type: ignore[arg-type]
                purification[cut],
                mpo_cores[cut],
                purification[cut + 1],
                mpo_cores[cut + 1],
                right_environment,
            )
            work[cut], work[cut + 1], tail = _split_variational_two_site_factors_torch(
                left_factor,
                right_factor,
                left_bond=int(work[cut].shape[0]),
                right_bond=int(work[cut + 1].shape[1]),
                first_physical=int(mpo_cores[cut].shape[2]),
                first_q=int(purification[cut].shape[3]),
                second_physical=int(mpo_cores[cut + 1].shape[2]),
                second_q=int(purification[cut + 1].shape[3]),
                max_bond=max_bond,
                relative_cutoff=relative_cutoff,
                direction=direction,
            )
            discarded.append(tail)
            right_environment = _layered_cross_right_step_torch(
                right_environment,
                work[cut + 1],
                purification[cut + 1],
                mpo_cores[cut + 1],
            )
        discarded.reverse()
    else:
        raise ValueError(f"Unknown two-site sweep direction {direction!r}.")

    if not all(bool(torch.isfinite(core).all().item()) for core in work):
        raise FloatingPointError(
            "Two-site variational sweep produced non-finite candidate tensors."
        )
    work, _ = canonicalize_lpdo_torch(work, consume=True)
    return work, tuple(discarded)


@torch.no_grad()
def variational_compress_mpo_two_site_torch(
    purification: Sequence[Tensor],
    mpo_cores: Sequence[Tensor],
    initial: Sequence[Tensor] | None = None,
    *,
    max_bond: int,
    sweeps: int,
    relative_cutoff: float = 0.0,
    global_check: bool = True,
    maximum_workspace_bytes: int | None = None,
    zipup_max_bond: int | None = None,
    zipup_relative_cutoff: float | None = None,
) -> tuple[TorchLPDOCores, TwoSiteVariationalDiagnostic]:
    """Fit ``MPO @ purification`` with exact layered two-site DMRG sweeps.

    The exact target remains the implicit two-layer MPO @ purification.
    When ``initial`` is omitted, a zip-up pass (default working bond 2D),
    followed by a canonical SVD to D, supplies the initial guess. The sweeps
    fit the original exact target independently of truncations in that guess.
    ``zipup_relative_cutoff`` defaults to ``relative_cutoff``. An explicitly
    supplied ``initial`` is normalized and used without another zip-up pass.
    Neither input layer is mutated; all fits retain the input complex dtype.

    Each directional sweep projects two adjacent target sites through exact
    left/right environments, performs one reduced SVD, and caps the shared
    spatial bond at ``max_bond``.  Physical and Kraus indices are both retained
    in the local SVD row/column spaces.  A thin-QR factorization across the exact
    source-times-MPO middle bond avoids ever allocating the nominal
    ``(max_bond * d * q)^2`` projected center.  Use
    :func:`estimate_two_site_variational_workspace_torch` or
    ``maximum_workspace_bytes`` to reject an unsafe problem before allocation.
    On CUDA, omitting the explicit limit automatically reserves 20 percent of
    currently free device memory.  The estimate counts all explicit staged
    einsum, candidate, environment, QR-output, and SVD-output tensors.  Opaque
    vendor QR/SVD scratch allocations are backend-dependent, so the retained
    CUDA reserve remains necessary.
    """

    from .zipup_initial import (
        estimate_zipup_initial_workspace_torch, zipup_initial_guess_torch,
    )

    use_zipup = initial is None
    preflight_initial = purification if use_zipup else initial
    _validate_two_site_variational_inputs_torch(purification, mpo_cores, preflight_initial)
    if len(purification) < 2:
        raise ValueError(
            "Two-site variational compression requires at least two sites."
        )
    if int(max_bond) != max_bond or max_bond < 1:
        raise ValueError("The two-site maximum bond must be a positive integer.")
    if int(sweeps) != sweeps or sweeps < 1:
        raise ValueError("The number of two-site sweeps must be a positive integer.")
    if not math.isfinite(relative_cutoff) or relative_cutoff < 0.0:
        raise ValueError("The two-site relative cutoff must be nonnegative.")
    if zipup_relative_cutoff is None:
        zipup_relative_cutoff = relative_cutoff
    if use_zipup and (not math.isfinite(zipup_relative_cutoff) or not 0 <= zipup_relative_cutoff < 1):
        raise ValueError("The zip-up relative cutoff must lie in [0, 1).")
    if maximum_workspace_bytes is not None and maximum_workspace_bytes < 1:
        raise ValueError("maximum_workspace_bytes must be positive when supplied.")

    workspace = estimate_two_site_variational_workspace_torch(
        purification, mpo_cores, preflight_initial, max_bond=max_bond
    )
    peak_workspace = workspace.maximum_peak_nbytes_upper_bound
    if use_zipup:
        zipup_workspace = estimate_zipup_initial_workspace_torch(purification, mpo_cores,
            max_bond=max_bond, working_bond=zipup_max_bond)
        # The generated initial guess is owned by this call during fitting.
        peak_workspace = max(zipup_workspace,
            peak_workspace + workspace.candidate_copy_nbytes_upper_bound // 2)
    effective_workspace_limit = maximum_workspace_bytes
    if effective_workspace_limit is None and purification[0].device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(purification[0].device)
        effective_workspace_limit = int(0.8 * free_bytes)
    if (
        effective_workspace_limit is not None
        and peak_workspace > effective_workspace_limit
    ):
        raise MemoryError(
            "Exact layered two-site variational workspace estimate is "
            f"{peak_workspace / 2**30:.2f} GiB, "
            f"above the allowed {effective_workspace_limit / 2**30:.2f} GiB. "
            "Reduce max_bond, the zip-up working bond, or local Kraus dimension."
        )

    started = time.monotonic()
    initialization_details = None
    if use_zipup:
        initial, initialization_details = zipup_initial_guess_torch(purification, mpo_cores,
            max_bond=max_bond, relative_cutoff=zipup_relative_cutoff,
            working_bond=zipup_max_bond, maximum_workspace_bytes=effective_workspace_limit)
    work, _ = canonicalize_lpdo_torch(initial)
    target_log_norm_squared: float | None = None
    current_infidelity: float | None = None
    infidelity_history: list[float] = []
    if global_check:
        target_log_norm_squared = _exact_layered_target_log_norm_squared_torch(
            purification, mpo_cores
        )
        current_infidelity = _exact_layered_normalized_infidelity_torch(
            purification,
            mpo_cores,
            work,
            target_log_norm_squared=target_log_norm_squared,
        )
        infidelity_history.append(current_infidelity)
    initial_infidelity = current_infidelity

    completed = 0
    rollback_count = 0
    maximum_tails: list[float] = []
    sum_tails: list[float] = []
    tolerance = 2.0e-6 if work[0].dtype == torch.complex64 else 2.0e-11
    for sweep in range(int(sweeps)):
        direction: Literal["left_to_right", "right_to_left"] = (
            "left_to_right" if sweep % 2 == 0 else "right_to_left"
        )
        try:
            attempted, discarded = _variational_two_site_sweep_torch(
                purification,
                mpo_cores,
                work,
                max_bond=int(max_bond),
                relative_cutoff=float(relative_cutoff),
                direction=direction,
            )
            attempted_infidelity: float | None = None
            if global_check:
                if target_log_norm_squared is None or current_infidelity is None:
                    raise RuntimeError("Exact target objective was not initialized.")
                attempted_infidelity = _exact_layered_normalized_infidelity_torch(
                    purification,
                    mpo_cores,
                    attempted,
                    target_log_norm_squared=target_log_norm_squared,
                )
                if attempted_infidelity > current_infidelity + tolerance:
                    rollback_count += 1
                    warnings.warn(
                        "Two-site variational sweep worsened exact normalized "
                        "infidelity; retaining the preceding candidate.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
        except FloatingPointError:
            rollback_count += 1
            warnings.warn(
                "Two-site variational sweep produced non-finite data; retaining "
                "the preceding finite candidate.",
                RuntimeWarning,
                stacklevel=2,
            )
            break

        work = attempted
        completed += 1
        maximum_tails.append(max(discarded, default=0.0))
        sum_tails.append(float(sum(discarded)))
        if global_check:
            if attempted_infidelity is None:
                raise RuntimeError("Checked two-site sweep has no objective value.")
            current_infidelity = attempted_infidelity
            infidelity_history.append(attempted_infidelity)

    runtime_seconds = time.monotonic() - started
    return work, TwoSiteVariationalDiagnostic(
        sweeps_requested=int(sweeps),
        sweeps_completed=completed,
        accepted=completed > 0,
        rollback_count=rollback_count,
        runtime_seconds=runtime_seconds,
        initial_normalized_infidelity=initial_infidelity,
        final_normalized_infidelity=current_infidelity,
        sweep_normalized_infidelities=tuple(infidelity_history),
        sweep_maximum_relative_discarded_weights=tuple(maximum_tails),
        sweep_sum_relative_discarded_weights=tuple(sum_tails),
        maximum_relative_discarded_weight=max(maximum_tails, default=0.0),
        sum_relative_discarded_weight=float(sum(sum_tails)),
        maximum_bond=max_spatial_bond_torch(work),
        maximum_dense_center_nbytes_avoided=(
            workspace.maximum_dense_center_nbytes_avoided
        ),
        maximum_projected_center_nbytes=(workspace.maximum_projected_center_nbytes),
        maximum_workspace_nbytes_upper_bound=(
            peak_workspace
        ),
        variational_sweeps_requested=int(sweeps),
        variational_sweeps_completed=completed,
        variational_accepted=completed > 0,
        variational_runtime_seconds=runtime_seconds,
        variational_initial_normalized_infidelity=initial_infidelity,
        variational_final_normalized_infidelity=current_infidelity,
        initialization="zipup" if use_zipup else "provided",
        initialization_details=initialization_details,
    )


def _memory_estimates_torch(
    purification: Sequence[Tensor],
    mpo_cores: Sequence[Tensor],
    working_bond: int,
) -> tuple[int, int, int, int]:
    raw_bonds = tuple(
        int(core.shape[1] * operator.shape[1])
        for core, operator in zip(purification[:-1], mpo_cores[:-1], strict=True)
    )
    maximum_raw = max(raw_bonds, default=1)
    retained = tuple(min(working_bond, raw) for raw in raw_bonds)
    itemsize = purification[0].element_size()
    input_nbytes = int(
        sum(tensor_nbytes(core) for core in purification)
        + sum(tensor_nbytes(core) for core in mpo_cores)
    )
    intermediate_nbytes = 0
    largest_local_nbytes = 0
    length = len(purification)
    for site, core in enumerate(purification):
        physical_dimension = int(mpo_cores[site].shape[2])
        q_dimension = int(core.shape[3])
        left = 1 if site == 0 else retained[site - 1]
        right = 1 if site == length - 1 else retained[site]
        intermediate_nbytes += (
            left * right * physical_dimension * q_dimension * itemsize
        )
        raw_right = 1 if site == length - 1 else raw_bonds[site]
        local_nbytes = left * raw_right * physical_dimension * q_dimension * itemsize
        largest_local_nbytes = max(largest_local_nbytes, local_nbytes)
    return (
        maximum_raw,
        input_nbytes,
        int(intermediate_nbytes),
        int(largest_local_nbytes),
    )


def estimate_zipup_memory_torch(
    purification: Sequence[Tensor],
    mpo_cores: Sequence[Tensor],
    *,
    working_bond: int,
) -> ZipupMemoryEstimate:
    validate_torch_lpdo(purification)
    validate_torch_mpo(mpo_cores, len(purification))
    requested = int(working_bond)
    if requested < 1:
        raise ValueError("The zip-up working bond must be positive.")
    maximum_raw = max(
        (
            int(core.shape[1] * operator.shape[1])
            for core, operator in zip(purification[:-1], mpo_cores[:-1], strict=True)
        ),
        default=1,
    )
    effective = min(requested, maximum_raw)
    checked_raw, input_bytes, intermediate_bytes, local_bytes = _memory_estimates_torch(
        purification, mpo_cores, effective
    )
    if checked_raw != maximum_raw:
        raise RuntimeError("Inconsistent zip-up product-bond estimate.")
    return ZipupMemoryEstimate(
        requested_working_bond=requested,
        effective_working_bond=effective,
        maximum_uncompressed_product_bond=maximum_raw,
        input_tensor_nbytes=input_bytes,
        intermediate_tensor_nbytes_upper_bound=intermediate_bytes,
        largest_local_contraction_nbytes_upper_bound=local_bytes,
    )


@torch.no_grad()
def apply_mpo_zipup_first_torch(
    purification: Sequence[Tensor],
    mpo_cores: Sequence[Tensor],
    *,
    max_bond: int,
    relative_cutoff: float,
    max_bond_oversample: int | None = None,
    oversample_relative_cutoff: float | None = None,
    optimize: str = "greedy",
    variational_sweeps: int = 0,
    variational_global_check: bool = False,
) -> tuple[TorchLPDOCores, ZipupCompressionDiagnostic]:
    """Apply one small physical MPO entirely on Torch/CUDA.

    This mirrors :func:`lpdo.zipup.apply_mpo_zipup_first`.
    The uncompressed MPO product is represented as a two-layer network and is
    never materialized as a full LPDO.
    """
    validate_torch_lpdo(purification)
    validate_torch_mpo(mpo_cores, len(purification))
    if purification[0].device != mpo_cores[0].device:
        raise ValueError("LPDO and MPO must be on the same Torch device.")
    if purification[0].dtype != mpo_cores[0].dtype:
        raise ValueError("LPDO and MPO must have the same Torch dtype.")
    if max_bond < 1:
        raise ValueError("The final maximum bond must be positive.")
    if int(variational_sweeps) != variational_sweeps or variational_sweeps < 0:
        raise ValueError("The number of variational sweeps must be nonnegative.")
    if not math.isfinite(relative_cutoff) or relative_cutoff < 0.0:
        raise ValueError("The spatial relative cutoff must be nonnegative.")
    if max_bond_oversample is None:
        max_bond_oversample = 2 * int(max_bond)
    if max_bond_oversample < max_bond:
        raise ValueError("The zip-up oversample bond must be at least the final bond.")
    if oversample_relative_cutoff is None:
        oversample_relative_cutoff = relative_cutoff
    if (
        not math.isfinite(oversample_relative_cutoff)
        or oversample_relative_cutoff < 0.0
    ):
        raise ValueError("The zip-up relative cutoff must be nonnegative.")

    maximum_raw = max(
        (
            int(core.shape[1] * operator.shape[1])
            for core, operator in zip(purification[:-1], mpo_cores[:-1], strict=True)
        ),
        default=1,
    )
    requested_oversample = int(max_bond_oversample)
    working_bond = min(requested_oversample, maximum_raw)
    _, input_bytes, intermediate_bytes, local_bytes = _memory_estimates_torch(
        purification, mpo_cores, working_bond
    )

    if len(purification) == 1:
        result, direct = apply_mpo_and_compress_torch(
            purification,
            mpo_cores,
            max_bond=max_bond,
            relative_cutoff=relative_cutoff,
        )
        return result, ZipupCompressionDiagnostic(
            norm_squared_before_normalization=(
                direct.norm_squared_before_normalization
            ),
            maximum_bond=direct.maximum_bond,
            maximum_relative_discarded_weight=(
                direct.maximum_relative_discarded_weight
            ),
            sum_relative_discarded_weight=direct.sum_relative_discarded_weight,
            cut_relative_discarded_weights=(direct.cut_relative_discarded_weights),
            requested_oversample_bond=requested_oversample,
            effective_oversample_bond=1,
            maximum_uncompressed_product_bond=1,
            maximum_zipup_absolute_discarded_norm=0.0,
            zipup_cut_absolute_discarded_norms=(),
            input_tensor_nbytes=input_bytes,
            intermediate_tensor_nbytes_upper_bound=intermediate_bytes,
            largest_local_contraction_nbytes_upper_bound=local_bytes,
        )

    network = None
    site_tags: tuple[str, ...] = ()
    zipup_info = None
    split_attempts = (
        ("svd:gpu_robust", True),
        ("svd:gpu_robust", False),
        ("svd:cpu_double", False),
    )
    for attempt, (split_method, canonize_input) in enumerate(split_attempts):
        network, site_tags = _layered_network_torch(purification, mpo_cores)
        zipup_info = _TorchDiscardedNormCollector()
        try:
            network = qtn.tensor_network_1d_compress(
                network,
                method="zipup",
                site_tags=site_tags,
                max_bond=working_bond,
                cutoff=float(oversample_relative_cutoff),
                cutoff_mode="rel",
                canonize=canonize_input,
                normalize=False,
                permute_arrays=False,
                optimize=optimize,
                sweep_reverse=True,
                equalize_norms=False,
                compress_opts={
                    "method": split_method,
                    "info": zipup_info,
                    "renorm": False,
                },
                inplace=True,
            )
            break
        except torch.linalg.LinAlgError:
            if attempt + 1 == len(split_attempts):
                raise
            next_method, next_canonize = split_attempts[attempt + 1]
            warnings.warn(
                f"Zip-up decomposition with method={split_method!r}, "
                f"canonize={canonize_input} failed; "
                f"rebuilding the untouched network and retrying with "
                f"method={next_method!r}, canonize={next_canonize}.",
                RuntimeWarning,
                stacklevel=2,
            )
            del network
            if purification[0].device.type == "cuda":
                torch.cuda.empty_cache()
    if network is None or zipup_info is None:
        raise RuntimeError("Zip-up compression did not produce a network.")
    if len(zipup_info.values) != len(purification) - 1:
        raise RuntimeError(
            "Quimb returned an unexpected number of zip-up diagnostics: "
            f"{len(zipup_info.values)} instead of {len(purification) - 1}."
        )

    variational_target_cores: TorchLPDOCores | None = None
    if variational_sweeps:
        # Preserve the oversampled zip-up state before the final chi_rho SVD
        # pass.  It is a stable, bounded-bond approximation to MPO @ LPDO and
        # provides the variational sweeps with a globally consistent target.
        # Fitting this target repairs the greedy final compression without
        # materializing the raw MPO-product bond or an ill-scaled layered ALS
        # environment.
        variational_target_cores = [
            core.clone() for core in _extract_cores_torch(network, site_tags)
        ]
        variational_target_cores, _ = canonicalize_lpdo_torch(
            variational_target_cores, consume=True
        )

    relative_tails = [0.0] * (len(purification) - 1)
    for cut in range(len(purification) - 2, -1, -1):
        left_tensor = network[site_tags[cut]]
        center = network[site_tags[cut + 1]]
        flattened = center.data.reshape(-1)
        total_weight = float(torch.vdot(flattened, flattened).real.item())
        split_info: dict[str, object] = {}
        shared_bond = _single_bond_torch(left_tensor, center, cut)
        right_indices = tuple(index for index in center.inds if index != shared_bond)
        transfer, compressed_center = center.split(
            left_inds=(shared_bond,),
            right_inds=right_indices,
            get="tensors",
            max_bond=max_bond,
            cutoff=relative_cutoff,
            absorb="left",
            method="svd:gpu_robust",
            cutoff_mode="rel",
            renorm=False,
            info=split_info,
        )
        compressed_left = left_tensor @ transfer
        compressed_left.transpose_like_(left_tensor)
        compressed_center.transpose_like_(center)
        left_tensor.modify(data=compressed_left.data)
        center.modify(data=compressed_center.data)
        raw_error = split_info.get("error")
        if raw_error is None:
            error = 0.0
        elif torch.is_tensor(raw_error):
            error = float(raw_error.detach().real.item())
        else:
            error = float(raw_error)
        relative_tails[cut] = error**2 / max(total_weight, _tiny(purification[0]))

    center = network[site_tags[0]]
    flattened = center.data.reshape(-1)
    norm_squared = float(torch.vdot(flattened, flattened).real.item())
    if not math.isfinite(norm_squared) or norm_squared <= _tiny(purification[0]):
        raise FloatingPointError("Zip-up compression produced a zero norm.")
    center.modify(data=center.data / math.sqrt(norm_squared))

    variational_runtime = 0.0
    variational_accepted = False
    variational_norm_squared: float | None = None
    variational_initial_infidelity: float | None = None
    variational_final_infidelity: float | None = None
    initial_result = _extract_cores_torch(network, site_tags)
    result: TorchLPDOCores = initial_result
    if variational_sweeps:
        if variational_target_cores is None:
            raise RuntimeError("The oversampled variational target is missing.")
        if variational_global_check:
            variational_initial_infidelity = _purification_infidelity_torch(
                variational_target_cores, initial_result
            )
        variational_started = time.monotonic()
        fitted_result, variational_norm_squared = _variational_fit_purification_torch(
            variational_target_cores,
            initial_result,
            sweeps=int(variational_sweeps),
        )
        variational_runtime = time.monotonic() - variational_started
        if variational_global_check:
            variational_final_infidelity = _purification_infidelity_torch(
                variational_target_cores, fitted_result
            )
            tolerance = 2.0e-6 if purification[0].dtype == torch.complex64 else 2.0e-11
            variational_accepted = (
                variational_final_infidelity
                <= variational_initial_infidelity + tolerance
            )
        else:
            variational_accepted = True

        if variational_accepted:
            result = fitted_result
        else:
            warnings.warn(
                "Variational spatial compression worsened the checked global "
                "infidelity; retaining the zip-up/SVD initializer.",
                RuntimeWarning,
                stacklevel=2,
            )
            result = initial_result
    return result, ZipupCompressionDiagnostic(
        norm_squared_before_normalization=norm_squared,
        maximum_bond=max_spatial_bond_torch(result),
        maximum_relative_discarded_weight=max(relative_tails, default=0.0),
        sum_relative_discarded_weight=float(sum(relative_tails)),
        cut_relative_discarded_weights=tuple(relative_tails),
        requested_oversample_bond=requested_oversample,
        effective_oversample_bond=working_bond,
        maximum_uncompressed_product_bond=maximum_raw,
        maximum_zipup_absolute_discarded_norm=max(zipup_info.values, default=0.0),
        zipup_cut_absolute_discarded_norms=tuple(zipup_info.values),
        input_tensor_nbytes=input_bytes,
        intermediate_tensor_nbytes_upper_bound=intermediate_bytes,
        largest_local_contraction_nbytes_upper_bound=local_bytes,
        variational_sweeps_requested=int(variational_sweeps),
        variational_sweeps_completed=(
            int(variational_sweeps) if variational_accepted else 0
        ),
        variational_runtime_seconds=variational_runtime,
        variational_accepted=variational_accepted,
        variational_norm_squared_before_normalization=(variational_norm_squared),
        variational_initial_normalized_infidelity=(variational_initial_infidelity),
        variational_final_normalized_infidelity=(variational_final_infidelity),
    )


@torch.no_grad()
def _truncate_local_mixedness_svd_torch(
    cores: Sequence[Tensor],
    *,
    max_mixedness: int,
    relative_cutoff: float,
    consume: bool = False,
    kraus_cuts: list[KrausCutDiagnostic] | None = None,
) -> tuple[TorchLPDOCores, tuple[float, ...], float]:
    work = _right_canonicalize_torch(cores, consume=consume)
    discarded: list[float] = []
    for site in range(len(work)):
        core = work[site]
        left, right, physical, mixedness = map(int, core.shape)
        matrix = core.reshape(left * right * physical, mixedness)
        u_matrix, singular, _ = _svd_torch_robust(matrix)
        keep = _retained_rank_torch(
            singular,
            max_bond=max_mixedness,
            relative_cutoff=relative_cutoff,
        )
        total_weight = float(torch.sum(singular.square()).item())
        tail_weight = float(torch.sum(singular[keep:].square()).item())
        discarded.append(tail_weight / max(total_weight, _tiny(core)))
        if kraus_cuts is not None:
            # Reuse the SVD already needed for compression. Only this small
            # vector crosses to the host; no extra tensor-network contraction.
            values = singular.detach().cpu().double().numpy()
            weights = values**2
            weights /= max(float(weights.sum()), np.finfo(float).tiny)
            positive = weights[weights > 0.0]
            retained_weights = weights[:keep] / max(
                float(weights[:keep].sum()), np.finfo(float).tiny
            )
            retained_positive = retained_weights[retained_weights > 0.0]
            required = _retained_rank_torch(
                singular, max_bond=singular.numel(), relative_cutoff=relative_cutoff
            )
            kraus_cuts.append(KrausCutDiagnostic(
                site=site,
                input_dimension=mixedness,
                required_rank=required,
                retained_rank=keep,
                cap_limited=required > max_mixedness,
                relative_discarded_weight=discarded[-1],
                entropy_before_bits=float(-np.sum(positive * np.log2(positive))),
                entropy_after_bits=float(-np.sum(retained_positive * np.log2(retained_positive))),
                normalized_squared_singular_values=tuple(float(p) for p in weights),
            ))
        work[site] = (
            (u_matrix[:, :keep] * singular[:keep])
            .reshape(left, right, physical, keep)
            .contiguous()
        )
        if site < len(work) - 1:
            current = work[site]
            matrix = current.permute(0, 2, 3, 1).reshape(left * physical * keep, right)
            q_matrix, r_matrix = torch.linalg.qr(matrix, mode="reduced")
            new_right = int(q_matrix.shape[1])
            work[site] = (
                q_matrix.reshape(left, physical, keep, new_right)
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            work[site + 1] = torch.einsum(
                "ab,brpq->arpq", r_matrix, work[site + 1]
            ).contiguous()

    flattened = work[-1].reshape(-1)
    norm_squared = float(torch.vdot(flattened, flattened).real.item())
    if not math.isfinite(norm_squared) or norm_squared <= _tiny(work[-1]):
        raise FloatingPointError("Mixedness compression produced a zero norm.")
    work[-1] = (work[-1] / math.sqrt(norm_squared)).contiguous()
    validate_torch_lpdo(work)
    return work, tuple(discarded), norm_squared


def _normalized_environment_torch(environment: Tensor) -> Tensor:
    """Normalize a positive double-layer environment without a host sync."""
    environment = 0.5 * (environment + environment.mH)
    scale = torch.linalg.vector_norm(environment).real
    scale = torch.clamp_min(scale, _tiny(environment))
    return environment / scale


def _project_mixedness_core_torch(core: Tensor, isometry: Tensor) -> Tensor:
    """Apply ``W[old_q, new_q]`` to one local purification index."""
    return torch.einsum("lrpq,qk->lrpk", core, isometry).contiguous()


def _local_mixedness_environment_torch(
    left_environment: Tensor,
    core: Tensor,
    right_environment: Tensor,
) -> Tensor:
    """Return the Hermitian local HOOI environment on the Kraus index."""
    partial = torch.einsum("ab,arpq->brpq", left_environment, core)
    weighted = torch.einsum("brpq,rs->bspq", partial, right_environment)
    del partial
    environment = torch.einsum("bspt,bspq->tq", core.conj(), weighted)
    return 0.5 * (environment + environment.mH)


def _leading_mixedness_subspace_torch(
    environment: Tensor,
    *,
    retained_dimension: int | None,
    max_mixedness: int,
    relative_cutoff: float,
) -> tuple[Tensor, Tensor, int]:
    """Return leading eigenvectors and nonnegative eigenvalues, descending."""
    eigenvalues, eigenvectors = _eigh_torch_robust(environment)
    eigenvalues = torch.clamp_min(eigenvalues.real, 0.0)
    descending_values = torch.flip(eigenvalues, dims=(0,))
    descending_vectors = torch.flip(eigenvectors, dims=(1,))
    if retained_dimension is None:
        singular_values = torch.sqrt(descending_values)
        keep = _retained_rank_torch(
            singular_values,
            max_bond=max_mixedness,
            relative_cutoff=relative_cutoff,
        )
    else:
        keep = min(int(retained_dimension), int(environment.shape[0]))
        if keep < 1:
            raise ValueError("A retained mixedness dimension must be positive.")
    return (
        descending_vectors[:, :keep].contiguous(),
        descending_values,
        keep,
    )


def _initialize_mixedness_isometries_sthosvd_torch(
    cores: Sequence[Tensor],
    *,
    max_mixedness: int,
    relative_cutoff: float,
) -> tuple[list[Tensor], tuple[float, ...]]:
    """Build the sequential-SVD subspaces without duplicating the LPDO.

    ``cores`` must be right canonical.  The suffix environment is then the
    identity at every site.  Streaming the projected prefix environment is
    algebraically the same ST-HOSVD initializer as moving the spatial center
    with QR after every local SVD, while retaining only ``O(D^2)`` workspace.
    """
    reference = cores[0]
    left_environment = torch.ones(
        (1, 1), dtype=reference.dtype, device=reference.device
    )
    isometries: list[Tensor] = []
    relative_tails: list[float] = []
    for core in cores:
        right = int(core.shape[1])
        right_environment = torch.eye(right, dtype=core.dtype, device=core.device)
        environment = _local_mixedness_environment_torch(
            left_environment, core, right_environment
        )
        isometry, eigenvalues, keep = _leading_mixedness_subspace_torch(
            environment,
            retained_dimension=None,
            max_mixedness=max_mixedness,
            relative_cutoff=relative_cutoff,
        )
        total_weight = float(torch.sum(eigenvalues).item())
        tail_weight = float(torch.sum(eigenvalues[keep:]).item())
        relative_tails.append(tail_weight / max(total_weight, _tiny(core)))
        isometries.append(isometry)
        projected = _project_mixedness_core_torch(core, isometry)
        left_environment = _normalized_environment_torch(
            _left_transfer_torch(left_environment, projected)
        )
    return isometries, tuple(relative_tails)


def _right_projected_environments_torch(
    cores: Sequence[Tensor], isometries: Sequence[Tensor]
) -> list[Tensor]:
    reference = cores[0]
    environments: list[Tensor | None] = [None] * (len(cores) + 1)
    environments[-1] = torch.ones(
        (1, 1), dtype=reference.dtype, device=reference.device
    )
    for site in range(len(cores) - 1, -1, -1):
        projected = _project_mixedness_core_torch(cores[site], isometries[site])
        environments[site] = _normalized_environment_torch(
            _right_transfer_torch(environments[site + 1], projected)
        )
    return [environment for environment in environments if environment is not None]


def _left_projected_environments_torch(
    cores: Sequence[Tensor], isometries: Sequence[Tensor]
) -> list[Tensor]:
    reference = cores[0]
    environments: list[Tensor] = [
        torch.ones((1, 1), dtype=reference.dtype, device=reference.device)
    ]
    for core, isometry in zip(cores, isometries, strict=True):
        projected = _project_mixedness_core_torch(core, isometry)
        environments.append(
            _normalized_environment_torch(
                _left_transfer_torch(environments[-1], projected)
            )
        )
    return environments


def _projected_norm_squared_torch(
    cores: Sequence[Tensor], isometries: Sequence[Tensor]
) -> float:
    """Contract the projected norm with environment rescaling."""
    reference = cores[0]
    environment = torch.ones((1, 1), dtype=reference.dtype, device=reference.device)
    log_scale = torch.zeros(
        (), dtype=_real_dtype(reference.dtype), device=reference.device
    )
    for core, isometry in zip(cores, isometries, strict=True):
        projected = _project_mixedness_core_torch(core, isometry)
        environment = _left_transfer_torch(environment, projected)
        environment = 0.5 * (environment + environment.mH)
        scale = torch.clamp_min(
            torch.linalg.vector_norm(environment).real, _tiny(reference)
        )
        environment = environment / scale
        log_scale = log_scale + torch.log(scale)
    terminal = torch.clamp_min(environment[0, 0].real, _tiny(reference))
    value = float(torch.exp(log_scale + torch.log(terminal)).item())
    if not math.isfinite(value) or value <= 0.0:
        raise FloatingPointError("Mixedness projection produced a zero norm.")
    return value


def _maximum_projected_residual_torch(
    cores: Sequence[Tensor], isometries: Sequence[Tensor]
) -> float:
    left_environments = _left_projected_environments_torch(cores, isometries)
    right_environments = _right_projected_environments_torch(cores, isometries)
    maximum = 0.0
    for site, (core, isometry) in enumerate(zip(cores, isometries, strict=True)):
        environment = _local_mixedness_environment_torch(
            left_environments[site], core, right_environments[site + 1]
        )
        action = environment @ isometry
        residual = action - isometry @ (isometry.mH @ action)
        denominator = torch.clamp_min(
            torch.linalg.vector_norm(environment).real, _tiny(core)
        )
        value = float((torch.linalg.vector_norm(residual).real / denominator).item())
        maximum = max(maximum, value)
    return maximum


def _fixed_projector_sequential_tails_torch(
    cores: Sequence[Tensor], isometries: Sequence[Tensor],
    *,
    kraus_cuts: list[KrausCutDiagnostic] | None = None,
    max_mixedness: int | None = None,
    relative_cutoff: float = 0.0,
) -> tuple[float, ...]:
    """Return telescoping losses for the final fixed HOOI projectors.

    The source is right canonical, so every unprojected suffix environment is
    exactly the identity.  These losses have the same product as the globally
    retained norm fraction and replace the less informative initializer tails.
    """
    reference = cores[0]
    left_environment = torch.ones(
        (1, 1), dtype=reference.dtype, device=reference.device
    )
    relative_tails: list[float] = []
    for site, (core, isometry) in enumerate(zip(cores, isometries, strict=True)):
        right = int(core.shape[1])
        local = _local_mixedness_environment_torch(
            left_environment,
            core,
            torch.eye(right, dtype=core.dtype, device=core.device),
        )
        total = float(torch.trace(local).real.item())
        retained = float(torch.trace(isometry.mH @ local @ isometry).real.item())
        relative_tails.append(
            max(
                0.0,
                min(
                    1.0,
                    1.0 - retained / max(total, _tiny(core)),
                ),
            )
        )
        if kraus_cuts is not None:
            # Final HOOI projectors need not be the leading eigenspaces of
            # these sequential cuts. Record their actual retained spectrum
            # and loss, rather than incorrectly summing the spectral tail.
            values, _ = _eigh_torch_robust(local)
            values = torch.flip(torch.clamp_min(values.real, 0.0), dims=(0,))
            weights = values / torch.clamp_min(values.sum(), _tiny(core))
            projected_local = isometry.mH @ local @ isometry
            kept_values, _ = _eigh_torch_robust(0.5 * (projected_local + projected_local.mH))
            kept_values = torch.clamp_min(kept_values.real, 0.0)
            kept_weights = kept_values / torch.clamp_min(kept_values.sum(), _tiny(core))
            before = weights.detach().cpu().double().numpy()
            after = kept_weights.detach().cpu().double().numpy()
            before_positive, after_positive = before[before > 0], after[after > 0]
            required = _retained_rank_torch(
                torch.sqrt(values), max_bond=values.numel(), relative_cutoff=relative_cutoff)
            kraus_cuts.append(KrausCutDiagnostic(
                site=site, input_dimension=int(core.shape[3]), required_rank=required,
                retained_rank=int(isometry.shape[1]),
                cap_limited=required > int(max_mixedness),
                relative_discarded_weight=relative_tails[-1],
                entropy_before_bits=float(-np.sum(before_positive * np.log2(before_positive))),
                entropy_after_bits=float(-np.sum(after_positive * np.log2(after_positive))),
                normalized_squared_singular_values=tuple(float(p) for p in before),
            ))
        projected = _project_mixedness_core_torch(core, isometry)
        left_environment = _normalized_environment_torch(
            _left_transfer_torch(left_environment, projected)
        )
    return tuple(relative_tails)


@torch.no_grad()
def _truncate_local_mixedness_hooi_torch(
    cores: Sequence[Tensor],
    *,
    max_mixedness: int,
    relative_cutoff: float,
    max_sweeps: int,
    relative_tolerance: float,
    consume: bool,
) -> tuple[TorchLPDOCores, MixednessCompressionDiagnostic]:
    input_norm_squared = lpdo_norm_squared_torch(cores)
    source = _right_canonicalize_torch(cores, consume=consume)
    isometries, _ = _initialize_mixedness_isometries_sthosvd_torch(
        source,
        max_mixedness=max_mixedness,
        relative_cutoff=relative_cutoff,
    )
    initial_norm = _projected_norm_squared_torch(source, isometries)
    objective_history = [initial_norm / input_norm_squared]
    best_norm = initial_norm
    best_isometries = [isometry.clone() for isometry in isometries]
    converged = False
    sweeps_completed = 0
    stalled_sweeps = 0

    for _ in range(max_sweeps):
        right_environments = _right_projected_environments_torch(source, isometries)
        left_environment = torch.ones(
            (1, 1), dtype=source[0].dtype, device=source[0].device
        )
        for site, core in enumerate(source):
            environment = _local_mixedness_environment_torch(
                left_environment, core, right_environments[site + 1]
            )
            isometries[site], _, _ = _leading_mixedness_subspace_torch(
                environment,
                retained_dimension=int(isometries[site].shape[1]),
                max_mixedness=max_mixedness,
                relative_cutoff=relative_cutoff,
            )
            projected = _project_mixedness_core_torch(core, isometries[site])
            left_environment = _normalized_environment_torch(
                _left_transfer_torch(left_environment, projected)
            )

        left_environments = _left_projected_environments_torch(source, isometries)
        right_environment = torch.ones(
            (1, 1), dtype=source[0].dtype, device=source[0].device
        )
        for site in range(len(source) - 1, -1, -1):
            core = source[site]
            environment = _local_mixedness_environment_torch(
                left_environments[site], core, right_environment
            )
            isometries[site], _, _ = _leading_mixedness_subspace_torch(
                environment,
                retained_dimension=int(isometries[site].shape[1]),
                max_mixedness=max_mixedness,
                relative_cutoff=relative_cutoff,
            )
            projected = _project_mixedness_core_torch(core, isometries[site])
            right_environment = _normalized_environment_torch(
                _right_transfer_torch(right_environment, projected)
            )

        sweeps_completed += 1
        swept_norm = _projected_norm_squared_torch(source, isometries)
        numerical_slack = (
            64.0
            * torch.finfo(_real_dtype(source[0].dtype)).eps
            * max(best_norm, input_norm_squared)
        )
        if swept_norm + numerical_slack < best_norm:
            isometries = [item.clone() for item in best_isometries]
            swept_norm = best_norm
        elif swept_norm > best_norm:
            best_norm = swept_norm
            best_isometries = [item.clone() for item in isometries]
        objective_history.append(best_norm / input_norm_squared)
        previous = objective_history[-2]
        relative_gain = (objective_history[-1] - previous) / max(
            previous, _tiny(source[0])
        )
        if relative_gain <= relative_tolerance:
            stalled_sweeps += 1
        else:
            stalled_sweeps = 0
        if stalled_sweeps >= 2:
            converged = True
            break

    isometries = best_isometries
    maximum_residual = _maximum_projected_residual_torch(source, isometries)
    if len(objective_history) >= 2:
        final_gain = (objective_history[-1] - objective_history[-2]) / max(
            abs(objective_history[-2]), _tiny(source[0])
        )
        residual_tolerance = max(
            10.0 * relative_tolerance,
            256.0 * torch.finfo(_real_dtype(source[0].dtype)).eps,
        )
        converged = converged or (
            final_gain <= relative_tolerance and maximum_residual <= residual_tolerance
        )
    elif max_sweeps == 0:
        converged = maximum_residual <= max(
            10.0 * relative_tolerance,
            256.0 * torch.finfo(_real_dtype(source[0].dtype)).eps,
        )
    kraus_cuts: list[KrausCutDiagnostic] = []
    relative_tails = _fixed_projector_sequential_tails_torch(
        source, isometries, kraus_cuts=kraus_cuts,
        max_mixedness=max_mixedness, relative_cutoff=relative_cutoff)
    for site in range(len(source)):
        source[site] = _project_mixedness_core_torch(source[site], isometries[site])
    result, canonical = canonicalize_lpdo_torch(source, consume=True)
    retained_fraction = canonical.norm_squared_before_normalization / input_norm_squared
    if abs(retained_fraction - objective_history[-1]) <= 2.0e-6 * max(
        1.0, abs(retained_fraction)
    ):
        objective_history[-1] = retained_fraction
    return result, MixednessCompressionDiagnostic(
        method="hooi",
        input_norm_squared=input_norm_squared,
        norm_squared_before_normalization=(canonical.norm_squared_before_normalization),
        retained_norm_fraction=retained_fraction,
        local_relative_discarded_weights=relative_tails,
        sweeps_completed=sweeps_completed,
        objective_history=tuple(objective_history),
        maximum_projected_residual=maximum_residual,
        converged=converged,
        kraus_cuts=tuple(kraus_cuts),
    )


@torch.no_grad()
def compress_local_mixedness_torch(
    cores: Sequence[Tensor],
    *,
    max_mixedness: int,
    relative_cutoff: float,
    mixedness_method: Literal["svd", "hooi", "uhlmann_circuit"] = "svd",
    hooi_max_sweeps: int = 2,
    hooi_relative_tolerance: float = 1.0e-7,
    uhlmann_circuit_depth: int = 1,
    uhlmann_projector_rank: int = 2,
    uhlmann_sweeps: int = 2,
    uhlmann_local_iterations: int = 2,
    uhlmann_relative_tolerance: float = 1.0e-6,
    uhlmann_seed: int = 1234,
    consume: bool = False,
) -> tuple[TorchLPDOCores, MixednessCompressionDiagnostic]:
    """Compress local Kraus legs by direct ST-HOSVD or variational HOOI.

    HOOI keeps the requested local dimensions fixed after the direct-SVD
    initializer and performs bidirectional exact coordinate updates.  Each
    update selects the leading eigenspace of its positive local environment;
    the reported global retained purification norm is therefore monotone up
    to guarded floating-point roundoff.
    """
    validate_torch_lpdo(cores)
    if max_mixedness < 1:
        raise ValueError("The maximum mixedness dimension must be positive.")
    if not math.isfinite(relative_cutoff) or relative_cutoff < 0.0:
        raise ValueError("The mixedness relative cutoff must be nonnegative.")
    if mixedness_method not in ("svd", "hooi", "uhlmann_circuit"):
        raise ValueError(
            "mixedness_method must be 'svd', 'hooi', or 'uhlmann_circuit', got "
            f"{mixedness_method!r}."
        )
    if int(hooi_max_sweeps) != hooi_max_sweeps or hooi_max_sweeps < 0:
        raise ValueError("hooi_max_sweeps must be a nonnegative integer.")
    if not math.isfinite(hooi_relative_tolerance) or hooi_relative_tolerance < 0.0:
        raise ValueError("hooi_relative_tolerance must be nonnegative.")

    if uhlmann_circuit_depth < 0:
        raise ValueError("uhlmann_circuit_depth must be nonnegative.")
    if uhlmann_projector_rank < 1:
        raise ValueError("uhlmann_projector_rank must be positive.")
    if uhlmann_sweeps < 0:
        raise ValueError("uhlmann_sweeps must be nonnegative.")
    if uhlmann_local_iterations < 1:
        raise ValueError("uhlmann_local_iterations must be positive.")
    if (
        not math.isfinite(uhlmann_relative_tolerance)
        or uhlmann_relative_tolerance < 0.0
    ):
        raise ValueError("uhlmann_relative_tolerance must be nonnegative.")

    if mixedness_method == "hooi":
        return _truncate_local_mixedness_hooi_torch(
            cores,
            max_mixedness=max_mixedness,
            relative_cutoff=relative_cutoff,
            max_sweeps=hooi_max_sweeps,
            relative_tolerance=hooi_relative_tolerance,
            consume=consume,
        )

    if mixedness_method == "uhlmann_circuit":
        # Import lazily so the ordinary SVD path pays no prototype import or
        # initialization cost.  The structured circuit consists only of
        # product embeddings and exact rank-two nearest-neighbour gates; it
        # never materializes the exponentially large Uhlmann polar matrix.
        from .uhlmann_tn import (
            optimize_uhlmann_tn,
            svd_isometry_initializer_torch,
        )

        input_norm_squared = lpdo_norm_squared_torch(cores)
        source_dimensions = {int(core.shape[3]) for core in cores}
        if len(source_dimensions) != 1:
            raise ValueError(
                "The Uhlmann circuit currently requires a uniform source "
                "Kraus dimension."
            )
        source_dimension = next(iter(source_dimensions))
        if source_dimension <= max_mixedness:
            # Reuse the established production SVD path exactly while the
            # cap is inactive.  This avoids introducing eigensolver/QR
            # roundoff before the first trace that actually needs a circuit,
            # which is important for a strict complex64 trajectory comparison.
            result, local_tails, norm_squared = _truncate_local_mixedness_svd_torch(
                cores,
                max_mixedness=max_mixedness,
                relative_cutoff=relative_cutoff,
                consume=consume,
            )
            retained_fraction = float(
                math.prod(max(0.0, 1.0 - tail) for tail in local_tails)
            )
            return result, MixednessCompressionDiagnostic(
                method="uhlmann_circuit",
                input_norm_squared=input_norm_squared,
                norm_squared_before_normalization=norm_squared,
                retained_norm_fraction=retained_fraction,
                local_relative_discarded_weights=local_tails,
                sweeps_completed=0,
                objective_history=(retained_fraction,),
                maximum_projected_residual=0.0,
                converged=True,
                uhlmann_fidelity_lower_bound=retained_fraction,
                uhlmann_certified_tail=max(0.0, 1.0 - retained_fraction),
                uhlmann_initial_svd_retained_norm_fraction=retained_fraction,
                uhlmann_maximum_auxiliary_bond=1,
                uhlmann_runtime_seconds=0.0,
            )
        candidate, embeddings, initialization = svd_isometry_initializer_torch(
            cores,
            max_mixedness=max_mixedness,
            relative_cutoff=relative_cutoff,
        )
        retained_dimensions = {int(core.shape[3]) for core in candidate}
        if len(retained_dimensions) != 1:
            raise ValueError(
                "The Uhlmann circuit currently requires a uniform retained "
                "Kraus dimension."
            )
        result, _, uhlmann = optimize_uhlmann_tn(
            cores,
            candidate,
            circuit_depth=uhlmann_circuit_depth,
            projector_rank=min(uhlmann_projector_rank, source_dimension),
            sweeps=uhlmann_sweeps,
            local_iterations=uhlmann_local_iterations,
            relative_tolerance=uhlmann_relative_tolerance,
            optimize_candidate=True,
            seed=uhlmann_seed,
            initial_embeddings=embeddings,
        )
        history = tuple(
            max(0.0, min(1.0, float(value))) for value in uhlmann.lower_fidelity_history
        )
        fidelity_lower_bound = history[-1]
        reference_norm = input_norm_squared * initialization.retained_norm_fraction
        return result, MixednessCompressionDiagnostic(
            method="uhlmann_circuit",
            input_norm_squared=input_norm_squared,
            norm_squared_before_normalization=reference_norm,
            retained_norm_fraction=fidelity_lower_bound,
            local_relative_discarded_weights=(
                initialization.local_relative_discarded_weights
            ),
            sweeps_completed=uhlmann.sweeps_completed,
            objective_history=history,
            maximum_projected_residual=0.0,
            converged=uhlmann.converged,
            uhlmann_fidelity_lower_bound=fidelity_lower_bound,
            uhlmann_certified_tail=max(0.0, 1.0 - fidelity_lower_bound),
            uhlmann_initial_svd_retained_norm_fraction=(
                initialization.retained_norm_fraction
            ),
            uhlmann_maximum_auxiliary_bond=uhlmann.maximum_auxiliary_bond,
            uhlmann_runtime_seconds=uhlmann.runtime_seconds,
        )

    kraus_cuts: list[KrausCutDiagnostic] = []
    result, relative_tails, norm_squared = _truncate_local_mixedness_svd_torch(
        cores,
        max_mixedness=max_mixedness,
        relative_cutoff=relative_cutoff,
        consume=consume,
        kraus_cuts=kraus_cuts,
    )
    retained_fraction = float(
        math.prod(max(0.0, 1.0 - tail) for tail in relative_tails)
    )
    input_norm_squared = norm_squared / max(retained_fraction, _tiny(result[0]))
    return result, MixednessCompressionDiagnostic(
        method="svd",
        input_norm_squared=input_norm_squared,
        norm_squared_before_normalization=norm_squared,
        retained_norm_fraction=retained_fraction,
        local_relative_discarded_weights=relative_tails,
        sweeps_completed=0,
        objective_history=(retained_fraction,),
        maximum_projected_residual=0.0,
        converged=True,
        kraus_cuts=tuple(kraus_cuts),
    )


def _compress_traced_bath_cores_torch(
    system: TorchLPDOCores,
    v_dimensions: Sequence[int],
    *,
    max_v: int,
    relative_cutoff: float,
    mixedness_method: Literal["svd", "hooi", "uhlmann_circuit"] = "svd",
    hooi_max_sweeps: int = 2,
    hooi_relative_tolerance: float = 1.0e-7,
    uhlmann_circuit_depth: int = 1,
    uhlmann_projector_rank: int = 2,
    uhlmann_sweeps: int = 2,
    uhlmann_local_iterations: int = 2,
    uhlmann_relative_tolerance: float = 1.0e-6,
    uhlmann_seed: int = 1234,
    consume: bool,
) -> tuple[TorchLPDOCores, BathTraceDiagnostic]:
    validate_torch_lpdo(system)
    system, mixedness = compress_local_mixedness_torch(
        system,
        max_mixedness=max_v,
        relative_cutoff=relative_cutoff,
        mixedness_method=mixedness_method,
        hooi_max_sweeps=hooi_max_sweeps,
        hooi_relative_tolerance=hooi_relative_tolerance,
        uhlmann_circuit_depth=uhlmann_circuit_depth,
        uhlmann_projector_rank=uhlmann_projector_rank,
        uhlmann_sweeps=uhlmann_sweeps,
        uhlmann_local_iterations=uhlmann_local_iterations,
        uhlmann_relative_tolerance=uhlmann_relative_tolerance,
        uhlmann_seed=uhlmann_seed,
        consume=consume,
    )
    return system, BathTraceDiagnostic(
        norm_squared_before_normalization=(mixedness.norm_squared_before_normalization),
        v_dimensions=tuple(v_dimensions),
        q_dimensions=tuple(int(core.shape[3]) for core in system),
        maximum_bath_factor_relative_discarded_weight=0.0,
        maximum_local_q_relative_discarded_weight=max(
            mixedness.local_relative_discarded_weights, default=0.0
        ),
        bath_factor_relative_discarded_weights=(0.0,) * len(v_dimensions),
        local_q_relative_discarded_weights=(mixedness.local_relative_discarded_weights),
        maximum_bond=max_spatial_bond_torch(system),
        mixedness_method=mixedness.method,
        mixedness_retained_norm_fraction=mixedness.retained_norm_fraction,
        mixedness_sweeps_completed=mixedness.sweeps_completed,
        mixedness_objective_history=mixedness.objective_history,
        mixedness_maximum_projected_residual=(mixedness.maximum_projected_residual),
        mixedness_converged=mixedness.converged,
        uhlmann_fidelity_lower_bound=mixedness.uhlmann_fidelity_lower_bound,
        uhlmann_certified_tail=mixedness.uhlmann_certified_tail,
        uhlmann_initial_svd_retained_norm_fraction=(
            mixedness.uhlmann_initial_svd_retained_norm_fraction
        ),
        uhlmann_maximum_auxiliary_bond=(mixedness.uhlmann_maximum_auxiliary_bond),
        uhlmann_runtime_seconds=mixedness.uhlmann_runtime_seconds,
        kraus_cuts=mixedness.kraus_cuts,
    )


@torch.no_grad()
def trace_interleaved_baths_torch(
    joint: Sequence[Tensor],
    *,
    max_v: int,
    relative_cutoff: float,
    mixedness_method: Literal["svd", "hooi", "uhlmann_circuit"] = "svd",
    hooi_max_sweeps: int = 2,
    hooi_relative_tolerance: float = 1.0e-7,
    uhlmann_circuit_depth: int = 1,
    uhlmann_projector_rank: int = 2,
    uhlmann_sweeps: int = 2,
    uhlmann_local_iterations: int = 2,
    uhlmann_relative_tolerance: float = 1.0e-6,
    uhlmann_seed: int = 1234,
    consume: bool = False,
) -> tuple[TorchLPDOCores, BathTraceDiagnostic]:
    """Trace interleaved baths, then compress the fused Kraus legs."""
    validate_torch_lpdo(joint)
    if len(joint) % 2:
        raise ValueError("An interleaved system--bath LPDO must have even length.")
    if consume and not isinstance(joint, list):
        raise TypeError("consume=True requires a mutable joint LPDO list.")
    joint_work = joint

    system: TorchLPDOCores = []
    v_dimensions: list[int] = []
    for pair in range(len(joint_work) // 2):
        system_core = joint_work[2 * pair]
        bath_core = joint_work[2 * pair + 1]
        if system_core is None or bath_core is None:
            raise ValueError("The joint LPDO was already consumed.")
        if int(system_core.shape[2]) != 2 or int(bath_core.shape[2]) != 2:
            raise ValueError("Interleaved system and bath tensors must be qubits.")
        bath_auxiliary = int(bath_core.shape[2]) * int(bath_core.shape[3])
        absorbed = torch.einsum("lrpq,rsbk->lspqbk", system_core, bath_core)
        system.append(
            absorbed.reshape(
                int(system_core.shape[0]),
                int(bath_core.shape[1]),
                int(system_core.shape[2]),
                int(system_core.shape[3]) * bath_auxiliary,
            ).contiguous()
        )
        v_dimensions.append(bath_auxiliary)
        if consume:
            joint_work[2 * pair] = None  # type: ignore[index,assignment]
            joint_work[2 * pair + 1] = None  # type: ignore[index,assignment]

    return _compress_traced_bath_cores_torch(
        system,
        v_dimensions,
        max_v=max_v,
        relative_cutoff=relative_cutoff,
        mixedness_method=mixedness_method,
        hooi_max_sweeps=hooi_max_sweeps,
        hooi_relative_tolerance=hooi_relative_tolerance,
        uhlmann_circuit_depth=uhlmann_circuit_depth,
        uhlmann_projector_rank=uhlmann_projector_rank,
        uhlmann_sweeps=uhlmann_sweeps,
        uhlmann_local_iterations=uhlmann_local_iterations,
        uhlmann_relative_tolerance=uhlmann_relative_tolerance,
        uhlmann_seed=uhlmann_seed,
        consume=consume,
    )


@torch.no_grad()
def trace_paired_baths_torch(
    paired: Sequence[Tensor],
    *,
    max_v: int,
    relative_cutoff: float,
    mixedness_method: Literal["svd", "hooi", "uhlmann_circuit"] = "svd",
    hooi_max_sweeps: int = 2,
    hooi_relative_tolerance: float = 1.0e-7,
    uhlmann_circuit_depth: int = 1,
    uhlmann_projector_rank: int = 2,
    uhlmann_sweeps: int = 2,
    uhlmann_local_iterations: int = 2,
    uhlmann_relative_tolerance: float = 1.0e-6,
    uhlmann_seed: int = 1234,
    consume: bool = False,
) -> tuple[TorchLPDOCores, BathTraceDiagnostic]:
    """Trace the bath inside each physical-dimension-four supersite.

    ``P=2*s+b`` is reshaped to separate ``s`` and ``b``; the bath physical
    index is then folded directly into the local Kraus index.  It is never
    summed coherently and no bath-tensor SVD is performed.
    """
    validate_torch_lpdo(paired)
    if consume and not isinstance(paired, list):
        raise TypeError("consume=True requires a mutable paired LPDO list.")
    paired_work = paired
    system: TorchLPDOCores = []
    v_dimensions: list[int] = []
    for site in range(len(paired_work)):
        core = paired_work[site]
        if core is None:
            raise ValueError("The paired LPDO was already consumed.")
        left, right, physical, mixedness = map(int, core.shape)
        if physical != 4:
            raise ValueError(f"Paired tensor {site} must have physical dimension four.")
        traced = (
            core.reshape(left, right, 2, 2, mixedness)
            .permute(0, 1, 2, 4, 3)
            .reshape(left, right, 2, 2 * mixedness)
            .contiguous()
        )
        system.append(traced)
        v_dimensions.append(2)
        if consume:
            paired_work[site] = None  # type: ignore[index,assignment]

    return _compress_traced_bath_cores_torch(
        system,
        v_dimensions,
        max_v=max_v,
        relative_cutoff=relative_cutoff,
        mixedness_method=mixedness_method,
        hooi_max_sweeps=hooi_max_sweeps,
        hooi_relative_tolerance=hooi_relative_tolerance,
        uhlmann_circuit_depth=uhlmann_circuit_depth,
        uhlmann_projector_rank=uhlmann_projector_rank,
        uhlmann_sweeps=uhlmann_sweeps,
        uhlmann_local_iterations=uhlmann_local_iterations,
        uhlmann_relative_tolerance=uhlmann_relative_tolerance,
        uhlmann_seed=uhlmann_seed,
        consume=consume,
    )


def _left_transfer_torch(
    environment: Tensor,
    core: Tensor,
    operator: Tensor | None = None,
) -> Tensor:
    partial = torch.einsum("ab,arpq->brpq", environment, core)
    if operator is not None:
        partial = torch.einsum("brpq,up->bruq", partial, operator)
        return torch.einsum("bruq,bsuq->rs", partial, core.conj())
    return torch.einsum("brpq,bspq->rs", partial, core.conj())


def _right_transfer_torch(environment: Tensor, core: Tensor) -> Tensor:
    partial = torch.einsum("arpq,rs->aspq", core, environment)
    return torch.einsum("aspq,bspq->ab", partial, core.conj())


def _close_torch(left: Tensor, right: Tensor) -> complex:
    if tuple(left.shape) != tuple(right.shape):
        raise ValueError("Observable environments have mismatched shapes.")
    return complex(torch.einsum("rs,rs->", left, right).item())


@torch.no_grad()
def measure_lpdo_torch(
    cores: Sequence[Tensor],
    *,
    center: int | None = None,
    distances: Sequence[int] | None = None,
    imaginary_tolerance: float | None = None,
    system_jx: float = 1.0,
    system_jy: float = 1.0,
    system_jz: float = 0.0,
    system_hx: float = 0.0,
    system_hy: float = 0.0,
    system_hz: float = 0.0,
) -> LPDOObservableResult:
    """Measure trace, configured system energy, and central ZZ correlations."""
    validate_torch_lpdo(cores)
    length = len(cores)
    if center is None:
        center = (length - 1) // 2
    center = int(center)
    if not 0 <= center < length:
        raise ValueError("The requested ZZ center is outside the chain.")
    if distances is None:
        selected = tuple(range(1, length - center))
    else:
        selected = tuple(int(value) for value in distances)
    if len(set(selected)) != len(selected):
        raise ValueError("ZZ distances must not contain duplicates.")
    if any(value < 1 or center + value >= length for value in selected):
        raise ValueError("A requested ZZ distance is outside the chain.")
    if imaginary_tolerance is None:
        imaginary_tolerance = 2.0e-5 if cores[0].dtype == torch.complex64 else 1.0e-9

    reference = cores[0]
    right: list[Tensor | None] = [None] * (length + 1)
    right[-1] = torch.ones((1, 1), dtype=reference.dtype, device=reference.device)
    for site in range(length - 1, -1, -1):
        suffix = right[site + 1]
        assert suffix is not None
        right[site] = _right_transfer_torch(suffix, cores[site])
    trace_value = complex(right[0][0, 0].item())  # type: ignore[index]
    if not math.isfinite(trace_value.real) or not math.isfinite(trace_value.imag):
        raise FloatingPointError("LPDO trace is non-finite.")
    if trace_value.real <= _tiny(reference):
        raise FloatingPointError("LPDO trace is not positive.")

    x = torch.tensor(
        [[0.0, 1.0], [1.0, 0.0]],
        dtype=reference.dtype,
        device=reference.device,
    )
    y = torch.tensor(
        [[0.0, -1.0j], [1.0j, 0.0]],
        dtype=reference.dtype,
        device=reference.device,
    )
    z = torch.tensor(
        [[1.0, 0.0], [0.0, -1.0]],
        dtype=reference.dtype,
        device=reference.device,
    )
    left = torch.ones((1, 1), dtype=reference.dtype, device=reference.device)
    energy_value = 0.0 + 0.0j
    for site in range(length):
        for coefficient, pauli in (
            (float(system_hx), x),
            (float(system_hy), y),
            (float(system_hz), z),
        ):
            if coefficient != 0.0:
                carrier = _left_transfer_torch(left, cores[site], pauli)
                suffix = right[site + 1]
                assert suffix is not None
                energy_value += coefficient * _close_torch(carrier, suffix)
        if site < length - 1:
            for coefficient, pauli in (
                (float(system_jx), x),
                (float(system_jy), y),
                (float(system_jz), z),
            ):
                if coefficient == 0.0:
                    continue
                carrier = _left_transfer_torch(left, cores[site], pauli)
                carrier = _left_transfer_torch(carrier, cores[site + 1], pauli)
                suffix = right[site + 2]
                assert suffix is not None
                energy_value += coefficient * _close_torch(carrier, suffix)
        left = _left_transfer_torch(left, cores[site])

    zz_values = np.empty(len(selected), dtype=np.complex128)
    if selected:
        targets = {
            center + distance: position for position, distance in enumerate(selected)
        }
        left = torch.ones((1, 1), dtype=reference.dtype, device=reference.device)
        for site in range(center):
            left = _left_transfer_torch(left, cores[site])
        carrier = _left_transfer_torch(left, cores[center], z)
        for site in range(center + 1, length):
            if site in targets:
                closed = _left_transfer_torch(carrier, cores[site], z)
                suffix = right[site + 1]
                assert suffix is not None
                zz_values[targets[site]] = _close_torch(closed, suffix)
            carrier = _left_transfer_torch(carrier, cores[site])

    normalized_energy = energy_value / trace_value
    normalized_zz = zz_values / trace_value
    maximum_imaginary = max(
        abs(trace_value.imag),
        abs(normalized_energy.imag),
        float(np.max(np.abs(normalized_zz.imag), initial=0.0)),
    )
    scale = max(
        1.0,
        abs(trace_value.real),
        abs(normalized_energy.real),
        float(np.max(np.abs(normalized_zz.real), initial=0.0)),
    )
    if maximum_imaginary > float(imaginary_tolerance) * scale:
        raise FloatingPointError(
            "LPDO observables have an excessive imaginary residue: "
            f"{maximum_imaginary:.3e}."
        )
    return LPDOObservableResult(
        trace=float(trace_value.real),
        energy=float(normalized_energy.real),
        zz_distances=np.asarray(selected, dtype=np.int64),
        zz_correlations=np.ascontiguousarray(normalized_zz.real),
        maximum_imaginary_residue=float(maximum_imaginary),
    )


def _torch_cores_to_mps(cores: Sequence[Tensor]) -> qtn.MatrixProductState:
    validate_torch_mps(cores)
    arrays: list[Tensor] = []
    for site, core in enumerate(cores):
        array = core
        if len(cores) == 1:
            array = array[0, 0]
        elif site == 0:
            array = array[0]
        elif site == len(cores) - 1:
            array = array[:, 0]
        arrays.append(array)
    return qtn.MatrixProductState(
        arrays,
        shape="lrp",
        site_tag_id="I{}",
        site_ind_id="k{}",
    )


def _torch_lpdo_transpose_mpo(
    cores: Sequence[Tensor],
) -> qtn.MatrixProductOperator:
    """View ``S.T`` as a rectangular Torch MPO without copying LPDO data."""
    validate_torch_lpdo(cores)
    arrays: list[Tensor] = []
    for site, core in enumerate(cores):
        # S.T maps the target physical index p to the purification index q.
        array = core.permute(0, 1, 3, 2)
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


def _scalar_complex(value: object) -> complex:
    if torch.is_tensor(value):
        return complex(value.detach().item())
    return complex(value)  # type: ignore[arg-type]


@torch.no_grad()
def ground_state_fidelity_torch(
    cores: Sequence[Tensor],
    ground_state_cores: Sequence[Tensor],
    *,
    max_bond: int,
    max_bond_oversample: int | None = None,
    cutoff: float | None = None,
    cutoff_oversample: float | None = None,
    trace: float | None = None,
    imaginary_tolerance: float | None = None,
) -> GroundStateFidelityDiagnostic:
    """Compute ``||S^dagger |psi_0>||^2 / Tr(rho)`` on the Torch device.

    The rectangular product is compressed with Quimb's zip-up-first path, so
    the raw ``chi_rho * D_0`` spatial bond is never formed globally.  This is
    the CUDA counterpart of :func:`observables.ground_state_fidelity`.
    """
    validate_torch_lpdo(cores)
    validate_torch_mps(ground_state_cores)
    if len(cores) != len(ground_state_cores):
        raise ValueError("The LPDO and ground-state MPS lengths do not match.")
    reference = cores[0]
    if any(
        core.device != reference.device or core.dtype != reference.dtype
        for core in ground_state_cores
    ):
        raise ValueError(
            "The LPDO and ground-state MPS must share one dtype and device."
        )
    max_bond = int(max_bond)
    if max_bond < 1:
        raise ValueError("The fidelity contraction bond must be positive.")
    if max_bond_oversample is None:
        max_bond_oversample = max_bond + max(16, max_bond // 2)
    max_bond_oversample = int(max_bond_oversample)
    if max_bond_oversample < max_bond:
        raise ValueError("The fidelity oversample bond cannot be below max_bond.")
    if cutoff is None:
        cutoff = 1.0e-7 if reference.dtype == torch.complex64 else 1.0e-12
    if cutoff_oversample is None:
        cutoff_oversample = (
            min(float(cutoff), 5.0e-8)
            if reference.dtype == torch.complex64
            else min(float(cutoff), 1.0e-13)
        )
    if not math.isfinite(float(cutoff)) or float(cutoff) < 0.0:
        raise ValueError("The fidelity cutoff must be finite and nonnegative.")
    if not math.isfinite(float(cutoff_oversample)) or float(cutoff_oversample) < 0.0:
        raise ValueError(
            "The fidelity oversample cutoff must be finite and nonnegative."
        )
    if imaginary_tolerance is None:
        imaginary_tolerance = 2.0e-5 if reference.dtype == torch.complex64 else 1.0e-9

    if trace is None:
        trace_value = measure_lpdo_torch(cores, distances=()).trace
    else:
        trace_value = float(trace)
    if not math.isfinite(trace_value) or trace_value <= _tiny(reference):
        raise FloatingPointError(f"LPDO trace must be positive, got {trace_value}.")

    ground_state = _torch_cores_to_mps(ground_state_cores)
    target_norm_value = _scalar_complex(ground_state.H @ ground_state)
    if not math.isfinite(target_norm_value.real) or target_norm_value.real <= _tiny(
        reference
    ):
        raise FloatingPointError("The ground-state MPS norm is not positive.")

    if len(cores) == 1:
        target_dense = ground_state_cores[0][0, 0]
        projected_dense = cores[0][0, 0].mT @ target_dense.conj()
        numerator_value = complex(torch.vdot(projected_dense, projected_dense).item())
        output_max_bond = 1
    else:
        transpose_mpo = _torch_lpdo_transpose_mpo(cores)
        projected = ground_state.conj().gate_with_mpo(
            transpose_mpo,
            method="zipup-first",
            max_bond=max_bond,
            max_bond_oversample=max_bond_oversample,
            cutoff=float(cutoff),
            cutoff_oversample=float(cutoff_oversample),
            optimize="greedy",
        )
        numerator_value = _scalar_complex(projected.H @ projected)
        output_max_bond = int(projected.max_bond())
    scale = max(1.0, abs(target_norm_value.real), abs(numerator_value.real))
    maximum_imaginary = max(abs(target_norm_value.imag), abs(numerator_value.imag))
    if maximum_imaginary > float(imaginary_tolerance) * scale:
        raise FloatingPointError(
            "GPU fidelity contraction has excessive imaginary residue: "
            f"{maximum_imaginary:.3e}."
        )
    numerator = float(numerator_value.real)
    if numerator < -float(imaginary_tolerance) * scale:
        raise FloatingPointError(f"Fidelity numerator is negative: {numerator}.")
    numerator = max(0.0, numerator)
    target_norm = float(target_norm_value.real)
    raw_product_bond = max(
        (int(core.shape[1]) for core in cores[:-1]), default=1
    ) * max((int(core.shape[1]) for core in ground_state_cores[:-1]), default=1)
    return GroundStateFidelityDiagnostic(
        fidelity=float(numerator / (trace_value * target_norm)),
        numerator=numerator,
        trace=trace_value,
        target_norm_squared=target_norm,
        output_max_bond=output_max_bond,
        configured_max_bond=max_bond,
        configured_oversample_bond=max_bond_oversample,
        raw_product_bond_upper_bound=int(raw_product_bond),
        cutoff=float(cutoff),
        cutoff_oversample=float(cutoff_oversample),
        maximum_imaginary_residue=float(maximum_imaginary),
    )


@torch.no_grad()
def lpdo_to_purification_matrix_torch(
    cores: Sequence[Tensor], *, maximum_entries: int = 4_000_000
) -> Tensor:
    validate_torch_lpdo(cores)
    physical_dimension = int(np.prod([int(core.shape[2]) for core in cores]))
    purification_dimension = int(np.prod([int(core.shape[3]) for core in cores]))
    entries = physical_dimension * purification_dimension
    if entries > maximum_entries:
        raise MemoryError(
            f"Dense purification would contain {entries:,} entries; guard is "
            f"{maximum_entries:,}."
        )
    tensor = cores[0][0].permute(1, 2, 0)
    for core in cores[1:]:
        tensor = torch.tensordot(tensor, core, dims=([-1], [0]))
        tensor = torch.movedim(tensor, -3, -1)
    tensor = tensor.select(-1, 0)
    physical_axes = tuple(range(0, 2 * len(cores), 2))
    mixedness_axes = tuple(range(1, 2 * len(cores), 2))
    return (
        tensor.permute(physical_axes + mixedness_axes)
        .reshape(physical_dimension, purification_dimension)
        .contiguous()
    )


@torch.no_grad()
def lpdo_to_dense_density_torch(
    cores: Sequence[Tensor], *, maximum_entries: int = 4_000_000
) -> Tensor:
    purification = lpdo_to_purification_matrix_torch(
        cores, maximum_entries=maximum_entries
    )
    return (purification @ purification.conj().mT).contiguous()


__all__ = (
    "CanonicalizationDiagnostic",
    "TwoSiteVariationalDiagnostic",
    "TwoSiteVariationalWorkspaceEstimate",
    "TorchLPDOCores",
    "TorchMPOCores",
    "adjoint_torch_cores",
    "apply_mpo_and_compress_torch",
    "apply_mpo_zipup_first_torch",
    "apply_physical_mpo_torch",
    "attach_interleaved_zero_baths_torch",
    "attach_paired_zero_baths_torch",
    "canonicalize_lpdo_torch",
    "compress_local_mixedness_torch",
    "compress_spatial_bonds_torch",
    "estimate_zipup_memory_torch",
    "estimate_two_site_variational_workspace_torch",
    "fuse_interleaved_mpo_pairs_torch",
    "ground_state_fidelity_torch",
    "lpdo_nbytes_torch",
    "lpdo_norm_squared_torch",
    "lpdo_to_dense_density_torch",
    "lpdo_to_purification_matrix_torch",
    "max_spatial_bond_torch",
    "measure_lpdo_torch",
    "numpy_cores_to_torch",
    "product_lpdo_torch",
    "tensor_nbytes",
    "trace_interleaved_baths_torch",
    "trace_paired_baths_torch",
    "variational_compress_mpo_two_site_torch",
    "validate_torch_lpdo",
    "validate_torch_mps",
    "validate_torch_mpo",
)
