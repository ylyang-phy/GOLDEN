"""Numerical kernels selected from the validated LPDO implementation."""

from __future__ import annotations
from robust_linalg import svd as robust_svd

from dataclasses import dataclass

from contextlib import contextmanager

from contextvars import ContextVar

import math

import time

from typing import Literal, Sequence

import warnings

import numpy as np

import torch

from lpdo_sim._kernels.lpdo import SpatialCompressionDiagnostic

Tensor = torch.Tensor


TorchLPDOCores = list[Tensor]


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
        return robust_svd(matrix, full_matrices=False, **options)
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
        result = robust_svd(cpu, full_matrices=False)
        moved = _move_decomposition_to_input(result, matrix)
        return moved[0], moved[1], moved[2]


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


def max_spatial_bond_torch(cores: Sequence[Tensor]) -> int:
    validate_torch_lpdo(cores)
    return max([1] + [int(cores[site].shape[1]) for site in range(len(cores) - 1)])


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

    from lpdo_sim._kernels.zipup_initial import estimate_zipup_initial_workspace_torch, zipup_initial_guess_torch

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

