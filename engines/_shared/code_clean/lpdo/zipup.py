"""Bounded-memory MPO application to locally purified density operators.

The LPDO tensors keep the convention ``A[left, right, physical, mixedness]``.
Unlike an MPS wrapper that fuses ``physical`` and ``mixedness``, this module
leaves both indices open in Quimb's generic one-dimensional compressor.  Thus
the physical MPO acts only on the qubit index and every local mixedness
dimension is preserved exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import quimb.tensor as qtn

from .lpdo import (
    Array,
    LPDOCores,
    apply_mpo_and_compress,
    max_spatial_bond,
    validate_lpdo,
)


@dataclass(frozen=True)
class ZipupCompressionDiagnostic:
    """Truncation and memory diagnostics for one zip-up-first application.

    ``zipup_cut_absolute_discarded_norms`` describes the approximate zip-up
    stage.  These are absolute local Frobenius errors because the double-layer
    network is only pseudo-canonical at that stage.  The final sweep is truly
    canonical, so its diagnostics are reported as relative discarded weights,
    matching :class:`~lpdo.lpdo.SpatialCompressionDiagnostic`.

    The byte counts cover tensor payloads, not temporary LAPACK workspaces.
    They are useful for comparing algorithms and preflighting a run, but are
    not an upper bound on process RSS.
    """

    norm_squared_before_normalization: float
    maximum_bond: int
    maximum_relative_discarded_weight: float
    sum_relative_discarded_weight: float
    cut_relative_discarded_weights: tuple[float, ...]
    requested_oversample_bond: int
    effective_oversample_bond: int
    maximum_uncompressed_product_bond: int
    maximum_zipup_absolute_discarded_norm: float
    zipup_cut_absolute_discarded_norms: tuple[float, ...]
    input_tensor_nbytes: int
    intermediate_tensor_nbytes_upper_bound: int
    largest_local_contraction_nbytes_upper_bound: int
    variational_sweeps_requested: int = 0
    variational_sweeps_completed: int = 0
    variational_runtime_seconds: float = 0.0
    variational_accepted: bool = False
    variational_norm_squared_before_normalization: float | None = None
    variational_initial_normalized_infidelity: float | None = None
    variational_final_normalized_infidelity: float | None = None


@dataclass(frozen=True)
class ZipupMemoryEstimate:
    """Tensor-payload estimate for a requested zip-up working bond.

    ``intermediate_tensor_nbytes_upper_bound`` is the important incremental
    payload: the input LPDO is already resident when preflight is called.
    LAPACK/contraction workspace is not included, so production callers add
    an explicit multiple of ``largest_local_contraction_nbytes_upper_bound``.
    """

    requested_working_bond: int
    effective_working_bond: int
    maximum_uncompressed_product_bond: int
    input_tensor_nbytes: int
    intermediate_tensor_nbytes_upper_bound: int
    largest_local_contraction_nbytes_upper_bound: int


class _DiscardedNormCollector(dict):
    """Collect every assignment to Quimb's otherwise overwritten ``error``."""

    def __init__(self) -> None:
        super().__init__()
        self.values: list[float] = []

    def __setitem__(self, key: object, value: object) -> None:
        super().__setitem__(key, value)
        if key == "error" and value is not None:
            self.values.append(float(value))


def _validate_mpo(cores: Sequence[Array], length: int) -> None:
    if len(cores) != length:
        raise ValueError("The LPDO and MPO lengths do not match.")
    previous_right = 1
    for site, core in enumerate(cores):
        core = np.asarray(core)
        if core.ndim != 4 or core.shape[2:] != (2, 2):
            raise ValueError(f"Invalid MPO tensor at site {site}: {core.shape}.")
        if core.shape[0] != previous_right:
            raise ValueError(
                f"MPO bond mismatch before site {site}: expected "
                f"{previous_right}, found {core.shape[0]}."
            )
        previous_right = int(core.shape[1])
    if np.asarray(cores[0]).shape[0] != 1 or previous_right != 1:
        raise ValueError("Only open-boundary MPOs are supported.")


def _layered_network(
    purification: Sequence[Array], mpo_cores: Sequence[Array]
) -> tuple[qtn.TensorNetwork, tuple[str, ...]]:
    """Build a two-tensor-per-site network without fusing or lifting ``q``."""
    tensors: list[qtn.Tensor] = []
    length = len(purification)
    site_tags = tuple(f"__LPDO_ZIP_SITE_{site}" for site in range(length))

    for site, (core, operator) in enumerate(zip(purification, mpo_cores, strict=True)):
        core = np.asarray(core)
        operator = np.asarray(operator)
        physical_in = f"__lpdo_zip_pin_{site}"
        physical_out = f"__lpdo_zip_pout_{site}"
        mixedness = f"__lpdo_zip_q_{site}"

        if length == 1:
            core_data = core[0, 0]
            core_inds = (physical_in, mixedness)
            operator_data = operator[0, 0]
            operator_inds = (physical_out, physical_in)
        elif site == 0:
            core_data = core[0]
            core_inds = (
                f"__lpdo_zip_a_{site}",
                physical_in,
                mixedness,
            )
            operator_data = operator[0]
            operator_inds = (
                f"__lpdo_zip_w_{site}",
                physical_out,
                physical_in,
            )
        elif site == length - 1:
            core_data = core[:, 0]
            core_inds = (
                f"__lpdo_zip_a_{site - 1}",
                physical_in,
                mixedness,
            )
            operator_data = operator[:, 0]
            operator_inds = (
                f"__lpdo_zip_w_{site - 1}",
                physical_out,
                physical_in,
            )
        else:
            core_data = core
            core_inds = (
                f"__lpdo_zip_a_{site - 1}",
                f"__lpdo_zip_a_{site}",
                physical_in,
                mixedness,
            )
            operator_data = operator
            operator_inds = (
                f"__lpdo_zip_w_{site - 1}",
                f"__lpdo_zip_w_{site}",
                physical_out,
                physical_in,
            )

        tensors.append(qtn.Tensor(core_data, inds=core_inds, tags=(site_tags[site],)))
        tensors.append(
            qtn.Tensor(
                operator_data,
                inds=operator_inds,
                tags=(site_tags[site],),
            )
        )

    return qtn.TensorNetwork(tensors), site_tags


def _single_bond(left: qtn.Tensor, right: qtn.Tensor, cut: int) -> str:
    bonds = tuple(left.bonds(right))
    if len(bonds) != 1:
        raise RuntimeError(
            f"Zip-up output has {len(bonds)} bonds across cut {cut}; expected 1."
        )
    return bonds[0]


def _extract_cores(network: qtn.TensorNetwork, site_tags: Sequence[str]) -> LPDOCores:
    """Extract LPDO core views in ``(left, right, p, q)`` order."""
    cores: LPDOCores = []
    length = len(site_tags)
    for site, tag in enumerate(site_tags):
        tensor = network[tag]
        order: list[str] = []
        if site > 0:
            order.append(_single_bond(network[site_tags[site - 1]], tensor, site - 1))
        if site < length - 1:
            order.append(_single_bond(tensor, network[site_tags[site + 1]], site))
        order.extend((f"__lpdo_zip_pout_{site}", f"__lpdo_zip_q_{site}"))
        data = np.asarray(tensor.transpose(*order).data)
        if site == 0:
            data = data[None, ...]
        if site == length - 1:
            data = data[:, None, ...]
        # Returning a transposed view avoids simultaneously holding two full
        # copies of the oversampled/final LPDO.  Downstream contractions accept
        # arbitrary NumPy strides.
        cores.append(data)
    validate_lpdo(cores)
    return cores


def _memory_estimates(
    purification: Sequence[Array],
    mpo_cores: Sequence[Array],
    working_bond: int,
) -> tuple[int, int, int, int]:
    raw_bonds = tuple(
        int(np.asarray(core).shape[1] * np.asarray(operator).shape[1])
        for core, operator in zip(purification[:-1], mpo_cores[:-1], strict=True)
    )
    maximum_raw = max(raw_bonds, default=1)
    retained = tuple(min(working_bond, raw) for raw in raw_bonds)
    dtype = np.result_type(
        *(np.asarray(core).dtype for core in purification),
        *(np.asarray(core).dtype for core in mpo_cores),
    )
    itemsize = int(dtype.itemsize)
    input_nbytes = int(
        sum(np.asarray(core).nbytes for core in purification)
        + sum(np.asarray(core).nbytes for core in mpo_cores)
    )

    intermediate_nbytes = 0
    largest_local_nbytes = 0
    length = len(purification)
    for site, core in enumerate(purification):
        q_dimension = int(np.asarray(core).shape[3])
        left = 1 if site == 0 else retained[site - 1]
        right = 1 if site == length - 1 else retained[site]
        intermediate_nbytes += left * right * 2 * q_dimension * itemsize

        # The reverse zip-up sweep visits the original chain left-to-right.
        # Its local contraction has the already-compressed incoming bond and
        # the still-uncompressed outgoing product bond.
        raw_right = 1 if site == length - 1 else raw_bonds[site]
        local_nbytes = left * raw_right * 2 * q_dimension * itemsize
        largest_local_nbytes = max(largest_local_nbytes, local_nbytes)

    return (
        maximum_raw,
        input_nbytes,
        int(intermediate_nbytes),
        int(largest_local_nbytes),
    )


def estimate_zipup_memory(
    purification: Sequence[Array],
    mpo_cores: Sequence[Array],
    *,
    working_bond: int,
) -> ZipupMemoryEstimate:
    """Preflight tensor payloads without constructing a tensor network."""
    validate_lpdo(purification)
    _validate_mpo(mpo_cores, len(purification))
    requested = int(working_bond)
    if requested < 1:
        raise ValueError("The zip-up working bond must be positive.")
    maximum_raw = max(
        (
            int(np.asarray(core).shape[1] * np.asarray(operator).shape[1])
            for core, operator in zip(purification[:-1], mpo_cores[:-1], strict=True)
        ),
        default=1,
    )
    effective = min(requested, maximum_raw)
    (
        checked_raw,
        input_nbytes,
        intermediate_nbytes,
        local_nbytes,
    ) = _memory_estimates(purification, mpo_cores, effective)
    if checked_raw != maximum_raw:
        raise RuntimeError("Inconsistent zip-up product-bond estimate.")
    return ZipupMemoryEstimate(
        requested_working_bond=requested,
        effective_working_bond=effective,
        maximum_uncompressed_product_bond=maximum_raw,
        input_tensor_nbytes=input_nbytes,
        intermediate_tensor_nbytes_upper_bound=intermediate_nbytes,
        largest_local_contraction_nbytes_upper_bound=local_nbytes,
    )


def apply_mpo_zipup_first(
    purification: Sequence[Array],
    mpo_cores: Sequence[Array],
    *,
    max_bond: int,
    relative_cutoff: float,
    max_bond_oversample: int | None = None,
    oversample_relative_cutoff: float | None = None,
    optimize: str = "greedy",
) -> tuple[LPDOCores, ZipupCompressionDiagnostic]:
    """Apply a physical qubit MPO with bounded intermediate spatial bonds.

    The first sweep zips the uncontracted MPO--LPDO double layer into an LPDO
    of at most ``max_bond_oversample``.  A canonical SVD sweep then returns to
    ``max_bond``.  At no point is the full product-bond LPDO materialized.

    Parameters
    ----------
    purification, mpo_cores
        LPDO and physical MPO cores, both in open-boundary convention.
    max_bond
        Final spatial bond cap.
    relative_cutoff
        Per-singular-value cutoff for the final canonical sweep.  This uses
        Quimb's ``cutoff_mode='rel'`` and thus matches ``compress_spatial_bonds``.
    max_bond_oversample
        Bond cap during zip-up.  Defaults to ``2 * max_bond`` and is clipped
        to the largest exact product bond because a larger value has no effect.
    oversample_relative_cutoff
        Cutoff during zip-up.  Defaults to ``relative_cutoff``.
    optimize
        Contraction optimizer for Quimb's small local contractions.
    """
    validate_lpdo(purification)
    _validate_mpo(mpo_cores, len(purification))
    if max_bond < 1:
        raise ValueError("The final maximum bond must be positive.")
    if not np.isfinite(relative_cutoff) or relative_cutoff < 0.0:
        raise ValueError("The spatial relative cutoff must be nonnegative.")
    if max_bond_oversample is None:
        max_bond_oversample = 2 * int(max_bond)
    if max_bond_oversample < max_bond:
        raise ValueError("The zip-up oversample bond must be at least the final bond.")
    if oversample_relative_cutoff is None:
        oversample_relative_cutoff = relative_cutoff
    if not np.isfinite(oversample_relative_cutoff) or oversample_relative_cutoff < 0.0:
        raise ValueError("The zip-up relative cutoff must be nonnegative.")

    maximum_raw = max(
        (
            int(np.asarray(core).shape[1] * np.asarray(operator).shape[1])
            for core, operator in zip(purification[:-1], mpo_cores[:-1], strict=True)
        ),
        default=1,
    )
    requested_oversample = int(max_bond_oversample)
    working_bond = min(requested_oversample, maximum_raw)
    (
        _,
        input_nbytes,
        intermediate_nbytes,
        local_nbytes,
    ) = _memory_estimates(purification, mpo_cores, working_bond)

    # Quimb's zip-up implementation does not support a one-site chain.  The
    # direct path is already constant-memory in that special case.
    if len(purification) == 1:
        result, direct = apply_mpo_and_compress(
            purification,
            mpo_cores,
            max_bond=max_bond,
            relative_cutoff=relative_cutoff,
        )
        diagnostic = ZipupCompressionDiagnostic(
            norm_squared_before_normalization=(
                direct.norm_squared_before_normalization
            ),
            maximum_bond=direct.maximum_bond,
            maximum_relative_discarded_weight=(
                direct.maximum_relative_discarded_weight
            ),
            sum_relative_discarded_weight=(direct.sum_relative_discarded_weight),
            cut_relative_discarded_weights=(direct.cut_relative_discarded_weights),
            requested_oversample_bond=requested_oversample,
            effective_oversample_bond=1,
            maximum_uncompressed_product_bond=1,
            maximum_zipup_absolute_discarded_norm=0.0,
            zipup_cut_absolute_discarded_norms=(),
            input_tensor_nbytes=input_nbytes,
            intermediate_tensor_nbytes_upper_bound=intermediate_nbytes,
            largest_local_contraction_nbytes_upper_bound=local_nbytes,
        )
        return result, diagnostic

    network, site_tags = _layered_network(purification, mpo_cores)
    zipup_info = _DiscardedNormCollector()

    # This is the first half of Quimb's ``zipup-first`` implementation.  The
    # reversed sweep produces a left-canonical oversampled LPDO, ready for an
    # exact right-to-left compression sweep.  ``inplace=True`` is safe because
    # ``network`` owns its Tensor wrappers and prevents an extra network copy.
    network = qtn.tensor_network_1d_compress(
        network,
        method="zipup",
        site_tags=site_tags,
        max_bond=working_bond,
        cutoff=float(oversample_relative_cutoff),
        cutoff_mode="rel",
        canonize=True,
        normalize=False,
        permute_arrays=False,
        optimize=optimize,
        sweep_reverse=True,
        equalize_norms=False,
        compress_opts={
            "method": "svd",
            "info": zipup_info,
            "renorm": False,
        },
        inplace=True,
    )
    if len(zipup_info.values) != len(purification) - 1:
        raise RuntimeError(
            "Quimb returned an unexpected number of zip-up diagnostics: "
            f"{len(zipup_info.values)} instead of {len(purification) - 1}."
        )

    # Finish zipup-first explicitly.  Quimb normally hides and overwrites the
    # per-cut ``info['error']`` values in this sweep, so doing it here provides
    # the same relative-tail diagnostic as the original LPDO compressor.
    relative_tails = [0.0] * (len(purification) - 1)
    for cut in range(len(purification) - 2, -1, -1):
        left_tensor = network[site_tags[cut]]
        center = network[site_tags[cut + 1]]
        total_weight = float(np.vdot(center.data, center.data).real)
        split_info: dict[str, float | None] = {}
        shared_bond = _single_bond(left_tensor, center, cut)
        right_indices = tuple(index for index in center.inds if index != shared_bond)
        transfer, compressed_center = center.split(
            left_inds=(shared_bond,),
            right_inds=right_indices,
            get="tensors",
            max_bond=max_bond,
            cutoff=relative_cutoff,
            absorb="left",
            method="svd",
            cutoff_mode="rel",
            renorm=False,
            info=split_info,
        )
        compressed_left = left_tensor @ transfer
        compressed_left.transpose_like_(left_tensor)
        compressed_center.transpose_like_(center)
        left_tensor.modify(data=compressed_left.data)
        center.modify(data=compressed_center.data)
        error = float(split_info.get("error") or 0.0)
        relative_tails[cut] = error**2 / max(total_weight, np.finfo(float).tiny)

    center = network[site_tags[0]]
    norm_squared = float(np.vdot(center.data, center.data).real)
    if not np.isfinite(norm_squared) or norm_squared <= np.finfo(float).tiny:
        raise FloatingPointError("Zip-up compression produced a zero norm.")
    center.modify(data=center.data / np.sqrt(norm_squared))

    result = _extract_cores(network, site_tags)
    diagnostic = ZipupCompressionDiagnostic(
        norm_squared_before_normalization=norm_squared,
        maximum_bond=max_spatial_bond(result),
        maximum_relative_discarded_weight=max(relative_tails, default=0.0),
        sum_relative_discarded_weight=float(sum(relative_tails)),
        cut_relative_discarded_weights=tuple(relative_tails),
        requested_oversample_bond=requested_oversample,
        effective_oversample_bond=working_bond,
        maximum_uncompressed_product_bond=maximum_raw,
        maximum_zipup_absolute_discarded_norm=max(zipup_info.values, default=0.0),
        zipup_cut_absolute_discarded_norms=tuple(zipup_info.values),
        input_tensor_nbytes=input_nbytes,
        intermediate_tensor_nbytes_upper_bound=intermediate_nbytes,
        largest_local_contraction_nbytes_upper_bound=local_nbytes,
    )
    return result, diagnostic


__all__ = (
    "ZipupCompressionDiagnostic",
    "ZipupMemoryEstimate",
    "apply_mpo_zipup_first",
    "estimate_zipup_memory",
)
