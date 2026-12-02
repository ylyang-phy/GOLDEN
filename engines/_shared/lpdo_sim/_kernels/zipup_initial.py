"""Numerical kernels selected from the validated LPDO implementation."""

from __future__ import annotations

import math

import time

import torch

from lpdo_sim._kernels.gpu_lpdo import _retained_rank_torch, _right_canonicalize_torch, _svd_torch_robust, max_spatial_bond_torch, validate_torch_lpdo, validate_torch_mpo

def _validate(source, mpo, max_bond, working_bond, cutoff):
    validate_torch_lpdo(source)
    validate_torch_mpo(mpo, len(source))
    if source[0].dtype != mpo[0].dtype or source[0].device != mpo[0].device:
        raise ValueError("LPDO and MPO must have the same dtype and device")
    for a, w in zip(source, mpo):
        if a.shape[2] != w.shape[3]:
            raise ValueError("MPO input and LPDO physical dimensions differ")
    for name, value in (("max_bond", max_bond), ("working_bond", working_bond)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if working_bond < max_bond:
        raise ValueError("working_bond must be at least max_bond")
    if not math.isfinite(cutoff) or not 0 <= cutoff < 1:
        raise ValueError("relative_cutoff must lie in [0, 1)")


def estimate_zipup_initial_workspace_torch(source, mpo, *, max_bond, working_bond=None):
    """Estimate copies, local contractions and SVD outputs before allocation.

    Includes canonical copies of both input layers and the oversampled LPDO.
    The source × MPO product is never stored as a full chain. Vendor solver
    scratch space is backend-dependent and still needs extra headroom.
    """
    working_bond = 2 * max_bond if working_bond is None else working_bond
    _validate(source, mpo, max_bond, working_bond, 0.)
    copies = sum(a.numel() for a in source) + sum(w.numel() for w in mpo)
    largest = max(a.numel() for a in [*source, *mpo])
    candidate, left = 0, 1
    for a, w in zip(source, mpo):
        rows, columns = left * w.shape[2] * a.shape[3], a.shape[1] * w.shape[1]
        rank = min(rows, columns)
        carry = left * a.shape[0] * w.shape[0]
        partial = left * w.shape[0] * a.shape[1] * a.shape[2] * a.shape[3]
        largest = max(largest, carry + partial + rows * columns + rank * (rows + columns))
        right = min(working_bond, rank)
        candidate += rows * right
        # Reverse SVD: left × (physical * kraus * right), with no larger bonds.
        reverse_columns = w.shape[2] * a.shape[3] * right
        reverse_rank = min(left, reverse_columns)
        largest = max(largest, left * reverse_columns + reverse_rank * (left + reverse_columns))
        left = right
    return source[0].element_size() * (copies + candidate + 8 * largest)


@torch.no_grad()
def zipup_initial_guess_torch(source, mpo, *, max_bond, relative_cutoff=0.,
                        working_bond=None, maximum_workspace_bytes=None):
    """Zip MPO @ source to at most 2D, then canonically truncate back to D.

    Both input layers are right-canonicalized independently. Contract and
    split one site at a time from left to right, retaining all physical and
    Kraus indices. A right-to-left SVD pass caps the final spatial bonds.
    Return a normalized copy and diagnostics, leaving both inputs untouched.
    Zip-up tails are local surrogate errors, not global error certificates.
    """
    started = time.monotonic()
    working_bond = 2 * max_bond if working_bond is None else working_bond
    _validate(source, mpo, max_bond, working_bond, relative_cutoff)
    estimated = estimate_zipup_initial_workspace_torch(source, mpo, max_bond=max_bond,
                                         working_bond=working_bond)
    limit = maximum_workspace_bytes
    if limit is not None and limit < 1:
        raise ValueError("maximum_workspace_bytes must be positive")
    if limit is None and source[0].is_cuda:
        free, _ = torch.cuda.mem_get_info(source[0].device)
        limit = int(.8 * free)
    if limit is not None and estimated > limit:
        raise MemoryError(f"Zip-up workspace estimate {estimated} bytes exceeds guard {limit}")

    state = _right_canonicalize_torch(source)
    operators = _right_canonicalize_torch(mpo)
    carry = source[0].new_ones(1, 1, 1)
    result, zipup_tails = [], []
    for site, (a, w) in enumerate(zip(state, operators)):
        left, physical, kraus = carry.shape[0], w.shape[2], a.shape[3]
        partial = torch.einsum("caw,abpk->cwbpk", carry, a)
        center = torch.einsum("cwbpk,wvop->cokbv", partial, w)
        if site == len(state) - 1:
            result.append(center.reshape(left, physical, kraus, 1).permute(0, 3, 1, 2).contiguous())
            break
        matrix = center.reshape(left * physical * kraus, a.shape[1] * w.shape[1])
        u, s, vh = _svd_torch_robust(matrix)
        keep = _retained_rank_torch(s, max_bond=working_bond, relative_cutoff=relative_cutoff)
        scale = torch.linalg.vector_norm(s)
        if not bool(torch.isfinite(scale)) or float(scale) <= 0:
            raise FloatingPointError("Zip-up produced a zero or nonfinite center")
        # A scalar rescaling only changes the ray's norm; normalize at the end.
        s = s / scale
        zipup_tails.append(float(s[keep:].square().sum()))
        result.append(u[:, :keep].reshape(left, physical, kraus, keep).permute(0, 3, 1, 2).contiguous())
        carry = (s[:keep, None] * vh[:keep]).reshape(keep, a.shape[1], w.shape[1])

    oversampled_bond = max_spatial_bond_torch(result)
    final_tails = [0.] * (len(result) - 1)
    for site in range(len(result) - 1, 0, -1):
        a = result[site]
        left, right, physical, kraus = a.shape
        u, s, vh = _svd_torch_robust(a.reshape(left, -1))
        keep = _retained_rank_torch(s, max_bond=max_bond, relative_cutoff=relative_cutoff)
        weights = s.square()
        final_tails[site - 1] = float(weights[keep:].sum() / weights.sum())
        result[site] = vh[:keep].reshape(keep, right, physical, kraus).contiguous()
        result[site - 1] = torch.einsum("lrpk,ra->lapk", result[site - 1], u[:, :keep] * s[:keep])
    norm = torch.linalg.vector_norm(result[0])
    if not bool(torch.isfinite(norm)) or float(norm) <= 0:
        raise FloatingPointError("Zip-up produced a zero or nonfinite state")
    result[0] = (result[0] / norm).contiguous()
    validate_torch_lpdo(result)
    return result, dict(method="zipup", requested_working_bond=working_bond,
        oversampled_bond=oversampled_bond, maximum_bond=max_spatial_bond_torch(result),
        zipup_relative_discarded_weights=zipup_tails,
        final_relative_discarded_weights=final_tails,
        estimated_workspace_bytes=estimated, runtime_seconds=time.monotonic() - started)

