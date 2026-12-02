"""Numerical kernels selected from the validated LPDO implementation."""

from __future__ import annotations

from typing import Sequence

import torch

Tensor = torch.Tensor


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

