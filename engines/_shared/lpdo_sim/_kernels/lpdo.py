"""Numerical kernels selected from the validated LPDO implementation."""

from __future__ import annotations

from dataclasses import dataclass

@dataclass(frozen=True)
class SpatialCompressionDiagnostic:
    norm_squared_before_normalization: float
    maximum_bond: int
    maximum_relative_discarded_weight: float
    sum_relative_discarded_weight: float
    cut_relative_discarded_weights: tuple[float, ...]

