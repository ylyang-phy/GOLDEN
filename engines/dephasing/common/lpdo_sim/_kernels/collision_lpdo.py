"""Numerical kernels selected from the validated LPDO implementation."""

from __future__ import annotations

import math

import numpy as np

import torch

from lpdo_sim._kernels.gpu_lpdo import _left_transfer_torch, _right_transfer_torch

class LocalMeasurements:
    """Reuse norm environments; contract Kraus legs locally, even for dense QA."""
    def __init__(self, cores):
        self.cores = cores
        self.left = [torch.ones((1, 1), dtype=cores[0].dtype, device=cores[0].device)]
        for core in cores:
            self.left.append(_left_transfer_torch(self.left[-1], core))
        self.right = [None] * (len(cores) + 1)
        self.right[-1] = torch.ones_like(self.left[0])
        for i in range(len(cores) - 1, -1, -1):
            self.right[i] = _right_transfer_torch(self.right[i + 1], cores[i])
        self.trace = complex(self.left[-1][0, 0].item())
        if not math.isfinite(self.trace.real) or self.trace.real <= 0:
            raise FloatingPointError("Nonpositive/nonfinite LPDO norm")

    def tensor(self, array):
        return torch.as_tensor(array, dtype=self.cores[0].dtype, device=self.cores[0].device)

    def rdm(self, sites):
        """Reduced density, ket indices first; sites must be ascending and unique.

        Intended for one/two-site observables. All sites may be requested only
        in small-system validation. No exponential product of Kraus legs is
        ever materialized (unlike constructing the full purification matrix).
        """
        sites = tuple(sites)
        if not sites or sites != tuple(sorted(set(sites))) or sites[0] < 0 or sites[-1] >= len(self.cores):
            raise ValueError("RDM sites must be nonempty, ordered, unique and valid")
        env = self.left[sites[0]][:, :, None, None]
        for site in range(sites[0], sites[-1] + 1):
            core = self.cores[site]
            partial = torch.einsum("abij,arpk->brijpk", env, core)
            if site in sites:
                env = torch.einsum("brijpk,bsqk->rsipjq", partial, core.conj())
                r, s, i, p, j, q = env.shape
                env = env.reshape(r, s, i * p, j * q)
            else:
                env = torch.einsum("brijpk,bspk->rsij", partial, core.conj())
        return torch.einsum("rsij,rs->ij", env, self.right[sites[-1] + 1]) / self.trace.real

    def expectation(self, operators):
        if not operators:
            return 1.0
        first, last = min(operators), max(operators)
        env = self.left[first]
        for site in range(first, last + 1):
            operator = self.tensor(operators[site]) if site in operators else None
            env = _left_transfer_torch(env, self.cores[site], operator)
        value = torch.einsum("rs,rs->", env, self.right[last + 1]).item() / self.trace.real
        tolerance = 2e-5 if self.cores[0].dtype == torch.complex64 else 1e-9
        if not np.isfinite(value) or abs(value.imag) > tolerance * max(1, abs(value.real)):
            raise FloatingPointError("Non-real/nonfinite Hermitian expectation")
        return float(value.real)

