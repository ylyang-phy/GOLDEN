"""Selected numerical helpers from the recorded production source."""
from __future__ import annotations

import torch
from task1.purity_helpers import _validate_network, _lifted_norm_step

@torch.no_grad()
def density_purity_raw(candidate):
    """Return tr[(BB^dagger)^2] with an O(D^4) streaming environment.

    No density matrix is formed. The four-layer contraction is also the
    squared Frobenius norm of B^dagger B. The physical/input dimensions may
    be exchanged to reduce the largest temporary; the scalar is unchanged.
    There is no division by the exponentially large Kraus Hilbert space.
    """
    _validate_network(candidate, 'candidate')
    transpose = sum(b.shape[2]**2 * b.shape[3] for b in candidate) > sum(
        b.shape[2] * b.shape[3]**2 for b in candidate)
    environment = candidate[0].new_ones((1, 1, 1, 1))
    for core in candidate:
        work = core.transpose(2, 3) if transpose else core
        environment = _lifted_norm_step(environment, work, work)
    value = environment.reshape(()).real
    if not bool(torch.isfinite(value)) or float(value) < 0:
        raise FloatingPointError('Nonfinite or negative density-purity contraction')
    return value
