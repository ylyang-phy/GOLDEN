"""A bond-two ancilla unitary matched to the fermionic bath trace.

For an old Kraus basis with parity k_i and bath occupation b_i, define

    W |k,b> = (-1)**sum_{i<j} b_i (k_j+b_j) |k,b>.

W is diagonal with entries +/-1, hence W=W^dagger and W^2=I exactly.
Its MPO carries only the parity of the baths to the left. After the physical
JW reordering, the combined phase is sum_{i<j} b_i(s_j+b_j+k_j).
For any definite-total-parity purification, this combined phase preserves
every spatial Schmidt spectrum (up to local relabeling of physical/Kraus
indices). No symmetry constraint is imposed on the tensors by these routines.
"""
import torch
from lpdo.fixed_target_isometry_tn import norm_squared


def _parities(joint, old_parities):
    if not joint:
        raise ValueError('A nonempty joint purification is required')
    if old_parities is None:
        if any(a.shape[-1] != 2 for a in joint):
            raise ValueError('Supply explicit old Kraus parity labels for K other than two')
        old_parities = [[0, 1] for _ in joint]
    if len(old_parities) != len(joint):
        raise ValueError('One old Kraus parity vector per site is required')
    result = []
    for a, values in zip(joint, old_parities):
        if a.ndim != 4 or a.shape[2] != 4 or len(values) != a.shape[-1]:
            raise ValueError('Expected physical order (system,bath) with matching Kraus labels')
        values = torch.as_tensor(values, dtype=torch.int64, device=a.device)
        if bool(((values != 0) & (values != 1)).any()):
            raise ValueError('Parity labels must be zero or one')
        result.append(values)
    return result


def ancilla_mpu(joint, old_parities=None, *, include_old=True, include_bath=True):
    """Return W[left,right,output,input], in folded index (old Kraus,bath)."""
    parities = _parities(joint, old_parities)
    result = []
    for i, (a, labels) in enumerate(zip(joint, parities)):
        nl, nr = (1 if i == 0 else 2), (1 if i == len(joint)-1 else 2)
        q = 2*len(labels)
        core = a.new_zeros(nl, nr, q, q)
        for before in range(nl):
            for bath in (0, 1):
                after = 0 if nr == 1 else before ^ bath
                exponent = before*(int(include_old)*labels+int(include_bath)*bath)
                signs = (1-2*(exponent % 2)).to(a.dtype)
                indices = 2*torch.arange(len(labels), device=a.device)+bath
                core[before, after, indices, indices] = signs
        result.append(core)
    return result


def gauged_fermionic_fold(joint, old_parities=None, *, include_old=True, include_bath=True):
    """Apply the exact physical JW trace and W together with one parity bit.

    The result has at most twice the original spatial bonds, and Kraus index
    (old Kraus,bath). A subsequent rank-revealing SVD can expose its actual
    smaller Schmidt ranks. No tensor or singular value is truncated here.
    Optional flags are ablation controls, not the default construction.
    """
    parities = _parities(joint, old_parities)
    result = []
    for i, (a, labels) in enumerate(zip(joint, parities)):
        l, r, _, k = a.shape
        nl, nr = (1 if i == 0 else 2), (1 if i == len(joint)-1 else 2)
        core = a.new_zeros(l, nl, r, nr, 2, k, 2)
        for before in range(nl):
            for system in (0, 1):
                for bath in (0, 1):
                    after = 0 if nr == 1 else before ^ bath
                    exponent = before*(system+int(include_old)*labels+int(include_bath)*bath)
                    signs = (1-2*(exponent % 2)).to(a.dtype)
                    core[:, before, :, after, system, :, bath] = a[:, :, 2*system+bath, :]*signs
        result.append(core.reshape(l*nl, r*nr, 2, 2*k))
    return result


def total_parity_expectation(joint, old_parities=None):
    """Measure product_i (-1)**(s_i+b_i+k_i), without assuming parity."""
    parities = _parities(joint, old_parities)
    env = joint[0].new_ones(1, 1)
    for a, labels in zip(joint, parities):
        physical = torch.tensor([0, 1, 1, 0], device=a.device)
        signs = (1-2*((physical[:, None]+labels[None, :]) % 2)).to(a.dtype)
        tmp = torch.einsum('ac,abpq->bpqc', env, a.conj())
        env = torch.einsum('bpqc,cdpq->bd', tmp, a*signs)
    value = env.squeeze()/norm_squared(joint)
    if abs(float(value.imag)) > 1e-10:
        raise FloatingPointError('Total parity expectation must be real')
    return float(value.real)
