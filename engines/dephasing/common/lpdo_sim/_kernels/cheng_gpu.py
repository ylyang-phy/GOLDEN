"""Numerical kernels selected from the validated LPDO implementation."""

from __future__ import annotations
from robust_linalg import svd as robust_svd

import torch

@torch.no_grad()
def basis_probabilities(cores):
    """All computational-basis probabilities, ordered with site 0 as MSB.

    Batched half-chain contractions reuse prefixes/suffixes. Storage is
    O(2**ceil(L/2) D**2 + 2**L), rather than O(4**L). Contractions stay on
    the input device, including the final matrix multiplication.
    """
    if not cores or len(cores) > 24 or any(a.shape[2] != 2 for a in cores):
        raise ValueError('Require a nonempty qubit LPDO with L <= 24')
    mid = len(cores)//2

    def branch(env, core, prepend):
        branches = []
        for bit in range(2):
            a = core[:, :, bit, :]
            work = torch.einsum('nab,btk->natk', env, a.conj())
            branches.append(torch.einsum('ark,natk->nrt', a, work))
        # Left prefixes append a bit; right suffixes prepend it.
        return torch.stack(branches, dim=0 if prepend else 1).reshape(
            -1, core.shape[1], core.shape[1])

    left = cores[0].new_ones((1, 1, 1))
    for a in cores[:mid]:
        left = branch(left, a, False)
    right = cores[0].new_ones((1, 1, 1))
    for a in reversed(cores[mid:]):
        right = branch(right, a.transpose(0, 1), True)
    raw = (left.flatten(1) @ right.flatten(1).T).flatten()
    trace = float(raw.real.sum())
    imaginary = float(raw.imag.abs().max())
    minimum = float(raw.real.min())
    if not torch.isfinite(raw).all() or trace <= 0:
        raise FloatingPointError('Invalid probability contraction')
    if minimum < -1e-11*trace or imaginary > 1e-10*trace:
        raise FloatingPointError('Probability contraction lost positivity/reality')
    p = raw.real.clamp_min(0)
    p = p/p.sum()
    return p, dict(trace_before_normalization=trace, minimum_raw_probability=minimum,
                   maximum_imaginary_probability=imaginary,
                   method='batched_half_chain_environments_and_gpu_gemm')


def prepare_layer(layer, device):
    """Cache tiny gate factorizations once, outside the evolution loop."""
    bonds = []
    for bond in layer['bonds']:
        operator = bond['gate'].reshape(2, 2, 2, 2).permute(0, 2, 1, 3).reshape(4, 4)
        u, s, vh = robust_svd(operator, full_matrices=False)
        rank = max(1, int((s > 32*torch.finfo(s.dtype).eps*s[0]).sum()))
        f = (u[:, :rank]*s[:rank].sqrt()).reshape(2, 2, rank)
        g = (s[:rank].sqrt()[:, None]*vh[:rank]).reshape(rank, 2, 2)
        bonds.append(dict(site=bond['site'], name=bond['name'],
                          left=f.to(device), right=g.to(device)))
    return dict(singles=[g.to(device) for g in layer['singles']], bonds=bonds)


@torch.no_grad()
def target_layer(cores, layer, operators):
    """Untruncated layer; gates and Kraus maps are already on the GPU."""
    from lpdo_sim._kernels.cheng_noisy_circuit import apply_noise
    out = [torch.einsum('sp,lrpk->lrsk', g, a)
           for g, a in zip(layer['singles'], cores)]
    for bond in layer['bonds']:
        i = bond['site']
        a, b = apply_noise(out[i], operators), apply_noise(out[i+1], operators)
        l, m, _, k = a.shape
        _, r, _, h = b.shape
        f, g = bond['left'], bond['right']
        rank = f.shape[-1]
        out[i] = torch.einsum('lmpk,sph->lmhsk', a, f).reshape(l, m*rank, 2, k)
        out[i+1] = torch.einsum('mrpk,hsp->mhrsk', b, g).reshape(m*rank, r, 2, h)
    return out

