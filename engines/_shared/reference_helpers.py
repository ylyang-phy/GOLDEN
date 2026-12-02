"""Selected numerical helpers from the recorded production source."""
from __future__ import annotations

import json

import math

from pathlib import Path

import torch

from lpdo_sim.state import product_zero

from lpdo_sim._kernels.cheng_noisy_circuit import kraus_operators, conjugate, apply_noise, target_density_small

from lpdo_sim._kernels.cheng_gpu import prepare_layer

from lpdo_sim._kernels.fixed_target_isometry_tn import norm_squared

def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)

@torch.no_grad()
def exact_layer(rho, layer, operators):
    L = len(layer['singles'])
    for i, gate in enumerate(layer['singles']):
        rho = conjugate(rho, gate, [i], L)
    for bond in layer['bonds']:
        rho = conjugate(rho, bond['gate'], [bond['site'], bond['site']+1], L)
    for i in range(L):
        rho = sum(conjugate(rho, k, [i], L) for k in operators)
    return (rho + rho.mH) / 2

@torch.no_grad()
def target_layer(cores, layer, operators):
    prepared = prepare_layer(layer, 'cpu')
    out = [torch.einsum('sp,lrpk->lrsk', g, a)
           for g, a in zip(prepared['singles'], cores)]
    for bond in prepared['bonds']:
        i = bond['site']
        a, b = out[i:i+2]
        l, m, _, k = a.shape
        _, r, _, h = b.shape
        f, g = bond['left'], bond['right']
        rank = f.shape[-1]
        out[i] = torch.einsum('lmpk,sph->lmhsk', a, f).reshape(l,m*rank,2,k)
        out[i+1] = torch.einsum('mrpk,hsp->mhrsk', b, g).reshape(m*rank,r,2,h)
    return [apply_noise(a, operators) for a in out]

@torch.no_grad()
def density(cores):
    # Small-output oracle: K=2, L=8 => purification matrix is only 256 x 256.
    total = math.prod(a.shape[2]*a.shape[3] for a in cores)
    if total > 4_000_000:
        return target_density_small(cores) / float(norm_squared(cores))
    v = cores[0][0].permute(1,2,0)
    for a in cores[1:]:
        v = torch.tensordot(v, a, dims=([-1],[0])).movedim(-3,-1)
    v = v.squeeze(-1)
    L = len(cores)
    order = list(range(0,2*L,2)) + list(range(1,2*L,2))
    A = v.permute(order).reshape(math.prod(a.shape[2] for a in cores), -1)
    rho = A @ A.mH
    return rho / rho.trace().real

@torch.no_grad()
def metrics(rho, ref):
    rho=(rho+rho.mH)/2; ref=(ref+ref.mH)/2
    # Muller et al. Eq.(13): unsquared normalized Hilbert-Schmidt overlap.
    hs=float(torch.vdot(rho.reshape(-1), ref.reshape(-1)).abs() /
             (torch.linalg.vector_norm(rho)*torch.linalg.vector_norm(ref)))
    trace=.5*float(torch.linalg.eigvalsh(rho-ref).abs().sum())
    return dict(hs_infidelity=max(0.,1-hs),trace_distance=trace,
                purity=float(rho.abs().square().sum()),
                trace=float(rho.trace().real),min_eigenvalue=float(torch.linalg.eigvalsh(rho)[0]))
