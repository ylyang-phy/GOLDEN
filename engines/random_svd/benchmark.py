"""Selected numerical helpers from the recorded production source."""
from __future__ import annotations

import json

import math

from pathlib import Path

import torch

from lpdo_sim.state import product_zero

from lpdo_sim._kernels.cheng_noisy_circuit import kraus_operators, conjugate, apply_noise, target_density_small

from lpdo_sim._kernels.cheng_gpu import prepare_layer

from lpdo_sim._kernels.local_trace_fit import _move_left, _move_right

from lpdo_sim._kernels.fixed_target_isometry_tn import norm_squared

def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)

@torch.no_grad()
def normalize(cores):
    cores[0] = cores[0] / math.sqrt(float(norm_squared(cores)))
    return cores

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

def pair_tensor(a, b):
    # (left, physical-left, Kraus-left, right, physical-right, Kraus-right)
    return torch.einsum('lmsa,mrtb->lsartb', a, b)

@torch.no_grad()
def split_pair(theta, D, forward):
    l,s,a,r,t,b = theta.shape
    u,z,vh = torch.linalg.svd(theta.reshape(l*s*a,r*t*b), full_matrices=False)
    rank = max(1,min(D,int((z > z[0]*1e-13).sum())))
    discarded = float(z[rank:].square().sum()/z.square().sum())
    if forward:
        left,right = u[:,:rank], z[:rank,None]*vh[:rank]
    else:
        left,right = u[:,:rank]*z[:rank], vh[:rank]
    return (left.reshape(l,s,a,rank).permute(0,3,1,2).contiguous(),
            right.reshape(rank,r,t,b).contiguous(), discarded)

@torch.no_grad()
def truncate_kraus(cores, K):
    out = [a.clone() for a in cores]
    for i in range(len(out)-1,0,-1):
        _move_left(out,i)
    discarded = []
    for i,a in enumerate(out):
        l,r,s,k = a.shape
        if k>K:
            u,z,_ = torch.linalg.svd(a.reshape(l*r*s,k),full_matrices=False)
            keep = min(K,len(z))
            discarded.append(float(z[keep:].square().sum()/z.square().sum()))
            out[i] = (u[:,:keep]*z[:keep]).reshape(l,r,s,keep)
        if i < len(out)-1:
            _move_right(out,i)
    return normalize(out), discarded

@torch.no_grad()
def metrics(rho, ref):
    rho=(rho+rho.mH)/2; ref=(ref+ref.mH)/2
    hs=float((rho*ref.conj()).sum().real /
             torch.sqrt(rho.abs().square().sum()*ref.abs().square().sum()))
    trace=.5*float(torch.linalg.eigvalsh(rho-ref).abs().sum())
    return dict(hs_infidelity=max(0.,1-hs),trace_distance=trace,
                purity=float(rho.abs().square().sum()),
                trace=float(rho.trace().real),min_eigenvalue=float(torch.linalg.eigvalsh(rho)[0]))
