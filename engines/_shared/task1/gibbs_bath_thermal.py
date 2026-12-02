"""Scalable Gibbs reference and small-block observables; no dense L-site state."""
from __future__ import annotations

import math
import numpy as np
import torch
from scipy.linalg import expm

from task1.gibbs_bath_lpdo import maximally_mixed
from task1.gibbs_bath import I, X, Z, trace_distance
from lpdo.collision_models import brickwork_mpo
from lpdo.collision_lpdo import LocalMeasurements
from lpdo.gpu_lpdo import apply_mpo_and_compress_torch


def thermal_purification(c, *, max_bond=64, beta_step=.05, device='cpu', progress=None):
    """Imaginary-time TEBD: |X_beta> = exp(-beta H/2)|I>/sqrt(Z).

    Symmetric even/odd bond steps, exact local gates, canonical SVD truncation.
    This is independent of the real-time variational MPO application. Kraus
    dimension stays two; only spatial bonds are truncated. Report convergence
    by comparing beta_step and bond cap, not by interpreting local SVD tails
    as a rigorous global error bound.
    """
    if c.L < 2 or max_bond < 1 or beta_step <= 0:
        raise ValueError('Require L >= 2, positive reference bond cap and beta step')
    state = maximally_mixed(c.L, device)
    if c.beta == 0:
        return state, dict(steps=0, maximum_discarded_weight=0., maximum_bond=1)
    steps = math.ceil(c.beta/beta_step)
    delta = c.beta/steps
    field = c.hx*X+c.hz*Z
    bonds = [c.J*np.kron(Z,Z)+(1. if i == 0 else .5)*np.kron(field,I)
             +(1. if i == c.L-2 else .5)*np.kron(I,field) for i in range(c.L-1)]
    layers = []
    for parity, part in [(0,.5),(1,1.),(0,.5)]:
        gates = {i:expm(-.5*delta*part*bonds[i]) for i in range(parity,c.L-1,2)}
        layers.append([torch.as_tensor(a,dtype=torch.complex128,device=device)
                       for a in brickwork_mpo(c.L,2,gates)])
    maximum_discarded = 0.
    for step in range(steps):
        for layer in layers:
            state, diag = apply_mpo_and_compress_torch(
                state,layer,max_bond=max_bond,relative_cutoff=1e-13)
            maximum_discarded = max(maximum_discarded,diag.maximum_relative_discarded_weight)
        if progress:
            progress(dict(step=step+1,total_steps=steps,maximum_bond=max(a.shape[1] for a in state)))
    return state, dict(steps=steps,actual_beta_step=delta,max_bond_cap=max_bond,
                       maximum_discarded_weight=maximum_discarded,
                       maximum_bond=max(a.shape[1] for a in state))


def local_rdms(cores):
    cache = LocalMeasurements(cores)
    def rdm(sites):
        return cache.rdm(sites).detach().cpu().resolve_conj().numpy()
    length = len(cores)
    data = dict(block1=np.stack([rdm((i,)) for i in range(length)]),
                block2=np.stack([rdm((i,i+1)) for i in range(length-1)]))
    if length >= 4:
        starts = sorted({0,(length-4)//2,length-4})
        data['block4'] = np.stack([rdm(tuple(range(i,i+4))) for i in starts])
        data['block4_starts'] = np.array(starts)
    return data


def local_metrics(data, reference, c):
    result = {}
    for key in ('block1','block2','block4'):
        if key in data and key in reference:
            values = [trace_distance(a,b) for a,b in zip(data[key],reference[key],strict=True)]
            result[key+'_trace_distances'] = values
            result[key+'_max'] = max(values)
            result[key+'_mean'] = float(np.mean(values))
    def energy(r):
        return float((np.einsum('aij,ji->',r['block1'],c.hx*X+c.hz*Z)
                      +c.J*np.einsum('aij,ji->',r['block2'],np.kron(Z,Z))).real)
    result.update(energy=energy(data),reference_energy=energy(reference))
    result['energy_density_error'] = (result['energy']-result['reference_energy'])/c.L
    return result


def compare_rdms(data, reference):
    return {key: max(trace_distance(a,b) for a,b in zip(data[key],reference[key],strict=True))
            for key in ('block1','block2','block4') if key in data and key in reference}
