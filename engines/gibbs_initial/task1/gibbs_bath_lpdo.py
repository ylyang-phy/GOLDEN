"""LPDO adapter for a single thermal-ancilla collision.

Uses existing MPO/purification two-site ALS and one-layer polar compression.
Only the active supersite has physical dimension four. The bath's initial
mixedness AND its final trace are appended to Kraus indices. No fermionic
Jordan--Wigner correction is applicable to this spin protocol.
"""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code_clean'))
from lpdo.gpu_lpdo import canonicalize_lpdo_torch, variational_compress_mpo_two_site_torch
from lpdo.collision_lpdo import LocalMeasurements
from lpdo.mpu_compression import fit_mpu
from lpdo.system_model import build_system_free_cores
from task1.gibbs_bath import I, X, Z, PAULIS, bath_probabilities, envelope, require_dense_size


def maximally_mixed(length, device='cpu'):
    return [(torch.eye(2,dtype=torch.complex128,device=device)/np.sqrt(2)).reshape(1,1,2,2)
            for _ in range(length)]


def attach_thermal_bath(cores, site, beta, omega):
    out = list(cores)
    core = cores[site]
    bath = torch.diag(torch.sqrt(torch.tensor(bath_probabilities(beta,omega),
                                            dtype=core.real.dtype,device=core.device))).to(core.dtype)
    # q_new = 2*q_old + bath_purification_label; p_new = 2*s + b.
    out[site] = torch.einsum('lrsk,bq->lrsbkq',core,bath).reshape(
        core.shape[0],core.shape[1],4,2*core.shape[-1])
    return out


def fold_bath(cores, site):
    out = list(cores)
    core = out[site]
    l,r,p,q = core.shape
    if p != 4:
        raise ValueError('The active supersite must contain system and bath qubits')
    out[site] = core.reshape(l,r,2,2,q).permute(0,1,2,4,3).reshape(l,r,2,2*q).contiguous()
    return out


def system_mpo(c):
    if c.L < 2:
        raise ValueError('The LPDO pilot uses at least two system sites')
    config = SimpleNamespace(L=c.L,tau=c.step_size,system_jx=0.,system_jy=0.,
                             system_jz=c.J,system_hx=c.hx,system_hy=0.,system_hz=c.hz,
                             factor_cutoff=1e-14)
    return build_system_free_cores(config)


def factor_mpo(free, c, site, pauli, omega, time, *, device='cpu', integrator='split_bath'):
    bath_u = np.diag(np.exp(.5j*omega*c.step_size*np.array([1.,-1.])))
    angle = .5*c.alpha*c.step_size*envelope(time,c.sigma)
    gate = np.cos(angle)*np.eye(4)-1j*np.sin(angle)*np.kron(PAULIS[pauli],X)
    if integrator == 'exact_local':
        # Exponentiate the bath and coupling together, including arbitrarily
        # rapid bath precession. Split only this local Hamiltonian from H_S.
        coupling = c.alpha*envelope(time,c.sigma)
        local_h = -.5*omega*np.kron(I,Z)+coupling*np.kron(PAULIS[pauli],X)
        frequency = np.hypot(.5*omega,coupling)
        half_dt = .5*c.step_size
        gate = (np.cos(frequency*half_dt)*np.eye(4)
                -1j*half_dt*np.sinc(frequency*half_dt/np.pi)*local_h)
        bath_u = I
    elif integrator != 'split_bath':
        raise ValueError('Unknown collision integrator')
    result = []
    for i,core in enumerate(free):
        if i == site:
            paired = np.einsum('lrsi,bj->lrsbij',core,bath_u).reshape(*core.shape[:2],4,4)
            core = np.einsum('oa,lrab,bi->lroi',gate,paired,gate,optimize=True)
        result.append(torch.tensor(np.ascontiguousarray(core),dtype=torch.complex128,device=device))
    return result


def density(cores):
    # Dense physical RDM is for this <=6-site validation only, not evolution.
    require_dense_size(len(cores))
    return LocalMeasurements(cores).rdm(tuple(range(len(cores)))).detach().cpu().numpy()


def collision(cores,c,site,pauli,omega,*,max_bond=64,max_kraus=4,polar_cycles=100,
              free=None,compress=True,integrator='split_bath'):
    if free is None:
        free = system_mpo(c)
    joint = attach_thermal_bath(cores,site,c.beta,omega)
    infidelities = []
    for m in range(c.steps):
        time = -c.t_max+(m+.5)*c.step_size
        mpo = factor_mpo(free,c,site,pauli,omega,time,device=cores[0].device,integrator=integrator)
        joint,diag = variational_compress_mpo_two_site_torch(
            joint,mpo,max_bond=max_bond,sweeps=2,relative_cutoff=1e-12,
            global_check=True,maximum_workspace_bytes=2*1024**3)
        infidelities.append(diag.final_normalized_infidelity)
    raw = fold_bath(joint,site)
    raw,canon = canonicalize_lpdo_torch(raw)
    raw_rho = density(raw)
    info = dict(maximum_evolution_infidelity=max(infidelities),
                evolution_infidelities=infidelities,
                source_shapes=[list(a.shape) for a in raw],
                precompression_norm=canon.norm_squared_before_normalization)
    if not compress:
        return raw,raw_rho,info
    fitted,_,fit = fit_mpu(raw,optimizer='polar',layout='brickwall',max_spatial=max_bond,
                          max_kraus=max_kraus,depth=1,polar_sweeps=polar_cycles,
                          polar_als_sweeps=1,max_evaluations=2*polar_cycles+2,
                          tolerance=1e-10,inner_tolerance=1e-10,seed=2718,
                          max_auxiliary_bond=256,max_workspace_bytes=2*1024**3)
    info['compression'] = {k:fit[k] for k in ('relative_cost','converged','stop_reason',
                                             'polar_passes','objective_evaluations')}
    info['output_shapes'] = [list(a.shape) for a in fitted]
    return fitted,raw_rho,info
