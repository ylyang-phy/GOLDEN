"""Interacting extension of the fermionic Majorana-bath cooling benchmark.

The state is an unrestricted LPDO. No Gaussian reference or Wick reduction is
used: the ZZ energy and fermionic bath trace are contracted explicitly.
"""
from dataclasses import dataclass
import numpy as np
import quimb.tensor as qtn
from scipy.linalg import expm
import torch

from lpdo.system_model import I2, X, Y, Z, quimb_to_cores
from lpdo.collision_lpdo import LocalMeasurements
from task1.fermionic_bulk import Model as FreeModel, schedule
from task1.fermionic_bulk import supersite_bond_hamiltonian as free_bond


@dataclass(frozen=True)
class Model(FreeModel):
    Jz: float = .1
    coupling: str = 'majorana'


def supersite_bond_hamiltonian(model):
    """J(X_S Z_B X_S + Y_S Z_B Y_S) + Jz Z_S Z_S."""
    zi = np.kron(Z, I2)
    return free_bond(model) + model.Jz * np.kron(zi, zi)


def build_system_mpo(model):
    """Ordered-bond Strang sweep, with the same schedule as the cooling note."""
    operator = qtn.MPO_identity(model.L, phys_dim=4, dtype=np.complex128)
    gates = {dt: expm(-1j * dt * supersite_bond_hamiltonian(model)).reshape(4, 4, 4, 4)
             for _, dt in schedule(model)}
    for site, dt in schedule(model):
        operator.gate_upper_(gates[dt], (site, site + 1), contract='split',
                             cutoff=model.factor_cutoff)
    operator.fuse_multibonds_()
    return quimb_to_cores(operator)


@torch.no_grad()
def energy_observables(cores, model, *, paired=False, ground_energy=None):
    """Physical system energy, including ZZ, in either tensor ordering."""
    cache = LocalMeasurements(cores)
    if paired:
        xleft, yleft = np.kron(X, Z), np.kron(Y, Z)
        xright, yright, z = np.kron(X, I2), np.kron(Y, I2), np.kron(Z, I2)
    else:
        xleft, yleft, xright, yright, z = X, Y, X, Y, Z
    xy, zz = [], []
    for i in range(len(cores)-1):
        xy.append(model.J * (cache.expectation({i:xleft, i+1:xright})
                            + cache.expectation({i:yleft, i+1:yright})))
        zz.append(model.Jz * cache.expectation({i:z, i+1:z}))
    terms = np.asarray(xy, complex) + np.asarray(zz, complex)
    if np.max(np.abs(terms.imag), initial=0.) > 1e-9:
        raise FloatingPointError('Energy of Hermitian bond terms has an imaginary part')
    energy = float(terms.real.sum())
    result = dict(energy=energy, energy_density=energy/model.L,
                  xy_energy=float(np.real(xy).sum()), zz_energy=float(np.real(zz).sum()),
                  bond_energies=terms.real.tolist(), trace=float(cache.trace.real),
                  maximum_spatial_bond=max(a.shape[1] for a in cores),
                  maximum_kraus_dimension=max(a.shape[-1] for a in cores),
                  measurement='Direct physical XX+YY+Jz ZZ; no Gaussian approximation')
    if ground_energy is not None:
        result['excess_energy_density'] = (energy-ground_energy)/model.L
    return result
