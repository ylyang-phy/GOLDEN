"""Numerical kernels selected from the validated LPDO implementation."""

from __future__ import annotations

import math

import numpy as np

import torch

DTYPE = torch.complex128


def paulis():
    return torch.tensor([[[1, 0], [0, 1]], [[0, 1], [1, 0]],
                         [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=DTYPE)


def kraus_operators(model, epsilon):
    if not 0 <= epsilon <= 1:
        raise ValueError('epsilon must lie in [0,1]')
    p = paulis()
    if model == 'dephasing':
        return torch.stack([math.sqrt(1-epsilon)*p[0], math.sqrt(epsilon)*p[3]])
    if model == 'depolarizing':
        # (1-epsilon) rho + epsilon I/2 Tr(rho), not total Pauli-error rate.
        return torch.stack([math.sqrt(1-3*epsilon/4)*p[0]] +
                           [math.sqrt(epsilon/4)*q for q in p[1:]])
    if model == 'amplitude_damping':
        return torch.tensor([[[1, 0], [0, math.sqrt(1-epsilon)]],
                             [[0, math.sqrt(epsilon)], [0, 0]]], dtype=DTYPE)
    raise ValueError(f'Unknown noise model: {model}')


def make_circuit(length, depth, seed):
    if length < 2 or depth < 0:
        raise ValueError('Require length >= 2 and depth >= 0')
    rng = np.random.default_rng(seed)
    p = paulis()
    cnot = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0],
                         [0, 0, 0, 1], [0, 0, 1, 0]], dtype=DTYPE)
    cz = torch.diag(torch.tensor([1, 1, 1, -1], dtype=DTYPE))
    layers = []
    for layer in range(depth):
        singles, angles = [], []
        for _ in range(length):
            alpha, theta, phi = rng.uniform(0., 2*np.pi, 3)
            axis = math.sin(theta)*math.cos(phi)*p[1] + math.sin(theta)*math.sin(phi)*p[2] + math.cos(theta)*p[3]
            singles.append(math.cos(alpha)*p[0] + 1j*math.sin(alpha)*axis)
            angles.append([float(alpha), float(theta), float(phi)])
        bonds = []
        for site in range(layer % 2, length-1, 2):
            name = 'CNOT' if rng.integers(2) == 0 else 'CZ'
            bonds.append(dict(site=site, name=name, gate=(cnot if name == 'CNOT' else cz).clone()))
        layers.append(dict(singles=singles, angles=angles, bonds=bonds))
    return layers


def apply_rows(matrix, operator, sites, length):
    sites = list(sites)
    order = sites + [i for i in range(length) if i not in sites] + [length]
    work = matrix.reshape([2]*length + [matrix.shape[1]]).permute(order)
    result = (operator @ work.reshape(2**len(sites), -1)).reshape(work.shape)
    return result.permute(np.argsort(order).tolist()).reshape(matrix.shape)


def conjugate(rho, operator, sites, length):
    left = apply_rows(rho, operator, sites, length)
    return apply_rows(left.mH, operator, sites, length).mH


def exact_layer(rho, layer, operators, length):
    for site, gate in enumerate(layer['singles']):
        rho = conjugate(rho, gate, [site], length)
    for bond in layer['bonds']:
        site = bond['site']
        for position in (site, site+1):
            rho = sum(conjugate(rho, k, [position], length) for k in operators)
        rho = conjugate(rho, bond['gate'], [site, site+1], length)
    return rho


def apply_noise(core, operators):
    left, right, _, kraus = core.shape
    return torch.einsum('asp,lrpk->lrska', operators, core).reshape(
        left, right, 2, kraus*len(operators))


def target_density_small(cores):
    """Independent double-layer contraction, for small validation cases only."""
    length = len(cores)
    if length > 8:
        raise ValueError('Dense target-density validation is limited to eight sites')
    work = cores[0].new_ones((1, 1, 1, 1))
    for a in cores:
        d = work.shape[0]
        work = torch.einsum('pqab,arxk,bsyk->pxqyrs', work, a, a.conj())
        work = work.reshape(d*2, d*2, a.shape[1], a.shape[1])
    return work[:, :, 0, 0]

