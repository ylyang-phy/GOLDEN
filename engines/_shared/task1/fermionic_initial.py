"""Product Gaussian initial states, with matching LPDO, MPO and covariance."""
import numpy as np
import torch


def occupations(length, initial_state='maximally_mixed'):
    if initial_state == 'maximally_mixed':
        return np.full(length, .5)
    if initial_state == 'neel':
        return (np.arange(length) % 2 == 0).astype(float)
    raise ValueError(f'Unknown fermionic initial state: {initial_state}')


def purification(length, initial_state='maximally_mixed', *, device='cpu'):
    cores, parities = [], []
    for n in occupations(length, initial_state):
        if initial_state == 'neel':
            a = torch.zeros(1, 1, 2, 1, dtype=torch.complex128, device=device)
            a[0, 0, int(n), 0] = 1
            labels = [int(n)]
        else:
            a = torch.diag(torch.tensor([1-n, n], dtype=torch.complex128,
                                        device=device).sqrt()).reshape(1, 1, 2, 2)
            labels = [0, 1]
        cores.append(a)
        parities.append(labels)
    return cores, parities


def density_mpo(length, initial_state='maximally_mixed', *, device='cpu'):
    return [torch.diag(torch.tensor([1-n, n], dtype=torch.complex128,
                                   device=device)).reshape(1, 1, 2, 2)
            for n in occupations(length, initial_state)]
