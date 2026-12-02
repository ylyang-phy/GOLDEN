"""Exact density-purity contractions selected from the production implementation."""
import torch


def _validate_network(cores, name):
    if not cores or any(a.ndim != 4 or min(a.shape) < 1 for a in cores):
        raise ValueError(f'{name} must contain positive rank-four tensors')
    if any(a.dtype != torch.complex128 or a.device != cores[0].device for a in cores):
        raise ValueError(f'{name} requires complex128 tensors on one device')
    if cores[0].shape[0] != 1 or cores[-1].shape[1] != 1:
        raise ValueError(f'{name} requires unit open boundary dimensions')
    if any(a.shape[1] != b.shape[0] for a, b in zip(cores, cores[1:])):
        raise ValueError(f'{name} neighboring bond dimensions do not match')


def _lifted_norm_step(environment, candidate, mpo):
    """Advance the four-layer norm with O(D^2 chi^2) environment entries.

    Environment axes are (candidate_bra, candidate_ket, W_ket, W_bra).
    Binary contractions avoid a D^4 physical transfer matrix.  For equal
    spatial bonds D, maximum intermediates have approximately
    D^2 chi^2 physical*max(source_Kraus,candidate_Kraus) entries.
    """
    temporary = torch.einsum('abcd,bfpl->acdfpl', environment, candidate)
    temporary = torch.einsum('acdfpl,dhql->acfphq', temporary, mpo.conj())
    temporary = torch.einsum('acfphq,cgqk->afphgk', temporary, mpo)
    return torch.einsum('afphgk,aepk->efgh', temporary, candidate.conj())

