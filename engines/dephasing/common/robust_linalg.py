"""Use LAPACK QR SVD only if the ordinary finite-input SVD fails to converge."""
import numpy as np
import scipy.linalg
import torch

_original = torch.linalg.svd
fallback_events = []


def qr_svd(matrix, full_matrices=False):
    if matrix.ndim != 2 or not bool(torch.isfinite(matrix).all()):
        raise FloatingPointError('SVD fallback requires one finite matrix')
    a = matrix.detach().resolve_conj().resolve_neg().cpu().numpy()
    u, s, vh = scipy.linalg.svd(a, full_matrices=full_matrices,
                              lapack_driver='gesvd', check_finite=True)
    rank = len(s)
    residual = np.linalg.norm((u[:, :rank]*s)@vh[:rank]-a)/max(np.linalg.norm(a), 1e-300)
    if residual > 1e-10:
        raise FloatingPointError(f'QR-SVD reconstruction residual {residual}')
    return tuple(torch.from_numpy(np.array(x, copy=True)).to(matrix.device) for x in (u, s, vh)), residual


def svd(matrix, full_matrices=True, *, driver=None):
    try:
        return _original(matrix, full_matrices=full_matrices,
                         **({'driver': driver} if driver is not None else {}))
    except torch.linalg.LinAlgError as error:
        result, residual = qr_svd(matrix, full_matrices)
        fallback_events.append(dict(shape=list(matrix.shape), device=str(matrix.device),
                                    error=str(error), relative_residual=residual))
        return result
