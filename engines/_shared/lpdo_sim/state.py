"""Public LPDO conventions: core[left, right, physical, Kraus]."""
import math
import torch
from ._kernels.fixed_target_isometry_tn import norm_squared
from ._kernels.collision_lpdo import LocalMeasurements
from ._kernels.streaming_purity import purity_raw


def maximally_mixed(L, *, device="cpu"):
    if not isinstance(L, int) or L < 1:
        raise ValueError("L must be a positive integer")
    return [(torch.eye(2, dtype=torch.complex128, device=device)/math.sqrt(2)).reshape(1,1,2,2)
            for _ in range(L)]


def product_zero(L, *, device="cpu"):
    if not isinstance(L, int) or L < 1:
        raise ValueError("L must be a positive integer")
    result = []
    for _ in range(L):
        a = torch.zeros(1,1,2,1,dtype=torch.complex128,device=device)
        a[0,0,0,0] = 1
        result.append(a)
    return result


def reduced_density(cores, sites):
    """Normalized physical RDM; site indices must be sorted and unique."""
    return LocalMeasurements(cores).rdm(sites)


def dense_density(cores, *, max_dimension=4096):
    """Small-system oracle, contracting Kraus indices locally."""
    dimension = math.prod(a.shape[2] for a in cores)
    if dimension > max_dimension:
        raise ValueError("Dense physical density matrix exceeds the validation size guard")
    return reduced_density(cores, tuple(range(len(cores))))


@torch.no_grad()
def renyi2(cores):
    """Exact tensor contraction, in bits. Optional: costs O(D^4) memory."""
    norm = float(norm_squared(cores))
    raw = purity_raw(cores)
    purity = complex(raw.item()) / norm**2
    if abs(purity.imag) > 1e-9 or not 0 < purity.real <= 1+1e-8:
        raise FloatingPointError(f"Invalid normalized LPDO purity: {purity}")
    return -math.log2(min(1., purity.real))
