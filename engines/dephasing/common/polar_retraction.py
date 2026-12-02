"""Fast polar retraction for a bounded extrapolation of two unitaries.

For omega >= 1, M=(1-omega)U+omega V has singular values in [1,2*omega-1].
For the fixed production choices omega=1.5,2, ten Newton--Schulz steps
therefore reach complex128 precision without an additional SVD.
"""
from robust_linalg import svd as robust_svd
import torch


@torch.no_grad()
def extrapolate_trials(old,star,omegas):
    """One small batched SVD for independent extrapolation gates."""
    other=[w for w in omegas if w!=1.]
    if old.is_cuda and old.shape[0]<64 and other:
        matrices=torch.stack([(1-w)*old+w*star for w in other])
        u,_,vh=robust_svd(matrices,full_matrices=False)
        updates=list((u@vh).unbind())
        return [star if w==1. else updates.pop(0) for w in omegas]
    return [star if w==1. else extrapolate(old,star,w) for w in omegas]


@torch.no_grad()
def extrapolate(old,star,omega):
    matrix=(1-omega)*old+omega*star
    if matrix.is_cuda and matrix.shape[0]>=64 and omega in (1.5,2.):
        x=matrix/(2*omega-1)
        eye=torch.eye(x.shape[0],dtype=x.dtype,device=x.device)
        for _ in range(10):x=.5*x@(3*eye-x.mH@x)
        defect=float(torch.linalg.vector_norm(x.mH@x-eye))
        if defect<1e-10:return x
    u,_,vh=robust_svd(matrix,full_matrices=False)
    return u@vh
