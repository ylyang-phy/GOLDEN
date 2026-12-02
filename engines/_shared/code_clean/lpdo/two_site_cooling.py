"""Cooling-run adapter for joint two-site post-trace compression."""
from dataclasses import dataclass
import math

import numpy as np
import torch

from .gpu_lpdo import (_right_canonicalize_torch, _svd_torch_robust,
                       lpdo_norm_squared_torch, validate_torch_lpdo)
from .lpdo import BathTraceDiagnostic
from .two_site_kraus import compress_two_site_kraus


@dataclass(frozen=True)
class TwoSiteBathTraceDiagnostic(BathTraceDiagnostic):
    two_site_details: dict | None = None
    raw_kraus_spectra: tuple = ()
    kraus_spectrum_semantics: str = "optimized_local_kraus_spectrum_after_joint_two_site_compression"


@torch.no_grad()
def kraus_spectra(cores, cutoff):
    """Measure canonical local Kraus spectra; never truncate evolved tensors."""
    work = _right_canonicalize_torch(cores)
    records = []
    for i, core in enumerate(work):
        left, right, physical, q = core.shape
        _, singular, _ = _svd_torch_robust(core.reshape(left*right*physical, q))
        values = singular.detach().cpu().double().numpy()
        weights = values**2 / max(float(np.sum(values**2)), np.finfo(float).tiny)
        positive = weights[weights > 0]
        entropy = float(-np.sum(positive*np.log2(positive)))
        records.append(dict(site=i, input_dimension=int(q),
            required_rank=max(1,int(np.count_nonzero(values > cutoff*values[0]))),
            retained_rank=int(q), cap_limited=False, relative_discarded_weight=None,
            entropy_before_bits=entropy, entropy_after_bits=entropy,
            normalized_squared_singular_values=weights.tolist()))
        if i < len(work)-1:
            a, b = torch.linalg.qr(core.permute(0,2,3,1).reshape(left*physical*q,right), mode="reduced")
            rank = a.shape[1]
            work[i] = a.reshape(left,physical,q,rank).permute(0,3,1,2).contiguous()
            work[i+1] = torch.einsum("ab,brpq->arpq",b,work[i+1]).contiguous()
    return tuple(records)


@torch.no_grad()
def trace_two_site_paired_baths(joint, *, max_spatial, max_kraus, cutoff,
        sweeps=1, iterations=10, tolerance=1e-10, max_workspace_bytes=512*1024**2,
        consume=False):
    validate_torch_lpdo(joint)
    if consume and not isinstance(joint,list):
        raise TypeError("consume=True requires a mutable list")
    raw=[]
    for i in range(len(joint)):
        core=joint[i]
        left,right,p,q=core.shape
        if p != 4:
            raise ValueError("Joint two-site cooling compression requires paired supersites")
        raw.append(core.reshape(left,right,2,2,q).permute(0,1,2,4,3)
                   .reshape(left,right,2,2*q).contiguous())
        if consume:
            joint[i]=None
    before=kraus_spectra(raw,cutoff)
    input_norm=lpdo_norm_squared_torch(raw)
    result, details=compress_two_site_kraus(raw,max_spatial=max_spatial,max_kraus=max_kraus,
        relative_cutoff=cutoff,sweeps=sweeps,local_iterations=iterations,tolerance=tolerance,
        max_workspace_bytes=max_workspace_bytes,stop_on_exact=True)
    after=kraus_spectra(result,cutoff)
    # Bures-angle triangle inequality gives an overall fidelity lower bound
    # for the sequence of normalized physical density changes in this trace.
    angle=min(math.pi/2,sum(math.acos(math.sqrt(min(1.,max(0.,e['fidelity_lower_bound']))))
                             for e in details['pairs']))
    lower=math.cos(angle)**2
    tail=1-lower
    details.update(accumulated_bures_angle=angle,physical_fidelity_lower_bound=lower,
        physical_trace_distance_upper_bound=math.sqrt(tail),
        local_kraus_discarded_weights_applicable=False)
    return result,TwoSiteBathTraceDiagnostic(
        norm_squared_before_normalization=input_norm,v_dimensions=(2,)*len(raw),
        q_dimensions=tuple(int(t.shape[3]) for t in result),
        maximum_bath_factor_relative_discarded_weight=0.,
        maximum_local_q_relative_discarded_weight=0.,
        bath_factor_relative_discarded_weights=(0.,)*len(raw),
        local_q_relative_discarded_weights=(),
        maximum_bond=max(int(t.shape[1]) for t in result),
        strategy="exact_bath_fold_then_joint_two_site_bures",
        mixedness_method="two_site",mixedness_retained_norm_fraction=lower,
        mixedness_sweeps_completed=sweeps,mixedness_objective_history=(),
        mixedness_converged=False,uhlmann_fidelity_lower_bound=lower,
        uhlmann_certified_tail=tail,uhlmann_runtime_seconds=details['runtime_seconds'],
        kraus_cuts=after,two_site_details=details,raw_kraus_spectra=before)
