"""Exact spectator-QR evolution for parallel-bath Gibbs TEBD.

The spatial gate acts on the system qubit and, optionally, its reference
qubit. Bath/history labels are spectators. Factor spectator/exterior spaces
by QR before applying the gate, then lift the truncated SVD through the QR
isometries. This preserves the dense SVD's singular values and optimal
rank-D approximation (up to degeneracy and floating-point roundoff).
"""
from __future__ import annotations

import torch

from task1.gibbs_bath_gauge import (
    _local_half, _right_canonicalize_torch, _retained_rank_torch,
    _svd_torch_robust, validate_torch_lpdo,
)


@torch.no_grad()
def split_bond(a, b, gate, *, max_bond, direction, relative_cutoff=1e-12,
               auxiliary_gauge=True, return_spectrum=False):
    """Equivalent dense two-site gate/SVD, using exact local QR reductions."""
    left, middle, p, q = a.shape
    bm, right, s, t = b.shape
    if bm != middle or p % 2 or s % 2 or max_bond < 1:
        raise ValueError('Invalid bond or system-qubit dimensions')
    if direction not in ('left_to_right', 'right_to_left'):
        raise ValueError('Unknown split direction')
    reference = 2 if auxiliary_gauge else 1
    if q % reference or t % reference:
        raise ValueError('The Kraus leg must contain a reference qubit')
    active = 2 * reference
    pb, qb, sb, tb = p//2, q//reference, s//2, t//reference
    # A[(left,bath,history),(system,reference,middle)].
    am = a.reshape(left,middle,2,pb,reference,qb).permute(0,3,5,2,4,1)
    am = am.reshape(left*pb*qb,active*middle)
    # B[(middle,system,reference),(right,bath,history)].
    bm = b.reshape(middle,right,2,sb,reference,tb).permute(0,2,4,1,3,5)
    bm = bm.reshape(middle*active,right*sb*tb)
    qa, ra = torch.linalg.qr(am,mode='reduced')
    qbh, rbh = torch.linalg.qr(bm.mH,mode='reduced')
    rb, qb_right = rbh.mH, qbh.mH
    al, br = ra.shape[0], rb.shape[1]
    theta = torch.einsum('asxm,mtyb->asxtyb',
                         ra.reshape(al,2,reference,middle),
                         rb.reshape(middle,2,reference,br))
    theta = torch.einsum('uvst,asxtyb->auxvyb',gate,theta)
    if auxiliary_gauge:
        theta = torch.einsum('ijxy,auxvyb->auivjb',gate.conj(),theta)
    matrix = theta.reshape(al*active,active*br)
    u, values, vh = _svd_torch_robust(matrix)
    rank = _retained_rank_torch(values,max_bond=max_bond,relative_cutoff=relative_cutoff)
    norm = values.square().sum()
    if not bool(torch.isfinite(norm)) or float(norm) <= 0:
        raise FloatingPointError('Invalid reduced two-site purification norm')
    info = dict(discarded_weight=float(values[rank:].square().sum()/norm),
                full_shape=[left*p*q,s*t*right],reduced_shape=list(matrix.shape),
                retained_rank=rank)
    if return_spectrum:
        info['spectrum'] = values.detach().clone()
    u, values, vh = u[:,:rank], values[:rank], vh[:rank]
    if direction == 'left_to_right':
        vh = values[:,None]*vh
    else:
        u = u*values
    a_out = torch.einsum('lhva,asxk->lkshxv',
                        qa.reshape(left,pb,qb,al),u.reshape(al,2,reference,rank))
    b_out = torch.einsum('ksxb,brhv->krshxv',
                        vh.reshape(rank,2,reference,br),qb_right.reshape(br,right,sb,tb))
    return a_out.reshape(left,rank,p,q).contiguous(), b_out.reshape(rank,right,s,t).contiguous(), info


@torch.no_grad()
def parallel_step(source,c,gates,choices,time,*,max_bond,relative_cutoff=1e-12,
                  auxiliary_gauge=True,auxiliary_coupling=True):
    """Apply the production step's exact gate order with reduced-center SVDs."""
    if sorted(row['site'] for row in choices) != list(range(c.L)):
        raise ValueError('Exactly one bath per system site is required')
    work = list(source)
    for row in choices:
        i=row['site']
        work[i]=_local_half(work[i],c,row['pauli'],row['omega'],time,
            auxiliary_gauge=auxiliary_gauge,auxiliary_coupling=auxiliary_coupling)
    work=_right_canonicalize_torch(work)
    tails=[]
    for i,gate,direction in gates.bonds:
        work[i],work[i+1],info=split_bond(work[i],work[i+1],gate,max_bond=max_bond,
            direction=direction,relative_cutoff=relative_cutoff,auxiliary_gauge=auxiliary_gauge)
        tails.append(info['discarded_weight'])
    for row in choices:
        i=row['site']
        work[i]=_local_half(work[i],c,row['pauli'],row['omega'],time,
            auxiliary_gauge=auxiliary_gauge,auxiliary_coupling=auxiliary_coupling)
    norm=torch.linalg.vector_norm(work[0])
    work[0]=work[0]/norm
    validate_torch_lpdo(work)
    return work,dict(maximum_gate_discarded_weight=max(tails),
        sum_gate_discarded_weights=sum(tails),norm_squared_before_normalization=float(norm.square()),
        maximum_bond=max(a.shape[1] for a in work),auxiliary_gauge=auxiliary_gauge,
        auxiliary_coupling=auxiliary_coupling,evolution_kernel='spectator_qr_exact')
