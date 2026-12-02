"""Gibbs collision TEBD with deterministic backward auxiliary evolution.

For each system gate U, apply U on physical system spins and U.conj() on
the first qubit of each Kraus leg BEFORE the spatial SVD. This is the exact
purification gauge A -> U A U^dagger when K=2; with spectator Kraus factors
it is still a unitary gauge and cannot change the physical density matrix.
It leaves the infinite-temperature purification invariant at alpha=0.

Physical gates follow precisely the production ordered-bond Strang sequence.
Bath+coupling half steps use the same exact local exponential. By default,
the bath purification qubit counter-rotates under its free Hamiltonian. With
auxiliary_coupling=True, the auxiliary system and bath qubits instead receive
the conjugate full local gate; this preserves the infinite-temperature state
even at nonzero coupling. Both choices are density-matrix-preserving gauges.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm
import torch

from task1.gibbs_bath import I, X, Z, PAULIS, envelope
from task1.gibbs_bath_lpdo import maximally_mixed  # establishes code_clean path
from lpdo.gpu_lpdo import (_right_canonicalize_torch, _retained_rank_torch,
                           _svd_torch_robust, validate_torch_lpdo,
                           canonicalize_lpdo_torch, compress_spatial_bonds_torch)


@dataclass
class GaugeGates:
    bonds: list


@torch.no_grad()
def move_kraus_bit(source, site, neighbor):
    """Exactly move the last Kraus bit to an adjacent site's last Kraus slot.

    This permutation changes only which site stores an auxiliary label. It is
    a two-site SWAP after padding the destination's empty slot, hence an exact
    isometric MPU embedding. The crossed spatial bond doubles; rho is fixed.
    The leading reference-qubit labels on both sites are untouched.
    """
    if abs(site-neighbor) != 1 or min(site,neighbor) < 0 or max(site,neighbor) >= len(source):
        raise ValueError('The destination must be an adjacent site')
    if source[site].shape[-1] < 4 or source[site].shape[-1] % 2:
        raise ValueError('Need a spectator bit in addition to the reference qubit')
    work = list(source)
    eye = torch.eye(2,dtype=source[site].dtype,device=source[site].device)
    if neighbor == site+1:
        a,b = source[site:site+2]
        l,m,p,q = a.shape
        _,r,s,k = b.shape
        work[site] = a.reshape(l,m,p,q//2,2).permute(0,1,4,2,3).reshape(l,2*m,p,q//2).contiguous()
        work[neighbor] = torch.einsum('mrsk,tu->mtrsku',b,eye).reshape(2*m,r,s,2*k).contiguous()
    else:
        a,b = source[neighbor:site+1]
        l,m,p,k = a.shape
        _,r,s,q = b.shape
        work[neighbor] = torch.einsum('lmpk,tu->lmtpku',a,eye).reshape(l,2*m,p,2*k).contiguous()
        work[site] = b.reshape(m,r,s,q//2,2).permute(0,4,1,2,3).reshape(2*m,r,s,q//2).contiguous()
    validate_torch_lpdo(work)
    return work


@torch.no_grad()
def compress_bath_history(source, site, probabilities, *, max_spatial, max_kraus=4):
    """Use known bath labels and empty adjacent Kraus slots before generic fitting.

    Input follows fold_bath: q=(old Kraus, initial bath label, final bath).
    Remove an exactly unpopulated initial-bath label if it remains numerically
    zero. Otherwise move surplus history bits to empty adjacent Kraus slots.
    If no such slot exists, return None: a general compression is still needed.
    Only the optional final spatial truncation loses information. This is a
    useful first-collision strategy, not an unlimited-capacity compression.
    """
    if max_kraus < 2 or max_kraus%2 or source[site].shape[-1]%4:
        raise ValueError('Expected even Kraus cap and the unmodified traced thermal-bath labels')
    work = list(source)
    removed = 0.
    zero_label = None
    if probabilities[1] == 0. or probabilities[0] == 0.:
        occupied = 0 if probabilities[1] == 0. else 1
        a = work[site]
        l,r,p,q = a.shape
        split = a.reshape(l,r,p,q//4,2,2)
        norm = float(torch.linalg.vector_norm(a))
        removed = float(torch.linalg.vector_norm(split[:,:,:,:,1-occupied,:]))/max(norm,1e-300)
        if removed <= 1e-13:
            work[site] = split[:,:,:,:,occupied,:].reshape(l,r,p,q//2).contiguous()
            zero_label = 1-occupied
    moves = []
    while work[site].shape[-1] > max_kraus:
        available = [j for j in (site-1,site+1) if 0 <= j < len(work)
                     and 2*work[j].shape[-1] <= max_kraus]
        if not available:
            return None,dict(method='history_redistribution_unavailable',reason='No empty adjacent Kraus slot')
        neighbor = available[0]
        work = move_kraus_bit(work,site,neighbor)
        moves.append(dict(source=site,destination=neighbor))
    expanded = max(a.shape[1] for a in work)
    work,_ = canonicalize_lpdo_torch(work)
    if expanded > max_spatial:
        work,diag = compress_spatial_bonds_torch(work,max_bond=max_spatial,relative_cutoff=1e-12)
        loss = max(0.,1.-diag.norm_squared_before_normalization)
        maximum_tail = diag.maximum_relative_discarded_weight
    else:
        loss = maximum_tail = 0.
    return work,dict(method='bath_history_redistribution',moves=moves,
                     removed_zero_initial_bath_label=zero_label,
                     zero_label_relative_core_norm=removed,
                     maximum_bond_before_optional_spatial_truncation=expanded,
                     maximum_spatial_discarded_weight=maximum_tail,
                     relative_cost=loss,converged=True,polar_passes=0,objective_evaluations=0,
                     stop_reason='exact_history_embedding' if expanded <= max_spatial else 'history_embedding_then_spatial_truncation')


def prepare_gauge_gates(c, *, device='cpu', dtype=torch.complex128):
    if c.L < 2:
        raise ValueError('At least two system sites are required')
    field = c.hx*X + c.hz*Z
    sequence = ([(i, .5, 'left_to_right') for i in range(c.L-2)]
                + [(c.L-2, 1., 'right_to_left')]
                + [(i, .5, 'right_to_left') for i in range(c.L-3, -1, -1)])
    gates = []
    for i, part, direction in sequence:
        bond = (c.J*np.kron(Z, Z)
                + (1. if i == 0 else .5)*np.kron(field, I)
                + (1. if i == c.L-2 else .5)*np.kron(I, field))
        u = expm(-1j*c.step_size*part*bond).reshape(2, 2, 2, 2)
        gates.append((i, torch.as_tensor(u, dtype=dtype, device=device), direction))
    return GaugeGates(gates)


@torch.no_grad()
def align_reference_qubits(source):
    """Restore an on-site reference basis after Kraus compression.

    Compression may rotate degenerate Kraus bases even for rho=I/d. For each
    site, take the dominant vector of the physical+Kraus reduced state and
    polar-align its physical-by-Kraus matrix to a positive 2x2 matrix on
    Kraus labels (reference=0,spectator=0), (reference=1,spectator=0).
    Complete the transformation unitarily on the remaining Kraus labels.
    This is only a gauge rotation: no eigenvectors or singular values of
    the actual purification are discarded. It restores the Bell-pair gauge
    exactly for an on-site maximally mixed purification. Away from that
    limit it is a local heuristic, not an entropy-optimal global gauge.
    """
    work = []
    for a in source:
        if a.shape[2] != 2:
            raise ValueError('Align the reference qubits after tracing the physical bath')
        work.append(torch.nn.functional.pad(a, (0, a.shape[-1] % 2)))
    work = _right_canonicalize_torch(work, consume=True)
    for i, a in enumerate(work):
        left, right, p, q = a.shape
        # All exterior bases are orthonormal at the moving canonical center.
        matrix = a.permute(2, 3, 0, 1).reshape(p*q, left*right)
        reduced = matrix@matrix.mH
        _, vectors = torch.linalg.eigh((reduced+reduced.mH)/2)
        dominant = vectors[:, -1].reshape(p, q)
        kwargs = dict(driver='gesvd') if a.is_cuda else {}
        u, _, vh = torch.linalg.svd(dominant, full_matrices=True, **kwargs)
        right_rotation = torch.cat([vh[:p].mH@u.mH, vh[p:].mH],dim=1)
        order = [0, q//2] + [j for j in range(q) if j not in (0, q//2)]
        rotation = torch.empty_like(right_rotation)
        rotation[:, order] = right_rotation
        a = torch.einsum('lrpk,kj->lrpj', a, rotation).contiguous()
        if i+1 < len(work):
            qr, r = torch.linalg.qr(a.permute(0,2,3,1).reshape(left*p*q,right),mode='reduced')
            work[i] = qr.reshape(left,p,q,qr.shape[1]).permute(0,3,1,2).contiguous()
            work[i+1] = torch.einsum('ab,brpq->arpq',r,work[i+1]).contiguous()
        else:
            work[i] = a
    validate_torch_lpdo(work)
    return work


def _local_half(core, c, pauli, omega, time, *, auxiliary_gauge, auxiliary_coupling=False):
    left, right, p, q = core.shape
    if p != 4 or q % 2:
        raise ValueError('Active site needs (system,bath) physical and a bath Kraus qubit')
    half_dt = .5*c.step_size
    coupling = c.alpha*envelope(time, c.sigma)
    local_h = -.5*omega*np.kron(I, Z) + coupling*np.kron(PAULIS[pauli], X)
    frequency = np.hypot(.5*omega, coupling)
    u = (np.cos(frequency*half_dt)*np.eye(4)
         - 1j*half_dt*np.sinc(frequency*half_dt/np.pi)*local_h)
    u = torch.as_tensor(u, dtype=core.dtype, device=core.device)
    result = torch.einsum('op,lrpk->lrok', u, core)
    if auxiliary_gauge:
        if auxiliary_coupling:
            if q%4:
                raise ValueError('The full auxiliary local gate needs system and bath reference qubits')
            # q=(reference system, prior history, reference bath). Applying
            # the conjugate FULL local gate is also a pure auxiliary gauge.
            # For a square initial purification this evolves sqrt(rho_joint)
            # by conjugation, and exactly preserves I for beta=0 as well.
            result = torch.einsum('uvst,lrpsht->lrpuhv',u.conj().reshape(2,2,2,2),
                                   result.reshape(left,right,p,2,q//4,2))
            return result.reshape(left,right,p,q).contiguous()
        # attach_thermal_bath appends the bath's purification label LAST.
        back = torch.as_tensor(np.exp(-.5j*omega*half_dt*np.array([1., -1.])),
                               dtype=core.dtype, device=core.device)
        result = (result.reshape(left, right, p, q//2, 2)*back).reshape(left, right, p, q)
    return result.contiguous()


@torch.no_grad()
def gauge_tebd_step(source, c, gates, site, pauli, omega, time, *, max_bond,
                    relative_cutoff=1e-12, auxiliary_gauge=True, auxiliary_coupling=False):
    """Apply one full step; return right-canonical, normalized LPDO cores.

    Physical index is (system qubit, optional bath); Kraus index is
    (reference-system qubit, spectator labels, optional bath-purifier).
    Discarded weights are individual canonical SVD tails, not a global error.
    """
    return _gauge_tebd_step(source,c,gates,[dict(site=site,pauli=pauli,omega=omega)],time,
        max_bond=max_bond,relative_cutoff=relative_cutoff,
        auxiliary_gauge=auxiliary_gauge,auxiliary_coupling=auxiliary_coupling)


@torch.no_grad()
def gauge_tebd_parallel_step(source,c,gates,choices,time,*,max_bond,
                             relative_cutoff=1e-12,auxiliary_gauge=True,
                             auxiliary_coupling=True):
    """One shared system step with independent local baths at EVERY site.

    Local bath+interaction terms commute across supersites. Apply all local
    half gates, one system Strang sweep, then all local half gates. This is a
    simultaneous multi-bath channel, not L successive single-bath collisions.
    """
    if sorted(row['site'] for row in choices)!=list(range(c.L)):
        raise ValueError('Exactly one bath choice per system site is required')
    return _gauge_tebd_step(source,c,gates,choices,time,max_bond=max_bond,
        relative_cutoff=relative_cutoff,auxiliary_gauge=auxiliary_gauge,
        auxiliary_coupling=auxiliary_coupling)


def _gauge_tebd_step(source,c,gates,choices,time,*,max_bond,
                     relative_cutoff,auxiliary_gauge,auxiliary_coupling):
    if len(source) != c.L or any(not 0<=row['site']<c.L for row in choices) or max_bond < 1:
        raise ValueError('Invalid chain length, active site, or bond cap')
    if any(a.shape[2] % 2 or (auxiliary_gauge and a.shape[3] % 2) for a in source):
        raise ValueError('System/reference qubit must be the first local factor')
    work = list(source)
    for row in choices:
        site=row['site']
        work[site] = _local_half(work[site],c,row['pauli'],row['omega'],time,
            auxiliary_gauge=auxiliary_gauge,auxiliary_coupling=auxiliary_coupling)
    work = _right_canonicalize_torch(work)
    tails = []
    for i, gate, direction in gates.bonds:
        a, b = work[i:i+2]
        left, _, p, q = a.shape
        _, right, s, t = b.shape
        theta = torch.einsum('lmpk,mrsh->lpkshr', a, b)
        if auxiliary_gauge:
            theta = theta.reshape(left, 2, p//2, 2, q//2, 2, s//2, 2, t//2, right)
            theta = torch.einsum('uvst,lsbaftcdgr->lubafvcdgr', gate, theta)
            theta = torch.einsum('xyad,lubafvcdgr->lubxfvcygr', gate.conj(), theta)
        else:
            theta = theta.reshape(left, 2, p//2, q, 2, s//2, t, right)
            theta = torch.einsum('uvst,lsbqtchr->lubqvchr', gate, theta)
        matrix = theta.reshape(left*p*q, s*t*right)
        u, values, vh = _svd_torch_robust(matrix)
        rank = _retained_rank_torch(values, max_bond=max_bond, relative_cutoff=relative_cutoff)
        norm = values.square().sum()
        if not bool(torch.isfinite(norm)) or float(norm) <= 0:
            raise FloatingPointError('Invalid two-site purification norm')
        tails.append(float(values[rank:].square().sum()/norm))
        u, values, vh = u[:, :rank], values[:rank], vh[:rank]
        if direction == 'left_to_right':
            vh = values[:, None]*vh
        else:
            u = u*values
        work[i] = u.reshape(left, p, q, rank).permute(0, 3, 1, 2).contiguous()
        work[i+1] = vh.reshape(rank, s, t, right).permute(0, 3, 1, 2).contiguous()
    for row in choices:
        site=row['site']
        work[site] = _local_half(work[site],c,row['pauli'],row['omega'],time,
            auxiliary_gauge=auxiliary_gauge,auxiliary_coupling=auxiliary_coupling)
    # The last split leaves the orthogonality center at site zero. All local
    # physical/Kraus gates are unitary, so this single-core norm is global.
    norm = torch.linalg.vector_norm(work[0])
    work[0] = work[0]/norm
    validate_torch_lpdo(work)
    return work, dict(maximum_gate_discarded_weight=max(tails),
                      sum_gate_discarded_weights=sum(tails),
                      norm_squared_before_normalization=float(norm.square()),
                      maximum_bond=max(a.shape[1] for a in work),
                      auxiliary_gauge=auxiliary_gauge,auxiliary_coupling=auxiliary_coupling)
