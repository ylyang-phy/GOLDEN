"""Direct density MPOs, R[l,r,ket,bra], without a purification or Gaussian ansatz.

Spatial fits reuse MPS kernels on vec(R), with a singleton spectator index.
The exact target is (U tensor U*) vec(R); its norm is known from unitarity.
Trace normalization is restored explicitly after every spatial fit.
"""
from dataclasses import asdict
import math
import time

import numpy as np
import torch

from lpdo.gpu_lpdo import (
    _lpdo_log_norm_squared_torch, _exact_layered_normalized_infidelity_torch,
    _variational_two_site_sweep_torch, canonicalize_lpdo_torch,
    compress_spatial_bonds_torch, estimate_two_site_variational_workspace_torch,
    active_cuda_svd_driver_torch,
)
from lpdo.zipup_initial import zipup_initial_guess_torch, estimate_zipup_initial_workspace_torch
from task1.fermionic_bulk import ANN, NUM, Z


def vectorize(cores):
    return [a.reshape(a.shape[0], a.shape[1], a.shape[2]*a.shape[3], 1) for a in cores]


def unvectorize(cores, dimension):
    return [a.reshape(a.shape[0], a.shape[1], dimension, dimension) for a in cores]


def identity_state(length, *, device='cpu'):
    return [(torch.eye(2, dtype=torch.complex128, device=device)/2).reshape(1, 1, 2, 2)
            for _ in range(length)]


def attach_baths(cores):
    result = []
    for a in cores:
        b = a.new_zeros(a.shape[0], a.shape[1], 4, 4)
        b[:, :, ::2, ::2] = a
        result.append(b)
    return result


def conjugation_mpo(unitary):
    """Local row-vectorization of U R U^dagger; MPO bond is squared."""
    return [torch.einsum('aboi,cdpj->acbdopij', a, a.conj()).reshape(
        a.shape[0]**2, a.shape[1]**2, a.shape[2]**2, a.shape[3]**2).contiguous()
        for a in unitary]


def trace_value(cores):
    e = cores[0].new_ones(1)
    for a in cores:
        e = e @ a.diagonal(dim1=2, dim2=3).sum(-1)
    return complex(e.item())


def normalize_trace(cores):
    value = trace_value(cores)
    if not math.isfinite(abs(value)) or abs(value) < 1e-100:
        raise FloatingPointError('Density MPO has zero/nonfinite trace')
    return [cores[0]/value, *cores[1:]], value


def fermionic_trace(cores):
    """Exact signed partial trace, with one prefix-bath-parity bond (rank two).

    Ket and bra share the traced bath bit b. The reorder phase is
    (-1)^[sum_(i<j) b_i (s_j+t_j)], with independent system ket/bra bits s,t.
    """
    result = []
    for i, a in enumerate(cores):
        l, r, d, _ = a.shape
        if d != 4:
            raise ValueError('Fermionic trace requires system-bath supersites')
        nl, nr = (1 if i == 0 else 2), (1 if i == len(cores)-1 else 2)
        out = a.new_zeros(l, nl, r, nr, 2, 2)
        for before in range(nl):
            for b in range(2):
                after = 0 if nr == 1 else before ^ b
                for s in range(2):
                    for t in range(2):
                        out[:, before, :, after, s, t] += (-1)**(before*(s+t))*a[:, :, 2*s+b, 2*t+b]
        result.append(out.reshape(l*nl, r*nr, 2, 2))
    return result


@torch.no_grad()
def evolve(cores, superoperator, *, max_bond, sweeps=2, cutoff=1e-6,
           zipup_cutoff=1e-7, workspace_gib=32):
    started = time.perf_counter()
    source = vectorize(cores)
    estimate = estimate_two_site_variational_workspace_torch(source, superoperator, source, max_bond=max_bond)
    # The generic estimate includes an unnecessary four-layer target norm.
    # cut_peak includes the cached environments, cross overlaps, QR/SVD, and copies.
    peak = max(max(estimate.cut_peak_nbytes_upper_bounds),
               estimate_zipup_initial_workspace_torch(source, superoperator,
                   max_bond=max_bond, working_bond=3*max_bond//2))
    if peak > workspace_gib*2**30:
        raise MemoryError(f'Density-MPO fit workspace {peak/2**30:.2f} GiB exceeds {workspace_gib} GiB')
    target_log_norm = _lpdo_log_norm_squared_torch(source)
    work, initializer = zipup_initial_guess_torch(source, superoperator, max_bond=max_bond,
        relative_cutoff=zipup_cutoff, working_bond=3*max_bond//2,
        maximum_workspace_bytes=int(workspace_gib*2**30))
    work, _ = canonicalize_lpdo_torch(work)
    def loss(candidate):
        return _exact_layered_normalized_infidelity_torch(source, superoperator, candidate,
                                                        target_log_norm_squared=target_log_norm)
    current = loss(work); history = [current]; tails = []; accepted = 0
    for sweep in range(sweeps):
        candidate, weights = _variational_two_site_sweep_torch(source, superoperator, work,
            max_bond=max_bond, relative_cutoff=cutoff,
            direction='left_to_right' if sweep % 2 == 0 else 'right_to_left')
        value = loss(candidate)
        if value <= current+2e-11:
            work, current = candidate, value
            accepted += 1
        history.append(current); tails.append(sum(weights))
    output, trace_before = normalize_trace(unvectorize(work, cores[0].shape[2]))
    return output, dict(method='direct_density_mpo_two_site_als',
        svd_driver=(active_cuda_svd_driver_torch() or 'default') if cores[0].is_cuda else 'cpu_lapack',
        overlap_contraction='exact output-physical-index slicing',
        objective='normalized Hilbert-Schmidt infidelity of vec(rho), not purification infidelity',
        target='untruncated (U tensor U*) vec(rho)', target_norm='unitary invariance of Hilbert-Schmidt norm',
        normalized_hs_infidelity=current, loss_history=history, sweeps_accepted=accepted,
        sum_discarded_weights=tails, initializer=initializer, estimated_workspace_gib=peak/2**30,
        trace_before_normalization=[trace_before.real, trace_before.imag],
        maximum_spatial_bond=max(a.shape[1] for a in output), seconds=time.perf_counter()-started)


def hs_overlap(first, second):
    e = first[0].new_ones(1, 1)
    for a, b in zip(first, second):
        t = torch.einsum('ab,arij->brij', e, a.conj())
        e = torch.einsum('brij,bsij->rs', t, b)
    return complex(e.item())


@torch.no_grad()
def compress_trace(cores, *, max_bond, cutoff):
    started = time.perf_counter()
    target = fermionic_trace(cores)
    fitted, diagnostic = compress_spatial_bonds_torch(vectorize(target), max_bond=max_bond,
                                                    relative_cutoff=cutoff)
    output, trace_before = normalize_trace(unvectorize(fitted, 2))
    a, b, ab = hs_overlap(target, target).real, hs_overlap(output, output).real, hs_overlap(target, output)
    info = dict(method='exact_fermionic_trace_then_canonical_mpo_svd',
        svd_driver=(active_cuda_svd_driver_torch() or 'default') if cores[0].is_cuda else 'cpu_lapack',
        relative_squared_hs_error=max(0., (a+b-2*ab.real)/a),
        normalized_hs_infidelity=max(0., 1-abs(ab)**2/(a*b)),
        trace_before_normalization=[trace_before.real, trace_before.imag],
        source_maximum_spatial_bond=max(x.shape[1] for x in target),
        diagnostic=asdict(diagnostic), seconds=time.perf_counter()-started)
    return target, output, info


class Measurements:
    def __init__(self, cores):
        self.cores = cores
        self.transfers = [a.diagonal(dim1=2, dim2=3).sum(-1) for a in cores]
        self.left = [cores[0].new_ones(1)]
        for t in self.transfers:
            self.left.append(self.left[-1] @ t)
        self.right = [None]*(len(cores)+1)
        self.right[-1] = cores[0].new_ones(1)
        for i in range(len(cores)-1, -1, -1):
            self.right[i] = self.transfers[i] @ self.right[i+1]
        self.trace = complex(self.left[-1].item())

    def transfer(self, i, operator):
        op = torch.as_tensor(np.ascontiguousarray(operator), device=self.cores[0].device,
                             dtype=self.cores[0].dtype)
        return torch.einsum('lrst,ts->lr', self.cores[i], op)

    def expectation(self, operators):
        e = self.left[0]
        for i, t in enumerate(self.transfers):
            e = e @ (self.transfer(i, operators[i]) if i in operators else t)
        return complex(e.item())/self.trace

    def pair(self, i):
        a = torch.einsum('l,lrst->rst', self.left[i], self.cores[i])
        b = torch.einsum('rqst,q->rst', self.cores[i+1], self.right[i+2])
        d = self.cores[i].shape[2]
        return torch.einsum('rst,ruv->sutv', a, b).reshape(d*d, d*d)/self.trace


def entropy(cores):
    trace = trace_value(cores)
    hs = hs_overlap(cores, cores).real
    dagger = [a.conj().transpose(2, 3) for a in cores]
    square = hs_overlap(dagger, cores)
    purity = square/(trace*trace)
    hermiticity = math.sqrt(max(0., 2*(hs-square.real))/max(hs, 1e-300))
    positive_scalar = purity.real > 0 and abs(purity.imag) < 1e-8*max(abs(purity.real), 1e-300)
    return dict(purity=float(purity.real), purity_imaginary=float(purity.imag),
        renyi2_bits=-math.log2(purity.real) if positive_scalar else None,
        renyi2_nats=-math.log(purity.real) if positive_scalar else None,
        trace_real=trace.real, trace_imaginary=trace.imag,
        relative_hermiticity_defect=hermiticity,
        method='direct_density_mpo_Tr_rho_squared',
        positivity_guaranteed=False)


@torch.no_grad()
def observe(cores, *, paired=False, J=1.):
    cache = Measurements(cores);length = len(cores)
    if paired:
        start, middle, finish, number = np.kron(ANN.conj().T, Z), np.kron(Z, Z), np.kron(ANN, np.eye(2)), np.kron(NUM, np.eye(2))
    else:
        start, middle, finish, number = ANN.conj().T, Z, ANN, NUM
    c = np.zeros((length, length), complex)
    # Measure both directions independently: do not assume MPO Hermiticity.
    for i in range(length):
        c[i, i] = complex((cache.left[i] @ cache.transfer(i, number) @ cache.right[i+1]).item())/cache.trace
        for adjoint in (False, True):
            e = cache.left[i] @ cache.transfer(i, start.conj().T if adjoint else start)
            for j in range(i+1, length):
                value = complex((e @ cache.transfer(j, finish.conj().T if adjoint else finish) @ cache.right[j+1]).item())/cache.trace
                if adjoint: c[i, j] = value
                else: c[j, i] = value
                e = e @ cache.transfer(j, middle)
    z = np.kron(Z, np.eye(2)) if paired else Z
    center = (length-1)//2; distances = list(range(1, length-center))
    zz = [cache.expectation({center:z, center+r:z}) for r in distances]
    system = fermionic_trace(cores) if paired else cores
    values = dict(energy=float((2*J*(np.trace(c, offset=1)+np.trace(c, offset=-1))).real),
        particle_number=float(np.trace(c).real), occupations=np.diag(c).real.tolist(),
        zz_distances=distances, zz_correlations=[v.real for v in zz],
        maximum_observable_imaginary=max([abs(np.trace(c).imag)]+[abs(v.imag) for v in zz]),
        correlation_hermiticity_defect=float(np.max(np.abs(c-c.conj().T))),
        maximum_spatial_bond=max(a.shape[1] for a in cores),
        stored_complex_parameters=sum(a.numel() for a in cores),
        state_tensor_gib=sum(a.numel()*a.element_size() for a in cores)/2**30,
        entropy=entropy(system))
    if paired: values['joint_entropy'] = entropy(cores)
    return values, c


def local_audit(before, after, exact_c, exact_f=None):
    from task1.run_fermionic_bulk_jw import gaussian_pair
    sites = sorted({max(0, min(i, len(before)-2)) for i in
                    (0, len(before)//4, len(before)//2-1, 3*len(before)//4, len(before)-2)})
    first, second = Measurements(before), Measurements(after)
    out = dict(bonds_zero_based=sites, postcompression_reference_distances=[],
               precompression_reference_distances=[], compression_induced_distances=[],
               minimum_two_site_eigenvalues=[], two_site_hermiticity_defects=[])
    def distance(a,b):return float(torch.linalg.svdvals(a-b).sum()/2)
    for i in sites:
        a,b = first.pair(i),second.pair(i)
        ref = torch.as_tensor(gaussian_pair(exact_c,i,exact_f),device=a.device,dtype=a.dtype)
        out['postcompression_reference_distances'].append(distance(b,ref))
        out['precompression_reference_distances'].append(distance(a,ref))
        out['compression_induced_distances'].append(distance(a,b))
        out['minimum_two_site_eigenvalues'].append(float(torch.linalg.eigvalsh((b+b.mH)/2).min()))
        out['two_site_hermiticity_defects'].append(float(torch.linalg.norm(b-b.mH)))
    for key in ('postcompression_reference','precompression_reference','compression_induced'):
        out[key+'_max'] = max(out[key+'_distances'])
    out['scope'] = 'Half trace-norm differences; local positivity checks do not certify global positivity'
    return out
