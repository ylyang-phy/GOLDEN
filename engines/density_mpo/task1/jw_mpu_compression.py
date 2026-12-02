"""JW ancilla gauge followed by parity-labeled polar Kraus compression.

The physical evolution and candidate LPDO cores are unrestricted. The
embedding has parity-labeled columns and residual Kraus gates conserve total
ancilla parity, so the next channel can apply the same exact JW gauge in the
correct retained basis. There is no truncation of the optimization target.
"""
from functools import partial
import math
import torch
from lpdo.fixed_target_isometry_tn import _circuit_from_embeddings, norm_squared
from lpdo.local_trace_fit import _move_left, _move_right
from lpdo.gpu_lpdo import compress_spatial_bonds_torch
from task1.causal_brickwall import compile_unitary, gate_row_sweep, _compose_site
from task1.jw_ancilla_gauge import gauged_fermionic_fold, total_parity_expectation


def folded_parities(old):
    return [[int(p)^b for p in site for b in (0, 1)] for site in old]


def system_parity_expectation(cores, parities):
    env = cores[0].new_ones(1, 1)
    for a, values in zip(cores, parities):
        labels = torch.as_tensor(values, device=a.device)
        signs = (1-2*((torch.arange(2, device=a.device)[:,None]+labels[None,:])%2)).to(a.dtype)
        tmp = torch.einsum('ac,abpq->bpqc', env, a.conj())
        env = torch.einsum('bpqc,cdpq->bd', tmp, a*signs)
    return float(env.squeeze().real/norm_squared(cores))


def parity_embedding(matrix, labels, count):
    """Largest local covariance eigenvectors, with explicit parity labels.

    Selection is across both sectors: their retained dimensions are not
    forced to be equal. Only the arbitrary basis choice inside degenerate
    eigenspaces is fixed to resolve parity.
    """
    labels = torch.as_tensor(labels, dtype=torch.int64, device=matrix.device)
    gram = matrix.mH@matrix
    choices = []
    for parity in (0, 1):
        indices = torch.where(labels == parity)[0]
        if not len(indices):
            continue
        block = gram[indices[:,None], indices[None,:]]
        values, vectors = torch.linalg.eigh((block+block.mH)/2)
        for j in range(len(indices)):
            vector = matrix.new_zeros(matrix.shape[1])
            vector[indices] = vectors[:,j]
            choices.append((float(values[j]), parity, vector))
    choices.sort(key=lambda v:v[0], reverse=True)
    if count > len(choices):
        raise ValueError('Output Kraus dimension exceeds the source space')
    selected = choices[:count]
    return torch.stack([v[2] for v in selected], dim=1), [v[1] for v in selected]


def seed_candidate(source, max_spatial, max_kraus, depth, seed, *, active_bonds, source_parities):
    work = [a.detach().clone() for a in source]
    for i in range(len(work)-1, 0, -1):
        _move_left(work, i)
    embeddings, retained_parities = [], []
    for i, a in enumerate(work):
        matrix = a.reshape(-1, a.shape[-1])
        embedding, labels = parity_embedding(matrix, source_parities[i], max_kraus)
        embeddings.append(embedding)
        retained_parities.append(labels)
        work[i] = (matrix@embedding).reshape(*a.shape[:-1], max_kraus)
        if i < len(work)-1:
            _move_right(work, i)
    work, diagnostic = compress_spatial_bonds_torch(work, max_bond=max_spatial, relative_cutoff=0.)
    work[-1] *= math.sqrt(diagnostic.norm_squared_before_normalization)
    dims = [a.shape[2]*max_kraus for a in work]
    left, right = [1], [1]*(len(work)+1)
    for d in dims:
        left.append(min(max_spatial, left[-1]*d))
    for i in range(len(work)-1, -1, -1):
        right[i] = min(max_spatial, right[i+1]*dims[i])
    caps = [min(a,b) for a,b in zip(left,right)]
    padded = []
    for i, a in enumerate(work):
        b = a.new_zeros(caps[i], caps[i+1], a.shape[2], max_kraus)
        b[:a.shape[0], :a.shape[1]] = a
        padded.append(b)
    center = len(padded)//2
    for i in range(len(padded)-1, center, -1):
        _move_left(padded, i)
    for i in range(center):
        _move_right(padded, i)
    circuit = _circuit_from_embeddings(embeddings, [a.shape[-1] for a in source],
        depth, seed, 0., active_bonds=active_bonds)
    return padded, circuit, retained_parities


def parity_polar(environment, labels):
    labels = torch.as_tensor(labels, dtype=torch.int64, device=environment.device)
    gate = torch.zeros_like(environment)
    for parity in (0, 1):
        indices = torch.where(labels == parity)[0]
        if len(indices):
            block = environment[indices[:,None], indices[None,:]]
            u, _, vh = torch.linalg.svd(block, full_matrices=False)
            gate[indices[:,None], indices[None,:]] = u@vh
    return gate


@torch.no_grad()
def compress_joint(joint, old_parities, settings, progress=None):
    """Return B, residual circuit, retained parity labels and diagnostics.

    The total isometry in the original target basis is W_JW V_odd V_even E.
    The fixed W_JW is represented by its analytic formula and old parity
    labels; the returned circuit stores only the residual V and E.
    """
    from lpdo import isometry_alternating_polar as polar
    source = gauged_fermionic_fold(joint, old_parities)
    parities = folded_parities(old_parities)
    # K is a cap. The first channel starts at K=1 (pure) or K=2 (mixed)
    # and doubles its Kraus dimension when the bath is folded in;
    # requesting cap K=8 must not ask for eight columns in a four-dimensional
    # source space or invent parity labels for padded zero columns.
    effective_kraus = min(settings.K,min(len(p) for p in parities))
    absorb_embeddings = settings.K > 4
    retained = None
    def initialize(source, max_spatial, max_kraus, depth, seed, *, active_bonds=None):
        nonlocal retained
        b, circuit, retained = seed_candidate(source, max_spatial, max_kraus, depth, seed,
            active_bonds=active_bonds, source_parities=parities)
        return b, circuit
    def gate_pass(source, candidate, circuit, *, forward=True, max_auxiliary_bond=64,
                  max_workspace_bytes=32*2**30, fixed_cache=None, return_cache=False):
        split = len(range(0,len(source)-1,2))
        first = [e.reshape(1,1,*e.shape) for e in circuit.embeddings]
        unitary = compile_unitary(circuit.dimensions, source[0],
            [circuit.gates[:split], circuit.gates[split:]],
            right_embeddings=circuit.embeddings if absorb_embeddings else None)
        def solve(h, old, bond):
            labels = [(a+b)%2 for a in parities[bond] for b in parities[bond+1]]
            return parity_polar(h, labels)
        events = []
        for row in ((0,1) if forward else (1,0)):
            events.extend(gate_row_sweep(source, candidate, first, unitary, row,
                forward=forward, max_workspace_bytes=max_workspace_bytes, unitary_solver=solve))
        circuit.gates = unitary['gates'][0]+unitary['gates'][1]
        auxiliary = (unitary['mpo'] if absorb_embeddings else
                     [_compose_site(v,e) for v,e in zip(unitary['mpo'],first)])
        if max(a.shape[1] for a in auxiliary) > max_auxiliary_bond:
            raise MemoryError('Parity-resolved residual MPU exceeds the auxiliary bond guard')
        return (events, auxiliary, None, 0.) if return_cache else (events, auxiliary)
    previous = polar.single_site_svd_initialization, polar.gate_pass, polar.candidate_two_site_sweep
    try:
        polar.single_site_svd_initialization = initialize
        polar.gate_pass = gate_pass
        polar.candidate_two_site_sweep = partial(previous[2], svd_driver='gesvd')
        result, circuit, info = polar.fit_alternating_polar(source,
            max_spatial=settings.D, max_kraus=effective_kraus, depth=1,
            sweeps=settings.mpu_polar_sweeps, als_sweeps=1,
            max_evaluations=1+2*settings.mpu_polar_sweeps,
            tolerance=settings.mpu_tolerance, inner_tolerance=settings.mpu_inner_tolerance,
            seed=settings.seed, max_auxiliary_bond=settings.mpu_max_auxiliary_bond,
            max_workspace_bytes=int(settings.workspace_gib*2**30), progress=progress)
    finally:
        polar.single_site_svd_initialization, polar.gate_pass, polar.candidate_two_site_sweep = previous
    info.update(jw_mpu=True, jw_mpu_bond=2, source_truncated=False,
        configured_kraus_cap=settings.K,effective_kraus_cap=effective_kraus,
        embeddings_absorbed_in_exterior_mpo=absorb_embeddings,
        residual_mpu_layout='brickwall', residual_mpu_depth=1,
        residual_gates_preserve_ancilla_parity=True,
        old_kraus_parities=old_parities, output_kraus_parities=retained,
        input_total_parity_expectation=total_parity_expectation(joint, old_parities),
        output_total_parity_expectation=system_parity_expectation(result, retained),
        target_basis='Exact JW-gauged target; total W = W_JW V_odd V_even E')
    return result, circuit, retained, info
