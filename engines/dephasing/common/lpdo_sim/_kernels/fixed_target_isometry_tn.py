"""Numerical kernels selected from the validated LPDO implementation."""

from __future__ import annotations
from robust_linalg import svd as robust_svd

import math

from dataclasses import dataclass

from functools import lru_cache

import torch

from lpdo_sim._kernels.uhlmann_tn import _overlap_step, _overlap_right_step, _norm_step, estimate_overlap_contraction_cost

from lpdo_sim._kernels.local_trace_fit import _move_left, _move_right

@dataclass
class FullKrausCircuit:
    embeddings: list
    gates: list
    bonds: list
    dimensions: list
    base_alignment: list | None = None


def _circuit_base(circuit):
    """Fixed rectangular input map, followed by the optimizable square gates."""
    return (list(circuit.base_alignment) if circuit.base_alignment is not None
            else [e.reshape(1,1,*e.shape) for e in circuit.embeddings])


@lru_cache(maxsize=64)
def _contraction_axes(equation):
    inputs, output = equation.split('->')
    first, second = inputs.split(',')
    contracted = ''.join(i for i in first if i in second and i not in output)
    left = ''.join(i for i in first if i not in contracted)
    right = ''.join(i for i in second if i not in contracted)
    if len(set(left+right)) != len(left+right):
        raise ValueError('This binary contraction does not support shared batch indices')
    return (tuple(first.index(i) for i in contracted),
            tuple(second.index(i) for i in contracted),
            tuple((left+right).index(i) for i in output))


def _binary_contract(equation, first, second):
    """Cached tensor-dot axes avoid repeated einsum equation dispatch."""
    left, right, order = _contraction_axes(equation)
    return torch.tensordot(first,second,dims=(left,right)).permute(order)


class _CanonicalMPO(list):
    """Exact MPO with a known mixed-canonical center (not operator isometry)."""

    def __init__(self, cores, center):
        super().__init__(cores)
        self.center = center


def _new_storage_bytes(tensors, storages):
    """Account for newly retained allocations, including aliased tensor views.

    MPO snapshots share unchanged cores, and transposed suffix cores share
    their underlying allocations too. Count each whole storage only once.
    ``storages`` belongs to one cache lifetime; keeping its high-water sizes
    is conservative if an allocation is subsequently released or reused.
    """
    added = 0
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = (tensor.device, storage.data_ptr())
        size = storage.nbytes()
        previous = storages.get(key, 0)
        if size > previous:
            added += size-previous
            storages[key] = size
    return added


@torch.no_grad()
def _apply_gate_local(mpo, gate, bond, *, max_auxiliary_bond, max_workspace_bytes):
    """Apply a gate and split its pair without changing its exact rank policy.

    When the operator-Schmidt factor bound is smaller than the dense pair,
    thin QR reduces the SVD to that bound. Every gate Schmidt component is
    retained, including zeros. The numerical-zero threshold always uses
    the original dense pair dimensions, independently of the chosen path.
    """
    work = list(mpo)
    center = getattr(mpo, 'center', None)
    if center is None:
        for i in range(bond):
            _move_right(work, i)
        for i in range(len(work)-1, bond+1, -1):
            _move_left(work, i)
    else:
        for i in range(center, bond):
            _move_right(work, i)
        for i in range(center, bond+1, -1):
            _move_left(work, i)
    a, b = work[bond:bond+2]
    l, old_bond, q, k = a.shape
    _, r, s, h = b.shape
    rows, columns = l*q*k, r*s*h
    gate_columns = min(q*q, s*s)
    factor_columns = old_bond*gate_columns
    thin = factor_columns < min(rows, columns)
    if thin:
        # Include both input cores and the gate, their operator-Schmidt
        # factors, tall pair factors/bases, QR carries, and core SVD factors.
        # The allowance includes vendor temporaries; it is a local workspace
        # guard, not an allocator-level guarantee for all live networks.
        elements = (a.numel()+b.numel()+gate.numel()
                    +(q*q+s*s)*gate_columns
                    +(rows+columns)*factor_columns+factor_columns**2)
        if 16*elements*a.element_size() > max_workspace_bytes:
            raise MemoryError('Local auxiliary gate thin-QR workspace exceeds guard')
        matrix = gate.reshape(q,s,q,s).permute(0,2,1,3).reshape(q*q,s*s)
        gate_u,gate_s,gate_vh = robust_svd(matrix,full_matrices=False)
        root_s = gate_s.sqrt()
        gate_left = (gate_u*root_s).reshape(q,q,gate_columns)
        gate_right = (root_s[:,None]*gate_vh).reshape(gate_columns,s,s)
        first = _binary_contract('amqk,uqt->aukmt',a,gate_left).reshape(rows,factor_columns)
        second = _binary_contract('tvs,mbsh->mtbvh',gate_right,b).reshape(factor_columns,columns)
        left_basis,left_carry = torch.linalg.qr(first,mode='reduced')
        right_basis,right_carry = torch.linalg.qr(second.mH,mode='reduced')
        small = left_carry@right_carry.mH
        u,singular,vh = robust_svd(small,full_matrices=False)
    else:
        if 16*rows*columns*a.element_size() > max_workspace_bytes:
            raise MemoryError('Local auxiliary gate workspace exceeds guard')
        pair = _binary_contract('amqk,mbsh->abqskh',a,b)
        pair = _binary_contract('uvqs,abqskh->aukbvh',gate.reshape(q,s,q,s),pair)
        matrix = pair.reshape(rows,columns)
        u,singular,vh = robust_svd(matrix,full_matrices=False)
    threshold = 32*torch.finfo(singular.dtype).eps*max(rows,columns)*singular[0]
    rank = max(1, int((singular > threshold).sum()))
    if rank > max_auxiliary_bond:
        raise MemoryError(f'Exact auxiliary MPO rank {rank} exceeds guard {max_auxiliary_bond}; '
                          'no approximate isometry truncation was performed')
    left_factor = left_basis@u[:,:rank] if thin else u[:,:rank]
    right_factor = singular[:rank,None]*vh[:rank]
    if thin:
        right_factor = right_factor@right_basis.mH
    work[bond] = left_factor.reshape(l,q,k,rank).permute(0,3,1,2).contiguous()
    work[bond+1] = right_factor.reshape(rank,r,s,h)
    return _CanonicalMPO(work,bond+1), float(singular[rank:].square().sum())


def _boundary(a, rank=3):
    return a.new_ones((1,)*rank)


def overlap(source, candidate, auxiliary):
    env = _boundary(source[0])
    for a,b,u in zip(source,candidate,auxiliary):
        env = _overlap_step(env,a,b,u)
    return env.squeeze()


def norm_squared(cores):
    env = _boundary(cores[0],2)
    for a in cores:
        env = _norm_step(env,a)
    return env.squeeze().real


def cost(source, candidate, auxiliary):
    return float(norm_squared(source)+norm_squared(candidate)-2*overlap(source,candidate,auxiliary).real)


def _physical_workspace_guard(source,candidate,auxiliary,max_workspace_bytes):
    estimate = estimate_overlap_contraction_cost(source,candidate,auxiliary)
    cache_elements = 1+sum(a.shape[1]*b.shape[1]*u.shape[1]
                           for a,b,u in zip(source,candidate,auxiliary))
    workspace = (8*estimate['maximum_intermediate_elements']+2*cache_elements)*source[0].element_size()
    if workspace > max_workspace_bytes:
        raise MemoryError(f'Physical overlap/ALS workspace estimate {workspace} exceeds guard {max_workspace_bytes}')
    return dict(estimate,estimated_workspace_bytes=workspace)


def _mpo_compose(after, before):
    result = []
    for a,b in zip(after,before):
        tensor = torch.einsum('abqm,cdmk->acbdqk',a,b)
        result.append(tensor.reshape(a.shape[0]*b.shape[0],a.shape[1]*b.shape[1],a.shape[2],b.shape[3]))
    return result


def _identity_mpo(dimensions, reference):
    return [torch.eye(q,dtype=reference.dtype,device=reference.device).reshape(1,1,q,q)
            for q in dimensions]


@torch.no_grad()
def _compact_mpo_owned(work, *, max_auxiliary_bond):
    """Consume an exclusively owned core list using exact TT compression.

    Core values are never changed in place. Replacing entries lets old
    temporary cores be released during the sweep, instead of retaining an
    entire uncompact network alongside its compacted replacement.
    """
    for i in range(len(work)-1,0,-1):
        _move_left(work,i)
    removed = 0.
    for i in range(len(work)-1):
        a = work[i]
        l,r,q,k = a.shape
        matrix = a.permute(0,2,3,1).reshape(l*q*k,r)
        u,s,vh = robust_svd(matrix,full_matrices=False)
        threshold = 32*torch.finfo(s.dtype).eps*max(matrix.shape)*s[0]
        rank = max(1,int((s > threshold).sum()))
        if rank > max_auxiliary_bond:
            raise MemoryError(f'Exact auxiliary MPO rank {rank} exceeds guard {max_auxiliary_bond}; '
                              'no approximate isometry truncation was performed')
        removed += float(s[rank:].square().sum())
        work[i] = u[:,:rank].reshape(l,q,k,rank).permute(0,3,1,2).contiguous()
        carry = s[:rank,None]*vh[:rank]
        work[i+1] = torch.einsum('ab,brqk->arqk',carry,work[i+1])
    return work,removed


@torch.no_grad()
def compile_circuit(circuit, *, start=0, stop=None, embedded=True,
                    max_auxiliary_bond=256, max_workspace_bytes=2*1024**3):
    stop = len(circuit.gates) if stop is None else stop
    mpo = (_circuit_base(circuit) if embedded
           else _identity_mpo(circuit.dimensions,circuit.embeddings[0]))
    removed = 0.
    for gate,bond in zip(circuit.gates[start:stop],circuit.bonds[start:stop]):
        mpo,loss = _apply_gate_local(mpo,gate,bond,max_auxiliary_bond=max_auxiliary_bond,
                                    max_workspace_bytes=max_workspace_bytes)
        removed += loss
    return mpo,removed


@torch.no_grad()
def gate_environment(source,candidate,prefix,suffix,gate,bond,*,max_workspace_bytes=2*1024**3,
                     return_diagnostics=False):
    """Contract the two open Kraus sites directly, with no differentiation.

    Outside the pair, compose suffix and prefix locally. Inside the pair,
    leave each gate input/output open. Every contraction has two operands
    and at most cubic spatial-bond cost; no physical RDM is formed.
    """
    maximum, macs = 1, 0

    def contract(equation, first, second):
        nonlocal maximum, macs
        inputs, output = equation.split('->')
        x, y = inputs.split(',')
        dims = dict(zip(x, first.shape))
        dims.update(zip(y, second.shape))
        elements = math.prod(dims[i] for i in output)
        # Include live operands, two open pair halves and vendor temporaries.
        required = 16*(elements+first.numel()+second.numel())*first.element_size()
        if required > max_workspace_bytes:
            raise MemoryError(f'Direct gate-environment workspace {required} bytes exceeds guard '
                              f'{max_workspace_bytes} for {equation}; dimensions={dims}')
        maximum = max(maximum,elements)
        macs += math.prod(dims.values())
        return _binary_contract(equation,first,second)

    def outside(env, a, b, p, s):
        aux = contract('abqx,cdxk->acbdqk',s,p).reshape(
            s.shape[0]*p.shape[0],s.shape[1]*p.shape[1],s.shape[2],p.shape[3])
        tmp = contract('acm,abpq->bpqcm',env,a.conj())
        tmp = contract('bpqcm,mnqk->bpcnk',tmp,aux.conj())
        return contract('bpcnk,cdpk->bdn',tmp,b)

    def open_site(env, a, b, p, s):
        env = env.reshape(a.shape[0],b.shape[0],s.shape[0],p.shape[0])
        tmp = contract('acmn,abpq->bpcmnq',env,a.conj())
        tmp = contract('bpcmnq,mhqu->bpcnhu',tmp,s.conj())
        tmp = contract('bpcnhu,njxk->bpchujxk',tmp,p.conj())
        return contract('bpchujxk,cdpk->bdhjux',tmp,b)

    left = _boundary(source[0])
    for i in range(bond):
        left = outside(left,source[i],candidate[i],prefix[i],suffix[i])
    right = _boundary(source[0])
    for i in range(len(source)-1,bond+1,-1):
        right = outside(right,source[i].transpose(0,1),candidate[i].transpose(0,1),
                        prefix[i].transpose(0,1),suffix[i].transpose(0,1))
    first = open_site(left,source[bond],candidate[bond],prefix[bond],suffix[bond])
    i = bond+1
    second = open_site(right,source[i].transpose(0,1),candidate[i].transpose(0,1),
                       prefix[i].transpose(0,1),suffix[i].transpose(0,1))
    environment = contract('bdhjux,bdhjvy->uvxy',first,second).reshape_as(gate)
    before = float(torch.vdot(environment.reshape(-1),gate.reshape(-1)).real)
    result = (environment,before)
    if return_diagnostics:
        combined = max(p.shape[1]*s.shape[1] for p,s in zip(prefix,suffix))
        return (*result,dict(raw_gate_insertion_auxiliary_bond=combined,
            contracted_gate_insertion_auxiliary_bond=combined,
            gate_environment_method='direct_open_pair',
            contraction_cost=dict(complex_multiply_adds=macs,maximum_intermediate_elements=maximum)))
    return result


@torch.no_grad()
def _advance_mpo(mpo,gate,bond,*,on_left,max_auxiliary_bond,max_workspace_bytes):
    work = mpo if on_left else [a.transpose(2,3) for a in mpo]
    if not on_left and isinstance(mpo,_CanonicalMPO):
        work = _CanonicalMPO(work,mpo.center)
    matrix = gate if on_left else gate.T
    work,_ = _apply_gate_local(work,matrix,bond,max_auxiliary_bond=max_auxiliary_bond,
                              max_workspace_bytes=max_workspace_bytes)
    return work if on_left else _CanonicalMPO([a.transpose(2,3) for a in work],work.center)


@torch.no_grad()
def gate_pass(source,candidate,circuit,*,forward=True,max_auxiliary_bond=256,max_workspace_bytes=2*1024**3,
              fixed_cache=None,return_cache=False):
    events = []
    count = len(circuit.gates)
    options = dict(max_auxiliary_bond=max_auxiliary_bond,max_workspace_bytes=max_workspace_bytes)
    identity = _identity_mpo(circuit.dimensions,circuit.embeddings[0])
    embedding = _circuit_base(circuit)
    fixed = [None]*(count+1) if fixed_cache is None else fixed_cache
    cache_bytes = 0
    cache_storages = {}
    next_cache = [None]*(count+1)
    def account_cache(mpo,description):
        nonlocal cache_bytes
        cache_bytes += _new_storage_bytes(mpo,cache_storages)
        if cache_bytes > max_workspace_bytes:
            raise MemoryError(f'{description} MPO cache exceeds workspace guard')
    def add_cache(index,mpo):
        account_cache(mpo,'Exact prefix/suffix')
        fixed[index] = mpo
    if fixed_cache is not None:
        if len(fixed) != count+1 or any(mpo is None for mpo in fixed):
            raise ValueError('A reusable gate cache requires every circuit boundary')
        for mpo in fixed:
            account_cache(mpo,'Exact prefix/suffix')
    elif forward:
        add_cache(count,identity)
        for j in range(count-1,-1,-1):
            add_cache(j,_advance_mpo(fixed[j+1],circuit.gates[j],circuit.bonds[j],on_left=False,**options))
    else:
        add_cache(0,embedding)
        for j in range(count):
            add_cache(j+1,_advance_mpo(fixed[j],circuit.gates[j],circuit.bonds[j],on_left=True,**options))
    running = embedding if forward else identity
    next_cache[0 if forward else count] = running
    account_cache(running,'Bidirectional auxiliary')
    for j in (range(count) if forward else range(count-1,-1,-1)):
        prefix,suffix = (running,fixed[j+1]) if forward else (fixed[j],running)
        environment,before_overlap,diagnostic = gate_environment(source,candidate,prefix,suffix,
            circuit.gates[j],circuit.bonds[j],max_workspace_bytes=max_workspace_bytes,
            return_diagnostics=True)
        u,_,vh = robust_svd(environment,full_matrices=False)
        proposed = u@vh
        after_overlap = float(torch.vdot(environment.reshape(-1),proposed.reshape(-1)).real)
        if after_overlap < before_overlap-1e-11:
            raise FloatingPointError('Exact gate polar update decreased overlap')
        circuit.gates[j] = proposed
        running = _advance_mpo(running,proposed,circuit.bonds[j],on_left=forward,**options)
        if return_cache:
            account_cache(running,'Bidirectional auxiliary')
            next_cache[j+1 if forward else j] = running
        events.append(dict(block='gate',gate=j,bond=circuit.bonds[j],
            overlap_before=before_overlap,overlap_after=after_overlap,**diagnostic))
    if return_cache:
        auxiliary,removed = (running,0.) if forward else _compact_mpo_owned(
            _mpo_compose(running,embedding),max_auxiliary_bond=max_auxiliary_bond)
        return events,auxiliary,next_cache,removed
    return events


@torch.no_grad()
def candidate_sweep(source,candidate,auxiliary,*,max_workspace_bytes=2*1024**3):
    """Exact canonical one-core ALS; norm environment is the identity."""
    _physical_workspace_guard(source,candidate,auxiliary,max_workspace_bytes)
    work = [a.clone() for a in candidate]
    for i in range(len(work)-1,0,-1):
        _move_left(work,i)
    events = []
    for direction in ('right','left'):
        if direction == 'right':
            fixed = [None]*(len(work)+1)
            fixed[-1] = _boundary(source[0])
            for i in range(len(work)-1,-1,-1):
                fixed[i] = _overlap_right_step(fixed[i+1],source[i],work[i],auxiliary[i])
            running = _boundary(source[0])
            sites = range(len(work))
        else:
            fixed = [_boundary(source[0])]
            for a,b,u in zip(source,work,auxiliary):
                fixed.append(_overlap_step(fixed[-1],a,b,u))
            running = _boundary(source[0])
            sites = range(len(work)-1,-1,-1)
        for i in sites:
            left,right = (running,fixed[i+1]) if direction == 'right' else (fixed[i],running)
            first = torch.einsum('acm,abpq->cmpbq',left,source[i].conj())
            second = torch.einsum('cmpbq,mnqk->cpbnk',first,auxiliary[i].conj())
            rhs = torch.einsum('cpbnk,bdn->cdpk',second,right).conj()
            before = float(work[i].abs().square().sum()-2*torch.vdot(rhs.reshape(-1),work[i].reshape(-1)).real)
            after = -float(rhs.abs().square().sum())
            work[i] = rhs
            events.append(dict(block='candidate',site=i,direction=direction,before=before,after=after))
            if direction == 'right':
                if i < len(work)-1:
                    _move_right(work,i)
                running = _overlap_step(running,source[i],work[i],auxiliary[i])
            else:
                if i > 0:
                    _move_left(work,i)
                running = _overlap_right_step(running,source[i],work[i],auxiliary[i])
    return work,events


def _circuit_from_embeddings(embeddings,dims,depth,seed,gate_noise,*,active_bonds=None):
    selected = list(range(len(dims)-1)) if active_bonds is None else list(active_bonds)
    if len(set(selected)) != len(selected) or any(not isinstance(i,int) or not 0<=i<len(dims)-1 for i in selected):
        raise ValueError('active_bonds must contain unique valid nearest-neighbor bond indices')
    bonds = selected*depth
    reference = embeddings[0]
    generator = torch.Generator(device=reference.device).manual_seed(seed)
    gates = []
    for bond in bonds:
        n = dims[bond]*dims[bond+1]
        matrix = torch.eye(n,dtype=reference.dtype,device=reference.device)
        if gate_noise:
            matrix += gate_noise*torch.randn((n,n),dtype=matrix.dtype,device=matrix.device,generator=generator)/math.sqrt(n)
            q,r = torch.linalg.qr(matrix)
            phase = torch.diagonal(r)
            matrix = q*(phase/phase.abs())
        gates.append(matrix)
    return FullKrausCircuit(embeddings,gates,bonds,dims)


@torch.no_grad()
def single_site_svd_initialization(source,max_spatial,max_kraus,depth,seed,*,active_bonds=None):
    """Canonical single-site Kraus SVD with the matching product alignment.

    Only the seed is projected. The source stays unchanged. Before spatial
    seed truncation, B = Theta (tensor product E_i) in the original Kraus
    bases; retain that norm rather than normalizing away the discarded weight.
    The caller must pad every source Kraus leg to at least max_kraus.
    """
    work = [a.detach().clone() for a in source]
    for i in range(len(work)-1,0,-1):
        _move_left(work,i)
    embeddings = []
    for i,a in enumerate(work):
        matrix = a.reshape(-1,a.shape[-1])
        _,_,vh = robust_svd(matrix,full_matrices=False)
        if vh.shape[0] < max_kraus:
            _,vectors = torch.linalg.eigh(matrix.mH@matrix)
            embedding = vectors.flip(1)[:,:max_kraus]
        else:
            embedding = vh.mH[:,:max_kraus]
        embeddings.append(embedding)
        work[i] = (matrix@embedding).reshape(*a.shape[:-1],max_kraus)
        if i < len(work)-1:
            _move_right(work,i)
    # Restore the spatial cap on the seed, then supply the complete allowed
    # bases for later ALS, including directions with zero initial weight.
    for i in range(len(work)-1,0,-1):
        _move_left(work,i)
    for i in range(len(work)-1):
        a = work[i]
        l,r,d,k = a.shape
        matrix = a.permute(0,2,3,1).reshape(l*d*k,r)
        if min(matrix.shape) > max_spatial:
            u,s,vh = robust_svd(matrix,full_matrices=False)
            basis,carry = u[:,:max_spatial],s[:max_spatial,None]*vh[:max_spatial]
        else:
            basis,carry = torch.linalg.qr(matrix)
        work[i] = basis.reshape(l,d,k,-1).permute(0,3,1,2).contiguous()
        work[i+1] = torch.einsum('ab,brpk->arpk',carry,work[i+1])
    dims = [a.shape[2]*max_kraus for a in work]
    left_caps,right_caps = [1],[1]*(len(work)+1)
    for d in dims:
        left_caps.append(min(max_spatial,left_caps[-1]*d))
    for i in range(len(work)-1,-1,-1):
        right_caps[i] = min(max_spatial,right_caps[i+1]*dims[i])
    bonds = [min(a,b) for a,b in zip(left_caps,right_caps)]
    padded = []
    for i,a in enumerate(work):
        core = a.new_zeros((bonds[i],bonds[i+1],a.shape[2],max_kraus))
        core[:a.shape[0],:a.shape[1]] = a
        padded.append(core)
    center = len(padded)//2
    for i in range(len(padded)-1,center,-1):
        _move_left(padded,i)
    for i in range(center):
        _move_right(padded,i)
    circuit = _circuit_from_embeddings(embeddings,[a.shape[-1] for a in source],
        depth,seed,0.,active_bonds=active_bonds)
    return padded,circuit


def _validate_warm_circuit(warm, fresh):
    """A prior alignment is only reusable in the same Kraus spaces/layout."""
    if warm.base_alignment is not None:
        raise ValueError('An MPI-based circuit requires refine_fixed_target_seed to retain its base alignment')
    if (warm.dimensions != fresh.dimensions or warm.bonds != fresh.bonds
            or len(warm.embeddings) != len(fresh.embeddings)
            or len(warm.gates) != len(fresh.gates)):
        raise ValueError('Initial circuit dimensions and gate layout must match the new target')
    for a,b in zip(warm.embeddings+warm.gates,fresh.embeddings+fresh.gates):
        if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
            raise ValueError('Initial circuit shape, dtype, and device must match the new target')
        identity = torch.eye(a.shape[1],dtype=a.dtype,device=a.device)
        defect = float(torch.linalg.matrix_norm(a.mH@a-identity))
        if not math.isfinite(defect) or defect > 256*torch.finfo(a.real.dtype).eps*max(a.shape):
            raise ValueError('Initial circuit factors must be isometric')

