"""Fixed-target purification fitting with full two-site Kraus-unitary gates.

Only individual LPDO cores and adjacent Kraus gates are optimization variables.
The original target is never truncated. The default contractions use a
three-layer source/candidate/isometry network, never a physical RDM or dense
purification. At fixed auxiliary MPO bond chi, overlap contractions are
O(D**3 chi d(Q+K) + D**2 chi**2 d Q K), with O(D**2 chi) environments.

Circuit compilation keeps every singular value above numerical roundoff;
there is no tunable auxiliary truncation.  Exceeding the auxiliary rank or
workspace guard raises an error. General full gates can make chi grow very
quickly with circuit depth, so this is a feasibility prototype rather than a
claim of cheap deep-circuit contraction. Prefix/suffix MPOs are reused across
alternating passes, and each gate application refactors only its active pair.
Gate environments contract two open Kraus sites explicitly, without autograd.
They still traverse the physical chain per gate (extra chain-length overhead)
and depend on the product of the prefix/suffix auxiliary bonds. An optional
aligned-purification gate pass instead contracts two layers after applying
Kraus gates exactly to temporary copies. It can grow their spatial bonds;
an independent rank guard refuses lossy compression of those copies.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache
import torch

from .uhlmann_tn import (_overlap_step, _overlap_right_step, _norm_step,
                        estimate_overlap_contraction_cost)
from .local_trace_fit import _initial_candidate, _move_left, _move_right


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
        gate_u,gate_s,gate_vh = torch.linalg.svd(matrix,full_matrices=False)
        root_s = gate_s.sqrt()
        gate_left = (gate_u*root_s).reshape(q,q,gate_columns)
        gate_right = (root_s[:,None]*gate_vh).reshape(gate_columns,s,s)
        first = _binary_contract('amqk,uqt->aukmt',a,gate_left).reshape(rows,factor_columns)
        second = _binary_contract('tvs,mbsh->mtbvh',gate_right,b).reshape(factor_columns,columns)
        left_basis,left_carry = torch.linalg.qr(first,mode='reduced')
        right_basis,right_carry = torch.linalg.qr(second.mH,mode='reduced')
        small = left_carry@right_carry.mH
        u,singular,vh = torch.linalg.svd(small,full_matrices=False)
    else:
        if 16*rows*columns*a.element_size() > max_workspace_bytes:
            raise MemoryError('Local auxiliary gate workspace exceeds guard')
        pair = _binary_contract('amqk,mbsh->abqskh',a,b)
        pair = _binary_contract('uvqs,abqskh->aukbvh',gate.reshape(q,s,q,s),pair)
        matrix = pair.reshape(rows,columns)
        u,singular,vh = torch.linalg.svd(matrix,full_matrices=False)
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


def _linear_gate_application(mpo, gate, bond):
    """Apply gate without SVD, exactly linear in gate for differentiation."""
    q,r = mpo[bond].shape[2],mpo[bond+1].shape[2]
    # Fixed operator basis on the left; gate entries live only on the right.
    left = torch.eye(q*q,dtype=gate.dtype,device=gate.device).reshape(q*q,q,q)
    right = gate.reshape(q,r,q,r).permute(0,2,1,3).reshape(q*q,r,r)
    a,b = mpo[bond:bond+2]
    first = torch.einsum('hxy,abyj->abhxj',left,a)
    second = torch.einsum('hxy,bcyj->bhcxj',right,b)
    out = list(mpo)
    out[bond] = first.reshape(a.shape[0],a.shape[1]*q*q,q,a.shape[3])
    out[bond+1] = second.reshape(b.shape[0]*q*q,b.shape[1],r,b.shape[3])
    return out


@torch.no_grad()
def _compact_mpo(mpo, *, max_auxiliary_bond):
    """Compact an MPO without modifying its input list or tensor storage.

    All gauge moves and SVD splits replace list entries with new tensors;
    copying the list is sufficient to preserve the caller's network.
    """
    return _compact_mpo_owned(list(mpo),max_auxiliary_bond=max_auxiliary_bond)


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
        u,s,vh = torch.linalg.svd(matrix,full_matrices=False)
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


def _joined_gate_mpo(prefix, suffix, gate, bond, *, max_workspace_bytes):
    a,b = prefix[bond:bond+2]
    multiplier = int(a.shape[2])**2
    total = 0
    for i,(x,y) in enumerate(zip(prefix,suffix)):
        factor = multiplier if i in (bond,bond+1) else 1
        total += factor*x.shape[0]*x.shape[1]*y.shape[0]*y.shape[1]*y.shape[2]*x.shape[3]
    if 16*total*a.element_size() > max_workspace_bytes:
        raise MemoryError('Exact gate-insertion MPO workspace exceeds guard')
    return _mpo_compose(suffix,_linear_gate_application(prefix,gate,bond))


def _canonical_auxiliary_toward(mpo, center):
    """Factor only fixed cores; preserve the active gate's linear graph."""
    work = list(mpo)
    for i in range(center):
        a = work[i]
        l,r,q,k = a.shape
        with torch.no_grad():
            basis,carry = torch.linalg.qr(a.permute(0,2,3,1).reshape(l*q*k,r))
            work[i] = basis.reshape(l,q,k,-1).permute(0,3,1,2).contiguous()
        work[i+1] = torch.einsum('ab,brqk->arqk',carry,work[i+1])
    for i in range(len(work)-1,center,-1):
        a = work[i]
        l,r,q,k = a.shape
        with torch.no_grad():
            basis,carry = torch.linalg.qr(a.reshape(l,-1).mH)
            work[i] = basis.mH.reshape(-1,r,q,k).contiguous()
        work[i-1] = torch.einsum('lrqk,ra->laqk',work[i-1],carry.mH)
    return work


@torch.enable_grad()
def _autograd_gate_environment(source,candidate,prefix,suffix,gate,bond,*,max_workspace_bytes=2*1024**3,
                              return_diagnostics=False):
    variable = gate.detach().clone().requires_grad_()
    auxiliary = _joined_gate_mpo(prefix,suffix,variable,bond,max_workspace_bytes=max_workspace_bytes)
    raw_bond = max(a.shape[1] for a in auxiliary)
    auxiliary = _canonical_auxiliary_toward(auxiliary,bond+1)
    estimate = estimate_overlap_contraction_cost(source,candidate,auxiliary)
    # Reverse differentiation retains site intermediates; this guard is
    # deliberately conservative and uses the actual composite auxiliary bond.
    if 16*len(source)*estimate['maximum_intermediate_elements']*source[0].element_size() > max_workspace_bytes:
        raise MemoryError('Gate-environment differentiation workspace exceeds guard')
    value = overlap(source,candidate,auxiliary).real
    gradient, = torch.autograd.grad(value,variable)
    result = (gradient.detach(),float(value.detach()))
    if return_diagnostics:
        return (*result,dict(raw_gate_insertion_auxiliary_bond=raw_bond,
            contracted_gate_insertion_auxiliary_bond=max(a.shape[1] for a in auxiliary),
            contraction_cost=estimate))
    return result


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
        u,_,vh = torch.linalg.svd(environment,full_matrices=False)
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
def _kraus_right_apply(cores,gate,bond,*,max_bond,max_workspace_bytes):
    """Exact right action on Kraus columns, using only a two-core split.

    Unlike circuit-MPO contraction, this can grow purification spatial bonds.
    The rank guard refuses approximation; only numerical-zero values vanish.
    """
    transposed = [a.transpose(2,3) for a in cores]
    result,removed = _apply_gate_local(transposed,gate.T,bond,
        max_auxiliary_bond=max_bond,max_workspace_bytes=max_workspace_bytes)
    return [a.transpose(2,3) for a in result],removed


@torch.no_grad()
def aligned_pair_environment(source,candidate,bond,*,max_workspace_bytes):
    """Two-layer overlap with just the adjacent Kraus inputs left open."""
    def left_step(env,a,b):
        partial = torch.einsum('ac,abpq->bcpq',env,a.conj())
        return torch.einsum('bcpq,cdpq->bd',partial,b)
    left = source[0].new_ones((1,1))
    for i in range(bond):
        left = left_step(left,source[i],candidate[i])
    right = source[0].new_ones((1,1))
    for i in range(len(source)-1,bond+1,-1):
        right = left_step(right,source[i].transpose(0,1),candidate[i].transpose(0,1))
    a,b = source[bond:bond+2]
    c,d = candidate[bond:bond+2]
    pair_entries = (max(a.shape[0],c.shape[0])*max(b.shape[1],d.shape[1])
                    *a.shape[2]*b.shape[2]*max(a.shape[3]*b.shape[3],c.shape[3]*d.shape[3]))
    if 32*pair_entries*a.element_size()>max_workspace_bytes:
        raise MemoryError('Aligned-purification pair workspace exceeds guard')
    original = torch.einsum('ampu,mrqv->arpquv',a,b)
    fitted = torch.einsum('cnpx,nsqy->cspqxy',c,d)
    weighted = torch.einsum('ac,arpquv->crpquv',left,original.conj())
    weighted = torch.einsum('crpquv,rs->cspquv',weighted,right)
    return torch.einsum('cspquv,cspqxy->uvxy',weighted,fitted).reshape(
        a.shape[3]*b.shape[3],c.shape[3]*d.shape[3])


@torch.no_grad()
def aligned_purification_gate_pass(source,candidate,circuit,*,forward=True,
        max_alignment_bond=256,max_auxiliary_bond=256,max_workspace_bytes=2*1024**3):
    """Same gate polar updates with exact temporary purification alignment.

    For U = S G P E, the environment is (Theta S)^dagger (B E^dagger P^dagger),
    traced on all Kraus sites except the active pair. Temporary spatial bonds
    may grow substantially on longer chains; no lossy truncation is allowed.
    """
    count = len(circuit.gates)
    base_removed = 0.
    if circuit.base_alignment is None:
        expanded = [torch.einsum('arpk,qk->arpq',a,e.conj())
                    for a,e in zip(candidate,circuit.embeddings)]
    else:
        expanded = []
        for a,w in zip(candidate,circuit.base_alignment):
            entries = a.shape[0]*w.shape[0]*a.shape[1]*w.shape[1]*a.shape[2]*w.shape[2]
            if 32*entries*a.element_size()>max_workspace_bytes:
                raise MemoryError('Fixed-MPI purification expansion exceeds workspace guard')
            expanded.append(torch.einsum('abpk,cdqk->acbdpq',a,w.conj()).reshape(
                a.shape[0]*w.shape[0],a.shape[1]*w.shape[1],a.shape[2],w.shape[2]))
        expanded,base_removed = _compact_mpo(expanded,max_auxiliary_bond=max_alignment_bond)
    fixed = [None]*(count+1)
    removed,cache_bytes,maximum_bond = base_removed,0,max(a.shape[1] for a in expanded)
    def record(cores):
        nonlocal cache_bytes,maximum_bond
        cache_bytes += sum(a.numel()*a.element_size() for a in cores)
        maximum_bond = max(maximum_bond,max(a.shape[1] for a in cores))
        if cache_bytes>max_workspace_bytes:
            raise MemoryError('Aligned-purification cache exceeds workspace guard')
        return cores
    def apply(cores,gate,bond):
        nonlocal removed,maximum_bond
        out,loss = _kraus_right_apply(cores,gate,bond,max_bond=max_alignment_bond,
                                     max_workspace_bytes=max_workspace_bytes)
        removed += loss
        maximum_bond = max(maximum_bond,max(a.shape[1] for a in out))
        return out
    if forward:
        fixed[count] = record([a.clone() for a in source])
        for j in range(count-1,-1,-1):
            fixed[j] = record(apply(fixed[j+1],circuit.gates[j],circuit.bonds[j]))
        running = expanded
    else:
        fixed[0] = record(expanded)
        for j in range(count):
            fixed[j+1] = record(apply(fixed[j],circuit.gates[j].mH,circuit.bonds[j]))
        running = [a.clone() for a in source]
    events = []
    for j in (range(count) if forward else range(count-1,-1,-1)):
        a,b = (fixed[j+1],running) if forward else (running,fixed[j])
        environment = aligned_pair_environment(a,b,circuit.bonds[j],max_workspace_bytes=max_workspace_bytes)
        before = float(torch.vdot(environment.reshape(-1),circuit.gates[j].reshape(-1)).real)
        u,_,vh = torch.linalg.svd(environment,full_matrices=False)
        proposed = u@vh
        after = float(torch.vdot(environment.reshape(-1),proposed.reshape(-1)).real)
        if after<before-1e-11:
            raise FloatingPointError('Aligned-purification polar update decreased overlap')
        circuit.gates[j] = proposed
        running = apply(running,proposed.mH if forward else proposed,circuit.bonds[j])
        events.append(dict(block='gate',gate=j,bond=circuit.bonds[j],overlap_before=before,
            overlap_after=after,gate_environment_method='aligned_purifications',
            maximum_temporary_spatial_bond=maximum_bond,
            raw_gate_insertion_auxiliary_bond=0,contracted_gate_insertion_auxiliary_bond=0))
    auxiliary,loss = compile_circuit(circuit,max_auxiliary_bond=max_auxiliary_bond,
                                     max_workspace_bytes=max_workspace_bytes)
    return events,auxiliary,removed+loss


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


@torch.no_grad()
def initialize_circuit(source, max_kraus, depth, seed, gate_noise, *, active_bonds=None):
    work = [a.clone() for a in source]
    for i in range(len(work)-1,0,-1):
        _move_left(work,i)
    embeddings = []
    for i,a in enumerate(work):
        _,_,vh = torch.linalg.svd(a.reshape(-1,a.shape[-1]),full_matrices=False)
        if vh.shape[0] < max_kraus:
            # Complete an orthonormal basis of the local Kraus covariance.
            _,v = torch.linalg.eigh(a.reshape(-1,a.shape[-1]).mH@a.reshape(-1,a.shape[-1]))
            e = v.flip(1)[:,:max_kraus]
        else:
            e = vh.mH[:,:max_kraus]
        embeddings.append(e)
        if i < len(work)-1:
            _move_right(work,i)
    dims = [a.shape[-1] for a in source]
    return _circuit_from_embeddings(embeddings,dims,depth,seed,gate_noise,active_bonds=active_bonds)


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
        _,_,vh = torch.linalg.svd(matrix,full_matrices=False)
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
            u,s,vh = torch.linalg.svd(matrix,full_matrices=False)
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


@torch.no_grad()
def fit_fixed_target_isometry_tn(source,*,max_spatial,max_kraus=2,sweeps=100,
        circuit_depth=3,tolerance=1e-10,seed=2718,gate_noise=.05,initial=None,
        max_auxiliary_bond=256,max_workspace_bytes=2*1024**3,active_bonds=None,
        initial_circuit=None,initial_guess='legacy',gate_environment_method='direct',
        max_alignment_bond=256):
    """Alternating global-target fit with one-core and two-Kraus-site updates.

    ``active_bonds`` restricts Kraus-circuit gates, not the physical objective
    or candidate sweep. For example [0,1] entangles only a three-site Kraus
    patch via successive two-site gates; every candidate update still uses
    the full original target and full-chain overlap environment. Disjoint
    patches of at most three sites bound auxiliary ranks independently of
    circuit depth; they also restrict the variational alignment ansatz.

    ``initial_circuit`` supplies a prior alignment in the same Kraus spaces.
    Three candidates (fresh, prior, prior gates with fresh embeddings) each
    receive one canonical candidate sweep against the new fixed target. The
    smallest actual global residual selects the initialization. The supplied
    circuit is validated and never mutated. These extra candidate passes are
    reported separately; the main sweep and tolerance are unchanged.

    ``initial_guess='single_site_svd'`` constructs the candidate and product
    alignment from the same sequential Kraus SVDs, retaining the projection
    norm and starting all gates at identity. This option ignores gate_noise
    and cannot be combined with an explicit ``initial`` candidate.

    ``gate_environment_method='aligned_purifications'`` uses the same polar
    updates after exact Kraus-gate application to temporary purifications.
    This trades auxiliary-MPO products for temporary spatial-bond growth,
    guarded by ``max_alignment_bond``. It never truncates the fixed target.
    """
    started = time.perf_counter()
    if min(max_spatial,max_kraus,circuit_depth,max_auxiliary_bond,max_workspace_bytes)<1 or sweeps<0:
        raise ValueError('Positive caps/depth and nonnegative sweep count required')
    if initial_guess not in ('legacy','single_site_svd'):
        raise ValueError('initial_guess must be legacy or single_site_svd')
    if gate_environment_method not in ('direct','aligned_purifications') or max_alignment_bond<1:
        raise ValueError('Valid gate environment method and positive alignment cap required')
    if initial is not None and initial_guess == 'single_site_svd':
        raise ValueError('An explicit candidate and single_site_svd initialization are mutually exclusive')
    target = [torch.nn.functional.pad(a.detach().clone(),(0,max(0,max_kraus-a.shape[-1]))) for a in source]
    target_norm = float(norm_squared(target))
    if initial_guess == 'single_site_svd':
        candidate,circuit = single_site_svd_initialization(target,max_spatial,max_kraus,
            circuit_depth,seed,active_bonds=active_bonds)
    else:
        candidate,_ = _initial_candidate(target if initial is None else initial,max_spatial,max_kraus,seed,0.)
        candidate[0] *= math.sqrt(target_norm)
        circuit = initialize_circuit(target,max_kraus,circuit_depth,seed,gate_noise,
                                     active_bonds=active_bonds)
    auxiliary,removed = compile_circuit(circuit,max_auxiliary_bond=max_auxiliary_bond,
                                        max_workspace_bytes=max_workspace_bytes)
    _physical_workspace_guard(target,candidate,auxiliary,max_workspace_bytes)
    initialization = 'single_site_svd' if initial_guess == 'single_site_svd' else 'fresh'
    initialization_costs = {}
    if initial_circuit is not None:
        _validate_warm_circuit(initial_circuit,circuit)
        initialization = 'fresh_aligned'
        fresh_candidate,_ = candidate_sweep(target,candidate,auxiliary,max_workspace_bytes=max_workspace_bytes)
        best_cost = cost(target,fresh_candidate,auxiliary)
        initialization_costs['fresh_aligned'] = best_cost
        best = (fresh_candidate,circuit,auxiliary)
        for name,embeddings in (('warm',initial_circuit.embeddings),('warm_gates',circuit.embeddings)):
            warm = FullKrausCircuit([a.detach().clone() for a in embeddings],
                [a.detach().clone() for a in initial_circuit.gates],list(circuit.bonds),list(circuit.dimensions))
            warm_auxiliary,_ = compile_circuit(warm,max_auxiliary_bond=max_auxiliary_bond,
                                              max_workspace_bytes=max_workspace_bytes)
            warm_candidate,_ = candidate_sweep(target,candidate,warm_auxiliary,max_workspace_bytes=max_workspace_bytes)
            warm_cost = cost(target,warm_candidate,warm_auxiliary)
            initialization_costs[name] = warm_cost
            if warm_cost < best_cost:
                best_cost,initialization = warm_cost,name
                best = (warm_candidate,warm,warm_auxiliary)
        candidate,circuit,auxiliary = best
    history = [cost(target,candidate,auxiliary)]
    records = []
    gate_cache = None
    maximum_auxiliary = max(a.shape[1] for a in auxiliary)
    for sweep in range(sweeps):
        if history[-1] <= tolerance*target_norm:
            break
        if gate_environment_method=='direct':
            events,auxiliary,gate_cache,loss = gate_pass(target,candidate,circuit,forward=sweep%2==0,
                max_auxiliary_bond=max_auxiliary_bond,max_workspace_bytes=max_workspace_bytes,
                fixed_cache=gate_cache,return_cache=True)
        else:
            events,auxiliary,loss = aligned_purification_gate_pass(target,candidate,circuit,
                forward=sweep%2==0,max_alignment_bond=max_alignment_bond,
                max_auxiliary_bond=max_auxiliary_bond,max_workspace_bytes=max_workspace_bytes)
        removed += loss
        maximum_auxiliary = max(maximum_auxiliary,max(a.shape[1] for a in auxiliary))
        candidate,updates = candidate_sweep(target,candidate,auxiliary,max_workspace_bytes=max_workspace_bytes)
        records.extend(dict(event,sweep=sweep+1) for event in events+updates)
        history.append(cost(target,candidate,auxiliary))
        if history[-1] > history[-2]+1e-10*target_norm:
            raise FloatingPointError('Fixed-target TN alternating sweep increased objective')
    candidate_norm = float(norm_squared(candidate))
    raw_overlap = float(overlap(target,candidate,auxiliary).real)
    dimensions = [a.shape[2]*a.shape[3] for a in candidate]
    complete_capacity = (len(history)>1 or initial_circuit is not None or initial_guess == 'single_site_svd') and all(candidate[i].shape[1] >= min(math.prod(dimensions[:i+1]),math.prod(dimensions[i+1:]))
                                              for i in range(len(candidate)-1))
    candidate[0] /= math.sqrt(candidate_norm)
    normalized_residual = max(0.,2-2*float(overlap(target,candidate,auxiliary).real)/math.sqrt(target_norm))
    estimate = _physical_workspace_guard(target,candidate,auxiliary,max_workspace_bytes)
    return candidate,circuit,dict(method='fixed_target_full_gate_isometry_tn',
        fixed_target=True,target_truncated=False,dense_contractions=False,
        active_bonds=list(dict.fromkeys(circuit.bonds)),circuit_depth=circuit_depth,
        initial_guess=initial_guess,
        gate_environment_method=gate_environment_method,
        maximum_temporary_spatial_bond=max((e.get('maximum_temporary_spatial_bond',0) for e in records),default=0),
        initialization=initialization,initialization_costs=initialization_costs,
        initialization_candidate_sweeps=len(initialization_costs),
        candidate_update_sites=1,isometry_update_sites=2,physical_rdm_windows=0,
        sweeps_completed=len(history)-1,converged=history[-1]<=tolerance*target_norm,
        target_norm_squared=target_norm,initial_cost=history[0],final_cost=history[-1],
        normalized_residual_cost=normalized_residual,
        trace_distance_upper_bound=math.sqrt(normalized_residual),
        bound_caveat='Exact-arithmetic bound; numerical-zero auxiliary compilation and floating-point roundoff are not included',
        exact_projection_by_complete_candidate_capacity=complete_capacity,
        projection_retained_fraction=candidate_norm/target_norm,
        projection_norm_overlap_mismatch=abs(candidate_norm-raw_overlap)/target_norm,
        positive_projection_trace_distance_bound=max(0.,1-candidate_norm/target_norm) if complete_capacity else None,
        cost_history=history,blocks=records,maximum_auxiliary_bond=maximum_auxiliary,
        maximum_raw_gate_auxiliary_bond=max((e['raw_gate_insertion_auxiliary_bond'] for e in records if e['block']=='gate'),default=maximum_auxiliary),
        maximum_contracted_gate_auxiliary_bond=max((e['contracted_gate_insertion_auxiliary_bond'] for e in records if e['block']=='gate'),default=maximum_auxiliary),
        numerical_zero_removed_weight=removed,overlap_cost=estimate,
        runtime_seconds=time.perf_counter()-started)
