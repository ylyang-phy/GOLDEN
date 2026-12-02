"""Frozen all-gate derivatives through exactly aligned purifications.

This contracts the same global purification objective as the original MPU
solver, using two purification layers instead of a product of prefix/suffix
MPO bonds. Each derivative is evaluated at the same unchanged circuit.
Temporary purification bonds can grow with circuit depth; explicit rank and
workspace guards reject overflow without approximate truncation. At fixed
temporary-bond growth factor, the spatial work is cubic in D. The present
whole-chain gate environments still give O(m L) work for m gates, and the
cached suffixes use O(m L) cores. No long-chain convergence claim follows.
"""
from __future__ import annotations

import torch

from .fixed_target_isometry_tn import (
    _kraus_right_apply, aligned_pair_environment,
)


@torch.no_grad()
def aligned_global_gate_gradients(source, candidate, circuit, *,
                                  max_alignment_bond=256,
                                  max_auxiliary_bond=256,
                                  max_workspace_bytes=2*1024**3):
    """Return exact frozen-iterate Euclidean gate gradients and resource data.

    ``max_auxiliary_bond`` is accepted for compatibility with the MPO gradient
    backend; this contraction does not build an auxiliary MPO. Only product
    embeddings are supported. Numerical-zero directions may be removed by
    the existing exact local split; nonzero rank above the cap raises.
    ``cache_bytes`` conservatively counts all stored cores even if they share
    storage, plus the running candidate and accumulated gate gradients.
    """
    if min(max_alignment_bond, max_auxiliary_bond, max_workspace_bytes) < 1:
        raise ValueError('Positive rank and workspace caps are required')
    if circuit.base_alignment is not None:
        raise ValueError('Aligned global gradients require product embeddings')
    if not source or len(source) != len(candidate) or len(source) != len(circuit.embeddings):
        raise ValueError('Source, candidate, and embedding lengths must match')
    values = list(source)+list(candidate)+list(circuit.embeddings)+list(circuit.gates)
    if any(x.dtype != torch.complex128 for x in values):
        raise ValueError('complex128 is required')
    if any(x.device != source[0].device for x in values):
        raise ValueError('All tensors must use the same device')
    if len(circuit.gates) != len(circuit.bonds):
        raise ValueError('Gate and bond counts must match')
    for a, b, e in zip(source, candidate, circuit.embeddings):
        if (a.ndim != 4 or b.ndim != 4 or e.ndim != 2 or
                a.shape[2] != b.shape[2] or e.shape != (a.shape[3], b.shape[3])):
            raise ValueError('Incompatible physical or Kraus dimensions')
    for gate, bond in zip(circuit.gates, circuit.bonds):
        if not 0 <= bond < len(source)-1:
            raise ValueError('Gate support must be an adjacent pair')
        size = source[bond].shape[3]*source[bond+1].shape[3]
        if gate.shape != (size, size):
            raise ValueError('Gate shape does not match its Kraus pair')
    maximum_bond = max(max(a.shape[:2]) for a in list(source)+list(candidate))
    if maximum_bond > max_alignment_bond:
        raise MemoryError('Initial purification bond exceeds the alignment rank guard')

    def tensor_bytes(cores):
        return sum(a.numel()*a.element_size() for a in cores)

    source_bytes = tensor_bytes(source)
    expanded_bytes = sum(a.shape[0]*a.shape[1]*a.shape[2]*e.shape[0]*a.element_size()
                         for a, e in zip(candidate, circuit.embeddings))
    if source_bytes+expanded_bytes > max_workspace_bytes:
        raise MemoryError('Aligned global gradient cache exceeds workspace guard')
    running = [torch.einsum('arpk,qk->arpq',a,e.conj())
               for a,e in zip(candidate,circuit.embeddings)]
    count = len(circuit.gates)
    suffixes = [None]*(count+1)
    suffixes[count] = list(source)
    suffix_bytes = source_bytes
    gradient_bytes = 0
    peak_cache_bytes = suffix_bytes+tensor_bytes(running)
    removed_weight = 0.

    def available():
        nonlocal peak_cache_bytes
        occupied = suffix_bytes+tensor_bytes(running)+gradient_bytes
        peak_cache_bytes = max(peak_cache_bytes,occupied)
        remaining = max_workspace_bytes-occupied
        if remaining <= 0:
            raise MemoryError('Aligned global gradient cache exceeds workspace guard')
        return remaining

    def apply(cores, gate, bond):
        nonlocal maximum_bond, removed_weight
        result, removed = _kraus_right_apply(cores,gate,bond,
            max_bond=max_alignment_bond,max_workspace_bytes=available())
        maximum_bond = max(maximum_bond,max(max(a.shape[:2]) for a in result))
        removed_weight += removed
        return result

    # suffixes[j+1] contains all gates strictly after zero-based gate j,
    # applied in reverse order to Theta. suffixes[0] is never needed.
    for j in range(count-1,0,-1):
        suffixes[j] = apply(suffixes[j+1],circuit.gates[j],circuit.bonds[j])
        suffix_bytes += tensor_bytes(suffixes[j])
        available()
    gradients = []
    for j, (gate,bond) in enumerate(zip(circuit.gates,circuit.bonds)):
        environment = aligned_pair_environment(suffixes[j+1],running,bond,
                                               max_workspace_bytes=available())
        gradient = -2*environment
        gradients.append(gradient)
        gradient_bytes += gradient.numel()*gradient.element_size()
        available()
        if j+1 < count:
            # Crucially use the ORIGINAL gate: this is a gradient evaluation,
            # not the greedy gate update used by the historical local sweep.
            running = apply(running,gate.mH,bond)
            available()
    return gradients, dict(cache_bytes=peak_cache_bytes,
        suffix_cache_bytes=suffix_bytes,
        maximum_temporary_spatial_bond=maximum_bond,
        numerical_zero_discarded_weight=removed_weight,
        gradient_backend='aligned',frozen_circuit=True,
        gate_environments=count,lossy_truncation=False)
