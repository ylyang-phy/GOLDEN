"""Linear-length environment caching for the existing one-period polar pass.

This adapter preserves the gate ordering and exact gate environments. It is
opt-in and falls back to the original implementation for other circuit layouts.
"""
import torch
from lpdo_sim._kernels.fixed_target_isometry_tn import gate_pass as original_gate_pass
from .causal_brickwall import compile_unitary,gate_row_sweep,_compose_site


@torch.no_grad()
def gate_pass(source,candidate,circuit,*,forward=True,max_auxiliary_bond=256,
              max_workspace_bytes=2*1024**3,fixed_cache=None,return_cache=False,
              absorb_embeddings=False):
    length=len(source)
    expected=list(range(0,length-1,2))+list(range(1,length-1,2))
    if list(circuit.bonds)!=expected or circuit.base_alignment is not None:
        return original_gate_pass(source,candidate,circuit,forward=forward,
            max_auxiliary_bond=max_auxiliary_bond,max_workspace_bytes=max_workspace_bytes,
            fixed_cache=fixed_cache,return_cache=return_cache)
    split=len(range(0,length-1,2))
    first=[e.reshape(1,1,*e.shape) for e in circuit.embeddings]
    unitary=compile_unitary(circuit.dimensions,source[0],
                           [circuit.gates[:split],circuit.gates[split:]],
                           right_embeddings=circuit.embeddings if absorb_embeddings else None)
    events=[]
    for row in ((0,1) if forward else (1,0)):
        values=gate_row_sweep(source,candidate,first,unitary,row,forward=forward,
                             max_workspace_bytes=max_workspace_bytes)
        events.extend(dict(event,block='gate',cached_physical_environments=True) for event in values)
    circuit.gates=unitary['gates'][0]+unitary['gates'][1]
    auxiliary=(unitary['mpo'] if absorb_embeddings else
               [_compose_site(v,e) for v,e in zip(unitary['mpo'],first)])
    if max(a.shape[1] for a in auxiliary)>max_auxiliary_bond:
        raise MemoryError('Exact cached brickwall exceeds the auxiliary bond cap')
    # Rebuilding two row environments is linear in L, unlike the older cache
    # of partial full-chain auxiliary MPOs. No singular values are removed.
    if return_cache:return events,auxiliary,None,0.
    return events
