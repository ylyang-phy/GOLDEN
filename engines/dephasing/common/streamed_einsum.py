"""Exact tiled einsum with large intermediates kept in host memory.

No tensor rank is truncated. Output-index blocks are disjoint; contracted-index
blocks are summed. The original operands are read-only. A fixed small device
working set avoids allocating a full 5--10 GiB output or contiguous copy.
"""
import math
import torch
import opt_einsum as oe
from memory_safety import ensure_host, working_budget, device_headroom
from compiled_contractions import operations as compiled_operations, execute as execute_compiled

STATS=dict(direct_calls=0,tiled_calls=0,maximum_planned_device_bytes=0)


@torch.no_grad()
def contract(equation,arrays,path,workspace_bytes,device=None,*,tile_bytes=2*2**30):
    device=arrays[0].device if device is None else torch.device(device)
    if device.type!='cuda' and tile_bytes is None:
        return oe.contract(equation,*arrays,optimize=path,backend='torch')
    limit=working_budget(device,min(int(workspace_bytes),int(tile_bytes)))
    operations=compiled_operations(equation,tuple(tuple(a.shape) for a in arrays),tuple(tuple(x) for x in path))
    operands=list(arrays)
    def size(t):return t.numel()*t.element_size()

    def block(eq,values):
        nonlocal limit
        terms,output=eq.split('->');terms=terms.split(',')
        dimensions={c:n for term,t in zip(terms,values) for c,n in zip(term,t.shape)}
        shape=tuple(dimensions[c] for c in output)
        nout=math.prod(shape)*values[0].element_size()
        # Account for operand copies, backend contiguous buffers, and output.
        estimated=3*sum(size(t) for t in values)+2*nout
        if device.type=='cuda' and estimated>64*2**20:
            limit=min(limit,int(device_headroom(device,refresh=True)//2))
        if estimated<=limit:
            STATS['direct_calls']+=1
            STATS['maximum_planned_device_bytes']=max(STATS['maximum_planned_device_bytes'],estimated)
            on_device=[t.to(device) for t in values]
            return execute_compiled(eq,on_device)
        choices=[c for c,n in dimensions.items() if n>1]
        if not choices:raise MemoryError('Irreducible einsum exceeds tile workspace')
        # Prefer indices that reduce the largest input/output storage together.
        def benefit(c):
            return 3*sum(size(t) for term,t in zip(terms,values) if c in term)+(2*nout if c in output else 0)
        label=max(choices,key=benefit);n=dimensions[label]
        affected=benefit(label);unaffected=estimated-affected
        chunk=max(1,min(n-1,int(n*max(0,limit-unaffected)/max(1,affected)*.8)))
        STATS['tiled_calls']+=1
        # Keep a large output on device when both it and bounded work buffers
        # fit. Host storage is a fallback, not a mandatory extra round trip.
        on_device=(device.type!='cuda' or nout<=limit//4
                   or device_headroom(device)>=nout+2*limit)
        out_device=device if on_device else torch.device('cpu')
        if out_device.type=='cpu':ensure_host(nout)
        out=torch.empty(shape,dtype=values[0].dtype,device=out_device)
        summed=label not in output
        if summed:out.zero_()
        for start in range(0,n,chunk):
            count=min(chunk,n-start);pieces=[]
            for term,t in zip(terms,values):
                for axis,c in enumerate(term):
                    if c==label:t=t.narrow(axis,start,count)
                pieces.append(t)
            result=block(eq,pieces)
            if summed:out.add_(result.to(out_device))
            else:out.narrow(output.index(label),start,count).copy_(result)
            del result,pieces
        return out

    for positions,_,eq,_,_ in operations:
        selected=[operands[i] for i in positions]
        result=block(eq,selected)
        for i in sorted(positions,reverse=True):operands.pop(i)
        operands.append(result)
        del selected,result
    assert len(operands)==1
    return operands[0]
