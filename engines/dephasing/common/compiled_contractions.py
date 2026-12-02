"""Shape-only contraction plans; same opt_einsum order, direct torch kernels.

The bounded caches contain only strings, shapes and integer axes, never tensors.
Compilation is independent of device, strides, values and conjugate views.
"""
from functools import lru_cache
import opt_einsum as oe
from opt_einsum.parser import convert_to_valid_einsum_chars
import torch


@lru_cache(maxsize=2048)
def operations(equation, shapes, path):
    expression=oe.contract_expression(equation,*shapes,optimize=path)
    return tuple(expression.contraction_list)


@lru_cache(maxsize=8192)
def kernel(equation, shapes):
    # Preserve precisely the original binary greedy contraction and axis order.
    ops=operations(equation,shapes,'greedy')
    plan=[]
    for positions,removed,eq,_,blas in ops:
        if blas and 'EINSUM' not in blas:
            terms,out=eq.split('->');left,right=terms.split(',')
            axes=tuple(zip(*sorted((left.index(c),right.index(c)) for c in removed))) if removed else ((),())
            current=''.join(c for c in left+right if c not in removed)
            perm=tuple(current.index(c) for c in out) if current!=out else None
            plan.append((tuple(positions),'dot',axes,perm))
        else:
            plan.append((tuple(positions),'einsum',convert_to_valid_einsum_chars(eq),None))
    return tuple(plan)


def execute(equation, arrays):
    plan=kernel(equation,tuple(tuple(a.shape) for a in arrays))
    tensors=list(arrays)
    for positions,kind,axes,perm in plan:
        selected=[tensors.pop(i) for i in positions]
        if kind=='dot':
            result=torch.tensordot(selected[0],selected[1],dims=axes)
            if perm is not None:result=result.permute(perm)
        else:
            result=torch.einsum(axes,selected)
        tensors.append(result)
    assert len(tensors)==1
    return tensors[0]
