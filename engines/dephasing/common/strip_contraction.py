"""Exact spatial-strip contraction paths for sequential auxiliary circuits."""
from collections import Counter
import opt_einsum as oe


def path_for(indices,shapes,output,supports,L,center):
    # Contract towards the two-site hole rather than carrying its open legs
    # along the rest of the chain. Two sequential rows remain explicit.
    active=[dict(ix=list(ix),shape=tuple(s),sites=set(sites))
            for ix,s,sites in zip(indices,shapes,supports)]
    final=set(output);path=[]
    dims={i:n for ix,s in zip(indices,shapes) for i,n in zip(ix,s)}
    def merge(group):
        if len(group)<2:return
        chosen=[active[i] for i in group]
        rest=set(i for j,n in enumerate(active) if j not in group for i in n['ix'])|final
        seen=list(dict.fromkeys(i for n in chosen for i in n['ix']))
        out=[i for i in seen if i in rest]
        eq=','.join(''.join(oe.get_symbol(i) for i in n['ix']) for n in chosen)
        eq+='->'+''.join(oe.get_symbol(i) for i in out)
        local,_=oe.contract_path(eq,*[n['shape'] for n in chosen],shapes=True,optimize='auto-hq')
        local_ids=list(group)
        for ids in local:
            global_ids=tuple(local_ids[i] for i in ids)
            global_ids=tuple(sorted(global_ids,reverse=True))
            selected=[active[i] for i in global_ids]
            other=set(i for j,n in enumerate(active) if j not in global_ids for i in n['ix'])|final
            ix=list(dict.fromkeys(i for n in selected for i in n['ix'] if i in other))
            node=dict(ix=ix,shape=tuple(dims[i] for i in ix),sites=set().union(*(n['sites'] for n in selected)))
            path.append(global_ids)
            for i in global_ids:active.pop(i)
            # Global operand indices shift after every binary merge.
            local_ids=[j-sum(i<j for i in global_ids) for k,j in enumerate(local_ids) if k not in ids]
            active.append(node);local_ids.append(len(active)-1)
    for i in range(center):
        merge([j for j,n in enumerate(active) if not n['sites'] or max(n['sites'])<=i
               or (min(n['sites'])<=i and max(n['sites'])==i+1)])
    for i in range(L-1,center+1,-1):
        merge([j for j,n in enumerate(active) if not n['sites'] or min(n['sites'])>=i
               or (max(n['sites'])>=i and min(n['sites'])==i-1)])
    merge(list(range(len(active))))
    return path
