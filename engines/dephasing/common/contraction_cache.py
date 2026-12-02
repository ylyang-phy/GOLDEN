"""Version-aware exact subtree cache; large idle environments live on host."""
from collections import OrderedDict
import weakref
import torch
import opt_einsum as oe
import math
from compiled_contractions import operations as compiled_operations
from memory_safety import register_cache, device_headroom, ensure_host


class ExactTreeCache:
    def __init__(self,host_bytes=24*2**30,gpu_bytes=8*2**30):
        self.host_limit=host_bytes;self.gpu_limit=gpu_bytes
        self.entries=OrderedDict();self.host=0;self.gpu=0
        self.roots={};self.intern={};self.counter=0;self.hits=0;self.misses=0
        self.device=torch.device('cpu')
        self.plans=OrderedDict();self.plan_stats=dict(builds=0,hits=0)
        register_cache(self)
    def uid(self,key):
        if key not in self.intern:
            self.counter+=1;self.intern[key]=self.counter
        return self.intern[key]
    def leaf(self,t):
        root=t
        while root._base is not None:root=root._base
        k=id(root);record=self.roots.get(k)
        if record is None or record[0]() is not root:
            self.counter+=1;serial=self.counter
            def remove(ref,k=k,serial=serial):
                if self.roots.get(k,(None,None))[1]==serial:self.roots.pop(k,None)
            self.roots[k]=(weakref.ref(root,remove),serial)
        serial=self.roots[k][1]
        key=('leaf',serial,root._version,t.storage_offset(),tuple(t.shape),tuple(t.stride()),t.is_conj(),t.is_neg())
        return (self.uid(key),t)
    def get(self,key):
        if key not in self.entries:self.misses+=1;return None
        self.hits+=1;self.entries.move_to_end(key);return self.entries[key]
    def put(self,key,t,host_allowed=False):
        n=t.numel()*t.element_size()
        if n<256*2**10:return
        on_gpu=(t.is_cuda and n<=32*2**20) or (host_allowed and n<=4*2**30 and self.device.type=='cuda')
        if on_gpu and not t.is_cuda and device_headroom(self.device) < n+4*2**30:on_gpu=False
        if not on_gpu and not host_allowed:return
        limit=self.gpu_limit if on_gpu else self.host_limit
        if n>limit:return
        while (self.gpu if on_gpu else self.host)+n>limit:
            victim=next((k for k,v in self.entries.items() if v.is_cuda==on_gpu),None)
            if victim is None:break
            v=self.entries.pop(victim);size=v.numel()*v.element_size()
            if on_gpu:self.gpu-=size
            else:self.host-=size
        if not on_gpu:ensure_host(n)
        self.entries[key]=t.to(self.device) if on_gpu and not t.is_cuda else t if on_gpu else t.cpu()
        if on_gpu:self.gpu+=n
        else:self.host+=n
    def contract(self,equation,arrays,path,budget,execute,supports=None,center=None):
        device=arrays[0].device
        self.device=device
        # Bound metadata growth without ever reusing a numerical cache key.
        if len(self.intern)>250000:self.intern.clear()
        shapes=tuple(tuple(t.shape) for t in arrays)
        plan_key=(equation,shapes,tuple(tuple(p) for p in path),
                  None if supports is None else tuple(tuple(s) for s in supports),center,arrays[0].element_size())
        if plan_key not in self.plans:
            ops=compiled_operations(equation,shapes,plan_key[2])
            host_masks=set()
            if supports is not None:
                left=[i for i,s in enumerate(supports) if not s or max(s)<center or (min(s)<center and max(s)==center)]
                right=[i for i,s in enumerate(supports) if s and (min(s)>center+1 or (min(s)==center+1 and max(s)>center+1))]
                host_masks={sum(1<<i for i in group) for group in (left,right)}
            # Leaves and internal nodes refer only to operand indices/shapes.
            nodes=[(None,None,1<<i,math.prod(shape)*arrays[0].element_size(),shape,False) for i,shape in enumerate(shapes)]
            active=list(range(len(arrays)))
            for positions,_,eq,_,_ in ops:
                children=tuple(active[i] for i in positions)
                inputs,output=eq.split('->')
                dims={c:n for term,i in zip(inputs.split(','),children) for c,n in zip(term,nodes[i][4])}
                shape=tuple(dims[c] for c in output);mask=0
                for i in children:mask|=nodes[i][2]
                node=(eq,children,mask,math.prod(shape)*arrays[0].element_size(),shape,mask in host_masks)
                for i in sorted(positions,reverse=True):active.pop(i)
                active.append(len(nodes));nodes.append(node)
            assert len(active)==1
            self.plans[plan_key]=(nodes,active[0]);self.plan_stats['builds']+=1
            while len(self.plans)>256:self.plans.popitem(last=False)
        else:
            self.plan_stats['hits']+=1;self.plans.move_to_end(plan_key)
        nodes,root=self.plans[plan_key]
        keys=[self.leaf(t)[0] for t in arrays]
        for eq,children,_,_,_,_ in nodes[len(arrays):]:
            keys.append(self.uid(('node',eq,tuple(keys[i] for i in children))))
        def evaluate(index):
            if index<len(arrays):return arrays[index]
            node=nodes[index];key=keys[index]
            cached=self.get(key)
            if cached is not None:return cached
            values=[]
            for child in node[1]:
                # Avoid holding an unrelated 10-GiB prefix on device while
                # constructing the other half of the chain.
                if (nodes[child][3]>512*2**20 and device.type=='cuda'
                        and device_headroom(device,refresh=True)<nodes[child][3]+12*2**30):
                    for i,t in enumerate(values):
                        if t.is_cuda and t.numel()*t.element_size()>512*2**20:values[i]=t.cpu()
                values.append(evaluate(child))
            result=execute(node[0],values,[tuple(range(len(values)))],budget,device=device)
            self.put(key,result,host_allowed=node[5])
            return result
        return evaluate(root).to(device)
