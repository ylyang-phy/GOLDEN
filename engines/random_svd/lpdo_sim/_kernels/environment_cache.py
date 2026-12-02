"""Numerical kernels selected from the validated LPDO implementation."""

from __future__ import annotations

GPU_CACHE_LIMIT=8*2**30


class EnvironmentCache:
    """A list with CPU storage and at most one cached device tensor."""
    def __init__(self,values,reference,offload=False):
        self.values=[];self.device=reference.device;self.offload=offload
        self.last_index=None;self.last_value=None
        for value in values:self.append(value)

    def __len__(self):return len(self.values)

    def __getitem__(self,index):
        index=index%len(self.values)
        if self.last_index==index:return self.last_value
        value=self.values[index]
        if value is not None and self.offload:value=value.to(self.device)
        self.last_index=index;self.last_value=value
        return value

    def __setitem__(self,index,value):
        index=index%len(self.values)
        self.values[index]=value.to('cpu') if value is not None and self.offload else value
        self.last_index=index;self.last_value=value

    def append(self,value):
        self.values.append(None);self[len(self.values)-1]=value


def storage_plan(source,candidate,first,second,profile=None):
    sizes=[1]+[a.shape[1]*(b.shape[1] if profile is None else profile[i+1])*u.shape[1]*v.shape[1]
               for i,(a,b,u,v) in enumerate(zip(source,candidate,first,second))]
    element=source[0].element_size();full=sum(sizes)*element;maximum=max(sizes)*element
    offload=source[0].device.type in ('cuda','meta') and full>GPU_CACHE_LIMIT
    return dict(full_cache_bytes=full,maximum_environment_bytes=maximum,
                cache_offloaded=offload,host_cache_bytes=full if offload else 0,
                resident_cache_allowance_bytes=4*maximum if offload else 2*full)

