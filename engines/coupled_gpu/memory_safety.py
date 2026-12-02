"""Shared memory headroom checks for exact contractions and their caches."""
import os
import weakref
import time
from contextlib import contextmanager
from functools import wraps
import psutil
import torch

_CACHES = weakref.WeakSet()
HOST_RESERVE = 16*2**30
DEVICE_RESERVE = 2*2**30
_SCOPES = {}
STATS = dict(driver_queries=0, allocator_only_checks=0, scopes=0)


def _device(device):
    device=torch.device('cuda',device) if isinstance(device,int) else torch.device(device)
    return torch.device('cuda',torch.cuda.current_device()) if device.index is None else device


@contextmanager
def allocation_scope(device):
    """A short checked allocation window for one exact network contraction.

    Query global free memory at entry and at least every 100 ms. Between
    queries subtract all new live allocations from the checked headroom.
    Large operations explicitly refresh it. The original device/process
    limits and 2-GiB reserve remain in force; only redundant driver calls
    before small kernels are removed. No state survives the network call.
    """
    device=torch.device(device)
    if device.type!='cuda':
        yield;return
    device=_device(device);key=device.index
    if key in _SCOPES:
        yield;return
    _SCOPES[key]={};STATS['scopes']+=1
    try:
        device_headroom(device,refresh=True)
        yield
    finally:
        _SCOPES.pop(key,None)


def allocation_guard(function):
    @wraps(function)
    def call(target,*args,**kwargs):
        with allocation_scope(target[0].device):
            return function(target,*args,**kwargs)
    return call


def register_cache(cache):
    _CACHES.add(cache)


def release_caches():
    for cache in list(_CACHES):
        cache.entries.clear(); cache.host=0; cache.gpu=0
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def ensure_host(nbytes):
    if nbytes < 64*2**20: return
    if psutil.virtual_memory().available < nbytes+HOST_RESERVE:
        release_caches()
    if psutil.virtual_memory().available < nbytes+HOST_RESERVE:
        raise MemoryError('Host headroom guard: retain the saved pre-compression checkpoint')


def device_headroom(device,*,refresh=False):
    device=_device(device)
    # These two current counters come from one live allocator snapshot. Avoid
    # constructing three flattened copies of the full allocator statistics.
    stats=torch.cuda.memory_stats_as_nested_dict(device)
    allocated=stats['allocated_bytes']['all']['current']
    reserved=stats['reserved_bytes']['all']['current']
    scope=_SCOPES.get(device.index)
    now=time.perf_counter()
    if scope and not refresh and now-scope['time']<.100:
        STATS['allocator_only_checks']+=1
        return max(0,scope['headroom']-(allocated-scope['allocated']))
    free,total=torch.cuda.mem_get_info(device)
    fraction=torch.cuda.get_per_process_memory_fraction(device)
    STATS['driver_queries']+=1
    allowed=fraction*total-allocated
    # The allocator can recycle reserved-but-unused blocks.
    reusable=reserved-allocated
    result=max(0,min(allowed,free+reusable)-DEVICE_RESERVE)
    if scope is not None:
        scope.update(headroom=result,allocated=allocated,time=time.perf_counter())
    return result


def working_budget(device,requested):
    if device.type!='cuda':return requested
    budget=min(requested,int(device_headroom(device)//2))
    if budget<16*2**20:
        release_caches();budget=min(requested,int(device_headroom(device,refresh=True)//2))
    if budget<2**20:raise MemoryError('GPU headroom guard: retain the saved pre-compression checkpoint')
    return budget
