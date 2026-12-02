"""IPD two directional sweeps, then fixed-layout sequential coupled polar.

All large tensor operations stay on the input device. The original target is
not truncated. Local embeddings and ordered full-space gates are taken from
the IPD initialization; only B and those gates change during the global fit.
"""
import copy
import math
import time
import torch
import tracked_ipd
from sequential_initialization import collect
from event_coupled_polar import fit
from event_polar import EventContraction
from lpdo_sim._kernels.fixed_target_isometry_tn import norm_squared


@torch.no_grad()
def compress(source,D,K,*,progress=None,max_passes=200,workspace_gib=28.,
             plateau_relative=1e-6,tolerance=1e-8,cg_maxiter=500):
    start=time.perf_counter()
    events=[]
    def report(stage):
        def send(row):
            if progress:
                progress(dict(row,component=stage,cycle=row.get('pass_index',0),
                              relative_cost=row.get('relative_cost',0.)))
        return send
    opts=tracked_ipd.Options(sweeps=2,cg_maxiter=cg_maxiter,intermediate_bond_factor=1,
        plateau_relative_tolerance=1e-4,workspace_gib=workspace_gib)
    candidate,ipd_info=tracked_ipd.compress(source,D,K,options=opts,events=events,
                                           progress=report('ipd_initialization'))
    initial,lifted,lifting=collect(source,candidate,events,D=D,K=K)
    expected=list(range(len(source)-1))+list(range(len(source)-2,-1,-1))
    assert lifting['unitary_bonds']==expected
    del candidate,events
    out,optimized,info=fit(source,initial,lifted,D=D,max_passes=max_passes,
        plateau_relative=plateau_relative,plateau_window=5,tolerance=tolerance,
        workspace_bytes=int(workspace_gib*2**30),progress=report('coupled_polar'))
    assert all(torch.equal(e['tensor'],f['tensor']) for e,f in zip(lifted,optimized)
               if e['kind']=='embedding')
    assert info['relative_cost']<=info['initial_relative_cost']+1e-9
    assert max(a.shape[1] for a in out)<=D and max(a.shape[-1] for a in out)<=K
    info.update(ipd=ipd_info,lifting=lifting,h=2,mpu_layout='sequential_ipd',
        original_target_untruncated=True,embeddings_unchanged=True,
        outer_rounds_completed=info['passes_completed'],polar_passes=info['passes_completed'],
        objective_evaluations=info['trial_evaluations'],
        converged=info['stop_reason']=='target_tolerance',
        plateau_relative_tolerance=plateau_relative,
        cycle_best_relative_costs=info['history'],
        compression_kernel='ipd2_sequential_h2_coupled_polar_gpu',
        runtime_seconds=time.perf_counter()-start)
    return out,optimized,info
