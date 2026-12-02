"""Conventional SVD seed for the existing h=2 sequential coupled-polar fit.

Only initialization differs from the IPD2 case. The immutable common source
provides all contraction, pair-projection, and coupled-polar update kernels.
"""
import time
import torch
from event_coupled_polar import fit
from event_polar import certificate
from lpdo_sim._kernels.fixed_target_isometry_tn import single_site_svd_initialization


@torch.no_grad()
def initialize(source, D, K, seed=8241):
    assert all(a.shape[-1] >= K for a in source)
    candidate, circuit = single_site_svd_initialization(
        source, D, K, 1, seed, active_bonds=[])
    bonds = list(range(len(source)-1)) + list(range(len(source)-2, -1, -1))
    events = []
    for i in bonds:
        q, r = source[i].shape[-1], source[i+1].shape[-1]
        gate = torch.eye(q*r, dtype=source[0].dtype, device=source[0].device)
        events.append(dict(kind='unitary', sites=[i, i+1], tensor=gate.reshape(q,r,q,r)))
    events.extend(dict(kind='embedding', sites=[i], tensor=e)
                  for i,e in enumerate(circuit.embeddings))
    assert certificate(events)['global_operator_defect_bound'] < 1e-8
    return candidate, events


@torch.no_grad()
def compress(source, D, K, *, progress=None, max_passes=200, workspace_gib=32.,
             plateau_relative=1e-6, tolerance=1e-8, seed=8241, validate_local=False):
    start = time.perf_counter()
    initial, events = initialize(source, D, K, seed)
    def report(row):
        if progress:
            progress(dict(row, component='coupled_polar',
                          cycle=row.get('pass_index',0),
                          relative_cost=row.get('relative_cost',0.)))
    out, optimized, info = fit(source, initial, events, D=D,
        max_passes=max_passes, plateau_relative=plateau_relative, plateau_window=5,
        tolerance=tolerance, workspace_bytes=int(workspace_gib*2**30),
        progress=report, validate_local=validate_local)
    assert all(torch.equal(e['tensor'],f['tensor']) for e,f in zip(events,optimized)
               if e['kind']=='embedding')
    assert info['relative_cost'] <= info['initial_relative_cost']+1e-9
    assert max(a.shape[1] for a in out) <= D and max(a.shape[-1] for a in out) <= K
    info.update(initialization='single_site_svd_identity', initial_guess='single_site_svd',
        h=2, mpu_layout='sequential', ipd_sweeps=0,
        original_target_untruncated=True, embeddings_unchanged=True,
        initial_unitaries='identity', outer_rounds_completed=info['passes_completed'],
        polar_passes=info['passes_completed'], objective_evaluations=info['trial_evaluations'],
        converged=info['stop_reason']=='target_tolerance',
        plateau_relative_tolerance=plateau_relative,
        cycle_best_relative_costs=info['history'],
        compression_kernel='simple_sequential_h2_coupled_polar_gpu',
        runtime_seconds=time.perf_counter()-start)
    return out, optimized, info
