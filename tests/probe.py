"""Small CPU-only algebra checks; each engine runs in an isolated process."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.linalg import expm
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from reproduce import configure_engine
engine=sys.argv[1];configure_engine(engine);torch.set_num_threads(1)

def dense(cores):
    v=cores[0][0].permute(1,2,0)
    for a in cores[1:]:v=torch.tensordot(v,a,dims=([-1],[0])).movedim(-3,-1)
    v=v.squeeze(-1);n=len(cores)
    matrix=v.permute(list(range(0,2*n,2))+list(range(1,2*n,2))).reshape(int(np.prod([a.shape[2] for a in cores])),-1)
    rho=matrix@matrix.mH;return rho/rho.trace().real

result=dict(engine=engine)
if engine in ('cooling','density_mpo','interacting'):
    from task1.fermionic_bulk import Model,build_free_mpo,factor_mpo,fermionic_fold,onsite_hamiltonian
    from task1.fermionic_initial import purification
    from lpdo.gpu_lpdo import attach_paired_zero_baths_torch,variational_compress_mpo_two_site_torch
    if engine=='interacting':
        from task1.weak_xxz_cooling import Model,build_system_mpo
        model=Model(L=2,J=1,Jz=.1,alpha=1,tau=.05);free=build_system_mpo(model)
    else:model=Model(L=2,J=1,alpha=1,tau=.05,coupling='majorana');free=build_free_mpo(model)
    g=.3+.2j;op=factor_mpo(free,g,model,device='cpu')
    U=torch.einsum('ast,auv->sutv',op[0][0],op[1][:,0]).reshape(16,16)
    I=np.eye(2);X=np.array([[0,1],[1,0]]);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1,-1]);ANN=(X+1j*Y)/2
    c=np.kron(ANN,I);a=np.kron(Z,ANN);v=a.conj().T@(c+c.conj().T)
    local=expm(-.5j*model.tau*(g*v+g.conjugate()*v.conj().T))
    H=np.kron(np.kron(X,Z),np.kron(X,I))+np.kron(np.kron(Y,Z),np.kron(Y,I))
    if engine=='interacting':H+=.1*np.kron(np.kron(Z,I),np.kron(Z,I))
    expected=np.kron(local,local)@expm(-1j*model.tau*H)@np.kron(local,local)
    error=float(np.max(np.abs(U.numpy()-expected)));assert error<1e-11,error
    system,_=purification(2,'neel',device='cpu');joint=attach_paired_zero_baths_torch(system)
    out,diag=variational_compress_mpo_two_site_torch(joint,op,max_bond=16,sweeps=2,relative_cutoff=1e-13,maximum_workspace_bytes=2**28)
    exact=U@dense(joint)@U.mH;err=float((dense(out)-exact).abs().max());assert err<1e-10,err
    # Sign (-1)^(b_0 s_1), then ordinary partial trace in interleaved qubits.
    signs=np.array([(-1)**(((i>>2)&1)*((i>>1)&1)) for i in range(16)])
    signed=exact.numpy()*signs[:,None]*signs[None,:]
    reduced=np.einsum('abcd e b f d->acef',signed.reshape((2,)*8)).reshape(4,4)
    folded=dense(fermionic_fold(out)).numpy();trace_error=float(np.max(np.abs(folded-reduced)))
    assert trace_error<1e-10,trace_error
    result.update(local_unitary_error=error,evolution_density_error=err,fermionic_trace_error=trace_error)
    if engine=='density_mpo':
        from task1 import density_mpo as mpo
        from task1.fermionic_initial import density_mpo as initial_mpo
        def dense_mpo(cores):
            a=cores[0][0].permute(1,2,0)
            for b in cores[1:]:a=torch.tensordot(a,b,dims=([-1],[0])).movedim(-3,-1)
            n=len(cores)
            return a.squeeze(-1).permute(list(range(0,2*n,2))+list(range(1,2*n,2))).reshape(cores[0].shape[2]**n,-1)
        source=mpo.attach_baths(initial_mpo(2,'neel',device='cpu'))
        propagated,_=mpo.evolve(source,mpo.conjugation_mpo(op),max_bond=16,sweeps=2,cutoff=1e-13,zipup_cutoff=1e-13,workspace_gib=.5)
        error=float((dense_mpo(propagated)-exact).abs().max())
        assert error<1e-10,error
        _,traced,_=mpo.compress_trace(propagated,max_bond=16,cutoff=1e-13)
        trace_error=float(np.max(np.abs(dense_mpo(traced).numpy()-reduced)))
        assert trace_error<1e-10,trace_error
        result.update(direct_density_mpo_evolution_error=error,direct_density_mpo_trace_error=trace_error)
elif engine.startswith('gibbs'):
    from task1.gibbs_bath import Config
    from task1.gibbs_bath_lpdo import maximally_mixed
    from task1.gibbs_parallel import schedule,attach_baths,trace_baths,dense_attach,dense_step,dense_trace
    from task1.gibbs_bath_gauge import prepare_gauge_gates,gauge_tebd_parallel_step
    c=Config(L=4,alpha=.5,beta=1,t_max=.05,dt=.05,sigma=.05/3,quadrature=8,omega_max=8)
    choices=schedule(c,1,2718)[0];state=maximally_mixed(4,'cpu');joint=attach_baths(state,c,choices)
    exact=dense_attach(np.eye(16)/16,c,choices)
    gates=prepare_gauge_gates(c,device='cpu')
    t=-.025
    updated,diag=gauge_tebd_parallel_step(joint,c,gates,choices,t,max_bond=64,auxiliary_coupling=True)
    ref=dense_trace(dense_step(exact,c,choices,t),4)
    error=float(np.max(np.abs(dense(trace_baths(updated)).numpy()-ref)))
    assert error<1e-10,error
    result['companion_evolution_density_error']=error
    # The full recorded frequency/Pauli choices must regenerate from the parameter seed.
    for case in ('gibbs_alpha0p25','gibbs_alpha0p5','gibbs_alpha1p0'):
        cfg=json.loads((P/'data/figure5/gibbs/parameters'/f'{case}.json').read_text())['settings']
        expected=json.loads((P/'data/figure5/gibbs/schedules'/f'{case}.json').read_text())
        assert schedule(Config(**cfg['model']),len(expected),cfg['seeds'][0])==expected
    result['all_frequency_schedules_match']=True
elif engine in ('random_coupled','coupled_gpu'):
    import tracked_ipd
    from sequential_initialization import collect
    from event_coupled_polar import fit
    torch.manual_seed(717)
    target=[torch.randn(1,2,2,3,dtype=torch.complex128),torch.randn(2,2,2,3,dtype=torch.complex128),torch.randn(2,1,2,3,dtype=torch.complex128)]
    from lpdo_sim._kernels.fixed_target_isometry_tn import norm_squared
    target[0]/=torch.sqrt(norm_squared(target).real);saved=[a.clone() for a in target];events=[]
    b,ipd=tracked_ipd.compress(target,2,2,options=tracked_ipd.Options(sweeps=2,cg_maxiter=8,intermediate_bond_factor=1,workspace_gib=.5),events=events)
    b,events,lift=collect(target,b,events,D=2,K=2)
    out,final,info=fit(target,b,events,D=2,max_passes=2,tolerance=1e-10,plateau_relative=1e-6,plateau_window=5,workspace_bytes=2**29)
    assert all(torch.equal(a,b) for a,b in zip(saved,target))
    assert info['relative_cost']<=info['initial_relative_cost']+1e-10
    assert all(torch.equal(a['tensor'],b['tensor']) for a,b in zip(events,final) if a['kind']=='embedding')
    rho=dense(out);assert torch.linalg.eigvalsh(rho).min()>-1e-12
    result.update(initial_cost=info['initial_relative_cost'],final_cost=info['relative_cost'],target_unchanged=True)
else:raise ValueError(engine)
print(json.dumps(result))
