"""Real Majorana-covariance oracle including anomalous correlations.

Gamma_ab=i<[w_a,w_b]>/2, w=(c+c^dag,-i(c-c^dag)) per mode.
H=(i/4)w^T A w + constant gives Gamma -> exp(A t) Gamma exp(-A t).
All ordering and partial traces are fermionic; no number-conservation assumption.
"""
import numpy as np
from scipy.linalg import expm
from task1.fermionic_bulk import ANN,I2,X,Y,Z,NUM,onsite_hamiltonian,schedule

LOCAL_W=[np.kron(X,I2),np.kron(Y,I2),np.kron(Z,X),np.kron(Z,Y)]


def generator(h):
    a=np.zeros((4,4))
    for i in range(4):
        for j in range(i+1,4):
            a[i,j]=(.5*np.trace(h@(1j*LOCAL_W[i]@LOCAL_W[j]))).real
            a[j,i]=-a[i,j]
    return a


def initial_gamma(occupations):
    n=np.asarray(occupations);g=np.zeros((2*len(n),2*len(n)))
    g[2*np.arange(len(n)),2*np.arange(len(n))+1]=2*n-1
    return g-g.T


def system_indices(length):return np.array([4*i+j for i in range(length) for j in (0,1)])


def attach(system):
    L=len(system)//2;g=initial_gamma(np.zeros(2*L));indices=system_indices(L)
    g[np.ix_(indices,indices)]=system
    return g


def normal_anomalous(g):
    m=np.eye(len(g))-1j*g
    xx,xy,yx,yy=m[::2,::2],m[::2,1::2],m[1::2,::2],m[1::2,1::2]
    return ((xx+1j*xy-1j*yx+yy)/4).T,(xx+1j*xy+1j*yx-yy)/4


def entropy(g):
    values=np.linalg.eigvalsh(1j*g)
    if max(abs(values))>1+1e-9:raise ValueError('Unphysical Majorana covariance')
    nu=np.clip(values[len(g)//2:],0,1)
    logp=float(np.log((1+nu**2)/2).sum())
    return dict(purity=float(np.exp(logp)),renyi2_nats=-logp,renyi2_bits=-logp/np.log(2),
                method='full Majorana covariance, including anomalous correlations')


def observables(g,J=1.):
    c,f=normal_anomalous(g);n=np.diag(c).real;L=len(c);center=(L-1)//2
    distances=np.arange(1,L-center)
    zz=[(1-2*n[center])*(1-2*n[center+r])-4*abs(c[center,center+r])**2+4*abs(f[center,center+r])**2 for r in distances]
    return dict(energy=float(4*J*np.trace(c,offset=1).real),particle_number=float(n.sum()),
                occupations=n.tolist(),zz_distances=distances.tolist(),zz_correlations=zz,
                entropy=entropy(g),maximum_anomalous_correlation=float(abs(f).max()))


def step(amplitude,model):
    local=expm(.5*model.tau*generator(onsite_hamiltonian(complex(amplitude),model)))
    half=np.kron(np.eye(model.L),local);result=half.copy()
    # H=2J(c_i^dag c_j+h.c.) on the two system modes.
    h=2*model.J*(np.kron(ANN,ANN.conj().T)+np.kron(ANN.conj().T,ANN))
    a=generator(h)
    for site,dt in schedule(model):
        indices=[4*site,4*site+1,4*site+4,4*site+5]
        result[indices,:]=expm(dt*a)@result[indices,:]
    return half@result


def continuum(settings,model,tolerance=2e-11):
    """Independent adaptive full-Hamiltonian integration in the real mode basis."""
    from scipy.integrate import solve_ivp
    from lpdo.system_model import complex_filter
    h=np.diag(np.full(model.L-1,2*model.J),1)+np.diag(np.full(model.L-1,2*model.J),-1)
    energies,basis=np.linalg.eigh(h)
    system=generator(np.kron(NUM,I2));real=generator(onsite_hamiltonian(1.+0j,model));imag=generator(onsite_hamiltonian(1j,model))
    zero=generator(onsite_hamiltonian(0j,model))
    def rhs(t,x):
        g=complex_filter(np.array([t]),settings)[0]
        a=energies[:,None,None]*system+zero+g.real*(real-zero)+g.imag*(imag-zero)
        return (a@x.reshape(model.L,4,4)).ravel()
    sol=solve_ivp(rhs,(-settings.time_half_width,settings.time_half_width),
        np.broadcast_to(np.eye(4),(model.L,4,4)).copy().ravel(),method='DOP853',rtol=tolerance,atol=tolerance/50)
    if not sol.success:raise RuntimeError(sol.message)
    modes=sol.y[:,-1].reshape(model.L,4,4)
    r=np.einsum('ik,kab,jk->iajb',basis,modes,basis,optimize=True).reshape(4*model.L,4*model.L)
    return r,dict(rtol=tolerance,nfev=sol.nfev,method='Adaptive Majorana-mode integration of full Hamiltonian')


def build_reference(root):
    import json
    from dataclasses import asdict
    from lpdo import portable
    from lpdo.system_model import midpoint_times,complex_filter
    from task1.fermionic_bulk import Model
    from task1.fermionic_initial import occupations
    settings=portable.Settings(**json.loads((root/'settings.json').read_text()))
    model=Model(L=settings.L,J=settings.jx,alpha=settings.alpha,tau=settings.tau,coupling='majorana')
    initial_state=json.loads((root/'benchmark.json').read_text())['initial_state']
    initial=occupations(model.L,initial_state);system=initial_gamma(initial);cont=system.copy()
    amplitudes=complex_filter(midpoint_times(settings),settings);operators=[step(g,model) for g in amplitudes]
    rc,solver=continuum(settings,model);rt,tighter=continuum(settings,model,2e-13)
    solver.update(tighter_control=tighter,maximum_system_block_difference=float(abs(rc-rt).max()))
    assert solver['maximum_system_block_difference']<1e-9
    rows=[dict(channel_index=0,paired_round=0.,direction='initial',step=0,**observables(system,model.J))]
    cs=[normal_anomalous(system)[0]];gs=[system.copy()];step_cs=[];step_gs=[];step_rows=[];drift=0.
    indices=system_indices(model.L)
    for ch in range(1,2*settings.rounds+1):
        backward=ch%2==0;ops=[r.T for r in operators[::-1]] if backward else operators
        joint=attach(system);start=entropy(joint)['renyi2_bits'];cg=[system.copy()];cc=[normal_anomalous(system)[0]]
        for j,r in enumerate(ops,1):
            joint=r@joint@r.T;joint=(joint-joint.T)/2;system=joint[np.ix_(indices,indices)]
            je=entropy(joint);drift=max(drift,abs(je['renyi2_bits']-start))
            step_rows.append(dict(channel_index=ch,step=j,paired_round=(ch-1)/2+j/(2*len(ops)),
                direction='backward' if backward else 'forward',joint_entropy=je,**observables(system,model.J)))
            cg.append(system.copy());cc.append(normal_anomalous(system)[0])
        r=rt.T if backward else rt;jointc=r@attach(cont)@r.T;cont=jointc[np.ix_(indices,indices)]
        rows.append(dict(channel_index=ch,step=len(ops),paired_round=ch/2,
            direction='backward' if backward else 'forward',continuum=observables(cont,model.J),**observables(system,model.J)))
        gs.append(system.copy());cs.append(normal_anomalous(system)[0]);step_gs.append(cg);step_cs.append(cc)
    directory=root/'reference';directory.mkdir(exist_ok=True)
    np.savez_compressed(directory/'correlations.npz',endpoints=cs,steps=step_cs,
                        majorana_endpoints=gs,majorana_steps=step_gs)
    result=dict(model=asdict(model),initial_state='Neel |1010...>' if initial_state=='neel' else 'I / 2**L',
        initial_occupations=initial.tolist(),bath_reset='vacuum',reference='Full Majorana Gaussian evolution of identical Trotter factors',
        correlation_convention='C_ij=<c_j^dag c_i>; Gamma_ab=i<[w_a,w_b]>/2',
        continuum_reference=solver,maximum_joint_entropy_drift_bits=drift,endpoints=rows,steps=step_rows)
    (directory/'reference.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
