"""Selected numerical helpers from the recorded production source."""
import math

import scipy.linalg

import torch

import local_disentangler as local

DTYPE = torch.complex128

from lpdo_sim._kernels.cheng_noisy_circuit import paulis, conjugate, apply_noise

def setup(c):
    I, X, Y, Z = paulis()
    h = c['jxy']*(torch.kron(X,X)+torch.kron(Y,Y))+c['jz']*torch.kron(Z,Z)
    gate = torch.from_numpy(scipy.linalg.expm(-1j*c['dt']*h.numpy())).to(DTYPE)
    singles = [torch.from_numpy(scipy.linalg.expm(-1j*c['dt']*c['hz']*(-1)**i*Z.numpy())).to(DTYPE)
               for i in range(c['L'])]
    minus = torch.tensor([0,1,-1,0],dtype=DTYPE)/math.sqrt(2)
    plus = torch.tensor([0,1,1,0],dtype=DTYPE)/math.sqrt(2)
    pair = torch.stack([torch.eye(4,dtype=DTYPE)+(math.sqrt(1-c['p'])-1)*torch.outer(minus,minus.conj()),
                        math.sqrt(c['p'])*torch.outer(plus,minus.conj())])
    q = c['p'] if c['model']=='dephasing_xxz' else c['dephasing']
    single = torch.stack([math.sqrt(1-q)*I,math.sqrt(q)*Z]) if q else I.unsqueeze(0)
    bounds = dict(bond_hamiltonian=float(torch.linalg.matrix_norm(h,ord=2)),
                  onsite_hamiltonian=abs(c['hz']),
                  collision_generator=math.asin(math.sqrt(c['p']))/c['dt'])
    assert bounds['bond_hamiltonian']<=3+1e-12 and bounds['onsite_hamiltonian']<=1
    assert bounds['collision_generator']<=6
    for ops in (pair,single):
        assert float(torch.linalg.matrix_norm(sum(k.mH@k for k in ops)-torch.eye(ops.shape[-1],dtype=DTYPE)))<1e-13
    return dict(gate=gate,singles=singles,pair=pair,single=single,bounds=bounds)

def operations(c, channel, step):
    # Each layer is one row; two layers form a fixed, connected Floquet period.
    parity=(step-1)%2
    ops=[([i],g.unsqueeze(0)) for i,g in enumerate(channel['singles'])]
    ops += [([i,i+1],channel['gate'].unsqueeze(0)) for i in range(parity,c['L']-1,2)]
    if c['model']=='phase_locking':
        ops += [([i,i+1],channel['pair']) for i in range(parity,c['L']-1,2)]
    if len(channel['single'])>1:
        ops += [([i],channel['single']) for i in range(c['L'])]
    return ops

def exact(rho,c,channel,step):
    for sites,operators in operations(c,channel,step):
        rho=sum(conjugate(rho,k,sites,c['L']) for k in operators)
    assert abs(float(rho.trace().real)-1)<1e-11
    return (rho+rho.mH)/(2*rho.trace().real)

def target(cores,c,channel,step):
    # Threshold SVD may remove empty auxiliary basis states. Restore the allowed
    # K-dimensional workspace so both algorithms can redistribute bath records.
    out=[torch.cat([a,torch.zeros((*a.shape[:-1],c['K']-a.shape[-1]),dtype=a.dtype,device=a.device)],-1)
         if a.shape[-1]<c['K'] else a.clone() for a in cores]
    discarded=[]
    for sites,operators in operations(c,channel,step):
        if len(sites)==1:
            out[sites[0]]=apply_noise(out[sites[0]],operators)
            continue
        i=sites[0];theta=local.pair_tensor(*out[i:i+2])
        l,s,a,r,t,b=theta.shape
        x=torch.einsum('vxyst,lsartb->lxavryb',operators.reshape(-1,2,2,2,2),theta)
        # Store the collision outcome on the left (even row) / right (odd row).
        # This is only a purification convention, not a physical approximation.
        if (step-1)%2==0:
            theta=x.reshape(l,2,a*len(operators),r,2,b)
        else:
            theta=x.permute(0,1,2,4,5,6,3).reshape(l,2,a,r,2,b*len(operators))
        out[i],out[i+1],loss=local.split_pair(theta,65536,1e-13,True)
        discarded.append(loss)
    out,loss=local.truncate_spatial(out,65536,1e-13)
    discarded+=loss
    assert sum(discarded)<1e-20,discarded
    return out

def initial(c):
    cores=[]
    for i in range(c['L']):
        a=torch.zeros((1,1,2,2),dtype=DTYPE)
        if c['initial']=='neel':a[0,0,1-i%2,0]=1
        else:raise ValueError(c['initial'])
        cores.append(a)
    return cores
