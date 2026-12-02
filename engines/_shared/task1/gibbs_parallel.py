"""Independent-frequency thermal baths at every site, held fixed per round.

H(t)=H_S+sum_i[-omega_i Z_bi/2+alpha f(t) A_i X_bi].
All baths start at their own Gibbs state at the common inverse temperature.
This is a parallel-bath variant, not the paper's single-ancilla channel.
"""
import numpy as np
from scipy.linalg import expm
from task1.gibbs_bath import I,X,Z,PAULIS,bath_probabilities,envelope,kron_all
from task1.gibbs_bath_lpdo import attach_thermal_bath,fold_bath


def metadata(c):
    return dict(c.metadata(),channel='parallel independent thermal baths, one per site per round',
                bath_layout='parallel',bath_interactions_per_round=c.L,
                couplings='independent uniform X/Y/Z at each site; signs are bath-gauge equivalent',
                frequency_distribution='independent uniform [0, omega_max] at each site and round',
                frequency_timing='held fixed throughout each round',
                scope='Numerical parallel-bath variant of the single-ancilla protocol')


def schedule(c, rounds, seed):
    rng=np.random.default_rng(seed)
    return [[dict(site=i,pauli=int(rng.integers(3)),omega=float(rng.uniform(0,c.frequency_cutoff)))
             for i in range(c.L)] for _ in range(rounds)]


def attach_baths(state,c,choices):
    result=state
    for row in choices:
        result=attach_thermal_bath(result,row['site'],c.beta,row['omega'])
    return result


def trace_baths(state):
    result=state
    for i in range(len(state)):
        result=fold_bath(result,i)
    return result


def _apply_gate(rho,gate,sites,qubits):
    """Apply an arbitrary local unitary to both density-matrix indices."""
    sites=list(sites);rest=[i for i in range(qubits) if i not in sites]
    order=sites+rest+[i+qubits for i in sites]+[i+qubits for i in rest]
    d=2**len(sites);n=2**len(rest)
    tensor=rho.reshape([2]*(2*qubits)).transpose(order).reshape(d,n,d,n)
    tensor=np.einsum('ai,irjs,bj->arbs',gate,tensor,gate.conj(),optimize=True)
    return tensor.reshape([2]*(2*qubits)).transpose(np.argsort(order)).reshape(2**qubits,2**qubits)


def dense_attach(rho,c,choices):
    """Independent dense oracle in interleaved (system,bath) order."""
    if c.L>4:raise ValueError('Dense parallel-bath oracle restricted to L<=4')
    baths=kron_all([np.diag(bath_probabilities(c.beta,r['omega'])) for r in choices])
    joint=np.kron(rho,baths).reshape([2]*(4*c.L))
    order=[j for i in range(c.L) for j in (i,c.L+i)]
    return joint.transpose(order+[j+2*c.L for j in order]).reshape(4**c.L,4**c.L)


def dense_trace(joint,length):
    tensor=joint.reshape([2]*(4*length))
    order=list(range(0,2*length,2))+list(range(1,2*length,2))
    tensor=tensor.transpose(order+[j+2*length for j in order]).reshape(2**length,2**length,2**length,2**length)
    return np.einsum('abcb->ac',tensor)


def dense_step(joint,c,choices,time):
    if c.L>4:raise ValueError('Dense parallel-bath oracle restricted to L<=4')
    def local(state):
        for row in choices:
            h=-.5*row['omega']*np.kron(I,Z)+c.alpha*envelope(time,c.sigma)*np.kron(PAULIS[row['pauli']],X)
            state=_apply_gate(state,expm(-.5j*c.step_size*h),(2*row['site'],2*row['site']+1),2*c.L)
        return state
    joint=local(joint)
    field=c.hx*X+c.hz*Z
    sequence=[(i,.5) for i in range(c.L-2)]+[(c.L-2,1.)]+[(i,.5) for i in reversed(range(c.L-2))]
    for i,part in sequence:
        h=c.J*np.kron(Z,Z)+(1. if i==0 else .5)*np.kron(field,I)+(1. if i==c.L-2 else .5)*np.kron(I,field)
        joint=_apply_gate(joint,expm(-1j*c.step_size*part*h),(2*i,2*i+2),2*c.L)
    return local(joint)


def dense_round(rho,c,choices):
    joint=dense_attach(rho,c,choices)
    for m in range(c.steps):
        joint=dense_step(joint,c,choices,-c.t_max+(m+.5)*c.step_size)
    return dense_trace(joint,c.L)
