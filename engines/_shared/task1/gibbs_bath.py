"""Small-system oracle for Ding--Zhan--Preskill--Lin thermal bath rounds.

Implements Eqs. (1),(2),(4),(5) of doi:10.1038/s41567-026-03389-y.
The dense channel is a validation tool, not a proposed large-L algorithm.
One round draws ONE site/Pauli/frequency, holds it fixed for [-T,T],
traces a thermal bath qubit, and resets. There is no reverse channel.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.special import expit

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1., -1.]).astype(complex)
PAULIS = (X, Y, Z)


@dataclass(frozen=True)
class Config:
    L: int = 4
    J: float = 1.
    hx: float = 1.05
    hz: float = .5
    beta: float = 1.
    alpha: float = 1.
    t_max: float = 1.
    sigma: float = 1/3
    dt: float = .05
    quadrature: int = 24
    omega_max: float | None = None

    def __post_init__(self):
        if isinstance(self.L, bool) or not isinstance(self.L, int) or self.L < 1:
            raise ValueError('Require integer L >= 1')
        for key in ('J', 'hx', 'hz', 'beta', 'alpha', 't_max', 'sigma', 'dt'):
            if not math.isfinite(getattr(self, key)):
                raise ValueError(f'{key} must be finite')
        if self.beta < 0 or self.alpha < 0 or min(self.t_max, self.sigma, self.dt) <= 0:
            raise ValueError('Require beta,alpha >= 0 and positive time scales')
        if not isinstance(self.quadrature, int) or self.quadrature < 2:
            raise ValueError('quadrature must be an integer >= 2')
        if not math.isfinite(self.frequency_cutoff) or self.frequency_cutoff <= 0:
            raise ValueError('omega_max must be finite and positive')

    @property
    def frequency_cutoff(self):
        # Twice the sum of local term norms, the spectrum-free bound in Methods.
        return (2*((self.L-1)*abs(self.J)+self.L*math.hypot(self.hx, self.hz))
                if self.omega_max is None else float(self.omega_max))

    @property
    def steps(self):
        return math.ceil(2*self.t_max/self.dt-1e-12)

    @property
    def step_size(self):
        return 2*self.t_max/self.steps

    def metadata(self):
        return dict(**asdict(self), omega_max_used=self.frequency_cutoff,
                    actual_dt=self.step_size, time_steps=self.steps,
                    duration_per_round=2*self.t_max,
                    retained_filter_L2_weight=math.erf(self.t_max/(math.sqrt(2)*self.sigma)),
                    filter='full-line L2-normalized Gaussian, truncated without renormalizing',
                    couplings='uniform over {+/- X_i, +/- Y_i, +/- Z_i}',
                    frequency_distribution='uniform on [0, omega_max]',
                    boundary='open', Hamiltonian='J sum ZZ + hx sum X + hz sum Z (Pauli convention)',
                    channel='one forward thermal-qubit collision per round',
                    paper='https://www.preskill.caltech.edu/pubs/preskill-2026-simple.pdf')


def kron_all(items):
    out = np.ones((1, 1), complex)
    for item in items:
        out = np.kron(out, item)
    return out


def embed(operator, site, length):
    require_dense_size(length)
    return kron_all([I]*site+[operator]+[I]*(length-site-1))


def require_dense_size(length):
    if length > 6:
        raise ValueError('Dense reference is restricted to L <= 6; use tensor networks for larger L')


def hamiltonian(c):
    require_dense_size(c.L)
    h = sum((embed(c.hx*X+c.hz*Z, i, c.L) for i in range(c.L)),
            np.zeros((2**c.L, 2**c.L), complex))
    for i in range(c.L-1):
        h += c.J*kron_all([I]*i+[Z, Z]+[I]*(c.L-i-2))
    return h


def gibbs(h, beta):
    e, v = np.linalg.eigh(h)
    weights = np.exp(-beta*(e-e[0]))
    log_z = float(np.log(weights.sum())-beta*e[0])
    return (v*(weights/weights.sum()))@v.conj().T, log_z


def bath_probabilities(beta, omega):
    # H_E=-omega Z/2: |0> has lower energy for omega>=0.
    p0 = expit(beta*np.asarray(omega))
    return np.stack([p0, 1-p0], axis=-1)


def envelope(t, sigma):
    return np.exp(-np.asarray(t)**2/(4*sigma**2))/((2*np.pi)**.25*math.sqrt(sigma))


def frequency_rule(c):
    x, w = np.polynomial.legendre.leggauss(c.quadrature)
    return .5*c.frequency_cutoff*(x+1), .5*w


def system_strang(c):
    """Independent dense version of system_model's ordered-bond Strang step."""
    require_dense_size(c.L)
    if c.L == 1:
        return expm(-1j*c.step_size*hamiltonian(c))
    field = c.hx*X+c.hz*Z
    bonds = []
    for i in range(c.L-1):
        wl, wr = (1. if i == 0 else .5), (1. if i == c.L-2 else .5)
        bonds.append(c.J*np.kron(Z,Z)+wl*np.kron(field,I)+wr*np.kron(I,field))
    sequence = ([(i, .5) for i in range(c.L-2)]+[(c.L-2, 1.)]
                +[(i, .5) for i in reversed(range(c.L-2))])
    u = np.eye(2**c.L, dtype=complex)
    for i, part in sequence:
        gate = expm(-1j*c.step_size*part*bonds[i])
        u = kron_all([I]*i+[gate]+[I]*(c.L-i-2))@u
    return u


def collision_unitaries(c, site, pauli, omegas, *, sign=1, exact_system=False,
                       integrator='split_bath'):
    """Vectorized bath-frequency nodes; bath is the last dense tensor index."""
    omegas = np.atleast_1d(omegas).astype(float)
    d = 2**c.L
    us = expm(-1j*c.step_size*hamiltonian(c)) if exact_system else system_strang(c)
    ue = np.zeros((len(omegas), 2, 2), complex)
    ue[:,0,0] = np.exp(.5j*omegas*c.step_size)
    ue[:,1,1] = ue[:,0,0].conj()
    free = np.einsum('si,wbj->wsbij', us, ue).reshape(-1,2*d,2*d)
    coupling = sign*np.kron(embed(PAULIS[pauli], site, c.L), X)
    identity = np.eye(2*d, dtype=complex)
    u = np.broadcast_to(identity, free.shape).copy()
    if integrator not in ('split_bath', 'exact_local'):
        raise ValueError('Unknown collision integrator')
    if integrator == 'exact_local':
        free = np.kron(us, I)
        bath_z = np.kron(np.eye(d), Z)
    for m in range(c.steps):
        t = -c.t_max+(m+.5)*c.step_size
        amplitude = c.alpha*envelope(t,c.sigma)
        if integrator == 'exact_local':
            half_dt = .5*c.step_size
            frequency = np.hypot(.5*omegas, amplitude)
            local = -.5*omegas[:,None,None]*bath_z+amplitude*coupling
            half = (np.cos(frequency*half_dt)[:,None,None]*identity
                    -1j*half_dt*np.sinc(frequency*half_dt/np.pi)[:,None,None]*local)
        else:
            angle = .5*c.step_size*amplitude
            half = np.cos(angle)*identity-1j*np.sin(angle)*coupling
        u = half@(free@(half@u))
    return u


def continuous_unitary(c, site, pauli, omega, *, rtol=2e-12, atol=2e-14):
    d = 2**c.L
    free = np.kron(hamiltonian(c),I)-.5*omega*np.kron(np.eye(d),Z)
    coupling = np.kron(embed(PAULIS[pauli],site,c.L),X)
    def rhs(t,y):
        return (-1j*(free+c.alpha*envelope(t,c.sigma)*coupling)@y.reshape(2*d,2*d)).ravel()
    result = solve_ivp(rhs,(-c.t_max,c.t_max),np.eye(2*d,dtype=complex).ravel(),
                       method='DOP853',rtol=rtol,atol=atol,t_eval=[c.t_max])
    if not result.success:
        raise RuntimeError(result.message)
    return result.y[:,-1].reshape(2*d,2*d)


def thermal_kraus(unitaries, beta, omegas):
    """K[b_out,b_in]=sqrt(p[b_in])*<b_out|U|b_in>."""
    u = np.asarray(unitaries)
    if u.ndim == 2:
        u = u[None]
    d = u.shape[-1]//2
    blocks = u.reshape(-1,d,2,d,2).transpose(0,2,4,1,3)
    roots = np.sqrt(bath_probabilities(beta,np.atleast_1d(omegas)))
    return (blocks*roots[:,None,:,None,None]).reshape(-1,4,d,d)


def apply_kraus(rho, kraus):
    return np.einsum('kai,ij,kbj->ab',kraus,rho,kraus.conj(),optimize=True)


def superoperator(kraus):
    d = kraus.shape[-1]
    return np.einsum('kai,kbj->abij',kraus,kraus.conj(),optimize=True).reshape(d*d,d*d)


def build_unitary_bank(c, progress=None):
    frequencies, weights = frequency_rule(c)
    bank = []
    for site in range(c.L):
        for pauli in range(3):
            bank.append(collision_unitaries(c,site,pauli,frequencies))
        if progress:
            progress(dict(event='unitary_bank_site',site=site,sites=c.L))
    return np.stack(bank),frequencies,weights


def averaged_channel(c, bank=None):
    if bank is None:
        bank = build_unitary_bank(c)
    unitaries,frequencies,weights = bank
    d = 2**c.L
    kraus = thermal_kraus(unitaries.reshape(-1,2*d,2*d),c.beta,
                         np.tile(frequencies,3*c.L)).reshape(3*c.L,c.quadrature,4,d,d)
    # +/- A give identical traced channels for this diagonal thermal bath.
    weighted = kraus*np.sqrt(weights[None,:,None,None,None]/(3*c.L))
    flat = weighted.reshape(-1,d,d)
    complete = np.einsum('kai,kaj->ij',flat.conj(),flat,optimize=True)
    return superoperator(flat),dict(kraus_completeness_defect=float(np.linalg.norm(complete-np.eye(d))),
                                   quadrature=c.quadrature),kraus


def reduced_density(rho, sites, length):
    sites = tuple(sites)
    if not sites or sites != tuple(sorted(set(sites))) or min(sites)<0 or max(sites)>=length:
        raise ValueError('sites must be nonempty, increasing, unique, and in range')
    rest = tuple(i for i in range(length) if i not in sites)
    axes = sites+rest+tuple(i+length for i in sites)+tuple(i+length for i in rest)
    a,b = 2**len(sites),2**len(rest)
    return np.einsum('aibi->ab',rho.reshape([2]*(2*length)).transpose(axes).reshape(a,b,a,b))


def trace_distance(a,b):
    difference = a-b
    return float(.5*np.abs(np.linalg.eigvalsh((difference+difference.conj().T)/2)).sum())


def state_metrics(rho, reference, h, length):
    result = dict(trace=float(np.trace(rho).real),
                  hermiticity_defect=float(np.linalg.norm(rho-rho.conj().T)),
                  minimum_eigenvalue=float(np.linalg.eigvalsh(rho).min()),
                  global_trace_distance=trace_distance(rho,reference),
                  energy=float(np.trace(rho@h).real),
                  energy_density_error=float(np.trace((rho-reference)@h).real/length),
                  renyi2_nats=float(-np.log(np.trace(rho@rho).real)))
    for size in sorted(set([1,min(2,length),min(4,length)])):
        errors = [trace_distance(reduced_density(rho,range(i,i+size),length),
                                 reduced_density(reference,range(i,i+size),length))
                  for i in range(length-size+1)]
        result[f'block{size}_trace_distances'] = errors
        result[f'block{size}_max'] = max(errors)
        result[f'block{size}_mean'] = float(np.mean(errors))
    return result


def fixed_point(channel):
    d = math.isqrt(channel.shape[0])
    trace_row = np.eye(d).ravel()
    rhs = trace_row/d
    matrix = np.eye(d*d)-channel+np.outer(rhs,trace_row)
    rho = np.linalg.solve(matrix,rhs).reshape(d,d)
    rho = (rho+rho.conj().T)/2
    rho /= np.trace(rho)
    return rho
