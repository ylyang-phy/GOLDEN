"""Quadratic bulk-reset benchmark in interleaved (system, bath) supersites.

The LPDO backend is unrestricted. Parity factors below implement fermionic
mode ordering and partial tracing; they are not variational disentanglers
or symmetry constraints on the LPDO tensors.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.linalg import expm
import torch
import quimb.tensor as qtn

from lpdo.system_model import I2, X, Y, Z, quimb_to_cores
from lpdo.gpu_lpdo import lpdo_norm_squared_torch
from task1.penalty_mpo_certificate import density_purity_raw

ANN = (X + 1j * Y) / 2
NUM = (I2 - Z) / 2


@dataclass(frozen=True)
class Model:
    L: int = 40
    J: float = 1.0  # System-only spin Hamiltonian J(XX+YY); fermion hopping 2J.
    alpha: float = 1.0
    bath_energy: float = 0.0
    tau: float = .05
    factor_cutoff: float = 1e-12
    coupling: str = 'hopping'


def onsite_hamiltonian(amplitude, model):
    if model.coupling == 'majorana':
        c=np.kron(ANN,I2);a=np.kron(Z,ANN)
        interaction=a.conj().T@(c+c.conj().T)
        return (model.alpha*(amplitude*interaction+amplitude.conjugate()*interaction.conj().T)
                +model.bath_energy*np.kron(I2,NUM))
    if model.coupling != 'hopping':raise ValueError('Unknown fermionic coupling')
    # g is the amplitude for exciting an initially empty bath: g a^dagger c.
    hopping = np.kron(ANN, ANN.conj().T)
    return (model.alpha * (amplitude * hopping + amplitude.conjugate() * hopping.conj().T)
            + model.bath_energy * np.kron(I2, NUM))


def supersite_bond_hamiltonian(model):
    return model.J * (np.kron(np.kron(X, Z), np.kron(X, I2))
                      + np.kron(np.kron(Y, Z), np.kron(Y, I2)))


def schedule(model):
    if model.L < 2:
        raise ValueError('This benchmark requires at least two system sites')
    return ([(i, model.tau / 2) for i in range(model.L - 2)]
            + [(model.L - 2, model.tau)]
            + [(i, model.tau / 2) for i in range(model.L - 3, -1, -1)])


def build_free_mpo(model):
    operator = qtn.MPO_identity(model.L, phys_dim=4, dtype=np.complex128)
    gates = {dt: expm(-1j * dt * supersite_bond_hamiltonian(model)).reshape(4, 4, 4, 4)
             for _, dt in schedule(model)}
    for site, dt in schedule(model):
        operator.gate_upper_(gates[dt], (site, site + 1), contract='split', cutoff=model.factor_cutoff)
    operator.fuse_multibonds_()
    return quimb_to_cores(operator)


def factor_mpo(free, amplitude, model, *, adjoint=False, device='cpu'):
    half = expm(-.5j * model.tau * onsite_hamiltonian(complex(amplitude), model))
    cores = [np.einsum('op,lrpq,qi->lroi', half, a, half) for a in free]
    if adjoint:
        cores = [a.conj().transpose(0, 1, 3, 2) for a in cores]
    return [torch.as_tensor(np.ascontiguousarray(a), dtype=torch.complex128, device=device) for a in cores]


def one_body_step(amplitude, model):
    """Exact one-body version of the SAME ordered-bond Strang factor."""
    if model.coupling != 'hopping':raise ValueError('Majorana coupling requires anomalous covariance evolution')
    hlocal = np.array([[0., model.alpha * complex(amplitude).conjugate()],
                       [model.alpha * amplitude, model.bath_energy]], dtype=complex)
    local = expm(-.5j * model.tau * hlocal)
    half = np.kron(np.eye(model.L), local)
    result = half.copy()
    for site, dt in schedule(model):
        indices = [2 * site, 2 * (site + 1)]
        gate = expm(-1j * dt * np.array([[0, 2 * model.J], [2 * model.J, 0]]))
        result[indices, :] = gate @ result[indices, :]
    return half @ result


def one_body_hamiltonian(amplitude, model):
    if model.coupling != 'hopping':raise ValueError('Majorana coupling requires anomalous covariance evolution')
    h = np.zeros((2 * model.L, 2 * model.L), complex)
    for i in range(model.L):
        h[2*i, 2*i+1] = model.alpha * complex(amplitude).conjugate()
        h[2*i+1, 2*i] = model.alpha * amplitude
        h[2*i+1, 2*i+1] = model.bath_energy
        if i+1 < model.L:
            h[2*i, 2*i+2] = h[2*i+2, 2*i] = 2 * model.J
    return h


def attach_covariance(system):
    joint = np.zeros((2*len(system), 2*len(system)), complex)
    joint[::2, ::2] = system
    return joint


def gaussian_entropy(correlation):
    """C_ij=<f_j^dagger f_i>; entropy in nats and bits, purity included."""
    eigenvalues = np.linalg.eigvalsh((correlation + correlation.conj().T)/2)
    if eigenvalues.min() < -1e-10 or eigenvalues.max() > 1+1e-10:
        raise ValueError('Unphysical Gaussian correlation matrix')
    values = np.clip(eigenvalues, 0, 1)
    log_purity = float(np.log(values**2 + (1-values)**2).sum())
    return dict(purity=math.exp(log_purity), renyi2_nats=-log_purity,
                renyi2_bits=-log_purity/math.log(2), occupation_eigenvalues=values.tolist())


def gaussian_observables(correlation, J=1.):
    c = np.asarray(correlation)
    length = len(c);center = (length-1)//2
    distances = np.arange(1, length-center)
    n = np.diag(c).real
    zz = [(1-2*n[center])*(1-2*n[center+r])-4*abs(c[center, center+r])**2 for r in distances]
    return dict(energy=float(4*J*np.trace(c, offset=1).real), particle_number=float(n.sum()),
                occupations=n.tolist(), zz_distances=distances.tolist(), zz_correlations=zz,
                entropy=gaussian_entropy(c))


def gaussian_majorana(correlation):
    c = np.asarray(correlation); length = len(c)
    gamma = np.zeros((2*length, 2*length))
    gamma[::2, ::2] = gamma[1::2, 1::2] = 2*c.imag
    gamma[::2, 1::2] = 2*c.real - np.eye(length)
    gamma[1::2, ::2] = np.eye(length) - 2*c.real
    return gamma


@torch.no_grad()
def system_correlation(cores, *, paired=False):
    """Measure <c_j^dagger c_i> as JW strings, without assuming Gaussianity."""
    from lpdo.collision_lpdo import LocalMeasurements
    from lpdo.gpu_lpdo import _left_transfer_torch
    cache = LocalMeasurements(cores);length = len(cores)
    if paired:
        start, middle, finish, number = np.kron(ANN.conj().T, Z), np.kron(Z, Z), np.kron(ANN, I2), np.kron(NUM, I2)
    else:
        start, middle, finish, number = ANN.conj().T, Z, ANN, NUM
    start, middle, finish, number = [cache.tensor(x) for x in (start, middle, finish, number)]
    c = np.zeros((length, length), complex)
    def close(environment, i):
        return complex(torch.einsum('rs,rs->', environment, cache.right[i+1]).item()/cache.trace.real)
    for i in range(length):
        c[i, i] = close(_left_transfer_torch(cache.left[i], cores[i], number), i)
        environment = _left_transfer_torch(cache.left[i], cores[i], start)
        for j in range(i+1, length):
            value = close(_left_transfer_torch(environment, cores[j], finish), j)
            c[j, i] = value;c[i, j] = value.conjugate()
            if j+1 < length:
                environment = _left_transfer_torch(environment, cores[j], middle)
    return c


@torch.no_grad()
def physical_observables(cores, *, paired=False, J=1., entropy=True):
    """Physical energy, occupation, ZZ, C, and directly contracted S2."""
    from lpdo.collision_lpdo import LocalMeasurements
    cache = LocalMeasurements(cores);length = len(cores);center = (length-1)//2
    c = system_correlation(cores, paired=paired)
    z = np.kron(Z, I2) if paired else Z
    distances = list(range(1, length-center))
    zz = [cache.expectation({center:z, center+r:z}) for r in distances]
    answer = dict(energy=float(4*J*np.trace(c, offset=1).real),
                  particle_number=float(np.trace(c).real), occupations=np.diag(c).real.tolist(),
                  zz_distances=distances, zz_correlations=[float(np.real(v)) for v in zz],
                  trace=float(cache.trace.real), maximum_spatial_bond=max(a.shape[1] for a in cores),
                  maximum_kraus_dimension=max(a.shape[3] for a in cores))
    if entropy:
        answer['entropy'] = density_entropy(cores, fermionic_system=paired)
        if paired:
            answer['joint_entropy'] = density_entropy(cores)
    return answer, c


def maximally_mixed(length, *, device='cpu'):
    a = torch.eye(2, dtype=torch.complex128, device=device).reshape(1, 1, 2, 2)/math.sqrt(2)
    return [a.clone() for _ in range(length)]


@torch.no_grad()
def parity_reorder(joint):
    """Multiply by (-1)^[sum_(i<j) n_bi n_sj], exactly, with MPO bond 2.

    This is the sign of moving all baths after all systems in a fermionic
    Fock basis. The output retains interleaved tensor axes, ready for the
    usual local bath fold. Spatial bonds grow by at most two, without SVD.
    """
    result = []
    for i, a in enumerate(joint):
        l, r, p, k = a.shape
        if p != 4:
            raise ValueError('Expected paired system-bath cores')
        nl = 1 if i == 0 else 2
        nr = 1 if i == len(joint)-1 else 2
        out = a.new_zeros(l, nl, r, nr, 4, k)
        for before in range(nl):
            for s in range(2):
                for b in range(2):
                    after = 0 if nr == 1 else before ^ b
                    out[:, before, :, after, 2*s+b, :] = ((-1)**(before*s))*a[:, :, 2*s+b, :]
        result.append(out.reshape(l*nl, r*nr, 4, k))
    return result


def fermionic_fold(joint):
    result = []
    for a in parity_reorder(joint):
        l, r, _, k = a.shape
        result.append(a.reshape(l, r, 2, 2, k).permute(0, 1, 2, 4, 3).reshape(l, r, 2, 2*k).contiguous())
    return result


@torch.no_grad()
def fermionic_system_purity_raw(joint):
    """Four-layer fermionic partial-trace purity, with one binary parity.

    The environment is only 2*D^4, instead of (2D)^4 from materializing
    the parity-reordered purification. No Gaussian approximation is made.
    """
    env = [joint[0].new_ones(1, 1, 1, 1), None]
    signs = joint[0].new_tensor([1, -1])
    for a in joint:
        cores = [a[:, :, b::2, :] for b in range(2)]
        middle = [None, None]
        for parity in range(2):
            if env[parity] is None:
                continue
            for b, core in enumerate(cores):
                t = torch.einsum('abcd,bfpl->acdfpl', env[parity], core)
                t = torch.einsum('acdfpl,dhql->acfphq', t, core.conj())
                if parity:
                    t *= signs[None, None, None, :, None, None]
                    t *= signs[None, None, None, None, None, :]
                index = parity ^ b
                if middle[index] is None:
                    middle[index] = t
                else:
                    middle[index].add_(t)
        next_env = [None, None]
        for parity in range(2):
            for b, core in enumerate(cores):
                t = torch.einsum('acfphq,cgqk->afphgk', middle[parity], core)
                t = torch.einsum('afphgk,aepk->efgh', t, core.conj())
                index = parity ^ b
                if next_env[index] is None:
                    next_env[index] = t
                else:
                    next_env[index].add_(t)
        env = next_env
    value = sum(e.reshape(()) for e in env)
    if abs(float(value.imag)) > 1e-8*abs(float(value.real)):
        raise FloatingPointError('Complex fermionic system purity')
    return value.real


@torch.no_grad()
def density_entropy(cores, *, fermionic_system=False):
    norm = lpdo_norm_squared_torch(cores)
    # Small bonds use the faster vectorized implementation; large bonds use
    # an algebraically identical sliced contraction with bounded temporaries.
    streaming = (max(max(a.shape[:2]) for a in cores) > 50
                 or max(a.shape[3] for a in cores) > 4)
    if streaming:
        from task1.streaming_purity import purity_raw
        raw = purity_raw(cores, fermionic_system=fermionic_system)
    else:
        raw = fermionic_system_purity_raw(cores) if fermionic_system else density_purity_raw(cores)
    purity = float(raw)/(norm*norm)
    dimension = 2**len(cores) if fermionic_system else math.prod(a.shape[2] for a in cores)
    if not math.isfinite(purity) or purity < (1-1e-7)/dimension or purity > 1+1e-7:
        raise FloatingPointError(f'Unphysical density purity: {purity}')
    return dict(purity=purity, renyi2_nats=-math.log(purity), renyi2_bits=-math.log2(purity),
                trace=norm, method='exact_sliced_four_layer_contraction' if streaming else 'exact_four_layer_contraction',
                subsystem='system_fermionic_reduction' if fermionic_system else 'all_physical_legs')
