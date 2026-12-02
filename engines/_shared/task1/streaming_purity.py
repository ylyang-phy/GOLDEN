"""Exact purity contractions with physical/Kraus indices summed in slices.

Every contraction temporary has at most four spatial indices. This avoids
the p^2 K D^4 temporaries of the fully vectorized four-layer contraction.
The work still scales as O(L p^2 K D^5), with no rank truncation or sampling.
"""
import torch


def _first_pair(env, ket, bra):
    # env[a,b,c,d] -> middle[a,c,f,h]; the common Kraus index is summed.
    result = None
    for k in range(ket.shape[-1]):
        temp = torch.einsum('abcd,bf->acdf', env, ket[:, :, k])
        value = torch.einsum('acdf,dh->acfh', temp, bra[:, :, k].conj())
        if result is None:
            result = value
        else:
            result.add_(value)
    return result


def _second_pair(middle, ket, bra):
    # middle[a,c,f,h] -> next[e,f,g,h].
    result = None
    for k in range(ket.shape[-1]):
        temp = torch.einsum('acfh,cg->afgh', middle, ket[:, :, k])
        value = torch.einsum('afgh,ae->efgh', temp, bra[:, :, k].conj())
        if result is None:
            result = value
        else:
            result.add_(value)
    return result


def _add(slots, index, value, sign=1):
    if slots[index] is None:
        slots[index] = value if sign == 1 else value.neg_()
    else:
        slots[index].add_(value, alpha=sign)


@torch.no_grad()
def purity_raw(cores, *, fermionic_system=False):
    """Return unnormalized Tr(rho^2), including the fermionic trace sign.

    For a fermionic system reduction, the two parity environments encode
    the same swap sign as an exact Jordan-Wigner reorder followed by tracing
    baths. No definite global parity of the input is required.
    """
    if not cores:
        raise ValueError('Empty purification')
    if fermionic_system and any(a.shape[2] != 4 for a in cores):
        raise ValueError('Fermionic reduction requires system-bath supersites')
    env = [cores[0].new_ones(1, 1, 1, 1)]
    if fermionic_system:
        env.append(None)
    # Tr[(AA†)^2] = Tr[(A†A)^2]; use the smaller local physical dimension
    # for an ordinary purity. A fermionic partial trace must retain its axes.
    transpose = not fermionic_system and sum(a.shape[2]**2*a.shape[3] for a in cores) > sum(
        a.shape[3]**2*a.shape[2] for a in cores)
    for original in cores:
        a = original.transpose(2, 3) if transpose else original
        physical = 2 if fermionic_system else a.shape[2]
        baths = 2 if fermionic_system else 1
        following = [None] * len(env)
        for p in range(physical):
            for q in range(physical):
                middle = [None] * len(env)
                for parity, environment in enumerate(env):
                    if environment is None:
                        continue
                    sign = -1 if fermionic_system and parity and (p+q) % 2 else 1
                    for b in range(baths):
                        ket = a[:, :, baths*p+b, :]
                        bra = a[:, :, baths*q+b, :]
                        _add(middle, parity ^ b, _first_pair(environment, ket, bra), sign)
                for parity, intermediate in enumerate(middle):
                    if intermediate is None:
                        continue
                    for b in range(baths):
                        ket = a[:, :, baths*q+b, :]
                        bra = a[:, :, baths*p+b, :]
                        _add(following, parity ^ b, _second_pair(intermediate, ket, bra))
                del middle, intermediate
        env = following
        del environment
    value = sum(e.reshape(()) for e in env if e is not None)
    if not bool(torch.isfinite(value)) or float(value.real) < 0:
        raise FloatingPointError('Nonfinite or negative purity')
    if abs(float(value.imag)) > 1e-8 * abs(float(value.real)):
        raise FloatingPointError('Complex purity')
    return value.real
