"""Nearest-neighbor MPU circuit products; depth repeats a complete period."""
from numbers import Integral

MPU_LAYOUTS = ('brickwall', 'balanced', 'packaged')


def _length(length):
    if not isinstance(length, Integral) or isinstance(length, bool) or length < 1:
        raise ValueError('A positive integer chain length is required')


def brickwall_layers(length):
    """Disjoint even bonds followed by disjoint odd bonds, zero based."""
    _length(length)
    return [bonds for parity in (0, 1)
            if (bonds := list(range(parity, length-1, 2)))]


def brickwall_bonds(length):
    return [bond for layer in brickwall_layers(length) for bond in layer]


def outside_in_bonds(length):
    """Legacy reflected outside-in traversal; central pairs overlap for odd L."""
    _length(length)
    bonds = []
    left, right = 0, length-2
    while left <= right:
        bonds.append(left)
        if right != left:
            bonds.append(right)
        left += 1
        right -= 1
    return bonds


def bonds_for_layout(length, layout):
    _length(length)
    if layout == 'brickwall':
        return brickwall_bonds(length)
    if layout == 'balanced':
        return outside_in_bonds(length)
    if layout == 'packaged':
        return list(range(length-1))
    raise ValueError(f'layout must be one of {MPU_LAYOUTS}')
