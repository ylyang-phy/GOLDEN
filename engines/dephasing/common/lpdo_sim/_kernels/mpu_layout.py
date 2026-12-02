"""Numerical kernels selected from the validated LPDO implementation."""

from __future__ import annotations

from numbers import Integral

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

