"""Selected numerical helpers from the recorded production source."""
from __future__ import annotations

import torch

import benchmark as b

@torch.no_grad()
def local_svd(source, D=32, K=2):
    out = [a.clone() for a in source]
    for i in range(len(out)-1, 0, -1):
        b._move_left(out, i)
    discarded = []
    for i in range(len(out)-1):
        out[i], out[i+1], loss = b.split_pair(b.pair_tensor(*out[i:i+2]), D, True)
        discarded.append(loss)
    out, kraus = b.truncate_kraus(out, K)
    return out, dict(spatial_discarded=discarded, kraus_discarded=kraus)
