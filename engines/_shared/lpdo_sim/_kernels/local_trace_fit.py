"""Numerical kernels selected from the validated LPDO implementation."""

from __future__ import annotations

import torch

@torch.no_grad()
def _move_right(cores, site):
    a = cores[site]
    l, r, d, k = a.shape
    q, transfer = torch.linalg.qr(a.permute(0, 2, 3, 1).reshape(l*d*k, r))
    cores[site] = q.reshape(l, d, k, -1).permute(0, 3, 1, 2).contiguous()
    cores[site+1] = torch.einsum("ab,brpk->arpk", transfer, cores[site+1])


@torch.no_grad()
def _move_left(cores, site):
    a = cores[site]
    l, r, d, k = a.shape
    q, transfer = torch.linalg.qr(a.reshape(l, -1).mH)
    cores[site] = q.mH.reshape(-1, r, d, k).contiguous()
    cores[site-1] = torch.einsum("lrpk,ra->lapk", cores[site-1], transfer.mH)

