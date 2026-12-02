"""Analytic complex gradient of spatial Renyi-2 entropy.

The Hermitian Gram matrix appears twice in generic matrix-product backward.
Combining these equal contributions removes one cubic product and its buffer.
"""
import torch


class _Renyi2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix):
        left = matrix.shape[0] < matrix.shape[1]
        gram = matrix @ matrix.mH if left else matrix.mH @ matrix
        purity = gram.abs().square().sum()
        norm = matrix.abs().square().sum()
        ctx.left = left
        ctx.save_for_backward(matrix, gram, purity, norm)
        return -torch.log(purity/norm.square())

    @staticmethod
    def backward(ctx, gradient):
        matrix, gram, purity, norm = ctx.saved_tensors
        product = gram @ matrix if ctx.left else matrix @ gram
        return gradient * (4*matrix/norm - 4*product/purity)


def entropy2(matrix):
    return _Renyi2.apply(matrix)
