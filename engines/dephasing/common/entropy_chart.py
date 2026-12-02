"""Exact value/gradient for the IPD Hermitian exponential chart.

The fixed input reshape is made once per pair. A Hermitian spectral formula
evaluates exp(iH) and its Frechet adjoint without a generic matrix-exponential
backward. sinc gives the continuous, stable limit at coincident eigenvalues.
This is the same chart, Renyi-2 objective and real parameter gradient.
"""
import math
import torch


class EntropyChart:
    def __init__(self,theta):
        self.shape=tuple(theta.shape)
        l,s,a,r,t,b=self.shape
        self.n=a*b
        self.flat=theta.permute(0,1,3,4,2,5).reshape(l*s*r*t,a*b).contiguous()

    @torch.no_grad()
    def evaluate(self,x):
        l,s,a,r,t,b=self.shape
        z=torch.as_tensor(x,device=self.flat.device,dtype=torch.float64).reshape(self.n,self.n)
        h=(z+z.T)/2+.5j*(z-z.T)
        lam,v=torch.linalg.eigh(h)
        phase=torch.exp(1j*lam)
        u=(v*phase)@v.mH
        rotated=self.flat@u
        matrix=rotated.reshape(l,s,r,t,a,b).permute(0,1,4,2,3,5).reshape(l*s*a,r*t*b)
        left=matrix.shape[0]<matrix.shape[1]
        gram=matrix@matrix.mH if left else matrix.mH@matrix
        purity=gram.abs().square().sum()
        norm=matrix.abs().square().sum()
        loss=-torch.log(purity/norm.square())
        product=gram@matrix if left else matrix@gram
        dm=4*matrix/norm-4*product/purity
        df=dm.reshape(l,s,a,r,t,b).permute(0,1,3,4,2,5).reshape(self.flat.shape)
        du=self.flat.mH@df
        divided=1j*torch.exp(.5j*(lam[:,None]+lam[None,:]))*torch.sinc((lam[:,None]-lam[None,:])/(2*math.pi))
        dh=v@(divided.conj()*(v.mH@du@v))@v.mH
        dz=.5*(dh.real+dh.real.T+dh.imag-dh.imag.T)
        return loss,dz.reshape(-1),u
