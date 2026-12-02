"""Selected numerical helpers from the recorded production source."""
from __future__ import annotations

from dataclasses import dataclass, fields

import math

import numpy as np

import torch

from .gpu_production import GPUProductionConfig

from .mpu_compression import MPU_OPTIMIZERS

from .mpu_layout import MPU_LAYOUTS

from .run_global_mpu_xx_cooling import GlobalMPUCoolingConfig

PROTOCOLS = ('bulk_xxz', 'boundary_xxz', 'boundary_tfim')

COMPRESSORS = ('global_mpu', 'svd', 'frobenius')

@dataclass(frozen=True)
class Settings:
    protocol: str = 'bulk_xxz'
    L: int = 40
    rounds: int = 20
    D: int = 50
    K: int = 2
    compression: str = 'global_mpu'
    device: str = 'cuda:0'
    dtype: str = 'complex128'
    spatial_sweeps: int = 2
    cutoff: float = 1e-6
    zipup_cutoff: float = 1e-7
    workspace_gib: float = 32.
    mpu_depth: int = 1
    mpu_layout: str = 'brickwall'
    mpu_optimizer: str = 'polar'
    mpu_polar_sweeps: int = 200
    mpu_polar_als_sweeps: int = 1
    mpu_iterations: int = 200
    mpu_max_evaluations: int = 600
    mpu_tolerance: float = 1e-6
    mpu_inner_sweeps: int = 8
    mpu_inner_tolerance: float = 1e-8
    mpu_max_auxiliary_bond: int = 64
    frobenius_sweeps: int = 1
    frobenius_iterations: int = 8
    frobenius_cg_iterations: int = 12
    frobenius_cg_tolerance: float = 1e-3
    frobenius_tolerance: float = 2e-6
    seed: int = 2718
    cpu_threads: int = 1
    factor_workers: int = 8
    checkpoint_interval: int = 10
    cuda_reserve_gib: float = 4.
    maximum_cuda_fraction: float = .92
    time_half_width: float = 2.
    tau: float = .05
    alpha: float = 1.
    jx: float = 1.
    jy: float = 1.
    jz: float = 0.
    hx: float = 0.
    hy: float = 0.
    hz: float = 0.
    filter_a: float = 5.
    filter_b: float = .25
    filter_delta_a: float = 1.
    filter_delta_b: float = .125
    ground_energy: float | None = None
    ground_state_bond: int = 128
    delta: float = .5
    lam: float = 1.3
    z: str = '1'
    w: str = '0.4'
    tfim_J: float = .1
    tfim_g: float = .2
    tfim_h_bath: float = .3
    tfim_theta: float = .2
    tfim_layers: int = 4

    def validate(self):
        if self.protocol not in PROTOCOLS or self.compression not in COMPRESSORS:
            raise ValueError('Unknown protocol or compression method')
        if self.mpu_optimizer not in MPU_OPTIMIZERS:
            raise ValueError('mpu_optimizer must be polar or lbfgs')
        if self.mpu_layout not in (*MPU_LAYOUTS,'sequential'):
            raise ValueError(f'mpu_layout must be one of {MPU_LAYOUTS}')
        if self.dtype != 'complex128':
            raise ValueError('This package requires complex128; it never lowers precision')
        for key in ('L','rounds','D','K','spatial_sweeps','mpu_depth','mpu_iterations',
                    'mpu_max_evaluations','mpu_inner_sweeps','mpu_max_auxiliary_bond',
                    'mpu_polar_sweeps','mpu_polar_als_sweeps',
                    'frobenius_sweeps','frobenius_iterations','frobenius_cg_iterations',
                    'cpu_threads','factor_workers','ground_state_bond','tfim_layers'):
            value = getattr(self,key)
            if isinstance(value,bool) or not isinstance(value,int) or value < 1:
                raise ValueError(f'{key} must be a positive integer')
        if self.L < 2 or (self.protocol == 'bulk_xxz' and self.L % 2):
            raise ValueError('L must be >= 2 and even for the bulk runner')
        if self.protocol == 'boundary_tfim' and self.K < 2:
            raise ValueError('The TFIM maximally mixed seed requires K >= 2')
        for field in fields(self):
            value = getattr(self,field.name)
            if isinstance(value,float) and not math.isfinite(value):
                raise ValueError(f'{field.name} must be finite')
        for key in ('workspace_gib','mpu_tolerance','mpu_inner_tolerance',
                    'frobenius_cg_tolerance','frobenius_tolerance','time_half_width','tau'):
            if getattr(self,key) <= 0:
                raise ValueError(f'{key} must be positive')
        if not 0 <= self.cutoff < 1 or not 0 <= self.zipup_cutoff < 1:
            raise ValueError('SVD cutoffs must be in [0,1)')
        if not 0 < self.maximum_cuda_fraction <= 1 or self.cuda_reserve_gib < 0:
            raise ValueError('Invalid CUDA memory settings')
        if self.checkpoint_interval < 0:
            raise ValueError('checkpoint_interval must be nonnegative')
        device = torch.device(self.device)
        if device.type not in ('cpu','cuda'):
            raise ValueError('Use cuda:N, or cpu for small validation runs')
        for name in ('z','w'):
            if not np.isfinite(complex(getattr(self,name))):
                raise ValueError('Boundary spinors must be finite')

def bulk_config(c):
    common = dict(L=c.L,rounds=c.rounds,chi_rho=c.D,chi_v=c.K,device=c.device,
        torch_dtype=c.dtype,tau=c.tau,time_half_width=c.time_half_width,alpha=c.alpha,
        system_jx=c.jx,system_jy=c.jy,system_jz=c.jz,
        system_hx=c.hx,system_hy=c.hy,system_hz=c.hz,
        filter_a=c.filter_a,filter_b=c.filter_b,filter_delta_a=c.filter_delta_a,
        filter_delta_b=c.filter_delta_b,ground_energy_reference=c.ground_energy,
        ground_state_bond=c.ground_state_bond,spatial_layout='paired_supersite',
        spatial_variational_sweeps=c.spatial_sweeps,spatial_variational_check_interval=1,
        spatial_variational_algorithm='exact_layered_two_site_dmrg_v1',
        spatial_initialization='zipup_svd_v1',relative_cutoff=c.cutoff,
        zipup_oversample_cutoff=c.zipup_cutoff,zipup_oversample_factors=(1.5,1.25,1.),
        factor_workers=c.factor_workers,checkpoint_interval=c.checkpoint_interval,
        cuda_reserve_gib=c.cuda_reserve_gib,maximum_cuda_fraction=c.maximum_cuda_fraction,
        maximum_consecutive_energy_increases=0,energy_convergence_tolerance=None,
        measure_phases=True,measure_fidelity=False,measurement_mode='full',correction_time=0.)
    if c.ground_energy is not None:
        common['ground_energy_reference_method'] = 'user_supplied'
    if c.compression == 'global_mpu':
        return GlobalMPUCoolingConfig(**common,mpu_depth=c.mpu_depth,mpu_layout=c.mpu_layout,
            mpu_optimizer=c.mpu_optimizer,mpu_polar_sweeps=c.mpu_polar_sweeps,
            mpu_polar_als_sweeps=c.mpu_polar_als_sweeps,
            mpu_iterations=c.mpu_iterations,mpu_max_evaluations=c.mpu_max_evaluations,
            mpu_tolerance=c.mpu_tolerance,mpu_inner_sweeps=c.mpu_inner_sweeps,
            mpu_inner_tolerance=c.mpu_inner_tolerance,
            mpu_max_auxiliary_bond=c.mpu_max_auxiliary_bond,mpu_workspace_gib=c.workspace_gib,
            mpu_seed=c.seed,mpu_gradient_backend='mpo',mpu_chart_preconditioner='polar')
    return GPUProductionConfig(**common,
        mixedness_method='svd' if c.compression=='svd' else 'physical_density',
        physical_sweeps=c.frobenius_sweeps,physical_iterations=c.frobenius_iterations,
        physical_cg_iterations=c.frobenius_cg_iterations,
        physical_cg_tolerance=c.frobenius_cg_tolerance,
        physical_tolerance=c.frobenius_tolerance,physical_block_size=2,
        physical_workspace_gib=c.workspace_gib,physical_seed=c.seed)
