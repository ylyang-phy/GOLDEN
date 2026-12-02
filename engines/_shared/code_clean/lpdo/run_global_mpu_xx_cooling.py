"""Selected numerical helpers from the recorded production source."""
from __future__ import annotations

from dataclasses import dataclass, fields

import math

from .gpu_production import GPUProductionConfig

from .mpu_compression import MPU_ALGORITHMS, MPU_OPTIMIZERS

from .mpu_layout import MPU_LAYOUTS

@dataclass(frozen=True)
class GlobalMPUCoolingConfig(GPUProductionConfig):
    rounds: int = 20
    chi_rho: int = 50
    chi_v: int = 2
    time_half_width: float = 2.0
    tau: float = .05
    alpha: float = 1.0
    torch_dtype: str = 'complex128'
    system_jx: float = 1.0
    system_jy: float = 1.0
    system_jz: float = 0.0
    spatial_layout: str = 'paired_supersite'
    spatial_variational_sweeps: int = 2
    spatial_variational_check_interval: int = 1
    spatial_variational_algorithm: str = 'exact_layered_two_site_dmrg_v1'
    spatial_initialization: str = 'zipup_svd_v1'
    relative_cutoff: float = 1e-6
    zipup_oversample_cutoff: float = 1e-7
    mixedness_method: str = 'global_mpu'
    maximum_consecutive_energy_increases: int = 0
    energy_convergence_tolerance: float | None = None
    measure_phases: bool = True
    measure_fidelity: bool = False
    measurement_mode: str = 'full'
    mpu_algorithm: str | None = None
    mpu_optimizer: str = 'polar'
    mpu_polar_sweeps: int = 200
    mpu_polar_als_sweeps: int = 1
    mpu_depth: int = 1
    mpu_layout: str = 'brickwall'
    mpu_iterations: int = 200
    mpu_max_evaluations: int = 600
    mpu_tolerance: float = 1e-6
    mpu_inner_sweeps: int = 8
    mpu_inner_tolerance: float = 1e-8
    mpu_gradient_backend: str = 'mpo'
    mpu_chart_preconditioner: str = 'polar'
    mpu_max_auxiliary_bond: int = 64
    mpu_max_alignment_bond: int = 4096
    mpu_workspace_gib: float = 32.
    mpu_seed: int = 2718

    def __post_init__(self):
        if self.mpu_algorithm is None and self.mpu_optimizer in MPU_OPTIMIZERS:
            object.__setattr__(self, 'mpu_algorithm', MPU_ALGORITHMS[self.mpu_optimizer])

    def validate(self):
        # Validate the unchanged evolution configuration through its existing
        # implementation. The actual serialized strategy remains global_mpu.
        values = {field.name:getattr(self,field.name) for field in fields(GPUProductionConfig)}
        values['mixedness_method'] = 'svd'
        GPUProductionConfig(**values).validate()
        if self.torch_dtype != 'complex128':
            raise ValueError('Global MPU cooling requires complex128')
        if self.mpu_optimizer not in MPU_OPTIMIZERS:
            raise ValueError('mpu_optimizer must be polar or lbfgs')
        if self.mpu_layout not in (*MPU_LAYOUTS,'sequential'):
            raise ValueError(f'mpu_layout must be one of {MPU_LAYOUTS}')
        if (self.mixedness_method != 'global_mpu' or
                self.mpu_algorithm != MPU_ALGORITHMS[self.mpu_optimizer]):
            raise ValueError('The production compressor identity does not match this source')
        if self.spatial_layout != 'paired_supersite' or self.spatial_initialization != 'zipup_svd_v1':
            raise ValueError('Paired supersites and zip-up evolution seeds are required')
        # Portable integration: the shared system_model kernels already
        # support XXZ couplings and fields. XX (Jz=0) remains the default.
        if not isinstance(self.mpu_depth,int) or self.mpu_depth < 1:
            raise ValueError('MPU depth must be a positive number of ordered passes')
        if self.mpu_gradient_backend not in ('mpo','aligned'):
            raise ValueError('Invalid global-gradient backend')
        if self.mpu_chart_preconditioner not in ('none','polar'):
            raise ValueError('Invalid chart preconditioner')
        if self.mpu_optimizer == 'polar' and self.mpu_gradient_backend != 'mpo':
            raise ValueError('Alternating polar compression requires the mpo backend')
        for name in ('mpu_iterations','mpu_max_evaluations','mpu_inner_sweeps',
                     'mpu_polar_sweeps','mpu_polar_als_sweeps',
                     'mpu_max_auxiliary_bond','mpu_max_alignment_bond'):
            if isinstance(getattr(self,name),bool) or not isinstance(getattr(self,name),int) or getattr(self,name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('mpu_tolerance','mpu_inner_tolerance','mpu_workspace_gib'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
