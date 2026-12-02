"""Selected numerical helpers from the recorded production source."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from datetime import datetime, timezone

import hashlib

import json

import math

import os

from pathlib import Path

from typing import Any, Mapping

import numpy as np

import torch

from .system_model import ground_energy_reference

from .physical_density_gpu import ALGORITHM_VERSION as PHYSICAL_ALGORITHM_VERSION

from .reference_physics import FILTER_A, FILTER_B, FILTER_DELTA_A, FILTER_DELTA_B

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def _jsonable(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        if value.numel() != 1:
            return value.detach().cpu().tolist()
        return value.detach().item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value

def atomic_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)

@dataclass(frozen=True)
class GPUProductionConfig:
    L: int = 40
    rounds: int = 10
    chi_rho: int = 200
    chi_v: int = 10
    tau: float = 0.05
    time_half_width: float = 1.0
    alpha: float = 1.0
    # Pauli-matrix convention:
    # H_S = sum_i (Jx XX + Jy YY + Jz ZZ)
    #       + sum_i (hx X + hy Y + hz Z).
    system_jx: float = 1.0
    system_jy: float = 1.0
    system_jz: float = 0.0
    system_hx: float = 0.0
    system_hy: float = 0.0
    system_hz: float = 0.0
    ground_energy_reference: float | None = None
    ground_energy_reference_method: str = "analytic_open_xx"
    filter_a: float = FILTER_A
    filter_b: float = FILTER_B
    filter_delta_a: float = FILTER_DELTA_A
    filter_delta_b: float = FILTER_DELTA_B
    factor_cutoff: float = 1.0e-12
    relative_cutoff: float = 1.0e-7
    mixedness_method: str = "svd"
    two_site_sweeps: int = 1
    two_site_iterations: int = 10
    two_site_tolerance: float = 1.0e-10
    two_site_workspace_gib: float = 16.0
    physical_sweeps: int = 1
    physical_iterations: int = 8
    physical_cg_iterations: int = 12
    physical_cg_tolerance: float = 1.0e-3
    physical_tolerance: float = 2.0e-6
    physical_block_size: int = 0
    physical_workspace_gib: float = 16.0
    physical_jitter: float = 0.01
    physical_seed: int = 2718
    physical_algorithm: str = PHYSICAL_ALGORITHM_VERSION
    hooi_max_sweeps: int = 2
    hooi_relative_tolerance: float = 1.0e-7
    uhlmann_circuit_depth: int = 1
    uhlmann_projector_rank: int = 2
    uhlmann_sweeps: int = 2
    uhlmann_local_iterations: int = 2
    uhlmann_relative_tolerance: float = 1.0e-6
    uhlmann_seed: int = 1234
    correction_time: float = 0.0
    correction_max_step: float = 0.025
    zipup_oversample_factors: tuple[float, ...] = (1.5, 1.25, 1.0)
    zipup_oversample_cutoff: float = 1.0e-7
    zipup_workspace_copies: float = 4.0
    zipup_memory_safety_factor: float = 1.15
    spatial_layout: str = "interleaved"
    spatial_variational_sweeps: int = 0
    spatial_variational_check_interval: int = 0
    spatial_variational_algorithm: str = "stable_one_site_als_v1"
    spatial_initialization: str = "zipup_svd_v1"
    checkpoint_interval: int = 10
    factor_workers: int = 8
    device: str = "cuda:0"
    torch_dtype: str = "complex128"
    cuda_reserve_gib: float = 4.0
    maximum_cuda_fraction: float = 0.92
    measure_phases: bool = False
    measure_fidelity: bool = False
    measurement_mode: str = "full"
    ground_state_bond: int = 128
    fidelity_bond: int = 256
    fidelity_oversample_bond: int = 384
    fidelity_check_bond: int = 512
    fidelity_cutoff: float = 1.0e-7
    maximum_consecutive_energy_increases: int = 1
    energy_convergence_tolerance: float | None = None
    energy_convergence_consecutive_rounds: int = 3

    def validate(self) -> None:
        if self.L < 2 or self.L % 2:
            raise ValueError("L must be an even integer of at least two sites.")
        if self.rounds < 1:
            raise ValueError("The number of rounds must be positive.")
        if self.chi_rho < 1:
            raise ValueError("chi_rho must be positive.")
        # The production driver performs an actual-device memory preflight
        # before every factor.  Do not impose an artificial spatial-bond
        # ceiling here: the adaptive convergence ladder may continue beyond
        # chi_rho=800 whenever the guarded CUDA estimate remains safe.
        if not 1 <= self.chi_v <= 200:
            raise ValueError("chi_v must lie between 1 and the requested cap 200.")
        if self.torch_dtype not in ("complex64", "complex128"):
            raise ValueError("torch_dtype must be complex64 or complex128.")
        target = torch.device(self.device)
        if target.type not in ("cpu", "cuda"):
            raise ValueError("The production path supports CPU or CUDA devices.")
        if target.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("The requested CUDA device is unavailable.")
        if self.checkpoint_interval < 0:
            raise ValueError("checkpoint_interval cannot be negative.")
        if self.factor_workers < 1:
            raise ValueError("factor_workers must be positive.")
        if self.spatial_layout not in ("interleaved", "paired_supersite"):
            raise ValueError(
                "spatial_layout must be 'interleaved' or 'paired_supersite'."
            )
        if (
            int(self.spatial_variational_sweeps) != self.spatial_variational_sweeps
            or self.spatial_variational_sweeps < 0
        ):
            raise ValueError(
                "spatial_variational_sweeps must be a nonnegative integer."
            )
        if (
            int(self.spatial_variational_check_interval)
            != self.spatial_variational_check_interval
            or self.spatial_variational_check_interval < 0
        ):
            raise ValueError(
                "spatial_variational_check_interval must be a nonnegative integer."
            )
        if self.spatial_variational_algorithm not in (
            "stable_one_site_als_v1",
            "exact_layered_two_site_dmrg_v1",
        ):
            raise ValueError("Unsupported spatial variational compression algorithm.")
        if (self.spatial_variational_sweeps > 0
                and self.spatial_variational_algorithm == "exact_layered_two_site_dmrg_v1"
                and self.spatial_initialization != "zipup_svd_v1"):
            raise ValueError("The two-site spatial fitter requires zipup_svd_v1 initialization.")
        if self.maximum_consecutive_energy_increases < 0:
            raise ValueError("maximum_consecutive_energy_increases must be nonnegative (0 disables stopping).")
        if self.energy_convergence_tolerance is not None and (
            not math.isfinite(self.energy_convergence_tolerance)
            or self.energy_convergence_tolerance <= 0.0
        ):
            raise ValueError(
                "energy_convergence_tolerance must be positive and finite."
            )
        if self.energy_convergence_consecutive_rounds < 1:
            raise ValueError("energy_convergence_consecutive_rounds must be positive.")
        if self.mixedness_method not in ("svd", "hooi", "uhlmann_circuit", "two_site", "physical_density"):
            raise ValueError(
                "Unsupported mixedness_method."
            )
        if self.mixedness_method == "physical_density":
            if self.physical_algorithm != PHYSICAL_ALGORITHM_VERSION:
                raise ValueError("Physical optimizer version does not match this source tree")
            if self.spatial_layout != "paired_supersite":
                raise ValueError("Physical density fitting requires paired_supersite")
            for name in ("physical_sweeps", "physical_iterations", "physical_cg_iterations"):
                value = getattr(self,name)
                if isinstance(value,bool) or int(value) != value or value < 1:
                    raise ValueError(f"{name} must be a positive integer")
            if self.physical_block_size not in (0,1,2):
                raise ValueError("physical_block_size must be 0 (auto), 1, or 2")
            for name in ("physical_tolerance", "physical_cg_tolerance", "physical_workspace_gib"):
                if not math.isfinite(getattr(self,name)) or getattr(self,name) <= 0:
                    raise ValueError(f"{name} must be finite and positive")
            if not math.isfinite(self.physical_jitter) or self.physical_jitter < 0:
                raise ValueError("physical_jitter must be finite and nonnegative")
        if self.mixedness_method == "two_site":
            if self.spatial_layout != "paired_supersite":
                raise ValueError("Joint two-site bath compression requires paired_supersite")
            for name, lower in (("two_site_sweeps", 1), ("two_site_iterations", 0)):
                value = getattr(self, name)
                if isinstance(value, bool) or int(value) != value or value < lower:
                    raise ValueError(f"{name} must be an integer >= {lower}")
            if not math.isfinite(self.two_site_tolerance) or self.two_site_tolerance < 0:
                raise ValueError("two_site_tolerance must be finite and nonnegative")
            if not math.isfinite(self.two_site_workspace_gib) or self.two_site_workspace_gib <= 0:
                raise ValueError("two_site_workspace_gib must be finite and positive")
        if self.hooi_max_sweeps < 1:
            raise ValueError("hooi_max_sweeps must be positive.")
        if (
            not math.isfinite(self.hooi_relative_tolerance)
            or self.hooi_relative_tolerance < 0.0
        ):
            raise ValueError("hooi_relative_tolerance must be finite and nonnegative.")
        if self.uhlmann_circuit_depth < 0:
            raise ValueError("uhlmann_circuit_depth must be nonnegative.")
        if self.uhlmann_projector_rank < 1:
            raise ValueError("uhlmann_projector_rank must be positive.")
        if self.uhlmann_sweeps < 0:
            raise ValueError("uhlmann_sweeps must be nonnegative.")
        if self.uhlmann_local_iterations < 1:
            raise ValueError("uhlmann_local_iterations must be positive.")
        if (
            not math.isfinite(self.uhlmann_relative_tolerance)
            or self.uhlmann_relative_tolerance < 0.0
        ):
            raise ValueError(
                "uhlmann_relative_tolerance must be finite and nonnegative."
            )
        if self.measurement_mode not in ("full", "energy_only"):
            raise ValueError("measurement_mode must be either 'full' or 'energy_only'.")
        for name in (
            "ground_state_bond",
            "fidelity_bond",
            "fidelity_oversample_bond",
            "fidelity_check_bond",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive.")
        if self.fidelity_oversample_bond < self.fidelity_bond:
            raise ValueError("fidelity_oversample_bond cannot be below fidelity_bond.")
        if self.fidelity_check_bond < self.fidelity_bond:
            raise ValueError("fidelity_check_bond cannot be below fidelity_bond.")
        if not self.zipup_oversample_factors:
            raise ValueError("At least one zip-up working-bond ratio is required.")
        if 1.0 not in self.zipup_oversample_factors:
            raise ValueError("Zip-up candidates must include K=chi_rho.")
        if any(
            not math.isfinite(value) or value < 1.0
            for value in self.zipup_oversample_factors
        ):
            raise ValueError("Every zip-up working-bond ratio must be >= 1.")
        for name in (
            "tau",
            "time_half_width",
            "alpha",
            "factor_cutoff",
            "relative_cutoff",
            "correction_max_step",
            "zipup_oversample_cutoff",
            "zipup_workspace_copies",
            "zipup_memory_safety_factor",
            "cuda_reserve_gib",
            "maximum_cuda_fraction",
            "fidelity_cutoff",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in (
            "system_jx",
            "system_jy",
            "system_jz",
            "system_hx",
            "system_hy",
            "system_hz",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if not any(
            value != 0.0
            for value in (
                self.system_jx,
                self.system_jy,
                self.system_jz,
                self.system_hx,
                self.system_hy,
                self.system_hz,
            )
        ):
            raise ValueError("At least one system coupling or field must be nonzero.")
        if self.ground_energy_reference is not None and not math.isfinite(
            float(self.ground_energy_reference)
        ):
            raise ValueError("ground_energy_reference must be finite when supplied.")
        if not self.ground_energy_reference_method:
            raise ValueError("ground_energy_reference_method cannot be empty.")
        if self.correction_time != 0.0:
            raise ValueError(
                "Post-channel correction evolution is disabled; "
                "correction_time must be exactly zero."
            )
        if self.zipup_workspace_copies < 1.0:
            raise ValueError("zipup_workspace_copies must be at least one.")
        if self.zipup_memory_safety_factor < 1.0:
            raise ValueError("zipup_memory_safety_factor must be at least one.")
        if not 0.0 < self.maximum_cuda_fraction < 1.0:
            raise ValueError("maximum_cuda_fraction must lie strictly below one.")
        intervals = 2.0 * self.time_half_width / self.tau
        if not np.isclose(intervals, round(intervals)):
            raise ValueError("2*time_half_width must be an integer multiple of tau.")
        if self.torch_dtype == "complex64":
            if self.relative_cutoff < 5.0e-8:
                raise ValueError("complex64 relative_cutoff must be at least 5e-8.")
            if self.zipup_oversample_cutoff < 5.0e-8:
                raise ValueError("complex64 zip-up cutoff must be at least 5e-8.")
            if self.fidelity_cutoff < 5.0e-8:
                raise ValueError("complex64 fidelity cutoff must be at least 5e-8.")

    @property
    def dtype(self) -> torch.dtype:
        return getattr(torch, self.torch_dtype)

    @property
    def factor_count(self) -> int:
        return int(round(2.0 * self.time_half_width / self.tau))

    @property
    def channel_representation(self) -> str:
        if self.spatial_layout == "paired_supersite":
            return "joint_supersite"
        return "joint"

    @property
    def channel_site_count(self) -> int:
        if self.spatial_layout == "paired_supersite":
            return self.L
        return 2 * self.L

    @property
    def correction_steps(self) -> int:
        return 0

    @property
    def correction_step_duration(self) -> float:
        return 0.0

    @property
    def zipup_candidate_bonds(self) -> tuple[int, ...]:
        return tuple(
            sorted(
                {
                    max(self.chi_rho, int(math.ceil(ratio * self.chi_rho)))
                    for ratio in self.zipup_oversample_factors
                },
                reverse=True,
            )
        )

    def simulation_config(self) -> "GPUProductionConfig":
        """Compatibility view used by the shared channel-factor helpers."""

        self.validate()
        return self

    @property
    def fingerprint(self) -> str:
        fingerprint_config = asdict(self)
        if not (self.spatial_variational_sweeps > 0
                and self.spatial_variational_algorithm == "exact_layered_two_site_dmrg_v1"):
            fingerprint_config.pop("spatial_initialization")
        if self.mixedness_method != "physical_density":
            for name in list(fingerprint_config):
                if name.startswith("physical_"):
                    fingerprint_config.pop(name)
        else:
            fingerprint_config["physical_algorithm"] = PHYSICAL_ALGORITHM_VERSION
        if not any(
            float(value) != 0.0
            for value in (self.system_hx, self.system_hy, self.system_hz)
        ):
            # Preserve fingerprints written before onsite fields were added.
            fingerprint_config.pop("system_hx")
            fingerprint_config.pop("system_hy")
            fingerprint_config.pop("system_hz")
        if (
            self.spatial_layout == "interleaved"
            and self.spatial_variational_sweeps == 0
            and self.spatial_variational_check_interval == 0
        ):
            # Preserve every checkpoint fingerprint written before the
            # optional paired-supersite/variational path was introduced.
            fingerprint_config.pop("spatial_layout")
            fingerprint_config.pop("spatial_variational_sweeps")
            fingerprint_config.pop("spatial_variational_check_interval")
            fingerprint_config.pop("spatial_variational_algorithm")
        elif self.spatial_variational_sweeps == 0:
            # A diagnostic check interval cannot affect a non-variational run.
            fingerprint_config.pop("spatial_variational_check_interval")
            fingerprint_config.pop("spatial_variational_algorithm")
        if self.mixedness_method != "two_site":
            for name in ("two_site_sweeps", "two_site_iterations", "two_site_tolerance", "two_site_workspace_gib"):
                fingerprint_config.pop(name)
        if self.mixedness_method == "svd":
            # Preserve fingerprints from checkpoints written before the
            # optional HOOI controls were introduced.  These values cannot
            # affect an SVD trajectory.
            fingerprint_config.pop("mixedness_method")
            fingerprint_config.pop("hooi_max_sweeps")
            fingerprint_config.pop("hooi_relative_tolerance")
            fingerprint_config.pop("uhlmann_circuit_depth")
            fingerprint_config.pop("uhlmann_projector_rank")
            fingerprint_config.pop("uhlmann_sweeps")
            fingerprint_config.pop("uhlmann_local_iterations")
            fingerprint_config.pop("uhlmann_relative_tolerance")
            fingerprint_config.pop("uhlmann_seed")
        elif self.mixedness_method == "hooi":
            fingerprint_config.pop("uhlmann_circuit_depth")
            fingerprint_config.pop("uhlmann_projector_rank")
            fingerprint_config.pop("uhlmann_sweeps")
            fingerprint_config.pop("uhlmann_local_iterations")
            fingerprint_config.pop("uhlmann_relative_tolerance")
            fingerprint_config.pop("uhlmann_seed")
        else:
            fingerprint_config.pop("hooi_max_sweeps")
            fingerprint_config.pop("hooi_relative_tolerance")
            if self.mixedness_method in ("two_site", "physical_density"):
                for name in ("uhlmann_circuit_depth", "uhlmann_projector_rank", "uhlmann_sweeps",
                             "uhlmann_local_iterations", "uhlmann_relative_tolerance", "uhlmann_seed"):
                    fingerprint_config.pop(name)
        # These runtime policies do not alter any evolved tensor, so changing
        # them must remain compatible with durable states. In particular,
        # excluding the newly introduced measurement mode preserves the exact
        # fingerprints written before energy-only measurements were added.
        fingerprint_config.pop("maximum_consecutive_energy_increases")
        fingerprint_config.pop("measurement_mode")
        fingerprint_config.pop("energy_convergence_tolerance")
        fingerprint_config.pop("energy_convergence_consecutive_rounds")
        encoded = json.dumps(
            fingerprint_config, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
