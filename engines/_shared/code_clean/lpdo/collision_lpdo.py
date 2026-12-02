"""CPU/CUDA LPDO evolution and local measurements for reset collisions.

No full system unitary or density matrix is formed during evolution.
Kraus maps enlarge only the local purification index. Spatial MPO application
uses the existing exact-layered two-site variational compressor.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from .collision_models import (CollisionConfig, I, N, X, Y, Z, boundary_kraus,
                               brickwork_mpo, rydberg_gates, xxz_gate, xxz_schedule)
from .gpu_lpdo import (
    _left_transfer_torch, _right_transfer_torch,
    attach_paired_zero_baths_torch, compress_local_mixedness_torch,
    numpy_cores_to_torch, product_lpdo_torch, trace_paired_baths_torch,
    variational_compress_mpo_two_site_torch,
)


def to_numpy(tensor):
    return tensor.detach().cpu().resolve_conj().numpy()


class LocalMeasurements:
    """Reuse norm environments; contract Kraus legs locally, even for dense QA."""
    def __init__(self, cores):
        self.cores = cores
        self.left = [torch.ones((1, 1), dtype=cores[0].dtype, device=cores[0].device)]
        for core in cores:
            self.left.append(_left_transfer_torch(self.left[-1], core))
        self.right = [None] * (len(cores) + 1)
        self.right[-1] = torch.ones_like(self.left[0])
        for i in range(len(cores) - 1, -1, -1):
            self.right[i] = _right_transfer_torch(self.right[i + 1], cores[i])
        self.trace = complex(self.left[-1][0, 0].item())
        if not math.isfinite(self.trace.real) or self.trace.real <= 0:
            raise FloatingPointError("Nonpositive/nonfinite LPDO norm")

    def tensor(self, array):
        return torch.as_tensor(array, dtype=self.cores[0].dtype, device=self.cores[0].device)

    def rdm(self, sites):
        """Reduced density, ket indices first; sites must be ascending and unique.

        Intended for one/two-site observables. All sites may be requested only
        in small-system validation. No exponential product of Kraus legs is
        ever materialized (unlike constructing the full purification matrix).
        """
        sites = tuple(sites)
        if not sites or sites != tuple(sorted(set(sites))) or sites[0] < 0 or sites[-1] >= len(self.cores):
            raise ValueError("RDM sites must be nonempty, ordered, unique and valid")
        env = self.left[sites[0]][:, :, None, None]
        for site in range(sites[0], sites[-1] + 1):
            core = self.cores[site]
            partial = torch.einsum("abij,arpk->brijpk", env, core)
            if site in sites:
                env = torch.einsum("brijpk,bsqk->rsipjq", partial, core.conj())
                r, s, i, p, j, q = env.shape
                env = env.reshape(r, s, i * p, j * q)
            else:
                env = torch.einsum("brijpk,bspk->rsij", partial, core.conj())
        return torch.einsum("rsij,rs->ij", env, self.right[sites[-1] + 1]) / self.trace.real

    def expectation(self, operators):
        if not operators:
            return 1.0
        first, last = min(operators), max(operators)
        env = self.left[first]
        for site in range(first, last + 1):
            operator = self.tensor(operators[site]) if site in operators else None
            env = _left_transfer_torch(env, self.cores[site], operator)
        value = torch.einsum("rs,rs->", env, self.right[last + 1]).item() / self.trace.real
        tolerance = 2e-5 if self.cores[0].dtype == torch.complex64 else 1e-9
        if not np.isfinite(value) or abs(value.imag) > tolerance * max(1, abs(value.real)):
            raise FloatingPointError("Non-real/nonfinite Hermitian expectation")
        return float(value.real)


@torch.no_grad()
def apply_local_kraus(cores, site, matrices):
    """F[mu,out,in] appends mu to q; it is never coherently summed."""
    result = list(cores)
    core = cores[site]
    f = torch.as_tensor(matrices, dtype=core.dtype, device=core.device)
    output = torch.einsum("api,lriq->lrpqa", f, core)
    result[site] = output.reshape(core.shape[0], core.shape[1], f.shape[1], -1).contiguous()
    return result


@dataclass
class PhaseResult:
    phase: str
    state: list
    spatial: list
    kraus: object | None
    reset_sites: tuple
    bath_probabilities: dict
    currents: dict


@dataclass(frozen=True)
class JointCollisionCompressionDiagnostic:
    """Joint fits have physical bounds, not sequential local SVD losses."""
    method: str
    sweeps_completed: int
    physical_fidelity_lower_bound: float
    trace_distance_upper_bound: float
    accumulated_bures_angle: float
    kraus_cuts: tuple
    raw_kraus_spectra: tuple
    two_site_details: dict
    local_kraus_discarded_weights_applicable: bool = False
    kraus_spectrum_semantics: str = "optimized_local_kraus_spectrum_after_joint_two_site_compression"


class CollisionLPDO:
    def __init__(self, config: CollisionConfig):
        config.validate()
        self.config = config
        self.device = torch.device(config.device)
        self.dtype = getattr(torch, config.dtype)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Only CPU and CUDA devices are supported")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable on this node")
        bits = tuple(i % 2 if config.initial_state == "neel" else 0 for i in range(config.L))
        self.state = product_lpdo_torch(bits, device=self.device, dtype=self.dtype)
        if config.initial_state == "mixed":
            self.state = [(torch.eye(2, dtype=self.dtype, device=self.device) / math.sqrt(2)).reshape(1, 1, 2, 2)
                          for _ in range(config.L)]
        self.layers = {}
        if config.model == "xxz_reset":
            gate = xxz_gate(config)
            self.current_operator = gate.conj().T @ np.kron(I, Z) @ gate - np.kron(I, Z)
            self.boundaries = {side: boundary_kraus(config, side) for side in ("left", "right")}
            for phase in ("A", "B"):
                bonds, _ = xxz_schedule(config.L, phase)
                self.layers[phase] = self._mpo(2, {i: gate for i in bonds}) if bonds else None
        else:
            gates, interaction = rydberg_gates(config)
            self.interaction = torch.as_tensor(interaction, dtype=self.dtype, device=self.device)
            for start in (0, 1):
                selected = {i: gates[i] for i in range(start, config.L - 1, 2)}
                self.layers[start] = self._mpo(4, selected) if selected else None

    def _mpo(self, physical, gates):
        return numpy_cores_to_torch(brickwork_mpo(self.config.L, physical, gates),
                                    device=self.device, dtype=self.dtype)

    def _apply_layer(self, state, layer):
        if layer is None:
            return state, None
        result, diagnostic = variational_compress_mpo_two_site_torch(
            state, layer, max_bond=self.config.chi_spatial, sweeps=self.config.spatial_sweeps,
            relative_cutoff=self.config.cutoff, global_check=True)
        if not diagnostic.accepted:
            raise FloatingPointError("No spatial variational sweep was accepted")
        return result, diagnostic

    def _trace_baths(self, joint):
        """Trace/compress the paired baths; isolated hook for local prototypes."""
        c = self.config
        if c.mixedness_method == "two_site":
            # Exact trace only: append the bath label to the local auxiliary
            # leg. The same generic compression also handles XXZ boundaries.
            folded = []
            for core in joint:
                left, right, physical, q = core.shape
                if physical != 4:
                    raise ValueError("Rydberg bath folding requires paired qubit supersites")
                folded.append(core.reshape(left, right, 2, 2, q).permute(0, 1, 2, 4, 3)
                              .reshape(left, right, 2, 2*q).contiguous())
            return self._compress_joint_auxiliary(folded)
        return trace_paired_baths_torch(
            joint, max_v=c.chi_kraus, relative_cutoff=c.cutoff,
            mixedness_method=c.mixedness_method, hooi_max_sweeps=c.hooi_max_sweeps,
            hooi_relative_tolerance=c.hooi_relative_tolerance)

    def _compress_joint_auxiliary(self, state):
        """Jointly fit current canonical pairs, with no dense-chain objects."""
        from .two_site_kraus import compress_two_site_kraus
        from .two_site_cooling import kraus_spectra

        c = self.config
        # Independent spectra are observations, not proposed local truncations.
        # A joint fit can redistribute these ranks; a local cap-limited flag
        # has no meaning for either the raw or optimized spectrum.
        before = tuple(dict(cut, cap_limited=None) for cut in kraus_spectra(state, c.cutoff))
        result, details = compress_two_site_kraus(
            state, max_spatial=c.chi_spatial, max_kraus=c.chi_kraus,
            relative_cutoff=c.cutoff, sweeps=c.two_site_sweeps,
            local_iterations=c.two_site_iterations, tolerance=c.two_site_tolerance,
            max_workspace_bytes=int(c.two_site_workspace_gib * 1024**3),
            stop_on_exact=True)
        after = tuple(dict(cut, cap_limited=None) for cut in kraus_spectra(result, c.cutoff))
        angle = min(math.pi/2, sum(math.acos(math.sqrt(min(1., max(0., event["fidelity_lower_bound"]))))
                                  for event in details["pairs"]))
        lower = math.cos(angle)**2
        diagnostic = JointCollisionCompressionDiagnostic(
            method="two_site", sweeps_completed=details["completed_sweeps"],
            physical_fidelity_lower_bound=lower, trace_distance_upper_bound=math.sin(angle),
            accumulated_bures_angle=angle, kraus_cuts=after, raw_kraus_spectra=before,
            two_site_details=details)
        return result, diagnostic

    @torch.no_grad()
    def cycle(self):
        c = self.config
        if c.model == "xxz_reset":
            for phase in ("A", "B"):
                bonds, boundaries = xxz_schedule(c.L, phase)
                pre = LocalMeasurements(self.state)
                currents = {i: float(np.trace(to_numpy(pre.rdm((i, i + 1))) @ self.current_operator).real)
                            for i in bonds}
                state, spatial = self._apply_layer(self.state, self.layers[phase])
                probabilities, reset_sites = {}, []
                for side in boundaries:
                    site = 0 if side == "left" else c.L - 1
                    f = self.boundaries[side]
                    pre_reset = LocalMeasurements(state)
                    probabilities[site] = pre_reset.expectation({site: f[1].conj().T @ f[1]})
                    state = apply_local_kraus(state, site, f)
                    reset_sites.append(site)
                diagnostic = None
                if reset_sites:
                    if c.mixedness_method == "two_site":
                        state, diagnostic = self._compress_joint_auxiliary(state)
                    else:
                        state, diagnostic = compress_local_mixedness_torch(
                            state, max_mixedness=c.chi_kraus, relative_cutoff=c.cutoff,
                            mixedness_method=c.mixedness_method, hooi_max_sweeps=c.hooi_max_sweeps,
                            hooi_relative_tolerance=c.hooi_relative_tolerance)
                self.state = state
                yield PhaseResult(phase, state, [spatial] if spatial else [], diagnostic,
                                  tuple(reset_sites), probabilities, currents)
        else:
            joint = attach_paired_zero_baths_torch(self.state)
            spatial = []
            for _ in range(c.substeps):
                for start in (0, 1):
                    joint, diagnostic = self._apply_layer(joint, self.layers[start])
                    if diagnostic is not None:
                        spatial.append(diagnostic)
                # The same baths remain attached throughout all substeps.
                joint = [torch.einsum("pi,lriq->lrpq", self.interaction, core).contiguous() for core in joint]
            pre_reset = LocalMeasurements(joint)
            probabilities = {i: pre_reset.expectation({i: np.kron(I, N)}) for i in range(c.L)}
            self.state, diagnostic = self._trace_baths(joint)
            yield PhaseResult("collision", self.state, spatial, diagnostic,
                              tuple(range(c.L)), probabilities, {})


@torch.no_grad()
def measure_collision(state, config):
    cache = LocalMeasurements(state)
    one = np.stack([to_numpy(cache.rdm((i,))) for i in range(config.L)])
    pairs = np.stack([to_numpy(cache.rdm((i, i + 1))) for i in range(config.L - 1)])
    xyz = np.array([[np.trace(rho @ pauli).real for pauli in (X, Y, Z)] for rho in one])
    if config.model == "xxz_reset":
        bond = np.kron(X, X) + np.kron(Y, Y) + config.delta * np.kron(Z, Z)
        energy = sum(np.trace(rho @ bond).real for rho in pairs)
    else:
        energy = config.omega * xyz[:, 0].sum() + config.V * sum(np.trace(rho @ np.kron(N, N)).real for rho in pairs)
    center = (config.L - 1) // 2
    distances = np.arange(1, min(8, config.L - 1 - center) + 1)
    zz = np.array([cache.expectation({center: Z, center + int(r): Z}) for r in distances])
    edge_distances = np.arange(1, min(8, config.L - 1) + 1)
    edge_zz = np.array([cache.expectation({0: Z, int(r): Z}) for r in edge_distances])
    return dict(trace=cache.trace.real, trace_imaginary=cache.trace.imag,
                energy=float(energy), energy_density=float(energy / config.L),
                xyz=xyz, occupations=(1 - xyz[:, 2]) / 2,
                center=center, distances=distances, zz=zz,
                zz_connected=zz - xyz[center, 2] * xyz[center + distances, 2],
                edge_distances=edge_distances, edge_zz=edge_zz,
                one_site_rdms=one, two_site_rdms=pairs,
                max_spatial=max(int(core.shape[1]) for core in state),
                max_kraus=max(int(core.shape[3]) for core in state))
