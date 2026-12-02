"""Fixed-target global purification fit; no dense density matrix is formed."""
from dataclasses import dataclass
from functools import partial
import math
from ._kernels.isometry_alternating_polar import fit_alternating_polar
from ._kernels.cached_brickwall_pass import gate_pass
from ._kernels.global_mpu_variational_als import candidate_two_site_sweep


@dataclass(frozen=True)
class CompressionOptions:
    D: int = 8
    K: int = 4
    cycles: int = 100
    tolerance: float = 1e-8
    max_auxiliary_bond: int = 256
    workspace_gib: float = 2.
    seed: int = 2718
    mpu_periods: int = 1

    def validate(self):
        for name in ("D", "K", "cycles", "max_auxiliary_bond", "mpu_periods"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.workspace_gib) or self.workspace_gib <= 0:
            raise ValueError("workspace_gib must be positive and finite")
        if not math.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be nonnegative and finite")


def compress(source, options=None, *, progress=None, cached=True):
    """Return (normalized LPDO B, circuit V, diagnostics).

    Minimize ||A - B V†||_F² / ||A||_F² with the target A fixed.
    V = U E is isometric. E is fixed by initialization; the nearest-neighbor
    gates of U and B are alternately optimized. One brick-wall period means
    an even-bond row followed by an odd-bond row. No autograd is required.
    The unnormalized candidate norm is retained in diagnostics, since the
    returned B is normalized only after solving. The target is never changed.
    """
    options = options or CompressionOptions()
    options.validate()
    if options.mpu_periods == 2:
        from ._kernels.two_period_polar import fit
        return fit(source,max_spatial=options.D,max_kraus=options.K,sweeps=options.cycles,
            tolerance=options.tolerance,seed=options.seed,
            max_auxiliary_bond=options.max_auxiliary_bond,
            max_workspace_bytes=int(options.workspace_gib*2**30),progress=progress)
    b, circuit, info = fit_alternating_polar(
        source, max_spatial=options.D, max_kraus=options.K, depth=options.mpu_periods,
        sweeps=options.cycles, als_sweeps=1, max_evaluations=2*options.cycles+1,
        tolerance=options.tolerance, inner_tolerance=1e-10, seed=options.seed,
        max_auxiliary_bond=options.max_auxiliary_bond,
        max_workspace_bytes=int(options.workspace_gib*2**30), progress=progress,
        svd_driver="gesvd", stationarity_policy="final",
        gate_updater=partial(gate_pass, absorb_embeddings=True) if cached else None,
        candidate_updater=partial(candidate_two_site_sweep, reuse_forward_environments=True) if cached else None)
    row_cached = cached and options.mpu_periods == 1
    info.update(optimizer="polar", mpu_layout="brickwall", mpu_depth=options.mpu_periods,
                mpu_gate_rows=2*options.mpu_periods,
                cached_environments=row_cached, embeddings_absorbed=row_cached,
                reused_als_environments=cached,
                gate_environment_backend='cached_disjoint_rows' if row_cached else 'exact_prefix_suffix')
    if row_cached:
        info['limitation'] = info['limitation'].replace(
            'Whole-chain gate environments have quadratic chain-length overhead at fixed depth.',
            'Cached gate environments advance along the chain without repeated whole-chain scans.')
    if info.get("numerical_failure") is not None:
        raise FloatingPointError(info["numerical_failure"])
    return b, circuit, info
