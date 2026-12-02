"""Physics used by the referenced L=40 trajectory-convergence figure.

The provenance is
``results/repeated_interaction_cooling/xxz/l40_t2_u1_trajectory_convergence/``.  Keeping these values in
one module prevents an MPDO convergence queue from silently inheriting a
different exploratory filter.
"""

FILTER_A = 5.0
FILTER_B = 0.25
FILTER_DELTA_A = 1.0
FILTER_DELTA_B = 0.125

TIME_HALF_WIDTH = 2.0
TAU = 0.05
INTERACTION_SCALE = 1.0

SYSTEM_MODEL = "xxz"
SYSTEM_J = 1.0
SYSTEM_DELTA = 0.0
SYSTEM_G = 0.0
SYSTEM_H = 0.0
SYSTEM_HAMILTONIAN = "sum_i (X_i X_{i+1} + Y_i Y_{i+1})"
BATH_HAMILTONIAN = "0"
INTERACTION_HAMILTONIAN = "Re[f(t)] sum_i Z_i^S X_i^B + Im[f(t)] sum_i Z_i^S Y_i^B"

REFERENCE_FIGURE = (
    "results/repeated_interaction_cooling/xxz/l40_t2_u1_trajectory_convergence/figs/"
    "xxz_l40_t2_chi40_n8_paired_energy.pdf"
)
REFERENCE_DATA = (
    "results/repeated_interaction_cooling/xxz/l40_t2_u1_trajectory_convergence/"
    "l40_n20_chi40_u1_trajectory_paired_alpha1_bath0_t2_results.npz"
)


__all__ = (
    "BATH_HAMILTONIAN",
    "FILTER_A",
    "FILTER_B",
    "FILTER_DELTA_A",
    "FILTER_DELTA_B",
    "INTERACTION_HAMILTONIAN",
    "INTERACTION_SCALE",
    "REFERENCE_DATA",
    "REFERENCE_FIGURE",
    "SYSTEM_DELTA",
    "SYSTEM_G",
    "SYSTEM_H",
    "SYSTEM_HAMILTONIAN",
    "SYSTEM_J",
    "SYSTEM_MODEL",
    "TAU",
    "TIME_HALF_WIDTH",
)
