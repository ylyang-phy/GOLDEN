# Figure 5: Gibbs sampling

L=40, initial maximally mixed state and `H_S = sum ZZ + 1.05 sum X + 0.5 sum Z` (Pauli convention). Every system site has a thermal bath qubit, reset at beta=1 each round. The sitewise Pauli coupling and frequency are sampled independently for each round and held fixed within it. Frequencies are uniform on [0,8]. The time window is [-2,2], dt=0.025 and Gaussian width sigma=2/3.

All cases use (D,K)=(100,4), simple-initialized h=1 alternating polar, up to 100 cycles, and a 1e-3 relative-improvement plateau over five cycles. Companion unitaries are applied on the purification references in every round. This is the parallel-bath variant of the cited single-ancilla protocol. Beta enters the initial thermal bath probabilities, not the bath Hamiltonian.

| alpha | Rounds |
| --- | --- |
| 0.25 | 160 |
| 0.5 | 40 |
| 1 | 10 |

`schedules/` stores the exact frequency and Pauli choices, also reproducible from the recorded seed. The alpha=0.25 run used three implementation stages, switching after rounds 5 and 40 (engines `gibbs_initial`, `gibbs_prefix` and `gibbs`). Its launcher reproduces these handoffs, and the source history is recorded in its parameter JSON.

`gibbs_parallel.json` contains the displayed trajectory and reference checks. `gibbs_parallel_rdms.npz` contains the corresponding post-compression reduced density matrices and thermal references, with explicit block positions. `d2` is the maximum adjacent two-site trace distance. `d4` is the maximum over the measured left-edge, central and right-edge four-site blocks, not all possible four-site blocks. The plot verifies d4 directly from these matrices. The x-axis is `alpha^2 * round`. Each curve uses one recorded random sequence.

The thermal reference is an independently converged imaginary-time tensor calculation, checked across bond dimensions and time steps. It is not an exact diagonalization of the L=40 system. Rebuilding the plot does not require rerunning this reference or the collisions.
