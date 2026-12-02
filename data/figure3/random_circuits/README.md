# Figure 3(a,c): random circuits with depolarizing noise

Eight qubits start in the zero product state. Each recorded layer contains single-qubit rotations and its entangling gates, followed by depolarization on every site with p=0.05. The LPDO cap is (D,K)=(32,2). `circuit.npz` contains the actual first 16 layers, with arrays `layerNNN_singles`, `bonds`, `gates` and `names`; gates are not regenerated from an assumed author seed.

`muller_circuits.json` contains our independent trajectories and exact dense diagnostics. The eight parameter files select local SVD; local Renyi-2 disentangling with 2/4/8 sweeps; simple polar with h=1/2; and initialized sequential coupled polar with h=1/2. The simple h=2 run uses 100 cycles for layers 1–2 and 50 thereafter. Our local comparison caps intermediate spatial bonds at D=32 and uses identity starts.

The plotted pseudo-fidelity is `Tr(rho rho_exact) / sqrt(Tr(rho^2) Tr(rho_exact^2))`. The exact trace distance is `0.5 * ||rho-rho_exact||_1`. Dense evolution is diagnostic only; each approximate trajectory is propagated from its own previous LPDO.

`muller_larger_bonds.json` adds saved layers of larger-bond local-disentangler runs with K=2, the same circuit and noise, and raw trajectory hashes. Fig. 3(a,c) shows its 16-sweep runs at D=32 and D=128. The GOLDEN curves are the simple h=2 and initialized coupled h=2 cases of `muller_circuits.json`, and local SVD at (32,2) is its `lc` case. Local SVD at (128,2) is in [benchmarks](benchmarks/README.md).

Example: `python reproduce.py run --case random_global_sequential_coupled_ipd2 --output outputs/random_ipd2`.
