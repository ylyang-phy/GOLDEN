# Figure 3(b,d): coherent dynamics with dephasing

L=8, (D,K)=(16,2), open boundaries and the Neel initial state. Alternating even/odd bond layers apply `exp[-i dt (0.5 XX + 0.5 YY + 0.7 ZZ)]`, with dt=0.2. Every layer is followed by the on-site channel `rho -> (1-p) rho + p Z rho Z`. Two layers form one connected circuit period.

There are 20 layers for each p=0.05 and p=0.1. Four methods are included: simple initialization with h=1, simple initialization with h=2, local disentangler initialization followed by h=2 coupled polar, and the local disentangler with up to eight sweeps. Parameter JSONs preserve the actual layouts: the simple h=1 circuit uses odd/even rows; the coupled h=2 circuits use two sequential rows. An h value counts periods, not individual gates.

`parameters/` contains all eight configurations. These runnable D=16 cases are not shown in Fig. 3, which uses D=32 and D=128. Selected runs changed hardware during production; device histories are recorded, but a fresh run uses the requested device throughout. Small floating-point changes can alter a nonconvex optimization path.

Example: `python reproduce.py run --case dephasing_p0p05_simple_h1 --device cpu --threads 1 --output outputs/dephasing`.

`dephasing_sweep_comparison.json` contains six completed trajectories at p=0.05: D=16/32, K=2, with 2/4/16 local-disentangler sweeps. Each has 20 layers, the same physical settings and initial state, and a raw-trajectory SHA-256. Fig. 3(b,d) shows its 16-sweep run at D=32.

The other plotted dephasing runs are in [benchmarks](benchmarks/README.md): GOLDEN at (32,2) with simple and local-disentangler initialization (h=2), local SVD at (32,2) and (128,2), and the 16-sweep local disentangler at (128,2).
