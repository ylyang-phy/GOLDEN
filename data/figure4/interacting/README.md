# Figure 4(c,d): interacting cooling

The free-fermion protocol is extended by `Jz sum_i Z_i Z_{i+1}` with Jz=0.1 or 1. The system size, initial state, filter, time steps and bath resets are the same as in Fig. 4(a,b). Four LPDO cases use D=50/100, K=2 and ten cooling rounds. They use local-disentangler initialization and h=2 sequential coupled polar with the 200-cycle cap. There is no Gaussian approximation for these runs.

`weak_interacting_lpdo.json` contains completed backward-channel energies and independent DMRG ground-state diagnostics. `weak_interacting_mpo.json` contains the supplied Heisenberg-picture MPO results for chi=64/128/256. The latter's settings, original data-file hashes and source commit are recorded in `heisenberg_mpo_provenance.json`. Its simulation source was not supplied and is not reconstructed here; these reference curves can be replotted, not rerun with this package. This is distinct from the included direct density-MPO solver used in Fig. 4(a,b).

All LPDO parameter JSONs include the ground-energy baseline and comparison metadata required by their standalone reports. `reproduce.py ground-reference` can recompute the DMRG baseline using the bundled implementation.
