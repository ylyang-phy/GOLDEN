# Numerical implementations

LPDO tensors use `(left, right, physical, Kraus)` axes and complex128 arithmetic. The represented state is `rho = A A†`. Compression fits a fixed purification target while varying the candidate LPDO and the allowed auxiliary circuit.

`_shared/` holds identical modules used by multiple cases. Other directories contain only their version-specific modules. The launcher puts the selected version before the shared modules on Python's import path. Package namespaces extend across both locations. Run each version in a separate process.

| Engine | Role |
| --- | --- |
| `random_svd` | Recorded local-SVD baseline |
| `random_simple_h1`, `random_simple_h2` | Simple-initialized alternating polar fits, one/two periods |
| `random_local` | Local Renyi-2 disentangler comparison with 2, 4 or 8 sweeps |
| `random_coupled` | Sequential coupled polar with the local disentangler's candidate, gates and embeddings |
| `dephasing` | Local XXZ gates and dephasing, with the four comparison compressors |
| `coupled_gpu` | GPU-oriented coupled polar: contraction caching, streamed workspaces and subspace eigensolve |
| `cooling`, `interacting` | System/bath evolution and signed fermionic trace; both use `coupled_gpu` |
| `density_mpo` | Direct density-operator MPO evolution and spatial compression |
| `gibbs` | Parallel thermal baths, companion evolution and alternating polar compression |
| `gibbs_initial`, `gibbs_prefix` | Implementations used for rounds 1–5 and 6–40 of alpha=0.25 |

The import names `lpdo`, `lpdo_sim` and `task1` are preserved from the recorded sources. Their directory names are implementation details, not additional experiments. Only the source dependency sets needed by the selected cases are bundled. Helpers formerly embedded in unrelated research drivers have been extracted without changing their numerical formulas. Some general kernels still expose unused options for compatibility with their callers.

Each engine's `source_hashes.json` checks its files. The launcher checks shared dependencies too and records the full implementation in each new run. Original source snapshots are not required.
