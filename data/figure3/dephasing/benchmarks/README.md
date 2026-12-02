# Additional benchmark trajectories

Each directory contains the complete per-layer `trajectory.json`, recorded `parameters.json`, and source snapshot hashes. These runs are plotted in Fig. 3 but are not part of the runnable-case catalog in `data/cases.json`.

All use L=8 and p=0.05. Random depolarizing circuits use the saved circuit gates and 16 layers; coherent XXZ dephasing uses the Neel initial state and 20 layers. Exact references follow the same discrete channels. `trace_distance` is half the trace norm of the density-matrix difference; `hs_infidelity` is one minus the normalized Hilbert–Schmidt overlap. Timing fields describe the shared-GPU runs and are not isolated timing benchmarks.

Source paths have been replaced with descriptive source-record identifiers. The numerical engine revisions are documented by the source snapshots; the recorded parameters alone do not guarantee reproduction with older engines. CPU/GPU checks agreed within 3e-14. No dense reference state was supplied to compression.
