# Working in this package

Read README.md, then the README in the directory relevant to your change. This package is independent of the research workspace and production queues.

- Use `reproduce.py`; each simulation selects one numerical engine in a fresh process. Do not import several engines into the same Python process.
- Treat the data files under `data/` as immutable. Write new runs and figures under a separate output directory. Use `--config` with a copied parameter JSON for a new experiment, and keep that JSON with its outputs.
- Preserve the tensor axis convention `(left, right, physical, Kraus)`. The exact target must remain unchanged throughout compression. Dense reference states are for diagnostics, never initialization of the compressed state.
- The engine variants reproduce different published curves. In particular, Gibbs uses simple initialization, one circuit period and companion evolution in every round; cooling uses local-disentangler initialization and two sequential periods with coupled polar updates. Do not unify their settings.
- Keep each engine's `source_hashes.json` and `MANIFEST.sha256` current after numerical code changes. A changed source or configuration cannot silently resume an existing run.
- Use the small CPU checks in tests/ before attempting expensive runs. Setting `--limit` reduces the number of physical layers/rounds, not the bond caps or compression cost. The L=40 cases are substantial GPU workloads.
- Large checkpoints, logs, caches and generated plots belong outside the source and bundled data directories. Do not publish credentials or workstation paths.
