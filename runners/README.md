# Running simulations

Run commands from the package root. `python reproduce.py list` lists the 27 case identifiers. Exact physical, truncation and optimization settings are in the corresponding `data/figure*/*/parameters/<case>.json` files.

```bash
# Inspect parameters without importing the numerical engine.
python reproduce.py run --case free_fermion_D50_K2 \
  --output outputs/free_D50 --dry-run

# One complete forward/backward pair with the manuscript settings.
python reproduce.py run --case free_fermion_D50_K2 \
  --device cuda:0 --threads 1 --limit 1 --output outputs/free_D50

# Full run, on a separately selected GPU.
python reproduce.py run --case interacting_Jz1p0_D100_K2 \
  --device cuda:1 --output outputs/Jz1_D100
```

Omit `--limit` for the saved horizon. A cooling round is a forward/backward pair; a Gibbs round is one parallel-bath collision. Circuit limits count physical layers, not optimizer sweeps. Shortening the horizon leaves bond caps and optimizer settings unchanged. For a genuinely smaller experiment, copy a case JSON, edit it, and run `--config path/to/case.json` instead of `--case`.

CPU runs need PyTorch, NumPy and SciPy; production drivers also use Quimb and Opt-einsum. Choose a PyTorch build compatible with your GPU driver. The included workspace guards are estimates, not guarantees of fitting on an arbitrary GPU. The `--threads` override controls Torch/driver threads where supported; the Gibbs driver intentionally uses one Torch thread. Control BLAS with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` as needed.

## Outputs and resumption

Each output directory contains the requested configuration, implementation hashes, status, diagnostics and checkpoints. Local-channel runs write `trajectory.json`, `layerNNN_optimizer.json` and `checkpoint.pt`. Cooling writes `channels/NNN_forward|backward/` with measurements and optimizer histories. Gibbs writes `seed_2718/` with its schedule, reduced matrices and checkpoints.

To stop at a checkpoint boundary, create `STOP_REQUEST` in that run's root. Remove it before resuming, then repeat the identical command with `--resume`. Interrupted channel compression is restarted from its saved target. A local circuit layer interrupted during compression is repeated from the previous layer. Source/configuration changes are rejected on resume; start a new output directory for a changed experiment. Cooling keeps only the latest completed tensor checkpoints while preserving all recorded observations.

The alpha=0.25 Gibbs command automatically performs the source handoffs after rounds 5 and 40, preserving the random schedule. Its horizon is the 160 rounds shown in Fig. 5. No production checkpoints are included.

## References

The free-fermion run computes its Gaussian reference using the same Trotter factors. Gibbs prepares and checks the thermal reference before collisions. The interacting cases use the stored independent DMRG ground energies. To recompute one of these energies on CPU:

```bash
python reproduce.py ground-reference --case interacting_Jz1p0_D50_K2 \
  --threads 1 --output outputs/Jz1_ground.json
```

The DMRG implementation and its convergence checks are bundled. This command does not replace the stored plot data. The figure scripts read the bundled data in `data/`; the new run's raw diagnostics are kept separately.
