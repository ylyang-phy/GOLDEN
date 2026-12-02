# Validation

Checks run on small systems with CUDA disabled. They verify the numerical operations and the standalone packaging; they are not full reruns of the L=40 simulations or a cross-device performance benchmark.

```bash
CUDA_VISIBLE_DEVICES='' python tests/probe.py cooling
CUDA_VISIBLE_DEVICES='' python tests/probe.py density_mpo
CUDA_VISIBLE_DEVICES='' python tests/probe.py gibbs
CUDA_VISIBLE_DEVICES='' python tests/probe.py random_coupled
```

The probe also accepts `interacting`, `gibbs_initial`, `gibbs_prefix` and `coupled_gpu` (the latter's small check still runs on CPU). It compares physical evolution and signed bath traces to independent dense matrices, checks Gibbs companion evolution and saved frequency sequences, and verifies that coupled updates lower the objective without modifying the fixed target/embeddings.
