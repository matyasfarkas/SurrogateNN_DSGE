# HLT chain-count experiment

This is a throughput experiment, not a constant total work experiment.
Each process uses a single JAX device and vectorizes over the chain axis.
Chain counts run one at a time. More chains mean more work, not shorter
trajectories. Compare minimum bulk and tail effective samples per second,
not seconds per iteration or the raw draw count.

| Chains | Discarded per chain | Retained per chain | Total retained |
|---:|---:|---:|---:|
| 16 | 128 | 1,024 | 16,384 |
| 32 | 128 | 1,024 | 32,768 |
| 64 | 128 | 1,024 | 65,536 |
| 128 | 128 | 1,024 | 131,072 |

The [eight-chain benchmark](hlt41_hmc.md) defines the same 41 free HLT
parameters, local uniform bounds, logit Jacobian, synthetic data, normalized
equilibrium, real matrix-sign solver and square-root Kalman filter. This
is not a nonlinear SEP or NUTS experiment. The static HMC integrator uses
unit mass, step 0.48, six leapfrog steps and no adaptation. Four warmup
and 32 retained chunks have 32 transitions each. Each chain count is a
separate compilation. We pin Threefry partitioning off, seed 20261015,
and compare actual key and start hashes across devices at each count.
Changing the shape does not preserve individual paths across chain counts.

For each count, every parameter must have rank-normalized split and folded
R-hat below 1.01 and both bulk and tail ESS at least 400. Each chain needs
an acceptance. Nonfinite energy errors or absolute errors above 1,000
are divergences; none are allowed in retained draws. The CPU audit uses
ordered QZ to rescore every stored position with absolute log-density
tolerance 1e-6. A failed pair is recorded but receives no speed ratio.
The audited rates include the least efficient coordinate in each category.
Sampling time sums synchronized retained chunks. Total time also charges
model setup, compilation, warmup, checkpointing and local diagnostics,
not the separate QZ audit or provisioning. Resumed runs are not eligible
for a total-time speed ratio.

## Reproduction

Using an authorized checkout, prepare the same normalized Julia
[reference inputs](hlt_normalized_cpu.md#reproduction) in a fresh directory
and activate the benchmark environment. The private archive contains the
HLT source. Do not publish it. Run from the repository root:

```bash
out=benchmarks/results/hlt41_sweep_20261228
python benchmarks/prepare_hlt_gpu_replay.py --normalized "$out"
tar -xzf "$out/hlt_gpu_replay.tar.gz" -C "$out"
PYTHON="$(command -v python)" bash benchmarks/run_hlt41_sweep_cpu.sh "$out"
```

Inspect `cpu.log` and the four directories under `cpu/`. Only after
sampling finishes does the driver run the independent QZ audit. Check
`cpu-audit.json`, not just the sampler exit status. After an interruption,
confirm that no worker remains, then append `--resume` to the last command.
An interrupted QZ audit alone can be repeated with the audit command
below, omitting `--gpu`. Never overwrite a finished run to improve a gate.

On a CUDA host with JAX, NumPyro, SciPy, NumPy and SymPy installed,
extract the identical archive into a fresh directory. Run:

```bash
python -u hlt_gpu_replay/benchmarks/hlt41_sweep.py --platform gpu --output gpu
```

The sampler rejects CPU fallback. Retain the complete output directory
even when diagnostic criteria fail. Transfer it back as `$out/gpu` and
compare on CPU:

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 JAX_THREEFRY_PARTITIONABLE=0
export JAX_DEFAULT_PRNG_IMPL=threefry2x32 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/audit_hlt41_sweep.py "$out" --gpu "$out/gpu"
```

The paired audit writes `comparison.json` and per-count diagnostics. A
nonzero exit requires inspecting the results before claiming a speedup.
