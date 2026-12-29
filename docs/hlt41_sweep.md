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

## Results

At 128 chains, the GPU delivered **12.00 times the minimum bulk ESS per
second** of the Mac mini M4 during retained sampling. The M4 took 183.04
minutes for those chunks and the GPU took 15.26 minutes. The M4 resumed
after 21 chunks, so we do not compare total times at 128 chains. At 64
chains the two uninterrupted runs took 103.58 and 14.88 minutes including
setup, a **6.96-fold** difference in minimum bulk ESS per total second.

| Chains | M4 bulk ESS/s | GPU bulk ESS/s | M4 tail ESS/s | GPU tail ESS/s | Sampling ratio | Total ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 9.89 | 27.96 | 5.66 | 16.01 | 2.83 | 2.48 |
| 32 | 10.06 | 52.18 | 6.37 | 33.05 | 5.19 | 4.44 |
| 64 | 10.49 | 88.45 | 6.43 | 54.22 | 8.43 | 6.96 |
| 128 | 10.57 | 126.79 | 6.21 | 74.55 | 12.00 | Not comparable |

Rates use the minimum across 41 parameters and retained sampling time.
Ratios divide GPU by CPU throughput using the indicated time measure.
Bulk and tail ratios agree to the precision shown. The [audited
summaries](hlt41_sweep.json) include individual parameter diagnostics,
chunk timings and checksums. Run `python scripts/check_paper_evidence.py`
to check their internal consistency without running a sampler.

Both platforms used 64-bit JAX. The M4 ran JAX 0.4.30 and NumPyro 0.19.0.
The GPU runtime identified an NVIDIA GeForce RTX 4090 and ran JAX 0.11.1
and NumPyro 0.21.0. We measured one completed run per size and platform,
without isolating other work on the M4. The ratios compare these two
setups, not hardware alone. Neither run used Julia for sampling.

All eight completed runs passed the criteria above. The largest R-hat
was 1.00176 and no retained draw diverged. CPU QZ rescoring of all
491,520 retained positions gave a maximum absolute log-density
discrepancy of 1.34e-7 or less. In the private draw files, all 245,760
paired accept/reject decisions matched. The largest absolute parameter
difference was below 9e-13. These path checks require the raw draws;
they cannot be inferred from the distributed summaries.

This is a local first-order benchmark. In every run, 37 of 41 marginal
posterior standard deviations were within 5% of the corresponding
uniform prior standard deviation. The results do not establish mixing
under wider priors or the cost of a nonlinear SEP posterior.

### Matching the starts

The initial 16-chain GPU run used the same seed as the M4, but the
starting-value hashes differed. Generating logistic draws on two
platforms can introduce rounding differences. We stopped that run
after 15 chunks and excluded it from the comparison. The completed
GPU sweep used the exact saved CPU starts. Only the driver that reads
those starts changed between the original CPU and GPU archives.

New runs use one archive on both devices. The audit's `--portable-starts`
exception is only for the two original manifests, with the GPU manifest
saved as `gpu/SHA256SUMS`. It is not needed for new runs.

## Reproduction

Using an authorized checkout, prepare the same normalized Julia
[reference inputs](hlt_normalized_cpu.md#reproduction) in a fresh directory
and activate the benchmark environment. The private archive contains the
HLT source. Do not publish it. Run from the repository root:

```bash
# Use the directory with design.json and normalized.jsonl from the CPU reference.
out=benchmarks/results/hlt-normalized
unset HLT41_STARTS
python benchmarks/prepare_hlt_gpu_replay.py "$out" --normalized
tar -xzf "$out/hlt_gpu_replay.tar.gz" -C "$out"
PYTHON="$(command -v python)" bash benchmarks/run_hlt41_sweep_cpu.sh "$out"
```

Inspect `cpu.log` and the four directories under `cpu/`. Only after
sampling finishes does the driver run the independent QZ audit. Check
`cpu-audit.json`, not just the sampler exit status. After an interruption,
confirm that no worker remains, then append `--resume` to the last command.
An interrupted QZ audit alone can be repeated with the audit command
below, omitting `--gpu`. Never overwrite a finished run to improve a gate.

Export only the initial logits on the original CPU. This checks the
draw-file and initial-value hashes and refuses to overwrite a file.

```bash
python benchmarks/audit_hlt41_sweep.py "$out" --export-starts "$out/starts.npz"
```

Transfer `starts.npz` and `hlt_gpu_replay.tar.gz` privately into a fresh
directory on a CUDA host with GPU-enabled JAX, NumPyro, SciPy, NumPy and
SymPy installed. From that directory run:

```bash
unset JAX_PLATFORMS
tar -xzf hlt_gpu_replay.tar.gz
HLT41_STARTS="$PWD/starts.npz" python -u hlt_gpu_replay/benchmarks/hlt41_sweep.py --platform gpu --output gpu
```

The sampler rejects CPU fallback. Retain the complete output directory
even when diagnostic criteria fail. Transfer it back as `$out/gpu` and
compare in the original CPU environment:

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 JAX_THREEFRY_PARTITIONABLE=0
export JAX_DEFAULT_PRNG_IMPL=threefry2x32 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/audit_hlt41_sweep.py "$out" --gpu "$out/gpu"
```

The paired audit prints path differences and writes `comparison.json`
and per-count diagnostics. Inspect any nonzero exit before claiming a
speedup.
