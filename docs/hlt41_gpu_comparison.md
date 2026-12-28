# HLT on GPUHUB and Apple M4

Both NVIDIA's management tool and JAX identified the GPU as an RTX 4090,
not a 5090D. The driver reported 49,140 MiB and version 620.85.02. The
VM ran Python 3.12.3, JAX 0.11.1 and NumPyro 0.21.0. The M4 ran Python
3.9.6, JAX 0.4.30 and NumPyro 0.19.0. This compares two installations,
not hardware in isolation. Both used float64. Julia supplied reference
values; its execution time is not included.

## Parallel evaluations

All three sizes passed every check against the same 467-case Julia design.
All 461 valid solutions include the likelihood and its 41 partial derivatives.
Three nonpositive consumption shares and three root-count failures were
rejected as expected. Cycling through cases produces more timing observations,
not more independent evidence about the prior. The highest GPU error as
a fraction of the allowed tolerance was 0.527 for policy, 0.187 for the
likelihood, and 0.0168 for a score component (rounded up).

| Batch | M4 warm ms/point | GPU warm ms/point | Warm speedup | M4 timed s | GPU timed s | Speedup with cold batch |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 13.864 | 1.553 | 8.93x | 46.68 | 37.17 | 1.26x |
| 128 | 13.879 | 1.130 | 12.28x | 45.12 | 35.09 | 1.29x |
| 256 | 13.746 | 0.909 | 15.12x | 46.49 | 35.24 | 1.32x |

One cold batch and 1,024 warm evaluations per size, one run on each
machine. The cold GPU calls took 35.58, 33.94 and 34.31 seconds respectively.
Measurement includes synchronized calls and host transfers. It excludes
parsing, the extra per-point shared-policy filter diagnostic, numerical
comparisons and logging. The resulting times are not VM rental durations.

## HMC

The [benchmark design](hlt41_hmc.md) fixes eight parallel chains, 64
discarded and 256 retained transitions per chain, and six leapfrog steps.
Independent points can be evaluated in batches of 256. In HMC each chain
must wait for its current position and gradient before the next step, so
this run evaluates only eight chain positions together. The batch-256
speedup cannot be applied to HMC. This is a local uniform-prior benchmark
on synthetic observations with a first-order Kalman likelihood, not an
empirical estimate, a nonlinear SEP run, or a measurement of NUTS.

The seed and starting positions were fixed. JAX used different Threefry
partitioning defaults, producing different random keys from that seed.
The original M4 run used partitioning off and the first GPU run used it
on. We reran the M4 with it on and the GPU with it off, keeping both
streams. The first of ten split keys was `[2379520648, 2435001623]` with
partitioning off and `[1797431663, 1111639422]` with it on. Match runs
within each stream. The pre-specified diagnostics apply unchanged.

### Original M4 stream (partitioning off)

| Metric | M4 | GPU |
|---|---:|---:|
| Lowering and compilation, s | 91.03 | 107.57 |
| Discarded transitions, s | 44.92 | 25.04 |
| Retained transitions, s | 179.37 | 99.75 |
| Total inside sampler driver, s | 317.20 | 238.30 |
| Minimum bulk ESS per sampling second | 8.77 | 15.77 |
| Minimum tail ESS per sampling second | 5.87 | 10.55 |
| Minimum bulk ESS per total second | 4.96 | 6.60 |
| Minimum tail ESS per total second | 3.32 | 4.42 |
| Maximum rank-normalized split R-hat including folding | 1.00973 | 1.00976 |

Each machine had 94.19% acceptance, zero divergences and 2,048 retained
draws. Minimum bulk ESS was 1,572.55 and minimum tail ESS was 1,052.57 on
both. GPU ESS/s was **1.80 times** CPU during sampling and **1.33 times**
CPU including setup, compilation, warmup, saving and initial diagnostics.
Total time excludes provisioning, the validation sweep and offline audits.
The GPU emitted a CUDA delay-kernel timing warning during compilation.
These times come from host clocks synchronized by device transfer, not
that internal timer.

### GPU default stream (partitioning on)

Both machines missed the R-hat cutoff of 1.01 for `cfc` (1.0127) and
`crhog` (1.0171). Both accepted 94.53%, with no divergences. Minimum bulk
and tail ESS were 1,558.52 and 768.79. Retained sampling took 178.10 s on
CPU and 99.83 s on GPU. Total times were 310.84 s and 238.10 s. The
diagnostic gate excludes this pair from passing ESS speedup claims. The
first pair only just passed. Longer replicated chains are needed before
using these estimates for inference.

### Numerical checks

Within each stream all 2,048 retained accept/reject decisions agreed.
The largest absolute parameter difference across both pairs was below
4e-13. Independent CPU ordered QZ reproduced the stored GPU log densities
within 6.2e-10 (off) and 1.95e-9 (on); the absolute cutoff was 1e-6.
Both implementations share the prior and Kalman filter. This comparison
tests numerical agreement, not whether the model or prior is appropriate.

Two-second NVIDIA telemetry peaked at 2,496 MiB in the full run and
586 MiB in the HMC-only rerun. These are sampled observations, not memory
bounds. The GPUHUB shutdown command closed the session after both result
archives were verified locally. A subsequent SSH attempt was refused.

## Evidence and reproduction

The [machine-readable comparison](hlt41_gpu_comparison.json) includes
both diagnostic outcomes, archive hashes and the timing breakdown.
Follow the [benchmark instructions](hlt41_hmc.md#reproduction), explicitly
setting `JAX_THREEFRY_PARTITIONABLE=0` on both machines for the original
M4 stream or `1` for the GPU default stream before importing JAX. Use
separate output directories. The three replay reports were reused for the
HMC-only reruns: their inputs are fixed, with no HMC randomness.

To audit the existing local results, use the M4 environment:

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cpu=benchmarks/results/hlt41_m4
gpu=benchmarks/results/hlt41_gpu_47650
JAX_THREEFRY_PARTITIONABLE=0 python benchmarks/compare_hlt41.py "$cpu" --gpu "$gpu/gpu-m4-rng"
JAX_THREEFRY_PARTITIONABLE=1 python benchmarks/compare_hlt41.py "$gpu/m4-matched-rng" --gpu "$gpu/hlt_gpu_replay/results41-gpu"
```

The second command writes diagnostics and exits 1 by design because
R-hat exceeded the cutoff. Raw draws and logs stay in ignored local
directories. This was a working-tree benchmark, not a tagged release.
The companion retains the same numerical package source. The HMC
driver has since added optional checkpoint and resume support for the
longer sweep. The original archive hash identifies the measured input,
not an archive regenerated from this snapshot.
