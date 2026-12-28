# HLT: RTX 4080 Super versus Apple M4

The [normalized first-order replay](hlt_normalized_cpu.md) passed on
both machines in all four configurations. Each run covered all 467
parameter vectors: 461 matched numerical results, three rejected for
nonpositive consumption share, and three with 28 stable roots for 26
states. Each numerical result includes all 41 likelihood derivatives:
18,901 comparisons per run. No case was removed or tolerance relaxed.

## Measured performance

Same Python bundle, synthetic data (80 periods, seven observables), x64,
native JAX matrix-sign solver and square-root Kalman likelihood. The M4
used JAX 0.4.30 and NumPyro 0.19.0; the GPUHUB VM used JAX 0.11.1 and
NumPyro 0.21.0 on CUDA, driver 595.71.05. This compares two installed
environments, not an isolated hardware effect. One run per configuration.

| Workload | Batch | M4 warm ms/point | GPU warm ms/point | M4 time / GPU time |
|---|---:|---:|---:|---:|
| Staged | 1 | 13.23 | 53.65 | 0.25x |
| Staged | 8 | 14.28 | 9.11 | 1.57x |
| Staged | 32 | 14.41 | 3.03 | 4.76x |
| Public NumPyro | 8 | 14.40 | 11.69 | 1.23x |

| Workload | Batch | M4 first batch (s) | GPU first batch (s) | M4 timed calls (s) | GPU timed calls (s) |
|---|---:|---:|---:|---:|---:|
| Staged | 1 | 7.88 | 91.30 | 14.04 | 116.30 |
| Staged | 8 | 17.92 | 77.19 | 24.48 | 81.37 |
| Staged | 32 | 31.89 | 77.12 | 38.16 | 78.44 |
| Public NumPyro | 8 | 45.39 | 127.63 | 51.99 | 132.99 |

Warm time is the sum of synchronized calls after the first batch divided
by the number of remaining real points. It charges the last padded batch
to the real points it contains. First batch includes compilation and
execution. Timed calls include result transfer, not Python model construction,
the extra shared-policy diagnostic, comparisons, file I/O or provisioning.
They are not total VM wall time. CPU QZ, a separate solver check, passed
all 467 points at 14.67 ms per warm point and 14.07 seconds of timed calls.
Julia provided reference results, not a timed CPU implementation here.

At batch 32, equal-batch timed calls would break even at roughly 4,000
points if these rates persisted with one compilation. Against the faster
single-point M4 baseline the same projection is about 6,800 points.
These are extrapolations. Public NumPyro was only tested at batch eight.
None of the runs sampled an HMC chain, measured ESS, generated SEP targets,
or trained a network. Independent parameter evaluations are not independent
posterior draws.

## Verification

The maximum GPU error as a fraction of the allowed tolerance was 0.569
for a policy entry (`stress41-high-calfa`), 0.192 for a period contribution,
0.187 for the total likelihood and 0.0168 for a score component (rounded
up). Staged runs check all of these; public NumPyro checks the total and
gradient after canceling the constant test prior. The GPU runs required
a CUDA backend. Two-second sampling observed up to 88% utilization and
566 MiB device memory used. Sampled maxima are not allocation bounds.

CUDA reported a delay-kernel timer warning during the first NumPyro
call. The figures above use host wall time synchronized by device transfer,
not the internal CUDA timer. Complete warm NumPyro batches had a median
of 11.44 ms per point and a 10th to 90th percentile range of 11.40 to
11.72 ms. Repeated runs would be needed for uncertainty estimates.

The local evidence directory is `benchmarks/results/hlt_gpu_39334/`.
It contains the extracted replay bundle, four matched CPU reports, the
separate QZ run, the GPU reports and logs under `results/`, `gpu.csv`,
`gpu.log`, the original downloaded archive and `comparison.json`.
The downloaded archive SHA-256 matched the remote copy:
`3602297fb42b0417655128298a512c55db90d318713572244a32ef1f573427d1`.
The instance closed SSH on shutdown and the next connection was refused.

Rebuild the summary from the collected files:

```bash
python benchmarks/compare_hlt_cpu_gpu_replay.py benchmarks/results/hlt_gpu_39334
python -m pytest -q tests/test_compare_hlt_cpu_gpu_replay.py
```
