# HLT: parallel likelihoods and joint HMC

The [M4 audit](hlt41_m4.json) records the original CPU run. See the
[matched RTX 4090 and M4 results](hlt41_gpu_comparison.md) for GPU timings
and sensitivity to the JAX random stream.
The earlier [4080 Super validation](hlt_4080_super_cpu_parity.md)
used smaller batches and did not sample a posterior. Both exercises
use a first-order solution of the nonlinear HLT model, seven synthetic
observables over 80 periods, float64 and a stationary square-root Kalman
filter without measurement noise or jitter. Neither measures SEP or network
training. Julia supplies reference values, not CPU timings here.

The [longer chain-count sweep](hlt41_sweep.md) measures 16, 32, 64
and 128 chains separately. Its per-chain work differs from this baseline.

## Independent evaluations

Each run checked all [467 Julia cases](hlt_normalized_cpu.md), in order
and then cycling from the beginning. Each batch size had one cold batch
and exactly 1,024 subsequent evaluations without padding. The warm window
therefore starts at a different offset for each size. CPU and GPU use
identical sequences at a given size. These repeats do not extend prior
coverage. All 461 solutions and their 41-component scores passed. Three
consumption-share and three root-count rejections agreed with the reference.

| Batch | Cold batch, s | Warm batches | Warm ms per evaluation |
|---:|---:|---:|---:|
| 64 | 32.48 | 16 | 13.864 |
| 128 | 30.90 | 8 | 13.879 |
| 256 | 32.42 | 4 | 13.746 |

Cold time includes JIT and execution. Timing covers the synchronized
JAX call and result transfer, not parsing or comparison. The small
differences here do not establish a preferred CPU batch size.

## Joint HMC

Eight vectorized chains vary all 41 free parameters jointly, not 64 to
256 chains. Each trajectory uses the native JAX matrix-sign solver
(`schur_gpu`, also on CPU), re-solving equilibrium and policy as parameters
change. This is static HMC with an identity mass matrix, step size 0.48,
six leapfrog steps, seed 20261015, 64 discarded transitions without
adaptation and 256 retained draws per chain. Chunks contain 32 transitions.
The implementation uses NumPyro diagnostics, not the NumPyro NUTS sampler.

The independent uniform prior uses the HLT runner's local intervals:
half-width max(1% of the absolute calibration, 0.0001), subject to its
support adjustments. The JSON lists every bound and starting-array hash.
The sampler includes the logit Jacobian and normalizes the uniform densities.
For 37 coordinates the posterior standard deviation is within 5% of the
uniform prior's standard deviation. That statistic alone does not imply
identical distributions. These results do not measure efficiency under
wide economic priors or identify an empirical posterior.

| Apple M4, JAX 0.4.30, NumPyro 0.19.0 | Result |
|---|---:|
| Lower and compile | 91.03 s |
| Discarded chunks | 44.92 s |
| Retained chunks | 179.37 s |
| Total inside sampler driver | 317.20 s |
| Acceptance, retained transitions | 94.19% |
| Divergences, retained transitions | 0 |
| Maximum rank-normalized folded/split R-hat | 1.00973 |
| Minimum bulk / tail ESS | 1572.55 / 1052.57 |
| Minimum bulk / tail ESS per sampling second | 8.767 / 5.868 |
| Minimum bulk / tail ESS per total second | 4.958 / 3.318 |

Rates use the minimum over parameters separately for bulk and tail.
Sampling time sums synchronized calls including transfers. Total time
includes model setup, compilation, discarded chunks, storage and the
original diagnostic pass, but excludes imports, device initialization,
the prior replay and offline QZ audit. No repeated-run uncertainties
are available. The maximum R-hat is close to the 1.01 cutoff.

The first report returned incomplete diagnostics for `crhog`. One split
chain had no lower-tail visits. Computing its autocorrelation divided by
zero. The audit recalculates tail ESS from biased autocovariances directly,
including that chain in both within- and between-chain calculations.
It did not resample or discard any draws. A test checks agreement with
NumPyro when all indicator variances are positive and with direct sums
when one variance is zero. Both devices are audited on the same CPU.

After reconstructing the logits, CPU ordered generalized Schur (QZ)
reproduced all 2,048 log densities to a maximum absolute difference of
5.96e-10 (threshold 1e-6). This checks the solver, not a second independent
implementation of the prior or filter. For a comparison, both runs need
R-hat below 1.01, bulk and tail ESS at least 400 for every parameter, an
acceptance in each chain, and no nonfinite or absolute energy errors over
1,000 on retained transitions. Speed ratios are GPU ESS/s divided by M4
ESS/s, not ratios of raw draw counts.

## Reproduction

From an authorized checkout, prepare `design.json` and `normalized.jsonl`
as in [the reference export](hlt_normalized_cpu.md#reproduction). Use a
fresh output directory. The following prepares one private archive and
runs the M4 side. Do not distribute the archive; it contains the HLT source.

```bash
out=benchmarks/results/hlt-normalized
python benchmarks/prepare_hlt_gpu_replay.py "$out" --normalized
tar -xzf "$out/hlt_gpu_replay.tar.gz" -C "$out"
bash "$out/hlt_gpu_replay/benchmarks/run_hlt41.sh" cpu
cpu="$out/hlt_gpu_replay/results41-cpu"
cp "$out/verified.json" "$out/verified.jsonl" "$cpu/"
JAX_PLATFORMS=cpu python benchmarks/compare_hlt41.py "$cpu"
```

On a CUDA host with the benchmark dependencies, extract the same archive
in a new directory. Run `bash hlt_gpu_replay/benchmarks/run_hlt41.sh gpu`.
The launcher checks file hashes, requires a GPU, and refuses to reuse an
output directory. Retrieve the complete `results41-gpu` directory including
logs, report and raw draws, even on failure. On the CPU, run:

```bash
JAX_PLATFORMS=cpu python benchmarks/compare_hlt41.py "$cpu" --gpu /path/to/results41-gpu
```

The audit writes `audit.json` or `comparison41.json` without modifying
the original reports. The local M4 run used the individual commands from
the launcher. Its evidence directory is `benchmarks/results/hlt41_m4`.
The working tree was not a clean release revision. Reproduce from a
reviewed, tagged revision before making a publication claim.
