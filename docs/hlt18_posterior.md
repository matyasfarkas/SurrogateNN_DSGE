# Nonlinear HLT posterior audit

**The Python replay matches the saved Julia target. The nonlinear chains
fail the zero-divergence requirement.** These are distinct findings.

## Experiment

The economic model builds on Mart&iacute;n Harding, Jesper Lind&eacute; and Mathias
Trabandt, [Resolving the Missing Deflation Puzzle (2022)](https://doi.org/10.1016/j.jmoneco.2021.09.003)
and [Understanding Post-COVID Inflation Dynamics (2023)](https://doi.org/10.1016/j.jmoneco.2023.05.012).
The estimator is the project's own modification. Our Julia reference is
the T265 experiment in the local `SurrogateNN_Estimation.jl` checkout
of [Matyas Farkas's fork](https://github.com/matyasfarkas/MacroModelling.jl),
using Thore Kockerols's [MacroModelling.jl](https://github.com/thorek1/MacroModelling.jl) framework.
The reference files reviewed for this audit at Julia checkout
`657a3c20235f90351ca997ed68919f9599ba6de3` were
`models/Smets_Wouters_2007_HLT.jl`, `scripts/run_surrogate_hmc_advancedhmc.jl`,
`scripts/hlt_surrogate/parameter_config.jl`, the ROM and neural utilities
under `scripts/hlt_surrogate`, and `src/regime_switching/likelihood.jl`.
The revision identifies the local checkout inspected, not the historical
chain generation commit or a guaranteed public revision. The model files
agreed after trimming trailing whitespace.

The sample is 1959Q1 to 2025Q1, with seven observables, 265 quarters and
18 free parameters. Each branch has four Julia NUTS chains, 500 discarded
and 1,000 retained positions per chain. The seeds are 20260721 through
20260724. We verified all eight original chain hashes against the Julia
summary and excluded warmup before any comparisons. This is not the
[41-parameter synthetic experiment](hlt41_hmc.md).

Both branches solve the steady state and first-order policy at each
parameter vector. Both mix a stationary Kalman contribution and a
shock-inversion contribution using the same calibrated soft probabilities.
The latter profiles shocks rather than integrating over them. The neural
branch adds one quarter of the frozen network's observation correction,
clipped at three validation RMSEs, and performs one damped shock
refinement. The comparison sets the correction to zero. States propagate
through the current first-order policy in both branches. This is **not**
a comparison with a plain Kalman estimator. The frozen residual was
trained against a baseline ROM, not a parameter-matched current ROM.

## Results

The two solvers ran in float64 on the M4 CPU. Each replay checked all
8,000 stored unconstrained log densities, including the normalized
truncated priors and the logit Jacobian. The tolerance was an absolute
1e-6. Both solvers also checked the observation criterion at all eight
chain means. No chain or draw was dropped. The files contain the
per-chain maxima, input hashes, and all 18 parameter summaries:
[ordered QZ](hlt18_schur.json) and [JAX matrix sign](hlt18_schur_gpu.json).
The latter uses the GPU-capable path on CPU, not GPU hardware.

| Julia chains | Max rank/folded split R-hat | Min bulk ESS | Min tail ESS | Divergences | At depth 8 |
|---|---:|---:|---:|---:|---:|
| ROM1 + NN | 1.00925 | 653.4 | 975.9 | 2 | 3,163 / 4,000 |
| Gated linear | 1.00262 | 1,744.1 | 1,212.4 | 0 | 0 / 4,000 |

We require R-hat below 1.01, both ESS measures at least 400, positive
acceptance in each chain, and zero retained divergences. The high depth-cap
frequency is reported separately. The gated linear branch passes. These
are diagnostics of the original draws, not independent Python chains.

All 18 marginal 5th-to-95th percentile intervals overlap between the
branches. The largest mean change relative to the gated linear posterior
standard deviation is in technology persistence (`crhoa`): 0.9593 to
0.9729, or 0.51 standard deviations. These are descriptive statistics;
interval overlap is not proof that two distributions are identical.

At identical parameters the NN minus gated linear score was positive on
1.55% of neural draws and 0.30% of gated linear draws. Its median was
-0.572 and -1.421 respectively. These comparisons use the same data and
prior, so the prior and Jacobian cancel. The results do not establish an
in-sample advantage for this trained correction. They are neither a Bayes
factor nor an out-of-sample forecasting test. The paired report's weight
ESS is the reciprocal sum of squared normalized importance weights for
switching to the other objective. It ignores chain autocorrelation and
is **not** the MCMC ESS.

An initial [nested differentiation check](hlt18_gradient_initial.json)
changed the primal value in the neural branch. The corrected evaluator
uses an explicit SiLU shock Jacobian and differentiates the resulting
refinement and state recursion. The [final check](hlt18_gradient.json)
compares reverse-mode JAX scores to two-sided QZ differences in logit
coordinates at all eight chain means, using step sizes 2e-5 and 1e-5.
All 288 checks passed; maximum absolute error was 1.10e-8. This is
a Python gradient check, not a comparison to stored Julia gradients.

## Reproduction

The public files support a consistency check without chain access:

```bash
python scripts/check_hlt18_evidence.py
python -m pytest -q tests/test_hlt18_posterior.py
```

To repeat the numerical audit, use the CPU environment in the README,
the separately supplied HLT model, and a trusted Julia checkout with the
original private production artifacts. Julia serialization requires
trusted inputs. The production manifest points to the original data,
gate and frozen model. Keep the private export under ignored results.

```bash
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
jl=../SurrogateNN_Estimation.jl
run="$jl/.local_artifacts/hlt_18param_unitshock_3day_coverage_20260622_143524/hlt_18param_headline_T265_4chain_500x1000_20260710"
out=benchmarks/results/hlt18_posterior_audit
julia --startup-file=no --project="$jl" benchmarks/export_hlt18_posterior.jl "$jl" "$run" "$out/private.json"
python benchmarks/validate_hlt18_posterior.py "$out/private.json" "$out/pilot.json" --pilot
python benchmarks/validate_hlt18_posterior.py "$out/private.json" "$out/schur.json" --paired
python benchmarks/validate_hlt18_posterior.py "$out/private.json" "$out/schur_gpu.json" --algorithm schur_gpu
python benchmarks/check_hlt18_gradients.py "$out/private.json" "$out/gradient.json"
```

Run the two full replay commands separately. Both deliberately exit 1
after writing their reports if any sampler gate fails. Inspect
`complete`, `density_matched`, `diagnostics` and `passed`. A pilot checks
only three positions per chain plus their means and cannot pass the full
audit. Do not use this replay as direct SEP posterior validation. That
requires a separate structural reference, matched residual targets and
independent converged chains.
