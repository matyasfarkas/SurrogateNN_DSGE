# HLT first-order likelihood and gradient audit

For the subsequent 41-coordinate stress test, analytical equilibrium and
GPU replay, see the [wide audit](hlt_wide_cpu.md).

The Python and Julia solutions agreed on both test designs. The usual
covariance filters did not agree on seven wide-prior draws. For exact
observations in this model, use the square-root likelihood. This is an
opt-in numerical change, not a change to the economic model.

## What passed

All comparisons used 64-bit arithmetic on CPU. Both `schur` and `schur_gpu`
ran on the CPU backend. The second name selects the JAX implementation;
it does not establish CUDA performance or correctness.

| Design | Components of the likelihood gradient | Steady state and policy | Ordinary filters, all checks | Square-root filters, all checks |
|---|---:|---:|---:|---:|
| Narrow and wide priors plus controls | 19 | 67/67 | 60/67 | 67/67 |
| Local HMC bounds, all free parameters | 41 | 33/33 | 33/33 | 33/33 |

Each entry requires both solvers to pass. The designs share the baseline,
so there are 99 distinct parameter vectors. The [per-draw results](hlt_prior_parity.csv)
give the maximum errors and tolerance ratios over both solvers. A ratio
above one means that at least one element failed. The covariance and
square-root comparisons for the first design used separate Julia runs.

The first design includes the calibration, a change in `cprobp` from 0.60
to 0.66, and a change in `csadjcost` from 6.0144 to 6.61584. For each of
`phase1_18params_narrow` and `phase1_18params`, we drew 16 bounded prior
points and 16 Latin hypercube points. Each score includes the 18 partial
derivatives and the derivative with respect to `csadjcost`. The individual
changes moved the log likelihood from -600.643932 to -624.024454 and
-602.490908, respectively.

The second design adds 32 Latin hypercube draws varying all 41 free
parameters jointly. It uses the HLT runner's local uniform bounds
(`width_scale=0.01`, `width_floor=0.0001`, with the runner's clipping).
These are **not** broad economic priors for all 41 parameters. All 1,353
Julia square-root score components in this design also agreed with
fourth-order finite differences of the ordinary Julia likelihood within
the score tolerance.

We used the 80-period, seven-observable synthetic `medium_sw07_hlt` case
in `benchmarks/results/test_payloads.json`. Both sides solve at each draw.
The baseline steady state supplies an initial guess and a static row
selection, not a fixed expansion point. The comparison matches names and
checks the 66 steady-state values, the 66 by 33 policy matrix, each period,
the total log likelihood, and the gradient with respect to the untransformed
parameters. The criterion is elementwise
`abs(JAX - Julia) <= atol + rtol * abs(Julia)`. Nonfinite results fail.

| Quantity | atol | rtol | Max absolute error, square root, 19 scores | Max absolute error, square root, 41 scores |
|---|---:|---:|---:|---:|
| Steady state | 1e-7 | 1e-8 | 5.74e-10 | 2.66e-10 |
| Policy | 1e-7 | 1e-7 | 5.99e-6 | 1.74e-9 |
| One period | 1e-7 | 1e-7 | 2.42e-5 | 1.48e-10 |
| Total | 1e-6 | 1e-8 | 1.06e-4 | 4.06e-10 |
| Gradient | 1e-3 | 1e-4 | 7.89e-3 | 4.50e-8 |

The public NumPyro log density also passed the 67 cases with the JAX
Schur implementation and square-root filtering. Uniform test densities
on (-200, 200) contribute only a known constant, which the check removes.
This isolates the likelihood and score. It does not test posterior sampling.
The combined CPU compilation took about 37 minutes. For diagnosis, run
the staged comparison first: it separately compiles the equilibrium,
policy, filter, and their derivative calculations.

## Why the filter matters

The ordinary reference uses MacroModelling's Kalman filter and ForwardDiff.
Both Python solvers disagreed with it on `phase1_18params-prior-` draws
0, 1, 6, 8, 9, 10 and 15. Even replaying the same Julia policy did not
eliminate the differences. Precision loss in the covariance update can
affect the score much more than the total likelihood.

The alternative reference uses a separate Julia QR filter in the benchmark,
with the MacroModelling Schur solution and ForwardDiff. It is **not** the
built-in Julia Kalman implementation. The JAX square-root replay of the
Julia policy differed in total likelihood by at most 2.35e-8.

As an independent check, a 192-bit Julia covariance recursion used the
exported double-precision policy on all seven disputed draws. The maximum
absolute difference from the Julia QR total was 1.22e-8. Each HLT shock
scale multiplies exactly one innovation column. Perturbing that column
by a relative +/-1e-12 and differencing the high-precision totals checked
49 shock-scale derivatives independently of QR and autodiff. The largest
absolute discrepancy from the Julia QR score was 1.46e-6. This check
does not validate the remaining derivatives at high precision.

For example, on draw 15, the high-precision total was -338428.72160367505.
The built-in Julia filter missed it by 0.015995, the Julia QR filter by
7.00e-10. The built-in ForwardDiff derivative for `z_eqs` was zero in
this run; the high-precision derivative was 28,474,042.5145.

## Using the fix

For `kalman_loglikelihood_from_model_jax`, `build_numpyro_kalman_model_jax`
or `evaluate_numpyro_kalman_log_density_jax`, pass:

```python
filter_options = dict(
    square_root=True,
    initial_covariance_strategy="theoretical",
    measurement_error_scale=0.0,
    jitter=0.0,
)
```

This path is for stationary systems with exact observations. Do not remove
measurement error from a model that needs it. The audit does not establish
parity for smoothing, the switching filter, SEP, trained networks or HMC.

* Parameter definitions now follow their inputs at each draw. HLT has 41
  free parameters, 11 definitions and two calibration equations. Sample only
  `model.free_parameter_names`. A warm start is not a substitute for solving
  the new equilibrium or differentiating it.
* The HLT runner checks the model source and `structural-v1` parameter
  resolution before reusing targets or bundles. Regenerate affected SEP
  targets, retrain the network and gate, and rerun posterior inference.
  A grid containing only valid free parameter coordinates can be reused.
* Invalid steady states must not yield a finite likelihood. A Schur warm
  start with a small residual must still pass the stable-root count. On
  the two-equation test, Julia's wrapper accepted both cases, but Julia's
  generalized Schur decomposition counted two stable roots for one state
  when beta was 0.95. Python rejects this indeterminate case intentionally.
* For first-order min/max constraints, the right operand wins an exact
  tie. The Julia edge check also reports the unrounded solution since
  roundoff in auxiliary slacks can change the selected branch.

## Reproduction

Run from the repository root with the Python package and NumPyro installed
and the sibling Julia project instantiated. The audit used Julia 1.12.6,
the sibling checkout at `657a3c20`, JAX 0.4.30 and NumPyro 0.19.0.
Use fresh output paths. The default seed is 20261015.

```sh
out=.pytest_cache/hlt-audit
mkdir -p "$out"
project=../SurrogateNN_Estimation.jl
check=benchmarks/validate_hlt_prior_parity.py
python "$check" --design "$out/prior.json"
python "$check" --all-free --count 32 --design "$out/local.json"
for d in prior local; do
  julia --startup-file=no --project="$project" benchmarks/export_hlt_prior_reference.jl \
    "$out/$d.json" "$out/$d.jsonl" || exit 1
  for solver in schur schur_gpu; do
    python "$check" --design "$out/$d.json" --reference "$out/$d.jsonl" \
      --algorithm "$solver" --square-root --output "$out/$d-$solver-qr.json" || exit 1
  done
done
```

Omit `--square-root` and change the output filename to compare the
ordinary filters. A discrepancy returns a nonzero status. The precise
errors on ill-conditioned draws can vary between runs.

```sh
python "$check" --design "$out/prior.json" --reference "$out/prior.jsonl" \
  --algorithm schur_gpu --square-root --numpyro --output "$out/numpyro.json"
julia --startup-file=no --project="$project" benchmarks/check_hlt_filter_precision.jl \
  "$out/prior.jsonl" --shock-scores phase1_18params-prior-0 phase1_18params-prior-1 \
  phase1_18params-prior-6 phase1_18params-prior-8 phase1_18params-prior-9 \
  phase1_18params-prior-10 phase1_18params-prior-15
julia --startup-file=no --project="$project" benchmarks/export_solver_edge_cases.jl "$out/edge.json"
SURROGATENN_RUN_JULIA_PARITY=1 python -m pytest -q
```

Use `--shock-scores` only on draws that specify all seven shock scales.
Omit it for a fixed-policy likelihood check at the baseline.
