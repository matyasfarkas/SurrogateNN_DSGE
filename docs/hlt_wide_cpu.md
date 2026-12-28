# HLT: 41-coordinate CPU audit and GPU replay

For the follow-up using a high-precision Julia linearization and relative
policy coordinates, see [the balanced CPU audit](hlt_balanced_cpu.md).
It resolves 28 of the 31 open cases below. The original audit and its
replay bundle use different coordinates and are retained for comparison.

This is an audit of the unconstrained first-order HLT model on the synthetic
80-quarter, seven-observable payload. It is not a posterior estimate, a GPU
measurement, or evidence for the nonlinear SEP and switching likelihood.

## Which prior?

No single 41-dimensional HLT prior was found in the two checkouts. The
Julia project at `657a3c20` estimates subsets. The 41 free coordinates of
the model are not 41 published prior distributions. We differentiate with
respect to all 41 free parameters at every accepted point, including
coordinates that were fixed when constructing a particular design.

| Design | Attempted | Likelihood and all 41 derivatives | Correct root-count rejection | Unresolved |
|---|---:|---:|---:|---:|
| Baseline | 1 | 1 | 0 | 0 |
| Julia SW07 priors applied to HLT | 128 | 126 | 2 | 0 |
| HLT wide phase 1 priors | 128 | 128 | 0 | 0 |
| Joint 41-coordinate stress design | 128 | 98 | 1 | 29 |
| Individual tails, two per coordinate | 82 | 80 | 0 | 2 |
| Total | 467 | 433 | 3 | 31 |

* The SW07 draws use the 36 declarations in the sibling project's
  `test/test_sw07_estimation.jl` and the moment conventions in
  `src/priors.jl`. This tests the HLT equations under those parameters,
  not the original SW07 data or likelihood initialization.
* The HLT draws use `phase1_18params` including the affine beta convention
  of the Julia surrogate factory's fallback. This differs from a truncated
  beta and from the SW07 mean/standard deviation convention.
* The stress box takes the HLT bounds where available and SW07 bounds for
  the other declared parameters. For `cg`, `ctou`, `curvw`, and the wage
  markup **above one** (`clandaw - 1`), a sensitivity range of +/-50% around
  calibration is used, not an economic prior. The generator accepts a JSON
  file with those four [lower, upper] pairs via `--extra-bounds` (use gross
  levels for `clandaw`). Tail checks use 0.1% and 99.9% of each interval,
  holding the other coordinates at their midpoints. Endpoints can be singular.
  No finite sample proves agreement everywhere.

## What changed

The ordinary Newton solve from a single baseline guess failed on 114/128
SW07 draws. The opt-in HLT equilibrium uses factor demand and the capital
Euler equation to compute steady-state investment and consumption shares,
then labor, wages, quantities and the price/wage recursions. It checks the
parsed equations and calibration restrictions. The policy solve uses
steady-state units for positive levels, rescales equation rows, and returns
the policy in the original units. Zero steady-state levels are never used
as units. On CPU a guarded Newton correction reduces QZ roundoff only when
the correction is small and lowers the quadratic residual. It cannot bypass
the stable-root test.

```python
from pathlib import Path
from surrogatenn_dsge import parse_macro_model, with_hlt_steady_state

source = Path("benchmarks/model_sources/Smets_Wouters_2007_HLT.jl").read_text()
model = with_hlt_steady_state(parse_macro_model(source))
options = dict(qme_algorithm="schur_gpu", steady_state_tol=1e-10,
               square_root=True, measurement_error_scale=0., jitter=0.)
```

Construct the model outside JIT. Pass the options to the JAX Kalman or
NumPyro likelihood, not to a model requiring measurement error. This
adapter is specific to the unconstrained HLT equations, not OBC variants.

The Julia benchmark uses MacroModelling's own Jacobian, Schur solution
and ForwardDiff with matched units and a separate square-root filter.
This is **not** agreement with the default unscaled covariance filter.
405 determinate cases used Julia's numerical steady state. For 28 additional
solutions Julia evaluated a separate balanced-growth formula checked by
`SS_check_func`. The analytical cross-check is less independent than a
successful numerical solve. No reference is selected based on the Python
error. In each of the three root-count cases the unreduced Julia generalized
Schur pencil found 28 stable roots for 26 states. Neither a small residual
nor the Julia wrapper's success flag is enough to accept such a solution.

Of 31 unresolved stress points, three have nonpositive consumption share,
two overflow in levels near a capital share of one, and 26 exceed the
absolute residual threshold in Julia's alternative equilibrium check.
No numerical or economic claims about the latter 28 should be based on this
audit. The [per-draw CSV](hlt_wide_cpu.csv) retains every attempt.

The five CPU comparisons used SciPy QZ, the native JAX matrix-sign solver
at batch sizes 1, 8 and 32, and public NumPyro at batch size 8. All passed
433 likelihood and score checks (17,753 partial derivatives per run)
and three rejections. NumPyro subtracts the constant test prior to isolate
the likelihood. Staged runs also test each policy and period. Maximum ratios
to the [existing tolerances](hlt_prior_parity.md) were 0.305 for the steady
state, 0.250 for the policy, 0.192 per period, 0.187 for the total and
0.00121 for the gradient (rounded up). The error criterion combines absolute
and relative tolerances, not equality to a fixed number of decimals.

## Reproduction

Use the Python project environment and the instantiated sibling Julia
project, from the Python repository root. Keep all three reference exports
separate. The default seed is 20261015.

```bash
out=benchmarks/results/hlt-wide
mkdir -p "$out"
python benchmarks/design_hlt_wide.py --output "$out/design.json"
for pair in wide:reference scaled:levels analytical:analytic; do
    julia --startup-file=no --project=../SurrogateNN_Estimation.jl \
      benchmarks/export_hlt_prior_reference.jl "$out/design.json" \
      "$out/${pair#*:}.jsonl" "--${pair%:*}" || exit 1
done
python benchmarks/prepare_hlt_gpu_replay.py "$out"
python benchmarks/validate_hlt_prior_parity.py --design "$out/verified.json" \
  --reference "$out/verified.jsonl" --square-root --analytical \
  --algorithm schur --output "$out/cpu-qz.json"
```

Use `--algorithm schur_gpu --batch-size 8` for batched JAX and additionally
`--numpyro` for the public score. Save each result to a different file.
The comparison returns nonzero on missing or failed checks. The packer
lists the unresolved cases separately; compare counts against the table
before interpreting a replay. Changes in Julia solver behavior may affect
these counts.

On GPUHUB use a clean directory with a working CUDA-enabled JAX, SciPy,
SymPy, NumPy and NumPyro environment. Transfer only `hlt_gpu_replay.tar.gz`.
No repository access or Julia installation is required. The GPU script
checks the archive contents, refuses CPU fallback, and stops on failed parity.

```bash
tar -xzf hlt_gpu_replay.tar.gz
bash hlt_gpu_replay/benchmarks/run_hlt_gpu_replay.sh
```

Collect `hlt_gpu_replay/results/` before shutdown. Times include the
synchronized JAX call and result transfer, but exclude the extra shared-policy
diagnostic and reporting. First batch includes compilation. Warm timings
are per point, with the last batch padded to avoid recompilation. They
are not seconds per effective posterior sample.
