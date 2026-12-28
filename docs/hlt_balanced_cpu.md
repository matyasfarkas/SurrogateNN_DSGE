# HLT CPU parity in relative coordinates

The [productivity-unit follow-up](hlt_normalized_cpu.md) resolves the
three Float64 cases below. Use its replay bundle for GPU validation.

This follows the [original CPU audit](hlt_wide_cpu.md) on the same 467
parameter vectors and synthetic 80-quarter, seven-observable data. It tests
the unconstrained first-order model, not SEP, the switching likelihood, a
posterior, or GPU execution. There is no joint economic prior for all 41
parameters in the audited Julia project. The stress ranges for four
coordinates are sensitivity assumptions, not priors.

| Design | Draws | Numerical matches | Wrong stable root count | Infeasible consumption | Outside Float64 range |
|---|---:|---:|---:|---:|---:|
| Calibration | 1 | 1 | 0 | 0 | 0 |
| SW07 priors applied to HLT | 128 | 126 | 2 | 0 | 0 |
| Wide HLT phase 1 priors | 128 | 128 | 0 | 0 | 0 |
| Joint stress box | 128 | 122 | 1 | 3 | 2 |
| Individual tails | 82 | 81 | 0 | 0 | 1 |
| Total | 467 | 458 | 3 | 3 | 3 |

The [draw-level audit](hlt_balanced_cpu.csv) includes every attempt. For
each numerical match, CPU QZ and batched native JAX checked the steady
state, units, policy, 80 likelihood contributions, total and 41 partial
derivatives. The public NumPyro comparison removed a constant test prior
and checked the total and 41 derivatives. Each run therefore checked
18,778 partial derivatives. All runs rejected the six infeasible or
indeterminate draws. For each failed root count the unreduced Julia
pencil had 28 stable roots for 26 predetermined states.

## Why the results changed

The analytical HLT solution still checks the parsed equations. In the
opt-in Python mode `with_hlt_steady_state(model, balanced=True)`, the
equilibrium check divides each absolute residual by the sum of absolute
additive terms of that equation (one if all terms vanish). The calibration
restrictions retain their absolute test. In Julia the absolute equilibrium
test of 1e-10 is evaluated at 4096-bit precision on the parsed equations.
Both use an analytical balanced-growth solution; the steady-state
formula is not an independent numerical root search.

In the balanced square-root likelihood the state coordinates use the
steady levels of the positive variables listed in the HLT adapter. The
observables and shocks retain their original units. JAX cancels common
wage powers in the symbolic derivatives before evaluating them. The
public likelihood passes only the state and parameters to the filter;
the residual still determines convergence but its derivative is not a
filter input. Public first-order policies are converted back to levels.
The validation policy comparison itself uses **relative coordinates**.

The high-precision Julia reference differentiates the parsed dynamic
equations with ForwardDiff and BigFloat before converting the normalized
Jacobian to Float64. MacroModelling's Schur solution, the separate
square-root filter, and their ForwardDiff sensitivities then run in
Float64. This is not a test of Julia's default covariance filter.
Converting the new Julia reference policy back to levels reproduced all
433 numerical cases from the original audit within its tolerances.

The ordinary Float64 Julia Jacobian and the higher-precision one agreed
on 457 of 458 numerical cases. In `stress41-lhs-47`, `gamw1` is about
1.11e-305. Forming level derivatives before changing units loses terms.
The ordinary Julia log likelihood was -629843.121804; the high-precision
reference gave -567009.688925. JAX agrees with the latter. The ordinary
Julia capital-share score was about -1.11e10, versus +167318.8121 with
the high-precision Jacobian. The [regression test](../tests/test_hlt_prior_parity.py)
checks all 41 scores against the [Julia fixture](../tests/fixtures/hlt_wage_tail.json)
using reverse-mode JAX and fourth-order finite differences of the CPU QZ
likelihood. The step is 2.5e-5 times the absolute parameter clipped to
[0.01, 1]. Larger capital-share stencils crossed the range boundary.

## Accuracy and limits

Each CSV ratio is the maximum across available high-precision-reference
runs of absolute error divided by `atol + rtol * abs(reference)`. One
is the acceptance limit. The ordinary Julia QZ column is a separate
comparison, not a fallback. The policy unit test uses zero absolute
tolerance so very small positive coordinates cannot silently disappear.

| Quantity | Absolute tolerance | Relative tolerance | Largest ratio, rounded up |
|---|---:|---:|---:|
| Steady state | 1e-7 | 1e-8 | 0.000030 |
| Unit vector | 0 | 1e-10 | 0.0284 |
| Policy | 1e-7 | 1e-7 | 0.527 |
| Period contribution | 1e-7 | 1e-7 | 0.192 |
| Total likelihood | 1e-6 | 1e-8 | 0.187 |
| Score | 1e-3 | 1e-4 | 0.000700 |

The largest absolute total likelihood error was 0.01973 on `sw36-4`
with a likelihood near -10.55 million. This is tolerance-based agreement,
not bitwise equality. The three range cases **do not pass**. Julia's
high-precision equilibrium check succeeded, but log output was about
813 at `stress41-lhs-57` and 2486 at `stress41-high-calfa`. In
`stress41-lhs-126` the first two wage recursions round to zero. A
negative-infinite likelihood at these points is a numerical limitation,
not proof of economic infeasibility. A formulation that never materializes
these levels is needed to check their policies and scores.

## Reproduction

Run from this repository with the sibling Julia project instantiated.
The design SHA-256 was
`bbfd562c1cc266cd3c0075091e54860731d94fa40f755b2bb291b86cc94a0a44`.
The runs used Julia 1.12.6, the sibling checkout at `657a3c20`, and
JAX 0.4.30 with x64 on CPU. The name `schur_gpu` denotes the native JAX
matrix-sign implementation, not a claim about the device.

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 JULIA_NUM_THREADS=1
out=benchmarks/results/hlt-balanced
mkdir -p "$out"
python benchmarks/design_hlt_wide.py --output "$out/design.json"
for mode in balanced wide-jacobian; do
    julia --startup-file=no --project=../SurrogateNN_Estimation.jl \
      benchmarks/export_hlt_prior_reference.jl "$out/design.json" \
      "$out/$mode.jsonl" "--$mode" || exit 1
done
compare() {
    python benchmarks/validate_hlt_prior_parity.py --square-root --analytical --balanced \
      --design "$out/design.json" --reference "$out/$1.jsonl" --output "$out/$2.json" "${@:3}"
}
compare balanced ordinary --algorithm schur
compare wide-jacobian qz --algorithm schur
compare wide-jacobian native8 --algorithm schur_gpu --batch-size 8
compare wide-jacobian public8 --algorithm schur_gpu --batch-size 8 --numpyro
```

Each comparison writes its report and exits nonzero if any case fails or
is unresolved. Inspect all four reports. The observed counts were 463/467
for the ordinary Jacobian and 464/467 each for the other three. Do not
use the original unbalanced replay bundle for this comparison.
