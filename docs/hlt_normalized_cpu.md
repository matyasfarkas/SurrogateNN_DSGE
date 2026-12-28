# HLT CPU validation in productivity units

See the [matched RTX 4080 Super and M4 replay](hlt_4080_super_cpu_parity.md)
for the subsequent GPU validation and timings.

All five CPU replays matched the **same 467-case design** from the
[prior audit](hlt_wide_cpu.md): 461 numerical solutions, three
nonpositive consumption shares and three cases with 28 stable roots for
26 states. No draws were removed. This is a finite stress test, not a
proof over the continuous support. The four supplemental sensitivity
intervals are not estimated priors.

Each replay checked the likelihood and all 41 likelihood derivatives at
each of the 461 determinate points (18,901 partial derivatives per run).
CPU QZ and native JAX at batch sizes 1, 8 and 32 also checked steady
states, log productivity, scale vectors, relative policies and 80 period
contributions. NumPyro at batch size 8 checked the total and score after
removing a constant test prior. The data are synthetic. This tests
first-order estimation inputs, not SEP, OBCs, posterior sampling or
GPU performance.

The [draw-level results](hlt_normalized_cpu.csv) show the largest ratio
of error to the existing absolute-plus-relative tolerance over the
applicable runs. The additional log productivity check uses 1e-10 for
both tolerances. All ratios were below one. The largest policy ratio
was 0.948 at `stress41-high-calfa` for native JAX at batch size 8.
This is the first case to inspect if accelerator arithmetic changes the
result. Maximum total likelihood and gradient ratios were 0.187 and 0.017,
respectively, rounded up.

| Previously unresolved draw | Julia log likelihood | Largest absolute difference across runs |
|---|---:|---:|
| stress41-lhs-57 | -782131.898927 | 1.59e-6 |
| stress41-lhs-126 | -6950.812369 | 8.90e-8 |
| stress41-high-calfa | -2055.883696 | 1.03e-8 |

## Change of units

Let P be steady output per hour, a the capital share, f the gross price
markup and r the steady rental rate. The factor demands imply
`log(P) = (a log(a/r) - log(f)) / (1-a)`. At high capital shares P may
exceed Float64 even though growth rates and relative policies are finite.
The new opt-in adapter divides quantities, wages and the price recursions
by P, marginal utility by P raised to minus risk aversion, and the first
two wage recursions by the corresponding powers of P (see the adapter
docstring). The only factor left in production and marginal cost is
`P**(a-1) = f * (r/a)**a`. The equations use that expression, never P.
The seven observables and shock innovations keep their original units.

Julia checks the original **unscaled** equations at 4096-bit precision,
then differentiates the parsed dynamics with BigFloat and ForwardDiff.
The normalized exporter changes reporting units after constructing the
relative Jacobian. Schur and filtering still run in Float64. The original
and normalized Julia reports gave identical numerical policies, period
contributions and scores on the 458 previously solved cases. The ordinary
Float64 Jacobian is not the reference; see the [wage-tail discrepancy](hlt_balanced_cpu.md).

Two of the new cases have stationary roots above 0.99997. Both filters
now allow up to 32 covariance doublings rather than failing at 20.
The stopping threshold is unchanged at 1e-10. An exact stationary AR(1)
test checks the likelihood and derivative at 0.999994 and rejection at
and above one. At the three new HLT cases an additional CPU QZ
fourth-order finite-difference check passed all 123 derivatives at each
of three step scales (0.001, 0.0005 and 0.00025, using a smaller
capital-share step of 0.0025 times its distance to one). Narrower steps
were sensitive to subtraction error for small derivatives of the first
case. The primary score comparison is against Julia AD.

```python
from pathlib import Path
from surrogatenn_dsge import parse_macro_model, with_hlt_normalized_units

source = Path("benchmarks/model_sources/Smets_Wouters_2007_HLT.jl").read_text()
model = with_hlt_normalized_units(parse_macro_model(source))
options = dict(qme_algorithm="schur_gpu", steady_state_tol=1e-10,
               square_root=True, measurement_error_scale=0., jitter=0.)
```

Construct the model before tracing. Use these options with the JAX or
NumPyro Kalman likelihood. Do not mix raw level initial conditions or
level observations with the transformed model. Its reported steady state
is in productivity units, not original physical levels.

## Reproduction

From the Python root, using the instantiated sibling Julia checkout:

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 JULIA_NUM_THREADS=1
out=benchmarks/results/hlt-normalized
mkdir -p "$out"
cp docs/hlt41_design.json "$out/design.json"
julia --startup-file=no --project=../SurrogateNN_Estimation.jl \
  benchmarks/export_hlt_prior_reference.jl "$out/design.json" "$out/normalized.jsonl" --normalized
compare() {
    python benchmarks/validate_hlt_prior_parity.py --square-root --analytical --balanced --normalized \
      --design "$out/design.json" --reference "$out/normalized.jsonl" --output "$out/$1.json" "${@:2}"
}
compare qz --algorithm schur
for b in 1 8 32; do
    compare "native$b" --algorithm schur_gpu --batch-size "$b" || exit 1
done
compare numpyro8 --algorithm schur_gpu --batch-size 8 --numpyro
python benchmarks/prepare_hlt_gpu_replay.py "$out" --normalized
```

On a CUDA host in a clean directory with a CUDA-enabled x64 JAX and
NumPyro, extract `hlt_gpu_replay.tar.gz` and run
`bash hlt_gpu_replay/benchmarks/run_hlt_gpu_replay.sh`. Do not export
the CPU environment variables there. The script checks hashes and
requires a GPU backend. The archive does not need Julia or GitHub access.

## Additional nonlinear models

The template [test_nonlinear_cpu_parity.py](../tests/test_nonlinear_cpu_parity.py)
checks RBC_Dynare, RBC_baseline and FS2000 at calibration and a second
parameter point, using one synthetic 32-period data set per model. It
checks all nine free parameter derivatives per point, in addition to
steady states, first-order policies, period contributions and totals.
The test requires the sibling model sources and checks their hashes.
FS2000 includes two lead auxiliaries; the steady-state solver now accepts
the full previous solution as a guess and extracts the 16 base variables.

```bash
julia --startup-file=no --project=../SurrogateNN_Estimation.jl \
  benchmarks/export_nonlinear_cpu_reference.jl ../SurrogateNN_Estimation.jl/models \
  "$out/models.json"
python -m pytest -q tests/test_nonlinear_cpu_parity.py tests/test_hlt_prior_parity.py
```

To add models, extend `NONLINEAR_CASES` in the exporter and the Python
parameterization. Review the regenerated reference before updating the
checked-in fixture. The test uses Python's own calibration as its initial
guess, not the Julia solution.
