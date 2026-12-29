# SurrogateNN_DSGE: HLT replication companion

This snapshot contains the Python/JAX implementation, Julia reference
exporters, synthetic observations and numerical checks for the HLT
first-order benchmark. It is research software, not a replacement for
all of MacroModelling.jl. Cite the **commit hash** used for a result.

## What matched?

We compared Julia and Python at [467 distinct parameter vectors](docs/hlt41_design.json)
using 80 quarters of synthetic data. The design includes prior draws and
stress tests. Four coordinates have sensitivity intervals rather than
estimated priors. These tests do not cover every point of a continuous prior.

| Julia reference criterion | Cases | Python/JAX result |
|---|---:|---|
| Positive consumption share and 26 stable roots for 26 states | 461 | Steady states in productivity units, first-order policies, period and total likelihoods, and all 41 likelihood derivatives matched within tolerance. |
| Nonpositive consumption share | 3 | Rejected. |
| 28 stable roots for 26 states | 3 | Rejected even if a numerical policy was returned. |

The comparison uses the stable-root count, not just the Julia solver's
success flag. Two of the three root-count failures returned numerical
policies. See the [method and tolerances](docs/hlt_normalized_cpu.md)
and [case-level errors](docs/hlt_normalized_cpu.csv). Each error ratio
divides the absolute difference by the allowed error; a ratio above one
fails. The earlier audits document intermediate failures, not extra draws.

The [M4 and GPU replay](docs/hlt41_gpu_comparison.md) used the same
reference cases at batch sizes 64, 128 and 256. The eight-chain static
HMC comparison tested a **local uniform prior**, not the wide design.
Within each of two matched random streams CPU and GPU made identical
retained acceptance decisions. Only one stream passed all convergence
criteria. Keep [both results](docs/hlt41_gpu_comparison.json) when
reporting performance.

The [16 to 128 chain sweep](docs/hlt41_sweep.md) used the same local
target and the passing stream setting. All four pairs met the criteria.
At 128 chains, the RTX 4090 produced 12.00 times the M4's minimum bulk
ESS per second during retained sampling. The M4 resumed from a checkpoint,
so we exclude that pair from total-time comparisons. At 64 chains the
ratio including setup and warmup was 6.96. These are first-order results.

The separate [nonlinear posterior audit](docs/hlt18_posterior.md)
matches 8,000 Julia log densities for an 18-parameter gated surrogate.
Two retained divergences prevent a sampler pass. It is not a validation
against a direct SEP posterior. Historical Gal&iacute; tests cover the
[first-order model](paper/generated/gali_core_parity_evidence.md),
[short stochastic extended paths](paper/generated/gali_sep_parity_evidence.md)
and [one likelihood transition](paper/generated/gali_sep_likelihood_evidence.md).
Their reports identify the revisions tested. They have not been rerun
as part of this snapshot.

## Check the evidence

From a checkout of this branch, run the following with Python 3.9 or later.
No package installation or GPU is needed for this step.

```bash
python3 scripts/check_paper_evidence.py
```

This checks the design and observation hashes, draw labels, reported
errors, diagnostic thresholds and timing arithmetic. It does **not**
recompute the solutions. Raw draws, Julia exports and machine logs are
not in the public archive.

## Run the software

For a CPU development environment use Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "jax==0.4.30" "jaxlib==0.4.30" "numpyro==0.19.0" -e ".[dev]"
surrogatenn-dsge smoke --dtype float64 --json
python -m pytest -q -rs
```

Tests requiring external model files skip when those files are absent.
For a new Julia comparison, supply an authorized copy of
`benchmarks/model_sources/Smets_Wouters_2007_HLT.jl` and an instantiated
Julia environment at `../SurrogateNN_Estimation.jl`. Run the evidence
check again to verify the model hash. Then follow the
[CPU reference procedure](docs/hlt_normalized_cpu.md#reproduction)
and the [HMC replay instructions](docs/hlt41_hmc.md#reproduction).
Do not distribute the resulting private GPU bundle. The
[third-party notices](THIRD_PARTY_NOTICES.md) explain the model access
restriction. Without this input the public deposit is **not** a
self-contained HLT replication.
