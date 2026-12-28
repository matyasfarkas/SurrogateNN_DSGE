"""Cross-check first-order HLT policies, filters and scores at shared draws."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from surrogatenn_dsge import (
    hlt_log_productivity, parse_macro_model, with_hlt_normalized_units, with_hlt_steady_state,
)
from surrogatenn_dsge.inference import (
    _linear_state_space_from_first_order_solution_jax, _model_policy_jax,
)
from surrogatenn_dsge.parameter_sampling import (
    latin_hypercube_unit, sample_lhs_parameters, sample_prior_parameters,
)
from surrogatenn_dsge.parameters import get_parameter_names
from surrogatenn_dsge.statespace import (
    kalman_loglikelihood_per_period, square_root_policy_loglikelihood_per_period,
)

HERE = Path(__file__).resolve().parent
MODEL_SOURCE = HERE / "model_sources/Smets_Wouters_2007_HLT.jl"
TOLERANCES = {
    "steady": (1e-7, 1e-8),
    "units": (0., 1e-10),
    "log_productivity": (1e-10, 1e-10),
    "policy": (1e-7, 1e-7),
    "periods": (1e-7, 1e-7),
    "likelihood": (1e-6, 1e-8),
    "gradient": (1e-3, 1e-4),
}


def _equilibrium_failure(row):
    """A missing numerical reference alone is not an economic rejection."""
    if row.get("status") != "solution":
        return None
    share = row.get("consumption_share")
    if (row.get("detail") == "Nonpositive consumption share" and share is not None
            and np.isfinite(share) and share <= 0):
        return "consumption_rejection"
    if row.get("detail") in ("Equilibrium overflows Float64", "Equilibrium underflows Float64"):
        return "float64_range"
    return None


def design(count: int, seed: int) -> dict:
    names = get_parameter_names("phase1_18params") + ("csadjcost",)
    draws = [
        {"id": "baseline", "parameters": {}},
        {"id": "price", "parameters": {"cprobp": 0.66}},
        {"id": "investment", "parameters": {"csadjcost": 6.61584}},
    ]
    for i, support in enumerate(("phase1_18params_narrow", "phase1_18params")):
        for j, sampler in enumerate((sample_prior_parameters, sample_lhs_parameters)):
            sample = sampler(support, count, seed=seed + 2 * i + j)
            for k, theta in enumerate(sample.theta.T):
                draws.append({"id": f"{support}-{sample.method}-{k}",
                              "parameters": dict(zip(sample.names, theta))})
    return {"names": names, "draws": draws}


def all_free_design(count: int, seed: int, width_scale: float, width_floor: float) -> dict:
    """Use the same bounded parameter box as the HLT surrogate HMC runner."""
    if __package__:
        from .profile_surrogate_pipeline_gpu import _hlt_uniform_prior_arrays
    else:
        from profile_surrogate_pipeline_gpu import _hlt_uniform_prior_arrays

    model = parse_macro_model(MODEL_SOURCE.read_text())
    names = model.free_parameter_names
    center = np.asarray(model.parameter_values)[[model.parameter_names.index(n) for n in names]]
    lower, upper = _hlt_uniform_prior_arrays(
        names, center, width_scale=width_scale, width_floor=width_floor,
    )
    unit = latin_hypercube_unit(count, len(names), seed=seed)
    points = lower + unit.T * (upper - lower)
    draws = [{"id": "baseline", "parameters": {}}]
    draws.extend({"id": f"all-free-lhs-{i}", "parameters": dict(zip(names, theta))}
                 for i, theta in enumerate(points))
    return {"names": names, "draws": draws, "lower": lower.tolist(), "upper": upper.tolist()}


def numpyro_score(model, case, names, base, guess, rows, algorithm, square_root):
    """Exercise the public model API, canceling a constant test log prior."""
    import numpyro.distributions as dist
    from surrogatenn_dsge import evaluate_numpyro_kalman_log_density_jax

    bound = 200.0
    priors = {name: dist.Uniform(-bound, bound) for name in names}

    def objective(theta):
        joint = evaluate_numpyro_kalman_log_density_jax(
            model, case["observations"], priors, dict(zip(names, theta)),
            observables=case["observables"], base_parameter_values=base,
            static_equation_rows=rows, steady_state_initial_guess=guess,
            steady_state_tol=1e-10, qme_algorithm=algorithm, square_root=square_root,
            measurement_error_scale=0.0, jitter=0.0,
        )
        return joint + len(names) * np.log(2 * bound)

    return jax.jit(jax.value_and_grad(objective))


def _batches(fn, points, size):
    """Reuse the compiled shape, synchronizing each batch before stopping the clock."""
    if size < 1:
        raise ValueError("Expected positive batch size")
    run = jax.jit(jax.vmap(fn)) if size > 1 else fn
    for start in range(0, len(points), size):
        data = points[start:start + size]
        count = len(data)
        if count < size:
            data = np.pad(data, ((0, size - count), (0, 0)), mode="edge")
        begin = time.perf_counter()
        output = jax.device_get(run(jnp.asarray(data if size > 1 else data[0])))
        seconds = time.perf_counter() - begin
        for j in range(count):
            result = jax.tree_util.tree_map(lambda x: x[j], output) if size > 1 else output
            yield result, seconds / count


def compare(plan, reference, algorithm, square_root, *, numpyro=False, analytical=False,
            batch_size=1, balanced=False, normalized=False, timing_points=0):
    records = [json.loads(line) for line in reference.read_text().splitlines()]
    if not records or [row["draw"] for row in records] != plan["draws"]:
        raise ValueError("Julia draw list differs from requested design")
    if timing_points:
        if timing_points < len(records) or batch_size < 1 or timing_points % batch_size:
            raise ValueError("Timing points must cover the design in whole warm batches")
        records = [records[i % len(records)] for i in range(batch_size + timing_points)]
    payload = json.loads((HERE / "results/test_payloads.json").read_text())
    case = next(c for c in payload["cases"] if c["name"] == "medium_sw07_hlt")
    model = parse_macro_model(MODEL_SOURCE.read_text())
    if balanced and not (analytical and square_root):
        raise ValueError("Balanced units require --analytical --square-root")
    if normalized:
        if not balanced:
            raise ValueError("Normalized levels require --balanced")
        model = with_hlt_normalized_units(model)
    elif analytical:
        model = with_hlt_steady_state(model, balanced=balanced)
    if balanced and set(model._jax_level_names).intersection(case["observables"]):
        raise ValueError("HLT observations must be in original units")
    variables = list(model.timings.var)
    levels = np.array([name in model._jax_level_names for name in variables])
    inputs = [name + "₍₋₁₎" for name in model.timings.past_not_future_and_mixed]
    inputs.extend(name + "₍ₓ₎" for name in model.timings.exo)
    names = plan["names"]
    indices = np.array([model.parameter_names.index(name) for name in names])
    labels, y = model._coerce_observations(case["observations"], observables=case["observables"])
    obs = model.resolve_observable_indices(labels)
    steady = np.asarray(case["reference_steady_state"])
    guess = model._extract_base_steady_state(steady)
    base = model.resolve_parameter_values(parameter_values=model.parameter_values, steady_state=steady)
    rows = model._first_order_static_equation_rows_for_values(steady, base)
    if analytical:
        rows = model._jax_static_rows
    public_score = (
        numpyro_score(model, case, names, base, guess, rows, algorithm, square_root)
        if numpyro else None
    )

    def equilibrium(theta):
        result = model.solve_steady_state_jax(
            parameter_values=base.at[indices].set(theta), initial_guess=guess, tol=1e-10,
        )
        log_scale = hlt_log_productivity(model, result.parameter_values) if normalized else 0.
        return (result.steady_state, result.parameter_values), (
            result.converged, result.residual_norm, result.iterations, log_scale,
        )

    def policy_fn(point):
        result = _model_policy_jax(
            model, *point, static_equation_rows=rows, qme_algorithm=algorithm,
            balanced_output=balanced,
        )
        return result.solution_matrix, result.converged

    def likelihood(ss, policy):
        if square_root:
            periods = square_root_policy_loglikelihood_per_period(
                policy, model.timings.past_not_future_and_mixed_idx, obs,
                y - ss[jnp.asarray(obs), None],
            )
            return periods.sum(), periods
        system = _linear_state_space_from_first_order_solution_jax(
            policy, model, obs, measurement_error_scale=0.0,
        )
        periods = kalman_loglikelihood_per_period(
            system, y - ss[jnp.asarray(obs), None], jitter=0.0,
        )
        return periods.sum(), periods

    # Keep the equilibrium solve out of the differentiated filter's XLA graph.
    forward = jax.jit(equilibrium)
    policy_forward = jax.jit(policy_fn)
    filter_grad = jax.jit(jax.value_and_grad(likelihood, argnums=(0, 1), has_aux=True))
    filter_only = jax.jit(likelihood)

    @jax.jit
    def policy_pullback(point, cotangent):
        return jax.vjp(policy_fn, point, has_aux=True)[1](cotangent)[0]

    @jax.jit
    def equilibrium_pullback(theta, cotangent):
        return jax.vjp(equilibrium, theta, has_aux=True)[1](cotangent)[0]

    def evaluate(theta):
        point, ss_info = forward(theta)
        policy, policy_ok = policy_forward(point)
        (total, periods), (direct, policy_bar) = filter_grad(point[0], policy)
        state_bar, params_bar = policy_pullback(point, policy_bar)
        gradient = equilibrium_pullback(theta, (direct + state_bar, params_bar))
        return total, gradient, ss_info, policy_ok, point[0], policy, periods

    print("Starting", algorithm, "on", jax.devices(), "NumPyro:", numpyro, "batch", batch_size, flush=True)
    points = np.tile(np.asarray(base[indices]), (len(records), 1))
    for i, row in enumerate(records):
        draw = row["draw"]
        if row.get("status", "ok") == "ok" and ("units" in row) != balanced:
            raise ValueError("Julia and Python policy units differ")
        if row.get("status", "ok") == "ok" and ("log_productivity" in row) != normalized:
            raise ValueError("Julia and Python steady-state units differ")
        if balanced and row.get("status") == "ok":
            units = np.asarray(row["units"], dtype=float)
            if (units.shape != levels.shape or not np.all(np.isfinite(units) & (units > 0))
                    or not np.array_equal(units, np.where(levels, row["steady"], 1.))):
                raise ValueError("Invalid policy unit vector in Julia reference")
        if square_root and row.get("status", "ok") == "ok":
            row["periods"] = row["factor_periods"]
            row["gradient"] = row["factor_gradient"]
        if (row["variables"] != variables or row["inputs"] != inputs or
                list(names) != row["names"]):
            raise ValueError("Inconsistent variable, input or score labels")
        for name, value in draw["parameters"].items():
            points[i, names.index(name)] = value
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite design")
    results = []
    run = public_score if numpyro else evaluate
    for i, (output, seconds) in enumerate(_batches(run, points, batch_size)):
        row = records[i]
        draw = row["draw"]
        diagnostics = {"id": draw["id"], "passed": True}
        values = {}
        if public_score is not None:
            total, gradient = output
        else:
            total, gradient, ss_info, policy_ok, ss, policy, periods = output
            ss_ok, residual, iterations, log_scale = ss_info
            ok = bool(ss_ok and policy_ok)
            diagnostics.update(converged=ok, passed=ok, steady_ok=bool(ss_ok),
                               policy_ok=bool(policy_ok), iterations=int(iterations),
                               residual=float(residual) if np.isfinite(residual) else None)
        diagnostics["seconds"] = seconds
        diagnostics["reference"] = row.get("status", "ok")
        failure = _equilibrium_failure(row) if balanced else None
        if failure is not None:
            rejected = bool(np.isneginf(total)) if numpyro else not bool(ss_ok)
            diagnostics.update(reference=failure, detail=row["detail"], rejected=rejected,
                               passed=(failure == "consumption_rejection" and rejected))
            print(i + 1, draw["id"], failure, "rejected:", rejected, flush=True)
            results.append(diagnostics)
            continue
        if ("stable" in row and row["stable"] != row["expected"]
                and row.get("min_gap", 0.0) is not None and row.get("min_gap", 0.0) > 1e-8):
            diagnostics["reference"] = "root_count_rejection"
            diagnostics["stable"] = row["stable"]
            diagnostics["passed"] = (bool(np.isneginf(total)) if numpyro
                                     else bool(ss_ok and not policy_ok))
            print(i + 1, draw["id"], "root count", row["stable"], diagnostics["passed"], flush=True)
            results.append(diagnostics)
            continue
        if diagnostics["reference"] != "ok":
            diagnostics["passed"] = False
            diagnostics["detail"] = row.get("detail", "")
            print(i + 1, draw["id"], "Julia reference unavailable", diagnostics, flush=True)
            results.append(diagnostics)
            continue
        if "periods" not in row:
            raise ValueError("Wide Julia references require --square-root")
        row["likelihood"] = sum(row["periods"])
        if public_score is None:
            replay, _ = filter_only(jnp.asarray(row["steady"]), jnp.asarray(row["policy"]))
            delta = abs(float(replay) - row["likelihood"])
            diagnostics["shared_policy_error"] = delta if np.isfinite(delta) else None
            values.update(steady=ss, policy=policy, periods=periods)
            if balanced:
                values["units"] = np.where(levels, ss, 1.)
            if normalized:
                values["log_productivity"] = log_scale
        values.update(likelihood=total, gradient=gradient)
        for key, value in values.items():
            atol, rtol = TOLERANCES[key]
            target = np.asarray(row[key])
            if value.shape != target.shape:
                raise ValueError(f"{key} shape mismatch: {value.shape} vs {target.shape}")
            error = np.abs(value - target)
            ratio = error / (atol + rtol * np.abs(target))
            finite = bool(np.isfinite(ratio).all())
            passed = finite and bool(ratio.max() <= 1)
            diagnostics["passed"] &= passed
            diagnostics[key] = {"max_abs": float(error.max()) if finite else None,
                                "tolerance_ratio": float(ratio.max()) if finite else None}
            if key == "gradient":
                diagnostics[key]["worst"] = names[int(ratio.argmax())]
        print(i + 1, "/", len(records), draw["id"], total,
              "OK" if diagnostics["passed"] else "FAIL", f'{diagnostics["seconds"]:.4f}s', flush=True)
        results.append(diagnostics)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261015)
    parser.add_argument("--all-free", action="store_true", help="Design an HLT HMC box sweep")
    parser.add_argument("--width-scale", type=float, default=0.01)
    parser.add_argument("--width-floor", type=float, default=1e-4)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--square-root", action="store_true")
    parser.add_argument("--numpyro", action="store_true",
                        help="Compare only log likelihood and score via the public NumPyro API")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--timing-points", type=int, default=0,
                        help="Cycle through verified cases for this many full-batch warm evaluations")
    parser.add_argument("--balanced", action="store_true", help="Check relative equilibrium and policy units")
    parser.add_argument("--normalized", action="store_true", help="Express levels in productivity units")
    parser.add_argument("--analytical", action="store_true", help="Use the HLT balanced-growth equilibrium")
    parser.add_argument("--algorithm", choices=("schur", "schur_gpu"), default="schur")
    args = parser.parse_args()
    if args.require_gpu and (
        args.reference is None or args.algorithm != "schur_gpu" or jax.default_backend() != "gpu"
    ):
        parser.error("--require-gpu needs a GPU backend, --algorithm schur_gpu and --reference")
    if not jax.config.jax_enable_x64:
        parser.error("HLT parity requires JAX x64")
    if args.reference is None:
        plan = (all_free_design(args.count, args.seed, args.width_scale, args.width_floor)
                if args.all_free else design(args.count, args.seed))
        args.design.write_text(json.dumps(plan, indent=2, allow_nan=False))
    else:
        if args.output is None:
            parser.error("--output is required with --reference")
        results = compare(json.loads(args.design.read_text()), args.reference, args.algorithm,
                          args.square_root, numpyro=args.numpyro, analytical=args.analytical,
                          batch_size=args.batch_size, balanced=args.balanced, normalized=args.normalized,
                          timing_points=args.timing_points)
        steady = results[args.batch_size:]
        report = {"algorithm": args.algorithm, "device": jax.default_backend(), "square_root": args.square_root,
                  "device_kind": jax.devices()[0].device_kind, "jax": jax.__version__,
                  "design_sha256": hashlib.sha256(args.design.read_bytes()).hexdigest(),
                  "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                  "analytical": args.analytical, "numpyro": args.numpyro,
                  "balanced": args.balanced, "normalized": args.normalized,
                  "batch_size": args.batch_size,
                  "timing_points": args.timing_points,
                  "first_batch_seconds": sum(x["seconds"] for x in results[:args.batch_size]),
                  "warm_seconds_per_point": sum(x["seconds"] for x in steady) / len(steady) if steady else None,
                  "tolerances": TOLERANCES, "results": results}
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
        for kind in sorted({row["reference"] for row in results}):
            group = [row for row in results if row["reference"] == kind]
            print(kind, sum(row["passed"] for row in group), "passed of", len(group))
        print(sum(row["passed"] for row in results), "passed of", len(results))
        raise SystemExit(int(not all(row["passed"] for row in results)))
