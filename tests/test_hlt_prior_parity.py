from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

requires_hlt = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "benchmarks/model_sources/Smets_Wouters_2007_HLT.jl").is_file(),
    reason="Requires the separately supplied HLT model; see THIRD_PARTY_NOTICES.md",
)


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import validate_hlt_prior_parity

    return validate_hlt_prior_parity


@requires_hlt
def test_hlt_box_sweep_covers_all_and_only_free_parameters(audit):
    plan = audit.all_free_design(4, seed=42, width_scale=0.01, width_floor=1e-4)
    model = audit.parse_macro_model(audit.MODEL_SOURCE.read_text())
    assert len(plan["names"]) == 41
    assert tuple(plan["names"]) == model.free_parameter_names
    assert plan["draws"][0] == {"id": "baseline", "parameters": {}}
    values = np.array([[draw["parameters"][n] for n in plan["names"]]
                       for draw in plan["draws"][1:]])
    lower, upper = np.asarray(plan["lower"]), np.asarray(plan["upper"])
    strata = np.floor(4 * (values - lower) / (upper - lower))
    np.testing.assert_array_equal(np.sort(strata, axis=0), np.tile(np.arange(4)[:, None], (1, 41)))


def test_julia_sw07_moment_priors_are_truncated_not_rescaled(audit):
    import design_hlt_wide as wide

    spec = wide.sw07_priors("""dists = [
    Beta(0.5, 0.10, 0.5, 0.95, μσ = true), # cprobp
    InverseGamma(0.1, 2.0, 0.01, 3.0, μσ = true), # z_ea
    Gamma(0.25, 0.1, 0.01, 2.0, μσ = true), # constebeta
    Normal(0.0, 2.0, -10.0, 10.0), # constelab
    ]""")
    assert spec["cprobp"][:2] == (0.5, 0.95)
    for name, moments in zip(spec, [(0.5, 0.1), (0.1, 2.), (0.25, 0.1), (0., 2.)]):
        law = spec[name][2]
        np.testing.assert_allclose([law.mean(), law.std()], moments)


def test_batched_validation_does_not_count_padding_or_reorder(audit):
    values = np.arange(15, dtype=float).reshape(5, 3)
    result = list(audit._batches(lambda x: (x, x.sum()), values, 4))
    assert len(result) == len(values)
    np.testing.assert_allclose([output[0] for output, _ in result], values)
    np.testing.assert_allclose([output[1] for output, _ in result], values.sum(axis=1))


def test_reference_selection_preserves_unresolved_draws_and_rejections(audit):
    from prepare_hlt_gpu_replay import split_cases

    names = [f"p{i}" for i in range(41)]
    draws = [{"id": str(i), "parameters": {}} for i in range(3)]
    plan = {"names": names, "draws": draws}
    missing = [dict(names=names, draw=d, status="solution") for d in draws]
    fallback = [dict(r, stable=26, expected=26, min_gap=0.01, status="ok") for r in missing]
    fallback[1].update(stable=28, status="solution")
    fallback[2] = missing[2]
    accepted, failed = split_cases(plan, missing, fallback)
    assert [r["draw"] for r in accepted] == draws[:2]
    assert failed[0]["draw"] == draws[2]
    with pytest.raises(ValueError, match="Incomplete"):
        split_cases(plan, missing, fallback[:-1])
    with pytest.raises(ValueError, match="Conflicting"):
        split_cases(plan, [dict(missing[0], stable=27), *missing[1:]], fallback)


@requires_hlt
def test_analytical_hlt_equilibrium_and_public_policy(audit):
    import jax
    import surrogatenn_dsge as dsge

    model = dsge.with_hlt_steady_state(audit.parse_macro_model(audit.MODEL_SOURCE.read_text()))
    case = next(c for c in json.loads((audit.HERE / "results/test_payloads.json").read_text())["cases"]
                if c["name"] == "medium_sw07_hlt")
    result = model.solve_steady_state_jax()
    result.require_convergence()
    np.testing.assert_allclose(result.steady_state, case["reference_steady_state"], atol=1e-8)
    get = lambda key: result.steady_state[model.timings.var.index(key)]
    assert 0 < get("c") < get("y") and get("lab") > 0 and get("r") > get("pinf")
    np.testing.assert_allclose(get("y"), get("c") + get("inve") + get("gy") * get("y"))
    bad = dsge.assemble_parameter_vector(model, {"cg": 1.0})
    assert not model.solve_steady_state_jax(parameter_values=bad).converged

    def policy(x):
        r = dsge.solve_first_order_model_jax(
            model, parameter_values={"cprobp": x}, qme_algorithm="schur_gpu", steady_state_tol=1e-10,
        )
        return r.solution_matrix, r.converged

    solution, ok = jax.jit(policy)(0.66)
    assert ok
    updated = dsge.assemble_parameter_vector(model, {"cprobp": 0.66})
    point = model.solve_steady_state_jax(parameter_values=updated)
    reference = model.solve_first_order(parameter_values=point.parameter_values,
                                        steady_state=point.steady_state, qme_algorithm="schur")
    assert reference.solution.converged
    np.testing.assert_allclose(solution, reference.solution.solution_matrix, rtol=1e-7, atol=1e-7)


@requires_hlt
def test_balanced_hlt_wage_tail_matches_julia(audit):
    import jax
    import jax.numpy as jnp
    import surrogatenn_dsge as dsge

    reference = json.loads((Path(__file__).parent / "fixtures/hlt_wage_tail.json").read_text())
    case = next(c for c in json.loads((audit.HERE / "results/test_payloads.json").read_text())["cases"]
                if c["name"] == "medium_sw07_hlt")
    model = dsge.with_hlt_steady_state(audit.parse_macro_model(audit.MODEL_SOURCE.read_text()),
                                       balanced=True)
    names = reference["names"]
    assert tuple(names) == model.free_parameter_names
    point = reference["draw"]["parameters"]
    params = dsge.assemble_parameter_vector(model, point)
    ss = model.solve_steady_state_jax(parameter_values=params, tol=1e-10)
    ss.require_convergence()
    assert 0 < ss.steady_state[model.timings.var.index("gamw1")] < 1e-300

    def score(theta, algorithm="schur_gpu"):
        return dsge.kalman_loglikelihood_from_model_jax(
            model, case["observations"], observables=case["observables"],
            parameter_values=dict(zip(names, theta)), steady_state_tol=1e-10,
            qme_algorithm=algorithm, square_root=True, measurement_error_scale=0., jitter=0.,
        )

    run = jax.jit(jax.value_and_grad(score))
    theta = jnp.array([point[name] for name in names])
    total, gradient = run(theta)
    np.testing.assert_allclose(total, sum(reference["factor_periods"]), atol=1e-6, rtol=1e-8)
    np.testing.assert_allclose(gradient, reference["factor_gradient"], atol=1e-3, rtol=1e-4)
    # Check the derivative without AD as well. A wider capital-share stencil
    # would push one of the wage recursions out of Float64 range.
    evaluate = jax.jit(lambda x: score(x, "schur"))
    steps = 2.5e-5 * np.clip(np.abs(theta), 0.01, 1.)

    def difference(dx):
        return float(evaluate(theta + dx)) - float(evaluate(theta - dx))

    finite_difference = [(8 * difference(dx) - difference(2 * dx)) / (12 * h)
                         for dx, h in zip(np.diag(steps), steps)]
    np.testing.assert_allclose(finite_difference, reference["factor_gradient"], atol=1e-3, rtol=1e-4)
    rejected, _ = run(theta.at[names.index("cg")].set(1.0))
    assert np.isneginf(rejected)


def test_reference_failure_is_not_automatically_an_economic_rejection(audit):
    row = dict(status="solution", detail="Nonpositive consumption share")
    assert audit._equilibrium_failure(row) is None
    assert audit._equilibrium_failure(dict(row, consumption_share=0.1)) is None
    assert audit._equilibrium_failure(dict(row, consumption_share=-0.1)) == "consumption_rejection"
    for error in ("overflows", "underflows"):
        assert audit._equilibrium_failure(dict(row, detail=f"Equilibrium {error} Float64")) == "float64_range"


def test_normalized_replay_does_not_drop_unresolved_draws(audit):
    from prepare_hlt_gpu_replay import normalized_cases

    names = [f"p{i}" for i in range(41)]
    draws = [{"id": str(i), "parameters": {}} for i in range(2)]
    plan = dict(names=names, draws=draws)
    rejection = dict(names=names, draw=draws[0], status="solution", detail="Nonpositive consumption share",
                     consumption_share=-0.1)
    roots = dict(names=names, draw=draws[1], status="solution", stable=28, expected=26,
                 min_gap=1e-3, wide_jacobian=True, log_productivity=5.0)
    assert normalized_cases(plan, [rejection, roots]) == [rejection, roots]
    with pytest.raises(ValueError, match="Incomplete"):
        normalized_cases(plan, [rejection])
    with pytest.raises(ValueError, match="Missing"):
        normalized_cases(plan, [dict(rejection, detail="Equilibrium overflows Float64"), roots])
    with pytest.raises(ValueError, match="Incomplete"):
        normalized_cases(plan, [rejection, dict(roots, stable=26, status="filter")])


@requires_hlt
def test_hlt_productivity_units_preserve_steady_levels_and_resource_constraint(audit):
    import surrogatenn_dsge as dsge

    original = audit.parse_macro_model(audit.MODEL_SOURCE.read_text())
    model = dsge.with_hlt_normalized_units(original)
    raw = dsge.with_hlt_steady_state(original).solve_steady_state_jax()
    norm = model.solve_steady_state_jax()
    raw.require_convergence()
    norm.require_convergence()
    scale = np.exp(dsge.hlt_log_productivity(model, norm.parameter_values))
    for key in ("c", "y", "w", "k", "inve", "gam1", "gam2", "gam3"):
        i = model.timings.var.index(key)
        np.testing.assert_allclose(scale * norm.steady_state[i], raw.steady_state[i], rtol=1e-12)
    for key in ("dy", "dc", "dinve", "dwobs", "labobs", "pinfobs", "robs"):
        i = model.timings.var.index(key)
        np.testing.assert_allclose(norm.steady_state[i], raw.steady_state[i], atol=1e-12)
    with pytest.raises(ValueError, match="freshly parsed"):
        dsge.with_hlt_normalized_units(model)
    for alpha in (0.24, 0.97, 0.999):
        p = dsge.assemble_parameter_vector(model, {"calfa": alpha, "cg": 0.05})
        result = model.solve_steady_state_jax(parameter_values=p, tol=1e-10)
        result.require_convergence()
        v = dict(zip(model.timings.var, result.steady_state))
        assert v["c"] > 0 and v["inve"] > 0
        np.testing.assert_allclose(v["y"], v["c"] + v["inve"] + v["gy"] * v["y"])
        np.testing.assert_allclose(v["y"], v["lab"])


@requires_hlt
def test_normalized_hlt_float64_range_against_julia(audit):
    import jax
    import jax.numpy as jnp
    import surrogatenn_dsge as dsge

    fixture = json.loads((Path(__file__).parent / "fixtures/hlt_normalized_range.json").read_text())
    case = next(c for c in json.loads((audit.HERE / "results/test_payloads.json").read_text())["cases"]
                if c["name"] == "medium_sw07_hlt")
    model = dsge.with_hlt_normalized_units(audit.parse_macro_model(audit.MODEL_SOURCE.read_text()))
    names = fixture["names"]
    assert tuple(names) == model.free_parameter_names

    def likelihood(theta):
        return dsge.kalman_loglikelihood_from_model_jax(
            model, case["observations"], observables=case["observables"],
            parameter_values=dict(zip(names, theta)), steady_state_tol=1e-10,
            qme_algorithm="schur_gpu", square_root=True, measurement_error_scale=0., jitter=0.,
        )

    run = jax.jit(jax.value_and_grad(likelihood))
    for ref in fixture["cases"]:
        point = ref["draw"]["parameters"]
        params = dsge.assemble_parameter_vector(model, point)
        ss = model.solve_steady_state_jax(parameter_values=params, tol=1e-10)
        ss.require_convergence()
        np.testing.assert_allclose(dsge.hlt_log_productivity(model, ss.parameter_values),
                                   ref["log_productivity"], rtol=1e-10, atol=1e-10)
        total, gradient = run(jnp.array([point[name] for name in names]))
        np.testing.assert_allclose(total, ref["likelihood"], rtol=1e-8, atol=1e-6)
        np.testing.assert_allclose(gradient, ref["gradient"], rtol=1e-4, atol=1e-3)


def test_numpyro_audit_detects_wrong_score_at_correct_likelihood(audit, tmp_path, monkeypatch):
    pytest.importorskip("numpyro")
    source = tmp_path / "ar.jl"
    source.write_text("""
    @model ar begin
        x[0] = persistence * x[-1] + eps[x]
    end
    @parameters ar begin
        rho = 0.1
        persistence = 2 * rho
    end
    """)
    monkeypatch.setattr(audit, "MODEL_SOURCE", source)
    monkeypatch.setattr(audit, "HERE", tmp_path)
    x, y = 0.5, 1.0
    case = {"name": "medium_sw07_hlt", "observables": ["x"], "observations": [[x, y]],
            "reference_steady_state": [0.0]}
    (tmp_path / "results").mkdir()
    (tmp_path / "results/test_payloads.json").write_text(json.dumps({"cases": [case]}))
    draws = [{"id": key, "parameters": {"rho": 0.2}} for key in ("correct", "wrong")]
    p = 2 * draws[0]["parameters"]["rho"]
    # Exact stationary AR(1) density, unit shock variance, derivative w.r.t. rho.
    periods = [-0.5 * (np.log(2 * np.pi / (1 - p**2)) + x**2 * (1 - p**2)),
               -0.5 * (np.log(2 * np.pi) + (y - p*x)**2)]
    score = 2 * (x*y - p / (1 - p**2))
    rows = [{"draw": draw, "variables": ["x"], "inputs": ["x₍₋₁₎", "eps₍ₓ₎"],
             "names": ["rho"], "factor_periods": periods, "factor_gradient": [g]}
            for draw, g in zip(draws, (score, 0.0))]
    reference = tmp_path / "ref.jsonl"
    reference.write_text("\n".join(map(json.dumps, rows)))
    result = audit.compare({"names": ["rho"], "draws": draws}, reference,
                           "schur_gpu", square_root=True, numpyro=True)
    assert [r["passed"] for r in result] == [True, False]
    assert result[1]["likelihood"]["max_abs"] < 1e-10
    assert result[1]["gradient"]["worst"] == "rho"
