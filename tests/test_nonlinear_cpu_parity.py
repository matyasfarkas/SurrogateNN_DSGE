"""First-order solutions of nonlinear models, against Julia, not nonlinear policies."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from surrogatenn_dsge import (
    kalman_loglikelihood_from_model_jax, parse_macro_model, solve_first_order_model_jax,
)
from surrogatenn_dsge.statespace import square_root_policy_loglikelihood_per_period


HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[1] / "SurrogateNN_Estimation.jl/models"
CASES = json.loads((HERE / "fixtures/nonlinear_cpu_reference.json").read_text())["cases"]


@pytest.mark.parametrize("name", ["RBC_Dynare", "RBC_baseline", "FS2000"])
def test_nonlinear_cpu_reference(name):
    case = CASES[name]
    path = MODELS / (name + ".jl")
    if not path.exists():
        pytest.skip("Requires the sibling Julia model sources")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == case["source_sha256"]
    model = parse_macro_model(path.read_text())
    t = model.timings
    assert set(case["names"]) == set(model.free_parameter_names)
    assert tuple(x.replace("ᴸ⁽¹⁾", "__L1") for x in case["variables"]) == t.var
    assert tuple(case["states"]) == t.past_not_future_and_mixed
    assert tuple(case["shocks"]) == t.exo
    initial = model.solve_steady_state(tol=1e-10)
    assert initial.converged
    rows = model._first_order_static_equation_rows_for_values(
        initial.steady_state, initial.parameter_values,
    )
    options = dict(steady_state_initial_guess=np.asarray(initial.steady_state),
                   static_equation_rows=rows, steady_state_tol=1e-10, qme_algorithm="schur_gpu")
    obs = model.resolve_observable_indices(case["observables"])
    data = jnp.array(case["observations"])

    def likelihood(theta):
        return kalman_loglikelihood_from_model_jax(
            model, case["observations"], observables=case["observables"],
            parameter_values=dict(zip(case["names"], theta)),
            square_root=True, measurement_error_scale=0., jitter=0., **options,
        )

    evaluate = jax.jit(jax.value_and_grad(likelihood))
    solve = jax.jit(lambda x: solve_first_order_model_jax(
        model, parameter_values=dict(zip(case["names"], x)), **options,
    ))
    for point in case["points"]:
        theta = jnp.array(point["parameters"])
        result = solve(theta)
        assert result.converged
        np.testing.assert_allclose(result.steady_state, point["steady"], atol=1e-7, rtol=1e-8)
        np.testing.assert_allclose(result.solution_matrix, point["policy"], atol=1e-7, rtol=1e-7)
        periods = square_root_policy_loglikelihood_per_period(
            result.solution_matrix, t.past_not_future_and_mixed_idx, obs,
            data - result.steady_state[jnp.asarray(obs), None],
        )
        np.testing.assert_allclose(periods, point["periods"], atol=1e-7, rtol=1e-7)
        total, gradient = evaluate(theta)
        np.testing.assert_allclose(total, sum(point["periods"]), atol=1e-6, rtol=1e-8)
        np.testing.assert_allclose(gradient, point["gradient"], atol=1e-3, rtol=1e-4)
