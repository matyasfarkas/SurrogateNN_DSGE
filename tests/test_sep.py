from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import surrogatenn_dsge.sep as sep_module

from surrogatenn_dsge import (
    SEPConfig,
    solve_batched_stochastic_extended_path_residual_expectation,
    gauss_hermite_rule,
    solve_stochastic_extended_path,
    solve_stochastic_extended_path_residual_expectation,
)


def test_gauss_hermite_rule_has_unit_total_weight() -> None:
    rule = gauss_hermite_rule(3, 2)
    np.testing.assert_allclose(jnp.sum(rule.weights), 1.0, rtol=1e-12, atol=1e-12)


def test_sep_line_search_merit_supports_inf_and_l2_norms() -> None:
    residual = jnp.asarray([[3.0, 4.0], [5.0, 12.0]], dtype=jnp.float64)

    np.testing.assert_allclose(
        sep_module._sep_residual_merit(residual, norm="inf", axis=1),
        np.asarray([4.0, 12.0]),
    )
    np.testing.assert_allclose(
        sep_module._sep_residual_merit(residual, norm="l2", axis=1),
        np.asarray([5.0, 13.0]),
    )


def test_sep_zero_shock_linear_model_returns_zero_mean_path() -> None:
    def residual(y_prev, y_curr, expected_next, shock, params):
        return y_curr - (0.5 * y_prev + 0.3 * expected_next + shock)

    solution = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(periods=5, branching_order=1, nnodes=3, tol=1e-10),
    )

    assert solution.converged
    np.testing.assert_allclose(solution.mean_path, 0.0, rtol=1e-10, atol=1e-10)


def test_sep_mean_path_matches_deterministic_path_for_linear_zero_mean_shocks() -> None:
    deterministic_shocks = jnp.array([[1.0], [0.2], [0.0], [0.0]])

    def residual(y_prev, y_curr, expected_next, shock, params):
        return y_curr - (0.4 * y_prev + 0.2 * expected_next + shock)

    stochastic_solution = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(periods=4, branching_order=2, nnodes=3, tol=1e-10),
        deterministic_shocks=deterministic_shocks,
    )
    deterministic_solution = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(periods=4, branching_order=0, nnodes=3, tol=1e-10),
        deterministic_shocks=deterministic_shocks,
    )

    assert stochastic_solution.converged
    assert deterministic_solution.converged
    np.testing.assert_allclose(
        stochastic_solution.mean_path,
        deterministic_solution.mean_path,
        rtol=1e-8,
        atol=1e-8,
    )


def test_sep_handles_nonlinear_expectational_equation() -> None:
    def residual(y_prev, y_curr, expected_next, shock, params):
        return y_curr - (
            0.3 * y_prev
            + 0.4 * expected_next
            - 0.05 * y_curr**2
            + shock
        )

    solution = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(periods=3, branching_order=1, nnodes=3, tol=1e-8),
        deterministic_shocks=[[0.5], [0.0], [0.0]],
    )

    assert solution.converged
    assert solution.residual_norm < 1e-8
    assert np.all(np.isfinite(solution.mean_path))


def test_sep_positive_state_log_coordinates_avoid_invalid_level_newton_steps() -> None:
    def residual(y_prev, y_curr, expected_next, shock, params):
        del y_prev, expected_next, shock, params
        return jnp.asarray([jnp.log(y_curr[0]) - jnp.log(2.0)], dtype=jnp.float64)

    level_solution = solve_stochastic_extended_path(
        residual,
        initial_state=[100.0],
        terminal_state=[100.0],
        shock_dim=0,
        config=SEPConfig(
            periods=1,
            branching_order=0,
            max_iter=5,
            tol=1e-10,
            line_search_maxit=2,
            newton_regularization=1e-8,
            lm_lambda_max=1e-8,
        ),
    )
    log_coordinate_solution = solve_stochastic_extended_path(
        residual,
        initial_state=[100.0],
        terminal_state=[100.0],
        shock_dim=0,
        config=SEPConfig(
            periods=1,
            branching_order=0,
            max_iter=5,
            tol=1e-10,
            line_search_maxit=2,
            positive_state_indices=(0,),
            newton_regularization=1e-8,
            lm_lambda_max=1e-8,
        ),
    )

    assert not level_solution.converged
    assert log_coordinate_solution.converged
    np.testing.assert_allclose(
        log_coordinate_solution.stacked_states,
        np.asarray([2.0]),
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        log_coordinate_solution.mean_path,
        np.asarray([[100.0, 2.0]]),
        rtol=1e-10,
        atol=1e-10,
    )


def test_batched_sep_positive_state_log_coordinates_return_level_states() -> None:
    def conditional_residual(y_prev, y_curr, y_next, shock, params):
        del y_prev, y_next, shock, params
        return jnp.asarray([jnp.log(y_curr[0]) - jnp.log(2.0)], dtype=jnp.float64)

    solution = solve_batched_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=[[100.0], [50.0]],
        terminal_state=[[100.0], [50.0]],
        shock_dim=0,
        deterministic_shocks=np.zeros((2, 1, 0), dtype=np.float64),
        config=SEPConfig(
            periods=1,
            branching_order=0,
            max_iter=5,
            tol=1e-10,
            positive_state_indices=(0,),
        ),
    )

    np.testing.assert_array_equal(solution.converged, np.asarray([True, True]))
    np.testing.assert_allclose(
        solution.stacked_states,
        np.asarray([[2.0], [2.0]]),
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        solution.mean_path[:, :, 1],
        np.asarray([[2.0], [2.0]]),
        rtol=1e-10,
        atol=1e-10,
    )


def test_sep_accept_tol_allows_usable_solution_without_strict_convergence() -> None:
    def residual(y_prev, y_curr, expected_next, shock, params):
        return jnp.asarray([1e-4], dtype=jnp.float64)

    solution = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=0,
        config=SEPConfig(
            periods=2,
            branching_order=0,
            tol=1e-8,
            accept_tol=1e-3,
            max_iter=2,
        ),
    )

    assert not solution.converged
    assert solution.accepted
    np.testing.assert_allclose(solution.residual_norm, 1e-4, rtol=0.0, atol=1e-12)


def test_sep_conditional_residual_mode_matches_expectation_api_when_equivalent() -> None:
    deterministic_shocks = jnp.array([[0.2], [0.0], [0.0]])

    def residual(y_prev, y_curr, expected_square, shock, params):
        return y_curr - (0.25 * y_prev + 0.15 * expected_square + shock)

    def expectation(next_state, next_shock, params):
        return next_state**2

    def conditional_residual(y_prev, y_curr, next_state, shock, params):
        return y_curr - (0.25 * y_prev + 0.15 * next_state**2 + shock)

    expectation_solution = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(periods=3, branching_order=2, nnodes=3, tol=1e-10),
        deterministic_shocks=deterministic_shocks,
        expectation_fn=expectation,
    )
    conditional_solution = solve_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(periods=3, branching_order=2, nnodes=3, tol=1e-10),
        deterministic_shocks=deterministic_shocks,
    )

    assert expectation_solution.converged
    assert conditional_solution.converged
    np.testing.assert_allclose(
        conditional_solution.stacked_states,
        expectation_solution.stacked_states,
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        conditional_solution.mean_path,
        expectation_solution.mean_path,
        rtol=1e-10,
        atol=1e-10,
    )


def test_sep_sparse_tree_uses_fishbone_group_counts() -> None:
    def residual(y_prev, y_curr, expected_next, shock, params):
        return y_curr - (0.3 * y_prev + 0.2 * expected_next + jnp.sum(shock))

    solution = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=2,
        config=SEPConfig(
            periods=4,
            branching_order=2,
            nnodes=3,
            sparse_tree=True,
            tol=1e-10,
        ),
    )

    assert solution.converged
    assert solution.group_counts == (1, 1, 6, 11, 11)


def test_sep_sparse_tree_precomputes_tree_metadata_consistently() -> None:
    periods = 4
    branching_order = 2
    shock_dim = 1
    rule = sep_module._gauss_hermite_sparse_rule(3, shock_dim, 1.0)
    counts = sep_module._group_counts(
        periods,
        branching_order,
        int(rule.weights.shape[0]),
        sparse_tree=True,
    )
    deterministic = jnp.asarray([[0.1], [0.2], [0.3], [0.4]], dtype=jnp.float64)
    metadata = sep_module._precompute_sep_tree_metadata(
        rule=rule,
        deterministic=deterministic,
        counts=counts,
        periods=periods,
        branching_order=branching_order,
        num_nodes=int(rule.weights.shape[0]),
        shock_dim=shock_dim,
        sparse_tree=True,
        use_hmc=False,
    )

    assert metadata.parent_indices[0] is None
    np.testing.assert_array_equal(
        metadata.parent_indices[1],
        np.asarray([0, 0, 0], dtype=np.int64),
    )
    for t in range(1, periods + 1):
        period_shocks = np.asarray(metadata.current_shocks[t - 1], dtype=np.float64)
        assert period_shocks.shape == (counts[t], shock_dim)
        for g in range(counts[t]):
            expected_current = np.asarray(
                deterministic[t - 1]
                + sep_module._group_shock_at_time(
                    rule,
                    g,
                    t,
                    branching_order,
                    int(rule.weights.shape[0]),
                    sparse_tree=True,
                ),
                dtype=np.float64,
            )
            np.testing.assert_allclose(
                period_shocks[g],
                expected_current,
                rtol=0.0,
                atol=1e-12,
            )
        if t == periods:
            assert metadata.child_groups[t - 1] is None
            assert metadata.child_shocks[t - 1] is None
            continue
        for g in range(counts[t]):
            expected_groups = sep_module._child_groups(
                g,
                t,
                branching_order,
                int(rule.weights.shape[0]),
                sparse_tree=True,
            )
            assert metadata.child_groups[t - 1][g] == expected_groups


def test_sep_sparse_tree_metadata_validation_rejects_bad_child_index() -> None:
    periods = 3
    branching_order = 2
    shock_dim = 2
    rule = sep_module._gauss_hermite_sparse_rule(3, shock_dim, 1.0)
    counts = sep_module._group_counts(
        periods,
        branching_order,
        int(rule.weights.shape[0]),
        sparse_tree=True,
    )
    metadata = sep_module._precompute_sep_tree_metadata(
        rule=rule,
        deterministic=jnp.zeros((periods, shock_dim), dtype=jnp.float64),
        counts=counts,
        periods=periods,
        branching_order=branching_order,
        num_nodes=int(rule.weights.shape[0]),
        shock_dim=shock_dim,
        sparse_tree=True,
        use_hmc=False,
    )

    child_groups = list(metadata.child_groups)
    assert child_groups[0] is not None
    first_period_child_groups = list(child_groups[0])
    first_period_child_groups[0] = (counts[2],)
    child_groups[0] = tuple(first_period_child_groups)
    bad_metadata = metadata._replace(child_groups=tuple(child_groups))

    with np.testing.assert_raises_regex(ValueError, "child index"):
        sep_module._precompute_sep_tree_array_metadata(
            rule=rule,
            metadata=bad_metadata,
            counts=counts,
            periods=periods,
            shock_dim=shock_dim,
        )


def test_sep_sparse_tree_matches_full_tree_mean_path_for_linear_zero_mean_shocks() -> None:
    deterministic_shocks = jnp.asarray(
        [[0.4, -0.2], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        dtype=jnp.float64,
    )

    def residual(y_prev, y_curr, expected_next, shock, params):
        return y_curr - (
            0.35 * y_prev + 0.15 * expected_next + shock[0] - 0.5 * shock[1]
        )

    full_solution = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=2,
        config=SEPConfig(periods=4, branching_order=2, nnodes=3, tol=1e-10),
        deterministic_shocks=deterministic_shocks,
    )
    sparse_solution = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=2,
        config=SEPConfig(
            periods=4,
            branching_order=2,
            nnodes=3,
            sparse_tree=True,
            tol=1e-10,
        ),
        deterministic_shocks=deterministic_shocks,
    )

    assert full_solution.converged
    assert sparse_solution.converged
    assert sparse_solution.group_counts[1] == 1
    assert full_solution.group_counts[1] == 9
    np.testing.assert_allclose(
        sparse_solution.mean_path,
        full_solution.mean_path,
        rtol=1e-10,
        atol=1e-10,
    )


def test_sep_vectorized_jit_matches_loop_expectation_api_on_sparse_tree() -> None:
    deterministic_shocks = jnp.asarray(
        [[0.10, -0.05], [0.02, 0.00], [0.00, 0.03], [0.00, 0.00]],
        dtype=jnp.float64,
    )

    def expectation(next_state, next_shock, params):
        del params
        return jnp.asarray(
            [
                next_state[0] + 0.1 * jnp.sin(next_shock[0]),
                next_state[1] + 0.05 * next_shock[1],
            ],
            dtype=jnp.float64,
        )

    def residual(y_prev, y_curr, expected_next, shock, params):
        del params
        target = jnp.asarray(
            [
                0.30 * y_prev[0]
                + 0.08 * y_prev[1]
                + 0.18 * expected_next[0]
                + 0.04 * expected_next[1]
                + 0.20 * shock[0],
                -0.05 * y_prev[0]
                + 0.25 * y_prev[1]
                + 0.06 * expected_next[0]
                + 0.12 * expected_next[1]
                - 0.10 * shock[1],
            ],
            dtype=jnp.float64,
        )
        return y_curr - target

    loop_solution = solve_stochastic_extended_path(
        residual,
        initial_state=[0.05, -0.02],
        terminal_state=[0.0, 0.0],
        shock_dim=2,
        config=SEPConfig(
            periods=4,
            branching_order=2,
            nnodes=3,
            sparse_tree=True,
            tol=1e-10,
            jit=False,
            vectorize_residual=False,
        ),
        deterministic_shocks=deterministic_shocks,
        expectation_fn=expectation,
    )
    vectorized_solution = solve_stochastic_extended_path(
        residual,
        initial_state=[0.05, -0.02],
        terminal_state=[0.0, 0.0],
        shock_dim=2,
        config=SEPConfig(
            periods=4,
            branching_order=2,
            nnodes=3,
            sparse_tree=True,
            tol=1e-10,
            jit=True,
            vectorize_residual=True,
        ),
        deterministic_shocks=deterministic_shocks,
        expectation_fn=expectation,
    )

    assert loop_solution.converged
    assert vectorized_solution.converged
    assert vectorized_solution.group_counts == loop_solution.group_counts
    np.testing.assert_allclose(
        vectorized_solution.stacked_states,
        loop_solution.stacked_states,
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        vectorized_solution.mean_path,
        loop_solution.mean_path,
        rtol=1e-10,
        atol=1e-10,
    )


def test_sep_vectorized_jit_matches_loop_conditional_api_on_sparse_tree() -> None:
    deterministic_shocks = jnp.asarray(
        [[0.08, 0.01], [0.03, -0.02], [0.00, 0.02], [0.00, 0.00]],
        dtype=jnp.float64,
    )

    def conditional_residual(y_prev, y_curr, y_next, shock, params):
        del params
        next_effect = jnp.asarray(
            [
                0.10 * jnp.tanh(y_next[0]) + 0.04 * y_next[1],
                0.05 * y_next[0] + 0.08 * jnp.tanh(y_next[1]),
            ],
            dtype=jnp.float64,
        )
        target = jnp.asarray(
            [
                0.22 * y_prev[0]
                + 0.06 * y_prev[1]
                + next_effect[0]
                + 0.15 * shock[0],
                -0.03 * y_prev[0]
                + 0.20 * y_prev[1]
                + next_effect[1]
                - 0.12 * shock[1],
            ],
            dtype=jnp.float64,
        )
        return y_curr - target

    loop_solution = solve_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=[0.04, -0.03],
        terminal_state=[0.0, 0.0],
        shock_dim=2,
        config=SEPConfig(
            periods=4,
            branching_order=2,
            nnodes=3,
            sparse_tree=True,
            tol=1e-10,
            jit=False,
            vectorize_residual=False,
        ),
        deterministic_shocks=deterministic_shocks,
    )
    vectorized_solution = solve_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=[0.04, -0.03],
        terminal_state=[0.0, 0.0],
        shock_dim=2,
        config=SEPConfig(
            periods=4,
            branching_order=2,
            nnodes=3,
            sparse_tree=True,
            tol=1e-10,
            jit=True,
            vectorize_residual=True,
        ),
        deterministic_shocks=deterministic_shocks,
    )

    assert loop_solution.converged
    assert vectorized_solution.converged
    assert vectorized_solution.group_counts == loop_solution.group_counts
    np.testing.assert_allclose(
        vectorized_solution.stacked_states,
        loop_solution.stacked_states,
        rtol=1e-9,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        vectorized_solution.mean_path,
        loop_solution.mean_path,
        rtol=1e-9,
        atol=1e-10,
    )


def test_sep_batched_line_search_matches_sequential_line_search() -> None:
    deterministic_shocks = jnp.asarray(
        [[0.12, -0.03], [0.04, 0.01], [0.00, 0.02], [0.00, 0.00]],
        dtype=jnp.float64,
    )

    def conditional_residual(y_prev, y_curr, y_next, shock, params):
        del params
        target = jnp.asarray(
            [
                0.18 * y_prev[0]
                + 0.06 * y_prev[1]
                + 0.18 * jnp.tanh(y_next[0])
                + 0.05 * y_next[1]
                - 0.04 * y_curr[0] ** 2
                + 0.14 * shock[0],
                -0.02 * y_prev[0]
                + 0.16 * y_prev[1]
                + 0.03 * y_next[0]
                + 0.14 * jnp.tanh(y_next[1])
                - 0.03 * y_curr[1] ** 2
                - 0.10 * shock[1],
            ],
            dtype=jnp.float64,
        )
        return y_curr - target

    sequential_solution = solve_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=[0.03, -0.02],
        terminal_state=[0.0, 0.0],
        shock_dim=2,
        config=SEPConfig(
            periods=4,
            branching_order=2,
            nnodes=3,
            sparse_tree=True,
            tol=1e-10,
            jit=True,
            vectorize_residual=True,
            line_search_batch=False,
        ),
        deterministic_shocks=deterministic_shocks,
    )
    batched_solution = solve_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=[0.03, -0.02],
        terminal_state=[0.0, 0.0],
        shock_dim=2,
        config=SEPConfig(
            periods=4,
            branching_order=2,
            nnodes=3,
            sparse_tree=True,
            tol=1e-10,
            jit=True,
            vectorize_residual=True,
            line_search_batch=True,
        ),
        deterministic_shocks=deterministic_shocks,
    )

    assert sequential_solution.converged
    assert batched_solution.converged
    assert batched_solution.iterations == sequential_solution.iterations
    np.testing.assert_allclose(
        batched_solution.stacked_states,
        sequential_solution.stacked_states,
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        batched_solution.mean_path,
        sequential_solution.mean_path,
        rtol=1e-10,
        atol=1e-10,
    )


def test_batched_sep_residual_expectation_matches_sequential_draws() -> None:
    deterministic_shocks = jnp.asarray(
        [
            [[0.12, -0.03], [0.04, 0.01], [0.00, 0.02], [0.00, 0.00]],
            [[-0.05, 0.02], [0.03, -0.04], [0.01, 0.00], [0.00, 0.00]],
            [[0.08, 0.04], [-0.02, 0.01], [0.00, -0.01], [0.00, 0.00]],
        ],
        dtype=jnp.float64,
    )
    initial_states = jnp.asarray(
        [[0.03, -0.02], [0.01, 0.04], [-0.02, 0.01]],
        dtype=jnp.float64,
    )
    terminal_state = jnp.zeros((2,), dtype=jnp.float64)
    params = jnp.asarray(
        [
            [0.18, 0.16],
            [0.21, 0.14],
            [0.17, 0.19],
        ],
        dtype=jnp.float64,
    )

    def conditional_residual(y_prev, y_curr, y_next, shock, theta):
        target = jnp.asarray(
            [
                theta[0] * y_prev[0]
                + 0.06 * y_prev[1]
                + 0.18 * jnp.tanh(y_next[0])
                + 0.05 * y_next[1]
                - 0.04 * y_curr[0] ** 2
                + 0.14 * shock[0],
                -0.02 * y_prev[0]
                + theta[1] * y_prev[1]
                + 0.03 * y_next[0]
                + 0.14 * jnp.tanh(y_next[1])
                - 0.03 * y_curr[1] ** 2
                - 0.10 * shock[1],
            ],
            dtype=jnp.float64,
        )
        return y_curr - target

    config = SEPConfig(
        periods=4,
        branching_order=2,
        nnodes=3,
        sparse_tree=True,
        tol=1e-10,
        max_iter=20,
        jit=True,
        vectorize_residual=True,
        line_search_batch=True,
    )
    batched = solve_batched_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=initial_states,
        terminal_state=terminal_state,
        shock_dim=2,
        deterministic_shocks=deterministic_shocks,
        config=config,
        params=params,
    )

    assert np.all(np.asarray(batched.converged))
    assert np.all(np.asarray(batched.accepted))
    for draw in range(deterministic_shocks.shape[0]):
        sequential = solve_stochastic_extended_path_residual_expectation(
            conditional_residual,
            initial_state=initial_states[draw],
            terminal_state=terminal_state,
            shock_dim=2,
            deterministic_shocks=deterministic_shocks[draw],
            config=config,
            params=params[draw],
        )
        assert sequential.converged
        np.testing.assert_allclose(
            np.asarray(batched.mean_path[draw]),
            np.asarray(sequential.mean_path),
            rtol=1e-9,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            np.asarray(batched.stacked_states[draw]),
            np.asarray(sequential.stacked_states),
            rtol=1e-9,
            atol=1e-10,
        )


def test_batched_sep_reports_per_draw_acceptance_failures() -> None:
    deterministic_shocks = jnp.zeros((2, 2, 1), dtype=jnp.float64)

    def conditional_residual(y_prev, y_curr, y_next, shock, theta):
        del y_prev, y_curr, y_next, shock
        return theta

    config = SEPConfig(
        periods=2,
        branching_order=0,
        nnodes=3,
        tol=1e-10,
        accept_tol=1e-8,
        max_iter=1,
        jit=True,
        vectorize_residual=True,
    )
    solution = solve_batched_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=jnp.zeros((2, 1), dtype=jnp.float64),
        terminal_state=jnp.zeros((1,), dtype=jnp.float64),
        shock_dim=1,
        deterministic_shocks=deterministic_shocks,
        config=config,
        params=jnp.asarray([[0.0], [1.0]], dtype=jnp.float64),
    )

    np.testing.assert_array_equal(np.asarray(solution.accepted), np.asarray([True, False]))
    np.testing.assert_array_equal(np.asarray(solution.converged), np.asarray([True, False]))
    assert np.asarray(solution.residual_norm)[1] > config.accept_tol


def test_batched_sep_retries_lm_damping_within_outer_iteration() -> None:
    deterministic_shocks = jnp.zeros((1, 1, 1), dtype=jnp.float64)

    def residual(y_prev, y_curr, y_next, shock, params):
        del y_prev, y_next, shock, params
        return y_curr**2 - 4.0

    solution = solve_batched_stochastic_extended_path_residual_expectation(
        residual,
        initial_state=jnp.zeros((1, 1), dtype=jnp.float64),
        terminal_state=jnp.zeros((1,), dtype=jnp.float64),
        shock_dim=1,
        deterministic_shocks=deterministic_shocks,
        initial_guess=jnp.asarray([[[0.1]]], dtype=jnp.float64),
        config=SEPConfig(
            periods=1,
            branching_order=0,
            nnodes=1,
            max_iter=1,
            tol=1e-10,
            accept_tol=3.98,
            line_search=True,
            line_search_maxit=1,
            newton_regularization=1e-8,
            lm_lambda_scale=10.0,
            lm_lambda_max=10.0,
        ),
    )

    assert np.asarray(solution.accepted, dtype=bool)[0]
    assert np.asarray(solution.iterations, dtype=np.int32)[0] == 1
    assert np.asarray(solution.residual_norm, dtype=np.float64)[0] < 3.98


def test_batched_qr_damping_matches_sequential_iterations() -> None:
    deterministic = jnp.zeros((1, 1), dtype=jnp.float64)

    def residual(y_prev, y_curr, y_next, shock, params):
        del y_prev, y_next, shock, params
        return y_curr**2 - 4.0

    config = SEPConfig(
        periods=1,
        branching_order=0,
        nnodes=1,
        max_iter=2,
        tol=1e-14,
        accept_tol=10.0,
        linear_solver="qr",
        newton_regularization=1.0,
        line_search=True,
    )
    sequential = solve_stochastic_extended_path_residual_expectation(
        residual,
        initial_state=jnp.zeros((1,), dtype=jnp.float64),
        terminal_state=jnp.zeros((1,), dtype=jnp.float64),
        shock_dim=1,
        deterministic_shocks=deterministic,
        initial_guess=jnp.asarray([[0.1]], dtype=jnp.float64),
        config=config,
    )
    batched = solve_batched_stochastic_extended_path_residual_expectation(
        residual,
        initial_state=jnp.zeros((1, 1), dtype=jnp.float64),
        terminal_state=jnp.zeros((1,), dtype=jnp.float64),
        shock_dim=1,
        deterministic_shocks=deterministic[None, ...],
        initial_guess=jnp.asarray([[[0.1]]], dtype=jnp.float64),
        config=config,
    )

    np.testing.assert_allclose(
        np.asarray(batched.stacked_states[0], dtype=np.float64),
        np.asarray(sequential.stacked_states, dtype=np.float64),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(batched.final_lambda, dtype=np.float64),
        np.asarray([config.newton_regularization], dtype=np.float64),
        rtol=0.0,
        atol=0.0,
    )


def test_batched_sep_records_unrecoverable_line_search_failure() -> None:
    def constant_residual(y_prev, y_curr, y_next, shock, params):
        del y_prev, y_curr, y_next, shock, params
        return jnp.ones((1,), dtype=jnp.float64)

    solution = solve_batched_stochastic_extended_path_residual_expectation(
        constant_residual,
        initial_state=jnp.zeros((1, 1), dtype=jnp.float64),
        terminal_state=jnp.zeros((1,), dtype=jnp.float64),
        shock_dim=1,
        deterministic_shocks=jnp.zeros((1, 1, 1), dtype=jnp.float64),
        config=SEPConfig(
            periods=1,
            branching_order=0,
            nnodes=1,
            max_iter=5,
            tol=1e-12,
            accept_tol=1e-8,
        ),
    )

    np.testing.assert_array_equal(
        np.asarray(solution.termination_code, dtype=np.int8),
        np.asarray([2], dtype=np.int8),
    )
    np.testing.assert_array_equal(
        np.asarray(solution.iterations, dtype=np.int32),
        np.asarray([0], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        np.asarray(solution.max_residual_index, dtype=np.int32),
        np.asarray([0], dtype=np.int32),
    )
    np.testing.assert_allclose(
        np.asarray(solution.max_residual_value, dtype=np.float64),
        np.asarray([1.0], dtype=np.float64),
        rtol=0.0,
        atol=0.0,
    )


def test_batched_sep_skips_fallback_factorization_when_primary_converges(monkeypatch) -> None:
    original = sep_module._solve_sep_newton_direction

    def primary_only(jacobian, residual, *, lambda_value, solver):
        assert solver == "normal_equations"
        return original(jacobian, residual, lambda_value=lambda_value, solver=solver)

    def residual(y_prev, y_curr, y_next, shock, params):
        return y_curr - shock

    monkeypatch.setattr(sep_module, "_solve_sep_newton_direction", primary_only)
    solution = solve_batched_stochastic_extended_path_residual_expectation(
        residual,
        initial_state=jnp.zeros((1, 1), dtype=jnp.float64),
        terminal_state=jnp.zeros((1,), dtype=jnp.float64),
        shock_dim=1,
        deterministic_shocks=jnp.ones((1, 1, 1), dtype=jnp.float64),
        config=SEPConfig(
            periods=1,
            branching_order=0,
            linear_solver="normal_equations",
            fallback_solver="qr",
        ),
    )

    np.testing.assert_array_equal(solution.converged, [True])
    np.testing.assert_array_equal(solution.fallback_solver_used, [False])


def test_batched_sep_switches_to_fallback_solver_after_stall() -> None:
    def nonlinear_residual(y_prev, y_curr, y_next, shock, params):
        del y_prev, y_next, shock, params
        return y_curr**2 - 2.0

    solution = solve_batched_stochastic_extended_path_residual_expectation(
        nonlinear_residual,
        initial_state=jnp.zeros((1, 1), dtype=jnp.float64),
        terminal_state=jnp.zeros((1,), dtype=jnp.float64),
        shock_dim=1,
        deterministic_shocks=jnp.zeros((1, 1, 1), dtype=jnp.float64),
        initial_guess=jnp.ones((1, 1, 1), dtype=jnp.float64),
        config=SEPConfig(
            periods=1,
            branching_order=0,
            nnodes=1,
            max_iter=8,
            tol=1e-10,
            accept_tol=1e-8,
            linear_solver="normal_equations",
            fallback_solver="qr",
            stall_iters=1,
            stall_rel_tol=1.0,
        ),
    )

    assert solution.fallback_solver_used is not None
    np.testing.assert_array_equal(
        np.asarray(solution.fallback_solver_used, dtype=bool),
        np.asarray([True]),
    )
    np.testing.assert_array_equal(
        np.asarray(solution.accepted, dtype=bool),
        np.asarray([True]),
    )


def test_batched_sep_selects_lowest_residual_initial_guess_per_draw() -> None:
    deterministic_shocks = jnp.zeros((3, 1, 1), dtype=jnp.float64)

    def residual(y_prev, y_curr, y_next, shock, params):
        del y_prev, y_next, shock
        return y_curr - params

    solution = solve_batched_stochastic_extended_path_residual_expectation(
        residual,
        initial_state=jnp.zeros((3, 1), dtype=jnp.float64),
        terminal_state=jnp.zeros((3, 1), dtype=jnp.float64),
        shock_dim=1,
        deterministic_shocks=deterministic_shocks,
        params=jnp.asarray([[1.0], [2.0], [0.0]], dtype=jnp.float64),
        initial_guess=jnp.asarray([[[1.0]], [[-4.0]], [[jnp.nan]]], dtype=jnp.float64),
        fallback_initial_guess=jnp.asarray([[[0.5]], [[2.0]], [[3.0]]], dtype=jnp.float64),
        config=SEPConfig(
            periods=1,
            branching_order=0,
            nnodes=1,
            max_iter=1,
            tol=1e-12,
            accept_tol=1e-10,
        ),
    )

    np.testing.assert_array_equal(
        np.asarray(solution.initial_guess_source, dtype=np.int8),
        np.asarray([1, 2, 0], dtype=np.int8),
    )
    np.testing.assert_array_equal(
        np.asarray(solution.iterations, dtype=np.int32),
        np.asarray([0, 0, 0], dtype=np.int32),
    )
    np.testing.assert_allclose(
        np.asarray(solution.initial_residual_norm, dtype=np.float64),
        np.zeros((3,), dtype=np.float64),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(solution.stacked_states, dtype=np.float64),
        np.asarray([[1.0], [2.0], [0.0]], dtype=np.float64),
        rtol=0.0,
        atol=0.0,
    )


def test_sep_warm_start_accepts_previous_solution_and_finishes_immediately() -> None:
    deterministic_shocks = jnp.asarray([[0.2], [0.0], [0.0]], dtype=jnp.float64)

    def residual(y_prev, y_curr, expected_next, shock, params):
        return y_curr - (
            0.25 * y_prev + 0.15 * expected_next - 0.05 * y_curr**2 + shock
        )

    cold = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(periods=3, branching_order=2, nnodes=3, tol=1e-10),
        deterministic_shocks=deterministic_shocks,
    )
    warm = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(periods=3, branching_order=2, nnodes=3, tol=1e-10),
        deterministic_shocks=deterministic_shocks,
        initial_guess=cold.stacked_states,
    )

    assert cold.converged
    assert warm.converged
    assert warm.iterations == 0
    np.testing.assert_allclose(
        warm.stacked_states,
        cold.stacked_states,
        rtol=1e-12,
        atol=1e-12,
    )


def test_sep_rejects_invalid_warm_start_shape() -> None:
    def residual(y_prev, y_curr, expected_next, shock, params):
        return y_curr - (0.4 * y_prev + 0.2 * expected_next + shock)

    with np.testing.assert_raises_regex(ValueError, "initial_guess must flatten"):
        solve_stochastic_extended_path(
            residual,
            initial_state=[0.0],
            terminal_state=[0.0],
            shock_dim=1,
            config=SEPConfig(periods=3, branching_order=1, nnodes=3),
            initial_guess=jnp.zeros((5,), dtype=jnp.float64),
        )


def test_sep_validates_sparse_tree_requires_odd_nnodes() -> None:
    def residual(y_prev, y_curr, expected_next, shock, params):
        return y_curr - (0.4 * y_prev + 0.2 * expected_next + shock)

    with np.testing.assert_raises_regex(ValueError, "odd nnodes"):
        solve_stochastic_extended_path(
            residual,
            initial_state=[0.0],
            terminal_state=[0.0],
            shock_dim=1,
            config=SEPConfig(periods=3, branching_order=1, nnodes=2, sparse_tree=True),
        )


def test_sep_validates_bad_config_values() -> None:
    def residual(y_prev, y_curr, expected_next, shock, params):
        return y_curr - (0.4 * y_prev + 0.2 * expected_next + shock)

    with np.testing.assert_raises_regex(ValueError, "line_search_factor"):
        solve_stochastic_extended_path(
            residual,
            initial_state=[0.0],
            terminal_state=[0.0],
            shock_dim=1,
            config=SEPConfig(
                periods=3,
                branching_order=1,
                nnodes=3,
                line_search_factor=1.0,
            ),
        )
    with np.testing.assert_raises_regex(ValueError, "linear_solver"):
        solve_stochastic_extended_path(
            residual,
            initial_state=[0.0],
            terminal_state=[0.0],
            shock_dim=1,
            config=SEPConfig(
                periods=3,
                branching_order=1,
                nnodes=3,
                linear_solver="bad_solver",
            ),
        )
    with np.testing.assert_raises_regex(ValueError, "line_search_maxit"):
        solve_stochastic_extended_path(
            residual,
            initial_state=[0.0],
            terminal_state=[0.0],
            shock_dim=1,
            config=SEPConfig(
                periods=3,
                branching_order=1,
                nnodes=3,
                line_search_maxit=0,
            ),
        )
    with np.testing.assert_raises_regex(ValueError, "line_search_norm"):
        solve_stochastic_extended_path(
            residual,
            initial_state=[0.0],
            terminal_state=[0.0],
            shock_dim=1,
            config=SEPConfig(
                periods=3,
                branching_order=1,
                nnodes=3,
                line_search_norm="bad_norm",
            ),
        )
    with np.testing.assert_raises_regex(ValueError, "integer indices"):
        solve_stochastic_extended_path(
            residual,
            initial_state=[0.0],
            terminal_state=[0.0],
            shock_dim=1,
            config=SEPConfig(
                periods=3,
                branching_order=1,
                nnodes=3,
                positive_state_indices=(0.5,),
            ),
        )
    with np.testing.assert_raises_regex(ValueError, "must not contain duplicates"):
        solve_stochastic_extended_path(
            residual,
            initial_state=[0.0],
            terminal_state=[0.0],
            shock_dim=1,
            config=SEPConfig(
                periods=3,
                branching_order=1,
                nnodes=3,
                positive_state_indices=(0, 0),
            ),
        )
    with np.testing.assert_raises_regex(ValueError, "outside the state vector"):
        solve_stochastic_extended_path(
            residual,
            initial_state=[0.0],
            terminal_state=[0.0],
            shock_dim=1,
            config=SEPConfig(
                periods=3,
                branching_order=1,
                nnodes=3,
                positive_state_indices=(1,),
            ),
        )


def test_sep_qr_linear_solver_matches_normal_equations_on_smooth_model() -> None:
    deterministic_shocks = jnp.asarray([[0.2], [0.0], [0.0]], dtype=jnp.float64)

    def conditional_residual(y_prev, y_curr, y_next, shock, params):
        return y_curr - (0.2 * y_prev + 0.15 * y_next**2 + shock)

    normal_solution = solve_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(
            periods=3,
            branching_order=1,
            linear_solver="normal_equations",
            tol=1e-10,
        ),
        deterministic_shocks=deterministic_shocks,
    )
    qr_solution = solve_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(
            periods=3,
            branching_order=1,
            linear_solver="qr",
            tol=1e-10,
        ),
        deterministic_shocks=deterministic_shocks,
    )

    assert normal_solution.converged
    assert qr_solution.converged
    np.testing.assert_allclose(
        qr_solution.mean_path,
        normal_solution.mean_path,
        rtol=1e-8,
        atol=1e-8,
    )


def test_sep_switches_to_fallback_solver_after_stall(monkeypatch) -> None:
    deterministic_shocks = jnp.asarray([[0.2], [0.0], [0.0]], dtype=jnp.float64)
    original_solver = sep_module._solve_sep_newton_direction
    calls: list[str] = []

    def recording_solver(jacobian, residual, *, lambda_value, solver):
        calls.append(str(solver))
        return original_solver(
            jacobian,
            residual,
            lambda_value=lambda_value,
            solver=solver,
        )

    monkeypatch.setattr(sep_module, "_solve_sep_newton_direction", recording_solver)

    def conditional_residual(y_prev, y_curr, y_next, shock, params):
        return y_curr - (
            0.2 * y_prev + 0.15 * y_next**2 - 0.05 * y_curr**2 + shock
        )

    solution = solve_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(
            periods=3,
            branching_order=1,
            linear_solver="normal_equations",
            fallback_solver="qr",
            stall_iters=1,
            stall_rel_tol=1.0,
            stall_abs_tol=1.0,
            tol=1e-10,
        ),
        deterministic_shocks=deterministic_shocks,
    )

    assert solution.converged
    assert calls
    assert calls[0] == "normal_equations"
    assert "qr" in calls[1:]


def test_sep_hmc_residual_expectation_is_deterministic_for_fixed_seed() -> None:
    deterministic_shocks = jnp.asarray([[0.1], [0.0], [0.0]], dtype=jnp.float64)

    def conditional_residual(y_prev, y_curr, y_next, shock, params):
        return y_curr - (0.3 * y_prev + 0.25 * y_next + shock)

    hmc_1 = solve_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(
            periods=3,
            branching_order=1,
            expectation_method="hmc",
            hmc_samples=16,
            hmc_warmup=8,
            hmc_leapfrog_steps=6,
            hmc_step_size=0.07,
            hmc_seed=7,
            tol=1e-10,
        ),
        deterministic_shocks=deterministic_shocks,
    )
    hmc_2 = solve_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(
            periods=3,
            branching_order=1,
            expectation_method="hmc",
            hmc_samples=16,
            hmc_warmup=8,
            hmc_leapfrog_steps=6,
            hmc_step_size=0.07,
            hmc_seed=7,
            tol=1e-10,
        ),
        deterministic_shocks=deterministic_shocks,
    )

    assert hmc_1.converged
    assert hmc_2.converged
    assert hmc_1.group_counts == (1, 1, 1, 1)
    np.testing.assert_allclose(
        hmc_1.mean_path,
        hmc_2.mean_path,
        rtol=1e-12,
        atol=1e-12,
    )


def test_sep_hmc_parallel_tempering_runs() -> None:
    def conditional_residual(y_prev, y_curr, y_next, shock, params):
        return y_curr - (0.2 * y_prev + 0.15 * y_next**2 + shock)

    solution = solve_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(
            periods=3,
            branching_order=1,
            expectation_method="hmc",
            hmc_samples=12,
            hmc_warmup=6,
            hmc_leapfrog_steps=5,
            hmc_step_size=0.06,
            hmc_use_tempering=True,
            hmc_temperatures=(1.0, 0.5, 0.25),
            hmc_swap_interval=4,
            hmc_seed=3,
            tol=1e-8,
        ),
        deterministic_shocks=[[0.15], [0.0], [0.0]],
    )

    assert solution.converged
    assert np.all(np.isfinite(solution.mean_path))


def test_sep_finite_difference_jacobian_matches_autodiff_on_smooth_model() -> None:
    deterministic_shocks = jnp.asarray([[0.2], [0.0], [0.0]], dtype=jnp.float64)

    def conditional_residual(y_prev, y_curr, y_next, shock, params):
        return y_curr - (0.2 * y_prev + 0.15 * y_next**2 + shock)

    autodiff_solution = solve_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(
            periods=3,
            branching_order=1,
            jacobian_method="autodiff",
            tol=1e-10,
        ),
        deterministic_shocks=deterministic_shocks,
    )
    finite_difference_solution = solve_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(
            periods=3,
            branching_order=1,
            jacobian_method="finite_difference",
            tol=1e-10,
        ),
        deterministic_shocks=deterministic_shocks,
    )

    assert autodiff_solution.converged
    assert finite_difference_solution.converged
    assert autodiff_solution.jacobian_method == "autodiff"
    assert finite_difference_solution.jacobian_method == "finite_difference"
    np.testing.assert_allclose(
        finite_difference_solution.mean_path,
        autodiff_solution.mean_path,
        rtol=1e-8,
        atol=1e-8,
    )


def test_sep_subgradient_requires_custom_jacobian() -> None:
    def conditional_residual(y_prev, y_curr, y_next, shock, params):
        return y_curr - (0.2 * y_prev + 0.15 * y_next**2 + shock)

    with np.testing.assert_raises_regex(ValueError, "requires a jacobian_fn"):
        solve_stochastic_extended_path_residual_expectation(
            conditional_residual,
            initial_state=[0.0],
            terminal_state=[0.0],
            shock_dim=1,
            config=SEPConfig(
                periods=3,
                branching_order=1,
                jacobian_method="subgradient",
            ),
        )


def test_sep_sparse_tree_subgradient_solves_nonsmooth_projection_like_finite_difference() -> None:
    deterministic_shocks = jnp.asarray(
        [[0.20, 0.00], [0.00, 0.00], [0.00, 0.00]],
        dtype=jnp.float64,
    )

    def residual(y_prev, y_curr, expected_next, shock, params):
        del y_prev, expected_next, params
        return y_curr - jnp.maximum(0.0, shock[0] - 0.25 * shock[1] - 0.05)

    def identity_subgradient(stacked):
        return jnp.eye(int(stacked.shape[0]), dtype=jnp.float64)

    subgradient_solution = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=2,
        config=SEPConfig(
            periods=3,
            branching_order=2,
            nnodes=3,
            sparse_tree=True,
            jacobian_method="subgradient",
            tol=1e-10,
        ),
        deterministic_shocks=deterministic_shocks,
        jacobian_fn=identity_subgradient,
    )
    finite_difference_solution = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=2,
        config=SEPConfig(
            periods=3,
            branching_order=2,
            nnodes=3,
            sparse_tree=True,
            jacobian_method="finite_difference",
            tol=1e-10,
        ),
        deterministic_shocks=deterministic_shocks,
    )

    assert subgradient_solution.converged
    assert finite_difference_solution.converged
    assert subgradient_solution.jacobian_method == "subgradient"
    np.testing.assert_allclose(
        subgradient_solution.stacked_states,
        finite_difference_solution.stacked_states,
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        subgradient_solution.mean_path,
        finite_difference_solution.mean_path,
        rtol=1e-10,
        atol=1e-10,
    )


def test_sep_subgradient_validates_custom_jacobian_on_sparse_tree() -> None:
    deterministic_shocks = jnp.asarray(
        [[0.20, 0.00], [0.00, 0.00]],
        dtype=jnp.float64,
    )

    def residual(y_prev, y_curr, expected_next, shock, params):
        del y_prev, expected_next, params
        return y_curr - jnp.maximum(0.0, shock[0] - 0.05)

    with np.testing.assert_raises_regex(ValueError, "custom jacobian must have shape"):
        solve_stochastic_extended_path(
            residual,
            initial_state=[0.0],
            terminal_state=[0.0],
            shock_dim=2,
            config=SEPConfig(
                periods=2,
                branching_order=1,
                nnodes=3,
                sparse_tree=True,
                jacobian_method="subgradient",
            ),
            deterministic_shocks=deterministic_shocks,
            jacobian_fn=lambda stacked: jnp.eye(
                int(stacked.shape[0]) + 1,
                dtype=jnp.float64,
            ),
        )

    with np.testing.assert_raises_regex(ValueError, "finite values"):
        solve_stochastic_extended_path(
            residual,
            initial_state=[0.0],
            terminal_state=[0.0],
            shock_dim=2,
            config=SEPConfig(
                periods=2,
                branching_order=1,
                nnodes=3,
                sparse_tree=True,
                jacobian_method="subgradient",
            ),
            deterministic_shocks=deterministic_shocks,
            jacobian_fn=lambda stacked: jnp.full(
                (int(stacked.shape[0]), int(stacked.shape[0])),
                jnp.nan,
                dtype=jnp.float64,
            ),
        )


def test_sep_hmc_legacy_expectation_api_runs_deterministically() -> None:
    deterministic_shocks = jnp.asarray([[0.15], [0.0], [0.0]], dtype=jnp.float64)

    def residual(y_prev, y_curr, expected_next, shock, params):
        return y_curr - (0.4 * y_prev + 0.2 * expected_next + shock)

    def expectation(next_state, next_shock, params):
        del next_state, next_shock, params
        return jnp.asarray([0.5], dtype=jnp.float64)

    gh_solution = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(
            periods=3,
            branching_order=1,
            nnodes=3,
            tol=1e-10,
        ),
        deterministic_shocks=deterministic_shocks,
        expectation_fn=expectation,
    )
    hmc_1 = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(
            periods=3,
            branching_order=1,
            expectation_method="hmc",
            hmc_samples=16,
            hmc_warmup=8,
            hmc_leapfrog_steps=6,
            hmc_step_size=0.07,
            hmc_seed=19,
            tol=1e-10,
        ),
        deterministic_shocks=deterministic_shocks,
        expectation_fn=expectation,
    )
    hmc_2 = solve_stochastic_extended_path(
        residual,
        initial_state=[0.0],
        terminal_state=[0.0],
        shock_dim=1,
        config=SEPConfig(
            periods=3,
            branching_order=1,
            expectation_method="hmc",
            hmc_samples=16,
            hmc_warmup=8,
            hmc_leapfrog_steps=6,
            hmc_step_size=0.07,
            hmc_seed=19,
            tol=1e-10,
        ),
        deterministic_shocks=deterministic_shocks,
        expectation_fn=expectation,
    )

    assert gh_solution.converged
    assert hmc_1.converged
    assert hmc_2.converged
    assert hmc_1.group_counts == (1, 1, 1, 1)
    np.testing.assert_allclose(hmc_1.mean_path, hmc_2.mean_path, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(hmc_1.mean_path, gh_solution.mean_path, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        hmc_1.stacked_states,
        np.asarray(hmc_1.mean_path[:, 1:], dtype=np.float64).reshape(-1),
        rtol=1e-12,
        atol=1e-12,
    )


def test_sep_rejects_autodiff_jacobian_for_hmc() -> None:
    def conditional_residual(y_prev, y_curr, y_next, shock, params):
        return y_curr - (0.2 * y_prev + 0.15 * y_next**2 + shock)

    with np.testing.assert_raises_regex(
        ValueError,
        "must not be 'autodiff' or 'subgradient' when expectation_method='hmc'",
    ):
        solve_stochastic_extended_path_residual_expectation(
            conditional_residual,
            initial_state=[0.0],
            terminal_state=[0.0],
            shock_dim=1,
            config=SEPConfig(
                periods=3,
                branching_order=1,
                expectation_method="hmc",
                jacobian_method="autodiff",
            ),
        )
