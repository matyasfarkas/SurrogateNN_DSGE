from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, NamedTuple, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np


SEPResidualFn = Callable[[jax.Array, jax.Array, jax.Array, jax.Array, object], jax.Array]
SEPExpectationFn = Callable[[jax.Array, jax.Array, object], jax.Array]
SEPConditionalResidualFn = Callable[
    [jax.Array, jax.Array, jax.Array, jax.Array, object],
    jax.Array,
]
SEPJacobianFn = Callable[[jax.Array], jax.Array]


class GaussHermiteRule(NamedTuple):
    nodes: jax.Array
    weights: jax.Array


class SEPSolution(NamedTuple):
    stacked_states: jax.Array
    mean_path: jax.Array
    residual_norm: float
    converged: bool
    accepted: bool
    iterations: int
    group_counts: tuple[int, ...]
    jacobian_method: str
    max_residual_index: Optional[int] = None
    max_residual_value: Optional[float] = None


class BatchedSEPSolution(NamedTuple):
    stacked_states: jax.Array
    mean_path: jax.Array
    residual_norm: jax.Array
    converged: jax.Array
    accepted: jax.Array
    iterations: jax.Array
    group_counts: tuple[int, ...]
    jacobian_method: str
    # 0 = terminal-state guess, 1 = primary initial_guess,
    # 2 = fallback_initial_guess.  None is retained for compatibility with
    # externally constructed fixtures that predate initial-guess diagnostics.
    initial_guess_source: Optional[jax.Array] = None
    # Per-draw diagnostics. termination_code uses 0=max iterations,
    # 1=converged, and 2=no finite improving LM/line-search step.
    initial_residual_norm: Optional[jax.Array] = None
    final_lambda: Optional[jax.Array] = None
    termination_code: Optional[jax.Array] = None
    max_residual_index: Optional[jax.Array] = None
    max_residual_value: Optional[jax.Array] = None
    fallback_solver_used: Optional[jax.Array] = None


class _SEPTreeMetadata(NamedTuple):
    parent_indices: tuple[Optional[np.ndarray], ...]
    current_shocks: tuple[jax.Array, ...]
    child_groups: tuple[Optional[tuple[tuple[int, ...], ...]], ...]
    child_shocks: tuple[Optional[tuple[jax.Array, ...]], ...]


class _SEPTreeArrayMetadata(NamedTuple):
    parent_indices: tuple[jax.Array, ...]
    current_shocks: tuple[jax.Array, ...]
    child_indices: tuple[Optional[jax.Array], ...]
    child_weights: tuple[Optional[jax.Array], ...]
    child_shocks: tuple[Optional[jax.Array], ...]


@dataclass(frozen=True)
class SEPConfig:
    periods: int = 20
    branching_order: int = 1
    nnodes: int = 3
    shock_scale: float = 1.0
    sparse_tree: bool = False
    expectation_method: str = "gauss_hermite"
    jacobian_method: str = "auto"
    hmc_samples: int = 100
    hmc_warmup: int = 50
    hmc_leapfrog_steps: int = 10
    hmc_step_size: float = 0.1
    hmc_use_tempering: bool = False
    hmc_temperatures: tuple[float, ...] = (1.0, 0.5, 0.25)
    hmc_swap_interval: int = 10
    hmc_seed: int = 0
    max_iter: int = 80
    tol: float = 1e-7
    accept_tol: Optional[float] = None
    linear_solver: str = "qr"
    fallback_solver: Optional[str] = None
    stall_iters: int = 25
    stall_rel_tol: float = 1e-4
    stall_abs_tol: float = 1e-10
    line_search: bool = True
    line_search_maxit: int = 6
    line_search_factor: float = 0.5
    line_search_min_alpha: float = 1e-4
    line_search_batch: bool = True
    line_search_norm: str = "inf"
    positive_state_indices: tuple[int, ...] = ()
    newton_regularization: float = 1e-8
    lm_lambda_scale: float = 10.0
    lm_lambda_min: float = 1e-12
    lm_lambda_max: float = 1e4
    jit: bool = True
    vectorize_residual: bool = True


def _validate_sep_config(config: SEPConfig, *, shock_dim: int) -> None:
    if config.periods < 1:
        raise ValueError(f"SEPConfig.periods must be >= 1, got {config.periods}.")
    if config.branching_order < 0:
        raise ValueError(
            f"SEPConfig.branching_order must be >= 0, got {config.branching_order}."
        )
    if config.nnodes < 1:
        raise ValueError(f"SEPConfig.nnodes must be >= 1, got {config.nnodes}.")
    if config.shock_scale <= 0.0:
        raise ValueError(
            f"SEPConfig.shock_scale must be > 0, got {config.shock_scale}."
        )
    if config.expectation_method not in {"gauss_hermite", "hmc"}:
        raise ValueError(
            "SEPConfig.expectation_method must be 'gauss_hermite' or 'hmc', "
            f"got {config.expectation_method!r}."
        )
    if config.jacobian_method not in {
        "auto",
        "autodiff",
        "finite_difference",
        "subgradient",
    }:
        raise ValueError(
            "SEPConfig.jacobian_method must be 'auto', 'autodiff', "
            f"'finite_difference', or 'subgradient', got {config.jacobian_method!r}."
        )
    if config.expectation_method == "hmc" and config.jacobian_method in {
        "autodiff",
        "subgradient",
    }:
        raise ValueError(
            "SEPConfig.jacobian_method must not be 'autodiff' or 'subgradient' "
            "when expectation_method='hmc'; use 'auto' or 'finite_difference'."
        )
    if config.hmc_samples < 1:
        raise ValueError(
            f"SEPConfig.hmc_samples must be >= 1, got {config.hmc_samples}."
        )
    if config.hmc_warmup < 0:
        raise ValueError(
            f"SEPConfig.hmc_warmup must be >= 0, got {config.hmc_warmup}."
        )
    if config.hmc_leapfrog_steps < 1:
        raise ValueError(
            "SEPConfig.hmc_leapfrog_steps must be >= 1, "
            f"got {config.hmc_leapfrog_steps}."
        )
    if config.hmc_step_size <= 0.0:
        raise ValueError(
            f"SEPConfig.hmc_step_size must be > 0, got {config.hmc_step_size}."
        )
    if config.hmc_swap_interval < 1:
        raise ValueError(
            f"SEPConfig.hmc_swap_interval must be >= 1, got {config.hmc_swap_interval}."
        )
    if any(temp <= 0.0 for temp in config.hmc_temperatures):
        raise ValueError("SEPConfig.hmc_temperatures must be strictly positive.")
    if config.max_iter < 1:
        raise ValueError(f"SEPConfig.max_iter must be >= 1, got {config.max_iter}.")
    if config.tol <= 0.0:
        raise ValueError(f"SEPConfig.tol must be > 0, got {config.tol}.")
    if config.accept_tol is not None and config.accept_tol <= 0.0:
        raise ValueError(
            "SEPConfig.accept_tol must be > 0 when provided, "
            f"got {config.accept_tol}."
        )
    if config.linear_solver not in {"normal_equations", "qr"}:
        raise ValueError(
            "SEPConfig.linear_solver must be 'normal_equations' or 'qr', "
            f"got {config.linear_solver!r}."
        )
    if config.fallback_solver is not None and config.fallback_solver not in {
        "normal_equations",
        "qr",
    }:
        raise ValueError(
            "SEPConfig.fallback_solver must be None, 'normal_equations', or 'qr', "
            f"got {config.fallback_solver!r}."
        )
    if config.stall_iters < 1:
        raise ValueError(
            f"SEPConfig.stall_iters must be >= 1, got {config.stall_iters}."
        )
    if config.stall_rel_tol < 0.0:
        raise ValueError(
            f"SEPConfig.stall_rel_tol must be >= 0, got {config.stall_rel_tol}."
        )
    if config.stall_abs_tol < 0.0:
        raise ValueError(
            f"SEPConfig.stall_abs_tol must be >= 0, got {config.stall_abs_tol}."
        )
    if config.line_search_maxit < 1:
        raise ValueError(
            f"SEPConfig.line_search_maxit must be >= 1, got {config.line_search_maxit}."
        )
    if not 0.0 < config.line_search_factor < 1.0:
        raise ValueError(
            "SEPConfig.line_search_factor must be in (0, 1), "
            f"got {config.line_search_factor}."
        )
    if not 0.0 < config.line_search_min_alpha <= 1.0:
        raise ValueError(
            "SEPConfig.line_search_min_alpha must be in (0, 1], "
            f"got {config.line_search_min_alpha}."
        )
    if config.line_search_norm not in {"inf", "l2"}:
        raise ValueError(
            "SEPConfig.line_search_norm must be 'inf' or 'l2', "
            f"got {config.line_search_norm!r}."
        )
    raw_positive_indices = tuple(config.positive_state_indices)
    if any(
        isinstance(index, (bool, np.bool_))
        or not isinstance(index, (int, np.integer))
        for index in raw_positive_indices
    ):
        raise ValueError(
            "SEPConfig.positive_state_indices must contain integer indices, "
            f"got {raw_positive_indices}."
        )
    positive_indices = tuple(int(index) for index in raw_positive_indices)
    if any(index < 0 for index in positive_indices):
        raise ValueError(
            "SEPConfig.positive_state_indices must contain non-negative indices, "
            f"got {positive_indices}."
        )
    if len(set(positive_indices)) != len(positive_indices):
        raise ValueError(
            "SEPConfig.positive_state_indices must not contain duplicates, "
            f"got {positive_indices}."
        )
    if config.newton_regularization <= 0.0:
        raise ValueError(
            "SEPConfig.newton_regularization must be > 0, "
            f"got {config.newton_regularization}."
        )
    if config.lm_lambda_scale <= 1.0:
        raise ValueError(
            f"SEPConfig.lm_lambda_scale must be > 1, got {config.lm_lambda_scale}."
        )
    if config.lm_lambda_min <= 0.0:
        raise ValueError(
            f"SEPConfig.lm_lambda_min must be > 0, got {config.lm_lambda_min}."
        )
    if config.lm_lambda_max < config.newton_regularization:
        raise ValueError(
            "SEPConfig.lm_lambda_max must be >= SEPConfig.newton_regularization, "
            f"got {config.lm_lambda_max} < {config.newton_regularization}."
        )
    if config.sparse_tree and shock_dim > 0 and config.nnodes % 2 == 0:
        raise ValueError(
            "Sparse-tree SEP requires an odd nnodes value so the trunk can use the "
            f"zero Gauss-Hermite node, got nnodes={config.nnodes}."
        )


def _sep_line_search_alphas(config: SEPConfig) -> jax.Array:
    alphas = []
    alpha = 1.0
    for _ in range(config.line_search_maxit):
        alphas.append(alpha)
        if alpha <= config.line_search_min_alpha:
            break
        alpha *= config.line_search_factor
    return jnp.asarray(alphas, dtype=jnp.float64)


def _sep_residual_merit(
    residual: jax.Array,
    *,
    norm: str,
    axis: int | None = None,
) -> jax.Array:
    residual_arr = jnp.asarray(residual, dtype=jnp.float64)
    if norm == "inf":
        return jnp.max(jnp.abs(residual_arr), axis=axis)
    if norm == "l2":
        return jnp.sqrt(jnp.sum(jnp.square(residual_arr), axis=axis))
    raise ValueError(f"Unknown SEP line-search norm {norm!r}.")


def _sep_positive_coordinate_mask(
    *,
    counts: Sequence[int],
    state_dim: int,
    positive_state_indices: Sequence[int],
) -> jax.Array:
    """Return the flattened mask of level states represented in log coordinates."""

    indices = tuple(int(index) for index in positive_state_indices)
    invalid = tuple(index for index in indices if index >= int(state_dim))
    if invalid:
        raise ValueError(
            "SEPConfig.positive_state_indices contains indices outside the state vector: "
            f"{invalid} for state_dim={state_dim}."
        )
    state_mask = np.zeros((int(state_dim),), dtype=bool)
    if indices:
        state_mask[np.asarray(indices, dtype=np.int64)] = True
    repeated = np.concatenate(
        [np.tile(state_mask, int(counts[t])) for t in range(1, len(counts))],
        axis=0,
    )
    return jnp.asarray(repeated, dtype=bool)


def _sep_levels_to_solver_coordinates(values: jax.Array, positive_mask: jax.Array) -> jax.Array:
    values_arr = jnp.asarray(values, dtype=jnp.float64)
    positive_values = jnp.where(positive_mask, values_arr, 1.0)
    return jnp.where(positive_mask, jnp.log(positive_values), values_arr)


def _sep_solver_to_level_coordinates(values: jax.Array, positive_mask: jax.Array) -> jax.Array:
    values_arr = jnp.asarray(values, dtype=jnp.float64)
    positive_values = jnp.where(positive_mask, values_arr, 0.0)
    return jnp.where(positive_mask, jnp.exp(positive_values), values_arr)


def gauss_hermite_rule(nnodes: int, shock_dim: int, shock_scale: float = 1.0) -> GaussHermiteRule:
    if shock_dim < 0:
        raise ValueError("shock_dim must be non-negative.")
    if shock_dim == 0:
        return GaussHermiteRule(
            nodes=jnp.zeros((1, 0), dtype=jnp.float64),
            weights=jnp.ones((1,), dtype=jnp.float64),
        )

    one_d_nodes, one_d_weights = np.polynomial.hermite.hermgauss(nnodes)
    one_d_nodes = np.sqrt(2.0) * one_d_nodes * shock_scale
    one_d_weights = one_d_weights / np.sqrt(np.pi)

    meshes = np.meshgrid(*([one_d_nodes] * shock_dim), indexing="ij")
    weight_meshes = np.meshgrid(*([one_d_weights] * shock_dim), indexing="ij")
    nodes = np.stack([mesh.reshape(-1) for mesh in meshes], axis=1)
    weights = np.prod(np.stack([mesh.reshape(-1) for mesh in weight_meshes], axis=1), axis=1)
    return GaussHermiteRule(
        nodes=jnp.asarray(nodes, dtype=jnp.float64),
        weights=jnp.asarray(weights, dtype=jnp.float64),
    )


def _gauss_hermite_sparse_rule(
    nnodes: int,
    shock_dim: int,
    shock_scale: float = 1.0,
) -> GaussHermiteRule:
    if shock_dim < 0:
        raise ValueError("shock_dim must be non-negative.")
    if shock_dim == 0:
        return GaussHermiteRule(
            nodes=jnp.zeros((1, 0), dtype=jnp.float64),
            weights=jnp.ones((1,), dtype=jnp.float64),
        )

    one_d_nodes, one_d_weights = np.polynomial.hermite.hermgauss(nnodes)
    one_d_nodes = np.sqrt(2.0) * one_d_nodes * shock_scale
    one_d_weights = one_d_weights / np.sqrt(np.pi)
    zero_idx = int(np.argmin(np.abs(one_d_nodes)))
    if zero_idx != 0:
        one_d_nodes[[0, zero_idx]] = one_d_nodes[[zero_idx, 0]]
        one_d_weights[[0, zero_idx]] = one_d_weights[[zero_idx, 0]]

    num_nodes = shock_dim * nnodes
    nodes = np.zeros((num_nodes, shock_dim), dtype=np.float64)
    weights = np.zeros((num_nodes,), dtype=np.float64)
    offset = 0
    for dim in range(shock_dim):
        for local_idx in range(nnodes):
            nodes[offset, dim] = one_d_nodes[local_idx]
            weights[offset] = one_d_weights[local_idx] / shock_dim
            offset += 1
    weights /= np.sum(weights)
    return GaussHermiteRule(
        nodes=jnp.asarray(nodes, dtype=jnp.float64),
        weights=jnp.asarray(weights, dtype=jnp.float64),
    )


def _group_counts(
    periods: int,
    branching_order: int,
    num_nodes: int,
    *,
    sparse_tree: bool,
) -> tuple[int, ...]:
    counts = [1]
    for t in range(1, periods + 1):
        if sparse_tree:
            if branching_order <= 0 or num_nodes <= 1:
                counts.append(1)
            else:
                branch_levels = min(max(t - 1, 0), branching_order)
                counts.append(1 + (num_nodes - 1) * branch_levels)
        elif t <= branching_order:
            counts.append(num_nodes**t)
        else:
            counts.append(num_nodes**branching_order)
    return tuple(counts)


def _group_probabilities(
    rule: GaussHermiteRule,
    periods: int,
    branching_order: int,
    *,
    sparse_tree: bool,
) -> tuple[jax.Array, ...]:
    num_nodes = int(rule.weights.shape[0])
    if sparse_tree:
        probs = [jnp.ones((1,), dtype=jnp.float64)]
        if branching_order <= 0 or num_nodes <= 1:
            probs.extend(
                [jnp.ones((1,), dtype=jnp.float64) for _ in range(periods)]
            )
            return tuple(probs)
        trunk_prob = jnp.asarray(1.0, dtype=jnp.float64)
        side_probs = jnp.zeros((0,), dtype=jnp.float64)
        for t in range(1, periods + 1):
            if t <= 1:
                probs.append(jnp.asarray([trunk_prob], dtype=jnp.float64))
                continue
            if t <= branching_order + 1:
                branch_parent_prob = trunk_prob
                trunk_prob = branch_parent_prob * rule.weights[0]
                side_probs = jnp.concatenate(
                    [side_probs, branch_parent_prob * rule.weights[1:]],
                    axis=0,
                )
            probs.append(
                jnp.concatenate(
                    [jnp.asarray([trunk_prob], dtype=jnp.float64), side_probs],
                    axis=0,
                )
            )
        return tuple(probs)

    probs = [jnp.ones((1,), dtype=jnp.float64)]
    for t in range(1, periods + 1):
        if t <= branching_order:
            probs.append(jnp.kron(probs[-1], rule.weights))
        else:
            probs.append(probs[-1])
    return tuple(probs)


def _sparse_branch_info(group: int, num_nodes: int) -> tuple[int, int] | None:
    if group == 0 or num_nodes <= 1:
        return None
    idx = group - 1
    branch_time = idx // (num_nodes - 1) + 2
    node_index = idx % (num_nodes - 1) + 1
    return branch_time, node_index


def _sparse_branch_group_index(branch_time: int, node_index: int, num_nodes: int) -> int:
    return 1 + (branch_time - 2) * (num_nodes - 1) + (node_index - 1)


def _group_shock_at_time(
    rule: GaussHermiteRule,
    group: int,
    time: int,
    branching_order: int,
    num_nodes: int,
    *,
    sparse_tree: bool,
) -> jax.Array:
    if rule.nodes.shape[1] == 0:
        return jnp.zeros((0,), dtype=jnp.float64)
    if not sparse_tree:
        return rule.nodes[group % num_nodes]
    if group == 0 or num_nodes <= 1:
        return rule.nodes[0]
    info = _sparse_branch_info(group, num_nodes)
    if info is None:
        return rule.nodes[0]
    branch_time, node_index = info
    if time == branch_time and branch_time <= branching_order + 1:
        return rule.nodes[node_index]
    return rule.nodes[0]


def _parent_group(
    group: int,
    time: int,
    branching_order: int,
    num_nodes: int,
    *,
    sparse_tree: bool,
) -> int:
    if time <= 1:
        return 0
    if not sparse_tree:
        if time > branching_order:
            return group
        return (group // num_nodes) if num_nodes > 0 else 0
    if group == 0 or num_nodes <= 1:
        return 0
    info = _sparse_branch_info(group, num_nodes)
    if info is None:
        return group
    branch_time, _ = info
    return 0 if time == branch_time else group


def _child_groups(
    group: int,
    time: int,
    branching_order: int,
    num_nodes: int,
    *,
    sparse_tree: bool,
) -> tuple[int, ...]:
    if sparse_tree:
        if time > branching_order or num_nodes <= 1:
            return (group,)
        if group != 0:
            return (group,)
        return tuple(
            [0]
            + [
                _sparse_branch_group_index(time + 1, node_index, num_nodes)
                for node_index in range(1, num_nodes)
            ]
        )
    if time < branching_order:
        start = group * num_nodes
        return tuple(start + k for k in range(num_nodes))
    return (group,)


def _precompute_sep_tree_metadata(
    *,
    rule: GaussHermiteRule,
    deterministic: jax.Array,
    counts: tuple[int, ...],
    periods: int,
    branching_order: int,
    num_nodes: int,
    shock_dim: int,
    sparse_tree: bool,
    use_hmc: bool,
) -> _SEPTreeMetadata:
    zero_shock = jnp.zeros((shock_dim,), dtype=jnp.float64)
    stochastic_time_limit = branching_order + 1 if sparse_tree else branching_order
    if use_hmc:
        stochastic_time_limit = branching_order

    parent_indices: list[Optional[np.ndarray]] = []
    current_shocks: list[jax.Array] = []
    child_groups_by_time: list[Optional[tuple[tuple[int, ...], ...]]] = []
    child_shocks_by_time: list[Optional[tuple[jax.Array, ...]]] = []

    for t in range(1, periods + 1):
        if t == 1:
            parent_indices.append(None)
        else:
            parent_indices.append(
                np.asarray(
                    [
                        _parent_group(
                            g,
                            t,
                            branching_order,
                            num_nodes,
                            sparse_tree=sparse_tree,
                        )
                        for g in range(counts[t])
                    ],
                    dtype=np.int64,
                )
            )

        period_current_shocks = []
        for g in range(counts[t]):
            stochastic_shock = (
                _group_shock_at_time(
                    rule,
                    g,
                    t,
                    branching_order,
                    num_nodes,
                    sparse_tree=sparse_tree,
                )
                if (not use_hmc) and t <= stochastic_time_limit and shock_dim > 0
                else zero_shock
            )
            period_current_shocks.append(deterministic[t - 1] + stochastic_shock)
        current_shocks.append(jnp.stack(period_current_shocks, axis=0))

        if t == periods:
            child_groups_by_time.append(None)
            child_shocks_by_time.append(None)
            continue

        period_child_groups: list[tuple[int, ...]] = []
        period_child_shocks: list[jax.Array] = []
        for g in range(counts[t]):
            groups = _child_groups(
                g,
                t,
                branching_order,
                num_nodes,
                sparse_tree=sparse_tree,
            )
            period_child_groups.append(groups)
            next_shocks = []
            for child in groups:
                stochastic_shock = (
                    _group_shock_at_time(
                        rule,
                        child,
                        t + 1,
                        branching_order,
                        num_nodes,
                        sparse_tree=sparse_tree,
                    )
                    if (not use_hmc) and t + 1 <= stochastic_time_limit and shock_dim > 0
                    else zero_shock
                )
                next_shocks.append(deterministic[t] + stochastic_shock)
            period_child_shocks.append(jnp.stack(next_shocks, axis=0))
        child_groups_by_time.append(tuple(period_child_groups))
        child_shocks_by_time.append(tuple(period_child_shocks))

    return _SEPTreeMetadata(
        parent_indices=tuple(parent_indices),
        current_shocks=tuple(current_shocks),
        child_groups=tuple(child_groups_by_time),
        child_shocks=tuple(child_shocks_by_time),
    )


def _precompute_sep_tree_array_metadata(
    *,
    rule: GaussHermiteRule,
    metadata: _SEPTreeMetadata,
    counts: tuple[int, ...],
    periods: int,
    shock_dim: int,
) -> _SEPTreeArrayMetadata:
    _validate_sep_tree_metadata(
        metadata=metadata,
        counts=counts,
        periods=periods,
        shock_dim=shock_dim,
    )
    parent_indices: list[jax.Array] = []
    child_indices_by_time: list[Optional[jax.Array]] = []
    child_weights_by_time: list[Optional[jax.Array]] = []
    child_shocks_by_time: list[Optional[jax.Array]] = []
    rule_weights = np.asarray(rule.weights, dtype=np.float64)

    for t in range(1, periods + 1):
        period_parent = metadata.parent_indices[t - 1]
        if period_parent is None:
            parent_indices.append(jnp.zeros((counts[t],), dtype=jnp.int64))
        else:
            parent_indices.append(jnp.asarray(period_parent, dtype=jnp.int64))

        period_child_groups = metadata.child_groups[t - 1]
        period_child_shocks = metadata.child_shocks[t - 1]
        if period_child_groups is None or period_child_shocks is None:
            child_indices_by_time.append(None)
            child_weights_by_time.append(None)
            child_shocks_by_time.append(None)
            continue

        max_children = max(len(groups) for groups in period_child_groups)
        child_indices = np.zeros((counts[t], max_children), dtype=np.int64)
        child_weights = np.zeros((counts[t], max_children), dtype=np.float64)
        child_shocks = np.zeros((counts[t], max_children, shock_dim), dtype=np.float64)
        for group_index, groups in enumerate(period_child_groups):
            shocks = period_child_shocks[group_index]
            if not groups:
                raise ValueError("SEP tree metadata contains a group without children.")
            for child_position, child in enumerate(groups):
                child_indices[group_index, child_position] = child
                child_weights[group_index, child_position] = (
                    1.0
                    if len(groups) == 1
                    else float(rule_weights[child_position])
                )
                child_shocks[group_index, child_position, :] = np.asarray(
                    shocks[child_position],
                    dtype=np.float64,
                )
            if len(groups) < max_children:
                # Keep padded entries valid even though their weights are zero.
                child_indices[group_index, len(groups):] = groups[0]
                child_shocks[group_index, len(groups):, :] = np.asarray(
                    shocks[0],
                    dtype=np.float64,
                )

        child_indices_by_time.append(jnp.asarray(child_indices, dtype=jnp.int64))
        child_weights_by_time.append(jnp.asarray(child_weights, dtype=jnp.float64))
        child_shocks_by_time.append(jnp.asarray(child_shocks, dtype=jnp.float64))

    return _SEPTreeArrayMetadata(
        parent_indices=tuple(parent_indices),
        current_shocks=metadata.current_shocks,
        child_indices=tuple(child_indices_by_time),
        child_weights=tuple(child_weights_by_time),
        child_shocks=tuple(child_shocks_by_time),
    )


def _validate_sep_tree_metadata(
    *,
    metadata: _SEPTreeMetadata,
    counts: tuple[int, ...],
    periods: int,
    shock_dim: int,
) -> None:
    if len(counts) != periods + 1:
        raise ValueError(
            "SEP tree metadata counts must have length "
            f"{periods + 1}, got {len(counts)}."
        )
    if counts[0] != 1:
        raise ValueError(
            f"SEP tree metadata requires exactly one initial group, got {counts[0]}."
        )

    collections = {
        "parent_indices": metadata.parent_indices,
        "current_shocks": metadata.current_shocks,
        "child_groups": metadata.child_groups,
        "child_shocks": metadata.child_shocks,
    }
    for name, values in collections.items():
        if len(values) != periods:
            raise ValueError(
                f"SEP tree metadata {name} must have length {periods}, "
                f"got {len(values)}."
            )

    for t in range(1, periods + 1):
        group_count = counts[t]
        current_shocks = np.asarray(metadata.current_shocks[t - 1], dtype=np.float64)
        if current_shocks.shape != (group_count, shock_dim):
            raise ValueError(
                "SEP tree metadata current_shocks for period "
                f"{t} must have shape {(group_count, shock_dim)}, "
                f"got {current_shocks.shape}."
            )
        if not np.isfinite(current_shocks).all():
            raise ValueError(
                f"SEP tree metadata current_shocks for period {t} must be finite."
            )

        parent_indices = metadata.parent_indices[t - 1]
        if t == 1:
            if parent_indices is not None:
                raise ValueError(
                    "SEP tree metadata parent_indices for period 1 must be None."
                )
        else:
            if parent_indices is None:
                raise ValueError(
                    f"SEP tree metadata parent_indices for period {t} is missing."
                )
            parent_array = np.asarray(parent_indices)
            if parent_array.shape != (group_count,):
                raise ValueError(
                    "SEP tree metadata parent_indices for period "
                    f"{t} must have shape {(group_count,)}, got {parent_array.shape}."
                )
            if not np.issubdtype(parent_array.dtype, np.integer):
                raise ValueError(
                    f"SEP tree metadata parent_indices for period {t} must be integers."
                )
            if (
                parent_array.size > 0
                and (
                    np.min(parent_array) < 0
                    or np.max(parent_array) >= counts[t - 1]
                )
            ):
                raise ValueError(
                    "SEP tree metadata parent_indices for period "
                    f"{t} must be in [0, {counts[t - 1]})."
                )

        child_groups = metadata.child_groups[t - 1]
        child_shocks = metadata.child_shocks[t - 1]
        if t == periods:
            if child_groups is not None or child_shocks is not None:
                raise ValueError(
                    "SEP tree metadata terminal period must not contain children."
                )
            continue

        if child_groups is None or child_shocks is None:
            raise ValueError(
                f"SEP tree metadata children for period {t} are incomplete."
            )
        if len(child_groups) != group_count or len(child_shocks) != group_count:
            raise ValueError(
                "SEP tree metadata children for period "
                f"{t} must have {group_count} groups."
            )
        for group_index, groups in enumerate(child_groups):
            group_array = np.asarray(groups)
            if group_array.shape != (len(groups),):
                raise ValueError(
                    "SEP tree metadata child groups for period "
                    f"{t}, group {group_index} must be one-dimensional."
                )
            if len(groups) == 0:
                raise ValueError(
                    "SEP tree metadata child groups for period "
                    f"{t}, group {group_index} are empty."
                )
            if not np.issubdtype(group_array.dtype, np.integer):
                raise ValueError(
                    "SEP tree metadata child groups for period "
                    f"{t}, group {group_index} must be integers."
                )
            if np.min(group_array) < 0 or np.max(group_array) >= counts[t + 1]:
                raise ValueError(
                    "SEP tree metadata child index for period "
                    f"{t}, group {group_index} must be in [0, {counts[t + 1]})."
                )

            shocks = np.asarray(child_shocks[group_index], dtype=np.float64)
            if shocks.shape != (len(groups), shock_dim):
                raise ValueError(
                    "SEP tree metadata child_shocks for period "
                    f"{t}, group {group_index} must have shape "
                    f"{(len(groups), shock_dim)}, got {shocks.shape}."
                )
            if not np.isfinite(shocks).all():
                raise ValueError(
                    "SEP tree metadata child_shocks for period "
                    f"{t}, group {group_index} must be finite."
                )


def _hmc_step(
    epsilon: jax.Array,
    *,
    key: jax.Array,
    energy_fn: Callable[[jax.Array], jax.Array],
    variance: float,
    leapfrog_steps: int,
    step_size: float,
    temperature: float = 1.0,
) -> tuple[jax.Array, bool]:
    key_momentum, key_accept = jax.random.split(key)
    scaled_variance = variance * temperature
    inv_scaled_variance = 1.0 / scaled_variance
    momentum = jax.random.normal(
        key_momentum,
        shape=epsilon.shape,
        dtype=jnp.float64,
    ) * jnp.sqrt(inv_scaled_variance)

    def tempered_energy(position: jax.Array) -> jax.Array:
        return energy_fn(position) / temperature

    energy_and_grad = jax.value_and_grad(tempered_energy)
    old_energy = tempered_energy(epsilon) + 0.5 * scaled_variance * jnp.vdot(momentum, momentum)

    eps_new = epsilon
    mom_new = momentum
    energy_value, grad_value = energy_and_grad(eps_new)
    if not bool(jnp.isfinite(energy_value)) or not bool(jnp.all(jnp.isfinite(grad_value))):
        return epsilon, False
    mom_new = mom_new - 0.5 * step_size * grad_value

    for _ in range(max(leapfrog_steps - 1, 0)):
        eps_new = eps_new + step_size * scaled_variance * mom_new
        energy_value, grad_value = energy_and_grad(eps_new)
        if not bool(jnp.isfinite(energy_value)) or not bool(jnp.all(jnp.isfinite(grad_value))):
            return epsilon, False
        mom_new = mom_new - step_size * grad_value

    eps_new = eps_new + step_size * scaled_variance * mom_new
    energy_value, grad_value = energy_and_grad(eps_new)
    if not bool(jnp.isfinite(energy_value)) or not bool(jnp.all(jnp.isfinite(grad_value))):
        return epsilon, False
    mom_new = mom_new - 0.5 * step_size * grad_value

    new_energy = tempered_energy(eps_new) + 0.5 * scaled_variance * jnp.vdot(mom_new, mom_new)
    log_accept_ratio = old_energy - new_energy
    accept_probability = jnp.where(
        jnp.isfinite(log_accept_ratio),
        jnp.exp(jnp.minimum(log_accept_ratio, 0.0)),
        0.0,
    )
    accepted = bool(
        np.asarray(
            jax.random.uniform(key_accept, (), dtype=jnp.float64) < accept_probability
        )
    )
    return (eps_new if accepted else epsilon), accepted


def _hmc_expectation_mean(
    sample_fn: Callable[[jax.Array], jax.Array],
    *,
    shock_dim: int,
    config: SEPConfig,
    key: jax.Array,
) -> jax.Array:
    if shock_dim == 0:
        return sample_fn(jnp.zeros((0,), dtype=jnp.float64))

    variance = float(config.shock_scale**2)

    def energy_fn(epsilon: jax.Array) -> jax.Array:
        sample = sample_fn(epsilon)
        if not bool(jnp.all(jnp.isfinite(sample))):
            return jnp.asarray(jnp.inf, dtype=jnp.float64)
        return 0.5 * jnp.vdot(sample, sample)

    total_draws = config.hmc_samples + config.hmc_warmup

    if not config.hmc_use_tempering:
        chain = jnp.zeros((shock_dim,), dtype=jnp.float64)
        samples: list[jax.Array] = []
        for draw_index in range(total_draws):
            draw_key = jax.random.fold_in(key, draw_index)
            chain, _ = _hmc_step(
                chain,
                key=draw_key,
                energy_fn=energy_fn,
                variance=variance,
                leapfrog_steps=config.hmc_leapfrog_steps,
                step_size=config.hmc_step_size,
            )
            if draw_index >= config.hmc_warmup:
                samples.append(sample_fn(chain))
        return jnp.mean(jnp.stack(samples, axis=0), axis=0)

    temperatures = tuple(float(temp) for temp in config.hmc_temperatures)
    chains = [
        jnp.zeros((shock_dim,), dtype=jnp.float64)
        for _ in range(len(temperatures))
    ]
    cold_samples: list[jax.Array] = []
    for draw_index in range(total_draws):
        for chain_index, temperature in enumerate(temperatures):
            draw_key = jax.random.fold_in(key, draw_index * len(temperatures) + chain_index)
            chains[chain_index], _ = _hmc_step(
                chains[chain_index],
                key=draw_key,
                energy_fn=energy_fn,
                variance=variance,
                leapfrog_steps=config.hmc_leapfrog_steps,
                step_size=config.hmc_step_size,
                temperature=temperature,
            )
        if (draw_index + 1) % config.hmc_swap_interval == 0:
            for chain_index in range(len(temperatures) - 1):
                key_swap = jax.random.fold_in(
                    key,
                    total_draws * len(temperatures) + draw_index * len(temperatures) + chain_index,
                )
                energy_i = float(np.asarray(energy_fn(chains[chain_index])))
                energy_j = float(np.asarray(energy_fn(chains[chain_index + 1])))
                temp_i = temperatures[chain_index]
                temp_j = temperatures[chain_index + 1]
                delta = (1.0 / temp_j - 1.0 / temp_i) * (energy_j - energy_i)
                if np.isfinite(delta):
                    accept_swap = bool(
                        np.asarray(
                            jax.random.uniform(key_swap, (), dtype=jnp.float64)
                            < np.exp(min(delta, 0.0))
                        )
                    )
                    if accept_swap:
                        chains[chain_index], chains[chain_index + 1] = (
                            chains[chain_index + 1],
                            chains[chain_index],
                        )
        if draw_index >= config.hmc_warmup:
            cold_samples.append(sample_fn(chains[-1]))
    return jnp.mean(jnp.stack(cold_samples, axis=0), axis=0)


def _finite_difference_jacobian(
    residual_fn: Callable[[jax.Array], jax.Array],
    x: jax.Array,
) -> jax.Array:
    x_array = np.asarray(x, dtype=np.float64)
    base = np.asarray(residual_fn(jnp.asarray(x_array, dtype=jnp.float64)), dtype=np.float64)
    jacobian = np.zeros((base.size, x_array.size), dtype=np.float64)
    for idx in range(x_array.size):
        step_scale = max(1.0, abs(float(x_array[idx])))
        step_size = max(np.sqrt(np.finfo(np.float64).eps) * step_scale, 1e-7)
        perturbed = x_array.copy()
        perturbed[idx] += step_size
        shifted = np.asarray(
            residual_fn(jnp.asarray(perturbed, dtype=jnp.float64)),
            dtype=np.float64,
        )
        jacobian[:, idx] = (shifted - base) / step_size
    return jnp.asarray(jacobian, dtype=jnp.float64)


def _validate_sep_custom_jacobian(
    jacobian: jax.Array,
    *,
    expected_shape: tuple[int, int],
) -> jax.Array:
    jacobian_arr = jnp.asarray(jacobian, dtype=jnp.float64)
    if jacobian_arr.ndim != 2 or jacobian_arr.shape != expected_shape:
        raise ValueError(
            "SEP custom jacobian must have shape "
            f"{expected_shape}, got {jacobian_arr.shape}."
        )
    if not bool(np.asarray(jnp.all(jnp.isfinite(jacobian_arr)))):
        raise ValueError("SEP custom jacobian must contain only finite values.")
    return jacobian_arr


def solve_stochastic_extended_path(
    residual_fn: SEPResidualFn,
    *,
    initial_state: Sequence[float],
    terminal_state: Sequence[float],
    shock_dim: int,
    config: SEPConfig = SEPConfig(),
    deterministic_shocks: Optional[Sequence[Sequence[float]]] = None,
    params: object = None,
    expectation_fn: Optional[SEPExpectationFn] = None,
    initial_guess: Optional[Sequence[Sequence[float]]] = None,
    jacobian_fn: Optional[SEPJacobianFn] = None,
) -> SEPSolution:
    return _solve_stochastic_extended_path_impl(
        initial_state=initial_state,
        terminal_state=terminal_state,
        shock_dim=shock_dim,
        config=config,
        deterministic_shocks=deterministic_shocks,
        params=params,
        expectation_fn=expectation_fn,
        initial_guess=initial_guess,
        residual_fn=residual_fn,
        conditional_residual_fn=None,
        jacobian_fn=jacobian_fn,
    )


def solve_stochastic_extended_path_residual_expectation(
    conditional_residual_fn: SEPConditionalResidualFn,
    *,
    initial_state: Sequence[float],
    terminal_state: Sequence[float],
    shock_dim: int,
    config: SEPConfig = SEPConfig(),
    deterministic_shocks: Optional[Sequence[Sequence[float]]] = None,
    params: object = None,
    initial_guess: Optional[Sequence[Sequence[float]]] = None,
    jacobian_fn: Optional[SEPJacobianFn] = None,
) -> SEPSolution:
    return _solve_stochastic_extended_path_impl(
        initial_state=initial_state,
        terminal_state=terminal_state,
        shock_dim=shock_dim,
        config=config,
        deterministic_shocks=deterministic_shocks,
        params=params,
        expectation_fn=None,
        initial_guess=initial_guess,
        residual_fn=None,
        conditional_residual_fn=conditional_residual_fn,
        jacobian_fn=jacobian_fn,
    )


def solve_batched_stochastic_extended_path_residual_expectation(
    conditional_residual_fn: SEPConditionalResidualFn,
    *,
    initial_state: Sequence[Sequence[float]] | Sequence[float],
    terminal_state: Sequence[Sequence[float]] | Sequence[float],
    shock_dim: int,
    deterministic_shocks: Sequence[Sequence[Sequence[float]]],
    config: SEPConfig = SEPConfig(),
    params: object = None,
    initial_guess: Optional[Sequence[Sequence[float]]] = None,
    fallback_initial_guess: Optional[Sequence[Sequence[float]]] = None,
) -> BatchedSEPSolution:
    """Solve a fixed-shape batch of conditional-residual SEP problems with JAX.

    This is the first GPU-native target-generation path: it batches independent
    SEP Newton solves with identical dimensions/configuration using JAX arrays,
    ``vmap``-ed residuals/Jacobians, and batched line-search evaluations.

    Current scope is intentionally explicit: Gauss-Hermite expectations,
    autodiff Jacobians, no HMC, and no custom subgradient/OBC enforcement. A
    configured fallback linear solver is applied per draw after primary-solver
    line-search failure or repeated merit-function stalls.
    """

    _validate_sep_config(config, shock_dim=shock_dim)
    if config.expectation_method != "gauss_hermite":
        raise NotImplementedError("Batched SEP currently supports expectation_method='gauss_hermite' only.")
    if config.jacobian_method not in {"auto", "autodiff"}:
        raise NotImplementedError("Batched SEP currently supports autodiff Jacobians only.")
    deterministic = jnp.asarray(deterministic_shocks, dtype=jnp.float64)
    if deterministic.ndim != 3 or deterministic.shape[1:] != (config.periods, shock_dim):
        raise ValueError(
            "deterministic_shocks must have shape "
            f"(batch, {config.periods}, {shock_dim}), got {deterministic.shape}."
        )
    batch_size = int(deterministic.shape[0])
    if batch_size < 1:
        raise ValueError("deterministic_shocks must contain at least one batch element.")

    initial_state_arr = jnp.asarray(initial_state, dtype=jnp.float64)
    if initial_state_arr.ndim == 1:
        initial_state_arr = jnp.broadcast_to(initial_state_arr[None, :], (batch_size, initial_state_arr.shape[0]))
    if initial_state_arr.ndim != 2 or int(initial_state_arr.shape[0]) != batch_size:
        raise ValueError(
            "initial_state must have shape (state_dim,) or (batch, state_dim), "
            f"got {initial_state_arr.shape}."
        )
    terminal_state_arr = jnp.asarray(terminal_state, dtype=jnp.float64)
    if terminal_state_arr.ndim == 1:
        terminal_state_arr = jnp.broadcast_to(terminal_state_arr[None, :], initial_state_arr.shape)
    if terminal_state_arr.shape != initial_state_arr.shape:
        raise ValueError(
            "terminal_state must have shape (state_dim,) or match initial_state, "
            f"got {terminal_state_arr.shape} vs {initial_state_arr.shape}."
        )
    state_dim = int(initial_state_arr.shape[1])

    rule = (
        _gauss_hermite_sparse_rule(config.nnodes, shock_dim, config.shock_scale)
        if config.sparse_tree
        else gauss_hermite_rule(config.nnodes, shock_dim, config.shock_scale)
    )
    num_nodes = int(rule.weights.shape[0])
    counts = _group_counts(
        config.periods,
        config.branching_order,
        num_nodes,
        sparse_tree=config.sparse_tree,
    )
    probabilities = _group_probabilities(
        rule,
        config.periods,
        config.branching_order,
        sparse_tree=config.sparse_tree,
    )
    zero_deterministic = jnp.zeros((config.periods, shock_dim), dtype=jnp.float64)
    tree_metadata = _precompute_sep_tree_metadata(
        rule=rule,
        deterministic=zero_deterministic,
        counts=counts,
        periods=config.periods,
        branching_order=config.branching_order,
        num_nodes=num_nodes,
        shock_dim=shock_dim,
        sparse_tree=config.sparse_tree,
        use_hmc=False,
    )
    tree_array_metadata = _precompute_sep_tree_array_metadata(
        rule=rule,
        metadata=tree_metadata,
        counts=counts,
        periods=config.periods,
        shock_dim=shock_dim,
    )

    time_offsets = [0]
    for t in range(1, config.periods + 1):
        time_offsets.append(time_offsets[-1] + counts[t] * state_dim)
    expected_stacked_size = time_offsets[-1]
    positive_mask = _sep_positive_coordinate_mask(
        counts=counts,
        state_dim=state_dim,
        positive_state_indices=config.positive_state_indices,
    )

    def unflatten(stacked: jax.Array) -> tuple[jax.Array, ...]:
        level_stacked = _sep_solver_to_level_coordinates(stacked, positive_mask)
        values = []
        for t in range(1, config.periods + 1):
            start = time_offsets[t - 1]
            end = time_offsets[t]
            values.append(jnp.reshape(level_stacked[start:end], (counts[t], state_dim)))
        return tuple(values)

    def unflatten_batch(stacked_batch: jax.Array) -> tuple[jax.Array, ...]:
        level_stacked_batch = _sep_solver_to_level_coordinates(
            stacked_batch,
            positive_mask,
        )
        values = []
        for t in range(1, config.periods + 1):
            start = time_offsets[t - 1]
            end = time_offsets[t]
            values.append(
                jnp.reshape(
                    level_stacked_batch[:, start:end],
                    (batch_size, counts[t], state_dim),
                )
            )
        return tuple(values)

    terminal_guess_levels = jnp.concatenate(
        [
            jnp.reshape(
                jnp.broadcast_to(
                    terminal_state_arr[:, None, :],
                    (batch_size, counts[t], state_dim),
                ),
                (batch_size, counts[t] * state_dim),
            )
            for t in range(1, config.periods + 1)
        ],
        axis=1,
    )
    terminal_guess = _sep_levels_to_solver_coordinates(
        terminal_guess_levels,
        positive_mask,
    )
    def coerce_initial_guess(
        values: Sequence[Sequence[float]],
        *,
        label: str,
    ) -> jax.Array:
        guess_arr = jnp.asarray(values, dtype=jnp.float64)
        if guess_arr.shape[0] != batch_size:
            raise ValueError(
                f"{label} must have one leading batch entry per deterministic_shocks draw, "
                f"got {guess_arr.shape[0]} vs {batch_size}."
            )
        flattened = jnp.reshape(guess_arr, (batch_size, -1))
        if flattened.shape[1] != expected_stacked_size:
            raise ValueError(
                f"{label} must flatten per draw to shape "
                f"({expected_stacked_size},), got {flattened.shape[1]}."
            )
        return _sep_levels_to_solver_coordinates(flattened, positive_mask)

    primary_guess = (
        None
        if initial_guess is None
        else coerce_initial_guess(initial_guess, label="initial_guess")
    )
    fallback_guess = (
        None
        if fallback_initial_guess is None
        else coerce_initial_guess(
            fallback_initial_guess,
            label="fallback_initial_guess",
        )
    )
    guess = terminal_guess
    initial_guess_source = jnp.zeros((batch_size,), dtype=jnp.int8)

    def weighted_child_sum(terms: jax.Array, weights: jax.Array) -> jax.Array:
        weight_shape = (weights.shape[0],) + (1,) * (terms.ndim - 1)
        return jnp.sum(jnp.reshape(weights, weight_shape) * terms, axis=0)

    def residual_single(
        stacked: jax.Array,
        deterministic_one: jax.Array,
        initial_one: jax.Array,
        terminal_one: jax.Array,
        params_one: object,
    ) -> jax.Array:
        states_by_time = unflatten(stacked)
        residuals = []
        for t in range(1, config.periods + 1):
            current_states = states_by_time[t - 1]
            if t == 1:
                prev_states = jnp.broadcast_to(initial_one, (counts[t], state_dim))
            else:
                parent_indices = tree_array_metadata.parent_indices[t - 1]
                prev_states = states_by_time[t - 2][parent_indices]
            current_shocks = tree_array_metadata.current_shocks[t - 1] + deterministic_one[t - 1][None, :]

            if t == config.periods:
                terminal_states = jnp.broadcast_to(terminal_one, (counts[t], state_dim))
                residuals.append(
                    jax.vmap(
                        lambda prev, current, next_state, shock: conditional_residual_fn(
                            prev,
                            current,
                            next_state,
                            shock,
                            params_one,
                        )
                    )(prev_states, current_states, terminal_states, current_shocks)
                )
                continue

            child_indices = tree_array_metadata.child_indices[t - 1]
            child_weights = tree_array_metadata.child_weights[t - 1]
            assert child_indices is not None
            assert child_weights is not None
            next_states = states_by_time[t]
            child_states = next_states[child_indices]

            def group_conditional_residual(
                prev_state: jax.Array,
                current_state: jax.Array,
                current_shock: jax.Array,
                group_child_states: jax.Array,
                group_weights: jax.Array,
            ) -> jax.Array:
                terms = jax.vmap(
                    lambda next_state: conditional_residual_fn(
                        prev_state,
                        current_state,
                        next_state,
                        current_shock,
                        params_one,
                    )
                )(group_child_states)
                return weighted_child_sum(terms, group_weights)

            residuals.append(
                jax.vmap(group_conditional_residual)(
                    prev_states,
                    current_states,
                    current_shocks,
                    child_states,
                    child_weights,
                )
            )
        return jnp.concatenate([period.reshape(-1) for period in residuals], axis=0)

    if params is None:
        residual_batch = jax.jit(
            jax.vmap(
                lambda stacked, deterministic_one, initial_one, terminal_one: residual_single(
                    stacked,
                    deterministic_one,
                    initial_one,
                    terminal_one,
                    None,
                )
            )
        )
        jacobian_batch = jax.jit(
            jax.vmap(
                jax.jacobian(
                    lambda stacked, deterministic_one, initial_one, terminal_one: residual_single(
                        stacked,
                        deterministic_one,
                        initial_one,
                        terminal_one,
                        None,
                    ),
                    argnums=0,
                )
            )
        )
    else:
        params_batch = jax.tree_util.tree_map(lambda value: jnp.asarray(value, dtype=jnp.float64), params)
        residual_batch = jax.jit(jax.vmap(residual_single))
        jacobian_batch = jax.jit(jax.vmap(jax.jacobian(residual_single, argnums=0)))

    def eval_residual(stacked_batch: jax.Array) -> jax.Array:
        if params is None:
            return residual_batch(stacked_batch, deterministic, initial_state_arr, terminal_state_arr)
        return residual_batch(stacked_batch, deterministic, initial_state_arr, terminal_state_arr, params_batch)

    def eval_jacobian(stacked_batch: jax.Array) -> jax.Array:
        if params is None:
            return jacobian_batch(stacked_batch, deterministic, initial_state_arr, terminal_state_arr)
        return jacobian_batch(stacked_batch, deterministic, initial_state_arr, terminal_state_arr, params_batch)

    selected_residual_norm = jnp.max(
        jnp.abs(eval_residual(terminal_guess)),
        axis=1,
    )
    if fallback_guess is not None:
        fallback_residual_norm = jnp.max(
            jnp.abs(eval_residual(fallback_guess)),
            axis=1,
        )
        use_fallback_guess = jnp.isfinite(fallback_residual_norm) & (
            fallback_residual_norm <= selected_residual_norm
        )
        guess = jnp.where(use_fallback_guess[:, None], fallback_guess, guess)
        selected_residual_norm = jnp.where(
            use_fallback_guess,
            fallback_residual_norm,
            selected_residual_norm,
        )
        initial_guess_source = jnp.where(
            use_fallback_guess,
            jnp.asarray(2, dtype=jnp.int8),
            initial_guess_source,
        )
    if primary_guess is not None:
        primary_residual_norm = jnp.max(
            jnp.abs(eval_residual(primary_guess)),
            axis=1,
        )
        use_primary_guess = jnp.isfinite(primary_residual_norm) & (
            primary_residual_norm <= selected_residual_norm
        )
        guess = jnp.where(use_primary_guess[:, None], primary_guess, guess)
        selected_residual_norm = jnp.where(
            use_primary_guess,
            primary_residual_norm,
            selected_residual_norm,
        )
        initial_guess_source = jnp.where(
            use_primary_guess,
            jnp.asarray(1, dtype=jnp.int8),
            initial_guess_source,
        )

    def solve_direction_batch(
        jacobian: jax.Array,
        residual: jax.Array,
        lambda_values: jax.Array,
        *,
        solver: str,
    ) -> jax.Array:
        return jax.vmap(
            lambda jac, res, lam: _solve_sep_newton_direction(
                jac,
                res,
                lambda_value=lam,
                solver=solver,
            )
        )(jacobian, residual, lambda_values)

    solve_direction_primary_jit = jax.jit(
        lambda jacobian, residual, lambda_values: solve_direction_batch(
            jacobian,
            residual,
            lambda_values,
            solver=config.linear_solver,
        )
    )
    solve_direction_fallback_jit = (
        None
        if config.fallback_solver is None
        else jax.jit(
            lambda jacobian, residual, lambda_values: solve_direction_batch(
                jacobian,
                residual,
                lambda_values,
                solver=config.fallback_solver,
            )
        )
    )
    line_search_alphas = _sep_line_search_alphas(config)
    current = guess
    current_lambda = jnp.full((batch_size,), float(config.newton_regularization), dtype=jnp.float64)
    iterations = jnp.zeros((batch_size,), dtype=jnp.int32)
    solver_active = jnp.ones((batch_size,), dtype=bool)
    termination_code = jnp.zeros((batch_size,), dtype=jnp.int8)
    fallback_active = jnp.zeros((batch_size,), dtype=bool)
    best_merit = jnp.full((batch_size,), jnp.inf, dtype=jnp.float64)
    stall_count = jnp.zeros((batch_size,), dtype=jnp.int32)
    accept_threshold = config.tol if config.accept_tol is None else float(config.accept_tol)
    lambda_retry_count = max(
        1,
        int(
            np.ceil(
                np.log(
                    float(config.lm_lambda_max)
                    / max(float(config.newton_regularization), float(config.lm_lambda_min))
                )
                / np.log(float(config.lm_lambda_scale))
            )
        )
        + 1,
    )

    for _ in range(1, config.max_iter + 1):
        residual = eval_residual(current)
        residual_norm = jnp.max(jnp.abs(residual), axis=1)
        residual_merit = _sep_residual_merit(
            residual,
            norm=config.line_search_norm,
            axis=1,
        )
        converged_now = solver_active & (residual_norm < float(config.tol))
        termination_code = jnp.where(
            converged_now,
            jnp.asarray(1, dtype=jnp.int8),
            termination_code,
        )
        solver_active = solver_active & (~converged_now)
        active = solver_active
        if not bool(np.any(np.asarray(active))):
            break
        jacobian = eval_jacobian(current)
        use_fallback = solve_direction_fallback_jit is not None and bool(
            np.any(np.asarray(active & fallback_active))
        )

        candidate = current
        candidate_merit = residual_merit
        accepted_step = jnp.zeros((batch_size,), dtype=bool)
        accepted_lambda = current_lambda
        trial_lambda = current_lambda
        for _lambda_attempt in range(lambda_retry_count):
            pending = active & (~accepted_step)
            step = solve_direction_primary_jit(jacobian, residual, trial_lambda)
            if use_fallback:
                assert solve_direction_fallback_jit is not None
                fallback_step = solve_direction_fallback_jit(jacobian, residual, trial_lambda)
                step = jnp.where(fallback_active[:, None], fallback_step, step)
            finite_step = jnp.all(jnp.isfinite(step), axis=1)
            if config.line_search:
                for alpha in tuple(float(value) for value in np.asarray(line_search_alphas)):
                    trial = current + float(alpha) * step
                    trial_residual = eval_residual(trial)
                    trial_merit = _sep_residual_merit(
                        trial_residual,
                        norm=config.line_search_norm,
                        axis=1,
                    )
                    improving = (
                        pending
                        & finite_step
                        & (~accepted_step)
                        & jnp.isfinite(trial_merit)
                        & (trial_merit < residual_merit)
                    )
                    candidate = jnp.where(improving[:, None], trial, candidate)
                    candidate_merit = jnp.where(
                        improving,
                        trial_merit,
                        candidate_merit,
                    )
                    accepted_lambda = jnp.where(improving, trial_lambda, accepted_lambda)
                    accepted_step = accepted_step | improving
                    if not bool(np.any(np.asarray(active & (~accepted_step)))):
                        break
            else:
                trial = current + step
                trial_residual = eval_residual(trial)
                trial_merit = _sep_residual_merit(
                    trial_residual,
                    norm=config.line_search_norm,
                    axis=1,
                )
                accepted_now = (
                    pending
                    & finite_step
                    & jnp.isfinite(trial_merit)
                )
                candidate = jnp.where(accepted_now[:, None], trial, candidate)
                candidate_merit = jnp.where(
                    accepted_now,
                    trial_merit,
                    candidate_merit,
                )
                accepted_lambda = jnp.where(accepted_now, trial_lambda, accepted_lambda)
                accepted_step = accepted_step | accepted_now
            if not bool(np.any(np.asarray(active & (~accepted_step)))):
                break
            trial_lambda = jnp.where(
                pending & (~accepted_step),
                jnp.minimum(trial_lambda * float(config.lm_lambda_scale), float(config.lm_lambda_max)),
                trial_lambda,
            )

        if solve_direction_fallback_jit is not None:
            rescue_pending = active & (~accepted_step) & (~fallback_active)
            if bool(np.any(np.asarray(rescue_pending))):
                rescue_lambda = jnp.maximum(
                    current_lambda,
                    jnp.asarray(float(config.lm_lambda_min), dtype=jnp.float64),
                )
                rescue_step = solve_direction_fallback_jit(jacobian, residual, rescue_lambda)
                finite_rescue = jnp.all(jnp.isfinite(rescue_step), axis=1)
                rescue_alphas = (
                    tuple(float(value) for value in np.asarray(line_search_alphas))
                    if config.line_search
                    else (1.0,)
                )
                for alpha in rescue_alphas:
                    rescue_trial = current + float(alpha) * rescue_step
                    rescue_residual = eval_residual(rescue_trial)
                    rescue_merit = _sep_residual_merit(
                        rescue_residual,
                        norm=config.line_search_norm,
                        axis=1,
                    )
                    rescued = (
                        rescue_pending
                        & finite_rescue
                        & (~accepted_step)
                        & jnp.isfinite(rescue_merit)
                        & ((rescue_merit < residual_merit) if config.line_search else True)
                    )
                    candidate = jnp.where(rescued[:, None], rescue_trial, candidate)
                    candidate_merit = jnp.where(rescued, rescue_merit, candidate_merit)
                    accepted_lambda = jnp.where(rescued, rescue_lambda, accepted_lambda)
                    accepted_step = accepted_step | rescued
                    fallback_active = fallback_active | rescued
                    if not bool(np.any(np.asarray(rescue_pending & (~accepted_step)))):
                        break

        current = jnp.where(active[:, None], candidate, current)
        iterations = iterations + (active & accepted_step).astype(jnp.int32)
        if config.linear_solver == "normal_equations":
            current_lambda = jnp.where(
                active & accepted_step & (candidate_merit < residual_merit),
                jnp.maximum(
                    accepted_lambda / float(config.lm_lambda_scale),
                    float(config.lm_lambda_min),
                ),
                current_lambda,
            )
        current_lambda = jnp.where(
            active & (~accepted_step),
            trial_lambda,
            current_lambda,
        )
        improvement_tol = jnp.maximum(
            float(config.stall_abs_tol),
            float(config.stall_rel_tol) * best_merit,
        )
        improved = active & accepted_step & (
            (~jnp.isfinite(best_merit)) | (candidate_merit + improvement_tol < best_merit)
        )
        best_merit = jnp.where(improved, candidate_merit, best_merit)
        stall_count = jnp.where(
            active & accepted_step,
            jnp.where(improved, 0, stall_count + 1),
            stall_count,
        )
        if solve_direction_fallback_jit is not None:
            fallback_active = fallback_active | (
                active & accepted_step & (stall_count >= int(config.stall_iters))
            )
        line_search_failed = active & (~accepted_step)
        termination_code = jnp.where(
            line_search_failed,
            jnp.asarray(2, dtype=jnp.int8),
            termination_code,
        )
        solver_active = solver_active & (~line_search_failed)
        if not bool(np.any(np.asarray(solver_active))):
            break

    final_residual = eval_residual(current)
    residual_norm = jnp.max(jnp.abs(final_residual), axis=1)
    max_residual_index = jnp.argmax(jnp.abs(final_residual), axis=1).astype(jnp.int32)
    max_residual_value = jnp.take_along_axis(
        final_residual,
        max_residual_index[:, None],
        axis=1,
    )[:, 0]
    converged = residual_norm < float(config.tol)
    accepted = jnp.isfinite(residual_norm) & (residual_norm <= float(accept_threshold))
    termination_code = jnp.where(
        converged,
        jnp.asarray(1, dtype=jnp.int8),
        termination_code,
    )

    level_current = _sep_solver_to_level_coordinates(current, positive_mask)
    states_by_time_batch = unflatten_batch(current)
    mean_path_blocks = [initial_state_arr]
    for t in range(1, config.periods + 1):
        weighted = probabilities[t][None, :, None] * states_by_time_batch[t - 1]
        mean_path_blocks.append(jnp.sum(weighted, axis=1))

    return BatchedSEPSolution(
        stacked_states=level_current,
        mean_path=jnp.stack(mean_path_blocks, axis=2),
        residual_norm=residual_norm,
        converged=converged,
        accepted=accepted,
        iterations=iterations,
        group_counts=counts,
        jacobian_method="autodiff",
        initial_guess_source=initial_guess_source,
        initial_residual_norm=selected_residual_norm,
        final_lambda=current_lambda,
        termination_code=termination_code,
        max_residual_index=max_residual_index,
        max_residual_value=max_residual_value,
        fallback_solver_used=fallback_active,
    )


def _solve_stochastic_extended_path_impl(
    *,
    initial_state: Sequence[float],
    terminal_state: Sequence[float],
    shock_dim: int,
    config: SEPConfig,
    deterministic_shocks: Optional[Sequence[Sequence[float]]],
    params: object,
    expectation_fn: Optional[SEPExpectationFn],
    initial_guess: Optional[Sequence[Sequence[float]]],
    residual_fn: Optional[SEPResidualFn],
    conditional_residual_fn: Optional[SEPConditionalResidualFn],
    jacobian_fn: Optional[SEPJacobianFn],
) -> SEPSolution:
    _validate_sep_config(config, shock_dim=shock_dim)
    initial_state_arr = jnp.asarray(initial_state, dtype=jnp.float64)
    terminal_state_arr = jnp.asarray(terminal_state, dtype=jnp.float64)
    state_dim = int(initial_state_arr.shape[0])
    if terminal_state_arr.shape != initial_state_arr.shape:
        raise ValueError("initial_state and terminal_state must have identical shapes.")
    if residual_fn is None and conditional_residual_fn is None:
        raise ValueError(
            "Either `residual_fn` or `conditional_residual_fn` must be provided."
        )

    if deterministic_shocks is None:
        deterministic = jnp.zeros((config.periods, shock_dim), dtype=jnp.float64)
    else:
        deterministic = jnp.asarray(deterministic_shocks, dtype=jnp.float64)
        if deterministic.shape != (config.periods, shock_dim):
            raise ValueError(
                "deterministic_shocks must have shape "
                f"({config.periods}, {shock_dim}), got {deterministic.shape}."
            )

    use_hmc = config.expectation_method == "hmc"
    jacobian_method = config.jacobian_method
    if jacobian_method == "auto":
        if use_hmc:
            jacobian_method_used = "finite_difference"
        elif jacobian_fn is not None:
            jacobian_method_used = "subgradient"
        else:
            jacobian_method_used = "autodiff"
    elif jacobian_method == "subgradient":
        if jacobian_fn is None:
            raise ValueError(
                "SEPConfig.jacobian_method='subgradient' requires a jacobian_fn."
            )
        jacobian_method_used = "subgradient"
    else:
        jacobian_method_used = jacobian_method
    rule = (
        GaussHermiteRule(
            nodes=jnp.zeros((1, shock_dim), dtype=jnp.float64),
            weights=jnp.ones((1,), dtype=jnp.float64),
        )
        if use_hmc
        else (
            _gauss_hermite_sparse_rule(config.nnodes, shock_dim, config.shock_scale)
            if config.sparse_tree
            else gauss_hermite_rule(config.nnodes, shock_dim, config.shock_scale)
        )
    )
    num_nodes = int(rule.weights.shape[0])
    counts = _group_counts(
        config.periods,
        0 if use_hmc else config.branching_order,
        num_nodes,
        sparse_tree=(config.sparse_tree and not use_hmc),
    )
    probabilities = _group_probabilities(
        rule,
        config.periods,
        0 if use_hmc else config.branching_order,
        sparse_tree=(config.sparse_tree and not use_hmc),
    )
    runtime_sparse_tree = config.sparse_tree and not use_hmc
    tree_metadata = _precompute_sep_tree_metadata(
        rule=rule,
        deterministic=deterministic,
        counts=counts,
        periods=config.periods,
        branching_order=config.branching_order,
        num_nodes=num_nodes,
        shock_dim=shock_dim,
        sparse_tree=runtime_sparse_tree,
        use_hmc=use_hmc,
    )
    tree_array_metadata = _precompute_sep_tree_array_metadata(
        rule=rule,
        metadata=tree_metadata,
        counts=counts,
        periods=config.periods,
        shock_dim=shock_dim,
    )

    if expectation_fn is None and conditional_residual_fn is None:
        def expectation_fn(next_state: jax.Array, next_shock: jax.Array, _params: object) -> jax.Array:
            return next_state

    time_offsets = [0]
    for t in range(1, config.periods + 1):
        time_offsets.append(time_offsets[-1] + counts[t] * state_dim)
    positive_mask = _sep_positive_coordinate_mask(
        counts=counts,
        state_dim=state_dim,
        positive_state_indices=config.positive_state_indices,
    )
    if config.positive_state_indices and jacobian_fn is not None:
        raise NotImplementedError(
            "Custom SEP Jacobians are not supported with positive-state log coordinates."
        )

    def unflatten(stacked: jax.Array) -> tuple[jax.Array, ...]:
        level_stacked = _sep_solver_to_level_coordinates(stacked, positive_mask)
        values = []
        for t in range(1, config.periods + 1):
            start = time_offsets[t - 1]
            end = time_offsets[t]
            values.append(jnp.reshape(level_stacked[start:end], (counts[t], state_dim)))
        return tuple(values)

    expected_stacked_size = time_offsets[-1]
    if initial_guess is None:
        guess_levels = jnp.concatenate(
            [
                jnp.tile(terminal_state_arr, (counts[t], 1)).reshape(-1)
                for t in range(1, config.periods + 1)
            ],
            axis=0,
        )
    else:
        guess_arr = jnp.asarray(initial_guess, dtype=jnp.float64)
        guess_levels = guess_arr.reshape(-1)
        if guess_levels.shape != (expected_stacked_size,):
            raise ValueError(
                "initial_guess must flatten to shape "
                f"({expected_stacked_size},), got {guess_levels.shape}."
            )
    guess = _sep_levels_to_solver_coordinates(guess_levels, positive_mask)

    def residual_vector_loop(stacked: jax.Array) -> jax.Array:
        states_by_time = unflatten(stacked)
        residuals = []
        zero_shock = jnp.zeros((shock_dim,), dtype=jnp.float64)
        terminal_expectation = None
        if conditional_residual_fn is None:
            terminal_expectation = expectation_fn(terminal_state_arr, zero_shock, params)
        for t in range(1, config.periods + 1):
            current_states = states_by_time[t - 1]
            prev_states = (
                jnp.expand_dims(initial_state_arr, axis=0)
                if t == 1
                else states_by_time[t - 2]
            )
            next_states = None if t == config.periods else states_by_time[t]
            period_current_shocks = tree_metadata.current_shocks[t - 1]
            period_parent_indices = tree_metadata.parent_indices[t - 1]
            period_child_groups = tree_metadata.child_groups[t - 1]
            period_child_shocks = tree_metadata.child_shocks[t - 1]
            for g in range(counts[t]):
                if t == 1:
                    prev_state = prev_states[0]
                else:
                    assert period_parent_indices is not None
                    parent = int(period_parent_indices[g])
                    prev_state = prev_states[parent]

                deterministic_shock = deterministic[t - 1]
                current_shock = period_current_shocks[g]

                if conditional_residual_fn is None:
                    if use_hmc and t < config.periods and t <= config.branching_order and shock_dim > 0:
                        next_state = next_states[0]

                        def sample_residual(sampled_shock: jax.Array) -> jax.Array:
                            expected_term = expectation_fn(
                                next_state,
                                deterministic[t] + sampled_shock,
                                params,
                            )
                            return residual_fn(
                                prev_state,
                                current_states[g],
                                expected_term,
                                current_shock,
                                params,
                            )

                        sample_key = jax.random.PRNGKey(config.hmc_seed)
                        sample_key = jax.random.fold_in(sample_key, t)
                        sample_key = jax.random.fold_in(sample_key, g)
                        sample_key = jax.random.fold_in(sample_key, 17)
                        residuals.append(
                            _hmc_expectation_mean(
                                sample_residual,
                                shock_dim=shock_dim,
                                config=config,
                                key=sample_key,
                            )
                        )
                        continue

                    if t == config.periods:
                        expected_term = terminal_expectation
                    else:
                        assert period_child_groups is not None
                        assert period_child_shocks is not None
                        child_groups = period_child_groups[g]
                        child_shocks = period_child_shocks[g]
                        if len(child_groups) == 1:
                            expected_term = expectation_fn(
                                next_states[child_groups[0]],
                                child_shocks[0],
                                params,
                            )
                        else:
                            child_terms = []
                            for local_idx, child in enumerate(child_groups):
                                child_terms.append(
                                    rule.weights[local_idx]
                                    * expectation_fn(
                                        next_states[child],
                                        child_shocks[local_idx],
                                        params,
                                    )
                                )
                            expected_term = jnp.sum(
                                jnp.stack(child_terms, axis=0),
                                axis=0,
                            )

                    residuals.append(
                        residual_fn(
                            prev_state,
                            current_states[g],
                            expected_term,
                            current_shock,
                            params,
                        )
                    )
                    continue

                if use_hmc and t <= config.branching_order and shock_dim > 0:
                    next_state = terminal_state_arr if t == config.periods else next_states[0]

                    def sample_residual(sampled_shock: jax.Array) -> jax.Array:
                        return conditional_residual_fn(
                            prev_state,
                            current_states[g],
                            next_state,
                            deterministic_shock + sampled_shock,
                            params,
                        )

                    sample_key = jax.random.PRNGKey(config.hmc_seed)
                    sample_key = jax.random.fold_in(sample_key, t)
                    sample_key = jax.random.fold_in(sample_key, g)
                    residuals.append(
                        _hmc_expectation_mean(
                            sample_residual,
                            shock_dim=shock_dim,
                            config=config,
                            key=sample_key,
                        )
                    )
                    continue

                if t == config.periods:
                    residuals.append(
                        conditional_residual_fn(
                            prev_state,
                            current_states[g],
                            terminal_state_arr,
                            current_shock,
                            params,
                        )
                    )
                    continue

                assert period_child_groups is not None
                child_groups = period_child_groups[g]
                if len(child_groups) == 1:
                    residuals.append(
                        conditional_residual_fn(
                            prev_state,
                            current_states[g],
                            next_states[child_groups[0]],
                            current_shock,
                            params,
                        )
                    )
                    continue

                child_terms = []
                for local_idx, child in enumerate(child_groups):
                    child_terms.append(
                        rule.weights[local_idx]
                        * conditional_residual_fn(
                            prev_state,
                            current_states[g],
                            next_states[child],
                            current_shock,
                            params,
                        )
                    )
                residuals.append(jnp.sum(jnp.stack(child_terms, axis=0), axis=0))
        return jnp.concatenate(residuals, axis=0)

    def residual_vector_vectorized(stacked: jax.Array) -> jax.Array:
        states_by_time = unflatten(stacked)
        residuals = []
        zero_shock = jnp.zeros((shock_dim,), dtype=jnp.float64)
        terminal_expectation = None
        if conditional_residual_fn is None:
            assert expectation_fn is not None
            terminal_expectation = expectation_fn(terminal_state_arr, zero_shock, params)

        def weighted_child_sum(terms: jax.Array, weights: jax.Array) -> jax.Array:
            weight_shape = (weights.shape[0],) + (1,) * (terms.ndim - 1)
            return jnp.sum(jnp.reshape(weights, weight_shape) * terms, axis=0)

        for t in range(1, config.periods + 1):
            current_states = states_by_time[t - 1]
            if t == 1:
                prev_states = jnp.broadcast_to(
                    initial_state_arr,
                    (counts[t], state_dim),
                )
            else:
                parent_indices = tree_array_metadata.parent_indices[t - 1]
                prev_states = states_by_time[t - 2][parent_indices]
            current_shocks = tree_array_metadata.current_shocks[t - 1]

            if conditional_residual_fn is None:
                assert residual_fn is not None
                assert expectation_fn is not None
                if t == config.periods:
                    assert terminal_expectation is not None
                    expected_terms = jnp.broadcast_to(
                        terminal_expectation,
                        (counts[t],) + terminal_expectation.shape,
                    )
                else:
                    child_indices = tree_array_metadata.child_indices[t - 1]
                    child_weights = tree_array_metadata.child_weights[t - 1]
                    child_shocks = tree_array_metadata.child_shocks[t - 1]
                    assert child_indices is not None
                    assert child_weights is not None
                    assert child_shocks is not None
                    next_states = states_by_time[t]
                    child_states = next_states[child_indices]

                    def group_expectation(
                        group_child_states: jax.Array,
                        group_child_shocks: jax.Array,
                        group_weights: jax.Array,
                    ) -> jax.Array:
                        terms = jax.vmap(
                            lambda next_state, next_shock: expectation_fn(
                                next_state,
                                next_shock,
                                params,
                            )
                        )(group_child_states, group_child_shocks)
                        return weighted_child_sum(terms, group_weights)

                    expected_terms = jax.vmap(group_expectation)(
                        child_states,
                        child_shocks,
                        child_weights,
                    )

                residuals.append(
                    jax.vmap(
                        lambda prev, current, expected, shock: residual_fn(
                            prev,
                            current,
                            expected,
                            shock,
                            params,
                        )
                    )(prev_states, current_states, expected_terms, current_shocks)
                )
                continue

            assert conditional_residual_fn is not None
            if t == config.periods:
                terminal_states = jnp.broadcast_to(
                    terminal_state_arr,
                    (counts[t], state_dim),
                )
                residuals.append(
                    jax.vmap(
                        lambda prev, current, next_state, shock: conditional_residual_fn(
                            prev,
                            current,
                            next_state,
                            shock,
                            params,
                        )
                    )(prev_states, current_states, terminal_states, current_shocks)
                )
                continue

            child_indices = tree_array_metadata.child_indices[t - 1]
            child_weights = tree_array_metadata.child_weights[t - 1]
            assert child_indices is not None
            assert child_weights is not None
            next_states = states_by_time[t]
            child_states = next_states[child_indices]

            def group_conditional_residual(
                prev_state: jax.Array,
                current_state: jax.Array,
                current_shock: jax.Array,
                group_child_states: jax.Array,
                group_weights: jax.Array,
            ) -> jax.Array:
                terms = jax.vmap(
                    lambda next_state: conditional_residual_fn(
                        prev_state,
                        current_state,
                        next_state,
                        current_shock,
                        params,
                    )
                )(group_child_states)
                return weighted_child_sum(terms, group_weights)

            residuals.append(
                jax.vmap(group_conditional_residual)(
                    prev_states,
                    current_states,
                    current_shocks,
                    child_states,
                    child_weights,
                )
            )

        return jnp.concatenate([period.reshape(-1) for period in residuals], axis=0)

    def make_residual_tools(
        *,
        vectorized: bool,
    ) -> tuple[
        Callable[[jax.Array], jax.Array],
        Callable[[jax.Array], jax.Array],
        Optional[Callable[[jax.Array], jax.Array]],
        Optional[Callable[[jax.Array], jax.Array]],
    ]:
        residual = (
            residual_vector_vectorized
            if vectorized and not use_hmc
            else residual_vector_loop
        )
        residual_evaluator = (
            jax.jit(residual) if bool(config.jit) and not use_hmc else residual
        )
        jacobian_evaluator = (
            jax.jit(jax.jacobian(residual))
            if bool(config.jit) and not use_hmc and jacobian_method_used == "autodiff"
            else None
        )
        batched_residual_evaluator = (
            jax.jit(jax.vmap(residual))
            if (
                bool(config.jit)
                and not use_hmc
                and bool(config.line_search)
                and bool(config.line_search_batch)
            )
            else None
        )
        return (
            residual,
            residual_evaluator,
            jacobian_evaluator,
            batched_residual_evaluator,
        )

    residual_vector, residual_eval, jacobian_eval, batched_residual_eval = make_residual_tools(
        vectorized=bool(config.vectorize_residual),
    )
    try:
        residual_norm = float(
            np.asarray(jnp.linalg.norm(residual_eval(guess), ord=jnp.inf))
        )
    except Exception:
        if not bool(config.vectorize_residual) or use_hmc:
            raise
        residual_vector, residual_eval, jacobian_eval, batched_residual_eval = make_residual_tools(
            vectorized=False,
        )
        residual_norm = float(
            np.asarray(jnp.linalg.norm(residual_eval(guess), ord=jnp.inf))
        )
    accept_threshold = (
        config.tol if config.accept_tol is None else float(config.accept_tol)
    )
    converged = residual_norm < config.tol
    iterations = 0
    current = guess
    current_lambda = float(config.newton_regularization)
    active_solver = config.linear_solver
    line_search_alphas = _sep_line_search_alphas(config)
    line_search_alpha_tail = line_search_alphas[1:]
    line_search_alpha_values = tuple(
        float(alpha) for alpha in np.asarray(line_search_alphas)
    )
    direction_eval = (
        _solve_sep_newton_direction_jit
        if bool(config.jit) and not use_hmc and config.fallback_solver is None
        else _solve_sep_newton_direction
    )
    best_err = np.inf
    stall_count = 0

    for iteration in range(1, config.max_iter + 1):
        residual = residual_eval(current)
        residual_norm = float(np.asarray(jnp.linalg.norm(residual, ord=jnp.inf)))
        if residual_norm < config.tol:
            converged = True
            iterations = iteration - 1
            break
        residual_merit = float(
            np.asarray(
                _sep_residual_merit(
                    residual,
                    norm=config.line_search_norm,
                )
            )
        )

        if jacobian_method_used == "finite_difference":
            jacobian = _finite_difference_jacobian(residual_eval, current)
        elif jacobian_method_used == "subgradient":
            jacobian = _validate_sep_custom_jacobian(
                jacobian_fn(current),
                expected_shape=(int(residual.shape[0]), int(current.shape[0])),
            )
        elif jacobian_eval is not None:
            jacobian = jacobian_eval(current)
        else:
            jacobian = jax.jacobian(residual_vector)(current)

        accepted = False
        candidate = current
        err_after = residual_merit
        lambda_value = current_lambda
        while lambda_value <= config.lm_lambda_max:
            step = direction_eval(
                jacobian,
                residual,
                lambda_value=lambda_value,
                solver=active_solver,
            )
            if not bool(jnp.all(jnp.isfinite(step))):
                lambda_value *= config.lm_lambda_scale
                continue

            if config.line_search:
                batch_search_finished = False
                trial = current + step
                trial_residual = residual_eval(trial)
                trial_merit = float(
                    np.asarray(
                        _sep_residual_merit(
                            trial_residual,
                            norm=config.line_search_norm,
                        )
                    )
                )
                if np.isfinite(trial_merit) and trial_merit < residual_merit:
                    candidate = trial
                    err_after = trial_merit
                    if active_solver == "normal_equations":
                        current_lambda = max(
                            lambda_value / config.lm_lambda_scale,
                            config.lm_lambda_min,
                        )
                    accepted = True

                if (
                    not accepted
                    and batched_residual_eval is not None
                    and int(line_search_alpha_tail.shape[0]) > 0
                ):
                    try:
                        trials = current[None, :] + line_search_alpha_tail[:, None] * step[None, :]
                        trial_residuals = batched_residual_eval(trials)
                        trial_merits = _sep_residual_merit(
                            trial_residuals,
                            norm=config.line_search_norm,
                            axis=1,
                        )
                        improving = jnp.isfinite(trial_merits) & (
                            trial_merits < residual_merit
                        )
                        improving_np = np.asarray(improving)
                        batch_search_finished = True
                        if bool(np.any(improving_np)):
                            accepted_index = int(np.flatnonzero(improving_np)[0])
                            candidate = trials[accepted_index]
                            err_after = float(
                                np.asarray(trial_merits[accepted_index])
                            )
                            if active_solver == "normal_equations":
                                current_lambda = max(
                                    lambda_value / config.lm_lambda_scale,
                                    config.lm_lambda_min,
                                )
                            accepted = True
                    except Exception:
                        batched_residual_eval = None

                if not accepted and not batch_search_finished:
                    for alpha in line_search_alpha_values[1:]:
                        trial = current + alpha * step
                        trial_residual = residual_eval(trial)
                        trial_merit = float(
                            np.asarray(
                                _sep_residual_merit(
                                    trial_residual,
                                    norm=config.line_search_norm,
                                )
                            )
                        )
                        if np.isfinite(trial_merit) and trial_merit < residual_merit:
                            candidate = trial
                            err_after = trial_merit
                            if active_solver == "normal_equations":
                                current_lambda = max(
                                    lambda_value / config.lm_lambda_scale,
                                    config.lm_lambda_min,
                                )
                            accepted = True
                            break
            else:
                alpha = 1.0
                trial = current + alpha * step
                trial_residual = residual_eval(trial)
                trial_merit = float(
                    np.asarray(
                        _sep_residual_merit(
                            trial_residual,
                            norm=config.line_search_norm,
                        )
                    )
                )
                if np.isfinite(trial_merit):
                    candidate = trial
                    err_after = trial_merit
                    if active_solver == "normal_equations":
                        if trial_merit < residual_merit:
                            current_lambda = max(
                                lambda_value / config.lm_lambda_scale,
                                config.lm_lambda_min,
                            )
                        else:
                            current_lambda = min(
                                lambda_value * config.lm_lambda_scale,
                                config.lm_lambda_max,
                            )
                    accepted = True
            if active_solver == "normal_equations" and accepted and config.line_search:
                break

            if accepted:
                break
            lambda_value *= config.lm_lambda_scale

        if not accepted:
            iterations = iteration - 1
            break

        current = candidate
        iterations = iteration
        if not np.isfinite(best_err):
            best_err = err_after
            stall_count = 0
        else:
            improvement_tol = max(
                config.stall_abs_tol,
                config.stall_rel_tol * best_err,
            )
            if err_after + improvement_tol < best_err:
                best_err = err_after
                stall_count = 0
            else:
                stall_count += 1

        if (
            active_solver == "normal_equations"
            and config.fallback_solver is not None
            and stall_count >= config.stall_iters
        ):
            active_solver = config.fallback_solver
            stall_count = 0

    final_residual = residual_eval(current)
    final_residual_np = np.asarray(final_residual, dtype=np.float64)
    residual_norm = float(np.asarray(jnp.linalg.norm(final_residual, ord=jnp.inf)))
    max_residual_index = int(np.argmax(np.abs(final_residual_np)))
    converged = residual_norm < config.tol
    accepted = bool(np.isfinite(residual_norm) and residual_norm <= accept_threshold)

    level_current = _sep_solver_to_level_coordinates(current, positive_mask)
    states_by_time = unflatten(current)
    mean_path = [initial_state_arr]
    for t in range(1, config.periods + 1):
        weighted = probabilities[t][:, None] * states_by_time[t - 1]
        mean_path.append(jnp.sum(weighted, axis=0))

    return SEPSolution(
        stacked_states=level_current,
        mean_path=jnp.stack(mean_path, axis=1),
        residual_norm=residual_norm,
        converged=converged,
        accepted=accepted,
        iterations=iterations,
        group_counts=counts,
        jacobian_method=jacobian_method_used,
        max_residual_index=max_residual_index,
        max_residual_value=float(final_residual_np[max_residual_index]),
    )


def _solve_sep_newton_direction(
    jacobian: jax.Array,
    residual: jax.Array,
    *,
    lambda_value: float,
    solver: str,
) -> jax.Array:
    jacobian_arr = jnp.asarray(jacobian, dtype=jnp.float64)
    residual_arr = jnp.asarray(residual, dtype=jnp.float64).reshape(-1)
    ncols = int(jacobian_arr.shape[1])
    lambda_arr = jnp.asarray(lambda_value, dtype=jacobian_arr.dtype)
    if solver == "normal_equations":
        normal_matrix = jacobian_arr.T @ jacobian_arr
        gradient = jacobian_arr.T @ residual_arr
        eye = jnp.eye(normal_matrix.shape[0], dtype=normal_matrix.dtype)
        return jnp.linalg.solve(normal_matrix + lambda_arr * eye, -gradient)
    if solver == "qr":
        eye = jnp.eye(ncols, dtype=jacobian_arr.dtype)
        sqrt_lambda = jnp.sqrt(lambda_arr)
        augmented_matrix = jnp.concatenate([jacobian_arr, sqrt_lambda * eye], axis=0)
        augmented_rhs = jnp.concatenate(
            [-residual_arr, jnp.zeros((ncols,), dtype=residual_arr.dtype)],
            axis=0,
        )
        q, r = jnp.linalg.qr(augmented_matrix, mode="reduced")
        return jnp.linalg.solve(r, q.T @ augmented_rhs)
    raise ValueError(
        f"Unknown SEP linear_solver={solver!r}. Use 'normal_equations' or 'qr'."
    )


_solve_sep_newton_direction_jit = jax.jit(
    _solve_sep_newton_direction,
    static_argnames=("solver",),
)
