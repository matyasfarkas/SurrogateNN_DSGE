#!/usr/bin/env python3
"""Profile the surrogate-SEP pipeline pieces that can run on JAX devices.

This is a staging profiler, not a claim that the full HLT nonlinear pipeline is
already GPU-native. It separates three costs:

1. HLT-shaped supervised ResNet training on JAX.
2. Callback, adaptive SEP, and fixed-config batched SEP ROM/FOM target generation.
3. A small sparse-tree SEP Newton solve microbenchmark.

The first item should be GPU accelerated today. The second and third items are
included to expose the remaining bottleneck before spending GPUHub time on a
large run.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
from scipy.stats import norm, rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import jax
import jax.numpy as jnp

from surrogatenn_dsge.dsge import solve_first_order_dsge_solution_jax
from surrogatenn_dsge.inference import _first_order_dynamic_jacobian_jax

from surrogatenn_dsge import (
    GateCalibrationConfig,
    RegimeSwitchConfig,
    SEPConfig,
    SurrogateDataset,
    SurrogatePipelineResult,
    build_surrogate_residual_arrays_from_batched_sep_jax,
    build_surrogate_residual_arrays_from_batched_sep_feature_grid_jax,
    build_surrogate_residual_arrays_jax,
    build_surrogate_residual_dataset,
    calibrate_gate,
    calibrate_gate_bias,
    compute_gate_stat_series,
    bounded_log_abs_det_jacobian,
    bounded_to_unconstrained,
    fit_surrogate_pipeline_from_batched_arrays_jax,
    fit_surrogate_pipeline_from_batched_sep_jax,
    fit_surrogate_pipeline,
    load_batched_surrogate_arrays_checkpoint,
    load_surrogate_bundle,
    parse_macro_model,
    predict_frozen_batch,
    resolve_jax_device,
    save_batched_surrogate_arrays_checkpoint,
    save_posterior_draws_npz,
    save_surrogate_bundle,
    get_parameter_names,
    gate_probabilities,
    sample_parameter_design,
    solve_batched_stochastic_extended_path_model,
    solve_batched_stochastic_extended_path_residual_expectation,
    solve_first_order_model_jax,
    solve_stochastic_extended_path_residual_expectation,
    static_hmc_sample,
    surrogate_trajectory_hmc_sample,
    summarize_batched_surrogate_arrays,
    summarize_surrogate_dataset,
    surrogate_inversion_loglik_per_period,
    surrogate_inversion_loglikelihood_jax,
    train_surrogate_from_batched_arrays_jax,
    train_surrogate_from_dataset,
    unconstrained_to_bounded,
)


DEFAULT_RESULTS_DIR = ROOT / "benchmarks" / "results" / "surrogate_pipeline_gpu"

SW07_SAFE_15_PARAMETERS = (
    "calfa",
    "cg",
    "cgy",
    "cindw",
    "crdy",
    "crhob",
    "crhoqs",
    "crpi",
    "crr",
    "cry",
    "csigl",
    "z_ea",
    "z_eg",
    "z_em",
    "z_ew",
)

SW07_SAFE_27_PARAMETERS = (
    "calfa",
    "cg",
    "cgy",
    "cindw",
    "cmap",
    "cmaw",
    "constelab",
    "crdy",
    "crhoa",
    "crhob",
    "crhog",
    "crhoms",
    "crhopinf",
    "crhoqs",
    "crhow",
    "crpi",
    "crr",
    "cry",
    "csigl",
    "ctou",
    "z_ea",
    "z_eb",
    "z_eg",
    "z_em",
    "z_epinf",
    "z_eqs",
    "z_ew",
)


@dataclass(frozen=True)
class SyntheticHLTShape:
    state_dim: int = 40
    shock_dim: int = 7
    theta_dim: int = 18
    obs_dim: int = 7

    @property
    def input_dim(self) -> int:
        return self.state_dim + self.shock_dim + self.theta_dim

    @property
    def output_dim(self) -> int:
        return self.obs_dim + self.state_dim


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _finite_float_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _hlt_runtime_parameters_from_steady_state_result(
    raw_parameter_values: Any,
    steady_state_result: Any,
) -> tuple[np.ndarray, bool, float]:
    """Return parameters resolved by a successful HLT steady-state solve.

    HLT contains calibrated parameters determined by steady-state/parameter
    equations.  The solved steady state and ROM linearization must therefore use
    the solver's returned parameter vector, not only the raw sampled theta
    vector embedded in the full parameter vector.
    """

    raw = np.asarray(raw_parameter_values, dtype=np.float64)
    try:
        converged = bool(steady_state_result.converged)
        candidate = np.asarray(steady_state_result.parameter_values, dtype=np.float64)
    except Exception:
        return raw, False, 0.0
    if not converged or candidate.shape != raw.shape or not np.isfinite(candidate).all():
        return raw, False, 0.0
    max_delta = float(np.max(np.abs(candidate - raw))) if candidate.size else 0.0
    return candidate, True, max_delta


def _validate_gali_standardized_innovations(model: Any, case: Mapping[str, Any]) -> None:
    """Reject a Galí payload that applies equation-level shock scales twice.

    The nonlinear Galí source writes, for example, ``std_a * eps_a[x]``.  The
    exogenous ``eps_*`` values are therefore standardized innovations.  The
    inversion likelihood's ``shock_sigmas`` field describes those innovations,
    not the already-embedded ``std_*`` parameters.
    """

    if str(getattr(model, "name", "")) != "Gali_2015_chapter_3_nonlinear":
        return
    expected_convention = "standard_normal_innovations_scaled_in_model_equations"
    convention = str(case.get("shock_scale_convention", ""))
    if convention != expected_convention:
        raise ValueError(
            "The nonlinear Galí payload must declare shock_scale_convention="
            f"{expected_convention!r}; got {convention!r}."
        )
    shock_names = tuple(str(name) for name in case.get("shock_names", ()))
    model_shocks = tuple(str(name) for name in model.timings.exo)
    if shock_names != model_shocks:
        raise ValueError(
            "The nonlinear Galí payload shock_names must match model exogenous "
            f"innovations in order: payload={shock_names}, model={model_shocks}."
        )
    shock_sigmas = {str(name): float(value) for name, value in dict(case["shock_sigmas"]).items()}
    nonstandard = {
        name: shock_sigmas.get(name)
        for name in shock_names
        if name not in shock_sigmas or not math.isclose(shock_sigmas[name], 1.0, rel_tol=0.0, abs_tol=0.0)
    }
    if nonstandard:
        raise ValueError(
            "The nonlinear Galí equations already apply std_a/std_nu/std_z; "
            "shock_sigmas must be 1.0 for standardized eps innovations. "
            f"Invalid values: {nonstandard}."
        )
    scale_parameters = {
        str(shock): str(parameter)
        for shock, parameter in dict(case.get("model_innovation_scale_parameters", {})).items()
    }
    if set(scale_parameters) != set(shock_names):
        raise ValueError(
            "model_innovation_scale_parameters must map every Galí shock exactly once."
        )
    missing_parameters = sorted(set(scale_parameters.values()) - set(model.parameter_names))
    if missing_parameters:
        raise ValueError(
            "Unknown Galí model innovation-scale parameters: " + ", ".join(missing_parameters)
        )


def _finite_quantile_summary(values: Sequence[float]) -> dict[str, float | None]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"count": 0, "min": None, "p50": None, "p90": None, "max": None}
    return {
        "count": int(array.size),
        "min": float(np.min(array)),
        "p50": float(np.quantile(array, 0.50)),
        "p90": float(np.quantile(array, 0.90)),
        "max": float(np.max(array)),
    }


def _parity_metrics(
    *,
    value: float,
    reference: float | None,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    """Return scale-aware parity diagnostics for scalar likelihood checks."""

    atol_float = float(atol)
    rtol_float = float(rtol)
    if atol_float < 0.0 or rtol_float < 0.0:
        raise ValueError(f"Parity tolerances must be nonnegative, got atol={atol}, rtol={rtol}.")
    if reference is None:
        return {
            "value_minus_reference": None,
            "abs_diff": None,
            "rel_diff": None,
            "scale": None,
            "atol": atol_float,
            "rtol": rtol_float,
            "effective_tol": None,
            "ok": None,
        }
    value_float = float(value)
    reference_float = float(reference)
    diff = value_float - reference_float
    abs_diff = abs(diff)
    scale = max(abs(reference_float), 1.0)
    effective_tol = atol_float + rtol_float * scale
    return {
        "value_minus_reference": diff,
        "abs_diff": abs_diff,
        "rel_diff": abs_diff / scale,
        "scale": scale,
        "atol": atol_float,
        "rtol": rtol_float,
        "effective_tol": effective_tol,
        "ok": bool(abs_diff <= effective_tol),
    }


def _bundle_path_from_args(args: argparse.Namespace) -> Path | None:
    configured = getattr(args, "hlt_surrogate_bundle_path", None)
    if configured is not None:
        return Path(configured)
    output = getattr(args, "output", None)
    if output is None:
        return None
    output_path = Path(output)
    return output_path.with_name(f"{output_path.stem}_surrogate_bundle.snn.npz")


def _target_arrays_checkpoint_path_from_args(args: argparse.Namespace) -> Path | None:
    configured = getattr(args, "hlt_target_arrays_checkpoint_path", None)
    if configured is not None:
        return Path(configured)
    output = getattr(args, "output", None)
    if output is None:
        return None
    output_path = Path(output)
    return output_path.with_name(f"{output_path.stem}_target_arrays.npz")


def _training_namespace_from_bundle(bundle: Any) -> SimpleNamespace:
    """Adapt a loaded portable bundle to the fields used by the HLT profile."""

    metadata = dict(bundle.metadata)
    train_size = int(metadata.get("train_size") or (0 if bundle.train_idx is None else bundle.train_idx.size))
    val_size = int(metadata.get("val_size") or (0 if bundle.val_idx is None else bundle.val_idx.size))
    test_size = int(metadata.get("test_size") or (0 if bundle.test_idx is None else bundle.test_idx.size))
    split = SimpleNamespace(train_size=train_size, val_size=val_size, test_size=test_size)
    return SimpleNamespace(
        frozen=bundle.frozen,
        split=split,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        validation_rmse=bundle.validation_rmse,
        validation_rmse_residual=bundle.validation_rmse_residual,
        validation_rmse_rom=bundle.validation_rmse_rom,
        validation_improvement=bundle.validation_improvement,
        test_rmse=bundle.test_rmse,
        test_rmse_residual=bundle.test_rmse_residual,
        test_rmse_rom=bundle.test_rmse_rom,
        test_improvement=bundle.test_improvement,
        metadata=metadata,
    )


def _target_full_path_success_applicable(target_diagnostics: Mapping[str, Any]) -> bool:
    """Return whether theta-level full-path success is meaningful for targets."""

    explicit = target_diagnostics.get("theta_full_success_applicable")
    if explicit is not None:
        return bool(explicit)
    builder = str(
        target_diagnostics.get("builder")
        or target_diagnostics.get("source_target_builder")
        or ""
    ).strip().lower().replace("_", "-")
    source_builder = str(target_diagnostics.get("source_target_builder") or "").strip().lower().replace("_", "-")
    if builder in {"grid-batched-sep", "feature-grid-batched-sep"} or source_builder in {
        "grid-batched-sep",
        "feature-grid-batched-sep",
    }:
        return False
    if (
        target_diagnostics.get("training_input") == "BatchedSurrogateRolloutArrays"
        and target_diagnostics.get("theta_full_success_count") is None
    ):
        return False
    return True


def _check_hlt_checkpoint_model(metadata: Mapping[str, Any], model_sha256: str) -> None:
    if (metadata.get("parameter_resolution") != "structural-v1"
            or metadata.get("model_sha256") != model_sha256):
        raise ValueError(
            "Incompatible HLT checkpoint: regenerate SEP targets and retrain the "
            "surrogate with the current model and parameter definitions."
        )


def _validate_loaded_hlt_surrogate(
    *,
    frozen: Any,
    input_names: Sequence[str],
    output_names: Sequence[str],
    parameter_subset: Sequence[str],
    metadata: dict[str, Any],
) -> None:
    d_in = int(getattr(frozen, "d_in"))
    d_out = int(getattr(frozen, "d_out"))
    if d_in != len(input_names):
        raise ValueError(
            "Loaded HLT surrogate input dimension does not match this run: "
            f"{d_in} vs {len(input_names)}."
        )
    if d_out != len(output_names):
        raise ValueError(
            "Loaded HLT surrogate output dimension does not match this run: "
            f"{d_out} vs {len(output_names)}."
        )
    saved_subset = metadata.get("parameter_subset")
    if saved_subset is not None and tuple(saved_subset) != tuple(parameter_subset):
        raise ValueError(
            "Loaded HLT surrogate parameter subset does not match this run: "
            f"{tuple(saved_subset)!r} vs {tuple(parameter_subset)!r}."
        )


def _validate_loaded_target_arrays(
    arrays: Any,
    *,
    input_names: Sequence[str],
    output_names: Sequence[str],
    theta: Any,
    parameter_subset: Sequence[str],
    metadata: dict[str, Any],
) -> None:
    x_shape = tuple(int(dim) for dim in arrays.X.shape)
    y_shape = tuple(int(dim) for dim in arrays.Y.shape)
    if len(x_shape) != 2 or x_shape[0] != len(input_names):
        raise ValueError(
            "Loaded HLT target-array checkpoint input dimension does not match this run: "
            f"{x_shape} vs {len(input_names)} features."
        )
    if len(y_shape) != 2 or y_shape[0] != len(output_names):
        raise ValueError(
            "Loaded HLT target-array checkpoint output dimension does not match this run: "
            f"{y_shape} vs {len(output_names)} targets."
        )
    if tuple(arrays.Y_rom.shape) != y_shape:
        raise ValueError(
            "Loaded HLT target-array checkpoint has inconsistent Y/Y_rom shapes: "
            f"{tuple(arrays.Y.shape)} vs {tuple(arrays.Y_rom.shape)}."
        )
    current_theta = np.asarray(theta, dtype=np.float64)
    saved_theta = np.asarray(arrays.theta, dtype=np.float64)
    if saved_theta.shape != current_theta.shape or not np.allclose(saved_theta, current_theta, rtol=1e-10, atol=1e-10):
        raise ValueError(
            "Loaded HLT target-array checkpoint theta design does not match this run after runtime preflight: "
            f"{saved_theta.shape} vs {current_theta.shape}."
        )
    saved_subset = metadata.get("parameter_subset")
    if saved_subset is not None and tuple(saved_subset) != tuple(parameter_subset):
        raise ValueError(
            "Loaded HLT target-array checkpoint parameter subset does not match this run: "
            f"{tuple(saved_subset)!r} vs {tuple(parameter_subset)!r}."
        )


def _progress(message: str) -> None:
    print(f"[profile] {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}", flush=True)


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _sep_group_counts_for_estimate(
    *,
    periods: int,
    branching_order: int,
    nnodes: int,
    shock_dim: int,
    sparse_tree: bool,
) -> tuple[int, ...]:
    if shock_dim <= 0:
        num_nodes = 1
    elif sparse_tree:
        num_nodes = int(shock_dim) * int(nnodes)
    else:
        num_nodes = int(nnodes) ** int(shock_dim)
    counts = [1]
    for t in range(1, int(periods) + 1):
        if sparse_tree:
            if int(branching_order) <= 0 or num_nodes <= 1:
                counts.append(1)
            else:
                branch_levels = min(max(t - 1, 0), int(branching_order))
                counts.append(1 + (num_nodes - 1) * branch_levels)
        elif t <= int(branching_order):
            counts.append(num_nodes**t)
        else:
            counts.append(num_nodes ** int(branching_order))
    return tuple(int(value) for value in counts)


def _estimate_batched_sep_dense_memory(
    *,
    config: SEPConfig,
    state_dim: int,
    shock_dim: int,
    total_batch_size: int,
    chunk_size: int,
) -> dict[str, Any]:
    """Estimate dense SEP Jacobian size before XLA compilation.

    The current batched SEP Newton path explicitly forms a dense per-theta
    Jacobian. QR/autotuning can require much more memory than the raw Jacobian,
    so the workspace estimate is intentionally conservative and diagnostic only.
    """

    effective_chunk_size = max(1, min(int(chunk_size), int(total_batch_size)))
    group_counts = _sep_group_counts_for_estimate(
        periods=int(config.periods),
        branching_order=int(config.branching_order),
        nnodes=int(config.nnodes),
        shock_dim=int(shock_dim),
        sparse_tree=bool(config.sparse_tree),
    )
    stacked_unknowns = int(sum(group_counts[1:]) * int(state_dim))
    bytes_per_float = 8
    gib = 1024.0**3
    per_theta_dense_gib = (stacked_unknowns * stacked_unknowns * bytes_per_float) / gib
    chunk_dense_gib = per_theta_dense_gib * effective_chunk_size
    all_theta_dense_gib = per_theta_dense_gib * int(total_batch_size)
    workspace_multiplier = 12.0 if str(config.linear_solver) == "qr" else 4.0
    return {
        "group_counts": list(group_counts),
        "stacked_unknowns": int(stacked_unknowns),
        "total_batch_size": int(total_batch_size),
        "chunk_size": int(effective_chunk_size),
        "per_theta_dense_jacobian_gib": float(per_theta_dense_gib),
        "chunk_dense_jacobian_gib": float(chunk_dense_gib),
        "all_theta_dense_jacobian_gib": float(all_theta_dense_gib),
        "rough_chunk_workspace_gib": float(chunk_dense_gib * workspace_multiplier),
        "rough_all_theta_workspace_gib": float(all_theta_dense_gib * workspace_multiplier),
        "workspace_multiplier": float(workspace_multiplier),
        "linear_solver": str(config.linear_solver),
    }


def _shift_single_path_sep_initial_guess(
    stacked_states: Any,
    terminal_states: Any,
    *,
    periods: int,
    state_dim: int,
) -> np.ndarray:
    """Shift a deterministic SEP path forward by one receding-horizon period."""

    stacked = np.asarray(stacked_states, dtype=np.float64)
    terminal = np.asarray(terminal_states, dtype=np.float64)
    if stacked.ndim != 2:
        raise ValueError(
            "stacked_states must have shape "
            f"(batch, {int(periods) * int(state_dim)}), got {stacked.shape}."
        )
    expected_shape = (stacked.shape[0], int(periods) * int(state_dim))
    if stacked.shape != expected_shape:
        raise ValueError(
            "stacked_states must have shape "
            f"(batch, {int(periods) * int(state_dim)}), got {stacked.shape}."
        )
    if terminal.shape != (stacked.shape[0], int(state_dim)):
        raise ValueError(
            "terminal_states must have shape "
            f"({stacked.shape[0]}, {int(state_dim)}), got {terminal.shape}."
        )
    path = stacked.reshape((stacked.shape[0], int(periods), int(state_dim)))
    shifted = np.concatenate(
        [path[:, 1:, :], terminal[:, None, :]],
        axis=1,
    )
    return shifted


def _unique_preserve_order(values: Sequence[Any]) -> tuple[Any, ...]:
    out: list[Any] = []
    for value in values:
        if value not in out:
            out.append(value)
    return tuple(out)


def _parse_int_ladder(spec: str, *, base: int, include_zero: bool = False) -> tuple[int, ...]:
    normalized = str(spec).strip().lower()
    if normalized in {"", "auto"}:
        values: list[int] = [int(base)]
        if include_zero:
            values.append(0)
        return tuple(int(x) for x in _unique_preserve_order(values))
    values = [int(part.strip()) for part in str(spec).split(",") if part.strip()]
    if not values:
        raise ValueError("integer ladder must contain at least one value.")
    if include_zero and 0 not in values:
        values.append(0)
    return tuple(int(x) for x in _unique_preserve_order(values))


def _parse_float_ladder(spec: str) -> tuple[float, ...]:
    values = [float(part.strip()) for part in str(spec).split(",") if part.strip()]
    if not values:
        raise ValueError("float ladder must contain at least one value.")
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"float ladder contains non-finite values: {values}.")
    return tuple(float(x) for x in _unique_preserve_order(values))


def _parse_sep_positive_state_indices(
    spec: str | Sequence[str] | None,
    *,
    state_names: Sequence[str],
) -> tuple[int, ...]:
    """Resolve an optional positive-state name list against the parsed model."""

    if spec is None or (isinstance(spec, str) and not spec.strip()):
        return ()
    raw_names = spec.split(",") if isinstance(spec, str) else spec
    normalized_names = [str(name).strip() for name in raw_names if str(name).strip()]
    names = tuple(str(name) for name in _unique_preserve_order(normalized_names))
    if not names:
        return ()
    available = tuple(str(name) for name in state_names)
    unknown = tuple(name for name in names if name not in available)
    if unknown:
        raise ValueError(
            "SEP positive-state names are absent from the parsed model: "
            f"{unknown}. Available names: {available}."
        )
    return tuple(available.index(name) for name in names)


def _validate_batched_sep_continuation_scales(
    spec: str | Sequence[float] | None,
    *,
    target_scale: float,
) -> tuple[float, ...]:
    """Validate an optional strictly increasing homotopy ending at the target."""

    if spec is None or (isinstance(spec, str) and not spec.strip()):
        return ()
    values = _parse_float_ladder(spec) if isinstance(spec, str) else tuple(float(x) for x in spec)
    if not values:
        return ()
    if any((not math.isfinite(value)) or value <= 0.0 for value in values):
        raise ValueError(
            "batched SEP continuation scales must be positive and finite, "
            f"got {values}."
        )
    if any(right <= left for left, right in zip(values, values[1:])):
        raise ValueError(
            "batched SEP continuation scales must be strictly increasing, "
            f"got {values}."
        )
    if not math.isclose(values[-1], float(target_scale), rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError(
            "batched SEP continuation must end at the configured stochastic scale "
            f"{float(target_scale)}, got {values[-1]}."
        )
    if len(values) == 1:
        return ()
    return values


def _hlt_uniform_prior_interval(
    name: str,
    center: float,
    *,
    width_scale: float,
    width_floor: float,
) -> tuple[float, float]:
    """Build a conservative bounded interval around an HLT reference value."""

    if width_scale <= 0.0:
        raise ValueError(f"width_scale must be positive, got {width_scale}.")
    if width_floor <= 0.0:
        raise ValueError(f"width_floor must be positive, got {width_floor}.")
    width = max(abs(float(center)) * float(width_scale), float(width_floor))
    lower = float(center) - width
    upper = float(center) + width
    bounded_unit_parameter = name.startswith(("crho", "cprob", "cind")) or name in {"calfa"}
    if bounded_unit_parameter and center > 0.0:
        lower = max(1.0e-4, lower)
        upper = min(0.9999, upper)
    if center > 0.0 and lower <= 0.0 and name not in {"cry"}:
        lower = max(center * 0.5, np.finfo(float).tiny)
    if not lower < center < upper:
        raise ValueError(
            f"Invalid HLT prior interval for {name}: center={center}, lower={lower}, upper={upper}."
        )
    return lower, upper


def _select_hlt_parameter_subset(
    model: Any,
    case: dict[str, Any],
    spec: str,
) -> tuple[str, ...]:
    """Resolve HLT parameter-set aliases used by GPU estimation profiles."""

    normalized = str(spec).strip()
    if normalized == "payload":
        names = tuple(str(name) for name in case["parameter_subset"])
    elif normalized == "sw07_safe_15":
        names = SW07_SAFE_15_PARAMETERS
    elif normalized == "sw07_safe_27":
        names = SW07_SAFE_27_PARAMETERS
    elif normalized == "all":
        names = model.free_parameter_names
    else:
        try:
            names = tuple(get_parameter_names(normalized))
        except ValueError:
            names = tuple(part.strip() for part in normalized.split(",") if part.strip())
            if not names:
                raise ValueError("hlt_parameter_set must not be empty.")
    unknown = tuple(name for name in names if name not in model.parameter_names)
    if unknown:
        raise ValueError("Unknown HLT parameter names: " + ", ".join(unknown))
    dependent = sorted(set(names).difference(model.free_parameter_names))
    if dependent:
        raise ValueError("HLT parameters must be independently estimated: " + ", ".join(dependent))
    return tuple(names)


def _hlt_uniform_prior_arrays(
    parameter_names: Sequence[str],
    center: Any,
    *,
    width_scale: float,
    width_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    center_array = np.asarray(center, dtype=np.float64).reshape(-1)
    if center_array.shape[0] != len(parameter_names):
        raise ValueError("center length must match parameter_names.")
    lower = np.empty_like(center_array)
    upper = np.empty_like(center_array)
    for idx, name in enumerate(parameter_names):
        lower[idx], upper[idx] = _hlt_uniform_prior_interval(
            str(name),
            float(center_array[idx]),
            width_scale=width_scale,
            width_floor=width_floor,
        )
    return lower, upper


def _split_hmc_chains(values: np.ndarray) -> np.ndarray:
    """Split every chain in half for rank-normalized HMC diagnostics."""

    chain_values = np.asarray(values, dtype=np.float64)
    if chain_values.ndim != 2:
        raise ValueError("HMC diagnostic values must have shape (chains, draws).")
    half = chain_values.shape[1] // 2
    if chain_values.shape[0] < 2:
        raise ValueError("at least two chains are required for HMC diagnostics")
    if half < 2:
        raise ValueError("at least four draws per chain are required for HMC diagnostics")
    return np.concatenate((chain_values[:, :half], chain_values[:, -half:]), axis=0)


def _rank_normalize_hmc(values: np.ndarray) -> np.ndarray:
    ranks = rankdata(np.asarray(values, dtype=np.float64).reshape(-1), method="average")
    probabilities = (ranks - 3.0 / 8.0) / (ranks.size + 1.0 / 4.0)
    return norm.ppf(probabilities).reshape(np.shape(values))


def _tail_indicator_ess(indicator: np.ndarray) -> float:
    """Geyer paired sequence with direct biased autocovariances.

    A split chain that never enters a given tail contributes zero covariance,
    not a 0/0 autocorrelation. Keep it in the between-chain variance.
    """
    x = np.asarray(indicator, dtype=np.float64)
    chains, n = x.shape
    means = x.mean(axis=1)
    within = x.var(axis=1, ddof=1).mean()
    pooled = within * (n - 1) / n + means.var(ddof=1)
    if within <= 0 or not np.isfinite(pooled):
        return math.nan
    spectrum = np.fft.rfft(x - means[:, None], n=2*n, axis=1)
    cov = np.fft.irfft(np.abs(spectrum)**2, n=2*n, axis=1)[:, :n].mean(axis=0) / n
    rho = 1. - (within - cov) / pooled
    rho[0] = 1.
    pairs = rho[:-1:2] + rho[1::2]
    pairs[1:] = np.minimum.accumulate(np.maximum(0., pairs[1:]))
    tau = 2 * pairs.sum() - 1
    return float(chains * n / tau) if tau > 0 else math.nan


def _hmc_chain_diagnostics(
    samples: np.ndarray,
    parameter_names: Sequence[str],
    *,
    elapsed_s: float,
) -> dict[str, Any]:
    """Return rank-normalized split R-hat and bulk/tail ESS diagnostics.

    ``samples`` follows the profiler's native ``(draw, chain, parameter)``
    convention.  The calculation follows Vehtari et al.'s rank-normalized,
    folded split-R-hat construction and reports tail ESS from the 5 and 95
    percent indicator sequences.
    """

    if samples.ndim != 3:
        raise ValueError("samples must have shape (draws, chains, parameters).")
    if samples.shape[-1] != len(parameter_names):
        raise ValueError("parameter_names length must match the sample parameter dimension.")
    if not np.isfinite(samples).all():
        return {
            "status": "invalid",
            "reason": "nonfinite posterior samples",
            "parameters": {},
            "invalid_parameters": list(parameter_names),
            "max_rank_normalized_split_r_hat": None,
            "min_bulk_ess": None,
            "min_tail_ess": None,
            "min_bulk_ess_per_second": None,
            "min_tail_ess_per_second": None,
        }

    try:
        from numpyro.diagnostics import effective_sample_size, gelman_rubin
    except ImportError as exc:
        return {
            "status": "unavailable",
            "reason": f"numpyro diagnostics unavailable: {exc}",
            "parameters": {},
            "invalid_parameters": list(parameter_names),
            "max_rank_normalized_split_r_hat": None,
            "min_bulk_ess": None,
            "min_tail_ess": None,
            "min_bulk_ess_per_second": None,
            "min_tail_ess_per_second": None,
        }

    parameters: dict[str, Any] = {}
    invalid: list[str] = []
    r_hats: list[float] = []
    bulk_esses: list[float] = []
    tail_esses: list[float] = []
    unavailable_reason: str | None = None
    for parameter_index, name in enumerate(parameter_names):
        values = np.asarray(samples[:, :, parameter_index].T, dtype=np.float64)
        try:
            split = _split_hmc_chains(values)
            ranked = _rank_normalize_hmc(split)
            folded = _rank_normalize_hmc(np.abs(split - np.median(split)))
            r_hat = float(np.maximum(
                float(np.asarray(gelman_rubin(ranked))),
                float(np.asarray(gelman_rubin(folded))),
            ))
            bulk_ess = float(np.asarray(effective_sample_size(ranked)))
            q05, q95 = np.quantile(split, (0.05, 0.95))
            tail_ess = float(np.minimum(_tail_indicator_ess(split <= q05),
                                        _tail_indicator_ess(split >= q95)))
        except (FloatingPointError, TypeError, ValueError, ZeroDivisionError) as exc:
            invalid.append(str(name))
            unavailable_reason = unavailable_reason or str(exc)
            continue
        if not all(math.isfinite(value) and value > 0.0 for value in (r_hat, bulk_ess, tail_ess)):
            invalid.append(str(name))
            continue
        flat = values.reshape(-1)
        r_hats.append(r_hat)
        bulk_esses.append(bulk_ess)
        tail_esses.append(tail_ess)
        parameters[str(name)] = {
            "mean": float(np.mean(flat)),
            "std": float(np.std(flat)),
            "q05": float(np.quantile(flat, 0.05)),
            "median": float(np.quantile(flat, 0.50)),
            "q95": float(np.quantile(flat, 0.95)),
            "rank_normalized_split_r_hat": r_hat,
            "bulk_ess": bulk_ess,
            "tail_ess": tail_ess,
            "bulk_ess_per_second": float(bulk_ess / elapsed_s) if elapsed_s > 0 else math.inf,
            "tail_ess_per_second": float(tail_ess / elapsed_s) if elapsed_s > 0 else math.inf,
        }

    complete = not invalid and len(parameters) == len(parameter_names)
    status = "ok" if complete else ("unavailable" if not parameters else "incomplete")
    min_bulk_ess = float(min(bulk_esses)) if bulk_esses else None
    min_tail_ess = float(min(tail_esses)) if tail_esses else None
    return {
        "status": status,
        "reason": None if complete else (unavailable_reason or "invalid or degenerate chains"),
        "parameters": parameters,
        "invalid_parameters": invalid,
        "max_rank_normalized_split_r_hat": float(max(r_hats)) if r_hats else None,
        "min_bulk_ess": min_bulk_ess,
        "min_tail_ess": min_tail_ess,
        "min_bulk_ess_per_second": (
            None
            if min_bulk_ess is None
            else (float(min_bulk_ess / elapsed_s) if elapsed_s > 0 else math.inf)
        ),
        "min_tail_ess_per_second": (
            None
            if min_tail_ess is None
            else (float(min_tail_ess / elapsed_s) if elapsed_s > 0 else math.inf)
        ),
    }


def _summarize_static_hmc_result(
    *,
    result: Any,
    constrained_samples: Any,
    parameter_names: Sequence[str],
    elapsed_s: float,
) -> dict[str, Any]:
    samples = np.asarray(constrained_samples, dtype=np.float64)
    if samples.ndim != 3:
        raise ValueError("constrained_samples must have shape (samples, chains, parameters).")
    if samples.shape[-1] != len(parameter_names):
        raise ValueError("parameter_names length must match the HMC sample parameter dimension.")
    accepted = np.asarray(result.accepted, dtype=bool)
    accept_prob = np.asarray(result.accept_prob, dtype=np.float64)
    flat = samples.reshape((-1, samples.shape[-1]))
    parameter_summary = {
        str(name): {
            "mean": float(np.mean(flat[:, idx])),
            "std": float(np.std(flat[:, idx])),
            "min": float(np.min(flat[:, idx])),
            "max": float(np.max(flat[:, idx])),
        }
        for idx, name in enumerate(parameter_names)
    }
    draws = int(np.prod(samples.shape[:2]))
    diagnostics = _hmc_chain_diagnostics(
        samples,
        parameter_names,
        elapsed_s=float(elapsed_s),
    )
    return {
        "elapsed_s": float(elapsed_s),
        "samples_shape": list(samples.shape),
        "post_warmup_draws": draws,
        "draws_per_second": float(draws / elapsed_s) if elapsed_s > 0 else math.inf,
        "accepted_share": float(np.mean(accepted)) if accepted.size else None,
        "accept_prob_mean": float(np.mean(accept_prob)) if accept_prob.size else None,
        "accept_prob_min": float(np.min(accept_prob)) if accept_prob.size else None,
        "accept_prob_max": float(np.max(accept_prob)) if accept_prob.size else None,
        "final_step_size": _finite_float_or_none(np.asarray(result.step_size, dtype=np.float64)),
        "final_log_prob_mean": _finite_float_or_none(np.mean(np.asarray(result.final_log_prob, dtype=np.float64))),
        "samples_finite": bool(np.isfinite(samples).all()),
        "parameter_summary": parameter_summary,
        "diagnostics": diagnostics,
        "max_rank_normalized_split_r_hat": diagnostics["max_rank_normalized_split_r_hat"],
        "min_bulk_ess": diagnostics["min_bulk_ess"],
        "min_tail_ess": diagnostics["min_tail_ess"],
        "min_bulk_ess_per_second": diagnostics["min_bulk_ess_per_second"],
        "min_tail_ess_per_second": diagnostics["min_tail_ess_per_second"],
    }


def _summarize_constrained_hmc_samples(
    *,
    constrained_samples: Any,
    parameter_names: Sequence[str],
    elapsed_s: float,
    accepted_share: float | None,
    accept_prob_mean: float | None,
    accept_prob_min: float | None,
    accept_prob_max: float | None,
    final_step_size: float | None,
    final_log_prob_mean: float | None,
) -> dict[str, Any]:
    samples = np.asarray(constrained_samples, dtype=np.float64)
    if samples.ndim != 3:
        raise ValueError("constrained_samples must have shape (samples, chains, parameters).")
    if samples.shape[-1] != len(parameter_names):
        raise ValueError("parameter_names length must match the HMC sample parameter dimension.")
    flat = samples.reshape((-1, samples.shape[-1]))
    parameter_summary = {
        str(name): {
            "mean": float(np.mean(flat[:, idx])),
            "std": float(np.std(flat[:, idx])),
            "min": float(np.min(flat[:, idx])),
            "max": float(np.max(flat[:, idx])),
        }
        for idx, name in enumerate(parameter_names)
    }
    draws = int(np.prod(samples.shape[:2]))
    diagnostics = _hmc_chain_diagnostics(
        samples,
        parameter_names,
        elapsed_s=float(elapsed_s),
    )
    return {
        "elapsed_s": float(elapsed_s),
        "samples_shape": list(samples.shape),
        "post_warmup_draws": draws,
        "draws_per_second": float(draws / elapsed_s) if elapsed_s > 0 else math.inf,
        "accepted_share": accepted_share,
        "accept_prob_mean": accept_prob_mean,
        "accept_prob_min": accept_prob_min,
        "accept_prob_max": accept_prob_max,
        "final_step_size": final_step_size,
        "final_log_prob_mean": final_log_prob_mean,
        "samples_finite": bool(np.isfinite(samples).all()),
        "parameter_summary": parameter_summary,
        "diagnostics": diagnostics,
        "max_rank_normalized_split_r_hat": diagnostics["max_rank_normalized_split_r_hat"],
        "min_bulk_ess": diagnostics["min_bulk_ess"],
        "min_tail_ess": diagnostics["min_tail_ess"],
        "min_bulk_ess_per_second": diagnostics["min_bulk_ess_per_second"],
        "min_tail_ess_per_second": diagnostics["min_tail_ess_per_second"],
    }


def _hmc_retry_run_key(seed: int, attempt: int | None) -> Any:
    """Return disjoint deterministic keys for tuning attempts and retained draws.

    Retry attempts are pilot runs whose draws are discarded. The retained run
    uses a separate key so selecting a step size from pilot acceptance cannot
    condition the exported posterior draws on those same draws.
    """

    tuning_root, retained_key = jax.random.split(jax.random.PRNGKey(int(seed)))
    if attempt is None:
        return retained_key
    return jax.random.fold_in(tuning_root, int(attempt))


def run_static_hmc_on_bounded_surrogate_log_density(
    *,
    log_density_fn: Any,
    proposal_log_density_fn: Any | None = None,
    center: Any,
    parameter_names: Sequence[str],
    lower: Any,
    upper: Any,
    chains: int,
    warmup: int,
    samples: int,
    leapfrog_steps: int,
    step_size: float,
    target_accept_prob: float,
    adapt_step_size: bool,
    initial_jitter: float,
    seed: int,
    min_accepted_share: float = 0.0,
    max_accepted_share: float | None = None,
    max_retries: int = 0,
    retry_step_size_factor: float = 0.25,
    retry_step_size_growth_factor: float = 2.0,
    draws_output: str | Path | None = None,
    draws_metadata: Mapping[str, Any] | None = None,
    return_constrained_samples: bool = False,
) -> dict[str, Any]:
    """Run vectorized static HMC over a bounded surrogate log likelihood."""

    if chains < 1:
        raise ValueError(f"chains must be positive, got {chains}.")
    if warmup < 0:
        raise ValueError(f"warmup must be nonnegative, got {warmup}.")
    if samples < 1:
        raise ValueError(f"samples must be positive, got {samples}.")
    if leapfrog_steps < 1:
        raise ValueError(f"leapfrog_steps must be positive, got {leapfrog_steps}.")
    if step_size <= 0.0:
        raise ValueError(f"step_size must be positive, got {step_size}.")
    min_accept = float(min_accepted_share)
    if not 0.0 <= min_accept <= 1.0:
        raise ValueError(f"min_accepted_share must be in [0, 1], got {min_accepted_share}.")
    max_accept = None if max_accepted_share is None else float(max_accepted_share)
    if max_accept is not None and not 0.0 <= max_accept <= 1.0:
        raise ValueError(f"max_accepted_share must be in [0, 1], got {max_accepted_share}.")
    if max_accept is not None and max_accept < min_accept:
        raise ValueError("max_accepted_share must be greater than or equal to min_accepted_share.")
    retries = int(max_retries)
    if retries < 0:
        raise ValueError(f"max_retries must be nonnegative, got {max_retries}.")
    retry_factor = float(retry_step_size_factor)
    if not 0.0 < retry_factor < 1.0:
        raise ValueError(f"retry_step_size_factor must be in (0, 1), got {retry_step_size_factor}.")
    growth_factor = float(retry_step_size_growth_factor)
    if growth_factor <= 1.0:
        raise ValueError(
            "retry_step_size_growth_factor must be greater than 1, "
            f"got {retry_step_size_growth_factor}."
        )
    center_jax = jnp.asarray(center, dtype=jnp.float64)
    lower_jax = jnp.asarray(lower, dtype=jnp.float64)
    upper_jax = jnp.asarray(upper, dtype=jnp.float64)
    if center_jax.ndim != 1:
        raise ValueError("center must be a one-dimensional parameter vector.")
    if lower_jax.shape != center_jax.shape or upper_jax.shape != center_jax.shape:
        raise ValueError("lower, upper, and center must have the same shape.")
    if center_jax.shape[0] != len(parameter_names):
        raise ValueError("parameter_names length must match center length.")
    prior_log_const = -jnp.sum(jnp.log(upper_jax - lower_jax))

    def log_posterior_unconstrained(unconstrained: jax.Array) -> jax.Array:
        theta_local = unconstrained_to_bounded(unconstrained, lower_jax, upper_jax)
        return (
            log_density_fn(theta_local)
            + prior_log_const
            + bounded_log_abs_det_jacobian(unconstrained, lower_jax, upper_jax)
        )

    def proposal_log_posterior_unconstrained(unconstrained: jax.Array) -> jax.Array:
        theta_local = unconstrained_to_bounded(unconstrained, lower_jax, upper_jax)
        assert proposal_log_density_fn is not None
        return (
            proposal_log_density_fn(theta_local)
            + prior_log_const
            + bounded_log_abs_det_jacobian(unconstrained, lower_jax, upper_jax)
        )

    initial_center = bounded_to_unconstrained(center_jax, lower_jax, upper_jax)
    if proposal_log_density_fn is None:
        compiled_sampler = jax.jit(
            lambda run_key, position, attempt_step_size: static_hmc_sample(
                log_posterior_unconstrained,
                position,
                run_key,
                num_warmup=int(warmup),
                num_samples=int(samples),
                step_size=attempt_step_size,
                num_leapfrog_steps=int(leapfrog_steps),
                target_accept_prob=float(target_accept_prob),
                adapt_step_size=bool(adapt_step_size),
            )
        )
        sampler_kind = "fixed_rom_surrogate_static_hmc"
    else:
        compiled_sampler = jax.jit(
            lambda run_key, position, attempt_step_size: surrogate_trajectory_hmc_sample(
                log_posterior_unconstrained,
                proposal_log_posterior_unconstrained,
                position,
                run_key,
                num_warmup=int(warmup),
                num_samples=int(samples),
                step_size=attempt_step_size,
                num_leapfrog_steps=int(leapfrog_steps),
                target_accept_prob=float(target_accept_prob),
                adapt_step_size=bool(adapt_step_size),
            )
        )
        sampler_kind = "exact_corrected_surrogate_trajectory_hmc"

    def run_once(run_key: Any, attempt_step_size: float) -> dict[str, Any]:
        init_key, sample_key = jax.random.split(run_key)
        initial_position = initial_center[None, :] + float(initial_jitter) * jax.random.normal(
            init_key,
            shape=(int(chains), int(center_jax.shape[0])),
            dtype=center_jax.dtype,
        )
        step_size_array = jnp.asarray(attempt_step_size, dtype=center_jax.dtype)
        started = time.perf_counter()
        result = compiled_sampler(sample_key, initial_position, step_size_array)
        _block_until_ready_tree(result)
        elapsed = time.perf_counter() - started
        constrained_samples = unconstrained_to_bounded(result.samples, lower_jax, upper_jax)
        _block_until_ready_tree(constrained_samples)
        summary_once = _summarize_static_hmc_result(
            result=result,
            constrained_samples=constrained_samples,
            parameter_names=parameter_names,
            elapsed_s=elapsed,
        )
        summary_once["_raw_result"] = result
        summary_once["_constrained_samples"] = constrained_samples
        return summary_once

    requested_step_size = float(step_size)
    attempt_summaries: list[dict[str, Any]] = []
    selected_attempt = 0
    selected_summary: dict[str, Any] | None = None
    attempt_step_size = requested_step_size
    for attempt in range(retries + 1):
        attempt_summary = run_once(
            _hmc_retry_run_key(int(seed), attempt),
            attempt_step_size,
        )
        attempt_summary["attempt"] = int(attempt)
        attempt_summary["attempt_step_size"] = float(attempt_step_size)
        attempt_summaries.append(attempt_summary)
        selected_attempt = attempt
        selected_summary = attempt_summary
        accepted_share = attempt_summary.get("accepted_share")
        if accepted_share is None:
            break
        accepted_float = float(accepted_share)
        if accepted_float < min_accept and attempt < retries:
            attempt_summary["retry_reason"] = "low_acceptance"
            attempt_step_size *= retry_factor
            continue
        if max_accept is not None and accepted_float > max_accept and attempt < retries:
            attempt_summary["retry_reason"] = "high_acceptance"
            attempt_step_size *= growth_factor
            continue
        break

    assert selected_summary is not None
    # Retry attempts are tuning pilots. If a retry policy is configured, run a
    # fresh, independently keyed chain after choosing the initial step size.
    # Otherwise selecting on pilot acceptance would condition the retained path
    # on that path's own post-warmup outcomes.
    uses_independent_retained_run = retries > 0
    retained_summary = (
        run_once(
            _hmc_retry_run_key(int(seed), None),
            float(selected_summary["attempt_step_size"]),
        )
        if uses_independent_retained_run
        else selected_summary
    )
    selected_constrained_samples = retained_summary.get("_constrained_samples")
    summary = dict(retained_summary)
    summary.pop("_raw_result", None)
    summary.pop("_constrained_samples", None)
    selected_step_size = float(selected_summary["attempt_step_size"])
    sampling_elapsed_s = float(summary["elapsed_s"])
    tuning_elapsed_s = (
        float(sum(float(item["elapsed_s"]) for item in attempt_summaries))
        if uses_independent_retained_run
        else 0.0
    )
    total_elapsed_s = sampling_elapsed_s + tuning_elapsed_s
    summary["sampling_elapsed_s"] = sampling_elapsed_s
    summary["tuning_elapsed_s"] = tuning_elapsed_s
    summary["elapsed_s"] = total_elapsed_s
    summary["draws_per_second"] = float(summary["post_warmup_draws"] / total_elapsed_s)
    if selected_constrained_samples is not None:
        retained_diagnostics = _hmc_chain_diagnostics(
            np.asarray(selected_constrained_samples, dtype=np.float64),
            parameter_names,
            elapsed_s=total_elapsed_s,
        )
        summary["diagnostics"] = retained_diagnostics
        for key in (
            "max_rank_normalized_split_r_hat",
            "min_bulk_ess",
            "min_tail_ess",
            "min_bulk_ess_per_second",
            "min_tail_ess_per_second",
        ):
            summary[key] = retained_diagnostics[key]
    summary.update(
        {
            "status": "ok",
            "kind": sampler_kind,
            "parameter_names": [str(name) for name in parameter_names],
            "prior_lower": np.asarray(lower_jax, dtype=np.float64).tolist(),
            "prior_upper": np.asarray(upper_jax, dtype=np.float64).tolist(),
            "chains": int(chains),
            "warmup": int(warmup),
            "samples": int(samples),
            "leapfrog_steps": int(leapfrog_steps),
            "initial_step_size": selected_step_size,
            "requested_initial_step_size": requested_step_size,
            "target_accept_prob": float(target_accept_prob),
            "adapt_step_size": bool(adapt_step_size),
            "initial_jitter": float(initial_jitter),
            "seed": int(seed),
            "retry_attempt": int(selected_attempt),
            "retry_count": int(selected_attempt),
            "retry_max_retries": retries,
            "retry_step_size_factor": retry_factor,
            "retry_step_size_growth_factor": growth_factor,
            "retry_min_accepted_share": min_accept,
            "retry_max_accepted_share": max_accept,
            "retained_run_independent_of_tuning": uses_independent_retained_run,
            "tuning_run_count": len(attempt_summaries) if uses_independent_retained_run else 0,
            "sampler_run_count": (
                len(attempt_summaries) + 1 if uses_independent_retained_run else 1
            ),
            "retry_history": [
                {
                    "attempt": int(item["attempt"]),
                    "attempt_step_size": float(item["attempt_step_size"]),
                    "retry_reason": item.get("retry_reason"),
                    "elapsed_s": float(item["elapsed_s"]),
                    "accepted_share": item.get("accepted_share"),
                    "accept_prob_mean": item.get("accept_prob_mean"),
                    "draws_per_second": item.get("draws_per_second"),
                    "final_step_size": item.get("final_step_size"),
                }
                for item in attempt_summaries
            ],
            "backend": jax.default_backend(),
            "proposal_log_density": (
                "target" if proposal_log_density_fn is None else "separate_surrogate"
            ),
            "target_gradient_evaluated": proposal_log_density_fn is None,
            "target_evaluations_per_transition": (
                None if proposal_log_density_fn is None else 1
            ),
            "target_evaluations": (
                None
                if proposal_log_density_fn is None
                else int(chains)
                * (1 + int(warmup) + int(samples))
                * (len(attempt_summaries) + 1 if uses_independent_retained_run else 1)
            ),
            "retained_target_evaluations": (
                None
                if proposal_log_density_fn is None
                else int(chains) * (1 + int(warmup) + int(samples))
            ),
            "caveat": (
                "Leapfrog uses a separate surrogate density, while every proposal is accepted or "
                "rejected with the exact target Hamiltonian. This preserves the target posterior "
                "without differentiating the target."
                if proposal_log_density_fn is not None
                else (
                    "Samples the trained-surrogate inversion likelihood with fixed reference steady "
                    "state and fixed first-order ROM matrices. This is not yet a parameter-specific "
                    "full HLT steady-state/ROM recomputation inside the HMC transition."
                )
            ),
        }
    )
    if draws_output is not None:
        if selected_constrained_samples is None:
            raise RuntimeError("selected HMC attempt did not retain constrained samples for export.")
        draw_metadata = {
            "source": "profile_surrogate_pipeline_gpu.py",
            "kind": sampler_kind,
            "chains": int(chains),
            "warmup": int(warmup),
            "samples": int(samples),
            "leapfrog_steps": int(leapfrog_steps),
            "step_size": selected_step_size,
            "retry_attempt": int(selected_attempt),
            **dict(draws_metadata or {}),
        }
        summary["posterior_draws"] = save_posterior_draws_npz(
            draws_output,
            selected_constrained_samples,
            parameter_names,
            metadata=draw_metadata,
        )
    if return_constrained_samples:
        if selected_constrained_samples is None:
            raise RuntimeError("selected HMC attempt did not retain constrained samples.")
        summary["_constrained_samples"] = selected_constrained_samples
    return summary


def run_chain_batched_static_hmc_on_bounded_surrogate_log_density(
    *,
    log_density_fn: Any,
    proposal_log_density_fn: Any | None = None,
    center: Any,
    parameter_names: Sequence[str],
    lower: Any,
    upper: Any,
    chains: int,
    chain_batch_size: int,
    warmup: int,
    samples: int,
    leapfrog_steps: int,
    step_size: float,
    target_accept_prob: float,
    adapt_step_size: bool,
    initial_jitter: float,
    seed: int,
    min_accepted_share: float = 0.0,
    max_accepted_share: float | None = None,
    max_retries: int = 0,
    retry_step_size_factor: float = 0.25,
    retry_step_size_growth_factor: float = 2.0,
    draws_output: str | Path | None = None,
    draws_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run static HMC in smaller chain batches and concatenate post-warmup draws.

    This keeps the JAX compile shape bounded by ``chain_batch_size``. It is
    intended for GPU runs where a monolithic ``chains`` graph would trigger XLA
    rematerialization or OOM, while preserving the canonical posterior draw
    layout ``(samples, chains, parameters)`` for downstream diagnostics.
    """

    total_chains = int(chains)
    batch_size = int(chain_batch_size)
    if total_chains < 1:
        raise ValueError(f"chains must be positive, got {chains}.")
    if batch_size < 1:
        raise ValueError(f"chain_batch_size must be positive, got {chain_batch_size}.")
    if batch_size >= total_chains:
        return run_static_hmc_on_bounded_surrogate_log_density(
            log_density_fn=log_density_fn,
            proposal_log_density_fn=proposal_log_density_fn,
            center=center,
            parameter_names=parameter_names,
            lower=lower,
            upper=upper,
            chains=total_chains,
            warmup=warmup,
            samples=samples,
            leapfrog_steps=leapfrog_steps,
            step_size=step_size,
            target_accept_prob=target_accept_prob,
            adapt_step_size=adapt_step_size,
            initial_jitter=initial_jitter,
            seed=seed,
            min_accepted_share=min_accepted_share,
            max_accepted_share=max_accepted_share,
            max_retries=max_retries,
            retry_step_size_factor=retry_step_size_factor,
            retry_step_size_growth_factor=retry_step_size_growth_factor,
            draws_output=draws_output,
            draws_metadata={
                "chain_batched": False,
                "requested_chain_batch_size": batch_size,
                **dict(draws_metadata or {}),
            },
        )

    min_accept = float(min_accepted_share)
    if not 0.0 <= min_accept <= 1.0:
        raise ValueError(f"min_accepted_share must be in [0, 1], got {min_accepted_share}.")
    max_accept = None if max_accepted_share is None else float(max_accepted_share)
    if max_accept is not None and not 0.0 <= max_accept <= 1.0:
        raise ValueError(f"max_accepted_share must be in [0, 1], got {max_accepted_share}.")
    if max_accept is not None and max_accept < min_accept:
        raise ValueError("max_accepted_share must be greater than or equal to min_accepted_share.")
    retries = int(max_retries)
    if retries < 0:
        raise ValueError(f"max_retries must be nonnegative, got {max_retries}.")
    retry_factor = float(retry_step_size_factor)
    if not 0.0 < retry_factor < 1.0:
        raise ValueError(f"retry_step_size_factor must be in (0, 1), got {retry_step_size_factor}.")
    growth_factor = float(retry_step_size_growth_factor)
    if growth_factor <= 1.0:
        raise ValueError(
            "retry_step_size_growth_factor must be greater than 1, "
            f"got {retry_step_size_growth_factor}."
        )
    if warmup < 0:
        raise ValueError(f"warmup must be nonnegative, got {warmup}.")
    if samples < 1:
        raise ValueError(f"samples must be positive, got {samples}.")
    if leapfrog_steps < 1:
        raise ValueError(f"leapfrog_steps must be positive, got {leapfrog_steps}.")
    if step_size <= 0.0:
        raise ValueError(f"step_size must be positive, got {step_size}.")

    center_jax = jnp.asarray(center, dtype=jnp.float64)
    lower_jax = jnp.asarray(lower, dtype=jnp.float64)
    upper_jax = jnp.asarray(upper, dtype=jnp.float64)
    if center_jax.ndim != 1:
        raise ValueError("center must be a one-dimensional parameter vector.")
    if lower_jax.shape != center_jax.shape or upper_jax.shape != center_jax.shape:
        raise ValueError("lower, upper, and center must have the same shape.")
    if center_jax.shape[0] != len(parameter_names):
        raise ValueError("parameter_names length must match center length.")
    prior_log_const = -jnp.sum(jnp.log(upper_jax - lower_jax))
    initial_center = bounded_to_unconstrained(center_jax, lower_jax, upper_jax)

    def log_posterior_unconstrained(unconstrained: jax.Array) -> jax.Array:
        theta_local = unconstrained_to_bounded(unconstrained, lower_jax, upper_jax)
        return (
            log_density_fn(theta_local)
            + prior_log_const
            + bounded_log_abs_det_jacobian(unconstrained, lower_jax, upper_jax)
        )

    def proposal_log_posterior_unconstrained(unconstrained: jax.Array) -> jax.Array:
        theta_local = unconstrained_to_bounded(unconstrained, lower_jax, upper_jax)
        assert proposal_log_density_fn is not None
        return (
            proposal_log_density_fn(theta_local)
            + prior_log_const
            + bounded_log_abs_det_jacobian(unconstrained, lower_jax, upper_jax)
        )

    sampler_cache: dict[int, Any] = {}

    def compiled_sampler_for(batch_chains: int) -> Any:
        batch_chains = int(batch_chains)
        if batch_chains not in sampler_cache:
            if proposal_log_density_fn is None:
                sampler_cache[batch_chains] = jax.jit(
                    lambda run_key, position, attempt_step_size: static_hmc_sample(
                        log_posterior_unconstrained,
                        position,
                        run_key,
                        num_warmup=int(warmup),
                        num_samples=int(samples),
                        step_size=attempt_step_size,
                        num_leapfrog_steps=int(leapfrog_steps),
                        target_accept_prob=float(target_accept_prob),
                        adapt_step_size=bool(adapt_step_size),
                    )
                )
            else:
                sampler_cache[batch_chains] = jax.jit(
                    lambda run_key, position, attempt_step_size: (
                        surrogate_trajectory_hmc_sample(
                            log_posterior_unconstrained,
                            proposal_log_posterior_unconstrained,
                            position,
                            run_key,
                            num_warmup=int(warmup),
                            num_samples=int(samples),
                            step_size=attempt_step_size,
                            num_leapfrog_steps=int(leapfrog_steps),
                            target_accept_prob=float(target_accept_prob),
                            adapt_step_size=bool(adapt_step_size),
                        )
                    )
                )
        return sampler_cache[batch_chains]

    sampler_kind = (
        "fixed_rom_surrogate_static_hmc_chain_batched"
        if proposal_log_density_fn is None
        else "exact_corrected_surrogate_trajectory_hmc_chain_batched"
    )

    def run_batch_attempt(
        *,
        run_key: Any,
        batch_chains: int,
        attempt_step_size: float,
    ) -> dict[str, Any]:
        init_key, sample_key = jax.random.split(run_key)
        initial_position = initial_center[None, :] + float(initial_jitter) * jax.random.normal(
            init_key,
            shape=(int(batch_chains), int(center_jax.shape[0])),
            dtype=center_jax.dtype,
        )
        sampler = compiled_sampler_for(int(batch_chains))
        step_size_array = jnp.asarray(attempt_step_size, dtype=center_jax.dtype)
        started = time.perf_counter()
        result = sampler(sample_key, initial_position, step_size_array)
        _block_until_ready_tree(result)
        elapsed = time.perf_counter() - started
        constrained_samples = unconstrained_to_bounded(result.samples, lower_jax, upper_jax)
        _block_until_ready_tree(constrained_samples)
        summary_once = _summarize_static_hmc_result(
            result=result,
            constrained_samples=constrained_samples,
            parameter_names=parameter_names,
            elapsed_s=elapsed,
        )
        summary_once["_constrained_samples"] = constrained_samples
        return summary_once

    started = time.perf_counter()
    batch_summaries: list[dict[str, Any]] = []
    constrained_batches: list[np.ndarray] = []
    chain_start = 0
    batch_index = 0
    while chain_start < total_chains:
        current_chains = min(batch_size, total_chains - chain_start)
        batch_seed = int(seed) + 1_000_003 * batch_index
        _progress(
            "starting surrogate HMC chain batch "
            f"{batch_index + 1}/{math.ceil(total_chains / batch_size)} "
            f"chain_start={chain_start} chains={current_chains}"
        )
        attempt_summaries: list[dict[str, Any]] = []
        selected_attempt = 0
        selected_batch_result: dict[str, Any] | None = None
        attempt_step_size = float(step_size)
        for attempt in range(retries + 1):
            attempt_summary = run_batch_attempt(
                run_key=_hmc_retry_run_key(batch_seed, attempt),
                batch_chains=current_chains,
                attempt_step_size=attempt_step_size,
            )
            attempt_summary["attempt"] = int(attempt)
            attempt_summary["attempt_step_size"] = float(attempt_step_size)
            attempt_summaries.append(attempt_summary)
            selected_attempt = attempt
            selected_batch_result = attempt_summary
            accepted_share = attempt_summary.get("accepted_share")
            if accepted_share is None:
                break
            accepted_float = float(accepted_share)
            if accepted_float < min_accept and attempt < retries:
                attempt_summary["retry_reason"] = "low_acceptance"
                attempt_step_size *= retry_factor
                continue
            if max_accept is not None and accepted_float > max_accept and attempt < retries:
                attempt_summary["retry_reason"] = "high_acceptance"
                attempt_step_size *= growth_factor
                continue
            break

        assert selected_batch_result is not None
        uses_independent_retained_run = retries > 0
        retained_batch_result = (
            run_batch_attempt(
                run_key=_hmc_retry_run_key(batch_seed, None),
                batch_chains=current_chains,
                attempt_step_size=float(selected_batch_result["attempt_step_size"]),
            )
            if uses_independent_retained_run
            else selected_batch_result
        )
        constrained = np.asarray(
            retained_batch_result.pop("_constrained_samples"),
            dtype=np.float64,
        )
        constrained_batches.append(constrained)
        sampling_elapsed_s = float(retained_batch_result["elapsed_s"])
        tuning_elapsed_s = (
            float(sum(float(item["elapsed_s"]) for item in attempt_summaries))
            if uses_independent_retained_run
            else 0.0
        )
        total_batch_elapsed_s = sampling_elapsed_s + tuning_elapsed_s
        retained_batch_result["sampling_elapsed_s"] = sampling_elapsed_s
        retained_batch_result["tuning_elapsed_s"] = tuning_elapsed_s
        retained_batch_result["elapsed_s"] = total_batch_elapsed_s
        retained_batch_result["draws_per_second"] = float(
            retained_batch_result["post_warmup_draws"] / total_batch_elapsed_s
        )
        retained_batch_result.update(
            {
                "status": "ok",
                "kind": sampler_kind,
                "initial_step_size": float(selected_batch_result["attempt_step_size"]),
                "requested_initial_step_size": float(step_size),
                "target_accept_prob": float(target_accept_prob),
                "adapt_step_size": bool(adapt_step_size),
                "initial_jitter": float(initial_jitter),
                "retry_attempt": int(selected_attempt),
                "retry_count": int(selected_attempt),
                "retry_max_retries": retries,
                "retry_step_size_factor": retry_factor,
                "retry_step_size_growth_factor": growth_factor,
                "retry_min_accepted_share": min_accept,
                "retry_max_accepted_share": max_accept,
                "retained_run_independent_of_tuning": uses_independent_retained_run,
                "tuning_run_count": (
                    len(attempt_summaries) if uses_independent_retained_run else 0
                ),
                "sampler_run_count": (
                    len(attempt_summaries) + 1 if uses_independent_retained_run else 1
                ),
                "retry_history": [
                    {
                        "attempt": int(item["attempt"]),
                        "attempt_step_size": float(item["attempt_step_size"]),
                        "retry_reason": item.get("retry_reason"),
                        "elapsed_s": float(item["elapsed_s"]),
                        "accepted_share": item.get("accepted_share"),
                        "accept_prob_mean": item.get("accept_prob_mean"),
                        "draws_per_second": item.get("draws_per_second"),
                        "final_step_size": item.get("final_step_size"),
                    }
                    for item in attempt_summaries
                ],
            }
        )
        compact = {
            key: value
            for key, value in retained_batch_result.items()
            if key
            not in {
                "parameter_summary",
                "prior_lower",
                "prior_upper",
                "retry_history",
            }
        }
        compact.update(
            {
                "batch_index": int(batch_index),
                "chain_start": int(chain_start),
                "chains": int(current_chains),
                "seed": int(batch_seed),
            }
        )
        batch_summaries.append(compact)
        _progress(
            "finished surrogate HMC chain batch "
            f"{batch_index + 1}/{math.ceil(total_chains / batch_size)} "
            f"elapsed={compact.get('elapsed_s')}s "
            f"accepted_share={compact.get('accepted_share')}"
        )
        chain_start += current_chains
        batch_index += 1

    combined_samples = np.concatenate(constrained_batches, axis=1)
    total_elapsed = time.perf_counter() - started
    draw_counts = np.asarray(
        [int(item.get("post_warmup_draws", 0) or 0) for item in batch_summaries],
        dtype=np.float64,
    )
    total_draw_weight = float(np.sum(draw_counts))

    def weighted_mean(key: str) -> float | None:
        values = np.asarray(
            [
                np.nan if item.get(key) is None else float(item[key])
                for item in batch_summaries
            ],
            dtype=np.float64,
        )
        valid = np.isfinite(values) & (draw_counts > 0.0)
        if not np.any(valid):
            return None
        return float(np.sum(values[valid] * draw_counts[valid]) / np.sum(draw_counts[valid]))

    def finite_min(key: str) -> float | None:
        values = np.asarray(
            [
                np.nan if item.get(key) is None else float(item[key])
                for item in batch_summaries
            ],
            dtype=np.float64,
        )
        values = values[np.isfinite(values)]
        return None if values.size == 0 else float(np.min(values))

    def finite_max(key: str) -> float | None:
        values = np.asarray(
            [
                np.nan if item.get(key) is None else float(item[key])
                for item in batch_summaries
            ],
            dtype=np.float64,
        )
        values = values[np.isfinite(values)]
        return None if values.size == 0 else float(np.max(values))

    summary = _summarize_constrained_hmc_samples(
        constrained_samples=combined_samples,
        parameter_names=parameter_names,
        elapsed_s=total_elapsed,
        accepted_share=weighted_mean("accepted_share"),
        accept_prob_mean=weighted_mean("accept_prob_mean"),
        accept_prob_min=finite_min("accept_prob_min"),
        accept_prob_max=finite_max("accept_prob_max"),
        final_step_size=weighted_mean("final_step_size"),
        final_log_prob_mean=weighted_mean("final_log_prob_mean"),
    )
    summary.update(
        {
            "status": "ok",
            "kind": sampler_kind,
            "parameter_names": [str(name) for name in parameter_names],
            "prior_lower": np.asarray(lower, dtype=np.float64).tolist(),
            "prior_upper": np.asarray(upper, dtype=np.float64).tolist(),
            "chains": total_chains,
            "chain_batch_size": batch_size,
            "chain_batch_count": len(batch_summaries),
            "chain_batched": True,
            "compiled_chain_batch_sizes": [int(size) for size in sorted(sampler_cache)],
            "compile_reuse": True,
            "sampling_elapsed_s": float(
                sum(float(item.get("sampling_elapsed_s", item["elapsed_s"])) for item in batch_summaries)
            ),
            "tuning_elapsed_s": float(
                sum(float(item.get("tuning_elapsed_s", 0.0)) for item in batch_summaries)
            ),
            "proposal_log_density": (
                "target" if proposal_log_density_fn is None else "separate_surrogate"
            ),
            "target_gradient_evaluated": proposal_log_density_fn is None,
            "target_evaluations_per_transition": (
                None if proposal_log_density_fn is None else 1
            ),
            "target_evaluations": (
                None
                if proposal_log_density_fn is None
                else sum(
                    int(item["chains"])
                    * (1 + int(warmup) + int(samples))
                    * int(item.get("sampler_run_count", 1))
                    for item in batch_summaries
                )
            ),
            "retained_target_evaluations": (
                None
                if proposal_log_density_fn is None
                else total_chains * (1 + int(warmup) + int(samples))
            ),
            "warmup": int(warmup),
            "samples": int(samples),
            "leapfrog_steps": int(leapfrog_steps),
            "initial_step_size": weighted_mean("initial_step_size"),
            "requested_initial_step_size": float(step_size),
            "target_accept_prob": float(target_accept_prob),
            "adapt_step_size": bool(adapt_step_size),
            "initial_jitter": float(initial_jitter),
            "seed": int(seed),
            "retry_attempt": int(max((item.get("retry_attempt", 0) or 0) for item in batch_summaries)),
            "retry_count": int(sum((item.get("retry_count", 0) or 0) for item in batch_summaries)),
            "retry_count_max": int(max((item.get("retry_count", 0) or 0) for item in batch_summaries)),
            "retry_max_retries": int(max_retries),
            "retry_step_size_factor": float(retry_step_size_factor),
            "retry_step_size_growth_factor": float(retry_step_size_growth_factor),
            "retry_min_accepted_share": float(min_accepted_share),
            "retry_max_accepted_share": None if max_accepted_share is None else float(max_accepted_share),
            "retained_run_independent_of_tuning": bool(
                all(
                    bool(item.get("retained_run_independent_of_tuning", False))
                    for item in batch_summaries
                )
            ),
            "tuning_run_count": int(
                sum(int(item.get("tuning_run_count", 0)) for item in batch_summaries)
            ),
            "sampler_run_count": int(
                sum(int(item.get("sampler_run_count", 1)) for item in batch_summaries)
            ),
            "batch_summaries": batch_summaries,
            "backend": jax.default_backend(),
            "caveat": (
                "Samples the trained-surrogate inversion likelihood in sequential chain batches. "
                "This avoids compiling all chains into one XLA graph; batches are independent "
                "HMC chains with distinct PRNG seeds."
            ),
        }
    )
    if total_draw_weight <= 0.0:
        raise RuntimeError("chain-batched HMC produced no post-warmup draws.")
    if draws_output is not None:
        draw_metadata = {
            "source": "profile_surrogate_pipeline_gpu.py",
            "kind": sampler_kind,
            "chains": total_chains,
            "chain_batch_size": batch_size,
            "chain_batch_count": len(batch_summaries),
            "warmup": int(warmup),
            "samples": int(samples),
            "leapfrog_steps": int(leapfrog_steps),
            "step_size": float(step_size),
            "chain_batched": True,
            **dict(draws_metadata or {}),
        }
        summary["posterior_draws"] = save_posterior_draws_npz(
            draws_output,
            combined_samples,
            parameter_names,
            metadata=draw_metadata,
        )
    return summary


def _run_text(cmd: Sequence[str], *, check: bool = False) -> str:
    try:
        proc = subprocess.run(
            list(map(str, cmd)),
            check=check,
            text=True,
            capture_output=True,
        )
    except FileNotFoundError:
        return ""
    return (proc.stdout or "") + (proc.stderr or "")


def environment_report() -> dict[str, Any]:
    smi_text = _run_text(["nvidia-smi"], check=False)
    return {
        "python": sys.version,
        "jax": jax.__version__,
        "jax_enable_x64": bool(jax.config.read("jax_enable_x64")),
        "jax_default_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "xla_preallocate": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
        "xla_mem_fraction": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
        "nvidia_smi": smi_text[-6000:] if smi_text else None,
    }


def estimate_dataset_memory_bytes(
    *,
    shape: SyntheticHLTShape,
    samples: int,
    dtype: np.dtype | type[np.floating[Any]] = np.float64,
) -> dict[str, int]:
    dtype_np = np.dtype(dtype)
    x_bytes = shape.input_dim * int(samples) * dtype_np.itemsize
    y_bytes = shape.output_dim * int(samples) * dtype_np.itemsize
    theta_ids_bytes = int(samples) * np.dtype(np.int64).itemsize
    return {
        "X": x_bytes,
        "Y": y_bytes,
        "Y_rom": y_bytes,
        "theta_ids": theta_ids_bytes,
        "total_core_arrays": x_bytes + 2 * y_bytes + theta_ids_bytes,
    }


def _stable_transition_matrix(rng: np.random.Generator, dim: int) -> np.ndarray:
    raw = rng.normal(scale=0.12, size=(dim, dim))
    raw += 0.72 * np.eye(dim)
    radius = float(max(abs(np.linalg.eigvals(raw)))) if dim else 0.0
    if radius > 0.92:
        raw *= 0.92 / radius
    return raw.astype(np.float64)


def _mm(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.einsum("ij,jk->ik", left, right, optimize=True)


def _mv(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.einsum("ij,j->i", left, right, optimize=True)


def make_synthetic_hlt_surrogate_dataset(
    *,
    samples: int,
    theta_draws: int,
    shape: SyntheticHLTShape = SyntheticHLTShape(),
    seed: int = 1234,
) -> SurrogateDataset:
    """Build a deterministic HLT-shaped ROM/FOM residual dataset.

    The map is intentionally synthetic; it profiles JAX training shape and memory
    pressure without pretending to be an economic validation of HLT dynamics.
    """

    if samples < 2:
        raise ValueError(f"samples must be at least 2, got {samples}.")
    if theta_draws < 2:
        raise ValueError(f"theta_draws must be at least 2, got {theta_draws}.")
    if samples < theta_draws:
        raise ValueError("samples must be at least theta_draws so every theta appears.")

    rng = np.random.default_rng(int(seed))
    theta = rng.uniform(low=-0.8, high=0.8, size=(shape.theta_dim, theta_draws))
    theta_ids = np.arange(samples, dtype=np.int64) % theta_draws
    period_ids = np.arange(samples, dtype=np.int64) // theta_draws
    theta_by_sample = theta[:, theta_ids]
    states = rng.normal(scale=0.75, size=(shape.state_dim, samples))
    shocks = rng.normal(scale=0.45, size=(shape.shock_dim, samples))

    obs_state = rng.normal(scale=0.08, size=(shape.obs_dim, shape.state_dim))
    obs_shock = rng.normal(scale=0.15, size=(shape.obs_dim, shape.shock_dim))
    state_transition = _stable_transition_matrix(rng, shape.state_dim)
    state_shock = rng.normal(scale=0.08, size=(shape.state_dim, shape.shock_dim))
    obs_theta = rng.normal(scale=0.04, size=(shape.obs_dim, shape.theta_dim))
    state_theta = rng.normal(scale=0.02, size=(shape.state_dim, shape.theta_dim))

    obs_rom = _mm(obs_state, states) + _mm(obs_shock, shocks)
    state_rom = _mm(state_transition, states) + _mm(state_shock, shocks)

    theta_signal = theta_by_sample[: min(6, shape.theta_dim), :]
    state_signal = states[: min(6, shape.state_dim), :]
    shock_signal = shocks[: min(6, shape.shock_dim), :]
    shared_nl = np.tanh(
        0.25 * np.sum(theta_signal, axis=0, keepdims=True)
        + 0.15 * np.sum(state_signal, axis=0, keepdims=True)
        + 0.20 * np.sum(shock_signal, axis=0, keepdims=True)
    )
    obs_resid = (
        0.05 * np.tanh(_mm(obs_theta, theta_by_sample))
        + 0.03 * shared_nl[:1, :]
        + 0.015 * np.sin(obs_rom)
    )
    state_resid = (
        0.04 * np.tanh(_mm(state_theta, theta_by_sample))
        + 0.02 * shared_nl[:1, :]
        + 0.01 * np.sin(state_rom)
    )
    y_rom = np.vstack([obs_rom, state_rom])
    y = np.vstack([obs_rom + obs_resid, state_rom + state_resid])
    x = np.vstack([states, shocks, theta_by_sample])

    counts = np.bincount(theta_ids, minlength=theta_draws)
    return SurrogateDataset(
        X=x,
        Y=y,
        Y_rom=y_rom,
        theta=theta,
        theta_ids=theta_ids,
        period_ids=period_ids,
        theta_success=np.ones((theta_draws,), dtype=bool),
        theta_stable_periods=counts.astype(np.int64),
        target_mode="fom_full",
        input_names=tuple(
            [f"s{i}" for i in range(shape.state_dim)]
            + [f"eps{i}" for i in range(shape.shock_dim)]
            + [f"theta{i}" for i in range(shape.theta_dim)]
        ),
        output_names=tuple(
            [f"obs{i}" for i in range(shape.obs_dim)]
            + [f"s_next{i}" for i in range(shape.state_dim)]
        ),
    )


def make_synthetic_hlt_batched_rollout_arrays(
    *,
    samples: int,
    theta_draws: int,
    shape: SyntheticHLTShape = SyntheticHLTShape(),
    seed: int = 1234,
    mask_fraction: float = 0.0,
    device: Any = None,
):
    """Build fixed-shape HLT-like rollout tensors and assemble JAX arrays.

    This synthetic path profiles the GPU-compatible layout expected from a future
    batched SEP FOM generator: arrays are shaped ``(theta_draw, period, dim)``
    and failed branches are represented by non-finite suffixes plus a mask.
    """

    if samples < 2:
        raise ValueError(f"samples must be at least 2, got {samples}.")
    if theta_draws < 2:
        raise ValueError(f"theta_draws must be at least 2, got {theta_draws}.")
    if mask_fraction < 0.0 or mask_fraction >= 1.0:
        raise ValueError(f"mask_fraction must be in [0, 1), got {mask_fraction}.")

    periods = max(1, int(math.ceil(int(samples) / int(theta_draws))))
    rng = np.random.default_rng(int(seed))
    theta = rng.uniform(low=-0.8, high=0.8, size=(shape.theta_dim, theta_draws))
    states = rng.normal(scale=0.75, size=(theta_draws, periods, shape.state_dim))
    shocks = rng.normal(scale=0.45, size=(theta_draws, periods, shape.shock_dim))

    obs_state = rng.normal(scale=0.08, size=(shape.obs_dim, shape.state_dim))
    obs_shock = rng.normal(scale=0.15, size=(shape.obs_dim, shape.shock_dim))
    state_transition = _stable_transition_matrix(rng, shape.state_dim)
    state_shock = rng.normal(scale=0.08, size=(shape.state_dim, shape.shock_dim))
    obs_theta = rng.normal(scale=0.04, size=(shape.obs_dim, shape.theta_dim))
    state_theta = rng.normal(scale=0.02, size=(shape.state_dim, shape.theta_dim))

    theta_by_draw = theta.T[:, None, :]
    theta_by_period = np.broadcast_to(theta_by_draw, (theta_draws, periods, shape.theta_dim))
    rom_obs = np.einsum("os,tps->tpo", obs_state, states, optimize=True) + np.einsum(
        "oe,tpe->tpo", obs_shock, shocks, optimize=True
    )
    rom_state_next = np.einsum("ij,tpj->tpi", state_transition, states, optimize=True) + np.einsum(
        "ie,tpe->tpi", state_shock, shocks, optimize=True
    )
    shared_nl = np.tanh(
        0.25 * np.sum(theta_by_draw[:, :, : min(6, shape.theta_dim)], axis=2, keepdims=True)
        + 0.15 * np.sum(states[:, :, : min(6, shape.state_dim)], axis=2, keepdims=True)
        + 0.20 * np.sum(shocks[:, :, : min(6, shape.shock_dim)], axis=2, keepdims=True)
    )
    obs_resid = (
        0.05 * np.tanh(
            np.einsum(
                "oq,tpq->tpo",
                obs_theta,
                theta_by_period,
                optimize=True,
            )
        )
        + 0.03 * shared_nl
        + 0.015 * np.sin(rom_obs)
    )
    state_resid = (
        0.04 * np.tanh(
            np.einsum(
                "iq,tpq->tpi",
                state_theta,
                theta_by_period,
                optimize=True,
            )
        )
        + 0.02 * shared_nl
        + 0.01 * np.sin(rom_state_next)
    )
    fom_obs = rom_obs + obs_resid
    fom_state_next = rom_state_next + state_resid

    if mask_fraction > 0.0 and periods > 1:
        n_fail = min(theta_draws - 1, max(1, int(round(theta_draws * float(mask_fraction)))))
        fail_ids = np.arange(theta_draws - n_fail, theta_draws, dtype=np.int64)
        fail_from = max(1, periods // 2)
        fom_obs[fail_ids, fail_from:, 0] = np.nan

    def maybe_put(values: Any) -> Any:
        array = jnp.asarray(values, dtype=jnp.float64)
        return array if device is None else jax.device_put(array, device)

    return build_surrogate_residual_arrays_jax(
        maybe_put(states),
        maybe_put(shocks),
        maybe_put(theta),
        maybe_put(rom_obs),
        maybe_put(rom_state_next),
        maybe_put(fom_obs),
        maybe_put(fom_state_next),
        target_mode="fom_full",
        min_stable_periods=1,
    )


def _block_until_ready_tree(value: Any) -> None:
    leaves = jax.tree_util.tree_leaves(value)
    for leaf in leaves:
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def run_training_profile(args: argparse.Namespace, shape: SyntheticHLTShape) -> dict[str, Any]:
    target_device = None if args.device == "auto" else resolve_jax_device(args.device)
    started = time.perf_counter()
    dataset = make_synthetic_hlt_surrogate_dataset(
        samples=args.samples,
        theta_draws=args.theta_draws,
        shape=shape,
        seed=args.seed,
    )
    dataset_s = time.perf_counter() - started
    train_started = time.perf_counter()
    result = train_surrogate_from_dataset(
        dataset,
        architecture="resnet",
        rom_residual=True,
        validation_fraction=args.validation_fraction,
        split_by_theta=args.split_by_theta,
        seed=args.seed,
        d_hidden=args.hidden,
        n_blocks=args.blocks,
        nepoch=args.epochs,
        eta_init=args.learning_rate,
        batch_size=args.batch_size,
        device=target_device,
        train_dtype=args.train_dtype,
    )
    _block_until_ready_tree(result.frozen)
    train_s = time.perf_counter() - train_started
    touched_samples = int(result.train_size) * int(args.epochs)
    return {
        "status": "ok",
        "kind": "synthetic_hlt_resnet_training",
        "backend": jax.default_backend(),
        "target_device": None if target_device is None else str(target_device),
        "shape": shape.__dict__,
        "samples": int(args.samples),
        "theta_draws": int(args.theta_draws),
        "epochs": int(args.epochs),
        "hidden": int(args.hidden),
        "blocks": int(args.blocks),
        "batch_size": int(args.batch_size),
        "train_dtype": str(args.train_dtype),
        "training_loop": result.metadata.get("training_loop"),
        "dataset_build_s": dataset_s,
        "train_s": train_s,
        "train_size": int(result.train_size),
        "val_size": int(result.val_size),
        "train_sample_updates_per_s": touched_samples / train_s if train_s > 0 else math.inf,
        "validation_rmse_mean": None
        if result.validation_rmse is None
        else float(np.mean(result.validation_rmse)),
        "validation_rom_rmse_mean": None
        if result.validation_rmse_rom is None
        else float(np.mean(result.validation_rmse_rom)),
        "validation_improvement_mean": None
        if result.validation_improvement is None
        else float(np.nanmean(result.validation_improvement)),
        "dataset_summary": summarize_surrogate_dataset(dataset),
        "memory_estimate_bytes": estimate_dataset_memory_bytes(
            shape=shape,
            samples=args.samples,
            dtype=np.float32 if str(args.train_dtype) == "float32" else np.float64,
        ),
    }


def run_batched_training_profile(args: argparse.Namespace, shape: SyntheticHLTShape) -> dict[str, Any]:
    target_device = None if args.device == "auto" else resolve_jax_device(args.device)
    started = time.perf_counter()
    arrays = make_synthetic_hlt_batched_rollout_arrays(
        samples=args.samples,
        theta_draws=args.theta_draws,
        shape=shape,
        seed=args.seed,
        mask_fraction=float(args.batched_mask_fraction),
        device=target_device,
    )
    _block_until_ready_tree(arrays)
    dataset_s = time.perf_counter() - started

    train_started = time.perf_counter()
    result = train_surrogate_from_batched_arrays_jax(
        arrays,
        architecture="resnet",
        rom_residual=True,
        only_full_success=bool(args.only_full_success),
        seed=args.seed,
        d_hidden=args.hidden,
        n_blocks=args.blocks,
        nepoch=args.epochs,
        eta_init=args.learning_rate,
        batch_size=args.batch_size,
        device=target_device,
        train_dtype=args.train_dtype,
    )
    _block_until_ready_tree(result.frozen)
    train_s = time.perf_counter() - train_started

    probe_count = min(int(args.batch_size), int(arrays.X.shape[1]))
    probe = arrays.X[:, :probe_count]

    @jax.jit
    def predict_once(x_batch: jax.Array) -> jax.Array:
        return predict_frozen_batch(result.frozen, x_batch)

    predict_started = time.perf_counter()
    y0 = predict_once(probe)
    y0.block_until_ready()
    predict_first_s = time.perf_counter() - predict_started
    mask = np.asarray(arrays.sample_mask, dtype=bool)
    touched_samples = int(result.train_size) * int(args.epochs)
    return {
        "status": "ok",
        "kind": "synthetic_hlt_fixed_shape_batched_training",
        "backend": jax.default_backend(),
        "target_device": None if target_device is None else str(target_device),
        "shape": shape.__dict__,
        "requested_samples": int(args.samples),
        "actual_samples": int(arrays.X.shape[1]),
        "theta_draws": int(args.theta_draws),
        "periods": int(arrays.X.shape[1] // args.theta_draws),
        "epochs": int(args.epochs),
        "hidden": int(args.hidden),
        "blocks": int(args.blocks),
        "batch_size": int(args.batch_size),
        "train_dtype": str(args.train_dtype),
        "training_loop": result.metadata.get("training_loop"),
        "mask_fraction_requested": float(args.batched_mask_fraction),
        "sample_mask_true_count": int(np.count_nonzero(mask)),
        "sample_mask_false_count": int(mask.size - np.count_nonzero(mask)),
        "theta_success_count": int(np.count_nonzero(np.asarray(arrays.theta_success, dtype=bool))),
        "dataset_build_s": dataset_s,
        "train_s": train_s,
        "predict_first_s": predict_first_s,
        "train_size": int(result.train_size),
        "val_size": int(result.val_size),
        "train_sample_updates_per_s": touched_samples / train_s if train_s > 0 else math.inf,
        "masked_sample_count": int(result.metadata["masked_sample_count"]),
        "memory_estimate_bytes": estimate_dataset_memory_bytes(
            shape=shape,
            samples=int(arrays.X.shape[1]),
            dtype=np.float32 if str(args.train_dtype) == "float32" else np.float64,
        ),
        "caveat": (
            "Synthetic fixed-shape rollout tensors profile the GPU-compatible training path. "
            "They do not replace actual HLT SEP target-generation parity tests."
        ),
    }


def run_prediction_profile(args: argparse.Namespace, shape: SyntheticHLTShape) -> dict[str, Any]:
    target_device = None if args.device == "auto" else resolve_jax_device(args.device)
    dataset = make_synthetic_hlt_surrogate_dataset(
        samples=max(args.batch_size * 2, min(args.samples, 4096)),
        theta_draws=min(args.theta_draws, max(2, args.batch_size // 2)),
        shape=shape,
        seed=args.seed + 17,
    )
    result = train_surrogate_from_dataset(
        dataset,
        architecture="resnet",
        rom_residual=True,
        validation_fraction=0.0,
        seed=args.seed,
        d_hidden=args.hidden,
        n_blocks=args.blocks,
        nepoch=max(1, min(args.epochs, 2)),
        eta_init=args.learning_rate,
        batch_size=args.batch_size,
        device=target_device,
        train_dtype=args.train_dtype,
    )
    probe = dataset.X[:, : args.batch_size]
    X_probe = jnp.asarray(probe, dtype=jnp.float64)
    if target_device is not None:
        X_probe = jax.device_put(X_probe, target_device)

    @jax.jit
    def predict_once(x_batch: jax.Array) -> jax.Array:
        return predict_frozen_batch(result.frozen, x_batch)

    t0 = time.perf_counter()
    y0 = predict_once(X_probe)
    y0.block_until_ready()
    first_s = time.perf_counter() - t0
    reps = max(1, int(args.predict_reps))
    steady: list[float] = []
    for _ in range(reps):
        t1 = time.perf_counter()
        y = predict_once(X_probe)
        y.block_until_ready()
        steady.append(time.perf_counter() - t1)
    median_s = float(statistics.median(steady))
    return {
        "status": "ok",
        "kind": "synthetic_hlt_resnet_prediction",
        "backend": jax.default_backend(),
        "target_device": None if target_device is None else str(target_device),
        "batch_size": int(args.batch_size),
        "train_dtype": str(args.train_dtype),
        "training_loop": result.metadata.get("training_loop"),
        "first_call_s": first_s,
        "steady_median_s": median_s,
        "steady_samples_per_s": args.batch_size / median_s if median_s > 0 else math.inf,
        "output_norm": float(np.linalg.norm(np.asarray(y0))),
    }


def run_callback_dataset_profile(args: argparse.Namespace, shape: SyntheticHLTShape) -> dict[str, Any]:
    theta_draws = max(2, min(int(args.callback_theta_draws), int(args.theta_draws)))
    periods = max(1, int(args.callback_periods))
    rng = np.random.default_rng(int(args.seed) + 31)
    theta = rng.uniform(-0.5, 0.5, size=(shape.theta_dim, theta_draws))
    shocks = rng.normal(scale=0.4, size=(theta_draws, shape.shock_dim, periods))
    initial_state = rng.normal(scale=0.2, size=(shape.state_dim,))
    obs_state = rng.normal(scale=0.05, size=(shape.obs_dim, shape.state_dim))
    obs_shock = rng.normal(scale=0.10, size=(shape.obs_dim, shape.shock_dim))
    state_transition = _stable_transition_matrix(rng, shape.state_dim)
    state_shock = rng.normal(scale=0.05, size=(shape.state_dim, shape.shock_dim))
    obs_theta = rng.normal(scale=0.03, size=(shape.obs_dim, shape.theta_dim))

    def rom_predict(state: Any, shock_t: Any, _theta: Any) -> tuple[np.ndarray, np.ndarray]:
        state_arr = np.asarray(state, dtype=np.float64)
        shock_arr = np.asarray(shock_t, dtype=np.float64)
        obs = _mv(obs_state, state_arr) + _mv(obs_shock, shock_arr)
        next_state = _mv(state_transition, state_arr) + _mv(state_shock, shock_arr)
        return obs, next_state

    def fom_predict(state: Any, shock_t: Any, theta_t: Any) -> tuple[np.ndarray, np.ndarray]:
        obs, next_state = rom_predict(state, shock_t, theta_t)
        theta_arr = np.asarray(theta_t, dtype=np.float64)
        signal = float(np.tanh(0.2 * np.sum(theta_arr[: min(6, theta_arr.size)])))
        obs_resid = 0.04 * np.tanh(_mv(obs_theta, theta_arr)) + 0.02 * signal
        state_resid = 0.01 * np.sin(next_state) + 0.01 * signal
        return obs + obs_resid, next_state + state_resid

    started = time.perf_counter()
    dataset = build_surrogate_residual_dataset(
        rom_predict,
        fom_predict,
        initial_state=initial_state,
        shocks=shocks,
        theta_design=theta,
        target_mode="fom_full",
        min_stable_periods=periods,
    )
    elapsed = time.perf_counter() - started
    return {
        "status": "ok",
        "kind": "callback_dataset_orchestration",
        "theta_draws": theta_draws,
        "periods": periods,
        "samples": int(dataset.n_samples),
        "elapsed_s": elapsed,
        "samples_per_s": dataset.n_samples / elapsed if elapsed > 0 else math.inf,
        "dataset_summary": summarize_surrogate_dataset(dataset),
    }


def run_sep_micro_profile(args: argparse.Namespace) -> dict[str, Any]:
    state_dim = int(args.sep_state_dim)
    shock_dim = int(args.sep_shock_dim)
    rng = np.random.default_rng(int(args.seed) + 53)
    B = jnp.asarray(rng.normal(scale=0.06, size=(state_dim, shock_dim)), dtype=jnp.float64)
    rho = jnp.asarray(0.84, dtype=jnp.float64)
    gamma = jnp.asarray(0.05, dtype=jnp.float64)

    def conditional_residual(
        prev_state: jax.Array,
        current_state: jax.Array,
        next_state: jax.Array,
        current_shock: jax.Array,
        _params: object,
    ) -> jax.Array:
        target = rho * prev_state + gamma * jnp.tanh(next_state) + B @ current_shock
        return current_state - target

    config = SEPConfig(
        periods=int(args.sep_periods),
        branching_order=int(args.sep_order),
        nnodes=int(args.sep_nnodes),
        shock_scale=float(args.sep_shock_scale),
        sparse_tree=bool(args.sep_sparse_tree),
        max_iter=int(args.sep_max_iter),
        tol=float(args.sep_tol),
        accept_tol=float(args.sep_accept_tol),
        line_search=True,
    )
    initial_state = np.zeros((state_dim,), dtype=np.float64)
    terminal_state = np.zeros((state_dim,), dtype=np.float64)
    deterministic = np.zeros((config.periods, shock_dim), dtype=np.float64)
    times: list[float] = []
    last_solution: Any = None
    reps = max(1, int(args.sep_reps))
    for _ in range(reps):
        started = time.perf_counter()
        last_solution = solve_stochastic_extended_path_residual_expectation(
            conditional_residual,
            initial_state=initial_state,
            terminal_state=terminal_state,
            shock_dim=shock_dim,
            deterministic_shocks=deterministic,
            config=config,
            params=None,
        )
        _block_until_ready_tree(last_solution)
        times.append(time.perf_counter() - started)
    assert last_solution is not None
    return {
        "status": "ok",
        "kind": "sep_sparse_tree_microbenchmark",
        "backend": jax.default_backend(),
        "state_dim": state_dim,
        "shock_dim": shock_dim,
        "periods": int(config.periods),
        "branching_order": int(config.branching_order),
        "nnodes": int(config.nnodes),
        "sparse_tree": bool(config.sparse_tree),
        "reps": reps,
        "first_s": float(times[0]),
        "median_s": float(statistics.median(times)),
        "residual_norm": float(last_solution.residual_norm),
        "accepted": bool(last_solution.accepted),
        "converged": bool(last_solution.converged),
        "iterations": int(last_solution.iterations),
        "group_counts": [int(x) for x in last_solution.group_counts],
        "jacobian_method": str(last_solution.jacobian_method),
    }


def run_batched_sep_micro_profile(args: argparse.Namespace) -> dict[str, Any]:
    target_device = None if args.device == "auto" else resolve_jax_device(args.device)
    state_dim = int(args.sep_state_dim)
    shock_dim = int(args.sep_shock_dim)
    batch_size = int(args.sep_batch_size)
    if batch_size < 1:
        raise ValueError(f"sep_batch_size must be positive, got {batch_size}.")
    rng = np.random.default_rng(int(args.seed) + 71)
    B_np = rng.normal(scale=0.06, size=(state_dim, shock_dim))
    initial_np = rng.normal(scale=0.04, size=(batch_size, state_dim))
    terminal_np = np.zeros((state_dim,), dtype=np.float64)
    deterministic_np = rng.normal(scale=0.02, size=(batch_size, int(args.sep_periods), shock_dim))
    if int(args.sep_periods) > 1:
        deterministic_np[:, 1:, :] *= 0.25
    rho_np = np.linspace(0.80, 0.88, batch_size, dtype=np.float64)[:, None]

    def put(values: Any) -> jax.Array:
        array = jnp.asarray(values, dtype=jnp.float64)
        return array if target_device is None else jax.device_put(array, target_device)

    B = put(B_np)
    initial = put(initial_np)
    terminal = put(terminal_np)
    deterministic = put(deterministic_np)
    rho = put(rho_np)
    gamma = jnp.asarray(0.05, dtype=jnp.float64)

    def conditional_residual(
        prev_state: jax.Array,
        current_state: jax.Array,
        next_state: jax.Array,
        current_shock: jax.Array,
        params: jax.Array,
    ) -> jax.Array:
        target = params[0] * prev_state + gamma * jnp.tanh(next_state) + B @ current_shock
        return current_state - target

    config = SEPConfig(
        periods=int(args.sep_periods),
        branching_order=int(args.sep_order),
        nnodes=int(args.sep_nnodes),
        shock_scale=float(args.sep_shock_scale),
        sparse_tree=bool(args.sep_sparse_tree),
        max_iter=int(args.sep_max_iter),
        tol=float(args.sep_tol),
        accept_tol=float(args.sep_accept_tol),
        line_search=True,
        line_search_batch=True,
        jit=True,
        vectorize_residual=True,
    )
    reps = max(1, int(args.sep_reps))
    times: list[float] = []
    last_solution: Any = None
    for _ in range(reps):
        started = time.perf_counter()
        last_solution = solve_batched_stochastic_extended_path_residual_expectation(
            conditional_residual,
            initial_state=initial,
            terminal_state=terminal,
            shock_dim=shock_dim,
            deterministic_shocks=deterministic,
            config=config,
            params=rho,
        )
        _block_until_ready_tree(last_solution)
        times.append(time.perf_counter() - started)
    assert last_solution is not None
    accepted_count = int(np.count_nonzero(np.asarray(last_solution.accepted, dtype=bool)))
    converged_count = int(np.count_nonzero(np.asarray(last_solution.converged, dtype=bool)))
    median_s = float(statistics.median(times))
    return {
        "status": "ok",
        "kind": "batched_sep_sparse_tree_microbenchmark",
        "backend": jax.default_backend(),
        "target_device": None if target_device is None else str(target_device),
        "batch_size": batch_size,
        "state_dim": state_dim,
        "shock_dim": shock_dim,
        "periods": int(config.periods),
        "branching_order": int(config.branching_order),
        "nnodes": int(config.nnodes),
        "sparse_tree": bool(config.sparse_tree),
        "reps": reps,
        "first_s": float(times[0]),
        "median_s": median_s,
        "solves_per_s_median": batch_size / median_s if median_s > 0 else math.inf,
        "accepted_count": accepted_count,
        "converged_count": converged_count,
        "max_residual_norm": float(np.max(np.asarray(last_solution.residual_norm))),
        "mean_path_shape": list(last_solution.mean_path.shape),
        "stacked_states_shape": list(last_solution.stacked_states.shape),
        "group_counts": [int(x) for x in last_solution.group_counts],
        "jacobian_method": str(last_solution.jacobian_method),
        "caveat": (
            "Synthetic batched conditional-residual SEP benchmark. It validates fixed-shape GPU SEP mechanics, "
            "not parsed HLT dynamic equations or OBC enforcement."
        ),
    }


def run_batched_sep_training_profile(args: argparse.Namespace, shape: SyntheticHLTShape) -> dict[str, Any]:
    """Profile the GPU-native SEP-solve -> target-array -> ResNet path.

    This remains a synthetic conditional-residual benchmark. It is the fixed
    shape path needed for GPU target generation, but it does not yet represent
    parsed HLT equations or OBC enforcement.
    """

    target_device = None if args.device == "auto" else resolve_jax_device(args.device)
    state_dim = int(args.sep_state_dim)
    shock_dim = int(args.sep_shock_dim)
    batch_size = int(args.sep_batch_size)
    theta_dim = int(shape.theta_dim)
    obs_dim = min(int(shape.obs_dim), state_dim)
    if state_dim < 1:
        raise ValueError(f"sep_state_dim must be positive, got {state_dim}.")
    if shock_dim < 1:
        raise ValueError(f"sep_shock_dim must be positive, got {shock_dim}.")
    if batch_size < 1:
        raise ValueError(f"sep_batch_size must be positive, got {batch_size}.")
    if theta_dim < 1:
        raise ValueError(f"theta_dim must be positive, got {theta_dim}.")
    if obs_dim < 1:
        raise ValueError("obs_dim must be positive and no larger than sep_state_dim for this profile.")

    rng = np.random.default_rng(int(args.seed) + 97)
    theta_np = rng.normal(scale=0.20, size=(theta_dim, batch_size))
    initial_np = rng.normal(scale=0.04, size=(batch_size, state_dim))
    terminal_np = np.zeros((state_dim,), dtype=np.float64)
    deterministic_np = rng.normal(scale=0.02, size=(batch_size, int(args.sep_periods), shock_dim))
    if int(args.sep_periods) > 1:
        deterministic_np[:, 1:, :] *= 0.25
    sep_shock_np = rng.normal(scale=0.06, size=(state_dim, shock_dim))
    theta_state_np = rng.normal(scale=0.015, size=(state_dim, theta_dim))
    rom_transition_np = _stable_transition_matrix(rng, state_dim)
    rom_shock_np = rng.normal(scale=0.05, size=(state_dim, shock_dim))
    rom_theta_np = rng.normal(scale=0.01, size=(state_dim, theta_dim))
    observable_idx = np.arange(obs_dim, dtype=np.int64)

    def put(values: Any) -> jax.Array:
        array = jnp.asarray(values, dtype=jnp.float64)
        return array if target_device is None else jax.device_put(array, target_device)

    theta = put(theta_np)
    params = jnp.swapaxes(theta, 0, 1)
    initial = put(initial_np)
    terminal = put(terminal_np)
    deterministic = put(deterministic_np)
    sep_shock = put(sep_shock_np)
    theta_state = put(theta_state_np)
    rom_transition = put(rom_transition_np)
    rom_shock = put(rom_shock_np)
    rom_theta = put(rom_theta_np)
    gamma = jnp.asarray(0.04, dtype=jnp.float64)
    observable_idx_jax = jnp.asarray(observable_idx, dtype=jnp.int32)

    def conditional_residual(
        prev_state: jax.Array,
        current_state: jax.Array,
        next_state: jax.Array,
        current_shock: jax.Array,
        theta_one: jax.Array,
    ) -> jax.Array:
        rho = 0.76 + 0.08 * jax.nn.sigmoid(theta_one[0])
        theta_push = theta_state @ theta_one
        target = rho * prev_state + gamma * jnp.tanh(next_state) + sep_shock @ current_shock
        return current_state - (target + jnp.tanh(theta_push))

    def rom_predict_jax(
        state: jax.Array,
        shock_t: jax.Array,
        theta_local: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        state_vec = jnp.asarray(state, dtype=jnp.float64).reshape(-1)
        shock_vec = jnp.asarray(shock_t, dtype=jnp.float64).reshape(-1)
        theta_vec = jnp.asarray(theta_local, dtype=jnp.float64).reshape(-1)
        state_next = rom_transition @ state_vec + rom_shock @ shock_vec + rom_theta @ theta_vec
        return jnp.take(state_next, observable_idx_jax, axis=0), state_next

    config = SEPConfig(
        periods=int(args.sep_periods),
        branching_order=int(args.sep_order),
        nnodes=int(args.sep_nnodes),
        shock_scale=float(args.sep_shock_scale),
        sparse_tree=bool(args.sep_sparse_tree),
        max_iter=int(args.sep_max_iter),
        tol=float(args.sep_tol),
        accept_tol=float(args.sep_accept_tol),
        line_search=True,
        line_search_batch=True,
        jit=True,
        vectorize_residual=True,
    )

    solve_started = time.perf_counter()
    sep_solution = solve_batched_stochastic_extended_path_residual_expectation(
        conditional_residual,
        initial_state=initial,
        terminal_state=terminal,
        shock_dim=shock_dim,
        deterministic_shocks=deterministic,
        config=config,
        params=params,
    )
    _block_until_ready_tree(sep_solution)
    solve_s = time.perf_counter() - solve_started

    assemble_started = time.perf_counter()
    states = jnp.swapaxes(sep_solution.mean_path[:, :, :-1], 1, 2)
    theta_effect = jnp.einsum("ij,bj->bi", rom_theta, params)
    rom_state_next = (
        jnp.einsum("ij,bpj->bpi", rom_transition, states)
        + jnp.einsum("ij,bpj->bpi", rom_shock, deterministic)
        + theta_effect[:, None, :]
    )
    rom_obs = jnp.take(rom_state_next, jnp.asarray(observable_idx, dtype=jnp.int32), axis=2)
    arrays = build_surrogate_residual_arrays_from_batched_sep_jax(
        states,
        deterministic,
        theta,
        rom_obs,
        rom_state_next,
        sep_solution,
        observable_indices=observable_idx,
        target_mode="fom_full",
        min_stable_periods=1,
    )
    _block_until_ready_tree(arrays)
    assemble_s = time.perf_counter() - assemble_started

    train_started = time.perf_counter()
    result = train_surrogate_from_batched_arrays_jax(
        arrays,
        architecture="resnet",
        rom_residual=True,
        only_full_success=bool(args.only_full_success),
        seed=args.seed,
        d_hidden=args.hidden,
        n_blocks=args.blocks,
        nepoch=args.epochs,
        eta_init=args.learning_rate,
        batch_size=args.batch_size,
        device=target_device,
        train_dtype=args.train_dtype,
    )
    _block_until_ready_tree(result.frozen)
    train_s = time.perf_counter() - train_started

    predict_count = min(int(args.batch_size), int(arrays.X.shape[1]))
    predict_probe = arrays.X[:, :predict_count]

    @jax.jit
    def predict_once(x_batch: jax.Array) -> jax.Array:
        return predict_frozen_batch(result.frozen, x_batch)

    predict_started = time.perf_counter()
    y_probe = predict_once(predict_probe)
    y_probe.block_until_ready()
    predict_first_s = time.perf_counter() - predict_started

    if bool(args.skip_batched_sep_likelihood):
        likelihood_s = 0.0
        loglikelihood_value = jnp.asarray(np.nan, dtype=jnp.float64)
        loglikelihood_grad_np = np.full((theta_dim,), np.nan, dtype=np.float64)
        likelihood_status = "skipped"
    else:
        likelihood_started = time.perf_counter()
        fom_state_next = jnp.swapaxes(sep_solution.mean_path[:, :, 1 : int(config.periods) + 1], 1, 2)
        obs_data = jnp.take(fom_state_next[0], observable_idx_jax, axis=1).T
        obs_sigma = jnp.full((obs_dim,), 0.10, dtype=jnp.float64)
        shock_sigmas = jnp.full((shock_dim,), 0.15, dtype=jnp.float64)

        def loglikelihood(theta_local: jax.Array) -> jax.Array:
            return surrogate_inversion_loglikelihood_jax(
                rom_predict_jax,
                result.frozen,
                initial[0],
                theta_local,
                obs_data,
                obs_sigma,
                shock_sigmas,
                maxit=int(args.hlt_surrogate_inversion_maxit),
                tol=float(args.hlt_surrogate_inversion_tol),
                lambda_=float(args.hlt_surrogate_inversion_lambda),
                shock_solver=str(args.hlt_jax_shock_solver),
                batch_replay=bool(args.hlt_jax_batch_replay),
                differentiate_shocks=bool(args.hlt_jax_differentiate_shocks),
            )

        value_and_grad = jax.jit(jax.value_and_grad(loglikelihood))
        loglikelihood_value, loglikelihood_grad = value_and_grad(theta[:, 0])
        _block_until_ready_tree((loglikelihood_value, loglikelihood_grad))
        likelihood_s = time.perf_counter() - likelihood_started
        loglikelihood_grad_np = np.asarray(loglikelihood_grad, dtype=np.float64)
        likelihood_status = (
            "ok"
            if bool(np.isfinite(float(loglikelihood_value))) and bool(np.isfinite(loglikelihood_grad_np).all())
            else "nonfinite"
        )

    mask = np.asarray(arrays.sample_mask, dtype=bool)
    accepted = np.asarray(sep_solution.accepted, dtype=bool)
    converged = np.asarray(sep_solution.converged, dtype=bool)
    touched_samples = int(result.train_size) * int(args.epochs)
    return {
        "status": "ok",
        "kind": "synthetic_batched_sep_target_training",
        "backend": jax.default_backend(),
        "target_device": None if target_device is None else str(target_device),
        "batch_size": batch_size,
        "actual_samples": int(arrays.X.shape[1]),
        "state_dim": state_dim,
        "shock_dim": shock_dim,
        "theta_dim": theta_dim,
        "obs_dim": obs_dim,
        "periods": int(config.periods),
        "branching_order": int(config.branching_order),
        "nnodes": int(config.nnodes),
        "sparse_tree": bool(config.sparse_tree),
        "epochs": int(args.epochs),
        "hidden": int(args.hidden),
        "blocks": int(args.blocks),
        "training_batch_size": int(args.batch_size),
        "train_dtype": str(args.train_dtype),
        "training_loop": result.metadata.get("training_loop"),
        "sep_solve_s": solve_s,
        "target_assemble_s": assemble_s,
        "train_s": train_s,
        "predict_first_s": predict_first_s,
        "jax_likelihood_first_s": likelihood_s,
        "end_to_end_s": solve_s + assemble_s + train_s + predict_first_s + likelihood_s,
        "sep_accepted_count": int(np.count_nonzero(accepted)),
        "sep_converged_count": int(np.count_nonzero(converged)),
        "sample_mask_true_count": int(np.count_nonzero(mask)),
        "sample_mask_false_count": int(mask.size - np.count_nonzero(mask)),
        "train_size": int(result.train_size),
        "val_size": int(result.val_size),
        "train_sample_updates_per_s": touched_samples / train_s if train_s > 0 else math.inf,
        "target_samples_per_s": int(arrays.X.shape[1]) / (solve_s + assemble_s)
        if solve_s + assemble_s > 0
        else math.inf,
        "max_residual_norm": float(np.max(np.asarray(sep_solution.residual_norm))),
        "masked_sample_count": int(result.metadata["masked_sample_count"]),
        "jax_likelihood_status": likelihood_status,
        "jax_likelihood_value": _finite_float_or_none(loglikelihood_value),
        "jax_likelihood_grad_norm": _finite_float_or_none(np.linalg.norm(loglikelihood_grad_np)),
        "jax_likelihood_grad_finite": bool(np.isfinite(loglikelihood_grad_np).all()),
        "prediction_output_norm": float(np.linalg.norm(np.asarray(y_probe))),
        "caveat": (
            "Synthetic batched conditional-residual SEP target-generation and training. "
            "This exercises the GPU-native shape and masking path, not parsed HLT equations or OBC enforcement."
        ),
    }


def run_parsed_batched_sep_training_profile(args: argparse.Namespace) -> dict[str, Any]:
    """Profile parser-backed batched SEP target generation plus training."""

    target_device = None if args.device == "auto" else resolve_jax_device(args.device)
    model = parse_macro_model(
        """
        @model parsed_batched_sep_profile begin
            y[0] = rho_y * y[-1] + gamma_y * y[1]^2 + u_y[x]
            z[0] = rho_z * z[-1] + gamma_z * z[1]^2 + cross * y[0] + u_z[x]
        end

        @parameters parsed_batched_sep_profile begin
            rho_y = 0.28
            rho_z = 0.22
            gamma_y = 0.06
            gamma_z = 0.04
            cross = 0.03
        end
        """
    )
    batch_size = int(args.sep_batch_size)
    if batch_size < 1:
        raise ValueError(f"sep_batch_size must be positive, got {batch_size}.")
    rng = np.random.default_rng(int(args.seed) + 113)
    base_params = np.asarray(model.parameter_values, dtype=np.float64)
    parameter_names = tuple(model.parameter_names)
    name_to_idx = {name: idx for idx, name in enumerate(parameter_names)}
    draws = np.broadcast_to(base_params[None, :], (batch_size, base_params.size)).copy()
    grid = np.linspace(-1.0, 1.0, batch_size, dtype=np.float64)
    draws[:, name_to_idx["rho_y"]] = np.clip(base_params[name_to_idx["rho_y"]] + 0.06 * grid, 0.05, 0.80)
    draws[:, name_to_idx["rho_z"]] = np.clip(base_params[name_to_idx["rho_z"]] - 0.04 * grid, 0.05, 0.80)
    draws[:, name_to_idx["gamma_y"]] = base_params[name_to_idx["gamma_y"]] * (1.0 + 0.20 * grid)
    draws[:, name_to_idx["gamma_z"]] = base_params[name_to_idx["gamma_z"]] * (1.0 - 0.15 * grid)
    draws[:, name_to_idx["cross"]] = base_params[name_to_idx["cross"]] * (1.0 + 0.10 * np.sin(grid))
    steady_states = np.zeros((batch_size, model.timings.nVars), dtype=np.float64)
    deterministic = rng.normal(scale=0.03, size=(batch_size, int(args.sep_periods), model.timings.nExo))
    if int(args.sep_periods) > 1:
        deterministic[:, 1:, :] *= 0.35

    def put(values: Any) -> jax.Array:
        array = jnp.asarray(values, dtype=jnp.float64)
        return array if target_device is None else jax.device_put(array, target_device)

    config = SEPConfig(
        periods=int(args.sep_periods),
        branching_order=int(args.sep_order),
        nnodes=int(args.sep_nnodes),
        shock_scale=float(args.sep_shock_scale),
        sparse_tree=bool(args.sep_sparse_tree),
        max_iter=int(args.sep_max_iter),
        tol=float(args.sep_tol),
        accept_tol=float(args.sep_accept_tol),
        line_search=True,
        line_search_batch=True,
        jit=True,
        vectorize_residual=True,
    )
    solve_started = time.perf_counter()
    parsed_sep = solve_batched_stochastic_extended_path_model(
        model,
        parameter_values=put(draws),
        steady_state=put(steady_states),
        initial_state=put(steady_states),
        terminal_state=put(steady_states),
        config=config,
        deterministic_shocks=put(deterministic),
    )
    _block_until_ready_tree(parsed_sep)
    solve_s = time.perf_counter() - solve_started

    assemble_train_started = time.perf_counter()
    theta = jnp.swapaxes(parsed_sep.parameter_values, 0, 1)
    states = jnp.swapaxes(parsed_sep.solution.mean_path[:, :, :-1], 1, 2)
    shocks = put(deterministic)
    rho_y = parsed_sep.parameter_values[:, name_to_idx["rho_y"]]
    rho_z = parsed_sep.parameter_values[:, name_to_idx["rho_z"]]
    cross = parsed_sep.parameter_values[:, name_to_idx["cross"]]
    rom_y = rho_y[:, None] * states[:, :, 0] + shocks[:, :, 0]
    rom_z = rho_z[:, None] * states[:, :, 1] + cross[:, None] * rom_y + shocks[:, :, 1]
    rom_state_next = jnp.stack([rom_y, rom_z], axis=2)
    obs_dim = min(max(1, int(args.obs_dim)), model.timings.nVars)
    observable_indices = np.arange(obs_dim, dtype=np.int64)
    rom_obs = jnp.take(rom_state_next, jnp.asarray(observable_indices, dtype=jnp.int32), axis=2)
    pipeline = fit_surrogate_pipeline_from_batched_sep_jax(
        states,
        shocks,
        theta,
        rom_obs,
        rom_state_next,
        parsed_sep.solution,
        observable_indices=observable_indices,
        architecture="resnet",
        rom_residual=True,
        d_hidden=int(args.hidden),
        n_blocks=int(args.blocks),
        nepoch=int(args.epochs),
        eta_init=float(args.learning_rate),
        batch_size=int(args.batch_size),
        train_seed=int(args.seed),
        device=target_device,
        train_dtype=args.train_dtype,
    )
    _block_until_ready_tree(pipeline.training.frozen)
    assemble_train_s = time.perf_counter() - assemble_train_started

    probe_count = min(int(args.batch_size), int(pipeline.arrays.X.shape[1]))

    @jax.jit
    def predict_once(x_batch: jax.Array) -> jax.Array:
        return predict_frozen_batch(pipeline.training.frozen, x_batch)

    predict_started = time.perf_counter()
    y_probe = predict_once(pipeline.arrays.X[:, :probe_count])
    y_probe.block_until_ready()
    predict_first_s = time.perf_counter() - predict_started
    accepted = np.asarray(parsed_sep.solution.accepted, dtype=bool)
    converged = np.asarray(parsed_sep.solution.converged, dtype=bool)
    return {
        "status": "ok",
        "kind": "parsed_batched_sep_target_training",
        "backend": jax.default_backend(),
        "target_device": None if target_device is None else str(target_device),
        "batch_size": batch_size,
        "actual_samples": int(pipeline.arrays.X.shape[1]),
        "n_vars": int(model.timings.nVars),
        "n_exo": int(model.timings.nExo),
        "n_parameters": int(len(parameter_names)),
        "periods": int(config.periods),
        "branching_order": int(config.branching_order),
        "nnodes": int(config.nnodes),
        "sparse_tree": bool(config.sparse_tree),
        "train_dtype": str(args.train_dtype),
        "training_loop": pipeline.training.metadata.get("training_loop"),
        "sep_solve_s": solve_s,
        "assemble_train_s": assemble_train_s,
        "predict_first_s": predict_first_s,
        "end_to_end_s": solve_s + assemble_train_s + predict_first_s,
        "sep_accepted_count": int(np.count_nonzero(accepted)),
        "sep_converged_count": int(np.count_nonzero(converged)),
        "array_summary": pipeline.array_summary,
        "train_size": int(pipeline.training.train_size),
        "masked_sample_count": int(pipeline.training.metadata["masked_sample_count"]),
        "prediction_output_norm": float(np.linalg.norm(np.asarray(y_probe))),
        "max_residual_norm": float(np.max(np.asarray(parsed_sep.solution.residual_norm))),
        "caveat": (
            "Parser-backed batched nonlinear SEP profile with parameter draws and fixed explicit steady states. "
            "It does not include parameter-specific steady-state solving or auxiliary OBC shock reinjection."
        ),
    }


def _load_hlt_payload_case(args: argparse.Namespace) -> dict[str, Any]:
    payload_path = Path(args.hlt_payload)
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    cases = payload.get("cases", [])
    for case in cases:
        if case.get("name") == args.hlt_case_name:
            return dict(case)
    raise ValueError(f"Could not find case {args.hlt_case_name!r} in {payload_path}.")


def _hlt_likelihood_window(case: dict[str, Any], requested: int, *, require_full: bool) -> dict[str, Any]:
    if requested <= 0:
        return {"requested": requested, "available": None, "used": 0, "truncated": False}
    observations = np.asarray(case["observations"])
    if observations.ndim != 2:
        raise ValueError("HLT observations must be a two-dimensional observable-by-period array.")
    available = int(observations.shape[1])
    if require_full and available < requested:
        raise ValueError(f"HLT likelihood requests {requested} periods, but the selected payload supplies {available}.")
    return {"requested": requested, "available": available, "used": min(requested, available),
            "truncated": available < requested}


def _staged_hlt_value_and_grad(runtime_fn, likelihood_fn, failure_value):
    """Compile the model and likelihood derivatives separately and join by the chain rule."""
    runtime_fn = jax.jit(runtime_fn)
    likelihood_value_and_grad = jax.jit(jax.value_and_grad(likelihood_fn, argnums=(0, 1)))

    def evaluate(theta):
        runtime_values, model_pullback, in_support = jax.vjp(runtime_fn, theta, has_aux=True)
        if not bool(in_support):
            return jnp.asarray(failure_value, dtype=theta.dtype), jnp.zeros_like(theta)
        value, (direct_theta, runtime_cotangent) = likelihood_value_and_grad(theta, runtime_values)
        (indirect_theta,) = model_pullback(runtime_cotangent)
        return value, direct_theta + indirect_theta

    return evaluate


def _implicit_hlt_steady_pullback(model, parameter_vector_fn):
    """Differentiate the certified equilibrium and any active calibration equations."""
    equilibrium_count = len(model.steady_state_names)
    equation_indices = model._active_parameter_equation_indices(parameter_values_provided=True)
    parameter_indices = model._active_parameter_target_indices(parameter_values_provided=True)
    if len(equation_indices) != len(parameter_indices):
        raise ValueError("The active steady-state calibration must have one equation per parameter.")
    equation_index = jnp.asarray(equation_indices, dtype=jnp.int32)
    parameter_index = jnp.asarray(parameter_indices, dtype=jnp.int32)

    def split_solution(point, theta):
        supplied = model._apply_default_calibrated_parameter_guess_jax(
            parameter_vector_fn(theta), parameter_values_provided=True,
        )
        resolved = supplied.at[parameter_index].set(point[equilibrium_count:])
        return point[:equilibrium_count], resolved

    def residual(point, theta):
        base, parameters = split_solution(point, theta)
        equilibrium = jnp.asarray(model._steady_state_residual_jax_fn(*base, *parameters)).reshape(-1)
        if equation_indices:
            calibration = jnp.asarray(model._parameter_equation_residual_jax_fn(*base, *parameters)).reshape(-1)
            return jnp.concatenate((equilibrium, calibration[equation_index]))
        return equilibrium

    @jax.jit
    def linearize(point, theta):
        _, parameters = split_solution(point, theta)
        return residual(point, theta), jax.jacrev(residual, argnums=(0, 1))(point, theta), parameters

    @jax.jit
    def output_pullback(point, theta, cotangent):
        def outputs(unknowns, values):
            base, resolved = split_solution(unknowns, values)
            return model._expand_to_full_steady_state_jax(base), resolved

        _, pullback = jax.vjp(outputs, point, theta)
        return pullback(cotangent)

    def evaluate(theta, steady_state, parameters, cotangent):
        base = model._extract_base_steady_state_jax(steady_state)
        point = jnp.concatenate((base, parameters[parameter_index]))
        residual_value, (unknown_jacobian, theta_jacobian), predicted_parameters = linearize(point, theta)
        if not np.allclose(predicted_parameters, parameters, rtol=1e-11, atol=1e-11):
            raise ValueError("The implicit derivative does not reproduce the forward resolved parameters.")
        if not np.all(np.isfinite(residual_value)) or np.max(np.abs(residual_value)) > 1e-9:
            raise ValueError("The implicit derivative requires a certified steady-state root.")
        unknown_jacobian = np.asarray(unknown_jacobian)
        theta_jacobian = np.asarray(theta_jacobian)
        response, _, rank, _ = np.linalg.lstsq(unknown_jacobian, -theta_jacobian, rcond=None)
        reconstruction = np.einsum("ij,jk->ik", unknown_jacobian, response)
        if rank != point.size or not np.allclose(reconstruction, -theta_jacobian, rtol=1e-7, atol=1e-8):
            raise ValueError("The steady-state derivative is rank-deficient or inconsistent.")
        state_bar, direct_theta = output_pullback(point, theta, cotangent)
        return direct_theta + jnp.asarray(response).T @ state_bar

    return evaluate


def _component_hlt_value_and_grad(
    steady_fn, jacobian_fn, rom_fn, likelihood_fn, failure_value, *, implicit_steady_pullback=None,
):
    """Join separately compiled steady-state, Jacobian, ROM, and likelihood pullbacks."""
    steady_forward = jax.jit(steady_fn)
    jacobian_forward = jax.jit(jacobian_fn)
    rom_forward = jax.jit(rom_fn)
    likelihood_value_and_grad = jax.jit(jax.value_and_grad(likelihood_fn, argnums=(0, 1)))

    @jax.jit
    def steady_pullback(theta, cotangent):
        _, pullback, _ = jax.vjp(steady_fn, theta, has_aux=True)
        return pullback(cotangent)[0]

    @jax.jit
    def jacobian_pullback(steady_state, parameters, cotangent):
        _, pullback = jax.vjp(jacobian_fn, steady_state, parameters)
        return pullback(cotangent)

    @jax.jit
    def rom_pullback(jacobian, cotangent):
        _, pullback, _ = jax.vjp(rom_fn, jacobian, has_aux=True)
        return pullback(cotangent)[0]

    def evaluate(theta):
        (steady_state, parameters), steady_ok = steady_forward(theta)
        if not bool(steady_ok):
            return failure_value, jnp.zeros_like(theta)
        _progress("JAX components finished steady-state solve")
        jacobian = jacobian_forward(steady_state, parameters)
        (transition, impact), rom_ok = rom_forward(jacobian)
        if not bool(rom_ok):
            return failure_value, jnp.zeros_like(theta)
        _progress("JAX components finished dynamic Jacobian and ROM solve")
        value, (direct_theta, (state_bar, transition_bar, impact_bar)) = likelihood_value_and_grad(
            theta, (steady_state, transition, impact),
        )
        _block_until_ready_tree((value, direct_theta))
        _progress("JAX components finished likelihood pullback")
        jacobian_bar = rom_pullback(jacobian, (transition_bar, impact_bar))
        _block_until_ready_tree(jacobian_bar)
        _progress("JAX components finished ROM pullback")
        jac_state_bar, parameters_bar = jacobian_pullback(steady_state, parameters, jacobian_bar)
        _block_until_ready_tree((jac_state_bar, parameters_bar))
        _progress("JAX components finished dynamic Jacobian pullback")
        cotangent = (state_bar + jac_state_bar, parameters_bar)
        if implicit_steady_pullback is None:
            indirect_theta = steady_pullback(theta, cotangent)
        else:
            indirect_theta = implicit_steady_pullback(theta, steady_state, parameters, cotangent)
        return value, direct_theta + indirect_theta

    return evaluate


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_hlt_theta_design_checkpoint(
    path: str | Path,
    *,
    theta: np.ndarray,
    parameter_names: Sequence[str],
    metadata: Mapping[str, Any],
) -> Path:
    """Persist a named theta design for paired source-ablation runs."""

    output = Path(path)
    if output.suffix != ".npz":
        raise ValueError("HLT theta-design checkpoint path must end in .npz.")
    array = np.asarray(theta, dtype=np.float64)
    names = tuple(str(name) for name in parameter_names)
    if array.ndim != 2 or array.shape[0] != len(names):
        raise ValueError("Theta checkpoint must be a 2D array with one row per parameter name.")
    if len(set(names)) != len(names):
        raise ValueError("Theta checkpoint parameter names must be unique.")
    if not np.isfinite(array).all():
        raise ValueError("Theta checkpoint contains non-finite values.")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        theta=array,
        parameter_names=np.asarray(names, dtype=np.str_),
        metadata_json=np.asarray(json.dumps(dict(metadata), sort_keys=True), dtype=np.str_),
    )
    return output


def _load_hlt_theta_design_checkpoint(
    path: str | Path,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, Any]]:
    """Load a named theta design without enabling object-array deserialization."""

    source = Path(path)
    with np.load(source, allow_pickle=False) as payload:
        required = {"theta", "parameter_names", "metadata_json"}
        missing = sorted(required.difference(payload.files))
        if missing:
            raise ValueError(f"Theta checkpoint is missing arrays: {missing}.")
        theta = np.asarray(payload["theta"], dtype=np.float64)
        names = tuple(str(name) for name in np.asarray(payload["parameter_names"]).tolist())
        metadata_raw = str(np.asarray(payload["metadata_json"]).item())
    if theta.ndim != 2 or theta.shape[0] != len(names):
        raise ValueError("Theta checkpoint dimensions do not match its parameter names.")
    if len(set(names)) != len(names):
        raise ValueError("Theta checkpoint parameter names must be unique.")
    if not np.isfinite(theta).all():
        raise ValueError("Theta checkpoint contains non-finite values.")
    metadata = json.loads(metadata_raw)
    if not isinstance(metadata, dict):
        raise ValueError("Theta checkpoint metadata must decode to a JSON object.")
    return theta, names, metadata


def _make_hlt_theta_design(
    *,
    base_parameters: np.ndarray,
    parameter_names: Sequence[str],
    subset_names: Sequence[str],
    draws: int,
    perturbation: float,
    design: str = "perturbation",
    design_set: str = "auto",
    seed: int = 20260918,
    include_reference: bool = False,
    checkpoint_path: str | Path | None = None,
    reuse_checkpoint: bool = False,
    save_checkpoint: bool = False,
) -> tuple[np.ndarray, list[int], dict[str, Any]]:
    if draws < 1:
        raise ValueError(f"hlt_theta_draws must be >= 1, got {draws}.")
    subset_idx = [tuple(parameter_names).index(name) for name in subset_names]
    base_subset = np.asarray(base_parameters[subset_idx], dtype=np.float64)
    design_mode = str(design).strip().lower()
    diagnostics: dict[str, Any] = {
        "design": design_mode,
        "requested_draws": int(draws),
        "include_reference": bool(include_reference),
        "subset_names": tuple(str(name) for name in subset_names),
    }
    if reuse_checkpoint:
        if checkpoint_path is None:
            raise ValueError("reuse_checkpoint=True requires a theta checkpoint path.")
        checkpoint_theta, checkpoint_names, checkpoint_metadata = (
            _load_hlt_theta_design_checkpoint(checkpoint_path)
        )
        if checkpoint_theta.shape[1] != int(draws):
            raise ValueError(
                "Theta checkpoint draw count does not match hlt_theta_draws: "
                f"{checkpoint_theta.shape[1]} vs {draws}."
            )
        checkpoint_index = {name: idx for idx, name in enumerate(checkpoint_names)}
        missing_names = [str(name) for name in subset_names if str(name) not in checkpoint_index]
        if missing_names:
            raise ValueError(
                "Theta checkpoint does not contain every requested parameter: "
                + ", ".join(missing_names)
            )
        theta = checkpoint_theta[
            np.asarray([checkpoint_index[str(name)] for name in subset_names], dtype=np.int64),
            :,
        ]
        diagnostics.update(
            {
                "design": "checkpoint",
                "source_design": checkpoint_metadata,
                "checkpoint_path": str(Path(checkpoint_path)),
                "checkpoint_sha256": _sha256_file(checkpoint_path),
                "checkpoint_parameter_names": checkpoint_names,
                "checkpoint_projected_parameter_names": tuple(str(name) for name in subset_names),
                "actual_draws": int(theta.shape[1]),
            }
        )
        return theta, subset_idx, diagnostics

    if save_checkpoint and checkpoint_path is None:
        raise ValueError("save_checkpoint=True requires a theta checkpoint path.")

    def finalize(theta: np.ndarray) -> tuple[np.ndarray, list[int], dict[str, Any]]:
        theta = np.asarray(theta, dtype=np.float64)
        if not np.isfinite(theta).all():
            raise ValueError("HLT theta design contains non-finite values.")
        diagnostics["actual_draws"] = int(theta.shape[1])
        if save_checkpoint:
            saved = _save_hlt_theta_design_checkpoint(
                checkpoint_path,
                theta=theta,
                parameter_names=subset_names,
                metadata=diagnostics,
            )
            diagnostics.update(
                {
                    "checkpoint_path": str(saved),
                    "checkpoint_sha256": _sha256_file(saved),
                    "checkpoint_saved": True,
                }
            )
        return theta, subset_idx, diagnostics

    if design_mode == "perturbation":
        sampled_draws = int(draws) - (1 if include_reference else 0)
        columns: list[np.ndarray] = []
        if include_reference:
            columns.append(base_subset[:, None])
        theta_sampled = np.repeat(base_subset[:, None], sampled_draws, axis=1)
        if sampled_draws > 0 and perturbation != 0.0:
            grid = np.linspace(-1.0, 1.0, sampled_draws, dtype=np.float64)
            signs = np.where(np.arange(base_subset.size) % 2 == 0, 1.0, -1.0)
            theta_sampled *= 1.0 + float(perturbation) * signs[:, None] * grid[None, :]
        if sampled_draws:
            columns.append(theta_sampled)
        theta = np.concatenate(columns, axis=1)
        diagnostics["perturbation"] = float(perturbation)
        return finalize(theta)

    if design_mode in {"centered-lhs", "centered_lhs"}:
        sample_method = "lhs"
        centered = True
    else:
        sample_method = design_mode
        centered = False
    if sample_method not in {"lhs", "prior", "grid"}:
        raise ValueError(
            "hlt_theta_design must be perturbation, lhs, centered-lhs, prior, or grid; "
            f"got {design!r}."
        )

    requested_design_set = str(design_set).strip()
    if requested_design_set in {"", "auto"}:
        raise ValueError(
            "hlt_theta_design_set must be a named Python parameter set when "
            f"hlt_theta_design={design_mode!r}; use e.g. phase1_18params_narrow."
        )
    sample_count = max(0, int(draws) - (1 if include_reference else 0))
    columns: list[np.ndarray] = []
    if include_reference:
        columns.append(base_subset[:, None])
    design_summary: dict[str, Any] | None = None
    if sample_count > 0:
        sampled = sample_parameter_design(
            requested_design_set,
            method=sample_method,
            n_samples=sample_count if sample_method != "grid" else None,
            seed=int(seed),
            centered=centered,
        )
        sampled_names = tuple(str(name) for name in sampled.names)
        if sampled_names != tuple(str(name) for name in subset_names):
            raise ValueError(
                "Sampled theta design names do not match the HLT parameter subset: "
                f"sampled={sampled_names}, subset={tuple(subset_names)}."
            )
        columns.append(np.asarray(sampled.theta, dtype=np.float64))
        design_summary = {
            "method": sampled.method,
            "parameter_set": requested_design_set,
            "sample_count": int(sampled.theta.shape[1]),
            "min": np.min(sampled.theta, axis=1).tolist(),
            "max": np.max(sampled.theta, axis=1).tolist(),
        }
    theta = np.concatenate(columns, axis=1) if columns else base_subset[:, None]
    if theta.shape[1] > int(draws):
        theta = theta[:, : int(draws)]
    if theta.shape[1] != int(draws):
        raise ValueError(f"theta design produced {theta.shape[1]} draws, expected {draws}.")
    diagnostics.update(
        {
            "design_set": requested_design_set,
            "sample_method": sample_method,
            "centered": bool(centered),
            "seed": int(seed),
            "actual_draws": int(theta.shape[1]),
            "sample_summary": design_summary,
        }
    )
    return finalize(theta)


@dataclass(frozen=True)
class HLTSEPAttemptSpec:
    index: int
    shock_scale: float
    config: SEPConfig

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.index),
            "shock_scale": float(self.shock_scale),
            "periods": int(self.config.periods),
            "branching_order": int(self.config.branching_order),
            "nnodes": int(self.config.nnodes),
            "sparse_tree": bool(self.config.sparse_tree),
            "max_iter": int(self.config.max_iter),
            "tol": float(self.config.tol),
            "accept_tol": None if self.config.accept_tol is None else float(self.config.accept_tol),
            "linear_solver": str(self.config.linear_solver),
        }


def _hlt_sep_attempt_specs(args: argparse.Namespace) -> tuple[HLTSEPAttemptSpec, ...]:
    order_ladder = _parse_int_ladder(
        str(args.hlt_sep_order_ladder),
        base=int(args.sep_order),
        include_zero=bool(args.hlt_adaptive_include_order_zero),
    )
    period_spec = str(args.hlt_sep_periods_ladder).strip().lower()
    if period_spec in {"", "auto"}:
        period_ladder = tuple(
            int(x)
            for x in _unique_preserve_order(
                [int(args.sep_periods), 1] if int(args.sep_periods) != 1 else [1]
            )
        )
    else:
        period_ladder = _parse_int_ladder(period_spec, base=int(args.sep_periods))
    max_iter_ladder = _parse_int_ladder(
        str(args.hlt_sep_max_iter_ladder),
        base=int(args.sep_max_iter),
    )
    shock_scale_ladder = _parse_float_ladder(str(args.hlt_sep_shock_scale_ladder))
    specs: list[HLTSEPAttemptSpec] = []
    for order in order_ladder:
        if order < 0:
            raise ValueError(f"SEP order ladder values must be nonnegative, got {order}.")
        for periods in period_ladder:
            if periods < 1:
                raise ValueError(f"SEP period ladder values must be positive, got {periods}.")
            for shock_scale in shock_scale_ladder:
                if shock_scale < 0.0:
                    raise ValueError(f"SEP shock-scale ladder values must be nonnegative, got {shock_scale}.")
                for max_iter in max_iter_ladder:
                    if max_iter < 1:
                        raise ValueError(f"SEP max-iter ladder values must be positive, got {max_iter}.")
                    specs.append(
                        HLTSEPAttemptSpec(
                            index=len(specs),
                            shock_scale=float(shock_scale),
                            config=SEPConfig(
                                periods=int(periods),
                                branching_order=int(order),
                                nnodes=int(args.sep_nnodes),
                                shock_scale=float(args.sep_shock_scale),
                                sparse_tree=bool(args.sep_sparse_tree),
                                max_iter=int(max_iter),
                                tol=float(args.sep_tol),
                                accept_tol=float(args.sep_accept_tol),
                            ),
                        )
                    )
    if not specs:
        raise ValueError("At least one HLT SEP attempt spec is required.")
    return tuple(specs)


def _hlt_surrogate_target_vector(
    target_mode: str,
    fom_obs: np.ndarray,
    fom_state_next: np.ndarray,
    rom_obs: np.ndarray,
    rom_state_next: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mode = str(target_mode).strip().lower()
    if mode == "fom_obs":
        return fom_obs, rom_obs
    if mode == "fom_full":
        return np.concatenate([fom_obs, fom_state_next]), np.concatenate([rom_obs, rom_state_next])
    if mode == "residual_obs":
        return fom_obs - rom_obs, np.zeros_like(fom_obs)
    if mode == "residual_full":
        y_fom = np.concatenate([fom_obs, fom_state_next])
        y_rom = np.concatenate([rom_obs, rom_state_next])
        return y_fom - y_rom, np.zeros_like(y_fom)
    raise ValueError(f"Unsupported HLT target_mode {target_mode!r}.")


def _build_adaptive_hlt_sep_dataset(
    *,
    rom_predict: Any,
    sep_predict: Any,
    initial_states: np.ndarray,
    shocks: np.ndarray,
    theta: np.ndarray,
    attempt_specs: Sequence[HLTSEPAttemptSpec],
    target_mode: str,
    min_stable_periods: int,
    input_names: Sequence[str],
    output_names: Sequence[str],
    max_logged_failures: int,
) -> tuple[SurrogateDataset, dict[str, Any]]:
    """Build multi-theta HLT targets by accepting only successful SEP solves.

    The builder tries an ordered ladder of SEP attempt specs for each theta-period
    pair. If all attempts fail for a period, that theta path stops and its stable
    prefix is kept if it meets `min_stable_periods`.
    """

    theta_array = np.asarray(theta, dtype=np.float64)
    if theta_array.ndim != 2 or theta_array.shape[1] < 1:
        raise ValueError("theta must have shape (parameters, theta_draws).")
    initial_array = np.asarray(initial_states, dtype=np.float64)
    if initial_array.ndim != 2 or initial_array.shape[1] != theta_array.shape[1]:
        raise ValueError("initial_states must have shape (state_dim, theta_draws).")
    shock_array = np.asarray(shocks, dtype=np.float64)
    if shock_array.ndim != 3 or shock_array.shape[0] != theta_array.shape[1]:
        raise ValueError("shocks must have shape (theta_draws, shock_dim, periods).")
    if int(min_stable_periods) < 0:
        raise ValueError(f"min_stable_periods must be nonnegative, got {min_stable_periods}.")
    if not attempt_specs:
        raise ValueError("attempt_specs must contain at least one candidate.")

    target_mode_norm = str(target_mode).strip().lower()
    n_theta = int(theta_array.shape[1])
    periods = int(shock_array.shape[2])
    X_columns: list[np.ndarray] = []
    Y_columns: list[np.ndarray] = []
    Y_rom_columns: list[np.ndarray] = []
    theta_ids: list[int] = []
    period_ids: list[int] = []
    theta_success = np.zeros((n_theta,), dtype=bool)
    theta_stable_periods = np.zeros((n_theta,), dtype=np.int64)
    accepted_attempt_indices: list[int] = []
    accepted_orders: list[int] = []
    accepted_shock_scales: list[float] = []
    accepted_residual_norms: list[float] = []
    failure_log: list[dict[str, Any]] = []
    attempted_count = 0

    def log_failure(row: dict[str, Any]) -> None:
        if len(failure_log) < int(max_logged_failures):
            failure_log.append(row)

    for theta_idx in range(n_theta):
        theta_t = theta_array[:, theta_idx]
        state = initial_array[:, theta_idx].copy()
        period_records: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int, float, float]] = []
        for period in range(periods):
            base_shock = shock_array[theta_idx, :, period]
            accepted_record: tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                int,
                float,
                float,
                np.ndarray,
            ] | None = None
            last_error: str | None = None
            for spec in attempt_specs:
                attempted_count += 1
                shock_t = np.asarray(base_shock * float(spec.shock_scale), dtype=np.float64)
                try:
                    rom_obs, rom_state_next = rom_predict(state, shock_t, theta_t)
                    rom_obs = np.asarray(rom_obs, dtype=np.float64).reshape(-1)
                    rom_state_next = np.asarray(rom_state_next, dtype=np.float64).reshape(-1)
                    fom_obs, fom_state_next, sep_diag = sep_predict(state, shock_t, theta_t, spec.config)
                    fom_obs = np.asarray(fom_obs, dtype=np.float64).reshape(-1)
                    fom_state_next = np.asarray(fom_state_next, dtype=np.float64).reshape(-1)
                    if not (
                        np.isfinite(rom_obs).all()
                        and np.isfinite(rom_state_next).all()
                        and np.isfinite(fom_obs).all()
                        and np.isfinite(fom_state_next).all()
                    ):
                        raise RuntimeError("non-finite ROM/FOM target arrays")
                    if rom_obs.shape != fom_obs.shape:
                        raise RuntimeError(f"ROM/FOM observation shape mismatch: {rom_obs.shape} vs {fom_obs.shape}")
                    if rom_state_next.shape != fom_state_next.shape or fom_state_next.shape != state.shape:
                        raise RuntimeError(
                            "ROM/FOM state shape mismatch: "
                            f"rom={rom_state_next.shape} fom={fom_state_next.shape} state={state.shape}"
                        )
                    residual_norm = _finite_float_or_none(dict(sep_diag).get("residual_norm"))
                    residual_value = math.nan if residual_norm is None else float(residual_norm)
                    accepted_record = (
                        shock_t,
                        rom_obs,
                        rom_state_next,
                        fom_obs,
                        int(spec.index),
                        float(spec.shock_scale),
                        residual_value,
                        fom_state_next,
                    )
                    break
                except Exception as exc:
                    last_error = repr(exc)
                    log_failure(
                        {
                            "theta_index": int(theta_idx),
                            "period": int(period),
                            "candidate_index": int(spec.index),
                            "branching_order": int(spec.config.branching_order),
                            "shock_scale": float(spec.shock_scale),
                            "max_iter": int(spec.config.max_iter),
                            "error": last_error,
                        }
                    )
            if accepted_record is None:
                _progress(
                    f"theta {theta_idx}/{n_theta - 1} stopped at period {period}/{periods - 1}; "
                    f"last_error={last_error}"
                )
                break

            shock_t, rom_obs, rom_state_next, fom_obs, spec_index, used_shock_scale, residual_value, fom_state_next = accepted_record
            y, y_rom = _hlt_surrogate_target_vector(
                target_mode_norm,
                fom_obs,
                fom_state_next,
                rom_obs,
                rom_state_next,
            )
            x = np.concatenate([state, shock_t, theta_t])
            period_records.append((x, y, y_rom, int(period), spec_index, used_shock_scale, residual_value))
            state = np.asarray(fom_state_next, dtype=np.float64)

        stable = len(period_records)
        theta_stable_periods[theta_idx] = stable
        theta_success[theta_idx] = stable >= int(min_stable_periods) and stable == periods
        if stable < int(min_stable_periods):
            continue
        for x, y, y_rom, period, spec_index, used_shock_scale, residual_value in period_records:
            X_columns.append(x)
            Y_columns.append(y)
            Y_rom_columns.append(y_rom)
            theta_ids.append(theta_idx)
            period_ids.append(period)
            accepted_attempt_indices.append(spec_index)
            accepted_shock_scales.append(used_shock_scale)
            accepted_residual_norms.append(residual_value)
            accepted_orders.append(int(attempt_specs[spec_index].config.branching_order))
        _progress(
            f"theta {theta_idx}/{n_theta - 1} accepted stable_periods={stable}/{periods} "
            f"full_success={bool(theta_success[theta_idx])}"
        )

    if not X_columns:
        diagnostics = {
            "builder": "adaptive_sep",
            "status": "error",
            "attempted_count": int(attempted_count),
            "failure_log": failure_log,
            "candidate_specs": [spec.as_dict() for spec in attempt_specs],
        }
        raise ValueError("No stable surrogate-dataset samples were generated. Diagnostics: " + json.dumps(_jsonable(diagnostics)))

    dataset = SurrogateDataset(
        X=np.column_stack(X_columns),
        Y=np.column_stack(Y_columns),
        Y_rom=np.column_stack(Y_rom_columns),
        theta=theta_array,
        theta_ids=np.asarray(theta_ids, dtype=np.int64),
        period_ids=np.asarray(period_ids, dtype=np.int64),
        theta_success=theta_success,
        theta_stable_periods=theta_stable_periods,
        target_mode=target_mode_norm,
        input_names=tuple(input_names),
        output_names=tuple(output_names),
        theta_names=tuple(input_names[-theta_array.shape[0] :]) if len(input_names) >= theta_array.shape[0] else (),
    )
    accepted_attempt_array = np.asarray(accepted_attempt_indices, dtype=np.int64)
    accepted_order_array = np.asarray(accepted_orders, dtype=np.int64)
    accepted_scale_array = np.asarray(accepted_shock_scales, dtype=np.float64)
    residual_array = np.asarray(accepted_residual_norms, dtype=np.float64)
    diagnostics = {
        "builder": "adaptive_sep",
        "status": "ok",
        "candidate_specs": [spec.as_dict() for spec in attempt_specs],
        "attempted_count": int(attempted_count),
        "accepted_samples": int(dataset.n_samples),
        "fallback_samples": int(np.count_nonzero(accepted_attempt_array != 0)),
        "fallback_share": float(np.mean(accepted_attempt_array != 0)) if accepted_attempt_array.size else 0.0,
        "theta_full_success_count": int(np.count_nonzero(theta_success)),
        "theta_with_any_sample_count": int(np.count_nonzero(theta_stable_periods >= int(min_stable_periods))),
        "theta_stable_periods": theta_stable_periods.tolist(),
        "theta_success": theta_success.tolist(),
        "accepted_by_candidate": {
            str(int(idx)): int(np.count_nonzero(accepted_attempt_array == int(idx)))
            for idx in np.unique(accepted_attempt_array)
        },
        "accepted_by_branching_order": {
            str(int(order)): int(np.count_nonzero(accepted_order_array == int(order)))
            for order in np.unique(accepted_order_array)
        },
        "accepted_by_shock_scale": {
            f"{float(scale):.12g}": int(np.count_nonzero(np.isclose(accepted_scale_array, float(scale))))
            for scale in np.unique(accepted_scale_array)
        },
        "residual_norm_mean": _finite_float_or_none(np.nanmean(residual_array)) if residual_array.size else None,
        "residual_norm_max": _finite_float_or_none(np.nanmax(residual_array)) if residual_array.size else None,
        "failure_log": failure_log,
    }
    return dataset, diagnostics


def _build_batched_hlt_sep_dataset(
    *,
    model: Any,
    parameter_values_by_theta: np.ndarray,
    theta_features_by_theta: np.ndarray,
    steady_states_by_theta: np.ndarray,
    state_transition_by_theta: np.ndarray,
    shock_impact_by_theta: np.ndarray,
    initial_states: np.ndarray,
    shocks: np.ndarray,
    config: SEPConfig,
    target_mode: str,
    min_stable_periods: int,
    observable_idx: Sequence[int],
    state_idx: Sequence[int],
    input_names: Sequence[str],
    output_names: Sequence[str],
    target_device: Any,
    max_logged_failures: int,
    batch_chunk_size: int | None = None,
    verbose_progress: bool = False,
    progress_chunk_interval: int = 1,
    shifted_path_warm_start: bool = True,
    continuation_scales: Sequence[float] | None = None,
) -> tuple[SurrogateDataset, dict[str, Any]]:
    """Build HLT targets with parsed-model batched SEP solves.

    This is the fixed-shape GPU-oriented target builder. It batches all theta
    draws for a given outer period into one parsed SEP solve, then advances the
    accepted nonlinear states before the next period. It intentionally does not
    implement the adaptive fallback ladder; use ``adaptive-sep`` when per-sample
    fallback/OBC reinjection is required.
    """

    theta_parameter_matrix = np.asarray(parameter_values_by_theta, dtype=np.float64)
    theta_feature_matrix = np.asarray(theta_features_by_theta, dtype=np.float64)
    steady_matrix = np.asarray(steady_states_by_theta, dtype=np.float64)
    transition_tensor = np.asarray(state_transition_by_theta, dtype=np.float64)
    impact_tensor = np.asarray(shock_impact_by_theta, dtype=np.float64)
    initial_array = np.asarray(initial_states, dtype=np.float64)
    shock_array = np.asarray(shocks, dtype=np.float64)
    obs_idx = np.asarray(observable_idx, dtype=np.int64)
    state_index = np.asarray(state_idx, dtype=np.int64)

    if theta_parameter_matrix.ndim != 2:
        raise ValueError("parameter_values_by_theta must have shape (theta_draws, parameters).")
    n_theta = int(theta_parameter_matrix.shape[0])
    if n_theta < 1:
        raise ValueError("parameter_values_by_theta must contain at least one draw.")
    if theta_feature_matrix.ndim != 2 or theta_feature_matrix.shape[0] != n_theta:
        raise ValueError(
            "theta_features_by_theta must have shape "
            f"({n_theta}, theta_feature_dim), got {theta_feature_matrix.shape}."
        )
    if steady_matrix.shape != (n_theta, model.timings.nVars):
        raise ValueError(
            "steady_states_by_theta must have shape "
            f"({n_theta}, {model.timings.nVars}), got {steady_matrix.shape}."
        )
    if initial_array.shape != (model.timings.nVars, n_theta):
        raise ValueError(
            "initial_states must have shape "
            f"({model.timings.nVars}, {n_theta}), got {initial_array.shape}."
        )
    if shock_array.ndim != 3 or shock_array.shape[0] != n_theta or shock_array.shape[1] != model.timings.nExo:
        raise ValueError(
            "shocks must have shape "
            f"({n_theta}, {model.timings.nExo}, periods), got {shock_array.shape}."
        )
    if transition_tensor.ndim != 3 or transition_tensor.shape != (
        n_theta,
        model.timings.nVars,
        state_index.size,
    ):
        raise ValueError(
            "state_transition_by_theta must have shape "
            f"({n_theta}, {model.timings.nVars}, {state_index.size}), got {transition_tensor.shape}."
        )
    if impact_tensor.shape != (n_theta, model.timings.nVars, model.timings.nExo):
        raise ValueError(
            "shock_impact_by_theta must have shape "
            f"({n_theta}, {model.timings.nVars}, {model.timings.nExo}), got {impact_tensor.shape}."
        )
    if int(min_stable_periods) < 0:
        raise ValueError(f"min_stable_periods must be nonnegative, got {min_stable_periods}.")
    if batch_chunk_size is None or int(batch_chunk_size) <= 0:
        effective_chunk_size = n_theta
    else:
        effective_chunk_size = min(int(batch_chunk_size), n_theta)
    memory_estimate = _estimate_batched_sep_dense_memory(
        config=config,
        state_dim=int(model.timings.nVars),
        shock_dim=int(model.timings.nExo),
        total_batch_size=n_theta,
        chunk_size=effective_chunk_size,
    )
    _progress(
        "batched HLT SEP dense-memory estimate "
        f"unknowns={memory_estimate['stacked_unknowns']} "
        f"chunk={effective_chunk_size}/{n_theta} "
        f"dense_chunk_gib={memory_estimate['chunk_dense_jacobian_gib']:.3f} "
        f"rough_workspace_gib={memory_estimate['rough_chunk_workspace_gib']:.3f} "
        f"solver={config.linear_solver}"
    )

    target_mode_norm = str(target_mode).strip().lower()
    periods = int(shock_array.shape[2])
    current_states = initial_array.T.copy()
    sep_group_counts = tuple(int(value) for value in memory_estimate["group_counts"])
    shifted_warm_start_supported = all(count == 1 for count in sep_group_counts[1:])
    shifted_warm_start_enabled = bool(shifted_path_warm_start) and shifted_warm_start_supported
    previous_stacked_states = np.full(
        (n_theta, int(memory_estimate["stacked_unknowns"])),
        np.nan,
        dtype=np.float64,
    )
    warm_start_attempted_draws = 0
    warm_start_selected_draws = 0
    default_guess_selected_draws = 0
    terminal_guess_selected_draws = 0
    active = np.ones((n_theta,), dtype=bool)
    theta_stable_periods = np.zeros((n_theta,), dtype=np.int64)
    theta_success = np.zeros((n_theta,), dtype=bool)
    records_by_theta: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, int, float]]] = [
        [] for _ in range(n_theta)
    ]
    failure_log: list[dict[str, Any]] = []
    residual_values: list[float] = []
    attempted_residual_values: list[float] = []
    initial_residual_values: list[float] = []
    iteration_values: list[int] = []
    final_lambda_values: list[float] = []
    fallback_solver_draws = 0
    termination_code_counts = {
        "max_iterations": 0,
        "converged": 0,
        "line_search_failed": 0,
    }
    batched_calls = 0
    total_chunks = int(math.ceil(n_theta / effective_chunk_size))
    progress_interval = max(1, int(progress_chunk_interval))
    retry_scales = _validate_batched_sep_continuation_scales(
        continuation_scales,
        target_scale=float(config.shock_scale),
    )
    continuation_attempted_draws = 0
    continuation_rescued_draws = 0
    continuation_calls = 0
    continuation_scale_attempts = {str(float(scale)): 0 for scale in retry_scales}
    continuation_scale_accepts = {str(float(scale)): 0 for scale in retry_scales}
    continuation_scale_converged = {str(float(scale)): 0 for scale in retry_scales}

    def log_failure(row: dict[str, Any]) -> None:
        if len(failure_log) < int(max_logged_failures):
            failure_log.append(row)
            _progress(
                "batched HLT SEP failure "
                + json.dumps(_jsonable(row), sort_keys=True)
            )

    for period in range(periods):
        accepted = np.zeros((n_theta,), dtype=bool)
        residual_norm = np.full((n_theta,), math.inf, dtype=np.float64)
        initial_residual_norm = np.full((n_theta,), math.inf, dtype=np.float64)
        iterations = np.zeros((n_theta,), dtype=np.int32)
        final_lambda = np.full((n_theta,), math.nan, dtype=np.float64)
        termination_code = np.zeros((n_theta,), dtype=np.int8)
        max_residual_index = np.full((n_theta,), -1, dtype=np.int32)
        max_residual_value = np.full((n_theta,), math.nan, dtype=np.float64)
        next_states = current_states.copy()
        solve_elapsed = 0.0
        period_chunk_calls = 0
        for start in range(0, n_theta, effective_chunk_size):
            end = min(start + effective_chunk_size, n_theta)
            chunk = slice(start, end)
            if not bool(np.any(active[chunk])):
                continue
            chunk_number = start // effective_chunk_size + 1
            should_log_chunk = bool(verbose_progress) and (
                chunk_number == 1
                or chunk_number == total_chunks
                or ((chunk_number - 1) % progress_interval == 0)
            )
            if should_log_chunk:
                _progress(
                    f"batched HLT SEP period {period}/{periods - 1} "
                    f"chunk {chunk_number}/{total_chunks} starting "
                    f"theta={start}:{end} active={int(np.count_nonzero(active[chunk]))}"
                )
            deterministic = np.zeros((end - start, int(config.periods), model.timings.nExo), dtype=np.float64)
            if config.periods > 0:
                deterministic[:, 0, :] = shock_array[chunk, :, period]
                deterministic[~active[chunk], 0, :] = 0.0
            chunk_active = np.asarray(active[chunk], dtype=bool).copy()
            shifted_initial_guess = None
            if shifted_warm_start_enabled and period > 0:
                shifted_initial_guess = _shift_single_path_sep_initial_guess(
                    previous_stacked_states[chunk],
                    steady_matrix[chunk],
                    periods=int(config.periods),
                    state_dim=int(model.timings.nVars),
                )
                warm_start_attempted_draws += int(np.count_nonzero(chunk_active))
            solve_started = time.perf_counter()
            with (nullcontext() if target_device is None else jax.default_device(target_device)):
                batched_sep = solve_batched_stochastic_extended_path_model(
                    model,
                    parameter_values=theta_parameter_matrix[chunk],
                    steady_state=steady_matrix[chunk],
                    initial_state=current_states[chunk],
                    terminal_state=steady_matrix[chunk],
                    config=config,
                    deterministic_shocks=deterministic,
                    initial_guess=shifted_initial_guess,
                    fallback_to_default_initial_guess=shifted_initial_guess is not None,
                )
            _block_until_ready_tree(batched_sep)
            batched_calls += 1
            period_chunk_calls += 1
            solve_elapsed += time.perf_counter() - solve_started

            accepted[chunk] = np.asarray(batched_sep.solution.accepted, dtype=bool)
            residual_norm[chunk] = np.asarray(batched_sep.solution.residual_norm, dtype=np.float64)
            if batched_sep.solution.initial_residual_norm is not None:
                initial_residual_norm[chunk] = np.asarray(
                    batched_sep.solution.initial_residual_norm,
                    dtype=np.float64,
                )
            iterations[chunk] = np.asarray(
                batched_sep.solution.iterations,
                dtype=np.int32,
            )
            if batched_sep.solution.final_lambda is not None:
                final_lambda[chunk] = np.asarray(
                    batched_sep.solution.final_lambda,
                    dtype=np.float64,
                )
            if batched_sep.solution.termination_code is not None:
                termination_code[chunk] = np.asarray(
                    batched_sep.solution.termination_code,
                    dtype=np.int8,
                )
            if batched_sep.solution.max_residual_index is not None:
                max_residual_index[chunk] = np.asarray(
                    batched_sep.solution.max_residual_index,
                    dtype=np.int32,
                )
            if batched_sep.solution.max_residual_value is not None:
                max_residual_value[chunk] = np.asarray(
                    batched_sep.solution.max_residual_value,
                    dtype=np.float64,
                )
            fallback_solver_used = getattr(batched_sep.solution, "fallback_solver_used", None)
            if fallback_solver_used is not None:
                fallback_solver_draws += int(
                    np.count_nonzero(
                        chunk_active
                        & np.asarray(fallback_solver_used, dtype=bool)
                    )
                )
            direct_next_states = np.asarray(
                batched_sep.solution.mean_path[:, :, 1],
                dtype=np.float64,
            )
            next_states[chunk] = direct_next_states
            previous_stacked_states[chunk] = np.asarray(
                batched_sep.solution.stacked_states,
                dtype=np.float64,
            ).reshape((end - start, -1))
            failed_local = np.flatnonzero(
                chunk_active
                & (
                    ~np.asarray(batched_sep.solution.accepted, dtype=bool)
                    | ~np.isfinite(direct_next_states).all(axis=1)
                )
            )
            if retry_scales and failed_local.size:
                continuation_attempted_draws += int(failed_local.size)
                if verbose_progress:
                    failed_indices = (start + failed_local).tolist()
                    _progress(
                        f"batched HLT SEP continuation period {period}/{periods - 1} "
                        f"chunk {chunk_number}/{total_chunks} starting "
                        f"theta_indices={failed_indices} "
                        f"direct_residuals={residual_norm[failed_indices].tolist()}"
                    )
                retry_local = failed_local
                retry_guess = None
                for retry_scale in retry_scales:
                    if retry_local.size == 0:
                        break
                    retry_absolute = start + retry_local
                    retry_key = str(float(retry_scale))
                    continuation_scale_attempts[retry_key] += int(retry_local.size)
                    retry_started = time.perf_counter()
                    with (nullcontext() if target_device is None else jax.default_device(target_device)):
                        retry_sep = solve_batched_stochastic_extended_path_model(
                            model,
                            parameter_values=theta_parameter_matrix[retry_absolute],
                            steady_state=steady_matrix[retry_absolute],
                            initial_state=current_states[retry_absolute],
                            terminal_state=steady_matrix[retry_absolute],
                            config=replace(config, shock_scale=float(retry_scale)),
                            deterministic_shocks=deterministic[retry_local],
                            initial_guess=retry_guess,
                            fallback_to_default_initial_guess=retry_guess is not None,
                        )
                    _block_until_ready_tree(retry_sep)
                    retry_elapsed = time.perf_counter() - retry_started
                    solve_elapsed += retry_elapsed
                    batched_calls += 1
                    period_chunk_calls += 1
                    continuation_calls += 1

                    retry_accepted = np.asarray(retry_sep.solution.accepted, dtype=bool)
                    retry_converged = np.asarray(retry_sep.solution.converged, dtype=bool)
                    retry_next = np.asarray(
                        retry_sep.solution.mean_path[:, :, 1],
                        dtype=np.float64,
                    )
                    retry_stacked = np.asarray(
                        retry_sep.solution.stacked_states,
                        dtype=np.float64,
                    ).reshape((retry_local.size, -1))
                    retry_finite = np.isfinite(retry_next).all(axis=1)
                    retry_accepted_finite = retry_accepted & retry_finite
                    retry_converged_finite = retry_converged & retry_finite
                    continuation_scale_accepts[retry_key] += int(
                        np.count_nonzero(retry_accepted_finite)
                    )
                    continuation_scale_converged[retry_key] += int(
                        np.count_nonzero(retry_converged_finite)
                    )
                    final_retry_scale = math.isclose(
                        float(retry_scale),
                        float(config.shock_scale),
                        rel_tol=0.0,
                        abs_tol=1.0e-12,
                    )
                    retry_ok = (
                        retry_accepted_finite
                        if final_retry_scale
                        else retry_converged_finite
                    )
                    _progress(
                        f"batched HLT SEP continuation period {period}/{periods - 1} "
                        f"chunk {chunk_number}/{total_chunks} scale={float(retry_scale)} "
                        f"accepted={int(np.count_nonzero(retry_accepted_finite))}/{retry_local.size} "
                        f"converged={int(np.count_nonzero(retry_converged_finite))}/{retry_local.size} "
                        f"residual_max={np.max(np.asarray(retry_sep.solution.residual_norm)):.6g} "
                        f"elapsed={retry_elapsed:.3f}s"
                    )

                    if final_retry_scale:
                        rescued_absolute = retry_absolute[retry_ok]
                        rescued_rows = np.flatnonzero(retry_ok)
                        continuation_rescued_draws += int(rescued_rows.size)
                        if rescued_rows.size:
                            accepted[rescued_absolute] = True
                            residual_norm[rescued_absolute] = np.asarray(
                                retry_sep.solution.residual_norm,
                                dtype=np.float64,
                            )[rescued_rows]
                            if retry_sep.solution.initial_residual_norm is not None:
                                initial_residual_norm[rescued_absolute] = np.asarray(
                                    retry_sep.solution.initial_residual_norm,
                                    dtype=np.float64,
                                )[rescued_rows]
                            iterations[rescued_absolute] = np.asarray(
                                retry_sep.solution.iterations,
                                dtype=np.int32,
                            )[rescued_rows]
                            if retry_sep.solution.final_lambda is not None:
                                final_lambda[rescued_absolute] = np.asarray(
                                    retry_sep.solution.final_lambda,
                                    dtype=np.float64,
                                )[rescued_rows]
                            if retry_sep.solution.termination_code is not None:
                                termination_code[rescued_absolute] = np.asarray(
                                    retry_sep.solution.termination_code,
                                    dtype=np.int8,
                                )[rescued_rows]
                            if retry_sep.solution.max_residual_index is not None:
                                max_residual_index[rescued_absolute] = np.asarray(
                                    retry_sep.solution.max_residual_index,
                                    dtype=np.int32,
                                )[rescued_rows]
                            if retry_sep.solution.max_residual_value is not None:
                                max_residual_value[rescued_absolute] = np.asarray(
                                    retry_sep.solution.max_residual_value,
                                    dtype=np.float64,
                                )[rescued_rows]
                            next_states[rescued_absolute] = retry_next[rescued_rows]
                            previous_stacked_states[rescued_absolute] = retry_stacked[rescued_rows]
                        break

                    retry_local = retry_local[retry_ok]
                    retry_guess = retry_stacked[retry_ok]
            if shifted_initial_guess is not None:
                guess_source = np.asarray(
                    batched_sep.solution.initial_guess_source,
                    dtype=np.int8,
                )
                warm_start_selected_draws += int(
                    np.count_nonzero(chunk_active & (guess_source == 1))
                )
                default_guess_selected_draws += int(
                    np.count_nonzero(chunk_active & (guess_source == 2))
                )
                terminal_guess_selected_draws += int(
                    np.count_nonzero(chunk_active & (guess_source == 0))
                )
            if should_log_chunk:
                chunk_residuals = residual_norm[chunk]
                chunk_summary = _finite_quantile_summary(chunk_residuals)
                active_count = int(np.count_nonzero(active[chunk]))
                accepted_count = int(np.count_nonzero(accepted[chunk] & active[chunk]))
                _progress(
                    f"batched HLT SEP period {period}/{periods - 1} "
                    f"chunk {chunk_number}/{total_chunks} finished "
                    f"accepted={accepted_count}/{active_count} "
                    f"elapsed={time.perf_counter() - solve_started:.3f}s "
                    f"residual_p50={chunk_summary['p50']} "
                    f"residual_p90={chunk_summary['p90']} "
                    f"residual_max={chunk_summary['max']}"
                )
        finite_next = np.isfinite(next_states).all(axis=1)
        accepted_this = active & accepted & finite_next
        period_attempted_residuals = residual_norm[active & np.isfinite(residual_norm)]
        if period_attempted_residuals.size:
            attempted_residual_values.extend(float(value) for value in period_attempted_residuals)
        initial_residual_values.extend(
            float(value)
            for value in initial_residual_norm[active & np.isfinite(initial_residual_norm)]
        )
        iteration_values.extend(int(value) for value in iterations[active])
        final_lambda_values.extend(
            float(value) for value in final_lambda[active & np.isfinite(final_lambda)]
        )
        for code, label in (
            (0, "max_iterations"),
            (1, "converged"),
            (2, "line_search_failed"),
        ):
            termination_code_counts[label] += int(
                np.count_nonzero(active & (termination_code == code))
            )

        shocks_t = shock_array[:, :, period]
        state_dev = current_states[:, state_index] - steady_matrix[:, state_index]
        rom_state_next = (
            steady_matrix
            + np.einsum("bij,bj->bi", transition_tensor, state_dev)
            + np.einsum("bij,bj->bi", impact_tensor, shocks_t)
        )
        rom_finite = np.isfinite(rom_state_next).all(axis=1)
        accepted_this = accepted_this & rom_finite

        for theta_idx in range(n_theta):
            if not active[theta_idx]:
                continue
            residual_value = float(residual_norm[theta_idx]) if np.isfinite(residual_norm[theta_idx]) else math.inf
            if not accepted_this[theta_idx]:
                active[theta_idx] = False
                log_failure(
                    {
                        "theta_index": int(theta_idx),
                        "period": int(period),
                        "branching_order": int(config.branching_order),
                        "shock_scale": float(config.shock_scale),
                        "max_iter": int(config.max_iter),
                        "iterations": int(iterations[theta_idx]),
                        "initial_residual_norm": _finite_float_or_none(
                            initial_residual_norm[theta_idx]
                        ),
                        "residual_norm": _finite_float_or_none(residual_value),
                        "final_lambda": _finite_float_or_none(final_lambda[theta_idx]),
                        "max_residual_index": int(max_residual_index[theta_idx]),
                        "max_residual_value": _finite_float_or_none(
                            max_residual_value[theta_idx]
                        ),
                        "termination": {
                            0: "max_iterations",
                            1: "converged",
                            2: "line_search_failed",
                        }.get(int(termination_code[theta_idx]), "unknown"),
                        "accepted": bool(accepted[theta_idx]),
                        "finite_next_state": bool(finite_next[theta_idx]),
                        "finite_rom_state": bool(rom_finite[theta_idx]),
                    }
                )
                continue
            fom_state_next = next_states[theta_idx]
            fom_obs = fom_state_next[obs_idx]
            rom_obs = rom_state_next[theta_idx, obs_idx]
            y, y_rom = _hlt_surrogate_target_vector(
                target_mode_norm,
                fom_obs,
                fom_state_next,
                rom_obs,
                rom_state_next[theta_idx],
            )
            x = np.concatenate([current_states[theta_idx], shocks_t[theta_idx], theta_feature_matrix[theta_idx]])
            records_by_theta[theta_idx].append((x, y, y_rom, int(period), residual_value))
            residual_values.append(residual_value)
            theta_stable_periods[theta_idx] += 1

        current_states = np.where(accepted_this[:, None], next_states, current_states)
        active = active & accepted_this
        _progress(
            f"batched HLT SEP period {period}/{periods - 1} "
            f"accepted={int(np.count_nonzero(accepted_this))}/{n_theta} "
            f"chunks={period_chunk_calls} chunk_size={effective_chunk_size} "
            f"elapsed={solve_elapsed:.3f}s"
        )

    theta_success = theta_stable_periods == periods
    X_columns: list[np.ndarray] = []
    Y_columns: list[np.ndarray] = []
    Y_rom_columns: list[np.ndarray] = []
    theta_ids: list[int] = []
    period_ids: list[int] = []
    accepted_residual_norms: list[float] = []
    for theta_idx, records in enumerate(records_by_theta):
        stable = int(theta_stable_periods[theta_idx])
        if stable < int(min_stable_periods):
            continue
        for x, y, y_rom, period, residual_value in records:
            X_columns.append(x)
            Y_columns.append(y)
            Y_rom_columns.append(y_rom)
            theta_ids.append(theta_idx)
            period_ids.append(period)
            accepted_residual_norms.append(residual_value)

    if not X_columns:
        diagnostics = {
            "builder": "batched_sep",
            "status": "error",
            "batched_calls": int(batched_calls),
            "batch_chunk_size": int(effective_chunk_size),
            "memory_estimate": memory_estimate,
            "failure_log": failure_log,
            "continuation": {
                "enabled": bool(retry_scales),
                "unit": "theta_period",
                "scales": [float(scale) for scale in retry_scales],
                "attempted_draws": int(continuation_attempted_draws),
                "rescued_draws": int(continuation_rescued_draws),
                "calls": int(continuation_calls),
                "attempts_by_scale": continuation_scale_attempts,
                "accepted_by_scale": continuation_scale_accepts,
                "converged_by_scale": continuation_scale_converged,
            },
            "shifted_path_warm_start": {
                "requested": bool(shifted_path_warm_start),
                "supported": bool(shifted_warm_start_supported),
                "enabled": bool(shifted_warm_start_enabled),
                "attempted_draws": int(warm_start_attempted_draws),
                "shifted_selected_draws": int(warm_start_selected_draws),
                "default_selected_draws": int(default_guess_selected_draws),
                "terminal_selected_draws": int(terminal_guess_selected_draws),
            },
            "attempted_residual_summary": _finite_quantile_summary(attempted_residual_values),
            "initial_residual_summary": _finite_quantile_summary(initial_residual_values),
            "iteration_summary": _finite_quantile_summary(iteration_values),
            "final_lambda_summary": _finite_quantile_summary(final_lambda_values),
            "termination_code_counts": termination_code_counts,
            "sep_config": {
                "periods": int(config.periods),
                "branching_order": int(config.branching_order),
                "nnodes": int(config.nnodes),
                "shock_scale": float(config.shock_scale),
                "sparse_tree": bool(config.sparse_tree),
                "max_iter": int(config.max_iter),
                "tol": float(config.tol),
                "accept_tol": None if config.accept_tol is None else float(config.accept_tol),
                "linear_solver": str(config.linear_solver),
                "fallback_solver": config.fallback_solver,
                "fallback_solver_draws": int(fallback_solver_draws),
                "stall_iters": int(config.stall_iters),
                "line_search_norm": str(config.line_search_norm),
                "positive_state_indices": [
                    int(index) for index in config.positive_state_indices
                ],
                "batch_chunk_size": int(effective_chunk_size),
            },
        }
        raise ValueError("No batched SEP surrogate-dataset samples were generated. Diagnostics: " + json.dumps(_jsonable(diagnostics)))

    dataset = SurrogateDataset(
        X=np.column_stack(X_columns),
        Y=np.column_stack(Y_columns),
        Y_rom=np.column_stack(Y_rom_columns),
        theta=theta_feature_matrix.T,
        theta_ids=np.asarray(theta_ids, dtype=np.int64),
        period_ids=np.asarray(period_ids, dtype=np.int64),
        theta_success=theta_success,
        theta_stable_periods=theta_stable_periods,
        target_mode=target_mode_norm,
        input_names=tuple(input_names),
        output_names=tuple(output_names),
        theta_names=tuple(input_names[-theta_feature_matrix.shape[1] :])
        if len(input_names) >= theta_feature_matrix.shape[1]
        else (),
    )
    residual_array = np.asarray(accepted_residual_norms, dtype=np.float64)
    diagnostics = {
        "builder": "batched_sep",
        "status": "ok",
        "batched_calls": int(batched_calls),
        "batch_chunk_size": int(effective_chunk_size),
        "memory_estimate": memory_estimate,
        "attempted_count": int(n_theta * periods),
        "accepted_samples": int(dataset.n_samples),
        "fallback_samples": 0,
        "fallback_share": 0.0,
        "linear_solver_fallback_draws": int(fallback_solver_draws),
        "theta_full_success_count": int(np.count_nonzero(theta_success)),
        "theta_with_any_sample_count": int(np.count_nonzero(theta_stable_periods >= int(min_stable_periods))),
        "theta_stable_periods": theta_stable_periods.tolist(),
        "theta_success": theta_success.tolist(),
        "accepted_by_branching_order": {str(int(config.branching_order)): int(dataset.n_samples)},
        "residual_norm_mean": _finite_float_or_none(np.nanmean(residual_array)) if residual_array.size else None,
        "residual_norm_max": _finite_float_or_none(np.nanmax(residual_array)) if residual_array.size else None,
        "attempted_residual_summary": _finite_quantile_summary(attempted_residual_values),
        "initial_residual_summary": _finite_quantile_summary(initial_residual_values),
        "iteration_summary": _finite_quantile_summary(iteration_values),
        "final_lambda_summary": _finite_quantile_summary(final_lambda_values),
        "termination_code_counts": termination_code_counts,
        "failure_log": failure_log,
        "continuation": {
            "enabled": bool(retry_scales),
            "unit": "theta_period",
            "scales": [float(scale) for scale in retry_scales],
            "attempted_draws": int(continuation_attempted_draws),
            "rescued_draws": int(continuation_rescued_draws),
            "calls": int(continuation_calls),
            "attempts_by_scale": continuation_scale_attempts,
            "accepted_by_scale": continuation_scale_accepts,
            "converged_by_scale": continuation_scale_converged,
        },
        "shifted_path_warm_start": {
            "requested": bool(shifted_path_warm_start),
            "supported": bool(shifted_warm_start_supported),
            "enabled": bool(shifted_warm_start_enabled),
            "method": "shift_previous_single_path_and_append_terminal",
            "selection_rule": "minimum_finite_initial_residual_among_shifted_default_and_terminal",
            "attempted_draws": int(warm_start_attempted_draws),
            "shifted_selected_draws": int(warm_start_selected_draws),
            "default_selected_draws": int(default_guess_selected_draws),
            "terminal_selected_draws": int(terminal_guess_selected_draws),
        },
        "sep_config": {
            "periods": int(config.periods),
            "branching_order": int(config.branching_order),
            "nnodes": int(config.nnodes),
            "shock_scale": float(config.shock_scale),
            "sparse_tree": bool(config.sparse_tree),
            "max_iter": int(config.max_iter),
            "tol": float(config.tol),
            "accept_tol": None if config.accept_tol is None else float(config.accept_tol),
            "linear_solver": str(config.linear_solver),
            "fallback_solver": config.fallback_solver,
            "stall_iters": int(config.stall_iters),
            "line_search_norm": str(config.line_search_norm),
            "positive_state_indices": [int(index) for index in config.positive_state_indices],
            "batch_chunk_size": int(effective_chunk_size),
        },
        "caveat": (
            "Batched SEP target generation uses one fixed SEP configuration and "
            "does not run the adaptive fallback ladder or auxiliary OBC-shock reinjection. "
            "It may be chunked by theta draw to fit dense SEP Jacobians into GPU memory."
        ),
    }
    return dataset, diagnostics


def _build_grid_batched_hlt_sep_arrays(
    *,
    model: Any,
    parameter_values_by_theta: np.ndarray,
    theta_features_by_theta: np.ndarray,
    steady_states_by_theta: np.ndarray,
    state_transition_by_theta: np.ndarray,
    shock_impact_by_theta: np.ndarray,
    initial_states: np.ndarray,
    shocks: np.ndarray,
    config: SEPConfig,
    target_mode: str,
    min_stable_periods: int,
    observable_idx: Sequence[int],
    state_idx: Sequence[int],
    target_device: Any,
    batch_chunk_size: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build HLT targets from a ROM-generated adaptive grid using batched SEP.

    This path changes the parallelization axis from "theta path period" to
    independent ``(theta, state, shock)`` support points. The grid is generated
    by rolling the ROM forward, then every support point is labeled by a batched
    SEP solve. The output remains a fixed-shape JAX array object with masks, so
    the ResNN trainer can stay on the selected JAX device.
    """

    theta_parameter_matrix = np.asarray(parameter_values_by_theta, dtype=np.float64)
    theta_feature_matrix = np.asarray(theta_features_by_theta, dtype=np.float64)
    steady_matrix = np.asarray(steady_states_by_theta, dtype=np.float64)
    transition_tensor = np.asarray(state_transition_by_theta, dtype=np.float64)
    impact_tensor = np.asarray(shock_impact_by_theta, dtype=np.float64)
    initial_array = np.asarray(initial_states, dtype=np.float64)
    shock_array = np.asarray(shocks, dtype=np.float64)
    obs_idx = np.asarray(observable_idx, dtype=np.int64)
    state_index = np.asarray(state_idx, dtype=np.int64)

    n_theta = int(theta_parameter_matrix.shape[0])
    periods = int(shock_array.shape[2])
    feature_columns: list[np.ndarray] = []
    full_parameter_rows: list[np.ndarray] = []
    steady_rows: list[np.ndarray] = []
    steady_reference_rows: list[np.ndarray] = []
    rom_obs_rows: list[np.ndarray] = []
    rom_next_rows: list[np.ndarray] = []
    theta_ids: list[int] = []
    period_ids: list[int] = []

    for theta_idx in range(n_theta):
        state = initial_array[:, theta_idx].copy()
        for period in range(periods):
            shock_t = shock_array[theta_idx, :, period]
            state_dev = state[state_index] - steady_matrix[theta_idx, state_index]
            rom_next = (
                steady_matrix[theta_idx]
                + _mv(transition_tensor[theta_idx], state_dev)
                + _mv(impact_tensor[theta_idx], shock_t)
            )
            if not np.isfinite(rom_next).all():
                rom_next = steady_matrix[theta_idx].copy()
            feature_columns.append(np.concatenate([state, shock_t, theta_feature_matrix[theta_idx]]))
            full_parameter_rows.append(theta_parameter_matrix[theta_idx])
            steady_rows.append(steady_matrix[theta_idx])
            steady_reference_rows.append(model._steady_reference_values(steady_matrix[theta_idx]))
            rom_next_rows.append(rom_next)
            rom_obs_rows.append(rom_next[obs_idx])
            theta_ids.append(theta_idx)
            period_ids.append(period)
            state = rom_next

    if not feature_columns:
        raise ValueError("HLT grid-batched SEP target generation received an empty ROM grid.")

    feature_grid = np.column_stack(feature_columns)
    full_parameter_matrix = np.asarray(full_parameter_rows, dtype=np.float64)
    steady_sample_matrix = np.asarray(steady_rows, dtype=np.float64)
    steady_reference_matrix = np.asarray(steady_reference_rows, dtype=np.float64)
    rom_obs_matrix = np.asarray(rom_obs_rows, dtype=np.float64)
    rom_next_matrix = np.asarray(rom_next_rows, dtype=np.float64)
    total_points = int(feature_grid.shape[1])
    if batch_chunk_size is None or int(batch_chunk_size) <= 0:
        effective_chunk_size = total_points
    else:
        effective_chunk_size = min(int(batch_chunk_size), total_points)
    memory_estimate = _estimate_batched_sep_dense_memory(
        config=config,
        state_dim=int(model.timings.nVars),
        shock_dim=int(model.timings.nExo),
        total_batch_size=total_points,
        chunk_size=effective_chunk_size,
    )
    _progress(
        "grid-batched HLT SEP dense-memory estimate "
        f"points={total_points} unknowns={memory_estimate['stacked_unknowns']} "
        f"chunk={effective_chunk_size}/{total_points} "
        f"dense_chunk_gib={memory_estimate['chunk_dense_jacobian_gib']:.3f} "
        f"rough_workspace_gib={memory_estimate['rough_chunk_workspace_gib']:.3f} "
        f"solver={config.linear_solver}"
    )

    def rom_predict_unused(_state: Any, _shock_t: Any, _theta_t: Any) -> tuple[np.ndarray, np.ndarray]:
        raise RuntimeError("grid-batched HLT SEP uses precomputed ROM targets.")

    def conditional_residual(
        lag_state: jax.Array,
        current_state: jax.Array,
        lead_state: jax.Array,
        current_shock: jax.Array,
        params: object,
    ) -> jax.Array:
        parameter_values_one, steady_reference_values_one = params
        return model._evaluate_dynamic_residual_with_context(
            lag_state,
            current_state,
            lead_state,
            current_shock,
            parameter_values=parameter_values_one,
            steady_reference_values=steady_reference_values_one,
        )

    solve_context = nullcontext() if target_device is None else jax.default_device(target_device)
    started = time.perf_counter()
    with solve_context:
        arrays, diagnostics = build_surrogate_residual_arrays_from_batched_sep_feature_grid_jax(
            rom_predict_unused,
            conditional_residual,
            feature_grid,
            state_dim=int(model.timings.nVars),
            shock_dim=int(model.timings.nExo),
            terminal_state=steady_sample_matrix,
            config=config,
            observable_indices=obs_idx,
            target_mode=target_mode,
            min_successful_samples=1,
            min_stable_periods=min_stable_periods,
            params=(
                jnp.asarray(full_parameter_matrix, dtype=jnp.float64),
                jnp.asarray(steady_reference_matrix, dtype=jnp.float64),
            ),
            params_batched=True,
            rom_obs=rom_obs_matrix,
            rom_state_next=rom_next_matrix,
            chunk_size=effective_chunk_size,
        )
    _block_until_ready_tree(arrays)
    elapsed = time.perf_counter() - started
    arrays = arrays._replace(period_ids=jnp.asarray(period_ids, dtype=jnp.int32))
    diagnostics = {
        **diagnostics,
        "builder": "grid_batched_sep",
        "status": "ok",
        "elapsed_s": float(elapsed),
        "grid_point_count": total_points,
        "theta_draws": n_theta,
        "periods": periods,
        "batch_chunk_size": int(effective_chunk_size),
        "memory_estimate": memory_estimate,
        "theta_ids_original": theta_ids,
        "period_ids_original": period_ids,
        "fallback_samples": 0,
        "fallback_share": 0.0,
        "theta_full_success_count": None,
        "theta_full_success_applicable": False,
        "target_success_unit": "independent_grid_point",
        "accepted_by_branching_order": {
            str(int(config.branching_order)): int(diagnostics.get("accepted_samples", 0))
        },
        "sep_config": {
            "periods": int(config.periods),
            "branching_order": int(config.branching_order),
            "nnodes": int(config.nnodes),
            "shock_scale": float(config.shock_scale),
            "sparse_tree": bool(config.sparse_tree),
            "max_iter": int(config.max_iter),
            "tol": float(config.tol),
            "accept_tol": None if config.accept_tol is None else float(config.accept_tol),
            "linear_solver": str(config.linear_solver),
            "line_search_norm": str(config.line_search_norm),
            "positive_state_indices": [int(index) for index in config.positive_state_indices],
            "batch_chunk_size": int(effective_chunk_size),
        },
        "caveat": (
            "Grid-batched SEP labels independent ROM-generated support points. "
            "It intentionally does not advance the grid with FOM states; the goal "
            "is high-throughput adaptive-grid target generation around the ROM/HMC "
            "support."
        ),
    }
    return arrays, diagnostics


def run_hlt_fixed_steady_state_profile(args: argparse.Namespace) -> dict[str, Any]:
    """Run the actual HLT model through a tiny ROM/FOM surrogate path.

    This is intentionally a smoke/profile mode. It verifies that the parsed HLT
    model, first-order ROM, SEP FOM target generation, JAX surrogate training,
    and trained-surrogate likelihood evaluation compose on the selected device.
    Use ``--hlt-steady-state-mode solve`` to require parameter-specific steady
    states; the default fixed-reference mode is a conservative stability check.
    """

    if args.hlt_max_hmc_r_hat is not None and float(args.hlt_max_hmc_r_hat) < 1.0:
        raise ValueError("hlt_max_hmc_r_hat must be at least 1.0 when provided.")
    for field in ("hlt_min_hmc_bulk_ess", "hlt_min_hmc_tail_ess"):
        value = getattr(args, field)
        if value is not None and float(value) <= 0.0:
            raise ValueError(f"{field} must be positive when provided.")

    _progress(
        "starting actual-HLT fixed-SS profile "
        f"device={args.device} theta_draws={args.hlt_theta_draws} "
        f"parameter_set={args.hlt_parameter_set}"
    )
    target_device = None if args.device == "auto" else resolve_jax_device(args.device)
    case = _load_hlt_payload_case(args)
    likelihood_window = _hlt_likelihood_window(
        case, int(args.hlt_likelihood_periods),
        require_full=bool(getattr(args, "hlt_require_likelihood_periods", False)),
    )
    model_source = Path(args.hlt_model_source)
    model_sha256 = _sha256_file(model_source)
    started = time.perf_counter()
    model = parse_macro_model(model_source.read_text(encoding="utf-8"))
    parse_s = time.perf_counter() - started
    _progress(f"parsed HLT model in {parse_s:.3f}s")
    model_name = str(model.name)
    _validate_gali_standardized_innovations(model, case)
    result_kind = (
        "actual_nonlinear_gali_surrogate_pipeline"
        if model_name == "Gali_2015_chapter_3_nonlinear"
        else "actual_hlt_surrogate_pipeline"
    )
    preflight_kind = (
        "actual_nonlinear_gali_runtime_preflight"
        if model_name == "Gali_2015_chapter_3_nonlinear"
        else "actual_hlt_runtime_preflight"
    )

    reference_steady_state = np.asarray(case["reference_steady_state"], dtype=np.float64)
    base_parameters = np.asarray(model.parameter_values, dtype=np.float64)
    parameter_subset = list(_select_hlt_parameter_subset(model, case, str(args.hlt_parameter_set)))
    excluded_parameter_names = {
        name.strip()
        for name in str(args.hlt_exclude_parameter_names).split(",")
        if name.strip()
    }
    unknown_exclusions = sorted(excluded_parameter_names.difference(model.parameter_names))
    if unknown_exclusions:
        raise ValueError(
            "hlt_exclude_parameter_names contains names absent from the parsed model: "
            + ", ".join(unknown_exclusions)
        )
    parameter_subset = [name for name in parameter_subset if name not in excluded_parameter_names]
    if not parameter_subset:
        raise ValueError("hlt_exclude_parameter_names removed every estimated HLT parameter.")
    theta, subset_idx, theta_design_diagnostics = _make_hlt_theta_design(
        base_parameters=base_parameters,
        parameter_names=model.parameter_names,
        subset_names=parameter_subset,
        draws=int(args.hlt_theta_draws),
        perturbation=float(args.hlt_parameter_perturbation),
        design=str(args.hlt_theta_design),
        design_set=str(args.hlt_theta_design_set),
        seed=int(args.seed),
        include_reference=bool(args.hlt_theta_include_reference),
        checkpoint_path=args.hlt_theta_design_checkpoint_path,
        reuse_checkpoint=bool(args.hlt_reuse_theta_design_checkpoint),
        save_checkpoint=bool(args.hlt_save_theta_design_checkpoint),
    )
    theta_design_total_draws = int(theta.shape[1])
    selected_original_indices = tuple(
        int(part.strip())
        for part in str(args.hlt_theta_original_indices).split(",")
        if part.strip()
    )
    if selected_original_indices:
        if len(set(selected_original_indices)) != len(selected_original_indices):
            raise ValueError("hlt_theta_original_indices must not contain duplicates.")
        invalid_indices = [
            index
            for index in selected_original_indices
            if index < 0 or index >= theta_design_total_draws
        ]
        if invalid_indices:
            raise ValueError(
                "hlt_theta_original_indices contains out-of-range values for a design with "
                f"{theta_design_total_draws} draws: {invalid_indices}."
            )
        theta_original_indices = np.asarray(selected_original_indices, dtype=np.int64)
        theta = theta[:, theta_original_indices]
    else:
        theta_original_indices = np.arange(theta_design_total_draws, dtype=np.int64)
    theta_design_diagnostics.update(
        {
            "design_total_draws": theta_design_total_draws,
            "selected_original_indices": theta_original_indices.tolist(),
            "selected_draws": int(theta.shape[1]),
        }
    )
    original_theta_draws = int(theta.shape[1])

    periods = int(args.hlt_periods)
    shock_dim = int(model.timings.nExo)
    shocks = np.zeros((theta.shape[1], shock_dim, periods), dtype=np.float64)
    if shock_dim > 0 and periods > 0:
        shocks[:, 0, 0] = float(args.hlt_shock_scale)
    if shock_dim > 1 and periods > 1:
        shocks[:, 1, 1] = -0.5 * float(args.hlt_shock_scale)

    observables = [str(name) for name in case["observables"]]
    observable_idx = [model.timings.var.index(name) for name in observables]
    state_idx = np.asarray(model.timings.past_not_future_and_mixed_idx, dtype=np.int64)
    sep_config = SEPConfig(
        periods=int(args.sep_periods),
        branching_order=int(args.sep_order),
        nnodes=int(args.sep_nnodes),
        shock_scale=float(args.sep_shock_scale),
        sparse_tree=bool(args.sep_sparse_tree),
        max_iter=int(args.sep_max_iter),
        tol=float(args.sep_tol),
        accept_tol=float(args.sep_accept_tol),
        linear_solver=str(args.sep_linear_solver),
        fallback_solver=(
            None if str(args.sep_fallback_solver).strip().lower() == "none" else str(args.sep_fallback_solver)
        ),
        stall_iters=int(args.sep_stall_iters),
        line_search=bool(args.sep_line_search),
        line_search_norm=str(args.sep_line_search_norm),
        positive_state_indices=_parse_sep_positive_state_indices(
            args.sep_positive_state_names,
            state_names=model.timings.var,
        ),
    )
    steady_state_mode = str(args.hlt_steady_state_mode).strip().lower()
    if steady_state_mode not in {"fixed-reference", "solve", "solve-or-reference"}:
        raise ValueError(
            "hlt_steady_state_mode must be 'fixed-reference', 'solve', or "
            f"'solve-or-reference', got {args.hlt_steady_state_mode!r}."
        )

    def full_parameters(theta_t: Any) -> np.ndarray:
        values = base_parameters.copy()
        values[subset_idx] = np.asarray(theta_t, dtype=np.float64)
        return model._refresh_parameter_definitions(values)

    first_order_s = 0.0
    steady_state_s = 0.0
    runtime_cache: dict[tuple[float, ...], dict[str, Any]] = {}
    steady_state_diagnostics: list[dict[str, Any]] = []

    def theta_key(theta_t: Any) -> tuple[float, ...]:
        theta_arr = np.asarray(theta_t, dtype=np.float64).reshape(-1)
        return tuple(float(x) for x in np.round(theta_arr, 14))

    def runtime_for_theta(theta_t: Any, *, theta_index: int | None = None) -> dict[str, Any]:
        nonlocal first_order_s, steady_state_s
        theta_arr = np.asarray(theta_t, dtype=np.float64).reshape(-1)
        key = theta_key(theta_arr)
        cached = runtime_cache.get(key)
        if cached is not None:
            return cached
        theta_label = "unknown" if theta_index is None else str(theta_index)
        _progress(f"preparing runtime for theta {theta_label}/{theta.shape[1] - 1}")

        parameter_values = full_parameters(theta_arr)
        steady_state = reference_steady_state.copy()
        ss_status = "fixed_reference"
        ss_converged: bool | None = None
        ss_iterations: int | None = None
        ss_residual_norm: float | None = None
        ss_error: str | None = None
        ss_elapsed = 0.0
        parameter_values_resolved = False
        parameter_values_max_abs_raw_delta = 0.0

        if steady_state_mode != "fixed-reference":
            ss_started = time.perf_counter()
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    steady_state_result = model.solve_steady_state(
                        parameter_values=parameter_values,
                        initial_guess=reference_steady_state,
                        tol=float(args.hlt_steady_state_tol),
                        max_iter=int(args.hlt_steady_state_max_iter),
                    )
                ss_elapsed = time.perf_counter() - ss_started
                ss_converged = bool(steady_state_result.converged)
                ss_iterations = int(steady_state_result.iterations)
                ss_residual_norm = _finite_float_or_none(steady_state_result.residual_norm)
                candidate = np.asarray(steady_state_result.steady_state, dtype=np.float64)
                if ss_converged and np.isfinite(candidate).all():
                    steady_state = candidate
                    (
                        parameter_values,
                        parameter_values_resolved,
                        parameter_values_max_abs_raw_delta,
                    ) = _hlt_runtime_parameters_from_steady_state_result(
                        parameter_values,
                        steady_state_result,
                    )
                    ss_status = "solved"
                elif steady_state_mode == "solve":
                    raise RuntimeError(
                        "HLT steady-state solve failed "
                        f"(converged={ss_converged}, residual={steady_state_result.residual_norm})."
                    )
                else:
                    ss_status = "fallback_reference"
            except Exception as exc:
                ss_elapsed = time.perf_counter() - ss_started
                ss_error = repr(exc)
                if steady_state_mode == "solve":
                    raise
                ss_status = "fallback_reference_error"
        steady_state_s += ss_elapsed
        if steady_state_mode != "fixed-reference":
            _progress(
                f"steady-state theta {theta_label} status={ss_status} "
                f"elapsed={ss_elapsed:.3f}s residual={ss_residual_norm}"
            )

        first_order_started = time.perf_counter()
        first_order = model.solve_first_order(
            parameter_values=parameter_values,
            steady_state=steady_state,
            qme_algorithm=str(args.hlt_first_order_qme_algorithm),
        )
        first_order_elapsed = time.perf_counter() - first_order_started
        first_order_s += first_order_elapsed
        state_transition = np.asarray(first_order.solution.state_transition, dtype=np.float64)
        shock_impact = np.asarray(first_order.solution.shock_impact, dtype=np.float64)
        if not first_order.solution.converged:
            raise RuntimeError("HLT first-order ROM did not converge.")
        if not np.isfinite(state_transition).all() or not np.isfinite(shock_impact).all():
            raise RuntimeError("HLT first-order ROM contains non-finite matrices.")
        _progress(
            f"first-order theta {theta_label} elapsed={first_order_elapsed:.3f}s "
            f"cumulative_first_order={first_order_s:.3f}s"
        )

        runtime = {
            "parameter_values": parameter_values,
            "steady_state": steady_state,
            "state_transition": state_transition,
            "shock_impact": shock_impact,
            "steady_state_status": ss_status,
            "steady_state_converged": ss_converged,
            "steady_state_residual_norm": ss_residual_norm,
            "parameter_values_resolved_from_steady_state": parameter_values_resolved,
            "parameter_values_max_abs_raw_delta": parameter_values_max_abs_raw_delta,
            "first_order_converged": bool(first_order.solution.converged),
        }
        runtime_cache[key] = runtime
        steady_state_diagnostics.append(
            {
                "theta_index": theta_index,
                "steady_state_status": ss_status,
                "steady_state_converged": ss_converged,
                "steady_state_iterations": ss_iterations,
                "steady_state_residual_norm": ss_residual_norm,
                "parameter_values_resolved_from_steady_state": parameter_values_resolved,
                "parameter_values_max_abs_raw_delta": parameter_values_max_abs_raw_delta,
                "steady_state_s": ss_elapsed,
                "steady_state_error": ss_error,
                "first_order_s": first_order_elapsed,
                "theta": theta_arr.tolist(),
            }
        )
        return runtime

    runtime_prepare_started = time.perf_counter()
    runtime_failures: list[dict[str, Any]] = []
    runtime_successes: list[dict[str, Any]] = []
    initial_state_columns: list[np.ndarray] = []
    kept_theta_local_indices: list[int] = []
    kept_theta_indices: list[int] = []
    strict_solved_steady_state = bool(args.hlt_require_solved_steady_state)
    for theta_idx in range(theta.shape[1]):
        original_theta_idx = int(theta_original_indices[theta_idx])
        try:
            runtime = runtime_for_theta(theta[:, theta_idx], theta_index=original_theta_idx)
            if strict_solved_steady_state and runtime.get("steady_state_status") != "solved":
                raise RuntimeError(
                    "HLT strict runtime preflight rejected theta because steady-state "
                    f"status={runtime.get('steady_state_status')!r}; use "
                    "--no-hlt-require-solved-steady-state to allow reference fallback."
                )
        except Exception as exc:
            if not bool(args.hlt_drop_runtime_failures):
                raise
            runtime_failures.append(
                {
                    "theta_index": original_theta_idx,
                    "selected_theta_index": int(theta_idx),
                    "theta": np.asarray(theta[:, theta_idx], dtype=np.float64).tolist(),
                    "error": repr(exc),
                }
            )
            _progress(f"dropped theta {original_theta_idx} during runtime preparation: {exc!r}")
            continue
        runtime_successes.append(runtime)
        initial_state_columns.append(np.asarray(runtime["steady_state"], dtype=np.float64))
        kept_theta_local_indices.append(int(theta_idx))
        kept_theta_indices.append(original_theta_idx)
    if not initial_state_columns:
        if not bool(args.hlt_runtime_preflight_only):
            raise RuntimeError("No HLT theta draw survived steady-state/first-order runtime preparation.")
    if len(initial_state_columns) < int(args.hlt_min_runtime_successful_theta):
        if not bool(args.hlt_runtime_preflight_only):
            raise RuntimeError(
                "Too few HLT theta draws survived runtime preparation: "
                f"{len(initial_state_columns)} < {args.hlt_min_runtime_successful_theta}."
            )
    if runtime_failures:
        kept = np.asarray(kept_theta_local_indices, dtype=np.int64)
        theta = theta[:, kept]
        shocks = shocks[kept, :, :]
    theta_design_diagnostics["runtime_kept_original_indices"] = kept_theta_indices
    runtime_prepare_s = time.perf_counter() - runtime_prepare_started
    preflight_minimum = int(args.hlt_min_runtime_successful_theta)
    preflight_ok = bool(initial_state_columns) and len(initial_state_columns) >= preflight_minimum
    preflight_steady_statuses = [
        str(runtime.get("steady_state_status")) for runtime in runtime_successes
    ]
    steady_fallback_count_for_gate = sum(
        status.startswith("fallback") for status in preflight_steady_statuses
    )
    steady_solved_count_for_gate = sum(
        status == "solved" for status in preflight_steady_statuses
    )
    if bool(args.hlt_runtime_preflight_only):
        steady_statuses = [str(row["steady_state_status"]) for row in steady_state_diagnostics]
        attempted_fallback_count = sum(status.startswith("fallback") for status in steady_statuses)
        attempted_solved_count = sum(status == "solved" for status in steady_statuses)
        preflight_issues = []
        if not initial_state_columns:
            preflight_issues.append("No HLT theta draw survived steady-state/first-order runtime preparation.")
        elif len(initial_state_columns) < preflight_minimum:
            preflight_issues.append(
                "Too few HLT theta draws survived runtime preparation: "
                f"{len(initial_state_columns)} < {preflight_minimum}."
            )
        _progress(
            "runtime preflight only: "
            f"prepared {len(initial_state_columns)}/{original_theta_draws} theta runtimes "
            f"in {runtime_prepare_s:.3f}s"
        )
        return {
            "status": "ok" if preflight_ok else "runtime_preflight_failed",
            "kind": preflight_kind,
            "backend": jax.default_backend(),
            "target_device": None if target_device is None else str(target_device),
            "model_name": model_name,
            "model_source": str(model_source),
            "equation_count": int(len(model.equations)),
            "parameter_count": int(len(model.parameter_names)),
            "payload_case": str(case["name"]),
            "parse_s": parse_s,
            "runtime_prepare_s": runtime_prepare_s,
            "steady_state_s": steady_state_s,
            "first_order_s": first_order_s,
            "pipeline_s": runtime_prepare_s,
            "strict_solved_steady_state_preflight": strict_solved_steady_state,
            "n_vars": int(model.timings.nVars),
            "n_exo": int(model.timings.nExo),
            "parameter_subset": parameter_subset,
            "hlt_parameter_set": str(args.hlt_parameter_set),
            "theta_draws": int(len(initial_state_columns)),
            "original_theta_draws": int(original_theta_draws),
            "steady_state_mode": steady_state_mode,
            "first_order_qme_algorithm": str(args.hlt_first_order_qme_algorithm),
            "steady_state_solved_count": int(steady_solved_count_for_gate),
            "steady_state_fallback_count": int(steady_fallback_count_for_gate),
            "steady_state_attempted_solved_count": int(attempted_solved_count),
            "steady_state_attempted_fallback_count": int(attempted_fallback_count),
            "steady_state_diagnostics": steady_state_diagnostics,
            "runtime_successful_theta_count": int(len(initial_state_columns)),
            "runtime_dropped_theta_count": int(len(runtime_failures)),
            "runtime_failures": runtime_failures,
            "runtime_kept_original_indices": kept_theta_indices,
            "target_diagnostics": {
                "status": "ok" if preflight_ok else "runtime_preflight_failed",
                "builder": "runtime_preflight_only",
                "accepted_samples": 0,
                "runtime_prepared_theta_draws": int(len(initial_state_columns)),
                "runtime_dropped_theta_count": int(len(runtime_failures)),
                "theta_full_success_count": 0,
                "fallback_share": None,
                "theta_design": theta_design_diagnostics,
                "original_theta_draws": int(original_theta_draws),
                "runtime_failures": runtime_failures,
            },
            "dataset_summary": None,
            "train_size": 0,
            "val_size": 0,
            "train_dtype": str(args.train_dtype),
            "training_metadata": {"status": "skipped", "reason": "hlt_runtime_preflight_only"},
            "validation_rmse_mean": None,
            "validation_improvement_mean": None,
            "quality_gate": {
                "status": "ok" if preflight_ok else "failed",
                "issues": preflight_issues,
                "min_runtime_successful_theta": preflight_minimum,
                "runtime_successful_theta_count": int(len(initial_state_columns)),
                "runtime_dropped_theta_count": int(len(runtime_failures)),
                "require_solved_steady_state": bool(args.hlt_require_solved_steady_state),
                "steady_state_solved_count": int(steady_solved_count_for_gate),
                "steady_state_fallback_count": int(steady_fallback_count_for_gate),
                "steady_state_attempted_solved_count": int(attempted_solved_count),
                "steady_state_attempted_fallback_count": int(attempted_fallback_count),
            },
            "surrogate_inversion_likelihood": {"status": "skipped", "reason": "hlt_runtime_preflight_only"},
            "jax_surrogate_log_density": {"status": "skipped", "reason": "hlt_runtime_preflight_only"},
            "surrogate_hmc": {"status": "skipped", "reason": "hlt_runtime_preflight_only"},
        }
    initial_states = np.column_stack(initial_state_columns)
    _progress(
        f"prepared {theta.shape[1]}/{original_theta_draws} theta runtimes in {runtime_prepare_s:.3f}s; "
        f"starting ROM/FOM surrogate target generation and training"
    )
    theta_runtimes = runtime_successes
    full_parameter_values_by_theta = np.stack(
        [np.asarray(runtime["parameter_values"], dtype=np.float64) for runtime in theta_runtimes],
        axis=0,
    )
    steady_states_by_theta = np.stack(
        [np.asarray(runtime["steady_state"], dtype=np.float64) for runtime in theta_runtimes],
        axis=0,
    )
    state_transition_by_theta = np.stack(
        [np.asarray(runtime["state_transition"], dtype=np.float64) for runtime in theta_runtimes],
        axis=0,
    )
    shock_impact_by_theta = np.stack(
        [np.asarray(runtime["shock_impact"], dtype=np.float64) for runtime in theta_runtimes],
        axis=0,
    )

    def rom_predict(state: Any, shock_t: Any, theta_t: Any) -> tuple[np.ndarray, np.ndarray]:
        runtime = runtime_for_theta(theta_t)
        state_arr = np.asarray(state, dtype=np.float64)
        shock_arr = np.asarray(shock_t, dtype=np.float64)
        steady_state = runtime["steady_state"]
        state_transition = runtime["state_transition"]
        shock_impact = runtime["shock_impact"]
        state_dev = state_arr[state_idx] - steady_state[state_idx]
        next_state = steady_state + _mv(state_transition, state_dev) + _mv(shock_impact, shock_arr)
        if not np.isfinite(next_state).all():
            raise RuntimeError("HLT ROM produced a non-finite next state.")
        return next_state[observable_idx], next_state

    def sep_predict(state: Any, shock_t: Any, theta_t: Any, config: SEPConfig) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        runtime = runtime_for_theta(theta_t)
        steady_state = runtime["steady_state"]
        deterministic = np.zeros((config.periods, shock_dim), dtype=np.float64)
        if config.periods > 0:
            deterministic[0, :] = np.asarray(shock_t, dtype=np.float64)
        sep_result = model.solve_stochastic_extended_path(
            parameter_values=runtime["parameter_values"],
            steady_state=steady_state,
            initial_state=np.asarray(state, dtype=np.float64),
            terminal_state=steady_state,
            deterministic_shocks=deterministic,
            config=config,
        )
        if not sep_result.solution.accepted:
            raise RuntimeError(f"HLT SEP failed with residual {sep_result.solution.residual_norm}.")
        next_state = np.asarray(sep_result.solution.mean_path, dtype=np.float64)[:, 1]
        if not np.isfinite(next_state).all():
            raise RuntimeError("HLT SEP produced a non-finite next state.")
        diagnostics = {
            "residual_norm": _finite_float_or_none(sep_result.solution.residual_norm),
            "iterations": int(sep_result.solution.iterations),
            "converged": bool(sep_result.solution.converged),
            "accepted": bool(sep_result.solution.accepted),
            "branching_order": int(config.branching_order),
            "max_iter": int(config.max_iter),
        }
        return next_state[observable_idx], next_state, diagnostics

    def fom_predict(state: Any, shock_t: Any, theta_t: Any) -> tuple[np.ndarray, np.ndarray]:
        obs, next_state, _ = sep_predict(state, shock_t, theta_t, sep_config)
        return obs, next_state

    pipeline_started = time.perf_counter()
    target_generation_s: float | None = None
    surrogate_training_s: float | None = None
    bundle_io_s = 0.0
    target_diagnostics: dict[str, Any]
    target_min_stable_periods = (
        int(periods)
        if int(args.hlt_target_min_stable_periods) < 0
        else int(args.hlt_target_min_stable_periods)
    )
    input_names = tuple(list(model.timings.var) + list(model.timings.exo) + parameter_subset)
    output_names = tuple(observables + [f"{name}[1]" for name in model.timings.var])
    target_builder = str(args.hlt_target_builder).strip().lower()
    surrogate_bundle_path = _bundle_path_from_args(args)
    surrogate_bundle_saved_path: Path | None = None
    surrogate_bundle_reused = bool(args.hlt_reuse_surrogate_bundle)
    target_arrays_checkpoint_path = _target_arrays_checkpoint_path_from_args(args)
    target_arrays_checkpoint_saved_path: Path | None = None
    target_arrays_checkpoint_reused = False
    if surrogate_bundle_reused:
        if surrogate_bundle_path is None:
            raise ValueError("--hlt-reuse-surrogate-bundle requires --hlt-surrogate-bundle-path or --output.")
        _progress(f"loading reusable HLT surrogate bundle {surrogate_bundle_path}")
        bundle_io_started = time.perf_counter()
        loaded_bundle = load_surrogate_bundle(surrogate_bundle_path, device=target_device)
        bundle_io_s += time.perf_counter() - bundle_io_started
        training = _training_namespace_from_bundle(loaded_bundle)
        _check_hlt_checkpoint_model(training.metadata, model_sha256)
        _validate_loaded_hlt_surrogate(
            frozen=training.frozen,
            input_names=input_names,
            output_names=output_names,
            parameter_subset=parameter_subset,
            metadata=training.metadata,
        )
        saved_theta_draws = training.metadata.get("theta_draws")
        if saved_theta_draws is not None and int(saved_theta_draws) != int(theta.shape[1]):
            raise ValueError(
                "Loaded HLT surrogate theta_draws does not match this run after runtime preflight: "
                f"{int(saved_theta_draws)} vs {int(theta.shape[1])}."
            )
        reused_target_diagnostics = training.metadata.get("target_diagnostics")
        reused_target_diagnostics = (
            dict(reused_target_diagnostics)
            if isinstance(reused_target_diagnostics, dict)
            else {}
        )
        target_diagnostics = {
            **reused_target_diagnostics,
            "builder": "reused_bundle",
            "status": "reused",
            "source_bundle_path": str(surrogate_bundle_path),
            "source_target_builder": reused_target_diagnostics.get("builder"),
            "target_min_stable_periods": int(target_min_stable_periods),
            "accepted_samples": int(
                reused_target_diagnostics.get("accepted_samples")
                or (training.train_size + training.val_size)
            ),
            "reused_target_diagnostics": reused_target_diagnostics,
        }
        target_diagnostics.setdefault(
            "theta_full_success_applicable",
            _target_full_path_success_applicable(reused_target_diagnostics),
        )
        if not bool(target_diagnostics["theta_full_success_applicable"]):
            target_diagnostics.setdefault("target_success_unit", "independent_grid_point")
        result = SimpleNamespace(
            training=training,
            dataset_summary=training.metadata.get("dataset_summary", {}),
            bundle_path=Path(loaded_bundle.path) if loaded_bundle.path is not None else surrogate_bundle_path,
        )
    elif target_builder == "callback":
        result = fit_surrogate_pipeline(
            rom_predict,
            fom_predict,
            initial_state=initial_states,
            shocks=shocks,
            theta_design=theta,
            target_mode="fom_full",
            min_stable_periods=target_min_stable_periods,
            input_names=input_names,
            output_names=output_names,
            architecture="resnet",
            rom_residual=True,
            calibrate_residual_shrinkage=bool(args.calibrate_residual_shrinkage),
            validation_fraction=float(args.validation_fraction),
            test_fraction=float(args.test_fraction),
            split_by_theta=bool(args.split_by_theta),
            only_full_success=bool(args.only_full_success),
            d_hidden=int(args.hidden),
            n_blocks=int(args.blocks),
            nepoch=int(args.epochs),
            eta_init=float(args.learning_rate),
            batch_size=int(args.batch_size),
            device=target_device,
            train_dtype=args.train_dtype,
        )
        target_diagnostics = {
            "builder": "callback",
            "status": "ok",
            "target_min_stable_periods": int(target_min_stable_periods),
            "sep_config": {
                "periods": int(sep_config.periods),
                "branching_order": int(sep_config.branching_order),
                "nnodes": int(sep_config.nnodes),
                "shock_scale": float(sep_config.shock_scale),
                "sparse_tree": bool(sep_config.sparse_tree),
                "max_iter": int(sep_config.max_iter),
                "tol": float(sep_config.tol),
                "accept_tol": None if sep_config.accept_tol is None else float(sep_config.accept_tol),
                "linear_solver": str(sep_config.linear_solver),
                "fallback_solver": sep_config.fallback_solver,
                "stall_iters": int(sep_config.stall_iters),
                "line_search_norm": str(sep_config.line_search_norm),
                "positive_state_indices": [
                    int(index) for index in sep_config.positive_state_indices
                ],
            },
        }
    elif target_builder == "adaptive-sep":
        attempt_specs = _hlt_sep_attempt_specs(args)
        _progress(
            "adaptive HLT target generation "
            f"min_stable_periods={target_min_stable_periods} "
            f"attempt_specs={len(attempt_specs)}"
        )
        target_started = time.perf_counter()
        dataset, target_diagnostics = _build_adaptive_hlt_sep_dataset(
            rom_predict=rom_predict,
            sep_predict=sep_predict,
            initial_states=initial_states,
            shocks=shocks,
            theta=theta,
            attempt_specs=attempt_specs,
            target_mode="fom_full",
            min_stable_periods=target_min_stable_periods,
            input_names=input_names,
            output_names=output_names,
            max_logged_failures=int(args.hlt_target_max_logged_failures),
        )
        target_generation_s = time.perf_counter() - target_started
        dataset_summary = summarize_surrogate_dataset(dataset)
        successful_groups = np.unique(dataset.theta_ids).size
        validation_fraction = float(args.validation_fraction)
        split_by_theta = bool(args.split_by_theta)
        if split_by_theta and successful_groups < 2 and validation_fraction > 0.0:
            _progress(
                "disabling held-out-theta validation because fewer than two theta groups "
                f"produced targets (groups={successful_groups})"
            )
            validation_fraction = 0.0
        training_started = time.perf_counter()
        training = train_surrogate_from_dataset(
            dataset,
            architecture="resnet",
            rom_residual=True,
            calibrate_residual_shrinkage=bool(args.calibrate_residual_shrinkage),
            validation_fraction=validation_fraction,
            test_fraction=float(args.test_fraction),
            split_by_theta=split_by_theta,
            only_full_success=bool(args.only_full_success),
            d_hidden=int(args.hidden),
            n_blocks=int(args.blocks),
            nepoch=int(args.epochs),
            eta_init=float(args.learning_rate),
            batch_size=int(args.batch_size),
            device=target_device,
            train_dtype=args.train_dtype,
        )
        surrogate_training_s = time.perf_counter() - training_started
        result = SurrogatePipelineResult(
            dataset=dataset,
            dataset_summary=dataset_summary,
            training=training,
        )
        target_diagnostics["target_min_stable_periods"] = int(target_min_stable_periods)
        target_diagnostics["effective_validation_fraction"] = float(validation_fraction)
    elif target_builder == "batched-sep":
        _progress(
            "batched HLT target generation "
            f"theta_draws={theta.shape[1]} periods={periods} sep_periods={sep_config.periods}"
        )
        target_started = time.perf_counter()
        dataset, target_diagnostics = _build_batched_hlt_sep_dataset(
            model=model,
            parameter_values_by_theta=full_parameter_values_by_theta,
            theta_features_by_theta=theta.T,
            steady_states_by_theta=steady_states_by_theta,
            state_transition_by_theta=state_transition_by_theta,
            shock_impact_by_theta=shock_impact_by_theta,
            initial_states=initial_states,
            shocks=shocks,
            config=sep_config,
            target_mode="fom_full",
            min_stable_periods=target_min_stable_periods,
            observable_idx=observable_idx,
            state_idx=state_idx,
            input_names=input_names,
            output_names=output_names,
            target_device=target_device,
            max_logged_failures=int(args.hlt_target_max_logged_failures),
            batch_chunk_size=int(args.hlt_sep_batch_chunk_size),
            verbose_progress=bool(args.verbose_progress),
            progress_chunk_interval=int(args.progress_chunk_interval),
            continuation_scales=str(args.hlt_batched_sep_continuation_scales),
        )
        target_generation_s = time.perf_counter() - target_started
        dataset_summary = summarize_surrogate_dataset(dataset)
        successful_groups = np.unique(dataset.theta_ids).size
        validation_fraction = float(args.validation_fraction)
        split_by_theta = bool(args.split_by_theta)
        if split_by_theta and successful_groups < 2 and validation_fraction > 0.0:
            _progress(
                "disabling held-out-theta validation because fewer than two theta groups "
                f"produced targets (groups={successful_groups})"
            )
            validation_fraction = 0.0
        training_started = time.perf_counter()
        training = train_surrogate_from_dataset(
            dataset,
            architecture="resnet",
            rom_residual=True,
            calibrate_residual_shrinkage=bool(args.calibrate_residual_shrinkage),
            validation_fraction=validation_fraction,
            test_fraction=float(args.test_fraction),
            split_by_theta=split_by_theta,
            only_full_success=bool(args.only_full_success),
            d_hidden=int(args.hidden),
            n_blocks=int(args.blocks),
            nepoch=int(args.epochs),
            eta_init=float(args.learning_rate),
            batch_size=int(args.batch_size),
            device=target_device,
            train_dtype=args.train_dtype,
        )
        surrogate_training_s = time.perf_counter() - training_started
        result = SurrogatePipelineResult(
            dataset=dataset,
            dataset_summary=dataset_summary,
            training=training,
        )
        target_diagnostics["target_min_stable_periods"] = int(target_min_stable_periods)
        target_diagnostics["effective_validation_fraction"] = float(validation_fraction)
    elif target_builder in {"grid-batched-sep", "grid_batched_sep", "feature-grid-batched-sep"}:
        target_started = time.perf_counter()
        if bool(args.hlt_reuse_target_arrays_checkpoint):
            if target_arrays_checkpoint_path is None:
                raise ValueError(
                    "--hlt-reuse-target-arrays-checkpoint requires "
                    "--hlt-target-arrays-checkpoint-path or --output."
                )
            _progress(f"loading HLT target-array checkpoint {target_arrays_checkpoint_path}")
            checkpoint = load_batched_surrogate_arrays_checkpoint(
                target_arrays_checkpoint_path,
                device=target_device,
            )
            _check_hlt_checkpoint_model(checkpoint.metadata, model_sha256)
            arrays = checkpoint.arrays
            _validate_loaded_target_arrays(
                arrays,
                input_names=input_names,
                output_names=output_names,
                theta=theta,
                parameter_subset=parameter_subset,
                metadata=checkpoint.metadata,
            )
            checkpoint_target_diagnostics = checkpoint.metadata.get("target_diagnostics")
            checkpoint_target_diagnostics = (
                dict(checkpoint_target_diagnostics)
                if isinstance(checkpoint_target_diagnostics, dict)
                else {}
            )
            target_diagnostics = {
                **checkpoint_target_diagnostics,
                "builder": "grid-batched-sep",
                "status": "reused_checkpoint",
                "source_checkpoint_path": str(target_arrays_checkpoint_path),
                "source_target_builder": checkpoint_target_diagnostics.get("builder"),
                "checkpoint_array_summary": checkpoint.array_summary,
            }
            target_diagnostics.setdefault(
                "theta_full_success_applicable",
                _target_full_path_success_applicable(checkpoint_target_diagnostics),
            )
            if not bool(target_diagnostics["theta_full_success_applicable"]):
                target_diagnostics.setdefault("target_success_unit", "independent_grid_point")
            target_arrays_checkpoint_reused = True
        else:
            _progress(
                "grid-batched HLT target generation "
                f"theta_draws={theta.shape[1]} periods={periods} sep_periods={sep_config.periods}"
            )
            arrays, target_diagnostics = _build_grid_batched_hlt_sep_arrays(
                model=model,
                parameter_values_by_theta=full_parameter_values_by_theta,
                theta_features_by_theta=theta.T,
                steady_states_by_theta=steady_states_by_theta,
                state_transition_by_theta=state_transition_by_theta,
                shock_impact_by_theta=shock_impact_by_theta,
                initial_states=initial_states,
                shocks=shocks,
                config=sep_config,
                target_mode="fom_full",
                min_stable_periods=1,
                observable_idx=observable_idx,
                state_idx=state_idx,
                target_device=target_device,
                batch_chunk_size=int(args.hlt_sep_batch_chunk_size),
            )
            target_diagnostics["target_min_stable_periods"] = 1
            target_diagnostics["training_input"] = "BatchedSurrogateRolloutArrays"
        target_generation_s = time.perf_counter() - target_started
        array_summary = summarize_batched_surrogate_arrays(arrays)
        if (
            not target_arrays_checkpoint_reused
            and bool(args.hlt_save_target_arrays_checkpoint)
            and target_arrays_checkpoint_path is not None
        ):
            checkpoint_metadata = {
                "model_sha256": model_sha256,
                "parameter_resolution": "structural-v1",
                "pipeline": "run_hlt_fixed_steady_state_profile",
                "payload_case": str(case["name"]),
                "parameter_subset": list(parameter_subset),
                "input_names": list(input_names),
                "output_names": list(output_names),
                "target_builder": target_builder,
                "target_diagnostics": target_diagnostics,
                "array_summary": array_summary,
                "hlt_parameter_set": str(args.hlt_parameter_set),
                "theta_draws": int(theta.shape[1]),
                "original_theta_draws": int(original_theta_draws),
                "theta_design": theta_design_diagnostics,
                "steady_state_mode": steady_state_mode,
                "first_order_qme_algorithm": str(args.hlt_first_order_qme_algorithm),
            }
            target_arrays_checkpoint_saved_path = save_batched_surrogate_arrays_checkpoint(
                target_arrays_checkpoint_path,
                arrays,
                metadata=checkpoint_metadata,
            )
            _progress(f"saved HLT target-array checkpoint {target_arrays_checkpoint_saved_path}")
        validation_fraction = float(args.validation_fraction)
        split_by_theta = bool(args.split_by_theta)
        if split_by_theta and validation_fraction > 0.0:
            valid_mask = np.asarray(arrays.sample_mask, dtype=bool).reshape(-1)
            theta_ids_for_split = np.asarray(arrays.theta_ids, dtype=np.int64).reshape(-1)
            if bool(args.only_full_success):
                theta_success_for_split = np.asarray(arrays.theta_success, dtype=bool).reshape(-1)
                valid_mask &= theta_success_for_split[theta_ids_for_split]
            successful_groups = np.unique(theta_ids_for_split[valid_mask]).size
            if successful_groups < 2:
                _progress(
                    "disabling fixed-shape held-out-theta validation because fewer than two theta groups "
                    f"have positive-weight targets (groups={successful_groups})"
                )
                validation_fraction = 0.0
        training_started = time.perf_counter()
        batched_result = fit_surrogate_pipeline_from_batched_arrays_jax(
            arrays,
            architecture="resnet",
            rom_residual=True,
            calibrate_residual_shrinkage=bool(args.calibrate_residual_shrinkage),
            only_full_success=bool(args.only_full_success),
            validation_fraction=validation_fraction,
            test_fraction=float(args.test_fraction),
            split_by_theta=split_by_theta,
            d_hidden=int(args.hidden),
            n_blocks=int(args.blocks),
            nepoch=int(args.epochs),
            eta_init=float(args.learning_rate),
            batch_size=int(args.batch_size),
            device=target_device,
            train_dtype=args.train_dtype,
        )
        surrogate_training_s = time.perf_counter() - training_started
        result = SimpleNamespace(
            training=batched_result.training,
            dataset_summary=array_summary,
            bundle_path=batched_result.bundle_path,
        )
        target_diagnostics.setdefault("target_min_stable_periods", 1)
        target_diagnostics["effective_validation_fraction"] = float(validation_fraction)
        target_diagnostics["effective_split_by_theta"] = bool(split_by_theta)
        target_diagnostics["training_train_size"] = int(batched_result.training.train_size)
        target_diagnostics["training_val_size"] = int(batched_result.training.val_size)
        target_diagnostics.setdefault("training_input", "BatchedSurrogateRolloutArrays")
    else:
        raise ValueError(
            "hlt_target_builder must be 'adaptive-sep', 'batched-sep', "
            "'grid-batched-sep', or 'callback'."
        )
    if not surrogate_bundle_reused and surrogate_bundle_path is not None:
        bundle_metadata = {
            "model_sha256": model_sha256,
            "parameter_resolution": "structural-v1",
            "pipeline": "run_hlt_fixed_steady_state_profile",
            "payload_case": str(case["name"]),
            "parameter_subset": list(parameter_subset),
            "input_names": list(input_names),
            "output_names": list(output_names),
            "target_builder": target_builder,
            "target_diagnostics": target_diagnostics,
            "dataset_summary": result.dataset_summary,
            "hlt_parameter_set": str(args.hlt_parameter_set),
            "theta_draws": int(theta.shape[1]),
            "original_theta_draws": int(original_theta_draws),
            "steady_state_mode": steady_state_mode,
            "first_order_qme_algorithm": str(args.hlt_first_order_qme_algorithm),
        }
        bundle_io_started = time.perf_counter()
        surrogate_bundle_saved_path = save_surrogate_bundle(
            surrogate_bundle_path,
            result.training,
            metadata=bundle_metadata,
        )
        bundle_io_s += time.perf_counter() - bundle_io_started
        _progress(f"saved HLT surrogate bundle {surrogate_bundle_saved_path}")
    pipeline_s = time.perf_counter() - pipeline_started
    target_diagnostics["theta_design"] = theta_design_diagnostics
    target_diagnostics["original_theta_draws"] = int(original_theta_draws)
    target_diagnostics["runtime_prepared_theta_draws"] = int(theta.shape[1])
    target_diagnostics["runtime_dropped_theta_count"] = int(len(runtime_failures))
    target_diagnostics["runtime_failures"] = runtime_failures[: int(args.hlt_target_max_logged_failures)]
    _progress(
        f"finished surrogate pipeline in {pipeline_s:.3f}s "
        f"train_size={result.training.split.train_size} val_size={result.training.split.val_size}"
    )

    likelihood_started = time.perf_counter()
    likelihood_result: dict[str, Any]
    jax_log_density_result: dict[str, Any] = {
        "status": "skipped",
        "reason": "hlt_jax_log_density_smoke disabled or likelihood skipped",
    }
    surrogate_hmc_result: dict[str, Any] = {
        "status": "skipped",
        "reason": "hlt_surrogate_hmc_samples <= 0 or likelihood skipped",
    }
    likelihood_periods = likelihood_window["used"]
    if likelihood_periods <= 0:
        likelihood_result = {"status": "skipped", "reason": "likelihood window is empty"}
    else:
        python_likelihood_completed = False
        try:
            _progress(f"starting surrogate inversion likelihood with {likelihood_periods} of "
                      f"{likelihood_window['requested']} requested periods")
            observations = np.asarray(case["observations"], dtype=np.float64)
            if observations.ndim != 2 or observations.shape[0] != len(observables):
                raise ValueError(
                    f"HLT observations must have shape ({len(observables)}, T), got {observations.shape}."
                )
            obs_data = observations[:, :likelihood_periods]
            obs_sigma_map = {str(name): value for name, value in dict(case["obs_sigma"]).items()}
            shock_sigma_map = {str(name): value for name, value in dict(case["shock_sigmas"]).items()}
            shock_names = [str(name) for name in case.get("shock_names", model.timings.exo)]
            obs_sigma = np.asarray([obs_sigma_map[name] for name in observables], dtype=np.float64)
            shock_sigmas = np.asarray([shock_sigma_map[name] for name in shock_names], dtype=np.float64)
            if shock_sigmas.shape[0] != shock_dim:
                raise ValueError(f"Expected {shock_dim} shock sigmas, got {shock_sigmas.shape[0]}.")
            theta0 = theta[:, 0]
            runtime0 = runtime_for_theta(theta0, theta_index=0)
            gate_mode = str(args.hlt_surrogate_gate_mode).strip().lower()
            gate_mask: np.ndarray | None = None
            loglik_per_period, inferred_shocks = surrogate_inversion_loglik_per_period(
                rom_predict,
                result.training.frozen,
                runtime0["steady_state"],
                theta0,
                obs_data,
                obs_sigma,
                shock_sigmas,
                maxit=int(args.hlt_surrogate_inversion_maxit),
                tol=float(args.hlt_surrogate_inversion_tol),
                lambda_=float(args.hlt_surrogate_inversion_lambda),
            )
            loglik_per_period = np.asarray(loglik_per_period, dtype=np.float64)
            inferred_shocks = np.asarray(inferred_shocks, dtype=np.float64)
            ungated_total_loglikelihood = float(np.sum(loglik_per_period))
            gate_diagnostics: dict[str, Any] = {
                "mode": gate_mode,
                "calibrated_at_reference_theta": False,
                "target_share": float(args.hlt_surrogate_gate_target_share),
            }
            if gate_mode != "all":
                linear_observations = np.zeros_like(obs_data, dtype=np.float64)
                linear_state = np.asarray(runtime0["steady_state"], dtype=np.float64)
                for period_index in range(likelihood_periods):
                    linear_obs_t, linear_state = rom_predict(
                        linear_state,
                        inferred_shocks[:, period_index],
                        theta0,
                    )
                    linear_observations[:, period_index] = np.asarray(linear_obs_t, dtype=np.float64)
                e_stat, f_stat = compute_gate_stat_series(
                    obs_data,
                    linear_observations,
                    inferred_shocks,
                    obs_sigma,
                    shock_sigmas,
                )
                gate_calibration = calibrate_gate(
                    e_stat,
                    f_stat,
                    config=GateCalibrationConfig(
                        target_share=float(args.hlt_surrogate_gate_target_share),
                        use_eps=True,
                        use_y=True,
                    ),
                )
                gate_bias = 0.0
                if gate_mode == "soft":
                    scores = (
                        float(args.hlt_surrogate_gate_beta_eps) * (e_stat - gate_calibration.tau_eps)
                        + float(args.hlt_surrogate_gate_beta_y) * (f_stat - gate_calibration.tau_y)
                    )
                    gate_bias = calibrate_gate_bias(
                        scores,
                        float(args.hlt_surrogate_gate_target_share),
                    )
                gate_config = RegimeSwitchConfig(
                    gate_mode=gate_mode,
                    tau_eps=float(gate_calibration.tau_eps),
                    tau_y=float(gate_calibration.tau_y),
                    beta_eps=float(args.hlt_surrogate_gate_beta_eps),
                    beta_y=float(args.hlt_surrogate_gate_beta_y),
                    bias=float(gate_bias),
                    prob_floor=0.0,
                    prob_ceiling=1.0,
                )
                gate_mask = gate_probabilities(e_stat, f_stat, gate_config)
                loglik_per_period, inferred_shocks = surrogate_inversion_loglik_per_period(
                    rom_predict,
                    result.training.frozen,
                    runtime0["steady_state"],
                    theta0,
                    obs_data,
                    obs_sigma,
                    shock_sigmas,
                    gate_mask=gate_mask,
                    maxit=int(args.hlt_surrogate_inversion_maxit),
                    tol=float(args.hlt_surrogate_inversion_tol),
                    lambda_=float(args.hlt_surrogate_inversion_lambda),
                )
                loglik_per_period = np.asarray(loglik_per_period, dtype=np.float64)
                inferred_shocks = np.asarray(inferred_shocks, dtype=np.float64)
                gate_diagnostics = {
                    "mode": gate_mode,
                    "calibrated_at_reference_theta": True,
                    "target_share": float(args.hlt_surrogate_gate_target_share),
                    "achieved_hard_share": float(gate_calibration.achieved_share),
                    "mean_gate_probability": float(np.mean(gate_mask)),
                    "tau_eps": float(gate_calibration.tau_eps),
                    "tau_y": float(gate_calibration.tau_y),
                    "beta_eps": float(args.hlt_surrogate_gate_beta_eps),
                    "beta_y": float(args.hlt_surrogate_gate_beta_y),
                    "bias": float(gate_bias),
                    "e_stat": np.asarray(e_stat, dtype=np.float64).tolist(),
                    "f_stat": np.asarray(f_stat, dtype=np.float64).tolist(),
                    "gate_values": np.asarray(gate_mask, dtype=np.float64).tolist(),
                }
            likelihood_result = {
                "status": "ok",
                "periods": likelihood_periods,
                "elapsed_s": time.perf_counter() - likelihood_started,
                "total_loglikelihood": float(np.sum(loglik_per_period)),
                "ungated_total_loglikelihood": ungated_total_loglikelihood,
                "residual_gate": gate_diagnostics,
                "per_period_loglikelihood": loglik_per_period.tolist(),
                "inferred_shocks_shape": list(inferred_shocks.shape),
                "inferred_shocks_finite": bool(np.isfinite(inferred_shocks).all()),
                "inferred_shocks_max_abs": float(np.max(np.abs(inferred_shocks))) if inferred_shocks.size else 0.0,
            }
            python_likelihood_completed = True
            _progress(
                "finished Python surrogate inversion likelihood "
                f"elapsed={likelihood_result['elapsed_s']:.3f}s "
                f"loglik={likelihood_result['total_loglikelihood']:.6g}"
            )
            if bool(args.hlt_jax_log_density_smoke) or int(args.hlt_surrogate_hmc_samples) > 0:
                def device_array(values: Any, *, dtype: Any = jnp.float64) -> jax.Array:
                    array = jnp.asarray(values, dtype=dtype)
                    return array if target_device is None else jax.device_put(array, target_device)

                state_idx_jax = device_array(state_idx.astype(np.int64), dtype=jnp.int64)
                observable_idx_jax = device_array(np.asarray(observable_idx, dtype=np.int64), dtype=jnp.int64)
                steady_state_jax = device_array(runtime0["steady_state"])
                state_transition_jax = device_array(runtime0["state_transition"])
                shock_impact_jax = device_array(runtime0["shock_impact"])
                obs_data_jax = device_array(obs_data)
                obs_sigma_jax = device_array(obs_sigma)
                shock_sigmas_jax = device_array(shock_sigmas)
                gate_mask_jax = None if gate_mask is None else device_array(gate_mask)
                theta0_jax = device_array(theta0)
                base_parameters_jax = device_array(base_parameters)
                subset_idx_jax = device_array(np.asarray(subset_idx, dtype=np.int64), dtype=jnp.int64)
                reference_steady_state_guess = model._extract_base_steady_state(reference_steady_state)
                failure_loglikelihood_jax = device_array(float(args.hlt_likelihood_on_failure))
                likelihood_runtime_mode = str(args.hlt_likelihood_runtime_mode).strip().lower()
                likelihood_qme_algorithm = str(args.hlt_likelihood_qme_algorithm).strip().lower()
                likelihood_static_rows_mode = str(args.hlt_likelihood_static_rows_mode).strip().lower()
                if likelihood_runtime_mode not in {"fixed-reference", "full-jax"}:
                    raise ValueError(
                        "hlt_likelihood_runtime_mode must be 'fixed-reference' or "
                        f"'full-jax', got {args.hlt_likelihood_runtime_mode!r}."
                    )
                if likelihood_static_rows_mode not in {"reference", "none"}:
                    raise ValueError(
                        "hlt_likelihood_static_rows_mode must be 'reference' or "
                        f"'none', got {args.hlt_likelihood_static_rows_mode!r}."
                    )
                likelihood_static_rows = None
                if (
                    likelihood_runtime_mode == "full-jax"
                    and likelihood_static_rows_mode == "reference"
                    and model.timings.nPresent_only > 0
                ):
                    likelihood_static_rows = model._first_order_static_equation_rows_for_values(
                        steady_state=runtime0["steady_state"],
                        parameter_values=runtime0["parameter_values"],
                    )

                def full_parameter_vector_jax(theta_local: jax.Array) -> jax.Array:
                    theta_arr = jnp.asarray(theta_local, dtype=jnp.float64).reshape(-1)
                    return model._refresh_parameter_definitions_jax(
                        base_parameters_jax.at[subset_idx_jax].set(theta_arr)
                    )

                def rom_predict_jax(state: Any, shock_t: Any, _theta_t: Any) -> tuple[jax.Array, jax.Array]:
                    state_arr = jnp.asarray(state, dtype=jnp.float64).reshape(-1)
                    shock_arr = jnp.asarray(shock_t, dtype=jnp.float64).reshape(-1)
                    state_dev = state_arr[state_idx_jax] - steady_state_jax[state_idx_jax]
                    next_state = steady_state_jax + state_transition_jax @ state_dev + shock_impact_jax @ shock_arr
                    return next_state[observable_idx_jax], next_state

                def fixed_reference_log_density(theta_local: jax.Array) -> jax.Array:
                    return surrogate_inversion_loglikelihood_jax(
                        rom_predict_jax,
                        result.training.frozen,
                        steady_state_jax,
                        theta_local,
                        obs_data_jax,
                        obs_sigma_jax,
                        shock_sigmas_jax,
                        maxit=int(args.hlt_surrogate_inversion_maxit),
                        tol=float(args.hlt_surrogate_inversion_tol),
                        lambda_=float(args.hlt_surrogate_inversion_lambda),
                        shock_solver=str(args.hlt_jax_shock_solver),
                        batch_replay=bool(args.hlt_jax_batch_replay),
                        differentiate_shocks=bool(args.hlt_jax_differentiate_shocks),
                        gate_mask=gate_mask_jax,
                    )

                def full_jax_runtime(theta_local: jax.Array):
                    parameter_vector = full_parameter_vector_jax(theta_local)
                    runtime = solve_first_order_model_jax(
                        model,
                        parameter_values=parameter_vector,
                        steady_state_initial_guess=reference_steady_state_guess,
                        steady_state_tol=float(args.hlt_steady_state_tol),
                        steady_state_max_iter=int(args.hlt_steady_state_max_iter),
                        qme_algorithm=likelihood_qme_algorithm,
                        static_equation_rows=likelihood_static_rows,
                        check_parameter_bounds=True,
                    )
                    runtime_values = (runtime.steady_state, runtime.state_transition, runtime.shock_impact)
                    runtime_ok = runtime.converged & jnp.all(jnp.isfinite(runtime.steady_state)) & (
                        jnp.all(jnp.isfinite(runtime.state_transition)) & jnp.all(jnp.isfinite(runtime.shock_impact))
                    )
                    return runtime_values, runtime_ok

                def log_density_from_runtime(theta_local: jax.Array, runtime_values) -> jax.Array:
                    steady_state, transition, impact = runtime_values
                    def runtime_rom_predict(
                        state: Any,
                        shock_t: Any,
                        _theta_t: Any,
                    ) -> tuple[jax.Array, jax.Array]:
                        state_arr = jnp.asarray(state, dtype=jnp.float64).reshape(-1)
                        shock_arr = jnp.asarray(shock_t, dtype=jnp.float64).reshape(-1)
                        state_dev = state_arr[state_idx_jax] - steady_state[state_idx_jax]
                        next_state = steady_state + transition @ state_dev + impact @ shock_arr
                        return next_state[observable_idx_jax], next_state

                    return surrogate_inversion_loglikelihood_jax(
                        runtime_rom_predict,
                        result.training.frozen,
                        steady_state,
                        theta_local,
                        obs_data_jax,
                        obs_sigma_jax,
                        shock_sigmas_jax,
                        maxit=int(args.hlt_surrogate_inversion_maxit),
                        tol=float(args.hlt_surrogate_inversion_tol),
                        lambda_=float(args.hlt_surrogate_inversion_lambda),
                        shock_solver=str(args.hlt_jax_shock_solver),
                        batch_replay=bool(args.hlt_jax_batch_replay),
                        differentiate_shocks=bool(args.hlt_jax_differentiate_shocks),
                        gate_mask=gate_mask_jax,
                    )

                bounds = model._bounds_vector(model.parameter_names)

                def component_steady(theta_local):
                    parameters = full_parameter_vector_jax(theta_local)
                    result = model.solve_steady_state_jax(
                        parameter_values=parameters, initial_guess=reference_steady_state_guess,
                        tol=float(args.hlt_steady_state_tol), max_iter=int(args.hlt_steady_state_max_iter),
                    )
                    within_bounds = jnp.all((parameters >= bounds[0]) & (parameters <= bounds[1]))
                    return (result.steady_state, result.parameter_values), within_bounds & result.converged

                def component_jacobian(steady_state, parameters):
                    return _first_order_dynamic_jacobian_jax(model, steady_state, parameters)

                def component_rom(jacobian):
                    result = solve_first_order_dsge_solution_jax(
                        jacobian, model.timings, qme_algorithm=likelihood_qme_algorithm,
                        static_equation_rows=likelihood_static_rows,
                    )
                    values = (result.state_transition, result.shock_impact)
                    finite = jnp.all(jnp.isfinite(values[0])) & jnp.all(jnp.isfinite(values[1]))
                    return values, result.converged & finite

                def full_jax_log_density(theta_local: jax.Array) -> jax.Array:
                    runtime_values, runtime_ok = full_jax_runtime(theta_local)
                    return jax.lax.cond(
                        runtime_ok,
                        lambda _: log_density_from_runtime(theta_local, runtime_values),
                        lambda _: failure_loglikelihood_jax,
                        operand=None,
                    )

                log_density = (
                    fixed_reference_log_density
                    if likelihood_runtime_mode == "fixed-reference"
                    else full_jax_log_density
                )

                if bool(args.hlt_jax_log_density_smoke):
                    staged_gradient = bool(getattr(args, "hlt_jax_staged_gradient", False))
                    component_gradient = bool(getattr(args, "hlt_jax_component_gradient", False))
                    implicit_steady = bool(getattr(args, "hlt_jax_implicit_steady_gradient", False))
                    if implicit_steady and not component_gradient:
                        raise ValueError("Implicit steady-state differentiation uses the component gradient.")
                    if staged_gradient and component_gradient:
                        raise ValueError("Choose one staged gradient implementation.")
                    if (staged_gradient or component_gradient) and (
                        likelihood_runtime_mode != "full-jax" or not args.hlt_jax_log_density_gradient
                        or args.hlt_jax_log_density_batch_size > 0
                    ):
                        raise ValueError("The staged gradient requires full-JAX value and gradient without batching.")
                    _progress(
                        "starting JAX log-density smoke "
                        f"runtime_mode={likelihood_runtime_mode} "
                        f"qme={likelihood_qme_algorithm} "
                        f"gradient={bool(args.hlt_jax_log_density_gradient)}"
                    )
                    jax_started = time.perf_counter()

                    grad_np: np.ndarray | None
                    repeat_timings: list[float] = []
                    repeat_values: list[float] = []
                    repeat_gradient_norms: list[float] = []
                    batched_first_s: float | None = None
                    batched_repeat_timings: list[float] = []
                    batched_values: list[list[float]] = []
                    batched_gradient_norms: list[list[float]] = []
                    if bool(args.hlt_jax_log_density_gradient):
                        if component_gradient:
                            implicit_pullback = (
                                _implicit_hlt_steady_pullback(model, full_parameter_vector_jax)
                                if implicit_steady else None
                            )
                            value_and_grad = _component_hlt_value_and_grad(
                                component_steady, component_jacobian, component_rom,
                                log_density_from_runtime, failure_loglikelihood_jax,
                                implicit_steady_pullback=implicit_pullback,
                            )
                        elif staged_gradient:
                            value_and_grad = _staged_hlt_value_and_grad(
                                full_jax_runtime, log_density_from_runtime, failure_loglikelihood_jax,
                            )
                        else:
                            value_and_grad = jax.jit(jax.value_and_grad(log_density))
                        value, grad = value_and_grad(theta0_jax)
                        _block_until_ready_tree((value, grad))
                        grad_np = np.asarray(grad, dtype=np.float64)
                        repeat_fn = value_and_grad
                    else:
                        value_fn = jax.jit(log_density)
                        value = value_fn(theta0_jax)
                        _block_until_ready_tree(value)
                        grad_np = None
                        repeat_fn = value_fn
                    jax_elapsed = time.perf_counter() - jax_started

                    repeat_count = max(0, int(args.hlt_jax_log_density_repeat_evals))
                    repeat_perturbation = float(args.hlt_jax_log_density_repeat_perturbation)
                    if repeat_count > 0:
                        _progress(
                            "starting JAX log-density repeat timings "
                            f"count={repeat_count} perturbation={repeat_perturbation:g}"
                        )
                    for repeat_idx in range(repeat_count):
                        if repeat_perturbation == 0.0:
                            theta_eval = theta0_jax
                        else:
                            direction = jnp.where(
                                (jnp.arange(theta0_jax.shape[0]) + repeat_idx) % 2 == 0,
                                jnp.asarray(1.0, dtype=jnp.float64),
                                jnp.asarray(-1.0, dtype=jnp.float64),
                            )
                            theta_eval = theta0_jax + repeat_perturbation * direction
                        repeat_started = time.perf_counter()
                        if bool(args.hlt_jax_log_density_gradient):
                            repeat_value, repeat_grad = repeat_fn(theta_eval)
                            _block_until_ready_tree((repeat_value, repeat_grad))
                            repeat_gradient_norms.append(
                                float(np.linalg.norm(np.asarray(repeat_grad, dtype=np.float64)))
                            )
                        else:
                            repeat_value = repeat_fn(theta_eval)
                            _block_until_ready_tree(repeat_value)
                        repeat_timings.append(time.perf_counter() - repeat_started)
                        repeat_values.append(float(np.asarray(repeat_value)))

                    batch_size = max(0, int(args.hlt_jax_log_density_batch_size))
                    batch_repeat_count = max(
                        0,
                        int(args.hlt_jax_log_density_batch_repeat_evals),
                    )
                    batch_perturbation = float(args.hlt_jax_log_density_batch_perturbation)
                    if batch_size > 0:
                        base_direction = jnp.where(
                            jnp.arange(theta0_jax.shape[0]) % 2 == 0,
                            jnp.asarray(1.0, dtype=jnp.float64),
                            jnp.asarray(-1.0, dtype=jnp.float64),
                        )
                        theta_batch = jnp.stack(
                            [
                                theta0_jax
                                + (
                                    batch_perturbation
                                    * jnp.asarray(i, dtype=jnp.float64)
                                    * base_direction
                                )
                                for i in range(batch_size)
                            ],
                            axis=0,
                        )
                        _progress(
                            "starting batched JAX log-density timing "
                            f"batch_size={batch_size} repeats={batch_repeat_count} "
                            f"perturbation={batch_perturbation:g}"
                        )
                        if bool(args.hlt_jax_log_density_gradient):
                            batched_fn = jax.jit(jax.vmap(jax.value_and_grad(log_density)))
                        else:
                            batched_fn = jax.jit(jax.vmap(log_density))
                        batch_started = time.perf_counter()
                        batched_result = batched_fn(theta_batch)
                        _block_until_ready_tree(batched_result)
                        batched_first_s = time.perf_counter() - batch_started

                        if bool(args.hlt_jax_log_density_gradient):
                            batch_values_arr, batch_grad_arr = batched_result
                            batched_values.append(
                                np.asarray(batch_values_arr, dtype=np.float64).tolist()
                            )
                            batched_gradient_norms.append(
                                np.linalg.norm(
                                    np.asarray(batch_grad_arr, dtype=np.float64),
                                    axis=1,
                                ).tolist()
                            )
                        else:
                            batched_values.append(
                                np.asarray(batched_result, dtype=np.float64).tolist()
                            )

                        for batch_repeat_idx in range(batch_repeat_count):
                            if batch_perturbation == 0.0:
                                theta_eval_batch = theta_batch
                            else:
                                theta_eval_batch = theta_batch + (
                                    batch_perturbation
                                    * jnp.asarray(batch_repeat_idx + 1, dtype=jnp.float64)
                                    * base_direction[None, :]
                                )
                            batch_repeat_started = time.perf_counter()
                            batched_repeat_result = batched_fn(theta_eval_batch)
                            _block_until_ready_tree(batched_repeat_result)
                            batched_repeat_timings.append(
                                time.perf_counter() - batch_repeat_started
                            )
                            if bool(args.hlt_jax_log_density_gradient):
                                batch_values_arr, batch_grad_arr = batched_repeat_result
                                batched_values.append(
                                    np.asarray(batch_values_arr, dtype=np.float64).tolist()
                                )
                                batched_gradient_norms.append(
                                    np.linalg.norm(
                                        np.asarray(batch_grad_arr, dtype=np.float64),
                                        axis=1,
                                    ).tolist()
                                )
                            else:
                                batched_values.append(
                                    np.asarray(batched_repeat_result, dtype=np.float64).tolist()
                                )

                    value_float = float(np.asarray(value))
                    python_total = _finite_float_or_none(likelihood_result.get("total_loglikelihood"))
                    parity = _parity_metrics(
                        value=value_float,
                        reference=python_total,
                        atol=float(args.hlt_jax_python_parity_tol),
                        rtol=float(args.hlt_jax_python_parity_rtol),
                    )
                    jax_log_density_result = {
                        "status": "ok",
                        "elapsed_s": jax_elapsed,
                        "repeat_eval_count": repeat_count,
                        "repeat_eval_timings_s": repeat_timings,
                        "repeat_eval_median_s": None
                        if not repeat_timings
                        else float(statistics.median(repeat_timings)),
                        "repeat_eval_min_s": None if not repeat_timings else float(min(repeat_timings)),
                        "repeat_eval_max_s": None if not repeat_timings else float(max(repeat_timings)),
                        "repeat_eval_values": repeat_values,
                        "repeat_eval_gradient_norms": repeat_gradient_norms,
                        "repeat_eval_perturbation": repeat_perturbation,
                        "batched_eval_batch_size": batch_size,
                        "batched_eval_first_s": batched_first_s,
                        "batched_eval_first_per_theta_s": None
                        if batched_first_s is None or batch_size <= 0
                        else float(batched_first_s / batch_size),
                        "batched_eval_repeat_count": batch_repeat_count,
                        "batched_eval_repeat_timings_s": batched_repeat_timings,
                        "batched_eval_repeat_median_s": None
                        if not batched_repeat_timings
                        else float(statistics.median(batched_repeat_timings)),
                        "batched_eval_repeat_median_per_theta_s": None
                        if not batched_repeat_timings or batch_size <= 0
                        else float(statistics.median(batched_repeat_timings) / batch_size),
                        "batched_eval_repeat_min_s": None
                        if not batched_repeat_timings
                        else float(min(batched_repeat_timings)),
                        "batched_eval_repeat_max_s": None
                        if not batched_repeat_timings
                        else float(max(batched_repeat_timings)),
                        "batched_eval_values": batched_values,
                        "batched_eval_gradient_norms": batched_gradient_norms,
                        "batched_eval_perturbation": batch_perturbation,
                        "value": value_float,
                        "python_surrogate_total_loglikelihood": python_total,
                        "value_minus_python": parity["value_minus_reference"],
                        "parity_abs_diff": parity["abs_diff"],
                        "parity_rel_diff": parity["rel_diff"],
                        "parity_scale": parity["scale"],
                        "parity_tol": parity["atol"],
                        "parity_rtol": parity["rtol"],
                        "parity_effective_tol": parity["effective_tol"],
                        "parity_ok": parity["ok"],
                        "gradient_evaluated": bool(args.hlt_jax_log_density_gradient),
                        "gradient_compilation": "components" if component_gradient else
                        "staged" if staged_gradient else "combined",
                        "steady_gradient": "implicit" if implicit_steady else "differentiate_solver",
                        "gradient": None if grad_np is None else grad_np.tolist(),
                        "gradient_finite": None if grad_np is None else bool(np.isfinite(grad_np).all()),
                        "gradient_norm": None if grad_np is None else float(np.linalg.norm(grad_np)),
                        "backend": jax.default_backend(),
                        "target_device": None if target_device is None else str(target_device),
                        "runtime_mode": likelihood_runtime_mode,
                        "qme_algorithm": likelihood_qme_algorithm,
                        "static_rows_mode": likelihood_static_rows_mode,
                        "static_equation_rows": None
                        if likelihood_static_rows is None
                        else [int(row) for row in likelihood_static_rows],
                        "failure_loglikelihood": float(args.hlt_likelihood_on_failure),
                        "shock_solver": str(args.hlt_jax_shock_solver),
                        "batch_replay": bool(args.hlt_jax_batch_replay),
                        "differentiate_shocks": bool(args.hlt_jax_differentiate_shocks),
                        "caveat": (
                            (
                                "Differentiates the full JAX surrogate likelihood through parameter-dependent "
                                "steady-state and first-order ROM solves."
                                if bool(args.hlt_jax_log_density_gradient)
                                else "Evaluates the full JAX surrogate likelihood with parameter-dependent "
                                "steady-state and first-order ROM solves; gradient evaluation was disabled."
                            )
                            if likelihood_runtime_mode == "full-jax"
                            else (
                                "Differentiates the fixed-ROM surrogate likelihood through theta and inferred shocks; "
                                "steady-state and first-order matrices are held fixed in this smoke check."
                                if bool(args.hlt_jax_differentiate_shocks)
                                else "Differentiates the fixed-ROM surrogate likelihood through theta with inferred shocks treated as stop-gradient replay inputs; "
                                "steady-state and first-order matrices are held fixed in this smoke check."
                            )
                        ),
                    }
                    _progress(
                        "finished JAX log-density smoke "
                        f"elapsed={jax_elapsed:.3f}s parity_ok={jax_log_density_result['parity_ok']} "
                        f"grad_norm={jax_log_density_result['gradient_norm']} "
                        f"repeat_median={jax_log_density_result['repeat_eval_median_s']}"
                    )

                if int(args.hlt_surrogate_hmc_samples) > 0:
                    chain_batch_size = int(args.hlt_surrogate_hmc_chain_batch_size)
                    hmc_gradient_mode = str(args.hlt_surrogate_hmc_gradient_mode)
                    hmc_proposal_log_density = (
                        fixed_reference_log_density
                        if hmc_gradient_mode == "fixed-reference-corrected"
                        else None
                    )
                    hmc_runner = (
                        run_chain_batched_static_hmc_on_bounded_surrogate_log_density
                        if 0 < chain_batch_size < int(args.hlt_surrogate_hmc_chains)
                        else run_static_hmc_on_bounded_surrogate_log_density
                    )
                    _progress(
                        "starting surrogate HMC "
                        f"runtime_mode={likelihood_runtime_mode} "
                        f"gradient_mode={hmc_gradient_mode} "
                        f"chains={args.hlt_surrogate_hmc_chains} "
                        f"chain_batch_size={chain_batch_size if chain_batch_size > 0 else 'monolithic'} "
                        f"warmup={args.hlt_surrogate_hmc_warmup} "
                        f"samples={args.hlt_surrogate_hmc_samples}"
                    )
                    lower, upper = _hlt_uniform_prior_arrays(
                        parameter_subset,
                        theta0,
                        width_scale=float(args.hlt_surrogate_hmc_prior_width_scale),
                        width_floor=float(args.hlt_surrogate_hmc_prior_width_floor),
                    )
                    hmc_kwargs = {
                        "log_density_fn": log_density,
                        "proposal_log_density_fn": hmc_proposal_log_density,
                        "center": theta0_jax,
                        "parameter_names": parameter_subset,
                        "lower": device_array(lower),
                        "upper": device_array(upper),
                        "chains": int(args.hlt_surrogate_hmc_chains),
                        "warmup": int(args.hlt_surrogate_hmc_warmup),
                        "samples": int(args.hlt_surrogate_hmc_samples),
                        "leapfrog_steps": int(args.hlt_surrogate_hmc_leapfrog_steps),
                        "step_size": float(args.hlt_surrogate_hmc_step_size),
                        "target_accept_prob": float(args.hlt_surrogate_hmc_target_accept_prob),
                        "adapt_step_size": not bool(args.hlt_surrogate_hmc_no_adapt_step_size),
                        "initial_jitter": float(args.hlt_surrogate_hmc_initial_jitter),
                        "seed": int(args.hlt_surrogate_hmc_seed),
                        "min_accepted_share": float(args.hlt_surrogate_hmc_min_accepted_share),
                        "max_accepted_share": args.hlt_surrogate_hmc_max_accepted_share,
                        "max_retries": int(args.hlt_surrogate_hmc_max_retries),
                        "retry_step_size_factor": float(args.hlt_surrogate_hmc_retry_step_size_factor),
                        "retry_step_size_growth_factor": float(
                            args.hlt_surrogate_hmc_retry_step_size_growth_factor
                        ),
                        "draws_output": args.hlt_surrogate_hmc_draws_output,
                        "draws_metadata": {
                            "profile_output": None if args.output is None else str(args.output),
                            "payload_case": str(case["name"]),
                            "model_source": str(model_source),
                            "parameter_set": str(args.hlt_parameter_set),
                            "parameter_subset": list(parameter_subset),
                            "theta_draws": int(theta.shape[1]),
                            "target_builder": target_builder,
                            "likelihood_runtime_mode": likelihood_runtime_mode,
                            "likelihood_qme_algorithm": likelihood_qme_algorithm,
                            "likelihood_static_rows_mode": likelihood_static_rows_mode,
                            "hmc_gradient_mode": hmc_gradient_mode,
                        },
                    }
                    if hmc_runner is run_chain_batched_static_hmc_on_bounded_surrogate_log_density:
                        hmc_kwargs["chain_batch_size"] = chain_batch_size
                    surrogate_hmc_result = hmc_runner(**hmc_kwargs)
                    surrogate_hmc_result["runtime_mode"] = likelihood_runtime_mode
                    surrogate_hmc_result["qme_algorithm"] = likelihood_qme_algorithm
                    surrogate_hmc_result["static_rows_mode"] = likelihood_static_rows_mode
                    surrogate_hmc_result["gradient_mode"] = hmc_gradient_mode
                    surrogate_hmc_result["exact_endpoint_correction"] = (
                        hmc_gradient_mode == "fixed-reference-corrected"
                    )
                    _progress(
                        "finished static surrogate HMC "
                        f"elapsed={surrogate_hmc_result.get('elapsed_s')} "
                        f"draws_per_second={surrogate_hmc_result.get('draws_per_second')}"
                    )
        except Exception as exc:
            _progress(f"likelihood/HMC stage failed: {exc!r}")
            if python_likelihood_completed:
                jax_log_density_result = {
                    "status": "error",
                    "elapsed_s": time.perf_counter() - likelihood_started,
                    "error": repr(exc),
                }
                surrogate_hmc_result = {
                    "status": "skipped",
                    "reason": "JAX log-density/HMC stage failed after Python likelihood completed.",
                }
            else:
                likelihood_result = {
                    "status": "error",
                    "elapsed_s": time.perf_counter() - likelihood_started,
                    "error": repr(exc),
                }
                jax_log_density_result = {
                    "status": "skipped",
                    "reason": "Python surrogate likelihood failed before JAX log-density smoke.",
                }
                surrogate_hmc_result = {
                    "status": "skipped",
                    "reason": "Python surrogate likelihood failed before surrogate HMC.",
                }

    quality_issues: list[str] = []
    accepted_samples = int(target_diagnostics.get("accepted_samples", 0) or 0)
    full_success_applicable = _target_full_path_success_applicable(target_diagnostics)
    raw_full_success_count = target_diagnostics.get("theta_full_success_count")
    full_success_count = None if raw_full_success_count is None else int(raw_full_success_count)
    runtime_prepared_count = int(target_diagnostics.get("runtime_prepared_theta_draws", theta.shape[1]) or 0)
    full_success_share = (
        float(full_success_count / runtime_prepared_count)
        if full_success_count is not None and runtime_prepared_count > 0
        else None
    )
    if full_success_applicable:
        if bool(args.hlt_require_full_target_success):
            if full_success_count is None:
                quality_issues.append(
                    "Full-path target-success gate requested but target diagnostics do not "
                    "contain theta_full_success_count."
                )
            elif full_success_count != runtime_prepared_count:
                quality_issues.append(
                    "Not all runtime-prepared theta draws generated full SEP paths "
                    f"({full_success_count}/{runtime_prepared_count})."
                )
        if float(args.hlt_min_full_success_share) > 0.0:
            if full_success_share is None:
                quality_issues.append(
                    "Full-path theta-share gate requested but target diagnostics do not "
                    "contain theta_full_success_count."
                )
            elif full_success_share < float(args.hlt_min_full_success_share):
                quality_issues.append(
                    "Full-path theta share below gate: "
                    f"{full_success_share:.6g} < {float(args.hlt_min_full_success_share):.6g}."
                )
    if int(args.hlt_min_accepted_samples) > 0 and accepted_samples < int(args.hlt_min_accepted_samples):
        quality_issues.append(
            f"Accepted target samples below gate: {accepted_samples} < {args.hlt_min_accepted_samples}."
        )
    validation_improvement_mean = (
        None
        if result.training.validation_improvement is None
        else float(np.nanmean(result.training.validation_improvement))
    )
    validation_rmse_mean = (
        None
        if result.training.validation_rmse is None
        else float(np.mean(result.training.validation_rmse))
    )
    test_improvement_mean = (
        None
        if result.training.test_improvement is None
        else float(np.nanmean(result.training.test_improvement))
    )
    test_rmse_mean = (
        None
        if result.training.test_rmse is None
        else float(np.mean(result.training.test_rmse))
    )
    if args.hlt_min_validation_improvement_mean is not None:
        if validation_improvement_mean is None:
            quality_issues.append("Validation improvement gate requested but no validation set was evaluated.")
        elif validation_improvement_mean < float(args.hlt_min_validation_improvement_mean):
            quality_issues.append(
                "Mean validation improvement below gate: "
                f"{validation_improvement_mean:.6g} < {float(args.hlt_min_validation_improvement_mean):.6g}."
            )
    if args.hlt_max_validation_rmse_mean is not None:
        if validation_rmse_mean is None:
            quality_issues.append("Validation RMSE gate requested but no validation set was evaluated.")
        elif validation_rmse_mean > float(args.hlt_max_validation_rmse_mean):
            quality_issues.append(
                "Mean validation RMSE above gate: "
                f"{validation_rmse_mean:.6g} > {float(args.hlt_max_validation_rmse_mean):.6g}."
            )
    if args.hlt_min_test_improvement_mean is not None:
        if test_improvement_mean is None:
            quality_issues.append("Untouched-test improvement gate requested but no test set was evaluated.")
        elif test_improvement_mean < float(args.hlt_min_test_improvement_mean):
            quality_issues.append(
                "Mean untouched-test improvement below gate: "
                f"{test_improvement_mean:.6g} < {float(args.hlt_min_test_improvement_mean):.6g}."
            )
    if args.hlt_max_test_rmse_mean is not None:
        if test_rmse_mean is None:
            quality_issues.append("Untouched-test RMSE gate requested but no test set was evaluated.")
        elif test_rmse_mean > float(args.hlt_max_test_rmse_mean):
            quality_issues.append(
                "Mean untouched-test RMSE above gate: "
                f"{test_rmse_mean:.6g} > {float(args.hlt_max_test_rmse_mean):.6g}."
            )
    if bool(args.hlt_require_jax_parity):
        if jax_log_density_result.get("parity_ok") is not True:
            quality_issues.append("JAX-vs-Python surrogate log-density parity gate failed.")
        if bool(args.hlt_jax_log_density_gradient) and jax_log_density_result.get("gradient_finite") is not True:
            quality_issues.append("The requested JAX surrogate log-density gradient is missing or nonfinite.")
    if bool(args.hlt_require_hmc) and surrogate_hmc_result.get("status") != "ok":
        quality_issues.append("HMC gate requested but surrogate HMC did not finish with status ok.")
    hmc_completed = surrogate_hmc_result.get("status") == "ok"
    hmc_r_hat = surrogate_hmc_result.get("max_rank_normalized_split_r_hat")
    hmc_bulk_ess = surrogate_hmc_result.get("min_bulk_ess")
    hmc_tail_ess = surrogate_hmc_result.get("min_tail_ess")
    if hmc_completed and args.hlt_max_hmc_r_hat is not None:
        if hmc_r_hat is None or not math.isfinite(float(hmc_r_hat)):
            quality_issues.append("HMC R-hat gate requested but diagnostics are unavailable.")
        elif float(hmc_r_hat) > float(args.hlt_max_hmc_r_hat):
            quality_issues.append(
                "Maximum rank-normalized split R-hat above gate: "
                f"{float(hmc_r_hat):.6g} > {float(args.hlt_max_hmc_r_hat):.6g}."
            )
    if hmc_completed and args.hlt_min_hmc_bulk_ess is not None:
        if hmc_bulk_ess is None or not math.isfinite(float(hmc_bulk_ess)):
            quality_issues.append("HMC bulk-ESS gate requested but diagnostics are unavailable.")
        elif float(hmc_bulk_ess) < float(args.hlt_min_hmc_bulk_ess):
            quality_issues.append(
                "Minimum bulk ESS below gate: "
                f"{float(hmc_bulk_ess):.6g} < {float(args.hlt_min_hmc_bulk_ess):.6g}."
            )
    if hmc_completed and args.hlt_min_hmc_tail_ess is not None:
        if hmc_tail_ess is None or not math.isfinite(float(hmc_tail_ess)):
            quality_issues.append("HMC tail-ESS gate requested but diagnostics are unavailable.")
        elif float(hmc_tail_ess) < float(args.hlt_min_hmc_tail_ess):
            quality_issues.append(
                "Minimum tail ESS below gate: "
                f"{float(hmc_tail_ess):.6g} < {float(args.hlt_min_hmc_tail_ess):.6g}."
            )
    if bool(args.hlt_require_solved_steady_state):
        if steady_state_mode == "fixed-reference":
            quality_issues.append("Solved steady-state gate requested but steady_state_mode=fixed-reference.")
        if steady_fallback_count_for_gate > 0:
            quality_issues.append(
                "Solved steady-state gate failed because "
                f"{steady_fallback_count_for_gate} theta draws used a reference fallback."
            )
        if steady_solved_count_for_gate != runtime_prepared_count:
            quality_issues.append(
                "Solved steady-state gate failed because solved count does not match prepared theta count: "
                f"{steady_solved_count_for_gate}/{runtime_prepared_count}."
            )
    if args.hlt_max_hmc_accepted_share is not None and surrogate_hmc_result.get("accepted_share") is not None:
        accepted_share = float(surrogate_hmc_result["accepted_share"])
        if accepted_share > float(args.hlt_max_hmc_accepted_share):
            quality_issues.append(
                "HMC accepted-share gate indicates a too-conservative chain: "
                f"{accepted_share:.6g} > {float(args.hlt_max_hmc_accepted_share):.6g}."
            )
    quality_gate = {
        "status": "ok" if not quality_issues else "failed",
        "issues": quality_issues,
        "require_full_target_success": bool(args.hlt_require_full_target_success),
        "full_success_applicable": bool(full_success_applicable),
        "target_success_unit": target_diagnostics.get("target_success_unit", "theta_path"),
        "theta_full_success_count": full_success_count,
        "runtime_prepared_theta_draws": runtime_prepared_count,
        "full_success_share": full_success_share,
        "min_full_success_share": float(args.hlt_min_full_success_share),
        "accepted_samples": accepted_samples,
        "min_accepted_samples": int(args.hlt_min_accepted_samples),
        "validation_improvement_mean": validation_improvement_mean,
        "min_validation_improvement_mean": args.hlt_min_validation_improvement_mean,
        "validation_rmse_mean": validation_rmse_mean,
        "max_validation_rmse_mean": args.hlt_max_validation_rmse_mean,
        "test_improvement_mean": test_improvement_mean,
        "min_test_improvement_mean": args.hlt_min_test_improvement_mean,
        "test_rmse_mean": test_rmse_mean,
        "max_test_rmse_mean": args.hlt_max_test_rmse_mean,
        "require_jax_parity": bool(args.hlt_require_jax_parity),
        "require_finite_jax_gradient": bool(args.hlt_require_jax_parity and args.hlt_jax_log_density_gradient),
        "require_hmc": bool(args.hlt_require_hmc),
        "max_hmc_accepted_share": args.hlt_max_hmc_accepted_share,
        "max_hmc_r_hat": args.hlt_max_hmc_r_hat,
        "min_hmc_bulk_ess": args.hlt_min_hmc_bulk_ess,
        "min_hmc_tail_ess": args.hlt_min_hmc_tail_ess,
        "observed_hmc_r_hat": hmc_r_hat,
        "observed_hmc_bulk_ess": hmc_bulk_ess,
        "observed_hmc_tail_ess": hmc_tail_ess,
        "require_solved_steady_state": bool(args.hlt_require_solved_steady_state),
        "steady_state_solved_count": int(steady_solved_count_for_gate),
        "steady_state_fallback_count": int(steady_fallback_count_for_gate),
    }
    status = "ok" if not quality_issues else "quality_gate_failed"

    steady_statuses = [str(row["steady_state_status"]) for row in steady_state_diagnostics]
    attempted_fallback_count = sum(status.startswith("fallback") for status in steady_statuses)
    attempted_solved_count = sum(status == "solved" for status in steady_statuses)
    target_builder_summary = str(args.hlt_target_builder).strip().lower()
    caveats = [
        "The likelihood block evaluates a trained-surrogate inversion likelihood.",
    ]
    if target_builder_summary == "batched-sep":
        caveats.insert(
            0,
            "SEP target generation uses fixed-config parsed-model batched JAX solves across theta draws per period.",
        )
        caveats.insert(
            1,
            "The batched target builder does not run the adaptive fallback ladder or auxiliary OBC-shock reinjection.",
        )
    elif target_builder_summary in {"grid-batched-sep", "grid_batched_sep", "feature-grid-batched-sep"}:
        caveats.insert(
            0,
            "SEP target generation labels independent ROM/adaptive-grid support points with batched JAX solves and trains from masked JAX arrays.",
        )
        caveats.insert(
            1,
            "The grid-batched target builder does not run the adaptive fallback ladder or auxiliary OBC-shock reinjection.",
        )
    else:
        caveats.insert(
            0,
            "SEP target generation is callback/Python-loop based for this target builder; ResNet training is GPU-native.",
        )
    likelihood_runtime_mode_summary = str(args.hlt_likelihood_runtime_mode).strip().lower()
    if likelihood_runtime_mode_summary == "full-jax":
        caveats.append(
            "Optional surrogate HMC recomputes steady states and first-order ROM matrices inside the JAX log density."
        )
    else:
        caveats.append(
            "Optional surrogate HMC samples a fixed-reference steady-state/fixed-ROM likelihood."
        )
    if steady_state_mode == "fixed-reference":
        caveats.append(
            "Uses a Julia-exported reference steady state for all draws; this is a fixed-SS smoke/stress test."
        )
    elif steady_state_mode == "solve-or-reference":
        caveats.append(
            "Attempts parameter-specific steady states and falls back to the Julia reference if a solve fails; inspect fallback_count."
        )
    else:
        caveats.append("Requires parameter-specific steady states; any failed solve aborts the run.")

    return {
        "status": status,
        "kind": result_kind,
        "backend": jax.default_backend(),
        "target_device": None if target_device is None else str(target_device),
        "model_name": model_name,
        "model_source": str(model_source),
        "equation_count": int(len(model.equations)),
        "parameter_count": int(len(model.parameter_names)),
        "payload_case": str(case["name"]),
        "input_names": list(input_names),
        "output_names": list(output_names),
        "caveats": caveats,
        "parse_s": parse_s,
        "runtime_prepare_s": runtime_prepare_s,
        "steady_state_s": steady_state_s,
        "first_order_s": first_order_s,
        "strict_solved_steady_state_preflight": strict_solved_steady_state,
        "pipeline_s": pipeline_s,
        "target_generation_s": target_generation_s,
        "surrogate_training_s": surrogate_training_s,
        "bundle_io_s": float(bundle_io_s),
        "n_vars": int(model.timings.nVars),
        "n_exo": int(model.timings.nExo),
        "parameter_subset": parameter_subset,
        "excluded_parameter_names": sorted(excluded_parameter_names),
        "hlt_parameter_set": str(args.hlt_parameter_set),
        "theta_draws": int(theta.shape[1]),
        "original_theta_draws": int(original_theta_draws),
        "runtime_kept_original_indices": kept_theta_indices,
        "steady_state_mode": steady_state_mode,
        "first_order_qme_algorithm": str(args.hlt_first_order_qme_algorithm),
        "likelihood_runtime_mode": likelihood_runtime_mode_summary,
        "likelihood_qme_algorithm": str(args.hlt_likelihood_qme_algorithm),
        "likelihood_static_rows_mode": str(args.hlt_likelihood_static_rows_mode),
        "steady_state_solved_count": int(steady_solved_count_for_gate),
        "steady_state_fallback_count": int(steady_fallback_count_for_gate),
        "steady_state_attempted_solved_count": int(attempted_solved_count),
        "steady_state_attempted_fallback_count": int(attempted_fallback_count),
        "steady_state_diagnostics": steady_state_diagnostics,
        "periods": periods,
        "sep_config": {
            "periods": int(sep_config.periods),
            "branching_order": int(sep_config.branching_order),
            "nnodes": int(sep_config.nnodes),
            "shock_scale": float(sep_config.shock_scale),
            "sparse_tree": bool(sep_config.sparse_tree),
            "max_iter": int(sep_config.max_iter),
            "tol": float(sep_config.tol),
            "accept_tol": float(sep_config.accept_tol),
            "linear_solver": str(sep_config.linear_solver),
            "fallback_solver": sep_config.fallback_solver,
            "stall_iters": int(sep_config.stall_iters),
            "line_search_norm": str(sep_config.line_search_norm),
            "positive_state_indices": [
                int(index) for index in sep_config.positive_state_indices
            ],
        },
        "target_diagnostics": target_diagnostics,
        "dataset_summary": result.dataset_summary,
        "surrogate_bundle_path": str(result.bundle_path)
        if surrogate_bundle_reused
        else (None if surrogate_bundle_saved_path is None else str(surrogate_bundle_saved_path)),
        "surrogate_bundle_reused": bool(surrogate_bundle_reused),
        "target_arrays_checkpoint_path": (
            str(target_arrays_checkpoint_path)
            if target_arrays_checkpoint_reused
            else (
                None
                if target_arrays_checkpoint_saved_path is None
                else str(target_arrays_checkpoint_saved_path)
            )
        ),
        "target_arrays_checkpoint_saved": target_arrays_checkpoint_saved_path is not None,
        "target_arrays_checkpoint_reused": bool(target_arrays_checkpoint_reused),
        "train_size": int(result.training.train_size),
        "val_size": int(result.training.val_size),
        "test_size": int(result.training.test_size),
        "train_dtype": str(result.training.metadata.get("train_dtype", args.train_dtype)),
        "training_metadata": result.training.metadata,
        "validation_rmse_mean": validation_rmse_mean,
        "validation_improvement_mean": validation_improvement_mean,
        "test_rmse_mean": test_rmse_mean,
        "test_improvement_mean": test_improvement_mean,
        "quality_gate": quality_gate,
        "surrogate_inversion_likelihood": likelihood_result,
        "likelihood_window": likelihood_window,
        "likelihood_payload_sha256": _sha256_file(args.hlt_payload),
        "likelihood_observation_source": case.get("observation_source"),
        "jax_surrogate_log_density": jax_log_density_result,
        "surrogate_hmc": surrogate_hmc_result,
    }


def scenario_defaults(mode: str) -> dict[str, Any]:
    if mode == "calibration":
        return {
            "samples": 4096,
            "theta_draws": 64,
            "epochs": 3,
            "batch_size": 512,
            "hidden": 64,
            "blocks": 2,
            "predict_reps": 5,
        }
    if mode == "training-scale":
        return {
            "samples": 200_000,
            "theta_draws": 1_000,
            "epochs": 20,
            "batch_size": 4096,
            "hidden": 192,
            "blocks": 4,
            "predict_reps": 20,
        }
    if mode == "full-scout":
        return {
            "samples": 1_000_000,
            "theta_draws": 5_000,
            "epochs": 40,
            "batch_size": 8192,
            "hidden": 256,
            "blocks": 5,
            "predict_reps": 20,
        }
    raise ValueError(f"Unknown scenario {mode!r}.")


def _apply_scenario_defaults(args: argparse.Namespace) -> argparse.Namespace:
    defaults = scenario_defaults(args.mode) if args.mode in {"calibration", "training-scale", "full-scout"} else {}
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.samples is None:
        args.samples = 4096
    if args.theta_draws is None:
        args.theta_draws = 64
    if args.epochs is None:
        args.epochs = 3
    if args.batch_size is None:
        args.batch_size = 512
    if args.hidden is None:
        args.hidden = 64
    if args.blocks is None:
        args.blocks = 2
    if args.predict_reps is None:
        args.predict_reps = 5
    return args


def build_plan(args: argparse.Namespace, shape: SyntheticHLTShape) -> dict[str, Any]:
    return {
        "status": "plan",
        "shape": shape.__dict__,
        "requested_mode": args.mode,
        "samples": int(args.samples),
        "theta_draws": int(args.theta_draws),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "hidden": int(args.hidden),
        "blocks": int(args.blocks),
        "train_dtype": str(args.train_dtype),
        "memory_estimate_bytes_float64": estimate_dataset_memory_bytes(
            shape=shape,
            samples=args.samples,
            dtype=np.float64,
        ),
        "memory_estimate_bytes_float32": estimate_dataset_memory_bytes(
            shape=shape,
            samples=args.samples,
            dtype=np.float32,
        ),
        "caveats": [
            "Surrogate training dtype is configurable with --train-dtype; frozen deployed surrogates are still materialized in float64.",
            "Synthetic fixed-shape batched rollout training can be profiled with --mode batched-training.",
            "Synthetic batched SEP target generation plus training can be profiled with --mode batched-sep-training.",
            "Actual parsed HLT target generation can use --hlt-target-builder batched-sep for fixed-config batched SEP across theta draws per period.",
            "Use --hlt-target-builder grid-batched-sep to label independent ROM/adaptive-grid support points with batched SEP and train directly from masked JAX arrays.",
            "Adaptive fallback ladders and auxiliary OBC-shock reinjection still use the sequential target-generation path.",
        ],
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=(
            "plan",
            "calibration",
            "training-scale",
            "full-scout",
            "batched-training",
            "sep-micro",
            "batched-sep-micro",
            "batched-sep-training",
            "parsed-batched-sep-training",
            "callback-dataset",
            "hlt-fixed-ss-smoke",
        ),
        default="calibration",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--theta-draws", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--train-dtype",
        choices=("float64", "float32"),
        default="float64",
        help=(
            "Dtype for NN training kernels. Use float32 on GPUs for throughput; "
            "the SEP solve, likelihood, and frozen surrogate serialization remain float64-oriented."
        ),
    )
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.0,
        help=(
            "Fraction reserved as a final untouched test partition. With --split-by-theta, "
            "entire parameter vectors are held out. Validation remains the calibration block."
        ),
    )
    parser.add_argument("--split-by-theta", action="store_true")
    parser.add_argument(
        "--calibrate-residual-shrinkage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Fit per-output residual-shrinkage factors on the validation partition. "
            "Disable for an untouched validation estimate unless a separate calibration "
            "partition is supplied by the surrounding protocol."
        ),
    )
    parser.add_argument("--seed", type=int, default=20260918)
    parser.add_argument(
        "--verbose-progress",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("VERBOSE_PROGRESS", False),
        help=(
            "Print detailed progress inside long batched target-generation loops. "
            "Can also be enabled with VERBOSE_PROGRESS=1."
        ),
    )
    parser.add_argument(
        "--progress-chunk-interval",
        type=int,
        default=int(os.environ.get("PROGRESS_CHUNK_INTERVAL", "1")),
        help="When verbose progress is enabled, log every Nth active SEP chunk.",
    )
    parser.add_argument("--predict-reps", type=int)
    parser.add_argument("--batched-mask-fraction", type=float, default=0.0)
    parser.add_argument("--only-full-success", action="store_true")
    parser.add_argument("--state-dim", type=int, default=40)
    parser.add_argument("--shock-dim", type=int, default=7)
    parser.add_argument("--theta-dim", type=int, default=18)
    parser.add_argument("--obs-dim", type=int, default=7)
    parser.add_argument("--callback-theta-draws", type=int, default=16)
    parser.add_argument("--callback-periods", type=int, default=32)
    parser.add_argument("--sep-state-dim", type=int, default=8)
    parser.add_argument("--sep-shock-dim", type=int, default=3)
    parser.add_argument("--sep-periods", type=int, default=4)
    parser.add_argument("--sep-order", type=int, default=1)
    parser.add_argument("--sep-nnodes", type=int, default=3)
    parser.add_argument(
        "--sep-shock-scale",
        type=float,
        default=1.0,
        help="Gauss-Hermite stochastic branch scale used by SEP expectations.",
    )
    parser.add_argument("--sep-sparse-tree", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sep-max-iter", type=int, default=8)
    parser.add_argument("--sep-tol", type=float, default=1e-8)
    parser.add_argument("--sep-accept-tol", type=float, default=1e-5)
    parser.add_argument("--sep-linear-solver", choices=("qr", "normal_equations"), default="qr")
    parser.add_argument(
        "--sep-fallback-solver",
        choices=("none", "qr", "normal_equations"),
        default="none",
    )
    parser.add_argument("--sep-stall-iters", type=int, default=4)
    parser.add_argument("--sep-line-search", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--sep-line-search-norm",
        choices=("inf", "l2"),
        default="inf",
        help=(
            "Residual merit norm used to accept SEP line-search steps. The strict "
            "convergence and acceptance gates always remain L-infinity norms."
        ),
    )
    parser.add_argument(
        "--sep-positive-state-names",
        default="",
        help=(
            "Optional comma-separated model variable names solved in log coordinates. "
            "This enforces positivity during SEP Newton iterations; an empty value "
            "preserves the level-coordinate solver."
        ),
    )
    parser.add_argument("--sep-reps", type=int, default=3)
    parser.add_argument("--sep-batch-size", type=int, default=64)
    parser.add_argument(
        "--skip-batched-sep-likelihood",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Skip the JAX likelihood-gradient smoke in --mode batched-sep-training. "
            "Use this for large target-generation throughput profiles where shock "
            "inversion/AD compilation would otherwise dominate the timing."
        ),
    )
    parser.add_argument(
        "--hlt-model-source",
        type=Path,
        default=ROOT / "benchmarks" / "model_sources" / "Smets_Wouters_2007_HLT.jl",
    )
    parser.add_argument(
        "--hlt-payload",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "test_payloads.json",
    )
    parser.add_argument("--hlt-case-name", default="medium_sw07_hlt")
    parser.add_argument(
        "--hlt-parameter-set",
        default="payload",
        help=(
            "HLT parameter subset to estimate: 'payload', 'sw07_safe_15', "
            "'sw07_safe_27', 'all', or a comma-separated list of parameter names."
        ),
    )
    parser.add_argument(
        "--hlt-exclude-parameter-names",
        default="",
        help=(
            "Comma-separated parameters held fixed and removed from the estimated subset. "
            "Use curvp for price-CES source ablations."
        ),
    )
    parser.add_argument("--hlt-periods", type=int, default=2)
    parser.add_argument("--hlt-theta-draws", type=int, default=2)
    parser.add_argument("--hlt-shock-scale", type=float, default=0.02)
    parser.add_argument("--hlt-parameter-perturbation", type=float, default=1e-6)
    parser.add_argument(
        "--hlt-theta-design",
        choices=("perturbation", "lhs", "centered-lhs", "prior", "grid"),
        default="perturbation",
        help=(
            "Theta design for HLT target generation. 'perturbation' preserves the old "
            "deterministic local grid; 'prior' and LHS methods require --hlt-theta-design-set."
        ),
    )
    parser.add_argument(
        "--hlt-theta-design-set",
        default="auto",
        help="Named parameter set used by non-perturbation theta designs, e.g. phase1_18params_narrow.",
    )
    parser.add_argument(
        "--hlt-theta-include-reference",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Prepend the model reference parameter vector to sampled theta designs.",
    )
    parser.add_argument(
        "--hlt-theta-design-checkpoint-path",
        type=Path,
        default=None,
        help=(
            "Named .npz theta design shared by paired HLT source-ablation runs. "
            "A reused checkpoint is projected by parameter name when a source intervention "
            "holds one sampled primitive fixed."
        ),
    )
    parser.add_argument(
        "--hlt-save-theta-design-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save the generated named theta design to --hlt-theta-design-checkpoint-path.",
    )
    parser.add_argument(
        "--hlt-reuse-theta-design-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Load and project the named theta design instead of resampling it.",
    )
    parser.add_argument(
        "--hlt-theta-original-indices",
        default="",
        help=(
            "Optional comma-separated columns from the unfiltered named theta design. "
            "Use the intersection from source-variant runtime preflights for paired runs."
        ),
    )
    parser.add_argument(
        "--hlt-drop-runtime-failures",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Drop theta draws whose steady-state or first-order runtime preparation fails.",
    )
    parser.add_argument(
        "--hlt-min-runtime-successful-theta",
        type=int,
        default=1,
        help="Minimum theta draws that must survive runtime preparation.",
    )
    parser.add_argument(
        "--hlt-runtime-preflight-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Run only the HLT theta steady-state/first-order runtime preflight "
            "and skip SEP target generation, surrogate training, likelihood, and HMC."
        ),
    )
    parser.add_argument(
        "--hlt-surrogate-bundle-path",
        type=Path,
        default=None,
        help=(
            "Portable surrogate bundle path. If omitted and --output is set, the "
            "HLT profile writes beside the JSON as '<stem>_surrogate_bundle.snn.npz'."
        ),
    )
    parser.add_argument(
        "--hlt-reuse-surrogate-bundle",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Load --hlt-surrogate-bundle-path and skip HLT SEP target generation/training. "
            "The runtime preflight and likelihood/HMC diagnostics still run."
        ),
    )
    parser.add_argument(
        "--hlt-target-arrays-checkpoint-path",
        type=Path,
        default=None,
        help=(
            "Portable fixed-shape target-array checkpoint path for grid-batched HLT SEP targets. "
            "If omitted and --output is set, the profile writes beside the JSON as "
            "'<stem>_target_arrays.npz'."
        ),
    )
    parser.add_argument(
        "--hlt-save-target-arrays-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "For --hlt-target-builder grid-batched-sep, save SEP target arrays immediately "
            "after target generation and before NN training."
        ),
    )
    parser.add_argument(
        "--hlt-reuse-target-arrays-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "For --hlt-target-builder grid-batched-sep, load --hlt-target-arrays-checkpoint-path "
            "and skip SEP target generation while still training a fresh surrogate."
        ),
    )
    parser.add_argument(
        "--hlt-target-builder",
        choices=("adaptive-sep", "batched-sep", "grid-batched-sep", "callback"),
        default="adaptive-sep",
        help=(
            "How to build HLT surrogate targets. 'adaptive-sep' tries an ordered "
            "ladder of accepted SEP solves per theta-period and records diagnostics; "
            "'batched-sep' uses one fixed parsed-model batched SEP solve per period; "
            "'grid-batched-sep' labels independent ROM-grid support points with "
            "batched SEP and trains from fixed-shape JAX arrays; "
            "'callback' preserves the original one-config callback path."
        ),
    )
    parser.add_argument(
        "--hlt-target-min-stable-periods",
        type=int,
        default=-1,
        help=(
            "Minimum stable prefix length needed to keep a theta draw. "
            "Use -1 to require the requested HLT period count."
        ),
    )
    parser.add_argument(
        "--hlt-sep-batch-chunk-size",
        type=int,
        default=0,
        help=(
            "For --hlt-target-builder batched-sep or grid-batched-sep, split "
            "theta/grid draws into GPU microbatches of this size before forming "
            "dense SEP Jacobians. Use 0 to solve all draws in one batch."
        ),
    )
    parser.add_argument(
        "--hlt-batched-sep-continuation-scales",
        default="",
        help=(
            "Optional strictly increasing stochastic-scale homotopy used only to retry "
            "draws that fail the direct batched SEP solve. The final value must equal "
            "--sep-shock-scale; an empty value disables retries."
        ),
    )
    parser.add_argument(
        "--hlt-sep-order-ladder",
        default="auto",
        help=(
            "Comma-separated SEP branching-order candidates for adaptive HLT targets. "
            "'auto' starts with --sep-order and optionally appends 0."
        ),
    )
    parser.add_argument(
        "--hlt-sep-periods-ladder",
        default="auto",
        help=(
            "Comma-separated SEP horizon candidates for adaptive HLT targets. "
            "'auto' tries --sep-periods first and then 1 if different."
        ),
    )
    parser.add_argument(
        "--hlt-adaptive-include-order-zero",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether the adaptive HLT target ladder may fall back to deterministic order-0 SEP.",
    )
    parser.add_argument(
        "--hlt-sep-max-iter-ladder",
        default="auto",
        help="Comma-separated max-iteration candidates for adaptive HLT SEP targets; 'auto' uses --sep-max-iter.",
    )
    parser.add_argument(
        "--hlt-sep-shock-scale-ladder",
        default="1.0,0.5,0.25,0.1,0.0",
        help="Comma-separated deterministic-shock multipliers for adaptive HLT SEP target attempts.",
    )
    parser.add_argument("--hlt-target-max-logged-failures", type=int, default=20)
    parser.add_argument(
        "--hlt-require-full-target-success",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Quality gate: require every runtime-prepared theta draw to produce a full SEP target path.",
    )
    parser.add_argument("--hlt-min-full-success-share", type=float, default=0.0)
    parser.add_argument("--hlt-min-accepted-samples", type=int, default=1)
    parser.add_argument("--hlt-min-validation-improvement-mean", type=float, default=None)
    parser.add_argument("--hlt-max-validation-rmse-mean", type=float, default=None)
    parser.add_argument("--hlt-min-test-improvement-mean", type=float, default=None)
    parser.add_argument("--hlt-max-test-rmse-mean", type=float, default=None)
    parser.add_argument("--hlt-require-jax-parity", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--hlt-require-hmc", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--hlt-max-hmc-accepted-share", type=float, default=None)
    parser.add_argument("--hlt-max-hmc-r-hat", type=float, default=None)
    parser.add_argument("--hlt-min-hmc-bulk-ess", type=float, default=None)
    parser.add_argument("--hlt-min-hmc-tail-ess", type=float, default=None)
    parser.add_argument(
        "--hlt-steady-state-mode",
        choices=("fixed-reference", "solve", "solve-or-reference"),
        default="fixed-reference",
        help=(
            "How the actual HLT smoke runner handles parameter-dependent steady states. "
            "'fixed-reference' preserves the Julia payload steady state; 'solve' requires "
            "a successful Python steady-state solve for each theta draw; "
            "'solve-or-reference' records failures and falls back to the reference."
        ),
    )
    parser.add_argument("--hlt-steady-state-tol", type=float, default=1e-10)
    parser.add_argument("--hlt-steady-state-max-iter", type=int, default=100)
    parser.add_argument(
        "--hlt-require-solved-steady-state",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Quality gate: require every runtime-prepared theta draw to use a solved parameter-specific steady state.",
    )
    parser.add_argument(
        "--hlt-first-order-qme-algorithm",
        choices=("doubling", "schur", "schur_gpu"),
        default="schur",
        help="QME algorithm used by the Python first-order runtime for HLT target generation.",
    )
    parser.add_argument("--hlt-likelihood-periods", type=int, default=1)
    parser.add_argument(
        "--hlt-require-likelihood-periods", action=argparse.BooleanOptionalAction, default=False,
        help="Fail before model preparation when the payload supplies fewer than the requested likelihood periods.",
    )
    parser.add_argument(
        "--hlt-likelihood-runtime-mode",
        choices=("fixed-reference", "full-jax"),
        default="fixed-reference",
        help=(
            "'fixed-reference' keeps the old HMC smoke path with frozen steady state and ROM; "
            "'full-jax' recomputes steady state and first-order matrices inside the JAX log density."
        ),
    )
    parser.add_argument(
        "--hlt-likelihood-qme-algorithm",
        choices=("doubling", "schur", "schur_gpu"),
        default="schur",
        help="QME algorithm used by the full-JAX likelihood runtime.",
    )
    parser.add_argument(
        "--hlt-likelihood-static-rows-mode",
        choices=("reference", "none"),
        default="reference",
        help=(
            "Static present-only equation rows passed to the full-JAX first-order solve. "
            "'reference' avoids differentiating complete QR; 'none' uses generic QR and is mainly diagnostic."
        ),
    )
    parser.add_argument("--hlt-likelihood-on-failure", type=float, default=-1e12)
    parser.add_argument("--hlt-surrogate-inversion-maxit", type=int, default=4)
    parser.add_argument("--hlt-surrogate-inversion-tol", type=float, default=1e-5)
    parser.add_argument("--hlt-surrogate-inversion-lambda", type=float, default=1e-4)
    parser.add_argument(
        "--hlt-surrogate-gate-mode",
        choices=("all", "hard", "soft"),
        default="soft",
        help=(
            "Gate the nonlinear residual correction using standardized structural shocks and "
            "linear-ROM forecast errors. 'all' applies the NN correction in every period."
        ),
    )
    parser.add_argument("--hlt-surrogate-gate-target-share", type=float, default=0.25)
    parser.add_argument("--hlt-surrogate-gate-beta-eps", type=float, default=1.0)
    parser.add_argument("--hlt-surrogate-gate-beta-y", type=float, default=1.0)
    parser.add_argument("--hlt-jax-log-density-smoke", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hlt-jax-log-density-gradient", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hlt-jax-staged-gradient", action="store_true",
                        help="Compile the model and likelihood parts of the full JAX gradient separately.")
    parser.add_argument("--hlt-jax-component-gradient", action="store_true",
                        help="Compile the steady state, Jacobian, ROM, and likelihood pullbacks separately.")
    parser.add_argument("--hlt-jax-implicit-steady-gradient", action="store_true",
                        help="Differentiate the converged steady-state equations in the component gradient.")
    parser.add_argument(
        "--hlt-jax-log-density-repeat-evals",
        type=int,
        default=0,
        help="Number of post-compile repeated JAX log-density evaluations to time.",
    )
    parser.add_argument(
        "--hlt-jax-log-density-repeat-perturbation",
        type=float,
        default=0.0,
        help="Add alternating +/- perturbations of this size to theta during repeat timing.",
    )
    parser.add_argument(
        "--hlt-jax-log-density-batch-size",
        type=int,
        default=0,
        help="Batch size for vmapped post-smoke JAX log-density timing.",
    )
    parser.add_argument(
        "--hlt-jax-log-density-batch-repeat-evals",
        type=int,
        default=0,
        help="Number of post-compile vmapped JAX log-density batches to time.",
    )
    parser.add_argument(
        "--hlt-jax-log-density-batch-perturbation",
        type=float,
        default=0.0,
        help="Theta perturbation step used across vmapped log-density batch entries.",
    )
    parser.add_argument("--hlt-jax-shock-solver", choices=("rom", "surrogate"), default="rom")
    parser.add_argument("--hlt-jax-batch-replay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hlt-jax-differentiate-shocks", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--hlt-jax-python-parity-tol", type=float, default=1e-7)
    parser.add_argument(
        "--hlt-jax-python-parity-rtol",
        type=float,
        default=1e-9,
        help=(
            "Relative tolerance for Python-vs-JAX log-density parity. The effective "
            "tolerance is atol + rtol * max(abs(Python value), 1)."
        ),
    )
    parser.add_argument("--hlt-surrogate-hmc-warmup", type=int, default=0)
    parser.add_argument("--hlt-surrogate-hmc-samples", type=int, default=0)
    parser.add_argument("--hlt-surrogate-hmc-chains", type=int, default=1)
    parser.add_argument(
        "--hlt-surrogate-hmc-gradient-mode",
        choices=("target", "fixed-reference-corrected"),
        default="target",
        help=(
            "'target' differentiates the selected likelihood during leapfrog. "
            "'fixed-reference-corrected' uses the cheap fixed-reference likelihood "
            "for trajectories and the selected likelihood for an exact endpoint "
            "Metropolis correction."
        ),
    )
    parser.add_argument(
        "--hlt-surrogate-hmc-chain-batch-size",
        type=int,
        default=0,
        help=(
            "Compile and run surrogate HMC in batches of this many chains, then "
            "concatenate post-warmup draws. Use 0 for the legacy monolithic chain graph."
        ),
    )
    parser.add_argument("--hlt-surrogate-hmc-leapfrog-steps", type=int, default=4)
    parser.add_argument("--hlt-surrogate-hmc-step-size", type=float, default=0.05)
    parser.add_argument("--hlt-surrogate-hmc-target-accept-prob", type=float, default=0.8)
    parser.add_argument("--hlt-surrogate-hmc-initial-jitter", type=float, default=0.02)
    parser.add_argument("--hlt-surrogate-hmc-prior-width-scale", type=float, default=0.01)
    parser.add_argument("--hlt-surrogate-hmc-prior-width-floor", type=float, default=1e-4)
    parser.add_argument("--hlt-surrogate-hmc-no-adapt-step-size", action="store_true")
    parser.add_argument(
        "--hlt-surrogate-hmc-min-accepted-share",
        type=float,
        default=0.01,
        help="Automatically retry with a smaller initial step size if HMC acceptance is below this share.",
    )
    parser.add_argument(
        "--hlt-surrogate-hmc-max-accepted-share",
        type=float,
        default=None,
        help="Automatically retry with a larger initial step size if HMC acceptance is above this share.",
    )
    parser.add_argument(
        "--hlt-surrogate-hmc-max-retries",
        type=int,
        default=3,
        help="Maximum number of HMC retries after low- or high-acceptance pilot runs.",
    )
    parser.add_argument(
        "--hlt-surrogate-hmc-retry-step-size-factor",
        type=float,
        default=0.25,
        help="Multiplicative initial-step-size shrinkage applied on each HMC retry.",
    )
    parser.add_argument(
        "--hlt-surrogate-hmc-retry-step-size-growth-factor",
        type=float,
        default=2.0,
        help="Multiplicative initial-step-size growth applied on high-acceptance HMC retries.",
    )
    parser.add_argument(
        "--hlt-surrogate-hmc-draws-output",
        type=Path,
        default=None,
        help="Optional .npz path for selected post-warmup surrogate HMC draws.",
    )
    parser.add_argument("--hlt-surrogate-hmc-seed", type=int, default=20260923)
    parser.add_argument("--output", type=Path)
    return _apply_scenario_defaults(parser.parse_args(argv))


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.require_gpu and jax.default_backend() != "gpu":
        raise RuntimeError(f"GPU was required, but JAX default backend is {jax.default_backend()!r}.")

    shape = SyntheticHLTShape(
        state_dim=int(args.state_dim),
        shock_dim=int(args.shock_dim),
        theta_dim=int(args.theta_dim),
        obs_dim=int(args.obs_dim),
    )
    payload: dict[str, Any] = {
        "environment": environment_report(),
        "plan": build_plan(args, shape),
        "results": {},
    }
    if args.mode == "plan":
        pass
    elif args.mode in {"calibration", "training-scale", "full-scout"}:
        payload["results"]["training"] = run_training_profile(args, shape)
        payload["results"]["prediction"] = run_prediction_profile(args, shape)
        payload["results"]["callback_dataset"] = run_callback_dataset_profile(args, shape)
        if args.mode == "calibration":
            payload["results"]["sep_micro"] = run_sep_micro_profile(args)
    elif args.mode == "batched-training":
        payload["results"]["batched_training"] = run_batched_training_profile(args, shape)
    elif args.mode == "sep-micro":
        payload["results"]["sep_micro"] = run_sep_micro_profile(args)
    elif args.mode == "batched-sep-micro":
        payload["results"]["batched_sep_micro"] = run_batched_sep_micro_profile(args)
    elif args.mode == "batched-sep-training":
        payload["results"]["batched_sep_training"] = run_batched_sep_training_profile(args, shape)
    elif args.mode == "parsed-batched-sep-training":
        payload["results"]["parsed_batched_sep_training"] = run_parsed_batched_sep_training_profile(args)
    elif args.mode == "callback-dataset":
        payload["results"]["callback_dataset"] = run_callback_dataset_profile(args, shape)
    elif args.mode == "hlt-fixed-ss-smoke":
        payload["results"]["hlt_fixed_ss_smoke"] = run_hlt_fixed_steady_state_profile(args)
    else:
        raise ValueError(f"Unsupported mode {args.mode!r}.")

    out_path = args.output
    if out_path is None:
        stamp = time.strftime("%Y%m%dT%H%M%S")
        out_path = DEFAULT_RESULTS_DIR / f"{args.mode}_{stamp}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json_payload = json.dumps(_jsonable(payload), indent=2, sort_keys=True)
    out_path.write_text(json_payload, encoding="utf-8")
    suppress_stdout = str(os.environ.get("PROFILE_SUPPRESS_JSON_STDOUT", "0")).strip().lower()
    if suppress_stdout not in {"1", "true", "yes", "on"}:
        print(json_payload)
    else:
        _progress(f"suppressed full JSON stdout; payload is in {out_path}")
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
