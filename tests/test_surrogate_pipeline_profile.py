from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from surrogatenn_dsge import FrozenMLP, NormStats, load_surrogate_bundle, save_surrogate_bundle


def _load_profile_module():
    root = Path(__file__).resolve().parents[1]
    script = root / "benchmarks" / "profile_surrogate_pipeline_gpu.py"
    spec = importlib.util.spec_from_file_location("profile_surrogate_pipeline_gpu", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_synthetic_hlt_dataset_has_expected_shapes_and_residual_signal() -> None:
    mod = _load_profile_module()
    shape = mod.SyntheticHLTShape(state_dim=5, shock_dim=2, theta_dim=3, obs_dim=2)
    dataset = mod.make_synthetic_hlt_surrogate_dataset(
        samples=24,
        theta_draws=4,
        shape=shape,
        seed=123,
    )

    assert dataset.X.shape == (10, 24)
    assert dataset.Y.shape == (7, 24)
    assert dataset.Y_rom.shape == (7, 24)
    assert dataset.theta.shape == (3, 4)
    assert dataset.target_mode == "fom_full"
    assert np.isfinite(dataset.X).all()
    assert np.isfinite(dataset.Y).all()
    assert float(np.sqrt(np.mean((dataset.Y - dataset.Y_rom) ** 2))) > 0.0
    np.testing.assert_array_equal(np.unique(dataset.theta_ids), np.arange(4))


def test_hlt_likelihood_window_reports_fixture_truncation_and_enforces_requested_length() -> None:
    mod = _load_profile_module()
    case = {"observations": np.zeros((7, 80))}
    assert mod._hlt_likelihood_window(case, 184, require_full=False) == {
        "requested": 184, "available": 80, "used": 80, "truncated": True,
    }
    with pytest.raises(ValueError, match="requests 184 periods.*supplies 80"):
        mod._hlt_likelihood_window(case, 184, require_full=True)
    assert mod._hlt_likelihood_window({"observations": np.zeros((7, 184))}, 184, require_full=True)["used"] == 184


def test_staged_hlt_gradient_preserves_direct_and_model_derivatives() -> None:
    mod = _load_profile_module()
    jax, jnp = mod.jax, mod.jnp

    def runtime(theta):
        return (theta**2, jnp.sum(theta)), jnp.all(theta > 0)

    def likelihood(theta, model_values):
        state, scale = model_values
        return jnp.dot(state, theta) + scale**2

    evaluate = mod._staged_hlt_value_and_grad(runtime, likelihood, -123.0)
    theta = jnp.array([0.25, 1.5], dtype=jnp.float64)
    value, gradient = evaluate(theta)
    reference_value, reference_gradient = jax.value_and_grad(lambda x: likelihood(x, runtime(x)[0]))(theta)
    np.testing.assert_allclose(value, reference_value)
    np.testing.assert_allclose(gradient, reference_gradient)
    invalid_value, invalid_gradient = evaluate(-theta)
    assert invalid_value == -123.0
    np.testing.assert_array_equal(invalid_gradient, np.zeros(2))


def test_component_hlt_gradient_matches_gradient_of_the_composition() -> None:
    mod = _load_profile_module()
    jax, jnp = mod.jax, mod.jnp

    def steady(theta):
        return (theta**2, theta + 1), jnp.all(theta > 0)

    def jacobian(state, parameters):
        return state * parameters

    def rom(matrix):
        return (jnp.sin(matrix), matrix**2), jnp.all(jnp.isfinite(matrix))

    def likelihood(theta, runtime):
        state, transition, impact = runtime
        return jnp.sum((state + transition) * theta + impact)

    def combined(theta):
        state, parameters = steady(theta)[0]
        transition, impact = rom(jacobian(state, parameters))[0]
        return likelihood(theta, (state, transition, impact))

    evaluate = mod._component_hlt_value_and_grad(steady, jacobian, rom, likelihood, jnp.asarray(-123.0))
    theta = jnp.array([0.25, 1.5])
    actual = evaluate(theta)
    expected = jax.value_and_grad(combined)(theta)
    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-6)
    np.testing.assert_allclose(actual[1], expected[1], rtol=1e-6)
    value, gradient = evaluate(-theta)
    assert value == -123.0
    np.testing.assert_array_equal(gradient, np.zeros(2))


def test_hlt_implicit_steady_pullback_differentiates_calibration_equations() -> None:
    mod = _load_profile_module()
    jax, jnp = mod.jax, mod.jnp
    model = SimpleNamespace(
        steady_state_names=("state",),
        _active_parameter_equation_indices=lambda **_: (0,),
        _active_parameter_target_indices=lambda **_: (1,),
        _apply_default_calibrated_parameter_guess_jax=lambda parameters, **_: parameters,
        _steady_state_residual_jax_fn=lambda state, theta, calibrated: jnp.array([state - theta * calibrated]),
        _parameter_equation_residual_jax_fn=lambda state, theta, calibrated: jnp.array([3 * calibrated - state - theta]),
        _expand_to_full_steady_state_jax=lambda state: jnp.concatenate((state, 2 * state)),
        _extract_base_steady_state_jax=lambda steady: steady[:1],
    )

    def parameter_vector(theta):
        return jnp.stack((theta[0], jnp.asarray(0.0)))

    def solved(theta):
        calibrated = theta[0] / (3 - theta[0])
        state = theta[0] * calibrated
        return jnp.stack((state, 2 * state)), jnp.stack((theta[0], calibrated))

    theta = jnp.asarray([0.5], dtype=jnp.float64)
    steady, parameters = solved(theta)
    cotangent = (jnp.asarray([1.5, 0.8]), jnp.asarray([0.25, 0.75]))
    implicit = mod._implicit_hlt_steady_pullback(model, parameter_vector)
    expected = jax.vjp(solved, theta)[1](cotangent)[0]
    np.testing.assert_allclose(implicit(theta, steady, parameters, cotangent), expected, rtol=1e-8)


def test_memory_estimate_counts_core_arrays() -> None:
    mod = _load_profile_module()
    shape = mod.SyntheticHLTShape(state_dim=5, shock_dim=2, theta_dim=3, obs_dim=2)
    memory = mod.estimate_dataset_memory_bytes(shape=shape, samples=11, dtype=np.float64)

    assert memory["X"] == 10 * 11 * 8
    assert memory["Y"] == 7 * 11 * 8
    assert memory["Y_rom"] == 7 * 11 * 8
    assert memory["theta_ids"] == 11 * 8
    assert memory["total_core_arrays"] == memory["X"] + 2 * memory["Y"] + memory["theta_ids"]


def test_hlt_theta_design_prior_includes_reference_column() -> None:
    mod = _load_profile_module()
    subset_names = (
        "crhoa",
        "crhob",
        "crhog",
        "crhoqs",
        "crhopinf",
        "crhow",
        "crhoms",
        "z_ea",
        "z_eb",
        "z_eg",
        "z_eqs",
        "z_epinf",
        "z_ew",
        "z_em",
        "cprobp",
        "cindp",
        "curvp",
        "cprobw",
    )
    parameter_names = tuple(["unused", *subset_names])
    base_parameters = np.arange(len(parameter_names), dtype=np.float64) + 0.25

    theta, subset_idx, diagnostics = mod._make_hlt_theta_design(
        base_parameters=base_parameters,
        parameter_names=parameter_names,
        subset_names=subset_names,
        draws=5,
        perturbation=0.0,
        design="prior",
        design_set="phase1_18params_narrow",
        seed=123,
        include_reference=True,
    )

    assert theta.shape == (18, 5)
    assert subset_idx == list(range(1, 19))
    np.testing.assert_allclose(theta[:, 0], base_parameters[subset_idx], rtol=0, atol=0)
    assert diagnostics["design"] == "prior"
    assert diagnostics["include_reference"] is True
    assert diagnostics["sample_summary"]["sample_count"] == 4
    assert np.isfinite(theta).all()


def test_perturbation_design_can_reserve_reference_column() -> None:
    mod = _load_profile_module()
    base = np.asarray([1.5, 0.125], dtype=np.float64)

    theta, subset_idx, diagnostics = mod._make_hlt_theta_design(
        base_parameters=base,
        parameter_names=("ϕᵖⁱ", "ϕʸ"),
        subset_names=("ϕᵖⁱ", "ϕʸ"),
        draws=4,
        perturbation=0.1,
        design="perturbation",
        seed=7,
        include_reference=True,
    )

    assert subset_idx == [0, 1]
    assert diagnostics["include_reference"] is True
    np.testing.assert_allclose(theta[:, 0], base, rtol=0, atol=0)
    assert theta.shape == (2, 4)
    assert np.any(theta[:, 1:] != base[:, None])


def test_named_theta_checkpoint_projects_excluded_source_parameter(tmp_path) -> None:
    mod = _load_profile_module()
    checkpoint = tmp_path / "shared_theta.npz"
    names = ("rho", "curvp", "sigma")
    base = np.asarray([0.5, 10.0, 0.2], dtype=np.float64)

    full_theta, _, saved = mod._make_hlt_theta_design(
        base_parameters=base,
        parameter_names=names,
        subset_names=names,
        draws=5,
        perturbation=0.1,
        design="perturbation",
        include_reference=True,
        checkpoint_path=checkpoint,
        save_checkpoint=True,
    )
    projected_theta, subset_idx, reused = mod._make_hlt_theta_design(
        base_parameters=base,
        parameter_names=names,
        subset_names=("rho", "sigma"),
        draws=5,
        perturbation=999.0,
        design="prior",
        design_set="unused_because_checkpoint_is_authoritative",
        checkpoint_path=checkpoint,
        reuse_checkpoint=True,
    )

    assert saved["checkpoint_saved"] is True
    assert len(saved["checkpoint_sha256"]) == 64
    assert subset_idx == [0, 2]
    np.testing.assert_array_equal(projected_theta, full_theta[[0, 2], :])
    assert reused["design"] == "checkpoint"
    assert reused["checkpoint_parameter_names"] == names
    assert reused["checkpoint_projected_parameter_names"] == ("rho", "sigma")


def test_theta_checkpoint_rejects_missing_projected_parameter(tmp_path) -> None:
    mod = _load_profile_module()
    checkpoint = tmp_path / "shared_theta.npz"
    mod._save_hlt_theta_design_checkpoint(
        checkpoint,
        theta=np.ones((2, 3), dtype=np.float64),
        parameter_names=("rho", "sigma"),
        metadata={"design": "test"},
    )

    with pytest.raises(ValueError, match="does not contain every requested parameter"):
        mod._make_hlt_theta_design(
            base_parameters=np.ones(3, dtype=np.float64),
            parameter_names=("rho", "sigma", "curvp"),
            subset_names=("rho", "curvp"),
            draws=3,
            perturbation=0.0,
            checkpoint_path=checkpoint,
            reuse_checkpoint=True,
        )


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "benchmarks/model_sources/Smets_Wouters_2007_HLT.jl").is_file(),
    reason="Requires the separately supplied HLT model; see THIRD_PARTY_NOTICES.md",
)
def test_hlt_runtime_uses_steady_state_resolved_calibration_parameters() -> None:
    mod = _load_profile_module()
    root = Path(__file__).resolve().parents[1]
    case = mod._load_hlt_payload_case(
        SimpleNamespace(
            hlt_payload=root / "benchmarks" / "results" / "test_payloads.json",
            hlt_case_name="medium_sw07_hlt",
        )
    )
    model = mod.parse_macro_model(
        (root / "benchmarks" / "model_sources" / "Smets_Wouters_2007_HLT.jl").read_text()
    )
    reference_steady_state = np.asarray(case["reference_steady_state"], dtype=np.float64)
    base_parameters = np.asarray(model.parameter_values, dtype=np.float64)
    parameter_subset = list(mod._select_hlt_parameter_subset(model, case, "phase1_18params_narrow"))
    theta, subset_idx, _ = mod._make_hlt_theta_design(
        base_parameters=base_parameters,
        parameter_names=model.parameter_names,
        subset_names=parameter_subset,
        draws=16,
        perturbation=0.0,
        design="prior",
        design_set="phase1_18params_narrow",
        seed=20260918,
        include_reference=True,
    )
    raw_parameters = base_parameters.copy()
    raw_parameters[subset_idx] = theta[:, 0]

    steady_state_result = model.solve_steady_state(
        parameter_values=raw_parameters,
        initial_guess=reference_steady_state,
        tol=1e-10,
        max_iter=200,
    )
    resolved, used_resolved, max_delta = mod._hlt_runtime_parameters_from_steady_state_result(
        raw_parameters,
        steady_state_result,
    )

    name_to_index = {name: idx for idx, name in enumerate(model.parameter_names)}
    assert steady_state_result.converged
    assert used_resolved is True
    assert max_delta > 0.1
    np.testing.assert_allclose(
        resolved,
        np.asarray(steady_state_result.parameter_values, dtype=np.float64),
        rtol=0,
        atol=0,
    )
    assert not np.isclose(resolved[name_to_index["cpie"]], raw_parameters[name_to_index["cpie"]])
    assert not np.isclose(resolved[name_to_index["mcflex"]], raw_parameters[name_to_index["mcflex"]])


def test_hlt_runtime_preflight_only_flag_is_parsed() -> None:
    mod = _load_profile_module()

    args = mod.parse_args(
        [
            "--mode",
            "hlt-fixed-ss-smoke",
            "--hlt-runtime-preflight-only",
        ]
    )

    assert args.hlt_runtime_preflight_only is True


def test_residual_shrinkage_calibration_can_be_disabled_for_honest_holdout() -> None:
    mod = _load_profile_module()

    default_args = mod.parse_args(["--mode", "hlt-fixed-ss-smoke"])
    evidence_args = mod.parse_args(
        ["--mode", "hlt-fixed-ss-smoke", "--no-calibrate-residual-shrinkage"]
    )

    assert default_args.calibrate_residual_shrinkage is True
    assert evidence_args.calibrate_residual_shrinkage is False


def test_gali_payload_uses_standardized_innovations_without_double_scaling() -> None:
    mod = _load_profile_module()
    root = Path(__file__).resolve().parents[1]
    case = mod._load_hlt_payload_case(
        SimpleNamespace(
            hlt_payload=root / "benchmarks" / "gali_nonlinear_pilot_payload.json",
            hlt_case_name="gali_full_nonlinear_reduced_pilot",
        )
    )
    model = mod.parse_macro_model(
        (root / "benchmarks" / "model_sources" / "Gali_2015_chapter_3_nonlinear.jl").read_text()
    )

    mod._validate_gali_standardized_innovations(model, case)
    assert set(case["shock_sigmas"].values()) == {1.0}

    invalid = dict(case)
    invalid["shock_sigmas"] = {**case["shock_sigmas"], "eps_a": 0.01}
    with pytest.raises(ValueError, match="already apply std_a"):
        mod._validate_gali_standardized_innovations(model, invalid)


def test_hlt_surrogate_bundle_path_defaults_to_output_stem(tmp_path) -> None:
    mod = _load_profile_module()
    output = tmp_path / "hlt_debug.json"
    explicit = tmp_path / "explicit_bundle.snn.npz"
    explicit_checkpoint = tmp_path / "explicit_target_arrays.npz"

    default_args = mod.parse_args(
        [
            "--mode",
            "hlt-fixed-ss-smoke",
            "--output",
            str(output),
        ]
    )
    explicit_args = mod.parse_args(
        [
            "--mode",
            "hlt-fixed-ss-smoke",
            "--output",
            str(output),
            "--hlt-surrogate-bundle-path",
            str(explicit),
            "--hlt-target-arrays-checkpoint-path",
            str(explicit_checkpoint),
        ]
    )

    assert mod._bundle_path_from_args(default_args) == tmp_path / "hlt_debug_surrogate_bundle.snn.npz"
    assert mod._bundle_path_from_args(explicit_args) == explicit
    assert mod._target_arrays_checkpoint_path_from_args(default_args) == tmp_path / "hlt_debug_target_arrays.npz"
    assert mod._target_arrays_checkpoint_path_from_args(explicit_args) == explicit_checkpoint


def test_loaded_hlt_surrogate_bundle_adapter_and_validation(tmp_path) -> None:
    mod = _load_profile_module()
    norm = NormStats(
        mu_x=np.zeros(3),
        sigma_x=np.ones(3),
        mu_y=np.zeros(2),
        sigma_y=np.ones(2),
    )
    frozen = FrozenMLP(
        W1=np.full((4, 3), 0.05),
        b1=np.zeros(4),
        W2=np.full((2, 4), 0.10),
        b2=np.zeros(2),
        W3=None,
        b3=None,
        norm=norm,
        d_in=3,
        d_out=2,
    )
    bundle_path = save_surrogate_bundle(
        tmp_path / "hlt_bundle.snn.npz",
        frozen,
        metadata={
            "parameter_subset": ["rho"],
            "train_size": 5,
            "val_size": 2,
            "dataset_summary": {"n_samples": 7},
        },
    )

    bundle = load_surrogate_bundle(bundle_path, device="cpu")
    training = mod._training_namespace_from_bundle(bundle)

    assert training.train_size == 5
    assert training.val_size == 2
    assert training.metadata["dataset_summary"] == {"n_samples": 7}
    mod._validate_loaded_hlt_surrogate(
        frozen=training.frozen,
        input_names=("x", "eps", "rho"),
        output_names=("y", "x[1]"),
        parameter_subset=("rho",),
        metadata=training.metadata,
    )
    with pytest.raises(ValueError, match="parameter subset"):
        mod._validate_loaded_hlt_surrogate(
            frozen=training.frozen,
            input_names=("x", "eps", "rho"),
            output_names=("y", "x[1]"),
            parameter_subset=("beta",),
            metadata=training.metadata,
        )
    with pytest.raises(ValueError, match="input dimension"):
        mod._validate_loaded_hlt_surrogate(
            frozen=training.frozen,
            input_names=("x", "eps"),
            output_names=("y", "x[1]"),
            parameter_subset=("rho",),
            metadata=training.metadata,
        )


def test_training_profile_tiny_cpu_smoke() -> None:
    mod = _load_profile_module()
    args = mod.parse_args(
        [
            "--mode",
            "calibration",
            "--device",
            "cpu",
            "--samples",
            "32",
            "--theta-draws",
            "4",
            "--epochs",
            "1",
            "--batch-size",
            "16",
            "--hidden",
            "8",
            "--blocks",
            "0",
            "--state-dim",
            "4",
            "--shock-dim",
            "2",
            "--theta-dim",
            "3",
            "--obs-dim",
            "2",
        ]
    )
    shape = mod.SyntheticHLTShape(state_dim=4, shock_dim=2, theta_dim=3, obs_dim=2)
    result = mod.run_training_profile(args, shape)

    assert result["status"] == "ok"
    assert result["samples"] == 32
    assert result["train_size"] > 0
    assert result["train_dtype"] == "float64"
    assert result["training_loop"] == "epoch_scan"
    assert result["train_s"] >= 0.0


def test_synthetic_batched_hlt_rollout_arrays_include_masked_failures() -> None:
    mod = _load_profile_module()
    shape = mod.SyntheticHLTShape(state_dim=4, shock_dim=2, theta_dim=3, obs_dim=2)
    arrays = mod.make_synthetic_hlt_batched_rollout_arrays(
        samples=20,
        theta_draws=4,
        shape=shape,
        seed=456,
        mask_fraction=0.25,
    )

    assert arrays.X.shape == (9, 20)
    assert arrays.Y.shape == (6, 20)
    assert arrays.Y_rom.shape == (6, 20)
    assert arrays.theta.shape == (3, 4)
    assert int(np.count_nonzero(np.asarray(arrays.sample_mask, dtype=bool))) < arrays.X.shape[1]
    assert int(np.count_nonzero(np.asarray(arrays.theta_success, dtype=bool))) == 3


def test_batched_training_profile_tiny_cpu_smoke() -> None:
    mod = _load_profile_module()
    args = mod.parse_args(
        [
            "--mode",
            "batched-training",
            "--device",
            "cpu",
            "--samples",
            "16",
            "--theta-draws",
            "4",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--hidden",
            "8",
            "--blocks",
            "0",
            "--state-dim",
            "4",
            "--shock-dim",
            "2",
            "--theta-dim",
            "3",
            "--obs-dim",
            "2",
            "--batched-mask-fraction",
            "0.25",
            "--train-dtype",
            "float32",
        ]
    )
    shape = mod.SyntheticHLTShape(state_dim=4, shock_dim=2, theta_dim=3, obs_dim=2)
    result = mod.run_batched_training_profile(args, shape)

    assert result["status"] == "ok"
    assert result["kind"] == "synthetic_hlt_fixed_shape_batched_training"
    assert result["actual_samples"] == 16
    assert result["train_size"] > 0
    assert result["train_dtype"] == "float32"
    assert result["training_loop"] == "epoch_scan"
    assert result["sample_mask_false_count"] > 0
    assert result["masked_sample_count"] == result["sample_mask_false_count"]
    assert result["train_s"] >= 0.0


def test_batched_sep_micro_profile_tiny_cpu_smoke() -> None:
    mod = _load_profile_module()
    args = mod.parse_args(
        [
            "--mode",
            "batched-sep-micro",
            "--device",
            "cpu",
            "--sep-batch-size",
            "3",
            "--sep-state-dim",
            "2",
            "--sep-shock-dim",
            "1",
            "--sep-periods",
            "3",
            "--sep-order",
            "1",
            "--sep-nnodes",
            "3",
            "--sep-max-iter",
            "8",
            "--sep-reps",
            "1",
        ]
    )
    result = mod.run_batched_sep_micro_profile(args)

    assert result["status"] == "ok"
    assert result["kind"] == "batched_sep_sparse_tree_microbenchmark"
    assert result["batch_size"] == 3
    assert result["accepted_count"] == 3
    assert result["converged_count"] == 3
    assert result["median_s"] >= 0.0


def test_batched_sep_training_profile_tiny_cpu_smoke() -> None:
    mod = _load_profile_module()
    args = mod.parse_args(
        [
            "--mode",
            "batched-sep-training",
            "--device",
            "cpu",
            "--sep-batch-size",
            "3",
            "--sep-state-dim",
            "2",
            "--sep-shock-dim",
            "1",
            "--sep-periods",
            "3",
            "--sep-order",
            "1",
            "--sep-nnodes",
            "3",
            "--sep-max-iter",
            "10",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--hidden",
            "8",
            "--blocks",
            "0",
            "--theta-dim",
            "3",
            "--obs-dim",
            "1",
        ]
    )
    shape = mod.SyntheticHLTShape(state_dim=4, shock_dim=2, theta_dim=3, obs_dim=1)
    result = mod.run_batched_sep_training_profile(args, shape)

    assert result["status"] == "ok"
    assert result["kind"] == "synthetic_batched_sep_target_training"
    assert result["batch_size"] == 3
    assert result["actual_samples"] == 9
    assert result["sep_accepted_count"] == 3
    assert result["sep_converged_count"] == 3
    assert result["train_size"] > 0
    assert result["jax_likelihood_status"] == "ok"
    assert result["jax_likelihood_grad_finite"]
    assert result["end_to_end_s"] >= 0.0


def test_batched_sep_training_profile_can_skip_likelihood_smoke() -> None:
    mod = _load_profile_module()
    args = mod.parse_args(
        [
            "--mode",
            "batched-sep-training",
            "--device",
            "cpu",
            "--sep-batch-size",
            "3",
            "--sep-state-dim",
            "2",
            "--sep-shock-dim",
            "1",
            "--sep-periods",
            "3",
            "--sep-order",
            "1",
            "--sep-nnodes",
            "3",
            "--sep-max-iter",
            "10",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--hidden",
            "8",
            "--blocks",
            "0",
            "--theta-dim",
            "3",
            "--obs-dim",
            "1",
            "--skip-batched-sep-likelihood",
        ]
    )
    shape = mod.SyntheticHLTShape(state_dim=4, shock_dim=2, theta_dim=3, obs_dim=1)
    result = mod.run_batched_sep_training_profile(args, shape)

    assert result["status"] == "ok"
    assert result["sep_accepted_count"] == 3
    assert result["sep_converged_count"] == 3
    assert result["jax_likelihood_status"] == "skipped"
    assert result["jax_likelihood_value"] is None
    assert result["jax_likelihood_grad_norm"] is None
    assert not result["jax_likelihood_grad_finite"]


def test_parsed_batched_sep_training_profile_tiny_cpu_smoke() -> None:
    mod = _load_profile_module()
    args = mod.parse_args(
        [
            "--mode",
            "parsed-batched-sep-training",
            "--device",
            "cpu",
            "--sep-batch-size",
            "3",
            "--sep-periods",
            "3",
            "--sep-order",
            "1",
            "--sep-nnodes",
            "3",
            "--sep-max-iter",
            "12",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--hidden",
            "8",
            "--blocks",
            "0",
            "--obs-dim",
            "2",
        ]
    )
    result = mod.run_parsed_batched_sep_training_profile(args)

    assert result["status"] == "ok"
    assert result["kind"] == "parsed_batched_sep_target_training"
    assert result["batch_size"] == 3
    assert result["actual_samples"] == 9
    assert result["sep_accepted_count"] == 3
    assert result["sep_converged_count"] == 3
    assert result["train_size"] > 0
    assert result["end_to_end_s"] >= 0.0


def test_hlt_surrogate_hmc_prior_intervals_keep_bounded_parameters_inside_support() -> None:
    mod = _load_profile_module()

    lower, upper = mod._hlt_uniform_prior_arrays(
        ("calfa", "crhob", "crhoms", "cry"),
        np.asarray([0.24, 0.95, 0.0, -0.1]),
        width_scale=0.2,
        width_floor=1.0e-4,
    )

    assert lower.shape == (4,)
    assert upper.shape == (4,)
    assert 0.0 < lower[0] < 0.24 < upper[0] < 1.0
    assert 0.0 < lower[1] < 0.95 < upper[1] < 1.0
    assert lower[2] < 0.0 < upper[2]
    assert lower[3] < -0.1 < upper[3]


def test_hlt_parameter_set_selector_supports_payload_safe_and_all() -> None:
    mod = _load_profile_module()

    class DummyModel:
        free_parameter_names = (
            *mod.SW07_SAFE_27_PARAMETERS,
            "cprobp",
            "cindp",
            "curvp",
            "extra_parameter",
        )
        parameter_names = free_parameter_names + ("derived",)

    case = {"parameter_subset": ["cprobp", "cindp", "curvp"]}

    assert mod._select_hlt_parameter_subset(DummyModel, case, "payload") == (
        "cprobp",
        "cindp",
        "curvp",
    )
    assert mod._select_hlt_parameter_subset(DummyModel, case, "sw07_safe_15") == mod.SW07_SAFE_15_PARAMETERS
    assert mod._select_hlt_parameter_subset(DummyModel, case, "sw07_safe_27") == mod.SW07_SAFE_27_PARAMETERS
    assert mod._select_hlt_parameter_subset(DummyModel, case, "all") == DummyModel.free_parameter_names
    with pytest.raises(ValueError, match="independently estimated"):
        mod._select_hlt_parameter_subset(DummyModel, case, "derived")
    assert mod._select_hlt_parameter_subset(DummyModel, case, "calfa, crhob") == ("calfa", "crhob")


def test_checkpoint_must_use_current_model_and_parameter_resolution():
    mod = _load_profile_module()
    current = {"model_sha256": "model-a", "parameter_resolution": "structural-v1"}
    mod._check_hlt_checkpoint_model(current, "model-a")
    for metadata in ({}, {"model_sha256": "model-a"}, dict(current, model_sha256="other")):
        with pytest.raises(ValueError, match="regenerate SEP targets"):
            mod._check_hlt_checkpoint_model(metadata, "model-a")


def test_parse_args_accepts_surrogate_hmc_draw_export_path() -> None:
    mod = _load_profile_module()

    args = mod.parse_args(
        [
            "--mode",
            "hlt-fixed-ss-smoke",
            "--hlt-surrogate-hmc-samples",
            "2",
            "--hlt-surrogate-hmc-chain-batch-size",
            "8",
            "--hlt-surrogate-hmc-gradient-mode",
            "fixed-reference-corrected",
            "--hlt-surrogate-hmc-draws-output",
            "surrogate_draws.npz",
        ]
    )

    assert args.hlt_surrogate_hmc_samples == 2
    assert args.hlt_surrogate_hmc_chain_batch_size == 8
    assert args.hlt_surrogate_hmc_gradient_mode == "fixed-reference-corrected"
    assert args.hlt_surrogate_hmc_draws_output == Path("surrogate_draws.npz")


def test_grid_batched_target_success_gate_is_not_theta_path_gate() -> None:
    mod = _load_profile_module()

    grid_diag = {
        "builder": "grid_batched_sep",
        "theta_full_success_count": None,
        "training_input": "BatchedSurrogateRolloutArrays",
    }
    reused_diag = {
        "builder": "reused_bundle",
        "source_target_builder": "grid_batched_sep",
        "theta_full_success_count": None,
    }
    sequential_diag = {
        "builder": "batched_sep",
        "theta_full_success_count": 3,
    }

    assert mod._target_full_path_success_applicable(grid_diag) is False
    assert mod._target_full_path_success_applicable(reused_diag) is False
    assert mod._target_full_path_success_applicable(sequential_diag) is True


def test_static_hmc_on_bounded_surrogate_log_density_tiny_cpu_smoke(tmp_path: Path) -> None:
    mod = _load_profile_module()
    center = mod.jnp.asarray([0.25, 0.75], dtype=mod.jnp.float64)
    draws_output = tmp_path / "surrogate_draws.npz"

    def log_density(theta):
        return -0.5 * mod.jnp.sum((theta - center) ** 2)

    result = mod.run_static_hmc_on_bounded_surrogate_log_density(
        log_density_fn=log_density,
        center=center,
        parameter_names=("calfa", "crhob"),
        lower=mod.jnp.asarray([0.1, 0.5], dtype=mod.jnp.float64),
        upper=mod.jnp.asarray([0.4, 0.95], dtype=mod.jnp.float64),
        chains=2,
        warmup=1,
        samples=2,
        leapfrog_steps=2,
        step_size=0.01,
        target_accept_prob=0.8,
        adapt_step_size=True,
        initial_jitter=0.01,
        seed=123,
        draws_output=draws_output,
        draws_metadata={"test_case": "tiny_cpu_smoke"},
    )

    assert result["status"] == "ok"
    assert result["kind"] == "fixed_rom_surrogate_static_hmc"
    assert result["samples_shape"] == [2, 2, 2]
    assert result["samples_finite"]
    assert result["post_warmup_draws"] == 4
    assert result["accepted_share"] is not None
    assert set(result["parameter_summary"]) == {"calfa", "crhob"}
    assert result["posterior_draws"]["path"] == str(draws_output)
    assert draws_output.exists()


def test_hmc_chain_diagnostics_report_rank_rhat_and_ess_per_second() -> None:
    mod = _load_profile_module()
    rng = np.random.default_rng(20261121)
    samples = rng.normal(size=(1000, 4, 2))

    diagnostics = mod._hmc_chain_diagnostics(
        samples,
        ("calfa", "crhob"),
        elapsed_s=2.0,
    )

    assert diagnostics["status"] == "ok"
    assert diagnostics["max_rank_normalized_split_r_hat"] is not None
    assert diagnostics["min_bulk_ess"] > 0.0
    assert diagnostics["min_tail_ess"] > 0.0
    assert diagnostics["min_bulk_ess_per_second"] == pytest.approx(
        diagnostics["min_bulk_ess"] / 2.0
    )
    assert diagnostics["min_tail_ess_per_second"] == pytest.approx(
        diagnostics["min_tail_ess"] / 2.0
    )
    assert set(diagnostics["parameters"]) == {"calfa", "crhob"}


def test_hmc_chain_diagnostics_are_unavailable_for_smoke_length_draws() -> None:
    mod = _load_profile_module()
    samples = np.ones((2, 2, 1), dtype=np.float64)

    diagnostics = mod._hmc_chain_diagnostics(samples, ("calfa",), elapsed_s=1.0)

    assert diagnostics["status"] == "unavailable"
    assert diagnostics["max_rank_normalized_split_r_hat"] is None
    assert diagnostics["min_bulk_ess"] is None


def test_chain_batched_static_hmc_concatenates_draws(tmp_path: Path) -> None:
    mod = _load_profile_module()
    center = mod.jnp.asarray([0.25, 0.75], dtype=mod.jnp.float64)
    draws_output = tmp_path / "chain_batched_draws.npz"

    def log_density(theta):
        return -0.5 * mod.jnp.sum((theta - center) ** 2)

    result = mod.run_chain_batched_static_hmc_on_bounded_surrogate_log_density(
        log_density_fn=log_density,
        center=center,
        parameter_names=("calfa", "crhob"),
        lower=mod.jnp.asarray([0.1, 0.5], dtype=mod.jnp.float64),
        upper=mod.jnp.asarray([0.4, 0.95], dtype=mod.jnp.float64),
        chains=5,
        chain_batch_size=2,
        warmup=0,
        samples=2,
        leapfrog_steps=2,
        step_size=0.01,
        target_accept_prob=0.8,
        adapt_step_size=True,
        initial_jitter=0.01,
        seed=123,
        draws_output=draws_output,
        draws_metadata={"test_case": "chain_batched_tiny_cpu"},
    )

    assert result["status"] == "ok"
    assert result["kind"] == "fixed_rom_surrogate_static_hmc_chain_batched"
    assert result["chain_batched"] is True
    assert result["chains"] == 5
    assert result["chain_batch_size"] == 2
    assert result["chain_batch_count"] == 3
    assert result["compiled_chain_batch_sizes"] == [1, 2]
    assert result["compile_reuse"] is True
    assert result["samples_shape"] == [2, 5, 2]
    assert result["post_warmup_draws"] == 10
    assert result["posterior_draws"]["sample_shape"] == [2, 5, 2]
    assert len(result["batch_summaries"]) == 3
    assert draws_output.exists()


def test_chain_batched_corrected_hmc_uses_separate_trajectory_density() -> None:
    mod = _load_profile_module()
    center = mod.jnp.asarray([0.25, 0.75], dtype=mod.jnp.float64)

    def target_log_density(theta):
        return -0.5 * mod.jnp.sum((theta - center) ** 2)

    def proposal_log_density(theta):
        return -0.5 * mod.jnp.sum((theta - (center + 0.01)) ** 2)

    result = mod.run_chain_batched_static_hmc_on_bounded_surrogate_log_density(
        log_density_fn=target_log_density,
        proposal_log_density_fn=proposal_log_density,
        center=center,
        parameter_names=("calfa", "crhob"),
        lower=mod.jnp.asarray([0.1, 0.5], dtype=mod.jnp.float64),
        upper=mod.jnp.asarray([0.4, 0.95], dtype=mod.jnp.float64),
        chains=3,
        chain_batch_size=1,
        warmup=1,
        samples=2,
        leapfrog_steps=2,
        step_size=0.01,
        target_accept_prob=0.8,
        adapt_step_size=True,
        initial_jitter=0.01,
        seed=124,
    )

    assert result["status"] == "ok"
    assert result["kind"] == "exact_corrected_surrogate_trajectory_hmc_chain_batched"
    assert result["samples_shape"] == [2, 3, 2]
    assert result["proposal_log_density"] == "separate_surrogate"
    assert result["target_gradient_evaluated"] is False
    assert result["target_evaluations_per_transition"] == 1
    assert result["target_evaluations"] == 12


def test_scale_aware_parity_metrics_allow_large_loglikelihood_tiny_relative_error() -> None:
    mod = _load_profile_module()

    metrics = mod._parity_metrics(
        value=-14844.412480000916,
        reference=-14844.412476276484,
        atol=1.0e-7,
        rtol=1.0e-9,
    )

    assert metrics["abs_diff"] > metrics["atol"]
    assert metrics["effective_tol"] > metrics["abs_diff"]
    assert metrics["rel_diff"] < metrics["rtol"]
    assert metrics["ok"]


def test_static_hmc_retries_low_acceptance_with_smaller_step_size() -> None:
    mod = _load_profile_module()
    center = mod.jnp.asarray([0.25], dtype=mod.jnp.float64)

    def log_density(theta):
        return -0.5 * mod.jnp.sum(((theta - center) / 0.001) ** 2)

    result = mod.run_static_hmc_on_bounded_surrogate_log_density(
        log_density_fn=log_density,
        center=center,
        parameter_names=("x",),
        lower=mod.jnp.asarray([0.1], dtype=mod.jnp.float64),
        upper=mod.jnp.asarray([0.4], dtype=mod.jnp.float64),
        chains=2,
        warmup=0,
        samples=2,
        leapfrog_steps=4,
        step_size=1.0,
        target_accept_prob=0.8,
        adapt_step_size=False,
        initial_jitter=0.0,
        seed=1,
        min_accepted_share=0.01,
        max_retries=3,
        retry_step_size_factor=1.0e-3,
    )

    assert result["status"] == "ok"
    assert result["retry_count"] >= 1
    assert result["retry_history"][0]["accepted_share"] == 0.0
    assert result["initial_step_size"] < result["requested_initial_step_size"]
    assert result["retained_run_independent_of_tuning"] is True
    assert result["tuning_run_count"] == len(result["retry_history"])
    assert result["sampler_run_count"] == len(result["retry_history"]) + 1
    assert result["sampling_elapsed_s"] > 0.0
    assert result["tuning_elapsed_s"] > 0.0


def test_static_hmc_retries_high_acceptance_with_larger_step_size() -> None:
    mod = _load_profile_module()
    center = mod.jnp.asarray([0.25], dtype=mod.jnp.float64)

    def log_density(theta):
        return -0.5 * mod.jnp.sum((theta - center) ** 2)

    result = mod.run_static_hmc_on_bounded_surrogate_log_density(
        log_density_fn=log_density,
        center=center,
        parameter_names=("x",),
        lower=mod.jnp.asarray([0.1], dtype=mod.jnp.float64),
        upper=mod.jnp.asarray([0.4], dtype=mod.jnp.float64),
        chains=2,
        warmup=0,
        samples=2,
        leapfrog_steps=1,
        step_size=1.0e-6,
        target_accept_prob=0.8,
        adapt_step_size=False,
        initial_jitter=0.0,
        seed=3,
        max_accepted_share=0.5,
        max_retries=2,
        retry_step_size_growth_factor=10.0,
    )

    assert result["status"] == "ok"
    assert result["retry_count"] == 2
    assert result["retry_history"][0]["retry_reason"] == "high_acceptance"
    assert result["initial_step_size"] > result["requested_initial_step_size"]
    assert result["retained_run_independent_of_tuning"] is True


def test_hmc_retry_and_retained_keys_are_disjoint() -> None:
    mod = _load_profile_module()

    keys = [
        np.asarray(mod._hmc_retry_run_key(123, 0)),
        np.asarray(mod._hmc_retry_run_key(123, 1)),
        np.asarray(mod._hmc_retry_run_key(123, None)),
    ]

    assert len({tuple(key.tolist()) for key in keys}) == len(keys)


def test_hlt_adaptive_sep_attempt_specs_auto_ladder() -> None:
    mod = _load_profile_module()
    args = mod.parse_args(
        [
            "--mode",
            "hlt-fixed-ss-smoke",
            "--sep-order",
            "1",
            "--sep-periods",
            "2",
            "--sep-max-iter",
            "7",
            "--hlt-sep-shock-scale-ladder",
            "1.0,0.5",
        ]
    )

    specs = mod._hlt_sep_attempt_specs(args)

    assert [spec.index for spec in specs] == list(range(len(specs)))
    assert [
        (spec.config.branching_order, spec.config.periods, spec.shock_scale, spec.config.max_iter)
        for spec in specs
    ] == [
        (1, 2, 1.0, 7),
        (1, 2, 0.5, 7),
        (1, 1, 1.0, 7),
        (1, 1, 0.5, 7),
        (0, 2, 1.0, 7),
        (0, 2, 0.5, 7),
        (0, 1, 1.0, 7),
        (0, 1, 0.5, 7),
    ]


def test_hlt_batched_sep_dense_memory_estimate_matches_hlt_shape() -> None:
    mod = _load_profile_module()

    estimate = mod._estimate_batched_sep_dense_memory(
        config=mod.SEPConfig(
            periods=8,
            branching_order=1,
            nnodes=3,
            sparse_tree=True,
            linear_solver="qr",
        ),
        state_dim=66,
        shock_dim=7,
        total_batch_size=32,
        chunk_size=4,
    )

    assert estimate["group_counts"] == [1, 1, 21, 21, 21, 21, 21, 21, 21]
    assert estimate["stacked_unknowns"] == 9768
    assert estimate["chunk_size"] == 4
    assert estimate["chunk_dense_jacobian_gib"] > 2.8
    assert estimate["all_theta_dense_jacobian_gib"] > 22.0
    assert estimate["rough_chunk_workspace_gib"] > 30.0


def test_batched_sep_continuation_scale_validation() -> None:
    mod = _load_profile_module()

    assert mod._validate_batched_sep_continuation_scales("", target_scale=1.0) == ()
    assert mod._validate_batched_sep_continuation_scales((), target_scale=1.0) == ()
    assert mod._validate_batched_sep_continuation_scales("1.0", target_scale=1.0) == ()
    assert mod._validate_batched_sep_continuation_scales(
        "0.25,0.5,1.0",
        target_scale=1.0,
    ) == (0.25, 0.5, 1.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        mod._validate_batched_sep_continuation_scales("0.5,0.25,1.0", target_scale=1.0)
    with pytest.raises(ValueError, match="must end"):
        mod._validate_batched_sep_continuation_scales("0.25,0.5", target_scale=1.0)


def test_parse_sep_positive_state_indices() -> None:
    mod = _load_profile_module()

    names = ("signed", "level_a", "level_b")
    assert mod._parse_sep_positive_state_indices("", state_names=names) == ()
    assert mod._parse_sep_positive_state_indices(
        "level_b, level_a,level_b",
        state_names=names,
    ) == (2, 1)
    with pytest.raises(ValueError, match="absent from the parsed model"):
        mod._parse_sep_positive_state_indices("missing", state_names=names)


@pytest.mark.parametrize("explicit_device", [False, True])
def test_batched_sep_continuation_retries_only_failed_draws(monkeypatch, explicit_device) -> None:
    mod = _load_profile_module()
    target_device = mod.jax.devices("cpu")[0] if explicit_device else None
    model = mod.parse_macro_model(
        """
        @model continuation_retry begin
            y[0] = rho * y[-1] + u[x]
        end

        @parameters continuation_retry begin
            rho = 0.25
        end
        """
    )
    call_history = []
    converge_intermediate = [True]

    def fake_solve(
        _model,
        *,
        parameter_values,
        steady_state,
        initial_state,
        terminal_state,
        config,
        deterministic_shocks,
        initial_guess,
        fallback_to_default_initial_guess,
    ):
        del _model, parameter_values, steady_state, terminal_state, initial_guess
        del fallback_to_default_initial_guess
        batch = int(np.asarray(initial_state).shape[0])
        scale = float(config.shock_scale)
        call_history.append((batch, scale))
        accepted = np.ones((batch,), dtype=bool)
        if batch == 2 and np.isclose(scale, 1.0):
            accepted[1] = False
        converged = accepted.copy()
        if batch == 1 and np.isclose(scale, 0.5) and not converge_intermediate[0]:
            converged[0] = False
        next_state = np.asarray(initial_state, dtype=np.float64) + np.asarray(
            deterministic_shocks[:, 0, :],
            dtype=np.float64,
        )
        mean_path = np.stack(
            [np.asarray(initial_state, dtype=np.float64), next_state],
            axis=2,
        )
        residual = np.where(accepted, 1.0e-10, 1.0e-3)
        solution = SimpleNamespace(
            accepted=accepted,
            converged=converged,
            residual_norm=residual,
            initial_residual_norm=np.full((batch,), 0.1),
            iterations=np.where(accepted, 2, 5).astype(np.int32),
            final_lambda=np.full((batch,), 1.0e-8),
            termination_code=np.where(accepted, 1, 0).astype(np.int8),
            max_residual_index=np.zeros((batch,), dtype=np.int32),
            max_residual_value=residual,
            mean_path=mean_path,
            stacked_states=next_state,
            initial_guess_source=np.zeros((batch,), dtype=np.int8),
        )
        return SimpleNamespace(solution=solution)

    monkeypatch.setattr(mod, "solve_batched_stochastic_extended_path_model", fake_solve)
    parameter_values = np.asarray([[0.2], [0.3]], dtype=np.float64)
    dataset, diagnostics = mod._build_batched_hlt_sep_dataset(
        model=model,
        parameter_values_by_theta=parameter_values,
        theta_features_by_theta=parameter_values,
        steady_states_by_theta=np.zeros((2, 1), dtype=np.float64),
        state_transition_by_theta=np.zeros((2, 1, 1), dtype=np.float64),
        shock_impact_by_theta=np.ones((2, 1, 1), dtype=np.float64),
        initial_states=np.zeros((1, 2), dtype=np.float64),
        shocks=np.asarray([[[0.1]], [[0.2]]], dtype=np.float64),
        config=mod.SEPConfig(
            periods=1,
            branching_order=0,
            nnodes=1,
            shock_scale=1.0,
            max_iter=5,
        ),
        target_mode="fom_full",
        min_stable_periods=1,
        observable_idx=(0,),
        state_idx=(0,),
        input_names=("y", "u", "rho"),
        output_names=("y_obs", "y[1]"),
        target_device=target_device,
        max_logged_failures=10,
        continuation_scales=(0.5, 1.0),
    )

    assert call_history == [(2, 1.0), (1, 0.5), (1, 1.0)]
    assert dataset.n_samples == 2
    np.testing.assert_array_equal(dataset.theta_success, np.asarray([True, True]))
    assert diagnostics["batched_calls"] == 3
    assert diagnostics["failure_log"] == []
    assert diagnostics["continuation"] == {
        "enabled": True,
        "unit": "theta_period",
        "scales": [0.5, 1.0],
        "attempted_draws": 1,
        "rescued_draws": 1,
        "calls": 2,
        "attempts_by_scale": {"0.5": 1, "1.0": 1},
        "accepted_by_scale": {"0.5": 1, "1.0": 1},
        "converged_by_scale": {"0.5": 1, "1.0": 1},
    }

    call_history.clear()
    converge_intermediate[0] = False
    dataset, diagnostics = mod._build_batched_hlt_sep_dataset(
        model=model,
        parameter_values_by_theta=parameter_values,
        theta_features_by_theta=parameter_values,
        steady_states_by_theta=np.zeros((2, 1), dtype=np.float64),
        state_transition_by_theta=np.zeros((2, 1, 1), dtype=np.float64),
        shock_impact_by_theta=np.ones((2, 1, 1), dtype=np.float64),
        initial_states=np.zeros((1, 2), dtype=np.float64),
        shocks=np.asarray([[[0.1]], [[0.2]]], dtype=np.float64),
        config=mod.SEPConfig(
            periods=1,
            branching_order=0,
            nnodes=1,
            shock_scale=1.0,
            max_iter=5,
        ),
        target_mode="fom_full",
        min_stable_periods=1,
        observable_idx=(0,),
        state_idx=(0,),
        input_names=("y", "u", "rho"),
        output_names=("y_obs", "y[1]"),
        target_device=target_device,
        max_logged_failures=10,
        continuation_scales=(0.5, 1.0),
    )

    assert call_history == [(2, 1.0), (1, 0.5)]
    np.testing.assert_array_equal(dataset.theta_success, np.asarray([True, False]))
    assert diagnostics["continuation"]["rescued_draws"] == 0
    assert diagnostics["continuation"]["accepted_by_scale"] == {"0.5": 1, "1.0": 0}
    assert diagnostics["continuation"]["converged_by_scale"] == {"0.5": 0, "1.0": 0}


def test_adaptive_hlt_sep_dataset_keeps_multi_theta_fallback_targets() -> None:
    mod = _load_profile_module()
    theta = np.asarray([[1.0, 2.0]], dtype=np.float64)
    initial_states = np.asarray([[0.0, 0.5]], dtype=np.float64)
    shocks = np.asarray(
        [
            [[0.1, -0.2]],
            [[0.05, 0.0]],
        ],
        dtype=np.float64,
    )
    specs = (
        mod.HLTSEPAttemptSpec(
            index=0,
            shock_scale=1.0,
            config=mod.SEPConfig(periods=1, branching_order=1, nnodes=3, max_iter=2),
        ),
        mod.HLTSEPAttemptSpec(
            index=1,
            shock_scale=1.0,
            config=mod.SEPConfig(periods=1, branching_order=0, nnodes=1, max_iter=2),
        ),
    )

    def rom_predict(state, shock, theta_t):
        next_state = np.asarray(state, dtype=np.float64) + 0.5 * np.asarray(shock, dtype=np.float64)
        return next_state.copy(), next_state

    def sep_predict(state, shock, theta_t, config):
        if int(config.branching_order) == 1:
            raise RuntimeError("strict sparse-tree SEP failed")
        next_state = np.asarray(state, dtype=np.float64) + np.asarray(shock, dtype=np.float64) + 0.01 * theta_t[0]
        return next_state.copy(), next_state, {"residual_norm": 1.0e-8, "accepted": True}

    dataset, diagnostics = mod._build_adaptive_hlt_sep_dataset(
        rom_predict=rom_predict,
        sep_predict=sep_predict,
        initial_states=initial_states,
        shocks=shocks,
        theta=theta,
        attempt_specs=specs,
        target_mode="fom_full",
        min_stable_periods=2,
        input_names=("x", "eps", "theta"),
        output_names=("obs", "x[1]"),
        max_logged_failures=10,
    )

    assert dataset.n_samples == 4
    np.testing.assert_array_equal(dataset.theta_ids, np.asarray([0, 0, 1, 1]))
    np.testing.assert_array_equal(dataset.theta_success, np.asarray([True, True]))
    np.testing.assert_array_equal(dataset.theta_stable_periods, np.asarray([2, 2]))
    assert diagnostics["status"] == "ok"
    assert diagnostics["fallback_samples"] == 4
    assert diagnostics["fallback_share"] == 1.0
    assert diagnostics["accepted_by_branching_order"] == {"0": 4}
    assert len(diagnostics["failure_log"]) == 4


def test_batched_hlt_sep_dataset_matches_single_config_adaptive_builder() -> None:
    mod = _load_profile_module()
    model = mod.parse_macro_model(
        """
        @model nonlinear_sep begin
            y[0] = rho * y[-1] + gamma * y[1]^2 + u[x]
        end

        @parameters nonlinear_sep begin
            gamma = 0.15
            rho = 0.25
        end
        """
    )
    parameter_names = tuple(model.parameter_names)
    theta = np.asarray(
        [
            [0.12, 0.18],
            [0.22, 0.30],
        ],
        dtype=np.float64,
    )
    initial_states = np.zeros((1, theta.shape[1]), dtype=np.float64)
    steady_states = np.zeros((theta.shape[1], 1), dtype=np.float64)
    shocks = np.asarray([[[0.04, -0.01]], [[-0.03, 0.02]]], dtype=np.float64)
    config = mod.SEPConfig(periods=2, branching_order=1, nnodes=3, tol=1e-10, accept_tol=1e-8, max_iter=30)
    runtimes = []
    for theta_idx in range(theta.shape[1]):
        params = theta[:, theta_idx]
        first_order = model.solve_first_order(parameter_values=params, steady_state=[0.0])
        assert first_order.solution.converged
        runtimes.append(
            {
                "parameter_values": params,
                "steady_state": np.zeros((1,), dtype=np.float64),
                "state_transition": np.asarray(first_order.solution.state_transition, dtype=np.float64),
                "shock_impact": np.asarray(first_order.solution.shock_impact, dtype=np.float64),
            }
        )

    def runtime_for_theta(theta_t):
        theta_arr = np.asarray(theta_t, dtype=np.float64).reshape(-1)
        idx = int(np.argmin(np.linalg.norm(theta.T - theta_arr[None, :], axis=1)))
        return runtimes[idx]

    def rom_predict(state, shock, theta_t):
        runtime = runtime_for_theta(theta_t)
        state_arr = np.asarray(state, dtype=np.float64)
        shock_arr = np.asarray(shock, dtype=np.float64)
        next_state = (
            runtime["steady_state"]
            + runtime["state_transition"] @ (state_arr - runtime["steady_state"])
            + runtime["shock_impact"] @ shock_arr
        )
        return next_state.copy(), next_state

    def sep_predict(state, shock, theta_t, sep_config):
        runtime = runtime_for_theta(theta_t)
        deterministic = np.zeros((sep_config.periods, 1), dtype=np.float64)
        deterministic[0, :] = np.asarray(shock, dtype=np.float64)
        sep_result = model.solve_stochastic_extended_path(
            parameter_values=runtime["parameter_values"],
            steady_state=runtime["steady_state"],
            initial_state=np.asarray(state, dtype=np.float64),
            terminal_state=runtime["steady_state"],
            deterministic_shocks=deterministic,
            config=sep_config,
        )
        assert sep_result.solution.accepted
        next_state = np.asarray(sep_result.solution.mean_path, dtype=np.float64)[:, 1]
        return next_state.copy(), next_state, {"residual_norm": sep_result.solution.residual_norm}

    adaptive, adaptive_diag = mod._build_adaptive_hlt_sep_dataset(
        rom_predict=rom_predict,
        sep_predict=sep_predict,
        initial_states=initial_states,
        shocks=shocks,
        theta=theta,
        attempt_specs=(mod.HLTSEPAttemptSpec(index=0, shock_scale=1.0, config=config),),
        target_mode="fom_full",
        min_stable_periods=2,
        input_names=("y", "u", *parameter_names),
        output_names=("y_obs", "y[1]"),
        max_logged_failures=10,
    )
    batched, batched_diag = mod._build_batched_hlt_sep_dataset(
        model=model,
        parameter_values_by_theta=theta.T,
        theta_features_by_theta=theta.T,
        steady_states_by_theta=steady_states,
        state_transition_by_theta=np.stack([runtime["state_transition"] for runtime in runtimes], axis=0),
        shock_impact_by_theta=np.stack([runtime["shock_impact"] for runtime in runtimes], axis=0),
        initial_states=initial_states,
        shocks=shocks,
        config=config,
        target_mode="fom_full",
        min_stable_periods=2,
        observable_idx=(0,),
        state_idx=(0,),
        input_names=("y", "u", *parameter_names),
        output_names=("y_obs", "y[1]"),
        target_device=None,
        max_logged_failures=10,
    )
    chunked, chunked_diag = mod._build_batched_hlt_sep_dataset(
        model=model,
        parameter_values_by_theta=theta.T,
        theta_features_by_theta=theta.T,
        steady_states_by_theta=steady_states,
        state_transition_by_theta=np.stack([runtime["state_transition"] for runtime in runtimes], axis=0),
        shock_impact_by_theta=np.stack([runtime["shock_impact"] for runtime in runtimes], axis=0),
        initial_states=initial_states,
        shocks=shocks,
        config=config,
        target_mode="fom_full",
        min_stable_periods=2,
        observable_idx=(0,),
        state_idx=(0,),
        input_names=("y", "u", *parameter_names),
        output_names=("y_obs", "y[1]"),
        target_device=None,
        max_logged_failures=10,
        batch_chunk_size=1,
    )

    def sorted_columns(dataset):
        order = np.lexsort((dataset.period_ids, dataset.theta_ids))
        return dataset.X[:, order], dataset.Y[:, order], dataset.Y_rom[:, order]

    assert adaptive_diag["status"] == "ok"
    assert batched_diag["status"] == "ok"
    assert chunked_diag["status"] == "ok"
    assert batched_diag["builder"] == "batched_sep"
    assert batched_diag["batched_calls"] == shocks.shape[2]
    assert batched_diag["memory_estimate"]["stacked_unknowns"] == 6
    assert batched_diag["initial_residual_summary"]["count"] == 4
    assert batched_diag["iteration_summary"]["count"] == 4
    assert batched_diag["final_lambda_summary"]["count"] == 4
    assert batched_diag["termination_code_counts"] == {
        "max_iterations": 0,
        "converged": 4,
        "line_search_failed": 0,
    }
    assert chunked_diag["batch_chunk_size"] == 1
    assert chunked_diag["batched_calls"] == shocks.shape[2] * theta.shape[1]
    assert chunked_diag["memory_estimate"]["chunk_size"] == 1
    np.testing.assert_array_equal(adaptive.theta_ids, np.asarray([0, 0, 1, 1]))
    np.testing.assert_array_equal(batched.theta_ids, np.asarray([0, 0, 1, 1]))
    np.testing.assert_array_equal(chunked.theta_ids, np.asarray([0, 0, 1, 1]))
    for left, right in zip(sorted_columns(adaptive), sorted_columns(batched)):
        np.testing.assert_allclose(left, right, rtol=1e-9, atol=1e-10)
    for left, right in zip(sorted_columns(batched), sorted_columns(chunked)):
        np.testing.assert_allclose(left, right, rtol=1e-9, atol=1e-10)


def test_single_path_sep_shift_appends_terminal_state() -> None:
    mod = _load_profile_module()
    stacked = np.asarray(
        [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]],
        ],
        dtype=np.float64,
    ).reshape((2, -1))
    terminal = np.asarray([[13.0, 14.0], [15.0, 16.0]], dtype=np.float64)

    shifted = mod._shift_single_path_sep_initial_guess(
        stacked,
        terminal,
        periods=3,
        state_dim=2,
    )

    np.testing.assert_array_equal(
        shifted,
        np.asarray(
            [
                [[3.0, 4.0], [5.0, 6.0], [13.0, 14.0]],
                [[9.0, 10.0], [11.0, 12.0], [15.0, 16.0]],
            ],
            dtype=np.float64,
        ),
    )


def test_single_path_sep_shift_rejects_nonmatrix_stacked_states() -> None:
    mod = _load_profile_module()

    with pytest.raises(ValueError, match="stacked_states must have shape"):
        mod._shift_single_path_sep_initial_guess(
            np.asarray(1.0),
            np.asarray([[1.0, 2.0]]),
            periods=3,
            state_dim=2,
        )


def test_batched_hlt_shifted_warm_start_preserves_deterministic_targets() -> None:
    mod = _load_profile_module()
    model = mod.parse_macro_model(
        """
        @model nonlinear_sep_warm_start begin
            y[0] = rho * y[-1] + gamma * y[1]^2 + u[x]
        end

        @parameters nonlinear_sep_warm_start begin
            gamma = 0.15
            rho = 0.25
        end
        """
    )
    parameter_values = np.asarray([[0.15, 0.25], [0.17, 0.30]], dtype=np.float64)
    steady_states = np.zeros((2, 1), dtype=np.float64)
    initial_states = np.zeros((1, 2), dtype=np.float64)
    shocks = np.asarray([[[0.04, -0.01, 0.02]], [[-0.03, 0.02, 0.01]]], dtype=np.float64)
    config = mod.SEPConfig(
        periods=3,
        branching_order=0,
        nnodes=1,
        tol=1e-10,
        accept_tol=1e-8,
        max_iter=12,
    )
    transitions = []
    impacts = []
    for params in parameter_values:
        first_order = model.solve_first_order(parameter_values=params, steady_state=[0.0])
        assert first_order.solution.converged
        transitions.append(np.asarray(first_order.solution.state_transition, dtype=np.float64))
        impacts.append(np.asarray(first_order.solution.shock_impact, dtype=np.float64))

    common = dict(
        model=model,
        parameter_values_by_theta=parameter_values,
        theta_features_by_theta=parameter_values,
        steady_states_by_theta=steady_states,
        state_transition_by_theta=np.stack(transitions, axis=0),
        shock_impact_by_theta=np.stack(impacts, axis=0),
        initial_states=initial_states,
        shocks=shocks,
        config=config,
        target_mode="fom_full",
        min_stable_periods=3,
        observable_idx=(0,),
        state_idx=(0,),
        input_names=("y", "u", *model.parameter_names),
        output_names=("y_obs", "y[1]"),
        target_device=None,
        max_logged_failures=10,
    )
    cold, cold_diag = mod._build_batched_hlt_sep_dataset(
        **common,
        shifted_path_warm_start=False,
    )
    warm, warm_diag = mod._build_batched_hlt_sep_dataset(
        **common,
        shifted_path_warm_start=True,
    )

    np.testing.assert_array_equal(warm.theta_ids, cold.theta_ids)
    np.testing.assert_array_equal(warm.period_ids, cold.period_ids)
    np.testing.assert_allclose(warm.X, cold.X, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(warm.Y, cold.Y, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(warm.Y_rom, cold.Y_rom, rtol=0.0, atol=0.0)
    assert cold_diag["shifted_path_warm_start"]["enabled"] is False
    warm_start = warm_diag["shifted_path_warm_start"]
    assert warm_start["enabled"] is True
    assert warm_start["attempted_draws"] == 4
    assert (
        warm_start["shifted_selected_draws"]
        + warm_start["default_selected_draws"]
        + warm_start["terminal_selected_draws"]
        == warm_start["attempted_draws"]
    )
