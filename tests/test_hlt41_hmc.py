import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import hlt41_hmc
    return hlt41_hmc


def test_portable_initial_logits(benchmark, tmp_path):
    path = tmp_path / "starts.npz"
    x = benchmark.initial_logits(123, 16, 41)
    np.testing.assert_array_equal(x, np.random.default_rng(123).logistic(size=(16, 41)))
    x[0, 1] = np.nextafter(x[0, 1], 1.)
    np.savez(path, hmc16=x)
    assert benchmark.initial_logits(123, 16, 41, archive=path).tobytes() == x.tobytes()
    with pytest.raises(ValueError, match="seeded design"):
        benchmark.initial_logits(124, 16, 41, archive=path)
    for invalid in (x.astype(np.float32), x.T, x + 1e-6, x * np.nan):
        np.savez(path, hmc16=invalid)
        with pytest.raises(ValueError, match="seeded design"):
            benchmark.initial_logits(123, 16, 41, archive=path)


def test_uniform_logit_density_and_gradient(benchmark):
    z = jnp.array([-1., 0., 2.])
    target = benchmark.uniform_target(lambda _: 0., jnp.array([1., 4., 8.]), jnp.array([2., 6., 12.]))
    value, grad = jax.value_and_grad(target)(z)
    p = jax.nn.sigmoid(z)
    np.testing.assert_allclose(value, np.log(p * (1 - p)).sum(), atol=1e-12)
    np.testing.assert_allclose(grad, 1 - 2 * p, atol=1e-12)
    assert np.isneginf(target(jnp.full(3, 1000.)))


def test_split_once_and_gate_invalid_chains(benchmark):
    from numpyro.diagnostics import gelman_rubin
    from scipy.stats import norm, rankdata

    values = np.random.default_rng(47).normal(size=(513, 8, 1))
    values[256] = 1.e6
    halves = np.vstack([values[:256, :, 0].T, values[-256:, :, 0].T])
    def rhat(x):
        z = norm.ppf((rankdata(x) - 0.375) / (x.size + 0.25)).reshape(x.shape)
        return gelman_rubin(z)
    expected = max(rhat(halves), rhat(abs(halves - np.median(halves))))
    accepted = np.ones((513, 8), dtype=bool)
    errors = np.zeros((513, 8))
    def check():
        return benchmark.summarize(values, ["p"], accepted, errors, 10.)
    result = check()
    assert result["valid_for_comparison"]
    assert result["max_rank_normalized_split_r_hat"] == pytest.approx(expected)
    assert result["min_bulk_ess_per_second"] == pytest.approx(result["min_bulk_ess"] / 10.)
    errors[0, 0] = np.inf
    assert not check()["valid_for_comparison"]
    errors[0, 0] = 0.
    accepted[:, 1] = False
    assert not check()["valid_for_comparison"]


def test_tail_ess_includes_half_chains_without_tail_visits(benchmark):
    from numpyro.diagnostics import effective_sample_size
    from profile_surrogate_pipeline_gpu import _tail_indicator_ess

    x = (np.random.default_rng(217).uniform(size=(16, 128)) < 0.1).astype(float)
    assert _tail_indicator_ess(x) == pytest.approx(effective_sample_size(x), rel=1e-12)
    x[0] = 0.
    # Independent direct summation, retaining the empty chain in the pooling.
    m, n = x.shape
    centered = x - x.mean(axis=1, keepdims=True)
    within = np.sum(centered**2) / (m * (n - 1))
    variance = within * (n - 1) / n + x.mean(axis=1).var(ddof=1)
    acov = np.mean([np.correlate(c, c, "full")[n-1:] for c in centered], axis=0) / n
    rho = 1. - (within - acov) / variance
    total = 1. + rho[1]
    last = np.inf
    for i in range(2, n, 2):
        last = min(last, rho[i] + rho[i+1])
        if last <= 0:
            break
        total += last
    assert _tail_indicator_ess(x) == pytest.approx(m*n / (2*total - 1), rel=1e-12)
    assert np.isnan(_tail_indicator_ess(np.zeros_like(x)))


def test_audit_recomputes_from_draws_and_checks_work(benchmark, tmp_path):
    from compare_hlt41 import audit_sampler

    rng = np.random.default_rng(46)
    starts = rng.logistic(size=(4, 41))
    config = dict(names=[f"p{i}" for i in range(41)], lower=[0.]*41, upper=[1.]*41,
                  initial_sha256=hashlib.sha256(starts.tobytes()).hexdigest(),
                  chains=4, chunk=128, warmup=128, draws=256)
    logits = rng.logistic(size=(256, 4, 41))
    draws = tmp_path / "draws.npz"
    np.savez(draws, samples=1 / (1 + np.exp(-logits)), names=config["names"],
             initial_logits=starts, log_prob=logits.sum(axis=-1),
             accepted=np.ones((256, 4), bool), energy_error=np.zeros((256, 4)))
    report = dict(config=config, platform="cpu", chunk_s=[2., 2., 2.], compile_s=3.,
                  warmup_s=2., sampling_s=4., total_s=10., diagnostics={"status": "incomplete"},
                  draws_sha256=hashlib.sha256(draws.read_bytes()).hexdigest())

    def audit(offset=0):
        (tmp_path / "report.json").write_text(json.dumps(report))
        return audit_sampler(tmp_path, "cpu", config, lambda z: z.sum(axis=-1) + offset)

    result = audit()
    assert result["original_status"] == "incomplete"
    assert result["diagnostics"]["status"] == "ok"
    assert result["diagnostics"]["qz_max_abs_log_density_error"] < 1e-9
    with pytest.raises(ValueError, match="density mismatch"):
        audit(1e-4)
    report["sampling_s"] = 1.
    with pytest.raises(ValueError, match="timings"):
        audit()
    report["sampling_s"] = 4.
    report["platform"] = "gpu"
    with pytest.raises(ValueError, match="device"):
        audit()
    report["platform"] = "cpu"
    draws.write_bytes(draws.read_bytes() + b"modified")
    with pytest.raises(ValueError, match="checksum"):
        audit()


def test_checkpoint_preserves_chain_and_rejects_gaps(benchmark, tmp_path, monkeypatch):
    from argparse import Namespace

    def toy_target():
        lo, hi = jnp.array([-1., -1.]), jnp.array([1., 1.])
        return benchmark.uniform_target(lambda t: -(t @ t), lo, hi), lo, hi, {"names": ["a", "b"]}

    monkeypatch.setattr(benchmark, "target", toy_target)
    opts = Namespace(platform=jax.default_backend(), chains=4, warmup=8, draws=16,
                     chunk=4, leapfrog=2, step=0.4, seed=42, output=tmp_path / "whole")
    benchmark.run(opts, checkpoint=True)
    whole = opts.output
    opts.output = tmp_path / "resumed"
    opts.output.mkdir()
    for name in ("spec.json", "chunk-000.npz", "chunk-002.npz"):
        (opts.output / name).write_bytes((whole / name).read_bytes())
    with pytest.raises(ValueError, match="checkpoint"):
        benchmark.run(opts, checkpoint=True, resume=True)
    (opts.output / "chunk-001.npz").write_bytes((whole / "chunk-001.npz").read_bytes())
    opts.seed += 1
    with pytest.raises(ValueError, match="environment or target"):
        benchmark.run(opts, checkpoint=True, resume=True)
    opts.seed -= 1
    benchmark.run(opts, checkpoint=True, resume=True)
    with np.load(whole / "draws.npz") as a, np.load(opts.output / "draws.npz") as b:
        for k in a.files:
            np.testing.assert_array_equal(a[k], b[k])
    assert json.loads((opts.output / "report.json").read_text())["restored_chunks"] == 3


def test_sweep_pins_stream_and_checks_bundle(benchmark, monkeypatch, tmp_path):
    from hlt41_sweep import CHAINS, SETTINGS, child_env, verify

    assert CHAINS == (16, 32, 64, 128)
    assert SETTINGS["draws"] == 1024 and SETTINGS["warmup"] == 128
    monkeypatch.setenv("JAX_THREEFRY_PARTITIONABLE", "1")
    for platform in ("cpu", "gpu"):
        assert child_env(platform)["JAX_THREEFRY_PARTITIONABLE"] == "0"
    (tmp_path / "normalized.flag").write_bytes(b"ok")
    (tmp_path / "SHA256SUMS").write_text(hashlib.sha256(b"ok").hexdigest()+"  normalized.flag\n")
    assert verify(tmp_path)
    (tmp_path / "normalized.flag").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        verify(tmp_path)


def test_portable_manifest_rejects_other_changes(benchmark, tmp_path, monkeypatch):
    import audit_hlt41_sweep as audit

    loader = tmp_path / "loader"
    loader.write_bytes(b"portable starts")
    cpu, gpu = tmp_path / "cpu", tmp_path / "gpu"
    cpu.write_text("old  benchmarks/hlt41_hmc.py\nreference  src/model.py\n")
    digest = hashlib.sha256(loader.read_bytes()).hexdigest()
    gpu.write_text(cpu.read_text().replace("old", digest))
    with pytest.raises(ValueError, match="original reviewed bundles"):
        audit.portable_manifest(cpu, gpu, loader)
    digests = tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in (cpu, gpu))
    monkeypatch.setattr(audit, "HISTORICAL_BUNDLES", digests)
    assert audit.portable_manifest(cpu, gpu, loader) == digests[1]
    gpu.write_text(gpu.read_text().replace("reference", "wrong"))
    with pytest.raises(ValueError, match="differs beyond"):
        audit.portable_manifest(cpu, gpu, loader)


def test_export_only_verified_starts(benchmark, tmp_path, monkeypatch):
    import audit_hlt41_sweep as audit

    monkeypatch.setattr(audit, "CHAINS", (16,))
    folder = tmp_path / "cpu/hmc16"
    folder.mkdir(parents=True)
    draws = folder / "draws.npz"
    starts = benchmark.initial_logits(audit.SETTINGS["seed"], 16, 41)
    np.savez(draws, initial_logits=starts, samples=np.zeros((2, 16, 41)))
    report = dict(platform="cpu", config=audit.expected_config({}, 16),
                  draws_sha256=hashlib.sha256(draws.read_bytes()).hexdigest())
    path = folder / "report.json"
    path.write_text(json.dumps(report))
    saved = tmp_path / "starts.npz"
    audit.export_starts(tmp_path, saved)
    with np.load(saved) as raw:
        assert raw.files == ["hmc16"]
        np.testing.assert_array_equal(raw["hmc16"], starts)
    with pytest.raises(FileExistsError):
        audit.export_starts(tmp_path, saved)
    np.savez(draws, initial_logits=starts + 1.)
    with pytest.raises(ValueError, match="checksum"):
        audit.export_starts(tmp_path, tmp_path / "bad.npz")
    report["draws_sha256"] = hashlib.sha256(draws.read_bytes()).hexdigest()
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="initial logits"):
        audit.export_starts(tmp_path, tmp_path / "bad.npz")
    assert not (tmp_path / "bad.npz").exists()


def test_compare_retained_paths(benchmark, tmp_path):
    from audit_hlt41_sweep import compare_paths

    cpu, gpu = tmp_path / "cpu.npz", tmp_path / "gpu.npz"
    raw = dict(names=["x"], initial_logits=[[0.]], samples=[[[1.]], [[2.]]], accepted=[[True], [True]])
    np.savez(cpu, **raw)
    raw.update(samples=[[[1.]], [[2.5]]], accepted=[[True], [False]])
    np.savez(gpu, **raw)
    assert compare_paths(cpu, gpu) == dict(positions=2, decision_mismatches=1, max_abs_sample_difference=0.5)
    raw.update(initial_logits=[[0.1]])
    np.savez(gpu, **raw)
    with pytest.raises(ValueError, match="Unmatched initial_logits"):
        compare_paths(cpu, gpu)


def test_sweep_rates_exclude_failed_pairs_and_resumed_totals(benchmark):
    from audit_hlt41_sweep import rates, validate_runtime

    spec = dict(bundle_sha256="bundle", keys_sha256="keys", partitionable=False, prng="threefry2x32")
    validate_runtime(spec, "bundle", "keys")
    for key in spec:
        with pytest.raises(ValueError, match="bundle or JAX random stream"):
            validate_runtime({**spec, key: "wrong"}, "bundle", "keys")
    pair = {
        device: dict(restored_chunks=0, diagnostics=dict(
            valid_for_comparison=True, min_bulk_ess_per_second=speed,
            min_tail_ess_per_second=0.5*speed, min_bulk_ess_per_total_second=0.25*speed))
        for device, speed in (("cpu", 3.), ("gpu", 6.))
    }
    assert rates(pair) == dict(min_bulk_ess_per_second=2., min_tail_ess_per_second=2.,
                               min_bulk_ess_per_total_second=2.)
    pair["cpu"]["restored_chunks"] = 1
    assert rates(pair) == dict(min_bulk_ess_per_second=2., min_tail_ess_per_second=2.)
    pair["gpu"]["diagnostics"]["valid_for_comparison"] = False
    assert not rates(pair)


def test_sweep_auditor_matches_saved_configuration(benchmark, tmp_path, monkeypatch):
    import audit_hlt41_sweep as audit

    monkeypatch.setattr(audit, "CHAINS", (16, 32))
    monkeypatch.setattr(audit, "SETTINGS", dict(warmup=4, draws=8, chunk=4, seed=12))
    monkeypatch.setattr(audit, "verify", lambda _: "bundle")
    monkeypatch.setattr(audit, "target", lambda *a: (lambda z: jnp.sum(z), None, None, {}))
    keys = jax.random.split(jax.random.PRNGKey(12), 3)
    digest = hashlib.sha256(np.asarray(keys).tobytes()).hexdigest()
    root = tmp_path / "cpu"
    root.mkdir()
    (root / "plan.json").write_text(json.dumps(dict(
        platform="cpu", settings=audit.SETTINGS, chains=[16, 32], bundle_sha256="bundle")))
    for count in audit.CHAINS:
        directory = root / f"hmc{count}"
        directory.mkdir()
        (directory / "report.json").write_text(json.dumps(dict(
            bundle_sha256="bundle", keys_sha256=digest, partitionable=False, prng="threefry2x32")))

    def fake_audit(path, device, config, rescore):
        assert path == root / f'hmc{config["chains"]}'
        z = np.arange(config["chains"] * 41, dtype=float).reshape(-1, 41)
        np.testing.assert_equal(rescore(z), z.sum(axis=1))
        return dict(device=device, jax="test", numpyro="test", diagnostics=dict(
            valid_for_comparison=config["chains"] == 32, max_rank_normalized_split_r_hat=1.,
            min_bulk_ess_per_second=3., min_tail_ess_per_second=2., qz_max_abs_log_density_error=0.))

    monkeypatch.setattr(audit, "audit_sampler", fake_audit)
    monkeypatch.setattr(audit.jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(audit.jax, "config", type("Config", (), dict(
        jax_enable_x64=True, jax_threefry_partitionable=False, jax_default_prng_impl="threefry2x32")))
    assert not audit.audit(tmp_path)
    summary = json.loads((tmp_path / "cpu-audit.json").read_text())
    assert set(summary["comparisons"]) == {"16", "32"} and not summary["passed"]
