"""Matched CPU/GPU static HMC on the normalized 41-coordinate HLT benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import numpyro

import surrogatenn_dsge as dsge
from profile_surrogate_pipeline_gpu import _hlt_uniform_prior_arrays, _hmc_chain_diagnostics

HERE = Path(__file__).resolve().parent


def uniform_target(likelihood, lower, upper):
    """Independent bounded uniforms, including the logit change of variables."""
    def log_density(z):
        theta = dsge.unconstrained_to_bounded(z, lower, upper)
        log_jac = dsge.bounded_log_abs_det_jacobian(z, lower, upper)
        interior = jnp.all((theta > lower) & (theta < upper))
        return jnp.where(interior, likelihood(theta) + log_jac - jnp.log(upper - lower).sum(), -jnp.inf)

    return log_density


def target(algorithm="schur_gpu"):
    source = (HERE / "model_sources/Smets_Wouters_2007_HLT.jl").read_text()
    model = dsge.with_hlt_normalized_units(dsge.parse_macro_model(source))
    cases = json.loads((HERE / "results/test_payloads.json").read_text())["cases"]
    case = next(c for c in cases if c["name"] == "medium_sw07_hlt")
    names = model.free_parameter_names
    if len(names) != 41 or len(set(names)) != 41:
        raise ValueError("HLT parameter list changed")
    center = np.array([model.parameter_values[model.parameter_names.index(n)] for n in names])
    lo, hi = _hlt_uniform_prior_arrays(names, center, width_scale=0.01, width_floor=1e-4)
    lower, upper = jnp.array(lo), jnp.array(hi)

    def likelihood(theta):
        return dsge.kalman_loglikelihood_from_model_jax(
            model, case["observations"], observables=case["observables"],
            parameter_values=dict(zip(names, theta)), steady_state_tol=1e-10,
            qme_algorithm=algorithm, square_root=True, measurement_error_scale=0., jitter=0.,
        )

    data = json.dumps([case["observables"], case["observations"]], separators=(",", ":"))
    metadata = dict(names=list(names), lower=lo.tolist(), upper=hi.tolist(),
                    model_sha256=hashlib.sha256(source.encode()).hexdigest(),
                    data_sha256=hashlib.sha256(data.encode()).hexdigest(),
                    prior="independent_uniform_benchmark_box", periods=len(case["observations"][0]),
                    algorithm=f"normalized_{algorithm}_square_root", dtype="float64")
    return uniform_target(likelihood, lower, upper), lower, upper, metadata


def summarize(samples, names, accepted, errors, elapsed):
    diag = _hmc_chain_diagnostics(samples, names, elapsed_s=elapsed)
    diag["acceptance_by_chain"] = accepted.mean(axis=0).tolist()
    diag["divergences"] = int(np.count_nonzero(~np.isfinite(errors) | (np.abs(errors) > 1000.)))
    diag["valid_for_comparison"] = bool(
        diag["status"] == "ok" and diag["divergences"] == 0
        and np.all(accepted.any(axis=0)) and diag["max_rank_normalized_split_r_hat"] < 1.01
        and min(diag["min_bulk_ess"], diag["min_tail_ess"]) >= 400
    )
    return diag


def _write_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _checkpoint(folder, index, result, seconds, elapsed, identity):
    path = folder / f"chunk-{index:03d}.npz"
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, index=index, identity=identity, seconds=seconds, elapsed=elapsed,
                 samples=result.samples, log_prob=result.log_prob,
                 accepted=result.accepted, energy_error=result.energy_error)
    tmp.replace(path)


def _restore(folder, identity, config):
    chunks, times = [], []
    elapsed = 0.
    shape = config["chunk"], config["chains"]
    for i, path in enumerate(sorted(folder.glob("chunk-*.npz"))):
        with np.load(path, allow_pickle=False) as raw:
            seconds = float(raw["seconds"])
            if (int(raw["index"]) != i or str(raw["identity"]) != identity
                    or not np.isfinite(seconds) or seconds <= 0
                    or not np.isfinite(raw["elapsed"]) or raw["elapsed"] <= elapsed
                    or raw["samples"].shape != (*shape, len(config["names"]))
                    or any(raw[k].shape != shape for k in ("log_prob", "accepted", "energy_error"))
                    or raw["accepted"].dtype != bool or not np.isfinite(raw["samples"]).all()
                    or not np.isfinite(raw["log_prob"]).all()):
                raise ValueError(f"Incompatible or incomplete checkpoint: {path}")
            elapsed = float(raw["elapsed"])
            times.append(seconds)
            chunks.append(SimpleNamespace(**{k: raw[k] for k in (
                "samples", "log_prob", "accepted", "energy_error")}))
    if len(times) * config["chunk"] > config["warmup"] + config["draws"]:
        raise ValueError("Too many saved chunks")
    return chunks, times, elapsed


def initial_logits(seed, chains, dimension, *, archive=None):
    """Use portable starts when libm rounds NumPy's logistic draws differently."""
    expected = np.random.default_rng(seed).logistic(size=(chains, dimension))
    if archive is None:
        return expected
    with np.load(archive, allow_pickle=False) as saved:
        value = saved[f"hmc{chains}"]
    if (value.dtype != np.float64 or value.shape != expected.shape
            or not np.isfinite(value).all()
            or not np.allclose(value, expected, atol=0., rtol=4*np.finfo(float).eps)):
        raise ValueError("Saved starts differ from the seeded design")
    return value


def run(args, *, checkpoint=False, resume=False):
    if not jax.config.jax_enable_x64 or jax.default_backend() != args.platform:
        raise RuntimeError(f"Expected x64 on {args.platform}, got {jax.devices()}")
    if (args.chains < 4 or args.chunk < 1 or args.warmup < args.chunk or args.draws < 8
            or args.warmup % args.chunk or args.draws % args.chunk
            or args.leapfrog < 1 or not 0 < args.step <= 1.):
        raise ValueError("Use >=4 chains, positive steps and whole warmup and sampling chunks")
    start = time.perf_counter()
    if resume and (not checkpoint or not args.output.is_dir() or (args.output / "report.json").exists()):
        raise ValueError("Resume requires an unfinished checkpoint directory")
    args.output.mkdir(parents=True, exist_ok=resume)
    log_prob, lower, upper, config = target()
    config.update({k: v for k, v in vars(args).items() if k not in ("output", "platform")})
    # Identical dispersed starts across devices; no tuning on retained draws.
    position = jnp.asarray(initial_logits(args.seed, args.chains, len(lower),
                                          archive=os.environ.get("HLT41_STARTS")))
    init = np.asarray(position)
    config["initial_sha256"] = hashlib.sha256(init.tobytes()).hexdigest()
    keys = jax.random.split(jax.random.PRNGKey(args.seed), (args.warmup + args.draws) // args.chunk)
    runtime = dict(platform=jax.default_backend(), device=jax.devices()[0].device_kind,
                   jax=jax.__version__, numpyro=numpyro.__version__,
                   prng=str(jax.config.jax_default_prng_impl),
                   partitionable=bool(jax.config.jax_threefry_partitionable),
                   keys_sha256=hashlib.sha256(np.asarray(keys).tobytes()).hexdigest())
    chunks, times, previous_s = [], [], 0.
    warm = args.warmup // args.chunk
    if checkpoint:
        manifest = HERE.parent / "SHA256SUMS"
        if manifest.exists():
            runtime["bundle_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        spec = dict(config=config, **runtime)
        identity = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        if resume:
            if json.loads((args.output / "spec.json").read_text()) != spec:
                raise ValueError("Checkpoint environment or target changed")
            saved, times, previous_s = _restore(args.output, identity, config)
            chunks = saved[warm:]
            if saved:
                position = jnp.asarray(saved[-1].samples[-1])
            print(f"Restored {len(times)} completed chunks", flush=True)
        else:
            _write_json(args.output / "spec.json", spec)
    restored = len(times)

    @jax.jit
    def sample(z, key):
        return dsge.static_hmc_sample(
            log_prob, z, key, num_warmup=0, num_samples=args.chunk,
            step_size=args.step, num_leapfrog_steps=args.leapfrog, adapt_step_size=False,
        )

    print("Compiling", jax.devices(), config["chains"], "chains", flush=True)
    before = time.perf_counter()
    compiled = sample.lower(position, keys[0]).compile()
    compile_s = time.perf_counter() - before
    print(f"Compile: {compile_s:.2f}s", flush=True)
    for i in range(restored, len(keys)):
        key = keys[i]
        before = time.perf_counter()
        result = jax.device_get(compiled(position, key))
        times.append(time.perf_counter() - before)
        if not all(np.isfinite(x).all() for x in (result.samples, result.log_prob, result.final_grad_log_prob)):
            raise RuntimeError("Nonfinite retained state or score")
        position = jnp.asarray(result.final_position)
        phase = "warmup" if i * args.chunk < args.warmup else "sampling"
        print(f"{phase} chunk {i+1}/{len(keys)} {times[-1]:.2f}s "
              f"accepted={result.accepted.mean():.3f}", flush=True)
        if phase == "sampling":
            chunks.append(result)
        if checkpoint:
            _checkpoint(args.output, i, result, times[-1], previous_s + time.perf_counter() - start, identity)

    elapsed = sum(times[warm:])
    def combine(field):
        return np.concatenate([getattr(c, field) for c in chunks])

    samples = np.asarray(dsge.unconstrained_to_bounded(combine("samples"), lower, upper))
    accepted, errors = combine("accepted"), combine("energy_error")
    if not np.all((samples > np.asarray(lower)) & (samples < np.asarray(upper))):
        raise RuntimeError("Retained draws outside open prior support")
    np.savez_compressed(args.output / "draws.npz", samples=samples, names=np.asarray(config["names"]),
                        initial_logits=init, accepted=accepted, energy_error=errors, log_prob=combine("log_prob"))
    diag = summarize(samples, config["names"], accepted, errors, elapsed)
    total = previous_s + time.perf_counter() - start
    report = dict(config=config, **runtime, compile_s=compile_s, restored_chunks=restored,
                  warmup_s=sum(times[:warm]), sampling_s=elapsed, total_s=total, chunk_s=times,
                  diagnostics=diag, draws_sha256=hashlib.sha256((args.output / "draws.npz").read_bytes()).hexdigest())
    _write_json(args.output / "report.json", report)
    print({k: v for k, v in diag.items() if k != "parameters"}, flush=True)
    return diag["valid_for_comparison"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chains", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--leapfrog", type=int, default=6)
    parser.add_argument("--step", type=float, default=0.48)
    parser.add_argument("--seed", type=int, default=20261015)
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    checkpoint, resume = vars(args).pop("checkpoint"), vars(args).pop("resume")
    raise SystemExit(0 if run(args, checkpoint=checkpoint, resume=resume) else 1)
