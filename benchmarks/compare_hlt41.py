"""Audit raw HLT samples and synchronized CPU/GPU timings on the CPU."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import jax
import numpy as np
import numpyro

from compare_hlt_cpu_gpu_replay import reference_design, timing
from hlt41_hmc import summarize, target
from validate_hlt_prior_parity import TOLERANCES


def audit_sampler(folder, platform, config, rescore):
    report = json.loads((folder / "report.json").read_text())
    draws = folder / "draws.npz"
    if (report["platform"] != platform or report["config"] != config
            or hashlib.sha256(draws.read_bytes()).hexdigest() != report["draws_sha256"]):
        raise ValueError("Wrong HMC device, configuration or draw checksum")
    times = report["chunk_s"]
    warm = config["warmup"] // config["chunk"]
    if (len(times) != warm + config["draws"] // config["chunk"]
            or not all(math.isfinite(t) and t > 0 for t in times + [report["compile_s"], report["total_s"]])
            or not math.isclose(sum(times[:warm]), report["warmup_s"])
            or not math.isclose(sum(times[warm:]), report["sampling_s"])
            or report["total_s"] < report["compile_s"] + sum(times)):
        raise ValueError("Inconsistent HMC timings")
    with np.load(draws, allow_pickle=False) as raw:
        x, logp = raw["samples"], raw["log_prob"]
        accepted, errors, starts = raw["accepted"], raw["energy_error"], raw["initial_logits"]
        shape = (config["draws"], config["chains"])
        if (x.shape != (*shape, 41) or x.dtype != np.float64 or raw["names"].tolist() != config["names"]
                or not np.all((x > config["lower"]) & (x < config["upper"]))
                or logp.shape != shape or not np.isfinite(logp).all()
                or accepted.shape != shape or accepted.dtype != bool or errors.shape != shape
                or starts.shape != x.shape[1:]
                or hashlib.sha256(starts.tobytes()).hexdigest() != config["initial_sha256"]):
            raise ValueError("Invalid chain arrays, labels, starts or support")
    diag = summarize(x, config["names"], accepted, errors, report["sampling_s"])
    # Reconstruct the logits stably, including for points near the upper bound.
    z = np.log(x - config["lower"]) - np.log(config["upper"] - x)
    scores = np.stack([np.asarray(rescore(row)) for row in z])
    if scores.shape != shape or not np.allclose(scores, logp, rtol=0, atol=1e-6):
        raise ValueError(f"QZ density mismatch, max absolute error {np.max(np.abs(scores-logp))}")
    diag["qz_max_abs_log_density_error"] = float(np.max(np.abs(scores - logp)))
    diag["acceptance"] = float(accepted.mean())
    prior_sd = (np.array(config["upper"]) - config["lower"]) / np.sqrt(12.)
    ratios = x.std(axis=(0, 1)) / prior_sd
    diag["sd_within_5pct_of_prior_count"] = int(np.sum(np.abs(ratios - 1.) <= 0.05))
    for name, ratio in zip(config["names"], ratios):
        if name in diag["parameters"]:
            diag["parameters"][name]["sd_over_prior_sd"] = float(ratio)
    for name in ("bulk", "tail"):
        ess = diag[f"min_{name}_ess"]
        diag[f"min_{name}_ess_per_total_second"] = None if ess is None else ess / report["total_s"]
    report["original_status"] = report["diagnostics"]["status"]
    report["diagnostics"] = diag
    return report


def compare(cpu, gpu=None):
    if jax.default_backend() != "cpu" or not jax.config.jax_enable_x64:
        raise RuntimeError("Use JAX_PLATFORMS=cpu and JAX_ENABLE_X64=1 for the QZ audit")
    names, ids, outcomes, hashes = reference_design(cpu)
    _, _, _, config = target()
    if names != config["names"]:
        raise ValueError("HMC and replay parameter orders differ")
    config.update(chains=8, warmup=64, draws=256, chunk=32, step=0.48, leapfrog=6, seed=20261015)
    initial = np.random.default_rng(config["seed"]).logistic(size=(config["chains"], 41))
    config["initial_sha256"] = hashlib.sha256(initial.tobytes()).hexdigest()
    qz, _, _, _ = target("schur")
    rescore = jax.jit(jax.vmap(qz))
    results = dict(**hashes, outcomes=Counter(outcomes), audit_numpyro=numpyro.__version__,
                   audit_jax=jax.__version__, batches={}, hmc={})
    for device, folder in (("cpu", cpu), ("gpu", gpu)):
        if folder is None:
            continue
        for batch in (64, 128, 256):
            report = json.loads((folder / f"staged-{batch}.json").read_text())
            indices = [i % len(ids) for i in range(batch + 1024)]
            if (report["timing_points"] != 1024 or any(report[k] != v for k, v in hashes.items())
                    or report["tolerances"] != {k: list(v) for k, v in TOLERANCES.items()}
                    or [r["reference"] for r in report["results"]] != [outcomes[i] for i in indices]):
                raise ValueError("Unexpected HLT inputs, tolerances or classifications")
            result = timing(report, [ids[i] for i in indices], device, batch, False)
            results["batches"].setdefault(batch, {})[device] = result
        print(f"Rescoring {device} HMC draws with CPU QZ", flush=True)
        run = audit_sampler(folder / "hmc8", device, config, rescore)
        if any((b[device]["device"], b[device]["jax"]) != (run["device"], run["jax"])
               for b in results["batches"].values()):
            raise ValueError("Device or JAX version changed within run")
        results["hmc"][device] = run
        print(device, "eligible:", run["diagnostics"]["valid_for_comparison"], flush=True)
    results["passed"] = all(r["diagnostics"]["valid_for_comparison"] for r in results["hmc"].values())
    if gpu and results["passed"]:
        for pair in results["batches"].values():
            pair["speedup"] = pair["cpu"]["warm_ms_per_point"] / pair["gpu"]["warm_ms_per_point"]
        a, b = (results["hmc"][d]["diagnostics"] for d in ("cpu", "gpu"))
        results["ess_rate_speedup"] = {
            k: b[k] / a[k] for k in a if k.startswith("min_") and "_per_" in k
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path, help="CPU reports and verified.json/verified.jsonl")
    parser.add_argument("--gpu", type=Path, help="Extracted results41-gpu directory")
    args = parser.parse_args()
    result = compare(args.cpu, args.gpu)
    output = args.cpu / ("comparison41.json" if args.gpu else "audit.json")
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(output)
    raise SystemExit(0 if result["passed"] else 1)
