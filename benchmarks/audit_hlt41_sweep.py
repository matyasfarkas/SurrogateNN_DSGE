"""Recompute the HLT sweep diagnostics and rescore every draw using CPU QZ."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np
import numpyro

from compare_hlt41 import audit_sampler
from hlt41_hmc import _write_json, target
from hlt41_sweep import CHAINS, SETTINGS, verify


def expected_config(metadata, chains):
    start = np.random.default_rng(SETTINGS["seed"]).logistic(size=(chains, 41))
    return dict(metadata, **SETTINGS, chains=chains,
                initial_sha256=hashlib.sha256(start.tobytes()).hexdigest())


def validate_runtime(report, bundle, keys):
    if (report["bundle_sha256"] != bundle or report["partitionable"] is not False
            or report["prng"] != "threefry2x32" or report["keys_sha256"] != keys):
        raise ValueError("Wrong replay bundle or JAX random stream")


def rates(pair):
    if not all(run["diagnostics"]["valid_for_comparison"] for run in pair.values()):
        return {}
    full = not any(run["restored_chunks"] for run in pair.values())
    cpu, gpu = (pair[device]["diagnostics"] for device in ("cpu", "gpu"))
    return {key: gpu[key] / cpu[key] for key in cpu if key.startswith("min_")
            and "_per_" in key and (full or "_total_" not in key)}


def audit(folder, gpu=None):
    if (jax.default_backend() != "cpu" or not jax.config.jax_enable_x64
            or jax.config.jax_threefry_partitionable
            or str(jax.config.jax_default_prng_impl) != "threefry2x32"):
        raise RuntimeError("Audit requires CPU, x64 and non-partitioned threefry2x32")
    bundle = verify(folder / "hlt_gpu_replay")
    _, _, _, metadata = target()
    qz, _, _, _ = target("schur")
    # A fixed block shape avoids four compilations while still checking every position.
    score = jax.jit(jax.vmap(qz))

    def rescore(row):
        return np.concatenate([np.asarray(score(z)) for z in np.split(row, len(row) // 16)])

    n = (SETTINGS["warmup"] + SETTINGS["draws"]) // SETTINGS["chunk"]
    keys = jax.random.split(jax.random.PRNGKey(SETTINGS["seed"]), n)
    digest = hashlib.sha256(np.asarray(keys).tobytes()).hexdigest()
    result = dict(audit_jax=jax.__version__, audit_numpyro=numpyro.__version__,
                  bundle_sha256=bundle, comparisons={}, passed=True)
    for device, root in (("cpu", folder / "cpu"), ("gpu", gpu)):
        if root is None:
            continue
        plan = json.loads((root / "plan.json").read_text())
        if plan != dict(platform=device, chains=list(CHAINS), settings=SETTINGS, bundle_sha256=bundle):
            raise ValueError(f"Unexpected {device} sweep plan")
        versions = set()
        for count in CHAINS:
            print(f"CPU QZ: {device} {count} chains, {count * SETTINGS['draws']} draws", flush=True)
            path = root / f"hmc{count}"
            validate_runtime(json.loads((path / "report.json").read_text()), bundle, digest)
            run = audit_sampler(path, device, expected_config(metadata, count), rescore)
            versions.add((run["device"], run["jax"], run["numpyro"]))
            if len(versions) != 1:
                raise ValueError(f"Device or library version changed within {device} sweep")
            diag = run["diagnostics"]
            result["passed"] &= diag["valid_for_comparison"]
            print(f'{device} {count}: pass={diag["valid_for_comparison"]} '
                  f'Rhat={diag["max_rank_normalized_split_r_hat"]} '
                  f'bulk/s={diag["min_bulk_ess_per_second"]} tail/s={diag["min_tail_ess_per_second"]} '
                  f'QZ error={diag["qz_max_abs_log_density_error"]:.3g}', flush=True)
            pair = result["comparisons"].setdefault(str(count), {})
            pair[device] = run
            if device == "gpu":
                pair["ess_rate_speedup"] = rates(pair)
            _write_json(root / f"audited-{count}.json", run)
    _write_json(folder / ("comparison.json" if gpu else "cpu-audit.json"), result)
    return result["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--gpu", type=Path, help="Downloaded GPU sweep output directory")
    args = parser.parse_args()
    raise SystemExit(0 if audit(args.folder, args.gpu) else 1)
