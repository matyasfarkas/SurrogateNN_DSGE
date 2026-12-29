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


# Only the original experiment used two different archives. New runs use one.
HISTORICAL_BUNDLES = (
    "bdb4faeef631a84bee70f1a4fd6d9f9886856c1a551eb5cc788fc38c87b8fbd2",
    "f189495424467894d3d0c5e444f06b3059aa8990b81932c83bad5c43a7613938",
)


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


def portable_manifest(cpu_manifest, gpu_manifest, loader):
    """Only permit replacement of the HMC driver by the reviewed portable-start driver."""
    cpu = cpu_manifest.read_bytes()
    key = "benchmarks/hlt41_hmc.py"
    driver = [line for line in cpu.splitlines() if line.endswith(("  " + key).encode())]
    if len(driver) != 1:
        raise ValueError("Expected one HMC driver in the reference manifest")
    replacement = (hashlib.sha256(loader.read_bytes()).hexdigest() + "  " + key).encode()
    expected = cpu.replace(driver[0], replacement)
    if gpu_manifest.read_bytes() != expected:
        raise ValueError("GPU manifest differs beyond the portable start loader")
    digests = hashlib.sha256(cpu).hexdigest(), hashlib.sha256(expected).hexdigest()
    if digests != HISTORICAL_BUNDLES:
        raise ValueError("Only the original reviewed bundles may differ")
    return digests[1]


def export_starts(folder, destination):
    """Copy only the verified CPU starting points, not the retained draws."""
    starts = {}
    for count in CHAINS:
        name = f"hmc{count}"
        path = folder / "cpu" / name
        run = json.loads((path / "report.json").read_text())
        draws = path / "draws.npz"
        if (run["platform"] != "cpu" or run["config"]["chains"] != count
                or hashlib.sha256(draws.read_bytes()).hexdigest() != run["draws_sha256"]):
            raise ValueError(f"Wrong CPU run or checksum: {name}")
        with np.load(draws, allow_pickle=False) as raw:
            x = raw["initial_logits"]
        digest = hashlib.sha256(x.tobytes()).hexdigest()
        if (x.dtype != np.float64 or x.shape != (count, 41) or not np.isfinite(x).all()
                or digest != run["config"]["initial_sha256"]
                or digest != expected_config({}, count)["initial_sha256"]):
            raise ValueError(f"Unexpected initial logits: {name}")
        starts[name] = x
    with destination.open("xb") as output:
        np.savez(output, **starts)


def compare_paths(cpu, gpu):
    """Descriptive path agreement, separate from the convergence and QZ gates."""
    with np.load(cpu, allow_pickle=False) as a, np.load(gpu, allow_pickle=False) as b:
        for name in ("names", "initial_logits"):
            if not np.array_equal(a[name], b[name]):
                raise ValueError(f"Unmatched {name}")
        x, y = a["samples"], b["samples"]
        u, v = a["accepted"], b["accepted"]
        if x.shape != y.shape or u.shape != v.shape or x.shape[:-1] != u.shape:
            raise ValueError("Unmatched path dimensions")
        return dict(positions=u.size, decision_mismatches=int(np.count_nonzero(u != v)),
                    max_abs_sample_difference=float(np.max(np.abs(x - y))))


def audit(folder, gpu=None, *, portable_starts=False):
    if (jax.default_backend() != "cpu" or not jax.config.jax_enable_x64
            or jax.config.jax_threefry_partitionable
            or str(jax.config.jax_default_prng_impl) != "threefry2x32"):
        raise RuntimeError("Audit requires CPU, x64 and non-partitioned threefry2x32")
    bundle = verify(folder / "hlt_gpu_replay")
    gpu_bundle = bundle
    if portable_starts:
        if gpu is None:
            raise ValueError("Portable replay requires GPU reports")
        gpu_bundle = portable_manifest(folder / "hlt_gpu_replay/SHA256SUMS",
                                       gpu / "SHA256SUMS", Path(__file__).with_name("hlt41_hmc.py"))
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
    if portable_starts:
        result["gpu_bundle_sha256"] = gpu_bundle
    for device, root in (("cpu", folder / "cpu"), ("gpu", gpu)):
        if root is None:
            continue
        plan = json.loads((root / "plan.json").read_text())
        stamp = bundle if device == "cpu" else gpu_bundle
        if plan != dict(platform=device, chains=list(CHAINS), settings=SETTINGS, bundle_sha256=stamp):
            raise ValueError(f"Unexpected {device} sweep plan")
        versions = set()
        for count in CHAINS:
            print(f"CPU QZ: {device} {count} chains, {count * SETTINGS['draws']} draws", flush=True)
            path = root / f"hmc{count}"
            validate_runtime(json.loads((path / "report.json").read_text()), stamp, digest)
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
                agreement = compare_paths(folder / "cpu" / path.name / "draws.npz", path / "draws.npz")
                print(f"Matched paths ({count} chains): {agreement}", flush=True)
            _write_json(root / f"audited-{count}.json", run)
    _write_json(folder / ("comparison.json" if gpu else "cpu-audit.json"), result)
    return result["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--gpu", type=Path, help="Downloaded GPU sweep output directory")
    parser.add_argument("--portable-starts", action="store_true",
                        help="Allow the original published CPU/GPU bundle pair only")
    parser.add_argument("--export-starts", type=Path, metavar="FILE",
                        help="Export the CPU starting points instead of running the audit")
    args = parser.parse_args()
    if args.export_starts:
        if args.gpu or args.portable_starts:
            parser.error("--export-starts is a separate CPU-only operation")
        export_starts(args.folder, args.export_starts)
        raise SystemExit(0)
    raise SystemExit(0 if audit(args.folder, args.gpu, portable_starts=args.portable_starts) else 1)
