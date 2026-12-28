"""Matched, fixed-work-per-chain HLT sampler sweep. Run from a private replay bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
CHAINS = (16, 32, 64, 128)
SETTINGS = dict(warmup=128, draws=1024, chunk=32, leapfrog=6, step=0.48, seed=20261015)


def verify(root):
    manifest = root / "SHA256SUMS"
    if not (root / "normalized.flag").is_file():
        raise ValueError("Use a normalized private HLT replay bundle")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Bundle checksum mismatch: {name}")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def child_env(platform):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONUNBUFFERED="1",
               JAX_ENABLE_X64="1", JAX_THREEFRY_PARTITIONABLE="0",
               JAX_DEFAULT_PRNG_IMPL="threefry2x32", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    if platform == "cpu":
        env["JAX_PLATFORMS"] = "cpu"
    return env


def run(platform, out, resume=False):
    stamp = verify(ROOT)
    env = child_env(platform)
    out.mkdir(parents=True, exist_ok=resume)
    plan = dict(platform=platform, chains=list(CHAINS), settings=SETTINGS, bundle_sha256=stamp)
    path = out / "plan.json"
    if resume:
        if json.loads(path.read_text()) != plan:
            raise ValueError("Cannot resume a different plan")
    else:
        path.write_text(json.dumps(plan, indent=2) + "\n")
    eligible = True
    for count in CHAINS:
        folder = out / f"hmc{count}"
        report = folder / "report.json"
        if not report.exists():
            command = [sys.executable, "-u", str(ROOT / "benchmarks/hlt41_hmc.py"),
                       "--platform", platform, "--output", str(folder),
                       "--chains", str(count), "--checkpoint"]
            for name, value in SETTINGS.items():
                command.extend([f"--{name}", str(value)])
            if resume and folder.is_dir():
                command.append("--resume")
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "Starting", count, "chains", flush=True)
            with (out / f"hmc{count}.log").open("a") as log:
                with subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True) as proc:
                    for line in proc.stdout:
                        print(line, end="", flush=True)
                        print(line, end="", file=log, flush=True)
            if not report.is_file() or proc.returncode not in (0, 1):
                raise RuntimeError(f"HMC {count} failed, inspect {folder}.log")
        saved = json.loads(report.read_text())
        if (saved["bundle_sha256"] != stamp or saved["platform"] != platform or saved["partitionable"]
                or saved["prng"] != "threefry2x32" or saved["config"]["chains"] != count
                or any(saved["config"][k] != v for k, v in SETTINGS.items())
                or hashlib.sha256((folder / "draws.npz").read_bytes()).hexdigest() != saved["draws_sha256"]):
            raise ValueError(f"Inconsistent results for {count} chains")
        passed = saved["diagnostics"]["valid_for_comparison"]
        eligible &= passed
        print(count, "chains finished, diagnostics:", passed, flush=True)
    print("All chain counts completed. Run the independent CPU audit.", flush=True)
    return eligible


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    raise SystemExit(0 if run(args.platform, args.output, args.resume) else 1)
