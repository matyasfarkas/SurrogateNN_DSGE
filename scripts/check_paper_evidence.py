"""Verify the internal consistency of the distributed summaries, without JAX."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def require(valid, message):
    if not valid:
        raise ValueError(message)


def check_design(rows, plan, comparison):
    ids = [row["draw"] for row in rows]
    require(len(set(ids)) == len(ids) == 467 and ids == [x["id"] for x in plan["draws"]],
            "Missing, duplicated or reordered draws")
    names = plan["names"]
    require(len(set(names)) == len(names) == 41 and names == comparison["config"]["names"],
            "Wrong HLT parameter list")
    outcomes = Counter(row["reference"] for row in rows)
    require(outcomes == comparison["outcomes"] == dict(
        ok=461, root_count_rejection=3, consumption_rejection=3), "Wrong outcomes")
    for row in rows:
        require(row["passes"] == "5", f"Incomplete CPU replay: {row['draw']}")
        if row["reference"] == "ok":
            require(row["stable"] == row["required"] == "26", "Stable root count")
            for metric in ("steady", "units", "log_productivity", "policy", "periods", "likelihood", "gradient"):
                require(0 <= float(row[metric + "_ratio"]) <= 1, f"{metric}: {row['draw']}")
        elif row["reference"] == "root_count_rejection":
            require(row["stable"] == "28" and row["required"] == "26", "Rejected root count")
    return outcomes


def check_hmc(stream, config):
    passed = True
    for device in ("cpu", "gpu"):
        run = stream["hmc"][device]
        d = run["diagnostics"]
        require(run["platform"] == device and len(d["acceptance_by_chain"]) == config["chains"],
                "Unexpected backend or chain count")
        warm = config["warmup"] // config["chunk"]
        times = run["chunk_s"]
        require(len(times) == warm + config["draws"] // config["chunk"]
                and all(math.isfinite(x) and x > 0 for x in times)
                and math.isclose(sum(times[:warm]), run["warmup_s"])
                and math.isclose(sum(times[warm:]), run["sampling_s"])
                and math.isfinite(run["total_s"]) and run["compile_s"] > 0
                and run["total_s"] >= sum(times) + run["compile_s"], "Inconsistent HMC time")
        require(0 <= d["qz_max_abs_log_density_error"] <= 1e-6, "QZ rescore failed")
        valid = (d["status"] == "ok" and not d["invalid_parameters"] and not d["divergences"]
                 and all(0 < x <= 1 for x in d["acceptance_by_chain"])
                 and 0 < d["max_rank_normalized_split_r_hat"] < 1.01
                 and min(d["min_bulk_ess"], d["min_tail_ess"]) >= 400)
        require(d["valid_for_comparison"] == valid, "Inconsistent convergence decision")
        passed &= valid
        for metric in ("min_bulk_ess", "min_tail_ess"):
            for key, time in (("_per_second", "sampling_s"), ("_per_total_second", "total_s")):
                require(math.isclose(d[metric + key], d[metric] / run[time]), "Incorrect ESS/s")
    require(passed == stream["passed"] == ("ess_rate_speedup" in stream), "Ineligible speed claim")
    if passed:
        cpu, gpu = (stream["hmc"][dev]["diagnostics"] for dev in ("cpu", "gpu"))
        expected = {k for k in cpu if k.startswith("min_") and "_per_" in k}
        if any(run.get("restored_chunks", 0) for run in stream["hmc"].values()):
            expected = {k for k in expected if "_total_" not in k}
        require(set(stream["ess_rate_speedup"]) == expected, "Incomplete speedup metrics")
        for k in expected:
            require(math.isclose(stream["ess_rate_speedup"][k], gpu[k] / cpu[k]), "Wrong speed ratio")


def check_sweep(sweep, base_config):
    pairs = sweep["comparisons"]
    require(set(pairs) == {"16", "32", "64", "128"} and sweep["passed"] is True,
            "Missing or failed chain sweep")
    keys = pairs["16"]["cpu"]["keys_sha256"]
    bundles = {"cpu": sweep["bundle_sha256"], "gpu": sweep["gpu_bundle_sha256"]}
    for size, pair in pairs.items():
        runs = {device: pair[device] for device in bundles}
        config = dict(base_config, chains=int(size), draws=1024, warmup=128,
                      initial_sha256=runs["cpu"]["config"]["initial_sha256"])
        for device, run in runs.items():
            require(run["config"] == config and len(config["initial_sha256"]) == 64,
                    "Unmatched sweep configuration or starts")
            require(run["bundle_sha256"] == bundles[device] and run["keys_sha256"] == keys
                    and run["prng"] == "threefry2x32" and run["partitionable"] is False,
                    "Unexpected sweep bundle or random stream")
            require(run["restored_chunks"] == (21 if (device, size) == ("cpu", "128") else 0),
                    "Incorrect checkpoint history")
            d = run["diagnostics"]
            params = d["parameters"]
            require(set(params) == set(config["names"]), "Wrong sweep parameter labels")
            for name, lo, hi in zip(config["names"], config["lower"], config["upper"]):
                p = params[name]
                require(hi > lo and p["std"] > 0 and math.isclose(
                    p["std"] * math.sqrt(12) / (hi - lo), p["sd_over_prior_sd"]),
                    "Incorrect parameter SD ratio")
                for metric in ("bulk_ess", "tail_ess"):
                    require(math.isclose(p[metric] / run["sampling_s"], p[metric + "_per_second"]),
                            "Incorrect parameter ESS/s")
            for field, summary, aggregate in (
                ("bulk_ess", "min_bulk_ess", min), ("tail_ess", "min_tail_ess", min),
                ("rank_normalized_split_r_hat", "max_rank_normalized_split_r_hat", max),
            ):
                values = [p[field] for p in params.values()]
                require(all(math.isfinite(v) and v > 0 for v in values)
                        and math.isclose(aggregate(values), d[summary]), f"Incorrect {summary}")
            count = sum(abs(p["sd_over_prior_sd"] - 1) <= 0.05 for p in params.values())
            require(count == d["sd_within_5pct_of_prior_count"] == 37, "Incorrect prior SD comparison")
        require(runs["cpu"]["diagnostics"]["acceptance_by_chain"] ==
                runs["gpu"]["diagnostics"]["acceptance_by_chain"], "Unmatched chain acceptance rates")
        speed = pair["ess_rate_speedup"]
        check_hmc(dict(hmc=runs, passed=True, ess_rate_speedup=speed), config)
        print(f'{size} chains: {speed["min_bulk_ess_per_second"]:.2f}x sampling bulk ESS/s')


def main():
    docs = ROOT / "docs"
    comparison = json.loads((docs / "hlt41_gpu_comparison.json").read_text())
    design = (docs / "hlt41_design.json").read_bytes()
    require(hashlib.sha256(design).hexdigest() == comparison["design_sha256"], "Wrong design hash")
    data = json.loads((ROOT / "benchmarks/results/test_payloads.json").read_text())
    case = next(c for c in data["cases"] if c["name"] == "medium_sw07_hlt")
    payload = json.dumps([case["observables"], case["observations"]], separators=(",", ":"))
    require(hashlib.sha256(payload.encode()).hexdigest() == comparison["config"]["data_sha256"],
            "Wrong observation hash")
    model = ROOT / "benchmarks/model_sources/Smets_Wouters_2007_HLT.jl"
    if model.is_file():
        require(hashlib.sha256(model.read_bytes()).hexdigest() == comparison["config"]["model_sha256"],
                "Wrong HLT source hash")
    with (docs / "hlt_normalized_cpu.csv").open(newline="") as handle:
        outcomes = check_design(list(csv.DictReader(handle)), json.loads(design), comparison)
    print("Reported Julia comparison:", dict(outcomes))
    require(set(comparison["batches"]) == {"64", "128", "256"}, "Missing batch")
    for size, pair in comparison["batches"].items():
        cpu, gpu = (pair[dev]["warm_ms_per_point"] for dev in ("cpu", "gpu"))
        require(cpu > 0 and gpu > 0 and math.isclose(cpu / gpu, pair["speedup"]), "Wrong batch ratio")
        print(f"Batch {size}: {cpu/gpu:.2f}x warm throughput")
    require(set(comparison["streams"]) == {"on", "off"}, "Missing HMC random stream")
    for name, stream in comparison["streams"].items():
        check_hmc(stream, comparison["config"])
        print("Threefry partitioning", name, "eligible:", stream["passed"])
    check_sweep(json.loads((docs / "hlt41_sweep.json").read_text()), comparison["config"])
    print("Summary checks passed. No solver or sampler was run.")


if __name__ == "__main__":
    main()
