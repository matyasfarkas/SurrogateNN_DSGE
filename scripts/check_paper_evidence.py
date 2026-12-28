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
        require(set(stream["ess_rate_speedup"]) == expected, "Incomplete speedup metrics")
        for k in expected:
            require(math.isclose(stream["ess_rate_speedup"][k], gpu[k] / cpu[k]), "Wrong speed ratio")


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
    print("Summary checks passed. No solver or sampler was run.")


if __name__ == "__main__":
    main()
