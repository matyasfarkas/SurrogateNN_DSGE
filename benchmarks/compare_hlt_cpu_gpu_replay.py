"""Compare matched normalized HLT validation reports, not posterior sampling."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def timing(report, draws, device, batch, numpyro):
    rows = report["results"]
    if (report["device"] != device or report["algorithm"] != "schur_gpu"
            or report["batch_size"] != batch or report["numpyro"] != numpyro
            or not all(report[k] for k in ("normalized", "balanced", "analytical", "square_root"))):
        raise ValueError("Replay configuration mismatch")
    if [r["id"] for r in rows] != draws or not all(r["passed"] for r in rows):
        raise ValueError("Failed, incomplete or reordered replay")
    if not all(math.isfinite(r["seconds"]) and r["seconds"] > 0 for r in rows):
        raise ValueError("Invalid synchronized timing")
    first = sum(r["seconds"] for r in rows[:batch])
    warm = sum(r["seconds"] for r in rows[batch:]) / (len(rows) - batch)
    if not (math.isclose(first, report["first_batch_seconds"])
            and math.isclose(warm, report["warm_seconds_per_point"])):
        raise ValueError("Inconsistent batch timing")
    complete = [r for r in rows if r["reference"] == "ok"]
    keys = ["likelihood", "gradient"]
    if not numpyro:
        keys += ["steady", "log_productivity", "units", "policy", "periods"]
    worst = {}
    for key in keys:
        ratios = [r[key]["tolerance_ratio"] for r in complete]
        if not all(0 <= x <= 1 for x in ratios):
            raise ValueError(f"Failed {key} tolerance")
        i = ratios.index(max(ratios))
        worst[key] = dict(id=complete[i]["id"], ratio=ratios[i])
    return dict(jax=report["jax"], device=report["device_kind"], first_seconds=first,
                warm_ms_per_point=warm * 1000, timed_seconds=sum(r["seconds"] for r in rows),
                worst=worst)


def reference_design(bundle):
    design = (bundle / "verified.json").read_bytes()
    reference = (bundle / "verified.jsonl").read_bytes()
    plan = json.loads(design)
    draws = [d["id"] for d in plan["draws"]]
    refs = [json.loads(line) for line in reference.splitlines()]
    if (len(set(plan["names"])) != 41 or len(plan["names"]) != 41
            or len(set(draws)) != len(draws) or len(draws) <= 32
            or [r["draw"] for r in refs] != plan["draws"]):
        raise ValueError("Incomplete HLT design")
    expected = []
    for r in refs:
        if r["names"] != plan["names"]:
            raise ValueError("Score labels differ")
        if (r.get("detail") == "Nonpositive consumption share" and r["consumption_share"] <= 0):
            expected.append("consumption_rejection")
        elif r["stable"] != r["expected"] and r["min_gap"] > 1e-8:
            expected.append("root_count_rejection")
        elif r["status"] == "ok" and r["stable"] == r["expected"] and len(r["factor_gradient"]) == 41:
            expected.append("ok")
        else:
            raise ValueError("Unresolved reference")
    hashes = dict(design_sha256=hashlib.sha256(design).hexdigest(),
                  reference_sha256=hashlib.sha256(reference).hexdigest())
    return plan["names"], draws, expected, hashes


def compare(folder):
    _, draws, expected, hashes = reference_design(folder / "hlt_gpu_replay")
    comparisons = {}
    for name, batch in (("staged-1", 1), ("staged-8", 8), ("staged-32", 32), ("numpyro", 8)):
        pair = {}
        for device, path in (("cpu", folder / f"cpu-{name}.json"),
                             ("gpu", folder / "results" / f"{name}.json")):
            report = json.loads(path.read_text())
            if (any(report[k] != value for k, value in hashes.items())
                    or [r["reference"] for r in report["results"]] != expected):
                raise ValueError(f"{path}: mismatched input or classification")
            if device == "cpu":
                tolerances = report["tolerances"]
            elif report["tolerances"] != tolerances:
                raise ValueError("CPU and GPU tolerances differ")
            pair[device] = timing(report, draws, device, batch, name == "numpyro")
        pair["warm_speedup"] = pair["cpu"]["warm_ms_per_point"] / pair["gpu"]["warm_ms_per_point"]
        comparisons[name] = pair
    return dict(**hashes, outcomes=Counter(expected), comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    result = compare(folder)
    (folder / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["outcomes"])
    for name, pair in result["comparisons"].items():
        print(name, "CPU/GPU warm ms per point:",
              *(round(pair[device]["warm_ms_per_point"], 4) for device in ("cpu", "gpu")),
              "speedup", round(pair["warm_speedup"], 3))
