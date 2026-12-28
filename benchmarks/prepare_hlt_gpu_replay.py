"""Pack CPU-generated Julia references and only the sources required for replay."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def split_cases(plan, levels, analytic):
    if not plan["draws"] or len(set(plan["names"])) != 41 or len(plan["names"]) != 41:
        raise ValueError("Expected 41 distinct score names and a nonempty design")
    if len(set(d["id"] for d in plan["draws"])) != len(plan["draws"]):
        raise ValueError("Duplicate IDs")
    for records in (levels, analytic):
        if [r["draw"] for r in records] != plan["draws"]:
            raise ValueError("Incomplete or reordered Julia reference")
        if any(r["names"] != plan["names"] for r in records):
            raise ValueError("Mismatched score order")
    accepted, unresolved = [], []
    for primary, secondary in zip(levels, analytic):
        if "stable" in primary and "stable" in secondary and primary["stable"] != secondary["stable"]:
            raise ValueError(f"Conflicting root counts: {primary['draw']['id']}")
        for label, row in (("numerical", primary), ("analytical", secondary)):
            if "stable" not in row or (row.get("min_gap") or 0) <= 1e-8:
                continue
            if row["status"] == "ok" or row["stable"] != row["expected"]:
                accepted.append(dict(row, equilibrium_source=label))
                break
        else:
            unresolved.append({"draw": primary["draw"], "numerical": primary.get("detail"),
                               "analytical": secondary.get("detail"),
                               "residual": secondary.get("ss_error")})
    if not accepted:
        raise ValueError("No resolved reference cases")
    return accepted, unresolved


def normalized_cases(plan, records):
    """Require complete coverage; never select a subset of the normalized run."""
    if (not plan["draws"] or len(plan["names"]) != 41 or len(set(plan["names"])) != 41
            or len({d["id"] for d in plan["draws"]}) != len(plan["draws"])
            or [r["draw"] for r in records] != plan["draws"]):
        raise ValueError("Incomplete or inconsistent 41-parameter design")
    for row in records:
        if row["names"] != plan["names"]:
            raise ValueError("Mismatched score order")
        if (row["status"] == "solution" and row.get("detail") == "Nonpositive consumption share"
                and math.isfinite(row["consumption_share"]) and row["consumption_share"] <= 0):
            continue
        if ("stable" not in row or not (row.get("min_gap") or 0) > 1e-8
                or not row.get("wide_jacobian") or "log_productivity" not in row):
            raise ValueError(f"Missing normalized solution: {row['draw']['id']}")
        if row["stable"] != row["expected"]:
            continue
        if (row["status"] != "ok" or len(row["factor_gradient"]) != len(plan["names"])
                or not row["factor_periods"] or not row["policy"] or not row["units"]):
            raise ValueError(f"Incomplete normalized reference: {row['draw']['id']}")
    return records


def build(folder, *, normalized=False):
    def load(name):
        return [json.loads(line) for line in (folder / name).read_text().splitlines()]

    plan = json.loads((folder / "design.json").read_text())
    if normalized:
        accepted = normalized_cases(plan, load("normalized.jsonl"))
        unresolved = []
    else:
        accepted, unresolved = split_cases(plan, load("levels.jsonl"), load("analytic.jsonl"))
    print(f"Verified reference set: {len(accepted)}; unresolved: {len(unresolved)}")
    verified = dict(plan, draws=[r["draw"] for r in accepted])
    (folder / "verified.json").write_text(json.dumps(verified, allow_nan=False))
    (folder / "verified.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in accepted))
    (folder / "unresolved.json").write_text(json.dumps(unresolved, indent=2, allow_nan=False))
    files = [ROOT / "benchmarks" / key for key in (
        "model_sources/Smets_Wouters_2007_HLT.jl", "validate_hlt_prior_parity.py",
        "run_hlt_gpu_replay.sh",
    )]
    files.extend(sorted((ROOT / "src/surrogatenn_dsge").rglob("*.py")))
    files.append(ROOT / "LICENSE")
    files.append(ROOT / "THIRD_PARTY_NOTICES.md")
    if normalized:
        files.extend(ROOT / "benchmarks" / name for name in (
            "hlt41_hmc.py", "profile_surrogate_pipeline_gpu.py", "run_hlt41.sh", "hlt41_sweep.py",
        ))
    contents = {str(f.relative_to(ROOT)): f.read_bytes() for f in files}
    if normalized:
        contents["normalized.flag"] = b"productivity units\n"
    payload = json.loads((ROOT / "benchmarks/results/test_payloads.json").read_text())
    case = next(c for c in payload["cases"] if c["name"] == "medium_sw07_hlt")
    keys = ("name", "observations", "observables", "reference_steady_state")
    contents["benchmarks/results/test_payloads.json"] = json.dumps(
        {"cases": [{k: case[k] for k in keys}]}, allow_nan=False,
    ).encode()
    for name in ("design.json", "verified.json", "verified.jsonl", "unresolved.json"):
        contents[name] = (folder / name).read_bytes()
    contents["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {path}\n" for path, data in contents.items()
    ).encode()
    with tarfile.open(folder / "hlt_gpu_replay.tar.gz", "w:gz") as archive:
        for path, data in contents.items():
            info = tarfile.TarInfo("hlt_gpu_replay/" + path)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--normalized", action="store_true")
    args = parser.parse_args()
    build(args.folder, normalized=args.normalized)
