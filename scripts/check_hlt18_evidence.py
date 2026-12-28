"""Check the published T265 summary files without using the private chains."""
import json
import math
from pathlib import Path


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(folder):
    def read(suffix):
        return json.loads((folder / f"hlt18_{suffix}.json").read_text())

    qz, native, gradient = map(read, ("schur", "schur_gpu", "gradient"))
    reference = [(b, seed) for b in ("fullnn", "lineargate") for seed in range(20260721, 20260725)]
    names = gradient["names"]
    require(len(names) == len(set(names)) == 18, "Expected 18 distinct parameters")
    require(qz["sources"] == native["sources"] == gradient["sources"], "Inconsistent inputs")
    require(qz["diagnostics"] == native["diagnostics"], "Different chain diagnostics")
    for kind, d in (("schur", qz), ("schur_gpu", native)):
        require(d["algorithm"] == kind and d["complete"] and not d["pilot"]
                and d["platform"] == "cpu" and d["tolerance"] == 1e-6, "Incomplete CPU replay")
        require([(r["branch"], r["seed"]) for r in d["replays"]] == reference, "Chain list")
        hashes = [r["sha256"] for r in d["replays"]]
        require(len(set(hashes)) == 8 and hashes == [r["sha256"] for r in qz["replays"]], "Draw hashes")
        for row in d["replays"]:
            require(row["draws"] == 1000 and 1 <= row["worst_draw"] <= 1000
                    and row["failures"] == 0 and 0 <= row["max_density_error"] <= 1e-6
                    and 0 <= row["mean_ll_error"] <= 1e-6, "Density mismatch")
        require(d["density_matched"] and not d["passed"], "Do not promote sampler failure")
        print(kind, "maximum absolute density error", max(r["max_density_error"] for r in d["replays"]))
    for branch in ("fullnn", "lineargate"):
        d = qz["diagnostics"][branch]
        pars = d["parameters"]
        require(d["status"] == "ok" and not d["invalid_parameters"] and set(pars) == set(names),
                "Incomplete diagnostics")
        for metric, fn in (("bulk_ess", min), ("tail_ess", min), ("rank_normalized_split_r_hat", max)):
            values = [v[metric] for v in pars.values()]
            require(all(math.isfinite(x) and x > 0 for x in values)
                    and fn(values) == d[fn.__name__ + "_" + metric], metric)
        require(d["max_rank_normalized_split_r_hat"] < 1.01 and
                min(d["min_bulk_ess"], d["min_tail_ess"]) >= 400, "ESS or R-hat failure")
        require(d["divergences"] == (2 if branch == "fullnn" else 0)
                and d["depth_cap"] == (3163 if branch == "fullnn" else 0)
                and d["passed"] == (branch == "lineargate"), "Sampler decision")
        pair = qz["paired"][branch]
        require(pair["count"] == 4000 and 0 <= pair["positive"] <= 1
                and 1 <= pair["weight_ess"] <= pair["count"]
                and 1 / pair["count"] <= pair["largest_weight"] <= 1, "Invalid paired summary")
    checks = gradient["evaluations"]
    require(gradient["passed"] and gradient["atol"] == gradient["rtol"] == 1e-4
            and [(x["branch"], x["seed"], x["h"]) for x in checks] ==
            [(b, s, h) for b, s in reference for h in (2e-5, 1e-5)], "Incomplete gradient evaluation")
    require(all(not x["failed"] and x["worst"] in names and 0 <= x["value_error"] <= 1e-6
                and 0 <= x["max_ratio"] <= 1 for x in checks), "Gradient mismatch")
    print("T265 summary consistent. Density replay passed; nonlinear sampler failed.")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parents[1] / "docs")
