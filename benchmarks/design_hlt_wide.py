"""Construct shared HLT test points without inventing a joint economic prior."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

from surrogatenn_dsge import parse_macro_model
from surrogatenn_dsge.parameter_sampling import latin_hypercube_unit, sample_prior_parameters
from surrogatenn_dsge.parameters import get_parameter_specs

MODEL = Path(__file__).parent / "model_sources/Smets_Wouters_2007_HLT.jl"


def sw07_priors(source):
    """Read the four-number declarations, not executable Turing/estimation code."""
    block = source.split("dists = [", 1)[1].split("]", 1)[0]
    result = {}
    for line in block.strip().splitlines():
        match = re.fullmatch(
            r"\s*(Normal|Gamma|InverseGamma|Beta)\(([^)]+)\),\s*#\s*(\w+)\s*", line,
        )
        if not match:
            raise ValueError(f"Unrecognized SW07 prior declaration: {line}")
        family, args, name = match.groups()
        parts = args.replace(" ", "").split(",")
        if family != "Normal" and parts.pop() != "μσ=true":
            raise ValueError(f"Expected moments for {name}")
        mu, sd, lo, hi = map(float, parts)
        if name in result or not (lo < hi and sd > 0):
            raise ValueError(f"Invalid SW07 prior {name}")
        if family == "Normal":
            law = stats.norm(mu, sd)
        elif family == "Beta":
            concentration = mu * (1 - mu) / sd**2 - 1
            law = stats.beta(mu * concentration, (1 - mu) * concentration)
        elif family == "Gamma":
            law = stats.gamma((mu / sd)**2, scale=sd**2 / mu)
        else:
            shape = 2 + (mu / sd)**2
            law = stats.invgamma(shape, scale=mu * (shape - 1))
        if not law.cdf(lo) < law.cdf(hi):
            raise ValueError(f"Empty distribution for {name}")
        result[name] = (lo, hi, law)
    return result


def design(julia_project, count, seed, extra_bounds=None):
    model = parse_macro_model(MODEL.read_text())
    names = model.free_parameter_names
    center = {k: float(model.parameter_values[model.parameter_names.index(k)]) for k in names}
    sw = sw07_priors((julia_project / "test/test_sw07_estimation.jl").read_text())
    hlt = get_parameter_specs("phase1_18params")
    bounds = {n: [lo, hi] for n, (lo, hi, _) in sw.items()}
    bounds.update({spec.name: list(spec.bounds) for spec in hlt})
    missing = set(names) - set(bounds)
    if missing != {"ctou", "cg", "clandaw", "curvw"} or len(sw) != 36:
        raise ValueError("Parameter coverage differs from the expected Julia declarations")
    if extra_bounds is None:
        # Sensitivity only: vary positive levels by +/-50%, and the wage markup
        # above one rather than the gross markup. These are NOT prior bounds.
        extra_bounds = {}
        for key in sorted(missing):
            origin = 1.0 if key == "clandaw" else 0.0
            half = (center[key] - origin) / 2
            extra_bounds[key] = [center[key] - half, center[key] + half]
    if set(extra_bounds) != missing:
        raise ValueError(f"Expected bounds for exactly {sorted(missing)}")
    bounds.update(extra_bounds)
    lo, hi = np.array([bounds[n] for n in names], dtype=float).T
    if not np.all(np.isfinite(lo) & np.isfinite(hi) & (lo < hi)):
        raise ValueError("Invalid support interval")

    rng = np.random.default_rng(seed)
    sw_points = {}
    for n, (a, b, law) in sw.items():
        sw_points[n] = law.ppf(rng.uniform(law.cdf(a), law.cdf(b), size=count))
    hlt_points = sample_prior_parameters(hlt, count, seed=seed + 1)
    draws = [{"id": "baseline", "parameters": {}}]
    for i in range(count):
        draws.append({"id": f"sw36-{i}", "parameters": {n: v[i] for n, v in sw_points.items()}})
        draws.append({"id": f"hlt18-{i}", "parameters": dict(zip(hlt_points.names, hlt_points.theta[:, i]))})

    # Test the whole box, then isolate each tail at the same interior point.
    lhs = latin_hypercube_unit(count, len(names), seed=seed + 2)
    for i, point in enumerate(lo + lhs.T * (hi - lo)):
        draws.append({"id": f"stress41-lhs-{i}", "parameters": dict(zip(names, point))})
    anchor = dict(zip(names, (hi + lo) / 2))
    for name, a, b in zip(names, lo, hi):
        for side, f in (("low", 0.001), ("high", 0.999)):
            draws.append({"id": f"stress41-{side}-{name}",
                          "parameters": {**anchor, name: a + f * (b - a)}})
    return {"names": names, "draws": draws, "seed": seed, "stress_bounds": bounds,
            "stress_only": sorted(missing), "sw36_bounds": {n: [a, b] for n, (a, b, _) in sw.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--julia-project", type=Path, default=Path("../SurrogateNN_Estimation.jl"))
    parser.add_argument("--seed", type=int, default=20261015)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--extra-bounds", type=Path, help="JSON mapping from four names to [low, high]")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extras = json.loads(args.extra_bounds.read_text()) if args.extra_bounds else None
    plan = design(args.julia_project, args.count, args.seed, extras)
    args.output.write_text(json.dumps(plan, indent=2, allow_nan=False))
    print(len(plan["draws"]), "cases;", len(plan["names"]), "score components")
