"""Check JAX gradients of the current-ROM T265 criterion in logit coordinates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from scipy import special

from validate_hlt18_posterior import build_evaluator, log_prior


def make_target(specs, evaluate):
    lower, upper = jnp.asarray([s["bounds"] for s in specs]).T
    width = upper - lower
    families = {"Beta": dist.Beta, "Normal": dist.Normal, "InvGamma": dist.InverseGamma}
    priors = [families[s["family"]](*s["args"]) for s in specs]

    def raw(theta):
        return sum(p.log_prob(x) for p, x in zip(priors, theta))

    # Truncation constants do not depend on theta. Compute once, outside the trace.
    center = lower + 0.5 * width
    constant = float(log_prior(specs, np.asarray(center))) - float(raw(center))

    def target(z, enabled):
        theta = lower + width * jax.nn.sigmoid(z)
        jac = jnp.sum(jnp.log(width) + jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z))
        value = evaluate(theta, enabled)[0] + raw(theta) + constant + jac
        return jnp.where(jnp.all((theta > lower) & (theta < upper)), value, -jnp.inf)

    return target


def check(payload):
    specs = payload["prior"]
    names = payload["names"]
    lower, upper = np.asarray([s["bounds"] for s in specs]).T
    width = upper - lower
    native = build_evaluator(payload, "schur_gpu")
    reference = build_evaluator(payload, "schur")
    grad = jax.jit(jax.value_and_grad(make_target(specs, native)))
    steps = (2e-5, 1e-5)
    atol, rtol = 1e-4, 1e-4
    results = []
    for chain in payload["chains"]:
        enabled = chain["branch"] == "fullnn"
        z = special.logit((chain["mean"] - lower) / width)
        value, slope = grad(jnp.asarray(z), enabled)
        slope = np.asarray(slope)
        jac = lambda x: (np.log(width) + special.log_expit(x) + special.log_expit(-x)).sum()
        value_error = abs(float(value) - (chain["ll_mean"] + chain["lp_mean"] + jac(z)))
        if not np.isfinite(slope).all() or not np.isfinite(value_error):
            raise ValueError("Non-finite objective or gradient")
        for h in steps:
            points = np.vstack([z + h * np.eye(len(z)), z - h * np.eye(len(z))])
            theta = lower + width * special.expit(points)
            logp = log_prior(specs, theta)
            f = np.array([float(reference(jnp.asarray(t), enabled)[0]) + p + jac(x)
                          for x, t, p in zip(points, theta, logp)])
            fd = (f[:len(z)] - f[len(z):]) / (2 * h)
            error = np.abs(slope - fd)
            ratio = error / (atol + rtol * np.abs(fd))
            if not np.all(np.isfinite(ratio)):
                raise ValueError("Non-finite QZ differences")
            row = dict(branch=chain["branch"], seed=chain["seed"], h=h,
                       value_error=value_error, worst=names[int(ratio.argmax())],
                       max_error=float(error.max()), max_ratio=float(ratio.max()),
                       failed=[n for n, r in zip(names, ratio) if r > 1])
            results.append(row)
            print(row, flush=True)
    passed = all(r["value_error"] <= 1e-6 and not r["failed"] for r in results)
    return dict(sources=payload["sources"], platform=jax.default_backend(), names=names,
                atol=atol, rtol=rtol, evaluations=results, passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not jax.config.x64_enabled or args.input.resolve() == args.output.resolve():
        parser.error("Require x64 and distinct input and output paths")
    report = check(json.loads(args.input.read_text()))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    raise SystemExit(0 if report["passed"] else 1)
