"""Replay the Julia T265 current-ROM objective; never infer convergence from parity."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy import special, stats

import surrogatenn_dsge as dsge
from surrogatenn_dsge.statespace import square_root_policy_loglikelihood_per_period
from surrogatenn_dsge.surrogate import FrozenMLP, NormStats, predict_frozen
from surrogatenn_dsge.switching import apply_gate_padding, calibrate_gate_bias
from profile_surrogate_pipeline_gpu import _hmc_chain_diagnostics

MODEL = Path(__file__).parent / "model_sources/Smets_Wouters_2007_HLT.jl"
BRANCHES = ("fullnn", "lineargate")
SEEDS = range(20260721, 20260725)
ATOL = 1e-6


def log_prior(specs, theta):
    theta = np.asarray(theta)
    total = np.zeros(theta.shape[:-1])
    for i, spec in enumerate(specs):
        a, b = spec["args"]
        lo, hi = spec["bounds"]
        distribution = {"Beta": stats.beta(a, b), "Normal": stats.norm(a, b),
                        "InvGamma": stats.invgamma(a, scale=b)}[spec["family"]]
        normalizer = distribution.cdf(hi) - distribution.cdf(lo)
        x = theta[..., i]
        total += np.where((lo <= x) & (x <= hi), distribution.logpdf(x) - np.log(normalizer), -np.inf)
    return total


def check_draws(chain, specs):
    x = np.asarray(chain["logits"])
    theta = np.asarray(chain["draws"])
    lo, hi = np.array([s["bounds"] for s in specs]).T
    if x.shape != theta.shape or not np.all(np.isfinite(x)):
        raise ValueError("Invalid retained logits")
    np.testing.assert_allclose(lo + (hi - lo) * special.expit(x), theta, rtol=2e-15, atol=1e-14)
    np.testing.assert_allclose(theta.mean(axis=0), chain["mean"], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(log_prior(specs, chain["mean"]), chain["lp_mean"], rtol=0, atol=1e-10)
    jac = np.sum(np.log(hi - lo) + special.log_expit(x) + special.log_expit(-x), axis=-1)
    return log_prior(specs, theta) + jac


def gate_probabilities(gate):
    eps, y = np.asarray(gate["e_stats"]), np.asarray(gate["f_stats"])
    base = np.zeros(len(eps), dtype=bool)
    score = np.zeros(len(eps))
    for enabled, x, tau in ((gate["use_eps"], eps, gate["tau_eps"]),
                            (gate["use_y"], y, gate["tau_y"])):
        if enabled:
            base |= x > tau
            score += (x - tau) / max(tau, np.finfo(float).eps)
    if base.sum() != 26 or apply_gate_padding(base, 4, 8, 4).sum() != 108:
        raise ValueError("Gate differs from the Julia T265 production log")
    score += special.logit(base.mean())
    bias = calibrate_gate_bias(score, float(base.mean()))
    return special.expit(bias + score).clip(1e-4, 1 - 1e-4)


def shock_jacobian(net, x, start, count, limit):
    """Derivative of the T265 clipped SiLU network with respect to shock inputs."""
    def layer(z, jac):
        prob = jax.nn.sigmoid(z)
        return z * prob, (prob * (1 + z * (1 - prob)))[:, None] * jac

    cols = slice(start, start + count)
    normalized = (x - net.norm.mu_x) / net.norm.sigma_x
    z1 = net.W1 @ normalized + net.b1
    h1, j1 = layer(z1, net.W1[:, cols] / net.norm.sigma_x[cols])
    h2, j2 = layer(net.W2 @ h1 + net.b2, net.W2 @ j1)
    output = 0.25 * (net.norm.mu_y + net.norm.sigma_y * (net.W3 @ h2 + net.b3))
    # Match jnp.clip's symmetric derivative at the two kinks.
    slope = jnp.where(abs(output) < limit, 1., jnp.where(abs(output) == limit, .5, 0.))
    return (slope * .25 * net.norm.sigma_y)[:, None] * (net.W3 @ j2)


def profile_path(policy, steady, state0, observations, sigma, correction, derivative=None):
    """Unit shocks, observation-only correction and one damped re-inversion.

    The linear shock Jacobian is constant over time. Factor its normal
    equations once, but preserve the Julia warm start and stopping criterion.
    """
    ny = observations.shape[0]
    h = policy[:ny, :len(state0)]
    impact = policy[:ny, len(state0):]
    scaled = impact / sigma[:, None]
    eye = jnp.eye(impact.shape[1])
    gram = scaled.T @ scaled + eye
    lhs = gram + 1e-4 * eye
    solve = jnp.linalg.solve(lhs, eye)
    constant = jnp.sum(jnp.log(2 * jnp.pi * sigma**2)) + len(eye) * jnp.log(2 * jnp.pi)

    def step(carry, y):
        state, previous = carry
        deviation = state - steady[ny:]
        innovation = y - steady[:ny] - h @ deviation
        rhs = scaled.T @ (innovation / sigma)

        def update(_, pair):
            eps, done = pair
            delta = solve @ (rhs - gram @ eps)
            new = jnp.where(done, eps, eps + delta)
            return new, done | (jnp.linalg.norm(delta) <= 1e-6 * (1 + jnp.linalg.norm(new)))

        eps, _ = jax.lax.fori_loop(0, 10, update, (previous, False))

        def residual(e):
            return (innovation - impact @ e - correction(state, e)) / sigma

        def objective(e):
            r = residual(e)
            return -0.5 * (r @ r + e @ e + constant)

        r = residual(eps)
        current = -0.5 * (r @ r + eps @ eps + constant)
        jac = (-jax.jacfwd(residual)(eps) if derivative is None else
               (impact + derivative(state, eps)) / sigma[:, None])
        delta = jnp.linalg.solve(jac.T @ jac + (1 + 1e-4) * eye, jac.T @ r - eps)
        delta *= 2 / jnp.maximum(2., jnp.max(jnp.abs(delta)))

        def backtrack(i, record):
            def attempt(_):
                candidate = eps + (0.5 ** i) * delta
                value = objective(candidate)
                accept = jnp.isfinite(value) & (value >= current - 1e-10)
                return jnp.where(accept, candidate, eps), jnp.where(accept, value, current), accept

            return jax.lax.cond(record[2], lambda _: record, attempt, None)

        # Julia tests alpha=1,...,1/512 (minimum alpha=0.001).
        shock, value, _ = jax.lax.fori_loop(
            0, 10, backtrack, (eps, current, jnp.linalg.norm(r) <= 1e-4))
        next_state = steady[ny:] + policy[ny:] @ jnp.concatenate((deviation, shock))
        return (next_state, shock), (value, shock)

    _, (values, shocks) = jax.lax.scan(step, (state0, jnp.zeros(len(eye))), observations.T)
    safe = jnp.max(jnp.diag(lhs)) / jnp.min(jnp.diag(lhs)) < 1e10
    return jnp.where(safe, values, -jnp.inf), shocks.T


def build_evaluator(payload, algorithm):
    source = MODEL.read_text()
    trimmed = "\n".join(line.rstrip() for line in source.splitlines())
    if hashlib.sha256(trimmed.encode()).hexdigest() != payload["sources"]["model_trimmed"]:
        raise ValueError("Model source differs from Julia")
    model = dsge.with_hlt_steady_state(dsge.parse_macro_model(source), balanced=True)
    t = model.timings
    obs = tuple(t.var.index(k) for k in payload["observables"])
    row = jnp.array(obs + tuple(t.var.index(k) for k in payload["states"]))
    if set(t.exo) != set(payload["shocks"]):
        raise ValueError("Shock names differ")
    # Julia fills non-state coordinates at their steady state before each step.
    positions = {n: i for i, n in enumerate(t.past_not_future_and_mixed)}
    ns = len(positions)
    cols = jnp.array([positions.get(n, len(t.exo) + ns) for n in payload["states"]] +
                     [ns + t.exo.index(n) for n in payload["shocks"]])
    y, sigma, s0 = map(jnp.array, (payload["observations"], payload["sigma"], payload["s0"]))
    probs = jnp.array(gate_probabilities(payload["gate"]))
    nn = payload["nn"]
    fields = [x for i in range(3) for x in (nn["weights"][f"W{i+1}"], nn["biases"][i])]
    frozen = FrozenMLP(*fields, NormStats(*nn["norm"]), 69, 7, nn["activation"])
    if frozen.activation != "silu" or frozen.W3 is None:
        raise ValueError("Expected the three-layer SiLU network")
    limit = 3 * jnp.array(nn["rmse"])

    def evaluate(theta, enabled):
        sol = dsge.solve_first_order_model_jax(
            model, parameter_values=dict(zip(payload["names"], theta)),
            qme_algorithm=algorithm, steady_state_tol=1e-10)
        policy, steady = sol.solution_matrix, sol.steady_state
        kalman = square_root_policy_loglikelihood_per_period(
            policy, t.past_not_future_and_mixed_idx, obs, y - steady[jnp.array(obs), None])
        reduced = jnp.pad(policy[row], ((0, 0), (0, 1)))[:, cols]

        def correct(state, shock):
            def neural(_):
                x = jnp.concatenate((state, shock, theta))
                return jnp.clip(0.25 * predict_frozen(frozen, x), -limit, limit)
            return jax.lax.cond(enabled, neural, lambda _: jnp.zeros(len(obs)), None)

        def derivative(state, shock):
            x = jnp.concatenate((state, shock, theta))
            return jax.lax.cond(enabled, lambda _: shock_jacobian(
                frozen, x, len(state), len(shock), limit),
                lambda _: jnp.zeros((len(obs), len(shock))), None)

        inversion, shocks = profile_path(reduced, steady[row], s0, y, sigma, correct, derivative)
        mixed = jnp.logaddexp(jnp.log1p(-probs) + kalman, jnp.log(probs) + inversion)
        ok = sol.converged & jnp.all(jnp.isfinite(inversion)) & jnp.all(jnp.isfinite(kalman))
        return jnp.where(ok, mixed.sum(), -jnp.inf), kalman, inversion, shocks

    return jax.jit(evaluate)


def diagnostics(chains, names):
    samples = np.stack([c["draws"] for c in chains], axis=1)
    diag = _hmc_chain_diagnostics(samples, names, elapsed_s=1.0)
    # This is a statistical audit. No runtime measurements are comparable.
    for row in [diag, *diag["parameters"].values()]:
        for key in tuple(row):
            if key.endswith("_per_second"):
                del row[key]
    diag["divergences"] = sum(c["divergences"] for c in chains)
    diag["depth_cap"] = sum(c["cap"] for c in chains)
    diag["passed"] = bool(diag["status"] == "ok" and not diag["divergences"]
                          and all(0 < c["acceptance"] <= 1 for c in chains)
                          and diag["max_rank_normalized_split_r_hat"] < 1.01
                          and min(diag["min_bulk_ess"], diag["min_tail_ess"]) >= 400)
    return diag


def paired_summary(deltas, enabled):
    """NN minus gated linear at common theta. Weight ESS ignores autocorrelation."""
    deltas = np.asarray(deltas)
    if not np.isfinite(deltas).all():
        raise ValueError("Invalid paired objective")
    weights = special.softmax(-deltas if enabled else deltas)
    return dict(count=len(deltas), mean=float(deltas.mean()), positive=float(np.mean(deltas > 0)),
                quantiles=np.quantile(deltas, [.05, .5, .95]).tolist(),
                weight_ess=float(1 / np.sum(weights**2)), largest_weight=float(weights.max()))


def audit(payload, output, *, pilot=False, algorithm="schur", paired=False):
    if not jax.config.x64_enabled:
        raise ValueError("Use JAX_ENABLE_X64=1")
    chains, names = payload["chains"], payload["names"]
    if (len(set(names)) != len(names) or len(names) != 18 or
            [(c["branch"], c["seed"]) for c in chains] != [(b, s) for b in BRANCHES for s in SEEDS]
            or len({c["sha256"] for c in chains}) != 8):
        raise ValueError("Need four distinct matched chains per branch")
    offsets = []
    for c in chains:
        if np.shape(c["draws"]) != (1000, 18) or np.shape(c["density"]) != (1000,):
            raise ValueError("Incomplete chain")
        offsets.append(check_draws(c, payload["prior"]))
    report = dict(sources=payload["sources"], algorithm=algorithm, pilot=pilot, tolerance=ATOL,
                  platform=jax.default_backend(), jax=jax.__version__, training_rom=payload["nn"]["rom_mode"],
                  diagnostics={}, replays=[], complete=False, passed=False)

    def save():
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(output)

    for branch in BRANCHES:
        d = diagnostics([c for c in chains if c["branch"] == branch], names)
        report["diagnostics"][branch] = d
        print(branch, {k: v for k, v in d.items() if k != "parameters"}, flush=True)
    save()
    print("Compiling T265 replay", flush=True)
    evaluate = build_evaluator(payload, algorithm)
    paired_deltas = {branch: [] for branch in BRANCHES}
    for c, offset in zip(chains, offsets):
        start = time.monotonic()
        enabled = c["branch"] == "fullnn"
        mean = float(evaluate(jnp.asarray(c["mean"]), enabled)[0])
        print(c["branch"], c["seed"], "mean LL", mean, "Julia", c["ll_mean"], flush=True)
        indices = [0, 499, 999] if pilot else range(1000)
        errors = []
        for i in indices:
            theta = jnp.asarray(c["draws"][i])
            ll = float(evaluate(theta, enabled)[0])
            if paired:
                alternative = float(evaluate(theta, not enabled)[0])
                paired_deltas[c["branch"]].append((ll - alternative) if enabled else (alternative - ll))
            error = ll + offset[i] - c["density"][i]
            if not np.isfinite(error):
                raise ValueError(f"Nonfinite replay: {c['branch']} {c['seed']} draw {i+1}")
            errors.append(abs(error))
            if pilot or (i + 1) % 100 == 0:
                print(f"  draw {i+1} max |delta|={max(errors):.4g} elapsed={time.monotonic()-start:.2f}s",
                      flush=True)
        result = dict(branch=c["branch"], seed=c["seed"], sha256=c["sha256"], draws=len(indices),
                      mean_ll_error=abs(mean-c["ll_mean"]), max_density_error=max(errors),
                      worst_draw=int(indices[int(np.argmax(errors))])+1,
                      failures=int(np.sum(np.array(errors) > ATOL)))
        report["replays"].append(result)
        save()
    if paired:
        report["paired"] = {k: paired_summary(v, k == "fullnn") for k, v in paired_deltas.items()}
    report["complete"] = not pilot
    report["density_matched"] = all(not r["failures"] and r["mean_ll_error"] <= ATOL
                                    for r in report["replays"])
    report["passed"] = not pilot and report["density_matched"] and all(
        d["passed"] for d in report["diagnostics"].values())
    save()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--paired", action="store_true", help="Rescore both targets at each retained position")
    parser.add_argument("--algorithm", choices=["schur", "schur_gpu"], default="schur")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must differ")
    result = audit(json.loads(args.input.read_text()), args.output, pilot=args.pilot,
                   algorithm=args.algorithm, paired=args.paired)
    print("Matched:", result["density_matched"], "Overall pass:", result["passed"])
    raise SystemExit(0 if (result["density_matched"] if args.pilot else result["passed"]) else 1)
