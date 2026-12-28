from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import special


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import validate_hlt18_posterior
    return validate_hlt18_posterior


def test_linear_profile_matches_conditional_mode(audit):
    obs = jnp.array([[0.2, 1.3, -0.35]])
    sigma = 0.25
    values, eps = audit.profile_path(jnp.array([[0., 1.5], [0.9, 1.]]), jnp.zeros(2),
                                     jnp.array([0.3]), obs, jnp.array([sigma]),
                                     lambda s, e: jnp.zeros_like(e))
    expected = 1.5 * obs / (sigma**2 + 1.5**2)
    np.testing.assert_allclose(eps, expected, atol=1e-11)
    ll = -0.5 * (((obs - 1.5 * expected) / sigma)**2 + expected**2 + 2 * np.log(2*np.pi*sigma))
    np.testing.assert_allclose(values, ll[0], atol=1e-11)


def test_one_refinement_propagates_corrected_shocks(audit):
    def path(c):
        return audit.profile_path(jnp.array([[1., 1.], [.5, .4]]), jnp.zeros(2),
                                  jnp.array([0.]), jnp.array([[1., .5]]), jnp.ones(1),
                                  lambda state, shock: c * shock**2)

    def expected(y):
        start = y / 2
        j = 1 + 0.4 * start
        return start + (j * (y - start - .2 * start**2) - start) / (j**2 + 1 + 1e-4)

    _, shocks = jax.jit(path)(.2)
    first = expected(1.)
    np.testing.assert_allclose(shocks[0], [first, expected(.5 - .4 * first)], atol=1e-10)
    score = lambda c: path(c)[0].sum()
    fd = (score(.20001) - score(.19999)) / .00002
    assert float(jax.grad(score)(.2)) == pytest.approx(float(fd), abs=1e-7)


def test_truncated_priors_and_logit_transform(audit):
    from check_hlt18_gradients import make_target
    specs = [
        dict(family="Beta", bounds=[.1, .9], args=[.5, .2]),
        dict(family="InvGamma", bounds=[.001, 5.], args=[2., .1]),
        dict(family="Normal", bounds=[2., 150.], args=[64.5, 25.]),
    ]
    z = np.array([[.2, -.3, .4], [.8, .7, -.8]])
    theta = np.array([.1,.001,2.]) + np.array([.8,4.999,148.]) * special.expit(z)
    chain = dict(logits=z, draws=theta, mean=theta.mean(0), lp_mean=audit.log_prior(specs, theta.mean(0)))
    offsets = audit.check_draws(chain, specs)
    target = make_target(specs, lambda x, flag: (0.,))
    np.testing.assert_allclose(jax.vmap(target, in_axes=(0,None))(z, True), offsets, atol=1e-11)
    chain["draws"] = theta[::-1]
    with pytest.raises(AssertionError):
        audit.check_draws(chain, specs)


def test_divergence_fails_even_well_mixed_draws(audit):
    rng = np.random.default_rng(51)
    chains = [dict(draws=rng.normal(size=(1000, 1)), cap=0, divergences=0, acceptance=.9)
              for _ in range(4)]
    assert audit.diagnostics(chains, ["x"])["passed"]
    chains[0]["divergences"] = 1
    assert not audit.diagnostics(chains, ["x"])["passed"]


def test_paired_weight_direction_and_stability(audit):
    deltas = np.array([1000., 1000., 999.])
    for enabled in [False, True]:
        r = audit.paired_summary(deltas, enabled)
        w = special.softmax(-deltas if enabled else deltas)
        assert r["weight_ess"] == pytest.approx(1 / np.sum(w**2))
        assert r["largest_weight"] == pytest.approx(w.max())
    with pytest.raises(ValueError):
        audit.paired_summary([np.nan], True)


def test_analytic_shock_jacobian_matches_autodiff_including_clipping(audit):
    rng = np.random.default_rng(7)
    norm = audit.NormStats(rng.normal(size=6), np.arange(1.,7.), [0., 1.], [.4, 2.])
    net = audit.FrozenMLP(*(rng.normal(size=s) for s in [(5, 6), 5, (4, 5), 4, (2, 4), 2]),
                          norm, 6, 2, "silu")
    x = jnp.array(rng.normal(size=6))
    for limit in (jnp.array([100.,100.]), jnp.array([.0001,100.])):
        def fn(shock):
            return jnp.clip(.25 * audit.predict_frozen(net, x.at[2:4].set(shock)), -limit, limit)

        expected = jax.jacfwd(fn)(x[2:4])
        np.testing.assert_allclose(audit.shock_jacobian(net, x, 2, 2, limit), expected, atol=1e-13)
