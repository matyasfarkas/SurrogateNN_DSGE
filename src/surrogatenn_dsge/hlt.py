"""Opt-in balanced-growth equilibrium for the unconstrained SW07 HLT equations."""
from __future__ import annotations

from dataclasses import replace
from functools import partial

import jax.numpy as jnp
import sympy as sp

from .inference import _check_equilibrium_jax
from .model import MacroModel, SteadyStateResult


def _balanced_jacobian(model, levels):
    """Scale the symbolic derivatives, not rounded level derivatives."""
    ss = dict(zip(model.steady_state_names, model._steady_state_symbols))
    p = dict(zip(model.parameter_names, model._parameter_symbols))
    markup = p["clandaw"]
    power = markup * (1 + p["curvW"]) / (markup - 1)
    # At trend inflation the reset wage and the wage index coincide. The
    # three wage equations share w**power, which can be smaller than 1e-300.
    ss.update(dw=ss["w"], wnew=ss["w"], gamw1=ss["gamw3"] * ss["w"]**power)
    ss["gamw2"] = ss["gamw1"] * ss["w"] / markup
    t = model.timings
    names = (*t.future_not_past_and_mixed, *t.var, *t.past_not_future_and_mixed, *t.exo)
    at_ss = dict(zip(model._dynamic_symbols, (ss.get(name, 0) for name in names)))
    matrix = model._dynamic_jacobian.copy()
    for i, equation in enumerate(model._linearization_expressions):
        present = {name for name, symbol in zip(names, model._dynamic_symbols)
                   if symbol in equation.free_symbols}
        wage_row = bool(present.intersection(("gamw1", "gamw2")))
        if wage_row:
            row_unit = ss["gamw2" if "gamw2" in present else "gamw1"]
        for j, name in enumerate(names):
            if not matrix[i, j]:
                continue
            derivative = matrix[i, j].xreplace(at_ss)
            column_unit = ss[name] if name in levels else 1
            if wage_row:
                derivative = sum(
                    sp.powsimp(term * column_unit / row_unit, combine="exp")
                    for term in sp.Add.make_args(derivative)
                )
            else:
                derivative *= column_unit
            matrix[i, j] = derivative
    return sp.lambdify([*model._steady_state_symbols, *model._parameter_symbols],
                       matrix, modules="jax", cse=True)


def with_hlt_steady_state(model: MacroModel, *, balanced: bool = False) -> MacroModel:
    """Use the analytical HLT equilibrium in JAX, including the NumPyro path.

    With balanced=True the reported equilibrium norm is the largest absolute
    equation residual divided by that equation's sum of absolute terms.
    Calibration equations still use absolute errors. For the standard HLT
    observables the square-root filter then works in relative state units.
    """
    return _configure_hlt(model, balanced=balanced, normalized=False)


def _configure_hlt(model, *, balanced, normalized):
    if (model.name != "Smets_Wouters_2007_HLT" or model.has_obc
            or set(model.calibrated_parameter_names) != {"cpie", "mcflex"}):
        raise ValueError("Expected the unconstrained Smets_Wouters_2007_HLT model")
    levels = ("gamw1", "gamw2", "gamw3", "gam1", "gam2", "gam3", "xi", "xiflex",
              "lab", "labflex", "w", "wflex", "dw", "wnew", "y", "yflex", "k", "kflex",
              "kp", "kpflex", "inve", "inveflex", "c", "cflex", "rk", "rkflex", "afuncD",
              "afuncDflex", "mc", "gy")
    scales = None
    if balanced:
        scales = sp.lambdify(
            [*model._steady_state_symbols, *model._parameter_symbols],
            [sum(sp.Abs(term) for term in sp.Add.make_args(eq))
             for eq in model._steady_state_expressions],
            modules="jax",
        )
    result = replace(model, _jax_equilibrium=partial(_hlt_equilibrium, normalized=normalized),
                     _jax_level_names=levels,
                     _jax_equation_scales=scales,
                     _jax_balanced_jacobian=_balanced_jacobian(model, levels) if balanced else None)
    calibration = result.solve_steady_state_jax(tol=1e-10)
    calibration.require_convergence()
    rows = result._first_order_static_equation_rows_for_values(
        calibration.steady_state, calibration.parameter_values,
    )
    return replace(result, _jax_static_rows=rows)


def hlt_log_productivity(model: MacroModel, resolved_parameters):
    """Log steady output per hour, in the original HLT units."""
    p = dict(zip(model.parameter_names, resolved_parameters))
    a = p["calfa"]
    rk = 1 / p["cbetabar"] - 1 + p["ctou"]
    return (a * jnp.log(a / rk) - jnp.log(p["cfc"])) / (1 - a)


def with_hlt_normalized_units(model: MacroModel) -> MacroModel:
    """Return the unconstrained HLT model in productivity units, not raw levels.

    Divide goods, wages and price recursions by steady output per hour P,
    marginal utility by P**(-csigma), and gamw1, gamw2 by P**b, P**(b+1)
    where b = clandaw/(clandaw-1) - curvw. Seven standard observables and
    shocks are unchanged. Use only with the original HLT equations.
    """
    if model._jax_equilibrium is not None:
        raise ValueError("Apply normalized units to a freshly parsed HLT model")
    p = dict(zip(model.parameter_names, model._parameter_symbols))
    if model.name != "Smets_Wouters_2007_HLT" or model.has_obc:
        raise ValueError("Expected the unconstrained Smets_Wouters_2007_HLT model")
    a = p["calfa"]
    rk = 1 / p["cbetabar"] - 1 + p["ctou"]
    # P**(alpha-1) is finite even when P is not. Only production and
    # marginal cost retain this factor, in both sticky and flexible blocks.
    factor = p["cfc"] * (rk / a)**a

    def transform(equations, technology):
        result = []
        changed = 0
        for eq in equations:
            if eq.has(technology) and eq.has(a):
                eq = eq.xreplace({technology: technology * factor})
                changed += 1
            result.append(eq)
        if changed != 4:
            raise ValueError("Expected both HLT production and marginal-cost blocks")
        return tuple(result)

    steady = dict(zip(model.steady_state_names, model._steady_state_symbols))
    current = model._dynamic_symbols[model.timings.nFuture_not_past_and_mixed
                                     + model.timings.var.index("a")]
    normalized = replace(
        model,
        _steady_state_expressions=transform(model._steady_state_expressions, steady["a"]),
        _dynamic_expressions=transform(model._dynamic_expressions, current),
        _linearization_expressions=transform(model._linearization_expressions, current),
    )
    return _configure_hlt(normalized, balanced=True, normalized=True)


def _hlt_equilibrium(model, parameters, tol, *, normalized=False):
    p = dict(zip(model.parameter_names, parameters))
    a, fc, wage_markup = p["calfa"], p["cfc"], p["clandaw"]
    growth, discount = p["cgamma"], p["cbetabar"]
    inflation = 1 + p["constepinf"] / 100
    rk = 1 / discount - 1 + p["ctou"]
    # The resource constraint and capital Euler equation fix C/Y. Factor
    # shares then determine hours independently of the scale of production.
    investment_rate = growth - 1 + p["ctou"]
    share = 1 - p["cg"] - investment_rate * a / rk
    habit = 1 - p["chabb"] / growth
    hours = ((1 - a) / (wage_markup * share * habit)) ** (1 / (1 + p["csigl"]))
    productivity = 1. if normalized else jnp.exp(hlt_log_productivity(model, parameters))
    wage = (1 - a) * productivity
    output = hours * productivity
    capital = hours * a * wage / (rk * (1 - a))
    consumption = share * output
    investment = investment_rate * capital
    utility = (jnp.exp((p["csigma"] - 1) * hours ** (1 + p["csigl"]) / (1 + p["csigl"]))
               * (habit * consumption) ** (-p["csigma"]))
    # No price or wage dispersion at trend inflation. Reset recursions
    # reduce to geometric sums; the wage block retains the level of wages.
    price_factor = output / (1 - growth * discount * p["cprobp"])
    wage_factor = hours / (1 - growth * discount * p["cprobw"])
    wage_weight = wage ** (wage_markup * (1 + p["curvW"]) / (wage_markup - 1))
    rate = inflation / discount
    state = dict.fromkeys(("a", "b", "ms", "qs", "qsaux", "spinf", "sw", "zcap",
                           "zcapflex", "pk", "pkflex", "Pratio", "dp", "pdot", "pdotl",
                           "wdot", "wdotl"), 1.)
    state.update(dict.fromkeys(("Sfunc", "Sfuncflex", "SfuncD", "SfuncDflex", "afunc",
                                "afuncflex", "epinfma", "ewma", "ygap"), 0.))
    for name, value in (("y", output), ("lab", hours), ("k", capital), ("kp", growth * capital),
                        ("w", wage), ("c", consumption), ("inve", investment), ("xi", utility),
                        ("rk", rk), ("afuncD", rk)):
        state[name] = state[name + "flex"] = value
    state.update(
        mc=1 / fc, gy=p["cg"], dw=wage, wnew=wage, r=rate, rrflex=1 / discount, pinf=inflation,
        gam1=price_factor, gam2=price_factor / fc, gam3=price_factor,
        gamw1=wage_factor * wage_weight, gamw2=wage_factor * wage_weight * wage / wage_markup,
        gamw3=wage_factor, labobs=p["constelab"], pinfobs=p["constepinf"], robs=100 * (rate - 1),
        dy=p["ctrend"], dc=p["ctrend"], dinve=p["ctrend"], dwobs=p["ctrend"],
    )
    p.update(cpie=inflation, mcflex=1 / fc)
    resolved = jnp.stack([p[name] for name in model.parameter_names])
    full = jnp.stack([state[name] for name in model.timings.var])
    valid, residual = _check_equilibrium_jax(model, full, resolved, tol)
    valid &= (a > 0) & (a < 1) & (fc > 0) & (wage_markup > 1)
    valid &= (share > 0) & (habit > 0) & (rk > 0) & (hours > 0) & (output > 0)
    valid &= (investment > 0) & (price_factor > 0) & (wage_factor > 0)
    valid &= (utility > 0) & (state["gamw1"] > 0) & (state["gamw2"] > 0)
    return SteadyStateResult(full, model._extract_base_steady_state_jax(full), resolved,
                             valid, jnp.int32(0), residual)
