"""Warm-started Richardson difference of the negative LAML in one log lambda.

Refit at ``rho_k +- h`` from the base fit's coefficients with a tight inner
tolerance, take the central difference of the search's ``_laplace_objective`` on a step
ladder, and report the order-4 Richardson estimate of the finest pair. Its
resolution is Ridders' error estimate (Ridders 1982; Press et al., *Numerical
Recipes*, 3rd ed., sec. 5.7): the larger of the finest pair's difference and
the change from the coarser pair's Richardson estimate. The second term
catches a probe whose objective moves by a few 1e-8, which shifts one central
difference by about that over ``2h`` while the finest pair still agrees.
A probe whose rank method, rank or curvature source differs from the base
fit is refused: the objective is not a smooth function of lambda across such
a seam and the difference would be noise.

``held_tilt`` returns the slope and curvature subtracted from the log-likelihood on held columns.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from superglm.distributional.smoothing.objective import _laplace_objective
from superglm.distributional.solver.solver import fit_dense_fixed_lambda


@dataclass(frozen=True)
class OracleGradient:
    value: float
    resolution: float


def probe_fit(family, layout, y, plan, lambdas, base_fit, config):
    """Warm-started tight refit at ``lambdas`` with the base fit's provenance."""
    penalty = layout.penalty_matrix(lambdas)
    fit = fit_dense_fixed_lambda(
        family,
        layout,
        y,
        plan,
        penalty,
        initial=base_fit.coefficients,
        config=replace(config, tolerance=1e-11, max_iterations=500),
    )
    if not fit.converged:
        raise RuntimeError("oracle probe did not converge")
    same = (
        fit.terminal_rank.method == base_fit.terminal_rank.method
        and fit.terminal_rank.rank == base_fit.terminal_rank.rank
        and fit.terminal_curvature.actual_source == base_fit.terminal_curvature.actual_source
    )
    if not same:
        raise RuntimeError("oracle probe changed provenance; the objective is not smooth here")
    return fit


def held_tilt(layout, coefficients):
    """Return the held-column slope and curvature subtracted from the log-likelihood at ``coefficients``.

    Expands ``StackedLayout.held_slopes`` and ``held_bend`` to all coefficients, returning zeros after ``fit``.
    """
    slope, curvature = np.zeros(layout.n_coefficients), np.zeros((layout.n_coefficients,) * 2)
    held = list(layout.held)
    if layout.held_slopes is not None:
        slope[held] = layout.held_slopes
    if layout.held_bend is not None:
        bend, centre = layout.held_bend
        slope[held] += bend @ (coefficients[held] - centre)
        curvature[np.ix_(held, held)] = bend
    return slope, curvature


def _objective_at(family, layout, y, plan, lambdas, base_fit, config) -> float:
    fit = probe_fit(family, layout, y, plan, lambdas, base_fit, config)
    return _laplace_objective(
        fit, layout=layout, lambdas=lambdas, face=None, objective_tolerance=1e-7
    )


def oracle_gradient(
    family,
    layout,
    y,
    plan,
    lambdas: Mapping[str, float],
    base_fit,
    config,
    name: str,
    *,
    steps=(2e-2, 1e-2, 5e-3),
) -> OracleGradient:
    def central(h: float) -> float:
        up = dict(lambdas)
        up[name] = lambdas[name] * math.exp(h)
        down = dict(lambdas)
        down[name] = lambdas[name] * math.exp(-h)
        return (
            _objective_at(family, layout, y, plan, up, base_fit, config)
            - _objective_at(family, layout, y, plan, down, base_fit, config)
        ) / (2.0 * h)

    g = [central(h) for h in steps]
    richardson = (4.0 * g[-1] - g[-2]) / 3.0
    coarser = (4.0 * g[-2] - g[-3]) / 3.0
    resolution = max(abs(g[-1] - g[-2]), abs(richardson - coarser))
    return OracleGradient(value=float(richardson), resolution=float(resolution))
