"""The binomial/log mean-space wall as an inequality constraint of a REML search.

A REML search minimises ``V(rho)``, the Laplace criterion at the penalized
mode ``beta(rho)``.  For binomial/log that mode is a maximum over ``eta <= 0``,
and ``V`` exists only where the mode is interior: past the set of smoothing
parameters where an event row's predictor reaches the wall, the mode holds a
row on it and the Laplace approximation does not exist (Wood, Pya & Saefken
2016, section 3.1).  Only event rows reach it (Petersen & Deddens 2010, Comm.
Stat. Theory Methods 39(5), Theorem 2.1).  The search is therefore an
inequality-constrained problem, ``min V(rho)`` subject to ``c_i(rho) =
eta_i(beta(rho)) <= cap`` on the event rows, whose constraints are known only
through the inner solve: a bilevel problem whose upper level ends where the
lower level's active set changes (Hong & Grigas 2026, arXiv 2605.11476,
section 1, on that change making the upper objective nonsmooth).  ``V`` falls
towards the wall on real books, so its minimum can sit on it.

At an interior candidate each ``c_i`` is smooth, with the implicit derivative
``d eta_i / d rho_j = (x_i - mean_x)' d beta_j``, ``d beta_j = -H^-1 lambda_j
S_j beta`` (Wood 2011, section 3.4), the same derivative the REML gradient
differentiates through.  The standard tools for such a constraint then apply
(Nocedal & Wright 2006, chapters 12 and 18):

- ``wall_step``: the search's Newton model minimised subject to the
  constraints linearised at the candidate, a sequential quadratic programming
  step, solved by the shared QP solver (``constrained_qp``), keeping each
  row's fraction of its slack an interior-point method keeps
  (``_FRACTION_TO_BOUNDARY``): the criterion exists only strictly inside;
- ``wall_step_length``: where that QP declines, the step as it is, cut to
  the same fraction, the fraction-to-the-boundary step length of an
  interior-point method (Wachter & Biegler 2006, eq. 15);
- ``wall_at_trial``: re-evaluates each wall row's slack at a refused trial
  so ``wall_step`` can compute a second-order correction when wall curvature
  causes the Maratos effect (Wachter & Biegler 2006, section 2.4);
- ``wall_secant``: applies one BFGS update on the Lagrangian gradient
  change so the Newton model includes the wall's curvature along active rows
  (Nocedal & Wright 2006, chapter 18);
- ``wall_kkt``: the first-order KKT residual at the candidate, the
  Lagrangian's gradient ``g + A' mu`` with ``mu >= 0`` and the complementarity
  ``mu' slack``, the stopping test of constrained solvers (Wachter & Biegler
  2006, Math. Program. 106, eq. 5; Cartis, Gould & Toint 2017, arXiv
  1705.04895, scaled KKT conditions).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from superglm._family_link import _BINOMIAL_LOG_CAP_ETA
from superglm.reml.penalty_algebra import penalty_component_matvec
from superglm.solvers.hessian_factor import HessianFactor, as_hessian_factor
from superglm.solvers.mode_score import _DEFAULT_REML_TOL

# The fraction of its slack a step may spend on each row, so that a full step
# lands strictly inside and the slack falls by 1 - tau per step: the
# fraction-to-the-boundary rule and IPOPT's tau_min (Wachter & Biegler 2006,
# Math. Program. 106, eq. 15 and section 3.10).
_FRACTION_TO_BOUNDARY = 0.99

# Slack reserve (~1e-10 in eta at default ``reml_tol``) that no step spends:
# well above float64 rounding in ``eta`` while small enough for complementarity
# to clear the stopping bar.
_SPENT_SLACK = -1e-3 * _BINOMIAL_LOG_CAP_ETA


@dataclass(frozen=True)
class MeanSpaceWall:
    """The wall linearised at a candidate: ``eta_i + normals_i' d <= cap`` on ``rows``.

    ``rows`` are sorted event-row indices a step within the search's step bound
    can carry to the predictor cap; ``normals`` are their predictors'
    derivatives in log lambda, one column per smoothing parameter; ``slack`` is
    ``cap - eta_i``, positive at an interior candidate; ``spent`` is the
    minimum slack reserve no step spends.
    """

    rows: NDArray
    normals: NDArray
    slack: NDArray
    spent: float = _SPENT_SLACK

    @property
    def room(self) -> NDArray:
        """Return the slack each row allows a linearised step to spend."""
        kept = np.maximum(
            (1.0 - _FRACTION_TO_BOUNDARY) * self.slack, np.minimum(self.slack, self.spent)
        )
        return self.slack - kept


def linearize_wall(
    dm,
    penalties,
    lambdas: dict[str, float],
    beta: NDArray,
    eta: NDArray,
    y: NDArray,
    weights: NDArray,
    inverse: NDArray | HessianFactor,
    mean_x: NDArray,
    reach: float,
    tolerance: float,
) -> MeanSpaceWall | None:
    """The wall's linearisation at an interior candidate, or ``None`` with no row in reach.

    ``inverse`` and ``mean_x`` are the candidate's profiled Hessian inverse
    and the centre its intercept is profiled on; ``reach`` bounds a step's
    largest move in any log lambda, so a row whose slack exceeds ``reach``
    times its normal's 1-norm stays inside along every step the search takes.
    ``tolerance`` is ``reml_tol``, scaling ``spent`` down to ``1e-2 *
    _SPENT_SLACK`` as the stopping tolerance tightens.
    """
    event = (np.asarray(weights) > 0.0) & (np.asarray(y, dtype=np.float64) >= 1.0)
    if not np.any(event):
        return None
    factor = as_hessian_factor(inverse)
    gms = dm.group_matrices
    normals = np.empty((int(np.count_nonzero(event)), len(penalties)))
    for j, pc in enumerate(penalties):
        penalty_beta = np.zeros(beta.shape[0])
        penalty_beta[pc.group_sl] = lambdas[pc.name] * penalty_component_matvec(
            pc, beta[pc.group_sl], gms[pc.group_index]
        )
        dbeta = -factor.solve(penalty_beta)
        # the profiled intercept moves by -mean_x' dbeta
        normals[:, j] = (dm.matvec(dbeta) - float(mean_x @ dbeta))[event]
    slack = _BINOMIAL_LOG_CAP_ETA - np.asarray(eta, dtype=np.float64)[event]
    near = slack <= reach * np.sum(np.abs(normals), axis=1)
    if not np.any(near):
        return None
    spent = _SPENT_SLACK * float(np.clip(tolerance / _DEFAULT_REML_TOL, 1e-2, 1.0))
    return MeanSpaceWall(np.flatnonzero(event)[near], normals[near], slack[near], spent)


def wall_kkt(
    gradient: NDArray,
    wall: MeanSpaceWall,
    judged: NDArray,
    lower: NDArray,
    upper: NDArray,
    gradient_bar: float | NDArray,
    objective_bar: float,
) -> tuple[NDArray, float, float, NDArray] | None:
    """``(lagrangian, complementarity, error, mu)``: the candidate's scaled KKT error on the wall.

    The multipliers ``mu >= 0`` minimise ``max(|r / gradient_bar|_inf, mu'
    slack / objective_bar)`` over the ``judged`` directions, a linear
    programme: ``r`` is the Lagrangian gradient ``g + A' mu`` against
    ``gradient_bar`` and ``mu' slack`` is the complementarity (the decrease the
    linear model of ``V`` still finds by moving onto the wall) against
    ``objective_bar``, each in its own units (Wachter & Biegler 2006, Math.
    Program. 106, eq. 5).  ``gradient`` is ``V``'s unprojected gradient.  A
    direction on its ``lower`` bound absorbs positive ``g + A' mu`` via its
    bound multiplier, so only its negative part counts, and on its ``upper``
    bound only its positive part (Nocedal & Wright 2006, Theorem 12.1), judged
    jointly because a wall multiplier shifts bound-held directions too.
    ``gradient_bar`` may be scalar or per-direction so held flat directions
    are judged against their own hold bar alongside the free directions.  The
    candidate meets the KKT tolerance when ``error`` (recomputed from ``mu``)
    is below 1.  ``lagrangian`` is zero off ``judged``; returns ``None`` if
    the linear programme fails.
    """
    from scipy.optimize import linprog

    gradient = np.asarray(gradient, dtype=np.float64)
    judged = np.asarray(judged, dtype=bool)
    bar = np.broadcast_to(gradient_bar, gradient.shape)
    # a row per sign the residual may not take: g + A' mu <= theta gradient_bar
    # off the lower bound, -(g + A' mu) <= theta gradient_bar off the upper one
    rises = judged & ~np.asarray(lower, dtype=bool)
    falls = judged & ~np.asarray(upper, dtype=bool)
    k = wall.normals.shape[0]
    # Scale every row by its bar so tight bars do not fall below HiGHS's absolute tolerance.
    normals, score = (wall.normals / bar).T, gradient / bar
    rows = np.vstack((normals[rises], -normals[falls], wall.slack / objective_bar))
    solved = linprog(
        np.concatenate((np.zeros(k), [1.0])),
        A_ub=np.column_stack((rows, np.full(rows.shape[0], -1.0))),
        b_ub=np.concatenate((-score[rises], score[falls], [0.0])),
        bounds=(0.0, None),
        method="highs",
    )
    if solved.status != 0:
        return None
    mu = solved.x[:k]
    lagrangian = np.where(judged, gradient + wall.normals.T @ mu, 0.0)
    lagrangian = np.where(rises, lagrangian, np.minimum(lagrangian, 0.0))
    lagrangian = np.where(falls, lagrangian, np.maximum(lagrangian, 0.0))
    complementarity = float(mu @ wall.slack)
    error = max(float(np.max(np.abs(lagrangian) / bar)), complementarity / objective_bar)
    return lagrangian, complementarity, error, mu


def wall_secant(
    hessian: NDArray,
    free: NDArray,
    step: NDArray,
    gradient_change: NDArray,
    before: MeanSpaceWall,
    wall: MeanSpaceWall,
    mu: NDArray,
) -> NDArray:
    """Return ``hessian`` after one BFGS update from the Lagrangian gradient change on ``free``.

    The REML Hessian models the criterion's curvature but omits the wall's; the
    difference of ``g + A' mu`` at the current multipliers ``mu`` captures both
    (Nocedal & Wright 2006, chapter 18).  Leaves ``hessian`` unchanged if any
    row with ``mu > 0`` was absent from ``before`` or if ``s' y <= 0`` on
    ``free``; ``before.rows`` must be sorted.
    """
    held = np.flatnonzero(mu > 0.0)
    at = np.searchsorted(before.rows, wall.rows[held])
    if np.any(at == before.rows.size) or np.any(before.rows[at] != wall.rows[held]):
        return hessian
    change = gradient_change + (wall.normals[held] - before.normals[at]).T @ mu[held]
    s, y = step[free], change[free]
    if not s @ y > 0.0:
        return hessian
    Hs = hessian @ s
    return hessian - np.outer(Hs, Hs) / (s @ Hs) + np.outer(y, y) / (s @ y)


def wall_step_length(wall: MeanSpaceWall, step: NDArray) -> float:
    """Return the largest ``t <= 1`` with ``t normals_i' step <= wall.room[i]`` on every row."""
    rise = wall.normals @ step
    up = rise > 0.0
    if not np.any(up):
        return 1.0
    return float(min(1.0, np.min(wall.room[up] / rise[up])))


def wall_crossed(wall: MeanSpaceWall, step: NDArray) -> bool:
    """Return whether ``step`` carries any wall row past ``wall.room`` on the linearised wall."""
    return bool(np.any(wall.normals @ step > wall.room))


def wall_at_trial(wall: MeanSpaceWall, eta: NDArray) -> MeanSpaceWall:
    """Return ``wall`` with slacks shifted to the refused trial's predictor ``eta``.

    ``eta`` is the trial's relaxed-maximum linear predictor, so each entry
    includes the wall's curvature along the step.  Passing the result to
    ``wall_step`` yields a second-order correction targeting the slack each row
    keeps from the candidate: minimum-norm in the model metric under a zero
    gradient, or holding active rows against their target under the full step's
    model gradient ``g + H d``.
    """
    room = _BINOMIAL_LOG_CAP_ETA - eta[wall.rows] - (wall.slack - wall.room)
    return replace(wall, slack=room / _FRACTION_TO_BOUNDARY)


def wall_step(
    hessian: NDArray,
    gradient: NDArray,
    wall: MeanSpaceWall,
    free: NDArray,
    held: NDArray,
    *,
    lower: NDArray | None = None,
    upper: NDArray | None = None,
) -> NDArray | None:
    """Return the Newton model's minimiser over ``free`` inside the linearised wall, or ``None``.

    Minimises ``g' d + d' H d / 2`` subject to ``normals_i' (d + held) <=
    wall.room[i]`` and box bounds ``lower <= d <= upper`` on ``free``: keeping
    the box inside the QP avoids post-step clipping that would violate the
    wall.  ``hessian`` is positive definite on ``free`` and ``held`` carries
    the step's fixed coordinates.  Returns ``None`` if the QP solver declines
    or fails to converge (for instance, when no free move can pull an
    overspent row back inside).
    """
    from superglm.solvers.constrained_qp import solve_constrained_qp

    room = wall.room - wall.normals @ held
    rows, bounds = -wall.normals[:, free], -room
    if lower is not None and upper is not None:
        identity = np.eye(np.asarray(free).size)
        rows = np.vstack((rows, identity, -identity))
        bounds = np.concatenate((bounds, lower, -np.asarray(upper)))
    try:
        # Zero is primal-feasible unless ``room`` is negative, so only overspent rows need the dual solver.
        solved = solve_constrained_qp(
            hessian, -gradient[free], rows, bounds, _dual_method=bool(np.any(room < 0.0))
        )
    except ValueError:
        return None
    return solved.beta if solved.converged else None
