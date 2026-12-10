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
- ``wall_kkt``: the first-order KKT residual at the candidate, the
  Lagrangian's gradient ``g + A' mu`` with ``mu >= 0`` and the complementarity
  ``mu' slack``, the stopping test of constrained solvers (Wachter & Biegler
  2006, Math. Program. 106, eq. 5; Cartis, Gould & Toint 2017, arXiv
  1705.04895, scaled KKT conditions).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from superglm._family_link import _BINOMIAL_LOG_CAP_ETA
from superglm.reml.penalty_algebra import penalty_component_matvec
from superglm.solvers.hessian_factor import HessianFactor, as_hessian_factor

# The fraction of its slack a step may spend on each row, so that a full step
# lands strictly inside and the slack falls by 1 - tau per step: the
# fraction-to-the-boundary rule and IPOPT's tau_min (Wachter & Biegler 2006,
# Math. Program. 106, eq. 15 and section 3.10).
_FRACTION_TO_BOUNDARY = 0.99


@dataclass(frozen=True)
class MeanSpaceWall:
    """The wall linearised at a candidate: ``eta_i + normals_i' d <= cap`` on ``rows``.

    ``rows`` are the event rows a step within the search's step bound can
    carry to the cap; ``normals`` their predictors' derivatives in log
    lambda, one column per smoothing parameter; ``slack`` their ``cap -
    eta_i``, positive at an interior candidate.
    """

    rows: NDArray
    normals: NDArray
    slack: NDArray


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
) -> MeanSpaceWall | None:
    """The wall's linearisation at an interior candidate, or ``None`` with no row in reach.

    ``inverse`` and ``mean_x`` are the candidate's profiled Hessian inverse
    and the centre its intercept is profiled on; ``reach`` bounds a step's
    largest move in any log lambda, so a row whose slack exceeds ``reach``
    times its normal's 1-norm stays inside along every step the search takes.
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
    return MeanSpaceWall(np.flatnonzero(event)[near], normals[near], slack[near])


def wall_kkt(
    gradient: NDArray,
    wall: MeanSpaceWall,
    judged: NDArray,
    lower: NDArray,
    upper: NDArray,
    gradient_bar: float,
    objective_bar: float,
) -> tuple[NDArray, float, float] | None:
    """``(lagrangian, complementarity, error)``: the candidate's scaled KKT error on the wall.

    The multipliers ``mu >= 0`` minimise ``max(|r|_inf / gradient_bar, mu'
    slack / objective_bar)`` over the ``judged`` directions, a linear
    programme: ``r`` the Lagrangian's gradient ``g + A' mu`` against the
    search's gradient bar and the complementarity ``mu' slack``, the decrease
    the linear model of ``V`` still finds by moving onto the wall, against
    its objective bar, each in its own units, as an interior-point solver
    scales its optimality error (Wachter & Biegler 2006, Math. Program. 106,
    eq. 5).  ``gradient`` is ``V``'s own, unprojected.  A direction on its
    ``lower`` bound has a bound multiplier that absorbs a positive ``g + A'
    mu``, so only its negative part counts, and on its ``upper`` bound only
    its positive part: the KKT conditions of ``min V`` subject to the wall and
    the box (Nocedal & Wright 2006, Theorem 12.1), judged jointly, since a
    wall multiplier moves the gradient on a bound-held direction too.  The
    candidate is a KKT point to the search's tolerance when ``error``,
    recomputed from ``mu``, is below 1.  The Lagrangian is zero off
    ``judged``; ``None`` where the programme fails.
    """
    from scipy.optimize import linprog

    gradient = np.asarray(gradient, dtype=np.float64)
    judged = np.asarray(judged, dtype=bool)
    # a row per sign the residual may not take: g + A' mu <= theta gradient_bar
    # off the lower bound, -(g + A' mu) <= theta gradient_bar off the upper one
    rises = judged & ~np.asarray(lower, dtype=bool)
    falls = judged & ~np.asarray(upper, dtype=bool)
    k = wall.normals.shape[0]
    solved = linprog(
        np.concatenate((np.zeros(k), [1.0])),
        A_ub=np.vstack(
            (
                np.hstack(
                    (wall.normals[:, rises].T, np.full((int(rises.sum()), 1), -gradient_bar))
                ),
                np.hstack(
                    (-wall.normals[:, falls].T, np.full((int(falls.sum()), 1), -gradient_bar))
                ),
                np.concatenate((wall.slack, [-objective_bar]))[None, :],
            )
        ),
        b_ub=np.concatenate((-gradient[rises], gradient[falls], [0.0])),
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
    error = max(float(np.max(np.abs(lagrangian))) / gradient_bar, complementarity / objective_bar)
    return lagrangian, complementarity, error


def wall_step_length(wall: MeanSpaceWall, step: NDArray) -> float:
    """The largest ``t <= 1`` with ``t normals_i' step <= tau slack_i`` on every row."""
    rise = wall.normals @ step
    up = rise > 0.0
    if not np.any(up):
        return 1.0
    return float(min(1.0, np.min(_FRACTION_TO_BOUNDARY * wall.slack[up] / rise[up])))


def wall_crossed(wall: MeanSpaceWall, step: NDArray) -> bool:
    """Whether ``step`` carries a row past its fraction of the slack on the linearised wall."""
    return bool(np.any(wall.normals @ step > _FRACTION_TO_BOUNDARY * wall.slack))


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
    """The Newton model's minimiser over the ``free`` directions inside the linearised wall.

    ``min g'd + d'Hd / 2`` subject to ``normals_i' (d + held) <= tau
    slack_i``, ``tau`` the fraction to the boundary, and ``lower <= d <=
    upper`` on the free directions, the box a trial is clipped to: a step
    the box would clip afterwards loses the part that kept it inside the
    wall.  ``hessian`` is the search's positive definite model on the free
    directions and ``held`` the step's fixed part on the others.  ``None``
    where the held part alone crosses the wall or the QP solver declines.
    """
    from superglm.solvers.constrained_qp import solve_constrained_qp

    room = _FRACTION_TO_BOUNDARY * wall.slack - wall.normals @ held
    if np.any(room < 0.0):
        return None
    rows, bounds = -wall.normals[:, free], -room
    if lower is not None and upper is not None:
        identity = np.eye(np.asarray(free).size)
        rows = np.vstack((rows, identity, -identity))
        bounds = np.concatenate((bounds, lower, -np.asarray(upper)))
    try:
        solved = solve_constrained_qp(hessian, -gradient[free], rows, bounds, _dual_method=False)
    except ValueError:
        return None
    return solved.beta if solved.converged else None
