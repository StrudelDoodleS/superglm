"""Binomial/log mean-space overlay for direct IRLS: Newton steps and true-score certificate.

Encapsulates the mean-space handling for the binomial/log pair, whose log link
can leave the probability space and whose clipped deviance is flat where
``clip_mu`` holds a row. ``_IRLSDirectMeanSpaceOverlay`` isolates this logic so
it can be replaced cleanly if superseded by a constrained-QP method on
``eta <= 0``. Mean-space and link-domain trial predicates belong to the shared
line search, not this overlay.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from superglm._family_link import _BINOMIAL_LOG_CAP_ETA
from superglm._group_matrix._lookup_tables import lookup_plan, table_leverages
from superglm._roundoff import EPS as _EPS_FLOAT
from superglm._roundoff import TINY as _TINY
from superglm._roundoff import gamma as _gamma
from superglm.links import _BINOMIAL_CLIP_MU_EPS
from superglm.solvers.centered_system import build_centered_system
from superglm.solvers.irls_state import (
    _IRLSState,
    _mean_space_halving_budget,
    _state_merit,
    mean_space_boundary_rows,
    mean_space_clipped_rows,
    mean_space_first_halving,
    mean_space_log_likelihood_rows,
    mean_space_newton_rows,
    mean_space_score_rows,
)
from superglm.solvers.mode_score import (
    MODE_RESOLVE_CAP,
    ModeResidual,
    centred_data_score,
    has_stagnated,
    null_basis_angle,
    one_hot_blocks,
    penalized_mode_residual,
    row_abs_sums,
    row_set_quadratics,
    row_set_residual,
    row_sets,
    truncated_direction_ratio,
    weighted_column_centring,
)
from superglm.solvers.rank import decompose_gram

if TYPE_CHECKING:
    from superglm.group_matrix import DesignMatrix
    from superglm.solvers.centered_system import CenteredSystem
    from superglm.solvers.irls_direct._fit import _IRLSDirectFit
    from superglm.solvers.pirls import TerminationReason
    from superglm.solvers.rank import RankDecomposition

# the package's logger: its records keep the name they had when the solver was one module
logger = logging.getLogger(__package__)

# The spacing of the subnormal numbers, 2^-1074, the smallest positive
# float64.  Gradual underflow adds at most half of it to one operation
# (Higham 2002, section 2.1); half is not representable (2.0**-1075 rounds to
# 0), so the bounds below count the whole spacing per operation.
_SUBNORMAL_SPACING = 2.0**-1074


def _underflow_allowance(rows: int) -> float:
    """The absolute error gradual underflow can add to a sum over ``rows`` rows and its two companions."""
    return (rows + 2) * _SUBNORMAL_SPACING


# The largest a coordinate's penalty terms may grow to in the certificate's
# units, short of float64's 2^1024 by enough for the sums that use them.
_PENALTY_HEADROOM_EXPONENT = 1000


def _even_exponent(value: float) -> int:
    """The even ``e`` with ``value * 2^-e`` in ``[1/4, 1)``, for a positive finite ``value``."""
    exponent = math.frexp(value)[1]
    return exponent + (exponent % 2)


def _column_shift(penalty_size: NDArray, weight_exponent: int) -> NDArray:
    """Per coordinate, the even shift that keeps its penalty below ``2^1000`` in the weights' units.

    ``penalty_size`` in the penalty's own units; the shift is 0 wherever the
    penalty, divided by ``2^weight_exponent``, already fits.
    """
    size = np.asarray(penalty_size, dtype=np.float64)
    exponents = np.where(size > 0.0, np.frexp(size)[1], 0)
    excess = np.maximum(exponents - weight_exponent - _PENALTY_HEADROOM_EXPONENT, 0)
    return (excess + excess % 2).astype(np.int64)


def _wall_identified(committed: _IRLSState, retained: _IRLSState, weights: NDArray) -> bool:
    """Whether the wall ``eta = 0`` may be active at the maximum the iteration approaches.

    Facchinei, Fischer & Kanzow's estimate (1998, SIAM J. Optim. 9(1),
    Theorem 2.3): a row is taken as active when ``eta_i >= -rho^(1/2)``,
    ``rho`` the step's largest move in ``eta``.  It is exact only within a
    neighbourhood that shrinks with the smallest inactive slack, so it also
    names stops whose maximum is interior just inside the wall (Curtis,
    Robinson & Zebiane 2025, arXiv 2509.00888, Theorem 4.3).  It decides only
    whether the stop's verdict is computed (``_relaxed_wall_rows``).
    """
    positive = weights > 0.0
    eta = retained.eta_unclipped[positive]
    step = eta - committed.eta_unclipped[positive]
    largest_move = float(np.max(np.abs(step), initial=0.0))
    return bool(-float(np.max(eta, initial=-math.inf)) <= math.sqrt(largest_move))


@dataclass(frozen=True, slots=True)
class _WallVerdict:
    """The relaxed problem's certified verdict (``_relaxed_wall_rows``).

    ``rows`` is 0 for an interior maximum, where ``point`` is the certified
    Newton point ``(beta, intercept)`` bounding the fit's mode.  On the wall,
    ``rows`` counts rows whose certified bound reaches the predictor cap at
    the relaxed maximum (with ``point`` at that relaxed maximum) or, under
    ``recession``, event rows rising along a direction of unbounded increase
    (with ``point`` set to ``None``).  ``candidates`` are those event rows,
    seeding ``_constrained_maximum``.
    """

    rows: int
    recession: bool = False
    candidates: NDArray = field(default_factory=lambda: np.zeros(0, dtype=np.intp))
    point: tuple[NDArray, float] | None = None


# Iterations the wall's screen must name in a row before the verdict is read
# away from a stop: a fit creeping beside the wall ends there, on the boundary,
# instead of at the cap, while a transient early move names it once or twice.
_CREEP_ITERATIONS = 3

# The certificate is attempted from a Newton decrement this small: the bound
# holds at any decrement, but its cost (one pass of p products over the rows)
# buys a decision only near the maximum.
_CERTIFICATE_DECREMENT = 0.25


def _log1mexp(eta: NDArray) -> NDArray:
    """``log(1 - e^eta)`` for ``eta < 0`` (Maechler 2012), each branch where it is accurate."""
    near = eta > -math.log(2.0)
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        return np.where(near, np.log(-np.expm1(eta)), np.log1p(-np.exp(eta)))


def _relaxed_leverages(
    dm: DesignMatrix, system: CenteredSystem, rank: RankDecomposition, rows: NDArray
) -> NDArray:
    """Each of ``rows``' ``a_i' H^-1 a_i``: the squared dual local norm of its predictor's gradient.

    In the centred coordinates ``eta = alpha + x~' beta`` the relaxed Hessian
    is ``diag(sum W, X~' W X~ + S)``, so the form is ``1 / sum W + x~' (X~' W
    X~ + S)^-1 x~``.  A design of lookups and dense columns reads the slopes'
    part back from its term-pair tables, each table centred before its
    product (``_lookup_tables.table_leverages``, within ``gamma_K`` of the
    row's magnitudes, ``K = 3p + S + 2``); any other design sums it over a
    square root of the slope inverse, p products with the design.  A row
    outside ``rows`` holds ``1 / sum W`` alone.
    """
    inverse = rank.pseudo_inverse()
    plan = lookup_plan(dm)
    if plan is not None:
        centre_hi, centre_lo = system.centre_pair()
        slopes = table_leverages(plan, inverse, centre_hi, centre_lo, rows, centred=True)
        return 1.0 / system.sum_w + slopes
    values, vectors = np.linalg.eigh(inverse)
    roots = vectors * np.sqrt(np.maximum(values, 0.0))
    squares = np.full(dm.n, 1.0 / system.sum_w)
    for column in roots.T:
        if np.any(column):
            product = dm.matvec(column) - float(system.mean_x @ column)
            squares += product * product
    return squares


def _newton_point_error(eta: NDArray, leverage: NDArray, decrement: float) -> float | None:
    """A bound on the relaxed maximum's local-norm distance from the Newton point, or ``None``.

    From the Hessian's stability on the local ball ``||y - x||_x <= 4 lambda``
    (Karimireddy, Stich & Jaggi 2018, arXiv 1806.00413, Assumption B), since
    the barrier rows' ``-w log(1 - e^eta)`` is not self-concordant: its
    third derivative over the 3/2 power of its second, ``2 cosh(eta/2) /
    sqrt(w)``, and over its second, ``coth(-eta/2)``, are unbounded (Sun &
    Tran-Dinh 2019, Math. Program. 178, Definition 1, neither nu = 2 nor 3),
    so Nesterov's ``lambda / (1 - lambda)`` does not apply.  ``eta`` and
    ``leverage`` are the barrier rows'; ``None`` when the Hessian may fall
    below half its value on the ball, or a row's reach meets the wall.
    """
    # On the ball row i's eta moves at most r s_i (s_i^2 its leverage), and
    # the second derivative e^t / (1 - e^t)^2 increases in t, so c H <= H(y)
    # <= C H there, c and C its least and largest ratio over the reach (the
    # penalty's and the event rows' zero curvature have ratio 1).
    reach = 4.0 * decrement * np.sqrt(leverage)
    if np.any(eta + reach >= 0.0):
        return None
    # The ratios are read as logarithms: a deep row's reach can carry e^log C
    # past float64's range while the bound, which reads only 1/c and 1/C, is
    # finite.
    base = eta - 2.0 * _log1mexp(eta)
    with np.errstate(over="ignore"):
        log_least = min(float(np.min((eta - reach) - 2.0 * _log1mexp(eta - reach) - base)), 0.0)
        log_largest = max(float(np.max((eta + reach) - 2.0 * _log1mexp(eta + reach) - base)), 0.0)
    # With c > 1/2 the concave objective's maximiser over the compact ball,
    # inside the domain, lies within 2 lambda / c < r of x (Taylor's theorem),
    # so it is stationary there: the global maximum, unique because the
    # Hessian's null space does not depend on the point (Polyak 2016, arXiv
    # 1605.07897, Theorem 22's argument, on the ball).  With G the Hessian's
    # mean on the segment to it, x* - x_N = (H^-1 - G^-1) g, so ||x* -
    # x_N||_x <= max(1/c - 1, 1 - 1/C) lambda, which falls as lambda^2.
    if not log_least > -math.log(2.0):
        return None
    return max(math.expm1(-log_least), -math.expm1(-log_largest)) * decrement


def _certificate_may_hold(eta: NDArray, eta_step: NDArray, decrement: float) -> bool:
    """Whether ``_newton_point_error`` can bound the barrier rows, read off the Newton step alone.

    Each row's leverage root is at least its step over the decrement,
    ``|a_i' d| <= ||a_i||_{H^-1} ||d||_H = s_i lambda`` (Cauchy-Schwarz in
    ``H``'s norm), so its reach ``4 lambda s_i`` is at least ``4 |eta_step_i|``.
    The bound fails on any larger reach where it fails on a smaller one, so
    where it fails on these, it fails on the leverages, whose pass over the
    rows is then not made.
    """
    if decrement == 0.0:
        return True
    return _newton_point_error(eta, (eta_step / decrement) ** 2, decrement) is not None


def _change_stop_misses_a_set(fit: _IRLSDirectFit) -> bool:
    """Whether a stop on the objective's change left a set of rows the model moves alone short of its maximum.

    The change stop holds the penalized deviance's change within ``tol`` of ``|D| + m`` (``m`` the
    response mass), so a set carrying a share ``s`` is held only to about ``tol / s`` of its own
    deviance (Dennis & Schnabel 1983, sections 7.1-7.2). Each set ``R`` an unpenalized one-hot block
    moves alone (each level, and the reference rows) meets Gill, Murray & Wright's (1981, chapter 8)
    change and gradient tests in its own scale: ``g_R^2 / F_R`` within ``tol``, and ``2 |g_R|``
    within ``tol^(1/3)``, of ``D_R + m_R``, the second blind to a Fisher weight that overstates an
    event row's curvature near ``mu = 1``. A set of subnormal response mass is unresolved; sets
    without both an event and a non-event, and penalized sets, are not read. A set short, or
    unresolved, sends the stop to the certificate.
    """
    if fit.convergence != "deviance":  # the stop did not read the objective's change
        return False
    blocks = one_hot_blocks(fit.dm)
    if not blocks:
        return False
    _penalty_curvature = fit._penalty_curvature
    if not _penalty_curvature:
        _penalty_curvature.append(fit.penalty_curvature())
    free_columns = np.asarray(_penalty_curvature[0]) == 0.0
    retained, y, weights, tol = fit.retained, fit.y, fit.weights, fit.tol
    gradient_tol = tol ** (1.0 / 3.0)
    score, fisher = mean_space_score_rows(y, weights, retained.eta_unclipped)
    mass = weights * y
    deviance = None
    positive = weights > 0.0

    def within(g: NDArray, f: NDArray, scale: NDArray) -> NDArray:
        # both tests, in the set's own scale
        return ((g / f) * (g / scale) <= tol) & (2.0 * np.abs(g) <= gradient_tol * scale)

    for start, matrix in blocks:
        levels, codes = matrix.n_levels, matrix.codes
        # the block's levels, then its reference rows (the intercept less its columns)
        free = free_columns[start : start + levels]
        free = np.append(free, np.all(free))
        if not np.any(free):
            continue
        g, f, m = (
            np.bincount(codes, weights=values, minlength=levels + 1)
            for values in (score, fisher, mass)
        )
        # a set of subnormal response mass has a score float64 cannot resolve
        unresolved = (m > 0.0) & (m < _TINY)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
            # D_R >= 0, so a set within both tests of its response mass alone passes
            short = free & (unresolved | ~within(g, f, m))
        if not np.any(short):
            continue
        if deviance is None:
            with np.errstate(under="ignore", over="ignore", invalid="ignore"):
                deviance = weights * fit.family.deviance_unit(y, retained.mu)
        d = np.bincount(codes, weights=deviance, minlength=levels + 1)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
            short &= unresolved | ~within(g, f, d + m)
        if not np.any(short):
            continue
        events, non_events = (
            np.bincount(codes, weights=(positive & side).astype(np.float64), minlength=levels + 1)
            for side in (y > 0.0, y < 1.0)
        )
        if np.any(short & (events > 0.0) & (non_events > 0.0)):
            return True
    return False


def _recession_rows(
    fit: _IRLSDirectFit,
    system: CenteredSystem,
    rank: RankDecomposition,
    event: NDArray,
    barrier: NDArray,
) -> NDArray | None:
    """The event rows rising along a certified direction of unbounded increase, or ``None``.

    Along ``d`` with ``S d = 0`` and no barrier row rising, the objective
    gains ``sum_e w_e x~_e'd`` per unit, for ever: a direction of recession
    (Rockafellar 1970, Convex Analysis, section 8).  A truncated direction
    of the relaxed Hessian with ``|S| |d| = 0``, no barrier row's ``x~'d``
    of the gain's sign and a gain clear of its summation's rounding raises
    the objective without bound: no relaxed maximum exists, so no maximum
    strictly inside the wall does.  Only exact zeros certify, as on a
    categorical level whose rows are all events.
    """
    weights = fit.weights
    for direction in rank.null_basis().T:
        if np.any(fit.penalty_matvec(direction, magnitude=True)):
            continue
        change = fit.dm.matvec(direction) - float(system.mean_x @ direction)
        gain = float(weights[event] @ change[event])
        size = float(weights[event] @ np.abs(change[event]))
        if not abs(gain) > _gamma(int(np.count_nonzero(event)) + 1) * size:
            continue
        rises = math.copysign(1.0, gain) * change
        if not np.any(rises[barrier] > 0.0):
            return np.flatnonzero(event & (rises > 0.0))
    return None


def _truncation_is_aliasing(
    fit: _IRLSDirectFit, system: CenteredSystem, rank: RankDecomposition, positive: NDArray
) -> bool:
    """Whether every direction the relaxed Hessian truncates moves no positive-weight row.

    Along such a direction no row's ``eta`` moves, so the relaxed problem is
    the same on the subspace the Hessian identifies: its Newton step and
    leverages read a generalized inverse ``G``, and a row's ``a_i' G a_i`` is
    the same for every one once ``a_i`` lies in the Hessian's range.  A
    computed basis direction ``d`` moves row ``i`` within ``4 l1_i (angle
    ||d||_2 + gamma_{p+2} max |d|)`` of the true one, ``l1_i`` the row's
    centred l1 sum, as ``mode_score.truncated_direction_ratio`` reads
    aliasing; where that error reaches ``max |d|``, the most a row can move per
    unit of ``l1_i``, no movement is told from it and the answer is no.
    """
    angle = null_basis_angle(rank, fit.n)
    reach = row_abs_sums(fit.dm)[positive] + float(np.sum(np.abs(system.mean_x)))
    for direction in rank.null_basis().T:
        peak = float(np.max(np.abs(direction), initial=0.0))
        error = 4.0 * (angle * float(np.linalg.norm(direction)) + _gamma(fit.p + 2) * peak)
        if not error < peak:
            return False
        moved = fit.dm.matvec(direction)[positive] - float(system.mean_x @ direction)
        if np.any(np.abs(moved) > reach * error):
            return False
    return True


def _relaxed_rows(fit: _IRLSDirectFit) -> tuple[NDArray, NDArray, NDArray]:
    """``(positive, event, barrier)``: the positive-weight rows, its events and the rest.

    A boundary maximum's capped rows are events (Petersen & Deddens 2010,
    Comm. Stat. Theory Methods 39(5), Theorem 2.1); the rest keep their barrier.
    """
    positive = fit.weights > 0.0
    event = positive & (np.asarray(fit.y, dtype=np.float64) >= 1.0)
    return positive, event, positive & ~event


def _relaxed_merit(fit: _IRLSDirectFit, beta: NDArray, eta: NDArray) -> tuple[float, float]:
    """The relaxed penalized log-likelihood and its rounding.

    The rounding is the rows' sizes and the penalty's within 64 eps, as in
    ``line_search``; on ``eta <= 0`` the value is the model's own.
    """
    rows = mean_space_log_likelihood_rows(fit.y, fit.weights, eta)
    penalty_part = 0.5 * float(beta @ fit.penalty_matvec(beta))
    size = float(np.sum(np.abs(rows))) + abs(penalty_part)
    return float(np.sum(rows)) - penalty_part, 64.0 * _EPS_FLOAT * size


def _relaxed_newton_rows(
    fit: _IRLSDirectFit, eta: NDArray, event: NDArray
) -> tuple[NDArray, NDArray] | None:
    """Return ``mean_space_newton_rows`` for the relaxed problem at ``eta``."""
    # an event row's score w and zero curvature hold at every eta: read them inside the space
    return mean_space_newton_rows(fit.y, fit.weights, np.where(event, np.minimum(eta, -1.0), eta))


def _relaxed_system(
    fit: _IRLSDirectFit, eta: NDArray, event: NDArray
) -> tuple[NDArray, CenteredSystem, NDArray] | None:
    """The relaxed score, its centred Newton system and the score's ``X~' u`` at ``eta``.

    ``None`` where ``mean_space_newton_rows`` has no rows.
    """
    newton = _relaxed_newton_rows(fit, eta, event)
    if newton is None:
        return None
    W, score = newton
    system, data_score = _IRLSDirectMeanSpaceOverlay.centred_rhs(
        build_centered_system(dm=fit.dm, W=W, z_off=eta - fit.offset, penalty=np.asarray(fit.S)),
        score,
        fit.dm,
    )
    return score, system, data_score


def _relaxed_line_search(
    fit: _IRLSDirectFit,
    beta: NDArray,
    eta: NDArray,
    beta_step: NDArray,
    eta_step: NDArray,
    barrier: NDArray,
    slope: float,
    value: float,
    rounding: float,
) -> tuple[float, NDArray, NDArray, float, float] | None:
    """Halve the step until every barrier row stays inside and the merit rises (Armijo).

    ``slope`` is the merit's derivative along the step; the rise is judged
    within both states' rounding, as the overlay's line search is.  Returns
    ``(length, beta, eta, value, rounding)`` at the accepted trial, or ``None``.
    """
    length = 1.0
    for _ in range(fit.max_halving):
        trial_eta = eta + length * eta_step
        if not np.any(trial_eta[barrier] >= 0.0):
            trial_beta = beta + length * beta_step
            trial_value, trial_rounding = _relaxed_merit(fit, trial_beta, trial_eta)
            if trial_value >= value + 1e-4 * length * slope - rounding - trial_rounding:
                return length, trial_beta, trial_eta, trial_value, trial_rounding
        length *= 0.5
    return None


def _relaxed_wall_rows(fit: _IRLSDirectFit, state: _IRLSState) -> _WallVerdict | None:
    """The relaxed problem's certified verdict on the wall, or ``None`` undecided.

    Without ``eta <= 0`` on the event rows, whose log-likelihood ``w eta`` is
    linear, the objective is concave on the barrier rows' domain, and there is
    a maximiser strictly inside the wall exactly when there is a strictly
    feasible relaxed maximiser.  Newton's method on the observed information
    finds the relaxed maximum, and a verdict is read only once certified: a
    unique maximum with every row's bound below the cap or one at or past it
    (``_newton_point_error``), or a direction of unbounded increase
    (``_recession_rows``).  ``None`` for a constrained fit, a failed line search, a bound
    straddling the cap at rounding, the iteration budget or a truncated structured factor.
    """
    # The lemma decides only whether an interior maximiser exists: with no
    # relaxed maximum, or many along truncated directions that move rows, it
    # names no active rows, so those yield a verdict only along a certified
    # direction of increase.  Truncated directions that move no row (exact
    # aliases) leave every maximiser's rows where they are, and the verdict is
    # read on the subspace the Hessian identifies.
    if fit.qp is not None:
        return None
    dm = fit.dm
    positive, event, barrier = _relaxed_rows(fit)
    if not np.any(barrier):
        # the intercept raises every row's linear likelihood without bound
        return _WallVerdict(int(np.count_nonzero(event)), True, np.flatnonzero(event))
    beta, intercept = np.array(state.beta, dtype=np.float64), float(state.intercept)
    eta = np.array(state.eta_unclipped, dtype=np.float64)
    value, rounding = _relaxed_merit(fit, beta, eta)
    for _ in range(fit.max_iter):
        fit.recorder.count("irls_wall_verdict_steps")
        if fit.S is None:
            newton = _relaxed_newton_rows(fit, eta, event)
            step = None if newton is None else fit.step.newton_step(fit, *newton, beta)
            if newton is None or step is None:
                return None
            score, (beta_step, intercept_step, leverages) = newton[1], step
        else:
            relaxed = _relaxed_system(fit, eta, event)
            if relaxed is None:
                return None
            score, system, data_score = relaxed
            rank = decompose_gram(system.hessian)
            if rank.rank_truncated and not _truncation_is_aliasing(fit, system, rank, positive):
                rising = _recession_rows(fit, system, rank, event, barrier)
                return None if rising is None else _WallVerdict(rising.size, True, rising)
            beta_step = rank.solve(data_score - fit.penalty_matvec(beta))
            intercept_step = system.mean_z - float(system.mean_x @ (beta + beta_step)) - intercept
            leverages = partial(_relaxed_leverages, dm, system, rank)
        eta_step = intercept_step + dm.matvec(beta_step)
        # the squared Newton decrement, within the objective's rounding of zero at the maximum
        ascent = float(score @ eta_step) - float(fit.penalty_matvec(beta) @ beta_step)
        if not ascent >= -rounding:
            return None
        decrement = math.sqrt(max(ascent, 0.0))
        if decrement <= _CERTIFICATE_DECREMENT and _certificate_may_hold(
            eta[barrier], eta_step[barrier], decrement
        ):
            fit.recorder.count("irls_wall_certificates")
            leverage = leverages(positive)
            error = _newton_point_error(eta[barrier], leverage[barrier], decrement)
            if error is not None:
                spread = np.sqrt(leverage[positive]) * error
                upper = (eta + eta_step)[positive] + spread
                if float(np.max(upper)) < _BINOMIAL_LOG_CAP_ETA:
                    return _WallVerdict(0, point=(beta + beta_step, intercept + intercept_step))
                if float(np.max((eta + eta_step)[positive] - spread)) >= _BINOMIAL_LOG_CAP_ETA:
                    reached = np.zeros_like(positive)
                    reached[positive] = upper >= _BINOMIAL_LOG_CAP_ETA
                    return _WallVerdict(
                        int(np.count_nonzero(reached)),
                        False,
                        np.flatnonzero(reached & event),
                        (beta + beta_step, intercept + intercept_step),
                    )
        if ascent <= rounding:
            # at the maximum within its rounding, and the bound still straddles the cap
            return None
        searched = _relaxed_line_search(
            fit, beta, eta, beta_step, eta_step, barrier, ascent, value, rounding
        )
        if searched is None:
            return None
        length, beta, eta, value, rounding = searched
        intercept += length * intercept_step
    return None


def _slope_jacobi(
    zeta: float, shift: NDArray, diagonal: NDArray, curvature: NDArray, penalty_score: NDArray
) -> NDArray:
    """Each slope's scale in the certificate's units, as the relative score's denominator.

    ``zeta sqrt(D_jj + S_jj) + |S beta|_j`` with the column shifts applied
    (``_IRLSDirectMeanSpaceOverlay.certify``); any positive diagonal scales a
    non-negative least-squares fit validly, and keeping it within eps of its
    largest entry keeps the scaled rows finite.
    """
    jacobi = np.ldexp(np.full(shift.shape, zeta), -(shift // 2)) * np.sqrt(
        np.ldexp(np.maximum(diagonal, 0.0), -shift) + np.maximum(curvature, 0.0)
    )
    jacobi = jacobi + np.abs(penalty_score)
    return np.maximum(jacobi, _EPS_FLOAT * max(float(np.max(jacobi, initial=0.0)), 1.0))


def _held_score(
    dm: DesignMatrix,
    score: NDArray,
    held: NDArray,
    mean_x: NDArray,
    shift: NDArray,
    penalty_score: NDArray,
    jacobi: NDArray,
) -> NDArray | None:
    """``score`` with each held row's wall multiplier taken off it, or ``None``.

    ``held`` are event rows on the wall's bound (``_constrained_maximum``).
    That maximum's stationarity, ``g = sum_k m_k (1, x~_k)`` with ``m >= 0``,
    is the penalized score with each held row's score lowered by ``m_k``, so
    ``certify`` judging that score, per coefficient and per set of rows a
    level moves (``row_set_residual``), is its KKT test: no heavy block's
    rounding hides a light one's score.  ``m`` is the non-negative least
    squares fit of ``(sum s, X~'s - S beta)`` on the normals ``(1, x~_k)``,
    each coordinate over its ``jacobi`` entry; ``None`` where that fit is not
    finite or ends at its own limit.
    """
    from scipy.optimize import nnls

    slopes = np.ldexp(dm.row_subset(held).toarray() - mean_x, -shift[None, :])
    normals = np.column_stack((np.ones(held.size), slopes))
    gradient = np.concatenate(
        (
            [float(np.sum(score))],
            np.ldexp(centred_data_score(dm, score, mean_x), -shift) - penalty_score,
        )
    )
    if not (np.all(np.isfinite(normals)) and np.all(np.isfinite(gradient))):
        return None
    try:
        multipliers = nnls(normals.T / jacobi[:, None], gradient / jacobi)[0]
    except RuntimeError:
        return None
    lowered = np.array(score, dtype=np.float64)
    lowered[held] -= multipliers
    return lowered


def _constrained_maximum(
    fit: _IRLSDirectFit,
    state: _IRLSState,
    candidates: NDArray,
    stationary: Callable[[NDArray, float, NDArray, NDArray], bool],
) -> tuple[NDArray, float] | None:
    """The penalized maximum with every event row held at or below the cap band's middle.

    Sequential quadratic programming on the relaxed objective (Nocedal &
    Wright 2006, chapter 18) from ``state``, inside the space, each step's
    QP solved by ``constrained_qp.solve_constrained_qp`` with the working
    event rows' bounds, starting from ``candidates``.  ``stationary(beta,
    intercept, eta, held)`` is the KKT test of a state whose event rows
    ``held`` sit on their bound.  Returns ``(beta, intercept)``, or ``None``
    when the QP solver refuses (a direction only the bounds bound, as along
    a recession direction), a line search fails or the budget ends.
    """
    # An event row the step would carry past its bound joins the working set
    # before the step is taken; the bounds are linear, so every point of the
    # step keeps them, and the line search keeps the barrier rows inside and
    # raises the objective.  A full step whose model increase is within the
    # objective's rounding ends the iteration once the state it reaches
    # passes ``stationary`` on its own score, with the QP's active rows as
    # the held ones: the model increase is one sum over every row, which a
    # heavy block's rounding can fill while a light block's score is still
    # far from zero.  The bound is the cap band's middle, so a row held there
    # is on the boundary (``mean_space_boundary_rows``) whatever its rounding.
    if fit.S is None:  # A structured fit forms no dense Hessian for the inner QP.
        return None
    from superglm.solvers.constrained_qp import solve_constrained_qp

    dm = fit.dm
    _, event, barrier = _relaxed_rows(fit)
    bound = 0.5 * _BINOMIAL_LOG_CAP_ETA
    working = np.zeros_like(event)
    working[candidates] = True
    beta, intercept = np.array(state.beta, dtype=np.float64), float(state.intercept)
    eta = np.array(state.eta_unclipped, dtype=np.float64)
    value, rounding = _relaxed_merit(fit, beta, eta)
    for _ in range(fit.max_iter):
        relaxed = _relaxed_system(fit, eta, event)
        if relaxed is None:
            return None
        score, system, data_score = relaxed
        fit.recorder.count("irls_wall_active_set_steps")
        # the Newton model in the centred coordinates (alpha, beta)
        hessian = np.zeros((fit.p + 1, fit.p + 1))
        hessian[0, 0] = system.sum_w
        hessian[1:, 1:] = system.hessian
        gradient = np.concatenate(([float(np.sum(score))], data_score - fit.penalty_matvec(beta)))
        while True:
            rows = np.flatnonzero(working)
            slopes = dm.row_subset(rows).toarray() - system.mean_x
            try:
                solved = solve_constrained_qp(
                    hessian,
                    gradient,
                    -np.column_stack((np.ones(rows.size), slopes)),
                    eta[rows] - bound,
                    _dual_method=False,
                )
            except ValueError:
                return None
            if not solved.converged:
                return None
            step = solved.beta
            eta_step = step[0] + dm.matvec(step[1:]) - float(system.mean_x @ step[1:])
            broken = event & ~working & (eta + eta_step > bound)
            if not np.any(broken):
                break
            working |= broken
        slope = float(gradient @ step)
        increase = slope - 0.5 * float(step @ hessian @ step)
        searched = _relaxed_line_search(
            fit, beta, eta, step[1:], eta_step, barrier, slope, value, rounding
        )
        if searched is None:
            return None
        length, beta, eta, value, rounding = searched
        intercept += length * (step[0] - float(system.mean_x @ step[1:]))
        if (
            length == 1.0
            and increase <= rounding
            and stationary(beta, intercept, eta, rows[solved.active_set])
        ):
            return beta, intercept
    return None


class _IRLSDirectMeanSpaceOverlay:
    """Binomial/log mean-space overlay: observed Newton steps and true-score certificate.

    The fit holds one (``mean_space``) when its family and link can leave
    their mean space (``irls_state.mean_space_violation``), else ``None``, and
    every consult is a test of that.  It keeps no reference to the fit, whose
    state each method is handed.

    **The Newton half** acts on the dense, QP and structured steps once the
    certificate engages it (``engaged``); it is available (``available``)
    off the QR route, whose least squares cannot carry a zero-curvature row's
    score, and the fREML performance iteration.  Its parts:

    - ``newton_rows``: the working rows (L02) on the observed information;
    - ``centred_rhs``: the score in the centred right-hand side, and its
      centred data part, which the dense step's increment reads (the dense and
      QP steps, L06 and L07); the structured step puts the score in its block
      right-hand side and its truncated increment itself, from the fit's
      ``newton_score``;
    - ``newton_iterate``: the dense step's increment form (L06);
    - ``line_search``: the shared line search's first halving and a lowered
      start's budget, on every binomial/log fit, and under Newton steps the
      merit on the model's own deviance (L12, L14).

    **The certificate half** acts on every route, through the step's
    ``certificate_inputs``: ``judge`` (L17) inside the stop rule, ``certify``
    (the true-score certificate it reads), and ``final`` (F04, the boundary
    verdict), whose numbers the fit publishes.
    """

    __slots__ = (
        "available wall_checked published adopts_maximum wall judged screened tried engaged"
        " start_lowered"
        " repair_lowered"
        " _committed_rows _true_ratios true_stop"
        " true_confirmed true_stop_ratio last_true_residual _judged_truncated"
        " _last_truncated _row_set_curvature boundary_rows published_truncated"
        " truncated_boundary boundary_unresolved"
    ).split()

    def __init__(
        self,
        *,
        available: bool,
        start_lowered: bool,
        wall_checked: bool,
        published: bool,
        adopts_maximum: bool,
    ) -> None:
        self.available = available
        # Whether a stop the wall may hold gets its verdict (``_relaxed_wall_rows``):
        # on every fit that reports its own stop, not the fREML one-step update,
        # whose stop says only that the working model settled.
        self.wall_checked = wall_checked
        # whether a model publishes this fit's state (``_IRLSDirectFit._published``)
        self.published = published
        # Whether a wall verdict carries the state to the constrained maximum
        # (``_adopt_constrained_maximum``): wherever a caller reads the state.
        # A solve whose search discards its state on the wall ends at its
        # verdict (``_IRLSDirectFit._wall_state_discarded``).
        self.adopts_maximum = adopts_maximum
        # the relaxed problem's verdict once it certified the maximum on the
        # wall (``_relaxed_wall_rows``), else ``None``; ``judged`` once it
        # certified either verdict, which is the fit's problem's and stands
        self.wall: _WallVerdict | None = None
        self.judged = False
        # consecutive iterations the wall's screen named (``_wall_identified``),
        # and whether the verdict was tried before a stop
        self.screened = 0
        self.tried = False
        # Whether the default start was lowered into the mean space
        # (``_IRLSDirectFit._setup_design``): its line search may halve past
        # the ordinary budget, and its stop is certified.
        self.start_lowered = start_lowered
        # Whether the shape repair lowered a QP proposal into the mean space
        # (``_IRLSDirectTrialSearch``): the state is no QP solution, so every
        # later stop is certified as a lowered start's is.
        self.repair_lowered = False
        # Newton steps on the observed information once the certificate refused
        # a stop near the mode or its refused score stalled (``judge``)
        self.engaged = False
        # the committed state's log-likelihood rows under Newton steps, which
        # the line search's merit reads
        self._committed_rows: NDArray | None = None
        # the certificate ratio at every stop it refused, for the stagnation stop
        self._true_ratios: list[float] = []
        # Whether the certificate decided the last iteration under Newton steps,
        # its ratio there, and its last residual: the diagnostics then publish
        # that rule's numbers, and ``PIRLSResult.mean_space_true_mode`` tells a
        # criterion read at the state that it is the model's own mode.
        self.true_stop = False
        self.true_confirmed = False
        self.true_stop_ratio = math.inf
        self.last_true_residual: ModeResidual | None = None
        # The latest certificate's judgement of the truncated directions
        # (``truncated_direction_ratio``) with the state it judged (its eta),
        # and the latest judgement that found any.  Only a judgement of the
        # returned state decides the fit's verdict; an earlier one is
        # published as history (``final``).
        self._judged_truncated: tuple = (None, ())
        self._last_truncated: tuple = (None, ())
        # d'Sd along each one-hot reference and joint-cell direction
        # (``mode_score.row_set_quadratics``): one penalty product each, formed
        # once per fit on first use (S and the design are fixed within a fit)
        self._row_set_curvature: NDArray | None = None
        # what ``final`` decides, which the fit publishes
        self.boundary_rows = 0
        self.published_truncated: tuple = ()
        self.truncated_boundary = False
        # the boundary verdict is the returned state's judgement, not rows it holds
        self.boundary_unresolved = False

    # ── the Newton half ──────────────────────────────────────────────

    def newton_rows(
        self, fit: _IRLSDirectFit, committed: _IRLSState
    ) -> tuple[NDArray, NDArray, NDArray] | None:
        """L02 once engaged: ``(W, score, z)`` on the observed information, or ``None``.

        The observed curvature and the score of the unclipped eta, the step in
        score form.  ``z`` is then the predictor itself, so ``W (z - eta)`` adds
        nothing and the score enters on its own.  A state holding rows at the
        boundary keeps Fisher's rows (``None``).
        """
        family, link, y, weights = fit.family, fit.link, fit.y, fit.weights
        eta = committed.eta_unclipped
        if not self.engaged:
            # A lower-clipped event has a score near w*y but a flat clipped
            # deviance. Use its true likelihood, also past the eta guard.
            deep_event = (y > 0.0) & (fit.eta < math.log(_BINOMIAL_CLIP_MU_EPS))
            if not np.any((weights > 0.0) & (deep_event | (eta < fit.eta))):
                return None
            self.engaged = True
        self._committed_rows = None
        if mean_space_boundary_rows(family, link, eta, weights):
            return None
        newton_rows = mean_space_newton_rows(y, weights, eta)
        if newton_rows is None:
            return None
        W, newton_score = newton_rows
        z = np.array(eta, dtype=np.float64)
        self._committed_rows = mean_space_log_likelihood_rows(y, weights, eta)
        fit.recorder.count("irls_mean_space_newton_iters")
        return W, newton_score, z

    @staticmethod
    def centred_rhs(
        centered: CenteredSystem, newton_score: NDArray, dm: DesignMatrix
    ) -> tuple[CenteredSystem, NDArray]:
        """The centred system with the score in its right-hand side, and the score's ``X~' u``.

        The working mean of ``z_off`` is the centred intercept; the score moves
        it by ``sum(u) / sum(W)`` and the slopes' right-hand side by ``X~' u``,
        which the dense step's increment reads too (``newton_iterate``), so it
        is formed once.  ``replace`` keeps the system's arrays, so the factor
        certificate's cache, which tests them by identity, still hits.
        """
        data_score = centred_data_score(dm, newton_score, centered.mean_x)
        system = replace(
            centered,
            mean_z=centered.mean_z + float(np.sum(newton_score)) / centered.sum_w,
            rhs=centered.rhs + data_score,
        )
        return system, data_score

    @staticmethod
    def newton_iterate(
        fit: _IRLSDirectFit, rank: RankDecomposition, data_score: NDArray
    ) -> NDArray:
        """The dense step's Newton iterate: the committed coefficients plus the increment.

        ``data_score`` is the score's ``X~' u`` (``centred_rhs``).  The
        increment, not the iterate: a direction the factor truncates keeps the
        iterate's component instead of the minimum-norm reset of solving for it
        (Pes & Rodriguez 2021, eqs. 1.2-1.4).
        """
        return fit.committed.beta + rank.solve(data_score - fit.penalty_matvec(fit.committed.beta))

    def line_search(
        self,
        fit: _IRLSDirectFit,
        committed: _IRLSState,
        proposal: _IRLSState,
        newton_score: NDArray | None,
    ) -> tuple[
        Callable[[], int],
        Callable[[], int] | None,
        Callable[[_IRLSState, _IRLSState], float] | None,
        Callable[[_IRLSState, _IRLSState], float] | None,
    ]:
        """The shared line search's mean-space hooks for one iteration (L12, L14).

        ``(first_halving, lowered_budget, deviance_delta, merit_roundoff)``:

        - the first halving whose trial the mean-space test can accept
          (``irls_state.mean_space_first_halving``): the halvings above the
          boundary are refused without a deviance pass each;
        - a lowered start's budget (``irls_state._mean_space_halving_budget``),
          which can sit far inside the space with a proposal far outside it,
          past the ordinary budget; ``None`` otherwise;
        - under Newton steps, the merit's deviance change on the model's own
          deviance, which still sees the rows ``clip_mu`` holds (Fisher's is
          judged on the clipped one), and its rounding; ``None`` otherwise.
        """
        weights, family, link, max_halving = fit.weights, fit.family, fit.link, fit.max_halving

        def first_halving() -> int:
            return mean_space_first_halving(
                committed=committed,
                proposal=proposal,
                weights=weights,
                family=family,
                link=link,
            )

        lowered_budget = None
        if self.start_lowered:

            def lowered_budget() -> int:
                return _mean_space_halving_budget(
                    committed=committed,
                    proposal=proposal,
                    weights=weights,
                    family=family,
                    link=link,
                    default=max_halving,
                )

        if newton_score is None:
            return first_halving, lowered_budget, None, None
        y, newton_committed_rows = fit.y, self._committed_rows
        # the last trial's rows, read by both the decrease and its
        # round-off allowance: one log1mexp pass per trial
        _trial_rows: list = [None, None]

        def _newton_rows_at(state: _IRLSState) -> NDArray:
            if state is committed and newton_committed_rows is not None:
                return newton_committed_rows
            if _trial_rows[0] is not state:
                _trial_rows[0] = state
                _trial_rows[1] = mean_space_log_likelihood_rows(y, weights, state.eta_unclipped)
            return _trial_rows[1]

        def _newton_deviance_delta(candidate: _IRLSState, base: _IRLSState) -> float:
            # each row's change first, then numpy's pairwise sum
            return float(-2.0 * np.sum(_newton_rows_at(candidate) - _newton_rows_at(base)))

        def _newton_merit_roundoff(candidate: _IRLSState, base: _IRLSState) -> float:
            # The true deviance's own magnitudes: the rows' sizes (the
            # log1mexp and product roundings, and the pairwise sum's
            # gamma_{log2 n + 8}, are within 64 eps of them for any n
            # below 2^50), plus each state's penalty part.
            size = float(np.sum(np.abs(_newton_rows_at(candidate))))
            size += float(np.sum(np.abs(_newton_rows_at(base))))
            for state in (candidate, base):
                if state.penalized_deviance is not None:
                    size += abs(float(state.penalized_deviance) - float(state.deviance))
            return 64.0 * _EPS_FLOAT * 2.0 * size

        return first_halving, lowered_budget, _newton_deviance_delta, _newton_merit_roundoff

    # ── the certificate half ─────────────────────────────────────────

    def judge(self, fit: _IRLSDirectFit, stagnation_window: int, it: int) -> None:
        """L17: a stop the clip can fake is certified on the model's own score, after the stop rule.

        The stop rule runs it (``_IRLSDirectConvergence.judge``) after its
        criterion and the step-rejected veto, and before the inner QP's KKT
        veto, which may still veto the stop; its refused stops
        stagnate over the rule's window.  It may refuse a stop, stop a fit
        under Newton steps, end one whose refused score stagnates, engage
        the Newton steps (``engaged``), and, at iteration ``it``, retain the
        constrained maximum on the wall (``_adopt_constrained_maximum``).
        """
        engaged = self.engaged
        _true_ratios, converged_this_iter = self._true_ratios, fit.converged_this_iter
        family, link, retained, weights = fit.family, fit.link, fit.retained, fit.weights
        score_stagnated = fit.score_stagnated
        # Once Newton steps are engaged the model's own certificate is the
        # stop, every iteration: the clipped rule a mode_score fit stops on
        # cannot pass at a mode it does not see (below).
        newton_stop = bool(engaged and np.isfinite(fit.dev) and not fit.step_rejected)
        # A state holding rows at the boundary is never published as converged
        # (``mean_space_boundary`` below), so its stop stands as on master.
        at_boundary = bool(
            (converged_this_iter or newton_stop)
            and mean_space_boundary_rows(family, link, retained.eta_unclipped, weights)
        )
        # rows clip_mu holds, at the step's base or where it landed
        clipped_rows = (
            mean_space_clipped_rows(family, link, fit.committed.eta_unclipped, weights)
            + mean_space_clipped_rows(family, link, retained.eta_unclipped, weights)
            if converged_this_iter and not at_boundary
            else 0
        )
        _true_confirmed = False
        # a change stop that holds a set of rows the model moves alone short
        # of its own maximum (``_change_stop_misses_a_set``), read only where
        # nothing below already sends the stop to the certificate
        missed_set = bool(
            converged_this_iter
            and not (
                newton_stop
                or at_boundary
                or clipped_rows
                or self.start_lowered
                or self.repair_lowered
            )
            and _change_stop_misses_a_set(fit)
        )
        if not at_boundary and (
            newton_stop
            or (
                converged_this_iter
                and (clipped_rows or self.start_lowered or self.repair_lowered or missed_set)
            )
        ):
            # On a row whose mean leaves clip_mu's band the clipped deviance
            # is flat and the step's score is not the binomial/log score, and
            # a lowered start can sit far below that band: a stop read off
            # the clipped objective, or off a step taken from it, is accepted
            # only where the model's own penalized score certifies it
            # (``certify``), as is one after a repair lowered the state into
            # the space, whose QP certificate is for its working quadratic
            # alone, and a change stop too light to read a set of rows the
            # model moves on its own.  A refused stop goes on.  Each refused
            # stop sits where the iteration's own rule passed, so a score that
            # has stopped contracting across them (``stagnation_window``) will
            # not reach the bar: the fit ends uncertified, as under
            # ``mode_score``.  Under Newton steps the certificate alone
            # decides, at every iteration, and its own ratios alone stagnate.
            true_ratio, true_resolved = self.certify(
                fit,
                retained.beta,
                retained.intercept,
                retained.eta_unclipped,
                fit.step.certificate_inputs(),
            )
            # the state is certified on the model's own score, Newton or not,
            # where the clip holds a row (or Newton decided): a criterion read
            # at it reads the model's own likelihood and curvature
            _true_confirmed = bool(true_ratio <= 1.0 and (newton_stop or clipped_rows))
            if newton_stop:
                converged_this_iter = bool(true_ratio <= 1.0)
                score_stagnated = False
                # this rule decided: its numbers are the ones published
                fit.convergence_label = "mean_space_mode_score"
                fit.convergence_value = fit.mode_bar * true_ratio
                fit.convergence_tolerance = fit.mode_bar
                self.true_stop_ratio = true_ratio
            if not true_ratio <= 1.0:
                converged_this_iter = False
                _true_ratios.append(true_ratio)
                score_stagnated = has_stagnated(_true_ratios, stagnation_window)
                if self.available and not engaged and (true_resolved or score_stagnated):
                    # Fisher scoring has carried the fit to where its own
                    # stop passes but the model's score does not: near the
                    # mode (resolved), or where scoring has stalled.  The
                    # iterations left take Newton steps on the observed
                    # information (``irls_state.mean_space_newton_rows``),
                    # which converge quadratically where scoring is linear;
                    # far from the mode Fisher's steps stay the safer ones
                    # (Green 1984, section 2.3 and its discussion).
                    engaged = True
                    _true_ratios.clear()
                    score_stagnated = False

        # Scoring creeps towards a maximum on the wall with full steps, and
        # the objective's change the stop rule reads fades on the way, so a
        # stop beside the wall, or an end where the score stalled there, is
        # given the verdict a tight fit reaches, once certified
        # (``_relaxed_wall_rows``), as is an iteration still creeping beside
        # it (``_CREEP_ITERATIONS``), once. An interior maximum, or no
        # certified verdict, leaves the stop as it is. A certified verdict is
        # the maximum's, so it stands for the rest of the fit. A maximum on
        # the wall is reported on the boundary (``final``), at the constrained
        # maximum (``_constrained_maximum``), where the fit ends, so whatever
        # reads the state, a search's next step too, reads that maximum. A
        # solve whose search discards its state on the wall ends at its
        # verdict without that solve (``adopts_maximum``). Where that solve
        # declines, a solve inside a search ends at once, and a fit a model
        # publishes goes on, as a tight fit does, until the cap holds a row
        # (``at_boundary``) or its budget ends.
        #
        # An interior verdict proves the fit's mode lies within a computed
        # distance of the relaxed Newton point (``_newton_point_error``), a
        # distance that falls as the decrement squared, where Fisher scoring
        # creeps on at its linear rate (Green 1984, section 2.3). A fit still
        # going, creeping or stalled, takes that point and finishes on Newton
        # steps on the observed information, whose certificate is its stop
        # (``engaged``); a fit that met its own stop keeps it.
        screened = bool(
            self.wall_checked
            and not self.judged
            and not at_boundary
            and _wall_identified(fit.committed, retained, weights)
        )
        self.screened = self.screened + 1 if screened else 0
        stop = bool(score_stagnated or (converged_this_iter and not newton_stop))
        if screened and (stop or (self.screened >= _CREEP_ITERATIONS and not self.tried)):
            self.tried = True
            verdict = _relaxed_wall_rows(fit, retained)
            self.judged = verdict is not None
            if verdict and verdict.rows:
                self.wall = verdict
                at_boundary = self.adopts_maximum and self._adopt_constrained_maximum(
                    fit, retained, verdict, it
                )
                score_stagnated = bool(score_stagnated or not self.published or at_boundary)
            elif verdict is not None and self.available and not converged_this_iter:
                assert verdict.point is not None
                self._adopt_newton_point(fit, retained, verdict.point, it)
                engaged = True
                _true_ratios.clear()
                score_stagnated = False
        if score_stagnated and self.available and not (engaged or at_boundary or self.wall):
            # Fisher scoring stalled at an interior state that no verdict placed on the wall;
            # switch the remaining iterations to mean-space Newton steps.
            engaged, score_stagnated = True, False
            _true_ratios.clear()
        if self.wall is not None and not at_boundary:
            converged_this_iter = False

        self.true_stop = bool(newton_stop and not at_boundary)
        fit.converged_this_iter, fit.score_stagnated = converged_this_iter, score_stagnated
        self.true_confirmed, self.engaged = _true_confirmed, engaged

    @staticmethod
    def _retain(fit: _IRLSDirectFit, state: _IRLSState) -> None:
        """Write ``state`` as the fit's retained state, as the line search writes one (``_search.retain_trial``)."""
        fit.eta_unclipped, fit.eta, fit.mu = state.eta_unclipped, state.eta, state.mu
        fit.beta, fit.intercept, fit.dev = state.beta.copy(), state.intercept, state.deviance
        fit.retained = state

    def _adopt_newton_point(
        self, fit: _IRLSDirectFit, retained: _IRLSState, point: tuple[NDArray, float], it: int
    ) -> None:
        """Retain an interior verdict's Newton point where it does not worsen the penalized deviance.

        The certificate puts every row of it below the cap; the comparison
        keeps the iteration's merit monotone where rounding alone separates
        the two states.
        """
        state = fit.evaluate_state(
            point[0], point[1], phase="mean_space_newton_point", iteration=it
        )
        if _state_merit(state) <= _state_merit(retained):
            self._retain(fit, state)
            fit.recorder.count("irls_wall_newton_points")

    def _adopt_constrained_maximum(
        self, fit: _IRLSDirectFit, retained: _IRLSState, verdict: _WallVerdict, it: int
    ) -> bool:
        """Retain the constrained maximum (``_constrained_maximum``) if it holds a row on the wall.

        Its KKT test is this overlay's mode certificate with the held rows'
        multipliers (``certify``).  The state is written as the line search
        writes a retained one (``_search.retain_trial``); the published fit's
        finaliser reads its rows afresh.  Returns whether it was retained.
        """

        def stationary(beta: NDArray, intercept: float, eta: NDArray, held: NDArray) -> bool:
            return self.certify(fit, beta, intercept, eta, (None, None), held)[0] <= 1.0

        solved = _constrained_maximum(fit, retained, verdict.candidates, stationary)
        if solved is None:
            return False
        state = fit.evaluate_state(
            solved[0], solved[1], phase="mean_space_constrained_maximum", iteration=it
        )
        if not (
            mean_space_boundary_rows(fit.family, fit.link, state.eta_unclipped, fit.weights)
            and _state_merit(state) <= _state_merit(retained)
        ):
            return False
        self._retain(fit, state)
        return True

    def certify(
        self,
        fit: _IRLSDirectFit,
        beta_values: NDArray,
        intercept_value: float,
        eta_values: NDArray,
        inputs: tuple,
        held: NDArray | None = None,
    ) -> tuple[float, bool]:
        """The mode certificate on the binomial/log score itself, for a stop the clip can fool.

        ``(ratio, resolved)``: the largest relative score over its bar
        (``ModeResidual.ratio``), ``inf`` when the arithmetic cannot resolve
        it, and whether every relative score is within ``MODE_RESOLVE_CAP``
        (near the mode).  ``mode_residual``'s relative penalized score, bar,
        floors and weak tests, evaluated on the score and Fisher weights of
        the unclipped ``eta_values`` (``irls_state.mean_space_score_rows``)
        and centred on those weights (``mode_score.weighted_column_centring``),
        not on the clipped solve's system.

        **Units.** Each relative score is a ratio of quantities of degree one
        in the weights and the penalty taken together, so it does not depend
        on their units; the arithmetic that forms it does.
        - The prior weights are first brought by an even power of two to a
          largest entry in ``[1/4, 1)``, before any row product, so no row
          product underflows that would not at unit scale.
        - Each coordinate then takes its own even power of two: the shift
          that keeps its penalty terms, in the weights' new units, below
          ``2^1000``, applied to its data terms too (``penalized_mode_residual``'s
          ``column_shift``).  A data term that underflows there lies more
          than ``2^-2000`` below the penalty beside it.
        - Powers of two are exact on normal and subnormal values, and an even
          one keeps ``zeta``'s square root exact.
        - Gradual underflow adds at most half the subnormal spacing
          ``2^-1074`` of absolute error to each operation (Higham 2002,
          section 2.1), so a sum over ``n`` rows carries at most ``(n + 2)
          2^-1074`` beyond its ``gamma_n`` relative error
          (``_underflow_allowance``, the whole spacing per operation since
          half of it is not representable).  Where that is not below the
          bar's allowance, ``bar`` times an identified coordinate's scale,
          the certificate cannot resolve the score and refuses: ``inf``,
          never a pass.
        - Slopes the weak test finds at rounding-level curvature are left out
          of the ratio only while the iterate is at the mode along them: half
          their block Newton decrement, over their penalised curvature block
          (``weak_penalty_block`` for the penalty's part), within the
          log-likelihood's own rounding over the rows the block touches,
          ``gamma_{|S| + 4} sum_{i in S} |l_i|`` (``penalized_mode_residual``'s
          ``decrement_noise``).  The penalty's rounding is left out of that
          noise, which can only refuse.

        **What the step holds** (``inputs``, the step's ``certificate_inputs``):
        the decomposition its solve holds and the constraint rows active at the
        iterate; ``held`` adds event rows on the wall's bound (``_held_score``).

        **Constraints.** The active rows are the hard constraints ``a' beta >=
        b`` active at the iterate.  A constrained mode is stationary when ``G
        + A' m = 0`` with ``m >= 0``, so the residual tested is ``G + A' m``
        at the non-negative least-squares ``m`` of its Jacobi-scaled form.
        Each row is put in the coordinates' units, brought to a largest entry
        in ``[1/2, 1)`` by a power of two and then to unit length: this leaves
        the cone it spans unchanged, and its own units can neither overflow
        nor vanish in the norm.
        """
        dm, p, y, weights = fit.dm, fit.p, fit.y, fit.weights
        mode_bar, _penalty_curvature = fit.mode_bar, fit._penalty_curvature
        penalty_matvec, penalty_rounding = fit.penalty_matvec, fit.penalty_rounding
        held_rank, active_rows = inputs
        # a call with held rows judges a state the fit has not retained: it publishes nothing
        if held is None:
            self.last_true_residual = None
            # this state is judged: no truncated direction unless one is found below
            self._judged_truncated = (eta_values, ())
        positive = weights > 0.0
        largest_weight = float(np.max(weights[positive], initial=0.0)) if np.any(positive) else 0.0
        weight_exponent = _even_exponent(largest_weight)
        score, fisher = mean_space_score_rows(y, np.ldexp(weights, -weight_exponent), eta_values)
        if not (np.all(np.isfinite(score)) and np.all(np.isfinite(fisher))):
            return math.inf, False
        if not _penalty_curvature:
            _penalty_curvature.append(fit.penalty_curvature())
        penalty_score = penalty_matvec(beta_values)
        penalty_magnitude = penalty_matvec(beta_values, magnitude=True)
        curvature = np.asarray(_penalty_curvature[0], dtype=np.float64)
        if not (
            np.all(np.isfinite(penalty_score))
            and np.all(np.isfinite(penalty_magnitude))
            and np.all(np.isfinite(curvature))
        ):
            return math.inf, False
        shift = _column_shift(
            np.maximum(np.abs(penalty_magnitude), np.abs(curvature)), weight_exponent
        )
        penalty_score = np.ldexp(penalty_score, -weight_exponent - shift)
        penalty_magnitude = np.ldexp(penalty_magnitude, -weight_exponent - shift)
        curvature = np.ldexp(curvature, -weight_exponent - shift)
        mean_x, sum_w, diagonal = weighted_column_centring(dm, fisher, positive)
        with np.errstate(invalid="ignore", divide="ignore"):
            scale = np.sqrt(np.maximum(diagonal, 0.0) / sum_w)
        excluded = np.zeros(p, dtype=bool)
        excluded[list(fit._laplace_excluded)] = True
        tiny = float(np.finfo(np.float64).tiny)
        zeta = float(np.sum(np.abs(score))) / math.sqrt(max(sum_w, tiny))
        if active_rows is not None and active_rows.size:
            rows = np.ldexp(np.asarray(active_rows, dtype=np.float64), -shift[None, :])
            largest_entry = np.max(np.abs(rows), axis=1)
            rows = rows[largest_entry > 0.0]
            exponents = np.frexp(largest_entry[largest_entry > 0.0])[1]
            rows = np.ldexp(rows, -exponents[:, None])
            rows = rows / np.linalg.norm(rows, axis=1, keepdims=True)
            gradient = np.ldexp(centred_data_score(dm, score, mean_x), -shift) - penalty_score
            jacobi = _slope_jacobi(zeta, shift, diagonal, curvature, penalty_score)
            if rows.size and np.all(np.isfinite(gradient)) and np.all(np.isfinite(jacobi)):
                from scipy.optimize import nnls

                try:
                    multipliers = nnls(rows.T / jacobi[:, None], -gradient / jacobi)[0]
                except RuntimeError:  # the active-set iteration's own limit
                    multipliers = np.zeros(rows.shape[0])
                penalty_score = penalty_score - rows.T @ multipliers
                penalty_magnitude = penalty_magnitude + np.abs(rows).T @ multipliers
        if held is not None and held.size:
            jacobi = np.concatenate(
                (
                    [float(np.sum(np.abs(score)))],
                    _slope_jacobi(zeta, shift, diagonal, curvature, penalty_score),
                )
            )
            score = _held_score(dm, score, held, mean_x, shift, penalty_score, jacobi)
            if score is None:
                return math.inf, False
        centre_shift = float(mean_x @ beta_values)

        likelihood_rows: list = []

        def likelihood_noise(support: NDArray) -> float:
            # the log-likelihood's rounding over the rows a weak block touches
            # (``penalized_mode_residual``): gamma for the terms summed there,
            # plus each row's own few roundings
            if not likelihood_rows:
                likelihood_rows.append(
                    np.abs(
                        mean_space_log_likelihood_rows(
                            y, np.ldexp(weights, -weight_exponent), eta_values
                        )
                    )
                )
            touched = np.asarray(support, dtype=bool) & positive
            noise = _gamma(int(np.count_nonzero(touched)) + 4) * float(
                np.sum(likelihood_rows[0][touched])
            )
            return noise if math.isfinite(noise) else 0.0

        def weak_penalty_block(columns: NDArray) -> NDArray:
            # the penalty's block on a few weakly identified slopes, in the
            # weights' units: one penalty product per slope
            block = np.empty((len(columns), len(columns)))
            for position, column in enumerate(columns):
                unit = np.zeros(p)
                unit[column] = 1.0
                block[:, position] = penalty_matvec(unit)[columns]
            with np.errstate(over="ignore"):
                return np.ldexp(0.5 * (block + block.T), -weight_exponent)

        residual = penalized_mode_residual(
            dm=dm,
            row_score=score,
            fisher_weights=fisher,
            positive_prior=positive,
            mean_x=mean_x,
            centered_scale=np.where(np.isfinite(scale), scale, 0.0),
            alpha=float(intercept_value) + centre_shift,
            eta_tilde=eta_values - fit.offset - float(intercept_value) - centre_shift,
            penalty_score=penalty_score,
            penalty_magnitude=penalty_magnitude,
            penalty_curvature=curvature,
            sum_w=sum_w,
            bar=mode_bar,
            excluded=excluded,
            resolve_cap=MODE_RESOLVE_CAP,
            column_shift=shift,
            decrement_noise=likelihood_noise,
            penalty_block=weak_penalty_block,
            penalty_rounding=penalty_rounding(),
        )
        if held is None:
            self.last_true_residual = residual
        rows_n = int(np.count_nonzero(positive))
        underflow = _underflow_allowance(rows_n)
        assert residual.scale is not None
        identified = np.concatenate(([True], ~residual.excluded))
        if np.any(mode_bar * residual.scale[identified] <= underflow):
            return math.inf, False
        ratio = residual.ratio()
        # every set of rows the one-hot blocks move on their own, certified on
        # its own rows (``mode_score.row_set_residual``); the sets are the
        # design's, formed once per design (``mode_score.row_sets``)
        sets = row_sets(dm)
        if self._row_set_curvature is None:
            self._row_set_curvature = row_set_quadratics(
                sets, p, penalty_matvec, penalty_rounding()
            )
        with np.errstate(over="ignore", invalid="ignore"):
            column_penalty = np.ldexp(penalty_score, shift)
            column_penalty_size = np.ldexp(penalty_magnitude, shift)
            column_curvature = np.ldexp(curvature, shift)
            set_curvature = np.ldexp(self._row_set_curvature, -weight_exponent)
        ratio = max(
            ratio,
            row_set_residual(
                sets=sets,
                row_score=score,
                response=y,
                fisher_weights=fisher,
                positive_prior=positive,
                eta=eta_values,
                column_penalty=column_penalty,
                column_penalty_size=column_penalty_size,
                column_curvature=column_curvature,
                set_curvature=set_curvature,
                bar=mode_bar,
                underflow=underflow,
                penalty_rounding=penalty_rounding(),
            ),
        )
        # the directions the factorization this iteration holds truncates,
        # judged on the rows they move (``mode_score.truncated_direction_ratio``):
        # a light row set the relative score sums beside the heavy rows'
        # rounding.  The gram and qr routes hold one; unconstrained only.
        if (
            held_rank is not None
            and held_rank.parameter_null_basis is not None
            and (active_rows is None or not active_rows.size)
        ):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                truncated_ratio, truncated = truncated_direction_ratio(
                    dm=dm,
                    null_basis=held_rank.parameter_null_basis,
                    angle=null_basis_angle(held_rank, fit.n),
                    mean_x=mean_x,
                    row_score=score,
                    fisher_weights=fisher,
                    response=y,
                    positive_prior=positive,
                    penalty_gradient=np.ldexp(penalty_matvec(beta_values), -weight_exponent),
                    penalty_size=np.ldexp(
                        penalty_matvec(beta_values, magnitude=True), -weight_exponent
                    ),
                    penalty_apply=lambda v: np.ldexp(penalty_matvec(v), -weight_exponent),
                    bar=mode_bar,
                    underflow=underflow,
                    column_scale=held_rank.column_scale,
                    eta=eta_values,
                    penalty_size_apply=lambda v: np.ldexp(
                        penalty_matvec(v, magnitude=True), -weight_exponent
                    ),
                    penalty_rounding=penalty_rounding(),
                )
            ratio = max(ratio, truncated_ratio)
            self._judged_truncated = (eta_values, truncated)
            if truncated:
                self._last_truncated = (eta_values, truncated)
            if truncated_ratio == math.inf:
                # refused because the basis or the arithmetic cannot resolve
                # the truncated rows (an ``unresolved_basis`` record)
                fit.recorder.count("irls_truncated_unresolved")
        resolved = bool(np.max(residual.relative, initial=0.0) <= MODE_RESOLVE_CAP)
        return ratio, resolved

    def final(
        self,
        fit: _IRLSDirectFit,
        eta_unclipped: NDArray,
        converged: bool,
        termination_reason: TerminationReason,
    ) -> tuple[bool, TerminationReason]:
        """F04: the retained state's verdict at the mean-space boundary, after the constraints' (F03).

        The capped mean makes the deviance flat at the boundary, so a retained
        state with capped rows is reported as unconverged. A shape violation
        keeps its own verdict, as it does for binomial/identity.
        ``eta_unclipped`` is the retained state's own array, which the
        truncated-direction verdict compares by identity.  It returns the
        fit's convergence and reason, and keeps what the fit publishes:
        ``boundary_rows``, ``published_truncated`` and ``truncated_boundary``.
        """
        _boundary_rows = (
            0
            if termination_reason == "constraint_infeasible"
            else mean_space_boundary_rows(fit.family, fit.link, eta_unclipped, fit.weights)
        )
        # A state short of the wall whose maximum the verdict found on it is on
        # the boundary by that judgement, not by rows it holds: it publishes the
        # rows it holds, none, or those rising along a certified direction of
        # unbounded increase, as a truncated direction's are.
        _wall_unresolved = bool(
            self.wall is not None
            and not _boundary_rows
            and termination_reason != "constraint_infeasible"
        )
        if _wall_unresolved:
            assert self.wall is not None
            converged = False
            termination_reason = "mean_space_boundary"
            _boundary_rows = self.wall.rows if self.wall.recession else 0
            logger.info(
                "fit_irls_direct: the penalized maximum is on the boundary of the family's "
                "mean space, which the returned state stopped short of; fit is not converged."
            )
        elif _boundary_rows:
            if self.wall_checked and not self.judged and self.wall is None:
                verdict = _relaxed_wall_rows(fit, fit.retained)
                self.judged = verdict is not None
                if verdict and verdict.rows:
                    self.wall = verdict
            converged = False
            termination_reason = "mean_space_boundary"
            logger.info(
                "fit_irls_direct: %d row(s) at the boundary of the family's mean space; "
                "the penalized maximum is constrained, fit is not converged.",
                _boundary_rows,
            )
        # The truncated directions published.  A judgement of the returned state
        # (the certificate read its eta) is the fit's own: published as it is, and
        # the only one that may decide the verdict.  The returned state of a
        # rejected step is the committed one, so its judgement counts.  When the
        # returned state was never judged, a fit that is not converged publishes
        # the latest judgement that found any as history (``earlier``), so a
        # refusal stays disclosed, and it decides nothing.
        _judged_eta, _judged = self._judged_truncated
        if _judged_eta is not None and _judged_eta is eta_unclipped:
            _published_truncated = _judged
        elif converged:
            _published_truncated = ()
        else:
            _published_truncated = tuple(
                replace(record, earlier=True) for record in self._last_truncated[1]
            )
        _boundary_sets = [
            record for record in _published_truncated if record.boundary and not record.earlier
        ]
        # rows rising to the boundary along a direction the factorization
        # truncates relabel only an exit the loop ran out on, never a
        # non-finite deviance or a constraint's verdict
        _truncated_boundary = bool(
            not converged
            and not _boundary_rows
            and not _wall_unresolved
            and _boundary_sets
            and termination_reason in ("max_iter", "score_stagnated", "step_rejected")
        )
        if _truncated_boundary:
            # rows whose supremum along a direction the factorization truncates
            # is the boundary (``TruncatedDirection.boundary``): the same verdict
            # as rows held at it, though float64 cannot carry them there
            termination_reason = "mean_space_boundary"
            _boundary_rows = sum(record.row_count for record in _boundary_sets)
            logger.info(
                "fit_irls_direct: %d row(s) rise towards the boundary of the family's mean "
                "space along a direction float64 cannot resolve; fit is not converged.",
                _boundary_rows,
            )
        self.boundary_rows, self.published_truncated = _boundary_rows, _published_truncated
        self.truncated_boundary = _truncated_boundary
        self.boundary_unresolved = _truncated_boundary or _wall_unresolved
        return converged, termination_reason
