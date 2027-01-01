"""Outer-level estimation of unpenalised scale and boundary-prone parameters in ``SuperLSS``.

A ``SuperLSS`` smoothing search holds these coefficients fixed inside each
inner coefficient fit and steps them alongside the log smoothing parameters
on the negative LAML criterion. Entry points: ``determinant_inverse`` removes
the held columns from a terminal pseudo-inverse; ``held_response`` computes
their total mode directions, score and Schur curvature; ``bent_link`` adds the
non-log scale-link contribution to that curvature; ``held_step`` and
``HeldStep`` build their Newton step, coupling response and Hessian reduction;
``HeldPace`` and ``least_held_step`` scale, cap and accelerate steps;
``slopes_left`` records terminal likelihood slopes, quadratic bends and
(``informed``) the directions the rows leave without an estimate;
``held_log_determinant`` extracts the held columns' share of ``log|H|`` from an
unheld fit; and ``lacks_a_peak`` flags bounded parameters whose likelihood needs
the criterion's curvature at refit.

Not here: selecting which columns are held and scaling their link moves
(``distributional.layout.with_held``), holding or tilting them inside the
inner solver (``distributional.solver.solver._holding``), and integrating
their steps into the smoothing search (``loop.py`` and ``newton.py``).

Method: standard Laplace approximate marginal likelihood (LAML) integrates
over all model coefficients ``beta`` and requires a regular interior peak in
every integrated direction (Wood, Pya and Säfken, *JASA* 111, 2016, sec. 3.1).
Unpenalised columns of a family parameter whose likelihood flattens towards
a simpler limiting family — such as a negative binomial size tending to the
Poisson limit, or a tail shape tending to an exponential tail — can have no
finite peak: their curvature vanishes, so keeping them inside ``log|H|``
makes the negative LAML fall without bound regardless of the smoothing
parameters. Following Wood, Pya and Säfken (2016, sec. 3.3) and the adjusted
profile likelihood of Cox and Reid (*JRSS B* 49, 1987), those columns ``t``
are excluded from the Laplace determinant and estimated beside the log
smoothing parameters ``rho`` on
``V(rho, t) = -l_p(b(t), t) + 0.5 * log|H_bb| - 0.5 * log|S|_+``, where
``b(t)`` maximises the penalised log-likelihood ``l_p`` at fixed ``t`` and
``H_bb`` is the penalised Hessian over the integrated coefficients ``b`` only.

Scale parameters — standard deviation, coefficient of variation and
dispersion (``StackedLayout.held_scales``) — are held on the same criterion
for a different reason. Their likelihood has an interior peak, but at the
fitted level (for a single Gaussian ``scale``, ``sigma**2 = RSS / n``);
evaluating ``V`` adds ``0.5 * v' d`` to count the level's degrees of freedom,
giving REML's ``RSS / (n - p)`` (matching restricted maximum likelihood for a
linear Gaussian model: Patterson and Thompson, *Biometrika* 58, 1971; Smyth
and Jørgensen, *ASTIN Bulletin* 32, 2002, sec. 3.2).

Letting ``d = (db/dt, I)`` be the total coefficient direction per unit change
in ``t``, ``s`` and ``h`` the profile score and Schur curvature of ``l_p`` in
``t``, and ``v`` the gradient of ``log|H_bb|`` with respect to all
coefficients, the criterion gradient is ``dV/dt = -s + 0.5 * v' d``. The
smoothing parameters ``rho`` and held coefficients ``t`` step together with
``t`` eliminated by Schur complement. A Hessian pass forms the joint second
derivatives of ``V`` in ``(rho, t)`` for non-scale held columns; a gradient
pass uses the profile curvature ``h`` in ``t`` and half of the penalty's pull
``lambda * (S beta)' d`` for the cross-block, which matches average
information when noise alone moves the level with ``t``. For held scales,
second derivatives use average information — the average of observed and
expected curvature (Gilmour, Thompson and Cullis, *Biometrics* 51, 1995) —
to avoid one row pass per scale column. Because a power of the scale divides
the level's Fisher information, the scale moves the level through mean-zero
score noise (``derivatives._noise_in_level``); any deterministic dependence
of the level on the scale (such as the log-normal mean) is not noise. Under
average information, ``V`` curves in ``t`` by ``h`` plus half the curvature
that noise induces through ``H_bb``, and ``dV/dt`` couples to ``rho`` via
``lambda * (S beta)'`` applied to ``d`` minus half the noise component. After
a step shortened by the line search, the Newton endgame forms each scale's
full second derivatives instead (``newton._NewtonEndgame._derivative_pass``),
because average information omits the remaining curvature of ``log|H_bb|``,
which can dominate when groups are thin. Held steps are bounded along axes
simultaneously orthogonal in that curvature and in ``StackedLayout.held_metric``
(the symmetric-definite generalised eigenproblem, LAPACK ``dsygvd``), so factor
levels decouple and a level approaching a boundary does not distort other
levels.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh

from superglm.distributional._score import _group_limits
from superglm.distributional.family import DistributionalFamily
from superglm.distributional.layout import (
    OPEN_ROLES,
    UNMOVED,
    PredictorState,
    StackedLayout,
    is_spread,
    link_products,
    moving_only,
    predictor_values,
    unpenalised,
)
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.solver import DenseSolverResult
from superglm.distributional.solver.derivatives import transform_natural_derivatives
from superglm.distributional.walls import LOOSE_END
from superglm.solvers._structured.arrow import Arrow, Matrix, turned, without
from superglm.solvers.rank import decompose_gram

# Maximum Newton step for a held coefficient, measured on the link scale.
_LONGEST_STEP = 2.0
# Minimum held step taken at the default reml_tol, in local standard errors (scaled by least_held_step).
_LEAST_STEP = 0.001
# Information threshold (variance > 10, link-scale SE > sqrt(10)) below which an unbounded held
# coefficient is treated as at its limit. Near a flat limit l(t) ≈ a + b*exp(-t) - c*exp(-2t)
# (b, c > 0), the information at a finite peak is twice its log-likelihood gain over the limit,
# so 0.1 corresponds to at most 0.05 log-likelihood units above the limit.
_NO_INFORMATION = 0.1
# Relative margin above a family's lower scale bound below which the scale is treated as at its floor.
_AT_FLOOR = 0.01
# Variance inflation factor (diagonal curvature times diagonal inverse) above which updating
# the inverse loses half its digits, so the remaining block is factored directly instead.
_INFLATED = 1e4
# Squared-change share (one tenth of the largest move) below which a row along a flat or
# negative-curvature axis counts as following only by a trace and keeps its standard error.
_TRACE = 0.01
# Leverage threshold (scaled by geometry weight) above which a single observation alone sets
# its own level in the first parameter.
_ALONE = 0.99
# Maximum log-ratio distance from the rows' median scale within which a held scale is treated
# as staying near the shared starting scale rather than having run off.
_STAYS = 0.5
# Minimum non-log link curvature share relative to ``j^2``; smaller values move SEs by under 1e-3.
_BENT = 0.001
# Fraction of the previous step below which Newton steps are judged to be contracting towards a peak.
_SHRINKS = 0.5


@dataclass(frozen=True, eq=False)
class HeldStep:
    """Newton step for the held coefficients on the LAML criterion and its coupling to smoothing.

    ``step`` is the held step at fixed smoothing parameters, ``directions`` gives
    the total coefficient movement ``(db/dt, I)`` per unit held change, ``gradient``
    is ``dV/dt``, and ``length`` is the step norm in local standard errors (or,
    when clipped, the square root of the first-order criterion fall along the
    clipped step). ``response`` gives ``dt/drho`` and ``reduction`` is the
    Schur-complement term subtracted from the smoothing Hessian when ``t`` follows
    ``rho``. ``axes`` holds the generalised-eigenproblem eigenvectors mapped back
    through ``StackedLayout.held_moves``, by column. ``follows`` is ``db/drho`` at
    fixed ``t``; ``curvature`` is the held curvature used for the step (averaged
    for scales; full criterion curvature for other held parameters after a Hessian
    pass, profile likelihood curvature before one); and ``scale`` indicates
    whether any scale column is held.
    """

    axes: NDArray[np.float64]
    directions: NDArray[np.float64]
    step: NDArray[np.float64]
    response: NDArray[np.float64]
    gradient: NDArray[np.float64]
    length: float
    reduction: NDArray[np.float64]
    follows: NDArray[np.float64]
    curvature: NDArray[np.float64]
    scale: bool

    def start(self, log_steps: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the first-order coefficient shift starting a joint trial fit for ``log_steps``.

        Clips the smoothing-induced held shift along each axis to ``_LONGEST_STEP``,
        matching ``step``.
        """
        along = np.linalg.solve(self.axes, self.response @ log_steps)
        held = self.step + self.axes @ np.clip(along, -_LONGEST_STEP, _LONGEST_STEP)
        return self.directions @ held + self.follows @ log_steps


@dataclass
class HeldPace:
    """Step-length memory across held-coefficient updates.

    ``least`` is the stopping step threshold in local standard errors; ``ratio``
    stores the per-axis ratio of the full-Hessian step to the likelihood-curvature
    step from the last Hessian pass; ``last`` stores the previous gradient-pass
    step and the step actually taken. ``reach`` is the trust-region cap per axis
    for scale steps (Nocedal and Wright 2006, ch. 4), set from the accepted share
    of the previous requested maximum step ``asked`` and doubled after a full step.
    """

    least: float = _LEAST_STEP
    ratio: NDArray[np.float64] | None = None
    last: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
    reach: float = _LONGEST_STEP
    asked: float = 0.0

    def learn(self, share: float) -> None:
        """Update ``reach`` from the accepted ``share`` of the last step's starting move."""
        self.reach = min(2.0 * self.reach, _LONGEST_STEP) if share == 1.0 else share * self.asked

    def step(self, held: HeldStep, likelihood: HeldStep) -> HeldStep:
        """Adjust ``held`` using past step ratios and flat-tail acceleration.

        ``held`` is either the gradient pass's ``likelihood`` step or a Hessian-pass
        step. A gradient-only step no longer than ``least`` is zeroed so the trial
        reuses the accepted fit. Along an axis where successive Newton steps fail to
        contract (as on an exponential tail ``exp(-t)`` approaching a limit), the step
        doubles the previous taken step, capped where the local standard-error length
        reaches ``_LEAST_STEP``. When a scale is held, doubling applies only to axes
        whose step is under one local standard error, because scale steps far from an
        interior peak can also stay roughly constant in length.
        """
        if held is likelihood and held.length <= self.least:
            self.last = None
            return replace(held, step=np.zeros_like(held.step))
        step, now = (np.linalg.solve(held.axes, x.step) for x in (held, likelihood))
        if held is not likelihood:
            self.ratio = np.where(step * now > 0.0, step / np.where(now == 0.0, 1.0, now), 1.0)
        elif self.ratio is not None:
            step = np.clip(self.ratio * now, -_LONGEST_STEP, _LONGEST_STEP)
        if self.last is not None and held.length > _LEAST_STEP:
            before, taken = (np.linalg.solve(held.axes, x) for x in self.last)
            tail = (now * before > _SHRINKS * before**2) & (step * taken > 0.0)
            if held.scale:
                tail &= np.abs((held.axes.T @ held.gradient) * now) < 1.0
            enough = 2.0 * np.log(held.length / _LEAST_STEP) + _LONGEST_STEP
            longer = np.sign(step) * np.maximum(
                np.abs(step), np.minimum(2.0 * np.abs(taken), enough)
            )
            step = np.where(tail, longer, step)
        self.last = None
        if held.scale and self.reach < _LONGEST_STEP:
            step = np.clip(step, -self.reach, self.reach)
        self.asked = float(np.max(np.abs(step), initial=0.0))
        return replace(held, step=held.axes @ step)


def least_held_step(tolerance: float) -> float:
    """Return the minimum held-coefficient step (in local standard errors) for ``tolerance``."""
    return _LEAST_STEP * min(1.0, tolerance / DistributionalEFSConfig.tolerance)


def determinant_inverse(layout: StackedLayout, fit: DenseSolverResult) -> Matrix:
    """Return the inverse of the penalised Hessian over integrated coefficients only, zero on held columns."""
    inverse: Matrix = fit.terminal_pseudo_inverse()
    return without(inverse, np.array(layout.held)) if layout.held else inverse


def held_response(
    layout: StackedLayout, fit: DenseSolverResult, inverse: Matrix
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(directions, score, curvature)`` for the layout's held coefficients.

    ``directions`` holds ``(db/dt, I)`` by column using the determinant inverse
    ``inverse``; ``score`` is the total score of the penalised log-likelihood
    along ``directions`` (including any residual score on integrated coefficients);
    ``curvature`` is the symmetric Schur-complement curvature in the held block.
    """
    held = list(layout.held)
    if not held:
        return np.zeros((layout.n_coefficients, 0)), np.zeros(0), np.zeros((0, 0))
    score, columns = fit.held or (np.zeros(len(held)), fit.terminal_data_curvature[:, held])
    across = np.array(columns)
    across[held] = 0.0
    directions = -(inverse @ across)
    directions[held, np.arange(len(held))] = 1.0
    curvature = columns[held] + across.T @ directions
    score = score + directions.T @ fit.terminal_score
    return directions, score, 0.5 * (curvature + curvature.T)


def held_log_determinant(layout: StackedLayout, fit: DenseSolverResult) -> float:
    """Return ``log|H| - log|H_bb|`` for a ``fit`` in which held columns were free."""
    held = np.array(layout.held)
    own = fit.terminal_pseudo_inverse()[np.ix_(held, held)]
    kept = np.diag(own) > 0.0
    return -float(np.linalg.slogdet(own[np.ix_(kept, kept)])[1])


def bent_link(
    layout: StackedLayout,
    directions: NDArray[np.float64],
    slopes: NDArray[np.float64],
    eta: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the non-log scale-link contribution to the held determinant curvature.

    Average information is derived on ``log(scale)``. For a link with Jacobian
    ``j = d log(scale) / d eta``, the second derivative scales by ``j^2`` plus
    ``(d log(j) / d eta)`` times the link-scale slope: the likelihood curvature
    already carries its own term, while the determinant's contribution multiplies
    ``slopes`` (per-row derivative of ``0.5 * log|H_bb|`` in each link at ``eta``)
    by ``d log(j) / d eta`` along ``directions``. Returns zero for a log link
    (where ``j = 1``).
    """
    found = np.zeros((len(layout.held),) * 2)
    for q, state, at in _held_scales(layout):
        link: Any = state.link  # The Link protocol leaves deriv2_inverse optional.
        own = eta[:, q]
        first = link.deriv_inverse(own)
        if np.any((j := first / link.inverse(own)) != 1.0):
            weights = slopes[:, q] * (link.deriv2_inverse(own) / first - j)
            if np.any(np.abs(weights) > _BENT * j**2):
                moves = directions[state.coefficient_slice][:, at]
                found[np.ix_(at, at)] = link_products(state, moves, weights)
    return found


def _held_scales(
    layout: StackedLayout,
) -> Iterator[tuple[int, PredictorState, NDArray[np.intp]]]:
    """Yield ``(predictor_index, state, held_positions)`` per parameter with held scale columns."""
    held = np.array(layout.held)
    for q, state in enumerate(layout.predictors):
        own = np.arange(state.coefficient_slice.start, state.coefficient_slice.stop)
        at = np.flatnonzero(layout.of_scale & np.isin(held, own))
        if at.size:
            yield q, state, at


def at_one_level(
    family: DistributionalFamily,
    layout: StackedLayout,
    fit: DenseSolverResult,
    start: NDArray[np.float64] | None,
    weights: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    """Return starting coefficients placing each held scale at one overall level from ``fit``.

    Keeps non-scale coefficients from the free-scale ``fit``, resets each scale
    predictor with an intercept to ``start`` (zeros when ``start`` is ``None``),
    and shifts its intercept by the ``weights``-weighted median gap to the free
    fit's link values. Taking only the overall level leaves group differences to
    the search, because free-fit scales on thin groups are too small and can pull
    the search to a worse optimum. Returns ``start`` unchanged (which may be
    ``None``, for the family's rough start) if any held scale's weighted median
    sits within ``_AT_FLOOR`` of its lower support bound.
    """
    moved, eta = fit.coefficients.copy(), fit.eta
    assert eta is not None

    def median(rows: NDArray[np.float64]) -> np.float64:
        return np.quantile(rows, 0.5, weights=weights, method="inverted_cdf")

    for q, state, _ in _held_scales(layout):
        scale, lower = median(state.link.inverse(eta[:, q])), family.parameters[q].support.lower
        if scale - (lower or 0.0) < _AT_FLOOR * scale:
            return start
        if state.intercept_index is not None:
            own = state.coefficient_slice
            moved[own] = 0.0 if start is None else start[own]
            rough = state.offset + predictor_values(state, moved[own])
            moved[state.intercept_index] += median(eta[:, q] - rough)
    return moved


def slopes_left(
    family: DistributionalFamily,
    layout: StackedLayout,
    fit: DenseSolverResult,
    response: NDArray[np.float64],
    plan: Any,
    held: HeldStep | None = None,
    exact: HeldStep | None = None,
) -> StackedLayout:
    """Return ``layout`` updated with terminal ``held_slopes``, ``held_bend``, ``lost`` and ``informed``.

    For held columns, records the raw penalised-likelihood score so refitting
    with the tilted objective keeps ``fit`` stationary, and when ``held`` is
    given (and not materially concave) records ``held_bend`` as the excess of
    ``held.curvature`` over the profile likelihood curvature. Directions in which
    no peak is left take ``exact``'s curvature, where given (:func:`_with_a_peak`).
    Delegates unestimated-direction detection for both held and unheld columns to
    :func:`informed`, which records them in ``lost`` and ``informed``.
    """
    if layout.held:
        at, bend, moves = list(layout.held), None, layout.held_moves
        assert moves is not None
        # Omit the anchor where the criterion curves materially downwards, avoiding indefinite
        # refit curvature. Rounding on badly scaled columns can leave a small negative eigenvalue.
        # Where the level consumes roughly half the rows, the likelihood lacks a peak in the scale;
        # ``held_bend`` anchors the covariance refit at ``fit`` with the criterion's information.
        if held is not None or exact is not None:
            own = held_response(layout, fit, determinant_inverse(layout, fit))[2]
            kept = own if held is None else held.curvature
            if exact is not None:
                kept = _with_a_peak(moves, kept, exact.curvature)
            if np.linalg.eigvalsh(moves.T @ kept @ moves)[0] > -_NO_INFORMATION:
                bend = kept - own, fit.coefficients[at]
        slopes = fit.terminal_score[at] if fit.held is None else fit.held[0]
        layout = replace(layout, held_slopes=tuple(slopes.tolist()), held_bend=bend)
    return informed(family, layout, fit, response, plan)


def _with_a_peak(
    moves: NDArray[np.float64], curvature: NDArray[np.float64], criterion: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return ``curvature`` with ``criterion`` used only along directions without a peak.

    ``curvature`` is the held-column curvature when every parameter has a peak (from a gradient
    pass for scales, else the profile likelihood's); ``criterion`` is the full second derivative
    of the REML criterion. In ``moves`` coordinates (each column changes no training row's link by
    more than 1), eigenvectors with eigenvalue below ``_NO_INFORMATION`` have no peak and take
    ``criterion`` in that subspace alone, without cross terms. Every other direction keeps its
    own, so a level at its limit does not change the others' standard errors. At a limit neither
    curves and rounding decides the sign, so small negative values are taken by magnitude. Values
    at or below ``-_NO_INFORMATION`` stay negative, so ``slopes_left`` sets no anchor.
    """
    values, axes = np.linalg.eigh(moves.T @ curvature @ moves)
    flat = values < _NO_INFORMATION
    its = moves @ axes[:, flat]
    values[flat], turn = np.linalg.eigh(its.T @ criterion @ its)
    axes[:, flat] = axes[:, flat] @ turn
    axes = np.linalg.solve(moves.T, axes)
    return (axes * np.where(values > -_NO_INFORMATION, np.abs(values), values)) @ axes.T


def left_by(layout: StackedLayout, smoothing: Any) -> StackedLayout:
    """Return ``layout`` updated with the held-column state produced by ``smoothing``."""
    if not layout.held:
        return layout
    return replace(
        layout,
        held_slopes=smoothing.held_slopes,
        held_bend=smoothing.held_bend,
        lost=smoothing.lost,
        informed=smoothing.informed,
    )


def informed(
    family: DistributionalFamily,
    layout: StackedLayout,
    fit: DenseSolverResult,
    response: NDArray[np.float64],
    plan: Any,
) -> StackedLayout:
    """Return ``layout`` with ``lost`` and ``informed`` where rows leave a parameter without an estimate.

    Evaluates unpenalised columns after the first parameter using the fit's joint
    curvature, with all other coefficients free. A scale, dispersion, precision,
    size, shape or tail has no estimate on rows whose link variance exceeds
    ``1 / _NO_INFORMATION`` (or whose curvature is non-positive); on rows marked
    near a limit by ``family.limited_rows``, any parameter after the first has no
    estimate where its link standard error exceeds ``LOOSE_END`` (or curvature is
    non-positive). Parameters bounded above and unconverged fits are judged only
    on ``limited_rows``.

    Directions changing only unestimated rows are recorded in ``lost`` regardless
    of coding and removed from the covariance (``holds``). They stay in the
    curvature (``drops``) so other standard errors allow for them, except on a
    converged fit when they carry no curvature or when an unpenalised direction
    of the first parameter moves only those rows away from a family limit; a
    shared first parameter is read with them free. First-parameter directions
    ended at a limit or set by a single scatter-free observation join ``lost``
    through :func:`_lone`.
    """
    free, judged, limited = unpenalised(layout), [], getattr(family, "limited_rows", None)
    chosen = np.isin(np.arange(layout.n_coefficients), layout.held)
    assert fit.theta is not None
    near = np.zeros(fit.theta.shape, dtype=np.bool_)
    if limited is not None:
        near = limited(fit.theta, response, plan)
    if getattr(family, "response_support", None) is not None:
        for state, parameter in zip(layout.predictors[1:], family.parameters[1:], strict=True):
            own = np.flatnonzero(free[state.coefficient_slice])
            read = fit.converged and parameter.support.upper is None
            read &= parameter.role in OPEN_ROLES
            if own.size and (read or near[:, state.parameter_index].any()):
                judged.append((state, parameter, own, read))
                chosen[own + state.coefficient_slice.start] = True
    if not judged:
        return layout
    at, eta = np.flatnonzero(chosen), fit.eta
    assert eta is not None
    curvature, holds, drops = _curvature_of(layout, fit, at), np.eye(len(at)), np.eye(len(at))
    ended, loose = np.zeros((2, len(response)), dtype=np.bool_)
    level = layout.predictors[0]
    ways: list[NDArray[np.float64]] = []
    for state, parameter, columns, read in reversed(judged):
        its = np.searchsorted(at, columns + state.coefficient_slice.start)
        q, moves = state.parameter_index, _unit_moves(state, columns)
        its_near = near[:, q]
        own = moves[columns].T @ _following(curvature, curvature[:, its], its) @ moves[columns]
        open_, flat = _open_rows(state, parameter, moves, own, eta[:, q], its_near, read)
        if not open_.any() or not (lost := moving_only(state, moves, open_)[0]).shape[1]:
            continue
        ways.append(np.zeros((layout.n_coefficients, lost.shape[1])))
        ways[-1][state.coefficient_slice] = moves @ lost
        # Drop an unmarked lost direction from the curvature if an unpenalised first-parameter
        # direction moves only these rows (so their mean/scale keeps its error with it held); a
        # shared first parameter is read with the lost direction free.
        own_moves = _unit_moves(level, np.flatnonzero(free[level.coefficient_slice]))
        follows = moving_only(level, own_moves, open_)[0].shape[1] > 0
        gone = open_ & fit.converged & (flat | (follows & ~its_near))
        block = np.ix_(its, its)
        for turn, rows in ((holds, open_), (drops, gone)):
            if rows.any():
                lost, others, products = moving_only(state, moves, rows)
                back = np.linalg.inv(moves[columns])
                left = back - lost @ (lost.T @ products @ back)
                # Zero out columns that now change no row, by rounding or collinearity, so they
                # register as dropped: rounding alone could make their curvature negative.
                now, before = (np.sum(m * ((others + products) @ m), axis=0) for m in (left, back))
                turn[block] = np.where(now < UNMOVED * before, 0.0, moves[columns] @ left)
        curvature = turned(curvature, its, drops[block])
        ended |= open_ & its_near
        if is_spread(parameter):
            # A smoothing search starts held scales at the rows' median; a lone observation that
            # stayed near that scale keeps its first-parameter error, while one that ran off loses it.
            scale = fit.theta[:, q]
            start = np.quantile(scale, 0.5, weights=plan.weights.values, method="inverted_cdf")
            stays = np.abs(np.log(scale / start)) < _STAYS
            loose |= open_ & ~(stays & (set(at[its]) <= set(layout.held_scales)))
    if not ways:
        return layout
    ended &= near[:, 0]
    lone = _lone(family, layout, fit, response, plan, loose & ~ended, ended)
    ways.append(np.zeros((layout.n_coefficients, lone.shape[1])))
    ways[-1][layout.predictors[0].coefficient_slice] = lone
    return replace(layout, lost=np.hstack(ways), informed=(at, holds, drops))


def _unit_moves(state: PredictorState, columns: NDArray[np.intp]) -> NDArray[np.float64]:
    """Return one column move per entry of ``columns``, changing no training row's link by more than 1.

    When the predictor has an intercept, each column is centred at the midpoint of its range so
    no origin or unit affects the scaling. Ranges come from ``_group_limits`` directly, without
    a pass per level.
    """
    beside = int(state.intercept_index is not None)
    low, high = np.zeros((2, state.design.p + beside))
    for group, block in zip(state.groups, state.design.group_matrices, strict=True):
        its = slice(beside + group.start, beside + group.end)
        if np.any((columns >= its.start) & (columns < its.stop)):
            low[its], high[its] = _group_limits(block, None, None, False)
    low, high = low[columns], high[columns]
    centre = np.where(low < high, beside * (0.5 * low + 0.5 * high), 0.0)
    reach = np.maximum(high - centre, centre - low)
    reach[reach == 0.0] = 1.0  # The intercept, or a column of zeros.
    moves = np.zeros((state.design.p + beside, len(columns)))
    moves[columns, np.arange(len(columns))] = 1.0 / reach
    moves[0] -= centre / reach
    return moves


def _following(
    whole: Any, across: NDArray[np.float64], at: NDArray[np.intp]
) -> NDArray[np.float64]:
    """Return the curvature of ``at``, with columns ``across``, every other coefficient following."""
    rest = np.setdiff1d(np.arange(len(whole)), at)
    found = across[at]
    if rest.size:
        others = decompose_gram(whole[np.ix_(rest, rest)], allow_indefinite=True)
        found = found - across[rest].T @ others.solve(across[rest])
    return 0.5 * (found + found.T)


def _curvature_of(
    layout: StackedLayout, fit: DenseSolverResult, at: NDArray[np.intp]
) -> NDArray[np.float64]:
    """Return the Schur curvature on ``at`` (containing all held columns), other columns eliminated.

    Restores unheld curvature on ``layout.held`` from ``fit.held`` and adds ``held_bend``.
    Updates the terminal pseudo-inverse via ``without(inverse, at)`` to avoid refactoring; when
    variance inflation exceeds ``_INFLATED`` on a dense unconstrained fit (where inverse updating
    cancels digits), factors the complement block directly with :func:`_following`.
    """
    whole, inverse = fit.terminal_penalized_curvature, fit.terminal_pseudo_inverse()
    held, across = np.searchsorted(at, layout.held), np.array(whole[:, at])
    if fit.held is not None:
        across[:, held], across[list(layout.held)] = fit.held[1], fit.held[1][at].T
    keeps = np.all(np.diag(across[at]) * inverse.diagonal()[at] < _INFLATED)
    if keeps or isinstance(whole, Arrow) or fit.coefficient_face is not None:
        found, across[at] = across[at], 0.0
        found = found - across.T @ (without(inverse, at) @ across)
    else:
        found = _following(whole, across, at)
    if layout.held_bend is not None:
        found[np.ix_(held, held)] += layout.held_bend[0]
    return 0.5 * (found + found.T)


def _open_rows(
    state: PredictorState,
    parameter: Any,
    moves: NDArray[np.float64],
    curvature: NDArray[np.float64],
    eta: NDArray[np.float64],
    near: NDArray[np.bool_],
    read: bool,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return ``(open_rows, flat_rows)`` for training rows without an estimate or without curvature.

    Rows in ``near`` are judged on the link against ``LOOSE_END``. Other rows are judged only
    when ``read`` is true, against ``1 / _NO_INFORMATION``. Spread parameters are judged on their
    logarithm at the estimate and one standard error up the link, so a lower support bound
    neither inflates a valid standard error nor hides a missing estimate.
    """
    unit = np.ones(len(eta))
    if is_spread(parameter):
        unit = np.abs(state.link.deriv_inverse(eta) / state.link.inverse(eta))
    flat, variance = np.zeros(len(eta), dtype=np.bool_), np.zeros(len(eta))
    # A unit vector in ``moves`` changes any row's link by at most sqrt(len(curvature)).
    enough = max(_NO_INFORMATION * max(1.0, np.max(unit)) ** 2, np.any(near) / LOOSE_END**2)
    if np.linalg.eigvalsh(curvature)[0] >= enough * len(curvature):
        return flat, flat
    # Generalised eigenproblem per mean-square link change (solved by whitening): axes are
    # coding-invariant and separate thin levels from healthy ones. Collinear columns are dropped.
    shares, axes = np.linalg.eigh(link_products(state, moves, np.full(len(eta), 1.0 / len(eta))))
    axes = axes[:, shares > UNMOVED] / np.sqrt(shares[shares > UNMOVED])
    # Zero columns (such as a parameter that is all offset) move no row, leaving nothing to judge.
    if not axes.size:
        return flat, flat
    values, vectors = np.linalg.eigh(axes.T @ curvature @ axes)
    vectors = axes @ vectors
    hidden = len(eta) * np.finfo(np.float64).eps * np.max(np.abs(values))
    for axis in np.flatnonzero(values < enough * len(eta) * len(values)):
        change = predictor_values(state, moves @ vectors[:, axis])
        if values[axis] > hidden:
            variance += change**2 / values[axis]
        else:
            # Non-positive or rounding-hidden curvature means no peak; rows moving by at most a
            # tenth of the largest change along this axis follow only by a trace and stay healthy.
            flat |= change**2 > max(_TRACE * np.max(change**2), UNMOVED)
    away = flat | (variance * unit**2 * _NO_INFORMATION > 1.0)
    if is_spread(parameter):
        # On a lower support bound the logarithm is flat, so its local variance looks small
        # whatever the data say. Checking one standard error up the link catches missing estimates.
        with np.errstate(over="ignore"):
            above = state.link.inverse(eta + np.sqrt(variance)) / state.link.inverse(eta)
        away |= np.log(above) ** 2 * _NO_INFORMATION > 1.0
    return np.where(near, flat | (variance > LOOSE_END**2), read & away), flat


def _lone(
    family: DistributionalFamily,
    layout: StackedLayout,
    fit: DenseSolverResult,
    response: NDArray[np.float64],
    plan: Any,
    loose: NDArray[np.bool_],
    ended: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Return full-rank first-parameter directions without a usable standard error, by column.

    Combines directions moving only ``ended`` limit rows with directions set by a single
    ``loose`` observation whose spread ran off. Loose rows are weighted by their own
    first-parameter curvature (so hurdle zeros and uninformative censored rows contribute zero,
    and frequency weight ``k`` counts as ``k`` observations); any row with leverage above
    ``_ALONE`` per observation yields its coefficient response direction, which moves no other
    informative row.
    """
    level, at = layout.predictors[0], np.flatnonzero(loose)
    moves = _unit_moves(level, np.flatnonzero(unpenalised(layout)[level.coefficient_slice]))
    found = moves @ moving_only(level, moves, ended)[0]
    if not at.size:
        return found
    assert fit.theta is not None and fit.eta is not None
    natural = family.evaluate_natural(
        response[at], fit.theta[at], plan.take(at), derivative_order=2
    )
    links = tuple(state.link for state in layout.predictors)
    moved = transform_natural_derivatives(natural, fit.eta[at], links, theta=fit.theta[at])
    weight = np.zeros(len(loose))
    weight[at] = moved.curvature_packed[:, 0]
    ways = moves @ moving_only(level, moves, loose)[0]
    values, vectors = np.linalg.eigh(link_products(level, ways, weight))
    ways = ways @ (vectors[:, values > 0.0] / np.sqrt(values[values > 0.0]))
    change = np.array([predictor_values(level, way)[at] for way in ways.T]).reshape(-1, len(at))
    share = weight[at] * np.sum(change**2, axis=0)
    alone = share > _ALONE * plan.weights.geometry_values[at]
    return np.hstack((found, ways @ change[:, alone]))


def _bounded(family: DistributionalFamily, layout: StackedLayout) -> NDArray[np.bool_]:
    """Return a boolean mask over ``held`` for parameters with a finite upper support bound."""
    columns = [
        state.coefficient_slice
        for state, parameter in zip(layout.predictors, family.parameters, strict=True)
        if parameter.support.upper is not None
    ]
    return np.array([any(own.start <= at < own.stop for own in columns) for at in layout.held])


def lacks_a_peak(
    family: DistributionalFamily, layout: StackedLayout, fit: DenseSolverResult
) -> bool:
    """Return whether the profile likelihood at ``fit`` lacks positive curvature in a bounded parameter.

    Checked for upper-bounded parameters, which ``informed`` judges only near a limit. Numerically zero
    eigenvalues from collinear columns are ignored.
    """
    own, moves = _bounded(family, layout), layout.held_moves
    if not np.any(own):
        return False
    assert moves is not None
    curvature = held_response(layout, fit, determinant_inverse(layout, fit))[2]
    values = np.linalg.eigvalsh((moves.T @ curvature @ moves)[np.ix_(own, own)])
    rounding = len(values) * np.finfo(np.float64).eps * np.max(np.abs(values))
    return bool(np.any(values[np.abs(values) > rounding] < _NO_INFORMATION))


def largest_change(layout: StackedLayout, held: NDArray[np.float64]) -> float:
    """Return the largest link change across training rows induced by ``held`` (1.0 if zero)."""
    move = np.zeros(layout.n_coefficients)
    move[list(layout.held)] = held
    changes = (
        np.max(np.abs(predictor_values(state, move[state.coefficient_slice])))
        for state in layout.predictors
        if np.any(move[state.coefficient_slice])
    )
    return max(map(float, changes), default=0.0) or 1.0


def held_step(
    layout: StackedLayout,
    directions: NDArray[np.float64],
    gradient: NDArray[np.float64],
    curvature: NDArray[np.float64],
    coupling: NDArray[np.float64],
    follows: NDArray[np.float64],
) -> HeldStep:
    """Build a ``HeldStep`` from criterion ``gradient``, ``curvature`` and smoothing ``coupling``.

    Solves the generalised eigenproblem for ``curvature`` against ``held_metric``
    in ``held_moves`` coordinates and drops numerically zero directions. Along
    negative-curvature axes the step descends ``gradient`` without coupling to
    the smoothing parameters ``rho``.
    """
    moves = layout.held_moves
    assert moves is not None
    scaled = moves.T @ curvature @ moves
    # Let non-finite entries pass through so the subsequent trial fit rejects them.
    values, vectors = eigh(scaled, layout.held_metric, check_finite=False)
    sizes = np.linalg.norm(vectors, axis=0)
    values, vectors = values / sizes**2, vectors / sizes
    # Drop collinear or zero-curvature directions so they take no step.
    seen = np.abs(values) > len(values) * np.finfo(np.float64).eps * np.max(np.abs(values))
    values, axes = np.where(seen, values, np.inf), moves @ vectors
    # Unit vectors in ``moves`` can induce tiny link changes (for example on a factor's reference
    # level); rescale axes with a large step or low information to unit maximum link change.
    long = np.abs(axes.T @ gradient) > _LONGEST_STEP * np.abs(values)
    for at in np.flatnonzero(long | (np.abs(values) < _NO_INFORMATION)):
        unit = largest_change(layout, axes[:, at])
        axes[:, at] /= unit
        values[at] /= unit**2
    along, sizes = axes.T @ gradient, np.abs(values)
    with np.errstate(divide="ignore", invalid="ignore"):
        steps = np.where(along == 0.0, 0.0, -along / sizes)
    steps = np.clip(steps, -_LONGEST_STEP, _LONGEST_STEP)
    # Zero out boundary axes with negligible information and criterion gain to prevent round-off drift.
    idle = (sizes < _NO_INFORMATION) & (np.abs(along * steps) < _LEAST_STEP**2)
    steps, values = np.where(idle, 0.0, steps), np.where(idle, np.inf, values)
    length = float(np.sqrt(np.abs(along) @ np.abs(steps)))
    step = axes @ steps
    response = -(axes / np.where(values > 0.0, values, np.inf)) @ (axes.T @ coupling.T)
    reduction = -coupling @ response
    reduction = 0.5 * (reduction + reduction.T)
    scale = bool(layout.held_scales)
    return HeldStep(
        axes, directions, step, response, gradient, length, reduction, follows, curvature, scale
    )


__all__ = [
    "HeldPace",
    "HeldStep",
    "bent_link",
    "determinant_inverse",
    "held_log_determinant",
    "held_response",
    "held_step",
    "lacks_a_peak",
    "largest_change",
    "least_held_step",
    "slopes_left",
]
