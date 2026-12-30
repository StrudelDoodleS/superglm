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
informed subspaces for the final covariance refit; ``held_log_determinant``
extracts the held columns' share of ``log|H|`` from an unheld fit; and
``lacks_a_peak`` flags bounded parameters whose likelihood needs the
criterion's curvature at refit.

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

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh

from superglm.distributional.family import DistributionalFamily, ParameterSpec
from superglm.distributional.layout import (
    PredictorState,
    StackedLayout,
    _link_moves,
    link_products,
    predictor_values,
)
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.solver import DenseSolverResult
from superglm.solvers._structured.arrow import Matrix, without

# Maximum Newton step for a held coefficient, measured on the link scale.
_LONGEST_STEP = 2.0
# Minimum held step taken at the default reml_tol, in local standard errors (scaled by least_held_step).
_LEAST_STEP = 0.001
# Information threshold (variance > 10, link-scale SE > sqrt(10)) below which an unbounded held
# coefficient is treated as at its limit. Near a flat limit l(t) ≈ a + b*exp(-t) - c*exp(-2t)
# (b, c > 0), the information at a finite peak is twice its log-likelihood gain over the limit,
# so 0.1 corresponds to at most 0.05 log-likelihood units above the limit.
_NO_INFORMATION = 0.1
# Floor on curvature per squared maximum row link change when estimating per-row variance:
# prevents rows with link change under a tenth of the maximum from being flagged unestimated.
_NONE_AT_ALL = 0.01 * _NO_INFORMATION
# Minimum weighted mean-square link change (unit max change) considered nonzero; ten times
# the base ridge in ``_link_moves``.
_UNMOVED = 1e-9
# Relative margin above a family's lower scale bound below which the scale is treated as at its floor.
_AT_FLOOR = 0.01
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
    for q, state, at, _ in _scales(layout):
        link: Any = state.link  # The Link protocol leaves deriv2_inverse optional.
        own = eta[:, q]
        first = link.deriv_inverse(own)
        if np.any((j := first / link.inverse(own)) != 1.0):
            weights = slopes[:, q] * (link.deriv2_inverse(own) / first - j)
            if np.any(np.abs(weights) > _BENT * j**2):
                moves = directions[state.coefficient_slice][:, at]
                found[np.ix_(at, at)] = link_products(state, moves, weights)
    return found


def _scales(
    layout: StackedLayout, columns: NDArray[np.bool_] | None = None
) -> Iterator[tuple[int, PredictorState, NDArray[np.intp], NDArray[np.intp]]]:
    """Yield ``(predictor_index, state, held_positions, local_columns)`` for held spread columns.

    When ``columns`` is given, it replaces ``layout.of_scale`` as the boolean mask over ``held``.
    """
    held, chosen = np.array(layout.held), layout.of_scale if columns is None else columns
    for q, state in enumerate(layout.predictors):
        own = np.arange(state.coefficient_slice.start, state.coefficient_slice.stop)
        at = np.flatnonzero(chosen & np.isin(held, own))
        if at.size:
            yield q, state, at, held[at] - own[0]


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

    for q, state, _, _ in _scales(layout):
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
    held: HeldStep | None = None,
) -> StackedLayout:
    """Return ``layout`` with terminal ``held_slopes``, ``held_bend`` and ``held_informed`` for ``fit``.

    For an interior held coefficient, records its raw penalised-likelihood score so
    that refitting with the tilted objective keeps ``fit`` stationary. When ``held``
    is given (the step read at ``fit``), records ``held_bend`` as the excess of
    ``held.curvature`` over the profile likelihood curvature and derives
    ``held_informed`` from that curvature. For a parameter with no finite upper
    support bound, marks a column ``nan`` when its uncentred or centred unit-link
    information falls below ``_NO_INFORMATION``, or for an intercept when its
    residual variance at both zero inputs and input means exceeds
    ``1 / _NO_INFORMATION``. Bounded-support parameters rely on wall checks and are
    never marked ``nan``; held scales and precisions likewise stay finite and have
    unestimated directions handled through ``informed``.
    """
    _, _, curvature = held_response(layout, fit, determinant_inverse(layout, fit))
    bend = None
    moves = layout.held_moves
    assert moves is not None
    # Omit the anchor where the criterion curves materially downwards, avoiding indefinite
    # refit curvature. Rounding on badly scaled columns can leave a small negative eigenvalue.
    if (
        held is not None
        and np.linalg.eigvalsh(moves.T @ held.curvature @ moves)[0] > -_NO_INFORMATION
    ):
        curvature, bend = held.curvature, held.curvature - curvature
    slopes = fit.terminal_score[list(layout.held)] if fit.held is None else fit.held[0]
    # A column's own diagonal sees only its rows; the centred move also sees the intercept's rows.
    own = np.diag(curvature) * np.diag(moves) ** 2
    centred = moves.T @ curvature @ moves
    at_limit = np.minimum(own, np.diag(centred)) < _NO_INFORMATION
    # A factor's reference level has no indicator column, so its loss shows up in intercept variance.
    # Invert in centred move coordinates so large-origin columns (such as dates) do not mask others.
    seen = ~at_limit
    at_means = np.linalg.pinv(centred * np.outer(seen, seen), hermitian=True)
    variance = moves @ at_means @ moves.T
    unknown = np.minimum(np.diag(variance), np.diag(at_means)) * _NO_INFORMATION > 1.0
    at_limit |= unknown & np.isin(
        layout.held, [state.intercept_index for state in layout.predictors]
    )
    spreads = _spreads(family, layout)
    at_limit &= ~(_bounded(family, layout) | spreads)
    # Where the level consumes roughly half the rows, the likelihood lacks a peak in the scale;
    # ``held_bend`` anchors the covariance refit at ``fit`` with the criterion's information.
    # Without ``held``, derivatives could not be formed so no bend or informed projection is set.
    return replace(
        layout,
        held_slopes=tuple(np.where(at_limit, np.nan, slopes).tolist()),
        held_bend=None if bend is None else (bend, fit.coefficients[list(layout.held)]),
        held_informed=None
        if bend is None and layout.held_scales
        else informed(family, layout, fit, curvature, spreads),
    )


def informed(
    family: DistributionalFamily,
    layout: StackedLayout,
    fit: DenseSolverResult,
    curvature: NDArray[np.float64],
    spreads: NDArray[np.bool_],
) -> NDArray[np.float64] | None:
    """Return the projection onto data-informed held directions, or ``None`` if all are informed.

    Evaluated across the ``spreads`` columns of ``held`` (scales and precisions). A row's
    scale or precision is unestimated when the variance of its log value — or, near a
    family's lower support bound, the variance of the link itself — exceeds
    ``1 / _NO_INFORMATION``. Directions in the null space of the informed rows'
    design columns affect only unestimated rows regardless of factor coding.
    Projecting those directions out orthogonally in ``held_metric`` holds
    unestimated rows fixed while leaving every informed row's link move unchanged.
    """
    found, eta = np.eye(len(layout.held)), fit.eta
    assert eta is not None and layout.held_moves is not None and layout.held_metric is not None
    for q, state, at, columns in _scales(layout, spreads):
        its = np.ix_(at, at)
        moves, metric = layout.held_moves[its], layout.held_metric[its]
        scale, lower = state.link.inverse(eta[:, q]), family.parameters[q].support.lower or 0.0
        unit = np.abs(state.link.deriv_inverse(eta[:, q]) / scale)
        unit[scale - lower < _AT_FLOOR * scale] = 1.0
        values, vectors = np.linalg.eigh(moves.T @ curvature[its] @ moves)
        variance = np.zeros(state.design.n)
        # A unit vector in ``moves`` changes any row's link by at most sqrt(len(at)).
        for axis in np.flatnonzero(values < _NO_INFORMATION * len(at) * np.max(unit) ** 2):
            own = np.zeros(state.coefficient_slice.stop - state.coefficient_slice.start)
            own[columns] = moves @ vectors[:, axis]
            change = (unit * predictor_values(state, own)) ** 2
            if (largest := float(np.max(change))) > _UNMOVED:
                variance += change / max(values[axis], _NONE_AT_ALL * largest)
        known = variance * _NO_INFORMATION <= 1.0
        if known.all():
            continue
        lost = np.eye(len(at))
        if known.any():
            beside, products = _link_moves(state, columns, known.astype(np.float64))
            shares, vectors = np.linalg.eigh(products)
            lost = np.linalg.solve(moves, beside @ vectors[:, shares < _UNMOVED])
        # Directions changing no row at all are collinear columns, not unestimated scales;
        # use an absolute threshold because one unestimated row has a small share among many.
        shares, vectors = np.linalg.eigh(lost.T @ metric @ lost)
        lost = lost @ (vectors / np.sqrt(np.maximum(shares, _UNMOVED)))[:, shares > _UNMOVED]
        kept, back = np.eye(len(at)) - lost @ lost.T @ metric, np.linalg.inv(moves)
        # Zero out columns left nonzero by rounding alone so they register as dropped.
        gone = np.max(np.abs(kept @ back), axis=0) < _UNMOVED * np.max(np.abs(back), axis=0)
        found[its] = np.where(gone, 0.0, moves @ kept @ back)
    return None if np.array_equal(found, np.eye(len(found))) else found


def _held_of(
    family: DistributionalFamily, layout: StackedLayout, chosen: Callable[[ParameterSpec], bool]
) -> NDArray[np.bool_]:
    """Return a boolean mask over ``held`` for parameters accepted by ``chosen``."""
    columns = [
        state.coefficient_slice
        for state, parameter in zip(layout.predictors, family.parameters, strict=True)
        if chosen(parameter)
    ]
    return np.array([any(own.start <= at < own.stop for own in columns) for at in layout.held])


def _bounded(family: DistributionalFamily, layout: StackedLayout) -> NDArray[np.bool_]:
    """Return a boolean mask over ``held`` for parameters with a finite upper support bound."""
    return _held_of(family, layout, lambda parameter: parameter.support.upper is not None)


def _spreads(family: DistributionalFamily, layout: StackedLayout) -> NDArray[np.bool_]:
    """Return a boolean mask over ``held`` for scales and precisions (which diverge on scatter-free rows)."""
    return layout.of_scale | _held_of(family, layout, lambda own: own.role == "precision")


def lacks_a_peak(
    family: DistributionalFamily, layout: StackedLayout, fit: DenseSolverResult
) -> bool:
    """Return whether the profile likelihood at ``fit`` lacks positive curvature in a bounded parameter.

    Checked for upper-bounded parameters that ``slopes_left`` never marks as
    ``nan``. Numerically zero eigenvalues from collinear columns are ignored.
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
