"""A family's law as tables the browser interpolates, made from the family's own maths.

The browser has closed-form maths for a few families. Every other scalar family
with a cdf and a quantile is drawn from :func:`law_tables`, which the server builds
from the family's ``quantile`` and its log likelihood; a count law is drawn from
:func:`count_tables`, or from :func:`count_groups` where its counts run high, and a
readout's mean and spread come from :func:`law_moments`.

Method
------
A table is a monotone cubic Hermite interpolant of the inverse cdf, with the
density giving the knot slopes, refined until its checks pass: HINV
(Hörmann and Leydold, *Continuous random variate generation by fast numerical
inversion*, ACM TOMACS 13(4), 2003), the method of SciPy's
``NumericalInverseHermite``. It differs in four ways.

- Coordinates. The table maps ``u = logit p'`` to the axis coordinate ``T``: log10
  of the quantile on a ``"log10"`` axis, the quantile itself on a ``"linear"`` one.
  ``p'`` is the chance below an amount within the law above an atom at zero, so
  ``p = zero + (1 - zero) p'``. A power-law tail is a straight line in these
  coordinates, and an error in ``u`` is the relative error of the tail chance
  ``min(p', 1 - p')``, which is how a small chance is printed.
- Slopes. ``dT/du = (1 - zero) p'(1 - p') / f(Q)``, divided by ``Q ln 10`` on log10,
  where ``f`` is the family's density from :func:`log_density`, the kernel the fit
  evaluates. Each knot's slope is then scaled by the smaller
  ``tau = min(1, 3 / sqrt(alpha^2 + beta^2))`` of its two intervals, where ``alpha``
  and ``beta`` are an interval's end slopes over its secant. Every interval then
  meets Fritsch and Carlson's sufficient condition ``alpha^2 + beta^2 <= 9``, so
  every piece is monotone (Fritsch and Carlson, *Monotone piecewise cubic
  interpolation*, SIAM J. Numer. Anal. 17(2), 1980). The table carries the limited
  slopes, so the browser evaluates the interpolant that was checked here.
- Error. At a checked point the family gives the true ``T`` and slope, and the
  interpolant misses ``T`` by ``|dT|``. The error there is the larger of the
  quantile's relative error, ``|dT| ln 10`` on log10 and ``|dT| / max(|Q|, iqr)`` on
  linear (``iqr`` is the row's ``T(u=1) - T(u=-1)``), and the error in ``u``,
  ``|dT| / (dT/du)``.
- Checked points. HINV checks an interval at its midpoint, where a cubic
  Hermite's error peaks for a smooth ``T``. A law with several modes can peak away
  from it (a Tweedie law of power 1.06 by 18 times), so each interval is checked at
  its midpoint and both quarter points, and its error is the largest of the three.
  An interval whose error is above the tolerance is split at its midpoint, at most
  ``MAX_SPLITS`` times below the base step; its quarter points are its halves'
  midpoints, so they are not evaluated again.

The table spans one in a million either way: its ``BASE_KNOTS`` base knots are
evenly spaced on ``[-U_LIMIT, U_LIMIT]`` with ``U_LIMIT = logit(1 - 1e-6)``, a
step of 0.987, and every interval is checked. A chance beyond either end prints as
"<0.0001%" or "100.0%" whatever its value, so nothing printed needs more. The
browser pins a typed percentile into ``[1e-6, 1 - 1e-6]`` of the whole law, and
extrapolates the table linearly in ``u`` past its ends, for a chance out there and
for the one typed percentile that reaches it: one within ``1e-6 (1 - zero)`` above
an atom, where ``p'`` is below 1e-6. The far tails would also be
the dearest knots: a family may invert its log survival function there, as the
Tweedie does at about 3.7 ms a point. A point is not a knot when its
quantile is not finite, or is below the smallest normal float64 on log10 (where it
has lost relative precision), or when its slope is not finite and positive, or
when its quantile does not lie strictly above the knots before it. The table then
covers the knots the family can represent, and the browser extrapolates past its
ends. An interval with a checked point that is not a knot, or whose error float64
cannot represent, is left unchecked, and the table counts those as
``unchecked``, with the base knots past its ends whose amount the family refuses
or float64 cannot hold. An amount below float64's range is not counted: it reads
as 0 either way. A point whose evaluation the family refuses is not a knot, and
the refusal does not reach the other points or rows. A row has empty lists when
its parameters lie outside the family's support, when the family refuses the law
at its median (parameters each in range can together describe no law), or when it
has fewer than two knots.

Rows are tabulated independently; batching them makes one ``quantile`` and one
log-likelihood call per round. Splitting stops after ``MAX_SPLITS`` rounds, which
bounds a row at 29 base knots plus ``(2**MAX_SPLITS - 1)`` for each of its 28 base
intervals, 3585 knots.

Bound
-----
Every checked interval of a returned table has an error of at most ``tolerance``
at its midpoint and quarter points, unless ``MAX_SPLITS`` ran out first, and the
table reports its largest checked error as ``error``. Between them the error is
that of a cubic Hermite, so ``tests/test_editor_lss_laws.py`` holds every family's
law, including multimodal Tweedie laws, at 15 interior points of every interval,
to ``2 * TOLERANCE``: the quantile against
``family.quantile``, and ``|logit F'(Q) - u|`` against ``family.cdf``; a two-bump
law stands in for a density that all but vanishes between modes. 2e-4 is below
every printed half-step. An amount printed to 3 significant figures has a
half-step of 5e-4 relative; a chance of 1% or more printed to 0.1 percentage point
has 5e-4 absolute, and a 2e-4 error in a tail of at most 0.25 is 5e-5 absolute; a
smaller chance printed to 2 significant figures has 5e-3 relative. Columns that
are drawn and never printed use ``DRAWING_TOLERANCE``. The density the table
implies, ``(1 - zero) p'(1 - p') / T'(u)`` in the axis coordinate, is the derivative
of the interpolated cdf, so a curve and its chances come from one interpolant; the
tests hold it to 1e-2 relative of the family's density.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import scipy.linalg  # noqa: F401  (scipy.special enters it; tests/test_import_compat.py)
from numpy.typing import NDArray
from scipy.special import expit, log_expit

from superglm.distributional.family import (
    COMPLETE_OBSERVATION,
    CoefficientOfVariationFamily,
    DefaultPredictionFamily,
    VarianceFamily,
    point_masses,
)
from superglm.distributional.weights import WeightContract, resolve_likelihood_weights

Scale = Literal["log10", "linear"]

# The target of a table whose numbers are printed; see the module's Bound.
TOLERANCE = 1e-4
# The target of a table that is drawn and never printed.
DRAWING_TOLERANCE = 1e-3
# Knots reach u = ±U_LIMIT = logit(1 - 1e-6): a chance beyond prints as "<0.0001%"
# or "100.0%".
U_LIMIT = float(np.log(1e6 - 1.0))
# The base knots, evenly spaced on [-U_LIMIT, U_LIMIT].
BASE_KNOTS = 29
MAX_SPLITS = 7
# The count bars reach 12 and ask for one more.
COUNT_REACH = 13
# Bars of one count each stand where they hold all but this chance of every law: what they leave
# out is then shorter than the 1% line of the plot's chance axis.
_COUNT_MISSED = 0.01
# Grouped counts run between each end's 1 in 10,000 quantile, where the amount plots end too, in
# this many equal round steps or fewer (one more where the first is moved down to a round count),
# which leaves each bar about 20 px in a 1,000 px wide page.
_COUNT_TAIL = 1e-4
_COUNT_STEPS = 20

_LN10 = math.log(10.0)
_BELOW_ONE = np.nextafter(1.0, 0.0)
_TINY = np.finfo(np.float64).tiny
# A law whose middle lies past this has a square past float64: its variance overflows whether or
# not it is finite.
_SQUARE_LIMIT = math.sqrt(np.finfo(np.float64).max)
_BASE_U = np.linspace(-U_LIMIT, U_LIMIT, BASE_KNOTS)
# What a family raises for parameters or a point it cannot evaluate, as ``row_law`` reads it: each
# parameter is checked against its own support first, so the refusal is of the law or the point.
_REFUSALS = (ValueError, ArithmeticError)
# A refused batch of at most this many points is tried point by point.
_ONE_BY_ONE = 8
# Where each interval is checked, as fractions of its width.
_CHECKED_AT = np.array([0.25, 0.5, 0.75])


def amount_scale(family: Any) -> Scale:
    """Return ``"log10"`` for non-negative unbounded amounts, else ``"linear"`` (including shares bounded above)."""
    support = getattr(family, "response_support", None)
    lower = getattr(support, "lower", None)
    upper = getattr(support, "upper", None)
    if lower is not None and lower >= 0 and upper is None and not draws_counts(family):
        return "log10"
    return "linear"


def draws_amounts(family: Any) -> bool:
    """Return whether ``family`` supports continuous law tables (CDF and quantile, not counts).

    Count families are drawn as discrete probability bars instead.
    """
    capabilities = family.capabilities
    return bool(capabilities.cdf and capabilities.quantile) and not draws_counts(family)


def draws_counts(family: Any) -> bool:
    """Whether the family declares that its response is a count."""
    return getattr(family, "count_response", False) is True


def hermite(u0, u1, t0, t1, d0, d1, x) -> NDArray[np.float64]:
    """The cubic Hermite on ``[u0, u1]`` through ``t0``, ``t1`` with end slopes ``d0``, ``d1``."""
    h = np.subtract(u1, u0)
    s = (np.asarray(x, dtype=np.float64) - u0) / h
    r = 1.0 - s
    return (
        (1.0 + 2.0 * s) * r * r * t0
        + s * r * r * h * d0
        + s * s * (3.0 - 2.0 * s) * t1
        - (s * s * r * h * d1)
    )


def log_density(family: Any, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """The family's log likelihood of ``y`` per row of ``theta``, at unit prior weight.

    It is the fit's own kernel, bound for complete observations and evaluated at
    order zero: a density for a continuous law, a probability for a count. A point
    the family marks invalid is NaN.
    """
    response = np.asarray(y, dtype=np.float64).reshape(-1)
    if response.size == 0:
        return np.empty(0)
    weights = resolve_likelihood_weights(
        None, n_observations=len(response), contract=WeightContract("prior")
    )
    plan = family.bind_likelihood(response, weights, COMPLETE_OBSERVATION)
    evaluation = family.evaluate_natural(
        response, np.asarray(theta, dtype=np.float64), plan, derivative_order=0
    )
    values = np.array(evaluation.reported_log_likelihood, dtype=np.float64)
    if evaluation.valid is not None:
        values[~np.asarray(evaluation.valid, dtype=bool)] = np.nan
    return values


def _refusals_as_nan(
    call: Callable[[NDArray], object], size: int, order: NDArray[np.intp] | None = None
) -> NDArray[np.float64]:
    """``call(positions)`` at every position, NaN where the family refuses the point.

    A family refuses a whole batch for any one point it cannot represent and says
    no more, so every refused point costs at least one call of its own. A refused
    batch is halved, taking its points in ``order``, until each refusal stands
    alone; a refused batch of at most ``_ONE_BY_ONE`` points is tried point by
    point. Refusals cluster in a far tail, so ordering the points by ``u`` keeps
    them together: ``k`` refusals in one cluster of ``n`` points cost about
    ``2 log2(n) + 1.5 k`` calls, where halving them scattered costs
    ``2 k log2(n / k)``.
    """

    def run(positions: NDArray[np.intp]) -> NDArray[np.float64]:
        try:
            return np.asarray(call(positions), dtype=np.float64).reshape(len(positions))
        except _REFUSALS:
            if len(positions) == 1:
                return np.full(1, np.nan)
            if len(positions) <= _ONE_BY_ONE:
                return np.concatenate([run(positions[i : i + 1]) for i in range(len(positions))])
            half = len(positions) // 2
            return np.concatenate([run(positions[:half]), run(positions[half:])])

    if not size:
        return np.empty(0)
    positions = np.arange(size) if order is None else np.asarray(order, dtype=np.intp)
    values = np.empty(size)
    # A result past float64 is read here as no value, so it needs no warning.
    with np.errstate(all="ignore"):
        values[positions] = run(positions)
    return values


def _in_support(family: Any, theta: NDArray[np.float64]) -> NDArray[np.bool_]:
    parameters = family.parameters
    if theta.ndim != 2 or theta.shape[1] != len(parameters):
        raise ValueError(f"theta must have shape (n, {len(parameters)}); got {theta.shape}")
    usable = np.all(np.isfinite(theta), axis=1)
    for index, spec in enumerate(parameters):
        usable &= spec.support.contains(theta[:, index])
    if hasattr(family, "has_law") and np.any(usable):
        with np.errstate(all="ignore"):
            usable[usable] = family.has_law(theta[usable])
    return usable


def _at_every(call: Callable, values: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """``call(value, row)``, a column per value and a row per row of ``theta``; NaN where refused."""
    value, row = np.tile(values, len(theta)), np.repeat(theta, len(values), axis=0)
    read = _refusals_as_nan(lambda keep: call(value[keep], row[keep]), len(value))
    return read.reshape(len(theta), len(values))


def _middle(family: Any, theta: NDArray[np.float64]) -> NDArray[np.float64]:
    """Each row's quartiles and median, ``(n, 3)``, NaN where the family refuses the row's law."""
    return _at_every(family.quantile, np.array([0.25, 0.5, 0.75]), theta)


def _atom_mass(family: Any, theta: NDArray[np.float64]) -> NDArray[np.float64]:
    """``P(Y = 0)`` per row; NaN where the family refuses the row."""

    def mass(positions: NDArray[np.intp]) -> NDArray:
        rows = theta[positions]
        at = np.zeros(len(rows))
        return np.asarray(family.cdf(at, rows)) - np.asarray(family.cdf_left_limit(at, rows))

    return np.clip(_refusals_as_nan(mass, len(theta)), 0.0, 1.0)


def _masses(family: Any, theta: NDArray[np.float64], *, log10: bool) -> NDArray[np.float64]:
    """Return a ``(2, n)`` array of per-row probabilities at 0 and at the upper support bound.

    Reads the zero mass on a log10 axis or on any upper-bounded law, and reads the upper
    mass when the support's upper endpoint carries a point mass.
    """
    masses, masses_at = np.zeros((2, len(theta))), point_masses(family)
    upper = getattr(getattr(family, "response_support", None), "upper", None)
    if 0.0 in masses_at and (log10 or upper is not None):
        masses[0] = _atom_mass(family, theta)
    if upper in masses_at:

        def top(positions: NDArray[np.intp]) -> NDArray:
            rows = theta[positions]
            return 1.0 - np.asarray(family.cdf_left_limit(np.full(len(rows), upper), rows))

        masses[1] = np.clip(_refusals_as_nan(top, len(theta)), 0.0, 1.0)
    return masses


def axis_ends(
    family: Any, theta: NDArray, levels: tuple[float, float], *, scale: Scale
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each row's amounts at the two ``levels``, NaN on a row with no law or no such amount.

    On log10 a law with a point mass at zero is read over its positive part, which is what
    is drawn there: the lower amount is that part's, and the upper one is the whole law's
    unless the mass at zero reaches it, when it is the positive part's. A share bounded above
    is read over the interior strictly between its ends, and the axis is extended to reach
    every endpoint with a point mass.
    """
    theta = np.asarray(theta, dtype=np.float64)
    rows = np.flatnonzero(_in_support(family, theta))
    parameters = theta[rows]
    log10 = scale == "log10"
    zero, top = _masses(family, parameters, log10=log10)
    lower, upper = levels
    at_low = zero + lower * (1.0 - zero - top)
    at_high = np.where(log10 & (zero < upper), upper, zero + upper * (1.0 - zero - top))
    ends = np.full((2, len(theta)), np.nan)
    for end, level in zip(ends, (at_low, at_high), strict=True):
        p = np.minimum(level, _BELOW_ONE)
        end[rows] = _refusals_as_nan(
            lambda keep, p=p: family.quantile(p[keep], parameters[keep]), len(rows)
        )
    if not log10:  # Extend a linear axis to include every point-mass endpoint.
        for mass in point_masses(family):
            ends = np.array([np.minimum(ends[0], mass), np.maximum(ends[1], mass)])
    return ends[0], ends[1]


def _truth(
    family: Any,
    theta: NDArray[np.float64],
    masses: NDArray[np.float64],
    rows: NDArray[np.intp],
    u: NDArray[np.float64],
    log10: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """The axis coordinate and its slope in ``u`` at each ``(row, u)``, and where both are knots.

    Where they are not, the coordinate is ``-inf`` for an amount below float64's range on log10
    and NaN for one the family refuses or float64 cannot hold.
    """
    z, top = masses[:, rows]
    p = np.minimum(z + (1.0 - z - top) * expit(u), _BELOW_ONE)
    parameters = theta[rows]
    by_u = np.argsort(u, kind="stable")
    q = _refusals_as_nan(lambda keep: family.quantile(p[keep], parameters[keep]), len(u), by_u)
    ok = np.isfinite(q) & (q >= _TINY) if log10 else np.isfinite(q)
    log_f = np.full(len(u), np.nan)
    at = by_u[ok[by_u]]
    log_f[at] = _refusals_as_nan(
        lambda keep: log_density(family, q[at[keep]], parameters[at[keep]]), len(at)
    )
    ok &= np.isfinite(log_f)
    underflowed = log10 & (q < _TINY)
    q = np.where(ok, q, 1.0)
    with np.errstate(divide="ignore", over="ignore"):
        log_slope = log_expit(u) + log_expit(-u) + np.log1p(-z - top) - np.where(ok, log_f, 0.0)
        if log10:
            t = np.log10(q)
            slope = np.exp(log_slope - np.log(q)) / _LN10
        else:
            t = q
            slope = np.exp(log_slope)
    ok &= np.isfinite(t) & np.isfinite(slope) & (slope > 0)
    return np.where(ok, t, np.where(underflowed, -np.inf, np.nan)), slope, ok


def _limited_slopes(
    row: NDArray[np.intp], u: NDArray[np.float64], t: NDArray[np.float64], s: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Each knot's slope times the smaller Fritsch-Carlson ``tau`` of its two intervals."""
    tau = np.ones(len(u))
    if len(u) > 1:
        inside = row[:-1] == row[1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            secant = (t[1:] - t[:-1]) / (u[1:] - u[:-1])
            limit = np.where(inside, np.minimum(1.0, 3.0 * secant / np.hypot(s[:-1], s[1:])), 1.0)
        tau[:-1] = np.minimum(tau[:-1], limit)
        tau[1:] = np.minimum(tau[1:], limit)
    return s * tau


def _iqr(u: NDArray[np.float64], t: NDArray[np.float64]) -> float:
    """``T(u=1) - T(u=-1)``, from the kept knots nearest to ``u = -1`` and ``u = 1``."""
    low = int(np.argmin(np.abs(u + 1.0)))
    high = len(u) - 1 - int(np.argmin(np.abs(u[::-1] - 1.0)))
    if high == low:
        low, high = (low, low + 1) if low + 1 < len(u) else (low - 1, low)
    return float(t[high] - t[low])


def _empty_table(zero: float) -> dict:
    return {"zero": zero, "u": [], "t": [], "slope": [], "error": 0.0, "unchecked": 0}


def law_tables(family: Any, theta: NDArray, *, scale: Scale, tolerance: float) -> list[dict]:
    """One table per row of the natural parameters ``theta``, ``(n, k)``.

    Each is ``{"zero", "u", "t", "slope", "error", "unchecked"}``: the atom at zero
    (0.0 without one, or on a linear axis for a law unbounded above), the knots in ``u`` with
    the axis coordinate ``t`` and its slope ``dT/du`` after the monotone limit, the largest
    error checked (0.0 when none was), and how many intervals and end knots could not be
    checked. A law with a point mass at its upper end also carries ``"one"``, that
    probability, with knots spanning the interior strictly between the ends.
    """
    if scale not in ("log10", "linear"):
        raise ValueError(f"scale must be 'log10' or 'linear'; got {scale!r}")
    if not (math.isfinite(tolerance) and tolerance > 0):
        raise ValueError(f"tolerance must be a positive finite number; got {tolerance!r}")
    log10 = scale == "log10"
    theta = np.asarray(theta, dtype=np.float64)
    usable = _in_support(family, theta)
    # A row with no law is refused here once, not at every knot.
    usable[usable] = ~np.isnan(_middle(family, theta[usable])[:, 1])
    n = len(theta)
    masses = np.zeros((2, n))
    if usable.any():
        masses[:, usable] = _masses(family, theta[usable], log10=log10)
        usable &= np.isfinite(masses).all(axis=0)
    masses = np.where(np.isfinite(masses), masses, 0.0)
    zero = masses[0]

    # Base knots: every row at every base u, kept where valid and rising.
    tabled = np.flatnonzero(usable)
    rows = np.repeat(tabled, len(_BASE_U))
    t, s, ok = _truth(family, theta, masses, rows, np.tile(_BASE_U, len(tabled)), log10)
    grid = np.where(ok, t, -np.inf).reshape(len(tabled), len(_BASE_U))
    below = np.maximum.accumulate(grid, axis=1)
    rising = ok.reshape(grid.shape) & (
        grid > np.pad(below[:, :-1], ((0, 0), (1, 0)), constant_values=-np.inf)
    )
    rising &= rising.sum(axis=1, keepdims=True) >= 2
    # Base knots the family refuses or float64 cannot hold, past the first and last that are kept.
    kept_before = np.maximum.accumulate(rising, axis=1)
    kept_after = np.maximum.accumulate(rising[:, ::-1], axis=1)[:, ::-1]
    lost_ends = np.zeros(n, dtype=np.intp)
    lost_ends[tabled] = np.sum(
        np.isnan(t).reshape(grid.shape) & ~(kept_before & kept_after), axis=1
    )
    keep = rising.ravel()
    row, u, t, s = rows[keep], np.tile(_BASE_U, len(tabled))[keep], t[keep], s[keep]
    iqr = np.ones(n)
    if not log10:
        for r in np.unique(row):
            iqr[r] = _iqr(u[row == r], t[row == r])

    # The state of the interval to the right of each knot: the limited slopes it was
    # last checked with, the error recorded then, whether a checked point is no knot,
    # and the truth (t, slope) at its midpoint once known.
    checked = np.full((len(u), 2), np.nan)
    error = np.full(len(u), np.nan)
    unchecked = np.zeros(len(u), dtype=bool)
    centre = np.full((len(u), 2), np.nan)
    for split_round in range(MAX_SPLITS + 1):
        d = _limited_slopes(row, u, t, s)
        current = (checked[:-1, 0] == d[:-1]) & (checked[:-1, 1] == d[1:])
        due = (row[:-1] == row[1:]) & ~unchecked[:-1] & ~current
        j = np.flatnonzero(due)
        if not len(j):
            break
        # The quarter points of every due interval, and the midpoints not yet known.
        x = u[j] + (u[j + 1] - u[j]) * _CHECKED_AT[:, None]
        fresh = np.ones(x.shape, dtype=bool)
        fresh[1] = np.isnan(centre[j, 0])
        x_t, x_s = np.empty(x.shape), np.empty(x.shape)
        x_ok = np.empty(x.shape, dtype=bool)
        x_t[fresh], x_s[fresh], x_ok[fresh] = _truth(
            family, theta, masses, np.broadcast_to(row[j], x.shape)[fresh], x[fresh], log10
        )
        x_t[1, ~fresh[1]], x_s[1, ~fresh[1]] = centre[j[~fresh[1]]].T
        x_ok[1, ~fresh[1]] = True
        ends = np.vstack([t[j], x_t, t[j + 1]])
        ok = np.all(x_ok, axis=0) & np.all(np.diff(ends, axis=0) > 0, axis=0)
        miss = np.abs(hermite(u[j], u[j + 1], t[j], t[j + 1], d[j], d[j + 1], x) - x_t)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if log10:
                quantile_error = miss * _LN10
            else:
                quantile_error = miss / np.maximum(np.abs(x_t), iqr[row[j]])
            e = np.max(np.maximum(quantile_error, miss / x_s), axis=0)
        ok &= np.isfinite(e)
        split = ok & (e > tolerance) & (split_round < MAX_SPLITS)
        passed = ok & ~split
        unchecked[j[~ok]] = True
        error[j[passed]] = e[passed]
        checked[j[passed]] = np.column_stack([d[j[passed]], d[j[passed] + 1]])
        centre[j[ok]] = np.column_stack([x_t[1, ok], x_s[1, ok]])
        if split.any():
            halved = j[split]
            error[halved] = np.nan
            checked[halved] = np.nan
            # A half's midpoint is its parent's quarter point.
            centre[halved] = np.column_stack([x_t[0, split], x_s[0, split]])
            at = halved + 1
            row = np.insert(row, at, row[halved])
            u = np.insert(u, at, x[1, split])
            t = np.insert(t, at, x_t[1, split])
            s = np.insert(s, at, x_s[1, split])
            checked = np.insert(checked, at, np.nan, axis=0)
            error = np.insert(error, at, np.nan)
            unchecked = np.insert(unchecked, at, False)
            centre = np.insert(centre, at, np.column_stack([x_t[2, split], x_s[2, split]]), axis=0)
    d = _limited_slopes(row, u, t, s)

    tables = [_empty_table(float(zero[r])) for r in range(n)]
    starts = np.searchsorted(row, np.arange(n + 1))
    for r in np.unique(row):
        part = slice(starts[r], starts[r + 1])
        recorded = error[part][np.isfinite(error[part])]
        tables[r] = {
            "zero": float(zero[r]),
            "u": u[part].tolist(),
            "t": t[part].tolist(),
            "slope": d[part].tolist(),
            "error": float(recorded.max()) if len(recorded) else 0.0,
            "unchecked": int(unchecked[part].sum() + lost_ends[r]),
        }
    if any(mass > 0.0 for mass in point_masses(family)):
        for r, table in enumerate(tables):
            table["one"] = float(masses[1, r])
    return tables


def count_tables(family: Any, theta: NDArray) -> list[dict]:
    """``{"pmf", "sf"}`` per row: ``P(Y = k)`` and ``P(Y >= k)`` for ``k`` in ``0..COUNT_REACH``.

    The probabilities are the family's own log likelihood at each count; a count it
    cannot evaluate has probability 0. A row whose parameters lie outside the
    family's support has empty lists.
    """
    theta = np.asarray(theta, dtype=np.float64)
    usable = np.flatnonzero(_in_support(family, theta))
    counts = np.arange(COUNT_REACH + 1, dtype=np.float64)
    y = np.tile(counts, len(usable))
    parameters = np.repeat(theta[usable], len(counts), axis=0)
    log_pmf = _refusals_as_nan(
        lambda keep: log_density(family, y[keep], parameters[keep]),
        len(y),
        np.argsort(y, kind="stable"),
    )
    # NaN and +inf are no probability; -inf is probability 0.
    pmf_rows = np.where(log_pmf < np.inf, np.exp(log_pmf), 0.0)
    tables: list[dict] = [{"pmf": [], "sf": []} for _ in range(len(theta))]
    for r, row_pmf in zip(usable, pmf_rows.reshape(len(usable), len(counts)), strict=True):
        pmf = row_pmf.tolist()
        tables[r] = {
            "pmf": pmf,
            "sf": [max(0.0, 1.0 - math.fsum(pmf[:k])) for k in range(len(pmf))],
        }
    return tables


def count_groups(family: Any, theta: NDArray) -> tuple[NDArray, NDArray] | None:
    """Return ``(edges, chance)``, the counts in groups to draw the rows of ``theta`` in, or ``None``.

    Group ``i`` holds the counts from ``edges[i]`` to ``edges[i + 1] - 1``, and ``chance[r, i]``
    is row ``r``'s chance of it, 0 for a row with no law. ``None`` where counts 0 to 12 hold
    nearly all of every law, where no law has finite end quantiles, and for a family without a
    cdf and a quantile.
    """
    if not (family.capabilities.cdf and family.capabilities.quantile):
        return None
    usable = _in_support(family, theta)
    laws = theta[usable]
    if not np.any(_at_every(family.cdf, np.array([COUNT_REACH - 1.0]), laws) < 1.0 - _COUNT_MISSED):
        return None
    ends = _at_every(family.quantile, np.array([_COUNT_TAIL, 1.0 - _COUNT_TAIL]), laws)
    low, high = np.fmin.reduce(ends[:, 0]), np.fmax.reduce(ends[:, 1])
    if not np.isfinite(high - low):
        return None
    least = (high + 1.0 - low) / _COUNT_STEPS
    power = 10.0 ** math.floor(math.log10(least))
    width = max(2.0, min(m * power for m in (1, 2, 5, 10) if m * power >= least))
    start = low // width * width
    edges = start + width * np.arange((high - start) // width + 2.0)
    below = _at_every(family.cdf, np.maximum(edges - 1.0, 0.0), laws)
    chance = np.zeros((len(theta), len(edges) - 1))
    chance[usable] = np.nan_to_num(np.diff(np.where(edges > 0.0, below, 0.0), axis=1))
    return edges, chance


def _moment(value: float) -> float | str | None:
    if math.isnan(value):
        return None
    return "infinite" if math.isinf(value) else float(value)


def law_moments(family: Any, theta: NDArray, *, scale: Scale) -> list[dict]:
    """``{"mean", "spread"}`` per row, each a float, ``"infinite"`` or ``None``.

    The mean is the family's default prediction when that is the conditional mean.
    The spread is the standard deviation from its closed-form variance, divided by
    the mean on a log10 axis (a CV), or the CV a ``CoefficientOfVariationFamily``
    gives directly. A divergent variance gives infinite spread. A value is ``None``
    when the family does not give it, when the row's parameters describe no law,
    for a CV of a mean that is not finite and positive, and when float64 cannot
    tell it: a variance that underflows, or a moment that reads infinite where it
    may only have overflowed, because the mean or the quartiles are amounts whose
    square is past float64 or because the family's CV, and so every moment here,
    is finite.
    """
    theta = np.asarray(theta, dtype=np.float64)
    usable = _in_support(family, theta)
    size = np.zeros(len(theta))
    if draws_amounts(family):
        size[usable] = np.max(np.abs(_middle(family, theta[usable])), axis=1)
        usable &= ~np.isnan(size)
    rows = np.flatnonzero(usable)
    parameters = theta[rows]
    mean = np.full(len(theta), np.nan)
    variance = np.full(len(theta), np.nan)
    if (
        isinstance(family, DefaultPredictionFamily)
        and family.default_prediction_name == "conditional_mean"
    ):
        mean[rows] = _refusals_as_nan(
            lambda keep: family.default_prediction(parameters[keep]), len(rows)
        )
    if isinstance(family, VarianceFamily):
        variance[rows] = _refusals_as_nan(lambda keep: family.variance(parameters[keep]), len(rows))
    direct_cv = isinstance(family, CoefficientOfVariationFamily)
    past = np.fmax(size, np.abs(np.where(np.isfinite(mean), mean, 0.0))) > _SQUARE_LIMIT
    past |= direct_cv or getattr(family, "finite_moments", False)
    mean[past & np.isinf(mean)] = np.nan
    variance[(past & np.isinf(variance)) | (variance < _TINY)] = np.nan
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        spread = np.sqrt(variance)
        if scale == "log10" and direct_cv:
            spread[rows] = _refusals_as_nan(
                lambda keep: family.coefficient_of_variation(parameters[keep]), len(rows)
            )
            spread[np.isinf(spread)] = np.nan
        elif scale == "log10":
            cv = np.where(np.isfinite(mean) & (mean > 0), spread / mean, np.nan)
            spread = np.where(np.isinf(variance), np.inf, cv)
    return [
        {"mean": _moment(m), "spread": _moment(v)}
        for m, v in zip(mean.tolist(), spread.tolist(), strict=True)
    ]
