"""Box-Cox t row law, windows, distribution functions, tail functionals, CRPS and starting values.

Covers both the four-parameter Box-Cox t ``(location, scale, power, df)`` and its three-parameter
normal limit (Cole and Green's LMS law, without ``df``). ``Z = ((Y / location)**power - 1) /
(power * scale)`` (``log(Y / location) / scale`` at ``power = 0``) follows a standard Student-t or
normal distribution truncated at ``-1 / (power * scale)``, the image of ``Y = 0`` (``power > 0``)
or ``Y = inf`` (``power < 0``).

Entry points: :func:`carrier`, :func:`density_jets`, :func:`window_jets` (orders 0–4),
:func:`analytic_window_admitted`, :func:`cdf`, :func:`quantile`, :func:`tail_index`,
:func:`mean_excess`, :func:`expected_shortfall`, :func:`crps`, :func:`expected_information` and
:func:`box_cox_start`.

Not here: compiled power-transform and truncation-tail engines (:mod:`._box_cox_engines`,
:mod:`._student_t_engines`) and generated chain-rule kernels (:mod:`._declared.box_cox_t`,
:mod:`._declared.box_cox_normal`).

Method: Rigby and Stasinopoulos (2006, *Statistical Modelling* 6(3), 209–229); normal limit,
Cole and Green (1992, *Statistics in Medicine* 11(10), 1305–1319). Tail integrals use the
exp-sinh rule (Takahasi and Mori 1974, *Publ. RIMS* 9, 721–741) in log-tail probability.
"""

from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np
import scipy.linalg  # noqa: F401  (scipy.special enters it; tests/test_import_compat.py)
from numpy.typing import NDArray
from scipy import special

from superglm.distributional.kernels._box_cox_engines import NORMAL_DF  # noqa: F401
from superglm.distributional.kernels._declared import box_cox_normal, box_cox_t, law_jets
from superglm.distributional.kernels._declared_adapter import (
    ScalarJetResult,
    generated_density,
    log_response_ratio,
    probabilities,
)
from superglm.distributional.kernels._declared_bounds import split_window_jets, tail_window_jets
from superglm.distributional.kernels._response_tails import NARROW_WINDOW, quadrature_window_jets
from superglm.distributional.kernels.student_t import _at_centre, scale_and_df_start
from superglm.distributional.kernels.student_t import expected_information as t_information

_HALF_LOG_TWO_PI = 0.5 * np.log(2.0 * np.pi)
_TINY, _TOP = np.finfo(np.float64).tiny, np.finfo(np.float64).max
# Log-density change threshold below which a window beside the finite endpoint uses 16-node Gauss-Laguerre quadrature.
_BESIDE = 0.1
_GAP = (_NODES := np.polynomial.laguerre.laggauss(16))[0], _NODES[1] * np.exp(_NODES[0])


def _law(theta: NDArray):
    return box_cox_t if theta.shape[1] == 4 else box_cox_normal


def carrier(y: NDArray, multiplier: NDArray) -> NDArray[np.float64]:
    """Return ``-multiplier * log(y)``, the parameter-free part of the log-density.

    The normal form's ``-log(sqrt(2 * pi))`` constant stays inside :func:`density_jets` so both
    forms share the same carrier.
    """
    return -np.asarray(multiplier) * np.log(y)


def density_jets(y, theta, multiplier, *, order: int) -> ScalarJetResult:
    """Return packed natural-parameter log-density derivatives up to ``order`` (at most 4), excluding ``carrier``."""
    return generated_density(_law(theta), y, theta, multiplier, order=order)


def window_jets(lower, upper, theta, *, order: int) -> tuple[tuple, NDArray[np.bool_]]:
    """Return ``log P(lower < Y <= upper)`` and its packed derivatives to ``order``, plus a finite-row mask."""
    n, k = theta.shape
    module, power = _law(theta), theta[:, 2]
    lo, hi = (np.array(np.broadcast_to(end, n), dtype=np.float64) for end in (lower, upper))
    lo = np.maximum(lo, 0.0)
    whole = (lo == 0.0) & np.isposinf(hi)
    kept = law_jets(module, "kept", order, lo, theta)[0]
    ends = [_point(end, theta) for end in (lo, hi)]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        steep = np.minimum(np.max(np.abs(ends), axis=0), 1e3)
        reach = (np.log(hi) - np.log(lo)) * (1.0 + np.abs(power))
        narrow = (lo > 0.0) & (hi < np.inf)
        narrow &= np.maximum((ends[1] - ends[0]) * np.maximum(1.0, steep), reach) <= NARROW_WINDOW
        from_lower = ends[0] + ends[1] < 0.0
        beside = ~whole & ~narrow & _beside_the_end(np.where(power > 0.0, hi, lo), theta)

    def tail(name: str, points: NDArray, rows: NDArray):
        jets = law_jets(module, name, order, np.where(points == _TOP, np.inf, points), theta[rows])
        return tuple(jet - own[rows] for jet, own in zip(jets[0], kept, strict=True))

    def density(points: NDArray, rows: NDArray):
        jets = law_jets(module, "density", order, points, theta[rows])[0]
        return (jets[0] - np.log(points), *jets[1:])

    def gaps(rows: NDArray):
        """Integrate windows whose endpoints both sit beside the finite end of the transformed support.

        Uses 16-node Gauss-Laguerre quadrature over the gap to the endpoint, where ``y**power``
        is linear in that gap.
        """

        def gap(_, points: NDArray, at: NDArray):
            own = theta[rows[at]]

            def nodes(depth: float):
                with np.errstate(over="ignore", under="ignore"):
                    y = np.clip(points * np.exp(-depth / own[:, 2]), _TINY, _TOP)
                return law_jets(module, "density", order, y, own)[0]

            return quadrature_window_jets(1.0 / np.abs(own[:, 2]), nodes, order=order, rule=_GAP)

        return tail_window_jets(
            lo[rows], hi[rows], k, order=order, from_lower=power[rows] > 0.0, tail_jets=gap
        )

    result, finite = split_window_jets(
        # An endpoint that the Box-Cox transform maps to a finite value behaves as a regular tail.
        np.where((lo == 0.0) & ~(power > 0.0), -np.inf, lo),
        np.where(np.isposinf(hi) & (power < 0.0), _TOP, hi),
        k,
        order=order,
        whole=whole,
        narrow=narrow,
        from_lower=from_lower,
        tail_jets=tail,
        log_density_jets=density,
        own=(beside, gaps),
    )
    # -inf is a valid log-probability that underflowed; only NaN marks an unresolved row.
    return result, finite & ~np.isnan(result[0])


def analytic_window_admitted(lower, upper, theta) -> NDArray[np.bool_]:
    """Return ``False`` where a truncation or censoring window starts beyond 15 scales at ``df > 200``, matching Student-t."""
    ends = [_point(end, theta) for end in (lower, upper)]
    df = theta[:, 3] if theta.shape[1] == 4 else 0.0
    return (np.maximum(ends[0], -ends[1]) <= 15.0) | (df <= 200.0)


def _point(y, theta: NDArray) -> NDArray[np.float64]:
    """Map ``y`` to the standard t or normal coordinate ``z``; values ``<= 0`` map to the support start."""
    y = np.maximum(np.broadcast_to(np.asarray(y, dtype=np.float64), len(theta)), 0.0)
    x, scale, power = log_response_ratio(y, theta[:, 0]), theta[:, 1], theta[:, 2]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        return np.where(power == 0.0, x, np.expm1(power * x) / power) / scale


def _beside_the_end(y: NDArray, theta: NDArray) -> NDArray[np.bool_]:
    """Return ``True`` where the standard log-density changes by less than ``_BESIDE`` from ``y`` to its finite end."""
    end = 1.0 / np.abs(theta[:, 1] * theta[:, 2])
    df = theta[:, 3] if theta.shape[1] == 4 else np.inf
    gap = end * np.exp(theta[:, 2] * log_response_ratio(y, theta[:, 0]))
    return (theta[:, 2] != 0.0) & (gap * np.minimum(end + gap, (df + 1.0) / end) < _BESIDE)


def _log_chance(lower, upper, theta: NDArray) -> NDArray[np.float64]:
    """Return ``log P(lower < Y <= upper)``, or ``-inf`` where ``upper <= 0``."""
    empty = np.broadcast_to(np.less_equal(upper, 0.0), len(theta))
    return np.where(
        empty, -np.inf, window_jets(lower, np.where(empty, np.inf, upper), theta, order=0)[0][0]
    )


def cdf(y, theta) -> NDArray[np.float64]:
    return np.where(np.isnan(y), np.nan, np.exp(_log_chance(0.0, y, theta)))


def tail_index(theta: NDArray) -> NDArray[np.float64]:
    """Return the upper tail index per row below which positive moments exist.

    Equals ``power * df`` for ``power > 0`` (``inf`` in the normal form for ``power >= 0``),
    ``0`` at ``power = 0`` in the t form, and ``-power`` for ``power < 0``.
    """
    power = theta[:, 2]
    above = power * theta[:, 3] if theta.shape[1] == 4 else np.where(power >= 0.0, np.inf, 0.0)
    return np.where(power < 0.0, -power, above)


def _amounts(theta: NDArray) -> tuple:
    """Return ``(read, level)`` mapping log tail probabilities to ``log(y / location)``.

    ``read(below, above)`` evaluates ``log(y / location)`` from log-CDF and log-survival
    probabilities, inverting for the gap to the finite endpoint ``c = 1 / (scale * |power|)``
    when the probability is tiny relative to the truncated tail. ``level`` gives the asymptotic
    intercept in ``log(y / location) = level - above / index`` for finite upper tail index.
    """
    scale, power = theta[:, 1], theta[:, 2]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        end = 1.0 / np.abs(scale * power)
        if theta.shape[1] == 4:
            df = theta[:, 3]
            centre, far = _at_centre(df, 0)[0], np.log(df)
            height = centre - 0.5 * (df + 1.0) * np.log1p(end * end / df)
            slope = (df + 1.0) / (df / end + end)
            bend = (df + 1.0) * (end * end - df) / (df + end * end) ** 2
            cut = np.log(special.stdtr(df, -end))
            inverse = lambda log_chance: special.stdtrit(df, np.exp(log_chance))  # noqa: E731
            # Asymptotic upper tail of the standard t: exp(centre) * df**((df - 1) / 2) * z**-df.
            above = (
                np.log(scale * np.abs(power)) + centre / df + 0.5 * (1.0 - 1.0 / df) * far
            ) / power
        else:
            df, inverse, cut = np.inf, special.ndtri_exp, special.log_ndtr(-end)
            height, slope, bend = -0.5 * end * end - _HALF_LOG_TWO_PI, end, -1.0
            above = np.full(len(theta), np.nan)
        kept = np.log1p(-np.exp(cut))
        level = np.where(
            power < 0.0, (kept - height - np.log(end)) / power, above - kept / (df * power)
        )

    def read(below: NDArray, above: NDArray) -> NDArray[np.float64]:
        near, far = np.where(power < 0.0, (above, below), (below, above))
        with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
            outer = far < near
            z = inverse(np.where(outer, far + kept, np.logaddexp(near + kept, cut)))
            z = np.where(outer, -z, z)
            x = np.where(power == 0.0, scale * z, np.log1p(np.maximum(z / end, -1.0)) / power)
            gap = np.exp(near + kept - height)
            beside = gap * np.maximum(slope, 1.0) < 1e-3
            gap = np.log1p(slope * gap) / slope
            return np.where(beside, np.log(gap * (1.0 - bend * gap * gap / 6.0) / end) / power, x)

    return read, level


def quantile(p, theta) -> NDArray[np.float64]:
    p = probabilities(p, len(theta))
    with np.errstate(over="ignore"):
        return theta[:, 0] * np.exp(_amounts(theta)[0](np.log(p), np.log1p(-p)))


# 69-node exp-sinh quadrature on log-probability depth, spanning exp(-26) to exp(6.7).
_STEPS = np.arange(-42, 27) / 12.0
_DEPTHS = np.exp(0.5 * np.pi * np.sinh(_STEPS))
_DEPTH_WEIGHTS = np.pi / 24.0 * np.cosh(_STEPS) * _DEPTHS
# Lowest log-probability passed to SciPy's Student-t quantile, which squares the result internally.
_DEEPEST = -340.0


def _beyond(start, at, theta: NDArray, upper: bool, times: int) -> NDArray[np.float64]:
    """Integrate ``P(Y > u)**times`` on ``(y, inf)`` (``upper``) or ``P(Y <= u)**times`` on ``(0, y)``.

    Returns the integral divided by ``P(..y)**times`` in units of ``location``, where
    ``at = y / location`` and ``start = log P(..y)``. Requires ``times * tail_index > 1`` when
    ``upper`` is ``True``. Integrates in log-probability depth ``start - t`` so nodes track the
    distribution, subtracting the leading power-law term ``exp(t / index)`` on slow tails and
    adding its closed-form integral.
    """
    read, level = _amounts(theta)
    index = tail_index(theta) if upper else np.full(len(theta), np.inf)
    slow, light, total = index < 3.0, upper & np.isinf(index), np.zeros(len(theta))
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        for t, weight in zip(_DEPTHS, _DEPTH_WEIGHTS, strict=True):
            beyond = start - t
            rest = np.log(-np.expm1(beyond))
            x = read(rest, beyond) if upper else read(beyond, rest)
            part = np.exp(x - times * t) - at * np.exp(-times * t)
            part -= np.where(slow, np.exp(level - beyond / index - times * t), 0.0)
            total += weight * np.where((beyond > _DEEPEST) | light, part, 0.0)
        if upper:
            total += np.where(slow, np.exp(level - start / index) / (times - 1.0 / index), 0.0)
    return times * (total if upper else -total)


def _where_the_mean_exists(read, theta: NDArray) -> NDArray[np.float64]:
    result = np.full(len(theta), np.inf)
    if len(rows := np.flatnonzero(tail_index(theta) > 1.0)):
        result[rows] = read(rows)
    return result


def mean_excess(v, theta) -> NDArray[np.float64]:
    """Return ``E[Y - v | Y > v]`` per row, or ``inf`` where the mean does not exist."""

    def read(rows: NDArray):
        own, v_own = theta[rows], np.broadcast_to(np.asarray(v, dtype=np.float64), len(theta))[rows]
        at = np.maximum(v_own, 0.0)
        start = _log_chance(at, np.inf, own)
        inside = _beyond(np.maximum(start, _DEEPEST), at / own[:, 0], own, True, 1)
        excess = own[:, 0] * inside + (at - v_own)
        if len(far := np.flatnonzero(start < _DEEPEST)):
            # Beyond _DEEPEST the survival curve follows a power law whose exponent is its log-slope at at.
            jets = window_jets(at[far], np.inf, own[far], order=1)[0]
            slope = own[far, 0] * jets[1][:, 0]
            slope = np.where(np.isfinite(slope), slope, tail_index(own[far]))
            excess[far] = at[far] / (slope - 1.0)
        return excess

    return _where_the_mean_exists(read, theta)


def expected_shortfall(p, theta) -> NDArray[np.float64]:
    """Return ``E[Y | Y > q_p]`` per row, or ``inf`` where the mean does not exist."""
    p = probabilities(p, len(theta))

    def read(rows: NDArray):
        return theta[rows, 0] * _beyond(np.log1p(-p[rows]), 0.0, theta[rows], True, 1)

    return _where_the_mean_exists(read, theta)


def crps(y, theta, threshold: float | None = None) -> NDArray[np.float64]:
    """Return the CRPS per row, restricted to amounts above ``threshold`` when given.

    Returns ``inf`` where ``tail_index <= 1/2`` and stays finite above ``1/2`` even where the
    mean does not exist.
    """

    def squared(at: NDArray, upper: bool) -> NDArray[np.float64]:
        start = _log_chance(at, np.inf, theta) if upper else _log_chance(0.0, at, theta)
        value = np.exp(2.0 * start) * _beyond(start, at / theta[:, 0], theta, upper, 2)
        return np.where(start > -np.inf, value, 0.0)

    low = np.full(len(theta), 0.0 if threshold is None else max(threshold, 0.0))
    high = np.maximum(y, low)
    total = squared(high, True) + squared(high, False)
    if threshold is not None:
        total = total - squared(low, False)
    outside = np.maximum(-np.maximum(y, -np.inf if threshold is None else threshold), 0.0)
    return np.where(tail_index(theta) > 0.5, theta[:, 0] * total + outside, np.inf)


def expected_information(theta, multiplier) -> NDArray[np.float64]:
    """Return packed per-row expected Fisher information to leading order in ``power * scale``.

    Positive definite everywhere for Fisher steps, information units and indefinite-curvature
    fallback, but approximate: omits the small scale–power correlation and the truncation at 0.
    Uses Cole and Green's (1992) leading-order form extended to Student-t tails.
    """
    location, scale, power = theta[:, :3].T
    k, one = theta.shape[1], np.ones(len(theta))
    df = np.minimum(theta[:, 3], 1e8) if k == 4 else 1e8 * one
    unit = t_information(
        np.column_stack((0.0 * one, scale, theta[:, 3] if k == 4 else df)), one, one
    )
    by_location, by_scale = unit[:, 0], unit[:, 3] * scale**2
    bent = np.maximum(df, 3.0)  # Finite second moment of the power score requires df > 2.
    entries = {
        (0, 0): (by_location + power**2 * by_scale) / location**2,
        (0, 1): power * by_scale / location / scale,
        (0, 2): (3.0 - df) / (2.0 * (df + 3.0)) / location,
        (0, 3): power * scale * unit[:, 4] / location,
        (1, 1): unit[:, 3],
        (1, 3): unit[:, 4],
        (2, 2): scale**2 * bent * (7.0 * bent - 9.0) / (4.0 * (bent + 3.0) * (bent - 2.0)),
        (3, 3): unit[:, 5],
    }
    result = np.zeros((len(theta), k * (k + 1) // 2))
    for column, pair in enumerate(combinations_with_replacement(range(k), 2)):
        if pair in entries:
            result[:, column] = entries[pair]
    return result * np.asarray(multiplier)[:, None]


# Trial values of power * median(scale) searched by box_cox_start.
_START_BENDS = (-1.0, -0.6, -0.35, -0.2, -0.1, 0.0, 0.1, 0.2, 0.35, 0.6, 1.0)


def box_cox_start(x: NDArray, scale: NDArray, mass: NDArray, heavy: bool) -> tuple[float, ...]:
    """Estimate ``(shift, scale_factor, power, df)`` from log residuals ``x = log(y / location)``.

    ``shift`` is the ``mass``-weighted median of ``x / own`` with
    ``own = min(scale, median(scale))``; callers move each row's log location
    by ``shift * own``. Scaling by ``scale`` keeps near-zero-scale rows
    (such as single-observation levels) from moving many scales away and
    dictating the trial power; limiting ``own`` to ``median(scale)`` avoids
    overflow on rows whose starting scale is far above the median.

    Searches the trial-power grid at each power's optimal ``scale_factor``
    (and ``df`` when ``heavy`` is true) and returns the highest-likelihood
    candidate.
    """
    typical, mass = float(np.median(scale)), mass / np.sum(mass)
    own = np.minimum(scale, typical)
    order = np.argsort(x / own)
    centre = (x / own)[order][np.searchsorted(np.cumsum(mass[order]), 0.5)]
    x = x - centre * own
    best = (-np.inf, 0.0, 1.0, 1.0, np.inf)
    for power in np.array(_START_BENDS) / typical:
        z = (np.expm1(power * x) / power if power else x) / scale
        if heavy:
            factor, df = scale_and_df_start(z, mass)
            value = _at_centre(np.array([df]), 0)[0][0]
            value -= 0.5 * (df + 1.0) * (mass @ np.log1p((z / factor) ** 2 / df))
        else:
            factor, df, value = np.sqrt(mass @ (z * z)), np.inf, 0.0
        law = np.array([[1.0, factor * typical, power, df][: 4 if heavy else 3]])
        value += power * (mass @ x) - np.log(factor)
        value -= law_jets(_law(law), "kept", 0, np.ones(1), law)[0][0][0]
        best = max(best, (value, centre, factor, power, df))
    _, centre, factor, power, df = best
    return float(centre), float(factor), float(power), float(df)
