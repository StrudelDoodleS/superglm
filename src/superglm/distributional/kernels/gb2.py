"""Distribution functions, moments, quantiles, CRPS and starting values for ``GB2LSS``.

Evaluates the generalised beta of the second kind in Prentice's ``(mu, sigma, Q, P)``
coordinates, with natural parameters ``(mean | location, scale, shape, tail)``. The
standardised log response ``W = (log Y - mu) / sigma`` has CDF ``I_t(s1, s2)`` with
``logit(t) = log(s1 / s2) + delta * W`` (see :mod:`superglm.distributional.kernels._gb2_rows`).

Entry points: :class:`GB2Law`, :func:`upper_index`, :func:`mean_exists`, :func:`mean_loading`,
:func:`beta_shapes`, :func:`standard_cdf`, :func:`standard_quantile`, :func:`constant_start`
and :func:`with_mean`.

Not here: compiled row jets and tail quadrature (:mod:`superglm.distributional.kernels._gb2_rows`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import comb
from typing import ClassVar

import numpy as np
import scipy.linalg  # noqa: F401  (scipy.special enters it; tests/test_import_compat.py)
from numpy.polynomial import chebyshev
from numpy.typing import NDArray
from scipy import optimize, special

from superglm.distributional.kernels._common import (
    UnrepresentableLawError,
    blocked_rows,
    readonly,
    whole_rows,
)
from superglm.distributional.kernels._declared_adapter import (
    ScalarJetResult,
    finite_positive_exp,
    jet_order,
    probabilities,
)
from superglm.distributional.kernels._declared_bounds import window_jets
from superglm.distributional.kernels._gb2_rows import (
    EXCESS,
    PROBABILITY,
    chebyshev_rows,
    distinct,
    gb2_rows,
    gb2_tail_rows,
    mean_loading_rows,
)
from superglm.distributional.kernels._mean_excess import finite_amounts, on_positive_support
from superglm.distributional.kernels._response_tails import Jet

_HALF_LOG_TWO_PI = 0.5 * np.log(2.0 * np.pi)
# Floor on tail passed to SciPy's beta functions (whose shapes scale as 1 / tail); shifts CDF by < 1e-8.
_LEAST_TAIL = 1e-8
# Chebyshev quantile approximation scale, degree, and minimum rows sharing a law to use it.
_SCORES, _DEGREE, _SHARED_ROWS = 8.0, 128, 64
# Beyond this logit magnitude (t = exp(-690) ~ 1e-300), the smaller beta tail follows its leading power to rounding.
_DEPTH, _LEAST = 690.0, np.exp(-690.0)
# Trapezoidal nodes for the CRPS E|Y - Y'| / 2 integral.
_GAP_NODES = 128


class GB2DomainError(ValueError):
    """Raised when a GB2 evaluation lies outside the parametrisation's domain."""


class GB2MeanDomainError(GB2DomainError, UnrepresentableLawError):
    """Raised when a mean-form GB2 row has scale, shape and tail with no finite mean."""


def _delta_sides(shape: NDArray, tail: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Return ``(delta, delta + Q, delta - Q)``, computing the smaller of the last two as ``2 * P`` over the larger."""
    delta = np.sqrt(shape * shape + 2.0 * tail)
    larger = delta + np.abs(shape)
    smaller = 2.0 * tail / larger
    lower = shape >= 0.0
    return delta, np.where(lower, larger, smaller), np.where(lower, smaller, larger)


def upper_index(sigma: NDArray, shape: NDArray, tail: NDArray) -> NDArray[np.float64]:
    """Return the upper tail index ``alpha = 2 / (sigma * (delta - Q))``; moments of order strictly below ``alpha`` exist."""
    with np.errstate(over="ignore"):
        return 2.0 / (sigma * _delta_sides(shape, tail)[2])


def mean_exists(sigma: NDArray, shape: NDArray, tail: NDArray) -> NDArray[np.bool_]:
    """Return per row whether ``E[Y]`` is finite (``sigma * (delta - Q) < 2``), using each row's unfloored tail."""
    return sigma * _delta_sides(shape, tail)[2] < 2.0


def mean_loading(sigma: NDArray, shape: NDArray, tail: NDArray) -> NDArray[np.float64]:
    """Return ``log E[exp(sigma * W)]`` per row, or ``NaN`` where the mean diverges."""
    s, q, p = _columns(sigma, shape, tail)
    out = np.empty(len(s))
    blocked_rows(lambda a, b: mean_loading_rows(s[a:b], q[a:b], p[a:b], out[a:b]), len(s))
    return out


def beta_shapes(shape: NDArray, tail: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Return beta shape parameters and root ``(s1, s2, delta)`` with ``tail`` floored at ``_LEAST_TAIL``."""
    delta, plus, minus = _delta_sides(shape, np.maximum(tail, _LEAST_TAIL))
    return 2.0 / (delta * plus), 2.0 / (delta * minus), delta


def _columns(*values: object) -> list[NDArray[np.float64]]:
    arrays = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in values))
    return [np.ascontiguousarray(np.atleast_1d(a)) for a in arrays]


def _smaller_side(x: NDArray, s1: NDArray, s2: NDArray) -> NDArray[np.float64]:
    """Return ``I_t(s1, s2)`` for ``x = logit(t) < 0`` and ``1 - I_t`` otherwise, using power scaling beyond ``_DEPTH``."""
    left, held = x < 0.0, np.minimum(np.abs(x), _DEPTH)
    first = np.where(left, s1, s2)
    chance = special.betainc(first, np.where(left, s2, s1), special.expit(-held))
    return chance * np.exp(first * (held - np.abs(x)))


def standard_cdf(w: NDArray, shape: NDArray, tail: NDArray) -> NDArray[np.float64]:
    """Return ``P(W <= w)`` for the standardised log response ``W``."""
    s1, s2, delta = beta_shapes(shape, tail)
    x = np.log(s1 / s2) + delta * w
    side = _smaller_side(x, s1, s2)
    result = np.where(x < 0.0, side, 1.0 - side)
    # Preserve accuracy for small lower-tail probabilities whose beta argument exceeds 1/2.
    small = (x >= 0.0) & (x < _DEPTH) & (result < 0.5)
    result[small] = special.betaincc(s2[small], s1[small], special.expit(-x[small]))
    return result


def _log_inverse(t: NDArray, a: NDArray, b: NDArray, level: NDArray) -> NDArray[np.float64]:
    """Return ``log(t)`` solving ``I_t(a, b) = level``, extending below ``_LEAST`` by power scaling."""
    with np.errstate(divide="ignore"):
        result, deep = np.log(t), ~(t > _LEAST)
    least = special.betainc(a[deep], b[deep], _LEAST)
    result[deep] = np.log(level[deep] / least) / a[deep] - _DEPTH
    return result


def _direct_quantile(p: NDArray, q: NDArray, shape: NDArray, tail: NDArray) -> NDArray:
    """Evaluate :func:`standard_quantile` directly via SciPy's inverse incomplete beta functions."""
    s1, s2, delta = beta_shapes(shape, tail)
    low = p <= 0.5
    # Solve for t (lower tail) or 1 - t (upper tail), switching to betainccinv when t > 0.5 avoids rounding to 1.
    a, b, level = np.where(low, s1, s2), np.where(low, s2, s1), np.minimum(p, q)
    t = np.asarray(special.betaincinv(a, b, level))
    far = t > 0.5
    with np.errstate(divide="ignore"):
        x = _log_inverse(t, a, b, level) - np.log1p(-t)
    a, b, level = a[far], b[far], level[far]
    u = np.asarray(special.betainccinv(b, a, level))
    x[far] = np.log1p(-u) - _log_inverse(u, b, a, 1.0 - level)
    return (np.where(low, x, -x) - np.log(s1 / s2)) / delta


@lru_cache(maxsize=4096)
def _score_curve(shape: float, tail: float) -> NDArray | None:
    """Return Chebyshev coefficients for one law's quantile in ``z / _SCORES``, or ``None`` if unconverged.

    Pure function of ``(shape, tail)`` cached up to 4,096 distinct laws (at most ~4 MB) so
    repeated simulation draws on shared laws reuse the polynomial.
    """

    def at(u: NDArray) -> NDArray:
        law = np.full(len(u), shape), np.full(len(u), tail)
        return _direct_quantile(special.ndtr(_SCORES * u), special.ndtr(-_SCORES * u), *law)

    curve = chebyshev.chebinterpolate(at, _DEGREE)  # ty: ignore[no-matching-overload] -- ``args`` has a default
    return curve if np.max(np.abs(curve[-4:])) < 1e-12 * np.max(np.abs(curve)) else None


def standard_quantile(p: NDArray, q: NDArray, shape: NDArray, tail: NDArray) -> NDArray:
    """Return ``w`` solving ``P(W <= w) = p`` with separate complement ``q = 1 - p`` to avoid tail cancellation.

    Laws shared by at least ``_SHARED_ROWS`` rows use :func:`_score_curve` within ``|z| < _SCORES``.
    """
    left = np.ones(len(p), dtype=bool)
    result, (shape, tail) = np.empty(len(p)), _columns(shape, tail)
    key, row_of = distinct(shape, tail, tail)
    shared = np.flatnonzero(np.bincount(key, minlength=1) >= _SHARED_ROWS)
    curves = {k: _score_curve(float(shape[row_of[k]]), float(tail[row_of[k]])) for k in shared}
    kept = [k for k, curve in curves.items() if curve is not None]
    if kept:
        place = np.full(len(row_of), -1)
        place[kept] = np.arange(len(kept))
        with np.errstate(divide="ignore"):
            z = np.where(p <= 0.5, special.ndtri(p), -special.ndtri(q)) / _SCORES
        rows = np.flatnonzero((place[key] >= 0) & (np.abs(z) < 1.0))
        read = np.empty(len(rows))
        chebyshev_rows(np.array([curves[k] for k in kept]), place[key[rows]], z[rows], read)
        result[rows], left[rows] = read, False
    if left.any():
        result[left] = _direct_quantile(p[left], q[left], shape[left], tail[left])
    return result


@dataclass(frozen=True)
class GB2Law:
    """Numerical kernel for ``GB2LSS`` in one parametrisation, with ``theta`` ordered ``(mean | location, scale, shape, tail)``."""

    COORDINATES: ClassVar[str] = "natural"

    mean_form: bool

    @cached_property
    def PARAMETERS(self) -> tuple[str, ...]:  # noqa: N802 -- the declared kernels' name
        return ("mean" if self.mean_form else "location", "scale", "shape", "tail")

    @staticmethod
    def carrier(y: NDArray, multiplier: NDArray) -> NDArray[np.float64]:
        return -np.asarray(multiplier) * (np.log(y) + _HALF_LOG_TWO_PI)

    def _rows(self, kernel, y, theta, order: int, *options, multiplier=None) -> Jet:
        """Evaluate ``kernel`` across row blocks on the worker pool and return packed jets up to ``order``."""
        columns = _columns(y, *np.asarray(theta, dtype=np.float64).T)
        n = len(columns[0])
        if multiplier is not None:
            columns.append(np.ascontiguousarray(np.asarray(multiplier, dtype=np.float64)))
        jets = [np.empty(n)] + [
            np.empty((n if k <= order else 0, comb(k + 3, k))) for k in range(1, 5)
        ]

        def block(start: int, stop: int) -> None:
            rows = slice(start, stop)
            kernel(
                *(c[rows] for c in columns),
                *options,
                self.mean_form,
                order,
                *(j[rows] for j in jets),
            )

        blocked_rows(block, n)
        return tuple(jets[: order + 1])

    def density_jets(self, y, theta, multiplier, *, order: int) -> ScalarJetResult:
        order = jet_order(order)
        with np.errstate(divide="ignore", invalid="ignore"):
            jets = self._rows(gb2_rows, y, theta, order, multiplier=multiplier)
        carrier = self.carrier(y, multiplier)
        valid = np.isfinite(jets[0]) & np.isfinite(carrier)
        for jet in jets[1:]:
            valid &= whole_rows(np.isfinite(jet))
        return ScalarJetResult(jets, carrier, valid)

    def _tail(self, y, theta, order: int, *, upper: bool) -> Jet:
        return self._rows(gb2_tail_rows, y, theta, order, upper, PROBABILITY)

    def window_jets(self, lower, upper, theta, *, order: int) -> tuple[Jet, NDArray[np.bool_]]:
        """Return packed jets of ``log P(lower < Y <= upper)`` up to ``order`` and a row validity mask."""
        order, theta = jet_order(order), np.asarray(theta, dtype=np.float64)
        n = len(theta)
        lo, hi = (np.array(np.broadcast_to(end, (n,)), dtype=np.float64) for end in (lower, upper))
        lo = np.maximum(lo, 0.0)
        empty = lo >= hi
        result = (np.where(empty, -np.inf, 0.0),) + tuple(
            np.zeros((n, comb(k + 3, k))) for k in range(1, order + 1)
        )
        rows = np.flatnonzero(~empty & ((lo > 0.0) | np.isfinite(hi)))
        if len(rows):
            own, unit = theta[rows], np.ones(len(rows))

            def density(y: NDArray, at: NDArray, order: int = order) -> Jet:
                jets = self._rows(gb2_rows, y, own[at], order, multiplier=unit[at])
                return (jets[0] - _HALF_LOG_TWO_PI, *jets[1:])

            # How steep the log density of log Y is at the ends: its slope -r/sigma and its root
            # curvature, r' = 1 + Q r - P r^2/2.
            two_ended = np.flatnonzero((lo[rows] > 0.0) & np.isfinite(hi[rows]))
            below, rate = np.zeros(len(rows), dtype=bool), unit.copy()
            first, sigma, shape, tail = own[two_ended].T
            total = np.zeros(len(two_ended))
            for end in (lo, hi) if len(two_ended) else ():
                slope = density(end[rows][two_ended], two_ended, 1)[1][:, 0]
                slope = slope * first if self.mean_form else slope
                total, r = total + slope, sigma * slope
                bend = np.sqrt(np.abs(1.0 + r * (shape - 0.5 * tail * r))) / sigma
                rate[two_ended] = np.maximum(rate[two_ended], np.maximum(np.abs(slope), bend))
            below[two_ended] = total < 0.0
            found = window_jets(
                lo[rows],
                hi[rows],
                4,
                order=order,
                from_lower=below,
                rate=rate,
                tail_jets=lambda law, y, at: self._tail(y, own[at], order, upper=law == "logsf"),
                log_density_jets=density,
            )
            for target, source in zip(result, found, strict=True):
                target[rows] = source
        valid = ~empty & self.has_law(theta)
        for jet in result:
            valid &= np.isfinite(jet) if jet.ndim == 1 else whole_rows(np.isfinite(jet))
        return result, valid

    @staticmethod
    def analytic_window_admitted(lower, upper, theta) -> NDArray[np.bool_]:
        return np.ones(len(theta), dtype=bool)

    def has_law(self, theta: NDArray) -> NDArray[np.bool_]:
        """Return per row whether ``theta`` defines a valid GB2 distribution (always ``True`` in location form)."""
        if not self.mean_form:
            return np.ones(len(theta), dtype=bool)
        return mean_exists(*theta[:, 1:].T)

    def location(self, theta: NDArray) -> NDArray[np.float64]:
        """Return Prentice's location ``mu`` per row; raises :class:`GB2MeanDomainError` on mean-form rows with no finite mean."""
        if not self.mean_form:
            return theta[:, 0]
        return self._log_mean(theta) - mean_loading(*theta[:, 1:].T)

    def _log_mean(self, theta: NDArray) -> NDArray[np.float64]:
        if self.mean_form:
            if not np.all(self.has_law(theta)):
                raise GB2MeanDomainError("The GB2 mean does not exist for every row.")
            return np.log(theta[:, 0])
        exists = mean_exists(*theta[:, 1:].T)
        result = np.full(len(theta), np.inf)
        result[exists] = theta[exists, 0] + mean_loading(*theta[exists, 1:].T)
        return result

    def mean(self, theta: NDArray) -> NDArray[np.float64]:
        """Return ``E[Y]`` per row, or ``inf`` in the location form where the mean diverges."""
        if self.mean_form:
            return readonly(theta[:, 0])
        with np.errstate(over="ignore"):
            return readonly(np.exp(self._log_mean(theta)))

    def variance(self, theta: NDArray) -> NDArray[np.float64]:
        """Return ``Var(Y)`` per row, or ``inf`` when the upper tail index is at or below ``2``."""
        sigma, *rest = theta[:, 1:].T
        finite = mean_exists(2.0 * sigma, *rest)
        result = np.full(len(theta), np.inf)
        own = theta[finite]
        if len(own):
            sigma, *rest = own[:, 1:].T
            ratio = mean_loading(2.0 * sigma, *rest) - 2.0 * mean_loading(sigma, *rest)
            with np.errstate(over="ignore"):
                result[finite] = np.exp(2.0 * self._log_mean(own)) * np.expm1(ratio)
        return readonly(result)

    def cdf(self, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
        y = np.broadcast_to(np.asarray(y, dtype=np.float64), (len(theta),))
        if not np.all(np.isfinite(y)):
            raise GB2DomainError("y must be finite")
        location, result = self.location(theta), np.zeros(len(theta))
        rows = np.flatnonzero(y > 0.0)
        w = (np.log(y[rows]) - location[rows]) / theta[rows, 1]
        result[rows] = standard_cdf(w, *theta[rows, 2:].T)
        return readonly(result)

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        p = probabilities(p, len(theta))
        w = standard_quantile(p, 1.0 - p, *theta[:, 2:].T)
        return finite_positive_exp(self.location(theta) + theta[:, 1] * w, "quantile")

    def mean_excess(self, v: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return ``E[Y - v | Y > v]`` per row, or ``inf`` in the location form where the mean diverges."""
        amount, log_mean = finite_amounts(v, len(theta)), self._log_mean(theta)

        def inside(rows: NDArray) -> NDArray[np.float64]:
            result = np.full(len(rows), np.inf)
            finite = np.flatnonzero(np.isfinite(log_mean[rows]))
            own, at = theta[rows[finite]], amount[rows[finite]]
            if len(own):
                result[finite] = self._above(at, own, log_mean[rows[finite]])
            return result

        return on_positive_support(amount, lambda rows: self.mean(theta[rows]), inside)

    def expected_shortfall(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return ``E[Y | Y > q_p]`` per row."""
        level = self.quantile(p, theta)
        return readonly(level + self.mean_excess(level, theta))

    def _above(self, y: NDArray, theta: NDArray, log_mean: NDArray) -> NDArray[np.float64]:
        """Return ``E[Y - y | Y > y]`` for ``y > 0`` on rows with a finite mean.

        Computes ``E[Y * 1(Y > y)]`` via the size-biased law's survival, switching to direct
        excess quadrature where the density decays faster than ``y**-2`` to avoid cancellation.
        """
        log_tail = self._tail(y, theta, 0, upper=True)[0]
        falls = self._rows(gb2_rows, y, theta, 1, multiplier=np.ones(len(y)))[1][:, 0]
        steep = falls * (theta[:, 0] if self.mean_form else 1.0) > 2.0
        found, rest = np.empty(len(y)), ~steep
        found[steep] = np.exp(
            self._rows(gb2_tail_rows, y[steep], theta[steep], 0, True, EXCESS)[0] - log_tail[steep]
        )
        if rest.any():
            above = GB2Law(False)._tail(y[rest], self.weighted_law(theta[rest]), 0, upper=True)[0]
            found[rest] = np.expm1(log_mean[rest] + above - np.log(y[rest]) - log_tail[rest])
        return y * found

    def weighted_law(self, theta: NDArray) -> NDArray[np.float64]:
        """Return location-form parameters of the size-biased law with density ``y * f(y) / E[Y]``.

        This is a GB2 with the same ``tail``, location ``mu + sigma**2 * L``, scale
        ``sigma / sqrt(J)`` and shape ``(Q - sigma * P) / sqrt(J)``, where
        ``J = 1 + sigma * Q - sigma**2 * P / 2`` and
        ``L = int_0^1 dt / (1 + sigma * Q * t - sigma**2 * P * t**2 / 2)``.
        Every row must have a finite mean.
        """
        sigma, shape, tail = theta[:, 1:].T
        delta, plus, minus = _delta_sides(shape, tail)
        high, low = 0.5 * sigma * plus, -0.5 * sigma * minus
        slope = (np.log1p(high) - np.log1p(low)) / (sigma * delta)
        root = np.sqrt((1.0 + high) * (1.0 + low))
        location = self.location(theta) + sigma * sigma * slope
        return np.column_stack((location, sigma / root, (shape - sigma * tail) / root, tail))

    def squared_survival(self, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return ``int_y^inf P(Y > x)**2 dx`` per row for ``y`` in the upper tail (finite for upper tail index ``> 1/2``)."""
        index = upper_index(*theta[:, 1:].T)[:, None]
        x = np.linspace(-3.6, 4.2, 80)
        # Double-exponential substitution t = L * exp(x - exp(-x)), with asymptotic decay length L.
        unit, spread = np.exp(x - np.exp(-x)), (x[1] - x[0]) * (1.0 + np.exp(-x))
        t = unit / (2.0 * index - 1.0)
        # Far in the upper tail, log survival decays linearly with slope -index in log y.
        held = np.minimum(t, np.log(1e300) - np.log(y)[:, None])
        at = (y[:, None] * np.exp(held)).ravel()
        logs = self._tail(at, np.repeat(theta, len(x), axis=0), 0, upper=True)[0].reshape(t.shape)
        return y * ((np.exp(2.0 * (logs - index * (t - held)) + t) * t) @ spread)

    def crps(self, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return the CRPS ``E|Y - y| - E|Y - Y'| / 2`` per row for rows with a finite mean.

        Evaluates ``E|Y - y| = (y - m) * (2 * F(y) - 1) + 2 * m * (F(y) - G(y))`` via the
        size-biased CDF ``G``, and integrates ``int F(x) * (1 - F(x)) dx`` once per distinct
        ``(scale, shape, tail)`` triple by the trapezoidal rule in ``u`` where ``W = sinh(u)``.
        """
        log_mean, weighted = self._log_mean(theta), GB2Law(False).cdf(y, self.weighted_law(theta))
        mean, below = np.exp(log_mean), self.cdf(y, theta)
        laws, inverse = np.unique(theta[:, 1:], axis=0, return_inverse=True)
        sigma, shape, tail = laws.T
        _, plus, minus = _delta_sides(shape, tail)
        # Endpoints where F * (1 - F) * exp(sigma * W) falls below 1e-17 in each tail.
        with np.errstate(divide="ignore"):
            low = -np.arcsinh(10.0 + 40.0 / (2.0 / plus + sigma))
            high = np.arcsinh(10.0 + 2.0 * sigma + 40.0 / (2.0 / minus - sigma))
        step, gap = (high - low) / (_GAP_NODES - 1), np.zeros(len(laws))
        s1, s2, delta = beta_shapes(shape, tail)
        for node in range(_GAP_NODES):
            u = low + node * step
            w = np.sinh(u)
            chance = _smaller_side(np.log(s1 / s2) + delta * w, s1, s2)
            with np.errstate(divide="ignore"):
                gap += np.exp(np.log(chance) + sigma * w) * (1.0 - chance) * np.cosh(u)
        gap *= step * sigma * np.exp(-mean_loading(sigma, shape, tail))
        return (y - mean) * (2.0 * below - 1.0) + mean * (
            2.0 * (below - weighted) - gap[inverse.reshape(-1)]
        )


def constant_start(evaluate: Callable, log_y: NDArray, mass: NDArray) -> NDArray[np.float64]:
    """Fit constant ``(location, scale, shape, tail)`` starting parameters by maximum likelihood.

    ``evaluate(theta)`` returns weighted row log-likelihoods and scores. Runs BFGS in
    ``(location, log scale, shape, log tail)`` from the log-logistic (``shape = 0, tail = 1``)
    with a weak normal prior on ``shape`` (centred at ``0``) and ``log tail`` (centred at
    ``log(0.3)``) so light-tailed data settle at a small interior tail from which subsequent
    steps can move in either direction.
    """
    prior = np.array([0.0, 0.0, 1.0, 0.25]) / mass.sum()
    centre = np.array([0.0, 0.0, 0.0, np.log(0.3)])

    def loss(x: NDArray) -> tuple[float, NDArray]:
        theta = np.array([x[0], np.exp(x[1]), x[2], np.exp(x[3])])
        with np.errstate(all="ignore"):
            value, score = (-part.sum(axis=0) / mass.sum() for part in evaluate(theta))
        value += 0.5 * prior @ (x - centre) ** 2
        unit = np.array([1.0, theta[1], 1.0, theta[3]])
        return float(value) if np.isfinite(value) else np.inf, score * unit + prior * (x - centre)

    level = np.average(log_y, weights=mass)
    spread = np.sqrt(np.average((log_y - level) ** 2, weights=mass))
    start = np.array([level, np.log(max(0.8 * spread, 1e-6)), 0.0, 0.0])
    found = optimize.minimize(loss, start, jac=True, method="BFGS", options={"gtol": 1e-5}).x
    return np.array([found[0], np.exp(found[1]), found[2], np.exp(found[3])])


def with_mean(theta: NDArray, least_index: float) -> NDArray[np.float64]:
    """Return location-form ``theta`` adjusted where needed so the upper tail index is at least ``least_index``."""
    theta, reach = theta.copy(), 2.0 / (least_index * theta[:, 1])
    # sigma * (delta - Q) = 2 / alpha rearranges to 2 * P = c * (c + 2 * Q) with c = 2 / (alpha * sigma).
    theta[:, 2] = np.maximum(theta[:, 2], -0.4 * reach)
    theta[:, 3] = np.minimum(theta[:, 3], reach * (0.5 * reach + theta[:, 2]))
    return theta


def _warmup_gb2() -> None:
    """Compile the GB2 row, tail, loading and Chebyshev Numba kernels."""
    theta, y = np.array([[1.0, 0.5, 0.2, 0.3]]), np.ones(1)
    for mean_form in (False, True):
        law = GB2Law(mean_form)
        law.density_jets(y, theta, y, order=2)
        law.window_jets(y, np.inf, theta, order=2)
    mean_loading(*theta[:, 1:].T)
    standard_quantile(
        np.full(_SHARED_ROWS, 0.5), np.full(_SHARED_ROWS, 0.5), *np.ones((2, _SHARED_ROWS))
    )


__all__ = [
    "GB2DomainError",
    "GB2Law",
    "GB2MeanDomainError",
    "beta_shapes",
    "constant_start",
    "mean_exists",
    "mean_loading",
    "standard_cdf",
    "standard_quantile",
    "upper_index",
    "with_mean",
]
