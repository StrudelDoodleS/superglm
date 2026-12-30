"""Compiled row likelihoods, natural derivatives and incomplete-beta helpers for ``BetaLSS``.

Entry points are ``share_table``, ``evaluate_rows``, ``row_jets``,
``natural_derivatives``, ``shapes``, ``beta_quantile``, ``log_beta_tail`` and
``log_beta_window``.

Method: Parameters are ordered ``(mean, precision)`` followed by ``zero_odds`` and/or
``one_odds`` when enabled. On ``(0, 1)``, with ``a = m * p`` and ``b = (1 - m) * p``,
``l / w = log Gamma(p) - log Gamma(a) - log Gamma(b) + a log y + b log(1 - y)``
excluding the carrier ``-w (log y + log(1 - y))``. Stirling residuals (``_stirling``,
``sres_0123``) remove the logarithmic leading terms of log-gamma and polygamma so
terms of size ``p`` cancel symbolically rather than numerically. Boundary masses
delegate to the baseline-category multinomial kernel (``kernels.multinomial``) with
``(0, 1)`` as the reference; the discrete and interior parts share no parameter
(Ospina and Ferrari 2010, arXiv:0705.0700).
"""

from __future__ import annotations

import math
from math import comb

import numpy as np
import numpy.random
import scipy.linalg
from numba import njit
from numpy.typing import NDArray
from scipy import special

from superglm.distributional.kernels._common import blocked_rows
from superglm.distributional.kernels._curvature_direction import packed_tuples
from superglm.distributional.kernels._dirichlet_numba import _stirling
from superglm.distributional.kernels._incomplete_beta import log_beta_tail_logit_jets
from superglm.distributional.kernels._severity_primitives import sres_0123
from superglm.distributional.kernels.multinomial import _rows as _mass_rows
from superglm.distributional.kernels.multinomial import multinomial_natural_derivatives

# Digest of the compiled callees above, stamped by ``tools/generate_severity_families.py``:
# Numba's on-disk cache keys a compiled caller on its own file only.
_CALLEE_DIGEST = "5020222676426bc078d900a70d250275f42db94fa0c15a504a58febd20e0d914"

# The smallest and largest amounts a quantile returns: strictly inside (0, 1), so a draw can be refitted.
_LOWEST, _HIGHEST = float(np.finfo(np.float64).tiny), 1.0 - 2.0**-53


@njit(cache=True, nogil=True, error_model="numpy")
def _rows(table, weight, theta, start, stop, order, value, score, hessian, third):
    """Add the interior beta contribution on rows ``start..stop`` to ``value`` and write mean/precision derivatives.

    ``table`` is built by ``share_table``; ``value`` already holds the discrete-mass contribution where enabled.
    """
    masses = theta.shape[0] - 2
    k = masses + 2
    first2, first3 = 2 * k - 1, k * k  # the packed columns whose first index is 0 or 1
    for i in range(start, stop):
        if masses == 0:
            value[i] = 0.0
        if order >= 1:
            score[i, 0] = score[i, 1] = 0.0
        if order >= 2:
            hessian[i, :first2] = 0.0
        if order >= 3:
            third[i, :first3] = 0.0
        if masses and table[masses + 2, i] == 0.0:
            continue
        w, m, p = weight[i], theta[0, i], theta[1, i]
        n = 1.0 - m
        a, b = m * p, n * p
        ra, rb = table[0, i] - math.log(m), table[1, i] - math.log(n)
        g, t0, t1, t2 = _stirling(p, order)
        ga, a0, a1, a2 = _stirling(a, order)
        gb, b0, b1, b2 = _stirling(b, order)
        apart = a * (ra - math.expm1(ra)) + b * (rb - math.expm1(rb))
        value[i] += w * (apart + ga + gb - g)
        if order == 0:
            continue
        slope = (ra - a0 / a) - (rb - b0 / b)
        score[i, 0] = w * (p * slope)
        score[i, 1] = w * ((apart + (t0 - a0 - b0)) / p)
        if order == 1:
            continue
        hessian[i, 0] = -w * (p / m / n + a1 / m / m + b1 / n / n)
        hessian[i, 1] = w * (slope - (a1 / a - b1 / b))
        hessian[i, k] = w * ((t1 - a1 - b1) / p / p)
        if order == 2:
            continue
        third[i, 0] = w * (p * (n - m) / (m * n) / (m * n) - (a2 / m / m / m - b2 / n / n / n))
        third[i, 1] = -w * (1.0 / m / n + (2.0 * a1 + a2) / p / m / m + (2.0 * b1 + b2) / p / n / n)
        third[i, k] = -w * (((2.0 * a1 + a2) / a - (2.0 * b1 + b2) / b) / p)
        third[i, k * (k + 1) // 2] = w * ((t2 - a2 - b2) / p / p / p)


@njit(cache=True, nogil=True, error_model="numpy")
def _fourth(weight, mean, precision, result):
    """Write weighted fourth derivatives of the interior beta log-likelihood into ``result``.

    Row ``j`` holds the derivative taken ``j`` times in precision and ``4 - j`` times in mean,
    evaluated via Stirling polygamma residuals ``s_k = a^(k+1) * (psi^(k)(a) - log_part)``.
    """
    for i in range(len(weight)):
        w, m, p = weight[i], mean[i], precision[i]
        if w == 0.0:  # Boundary row: skip before dividing by powers of m (overflows near 0).
            result[:, i] = 0.0
            continue
        n = 1.0 - m
        _, a1, a2, a3 = sres_0123(m * p)
        _, b1, b2, b3 = sres_0123(n * p)
        t3 = sres_0123(p)[3]
        fa, fb = a3 + 3.0 * a2, b3 + 3.0 * b2
        result[0, i] = -w * ((a3 / m + 2.0 * p) / m / m / m + (b3 / n + 2.0 * p) / n / n / n)
        result[1, i] = w * ((n - m) / (m * n) / (m * n) - (fa / m / m / m - fb / n / n / n) / p)
        result[2, i] = -w * (
            ((a3 + 4.0 * a2 + 2.0 * a1) / m / m + (b3 + 4.0 * b2 + 2.0 * b1) / n / n) / p / p
        )
        result[3, i] = -w * ((fa / m - fb / n) / p / p / p)
        result[4, i] = w * ((t3 - a3 - b3) / p / p / p / p)


_POOLED_ROW_KERNELS = (_rows, _fourth)


def share_table(y: NDArray, zeros: bool, ones: bool) -> NDArray[np.float64]:
    """Build the ``(R, n)`` response table read by the beta kernels.

    Rows 0 and 1 hold ``log y`` and ``log(1 - y)`` (0 on boundary masses); when either mass
    is enabled, the remaining rows hold each mass indicator followed by the interior indicator.
    """
    inside = (y > 0.0) & (y < 1.0)
    amounts = np.where(inside, y, 0.5)
    rows = [np.where(inside, np.log(amounts), 0.0), np.where(inside, np.log1p(-amounts), 0.0)]
    if zeros or ones:
        rows += [y == 0.0] * zeros + [y == 1.0] * ones + [inside]
    return np.array(rows, dtype=np.float64)


def evaluate_rows(table, weight, theta, start, stop, order, value, score, hessian, third) -> None:
    """Evaluate weighted row log-likelihoods (without carrier) and packed natural derivatives up to ``order`` (<= 3).

    Writes rows ``start..stop`` for ``theta`` of shape ``(k, n)``; the discrete-mass columns
    occupy the trailing packed positions.
    """
    if masses := len(theta) - 2:
        own2, own3 = comb(masses + 1, 2), comb(masses + 2, 3)
        _mass_rows(
            table[2:], weight, theta[2:], start, stop, order,
            value, score[:, 2:], hessian[:, -own2:], third[:, -own3:],
        )  # fmt: skip
    _rows(table, weight, theta, start, stop, order, value, score, hessian, third)


def row_jets(table: NDArray, theta: NDArray, weight: NDArray, order: int) -> tuple[NDArray, ...]:
    """Return ``(value, score, hessian)`` up to ``order`` (at most 2), evaluated in parallel row blocks."""
    n, k = theta.shape
    jets = [np.empty((n if level <= order else 0, comb(k + level - 1, level))) for level in (1, 2)]
    value, columns, mass = np.empty(n), np.array(theta.T, order="C"), np.array(weight)

    def block(start: int, stop: int) -> None:
        evaluate_rows(
            table, mass, columns, start, stop, order, value, jets[0], jets[1], np.empty((0, 0))
        )

    blocked_rows(block, n)
    return (value, *jets)[: order + 1]


def natural_derivatives(
    table: NDArray, theta: NDArray, weight: NDArray, order: int
) -> NDArray[np.float64]:
    """Return packed weighted natural derivatives of ``order`` 3 or 4.

    Depends on ``y`` only through which rows lie strictly inside ``(0, 1)`` or on a mass.
    """
    (n, k), packed = theta.shape, packed_tuples(theta.shape[1], order)
    columns, mass, result = (
        np.array(theta.T, order="C"),
        np.array(weight),
        np.zeros((n, len(packed))),
    )
    if order == 3:
        jets = np.empty(n), np.empty((n, k)), np.empty((n, comb(k + 1, 2)))
        evaluate_rows(table, mass, columns, 0, n, 3, *jets, result)
        return result
    if k > 2:
        own = comb(k + 1, 4)
        result[:, -own:] = multinomial_natural_derivatives(table[2:].T, theta[:, 2:], weight, 4)
        mass = mass * table[-1]
    inside = np.empty((5, n))
    _fourth(mass, columns[0], columns[1], inside)
    result[:, [packed.index((0,) * (4 - j) + (1,) * j) for j in range(5)]] = inside.T
    return result


# -- the law strictly inside (0, 1), in mean and precision ----------------------------------------


def shapes(mean: NDArray, precision: NDArray) -> tuple[NDArray, NDArray]:
    """Return beta shape parameters ``(a, b) = (mean * precision, (1 - mean) * precision)``."""
    return mean * precision, (1.0 - mean) * precision


def beta_quantile(below: NDArray, above: NDArray, a: NDArray, b: NDArray) -> NDArray:
    """Return the interior beta quantile where lower probability ``below`` and upper probability ``above`` sum to 1.

    Inverts from the smaller tail and clamps to ``[_LOWEST, _HIGHEST]`` strictly inside ``(0, 1)``.
    """
    y = np.where(below <= above, special.betaincinv(a, b, below), special.betainccinv(a, b, above))
    return np.clip(y, _LOWEST, _HIGHEST)


def log_beta_tail(y: NDArray, a: NDArray, b: NDArray, *, upper: bool | NDArray) -> NDArray:
    """Return ``log P(Y > y)`` on ``upper`` rows and ``log P(Y <= y)`` elsewhere for ``y`` in ``[0, 1]``.

    Switches to the continued-fraction log tail where ``betainc`` or ``betaincc`` underflows.
    """
    upper = np.broadcast_to(upper, y.shape)
    chance = np.empty(y.shape)
    for side, read in ((False, special.betainc), (True, special.betaincc)):
        rows = upper == side
        chance[rows] = read(a[rows], b[rows], y[rows])
    with np.errstate(divide="ignore"):
        result = np.log(chance)
    far = (chance < 1e-290) & (y > 0.0) & (y < 1.0)
    for side in (False, True):
        if len(rows := np.flatnonzero(far & (upper == side))):
            at = np.log(y[rows]) - np.log1p(-y[rows])
            result[rows] = log_beta_tail_logit_jets(a[rows], b[rows], at, upper=side, order=0)[0]
    return result


def log_beta_window(lower: NDArray, upper: NDArray, a: NDArray, b: NDArray) -> NDArray:
    """Return ``log P(lower < Y <= upper)`` on ``(0, 1)``, evaluated from whichever tail is smaller on the interval."""
    top = upper * (a + b) > a  # Above the mean, the upper tail is the smaller one.
    larger = log_beta_tail(np.where(top, lower, upper), a, b, upper=top)
    smaller = log_beta_tail(np.where(top, upper, lower), a, b, upper=top)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(larger == -np.inf, -np.inf, larger + np.log1p(-np.exp(smaller - larger)))


def _warmup_beta() -> None:
    """Compile the row kernels on one row, without and with masses."""
    for theta, table in (
        (np.array([[0.5, 2.0]]), share_table(np.array([0.5]), False, False)),
        (np.array([[0.5, 2.0, 1.0]]), share_table(np.array([0.5]), True, False)),
    ):
        row_jets(table, theta, np.ones(1), 2)
    natural_derivatives(table, theta, np.ones(1), 4)


__all__ = [
    "beta_quantile",
    "evaluate_rows",
    "log_beta_tail",
    "log_beta_window",
    "natural_derivatives",
    "row_jets",
    "shapes",
    "share_table",
]
