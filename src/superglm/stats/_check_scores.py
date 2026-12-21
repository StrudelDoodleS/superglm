"""Statistical scoring and order-statistic thinning primitives for model checks.

Pure numerical helpers shared across core model checks
(:mod:`superglm.inference.checks`, :mod:`superglm.distributional.tail_checks`)
and the editor's check panels (:mod:`superglm.editor.checks`):

* Q-Q / worm order-statistic thinning (:func:`evenly_spaced`,
  :func:`shown_order_statistics`);
* Fay-Feuer gamma-matched actual-over-expected Westfall-Young scores and
  matching intervals (:func:`ae_read`, :func:`ae_gamma`, :func:`ae_scores`,
  :func:`ae_interval`);
* binned residual central moments (:func:`bin_moments`);
* Anscombe-Glynn (1983) kurtosis normal scores and Royston-Wright (2000)
  Q-statistics (:func:`anscombe_glynn`, :func:`q_scores`, :func:`q_moments`,
  :func:`q_table`).
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy import special

from superglm.stats.bands import (
    _EPS,
    _LEAST_NORMAL,
    MOMENT_MIN_ROWS,
    _dagostino,
    _log_chi2_tails,
    _sd_edges,
)

#: Rows a group needs for its kurtosis to be read: Anscombe and Glynn's transform
#: is stated from 20 rows (D'Agostino, Belanger and D'Agostino 1990).
KURTOSIS_MIN_ROWS = 20
#: Order statistics a Q-Q check sends evenly spaced, beside its ends and outliers.
QQ_DISPLAY_POINTS = 800
#: Lowest and highest order statistics a Q-Q check always sends.
QQ_ENDS = 10


def evenly_spaced(positions: NDArray[np.intp], budget: int = QQ_DISPLAY_POINTS) -> NDArray[np.intp]:
    """``positions``, or ``budget`` of them evenly by rank, the first and last kept."""
    if len(positions) <= budget:
        return positions
    return positions[np.rint(np.linspace(0, len(positions) - 1, budget)).astype(np.intp)]


def shown_order_statistics(
    z: NDArray,
    lower: NDArray,
    upper: NDArray,
    outside: NDArray[np.bool_],
    *,
    budget: int,
    ends: int,
) -> NDArray[np.intp]:
    """Order statistics a Q-Q or worm check keeps, sorted.

    Keeps ``budget`` evenly spaced positions, ``ends`` at each tail, and
    ``budget`` of the points ``outside`` the band beside the farthest point
    beyond each edge where any point leaves that side.
    """
    n = len(z)
    tails = np.r_[np.arange(min(ends, n)), np.arange(max(n - ends, 0), n)]
    farthest = [int(np.argmax(gap)) for gap in (lower - z, z - upper) if np.any(gap > 0.0)]
    shown = np.r_[
        evenly_spaced(np.flatnonzero(outside), budget),
        np.asarray(farthest, dtype=np.intp),
    ]
    return np.union1d(np.union1d(evenly_spaced(np.arange(n), budget), tails), shown).astype(np.intp)


def ae_read(se: NDArray[np.float64]) -> NDArray[np.bool_]:
    """The cells actual over expected reads: those whose ratio has a finite, positive SE."""
    return np.isfinite(se) & (se > 0.0)


def ae_gamma(se: NDArray, log_zero: NDArray) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """The cells whose ratio is read as a gamma, and the gamma's shape in each, ``se^-2``.

    A total of outcomes that cannot be negative is skewed, the more so the fewer its rows. Its
    ratio is matched to the gamma of mean 1 and variance ``se^2``, as Fay and Feuer (1997,
    Statistics in Medicine 16, 791-801) match a weighted sum's. The gamma's skewness is ``2
    se``, so below an SE of ``sqrt(eps)`` it is the normal to float64, and is read as one.
    """
    cells = ae_read(se) & (se >= math.sqrt(_EPS)) & ~np.isnan(log_zero)
    return cells, np.maximum(se[cells] ** -2.0, _EPS)


def ae_scores(ratio: NDArray, se: NDArray, log_zero: NDArray) -> NDArray[np.float64]:
    """Each cell's score, the normal score of the chance of a ratio at least this far from 1 on
    its own side; ``ratio`` may hold a row of cells per replicate, every one of them read
    (:func:`ae_read`).

    A ratio read as a gamma (:func:`ae_gamma`) has the gamma's upper tail above 1, and its
    lower tail otherwise, never below the chance that the cell's total is zero: without that, a
    cell whose outcomes are mostly zero would score without limit whenever they all are. Any
    other scores ``|ratio - 1| / se``. The replicates' largest score is the single-step min-p
    statistic of Westfall and Young (1993), which puts cells of unequal skew on one scale.
    """
    scores = np.abs(ratio - 1.0) / se
    cells, shape = ae_gamma(se, log_zero)
    if np.any(cells):
        # A total that underflowed to zero is read at the least normal float, so its log is finite.
        at = np.maximum(ratio[..., cells], _LEAST_NORMAL)
        low, high = _log_chi2_tails(2.0 * shape * at, 2.0 * shape, np.log(2.0 * shape) + np.log(at))
        tail = np.where(at > 1.0, high, np.maximum(low, log_zero[cells]))
        scores[..., cells] = -special.ndtri_exp(tail)
    return scores


def ae_interval(
    ratio: NDArray, se: NDArray, log_zero: NDArray, z: float | None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each cell's interval, which leaves out 1 exactly where its score is above ``z``; NaN in a
    cell that is not read.

    With ``b`` the ratio above 1 and ``a`` the one below whose scores are ``z``, it is
    ``[ratio - (b - 1), ratio + (1 - a)]``, ``ratio -/+ z se`` where the ratio is read as a
    normal. ``a`` is zero where the chance of a zero total keeps every low ratio's score at or
    below ``z``, and an interval of outcomes that cannot be negative stops at zero.
    """
    read = ae_read(se)
    if z is None or not np.any(read):
        return np.full(ratio.shape, np.nan), np.full(ratio.shape, np.nan)
    ratio, se = np.where(read, ratio, np.nan), np.where(read, se, np.nan)
    below, above = z * se, z * se
    cells, shape = ae_gamma(se, log_zero)
    if np.any(cells):
        log_cut = float(special.log_ndtr(-z))
        # The gamma's edges are the squares of an SD's on ``2 shape`` degrees of freedom.
        a, b = (edge**2 for edge in _sd_edges(2.0 * shape, math.exp(log_cut), log_cut))
        below[cells] = np.where(log_zero[cells] >= log_cut, 1.0, np.maximum(1.0 - a, 0.0))
        above[cells] = np.maximum(b - 1.0, 0.0)
    least = np.where(np.isnan(log_zero), -np.inf, 0.0)
    lower, upper = np.maximum(ratio - above, least), ratio + below
    # The score decides, so an edge whose rounding puts 1 on its other side is moved to 1's side.
    outside = ae_scores(ratio, se, log_zero) > z
    high, low = outside & (ratio > 1.0), outside & (ratio < 1.0)
    lower = np.where(high, np.maximum(lower, np.nextafter(1.0, 2.0)), np.minimum(lower, 1.0))
    upper = np.where(low, np.minimum(upper, np.nextafter(1.0, 0.0)), np.maximum(upper, 1.0))
    return lower, upper


def bin_moments(z: NDArray, codes: NDArray[np.intp], width: int) -> tuple[NDArray, ...]:
    """Each bin's count, mean, sample SD and moment-ratio skewness of ``z``'s rows, one row of
    bins per row of ``z``; the mean NaN in an empty bin, the SD and skewness below
    ``MOMENT_MIN_ROWS``. Central moments are summed about each bin's mean."""
    z = np.atleast_2d(z)
    count = len(z)
    cells = (codes[None, :] + width * np.arange(count)[:, None]).ravel()
    n = np.bincount(codes, minlength=width).astype(np.float64)

    def sums(values: NDArray) -> NDArray:
        return np.bincount(cells, weights=values.ravel(), minlength=count * width).reshape(
            count, width
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        mean = sums(z) / n
        centred = z - mean[:, codes]
        m2, m3 = sums(centred**2) / n, sums(centred**3) / n
        read = n >= MOMENT_MIN_ROWS
        sd = np.where(read, np.sqrt(m2 * n / (n - 1.0)), np.nan)
        skew = np.where(read, m3 / m2**1.5, np.nan)
    return n, np.where(n >= 1.0, mean, np.nan), sd, skew


def anscombe_glynn(n: NDArray, kurtosis: NDArray) -> NDArray[np.float64]:
    """Anscombe and Glynn's (1983) normal score of the moment-ratio kurtosis of ``n`` iid normal
    values, as ``scipy.stats.kurtosistest`` forms it; NaN below ``KURTOSIS_MIN_ROWS``. Past the
    pole of its cube root, where a kurtosis near its least value, 1, lies in a group of more
    than about 30, the transform reads nothing, and the score is its limit there, ``-inf``."""
    m = np.where(n >= KURTOSIS_MIN_ROWS, n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = np.sqrt(
            24.0 * m * (m - 2.0) * (m - 3.0) / ((m + 1.0) ** 2 * (m + 3.0) * (m + 5.0))
        )
        x = (kurtosis - 3.0 * (m - 1.0) / (m + 1.0)) / spread
        # The skewness of the kurtosis's own null, and the shape Anscombe and Glynn match to it.
        root_beta1 = (
            6.0
            * (m * m - 5.0 * m + 2.0)
            / ((m + 7.0) * (m + 9.0))
            * np.sqrt(6.0 * (m + 3.0) * (m + 5.0) / (m * (m - 2.0) * (m - 3.0)))
        )
        a = 6.0 + 8.0 / root_beta1 * (2.0 / root_beta1 + np.sqrt(1.0 + 4.0 / root_beta1**2))
        denominator = 1.0 + x * np.sqrt(2.0 / (a - 4.0))
        z = (1.0 - 2.0 / (9.0 * a) - np.cbrt((1.0 - 2.0 / a) / denominator)) / np.sqrt(
            2.0 / (9.0 * a)
        )
    return np.where(denominator > 0.0, z, np.where(np.isnan(denominator), np.nan, -np.inf))


def q_scores(n, mean, variance, skewness, kurtosis) -> NDArray[np.float64]:
    """Royston and Wright's (2000) Q-statistics of groups of ``n`` rows: each moment read through
    its null under iid N(0, 1) as a standard normal score, positive where the moment is too
    large. The mean's is ``sqrt(n) mean``, exact; the unbiased variance's comes from ``(n - 1)
    variance`` on chi-square with ``n - 1`` degrees, exact and read in logs below float64's
    range; the moment-ratio skewness's is D'Agostino's ``Z`` from ``MOMENT_MIN_ROWS`` rows, and
    the kurtosis's Anscombe and Glynn's from ``KURTOSIS_MIN_ROWS``. A moment not read is NaN.
    The arrays broadcast together, and the last axis of the result holds the four scores."""
    n, mean, variance, skewness, kurtosis = np.broadcast_arrays(
        np.asarray(n, dtype=np.float64), mean, variance, skewness, kurtosis
    )
    spread = np.full(n.shape, np.nan)
    read = (n >= 2.0) & np.isfinite(variance)
    if np.any(read):
        k = n[read] - 1.0
        below, above = _log_chi2_tails(k * variance[read], k)
        with np.errstate(divide="ignore"):
            spread[read] = np.where(
                below < above, special.ndtri_exp(below), -special.ndtri_exp(above)
            )
    scale, delta, alpha = _dagostino(n)
    with np.errstate(invalid="ignore"):
        skew = delta * np.arcsinh(skewness * scale / alpha)
    return np.stack([mean * np.sqrt(n), spread, skew, anscombe_glynn(n, kurtosis)], axis=-1)


def q_moments(z: NDArray, codes: NDArray[np.intp], width: int) -> tuple[NDArray, ...]:
    """Each group's count, mean, unbiased variance, and moment-ratio skewness and kurtosis of
    ``z``'s rows, one row of ``width`` groups per row of ``z``, as ``q_statistics`` forms them.
    Central moments are summed about each group's mean."""
    count = len(z)
    cells = (codes[None, :] + width * np.arange(count)[:, None]).ravel()
    n = np.bincount(codes, minlength=width).astype(np.float64)

    def sums(values: NDArray) -> NDArray:
        return np.bincount(cells, weights=values.ravel(), minlength=count * width).reshape(
            count, width
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        mean = sums(z) / n
        centred = z - mean[:, codes]
        m2, m3, m4 = (sums(centred**power) / n for power in (2, 3, 4))
        return n, mean, m2 * n / (n - 1.0), m3 / m2**1.5, m4 / m2**2


def q_table(z: NDArray, codes: NDArray[np.intp], width: int) -> NDArray[np.float64]:
    """The Q-statistics of each row of ``z`` (:func:`q_scores`): a row per group of ``codes``,
    then, over several groups, one of every value, ``(rows of z, rows of the table, 4)``."""
    table = q_scores(*q_moments(z, codes, width))
    if width == 1:
        return table
    overall = q_scores(*q_moments(z, np.zeros(z.shape[1], dtype=np.intp), 1))
    return np.concatenate([table, overall], axis=1)
