"""Exact limits for a Poisson mean: Garwood's central interval.

For a count ``A`` drawn from ``Poisson(m)``, the central ``1 - alpha`` interval of
Garwood (1936, *Biometrika* 28(3/4), 437-442) is

    ``[chi2.ppf(alpha / 2, 2 A) / 2, chi2.ppf(1 - alpha / 2, 2 A + 2) / 2]``,

with the lower limit 0 at ``A = 0``. A chi-square quantile on ``2 a`` degrees,
halved, is the regularised incomplete gamma function's inverse at shape ``a``,
so the limits are ``P^{-1}(A, alpha / 2)`` and ``Q^{-1}(A + 1, alpha / 2)``.
They are continuous in ``A``, so a total of weighted counts that is not a whole
number needs no rounding.

The interval inverts the exact two-sided test that puts ``alpha / 2`` in each
tail: ``m`` lies below the lower limit exactly when ``P(X >= A) < alpha / 2``,
and above the upper limit exactly when ``P(X <= A) < alpha / 2``, for
``X ~ Poisson(m)`` and whole ``A`` (the gamma-Poisson identity
``P(X >= A) = P(A, m)``). Each limit's coverage is at least ``1 - alpha / 2``;
the interval is conservative because the count is discrete. R's
``poisson.test`` reports it as the exact interval, and Ulm (1990, *Am. J.
Epidemiol.* 131(2), 373-375) applies it to a standardised ratio of observed
over expected counts by dividing both limits by the expected count.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg
from numpy.typing import ArrayLike, NDArray
from scipy import special


def garwood_interval(
    actual: ArrayLike, alpha: float = 0.05
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return Garwood's exact two-sided ``1 - alpha`` limits on a Poisson mean.

    ``actual`` is one count or an array of them, each a finite number at least 0;
    a total of weighted counts need not be whole. The lower limit is
    ``chi2.ppf(alpha / 2, 2 actual) / 2`` (0 at a count of 0) and the upper
    ``chi2.ppf(1 - alpha / 2, 2 actual + 2) / 2``, each computed as the inverse
    regularised incomplete gamma function in its own tail, so neither reads
    ``1 - alpha / 2`` rounded. The limits are on the count's own scale: divide
    both by an expected count for the interval of an observed-over-expected
    ratio. At 95%, a count of 0 gives ``(0, 3.689)`` and a count of 1
    ``(0.0253, 5.572)``.

    Raises
    ------
    ValueError
        If a count is negative or not finite, or ``alpha`` lies outside ``(0, 1)``.
    """
    counts = np.asarray(actual, dtype=np.float64)
    level = float(alpha)
    if not 0.0 < level < 1.0:
        raise ValueError(f"garwood_interval: alpha must lie in (0, 1); got {alpha!r}")
    if not np.all(np.isfinite(counts) & (counts >= 0.0)):
        raise ValueError("garwood_interval: each count must be a finite number at least 0")
    half = level / 2.0
    positive = counts > 0.0
    lower = np.zeros(counts.shape)
    lower[positive] = special.gammaincinv(counts[positive], half)
    upper = special.gammainccinv(counts + 1.0, half)
    return lower, np.asarray(upper, dtype=np.float64)


__all__ = ["garwood_interval"]
