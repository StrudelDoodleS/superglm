"""Exact intervals for a Poisson mean."""

from __future__ import annotations

import numpy as np
import scipy.spatial  # noqa: F401  (scipy.stats enters scipy.spatial; see tests/test_import_compat.py)
from numpy.typing import ArrayLike, NDArray
from scipy import stats


def garwood_interval(actual: ArrayLike, alpha: float) -> tuple[NDArray, NDArray]:
    """Return the exact two-sided ``1 - alpha`` interval for a Poisson mean.

    Garwood's interval (Garwood 1936, *Biometrika* 28(3/4), 437-442), the
    Clopper-Pearson construction carried to the Poisson: for an observed count
    ``x`` the limits are ``chi2.ppf(alpha / 2, 2 x) / 2`` and the upper
    ``alpha / 2`` quantile ``chi2.isf(alpha / 2, 2 x + 2) / 2``, read from the
    upper tail so that a small ``alpha`` is not lost in ``1 - alpha / 2``, with
    the lower limit 0 at ``x = 0``. Each tail holds at most ``alpha / 2``
    whatever the mean, so the interval covers at least ``1 - alpha``. A count
    that is not a whole number
    (a frequency-weighted or prior-weighted total) takes the same formula, the
    chi-square on fractional degrees of freedom being the gamma law.

    Divide both limits by an expected count to read the interval as actual
    over expected.

    Parameters
    ----------
    actual : array-like
        Observed totals, each finite and nonnegative.
    alpha : float
        Two-sided level, inside ``(0, 1)``.

    Returns
    -------
    lower, upper : ndarray
        The limits for each count.

    Examples
    --------
    >>> from superglm.stats import garwood_interval
    >>> lower, upper = garwood_interval([0, 10], 0.05)
    >>> [round(float(v), 4) for v in lower], [round(float(v), 4) for v in upper]
    ([0.0, 4.7954], [3.6889, 18.3904])
    """
    x = np.asarray(actual, dtype=np.float64)
    if not np.all(np.isfinite(x) & (x >= 0.0)):
        raise ValueError("garwood_interval needs finite nonnegative counts in actual")
    level = float(alpha)
    if not 0.0 < level < 1.0:
        raise ValueError(f"alpha must lie strictly inside (0, 1), got {alpha!r}")
    positive = x > 0.0
    lower = np.zeros_like(x)
    lower[positive] = stats.chi2.ppf(level / 2.0, 2.0 * x[positive]) / 2.0
    upper = stats.chi2.isf(level / 2.0, 2.0 * x + 2.0) / 2.0
    return lower, upper
