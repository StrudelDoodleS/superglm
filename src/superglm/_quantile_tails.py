"""Randomised quantile residuals read from the log tails of each row's law.

A row's randomised PIT is ``u = a + (b - a) r`` on the jump ``[a, b] = [F(y-), F(y)]`` of its
distribution function, ``r`` uniform on ``[0, 1)`` (Dunn and Smyth 1996, *JCGS* 5(3)); a
continuous row's jump is the point ``a = b``. Its residual is ``Phi^-1(u)``. Far in the upper
tail ``u`` rounds to 1, and ``1 - u`` loses every digit it had, so the residual is read from
the two tails instead:

    u     = a (1 - r) + b r,
    1 - u = (1 - a)(1 - r) + (1 - b) r,

each a sum of two nonnegative terms, so each is formed in logs from the four log tails ``log
a``, ``log b``, ``log(1 - a)`` and ``log(1 - b)`` without cancellation. The normal quantile is
taken on the smaller tail through SciPy's ``ndtri_exp``, the inverse of ``log Phi``, so the
residual keeps its place out to what float64 holds: a tail is read down to the least positive
float64, ``2**-1074``, and one below it is read there, at ``|z| = 38.47``.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg  # noqa: F401  (scipy.special enters it; tests/test_import_compat.py)
from numpy.typing import NDArray
from scipy import special

#: ``log 2**-1074``, the log of the least positive float64, where a tail below it is read.
LOG_LEAST_TAIL = math.log(2.0**-1074)


def drawn_log_tails(
    log_a: NDArray, log_b: NDArray, log_sa: NDArray, log_sb: NDArray, r: NDArray
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``log u`` and ``log(1 - u)`` of the draw ``u = a + (b - a) r`` on the jump ``[a, b]``,
    from the log tails ``log a``, ``log b``, ``log(1 - a)`` (``log_sa``) and ``log(1 - b)``
    (``log_sb``). At ``r = 1`` they are ``log b`` and ``log(1 - b)``, a continuous row's."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_r, log_rest = np.log(r), np.log1p(-r)
        return (
            np.logaddexp(log_a + log_rest, log_b + log_r),
            np.logaddexp(log_sa + log_rest, log_sb + log_r),
        )


def normal_scores(log_lower: NDArray, log_upper: NDArray) -> NDArray[np.float64]:
    """``Phi^-1`` of each probability given by its two tails in logs, ``log u`` and
    ``log(1 - u)``, read from the smaller tail. A tail below float64's range is read at
    ``LOG_LEAST_TAIL``, ``|z| = 38.47``; a tail of zero gives an infinite score."""
    lower, upper = (
        np.where(np.isfinite(t), np.maximum(t, LOG_LEAST_TAIL), t)
        for t in (np.asarray(log_lower, dtype=np.float64), np.asarray(log_upper, dtype=np.float64))
    )
    return np.where(lower <= upper, special.ndtri_exp(lower), -special.ndtri_exp(upper))


def residual_tails(
    quantile: NDArray,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Each residual's tails as a band reads them: ``Phi(z)``, ``log Phi(z)`` and
    ``log Phi(-z)``.

    A band reads each side's tail in logs wherever float64 cannot hold it as a probability: a
    residual whose ``Phi(z)`` rounds to 1 keeps its upper tail, and one below about ``-37.7``,
    where ``ndtr`` rounds to 0, its lower tail. ``Phi(z)`` is then ``exp(log Phi(z))``, the
    subnormal float64 rounds the tail to.
    """
    z = np.asarray(quantile, dtype=np.float64)
    lower, log_lower = special.ndtr(z), special.log_ndtr(z)
    with np.errstate(under="ignore"):
        pit = np.where(lower == 0.0, np.exp(log_lower), lower)
    return pit, log_lower, special.log_ndtr(-z)
