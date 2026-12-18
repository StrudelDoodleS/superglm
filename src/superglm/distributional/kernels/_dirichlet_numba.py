"""The Dirichlet's natural row kernel: value to third derivatives, for any number of components.

With ``A = sum a_j`` and ``y`` the shares,

    l = w [log Gamma(A) - sum log Gamma(a_j) + sum (a_j - 1) log y_j].

``l`` and its score vary between rows by about ``1`` and ``sqrt(a_j)``, against terms of size
``A log A``, so each is summed as a departure from the mean share ``a_j / A``. The log-gammas and
polygammas enter less their logarithmic parts (``_stirling``), which leave

    l / w + sum log y_j = sum a_j log r_j + sum g(a_j) - g(A),   r_j = y_j A / a_j,

and ``sum a_j (r_j - 1) = 0`` is taken off the first sum, so that a rounding of ``log r_j`` enters
it times ``r_j - 1``. The curvature's logarithmic parts differ by ``a_j`` times the other
components' share.
"""

from __future__ import annotations

import math

import numpy.random
from numba import njit

from superglm.distributional.kernels._severity_primitives import (
    _GNORM,
    _HALF_LOG_TWO_PI,
    _SRES,
    _series,
)

# Digest of the compiled callee above, stamped by ``tools/generate_severity_families.py``:
# Numba's on-disk cache keys a compiled caller on its own file only.
_CALLEE_DIGEST = "f334d099878c37ff1642faf0eedae093f4fb5cb290f44878db4dc23fdcd7cc3b"

# Stirling's series start here, where ten terms leave a rounding of each sum.
_ASYMPTOTIC = 10.0
_LOG_GAMMA, _DIGAMMA, _TRIGAMMA, _TETRAGAMMA = (series[:10] for series in (_GNORM, *_SRES[:3]))


@njit(cache=True, error_model="numpy", nogil=True)
def _stirling(a, order):
    """``a log a - a - log Gamma(a)`` and, to ``order``, ``a (psi(a) - log a)``,
    ``a^2 psi'(a) - a`` and ``a^3 psi''(a) + a``.

    Stirling's series at ``b = a + m >= 10``, and the recurrence's ``m`` terms from it to ``a``;
    NaN unless ``a`` is positive.
    """
    b, product = a, 1.0
    q1 = q2 = q3 = 0.0
    while 0.0 < b < _ASYMPTOTIC:
        product *= b
        q = a / b
        q1 += q
        q2 += q * q
        q3 += q * q * q
        b += 1.0
    log_a = math.log(a)
    log_b = math.log(b) if b > a else log_a
    x = 1.0 / (b * b)
    g = 0.5 * log_b - _HALF_LOG_TWO_PI - b * _series(_LOG_GAMMA, x)
    if b > a:
        g += (a * log_a - a) - (b * log_b - b) + math.log(product)
    if order == 0:
        return g, 0.0, 0.0, 0.0
    r = a / b
    s0 = r * (b * _series(_DIGAMMA, x) - 0.5) - q1 + a * (log_b - log_a)
    s1 = s2 = 0.0
    if order >= 2:
        s1 = r * r * (b * _series(_TRIGAMMA, x) + 0.5) + q2 - a * (1.0 - r)
    if order >= 3:
        s2 = r * r * r * (b * _series(_TETRAGAMMA, x) - 1.0) - 2.0 * q3 + a * (1.0 - r * r)
    return g, s0, s1, s2


@njit(cache=True, nogil=True, error_model="numpy")
def _rows(log_shares, weight, alpha, start, stop, order, value, score, hessian, third):
    """Rows ``start..stop`` of ``l + w sum_j log y_j`` and its derivatives to ``order``.

    ``log_shares`` and ``alpha`` are ``(K, n)``; ``score``, ``hessian`` and ``third`` are packed
    ``(n, C)``, an order past ``order`` unread. An entry past float64's range is written
    non-finite, or zero where it underflows.
    """
    components = alpha.shape[0]
    for i in range(start, stop):
        mass = weight[i]
        total = 0.0
        for j in range(components):
            total += alpha[j, i]
        summed, t0, t1, t2 = _stirling(total, order)
        summed = -summed
        # An entry of the Hessian, and of the third derivatives, off their diagonal.
        mixed2 = mass * ((1.0 + t1 / total) / total)
        mixed3 = mass * ((t2 / total - 1.0) / total / total)
        at2 = at3 = 0
        for j in range(components):
            a = alpha[j, i]
            others = 0.0
            for k in range(components):
                if k != j:
                    others += alpha[k, i]
            log_ratio = log_shares[j, i] + math.log1p(others / a)
            g, s0, s1, s2 = _stirling(a, order)
            summed += a * (log_ratio - math.expm1(log_ratio)) + g
            if order == 0:
                continue
            mean, rest = a / total, others / total
            score[i, j] = mass * (log_ratio + (mean * t0 - s0) / a)
            if order == 1:
                continue
            left = components - j
            for k in range(1, left):
                hessian[i, at2 + k] = mixed2
            hessian[i, at2] = mass * ((mean * mean * t1 - s1 - a * rest) / a / a)
            at2 += left
            if order == 2:
                continue
            for k in range(1, left * (left + 1) // 2):
                third[i, at3 + k] = mixed3
            cubed = mean * mean * mean * t2 - s2 + a * rest * (1.0 + mean)
            third[i, at3] = mass * (cubed / a / a / a)
            at3 += left * (left + 1) // 2
        value[i] = mass * summed


_POOLED_ROW_KERNELS = (_rows,)
