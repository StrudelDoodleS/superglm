"""Compiled Box-Cox power-transform and truncation-tail jets to order four.

Entry points: :func:`box_cox_into` and :func:`student_t_log_end_into`, called by the generated
modules :mod:`superglm.distributional.kernels._declared.box_cox_t` and
:mod:`superglm.distributional.kernels._declared.box_cox_normal`. Derivatives are packed by total
order, then by order in the second argument.

Method: ``phi(x, power) = expm1(power * x) / power`` is the integral of ``exp(power * t)`` from 0
to ``x``, so its ``k``-th partial in ``power`` is ``Phi_k = integral_0^x t^k exp(power * t) dt``.
For ``|power * x| < 1`` a power series evaluates the highest order and recurses downwards via
``Phi_(k-1) = (x^k exp(power * x) - power * Phi_k) / k``; otherwise the same recurrence runs
upwards. Positivity ``Y > 0`` truncates the standard law at ``c = 1 / |w|`` with
``w = scale * power``. Because ``P(T > c)`` decays as ``|w|**df``, partials of order above ``df``
diverge as ``w -> 0`` and do not exist at ``w = 0``; the truncation term is dropped only where the
largest requested partial is below ``_NEGLIGIBLE``, and returns 0 at ``w = 0`` so the remaining
terms of the log-density keep their derivatives.
"""

from __future__ import annotations

import math

import numpy.random
from numba import njit

from superglm.distributional.kernels._severity_primitives import log_ndtr_01234
from superglm.distributional.kernels._student_t_engines import student_t_log_tail_into

# Digest of imported compiled callees, stamped by tools/generate_severity_families.py:
# Numba's on-disk cache keys a compiled caller on its own source file only.
_CALLEE_DIGEST = "0583e01a310138c912e7e99cc964b85002f9c938783b6281960c8ec1f888adba"

# E_K(w) = sum_j w^j/(j! (j + K + 1)), the integral of t^K exp(w t) from 0 to 1, K = 0..4.
_TERMS = 18
_UNIT_INTEGRAL = tuple(
    tuple(1.0 / (math.factorial(j) * (j + top + 1)) for j in range(_TERMS)) for top in range(5)
)
_NEGLIGIBLE = 1e-17
# Below 1 / _FLAT in |w|, the transform agrees with power = 0 to float64 rounding.
_FLAT = 1e18
# Above NORMAL_DF, the Student-t agrees with the standard normal to float64 rounding wherever its tail is non-negligible.
NORMAL_DF = 1e60


@njit(cache=True, nogil=True, error_model="numpy")
def box_cox_into(x, power, upper, order, out):
    """Write ``phi(x, power)`` and its partials in ``(x, power)`` to ``order`` into ``out``.

    ``x`` may be infinite when ``power * x = -inf``. ``upper`` is unused and kept for the
    declared-engine signature.
    """
    w = power * x
    grown = math.exp(w)
    m1 = m2 = m3 = m4 = 0.0
    if abs(w) < 1.0:
        coefficients = _UNIT_INTEGRAL[order]
        total = coefficients[_TERMS - 1]
        for j in range(_TERMS - 2, -1, -1):
            total = total * w + coefficients[j]
        # total = E_order; E_(k-1) = (exp(w) - w E_k)/k and Phi_k = x^(k+1) E_k.
        if order == 4:
            m4 = total * x * x * x * x * x
            total = (grown - w * total) / 4.0
        if order >= 3:
            m3 = total * x * x * x * x
            total = (grown - w * total) / 3.0
        if order >= 2:
            m2 = total * x * x * x
            total = (grown - w * total) / 2.0
        if order >= 1:
            m1 = total * x * x
            total = grown - w * total
        m0 = total * x
    else:
        inverse = 1.0 / power
        reach = x if grown > 0.0 else 0.0
        m0 = math.expm1(w) * inverse
        if order >= 1:
            m1 = (reach * grown - m0) * inverse
        if order >= 2:
            m2 = (reach * reach * grown - 2.0 * m1) * inverse
        if order >= 3:
            m3 = (reach * reach * reach * grown - 3.0 * m2) * inverse
        if order >= 4:
            m4 = (reach * reach * reach * reach * grown - 4.0 * m3) * inverse
        if grown == 0.0:
            x = w = 0.0
    out[0] = m0
    if order >= 1:
        out[1], out[2] = grown, m1
    if order >= 2:
        out[3], out[4], out[5] = power * grown, x * grown, m2
    if order >= 3:
        out[6], out[7], out[8] = power * power * grown, (1.0 + w) * grown, x * x * grown
        out[9] = m3
    if order >= 4:
        out[10] = power * power * power * grown
        out[11], out[12] = power * (2.0 + w) * grown, x * (2.0 + w) * grown
        out[13], out[14] = x * x * x * grown, m4


@njit(cache=True, nogil=True, error_model="numpy")
def student_t_log_end_into(w, df, upper, order, out):
    """Write ``log P(T <= 1 / |w|)`` and its partials in ``(w, df)`` to ``order`` into ``out``.

    Writes zeros when ``1 / |w| > _FLAT`` or every requested partial falls below ``_NEGLIGIBLE``.
    ``upper`` is unused and kept for the declared-engine signature.
    """
    count = (order + 1) * (order + 2) // 2
    c = 1.0 / abs(w)
    # Bound P(T > c) <= f(c) * (1 / c + c / df) and scale by c times log-slope per order.
    beyond = 0.4 * (1.0 / c + c / df) * math.exp(-0.5 * (df + 1.0) * math.log1p(c * c / df))
    steep = (min(df, c * c) + 4.0) * c
    if c > _FLAT or not beyond * max(steep, 1.0) ** order > _NEGLIGIBLE:
        out[:count] = 0.0
        return
    if df >= NORMAL_DF:
        out[:count] = 0.0
        d0, d1, d2, d3, d4 = log_ndtr_01234(c, order)
        out[0] = d0
        if order >= 1:
            out[1] = d1
        if order >= 2:
            out[3] = d2
        if order >= 3:
            out[6] = d3
        if order >= 4:
            out[10] = d4
    else:
        student_t_log_tail_into(c, df, False, order, out)
    # Convert partials in (c, df) to partials in (w, df), c = 1 / |w|, for each df order q.
    turn = -c * c if w > 0.0 else c * c
    for q in range(order):
        one = out[(q + 1) * (q + 2) // 2 + q]
        two = out[(q + 2) * (q + 3) // 2 + q] if q + 2 <= order else 0.0
        three = out[(q + 3) * (q + 4) // 2 + q] if q + 3 <= order else 0.0
        four = out[(q + 4) * (q + 5) // 2 + q] if q + 4 <= order else 0.0
        out[(q + 1) * (q + 2) // 2 + q] = turn * one
        if q + 2 <= order:
            out[(q + 2) * (q + 3) // 2 + q] = c**3 * (c * two + 2.0 * one)
        if q + 3 <= order:
            third = c * (c * three + 6.0 * two) + 6.0 * one
            out[(q + 3) * (q + 4) // 2 + q] = turn * c * c * third
        if q + 4 <= order:
            fourth = c * (c * (c * four + 12.0 * three) + 36.0 * two) + 24.0 * one
            out[(q + 4) * (q + 5) // 2 + q] = c**5 * fourth


__all__ = ["NORMAL_DF", "box_cox_into", "student_t_log_end_into"]
