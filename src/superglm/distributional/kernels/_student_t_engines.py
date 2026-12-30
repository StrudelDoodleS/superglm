"""Compiled Student-t log-density and log-tail jets in ``(z, df)`` to order four.

Entry points: ``student_t_level`` evaluates the normalising-constant residual
``c(df)`` and its derivatives; ``student_t_log_density`` and
``student_t_log_tail_into`` return the log density and either log tail with
partials in ``(z, df)`` packed by total order, then by order in ``df``, for
``df >= 1`` and standardised residual ``z``. All three are called by the
generated ``_declared.student_t`` module.

Method: the log density is ``c(df) - log(2 pi) / 2 - (df + 1) / 2 * log1p(z^2 / df)``,
where ``c(df) = lgamma((df + 1) / 2) - lgamma(df / 2) - log(df / 2) / 2`` decays
as ``-1 / (4 df)``. From ``df = 16`` upwards ``c(df)`` uses its asymptotic series
(DLMF 5.11.8 at ``h = 1/2`` minus 5.11.1); below 16 it steps upwards by the gamma
recurrence so no pair of large log-gammas is subtracted. For ``z >= 0`` the upper
tail is integrated in ``r = sqrt(df / 2 * log1p(t^2 / df))``, where the integrand
is ``exp(-r^2)`` times a slowly varying factor, using 48 Gauss-Legendre nodes up
to relative cut-off ``exp(-44)``. Pure ``df`` partials are tail expectations of
density derivatives centred at the endpoint score; all other partials follow in
closed form from the hazard ``h = f / S``. Negative ``z`` uses ``1 - S(-z)``.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.random
from numba import njit

from superglm.distributional.kernels._severity_primitives import _BERNOULLI, _HALF_LOG_TWO_PI

_SERIES_FROM, _STEPS = 16.0, 8
# Asymptotic coefficients for d^m c / d df^m = sum_{k>=1} _LEVEL_m[k - 1] / df^(2k - 1 + m).
_LEVEL = [
    (2.0 - 2.0 ** (1 - 2 * k)) * p / (q * 2 * k * (2 * k - 1)) * 2.0 ** (2 * k - 1)
    for k, (p, q) in enumerate(_BERNOULLI[:12], 1)
]
_LEVEL_0, _LEVEL_1, _LEVEL_2, _LEVEL_3, _LEVEL_4 = (
    tuple(
        float((-1.0) ** (order + 1) * math.prod(range(2 * k - 1, 2 * k - 1 + order)) * coefficient)
        for k, coefficient in enumerate(_LEVEL, 1)
    )
    for order in range(5)
)
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(48)
# Relative truncation cut-off exp(-_REACH) for the tail quadrature.
_REACH = 44.0


@njit(cache=True, nogil=True, error_model="numpy")
def _series(coefficients, x):
    """Evaluate the polynomial ``sum_k coefficients[k] * x**k`` by Horner's rule."""
    total = 0.0
    for index in range(len(coefficients) - 1, -1, -1):
        total = total * x + coefficients[index]
    return total


@njit(cache=True, nogil=True, error_model="numpy")
def student_t_level(df, order):
    """Return ``c(df)`` and its derivatives to ``order`` (entries above ``max(order, 2)`` are zero)."""
    top, c0, c1, c2, c3, c4 = df, 0.0, 0.0, 0.0, 0.0, 0.0
    if df < _SERIES_FROM:
        # c(df) = c(df + 16) + log(df)/2 - log(df + 1) + log(df + 2) - ... + log(df + 16)/2.
        top = df + 2.0 * _STEPS
        above = below = 1.0
        ends = 0.5 / df, 0.5 / top
        c1 = ends[0] - ends[1]
        c2 = 2.0 * (ends[1] * ends[1] - ends[0] * ends[0])
        if order >= 3:
            c3 = 8.0 * (ends[0] ** 3 - ends[1] ** 3)
            c4 = 48.0 * (ends[1] ** 4 - ends[0] ** 4)
        for step in range(_STEPS):
            odd = df + 2.0 * step + 1.0
            even = odd + 1.0
            inverse = 1.0 / (odd * even)
            a, b = even * inverse, odd * inverse
            above *= even
            below *= odd
            c1 += b - a
            c2 += a * a - b * b
            if order >= 3:
                c3 += 2.0 * (b * b * b - a * a * a)
                c4 += 6.0 * (a * a * a * a - b * b * b * b)
        c0 = math.log(above / below * math.sqrt(df / top))
    inverse = 1.0 / top
    x = inverse * inverse
    c0 += _series(_LEVEL_0, x) * inverse
    c1 += _series(_LEVEL_1, x) * x
    c2 += _series(_LEVEL_2, x) * x * inverse
    if order >= 3:
        c3 += _series(_LEVEL_3, x) * x * x
        c4 += _series(_LEVEL_4, x) * x * x * inverse
    return c0, c1, c2, c3, c4


@njit(cache=True, nogil=True, error_model="numpy")
def _log_ratio(z, df):
    """Evaluate ``log1p(z**2 / df)`` without overflowing ``z**2``."""
    x = z * z / df
    return math.log1p(x) if x < 1e16 else 2.0 * math.log(abs(z)) - math.log(df)


@njit(cache=True, nogil=True, error_model="numpy")
def _df_scores(q, u, df, level, order):
    """Return partials 1 to 4 of ``log f`` in ``df`` at fixed standardised point (3 and 4 from ``order = 3``).

    Expects ``q = log1p(t**2 / df)`` and ``u = 1 - exp(-q)``. Terms are grouped so
    that no intermediate has a lower order in ``1 / df`` than the result.
    """
    e, inverse = 1.0 - u, 1.0 / df
    apart = q - u
    if u < 0.1:  # q = 2 atanh(s)
        s = u / (2.0 - u)
        x = s * s
        apart = s * (u + 2.0 * x * (1 / 3 + x * (1 / 5 + x * (1 / 7 + x * (1 / 9 + x / 11)))))
    v = u * inverse
    g1 = level[1] + 0.5 * (v - apart)
    g2 = level[2] + 0.5 * v * (u - (1.0 + e) * inverse)
    if order < 3:
        return g1, g2, 0.0, 0.0
    v *= inverse
    g3 = level[3] + v * ((1.0 + e + e * e) * inverse - u * (e + 0.5))
    v *= inverse
    g4 = level[4] + v * (
        u * (1.0 + 2.0 * e + 3.0 * e * e) - 3.0 * (1.0 + e) * (1.0 + e * e) * inverse
    )
    return g1, g2, g3, g4


@njit(cache=True, nogil=True, error_model="numpy")
def _z_parts(z, df):
    """Return ``(1 / D, z / D, z**2 / D, df / D)`` for ``D = df + z**2`` without overflow."""
    size = abs(z)
    over = 1.0 / (size + df / size) if size > 1.0 else size / (df + size * size)
    a = over / size if size > 1.0 else 1.0 / (df + size * size)
    return a, math.copysign(over, z), over * size, a * df


@njit(cache=True, nogil=True, error_model="numpy")
def student_t_log_density(z, df, level, order):
    """Return ``log f(z; df)`` and its packed partials in ``(z, df)`` to order 2 (or 4 when ``order >= 3``).

    ``level`` must be ``student_t_level(df, order)``; trailing slots stay zero for ``order < 3``.
    """
    q = _log_ratio(z, df)
    n = df + 1.0
    j0 = level[0] - 0.5 * n * q - _HALF_LOG_TWO_PI
    j1 = j2 = j3 = j4 = j5 = j6 = j7 = j8 = j9 = j10 = j11 = j12 = j13 = j14 = 0.0
    if order >= 1:
        a, b, u, e = _z_parts(z, df)
        g1, g2, g3, g4 = _df_scores(q, u, df, level, order)
        j1 = -n * b
        j2 = g1
        apart = u - a
        j3 = -n * a * (e - u)
        j4 = -b * apart
        j5 = g2
    if order >= 3:
        j6 = -2.0 * n * a * b * (u - 3.0 * e)
        j7 = -a * (3.0 * u - a - 4.0 * u * apart)
        j8 = 2.0 * a * b * apart
        j9 = g3
        j10 = -6.0 * n * a * a * (8.0 * u * e - 1.0)
        j11 = a * b * (28.0 * u - 6.0 - 12.0 * a - 24.0 * u * apart)
        j12 = a * a * (6.0 * u - 2.0 * a - 12.0 * u * apart)
        j13 = -6.0 * a * a * b * apart
        j14 = g4
    return (j0, j1, j2, j3, j4, j5, j6, j7, j8, j9, j10, j11, j12, j13, j14)


@njit(cache=True, nogil=True, error_model="numpy")
def _far_moments(z, df, order, level):
    """Evaluate ``_tail_moments`` for ``z**2 > df`` via the incomplete-beta series (DLMF 8.17.7).

    Writes ``S = exp(level + log(df)/2 - df*q/2) / sqrt(2*pi) * sum_k (1/2)_k/k! * x^k / (df + 2*k)``
    with ``x = df / (df + z**2) = exp(-q)``, whose terms are all positive.
    """
    q = _log_ratio(z, df)
    x, e = math.exp(-q), 1.0 / df
    u, a = 1.0 - x, x * e
    # Partials in df of each term's log at fixed z: base, k * v = k * (1 - x) / df, and 1 / (df + 2k).
    v0, v1, v2, v3 = u * e, -(e * e - a * a), 2.0 * (e**3 - a**3), -6.0 * (e**4 - a**4)
    centre = level[1] + 0.5 * (u - q)
    g2 = level[2] + 0.5 * (u * v0 - e * e)
    g3 = level[3] + e**3 + 0.5 * v0 * v0 + u * v1
    g4 = level[4] - 3.0 * e**4 + u * (v0 * v1 + v2)
    total = m1 = m2 = m3 = m4 = 0.0
    k, power = 0.0, 1.0
    while True:
        r = 1.0 / (df + 2.0 * k)
        mass = power * r
        total += mass
        if order >= 1:
            b1 = 0.5 * e + k * v0 - r
            b2 = g2 + k * v1 + r * r
            m1 += mass * b1
            m2 += mass * (b2 + b1 * b1)
            if order >= 3:
                b3 = g3 + k * v2 - 2.0 * r**3
                b4 = g4 + k * v3 + 6.0 * r**4
                m3 += mass * (b3 + b1 * (3.0 * b2 + b1 * b1))
                m4 += mass * (b4 + b1 * (4.0 * b3 + b1 * (6.0 * b2 + b1 * b1)) + 3.0 * b2 * b2)
        if mass < 1e-18 * total:
            break
        k += 1.0
        power *= x * (k - 0.5) / k
    root = math.sqrt(df)
    # Hazard f(z) / S(z): exp(level - (df + 1) * q / 2) divided by S's factor.
    hazard = math.exp(-0.5 * q) / (root * total)
    value = level[0] - 0.5 * df * q + math.log(root * total)
    return value, hazard, centre, m1 / total, m2 / total, m3 / total, m4 / total


@njit(cache=True, nogil=True, error_model="numpy")
def _tail_moments(z, df, order, level):
    """Return ``(log S + log(2 pi) / 2, h, centre, m1, m2, m3, m4)`` for ``z >= 0``.

    Here ``h = f / S`` is the hazard and each ``m_j`` is the tail expectation of
    ``(d^j f / d df^j) / f`` for the density tilted by ``exp(-centre * df)``, where
    ``centre`` is the ``df`` score at the endpoint ``z``.
    """
    if z * z > df:
        return _far_moments(z, df, order, level)
    q0 = _log_ratio(z, df)
    square = 0.5 * df * q0
    start = math.sqrt(square)
    half = 0.5 * _REACH / (start + math.sqrt(square + _REACH))
    centre = _df_scores(q0, -math.expm1(-q0), df, level, 1)[0] if order else 0.0
    total = m1 = m2 = m3 = m4 = 0.0
    for node in range(len(_NODES)):
        step = half * (1.0 + _NODES[node])
        r = start + step
        q = 2.0 * r * r / df
        u = -math.expm1(-q)
        mass = _WEIGHTS[node] * math.exp(-step * (start + r)) * r / math.sqrt(u)
        total += mass
        if order == 0:
            continue
        g1, g2, g3, g4 = _df_scores(q, u, df, level, order)
        g1 -= centre
        m1 += mass * g1
        m2 += mass * (g2 + g1 * g1)
        if order >= 3:
            m3 += mass * (g3 + g1 * (3.0 * g2 + g1 * g1))
            m4 += mass * (g4 + g1 * (4.0 * g3 + g1 * (6.0 * g2 + g1 * g1)) + 3.0 * g2 * g2)
    scaled = total * half * 2.0 / math.sqrt(df)
    return (
        level[0] - square + math.log(scaled),
        math.exp(-0.5 * q0) / scaled,
        centre,
        m1 / total,
        m2 / total,
        m3 / total,
        m4 / total,
    )


@njit(cache=True, nogil=True, error_model="numpy")
def student_t_log_tail_into(z, df, upper, order, out):
    """Write ``log P(T > z)`` (if ``upper``) or ``log P(T <= z)`` and its partials in ``(z, df)`` into ``out``.

    Writes ``NaN`` when ``df < 1``, ``df`` is infinite or ``z`` is ``NaN``.
    """
    count = (order + 1) * (order + 2) // 2
    side = 1.0 if upper else -1.0
    z *= side  # By symmetry P(T <= z) = P(T > -z), flipping the sign of odd z-partials.
    if not (df >= 1.0) or math.isinf(df) or math.isnan(z):
        out[:count] = math.nan
        return
    if math.isinf(z):
        out[:count] = 0.0
        out[0] = -math.inf if z > 0.0 else 0.0
        return
    level = student_t_level(df, order)
    value, h, centre, m1, m2, m3, m4 = _tail_moments(abs(z), df, order, level)
    value -= _HALF_LOG_TWO_PI
    if z < 0.0:
        # For z < 0, S = 1 - P where P = S(-z): uncentre P's moments and scale by -P / S.
        tail = math.exp(value)
        odds = -tail / (1.0 - tail)
        value = math.log1p(-tail)
        h *= -odds
        c = centre
        m4 = odds * (m4 + c * (4.0 * m3 + c * (6.0 * m2 + c * (4.0 * m1 + c))))
        m3 = odds * (m3 + c * (3.0 * m2 + c * (3.0 * m1 + c)))
        m2 = odds * (m2 + c * (2.0 * m1 + c))
        m1 = odds * (m1 + c)
        centre = 0.0
    out[0] = value
    if order < 1:
        return
    out[1] = -side * h
    out[2] = centre + m1
    if order >= 2:
        # Differentiate log h = log f - log S; g and k are partials of log f and log S, l of log h.
        a, b, u, e = _z_parts(z, df)
        g1, g2, g3, _ = _df_scores(_log_ratio(z, df), u, df, level, order)
        n, apart = df + 1.0, u - a
        k2 = m2 - m1 * m1
        lz, ld = h - n * b, g1 - centre - m1
        hz, hd = h * lz, h * ld
        out[3], out[4], out[5] = -hz, -side * hd, k2
    if order >= 3:
        k3 = m3 - m1 * (3.0 * m2 - 2.0 * m1 * m1)
        lzz, lzd, ldd = hz - n * a * (e - u), hd - b * apart, g2 - k2
        hzz, hzd, hdd = h * (lzz + lz * lz), h * (lzd + lz * ld), h * (ldd + ld * ld)
        out[6], out[7], out[8], out[9] = -side * hzz, -hzd, -side * hdd, k3
    if order >= 4:
        k4 = m4 - 4.0 * m3 * m1 - 3.0 * m2 * m2 + 6.0 * m1 * m1 * (2.0 * m2 - m1 * m1)
        lzzz = hzz - 2.0 * n * a * b * (u - 3.0 * e)
        lzzd = hzd - a * (3.0 * u - a - 4.0 * u * apart)
        lzdd = hdd + 2.0 * a * b * apart
        out[10] = -h * (lzzz + lz * (3.0 * lzz + lz * lz))
        out[11] = -side * h * (lzzd + 2.0 * lz * lzd + ld * (lzz + lz * lz))
        out[12] = -h * (lzdd + 2.0 * ld * lzd + lz * (ldd + ld * ld))
        out[13] = -side * h * (g3 - k3 + ld * (3.0 * ldd + ld * ld))
        out[14] = k4


__all__ = [
    "student_t_level",
    "student_t_log_density",
    "student_t_log_tail_into",
]
