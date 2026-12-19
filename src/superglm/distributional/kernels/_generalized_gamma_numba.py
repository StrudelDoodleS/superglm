"""Compiled rows of the Prentice generalized gamma, in both parametrisations.

The port of ``generalized_gamma``'s array rows: the same series, branch
thresholds and expressions, evaluated one row at a time, so the two differ only
by rounding and read side by side. ``error_model="numpy"`` keeps the array
code's IEEE arithmetic: a division by a product that underflowed gives an
infinity or NaN that flags the row, not an exception.

The row kernel is serial and releases the GIL; ``pooled_rows`` runs it over fixed
row blocks and each row writes only its own outputs, so every worker count gives
the same bits. The mean loading and ``log(sigma)`` depend on ``(sigma, Q)`` alone,
and a book has few distinct scales, so a block keeps what it formed in a small
table keyed on the bits of ``sigma``: a row reads the same bits as forming them anew.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.random
from numba import njit  # type: ignore[import-untyped]
from numpy.typing import NDArray

from superglm.distributional.kernels._tweedie_numba import _digamma_positive

# Digest of the compiled callee above, stamped by ``tools/generate_severity_families.py``:
# Numba's on-disk cache keys a compiled caller on its own file only.
_CALLEE_DIGEST = "79f0412b4868010bba032fde6f924eb5b5dd6dd1279481829cf155a3cb20f352"

# Int64 values, not Python ints: numba would type each Python int constant as its own literal.
KERNEL_OK = np.int64(0)
KERNEL_MEAN_LOADING = np.int64(1)

_STIRLING_SWITCH = 8.0
_STIRLING_D3_SWITCH = 16.0
_SHAPE_SERIES_K = 30.0
_U_SERIES_RADIUS = 1.0
_U_SERIES_TERMS = 25
_V_SERIES_RADIUS = 0.25
_V_SERIES_TERMS = 40
_M3_SERIES_RADIUS = 0.8
_M3_SERIES_TERMS = 48
_PHI_SERIES_RADIUS = 0.5
_PHI_SERIES_TERMS = 80
_ZERO_SHAPE = 1.0e-8
_HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)
_DEKKER_FACTOR = 2.0**27 + 1.0
_M3_A_COEFFICIENTS = tuple(1.0 / (2 * j + 3) for j in range(_M3_SERIES_TERMS))
_M3_B_COEFFICIENTS = tuple((2 * j + 2) / (2 * j + 5) for j in range(_M3_SERIES_TERMS))
_BERNOULLI = (
    1.0 / 12.0,
    -1.0 / 360.0,
    1.0 / 1260.0,
    -1.0 / 1680.0,
    1.0 / 1188.0,
    -691.0 / 360360.0,
    1.0 / 156.0,
    -3617.0 / 122400.0,
    43867.0 / 244188.0,
    -174611.0 / 125400.0,
)

# Taylor coefficients of the series functions of u = Q w and v = sigma Q.
_R2 = tuple(1.0 / math.factorial(j + 2) for j in range(_U_SERIES_TERMS))
_E1 = tuple(1.0 / math.factorial(j + 1) for j in range(_U_SERIES_TERMS))
_U2 = tuple((j + 1) / math.factorial(j + 2) for j in range(_U_SERIES_TERMS))
_T3 = tuple(-(j + 1) / math.factorial(j + 3) for j in range(_U_SERIES_TERMS))
_T3_D1 = tuple(-(j + 1) * (j + 2) / math.factorial(j + 4) for j in range(_U_SERIES_TERMS))
_V2 = tuple((j + 1) * (j + 2) / math.factorial(j + 3) for j in range(_U_SERIES_TERMS))
_T3_D2 = tuple(-(j + 1) * (j + 2) * (j + 3) / math.factorial(j + 5) for j in range(_U_SERIES_TERMS))
_L1 = tuple((-1.0) ** j / (j + 1) for j in range(_V_SERIES_TERMS))
_L1_D1 = tuple((-1.0) ** (j + 1) * (j + 1) / (j + 2) for j in range(_V_SERIES_TERMS))
_L2 = tuple((-1.0) ** (j + 1) / (j + 2) for j in range(_V_SERIES_TERMS))
_PHI_BASE = tuple((-1.0) ** j / ((j + 1) * (j + 2)) for j in range(_PHI_SERIES_TERMS))
_PHI_D2 = tuple(j * (j - 1) * _PHI_BASE[j] for j in range(2, _PHI_SERIES_TERMS))
_PHI_D3 = tuple(j * (j - 1) * (j - 2) * _PHI_BASE[j] for j in range(3, _PHI_SERIES_TERMS))

# One row per power of the argument, one column per function: the fused Horner loops run the
# independent chains of a function family side by side, each in the order of a loop alone.
_U_COEFFICIENTS = np.array([_R2, _E1, _T3, _U2, _T3_D1, _V2, _T3_D2]).T.copy()
_L_COEFFICIENTS = np.array([_L1, _L1_D1, _L2]).T.copy()
_M3_COEFFICIENTS = np.array([_M3_A_COEFFICIENTS, _M3_B_COEFFICIENTS]).T.copy()
_PHI_D2_COEFFICIENTS = np.array(_PHI_D2, dtype=np.float64)
_PHI_D3_COEFFICIENTS = np.array(_PHI_D3, dtype=np.float64)

# The per-block table of mean loadings: open addressing on a multiplicative hash of the bits of
# sigma, never fuller than three quarters, so a probe always reaches an empty slot.
_TABLE_SLOTS = 512
_TABLE_LIVE = 384
_TABLE_MASK = _TABLE_SLOTS - 1
_HASH_MULTIPLIER = np.uint64(0x9E3779B97F4A7C15)
_HASH_SHIFT = np.uint64(64 - 9)

_NO_SCORE = (0.0, 0.0, 0.0)
_NO_HESSIAN = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
_NO_THIRD = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@njit(cache=True, error_model="numpy", nogil=True)
def _u_series(u, order):
    """``(R2, E1, T3, U2, T3', V2, T3'')`` for ``|u| < 1`` by Horner's rule, up to ``order``."""
    last = _U_SERIES_TERMS - 1
    r2 = _U_COEFFICIENTS[last, 0]
    if order == 0:
        for j in range(last - 1, -1, -1):
            r2 = r2 * u + _U_COEFFICIENTS[j, 0]
        return r2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    e1 = _U_COEFFICIENTS[last, 1]
    t3 = _U_COEFFICIENTS[last, 2]
    if order == 1:
        for j in range(last - 1, -1, -1):
            r2 = r2 * u + _U_COEFFICIENTS[j, 0]
            e1 = e1 * u + _U_COEFFICIENTS[j, 1]
            t3 = t3 * u + _U_COEFFICIENTS[j, 2]
        return r2, e1, t3, 0.0, 0.0, 0.0, 0.0
    u2 = _U_COEFFICIENTS[last, 3]
    t3d = _U_COEFFICIENTS[last, 4]
    if order == 2:
        for j in range(last - 1, -1, -1):
            r2 = r2 * u + _U_COEFFICIENTS[j, 0]
            e1 = e1 * u + _U_COEFFICIENTS[j, 1]
            t3 = t3 * u + _U_COEFFICIENTS[j, 2]
            u2 = u2 * u + _U_COEFFICIENTS[j, 3]
            t3d = t3d * u + _U_COEFFICIENTS[j, 4]
        return r2, e1, t3, u2, t3d, 0.0, 0.0
    v2 = _U_COEFFICIENTS[last, 5]
    t4 = _U_COEFFICIENTS[last, 6]
    for j in range(last - 1, -1, -1):
        r2 = r2 * u + _U_COEFFICIENTS[j, 0]
        e1 = e1 * u + _U_COEFFICIENTS[j, 1]
        t3 = t3 * u + _U_COEFFICIENTS[j, 2]
        u2 = u2 * u + _U_COEFFICIENTS[j, 3]
        t3d = t3d * u + _U_COEFFICIENTS[j, 4]
        v2 = v2 * u + _U_COEFFICIENTS[j, 5]
        t4 = t4 * u + _U_COEFFICIENTS[j, 6]
    return r2, e1, t3, u2, t3d, v2, t4


@njit(cache=True, error_model="numpy", nogil=True)
def _l_series(v):
    """``(L1, L1', L2)`` for ``|v| < 1/4`` by Horner's rule in ``v``."""
    last = _V_SERIES_TERMS - 1
    l1 = _L_COEFFICIENTS[last, 0]
    l1d = _L_COEFFICIENTS[last, 1]
    l2 = _L_COEFFICIENTS[last, 2]
    for j in range(last - 1, -1, -1):
        l1 = l1 * v + _L_COEFFICIENTS[j, 0]
        l1d = l1d * v + _L_COEFFICIENTS[j, 1]
        l2 = l2 * v + _L_COEFFICIENTS[j, 2]
    return l1, l1d, l2


@njit(cache=True, error_model="numpy", nogil=True)
def _m3_series(t2):
    """``(A(t2), B(t2))``, the atanh series of ``M3`` and of its derivative, by Horner's rule in ``t2``."""
    last = _M3_SERIES_TERMS - 1
    a = _M3_COEFFICIENTS[last, 0]
    b = _M3_COEFFICIENTS[last, 1]
    for j in range(last - 1, -1, -1):
        a = a * t2 + _M3_COEFFICIENTS[j, 0]
        b = b * t2 + _M3_COEFFICIENTS[j, 1]
    return a, b


@njit(cache=True, error_model="numpy", nogil=True)
def _all_finite(values):
    for value in values:
        if not math.isfinite(value):
            return False
    return True


@njit(cache=True, error_model="numpy", nogil=True)
def _stirling_d2_series(x):
    """The Bernoulli series for ``trigamma(x) - 1/x - 1/(2x^2)``, valid for ``x >= 8``."""
    inv = 1.0 / x
    inv2 = inv * inv
    acc = 0.0
    power = inv2 * inv
    for j in range(len(_BERNOULLI)):
        acc = acc + (2 * j + 1) * (2 * j + 2) * _BERNOULLI[j] * power
        power = power * inv2
    return acc


@njit(cache=True, error_model="numpy", nogil=True)
def _stirling_triplet(x):
    """``(S(x), S'(x), S''(x))`` of the Stirling remainder; series for ``x >= 8``.

    Below the switch ``S`` and ``S'`` are the direct differences and ``S''``
    walks the recurrence ``S''(x) = S''(x + 1) + 1/(2 x^2 (x + 1)^2)`` onto the
    series. A non-positive ``x`` gives NaN in ``S`` and ``S'``, as ``log`` does.
    """
    if x >= _STIRLING_SWITCH:
        inv2 = 1.0 / (x * x)
        s0 = 0.0
        s1 = 0.0
        power0 = 1.0 / x
        power1 = inv2
        for j in range(len(_BERNOULLI)):
            s0 = s0 + _BERNOULLI[j] * power0
            s1 = s1 - (2 * j + 1) * _BERNOULLI[j] * power1
            power0 = power0 * inv2
            power1 = power1 * inv2
        return s0, s1, _stirling_d2_series(x)
    log_x = math.log(x)
    s0 = math.lgamma(x) - (x - 0.5) * log_x + x - _HALF_LOG_TWO_PI
    s1 = _digamma_positive(x) - log_x + 0.5 / x
    steps = 0.0
    for j in range(int(_STIRLING_SWITCH)):
        lower = x + j
        upper = lower + 1.0
        steps = steps + 0.5 / (lower * lower * upper * upper)
    return s0, s1, _stirling_d2_series(x + _STIRLING_SWITCH) + steps


@njit(cache=True, error_model="numpy", nogil=True)
def _shape_terms(q):
    """``(k, S(k), S'(k), S''(k), s0, k^2 S'(k), k^3 S''(k))``, including ``Q = 0``.

    The raw remainders feed the mean loading, which zeroes them below the
    zero-shape switch; the scaled ``s0, k2s1, k3s2`` feed the location rows and
    take their ``Q -> 0`` limits there.
    """
    if abs(q) < _ZERO_SHAPE:
        return 1.0, 0.0, 0.0, 0.0, q * q / 12.0, -1.0 / 12.0, 1.0 / 6.0
    k = 1.0 / (q * q)
    s0k, s1k, s2k = _stirling_triplet(k)
    return k, s0k, s1k, s2k, s0k, k * k * s1k, k * k * k * s2k


@njit(cache=True, error_model="numpy", nogil=True)
def _stirling_d3_series(x):
    """Bernoulli series for ``S'''(x)``, valid for ``x >= 16``."""
    inv2 = 1.0 / (x * x)
    acc = 0.0
    power = inv2 * inv2
    for j in range(len(_BERNOULLI)):
        acc = acc - (2 * j + 1) * (2 * j + 2) * (2 * j + 3) * _BERNOULLI[j] * power
        power = power * inv2
    return acc


@njit(cache=True, error_model="numpy", nogil=True)
def _stirling_d3(x):
    """Third derivative of the Stirling remainder; series for ``x >= 16``, recurrence below."""
    if x >= _STIRLING_D3_SWITCH:
        return _stirling_d3_series(x)
    steps = 0.0
    for j in range(int(_STIRLING_D3_SWITCH)):
        lower = x + j
        upper = lower + 1.0
        l3 = lower * lower * lower
        u3 = upper * upper * upper
        steps = steps - (2.0 * lower + 1.0) / (l3 * u3)
    return _stirling_d3_series(x + _STIRLING_D3_SWITCH) + steps


@njit(cache=True, error_model="numpy", nogil=True)
def _shape_term_d1(q, k, s1k, s2k):
    """Derivative in ``Q`` of the Hessian's shape term ``-4 k^3 S2 - 6 k^2 S1``."""
    q2 = q * q
    if q2 <= 1.0 / _SHAPE_SERIES_K:
        q4 = q2 * q2
        acc = 0.0
        power = q2 * q
        for j in range(1, len(_BERNOULLI)):
            acc = acc - 2.0 * _BERNOULLI[j] * (2 * j + 1) * (4 * j + 1) * (4 * j) * power
            power = power * q4
        return acc
    s3k = _stirling_d3(k)
    return 2.0 * (18.0 * k * k * s2k + 4.0 * k * k * k * s3k + 12.0 * k * s1k) / (q2 * q)


@njit(cache=True, error_model="numpy", nogil=True)
def _u_channels(u, e, order):
    """``(R2, E1, T3, U2, T3', V2, T3'')`` of ``u = Q w``; inside the series, up to ``order``."""
    if abs(u) < _U_SERIES_RADIUS:
        return _u_series(u, order)
    em1 = math.expm1(u)
    square = u * u
    cube = square * u
    r2 = (em1 - u) / square
    e1 = em1 / u
    t3 = (2.0 * (em1 - u) - u * em1) / cube
    u2 = (u * e - em1) / square
    t3d = (4.0 * u * em1 - square * e - 6.0 * em1 + 6.0 * u) / (cube * u)
    if order < 3:
        return r2, e1, t3, u2, t3d, 0.0, 0.0
    v2 = (e - 2.0 * u2) / u
    t4 = (2.0 * u * e - square * e - 2.0 * em1) / (cube * u) - 4.0 * t3d / u
    return r2, e1, t3, u2, t3d, v2, t4


@njit(cache=True, error_model="numpy", nogil=True)
def _dekker_split(x):
    """``x = high + low`` with 26 significant bits in each part."""
    c = _DEKKER_FACTOR * x
    high = c - (c - x)
    return high, x - high


@njit(cache=True, error_model="numpy", nogil=True)
def _one_plus_product(a, b):
    """``1 + a b`` with one rounding where ``fl(a b)`` lies in ``[-1, -1/2]``, else ``1 + fl(a b)``.

    The array code's ``one_plus_product``: TwoProduct on the ``frexp`` mantissas, then
    ``(1 + p) + e`` with ``1 + p`` exact.
    """
    product = a * b
    if not (-1.0 <= product <= -0.5):
        return 1.0 + product
    a_mantissa, a_exponent = math.frexp(a)
    b_mantissa, b_exponent = math.frexp(b)
    head = a_mantissa * b_mantissa
    a_high, a_low = _dekker_split(a_mantissa)
    b_high, b_low = _dekker_split(b_mantissa)
    tail = a_low * b_low - (((head - a_high * b_high) - a_low * b_high) - a_high * b_low)
    exponent = a_exponent + b_exponent
    return (1.0 + math.ldexp(head, exponent)) + math.ldexp(tail, exponent)


@njit(cache=True, error_model="numpy", nogil=True)
def _log_mean_loading(sigma, q, k, s0k, s1k, s2k):
    """``(log C, C_sigma, C_Q, C_sigma_sigma, C_sigma_Q, C_QQ)``, with their ``Q = 0`` limits.

    As the array code: toward ``sigma Q = -1``, ``1 + sigma Q``, its log and the weighted
    law's gamma shape ``k (1 + sigma Q)`` come from the exact product.
    """
    v = sigma * q
    one_v = _one_plus_product(sigma, q)
    near = v <= -0.5
    if abs(q) < _ZERO_SHAPE:
        q2 = s0x = s1x = s2x = inv_q = 0.0
    else:
        q2 = q * q
        s0x, s1x, s2x = _stirling_triplet(k * one_v if near else k + sigma / q)
        inv_q = 1.0 / q
    log1p_v = math.log1p(v)
    log_one_v = math.log(one_v) if near else log1p_v
    if abs(v) < _V_SERIES_RADIUS:
        l1, l1d, l2 = _l_series(v)
    else:
        l1 = log1p_v / v
        l1d = (v / (1.0 + v) - log1p_v) / (v * v)
        l2 = (log1p_v - v) / (v * v)
    if abs(v) < _M3_SERIES_RADIUS:
        # The atanh form of log1p with t = v/(2 + v); B = A'(t)/t.
        t = v / (2.0 + v)
        t2 = t * t
        a, b = _m3_series(t2)
        one = 1.0 - t
        one2 = one * one
        m3 = -0.25 * one2 * a
        m3d = 0.25 * one2 * one * a - 0.125 * one2 * one2 * t * b
    else:
        m3 = (v - (1.0 + 0.5 * v) * log1p_v) / (v * v * v)
        m3d = (0.5 * l1d - 3.0 * m3) / v
    d_s1 = s1x - s1k
    sig2 = sigma * sigma
    half_v = 1.0 + 0.5 * v
    inv_q2 = inv_q * inv_q
    inv_q3 = inv_q2 * inv_q
    logc = sig2 * (l2 + l1) - 0.5 * log_one_v + s0x - s0k
    c_s = sigma * l1 - q / (2.0 * one_v) + s1x * inv_q
    c_q = (
        2.0 * sig2 * sigma * m3
        - sigma * half_v / one_v
        - 2.0 * inv_q3 * half_v * d_s1
        + 0.5 * sigma
        - sigma * s1k * inv_q2
    )
    c_ss = 1.0 / one_v + q2 / (2.0 * one_v * one_v) + s2x * inv_q2
    c_sq = (
        sig2 * l1d - 1.0 / (2.0 * one_v * one_v) - s2x * (2.0 + v) * inv_q2 * inv_q2 - s1x * inv_q2
    )
    c_qq = (
        2.0 * sig2 * sig2 * m3d
        + sig2 / (2.0 * one_v * one_v)
        + 6.0 * half_v * d_s1 * inv_q2 * inv_q2
        - sigma * d_s1 * inv_q3
        + 2.0 * inv_q3 * inv_q3 * half_v * ((2.0 + v) * s2x - 2.0 * s2k)
        + 2.0 * sigma * s2k * inv_q3 * inv_q2
        + 2.0 * sigma * s1k * inv_q3
    )
    return logc, c_s, c_q, c_ss, c_sq, c_qq


@njit(cache=True, error_model="numpy", nogil=True)
def _phi_d23(v, one):
    """``(Phi'', Phi''')`` for ``Phi(v) = ((1 + v) log1p(v) - v)/v^2``."""
    if abs(v) < _PHI_SERIES_RADIUS:
        d2 = _PHI_D2_COEFFICIENTS[len(_PHI_D2_COEFFICIENTS) - 1]
        for j in range(len(_PHI_D2_COEFFICIENTS) - 2, -1, -1):
            d2 = d2 * v + _PHI_D2_COEFFICIENTS[j]
        d3 = _PHI_D3_COEFFICIENTS[len(_PHI_D3_COEFFICIENTS) - 1]
        for j in range(len(_PHI_D3_COEFFICIENTS) - 2, -1, -1):
            d3 = d3 * v + _PHI_D3_COEFFICIENTS[j]
        return d2, d3
    a2 = v * v
    log_one = math.log(one) if v <= -0.5 else math.log1p(v)
    phi = (one * log_one - v) / a2
    d1 = (log_one - 2.0 * v * phi) / a2
    d2 = (1.0 / one - 2.0 * phi - 4.0 * v * d1) / a2
    d3 = (-1.0 / (one * one) - 6.0 * d1 - 6.0 * v * d2) / a2
    return d2, d3


@njit(cache=True, error_model="numpy", nogil=True)
def _log_mean_loading_third(sigma, q, k, s1k, s2k):
    """``(C_sss, C_ssQ, C_sQQ, C_QQQ)`` of ``log C``, matching ``generalized_gamma._log_mean_loading_third``."""
    v = sigma * q
    one = _one_plus_product(sigma, q)
    phi2, phi3 = _phi_d23(v, one)
    one2 = one * one
    b2 = 0.5 / one2
    b3 = -1.0 / (one2 * one)
    sig2 = sigma * sigma
    sig3 = sig2 * sigma
    c_sss = -q / one2 + q * q * q * b3
    c_ssq = -sigma / one2 + 2.0 * q * b2 + q * v * b3
    c_sqq = sig3 * (4.0 * phi2 + v * phi3) + sigma * (2.0 * b2 + v * b3)
    c_qqq = sig3 * sig2 * phi3 + sig3 * b3
    q2 = q * q
    k_val = 1.0 / q2
    x_val = one * k_val
    if k_val >= _SHAPE_SERIES_K and x_val >= _SHAPE_SERIES_K:
        log_one = math.log(one) if v <= -0.5 else math.log1p(v)
        t0 = t1 = t2 = t3 = 0.0
        q4 = q2 * q2
        q_n3 = 0.0
        q_n2 = 1.0
        q_n1 = q
        q_n = q2
        q_np1 = q2 * q
        q_np2 = q4
        q_np3 = q4 * q
        for j in range(len(_BERNOULLI)):
            coeff = _BERNOULLI[j]
            n = 4 * j + 2
            power = 2 * j + 1
            g0 = math.expm1(-power * log_one)
            g1 = -power * math.exp(-(power + 1) * log_one)
            g2 = power * (power + 1) * math.exp(-(power + 2) * log_one)
            g3 = -power * (power + 1) * (power + 2) * math.exp(-(power + 3) * log_one)
            t0 += coeff * q_np3 * g3
            t1 += coeff * ((n + 2) * q_np1 * g2 + sigma * q_np2 * g3)
            t2 += coeff * (
                n * (n + 1) * q_n1 * g1 + 2.0 * (n + 1) * sigma * q_n * g2 + sig2 * q_np1 * g3
            )
            t3 += coeff * (
                n * (n - 1) * (n - 2) * q_n3 * g0
                + 3.0 * n * (n - 1) * sigma * q_n2 * g1
                + 3.0 * n * sig2 * q_n1 * g2
                + sig3 * q_n * g3
            )
            q_n3 = q_np1
            q_n2 = q_np2
            q_n1 = q_np3
            q_n *= q4
            q_np1 *= q4
            q_np2 *= q4
            q_np3 *= q4
        return c_sss + t0, c_ssq + t1, c_sqq + t2, c_qqq + t3
    if abs(q) < _ZERO_SHAPE:
        _, s1k_d, s2k_d = _stirling_triplet(k_val)
    else:
        s1k_d, s2k_d = s1k, s2k
    _, s1x, s2x = _stirling_triplet(x_val)
    s3x = _stirling_d3(x_val)
    s3k = _stirling_d3(k_val)
    two_v = 2.0 + v
    half_v = 1.0 + 0.5 * v
    d_s1 = s1x - s1k_d
    p_term = two_v * s2x - 2.0 * s2k_d
    q3 = q2 * q
    q4 = q2 * q2
    q5 = q4 * q
    q6 = q3 * q3
    q7 = q6 * q
    q8 = q4 * q4
    q9 = q8 * q
    c_sss += s3x / q3
    c_ssq += -two_v * s3x / q5 - 2.0 * s2x / q3
    c_sqq += two_v * two_v * s3x / q7 - sigma * s2x / q4 + 5.0 * two_v * s2x / q5 + 2.0 * s1x / q3
    c_qqq += (
        6.0 * sigma * d_s1 / q4
        - 24.0 * half_v * d_s1 / q5
        - 18.0 * half_v * p_term / q7
        + 2.0 * sigma * p_term / q6
        + 2.0 * half_v * sigma * s2x / q6
        + 2.0 * half_v * (-two_v * two_v * s3x + 4.0 * s3k) / q9
        - 4.0 * sigma * s3k / q8
        - 14.0 * sigma * s2k_d / q6
        - 6.0 * sigma * s1k_d / q4
    )
    return c_sss, c_ssq, c_sqq, c_qqq


@njit(cache=True, error_model="numpy", nogil=True)
def _location_row(y, mu, sigma, log_sigma, q, m, s0, k2s1, k3s2, f1, order):
    """``(valid, optimizing, score, hessian, third)`` of one ``(mu, sigma, Q)`` row."""
    w = (math.log(y) - mu) / sigma
    u = q * w
    e = math.exp(u)
    r2, e1, t3, u2, t3d, v2, t4 = _u_channels(u, e, order)
    w2 = w * w
    optimizing = m * (-log_sigma - s0 - w2 * r2)
    score = _NO_SCORE
    hessian = _NO_HESSIAN
    third = _NO_THIRD
    if order >= 1:
        w3 = w2 * w
        score = (
            m * w * e1 / sigma,
            m * (w2 * e1 - 1.0) / sigma,
            m * (2.0 * q * k2s1 + w3 * t3),
        )
        if order >= 2:
            s2 = sigma * sigma
            hessian = (
                m * (-e / s2),
                m * (-w * (e + e1) / s2),
                m * (w2 * u2 / sigma),
                m * ((1.0 - 2.0 * w2 * e1 - w2 * e) / s2),
                m * (w3 * u2 / sigma),
                m * (-4.0 * k3s2 - 6.0 * k2s1 + w3 * w * t3d),
            )
            if order == 3:
                s3 = s2 * sigma
                third = (
                    m * (q * e / s3),
                    m * (e * (u + 2.0) / s3),
                    m * (-w * e / s2),
                    m * (w * (4.0 * e + 2.0 * e1 + u * e) / s3),
                    m * (-w2 * (e + u2) / s2),
                    m * (w3 * v2 / sigma),
                    m * ((6.0 * w2 * e1 + 6.0 * w2 * e + w2 * u * e - 2.0) / s3),
                    m * (-w3 * (2.0 * u2 + e) / s2),
                    m * (w3 * w * v2 / sigma),
                    m * (f1 + w3 * w2 * t4),
                )
    valid = (
        math.isfinite(e)
        and math.isfinite(optimizing)
        and _all_finite(score)
        and _all_finite(hessian)
        and _all_finite(third)
    )
    return valid, optimizing, score, hessian, third


@njit(cache=True, error_model="numpy", nogil=True)
def _mean_chain(me, score, hessian, c_s, c_q, c_ss, c_sq, c_qq, order):
    """Score and packed Hessian in ``(m, sigma, Q)`` through ``mu = log m - log C``."""
    s_mu, s_sig, s_q = score
    h_mm, h_ms, h_mq, h_ss, h_sq, h_qq = hessian
    chained = (s_mu / me, s_sig - s_mu * c_s, s_q - s_mu * c_q)
    if order < 2:
        return chained, _NO_HESSIAN
    return chained, (
        (h_mm - s_mu) / (me * me),
        (h_ms - h_mm * c_s) / me,
        (h_mq - h_mm * c_q) / me,
        h_ss - 2.0 * h_ms * c_s + h_mm * c_s * c_s - s_mu * c_ss,
        h_sq - h_ms * c_q - h_mq * c_s + h_mm * c_s * c_q - s_mu * c_sq,
        h_qq - 2.0 * h_mq * c_q + h_mm * c_q * c_q - s_mu * c_qq,
    )


@njit(cache=True, error_model="numpy", nogil=True)
def _mean_chain_third(
    me,
    s_mu,
    h_mm,
    h_ms,
    h_mq,
    third,
    c_s,
    c_q,
    c_ss,
    c_sq,
    c_qq,
    c_sss,
    c_ssq,
    c_sqq,
    c_qqq,
):
    """Packed third derivatives in ``(m, sigma, Q)`` from location-form ``(s_mu, H_0*, T)``."""
    t_000, t_001, t_002, t_011, t_012, t_022, t_111, t_112, t_122, t_222 = third
    inv_m = 1.0 / me
    inv_m2 = inv_m * inv_m
    inv_m3 = inv_m2 * inv_m
    g_0 = h_mm * inv_m
    g_1 = h_ms - h_mm * c_s
    g_2 = h_mq - h_mm * c_q
    d1_00 = t_001 - c_s * t_000
    d2_00 = t_002 - c_q * t_000
    d1_01 = t_011 - c_s * t_001
    d1_02 = t_012 - c_s * t_002
    d2_02 = t_022 - c_q * t_002
    p_11 = d1_01 - c_s * d1_00
    p_12 = d1_02 - c_q * d1_00
    p_22 = d2_02 - c_q * d2_00
    l_111 = (t_111 - c_s * t_011) - c_s * d1_01 - c_s * p_11
    l_112 = (t_112 - c_q * t_011) - c_s * (t_012 - c_q * t_001) - c_s * p_12
    l_122 = (t_122 - c_s * t_022) - c_q * d1_02 - c_q * p_12
    l_222 = (t_222 - c_q * t_022) - c_q * d2_02 - c_q * p_22
    return (
        (t_000 - 3.0 * h_mm + 2.0 * s_mu) * inv_m3,
        (d1_00 - g_1) * inv_m2,
        (d2_00 - g_2) * inv_m2,
        p_11 * inv_m - c_ss * g_0,
        p_12 * inv_m - c_sq * g_0,
        p_22 * inv_m - c_qq * g_0,
        l_111 - 3.0 * c_ss * g_1 - c_sss * s_mu,
        l_112 - c_ss * g_2 - 2.0 * c_sq * g_1 - c_ssq * s_mu,
        l_122 - 2.0 * c_sq * g_2 - c_qq * g_1 - c_sqq * s_mu,
        l_222 - 3.0 * c_qq * g_2 - c_qqq * s_mu,
    )


@njit(cache=True, error_model="numpy", nogil=True)
def distinct_pairs(first_key, second_key, limit):
    """``(count, rows, inverse)``: the first row of each distinct bit pattern of ``(first, second)``.

    ``inverse[row]`` indexes ``rows``. Past ``limit`` distinct pairs it stops and returns
    ``count = limit + 1``, with ``rows`` and ``inverse`` unfinished.
    """
    n = len(first_key)
    size = 16
    index_bits = 4
    while size < 2 * limit + 2:
        size *= 2
        index_bits += 1
    shift = np.uint64(64 - index_bits)
    first_bits = first_key.view(np.int64)
    second_bits = second_key.view(np.int64)
    table = np.full(size, -1, dtype=np.int64)
    rows = np.empty(min(n, limit + 1), dtype=np.int64)
    inverse = np.empty(n, dtype=np.int64)
    count = 0
    for row in range(n):
        mixed = (
            np.uint64(first_bits[row]) * _HASH_MULTIPLIER + np.uint64(second_bits[row])
        ) * _HASH_MULTIPLIER
        slot = np.int64(mixed >> shift)
        while True:
            held = table[slot]
            if held < 0:
                if count >= limit:
                    return limit + 1, rows, inverse
                table[slot] = count
                rows[count] = row
                held = count
                count += 1
                break
            first_row = rows[held]
            if (
                first_bits[first_row] == first_bits[row]
                and second_bits[first_row] == second_bits[row]
            ):
                break
            slot = (slot + 1) & (size - 1)
        inverse[row] = held
    return count, rows[:count], inverse


@njit(cache=True, error_model="numpy", nogil=True)
def _loading_slot(bits, stamp, keys, generation):
    """``(slot, found)``: where ``bits`` sits in the live table, or the empty slot it would take."""
    slot = np.int64((np.uint64(bits) * _HASH_MULTIPLIER) >> _HASH_SHIFT)
    while stamp[slot] == generation and keys[slot] != bits:
        slot = (slot + 1) & _TABLE_MASK
    return slot, stamp[slot] == generation


@njit(cache=True, nogil=True, error_model="numpy")
def _evaluate_rows(
    response: NDArray[np.float64],
    first: NDArray[np.float64],
    sigma: NDArray[np.float64],
    shape: NDArray[np.float64],
    multiplier: NDArray[np.float64],
    mean_form: bool,
    order: int,
    start: int,
    stop: int,
    optimizing: NDArray[np.float64],
    score: NDArray[np.float64],
    hessian: NDArray[np.float64],
    third: NDArray[np.float64],
    valid: NDArray[np.bool_],
):
    """Rows ``start..stop`` into zeroed outputs: ``(status, failing row)``.

    ``first`` is the mean or the location. Only valid rows are written, so the
    others keep their zero placeholders and ``valid = False``. The shape terms
    are kept from the row before while its ``Q`` repeats, and the loading and
    ``log(sigma)`` from the block's table while ``Q`` is unchanged: the same bits
    as forming them anew.
    """
    q_previous = 0.0
    k, s0k, s1k, s2k, s0, k2s1, k3s2 = _shape_terms(q_previous)
    f1 = 0.0
    sigma_previous = math.nan
    log_sigma = 0.0
    logc = c_s = c_q = c_ss = c_sq = c_qq = 0.0
    c_sss = c_ssq = c_sqq = c_qqq = 0.0
    slots = _TABLE_SLOTS if mean_form else 1
    stamp = np.zeros(slots, dtype=np.int64)
    keys = np.empty(slots, dtype=np.int64)
    entries = np.empty((slots, 7), dtype=np.float64)
    third_entries = np.empty((slots if (mean_form and order == 3) else 1, 4), dtype=np.float64)
    sigma_bits = sigma.view(np.int64)
    generation = 1
    live = 0
    for row in range(start, stop):
        q = shape[row]
        row_sigma = sigma[row]
        if q != q_previous:
            k, s0k, s1k, s2k, s0, k2s1, k3s2 = _shape_terms(q)
            if order == 3:
                f1 = _shape_term_d1(q, k, s1k, s2k)
            q_previous = q
            sigma_previous = math.nan
            generation += 1  # the table's loadings belong to the shape before
            live = 0
        location = first[row]
        if mean_form:
            if not (q >= 0.0 or row_sigma * -q < 1.0):  # the mean does not exist
                continue
            if row_sigma != sigma_previous:
                slot, found = _loading_slot(sigma_bits[row], stamp, keys, generation)
                if found:
                    logc, c_s, c_q = entries[slot, 0], entries[slot, 1], entries[slot, 2]
                    c_ss, c_sq, c_qq = entries[slot, 3], entries[slot, 4], entries[slot, 5]
                    log_sigma = entries[slot, 6]
                    if order == 3:
                        c_sss = third_entries[slot, 0]
                        c_ssq = third_entries[slot, 1]
                        c_sqq = third_entries[slot, 2]
                        c_qqq = third_entries[slot, 3]
                else:
                    logc, c_s, c_q, c_ss, c_sq, c_qq = _log_mean_loading(
                        row_sigma, q, k, s0k, s1k, s2k
                    )
                    if not _all_finite((logc, c_s, c_q, c_ss, c_sq, c_qq)):
                        return KERNEL_MEAN_LOADING, row
                    if order == 3:
                        c_sss, c_ssq, c_sqq, c_qqq = _log_mean_loading_third(
                            row_sigma, q, k, s1k, s2k
                        )
                        if not _all_finite((c_sss, c_ssq, c_sqq, c_qqq)):
                            return KERNEL_MEAN_LOADING, row
                    log_sigma = math.log(row_sigma)
                    if live < _TABLE_LIVE:
                        stamp[slot] = generation
                        keys[slot] = sigma_bits[row]
                        entries[slot, 0], entries[slot, 1], entries[slot, 2] = logc, c_s, c_q
                        entries[slot, 3], entries[slot, 4], entries[slot, 5] = c_ss, c_sq, c_qq
                        entries[slot, 6] = log_sigma
                        if order == 3:
                            third_entries[slot, 0] = c_sss
                            third_entries[slot, 1] = c_ssq
                            third_entries[slot, 2] = c_sqq
                            third_entries[slot, 3] = c_qqq
                        live += 1
                sigma_previous = row_sigma
            location = math.log(location) - logc
        elif row_sigma != sigma_previous:
            log_sigma = math.log(row_sigma)
            sigma_previous = row_sigma
        row_valid, row_value, row_score, row_hessian, row_third = _location_row(
            response[row],
            location,
            row_sigma,
            log_sigma,
            q,
            multiplier[row],
            s0,
            k2s1,
            k3s2,
            f1,
            order,
        )
        if not row_valid:
            continue
        if mean_form and order >= 1:
            s_mu = row_score[0]
            h_mm, h_ms, h_mq = row_hessian[0], row_hessian[1], row_hessian[2]
            row_score, row_hessian = _mean_chain(
                first[row], row_score, row_hessian, c_s, c_q, c_ss, c_sq, c_qq, order
            )
            if order == 3:
                row_third = _mean_chain_third(
                    first[row],
                    s_mu,
                    h_mm,
                    h_ms,
                    h_mq,
                    row_third,
                    c_s,
                    c_q,
                    c_ss,
                    c_sq,
                    c_qq,
                    c_sss,
                    c_ssq,
                    c_sqq,
                    c_qqq,
                )
            if not (_all_finite(row_score) and _all_finite(row_hessian) and _all_finite(row_third)):
                continue
        optimizing[row] = row_value
        valid[row] = True
        if order >= 1:
            score[row, 0], score[row, 1], score[row, 2] = row_score
            if order >= 2:
                (
                    hessian[row, 0],
                    hessian[row, 1],
                    hessian[row, 2],
                    hessian[row, 3],
                    hessian[row, 4],
                    hessian[row, 5],
                ) = row_hessian
                if order == 3:
                    (
                        third[row, 0],
                        third[row, 1],
                        third[row, 2],
                        third[row, 3],
                        third[row, 4],
                        third[row, 5],
                        third[row, 6],
                        third[row, 7],
                        third[row, 8],
                        third[row, 9],
                    ) = row_third
    return KERNEL_OK, np.int64(-1)


@njit(cache=True, nogil=True, error_model="numpy")
def mean_direction_rows(
    mean: NDArray[np.float64],
    score_mu: NDArray[np.float64],
    hessian: NDArray[np.float64],
    loading: NDArray[np.float64],
    direction: NDArray[np.float64],
    packed_location: NDArray[np.float64],
    start: int,
    stop: int,
    out: NDArray[np.float64],
):
    """Mean-form ``dH(v)`` in ``(m, sigma, Q)`` from the location form's, rows ``start..stop``.

    ``mu = log m - log C(sigma, Q)`` has Jacobian ``J`` (identity except the ``mu`` row
    ``(1/m, -C_s, -C_Q)``) and second and third derivatives only in ``mu``. With
    ``w = J v``, ``Z_i = sum_k mu_ik v_k`` and ``mu_ij(v) = sum_k mu_ijk v_k``:

        dH(v) = J' dH_loc(w) J + Z (H J)_mu' + (H J)_mu Z' + mu_ij (H w)_mu + s_mu mu_ij(v).

    ``hessian`` is the location Hessian at unit mass, packed ``(n, 6)``, ``loading`` the
    columns ``C_s, C_Q, C_ss, C_sQ, C_QQ, C_sss, C_ssQ, C_sQQ, C_QQQ``, ``direction`` the
    mean-form directions ``(d, n, 3)`` and ``packed_location`` the location form's
    ``dH_loc(w)`` along ``w = J v``, ``(d, n, 6)``. Each row writes its own ``out[:, row]``.
    """
    for row in range(start, stop):
        m = mean[row]
        c_s, c_q = loading[row, 0], loading[row, 1]
        c_ss, c_sq, c_qq = loading[row, 2], loading[row, 3], loading[row, 4]
        c_sss, c_ssq, c_sqq, c_qqq = (
            loading[row, 5],
            loading[row, 6],
            loading[row, 7],
            loading[row, 8],
        )
        h_mm, h_ms, h_mq = hessian[row, 0], hessian[row, 1], hessian[row, 2]
        # (H J)_mu, and the ``mu`` second derivatives (nonzero only in these entries).
        g_m = h_mm / m
        g_s = h_ms - h_mm * c_s
        g_q = h_mq - h_mm * c_q
        d_mm = -1.0 / (m * m)
        for index in range(direction.shape[0]):
            v_m, v_s, v_q = (
                direction[index, row, 0],
                direction[index, row, 1],
                direction[index, row, 2],
            )
            w_m = v_m / m - c_s * v_s - c_q * v_q
            z_m = d_mm * v_m
            z_s = -c_ss * v_s - c_sq * v_q
            z_q = -c_sq * v_s - c_qq * v_q
            h_w = h_mm * w_m + h_ms * v_s + h_mq * v_q
            t_mm = 2.0 / (m * m * m) * v_m
            t_ss = -(c_sss * v_s + c_ssq * v_q)
            t_sq = -(c_ssq * v_s + c_sqq * v_q)
            t_qq = -(c_sqq * v_s + c_qqq * v_q)
            location = packed_location[index, row]
            # (L J) for the entries J' (L J) reads, L the symmetric matrix of the packed location
            # direction; J' (L J) is then a row of it at 1/m, -C_s, -C_Q beside the identity rows.
            lj_00 = location[0] / m
            lj_01 = location[0] * -c_s + location[1]
            lj_02 = location[0] * -c_q + location[2]
            lj_11 = location[1] * -c_s + location[3]
            lj_12 = location[1] * -c_q + location[4]
            lj_22 = location[2] * -c_q + location[5]
            # full = J' (L J) + Z g' + g Z' + mu_ij (H w)_mu + s_mu mu_ij(v), upper triangle.
            out[index, row, 0] = lj_00 / m + 2.0 * z_m * g_m + d_mm * h_w + score_mu[row] * t_mm
            out[index, row, 1] = lj_01 / m + z_m * g_s + g_m * z_s
            out[index, row, 2] = lj_02 / m + z_m * g_q + g_m * z_q
            out[index, row, 3] = (
                -c_s * lj_01 + lj_11 + 2.0 * z_s * g_s - c_ss * h_w + score_mu[row] * t_ss
            )
            out[index, row, 4] = (
                -c_s * lj_02 + lj_12 + z_s * g_q + g_s * z_q - c_sq * h_w + score_mu[row] * t_sq
            )
            out[index, row, 5] = (
                -c_q * lj_02 + lj_22 + 2.0 * z_q * g_q - c_qq * h_w + score_mu[row] * t_qq
            )
    return KERNEL_OK, np.int64(-1)


@njit(cache=True, error_model="numpy", nogil=True)
def _stirling_remainder(x):
    """``S(x)`` alone, as :func:`_stirling_triplet`."""
    if x < _STIRLING_SWITCH:
        return math.lgamma(x) - (x - 0.5) * math.log(x) + x - _HALF_LOG_TWO_PI
    inv2 = 1.0 / (x * x)
    acc = 0.0
    for j in range(len(_BERNOULLI) - 1, -1, -1):
        acc = acc * inv2 + _BERNOULLI[j]
    return acc / x


@njit(cache=True, nogil=True, error_model="numpy")
def log_mean_loading_rows(sigma, q):
    """Each row's ``log C``, as :func:`_log_mean_loading`; equal neighbouring shapes share terms."""
    out = np.empty(sigma.shape[0])
    shape, zero, k, s0k = np.nan, True, 1.0, 0.0
    for row in range(sigma.shape[0]):
        if q[row] != shape:
            shape = q[row]
            zero = abs(shape) < _ZERO_SHAPE
            k = 1.0 if zero else 1.0 / (shape * shape)
            s0k = 0.0 if zero else _stirling_remainder(k)
        s = sigma[row]
        v = s * shape
        log_one_v = math.log1p(v)
        if abs(v) < 0.0625:  # L1 + L2, the alternating series of 1/((j + 1)(j + 2))
            total = 0.0
            for j in range(14, -1, -1):
                total = 1.0 / ((j + 1) * (j + 2)) - total * v
        else:
            total = ((1.0 + v) * log_one_v - v) / (v * v)
        s0x = 0.0
        if v <= -0.5:
            one_v = _one_plus_product(s, shape)
            log_one_v = math.log(one_v)
            s0x = _stirling_remainder(k * one_v)
        elif not zero:
            s0x = _stirling_remainder(k + s / shape)
        out[row] = s * s * total - 0.5 * log_one_v + s0x - s0k
    return out


# ``generalized_gamma._quantile_panels``' layout: panels a unit of ``z`` and of ``Q``, and the
# coefficients a panel holds each way.
PANELS_PER_Z = 2
PANELS_PER_Q = 8
PANEL_NODES = 11


@njit(cache=True, nogil=True, error_model="numpy")
def tabulated_rows(z, q, panels, first, reach):
    """Each row's polynomial of ``panels[column - first, panel]``, by Horner's rule in ``Q``, then ``z``."""
    out = np.empty(z.shape[0])
    in_z = np.empty(PANEL_NODES)
    for row in range(z.shape[0]):
        along_z = PANELS_PER_Z * (z[row] + reach)
        along_q = PANELS_PER_Q * q[row]
        panel, column = math.floor(along_z), math.floor(along_q)
        s, t = 2.0 * (along_q - column) - 1.0, 2.0 * (along_z - panel) - 1.0
        block = panels[column - first, panel]
        in_z[:] = block[PANEL_NODES - 1]
        for i in range(PANEL_NODES - 2, -1, -1):
            for j in range(PANEL_NODES):
                in_z[j] = in_z[j] * s + block[i, j]
        value = in_z[PANEL_NODES - 1]
        for j in range(PANEL_NODES - 2, -1, -1):
            value = value * t + in_z[j]
        out[row] = value
    return out


# The kernels the worker pool runs (``nogil``, never ``prange``).
_POOLED_ROW_KERNELS = (_evaluate_rows, mean_direction_rows, log_mean_loading_rows, tabulated_rows)
