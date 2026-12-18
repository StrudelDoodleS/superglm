"""Stable scalar primitives the declared severity kernels call (Numba).

The generated kernels in ``kernels._declared`` are products of these and of
``math`` functions; their SymPy derivative rules and mpmath references live in
``tools/generate_severity_families.py``, a dev-only tool.  Each primitive takes
the singular or cancelling part out analytically and evaluates the regular
remainder directly, so no generated derivative subtracts two nearly equal
quantities that a primitive resolves:

- ``softplus(z) = log(1 + e^z)`` and ``expit(z) = 1/(1 + e^-z)``, split at
  ``z = 0`` so no exponential overflows;
- ``log1mexp(t) = log(1 - e^-t)`` for ``t > 0``, by ``log(-expm1(-t))`` up to
  ``log 2`` and ``log1p(-e^-t)`` above (Maechler, *Accurately computing
  log(1 - exp(-|a|))*, Rmpfr vignette, 2012);
- ``log1mexp_exp_01234(w, order)`` differentiates that log complement in
  ``w = log(t)``, and ``logsoftplus_01234`` supplies the inner log hazard of
  Lomax and Burr XII without a reciprocal of a vanishing softplus;
- ``invexpm1(t) = 1/(e^t - 1)``, written ``e^-t/(1 - e^-t)`` above ``t = 1`` so
  it underflows gradually instead of through an overflowing ``expm1``;
- ``side(z)``, ``-1`` below zero and ``1`` otherwise: the piece of a two-piece law,
  constant between its joins, so its derivatives are zero;
- ``at_least(x, low)``, ``0`` from ``low`` up and NaN below: added to a log density, it marks a
  row the kernel declines, with one comparison on every row and zero derivatives;
- ``gdev(y, m) = y/m - 1 - log(y/m)``, half the gamma unit deviance, which is
  Loader's ``bd0(m, y)/m``, by his series in ``v = (m - y)/(m + y)`` (Loader,
  *Fast and accurate computation of binomial probabilities*, 2000) for
  ``y/m`` in ``(1/2, 2)``, where ``y - m`` is exact (both halved where ``m + y``
  overflows), and directly outside,
  where ``|y/m - 1| <= 3.3 gdev``: relative-accurate for exact inputs;
- ``logratio(y, m) = log(y/m)``, centred: ``log1p((y - m)/m)`` for ``y/m`` in
  ``[1/2, 2]``, where ``y - m`` is exact, so a ratio near one keeps its
  digits; ``log(y/m)`` outside, or ``log y - log m`` where ``y/m`` leaves the
  normal range;
- ``gnorm(a) = a log a - a - log Gamma(a)``, by Stirling's series for
  ``a >= 10`` (DLMF 5.11.1);
- ``psires_0123(a)``: ``psi^(n)(a)`` less the ``n``-th derivative of
  ``log a``, ``n = 0..3``, by the asymptotic series for ``a >= 10`` (DLMF
  5.11.2 and 5.15.8, differentiated) and from ``polygamma_0123`` below;
- ``sres_0123(a)``: the scaled residuals ``a^(n+1) psires(n, a)``, ``n = 0..3``,
  bounded at both ends where ``psires`` grows like ``a^-(n+1)``: the origin's
  zeta series below ``a = 1/4``, the asymptotic series from ``a = 10``, and
  ``psires_0123`` between (``GammaLS``'s ``A`` and ``J`` are ``n = 0, 1``);
- ``polygamma_0123(x)``: digamma to pentagamma by the shift recurrence to
  ``x >= 16`` and the asymptotic series through ``B_14``; the Tweedie series
  kernel and the incomplete-gamma engine call this one copy;
- ``log_ndtr_01234(x)``: ``log Phi(x)`` and its first four derivatives.  For
  ``k >= 2`` they are the cumulants of ``N(x, 1)`` truncated to ``(0, inf)``
  (``-1`` added at ``k = 2``), whose moment ratios ``rho_n = M_n/M_(n-1)``,
  ``M_n = int_0^inf s^n e^(x s - s^2/2) ds``, are the minimal solution of the
  repeated-erfc recurrence ``M_(n+1) = n M_(n-1) + x M_n`` (DLMF 7.18.2,
  7.18.7).  Below ``x = -1`` they come from its continued fraction
  ``rho_n = n/(t + rho_(n+1))``, ``t = -x``, summed backward (Gautschi,
  *Computational aspects of three-term recurrence relations*, SIAM Rev. 9,
  1967), with the differences ``delta_n = rho_(n+1) - rho_n = (1 - rho_(n+1)
  delta_(n+1))/(t + rho_(n+1))`` carried so no cumulant subtracts raw
  moments of nearly equal size: every term is positive and each level damps
  the error below it.  ``r = t + rho_1`` is the inverse Mills ratio.  From
  ``x = -1`` up the derivatives are the polynomials in ``r = phi/Phi`` and
  ``g = x + r`` that ``r' = -r g`` gives, with ``Phi`` from ``erfc``.  It
  takes the run-time order: below order 3 it reads only ``r`` and ``g``,
  directly from ``x = -3`` and from the continued fraction below.

Error form, for exact float64 inputs ``x_i`` (issue #564, stage 1):
``|err| <= c u (sum_i |x_i df/dx_i| + |f|)``, the input and output rounding of
a backward-stable evaluation, finite at the roots of ``gdev`` (``y = m``) and
``gnorm`` (``a`` near 6.45).  Below ``a = 10`` the direct ``gnorm`` and
``psires`` forms carry an absolute allowance of the same shape over their
terms.  ``tests/test_severity_primitives.py`` states ``c`` from the error
analysis and holds every primitive to it against mpmath.

Numba's on-disk cache keys a compiled caller on its own file only, so the
generator stamps a digest of this file into every generated module, and a
digest of the primitives each other kernel module imports into that module's
``_CALLEE_DIGEST``.
"""

from __future__ import annotations

import math

import numpy.random
import scipy.linalg
from numba import njit
from scipy import special

_LOG_TWO = math.log(2.0)
_HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)
_MIN_NORMAL = 2.2250738585072014e-308
# |v| < 1/3 is y/m in (1/2, 2); there v^2 < 1/9 and 17 terms leave under u of the sum.
_GDEV_SERIES = 1.0 / 3.0
# gdev depends on y/m alone; below _GDEV_TINY both operands lift by _GDEV_LIFT (exact).
# m - y is exact even when subnormal, but the series' product (m - y) v would underflow.
_GDEV_TINY = 2.0**-900
_GDEV_LIFT = 2.0**600
_ODD_RECIPROCALS = tuple(1.0 / (2 * j + 1) for j in range(1, 18))
# The asymptotic branches of gnorm and psires_0123 start here.
_ASYMPTOTIC = 10.0
# Bernoulli numbers B_2k, k = 1..15, as exact integer ratios: at a = 10 the
# fifteenth term of every series below is under 1e-17 of its sum.
_BERNOULLI = (
    (1, 6),
    (-1, 30),
    (1, 42),
    (-1, 30),
    (5, 66),
    (-691, 2730),
    (7, 6),
    (-3617, 510),
    (43867, 798),
    (-174611, 330),
    (854513, 138),
    (-236364091, 2730),
    (8553103, 6),
    (-23749461029, 870),
    (8615841276005, 14322),
)
_K = range(1, len(_BERNOULLI) + 1)
# (t d/dt)^j [t/expm1(t)], DLMF 24.2.1. At t <= 1 the alternating
# series through B_30 omits less than 2e-21 even for j = 3.
_LOG_HAZARD = tuple(
    tuple((2 * k) ** j * p / (q * math.factorial(2 * k)) for k, (p, q) in enumerate(_BERNOULLI, 1))
    for j in range(4)
)
# Coefficients of x^k, x = 1/a^2, each one correctly rounded integer quotient.
_GNORM = tuple(p / (q * 2 * k * (2 * k - 1)) for k, (p, q) in zip(_K, _BERNOULLI, strict=True))
_PSI0 = tuple(p / (q * 2 * k) for k, (p, q) in zip(_K, _BERNOULLI, strict=True))
_PSI1 = tuple(p / q for p, q in _BERNOULLI)
_PSI2 = tuple((2 * k + 1) * p / q for k, (p, q) in zip(_K, _BERNOULLI, strict=True))
_PSI3 = tuple((2 * k + 1) * (2 * k + 2) * p / q for k, (p, q) in zip(_K, _BERNOULLI, strict=True))
# a^(n+1) psires(n, a) = -(-1)^n n!/2 - (-1)^n sum_k B_2k (2k)(2k+1)..(2k+n-1)/(2k) a^(1-2k),
# as coefficients of x^k (x = 1/a^2) times a.
_SRES = tuple(
    tuple(
        -((-1) ** n) * p * math.prod(range(2 * k, 2 * k + n)) / (q * 2 * k)
        for k, (p, q) in zip(_K, _BERNOULLI, strict=True)
    )
    for n in range(4)
)
# Below a = 1/4: psi(a) = -1/a - gamma + sum_{k>=2} (-1)^k zeta(k) a^(k-1); 60 terms leave
# under 1e-19 of the sum for every n <= 3.
_ORIGIN = 0.25
_ZETA = tuple(float(z) for z in special.zeta(range(2, 62), 1.0))
_EULER = 0.5772156649015329
# Above x = 16 the polygamma series through B_14 leave a relative remainder below 1e-16.
_POLYGAMMA_FROM = 16.0
_SQRT_HALF = math.sqrt(0.5)
# log Phi reads the continued fraction below -1 for orders 3-4 and below -3
# (the gap only) for orders 0-2.  From its fixed-point start it converges to
# 2u at t = -x in 331 levels at t = 1, 208 at 1.3, 60 at 3 and 9 at 38;
# 32 + 320/t^2 covers each.
_NDTR_FRACTION = -1.0
_NDTR_GAP = -3.0
_NDTR_DEPTH = 320.0
_NDTR_ASYMPTOTIC = 2.0**64
_POLYGAMMA_BERNOULLI = tuple(p / q for p, q in _BERNOULLI[:7])


@njit(cache=True, nogil=True)
def softplus(z):
    if z > 0.0:
        return z + math.log1p(math.exp(-z))
    return math.log1p(math.exp(z))


@njit(cache=True, nogil=True)
def expit(z):
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@njit(cache=True, nogil=True)
def log1mexp(t):
    if t <= _LOG_TWO:
        return math.log(-math.expm1(-t))
    return math.log1p(-math.exp(-t))


@njit(cache=True, nogil=True)
def invexpm1(t):
    if t > 1.0:
        e = math.exp(-t)
        return e / (1.0 - e)
    return 1.0 / math.expm1(t)


@njit(cache=True, nogil=True)
def side(z):
    return -1.0 if z < 0.0 else 1.0


@njit(cache=True, nogil=True)
def at_least(x, low):
    return 0.0 if x >= low else math.nan


@njit(cache=True, nogil=True)
def gdev(y, m):
    if m < _GDEV_TINY:
        y, m = y * _GDEV_LIFT, m * _GDEV_LIFT
    d = m - y
    total = m + y
    # Halving is exact here; it keeps a sum near the top of the range finite.
    v = d / total if total < math.inf else (0.5 * d) / (0.5 * m + 0.5 * y)
    if abs(v) < _GDEV_SERIES:
        # bd0(m, y)/m = (m - y) v/m + 2 sum_j v^(2j+1)/(2j+1).
        total = d * v / m
        term = 2.0 * v
        v2 = v * v
        for coefficient in _ODD_RECIPROCALS:
            term *= v2
            step = term * coefficient
            if total + step == total:
                break
            total += step
        return total
    r = y / m
    log_r = math.log(r) if r >= _MIN_NORMAL else math.log(y) - math.log(m)
    return (r - 1.0) - log_r


@njit(cache=True, nogil=True)
def logratio(y, m):
    """``log(y/m)``, relative-accurate for exact inputs, and exactly 0 at ``y = m``."""
    if 0.5 * m <= y <= 2.0 * m:
        return math.log1p((y - m) / m)
    r = y / m
    if _MIN_NORMAL <= r < math.inf:
        return math.log(r)
    return math.log(y) - math.log(m)


@njit(cache=True, nogil=True)
def _series(coefficients, x):
    """``sum_k c_k x^k``, ``k = 1..len(c)``, by Horner's rule."""
    total = 0.0
    for index in range(len(coefficients) - 1, -1, -1):
        total = (total + coefficients[index]) * x
    return total


@njit(cache=True, nogil=True)
def _logcdf_log_hazard_derivatives(t, order):
    """Derivatives of log(1-exp(-t)) in log(t), starting with t/expm1(t)."""
    d1 = d2 = d3 = d4 = math.nan
    if order == 0:
        return d1, d2, d3, d4
    if t <= 1.0:
        linear = -0.5 * t
        square = t * t
        d1 = (1.0 + linear) + _series(_LOG_HAZARD[0], square)
        if order >= 2:
            d2 = linear + _series(_LOG_HAZARD[1], square)
        if order >= 3:
            d3 = linear + _series(_LOG_HAZARD[2], square)
        if order >= 4:
            d4 = linear + _series(_LOG_HAZARD[3], square)
    elif t <= 800.0:
        # Apply t d/dt repeatedly. Keep the last exponential factor until
        # after multiplication by the polynomial when exp(-t) is subnormal.
        q = math.exp(-t)
        b = t / (1.0 - q)
        factor = math.exp(-0.5 * t) if t > 700.0 else 1.0
        first = b * (factor if t > 700.0 else q)
        d1 = first * factor
        if order >= 2:
            slope = 1.0 - b
            d2 = first * slope * factor
        if order >= 3:
            # D log(d1) = 1-b and Db = b(1-d1), with D = t d/dt.
            db = b * (1.0 - d1)
            d3 = first * (slope * slope - db) * factor
            if order >= 4:
                ddb = db * (1.0 - d1) - b * d2
                d4 = first * (slope * (slope * slope - 3.0 * db) - ddb) * factor
    else:
        # Even t^4 exp(-t) rounds to zero beyond 800.
        return 0.0, 0.0, 0.0, 0.0
    return d1, d2, d3, d4


@njit(cache=True, nogil=True)
def log1mexp_exp_01234(w, order):
    """The log CDF and its log-hazard derivatives. The value tends to w on the left."""
    if w > math.log(800.0):
        return -0.0, 0.0, 0.0, 0.0, 0.0
    t = math.exp(w)
    value = w if w < -36.0 else log1mexp(t)
    d1, d2, d3, d4 = _logcdf_log_hazard_derivatives(t, order)
    return value, d1, d2, d3, d4


@njit(cache=True, nogil=True)
def logsoftplus_01234(z, order):
    """Log softplus and derivatives by inversion of z = t + log(1-exp(-t))."""
    t = softplus(z)
    value = z if z < -36.0 else math.log(t)
    d1 = d2 = d3 = d4 = math.nan
    if order:
        f1, f2, f3, f4 = _logcdf_log_hazard_derivatives(t, order)
        # For w=log(t), d^j z/dw^j = t + f_j. Normalize the inverse
        # function derivatives by dz/dw before taking products.
        d1 = 1.0 / (t + f1)
        if order >= 2:
            b = (t + f2) * d1
            d2 = -b * d1 * d1
            if order >= 3:
                c = (t + f3) * d1
                d3 = (3.0 * b * b - c) * d1 * d1 * d1
                if order >= 4:
                    fourth = b * (10.0 * c - 15.0 * b * b) - (t + f4) * d1
                    d4 = fourth * d1 * d1 * d1 * d1
    return value, d1, d2, d3, d4


@njit(cache=True, nogil=True)
def gnorm(a):
    if a >= _ASYMPTOTIC:
        inverse = 1.0 / a
        return 0.5 * math.log(a) - _HALF_LOG_TWO_PI - a * _series(_GNORM, inverse * inverse)
    return a * math.log(a) - a - math.lgamma(a)


@njit(cache=True, nogil=True)
def polygamma_0123(value):
    """Digamma, trigamma, tetragamma and pentagamma of a finite positive scalar.

    The recurrence lifts the argument to at least 16, where the asymptotic
    expansions through ``B_14`` (DLMF 5.11.2 and 5.15.8, differentiated) leave
    a relative remainder below ``1e-16`` in every channel.
    """
    shifted_digamma = 0.0
    shifted_trigamma = 0.0
    shifted_tetragamma = 0.0
    shifted_pentagamma = 0.0
    x = value
    while x < _POLYGAMMA_FROM:
        inverse = 1.0 / x
        inverse2 = inverse * inverse
        shifted_digamma -= inverse
        shifted_trigamma += inverse2
        shifted_tetragamma -= 2.0 * inverse2 * inverse
        shifted_pentagamma += 6.0 * inverse2 * inverse2
        x += 1.0
    inverse = 1.0 / x
    i2 = inverse * inverse
    digamma = 0.0
    trigamma = 0.0
    tetragamma = 0.0
    pentagamma = 0.0
    power = i2
    for k in range(len(_POLYGAMMA_BERNOULLI)):
        b = _POLYGAMMA_BERNOULLI[k]
        order = 2.0 * (k + 1)
        digamma -= b / order * power
        trigamma += b * power * inverse
        tetragamma -= (order + 1.0) * b * power * i2
        pentagamma += (order + 1.0) * (order + 2.0) * b * power * i2 * inverse
        power *= i2
    digamma += shifted_digamma + math.log(x) - 0.5 * inverse
    trigamma += shifted_trigamma + inverse + 0.5 * i2
    tetragamma += shifted_tetragamma - i2 - i2 * inverse
    pentagamma += shifted_pentagamma + 2.0 * i2 * inverse + 3.0 * i2 * i2
    return digamma, trigamma, tetragamma, pentagamma


@njit(cache=True, nogil=True)
def psires_0123(a):
    """``psi^(n)(a) - d^n log(a)/da^n`` for ``n = 0, 1, 2, 3``."""
    inverse = 1.0 / a
    x = inverse * inverse
    if a >= _ASYMPTOTIC:
        return (
            -0.5 * inverse - _series(_PSI0, x),
            0.5 * x + inverse * _series(_PSI1, x),
            -x * inverse - x * _series(_PSI2, x),
            3.0 * x * x + x * inverse * _series(_PSI3, x),
        )
    p0, p1, p2, p3 = polygamma_0123(a)
    return p0 - math.log(a), p1 - inverse, p2 + x, p3 - 2.0 * x * inverse


@njit(cache=True, nogil=True)
def sres_0123(a):
    """``a^(n+1) (psi^(n)(a) - d^n log(a)/da^n)`` for ``n = 0, 1, 2, 3``."""
    if a < _ORIGIN:
        s0 = -1.0 - a * (_EULER + math.log(a))
        s1 = 1.0 - a
        s2 = -2.0 + a
        s3 = 6.0 - 2.0 * a
        power = a
        for index in range(len(_ZETA)):
            k = index + 2.0
            power *= a
            term = _ZETA[index] * power if index % 2 == 0 else -_ZETA[index] * power
            s0 += term
            s1 += (k - 1.0) * term
            s2 += (k - 1.0) * (k - 2.0) * term
            s3 += (k - 1.0) * (k - 2.0) * (k - 3.0) * term
        return s0, s1, s2, s3
    if a >= _ASYMPTOTIC:
        x = 1.0 / (a * a)
        return (
            -0.5 + a * _series(_SRES[0], x),
            0.5 + a * _series(_SRES[1], x),
            -1.0 + a * _series(_SRES[2], x),
            3.0 + a * _series(_SRES[3], x),
        )
    r0, r1, r2, r3 = psires_0123(a)
    a2 = a * a
    return a * r0, a2 * r1, a2 * a * r2, a2 * a2 * r3


@njit(cache=True, nogil=True)
def _mills_fraction(t, scaled_depth):
    """Scaled ratios ``q_n = t rho_n`` and ``e_n = t delta_n``, ``n = 1..4``, by the backward sweep.

    ``q_n = n/(1 + q_(n+1)/t^2)`` and ``e_n = (1 - q_(n+1) e_(n+1)/t^2)/(1 + q_(n+1)/t^2)``,
    so nothing over- or underflows for any finite ``t``.  The sweep starts at
    the recurrence's fixed point ``rho = (sqrt(t^2 + 4n) - t)/2`` and runs
    ``32 + scaled_depth/t^2`` levels.
    """
    tau = 1.0 / (t * t)
    depth = 32 + int(scaled_depth * tau)
    top = depth + 1.0
    q = 0.5 * t * (math.sqrt(t * t + 4.0 * top) - t)
    e = t / math.sqrt(t * t + 4.0 * top + 2.0)
    q1 = q2 = q3 = q4 = e1 = e2 = 0.0
    for n in range(depth, 0, -1):
        denominator = 1.0 + q * tau
        e = (1.0 - q * e * tau) / denominator
        q = n / denominator
        if n == 4:
            q4 = q
        elif n == 3:
            q3 = q
        elif n == 2:
            q2, e2 = q, e
        elif n == 1:
            q1, e1 = q, e
    return q1, q2, q3, q4, e1, e2


@njit(cache=True, nogil=True)
def log_ndtr_01234(x, order):
    """``log Phi(x)`` and its derivatives of orders 1-4, for finite ``x``.

    Below order 3 only ``r`` and ``g = x + r`` are read: ``r`` directly and the
    gap from the continued fraction below ``x = -3``, the old order-2 rule
    (``h'' = -r g`` is a product), with orders 3-4 returned as NaN.  From order
    3 the continued fraction runs below ``x = -1`` and gives every order.
    Beyond ``-x = 2^64`` the asymptotic series ``r = t + 1/t``, ``h'' = 1/t^2 - 1``,
    ``h''' = 2/t^3``, ``h'''' = 6/t^4`` (``t = -x``) is exact to rounding, its
    next terms ``2^-128`` smaller, and keeps ``t^2`` from overflowing.
    """
    switch = _NDTR_FRACTION if order >= 3 else _NDTR_GAP
    if x >= switch:
        if x >= 0.0:
            value = math.log1p(-0.5 * math.erfc(x * _SQRT_HALF))
        else:
            value = math.log(0.5 * math.erfc(-x * _SQRT_HALF))
        r = math.exp(-0.5 * x * x - _HALF_LOG_TWO_PI - value)
        if r == 0.0:
            # Phi rounds to one: the tail is flat in float64.
            return value, 0.0, 0.0, 0.0, 0.0
        g = x + r
        if order < 3:
            return value, r, -r * g, math.nan, math.nan
        return (
            value,
            r,
            -r * g,
            r * (g * (g + r) - 1.0),
            r * (r + 3.0 * g - g * g * g - 4.0 * r * g * g - r * r * g),
        )
    t = -x
    if t > _NDTR_ASYMPTOTIC:
        inverse = 1.0 / t
        value = -(0.5 * t) * t - _HALF_LOG_TWO_PI - math.log(t)
        curvature = inverse * inverse - 1.0
        if order < 3:
            return value, t + inverse, curvature, math.nan, math.nan
        return value, t + inverse, curvature, 2.0 * inverse**3, 6.0 * inverse**4
    q1, q2, q3, q4, e1, e2 = _mills_fraction(t, _NDTR_DEPTH)
    r = t + q1 / t
    value = -0.5 * x * x - _HALF_LOG_TWO_PI - math.log(r)
    if order < 3:
        return value, r, -r * (q1 / t), math.nan, math.nan
    m2 = q1 * q2
    m3 = m2 * q3
    fourth = m3 * q4 - 4.0 * m3 * q1 - 3.0 * m2 * m2 + 12.0 * m2 * q1 * q1 - 6.0 * q1**4
    return (
        value,
        r,
        q1 * e1 / t / t - 1.0,
        q1 * (q2 * e2 - q1 * e1 + e1 * e1) / t / t / t,
        fourth / t / t / t / t,
    )


__all__ = [
    "expit",
    "gdev",
    "gnorm",
    "invexpm1",
    "log1mexp",
    "log1mexp_exp_01234",
    "log_ndtr_01234",
    "logratio",
    "logsoftplus_01234",
    "polygamma_0123",
    "psires_0123",
    "softplus",
    "sres_0123",
]
