"""Compiled row densities, tail integrals and mean loadings for ``GB2LSS``.

Evaluates the generalised beta of the second kind on ``y > 0`` in Prentice's coordinates
``(mu, sigma, Q, P)`` with ``w = (log y - mu) / sigma``, ``delta = sqrt(Q**2 + 2 * P)``
and beta shapes ``s1 = 2 / (delta * (delta + Q))``, ``s2 = 2 / (delta * (delta - Q))``::

    log f = -log sigma - log y - log(2 pi) / 2 + R(P / 2) - c(Q, P) - T(w; Q, P)

where ``R(t)`` is Stirling's remainder of ``log Gamma(1 / t)`` and ``c = R(1 / s1) + R(1 / s2)``.
``T = w**2 * tau(Q * w, P * w**2 / 2)`` with ``tau(X, Y) = log1p(Y * g) / Y`` and ``g`` the
divided difference of ``(exp(z) - 1) / z`` over the roots of ``z**2 - X * z - Y``; this stays
smooth down to ``P = 0`` (generalised gamma) and ``Q = P = 0`` (log-normal) without
cancellation. Past a root of ``30``, ``g`` and ``1`` are rescaled by ``exp(-root)`` so ``T``
grows linearly in the root. Because ``d^2 T / dw^2 = exp(Q * w) / (1 + Y * g)^2``, ``log Y``
is log-concave with mode at ``w = 0``.

In the mean parametrisation, ``mu = log mean - K`` with
``K = log E[exp(sigma * W)] = sigma**2 * k(U, V) - log(J) / 2 + c(Q', P) - c(Q, P)``,
``U = sigma * Q``, ``V = sigma**2 * P / 2``, ``J = 1 + U - V``,
``k = int_0^1 (1 - t) / (1 + t * U - t**2 * V) dt`` and ``Q' = (Q - sigma * P) / sqrt(J)``
(the size-biased law retains ``P`` and has shape ``Q'``). Tail integrals evaluate
``log int f`` away from the mode on row jets using Gauss–Legendre quadrature when the tail
decays rapidly and a double-exponential rule otherwise, taking the complement on the modal side.

Entry points: :func:`gb2_rows`, :func:`gb2_tail_rows`, :func:`mean_loading_rows`, plus
:func:`distinct` and :func:`chebyshev_rows` for :mod:`superglm.distributional.kernels.gb2`.

Not here: distribution functions, quantiles, moments and CRPS
(:mod:`superglm.distributional.kernels.gb2`), jet arithmetic
(:mod:`superglm.distributional.kernels._taylor`).

Method: McDonald (1984, *Econometrica* 52(3), 647–663); Prentice (1975, *Biometrika*
62(3), 607–614); Takahasi and Mori (1974, *Publ. RIMS* 9, 721–741) for double-exponential
quadrature.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.random
from numba import njit

from superglm.distributional.kernels._severity_primitives import gnorm, logratio, sres_0123
from superglm.distributional.kernels._taylor import (
    DERIVATIVES,
    MAX_ORDER,
    POSITION,
    PRODUCTS,
    jet_compose,
    jet_compose_pair,
    jet_fill,
    jet_product,
)

_CALLEE_DIGEST = "5b4239269f5fe780e5d098239be8f5eb51a33eb6bd7265738e31930f053d0fb6"

_HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)
_PLANE, _CUBE, _ROW = PRODUCTS[2], PRODUCTS[3], PRODUCTS[4]
_FACTORS = DERIVATIVES[4]
# Slot maps: (sigma, Q, P) inside (first, sigma, Q, P); (Q, P) inside (sigma, Q, P); (first, sigma) pairs.
_CUBE_IN_ROW = np.array([POSITION[4][tuple(v + 1 for v in m)] for m in POSITION[3]])
_PLANE_IN_CUBE = np.array([POSITION[3][tuple(v + 1 for v in m)] for m in POSITION[2]])
_PLANE_IN_ROW = _CUBE_IN_ROW[_PLANE_IN_CUBE]
_ORDERS = range(MAX_ORDER + 1)
_SCALE_IN_CUBE = np.array([POSITION[3][(0,) * k] for k in _ORDERS])
_TAIL_IN_CUBE = np.array([POSITION[3][(2,) * k] for k in _ORDERS])
_FIRST_SCALE = np.array(
    [[POSITION[4].get((0,) * k + (1,) * j, -1) for j in _ORDERS] for k in _ORDERS]
)
_BINOMIAL = np.array([[math.comb(n, k) for k in range(9)] for n in range(9)], dtype=np.float64)
_INVERSE_FACTORIAL = np.array([1.0 / math.factorial(k) for k in range(48)])
# Stirling remainder R(t) = sum_k B_{2k} / (2k (2k - 1)) t^(2k - 1) (DLMF 5.11.1); 10 terms give < 1e-17 at t <= 0.1.
_BERNOULLI = (1/6, -1/30, 1/42, -1/30, 5/66, -691/2730, 7/6, -3617/510, 43867/798, -174611/330)  # fmt: skip
_STIRLING = np.array([b / (2 * k * (2 * k - 1)) for k, b in enumerate(_BERNOULLI, 1)])
_STIRLING_CHOOSE = np.array(
    [[c * math.comb(2 * m - 1, k) for m, c in enumerate(_STIRLING, 1)] for k in _ORDERS]
)
_STIRLING_REACH, _NO_REST, _FAR, _TINY = 0.1, 1e-9, 30.0, 2.0**-1022
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(12)
_NODES, _WEIGHTS = 0.5 * (_NODES + 1.0), 0.5 * _WEIGHTS
# Below this root separation, g uses its power series with _SERIES_TERMS terms.
_SERIES_REACH, _SERIES_TERMS = 2.0, 28
# Tail quadrature doubles its scale L until the log integrand drops by _DROP.
# Within two doublings use Gauss-Legendre; otherwise use t = L exp(x - exp(-x)).
_DROP, _FIRST_NODE, _FEWEST, _WIDEST = 40.0, -3.4, 56, 0.18
_LEGENDRE, _LEGENDRE_WEIGHTS = np.polynomial.legendre.leggauss(48)
# Tail integral modes: tail probability mass, or excess above the threshold.
PROBABILITY, EXCESS = 0, 1
# Vectorised block width and hash-table size for deduplicating (scale, shape, tail) rows.
_BLOCK, _SLOTS = 128, 2**12
_HASH = (
    np.uint64(0x9E3779B97F4A7C15),
    np.uint64(0xC2B2AE3D27D4EB4F),
    np.uint64(0x165667B19E3779F9),
)
_HASH_SHIFT = np.uint64(64 - 12)


@njit(cache=True, nogil=True, error_model="numpy")
def _partition(mask, n, index):
    """Partition row indices ``0..n`` into ``index`` (``mask`` true first) and return the true count."""
    low, high = 0, n
    for r in range(n):
        if mask[r]:
            index[low] = r
            low += 1
        else:
            high -= 1
            index[high] = r
    return low


@njit(cache=True, nogil=True, error_model="numpy")
def _over_roots(f_a, f_b, a, b, order, n, out, spare):
    """Write the ``(X, Y)`` jet of the divided difference ``f[a, b]`` into ``out`` for roots of ``z**2 - X * z - Y``.

    ``f_a`` and ``f_b`` hold Taylor coefficients of ``f`` at ``a`` and ``b`` and are overwritten
    in place. Uses ``d^(i+j) / (dX^i dY^j) f[a, b] = (i+j)! * (z^i f)[a^m, b^m]`` with ``m = i + j + 1``.
    """
    power = spare[0]
    for r in range(n):
        power[0, r] = 1.0 / (a[r] - b[r])
    for k in range(1, 2 * order + 1):
        for r in range(n):
            power[k, r] = power[k - 1, r] * power[0, r]
    for i in range(order + 1):
        for j in range(order + 1 - i):
            m = i + j
            at = m * (m + 1) // 2 + j
            jet_fill(out, at, at + 1, n, 0.0)
            for k in range(m + 1):
                weight = _BINOMIAL[m, j] * _BINOMIAL[m + k, k]
                on_a = weight * (-1.0) ** k
                on_b = weight * (-1.0) ** (m + 1)
                for r in range(n):
                    out[at, r] += power[m + k, r] * (on_a * f_a[m - k, r] + on_b * f_b[m - k, r])
        for k in range(order, -1, -1):
            for r in range(n):
                f_a[k, r] = a[r] * f_a[k, r] + (f_a[k - 1, r] if k else 0.0)
                f_b[k, r] = b[r] * f_b[k, r] + (f_b[k - 1, r] if k else 0.0)


@njit(cache=True, nogil=True, error_model="numpy")
def _exp_ratio(z, shift, damp, order, n, out):
    """Write Taylor coefficients of ``exp(-shift) * (exp(z) - 1) / z`` at ``z`` into ``out``; ``damp`` is ``exp(-shift)``."""
    for r in range(n):
        x = z[r]
        e = math.exp(x - shift[r])
        if abs(x) >= 1.0:
            out[0, r] = (e - damp[r]) / x
            for k in range(1, order + 1):
                out[k, r] = (e * _INVERSE_FACTORIAL[k] - out[k - 1, r]) / x
            continue
        out[0, r] = damp[r] * (1.0 if x == 0.0 else math.expm1(x) / x)
        if order:
            total = 0.0
            for m in range(order + 18, order - 1, -1):
                total = total * x * (m + 1.0) / (m + 1.0 - order) + _INVERSE_FACTORIAL[m + 1]
            out[order, r] = damp[r] * total
            for k in range(order, 1, -1):
                out[k - 1, r] = e * _INVERSE_FACTORIAL[k] - x * out[k, r]


@njit(cache=True, nogil=True, error_model="numpy")
def _log1p_ratio(x, unit, shift, damp, order, n, out, spare):
    """Write Taylor coefficients in ``e`` of ``exp(shift) * log1p(z) / z`` into ``out`` at ``z = exp(shift) * (x + unit * e) > -1``."""
    for r in range(n):
        if x[r] == 0.0:
            out[0, r] = 1.0 / damp[r]
        elif x[r] <= damp[r]:
            out[0, r] = math.log1p(x[r] / damp[r]) / x[r]
        else:
            out[0, r] = (shift[r] + math.log(damp[r] + x[r])) / x[r]
    step, term = spare[0], spare[1]
    jet_fill(out, 1, order + 1, n, 0.0)
    for node in range(len(_NODES) if order else 0):
        t, weight = _NODES[node], _WEIGHTS[node]
        for r in range(n):
            # The k-th is int_0^1 (-t unit)^k/(damp + x t)^(k+1) dt.
            inverse = 1.0 / (damp[r] + x[r] * t)
            step[r], term[r] = -unit[r] * t * inverse, weight * inverse
        for k in range(1, order + 1):
            for r in range(n):
                term[r] *= step[r]
                out[k, r] += term[r]
    for r in range(n):
        if order and not -0.5 * damp[r] <= x[r] <= damp[r]:
            power = -1.0
            for k in range(1, order + 1):
                power *= -unit[r] / (damp[r] + x[r])
                out[k, r] = (power / k - unit[r] * out[k - 1, r]) / x[r]


@njit(cache=True, nogil=True, error_model="numpy")
def _exp_over_roots(x, y, order, n, out, shift, damp, spare):
    """Write the ``(X, Y)`` jet of ``exp(-shift) * g`` into ``out`` for ``g = ((exp(z) - 1) / z)[a, b]``.

    Also writes ``shift`` (the larger root when it exceeds ``_FAR``, else ``0``) and
    ``damp = exp(-shift)`` so ``g`` stays in float64 range where ``log1p(Y * g)`` is finite.
    """
    size = _PLANE[2][order]
    lines, found, a, b = spare[3], spare[4], spare[5, 0], spare[5, 1]
    root, near, own_shift, own_damp = lines[0], lines[1], spare[5, 2], spare[5, 3]
    for r in range(n):
        shift[r], damp[r] = 0.0, 1.0
        root[r] = math.sqrt(x[r] * x[r] + 4.0 * y[r])
        near[r] = root[r] <= _SERIES_REACH
    order_of = np.empty(n, dtype=np.int64)
    close = _partition(near, n, order_of)
    if close:
        # g = sum_k h_k/(k + 2)!, h_k = X h_(k-1) + Y h_(k-2) the complete symmetric functions of
        # the roots, by Clenshaw's rule on jets.
        for r in range(close):
            a[r], b[r] = x[order_of[r]], y[order_of[r]]
        for c in range(3):
            jet_fill(spare[c], 0, size + 1, close, 0.0)
        for k in range(_SERIES_TERMS, -1, -1):
            now, one, two = k % 3, (k + 1) % 3, (k + 2) % 3
            at = 0
            for m in range(order + 1):
                for j in range(m + 1):
                    # The parents of X^i Y^j: the coefficient one X or one Y down, or the row of zeros.
                    left = at - m if j < m else size
                    down = at - m - 1 if j else size
                    constant = 0.0 if at else _INVERSE_FACTORIAL[k + 2]
                    for r in range(close):
                        value = a[r] * spare[one, at, r] + b[r] * spare[two, at, r]
                        value += spare[one, left, r] + spare[two, down, r]
                        spare[now, at, r] = value + constant
                    at += 1
        for c in range(size):
            for r in range(close):
                found[c, r] = spare[0, c, r]
    if close < n:
        far = n - close
        for r in range(far):
            row = order_of[close + r]
            u, v, d = x[row], y[row], root[row]
            a[r] = 0.5 * (u + d) if u >= 0.0 else 2.0 * v / (d - u)
            b[r] = 0.5 * (u - d) if u < 0.0 else -2.0 * v / (u + d)
            shift[row] = own_shift[r] = a[r] if a[r] > _FAR else 0.0
            damp[row] = own_damp[r] = max(math.exp(-a[r]), _TINY) if a[r] > _FAR else 1.0
        _exp_ratio(a, own_shift, own_damp, order, far, spare[0])
        _exp_ratio(b, own_shift, own_damp, order, far, spare[1])
        _over_roots(spare[0], spare[1], a, b, order, far, found[:, close:], spare[2:3])
    for c in range(size):
        for r in range(n):
            out[c, order_of[r]] = found[c, r]


@njit(cache=True, nogil=True, error_model="numpy")
def _curve(w, q, p, order, n, out, spare):
    """Write into ``out[k]`` the ``(Q, P)`` jet of the ``dw**k`` Taylor coefficient of ``T(w + dw; Q, P)``."""
    g, tau, d, ratio, lines = spare[6], spare[7], spare[8], spare[9], spare[10]
    x, y, x_g, unit, power = lines[0], lines[1], lines[2], lines[3], lines[4]
    shift, damp = lines[5], lines[6]
    for r in range(n):
        x[r], y[r] = q[r] * w[r], 0.5 * p[r] * w[r] * w[r]
    _exp_over_roots(x, y, order, n, g, shift, damp, spare)
    for r in range(n):
        # Y g and the 1 beside it are carried over e^shift, Y g's increment over the larger of the two.
        x_g[r] = y[r] * g[0, r]
        unit[r] = max(damp[r], x_g[r])
    _log1p_ratio(x_g, unit, shift, damp, order, n, ratio, spare[0])
    if order == 0:
        for r in range(n):
            out[0, 0, r] = w[r] * w[r] * g[0, r] * ratio[0, r]
        return
    at = 1
    for m in range(1, order + 1):
        for j in range(m + 1):
            for r in range(n):
                d[at, r] = (y[r] * g[at, r] + (g[at - m - 1, r] if j else 0.0)) / unit[r]
            at += 1
    jet_fill(d, 0, 1, n, 0.0)
    jet_compose(ratio, d, order, _PLANE, n, spare[0], spare[1])
    jet_product(g, spare[0], order, _PLANE, n, tau)
    # tau((X + w dQ)(1 + e), (Y + w^2 dP/2)(1 + e)^2)(1 + e)^2 in powers of e = dw/w.
    for k in range(order + 1):
        at = 0
        for m in range(order + 1 - k):
            for j in range(m + 1):
                i, up = m - j, at + m + 1
                if k:
                    for r in range(n):
                        value = (3.0 + i + 2.0 * j - k) * tau[at, r]
                        value += x[r] * (i + 1.0) * tau[up, r]
                        tau[at, r] = (value + 2.0 * y[r] * (j + 1.0) * tau[up + 1, r]) / k
                if j == 0:
                    for r in range(n):
                        power[r] = 1.0
                    for _ in range(2 + m - k):
                        for r in range(n):
                            power[r] *= w[r]
                else:
                    for r in range(n):
                        power[r] *= 0.5 * w[r]
                for r in range(n):
                    out[k, at, r] = power[r] * tau[at, r]
                at += 1
    if order >= 2:
        for r in range(n):
            slope = q[r] - p[r] * out[1, 0, r]
            curvature = (math.exp(0.5 * x[r] - shift[r]) / (damp[r] + x_g[r])) ** 2
            out[2, 0, r] = 0.5 * curvature
            if order >= 3:
                out[3, 0, r] = slope * curvature / 6.0
            if order >= 4:
                out[4, 0, r] = (slope * slope - p[r] * curvature) * curvature / 24.0


@njit(cache=True, nogil=True, error_model="numpy")
def _stirling(t, order, n, out):
    """Write Taylor coefficients of ``R(t) - t / 12`` into ``out`` for ``t >= 0``, where ``R`` is Stirling's remainder of ``log Gamma(1 / t)``."""
    for r in range(n):
        x = t[r]
        if x <= _STIRLING_REACH:
            # The k-th coefficient sums c_m C(i, k) t^(i - k) over odd i = 2m - 1 >= max(k, 3).
            for k in range(order + 1):
                total = 0.0
                for m in range(len(_STIRLING), max(k // 2, 1), -1):
                    total = total * x * x + _STIRLING_CHOOSE[k, m - 1]
                out[k, r] = total * x ** (2 * max(k // 2, 1) + 1 - k)
            continue
        s = 1.0 / x
        out[0, r] = 0.5 * math.log(s) - _HALF_LOG_TWO_PI - gnorm(s) - x / 12.0
        r0, r1, r2, r3 = sres_0123(s) if order else (0.0, 0.0, 0.0, 0.0)
        # s^i S^(i)(s)/i!, then s + ds = s/(1 + dt/t).
        scaled = (r0 + 0.5, (r1 - 0.5) / 2.0, (r2 + 1.0) / 6.0, (r3 - 3.0) / 24.0)
        power = 1.0
        for k in range(1, order + 1):
            power *= -s
            total = 0.0
            for i in range(1, k + 1):
                # The coefficient of x^k in (-x + x^2 - ...)^i is (-1)^k C(k-1, i-1).
                total += _BINOMIAL[k - 1, i - 1] * scaled[i - 1]
            out[k, r] = power * total - (1.0 / 12.0 if k == 1 else 0.0)


@njit(cache=True, nogil=True, error_model="numpy")
def _stirling_pair(q, p, order, n, out, spare):
    """Write the ``(Q, P)`` jet of ``c(Q, P) = R(t1) + R(t2)`` into ``out``, with ``t1 + t2 = D`` and ``t1 * t2 = D * P / 2``.

    Here ``D = Q**2 + 2 * P`` and ``t = (D +- Q * sqrt(D)) / 2``. The linear terms sum to
    ``D / 12``; the ``O(D**3)`` remainder cancels ``1 / sqrt(D)`` singularities in derivatives.
    """
    size = _PLANE[2][order]
    d, root, t, line, part = spare[0], spare[1], spare[2], spare[3], spare[4]
    jet_fill(d, 0, size, n, 0.0)
    for r in range(n):
        d[0, r] = q[r] * q[r] + 2.0 * p[r]
        line[0, r] = math.sqrt(d[0, r])
        for k in range(1, order + 1):
            line[k, r] = line[k - 1, r] * (1.5 - k) / (k * d[0, r])
        if order >= 1:
            d[1, r], d[2, r] = 2.0 * q[r], 2.0
        if order >= 2:
            d[3, r] = 1.0
    out[:size, :n] = d[:size, :n] / 12.0
    square = d[0, :n].copy()
    d[0, :n] = 0.0
    jet_compose(line, d, order, _PLANE, n, root, spare[5])
    for sign in (1.0, -1.0):
        for m in range(1, order + 1):
            for j in range(m + 1):
                at = m * (m + 1) // 2 + j
                for r in range(n):
                    cross = q[r] * root[at, r] + (root[at - m, r] if j < m else 0.0)
                    t[at, r] = 0.5 * (d[at, r] + sign * cross)
        for r in range(n):
            large = 0.5 * (square[r] + abs(q[r]) * math.sqrt(square[r]))
            t[0, r] = large if sign * q[r] >= 0.0 else 0.5 * square[r] * p[r] / large
        _stirling(t[0], order, n, line)
        t[0, :n] = 0.0
        jet_compose(line, t, order, _PLANE, n, part, spare[5])
        for c in range(size):
            for r in range(n):
                # Below this D the rest, D^3/360 at most, and its derivatives are under rounding.
                out[c, r] += part[c, r] if square[r] > _NO_REST else 0.0


@njit(cache=True, nogil=True, error_model="numpy")
def _loading(sigma, q, p, order, n, constant, out, spare):
    """Write the ``(sigma, Q, P)`` jet of ``K = log E[exp(sigma * W)]`` into ``out``, with ``NaN`` where the mean diverges.

    ``constant`` is the ``(Q, P)`` jet of ``c(Q, P)``. Callers pass deduplicated rows per distinct law.
    """
    size, plane = _CUBE[2][order], _PLANE[2][order]
    k_jet, far, line = spare[8], spare[9], spare[10]
    u, v, low, high, j_value, inverse, term = np.empty((7, _BLOCK))
    inside = np.empty(n, dtype=np.bool_)
    for r in range(n):
        u[r], v[r] = sigma[r] * q[r], 0.5 * sigma[r] * sigma[r] * p[r]
        root = math.sqrt(u[r] * u[r] + 4.0 * v[r])
        large = 0.5 * (abs(u[r]) + root)
        small = v[r] / large if v[r] else 0.0
        low[r], high[r] = (-large, small) if u[r] < 0.0 else (-small, large)
        j_value[r] = (1.0 + low[r]) * (1.0 + high[r])
        inside[r] = low[r] >= -0.5 and high[r] <= 1.0
    jet_fill(k_jet, 0, plane, n, 0.0)
    for node in range(len(_NODES)):
        t, weight = _NODES[node], _WEIGHTS[node] * (1.0 - _NODES[node])
        for r in range(n):
            inverse[r] = 1.0 / (1.0 + t * (u[r] - t * v[r]))
            term[r] = weight * inverse[r]
        for m in range(order + 1):
            for j in range(m + 1):
                at, factor = m * (m + 1) // 2 + j, _BINOMIAL[m, j] * (-t) ** (m + j)
                for r in range(n):
                    k_jet[at, r] += factor * term[r]
            for r in range(n):
                term[r] *= inverse[r]
    if not np.all(inside):
        # ((1 + z) log1p(z) - z)/z = log1p(z) + log1p(z)/z - 1, over the two roots
        unit = np.ones(n)
        for at, x in ((0, high[:n]), (1, low[:n])):
            _log1p_ratio(x, unit, np.zeros(n), unit, order, n, spare[at], spare[2])
            spare[at, 0, :n] += np.log1p(x) - 1.0
            power = np.full(n, -1.0)
            for k in range(1, order + 1):
                power = -power / (1.0 + x)
                spare[at, k, :n] += power / k
        _over_roots(spare[0], spare[1], high, low, order, n, far, spare[2:3])
        for c in range(plane):
            for r in range(n):
                k_jet[c, r] = k_jet[c, r] if inside[r] else far[c, r]
    du, dv, dj, a, b, shape = spare[5], spare[6], spare[7], spare[11], spare[12], spare[13]
    for block in (du, dv, b):
        jet_fill(block, 0, size, n, 0.0)
    for r in range(n):
        b[0, r] = sigma[r] * sigma[r]
        if order >= 1:
            b[1, r], du[1, r], du[2, r] = 2.0 * sigma[r], q[r], sigma[r]
            dv[1, r], dv[3, r] = sigma[r] * p[r], 0.5 * sigma[r] * sigma[r]
        if order >= 2:
            b[4, r], du[5, r], dv[4, r], dv[6, r] = 1.0, 1.0, 0.5 * p[r], sigma[r]
        if order >= 3:
            dv[12, r] = 0.5  # sigma^2 P
    for c in range(size):
        for r in range(n):
            dj[c, r] = du[c, r] - dv[c, r]
    jet_compose_pair(k_jet, du, dv, order, _CUBE, n, a, spare[:4])
    jet_product(b, a, order, _CUBE, n, out)  # sigma^2 k
    for r in range(n):
        line[0, r], power = -0.5 * math.log(j_value[r]), 0.5
        for k in range(1, order + 1):
            power /= -j_value[r]
            line[k, r] = power / k
    jet_compose(line, dj, order, _CUBE, n, a, b)  # -log(J)/2
    for c in range(size):
        for r in range(n):
            out[c, r] += a[c, r]
    for r in range(n):
        line[0, r] = 1.0 / math.sqrt(j_value[r])
        for k in range(1, order + 1):
            line[k, r] = line[k - 1, r] * (0.5 - k) / (k * j_value[r])
    jet_compose(line, dj, order, _CUBE, n, a, b)
    jet_fill(b, 0, size, n, 0.0)
    for r in range(n):
        b[0, r] = q[r] - sigma[r] * p[r]
        if order >= 1:
            b[1, r], b[2, r], b[3, r] = -p[r], 1.0, -sigma[r]
        if order >= 2:
            b[6, r] = -1.0
    jet_product(a, b, order, _CUBE, n, shape)  # Q' = (Q - sigma P) J^(-1/2)
    _stirling_pair(shape[0], p, order, n, a, spare)
    jet_fill(shape, 0, 1, n, 0.0)
    jet_fill(dv, 0, size, n, 0.0)
    if order >= 1:
        jet_fill(dv, 3, 4, n, 1.0)
    jet_compose_pair(a, shape, dv, order, _CUBE, n, b, spare[:4])
    for c in range(size):
        for r in range(n):
            out[c, r] += b[c, r]
    for c in range(plane):
        at = _PLANE_IN_CUBE[c]
        for r in range(n):
            out[at, r] -= constant[c, r]
    for r in range(n):
        out[0, r] += 0.0 if low[r] > -1.0 and j_value[r] > 0.0 else np.nan


@njit(cache=True, nogil=True, error_model="numpy")
def distinct(a, b, c):
    """Return ``(key, row_of)`` deduplicating triples ``(a[i], b[i], c[i])`` via a fixed-size hash table.

    ``key[i]`` indexes a representative row in ``row_of``; hash collisions only assign an extra
    duplicate key without altering downstream values.
    """
    rows = len(a)
    key, row_of = np.empty(rows, dtype=np.int64), np.empty(rows, dtype=np.int64)
    bits = (a.view(np.uint64), b.view(np.uint64), c.view(np.uint64))
    slots = np.full(_SLOTS, -1)
    keys = 0
    for i in range(rows):
        mixed = bits[0][i] * _HASH[0] ^ bits[1][i] * _HASH[1] ^ bits[2][i] * _HASH[2]
        slot = np.int64((mixed * _HASH[0]) >> _HASH_SHIFT)
        found = slots[slot]
        f = row_of[found] if found >= 0 else 0
        if found < 0 or a[f] != a[i] or b[f] != b[i] or c[f] != c[i]:
            found = slots[slot] = keys
            row_of[keys] = i
            keys += 1
        key[i] = found
    return key, row_of[:keys]


@njit(cache=True, nogil=True, error_model="numpy")
def _laws(sigma, shape, tail, mean_form, order, spare):
    """Return ``(key, free, loading)`` of ``w``-independent log-density and ``K / sigma`` jets per distinct ``(scale, shape, tail)``.

    Terms depending only on ``(shape, tail)`` are evaluated once per distinct pair to avoid
    redundant work when only ``scale`` varies by row. ``loading`` is zero in the location form.
    """
    cube, plane = _CUBE[2][order], _PLANE[2][order]
    key, row_of = distinct(sigma, shape, tail)
    s_of, q_of, p_of = sigma[row_of], shape[row_of], tail[row_of]
    pair, one_of = distinct(q_of, p_of, p_of)
    pairs, lines = np.empty((plane, len(one_of))), np.empty((order + 1, len(one_of)))
    constant, line = np.empty((15, _BLOCK)), np.empty((MAX_ORDER + 1, _BLOCK))
    for start in range(0, len(one_of), _BLOCK):
        at = one_of[start : start + _BLOCK]
        _stirling_pair(q_of[at], p_of[at], order, len(at), constant, spare)
        _stirling(0.5 * p_of[at], order, len(at), line)
        pairs[:, start : start + len(at)] = constant[:plane, : len(at)]
        lines[:, start : start + len(at)] = line[: order + 1, : len(at)]
    free, loading = np.zeros((cube, len(row_of))), np.zeros((cube, len(row_of)))
    over, own_loading, scaled = np.empty((3, 35, _BLOCK))
    for start in range(0, len(row_of), _BLOCK):
        s, q, p = (
            s_of[start : start + _BLOCK],
            q_of[start : start + _BLOCK],
            p_of[start : start + _BLOCK],
        )
        n, own, of = len(s), free[:, start : start + _BLOCK], pair[start : start + _BLOCK]
        jet_fill(over, 0, cube, n, 0.0)
        for r in range(n):
            own[0, r] = p[r] / 24.0 - math.log(s[r])
            if order:
                own[_TAIL_IN_CUBE[1], r] = 1.0 / 24.0
            inverse, half = 1.0 / s[r], 1.0
            for k in range(order + 1):
                own[_TAIL_IN_CUBE[k], r] += lines[k, of[r]] * half
                over[_SCALE_IN_CUBE[k], r] = inverse
                if k < order:
                    own[_SCALE_IN_CUBE[k + 1], r] = -inverse / (k + 1)
                inverse, half = -inverse / s[r], 0.5 * half
        for c in range(plane):
            at = _PLANE_IN_CUBE[c]
            for r in range(n):
                constant[c, r] = pairs[c, of[r]]
                own[at, r] -= constant[c, r]
        if mean_form:
            _loading(s, q, p, order, n, constant, own_loading, spare)
            jet_product(own_loading, over, order, _CUBE, n, scaled)
            for c in range(cube):
                for r in range(n):
                    loading[c, start + r] = scaled[c, r]
    return key, free, loading


@njit(cache=True, nogil=True, error_model="numpy")
def _density(z, first, s, q, p, key, laws, mean_form, order, n, out, blocks):
    """Write Taylor coefficients of ``log f + log y + log(2 pi) / 2`` in ``(first, scale, shape, tail)`` into ``out``.

    ``z`` is ``log(y / mean)`` (mean form) or ``log y - location`` (location form); ``key``
    maps each row to its entry in ``laws``.
    """
    size, cube = _ROW[2][order], _CUBE[2][order]
    spare, curve, step, product = blocks
    _, free, loading = laws
    w, line, factor = spare[11, 0], spare[12], spare[13, 0]
    for r in range(n):
        w[r] = loading[0, key[r]] + z[r] / s[r]
    _curve(w, q, p, order, n, curve, spare)
    if order == 0:
        for r in range(n):
            out[0, r] = free[0, key[r]] - curve[0, 0, r]
        return
    # w's increment, then T by Horner's rule in it: K/sigma, then z/sigma, whose derivatives in the
    # first parameter are those of -log(mean)/sigma or -location/sigma.
    jet_fill(step, 0, size, n, 0.0)
    for c in range(1, cube):
        to = _CUBE_IN_ROW[c]
        for r in range(n):
            step[to, r] = loading[c, key[r]]
    for r in range(n):
        line[0, r] = 1.0 / s[r]
    for k in range(1, order + 1):
        for r in range(n):
            line[k, r] = -line[k - 1, r] * line[0, r]
    for m in range(order + 1 if mean_form else 2):
        for r in range(n):
            if m == 0:
                factor[r] = z[r]
            elif mean_form:
                factor[r] = (-1.0 if m == 1 else -factor[r]) / first[r]
            else:
                factor[r] = -1.0
        for k in range(0 if m else 1, order + 1 - m):
            to = _FIRST_SCALE[m, k]
            for r in range(n):
                step[to, r] += factor[r] / max(m, 1) * line[k, r]
    for r in range(n):
        out[0, r] = curve[order, 0, r]
    for k in range(order - 1, -1, -1):
        top = order - k
        for c in range(_ROW[2][top]):
            for r in range(n):
                product[c, r] = out[c, r] if c < _ROW[2][top - 1] else 0.0
        jet_product(product, step, top, _ROW, n, out)
        for c in range(_PLANE[2][top]):
            to = _PLANE_IN_ROW[c]
            for r in range(n):
                out[to, r] += curve[k, c, r]
    for c in range(size):
        for r in range(n):
            out[c, r] = -out[c, r]
    for c in range(cube):
        to = _CUBE_IN_ROW[c]
        for r in range(n):
            out[to, r] += free[c, key[r]]


@njit(cache=True, nogil=True, error_model="numpy")
def _scratch():
    """Allocate the reusable workspace buffers read by :func:`_density`."""
    return (
        np.empty((14, 35, _BLOCK)),
        np.empty((MAX_ORDER + 1, 15, _BLOCK)),
        np.empty((70, _BLOCK)),
        np.empty((70, _BLOCK)),
    )


@njit(cache=True, nogil=True, error_model="numpy")
def _write(out, start, n, multiplier, order, jets):
    """Convert Taylor coefficients in ``out`` to scaled packed partial derivatives for rows ``start..start + n``."""
    j0, j1, j2, j3, j4 = jets
    for r in range(n):
        j0[start + r] = multiplier[start + r] * out[0, r]
    for level, stop in ((j1, 5), (j2, 15), (j3, 35), (j4, 70)):
        width = level.shape[1]
        for c in range(width if stop <= _ROW[2][order] else 0):
            at = stop - width + c
            for r in range(n):
                level[start + r, c] = multiplier[start + r] * (out[at, r] * _FACTORS[at])


@njit(cache=True, nogil=True, error_model="numpy")
def gb2_rows(y, first, sigma, shape, tail, multiplier, mean_form, order, j0, j1, j2, j3, j4):
    """Write packed jets ``j0..j4`` (up to ``order``) of the GB2 log density in ``(first, scale, shape, tail)``.

    Omits the parameter-independent carrier ``-log y - log(2 pi) / 2`` and scales each row by
    ``multiplier``. ``first`` is ``mean`` or ``location`` according to ``mean_form``; rows with
    no finite mean in the mean form receive ``NaN``.
    """
    blocks, out, z = _scratch(), np.empty((70, _BLOCK)), np.empty(_BLOCK)
    laws = _laws(sigma, shape, tail, mean_form, order, blocks[0])
    for start in range(0, len(y), _BLOCK):
        n = min(_BLOCK, len(y) - start)
        for r in range(n):
            i = start + r
            z[r] = logratio(y[i], first[i]) if mean_form else math.log(y[i]) - first[i]
        s, q, p = sigma[start:], shape[start:], tail[start:]
        _density(z, first[start:], s, q, p, laws[0][start:], laws, mean_form, order, n, out, blocks)
        _write(out, start, n, multiplier, order, (j0, j1, j2, j3, j4))


@njit(cache=True, nogil=True, error_model="numpy")
def gb2_tail_rows(y, first, sigma, shape, tail, upper, reads, mean_form, order, j0, j1, j2, j3, j4):
    """Write packed jets of ``log P(Y > y)`` (``upper=True``) or ``log P(Y <= y)`` for finite ``y > 0``.

    When ``reads == EXCESS``, writes ``log(E[(Y - y)+] / y)`` into ``j0`` (value only, ``upper``
    ignored) for rows where the density at ``y`` decays faster than ``y**-2``. Mean-form rows
    without a finite mean receive ``NaN``.
    """
    size = _ROW[2][order]
    blocks, one, centre = _scratch(), np.ones(len(y)), np.empty(70)
    spare, curve, _, product = blocks
    line = spare[0]
    out, total, powers = np.empty((3, 70, _BLOCK))
    at, z, step, weight, same_first, s, q, p = np.empty((8, _BLOCK))
    laws = _laws(sigma, shape, tail, mean_form, order, spare)
    key = np.empty(_BLOCK, dtype=np.int64)
    for i in range(len(y)):
        for r in range(_BLOCK):
            same_first[r], s[r], q[r], p[r] = first[i], sigma[i], shape[i], tail[i]
            key[r] = laws[0][i]
        start = logratio(y[i], first[i]) if mean_form else math.log(y[i]) - first[i]
        at[0] = start / s[0] + laws[2][0, key[0]]
        side = 1.0 if at[0] >= 0.0 else -1.0
        # The rule's unit: about where the log integrand has dropped by one. The drop is convex.
        _curve(at, q, p, 2, 1, curve, spare)
        centred, level, slope = at[0], curve[0, 0, 0], abs(curve[1, 0, 0])
        unit = 2.0 / (slope + math.sqrt(slope * slope + 4.0 * curve[2, 0, 0]))
        lift, last, drop = 1.0 if reads == EXCESS else 0.0, 0, 0.0
        while drop < _DROP:
            far = unit * 2.0**last
            last += 1
            at[0] = centred + side * far
            _curve(at, q, p, 0, 1, curve, spare)
            drop = curve[0, 0, 0] - level - lift * s[0] * far
        near = last <= 3
        reach = (last - 1) * math.log(2.0) + 0.6**last - _FIRST_NODE
        # The end point takes one work-array column, leaving at most _BLOCK - 1 (127) nodes.
        # They reach 2**28 times the rule's unit, enough until tail passes about 1e13.
        count = len(_LEGENDRE) if near else min(max(_FEWEST, int(reach / _WIDEST) + 2), _BLOCK - 1)
        jet_fill(total, 0, size, 1, 0.0)
        # Column 0 is the end point, whose jet centres the nodes'.
        n = count + 1
        step[0], weight[0] = 0.0, 0.0
        for r in range(1, n):
            if near:
                half = 0.5 * s[0] * unit * 2.0 ** (last - 1)
                step[r] = half * (_LEGENDRE[r - 1] + 1.0)
                weight[r] = half * _LEGENDRE_WEIGHTS[r - 1]
            else:
                x = _FIRST_NODE + reach / (count - 1) * (r - 1)
                step[r] = s[0] * unit * math.exp(x - math.exp(-x))
                weight[r] = reach / (count - 1) * step[r] * (1.0 + math.exp(-x))
        for r in range(n):
            z[r] = start + side * step[r]
        _density(z, same_first, s, q, p, key, laws, mean_form, order, n, out, blocks)
        for c in range(size):
            centre[c] = out[c, 0]
        for r in range(1, n):
            more = lift * step[r]
            if reads == EXCESS:
                more += math.log(-math.expm1(-step[r]))
            weight[r] *= math.exp(out[0, r] - centre[0] + more)
            total[0, 0] += weight[r]
        if order:
            for c in range(size):
                for r in range(n):
                    # A node without weight adds nothing, whatever its derivatives; a NaN stays one.
                    out[c, r] = out[c, r] - centre[c] if c and weight[r] != 0.0 else 0.0
            for k in range(order + 1):
                jet_fill(line, k, k + 1, n, _INVERSE_FACTORIAL[k])
            jet_compose(line, out, order, _ROW, n, powers, product)
            for c in range(1, size):
                for r in range(1, n):
                    total[c, 0] += weight[r] * powers[c, r]
        value, power = total[0, 0], -1.0
        line[0, 0] = centre[0] + math.log(value) - _HALF_LOG_TWO_PI
        for k in range(1, order + 1):
            power *= -1.0 / value
            line[k, 0] = power / k
        total[0, 0] = 0.0
        jet_compose(line, total, order, _ROW, 1, out, product)
        for c in range(1, size):
            out[c, 0] += centre[c]
        if reads != PROBABILITY:
            j0[i] = out[0, 0]
        elif (side > 0.0) != upper:
            # This side is 1 - e^v, v the other's log.
            v = out[0, 0]
            odds = 1.0 / math.expm1(-v)
            bend = -odds * (1.0 + odds)
            line[0, 0], line[1, 0], line[2, 0] = math.log1p(-math.exp(v)), -odds, bend / 2.0
            line[3, 0] = bend * (1.0 + 2.0 * odds) / 6.0
            line[4, 0] = bend * (1.0 + 6.0 * odds * (1.0 + odds)) / 24.0
            out[0, 0] = 0.0
            jet_compose(line, out, order, _ROW, 1, total, product)
            _write(total, i, 1, one, order, (j0, j1, j2, j3, j4))
        else:
            _write(out, i, 1, one, order, (j0, j1, j2, j3, j4))


@njit(cache=True, nogil=True, error_model="numpy")
def mean_loading_rows(sigma, shape, tail, out):
    """Write ``K = log E[exp(sigma * W)]`` per row into ``out``, with ``NaN`` where the mean diverges."""
    key, _, loading = _laws(sigma, shape, tail, True, 0, np.empty((14, 35, _BLOCK)))
    for i in range(len(sigma)):
        out[i] = sigma[i] * loading[0, key[i]]


@njit(cache=True, nogil=True, error_model="numpy")
def chebyshev_rows(curves, which, x, out):
    """Evaluate the Chebyshev series ``curves[which[i]]`` at ``x[i]`` in ``[-1, 1]`` into ``out[i]`` by Clenshaw's rule."""
    for i in range(len(x)):
        after, later = 0.0, 0.0
        for k in range(curves.shape[1] - 1, 0, -1):
            after, later = 2.0 * x[i] * after - later + curves[which[i], k], after
        out[i] = x[i] * after - later + curves[which[i], 0]


_POOLED_ROW_KERNELS = (gb2_rows, gb2_tail_rows, mean_loading_rows, chebyshev_rows)

__all__ = [
    "EXCESS",
    "PROBABILITY",
    "chebyshev_rows",
    "distinct",
    "gb2_rows",
    "gb2_tail_rows",
    "mean_loading_rows",
]
