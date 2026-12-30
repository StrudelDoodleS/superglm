"""Two-argument engine ``H(z, rho) = (1 / z) * integral_0^z dx / R(x)`` and partials to order four.

Entry point: :func:`lean_arcsinh_into`, writing ``H`` and its partial derivatives with respect
to ``(z, rho)`` where ``R(x)**2 = 1 + 2 * rho * x + x**2``.

Method: ``SHASHLSS`` writes the inverse normal score ``W = r * H(t * r, rho)`` for
standardised residual ``r`` and tail ``t``, which stays regular at ``t = 0`` (``H = 1``).
Because ``1 / R`` generates the Legendre polynomials ``P_n(-rho)`` (DLMF 18.12.11), small
``|z|`` uses a power series in ``z``; larger ``|z|`` differentiates the closed form
``G = z * H`` and recovers ``z * H_pq = G_pq - p * H_(p-1)q``. Symmetry
``H(-z, -rho) = H(z, rho)`` reduces every call to ``z >= 0`` without subtracting nearly equal
numbers as ``rho`` approaches ``1`` or ``-1``; past the limiting edge (``1 + rho * z < 0``),
partials grow as ``(1 - rho**2)**(-q)``.
"""

from __future__ import annotations

import math

import numpy.random
from numba import njit

# Power-series |z| cutoffs for calls up to order 2 and for higher orders.
_NEAR, _NEAR_HIGH = 0.1, 0.3
_MOST_TERMS = 80
WORK_SIZE = 15


@njit(cache=True, nogil=True)
def _series(z, rho, order, out, work):
    """Accumulate ``H = sum_n P_n(-rho) * z**n / (n + 1)`` and its partials for small ``z >= 0``."""
    out[: (order + 1) * (order + 2) // 2] = 0.0
    # Current and previous P_n^(q)(-rho) by derivative order q, and z-derivatives of z**n.
    now, before, power = work[:5], work[5:10], work[10:]
    work[:] = 0.0
    now[0] = power[0] = 1.0
    size = 1.0
    for n in range(_MOST_TERMS):
        sign = 1.0 / (n + 1.0)
        for q in range(order + 1):
            for p in range(order + 1 - q):
                out[(p + q) * (p + q + 1) // 2 + q] += sign * now[q] * power[p]
            sign = -sign
        if n > order:
            size *= z  # Smallest power of z retained by partials of this order: z**(n - order).
            if size * float(n) ** (2 * order) < 1e-17:
                break
        for q in range(order, 0, -1):
            before[q], now[q] = now[q], before[q] + (2 * n + 1) * now[q - 1]
            power[q] = z * power[q] + q * power[q - 1]
        before[0], now[0] = now[0], (-(2 * n + 1) * rho * now[0] - n * before[0]) / (n + 1)
        power[0] *= z


@njit(cache=True, nogil=True)
def lean_arcsinh_into(z, rho, upper, order, out, work):
    """Write ``H(z, rho)`` and its partials in ``(z, rho)`` up to ``order`` into ``out``; ``upper`` is unused."""
    turned = z < 0.0
    if turned:
        z, rho = -z, -rho
    if z < (_NEAR if order < 3 else _NEAR_HIGH):
        _series(z, rho, order, out, work)
    else:
        a = z + rho
        square = a * a + (1.0 - rho) * (1.0 + rho)
        root = math.sqrt(square)
        # Split at z = 1 so neither branch subtracts nearly equal terms.
        g = (
            math.log1p(2.0 * z / (1.0 - z + root))
            if z < 1.0
            else math.log((a + root) / (1.0 + rho))
        )
        out[0] = g / z
        if order >= 1:
            _leans(z, rho, square, root, order, out)
            i = 1.0 / root
            i3 = i / square
            out[1] = i
        if order >= 2:
            out[3] = -a * i3
            out[4] = -z * i3
        if order >= 3:
            i5 = i3 / square
            out[6] = (3.0 * a * a - square) * i5
            out[7] = (3.0 * a * z - square) * i5
            out[8] = 3.0 * z * z * i5
        if order >= 4:
            i7 = i5 / square
            out[10] = (9.0 * square - 15.0 * a * a) * a * i7
            out[11] = ((3.0 * z + 6.0 * a) * square - 15.0 * a * a * z) * i7
            out[12] = (6.0 * square - 15.0 * a * z) * z * i7
            out[13] = -15.0 * z * z * z * i7
        # Convert partials of G = z * H to partials of H using the preceding z-derivative.
        for total in range(1, order + 1):
            first = total * (total + 1) // 2
            for q in range(total + 1):
                p = total - q
                lower = p * out[first - total + q] if p else 0.0
                out[first + q] = (out[first + q] - lower) / z
    if turned:
        for total in range(1, order + 1, 2):
            first = total * (total + 1) // 2
            for at in range(first, first + total + 1):
                out[at] = -out[at]


@njit(cache=True, nogil=True)
def _leans(z, rho, square, root, order, out):
    """Write pure ``rho`` partials of ``G`` from ``G_rho = -z**2 / (R * (B + R))``, ``B = 1 + rho * z``.

    Past the limiting edge ``B < 0``, the same form in ``-B`` yields ``-2 / (1 - rho**2) - G_rho``.
    """
    side = 1.0 if 1.0 + rho * z >= 0.0 else -1.0
    b = side * (1.0 + rho * z)
    d = root * (b + root)
    scale = -side * z * z / d
    out[2] = scale
    if order >= 2:
        d1 = z * (2.0 + side * root + b / root) / d
        out[5] = -scale * d1
    if order >= 3:
        d2 = z * z * (2.0 * side * square - b) / (square * root * d)
        out[9] = scale * (2.0 * d1 * d1 - d2)
    if order >= 4:
        d3 = 3.0 * z**3 * (b - side * square) / (square * square * root * d)
        out[14] = -scale * (d3 - 6.0 * d1 * d2 + 6.0 * d1**3)
    if side < 0.0:
        near, far, factor = 1.0 / (1.0 - rho), 1.0 / (1.0 + rho), 1.0
        up, down = near, far
        for q in range(1, order + 1):
            out[q * (q + 1) // 2 + q] -= factor * (up + down)
            up *= near
            down *= -far
            factor *= q


_POOLED_ROW_KERNELS = (lean_arcsinh_into,)
