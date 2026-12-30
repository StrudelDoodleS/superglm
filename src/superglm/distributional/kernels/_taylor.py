"""Truncated Taylor (jet) arithmetic for compiled row laws, orders 0 to 4 across row blocks.

Each block of jets in ``k`` variables is an array of shape ``(coefficient, row)`` storing
Taylor coefficients (not partial derivatives), ordered by total degree and within each degree
in ``itertools.combinations_with_replacement`` order (matching packed jets ``J0..J4``). The
row axis runs innermost so Numba vectorises across rows.

``DERIVATIVES[k]`` holds the factorial factors converting Taylor coefficients to partial
derivatives, ``PRODUCTS[k]`` stores ``(triples, stops, sizes)`` for degree-ordered
multiply-adds, and ``POSITION[k]`` maps each sorted variable-index tuple to its slot.

Entry points: :func:`jet_fill`, :func:`jet_product`, :func:`jet_compose` (composition of a
univariate series with one jet) and :func:`jet_compose_pair` (bivariate series with two jets).

Not here: any distribution law. Used by :mod:`superglm.distributional.kernels._gb2_rows`.

Method: Griewank and Walther (2008), *Evaluating Derivatives*, 2nd ed., chapter 13.
"""

from __future__ import annotations

import math
from collections import Counter
from itertools import combinations_with_replacement

import numpy as np
import numpy.random
from numba import njit

MAX_ORDER = 4


def _space(k: int):
    monomials = [
        m for n in range(MAX_ORDER + 1) for m in combinations_with_replacement(range(k), n)
    ]
    at = {m: i for i, m in enumerate(monomials)}
    rows = np.array(
        sorted(
            (len(a) + len(b), at[tuple(sorted(a + b))], at[a], at[b])
            for a in monomials
            for b in monomials
            if len(a) + len(b) <= MAX_ORDER
        ),
        dtype=np.int64,
    )
    stops = np.searchsorted(rows[:, 0], np.arange(MAX_ORDER + 1), side="right")
    sizes = np.array([math.comb(k + n, n) for n in range(MAX_ORDER + 1)])
    factors = [math.prod(math.factorial(c) for c in Counter(m).values()) for m in monomials]
    return (rows[:, 1:].copy(), stops, sizes), np.array(factors, dtype=np.float64), at


_SPACES = {k: _space(k) for k in (2, 3, 4)}
PRODUCTS = {k: space[0] for k, space in _SPACES.items()}
DERIVATIVES = {k: space[1] for k, space in _SPACES.items()}
#: ``POSITION[k][monomial]`` maps a sorted tuple of variable indices to its coefficient slot.
POSITION = {k: space[2] for k, space in _SPACES.items()}


@njit(cache=True, nogil=True, error_model="numpy")
def jet_fill(out, first, last, n, value):
    """Fill coefficients ``first`` to ``last`` (exclusive) for rows ``0..n`` with ``value``.

    Uses explicit loops because slice assignment incurs higher overhead in Numba.
    """
    for a in range(first, last):
        for r in range(n):
            out[a, r] = value


@njit(cache=True, nogil=True, error_model="numpy")
def jet_product(f, g, order, space, n, out):
    """Write the truncated product ``f * g`` up to ``order`` for rows ``0..n`` into ``out``.

    ``out`` must not alias ``f`` or ``g``.
    """
    triples, stops, sizes = space
    jet_fill(out, 0, sizes[order], n, 0.0)
    for t in range(stops[order]):
        a, b, c = triples[t, 0], triples[t, 1], triples[t, 2]
        for r in range(n):
            out[a, r] += f[b, r] * g[c, r]


@njit(cache=True, nogil=True, error_model="numpy")
def jet_compose(coefficients, d, order, space, n, out, spare):
    """Evaluate ``sum_k coefficients[k] * d**k`` into ``out`` by Horner's rule.

    ``d`` must have zero constant term.
    """
    sizes = space[2]
    for r in range(n):
        out[0, r] = coefficients[order, r]
    for k in range(order - 1, -1, -1):
        before = sizes[order - k - 1]
        for a in range(before):
            for r in range(n):
                spare[a, r] = out[a, r]
        jet_fill(spare, before, sizes[order - k], n, 0.0)
        jet_product(spare, d, order - k, space, n, out)
        for r in range(n):
            out[0, r] += coefficients[k, r]


@njit(cache=True, nogil=True, error_model="numpy")
def jet_compose_pair(coefficients, du, dv, order, space, n, out, spare):
    """Evaluate a bivariate series ``F(u + du, v + dv)`` into ``out`` from its 2-variable jet ``coefficients``.

    ``du`` and ``dv`` must have zero constant term, and ``spare`` must provide four buffers shaped like ``out``.
    """
    sizes = space[2]
    line, inner, padded, outer = spare[0], spare[1], spare[2], spare[3]
    for j in range(order, -1, -1):
        top = order - j
        for i in range(top + 1):
            for r in range(n):
                line[i, r] = coefficients[(i + j) * (i + j + 1) // 2 + j, r]
        jet_compose(line, du, top, space, n, inner, padded)
        jet_fill(outer, 0, sizes[top], n, 0.0)
        if top:
            for a in range(sizes[top]):
                for r in range(n):
                    padded[a, r] = out[a, r] if a < sizes[top - 1] else 0.0
            jet_product(padded, dv, top, space, n, outer)
        for a in range(sizes[top]):
            for r in range(n):
                out[a, r] = inner[a, r] + outer[a, r]


_POOLED_ROW_KERNELS = (jet_fill, jet_product, jet_compose, jet_compose_pair)

__all__ = [
    "DERIVATIVES",
    "MAX_ORDER",
    "POSITION",
    "PRODUCTS",
    "jet_compose",
    "jet_compose_pair",
    "jet_fill",
    "jet_product",
]
