"""Canonical symmetric-channel packing for distributional derivatives."""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import NDArray

# Minimum normalised Cholesky pivot per row curvature block. Raising zero pivots keeps
# zero-curvature directions carrying their score with negligible added curvature. The size decides
# nothing: sums over clusters are the same at 1e-300.
LEAST_PIVOT = 1e-12


def _positive_parameter_count(k_parameters: int) -> int:
    if isinstance(k_parameters, bool):
        raise TypeError("k_parameters must be an integer")
    try:
        count = operator.index(k_parameters)
    except TypeError as exc:
        raise TypeError("k_parameters must be an integer") from exc
    if count < 1:
        raise ValueError("k_parameters must be at least one")
    return count


def packed_pairs(k_parameters: int) -> tuple[tuple[int, int], ...]:
    """Return canonical upper-triangular parameter pairs."""
    count = _positive_parameter_count(k_parameters)
    return tuple((left, right) for left in range(count) for right in range(left, count))


def congruent(packed: NDArray[np.float64], by: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return each row's packed symmetric congruence ``by @ W @ by.T``."""
    left, right = np.array(packed_pairs(len(by))).T
    a, b = left[:, None], right[:, None]
    turn = by[left, a] * by[right, b] + (a != b) * by[left, b] * by[right, a]
    return packed @ turn


def row_cholesky(
    curvature: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Return ``(size, L, positive)`` factoring each row's packed curvature as ``C @ C.T``.

    Here ``C = size[:, :, None] * L`` is lower triangular. ``size`` holds each parameter's root
    diagonal curvature (falling back to the row maximum when a diagonal is zero, or zero for an
    all-zero row) so factorisation is invariant to parameter scaling. Any pivot at or below
    ``LEAST_PIVOT`` is raised to it, clears ``positive`` (which marks rows with no negative
    direction), and zeroes the off-diagonal entries below it in that column so rounding noise in
    a semidefinite row is not amplified by ``1 / sqrt(LEAST_PIVOT)``.
    """
    width = int((np.sqrt(8 * curvature.shape[1] + 1) - 1) // 2)
    pairs = packed_pairs(width)
    own = np.maximum(curvature[:, [at for at, (a, b) in enumerate(pairs) if a == b]], 0.0)
    size = np.sqrt(own)
    size = np.where(size > 0.0, size, np.max(size, axis=1, keepdims=True))
    unit = np.where(size > 0.0, size, 1.0)
    factor, positive = np.zeros((len(size), width, width)), np.ones(len(size), dtype=np.bool_)
    for at, (m, k) in enumerate(pairs):
        left = curvature[:, at] / (unit[:, m] * unit[:, k])
        if m:
            left -= np.einsum("ij,ij->i", factor[:, k, :m], factor[:, m, :m])
        if k == m:
            positive &= (seen := left > LEAST_PIVOT)
            factor[:, m, m] = np.sqrt(np.maximum(left, LEAST_PIVOT))
        else:
            factor[:, k, m] = np.where(seen, left / factor[:, m, m], 0.0)
    return size, factor, positive
