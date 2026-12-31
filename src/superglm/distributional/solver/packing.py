"""Canonical symmetric-channel packing for distributional derivatives."""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import NDArray

# NEON: least pivot of a row's curvature once every predictor's own is 1. The factor divides the
# score by its root and the row multiplies by it, so a direction without curvature keeps its score
# while its curvature stays nothing beside the others'. The size decides nothing: with 1e-300 the
# sums over clusters are the same.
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
    """NEON: Return ``by W by'`` for every row's packed ``W``, packed."""
    left, right = np.array(packed_pairs(len(by))).T
    a, b = left[:, None], right[:, None]
    turn = by[left, a] * by[right, b] + (a != b) * by[left, b] * by[right, a]
    return packed @ turn


def row_cholesky(
    curvature: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """NEON: Return ``(size, L, positive)``: every row's packed curvature is ``C C'``, with the
    lower triangular ``C = size[:, :, None] * L``.

    ``size`` is each predictor's own root curvature, so that the response's unit decides nothing; a
    predictor without any takes the row's largest, and a row without any has ``size`` 0. A pivot
    under ``LEAST_PIVOT`` is raised to it: ``positive`` flags the rows where none was, whose curvature has
    no negative direction. Without pivoting a row that is nearly singular in two directions is off
    by ``u / LEAST_PIVOT`` of its own curvature at most.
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
            positive &= left > LEAST_PIVOT
            factor[:, m, m] = np.sqrt(np.maximum(left, LEAST_PIVOT))
        else:
            factor[:, k, m] = left / factor[:, m, m]
    return size, factor, positive
