"""Row-level natural likelihood derivatives and probabilities for ``MultinomialLSS``.

Entry points are :func:`evaluate_multinomial_rows`,
:func:`multinomial_natural_derivatives`, :func:`log_coefficient` and
:func:`class_probabilities`.

Method: parameterised in the odds ``o_j = p_j / p_ref`` against the reference
class (stored in the last row or column of counts and probabilities). With
counts ``y``, row total ``m``, weight ``w`` and ``T = 1 + sum_j o_j``,

    l = w [sum_j y_j log(o_j / T) - y_ref log T],   dl/do_j = w (y_j - m o_j / T) / o_j.

Own-class derivatives form ``1 - p_j`` from the sum of the remaining classes'
odds rather than ``1 - p_j`` directly, avoiding cancellation near ``p_j = 1``
where ``m p^2 - m p`` can lose its sign and produce an indefinite Hessian.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.random
import scipy.linalg
from numba import njit
from numpy.typing import NDArray
from scipy import special

from superglm.distributional.kernels._common import blocked_rows, readonly
from superglm.distributional.kernels._curvature_direction import packed_tuples


@njit(cache=True, nogil=True, error_model="numpy")
def _rows(counts, weight, odds, start, stop, order, value, score, hessian, third):
    """Evaluate rows ``start:stop`` of the weighted log-likelihood (without carrier) and derivatives.

    ``counts`` has shape ``(K, n)`` with the reference class last and ``odds`` has shape
    ``(K - 1, n)``; outputs past ``order`` are not written. Zero counts contribute nothing
    regardless of the class probability.
    """
    others = odds.shape[0]
    for i in range(start, stop):
        total = 1.0
        rows = counts[others, i]
        for j in range(others):
            total += odds[j, i]
            rows += counts[j, i]
        summed = -counts[others, i] * math.log(total)
        mixed2 = weight[i] * (rows / total / total)
        mixed3 = -2.0 * mixed2 / total
        at2 = at3 = 0
        for j in range(others):
            o, count = odds[j, i], counts[j, i]
            if count != 0.0:
                summed += count * math.log(o / total)
            if order == 0:
                continue
            rest = 1.0
            for k in range(others):
                if k != j:
                    rest += odds[k, i]
            p, got, missed = o / total, count * (rest / total), rows - count
            score[i, j] = weight[i] * ((got - missed * p) / o)
            if order == 1:
                continue
            left = others - j
            for k in range(1, left):
                hessian[i, at2 + k] = mixed2
            hessian[i, at2] = weight[i] * ((missed * p * p - got * (1.0 + p)) / o / o)
            at2 += left
            if order == 2:
                continue
            for k in range(1, left * (left + 1) // 2):
                third[i, at3 + k] = mixed3
            own = got * (1.0 + p + p * p) - missed * p * p * p
            third[i, at3] = 2.0 * weight[i] * (own / o / o / o)
            at3 += left * (left + 1) // 2
        value[i] = weight[i] * summed


_POOLED_ROW_KERNELS = (_rows,)


def evaluate_multinomial_rows(
    counts: NDArray, odds: NDArray, weight: NDArray, derivative_order: int = 2
) -> tuple[NDArray, NDArray, NDArray, NDArray[np.bool_]]:
    """Return weighted row log-likelihoods, scores, packed natural Hessians and a finite mask.

    ``counts`` has shape ``(n, K)`` with the reference class last and ``odds`` has shape
    ``(n, K - 1)``. Non-finite rows are zeroed out and marked ``False`` in the mask.
    """
    n, others = odds.shape
    value = np.empty(n)
    score = np.empty((n if derivative_order else 0, others))
    hessian = np.empty((n if derivative_order == 2 else 0, others * (others + 1) // 2))
    table, mass, natural = (np.array(v, order="C") for v in (counts.T, weight, odds.T))

    def block(start: int, stop: int) -> None:
        _rows(
            table, mass, natural, start, stop, derivative_order, value, score, hessian,
            np.empty((0, 0)),
        )  # fmt: skip

    blocked_rows(block, n)
    valid = np.isfinite(value)
    for channel in (score, hessian):
        if len(channel):
            valid &= np.isfinite(channel).all(axis=1)
    for channel in (value, score, hessian):
        channel[~valid[: len(channel)]] = 0.0
        channel.setflags(write=False)
    return value, score, hessian, readonly(valid, dtype=np.bool_)


def multinomial_natural_derivatives(
    counts: NDArray, odds: NDArray, weight: NDArray, order: int
) -> NDArray[np.float64]:
    """Return packed weighted natural log-likelihood derivatives of ``order`` 3 or 4.

    Evaluates ``(-1)**order * (order - 1)! * w * (m / T**order - 1_diag * y_j / o_j**order)``,
    rewriting own-class terms via ``1 - p_j`` to avoid cancellation near ``p_j = 1``.
    """
    others = odds.shape[1]
    packed = packed_tuples(others, order)
    scale = (-1.0) ** order * math.factorial(order - 1)
    rows, total = counts.sum(axis=1), 1.0 + odds.sum(axis=1)
    result = np.empty((len(odds), len(packed)))
    result[:] = (rows / total**order)[:, None]
    p = odds / total[:, None]
    got = counts[:, :others] * ((1.0 + odds @ (1.0 - np.eye(others))) / total[:, None])
    own = (rows[:, None] - counts[:, :others]) * p**order - got * sum(p**k for k in range(order))
    for column, key in enumerate(packed):
        if key[0] == key[-1]:
            result[:, column] = own[:, key[0]] / odds[:, key[0]] ** order
    return result * (scale * weight)[:, None]


def log_coefficient(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return each row's log multinomial coefficient (0 for single-label rows)."""
    return special.gammaln(counts.sum(axis=1) + 1.0) - special.gammaln(counts + 1.0).sum(axis=1)


def class_probabilities(odds: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``(n, K)`` class probabilities from ``(n, K - 1)`` odds, with the reference class last."""
    table = np.column_stack((odds, np.ones(len(odds))))
    return table / table.sum(axis=1, keepdims=True)


def _warmup_multinomial() -> None:
    """Compile the row kernel on one row."""
    evaluate_multinomial_rows(np.eye(2)[:1], np.ones((1, 1)), np.ones(1))


__all__ = [
    "class_probabilities",
    "evaluate_multinomial_rows",
    "log_coefficient",
    "multinomial_natural_derivatives",
]
