"""Array-level Dirichlet: the shares' preparation, the natural rows and the mean composition."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy import special

from superglm.distributional.kernels._common import (
    blocked_rows,
    readonly,
    validated_derivative_order,
    whole_rows,
)
from superglm.distributional.kernels._curvature_direction import packed_tuples
from superglm.distributional.kernels._dirichlet_numba import _rows

_U = 2.0**-53
# Part of the identifier a saved model holds.
NORMALIZATION_POLICY = "positive-shares/compensated-normalization-8gamma/v1"
_NO_ROWS = np.empty((0, 0))


def prepare_log_shares(response: NDArray) -> NDArray[np.float64]:
    """The logs of each row's shares, normalized to sum to one.

    The shares are positive and, of ``K`` components, sum to one within ``8 gamma_(K + 1)``, the
    rounding of ``K`` shares and their sum.
    """
    shares = np.asarray(response, dtype=np.float64)
    if shares.ndim != 2 or not len(shares) or shares.shape[1] < 2:
        raise ValueError("Dirichlet response must have shape (n, K), K >= 2")
    if not np.isfinite(shares).all() or np.any(shares <= 0):
        raise ValueError("Dirichlet shares must be finite and strictly positive")
    terms = shares.shape[1] + 1
    with np.errstate(over="ignore"):
        total = shares.sum(axis=1, keepdims=True)
    if np.any(np.abs(total - 1.0) > 8 * terms * _U / (1 - terms * _U)):
        raise ValueError("Dirichlet shares must sum to one within 8 gamma_(K+1)")
    return np.log(shares) - np.log(total)


@dataclass(frozen=True)
class DirichletRows:
    optimizing_log_likelihood: NDArray[np.float64]
    score: NDArray[np.float64] | None
    hessian_packed: NDArray[np.float64] | None
    valid: NDArray[np.bool_]


def evaluate_dirichlet_rows(
    log_shares: NDArray, theta: NDArray, multiplier: NDArray, *, derivative_order: int = 2
) -> DirichletRows:
    """Each row's weighted log density and natural derivatives, from ``prepare_log_shares``.

    A row with an entry past float64's range, overflowed or underflowed, is not ``valid`` and
    holds zeros.
    """
    order = validated_derivative_order(derivative_order)
    logs, alpha, mass = (np.asarray(v, dtype=np.float64) for v in (log_shares, theta, multiplier))
    if logs.ndim != 2 or alpha.shape != logs.shape or mass.shape != (len(logs),):
        raise ValueError("Dirichlet response, parameters and row multiplier must agree")
    if not np.isfinite(logs).all():
        raise ValueError("prepared log shares must be finite")
    if not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("row multiplier must be finite and positive")
    n, components = logs.shape
    value = np.empty(n)
    score = np.empty((n if order else 0, components))
    hessian = np.empty((n if order == 2 else 0, components * (components + 1) // 2))
    # One operand form, whatever the caller holds (read-only, strided): one compiled signature.
    rows, weight, parameters = (np.array(v, order="C") for v in (logs.T, mass, alpha.T))

    def block(start: int, stop: int) -> None:
        _rows(rows, weight, parameters, start, stop, order, value, score, hessian, _NO_ROWS)

    blocked_rows(block, n)
    value -= mass * logs.sum(axis=1)
    valid = np.isfinite(value)
    if order:
        valid &= whole_rows(np.isfinite(score))
    if order == 2:  # no entry of the Hessian is zero but by underflow
        valid &= whole_rows(np.isfinite(hessian) & (hessian != 0.0))
    if not valid.all():
        for channel in (value, score, hessian):
            channel[~valid[: len(channel)]] = 0.0
    for channel in (value, score, hessian, valid):
        channel.setflags(write=False)
    return DirichletRows(value, score if order else None, hessian if order == 2 else None, valid)


def dirichlet_natural_derivatives(
    theta: NDArray[np.float64], multiplier: NDArray[np.float64], order: int
) -> NDArray[np.float64]:
    """The rows' packed natural derivatives of ``order`` three or four, which read no response.

    ``psi^(order - 1)(sum a) - (all one component) psi^(order - 1)(a_j)``, times the weight.
    """
    packed = packed_tuples(theta.shape[1], order)
    result = np.empty((len(theta), len(packed)))
    result[:] = special.polygamma(order - 1, theta.sum(axis=1))[:, None]
    for column, key in enumerate(packed):
        if key[0] == key[-1]:
            result[:, column] -= special.polygamma(order - 1, theta[:, key[0]])
    return result * multiplier[:, None]


def normalized_mean(theta: NDArray[np.float64]) -> NDArray[np.float64]:
    """Each row's mean shares ``a_j / sum a``."""
    with np.errstate(over="ignore"):
        total = theta.sum(axis=1, keepdims=True)
    if not np.isfinite(total).all():
        raise ValueError("Dirichlet concentration sum is outside float64 range")
    mean = theta / total
    if np.any(mean <= 0):
        raise ValueError("Dirichlet positive mean share is outside float64 range")
    return readonly(mean)


def _warmup_dirichlet() -> None:
    """Compile the row kernel on one row."""
    logs = np.log(np.full((1, 2), 0.5))
    evaluate_dirichlet_rows(logs, np.ones((1, 2)), np.ones(1))


__all__ = [
    "NORMALIZATION_POLICY",
    "DirichletRows",
    "dirichlet_natural_derivatives",
    "evaluate_dirichlet_rows",
    "normalized_mean",
    "prepare_log_shares",
]
