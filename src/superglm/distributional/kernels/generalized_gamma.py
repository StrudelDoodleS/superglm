"""Primitive row numerics for the Prentice (1974) generalized gamma.

Location form ``(mu, sigma, Q)`` with ``log Y = mu + sigma W``,
``W = log(Q^2 G)/Q``, ``G ~ Gamma(Q^-2, 1)``; ``Q = 0`` is the log-normal,
``Q = 1`` the Weibull, ``Q = sigma`` the gamma. The mean form replaces ``mu``
by ``m = E[Y] = exp(mu) C(sigma, Q)``. The log density is written without
catastrophic cancellation as ``-log sigma - S(k) - w^2 R2(Q w)``, ``S`` the
Stirling remainder of ``lgamma`` at ``k = Q^-2`` and
``R2(u) = (expm1(u) - u)/u^2``. Imports only numpy, scipy, the standard
library and sibling primitive helpers.
"""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.linalg
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, special

import superglm.distributional.kernels._generalized_gamma_numba as _compiled
from superglm._roundoff import EPS as _EPS
from superglm.distributional.kernels._common import (
    UnrepresentableLawError,
    one_plus_product,
    pooled_rows,
    readonly,
    readonly_bool,
    stacked_direction,
    validated_derivative_order,
    whole_rows,
)
from superglm.distributional.kernels._generalized_gamma_numba import (
    _BERNOULLI,
    _HALF_LOG_TWO_PI,
    _M3_A_COEFFICIENTS,
    _M3_B_COEFFICIENTS,
    _M3_SERIES_RADIUS,
    _STIRLING_SWITCH,
    _U_SERIES_RADIUS,
    _U_SERIES_TERMS,
    _V_SERIES_RADIUS,
    _V_SERIES_TERMS,
    _ZERO_SHAPE,
)
from superglm.distributional.kernels._gg_log_tail import gg_log_tail_jets
from superglm.distributional.kernels._gg_uniform_tail import Q_MAX as _UNIFORM_SHAPE
from superglm.distributional.kernels._gg_uniform_tail import W_MAX as _UNIFORM_REACH
from superglm.distributional.kernels.gamma import (
    _LOG_TINY,
    gamma_shape_plus_one_log_increment,
    small_gamma_log_inverse,
)
from superglm.distributional.kernels.log_normal import log_normal_tail_log_factors

Parametrisation = Literal["mean", "location"]
_Evaluator = Callable[[NDArray[np.float64]], NDArray[np.float64]]

_FLOAT = np.float64
# Gamma shape above which a CDF or quantile reads the log tail (Temme's uniform
# expansion, whose cost and accuracy do not depend on the shape).  Below it they
# read SciPy's incomplete gamma, whose power series stops at 2000 terms: from
# shape 6e4 on that is short of the tail beyond 4.5 standard deviations below
# the mean.
LARGE_GAMMA_SHAPE = 1.0e4
_QUANTILE_NEWTON_STEPS = 40
_QUANTILE_NEWTON_STEP_RTOL = 2.0**-40
_TAIL_INVERSE_RTOL = 64.0 * math.sqrt(_EPS)
_SHIFT_INCREMENT_RTOL = 16.0 * _EPS
# The quantile table: |z| and |Q| below these, a polynomial a panel, its nodes each way.
_TABLE_Z, _TABLE_Q = 8.0, 2.0
_PANELS_PER_Z, _PANELS_PER_Q = _compiled.PANELS_PER_Z, _compiled.PANELS_PER_Q
_PANEL_NODES = _compiled.PANEL_NODES


class GeneralizedGammaDomainError(ValueError):
    """Raised when a generalized gamma row is outside the numerical domain."""


class GeneralizedGammaRangeError(GeneralizedGammaDomainError, UnrepresentableLawError):
    """Raised when a generalized gamma value lies past float64's range, as a quantile beyond the
    largest float does."""


class GeneralizedGammaMeanDomainError(GeneralizedGammaDomainError, UnrepresentableLawError):
    """Raised when mean-form parameters leave their joint domain: on some row each parameter
    lies in its own support but the mean does not exist (``Q < 0`` and ``sigma |Q| >= 1``)."""


def _vector(values: object, *, name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=_FLOAT)
    if array.ndim != 1 or array.size == 0:
        raise GeneralizedGammaDomainError(f"{name} must be a non-empty one-dimensional vector")
    if not np.all(np.isfinite(array)):
        raise GeneralizedGammaDomainError(f"{name} must be finite")
    return array


def _positive_vector(values: object, *, name: str) -> NDArray[np.float64]:
    array = _vector(values, name=name)
    if np.any(array <= 0.0):
        raise GeneralizedGammaDomainError(f"{name} must be strictly positive")
    return array


# ---------------------------------------------------------------- Stirling remainders


def _split(x: NDArray[np.float64], switch: float) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    big = x >= switch
    return big, ~big


def stirling_remainder(x: NDArray) -> NDArray[np.float64]:
    """``lgamma(x) - (x - 1/2) log x + x - log(2 pi)/2``; series for ``x >= 8``."""
    x = np.asarray(x, dtype=_FLOAT)
    out = np.empty_like(x)
    big, small = _split(x, _STIRLING_SWITCH)
    if np.any(big):
        xb = x[big]
        inv2 = 1.0 / (xb * xb)
        acc = np.zeros_like(xb)
        power = 1.0 / xb
        for coefficient in _BERNOULLI:
            acc = acc + coefficient * power
            power = power * inv2
        out[big] = acc
    if np.any(small):
        xs = x[small]
        out[small] = special.gammaln(xs) - (xs - 0.5) * np.log(xs) + xs - _HALF_LOG_TWO_PI
    return out


def stirling_remainder_d1(x: NDArray) -> NDArray[np.float64]:
    """``digamma(x) - log x + 1/(2x)``; series for ``x >= 8``."""
    x = np.asarray(x, dtype=_FLOAT)
    out = np.empty_like(x)
    big, small = _split(x, _STIRLING_SWITCH)
    if np.any(big):
        xb = x[big]
        inv2 = 1.0 / (xb * xb)
        acc = np.zeros_like(xb)
        power = inv2
        for j, coefficient in enumerate(_BERNOULLI):
            acc = acc - (2 * j + 1) * coefficient * power
            power = power * inv2
        out[big] = acc
    if np.any(small):
        xs = x[small]
        out[small] = special.digamma(xs) - np.log(xs) + 0.5 / xs
    return out


def _stirling_d2_series(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """The Bernoulli series for ``trigamma(x) - 1/x - 1/(2x^2)``, valid for ``x >= 8``."""
    inv = 1.0 / x
    inv2 = inv * inv
    acc = np.zeros_like(x)
    power = inv2 * inv
    for j, coefficient in enumerate(_BERNOULLI):
        acc = acc + (2 * j + 1) * (2 * j + 2) * coefficient * power
        power = power * inv2
    return acc


def stirling_remainder_d2(x: NDArray) -> NDArray[np.float64]:
    """``trigamma(x) - 1/x - 1/(2x^2)``; series for ``x >= 8``.

    Below the switch the recurrence ``S''(x) = S''(x + 1) + 1 / (2 x^2 (x + 1)^2)``
    walks onto the series with positive terms only, so nothing cancels.
    """
    x = np.asarray(x, dtype=_FLOAT)
    out = np.empty_like(x)
    big, small = _split(x, _STIRLING_SWITCH)
    if np.any(big):
        out[big] = _stirling_d2_series(x[big])
    if np.any(small):
        xs = x[small]
        steps = np.zeros_like(xs)
        for j in range(int(_STIRLING_SWITCH)):
            lower, upper = xs + j, xs + j + 1.0
            steps = steps + 0.5 / (lower * lower * upper * upper)
        out[small] = _stirling_d2_series(xs + _STIRLING_SWITCH) + steps
    return out


def _stirling_triplet(
    k: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``(S(k), S'(k), S''(k))``, evaluated once when every row shares one ``k``."""
    if k.size > 1 and k.min() == k.max():
        head = k[:1]
        return (
            np.full_like(k, stirling_remainder(head)[0]),
            np.full_like(k, stirling_remainder_d1(head)[0]),
            np.full_like(k, stirling_remainder_d2(head)[0]),
        )
    return stirling_remainder(k), stirling_remainder_d1(k), stirling_remainder_d2(k)


# ---------------------------------------------------------------- series functions


def _horner(arg: NDArray[np.float64], coefficients: tuple[float, ...]) -> NDArray[np.float64]:
    """``sum_j c_j arg^j`` by Horner's rule, highest coefficient first."""
    acc = np.full_like(arg, coefficients[-1])
    for coefficient in coefficients[-2::-1]:
        acc = acc * arg + coefficient
    return acc


def _series(coefficient: Callable[[int], float], terms: int) -> _Evaluator:
    """The power series ``sum_j c_j arg^j`` truncated after ``terms`` terms."""
    coefficients = tuple(coefficient(j) for j in range(terms))
    return lambda arg: _horner(arg, coefficients)


def _piecewise(
    arg: NDArray,
    radius: float,
    inner_evaluator: _Evaluator,
    direct: _Evaluator,
) -> NDArray[np.float64]:
    """``inner_evaluator`` inside ``|arg| < radius``, ``direct`` outside."""
    arg = np.asarray(arg, dtype=_FLOAT)
    inner = np.abs(arg) < radius
    if inner.all():
        return inner_evaluator(arg)
    if not inner.any():
        return direct(arg)
    out = np.empty_like(arg)
    out[inner] = inner_evaluator(arg[inner])
    outer = ~inner
    out[outer] = direct(arg[outer])
    return out


def series_r2(u: NDArray) -> NDArray[np.float64]:
    """``(expm1(u) - u)/u^2``, ``1/2`` at zero."""
    return _piecewise(
        u,
        _U_SERIES_RADIUS,
        _series(lambda j: 1.0 / math.factorial(j + 2), _U_SERIES_TERMS),
        lambda a: (np.expm1(a) - a) / (a * a),
    )


def series_e1(u: NDArray) -> NDArray[np.float64]:
    """``expm1(u)/u``, ``1`` at zero."""
    return _piecewise(
        u,
        _U_SERIES_RADIUS,
        _series(lambda j: 1.0 / math.factorial(j + 1), _U_SERIES_TERMS),
        lambda a: np.expm1(a) / a,
    )


def series_u2(u: NDArray) -> NDArray[np.float64]:
    """``(u e^u - expm1(u))/u^2``, ``1/2`` at zero."""
    return _piecewise(
        u,
        _U_SERIES_RADIUS,
        _series(lambda j: (j + 1) / math.factorial(j + 2), _U_SERIES_TERMS),
        lambda a: (a * np.exp(a) - np.expm1(a)) / (a * a),
    )


def series_t3(u: NDArray) -> NDArray[np.float64]:
    """``(2(expm1(u) - u) - u expm1(u))/u^3``, ``-1/6`` at zero."""

    def direct(a: NDArray[np.float64]) -> NDArray[np.float64]:
        e = np.expm1(a)
        return (2.0 * (e - a) - a * e) / (a * a * a)

    return _piecewise(
        u,
        _U_SERIES_RADIUS,
        _series(lambda j: -(j + 1) / math.factorial(j + 3), _U_SERIES_TERMS),
        direct,
    )


def series_t3_d1(u: NDArray) -> NDArray[np.float64]:
    """Derivative of ``series_t3``, ``-1/12`` at zero."""

    def direct(a: NDArray[np.float64]) -> NDArray[np.float64]:
        e = np.expm1(a)
        return (4.0 * a * e - a * a * np.exp(a) - 6.0 * e + 6.0 * a) / (a * a * a * a)

    return _piecewise(
        u,
        _U_SERIES_RADIUS,
        _series(lambda j: -(j + 1) * (j + 2) / math.factorial(j + 4), _U_SERIES_TERMS),
        direct,
    )


def series_l1(v: NDArray) -> NDArray[np.float64]:
    """``log1p(v)/v``, ``1`` at zero."""
    return _piecewise(
        v,
        _V_SERIES_RADIUS,
        _series(lambda j: (-1.0) ** j / (j + 1), _V_SERIES_TERMS),
        lambda a: np.log1p(a) / a,
    )


def series_l1_d1(v: NDArray) -> NDArray[np.float64]:
    """Derivative of ``series_l1``, ``-1/2`` at zero."""
    return _piecewise(
        v,
        _V_SERIES_RADIUS,
        _series(lambda j: (-1.0) ** (j + 1) * (j + 1) / (j + 2), _V_SERIES_TERMS),
        lambda a: (a / (1.0 + a) - np.log1p(a)) / (a * a),
    )


def series_l2(v: NDArray) -> NDArray[np.float64]:
    """``(log1p(v) - v)/v^2``, ``-1/2`` at zero."""
    return _piecewise(
        v,
        _V_SERIES_RADIUS,
        _series(lambda j: (-1.0) ** (j + 1) / (j + 2), _V_SERIES_TERMS),
        lambda a: (np.log1p(a) - a) / (a * a),
    )


def _m3_series(v: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(M3, M3')`` for ``|v| < 0.8`` from the ``atanh`` form of ``log1p``.

    With ``t = v/(2 + v)``, ``M3 = -(1 - t)^2 A(t)/4``,
    ``A(t) = sum_j t^(2j)/(2j + 3)``, and ``M3' = (1 - t)^3 A/4 - (1 - t)^4 A'/8``;
    48 terms reach float64 for ``t^2 <= 0.45``, where the direct formulas lose
    ``u/v^3`` and ``u/v^4``.
    """
    t = v / (2.0 + v)
    t2 = t * t
    a = _horner(t2, _M3_A_COEFFICIENTS)
    b = _horner(t2, _M3_B_COEFFICIENTS)  # A'(t) / t
    one = 1.0 - t
    one2 = one * one
    m3 = -0.25 * one2 * a
    m3_d1 = 0.25 * one2 * one * a - 0.125 * one2 * one2 * t * b
    return m3, m3_d1


def series_m3(v: NDArray) -> NDArray[np.float64]:
    """``(v - (1 + v/2) log1p(v))/v^3``, ``-1/12`` at zero."""
    return _piecewise(
        v,
        _M3_SERIES_RADIUS,
        lambda a: _m3_series(a)[0],
        lambda a: (a - (1.0 + 0.5 * a) * np.log1p(a)) / (a * a * a),
    )


def series_m3_d1(v: NDArray) -> NDArray[np.float64]:
    """Derivative of ``series_m3``, ``1/12`` at zero.

    Beyond the series radius it is ``(L1'(v)/2 - 3 M3(v))/v``: the derivative
    of the numerator is exactly ``v^2 L1'(v)/2``, which keeps the rounding at
    ``eps/v`` instead of the ``eps/v^4`` of the expanded quotient rule.
    """
    return _piecewise(
        v,
        _M3_SERIES_RADIUS,
        lambda a: _m3_series(a)[1],
        lambda a: (0.5 * series_l1_d1(a) - 3.0 * series_m3(a)) / a,
    )


# ---------------------------------------------------------------- location form


@dataclass(frozen=True)
class GeneralizedGammaKernelEvaluation:
    """Immutable row evaluation with read-only outputs."""

    optimizing_log_likelihood: NDArray[np.float64]
    score: NDArray[np.float64] | None
    hessian_packed: NDArray[np.float64] | None
    valid: NDArray[np.bool_]

    def __post_init__(self) -> None:
        n_rows = len(self.optimizing_log_likelihood)
        object.__setattr__(
            self,
            "optimizing_log_likelihood",
            readonly(self.optimizing_log_likelihood, shape=(n_rows,)),
        )
        object.__setattr__(self, "valid", readonly_bool(self.valid, shape=(n_rows,)))
        for name, width in (("score", 3), ("hessian_packed", 6)):
            values = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, readonly(values, shape=(n_rows, width)))


def _shape_terms(
    shape: NDArray[np.float64],
    stirling: tuple[NDArray[np.float64], ...] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(S(k), k^2 S'(k), k^3 S''(k))``, including ``Q = 0``.

    For small finite Q, S(Q^-2) = Q^2/12 + R, |R| <= |Q|^6/360
    (DLMF 5.11.1 and 5.11(ii)). Binet's integral (DLMF 5.9.10) bounds
    the scaled derivative corrections by Q^4/120 and Q^4/30, below
    float64 rounding at this switch.
    Forming the scaled combinations directly also avoids an overflowing k
    or an underflowing S' when their product remains finite.
    """
    small = np.abs(shape) < _ZERO_SHAPE
    safe = np.where(small, 1.0, shape)
    k = 1.0 / (safe * safe)
    s0_all, s1_all, s2_all = _stirling_triplet(k) if stirling is None else stirling
    s0 = s0_all.copy()
    s0[small] = shape[small] * shape[small] / 12.0
    k2s1 = np.where(small, -1.0 / 12.0, k * k * s1_all)
    k3s2 = np.where(small, 1.0 / 6.0, k * k * k * s2_all)
    return s0, k2s1, k3s2


def _stirling_d1_d2(k: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return stirling_remainder_d1(k), stirling_remainder_d2(k)


def _finite_or_raise(name: str, values: NDArray | None) -> None:
    if values is not None and not np.all(np.isfinite(values)):
        raise GeneralizedGammaRangeError(f"generalized gamma {name} is not representable")


_DEDUPE_MIN_ROWS = 1024


def _gathered(value, inverse: NDArray[np.int64]):
    if isinstance(value, tuple):
        return tuple(_gathered(item, inverse) for item in value)
    return readonly(value[inverse])


def _on_distinct(compute, key: NDArray[np.float64], other: NDArray[np.float64] | None = None):
    """``compute`` of ``key`` (and ``other``) at each distinct row, gathered back onto every row.

    A book has few distinct scales and, with a constant shape, one shape, while the loading and
    the shape terms are functions of those alone. An elementwise ``compute`` gives a row the
    same bits wherever it sits, so this is the per-row evaluation. More than a quarter of the
    rows distinct, or fewer than ``_DEDUPE_MIN_ROWS``, takes the per-row call.
    """
    keys = (key,) if other is None else (key, other)
    arrays = [np.require(column, dtype=_FLOAT, requirements=("C", "A", "W")) for column in keys]
    n = len(arrays[0])
    if n >= _DEDUPE_MIN_ROWS:
        count, rows, inverse = _compiled.distinct_pairs(arrays[0], arrays[-1], n // 4)
        if count <= n // 4:
            return _gathered(compute(*(array[rows] for array in arrays)), inverse)
    return compute(*arrays)


def location_rows(
    response: NDArray,
    mu: NDArray,
    sigma: NDArray,
    shape: NDArray,
    multiplier: NDArray,
    *,
    derivative_order: int,
) -> GeneralizedGammaKernelEvaluation:
    """Prentice log density, score and packed Hessian in ``(mu, sigma, Q)`` per row.

    Every quantity is multiplied by ``multiplier`` (the frequency weight; ones
    under unit prior weights).  The carrier ``-log y - log(2 pi)/2`` is left to
    the caller.
    """
    y = _positive_vector(response, name="response")
    mu_values = _vector(mu, name="mu")
    sigma_values = _positive_vector(sigma, name="sigma")
    q = _vector(shape, name="shape")
    m = _positive_vector(multiplier, name="multiplier")
    if any(values.shape != y.shape for values in (mu_values, sigma_values, q, m)):
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    order = validated_derivative_order(derivative_order)
    return _compiled_rows(y, mu_values, sigma_values, q, m, mean_form=False, order=order)


def _compiled_rows(
    y: NDArray[np.float64],
    first: NDArray[np.float64],
    sigma: NDArray[np.float64],
    q: NDArray[np.float64],
    multiplier: NDArray[np.float64],
    *,
    mean_form: bool,
    order: int,
) -> GeneralizedGammaKernelEvaluation:
    """Validated rows through the compiled kernel, on the pool above ``PARALLEL_MIN_ROWS``."""
    inputs = tuple(
        np.require(values, dtype=_FLOAT, requirements=("C", "A", "W"))
        for values in (y, first, sigma, q, multiplier)
    )
    n = len(y)
    optimizing = np.zeros(n, dtype=_FLOAT)
    score = np.zeros((n if order >= 1 else 0, 3), dtype=_FLOAT)
    hessian = np.zeros((n if order == 2 else 0, 6), dtype=_FLOAT)
    third = np.zeros((0, 10), dtype=_FLOAT)
    valid = np.zeros(n, dtype=np.bool_)
    status, _ = pooled_rows(
        lambda start, stop: _compiled._evaluate_rows(
            *inputs, mean_form, order, start, stop, optimizing, score, hessian, third, valid
        ),
        n,
    )
    if status != _compiled.KERNEL_OK:
        raise GeneralizedGammaDomainError("generalized gamma mean loading is not representable")
    return GeneralizedGammaKernelEvaluation(
        optimizing, score if order >= 1 else None, hessian if order == 2 else None, valid
    )


def _warmup_generalized_gamma() -> None:
    """Compile the row kernels on no rows; every helper they call compiles with them."""
    values = np.zeros(0, dtype=_FLOAT)
    _compiled._evaluate_rows(
        values, values, values, values, values, True, 3, 0, 0, values,
        np.zeros((0, 3), dtype=_FLOAT), np.zeros((0, 6), dtype=_FLOAT),
        np.zeros((0, 10), dtype=_FLOAT), np.zeros(0, dtype=np.bool_),
    )  # fmt: skip
    _compiled.distinct_pairs(values, values, 0)
    _compiled.log_mean_loading_rows(values, values)
    _compiled.tabulated_rows(values, values, np.zeros((0, 0, 0, 0)), 0, 0.0)
    _compiled.mean_direction_rows(
        values, values, np.zeros((0, 6)), np.zeros((0, 9)), np.zeros((1, 0, 3)),
        np.zeros((1, 0, 6)), 0, 0, np.zeros((1, 0, 6)),
    )  # fmt: skip


def _location_rows(
    response: NDArray,
    mu: NDArray,
    sigma: NDArray,
    shape: NDArray,
    multiplier: NDArray,
    *,
    derivative_order: int,
    stirling: tuple[NDArray[np.float64], ...] | None = None,
) -> GeneralizedGammaKernelEvaluation:
    y = _positive_vector(response, name="response")
    mu_values = _vector(mu, name="mu")
    sigma_values = _positive_vector(sigma, name="sigma")
    q = _vector(shape, name="shape")
    m = _positive_vector(multiplier, name="multiplier")
    if any(values.shape != y.shape for values in (mu_values, sigma_values, q, m)):
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    order = validated_derivative_order(derivative_order)

    w = (np.log(y) - mu_values) / sigma_values
    # Q alone does not bound the finite-shape correction: a large w can
    # keep Q*w appreciable. The existing series retain this product and
    # take their exact continuous limits only when the product is zero.
    u = q * w
    s0, k2s1, k3s2 = _shape_terms(q, stirling)
    score = None
    hessian = None
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.exp(u)
        optimizing = m * (-np.log(sigma_values) - s0 - w * w * series_r2(u))
        if order >= 1:
            e1 = series_e1(u)
            t3 = series_t3(u)
            score = np.empty((len(y), 3), dtype=_FLOAT)
            score[:, 0] = m * w * e1 / sigma_values
            score[:, 1] = m * (w * w * e1 - 1.0) / sigma_values
            score[:, 2] = m * (2.0 * q * k2s1 + w**3 * t3)
            if order == 2:
                u2 = series_u2(u)
                t3d = series_t3_d1(u)
                s2 = sigma_values * sigma_values
                hessian = np.empty((len(y), 6), dtype=_FLOAT)
                hessian[:, 0] = m * (-e / s2)
                hessian[:, 1] = m * (-w * (e + e1) / s2)
                hessian[:, 2] = m * (w * w * u2 / sigma_values)
                hessian[:, 3] = m * ((1.0 - 2.0 * w * w * e1 - w * w * e) / s2)
                hessian[:, 4] = m * (w**3 * u2 / sigma_values)
                hessian[:, 5] = m * (-4.0 * k3s2 - 6.0 * k2s1 + w**4 * t3d)
    return _placeholders_where_invalid(optimizing, score, hessian, np.isfinite(e))


def series_v2(u: NDArray) -> NDArray[np.float64]:
    """Derivative of ``series_u2``: ``(e^u - 2 U2(u))/u``, ``1/3`` at zero."""
    return _piecewise(
        u,
        _U_SERIES_RADIUS,
        _series(lambda j: (j + 1) * (j + 2) / math.factorial(j + 3), _U_SERIES_TERMS),
        lambda a: (np.exp(a) - 2.0 * series_u2(a)) / a,
    )


def series_t3_d2(u: NDArray) -> NDArray[np.float64]:
    """Second derivative of ``series_t3``, ``-1/20`` at zero.

    Directly ``(2u e^u - u^2 e^u - 2 expm1(u))/u^4 - 4 T3'(u)/u``, the
    quotient rule on ``T3'`` with its numerator's derivative formed exactly.
    """

    def direct(a: NDArray[np.float64]) -> NDArray[np.float64]:
        e = np.exp(a)
        numerator = 2.0 * a * e - a * a * e - 2.0 * np.expm1(a)
        return numerator / (a * a * a * a) - 4.0 * series_t3_d1(a) / a

    return _piecewise(
        u,
        _U_SERIES_RADIUS,
        _series(lambda j: -(j + 1) * (j + 2) * (j + 3) / math.factorial(j + 5), _U_SERIES_TERMS),
        direct,
    )


_STIRLING_D3_SWITCH = 16.0
_SHAPE_SERIES_K = 30.0


def _stirling_d3_series(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """The Bernoulli series ``-sum_j c_j (2j+1)(2j+2)(2j+3) x^-(2j+4)`` of the third derivative."""
    inv2 = 1.0 / (x * x)
    acc = np.zeros_like(x)
    power = inv2 * inv2
    for j, coefficient in enumerate(_BERNOULLI):
        acc = acc - (2 * j + 1) * (2 * j + 2) * (2 * j + 3) * coefficient * power
        power = power * inv2
    return acc


def stirling_remainder_d3(x: NDArray) -> NDArray[np.float64]:
    """Third derivative of the Stirling remainder, ``psi''(x) + 1/x^2 + 1/x^3``.

    Below ``x = 16`` the recurrence ``S3(x) = S3(x + 1) - (2x + 1)/(x^3 (x + 1)^3)``
    (the derivative of the second derivative's) walks onto the series with
    terms of one sign; at 16 the ten-term series' next term is below ``1e-19``
    of its leading one.
    """
    x = np.asarray(x, dtype=_FLOAT)
    out = np.empty_like(x)
    big = x >= _STIRLING_D3_SWITCH
    if np.any(big):
        out[big] = _stirling_d3_series(x[big])
    small = ~big
    if np.any(small):
        xs = x[small]
        steps = np.zeros_like(xs)
        for j in range(int(_STIRLING_D3_SWITCH)):
            lower, upper = xs + j, xs + j + 1.0
            steps = steps - (2.0 * lower + 1.0) / (lower**3 * upper**3)
        out[small] = _stirling_d3_series(xs + _STIRLING_D3_SWITCH) + steps
    return out


def shape_term_d1(shape: NDArray) -> NDArray[np.float64]:
    """Derivative in ``Q`` of the Hessian's shape term ``f(Q) = -4 k^3 S2(k) - 6 k^2 S1(k)``.

    Here ``k = Q^-2`` and ``S1, S2, S3`` are the Stirling remainder's
    derivatives.  In the Bernoulli series ``f = -2 sum_j c_j (2j+1)(4j+1) Q^(4j)``
    the leading ``O(1/k)`` terms of ``18 k^2 S2 + 4 k^3 S3 + 12 k S1`` cancel
    exactly, so for ``k >= 30`` the derivative is the series
    ``-2 sum_{j >= 1} c_j (2j+1)(4j+1)(4j) Q^(4j - 1)``; below, the
    cancellation is at most a factor ``k^2 < 900`` and
    ``2 (18 k^2 S2 + 4 k^3 S3 + 12 k S1)/Q^3`` is formed directly.
    """
    q = np.asarray(shape, dtype=_FLOAT)
    out = np.empty_like(q)
    series = q * q <= 1.0 / _SHAPE_SERIES_K
    if np.any(series):
        qs = q[series]
        q4 = qs**4
        acc = np.zeros_like(qs)
        power = qs**3
        for j, coefficient in enumerate(_BERNOULLI[1:], start=1):
            acc = acc - 2.0 * coefficient * (2 * j + 1) * (4 * j + 1) * (4 * j) * power
            power = power * q4
        out[series] = acc
    direct = ~series
    if np.any(direct):
        qd = q[direct]
        k = 1.0 / (qd * qd)
        out[direct] = (
            2.0
            * (
                18.0 * k * k * stirling_remainder_d2(k)
                + 4.0 * k**3 * stirling_remainder_d3(k)
                + 12.0 * k * stirling_remainder_d1(k)
            )
            / qd**3
        )
    return out


def _natural_direction(direction: NDArray, n_rows: int) -> NDArray[np.float64]:
    return stacked_direction(
        direction,
        n_rows,
        3,
        GeneralizedGammaDomainError,
        "natural direction must be a finite n-by-3 array",
    )


def location_hessian_direction(
    response: NDArray,
    mu: NDArray,
    sigma: NDArray,
    shape: NDArray,
    direction: NDArray,
    multiplier: NDArray,
) -> NDArray[np.float64]:
    """Packed derivative of the ``(mu, sigma, Q)`` Hessian along a natural direction ``v``.

    With ``w = (log y - mu)/sigma``, ``u = Q w``, ``e = e^u``, ``e1 = expm1(u)/u``,
    ``U2 = e1'``, ``V2 = U2'``, ``T4`` the second derivative of the score's
    ``T3`` and ``s = sigma``, the ten third derivatives are

    * ``T_mmm = Q e/s^3``, ``T_mms = e (u + 2)/s^3``, ``T_mmQ = -w e/s^2``,
    * ``T_mss = w (4e + 2 e1 + u e)/s^3``, ``T_msQ = -w^2 (e + U2)/s^2``,
    * ``T_mQQ = w^3 V2/s``, ``T_sss = (6 w^2 e1 + 6 w^2 e + w^2 u e - 2)/s^3``,
    * ``T_ssQ = -w^3 (2 U2 + e)/s^2``, ``T_sQQ = w^4 V2/s``,
    * ``T_QQQ = f'(Q) + w^5 T4(u)`` with ``f`` the Hessian's shape term.

    Rows whose ``e^u`` overflows are invalid in the Hessian and return zero.
    A stacked direction ``(m, n, 3)`` gives ``(m, n, 6)`` on one evaluation
    of the ten third derivatives.
    """
    y = _positive_vector(response, name="response")
    mu_values = _vector(mu, name="mu")
    sigma_values = _positive_vector(sigma, name="sigma")
    q = _vector(shape, name="shape")
    m = _positive_vector(multiplier, name="multiplier")
    if any(values.shape != y.shape for values in (mu_values, sigma_values, q, m)):
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    nu = _natural_direction(direction, len(y))
    w = (np.log(y) - mu_values) / sigma_values
    u = q * w
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.exp(u)
        e1 = series_e1(u)
        u2 = series_u2(u)
        v2 = series_v2(u)
        t4 = series_t3_d2(u)
        s1, s2, s3 = sigma_values, sigma_values**2, sigma_values**3
        w2 = w * w
        t_mmm = q * e / s3
        t_mms = e * (u + 2.0) / s3
        t_mmq = -w * e / s2
        t_mss = w * (4.0 * e + 2.0 * e1 + u * e) / s3
        t_msq = -w2 * (e + u2) / s2
        t_mqq = w2 * w * v2 / s1
        t_sss = (6.0 * w2 * e1 + 6.0 * w2 * e + w2 * u * e - 2.0) / s3
        t_ssq = -w2 * w * (2.0 * u2 + e) / s2
        t_sqq = w2 * w2 * v2 / s1
        t_qqq = _on_distinct(shape_term_d1, q) + w2 * w2 * w * t4
        vm, vs, vq = nu[..., 0], nu[..., 1], nu[..., 2]
        result = np.empty((*nu.shape[:-1], 6), dtype=_FLOAT)
        result[..., 0] = t_mmm * vm + t_mms * vs + t_mmq * vq
        result[..., 1] = t_mms * vm + t_mss * vs + t_msq * vq
        result[..., 2] = t_mmq * vm + t_msq * vs + t_mqq * vq
        result[..., 3] = t_mss * vm + t_sss * vs + t_ssq * vq
        result[..., 4] = t_msq * vm + t_ssq * vs + t_sqq * vq
        result[..., 5] = t_mqq * vm + t_sqq * vs + t_qqq * vq
        result *= m[:, None]
    # Only the rows the Hessian flags invalid (``e^u`` overflows) publish zero;
    # a valid row that overflows stays non-finite so the caller refuses it.
    result[..., ~np.isfinite(e), :] = 0.0
    return result


def _placeholders_where_invalid(
    optimizing: NDArray[np.float64],
    score: NDArray[np.float64] | None,
    hessian: NDArray[np.float64] | None,
    valid: NDArray[np.bool_],
) -> GeneralizedGammaKernelEvaluation:
    """Zero every channel of a row whose evaluation left float64; flag it invalid.

    A row where ``exp(Q w)`` overflows has a log density below ``-1e308``: the
    step is infeasible, which the solver learns from ``valid`` and answers by
    shortening the step, whereas an exception would abort the fit.
    """
    valid = valid & np.isfinite(optimizing)
    for values in (score, hessian):
        if values is not None:
            valid &= whole_rows(np.isfinite(values))
    if not np.all(valid):
        invalid = ~valid
        optimizing = np.where(invalid, 0.0, optimizing)
        if score is not None:
            score[invalid] = 0.0
        if hessian is not None:
            hessian[invalid] = 0.0
    return GeneralizedGammaKernelEvaluation(optimizing, score, hessian, valid)


def location_expected_information(
    sigma: NDArray,
    shape: NDArray,
    multiplier: NDArray,
) -> NDArray[np.float64]:
    """Packed ``-E[Hessian]`` in ``(mu, sigma, Q)`` per row (channel order as the Hessian).

    Every entry is a Gamma moment of ``gamma = k e^(Q w)`` and ``log gamma``.  The
    ``I_sQ`` and ``I_QQ`` channels are written in the Stirling remainders
    ``S'(k)`` and ``S''(k)`` rather than in ``psi`` and ``psi'`` directly, because
    the textbook forms cancel their leading orders as ``Q -> 0``; below
    ``_ZERO_SHAPE`` all three ``O(Q)`` channels take their small-``Q``
    expansions, whose truncation error there is below float64 rounding.
    """
    sigma_values = _positive_vector(sigma, name="sigma")
    q = _vector(shape, name="shape")
    m = _positive_vector(multiplier, name="multiplier")
    if any(values.shape != q.shape for values in (sigma_values, m)):
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    zero = np.abs(q) < _ZERO_SHAPE
    safe = np.where(zero, 1.0, q)
    k = 1.0 / (safe * safe)
    s1_all, s2_all = _on_distinct(_stirling_d1_d2, k)
    s1 = np.where(zero, 0.0, s1_all)
    s2 = np.where(zero, 0.0, s2_all)
    q2 = safe * safe
    a = s1 + q2 / 2.0  # psi(k + 1) - log k
    # psi'(k + 1) + a^2 - Q^2 with its O(Q^2) terms cancelled analytically, using
    # psi'(k + 1) = S''(k) + Q^2 - Q^4/2 and a = S'(k) + Q^2/2: the direct form
    # cancels to -Q^4/4 + O(Q^6) from O(Q^2) terms.
    cross = s2 + s1 * s1 + s1 * q2 - 0.25 * q2 * q2
    sig2 = sigma_values * sigma_values
    information = np.empty((len(q), 6), dtype=_FLOAT)
    information[:, 0] = 1.0 / sig2
    information[:, 1] = np.where(zero, q / (2.0 * sig2), a / (safe * sig2))
    information[:, 2] = np.where(zero, -1.0 / (2.0 * sigma_values), -a / (q2 * sigma_values))
    information[:, 3] = np.where(zero, 2.0 / sig2, (2.0 + cross / q2) / sig2)
    information[:, 4] = np.where(
        zero, q / (4.0 * sigma_values), -cross / (q2 * safe * sigma_values)
    )
    # 4k^3 S'' + k^2 S'' + k^2 S'^2 + k S' - 1/4: the same identity, with the 4k^2
    # and k terms of the textbook form cancelled by hand.  Series below the switch:
    # 5/12 + Q^2/12 + O(Q^4), whose next term is 1.3e-33 at |Q| = 1e-8.
    information[:, 5] = np.where(
        zero,
        5.0 / 12.0 + q * q / 12.0,
        4.0 * k**3 * s2 + k * k * s2 + k * k * s1 * s1 + k * s1 - 0.25,
    )
    information = information * m[:, None]
    _finite_or_raise("expected information", information)
    return readonly(information)


# ---------------------------------------------------------------- mean form


def mean_exists(sigma: NDArray, shape: NDArray) -> NDArray[np.bool_]:
    """``E[Y]`` is finite iff ``Q > 0`` or ``sigma |Q| < 1`` (``Q = 0`` counts)."""
    sigma_values, q = np.broadcast_arrays(
        np.asarray(sigma, dtype=_FLOAT), np.asarray(shape, dtype=_FLOAT)
    )
    exists = np.array(q >= 0.0, copy=True)
    negative = ~exists
    if np.any(negative):
        with np.errstate(over="ignore"):
            exists[negative] = sigma_values[negative] * -q[negative] < 1.0
    return exists


def log_mean_loading(sigma: NDArray, shape: NDArray) -> tuple[NDArray[np.float64], ...]:
    """``log C`` and its five derivatives in ``(sigma, Q)``; caller guarantees ``mean_exists``.

    ``C(sigma, Q) = (Q^2)^(sigma/Q) Gamma(k + sigma/Q)/Gamma(k)`` is ``E[Y]/exp(mu)``.
    Returns ``(log C, C_sigma, C_Q, C_sigma_sigma, C_sigma_Q, C_QQ)``, each with
    its exact ``Q = 0`` limit (``sigma^2/2``, ``sigma``, ``-sigma^3/6 - sigma/2``,
    ``1``, ``-sigma^2/2 - 1/2``, ``sigma^4/6 + sigma^2/2``).
    """
    values, _ = _log_mean_loading_and_stirling(sigma, shape)
    return values


def _log_mean_loading_value(sigma: NDArray, shape: NDArray) -> NDArray[np.float64]:
    """:func:`log_mean_loading`'s ``log C`` alone, by the compiled rows."""
    sigma_values = _positive_vector(sigma, name="sigma")
    q = _vector(shape, name="shape")
    if sigma_values.shape != q.shape:
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    if not np.all(mean_exists(sigma_values, q)):
        raise GeneralizedGammaMeanDomainError("generalized gamma mean does not exist for every row")
    logc = _compiled.log_mean_loading_rows(np.array(sigma_values), np.array(q))
    _finite_or_raise("mean loading", logc)
    return readonly(logc)


def _log_mean_loading_and_stirling(
    sigma: NDArray,
    shape: NDArray,
) -> tuple[tuple[NDArray[np.float64], ...], tuple[NDArray[np.float64], ...]]:
    sigma_values = _positive_vector(sigma, name="sigma")
    q = _vector(shape, name="shape")
    if sigma_values.shape != q.shape:
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    if not np.all(mean_exists(sigma_values, q)):
        raise GeneralizedGammaMeanDomainError("generalized gamma mean does not exist for every row")
    zero = np.abs(q) < _ZERO_SHAPE
    safe = np.where(zero, 1.0, q)
    v = sigma_values * q
    k = 1.0 / (safe * safe)
    # Toward sigma Q = -1, 1 + sigma Q and the weighted law's gamma shape x = k (1 + sigma Q)
    # keep their digits only from the exact product; k + sigma/Q would cancel to the rounding
    # of its terms.  The series of v below keep log1p(v): beside the 1/(1 + v) terms their
    # error is O(sigma^2 u) relative.
    one_v = one_plus_product(sigma_values, q)
    near = v <= -0.5
    x = np.where(zero, 1.0, np.where(near, k * one_v, k + sigma_values / safe))
    log_one_v = np.log1p(v)
    log_one_v[near] = np.log(one_v[near])
    s0k_all, s1k_all, s2k_all = _stirling_triplet(k)
    s0k = np.where(zero, 0.0, s0k_all)
    s1k = np.where(zero, 0.0, s1k_all)
    s2k = np.where(zero, 0.0, s2k_all)
    s0x = np.where(zero, 0.0, stirling_remainder(x))
    s1x = np.where(zero, 0.0, stirling_remainder_d1(x))
    s2x = np.where(zero, 0.0, stirling_remainder_d2(x))
    d_s1 = s1x - s1k
    sig2 = sigma_values * sigma_values
    half_v = 1.0 + 0.5 * v
    q2 = safe * safe
    inv_q = np.where(zero, 0.0, 1.0 / safe)
    inv_q2 = inv_q * inv_q
    inv_q3 = inv_q2 * inv_q
    l1 = series_l1(v)
    logc = sig2 * (series_l2(v) + l1) - 0.5 * log_one_v + s0x - s0k
    c_s = sigma_values * l1 - q / (2.0 * one_v) + s1x * inv_q
    c_q = (
        2.0 * sig2 * sigma_values * series_m3(v)
        - sigma_values * half_v / one_v
        - 2.0 * inv_q3 * half_v * d_s1
        + 0.5 * sigma_values
        - sigma_values * s1k * inv_q2
    )
    c_ss = 1.0 / one_v + np.where(zero, 0.0, q2 / (2.0 * one_v * one_v)) + s2x * inv_q2
    c_sq = (
        sig2 * series_l1_d1(v)
        - 1.0 / (2.0 * one_v * one_v)
        - s2x * (2.0 + v) * inv_q2 * inv_q2
        - s1x * inv_q2
    )
    c_qq = (
        2.0 * sig2 * sig2 * series_m3_d1(v)
        + sig2 / (2.0 * one_v * one_v)
        + 6.0 * half_v * d_s1 * inv_q2 * inv_q2
        - sigma_values * d_s1 * inv_q3
        + 2.0 * inv_q3 * inv_q3 * half_v * ((2.0 + v) * s2x - 2.0 * s2k)
        + 2.0 * sigma_values * s2k * inv_q3 * inv_q2
        + 2.0 * sigma_values * s1k * inv_q3
    )
    values = (logc, c_s, c_q, c_ss, c_sq, c_qq)
    for value in values:
        _finite_or_raise("mean loading", value)
    # Keep the raw triplet: loading zeroes its small-Q terms, whereas location
    # uses finite scaled limits. The receiving shape helper applies those limits.
    return tuple(readonly(value) for value in values), (s0k_all, s1k_all, s2k_all)


def _log_variance_loading(sigma: ArrayLike, shape: ArrayLike) -> NDArray[np.float64]:
    """Log of ``expm1(L(2 sigma) - 2 L(sigma))`` per row, on the second-moment domain.

    At small relative increment, center at x=k+h, h=sigma/Q. The positive
    series D=sum(h**(2j)*zeta(2j,x)/j) has relative remainder bounded by
    r**(2J)/((J+1)*(1-r*r)), r=abs(h)/x. Log scaling retains tiny D even
    when sigma squared underflows. Unresolved special-function range refuses.
    """
    sigma_values, q = np.broadcast_arrays(
        np.asarray(sigma, dtype=_FLOAT), np.asarray(shape, dtype=_FLOAT)
    )
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        log_sigma, log_q = np.log(sigma_values), np.log(np.abs(q))
        # Gamma recurrence: expm1(D) = sigma squared at Q = sigma, including tiny sigma; it is
        # the limit of D at Q = 0.
        result = np.array(2.0 * log_sigma)
        general = (q != 0.0) & (q != sigma_values)
        v, q2 = sigma_values * q, q * q
        x, r = (1.0 + v) / q2, np.abs(v) / (1.0 + v)
        resolved = (x > 0.0) & (x < np.inf) & (r >= 0.0) & (r < 1.0)
        _require_resolved_variance((resolved & np.isfinite(v) & np.isfinite(q2))[general])
        near = general & (r <= 0.125)
        if np.any(near):
            result[near] = _log_increment_series(
                log_sigma[near] - log_q[near], x[near], np.square(r[near])
            )
        far = general & ~near
        if np.any(far):
            result[far] = _log_increment_difference(sigma_values[far], q[far])
        large = (q != sigma_values) & (result >= math.log(_EPS))  # expm1(D) is D below, to epsilon
        log_d, d = result[large], np.exp(result[large])
        tail = -np.expm1(-d)
        # An O(eps) log-D error is amplified by D/(1-exp(-D)) in
        # log(expm1(D)). Include the log-scaled inputs, not just the final D.
        log_error_scale = 1.0 + np.abs(log_d) + np.abs(log_sigma[large])
        log_error_scale += np.where(q[large] == 0.0, 0.0, np.abs(log_q[large]))
        _require_resolved_variance(128 * _EPS * log_error_scale * (d / tail) <= 1e-10)
        result[large] = d + np.log(tail)
    return result


def _require_resolved_variance(resolved: NDArray[np.bool_]) -> None:
    if not np.all(resolved):
        raise GeneralizedGammaRangeError(
            "generalized gamma variance is unresolved in the numerical range"
        )


def _log_increment_series(
    log_h: NDArray[np.float64], x: NDArray[np.float64], r2: NDArray[np.float64]
) -> NDArray[np.float64]:
    """``log D`` by :func:`_log_variance_loading`'s series, each row to its own last term."""
    z2 = special.zeta(2, x)
    _require_resolved_variance(np.isfinite(z2) & (z2 > 0.0))
    log_first = 2.0 * log_h + np.log(z2)
    correction = np.ones_like(x)
    rows = np.arange(len(x))
    for j in range(1, 10):
        rows = rows[r2[rows] ** j / ((j + 1) * (1.0 - r2[rows])) > _EPS / 8]
        if not len(rows):
            break
        z = special.zeta(2 * (j + 1), x[rows])
        _require_resolved_variance(np.isfinite(z) & (z > 0.0))
        correction[rows] += np.exp(
            2 * (j + 1) * log_h[rows] + np.log(z) - math.log(j + 1) - log_first[rows]
        )
    return log_first + np.log(correction)


def _log_increment_difference(
    sigma: NDArray[np.float64], q: NDArray[np.float64]
) -> NDArray[np.float64]:
    """``log D`` by the loadings' own difference, refused where its propagated error is not small."""
    stirling_k = np.abs(stirling_remainder(1.0 / (q * q)))
    loadings, budgets = [], []
    for scale in (sigma, 2.0 * sigma):
        loadings.append(log_mean_loading(scale, q)[0])
        v = scale * q
        x = (1.0 + v) / (q * q)
        budget = scale**2 * (np.abs(series_l2(v)) + np.abs(series_l1(v)))
        budget += 0.5 * np.abs(np.log1p(v)) + np.abs(stirling_remainder(x)) + stirling_k
        # Construction of 1+v becomes ill-conditioned near the
        # second-moment pole. Include its log/Stirling sensitivity.
        budget += np.abs(v) / (1.0 + v) * (0.5 + np.abs(x * stirling_remainder_d1(x)))
        budgets.append(budget)
    d = loadings[1] - 2.0 * loadings[0]
    error = 128 * _EPS * (budgets[1] + 2.0 * budgets[0])
    _require_resolved_variance(np.isfinite(d) & (d > 0.0) & (error <= -1e-10 * np.expm1(-d)))
    return np.log(d)


def generalized_gamma_variance(
    first: NDArray, sigma: NDArray, shape: NDArray, *, parametrisation: Parametrisation
) -> NDArray[np.float64]:
    """Variance with mathematical divergence distinct from numerical refusal."""
    first_values = _vector(first, name=parametrisation)
    scales = _positive_vector(sigma, name="sigma")
    shapes = _vector(shape, name="shape")
    if first_values.shape != scales.shape or shapes.shape != scales.shape:
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    with np.errstate(over="ignore"):
        product = scales * -shapes
        finite = (shapes >= 0.0) | (product < 0.5)
    # A rounded product at the wall can hide a finite second moment. Resolve
    # only this ambiguous comparison exactly, before any numerical evaluation.
    for i in np.flatnonzero((shapes < 0.0) & (product == 0.5)):
        sn, sd = float(scales[i]).as_integer_ratio()
        qn, qd = float(-shapes[i]).as_integer_ratio()
        finite[i] = 2 * sn * qn < sd * qd
    result = np.full(len(scales), np.inf)
    head, s, q = first_values[finite], scales[finite], shapes[finite]
    log_factor = _log_variance_loading(s, q)
    assembly_scale = np.abs(log_factor)
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        if parametrisation == "mean":
            log_mean = np.log(head)
        else:
            # The gamma at Q = sigma has exactly zero loading.
            general = q != s
            loading, loading_scale = np.zeros_like(s), np.zeros_like(s)
            if np.any(general):
                loading[general] = log_mean_loading(s[general], q[general])[0]
            # On the second-moment domain, v > -1/2: the unreduced mean
            # loading terms are controlled by sigma squared, log1p(v), and log|Q|.
            log_q = np.where(q == 0.0, 0.0, np.abs(np.log(np.abs(q))))
            loading_scale[general] = (np.abs(loading) + s * s + np.abs(np.log1p(s * q)) + log_q)[
                general
            ]
            log_mean = head + loading
            assembly_scale += 2.0 * (np.abs(head) + loading_scale)
        assembly_scale += 2.0 * np.abs(log_mean)
        # Absolute error in log variance becomes relative variance error.
        # This conservative estimate is a refusal policy, not a universal
        # special-function certificate; finite cancellation alone is unsafe.
        _require_resolved_variance(128 * _EPS * assembly_scale <= 1e-10)
        variance = np.exp(2.0 * log_mean + log_factor)
    if not np.all(np.isfinite(variance) & (variance > 0.0)):
        raise GeneralizedGammaRangeError(
            "generalized gamma finite variance is outside representable range"
        )
    result[finite] = variance
    return readonly(result)


def location_of_mean(mean: NDArray, sigma: NDArray, shape: NDArray) -> NDArray[np.float64]:
    """``mu = log m - log C(sigma, Q)``."""
    m = _positive_vector(mean, name="mean")
    logc = _log_mean_loading_value(sigma, shape)
    return readonly(np.log(m) - logc)


def mean_of_location(mu: NDArray, sigma: NDArray, shape: NDArray) -> NDArray[np.float64]:
    """``E[Y] = exp(mu) C(sigma, Q)``, ``inf`` where the mean does not exist."""
    mu_values = _vector(mu, name="mu")
    sigma_values = _positive_vector(sigma, name="sigma")
    q = _vector(shape, name="shape")
    exists = mean_exists(sigma_values, q)
    result = np.full(mu_values.shape, np.inf, dtype=_FLOAT)
    if np.any(exists):
        logc = log_mean_loading(sigma_values[exists], q[exists])[0]
        with np.errstate(over="ignore"):
            result[exists] = np.exp(mu_values[exists] + logc)
    return readonly(result)


def mean_rows(
    response: NDArray,
    mean: NDArray,
    sigma: NDArray,
    shape: NDArray,
    multiplier: NDArray,
    *,
    derivative_order: int,
) -> GeneralizedGammaKernelEvaluation:
    """Mean-form rows ``(m, sigma, Q)`` chained through ``mu = log m - log C``.

    Rows whose mean does not exist (``Q < 0`` and ``sigma |Q| >= 1``) get finite
    zero placeholders and ``valid = False``.
    """
    y = _positive_vector(response, name="response")
    m = _positive_vector(mean, name="mean")
    sigma_values = _positive_vector(sigma, name="sigma")
    q = _vector(shape, name="shape")
    weight = _positive_vector(multiplier, name="multiplier")
    if any(values.shape != y.shape for values in (m, sigma_values, q, weight)):
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    order = validated_derivative_order(derivative_order)
    return _compiled_rows(y, m, sigma_values, q, weight, mean_form=True, order=order)


_PHI_SERIES_RADIUS = 0.5
_PHI_SERIES_TERMS = 80


def _phi_derivatives(
    v: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``Phi', Phi'', Phi'''`` for ``Phi(v) = ((1 + v) log1p(v) - v)/v^2 = L2(v) + L1(v)``.

    Inside ``|v| < 1/2`` the series ``Phi = sum_j (-1)^j v^j/((j+1)(j+2))``
    (80 terms leave under ``1e-21``); outside, the recursions from
    ``v^2 Phi = (1 + v) log1p(v) - v`` differentiated once, twice and three
    times, which cancel by at most a small factor there.
    """
    first, second, third = (np.empty_like(v) for _ in range(3))
    inner = np.abs(v) < _PHI_SERIES_RADIUS
    if np.any(inner):
        a = v[inner]
        coefficients = [(-1.0) ** j / ((j + 1) * (j + 2)) for j in range(_PHI_SERIES_TERMS)]
        first[inner] = _horner(a, tuple(j * coefficients[j] for j in range(1, _PHI_SERIES_TERMS)))
        second[inner] = _horner(
            a, tuple(j * (j - 1) * coefficients[j] for j in range(2, _PHI_SERIES_TERMS))
        )
        third[inner] = _horner(
            a, tuple(j * (j - 1) * (j - 2) * coefficients[j] for j in range(3, _PHI_SERIES_TERMS))
        )
    outer = ~inner
    if np.any(outer):
        a = v[outer]
        a2 = a * a
        one = 1.0 + a
        phi = (one * np.log1p(a) - a) / a2
        d1 = (np.log1p(a) - 2.0 * a * phi) / a2
        d2 = (1.0 / one - 2.0 * phi - 4.0 * a * d1) / a2
        d3 = (-1.0 / (one * one) - 6.0 * d1 - 6.0 * a * d2) / a2
        first[outer], second[outer], third[outer] = d1, d2, d3
    return first, second, third


def _log_mean_loading_third(
    sigma: NDArray[np.float64], q: NDArray[np.float64]
) -> tuple[NDArray[np.float64], ...]:
    """``(C_sss, C_ssQ, C_sQQ, C_QQQ)`` for ``log C = sigma^2 Phi(v) - log1p(v)/2 + S(x) - S(k)``.

    ``v = sigma Q``, ``x = (1 + v)/Q^2``, ``k = 1/Q^2``.  The ``Phi`` and
    ``log1p`` part is differentiated through ``v``.  The Stirling difference is
    the Bernoulli series ``sum_j c_j Q^(4j+2) g_j(v)``, ``g_j = (1+v)^-(2j+1) - 1``
    (formed as ``expm1``), whenever ``k`` and ``x`` are both at least 30; there
    every term is differentiated exactly and nothing cancels, including at
    ``Q = 0``.  Otherwise the difference's derivatives are the remainders
    ``S1, S2, S3`` at ``x`` and ``k`` through ``x_sigma = 1/Q`` and
    ``x_Q = -(2 + v)/Q^3``, which cancel by about ``1/v``, the same as the
    kernel's own ``C_QQ``.
    """
    v = sigma * q
    one = one_plus_product(sigma, q)
    _, phi2, phi3 = _phi_derivatives(v)
    b2 = 0.5 / (one * one)
    b3 = -1.0 / (one * one * one)
    c_sss = -q / (one * one) + q**3 * b3
    c_ssq = -sigma / (one * one) + 2.0 * q * b2 + q * v * b3
    c_sqq = sigma**3 * (4.0 * phi2 + v * phi3) + sigma * (2.0 * b2 + v * b3)
    c_qqq = sigma**5 * phi3 + sigma**3 * b3
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        k = 1.0 / (q * q)
        x = one * k
    series = (k >= _SHAPE_SERIES_K) & (x >= _SHAPE_SERIES_K)
    if np.any(series):
        qs, ss, vs = q[series], sigma[series], v[series]
        log_one = np.log1p(vs)
        totals = [np.zeros_like(qs) for _ in range(4)]
        for j, coefficient in enumerate(_BERNOULLI):
            n = 4 * j + 2
            power = 2 * j + 1
            g0 = np.expm1(-power * log_one)
            g1 = -power * np.exp(-(power + 1) * log_one)
            g2 = power * (power + 1) * np.exp(-(power + 2) * log_one)
            g3 = -power * (power + 1) * (power + 2) * np.exp(-(power + 3) * log_one)
            q_n3 = qs ** (n - 3) if n >= 3 else np.zeros_like(qs)
            totals[0] += coefficient * qs ** (n + 3) * g3
            totals[1] += coefficient * ((n + 2) * qs ** (n + 1) * g2 + ss * qs ** (n + 2) * g3)
            totals[2] += coefficient * (
                n * (n + 1) * qs ** (n - 1) * g1
                + 2.0 * (n + 1) * ss * qs**n * g2
                + ss * ss * qs ** (n + 1) * g3
            )
            totals[3] += coefficient * (
                n * (n - 1) * (n - 2) * q_n3 * g0
                + 3.0 * n * (n - 1) * ss * qs ** (n - 2) * g1
                + 3.0 * n * ss * ss * qs ** (n - 1) * g2
                + ss**3 * qs**n * g3
            )
        c_sss[series] += totals[0]
        c_ssq[series] += totals[1]
        c_sqq[series] += totals[2]
        c_qqq[series] += totals[3]
    direct = ~series
    if np.any(direct):
        qd, sd, vd, xd, kd = q[direct], sigma[direct], v[direct], x[direct], k[direct]
        s1x, s2x, s3x = (
            stirling_remainder_d1(xd),
            stirling_remainder_d2(xd),
            stirling_remainder_d3(xd),
        )
        s1k, s2k, s3k = (
            stirling_remainder_d1(kd),
            stirling_remainder_d2(kd),
            stirling_remainder_d3(kd),
        )
        two_v = 2.0 + vd
        half_v = 1.0 + 0.5 * vd
        d_s1 = s1x - s1k
        p_term = two_v * s2x - 2.0 * s2k
        c_sss[direct] += s3x / qd**3
        c_ssq[direct] += -two_v * s3x / qd**5 - 2.0 * s2x / qd**3
        c_sqq[direct] += (
            two_v * two_v * s3x / qd**7
            - sd * s2x / qd**4
            + 5.0 * two_v * s2x / qd**5
            + 2.0 * s1x / qd**3
        )
        c_qqq[direct] += (
            6.0 * sd * d_s1 / qd**4
            - 24.0 * half_v * d_s1 / qd**5
            - 18.0 * half_v * p_term / qd**7
            + 2.0 * sd * p_term / qd**6
            + 2.0 * half_v * sd * s2x / qd**6
            + 2.0 * half_v * (-two_v * two_v * s3x + 4.0 * s3k) / qd**9
            - 4.0 * sd * s3k / qd**8
            - 14.0 * sd * s2k / qd**6
            - 6.0 * sd * s1k / qd**4
        )
    return c_sss, c_ssq, c_sqq, c_qqq


def mean_hessian_direction(
    response: NDArray,
    mean: NDArray,
    sigma: NDArray,
    shape: NDArray,
    direction: NDArray,
    multiplier: NDArray,
) -> NDArray[np.float64]:
    """Packed derivative of the mean-form ``(m, sigma, Q)`` Hessian along ``v``.

    The location-form direction chained through ``mu = log m - log C(sigma, Q)``
    (see ``_generalized_gamma_numba.mean_direction_rows``); rows whose mean does not exist are
    invalid in the Hessian and return zero.  The direction may be stacked, as
    for :func:`location_hessian_direction`.
    """
    y = _positive_vector(response, name="response")
    m = _positive_vector(mean, name="mean")
    sigma_values = _positive_vector(sigma, name="sigma")
    q = _vector(shape, name="shape")
    weight = _positive_vector(multiplier, name="multiplier")
    if any(values.shape != y.shape for values in (m, sigma_values, q, weight)):
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    nu = _natural_direction(direction, len(y))
    result = np.zeros((*nu.shape[:-1], 6), dtype=_FLOAT)
    exists = mean_exists(sigma_values, q)
    if not np.any(exists):
        return result
    ye, me, se, qe, we = (values[exists] for values in (y, m, sigma_values, q, weight))
    loading, _ = _on_distinct(_log_mean_loading_and_stirling, se, qe)
    logc, c_s, c_q, c_ss, c_sq, c_qq = loading
    location = np.log(me) - logc
    unit = np.ones_like(we)
    base = _compiled_rows(ye, location, se, qe, unit, mean_form=False, order=2)
    assert base.score is not None and base.hessian_packed is not None
    c_sss, c_ssq, c_sqq, c_qqq = _on_distinct(_log_mean_loading_third, se, qe)
    stacked = nu[..., exists, :].reshape(-1, len(me), 3)
    with np.errstate(over="ignore", invalid="ignore"):
        # w = J v: a mean direction moves mu by v_m/m - C_s v_s - C_Q v_Q, the others by themselves.
        mu_direction = stacked[..., 0] / me - c_s * stacked[..., 1] - c_q * stacked[..., 2]
        w = np.stack([mu_direction, stacked[..., 1], stacked[..., 2]], axis=-1)
        packed_location = location_hessian_direction(ye, location, se, qe, w, unit)
        arguments = tuple(  # contiguous and writeable, the layout warmup compiled
            np.require(values, dtype=_FLOAT, requirements=("C", "A", "W"))
            for values in (
                me,
                base.score[:, 0],
                base.hessian_packed,
                np.column_stack([c_s, c_q, c_ss, c_sq, c_qq, c_sss, c_ssq, c_sqq, c_qqq]),
                stacked,
                packed_location,
            )
        )
        direction_exists = np.empty((len(stacked), len(me), 6), dtype=_FLOAT)
        pooled_rows(
            lambda start, stop: _compiled.mean_direction_rows(
                *arguments, start, stop, direction_exists
            ),
            len(me),
        )
        direction_exists *= we[:, None]
    direction_exists[:, ~np.asarray(base.valid), :] = 0.0
    result[..., exists, :] = direction_exists.reshape(*nu.shape[:-2], len(me), 6)
    return result


# ---------------------------------------------------------------- fourth order


def _stirling_d4_series(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """The Bernoulli series ``sum_j c_j (2j+1)(2j+2)(2j+3)(2j+4) x^-(2j+5)`` of the fourth derivative."""
    inv2 = 1.0 / (x * x)
    acc = np.zeros_like(x)
    power = inv2 * inv2 / x
    for j, coefficient in enumerate(_BERNOULLI):
        acc = acc + (2 * j + 1) * (2 * j + 2) * (2 * j + 3) * (2 * j + 4) * coefficient * power
        power = power * inv2
    return acc


def stirling_remainder_d4(x: NDArray) -> NDArray[np.float64]:
    """Fourth derivative of the Stirling remainder, ``psi'''(x) - 2/x^3 - 3/x^4``.

    Below ``x = 16`` the recurrence
    ``S4(x) = S4(x + 1) + (10 x^2 + 10 x + 3)/(x^4 (x + 1)^4)`` (the third
    derivative's recurrence differentiated) walks onto the series with
    positive steps, so nothing cancels.
    """
    x = np.asarray(x, dtype=_FLOAT)
    out = np.empty_like(x)
    big = x >= _STIRLING_D3_SWITCH
    if np.any(big):
        out[big] = _stirling_d4_series(x[big])
    small = ~big
    if np.any(small):
        xs = x[small]
        steps = np.zeros_like(xs)
        for j in range(int(_STIRLING_D3_SWITCH)):
            lower, upper = xs + j, xs + j + 1.0
            steps = steps + (10.0 * lower * lower + 10.0 * lower + 3.0) / (lower**4 * upper**4)
        out[small] = _stirling_d4_series(xs + _STIRLING_D3_SWITCH) + steps
    return out


def shape_term_d2(shape: NDArray) -> NDArray[np.float64]:
    """Second derivative in ``Q`` of the Hessian's shape term ``f(Q) = h''(Q)``, ``h = -S(Q^-2)``.

    For ``k = Q^-2 >= 30`` the series ``-2 sum_{j >= 1} c_j (2j+1)(4j+1)(4j)(4j-1) Q^(4j-2)``
    (``f``'s Bernoulli series differentiated twice, nothing cancelling);
    below, ``h''''`` from ``S1..S4`` at ``k`` (generated,
    ``generalized_gamma_shape_term_fourth``), which cancels by at most about
    ``k^2``, as ``shape_term_d1`` does.
    """
    from superglm.distributional.kernels._fourth_generated import (
        generalized_gamma_shape_term_fourth,
    )

    q = np.asarray(shape, dtype=_FLOAT)
    out = np.empty_like(q)
    series = q * q <= 1.0 / _SHAPE_SERIES_K
    if np.any(series):
        qs = q[series]
        q4 = qs**4
        acc = np.zeros_like(qs)
        power = qs * qs
        for j, coefficient in enumerate(_BERNOULLI[1:], start=1):
            acc = (
                acc - 2.0 * coefficient * (2 * j + 1) * (4 * j + 1) * (4 * j) * (4 * j - 1) * power
            )
            power = power * q4
        out[series] = acc
    direct = ~series
    if np.any(direct):
        qd = q[direct]
        k = 1.0 / (qd * qd)
        out[direct] = generalized_gamma_shape_term_fourth(
            qd,
            stirling_remainder_d1(k),
            stirling_remainder_d2(k),
            stirling_remainder_d3(k),
            stirling_remainder_d4(k),
        )[0]
    return out


def _generated_series(name: str, u: NDArray[np.float64]) -> NDArray[np.float64]:
    """``M_ab(u)`` from the generator's table: the series inside its radius, the direct form out."""
    from superglm.distributional.kernels._fourth_generated import GENERALIZED_GAMMA_SERIES

    radius, coefficients, direct = GENERALIZED_GAMMA_SERIES[name]
    return _piecewise(u, radius, lambda arg: _horner(arg, coefficients), direct)


def location_third_fourth(
    response: NDArray,
    mu: NDArray,
    sigma: NDArray,
    shape: NDArray,
    multiplier: NDArray,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Packed natural third ``(n, 10)`` and fourth ``(n, 15)`` derivatives in ``(mu, sigma, Q)``.

    Generated (``generalized_gamma_location_third_fourth``) from the row
    ``-log sigma + h(Q) + G(w, Q)`` through ``w = (log y - mu)/sigma``: every
    partial of ``G = -(e^(Q w) - 1 - Q w)/Q^2`` is ``w^i Q^j M_ab(u)`` with
    ``M_ab`` a series in ``u = Q w`` or its closed form, and the shape term
    contributes ``f'(Q)`` and ``f''(Q)``.  Each is multiplied by
    ``multiplier``; rows whose ``e^u`` overflows are invalid in the Hessian
    and return zero.
    """
    from superglm.distributional.kernels._curvature_direction import stack_columns
    from superglm.distributional.kernels._fourth_generated import (
        generalized_gamma_location_third_fourth,
    )

    y = _positive_vector(response, name="response")
    mu_values = _vector(mu, name="mu")
    sigma_values = _positive_vector(sigma, name="sigma")
    q = _vector(shape, name="shape")
    m = _positive_vector(multiplier, name="multiplier")
    if any(values.shape != y.shape for values in (mu_values, sigma_values, q, m)):
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    w = (np.log(y) - mu_values) / sigma_values
    u = q * w
    names = ("M03", "M04", "M10", "M11", "M12", "M13", "M20", "M21", "M22", "M30", "M31", "M40")
    with np.errstate(over="ignore", invalid="ignore"):
        series = [_generated_series(name, u) for name in names]
        values = stack_columns(
            generalized_gamma_location_third_fourth(
                w,
                q,
                sigma_values,
                _on_distinct(shape_term_d1, q),
                _on_distinct(shape_term_d2, q),
                *series,
            ),
            len(y),
        )
        values *= m[:, None]
        values[~np.isfinite(np.exp(u))] = 0.0
    return values[:, :10], values[:, 10:]


def _phi_fourth(
    v: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``Phi', ..., Phi''''`` for ``Phi(v) = ((1 + v) log1p(v) - v)/v^2``.

    The first three as :func:`_phi_derivatives`; the fourth by its series
    inside ``|v| < 1/2`` and outside by the recursion from ``v^2 Phi`` four
    times differentiated, ``v^2 Phi'''' + 8 v Phi''' + 12 Phi'' = 2/(1 + v)^3``.
    """
    first, second, third = _phi_derivatives(v)
    fourth = np.empty_like(v)
    inner = np.abs(v) < _PHI_SERIES_RADIUS
    if np.any(inner):
        a = v[inner]
        coefficients = [(-1.0) ** j / ((j + 1) * (j + 2)) for j in range(_PHI_SERIES_TERMS)]
        fourth[inner] = _horner(
            a,
            tuple(
                j * (j - 1) * (j - 2) * (j - 3) * coefficients[j]
                for j in range(4, _PHI_SERIES_TERMS)
            ),
        )
    outer = ~inner
    if np.any(outer):
        a = v[outer]
        one = 1.0 + a
        fourth[outer] = (
            2.0 / (one * one * one) - 8.0 * a * third[outer] - 12.0 * second[outer]
        ) / (a * a)
    return first, second, third, fourth


def _log_mean_loading_fourth(
    sigma: NDArray[np.float64], q: NDArray[np.float64]
) -> NDArray[np.float64]:
    """``(C_ssss, C_sssQ, C_ssQQ, C_sQQQ, C_QQQQ)`` for ``log C`` (see ``_log_mean_loading_third``).

    The ``Phi`` and ``log1p`` part is generated
    (``generalized_gamma_loading_phi_fourth``).  The Stirling difference is
    its Bernoulli series ``sum_j c_j Q^n g_j(v)``, ``n = 4j + 2``,
    ``g_j = (1 + v)^-(2j+1) - 1``, wherever ``k`` and ``x`` are both at least
    30, each term differentiated by Leibniz's rule
    ``d^a_sigma d^b_Q [Q^n g(sigma Q)] = sum_i C(b, i) (n + a)_(b - i) Q^(n + a - b + i) sigma^i g^(a + i)(v)``;
    otherwise the direct route through ``S1..S4`` at ``x`` and ``k``
    (generated, ``generalized_gamma_loading_stirling_fourth``).
    """
    from superglm.distributional.kernels._curvature_direction import stack_columns
    from superglm.distributional.kernels._fourth_generated import (
        generalized_gamma_loading_phi_fourth,
        generalized_gamma_loading_stirling_fourth,
    )

    v = sigma * q
    one = 1.0 + v
    phi = _phi_fourth(v)
    n_rows = len(sigma)
    result = stack_columns(generalized_gamma_loading_phi_fourth(sigma, q, one, *phi), n_rows)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        k = 1.0 / (q * q)
        x = one * k
    series = (k >= _SHAPE_SERIES_K) & (x >= _SHAPE_SERIES_K)
    if np.any(series):
        qs, ss, vs = q[series], sigma[series], v[series]
        log_one = np.log1p(vs)
        totals = np.zeros((len(qs), 5))
        for j, coefficient in enumerate(_BERNOULLI):
            n = 4 * j + 2
            power = 2 * j + 1
            g = [np.expm1(-power * log_one)]
            rate = 1.0
            for m in range(1, 5):
                rate *= -(power + m - 1)
                g.append(rate * np.exp(-(power + m) * log_one))
            for column, a in enumerate((4, 3, 2, 1, 0)):
                b = 4 - a
                for i in range(b + 1):
                    falling = math.perm(n + a, b - i)
                    if falling == 0:
                        continue
                    totals[:, column] += (
                        coefficient
                        * math.comb(b, i)
                        * falling
                        * qs ** (n + a - b + i)
                        * ss**i
                        * g[a + i]
                    )
        result[series] += totals
    direct = ~series
    if np.any(direct):
        qd, xd, kd = q[direct], x[direct], k[direct]
        result[direct] += stack_columns(
            generalized_gamma_loading_stirling_fourth(
                sigma[direct],
                qd,
                stirling_remainder_d1(xd),
                stirling_remainder_d2(xd),
                stirling_remainder_d3(xd),
                stirling_remainder_d4(xd),
                stirling_remainder_d1(kd),
                stirling_remainder_d2(kd),
                stirling_remainder_d3(kd),
                stirling_remainder_d4(kd),
            ),
            int(np.count_nonzero(direct)),
        )
    return result


def mean_location_map(
    mean: NDArray[np.float64], sigma: NDArray[np.float64], shape: NDArray[np.float64], order: int
) -> tuple[NDArray[np.float64], dict, tuple[NDArray[np.float64], ...]]:
    """``mu = log m - log C(sigma, Q)``, its derivatives to ``order`` and the Stirling triplet.

    The derivatives are ``compose_derivatives``' structural nonzeros of the
    map ``(m, sigma, Q) -> (mu, sigma, Q)``; the caller guarantees ``mean_exists``.
    """
    from superglm.distributional.kernels._curvature_direction import packed_tuples

    loading, stirling = _on_distinct(_log_mean_loading_and_stirling, sigma, shape)
    logc, c_s, c_q, c_ss, c_sq, c_qq = loading
    orders = {1: np.column_stack((c_s, c_q)), 2: np.column_stack((c_ss, c_sq, c_qq))}
    if order >= 3:
        orders[3] = np.column_stack(_on_distinct(_log_mean_loading_third, sigma, shape))
    if order >= 4:
        orders[4] = _on_distinct(_log_mean_loading_fourth, sigma, shape)
    inner: dict[int, dict[tuple[int, tuple[int, ...]], NDArray[np.float64] | float]] = {
        1: {(0, (0,)): 1.0 / mean, (1, (1,)): 1.0, (2, (2,)): 1.0},
        2: {(0, (0, 0)): -1.0 / (mean * mean)},
        3: {(0, (0, 0, 0)): 2.0 / (mean * mean * mean)},
        4: {(0, (0, 0, 0, 0)): -6.0 / (mean * mean * mean * mean)},
    }
    for level, values in orders.items():
        for column, key in enumerate(packed_tuples(2, level)):
            inner[level][(0, tuple(index + 1 for index in key))] = -values[:, column]
    return np.log(mean) - logc, inner, stirling


def mean_third_fourth(
    response: NDArray,
    mean: NDArray,
    sigma: NDArray,
    shape: NDArray,
    multiplier: NDArray,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Packed mean-form third ``(n, 10)`` and fourth ``(n, 15)`` derivatives in ``(m, sigma, Q)``.

    The location form's derivatives composed with ``mu = log m - log C(sigma, Q)``
    by the set-partition chain rule (``compose_derivatives``).  Rows whose
    mean does not exist, or whose Hessian is invalid, return zero.
    """
    from superglm.distributional.kernels._curvature_direction import compose_derivatives

    y = _positive_vector(response, name="response")
    m = _positive_vector(mean, name="mean")
    sigma_values = _positive_vector(sigma, name="sigma")
    q = _vector(shape, name="shape")
    weight = _positive_vector(multiplier, name="multiplier")
    if any(values.shape != y.shape for values in (m, sigma_values, q, weight)):
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    third = np.zeros((len(y), 10), dtype=_FLOAT)
    fourth = np.zeros((len(y), 15), dtype=_FLOAT)
    exists = mean_exists(sigma_values, q)
    if not np.any(exists):
        return third, fourth
    ye, me, se, qe, we = (values[exists] for values in (y, m, sigma_values, q, weight))
    location, inner, stirling = mean_location_map(me, se, qe, 4)
    unit = np.ones_like(we)
    base = _location_rows(ye, location, se, qe, unit, derivative_order=2, stirling=stirling)
    assert base.score is not None and base.hessian_packed is not None
    location_third, location_fourth = location_third_fourth(ye, location, se, qe, unit)
    outer = {
        1: np.asarray(base.score),
        2: np.asarray(base.hessian_packed),
        3: location_third,
        4: location_fourth,
    }
    with np.errstate(over="ignore", invalid="ignore"):
        third_exists = compose_derivatives(outer, inner, 3, 3) * we[:, None]
        fourth_exists = compose_derivatives(outer, inner, 4, 3) * we[:, None]
    invalid = ~np.asarray(base.valid)
    third_exists[invalid] = 0.0
    fourth_exists[invalid] = 0.0
    third[exists] = third_exists
    fourth[exists] = fourth_exists
    return third, fourth


def mean_expected_information(
    mean: NDArray,
    sigma: NDArray,
    shape: NDArray,
    multiplier: NDArray,
) -> NDArray[np.float64]:
    """Packed mean-form expected information ``J^T I J``; caller guarantees ``mean_exists``."""
    m = _positive_vector(mean, name="mean")
    sigma_values = _positive_vector(sigma, name="sigma")
    q = _vector(shape, name="shape")
    weight = _positive_vector(multiplier, name="multiplier")
    if any(values.shape != m.shape for values in (sigma_values, q, weight)):
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    packed = location_expected_information(sigma_values, q, weight)
    _, c_s, c_q, _, _, _ = _on_distinct(log_mean_loading, sigma_values, q)
    i_mm, i_ms, i_mq, i_ss, i_sq, i_qq = (packed[:, i] for i in range(6))
    out = np.empty_like(packed)
    out[:, 0] = i_mm / (m * m)
    out[:, 1] = (i_ms - i_mm * c_s) / m
    out[:, 2] = (i_mq - i_mm * c_q) / m
    out[:, 3] = i_ss - 2.0 * i_ms * c_s + i_mm * c_s * c_s
    out[:, 4] = i_sq - i_ms * c_q - i_mq * c_s + i_mm * c_s * c_q
    out[:, 5] = i_qq - 2.0 * i_mq * c_q + i_mm * c_q * c_q
    _finite_or_raise("expected information", out)
    return readonly(out)


# ---------------------------------------------------------------- functionals


def _location_arguments(
    mu: NDArray, sigma: NDArray, shape: NDArray
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    mu_values = _vector(mu, name="mu")
    sigma_values = _positive_vector(sigma, name="sigma")
    q = _vector(shape, name="shape")
    if any(values.shape != mu_values.shape for values in (sigma_values, q)):
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    return mu_values, sigma_values, q


def log_tail_cdf(w: NDArray, shape: NDArray, *, upper: bool = False) -> NDArray[np.float64]:
    """``F(w)`` of the standardised law from its log tail, for ``|Q| <= 0.2887``.

    With ``upper`` it is the survival ``S(w)``, accurate where it is small.
    Past ``|w| = 2^100``, the log tail's range, either is 0 or 1 as ``Phi`` is.
    """
    out = special.ndtr(-w if upper else w)
    inside = np.abs(w) <= _UNIFORM_REACH
    # No call with zero rows: the first call compiles the kernel.
    if np.any(inside):
        out[inside] = np.exp(gg_log_tail_jets(w[inside], shape[inside], upper=upper, order=0)[0])
    return out


def log_tail_quantile(p: NDArray, shape: NDArray) -> NDArray[np.float64]:
    """``w_p`` of the standardised law from its log tail, for ``|Q| <= 0.2887``.

    Solves ``log S(w) = log(1 - p)`` (``log F(w) = log p`` below the median) by
    Newton from ``z - Q (z^2 + 2)/6``, ``z = Phi^-1(p)``, its expansion to first
    order in ``Q``; monotone after one step by log-concavity.  Unresolved rows
    are NaN.
    """
    upper = p > 0.5
    return _log_tail_root(special.ndtri(p), shape, upper, np.where(upper, np.log1p(-p), np.log(p)))


def _log_tail_root(
    z: NDArray, shape: NDArray, upper: NDArray, target: NDArray
) -> NDArray[np.float64]:
    """:func:`log_tail_quantile` from ``z`` and the log of the tail, upper or lower, beyond it."""
    if z.size == 0:  # no call with zero rows: the first call compiles the kernel
        return np.empty(0)
    w = z - shape * (z * z + 2.0) / 6.0
    converged = np.zeros(w.shape, dtype=np.bool_)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for _ in range(_QUANTILE_NEWTON_STEPS):
            log_tail, gradient = gg_log_tail_jets(w, shape, upper=upper, order=1)
            step = (log_tail - target) / gradient[:, 0]
            w = w - step
            converged = np.abs(step) <= _QUANTILE_NEWTON_STEP_RTOL * np.maximum(1.0, np.abs(w))
            if np.all(converged):
                break
    return np.where(converged, w, np.nan)


def generalized_gamma_cdf(
    y: NDArray, mu: NDArray, sigma: NDArray, shape: NDArray
) -> NDArray[np.float64]:
    """``P(Y <= y)`` in location coordinates.

    ``P(k, k e^(Q w))`` for ``Q > 0``, ``Q(k, k e^(Q w))`` for ``Q < 0`` (``W``
    decreases in the gamma variate there), ``k = Q^-2``.  Above
    :data:`LARGE_GAMMA_SHAPE` it is the fitted law's uniform expansion through
    ``Q = 0`` (:func:`log_tail_cdf`), ``Phi(w)`` at ``Q = 0``.
    """
    y_values = _vector(y, name="y")
    mu_values, sigma_values, q = _location_arguments(mu, sigma, shape)
    if y_values.shape != mu_values.shape:
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    out = np.zeros_like(y_values)
    interior = y_values > 0.0
    if np.any(interior):
        y_inside = y_values[interior]
        mu_inside = mu_values[interior]
        sigma_inside = sigma_values[interior]
        q_inside = q[interior]
        w = (np.log(y_inside) - mu_inside) / sigma_inside
        # Gamma shape 1/Q^2 above the switch, compared as Q^2 so a tiny Q cannot overflow.
        large = q_inside * q_inside < 1.0 / LARGE_GAMMA_SHAPE
        inside_cdf = np.empty_like(w)
        inside_cdf[large] = log_tail_cdf(w[large], q_inside[large])
        w, q_inside = w[~large], q_inside[~large]
        k = 1.0 / (q_inside * q_inside)
        with np.errstate(over="ignore", invalid="ignore"):
            argument = k * np.exp(q_inside * w)
            # Not by ``where``, which corrupts memory at NumPy 2.3.0 and SciPy 1.15.0.
            tail, rising = np.empty_like(w), q_inside > 0.0
            tail[rising] = special.gammainc(k[rising], argument[rising])
            tail[~rising] = special.gammaincc(k[~rising], argument[~rising])
            # When x falls below float64 normal range, evaluate P(k, x) from its leading
            # term x^k / Gamma(k + 1) in log space, matching small_gamma_log_inverse.
            log_argument = np.log(k) + q_inside * w
            small = log_argument < _LOG_TINY
            log_lower = k[small] * log_argument[small] - special.gammaln(k[small] + 1.0)
            tail[small] = np.where(rising[small], np.exp(log_lower), -np.expm1(log_lower))
        inside_cdf[~large] = tail
        out[interior] = inside_cdf
    _finite_or_raise("cdf", out)
    return readonly(out)


def generalized_gamma_quantile(
    p: NDArray, mu: NDArray, sigma: NDArray, shape: NDArray
) -> NDArray[np.float64]:
    """Quantile function in location coordinates for ``p`` strictly inside ``(0, 1)``.

    :func:`standard_quantile` reads the standardised quantile ``w`` from its table where that
    reaches. Beyond it, below ``|Q| = 1e-8`` it is ``w = z - Q (z^2 + 2)/6``, ``z = Phi^-1(p)``, from
    ``dF/dQ = phi(w) (w^2 + 2)/6`` at ``Q = 0``; the ``O(Q^2)`` remainder is below rounding.
    From there to gamma shape :data:`LARGE_GAMMA_SHAPE` it inverts the log tail
    (:func:`log_tail_quantile`), and beyond it the incomplete gamma, whose root below the
    smallest normal float64 is read from its leading term (:func:`small_gamma_log_inverse`).
    """
    probabilities = np.asarray(p, dtype=_FLOAT)
    if (
        np.any(~np.isfinite(probabilities))
        or np.any(probabilities <= 0.0)
        or np.any(probabilities >= 1.0)
    ):
        raise GeneralizedGammaDomainError("quantile probabilities must lie strictly inside (0, 1)")
    mu_values, sigma_values, q = _location_arguments(mu, sigma, shape)
    if probabilities.shape != mu_values.shape:
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    w = standard_quantile(probabilities, q)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.exp(mu_values + sigma_values * w)
    _finite_or_raise("quantile", out)
    return readonly(out)


def standard_quantile(p: NDArray[np.float64], shape: NDArray[np.float64]) -> NDArray[np.float64]:
    """``w_p`` of the standardised law for ``p`` strictly inside ``(0, 1)``.

    For ``|Q| < 2`` and ``|z| < 8``, ``z = Phi^-1(p)``, it is read from a table of ``w`` as a
    function of ``(z, Q)`` (:func:`_quantile_panels`), smooth there through ``Q = 0``; a row's
    value depends on its own ``(p, Q)`` alone. Elsewhere the routes are
    :func:`generalized_gamma_quantile`'s; a row no route resolves is NaN or infinite.
    """
    z = special.ndtri(p)
    near = (np.abs(z) < _TABLE_Z) & (np.abs(shape) < _TABLE_Q)
    if np.all(near):
        return _tabulated_quantile(z, shape)
    out = np.empty_like(z)
    out[near] = _tabulated_quantile(z[near], shape[near])
    out[~near] = _inverted_quantile(p[~near], shape[~near])
    return out


def _tabulated_quantile(z: NDArray[np.float64], shape: NDArray) -> NDArray[np.float64]:
    if not z.size:
        return z
    first = math.floor(_PANELS_PER_Q * shape.min())
    last = math.floor(_PANELS_PER_Q * shape.max())
    panels = np.stack([_quantile_panels(column) for column in range(first, last + 1)])
    return _compiled.tabulated_rows(z, np.array(shape, dtype=_FLOAT), panels, first, _TABLE_Z)


@functools.cache
def _quantile_panels(column: int) -> NDArray[np.float64]:
    """The table's polynomials of ``w(z, Q)`` for ``Q`` in ``[column, column + 1] / 8``.

    One panel a half unit of ``z`` from -8 to 8, each interpolating the inverse at 11 by 11
    Chebyshev points, its coefficients in powers of ``Q`` then ``z``, both scaled to
    ``[-1, 1]``. The inverse is taken from the smaller tail, as ``p`` near one cannot hold the
    upper. Agreement with it is 3e-13 in ``w`` at worst, beyond ``|z| = 7``, and rounding for
    ``|z| < 4``. The change of variable to the normal deviate is Shaw, Luu and Brickman's
    ("Quantile mechanics II", arXiv:0901.0638).

    It depends on nothing but ``column``, one of 32, and each holds 31 KiB for the process.
    """
    angles = np.pi * (np.arange(_PANEL_NODES) + 0.5) / _PANEL_NODES
    nodes = np.cos(angles)
    panels = int(2 * _TABLE_Z * _PANELS_PER_Z)
    z_panel = (np.arange(panels)[:, None] + 0.5 * (nodes + 1.0)) / _PANELS_PER_Z - _TABLE_Z
    q, z = np.meshgrid((column + 0.5 * (nodes + 1.0)) / _PANELS_PER_Q, z_panel.ravel())
    q, z = q.ravel(), z.ravel()
    if np.max(np.abs(q)) < 2.0 / _PANELS_PER_Q:
        w = _log_tail_root(z, q, z > 0.0, special.log_ndtr(-np.abs(z)))
    else:
        tail, k = special.ndtr(-np.abs(z)), 1.0 / (q * q)
        # The gamma's lower tail is the law's for Q > 0 and its upper for Q < 0.
        lower = (z > 0.0) == (q < 0.0)
        gamma = np.where(lower, special.gammaincinv(k, tail), special.gammainccinv(k, tail))
        w = np.log(gamma / k) / q
    values = w.reshape(panels, _PANEL_NODES, _PANEL_NODES)  # panel, z node, Q node
    chebyshev = 2.0 / _PANEL_NODES * np.cos(np.outer(np.arange(_PANEL_NODES), angles))
    chebyshev[0] *= 0.5
    series = np.einsum("iq,jz,pzq->pij", chebyshev, chebyshev, values)
    powers = np.zeros((_PANEL_NODES, _PANEL_NODES))
    for degree, unit in enumerate(np.eye(_PANEL_NODES)):
        powers[: degree + 1, degree] = np.polynomial.chebyshev.cheb2poly(unit)[: degree + 1]
    return readonly(np.einsum("ia,jb,pab->pij", powers, powers, series))


def _inverted_quantile(p: NDArray[np.float64], shape: NDArray) -> NDArray[np.float64]:
    """:func:`standard_quantile` by :func:`generalized_gamma_quantile`'s routes, row by row."""
    q = shape
    zero = np.abs(q) < _ZERO_SHAPE
    z = special.ndtri(p)
    w = z - q * (z * z + 2.0) / 6.0
    large = ~zero & (q * q < 1.0 / LARGE_GAMMA_SHAPE)
    w[large] = log_tail_quantile(p[large], q[large])
    rest = ~zero & ~large
    safe, level = q[rest], p[rest]
    k = 1.0 / (safe * safe)
    gamma_quantile = np.where(
        safe > 0.0, special.gammaincinv(k, level), special.gammainccinv(k, level)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        w[rest] = np.log(gamma_quantile / k) / safe
    # The gamma's lower tail is p for Q > 0 and 1 - p for Q < 0.
    log_lower = np.where(safe > 0.0, np.log(level), np.log1p(-level))
    small, log_root = small_gamma_log_inverse(k, log_lower)
    w[np.flatnonzero(rest)[small]] = (log_root - np.log(k[small])) / safe[small]
    return w


def generalized_gamma_expected_shortfall(
    p: NDArray, mu: NDArray, sigma: NDArray, shape: NDArray
) -> NDArray[np.float64]:
    """Upper conditional first moment in Prentice location coordinates.

    With ``kappa = Q^-2``, ``r = sigma / Q`` and ``a = kappa + r``: the upper
    regularized gamma tail for ``Q > 0``, the lower for ``Q < 0`` (``+inf``
    when ``a <= 0``, no first moment). For ``0 < |Q| <= 0.2887`` it reads the
    uniform tail (:func:`_size_biased_log_tail_ratio`); ``Q = 0`` is the
    log-normal closed form.
    """
    probabilities = np.asarray(p, dtype=_FLOAT)
    if (
        probabilities.ndim != 1
        or probabilities.size == 0
        or np.any(~np.isfinite(probabilities))
        or np.any(probabilities <= 0.0)
        or np.any(probabilities >= 1.0)
    ):
        raise GeneralizedGammaDomainError(
            "expected-shortfall probabilities must lie strictly inside (0, 1)"
        )
    mu_values, sigma_values, q = _location_arguments(mu, sigma, shape)
    if probabilities.shape != mu_values.shape:
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")

    result = np.full(probabilities.shape, np.inf, dtype=_FLOAT)
    exists = mean_exists(sigma_values, q)
    finite_rows = np.flatnonzero(exists)
    if finite_rows.size:
        log_loading, log_tail_ratio, log_quantile_ratio = _expected_shortfall_factors(
            probabilities[finite_rows], sigma_values[finite_rows], q[finite_rows]
        )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            result[finite_rows] = np.exp(mu_values[finite_rows] + log_loading + log_tail_ratio)
            quantile = np.exp(mu_values[finite_rows] + log_loading + log_quantile_ratio)
        certified = ~np.isnan(result[finite_rows]) & (result[finite_rows] >= quantile)
        if not np.all(certified):
            rows = finite_rows[~certified].tolist()
            raise GeneralizedGammaDomainError(
                "generalized gamma expected shortfall cannot be certified in float64 "
                f"for rows {rows}"
            )
    return readonly(result)


def generalized_gamma_expected_shortfall_from_mean(
    p: NDArray, mean: NDArray, sigma: NDArray, shape: NDArray
) -> NDArray[np.float64]:
    """Upper conditional first moment using an exactly supplied mean parameter."""
    probabilities = np.asarray(p, dtype=_FLOAT)
    if (
        probabilities.ndim != 1
        or probabilities.size == 0
        or np.any(~np.isfinite(probabilities))
        or np.any(probabilities <= 0.0)
        or np.any(probabilities >= 1.0)
    ):
        raise GeneralizedGammaDomainError(
            "expected-shortfall probabilities must lie strictly inside (0, 1)"
        )
    mean_values = _positive_vector(mean, name="mean")
    sigma_values = _positive_vector(sigma, name="sigma")
    q = _vector(shape, name="shape")
    if any(values.shape != mean_values.shape for values in (probabilities, sigma_values, q)):
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    if not np.all(mean_exists(sigma_values, q)):
        raise GeneralizedGammaMeanDomainError("generalized gamma mean does not exist for every row")

    _, log_tail_ratio, log_quantile_ratio = _expected_shortfall_factors(
        probabilities, sigma_values, q
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = mean_values * np.exp(log_tail_ratio)
        quantile = mean_values * np.exp(log_quantile_ratio)
    certified = ~np.isnan(result) & (result >= quantile)
    if not np.all(certified):
        rows = np.flatnonzero(~certified).tolist()
        raise GeneralizedGammaDomainError(
            f"generalized gamma expected shortfall cannot be certified in float64 for rows {rows}"
        )
    return readonly(result)


def _log_positive_ratio(
    numerator: NDArray[np.float64], denominator: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Log of a positive ratio, preserving both near-one and far-tail resolution."""
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        ratio = numerator / denominator
    result = np.empty_like(ratio)
    close = (ratio >= 0.5) & (ratio <= 1.5)
    relative = (numerator[close] - denominator[close]) / denominator[close]
    result[close] = np.log1p(relative)
    far = ~close
    result[far] = np.log(numerator[far]) - np.log(denominator[far])
    return result


def _size_biased_log_tail_ratio(
    probabilities: NDArray[np.float64],
    w: NDArray[np.float64],
    sigma: NDArray[np.float64],
    shape: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Log ``E[Y; Y > y_p] / ((1 - p) E[Y])`` at the standardised quantile ``w = w_p``.

    The size-biased law ``y f(y) / E[Y]`` is the generalized gamma at gamma shape
    ``kappa + sigma/Q`` (Stacy 1962), Prentice shape ``Q' = Q / sqrt(1 + sigma Q)``, with
    ``{Y > y_p} = {W' > (w_p - log1p(sigma Q)/Q) sqrt(1 + sigma Q)}``. Both tails use
    :func:`gg_log_tail_jets` (Temme's uniform expansion near ``Q = 0``), so nothing divides by
    ``Q``. A row whose ``w`` is NaN is NaN.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x = sigma * shape
        root = np.sqrt(1.0 + x)
        log_ratio_over_x = np.ones_like(x)
        nonzero = x != 0.0
        log_ratio_over_x[nonzero] = np.log1p(x[nonzero]) / x[nonzero]
        tilted_w = (w - sigma * log_ratio_over_x) * root
        log_share = gg_log_tail_jets(tilted_w, shape / root, upper=True, order=0)[0]
    return log_share - np.log1p(-probabilities)


def _band_log_tail_ratio(
    probabilities: NDArray[np.float64],
    log_quantile_ratio: NDArray[np.float64],
    sigma: NDArray[np.float64],
    shape: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Log ``E[Y; Y > y_p] / ((1 - p) E[Y])`` at a gamma root ``g`` below the smallest normal.

    There ``P(G < g) = g^k / Gamma(k + 1)`` to a relative ``g``, and so at the size-biased
    shape ``k (1 + sigma Q)``: the size-biased mass below the quantile is the mass times
    ``r = exp(log_quantile_ratio) / (1 + sigma Q)``.  For ``Q < 0``, ``{Y > y_p} = {G < g}``
    and the ratio is ``log r``; for ``Q > 0`` it is the complement's,
    ``log1p(-p expm1(log r) / (1 - p))``.  Both keep the ratio's gap to the quantile ratio
    however concentrated the law; ``1 + sigma Q`` is formed as in :func:`log_mean_loading`.
    """
    v = sigma * shape
    log_shift = np.log1p(v)
    near = v <= -0.5
    log_shift[near] = np.log(one_plus_product(sigma[near], shape[near]))
    log_r = log_quantile_ratio - log_shift
    positive = shape > 0.0
    level = probabilities[positive]
    log_r[positive] = np.log1p(-level * np.expm1(log_r[positive]) / (1.0 - level))
    return log_r


def _expected_shortfall_factors(
    probabilities: NDArray[np.float64],
    sigma: NDArray[np.float64],
    shape: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return log mean loading, tail ratio, and quantile-to-mean ratio."""
    log_loading = np.asarray(log_mean_loading(sigma, shape)[0])
    log_tail_ratio = np.empty_like(probabilities)
    log_quantile_ratio = np.empty_like(probabilities)
    log_survival = np.log1p(-probabilities)
    pending = np.ones(probabilities.shape, dtype=np.bool_)
    # Q = 0 is the log-normal itself, whose closed form below is exact.
    uniform_rows = np.flatnonzero((np.abs(shape) <= _UNIFORM_SHAPE) & (shape != 0.0))
    if uniform_rows.size:
        uniform_w = log_tail_quantile(probabilities[uniform_rows], shape[uniform_rows])
        uniform_log_tail_ratio = _size_biased_log_tail_ratio(
            probabilities[uniform_rows], uniform_w, sigma[uniform_rows], shape[uniform_rows]
        )
        resolved = np.isfinite(uniform_log_tail_ratio) & np.isfinite(uniform_w)
        rows = uniform_rows[resolved]
        log_tail_ratio[rows] = uniform_log_tail_ratio[resolved]
        log_quantile_ratio[rows] = sigma[rows] * uniform_w[resolved] - log_loading[rows]
        pending[rows] = False
    zero = pending & (np.abs(shape) < _ZERO_SHAPE)
    if np.any(zero):
        _, zero_log_tail_ratio, zero_log_quantile_ratio = log_normal_tail_log_factors(
            probabilities[zero], sigma[zero]
        )
        log_tail_ratio[zero] = zero_log_tail_ratio
        log_quantile_ratio[zero] = zero_log_quantile_ratio
    pending &= ~zero

    survival_all = 1.0 - probabilities
    survival_one = pending & (survival_all == 1.0)
    log_tail_ratio[survival_one] = 0.0
    boundary_rows = np.flatnonzero(survival_one)
    if boundary_rows.size:
        boundary_shape = shape[boundary_rows]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            boundary_kappa = 1.0 / (boundary_shape * boundary_shape)
        boundary_threshold = np.empty_like(boundary_kappa)
        positive_boundary = boundary_shape > 0.0
        if np.any(positive_boundary):
            boundary_threshold[positive_boundary] = special.gammaincinv(
                boundary_kappa[positive_boundary], probabilities[boundary_rows[positive_boundary]]
            )
        negative_boundary = ~positive_boundary
        if np.any(negative_boundary):
            boundary_threshold[negative_boundary] = special.gammainccinv(
                boundary_kappa[negative_boundary], probabilities[boundary_rows[negative_boundary]]
            )
        boundary_at_support = (positive_boundary & (boundary_threshold == 0.0)) | (
            negative_boundary & np.isposinf(boundary_threshold)
        )
        boundary_interior = np.isfinite(boundary_threshold) & (boundary_threshold > 0.0)
        boundary_resolved = boundary_at_support | boundary_interior
        if not np.all(boundary_resolved):
            rows = boundary_rows[~boundary_resolved].tolist()
            raise GeneralizedGammaDomainError(
                "generalized gamma expected shortfall cannot be certified in float64 "
                f"for rows {rows}"
            )
        log_quantile_ratio[boundary_rows[boundary_at_support]] = -np.inf
        if np.any(boundary_interior):
            interior_rows = boundary_rows[boundary_interior]
            log_quantile_ratio[interior_rows] = (
                sigma[interior_rows]
                * _log_positive_ratio(
                    boundary_threshold[boundary_interior], boundary_kappa[boundary_interior]
                )
                / boundary_shape[boundary_interior]
                - log_loading[interior_rows]
            )

    # Where the gamma root lies below the smallest normal float64, its incomplete gamma
    # inverse keeps too few bits, or is 0. There the quantile is :func:`standard_quantile`'s,
    # read from the root's leading term, and the tail ratio is read from the quantile ratio
    # (:func:`_band_log_tail_ratio`). The gamma's lower tail is p for Q > 0 and 1 - p for Q < 0.
    rest_rows = np.flatnonzero(pending & ~survival_one)
    rest_shape = shape[rest_rows]
    log_gamma_lower = np.where(
        rest_shape > 0.0, np.log(probabilities[rest_rows]), log_survival[rest_rows]
    )
    below_normal = small_gamma_log_inverse(1.0 / (rest_shape * rest_shape), log_gamma_lower)[0]
    band = rest_rows[below_normal]
    if band.size:
        band_w = standard_quantile(probabilities[band], shape[band])
        log_quantile_ratio[band] = sigma[band] * band_w - log_loading[band]
        log_tail_ratio[band] = _band_log_tail_ratio(
            probabilities[band], log_quantile_ratio[band], sigma[band], shape[band]
        )
        pending[band] = False

    active_rows = np.flatnonzero(pending & (~survival_one))
    if active_rows.size:
        active_shape = shape[active_rows]
        active_sigma = sigma[active_rows]
        survival = survival_all[active_rows]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            kappa = 1.0 / (active_shape * active_shape)
            shift = active_sigma / active_shape
            shifted_shape = kappa + shift
        threshold = np.empty_like(kappa)
        achieved_survival = np.empty_like(kappa)
        positive = active_shape > 0.0
        if np.any(positive):
            threshold[positive] = special.gammainccinv(kappa[positive], survival[positive])
            achieved_survival[positive] = special.gammaincc(kappa[positive], threshold[positive])
        negative = ~positive
        if np.any(negative):
            threshold[negative] = special.gammaincinv(kappa[negative], survival[negative])
            achieved_survival[negative] = special.gammainc(kappa[negative], threshold[negative])

        inverse_resolved = (
            np.isfinite(threshold)
            & (threshold > 0.0)
            & np.isfinite(achieved_survival)
            & (np.abs(achieved_survival - survival) <= _TAIL_INVERSE_RTOL * survival)
        )
        if not np.all(inverse_resolved):
            rows = active_rows[~inverse_resolved].tolist()
            raise GeneralizedGammaDomainError(
                "generalized gamma expected shortfall cannot be certified in float64 "
                f"for rows {rows}"
            )

        unit_recurrence = positive & (active_sigma == active_shape)
        generic = ~unit_recurrence
        with np.errstate(over="ignore", invalid="ignore"):
            represented_increment = shifted_shape - kappa
        increment_resolved = (
            np.isfinite(shifted_shape)
            & (shifted_shape > 0.0)
            & np.isfinite(shift)
            & (
                np.abs(represented_increment - shift)
                <= _SHIFT_INCREMENT_RTOL * np.maximum(1.0, np.abs(shift))
            )
        )
        increment_resolved[unit_recurrence] = True
        if not np.all(increment_resolved):
            rows = active_rows[~increment_resolved].tolist()
            raise GeneralizedGammaDomainError(
                "generalized gamma expected shortfall cannot be certified in float64 "
                f"for rows {rows}: the shifted gamma shape increment is unresolved"
            )

        active_log_tail_ratio = np.empty_like(survival)
        if np.any(unit_recurrence):
            log_increment = gamma_shape_plus_one_log_increment(
                kappa[unit_recurrence], threshold[unit_recurrence]
            )
            active_log_tail_ratio[unit_recurrence] = np.log1p(
                np.exp(log_increment - np.log(survival[unit_recurrence]))
            )

        if np.any(generic):
            generic_rows = np.flatnonzero(generic)
            moment_share = np.empty(generic_rows.size, dtype=_FLOAT)
            generic_positive = positive[generic_rows]
            if np.any(generic_positive):
                selected = generic_rows[generic_positive]
                moment_share[generic_positive] = special.gammaincc(
                    shifted_shape[selected], threshold[selected]
                )
            generic_negative = ~generic_positive
            if np.any(generic_negative):
                selected = generic_rows[generic_negative]
                moment_share[generic_negative] = special.gammainc(
                    shifted_shape[selected], threshold[selected]
                )
            moment_resolved = np.isfinite(moment_share) & (moment_share > 0.0)
            if not np.all(moment_resolved):
                rows = active_rows[generic_rows[~moment_resolved]].tolist()
                raise GeneralizedGammaDomainError(
                    "generalized gamma expected shortfall cannot be certified in float64 "
                    f"for rows {rows}"
                )
            active_log_tail_ratio[generic_rows] = (
                np.log(moment_share) - log_survival[active_rows[generic_rows]]
            )
        log_tail_ratio[active_rows] = active_log_tail_ratio

        log_threshold_ratio = _log_positive_ratio(threshold, kappa)
        log_quantile_ratio[active_rows] = (
            active_sigma * log_threshold_ratio / active_shape - log_loading[active_rows]
        )

    dominates_quantile = log_tail_ratio >= log_quantile_ratio
    if not np.all(dominates_quantile):
        rows = np.flatnonzero(~dominates_quantile).tolist()
        raise GeneralizedGammaDomainError(
            f"generalized gamma expected shortfall cannot be certified in float64 for rows {rows}"
        )
    return log_loading, log_tail_ratio, log_quantile_ratio


# ---------------------------------------------------------------- initialiser


class GeneralizedGammaInitializationWarning(UserWarning):
    """The log-moment start had to be clamped or shrunk to a supported point."""


_MAX_ABS_LOG_SKEW = 1.9


def _log_skew_of_shape(t: float) -> float:
    """``skew(log Y)`` for ``Q = t > 0``: ``psi''(k)/psi'(k)^1.5`` (negative, in (-2, 0))."""
    k = 1.0 / (t * t)
    return float(special.polygamma(2, k) / special.polygamma(1, k) ** 1.5)


def _shape_from_log_skewness(skew_z: float) -> tuple[float, bool]:
    """Invert the monotone log-skewness map; returns ``(Q, clamped)``."""
    clamped = abs(skew_z) > _MAX_ABS_LOG_SKEW
    if clamped:
        warnings.warn(
            f"sample log-skewness {skew_z:.3f} lies outside the generalized gamma range "
            f"(-2, 2); starting from the clamp {math.copysign(_MAX_ABS_LOG_SKEW, skew_z):+.1f}",
            GeneralizedGammaInitializationWarning,
            stacklevel=3,
        )
        skew_z = math.copysign(_MAX_ABS_LOG_SKEW, skew_z)
    if abs(skew_z) < 1.0e-6:
        return 0.0, clamped
    magnitude = optimize.brentq(
        lambda t: _log_skew_of_shape(t) + abs(skew_z), 1.0e-6, 50.0, xtol=1e-12
    )
    return -math.copysign(magnitude, skew_z), clamped  # Q > 0 gives negative log-skew


def _weighted_log_moments(
    y: NDArray[np.float64], weights: NDArray[np.float64]
) -> tuple[float, float, float]:
    """Weighted mean, variance and skewness of ``log y`` (weights as replication)."""
    z = np.log(y)
    total = float(np.sum(weights, dtype=_FLOAT))
    mean_z = float(np.sum(weights * z, dtype=_FLOAT) / total)
    centred = z - mean_z
    var_z = float(np.sum(weights * centred * centred, dtype=_FLOAT) / total)
    if var_z <= 0.0 or not math.isfinite(var_z):
        return mean_z, max(var_z, 1.0e-12), 0.0
    skew_z = float(np.sum(weights * centred**3, dtype=_FLOAT) / total / var_z**1.5)
    return mean_z, var_z, skew_z


def initialize_generalized_gamma(
    response: NDArray,
    mass: NDArray,
    *,
    parametrisation: Parametrisation,
    scale_floor: float,
) -> NDArray[np.float64]:
    """Constant start from the weighted log moments: skewness -> Q, variance -> sigma, mean -> mu.

    ``mass`` is the replication weight per row (ones under unit prior weights).
    Warns when the sample log-skewness is clamped into the family's ``(-2, 2)``
    range or when ``Q`` had to be shrunk toward zero for the mean form to start
    at a finite mean.
    """
    y = _positive_vector(response, name="response")
    weights = _positive_vector(mass, name="mass")
    if weights.shape != y.shape:
        raise GeneralizedGammaDomainError("generalized gamma row arrays must have the same shape")
    if parametrisation not in ("mean", "location"):
        raise GeneralizedGammaDomainError(f"unsupported parametrisation: {parametrisation!r}")
    mean_z, var_z, skew_z = _weighted_log_moments(y, weights)
    q, warned = _shape_from_log_skewness(skew_z)

    def sigma_mu(shape: float) -> tuple[float, float]:
        if abs(shape) < _ZERO_SHAPE:
            return math.sqrt(var_z), mean_z
        k = 1.0 / (shape * shape)
        sigma = abs(shape) * math.sqrt(var_z / float(special.polygamma(1, k)))
        expected_w = (float(stirling_remainder_d1(np.array([k]))[0]) - shape * shape / 2.0) / shape
        return sigma, mean_z - sigma * expected_w

    def floored_sigma_mu(shape: float) -> tuple[float, float]:
        """``sigma_mu`` with the scale floor applied inside the mean-existence loop.

        A floor applied afterwards could push a ``Q < 0`` start back into
        ``sigma |Q| >= 1``, where the mean is infinite.
        """
        sigma, mu = sigma_mu(shape)
        margin = max(1.0e-8, math.sqrt(np.finfo(_FLOAT).eps) * max(1.0, abs(mu)))
        return max(sigma, scale_floor + margin), mu

    sigma, mu = floored_sigma_mu(q)
    if parametrisation == "mean":
        shrunk = False
        while not bool(mean_exists(np.array([sigma]), np.array([q]))[0]):
            q *= 0.5
            sigma, mu = floored_sigma_mu(q)
            shrunk = True
        if shrunk and not warned:
            warnings.warn(
                "the log-moment start lies in the infinite-mean region; the shape was shrunk "
                "toward the log-normal so that the mean form starts at a finite mean",
                GeneralizedGammaInitializationWarning,
                stacklevel=2,
            )
        first = float(mean_of_location(np.array([mu]), np.array([sigma]), np.array([q]))[0])
    else:
        first = mu
    theta = np.column_stack((np.full(len(y), first), np.full(len(y), sigma), np.full(len(y), q)))
    return readonly(theta)


__all__ = [
    "GeneralizedGammaDomainError",
    "GeneralizedGammaInitializationWarning",
    "GeneralizedGammaMeanDomainError",
    "GeneralizedGammaRangeError",
    "GeneralizedGammaKernelEvaluation",
    "LARGE_GAMMA_SHAPE",
    "generalized_gamma_cdf",
    "generalized_gamma_expected_shortfall",
    "generalized_gamma_expected_shortfall_from_mean",
    "generalized_gamma_quantile",
    "initialize_generalized_gamma",
    "location_expected_information",
    "location_of_mean",
    "location_rows",
    "location_third_fourth",
    "log_mean_loading",
    "log_tail_cdf",
    "log_tail_quantile",
    "mean_exists",
    "mean_expected_information",
    "mean_of_location",
    "mean_rows",
    "mean_location_map",
    "mean_third_fourth",
    "Parametrisation",
    "series_e1",
    "series_l1",
    "series_l1_d1",
    "series_l2",
    "series_m3",
    "series_m3_d1",
    "series_r2",
    "series_t3",
    "series_t3_d1",
    "series_u2",
    "standard_quantile",
    "stirling_remainder",
    "stirling_remainder_d1",
    "stirling_remainder_d2",
    "stirling_remainder_d4",
]
