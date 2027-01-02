"""Serial strict-IEEE Numba core for the internal Tweedie LSS point kernel."""

from __future__ import annotations

import math

import numpy as np
import numpy.random
from numba import njit  # type: ignore[import-untyped]
from numpy.typing import NDArray

import superglm.distributional.kernels._fourth_generated as _generated
from superglm.distributional.kernels._severity_primitives import (
    polygamma_0123 as _polygamma_0123,
)

# Status codes are int64 values, not Python ints: numba would type each Python
# int constant as its own literal and compile a helper specialisation per code.
KERNEL_OK = np.int64(0)
KERNEL_MODE_RATIO = np.int64(1)
KERNEL_MODE_RANGE = np.int64(2)
KERNEL_MODE_BRACKET = np.int64(3)
KERNEL_MAX_TERMS = np.int64(4)
KERNEL_WINDOW_RANGE = np.int64(5)
KERNEL_UPPER_RATIO = np.int64(6)
KERNEL_LOWER_RATIO = np.int64(7)
KERNEL_PEAK = np.int64(8)
KERNEL_MASS = np.int64(9)
KERNEL_SCORE_MOMENTS = np.int64(10)
KERNEL_HESSIAN_MOMENTS = np.int64(11)
KERNEL_MEAN_SCORE_SCALE = np.int64(12)
KERNEL_MEAN_SCORE = np.int64(13)
KERNEL_MEAN_HESSIAN_SCALE = np.int64(14)
KERNEL_MEAN_HESSIAN = np.int64(15)
KERNEL_ZERO_RATE = np.int64(16)
KERNEL_CANONICAL_SCALE = np.int64(17)
KERNEL_SERIES_BASE = np.int64(18)
KERNEL_ROW_VALUE = np.int64(19)
KERNEL_ROW_SCORE = np.int64(20)
KERNEL_ROW_DERIVATIVES = np.int64(21)
KERNEL_COMPLETE_VALUE = np.int64(22)
KERNEL_COMPLETE_SCORE = np.int64(23)
KERNEL_COMPLETE_HESSIAN = np.int64(24)
KERNEL_REQUIRED_WORK = np.int64(25)

# The integers compiled helpers pass between them: int from Python callers,
# int64 for the status codes, counts and indices formed inside.
type _Int = int | np.int64

_MAX_SAFE_MODE = 2**52
_ZERO_TERMS = np.int64(0)
_BERNOULLI = (
    1.0,
    -0.5,
    1.0 / 6.0,
    0.0,
    -1.0 / 30.0,
    0.0,
    1.0 / 42.0,
    0.0,
    -1.0 / 30.0,
    0.0,
    5.0 / 66.0,
    0.0,
)


# Keep these two small special-function dependencies in this module.  Numba's
# on-disk cache does not invalidate a cached caller when an imported compiled
# callee changes in another file.
@njit(cache=True, nogil=True)
def _digamma_positive(value: float) -> float:
    """Return digamma(value) for a finite positive scalar."""
    if not math.isfinite(value) or value <= 0.0:
        return math.nan
    result = 0.0
    x = value
    while x < 12.0:
        result -= 1.0 / x
        x += 1.0
    inverse = 1.0 / x
    inverse_squared = inverse * inverse
    correction = inverse_squared * (
        1.0 / 12.0
        - inverse_squared
        * (
            1.0 / 120.0
            - inverse_squared
            * (
                1.0 / 252.0
                - inverse_squared
                * (
                    1.0 / 240.0
                    - inverse_squared * (5.0 / 660.0 - inverse_squared * (691.0 / 32760.0))
                )
            )
        )
    )
    return result + math.log(x) - 0.5 * inverse - correction


@njit(cache=True, nogil=True)
def _digamma_trigamma_positive(value: float) -> tuple[float, float]:
    """Return digamma(value) and trigamma(value) with one recurrence."""
    if not math.isfinite(value) or value <= 0.0:
        return math.nan, math.nan
    digamma_result = 0.0
    trigamma_result = 0.0
    x = value
    while x < 12.0:
        inverse = 1.0 / x
        digamma_result -= inverse
        trigamma_result += 1.0 / (x * x)
        x += 1.0

    inverse = 1.0 / x
    inverse_squared = inverse * inverse
    digamma_correction = inverse_squared * (
        1.0 / 12.0
        - inverse_squared
        * (
            1.0 / 120.0
            - inverse_squared
            * (
                1.0 / 252.0
                - inverse_squared
                * (
                    1.0 / 240.0
                    - inverse_squared * (5.0 / 660.0 - inverse_squared * (691.0 / 32760.0))
                )
            )
        )
    )
    digamma = digamma_result + math.log(x) - 0.5 * inverse - digamma_correction

    trigamma_tail = inverse + 0.5 * inverse_squared
    trigamma_tail += (
        inverse
        * inverse_squared
        * (
            1.0 / 6.0
            - inverse_squared
            * (
                1.0 / 30.0
                - inverse_squared
                * (
                    1.0 / 42.0
                    - inverse_squared
                    * (
                        1.0 / 30.0
                        - inverse_squared * (5.0 / 66.0 - inverse_squared * (691.0 / 2730.0))
                    )
                )
            )
        )
    )
    return digamma, trigamma_result + trigamma_tail


@njit(cache=True, nogil=True)
def _compensated_add(total: float, correction: float, value: float) -> tuple[float, float]:
    updated = total + value
    if abs(total) >= abs(value):
        correction += (total - updated) + value
    else:
        correction += (value - updated) + total
    return updated, correction


@njit(cache=True, nogil=True)
def _sum2(first: float, second: float) -> float:
    total, correction = _compensated_add(0.0, 0.0, first)
    total, correction = _compensated_add(total, correction, second)
    return total + correction


@njit(cache=True, nogil=True)
def _sum3(first: float, second: float, third: float) -> float:
    total, correction = _compensated_add(0.0, 0.0, first)
    total, correction = _compensated_add(total, correction, second)
    total, correction = _compensated_add(total, correction, third)
    return total + correction


@njit(cache=True, nogil=True)
def _bernoulli_polynomial(order: int, value: float) -> float:
    total = 0.0
    correction = 0.0
    binomial = 1.0
    for index in range(order + 1):
        term = binomial * _BERNOULLI[index] * value ** (order - index)
        total, correction = _compensated_add(total, correction, term)
        if index < order:
            binomial *= float(order - index) / float(index + 1)
    return total + correction


@njit(cache=True, nogil=True)
def _fill_log_gamma_increment_coefficients(alpha: float, coefficients: NDArray[np.float64]) -> None:
    for order in range(1, 11):
        sign = 1.0 if order % 2 == 1 else -1.0
        coefficients[order - 1] = (
            sign
            * (_bernoulli_polynomial(order + 1, alpha) - _BERNOULLI[order + 1])
            / float(order * (order + 1))
        )


@njit(cache=True, nogil=True)
def _log_gamma_increment(
    x: float,
    alpha: float,
    coefficients: NDArray[np.float64],
) -> float:
    integer_alpha = int(alpha)
    if alpha == float(integer_alpha) and 1 <= integer_alpha <= 32:
        total = 0.0
        correction = 0.0
        for offset in range(integer_alpha):
            total, correction = _compensated_add(
                total,
                correction,
                math.log(x + float(offset)),
            )
        return total + correction
    if x < 4096.0:
        return math.lgamma(x + alpha) - math.lgamma(x)
    if math.isnan(coefficients[0]):
        _fill_log_gamma_increment_coefficients(alpha, coefficients)
    inverse = 1.0 / x
    power_value = inverse
    correction = 0.0
    for index in range(10):
        correction += coefficients[index] * power_value
        power_value *= inverse
    return alpha * math.log(x) + correction


@njit(cache=True, nogil=True)
def _log_adjacent_ratio(
    j: _Int,
    zeta: float,
    alpha: float,
    coefficients: NDArray[np.float64],
) -> float:
    increment = _log_gamma_increment(alpha * float(j), alpha, coefficients)
    return zeta - math.log(float(j + 1)) - increment


@njit(cache=True, nogil=True)
def _locate_series_mode(
    zeta: float,
    alpha: float,
    coefficients: NDArray[np.float64],
) -> tuple[_Int, _Int, float, float]:
    first = _log_adjacent_ratio(np.int64(1), zeta, alpha, coefficients)
    if not math.isfinite(first):
        return KERNEL_MODE_RATIO, 0, math.nan, math.nan
    if first <= 0.0:
        return KERNEL_OK, 1, math.nan, first

    # int64 seeds, not literals: one specialisation of _log_adjacent_ratio.
    lower = np.int64(1)
    upper = np.int64(2)
    while True:
        ratio = _log_adjacent_ratio(upper, zeta, alpha, coefficients)
        if not math.isfinite(ratio):
            return KERNEL_MODE_RATIO, 0, math.nan, math.nan
        if ratio <= 0.0:
            break
        if upper >= _MAX_SAFE_MODE:
            return KERNEL_MODE_RANGE, 0, math.nan, math.nan
        lower = upper
        upper = min(2 * upper, _MAX_SAFE_MODE)

    while upper - lower > 1:
        midpoint = lower + (upper - lower) // 2
        ratio = _log_adjacent_ratio(midpoint, zeta, alpha, coefficients)
        if not math.isfinite(ratio):
            return KERNEL_MODE_RATIO, 0, math.nan, math.nan
        if ratio > 0.0:
            lower = midpoint
        else:
            upper = midpoint

    before = _log_adjacent_ratio(upper - 1, zeta, alpha, coefficients)
    after = _log_adjacent_ratio(upper, zeta, alpha, coefficients)
    if before <= 0.0 or after > 0.0:
        return KERNEL_MODE_BRACKET, 0, math.nan, math.nan
    return KERNEL_OK, upper, before, after


@njit(cache=True, nogil=True)
def _term_derivative_channels(
    j: _Int,
    zeta_p: float,
    zeta_pp: float,
    inverse_r: float,
    derivative_order: _Int,
) -> tuple[float, float, float, float]:
    j_float = float(j)
    q_rho = -j_float * inverse_r
    aj = (inverse_r - 1.0) * j_float
    inverse_r2 = inverse_r * inverse_r
    if derivative_order == 1:
        digamma = _digamma_positive(aj)
        q_p = j_float * (zeta_p + digamma * inverse_r2)
        return q_rho, q_p, math.nan, math.nan
    digamma, trigamma = _digamma_trigamma_positive(aj)
    q_p = j_float * (zeta_p + digamma * inverse_r2)
    inverse_r3 = inverse_r2 * inverse_r
    q_rho_p = j_float * inverse_r2
    q_pp = (
        j_float * zeta_pp
        - j_float * j_float * trigamma * inverse_r2 * inverse_r2
        - 2.0 * j_float * digamma * inverse_r3
    )
    return q_rho, q_p, q_rho_p, q_pp


# Series tuples are (status, log_sum, mean_q_rho, mean_q_p, mean_q_rho_p,
# mean_q_pp, variance_q_rho, covariance_q_rho_p, variance_q_p, terms).
@njit(cache=True, nogil=True)
def _series_failure(status: _Int, terms: _Int):
    return (
        status,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        terms,
    )


@njit(cache=True, nogil=True)
def _series_summary(
    zeta: float,
    zeta_p: float,
    zeta_pp: float,
    inverse_r: float,
    alpha: float,
    derivative_order: _Int,
    max_terms: _Int,
    log_cutoff: float,
    coefficients: NDArray[np.float64],
):
    coefficients[0] = math.nan  # Lazy scratch, reset for this row's alpha.
    status, mode, mode_lower_ratio, mode_upper_ratio = _locate_series_mode(
        zeta,
        alpha,
        coefficients,
    )
    if status != KERNEL_OK:
        return _series_failure(status, _ZERO_TERMS)
    terms = np.int64(1)

    mode_float = float(mode)
    peak = mode_float * zeta - math.lgamma(mode_float + 1.0) - math.lgamma(alpha * mode_float)
    if not math.isfinite(peak):
        return _series_failure(KERNEL_PEAK, terms)

    # Refuse series needing more than ``max_terms`` before summing. Adjacent log-term ratios are
    # convex in the index, so the trapezium upper-bounds the log drop over ``half`` steps below
    # the mode and over ``half - 1`` steps above it. Below ``log_cutoff``, the upper side needs at
    # least ``half`` terms and (with ``mode > max_terms - half``) the total exceeds ``max_terms``.
    half = max_terms // 2
    if mode > max_terms - half:
        below = mode_lower_ratio + _log_adjacent_ratio(mode - half, zeta, alpha, coefficients)
        if 0.5 * float(half) * below < (1.0 - 1e-6) * log_cutoff:
            return _series_failure(KERNEL_MAX_TERMS, _ZERO_TERMS)

    mass = 1.0
    anchor_rho = math.nan
    anchor_p = math.nan
    anchor_rho_p = math.nan
    anchor_pp = math.nan
    mean_delta_rho = math.nan
    mean_delta_p = math.nan
    mean_delta_rho_p = math.nan
    mean_delta_pp = math.nan
    variance_rho_mass = math.nan
    covariance_mass = math.nan
    variance_p_mass = math.nan
    if derivative_order >= 1:
        anchor_rho, anchor_p, anchor_rho_p, anchor_pp = _term_derivative_channels(
            mode,
            zeta_p,
            zeta_pp,
            inverse_r,
            derivative_order,
        )
        mean_delta_rho = 0.0
        mean_delta_p = 0.0
        mean_delta_rho_p = 0.0
        mean_delta_pp = 0.0
        variance_rho_mass = 0.0
        covariance_mass = 0.0
        variance_p_mass = 0.0

    relative_log = 0.0
    current = mode
    while current > 1:
        if terms >= max_terms:
            return _series_failure(KERNEL_MAX_TERMS, _ZERO_TERMS)
        if current == mode:
            ratio_value = mode_lower_ratio
        else:
            ratio_value = _log_adjacent_ratio(current - 1, zeta, alpha, coefficients)
        if not math.isfinite(ratio_value) or ratio_value <= 0.0:
            return _series_failure(KERNEL_LOWER_RATIO, _ZERO_TERMS)
        relative_log -= ratio_value
        current -= 1
        terms += 1
        relative = math.exp(relative_log)
        new_mass = mass + relative
        if derivative_order >= 1:
            q_rho, q_p, q_rho_p, q_pp = _term_derivative_channels(
                current,
                zeta_p,
                zeta_pp,
                inverse_r,
                derivative_order,
            )
            ratio = relative / new_mass
            centered_rho = q_rho - anchor_rho
            centered_p = q_p - anchor_p
            delta_rho = centered_rho - mean_delta_rho
            delta_p = centered_p - mean_delta_p
            mean_delta_rho += ratio * delta_rho
            mean_delta_p += ratio * delta_p
            if derivative_order == 2:
                variance_rho_mass += relative * delta_rho * (centered_rho - mean_delta_rho)
                covariance_mass += relative * delta_rho * (centered_p - mean_delta_p)
                variance_p_mass += relative * delta_p * (centered_p - mean_delta_p)
                mean_delta_rho_p += ratio * ((q_rho_p - anchor_rho_p) - mean_delta_rho_p)
                mean_delta_pp += ratio * ((q_pp - anchor_pp) - mean_delta_pp)
        mass = new_mass
        if relative_log <= -log_cutoff:
            break

    relative_log = 0.0
    current = mode
    while True:
        if terms >= max_terms:
            return _series_failure(KERNEL_MAX_TERMS, _ZERO_TERMS)
        if current >= _MAX_SAFE_MODE:
            return _series_failure(KERNEL_WINDOW_RANGE, _ZERO_TERMS)
        if current == mode:
            ratio_value = mode_upper_ratio
        else:
            ratio_value = _log_adjacent_ratio(current, zeta, alpha, coefficients)
        if not math.isfinite(ratio_value) or ratio_value > 0.0:
            return _series_failure(KERNEL_UPPER_RATIO, _ZERO_TERMS)
        relative_log += ratio_value
        current += 1
        terms += 1
        relative = math.exp(relative_log)
        new_mass = mass + relative
        if derivative_order >= 1:
            q_rho, q_p, q_rho_p, q_pp = _term_derivative_channels(
                current,
                zeta_p,
                zeta_pp,
                inverse_r,
                derivative_order,
            )
            ratio = relative / new_mass
            centered_rho = q_rho - anchor_rho
            centered_p = q_p - anchor_p
            delta_rho = centered_rho - mean_delta_rho
            delta_p = centered_p - mean_delta_p
            mean_delta_rho += ratio * delta_rho
            mean_delta_p += ratio * delta_p
            if derivative_order == 2:
                variance_rho_mass += relative * delta_rho * (centered_rho - mean_delta_rho)
                covariance_mass += relative * delta_rho * (centered_p - mean_delta_p)
                variance_p_mass += relative * delta_p * (centered_p - mean_delta_p)
                mean_delta_rho_p += ratio * ((q_rho_p - anchor_rho_p) - mean_delta_rho_p)
                mean_delta_pp += ratio * ((q_pp - anchor_pp) - mean_delta_pp)
        mass = new_mass
        if relative_log <= -log_cutoff:
            break

    if not math.isfinite(mass) or mass <= 0.0:
        return _series_failure(KERNEL_MASS, terms)
    log_sum = peak + math.log(mass)
    if derivative_order == 0:
        return (
            KERNEL_OK,
            log_sum,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            terms,
        )

    mean_rho = _sum2(anchor_rho, mean_delta_rho)
    mean_p = _sum2(anchor_p, mean_delta_p)
    if not math.isfinite(mean_rho) or not math.isfinite(mean_p):
        return _series_failure(KERNEL_SCORE_MOMENTS, terms)
    if derivative_order == 1:
        return (
            KERNEL_OK,
            log_sum,
            mean_rho,
            mean_p,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            terms,
        )

    variance_rho = variance_rho_mass / mass
    covariance = covariance_mass / mass
    variance_p = variance_p_mass / mass
    mean_rho_p = _sum2(anchor_rho_p, mean_delta_rho_p)
    mean_pp = _sum2(anchor_pp, mean_delta_pp)
    if not (
        math.isfinite(mean_rho_p)
        and math.isfinite(mean_pp)
        and math.isfinite(variance_rho)
        and math.isfinite(covariance)
        and math.isfinite(variance_p)
    ):
        return _series_failure(KERNEL_HESSIAN_MOMENTS, terms)
    return (
        KERNEL_OK,
        log_sum,
        mean_rho,
        mean_p,
        mean_rho_p,
        mean_pp,
        variance_rho,
        covariance,
        variance_p,
        terms,
    )


@njit(cache=True, nogil=True)
def _mean_score_channel(y: float, mean: float, rho: float, power: float) -> tuple[_Int, float]:
    exponent = -rho - power * math.log(mean)
    scale = math.exp(exponent)
    if not math.isfinite(scale):
        if math.isfinite(exponent):
            return KERNEL_REQUIRED_WORK, math.nan
        return KERNEL_MEAN_SCORE_SCALE, math.nan
    if scale == 0.0:
        return KERNEL_MEAN_SCORE_SCALE, math.nan
    score = (y - mean) * scale
    if not math.isfinite(score):
        return KERNEL_MEAN_SCORE, math.nan
    return KERNEL_OK, score


@njit(cache=True, nogil=True)
def _mean_hessian_channel(
    y: float,
    mean: float,
    rho: float,
    power: float,
) -> tuple[_Int, float]:
    exponent = -rho - (power + 1.0) * math.log(mean)
    scale = math.exp(exponent)
    if not math.isfinite(scale):
        if math.isfinite(exponent):
            return KERNEL_REQUIRED_WORK, math.nan
        return KERNEL_MEAN_HESSIAN_SCALE, math.nan
    if scale == 0.0:
        return KERNEL_MEAN_HESSIAN_SCALE, math.nan
    numerator = _sum2((power - 1.0) * mean, -power * y)
    hessian = numerator * scale
    if not math.isfinite(hessian):
        return KERNEL_MEAN_HESSIAN, math.nan
    return KERNEL_OK, hessian


# Row tuples are status, value, score (mu, phi, p), packed Hessian
# (mu-mu, mu-phi, mu-p, phi-phi, phi-p, p-p), then terms.
@njit(cache=True, nogil=True)
def _row_failure(status: _Int):
    return (
        status,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        0,
    )


@njit(cache=True, nogil=True)
def _natural_scale_hessian(hessian_log_scale: float, score_log_scale: float, scale: float):
    """Apply (H_log-scale - s_log-scale)/scale² without losing the square."""
    difference = hessian_log_scale - score_log_scale
    scale_squared = scale * scale
    if (
        math.isfinite(scale_squared)
        and scale_squared >= np.finfo(np.float64).tiny
        and math.isfinite(difference)
    ):
        return difference / scale_squared
    if math.isfinite(difference):
        return (difference / scale) / scale
    return (hessian_log_scale / scale) / scale - (score_log_scale / scale) / scale


@njit(cache=True, nogil=True)
def _zero_row(
    mean: float,
    modeled_phi: float,
    power: float,
    rho: float,
    derivative_order: _Int,
):
    log_mean = math.log(mean)
    s = 2.0 - power
    h = s * log_mean - rho - math.log(s)
    lam = math.exp(h)
    if not math.isfinite(lam):
        if math.isfinite(h):
            return _row_failure(KERNEL_REQUIRED_WORK)
        return _row_failure(KERNEL_ZERO_RATE)
    if lam == 0.0:
        return _row_failure(KERNEL_ZERO_RATE)
    value = -lam
    if derivative_order == 0:
        return (
            KERNEL_OK,
            value,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            0,
        )

    status, mean_score = _mean_score_channel(0.0, mean, rho, power)
    if status != KERNEL_OK:
        return _row_failure(status)
    score_rho = lam
    score_p = lam * (log_mean - 1.0 / s)
    score_phi = score_rho / modeled_phi
    if derivative_order == 1:
        return (
            KERNEL_OK,
            value,
            mean_score,
            score_phi,
            score_p,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            0,
        )

    status, mean_hessian = _mean_hessian_channel(0.0, mean, rho, power)
    if status != KERNEL_OK:
        return _row_failure(status)
    hessian_rho_rho = -lam
    hessian_rho_p = lam * (1.0 / s - log_mean)
    hessian_pp = -lam * (1.0 / (s * s) + (-log_mean + 1.0 / s) ** 2)
    hessian_mu_phi = -mean_score / modeled_phi
    hessian_mu_p = -log_mean * mean_score
    hessian_phi_phi = _natural_scale_hessian(hessian_rho_rho, score_rho, modeled_phi)
    if modeled_phi * modeled_phi == 0.0 and not math.isfinite(hessian_phi_phi):
        return _row_failure(KERNEL_REQUIRED_WORK)
    hessian_phi_p = hessian_rho_p / modeled_phi
    return (
        KERNEL_OK,
        value,
        mean_score,
        score_phi,
        score_p,
        mean_hessian,
        hessian_mu_phi,
        hessian_mu_p,
        hessian_phi_phi,
        hessian_phi_p,
        hessian_pp,
        0,
    )


@njit(cache=True, nogil=True)
def _positive_row(
    y: float,
    mean: float,
    modeled_phi: float,
    power: float,
    rho: float,
    derivative_order: _Int,
    max_terms: _Int,
    log_cutoff: float,
    coefficients: NDArray[np.float64],
):
    log_y = math.log(y)
    log_mean = math.log(mean)
    r = power - 1.0
    s = 2.0 - power
    inverse_r = 1.0 / r
    inverse_s = 1.0 / s
    alpha = s * inverse_r

    a_exponent = -r * log_mean
    c_exponent = s * log_mean
    f_exponent = -rho
    a_scale = math.exp(a_exponent)
    a_term = y * a_scale
    c_term = math.exp(c_exponent)
    f_term = math.exp(f_exponent)
    if not (
        math.isfinite(a_term)
        and a_term > 0.0
        and math.isfinite(c_term)
        and c_term > 0.0
        and math.isfinite(f_term)
        and f_term > 0.0
    ):
        if (
            (math.isfinite(a_exponent) and math.isinf(a_scale))
            or (math.isfinite(c_exponent) and math.isinf(c_term))
            or (math.isfinite(f_exponent) and math.isinf(f_term))
        ):
            return _row_failure(KERNEL_REQUIRED_WORK)
        return _row_failure(KERNEL_CANONICAL_SCALE)
    canonical = _sum2(-a_term * inverse_r, -c_term * inverse_s)
    b_value = f_term * canonical

    zeta = alpha * (log_y - math.log(r)) - math.log(s) - rho * inverse_r
    zeta_p = math.nan
    zeta_pp = math.nan
    if derivative_order >= 1:
        d_value = math.log(r) - log_y + rho
        zeta_p = (d_value - s) * inverse_r * inverse_r + inverse_s
        if derivative_order == 2:
            zeta_pp = (
                -2.0 * d_value + 2.0 + s
            ) * inverse_r * inverse_r * inverse_r + inverse_s * inverse_s
    if not math.isfinite(b_value) or not math.isfinite(zeta):
        return _row_failure(KERNEL_SERIES_BASE)
    if derivative_order >= 1 and not math.isfinite(zeta_p):
        return _row_failure(KERNEL_SERIES_BASE)
    if derivative_order == 2 and not math.isfinite(zeta_pp):
        return _row_failure(KERNEL_SERIES_BASE)

    summary = _series_summary(
        zeta,
        zeta_p,
        zeta_pp,
        inverse_r,
        alpha,
        derivative_order,
        max_terms,
        log_cutoff,
        coefficients,
    )
    status = summary[0]
    if status != KERNEL_OK:
        return _row_failure(status)
    log_sum = summary[1]
    mean_q_rho = summary[2]
    mean_q_p = summary[3]
    mean_q_rho_p = summary[4]
    mean_q_pp = summary[5]
    variance_q_rho = summary[6]
    covariance_q_rho_p = summary[7]
    variance_q_p = summary[8]
    terms = summary[9]

    value = _sum3(b_value, -log_y, log_sum)
    if not math.isfinite(value):
        return _row_failure(KERNEL_ROW_VALUE)
    if derivative_order == 0:
        return (
            KERNEL_OK,
            value,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            terms,
        )

    inverse_r2 = inverse_r * inverse_r
    canonical_p = _sum2(
        a_term * (log_mean * inverse_r + inverse_r2),
        c_term * (log_mean * inverse_s - inverse_s * inverse_s),
    )
    b_p = f_term * canonical_p
    score_rho = _sum2(-b_value, mean_q_rho)
    score_p = _sum2(b_p, mean_q_p)
    status, mean_score = _mean_score_channel(y, mean, rho, power)
    if status != KERNEL_OK:
        return _row_failure(status)
    score_phi = score_rho / modeled_phi
    if derivative_order == 1:
        if not (math.isfinite(mean_score) and math.isfinite(score_phi) and math.isfinite(score_p)):
            return _row_failure(KERNEL_ROW_SCORE)
        return (
            KERNEL_OK,
            value,
            mean_score,
            score_phi,
            score_p,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            terms,
        )

    inverse_r3 = inverse_r2 * inverse_r
    canonical_pp = _sum2(
        a_term
        * (-log_mean * log_mean * inverse_r - 2.0 * log_mean * inverse_r2 - 2.0 * inverse_r3),
        c_term
        * (
            -log_mean * log_mean * inverse_s
            + 2.0 * log_mean * inverse_s * inverse_s
            - 2.0 * inverse_s * inverse_s * inverse_s
        ),
    )
    b_pp = f_term * canonical_pp
    status, mean_hessian = _mean_hessian_channel(y, mean, rho, power)
    if status != KERNEL_OK:
        return _row_failure(status)
    hessian_rho_rho = _sum2(b_value, variance_q_rho)
    hessian_rho_p = _sum3(-b_p, mean_q_rho_p, covariance_q_rho_p)
    hessian_pp = _sum3(b_pp, mean_q_pp, variance_q_p)
    hessian_mu_phi = -mean_score / modeled_phi
    hessian_mu_p = -log_mean * mean_score
    hessian_phi_phi = _natural_scale_hessian(hessian_rho_rho, score_rho, modeled_phi)
    if modeled_phi * modeled_phi == 0.0 and not math.isfinite(hessian_phi_phi):
        return _row_failure(KERNEL_REQUIRED_WORK)
    hessian_phi_p = hessian_rho_p / modeled_phi
    if not (
        math.isfinite(mean_score)
        and math.isfinite(score_phi)
        and math.isfinite(score_p)
        and math.isfinite(mean_hessian)
        and math.isfinite(hessian_mu_phi)
        and math.isfinite(hessian_mu_p)
        and math.isfinite(hessian_phi_phi)
        and math.isfinite(hessian_phi_p)
        and math.isfinite(hessian_pp)
    ):
        return _row_failure(KERNEL_ROW_DERIVATIVES)
    return (
        KERNEL_OK,
        value,
        mean_score,
        score_phi,
        score_p,
        mean_hessian,
        hessian_mu_phi,
        hessian_mu_p,
        hessian_phi_phi,
        hessian_phi_p,
        hessian_pp,
        terms,
    )


@njit(cache=True, nogil=True)
def _evaluate_tweedie_batch_row(
    y: NDArray[np.float64],
    mean: NDArray[np.float64],
    dispersion: NDArray[np.float64],
    power: NDArray[np.float64],
    weight: NDArray[np.float64],
    weight_mode: _Int,
    derivative_order: _Int,
    max_terms: _Int,
    log_cutoff: float,
    row: _Int,
    values: NDArray[np.float64],
    scores: NDArray[np.float64],
    hessians: NDArray[np.float64],
    terms: NDArray[np.int64],
) -> _Int:
    response = y[row]
    modeled_mean = mean[row]
    modeled_phi = dispersion[row]
    modeled_power = power[row]
    row_weight = weight[row]
    rho = math.log(modeled_phi)
    multiplier = 1.0
    if weight_mode == 0:
        rho -= math.log(row_weight)
    else:
        multiplier = row_weight

    if response == 0.0:
        evaluated = _zero_row(
            modeled_mean,
            modeled_phi,
            modeled_power,
            rho,
            derivative_order,
        )
    else:
        coefficients = np.empty(10, dtype=np.float64)
        evaluated = _positive_row(
            response,
            modeled_mean,
            modeled_phi,
            modeled_power,
            rho,
            derivative_order,
            max_terms,
            log_cutoff,
            coefficients,
        )
    status = evaluated[0]
    if status != KERNEL_OK:
        return status

    values[row] = multiplier * evaluated[1]
    terms[row] = evaluated[11]
    if derivative_order >= 1:
        scores[row, 0] = multiplier * evaluated[2]
        scores[row, 1] = multiplier * evaluated[3]
        scores[row, 2] = multiplier * evaluated[4]
    if derivative_order == 2:
        hessians[row, 0] = multiplier * evaluated[5]
        hessians[row, 1] = multiplier * evaluated[6]
        hessians[row, 2] = multiplier * evaluated[7]
        hessians[row, 3] = multiplier * evaluated[8]
        hessians[row, 4] = multiplier * evaluated[9]
        hessians[row, 5] = multiplier * evaluated[10]
    return KERNEL_OK


@njit(cache=True, nogil=True)
def _complete_batch_status(
    values: NDArray[np.float64],
    scores: NDArray[np.float64],
    hessians: NDArray[np.float64],
    derivative_order: _Int,
) -> _Int:
    if not np.all(np.isfinite(values)):
        return KERNEL_COMPLETE_VALUE
    if derivative_order >= 1 and not np.all(np.isfinite(scores)):
        return KERNEL_COMPLETE_SCORE
    if derivative_order == 2 and not np.all(np.isfinite(hessians)):
        return KERNEL_COMPLETE_HESSIAN
    return KERNEL_OK


# Row kernels below are serial and release the GIL; ``pooled_row_blocks`` runs
# them over fixed row blocks, and each row writes only its own outputs.
@njit(cache=True, nogil=True)
def _evaluate_tweedie_batch_rows(
    y: NDArray[np.float64],
    mean: NDArray[np.float64],
    dispersion: NDArray[np.float64],
    power: NDArray[np.float64],
    weight: NDArray[np.float64],
    weight_mode: _Int,
    derivative_order: _Int,
    max_terms: _Int,
    log_cutoff: float,
    start: _Int,
    stop: _Int,
    values: NDArray[np.float64],
    scores: NDArray[np.float64],
    hessians: NDArray[np.float64],
    terms: NDArray[np.int64],
):
    """Rows ``start..stop`` of a validated batch into its outputs: ``(status, failing row)``.

    The rows run in order and stop at the first that fails, ``(KERNEL_OK, -1)``
    when none does.
    """
    for row in range(start, stop):
        status = _evaluate_tweedie_batch_row(
            y,
            mean,
            dispersion,
            power,
            weight,
            weight_mode,
            derivative_order,
            max_terms,
            log_cutoff,
            row,
            values,
            scores,
            hessians,
            terms,
        )
        if status != KERNEL_OK:
            return status, row
    return KERNEL_OK, np.int64(-1)


# ---------------------------------------------------------------- predictor coordinates
#
# A fit reads a row's derivatives on its predictors, never on the mean, dispersion
# or power, so these rows go straight there. With s = 2 - p the zero atom is
# lam = w exp(s eta_mu - eta_phi) / s, and every channel is lam times a polynomial
# in eta_mu: one exponential, where the natural route rounds through the mean and
# dispersion and back. The positive rows keep their series and apply the chain rule.

# Predictors within this of zero stay in range through every product the natural
# route forms, so its checks cannot refuse such a zero row; weights are held to the
# same range once per fit. A row outside it declines the pass to the natural route.
_ZERO_ROW_WINDOW = 100.0
_CHAIN_TINY = float(np.finfo(np.float64).tiny)
_CHAIN_UPPER = float(np.finfo(np.float64).max) / 2.0
# Rows a running sum takes before it folds into the block's total, as numpy's own
# summation blocks do: the error of the total grows with the block count, not the rows.
_VALUE_FOLD = 256


@njit(cache=True, nogil=True)
def _chain_term(x: float, y: float, z: float) -> float:
    """``x y z`` as the natural route's chain rule forms it; NaN where it would rescale."""
    if x == 0.0 or y == 0.0 or z == 0.0:
        return 0.0
    partial = x * y
    value = partial * z
    if (
        _CHAIN_TINY <= abs(partial) <= _CHAIN_UPPER * 2.0
        and _CHAIN_TINY <= abs(value) < _CHAIN_UPPER
    ):
        return value
    return math.nan


@njit(cache=True, nogil=True)
def _tweedie_predictor_rows(
    y: NDArray[np.float64],
    weight: NDArray[np.float64],
    weight_mode: _Int,
    row_start: _Int,
    first: _Int,
    last: _Int,
    stack: NDArray[np.float64],
    power: NDArray[np.float64],
    power_first: NDArray[np.float64],
    power_second: NDArray[np.float64],
    power_mask: _Int,
    power_lower: float,
    power_upper: float,
    derivative_order: _Int,
    max_terms: _Int,
    log_cutoff: float,
) -> tuple[bool, float]:
    """Rows ``first..last`` of ``stack``: ``(completed, their log-likelihood)``.

    ``stack[k, i]`` holds predictor ``k`` on entry. At order 2 each column
    leaves holding the packed curvature (mu-mu, mu-phi, mu-p, phi-phi, phi-p,
    p-p), then the scores (mu, phi, p). ``row_start`` is the column ``0``'s
    row. ``power_mask`` is 0 when one power serves every row, else -1, each
    array then running from ``first``. A power not strictly between its walls,
    a mean or dispersion that leaves float64's normal range, a value that is
    not finite or a derivative the chain rule would rescale leaves ``completed``
    False: such a row is the natural route's to refuse.
    """
    total = 0.0
    fold = 0.0
    current = -1
    p = s = inverse_s = dp = ddp = 0.0
    coefficients = np.empty(10, dtype=np.float64)
    for i in range(first, last):
        where = (i - first) & power_mask
        if where != current:
            current = where
            p = power[where]
            if not (power_lower < p < power_upper):
                return False, 0.0
            s = 2.0 - p
            inverse_s = 1.0 / s
            dp = power_first[where]
            ddp = power_second[where]
        row = row_start + i
        eta_mu = stack[0, i]
        eta_phi = stack[1, i]
        response = y[row]
        if response == 0.0:
            if not (abs(eta_mu) <= _ZERO_ROW_WINDOW and abs(eta_phi) <= _ZERO_ROW_WINDOW):
                return False, 0.0
            lam = weight[row] * math.exp(s * eta_mu - eta_phi) * inverse_s
            fold -= lam
            if derivative_order == 2:
                t = eta_mu - inverse_s
                s_lam = s * lam
                t_lam = t * lam
                stack[0, i] = s * s_lam
                stack[1, i] = -s_lam
                stack[2, i] = -eta_mu * s_lam * dp
                stack[3, i] = lam
                stack[4, i] = t_lam * dp
                stack[5, i] = lam * (inverse_s * inverse_s + t * t) * dp * dp - t_lam * ddp
                stack[6, i] = -s_lam
                stack[7, i] = lam
                stack[8, i] = t_lam * dp
        else:
            mean = math.exp(eta_mu)
            phi = math.exp(eta_phi)
            if not (_CHAIN_TINY <= mean < math.inf and _CHAIN_TINY <= phi < math.inf):
                return False, 0.0
            row_weight = weight[row]
            rho = eta_phi
            multiplier = 1.0
            if weight_mode == 0:
                rho -= math.log(row_weight)
            else:
                multiplier = row_weight
            evaluated = _positive_row(
                response, mean, phi, p, rho, derivative_order, max_terms, log_cutoff, coefficients
            )
            if evaluated[0] != KERNEL_OK or not math.isfinite(multiplier * evaluated[1]):
                return False, 0.0
            fold += multiplier * evaluated[1]
            if derivative_order == 2:
                score_mu = multiplier * evaluated[2]
                score_phi = multiplier * evaluated[3]
                score_p = multiplier * evaluated[4]
                hessian_mm = _chain_term(multiplier * evaluated[5], mean, mean) + score_mu * mean
                hessian_mphi = _chain_term(multiplier * evaluated[6], mean, phi)
                hessian_mp = _chain_term(multiplier * evaluated[7], mean, dp)
                hessian_phiphi = _chain_term(multiplier * evaluated[8], phi, phi) + score_phi * phi
                hessian_phip = _chain_term(multiplier * evaluated[9], phi, dp)
                hessian_pp = _chain_term(multiplier * evaluated[10], dp, dp) + score_p * ddp
                score_eta_mu = score_mu * mean
                score_eta_phi = score_phi * phi
                score_eta_p = score_p * dp
                if not (
                    math.isfinite(hessian_mm)
                    and math.isfinite(hessian_mphi)
                    and math.isfinite(hessian_mp)
                    and math.isfinite(hessian_phiphi)
                    and math.isfinite(hessian_phip)
                    and math.isfinite(hessian_pp)
                    and math.isfinite(score_eta_mu)
                    and math.isfinite(score_eta_phi)
                    and math.isfinite(score_eta_p)
                ):
                    return False, 0.0
                stack[0, i] = -hessian_mm
                stack[1, i] = -hessian_mphi
                stack[2, i] = -hessian_mp
                stack[3, i] = -hessian_phiphi
                stack[4, i] = -hessian_phip
                stack[5, i] = -hessian_pp
                stack[6, i] = score_eta_mu
                stack[7, i] = score_eta_phi
                stack[8, i] = score_eta_p
        if (i & (_VALUE_FOLD - 1)) == _VALUE_FOLD - 1:
            total += fold
            fold = 0.0
    return True, total + fold


# ---------------------------------------------------------------- third derivatives
#
# The analytic directional derivative of the natural Hessian.  The series part
# log W = log sum_j w_j has the joint cumulants of the term derivatives under
# pi_j ~ w_j as its derivatives; with X = q_rho = -j/r, Y = q_p and
# q_rho_p = j/r^2, q_rho_pp = -2j/r^3 linear in j, the third-order ones are
#   W_rrr = -mu3(j)/r^3,
#   W_rrp = -2 Var(j)/r^3 + E[dj^2 dY]/r^2,
#   W_rpp = -2 E[j]/r^3 + 2 Cov(j, Y)/r^2 - Cov(q_pp, j)/r - E[dj dY^2]/r,
#   W_ppp = E[q_ppp] + 3 Cov(q_pp, Y) + E[dY^3],
# two passes over the series window the Hessian uses: weighted means first,
# then central moments about them.


@njit(cache=True, nogil=True)
def _polygamma_012(value: float) -> tuple[float, float, float]:
    """digamma, trigamma and tetragamma of a finite positive scalar."""
    digamma_result = 0.0
    trigamma_result = 0.0
    tetragamma_result = 0.0
    x = value
    while x < 12.0:
        inverse = 1.0 / x
        digamma_result -= inverse
        trigamma_result += inverse * inverse
        tetragamma_result -= 2.0 * inverse * inverse * inverse
        x += 1.0
    inverse = 1.0 / x
    i2 = inverse * inverse
    digamma = (
        digamma_result
        + math.log(x)
        - 0.5 * inverse
        - i2
        * (
            1.0 / 12.0
            - i2
            * (
                1.0 / 120.0
                - i2
                * (1.0 / 252.0 - i2 * (1.0 / 240.0 - i2 * (5.0 / 660.0 - i2 * (691.0 / 32760.0))))
            )
        )
    )
    trigamma = (
        trigamma_result
        + inverse
        + 0.5 * i2
        + inverse
        * i2
        * (
            1.0 / 6.0
            - i2
            * (
                1.0 / 30.0
                - i2 * (1.0 / 42.0 - i2 * (1.0 / 30.0 - i2 * (5.0 / 66.0 - i2 * (691.0 / 2730.0))))
            )
        )
    )
    tetragamma = tetragamma_result - i2 * (
        1.0
        + inverse
        + 0.5 * i2
        - i2
        * i2
        * (
            1.0 / 6.0
            - i2
            * (
                1.0 / 6.0
                - i2 * (3.0 / 10.0 - i2 * (5.0 / 6.0 - i2 * (691.0 / 210.0 - i2 * (35.0 / 2.0))))
            )
        )
    )
    return digamma, trigamma, tetragamma


@njit(cache=True, nogil=True)
def _third_term_channels(
    j: _Int, zeta_p: float, zeta_pp: float, zeta_ppp: float, inverse_r: float
) -> tuple[float, float, float]:
    """``(q_p, q_pp, q_ppp)`` of series term ``j``."""
    j_float = float(j)
    digamma, trigamma, tetragamma = _polygamma_012((inverse_r - 1.0) * j_float)
    r2 = inverse_r * inverse_r
    r3 = r2 * inverse_r
    r4 = r2 * r2
    q_p = j_float * (zeta_p + digamma * r2)
    q_pp = j_float * zeta_pp - j_float * j_float * trigamma * r4 - 2.0 * j_float * digamma * r3
    q_ppp = (
        j_float * zeta_ppp
        + j_float * j_float * j_float * tetragamma * r4 * r2
        + 6.0 * j_float * j_float * trigamma * r4 * inverse_r
        + 6.0 * j_float * digamma * r4
    )
    return q_p, q_pp, q_ppp


@njit(cache=True, nogil=True)
def _series_third_cumulants(
    zeta: float,
    zeta_p: float,
    zeta_pp: float,
    zeta_ppp: float,
    inverse_r: float,
    alpha: float,
    max_terms: _Int,
    log_cutoff: float,
    coefficients: NDArray[np.float64],
):
    """Status, then ``(W_r, W_p, W_rr, W_rp, W_pp, W_rrr, W_rrp, W_rpp, W_ppp)``."""
    coefficients[0] = math.nan
    status, mode, mode_lower_ratio, mode_upper_ratio = _locate_series_mode(
        zeta, alpha, coefficients
    )
    nan9 = (
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
    )
    if status != KERNEL_OK:
        return status, nan9
    anchor_p, anchor_pp, anchor_ppp = _third_term_channels(
        mode, zeta_p, zeta_pp, zeta_ppp, inverse_r
    )
    mode_float = float(mode)
    # Pass 1: mass and anchored first moments; the window is the Hessian's.
    mass = 1.0
    sum_j = 0.0
    sum_p = 0.0
    sum_pp = 0.0
    sum_ppp = 0.0
    lowest = mode
    highest = mode
    terms = 1
    for direction in (-1, 1):
        relative_log = 0.0
        current = mode
        while True:
            if direction < 0:
                if current <= 1:
                    break
                ratio_value = (
                    mode_lower_ratio
                    if current == mode
                    else _log_adjacent_ratio(current - 1, zeta, alpha, coefficients)
                )
                if not math.isfinite(ratio_value) or ratio_value <= 0.0:
                    return KERNEL_LOWER_RATIO, nan9
                relative_log -= ratio_value
                current -= 1
            else:
                if current >= _MAX_SAFE_MODE:
                    return KERNEL_WINDOW_RANGE, nan9
                ratio_value = (
                    mode_upper_ratio
                    if current == mode
                    else _log_adjacent_ratio(current, zeta, alpha, coefficients)
                )
                if not math.isfinite(ratio_value) or ratio_value > 0.0:
                    return KERNEL_UPPER_RATIO, nan9
                relative_log += ratio_value
                current += 1
            terms += 1
            if terms > max_terms:
                return KERNEL_MAX_TERMS, nan9
            relative = math.exp(relative_log)
            q_p, q_pp, q_ppp = _third_term_channels(current, zeta_p, zeta_pp, zeta_ppp, inverse_r)
            mass += relative
            sum_j += relative * (float(current) - mode_float)
            sum_p += relative * (q_p - anchor_p)
            sum_pp += relative * (q_pp - anchor_pp)
            sum_ppp += relative * (q_ppp - anchor_ppp)
            if direction < 0:
                lowest = current
            else:
                highest = current
            if relative_log <= -log_cutoff:
                break
    offset_j = sum_j / mass
    offset_p = sum_p / mass
    mean_j = mode_float + offset_j
    mean_p = _sum2(anchor_p, offset_p)
    mean_pp = _sum2(anchor_pp, sum_pp / mass)
    mean_ppp = _sum2(anchor_ppp, sum_ppp / mass)
    # Pass 2: central moments about the pass-1 means, over the same window.
    v_jj = 0.0
    c_jy = 0.0
    v_yy = 0.0
    m_jjj = 0.0
    m_jjy = 0.0
    m_jyy = 0.0
    m_yyy = 0.0
    c_2j = 0.0
    c_2y = 0.0
    for direction in (-1, 1):
        relative_log = 0.0
        current = mode
        while True:
            if direction < 0:
                if current != mode:
                    ratio_value = (
                        mode_lower_ratio
                        if current + 1 == mode
                        else _log_adjacent_ratio(current, zeta, alpha, coefficients)
                    )
                    relative_log -= ratio_value
            else:
                if current >= highest:
                    break
                ratio_value = (
                    mode_upper_ratio
                    if current == mode
                    else _log_adjacent_ratio(current, zeta, alpha, coefficients)
                )
                relative_log += ratio_value
                current += 1
            relative = math.exp(relative_log)
            q_p, q_pp, _ = _third_term_channels(current, zeta_p, zeta_pp, zeta_ppp, inverse_r)
            dj = (float(current) - mode_float) - offset_j
            dy = (q_p - anchor_p) - offset_p
            d2 = q_pp - mean_pp
            v_jj += relative * dj * dj
            c_jy += relative * dj * dy
            v_yy += relative * dy * dy
            m_jjj += relative * dj * dj * dj
            m_jjy += relative * dj * dj * dy
            m_jyy += relative * dj * dy * dy
            m_yyy += relative * dy * dy * dy
            c_2j += relative * d2 * dj
            c_2y += relative * d2 * dy
            if direction < 0:
                if current <= lowest:
                    break
                current -= 1
    inverse_mass = 1.0 / mass
    v_jj *= inverse_mass
    c_jy *= inverse_mass
    v_yy *= inverse_mass
    m_jjj *= inverse_mass
    m_jjy *= inverse_mass
    m_jyy *= inverse_mass
    m_yyy *= inverse_mass
    c_2j *= inverse_mass
    c_2y *= inverse_mass
    r2 = inverse_r * inverse_r
    r3 = r2 * inverse_r
    w_r = -mean_j * inverse_r
    w_rr = v_jj * r2
    w_rp = _sum2(mean_j * r2, -c_jy * inverse_r)
    w_pp = _sum2(mean_pp, v_yy)
    w_rrr = -m_jjj * r3
    w_rrp = _sum2(-2.0 * v_jj * r3, m_jjy * r2)
    w_rpp = _sum3(-2.0 * mean_j * r3 + 2.0 * c_jy * r2, -c_2j * inverse_r, -m_jyy * inverse_r)
    w_ppp = _sum3(mean_ppp, 3.0 * c_2y, m_yyy)
    return KERNEL_OK, (w_r, mean_p, w_rr, w_rp, w_pp, w_rrr, w_rrp, w_rpp, w_ppp)


@njit(cache=True, nogil=True)
def _tweedie_third_row(
    y: float,
    mean: float,
    phi: float,
    power: float,
    rho: float,
    max_terms: _Int,
    log_cutoff: float,
    coefficients: NDArray[np.float64],
):
    """Status, then the ten natural third derivatives in ``(mu, phi, p)``.

    Order: ``mmm, mmf, mmp, mff, mfp, mpp, fff, ffp, fpp, ppp``.  The
    ``(rho, p)`` block converts to ``phi`` by ``d/dphi = (1/phi) d/drho``.
    """
    log_mean = math.log(mean)
    r = power - 1.0
    s = 2.0 - power
    inverse_r = 1.0 / r
    inverse_s = 1.0 / s
    nan10 = (
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
    )
    scale_mu = math.exp(-rho - power * log_mean)
    mean_score = (y - mean) * scale_mu
    scale_mu2 = math.exp(-rho - (power + 1.0) * log_mean)
    mean_hessian = scale_mu2 * _sum2((power - 1.0) * mean, -power * y)
    scale_mu3 = math.exp(-rho - (power + 2.0) * log_mean)
    l_mmm = power * scale_mu3 * _sum2((power + 1.0) * y, -(power - 1.0) * mean)
    l_mmp = scale_mu2 * _sum3(mean, -y, -log_mean * _sum2((power - 1.0) * mean, -power * y))
    l_mmr = -mean_hessian
    l_mrr = mean_score
    l_mrp = log_mean * mean_score
    l_mpp = log_mean * log_mean * mean_score
    l_mr = -mean_score
    if y == 0.0:
        lam = math.exp(s * log_mean - rho - math.log(s))
        h_p = -log_mean + inverse_s
        h_pp = inverse_s * inverse_s
        h_ppp = 2.0 * h_pp * inverse_s
        l_r = lam
        l_rr = -lam
        l_rrr = lam
        l_rp = lam * h_p
        l_rrp = -lam * h_p
        l_rpp = lam * (h_p * h_p + h_pp)
        l_ppp = -lam * (h_p * h_p * h_p + 3.0 * h_p * h_pp + h_ppp)
    else:
        log_y = math.log(y)
        alpha = s * inverse_r
        a_term = y * math.exp(-r * log_mean)
        c_term = math.exp(s * log_mean)
        f_term = math.exp(-rho)
        canonical = _sum2(-a_term * inverse_r, -c_term * inverse_s)
        b_value = f_term * canonical
        r2 = inverse_r * inverse_r
        r3 = r2 * inverse_r
        r4 = r2 * r2
        s2 = inverse_s * inverse_s
        s3 = s2 * inverse_s
        s4 = s2 * s2
        lm2 = log_mean * log_mean
        lm3 = lm2 * log_mean
        b_p = f_term * _sum2(
            a_term * (log_mean * inverse_r + r2), c_term * (log_mean * inverse_s - s2)
        )
        b_pp = f_term * _sum2(
            a_term * (-lm2 * inverse_r - 2.0 * log_mean * r2 - 2.0 * r3),
            c_term * (-lm2 * inverse_s + 2.0 * log_mean * s2 - 2.0 * s3),
        )
        b_ppp = f_term * _sum2(
            a_term * (lm3 * inverse_r + 3.0 * lm2 * r2 + 6.0 * log_mean * r3 + 6.0 * r4),
            c_term * (lm3 * inverse_s - 3.0 * lm2 * s2 + 6.0 * log_mean * s3 - 6.0 * s4),
        )
        zeta = alpha * (log_y - math.log(r)) - math.log(s) - rho * inverse_r
        d_value = math.log(r) - log_y + rho
        zeta_p = (d_value - s) * r2 + inverse_s
        zeta_pp = (-2.0 * d_value + 2.0 + s) * r3 + s2
        zeta_ppp = (6.0 * d_value - 9.0 - 2.0 * s) * r4 + 2.0 * s3
        if not (math.isfinite(b_value) and math.isfinite(zeta) and math.isfinite(zeta_ppp)):
            return KERNEL_SERIES_BASE, nan10
        status, w = _series_third_cumulants(
            zeta, zeta_p, zeta_pp, zeta_ppp, inverse_r, alpha, max_terms, log_cutoff, coefficients
        )
        if status != KERNEL_OK:
            return status, nan10
        w_r, _, w_rr, w_rp, _, w_rrr, w_rrp, w_rpp, w_ppp = w
        l_r = _sum2(-b_value, w_r)
        l_rr = _sum2(b_value, w_rr)
        l_rrr = _sum2(-b_value, w_rrr)
        l_rp = _sum2(-b_p, w_rp)
        l_rrp = _sum2(b_p, w_rrp)
        l_rpp = _sum2(-b_pp, w_rpp)
        l_ppp = _sum2(b_ppp, w_ppp)
    inverse_phi = 1.0 / phi
    inverse_phi2 = inverse_phi * inverse_phi
    t_mmf = l_mmr * inverse_phi
    t_mff = _sum2(l_mrr, -l_mr) * inverse_phi2
    t_mfp = l_mrp * inverse_phi
    t_fff = _sum3(l_rrr, -3.0 * l_rr, 2.0 * l_r) * inverse_phi2 * inverse_phi
    t_ffp = _sum2(l_rrp, -l_rp) * inverse_phi2
    t_fpp = l_rpp * inverse_phi
    values = (l_mmm, t_mmf, l_mmp, t_mff, t_mfp, l_mpp, t_fff, t_ffp, t_fpp, l_ppp)
    for value in values:
        if not math.isfinite(value):
            return KERNEL_ROW_DERIVATIVES, nan10
    return KERNEL_OK, values


@njit(cache=True, nogil=True)
def _tweedie_hessian_direction_rows(
    y: NDArray[np.float64],
    mean: NDArray[np.float64],
    dispersion: NDArray[np.float64],
    power: NDArray[np.float64],
    weight: NDArray[np.float64],
    weight_mode: _Int,
    direction: NDArray[np.float64],
    max_terms: _Int,
    log_cutoff: float,
    start: _Int,
    stop: _Int,
    result: NDArray[np.float64],
    statuses: NDArray[np.int64],
):
    """Packed ``dH(v)`` in ``(mu, phi, p)`` on rows ``start..stop``, with each row's status.

    ``direction`` is ``(m, n, 3)`` and ``result`` ``(m, n, 6)``: each row's
    third derivatives are formed once and contracted with all ``m`` directions.
    """
    for row in range(start, stop):
        coefficients = np.empty(10, dtype=np.float64)
        rho = math.log(dispersion[row])
        multiplier = 1.0
        if weight_mode == 0:
            rho -= math.log(weight[row])
        else:
            multiplier = weight[row]
        status, t = _tweedie_third_row(
            y[row], mean[row], dispersion[row], power[row], rho, max_terms, log_cutoff, coefficients
        )
        statuses[row] = status
        if status != KERNEL_OK:
            continue
        t_mmm, t_mmf, t_mmp, t_mff, t_mfp, t_mpp, t_fff, t_ffp, t_fpp, t_ppp = t
        for index in range(direction.shape[0]):
            v_m = direction[index, row, 0]
            v_f = direction[index, row, 1]
            v_p = direction[index, row, 2]
            result[index, row, 0] = multiplier * (t_mmm * v_m + t_mmf * v_f + t_mmp * v_p)
            result[index, row, 1] = multiplier * (t_mmf * v_m + t_mff * v_f + t_mfp * v_p)
            result[index, row, 2] = multiplier * (t_mmp * v_m + t_mfp * v_f + t_mpp * v_p)
            result[index, row, 3] = multiplier * (t_mff * v_m + t_fff * v_f + t_ffp * v_p)
            result[index, row, 4] = multiplier * (t_mfp * v_m + t_ffp * v_f + t_fpp * v_p)
            result[index, row, 5] = multiplier * (t_mpp * v_m + t_fpp * v_f + t_ppp * v_p)


# ---------------------------------------------------------------- third order on the predictors
#
# A LAML gradient pass reads each row's third derivatives on its predictors,
# ``-L[a, b, q]`` along each predictor axis ``q``. In ``m = log mu`` the closed
# part's mean derivatives are ``f (alpha a + beta c)`` with ``a = y mu^(1-p)``,
# ``c = mu^(2-p)`` and ``f = exp(-rho)``: a derivative in ``m`` multiplies ``a``
# by ``1 - p`` and ``c`` by ``2 - p``, one in ``p`` multiplies both by ``-m``, and
# one in ``rho`` multiplies ``f`` by ``-1``. So the two log links add no chain
# term, and ``rho = eta_phi - log w`` (prior weights; ``eta_phi`` under frequency
# weights, which scale the row) is the dispersion predictor itself. The series
# part is ``_series_third_cumulants``, one walk serving orders one to three. Only
# the power's link ``p = g(eta_p)`` adds chain terms:
#   L[a, b, e] = l_abp g',  L[a, e, e] = l_app g'^2 + l_ap g'',
#   L[e, e, e] = l_ppp g'^3 + 3 l_pp g' g'' + l_p g'''.

# Predictors, weights and positive responses within ``exp(+-this)`` of one keep
# every product the natural route forms for these rows (its dispersion-scale
# channels, the cubes of the mean and dispersion, the chain rule's link
# factors) below ``exp(560)``, and every scale it tests against zero above
# ``exp(-250)``, so it refuses such a row only where its series walk refuses,
# and this walk is the same one.
_THIRD_ROW_WINDOW = 50.0
_THIRD_ROW_LOW = math.exp(-_THIRD_ROW_WINDOW)
_THIRD_ROW_HIGH = math.exp(_THIRD_ROW_WINDOW)
_MAX_EXACT_COUNT = 2.0**53


@njit(cache=True, nogil=True)
def _zero_third_naturals(eta_mu: float, eta_phi: float, weight: float, s: float, inverse_s: float):
    """A zero row's derivatives in ``(m, rho, p)`` (see :func:`_write_predictor_thirds`).

    ``l = -lam`` with ``lam = w exp(s m - eta_phi) / s`` under either weight
    semantics; ``t = m - 1/s`` is ``-d log(lam)/dp``.
    """
    lam = weight * math.exp(s * eta_mu - eta_phi) * inverse_s
    m = eta_mu
    t = m - inverse_s
    s_lam = s * lam
    inverse_s2 = inverse_s * inverse_s
    spread = t * t + inverse_s2
    return (
        -s * s * s_lam,
        s * s_lam,
        -s_lam,
        lam,
        s_lam * (1.0 + s * m),
        -m * s_lam,
        t * lam,
        -m * m * s_lam,
        lam * spread,
        lam * (t * t * t + 3.0 * t * inverse_s2 - 2.0 * inverse_s2 * inverse_s),
        m * s_lam,
        -t * lam,
        t * lam,
        -lam * spread,
    )


@njit(cache=True, nogil=True)
def _positive_third_naturals(
    y: float,
    m: float,
    rho: float,
    power: float,
    max_terms: _Int,
    log_cutoff: float,
    coefficients: NDArray[np.float64],
):
    """Status, then a positive row's derivatives in ``(m, rho, p)`` (unweighted).

    The canonical scale and series base are refused as ``_positive_row``
    refuses them, and the series as ``_series_third_cumulants`` walks it.
    """
    nan14 = (
        math.nan, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan,
        math.nan, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan,
    )  # fmt: skip
    log_y = math.log(y)
    r = power - 1.0
    s = 2.0 - power
    inverse_r = 1.0 / r
    inverse_s = 1.0 / s
    alpha = s * inverse_r
    a_term = y * math.exp(-r * m)
    c_term = math.exp(s * m)
    f_term = math.exp(-rho)
    if not (
        math.isfinite(a_term)
        and a_term > 0.0
        and math.isfinite(c_term)
        and c_term > 0.0
        and math.isfinite(f_term)
        and f_term > 0.0
    ):
        return KERNEL_CANONICAL_SCALE, nan14
    r2 = inverse_r * inverse_r
    r3 = r2 * inverse_r
    r4 = r2 * r2
    s2 = inverse_s * inverse_s
    s3 = s2 * inverse_s
    s4 = s2 * s2
    m2 = m * m
    m3 = m2 * m
    b_value = f_term * _sum2(-a_term * inverse_r, -c_term * inverse_s)
    b_p = f_term * _sum2(a_term * (m * inverse_r + r2), c_term * (m * inverse_s - s2))
    b_pp = f_term * _sum2(
        a_term * (-m2 * inverse_r - 2.0 * m * r2 - 2.0 * r3),
        c_term * (-m2 * inverse_s + 2.0 * m * s2 - 2.0 * s3),
    )
    b_ppp = f_term * _sum2(
        a_term * (m3 * inverse_r + 3.0 * m2 * r2 + 6.0 * m * r3 + 6.0 * r4),
        c_term * (m3 * inverse_s - 3.0 * m2 * s2 + 6.0 * m * s3 - 6.0 * s4),
    )
    zeta = alpha * (log_y - math.log(r)) - math.log(s) - rho * inverse_r
    d_value = math.log(r) - log_y + rho
    zeta_p = (d_value - s) * r2 + inverse_s
    zeta_pp = (-2.0 * d_value + 2.0 + s) * r3 + s2
    zeta_ppp = (6.0 * d_value - 9.0 - 2.0 * s) * r4 + 2.0 * s3
    if not (
        math.isfinite(b_value)
        and math.isfinite(zeta)
        and math.isfinite(zeta_p)
        and math.isfinite(zeta_pp)
        and math.isfinite(zeta_ppp)
    ):
        return KERNEL_SERIES_BASE, nan14
    status, w = _series_third_cumulants(
        zeta, zeta_p, zeta_pp, zeta_ppp, inverse_r, alpha, max_terms, log_cutoff, coefficients
    )
    if status != KERNEL_OK:
        return status, nan14
    _, w_p, _, w_rp, w_pp, w_rrr, w_rrp, w_rpp, w_ppp = w
    l_m = f_term * (a_term - c_term)
    l_mm = -f_term * (r * a_term + s * c_term)
    return KERNEL_OK, (
        f_term * (r * r * a_term - s * s * c_term),
        -l_mm,
        l_m,
        _sum2(-b_value, w_rrr),
        f_term * _sum2(a_term * (m * r - 1.0), c_term * (1.0 + m * s)),
        m * l_m,
        _sum2(b_p, w_rrp),
        m2 * l_m,
        _sum2(-b_pp, w_rpp),
        _sum2(b_ppp, w_ppp),
        -m * l_m,
        _sum2(-b_p, w_rp),
        _sum2(b_p, w_p),
        _sum2(b_pp, w_pp),
    )


@njit(cache=True, nogil=True)
def _write_predictor_thirds(
    naturals, dp: float, ddp: float, dddp: float, multiplier: float, values, row: _Int
) -> bool:
    """Row ``row`` of ``values`` from its derivatives in ``(m, rho, p)``; whether all are finite.

    ``naturals`` is ``(l_mmm, l_mmr, l_mrr, l_rrr, l_mmp, l_mrp, l_rrp, l_mpp,
    l_rpp, l_ppp, l_mp, l_rp, l_p, l_pp)``; ``dp, ddp, dddp`` are the power
    link's first three derivatives.
    """
    l_mmm, l_mmr, l_mrr, l_rrr, l_mmp, l_mrp, l_rrp, l_mpp, l_rpp, l_ppp, l_mp, l_rp, l_p, l_pp = (
        naturals
    )
    dp2 = dp * dp
    mme = multiplier * (l_mmp * dp)
    mre = multiplier * (l_mrp * dp)
    rre = multiplier * (l_rrp * dp)
    mee = multiplier * (l_mpp * dp2 + l_mp * ddp)
    ree = multiplier * (l_rpp * dp2 + l_rp * ddp)
    eee = multiplier * (l_ppp * dp2 * dp + 3.0 * l_pp * dp * ddp + l_p * dddp)
    mmm = multiplier * l_mmm
    mmr = multiplier * l_mmr
    mrr = multiplier * l_mrr
    rrr = multiplier * l_rrr
    if not (
        math.isfinite(mmm)
        and math.isfinite(mmr)
        and math.isfinite(mrr)
        and math.isfinite(rrr)
        and math.isfinite(mme)
        and math.isfinite(mre)
        and math.isfinite(rre)
        and math.isfinite(mee)
        and math.isfinite(ree)
        and math.isfinite(eee)
    ):
        return False
    # Packed pairs (mm, mf, me, ff, fe, ee) of the curvature -L, along each axis.
    values[0, row, 0] = -mmm
    values[0, row, 1] = -mmr
    values[0, row, 2] = -mme
    values[0, row, 3] = -mrr
    values[0, row, 4] = -mre
    values[0, row, 5] = -mee
    values[1, row, 0] = -mmr
    values[1, row, 1] = -mrr
    values[1, row, 2] = -mre
    values[1, row, 3] = -rrr
    values[1, row, 4] = -rre
    values[1, row, 5] = -ree
    values[2, row, 0] = -mme
    values[2, row, 1] = -mre
    values[2, row, 2] = -mee
    values[2, row, 3] = -rre
    values[2, row, 4] = -ree
    values[2, row, 5] = -eee
    return True


@njit(cache=True, nogil=True)
def _tweedie_third_predictor_rows(
    y: NDArray[np.float64],
    weight: NDArray[np.float64],
    weight_mode: _Int,
    eta: NDArray[np.float64],
    first: _Int,
    last: _Int,
    power: NDArray[np.float64],
    power_first: NDArray[np.float64],
    power_second: NDArray[np.float64],
    power_third: NDArray[np.float64],
    power_mask: _Int,
    power_lower: float,
    power_upper: float,
    max_terms: _Int,
    log_cutoff: float,
    values: NDArray[np.float64],
) -> bool:
    """Rows ``first..last`` of ``eta`` ``(n, 3)`` into ``values`` ``(3, n, 6)``: completed.

    ``values[q, i]`` is row ``i``'s packed predictor curvature (mu-mu, mu-phi,
    mu-p, phi-phi, phi-p, p-p) differentiated along predictor ``q``.
    ``power_mask`` is 0 when one power serves every row, else -1, each power
    array then running from ``first``. A response, weights or output whose row
    count is not the predictors', a predictor, weight or positive response
    outside ``exp(+-_THIRD_ROW_WINDOW)``, a power not strictly between its
    walls, a frequency weight that is not an exact count, a series its walk
    refuses or a value that is not finite leaves ``completed`` False: such a
    row is the natural route's.
    """
    rows = eta.shape[0]
    if not (
        y.shape[0] == rows
        and weight.shape[0] == rows
        and eta.shape[1] == 3
        and values.shape[0] == 3
        and values.shape[1] == rows
        and values.shape[2] == 6
        and 0 <= first <= last <= rows
    ):
        return False
    current = -1
    s = inverse_s = dp = ddp = dddp = 0.0
    p = 0.0
    coefficients = np.empty(10, dtype=np.float64)
    for i in range(first, last):
        where = (i - first) & power_mask
        if where != current:
            current = where
            p = power[where]
            if not (power_lower < p < power_upper):
                return False
            s = 2.0 - p
            inverse_s = 1.0 / s
            dp = power_first[where]
            ddp = power_second[where]
            dddp = power_third[where]
        eta_mu = eta[i, 0]
        eta_phi = eta[i, 1]
        row_weight = weight[i]
        if not (
            abs(eta_mu) <= _THIRD_ROW_WINDOW
            and abs(eta_phi) <= _THIRD_ROW_WINDOW
            and _THIRD_ROW_LOW <= row_weight <= _THIRD_ROW_HIGH
        ):
            return False
        if weight_mode == 1 and (
            row_weight != math.floor(row_weight) or row_weight > _MAX_EXACT_COUNT
        ):
            return False
        response = y[i]
        multiplier = 1.0
        if response == 0.0:
            naturals = _zero_third_naturals(eta_mu, eta_phi, row_weight, s, inverse_s)
        elif _THIRD_ROW_LOW <= response <= _THIRD_ROW_HIGH:
            rho = eta_phi
            if weight_mode == 0:
                rho -= math.log(row_weight)
            else:
                multiplier = row_weight
            status, naturals = _positive_third_naturals(
                response, eta_mu, rho, p, max_terms, log_cutoff, coefficients
            )
            if status != KERNEL_OK:
                return False
        else:
            return False
        if not _write_predictor_thirds(naturals, dp, ddp, dddp, multiplier, values, i):
            return False
    return True


# ---------------------------------------------------------------- fourth order
#
# Calls the generated closed forms of ``_fourth_generated``. Numba's disk cache
# keys a caller on its own file only, so the generator rewrites the digest below.
_FOURTH_GENERATED_DIGEST = "94dfd057670ec60498fdf6535ea203284de57f7d483f0c697493ae031f821c6a"
# The same for the shared primitives these kernels call, which
# ``tools/generate_severity_families.py`` stamps.
_CALLEE_DIGEST = "0eae4f75a40838b91c5fc5d1e6af6acf595bcdbbfb7d9690f30be4e02a16206a"

_positive_closed = njit(cache=True, nogil=True)(_generated.tweedie_positive_closed)
_zero_closed = njit(cache=True, nogil=True)(_generated.tweedie_zero_closed)
_zeta_derivatives = njit(cache=True, nogil=True)(_generated.tweedie_zeta_derivatives)
_term_derivatives = njit(cache=True, nogil=True)(_generated.tweedie_term_derivatives)
_series_cumulants = njit(cache=True, nogil=True)(_generated.tweedie_series_cumulants)


@njit(cache=True, nogil=True)
def _fourth_term_channels(
    j: _Int, zeta1: float, zeta2: float, zeta3: float, zeta4: float, r: float
) -> tuple[float, float, float, float]:
    """``(q_p, q_pp, q_ppp, q_pppp)`` of series term ``j`` (generated)."""
    j_float = float(j)
    p0, p1, p2, p3 = _polygamma_0123((1.0 / r - 1.0) * j_float)
    return _term_derivatives(j_float, r, zeta1, zeta2, zeta3, zeta4, p0, p1, p2, p3)


@njit(cache=True, nogil=True)
def _series_fourth_cumulants(
    zeta: float,
    zeta1: float,
    zeta2: float,
    zeta3: float,
    zeta4: float,
    r: float,
    alpha: float,
    max_terms: _Int,
    log_cutoff: float,
    coefficients: NDArray[np.float64],
):
    """Status, then ``W``'s 14 derivatives of orders one to four in ``(rho, p)``.

    The window is the Hessian's (walked out from the mode until a term falls
    below ``exp(-log_cutoff)`` of it); pass one forms the anchored means of
    ``j`` and the term derivatives ``Y, Z, V, U``, pass two the central
    moments about them, and the generated ``tweedie_series_cumulants`` turns
    those into the derivatives of the window's log-sum.
    """
    coefficients[0] = math.nan
    nan14 = (
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
        math.nan,
    )
    status, mode, mode_lower_ratio, mode_upper_ratio = _locate_series_mode(
        zeta, alpha, coefficients
    )
    if status != KERNEL_OK:
        return status, nan14
    anchor_y, anchor_z, anchor_v, anchor_u = _fourth_term_channels(
        mode, zeta1, zeta2, zeta3, zeta4, r
    )
    mode_float = float(mode)
    mass = 1.0
    sum_j = 0.0
    sum_y = 0.0
    sum_z = 0.0
    sum_v = 0.0
    sum_u = 0.0
    lowest = mode
    highest = mode
    terms = 1
    for direction in (-1, 1):
        relative_log = 0.0
        current = mode
        while True:
            if direction < 0:
                if current <= 1:
                    break
                ratio_value = (
                    mode_lower_ratio
                    if current == mode
                    else _log_adjacent_ratio(current - 1, zeta, alpha, coefficients)
                )
                if not math.isfinite(ratio_value) or ratio_value <= 0.0:
                    return KERNEL_LOWER_RATIO, nan14
                relative_log -= ratio_value
                current -= 1
            else:
                if current >= _MAX_SAFE_MODE:
                    return KERNEL_WINDOW_RANGE, nan14
                ratio_value = (
                    mode_upper_ratio
                    if current == mode
                    else _log_adjacent_ratio(current, zeta, alpha, coefficients)
                )
                if not math.isfinite(ratio_value) or ratio_value > 0.0:
                    return KERNEL_UPPER_RATIO, nan14
                relative_log += ratio_value
                current += 1
            terms += 1
            if terms > max_terms:
                return KERNEL_MAX_TERMS, nan14
            relative = math.exp(relative_log)
            q_y, q_z, q_v, q_u = _fourth_term_channels(current, zeta1, zeta2, zeta3, zeta4, r)
            mass += relative
            sum_j += relative * (float(current) - mode_float)
            sum_y += relative * (q_y - anchor_y)
            sum_z += relative * (q_z - anchor_z)
            sum_v += relative * (q_v - anchor_v)
            sum_u += relative * (q_u - anchor_u)
            if direction < 0:
                lowest = current
            else:
                highest = current
            if relative_log <= -log_cutoff:
                break
    offset_j = sum_j / mass
    offset_y = sum_y / mass
    offset_z = sum_z / mass
    mean_j = mode_float + offset_j
    mean_y = _sum2(anchor_y, offset_y)
    mean_z = _sum2(anchor_z, offset_z)
    mean_v = _sum2(anchor_v, sum_v / mass)
    mean_u = _sum2(anchor_u, sum_u / mass)
    c_jj = 0.0
    c_jy = 0.0
    c_jz = 0.0
    c_jv = 0.0
    c_yy = 0.0
    c_yz = 0.0
    c_yv = 0.0
    c_zz = 0.0
    c_jjj = 0.0
    c_jjy = 0.0
    c_jjz = 0.0
    c_jyy = 0.0
    c_jyz = 0.0
    c_yyy = 0.0
    c_yyz = 0.0
    c_jjjj = 0.0
    c_jjjy = 0.0
    c_jjyy = 0.0
    c_jyyy = 0.0
    c_yyyy = 0.0
    for direction in (-1, 1):
        relative_log = 0.0
        current = mode
        while True:
            if direction < 0:
                if current != mode:
                    ratio_value = (
                        mode_lower_ratio
                        if current + 1 == mode
                        else _log_adjacent_ratio(current, zeta, alpha, coefficients)
                    )
                    relative_log -= ratio_value
            else:
                if current >= highest:
                    break
                ratio_value = (
                    mode_upper_ratio
                    if current == mode
                    else _log_adjacent_ratio(current, zeta, alpha, coefficients)
                )
                relative_log += ratio_value
                current += 1
            relative = math.exp(relative_log)
            q_y, q_z, q_v, _ = _fourth_term_channels(current, zeta1, zeta2, zeta3, zeta4, r)
            dj = (float(current) - mode_float) - offset_j
            dy = (q_y - anchor_y) - offset_y
            dz = (q_z - anchor_z) - offset_z
            dv = q_v - mean_v
            wj = relative * dj
            wy = relative * dy
            c_jj += wj * dj
            c_jy += wj * dy
            c_jz += wj * dz
            c_jv += wj * dv
            c_yy += wy * dy
            c_yz += wy * dz
            c_yv += wy * dv
            c_zz += relative * dz * dz
            c_jjj += wj * dj * dj
            c_jjy += wj * dj * dy
            c_jjz += wj * dj * dz
            c_jyy += wj * dy * dy
            c_jyz += wj * dy * dz
            c_yyy += wy * dy * dy
            c_yyz += wy * dy * dz
            c_jjjj += wj * dj * dj * dj
            c_jjjy += wj * dj * dj * dy
            c_jjyy += wj * dj * dy * dy
            c_jyyy += wj * dy * dy * dy
            c_yyyy += wy * dy * dy * dy
            if direction < 0:
                if current <= lowest:
                    break
                current -= 1
    inverse_mass = 1.0 / mass
    values = _series_cumulants(
        r,
        mean_j,
        mean_y,
        mean_z,
        mean_v,
        mean_u,
        c_jj * inverse_mass,
        c_jy * inverse_mass,
        c_jz * inverse_mass,
        c_jv * inverse_mass,
        c_yy * inverse_mass,
        c_yz * inverse_mass,
        c_yv * inverse_mass,
        c_zz * inverse_mass,
        c_jjj * inverse_mass,
        c_jjy * inverse_mass,
        c_jjz * inverse_mass,
        c_jyy * inverse_mass,
        c_jyz * inverse_mass,
        c_yyy * inverse_mass,
        c_yyz * inverse_mass,
        c_jjjj * inverse_mass,
        c_jjjy * inverse_mass,
        c_jjyy * inverse_mass,
        c_jyyy * inverse_mass,
        c_yyyy * inverse_mass,
    )
    return KERNEL_OK, values


# Packed positions of the (rho, p) block inside the (mu, rho, p) orders one to
# four: W's derivatives land on the entries that never differentiate in mu.
_SERIES_POSITIONS = np.array([1, 2, 6, 7, 8, 15, 16, 17, 18, 29, 30, 31, 32, 33])


@njit(cache=True, nogil=True)
def _tweedie_fourth_row(
    y: float,
    mean: float,
    power: float,
    rho: float,
    max_terms: _Int,
    log_cutoff: float,
    coefficients: NDArray[np.float64],
    out: NDArray[np.float64],
) -> _Int:
    """All 34 derivatives of orders one to four in ``(mu, rho, p)``, ``rho = log phi``.

    The closed part (generated) carries every derivative through ``mu``; the
    positive row's series ``W(rho, p)`` adds its cumulants to the rest.
    Returns the status; ``out`` holds the values.
    """
    log_mean = math.log(mean)
    r = power - 1.0
    s = 2.0 - power
    f_term = math.exp(-rho)
    c_term = math.exp(s * log_mean)
    m_term = math.exp(-log_mean)
    if y == 0.0:
        closed = _zero_closed(f_term, 0.0, c_term, m_term, log_mean, r, s)
        for index in range(34):
            out[index] = closed[index]
    else:
        log_y = math.log(y)
        a_term = y * math.exp(-r * log_mean)
        closed = _positive_closed(f_term, a_term, c_term, m_term, log_mean, r, s)
        alpha = s / r
        d_value = math.log(r) - log_y + rho
        zeta = alpha * (log_y - math.log(r)) - math.log(s) - rho / r
        zeta1, zeta2, zeta3, zeta4 = _zeta_derivatives(r, s, d_value)
        if not (math.isfinite(zeta) and math.isfinite(zeta4)):
            return KERNEL_SERIES_BASE
        status, series = _series_fourth_cumulants(
            zeta, zeta1, zeta2, zeta3, zeta4, r, alpha, max_terms, log_cutoff, coefficients
        )
        if status != KERNEL_OK:
            return status
        for index in range(34):
            out[index] = closed[index]
        for index in range(14):
            out[_SERIES_POSITIONS[index]] += series[index]
    for index in range(34):
        if not math.isfinite(out[index]):
            return KERNEL_ROW_DERIVATIVES
    return KERNEL_OK


@njit(cache=True, nogil=True)
def _tweedie_fourth_rows(
    y: NDArray[np.float64],
    mean: NDArray[np.float64],
    dispersion: NDArray[np.float64],
    power: NDArray[np.float64],
    weight: NDArray[np.float64],
    weight_mode: _Int,
    max_terms: _Int,
    log_cutoff: float,
    start: _Int,
    stop: _Int,
    result: NDArray[np.float64],
    statuses: NDArray[np.int64],
):
    """``(n, 34)`` derivatives in ``(mu, rho, p)``, weighted, on rows ``start..stop``."""
    for row in range(start, stop):
        coefficients = np.empty(10, dtype=np.float64)
        rho = math.log(dispersion[row])
        multiplier = 1.0
        if weight_mode == 0:
            rho -= math.log(weight[row])
        else:
            multiplier = weight[row]
        status = _tweedie_fourth_row(
            y[row], mean[row], power[row], rho, max_terms, log_cutoff, coefficients, result[row]
        )
        statuses[row] = status
        if status == KERNEL_OK and multiplier != 1.0:
            for index in range(34):
                result[row, index] *= multiplier


# The kernels the worker pool runs (``nogil``, never ``prange``), each writing
# only its own rows' outputs.
_POOLED_ROW_KERNELS = (
    _evaluate_tweedie_batch_rows,
    _tweedie_predictor_rows,
    _tweedie_hessian_direction_rows,
    _tweedie_third_predictor_rows,
    _tweedie_fourth_rows,
)


__all__ = [
    "_evaluate_tweedie_batch_rows",
    "_tweedie_predictor_rows",
    "_tweedie_fourth_rows",
    "_tweedie_hessian_direction_rows",
    "_tweedie_third_predictor_rows",
]
