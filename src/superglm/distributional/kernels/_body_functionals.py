"""Body functionals of the positive severity families, per row, as a splice reads them.

- **Log partial moment** ``log E[Y 1(a < Y <= b)]``.  The law weighted by ``y``,
  ``y f(y) / E[Y]``, is the same family at shifted parameters, so the moment is ``log E[Y]``
  plus that law's log window probability.  For the gamma it is the gamma at gamma shape
  ``1/cv^2 + 1``; for the log-normal, the location moves by ``sigma^2``; for the Prentice
  generalised gamma ``(mu, sigma, Q)``, ``Y`` is proportional to ``G^(sigma/Q)`` with ``G``
  gamma of shape ``k = 1/Q^2``, and the weighted law has gamma shape ``k + sigma/Q``, which is
  location ``mu + sigma log1p(sigma Q)/Q``, scale ``sigma/sqrt(1 + sigma Q)`` and shape
  ``Q/sqrt(1 + sigma Q)`` (``generalized_gamma_mean_excess`` reads the same law).
- **Quantile from a log probability**, at most a cap ``u``: the ``y`` with ``log F(y) = log p``,
  read where ``p`` itself is below the smallest normal float64.
- **Window mean excess** ``log E[Y - a | a < Y <= a + w]``, for a window too narrow for the
  difference ``E[Y; window] - a P(window)``.  In ``x = log(y/a)`` the window is ``[0, end]``,
  ``end = log1p(w/a)``, and its weight is the law of ``log(Y/a)``.  Two quadratures, one each
  side of the mode clipped to the window, map distance from it by ``scale t/(1 - t)``, where
  ``scale`` is the local width the slope and curvature there set.

The gamma and log-normal routines are the splice's, moved with their arithmetic unchanged,
except that the gamma quantile also solves on ``log y`` where its standardised root lies below
the smallest normal float64 (``small_gamma_log_inverse``).
Imports only numpy, scipy, the standard library and sibling kernels.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy import integrate, optimize, special

from superglm.distributional.kernels._common import blocked_rows, one_plus_product
from superglm.distributional.kernels._gamma_windows import gamma_shape_scale_window_jets
from superglm.distributional.kernels._gg_log_tail import gg_log_tail_jets
from superglm.distributional.kernels._severity_primitives import logratio
from superglm.distributional.kernels.gamma import small_gamma_log_inverse
from superglm.distributional.kernels.generalized_gamma import series_l1, standard_quantile

# ``log P(lower < Y <= upper)`` per row of a parameter matrix.
type Window = Callable[[NDArray, NDArray, NDArray], NDArray]

_LOG_TINY = np.log(np.finfo(np.float64).tiny)
_LOG_HALF_SMALLEST = np.log(np.finfo(np.float64).smallest_subnormal) - np.log(2.0)
_LOG_UNIT_ROUNDOFF = -53.0 * np.log(2.0)
_LOG_TWO = np.log(2.0)
_TINY = np.finfo(np.float64).tiny
# Halvings of a bracket on log y at most 1455 wide (2^-1075 up to the largest float64) to
# below 8e-17.
_BISECTIONS = 64


def log_probability_rows(log_p: object, n_rows: int) -> NDArray[np.float64]:
    """``log p`` broadcast to the rows; refuses a missing value or one above zero."""
    values = np.broadcast_to(np.asarray(log_p, dtype=np.float64), (n_rows,))
    if not np.all(values <= 0.0):
        raise ValueError("log probabilities must be at most 0 and not missing")
    return values


def quantile_cap(upper: float) -> float:
    """The cap on a quantile; refuses anything but one positive, finite number."""
    cap = float(upper)
    if not (0.0 < cap < np.inf):
        raise ValueError(f"the quantile cap must be a positive, finite number; got {upper!r}")
    return cap


def window_rows(lower: object, width: object, n_rows: int) -> tuple[NDArray, NDArray]:
    """Window starts and widths broadcast to the rows; refuses any not positive and finite."""
    start = np.broadcast_to(np.asarray(lower, dtype=np.float64), (n_rows,))
    span = np.broadcast_to(np.asarray(width, dtype=np.float64), (n_rows,))
    if not np.all((start > 0.0) & (start < np.inf) & (span > 0.0) & (span < np.inf)):
        raise ValueError("window starts and widths must be positive, finite numbers")
    return start, span


def gamma_log_partial_moment(a, b, theta: NDArray, log_window: Window) -> NDArray[np.float64]:
    """Gamma ``(mean, cv)``: ``log m`` plus the window of the gamma at shape ``1/cv^2 + 1``.

    That law's mean ``m (1 + cv^2)`` can overflow where ``m`` does not.  Its window is then
    the same window of the response scaled by ``2^-e``, with ``2^e`` above ``1 + cv^2`` so
    the scaled mean is at most ``m``; the scaling is exact while the window's ends stay
    normal.  Elsewhere, and where ``1 + cv^2`` itself overflows, the window is read in shape
    and log scale directly.
    """
    mean, cv = theta.T
    v = cv * cv
    with np.errstate(over="ignore"):
        growth = 1.0 + v
        shifted = np.column_stack((mean * growth, cv / np.sqrt(growth)))
    finite = np.isfinite(shifted[:, 0]) & (shifted[:, 1] > 0.0)
    if np.all(finite):
        return np.log(mean) + log_window(np.asarray(a), np.asarray(b), shifted)
    lo, hi, _ = np.broadcast_arrays(a, b, mean)
    exponent = np.zeros(len(mean), dtype=np.int64)
    overflow = ~finite & np.isfinite(growth)
    exponent[overflow] = np.frexp(growth[overflow])[1]
    shifted[overflow, 0] = mean[overflow] * np.ldexp(growth[overflow], -exponent[overflow])
    low, high = np.ldexp(lo, -exponent), np.ldexp(hi, -exponent)
    # Scaling by a power of two is exact exactly when it can be undone.
    exact = (np.ldexp(low, exponent) == lo) & (np.ldexp(high, exponent) == hi)
    scaled = finite | (overflow & exact)
    log_mass = np.empty(len(mean))
    if np.any(scaled):
        log_mass[scaled] = log_window(low[scaled], high[scaled], shifted[scaled])
    rows = ~scaled
    log_mass[rows] = gamma_shape_scale_window_jets(
        lo[rows],
        hi[rows],
        1.0 / v[rows] + 1.0,
        np.log(mean[rows]) + 2.0 * np.log(cv[rows]),
        order=0,
    )[0]
    return np.log(mean) + log_mass


def log_normal_coordinates(theta: NDArray, mean_form: bool) -> tuple[NDArray, NDArray]:
    """``(mu, sigma)`` from the log-normal's natural parameters."""
    first, sigma = theta.T
    mu = np.log(first) - 0.5 * sigma**2 if mean_form else first
    return mu, sigma


def log_normal_log_partial_moment(
    a, b, theta: NDArray, mean_form: bool, location_window: Window
) -> NDArray[np.float64]:
    """Log-normal: ``log E[Y]`` plus the window of the log-normal at location ``mu + sigma^2``."""
    mu, sigma = log_normal_coordinates(theta, mean_form)
    shifted = np.column_stack((mu + sigma**2, sigma))
    log_mean = np.log(theta[:, 0]) if mean_form else mu + 0.5 * sigma**2
    return log_mean + location_window(np.asarray(a), np.asarray(b), shifted)


def generalized_gamma_log_partial_moment(
    a, b, log_mean: NDArray, mu: NDArray, sigma: NDArray, q: NDArray, location_window: Window
) -> NDArray[np.float64]:
    """Generalised gamma with a finite mean: ``log E[Y]`` plus the weighted law's window.

    ``sigma log1p(sigma Q)/Q`` is written ``sigma^2 log1p(sigma Q)/(sigma Q)``, which is
    ``sigma^2`` at ``Q = 0``.  Where ``sigma Q <= -1/2``, ``1 + sigma Q`` and its log are read
    from ``one_plus_product``: toward the finite-mean boundary ``sigma Q = -1`` the rounding
    of ``sigma Q`` alone would move them by up to ``u/(1 + sigma Q)`` relative.
    """
    sq = sigma * q
    one = one_plus_product(sigma, q)
    shift = sigma * sigma * series_l1(sq)
    near = sq <= -0.5
    shift[near] = sigma[near] * np.log(one[near]) / q[near]
    root = np.sqrt(one)
    weighted = np.column_stack((mu + shift, sigma / root, q / root))
    return log_mean + location_window(np.asarray(a), np.asarray(b), weighted)


def _pooled_inverse(inverse: Callable, a: NDArray, level: NDArray) -> NDArray[np.float64]:
    """SciPy's ``inverse(a, level)`` per row, in row blocks on the worker pool: its loop
    releases the GIL, and a block of gathered rows is one call of it."""
    out = np.empty(len(a))

    def block(start: int, stop: int) -> None:
        out[start:stop] = inverse(a[start:stop], level[start:stop])

    blocked_rows(block, len(a))
    return out


def gamma_quantile_from_log_probability(
    log_p: NDArray, theta: NDArray, u: float, log_window: Window
) -> NDArray[np.float64]:
    """Gamma ``(mean, cv)`` quantile at ``log p``, at most ``u``."""
    mean, cv = theta.T
    shape = 1.0 / (cv * cv)
    lower = log_p <= -np.log(2.0)
    quantile = np.empty(len(log_p))
    quantile[lower] = _pooled_inverse(special.gammaincinv, shape[lower], np.exp(log_p[lower]))
    quantile[~lower] = _pooled_inverse(
        special.gammainccinv, shape[~lower], -np.expm1(log_p[~lower])
    )
    with np.errstate(over="ignore", invalid="ignore"):
        quantile *= mean / shape
    below_normal = small_gamma_log_inverse(shape, log_p)[0]
    # The parent probability, Gamma scale or scaled inverse can fall outside float64 range, and
    # the inverse keeps too few bits where its root lies below the smallest normal float64.
    use_log = (log_p < _LOG_TINY) | below_normal | (quantile == 0) | ~np.isfinite(quantile)
    for i in np.flatnonzero(use_log):
        log_scale = np.log(mean[i]) - np.log(shape[i])
        log_u = np.log(u)
        log_normalizer = special.gammaln(shape[i] + 1.0)

        def residual(log_y):
            log_x = log_y - log_scale
            if log_x < _LOG_UNIT_ROUNDOFF:
                # e**(-x) <= P(shape,x)*Gamma(shape+1)/x**shape <= 1.
                return shape[i] * log_x - log_normalizer - log_p[i]
            y = u if log_y == log_u else np.exp(log_y)
            return log_window(np.asarray(0.0), np.asarray(y), theta[i : i + 1])[0] - log_p[i]

        if residual(_LOG_HALF_SMALLEST) >= 0.0:
            quantile[i] = 0.0
        elif residual(log_u) <= 0.0:
            quantile[i] = u
        else:
            quantile[i] = np.exp(optimize.brentq(residual, _LOG_HALF_SMALLEST, log_u, xtol=2e-13))
    return np.minimum(quantile, u)


def log_normal_quantile_from_log_probability(
    log_p: NDArray, theta: NDArray, u: float, mean_form: bool
) -> NDArray[np.float64]:
    """Log-normal quantile at ``log p``, at most ``u``."""
    mu, sigma = log_normal_coordinates(theta, mean_form)
    return np.exp(np.minimum(np.log(u), mu + sigma * special.ndtri_exp(log_p)))


def generalized_gamma_quantile_from_log_probability(
    log_p: NDArray, mu: NDArray, sigma: NDArray, q: NDArray, u: float
) -> NDArray[np.float64]:
    """Generalised gamma quantile at ``log p``, at most ``u``.

    Each row reads its smaller tail at a probability of at most 1/2: ``p`` itself up to the
    median, and above it ``1 - p``, from ``-expm1(log p)``, in the lower tail of ``-W``, which
    is the standardised law at shape ``-Q``.  Where that probability is below the smallest
    normal float64, or the quantile leaves float64 range, the same tail is bisected on
    ``log y`` between ``2^-1075`` (quantile 0 when the root lies below it) and ``u`` (``u``
    when ``log F(u) <= log p``).
    """
    lower = log_p <= -_LOG_TWO
    level = np.where(lower, np.exp(log_p), -np.expm1(log_p))
    sign = np.where(lower, 1.0, -1.0)
    ordinary = level >= _TINY
    w = np.full(len(log_p), np.nan)
    w[ordinary] = sign[ordinary] * standard_quantile(level[ordinary], sign[ordinary] * q[ordinary])
    with np.errstate(over="ignore", invalid="ignore"):
        quantile = np.exp(mu + sigma * w)
    deep = ~(np.isfinite(quantile) & (quantile > 0.0))
    if np.any(deep):
        with np.errstate(divide="ignore"):
            log_level = np.where(lower, log_p, np.log(level))
        quantile[deep] = _bisected_quantile(
            log_level[deep], ~lower[deep], mu[deep], sigma[deep], q[deep], u
        )
    return np.minimum(quantile, u)


def _bisected_quantile(
    log_level: NDArray, upper: NDArray, mu: NDArray, sigma: NDArray, q: NDArray, u: float
) -> NDArray[np.float64]:
    """Bisection on ``log y`` for the root of each row's log tail at ``log_level``.

    The tail is ``log S`` on ``upper`` rows and ``log F`` elsewhere; a row whose tail reads NaN
    anywhere is NaN.
    """
    unresolved = np.zeros(len(log_level), dtype=bool)

    def at_or_above(log_y: NDArray) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
        """Whether ``F(y) >= p`` and whether ``F(y) <= p``, read in each row's tail."""
        with np.errstate(over="ignore", invalid="ignore"):
            tail = gg_log_tail_jets((log_y - mu) / sigma, q, upper=upper, order=0)[0]
        unresolved[np.isnan(tail)] = True
        below, above = tail <= log_level, tail >= log_level
        return np.where(upper, below, above), np.where(upper, above, below)

    lo = np.full(len(log_level), _LOG_HALF_SMALLEST)
    hi = np.full(len(log_level), np.log(u))
    zero = at_or_above(lo)[0]
    whole = at_or_above(hi)[1]
    for _ in range(_BISECTIONS):
        mid = 0.5 * (lo + hi)
        right = at_or_above(mid)[0]
        hi = np.where(right, mid, hi)
        lo = np.where(right, lo, mid)
    quantile = np.exp(0.5 * (lo + hi))
    quantile[whole] = u
    quantile[zero] = 0.0
    quantile[unresolved] = np.nan
    return quantile


def gamma_log_window_mean_excess(a: NDArray, w: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """Gamma ``(mean, cv)``: ``log E[Y - a | a < Y <= a + w]`` per row."""
    return np.array([_gamma_ramp(float(a[i]), float(w[i]), theta[i]) for i in range(len(a))])


def log_normal_log_window_mean_excess(
    a: NDArray, w: NDArray, theta: NDArray, mean_form: bool
) -> NDArray[np.float64]:
    """Log-normal: ``log E[Y - a | a < Y <= a + w]`` per row."""
    return np.array(
        [_log_normal_ramp(float(a[i]), float(w[i]), theta[i], mean_form) for i in range(len(a))]
    )


def generalized_gamma_log_window_mean_excess(
    a: NDArray, w: NDArray, mu: NDArray, sigma: NDArray, q: NDArray
) -> NDArray[np.float64]:
    """Generalised gamma in location coordinates: ``log E[Y - a | a < Y <= a + w]`` per row."""
    return np.array(
        [
            _generalized_gamma_ramp(float(a[i]), float(w[i]), mu[i], sigma[i], q[i])
            for i in range(len(a))
        ]
    )


def _window_end(a: float, w: float) -> float:
    """``log((a + w)/a)``, kept when ``a + w`` rounds to ``a``."""
    ratio = w / a
    return np.log1p(ratio) if np.isfinite(ratio) else np.log(w) - np.log(a)


def _gamma_ramp(a: float, w: float, theta: NDArray) -> float:
    # In log response the normalizing mass is proportional to a Gamma density times y.
    end = _window_end(a, w)
    first, second = theta
    shape = 1.0 / (second * second)
    mode = logratio(first, a)
    peak = np.clip(mode, 0.0, end)
    offset = peak - mode
    rate = np.exp(np.log(shape) + offset)
    slope = -shape * np.expm1(offset) if abs(offset) < 0.5 else shape - rate
    scale = 1.0 / max(1.0, abs(slope), np.sqrt(rate))

    def log_density(delta):
        # exp(d)-1-d = d² * 1F1(1;3;d)/2, stable near the peak.
        if abs(delta) < 0.5:
            curvature = (rate * delta) * delta * (0.5 * special.hyp1f1(1, 3, delta))
        else:
            curvature = rate * (np.expm1(delta) - delta)
        return slope * delta - curvature

    return _log_ramp_mean(a, end, peak, scale, log_density)


def _log_normal_ramp(a: float, w: float, theta: NDArray, mean_form: bool) -> float:
    # In log response the normalizing mass is a normal density.
    end = _window_end(a, w)
    mu, sigma = log_normal_coordinates(theta[None, :], mean_form)
    mode = mu[0] - np.log(a)
    peak = np.clip(mode, 0.0, end)
    z_peak = (peak - mode) / sigma[0]
    scale = min(1.0, sigma[0] / max(1.0, abs(z_peak)))

    def log_density(delta):
        shift = delta / sigma[0]
        return -shift * (z_peak + 0.5 * shift)

    return _log_ramp_mean(a, end, peak, scale, log_density)


def _generalized_gamma_ramp(a: float, w: float, mu: float, sigma: float, q: float) -> float:
    # In log response the mass is the density of W = (x + log a - mu)/sigma, proportional to
    # exp(-w^2 R2(Q w)), R2(t) = (e^t - 1 - t)/t^2. About the clipped mode w_p, with s = d/sigma:
    #   log-density change = -s (w_p E1(Q w_p) + e^(Q w_p) s R2(Q s)),   E1(t) = expm1(t)/t,
    # a slope and a curvature term free of cancellation, at every Q including zero.
    end = _window_end(a, w)
    mode = mu - np.log(a)
    peak = np.clip(mode, 0.0, end)
    z_peak = (peak - mode) / sigma
    with np.errstate(over="ignore", invalid="ignore"):
        tilt = np.exp(q * z_peak)
        pull = z_peak * special.exprel(q * z_peak)
        scale = 1.0 / max(1.0, abs(pull) / sigma, np.sqrt(tilt) / sigma)

        def log_density(delta):
            shift = delta / sigma
            return -shift * (pull + tilt * shift * _half_curvature(q * shift))

        return _log_ramp_mean(a, end, peak, scale, log_density)


def _half_curvature(t: float) -> float:
    """``R2(t) = (e^t - 1 - t)/t^2``, ``1F1(1; 3; t)/2`` near zero."""
    if abs(t) < 0.5:
        return 0.5 * special.hyp1f1(1, 3, t)
    return (np.expm1(t) - t) / (t * t)


def _log_ramp_mean(
    a: float, end: float, peak: float, scale: float, log_density: Callable[[float], float]
) -> float:
    """``log E[Y - a | window]`` from the log-response density's change about ``peak``."""
    # The slope and curvature at the clipped mode set the local width.
    # Map each side separately by distance = scale*t/(1-t), so even a
    # window many widths across spends quadrature nodes near the mode.
    mass = ramp = 0.0
    pivot = min(end, peak + scale)
    log_expm1_pivot = np.log(-np.expm1(-pivot))
    for sign, extent in ((-1, peak), (1, end - peak)):
        if extent <= 0.0:
            continue
        bound = extent / (scale + extent)

        def integrand(t, payout):
            delta = sign * scale * (t / (1.0 - t))
            log_weight = log_density(delta) - 2.0 * np.log1p(-t)
            if payout:
                x = min(peak + delta, end)
                if x <= 0.0:
                    return 0.0
                # Divide expm1(x) by expm1(pivot) before integrating.
                log_weight += x - pivot + np.log(-np.expm1(-x)) - log_expm1_pivot
            return np.exp(log_weight)

        mass += integrate.quad(integrand, 0.0, bound, args=(False,), epsabs=0, epsrel=1e-10)[0]
        ramp += integrate.quad(integrand, 0.0, bound, args=(True,), epsabs=0, epsrel=1e-10)[0]
    if not (0.0 < mass < np.inf and 0.0 < ramp < np.inf):
        raise ArithmeticError("body layer moment could not be resolved in float64")
    return np.log(a) + pivot + log_expm1_pivot + np.log(ramp / mass)


__all__ = [
    "Window",
    "gamma_log_partial_moment",
    "gamma_log_window_mean_excess",
    "gamma_quantile_from_log_probability",
    "generalized_gamma_log_partial_moment",
    "generalized_gamma_log_window_mean_excess",
    "generalized_gamma_quantile_from_log_probability",
    "log_normal_coordinates",
    "log_normal_log_partial_moment",
    "log_normal_log_window_mean_excess",
    "log_normal_quantile_from_log_probability",
    "log_probability_rows",
    "quantile_cap",
    "window_rows",
]
