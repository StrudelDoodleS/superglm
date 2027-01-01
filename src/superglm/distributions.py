"""Exponential dispersion family distributions.

Each distribution provides V(mu) (variance function) and d(y, mu)
(unit deviance) needed by the PIRLS solver.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy.special import betaln, gammaln, xlogy

from superglm._roundoff import EPS
from superglm._utils import declared

# ── Numerical guard constants for positive-mean families ─────────
_POSITIVE_INIT_MIN = 1e-12  # floor for initial_mean
_POSITIVE_MU_MIN = 1e-50  # clip_mu lower bound (log → eta ≈ -115)
_POSITIVE_MU_MAX = 1e50  # clip_mu upper bound (log → eta ≈ +115)
_VARIANCE_FLOOR = 1e-100  # V(mu) floor for IRLS working weights
_FLOAT64_MIN_NORMAL = np.finfo(np.float64).tiny
_FLOAT64_SMALLEST = np.finfo(np.float64).smallest_subnormal


def _zero_dispersion_floor(phi: float) -> float:
    """``phi``, or the smallest normal float where an exact fit leaves it 0; a positive ``phi``,
    subnormal included, is the law's own and is kept."""
    return _FLOAT64_MIN_NORMAL if phi == 0.0 else phi


def no_spread(family: Distribution, y: NDArray, weights: NDArray, deviance: float) -> bool:
    """Return whether a fit is exact to rounding, leaving a continuous family's likelihood unbounded.

    Outside ``Gaussian``, only a constant positive-weight response qualifies so the decision does
    not depend on the final solver iteration.
    """
    if scale_is_known(family):
        return False
    counted = y[weights > 0.0]
    top = np.max(np.abs(counted), initial=0.0, keepdims=True)
    if not isinstance(family, Gaussian) and (top[0] == 0.0 or np.any(counted != counted[0])):
        return False
    with np.errstate(all="ignore"):
        residual = np.sqrt(deviance / np.sum(weights) * family.variance(top))
    return bool(residual[0] <= 64.0 * EPS * top[0])


def nothing_claimed(family: Distribution, y: NDArray, weights: NDArray) -> bool:
    """Return whether all positive-weight responses are zero under an unbounded positive mean domain.

    In that boundary case the intercept-only null model tends to mean 0 with null deviance and
    null log-likelihood both equal to 0.
    """
    domain = mean_domain(family)
    return domain.positive and not domain.bounded_above and not np.any(y[weights > 0.0])


def _poisson_half_deviance(y: NDArray, mu: NDArray) -> NDArray:
    """Return y*log(y/mu)-y+mu, centering its near-equality remainder."""
    result = np.array(mu, dtype=np.float64, copy=True)
    positive = y > 0.0
    response, mean = y[positive], mu[positive]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        delta = (response - mean) / mean
        ratio = response / mean
        log_ratio = np.log(ratio)
        exceptional = ~np.isfinite(log_ratio)
        log_ratio[exceptional] = np.log(response[exceptional]) - np.log(mean[exceptional])
        value = response * (log_ratio - 1.0) + mean
    close = np.abs(delta) <= 0.125
    if np.any(close):
        t = delta[close]
        # (1+t)*log1p(t)-t = sum_{n>=2} (-t)^n/[n(n-1)].
        # Through n=25 the absolute tail is <= |t|^26/[650(1-|t|)],
        # below binary64 roundoff relative to this positive remainder.
        polynomial = np.zeros_like(t)
        for n in range(25, 1, -1):
            polynomial = polynomial * t + (-1.0 if n % 2 else 1.0) / (n * (n - 1))
        value[close] = (mean[close] * t) * t * polynomial
    result[positive] = value
    return result


def _poisson_log_density(y: NDArray, mu: NDArray) -> NDArray:
    """Retain the scalar mean floor and center large-count log densities."""
    with np.errstate(over="ignore", invalid="ignore"):
        density = y * np.log(np.maximum(mu, 1e-300)) - mu - gammaln(y + 1.0)
    centered = (y >= 16.0) & (mu >= 1e-300) & np.isfinite(y) & np.isfinite(mu)
    if np.any(centered):
        from superglm.distributional.kernels.gamma import _gamma_log_normalizer

        count = y[centered]
        density[centered] = (
            _gamma_log_normalizer(count)
            - np.log(count)
            - _poisson_half_deviance(count, mu[centered])
        )
    return density


def _poisson_log_mass(y: NDArray, mu: NDArray) -> NDArray:
    """``log(mu^y e^-mu / Gamma(y + 1))`` with no floor under the mean: at a mean of 0 it is 0
    at ``y = 0`` and ``-inf`` above, as the limit is, and a mean below 1e-300, where
    ``_poisson_log_density`` floors it, keeps its own log. From ``y = 16`` it is Loader's
    (2000) saddle-point form ``-log sqrt(2 pi y) - delta(y) - (y log(y / mu) - y + mu)``.
    """
    from superglm.distributional.kernels.gamma import _gamma_log_normalizer

    count, mean = np.broadcast_arrays(
        np.asarray(y, dtype=np.float64), np.asarray(mu, dtype=np.float64)
    )
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        density = xlogy(count, mean) - mean - gammaln(count + 1.0)
    centered = (count >= 16.0) & (mean > 0.0) & np.isfinite(count) & np.isfinite(mean)
    if np.any(centered):
        k = count[centered]
        density[centered] = (
            _gamma_log_normalizer(k) - np.log(k) - _poisson_half_deviance(k, mean[centered])
        )
    return density


def _binomial_log_mass(x: NDArray, n: NDArray, p: NDArray, q: NDArray) -> NDArray:
    """``log C(n, x) p^x q^(n - x)``, with ``q = 1 - p`` formed by the caller."""
    count, trials, chance, other = np.broadcast_arrays(
        *(np.asarray(value, dtype=np.float64) for value in (x, n, p, q))
    )
    return _saddle_point_log_mass(count, trials - count, trials, trials * chance, trials * other)


def _own_share_log_likelihood(y: NDArray) -> NDArray:
    """NEON: ``y log y + (1 - y) log(1 - y)``: the log likelihood per trial of the model that fits
    each share exactly, 0 at a share of 0 or 1."""
    split = (y > 0.0) & (y < 1.0)
    share, own = y[split], np.zeros(y.shape)
    own[split] = share * np.log(share) + (1.0 - share) * np.log1p(-share)
    return own


def _saddle_point_log_mass(
    count: NDArray, rest: NDArray, trials: NDArray, count_mean: NDArray, rest_mean: NDArray
) -> NDArray:
    """The log mass of ``count`` of ``trials`` and ``rest`` left over, of the means given, in
    Loader's (2000) saddle-point form ``s(x) + s(n - x) - s(n) - D(x, n p) - D(n - x, n q)``.

    ``s(y) = log(y^y e^-y / y!) = -log sqrt(2 pi y) - delta(y)``, 0 at ``y = 0``, carries the
    factorials and ``D(y, m) = y log(y / m) - y + m`` the likelihood, small near the mode, so
    no two terms of size ``n`` cancel, as ``log n! - log x! - log (n - x)!`` and ``x log p`` do
    at large ``n``. The remainders are summed apart from the deviances, so at ``x = 0`` or
    ``x = n`` they cancel exactly and the mass keeps its digits however near 1 it is.
    """
    from superglm.distributional.kernels.gamma import _gamma_log_normalizer

    def remainder(y: NDArray) -> NDArray:
        out = np.zeros(y.shape)
        positive = (y > 0.0) & np.isfinite(y)
        if np.any(positive):
            out[positive] = _gamma_log_normalizer(y[positive]) - np.log(y[positive])
        return out

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return (
            remainder(count)
            + remainder(rest)
            - remainder(trials)
            - _poisson_half_deviance(count, count_mean)
            - _poisson_half_deviance(rest, rest_mean)
        )


def _negative_binomial_log_mass(k: NDArray, mean: NDArray, size: NDArray) -> NDArray:
    """NB2 log mass at count ``k``, mean ``mean`` and size ``size``, in Loader's (2000) form.

    ``Gamma(k + r) / (Gamma(r) k!) = r / (k + r) C(k + r, k)``, so the mass is ``r / (k + r)``
    times the binomial mass of ``k`` in ``k + r`` trials at chance ``mean / (r + mean)``. The
    trials left over are the size itself, not ``(k + r) - k``, which rounds a small size away
    beside a large count. It holds for a count or size that is not whole, as the log-gamma does.
    """
    count, location, shape = np.broadcast_arrays(
        *(np.asarray(value, dtype=np.float64) for value in (k, mean, size))
    )
    trials = count + shape
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        scale = 1.0 / (shape / trials + location / trials)
        # Where the mean left over underflows, the size is so small that its deviance rounds
        # away at any positive mean.
        rest_mean = np.maximum(shape * scale, _FLOAT64_SMALLEST)
        return (
            np.log(shape)
            - np.log(trials)
            + _saddle_point_log_mass(count, shape, trials, location * scale, rest_mean)
        )


def _gamma_log_density(y: NDArray, mu: NDArray, shape: NDArray | float) -> NDArray:
    """Use the existing GammaLS normalizer and centered scaled deviance."""
    from superglm.distributional.kernels.gamma import _gamma_log_normalizer, _scaled_ratio_terms

    response, mean, size = np.broadcast_arrays(y, mu, shape)
    density = np.empty_like(response, dtype=np.float64)
    stable = (
        np.isfinite(response)
        & (response > 0.0)
        & np.isfinite(mean)
        & (mean > 0.0)
        & np.isfinite(size)
        & (size > 0.0)
    )
    fallback = ~stable
    if np.any(stable):
        normalizer = _gamma_log_normalizer(size[stable]) - np.log(response[stable])
        try:
            _, _, deviance = _scaled_ratio_terms(
                response[stable], mean[stable], size[stable], derivative_order=0
            )
            density[stable] = normalizer - deviance
        except ValueError:
            # Fall back row by row, so one out-of-domain or unrepresentable row
            # takes the scalar API's nonfinite value without blocking the rest.
            for local, index in enumerate(np.flatnonzero(stable)):
                try:
                    _, _, deviance = _scaled_ratio_terms(
                        response[index : index + 1],
                        mean[index : index + 1],
                        size[index : index + 1],
                        derivative_order=0,
                    )
                    density[index] = normalizer[local] - deviance[0]
                except ValueError:
                    fallback[index] = True
    if np.any(fallback):
        a, value, location = size[fallback], response[fallback], mean[fallback]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            density[fallback] = (
                a * np.log(a * value / location) - a * value / location - np.log(value) - gammaln(a)
            )
    return density


def _standardized_residual(y: NDArray, mu: NDArray, scale: float) -> NDArray:
    with np.errstate(over="ignore", invalid="ignore"):
        residual = y - mu
        result = residual / scale
    overflowed = ~np.isfinite(residual) & np.isfinite(y) & np.isfinite(mu)
    if np.any(overflowed):
        result[overflowed] = y[overflowed] / scale - mu[overflowed] / scale
    return result


def _weighted_residual_square(
    y: NDArray, mu: NDArray, weights: NDArray, phi: float | NDArray
) -> NDArray:
    """Return w*(y-mu)^2/phi, recovering only unsafe intermediate ranges."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        residual = y - mu
        first = weights * residual
        second = first * residual
        result = second / phi
    zero = (weights == 0.0) | (y == mu)
    unsafe = ~zero & (
        ~np.isfinite(residual)
        | ~np.isfinite(first)
        | ~np.isfinite(second)
        | (np.abs(first) < _FLOAT64_MIN_NORMAL)
        | (np.abs(second) < _FLOAT64_MIN_NORMAL)
    )
    if np.any(unsafe):
        from superglm.distributional.kernels.gamma import _binary_product_divide

        denominator = np.broadcast_to(phi, result.shape)
        for index in np.flatnonzero(unsafe):
            difference = float(residual[index])
            if np.isnan(difference):
                # A NaN mean (a null model with no fit) has no density.
                result[index] = np.nan
                continue
            if np.isfinite(difference):
                factors = (float(weights[index]), difference, difference)
            else:
                # An overflowing difference of finite inputs has opposite
                # signs, so this scaled subtraction has no cancellation.
                scale = max(abs(float(y[index])), abs(float(mu[index])))
                difference = float(y[index]) / scale - float(mu[index]) / scale
                factors = (float(weights[index]), difference, difference, scale, scale)
            try:
                result[index] = _binary_product_divide(factors, (float(denominator[index]),))
            except ValueError:
                # Positive finite inputs reached the binary primitive: a
                # final overflow is a truly unrepresentable quadratic.
                result[index] = np.inf
    result[zero] = 0.0
    return result


@dataclass(frozen=True)
class MeanDomain:
    """Where a family's means lie, and the bands that hold a fit inside.

    The means are positive when ``positive`` and lie below ``upper``. ``clip``
    is the band a fitted mean is held in (``clip_mu``) and ``start`` the band a
    starting mean is held in (``initial_mean``); ``None`` holds nothing.
    """

    positive: bool
    upper: float
    clip: tuple[float, float] | None
    start: tuple[float, float] | None

    @property
    def bounded_above(self) -> bool:
        return self.upper < np.inf


REAL_LINE = MeanDomain(positive=False, upper=np.inf, clip=None, start=None)
# The clip must be wide enough that IRLS converges for near-separated levels.
POSITIVE = MeanDomain(
    positive=True,
    upper=np.inf,
    clip=(_POSITIVE_MU_MIN, _POSITIVE_MU_MAX),
    start=(_POSITIVE_INIT_MIN, np.inf),
)
UNIT_INTERVAL = MeanDomain(positive=True, upper=1.0, clip=(1e-7, 1 - 1e-7), start=(1e-3, 1 - 1e-3))


@dataclass(frozen=True)
class ResponseSupport:
    """The responses a family's density is defined on; ``check`` refuses any other.

    NEON: Nonnegative, strictly positive when ``positive``, or between 0 and 1
    when ``share``. ``family`` names the class in the refusal, so a subclass is
    refused in its parent's words.
    """

    family: str
    positive: bool = False
    share: bool = False

    def check(self, y: NDArray) -> None:
        if self.share:
            bad = (y < 0.0) | (y > 1.0)
            if np.any(bad):
                raise ValueError(
                    f"NEON: {self.family} family requires y between 0 and 1, but found "
                    f"{int(np.sum(bad))} values outside (e.g. {np.unique(y[bad])[:5]}). If y "
                    "counts the yeses, pass y / trials as y and sample_weight=trials."
                )
        elif self.positive:
            if np.any(y <= 0.0):
                raise ValueError(f"{self.family} family requires strictly positive y")
        elif np.any(y < 0.0):
            raise ValueError(f"{self.family} family requires nonnegative y")


@runtime_checkable
class Distribution(Protocol):
    """Protocol for exponential dispersion family distributions.

    Required: scale_known, default_link, variance, deviance_unit,
    log_likelihood.

    Optional: variance_derivative (V'(μ), used by REML W(ρ) correction;
    if absent, the correction is skipped for custom distribution objects).
    variance_second_derivative (V''(μ), used by second-order W(ρ)
    correction; Wood 2011, Appendix D).

    Optional declarations, each with the default a family that omits it takes:
    mean_domain (a ``MeanDomain``; positive means), response_support (a
    ``ResponseSupport``; any finite response), prior_weights_in_normalizer
    (the density's normalizer carries ``log w``, so a prior weight must be
    strictly positive; False) and scale_profile (the dispersion's exact REML
    profile on a fit's rows; a Gaussian-shaped approximation, with a warning).
    Each is read from the family's class (``_utils.declared``), so an object
    that forwards attribute reads to a shipped family takes the defaults.

    A class that inherits from more than one shipped family takes each declared
    fact from the first base in its method resolution order that declares it:
    ``class F(Gaussian, Binomial)`` has Gaussian's unbounded means and scale profile.
    """

    @property
    def scale_known(self) -> bool:
        """Whether the dispersion parameter φ is known (True) or estimated (False)."""
        ...

    @property
    def default_link(self) -> str:
        """Name of the canonical/default link function."""
        ...

    def variance(self, mu: NDArray) -> NDArray:
        """V(mu) — variance as a function of the mean."""
        ...

    def deviance_unit(self, y: NDArray, mu: NDArray) -> NDArray:
        """Per-observation unit deviance d(y, mu)."""
        ...

    def log_likelihood(self, y: NDArray, mu: NDArray, weights: NDArray, phi: float = 1.0) -> float:
        """Sum of weighted log-likelihood contributions."""
        ...


class Poisson:
    """Poisson distribution. V(mu) = mu."""

    mean_domain = POSITIVE
    response_support = ResponseSupport("Poisson")

    @property
    def scale_known(self) -> bool:
        return True

    @property
    def default_link(self) -> str:
        return "log"

    def variance(self, mu: NDArray) -> NDArray:
        """V(μ) = μ."""
        return mu.copy()

    def variance_derivative(self, mu: NDArray) -> NDArray:
        """V'(μ) = 1."""
        return np.ones_like(mu)

    def variance_second_derivative(self, mu: NDArray) -> NDArray:
        """V''(μ) = 0. Wood (2011) Appendix D."""
        return np.zeros_like(mu)

    def deviance_unit(self, y: NDArray, mu: NDArray) -> NDArray:
        """Unit deviance: 2[y log(y/μ) - (y - μ)]."""
        return 2.0 * _poisson_half_deviance(y, mu)

    def log_likelihood(self, y: NDArray, mu: NDArray, weights: NDArray, phi: float = 1.0) -> float:
        """Poisson log-likelihood (φ fixed at 1)."""
        carried = weights != 0.0
        return float(np.sum(weights[carried] * _poisson_log_density(y[carried], mu[carried])))


class Gaussian:
    """Gaussian distribution. V(mu) = 1."""

    mean_domain = REAL_LINE

    @property
    def scale_known(self) -> bool:
        return False

    @property
    def default_link(self) -> str:
        return "identity"

    def variance(self, mu: NDArray) -> NDArray:
        """V(μ) = 1."""
        return np.ones_like(mu)

    def variance_derivative(self, mu: NDArray) -> NDArray:
        """V'(μ) = 0."""
        return np.zeros_like(mu)

    def variance_second_derivative(self, mu: NDArray) -> NDArray:
        """V''(μ) = 0. Wood (2011) Appendix D."""
        return np.zeros_like(mu)

    def deviance_unit(self, y: NDArray, mu: NDArray) -> NDArray:
        """Gaussian unit deviance: (y - μ)^2."""
        return (y - mu) ** 2

    def scale_profile(self, y: NDArray, sample_weight: NDArray, *, weight_semantics: str):
        """The dispersion's REML profile on these rows (``reml.scale``)."""
        from superglm.reml.scale import GaussianScaleProfile
        from superglm.solvers.dispersion import dispersion_likelihood_size

        size = dispersion_likelihood_size(sample_weight, weight_semantics=weight_semantics)
        # Floor deviance at float64 rounding scale so an exact fit (such as a constant response) does not send phi to 0.
        top = float(np.max(np.abs(y), initial=0.0, where=sample_weight > 0.0)) or 1.0
        exact = float(np.sum(sample_weight)) * (EPS * min(top, 1e150)) ** 2
        return GaussianScaleProfile(size, sample_weight, weight_semantics, exact)

    def log_likelihood(self, y: NDArray, mu: NDArray, weights: NDArray, phi: float = 1.0) -> float:
        """Gaussian log-likelihood with dispersion φ = σ²."""
        # Any normal positive phi is the fitted one; only zero (an exact fit) is floored.
        phi_safe = max(phi, _FLOAT64_MIN_NORMAL)
        carried = weights != 0.0
        response, mean, mass = y[carried], mu[carried], weights[carried]
        residual = _standardized_residual(response, mean, np.sqrt(phi_safe))
        normalizer = np.log(2 * np.pi) + np.log(phi_safe)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            square = residual * residual
            ll = mass * (-0.5 * (normalizer + square))
        unsafe = ~np.isfinite(square) | ((square < _FLOAT64_MIN_NORMAL) & (response != mean))
        if np.any(unsafe):
            quadratic = _weighted_residual_square(
                response[unsafe], mean[unsafe], mass[unsafe], phi_safe
            )
            ll[unsafe] = (-0.5 * mass[unsafe]) * normalizer - 0.5 * quadratic
        return float(np.sum(ll))


class Gamma:
    """Gamma distribution. V(mu) = mu^2."""

    mean_domain = POSITIVE
    response_support = ResponseSupport("Gamma", positive=True)

    @property
    def scale_known(self) -> bool:
        return False

    @property
    def default_link(self) -> str:
        return "log"

    def variance(self, mu: NDArray) -> NDArray:
        """V(μ) = μ²."""
        return mu**2

    def variance_derivative(self, mu: NDArray) -> NDArray:
        """V'(μ) = 2μ."""
        return 2.0 * mu

    def variance_second_derivative(self, mu: NDArray) -> NDArray:
        """V''(μ) = 2. Wood (2011) Appendix D."""
        return 2.0 * np.ones_like(mu)

    def deviance_unit(self, y: NDArray, mu: NDArray) -> NDArray:
        """Unit deviance: 2[-log(y/μ) + (y - μ)/μ]."""
        from superglm.distributional.kernels.gamma import _vector_deviance_from_t

        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            delta = (y - mu) / mu
            log_ratio = np.log(y / mu)
            exceptional = ~np.isfinite(log_ratio) & (y > 0.0) & (mu > 0.0)
            log_ratio[exceptional] = np.log(y[exceptional]) - np.log(mu[exceptional])
            deviance = delta - log_ratio
        close = np.abs(delta) <= 0.125
        if np.any(close):
            deviance[close] = _vector_deviance_from_t(delta[close])
        return 2.0 * deviance

    def scale_profile(self, y: NDArray, sample_weight: NDArray, *, weight_semantics: str):
        """The dispersion's REML profile on these rows (``reml.scale``)."""
        from superglm.reml.scale import prepare_gamma_reml_scale_data

        return prepare_gamma_reml_scale_data(y, sample_weight, weight_semantics=weight_semantics)

    def log_likelihood(self, y: NDArray, mu: NDArray, weights: NDArray, phi: float = 1.0) -> float:
        """Gamma log-likelihood. Shape k = 1/φ."""
        k = 1.0 / _zero_dispersion_floor(phi)
        carried = weights != 0.0
        return float(np.sum(weights[carried] * _gamma_log_density(y[carried], mu[carried], k)))


def _log1p_ratio(numerator: NDArray, denominator: NDArray) -> NDArray:
    """Return log(1 + numerator / denominator) without an overflowing ratio."""
    top, bottom = np.broadcast_arrays(numerator, denominator)
    small = top <= bottom
    result = np.empty_like(top, dtype=np.float64)
    result[small] = np.log1p(top[small] / bottom[small])
    result[~small] = (
        np.log(top[~small]) - np.log(bottom[~small]) + np.log1p(bottom[~small] / top[~small])
    )
    return result


def _negative_binomial_log_density(y: NDArray, mu: NDArray, theta: NDArray | float) -> NDArray:
    """Finite-theta NB density, including the existing fractional-count extension.

    The beta-function identity avoids subtracting two large log Gamma values. Its own terms
    are of order ``(y + theta) log(y + theta)`` and cancel as that grows, so a positive count
    with ``y + theta`` from 1e4 on reads the saddle-point form, costlier by a factor of two or
    three, which keeps its digits at any size and through the Poisson limit. At the gate the
    two agree to about 1e-10.
    """
    count, mean, size = np.broadcast_arrays(
        np.asarray(y, dtype=np.float64),
        np.asarray(mu, dtype=np.float64),
        np.asarray(theta, dtype=np.float64),
    )
    mean_is_smaller = mean <= size
    log_mean_ratio = _log1p_ratio(mean, size)
    log_count_probability = -_log1p_ratio(size, mean)
    density = np.empty_like(mean)
    ratio = mean[mean_is_smaller] / size[mean_is_smaller]
    log_ratio_over_ratio = np.divide(
        log_mean_ratio[mean_is_smaller],
        ratio,
        out=np.ones_like(ratio),
        where=ratio > 0.0,
    )
    # size*log1p(mean/size) = mean*log1p(r)/r. Its r=0 limiting
    # factor is one even when the represented ratio itself underflows.
    density[mean_is_smaller] = -mean[mean_is_smaller] * log_ratio_over_ratio
    density[~mean_is_smaller] = -size[~mean_is_smaller] * log_mean_ratio[~mean_is_smaller]

    positive = count > 0.0
    large = positive & (count + size >= 1e4)
    ordinary = positive & ~large
    if np.any(ordinary):
        density[ordinary] += (
            -betaln(size[ordinary], count[ordinary])
            - np.log(count[ordinary])
            + count[ordinary] * log_count_probability[ordinary]
        )
    if np.any(large):
        density[large] = _negative_binomial_log_mass(count[large], mean[large], size[large])
    return density


class NegativeBinomial:
    """Negative binomial (NB2) distribution with variance ``V(mu) = mu + mu^2 / theta``.

    Parameters
    ----------
    theta : float or "auto"
        Positive NB2 size parameter (inverse of overdispersion:
        ``variance = mean + mean^2 / theta = mean + mean^2 * overdispersion``).
        Larger values mean less overdispersion; ``theta -> inf`` approaches
        Poisson. Pass ``"auto"`` to estimate ``theta`` via profile likelihood
        during ``fit()`` or jointly with smoothing parameters during
        ``fit_reml()``.
    """

    mean_domain = POSITIVE
    response_support = ResponseSupport("NegativeBinomial")

    def __init__(self, theta: float | str):
        if theta != "auto":
            if theta <= 0:
                raise ValueError(f"NB theta must be > 0, got {theta}")
        self.theta = theta

    @property
    def scale_known(self) -> bool:
        return True  # NB2 uses theta for overdispersion, so phi stays fixed at 1

    @property
    def default_link(self) -> str:
        return "log"

    def variance(self, mu: NDArray) -> NDArray:
        """V(μ) = μ + μ²/θ."""
        return mu + mu**2 / self.theta

    def variance_derivative(self, mu: NDArray) -> NDArray:
        """V'(μ) = 1 + 2μ/θ."""
        return 1.0 + 2.0 * mu / self.theta

    def variance_second_derivative(self, mu: NDArray) -> NDArray:
        """V''(μ) = 2/θ. Wood (2011) Appendix D."""
        return (2.0 / self.theta) * np.ones_like(mu)

    def deviance_unit(self, y: NDArray, mu: NDArray) -> NDArray:
        """NB2 unit deviance, ``2 [y log(y / mu) - (y + theta) log((y + theta) / (mu + theta))]``.

        Each row is within a few ``u`` of its value and never negative, at every
        ``theta``; ``superglm._nb2_deviance`` gives the algorithms and their bounds.
        """
        from superglm._nb2_deviance import unit_deviance

        return unit_deviance(y, mu, float(self.theta))

    def log_likelihood(self, y: NDArray, mu: NDArray, weights: NDArray, phi: float = 1.0) -> float:
        """NB2 log-likelihood: Σ w[log Γ(y+θ) - log Γ(θ) - log Γ(y+1) + θ log(θ/(μ+θ)) + y log(μ/(μ+θ))]."""
        carried = np.asarray(weights) != 0.0
        ll = _negative_binomial_log_density(y[carried], mu[carried], self.theta)
        return float(np.sum(weights[carried] * ll))


class Binomial:
    """NEON: Binomial distribution of a share of yeses, with variance ``V(mu) = mu * (1 - mu)``.

    NEON: ``y`` is 0 or 1 for a row of one trial. For a row of several trials it is the share
    of yeses, with the number of trials as ``sample_weight`` under the default
    ``weight_semantics="prior"``: 30 yeses in 200 trials is ``y = 0.15`` at weight 200. The same
    rows written out one a trial give the same model, given the same knots and the same value for
    blanks: knots placed by ``"quantile_rows"`` or ``"quantile_tempered"``, the average of
    ``missing="average"`` and BIC count rows, not trials. Errors measured from the spread between
    rows (``sandwich_covariance()`` without ``cluster=``, ``offset_check()``, ``curve_check()``,
    ``compare()``, ``vuong_test()``) take each row as one observation. Rows of 0 and 1 under
    ``weight_semantics="frequency"``, where a weight says how often a row occurred, count trials.
    A share is read as the nearest whole count of yeses over its trials and may lie less than
    0.001 from it, so three decimals are enough. Fractional weights fit on rows of 0 and 1, with
    a :class:`PriorWeightLatticeWarning`.
    """

    mean_domain = UNIT_INTERVAL
    response_support = ResponseSupport("Binomial", share=True)

    @property
    def scale_known(self) -> bool:
        return True

    @property
    def default_link(self) -> str:
        return "logit"

    def variance(self, mu: NDArray) -> NDArray:
        """V(μ) = μ(1 − μ)."""
        return mu * (1 - mu)

    def variance_derivative(self, mu: NDArray) -> NDArray:
        """V'(μ) = 1 − 2μ."""
        return 1.0 - 2.0 * mu

    def variance_second_derivative(self, mu: NDArray) -> NDArray:
        """V''(μ) = -2. Wood (2011) Appendix D."""
        return -2.0 * np.ones_like(mu)

    def deviance_unit(self, y: NDArray, mu: NDArray) -> NDArray:
        """NEON: Binomial unit deviance: 2[y log(y/μ) + (1-y) log((1-y)/(1-μ))]."""
        mu_safe = np.clip(mu, 1e-15, 1 - 1e-15)
        # NEON: At y of 0 or 1 the model that fits each row exactly has log likelihood 0.
        deviance = -2 * (y * np.log(mu_safe) + (1 - y) * np.log1p(-mu_safe))
        split = (y > 0.0) & (y < 1.0)
        if np.any(split):
            # NEON: D(y, μ) + D(1-y, 1-μ), D(a, m) = a log(a/m) - a + m: never below 0 near y = μ.
            exact = _poisson_half_deviance(y, mu_safe) + _poisson_half_deviance(1 - y, 1 - mu_safe)
            deviance = np.where(split, 2 * exact, deviance)
        return deviance

    def log_likelihood(self, y: NDArray, mu: NDArray, weights: NDArray, phi: float = 1.0) -> float:
        """Bernoulli log-likelihood."""
        mu_safe = np.clip(mu, 1e-15, 1 - 1e-15)
        ll = y * np.log(mu_safe) + (1 - y) * np.log1p(-mu_safe)
        # A zero-weight row adds an exact 0 whatever its mean, as for the other families,
        # including a row with none (NaN).
        return float(np.sum(np.where(weights != 0.0, weights * ll, 0.0)))


class Tweedie:
    """Tweedie distribution. V(mu) = mu^p, with p in (1, 2).

    Parameters
    ----------
    p : float
        Power parameter. Must be in (1, 2).
        p → 1 approaches Poisson, p → 2 approaches Gamma.
    """

    mean_domain = POSITIVE
    response_support = ResponseSupport("Tweedie")
    # The compound-Poisson normalizer carries log w.
    prior_weights_in_normalizer = True

    def __init__(self, p: float):
        if not 1 < p < 2:
            raise ValueError(f"Tweedie p must be in (1, 2), got {p}")
        self.p = p

    @property
    def scale_known(self) -> bool:
        return False

    @property
    def default_link(self) -> str:
        return "log"

    def variance(self, mu: NDArray) -> NDArray:
        """V(μ) = μᵖ."""
        return np.power(mu, self.p)

    def variance_derivative(self, mu: NDArray) -> NDArray:
        """V'(μ) = p·μᵖ⁻¹."""
        return self.p * np.power(mu, self.p - 1)

    def variance_second_derivative(self, mu: NDArray) -> NDArray:
        """V''(μ) = p(p-1)·μᵖ⁻². Wood (2011) Appendix D."""
        return self.p * (self.p - 1) * np.power(mu, self.p - 2)

    def deviance_unit(self, y: NDArray, mu: NDArray) -> NDArray:
        """Tweedie unit deviance evaluated without close-mean cancellation."""
        from superglm._tweedie import tweedie_unit_deviance

        return tweedie_unit_deviance(y, mu, self.p)

    def scale_profile(self, y: NDArray, sample_weight: NDArray, *, weight_semantics: str):
        """The dispersion's REML profile on these rows (``reml.scale``)."""
        from superglm.reml.scale import TweedieScaleProfile, prepare_tweedie_reml_scale_data

        return TweedieScaleProfile(
            prepare_tweedie_reml_scale_data(
                y, sample_weight, self.p, weight_semantics=weight_semantics
            ),
            weight_semantics=weight_semantics,
        )

    def log_likelihood(self, y: NDArray, mu: NDArray, weights: NDArray, phi: float = 1.0) -> float:
        """Tweedie log-likelihood via the Dunn–Smyth series."""
        from superglm._tweedie import tweedie_logpdf

        logpdf = tweedie_logpdf(y, mu, _zero_dispersion_floor(phi), self.p, weights=weights)
        return float(np.sum(logpdf))


#: The family classes this module ships. Arithmetic is decided by membership of
#: the exact type, so a subclass never inherits a closed form.
SHIPPED_FAMILIES = (Gaussian, Poisson, Binomial, Gamma, NegativeBinomial, Tweedie)

DISTRIBUTION_SHORTCUTS: dict[str, type] = {
    "poisson": Poisson,
    "gaussian": Gaussian,
    "gamma": Gamma,
    "binomial": Binomial,
}


def resolve_distribution(
    family: str | Distribution,
) -> Distribution:
    """Convert string shorthand to distribution object, or pass through.

    Parameter-free families can be specified as strings (``"poisson"``,
    ``"gaussian"``, ``"gamma"``, ``"binomial"``).  Parameterized families
    (Tweedie, NB2) must be passed as Distribution objects::

        from superglm import families
        resolve_distribution(families.tweedie(p=1.5))
    """
    if not isinstance(family, str):
        return family
    if family in DISTRIBUTION_SHORTCUTS:
        return DISTRIBUTION_SHORTCUTS[family]()
    if family in ("tweedie", "negative_binomial"):
        raise ValueError(
            f"'{family}' requires parameters.  "
            f"Use families.tweedie(p=...) or families.nb2(theta=...) instead of a string."
        )
    raise ValueError(
        f"Unknown distribution '{family}'. Use 'poisson', 'gaussian', 'gamma', 'binomial', "
        f"or pass a Distribution object (e.g. families.tweedie(p=1.5))."
    )


# ── Family-aware helpers ───────────────────────────────────────────


def mean_domain(family: object) -> MeanDomain:
    """The family's declared ``mean_domain``; positive means for one that declares none."""
    return declared(family, "mean_domain", POSITIVE)


def scale_is_known(family: object) -> bool:
    """The family's ``scale_known``; a family that does not say fits with a known dispersion."""
    return getattr(family, "scale_known", True)


def prior_weights_in_normalizer(family: object) -> bool:
    """Whether a prior weight enters the density's normalizer, so it must be strictly positive."""
    return declared(family, "prior_weights_in_normalizer", False)


def validate_response(y: NDArray, family: Distribution) -> None:
    """Validate the response vector for the given family.

    Raises ValueError for a response outside the family's declared
    ``response_support`` (NEON: outside 0 to 1 for binomial, negative for Poisson),
    then runs the family's own ``validate_response`` hook.
    """
    if not np.all(np.isfinite(y)):
        raise ValueError("Response y must contain only finite values")
    support = declared(family, "response_support")
    if support is not None:
        support.check(y)

    custom_hook = getattr(family, "validate_response", None)
    hook_function = getattr(custom_hook, "__func__", custom_hook)
    if callable(custom_hook) and hook_function is not validate_response:
        custom_hook(y)


def initial_mean(y: NDArray, weights: NDArray, family: Distribution) -> float:
    """Weighted mean of y, clipped to the valid range for the family.

    For positive-response families (Poisson, Gamma, NB, Tweedie), use the raw
    weighted mean with only a small positive floor so sparse or near-separated
    fits are not biased upward by an arbitrary pseudo-response.
    For binomial, the raw weighted mean is clipped to (eps, 1-eps).
    For Gaussian, use the raw weighted mean with no positivity clipping.
    """
    response = np.asarray(y, dtype=np.float64)
    mass = np.asarray(weights, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        products = mass * response
        total = float(np.sum(mass))
        numerator = float(np.sum(products))
        if total == 0.0:
            raise ZeroDivisionError("Weights sum to zero, can't be normalized")
        y_bar = float(np.divide(numerator, total))
    unsafe_products = (mass != 0.0) & (response != 0.0) & (np.abs(products) < _FLOAT64_MIN_NORMAL)
    if not np.isfinite(total) or not np.isfinite(y_bar) or np.any(unsafe_products):
        from fractions import Fraction

        # Global rescaling can discard a small weight before its large
        # response rescues the product. Sum the original binary inputs
        # exactly on this exceptional path and round only the final ratio.
        exact_total = Fraction(0)
        exact_numerator = Fraction(0)
        for value, weight in zip(response, mass):
            exact_weight = Fraction.from_float(float(weight))
            exact_total += exact_weight
            exact_numerator += exact_weight * Fraction.from_float(float(value))
        y_bar = float(exact_numerator / exact_total)
    band = mean_domain(family).start
    return y_bar if band is None else float(np.clip(y_bar, *band))


def clip_mu(mu: NDArray, family: Distribution) -> NDArray:
    """Clip predicted means to the band the family's ``mean_domain`` declares."""
    band = mean_domain(family).clip
    return mu if band is None else np.clip(mu, *band)


def prior_weight_log_density(
    family: Distribution,
    y: NDArray,
    mu: NDArray,
    weights: NDArray,
    phi: float,
) -> NDArray | None:
    """Return the per-row EDM prior-weight log density, or None for a custom family.

    Each shipped family is closed under the EDM prior-weight construction
    (``w Y`` is in the same family at parameters scaled by ``w``), so each form
    is exact and reduces to the family's ``log_likelihood`` at ``w == 1``. A
    zero-weight row contributes exactly zero. For Poisson and the negative
    binomial exactness holds on the lattice where ``w * y`` is a non-negative
    integer (``y = count / exposure``, ``w = exposure``); off it the
    ``gammaln`` factor interpolates the counting density, which moves the
    reported log-likelihood (and, for NB, ``theta_hat``). The mean-dependent
    part equals the frequency form in every case, so both contracts share
    ``beta_hat``; only the normalizer differs.
    """
    w = np.asarray(weights, dtype=np.float64)
    if isinstance(family, Gaussian):
        # N(mu, phi / w): the residual arm w r^2 / (2 phi) is already the
        # frequency arm, and only the per-row normalizer moves. Any normal positive phi
        # is the fitted one; only zero (an exact fit) is floored.
        phi_safe = max(phi, _FLOAT64_MIN_NORMAL)
        carried = w > 0.0
        contribution = np.zeros_like(w)
        quadratic = _weighted_residual_square(y[carried], mu[carried], w[carried], phi_safe)
        contribution[carried] = (
            0.5 * (np.log(np.maximum(w[carried], 1e-300)) - np.log(2 * np.pi) - np.log(phi_safe))
            - 0.5 * quadratic
        )
        return contribution
    if isinstance(family, Gamma):
        # Shape w/phi, scale mu phi/w. The shape enters lgamma per row, so
        # this is genuinely a row scan rather than sum(w) times a scalar.
        carried = w > 0.0
        contribution = np.zeros_like(w)
        with np.errstate(over="ignore"):
            shape = w[carried] / max(phi, _FLOAT64_MIN_NORMAL)
        contribution[carried] = _gamma_log_density(y[carried], mu[carried], shape)
        return contribution
    if isinstance(family, Poisson):
        # w Y ~ Poisson(w mu) on the lattice w^-1 Z.
        wy = w * y
        with np.errstate(divide="ignore", invalid="ignore"):
            contribution = (
                wy * np.log(np.maximum(mu, 1e-300))
                + wy * np.log(np.maximum(w, 1e-300))
                - w * mu
                - gammaln(wy + 1.0)
            )
        # Preserve the two existing mean/weight log floors. Where neither
        # is active, the exact scaled Poisson law admits the centered form.
        centered = (w >= 1e-300) & (mu >= 1e-300) & (wy >= 16.0)
        if np.any(centered):
            contribution[centered] = _poisson_log_density(wy[centered], (w * mu)[centered])
        return np.where(w > 0.0, contribution, 0.0)
    if isinstance(family, NegativeBinomial):
        # w Y ~ NB2(w mu, w theta): the negative binomial is infinitely
        # divisible, so this extends to fractional w.
        # ``theta`` is declared ``float | str`` because the family accepts
        # "auto"; by the time a likelihood is evaluated the profile has
        # resolved it to a number.
        theta = float(family.theta)
        carried = w > 0.0
        contribution = np.zeros_like(w)
        contribution[carried] = _negative_binomial_log_density(
            w[carried] * y[carried], w[carried] * mu[carried], w[carried] * theta
        )
        return contribution
    if isinstance(family, Binomial):
        # w is the trial count and y the success proportion (R's binomial
        # convention). On y in {0, 1} the coefficient is exactly 1, so the prior
        # and frequency forms coincide.
        mu_safe = np.clip(mu, 1e-15, 1 - 1e-15)
        wy = w * y
        contribution = wy * np.log(mu_safe) + (w - wy) * np.log1p(-mu_safe)
        shared = (w > 0.0) & (wy != 0.0) & (wy != w)
        if np.any(shared):
            chance = mu_safe[shared]
            contribution[shared] = _binomial_log_mass(wy[shared], w[shared], chance, 1 - chance)
        return np.where(w > 0.0, contribution, 0.0)
    if isinstance(family, Tweedie):
        # Already the prior form: the compound-Poisson density evaluator takes
        # the weight into its own normalizer.
        from superglm._tweedie import tweedie_logpdf

        phi_safe = _zero_dispersion_floor(phi)
        return np.asarray(tweedie_logpdf(y, mu, phi_safe, family.p, weights=w), dtype=np.float64)
    return None


def _frequency_weight_log_likelihood(
    family: Distribution,
    y: NDArray,
    mu: NDArray,
    weights: NDArray,
    phi: float,
) -> float:
    """Return ``sum(w_i * log f(y_i; mu_i, phi))``."""
    if isinstance(family, Tweedie):
        # The family's own method applies w as a prior weight, so the
        # replication form has to be assembled from unit-weight rows.
        from superglm._tweedie import tweedie_logpdf

        w = np.asarray(weights, dtype=np.float64)
        # A zero-weight row adds an exact 0 whatever its mean (NaN where it has none) or
        # response, so its density is not evaluated: each row's density is its own.
        carried = w != 0.0
        if not np.any(carried):
            return 0.0
        y_carried = np.asarray(y, dtype=np.float64)[carried]
        mu_carried = np.asarray(mu, dtype=np.float64)[carried]
        logpdf = tweedie_logpdf(
            y_carried,
            mu_carried,
            _zero_dispersion_floor(phi),
            family.p,
            weights=np.ones(y_carried.size),
        )
        return float(np.sum(w[carried] * logpdf))
    return float(family.log_likelihood(y, mu, weights, phi))


def weighted_log_likelihood(
    family: Distribution,
    y: NDArray,
    mu: NDArray,
    weights: NDArray,
    phi: float = 1.0,
    *,
    weight_semantics: str,
    report_contract: bool = True,
) -> float:
    """Return the log-likelihood the declared weight contract defines.

    A custom distribution that SuperGLM does not ship owns its own weight
    contract, because only it knows its normalizer; its ``log_likelihood`` is
    used as written and a mismatch with a declared ``"prior"`` contract is
    reported rather than silently substituted.  ``report_contract=False``
    leaves that report out, for rows whose fit already gave it.
    """
    if weight_semantics in ("frequency", "case"):
        return _frequency_weight_log_likelihood(family, y, mu, weights, phi)
    if weight_semantics != "prior":
        raise ValueError(
            f"weight_semantics must be 'prior', 'frequency', or 'case', got {weight_semantics!r}",
        )
    density = prior_weight_log_density(family, y, mu, weights, phi)
    if density is not None:
        return float(np.sum(density, dtype=np.float64))
    # At unit weight (zero-weight rows included) the two contracts are the same
    # likelihood, so there is no mismatch to report.
    carried = np.asarray(weights, dtype=np.float64)
    if np.all((carried == 0.0) | (carried == 1.0)) or not report_contract:
        return float(family.log_likelihood(y, mu, weights, phi))
    warnings.warn(
        f"{type(family).__name__} is not a SuperGLM-shipped family, so its EDM "
        "prior-weight normalizer cannot be derived here. Its own log_likelihood "
        "is being used unchanged, which reports sum(w * log f(y; mu, phi)) -- "
        "the frequency form -- while the rest of the fit follows "
        "weight_semantics='prior'. Implement the prior-weight normalizer on the "
        "family, or fit with weight_semantics='frequency'.",
        UserWarning,
        stacklevel=2,
    )
    return float(family.log_likelihood(y, mu, weights, phi))
