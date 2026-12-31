"""Family-correct profiling of REML dispersion terms."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import digamma, gammaln, polygamma, zeta

from superglm._tweedie import TweedieRows, solve_log_phi
from superglm._utils import declared
from superglm.solvers.dispersion import (
    CASE_WEIGHTS,
    FREQUENCY_WEIGHTS,
    PRIOR_WEIGHTS,
    SummedRows,
)

_GAMMA_ASYMPTOTIC_SHAPE = 100.0


@dataclass(frozen=True)
class ProfiledScaleTerm:
    """Minimized scale-dependent part of Wood's REML criterion."""

    phi: float
    inverse_phi: float
    criterion: float
    d_inverse_phi_d_penalized_deviance: float


class _LazyGammaScaleTerm(ProfiledScaleTerm):
    """Gamma prior-arm term computing ``d(1/phi)/d(Dp)`` on first read.

    The derivative's trigamma pass is the profiler's most expensive operation
    and is unread for rejected trials, the boot evaluation and the post-fit
    recompute. Values and the ``FloatingPointError`` contract match the eager
    path; pickle and ``deepcopy`` reduce it to an eager ``ProfiledScaleTerm``
    so the weight arrays never travel with a serialized term.
    """

    # Set through ``object.__setattr__`` below (the parent dataclass is
    # frozen); declared here so the attribute surface is statically visible.
    _profile_data: GammaScaleProfileData
    _penalty_nullity: float
    _derivative: float | None

    def __init__(
        self,
        *,
        phi: float,
        inverse_phi: float,
        criterion: float,
        profile_data: GammaScaleProfileData,
        penalty_nullity: float,
    ) -> None:
        object.__setattr__(self, "phi", phi)
        object.__setattr__(self, "inverse_phi", inverse_phi)
        object.__setattr__(self, "criterion", criterion)
        object.__setattr__(self, "_profile_data", profile_data)
        object.__setattr__(self, "_penalty_nullity", penalty_nullity)
        object.__setattr__(self, "_derivative", None)

    @property  # type: ignore[override]
    def d_inverse_phi_d_penalized_deviance(self) -> float:
        value = self._derivative
        if value is None:
            value = float(
                _gamma_inverse_shape_derivative(
                    self.inverse_phi,
                    self._profile_data.scaled_curvature(self.inverse_phi, self._penalty_nullity),
                )
            )
            if not np.isfinite(value):
                raise FloatingPointError("Gamma REML scale derivative is not representable")
            object.__setattr__(self, "_derivative", value)
        return value

    def __reduce__(self):
        return (
            ProfiledScaleTerm,
            (
                self.phi,
                self.inverse_phi,
                self.criterion,
                self.d_inverse_phi_d_penalized_deviance,
            ),
        )


@dataclass(frozen=True)
class GammaScaleProfileData:
    """Fit-invariant sufficient statistics for saturated Gamma likelihoods.

    Under ``"frequency"`` two scalars are sufficient. Under ``"prior"`` row
    ``i`` has shape ``w_i / phi`` and the saturated arm is
    ``sum_i G(w_i k)``, ``G(a) = a log a - a - log Gamma(a)``, so the weights
    are kept collapsed onto their distinct values with multiplicities (exact;
    unit weights reproduce the frequency arithmetic bit for bit).
    """

    sum_weight: float
    sum_weight_log_y: float
    weight_semantics: str = FREQUENCY_WEIGHTS
    distinct_weight: NDArray | None = field(default=None, repr=False, compare=False)
    weight_multiplicity: NDArray | None = field(default=None, repr=False, compare=False)
    # Per-fit prior-arm state: ``_profile_cache`` memoizes results by exact
    # ``(Dp, Mp)`` key, and ``_warm_history`` keeps recent roots for a secant
    # start. Neither is consulted under ``"frequency"``.
    _profile_cache: dict = field(default_factory=dict, repr=False, compare=False)
    _warm_history: list = field(default_factory=list, repr=False, compare=False)
    _uniform_multiplicity: bool = field(default=False, repr=False, compare=False)

    def profile(self, penalized_deviance: float, penalty_nullity: float) -> ProfiledScaleTerm:
        return profile_gamma_reml_scale(self, penalized_deviance, penalty_nullity)

    def phi(self, penalized_deviance: float, penalty_nullity: float) -> float:
        return self.profile(penalized_deviance, penalty_nullity).phi

    def no_residual_size(self, penalty_nullity: float) -> bool:
        return 2.0 * self.sum_weight <= penalty_nullity

    def __post_init__(self) -> None:
        values = np.asarray(
            [self.sum_weight, self.sum_weight_log_y],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)) or self.sum_weight <= 0.0:
            raise ValueError(
                "Gamma scale sufficient statistics must be finite with positive weight"
            )
        if self.weight_semantics not in (PRIOR_WEIGHTS, FREQUENCY_WEIGHTS, CASE_WEIGHTS):
            raise ValueError(
                "weight_semantics must be 'prior', 'frequency', or 'case', "
                f"got {self.weight_semantics!r}"
            )
        if self.weight_semantics == PRIOR_WEIGHTS and (
            self.distinct_weight is None or self.weight_multiplicity is None
        ):
            raise ValueError("prior-weight Gamma scale data requires the retained row weights")
        object.__setattr__(self, "sum_weight", float(self.sum_weight))
        object.__setattr__(self, "sum_weight_log_y", float(self.sum_weight_log_y))
        if self.weight_semantics == PRIOR_WEIGHTS and self.weight_multiplicity is not None:
            # All-distinct weights carry multiplicity exactly 1.0 everywhere;
            # ``sum(1.0 * f)`` and ``sum(f)`` are the same bits, so the scale
            # methods may skip that multiply pass when this holds.
            object.__setattr__(
                self,
                "_uniform_multiplicity",
                bool(np.all(self.weight_multiplicity == 1.0)),
            )

    def _row_arguments(self, shape: float) -> tuple[NDArray, NDArray]:
        """Return the per-row shapes and their multiplicities.

        ``__post_init__`` refuses prior-weight data without them, so this
        narrowing cannot fail; it is written out so the retained arrays carry
        their non-optional type to every arithmetic site below.
        """
        assert self.distinct_weight is not None
        assert self.weight_multiplicity is not None
        return self.distinct_weight * shape, self.weight_multiplicity

    def _weighted_total(self, values: NDArray) -> float:
        """Sum per-distinct-weight contributions with their multiplicities.

        When every multiplicity is exactly ``1.0`` the multiply is the
        identity on every element, so skipping it returns the same bits for
        one fewer full-array pass.
        """
        assert self.weight_multiplicity is not None
        if self._uniform_multiplicity:
            return float(np.sum(values))
        return float(np.sum(self.weight_multiplicity * values))

    def saturated_normalizer(self, shape: float) -> float:
        """Return the shape-dependent part of the saturated log-likelihood."""
        if self.weight_semantics != PRIOR_WEIGHTS:
            return self.sum_weight * _gamma_saturated_normalizer(shape)
        argument, _ = self._row_arguments(shape)
        return self._weighted_total(_gamma_saturated_normalizer_array(argument, assume_sorted=True))

    def saturated_log_shape_score(self, shape: float) -> float:
        """Return ``k d(l_sat)/dk``, the saturated arm of the log-shape score."""
        if self.weight_semantics != PRIOR_WEIGHTS:
            return self.sum_weight * _shape_times_log_minus_digamma(shape)
        argument, _ = self._row_arguments(shape)
        return self._weighted_total(
            _shape_times_log_minus_digamma_array(argument, assume_sorted=True)
        )

    def scaled_curvature(self, shape: float, penalty_nullity: float) -> float:
        """Return ``k**2 d2Q/dk2`` without squaring extreme shapes.

        The curvature can overflow when ``shape**2`` underflows; the product
        stays near ``1`` as the shape vanishes and near ``sum(w)/2`` as it
        grows. The frequency arm keeps its own association of the expansions.
        """
        if self.weight_semantics != PRIOR_WEIGHTS:
            sum_weight = self.sum_weight
            if shape < 1.0e-4:
                zeta_2 = np.pi**2 / 6.0
                zeta_3 = 1.2020569031595942
                zeta_4 = np.pi**4 / 90.0
                return float(
                    sum_weight
                    - 0.5 * penalty_nullity
                    - sum_weight * shape
                    + sum_weight
                    * (zeta_2 * shape**2 - 2.0 * zeta_3 * shape**3 + 3.0 * zeta_4 * shape**4)
                )
            if shape < _GAMMA_ASYMPTOTIC_SHAPE:
                return float(
                    sum_weight * shape**2 * _trigamma_minus_inverse(shape) - 0.5 * penalty_nullity
                )
            inverse = 1.0 / shape
            return float(
                0.5 * (sum_weight - penalty_nullity)
                + sum_weight * (inverse / 6.0 - inverse**3 / 30.0 + inverse**5 / 42.0)
            )
        argument, _ = self._row_arguments(shape)
        return (
            self._weighted_total(_scaled_trigamma_minus_inverse_array(argument, assume_sorted=True))
            - 0.5 * penalty_nullity
        )


def prepare_gamma_reml_scale_data(
    y: NDArray,
    sample_weight: NDArray,
    *,
    weight_semantics: str,
) -> GammaScaleProfileData:
    """Validate rows once and reduce them to Gamma saturated-likelihood statistics."""
    if weight_semantics not in (PRIOR_WEIGHTS, FREQUENCY_WEIGHTS, CASE_WEIGHTS):
        raise ValueError(
            f"weight_semantics must be 'prior', 'frequency', or 'case', got {weight_semantics!r}",
        )
    y = np.asarray(y, dtype=np.float64)
    sample_weight = np.asarray(sample_weight, dtype=np.float64)
    if y.ndim != 1 or sample_weight.shape != y.shape:
        raise ValueError("y and sample_weight must be one-dimensional with matching shape")
    if (
        not np.all(np.isfinite(y))
        or np.any(y <= 0.0)
        or not np.all(np.isfinite(sample_weight))
        or np.any(sample_weight < 0.0)
    ):
        raise ValueError("Gamma scale profiling requires positive y and non-negative weights")
    if weight_semantics != PRIOR_WEIGHTS:
        with np.errstate(over="ignore", invalid="ignore"):
            sum_weight = float(np.sum(sample_weight, dtype=np.float64))
            sum_weight_log_y = float(np.sum(sample_weight * np.log(y), dtype=np.float64))
        if sum_weight <= 0.0:
            raise ValueError("Gamma scale profiling requires positive total weight")
        return GammaScaleProfileData(
            sum_weight=sum_weight,
            # Elementwise reduction avoids BLAS thread-launch overhead here.
            sum_weight_log_y=sum_weight_log_y,
            weight_semantics=weight_semantics,
        )
    # A zero prior weight is a row of infinite variance: it leaves the
    # likelihood and the residual d.f. (log Gamma(0) is not finite).
    carried = sample_weight > 0.0
    likelihood_size = float(np.count_nonzero(carried))
    if likelihood_size <= 0.0:
        raise ValueError("Gamma scale profiling requires at least one positive prior weight")
    distinct_weight, multiplicity = np.unique(sample_weight[carried], return_counts=True)
    with np.errstate(over="ignore", invalid="ignore"):
        sum_log_y = float(np.sum(np.log(y[carried]), dtype=np.float64))
    return GammaScaleProfileData(
        sum_weight=likelihood_size,
        sum_weight_log_y=sum_log_y,
        weight_semantics=PRIOR_WEIGHTS,
        distinct_weight=distinct_weight,
        weight_multiplicity=multiplicity.astype(np.float64),
    )


def gaussian_saturated_log_weight(sample_weight: NDArray, *, weight_semantics: str) -> float:
    """Return the Gaussian saturated term's weight-only part.

    Under ``"prior"`` each row's saturated density is ``N(y_i; y_i, phi/w_i)``,
    whose normalizer is ``0.5 log(w_i / (2 pi phi))``.  The ``0.5 log w_i`` part
    carries no ``phi`` and no ``lambda``, so it cannot move the profiled
    dispersion or the selected smoothing parameters; it is returned and applied
    anyway so that the published criterion is the restricted log-likelihood
    rather than the restricted log-likelihood plus an unnamed constant, which
    is what makes a cross-package comparison meaningful.  Under ``"frequency"``
    a weight replicates a unit-weight row, so the term is zero and no weight is
    read.  The likelihood size is ``dispersion_likelihood_size``'s.
    """
    if weight_semantics not in (PRIOR_WEIGHTS, FREQUENCY_WEIGHTS, CASE_WEIGHTS):
        raise ValueError(
            f"weight_semantics must be 'prior', 'frequency', or 'case', got {weight_semantics!r}",
        )
    if weight_semantics != PRIOR_WEIGHTS:
        return 0.0
    if isinstance(weight_semantics, SummedRows):
        return 0.5 * weight_semantics.logs
    weights = np.asarray(sample_weight, dtype=np.float64)
    return float(0.5 * np.sum(np.log(weights[weights > 0.0]), dtype=np.float64))


def _gaussian_reml_log_phi(
    penalized_deviance: float,
    likelihood_size: float,
    penalty_nullity: float,
) -> tuple[float, float]:
    """``(log phi, n - Mp)`` at the Gaussian REML profile's optimum, ``phi = Dp / (n - Mp)``.

    Raises where the profile has no interior optimum (``Dp <= 0`` or ``n - Mp
    <= 0``) or where ``phi`` or ``1 / phi`` is not a finite float64.
    """
    values = np.asarray([penalized_deviance, likelihood_size, penalty_nullity], dtype=np.float64)
    if not np.all(np.isfinite(values)) or penalized_deviance <= 0.0:
        raise ValueError("Gaussian profile inputs must be finite with positive deviance")
    residual_size = likelihood_size - penalty_nullity
    if penalty_nullity < 0.0 or residual_size <= 0.0:
        raise ValueError("Gaussian REML profile requires positive residual likelihood size")
    log_phi = float(np.log(penalized_deviance) - np.log(residual_size))
    if abs(log_phi) > float(np.log(np.finfo(np.float64).max)):
        raise FloatingPointError("Gaussian REML scale profile is not representable")
    return log_phi, residual_size


def gaussian_reml_scale_phi(
    penalized_deviance: float,
    likelihood_size: float,
    penalty_nullity: float,
) -> float:
    """The Gaussian REML profile's ``phi``, without the derivative only the REML search reads.

    ``profile_gaussian_reml_scale(...).phi`` bit for bit wherever that
    returns; it also returns where only ``d(1/phi)/d(Dp) = -(n - Mp) /
    Dp^2`` overflows, at ``Dp`` below about ``1e-154``.
    """
    log_phi, _ = _gaussian_reml_log_phi(
        float(penalized_deviance), float(likelihood_size), float(penalty_nullity)
    )
    return float(np.exp(log_phi))


def profile_gaussian_reml_scale(
    penalized_deviance: float,
    likelihood_size: float,
    penalty_nullity: float,
    *,
    saturated_log_weight: float = 0.0,
) -> ProfiledScaleTerm:
    """Return the full closed-form Gaussian scale term from Wood's criterion."""
    penalized_deviance = float(penalized_deviance)
    likelihood_size = float(likelihood_size)
    penalty_nullity = float(penalty_nullity)
    saturated_log_weight = float(saturated_log_weight)
    if not np.isfinite(saturated_log_weight):
        raise ValueError("Gaussian profile inputs must be finite with positive deviance")
    log_phi, residual_size = _gaussian_reml_log_phi(
        penalized_deviance, likelihood_size, penalty_nullity
    )
    log_derivative_magnitude = float(np.log(residual_size) - 2.0 * np.log(penalized_deviance))
    if log_derivative_magnitude > float(np.log(np.finfo(np.float64).max)):
        raise FloatingPointError("Gaussian REML scale profile is not representable")
    phi = float(np.exp(log_phi))
    inverse_phi = float(np.exp(-log_phi))
    log_smallest = float(np.log(np.nextafter(0.0, 1.0)))
    derivative = (
        -0.0
        if log_derivative_magnitude < log_smallest
        else float(-np.exp(log_derivative_magnitude))
    )
    criterion = float(
        0.5 * residual_size * (1.0 + np.log(2.0 * np.pi) + log_phi) - saturated_log_weight
    )
    if not np.isfinite(criterion):
        raise FloatingPointError("Gaussian REML scale criterion is not representable")
    return ProfiledScaleTerm(
        phi=phi,
        inverse_phi=inverse_phi,
        criterion=criterion,
        d_inverse_phi_d_penalized_deviance=derivative,
    )


def _log_minus_digamma(shape: float) -> float:
    """Evaluate ``log(shape) - digamma(shape)`` without large-shape cancellation."""
    if shape < _GAMMA_ASYMPTOTIC_SHAPE:
        return float(np.log(shape) - digamma(shape))
    inverse = 1.0 / shape
    inverse2 = inverse * inverse
    return float(
        0.5 * inverse
        + inverse2 / 12.0
        - inverse2 * inverse2 / 120.0
        + inverse2 * inverse2 * inverse2 / 252.0
    )


def _shape_times_log_minus_digamma(shape: float) -> float:
    """Evaluate ``shape * (log(shape) - digamma(shape))`` stably."""
    if shape < 1.0e-4:
        euler_gamma = 0.5772156649015329
        zeta_2 = np.pi**2 / 6.0
        zeta_3 = 1.2020569031595942
        zeta_4 = np.pi**4 / 90.0
        return float(
            1.0
            + shape * (np.log(shape) + euler_gamma)
            - zeta_2 * shape**2
            + zeta_3 * shape**3
            - zeta_4 * shape**4
        )
    if shape < _GAMMA_ASYMPTOTIC_SHAPE:
        return float(shape * _log_minus_digamma(shape))
    inverse = 1.0 / shape
    return float(0.5 + inverse / 12.0 - inverse**3 / 120.0 + inverse**5 / 252.0)


def _gamma_saturated_normalizer(shape: float) -> float:
    """Return ``k log(k) - k - log Gamma(k)`` stably."""
    if shape < _GAMMA_ASYMPTOTIC_SHAPE:
        return float(shape * np.log(shape) - shape - gammaln(shape))
    inverse = 1.0 / shape
    return float(
        0.5 * (np.log(shape) - np.log(2.0 * np.pi))
        - inverse / 12.0
        + inverse**3 / 360.0
        - inverse**5 / 1260.0
    )


def _trigamma_minus_inverse(shape: float) -> float:
    """Evaluate ``trigamma(shape) - 1 / shape`` stably."""
    if shape < _GAMMA_ASYMPTOTIC_SHAPE:
        return float(polygamma(1, shape) - 1.0 / shape)
    inverse = 1.0 / shape
    inverse2 = inverse * inverse
    return float(
        0.5 * inverse2
        + inverse2 * inverse / 6.0
        - inverse2 * inverse**3 / 30.0
        + inverse2 * inverse**5 / 42.0
    )


def _branch_selectors(
    argument: NDArray,
    *,
    assume_sorted: bool,
) -> tuple[Any, Any, Any]:
    """Return (small, middle, large) row selectors for the three expansions.

    With ``assume_sorted`` (ascending argument) the boundaries are two binary
    searches and the selectors are slices, bitwise equal to boolean masks.
    Empty selectors are ``None``.
    """
    if assume_sorted:
        i_small = int(np.searchsorted(argument, 1.0e-4, side="left"))
        i_large = int(np.searchsorted(argument, _GAMMA_ASYMPTOTIC_SHAPE, side="left"))
        small = slice(0, i_small) if i_small > 0 else None
        middle = slice(i_small, i_large) if i_large > i_small else None
        large = slice(i_large, argument.size) if i_large < argument.size else None
        return small, middle, large
    is_small = argument < 1.0e-4
    is_large = argument >= _GAMMA_ASYMPTOTIC_SHAPE
    is_middle = ~is_small & ~is_large
    return (
        is_small if np.any(is_small) else None,
        is_middle if np.any(is_middle) else None,
        is_large if np.any(is_large) else None,
    )


def _shape_times_log_minus_digamma_array(
    argument: NDArray,
    *,
    assume_sorted: bool = False,
) -> NDArray:
    """Vectorized ``a (log a - digamma(a))``, branch for branch.

    The prior-weight contract evaluates this at a per-row ``a = w_i k``, and a
    single fit's weights can straddle all three of the scalar helper's
    branches.  Each branch is applied to its own rows and nowhere else: the
    small-shape series diverges at large argument and the asymptotic series is
    meaningless at small argument, so a ``np.where`` over all three would
    compute both wrong answers before discarding them, complete with their
    overflow warnings.
    """
    result = np.empty_like(argument)
    small, middle, large = _branch_selectors(argument, assume_sorted=assume_sorted)
    if small is not None:
        a = argument[small]
        euler_gamma = 0.5772156649015329
        zeta_2 = np.pi**2 / 6.0
        zeta_3 = 1.2020569031595942
        zeta_4 = np.pi**4 / 90.0
        result[small] = (
            1.0 + a * (np.log(a) + euler_gamma) - zeta_2 * a**2 + zeta_3 * a**3 - zeta_4 * a**4
        )
    if middle is not None:
        a = argument[middle]
        result[middle] = a * (np.log(a) - digamma(a))
    if large is not None:
        inverse = 1.0 / argument[large]
        result[large] = 0.5 + inverse / 12.0 - inverse**3 / 120.0 + inverse**5 / 252.0
    return result


def _gamma_saturated_normalizer_array(
    argument: NDArray,
    *,
    assume_sorted: bool = False,
) -> NDArray:
    """Vectorized ``a log a - a - log Gamma(a)``.

    Two branches, matching the scalar helper: nothing cancels as ``a -> 0``
    (the expression tends to ``log a`` with every term evaluated at its own
    magnitude), so only the large-shape rows need the Stirling expansion.
    """
    result = np.empty_like(argument)
    if assume_sorted:
        i_large = int(np.searchsorted(argument, _GAMMA_ASYMPTOTIC_SHAPE, side="left"))
        below: Any = slice(0, i_large) if i_large > 0 else None
        above: Any = slice(i_large, argument.size) if i_large < argument.size else None
    else:
        is_large = argument >= _GAMMA_ASYMPTOTIC_SHAPE
        below = ~is_large if not np.all(is_large) else None
        above = is_large if np.any(is_large) else None
    if below is not None:
        a = argument[below]
        result[below] = a * np.log(a) - a - gammaln(a)
    if above is not None:
        a = argument[above]
        inverse = 1.0 / a
        result[above] = (
            0.5 * (np.log(a) - np.log(2.0 * np.pi))
            - inverse / 12.0
            + inverse**3 / 360.0
            - inverse**5 / 1260.0
        )
    return result


def _scaled_trigamma_minus_inverse_array(
    argument: NDArray,
    *,
    assume_sorted: bool = False,
) -> NDArray:
    """Vectorized ``a**2 (trigamma(a) - 1/a)``.

    Formed as one function because ``trigamma(a) ~ a**-2`` overflows long
    before the product does. The branches are the scalar curvature's
    expansions. The middle branch calls ``zeta(2, a)``, bitwise equal to
    ``polygamma(1, a)`` without its discarded ``psi`` pass.
    """
    result = np.empty_like(argument)
    small, middle, large = _branch_selectors(argument, assume_sorted=assume_sorted)
    if small is not None:
        a = argument[small]
        zeta_2 = np.pi**2 / 6.0
        zeta_3 = 1.2020569031595942
        zeta_4 = np.pi**4 / 90.0
        result[small] = 1.0 - a + zeta_2 * a**2 - 2.0 * zeta_3 * a**3 + 3.0 * zeta_4 * a**4
    if middle is not None:
        a = argument[middle]
        result[middle] = a**2 * (zeta(2.0, a) - 1.0 / a)
    if large is not None:
        inverse = 1.0 / argument[large]
        result[large] = 0.5 + inverse / 6.0 - inverse**3 / 30.0 + inverse**5 / 42.0
    return result


def _gamma_inverse_shape_derivative(
    shape: float,
    scaled_curvature: float,
) -> float:
    """Return ``d(shape) / d(Dp)`` from the scaled profile curvature.

    Implicit differentiation of the profile score at its root gives
    ``d(shape)/d(Dp) = -1/2 / Q''(shape)``, and the caller supplies
    ``shape**2 Q''`` rather than ``Q''`` so that the ratio survives shapes whose
    square is not representable.  The division is taken in log space for the
    same reason.
    """
    if not np.isfinite(scaled_curvature) or scaled_curvature <= 0.0:
        raise FloatingPointError("Gamma REML scale profile has non-positive curvature")
    return _inverse_scale_derivative(np.log(shape), scaled_curvature)


def _inverse_scale_derivative(log_inverse_scale: float, scaled_curvature: float) -> float:
    """-(1/2) exp(2 log_inverse_scale) / scaled_curvature, formed in logs and clamped."""
    log_magnitude = float(np.log(0.5) + 2.0 * log_inverse_scale - np.log(scaled_curvature))
    if log_magnitude < np.log(np.nextafter(0.0, 1.0)):
        return -0.0
    if log_magnitude > np.log(np.finfo(np.float64).max):
        return float("-inf")
    return float(-np.exp(log_magnitude))


def _make_gamma_shape_score(
    profile_data: GammaScaleProfileData,
    penalized_deviance: float,
    penalty_nullity: float,
    stash: dict[float, float] | None,
):
    """Build the profile score ``S(u) = Dp e^u / 2 - k dl_sat/dk + Mp / 2``.

    ``stash`` (prior arm only) memoizes the expensive saturated-score sum by
    exact log-shape key within one solve: ``brentq`` re-evaluates its bracket
    endpoints and returns its last evaluated point, so without the stash the
    same full-array reduction runs again at bitwise-identical arguments.  A
    hit returns the identical float a recomputation would produce.
    """

    def shape_score(log_shape: float) -> float:
        shape = float(np.exp(log_shape))
        if stash is None:
            saturated = profile_data.saturated_log_shape_score(shape)
        else:
            saturated = stash.get(log_shape)
            if saturated is None:
                saturated = profile_data.saturated_log_shape_score(shape)
                stash[log_shape] = saturated
        return float(0.5 * penalized_deviance * shape - saturated + 0.5 * penalty_nullity)

    return shape_score


def _solve_gamma_profile_root_cold(shape_score) -> float:
    """Bracket from the fixed window and solve; the historical root find.

    This is the shipped solve, verbatim: the +-30 log-shape window, the
    widening loop toward the representable limits, and the same ``brentq``
    tolerances.  The frequency arm always solves here, and the prior arm
    falls back here whenever it has no usable warm state.
    """
    log_shape_lo = -30.0
    log_shape_hi = 30.0
    score_lo = shape_score(log_shape_lo)
    score_hi = shape_score(log_shape_hi)
    log_shape_step = 30.0
    log_shape_min = float(np.log(np.nextafter(0.0, 1.0)))
    log_shape_max = float(np.log(np.finfo(np.float64).max))
    while score_lo >= 0.0 and log_shape_lo > log_shape_min:
        log_shape_lo = max(log_shape_lo - log_shape_step, log_shape_min)
        score_lo = shape_score(log_shape_lo)
    while score_hi <= 0.0 and log_shape_hi < log_shape_max:
        log_shape_hi = min(log_shape_hi + log_shape_step, log_shape_max)
        score_hi = shape_score(log_shape_hi)
    if not score_lo < 0.0 or not score_hi > 0.0:
        raise ValueError("Gamma REML scale profile could not bracket a finite optimum")
    return float(
        brentq(
            shape_score,
            log_shape_lo,
            log_shape_hi,
            xtol=1.0e-12,
            rtol=4.0 * np.finfo(float).eps,
            maxiter=100,
        )
    )


# Warm-start bracket policy: half-width floor (the secant prediction's error
# near convergence), widening factor, and attempts before the cold window.
_GAMMA_WARM_DELTA_FLOOR = 1.0e-5
_GAMMA_WARM_DELTA_GROWTH = 64.0
_GAMMA_WARM_ATTEMPTS = 3


def _solve_gamma_profile_root_warm(
    shape_score,
    history: list,
    penalized_deviance: float,
    penalty_nullity: float,
) -> float | None:
    """Solve from the previous root, or return None to use the cold window.

    The profile score is ``S(u) = Dp e^u / 2 - F(e^u) + Mp / 2`` with ``F``
    independent of ``Dp``, so the root moves smoothly (and, once the outer
    loop is converging, almost linearly) in ``Dp``.  The predictor is the
    secant through the last two roots in ``Dp``; the guess is then bracketed
    by a widening ladder and handed to the same ``brentq`` tolerances as the
    cold solve.  Failure at every ladder rung returns None -- correctness
    never depends on the warm attempt succeeding.
    """
    u_prev = history[-1][2]
    u_guess = u_prev
    if len(history) >= 2:
        dp_1, nullity_1, u_1 = history[-2]
        dp_2, nullity_2, u_2 = history[-1]
        if nullity_1 == nullity_2 == penalty_nullity and dp_2 != dp_1:
            slope = (u_2 - u_1) / (dp_2 - dp_1)
            candidate = u_2 + slope * (penalized_deviance - dp_2)
            if np.isfinite(candidate) and abs(candidate - u_2) <= 1.0:
                u_guess = candidate
    delta = max(_GAMMA_WARM_DELTA_GROWTH * abs(u_guess - u_prev), _GAMMA_WARM_DELTA_FLOOR)
    for _ in range(_GAMMA_WARM_ATTEMPTS):
        bracket_lo = u_guess - delta
        bracket_hi = u_guess + delta
        score_lo = shape_score(bracket_lo)
        score_hi = shape_score(bracket_hi)
        if score_lo < 0.0 < score_hi:
            return float(
                brentq(
                    shape_score,
                    bracket_lo,
                    bracket_hi,
                    xtol=1.0e-12,
                    rtol=4.0 * np.finfo(float).eps,
                    maxiter=100,
                )
            )
        delta *= _GAMMA_WARM_DELTA_GROWTH
    return None


def profile_gamma_reml_scale(
    profile_data: GammaScaleProfileData,
    penalized_deviance: float,
    penalty_nullity: float,
) -> ProfiledScaleTerm:
    """Profile Gamma dispersion while retaining Wood's saturated likelihood.

    Under the frequency contract the saturated arm is ``sum(weights)`` copies
    of one scalar function of the shape; under the prior contract row ``i``
    has shape ``w_i / phi`` and the arm sums over the distinct weights. The
    deviance arm ``Dp k / 2`` is the same in both.

    As ``k -> 0`` the saturated arm behaves like ``N log k`` against the
    criterion's ``Mp / 2`` coefficient, so a finite interior optimum needs
    ``2 N > Mp``, ``N`` the contract's likelihood size.

    The prior arm memoizes results by exact ``(Dp, Mp)`` key and warm-starts
    its root find from previous roots, with the cold window as fallback.
    """
    if not isinstance(profile_data, GammaScaleProfileData):
        raise TypeError("profile_data must be GammaScaleProfileData")
    penalized_deviance = float(penalized_deviance)
    penalty_nullity = float(penalty_nullity)
    if not np.isfinite(penalized_deviance) or penalized_deviance <= 0.0:
        raise ValueError("penalized_deviance must be positive and finite")
    if not np.isfinite(penalty_nullity) or penalty_nullity < 0.0:
        raise ValueError("penalty_nullity must be finite and non-negative")

    likelihood_size = profile_data.sum_weight
    if 2.0 * likelihood_size <= penalty_nullity:
        hint = (
            f" Under weight_semantics='case', REML requires 2 * sum(sample_weight) > M_p "
            f"(got sum(sample_weight)={likelihood_size:g}, M_p={penalty_nullity:g}); "
            "rescale positive case weights to have mean 1 (sum(sample_weight) = n_pos) "
            "before calling fit_reml()."
            if profile_data.weight_semantics == CASE_WEIGHTS
            else ""
        )
        raise ValueError(
            f"Gamma REML scale profile has no finite interior optimum.{hint}"
            if hint
            else "Gamma REML scale profile has no finite interior optimum"
        )

    is_prior = profile_data.weight_semantics == PRIOR_WEIGHTS
    if is_prior:
        cache_key = (penalized_deviance, penalty_nullity)
        cached = profile_data._profile_cache.get(cache_key)
        if cached is not None:
            return cached

    stash: dict[float, float] | None = {} if is_prior else None
    shape_score = _make_gamma_shape_score(profile_data, penalized_deviance, penalty_nullity, stash)
    log_shape: float | None = None
    if is_prior and profile_data._warm_history:
        log_shape = _solve_gamma_profile_root_warm(
            shape_score,
            profile_data._warm_history,
            penalized_deviance,
            penalty_nullity,
        )
    if log_shape is None:
        log_shape = _solve_gamma_profile_root_cold(shape_score)
    if is_prior:
        history = profile_data._warm_history
        history.append((penalized_deviance, penalty_nullity, log_shape))
        if len(history) > 2:
            del history[:-2]
    shape = float(np.exp(log_shape))
    phi = 1.0 / shape
    saturated_log_likelihood = (
        profile_data.saturated_normalizer(shape) - profile_data.sum_weight_log_y
    )
    criterion = (
        0.5 * penalized_deviance * shape
        - saturated_log_likelihood
        + 0.5 * penalty_nullity * log_shape
        - 0.5 * penalty_nullity * np.log(2.0 * np.pi)
    )
    if not np.isfinite(phi) or not np.isfinite(criterion):
        raise FloatingPointError("Gamma REML scale profile produced a non-finite result")
    if is_prior:
        # Defer the curvature behind ``d(1/phi)/d(Dp)`` to first read; the memo
        # computes it at most once per accepted point.
        lazy_term = _LazyGammaScaleTerm(
            phi=phi,
            inverse_phi=shape,
            criterion=float(criterion),
            profile_data=profile_data,
            penalty_nullity=penalty_nullity,
        )
        profile_data._profile_cache[cache_key] = lazy_term
        return lazy_term
    d_inverse_phi_d_penalized_deviance = _gamma_inverse_shape_derivative(
        shape,
        profile_data.scaled_curvature(shape, penalty_nullity),
    )
    if not np.isfinite(d_inverse_phi_d_penalized_deviance):
        raise FloatingPointError("Gamma REML scale derivative is not representable")
    return ProfiledScaleTerm(
        phi=phi,
        inverse_phi=shape,
        criterion=float(criterion),
        d_inverse_phi_d_penalized_deviance=float(d_inverse_phi_d_penalized_deviance),
    )


def prepare_tweedie_reml_scale_data(
    y: NDArray, sample_weight: NDArray, power: float, *, weight_semantics: str
) -> TweedieRows:
    """Hoist the positive rows once per fit: the saturated likelihood's only phi-dependent part.

    Under "prior" the weight is an EDM precision inside the density and must be
    strictly positive; under "frequency" it is a replication count that
    multiplies the unit-weight row, so zero counts simply drop out.
    """
    y = np.asarray(y, dtype=np.float64)
    sample_weight = np.asarray(sample_weight, dtype=np.float64)
    frequency = weight_semantics != PRIOR_WEIGHTS
    if not frequency and np.any(sample_weight[y > 0.0] <= 0.0):
        raise ValueError("Tweedie scale profiling requires strictly positive prior weights")
    rows = TweedieRows.profile(y, sample_weight, float(power), frequency=frequency)
    if rows.log_y.size == 0:
        raise ValueError(
            "Tweedie scale profiling requires at least one positive response; "
            "an all-zero response has no estimable dispersion"
        )
    return rows


def profile_tweedie_reml_scale(
    profile_data: TweedieRows, penalized_deviance: float, penalty_nullity: float
) -> ProfiledScaleTerm:
    """Profile phi out of Wood (2011) Eq. 4 with the exact Tweedie saturated likelihood.

    Q(phi) = Dp / (2 phi) - l_sat(phi) - (Mp / 2) log(2 pi phi) (Wood, Pya &
    Saefken 2016, Sec. 3.3), solved by `solve_log_phi`. Implicit
    differentiation of Q'(xi) = 0 at xi = 1/phi gives
    d(xi)/d(Dp) = -1/2 / Q''(xi) = -exp(-2 log phi) / (2 Q''(log phi)).
    """
    solved = solve_log_phi(profile_data, float(penalized_deviance), float(penalty_nullity))
    # -(1/2) phi^-2 / Q''(log phi) in logs: phi^-2 alone can underflow or
    # overflow where the ratio does not. solve_log_phi stops only on Q'' > 0.
    derivative = _inverse_scale_derivative(-math.log(solved.phi), solved.curvature)
    if not math.isfinite(derivative):
        raise FloatingPointError("Tweedie REML scale derivative is not representable")
    return ProfiledScaleTerm(
        phi=solved.phi,
        inverse_phi=1.0 / solved.phi,
        criterion=solved.criterion,
        d_inverse_phi_d_penalized_deviance=derivative,
    )


@dataclass(frozen=True)
class GaussianScaleProfile:
    """The Gaussian dispersion's REML profile on one fit's rows.

    A scale profile is what an estimated-scale family's ``scale_profile``
    returns: ``profile`` is the profiled term a REML criterion reads, ``phi``
    its dispersion alone, and ``no_residual_size`` whether the profile has no
    interior optimum at a penalty nullity.

    ``phi`` reads the likelihood size alone. The weights' saturated term only
    the REML criterion reads, so it is formed the first time ``profile`` needs it;
    the weights must not change in place while the profile is alive.
    """

    likelihood_size: float
    sample_weight: NDArray = field(repr=False, compare=False)
    weight_semantics: str
    # Minimum deviance floor corresponding to an exact fit within float64 rounding.
    exact_deviance: float = 0.0

    @functools.cached_property
    def saturated_log_weight(self) -> float:
        # The likelihood size is already held; only the saturated term is reduced.
        return gaussian_saturated_log_weight(
            self.sample_weight, weight_semantics=self.weight_semantics
        )

    def profile(self, penalized_deviance: float, penalty_nullity: float) -> ProfiledScaleTerm:
        if self.weight_semantics == CASE_WEIGHTS and self.likelihood_size - penalty_nullity <= 0.0:
            raise ValueError(
                "Gaussian REML profile requires positive residual likelihood size: "
                f"under weight_semantics='case', REML requires sum(sample_weight) > M_p "
                f"(got sum(sample_weight)={self.likelihood_size:g}, M_p={penalty_nullity:g}). "
                "Rescale positive case weights to have mean 1 (sum(sample_weight) = n_pos) "
                "before calling fit_reml()."
            )
        return profile_gaussian_reml_scale(
            max(penalized_deviance, self.exact_deviance),
            self.likelihood_size,
            penalty_nullity,
            saturated_log_weight=self.saturated_log_weight,
        )

    def phi(self, penalized_deviance: float, penalty_nullity: float) -> float:
        if self.weight_semantics == CASE_WEIGHTS and self.likelihood_size - penalty_nullity <= 0.0:
            raise ValueError(
                "Gaussian REML profile requires positive residual likelihood size: "
                f"under weight_semantics='case', REML requires sum(sample_weight) > M_p "
                f"(got sum(sample_weight)={self.likelihood_size:g}, M_p={penalty_nullity:g}). "
                "Rescale positive case weights to have mean 1 (sum(sample_weight) = n_pos) "
                "before calling fit_reml()."
            )
        # The closed form, without the derivative only a REML search reads.
        return gaussian_reml_scale_phi(penalized_deviance, self.likelihood_size, penalty_nullity)

    def no_residual_size(self, penalty_nullity: float) -> bool:
        return self.likelihood_size - penalty_nullity <= 0.0


@dataclass(frozen=True)
class TweedieScaleProfile:
    """The Tweedie dispersion's REML profile on one fit's positive rows."""

    rows: TweedieRows
    weight_semantics: str = PRIOR_WEIGHTS

    def profile(self, penalized_deviance: float, penalty_nullity: float) -> ProfiledScaleTerm:
        if (
            self.weight_semantics == CASE_WEIGHTS
            and 2.0 * self.rows.size <= (self.rows.p - 1.0) * penalty_nullity
        ):
            raise ValueError(
                "Tweedie dispersion profile has no finite interior optimum: "
                "under weight_semantics='case', REML requires "
                f"2 * sum(sample_weight) > (p - 1) * M_p (got sum(sample_weight)={self.rows.size:g}, "
                f"p={self.rows.p:g}, M_p={penalty_nullity:g}). "
                "Rescale positive case weights to have mean 1 (sum(sample_weight) = n_pos) "
                "before calling fit_reml()."
            )
        return profile_tweedie_reml_scale(self.rows, penalized_deviance, penalty_nullity)

    def phi(self, penalized_deviance: float, penalty_nullity: float) -> float:
        return self.profile(penalized_deviance, penalty_nullity).phi

    def no_residual_size(self, penalty_nullity: float) -> bool:
        return False


ScaleProfile = GaussianScaleProfile | GammaScaleProfileData | TweedieScaleProfile


def tweedie_rows(scale_profile: ScaleProfile | None) -> TweedieRows | None:
    """A Tweedie profile's rows, which a REML result keeps for its terminal evaluations."""
    return scale_profile.rows if isinstance(scale_profile, TweedieScaleProfile) else None


def prepare_reml_scale_data(
    distribution: Any,
    y: NDArray,
    sample_weight: NDArray,
    *,
    weight_semantics: str,
) -> ScaleProfile | None:
    """The family's scale profile on these rows, or ``None`` where it declares none.

    Every REML optimizer prepares through here, once per fit, so that the
    weight contract enters the scale machinery in exactly one place and
    cannot be re-derived per evaluation.
    """
    prepare = declared(distribution, "scale_profile")
    if prepare is None:
        return None
    return prepare(y, sample_weight, weight_semantics=weight_semantics)


__all__ = [
    "GammaScaleProfileData",
    "GaussianScaleProfile",
    "ProfiledScaleTerm",
    "TweedieScaleProfile",
    "gaussian_reml_scale_phi",
    "gaussian_saturated_log_weight",
    "prepare_gamma_reml_scale_data",
    "prepare_reml_scale_data",
    "prepare_tweedie_reml_scale_data",
    "profile_gamma_reml_scale",
    "profile_gaussian_reml_scale",
    "profile_tweedie_reml_scale",
]

# Inert stand-in (PEP 562) so v0.35.0 REML models that pickled the Tweedie
# saturated-density memo load; ``SuperGLM.__setstate__`` drops it.
_RETIRED_V0_35 = frozenset({"TweedieScaleProfileData"})


def __getattr__(name: str):
    if name in _RETIRED_V0_35:
        from superglm.solvers._structured.retired import retired_class

        return retired_class(__name__, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
