"""Sinh-arcsinh normal distributional family (``SHASHLSS``) on the real line.

Entry point: :class:`SHASHLSS`, with ``location`` (median), ``scale``, ``skew`` and ``tail``.

Not here: generated row derivatives (:mod:`superglm.distributional.kernels._declared.shash`),
and window integrals, moments, expected information and starting values
(:mod:`superglm.distributional.kernels.shash`).

Method: Jones and Pewsey (2009, *Biometrika* 96(4), 761–780) in median coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.families._compiled_rows import CompiledThirdRows, multiplied_rows
from superglm.distributional.families._declared import (
    DeclaredDirectionsMixin,
    DeclaredDistributionMixin,
    DeclaredInformationMixin,
    DeclaredPredictionMixin,
    DeclaredScalarFamily,
    DeclaredScalarPlan,
    DeclaredScalarSpec,
    DeclaredShortfallMixin,
    DeclaredWindowMixin,
)
from superglm.distributional.families._links import BoundedLogitLink
from superglm.distributional.families._predictors import (
    LocationPredictor,
    ScalePredictor,
    SkewPredictor,
    TailPredictor,
)
from superglm.distributional.families.gaussian import (
    LowerBoundedLogLink,
    _normal_censored_recession,
    _validate_scale_floor,
)
from superglm.distributional.family import (
    FamilyCapabilities,
    InitialParameterState,
    ParameterSpec,
    ParameterSupport,
    _register_likelihood_reuse_contract,
)
from superglm.distributional.kernels._mean_excess import finite_amounts
from superglm.distributional.kernels.shash import LOG_CONSTANT, mean_excess, quantile_start
from superglm.distributional.likelihood_identity import LOG_ERROR_UNITS
from superglm.links import IdentityLink, LogLink

# Maximum |skew| allowed by the link. At |skew| = 1 the edge density grows without bound as
# tail increases, leaving repeated responses without a maximum; stopping 1e-6 short bounds it.
_MOST_SKEW = 1.0 - 1e-6
_SKEW_LINK = BoundedLogitLink(-_MOST_SKEW, _MOST_SKEW)
# Skew magnitude treated as having reached the hard-edge limit.
_AT_END = 1.0 - 1e-5
# Tail threshold below which rows with tail**2 * n_rows <= 9 are treated as at the tail-0 limit.
_LIGHT = 0.2

_LOCATION = "median of the response (not the mean unless skew is 0)."
_SCALE = "spread about the median (equals the standard deviation at skew 0, tail 1)."
_SKEW = (
    "lean between -1 and 1 (0 is symmetric, above 0 lengthens the upper tail, "
    "near -1 or 1 approaches a hard edge)."
)
_TAIL = "tail weight (1 is normal, above 1 is heavier, below 1 is lighter)."


@lru_cache(maxsize=64)
def _spec(scale_floor: float) -> DeclaredScalarSpec:
    return DeclaredScalarSpec(
        law_key="sinh-arcsinh-normal/median-scale-lean-tail/v1",
        schema_version=1,
        kernel_module="superglm.distributional.kernels.shash",
        parameters=tuple(
            # Use role="shape" for scale so LAML steps it with full second derivatives rather than
            # the orthogonal-scale shortcut (SCALE_POWERS), which caused more smoothing searches to stall.
            ParameterSpec(
                name,
                link,
                "location" if name == "location" else "shape",
                ParameterSupport(lower=lower, upper=upper),
                label=name.capitalize(),
                description=f"{name.capitalize()}: {text}",
                raising=raising,
            )
            for name, link, lower, upper, raising, text in (
                ("location", IdentityLink(), None, None, None, _LOCATION),
                ("scale", LowerBoundedLogLink(scale_floor), scale_floor, None, "widens", _SCALE),
                ("skew", _SKEW_LINK, -_MOST_SKEW, _MOST_SKEW, "neither", _SKEW),
                ("tail", LogLink(), 0.0, None, "widens", _TAIL),
            )
        ),
        response_lower=-np.inf,
        response_lower_inclusive=False,
        capabilities=FamilyCapabilities(2, True, True, True, False, True, censored_response=True),
        default_prediction_name="conditional_mean",
        carrier_rounding_parameters=(LOG_ERROR_UNITS, 2.0 * abs(LOG_CONSTANT)),
    )


@dataclass(frozen=True)
class SHASHLSS(
    CompiledThirdRows,
    DeclaredDistributionMixin,
    DeclaredPredictionMixin,
    DeclaredShortfallMixin,
    DeclaredWindowMixin,
    DeclaredInformationMixin,
    DeclaredDirectionsMixin,
    DeclaredScalarFamily,
    LocationPredictor,
    ScalePredictor,
    SkewPredictor,
    TailPredictor,
):
    """Sinh-arcsinh normal distribution on the real line for skewed or heavy-/light-tailed responses.

    Models any finite response in median coordinates ``(location, scale, skew, tail)``:

    - ``location`` (identity link): the conditional median, not the mean unless ``skew = 0``.
    - ``scale`` (``log(scale - scale_floor)``): spread about the median, equal to the standard
      deviation at ``skew = 0`` and ``tail = 1``.
    - ``skew`` (logit on ``(-1, 1)``, stopping ``1e-6`` short of each end): asymmetry, with
      ``0`` symmetric, positive values lengthening the upper tail and values near ``-1`` or
      ``1`` approaching a hard edge on one side.
    - ``tail`` (log link): tail weight, with ``1`` normal, values above ``1`` heavier and values
      below ``1`` lighter.

    At ``skew = 0`` and ``tail = 1`` the family is :class:`GaussianLS`.
    :meth:`~superglm.SuperLSS.predict` returns the conditional mean, computed from all four
    parameters. The distribution is Jones and Pewsey's (2009) sinh-arcsinh normal in median
    coordinates, mapping to their ``(mu, sigma, epsilon, delta)`` via ``delta = 1 / tail``,
    ``epsilon = atanh(skew) / tail``, ``sigma = scale * sqrt(1 - skew**2)`` and
    ``mu = location - scale * skew / tail``.

    Parameters
    ----------
    scale_floor : float, default=0.01
        Nonnegative lower bound on ``scale``, in response units, as in :class:`GaussianLS`.
        Keeps the likelihood bounded when many responses coincide; set it well below the
        response's spread.

    See Also
    --------
    GaussianLS : Normal special case (``skew = 0``, ``tail = 1``).
    TwoPieceNormalLSS : Skewed real-line family with normal tails on both sides.
    StudentTLSS : Symmetric real-line family with heavier power-law tails.
    """

    # Hold small tails with loose log-tail SEs (> 0.5 within _LIGHT of 0) at their fit in draws
    # and intervals so normal log-tail draws do not reach heavy tails ruled out by the data.
    run_to: ClassVar[dict[int, tuple[float, ...]]] = {3: (0.0,)}
    run_to_within: ClassVar[dict[int, tuple[float, float]]] = {3: (_LIGHT, 0.5)}
    # Keep the shared scale_floor warning active alongside limit_notes().
    floor_note: ClassVar[bool] = True
    # All moments of this law are finite, so an inf result indicates float64 overflow.
    finite_moments: ClassVar[bool] = True
    # As in GaussianLS, censored scale recession is scanned only on the default floored log link.
    censored_recession_link_sensitive: ClassVar[tuple[str, ...]] = ("scale",)
    # Scale calibrated starting lambdas down to 0.1x so factor-specific curves are not flattened initially.
    information_scaled_start: ClassVar[float] = 0.1

    scale_floor: float = 0.01

    def __post_init__(self) -> None:
        object.__setattr__(self, "scale_floor", _validate_scale_floor(self.scale_floor))
        super().__post_init__()

    @property
    def spec(self) -> DeclaredScalarSpec:  # ty: ignore[invalid-attribute-override] -- by its floor
        return _spec(self.scale_floor)

    def to_config(self) -> dict[str, Any]:
        return {**super().to_config(), "scale_floor": self.scale_floor}

    def _law_rows(self, y, plan):
        return multiplied_rows("shash", y, self._plan(plan, len(y)))

    def _at_limits(self, theta, y, plan) -> tuple[NDArray, ...]:
        """Return per-row counts, collapsed repeated value (or NaN), light-tail mask and hard-edge mask.

        Limits are mutually exclusive per row in the order: repeated value, tail at 0, skew at +/-1.
        """
        location, scale, skew, tail = theta.T
        frequency = plan.weights.provenance.contract.semantics == "frequency"
        counts = plan.multiplier if frequency else np.ones(len(y))
        ended = np.abs(skew) > _AT_END
        # A law collapses at its median when scale hits its floor, or at its edge spike (width
        # proportional to Jones and Pewsey's sigma) when skew reaches an end with tail > 1.
        spiked = ended & (tail > 1.0)
        closed = spiked | (scale <= 1.01 * self.scale_floor)
        centre = location - np.where(spiked, scale * skew / tail, 0.0)
        reach = 2.0 * scale * np.where(spiked, np.sqrt(1.0 - skew * skew), 1.0)
        inside = closed & (np.abs(y - centre) <= reach)
        if plan.observation.bounds is not None:
            inside &= plan.observation.bounds.side == 0
        value = np.where(closed, _repeated(y, counts * inside, centre, reach), np.nan)
        light = np.isnan(value) & (tail < _LIGHT)
        light &= tail * tail * counts[light].sum() <= 9.0
        return counts, value, light, ended & np.isnan(value) & ~light

    def limited_rows(self, theta: NDArray, y: NDArray, plan) -> NDArray[np.bool_]:
        """Return a ``(rows, 4)`` mask of parameters at a limit disclosed by :meth:`limit_notes`.

        Marks all four parameters on a collapsed repeated value, ``skew`` and ``tail`` at
        ``tail -> 0``, ``skew`` at ``+/-1``, and ``scale`` at ``scale_floor``.
        """
        _, value, light, hard = self._at_limits(theta, y, plan)
        shut, floored = ~np.isnan(value), theta[:, 1] <= 1.01 * self.scale_floor
        return np.column_stack((shut, shut | floored, shut | light | hard, shut | light))

    def limit_notes(
        self, theta: NDArray, y: NDArray, plan, log_likelihood: float
    ) -> tuple[str, ...]:
        """Return one warning message for each active parameter limit and the rows it affects."""
        del log_likelihood
        counts, value, light, hard = self._at_limits(theta, y, plan)
        notes, shut = [], ~np.isnan(value)
        # Omit the light-tail note where scale sits at scale_floor, which causes the apparent lightness.
        light &= theta[:, 1] > 1.01 * self.scale_floor

        def among(rows):
            return f"{counts[rows].sum():.6g} of {counts.sum():.6g}"

        if shut.any():
            named = ", ".join(f"{one:.6g}" for one in np.unique(value[shut])[:3])
            notes.append(
                f"{among(y == value)} responses sit on a repeated value ({named}; up to three "
                "shown), and the fitted distribution has narrowed as far as allowed "
                f"(scale_floor={self.scale_floor:g}). In {among(shut)} rows the fitted mean, "
                "scale, skew and tail are not usable. Model the repeated value separately, or "
                "use GaussianLS()."
            )
        if light.any():
            notes.append(
                f"tail runs to 0 (median {np.median(theta[light, 3]):.3g}) in {among(light)} "
                "rows: the data have lighter tails than SHASHLSS can reach, or cannot be "
                "distinguished from its lightest limit. tail has no finite estimate or standard "
                "error there and skew has no effect; read location (the median), scale, "
                "predict() and quantiles instead, with draws and intervals keeping tail at its "
                "fitted value."
            )
        for end, side in ((1.0, "below"), (-1.0, "above")):
            rows = hard & (theta[:, 2] * end > 0.0)
            if rows.any():
                location, scale, _, tail = theta[rows].T
                notes.append(
                    f"skew runs to {end:g} in {among(rows)} rows, forming a hard edge with "
                    f"nothing {side} about {np.median(location - end * scale / tail):.3g} (median "
                    "of those rows). skew has no finite estimate or standard error there; the "
                    f"other parameters and predict() still hold unless tail is far above 1 "
                    f"(median {np.median(tail):.3g}), where the distribution has narrowed onto a "
                    "few close values and the mean is unusable. Check quantiles near the edge, or "
                    "use a family with that boundary built in."
                )
        return tuple(f"SHASHLSS: {note}" for note in notes)

    def censored_recession(self, bounds) -> NDArray[np.bool_]:
        """Return per-row recession flags for censored bounds on ``location`` and ``scale`` (zeros for ``skew`` and ``tail``)."""
        flags = _normal_censored_recession(bounds)
        return np.column_stack((flags, np.zeros_like(flags)))

    def initialize(self, y, plan) -> InitialParameterState:
        """Return constant starting parameters estimated from complete-row quantiles, or a normal start for bounded plans."""
        response = self.validate_likelihood_plan(y, plan)
        start = quantile_start(response, plan.multiplier, plan.observation.is_complete)
        start[1] = max(start[1], 1.5 * self.scale_floor) or 1.0
        return InitialParameterState(np.tile(start, (len(response), 1)))

    def mean_excess(self, v: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return the mean excess ``E[Y - v | Y > v]`` per row."""
        values = self._theta(theta)
        return mean_excess(finite_amounts(v, len(values)), values)


def _repeated(y, counts, centre, reach) -> NDArray[np.float64]:
    """Return per row the value holding strictly over half of ``counts`` within ``reach`` of ``centre``, or NaN.

    Any value with over half of a window's count is its weighted median; a single row does not count as repeated.
    """
    values, at = np.unique(y, return_inverse=True)
    held = np.bincount(at, counts)
    below = np.append(0.0, np.cumsum(held))
    low = below[np.searchsorted(values, centre - reach)]
    beside = below[np.searchsorted(values, centre + reach, side="right")] - low
    middle = np.searchsorted(below, low + 0.5 * beside, side="right") - 1
    middle = np.minimum(middle, len(values) - 1)
    found = (held[middle] > 1.0) & (2.0 * held[middle] > beside)
    return np.where(found, values[middle], np.nan)


_register_likelihood_reuse_contract(
    SHASHLSS,
    DeclaredScalarPlan,
    prepared_array_fields=("exact_response", "parameter_independent_carrier"),
    link_types=(LowerBoundedLogLink, BoundedLogitLink),
)

__all__ = ["SHASHLSS"]
