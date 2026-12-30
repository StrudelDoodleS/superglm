"""Location-scale Student-t distributional family (``StudentTLSS``) with ``mean``, ``scale`` and ``df``.

Models any finite response with heavier tails than a normal distribution by
adding a degrees-of-freedom predictor ``df`` to ``GaussianLS``.

Not here: row-law jets, windows, tail means, CRPS and starting heuristics
(``superglm.distributional.kernels.student_t``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.families._base import readonly
from superglm.distributional.families._compiled_rows import CompiledThirdRows, LawRows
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
from superglm.distributional.families._predictors import DfPredictor, MeanPredictor, ScalePredictor
from superglm.distributional.families.gaussian import (
    LowerBoundedLogLink,
    _prior_weight_vector,
    _validate_scale_floor,
)
from superglm.distributional.family import (
    _MEAN_DESCRIPTION,
    FamilyCapabilities,
    InitialParameterState,
    ParameterSpec,
    ParameterSupport,
    _register_likelihood_reuse_contract,
)
from superglm.distributional.kernels._mean_excess import finite_amounts
from superglm.distributional.kernels.student_t import scale_and_df_start
from superglm.distributional.likelihood_identity import LOG_ERROR_UNITS
from superglm.links import IdentityLink

# Maximum rows sampled when estimating starting scale and df.
_START_ROWS = 5000


def _start_rows(count: int) -> NDArray[np.intp]:
    if count <= _START_ROWS:
        return np.arange(count)
    return np.sort(np.random.default_rng(0).choice(count, _START_ROWS, replace=False))


def _majority(y: NDArray, plan) -> float | None:
    """Return the response value holding strictly more than half of the uncensored weight, or ``None``."""
    bounds, rows = plan.observation.bounds, _start_rows(len(y))
    mass = plan.multiplier * (1.0 if bounds is None else bounds.side == 0)
    values, place = np.unique(y[rows], return_inverse=True)
    value = values[np.argmax(np.bincount(place, mass[rows]))]
    return value if 2.0 * mass[y == value].sum() > mass.sum() else None


def df_limit_note(
    family: Any, names, theta, y, plan, *, value: str, heaviest: str, light: str
) -> str:
    """Return the fit warning when the training rows do not determine ``df`` coefficients ``names``.

    Returns an empty string when every fitted scale sits at ``scale_floor``
    without a single value holding more than half of the uncensored weight,
    leaving that case to the fit's own scale-floor warning. ``value`` names the
    family's predicted quantity (such as ``"mean"`` or ``"median"``);
    ``heaviest`` and ``light`` complete the sentences for ``df`` at its lower
    limit of 1 and for normal-like tails.
    """
    blank = ", ".join(repr(name) for name in names) + "; the standard error is blank"
    note, df = f"SuperLSS {type(family).__name__} fit: ", theta[:, -1]
    if np.max(theta[:, 1]) <= 1.01 * family.scale_floor:
        repeated = _majority(y, plan)
        if repeated is None:
            return ""
        return (
            f"{note}more than half of the rows equal the one value {repeated:.6g}, so the scale "
            f"dropped to scale_floor and degrees of freedom have no estimate for {blank}. "
            f"The fitted {value} is that value, and lowering scale_floor will not change this; "
            "check why the value repeats or model it separately."
        )
    if np.ptp(df) > 0.0:
        return (
            f"{note}the training rows do not determine the degrees of freedom for {blank}. "
            "Check predict_parameters(X)['df'] for each row's fitted value, and simplify "
            "the df predictor if values sit at a limit."
        )
    if df[0] < 2.0:
        return (
            f"{note}degrees of freedom reached their lower limit of 1, so there is no finite "
            f"estimate for {blank}. The tails are the heaviest this family allows ({heaviest}."
        )
    return (
        f"{note}the responses show no heavier tails than a normal distribution (fitted df "
        f"{df[0]:.4g}), so degrees of freedom have no finite estimate for {blank}. {light}."
    )


_SCALE = (
    "Scale",
    "Scale (σ): how widely the response spreads (standard deviation is σ × √(df ÷ (df − 2)), infinite for df ≤ 2).",
)
_DF = (
    "Degrees of freedom",
    "Degrees of freedom: smaller values give heavier tails; large values approach a normal distribution.",
)


@lru_cache(maxsize=64)
def _spec(floor: float) -> DeclaredScalarSpec:
    return DeclaredScalarSpec(
        law_key="student-t/mean-scale-df/v1",
        schema_version=1,
        kernel_module="superglm.distributional.kernels.student_t",
        parameters=tuple(
            # Closed lower parameter support bounds because floor + exp(eta) can round onto the floor.
            ParameterSpec(
                name,
                link,
                role,
                ParameterSupport(lower=lower, lower_inclusive=bool(lower)),
                label=text[0],
                description=text[1],
                raising=raising,
            )
            for name, link, role, lower, text, raising in (
                ("mean", IdentityLink(), "location", None, ("Mean", _MEAN_DESCRIPTION), None),
                ("scale", LowerBoundedLogLink(floor), "scale", floor, _SCALE, "widens"),
                ("df", LowerBoundedLogLink(1.0), "shape", 1.0, _DF, "narrows"),
            )
        ),
        response_lower=-np.inf,
        response_lower_inclusive=False,
        capabilities=FamilyCapabilities(2, True, True, True, False, True, censored_response=True),
        default_prediction_name="conditional_mean",
        carrier_rounding_parameters=(LOG_ERROR_UNITS, 0.0),  # Prior-weight carrier log(w) / 2.
    )


@dataclass(frozen=True)
class StudentTLSS(
    CompiledThirdRows,
    DeclaredDistributionMixin,
    DeclaredPredictionMixin,
    DeclaredInformationMixin,
    DeclaredShortfallMixin,
    DeclaredWindowMixin,
    DeclaredDirectionsMixin,
    DeclaredScalarFamily,
    MeanPredictor,
    ScalePredictor,
    DfPredictor,
):
    """Student-t responses with separate mean, scale and degrees-of-freedom predictors.

    Declare ``mean`` (identity link), ``scale`` (``log(scale - scale_floor)``) and
    ``df`` (``log(df - 1)``) predictors. Observations far from the fitted curve
    exert less pull than under :class:`GaussianLS`, while ``df`` measures how
    heavy the tails are: small values allow frequent extreme values, and large
    values approach a normal distribution.

    ``scale`` is the Student-t scale parameter ``sigma``, not the standard
    deviation; the standard deviation is ``scale * sqrt(df / (df - 2))`` and is
    infinite for ``df <= 2``. Keeping ``df > 1`` ensures the conditional mean
    exists. Under ``weight_semantics="prior"``, a prior weight ``w`` divides the
    squared scale by ``w`` (known relative precision, not an average of ``w``
    Student-t readings). Telling ``df = 30`` apart from a normal distribution
    needs several thousand rows, so leave ``df`` constant unless the data are
    large.

    Parameters
    ----------
    scale_floor : float, default=0.01
        Nonnegative lower bound on ``scale``, in response units, as in
        :class:`GaussianLS`. Fitted scales stay strictly above this bound; lower
        it when responses have a very small spread.

    See Also
    --------
    GaussianLS : Normal responses with location and standard-deviation predictors.
    SuperLSS : Construct and fit a distributional model with these predictors.
    """

    mean_parameter: ClassVar[str] = "mean"
    # On complete rows the expected cross-information between mean and (scale, df) is zero.
    orthogonal_scale: ClassVar[bool] = True
    response_support: ClassVar[ParameterSupport] = ParameterSupport()
    prior_weight_refusal: ClassVar[None] = None

    scale_floor: float = 0.01

    def __post_init__(self) -> None:
        object.__setattr__(self, "scale_floor", _validate_scale_floor(self.scale_floor))
        super().__post_init__()

    @property
    def spec(self) -> DeclaredScalarSpec:  # ty: ignore[invalid-attribute-override] -- by its floor
        return _spec(self.scale_floor)

    def to_config(self) -> dict[str, Any]:
        return {**super().to_config(), "scale_floor": self.scale_floor}

    def _law_data(self, weights) -> tuple[NDArray[np.float64]]:
        prior = weights.provenance.contract.semantics == "prior"
        return (np.sqrt(weights.values) if prior else np.ones_like(weights.values),)

    def _at_weights(self, theta: NDArray, weights: NDArray | None) -> NDArray[np.float64]:
        own = np.array(self._theta(theta))
        if weights is not None:
            own[:, 1] /= np.sqrt(_prior_weight_vector(weights, len(own)))
        return own

    def _law_rows(self, y, plan) -> LawRows:
        bound = self._plan(plan, len(y))
        carrier = float(np.sum(bound.parameter_independent_carrier))
        return LawRows("student_t", y, carrier, self._law_data(bound.weights), bound.multiplier)

    @property
    def start_law(self) -> _NormalStart | None:
        """Return the normal start law whose fitted mean and scale initialise this family."""
        return _NormalStart(self.scale_floor)

    def initialize(self, y, plan) -> InitialParameterState:
        response = self.validate_likelihood_plan(y, plan)
        normal = _NormalStart(self.scale_floor).initialize(response, plan)
        return self.starts_at(response, plan, normal.theta)[0]

    def _inside(self, scale):
        """Clamp ``scale`` strictly above ``scale_floor`` so the shifted log link stays finite."""
        return np.maximum(scale, 1.5 * self.scale_floor or np.finfo(float).tiny)

    def starts_at(self, y, plan, theta, design=None) -> tuple[InitialParameterState, ...]:
        """Build starting states from a normal fit's residuals.

        Combines ``theta``'s means with an EM-estimated scale factor and ``df``.
        When one response value holds more than half of the weight, appends a
        second start at that value with small scale and ``df = 1.2``, because
        the likelihood has a separate maximum there that the first start cannot
        reach.
        """
        rows, mass = _start_rows(len(y)), plan.multiplier
        (root,) = self._law_data(plan.weights)
        z = (y[rows] - theta[rows, 0]) / theta[rows, 1] * root[rows]
        starts = [(theta[:, 0], *scale_and_df_start(z, mass[rows]))]
        if (value := _majority(y, plan)) is not None:
            starts.append((value, 1e-3, 1.2))
        return tuple(
            InitialParameterState(
                np.column_stack(np.broadcast_arrays(mean, self._inside(theta[:, 1] * factor), df))
            )
            for mean, factor, df in starts
        )

    def cdf_prior_weighted(self, y, theta, weights) -> NDArray[np.float64]:
        return readonly(self._kernel.cdf(y, self._at_weights(theta, weights)))

    def quantile_prior_weighted(self, p, theta, weights) -> NDArray[np.float64]:
        return readonly(self._kernel.quantile(p, self._at_weights(theta, weights)))

    def expected_shortfall_prior_weighted(self, p, theta, weights) -> NDArray[np.float64]:
        return readonly(self._kernel.expected_shortfall(p, self._at_weights(theta, weights)))

    def variance_prior_weighted(self, theta, weights) -> NDArray[np.float64]:
        return readonly(self._kernel.variance(self._at_weights(theta, weights)))

    def mean_excess(self, v, theta) -> NDArray[np.float64]:
        values = self._theta(theta)
        return readonly(self._kernel.mean_excess(finite_amounts(v, len(values)), values))

    # Scale recession flags are not monotone in scale; see censored_recession.
    censored_recession_link_sensitive = ("scale",)

    def censored_recession(self, bounds) -> NDArray[np.bool_]:
        """Flag censored rows whose likelihood escapes along ``mean`` or ``scale``.

        A censored row open on its own side has no finite mean; if it is also
        truncated on the opposite side, its scale escapes as well. Unlike a
        normal law, a row truncated on its own side retains a finite mean
        because far from the mean the Student-t density flattens across the
        truncation window. ``df`` is never flagged.
        """
        right = (bounds.side > 0) & np.isposinf(bounds.upper)
        left = (bounds.side < 0) & np.isneginf(bounds.lower)
        scale = right & np.isfinite(bounds.lower) | left & np.isfinite(bounds.upper)
        return np.column_stack((right | left, scale, np.zeros(bounds.n_rows, dtype=bool)))

    def limit_disclosure(self, names, theta, y, plan, **_) -> str:
        """Return the fit warning when the training rows do not determine ``df`` coefficients ``names``."""
        return df_limit_note(
            self,
            names,
            theta,
            y,
            plan,
            value="mean",
            heaviest="variance is infinite), though the fitted mean still tracks the bulk of the "
            "responses; inspect extreme rows or consider a skewed family if the tails are one-sided",
            light="The fitted mean and scale are unaffected; use GaussianLS() for the same mean",
        )


@dataclass(frozen=True)
class _NormalStart(StudentTLSS):
    """Normal starting law represented as a Student-t with ``df = 1e60`` so every ``df`` derivative is zero."""

    start_law: ClassVar[None] = None

    def initialize(self, y, plan) -> InitialParameterState:
        weights = plan.weights.values
        mean = np.average(y, weights=weights)
        spread = self._inside(np.sqrt(np.average((y - mean) ** 2, weights=weights)))
        return InitialParameterState(np.tile([mean, spread, 1e60], (len(y), 1)))


_register_likelihood_reuse_contract(
    StudentTLSS,
    DeclaredScalarPlan,
    prepared_array_fields=("exact_response", "parameter_independent_carrier"),
    link_types=(LowerBoundedLogLink,),
)

__all__ = ["StudentTLSS"]
