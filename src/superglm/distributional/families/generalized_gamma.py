"""Prentice generalized gamma family, mean-parametrised by default."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.families._base import (
    array_digest,
    curvature_direction_from_rows,
    curvature_second_direction_from_rows,
    immutable,
    readonly,
    typed_plan,
    validated_float_response,
    validated_observation_response,
)
from superglm.distributional.families._compiled_rows import (
    CompiledThirdRows,
    LawRows,
    multiplied_rows,
)
from superglm.distributional.families._predictors import (
    LocationPredictor,
    MeanPredictor,
    ScalePredictor,
    ShapePredictor,
)
from superglm.distributional.families._response_bounds import (
    ResponseBounds,
    TailChannels,
    bind_observation,
    bounded_channels,
    censored_carrier,
    contract_third,
    log_window_values,
    refuse_bounded,
    require_finite_higher_derivatives,
)
from superglm.distributional.families.gaussian import LowerBoundedLogLink
from superglm.distributional.family import (
    _MEAN_DESCRIPTION,
    COMPLETE_OBSERVATION,
    FamilyCapabilities,
    FamilyLikelihoodPlan,
    InitialParameterState,
    NaturalLikelihoodEvaluation,
    ObservationContract,
    ParameterSpec,
    ParameterSupport,
    _register_likelihood_reuse_contract,
    _validated_derivative_order,
    _validated_parameter_matrix,
)
from superglm.distributional.kernels._body_functionals import (
    generalized_gamma_log_partial_moment,
    generalized_gamma_log_window_mean_excess,
    generalized_gamma_quantile_from_log_probability,
    log_probability_rows,
    quantile_cap,
    window_rows,
)
from superglm.distributional.kernels._declared_bounds import gg_window_jets
from superglm.distributional.kernels._mean_excess import (
    finite_amounts,
    generalized_gamma_mean_excess,
    on_positive_support,
)
from superglm.distributional.kernels.generalized_gamma import (
    GeneralizedGammaDomainError as GeneralizedGammaDomainError,
)
from superglm.distributional.kernels.generalized_gamma import (
    GeneralizedGammaMeanDomainError,
    generalized_gamma_cdf,
    generalized_gamma_expected_shortfall,
    generalized_gamma_expected_shortfall_from_mean,
    generalized_gamma_quantile,
    generalized_gamma_variance,
    initialize_generalized_gamma,
    location_expected_information,
    location_hessian_direction,
    location_of_mean,
    location_rows,
    location_third_fourth,
    log_mean_loading,
    mean_exists,
    mean_expected_information,
    mean_hessian_direction,
    mean_of_location,
    mean_rows,
    mean_third_fourth,
)
from superglm.distributional.likelihood_identity import (
    LOG_ERROR_UNITS,
    CarrierRounding,
    carrier_rounding_scale,
)
from superglm.distributional.weights import (
    ResolvedLikelihoodWeights,
    UnsupportedLikelihoodContractError,
)
from superglm.links import IdentityLink, Link, LogLink

Parametrisation = Literal["mean", "location"]
GeneralizedGammaRowLaw = Literal[
    "unit-prior-explicitly-equals-frequency/v1",
    "gg-prentice-literal-replication/v1",
    "gg-prentice-case-weighted/v1",
]
_FAMILY_NAME = "GeneralizedGammaLSS"
_HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)
_CAPABILITIES = FamilyCapabilities(
    max_derivative_order=2,
    expected_information=True,
    cdf=True,
    quantile=True,
    random=False,
    response_mean=True,
    censored_response=True,
)


def _location_log_window(lower: NDArray, upper: NDArray, theta: NDArray) -> NDArray[np.float64]:
    """``log P(lower < Y <= upper)`` per row of location coordinates ``(mu, sigma, Q)``."""

    def window(lo: NDArray, hi: NDArray, rows: NDArray) -> TailChannels:
        return gg_window_jets(lo, hi, theta[rows], order=0, mean_form=False)[0], None, None

    return log_window_values(lower, upper, len(theta), window, support_lower=0.0)


def _density_response(response, observation):
    """Harmless internal density/start values, never the observed thresholds."""
    bounds = observation.bounds
    if bounds is None:
        return response
    replace = (bounds.side != 0) & (response <= 0.0)
    return np.where(replace, 1.0, response) if np.any(replace) else response


def _validated_response(y: NDArray, observation=None, weights=None) -> NDArray[np.float64]:
    bounds = getattr(observation, "bounds", None)
    if bounds is not None:
        return validated_observation_response(
            y,
            censored=bounds.side != 0,
            exact_validator=_validated_response,
            input_positions=getattr(weights, "input_positions", None),
        )
    return validated_float_response(
        y,
        message="y must be a non-empty finite strictly positive vector",
        lower=0.0,
        lower_inclusive=False,
    )


def _validated_scale_floor(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise ValueError("scale_floor must be a finite non-negative number")
    return float(value)


@dataclass(frozen=True)
class GeneralizedGammaLikelihoodPlan:
    """One exact-response generalized gamma law and immutable carriers."""

    legacy_identifier_tag: ClassVar[str] = "GeneralizedGammaLSS/v1"

    weights: ResolvedLikelihoodWeights
    row_law: GeneralizedGammaRowLaw
    family_config: tuple[str, str, str]
    observation: ObservationContract
    exact_response: NDArray[np.float64]
    response_digest: str
    parameter_independent_carrier: NDArray[np.float64]
    carrier_digest: str

    @classmethod
    def _from_prepared(
        cls,
        *,
        weights: ResolvedLikelihoodWeights,
        row_law: GeneralizedGammaRowLaw,
        family_config: tuple[str, str, str],
        observation: ObservationContract,
        exact_response: NDArray,
        carrier: NDArray,
    ) -> GeneralizedGammaLikelihoodPlan:
        response = immutable(exact_response)
        immutable_carrier = immutable(carrier)
        return cls(
            weights=weights,
            row_law=row_law,
            family_config=family_config,
            observation=observation,
            exact_response=response,
            response_digest=array_digest(b"GeneralizedGammaLSS/response/v1\0", response),
            parameter_independent_carrier=immutable_carrier,
            carrier_digest=array_digest(b"GeneralizedGammaLSS/carrier/v1\0", immutable_carrier),
        )

    @property
    def plan_identifier(self) -> str:
        payload = "\0".join(
            (
                "GeneralizedGammaLSS/v2",
                self.row_law,
                *self.family_config,
                self.observation.kind,
                str(self.observation.schema_version),
                self.weights.digest,
                self.response_digest,
                *(() if self.observation.bounds is None else (self.observation.bounds.digest,)),
            )
        ).encode("utf-8")
        return f"GeneralizedGammaLSS/v2:{hashlib.sha256(payload).hexdigest()}"

    def carrier_rounding(self) -> CarrierRounding:
        """The carrier ``-m (log y + 0.5 log 2 pi)`` varies by platform."""
        carrier = self.parameter_independent_carrier
        multiplier = (
            self.weights.values if self.weights.provenance.contract.semantics != "prior" else 1.0
        )
        scale = carrier_rounding_scale(carrier, multiplier, 2.0 * abs(_HALF_LOG_TWO_PI))
        return CarrierRounding(carrier, scale, LOG_ERROR_UNITS)

    def take(self, indices: NDArray[np.integer]) -> GeneralizedGammaLikelihoodPlan:
        return GeneralizedGammaLikelihoodPlan._from_prepared(
            weights=self.weights.take(indices),
            row_law=self.row_law,
            family_config=self.family_config,
            observation=self.observation.take(indices),
            exact_response=self.exact_response[indices],
            carrier=self.parameter_independent_carrier[indices],
        )

    @property
    def multiplier(self) -> NDArray[np.float64]:
        """The log-likelihood multiplier per row: weights under frequency or case, ones under unit prior."""
        if self.row_law != "unit-prior-explicitly-equals-frequency/v1":
            return self.weights.values
        return np.ones_like(self.weights.values)


@dataclass(frozen=True)
class GeneralizedGammaLSS(
    CompiledThirdRows, MeanPredictor, LocationPredictor, ScalePredictor, ShapePredictor
):
    """Generalized gamma with natural parameters ``(mean | location, scale, shape)``.

    Prentice's ``(mu, sigma, Q)`` law on ``y > 0``: ``shape = 0`` is the
    log-normal, ``shape = 1`` the Weibull, ``shape = scale`` the gamma.  The
    default mean form puts ``E[Y]`` first under a log link, so its relativities
    multiply the mean; the location form puts the log-scale location first
    under an identity link and admits an infinite mean.

    Parameters
    ----------
    parametrisation : {"mean", "location"}, default="mean"
        Choose ``family.mean(...)`` for the conditional response mean or
        ``family.location(...)`` for Prentice's log-scale location. Declare
        ``family.scale(...)`` and ``family.shape(...)`` in either form.
        Scale is Prentice's sigma and shape is Q. Scale need not equal the
        standard deviation of the response or its logarithm.
    scale_floor : float, default=0.01
        Nonnegative lower bound on scale. Its default link is
        ``log(scale - scale_floor)``. Shape uses an identity link.

    Notes
    -----
    Changing the first parameter changes what its additive predictor
    describes. The mean form requires a finite response mean. Results
    contain ``mean, scale, shape`` or ``location, scale, shape``.
    ``predict`` returns the response mean in both forms, including infinity
    where the mean does not exist in the location form.
    """

    # Its curvature directions take stacked (m, n, K) directions on one state evaluation.
    stacked_curvature_directions: ClassVar[bool] = True
    # The compiled row kernels run on the pool, so the chunk stream stays on one thread.
    pools_rows: ClassVar[bool] = True
    # The response is strictly positive.
    response_support: ClassVar[ParameterSupport] = ParameterSupport(lower=0.0)

    parametrisation: Parametrisation = "mean"
    scale_floor: float = 0.01

    def __post_init__(self) -> None:
        if self.parametrisation not in ("mean", "location"):
            raise ValueError("parametrisation must be 'mean' or 'location'")
        object.__setattr__(self, "scale_floor", _validated_scale_floor(self.scale_floor))

    @property
    def parameters(self) -> tuple[ParameterSpec, ...]:
        first = (
            ParameterSpec(
                "mean",
                LogLink(),
                "mean",
                ParameterSupport(lower=0.0),
                "observed",
                label="Mean",
                description=_MEAN_DESCRIPTION,
            )
            if self.parametrisation == "mean"
            else ParameterSpec(
                "location",
                IdentityLink(),
                "location",
                ParameterSupport(),
                "observed",
                label="Location",
                description="Location (μ): where the log response is centred.",
            )
        )
        return (
            first,
            ParameterSpec(
                "scale",
                LowerBoundedLogLink(self.scale_floor),
                "scale",
                ParameterSupport(lower=self.scale_floor),
                "observed",
                label="σ",
                description="σ: how widely the log response spreads around its location.",
                quantity="σ",
                raising="widens",
            ),
            ParameterSpec(
                "shape",
                IdentityLink(),
                "shape",
                ParameterSupport(),
                "observed",
                label="Shape",
                description=(
                    "Shape (Q): 0 gives the log-normal, 1 the Weibull and Q = σ the gamma."
                ),
                raising="neither",
            ),
        )

    @property
    def default_prediction_name(self) -> str:
        return "conditional_mean"

    @property
    def mean_parameter(self) -> str | None:
        return "mean" if self.parametrisation == "mean" else None

    @property
    def capabilities(self) -> FamilyCapabilities:
        return _CAPABILITIES

    def censored_recession(self, bounds: ResponseBounds) -> NDArray[np.bool_]:
        """Every censored row escapes along the location or mean; none along scale or shape.

        At a fixed scale and shape ``log Y = mu + sigma W`` is a location
        family in ``mu``, and the mean form's ``mu = log m - log C(sigma, Q)``
        is a strictly increasing shift.  ``W``'s density is log-concave (``d^2
        log f/dw^2 = -e^(Q w)``), so the family has a monotone likelihood
        ratio in ``mu``, and within any truncation window ``P(Y > c)`` rises
        and ``P(Y <= c)`` falls strictly with ``mu``.  Along the scale or the
        shape a bound probability's limit depends on the fitted location and
        the other parameter, so those predictors are not flagged.
        """
        return np.column_stack((bounds.side != 0, np.zeros((bounds.n_rows, 2), dtype=bool)))

    def to_config(self) -> dict[str, Any]:
        return {
            "type": _FAMILY_NAME,
            "parametrisation": self.parametrisation,
            "scale_floor": self.scale_floor,
        }

    @property
    def _family_config(self) -> tuple[str, str, str]:
        return (
            "GeneralizedGammaLSS/v1",
            f"prentice-{self.parametrisation}/v1",
            f"scale_floor={self.scale_floor!r}",
        )

    def bind_likelihood(
        self,
        y: NDArray,
        weights: ResolvedLikelihoodWeights,
        observation: ObservationContract,
    ) -> GeneralizedGammaLikelihoodPlan:
        response = _validated_response(y, observation, weights)
        observation = bind_observation(
            observation, response, weights, support_lower=0.0, family_name=_FAMILY_NAME
        )
        if not isinstance(weights, ResolvedLikelihoodWeights):
            raise UnsupportedLikelihoodContractError(
                "GeneralizedGammaLSS requires resolved likelihood weights"
            )
        if len(weights.values) != len(response):
            raise UnsupportedLikelihoodContractError(
                "generalized gamma response rows do not match resolved likelihood-weight rows"
            )
        semantics = weights.provenance.contract.semantics
        if semantics == "prior":
            if not weights.provenance.all_unit:
                raise UnsupportedLikelihoodContractError(
                    "GeneralizedGammaLSS is not closed under arithmetic averaging (not a "
                    "reproductive family), so non-unit prior weights have no likelihood law; "
                    "fit observation-level rows, carry scaling through offsets, use "
                    "weight_semantics='case' for fractional observation weights, or use "
                    "weight_semantics='frequency' for integer replication"
                )
            row_law: GeneralizedGammaRowLaw = "unit-prior-explicitly-equals-frequency/v1"
            multiplier = np.ones_like(weights.values)
        elif semantics == "frequency":
            row_law = "gg-prentice-literal-replication/v1"
            multiplier = weights.values
        elif semantics == "case":
            row_law = "gg-prentice-case-weighted/v1"
            multiplier = weights.values
        else:  # pragma: no cover - resolved certification owns this branch
            raise UnsupportedLikelihoodContractError(
                "GeneralizedGammaLSS does not support the resolved likelihood-weight contract"
            )
        with np.errstate(over="ignore", invalid="ignore"):
            carrier = -multiplier * (
                np.log(_density_response(response, observation)) + _HALF_LOG_TWO_PI
            )
        carrier = censored_carrier(carrier, observation.bounds)
        if not np.all(np.isfinite(carrier)):
            raise UnsupportedLikelihoodContractError(
                "generalized gamma response carrier is not finite and representable"
            )
        return GeneralizedGammaLikelihoodPlan._from_prepared(
            weights=weights,
            row_law=row_law,
            family_config=self._family_config,
            observation=observation,
            exact_response=response,
            carrier=carrier,
        )

    def _plan(
        self, plan: FamilyLikelihoodPlan, n_observations: int
    ) -> GeneralizedGammaLikelihoodPlan:
        candidate = typed_plan(
            plan, GeneralizedGammaLikelihoodPlan, n_observations, family_name=_FAMILY_NAME
        )
        if candidate.family_config != self._family_config:
            raise UnsupportedLikelihoodContractError(
                "GeneralizedGammaLSS likelihood was prepared for another configuration"
            )
        return candidate

    def validate_likelihood_plan(
        self,
        y: NDArray,
        plan: FamilyLikelihoodPlan,
    ) -> NDArray[np.float64]:
        response = _validated_response(
            y, getattr(plan, "observation", None), getattr(plan, "weights", None)
        )
        candidate = self._plan(plan, len(response))
        observation = candidate.observation
        if observation != COMPLETE_OBSERVATION and (
            observation.bounds is None or observation.bounds.n_rows != len(response)
        ):
            raise UnsupportedLikelihoodContractError(
                "GeneralizedGammaLSS likelihood has an unsupported observation contract"
            )
        bound = candidate.exact_response
        if (
            bound.dtype != np.float64
            or bound.shape != response.shape
            or bound.flags.writeable
            or not np.all(np.isfinite(bound))
        ):
            raise UnsupportedLikelihoodContractError(
                "GeneralizedGammaLSS likelihood owns an invalid bound response"
            )
        if response.tobytes(order="C") != bound.tobytes(order="C"):
            raise UnsupportedLikelihoodContractError(
                "GeneralizedGammaLSS likelihood response does not match the fitted response"
            )
        return bound

    def initialize(self, y: NDArray, plan: FamilyLikelihoodPlan) -> InitialParameterState:
        response = _validated_response(
            y, getattr(plan, "observation", None), getattr(plan, "weights", None)
        )
        bound = self._plan(plan, len(response))
        theta = initialize_generalized_gamma(
            _density_response(response, bound.observation),
            bound.multiplier,
            parametrisation=self.parametrisation,
            scale_floor=self.scale_floor,
        )
        return InitialParameterState(theta=theta)

    def _theta(self, theta: NDArray, n_observations: int | None) -> NDArray[np.float64]:
        return _validated_parameter_matrix(
            theta,
            n_observations=n_observations,
            parameters=self.parameters,
            family_name=_FAMILY_NAME,
        )

    def _law_rows(self, y: NDArray[np.float64], plan: FamilyLikelihoodPlan) -> LawRows:
        return multiplied_rows(
            f"generalized_gamma_{self.parametrisation}", y, self._plan(plan, len(y))
        )

    def evaluate_natural(
        self,
        y: NDArray,
        theta: NDArray,
        plan: FamilyLikelihoodPlan,
        *,
        derivative_order: int = 2,
    ) -> NaturalLikelihoodEvaluation:
        order = _validated_derivative_order(derivative_order)
        response = _validated_response(
            y, getattr(plan, "observation", None), getattr(plan, "weights", None)
        )
        values = self._theta(theta, len(response))
        bound = self._plan(plan, len(response))
        return self._evaluate_rows(response, values, bound, order)

    def _evaluate_rows(
        self,
        response: NDArray,
        values: NDArray,
        bound: GeneralizedGammaLikelihoodPlan,
        order: int,
        higher: tuple[NDArray, ...] = (),
    ) -> NaturalLikelihoodEvaluation:
        """Evaluate the likelihood, adjusting any supplied higher derivatives in the same pass."""
        rows = mean_rows if self.parametrisation == "mean" else location_rows
        evaluated = rows(
            _density_response(response, bound.observation),
            values[:, 0],
            values[:, 1],
            values[:, 2],
            bound.multiplier,
            derivative_order=order,
        )
        optimizing, score, hessian, valid = (
            evaluated.optimizing_log_likelihood,
            evaluated.score,
            evaluated.hessian_packed,
            evaluated.valid,
        )
        if bound.observation.bounds is not None:

            def window(lower: NDArray, upper: NDArray, at: NDArray):
                theta = values[at]
                jets = self._window_jets(lower, upper, theta, order + len(higher))
                if not higher:
                    return jets[0], *(jets[k] if order >= k else None for k in (1, 2))
                # A higher-order tail can fail even when the score and
                # Hessian exist. Recover those rows at their own order and
                # leave the high channels exactly as their engine returned.
                finite = np.isfinite(jets[0])
                for channel in jets[1:3]:
                    finite &= np.all(np.isfinite(channel), axis=1)
                if not np.all(finite):
                    retry = ~finite
                    low = self._window_jets(lower[retry], upper[retry], theta[retry], 2)
                    for target, recovered in zip(jets[:3], low, strict=True):
                        target[retry] = recovered
                return jets

            optimizing, score, hessian, valid = bounded_channels(
                optimizing,
                score,
                hessian,
                valid,
                response=response,
                bounds=bound.observation.bounds,
                multiplier=bound.multiplier,
                window=window,
                derivative_order=order,
                higher=higher,
            )
        return NaturalLikelihoodEvaluation(
            optimizing_log_likelihood=optimizing,
            parameter_independent_carrier=bound.parameter_independent_carrier,
            score=score,
            hessian_packed=hessian,
            valid=valid,
        )

    def _window_jets(self, lower: NDArray, upper: NDArray, theta: NDArray, order: int):
        # The tail primitive expects at least one effective endpoint. A right
        # censor at/below zero observes the whole positive support exactly.
        lower = np.maximum(lower, 0.0)
        whole = (lower == 0.0) & np.isposinf(upper)
        mean_form = self.parametrisation == "mean"
        if not np.any(whole):
            return gg_window_jets(lower, upper, theta, order=order, mean_form=mean_form)
        jets = (np.zeros(len(theta)),) + tuple(
            np.zeros((len(theta), math.comb(2 + level, level))) for level in range(1, order + 1)
        )
        rows = np.flatnonzero(~whole)
        if len(rows):
            partial = gg_window_jets(
                lower[rows], np.asarray(upper)[rows], theta[rows], order=order, mean_form=mean_form
            )
            for target, source in zip(jets, partial, strict=True):
                target[rows] = source
        if mean_form:
            invalid = ~mean_exists(theta[:, 1], theta[:, 2])
            for channel in jets:
                channel[invalid] = np.nan
        return jets

    def predictor_curvature_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        eta_direction: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
    ) -> NDArray[np.float64]:
        """Differentiate observed predictor curvature along one predictor path."""

        response = _validated_response(
            y, getattr(plan, "observation", None), getattr(plan, "weights", None)
        )
        bound = self._plan(plan, len(response))
        rows = (
            mean_hessian_direction if self.parametrisation == "mean" else location_hessian_direction
        )

        @np.errstate(over="ignore", invalid="ignore", under="ignore")
        def evaluate(theta: NDArray, natural: NDArray):
            theta = self._theta(theta, len(response))
            bounds = bound.observation.bounds
            complete = rows(
                _density_response(response, bound.observation),
                theta[:, 0],
                theta[:, 1],
                theta[:, 2],
                natural,
                bound.multiplier,
            )
            if bounds is None:
                return self._evaluate_rows(response, theta, bound, 2), complete
            share = np.zeros((len(response), 10))
            evaluation = self._evaluate_rows(response, theta, bound, 2, (share,))
            require_finite_higher_derivatives((share,))
            kept = (bounds.side == 0)[:, None]
            return evaluation, np.where(kept, complete, 0.0) + contract_third(share, natural)

        return curvature_direction_from_rows(
            response, eta, eta_direction, links, len(self.parameters), evaluate
        )

    def predictor_curvature_second_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        direction_a: NDArray,
        direction_b: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
    ) -> NDArray[np.float64]:
        """Differentiate observed predictor curvature twice, along ``a`` then ``b``."""

        response = _validated_response(
            y, getattr(plan, "observation", None), getattr(plan, "weights", None)
        )
        bound = self._plan(plan, len(response))
        rows = mean_third_fourth if self.parametrisation == "mean" else location_third_fourth

        def evaluate(theta: NDArray, _natural_a: NDArray, _natural_b: NDArray):
            theta = self._theta(theta, len(response))
            higher = rows(
                _density_response(response, bound.observation),
                theta[:, 0],
                theta[:, 1],
                theta[:, 2],
                bound.multiplier,
            )
            if bound.observation.bounds is not None:
                evaluation = self._evaluate_rows(response, theta, bound, 2, higher)
                require_finite_higher_derivatives(higher)
            else:
                evaluation = self._evaluate_rows(response, theta, bound, 2)
            return evaluation, *higher

        return curvature_second_direction_from_rows(
            response, eta, direction_a, direction_b, links, len(self.parameters), evaluate
        )

    def expected_information_natural(
        self,
        theta: NDArray,
        plan: FamilyLikelihoodPlan,
    ) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        bound = self._plan(plan, len(values))
        refuse_bounded(bound.observation, "GeneralizedGammaLSS expected information")
        if self.parametrisation == "mean":
            return mean_expected_information(
                values[:, 0], values[:, 1], values[:, 2], bound.multiplier
            )
        return location_expected_information(values[:, 1], values[:, 2], bound.multiplier)

    def _location_coordinates(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.parametrisation == "mean":
            return location_of_mean(values[:, 0], values[:, 1], values[:, 2])
        return values[:, 0]

    def has_law(self, theta: NDArray) -> NDArray[np.bool_]:
        """Return per row whether ``theta`` defines a valid generalised gamma distribution.

        Only the default mean parametrisation can fail: a generalised gamma with a
        negative shape has a finite mean only while ``scale * |shape| < 1``, so rows
        breaking that inequality have no distribution with the predicted mean. The
        location parametrisation defines a distribution on every row.
        """
        values = self._theta(theta, None)
        if self.parametrisation != "mean":
            return np.ones(len(values), dtype=bool)
        return mean_exists(values[:, 1], values[:, 2])

    def with_law(self, theta: NDArray) -> NDArray[np.float64]:
        """Return a copy of ``theta`` with shape 0 on every row (log-normal stand-in).

        Shape 0 defines a valid log-normal distribution of the row's mean (or
        location) and scale, so a reader can evaluate rows ``has_law`` rejects,
        validate their amount or probability, and then blank their entries to NaN.
        """
        values = np.array(self._theta(theta, None), dtype=np.float64, copy=True)
        values[:, 2] = 0.0
        return values

    #: Explanation appended to the prediction warning for rows where ``has_law`` is False.
    no_law_reason = (
        "On those rows the shape is negative with scale * |shape| >= 1, where no generalised "
        "gamma has a finite mean. Use GeneralizedGammaLSS(parametrisation='location'), which "
        "defines a distribution on every row, or give the shape and scale simpler terms."
    )

    def default_prediction(self, theta: NDArray) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        if self.parametrisation == "mean":
            return readonly(values[:, 0])
        return mean_of_location(values[:, 0], values[:, 1], values[:, 2])

    def variance(self, theta: NDArray) -> NDArray[np.float64]:
        """Population variance, with infinity for a divergent second moment."""
        values = self._theta(theta, None)
        return generalized_gamma_variance(
            values[:, 0], values[:, 1], values[:, 2], parametrisation=self.parametrisation
        )

    def log_window_probability(
        self,
        lower: NDArray,
        upper: NDArray,
        theta: NDArray,
        weights: NDArray | None = None,
    ) -> NDArray[np.float64]:
        """``log P(lower < Y <= upper)`` per row; NaN where the mean form's mean does not exist."""
        if weights is not None and not np.all(np.asarray(weights, dtype=np.float64) == 1.0):
            raise UnsupportedLikelihoodContractError(
                "GeneralizedGammaLSS has no prior-weighted row law, so its window probability "
                "takes no non-unit prior weights"
            )
        values = self._theta(theta, None)

        def window(lo: NDArray, hi: NDArray, at: NDArray) -> TailChannels:
            return self._window_jets(lo, hi, values[at], 0)[0], None, None

        return readonly(log_window_values(lower, upper, len(values), window, support_lower=0.0))

    def cdf(self, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        if self.parametrisation == "mean" and not np.all(mean_exists(values[:, 1], values[:, 2])):
            raise GeneralizedGammaMeanDomainError(
                "generalized gamma mean does not exist for every row"
            )
        response = np.broadcast_to(np.asarray(y, dtype=np.float64), (len(values),))
        if not np.all(np.isfinite(response)):
            raise GeneralizedGammaDomainError("y must be finite")
        out = np.zeros_like(response)
        interior = response > 0.0
        if np.any(interior):
            inside_values = values[interior]
            out[interior] = generalized_gamma_cdf(
                response[interior],
                self._location_coordinates(inside_values),
                inside_values[:, 1],
                inside_values[:, 2],
            )
        return readonly(out)

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        probabilities = np.broadcast_to(np.asarray(p, dtype=np.float64), (len(values),))
        return generalized_gamma_quantile(
            probabilities, self._location_coordinates(values), values[:, 1], values[:, 2]
        )

    def mean_excess(self, v: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """Return ``E[Y - v | Y > v]`` per row; ``inf`` where the location form has no mean.

        The law weighted by ``y`` is evaluated in location coordinates directly by the
        window kernel, so its smaller scale is not held to ``scale_floor``. Non-finite
        amounts are refused with ``ValueError``; in the mean parametrisation, any row
        without a finite mean raises ``GeneralizedGammaDomainError``.

        Accuracy on ordinary laws is about ``2e-14`` in the tail and ``1.4e-12`` in the
        body at ``scale = 0.01`` (``1e-13`` at ``scale = 0.05``). For negative shape
        ``Q``, the tail branch uses a continued fraction for the gamma mean deficit
        derived by this project and checked against high-precision arithmetic
        (``mpmath``) to ``0.3 u``; it is not formally proved.
        """
        values = self._theta(theta, None)
        sigma, q = values[:, 1], values[:, 2]
        exists = mean_exists(sigma, q)
        mean_form = self.parametrisation == "mean"
        if mean_form and not np.all(exists):
            raise GeneralizedGammaMeanDomainError(
                "generalized gamma mean does not exist for every row"
            )
        amount = finite_amounts(v, len(values))
        location = self._location_coordinates(values)
        log_mean = np.full(len(values), np.inf)
        if mean_form:
            log_mean = np.log(values[:, 0])
        elif np.any(exists):
            log_mean[exists] = location[exists] + log_mean_loading(sigma[exists], q[exists])[0]

        def inside(rows: NDArray[np.intp]) -> NDArray[np.float64]:
            at_amount = amount[rows]

            def log_survival(at: NDArray[np.intp], mu: NDArray, scale: NDArray, shape: NDArray):
                return gg_window_jets(
                    at_amount[at],
                    np.full(len(at), np.inf),
                    np.column_stack((mu, scale, shape)),
                    order=0,
                    mean_form=False,
                )[0]

            return generalized_gamma_mean_excess(
                at_amount, location[rows], sigma[rows], q[rows], log_mean[rows], log_survival
            )

        return on_positive_support(
            amount, lambda rows: self.default_prediction(values[rows]), inside
        )

    def _mean_form_values(self, theta: NDArray, method: str) -> NDArray[np.float64]:
        """Validated mean-form parameters, every row with its finite mean."""
        if self.parametrisation != "mean":
            raise GeneralizedGammaDomainError(
                f"GeneralizedGammaLSS(parametrisation='location') cannot give {method}: in "
                "the location form the mean may not exist. Use GeneralizedGammaLSS(), the mean "
                "parametrisation"
            )
        values = self._theta(theta, None)
        if not np.all(mean_exists(values[:, 1], values[:, 2])):
            raise GeneralizedGammaMeanDomainError(
                "generalized gamma mean does not exist for every row"
            )
        return values

    def log_partial_moment(
        self, lower: NDArray, upper: NDArray, theta: NDArray
    ) -> NDArray[np.float64]:
        """``log E[Y 1(lower < Y <= upper)]`` per row; windows as :meth:`log_window_probability`.

        The law weighted by ``y`` is the generalized gamma at location
        ``mu + scale log1p(scale shape)/shape``, scale ``scale/sqrt(1 + scale shape)`` and
        shape ``shape/sqrt(1 + scale shape)``, so the moment is the mean times its window
        probability. Mean parametrisation only: the location form is refused with
        ``GeneralizedGammaDomainError``.
        """
        values = self._mean_form_values(theta, "log_partial_moment")
        return readonly(
            generalized_gamma_log_partial_moment(
                lower,
                upper,
                np.log(values[:, 0]),
                self._location_coordinates(values),
                values[:, 1],
                values[:, 2],
                _location_log_window,
            )
        )

    def quantile_from_log_probability(
        self, log_p: NDArray, theta: NDArray, upper: float
    ) -> NDArray[np.float64]:
        """The ``y`` with ``log P(Y <= y) = log_p`` per row, at most ``upper``.

        Each row reads its smaller tail, so ``log_p`` near zero keeps its precision.
        ``log_p`` may lie below the log of the smallest float64: there, and where the
        quantile leaves float64 range, it is bisected on ``log y`` against the log CDF, and
        is 0 when the root lies below ``2^-1075``. Mean parametrisation only.
        """
        values = self._mean_form_values(theta, "quantile_from_log_probability")
        return readonly(
            generalized_gamma_quantile_from_log_probability(
                log_probability_rows(log_p, len(values)),
                self._location_coordinates(values),
                values[:, 1],
                values[:, 2],
                quantile_cap(upper),
            )
        )

    def log_window_mean_excess(
        self, lower: NDArray, width: NDArray, theta: NDArray
    ) -> NDArray[np.float64]:
        """``log E[Y - lower | lower < Y <= lower + width]`` per row, by quadrature.

        This serves windows too narrow for the partial moment less ``lower`` times the window
        probability, which cancel there. The quadrature's relative tolerance is ``1e-10``.
        Mean parametrisation only.
        """
        values = self._mean_form_values(theta, "log_window_mean_excess")
        start, span = window_rows(lower, width, len(values))
        return readonly(
            generalized_gamma_log_window_mean_excess(
                start, span, self._location_coordinates(values), values[:, 1], values[:, 2]
            )
        )

    def expected_shortfall(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """``E[Y | Y > q_p]`` per row in either natural parametrisation."""
        values = self._theta(theta, None)
        probabilities = np.broadcast_to(np.asarray(p, dtype=np.float64), (len(values),))
        if self.parametrisation == "mean":
            return generalized_gamma_expected_shortfall_from_mean(
                probabilities,
                values[:, 0],
                values[:, 1],
                values[:, 2],
            )
        return generalized_gamma_expected_shortfall(
            probabilities,
            self._location_coordinates(values),
            values[:, 1],
            values[:, 2],
        )

    def diagnose_repeated_curvature_failure(
        self,
        y: NDArray,
        weights: ResolvedLikelihoodWeights,
    ) -> Exception | None:
        del y, weights
        if self.parametrisation != "mean":
            return None
        return GeneralizedGammaDomainError(
            "GeneralizedGammaLSS curvature failed repeatedly in the mean form; a likely cause "
            "is a cell pressing against the infinite-mean boundary (shape < 0 with "
            "scale * |shape| -> 1). Inspect predict_parameters() for rows with scale * |shape| "
            "near 1, or fit GeneralizedGammaLSS(parametrisation='location') for tail work "
            "where an infinite mean is legitimate"
        )


_register_likelihood_reuse_contract(
    GeneralizedGammaLSS,
    GeneralizedGammaLikelihoodPlan,
    prepared_array_fields=("exact_response", "parameter_independent_carrier"),
    link_types=(LowerBoundedLogLink,),
)
