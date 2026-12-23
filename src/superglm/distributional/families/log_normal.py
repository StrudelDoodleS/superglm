"""Two-parameter log-normal family, mean-parametrised by default."""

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
    contract_second_direction,
    immutable,
    readonly,
    second_direction_arrays,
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
)
from superglm.distributional.families._response_bounds import (
    LEFT_CENSORED,
    ResponseBounds,
    TailChannels,
    bind_observation,
    bounded_channels,
    bounded_share,
    censored_carrier,
    contract_third,
    log_window_values,
    refuse_bounded,
)
from superglm.distributional.families._variance import _variance_product
from superglm.distributional.families.gaussian import (
    LowerBoundedLogLink,
    _normal_censored_recession,
)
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
    log_normal_log_partial_moment,
    log_normal_log_window_mean_excess,
    log_normal_quantile_from_log_probability,
    log_probability_rows,
    quantile_cap,
    window_rows,
)
from superglm.distributional.kernels._declared_bounds import (
    log_normal_window_jets,
    normal_predictor_jets,
)
from superglm.distributional.kernels._mean_excess import (
    finite_amounts,
    log_normal_mean_excess,
    on_positive_support,
)
from superglm.distributional.kernels.log_normal import (
    LogNormalDomainError,
    initialize_log_normal,
    location_curvature_directional,
    location_expected_information,
    location_of_mean,
    location_rows,
    log_normal_cdf,
    log_normal_expected_shortfall,
    log_normal_expected_shortfall_from_mean,
    log_normal_quantile,
    mean_curvature_directional,
    mean_expected_information,
    mean_of_location,
    mean_rows,
    predictor_fourth_derivatives,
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
LogNormalRowLaw = Literal[
    "unit-prior-explicitly-equals-frequency/v1",
    "log-normal-literal-replication/v1",
    "log-normal-case-weighted/v1",
]
_FAMILY_NAME = "LogNormalLS"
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
    """``log P(lower < Y <= upper)`` per row of location coordinates, at any positive scale."""

    def window(lo: NDArray, hi: NDArray, rows: NDArray) -> TailChannels:
        return log_normal_window_jets(lo, hi, theta[rows], order=0, mean_form=False)[0], None, None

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
class LogNormalLikelihoodPlan:
    """One exact-response log-normal law and immutable carriers."""

    legacy_identifier_tag: ClassVar[str] = "LogNormalLS/v1"

    weights: ResolvedLikelihoodWeights
    row_law: LogNormalRowLaw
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
        row_law: LogNormalRowLaw,
        family_config: tuple[str, str, str],
        observation: ObservationContract,
        exact_response: NDArray,
        carrier: NDArray,
    ) -> LogNormalLikelihoodPlan:
        response = immutable(exact_response)
        immutable_carrier = immutable(carrier)
        return cls(
            weights=weights,
            row_law=row_law,
            family_config=family_config,
            observation=observation,
            exact_response=response,
            response_digest=array_digest(b"LogNormalLS/response/v1\0", response),
            parameter_independent_carrier=immutable_carrier,
            carrier_digest=array_digest(b"LogNormalLS/carrier/v1\0", immutable_carrier),
        )

    @property
    def plan_identifier(self) -> str:
        payload = "\0".join(
            (
                "LogNormalLS/v2",
                self.row_law,
                *self.family_config,
                self.observation.kind,
                str(self.observation.schema_version),
                self.weights.digest,
                self.response_digest,
                *(() if self.observation.bounds is None else (self.observation.bounds.digest,)),
            )
        ).encode("utf-8")
        return f"LogNormalLS/v2:{hashlib.sha256(payload).hexdigest()}"

    def carrier_rounding(self) -> CarrierRounding:
        """The carrier ``-m (log y + 0.5 log 2 pi)`` varies by platform."""
        carrier = self.parameter_independent_carrier
        multiplier = (
            self.weights.values if self.weights.provenance.contract.semantics != "prior" else 1.0
        )
        scale = carrier_rounding_scale(carrier, multiplier, 2.0 * abs(_HALF_LOG_TWO_PI))
        return CarrierRounding(carrier, scale, LOG_ERROR_UNITS)

    def take(self, indices: NDArray[np.integer]) -> LogNormalLikelihoodPlan:
        return LogNormalLikelihoodPlan._from_prepared(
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
class LogNormalLS(CompiledThirdRows, MeanPredictor, LocationPredictor, ScalePredictor):
    """Log-normal with natural parameters ``(mean | location, scale)``.

    ``log Y ~ N(mu, sigma^2)`` on ``y > 0``.  The default mean form puts
    ``E[Y]`` first under a log link, so its relativities multiply the mean and
    the scale predictor only redistributes mass within a cell; the location
    form puts ``mu`` first under an identity link, where relativities multiply
    every quantile.  The mean always exists, so neither form has an invalid
    region.

    Parameters
    ----------
    parametrisation : {"mean", "location"}, default="mean"
        Choose the first modeled parameter. Use ``family.mean(...)`` for
        ``E[Y]`` (Mean) or, in location form, ``family.location(...)`` for
        ``E[log Y]``. Declare ``family.scale(...)`` in either form; ``scale``
        is ``sigma`` (standard deviation of the log response, labelled CV in
        model output, with exact ``CV = sqrt(exp(sigma**2) - 1)``). Changing
        forms changes which quantity the first additive predictor describes.
    scale_floor : float, default=0.01
        Nonnegative lower bound on scale. Its default link is
        ``log(scale - scale_floor)``.

    Notes
    -----
    Fit the positive response directly. Results contain ``mean, scale`` or
    ``location, scale`` according to the selected form. ``predict`` returns
    the response mean in both forms.
    """

    # Its curvature directions take stacked (m, n, K) directions on one state evaluation.
    stacked_curvature_directions: ClassVar[bool] = True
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
                description="Location (μ): the mean of the log response.",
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
                label="CV",
                description="Coefficient of variation (CV): standard deviation ÷ mean.",
                quantity="σ",
                raising="widens",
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

    # The scale's flags are not monotone in the scale; see censored_recession.
    censored_recession_link_sensitive = ("scale",)

    def censored_recession(self, bounds: ResponseBounds) -> NDArray[np.bool_]:
        """Every censored row escapes along the location or mean; some escape along the scale.

        On ``log Y`` the law is normal, so the location (or the mean at fixed
        ``sigma``) moves every bound probability one way within any truncation
        window.  In the location form the scale is the normal one: a row
        right-censored above a lower truncation bound with no upper bound, or
        left-censored below an upper bound with no lower one, escapes along it.
        In the mean form ``P(Y <= c) = Phi(sigma/2 - log(m/c)/sigma)`` nears one
        only as ``sigma`` grows, whatever ``m``, and so does
        ``P(Y <= c | Y <= b)``, so a left-censored row with no lower truncation
        bound escapes along the scale.  ``P(Y > c)`` instead peaks at
        ``sigma = sqrt(2 log(c/m))`` below a limit, a lower bound keeps a
        left-censored row's probability below one as ``sigma`` grows, and
        elsewhere the scale's direction depends on the fitted mean or location.
        """
        if self.parametrisation == "location":
            return _normal_censored_recession(bounds)
        scale = (bounds.side == LEFT_CENSORED) & ~np.isfinite(bounds.lower)
        return np.column_stack((bounds.side != 0, scale))

    def to_config(self) -> dict[str, Any]:
        return {
            "type": _FAMILY_NAME,
            "parametrisation": self.parametrisation,
            "scale_floor": self.scale_floor,
        }

    @property
    def _family_config(self) -> tuple[str, str, str]:
        return (
            "LogNormalLS/v1",
            f"log-normal-{self.parametrisation}/v1",
            f"scale_floor={self.scale_floor!r}",
        )

    def bind_likelihood(
        self,
        y: NDArray,
        weights: ResolvedLikelihoodWeights,
        observation: ObservationContract,
    ) -> LogNormalLikelihoodPlan:
        response = _validated_response(y, observation, weights)
        observation = bind_observation(
            observation, response, weights, support_lower=0.0, family_name=_FAMILY_NAME
        )
        if not isinstance(weights, ResolvedLikelihoodWeights):
            raise UnsupportedLikelihoodContractError(
                "LogNormalLS requires resolved likelihood weights"
            )
        if len(weights.values) != len(response):
            raise UnsupportedLikelihoodContractError(
                "log-normal response rows do not match resolved likelihood-weight rows"
            )
        semantics = weights.provenance.contract.semantics
        if semantics == "prior":
            if not weights.provenance.all_unit:
                raise UnsupportedLikelihoodContractError(
                    "LogNormalLS is not closed under arithmetic averaging (not a reproductive "
                    "family), so non-unit prior weights have no likelihood law; fit "
                    "observation-level rows, carry scaling through offsets, use "
                    "weight_semantics='case' for fractional observation weights, or use "
                    "weight_semantics='frequency' for integer replication"
                )
            row_law: LogNormalRowLaw = "unit-prior-explicitly-equals-frequency/v1"
            multiplier = np.ones_like(weights.values)
        elif semantics == "frequency":
            row_law = "log-normal-literal-replication/v1"
            multiplier = weights.values
        elif semantics == "case":
            row_law = "log-normal-case-weighted/v1"
            multiplier = weights.values
        else:  # pragma: no cover - resolved certification owns this branch
            raise UnsupportedLikelihoodContractError(
                "LogNormalLS does not support the resolved likelihood-weight contract"
            )
        with np.errstate(over="ignore", invalid="ignore"):
            carrier = censored_carrier(
                -multiplier * (np.log(_density_response(response, observation)) + _HALF_LOG_TWO_PI),
                observation.bounds,
            )
        if not np.all(np.isfinite(carrier)):
            raise UnsupportedLikelihoodContractError(
                "log-normal response carrier is not finite and representable"
            )
        return LogNormalLikelihoodPlan._from_prepared(
            weights=weights,
            row_law=row_law,
            family_config=self._family_config,
            observation=observation,
            exact_response=response,
            carrier=carrier,
        )

    def _plan(self, plan: FamilyLikelihoodPlan, n_observations: int) -> LogNormalLikelihoodPlan:
        candidate = typed_plan(
            plan, LogNormalLikelihoodPlan, n_observations, family_name=_FAMILY_NAME
        )
        if candidate.family_config != self._family_config:
            raise UnsupportedLikelihoodContractError(
                "LogNormalLS likelihood was prepared for another configuration"
            )
        return candidate

    def validate_likelihood_plan(
        self, y: NDArray, plan: FamilyLikelihoodPlan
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
                "LogNormalLS likelihood has an unsupported observation contract"
            )
        bound = candidate.exact_response
        if (
            bound.dtype != np.float64
            or bound.shape != response.shape
            or bound.flags.writeable
            or not np.all(np.isfinite(bound))
        ):
            raise UnsupportedLikelihoodContractError(
                "LogNormalLS likelihood owns an invalid bound response"
            )
        if response.tobytes(order="C") != bound.tobytes(order="C"):
            raise UnsupportedLikelihoodContractError(
                "LogNormalLS likelihood response does not match the fitted response"
            )
        return bound

    def initialize(self, y: NDArray, plan: FamilyLikelihoodPlan) -> InitialParameterState:
        response = _validated_response(
            y, getattr(plan, "observation", None), getattr(plan, "weights", None)
        )
        bound = self._plan(plan, len(response))
        theta = initialize_log_normal(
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
        bound = self._plan(plan, len(y))
        if self.parametrisation == "mean":
            return multiplied_rows("log_normal_mean", y, bound)
        return multiplied_rows("normal", np.log(y), bound)._replace(data=(1.0,))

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
        mean_form = self.parametrisation == "mean"
        rows = mean_rows if mean_form else location_rows
        evaluated = rows(
            _density_response(response, bound.observation),
            values[:, 0],
            values[:, 1],
            bound.multiplier,
            derivative_order=order,
        )
        optimizing, score, hessian, valid = (
            evaluated.optimizing_log_likelihood,
            evaluated.score,
            evaluated.hessian_packed,
            evaluated.valid,
        )
        bounds = bound.observation.bounds
        if bounds is not None:

            def window(lower: NDArray, upper: NDArray, selected: NDArray) -> TailChannels:
                jets = log_normal_window_jets(
                    lower, upper, values[selected], order=order, mean_form=mean_form
                )
                return jets[0], *(jets[k] if order >= k else None for k in (1, 2))

            optimizing, score, hessian, valid = bounded_channels(
                optimizing,
                score,
                hessian,
                valid,
                response=response,
                bounds=bounds,
                multiplier=bound.multiplier,
                window=window,
                derivative_order=order,
            )
        return NaturalLikelihoodEvaluation(
            optimizing_log_likelihood=optimizing,
            parameter_independent_carrier=bound.parameter_independent_carrier,
            score=score,
            hessian_packed=hessian,
            valid=valid,
        )

    def expected_information_natural(
        self, theta: NDArray, plan: FamilyLikelihoodPlan
    ) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        bound = self._plan(plan, len(values))
        refuse_bounded(bound.observation, "LogNormalLS expected information")
        if self.parametrisation == "mean":
            return mean_expected_information(values[:, 0], values[:, 1], bound.multiplier)
        return location_expected_information(values[:, 1], bound.multiplier)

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
        first_link = LogLink if self.parametrisation == "mean" else IdentityLink
        link_tuple = tuple(links)
        if (
            len(link_tuple) != 2
            or type(link_tuple[0]) is not first_link
            or type(link_tuple[1]) is not LowerBoundedLogLink
            or link_tuple[1].floor != self.scale_floor
        ):
            raise UnsupportedLikelihoodContractError(
                "log-normal endpoint curvature derivatives require the built-in links"
            )
        bound = self._plan(plan, len(response))
        directional = (
            mean_curvature_directional
            if self.parametrisation == "mean"
            else location_curvature_directional
        )
        complete = directional(
            _density_response(response, bound.observation),
            eta,
            eta_direction,
            bound.multiplier,
            scale_floor=self.scale_floor,
        )
        if bound.observation.bounds is None:
            return complete
        third, kept = self._bounded_share(bound, response, eta, 3)
        direction = np.asarray(eta_direction, dtype=np.float64)
        result = np.where(kept[:, None], complete, 0.0) - contract_third(third, direction)
        return readonly(result)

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
        first_link = LogLink if self.parametrisation == "mean" else IdentityLink
        link_tuple = tuple(links)
        if (
            len(link_tuple) != 2
            or type(link_tuple[0]) is not first_link
            or type(link_tuple[1]) is not LowerBoundedLogLink
            or link_tuple[1].floor != self.scale_floor
        ):
            raise UnsupportedLikelihoodContractError(
                "log-normal endpoint curvature derivatives require the built-in links"
            )
        bound = self._plan(plan, len(response))
        single = np.ndim(direction_a) == 2
        predictors, first, second = second_direction_arrays(
            response, eta, direction_a, direction_b, 2
        )
        fourth = predictor_fourth_derivatives(
            _density_response(response, bound.observation),
            predictors,
            bound.multiplier,
            parametrisation=self.parametrisation,
            scale_floor=self.scale_floor,
        )
        if bound.observation.bounds is not None:
            share, kept = self._bounded_share(bound, response, predictors, 4)
            fourth = np.where(kept[:, None], fourth, 0.0) + share
        result = contract_second_direction(fourth, first, second)
        return readonly(result[0] if single else result)

    def _bounded_share(self, bound: LogNormalLikelihoodPlan, response: NDArray, eta, order: int):
        """Bounded rows' packed predictor derivatives of ``order``; see ``bounded_share``.

        The window is formed in ``(mu, sigma)`` and composed straight to the
        predictors, ``mu = a`` or ``a - sigma^2/2``, never through ``m = e^a``.
        """
        assert bound.observation.bounds is not None
        predictors = np.asarray(eta, dtype=np.float64)
        mean_form = self.parametrisation == "mean"

        def window_jets(lower: NDArray, upper: NDArray, rows: NDArray, jet_order: int):
            with np.errstate(over="ignore", under="ignore"):
                increment = np.exp(predictors[rows, 1])
            scale = self.scale_floor + increment
            location = (
                predictors[rows, 0] - 0.5 * scale * scale if mean_form else predictors[rows, 0]
            )
            jets = log_normal_window_jets(
                lower, upper, np.column_stack((location, scale)), order=jet_order, mean_form=False
            )
            return normal_predictor_jets(jets, scale, increment, mean_form=mean_form)

        return bounded_share(
            order,
            2,
            response=response,
            bounds=bound.observation.bounds,
            multiplier=bound.multiplier,
            window_jets=window_jets,
        )

    def _location_coordinates(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.parametrisation == "mean":
            return location_of_mean(values[:, 0], values[:, 1])
        return values[:, 0]

    def default_prediction(self, theta: NDArray) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        if self.parametrisation == "mean":
            return readonly(values[:, 0])
        return mean_of_location(values[:, 0], values[:, 1])

    def coefficient_of_variation(self, theta: NDArray) -> NDArray[np.float64]:
        """Return ``sqrt(exp(sigma²) - 1)`` per row in either parametrisation.

        Factor the exponential out of the square root to keep a representable
        CV when its square overflows. Below the normal range of sigma² the
        relative correction to sigma is smaller than unit roundoff.
        """
        scale = self._theta(theta, None)[:, 1]
        with np.errstate(over="ignore", under="ignore"):
            square = scale * scale
            cv = np.exp(0.5 * square) * np.sqrt(-np.expm1(-square))
        return readonly(np.where(square < np.finfo(float).tiny, scale, cv))

    def variance(self, theta: NDArray) -> NDArray[np.float64]:
        """``Var(Y) = E[Y]^2 (exp(sigma^2) - 1)`` per row, in either parametrisation.

        There is no prior-weighted companion: the log-normal is not a
        reproductive family, so this family refuses non-unit prior weights at
        the fit and has no weighted law to report a second moment from.
        """
        values = self._theta(theta, None)
        scale = values[:, 1]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            mean = (
                values[:, 0]
                if self.parametrisation == "mean"
                else mean_of_location(values[:, 0], scale)
            )
            mean_square = mean * mean
            scale_square = scale * scale
            factor = np.expm1(scale_square)
            result = mean_square * factor
        tiny = np.finfo(float).tiny
        unsafe = (
            ~np.isfinite(mean_square)
            | (mean_square < tiny)
            | ~np.isfinite(factor)
            | (scale_square < tiny)
        )
        for index in np.flatnonzero(unsafe):
            if self.parametrisation == "mean" and np.isfinite(factor[index]):
                if scale_square[index] < tiny:
                    # expm1(sigma^2) / sigma^2 differs from one by less than u.
                    factors = (mean[index], mean[index], scale[index], scale[index])
                else:
                    factors = (mean[index], mean[index], factor[index])
                result[index] = _variance_product(factors)
                continue
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                if self.parametrisation == "mean":
                    # An overflowing expm1 has exp(-sigma^2) far below u.
                    log_variance = 2.0 * math.log(mean[index]) + scale_square[index]
                elif np.isfinite(factor[index]):
                    log_factor = (
                        2.0 * math.log(scale[index])
                        if scale_square[index] < tiny
                        else math.log(factor[index])
                    )
                    log_variance = 2.0 * values[index, 0] + scale_square[index] + log_factor
                else:
                    log_variance = 2.0 * (values[index, 0] + scale_square[index])
                result[index] = np.exp(log_variance)
        return readonly(result)

    def log_window_probability(
        self,
        lower: NDArray,
        upper: NDArray,
        theta: NDArray,
        weights: NDArray | None = None,
    ) -> NDArray[np.float64]:
        """``log P(lower < Y <= upper)`` under each row's law, from the tail-safe window kernel."""
        if weights is not None and not np.all(np.asarray(weights, dtype=np.float64) == 1.0):
            raise UnsupportedLikelihoodContractError(
                "LogNormalLS has no prior-weighted row law, so its window probability takes no "
                "non-unit prior weights"
            )
        values = self._theta(theta, None)
        mean_form = self.parametrisation == "mean"

        def window(lo: NDArray, hi: NDArray, rows: NDArray) -> TailChannels:
            return (
                log_normal_window_jets(lo, hi, values[rows], order=0, mean_form=mean_form)[0],
                None,
                None,
            )

        return readonly(log_window_values(lower, upper, len(values), window, support_lower=0.0))

    def cdf(self, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        response = np.broadcast_to(np.asarray(y, dtype=np.float64), (len(values),))
        if not np.all(np.isfinite(response)):
            raise LogNormalDomainError("log-normal y must be a finite non-empty vector")
        out = np.zeros_like(response)
        interior = response > 0.0
        if np.any(interior):
            inside_values = values[interior]
            out[interior] = log_normal_cdf(
                response[interior],
                self._location_coordinates(inside_values),
                inside_values[:, 1],
            )
        return readonly(out)

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        probabilities = np.broadcast_to(np.asarray(p, dtype=np.float64), (len(values),))
        return log_normal_quantile(probabilities, self._location_coordinates(values), values[:, 1])

    def mean_excess(self, v: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """``E[Y - v | Y > v]`` per row in either natural parametrisation."""
        values = self._theta(theta, None)
        amount = finite_amounts(v, len(values))
        location, sigma = self._location_coordinates(values), values[:, 1]
        return on_positive_support(
            amount,
            lambda rows: self.default_prediction(values[rows]),
            lambda rows: log_normal_mean_excess(amount[rows], location[rows], sigma[rows]),
        )

    def log_partial_moment(
        self, lower: NDArray, upper: NDArray, theta: NDArray
    ) -> NDArray[np.float64]:
        """``log E[Y 1(lower < Y <= upper)]`` per row; windows as :meth:`log_window_probability`.

        The law weighted by ``y`` is the log-normal at location ``mu + sigma^2``, so the moment
        is the mean times its window probability.
        """
        values = self._theta(theta, None)
        return readonly(
            log_normal_log_partial_moment(
                lower, upper, values, self.parametrisation == "mean", _location_log_window
            )
        )

    def quantile_from_log_probability(
        self, log_p: NDArray, theta: NDArray, upper: float
    ) -> NDArray[np.float64]:
        """The ``y`` with ``log P(Y <= y) = log_p`` per row, at most ``upper``.

        ``log_p`` may lie below the log of the smallest float64; the normal quantile is read
        from it directly.
        """
        values = self._theta(theta, None)
        return readonly(
            log_normal_quantile_from_log_probability(
                log_probability_rows(log_p, len(values)),
                values,
                quantile_cap(upper),
                self.parametrisation == "mean",
            )
        )

    def log_window_mean_excess(
        self, lower: NDArray, width: NDArray, theta: NDArray
    ) -> NDArray[np.float64]:
        """``log E[Y - lower | lower < Y <= lower + width]`` per row, by quadrature.

        This serves windows too narrow for the partial moment less ``lower`` times the window
        probability, which cancel there. The quadrature's relative tolerance is ``1e-10``.
        """
        values = self._theta(theta, None)
        start, span = window_rows(lower, width, len(values))
        return readonly(
            log_normal_log_window_mean_excess(start, span, values, self.parametrisation == "mean")
        )

    def expected_shortfall(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """``E[Y | Y > q_p]`` per row in either natural parametrisation."""
        values = self._theta(theta, None)
        probabilities = np.broadcast_to(np.asarray(p, dtype=np.float64), (len(values),))
        if self.parametrisation == "mean":
            return log_normal_expected_shortfall_from_mean(
                probabilities, values[:, 0], values[:, 1]
            )
        return log_normal_expected_shortfall(
            probabilities, self._location_coordinates(values), values[:, 1]
        )


_register_likelihood_reuse_contract(
    LogNormalLS,
    LogNormalLikelihoodPlan,
    prepared_array_fields=("exact_response", "parameter_independent_carrier"),
    link_types=(LowerBoundedLogLink,),
)
