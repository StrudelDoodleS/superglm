"""Gaussian location-scale family with a configured standard-deviation floor."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy import special

from superglm._row_arrays import row_blocks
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
from superglm.distributional.families._compiled_rows import CompiledThirdRows, LawRows
from superglm.distributional.families._links import ROW_LINKS
from superglm.distributional.families._predictors import (
    LocationPredictor,
    ScalePredictor,
)
from superglm.distributional.families._response_bounds import (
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
from superglm.distributional.family import (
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
from superglm.distributional.kernels._declared_bounds import (
    normal_predictor_jets,
    normal_window_jets,
)
from superglm.distributional.kernels._mean_excess import finite_amounts, normal_mean_excess
from superglm.distributional.kernels.gaussian import (
    evaluate_gaussian_rows,
    gaussian_expected_information,
    gaussian_predictor_curvature_directional,
    gaussian_predictor_fourth_derivatives,
    initialize_gaussian,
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
from superglm.links import IdentityLink, Link


def _validate_scale_floor(value: float) -> float:
    if isinstance(value, bool):
        raise ValueError("scale_floor must be finite and non-negative")
    try:
        floor = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("scale_floor must be finite and non-negative") from exc
    if not math.isfinite(floor) or floor < 0.0:
        raise ValueError("scale_floor must be finite and non-negative")
    return floor


def _carrier_digest(values: NDArray[np.float64]) -> str:
    return array_digest(b"GaussianLS/carrier/v1\0", values)


_DERIVED_CARRIER = "gaussian-carrier-from-weights/v1"
_CARRIER_BLOCK_ROWS = 8192


def _carrier_block(values: NDArray, semantics: str) -> NDArray[np.float64]:
    if semantics == "prior":
        carrier = np.log(values)
        carrier *= 0.5
        return np.asarray(carrier, dtype=np.float64)
    return np.zeros(len(values), dtype=np.float64)


def _derived_carrier_digest(weights: ResolvedLikelihoodWeights) -> str:
    """Hash the logical eager float64 array without constructing its root."""
    digest = hashlib.sha256(b"GaussianLS/carrier/v1\0")
    digest.update(np.dtype(np.float64).str.encode("ascii"))
    digest.update(repr(weights.values.shape).encode("ascii"))
    for start in range(0, len(weights.values), _CARRIER_BLOCK_ROWS):
        carrier = _carrier_block(
            weights.values[start : start + _CARRIER_BLOCK_ROWS],
            weights.provenance.contract.semantics,
        )
        if not np.all(np.isfinite(carrier)):
            raise UnsupportedLikelihoodContractError("Gaussian likelihood carrier must be finite")
        digest.update(memoryview(carrier).cast("B"))
        del carrier
    return digest.hexdigest()


@dataclass(frozen=True)
class LowerBoundedLogLink:
    """Shifted log link: ``eta = log(value - floor)``."""

    floor: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "floor", _validate_scale_floor(self.floor))

    def link(self, mu: NDArray) -> NDArray:
        values = np.asarray(mu, dtype=np.float64)
        if not np.all(np.isfinite(values)) or np.any(values <= self.floor):
            raise ValueError("link input must be finite and strictly above the configured floor")
        return np.log(values - self.floor)

    def inverse(self, eta: NDArray) -> NDArray:
        with np.errstate(over="ignore", invalid="ignore"):
            return self.floor + np.exp(np.asarray(eta, dtype=np.float64))

    def deriv(self, mu: NDArray) -> NDArray:
        values = np.asarray(mu, dtype=np.float64)
        if not np.all(np.isfinite(values)) or np.any(values <= self.floor):
            raise ValueError(
                "derivative input must be finite and strictly above the configured floor"
            )
        return 1.0 / (values - self.floor)

    def deriv_inverse(self, eta: NDArray) -> NDArray:
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(np.asarray(eta, dtype=np.float64))

    def deriv2_inverse(self, eta: NDArray) -> NDArray:
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(np.asarray(eta, dtype=np.float64))

    def deriv3_inverse(self, eta: NDArray) -> NDArray:
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(np.asarray(eta, dtype=np.float64))

    def deriv4_inverse(self, eta: NDArray) -> NDArray:
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(np.asarray(eta, dtype=np.float64))


ROW_LINKS[LowerBoundedLogLink] = lambda link: ("log", link.floor, np.inf)


def _prior_weight_vector(weights: NDArray, n_observations: int) -> NDArray[np.float64]:
    """Per-row prior weights broadcast to the parameter rows of one call."""
    values = np.broadcast_to(np.asarray(weights, dtype=np.float64), (n_observations,))
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("prior weights must be finite and strictly positive")
    return values


def _row_law(weights: NDArray, semantics: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per row, the square root of the prior weight in the law's precision and the log-likelihood multiplier."""
    if semantics != "prior":
        return np.ones_like(weights), weights
    return np.sqrt(weights), np.ones_like(weights)


def _bounded_predictor_share(
    plan: GaussianLikelihoodPlan, response: NDArray, eta: NDArray, order: int, floor: float
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Bounded rows' packed predictor derivatives of ``order`` (3 or 4); see ``bounded_share``."""
    bounds = plan.observation.bounds
    assert bounds is not None
    root, multiplier = _row_law(plan.weights.values, plan.weights.provenance.contract.semantics)
    predictors = np.asarray(eta, dtype=np.float64)

    def window_jets(lower: NDArray, upper: NDArray, rows: NDArray, jet_order: int):
        with np.errstate(over="ignore", under="ignore"):
            increment = np.exp(predictors[rows, 1])
        scale = floor + increment
        jets = normal_window_jets(
            lower, upper, predictors[rows, 0], scale, root[rows], order=jet_order
        )
        return normal_predictor_jets(jets, scale, increment)

    return bounded_share(
        order,
        2,
        response=response,
        bounds=bounds,
        multiplier=multiplier,
        window_jets=window_jets,
    )


def _normal_expected_shortfall(
    probabilities: NDArray[np.float64],
    location: NDArray[np.float64],
    scale: NDArray[np.float64],
) -> NDArray[np.float64]:
    if (
        np.any(~np.isfinite(probabilities))
        or np.any(probabilities <= 0.0)
        or np.any(probabilities >= 1.0)
    ):
        raise ValueError("expected-shortfall probabilities must lie strictly inside (0, 1)")
    z = special.ndtri(probabilities)
    log_survival = np.log1p(-probabilities)
    standardised = np.exp(-0.5 * z * z - 0.5 * math.log(2.0 * math.pi) - log_survival)
    return readonly(location + scale * standardised)


_CAPABILITIES = FamilyCapabilities(
    max_derivative_order=2,
    expected_information=True,
    cdf=True,
    quantile=True,
    random=False,
    response_mean=True,
    censored_response=True,
)


def _normal_censored_recession(bounds: ResponseBounds) -> NDArray[np.bool_]:
    """Location and scale recession flags of a normal law's censored rows.

    A row right-censored above a lower truncation bound with no upper one, or
    left-censored below an upper bound with no lower one, nears its supremum
    of one as the scale grows, whatever the location.
    """
    open_below = ~np.isfinite(bounds.lower)
    open_above = ~np.isfinite(bounds.upper)
    scale = ((bounds.side > 0) & ~open_below & open_above) | (
        (bounds.side < 0) & open_below & ~open_above
    )
    return np.column_stack((bounds.side != 0, scale))


GaussianRowLaw = Literal[
    "normal-variance-sigma2-over-w/v1",
    "normal-literal-replication/v1",
    "normal-case-weighted/v1",
]
GaussianInvariant = Literal[
    "conditional-location",
    "literal-row-replication",
    "case-weighted-unit-law",
]


@dataclass(frozen=True)
class GaussianLikelihoodPlan:
    """One bound Gaussian likelihood law and its positional weight carrier."""

    legacy_identifier_tag: ClassVar[str] = "GaussianLS/v1"

    weights: ResolvedLikelihoodWeights
    row_law: GaussianRowLaw
    invariant: GaussianInvariant
    family_config: tuple[str, float]
    observation: ObservationContract
    parameter_independent_carrier: NDArray[np.float64] | None = field(init=False, repr=False)
    carrier_digest: str = field(init=False, repr=False)
    carrier_preparation: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._validate_static_contract()
        carrier = (
            0.5 * np.log(self.weights.values)
            if self.weights.provenance.contract.semantics == "prior"
            else np.zeros(len(self.weights.values), dtype=np.float64)
        )
        self._set_prepared_carrier(censored_carrier(carrier, self.observation.bounds))

    @classmethod
    def _chunked(
        cls,
        *,
        weights: ResolvedLikelihoodWeights,
        row_law: GaussianRowLaw,
        invariant: GaussianInvariant,
        family_config: tuple[str, float],
        observation: ObservationContract,
    ) -> GaussianLikelihoodPlan:
        # Do not call the eager constructor and discard an N-row allocation.
        plan = object.__new__(cls)
        for name, value in (
            ("weights", weights),
            ("row_law", row_law),
            ("invariant", invariant),
            ("family_config", family_config),
            ("observation", observation),
        ):
            object.__setattr__(plan, name, value)
        plan._validate_static_contract()
        if not observation.is_complete:
            raise UnsupportedLikelihoodContractError(
                "censored or truncated Gaussian rows are bound eagerly, not chunk-prepared"
            )
        object.__setattr__(plan, "parameter_independent_carrier", None)
        object.__setattr__(plan, "carrier_preparation", _DERIVED_CARRIER)
        object.__setattr__(plan, "carrier_digest", _derived_carrier_digest(weights))
        return plan

    def _validate_static_contract(self) -> None:
        if not isinstance(self.weights, ResolvedLikelihoodWeights):
            raise UnsupportedLikelihoodContractError(
                "Gaussian likelihood plan requires resolved likelihood weights"
            )
        semantics = self.weights.provenance.contract.semantics
        expected = (
            ("normal-variance-sigma2-over-w/v1", "conditional-location")
            if semantics == "prior"
            else (
                ("normal-literal-replication/v1", "literal-row-replication")
                if semantics == "frequency"
                else ("normal-case-weighted/v1", "case-weighted-unit-law")
            )
        )
        if (self.row_law, self.invariant) != expected:
            raise UnsupportedLikelihoodContractError(
                "Gaussian likelihood plan disagrees with its resolved weight contract"
            )
        if (
            not isinstance(self.family_config, tuple)
            or len(self.family_config) != 2
            or self.family_config[0] != "GaussianLS/v1"
            or isinstance(self.family_config[1], bool)
            or not isinstance(self.family_config[1], int | float)
            or not math.isfinite(self.family_config[1])
            or self.family_config[1] < 0.0
        ):
            raise UnsupportedLikelihoodContractError(
                "Gaussian likelihood plan has an invalid family configuration"
            )
        if self.observation != COMPLETE_OBSERVATION and (
            not isinstance(self.observation, ObservationContract)
            or self.observation.bounds is None
            or self.observation.bounds.n_rows != len(self.weights.values)
        ):
            raise UnsupportedLikelihoodContractError(
                "Gaussian likelihood plan has an unsupported observation contract"
            )

    def _set_prepared_carrier(self, values: NDArray) -> None:
        carrier = immutable(values)
        semantics = self.weights.provenance.contract.semantics
        if carrier.shape != self.weights.values.shape or not np.all(np.isfinite(carrier)):
            raise UnsupportedLikelihoodContractError(
                "Gaussian likelihood carrier must be finite and match resolved weights"
            )
        if semantics != "prior" and np.any(carrier != 0.0):
            raise UnsupportedLikelihoodContractError(
                f"{semantics} Gaussian likelihood plans require a zero carrier"
            )
        object.__setattr__(self, "parameter_independent_carrier", carrier)
        object.__setattr__(self, "carrier_digest", _carrier_digest(carrier))
        object.__setattr__(self, "carrier_preparation", "stored")

    @property
    def plan_identifier(self) -> str:
        payload = "\0".join(
            (
                "GaussianLS/v2",
                self.row_law,
                self.invariant,
                self.family_config[0],
                repr(self.family_config[1]),
                self.observation.kind,
                str(self.observation.schema_version),
                self.weights.digest,
                *(() if self.observation.bounds is None else (self.observation.bounds.digest,)),
            )
        ).encode("utf-8")
        return f"GaussianLS/v2:{hashlib.sha256(payload).hexdigest()}"

    def carrier_rounding(self) -> CarrierRounding:
        """The carrier ``0.5 log w`` of prior weights varies by platform."""
        carrier = self.parameter_independent_carrier
        if carrier is None:
            semantics = self.weights.provenance.contract.semantics
            values = self.weights.values
            carrier = np.concatenate(
                [
                    _carrier_block(values[start : start + _CARRIER_BLOCK_ROWS], semantics)
                    for start in range(0, len(values), _CARRIER_BLOCK_ROWS)
                ]
            )
        return CarrierRounding(carrier, carrier_rounding_scale(carrier), LOG_ERROR_UNITS)

    def take(self, indices: NDArray[np.integer]) -> GaussianLikelihoodPlan:
        return GaussianLikelihoodPlan(
            weights=self.weights.take(indices),
            row_law=self.row_law,
            invariant=self.invariant,
            family_config=self.family_config,
            observation=self.observation.take(indices),
        )


def _validated_plan(
    plan: FamilyLikelihoodPlan, n_observations: int, scale_floor: float
) -> GaussianLikelihoodPlan:
    gaussian_plan = typed_plan(
        plan, GaussianLikelihoodPlan, n_observations, family_name="GaussianLS"
    )
    if gaussian_plan.family_config != ("GaussianLS/v1", scale_floor):
        raise UnsupportedLikelihoodContractError("Gaussian family configuration mismatch")
    return gaussian_plan


def _validated_response(y: NDArray, observation=None, weights=None) -> NDArray[np.float64]:
    bounds = getattr(observation, "bounds", None)
    if bounds is not None:
        return validated_observation_response(
            y,
            censored=bounds.side != 0,
            exact_validator=_validated_response,
            input_positions=getattr(weights, "input_positions", None),
        )
    return validated_float_response(y, message="y must be a non-empty finite vector")


@dataclass(frozen=True)
class GaussianLS(CompiledThirdRows, LocationPredictor, ScalePredictor):
    """Gaussian responses with separate mean and standard-deviation predictors.

    Declare ``family.location(...)`` for the conditional mean and
    ``family.scale(...)`` for the standard deviation. Location uses an
    identity link. Scale uses ``log(scale - scale_floor)``. Results use the
    column names ``location`` and ``scale`` in that order.

    Parameters
    ----------
    scale_floor : float, default=0.01
        Nonnegative lower bound on the standard deviation, in response units.
        Fitted scale values stay strictly above this bound.

    See Also
    --------
    SuperLSS : Construct and fit a model with these predictors.
    """

    # Its curvature directions take stacked (m, n, K) directions on one state evaluation.
    stacked_curvature_directions: ClassVar[bool] = True
    # The response is any finite number.
    response_support: ClassVar[ParameterSupport] = ParameterSupport()

    scale_floor: float = 0.01

    def __post_init__(self) -> None:
        object.__setattr__(self, "scale_floor", _validate_scale_floor(self.scale_floor))

    @property
    def parameters(self) -> tuple[ParameterSpec, ...]:
        return (
            ParameterSpec(
                name="location",
                default_link=IdentityLink(),
                role="location",
                support=ParameterSupport(),
                curvature="fisher",
                label="Location",
                description="Location: the mean of the response.",
            ),
            ParameterSpec(
                name="scale",
                default_link=LowerBoundedLogLink(self.scale_floor),
                role="scale",
                support=ParameterSupport(lower=self.scale_floor),
                curvature="fisher",
                label="Standard deviation",
                description="Standard deviation (σ): how widely the response spreads.",
                quantity="σ",
                raising="widens",
            ),
        )

    mean_parameter: ClassVar[str] = "location"

    @property
    def default_prediction_name(self) -> str:
        return "conditional_mean"

    @property
    def capabilities(self) -> FamilyCapabilities:
        return _CAPABILITIES

    # The scale's flags are not monotone in the scale; see censored_recession.
    censored_recession_link_sensitive = ("scale",)

    def censored_recession(self, bounds: ResponseBounds) -> NDArray[np.bool_]:
        """Every censored row escapes along the location; a row truncated only on the
        far side of its limit also escapes along the scale.

        The normal density is log-concave, so its location family has a
        monotone likelihood ratio: ``P(Y > c)`` rises and ``P(Y <= c)`` falls
        with the location within any truncation window.  A row right-censored
        at ``c`` above a lower truncation bound ``a`` with no upper bound has
        ``P(Y > c | Y > a) < 1`` at every finite scale, tending to one as the
        scale grows whatever the location, so a level of such rows has no
        finite scale (mirrored for a left-censored row with only an upper
        bound).  Elsewhere the scale is not decided before the fit: an
        untruncated level right-censored at ``c_i`` has a finite estimate only
        when ``sum (mu_i - c_i) > 0`` while some ``mu_i < c_i`` (mirrored for
        left-censored rows), and with both truncation bounds the probability
        tends to ``(b - c)/(b - a)`` as the scale grows but to one as it
        shrinks with the location above ``c``, so the location decides.
        """
        return _normal_censored_recession(bounds)

    def to_config(self) -> dict[str, Any]:
        """Return JSON-safe complete family configuration."""
        return {"type": type(self).__name__, "scale_floor": self.scale_floor}

    def bind_likelihood(
        self,
        y: NDArray,
        weights: ResolvedLikelihoodWeights,
        observation: ObservationContract,
    ) -> GaussianLikelihoodPlan:
        return self._bind_likelihood(y, weights, observation, chunked=False)

    def bind_chunked_likelihood(
        self,
        y: NDArray,
        weights: ResolvedLikelihoodWeights,
        observation: ObservationContract,
    ) -> GaussianLikelihoodPlan:
        if type(self) is not GaussianLS or observation != COMPLETE_OBSERVATION:
            return self.bind_likelihood(y, weights, observation)
        return self._bind_likelihood(y, weights, observation, chunked=True)

    def _bind_likelihood(
        self,
        y: NDArray,
        weights: ResolvedLikelihoodWeights,
        observation: ObservationContract,
        *,
        chunked: bool,
    ) -> GaussianLikelihoodPlan:
        response = _validated_response(y, observation, weights)
        observation = bind_observation(
            observation, response, weights, support_lower=-np.inf, family_name="GaussianLS"
        )
        if not isinstance(weights, ResolvedLikelihoodWeights):
            raise UnsupportedLikelihoodContractError(
                "GaussianLS requires resolved likelihood weights"
            )
        if len(weights.values) != len(response):
            raise UnsupportedLikelihoodContractError(
                "Gaussian response rows do not match resolved likelihood-weight rows"
            )
        factory = GaussianLikelihoodPlan._chunked if chunked else GaussianLikelihoodPlan
        if weights.provenance.contract.semantics == "prior":
            return factory(
                weights=weights,
                row_law="normal-variance-sigma2-over-w/v1",
                invariant="conditional-location",
                family_config=("GaussianLS/v1", self.scale_floor),
                observation=observation,
            )
        if weights.provenance.contract.semantics == "frequency":
            return factory(
                weights=weights,
                row_law="normal-literal-replication/v1",
                invariant="literal-row-replication",
                family_config=("GaussianLS/v1", self.scale_floor),
                observation=observation,
            )
        if weights.provenance.contract.semantics == "case":
            return factory(
                weights=weights,
                row_law="normal-case-weighted/v1",
                invariant="case-weighted-unit-law",
                family_config=("GaussianLS/v1", self.scale_floor),
                observation=observation,
            )
        raise UnsupportedLikelihoodContractError(
            "GaussianLS does not support the resolved likelihood-weight contract"
        )

    def initialize(self, y: NDArray, plan: FamilyLikelihoodPlan) -> InitialParameterState:
        response = _validated_response(
            y, getattr(plan, "observation", None), getattr(plan, "weights", None)
        )
        gaussian_plan = _validated_plan(plan, len(response), self.scale_floor)
        theta = initialize_gaussian(
            response,
            gaussian_plan.weights.values,
            gaussian_plan.weights.provenance.contract.semantics,
            self.scale_floor,
        )
        return InitialParameterState(theta=theta)

    def _law_rows(self, y: NDArray[np.float64], plan: FamilyLikelihoodPlan) -> LawRows:
        gaussian_plan = _validated_plan(plan, len(y), self.scale_floor)
        weights = gaussian_plan.weights.values
        semantics = gaussian_plan.weights.provenance.contract.semantics
        root, multiplier = _row_law(weights, semantics)
        carrier = 0.0  # ``_carrier_block``'s total
        if semantics == "prior":
            for rows in row_blocks(len(weights)):
                carrier += 0.5 * float(np.sum(np.log(weights[rows])))
        constant = -multiplier * (0.5 * np.log(2.0 * np.pi))  # the kernel leaves it out
        return LawRows("normal", y, carrier, (root,), multiplier, constant)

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
        parameters = _validated_parameter_matrix(
            theta,
            n_observations=len(response),
            parameters=self.parameters,
            family_name="GaussianLS",
        )
        gaussian_plan = _validated_plan(plan, len(response), self.scale_floor)
        if gaussian_plan.parameter_independent_carrier is None:
            raise UnsupportedLikelihoodContractError(
                "chunk-prepared Gaussian roots must be evaluated through owned row children"
            )
        weights = gaussian_plan.weights.values
        semantics = gaussian_plan.weights.provenance.contract.semantics
        evaluated = evaluate_gaussian_rows(
            response,
            parameters[:, 0],
            parameters[:, 1],
            weights,
            semantics,
            derivative_order=order,
        )
        optimizing, score, hessian, valid = (
            evaluated.optimizing_log_likelihood,
            evaluated.score,
            evaluated.hessian_packed,
            evaluated.valid,
        )
        bounds = gaussian_plan.observation.bounds
        if bounds is not None:
            root, multiplier = _row_law(weights, semantics)

            def window(lower: NDArray, upper: NDArray, selected: NDArray) -> TailChannels:
                jets = normal_window_jets(
                    lower,
                    upper,
                    parameters[selected, 0],
                    parameters[selected, 1],
                    root[selected],
                    order=order,
                )
                return jets[0], *(jets[k] if order >= k else None for k in (1, 2))

            optimizing, score, hessian, valid = bounded_channels(
                optimizing,
                score,
                hessian,
                valid,
                response=response,
                bounds=bounds,
                multiplier=multiplier,
                window=window,
                derivative_order=order,
            )
        return NaturalLikelihoodEvaluation(
            optimizing_log_likelihood=optimizing,
            parameter_independent_carrier=gaussian_plan.parameter_independent_carrier,
            score=score,
            hessian_packed=hessian,
            valid=valid,
        )

    def expected_information_natural(
        self,
        theta: NDArray,
        plan: FamilyLikelihoodPlan,
    ) -> NDArray[np.float64]:
        parameters = _validated_parameter_matrix(
            theta,
            n_observations=None,
            parameters=self.parameters,
            family_name="GaussianLS",
        )
        gaussian_plan = _validated_plan(plan, len(parameters), self.scale_floor)
        refuse_bounded(gaussian_plan.observation, "GaussianLS expected information")
        return gaussian_expected_information(
            parameters[:, 1],
            gaussian_plan.weights.values,
            gaussian_plan.weights.provenance.contract.semantics,
        )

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
        link_tuple = tuple(links)
        if (
            len(link_tuple) != 2
            or type(link_tuple[0]) is not IdentityLink
            or type(link_tuple[1]) is not LowerBoundedLogLink
            or link_tuple[1].floor != self.scale_floor
        ):
            raise UnsupportedLikelihoodContractError(
                "Gaussian endpoint curvature derivatives require the built-in identity and "
                "configured lower-bounded log links"
            )
        gaussian_plan = _validated_plan(plan, len(response), self.scale_floor)
        complete = gaussian_predictor_curvature_directional(
            response,
            eta,
            eta_direction,
            gaussian_plan.weights.values,
            gaussian_plan.weights.provenance.contract.semantics,
            scale_floor=self.scale_floor,
        )
        if gaussian_plan.observation.bounds is None:
            return complete
        third, kept = _bounded_predictor_share(gaussian_plan, response, eta, 3, self.scale_floor)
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
        self._require_builtin_links(links)
        gaussian_plan = _validated_plan(plan, len(response), self.scale_floor)
        single = np.ndim(direction_a) == 2
        predictors, first, second = second_direction_arrays(
            response, eta, direction_a, direction_b, 2
        )
        fourth = gaussian_predictor_fourth_derivatives(
            response,
            predictors,
            gaussian_plan.weights.values,
            gaussian_plan.weights.provenance.contract.semantics,
            scale_floor=self.scale_floor,
        )
        if gaussian_plan.observation.bounds is not None:
            share, kept = _bounded_predictor_share(
                gaussian_plan, response, predictors, 4, self.scale_floor
            )
            fourth = np.where(kept[:, None], fourth, 0.0) + share
        result = contract_second_direction(fourth, first, second)
        return readonly(result[0] if single else result)

    def _require_builtin_links(self, links: Sequence[Link]) -> None:
        link_tuple = tuple(links)
        if (
            len(link_tuple) != 2
            or type(link_tuple[0]) is not IdentityLink
            or type(link_tuple[1]) is not LowerBoundedLogLink
            or link_tuple[1].floor != self.scale_floor
        ):
            raise UnsupportedLikelihoodContractError(
                "Gaussian endpoint curvature derivatives require the built-in identity and "
                "configured lower-bounded log links"
            )

    def default_prediction(self, theta: NDArray) -> NDArray[np.float64]:
        parameters = _validated_parameter_matrix(
            theta,
            n_observations=None,
            parameters=self.parameters,
            family_name="GaussianLS",
        )
        return readonly(parameters[:, 0])

    def log_window_probability(
        self,
        lower: NDArray,
        upper: NDArray,
        theta: NDArray,
        weights: NDArray | None = None,
    ) -> NDArray[np.float64]:
        """``log P(lower < Y <= upper)`` under each row's law, from the tail-safe window kernel."""
        values = _validated_parameter_matrix(
            theta, n_observations=None, parameters=self.parameters, family_name="GaussianLS"
        )
        law = (
            np.ones(len(values)) if weights is None else _prior_weight_vector(weights, len(values))
        )

        def window(lo: NDArray, hi: NDArray, rows: NDArray) -> TailChannels:
            jets = normal_window_jets(
                lo, hi, values[rows, 0], values[rows, 1], np.sqrt(law[rows]), order=0
            )
            return jets[0], None, None

        return readonly(log_window_values(lower, upper, len(values), window, support_lower=-np.inf))

    def cdf(self, y: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """``P(Y <= y)`` per row from ``(location, scale)``."""
        values = _validated_parameter_matrix(
            theta, n_observations=None, parameters=self.parameters, family_name="GaussianLS"
        )
        response = np.broadcast_to(np.asarray(y, dtype=np.float64), (len(values),))
        return readonly(special.ndtr((response - values[:, 0]) / values[:, 1]))

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """The ``p``-quantile per row from ``(location, scale)``, ``p`` inside ``(0, 1)``."""
        values = _validated_parameter_matrix(
            theta, n_observations=None, parameters=self.parameters, family_name="GaussianLS"
        )
        probabilities = np.broadcast_to(np.asarray(p, dtype=np.float64), (len(values),))
        if (
            np.any(~np.isfinite(probabilities))
            or np.any(probabilities <= 0.0)
            or np.any(probabilities >= 1.0)
        ):
            raise ValueError("quantile probabilities must lie strictly inside (0, 1)")
        return readonly(values[:, 0] + values[:, 1] * special.ndtri(probabilities))

    def expected_shortfall(self, p: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """``E[Y | Y > q_p]`` for the unit-weight Gaussian row law."""
        values = _validated_parameter_matrix(
            theta, n_observations=None, parameters=self.parameters, family_name="GaussianLS"
        )
        probabilities = np.broadcast_to(np.asarray(p, dtype=np.float64), (len(values),))
        return _normal_expected_shortfall(probabilities, values[:, 0], values[:, 1])

    def mean_excess(self, v: NDArray, theta: NDArray) -> NDArray[np.float64]:
        """``E[Y - v | Y > v] = sigma (phi(z)/Q(z) - z)`` per row, ``z = (v - mu)/sigma``."""
        values = _validated_parameter_matrix(
            theta, n_observations=None, parameters=self.parameters, family_name="GaussianLS"
        )
        amount = finite_amounts(v, len(values))
        return readonly(normal_mean_excess(amount, values[:, 0], values[:, 1]))

    def variance(self, theta: NDArray) -> NDArray[np.float64]:
        """``Var(Y) = sigma^2`` per row at unit prior weight."""
        values = _validated_parameter_matrix(
            theta, n_observations=None, parameters=self.parameters, family_name="GaussianLS"
        )
        return readonly(values[:, 1] * values[:, 1])

    def variance_prior_weighted(self, theta: NDArray, weights: NDArray) -> NDArray[np.float64]:
        """``Var(Y) = sigma^2 / w`` per row: the prior weight scales the variance."""
        values = _validated_parameter_matrix(
            theta, n_observations=None, parameters=self.parameters, family_name="GaussianLS"
        )
        law = _prior_weight_vector(weights, len(values))
        scale = values[:, 1]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            square = scale * scale
            result = square / law
        unsafe = ~np.isfinite(square) | (square < np.finfo(float).tiny)
        for index in np.flatnonzero(unsafe):
            result[index] = _variance_product((scale[index], scale[index]), (law[index],))
        return readonly(result)

    def cdf_prior_weighted(
        self, y: NDArray, theta: NDArray, weights: NDArray
    ) -> NDArray[np.float64]:
        """``P(Y <= y)`` per row when a prior weight scales the variance to ``sigma^2 / w``."""
        values = _validated_parameter_matrix(
            theta, n_observations=None, parameters=self.parameters, family_name="GaussianLS"
        )
        scale = values[:, 1] / np.sqrt(_prior_weight_vector(weights, len(values)))
        response = np.broadcast_to(np.asarray(y, dtype=np.float64), (len(values),))
        return readonly(special.ndtr((response - values[:, 0]) / scale))

    def quantile_prior_weighted(
        self, p: NDArray, theta: NDArray, weights: NDArray
    ) -> NDArray[np.float64]:
        """The prior-weighted ``p``-quantile per row, ``p`` inside ``(0, 1)``."""
        values = _validated_parameter_matrix(
            theta, n_observations=None, parameters=self.parameters, family_name="GaussianLS"
        )
        scale = values[:, 1] / np.sqrt(_prior_weight_vector(weights, len(values)))
        probabilities = np.broadcast_to(np.asarray(p, dtype=np.float64), (len(values),))
        if (
            np.any(~np.isfinite(probabilities))
            or np.any(probabilities <= 0.0)
            or np.any(probabilities >= 1.0)
        ):
            raise ValueError("quantile probabilities must lie strictly inside (0, 1)")
        return readonly(values[:, 0] + scale * special.ndtri(probabilities))

    def expected_shortfall_prior_weighted(
        self, p: NDArray, theta: NDArray, weights: NDArray
    ) -> NDArray[np.float64]:
        """``E[Y | Y > q_p]`` when the prior weight scales variance by ``1 / w``."""
        values = _validated_parameter_matrix(
            theta, n_observations=None, parameters=self.parameters, family_name="GaussianLS"
        )
        scale = values[:, 1] / np.sqrt(_prior_weight_vector(weights, len(values)))
        probabilities = np.broadcast_to(np.asarray(p, dtype=np.float64), (len(values),))
        return _normal_expected_shortfall(probabilities, values[:, 0], scale)


_register_likelihood_reuse_contract(
    GaussianLS,
    GaussianLikelihoodPlan,
    prepared_array_fields=("parameter_independent_carrier",),
    link_types=(LowerBoundedLogLink,),
    derived_prepared_fields=(
        ("parameter_independent_carrier", "carrier_preparation", _DERIVED_CARRIER),
    ),
)
