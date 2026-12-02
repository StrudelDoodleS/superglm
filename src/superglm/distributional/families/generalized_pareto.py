"""Generalized Pareto family for threshold excesses, scale-parametrised.

The response is the excess ``y >= 0`` over a threshold the caller chooses; the
threshold is not a family argument.  The documented recipe is a body model below
``u``, ``P(Y > u)`` from a binary fit, and this family on ``y - u`` above.
"""

from __future__ import annotations

import hashlib
import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from superglm._warn import quiet_warnings
from superglm.distributional.families._base import (
    array_digest,
    immutable,
    natural_curvature_direction,
    natural_curvature_second_direction,
    natural_third_from_direction,
    readonly,
    typed_plan,
    validated_float_response,
    validated_observation_response,
)
from superglm.distributional.families._links import BoundedLogitLink
from superglm.distributional.families._predictors import (
    ScalePredictor,
    ShapePredictor,
)
from superglm.distributional.families._response_bounds import (
    ResponseBounds,
    TailChannels,
    bind_observation,
    bounded_channels,
    bounded_higher_derivatives,
    bounded_share,
    contract_third,
    log_window_values,
    refuse_bounded,
)
from superglm.distributional.family import (
    COMPLETE_OBSERVATION,
    FamilyCapabilities,
    InitialParameterState,
    NaturalLikelihoodEvaluation,
    ObservationContract,
    ParameterSpec,
    ParameterSupport,
    _register_likelihood_reuse_contract,
    _validated_derivative_order,
    _validated_parameter_matrix,
)
from superglm.distributional.kernels._declared_bounds import gpd_window_jets
from superglm.distributional.kernels._mean_excess import (
    finite_amounts,
    generalized_pareto_mean_excess,
    on_positive_support,
)
from superglm.distributional.kernels.generalized_pareto import (
    GeneralizedParetoDomainError as GeneralizedParetoDomainError,
)
from superglm.distributional.kernels.generalized_pareto import (
    GeneralizedParetoInitializationWarning,
    GeneralizedParetoRangeError,
    expected_information,
    generalized_pareto_cdf,
    generalized_pareto_expected_shortfall,
    generalized_pareto_mean,
    generalized_pareto_quantile,
    initialize_generalized_pareto,
    scale_fourth,
    scale_hessian_direction,
    scale_rows,
)
from superglm.distributional.weights import (
    ResolvedLikelihoodWeights,
    UnsupportedLikelihoodContractError,
)
from superglm.links import LogLink

GeneralizedParetoRowLaw = Literal[
    "unit-prior-explicitly-equals-frequency/v1",
    "gpd-excess-literal-replication/v1",
]
_CAPABILITIES = FamilyCapabilities(
    max_derivative_order=2,
    expected_information=True,
    cdf=True,
    quantile=True,
    random=False,
    response_mean=True,
    censored_response=True,
)


def _validated_wall(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite real number")
    wall = float(value)
    if not math.isfinite(wall):
        raise ValueError(f"{name} must be a finite real number")
    return wall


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
        message="y must be a non-empty finite non-negative vector of threshold excesses",
        lower=0.0,
        lower_inclusive=True,
    )


@dataclass(frozen=True)
class GeneralizedParetoLikelihoodPlan:
    """One exact-response generalized Pareto law and immutable carriers."""

    weights: ResolvedLikelihoodWeights
    row_law: GeneralizedParetoRowLaw
    family_config: tuple[str, str, str]
    observation: ObservationContract
    exact_response: NDArray[np.float64]
    response_digest: str
    parameter_independent_carrier: NDArray[np.float64]
    carrier_digest: str

    @classmethod
    def _from_prepared(
        cls, *, weights, row_law, family_config, observation, exact_response, carrier
    ):
        response = immutable(exact_response)
        immutable_carrier = immutable(carrier)
        return cls(
            weights=weights,
            row_law=row_law,
            family_config=family_config,
            observation=observation,
            exact_response=response,
            response_digest=array_digest(b"GeneralizedParetoLSS/response/v1\0", response),
            parameter_independent_carrier=immutable_carrier,
            carrier_digest=array_digest(b"GeneralizedParetoLSS/carrier/v1\0", immutable_carrier),
        )

    @property
    def plan_identifier(self) -> str:
        payload = "\0".join(
            (
                "GeneralizedParetoLSS/v1",
                self.row_law,
                *self.family_config,
                self.observation.kind,
                str(self.observation.schema_version),
                self.weights.digest,
                self.response_digest,
                self.carrier_digest,
                *(() if self.observation.bounds is None else (self.observation.bounds.digest,)),
            )
        ).encode("utf-8")
        return f"GeneralizedParetoLSS/v1:{hashlib.sha256(payload).hexdigest()}"

    def take(self, indices: NDArray[np.integer]) -> GeneralizedParetoLikelihoodPlan:
        return GeneralizedParetoLikelihoodPlan._from_prepared(
            weights=self.weights.take(indices),
            row_law=self.row_law,
            family_config=self.family_config,
            observation=self.observation.take(indices),
            exact_response=self.exact_response[indices],
            carrier=self.parameter_independent_carrier[indices],
        )

    @property
    def multiplier(self) -> NDArray[np.float64]:
        """The replication mass per row: the weights under frequency, ones under unit prior."""
        if self.row_law == "gpd-excess-literal-replication/v1":
            return self.weights.values
        return np.ones_like(self.weights.values)


def _window_jets(theta: NDArray):
    """``window_jets(lower, upper, rows, order)`` at ``theta``'s rows, in ``(scale, shape)``."""

    def window_jets(lower: NDArray, upper: NDArray, rows: NDArray, order: int):
        return gpd_window_jets(lower, upper, theta[rows, 0], theta[rows, 1], order=order)

    return window_jets


@dataclass(frozen=True)
class GeneralizedParetoLSS(ScalePredictor, ShapePredictor):
    """Threshold excesses with generalized Pareto scale and shape predictors.

    Choose the threshold before fitting and supply the nonnegative excesses
    as the response. Declare ``family.scale(...)`` and ``family.shape(...)``.
    Scale uses a log link; shape uses a bounded logit link. Results use
    ``scale`` and ``shape`` in that order.

    Parameters
    ----------
    shape_lower : float, default=0.0
        Nonnegative lower bound on the tail-shape parameter xi.
    shape_upper : float, default=1.0
        Upper bound on xi. Must exceed ``shape_lower`` and be at most one.
        Fitted shape stays strictly between the two bounds.

    Notes
    -----
    The current shape domain gives every row nonnegative, unbounded support
    and a finite mean. Negative shapes require response-dependent support
    and are not supported. ``predict`` returns the mean excess,
    ``scale / (1 - shape)``. A fit whose shape reaches ``shape_lower`` or
    ``shape_upper`` records a warning in ``result_.warnings``. The threshold
    is not a fitted parameter.
    """

    # Its curvature directions take stacked (m, n, K) directions on one state evaluation.
    stacked_curvature_directions: ClassVar[bool] = True
    # The response (an excess over the threshold) is zero or more.
    response_support: ClassVar[ParameterSupport] = ParameterSupport(lower=0.0, lower_inclusive=True)

    shape_lower: float = 0.0
    shape_upper: float = 1.0

    def __post_init__(self) -> None:
        lower = _validated_wall(self.shape_lower, name="shape_lower")
        upper = _validated_wall(self.shape_upper, name="shape_upper")
        if lower < 0.0:
            raise ValueError(
                "shape_lower must be non-negative in this release: a negative generalized Pareto "
                "shape makes the support depend on the fitted parameters, which needs the "
                "response-dependent support validation this family does not implement"
            )
        if not lower < upper:
            raise ValueError("shape walls must satisfy shape_lower < shape_upper")
        if upper > 1.0:
            raise ValueError(
                "shape_upper must not exceed one: the generalized Pareto mean, which is the "
                "default prediction, is infinite at shape one and above"
            )
        object.__setattr__(self, "shape_lower", lower)
        object.__setattr__(self, "shape_upper", upper)

    @property
    def parameters(self) -> tuple[ParameterSpec, ...]:
        return (
            ParameterSpec(
                "scale",
                LogLink(),
                "scale",
                ParameterSupport(lower=0.0),
                "observed",
                label="Scale",
                description="Scale: how far the excesses over the threshold reach.",
            ),
            ParameterSpec(
                "shape",
                BoundedLogitLink(self.shape_lower, self.shape_upper),
                "shape",
                ParameterSupport(lower=self.shape_lower, upper=self.shape_upper),
                "observed",
                label="Tail index",
                description="Tail index (ξ): the larger it is, the heavier the tail.",
                raising="widens",
            ),
        )

    @property
    def default_prediction_name(self) -> str:
        return "conditional_mean"

    @property
    def capabilities(self) -> FamilyCapabilities:
        return _CAPABILITIES

    def censored_recession(self, bounds: ResponseBounds) -> NDArray[np.bool_]:
        """Every censored row escapes along the scale; one with no upper
        truncation also escapes along the shape.

        At a fixed shape ``d^2 log f/(dy dpsi) = (1 + xi)/(psi + xi y)^2 > 0``, a
        monotone likelihood ratio in ``psi``, so within any truncation window
        ``P(Y > c)`` rises and ``P(Y <= c)`` falls strictly with ``psi``.
        ``log S(c) = -log1p(xi c/psi)/xi`` rises with ``xi`` (``t^2 D(z) > 0``),
        and so does ``S(c)/S(a)`` above a lower truncation bound ``a``: its
        ``xi`` derivative is ``(L - (u - v))/xi^2 >= 0`` with ``u, v`` the
        ``xi y/(psi + xi y)`` of ``c, a`` and ``L = log((1 - v)/(1 - u))``.  The
        shape walks to its wall.  An upper truncation bound ``b`` breaks this
        for the shape: ``(S(c) - S(b))/(1 - S(b))`` can peak at an interior shape.
        """
        censored = bounds.side != 0
        return np.column_stack((censored, censored & ~np.isfinite(bounds.upper)))

    def to_config(self) -> dict[str, Any]:
        return {
            "type": "GeneralizedParetoLSS",
            "shape_lower": self.shape_lower,
            "shape_upper": self.shape_upper,
        }

    @property
    def _family_config(self) -> tuple[str, str, str]:
        return (
            "GeneralizedParetoLSS/v1",
            f"shape_lower={self.shape_lower!r}",
            f"shape_upper={self.shape_upper!r}",
        )

    def bind_likelihood(self, y, weights, observation) -> GeneralizedParetoLikelihoodPlan:
        response = _validated_response(y, observation, weights)
        observation = bind_observation(
            observation, response, weights, support_lower=0.0, family_name="GeneralizedParetoLSS"
        )
        if not isinstance(weights, ResolvedLikelihoodWeights):
            raise UnsupportedLikelihoodContractError(
                "GeneralizedParetoLSS requires resolved likelihood weights"
            )
        if len(weights.values) != len(response):
            raise UnsupportedLikelihoodContractError(
                "generalized Pareto response rows do not match resolved likelihood-weight rows"
            )
        semantics = weights.provenance.contract.semantics
        if semantics == "prior":
            if not weights.provenance.all_unit:
                raise UnsupportedLikelihoodContractError(
                    "GeneralizedParetoLSS is not a reproductive family, so non-unit prior weights "
                    "have no likelihood law; fit claim-level excess rows, carry exposure through "
                    "offsets, or use weight_semantics='frequency' for integer replication"
                )
            row_law: GeneralizedParetoRowLaw = "unit-prior-explicitly-equals-frequency/v1"
        elif semantics == "frequency":
            row_law = "gpd-excess-literal-replication/v1"
        else:  # pragma: no cover - resolved certification owns this branch
            raise UnsupportedLikelihoodContractError(
                "GeneralizedParetoLSS does not support the resolved likelihood-weight contract"
            )
        # the optimising log likelihood is the whole log density: no parameter-free carrier term
        carrier = np.zeros(len(response), dtype=np.float64)
        return GeneralizedParetoLikelihoodPlan._from_prepared(
            weights=weights,
            row_law=row_law,
            family_config=self._family_config,
            observation=observation,
            exact_response=response,
            carrier=carrier,
        )

    def _plan(self, plan, n_observations: int) -> GeneralizedParetoLikelihoodPlan:
        candidate = typed_plan(
            plan,
            GeneralizedParetoLikelihoodPlan,
            n_observations,
            family_name="GeneralizedParetoLSS",
        )
        if candidate.family_config != self._family_config:
            raise UnsupportedLikelihoodContractError(
                "GeneralizedParetoLSS likelihood was prepared for another configuration"
            )
        return candidate

    def validate_likelihood_plan(self, y, plan) -> NDArray[np.float64]:
        response = _validated_response(
            y, getattr(plan, "observation", None), getattr(plan, "weights", None)
        )
        candidate = self._plan(plan, len(response))
        observation = candidate.observation
        if observation != COMPLETE_OBSERVATION and (
            observation.bounds is None or observation.bounds.n_rows != len(response)
        ):
            raise UnsupportedLikelihoodContractError(
                "GeneralizedParetoLSS likelihood has an unsupported observation contract"
            )
        bound = candidate.exact_response
        if (
            bound.dtype != np.float64
            or bound.shape != response.shape
            or bound.flags.writeable
            or not np.all(np.isfinite(bound))
        ):
            raise UnsupportedLikelihoodContractError(
                "GeneralizedParetoLSS likelihood owns an invalid bound response"
            )
        if response.tobytes(order="C") != bound.tobytes(order="C"):
            raise UnsupportedLikelihoodContractError(
                "GeneralizedParetoLSS likelihood response does not match the fitted response"
            )
        return bound

    def initialize(self, y, plan) -> InitialParameterState:
        response = _validated_response(
            y, getattr(plan, "observation", None), getattr(plan, "weights", None)
        )
        bound = self._plan(plan, len(response))
        # Moments of capped or truncated responses miss the tail, so a start
        # outside the shape walls is expected and not a finding.
        with (
            nullcontext()
            if bound.observation.is_complete
            else quiet_warnings(GeneralizedParetoInitializationWarning)
        ):
            theta = initialize_generalized_pareto(
                _density_response(response, bound.observation),
                bound.multiplier,
                shape_lower=self.shape_lower,
                shape_upper=self.shape_upper,
            )
        return InitialParameterState(theta=theta)

    def _theta(self, theta, n_observations):
        return _validated_parameter_matrix(
            theta,
            n_observations=n_observations,
            parameters=self.parameters,
            family_name="GeneralizedParetoLSS",
        )

    def evaluate_natural(
        self, y, theta, plan, *, derivative_order: int = 2
    ) -> NaturalLikelihoodEvaluation:
        order = _validated_derivative_order(derivative_order)
        response = _validated_response(
            y, getattr(plan, "observation", None), getattr(plan, "weights", None)
        )
        values = self._theta(theta, len(response))
        bound = self._plan(plan, len(response))
        evaluated = scale_rows(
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
                jets = gpd_window_jets(
                    lower, upper, values[selected, 0], values[selected, 1], order=order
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

    def predictor_curvature_directional_derivative(
        self, y, eta, eta_direction, links, plan
    ) -> NDArray[np.float64]:
        """Differentiate observed predictor curvature along one predictor path."""

        response = _validated_response(
            y, getattr(plan, "observation", None), getattr(plan, "weights", None)
        )
        bound = self._plan(plan, len(response))
        bounds = bound.observation.bounds
        windows_valid = np.ones(len(response), dtype=bool)

        def hessian_direction(theta: NDArray, natural: NDArray) -> NDArray[np.float64]:
            complete = scale_hessian_direction(
                _density_response(response, bound.observation),
                theta[:, 0],
                theta[:, 1],
                natural,
                bound.multiplier,
            )
            if bounds is None:
                return complete
            share, kept, valid = bounded_share(
                3,
                2,
                response=response,
                bounds=bounds,
                multiplier=bound.multiplier,
                window_jets=_window_jets(theta),
            )
            windows_valid[:] = valid
            return np.where(kept[:, None], complete, 0.0) + contract_third(share, natural)

        result = natural_curvature_direction(
            self, response, eta, eta_direction, links, plan, hessian_direction
        )
        if np.all(windows_valid):
            return result
        result = result.copy()
        result[..., ~windows_valid, :] = 0.0
        return readonly(result)

    def predictor_curvature_second_directional_derivative(
        self, y, eta, direction_a, direction_b, links, plan
    ) -> NDArray[np.float64]:
        """Differentiate observed predictor curvature twice, along ``a`` then ``b``."""

        response = _validated_response(
            y, getattr(plan, "observation", None), getattr(plan, "weights", None)
        )
        bound = self._plan(plan, len(response))
        bounds = bound.observation.bounds
        windows_valid = np.ones(len(response), dtype=bool)

        def natural_derivatives(theta: NDArray, natural_a: NDArray, natural_b: NDArray):
            multiplier = bound.multiplier
            density_response = _density_response(response, bound.observation)
            third = natural_third_from_direction(
                lambda v, rows: scale_hessian_direction(
                    density_response[rows], theta[rows, 0], theta[rows, 1], v, multiplier[rows]
                ),
                len(response),
                2,
            )
            fourth = scale_fourth(density_response, theta[:, 0], theta[:, 1], bound.multiplier)
            if bounds is None:
                return third, fourth
            third, fourth, valid = bounded_higher_derivatives(
                third,
                fourth,
                windows_valid,
                response=response,
                bounds=bounds,
                multiplier=bound.multiplier,
                window_jets=_window_jets(theta),
            )
            windows_valid[:] = valid
            return third, fourth

        result = natural_curvature_second_direction(
            self, response, eta, direction_a, direction_b, links, plan, natural_derivatives
        )
        if np.all(windows_valid):
            return result
        result = result.copy()
        result[..., ~windows_valid, :] = 0.0
        return readonly(result)

    def expected_information_natural(self, theta, plan) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        bound = self._plan(plan, len(values))
        refuse_bounded(bound.observation, "GeneralizedParetoLSS expected information")
        return expected_information(values[:, 0], values[:, 1], bound.multiplier)

    def default_prediction(self, theta) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        return generalized_pareto_mean(values[:, 0], values[:, 1])

    def walls(self) -> tuple[int, float, float]:
        """The shape's index and its two walls."""
        return 1, self.shape_lower, self.shape_upper

    def wall_disclosure(
        self,
        pressed: tuple[int, int],
        clipped: tuple[int, int],
        n_rows: int,
        *,
        unresolved: bool = False,
        settled: bool = True,
    ) -> str | None:
        """Say what a tail shape at each wall does to the fitted law.

        ``pressed`` counts the rows, at the (lower, upper) wall, that the data
        press against it; ``clipped`` counts the rows the link clipped to its
        last float inside it, whatever put them there. ``unresolved`` says the
        fit lost the shape's curvature at clipped rows, along a direction its
        rank decision dropped or under a step that still presses them. A fit
        that is not ``settled`` stopped before converging, so its outward step
        does not establish that the data put the shape at the wall.
        """

        def cause(where: str) -> str:
            if settled:
                return f"the data put the shape {where} it, so"
            return (
                "the coefficient fit has not converged and is still moving the shape towards "
                f"it, so whether the data put it {where} the wall is not settled; if they do,"
            )

        n_lower, n_upper = pressed
        clipped_lower, clipped_upper = clipped
        lower_remedy = (
            "Lower shape_lower (it may go down to 0), or choose another threshold."
            if self.shape_lower > 0.0
            else "This family takes no negative shapes: choose another threshold, or a "
            "lighter-tailed family for these excesses."
        )
        upper_remedy = "Raise shape_upper (it may go up to 1), or choose another threshold."
        findings = []
        if n_upper:
            if self.shape_upper == 1.0:
                consequence = (
                    "the mean and the expected shortfall are infinite at a shape of one. "
                    "predict() and expected_shortfall() still return their values at the shape "
                    "where the fit stopped, which the solver's tolerance sets rather than the "
                    "data; quantiles and the distribution function stay finite. Use quantiles or "
                    "bounded expectations, or choose another threshold."
                )
            else:
                consequence = (
                    "the shape, and everything that depends on it, is set by the wall rather "
                    f"than the data. {upper_remedy}"
                )
            findings.append(
                f"{n_upper} of {n_rows} rows have a tail shape at the upper wall "
                f"{self.shape_upper:g}: {cause('at or beyond')} {consequence}"
            )
        if clipped_upper:
            if self.shape_upper == 1.0:
                consequence = (
                    "Their mean and expected shortfall, which grow without bound towards a shape "
                    "of one, are set by that rounding rather than the data: predict() and "
                    "expected_shortfall() still return them, while quantiles and the "
                    "distribution function stay finite. Use quantiles or bounded expectations, "
                    "or choose another threshold."
                )
            else:
                consequence = f"Their tail is that of the wall. {upper_remedy}"
            findings.append(
                f"{clipped_upper} of {n_rows} rows have a tail shape at the last value below the "
                f"upper wall {self.shape_upper:g} that float64 can represent: the data press the "
                "shape against the wall there, or the shape predictor reaches far towards it. "
                f"{consequence}"
            )
        if n_lower:
            findings.append(
                f"{n_lower} of {n_rows} rows have a tail shape at the lower wall "
                f"{self.shape_lower:g}: {cause('at or below')} the tail is set by the wall "
                f"rather than the data. {lower_remedy}"
            )
        if clipped_lower:
            findings.append(
                f"{clipped_lower} of {n_rows} rows have a tail shape at the last value above the "
                f"lower wall {self.shape_lower:g} that float64 can represent: the data press the "
                "shape against the wall there, or the shape predictor reaches far towards it. "
                f"Their tail is that of the wall. {lower_remedy}"
            )
        if not findings:
            return None
        message = "SuperLSS GeneralizedParetoLSS fit: " + " ".join(findings)
        if n_lower or n_upper or unresolved:
            message += (
                " Standard errors, intervals and posterior draws that involve the shape are not "
                "reliable at a wall, where the fit has almost no curvature along the shape."
            )
        return message

    def variance(self, theta) -> NDArray[np.float64]:
        """Population variance; infinite when the shape is at least one half."""
        values = self._theta(theta, None)
        scale, shape = values.T
        finite = shape < 0.5
        result = np.full(len(values), np.inf)
        refusal = "generalized Pareto finite variance is unresolved in the numerical range"
        with np.errstate(over="ignore", under="ignore"):
            squared_mean = (scale[finite] / (1.0 - shape[finite])) ** 2
            # A subnormal square loses precision that the later division
            # can magnify even when the final variance would be normal.
            if np.any(squared_mean < np.finfo(np.float64).tiny):
                raise GeneralizedParetoRangeError(refusal)
            result[finite] = squared_mean / (1.0 - 2.0 * shape[finite])
        if np.any(~np.isfinite(result[finite]) | (result[finite] <= 0.0)):
            raise GeneralizedParetoRangeError(refusal)
        return readonly(result)

    def log_window_probability(self, lower, upper, theta, weights=None) -> NDArray[np.float64]:
        """``log P(lower < Y <= upper)`` under each row's law, from its log survival function."""
        if weights is not None and not np.all(np.asarray(weights, dtype=np.float64) == 1.0):
            raise UnsupportedLikelihoodContractError(
                "GeneralizedParetoLSS has no prior-weighted row law, so its window probability takes no "
                "non-unit prior weights"
            )
        values = self._theta(theta, None)

        def window(lo: NDArray, hi: NDArray, rows: NDArray) -> TailChannels:
            return gpd_window_jets(lo, hi, values[rows, 0], values[rows, 1], order=0)[0], None, None

        return readonly(log_window_values(lower, upper, len(values), window, support_lower=0.0))

    def cdf(self, y, theta) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        response = np.broadcast_to(np.asarray(y, dtype=np.float64), (len(values),))
        return readonly(generalized_pareto_cdf(response, values[:, 0], values[:, 1]))

    def quantile(self, p, theta) -> NDArray[np.float64]:
        values = self._theta(theta, None)
        probabilities = np.broadcast_to(np.asarray(p, dtype=np.float64), (len(values),))
        return readonly(generalized_pareto_quantile(probabilities, values[:, 0], values[:, 1]))

    def mean_excess(self, v, theta) -> NDArray[np.float64]:
        """``E[Y - v | Y > v] = (scale + shape v)/(1 - shape)`` per row."""
        values = self._theta(theta, None)
        amount = finite_amounts(v, len(values))
        return on_positive_support(
            amount,
            lambda rows: self.default_prediction(values[rows]),
            lambda rows: generalized_pareto_mean_excess(
                amount[rows], values[rows, 0], values[rows, 1]
            ),
        )

    def expected_shortfall(self, p, theta) -> NDArray[np.float64]:
        """``E[Y | Y > q_p]`` for the generalized Pareto excess law."""
        values = self._theta(theta, None)
        probabilities = np.broadcast_to(np.asarray(p, dtype=np.float64), (len(values),))
        return readonly(
            generalized_pareto_expected_shortfall(probabilities, values[:, 0], values[:, 1])
        )


__all__ = ["GeneralizedParetoLikelihoodPlan", "GeneralizedParetoLSS"]


_register_likelihood_reuse_contract(
    GeneralizedParetoLSS,
    GeneralizedParetoLikelihoodPlan,
    prepared_array_fields=("exact_response", "parameter_independent_carrier"),
    link_types=(BoundedLogitLink,),
)
