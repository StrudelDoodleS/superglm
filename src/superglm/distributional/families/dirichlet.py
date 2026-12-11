"""Joint Dirichlet regression with explicitly named composition components."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.families._base import (
    array_digest,
    immutable,
    natural_curvature_direction,
    natural_curvature_second_direction,
)
from superglm.distributional.families._compiled_rows import CompiledThirdRows, LawRows
from superglm.distributional.families._response_bounds import contract_third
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
    _validated_parameter_matrix,
)
from superglm.distributional.kernels.dirichlet import (
    NORMALIZATION_POLICY,
    dirichlet_natural_derivatives,
    evaluate_dirichlet_rows,
    normalized_mean,
    prepare_log_shares,
)
from superglm.distributional.response import (
    ResponseSpec,
    unvalidated_response,
    validated_response_array,
)
from superglm.distributional.weights import (
    ResolvedLikelihoodWeights,
    UnsupportedLikelihoodContractError,
)
from superglm.links import Link, LogLink
from superglm.terms import TermInput

if TYPE_CHECKING:
    from superglm.distributional.binding import BoundPredictor


@dataclass(frozen=True)
class DirichletLikelihoodPlan:
    """Immutable response-only preparation, owned for this plan's lifetime.

    Identity is supplied canonical-order float64 response bytes, labels,
    normalization policy, weights and observation contract. Prepared log bytes
    are derived, not identity authority. Theta, links, basis and penalty changes
    need no invalidation; a new response/configuration/row take needs a new plan.
    """

    weights: ResolvedLikelihoodWeights
    components: tuple[str, ...]
    normalization_policy: str
    exact_response: np.ndarray
    log_shares: np.ndarray
    response_digest: str
    observation: ObservationContract = COMPLETE_OBSERVATION

    @classmethod
    def prepare(cls, weights, components, response, log_shares):
        response = immutable(response)
        return cls(
            weights,
            components,
            NORMALIZATION_POLICY,
            response,
            immutable(log_shares),
            array_digest(b"DirichletLSS/response/v1\0", response),
        )

    @property
    def plan_identifier(self) -> str:
        payload = json.dumps(
            (
                "DirichletLSS/v1",
                self.components,
                self.normalization_policy,
                self.exact_response.shape,
                self.response_digest,
                self.weights.digest,
                self.observation.kind,
                self.observation.schema_version,
            ),
            ensure_ascii=True,
        ).encode()
        return "DirichletLSS/v1:" + hashlib.sha256(payload).hexdigest()

    def take(self, indices: NDArray[np.integer]) -> DirichletLikelihoodPlan:
        weights = self.weights.take(indices)
        return self.prepare(
            weights, self.components, self.exact_response[indices], self.log_shares[indices]
        )


@dataclass(frozen=True)
class DirichletLSS(CompiledThirdRows):
    """Dirichlet model for positive interior compositions with one concentration per component.

    Declare one predictor per component with ``family.alpha(component, ...)``.
    Each concentration parameter ``alpha_j`` uses a log link, and log-alpha
    effects shift both the mean composition ``alpha / sum(alpha)`` (returned by
    ``predict``) and overall concentration.

    Parameters
    ----------
    components : tuple of str
        Ordered tuple of at least two unique component labels, matching the
        columns of the composition response.

    Notes
    -----
    Rows whose component shares sum within ``8 * gamma_(K + 1)`` of 1 (where
    ``K = len(components)`` and ``gamma_n = n*u / (1 - n*u)`` with
    ``u = 2**-53``) are normalised onto the simplex; materially non-unit rows
    are rejected. Frequency weights replicate the joint density per row; only
    unit prior weights are supported.
    """

    components: tuple[str, ...]
    stacked_curvature_directions: ClassVar[bool] = True
    diagnoses_any_curvature_fallback: ClassVar[bool] = True

    def __post_init__(self):
        if not isinstance(self.components, tuple) or len(self.components) < 2:
            raise ValueError("components must be an ordered tuple of at least two unique labels")
        ResponseSpec((len(self.components),), self.components)

    @property
    def component_parameters(self) -> Mapping[str, str]:
        return MappingProxyType(
            {component: f"alpha_{j}" for j, component in enumerate(self.components)}
        )

    @property
    def parameters(self) -> tuple[ParameterSpec, ...]:
        return tuple(
            ParameterSpec(
                f"alpha_{j}",
                LogLink(),
                component,
                ParameterSupport(lower=0.0),
                "fisher",
                label=component,
                description=f"The concentration of the {component} share.",
                raising="neither",
            )
            for j, component in enumerate(self.components)
        )

    @property
    def response_spec(self) -> ResponseSpec:
        return ResponseSpec((len(self.components),), self.components)

    @property
    def default_prediction_name(self) -> str:
        return "mean_composition"

    @property
    def default_prediction_columns(self) -> tuple[str, ...]:
        return self.components

    @property
    def capabilities(self) -> FamilyCapabilities:
        return FamilyCapabilities(
            max_derivative_order=2,
            expected_information=True,
            cdf=False,
            quantile=False,
            random=False,
            response_mean=True,
        )

    def alpha(
        self,
        component: str,
        *terms: TermInput,
        intercept: bool = True,
        offset: Any = None,
        link: Literal[
            "log",
            "identity",
            "logit",
            "probit",
            "cloglog",
            "cauchit",
            "inverse",
            "inverse_squared",
            "sqrt",
        ]
        | Link
        | None = None,
    ) -> BoundPredictor:
        """Declare a component's concentration, including fixed link-scale offsets.

        ``offset`` accepts columns, row arrays, or lists of these sources.
        New-row mappings use ``component_parameters[component]`` and replace
        only the array-source sum; column contributions come from the new frame.
        """
        from superglm.distributional.binding import bind_predictor

        if not isinstance(component, str) or component not in self.component_parameters:
            raise ValueError(
                f"unknown Dirichlet component {component!r}; expected one of {self.components}"
            )
        return bind_predictor(
            self,
            self.component_parameters[component],
            *terms,
            intercept=intercept,
            link=link,
            offset=offset,
        )

    def to_config(self) -> dict[str, Any]:
        return {
            "type": "DirichletLSS",
            "components": self.components,
            "normalization_policy": NORMALIZATION_POLICY,
        }

    def _response(self, y, n):
        raw = unvalidated_response(y, family=self, n_rows=n)
        return validated_response_array(raw, family=self, n_rows=n)

    def bind_likelihood(
        self, y: NDArray, weights: ResolvedLikelihoodWeights, observation: ObservationContract
    ) -> DirichletLikelihoodPlan:
        if not isinstance(weights, ResolvedLikelihoodWeights):
            raise UnsupportedLikelihoodContractError(
                "DirichletLSS requires resolved likelihood weights"
            )
        if observation != COMPLETE_OBSERVATION:
            raise UnsupportedLikelihoodContractError(
                "DirichletLSS requires complete vector observations"
            )
        if weights.provenance.contract.semantics == "prior" and np.any(weights.values != 1):
            raise UnsupportedLikelihoodContractError(
                "DirichletLSS is not closed under arithmetic averaging, so non-unit prior "
                "weights have no likelihood law; use weight_semantics='case' for fractional "
                "observation weights or weight_semantics='frequency' for integer replication"
            )
        raw = unvalidated_response(y, family=self, n_rows=len(weights.values))
        try:
            response = self._response(raw, len(raw))
            logs = prepare_log_shares(response)
        except (ValueError, TypeError, OverflowError) as exc:
            for i in range(len(raw)):
                try:
                    prepare_log_shares(self._response(raw[i : i + 1], 1))
                except (ValueError, TypeError, OverflowError) as row_exc:
                    raise ValueError(
                        f"{row_exc} (first at input row {weights.input_positions[i]})"
                    ) from exc
            raise
        return DirichletLikelihoodPlan.prepare(weights, self.components, response, logs)

    def _plan(self, plan, n):
        if not isinstance(plan, DirichletLikelihoodPlan):
            raise UnsupportedLikelihoodContractError(
                "DirichletLSS requires its own bound likelihood plan"
            )
        if (
            plan.components != self.components
            or plan.normalization_policy != NORMALIZATION_POLICY
            or plan.observation != COMPLETE_OBSERVATION
        ):
            raise UnsupportedLikelihoodContractError(
                "Dirichlet component/configuration identity does not match the plan"
            )
        if plan.exact_response.shape != (n, len(self.components)) or plan.weights.values.shape != (
            n,
        ):
            raise UnsupportedLikelihoodContractError(
                "Dirichlet response shape does not match the plan"
            )
        return plan

    def validate_likelihood_plan(
        self, y: NDArray, plan: FamilyLikelihoodPlan
    ) -> NDArray[np.float64]:
        plan = self._plan(plan, len(y))
        response = self._response(y, len(plan.weights.values))
        if not np.array_equal(response, plan.exact_response):
            raise UnsupportedLikelihoodContractError(
                "Dirichlet response identity differs from the bound plan"
            )
        return plan.exact_response

    def initialize(self, y: NDArray, plan: FamilyLikelihoodPlan) -> InitialParameterState:
        response = self.validate_likelihood_plan(y, plan)
        # Validation above checks the concrete plan and its response identity.
        plan = cast(DirichletLikelihoodPlan, plan)
        composition = np.exp(plan.log_shares)
        weight = plan.weights.values / np.sum(plan.weights.values)
        mean = np.array([np.sum(weight * share) for share in composition.T])
        variance = np.array([np.sum(weight * share) for share in ((composition - mean) ** 2).T])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            candidates = mean * (1 - mean) / variance - 1
        candidates = candidates[(candidates > 0) & np.isfinite(candidates)]
        # A finite moment fallback is a start only, never a concentration wall.
        concentration = (
            float(np.median(candidates)) if len(candidates) else float(len(self.components))
        )
        if np.all(composition == composition[0]):
            concentration = float(len(self.components))
        return InitialParameterState(np.broadcast_to(mean * concentration, response.shape).copy())

    def _law_rows(self, y: NDArray[np.float64], plan: FamilyLikelihoodPlan) -> LawRows:
        plan = self._plan(plan, len(y))
        mass, logs = plan.weights.values, plan.log_shares
        return LawRows("dirichlet", logs.T, 0.0, multiplier=mass, constant=-mass * logs.sum(axis=1))

    def evaluate_natural(
        self, y: NDArray, theta: NDArray, plan: FamilyLikelihoodPlan, *, derivative_order: int = 2
    ) -> NaturalLikelihoodEvaluation:
        self.validate_likelihood_plan(y, plan)
        plan = cast(DirichletLikelihoodPlan, plan)
        rows = evaluate_dirichlet_rows(
            plan.log_shares, theta, plan.weights.values, derivative_order=derivative_order
        )
        return NaturalLikelihoodEvaluation(
            rows.optimizing_log_likelihood,
            np.zeros(len(plan.log_shares)),
            rows.score,
            rows.hessian_packed,
            rows.valid,
        )

    def expected_information_natural(
        self, theta: NDArray, plan: FamilyLikelihoodPlan
    ) -> NDArray[np.float64]:
        parameters = _validated_parameter_matrix(
            theta, n_observations=None, parameters=self.parameters, family_name="DirichletLSS"
        )
        plan = self._plan(plan, len(parameters))
        # The Hessian reads no response.
        result = evaluate_dirichlet_rows(np.zeros_like(parameters), parameters, plan.weights.values)
        if not result.valid.all():
            raise UnsupportedLikelihoodContractError(
                "Dirichlet Fisher information has nonrepresentable natural channels"
            )
        assert result.hessian_packed is not None
        return immutable(-result.hessian_packed)

    def predictor_curvature_directional_derivative(
        self,
        y: NDArray,
        eta: NDArray,
        eta_direction: NDArray,
        links: Sequence[Link],
        plan: FamilyLikelihoodPlan,
    ) -> NDArray[np.float64]:
        response = self.validate_likelihood_plan(y, plan)

        def hessian_direction(theta, natural):
            third = dirichlet_natural_derivatives(theta, plan.weights.values, 3)
            return contract_third(third, natural)

        return natural_curvature_direction(
            self, response, eta, eta_direction, links, plan, hessian_direction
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
        response = self.validate_likelihood_plan(y, plan)

        def natural_derivatives(theta, natural_a, natural_b):
            del natural_a, natural_b
            return (
                dirichlet_natural_derivatives(theta, plan.weights.values, 3),
                dirichlet_natural_derivatives(theta, plan.weights.values, 4),
            )

        return natural_curvature_second_direction(
            self, response, eta, direction_a, direction_b, links, plan, natural_derivatives
        )

    def default_prediction(self, theta: NDArray) -> NDArray[np.float64]:
        parameters = _validated_parameter_matrix(
            theta, n_observations=None, parameters=self.parameters, family_name="DirichletLSS"
        )
        return normalized_mean(parameters)

    def response_covariance(self, theta: NDArray) -> NDArray[np.float64]:
        parameters = _validated_parameter_matrix(
            theta, n_observations=None, parameters=self.parameters, family_name="DirichletLSS"
        )
        mean = normalized_mean(parameters)
        total = parameters.sum(axis=1)
        covariance = -mean[:, :, None] * mean[:, None, :]
        for j in range(len(self.components)):
            others = np.delete(parameters, j, axis=1).sum(axis=1)
            covariance[:, j, j] = mean[:, j] * (others / total)
        return immutable(covariance / (total + 1)[:, None, None])

    def diagnose_repeated_curvature_failure(self, y, weights):
        retained = self._response(np.asarray(y)[weights.input_positions], len(weights.values))
        logs = prepare_log_shares(retained)
        if np.all(logs == logs[0]):
            return ValueError(
                "Constant Dirichlet compositions have an unbounded concentration likelihood; the accepted finite state is not a finite-concentration MLE"
            )
        return None


_register_likelihood_reuse_contract(
    DirichletLSS,
    DirichletLikelihoodPlan,
    prepared_array_fields=("exact_response", "log_shares"),
)
