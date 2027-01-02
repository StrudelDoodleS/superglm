"""Transactional, immutable fitted-state publication for distributional models."""

from __future__ import annotations

import copy
import itertools
import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from inspect import signature
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm._roundoff import UNIT_ROUNDOFF
from superglm.diagnostics.convergence import (
    lss_dropped_direction_message,
    lss_fisher_curvature_message,
    lss_no_scatter_message,
    lss_null_model_nonconvergence_message,
    lss_rule_free_message,
    lss_semidefinite_curvature_message,
    lss_settled_by_rule_message,
    lss_unfinished_errors_message,
)
from superglm.distributional._common import frozen_float_mapping, readonly_finite
from superglm.distributional.families._declared import _row_multiplier
from superglm.distributional.families.gaussian import (
    GaussianLikelihoodPlan,
    GaussianLS,
    LowerBoundedLogLink,
)
from superglm.distributional.family import (
    COMPLETE_OBSERVATION,
    ClassFamily,
    DistributionalFamily,
    FamilyLikelihoodPlan,
    FitFailureDiagnosingFamily,
    LimitRowDisclosingFamily,
    MedianPredictionFamily,
    ObservationContract,
    WallDisclosingFamily,
    family_label,
    plan_observation,
)
from superglm.distributional.inference import JointInference, compute_joint_inference
from superglm.distributional.layout import PredictorState, StackedLayout, is_spread, rows_moved
from superglm.distributional.null_model import JointNullModel, fit_joint_null_model
from superglm.distributional.predictor import (
    CompiledPredictor,
    Predictor,
    PredictorExecutionPlan,
    rows_left_out,
)
from superglm.distributional.response import ResponseSpec, response_spec
from superglm.distributional.results.endpoint_evidence import ConvergenceReason
from superglm.distributional.results.fit import DistributionalFitResult, WallDecision
from superglm.distributional.results.shape import ShapeFit, shape_disclosures
from superglm.distributional.results.smoothing import DistributionalEFSResult
from superglm.distributional.results.solver import DenseSolverConfig, DenseSolverResult
from superglm.distributional.revision import HandEdit, check_hand_edit
from superglm.distributional.shared_noise import JointNoise
from superglm.distributional.smoothing.history import release_rows
from superglm.distributional.solver.chunks import ChunkSize
from superglm.distributional.solver.derivatives import transform_natural_derivatives
from superglm.distributional.solver.packing import packed_pairs
from superglm.distributional.solver.solver import _UNSEEN
from superglm.distributional.telemetry import CurvatureTelemetry
from superglm.distributional.walls import (
    PRESSED_STEP,
    WallRows,
    limited_slope,
    outward_step,
    predictor_values,
    wall_rows,
)
from superglm.distributional.weights import (
    ResolvedLikelihoodWeights,
    WeightContract,
    WeightProvenance,
    resolve_likelihood_weights,
    without_rows,
)
from superglm.features.change_point import Placements
from superglm.solvers._structured.arrow import Matrix, kept, levels_of, same_matrix
from superglm.solvers.rank import SHARED_RANK_POLICY, _scaled_coordinate_columns


def _positive_integer(value: Any, *, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive integer")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be a positive integer") from exc
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _frozen_n_bins(value: int | Mapping[str, int]) -> int | Mapping[str, int]:
    if isinstance(value, Mapping):
        # Keyed by column label: any label a predictor's term takes.
        result: dict[str, int] = {}
        for name, count in value.items():
            result[name] = _positive_integer(
                count,
                name=f"requested_n_bins[{name!r}]",
            )
        return MappingProxyType(result)
    return _positive_integer(value, name="requested_n_bins")


def _requested_chunk_size(value: ChunkSize | None) -> ChunkSize | None:
    if value is None or value == "auto":
        return value
    if isinstance(value, str):
        raise ValueError("requested_chunk_size string must be 'auto'")
    return _positive_integer(value, name="requested_chunk_size")


@dataclass(frozen=True)
class DistributionalRowState:
    """Optional retained training-row arrays, isolated from compact inference."""

    response: NDArray[np.float64]
    likelihood_weights: ResolvedLikelihoodWeights
    offsets: Mapping[str, NDArray[np.float64]]
    fitted_eta: NDArray[np.float64]
    fitted_parameters: NDArray[np.float64]
    null_eta: NDArray[np.float64]
    null_parameters: NDArray[np.float64]
    # The class default reads a pickle from before response bounds as complete.
    observation: ObservationContract = COMPLETE_OBSERVATION
    response_spec: ResponseSpec = ResponseSpec()

    def __post_init__(self) -> None:
        response = readonly_finite(self.response, name="response")
        if not isinstance(self.likelihood_weights, ResolvedLikelihoodWeights):
            raise TypeError("likelihood_weights must be ResolvedLikelihoodWeights")
        weights = self.likelihood_weights.values
        fitted_eta = readonly_finite(self.fitted_eta, name="fitted_eta")
        fitted_parameters = readonly_finite(self.fitted_parameters, name="fitted_parameters")
        null_eta = readonly_finite(self.null_eta, name="null_eta")
        null_parameters = readonly_finite(self.null_parameters, name="null_parameters")
        n_observations = len(response)
        if (
            not isinstance(self.response_spec, ResponseSpec)
            or response.shape != (n_observations, *self.response_spec.shape)
            or weights.shape != (n_observations,)
            or np.any(weights <= 0.0)
        ):
            raise ValueError(
                "response and likelihood weights must be matching positive row vectors"
            )
        provenance = self.likelihood_weights.provenance
        if (
            self.likelihood_weights.digest != provenance.root_digest
            or provenance.retained_count != n_observations
            or not np.array_equal(
                self.likelihood_weights.root_take_map,
                np.arange(n_observations, dtype=np.intp),
            )
        ):
            raise ValueError("retained likelihood weights must be the fitted root carrier")
        if (
            fitted_eta.ndim != 2
            or fitted_parameters.shape != fitted_eta.shape
            or null_eta.shape != fitted_eta.shape
            or null_parameters.shape != fitted_eta.shape
            or fitted_eta.shape[0] != n_observations
        ):
            raise ValueError("retained predictor and parameter arrays must share row dimensions")
        if not isinstance(self.offsets, Mapping):
            raise TypeError("offsets must be a parameter mapping")
        offsets: dict[str, NDArray[np.float64]] = {}
        for name, values in self.offsets.items():
            if not isinstance(name, str) or not name:
                raise ValueError("offset names must be non-empty strings")
            offset = readonly_finite(values, name=f"offset for {name!r}")
            if offset.shape != (n_observations,):
                raise ValueError("retained offsets must match the response row count")
            offsets[name] = offset
        if len(offsets) != fitted_eta.shape[1]:
            raise ValueError("one retained offset is required per fitted parameter")
        if not isinstance(self.observation, ObservationContract) or (
            self.observation.bounds is not None and self.observation.bounds.n_rows != n_observations
        ):
            raise ValueError("retained response bounds must match the response row count")
        object.__setattr__(self, "response", response)
        object.__setattr__(self, "offsets", MappingProxyType(offsets))
        object.__setattr__(self, "fitted_eta", fitted_eta)
        object.__setattr__(self, "fitted_parameters", fitted_parameters)
        object.__setattr__(self, "null_eta", null_eta)
        object.__setattr__(self, "null_parameters", null_parameters)


@dataclass(frozen=True)
class CompactNullModel:
    """Row-free null-model definition and terminal diagnostics for metrics."""

    family_config: Mapping[str, Any]
    parameter_names: tuple[str, ...]
    link_types: Mapping[str, str]
    offset_semantics: Mapping[str, str]
    weight_contract: WeightContract
    weight_provenance: WeightProvenance
    family_likelihood_plan_identifier: str
    n_observations: int
    weight_sum: float
    coefficients: NDArray[np.float64]
    objective: float
    log_likelihood: float
    converged: bool
    convergence_reason: ConvergenceReason
    rank: int
    curvature_telemetry: CurvatureTelemetry

    def __post_init__(self) -> None:
        if not isinstance(self.family_config, Mapping) or not self.family_config:
            raise ValueError("family_config must be a non-empty mapping")
        family_config = MappingProxyType(copy.deepcopy(dict(self.family_config)))
        parameter_names = tuple(self.parameter_names)
        if not parameter_names or len(set(parameter_names)) != len(parameter_names):
            raise ValueError("parameter_names must be unique and non-empty")
        for name, values in (
            ("link_types", self.link_types),
            ("offset_semantics", self.offset_semantics),
        ):
            if not isinstance(values, Mapping) or tuple(values) != parameter_names:
                raise ValueError(f"{name} must follow parameter order")
            if any(not isinstance(value, str) or not value for value in values.values()):
                raise ValueError(f"{name} values must be non-empty strings")
        if not isinstance(self.weight_contract, WeightContract):
            raise TypeError("weight_contract must be a WeightContract")
        if not isinstance(self.weight_provenance, WeightProvenance):
            raise TypeError("weight_provenance must be WeightProvenance")
        if self.weight_provenance.contract != self.weight_contract:
            raise ValueError("null weight provenance must agree with its contract")
        if (
            not isinstance(self.family_likelihood_plan_identifier, str)
            or not self.family_likelihood_plan_identifier
        ):
            raise ValueError("null family likelihood plan identifier must be non-empty")
        if (
            isinstance(self.n_observations, bool)
            or not isinstance(self.n_observations, int)
            or self.n_observations < 1
        ):
            raise ValueError("n_observations must be a positive integer")
        if self.n_observations != self.weight_provenance.retained_count:
            raise ValueError("null row count must agree with weight provenance")
        weight_sum = float(self.weight_sum)
        coefficients = readonly_finite(self.coefficients, name="null coefficients")
        if (
            not math.isfinite(weight_sum)
            or weight_sum <= 0.0
            or coefficients.shape != (len(parameter_names),)
        ):
            raise ValueError("null weights and coefficients have invalid dimensions")
        if weight_sum != self.weight_provenance.weight_sum:
            raise ValueError("null weight sum must agree with weight provenance")
        for name in ("objective", "log_likelihood"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if not isinstance(self.converged, bool):
            raise TypeError("converged must be bool")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 0:
            raise ValueError("rank must be a non-negative integer")
        if not isinstance(self.curvature_telemetry, CurvatureTelemetry):
            raise TypeError("curvature_telemetry must be CurvatureTelemetry")
        object.__setattr__(self, "family_config", family_config)
        object.__setattr__(self, "parameter_names", parameter_names)
        object.__setattr__(self, "link_types", MappingProxyType(dict(self.link_types)))
        object.__setattr__(
            self,
            "offset_semantics",
            MappingProxyType(dict(self.offset_semantics)),
        )
        object.__setattr__(self, "weight_sum", weight_sum)
        object.__setattr__(self, "coefficients", coefficients)

    @property
    def weight_semantics(self) -> str:
        """Likelihood-weight semantic derived from the canonical contract."""
        return self.weight_contract.semantics


@dataclass(frozen=True)
class DistributionalFitState:
    """One fully validated revision ready for a single-reference publication."""

    revision: int
    weight_contract: WeightContract
    weight_provenance: WeightProvenance
    family_likelihood_plan_identifier: str
    requested_discrete: bool
    requested_n_bins: int | Mapping[str, int]
    requested_chunk_size: ChunkSize | None
    predictor_templates: tuple[Predictor, ...]
    compiled_predictors: tuple[CompiledPredictor, ...]
    layout: StackedLayout
    lambdas: Mapping[str, float]
    solver_result: DenseSolverResult
    smoothing: DistributionalEFSResult | None
    inference: JointInference
    null_model: CompactNullModel
    result: DistributionalFitResult
    retained_rows: DistributionalRowState | None
    exact_face_components: tuple[str, ...] = ()
    # Rows read as truncated and as censored; class defaults read older pickles.
    truncated_row_count: int = 0
    censored_row_count: int = 0
    # Coefficients used for prediction after curves are changed by hand (changes the
    # basis cannot hold live on the compiled term); solver result, inference and
    # covariance keep describing the fit. Default reads older pickles as unedited.
    hand_edit: HandEdit | None = None
    # What the fit's ``Constraint.fit`` rules did: the smoothing was chosen without them and
    # the coefficients refitted under them (``solver/shape.py``); the class default reads older
    # pickles, and a fit with no rule, as having none. A refit that binds replaces the smoothing
    # search's terminal fit as ``solver_result``.
    shape_fit: ShapeFit | None = None
    # Where the fit put the change points its rules end at; None without one.
    change_points: Placements | None = None
    # Cached per-parameter score-spread ratios from ``_score_spread``; None until first queried or if no rows were retained.
    score_spread: tuple[float, ...] | None = None
    # Cached per-parameter null directions separated only by boundary-only rows (``link_predictors._unclaimed``); None until first queried.
    unclaimed: tuple | None = None
    # Cached per-parameter directions identified only by rows at a parameter limit (``link_predictors._at_a_limit``); None until queried.
    at_limit: Mapping[str, Any] | None = None
    # Cached simulated ``"fs"`` tests (``terms._drawn_curves_test``) by qualified term; None until first queried.
    drawn_tests: Mapping[str, tuple[float, float, float]] | None = None
    # Shared-noise state measured for a ``cluster=`` fit (None without ``cluster=`` or in older
    # pickles). When present, ``result.covariance`` holds ``shared_noise.errors`` while
    # ``inference`` retains the independent-row covariance.
    shared_noise: JointNoise | None = None

    def know_spread(self, family: DistributionalFamily) -> tuple[float, ...]:
        """Compute and cache ``score_spread`` on first query from retained training rows, or return ``()``."""
        rows = self.retained_rows
        if self.score_spread is None and rows is not None and self.hand_edit is None:
            object.__setattr__(self, "score_spread", _score_spread(self.layout, family, rows))
        return self.score_spread or ()

    def excess_spread(self, family: DistributionalFamily, index: int | None = None) -> str:
        """Return the overdispersion warning for parameter ``index`` (or all parameters if ``None``), or ``""``.

        Returns ``""`` under ``cluster=``, where standard errors already account for excess spread.
        """
        if self.shared_noise is not None:
            return ""
        named = [
            f"{state.name}: about {math.sqrt(ratio):.1f} times too narrow"
            for at, (state, ratio) in enumerate(
                zip(self.layout.predictors, self.know_spread(family), strict=False)
            )
            if ratio > SPREAD_LIMIT and index in (None, at)
        ]
        if not named:
            return ""
        what_to_do = (
            "For the mean, try the same terms in a SuperGLM Gamma "
            "(or SuperGLM Tweedie where some responses are 0), whose intervals reflect how "
            "far the training rows vary; then consider capping extreme values; use a "
            "heavier-tailed law only to model large values, after checking observed over "
            "predicted by group."
        )
        if isinstance(family, ClassFamily):  # Only aggregated count rows can show excess spread.
            what_to_do = (
                "Row counts vary more than independent draws from the fitted probabilities: "
                "check for an omitted predictor or observations clustered within rows."
            )
        elif isinstance(family, MedianPredictionFamily):
            what_to_do = (
                "Check the share of observations below each centile with calibration(), "
                "add missing terms, or switch to the heavy-tailed form."
            )
        return (
            "Training observations vary more than the law assumes, so standard errors and "
            "intervals are too narrow over the book as a whole and p-values too small "
            f"({', '.join(named)}; a single level can need more or less, least affected for "
            f"sparse or unseen levels). {what_to_do}"
        )

    def resolved_weights(
        self, sample_weight: NDArray | None, n_rows: int
    ) -> ResolvedLikelihoodWeights:
        """``sample_weight`` as the fit resolved its own: without the rows it left out."""
        resolved = resolve_likelihood_weights(
            sample_weight, n_observations=n_rows, contract=self.weight_contract
        )
        rows = rows_left_out(self.compiled_predictors)
        if n_rows != self.weight_provenance.original_count or not np.all(
            rows < len(resolved.values)
        ):
            return resolved
        return without_rows(resolved, rows)

    @property
    def reported_coefficients(self) -> NDArray[np.float64]:
        """The coefficients the fit reports: the hand edit's, else the fit result's."""
        if self.hand_edit is None:
            return self.result.coefficients
        return self.hand_edit.coefficients

    @property
    def requested_solver_config(self) -> DenseSolverConfig:
        """Return the ordinary coefficient policy requested for this fit."""

        if self.smoothing is None:
            return self.solver_result.config
        return self.smoothing.coefficient_fits[0].config

    def __post_init__(self) -> None:
        if (
            isinstance(self.revision, bool)
            or not isinstance(self.revision, int)
            or self.revision < 1
        ):
            raise ValueError("revision must be a positive integer")
        if not isinstance(self.weight_contract, WeightContract):
            raise TypeError("weight_contract must be a WeightContract")
        if not isinstance(self.weight_provenance, WeightProvenance):
            raise TypeError("weight_provenance must be WeightProvenance")
        if self.weight_provenance.contract != self.weight_contract:
            raise ValueError("weight provenance must agree with the canonical contract")
        if (
            not isinstance(self.family_likelihood_plan_identifier, str)
            or not self.family_likelihood_plan_identifier
        ):
            raise ValueError("family likelihood plan identifier must be non-empty")
        if not isinstance(self.requested_discrete, bool):
            raise TypeError("requested_discrete must be bool")
        requested_n_bins = _frozen_n_bins(self.requested_n_bins)
        requested_chunk_size = _requested_chunk_size(self.requested_chunk_size)
        templates = tuple(self.predictor_templates)
        compiled = tuple(self.compiled_predictors)
        if not templates or not all(isinstance(value, Predictor) for value in templates):
            raise TypeError("predictor_templates must contain Predictor values")
        if not compiled or not all(isinstance(value, CompiledPredictor) for value in compiled):
            raise TypeError("compiled_predictors must contain CompiledPredictor values")
        if not isinstance(self.layout, StackedLayout):
            raise TypeError("layout must be a StackedLayout")
        if len(templates) != len(compiled) or len(compiled) != len(self.layout.predictors):
            raise ValueError("predictor templates, compilation, and layout must agree")
        template_names = tuple(value.name for value in templates)
        compiled_names = tuple(value.name for value in compiled)
        layout_names = tuple(value.name for value in self.layout.predictors)
        if template_names != compiled_names or compiled_names != layout_names:
            raise ValueError("predictor ordering must remain stable through fitted state")
        lambdas = frozen_float_mapping(self.lambdas, name="lambdas")
        if tuple(lambdas) != self.layout.penalty_names:
            raise ValueError("lambda order must match the stacked layout")
        if not isinstance(self.solver_result, DenseSolverResult):
            raise TypeError("solver_result must be DenseSolverResult")
        if (
            self.solver_result.family_likelihood_plan_identifier
            != self.family_likelihood_plan_identifier
        ):
            raise ValueError("solver result must identify the fitted root likelihood plan")
        if self.solver_result.coefficients.shape != (self.layout.n_coefficients,):
            raise ValueError("solver result must match the stacked layout")
        try:
            exact_face_components = tuple(self.exact_face_components)
        except TypeError as exc:
            raise TypeError("exact_face_components must be an iterable of names") from exc
        if any(not isinstance(name, str) for name in exact_face_components):
            raise ValueError("exact_face_components must contain only names")
        exact_face_set = set(exact_face_components)
        if (
            any(name not in self.layout.penalty_names for name in exact_face_components)
            or len(exact_face_set) != len(exact_face_components)
            or tuple(name for name in self.layout.penalty_names if name in exact_face_set)
            != exact_face_components
        ):
            raise ValueError(
                "exact_face_components must be unique and follow the fitted penalty order"
            )
        solver_face = self.solver_result.coefficient_face
        accepted_face_components = () if solver_face is None else solver_face.component_names
        if exact_face_components != accepted_face_components:
            raise ValueError("exact face components must match the accepted terminal solver face")
        if solver_face is not None:
            solver_face.validate_layout(self.layout)
        fitted_penalty_lambdas = dict(lambdas)
        for name in exact_face_components:
            fitted_penalty_lambdas[name] = 0.0
        penalty = kept(self.solver_result, "penalty")
        expected = self.layout.penalty_matrix(fitted_penalty_lambdas, levels_of(penalty))
        if not same_matrix(penalty, expected):
            raise ValueError(
                "terminal penalty must agree with the fitted layout and fitted lambdas"
            )
        if self.smoothing is None and exact_face_components:
            raise ValueError("an exact coefficient face requires a smoothing result")
        if self.smoothing is not None:
            if not isinstance(self.smoothing, DistributionalEFSResult):
                raise TypeError("smoothing must be DistributionalEFSResult")
            if self.shape_fit is not None and self.shape_fit.applied:
                if not np.array_equal(
                    self.shape_fit.unconstrained_coefficients,
                    self.smoothing.terminal_fit.coefficients,
                ):
                    raise ValueError(
                        "a shape-constrained fit must refit the accepted terminal EFS fit"
                    )
            elif self.smoothing.terminal_fit is not self.solver_result:
                raise ValueError("solver result must be the accepted terminal EFS fit")
            if dict(self.smoothing.lambdas) != dict(lambdas):
                raise ValueError("smoothing and fitted lambdas must agree")
            if any(
                fit.family_likelihood_plan_identifier != self.family_likelihood_plan_identifier
                for fit in self.smoothing.coefficient_fits
            ):
                raise ValueError("every EFS coefficient fit must identify the fitted root plan")
        if not isinstance(self.inference, JointInference):
            raise TypeError("inference must be JointInference")
        if not isinstance(self.null_model, CompactNullModel):
            raise TypeError("null_model must be CompactNullModel")
        if (
            self.null_model.weight_contract != self.weight_contract
            or self.null_model.weight_provenance != self.weight_provenance
            or self.null_model.family_likelihood_plan_identifier
            != self.family_likelihood_plan_identifier
        ):
            raise ValueError("null metadata must agree with canonical likelihood state")
        if not isinstance(self.result, DistributionalFitResult):
            raise TypeError("result must be DistributionalFitResult")
        if self.result.exact_face_components != exact_face_components:
            raise ValueError("compact and solver exact-face components must agree")
        if not np.array_equal(self.result.coefficients, self.solver_result.coefficients):
            raise ValueError("compact and solver coefficients must agree")
        shared = self.shared_noise
        errors = kept(self.inference, "covariance") if shared is None else shared.errors
        if not same_matrix(kept(self.result, "covariance"), errors):
            raise ValueError("compact and inference covariance must agree")
        if self.result.rank != self.inference.rank:
            raise ValueError("compact and inference rank must agree")
        if self.hand_edit is not None:
            if not isinstance(self.hand_edit, HandEdit):
                raise TypeError("hand_edit must be HandEdit or None")
            check_hand_edit(self.hand_edit, self.layout, self.result.coefficients)
        if self.result.null_objective != self.null_model.objective:
            raise ValueError("compact fit and null objective must agree")
        if self.retained_rows is not None and not isinstance(
            self.retained_rows, DistributionalRowState
        ):
            raise TypeError("retained_rows must be DistributionalRowState or None")
        if self.retained_rows is not None:
            retained_weights = self.retained_rows.likelihood_weights
            if (
                retained_weights.provenance != self.weight_provenance
                or retained_weights.digest != self.weight_provenance.root_digest
            ):
                raise ValueError("retained rows must own the canonical root weight carrier")
        if self.weight_provenance.retained_count != self.layout.predictors[0].design.n:
            raise ValueError("weight provenance must match the retained layout rows")
        object.__setattr__(self, "predictor_templates", templates)
        object.__setattr__(self, "compiled_predictors", compiled)
        object.__setattr__(self, "lambdas", lambdas)
        object.__setattr__(self, "requested_n_bins", requested_n_bins)
        object.__setattr__(self, "requested_chunk_size", requested_chunk_size)
        object.__setattr__(self, "exact_face_components", exact_face_components)


def _compact_null(null: JointNullModel) -> CompactNullModel:
    link_types = {
        name: f"{type(link).__module__}.{type(link).__qualname__}"
        for name, link in null.parameter_links.items()
    }
    offset_semantics = {
        name: ("zero_offset" if not np.any(values != 0.0) else "nonzero_training_offset")
        for name, values in null.offsets.items()
    }
    return CompactNullModel(
        family_config=null.family_config,
        parameter_names=null.parameter_names,
        link_types=link_types,
        offset_semantics=offset_semantics,
        weight_contract=null.weight_contract,
        weight_provenance=null.weight_provenance,
        family_likelihood_plan_identifier=null.result.family_likelihood_plan_identifier,
        n_observations=null.n_observations,
        weight_sum=null.weight_sum,
        coefficients=null.result.coefficients,
        objective=null.objective,
        log_likelihood=null.result.log_likelihood,
        converged=null.converged,
        convergence_reason=null.convergence_reason,
        rank=null.result.terminal_rank.rank,
        curvature_telemetry=null.curvature_telemetry,
    )


def _block_coefficients_estimable(solver_result: DenseSolverResult, block: slice) -> bool:
    """Whether the fit estimated every coefficient of ``block`` within the face it kept.

    A fit whose REML removed a term's penalized range (a random effect, or a
    smooth's wiggle) through an exact coefficient face holds those directions
    fixed, and the lifted terminal decomposition puts the face constraints in
    its null space. A fixed direction is determined, not unidentified, so on a
    face each coefficient is read as the functional ``null_basis[j] @ z`` of the
    reduced coordinates ``z``, judged by the reduced decomposition's own
    estimability decision: a coefficient the face fixes completely is the zero
    functional and passes, and one it fixes only partly (a smooth's wiggle) is
    judged by the part left free. No rank is recomputed.
    """
    face = solver_result.coefficient_face
    if face is None:
        estimable = kept(solver_result, "terminal_rank").coefficient_estimable()
        return bool(estimable[block].all())
    reduced = kept(solver_result, "terminal_reduced_rank")
    return reduced.rank == reduced.width or all(
        reduced.is_estimable(face.null_basis[j]) for j in range(block.start, block.stop)
    )


#: Maximum excess variance share (``mean / theta``) for a row moved by other size terms to count as Poisson.
_NO_SPREAD = 0.05


def _limit_row_disclosure(
    family: LimitRowDisclosingFamily,
    solver_result: DenseSolverResult,
    likelihood_plan: FamilyLikelihoodPlan,
    layout: StackedLayout,
) -> str | None:
    """Disclose rows at a parameter's limit when they leave its coefficients unidentified.

    The family counts the rows its kernel treats as at the limit, where the
    parameter has no expected information, and names the parameter. That count
    alone proves nothing: the other rows may identify every direction. The
    fit's own terminal rank decision says which coefficients are estimable (see
    ``_block_coefficients_estimable``: ``solver_result.terminal_rank``, the
    shared rank policy on the final penalized curvature, or within the retained
    face when REML removed a penalized range, such as a random effect or a
    smooth's wiggle), and a parameter is unidentified when one of its
    coefficients is not: a nonsingular information matrix is
    the condition for local identification (Rothenberg, *Econometrica* 39(3),
    1971). No information is evaluated here, and a coefficient the fit's rank
    policy treats as estimable is not disclosed, however small its
    information. Nor is the null direction attributed to the limit rows: a
    block singular by construction (nested factors, or a level term beside
    its own factor smooth) is disclosed whenever any row is at the limit.
    A constant parameter is offered as the remedy when the intercept
    column alone carries data curvature, read from the fit's terminal data
    curvature, and the parameter has terms to drop; one that is already
    constant leaves only the alternative family. Without an intercept the fit
    holds no curvature for a constant it never estimated, so the offer is
    unchecked: made when some row is off the limit, though rows the offset pins
    (a factor's base level) never reach it, and withheld only when every row
    is at the limit. The alternative family is suggested only when every row is there.
    """
    theta = solver_result.theta
    index, n_limit = family.limit_row_count(theta, likelihood_plan)
    state = next(state for state in layout.predictors if state.parameter_index == index)
    block = state.coefficient_slice
    # Directions without an estimate at an unbounded limit, before the kernel saturates.
    _, columns, lost = layout.without_estimate(state)
    if ended := bool(columns.size):
        # Judge row by row: other size coefficients can keep a row well away from the limit.
        others = np.ones(layout.n_coefficients)
        others[columns] = 0.0
        if state.intercept_index is not None:
            others[state.intercept_index] = 0.0
        rows = rows_moved(state, lost)
        spread = np.where(predictor_values(state, others[block]) == 0.0, 1.0, _NO_SPREAD)
        # A size below its mean is on the way to 0, not at the Poisson limit.
        n_limit = int(np.count_nonzero(rows & (theta[:, 0] < spread * theta[:, index])))
    if n_limit == 0 or not ended and _block_coefficients_estimable(solver_result, block):
        return None
    if state.intercept_index is None:
        constant_offered = n_limit < len(theta)
    else:
        constant_offered = bool(
            solver_result.terminal_data_curvature[state.intercept_index, state.intercept_index]
            > 0.0
        )
    # A parameter without terms is already constant: dropping its terms is no remedy.
    has_terms = state.coefficient_slice.stop - state.coefficient_slice.start > (
        0 if state.intercept_index is None else 1
    )
    offset_varies = bool(state.offset.size and np.any(state.offset != state.offset.flat[0]))
    return family.limit_row_disclosure(
        n_limit, len(theta), constant_offered and has_terms, offset_varies
    )


def _wall_disclosure(
    family: WallDisclosingFamily,
    solver_result: DenseSolverResult,
    layout: StackedLayout,
) -> str | None:
    """Disclose the rows a fit pressed against a wall of a bounded parameter.

    A bounded link reaches a wall only as its linear predictor runs to
    infinity, so a fit pressed against one has no finite optimum: the
    likelihood keeps rising along a direction of recession after the stopping
    rule sees no progress, and more iterations keep moving the estimate
    (Correia, Guimarães and Zylkin, arXiv:1903.01633; the refitting check for
    infinite estimates of Kosmidis et al., described in arXiv:2610.09951). The
    solver continues any fit stopped with a row near a wall still moving
    towards it, and one more Newton step from the stop, in the fit's own
    coefficient subspace, then tells the two apart: in the link's exponential
    tail it carries a row the data press outward by ``PRESSED_STEP`` or more
    however close the row already is, while at a finite optimum it vanishes.
    A direction the terminal rank decision dropped has no resolved curvature,
    so the step cannot move along it. Such a direction, unless it lies in the
    shape only on round-off or the shape design itself nearly cancels it,
    presses the rows it carries outward when the terminal score along it is
    resolved and points that way. Neither test resolves a clipped row, so the
    last float before the wall identifies it at any slope. The family says
    what this means for its functionals, whatever put the row there, and
    whether the shape's curvature is lost there, along a dropped direction or
    under a step that still presses the row. An unfinished fit's pressed rows are unsettled.
    """
    decision = _wall_decision(family, solver_result, layout)
    return None if decision is None else _wall_message(family, decision)


def _wall_message(
    family: WallDisclosingFamily, decision: WallDecision, **settled: Any
) -> str | None:
    """Return the family's wall warning, forwarding ``settled`` and ``lost`` when accepted."""
    taken = signature(family.wall_disclosure).parameters
    if not decision.settled and "settled" in taken:
        settled["settled"] = False
    if "lost" in taken:
        settled["lost"] = decision.lost
    return family.wall_disclosure(
        decision.pressed,
        decision.clipped,
        decision.n_rows,
        unresolved=decision.unresolved,
        **settled,
    )


def _wall_decision(
    family: WallDisclosingFamily,
    solver_result: DenseSolverResult,
    layout: StackedLayout,
    counts: NDArray | None = None,
) -> WallDecision | None:
    """Count the pressed and clipped rows at each wall, by the tests ``_wall_disclosure`` states.

    Returns ``None`` when no row lies within the link's tail of a wall. ``counts`` gives each
    row's weight in the reported counts, defaulting to 1 per row.
    """
    if (found := rows_at_walls(family, solver_result, layout)) is None:
        return None
    rows, pressed, clipped, unresolved = found
    each = np.ones(rows.state.design.n) if counts is None else counts

    def ends(at: NDArray[np.bool_]) -> tuple[int, int]:
        return int(each[at & ~rows.upper_side].sum()), int(each[at & rows.upper_side].sum())

    return WallDecision(
        pressed=ends(pressed),
        clipped=ends(clipped),
        n_rows=int(each.sum()),
        unresolved=bool(unresolved.any()),
        settled=bool(solver_result.converged),
        lost=ends(unresolved),
    )


def rows_at_walls(
    family: WallDisclosingFamily, solver_result: DenseSolverResult, layout: StackedLayout
) -> tuple[WallRows, NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]] | None:
    """Return ``(wall_rows, pressed, clipped, unresolved)`` underlying :func:`_wall_decision`, or ``None`` when no row nears a wall."""
    rows = wall_rows(family, layout, solver_result.coefficients, solver_result.theta)
    if rows is None:
        return None
    score = solver_result.terminal_score
    step = outward_step(rows, solver_result.solve_terminal(score))
    pressed = step * rows.tail_rate >= PRESSED_STEP
    # On a slow link (such as cauchit) the value nears an end more slowly than by a factor of e
    # per unit, so the error is scaled into those units; on other links it counts as it is.
    errors = held_errors(solver_result, layout, rows.state) * np.minimum(rows.tail_rate, 1.0)
    pressed |= errors > HELD_AT_A_LIMIT
    face = solver_result.coefficient_face
    rank = kept(solver_result, "terminal_rank")
    if face is None:
        dropped = rank.null_basis()
    else:
        reduced = kept(solver_result, "terminal_reduced_rank")
        dropped = kept(face, "null_basis") @ reduced.null_basis()
    last = np.where(
        rows.upper_side,
        np.nextafter(rows.upper, rows.lower),
        np.nextafter(rows.lower, rows.upper),
    )
    clipped = rows.near & (rows.values == last)
    unresolved = np.zeros_like(clipped)
    resolution = len(score) * UNIT_ROUNDOFF
    threshold = np.sqrt(UNIT_ROUNDOFF)
    column_scale = rank.column_scale
    column_norms = None
    for direction in dropped.T:
        # the direction in the rank decision's equilibrated coordinates; a column with no
        # curvature at all counts at face value
        equilibrated = np.where(column_scale > 0.0, column_scale * direction, direction)
        shape_part = equilibrated[rows.coefficients]
        if float(shape_part @ shape_part) <= threshold * float(equilibrated @ equilibrated):
            continue  # another predictor's direction, in the shape only on round-off
        move = outward_step(rows, direction)
        if column_norms is None:
            execution = PredictorExecutionPlan(
                rows.state.design, rows.state.intercept_index is not None
            )
            column_norms = np.diag(execution.diagonal_moment(np.ones(rows.state.design.n)))
        # a direction whose columns nearly cancel in the rows is a near-collinear design
        # direction, dropped for the design's sake rather than the link's
        spread = float(direction[rows.state.coefficient_slice] ** 2 @ column_norms)
        if float(move @ move) <= threshold * spread:
            continue
        carried = np.abs(move) > resolution * float(np.max(np.abs(move)))
        unresolved |= clipped & carried
        slope = float(direction @ score)
        if abs(slope) > resolution * float(np.abs(direction) @ np.abs(score)):
            pressed |= carried & (np.sign(slope) * move > 0.0)
        elif getattr(family, "vanishes_at_walls", False):
            pressed |= carried  # Dropped from the fit at the wall together with its score.
    # a clipped row the step still presses has a link derivative left but its shape is
    # held by rounding, so the shape's standard errors are not reliable there either
    unresolved |= pressed & clipped
    return rows, pressed & rows.near & ~clipped, clipped, unresolved


#: Link-scale standard-error threshold above which a ``fit_reml``-held predictor near an end of
#: its bounded range counts as at that end (scaled down on slower links such as cauchit).
HELD_AT_A_LIMIT = 30.0


def held_errors(
    result: DenseSolverResult, layout: StackedLayout, state: PredictorState
) -> NDArray[np.float64]:
    """Return each row's link-scale standard error for the ``fit_reml``-held part of ``state``.

    Held columns (``layout.held``) have their terminal score cancelled by the LAML tilt, so the
    last Newton step cannot detect a diverging boundary direction. Callers compare these errors
    against ``HELD_AT_A_LIMIT`` only where a bounded parameter sits near an end of its range; a
    large error in the middle of the range (such as under small case weights) means no limit, and
    parameters without an upper end are judged in ``informed``.
    """
    own, spread = state.coefficient_slice, np.zeros(state.design.n)
    if held := [at for at in layout.held if own.start <= at < own.stop]:
        unit = np.equal.outer(np.arange(len(result.coefficients)), held).astype(np.float64)
        covariance = result.solve_terminal(unit)[held]
        # Equilibrate to a unit diagonal before eigh: columns in large units (e.g. timestamps)
        # can have variances 1e-20 of the others and otherwise lose their small-scale directions.
        size = np.sqrt(np.maximum(covariance.diagonal(), np.finfo(np.float64).tiny))
        values, axes = np.linalg.eigh(covariance / np.outer(size, size))
        for root in (unit[own] @ (size[:, None] * axes * np.sqrt(np.maximum(values, 0.0)))).T:
            spread += predictor_values(state, root) ** 2
    return np.sqrt(spread)


#: Thresholds (multiples of ``scale_floor``) for warning about a floor-bound or floor-bent scale.
#: A constant scale is unaffected unless held at the floor; a varying scale uses
#: ``log(scale - scale_floor)``, which bends well above the floor.
_HELD_SCALE, _BENT_SCALE = 1.0001, 2.5
#: Tolerance below the maximum zero-scatter log-likelihood gain in ``-log(scale)`` (for a normal
#: law, the squared ratio of spread to scale) allowed for where the solver stopped.
_NO_SCATTER = 1e-6


def _floor_note(
    family: DistributionalFamily,
    solver_result: DenseSolverResult,
    layout: StackedLayout,
    response: NDArray,
    plan: FamilyLikelihoodPlan,
    told: NDArray[np.bool_],
) -> tuple[str | None, NDArray[np.bool_]]:
    """Return ``(warning, rows)`` where fitted scales sit at or near ``scale_floor``, or ``(None, empty)``.

    Returns ``None`` when the family sets ``floor_note = False``. When only some rows are near
    the floor, excludes rows already in ``told`` and rows whose shared fitted law shows no
    scatter around its centre, where a smaller ``scale_floor`` would change nothing.
    """
    theta, rows = solver_result.theta, np.zeros(len(told), dtype=np.bool_)
    if theta is None or not getattr(getattr(family, "base", family), "floor_note", True):
        return None, rows
    for state in layout.predictors:
        if not isinstance(state.link, LowerBoundedLogLink):
            continue
        if "scale" not in (family.parameters[state.parameter_index].role, state.name):
            continue
        scale, floor = theta[:, state.parameter_index], state.link.floor
        varies = np.ptp(scale) > 1e-6 * floor  # Non-constant beyond float rounding.
        reach = _BENT_SCALE if varies else _HELD_SCALE
        rows = scale < floor * reach
        if not rows.all() and (rows := rows & ~told).any():
            # A row at its law's centre gains one unit of log-likelihood per unit of -log(scale).
            at = np.flatnonzero(rows)
            score = family.evaluate_natural(
                response[at], theta[at], plan.take(at), derivative_order=1
            ).score
            assert score is not None
            gain = -score[:, state.parameter_index] * scale[at]
            most = _row_multiplier(plan.weights)[at] * (gain != 0.0)
            # Over the rows that share a fitted law: alone, a row near the centre shows no scatter.
            its = np.unique(theta[at], axis=0, return_inverse=True)[1].ravel()
            gain, most = (np.bincount(its, each)[its] for each in (gain, most))
            rows[at] = gain < (1.0 - _NO_SCATTER) * most
        if rows.any():
            return (
                f"{family_label(family)}: smallest fitted {state.name} is {scale[rows].min():.4g}; "
                f"{np.count_nonzero(rows)} of {len(scale)} rows sit "
                f"{f'under {reach} times' if varies else 'at'} "
                f"scale_floor={floor:g}. This lower limit can flatten the {state.name} and "
                "widen standard errors. Refit with a smaller scale_floor and compare."
            ), rows
    return None, rows


def _face_functional(
    face: Any,
    dense_basis: NDArray[np.float64] | None,
    index: int,
    n_coefficients: int,
) -> NDArray[np.float64]:
    """Row ``index`` of a face basis as a reduced-coordinate functional."""
    if dense_basis is not None:
        return dense_basis[index]
    unit = np.zeros(n_coefficients, dtype=np.float64)
    unit[index] = 1.0
    return face.reduce_vector(unit)


def _orth_columns(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return an orthonormal basis for the nonzero column span of ``mat``."""
    if mat.shape[0] == 0 or mat.shape[1] == 0:
        return np.empty((mat.shape[0], 0), dtype=np.float64)
    col_norms = np.linalg.norm(mat, axis=0)
    nonzero = col_norms > 0.0
    if not np.any(nonzero):
        return np.empty((mat.shape[0], 0), dtype=np.float64)
    mat_norm = mat[:, nonzero] / col_norms[nonzero]
    u, s, _ = np.linalg.svd(mat_norm, full_matrices=False)
    tol = max(mat_norm.shape) * float(np.finfo(np.float64).eps) * float(s[0])
    return u[:, s > tol]


def _row_normalized_right_null(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return an orthonormal right-nullspace basis for the nonzero rows of ``mat``."""
    cols = mat.shape[1]
    if cols == 0:
        return np.empty((0, 0), dtype=np.float64)
    if mat.shape[0] == 0:
        return np.eye(cols, dtype=np.float64)
    row_norms = np.linalg.norm(mat, axis=1)
    nonzero = row_norms > 0.0
    if not np.any(nonzero):
        return np.eye(cols, dtype=np.float64)
    mat_norm = mat[nonzero] / row_norms[nonzero, None]
    _, s, vt = np.linalg.svd(mat_norm, full_matrices=True)
    tol = max(mat_norm.shape) * float(np.finfo(np.float64).eps) * float(s[0])
    eliminated = int(np.count_nonzero(s > tol))
    return vt[eliminated:].T


def _face_dropped_coordinates(
    face: Any,
    rank: Any,
    published: NDArray[np.float64],
    cov_diag: NDArray[np.float64],
    skip: NDArray[np.bool_],
    n_coefficients: int,
) -> NDArray[np.bool_]:
    """Select nonzero full coordinates whose published covariance dropped a rank direction on a face.

    Zero-SE unestimable coordinates (found before ``published``/``skip`` filtering) account for
    the nullspace directions they pin; remaining uneliminated null directions are tested using
    the rank policy's separate structural and equilibrated estimability rules.
    """
    candidates = (published != 0.0) & ~skip
    if not np.any(candidates):
        return np.zeros(n_coefficients, dtype=bool)
    basis = kept(face, "null_basis")
    dense_basis = basis if isinstance(basis, np.ndarray) else None
    zero_unestimable = np.zeros(n_coefficients, dtype=bool)
    for index in np.flatnonzero(cov_diag == 0.0):
        if not rank.is_estimable(_face_functional(face, dense_basis, int(index), n_coefficients)):
            zero_unestimable[index] = True
    selected = zero_unestimable & candidates
    remaining_candidates = candidates & ~zero_unestimable
    if not np.any(remaining_candidates):
        return selected
    if not np.any(zero_unestimable):
        for index in np.flatnonzero(remaining_candidates):
            functional = _face_functional(face, dense_basis, int(index), n_coefficients)
            if not rank.is_estimable(functional):
                selected[index] = True
        return selected
    q_null = np.asarray(rank.null_basis(), dtype=np.float64)
    if q_null.shape[1] == 0:
        return selected
    if dense_basis is not None:
        lifted = dense_basis @ q_null
    else:
        lifted = np.column_stack(
            [face.lift_vector(q_null[:, col]) for col in range(q_null.shape[1])]
        )
    q_rem = q_null @ _row_normalized_right_null(lifted[zero_unestimable, :])
    k_rem = q_rem.shape[1]
    if k_rem == 0:
        return selected
    col_scale = np.asarray(rank.column_scale, dtype=np.float64)
    scaled = col_scale > 0.0
    structural = ~scaled
    v_struct = (
        _row_normalized_right_null(q_rem[scaled, :])
        if np.any(structural)
        else np.empty((k_rem, 0), dtype=np.float64)
    )
    u_pure_struct = (
        _orth_columns(q_rem[structural, :] @ v_struct)
        if v_struct.shape[1] > 0
        else np.empty((int(np.count_nonzero(structural)), 0), dtype=np.float64)
    )
    v_scaled = (
        _row_normalized_right_null(q_rem[structural, :])
        if np.any(scaled)
        else np.empty((k_rem, 0), dtype=np.float64)
    )
    if v_scaled.shape[1] > 0:
        q_ps = q_rem[scaled, :] @ v_scaled
        eq_ps, _ = _scaled_coordinate_columns(q_ps, col_scale[scaled], inverse=False)
        u_pure_scaled = _orth_columns(eq_ps)
    else:
        u_pure_scaled = np.empty((int(np.count_nonzero(scaled)), 0), dtype=np.float64)
    if v_struct.shape[1] + v_scaled.shape[1] < k_rem:
        v_known = np.hstack([v_struct, v_scaled])
        q_mixed = q_rem @ _row_normalized_right_null(v_known.T)
        u_mixed_raw = _orth_columns(q_mixed)
        default_scale = float(np.median(col_scale[scaled])) if np.any(scaled) else 1.0
        mixed_scale = np.where(scaled, col_scale, default_scale)
        eq_mixed, _ = _scaled_coordinate_columns(q_mixed, mixed_scale, inverse=False)
        u_mixed_eq = _orth_columns(eq_mixed)
    else:
        u_mixed_raw = np.empty((q_rem.shape[0], 0), dtype=np.float64)
        u_mixed_eq = np.empty((q_rem.shape[0], 0), dtype=np.float64)
        mixed_scale = col_scale
    for index in np.flatnonzero(remaining_candidates):
        functional = _face_functional(face, dense_basis, int(index), n_coefficients)
        if rank.is_estimable(functional):
            continue
        max_f = float(np.max(np.abs(functional), initial=0.0))
        if max_f == 0.0:
            continue
        f_unit = functional / max_f
        f_unit_norm = float(np.linalg.norm(f_unit))
        if (
            u_pure_struct.shape[1] > 0
            and float(np.linalg.norm(f_unit[structural] @ u_pure_struct))
            > SHARED_RANK_POLICY.factor_rcond * f_unit_norm
        ):
            selected[index] = True
            continue
        if u_pure_scaled.shape[1] > 0:
            scaled_f, _ = _scaled_coordinate_columns(functional[scaled, None], col_scale[scaled])
            sf_vec = scaled_f[:, 0]
            sf_norm = float(np.linalg.norm(sf_vec))
            if (
                sf_norm > 0.0
                and float(np.linalg.norm(sf_vec @ u_pure_scaled))
                > SHARED_RANK_POLICY.factor_rcond * sf_norm
            ):
                selected[index] = True
                continue
        if u_mixed_raw.shape[1] > 0:
            if (
                float(np.linalg.norm(f_unit @ u_mixed_raw))
                > SHARED_RANK_POLICY.factor_rcond * f_unit_norm
            ):
                selected[index] = True
                continue
            mixed_f, _ = _scaled_coordinate_columns(functional[:, None], mixed_scale)
            mf_vec = mixed_f[:, 0]
            mf_norm = float(np.linalg.norm(mf_vec))
            if (
                mf_norm > 0.0
                and float(np.linalg.norm(mf_vec @ u_mixed_eq))
                > SHARED_RANK_POLICY.factor_rcond * mf_norm
            ):
                selected[index] = True
    return selected


def _dropped_direction_disclosure(
    family: DistributionalFamily,
    solver_result: DenseSolverResult,
    layout: StackedLayout,
    *,
    excluded: NDArray[np.bool_] | None = None,
    covariance: Matrix | None = None,
    covariance_source: DenseSolverResult | None = None,
) -> str | None:
    """Disclose nonzero coefficients whose published covariance dropped a rank direction.

    Reads the rank decomposition behind the published covariance (``covariance_source``,
    defaulting to ``solver_result``), skips ``excluded`` boundary-disclosed coordinates,
    and delegates exact-face selection to ``_face_dropped_coordinates``. Zero-SE wording
    follows the published covariance diagonal.
    """
    source = solver_result if covariance_source is None else covariance_source
    face = source.coefficient_face
    rank = kept(source, "terminal_rank" if face is None else "terminal_reduced_rank")
    if rank is None or rank.rank >= rank.width:
        return None
    published = solver_result.coefficients
    skip = np.zeros(layout.n_coefficients, dtype=bool) if excluded is None else excluded
    if covariance is not None:
        cov_diag = np.asarray(covariance.diagonal(), dtype=np.float64)
    elif hasattr(source, "terminal_pseudo_inverse"):
        cov_diag = np.asarray(source.terminal_pseudo_inverse().diagonal(), dtype=np.float64)
    else:
        cov_diag = np.diag(
            np.asarray(kept(source, "terminal_rank").pseudo_inverse(), dtype=np.float64)
        )
    if face is None:
        aliases = (
            np.zeros(rank.width, dtype=bool)
            if rank.structural_aliases is None
            else np.asarray(rank.structural_aliases, dtype=bool)
        )
        representative = int(np.count_nonzero(aliases)) == rank.width - rank.rank
        loaded = aliases if representative else ~rank.coefficient_estimable()
        selected = loaded & (published != 0.0) & ~skip
    else:
        selected = _face_dropped_coordinates(
            face, rank, published, cov_diag, skip, layout.n_coefficients
        )
    if not np.any(selected):
        return None
    names = tuple(layout.coefficient_names[i] for i in np.flatnonzero(selected))
    if covariance_source is not None:
        return lss_settled_by_rule_message(family_label(family), names)
    zero_se = bool(np.all(cov_diag[selected] == 0.0))
    return lss_dropped_direction_message(family_label(family), names, zero_se=zero_se)


def _separated(layout: StackedLayout, predictors: Sequence[CompiledPredictor]) -> NDArray[np.bool_]:
    """Return a boolean mask of coefficients without a finite estimate from the separation scan."""
    from superglm.model.separated_levels import separated_coefficients

    named = np.zeros(layout.n_coefficients, dtype=bool)
    for state, predictor in zip(layout.predictors, predictors, strict=True):
        terms: Any = predictor.compiled
        flags = separated_coefficients(terms.groups, terms.specs, terms.interaction_specs)
        if flags is not None:
            end = state.coefficient_slice.stop
            named[end - len(flags) + 1 : end] = flags[:-1]
            if state.intercept_index is not None:
                named[state.intercept_index] = flags[-1]
    return named


def _counted(
    family: DistributionalFamily,
    layout: StackedLayout,
    predictors: Sequence[CompiledPredictor],
    lambdas: Mapping[str, float],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Return ``undetermined.counted_directions`` across predictors in full layout coordinates.

    In a :class:`Hurdle` model, zero responses inform only the final zero-probability predictor,
    so a level with no positive responses adds no EDF to the positive-outcome predictors.
    """
    from superglm.distributional.families.zeros import Hurdle
    from superglm.inference.prediction_errors import LinkPredictor
    from superglm.inference.undetermined import counted_directions

    ways, parts = [], []
    told = -1 if isinstance(family, Hurdle) else 0
    for state, predictor in list(zip(layout.predictors, predictors, strict=True))[told:]:
        own = state.coefficient_slice
        named = zip(predictor.penalties, state.penalties, strict=True)
        smoothing = {its.name: lambdas[full.name] for its, full in named}
        reader = LinkPredictor(predictor, state, np.zeros(own.stop - own.start))
        if found := counted_directions(reader, smoothing, predictor.penalties):
            for its, blocks in zip((found[0], found[1].T), (ways, parts), strict=True):
                blocks.append(np.zeros((layout.n_coefficients, its.shape[1])))
                blocks[-1][own] = its
    return (np.hstack(ways), np.hstack(parts).T) if ways else None


def _curvature_disclosures(
    family: DistributionalFamily,
    solver_result: DenseSolverResult,
    response: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    layout: StackedLayout | None = None,
    *,
    covariance: Matrix | None = None,
    covariance_source: DenseSolverResult | None = None,
) -> tuple[str, ...]:
    """Build the diagnostic warnings recorded in ``result_.warnings`` for a finished fit.

    Discloses nearest-semidefinite curvature fallbacks, Fisher fallbacks on
    families with ``diagnoses_any_curvature_fallback``, family-specific
    repeated-curvature diagnoses, limit-row disclosures
    (:class:`LimitRowDisclosingFamily`), bounded-link wall disclosures
    (:class:`WallDisclosingFamily`), and nonzero coefficients dropped by the
    terminal rank without a kept reduced refit. Never fails the finished fit.
    """
    return _disclosures(
        family,
        solver_result,
        response,
        likelihood_plan,
        layout,
        covariance=covariance,
        covariance_source=covariance_source,
    )[0]


def _disclosures(
    family: DistributionalFamily,
    solver_result: DenseSolverResult,
    response: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    layout: StackedLayout | None = None,
    *,
    covariance: Matrix | None = None,
    covariance_source: DenseSolverResult | None = None,
    separated: NDArray[np.bool_] | None = None,
    search_rejected: bool = False,
) -> tuple[tuple[str, ...], WallDecision | None, dict[str, str]]:
    """Return curvature and wall disclosures, the wall decision behind the last, and named notes.

    Named notes hold ``limit_note`` and ``floor_note`` when present. Coefficients marked in
    ``separated`` are omitted from the dropped-direction warning. When ``search_rejected`` is
    ``True`` (the smoothing search stopped without an acceptable step), the family's failure
    diagnosis is requested as for an unconverged coefficient fit.
    """
    telemetry = solver_result.terminal_curvature
    theta = None if layout is None else solver_result.theta
    messages: list[str] = []
    notes: dict[str, str] = {}
    said = 0  # How many of the messages are the family's own, about the rows it called.
    wall: WallDecision | None = None
    # What has no estimate, by parameter. A separation warning already names levels with no
    # interior data.
    ended, spreads, limited = [], [], getattr(family, "limited_rows", None)
    lost = called = np.zeros((len(response), 1), dtype=np.bool_)
    if layout is not None and theta is not None:
        ended = [(state, *layout.without_estimate(state, separated)) for state in layout.predictors]
        lost = np.column_stack([rows_moved(state, ways) for state, _, _, ways in ended])
        called = lost & (limited is not None and limited(theta, response, likelihood_plan))
        pairs = zip(layout.predictors[1:], family.parameters[1:], strict=True)
        spreads = [state for state, parameter in pairs if is_spread(parameter)]

    def named(rows: NDArray[np.bool_], *states: PredictorState) -> list[str]:
        assert layout is not None
        found = (layout.without_estimate(state, separated, rows)[0] for state in states)
        return [name for names in found for name in names]

    limit_notes = getattr(family, "limit_notes", None)
    if limit_notes is not None and theta is not None:
        # Pass only rows where the first parameter is also at a law limit (``called[:, 0]``),
        # leaving a scale sitting on ``scale_floor`` on its own to ``_floor_note``.
        own: dict[str, Any] = {}
        if limited is not None and layout is not None:
            own = {"lost": called, "names": named(called[:, 0], layout.predictors[0], *spreads)}
        fitted = solver_result.log_likelihood
        try:
            messages.extend(limit_notes(theta, response, likelihood_plan, fitted, **own))
        except Exception:  # noqa: BLE001 - a failed disclosure must not fail the fit
            pass
        if own and messages:
            notes["limit_note"], said = " ".join(messages), len(messages)
    projected = telemetry.actual_source == "nearest_semidefinite"
    used_to_refuse = telemetry.fallback_count > 0 and getattr(
        family, "diagnoses_any_curvature_fallback", False
    )
    if projected:
        messages.append(lss_semidefinite_curvature_message(family_label(family)))
    elif used_to_refuse and telemetry.actual_source == "fisher":
        messages.append(lss_fisher_curvature_message(family_label(family)))
    # A failed coefficient fit also benefits from the family's existing
    # diagnosis (e.g. an unbounded concentration), even before a fallback.
    diagnosed = projected or used_to_refuse or not solver_result.converged or search_rejected
    if (
        diagnosed
        and plan_observation(likelihood_plan).is_complete
        and isinstance(family, FitFailureDiagnosingFamily)
    ):
        weights = likelihood_plan.weights
        # The diagnosis reads the supplied rows at their input positions.
        supplied = np.zeros(
            (weights.provenance.original_count, *response_spec(family).shape), dtype=np.float64
        )
        supplied[weights.input_positions] = response
        try:
            diagnosis = family.diagnose_repeated_curvature_failure(supplied, weights)
        except Exception:  # noqa: BLE001 - a failed diagnosis must not fail the fit
            diagnosis = None
        if isinstance(diagnosis, Exception) and str(diagnosis):
            messages.append(str(diagnosis))
    # Wall disclosures from the unconstrained fit whose covariance supplies the reported errors.
    behind: list[str] = []
    excluded = None if layout is None else np.zeros(layout.n_coefficients, dtype=bool)
    if excluded is not None and separated is not None:
        excluded |= separated
    if (
        isinstance(family, LimitRowDisclosingFamily)
        and solver_result.theta is not None
        and layout is not None
    ):
        try:
            message = _limit_row_disclosure(family, solver_result, likelihood_plan, layout)
        except Exception:  # noqa: BLE001 - a failed disclosure must not fail the fit
            message = None
        if message:
            messages.append(message)
            try:
                index, _ = family.limit_row_count(solver_result.theta, likelihood_plan)
                state = next(s for s in layout.predictors if s.parameter_index == index)
                assert excluded is not None
                excluded[state.coefficient_slice] = True
            except Exception:  # noqa: BLE001 - a failed lookup must not fail the fit
                pass
    # A zero family's leading parameters belong to its base family, so check the base wall first;
    # the returned WallDecision belongs to the outer family.
    laws = (getattr(family, "base", None), family)
    for law, fit in itertools.product(laws, filter(None, (covariance_source, solver_result))):
        if not isinstance(law, WallDisclosingFamily) or fit.theta is None or layout is None:
            continue
        wall = None
        try:
            read, inside = getattr(law, "counted_rows", None), law is not family
            counts = None if read is None else read(response, likelihood_plan)
            wall = _wall_decision(law, fit, layout, counts)
            message = None
            if wall is not None:
                message = _wall_message(law, wall, **({"hurdle": True} if inside else {}))
        except Exception:  # noqa: BLE001 - a failed disclosure must not fail the fit
            message = None
        if message and fit is covariance_source:
            behind.append(message)
        elif message:
            messages.append(message)
            if wall is not None and (any(wall.pressed) or wall.unresolved):
                try:
                    index, _, _ = law.walls()
                    last = index + hasattr(law, "tied_chance")  # Tied: level and slope.
                    assert excluded is not None
                    for state in layout.predictors:
                        if index <= state.parameter_index <= last:
                            excluded[state.coefficient_slice] = True
                except Exception:  # noqa: BLE001 - a failed lookup must not fail the fit
                    pass
    if layout is not None and (tie := limited_slope(family, layout)):
        # Constant slope held at slope_limit by the solver; report it instead of a generic drop.
        if abs(solver_result.coefficients[tie[1]]) == tie[2]:
            messages.append(family.slope_disclosure())
            if excluded is not None:
                excluded[tie[1]] = True
    disclose = getattr(family, "limit_disclosure", None)
    if layout is not None and excluded is not None and theta is not None:
        if 0 in getattr(family, "run_to", ()):
            # Separation warnings already cover count-hurdle levels whose positive counts are
            # all 1. Exclude zero-curvature mean coefficients (including low-weight levels) and,
            # when any fitted mean falls below _UNSEEN, the full mean slice so reference levels
            # (whose dropped direction spans the intercept and other factor levels) are excluded.
            mean = layout.predictors[0].coefficient_slice
            gone = solver_result.terminal_data_curvature.diagonal()[mean] == 0.0
            excluded[mean] |= gone | (theta[:, 0].min() < _UNSEEN)
        for state, names, columns, _ in ended[1:]:
            message = None
            its = family.parameters[state.parameter_index]
            if is_spread(its) or called[:, state.parameter_index].any():
                excluded[columns] = True  # Said below, or in the family's own notes.
            elif names and disclose is not None:
                # Emit the family limit warning instead of generic dropped-direction advice.
                message = disclose(
                    names,
                    parameter=state.name,
                    values=theta[:, state.parameter_index],
                    whole=lost[:, state.parameter_index].all(),
                    theta=theta,
                    y=response,
                    plan=likelihood_plan,
                )
            if message:
                messages.append(message)
            # An empty string means another warning already covers these coefficients;
            # None leaves them to the generic dropped-direction warning.
            if message is not None:
                excluded[columns] = True
        # Emit one warning per cause on its own rows: a disclosure mentioning scale_floor already
        # explains the floor, and a floor sitting above real scatter explains the missing estimate.
        if not any("scale_floor" in message for message in messages[said:]):
            told = called[:, 0]
            note, floored = _floor_note(
                family, solver_result, layout, response, likelihood_plan, told
            )
            if note:
                notes["floor_note"] = note
            if names := named(~(told | floored), *spreads):
                messages.append(lss_no_scatter_message(family_label(family), names))
    if layout is not None:
        try:
            message = _dropped_direction_disclosure(
                family,
                solver_result,
                layout,
                excluded=excluded,
                covariance=covariance,
                covariance_source=covariance_source,
            )
        except Exception:  # noqa: BLE001 - a failed disclosure must not fail the fit
            message = None
        if message:
            messages.append(message)
    messages.extend(lss_rule_free_message(text) for text in behind if text not in messages)
    if covariance_source is not None and not covariance_source.converged:
        messages.append(lss_unfinished_errors_message(family_label(family)))
    return tuple(messages), wall, notes


#: Maximum training rows sampled by ``_score_spread`` to keep evaluation cost bounded on large books.
_SPREAD_ROWS = 1 << 16
#: Variance-ratio threshold above which excess spread is reported (corresponds to ~1.22x narrower intervals).
SPREAD_LIMIT = 1.5
#: Minimum effective curvature row count ``(sum h)^2 / sum h^2`` required before reporting excess spread.
_SPREAD_HELD_BY = 10


def _score_spread(
    layout: StackedLayout, family: DistributionalFamily, kept: DistributionalRowState
) -> tuple[float, ...]:
    """Return per-parameter summed squared score over summed curvature (White 1982, Econometrica 50(1)).

    Equals 1 under a well-specified law; values above 1 indicate average squared-error
    understatement. Returns 1.0 unless the ratio clears 1 by more than 3 log-scale SEs
    and at least ``_SPREAD_HELD_BY`` effective rows support the curvature sum.
    """
    response, eta, theta = kept.response, kept.fitted_eta, kept.fitted_parameters
    plan = family.bind_likelihood(response, kept.likelihood_weights, kept.observation)
    rows = np.arange(len(response))
    if len(rows) > _SPREAD_ROWS:
        rows = np.sort(np.random.default_rng(0).choice(rows, _SPREAD_ROWS, replace=False))
    theta, taken = theta[rows], plan.take(rows)
    natural = family.evaluate_natural(response[rows], theta, taken, derivative_order=2)
    links = tuple(state.link for state in layout.predictors)
    moved = transform_natural_derivatives(natural, eta[rows], links, theta=theta)
    own = [at for at, (one, other) in enumerate(packed_pairs(len(links))) if one == other]
    squares, curvature = moved.score_eta**2, moved.curvature_packed[:, own]
    if layout.lost is not None:
        # Drop rows whose spread has no estimate (such as a single-row or constant-value level),
        # whose collapsing spread would otherwise distort the sums across all predictors.
        for state, parameter in zip(layout.predictors[1:], family.parameters[1:], strict=True):
            if is_spread(parameter, family):
                gone = rows_moved(state, layout.lost[state.coefficient_slice])[rows]
                squares[gone] = curvature[gone] = 0.0
    weight, meaning = taken.weights.values[:, None], taken.weights.provenance.contract.semantics
    if meaning != "prior":
        squares /= weight
    # Treat zero-score / zero-curvature rows (for example fully censored data) as ratio 1.0.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = squares.sum(axis=0) / curvature.sum(axis=0)
        copies = weight if meaning == "frequency" else 1.0
        missed = (squares - ratio * curvature) ** 2 / copies
        noise = np.sqrt(missed.sum(axis=0)) / squares.sum(axis=0)
        held_by = curvature.sum(axis=0) ** 2 / (curvature**2 / copies).sum(axis=0)
        clear = (np.log(np.maximum(ratio, 1.0)) > 3.0 * noise) & (held_by >= _SPREAD_HELD_BY)
    return tuple(np.where(clear, ratio, 1.0).tolist())


def prepare_distributional_fit_state(
    family: DistributionalFamily,
    predictor_templates: Sequence[Predictor],
    compiled_predictors: Sequence[CompiledPredictor],
    layout: StackedLayout,
    lambdas: Mapping[str, float],
    solver_result: DenseSolverResult,
    smoothing: DistributionalEFSResult | None,
    response: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    revision: int,
    retain_rows: bool,
    requested_discrete: bool,
    requested_n_bins: int | Mapping[str, int],
    requested_chunk_size: ChunkSize | None,
    shape_fit: ShapeFit | None = None,
    rule_free: DenseSolverResult | None = None,
    change_points: Placements | None = None,
    shared_noise: JointNoise | None = None,
) -> DistributionalFitState:
    """Finish every terminal calculation before returning a publishable candidate.

    When fit-time shape rules bind, ``rule_free`` is the unconstrained fit at the same smoothing
    parameters; its covariance, information and influence are carried into inference and term
    tests (``compute_joint_inference``).
    """
    if not isinstance(retain_rows, bool):
        raise TypeError("retain_rows must be bool")
    if solver_result.family_likelihood_plan_identifier != likelihood_plan.plan_identifier:
        raise ValueError("solver result must identify the supplied root likelihood plan")
    separated = _separated(layout, compiled_predictors)
    counted = _counted(family, layout, compiled_predictors, lambdas) if separated.any() else None
    inference = compute_joint_inference(layout, solver_result, rule_free=rule_free, counted=counted)
    requested_solver_config = (
        solver_result.config if smoothing is None else smoothing.coefficient_fits[0].config
    )
    # Prepare the null fit's carrier once at this compatibility boundary,
    # rather than on each likelihood evaluation.
    null_plan = likelihood_plan
    if (
        type(family) is GaussianLS
        and type(likelihood_plan) is GaussianLikelihoodPlan
        and likelihood_plan.parameter_independent_carrier is None
    ):
        null_plan = family.bind_likelihood(
            response, likelihood_plan.weights, likelihood_plan.observation
        )
        if null_plan.plan_identifier != likelihood_plan.plan_identifier:
            raise ValueError("null likelihood preparation changed the logical Gaussian plan")
    null = fit_joint_null_model(
        family,
        layout,
        response,
        likelihood_plan=null_plan,
        config=requested_solver_config,
        chunk_size=requested_chunk_size,
    )
    compact_null = _compact_null(null)
    del null_plan
    parameter_names = tuple(state.name for state in layout.predictors)
    predictor_coefficients = {
        state.name: solver_result.coefficients[state.coefficient_slice]
        for state in layout.predictors
    }
    smoothing_converged = None if smoothing is None else smoothing.converged
    n_inner_iter = (
        solver_result.iterations
        if smoothing is None
        else sum(item.iterations for item in smoothing.coefficient_fits)
    )
    face = solver_result.coefficient_face
    exact_face_components = () if face is None else face.component_names
    disclosures, wall, notes = _disclosures(
        family,
        solver_result,
        response,
        likelihood_plan,
        layout,
        covariance=kept(inference, "covariance"),
        covariance_source=rule_free,
        separated=separated,
        search_rejected=getattr(smoothing, "convergence_reason", None) == "objective_rejected",
    )
    result = DistributionalFitResult(
        coefficients=solver_result.coefficients,
        coefficient_names=layout.coefficient_names,
        parameter_names=parameter_names,
        predictor_coefficients=predictor_coefficients,
        smoothing_parameters=lambdas,
        covariance=kept(inference, "covariance") if shared_noise is None else shared_noise.errors,
        total_effective_df=inference.total_edf,
        predictor_edf=inference.predictor_edf,
        intercept_edf=inference.intercept_edf,
        term_edf=inference.term_edf,
        log_likelihood=solver_result.log_likelihood,
        penalized_log_likelihood=solver_result.penalized_log_likelihood,
        null_objective=compact_null.objective,
        converged=solver_result.converged and smoothing_converged is not False,
        coefficient_converged=solver_result.converged,
        smoothing_converged=smoothing_converged,
        n_inner_iter=n_inner_iter,
        n_smoothing_iter=0 if smoothing is None else smoothing.iterations,
        rank=inference.rank,
        curvature_telemetry=solver_result.terminal_curvature,
        exact_face_components=exact_face_components,
        warnings=(
            *shape_disclosures(shape_fit),
            *disclosures,
            *((notes["floor_note"],) if "floor_note" in notes else ()),
            *(
                ()
                if compact_null.converged or "limit_note" in notes  # It explains the null fit too.
                else (
                    lss_null_model_nonconvergence_message(
                        family_label(family), compact_null.convergence_reason
                    ),
                )
            ),
        ),
        wall=wall,
        **notes,
    )
    rows = None
    if retain_rows:
        if solver_result.eta is None or solver_result.theta is None:
            raise ValueError("final row diagnostics require retained fitted rows")
        if null.result.eta is None or null.result.theta is None:
            raise ValueError("final row diagnostics require retained null-model rows")
        rows = DistributionalRowState(
            response=response,
            likelihood_weights=likelihood_plan.weights,
            offsets={state.name: state.offset for state in layout.predictors},
            fitted_eta=solver_result.eta,
            fitted_parameters=solver_result.theta,
            null_eta=null.result.eta,
            null_parameters=null.result.theta,
            observation=plan_observation(likelihood_plan),
            response_spec=response_spec(family),
        )
    else:
        solver_result, smoothing = release_rows(solver_result, smoothing)
    bounds = plan_observation(likelihood_plan).bounds
    return DistributionalFitState(
        revision=revision,
        weight_contract=likelihood_plan.weights.provenance.contract,
        weight_provenance=likelihood_plan.weights.provenance,
        family_likelihood_plan_identifier=likelihood_plan.plan_identifier,
        requested_discrete=requested_discrete,
        requested_n_bins=requested_n_bins,
        requested_chunk_size=requested_chunk_size,
        predictor_templates=tuple(predictor_templates),
        compiled_predictors=tuple(compiled_predictors),
        layout=layout,
        lambdas=lambdas,
        solver_result=solver_result,
        smoothing=smoothing,
        inference=inference,
        null_model=compact_null,
        result=result,
        retained_rows=rows,
        exact_face_components=exact_face_components,
        truncated_row_count=0 if bounds is None else len(bounds.truncated_rows()),
        censored_row_count=0 if bounds is None else len(bounds.censored_rows()),
        shape_fit=shape_fit,
        change_points=change_points,
        shared_noise=shared_noise,
    )


__all__ = [
    "CompactNullModel",
    "DistributionalFitState",
    "DistributionalRowState",
    "prepare_distributional_fit_state",
]
