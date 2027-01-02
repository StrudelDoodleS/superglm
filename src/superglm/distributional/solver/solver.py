"""Safeguarded dense fixed-lambda solver for distributional likelihoods."""

from __future__ import annotations

import math
import operator
import weakref
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Literal

import numpy as np
from numpy.typing import NDArray

import superglm.distributional.solver.certificate as rank_certificate
import superglm.distributional.solver.chunks as chunking
from superglm._group_matrix._group_matrix_algebra import PassFactors
from superglm._parallel import pooled_row_blocks
from superglm._roundoff import gamma
from superglm._row_arrays import row_array, row_blocks
from superglm.distributional._score import ScoreUnits
from superglm.distributional.family import (
    DistributionalFamily,
    ExpectedInformationFamily,
    FamilyLikelihoodPlan,
    InitialParameterState,
    WallDisclosingFamily,
    _likelihood_reuse_contract,
    expected_information_provider,
    plan_observation,
)
from superglm.distributional.kernels._common import (
    UnrepresentableLawError,
    _NumericalEvaluationError,
)
from superglm.distributional.layout import StackedLayout, is_spread
from superglm.distributional.predictor import PredictorExecutionPlan
from superglm.distributional.response import unvalidated_response
from superglm.distributional.results.endpoint_evidence import (
    CHUNKED_EXECUTION_BACKEND_IDENTIFIER,
    DENSE_EXECUTION_BACKEND_IDENTIFIER,
    CoefficientCurvature,
    ConvergenceReason,
    ExecutionBackendIdentifier,
)
from superglm.distributional.results.solver import (
    DenseSolverConfig,
    DenseSolverResult,
    RetainedCoordinates,
    SolverIteration,
    _newton_decrement_is_certified,
    _newton_step_is_within_evaluation_error,
    _readonly_finite,
    _score_within_rounding_floor,
    _validate_resolution_limited_stationarity,
)
from superglm.distributional.smoothing.penalty_face import PenaltyFace
from superglm.distributional.solver._formation import CurvatureFormation
from superglm.distributional.solver._likelihood_cache import (
    _BUILTIN_FAMILIES,
    _LikelihoodCache,
    build_likelihood_cache,
)
from superglm.distributional.solver.assembly import (
    DenseJointGeometry,
    _assemble_dense_geometry_from_matrices,
    _evaluate_predictors_from_matrices,
    dense_predictor_matrices,
    validated_dense_penalty,
)
from superglm.distributional.solver.binned_rows import BinnedRows, binned_rows
from superglm.distributional.solver.curvature import (
    CurvatureDecision,
    CurvaturePolicyState,
    resolve_curvature,
)
from superglm.distributional.solver.derivatives import (
    PredictorLikelihoodEvaluation,
    nearest_semidefinite_curvature,
    transform_natural_derivatives,
    transform_natural_information,
)
from superglm.distributional.telemetry import AcceptedCurvatureKind, CurvatureTelemetry
from superglm.distributional.timing import FitPhaseRecorder, measure_phase
from superglm.distributional.walls import (
    PRESSED_STEP,
    limited_slope,
    outward_step,
    predictor_values,
    wall_rows,
)
from superglm.distributional.weights import (
    ResolvedLikelihoodWeights,
    UnsupportedLikelihoodContractError,
)
from superglm.links import (
    IdentityLink,
    Link,
    LogLink,
    compiled_link_eligible,
    declared_eta_domain,
    interior_eta,
    outside_eta_domain,
)
from superglm.reml._compensated import _dot2_quadratic_form, _native_operand
from superglm.reml._compensated import _nonzero_entries as _penalty_entries
from superglm.solvers._structured.arrow import (
    Arrow,
    Matrix,
    by_blocks,
    decompose_arrow,
    is_finite,
    largest_column_norm,
    proved_indefinite,
    raised,
    row_maxima,
    scaled,
    turned,
    with_block,
)
from superglm.solvers.rank import (
    RankDecomposition,
    _eigensolver_relative_bar,
    _IndefiniteGramError,
    decompose_gram,
    require_semidefinite_gram,
    try_decompose_verified_spd_gram,
)


class DenseSolverError(RuntimeError):
    """Raised when no finite safeguarded coefficient direction exists."""


_StopPolicy = Literal["ordinary", "score_only"]
# The row block of an inverse link the package owns; rows that fill two blocks or less stay on
# the calling thread, which reads them in well under a millisecond.
_THETA_BLOCK_ROWS = 2**15
# Below this data curvature and score, per unit of the linear predictor and per mean case weight,
# a coefficient whose parameter reached a boundary leaves the step: a unit move changes the
# log-likelihood by less.
_UNSEEN = 2.0**-20
# Maximum predictor width (including intercept) for building a dense design in starts_at.
_WIDEST_START = 300
# Maximum data-curvature entry accepted; squaring larger entries risks float64 overflow (~1.8e308).
_LARGEST_CURVATURE = 1e150
# Maximum scaled first-predictor data curvature accepted per observation; beyond ``1 / eps``, a
# single extreme row eliminates all float64 digits of the remaining rows in their sum.
_DROWNING = 1.0 / np.finfo(np.float64).eps


def _readonly(values: NDArray) -> NDArray[np.float64]:
    result = np.array(values, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class _SolverContext:
    family: DistributionalFamily
    fisher_family: ExpectedInformationFamily | None
    layout: StackedLayout
    response: NDArray[np.float64]
    likelihood_plan: FamilyLikelihoodPlan
    penalty: Matrix
    links: tuple[Link, ...]
    coefficient_curvature: CoefficientCurvature
    chunk_size: int | None
    execution_backend_identifier: ExecutionBackendIdentifier
    dense_matrices: tuple[NDArray[np.float64], ...] | None
    coefficient_face: PenaltyFace | None
    score_units: ScoreUnits
    # Each predictor's typical size, which a step and its score are measured in.
    predictor_sizes: NDArray[np.float64]
    likelihood_cache: _LikelihoodCache | None = None
    pass_factors: PassFactors | None = None
    # Set only for the reduced fit after a rank-deficient terminal decision:
    # Newton steps then move the representative's retained coefficients alone.
    retained: RetainedCoordinates | None = None
    # The penalty's nonzero entries in row-major order. Derived, never passed:
    # __post_init__ rebuilds them with every context, including one that
    # dataclasses.replace derives with a new penalty.
    penalty_entries: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]] = field(
        init=False, repr=False, compare=False
    )
    score_normals: Matrix | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        penalty = self.penalty
        entries = penalty.entries() if isinstance(penalty, Arrow) else _penalty_entries(penalty)
        object.__setattr__(self, "penalty_entries", entries)
        subspace = _subspace(self)
        normals = None if subspace is None else self.score_units.face_normals(subspace)
        object.__setattr__(self, "score_normals", normals)


@dataclass(frozen=True)
class _DenseObservedReuseOwner:
    family: DistributionalFamily
    layout: StackedLayout
    response: object
    likelihood_plan: FamilyLikelihoodPlan
    config: DenseSolverConfig
    chunk_size: chunking.ChunkSize | None
    coefficient_face: PenaltyFace | None
    stop_policy: _StopPolicy

    def matches(self, other: _DenseObservedReuseOwner) -> bool:
        return bool(
            self.family is other.family
            and self.layout is other.layout
            and self.response is other.response
            and self.likelihood_plan is other.likelihood_plan
            and self.config == other.config
            and self.chunk_size == other.chunk_size
            and self.coefficient_face is other.coefficient_face
            and self.stop_policy == other.stop_policy
        )


class _DenseObservedReuseSession:
    """Recognize certified observed results produced inside one fit session.

    ``owns_design`` says that nothing outside the session can change its layout's arrays, so a
    result's predictions are still its coefficients' and reusing it forms none of them again.
    """

    def __init__(self, *, owns_design: bool = False) -> None:
        self.owns_design = owns_design
        # The levels of the random effects whose fits keep arrows (``chunks.large_effect``).
        self.levels: tuple[slice, ...] = ()
        self._results: dict[
            int,
            tuple[
                weakref.ReferenceType[DenseSolverResult],
                _DenseObservedReuseOwner,
                CurvatureFormation | None,
            ],
        ] = {}
        self._chunk_results: dict[int, _ChunkObservedReuseRecord] = {}
        # Keyed by layout.predictors so layouts differing only in held_slopes share cached builds.
        self._dense: dict[int, tuple[object, tuple[NDArray[np.float64], ...]]] = {}
        self._readers: dict[int, tuple[object, BinnedRows | None]] = {}
        self._likelihood: (
            tuple[DistributionalFamily, FamilyLikelihoodPlan, _LikelihoodCache | None] | None
        ) = None
        self._pass_factors = PassFactors()
        self._response: tuple[tuple, NDArray[np.float64]] | None = None
        self._score_units: tuple[object, ResolvedLikelihoodWeights, ScoreUnits] | None = None

    def score_units(
        self, layout: StackedLayout, matrices, chunk_size, weights, sizes
    ) -> ScoreUnits:
        # Both inputs are immutable within a fit. Coefficients and penalties
        # do not enter these scales, so smoothing refits share them.
        held = self._score_units
        if held is None or held[0] is not layout.predictors or held[1] is not weights:
            units = ScoreUnits.from_layout(layout, matrices, chunk_size, weights, sizes)
            self._score_units = (layout.predictors, weights, units)
            return units
        return held[2]

    def validated_response(
        self, family: DistributionalFamily, plan: FamilyLikelihoodPlan, y: NDArray, n_rows: int
    ) -> NDArray[np.float64]:
        """The response that ``plan`` was bound to, validated once for each plan of the session.

        Owner: this session, for its fit. The coefficient fits of a search share their family,
        plan and response, which nothing changes while it runs; any other is validated, and one
        equal to the response held keeps that array, whose identity compiled rows key on.
        """
        held = self._response
        source = (family, plan, y)
        if held is not None and all(map(operator.is_, held[0], source)) and len(held[1]) == n_rows:
            return held[1]
        _, response = chunking._validate_bound_likelihood(
            family, plan, unvalidated_response(y, family=family, n_rows=n_rows)
        )
        if held is not None and np.array_equal(held[1], response):
            response = held[1]
        self._response = (source, response)
        return response

    def pass_factors(self) -> PassFactors:
        """The weight-free design products every chunked assembly of this session shares.

        Owner: this session; lifetime: the session's fit. An entry is keyed by the
        identities of the design's support arrays, which it retains, and depends on
        no weight, penalty or coefficient, so nothing invalidates it.
        """
        return self._pass_factors

    def likelihood_cache(
        self, family: DistributionalFamily, plan: FamilyLikelihoodPlan
    ) -> _LikelihoodCache | None:
        """Share bounded static row preparation across coefficient fits."""
        entry = self._likelihood
        if entry is not None:
            if entry[0] is family and entry[1] is plan:
                return entry[2]
            if entry[2] is not None:
                entry[2].clear()
        cache = build_likelihood_cache(family, plan)
        self._likelihood = (family, plan, cache)
        return cache

    def dense_matrices(
        self,
        layout: StackedLayout,
        *,
        phase_recorder: FitPhaseRecorder | None = None,
    ) -> tuple[NDArray[np.float64], ...]:
        """Dense predictor matrices for ``layout``, built once per layout identity.

        Only an actual build is a ``dense_predictor_matrices`` phase
        observation; a memo hit is free and unrecorded.
        """
        entry = self._dense.get(id(layout.predictors))
        if entry is not None and entry[0] is layout.predictors:
            return entry[1]
        with measure_phase(phase_recorder, "dense_predictor_matrices"):
            matrices = dense_predictor_matrices(layout)
        self._dense[id(layout.predictors)] = (layout.predictors, matrices)
        return matrices

    def binned_reader(self, layout: StackedLayout) -> BinnedRows | None:
        """``layout``'s :class:`BinnedRows`, built once per layout identity; None if not binned.

        Owner: this session, for its fit. The reader and the plans it fills read only the
        layout's fixed bases and index columns, so nothing invalidates it while the session
        holds the layout; another layout object takes its own.
        """
        entry = self._readers.get(id(layout.predictors))
        if entry is not None and entry[0] is layout.predictors:
            return entry[1]
        reader = binned_rows(layout)
        self._readers[id(layout.predictors)] = (layout.predictors, reader)
        return reader

    def remembers(
        self,
        result: DenseSolverResult,
        owner: _DenseObservedReuseOwner,
    ) -> bool:
        entry = self._results.get(id(result))
        return bool(entry is not None and entry[0]() is result and entry[1].matches(owner))

    def remember(
        self,
        result: DenseSolverResult,
        owner: _DenseObservedReuseOwner,
        *,
        context: _SolverContext | None = None,
        score_data: NDArray[np.float64] | None = None,
        formation: CurvatureFormation | None = None,
    ) -> None:
        curvature = result.terminal_curvature
        if (
            owner.chunk_size is None
            and owner.coefficient_face is None
            and owner.stop_policy == "ordinary"
            and owner.config.coefficient_curvature == "observed"
            and result.config == owner.config
            and result.resolved_chunk_size is None
            and result.execution_backend_identifier == DENSE_EXECUTION_BACKEND_IDENTIFIER
            and result.coefficient_face is None
            and result.converged
            and curvature.requested_source == "observed"
            and curvature.actual_source == "observed"
            and curvature.fallback_count == 0
        ):
            key = id(result)
            self._results[key] = (
                self._source_reference(result, chunked=False),
                owner,
                formation,
            )
        elif (
            context is not None
            and score_data is not None
            and context.chunk_size is not None
            and owner.chunk_size is not None
            and owner.coefficient_face is None
            and owner.stop_policy == "ordinary"
            and owner.config.coefficient_curvature == "observed"
            and result.config == owner.config
            and result.resolved_chunk_size == context.chunk_size
            and result.execution_backend_identifier == CHUNKED_EXECUTION_BACKEND_IDENTIFIER
            and result.coefficient_face is None
            and result.converged
            and curvature.requested_source == "observed"
            and curvature.actual_source == "observed"
            and curvature.fallback_count == 0
        ):
            self._chunk_results[id(result)] = _ChunkObservedReuseRecord(
                source=self._source_reference(result, chunked=True),
                owner=owner,
                coefficients=_readonly(result.coefficients),
                score_data=_readonly(score_data),
                formation=formation,
            )

    def _source_reference(
        self, result: DenseSolverResult, *, chunked: bool
    ) -> weakref.ReferenceType[DenseSolverResult]:
        """Evict a collected source without making its callback own this session."""
        session_reference = weakref.ref(self)
        key = id(result)

        def discard(_reference: weakref.ReferenceType[DenseSolverResult]) -> None:
            session = session_reference()
            if session is not None:
                entries = session._chunk_results if chunked else session._results
                entries.pop(key, None)

        return weakref.ref(result, discard)


@dataclass(frozen=True)
class _ChunkObservedReuseRecord:
    """Fit-owned aggregates; the source, its matrix and its row predictions, is weakly referenced."""

    source: weakref.ReferenceType[DenseSolverResult]
    owner: _DenseObservedReuseOwner
    coefficients: NDArray[np.float64]
    score_data: NDArray[np.float64]
    # The source assembly's formation statistics: the data curvature is reused.
    formation: CurvatureFormation | None = None

    @property
    def data_curvature(self) -> Matrix:
        source = self.source()
        assert source is not None  # its collection evicts this record
        return source.terminal_data_curvature


@dataclass(frozen=True)
class _AcceptedState:
    coefficients: NDArray[np.float64]
    eta: NDArray[np.float64] | None
    theta: NDArray[np.float64] | None
    derivatives: PredictorLikelihoodEvaluation | None
    fisher_curvature_packed: NDArray[np.float64] | None
    optimizing_log_likelihood: float
    parameter_independent_carrier: float
    log_likelihood: float
    penalized_optimizing_log_likelihood: float
    penalized_log_likelihood: float


@dataclass(frozen=True)
class _Direction:
    step: NDArray[np.float64]
    decomposition: RankDecomposition
    levenberg_shift: float
    residual: float


@dataclass(frozen=True)
class _OptimizationRun:
    state: _AcceptedState
    geometry: DenseJointGeometry
    history: tuple[SolverIteration, ...]
    converged: bool
    reason: ConvergenceReason
    score_relative: float
    objective_relative_change: float
    step_relative: float
    # Coefficient-only evidence for this exact accepted state and fit context;
    # it never replaces the Fisher geometry used for coefficient directions.
    observed_geometry: DenseJointGeometry | None = None


def require_curvature(family, plan, requested) -> ExpectedInformationFamily | None:
    """Return ``family`` as a Fisher-information provider for ``plan``, or ``None``.

    Raises ``ValueError`` if ``requested == "fisher"`` without complete-row expected information,
    letting ``cross_validate`` check compatibility before the first fold is fitted.
    """
    provider = expected_information_provider(family, plan)
    if requested == "fisher" and provider is None:
        if isinstance(family, ExpectedInformationFamily):
            raise ValueError(
                "coefficient_curvature='fisher' uses complete-row expected information, which "
                "truncated or censored rows do not have; use coefficient_curvature='observed'"
            )
        raise ValueError("Fisher coefficient curvature requires expected information capability")
    return provider


def _validated_context(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    penalty: NDArray,
    *,
    coefficient_curvature: CoefficientCurvature,
    chunk_size: chunking.ChunkSize | None,
    coefficient_face: PenaltyFace | None,
    dense_matrices: tuple[NDArray[np.float64], ...] | None = None,
    _reuse_session: _DenseObservedReuseSession | None = None,
) -> _SolverContext:
    if not isinstance(family, DistributionalFamily):
        raise TypeError("family must implement DistributionalFamily")
    fisher_family = require_curvature(family, likelihood_plan, coefficient_curvature)
    if not isinstance(layout, StackedLayout) or layout.n_coefficients < 1:
        raise ValueError("layout must contain at least one global coefficient")
    if coefficient_face is not None:
        if not isinstance(coefficient_face, PenaltyFace):
            raise TypeError("coefficient_face must be a PenaltyFace")
        coefficient_face.validate_layout(layout)
    expected_names = tuple(parameter.name for parameter in family.parameters)
    actual_names = tuple(state.name for state in layout.predictors)
    if actual_names != expected_names:
        raise ValueError(
            f"layout predictor order {actual_names} does not match family order {expected_names}"
        )
    n_observations = layout.predictors[0].design.n
    if _reuse_session is None:
        _, response = chunking._validate_bound_likelihood(
            family,
            likelihood_plan,
            unvalidated_response(y, family=family, n_rows=n_observations),
        )
    else:
        response = _reuse_session.validated_response(family, likelihood_plan, y, n_observations)
    if isinstance(penalty, Arrow):
        penalty_matrix = penalty  # the layout's own
    else:
        penalty_matrix = validated_dense_penalty(penalty, layout.n_coefficients)
        try:
            require_semidefinite_gram(penalty_matrix)
        except ValueError as exc:
            raise ValueError(
                "penalty must be positive semidefinite under the shared rank policy"
            ) from exc
        # Published as the fit's result will hold it.
        penalty_matrix = _readonly_finite(penalty_matrix, name="penalty")
    links = tuple(state.link for state in layout.predictors)
    resolved_chunk_size = chunking._resolve_fitting_chunk_size(
        family, layout, likelihood_plan, chunk_size
    )
    likelihood_cache = None
    pass_factors = None
    if resolved_chunk_size is not None:
        dense_matrices = None
        if _reuse_session is None:
            pass_factors = PassFactors()
        else:
            pass_factors = _reuse_session.pass_factors()
        likelihood_cache = (
            build_likelihood_cache(family, likelihood_plan)
            if _reuse_session is None
            else _reuse_session.likelihood_cache(family, likelihood_plan)
        )
    elif dense_matrices is None:
        dense_matrices = dense_predictor_matrices(layout)
    elif len(dense_matrices) != len(layout.predictors) or any(
        matrix.shape[0] != n_observations for matrix in dense_matrices
    ):
        raise ValueError("memoised dense matrices do not match the layout")
    sizes = _predictor_sizes(family, layout, response)
    return _SolverContext(
        family=family,
        fisher_family=fisher_family,
        layout=layout,
        response=response,
        likelihood_plan=likelihood_plan,
        score_units=(
            ScoreUnits.from_layout(
                layout, dense_matrices, resolved_chunk_size, likelihood_plan.weights, sizes
            )
            if _reuse_session is None
            else _reuse_session.score_units(
                layout, dense_matrices, resolved_chunk_size, likelihood_plan.weights, sizes
            )
        ),
        predictor_sizes=sizes,
        penalty=penalty_matrix,
        links=links,
        coefficient_curvature=coefficient_curvature,
        chunk_size=resolved_chunk_size,
        execution_backend_identifier=(
            DENSE_EXECUTION_BACKEND_IDENTIFIER
            if resolved_chunk_size is None
            else CHUNKED_EXECUTION_BACKEND_IDENTIFIER
        ),
        dense_matrices=dense_matrices,
        coefficient_face=coefficient_face,
        likelihood_cache=likelihood_cache,
        pass_factors=pass_factors,
    )


def _predictor_sizes(
    family: DistributionalFamily, layout: StackedLayout, response: NDArray
) -> NDArray[np.float64]:
    """The typical size of each linear predictor (Dennis and Schnabel 1996, section 7.1).

    One, unless the predictor is in the response's units: a location on the response's own
    line, which a location of its logarithm is not, under the identity link. That one's is
    the mean absolute deviation of the response less its offset.
    """
    sizes = np.ones(len(layout.predictors))
    support = getattr(family, "response_support", None)
    for index, (parameter, state) in enumerate(
        zip(family.parameters, layout.predictors, strict=True)
    ):
        if (
            parameter.role == "location"
            and parameter.support == support
            and type(state.link) is IdentityLink
        ):
            # Measured from a row, so that rounding cannot give a constant response a spread.
            rest = response - state.offset
            deviation = rest - rest[0]
            sizes[index] = np.mean(np.abs(deviation - np.mean(deviation))) or 1.0
    return _readonly(sizes)


def _theta_from_eta(context: _SolverContext, eta: NDArray) -> NDArray[np.float64]:
    """The parameters at ``eta``, read-only; ``ValueError`` where a link gives none.

    The package's own inverse links read each row alone, so long columns take them in row
    blocks on the pool. A user's class or an overridden instance never promised that, or to
    be thread-safe: it gets its whole column, on the calling thread.
    """
    n_rows = len(eta)
    theta = np.empty_like(eta, dtype=np.float64)
    for parameter_index, link in enumerate(context.links):
        column = eta[:, parameter_index]
        outside = outside_eta_domain(link)
        if outside is not None and np.any(outside(column)):
            raise ValueError(f"linear predictor {parameter_index} left link domain")

        def fill(start: int, stop: int) -> None:
            values = np.asarray(link.inverse(column[start:stop]), dtype=np.float64)
            if values.shape != (stop - start,) or not np.all(np.isfinite(values)):
                raise ValueError(f"inverse link {parameter_index} produced an invalid parameter")
            theta[start:stop, parameter_index] = values

        own = type(link).__module__.partition(".")[0] == "superglm" and compiled_link_eligible(link)
        if own and n_rows > 2 * _THETA_BLOCK_ROWS:
            block_bytes = 8 * _THETA_BLOCK_ROWS
            pooled_row_blocks(fill, n_rows, _THETA_BLOCK_ROWS, item_bytes=block_bytes)
        else:
            fill(0, n_rows)
    theta.setflags(write=False)
    return theta


def _evaluate_state_unmeasured(
    context: _SolverContext,
    coefficients: NDArray,
    *,
    derivative_order: Literal[0, 2] = 2,
    prepared: _AcceptedState | None = None,
) -> _AcceptedState | None:
    """Build a new trial without mutating any previously accepted state."""
    try:
        coefficient_values = np.asarray(coefficients, dtype=np.float64)
        if coefficient_values.shape != (context.layout.n_coefficients,) or not np.all(
            np.isfinite(coefficient_values)
        ):
            return None
        coefficient_values = _readonly(coefficient_values)
        if context.chunk_size is not None:
            likelihood = chunking.evaluate_chunked_log_likelihood(
                context.family,
                context.layout,
                context.response,
                context.likelihood_plan,
                coefficient_values,
                chunk_size=context.chunk_size,
                likelihood_cache=context.likelihood_cache,
                pass_factors=context.pass_factors,
            )
            penalty_value = _half_penalty_quadratic(
                context.penalty, coefficient_values, context.penalty_entries
            )
            penalized_optimizing = likelihood.optimizing_log_likelihood - penalty_value
            penalized_optimizing -= context.layout.tilt(coefficient_values)
            penalized_reported = likelihood.log_likelihood - penalty_value
            if not np.isfinite(penalized_optimizing) or not np.isfinite(penalized_reported):
                return None
            return _AcceptedState(
                coefficients=coefficient_values,
                eta=None,
                theta=None,
                derivatives=None,
                fisher_curvature_packed=None,
                optimizing_log_likelihood=likelihood.optimizing_log_likelihood,
                parameter_independent_carrier=likelihood.parameter_independent_carrier,
                log_likelihood=likelihood.log_likelihood,
                penalized_optimizing_log_likelihood=penalized_optimizing,
                penalized_log_likelihood=penalized_reported,
            )

        if context.dense_matrices is None:
            raise RuntimeError("dense solver context is missing predictor matrices")
        if prepared is None:
            eta = _evaluate_predictors_from_matrices(
                context.layout,
                coefficient_values,
                context.dense_matrices,
            )
            theta = _theta_from_eta(context, eta)
        else:
            # A passing value screen already evaluated these exact coefficients.
            eta, theta = prepared.eta, prepared.theta
            if eta is None or theta is None:
                raise RuntimeError("dense trial is missing predictor values")
        natural = context.family.evaluate_natural(
            context.response,
            theta,
            context.likelihood_plan,
            derivative_order=derivative_order,
        )
        if natural.derivative_order != derivative_order:
            raise UnsupportedLikelihoodContractError(
                f"family must return exact derivative order {derivative_order}"
            )
        if natural.valid is not None and not np.all(natural.valid):
            return None
        derivatives = (
            transform_natural_derivatives(natural, eta, context.links, theta=theta)
            if derivative_order == 2
            else None
        )
        fisher = None
        if derivative_order == 2 and context.coefficient_curvature == "fisher":
            if context.fisher_family is None:
                raise RuntimeError("validated Fisher context is missing expected information")
            information_natural = context.fisher_family.expected_information_natural(
                theta,
                context.likelihood_plan,
            )
            fisher = transform_natural_information(information_natural, eta, context.links)
        optimizing_log_likelihood = float(
            np.sum(natural.optimizing_log_likelihood, dtype=np.float64)
        )
        carrier = float(np.sum(natural.parameter_independent_carrier, dtype=np.float64))
        log_likelihood = float(optimizing_log_likelihood + carrier)
        penalty_value = _half_penalty_quadratic(
            context.penalty, coefficient_values, context.penalty_entries
        )
        penalized_optimizing = optimizing_log_likelihood - penalty_value
        penalized_optimizing -= context.layout.tilt(coefficient_values)
        penalized_reported = log_likelihood - penalty_value
        if not np.isfinite(penalized_optimizing) or not np.isfinite(penalized_reported):
            return None
        return _AcceptedState(
            coefficients=coefficient_values,
            eta=eta,
            theta=theta,
            derivatives=derivatives,
            fisher_curvature_packed=fisher,
            optimizing_log_likelihood=optimizing_log_likelihood,
            parameter_independent_carrier=carrier,
            log_likelihood=log_likelihood,
            penalized_optimizing_log_likelihood=penalized_optimizing,
            penalized_log_likelihood=penalized_reported,
        )
    except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
        return None


def _evaluate_state(
    context: _SolverContext,
    coefficients: NDArray,
    *,
    phase_recorder: FitPhaseRecorder | None = None,
    derivative_order: Literal[0, 2] = 2,
    prepared: _AcceptedState | None = None,
) -> _AcceptedState | None:
    with measure_phase(phase_recorder, "likelihood_evaluation"):
        return _evaluate_state_unmeasured(
            context, coefficients, derivative_order=derivative_order, prepared=prepared
        )


def _fused_first_trial_eligible(context: _SolverContext) -> bool:
    contract = _likelihood_reuse_contract(context.family)
    return bool(
        context.chunk_size is not None
        # A built-in family's order-two rows give its order-zero likelihood: to the bit, or to
        # rounding where a censored or truncated row's probability depends on the order.
        and type(context.family) in _BUILTIN_FAMILIES
        and contract is not None
        and type(context.likelihood_plan) is contract.plan_type
        and type(context.likelihood_plan.weights) is ResolvedLikelihoodWeights
        and len(context.links) == len(context.layout.predictors)
        and all(state.link is link for state, link in zip(context.layout.predictors, context.links))
        and all(
            type(link) in (IdentityLink, LogLink, *contract.link_types)
            and compiled_link_eligible(link)
            for link in context.links
        )
    )


def _evaluate_fused_trial(
    context: _SolverContext,
    coefficients: NDArray,
    source: CoefficientCurvature,
    phase_recorder: FitPhaseRecorder | None,
) -> tuple[_AcceptedState, DenseJointGeometry] | None:
    """Own one immediate trial; numerical derivative refusal retries its value."""
    values = np.asarray(coefficients, dtype=np.float64)
    if values.shape != (context.layout.n_coefficients,) or not np.all(np.isfinite(values)):
        return None
    values = _readonly(values)
    assert context.chunk_size is not None
    try:
        with measure_phase(phase_recorder, "curvature_gradient_assembly"):
            geometry, likelihood = chunking._evaluate_chunked_geometry(
                context.family,
                context.layout,
                context.response,
                context.likelihood_plan,
                values,
                penalty=context.penalty,
                chunk_size=context.chunk_size,
                curvature_source=source,
                likelihood_cache=context.likelihood_cache,
                pass_factors=context.pass_factors,
                validated_penalty=True,
            )
    except (
        chunking._TrialDerivativeError,
        FloatingPointError,
        OverflowError,
        np.linalg.LinAlgError,
        UnrepresentableLawError,
    ):
        return None
    penalty_value = _half_penalty_quadratic(context.penalty, values, context.penalty_entries)
    optimizing = likelihood.optimizing_log_likelihood - penalty_value - context.layout.tilt(values)
    reported = likelihood.log_likelihood - penalty_value
    if not np.isfinite(optimizing) or not np.isfinite(reported):
        return None
    state = _AcceptedState(
        coefficients=values,
        eta=None,
        theta=None,
        derivatives=None,
        fisher_curvature_packed=None,
        optimizing_log_likelihood=likelihood.optimizing_log_likelihood,
        parameter_independent_carrier=likelihood.parameter_independent_carrier,
        log_likelihood=likelihood.log_likelihood,
        penalized_optimizing_log_likelihood=optimizing,
        penalized_log_likelihood=reported,
    )
    return state, _seen(context, geometry, values)


def _repair_initial_domains(
    context: _SolverContext,
    coefficients: NDArray[np.float64],
    initialized_theta: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Place an automatic start inside each predictor's declared ``eta_domain``."""
    from superglm.solvers.irls_state import phase_one_domain_start

    repaired: NDArray[np.float64] | None = None
    for parameter_index, (state, link) in enumerate(
        zip(context.layout.predictors, context.links, strict=True)
    ):
        domain = declared_eta_domain(link)
        outside = outside_eta_domain(link)
        if domain is None or outside is None:
            continue
        local = (repaired if repaired is not None else coefficients)[state.coefficient_slice]
        eta_k = predictor_values(state, local) + state.offset
        if not np.any(outside(eta_k)):
            continue
        lo, hi = domain
        fixed = False
        if state.intercept_index is not None:
            with np.errstate(all="ignore"):
                raw_target = np.asarray(
                    link.link(initialized_theta[:, parameter_index]), dtype=np.float64
                )
                finite_target = raw_target[np.isfinite(raw_target)]
                level = (
                    float(np.median(finite_target)) if finite_target.size else interior_eta(link)
                )
            if not math.isfinite(level) or bool(outside(np.array([level]))[0]):
                level = interior_eta(link)

            def _shift_candidates(vals: NDArray[np.float64]) -> list[float]:
                bottom = float(np.min(vals))
                top = float(np.max(vals))
                if not (math.isfinite(bottom) and math.isfinite(top)):
                    return []
                if math.isfinite(lo) and math.isfinite(hi):
                    return [level - bottom, 0.5 * (lo + hi) - 0.5 * (bottom + top)]
                if math.isfinite(lo):
                    return [level - bottom, float(np.nextafter(level - bottom, np.inf))]
                if math.isfinite(hi):
                    return [level - top, float(np.nextafter(level - top, -np.inf))]
                return []

            for shift in _shift_candidates(eta_k):
                if math.isfinite(shift) and not np.any(outside(eta_k + shift)):
                    if repaired is None:
                        repaired = np.array(coefficients, dtype=np.float64, copy=True)
                    repaired[state.intercept_index] += shift
                    fixed = True
                    break
            if not fixed and state.design.p > 0:
                for shift in _shift_candidates(state.offset):
                    if math.isfinite(shift) and not np.any(outside(state.offset + shift)):
                        if repaired is None:
                            repaired = np.array(coefficients, dtype=np.float64, copy=True)
                        repaired[state.coefficient_slice] = 0.0
                        repaired[state.intercept_index] = shift
                        fixed = True
                        break
        if not fixed and state.design.p > 0:
            found = phase_one_domain_start(
                state.design,
                state.offset,
                outside,
                lo,
                hi,
                has_intercept=state.intercept_index is not None,
            )
            if found is not None:
                beta_p, intercept_p = found
                if repaired is None:
                    repaired = np.array(coefficients, dtype=np.float64, copy=True)
                if state.intercept_index is not None:
                    repaired[state.intercept_index] = intercept_p
                    repaired[state.coefficient_slice.start + 1 : state.coefficient_slice.stop] = (
                        beta_p
                    )
                else:
                    repaired[state.coefficient_slice] = beta_p
    return _readonly(repaired if repaired is not None else coefficients)


def _short_fit(context: _SolverContext, start: NDArray[np.float64]) -> _AcceptedState | None:
    """Return the accepted state after at most 25 Newton steps from ``start``, or ``None`` if invalid."""
    state = _evaluate_state(context, start)
    short = DenseSolverConfig(max_iterations=25, tolerance=1e-6)
    try:
        return state and _run_iterations(context, state, short, stop_policy="ordinary").state
    except ValueError:  # Chunked row evaluation raises when a start lacks finite derivatives.
        return None


def _start_design(
    context: _SolverContext, index: int, rows: NDArray
) -> tuple[NDArray, NDArray, list[NDArray], NDArray, Link] | None:
    """Return ``(columns, penalty, block_indices, offset, link)`` for predictor ``index`` at ``rows``.

    Terms sharing a source column (such as a curve, a factor and their interaction) are merged
    into one block; the intercept, if present, occupies column 0 and joins every block. Returns
    ``None`` when the predictor has no terms or exceeds ``_WIDEST_START``.
    """
    state = context.layout.predictors[index]
    own = state.coefficient_slice
    if state.design.p == 0 or own.stop - own.start > _WIDEST_START:
        return None
    columns = state.design.row_subset(rows).toarray()
    first = [0] * (state.intercept_index is not None)
    if first:
        columns = np.column_stack((np.ones(len(rows)), columns))
    blocks: list[tuple[set[Hashable], list[int]]] = []
    for group in state.groups:
        name, at = group.feature_name, range(len(first) + group.start, len(first) + group.end)
        reads, members = set((state.crossed or {}).get(name, (name,))), list(at)
        for block in [block for block in blocks if block[0] & reads]:
            blocks.remove(block)
            reads, members = reads | block[0], block[1] + members
        blocks.append((reads, members))
    at = [np.array(first + members) for _, members in blocks]
    return columns, context.penalty[own, own], at, state.offset[rows], context.links[index]


def _start_law_parameters(context: _SolverContext) -> tuple[InitialParameterState, ...]:
    """Return starting parameters from a short fit of ``family.start_law``, if declared.

    Fits the paired parametrisation from constant starts and maps its expected response to
    this family's first natural parameter, or delegates to ``family.starts_at`` when declared
    to build one or more candidate starts from the fitted parameters.
    """
    family = context.family
    law = getattr(family, "start_law", None)
    if law is None:
        return ()
    bound = context.likelihood_plan
    plan = law.bind_likelihood(context.response, bound.weights, plan_observation(bound))
    context = replace(
        context,
        family=law,
        likelihood_plan=plan,
        likelihood_cache=None,
        fisher_family=expected_information_provider(law, plan),
    )
    state = _short_fit(context, _initial_coefficients(context))
    if state is None:
        return ()
    theta = state.theta
    if context.chunk_size is not None:
        _, theta = chunking.materialize_terminal_predictions(
            context.layout,
            state.coefficients,
            chunk_size=context.chunk_size,
            pass_factors=context.pass_factors,
        )
    theta = np.array(theta)
    starts_at = getattr(family, "starts_at", None)
    if starts_at is not None:
        design = partial(_start_design, context)
        if own := starts_at(context.response, plan, theta, design):
            return own
    theta[:, 0] = law.default_prediction(theta)
    return (InitialParameterState(theta),)


def _initial_coefficients(context: _SolverContext) -> NDArray[np.float64]:
    """Return starting coefficients by projecting starting parameters with the smoothing penalty.

    Tries ``family.start_law`` first, scaling the first parameter upwards if needed to clear
    a lower domain bound (such as a hurdle count mean), and falls back to ``family.initialize``.
    When multiple candidate starts succeed, keeps the one with the highest penalised
    log-likelihood after a short fit.
    """
    starts = []
    for found in _start_law_parameters(context):
        for lift in (1.0, 2.0, 4.0):
            theta = np.array(found.theta)
            theta[:, 0] *= lift
            start = np.array(_projected_start(context, InitialParameterState(theta)))
            for state, own in zip(context.layout.predictors, found.coefficient_hints or ()):
                if own is not None:
                    start[state.coefficient_slice] = own
            if _evaluate_state(context, start, derivative_order=0) is not None:
                starts.append(start)
                break
    if len(starts) > 1:
        fits = [fit for start in starts if (fit := _short_fit(context, start)) is not None]
        fits.sort(key=lambda fit: -fit.penalized_optimizing_log_likelihood)
        starts = [fit.coefficients for fit in fits]
    if starts:
        return starts[0]
    own = context.family.initialize(context.response, context.likelihood_plan)
    return _projected_start(context, own)


def _projected_start(
    context: _SolverContext, initialized: InitialParameterState
) -> NDArray[np.float64]:
    """Project starting parameters onto coefficients by penalised weighted least squares.

    Each predictor's link-scale start, less its offset, is fitted with the starting
    smoothing penalty, as in the first working regression of GAMLSS's RS algorithm
    (Stasinopoulos and Rigby 2007, §1.5). The penalty stops a sparse-tailed spline from
    absorbing a varying offset with large coefficients.
    """
    initialized.validate_shape(
        n_observations=len(context.response),
        k_parameters=len(context.layout.predictors),
    )
    coefficients = np.zeros(context.layout.n_coefficients, dtype=np.float64)
    weights = context.likelihood_plan.weights.values
    if isinstance(context.penalty, Arrow):
        targets = [
            np.asarray(link.link(initialized.theta[:, k]), dtype=np.float64) - state.offset
            for k, (state, link) in enumerate(zip(context.layout.predictors, context.links))
        ]
        system = chunking.joint_least_squares(
            context.layout, weights, targets, context.penalty, context.pass_factors
        )
        if system is not None and (rank := decompose_arrow(system.penalized_curvature)) is not None:
            return _repair_initial_domains(
                context, rank.solve(system.score_data), initialized.theta
            )
    if context.chunk_size is not None:
        for parameter_index, (state, link) in enumerate(
            zip(context.layout.predictors, context.links, strict=True)
        ):
            plan = PredictorExecutionPlan(
                state.design,
                state.intercept_index is not None,
            )
            if plan.width == 0:
                continue
            weighted_target = row_array(len(context.response))
            for rows in row_blocks(len(weighted_target)):
                start = np.asarray(
                    link.link(initialized.theta[rows, parameter_index]), dtype=np.float64
                )
                weighted_target[rows] = weights[rows] * (start - state.offset[rows])
            block = context.penalty[state.coefficient_slice, state.coefficient_slice]
            gram = plan.diagonal_moment(weights) + block
            rhs = plan.score(weighted_target)
            coefficients[state.coefficient_slice] = decompose_gram(gram).solve(rhs)
        return _repair_initial_domains(context, coefficients, initialized.theta)

    if context.dense_matrices is None:
        raise RuntimeError("dense solver context is missing predictor matrices")
    matrices = context.dense_matrices
    square_root_weight = np.sqrt(weights)
    for parameter_index, (state, matrix, link) in enumerate(
        zip(context.layout.predictors, matrices, context.links, strict=True)
    ):
        if matrix.shape[1] == 0:
            continue
        target = np.asarray(link.link(initialized.theta[:, parameter_index]), dtype=np.float64)
        target = target - state.offset
        weighted_matrix = matrix * square_root_weight[:, None]
        block = context.penalty[state.coefficient_slice, state.coefficient_slice]
        gram = weighted_matrix.T @ weighted_matrix + block
        rhs = weighted_matrix.T @ (target * square_root_weight)
        coefficients[state.coefficient_slice] = decompose_gram(gram).solve(rhs)
    return _repair_initial_domains(context, coefficients, initialized.theta)


def _seen(
    context: _SolverContext, geometry: DenseJointGeometry, coefficients: NDArray
) -> DenseJointGeometry:
    """Zero data score and curvature on wall-bound coefficients in ``vanishes_at_walls`` predictors.

    An all-zero or all-positive level drives these predictors to a boundary where data curvature
    decays each step and may change sign, distorting the smoothing objective and shortening every
    other coefficient's step. Thresholds scale by predictor unit and mean case weight so column
    units and constant case weights do not change the decision. A constant tied slope also leaves
    the step at ``slope_limit`` while the joint step still pushes it outward.
    """
    if context.layout.held or context.layout.informed is not None:
        geometry = _holding(context, geometry, coefficients)
    if not (vanishing := getattr(context.family, "vanishes_at_walls", ())):
        return geometry
    out = np.zeros(context.layout.n_coefficients, dtype=bool)
    for index in vanishing:
        out[context.layout.predictors[index].coefficient_slice] = True
    units = context.score_units
    size = np.abs(units.centre) + units.spread
    unseen = _UNSEEN * units.unit_scale * size
    out &= np.abs(geometry.data_curvature.diagonal()) < unseen * size
    out &= np.abs(geometry.score_data) < unseen
    tie = limited_slope(context.family, context.layout)
    if tie and abs(coefficients[tie[1]]) >= tie[2]:
        # Hold the slope at its limit only while the joint step still pushes it outward.
        try:
            step = _solve_direction(
                geometry.penalized_curvature, geometry.score_penalized, DenseSolverConfig()
            ).step
        except DenseSolverError:
            step = geometry.score_penalized
        out[tie[1]] |= coefficients[tie[1]] * step[tie[1]] > 0.0
    if context.layout.held_slopes is None:
        out[list(context.layout.held)] = False
    if not np.any(out):
        return geometry
    pull = geometry.score_penalized - geometry.score_data
    return DenseJointGeometry.taking(
        score_data=np.where(out, 0.0, geometry.score_data),
        score_penalized=np.where(out, pull, geometry.score_penalized),
        data_curvature=scaled(geometry.data_curvature, np.where(out, np.inf, 1.0)),
        penalty=geometry.penalty,
        formation=geometry.formation,
        held=geometry.held,
    )


def _drowned(context: _SolverContext, curvature: Matrix) -> bool:
    """Return whether any first-predictor diagonal curvature reaches ``_DROWNING`` per observation.

    Measured in units of each column's largest value (``|centre| + spread``). Returns ``False``
    for families without a spread parameter (such as count laws whose initial state can exceed
    ``_DROWNING`` and recover) and where the first link carries response units (a parameter
    unbounded above without ``LogLink``).
    """
    state, family = context.layout.predictors[0], context.family
    first, *others = family.parameters
    free_of_units = first.support.upper is not None or isinstance(state.link, LogLink)
    if not free_of_units or not any(is_spread(parameter, family) for parameter in others):
        return False
    own, units = state.coefficient_slice, context.score_units
    reach = np.abs(units.centre[own]) + units.spread[own]
    largest = _DROWNING * units.observations * reach * reach
    return not np.all(np.abs(curvature.diagonal()[own]) < largest)


def _holding(
    context: _SolverContext, geometry: DenseJointGeometry, coefficients: NDArray
) -> DenseJointGeometry:
    """Return ``geometry`` with ``StackedLayout.held`` fixed or tilted by ``held_slopes``.

    With ``held_slopes is None``, zeroes held scores and off-diagonal curvature
    and sets unit diagonals so inner Newton leaves held columns fixed while
    ``log|H|`` covers integrated columns only. Otherwise subtracts the slopes
    (and any ``held_bend`` quadratic slope and curvature at ``coefficients``).
    Projects out directions dropped by ``StackedLayout.informed`` so the rank check
    treats them as aliased, keeps raw held columns in ``held``, and records the
    transformation on ``formation`` so a terminal row pass rebuilds this matrix.
    """
    layout, held = context.layout, np.array(context.layout.held, dtype=np.intp)
    score, penalized = geometry.score_data.copy(), geometry.score_penalized.copy()
    # The curvature becomes ``T' H T + A``: ``turn`` and ``added`` are ``T`` and ``A`` on ``at``.
    curvature, formation = geometry.data_curvature, geometry.formation
    at, turn, added = held, np.eye(len(held)), np.zeros((len(held),) * 2)
    if layout.held_slopes is not None:
        slopes = layout.tilt_slopes(coefficients)
        if layout.held_bend is not None:
            added = layout.held_bend[0]
        for values in (score, penalized):
            values[held] -= slopes
    elif held.size:
        score[held] = penalized[held] = 0.0
        turn, added = added, turn
        units = np.ones(len(score))
        units[held] = np.inf
        curvature = scaled(curvature, units)
    if layout.informed is not None:
        at, _, turn = layout.informed
        curvature, own = turned(curvature, at, turn), turn[np.searchsorted(at, held)]
        added = own.T @ added @ own
        for values in (score, penalized):
            values[at] = turn.T @ values[at]
    added = 0.5 * (added + added.T)
    return DenseJointGeometry.taking(
        score_data=score,
        score_penalized=penalized,
        data_curvature=with_block(curvature, at, added),
        penalty=geometry.penalty,
        formation=formation and partial(_changed, formation, at, turn, added),
        held=(geometry.score_data[held], geometry.data_curvature[:, held]) if held.size else None,
    )


def _changed(
    formation: CurvatureFormation | Callable[[], CurvatureFormation], *change: NDArray
) -> CurvatureFormation:
    """Return ``formation`` transformed for ``change``, evaluating it first if deferred."""
    formed = formation if isinstance(formation, CurvatureFormation) else formation()
    return formed.changed(*change)


def _geometry(
    context: _SolverContext,
    state: _AcceptedState,
    source: chunking.CurvatureSource,
) -> DenseJointGeometry:
    if context.chunk_size is not None:
        return chunking.assemble_chunked_geometry(
            context.family,
            context.layout,
            context.response,
            context.likelihood_plan,
            state.coefficients,
            penalty=context.penalty,
            chunk_size=context.chunk_size,
            curvature_source=source,
            likelihood_cache=context.likelihood_cache,
            pass_factors=context.pass_factors,
            validated_penalty=True,
        )
    if state.derivatives is None:
        raise RuntimeError("dense accepted state is missing derivative geometry")
    curvature = _dense_curvature_channels(context, state, source)
    if context.dense_matrices is None:
        raise RuntimeError("dense solver context is missing predictor matrices")
    return _assemble_dense_geometry_from_matrices(
        context.layout,
        context.dense_matrices,
        state.derivatives.score_eta,
        curvature,
        penalty=context.penalty,
        coefficients=state.coefficients,
        validated_penalty=True,
    )


def _dense_curvature_channels(
    context: _SolverContext,
    state: _AcceptedState,
    source: chunking.CurvatureSource,
) -> NDArray[np.float64]:
    """The dense state's packed curvature channels of ``source``."""
    if state.derivatives is None:
        raise RuntimeError("dense accepted state is missing derivative geometry")
    if source == "nearest_semidefinite":
        return nearest_semidefinite_curvature(state.derivatives.curvature_packed)
    if source == "fisher":
        curvature = state.fisher_curvature_packed
        if curvature is None:
            if context.fisher_family is None or state.theta is None or state.eta is None:
                raise RuntimeError("dense Fisher geometry requires expected information")
            information_natural = context.fisher_family.expected_information_natural(
                state.theta,
                context.likelihood_plan,
            )
            curvature = transform_natural_information(
                information_natural,
                state.eta,
                context.links,
            )
        return curvature
    return state.derivatives.curvature_packed


def _measured_geometry(
    context: _SolverContext,
    state: _AcceptedState,
    source: chunking.CurvatureSource,
    phase_recorder: FitPhaseRecorder | None,
) -> DenseJointGeometry:
    with measure_phase(phase_recorder, "curvature_gradient_assembly"):
        return _seen(context, _geometry(context, state, source), state.coefficients)


def _half_penalty_quadratic(
    penalty: NDArray,
    coefficients: NDArray,
    entries: tuple[NDArray, NDArray, NDArray] | None = None,
) -> float:
    """Return ``0.5 * b' P b`` without the naive form's cancellation noise.

    ``entries`` are ``P``'s nonzero entries from ``_penalty_entries``. The
    naive form errs by ``gamma_k |b|' |P| |b|`` (``k`` the most nonzeros in a
    row plus the nonzero row count), which at a capped smoothing parameter can
    exceed a Newton step's objective change and make line-search acceptance
    platform-dependent. Dot2 rows and outer product (Ogita, Rump and Oishi
    2005) bound it by ``u |b' P b| + u |b|' |P b|`` plus a ``gamma_n**2`` term;
    operands outside the normal range fall back to the naive form.

    The score keeps plain ``P @ b``, whose row error ``gamma_k_i (|P| |b|)_i``
    matches one ulp of ``b``; so at a cap stationarity is certified through
    the Newton decrement (``_score_within_rounding_floor``).
    """
    values = _native_operand(coefficients)
    matrix = penalty if isinstance(penalty, Arrow) else np.asarray(penalty, dtype=np.float64)
    if values.ndim != 1 or matrix.shape != (values.size, values.size):
        # The kernel indexes the coefficients without bounds checks, so a pair
        # that does not conform takes the plain form, which raises numpy's own
        # ValueError, exactly as the penalty value did before the kernel.
        return 0.5 * float(values @ matrix @ values)
    if entries is None:
        entries = _penalty_entries(matrix)
    quadratic, valid = _dot2_quadratic_form(*entries, values)
    if not valid:
        quadratic = values @ matrix @ values
    return 0.5 * float(quadratic)


def _subspace(context: _SolverContext) -> PenaltyFace | RetainedCoordinates | None:
    """The coordinates Newton steps move: a penalty face, or a representative's retained ones."""
    return context.coefficient_face if context.retained is None else context.retained


def _optimization_score(context: _SolverContext, score: NDArray) -> NDArray[np.float64]:
    subspace = _subspace(context)
    if subspace is None:
        return np.asarray(score, dtype=np.float64)
    return subspace.reduce_vector(score)


def _optimization_score_relative(
    context: _SolverContext,
    score: NDArray,
    objective: float,
) -> float:
    return context.score_units.relative(
        score, objective, face=_subspace(context), normals=context.score_normals
    )


def _objective_and_step_is_certified(
    context: _SolverContext,
    config: DenseSolverConfig,
    geometry: DenseJointGeometry,
    state: _AcceptedState,
    direction: _Direction,
    score_relative: float,
    phase_recorder: FitPhaseRecorder | None,
) -> tuple[bool, DenseJointGeometry | None]:
    """Require retained score or a safe, scale-invariant stationarity proof."""
    if score_relative <= config.tolerance:
        return True, None
    optimization_score = _optimization_score(context, geometry.score_penalized)
    decomposition = direction.decomposition
    if (
        config.coefficient_curvature not in ("observed", "fisher")
        or direction.levenberg_shift != 0.0
        or direction.residual > config.residual_tolerance
        or decomposition.width != len(optimization_score)
        or decomposition.rank != len(optimization_score)
        or decomposition.rank_truncated
        or decomposition.used_svd_fallback
        or decomposition.resolution_limited
    ):
        return False, None
    certificate_geometry = geometry
    observed_geometry = None
    if config.coefficient_curvature == "fisher":
        certificate_geometry = _measured_geometry(
            context,
            state,
            "observed",
            phase_recorder,
        )
        observed_geometry = certificate_geometry
        if (
            _optimization_score_relative(
                context,
                certificate_geometry.score_penalized,
                state.penalized_optimizing_log_likelihood,
            )
            <= config.tolerance
        ):
            return True, observed_geometry
    return (
        _newton_decrement_is_certified(
            config=config,
            score=certificate_geometry.score_penalized,
            penalized_curvature=certificate_geometry.penalized_curvature,
            penalized_objective=state.penalized_optimizing_log_likelihood,
            face=_subspace(context),
            tolerance=config.tolerance,
        ),
        observed_geometry,
    )


def _evaluation_error(context: _SolverContext, state: _AcceptedState) -> float:
    """A first-order bound on the rounding of one evaluation of the objective at ``state``.

    The rows' values, each a few roundings from exact, the penalty and their sum err by at
    most ``gamma_{n+4} (sum |l_i| + |b|'|P||b| / 2)`` (Higham 2002, (3.5)). Row ``i``'s
    predictor ``eta_ik``, ``p_k`` products summed with an intercept and an offset and passed
    through the inverse link, errs by ``gamma_{p_k+4} (|eta_ik| + 1)``, its terms read at the
    predictor's size and the 1 being a log link's ``u |h / h'|``; that moves the row by its
    score ``d l_i / d eta_ik`` times as much. Dense states carry their rows; chunked ones
    are read in one pass.
    """
    if context.chunk_size is None:
        if state.derivatives is None or state.eta is None:
            raise RuntimeError("dense accepted state is missing derivative geometry")
        derivatives = state.derivatives
        chunks = [(derivatives.optimizing_log_likelihood, derivatives.score_eta, state.eta)]
    else:
        chunks = (
            (chunk.optimizing_log_likelihood, chunk.score_eta, chunk.eta)
            for chunk in chunking.iter_likelihood_chunks(
                context.family,
                context.layout,
                context.response,
                context.likelihood_plan,
                state.coefficients,
                chunk_size=context.chunk_size,
                curvature_source="observed",
                _range_geometry=True,
                likelihood_cache=context.likelihood_cache,
            )
        )
    widths = np.array(
        [p.coefficient_slice.stop - p.coefficient_slice.start for p in context.layout.predictors]
    )
    # Scaled by gamma before the product, so a finite term cannot overflow on the way.
    unit = gamma(widths + 4)
    rows, size, spread = 0, 0.0, 0.0
    for values, score, eta in chunks:
        rows += len(values)
        size += float(np.sum(np.abs(values)))
        spread += float(np.sum((unit * np.abs(score)) * (np.abs(eta) + 1.0)))
    coefficients = np.abs(state.coefficients)
    size += 0.5 * float(coefficients @ (abs(context.penalty) @ coefficients))
    return float(gamma(rows + 4) * size + spread)


def _objective_cannot_judge_the_correction(
    context: _SolverContext,
    config: DenseSolverConfig,
    direction: _Direction,
    step_scale: float,
    score: NDArray[np.float64],
    state: _AcceptedState,
) -> tuple[bool, bool]:
    """Return whether rounding hides the Armijo margin, and whether it hides the whole gain.

    The first flag requires a full, uncapped, unshifted, full-rank Newton step whose Armijo
    margin sits within objective rounding; the fit then judges that step by its score
    (``_refined_geometry``). The second holds when the whole predicted gain ``g'p / 2`` sits
    within objective rounding, and may be ``True`` alone for a capped, Levenberg-shifted or
    rank-deficient step. Both flags are required for a score-only resolution-limited stop
    because the Armijo margin alone vanishes at ``c1 = 1/2`` far from stationarity.
    """
    decomposition = direction.decomposition
    if (
        config.coefficient_curvature != "observed"
        or direction.residual > config.residual_tolerance
        or (context.chunk_size is None and state.derivatives is None)
    ):
        return False, False
    try:
        correction = np.asarray(decomposition.solve(score), dtype=np.float64)
    except (ValueError, np.linalg.LinAlgError):
        return False, False
    # Skip the row-pass rounding bound when the predicted gain exceeds sqrt(eps) of the
    # objective scale; this shortcut assumes row log-densities do not cancel heavily.
    objective = state.penalized_optimizing_log_likelihood
    size = abs(objective) + context.score_units.scale(objective)
    if float(score @ correction) > math.sqrt(np.finfo(np.float64).eps) * size:
        return False, False
    error = _evaluation_error(context, state)
    whole = (step_scale, direction.levenberg_shift, decomposition.rank) == (1.0, 0.0, len(score))
    return (
        whole
        and _newton_step_is_within_evaluation_error(
            score, correction, error, config.armijo_constant
        ),
        _newton_step_is_within_evaluation_error(score, correction, error, 0.0),
    )


def _refined_geometry(
    context: _SolverContext,
    config: DenseSolverConfig,
    candidate: _AcceptedState | None,
    direction: _Direction,
    score: NDArray[np.float64],
    phase_recorder: FitPhaseRecorder | None,
) -> DenseJointGeometry | None:
    """The geometry a Newton correction reached, if it at least halved the score.

    Newton's residual falls until it reaches its evaluation error (Tisseur 2001,
    eq. 2.35), so refinement continues only while the residual halves (LAPACK
    xGERFS). The residual is measured by the decrement ``g' H^-1 g``, which does
    not depend on coefficient scale and is quadratic in ``g``: halving ``g`` is a
    factor of four.
    """
    if candidate is None:
        return None
    try:
        refined = _measured_geometry(
            context, candidate, config.coefficient_curvature, phase_recorder
        )
        refined_score = _optimization_score(context, refined.score_penalized)
        decomposition = direction.decomposition
        decrement = float(score @ decomposition.solve(score))
        refined_decrement = float(refined_score @ decomposition.solve(refined_score))
    except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
        return None
    return refined if 4.0 * refined_decrement <= decrement else None


def _policy_curvature(
    context: _SolverContext,
    matrix: Matrix,
) -> Matrix:
    if context.coefficient_face is None:
        return matrix
    return context.coefficient_face.reduce_matrix(matrix)


def _solve_residual(
    system: NDArray,
    step: NDArray,
    score: NDArray,
    decomposition: RankDecomposition,
    tolerance: float,
) -> float:
    """Return the solve's relative residual ``||H s - g|| / max(1, ||g||)``, or its backward error.

    A backward-stable solve leaves a residual of about ``u ||H|| ||s||``, which exceeds any fixed
    fraction of ``||g||`` once ``||H|| ||s|| >> ||g||``. An untruncated solve missing ``tolerance``
    on the relative test is checked by its normwise backward error ``||r|| / (||H|| ||s|| + ||g||)``
    (Rigal and Gaches 1967, *J. ACM* 14; Higham 2002, Thm 7.1), taking ``||H||_2`` at its largest
    column norm (a lower bound). A truncated solve keeps the relative test since its residual
    includes score outside the retained range; a zero-scale column with zero score (such as a
    separated level) does not count as truncation.
    """
    residual = float(np.linalg.norm(system @ step - score))
    score_norm = float(np.linalg.norm(score))
    relative = residual / max(1.0, score_norm)
    zero = np.asarray(decomposition.column_scale) == 0.0
    truncated = decomposition.rank < np.count_nonzero(~zero) or np.any(score[zero])
    if relative <= tolerance or truncated or not np.isfinite(relative):
        return relative
    scale = largest_column_norm(system) * float(np.linalg.norm(step)) + score_norm
    return residual / scale if scale > 0.0 else relative


def _decomposed(system: Matrix, config: DenseSolverConfig) -> RankDecomposition:
    """The step's decomposition: an arrow's own, or the full matrix's where that does not decide."""
    if isinstance(system, Arrow):
        rank = decompose_arrow(system, residual_tol=config.residual_tolerance)
        if rank is not None:
            return rank
        if proved_indefinite(system):
            raise ValueError("matrix is materially indefinite")
        system = system.toarray()
    # Every system here is an assembled curvature's, symmetric to the bit.
    return decompose_gram(system, residual_tol=config.residual_tolerance, validated=True)


def _solve_direction(
    matrix: Matrix,
    score: NDArray,
    config: DenseSolverConfig,
) -> _Direction:
    score = np.asarray(score, dtype=np.float64)
    if not is_finite(matrix) or not np.all(np.isfinite(score)):
        raise DenseSolverError("coefficient system contains non-finite values")
    row_scale = row_maxima(matrix)
    diagonal_scale = np.maximum(np.abs(matrix.diagonal()), np.finfo(np.float64).eps * row_scale)
    positive_scale = diagonal_scale[diagonal_scale > 0.0]
    if positive_scale.size == 0:
        raise DenseSolverError("coefficient curvature has no positive numerical scale")
    diagonal_scale = np.maximum(diagonal_scale, np.min(positive_scale) * np.finfo(float).eps)

    if config.coefficient_curvature == "fisher":
        decomposition = try_decompose_verified_spd_gram(
            matrix,
            residual_tol=config.residual_tolerance,
        )
        if decomposition is not None:
            step = decomposition.solve(score)
            residual = _solve_residual(
                matrix, step, score, decomposition, config.residual_tolerance
            )
            directional_derivative = float(score @ step)
            ascent_floor = (
                np.finfo(float).eps * float(np.linalg.norm(score)) * float(np.linalg.norm(step))
            )
            if (
                np.all(np.isfinite(step))
                and residual <= config.residual_tolerance
                and directional_derivative > ascent_floor
            ):
                return _Direction(
                    step=_readonly(step),
                    decomposition=decomposition,
                    levenberg_shift=0.0,
                    residual=residual,
                )

    shifts = [0.0]
    shifts.extend(
        config.initial_levenberg_shift * config.levenberg_growth**attempt
        for attempt in range(config.max_levenberg_attempts)
    )
    for shift in shifts:
        system = matrix if shift == 0.0 else raised(matrix, shift * diagonal_scale)
        try:
            decomposition = _decomposed(system, config)
            step = decomposition.solve(score)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not np.all(np.isfinite(step)):
            continue
        residual = _solve_residual(system, step, score, decomposition, config.residual_tolerance)
        directional_derivative = float(score @ step)
        ascent_floor = (
            np.finfo(float).eps * float(np.linalg.norm(score)) * float(np.linalg.norm(step))
        )
        if residual <= config.residual_tolerance and directional_derivative > ascent_floor:
            return _Direction(
                step=_readonly(step),
                decomposition=decomposition,
                levenberg_shift=float(shift),
                residual=residual,
            )
    raise DenseSolverError("unable to construct a certified ascent direction")


def _solve_coefficient_direction(
    context: _SolverContext,
    matrix: NDArray,
    score: NDArray,
    config: DenseSolverConfig,
) -> _Direction:
    face = _subspace(context)
    if face is None:
        return _solve_direction(matrix, score, config)
    reduced = _solve_direction(
        face.reduce_matrix(matrix),
        face.reduce_vector(score),
        config,
    )
    return replace(reduced, step=face.lift_vector(reduced.step))


def _cap_predictor_step(
    context: _SolverContext,
    state: _AcceptedState,
    step: NDArray,
    maximum: float,
) -> tuple[NDArray[np.float64], float]:
    """The step, shortened to move no predictor further than ``maximum`` of its typical sizes."""
    if context.chunk_size is not None:
        sized = step / context.score_units.size
        if chunking.predictor_change_within(context.layout, sized, maximum, context.pass_factors):
            return _readonly(step), 1.0
        maximum_change = chunking.maximum_chunked_predictor_change(
            context.layout,
            sized,
            chunk_size=context.chunk_size,
            pass_factors=context.pass_factors,
        )
    else:
        if state.eta is None:
            raise RuntimeError("dense accepted state is missing predictor values")
        proposed = state.coefficients + step
        if context.dense_matrices is None:
            raise RuntimeError("dense solver context is missing predictor matrices")
        proposed_eta = _evaluate_predictors_from_matrices(
            context.layout,
            proposed,
            context.dense_matrices,
        )
        change = np.abs(proposed_eta - state.eta) / context.predictor_sizes
        maximum_change = float(np.max(change, initial=0.0))
    scale = 1.0 if maximum_change <= maximum else maximum / maximum_change
    return _readonly(scale * step), float(scale)


def _wall_step_unsettled(
    context: _SolverContext,
    state: _AcceptedState,
    geometry: DenseJointGeometry,
    config: DenseSolverConfig,
) -> bool:
    """Whether the next Newton step still carries a row near a wall towards it.

    A pressed fit keeps such a step however far it runs, while an interior fit
    stopped at a loose tolerance can show one too and loses it within a few more
    iterations; the wall disclosure needs the two apart.
    """
    if not isinstance(context.family, WallDisclosingFamily):
        return False
    rows = wall_rows(context.family, context.layout, state.coefficients, state.theta)
    if rows is None:
        return False
    try:
        direction = _solve_coefficient_direction(
            context, geometry.penalized_curvature, geometry.score_penalized, config
        )
    except DenseSolverError:
        return False
    return bool(np.any(rows.near & (outward_step(rows, direction.step) >= PRESSED_STEP)))


def _run_iterations(
    context: _SolverContext,
    initial_state: _AcceptedState,
    config: DenseSolverConfig,
    *,
    initial_geometry: DenseJointGeometry | None = None,
    stop_policy: _StopPolicy,
    trial: bool = False,
    start_iteration: int = 0,
    phase_recorder: FitPhaseRecorder | None = None,
) -> _OptimizationRun:
    state = initial_state
    observed_geometry: DenseJointGeometry | None = None
    history: list[SolverIteration] = []
    objective_relative_change = 0.0
    step_relative = 0.0
    geometry = (
        _measured_geometry(
            context,
            state,
            config.coefficient_curvature,
            phase_recorder,
        )
        if initial_geometry is None
        else initial_geometry
    )

    def finish(
        converged: bool,
        reason: ConvergenceReason,
        score_relative: float,
        *,
        no_step: bool = False,
    ) -> _OptimizationRun:
        # Reads the loop's current state; ``no_step`` records an exit that made no
        # movement, instead of the last accepted step's relative changes.
        return _OptimizationRun(
            state=state,
            geometry=geometry,
            observed_geometry=observed_geometry,
            history=tuple(history),
            converged=converged,
            reason=reason,
            score_relative=score_relative,
            objective_relative_change=0.0 if no_step else objective_relative_change,
            step_relative=0.0 if no_step else step_relative,
        )

    tie = limited_slope(context.family, context.layout)
    edges = 0  # Consecutive accepted steps shortened after a trial fell outside the domain.
    for local_iteration in range(config.max_iterations):
        score_relative = _optimization_score_relative(
            context,
            geometry.score_penalized,
            state.penalized_optimizing_log_likelihood,
        )
        # A score within its own rounding floor, whose Newton correction is
        # certified not to change the objective, cannot be resolved further:
        # another step only follows round-off.
        if score_relative <= config.tolerance or (
            config.coefficient_curvature == "observed"
            and _score_within_rounding_floor(
                config=config,
                penalty=context.penalty,
                coefficients=state.coefficients,
                score=geometry.score_penalized,
                penalized_curvature=geometry.penalized_curvature,
                face=_subspace(context),
                objective=state.penalized_optimizing_log_likelihood,
                tolerance=config.tolerance,
                score_units=context.score_units,
                score_normals=context.score_normals,
            )
        ):
            return finish(True, "score", score_relative)
        # Refuse a smoothing-search trial after two consecutive steps meet the domain edge
        # so the search tries a shorter step. Leave standalone and initial fits unrestricted:
        # an inverse-link Gamma mean can cross zero twice on its way to an interior maximum.
        if trial and edges == 2:
            return finish(False, "line_search_failed", score_relative)

        try:
            with measure_phase(phase_recorder, "coefficient_decomposition_solve"):
                direction = _solve_coefficient_direction(
                    context,
                    geometry.penalized_curvature,
                    geometry.score_penalized,
                    config,
                )
        except DenseSolverError:
            # No Levenberg damping of the curvature gives a certified ascent
            # direction. The accepted state is the best one reached: stop there,
            # unconverged, and let the fit disclose why instead of raising.
            return finish(False, "no_ascent_direction", score_relative)
        optimization_score = _optimization_score(context, geometry.score_penalized)
        with measure_phase(phase_recorder, "likelihood_evaluation"):
            capped_step, step_scale = _cap_predictor_step(
                context,
                state,
                direction.step,
                config.max_predictor_step,
            )
        accepted: _AcceptedState | None = None
        accepted_geometry = None
        alpha = 1.0
        backtracks = 0
        distinct_finite_trial_evaluated = False
        reached_identical_candidate = False
        unread = refines = settled = False
        for attempt in range(config.max_backtracks + 1):
            candidate_coefficients = state.coefficients + alpha * capped_step
            if tie is not None:
                _, at, limit = tie
                candidate_coefficients[at] = np.clip(candidate_coefficients[at], -limit, limit)
            if context.coefficient_face is not None:
                candidate_coefficients = context.coefficient_face.project(candidate_coefficients)
            applied_step = candidate_coefficients - state.coefficients
            if np.array_equal(candidate_coefficients, state.coefficients):
                reached_identical_candidate = True
                break
            # Only the immediate first ordinary chunked trial owns speculative
            # geometry. Rejected backtracks and certification keep their screens.
            screen = stop_policy == "ordinary" and context.chunk_size is None and attempt > 0
            fused = (
                _evaluate_fused_trial(
                    context, candidate_coefficients, config.coefficient_curvature, phase_recorder
                )
                if stop_policy == "ordinary"
                and attempt == 0
                and _fused_first_trial_eligible(context)
                else None
            )
            candidate = (
                fused[0]
                if fused is not None
                else _evaluate_state(
                    context,
                    candidate_coefficients,
                    phase_recorder=phase_recorder,
                    derivative_order=0 if screen else 2,
                )
            )
            unread |= candidate is None
            directional_derivative = float(geometry.score_penalized @ applied_step)
            required = (
                state.penalized_optimizing_log_likelihood
                + config.armijo_constant * directional_derivative
            )
            if screen:
                candidate = (
                    _evaluate_state(
                        context,
                        candidate_coefficients,
                        phase_recorder=phase_recorder,
                        prepared=candidate,
                    )
                    if candidate is not None
                    and candidate.penalized_optimizing_log_likelihood >= required
                    else None
                )
            if candidate is not None:
                distinct_finite_trial_evaluated = True
            if (
                candidate is not None
                and candidate.penalized_optimizing_log_likelihood >= required
                and (
                    stop_policy == "ordinary"
                    or candidate.penalized_optimizing_log_likelihood
                    > state.penalized_optimizing_log_likelihood
                )
            ):
                accepted_geometry = None if fused is None else fused[1]
                if accepted_geometry is None and context.chunk_size is not None:
                    # A chunked trial whose geometry the family refuses is
                    # backtracked from, as a dense trial is, not accepted and raised.
                    try:
                        accepted_geometry = _measured_geometry(
                            context,
                            candidate,
                            config.coefficient_curvature,
                            phase_recorder,
                        )
                    except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
                        accepted_geometry = None
                if accepted_geometry is not None or context.chunk_size is None:
                    accepted = candidate
                    fused = None
                    break
            fused = None
            # When rounding hides the Armijo margin, judge the full step by its score (Hager and
            # Zhang 2005, sec. 4). If refused on an ordinary fit and rounding hides the whole gain,
            # stop backtracking (shorter steps gain even less); otherwise backtrack on overshoot.
            if attempt == 0:
                refines, settled = _objective_cannot_judge_the_correction(
                    context, config, direction, step_scale, optimization_score, state
                )
                if refines:
                    accepted_geometry = _refined_geometry(
                        context, config, candidate, direction, optimization_score, phase_recorder
                    )
                if accepted_geometry is not None:
                    accepted = candidate
                if accepted is not None or (settled and stop_policy == "ordinary"):
                    break
            if attempt == config.max_backtracks:
                break
            alpha *= config.backtrack_factor
            backtracks += 1
        if accepted is None:
            # Exhausting finite trials can be rounding-limited even when a
            # small coefficient never becomes bit-identical. The same retained
            # stationarity proof is required; line-search failure is no proof.
            if stop_policy == "ordinary" and (
                reached_identical_candidate or distinct_finite_trial_evaluated
            ):
                certified, measured_observed = _objective_and_step_is_certified(
                    context,
                    config,
                    geometry,
                    state,
                    direction,
                    score_relative,
                    phase_recorder,
                )
                if measured_observed is not None:
                    observed_geometry = measured_observed
                del measured_observed
                if certified:
                    return finish(True, "objective_and_step", score_relative, no_step=True)
            settled = settled and refines and stop_policy == "score_only"
            return finish(
                settled,
                "resolution_limited_stationarity" if settled else "line_search_failed",
                score_relative,
            )

        if accepted_geometry is None:
            accepted_geometry = _measured_geometry(
                context,
                accepted,
                config.coefficient_curvature,
                phase_recorder,
            )
        if not np.max(row_maxima(accepted_geometry.data_curvature)) < _LARGEST_CURVATURE or (
            _drowned(context, accepted_geometry.data_curvature)
        ):
            # Stop at the prior state before a collapsing spread dominates the sum or overflows.
            return finish(False, "line_search_failed", score_relative)
        objective_relative_change = abs(
            accepted.penalized_optimizing_log_likelihood - state.penalized_optimizing_log_likelihood
        ) / context.score_units.scale(state.penalized_optimizing_log_likelihood)
        accepted_step = accepted.coefficients - state.coefficients
        step_relative = context.score_units.step_relative(accepted_step, accepted.coefficients)
        accepted_score_relative = _optimization_score_relative(
            context,
            accepted_geometry.score_penalized,
            accepted.penalized_optimizing_log_likelihood,
        )
        condition = direction.decomposition.pre_truncation_condition
        history.append(
            SolverIteration(
                iteration=start_iteration + local_iteration + 1,
                objective_before=state.penalized_optimizing_log_likelihood,
                objective_after=accepted.penalized_optimizing_log_likelihood,
                objective_relative_change=objective_relative_change,
                step_relative=step_relative,
                score_relative=accepted_score_relative,
                step_scale=step_scale * alpha,
                backtracks=backtracks,
                levenberg_shift=direction.levenberg_shift,
                rank=direction.decomposition.rank,
                condition_estimate=(float(condition) if np.isfinite(condition) else None),
                solve_residual=direction.residual,
            )
        )
        state = accepted
        edges = edges + 1 if unread else 0
        # A refused certificate may survive a terminal exit, but never a
        # coefficient transition. Context, penalty and precision are fixed
        # for this run; no evidence is shared across independent fits.
        observed_geometry = None
        geometry = accepted_geometry
        if stop_policy == "score_only":
            if accepted_score_relative <= config.tolerance:
                return finish(True, "score", accepted_score_relative)
            continue
        if objective_relative_change <= config.tolerance and step_relative <= config.tolerance:
            certified, measured_observed = _objective_and_step_is_certified(
                context,
                config,
                geometry,
                state,
                direction,
                accepted_score_relative,
                phase_recorder,
            )
            if measured_observed is not None:
                observed_geometry = measured_observed
            del measured_observed
            if certified:
                return finish(True, "objective_and_step", accepted_score_relative)
            # A distinct tiny step is still progress: keep the iteration budget;
            # only an identical candidate returns ``line_search_failed`` below.
        if (
            objective_relative_change <= config.tolerance
            and accepted_score_relative <= config.tolerance
        ):
            return finish(True, "objective_and_score", accepted_score_relative)

    return finish(
        False,
        "max_iterations",
        _optimization_score_relative(
            context,
            geometry.score_penalized,
            state.penalized_optimizing_log_likelihood,
        ),
    )


def _reuse_observed_initial_result(
    context: _SolverContext,
    coefficients: NDArray[np.float64],
    session: _DenseObservedReuseSession,
    source: DenseSolverResult,
    owner: _DenseObservedReuseOwner,
) -> tuple[_AcceptedState, DenseJointGeometry] | None:
    """Re-penalize a certified same-session endpoint without likelihood refresh."""
    if source.eta is None or source.theta is None:
        raise ValueError("observed endpoint reuse requires retained predictor and parameter rows")
    optimizing = source.optimizing_log_likelihood
    if (
        context.coefficient_face is not None
        or context.coefficient_curvature != "observed"
        or source.family_likelihood_plan_identifier != context.likelihood_plan.plan_identifier
        or optimizing is None
        or not np.array_equal(coefficients, source.coefficients)
    ):
        return None

    if context.chunk_size is None:
        if not session.remembers(source, owner) or context.dense_matrices is None:
            return None
        eta = _evaluate_predictors_from_matrices(
            context.layout,
            coefficients,
            context.dense_matrices,
        )
        if not np.array_equal(eta, source.eta):
            return None
        theta = _theta_from_eta(context, eta)
        if not np.array_equal(theta, source.theta):
            return None

        score_data = source.terminal_score + source.penalty @ coefficients
        data_curvature = np.asarray(source.terminal_data_curvature, dtype=np.float64)
        formation = session._results[id(source)][2]
    else:
        record = session._chunk_results.get(id(source))
        if (
            record is None
            or record.source() is not source
            or not record.owner.matches(owner)
            or source.resolved_chunk_size != context.chunk_size
            or source.execution_backend_identifier != CHUNKED_EXECUTION_BACKEND_IDENTIFIER
            or not np.array_equal(coefficients, record.coefficients)
        ):
            return None
        if not session.owns_design and not chunking.predictions_are(
            context.layout,
            coefficients,
            source.eta,
            source.theta,
            chunk_size=context.chunk_size,
            pass_factors=context.pass_factors,
        ):
            return None
        score_data = record.score_data
        data_curvature = record.data_curvature
        formation = record.formation
    if isinstance(data_curvature, Arrow) != isinstance(context.penalty, Arrow):
        return None

    penalty_value = _half_penalty_quadratic(context.penalty, coefficients, context.penalty_entries)
    penalized_optimizing = float(optimizing - penalty_value) - context.layout.tilt(coefficients)
    penalized_reported = float(source.log_likelihood - penalty_value)
    geometry = DenseJointGeometry.taking(
        score_data=score_data,
        score_penalized=score_data - context.penalty @ coefficients,
        data_curvature=data_curvature,
        penalty=context.penalty,
        formation=formation,
        held=source.held,
    )
    if not (
        np.isfinite(penalized_optimizing)
        and np.isfinite(penalized_reported)
        and np.all(np.isfinite(geometry.score_penalized))
        and is_finite(geometry.penalized_curvature)
    ):
        return None

    state = _AcceptedState(
        coefficients=source.coefficients,
        eta=source.eta if context.chunk_size is None else None,
        theta=source.theta if context.chunk_size is None else None,
        derivatives=None,
        fisher_curvature_packed=None,
        optimizing_log_likelihood=float(optimizing),
        parameter_independent_carrier=source.parameter_independent_carrier,
        log_likelihood=source.log_likelihood,
        penalized_optimizing_log_likelihood=penalized_optimizing,
        penalized_log_likelihood=penalized_reported,
    )
    return state, geometry


def _geometry_from(
    context: _SolverContext,
    state: _AcceptedState,
    source: chunking.CurvatureSource,
    config: DenseSolverConfig,
    coefficient_geometry: DenseJointGeometry,
    held: DenseJointGeometry | None,
    phase_recorder: FitPhaseRecorder | None,
) -> DenseJointGeometry:
    """The geometry for ``source``: the run's own, else one already held, else measured."""

    if config.coefficient_curvature == source:
        return coefficient_geometry
    if held is not None:
        return held
    return _measured_geometry(context, state, source, phase_recorder)


def _certified_terminal_curvature(
    context: _SolverContext,
    state: _AcceptedState,
    curvature: CurvatureDecision,
    geometry: DenseJointGeometry,
    phase_recorder: FitPhaseRecorder | None,
) -> CurvatureDecision:
    """The accepted terminal decision, its rank certified against forming the matrix.

    ``certificate.certify_terminal_rank`` reads the rows of the accepted
    curvature source once at most, and only when a direction lies within the
    formation bound of the cut. Newton steps keep the formed decision. A row
    pass that cannot evaluate the state it accepted, or runs out of memory,
    keeps the formed decision, marked uncertified: the fit is disclosed, never
    refused. A semidefinite matrix left indefinite by rounding does the same.
    """
    formation = geometry.formed()
    if formation is None:
        return curvature
    source = curvature.telemetry.actual_source
    if source not in ("observed", "fisher", "nearest_semidefinite"):
        return curvature
    if context.chunk_size is None:
        if context.dense_matrices is None:
            return curvature

        def channels() -> NDArray[np.float64]:
            evaluated = state
            if evaluated.derivatives is None:
                evaluated = _evaluate_state(
                    context, state.coefficients, phase_recorder=phase_recorder
                )
            if evaluated is None or evaluated.derivatives is None:
                raise FloatingPointError("terminal state has no curvature channels")
            return _dense_curvature_channels(context, evaluated, source)

        rows = rank_certificate.dense_rows(context.layout, context.dense_matrices, channels)
    else:
        rows = rank_certificate.chunked_rows(context, state.coefficients, source, formation)
    try:
        return rank_certificate.certify_terminal_rank(
            curvature,
            formation,
            layout=context.layout,
            penalized=geometry.penalized_curvature,
            penalty=geometry.penalty,
            face=context.coefficient_face,
            rows=rows,
            product_roundings=rank_certificate.product_roundings(context.layout, formation),
        )
    except (
        _NumericalEvaluationError,
        _IndefiniteGramError,
        FloatingPointError,
        OverflowError,
        MemoryError,
        np.linalg.LinAlgError,
    ):
        return replace(curvature, telemetry=replace(curvature.telemetry, certified=False))


# The size of R's lm.fit default QR tolerance, used here on centred columns.
_DESIGN_DEPENDENCY_TOLERANCE = 1e-7


def _beside(rank: RankDecomposition, matrix: Matrix) -> Matrix:
    """``matrix`` as a result holds it: an arrow only beside a rank that its blocks decided."""
    return matrix if by_blocks(rank) else np.asarray(matrix, dtype=np.float64)


def _drops_design_aliases(layout: StackedLayout, null: NDArray) -> bool:
    """Whether every dropped direction is a near-dependency of the design itself.

    ``X N ~ 0`` is an alias; a direction only the weights flatten is a likelihood boundary
    (Lesaffre and Marx 1993). ``rho = ||X N|| / ||C N||`` on unit columns (Belsley, Kuh and
    Welsch 1980) centred beside an intercept (Marquardt and Snee 1975), so no unit, origin
    or response decides. The span is an alias when ``rho <= 1e-7`` throughout it (``1e-7`` is
    R's ``lm.fit`` size, read on centred columns, not R's test), or when ``X N`` is
    rounding, ``2 k gamma_k`` of the uncentred norms (a constant column, 0 / 0 centred). A
    centred square within its cancellation, ``3 gamma_{n+2} sum x^2`` (Chan, Golub and LeVeque 1983),
    counts as zero, which can only refuse an alias. Columns are scaled to unit maximum (the
    test is basis-free); a non-finite span is not an alias.
    """
    null = null / np.max(np.abs(null), axis=0)
    width = null.shape[1]
    design_gram = np.zeros((width, width))
    scale_gram = np.zeros((width, width))
    rounding_gram = np.zeros((width, width))
    for state in layout.predictors:
        local = null[state.coefficient_slice]
        if not np.any(local):
            continue
        design = state.design
        squared = np.concatenate(
            [np.diag(group.gram(np.ones(design.n))) for group in design.group_matrices] or [[]]
        )
        intercept = state.intercept_index is not None
        if intercept:
            squared = np.concatenate(([float(design.n)], squared))
        slopes = local[int(intercept) :]
        for column in range(width):
            projected = np.full(design.n, local[0, column] if intercept else 0.0)
            if design.p:
                projected += design.matvec(slopes[:, column])
            back = design.rmatvec(projected) if design.p else np.empty(0)
            if intercept:
                back = np.concatenate(([projected.sum()], back))
            design_gram[:, column] += local.T @ back
        rounding_gram += local.T @ (squared[:, None] * local)
        if intercept:
            means = design.rmatvec(np.ones(design.n)) / design.n if design.p else squared[1:]
            centred = squared[1:] - design.n * means**2
            centred[centred <= 3.0 * gamma(design.n + 2) * squared[1:]] = 0.0
            squared[1:] = centred
            local = np.vstack((local[:1] + means @ slopes, slopes))
        scale_gram += local.T @ (squared[:, None] * local)
    resolution = (2.0 * null.shape[0] * gamma(null.shape[0])) ** 2
    difference = (
        0.5 * (design_gram + design_gram.T)
        - _DESIGN_DEPENDENCY_TOLERANCE**2 * scale_gram
        - resolution * rounding_gram
    )
    return bool(np.all(np.isfinite(difference)) and np.linalg.eigvalsh(difference)[-1] <= 0.0)


def _reduced_fit_is_stationary(
    run: _OptimizationRun,
    retained: RetainedCoordinates,
    rank: RankDecomposition,
    units: ScoreUnits,
    config: DenseSolverConfig,
) -> bool:
    """Whether a fit on the retained coefficients is also stationary for the full problem.

    The optimum under ``beta_J = 0`` is the full problem's when that constraint's
    multiplier vanishes (Lawson and Hanson 1974, ch. 23), read net of the retained
    score, ``d = N_J^-T N'g`` with ``N`` the dropped null basis: ``X N`` and ``S N``
    vanish for an alias, so ``d`` is rounding. Read this covector in the same
    centred predictor units as the main fit.
    """
    if not run.converged:
        return False
    null = rank.null_basis()
    null = null / np.max(np.abs(null), axis=0)
    score = np.asarray(run.geometry.score_penalized, dtype=np.float64)
    try:
        multiplier = np.linalg.solve(null[retained.dropped].T, null.T @ score)
    except np.linalg.LinAlgError:
        return False
    full = np.zeros_like(score)
    full[retained.dropped] = multiplier
    # The certified design may alias a column constant to the last bit with
    # its intercept. Its dropped multiplier has no resolved variation to
    # divide by. Use its level only there, never for the live score.
    level = np.abs(units.centre)
    constant = retained.dropped & (units.spread <= np.finfo(float).eps * level)
    if np.any(constant):
        units = replace(units, spread=np.where(constant, level, units.spread))
    objective = run.state.penalized_optimizing_log_likelihood
    return units.relative(full, objective) <= config.tolerance


def _vanished_state(
    context: _SolverContext, state: _AcceptedState, geometry: DenseJointGeometry
) -> _AcceptedState | None:
    """Return ``state`` moved to ``family.vanished_at`` when constant tied predictors have left.

    Applies when both coefficients carry zero data curvature and replacing them with
    ``vanished_at`` keeps the penalised log-likelihood within ``_UNSEEN`` slack. Without this,
    a steep stopped slope can reintroduce the vanished probability on new rows outside the
    training mean range. Returns ``None`` otherwise.
    """
    if (tie := limited_slope(context.family, context.layout)) is None:
        return None
    at, limit = list(tie[:2]), context.family.vanished_at
    if np.any(geometry.data_curvature.diagonal()[at]) or np.array_equal(
        state.coefficients[at], limit
    ):
        return None
    coefficients = state.coefficients.copy()
    coefficients[at] = limit
    found = _evaluate_state(context, coefficients)
    objective = state.penalized_optimizing_log_likelihood
    slack = _UNSEEN * context.score_units.scale(objective)
    kept = found is not None and found.penalized_optimizing_log_likelihood >= objective - slack
    return found if kept else None


def _representative_state(
    context: _SolverContext,
    state: _AcceptedState,
    rank: RankDecomposition,
    retained: RetainedCoordinates,
    phase_recorder: FitPhaseRecorder | None,
) -> _AcceptedState | None:
    """The terminal state projected onto its certified representative: the reduced fit's start.

    Newton steps decide their rank uncertified and can leave ``beta``
    anywhere along the null space the terminal decision drops. The
    representative is ``beta - N N_J^-1 beta_J``, ``N`` the null basis of
    the penalized curvature: ``beta_J = 0``, and an exact alias's predictors
    and penalty move by rounding alone, so it is already the reduced
    optimum. ``None`` when ``N_J`` is singular or the likelihood there is
    not finite.
    """
    dropped = retained.dropped
    null = rank.null_basis()
    try:
        along = np.linalg.solve(null[dropped], state.coefficients[dropped])
    except np.linalg.LinAlgError:
        return None
    coefficients = state.coefficients - null @ along
    coefficients[dropped] = 0.0
    return _evaluate_state(context, coefficients, phase_recorder=phase_recorder)


def _discarded_newton_direction(
    context: _SolverContext,
    state: _AcceptedState,
    discarded: NDArray,
    slopes: NDArray,
    source: AcceptedCurvatureKind,
    phase_recorder: FitPhaseRecorder | None,
) -> NDArray[np.float64]:
    """The Newton direction of the discarded subspace, in its basis ``N``.

    A gain is coordinate-free only in the curvature's metric (the Newton
    decrement, Boyd & Vandenberghe §9.5), so the subspace needs its own
    ``N'HN``. The factored ``H`` cannot supply it: ``X'WX`` cancels a column
    far from zero at the square of its level over its spread (Higham 2002,
    ch. 20), which is what dropped the contrast. Summed over the rows of
    ``X N`` it cancels once, as the predictors do.

    Each direction is read in units of its own curvature (unit diagonal: van der Sluis 1969).
    Below ``k eps`` of the largest it is flat and gets no step, as do rows that cannot be read.
    """
    if source not in ("observed", "fisher", "nearest_semidefinite"):
        return np.zeros_like(slopes)
    try:
        with measure_phase(phase_recorder, "curvature_gradient_assembly"):
            if context.chunk_size is not None:
                data = chunking.chunked_subspace_curvature(
                    context.family,
                    context.layout,
                    context.response,
                    context.likelihood_plan,
                    state.coefficients,
                    discarded,
                    chunk_size=context.chunk_size,
                    curvature_source=source,
                    likelihood_cache=context.likelihood_cache,
                )
            else:
                if context.dense_matrices is None:
                    raise RuntimeError("dense solver context is missing predictor matrices")
                # A reused endpoint carries no row derivatives.
                rows = (
                    _evaluate_state(context, state.coefficients, phase_recorder=phase_recorder)
                    if state.derivatives is None
                    else state
                )
                if rows is None or rows.derivatives is None:
                    return np.zeros_like(slopes)
                moves = np.stack(
                    [
                        matrix @ discarded[predictor.coefficient_slice]
                        for predictor, matrix in zip(
                            context.layout.predictors, context.dense_matrices, strict=True
                        )
                    ],
                    axis=1,
                )
                data = chunking.subspace_row_curvature(
                    moves, _dense_curvature_channels(context, rows, source)
                )
        penalty = discarded.T @ context.penalty @ discarded
        curvature = data + 0.5 * (penalty + penalty.T)
        # A direction with no curvature of its own is flat: an infinite unit zeroes it.
        own = np.diag(curvature)
        unit = np.sqrt(np.where(own > 0.0, own, np.inf))
        values, vectors = np.linalg.eigh(curvature / unit[:, None] / unit)
    except (
        _NumericalEvaluationError,
        FloatingPointError,
        OverflowError,
        MemoryError,
        ValueError,
        np.linalg.LinAlgError,
    ):
        # The trial is optional: a row pass that fails or runs out of memory leaves the fit as is.
        return np.zeros_like(slopes)
    keep = values > len(values) * np.finfo(np.float64).eps * values[-1]
    return vectors[:, keep] @ ((vectors[:, keep].T @ (slopes / unit)) / values[keep]) / unit


def _terminal_step_improves_objective(
    context: _SolverContext,
    state: _AcceptedState,
    score: NDArray,
    rank: RankDecomposition,
    discarded: NDArray | None,
    telemetry: CurvatureTelemetry,
    config: DenseSolverConfig,
    phase_recorder: FitPhaseRecorder | None,
) -> bool:
    """Test whether a terminal direction improves the likelihood beyond tolerance.

    A flat likelihood can have a small gradient even in predictor units.
    The Newton decrement (Boyd & Vandenberghe §9.5) measures improvement in
    objective units. Use the terminal factor on its retained space. A
    fallback metric or cancellation can distort its prediction, so only an
    actual improvement above tolerance contradicts the coefficient stop.
    """
    face = context.coefficient_face
    retained_score = score if face is None else face.reduce_vector(score)
    objective = state.penalized_optimizing_log_likelihood
    limit = max(config.tolerance * context.score_units.scale(objective), abs(np.spacing(objective)))

    def improves(candidate: NDArray) -> bool:
        if not np.all(np.isfinite(candidate)):
            return False
        if face is not None:
            candidate = face.project(candidate)
        trial = _evaluate_state(
            context, candidate, phase_recorder=phase_recorder, derivative_order=0
        )
        return trial is not None and trial.penalized_optimizing_log_likelihood - objective > limit

    if discarded is not None:
        # Follow the score jointly in the discarded coordinates. Scale the trial
        # to a linear gain of twice the limit, then measure the actual gain since
        # a link wall or limiting distribution can flatten the likelihood.
        with np.errstate(over="ignore", invalid="ignore"):
            slopes = discarded.T @ score
            slope = np.hypot.reduce(slopes)
            if slope > 0.0 and np.isfinite(slope):
                direction = discarded @ (slopes / slope)
                if improves(state.coefficients + (2.0 * limit / slope) * direction):
                    return True
                if discarded.shape[1] > 1:
                    # The score's direction is steepest only in the basis's units, so a
                    # stiff contrast can hide a soft one's gain. Several directions also
                    # take their Newton direction, scaled the same way: on a quadratic
                    # it gains the limit exactly when the subspace's optimum does. One
                    # direction has no other.
                    ascent = _discarded_newton_direction(
                        context, state, discarded, slopes, telemetry.actual_source, phase_recorder
                    )
                    gain = float(slopes @ ascent)
                    if limit < 0.5 * gain < np.inf and improves(
                        state.coefficients + (2.0 * limit / gain) * (discarded @ ascent)
                    ):
                        return True
    if not telemetry.certified:
        return False
    if rank.cholesky_factor is not None and telemetry.actual_source == "observed":
        # The policy already measured the smallest eigenvalue in these coordinates.
        # Deduct the eigensolver's absolute accuracy, using ||H|| <= trace(H)
        # <= p max(diag(H)). Then g'H^-1 g <= p ||g||_inf^2 / lambda_min.
        # This screens a negligible gain without another solve. A flat direction
        # or a factor obtained from the rows still gets its actual correction.
        p = rank.width
        scale = float(np.max(rank.column_scale))
        lower = telemetry.minimum_eigenvalue - (p * _eigensolver_relative_bar(p) * scale) * scale
        if lower > 0.0 and np.max(np.abs(retained_score)) < np.sqrt(lower) * np.sqrt(limit / p):
            return False
    correction = rank.solve(retained_score)
    if not np.all(np.isfinite(correction)):
        return False
    predicted_gain = 0.5 * float(retained_score @ correction)
    if predicted_gain <= limit:
        return False
    # A full Newton correction can overshoot even on positive curvature.
    # Backtrack in coefficient space: the ordinary predictor cap has units
    # of its own, for example on an identity-linked mean.
    step = correction if face is None else face.lift_vector(correction)
    alpha = 1.0
    for _ in range(config.max_backtracks + 1):
        candidate = state.coefficients + alpha * step
        if np.array_equal(candidate, state.coefficients):
            break
        if improves(candidate):
            return True
        alpha *= config.backtrack_factor
    return False


def _fit_dense_fixed_lambda_core(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    penalty: NDArray,
    *,
    initial: NDArray | None = None,
    config: DenseSolverConfig | None = None,
    chunk_size: chunking.ChunkSize | None = None,
    phase_recorder: FitPhaseRecorder | None = None,
    coefficient_face: PenaltyFace | None = None,
    _reuse_session: _DenseObservedReuseSession | None = None,
    _reuse_source: DenseSolverResult | None = None,
    stop_policy: _StopPolicy,
) -> DenseSolverResult:
    """Fit one fixed-penalty likelihood, optionally in bounded row chunks."""
    solver_config = DenseSolverConfig() if config is None else config
    if not isinstance(solver_config, DenseSolverConfig):
        raise TypeError("config must be a DenseSolverConfig")
    if _reuse_session is not None and not isinstance(
        _reuse_session,
        _DenseObservedReuseSession,
    ):
        raise TypeError("_reuse_session must be a _DenseObservedReuseSession")
    if _reuse_source is not None and not isinstance(_reuse_source, DenseSolverResult):
        raise TypeError("_reuse_source must be a DenseSolverResult")
    reuse_owner = _DenseObservedReuseOwner(
        family=family,
        layout=layout,
        response=y,
        likelihood_plan=likelihood_plan,
        config=solver_config,
        chunk_size=chunk_size,
        coefficient_face=coefficient_face,
        stop_policy=stop_policy,
    )
    memoised: tuple[NDArray[np.float64], ...] | None = None
    if chunk_size is None:
        if _reuse_session is not None:
            memoised = _reuse_session.dense_matrices(layout, phase_recorder=phase_recorder)
        else:
            with measure_phase(phase_recorder, "dense_predictor_matrices"):
                memoised = dense_predictor_matrices(layout)
    context = _validated_context(
        family,
        layout,
        y,
        likelihood_plan,
        penalty,
        coefficient_curvature=solver_config.coefficient_curvature,
        chunk_size=chunk_size,
        coefficient_face=coefficient_face,
        dense_matrices=memoised,
        _reuse_session=_reuse_session,
    )
    with measure_phase(phase_recorder, "initialization"):
        if initial is None:
            initial_coefficients = _initial_coefficients(context)
        else:
            try:
                initial_coefficients = np.asarray(initial, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "initial must be a finite vector with the global layout shape"
                ) from exc
            if initial_coefficients.shape != (layout.n_coefficients,) or not np.all(
                np.isfinite(initial_coefficients)
            ):
                raise ValueError("initial must be a finite vector with the global layout shape")
            initial_coefficients = _readonly(initial_coefficients)
        if context.coefficient_face is not None:
            initial_coefficients = context.coefficient_face.project(initial_coefficients)
        reused = (
            None
            if _reuse_session is None or _reuse_source is None
            else _reuse_observed_initial_result(
                context,
                initial_coefficients,
                _reuse_session,
                _reuse_source,
                reuse_owner,
            )
        )
        if reused is None:
            reused = (
                _evaluate_fused_trial(
                    context,
                    initial_coefficients,
                    solver_config.coefficient_curvature,
                    phase_recorder,
                )
                if _fused_first_trial_eligible(context)
                else None
            )
        initial_state, initial_geometry = reused or (
            _evaluate_state(context, initial_coefficients, phase_recorder=phase_recorder),
            None,
        )
        unread = initial_geometry is None and _fused_first_trial_eligible(context)
        if (initial_state is None or unread) and _reuse_source is not None:
            # Retry from the accepted fit when a shifted start falls outside the likelihood
            # domain, or has a readable value whose fused chunked derivatives cannot be read.
            initial_coefficients = _reuse_source.coefficients
            initial_state = _evaluate_state(
                context, initial_coefficients, phase_recorder=phase_recorder
            )
        if initial_state is None:
            message = "initial coefficients do not define a finite valid likelihood state"
            reason = getattr(context.family, "no_start_reason", "")
            raise ValueError(f"{message}. {reason}" if reason else message)
    initial_optimizing_objective = initial_state.penalized_optimizing_log_likelihood
    initial_reported_objective = initial_state.penalized_log_likelihood

    run = _run_iterations(
        context,
        initial_state,
        solver_config,
        initial_geometry=initial_geometry,
        stop_policy=stop_policy,
        trial=_reuse_source is not None,
        phase_recorder=phase_recorder,
    )
    state = run.state
    coefficient_geometry = run.geometry
    history = list(run.history)
    converged = run.converged
    reason = run.reason
    score_relative = run.score_relative
    objective_relative_change = run.objective_relative_change
    step_relative = run.step_relative
    observed_geometry = run.observed_geometry

    def adopt(run: _OptimizationRun) -> None:
        nonlocal state, coefficient_geometry, converged, reason, score_relative
        nonlocal objective_relative_change, step_relative
        state = run.state
        coefficient_geometry = run.geometry
        history.extend(run.history)
        converged = run.converged
        reason = run.reason
        score_relative = run.score_relative
        objective_relative_change = run.objective_relative_change
        step_relative = run.step_relative

    def settled(
        run_context: _SolverContext, stopped: _OptimizationRun, start_iteration: int
    ) -> _OptimizationRun | None:
        # Continue a fit stopped with a row still moving towards a wall, at a
        # hundredth of the tolerance: a pressed fit keeps moving, an interior one
        # settles. Only a continuation that converges replaces the stop.
        if not (
            stopped.converged
            and _wall_step_unsettled(run_context, stopped.state, stopped.geometry, solver_config)
        ):
            return None
        continuation_config = replace(
            solver_config,
            max_iterations=solver_config.terminal_retry_iterations,
            tolerance=max(0.01 * solver_config.tolerance, 10.0 * np.finfo(np.float64).eps),
        )
        try:
            # timed with the terminal retry, so a fit that runs both records the phase twice
            with measure_phase(phase_recorder, "terminal_observed_retry_fallback"):
                continued = _run_iterations(
                    run_context,
                    stopped.state,
                    continuation_config,
                    initial_geometry=(
                        stopped.geometry if stopped.state.derivatives is None else None
                    ),
                    stop_policy=stop_policy,
                    trial=_reuse_source is not None,
                    start_iteration=start_iteration,
                    phase_recorder=phase_recorder,
                )
        except DenseSolverError:
            return None
        return continued if continued.converged else None

    continued = settled(context, run, len(history))
    del run
    if continued is not None:
        adopt(continued)
        observed_geometry = continued.observed_geometry
    del continued
    if (vanished := _vanished_state(context, state, coefficient_geometry)) is not None:
        state, observed_geometry = vanished, None
        coefficient_geometry = _measured_geometry(
            context, state, solver_config.coefficient_curvature, phase_recorder
        )

    with measure_phase(phase_recorder, "terminal_observed_retry_fallback"):
        # The stopped state's decision, and after a rank-deficient one the reduced fit's.
        reduced: RetainedCoordinates | None = None
        discarded = None
        iteration_context = context
        while True:
            observed_geometry = _geometry_from(
                context,
                state,
                "observed",
                solver_config,
                coefficient_geometry,
                observed_geometry,
                phase_recorder,
            )
            fisher_available = context.fisher_family is not None
            requested_terminal_curvature = observed_geometry.penalized_curvature
            terminal_fisher_geometry: DenseJointGeometry | None = None
            # Filled only if the policy asks for its last fallback.
            terminal_semidefinite_geometry: list[DenseJointGeometry] = []
            if context.coefficient_face is not None and context.coefficient_face.reduced_width == 0:
                empty_matrix = _readonly(np.zeros((0, 0), dtype=np.float64))
                empty_rank = decompose_gram(empty_matrix)
                curvature = CurvatureDecision(
                    matrix=empty_matrix,
                    decomposition=empty_rank,
                    telemetry=CurvatureTelemetry(
                        requested_source="observed",
                        actual_source="observed",
                        reason=None,
                        minimum_eigenvalue=0.0,
                        rank=0,
                        condition_estimate=None,
                        fallback_count=0,
                        matrix_kind="penalized",
                    ),
                    retry_required=False,
                    state=CurvaturePolicyState(),
                )
            else:
                curvature = resolve_curvature(
                    "observed",
                    _policy_curvature(context, requested_terminal_curvature),
                    state=CurvaturePolicyState(),
                    matrix_kind="penalized",
                )
            if curvature.retry_required:
                retry_tolerance = max(
                    solver_config.tolerance * solver_config.terminal_retry_tolerance_factor,
                    10.0 * np.finfo(np.float64).eps,
                )
                retry_config = replace(
                    solver_config,
                    max_iterations=solver_config.terminal_retry_iterations,
                    tolerance=retry_tolerance,
                )
                try:
                    retry = _run_iterations(
                        iteration_context,
                        state,
                        retry_config,
                        initial_geometry=(
                            coefficient_geometry if state.derivatives is None else None
                        ),
                        stop_policy=stop_policy,
                        trial=_reuse_source is not None,
                        start_iteration=len(history),
                        phase_recorder=phase_recorder,
                    )
                except DenseSolverError:
                    # The mandatory tighter attempt has still occurred.  Preserve the
                    # accepted state and let the explicit curvature policy record the
                    # Fisher fallback rather than relabeling a failed solve as success.
                    retry = None
                if retry is not None and retry.reason == "no_ascent_direction":
                    # A retry that ran out of ascent directions is a failed solve
                    # too, handled as one: the main run's state and verdict stand.
                    retry = None
                if retry is not None:
                    adopt(retry)
                    observed_geometry = _geometry_from(
                        context,
                        state,
                        "observed",
                        retry_config,
                        coefficient_geometry,
                        retry.observed_geometry,
                        phase_recorder,
                    )
                    del retry
                fisher_matrix = None
                # A dense reused endpoint (or failed retry) carries no row derivatives,
                # so evaluate it once more at the same coefficients for row geometry.
                fallback_state = state
                if context.chunk_size is None and state.derivatives is None:
                    evaluated = _evaluate_state(
                        context,
                        state.coefficients,
                        phase_recorder=phase_recorder,
                    )
                    if evaluated is not None:
                        fallback_state = evaluated
                if fisher_available:
                    try:
                        fisher_geometry = _geometry_from(
                            context,
                            fallback_state,
                            "fisher",
                            retry_config,
                            coefficient_geometry,
                            None,
                            phase_recorder,
                        )
                    except (_NumericalEvaluationError, FloatingPointError, OverflowError):
                        # Expected information the family cannot represent at this
                        # state is no fallback; the semidefinite one below is.
                        fisher_geometry = None
                    if fisher_geometry is not None:
                        terminal_fisher_geometry = fisher_geometry
                        fisher_matrix = fisher_geometry.penalized_curvature

                def _nearest_semidefinite() -> NDArray[np.float64]:
                    geometry = _measured_geometry(
                        context,
                        fallback_state,
                        "nearest_semidefinite",
                        phase_recorder,
                    )
                    terminal_semidefinite_geometry.append(geometry)
                    return _policy_curvature(context, geometry.penalized_curvature)

                requested_terminal_curvature = observed_geometry.penalized_curvature
                curvature = resolve_curvature(
                    "observed",
                    _policy_curvature(context, requested_terminal_curvature),
                    fisher_matrix=(
                        None if fisher_matrix is None else _policy_curvature(context, fisher_matrix)
                    ),
                    semidefinite_fallback=_nearest_semidefinite,
                    state=curvature.state,
                    matrix_kind="penalized",
                )
            if (
                curvature.retry_required
                or curvature.matrix is None
                or curvature.decomposition is None
            ):
                raise RuntimeError("terminal curvature policy did not reach an accepted result")

            if curvature.telemetry.actual_source == "fisher":
                if terminal_fisher_geometry is None:
                    raise RuntimeError("Fisher fallback is missing its full curvature geometry")
                accepted_geometry = terminal_fisher_geometry
            elif curvature.telemetry.actual_source == "nearest_semidefinite":
                accepted_geometry = terminal_semidefinite_geometry[0]
            else:
                accepted_geometry = observed_geometry
            if not (
                context.coefficient_face is not None and context.coefficient_face.reduced_width == 0
            ):
                curvature = _certified_terminal_curvature(
                    context, state, curvature, accepted_geometry, phase_recorder
                )
            decomposition = curvature.decomposition
            if decomposition is None:  # the certificate keeps an accepted decomposition
                raise RuntimeError("terminal rank certificate lost the accepted decomposition")
            if decomposition.rank < decomposition.width:
                null = decomposition.null_basis()
                if context.coefficient_face is not None:
                    null = context.coefficient_face.null_basis @ null
                if not _drops_design_aliases(context.layout, null):
                    discarded = null
                    break
            if reduced is not None or context.coefficient_face is not None:
                break
            # Coefficients the design aliases are dropped (Wood, Pya and Saefken 2016,
            # sec. 3.1.2). A direction only the weights flatten keeps its state.
            reduced = RetainedCoordinates.of(decomposition)
            if reduced is None or not np.any(state.coefficients[reduced.dropped]):
                reduced = None
                break
            # Repeat the Newton iteration to convergence on the retained coefficients,
            # then decide the curvature at its end.
            start = _representative_state(context, state, decomposition, reduced, phase_recorder)
            if start is None:
                converged, reason = False, "rank_reduced_at_stop"
                break
            iteration_context = replace(context, retained=reduced)
            reduced_runs = [
                _run_iterations(
                    iteration_context,
                    start,
                    solver_config,
                    stop_policy=stop_policy,
                    trial=_reuse_source is not None,
                    start_iteration=len(history),
                    phase_recorder=phase_recorder,
                )
            ]
            continued = settled(
                iteration_context, reduced_runs[0], len(history) + len(reduced_runs[0].history)
            )
            if continued is not None:
                reduced_runs.append(continued)
            if not _reduced_fit_is_stationary(
                reduced_runs[-1], reduced, decomposition, context.score_units, solver_config
            ):
                # The data resolve a dropped direction: the stopped state and its decision stand.
                reduced = None
                break
            for reduced_run in reduced_runs:
                adopt(reduced_run)
            observed_geometry = reduced_runs[-1].observed_geometry
            del reduced_runs, continued
        # The reduced fit's stop holds on the coefficients it moved, and the rank
        # certified at its end must keep exactly those.
        aliases = decomposition.structural_aliases
        if reduced is not None and (
            aliases is None or not np.array_equal(aliases, reduced.dropped)
        ):
            converged, reason = False, "rank_reduced_at_stop"
        if context.coefficient_face is None:
            terminal_rank = decomposition
            terminal_reduced_rank = None
        else:
            face = context.coefficient_face
            terminal_reduced_rank = decomposition
            terminal_rank = face.lift_rank_decomposition(terminal_reduced_rank)
        terminal_data_curvature = _beside(terminal_rank, accepted_geometry.data_curvature)
        terminal_penalized_curvature = _beside(terminal_rank, accepted_geometry.penalized_curvature)
        terminal_score_geometry = observed_geometry
        if converged and _terminal_step_improves_objective(
            context,
            state,
            terminal_score_geometry.score_penalized,
            decomposition,
            discarded,
            curvature.telemetry,
            solver_config,
            phase_recorder,
        ):
            converged, reason = False, "material_likelihood_gain"
        # A certified rank that dropped a retained direction; an uncertified band that
        # kept every direction is left to the validator below.
        if (
            reason == "resolution_limited_stationarity"
            and context.coefficient_face is not None
            and terminal_reduced_rank is not None
            and (
                terminal_reduced_rank.rank < context.coefficient_face.reduced_width
                or terminal_reduced_rank.rank_truncated
            )
        ):
            converged = False
            reason = "rank_reduced_at_stop"
        if reason == "resolution_limited_stationarity":
            try:
                _validate_resolution_limited_stationarity(
                    config=solver_config,
                    converged=converged,
                    terminal_curvature=curvature.telemetry,
                    score=terminal_score_geometry.score_penalized,
                    penalized_curvature=terminal_penalized_curvature,
                    penalized_objective=state.penalized_optimizing_log_likelihood,
                    face=context.coefficient_face,
                    retained_rank=terminal_reduced_rank,
                    evaluation_error=_evaluation_error(context, state),
                    score_units=context.score_units,
                )
            except ValueError:
                converged = False
                reason = "line_search_failed"

        if context.chunk_size is None:
            if state.eta is None or state.theta is None:
                raise RuntimeError("dense terminal state is missing predictor values")
            terminal_eta, terminal_theta = state.eta, state.theta
        else:
            with measure_phase(phase_recorder, "likelihood_evaluation"):
                terminal_eta, terminal_theta = chunking.materialize_terminal_predictions(
                    context.layout,
                    state.coefficients,
                    chunk_size=context.chunk_size,
                    pass_factors=context.pass_factors,
                )
        result = DenseSolverResult(
            config=solver_config,
            family_likelihood_plan_identifier=context.likelihood_plan.plan_identifier,
            resolved_chunk_size=context.chunk_size,
            execution_backend_identifier=context.execution_backend_identifier,
            coefficients=state.coefficients,
            eta=terminal_eta,
            theta=terminal_theta,
            penalty=_beside(terminal_rank, context.penalty),
            initial_penalized_optimizing_log_likelihood=initial_optimizing_objective,
            initial_penalized_log_likelihood=initial_reported_objective,
            optimizing_log_likelihood=state.optimizing_log_likelihood,
            parameter_independent_carrier=state.parameter_independent_carrier,
            log_likelihood=state.log_likelihood,
            penalty_value=_half_penalty_quadratic(
                context.penalty, state.coefficients, context.penalty_entries
            ),
            penalized_optimizing_log_likelihood=state.penalized_optimizing_log_likelihood,
            penalized_log_likelihood=state.penalized_log_likelihood,
            terminal_score=terminal_score_geometry.score_penalized,
            score_relative=score_relative,
            objective_relative_change=objective_relative_change,
            step_relative=step_relative,
            converged=converged,
            score_units=context.score_units,
            convergence_reason=reason,
            iterations=len(history),
            history=tuple(history),
            backtracking_steps=sum(item.backtracks for item in history),
            terminal_data_curvature=terminal_data_curvature,
            terminal_penalized_curvature=terminal_penalized_curvature,
            terminal_rank=terminal_rank,
            terminal_curvature=curvature.telemetry,
            coefficient_face=context.coefficient_face,
            terminal_reduced_rank=terminal_reduced_rank,
            held=accepted_geometry.held,
        )
        if _reuse_session is not None:
            _reuse_session.remember(
                result,
                reuse_owner,
                context=context,
                score_data=terminal_score_geometry.score_data,
                formation=terminal_score_geometry.formed(),
            )
        return result


def fit_dense_fixed_lambda(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    penalty: NDArray,
    *,
    initial: NDArray | None = None,
    config: DenseSolverConfig | None = None,
    chunk_size: chunking.ChunkSize | None = None,
    phase_recorder: FitPhaseRecorder | None = None,
    coefficient_face: PenaltyFace | None = None,
    _reuse_session: _DenseObservedReuseSession | None = None,
    _reuse_source: DenseSolverResult | None = None,
) -> DenseSolverResult:
    """Fit one fixed-penalty likelihood, optionally in bounded row chunks."""
    return _fit_dense_fixed_lambda_core(
        family,
        layout,
        y,
        likelihood_plan,
        penalty,
        initial=initial,
        config=config,
        chunk_size=chunk_size,
        phase_recorder=phase_recorder,
        coefficient_face=coefficient_face,
        _reuse_session=_reuse_session,
        _reuse_source=_reuse_source,
        stop_policy="ordinary",
    )


def _fit_dense_fixed_lambda_score_only(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    penalty: NDArray,
    *,
    initial: NDArray | None = None,
    config: DenseSolverConfig | None = None,
    chunk_size: chunking.ChunkSize | None = None,
    phase_recorder: FitPhaseRecorder | None = None,
    coefficient_face: PenaltyFace | None = None,
    _reuse_session: _DenseObservedReuseSession | None = None,
) -> DenseSolverResult:
    """Fit until the retained score meets the solver tolerance, or its rounding floor.

    A score within its floor also needs a certified Newton decrement
    (``_score_within_rounding_floor``).

    ``_reuse_session`` only shares the session's memoised dense predictor
    matrices: a score-only endpoint is never remembered for result reuse.
    """
    return _fit_dense_fixed_lambda_core(
        family,
        layout,
        y,
        likelihood_plan,
        penalty,
        initial=initial,
        config=config,
        chunk_size=chunk_size,
        phase_recorder=phase_recorder,
        coefficient_face=coefficient_face,
        _reuse_session=_reuse_session,
        stop_policy="score_only",
    )


__all__ = [
    "DenseSolverConfig",
    "DenseSolverError",
    "DenseSolverResult",
    "fit_dense_fixed_lambda",
]
