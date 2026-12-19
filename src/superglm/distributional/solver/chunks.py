"""Bounded-row evaluation for distributional predictors and likelihoods."""

from __future__ import annotations

import itertools
import math
import operator
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from superglm._group_matrix._block_queue import BlockTask
from superglm._group_matrix._group_matrix_algebra import PassTables
from superglm._group_matrix._group_matrix_core import (
    CategoricalGroupMatrix,
    DenseGroupMatrix,
    RandomEffectGroupMatrix,
    SparseSSPGroupMatrix,
    SplineCategoricalGroupMatrix,
)
from superglm._group_matrix._group_matrix_discretized import (
    DiscretizedSCOPGroupMatrix,
    DiscretizedSplineCategoricalGroupMatrix,
    DiscretizedSSPGroupMatrix,
    DiscretizedTensorGroupMatrix,
    SupportCompressedSplineCategoricalGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)
from superglm._group_matrix._group_matrix_range import group_range_matvec, group_row_range
from superglm._parallel import (
    EVEN_ITEMS,
    even_rows,
    parallel_config,
    pooled_for,
    pooled_row_blocks,
    section_threads,
)
from superglm._row_arrays import frozen, row_array, row_blocks
from superglm.distributional.family import (
    DistributionalFamily,
    ExpectedInformationFamily,
    FamilyLikelihoodPlan,
    LikelihoodPlanValidatingFamily,
)
from superglm.distributional.kernels._common import PARALLEL_MIN_ROWS, _NumericalEvaluationError
from superglm.distributional.layout import StackedLayout
from superglm.distributional.predictor import PredictorExecutionPlan
from superglm.distributional.response import response_spec, validated_response_array
from superglm.distributional.solver._formation import FormationAccumulator
from superglm.distributional.solver._joint_tables import (
    MORSEL_ROWS,
    STACK_BLOCK_ROWS,
    JointTablePlan,
    joint_table_plan,
    stack_in_range,
)
from superglm.distributional.solver._likelihood_cache import _BUILTIN_FAMILIES
from superglm.distributional.solver._ordinary_packing import predictor_panels
from superglm.distributional.solver.assembly import (
    DenseJointGeometry,
    GroupedGeometryAccumulator,
    _grouped_predictor_plans,
    layout_pair_factor_exps,
    pass_table_bytes,
    with_formation,
)
from superglm.distributional.solver.derivatives import (
    nearest_semidefinite_curvature,
    transform_natural_derivatives,
    transform_natural_information,
)
from superglm.distributional.solver.packing import packed_pairs
from superglm.distributional.weights import (
    ResolvedLikelihoodWeights,
    UnsupportedLikelihoodContractError,
)
from superglm.group_matrix import DesignMatrix
from superglm.links import outside_eta_domain
from superglm.solvers._structured.arrow import Arrow, ArrowSum

ChunkSize = int | Literal["auto"]
# ``nearest_semidefinite`` is the terminal policy's last fallback: observed
# curvature with each row's block projected onto the semidefinite cone.
CurvatureSource = Literal["observed", "fisher", "nearest_semidefinite"]

# Counts eta, theta, natural/transformed derivatives, masks, family temporaries
# and the rows the stream's predictor products hold (:func:`chunk_row_floats`).
# It is a deterministic bound selector, not a claim about exact allocator RSS.
AUTO_CHUNK_SELECTOR = "distributional-auto-v3"
AUTO_CHUNK_MEMORY_BYTES = 8 * 1024 * 1024
AUTO_CONTRACTION_MEMORY_BYTES = 64 * 1024 * 1024
# The most rows the likelihood rule gives an automatic chunk.
AUTO_CHUNK_MAX_ROWS = 2**15
# The longest automatic chunk of a layout that streams in ranges
# (``layout_chunk_size``).
AUTO_STREAM_MAX_ROWS = 2**16
# A row chunk shorter than this stays on the calling thread: at about a microsecond
# a row in array kernels, waking a worker costs a measurable share of its work.
_MIN_POOLED_CHUNK_ROWS = 2**12
# A chunk's transient arrays while its family kernels run, per row.
_CHUNK_SCRATCH_ROW_BYTES = 1024
# Array kernels hold the GIL between NumPy calls, so past a handful of workers they
# wait on one another and run slower.
_ARRAY_CHUNK_WORKERS = 8

# Retained snapshots plus support vectors per pass; refresh uses bounded scratch.
# No observation-sized predictions are retained here.
_SUPPORT_PREDICTION_BYTES = 1024 * 1024


class _SupportPredictions:
    """Reuse small support products while checking mutable algebra each chunk."""

    def __init__(self):
        self.entries = {}
        self.nbytes = 0
        self._lock = threading.Lock()

    def __call__(self, group, beta):
        key = id(group)
        source = (group.B_unique, group.R_inv, beta)

        def held():
            entry = self.entries.get(key)
            if entry is not None and all(
                np.array_equal(a, b) for a, b in zip(source, entry[0], strict=True)
            ):
                return entry[1]
            return None

        values = held()
        if values is not None:
            return values
        # Row chunks may run on the pool: a miss is formed once, and a hit reads an
        # entry that is never written after it is published.
        with self._lock:
            values = held()
            if values is not None:
                return values
            entry = self.entries.pop(key, None)
            if entry is not None:
                self.nbytes -= sum(a.nbytes for a in entry[0]) + entry[1].nbytes
                del entry
            values = group.B_unique @ (group.R_inv @ beta)
            size = sum(a.nbytes for a in source) + values.nbytes
            if size <= _SUPPORT_PREDICTION_BYTES - self.nbytes:
                self.entries[key] = (tuple(a.copy() for a in source), values)
                self.nbytes += size
            return values


def _support_range(group, rows, beta, support_predictions):
    if support_predictions is None or type(group) not in (
        DiscretizedSSPGroupMatrix,
        DiscretizedSplineCategoricalGroupMatrix,
    ):
        return None
    return group_range_matvec(group, rows.start, rows.stop, beta, support_predictions)


def _immutable_response(response: NDArray[np.float64]) -> NDArray[np.float64]:
    array = np.ascontiguousarray(response, dtype=np.float64)
    return np.frombuffer(array.tobytes(order="C"), dtype=np.float64).reshape(array.shape)


def _takes_every_row(take_map: NDArray, n_rows: int) -> bool:
    """Whether ``take_map`` is ``0 .. n_rows - 1``, read a block of rows at a time."""
    if np.shape(take_map) != (n_rows,):
        return False
    return all(
        np.array_equal(take_map[rows], np.arange(rows.start, rows.stop))
        for rows in row_blocks(n_rows)
    )


def _validate_bound_likelihood(
    family: DistributionalFamily,
    plan: FamilyLikelihoodPlan,
    response: NDArray[np.float64],
) -> tuple[FamilyLikelihoodPlan, NDArray[np.float64]]:
    """Validate one family likelihood at fixed-fit preparation."""

    if not isinstance(plan, FamilyLikelihoodPlan):
        raise UnsupportedLikelihoodContractError(
            "family.bind_likelihood() must return a FamilyLikelihoodPlan"
        )
    if not isinstance(plan.weights, ResolvedLikelihoodWeights):
        raise UnsupportedLikelihoodContractError(
            "family likelihood plans must own resolved likelihood weights"
        )
    if not isinstance(plan.plan_identifier, str) or not plan.plan_identifier.strip():
        raise UnsupportedLikelihoodContractError(
            "family likelihood plans require a non-empty identifier"
        )
    n_rows = len(plan.weights.values)
    if plan.weights.digest != plan.weights.root_digest or not _takes_every_row(
        plan.weights.root_take_map, n_rows
    ):
        raise UnsupportedLikelihoodContractError(
            "a fixed fit requires the complete prepared likelihood, not a row subset"
        )
    try:
        if isinstance(family, LikelihoodPlanValidatingFamily):
            canonical = family.validate_likelihood_plan(response, plan)
            # Preserve the generic input guard after the family has seen raw
            # values; returning a canonical array cannot hide bad supplied data.
            validated_response_array(response, family=family, n_rows=n_rows)
        else:
            canonical = _immutable_response(
                validated_response_array(response, family=family, n_rows=n_rows)
            )
    except UnsupportedLikelihoodContractError:
        raise
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise UnsupportedLikelihoodContractError(
            "family likelihood validation returned an invalid response"
        ) from exc
    if (
        not isinstance(canonical, np.ndarray)
        or canonical.shape != (n_rows, *response_spec(family).shape)
        or canonical.dtype != np.float64
        or canonical.flags.writeable
        or not np.all(np.isfinite(canonical))
    ):
        raise UnsupportedLikelihoodContractError(
            "family likelihood validation returned an invalid response"
        )
    return plan, canonical


def _positive_integer(value: int, *, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive integer")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be a positive integer") from exc
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def resolve_chunk_size(
    n_observations: int,
    k_parameters: int,
    chunk_size: ChunkSize,
    *,
    row_floats: int = 0,
) -> int:
    """Resolve an explicit or memory-budgeted row bound.

    ``row_floats`` counts the floats a chunk's designs own per row, beyond the
    likelihood's own channels. An automatic bound holds at most
    ``AUTO_CHUNK_MAX_ROWS`` rows.
    """
    rows = _positive_integer(n_observations, name="n_observations")
    parameters = _positive_integer(k_parameters, name="k_parameters")
    if isinstance(row_floats, bool):
        raise TypeError("row_floats must be a non-negative integer")
    try:
        width = operator.index(row_floats)
    except TypeError as exc:
        raise TypeError("row_floats must be a non-negative integer") from exc
    if width < 0:
        raise ValueError("row_floats must be a non-negative integer")
    if chunk_size == "auto":
        budget_rows = AUTO_CHUNK_MEMORY_BYTES // (8 * _likelihood_row_floats(parameters, width))
        return min(rows, AUTO_CHUNK_MAX_ROWS, max(1, int(budget_rows)))
    if isinstance(chunk_size, str):
        raise ValueError("chunk_size string must be 'auto'")
    return min(rows, _positive_integer(chunk_size, name="chunk_size"))


def _likelihood_row_floats(k_parameters: int, row_floats: int) -> int:
    """Floats an automatic chunk holds per row: ``row_floats`` and the likelihood's channels."""
    n_channels = k_parameters * (k_parameters + 1) // 2
    return row_floats + 6 * k_parameters + 4 * n_channels + 4


def layout_chunk_size(layout: StackedLayout, chunk_size: ChunkSize) -> int:
    """:func:`resolve_chunk_size` for a layout's rows, predictors and chunk designs.

    A block contracts whole chunks, so an automatic chunk holds no more rows
    than the contraction allowance (``contraction_row_bytes``). A layout that
    streams in ranges contracts each chunk as it arrives, so its chunk may
    instead take the allowance its pass tables leave (``pass_table_bytes``),
    up to ``AUTO_STREAM_MAX_ROWS`` rows: fewer chunks spread each pass's fixed
    work over more rows. An allowance that holds every row is one block, which
    keeps no tables. Its likelihood arrays then hold at most that many rows of
    the floats :func:`_likelihood_row_floats` counts.
    """
    n = layout.predictors[0].design.n
    k = len(layout.predictors)
    if chunk_size != "auto":
        return resolve_chunk_size(n, k, chunk_size)
    floats = chunk_row_floats(layout)
    rows = resolve_chunk_size(n, k, "auto", row_floats=floats)
    panels = predictor_panels(layout)
    row_bytes = contraction_row_bytes(layout, panels)
    if row_bytes is None:
        return rows
    fits = max(1, AUTO_CONTRACTION_MEMORY_BYTES // row_bytes)
    if not _streams_in_ranges(layout):
        return min(rows, fits)
    if n <= AUTO_STREAM_MAX_ROWS and n * row_bytes <= AUTO_CONTRACTION_MEMORY_BYTES:
        return n
    stream = (AUTO_CONTRACTION_MEMORY_BYTES - pass_table_bytes(layout, panels)) // row_bytes
    return min(fits, max(rows, min(n, AUTO_STREAM_MAX_ROWS, stream)))


def _resolve_fitting_chunk_size(family, layout, likelihood_plan, chunk_size):
    """One row bound for every phase of a fit, or None for unchunked evaluation."""
    if chunk_size is None:
        return None
    return layout_chunk_size(layout, chunk_size)


@dataclass(frozen=True)
class RowChunk:
    """One contiguous, non-empty row range and its subset indices."""

    start: int
    stop: int
    indices: NDArray[np.intp]


def iter_row_chunks(
    n_observations: int,
    chunk_size: ChunkSize,
    *,
    k_parameters: int = 1,
    row_floats: int = 0,
):
    """Yield contiguous row chunks that cover every observation exactly once."""
    rows = _positive_integer(n_observations, name="n_observations")
    size = resolve_chunk_size(rows, k_parameters, chunk_size, row_floats=row_floats)
    for start in range(0, rows, size):
        stop = min(rows, start + size)
        indices = np.arange(start, stop, dtype=np.intp)
        indices.setflags(write=False)
        yield RowChunk(start=start, stop=stop, indices=indices)


@dataclass(frozen=True)
class LikelihoodChunk:
    """Current-row predictor state and transformed derivative channels."""

    rows: RowChunk
    plans: tuple[PredictorExecutionPlan, ...]
    eta: NDArray[np.float64]
    theta: NDArray[np.float64]
    optimizing_log_likelihood: NDArray[np.float64]
    parameter_independent_carrier: NDArray[np.float64]
    score_eta: NDArray[np.float64]
    curvature_packed: NDArray[np.float64]


@dataclass(frozen=True)
class ChunkedLikelihoodSums:
    """Scalar optimizing and fixed-carrier sums from one chunked pass."""

    optimizing_log_likelihood: float
    parameter_independent_carrier: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.optimizing_log_likelihood) or not np.isfinite(
            self.parameter_independent_carrier
        ):
            raise ValueError("chunked likelihood sums must be finite")

    @property
    def log_likelihood(self) -> float:
        return float(self.optimizing_log_likelihood + self.parameter_independent_carrier)


class _TrialDerivativeError(ValueError):
    """A numerical derivative failure permits a fresh value-only trial screen."""

    def __init__(self, reason, *, rows=None, plans=None):
        super().__init__(reason)
        self.rows = rows
        self.plans = plans


def _validated_coefficients(
    layout: StackedLayout,
    coefficients: NDArray,
) -> NDArray[np.float64]:
    try:
        values = np.asarray(coefficients, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("coefficients must be a finite global-layout vector") from exc
    if values.shape != (layout.n_coefficients,) or not np.all(np.isfinite(values)):
        raise ValueError("coefficients must be a finite global-layout vector")
    return values


def _predictor_values(
    layout: StackedLayout,
    coefficients: NDArray[np.float64],
    rows: RowChunk,
    *,
    include_offsets: bool,
    support_predictions=None,
) -> NDArray[np.float64]:
    """Evaluate a chunk without preparing coefficient-space geometry.

    Ordinary groups consume their bounded row range directly. Refused groups
    retain the generic subset path, consumed immediately. Value-only line
    searches and convergence checks need neither a chunk DesignMatrix nor
    retained PredictorExecutionPlans. Sum the ordered slope contributions
    before adding the intercept and offset, as geometry and prediction do.
    """
    eta = np.empty((len(rows.indices), len(layout.predictors)), dtype=np.float64)
    for state in layout.predictors:
        intercept = state.intercept_index is not None
        local = coefficients[state.coefficient_slice]
        values = np.zeros(len(rows.indices), dtype=np.float64)
        column = int(intercept)
        for group in state.design.group_matrices:
            width = group.shape[1]
            group_coefficients = local[column : column + width]
            contribution = _support_range(
                group,
                rows,
                group_coefficients,
                support_predictions if type(state.design) is DesignMatrix else None,
            )
            if contribution is None:
                contribution = group_range_matvec(group, rows.start, rows.stop, group_coefficients)
            if contribution is None:
                contribution = group.row_subset(rows.indices).matvec(group_coefficients)
            values += contribution
            column += width
        if intercept:
            if state.design.p:
                values += local[0]
            else:
                values[:] = local[0]
        if include_offsets:
            values += state.offset[rows.start : rows.stop]
        eta[:, state.parameter_index] = values
    if not np.all(np.isfinite(eta)):
        raise ValueError("chunk predictor evaluation produced non-finite values")
    return eta


def _row_design(state, rows: RowChunk, *, copy: bool = True):
    """One predictor's design restricted to a contiguous row range."""
    if type(state.design) is DesignMatrix:
        groups = []
        for group in state.design.group_matrices:
            child = group_row_range(group, rows.start, rows.stop, copy=copy)
            groups.append(group.row_subset(rows.indices) if child is None else child)
        return DesignMatrix(groups, len(rows.indices), state.design.p)
    return state.design.row_subset(rows.indices)


def _predictor_chunk(
    layout: StackedLayout,
    coefficients: NDArray[np.float64],
    rows: RowChunk,
    *,
    include_offsets: bool,
    support_predictions=None,
) -> tuple[NDArray[np.float64], tuple[PredictorExecutionPlan, ...]]:
    k_parameters = len(layout.predictors)
    eta = np.empty((len(rows.indices), k_parameters), dtype=np.float64)
    plans: list[PredictorExecutionPlan] = []
    for state in layout.predictors:
        design = _row_design(state, rows)
        intercept = state.intercept_index is not None
        plan = PredictorExecutionPlan(design, intercept)
        local = coefficients[state.coefficient_slice]
        slope_start = int(intercept)
        values = np.full(
            len(rows.indices),
            local[0] if intercept else 0.0,
            dtype=np.float64,
        )
        if design.p:
            if (
                support_predictions is not None
                and type(state.design) is DesignMatrix
                and not (
                    design._tabmat_vector_candidate and design._tabmat_holder.split is not None
                )
                and any(
                    type(group)
                    in (DiscretizedSSPGroupMatrix, DiscretizedSplineCategoricalGroupMatrix)
                    for group in state.design.group_matrices
                )
            ):
                slopes = np.zeros(len(rows.indices), dtype=np.float64)
                column = slope_start
                for group, child in zip(
                    state.design.group_matrices, design.group_matrices, strict=True
                ):
                    width = group.shape[1]
                    beta = local[column : column + width]
                    contribution = _support_range(group, rows, beta, support_predictions)
                    slopes += child.matvec(beta) if contribution is None else contribution
                    column += width
                values += slopes
            else:
                values += design.matvec(local[slope_start:])
        if include_offsets:
            values += state.offset[rows.indices]
        eta[:, state.parameter_index] = values
        plans.append(plan)
    if not np.all(np.isfinite(eta)):
        raise ValueError("chunk predictor evaluation produced non-finite values")
    return eta, tuple(plans)


def _theta_chunk(
    layout: StackedLayout,
    eta: NDArray[np.float64],
    *,
    _recover_derivative_failure: bool = False,
) -> NDArray[np.float64]:
    theta = np.empty_like(eta)
    for state in layout.predictors:
        column = eta[:, state.parameter_index]
        outside = outside_eta_domain(state.link)
        if outside is not None and np.any(outside(column)):
            error = _TrialDerivativeError if _recover_derivative_failure else ValueError
            raise error(f"linear predictor {state.name!r} left link domain")
        values = np.asarray(state.link.inverse(column), dtype=np.float64)
        if values.shape != (len(eta),):
            raise ValueError(f"inverse link for predictor {state.name!r} produced an invalid chunk")
        if not np.all(np.isfinite(values)):
            error = _TrialDerivativeError if _recover_derivative_failure else ValueError
            raise error(f"inverse link for predictor {state.name!r} produced an invalid chunk")
        theta[:, state.parameter_index] = values
    return theta


def _validate_chunk_inputs(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    coefficients: NDArray,
) -> tuple[NDArray[np.float64], FamilyLikelihoodPlan, NDArray[np.float64]]:
    if not isinstance(family, DistributionalFamily):
        raise TypeError("family must implement DistributionalFamily")
    if not isinstance(layout, StackedLayout) or not layout.predictors:
        raise TypeError("layout must be a non-empty StackedLayout")
    n_observations = layout.predictors[0].design.n
    try:
        response = validated_response_array(y, family=family, n_rows=n_observations)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("response must be a finite row vector") from exc
    if response.shape != (n_observations, *response_spec(family).shape):
        raise UnsupportedLikelihoodContractError(
            "response and likelihood plan must match the layout rows"
        )
    if not isinstance(likelihood_plan, FamilyLikelihoodPlan) or not isinstance(
        likelihood_plan.weights, ResolvedLikelihoodWeights
    ):
        raise UnsupportedLikelihoodContractError(
            "family likelihood slicing requires a prepared likelihood plan"
        )
    if len(likelihood_plan.weights.values) != n_observations:
        raise UnsupportedLikelihoodContractError(
            "response and likelihood plan must match the layout rows"
        )
    return response, likelihood_plan, _validated_coefficients(layout, coefficients)


def _take_likelihood_rows(plan, rows, likelihood_cache, lock):
    if likelihood_cache is None:
        return plan.take(rows.indices)
    with lock:
        return likelihood_cache.take(plan, rows.indices, start=rows.start, stop=rows.stop)


def _pools_rows(
    family: DistributionalFamily,
    plan: FamilyLikelihoodPlan,
    n_observations: int,
    chunk_rows: int,
) -> bool:
    """Whether ``family`` pools row evaluations internally for ``plan``."""
    if getattr(family, "pools_rows", False):
        return True
    bounds = getattr(getattr(plan, "observation", None), "bounds", None)
    if not getattr(family, "pools_bounded_rows", False) or bounds is None:
        return False
    if n_observations <= chunk_rows:
        return True
    if chunk_rows < PARALLEL_MIN_ROWS:
        return False
    n_censored = int(np.count_nonzero(bounds.side != 0))
    n_truncated = int(np.count_nonzero(np.isfinite(bounds.lower) | np.isfinite(bounds.upper)))
    bounded = max(n_censored, n_truncated)
    return (
        bounded * 2 >= n_observations and bounded * chunk_rows >= PARALLEL_MIN_ROWS * n_observations
    )


def _evaluated_chunks(
    family, evaluate, n_observations, chunk_rows, *, held_floats, pool_chunks: bool = True
):
    """``[evaluate(rows), ...]`` over the row chunks, yielded in row order.

    Each row's likelihood is its own term, so a package family whose kernels are
    array code runs its chunks on the pool. The chunks depend only on the row count
    and are reduced in row order, so the bits are the same at every worker count (Li
    and Wood 2020, sec. 4). A family whose kernels are compiled row loops pools their
    rows instead; there is one level of parallelism either way. A chunk too short to
    repay waking a worker stays on the calling thread, and so does a family from
    outside the package, whose ``evaluate_natural`` never promised to be thread-safe.
    ``held_floats`` is what a result holds per row: results wait for the consumer a
    window at a time, within the contraction allowance.
    """
    chunks = iter_row_chunks(n_observations, chunk_rows)
    if (
        not pool_chunks
        or type(family) not in _BUILTIN_FAMILIES
        or getattr(family, "pools_rows", False)
        or chunk_rows < _MIN_POOLED_CHUNK_ROWS
    ):
        yield from map(evaluate, chunks)
        return
    window = max(1, AUTO_CONTRACTION_MEMORY_BYTES // (8 * held_floats * chunk_rows))

    def evaluate_at_one_level(rows):
        with parallel_config(n_jobs=1):
            return evaluate(rows)

    for group in itertools.batched(chunks, window):
        results = pooled_for(
            evaluate_at_one_level,
            list(group),
            _CHUNK_SCRATCH_ROW_BYTES * chunk_rows,
            max_workers=_ARRAY_CHUNK_WORKERS,
        )
        for index, result in enumerate(results):
            results[index] = None
            yield result


def iter_likelihood_chunks(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    coefficients: NDArray,
    *,
    chunk_size: ChunkSize,
    curvature_source: CurvatureSource,
    _range_geometry: bool = False,
    _recover_derivative_failure: bool = False,
    likelihood_cache=None,
):
    """Yield bounded predictor derivatives and curvature for each row chunk.

    ``_range_geometry`` evaluates each chunk from the layout's own designs in
    row ranges, for an assembly that reads the rows itself. The default
    stream supplies owned child plans.
    """
    if curvature_source == "fisher" and not isinstance(family, ExpectedInformationFamily):
        raise ValueError("Fisher chunking requires expected_information_natural")
    response, plan, coefficient_values = _validate_chunk_inputs(
        family,
        layout,
        y,
        likelihood_plan,
        coefficients,
    )
    links = tuple(state.link for state in layout.predictors)
    support_predictions = _SupportPredictions()
    range_plans = None
    if _range_geometry and all(
        type(state.design) is DesignMatrix
        and not (
            state.design._tabmat_vector_candidate and state.design._tabmat_holder.split is not None
        )
        for state in layout.predictors
    ):
        range_plans = tuple(
            PredictorExecutionPlan(state.design, state.intercept_index is not None)
            for state in layout.predictors
        )
    take_lock = threading.Lock()

    def evaluate(rows: RowChunk) -> LikelihoodChunk:
        if range_plans is None:
            eta, plans = _predictor_chunk(
                layout,
                coefficient_values,
                rows,
                include_offsets=True,
                support_predictions=support_predictions,
            )
        else:
            eta = _predictor_values(
                layout,
                coefficient_values,
                rows,
                include_offsets=True,
                support_predictions=support_predictions,
            )
            plans = range_plans
        try:
            theta = _theta_chunk(
                layout, eta, _recover_derivative_failure=_recover_derivative_failure
            )
        except (_TrialDerivativeError, FloatingPointError, OverflowError) as exc:
            if _recover_derivative_failure:
                raise _TrialDerivativeError(str(exc), rows=rows, plans=plans) from exc
            raise
        child_plan = _take_likelihood_rows(plan, rows, likelihood_cache, take_lock)
        if len(child_plan.weights.values) != len(rows.indices):
            raise UnsupportedLikelihoodContractError(
                "family likelihood slicing returned the wrong number of rows"
            )
        try:
            with (
                np.errstate(over="raise", invalid="raise", divide="raise")
                if _recover_derivative_failure
                else nullcontext()
            ):
                natural = family.evaluate_natural(
                    response[rows.indices],
                    theta,
                    child_plan,
                    derivative_order=2,
                )
        except (
            _NumericalEvaluationError,
            FloatingPointError,
            OverflowError,
            np.linalg.LinAlgError,
        ) as exc:
            if _recover_derivative_failure:
                raise _TrialDerivativeError(str(exc), rows=rows, plans=plans) from exc
            raise
        except ValueError as exc:
            # Only proven parameter-domain failure is numerical here. Unknown
            # ValueErrors, including malformed source/derivative shapes, stay hard.
            if _recover_derivative_failure and any(
                not np.all(spec.support.contains(theta[:, index]))
                for index, spec in enumerate(family.parameters)
            ):
                raise _TrialDerivativeError(str(exc), rows=rows, plans=plans) from exc
            raise
        if natural.derivative_order != 2:
            raise UnsupportedLikelihoodContractError(
                "family must return exact derivative order 2 for chunk geometry"
            )
        if natural.valid is not None and not np.all(natural.valid):
            if _recover_derivative_failure:
                raise _TrialDerivativeError(
                    "chunk contains an invalid likelihood state", rows=rows, plans=plans
                )
            raise ValueError("chunk contains an invalid likelihood state")
        try:
            with (
                np.errstate(over="raise", invalid="raise", divide="raise")
                if _recover_derivative_failure
                else nullcontext()
            ):
                transformed = transform_natural_derivatives(natural, eta, links)
                if curvature_source == "observed":
                    curvature = transformed.curvature_packed
                elif curvature_source == "nearest_semidefinite":
                    curvature = nearest_semidefinite_curvature(transformed.curvature_packed)
                else:
                    assert isinstance(family, ExpectedInformationFamily)
                    information = family.expected_information_natural(theta, child_plan)
                    curvature = transform_natural_information(information, eta, links)
        except (
            _NumericalEvaluationError,
            FloatingPointError,
            OverflowError,
            np.linalg.LinAlgError,
        ) as exc:
            if _recover_derivative_failure:
                raise _TrialDerivativeError(str(exc), rows=rows, plans=plans) from exc
            raise
        return LikelihoodChunk(
            rows=rows,
            plans=plans,
            eta=eta,
            theta=theta,
            optimizing_log_likelihood=transformed.optimizing_log_likelihood,
            parameter_independent_carrier=transformed.parameter_independent_carrier,
            score_eta=transformed.score_eta,
            curvature_packed=curvature,
        )

    k_parameters = len(layout.predictors)
    # eta, theta, score, packed curvature and the two likelihood rows, and the
    # predictor designs a chunk copied for itself.
    held_floats = 3 * k_parameters + k_parameters * (k_parameters + 1) // 2 + 2
    if range_plans is None:
        held_floats += _chunk_design_floats(layout)
    chunk_rows = layout_chunk_size(layout, chunk_size)
    yield from _evaluated_chunks(
        family,
        evaluate,
        len(response),
        chunk_rows,
        held_floats=held_floats,
        pool_chunks=not _pools_rows(family, plan, len(response), chunk_rows),
    )


def evaluate_chunked_log_likelihood(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    coefficients: NDArray,
    *,
    chunk_size: ChunkSize,
    likelihood_cache=None,
    pass_factors=None,
) -> ChunkedLikelihoodSums:
    """Evaluate only the scalar weighted likelihood in bounded row chunks."""
    response, plan, coefficient_values = _validate_chunk_inputs(
        family,
        layout,
        y,
        likelihood_plan,
        coefficients,
    )
    if pass_factors is not None:
        joint = _joint_plan(layout, pass_factors)
        compiled = _compiled_rows(family, layout, y, likelihood_plan, joint, pass_factors)
        if compiled is not None:
            tables, constants = joint.predictor_tables(coefficient_values)
            row_block = _item_rows(len(response), layout_chunk_size(layout, chunk_size))
            total = _compiled_likelihood(
                compiled, joint, tables, constants, len(response), row_block
            )
            if total is not None:
                return ChunkedLikelihoodSums(
                    optimizing_log_likelihood=total, parameter_independent_carrier=compiled.carrier
                )
    support_predictions = _SupportPredictions()
    take_lock = threading.Lock()

    def evaluate(rows: RowChunk) -> tuple[float, float]:
        eta = _predictor_values(
            layout,
            coefficient_values,
            rows,
            include_offsets=True,
            support_predictions=support_predictions,
        )
        theta = _theta_chunk(layout, eta)
        child_plan = _take_likelihood_rows(plan, rows, likelihood_cache, take_lock)
        if len(child_plan.weights.values) != len(rows.indices):
            raise UnsupportedLikelihoodContractError(
                "family likelihood slicing returned the wrong number of rows"
            )
        natural = family.evaluate_natural(
            response[rows.indices],
            theta,
            child_plan,
            derivative_order=0,
        )
        if natural.derivative_order != 0:
            raise UnsupportedLikelihoodContractError(
                "family must return exact derivative order 0 for chunk values"
            )
        if natural.valid is not None and not np.all(natural.valid):
            raise ValueError("chunk contains an invalid likelihood state")
        return (
            float(np.sum(natural.optimizing_log_likelihood, dtype=np.float64)),
            float(np.sum(natural.parameter_independent_carrier, dtype=np.float64)),
        )

    optimizing_total = 0.0
    carrier_total = 0.0
    chunk_rows = layout_chunk_size(layout, chunk_size)
    for optimizing, carrier in _evaluated_chunks(
        family,
        evaluate,
        len(response),
        chunk_rows,
        held_floats=1,
        pool_chunks=not _pools_rows(family, plan, len(response), chunk_rows),
    ):
        optimizing_total += optimizing
        carrier_total += carrier
    return ChunkedLikelihoodSums(
        optimizing_log_likelihood=optimizing_total,
        parameter_independent_carrier=carrier_total,
    )


def _evaluate_chunked_geometry(
    family,
    layout,
    y,
    likelihood_plan,
    coefficients,
    *,
    penalty,
    chunk_size,
    curvature_source,
    likelihood_cache=None,
    pass_factors=None,
    validated_penalty: bool = False,
) -> tuple[DenseJointGeometry, ChunkedLikelihoodSums]:
    """Return owned geometry and scalar likelihood sums from the same stream."""
    sums = [0.0, 0.0]
    geometry = assemble_chunked_geometry(
        family,
        layout,
        y,
        likelihood_plan,
        coefficients,
        penalty=penalty,
        chunk_size=chunk_size,
        curvature_source=curvature_source,
        likelihood_cache=likelihood_cache,
        pass_factors=pass_factors,
        validated_penalty=validated_penalty,
        _likelihood_sums=sums,
    )
    if not all(np.isfinite(value) for value in sums):
        raise _TrialDerivativeError("chunked likelihood sums must be finite")
    return geometry, ChunkedLikelihoodSums(*sums)


# Owned row arrays a contraction block's design adds per row, by group type.
# Exact supports are row views; categories rebuild their codes; tensors and
# SCOP take the generic subset.
_BLOCK_ROW_ARRAYS = {
    DiscretizedSSPGroupMatrix: 0,
    SupportCompressedSSPGroupMatrix: 0,
    CategoricalGroupMatrix: 1,
    RandomEffectGroupMatrix: 1,
    DiscretizedTensorGroupMatrix: 3,
    DiscretizedSCOPGroupMatrix: 1,
}
# A spline-by-category term's level groups own their rows and level bins; the
# levels' rows are disjoint, so the term owns two arrays per block row.
_SPLINE_CATEGORY_GROUPS = (
    DiscretizedSplineCategoricalGroupMatrix,
    SupportCompressedSplineCategoricalGroupMatrix,
)
_SPLINE_CATEGORY_ROW_ARRAYS = 2
# Transient per-row gathers while one group pair is contracted, and the
# block's row indices.
_BLOCK_GATHER_FLOATS = 5
# Group types whose block rows' ownership is counted. Others (factor smooths,
# sparse groups, subclasses) may own rows in raw storage, so their layouts
# contract one likelihood chunk at a time.
_EXACT_SPLINES = (SparseSSPGroupMatrix, SplineCategoricalGroupMatrix)
_COUNTED_GROUPS = frozenset(
    (DenseGroupMatrix, *_EXACT_SPLINES, *_BLOCK_ROW_ARRAYS, *_SPLINE_CATEGORY_GROUPS)
)


def _max_row_values(matrix) -> int:
    """The most stored values one row of a CSR matrix holds."""
    return int(np.max(np.diff(matrix.indptr), initial=0))


def _group_row_floats(group, *, chunk: bool = False) -> int:
    """Owned floats per block row of one counted group outside spline-by-category.

    ``chunk`` counts a likelihood chunk's copy instead: no gram forms dense
    rows, and its rows may be the basis's fullest.
    """
    if type(group) not in _EXACT_SPLINES:
        return _BLOCK_ROW_ARRAYS.get(type(group), group.shape[1])
    # An exact spline's block slice owns a CSR copy of the block rows: values,
    # column indices and row pointers. A saturated basis's gram also holds one
    # dense copy of its rows (8 * width) when the stored values are not a dense
    # view, as one with a knot row's zeros dropped is not; it weights them in
    # sub-blocks, so no second copy.
    basis = group.B
    if basis is None:
        # Compact exact category blocks gather just the level CSR and row
        # indices. Charge every block row as if it belongs to this level.
        owned = _level_csr_row_bytes(group)
        dense = 0 if chunk else 2 * 8 * group.B_level.shape[1]
        return -(-(owned + dense) // 8)
    rows, width = basis.shape
    entry = basis.data.itemsize + basis.indices.itemsize
    dense = 0 if chunk else 8 * width
    stored = _max_row_values(basis) * rows if chunk else basis.nnz
    per_row = entry * stored + (basis.indptr.itemsize + dense) * rows
    if type(group) is SplineCategoricalGroupMatrix:
        # A level group also owns its rows' CSR, a float copy of its values, its
        # row indices and, for a saturated basis, a cached dense copy of its rows,
        # beside which its gram forms the weighted copy the 8 * width above pays
        # for; charging these on every row bounds each level.
        per_row += (entry + 8) * stored + (basis.indptr.itemsize + 8 + dense) * rows
    return -(-per_row // (8 * rows))


def _level_csr_row_bytes(group) -> int:
    basis = group.B_level
    entry = basis.data.itemsize + basis.indices.itemsize
    if group.B is not None or basis.data.dtype != np.dtype(np.float64):
        entry += 8  # A separate float64 buffer for the sparse Gram kernel.
    return entry * _max_row_values(basis) + basis.indptr.itemsize + 8


def _spline_category_row_floats(design) -> int:
    """Owned floats per block row of a design's spline-by-category terms.

    A term's level groups own disjoint rows, so one term owns two arrays per
    row; terms on the same categorical share its name, and a row belongs to
    one level group of each, so the terms on a categorical number at most the
    groups that share any one of its levels.
    """
    levels: dict[tuple, int] = {}
    for group in design.group_matrices:
        if type(group) in _SPLINE_CATEGORY_GROUPS:
            feature = group.spline_cat_feature
            key = (id(group), None) if feature is None else (feature, group.spline_cat_level)
            levels[key] = levels.get(key, 0) + 1
    terms: dict = {}
    for (feature, _level), count in levels.items():
        terms[feature] = max(terms.get(feature, 0), count)
    return _SPLINE_CATEGORY_ROW_ARRAYS * sum(terms.values())


def contraction_row_bytes(layout: StackedLayout, panels=None) -> int | None:
    """Bytes one row adds to a contraction block, or None for an uncounted design.

    The buffer holds ``K + K(K+1)/2`` channels. Each group adds its owned row
    arrays, spline-by-category terms as :func:`_spline_category_row_floats`
    counts them and exact splines their CSR slice; a dense group may form a
    weighted copy of its rows, so it counts its full width. A predictor's
    panel (``panels``) counts its rows and one weighted copy in place of the
    groups it packs.
    """
    k_parameters = len(layout.predictors)
    floats = k_parameters + k_parameters * (k_parameters + 1) // 2 + _BLOCK_GATHER_FLOATS
    for position, state in enumerate(layout.predictors):
        if type(state.design) is not DesignMatrix or any(
            type(group) not in _COUNTED_GROUPS for group in state.design.group_matrices
        ):
            return None
        panel = None if panels is None else panels[position]
        floats += _spline_category_row_floats(state.design)
        floats += sum(
            _group_row_floats(group)
            for index, group in enumerate(state.design.group_matrices)
            if type(group) not in _SPLINE_CATEGORY_GROUPS and (panel is None or index in panel.rest)
        )
        if panel is not None:
            floats += 2 * panel.width
    return np.dtype(np.float64).itemsize * floats


def _exact_spline_category_chunk_floats(design) -> int:
    """Owned floats per chunk row of a design's exact spline-by-category level groups.

    A row lies in one level of each term, with terms on one categorical
    sharing its name. Blocks retaining a full basis also copy the chunk's
    full-basis rows. Charge the largest CSR row of each basis.
    """
    slices = 0.0
    own: dict = {}
    levels: dict[tuple, int] = {}
    for group in design.group_matrices:
        if type(group) is not SplineCategoricalGroupMatrix:
            continue
        basis = group.B
        if basis is not None:
            entry = basis.data.itemsize + basis.indices.itemsize
            slices += entry * _max_row_values(basis) + basis.indptr.itemsize
        feature = group.spline_cat_feature
        key = (id(group), None) if feature is None else (feature, group.spline_cat_level)
        levels[key] = levels.get(key, 0) + 1
        level = _level_csr_row_bytes(group)
        own[key[0]] = max(own.get(key[0], 0.0), level)
    terms: dict = {}
    for (feature, _level), count in levels.items():
        terms[feature] = max(terms.get(feature, 0), count)
    return math.ceil((slices + sum(count * own[f] for f, count in terms.items())) / 8)


def _streams_in_ranges(layout: StackedLayout) -> bool:
    """Whether the likelihood stream evaluates every predictor in row ranges, building no designs."""
    return all(
        type(state.design) is DesignMatrix
        and not (
            state.design._tabmat_vector_candidate and state.design._tabmat_holder.split is not None
        )
        for state in layout.predictors
    )


# Groups whose range product (``group_range_matvec``) holds one row vector.
_RANGE_PRODUCTS = (
    DenseGroupMatrix,
    CategoricalGroupMatrix,
    RandomEffectGroupMatrix,
    DiscretizedSSPGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)


def _range_product_floats(group) -> int:
    """Floats per chunk row one group's range product holds while it is formed.

    A level group also holds its level rows and bins, an exact one its rows'
    stored basis values; a group the range products decline is copied
    (``row_subset``) and owns its chunk rows, as :func:`_group_row_floats`
    counts them.
    """
    kind = type(group)
    if kind in _RANGE_PRODUCTS:
        return 1
    if kind in _SPLINE_CATEGORY_GROUPS:
        return 3
    if kind is SplineCategoricalGroupMatrix:
        basis = group.B if group.B is not None else group.B_level
        entry = basis.data.itemsize + basis.indices.itemsize
        return 3 + math.ceil((entry * _max_row_values(basis) + basis.indptr.itemsize) / 8)
    return 1 + (_group_row_floats(group, chunk=True) if kind in _COUNTED_GROUPS else group.shape[1])


def chunk_row_floats(layout: StackedLayout) -> int:
    """Floats per row the likelihood stream holds beside its channels for one chunk.

    A layout of plain designs streams in row ranges (``_predictor_values``):
    each predictor holds its running sum and one group's range product at a
    time. Otherwise each chunk copies its predictor designs
    (:func:`_chunk_design_floats`).
    """
    if not _streams_in_ranges(layout):
        return _chunk_design_floats(layout)
    return sum(
        1 + max(map(_range_product_floats, state.design.group_matrices), default=0)
        for state in layout.predictors
    )


def _chunk_design_floats(layout: StackedLayout) -> int:
    """Floats per row that one likelihood chunk's copied predictor designs own.

    ``_predictor_chunk`` copies each group's rows (:func:`_row_design`): what
    a contraction block's design owns (:func:`contraction_row_bytes`), with a
    support's bin codes copied too, exact spline-by-category levels counted
    as disjoint, and no gram's dense rows, which belong to the contraction's
    budget. A group whose rows are not counted, or a design that is not a
    plain ``DesignMatrix``, owns its width.
    """
    floats = 0
    for state in layout.predictors:
        design = state.design
        if type(design) is not DesignMatrix:
            floats += design.p
            continue
        floats += _spline_category_row_floats(design)
        floats += _exact_spline_category_chunk_floats(design)
        for group in design.group_matrices:
            kind = type(group)
            if kind in _SPLINE_CATEGORY_GROUPS or kind is SplineCategoricalGroupMatrix:
                continue
            if kind not in _COUNTED_GROUPS:
                floats += group.shape[1]
                continue
            floats += _group_row_floats(group, chunk=True)
            floats += kind in (DiscretizedSSPGroupMatrix, SupportCompressedSSPGroupMatrix)
    return floats


# A block's level and bin sums run over up to all its rows, and the design then
# multiplies them by products of entries up to about 2**23. Where a sum of that many channel
# values could leave float64's range, the block contracts chunk by chunk, so its
# sums are the chunk stream's. The pass tables sum over every block they have
# seen, so they are contracted before a block that would take them past it.
_BLOCK_SUM_LIMIT = 2.0**1000


def _channel_peak(*channels: NDArray[np.float64]) -> float:
    return max(max(float(np.max(values)), -float(np.min(values))) for values in channels)


def _curvature_channel_peaks(curvature_channel_major: NDArray[np.float64]) -> list[float]:
    """Per-channel ``max(|curv|)`` without allocating a full-size absolute copy."""
    if curvature_channel_major.shape[1] == 0:
        return [0.0] * curvature_channel_major.shape[0]
    hi = np.max(curvature_channel_major, axis=1)
    lo = np.min(curvature_channel_major, axis=1)
    return [float(value) for value in np.maximum(hi, -lo)]


def contraction_block_rows(n_observations: int, row_bytes: int | None, chunk_rows: int) -> int:
    """Rows contracted at once: whole likelihood chunks within the contraction allowance.

    Binned crossproducts amortise over a block's rows (Li and Wood 2020,
    Algorithm 1), so a block takes all the chunks the allowance holds. A block
    holds at least one chunk, so a single chunk larger than the allowance forms
    its own block, as does every chunk of an uncounted layout.
    """
    if row_bytes is None:
        return min(n_observations, chunk_rows)
    chunks_per_block = max(1, AUTO_CONTRACTION_MEMORY_BYTES // (row_bytes * chunk_rows))
    return min(n_observations, chunks_per_block * chunk_rows)


def _joint_plan(layout: StackedLayout, factors) -> JointTablePlan | None:
    """The layout's joint-table plan, formed once per set of designs a ``PassFactors`` serves."""
    if factors is None:
        return joint_table_plan(layout, AUTO_CONTRACTION_MEMORY_BYTES)
    # What the plan reads of a layout beside its designs: the offsets and intercept positions.
    held = tuple((state.design, state.offset) for state in layout.predictors)
    key = tuple((id(design), id(offset)) for design, offset in held)
    key += tuple(state.intercept_index for state in layout.predictors)
    entry = factors.joint_plans.get(key)
    if entry is None:
        entry = (held, joint_table_plan(layout, AUTO_CONTRACTION_MEMORY_BYTES))
        factors.joint_plans[key] = entry
    return entry[1]


def _item_rows(n_rows: int, chunk_rows: int) -> int:
    """Rows that one pool item of a row pass evaluates, within the fit's chunk."""
    return min(chunk_rows, even_rows(n_rows, 2**13, 2**15))


# A random effect of as many levels is eliminated first in a smoothing search. Below it the full
# matrix is quick, and a fit that never reaches it runs the full matrix's code alone.
LARGE_EFFECT_LEVELS = 500


def large_effect(
    layout: StackedLayout, pass_factors, *, chunk_size, solver_config, keeps_history: bool
) -> tuple[slice, ...]:
    """The levels a smoothing search keeps as an :class:`Arrow`'s; none where it keeps full matrices.

    They are those of the factor with the largest random effect, of ``LARGE_EFFECT_LEVELS`` or
    more: its effect in each predictor that has one, with its one identity penalty, beside other
    coefficients, another factor's levels among them. A shape rule needs the whole matrix. The
    joint tables must serve the layout, since the rows of any other route form full blocks. A
    Fisher step has a decomposition of its own, and a history that keeps its fits publishes
    their matrices.
    """
    if chunk_size is None or solver_config.coefficient_curvature != "observed" or keeps_history:
        return ()
    effects = []
    for k, state in enumerate(layout.predictors):
        if any(group.constraints is not None for group in state.groups):
            return ()
        slopes = state.coefficient_slice.start + int(state.intercept_index is not None)
        for group, matrix in zip(state.groups, state.design.group_matrices, strict=True):
            if type(matrix) is RandomEffectGroupMatrix and group.size >= LARGE_EFFECT_LEVELS:
                effects.append((k, group.size, slopes + group.start, matrix.codes))
    if not effects:
        return ()
    _, size, _, codes = max(effects, key=lambda effect: effect[1])
    by_predictor: dict[int, slice] = {}
    for k, own_size, first, own in effects:
        if own_size == size and np.array_equal(own, codes):
            by_predictor.setdefault(k, slice(first, first + size))
    levels = tuple(by_predictor.values())
    penalties = [part.penalty_kind for part in layout.penalties if part.group_sl in levels]
    if size * len(levels) == layout.n_coefficients or penalties != ["identity"] * len(levels):
        return ()
    return () if _joint_plan(layout, pass_factors) is None else levels


def _compiled_rows(family, layout, y, likelihood_plan, joint, factors):
    """The family's compiled predictor rows for this fit, once per session; None without them.

    Owner: the session's ``PassFactors``; lifetime: the session's fit. The rows read the
    response, the weights and the links, each fixed for an entry by its key; no weight,
    penalty or coefficient of a pass reaches them, so nothing invalidates an entry. Their
    ``evaluate`` gives a block's optimizing likelihood, and ``carrier`` the total of the
    parameter-independent carrier over every row.
    """
    hook = getattr(family, "predictor_rows", None)
    # A subclass may override the likelihood the hook's rows evaluate.
    if hook is None or type(family) not in _BUILTIN_FAMILIES or joint is None or factors is None:
        return None
    links = tuple(state.link for state in layout.predictors)
    # ``joint`` answers whether one power serves every row. Every context of a session
    # holds the session's one response (``validated_response``), so one entry serves them.
    key = ("rows", id(family), id(y), id(likelihood_plan), id(joint), *map(id, links))
    entry = factors.joint_plans.get(key)
    if entry is None:
        rows = hook(
            np.asarray(y, dtype=np.float64), likelihood_plan, links, joint.shares_last_predictor
        )
        entry = factors.joint_plans[key] = ((family, y, likelihood_plan, joint, links), rows)
    return entry[1]


def _compiled_likelihood(rows, joint, tables, constants, count, block_rows) -> float | None:
    """Every row's likelihood through the compiled route, each task's total added in row order.

    None where a row needs the family's natural route: its refusal or its rescaled arithmetic.
    """

    def task(first: int, last: int):
        scratch = np.empty((len(joint.sides), last - first))
        joint.fill_predictors(scratch, 0, last - first, first, tables, constants)
        return rows.evaluate(first, 0, last - first, scratch, 0)

    total = 0.0
    for completed, value in pooled_row_blocks(task, count, block_rows):
        if not completed:
            return None
        total += value
    return total


def _compiled_geometry(rows, joint, joint_tables, tables, constants) -> float | None:
    """Every row through the compiled route into the tables; the rows' likelihood, or None.

    None where a row needs the natural route, and items not yet started are skipped. A shard's rows
    are evaluated a stretch at a time, which its tables take in order, so the bits depend on the
    rows alone. An item is a shard, or a stretch where the workers do not share the shards evenly.
    """
    if joint.one_table_set:
        return _compiled_one_table_set(rows, joint, joint_tables, tables, constants)
    n_rows, shards = joint.index.shape[1], range(joint.n_shards)
    stretches = range(EVEN_ITEMS // joint.n_shards)
    size = math.ceil(joint.shard_rows / len(stretches))
    added = {(shard, turn): threading.Event() for shard in shards for turn in stretches}
    values = np.zeros((len(shards), len(stretches)))
    declined = [False]

    def add_stretch(shard: int, turn: int, stack: NDArray) -> None:
        begin = shard * joint.shard_rows + turn * size
        end = min(begin + size, (shard + 1) * joint.shard_rows, n_rows)
        for start in range(begin, end, STACK_BLOCK_ROWS):
            if declined[0]:
                return
            count = min(STACK_BLOCK_ROWS, end - start)
            joint.fill_predictors(stack, 0, count, start, tables, constants)
            completed, value = rows.evaluate(start, 0, count, stack, 2)
            if turn:
                added[shard, turn - 1].wait()
            if not completed or not joint_tables.add_block(
                shard, stack, 0, count, start, joint.n_inputs
            ):
                declined[0] = True
                return
            values[shard, turn] += value

    def task(item) -> None:
        try:
            stack = np.empty((joint.stack_rows, min(STACK_BLOCK_ROWS, size)))
            for at in item:
                add_stretch(*at, stack)
                added[at].set()
        finally:  # after a failure too, or a stretch that waits would wait for ever
            for at in item:
                added[at].set()

    if joint.n_shards % section_threads():
        # Every shard's first stretch, then its second: one that waits, waits for an item started.
        items = [[(shard, turn)] for turn in stretches for shard in shards]
    else:
        items = [[(shard, turn) for turn in stretches] for shard in shards]
    pooled_for(task, items, 8 * joint.stack_rows * STACK_BLOCK_ROWS, long_items=True)
    return None if declined[0] else float(np.sum(values))


def _compiled_one_table_set(rows, joint, joint_tables, tables, constants) -> float | None:
    """:func:`_compiled_geometry` where the tables leave one set: morsels, then a task per table."""
    n_rows = joint.index.shape[1]
    stack = row_array(joint.stack_rows, min(joint.block_rows, n_rows))
    total = 0.0
    for start in range(0, n_rows, joint.block_rows):
        count = min(joint.block_rows, n_rows - start)

        def morsel(first: int, last: int, start: int = start) -> float | None:
            joint.fill_predictors(stack, first, last, start, tables, constants)
            completed, value = rows.evaluate(start, first, last, stack, 2)
            ready = completed and joint_tables.prepare_rows(
                stack, first, last, start, joint.n_inputs
            )
            return value if ready else None

        values = pooled_row_blocks(morsel, count, MORSEL_ROWS)
        if None in values:
            return None
        total += sum(values)
        joint_tables.add_by_table(stack, 0, count, start)
    return total


def assemble_chunked_geometry(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    coefficients: NDArray,
    *,
    penalty: NDArray,
    chunk_size: ChunkSize,
    curvature_source: CurvatureSource,
    likelihood_cache=None,
    pass_factors=None,
    validated_penalty: bool = False,
    _likelihood_sums: list[float] | None = None,
    _compiled: bool = True,
) -> DenseJointGeometry:
    """Stream likelihood chunks into one coefficient-space geometry.

    Binned crossproducts amortise only when each bin-pair weight table is
    contracted once over many rows (Li and Wood 2020, Algorithm 1). The
    chunks stream score and packed curvature channels into a buffer, and the
    group plans contract each block of chunks once; a block covers every row
    up to the allowance. A pass of several blocks keeps the by-bin and joint
    tables its pass tables admit, each block adding its own, and contracts
    them once, within the allowance the block leaves. ``validated_penalty``
    says ``penalty`` is already ``validated_dense_penalty``'s output.
    """
    n_observations = layout.predictors[0].design.n
    k_parameters = len(layout.predictors)
    chunk_rows = layout_chunk_size(layout, chunk_size)
    # Joint tables keep no design rows and contract once per assembly, so a
    # block's rows hold only its channels and a block may run to what the shards'
    # tables leave of the allowance.
    joint = _joint_plan(layout, pass_factors)
    row_bytes = contraction_row_bytes(layout) if joint is None else 8 * joint.stack_rows
    block_rows = contraction_block_rows(n_observations, row_bytes, chunk_rows)
    if joint is not None:
        left = (AUTO_CONTRACTION_MEMORY_BYTES - joint.shard_bytes) // (row_bytes * chunk_rows)
        block_rows = min(block_rows, max(1, left) * chunk_rows)
    # A block of one chunk out of several contracts that chunk's rows as it
    # arrives, so nothing is buffered.
    per_chunk = joint is None and block_rows <= chunk_rows < n_observations
    # A block of many rows forms each group pair's own product, as the unchunked
    # assembly does; panels, like tables, serve a pass of many short blocks.
    panels = (None,) * k_parameters
    if per_chunk:
        panels = predictor_panels(layout)
        row_bytes = contraction_row_bytes(layout, panels)
    packed = any(panel is not None for panel in panels)
    table_budget = AUTO_CONTRACTION_MEMORY_BYTES - (row_bytes or 0) * block_rows
    tables = (
        PassTables(table_budget)
        if joint is None and block_rows < n_observations and table_budget > 0
        else None
    )
    accumulator = GroupedGeometryAccumulator(
        layout,
        penalty=penalty,
        coefficients=coefficients,
        tables=tables,
        panels=panels,
        factors=pass_factors,
        joint=joint,
        validated_penalty=validated_penalty,
    )
    # The stream evaluates rows in ranges and builds no chunk designs; each
    # block reads its rows from the layout's own designs.
    formation = FormationAccumulator(layout, range_geometry=True)
    # Rows and channel peak the pass tables have summed; a table entry sums at
    # most that many rows of that size.
    summed = [0, 0.0]
    # Rows the joint tables took, for the certificate's statistics.
    joint_rows = [0]

    def published() -> DenseJointGeometry:
        if joint is not None:
            accumulator.joint_tables.merge()
        if joint_rows[0]:
            formation.add_joint_rows(joint_rows[0], joint.n_shards, accumulator.joint_tables)
        return with_formation(accumulator.finish(), formation.finish())

    compiled = (
        _compiled_rows(family, layout, y, likelihood_plan, joint, pass_factors)
        if _compiled and curvature_source == "observed"
        else None
    )
    if compiled is not None:
        tables_, constants = joint.predictor_tables(np.asarray(coefficients, dtype=np.float64))
        total = _compiled_geometry(compiled, joint, accumulator.joint_tables, tables_, constants)
        if total is None:
            accumulator.joint_tables.release()
            return assemble_chunked_geometry(
                family, layout, y, likelihood_plan, coefficients, penalty=penalty,
                chunk_size=chunk_size, curvature_source=curvature_source,
                likelihood_cache=likelihood_cache, pass_factors=pass_factors,
                validated_penalty=validated_penalty, _likelihood_sums=_likelihood_sums,
                _compiled=False,
            )  # fmt: skip
        accumulator.note_joint_rows()
        joint_rows[0] = n_observations
        if _likelihood_sums is not None:
            _likelihood_sums[0] += total
            _likelihood_sums[1] += compiled.carrier
        return published()

    buffered = 0 if per_chunk else block_rows
    n_channels = k_parameters * (k_parameters + 1) // 2
    # Channel-major, so each contracted channel is one contiguous row vector. A joint
    # block keeps its score channels after them, for one array to read.
    stack = np.empty((n_channels if joint is None else joint.stack_rows, buffered))
    curvature = stack[:n_channels]
    score = (
        np.empty((buffered, k_parameters), dtype=np.float64)
        if joint is None
        else stack[n_channels : joint.n_inputs]
    )

    block_pair_exps = (
        layout_pair_factor_exps(layout, panels) if joint is None and block_rows > chunk_rows else {}
    )
    channel_peaks = [0.0] * n_channels

    def _sum_exceeds_limit(rows: int, peak: float, factor_exp: int = 0) -> bool:
        if rows <= 0 or peak <= 0.0:
            return False
        if not math.isfinite(peak):
            return True
        rm, re = math.frexp(float(rows))
        pm, pe = math.frexp(peak)
        m, e = math.frexp(rm * pm)
        prod_exp = re + pe + e
        # Exact check for rows * peak > 2**1000 without float64 overflow.
        if prod_exp > 1001 or (prod_exp == 1001 and m > 0.5):
            return True
        return prod_exp + factor_exp > 1023 or (prod_exp + factor_exp == 1023 and m > 0.5)

    def keep_tables_in_range(rows: int, peak: float, curv_peaks: list[float]) -> None:
        if not math.isfinite(peak) or peak > summed[1]:
            summed[1] = peak
        next_rows = int(summed[0]) + rows
        for c, c_peak in enumerate(curv_peaks):
            if not math.isfinite(c_peak) or c_peak > channel_peaks[c]:
                channel_peaks[c] = c_peak
        if _sum_exceeds_limit(next_rows, summed[1], 0):
            accumulator.release_tables()
        elif tables is not None and not tables.empty:

            def _should_release(key: tuple[int, ...], factor_exp: int) -> bool:
                return _sum_exceeds_limit(next_rows, channel_peaks[key[0]], factor_exp)

            if tables.has_exceeding(_should_release):
                accumulator.release_tables(_should_release)
        summed[0] = next_rows

    def row_plans(start: int, stop: int):
        if start == 0 and stop == n_observations and not packed:
            return _grouped_predictor_plans(layout)
        indices = np.arange(start, stop, dtype=np.intp)
        indices.setflags(write=False)
        rows = RowChunk(start=start, stop=stop, indices=indices)
        plans = []
        for state, panel in zip(layout.predictors, panels, strict=True):
            if panel is None:
                design = _row_design(state, rows, copy=False)
                plans.append(PredictorExecutionPlan(design, state.intercept_index is not None))
                continue
            groups = state.design.group_matrices
            rest = []
            for index in panel.rest:
                child = group_row_range(groups[index], start, stop, copy=False)
                rest.append(groups[index].row_subset(indices) if child is None else child)
            design = panel.packed_design(panel.panel(state.design, start, stop), rest, stop - start)
            plans.append(PredictorExecutionPlan(design, False))
        return tuple(plans)

    formation_cost = k_parameters * (k_parameters + 1) // 2 + sum(
        len(state.design.group_matrices) for state in layout.predictors
    )

    def formation_task(start: int, stop: int, channels: NDArray) -> BlockTask:
        # The certificate's row majorants, formed beside the block's Gram blocks.
        return BlockTask(
            index=0,
            cost=float((stop - start) * formation_cost),
            nbytes=8 * (stop - start) * (k_parameters + 2),
            run=lambda _cache, _profile: formation.add(start, stop, channels),
            place=lambda _value: None,
        )

    def contract(start: int, stop: int) -> None:
        filled = stop - start
        step = filled
        if joint is not None and stack_in_range(stack[: joint.n_inputs], filled):
            accumulator.add_joint_rows(start, stop, stack)
            joint_rows[0] += filled
            return
        # Channels at the edge of float64's range keep the group routes, in their score layout.
        block_score = score[:filled] if joint is None else score[:, :filled].T
        split_pairs: set[tuple[int, int, int]] = set()
        if (tables is not None and not tables.empty) or filled > chunk_rows:
            curv_slice = curvature[:, :filled]
            peak = _channel_peak(block_score, curv_slice)
            curv_peaks = _curvature_channel_peaks(curv_slice)
            if tables is not None and not tables.empty:
                keep_tables_in_range(filled, peak, curv_peaks)
            if filled > chunk_rows:
                if _sum_exceeds_limit(filled, peak, 0):
                    step = chunk_rows
                elif block_pair_exps:
                    split_pairs = {
                        key
                        for key, p_exp in block_pair_exps.items()
                        if (tables is None or not tables.keeps(key))
                        and _sum_exceeds_limit(filled, curv_peaks[key[0]], p_exp)
                    }
        if split_pairs:
            accumulator.add_block(
                row_plans(start, stop),
                block_score,
                curvature[:, :filled],
                beside=formation_task(start, stop, curvature[:, :filled].T),
                skip_pairs=frozenset(split_pairs),
            )
            ordered_pairs = sorted(split_pairs)
            for piece in range(start, stop, chunk_rows):
                end = min(piece + chunk_rows, stop)
                piece_plans = row_plans(piece, end)
                rows = slice(piece - start, end - start)
                for key in ordered_pairs:
                    accumulator.add_pair_block(piece_plans, key, curvature[key[0], rows])
            return
        for piece in range(start, stop, step):
            end = min(piece + step, stop)
            plans = row_plans(piece, end)
            rows = slice(piece - start, end - start)
            # One add per contracted piece, over its contiguous channel rows.
            accumulator.add_block(
                plans,
                block_score[rows],
                curvature[:, rows],
                beside=formation_task(piece, end, curvature[:, rows].T),
            )

    iterator = iter_likelihood_chunks(
        family,
        layout,
        y,
        likelihood_plan,
        coefficients,
        chunk_size=chunk_size,
        curvature_source=curvature_source,
        _range_geometry=True,
        **({"_recover_derivative_failure": True} if _likelihood_sums is not None else {}),
        **({"likelihood_cache": likelihood_cache} if likelihood_cache is not None else {}),
    )
    # Chunks arrive in row order and cover every row once.
    block_start = position = 0
    try:
        for chunk in iterator:
            length = len(chunk.score_eta)
            if per_chunk:
                if tables is not None and not tables.empty:
                    keep_tables_in_range(
                        length,
                        _channel_peak(chunk.score_eta, chunk.curvature_packed),
                        _curvature_channel_peaks(chunk.curvature_packed.T),
                    )
                accumulator.add_block(
                    row_plans(position, position + length),
                    chunk.score_eta,
                    chunk.curvature_packed.T,
                    beside=formation_task(position, position + length, chunk.curvature_packed),
                )
                position = block_start = position + length
            else:
                if position + length - block_start > block_rows:
                    contract(block_start, position)
                    block_start = position
                rows = slice(position - block_start, position + length - block_start)
                position += length
                if joint is None:
                    score[rows] = chunk.score_eta
                else:
                    score[:, rows] = chunk.score_eta.T
                curvature[:, rows] = chunk.curvature_packed.T
            if _likelihood_sums is not None:
                _likelihood_sums[0] += float(
                    np.sum(chunk.optimizing_log_likelihood, dtype=np.float64)
                )
                _likelihood_sums[1] += float(
                    np.sum(chunk.parameter_independent_carrier, dtype=np.float64)
                )
            chunk = None
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()
    if position != n_observations:
        raise RuntimeError("likelihood chunks must cover every row exactly once")
    if block_start < position:
        contract(block_start, position)
    return published()


def _joint_moments(
    layout: StackedLayout, n_rows: int, place, penalty: Arrow, pass_factors
) -> DenseJointGeometry | None:
    """The geometry of rows whose channels and scores ``place(joint, stack, rows)`` writes.

    None where the joint tables do not take them.
    """
    joint = _joint_plan(layout, pass_factors)
    if joint is None:
        return None
    accumulator = GroupedGeometryAccumulator(
        layout, penalty=penalty, coefficients=np.zeros(layout.n_coefficients),
        factors=pass_factors, joint=joint, validated_penalty=True,
    )  # fmt: skip
    for start in range(0, n_rows, joint.block_rows):
        rows = slice(start, min(start + joint.block_rows, n_rows))
        stack = np.zeros((joint.stack_rows, rows.stop - start))
        place(joint, stack, rows)
        if not stack_in_range(stack[: joint.n_inputs], rows.stop - start):
            return None
        accumulator.add_joint_rows(start, rows.stop, stack)
    tables = accumulator.joint_tables
    assert tables is not None
    tables.merge()
    return accumulator.finish()


def joint_least_squares(
    layout: StackedLayout, weights: NDArray, targets, penalty: Arrow, pass_factors
) -> DenseJointGeometry | None:
    """Each predictor's penalized weighted least squares in its own target, as one block system.

    ``targets[k]`` is predictor ``k``'s column. None where the joint tables do not take the rows.
    """

    def place(joint, stack, rows) -> None:
        stack[joint.diagonal] = weights[rows]
        for k, target in enumerate(targets):
            stack[joint.n_channels + k] = weights[rows] * target[rows]

    return _joint_moments(layout, len(weights), place, penalty, pass_factors)


def joint_curvature(
    layout: StackedLayout, channels: NDArray, levels: tuple[slice, ...], pass_factors
) -> Arrow | None:
    """``X' W X`` for the rows' packed ``channels``, an arrow; None where the tables do not take them.

    A weight below the tables' range (:func:`stack_in_range`) is nothing beside a curvature's.
    """

    def place(joint, stack, rows) -> None:
        own = channels[:, rows]
        stack[: joint.n_channels] = np.where(np.abs(own) < 2.0**-128, 0.0, own)

    nothing = ArrowSum(layout.n_coefficients, levels).arrow()
    geometry = _joint_moments(layout, channels.shape[1], place, nothing, pass_factors)
    return None if geometry is None else geometry.data_curvature


def _joint_predictor_rows(joint, values, row_block, read, *, offsets: bool) -> list:
    """``[read(first, last, predictors), ...]`` per pool block: ``predictors`` is ``(K, rows)``."""
    tables, constants = joint.predictor_tables(values)
    predictors = len(joint.sides)

    def task(first: int, last: int):
        scratch = np.empty((predictors, last - first))
        joint.fill_predictors(scratch, 0, last - first, first, tables, constants, offsets=offsets)
        if not joint.predictors_finite(scratch, last - first):
            raise ValueError("chunk predictor evaluation produced non-finite values")
        return read(first, last, scratch)

    return pooled_row_blocks(task, joint.index.shape[1], row_block)


def predictor_change_within(
    layout: StackedLayout, coefficient_step: NDArray, limit: float, pass_factors
) -> bool:
    """Whether the step's tables alone show that it moves no predictor by more than ``limit``.

    The rows' rounded sums are below the tables' bound by far less than the margin here.
    """
    joint = None if pass_factors is None else _joint_plan(layout, pass_factors)
    if joint is None:
        return False
    return joint.predictor_reach(_validated_coefficients(layout, coefficient_step)) < 0.999 * limit


def maximum_chunked_predictor_change(
    layout: StackedLayout,
    coefficient_step: NDArray,
    *,
    chunk_size: ChunkSize,
    pass_factors=None,
) -> float:
    """Return the largest absolute linear-predictor change without full rows."""
    step = _validated_coefficients(layout, coefficient_step)
    n_observations = layout.predictors[0].design.n
    chunk_rows = layout_chunk_size(layout, chunk_size)
    joint = None if pass_factors is None else _joint_plan(layout, pass_factors)
    if joint is not None:

        def largest(_first, _last, change) -> float:
            return float(np.max(np.abs(change), initial=0.0))

        maximum = float(
            np.max(
                _joint_predictor_rows(
                    joint, step, _item_rows(n_observations, chunk_rows), largest, offsets=False
                )
            )
        )
        if not math.isfinite(maximum):
            raise ValueError("chunk predictor evaluation produced non-finite values")
        return maximum
    maximum = 0.0
    support_predictions = _SupportPredictions()
    for rows in iter_row_chunks(n_observations, chunk_rows):
        change = _predictor_values(
            layout,
            step,
            rows,
            include_offsets=False,
            support_predictions=support_predictions,
        )
        maximum = max(maximum, float(np.max(np.abs(change), initial=0.0)))
    return maximum


def subspace_row_curvature(moves: NDArray, curvature_packed: NDArray) -> NDArray[np.float64]:
    """``sum_i M_i' W_i M_i`` for the row moves ``M`` (rows, parameters, width) of a subspace."""
    width = moves.shape[2]
    total = np.zeros((width, width))
    for channel, (left, right) in enumerate(packed_pairs(moves.shape[1])):
        block = moves[:, left].T @ (curvature_packed[:, channel, None] * moves[:, right])
        total += block if left == right else block + block.T
    return total


def chunked_subspace_curvature(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan,
    coefficients: NDArray,
    basis: NDArray,
    *,
    chunk_size: ChunkSize,
    curvature_source: CurvatureSource,
    likelihood_cache=None,
) -> NDArray[np.float64]:
    """The data curvature ``B'X'WX B`` of a coefficient subspace, from the rows of ``X B``."""
    columns = [_validated_coefficients(layout, np.ascontiguousarray(column)) for column in basis.T]
    total = np.zeros((len(columns), len(columns)))
    for chunk in iter_likelihood_chunks(
        family,
        layout,
        y,
        likelihood_plan,
        coefficients,
        chunk_size=chunk_size,
        curvature_source=curvature_source,
        _range_geometry=True,
        likelihood_cache=likelihood_cache,
    ):
        moves = np.stack(
            [
                _predictor_values(layout, column, chunk.rows, include_offsets=False)
                for column in columns
            ],
            axis=2,
        )
        total += subspace_row_curvature(moves, chunk.curvature_packed)
    return total


def materialize_terminal_predictions(
    layout: StackedLayout,
    coefficients: NDArray,
    *,
    chunk_size: ChunkSize,
    pass_factors=None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build required terminal ``n x K`` predictions in one final bounded pass, frozen."""
    coefficient_values = _validated_coefficients(layout, coefficients)
    n_observations = layout.predictors[0].design.n
    k_parameters = len(layout.predictors)
    eta = row_array(n_observations, k_parameters)
    theta = row_array(n_observations, k_parameters)
    chunk_rows = layout_chunk_size(layout, chunk_size)
    joint = None if pass_factors is None else _joint_plan(layout, pass_factors)
    if joint is not None:

        def place(first: int, last: int, predictors: NDArray) -> None:
            eta[first:last] = predictors.T
            theta[first:last] = _theta_chunk(layout, eta[first:last])

        _joint_predictor_rows(
            joint, coefficient_values, _item_rows(n_observations, chunk_rows), place, offsets=True
        )
    else:
        support_predictions = _SupportPredictions()
        for rows in iter_row_chunks(n_observations, chunk_rows):
            eta_chunk = _predictor_values(
                layout,
                coefficient_values,
                rows,
                include_offsets=True,
                support_predictions=support_predictions,
            )
            theta_chunk = _theta_chunk(layout, eta_chunk)
            eta[rows.start : rows.stop] = eta_chunk
            theta[rows.start : rows.stop] = theta_chunk
    return frozen(eta), frozen(theta)


def predictions_are(
    layout: StackedLayout,
    coefficients: NDArray,
    eta: NDArray,
    theta: NDArray,
    *,
    chunk_size: ChunkSize,
    pass_factors=None,
) -> bool:
    """Whether the coefficients' predictors and parameters are, bit for bit, ``eta`` and ``theta``."""
    n_observations = layout.predictors[0].design.n
    chunk_rows = layout_chunk_size(layout, chunk_size)
    joint = None if pass_factors is None else _joint_plan(layout, pass_factors)
    if joint is not None:

        def same(first: int, last: int, predictors: NDArray) -> bool:
            rows = predictors.T
            return np.array_equal(rows, eta[first:last]) and np.array_equal(
                _theta_chunk(layout, rows), theta[first:last]
            )

        return all(
            _joint_predictor_rows(
                joint, coefficients, _item_rows(n_observations, chunk_rows), same, offsets=True
            )
        )
    support_predictions = _SupportPredictions()
    for rows in iter_row_chunks(n_observations, chunk_rows):
        values = _predictor_values(
            layout,
            coefficients,
            rows,
            include_offsets=True,
            support_predictions=support_predictions,
        )
        if not np.array_equal(values, eta[rows.start : rows.stop]) or not np.array_equal(
            _theta_chunk(layout, values), theta[rows.start : rows.stop]
        ):
            return False
    return True


__all__ = [
    "AUTO_CHUNK_MEMORY_BYTES",
    "ChunkSize",
    "ChunkedLikelihoodSums",
    "LikelihoodChunk",
    "RowChunk",
    "assemble_chunked_geometry",
    "chunked_subspace_curvature",
    "evaluate_chunked_log_likelihood",
    "iter_likelihood_chunks",
    "iter_row_chunks",
    "materialize_terminal_predictions",
    "maximum_chunked_predictor_change",
    "layout_chunk_size",
    "predictor_change_within",
    "resolve_chunk_size",
    "subspace_row_curvature",
]
