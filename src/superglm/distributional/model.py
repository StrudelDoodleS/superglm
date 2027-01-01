"""Internal dense distributional model harness for fixed smoothing parameters."""

from __future__ import annotations

import contextlib
import copy
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import groupby
from types import MappingProxyType
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm._predictor_compiler import _has_free_lines
from superglm._utils import warn_exposure_twice
from superglm._warn import quiet_warnings
from superglm.diagnostics.separation import disclose_levels_without_curves
from superglm.distributional._common import borrow_law, no_law_rows
from superglm.distributional.family import (
    ChunkPreparedLikelihoodFamily,
    ClassFamily,
    DefaultPredictionFamily,
    DistributionalFamily,
    DistributionFunctionFamily,
    FamilyLikelihoodPlan,
    MedianPredictionFamily,
    ObservationContract,
    ResponseBoundaryFamily,
    _likelihood_reuse_contract,
    bounded_observation,
    family_label,
    plan_observation,
    point_masses,
)
from superglm.distributional.fit_state import (
    CompactNullModel,
    DistributionalFitState,
    prepare_distributional_fit_state,
)
from superglm.distributional.inference import JointInference
from superglm.distributional.kernels._declared_adapter import probabilities
from superglm.distributional.layout import (
    StackedLayout,
    build_stacked_layout,
    with_held,
)
from superglm.distributional.likelihood_identity import legacy_identifier_problem
from superglm.distributional.observation import (
    BoundPair,
    CensoredRows,
    resolve_response_bounds,
    unvalidated_bound_arrays,
)
from superglm.distributional.offsets import (
    prediction_offsets,
    shape_fit_offsets,
    sum_offset_sources,
)
from superglm.distributional.prediction_design import (
    DESIGN_BLOCK_ROWS,
    ROW_INDEPENDENT_TERMS,
    _as_contribution,
    _score_feature,
    _score_interaction,
    _term_indices,
    group_level_values,
    interaction_parent_columns,
    label_columns,
    require_columns,
    warn_population_levels,
)
from superglm.distributional.predictor import (
    CompiledPredictor,
    Predictor,
    compile_predictors,
    designs_of,
    resolve_predictor_links,
    rows_left_out,
    terms_of,
)
from superglm.distributional.response import (
    require_scalar_response,
    response_spec,
    unvalidated_response,
    validated_response_array,
)
from superglm.distributional.results.fit import DistributionalFitResult
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.shape import ShapeFace
from superglm.distributional.results.smoothing import DistributionalEFSResult
from superglm.distributional.results.solver import DenseSolverConfig, DenseSolverResult
from superglm.distributional.separation import (
    apply_separation_policy,
    censored_recession,
    class_predictors,
    curve_scan,
    disclose_driven_curves,
    disclose_predictor_separation,
    format_censored_separation_message,
    level_claims,
    predictor_response_boundaries,
    record_factor_smooth_levels,
    scan_censored_separation,
    scan_predictor_separation,
    scanned_response,
    validate_separation_policy,
    warn_on_separated_prediction,
)
from superglm.distributional.smoothing.held import left_by, slopes_left
from superglm.distributional.smoothing.loop import fit_distributional_efs
from superglm.distributional.solver.chunks import ChunkSize
from superglm.distributional.solver.shape import refit_with_shape_rules, shape_rows
from superglm.distributional.solver.solver import fit_dense_fixed_lambda
from superglm.distributional.timing import FitPhaseRecorder, measure_phase
from superglm.distributional.weights import (
    ResolvedLikelihoodWeights,
    UnsupportedLikelihoodContractError,
    WeightContract,
    resolve_likelihood_weights,
    without_rows,
)
from superglm.features._change_point_rows import change_points_of, check_combinations
from superglm.features.change_point import Placements
from superglm.features.factor_smooth import disclose_factors_of_groups
from superglm.features.missing import (
    check_numbers,
    mark_dates,
    naming_blanks,
    record_claims,
    takes_blanks,
    warn_blanks,
    warn_no_level,
)
from superglm.features.points import finds_points, note_stretches, support, to_find
from superglm.types import reported_lambdas


def _readonly(values: NDArray, missing: NDArray | None = None) -> NDArray[np.float64]:
    """Freeze finite values; ``missing`` marks the rows with no value, set to NaN."""
    result = np.array(values, dtype=np.float64, copy=True)
    if missing is not None:
        result[missing] = np.nan
    if not np.all(np.isfinite(result if missing is None else result[~missing])):
        raise ValueError("prediction produced non-finite values")
    result.setflags(write=False)
    return result


def _readonly_default_prediction(
    values: NDArray, missing: NDArray | None = None
) -> NDArray[np.float64]:
    """Freeze a default prediction while preserving a legitimate infinite mean.

    ``missing`` marks the rows with no value, set to NaN.
    """
    result = np.array(values, dtype=np.float64, copy=True)
    if missing is not None:
        result[missing] = np.nan
    kept = result if missing is None else result[~missing]
    if np.any(np.isnan(kept)) or np.any(np.isneginf(kept)):
        raise ValueError("prediction produced NaN or negative infinity")
    result.setflags(write=False)
    return result


def _unvalidated_response_shape(y: NDArray, n_observations: int) -> NDArray:
    """Legacy scalar-only boundary for scalar diagnostics and row operations."""
    try:
        response = np.asarray(y)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("y must be one-dimensional with one value per input row") from exc
    if response.shape != (n_observations,):
        raise ValueError("y must be one-dimensional with one value per input row")
    return response


def _unvalidated_offset_shapes(
    offsets: Mapping[str, NDArray] | None,
    n_observations: int,
) -> Mapping[str, NDArray] | None:
    """Check only original offset row shapes, deferring values and names."""
    if offsets is None:
        return None
    if not isinstance(offsets, Mapping):
        raise TypeError("offsets must be a predictor-keyed mapping")
    shaped: dict[str, NDArray] = {}
    for name, values in offsets.items():
        try:
            offset = np.asarray(values)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"offset for {name!r} must be one-dimensional with length {n_observations}"
            ) from exc
        if offset.shape != (n_observations,):
            raise ValueError(
                f"offset for {name!r} must be one-dimensional with length {n_observations}"
            )
        shaped[name] = offset
    return shaped


def _take_unvalidated_offsets(
    offsets: Mapping[str, NDArray] | None,
    positions: NDArray[np.integer],
) -> dict[str, NDArray] | None:
    if offsets is None:
        return None
    return {name: np.array(values[positions], copy=True) for name, values in offsets.items()}


def _prediction_offsets(
    offsets: Mapping[str, NDArray] | None,
    predictor_names: tuple[str, ...],
    n_observations: int,
) -> dict[str, NDArray[np.float64]]:
    supplied: Mapping[str, NDArray] = {} if offsets is None else offsets
    if not isinstance(supplied, Mapping):
        raise TypeError("offsets must be a predictor-keyed mapping")
    unknown = tuple(name for name in supplied if name not in predictor_names)
    if unknown:
        raise ValueError(f"unknown offset predictor name: {', '.join(unknown)}")
    result: dict[str, NDArray[np.float64]] = {}
    for name in predictor_names:
        if name not in supplied:
            result[name] = _readonly(np.zeros(n_observations, dtype=np.float64))
            continue
        try:
            values = np.asarray(supplied[name], dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"offset for {name!r} must contain finite numeric values") from exc
        if values.ndim != 1 or len(values) != n_observations:
            raise ValueError(
                f"offset for {name!r} must be one-dimensional with length {n_observations}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"offset for {name!r} must contain only finite values")
        result[name] = _readonly(values)
    return result


@dataclass(frozen=True)
class _EtaTask:
    """One term's contribution over ``rows`` of the frame: ``run()`` is ``(values, levels)``."""

    term: str
    rows: slice
    run: Callable[[], tuple[NDArray, list]]


def _score_term(
    term: str,
    n_rows: int,
    score: Callable[[], NDArray],
    levels: list | None = None,
    *,
    bounded: bool = False,
    inputs: Sequence[NDArray] = (),
) -> tuple[NDArray, list]:
    """A term's contribution; under a ``bounded`` link one that overflows is kept.

    A link that declares a domain (``bounded``) gives a row whose predictor
    overflows, or is NaN as ``inf - inf``, no value, and the domain check names
    it: refusing the contribution here would cost every other row its quote, and
    NumPy's floating-point warning would repeat the check's. A covariate in
    ``inputs`` that is not finite is a fault in the data, refused as before.
    """
    with _bounded_arithmetic(bounded):
        values = score()
    contribution = _as_contribution(
        values, n_observations=n_rows, term_name=term, finite=not bounded
    )
    if bounded:
        lost = ~np.isfinite(contribution)
        if np.any(lost) and any(
            column.dtype.kind == "f" and np.any(lost & ~np.isfinite(column))
            for column in map(np.asarray, inputs)
        ):
            raise ValueError(f"prediction contribution for {term!r} is invalid")
    return contribution, levels or []


def _bounded_arithmetic(bounded: bool):
    """NumPy's overflow and invalid-value warnings silenced under a ``bounded`` link (``_score_term``)."""
    return np.errstate(over="ignore", invalid="ignore") if bounded else contextlib.nullcontext()


def _is_bounded(state: Any) -> bool:
    """Whether a predictor's link declares a domain (``links.declared_eta_domain``)."""
    from superglm.links import outside_eta_domain

    return outside_eta_domain(state.link) is not None


def _readonly_eta(eta: NDArray, bounded: NDArray[np.bool_] | bool) -> NDArray[np.float64]:
    """Freeze a linear predictor: finite, except in a column whose link is ``bounded``.

    There a predictor that is not finite is outside the domain, and its row has
    no value of that parameter (``_score_term``).
    """
    result = np.array(eta, dtype=np.float64, copy=True)
    checked = (
        result
        if not np.any(bounded)
        else result[~np.broadcast_to(np.asarray(bounded, dtype=bool), result.shape)]
    )
    if not np.all(np.isfinite(checked)):
        raise ValueError("prediction produced non-finite values")
    result.setflags(write=False)
    return result


def _level_effects(effects: NDArray, columns: NDArray) -> NDArray:
    """``effects`` at each row's column, the last (zero) entry for a row with none."""
    return effects[columns]


def _eta_tasks(
    frame: EagerFrame,
    predictor: CompiledPredictor,
    layout: StackedLayout,
    coefficients: NDArray[np.float64],
    spans: Sequence[slice] | None = None,
    labels: Mapping[tuple[str, str], NDArray] | None = None,
    dropped: Hashable | None = None,
) -> list[_EtaTask]:
    """The scoring tasks of one predictor, in the order its terms are added to eta.

    ``spans`` splits each term made of numeric covariates alone (``ROW_INDEPENDENT_TERMS``), and
    each label term read from the frame's codes, into row ranges that can be scored on any thread;
    every other term is one task over the frame. ``dropped`` names a feature that gets no task
    where its coefficients are all zero, which changes no bit of eta: its rows would add zeros
    to a sum that starts at +0, and such a sum never holds -0.
    """
    state = layout.predictors[predictor.parameter_index]
    intercept_width = int(state.intercept_index is not None)
    slopes = coefficients[state.coefficient_slice][intercept_width:]
    whole = slice(0, len(frame))
    tasks: list[_EtaTask] = []
    assigned = np.zeros(len(slopes), dtype=np.bool_)
    score_term = partial(_score_term, bounded=_is_bounded(state))

    def ranges(spec: Any) -> Sequence[slice]:
        return spans if spans and type(spec) in ROW_INDEPENDENT_TERMS else (whole,)

    for name in predictor.compiled.feature_order:
        indices = _term_indices(predictor.compiled.groups, name)
        if name == dropped and not np.any(slopes[indices]):
            assigned[indices] = True
            continue
        spec = predictor.compiled.specs[name]
        column, beta = frame.column_array(name), slopes[indices]
        coded = None if labels is None else labels.get((predictor.name, name))
        if coded is not None:
            # a label term's rows are its level effects, read from the frame's codes, which
            # checked the levels and warned once for the frame when they were made
            effects = np.append(beta, 0.0)
            for rows in spans or (whole,):
                tasks.append(
                    _EtaTask(
                        name,
                        rows,
                        partial(
                            score_term,
                            name,
                            rows.stop - rows.start,
                            partial(_level_effects, effects, coded[rows]),
                        ),
                    )
                )
            assigned[indices] = True
            continue
        for rows in ranges(spec):
            values = column[rows]
            tasks.append(
                _EtaTask(
                    name,
                    rows,
                    partial(
                        score_term,
                        name,
                        len(values),
                        partial(_score_feature, spec, values, beta),
                        inputs=(values,),
                    ),
                )
            )
        assigned[indices] = True

    for name in predictor.compiled.interaction_order:
        interaction = predictor.compiled.interaction_specs[name]
        indices = _term_indices(predictor.compiled.groups, name)
        left_name, right_name = interaction.parent_names
        group = getattr(interaction, "group", None)
        constants = (
            group_level_values(
                predictor, interaction, slopes[_term_indices(predictor.compiled.groups, group)]
            )
            if group in predictor.compiled.feature_order
            else None
        )
        left, right = interaction_parent_columns(
            predictor, interaction, frame.column_array(left_name), frame.column_array(right_name)
        )
        for rows in ranges(interaction):
            levels: list = []
            tasks.append(
                _EtaTask(
                    name,
                    rows,
                    partial(
                        score_term,
                        name,
                        rows.stop - rows.start,
                        partial(
                            _score_interaction,
                            interaction,
                            left[rows],
                            right[rows],
                            slopes[indices],
                            named=levels,
                            level_constants=constants,
                        ),
                        levels,
                        inputs=(left[rows], right[rows]),
                    ),
                )
            )
        assigned[indices] = True

    if not np.all(assigned):
        missing = np.flatnonzero(~assigned).tolist()
        raise RuntimeError(f"prediction plan did not assign local coefficient columns {missing}")
    return tasks


def _assemble_eta(
    predictor: CompiledPredictor,
    layout: StackedLayout,
    coefficients: NDArray[np.float64],
    offset: NDArray,
    tasks: Sequence[_EtaTask],
    results: Sequence[tuple[NDArray, list]],
    n_rows: int,
    named: list[str] | None,
) -> NDArray[np.float64]:
    state = layout.predictors[predictor.parameter_index]
    local_coefficients = coefficients[state.coefficient_slice]
    intercept_width = int(state.intercept_index is not None)
    bounded = _is_bounded(state)
    eta = np.zeros(n_rows, dtype=np.float64)
    with _bounded_arithmetic(bounded):
        for task, (contribution, levels) in zip(tasks, results, strict=True):
            if levels and named is not None:
                named.append(
                    f"{predictor.name} term {task.term!r} levels {', '.join(map(str, levels))}"
                )
            eta[task.rows] += contribution
        # Match geometry, value screens and terminal materialization: accumulate
        # the ordered slopes first, then add the intercept and finally the offset.
        if intercept_width:
            if len(local_coefficients) > 1:
                eta += local_coefficients[0]
            else:
                eta[:] = local_coefficients[0]
        eta += offset
    return _readonly_eta(eta, bounded)


def _dropped_in(
    predictor: CompiledPredictor, dropped: tuple[str, Hashable] | None
) -> Hashable | None:
    """The feature of ``predictor`` that ``dropped`` names, if it names one of this predictor's."""
    return dropped[1] if dropped is not None and dropped[0] == predictor.name else None


def _predict_one_eta(
    frame: EagerFrame,
    predictor: CompiledPredictor,
    layout: StackedLayout,
    coefficients: NDArray[np.float64],
    offset: NDArray,
    named: list[str] | None = None,
    dropped: Hashable | None = None,
) -> NDArray[np.float64]:
    tasks = _eta_tasks(frame, predictor, layout, coefficients, dropped=dropped)
    results = [task.run() for task in tasks]
    return _assemble_eta(predictor, layout, coefficients, offset, tasks, results, len(frame), named)


#: Frames of at least this many rows are scored on the worker pool; a smaller one, which is every
#: quote, runs inline and starts no thread.
POOLED_PREDICTION_ROWS = 2 * DESIGN_BLOCK_ROWS


def _predict_eta_pooled(
    frame: EagerFrame,
    predictors: Sequence[CompiledPredictor],
    layout: StackedLayout,
    coefficients: NDArray[np.float64],
    offsets: Mapping[str, NDArray],
    named: list[str],
    dropped: tuple[str, Hashable] | None = None,
) -> NDArray[np.float64]:
    """Every predictor's eta, a block of rows at a time on ``superglm``'s pool.

    A term that is one task over the frame (a label term that checks its levels, an ``sz`` term)
    is scored first, so it checks and warns once for the frame. Each worker then forms one block
    of one predictor's eta, adding its terms in the order ``_predict_one_eta`` adds them, so the
    result is the same at any ``n_jobs``, and holds one term's block at a time: the only
    contributions kept for the whole frame are those of the terms that are one task over it.
    """
    from superglm._parallel import pooled_for

    n = len(frame)
    spans = [slice(lo, min(lo + DESIGN_BLOCK_ROWS, n)) for lo in range(0, n, DESIGN_BLOCK_ROWS)]
    labels = label_columns(frame, predictors)
    grouped = [
        [
            list(tasks)
            for _, tasks in groupby(
                _eta_tasks(frame, p, layout, coefficients, spans, labels, _dropped_in(p, dropped)),
                key=lambda t: t.term,
            )
        ]
        for p in predictors
    ]
    keys = [
        (i, k)
        for i, terms in enumerate(grouped)
        for k, tasks in enumerate(terms)
        if len(tasks) == 1
    ]
    scored = (
        dict(
            zip(
                keys,
                # Each of these reads its term over the whole frame, in one task.
                pooled_for(
                    lambda key: grouped[key[0]][key[1]][0].run(),
                    keys,
                    max(n, DESIGN_BLOCK_ROWS) * 8 * 16,
                ),
                strict=True,
            )
        )
        if keys
        else {}
    )
    for (i, k), (_, levels) in scored.items():
        if levels:
            named.append(
                f"{predictors[i].name} term {grouped[i][k][0].term!r} levels "
                f"{', '.join(map(str, levels))}"
            )
    eta = np.empty((n, len(predictors)), dtype=np.float64)

    def form(job: tuple[int, int]) -> None:
        i, block = job
        rows = spans[block]
        state = layout.predictors[predictors[i].parameter_index]
        local = coefficients[state.coefficient_slice]
        out = np.zeros(rows.stop - rows.start, dtype=np.float64)
        with _bounded_arithmetic(_is_bounded(state)):
            for k, tasks in enumerate(grouped[i]):
                out += scored[(i, k)][0][rows] if len(tasks) == 1 else tasks[block].run()[0]
            # as ``_assemble_eta``: the ordered slopes, then the intercept, then the offset
            if state.intercept_index is not None:
                if len(local) > 1:
                    out += local[0]
                else:
                    out[:] = local[0]
            out += offsets[predictors[i].name][rows]
        eta[rows, i] = out

    # A job here holds one block of one term at a time, whatever the frame.
    pooled_for(
        form,
        [(i, b) for i in range(len(predictors)) for b in range(len(spans))],
        DESIGN_BLOCK_ROWS * 8 * 16,
    )
    return eta


@dataclass(frozen=True)
class DenseDistributionalModel:
    """Internal model whose complete fitted revision is one atomic reference."""

    family: DistributionalFamily
    _fit_state: DistributionalFitState
    # Whether the family supplied expected information at fit time, from a loaded
    # manifest (None if fitted here); schema-8 curvature scope depended on it.
    recorded_expected_information: bool | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.family, DistributionalFamily):
            raise TypeError("family must implement DistributionalFamily")
        self._validate_candidate(self._fit_state)

    def _validate_candidate(self, candidate: DistributionalFitState) -> None:
        if not isinstance(candidate, DistributionalFitState):
            raise TypeError("fit state must be DistributionalFitState")
        family_names = tuple(parameter.name for parameter in self.family.parameters)
        state_names = tuple(state.name for state in candidate.layout.predictors)
        if state_names != family_names:
            raise ValueError("fit-state predictors must follow family parameter order")

    def _publish(self, candidate: DistributionalFitState) -> None:
        """Install a prevalidated revision with one allocation-free reference swap."""
        self._validate_candidate(candidate)
        object.__setattr__(self, "_fit_state", candidate)

    @property
    def fit_state(self) -> DistributionalFitState:
        return self._fit_state

    @property
    def compiled_predictors(self) -> tuple[CompiledPredictor, ...]:
        return self._fit_state.compiled_predictors

    @property
    def layout(self) -> StackedLayout:
        return self._fit_state.layout

    @property
    def lambdas(self) -> Mapping[str, float]:
        return self._fit_state.lambdas

    @property
    def result(self) -> DenseSolverResult:
        return self._fit_state.solver_result

    @property
    def smoothing(self) -> DistributionalEFSResult | None:
        return self._fit_state.smoothing

    @property
    def fitted_result(self) -> DistributionalFitResult:
        return self._fit_state.result

    @property
    def inference(self) -> JointInference:
        return self._fit_state.inference

    @property
    def null_model(self) -> CompactNullModel:
        return self._fit_state.null_model

    @property
    def coefficients(self) -> NDArray[np.float64]:
        """The coefficients the fit reports: the hand edit's, else the fit result's."""
        return self._fit_state.reported_coefficients

    @property
    def prediction_coefficients(self) -> NDArray[np.float64]:
        """What predictions and posterior draws use: the hand edit's, else ``result``'s."""
        edit = self._fit_state.hand_edit
        return self.result.coefficients if edit is None else edit.coefficients

    @property
    def covariance(self) -> NDArray[np.float64]:
        return self.fitted_result.covariance

    @property
    def predictor_coefficients(self) -> Mapping[str, NDArray[np.float64]]:
        state = self._fit_state
        if state.hand_edit is None:
            return self.fitted_result.predictor_coefficients
        return MappingProxyType(
            {
                predictor.name: state.hand_edit.coefficients[predictor.coefficient_slice]
                for predictor in state.layout.predictors
            }
        )

    @property
    def smoothing_parameters(self) -> Mapping[str, float]:
        return self.fitted_result.smoothing_parameters

    @property
    def telemetry(self):
        return self.fitted_result.curvature_telemetry

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return self.fitted_result.parameter_names

    def predict_eta(
        self,
        X: FrameLike | EagerFrame,
        *,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> NDArray[np.float64]:
        """Evaluate every fitted predictor in family parameter order."""
        return self.predict_eta_at(self.prediction_coefficients, X, offsets=offsets)

    def predict_eta_at(
        self,
        coefficients: NDArray[np.float64],
        X: FrameLike | EagerFrame,
        *,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> NDArray[np.float64]:
        """Evaluate every predictor at a full coefficient vector in the fit's layout."""
        frame = as_eager_frame(X)
        resolved_offsets = prediction_offsets(self.fit_state.predictor_templates, frame, offsets)
        eta = self._predict_eta_resolved(coefficients, frame, resolved_offsets)
        warn_blanks(frame, designs_of(self.compiled_predictors))
        return eta

    def _predict_parameters_resolved(self, X, offsets) -> NDArray[np.float64]:
        """Internal prediction with a complete, already-resolved link-scale sum."""
        return self.parameters_from_eta(
            self._predict_eta_resolved(self.prediction_coefficients, X, offsets)
        )

    def _predict_eta_resolved(
        self, coefficients, X, offsets, *, dropped: tuple[str, Hashable] | None = None
    ) -> NDArray[np.float64]:
        """Internal path for retained rows and scoring; never resolve declarations twice.

        ``dropped``, a predictor's name and one of its features, leaves that feature unscored
        where its coefficients are all zero (``_eta_tasks``): the same eta, without its basis.
        """
        frame = as_eager_frame(X)
        predictor_names = tuple(predictor.name for predictor in self.compiled_predictors)
        resolved_offsets = _prediction_offsets(offsets, predictor_names, len(frame))
        require_columns(frame, self.compiled_predictors)
        named: list[str] = []
        with naming_blanks(frame, designs_of(self.compiled_predictors)):
            if len(frame) >= POOLED_PREDICTION_ROWS:
                eta = _predict_eta_pooled(
                    frame,
                    self.compiled_predictors,
                    self.layout,
                    coefficients,
                    resolved_offsets,
                    named,
                    dropped,
                )
            else:
                eta = np.column_stack(
                    tuple(
                        _predict_one_eta(
                            frame,
                            predictor,
                            self.layout,
                            coefficients,
                            resolved_offsets[predictor.name],
                            named,
                            _dropped_in(predictor, dropped),
                        )
                        for predictor in self.compiled_predictors
                    )
                )
        warn_population_levels(named)
        bounded = np.array(
            [
                _is_bounded(self.layout.predictors[p.parameter_index])
                for p in self.compiled_predictors
            ]
        )
        return _readonly_eta(eta, bounded)

    def predict_parameters(
        self,
        X: FrameLike | EagerFrame,
        *,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> NDArray[np.float64]:
        """Return fitted natural parameters in family order.

        A row whose predictor leaves its link's declared domain has no value of
        that parameter (``eta <= 0`` under a negative-power ``PowerLink``): it
        reads NaN, with one warning naming it, as ``SuperGLM.predict`` does.
        """
        theta, outside = self._predicted_parameters(X, offsets)
        return _readonly(theta, outside)

    def _predicted_parameters(
        self,
        X: FrameLike | EagerFrame,
        offsets: Mapping[str, NDArray] | None,
        *,
        warn: bool = True,
        eta: NDArray | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Return each row's parameters and the missing-value mask.

        Rows outside a link's declared domain carry an interior stand-in for that
        parameter; rows whose parameter overflows or underflows float64 carry NaN,
        which distribution readers replace with another row's law (``borrow_law``)
        before blanking. Emits one warning unless ``warn`` is false; pass
        precomputed ``eta`` to avoid rebuilding linear predictors.
        """
        eta = self.predict_eta(X, offsets=offsets) if eta is None else eta
        theta, outside = self._values_and_gaps(eta)
        if warn and np.any(outside):
            from superglm.model.base import warn_no_value

            warn_no_value(outside.any(axis=1), self.no_value_parameters(outside))
        if warn:
            outside[no_law_rows(self.family, theta, outside), 0] = True
        return theta, outside

    def no_value_parameters(self, outside: NDArray[np.bool_]) -> str:
        """The parameters ``outside`` marks (a column per parameter), each with its link's domain."""
        from superglm.links import declared_eta_domain, eta_domain_text

        def limits(link: Any) -> str:
            return "" if declared_eta_domain(link) is None else f"{eta_domain_text(link)} "

        return ", ".join(
            f"{state.name!r} under the {type(state.link).__name__}, which has one only at a "
            f"linear predictor {limits(state.link)}whose value a float can hold"
            for state, column in zip(self.layout.predictors, np.asarray(outside).T, strict=True)
            if np.any(column)
        )

    def outside_domain(self, eta: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Return a per-row, per-parameter mask where the parameter has no value at ``eta``.

        True where ``eta`` leaves the link's declared domain
        (``links.declared_eta_domain``), or where the inverse link of a finite
        ``eta`` overflows or underflows out of the parameter's support.
        """
        return self._values_and_gaps(eta)[1]

    def _values_and_gaps(
        self, eta: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Return values at ``eta`` (stand-in off-domain, NaN on float64 gaps) and the gap mask."""
        theta, outside = np.empty(np.shape(eta)), np.zeros(np.shape(eta), dtype=bool)
        for index in range(len(self.layout.predictors)):
            theta[:, index], outside[:, index] = self.values_or_gaps(eta[:, index], index)
        return theta, outside

    def _require_support(self, values: NDArray, parameter_index: int) -> None:
        """Raise ``ValueError`` if any value, including NaN, lies outside parameter support."""
        if not np.all(self.family.parameters[parameter_index].support.contains(values)):
            name = self.layout.predictors[parameter_index].name
            raise ValueError(f"prediction parameter {name!r} is outside its finite support")

    def _outside_domain(
        self, column: NDArray[np.float64], parameter_index: int
    ) -> NDArray[np.bool_]:
        """``outside_domain`` for one parameter's predictors ``column``."""
        from superglm.links import outside_eta_domain

        rows = outside_eta_domain(self.layout.predictors[parameter_index].link)
        if rows is None:
            return np.zeros(np.shape(column), dtype=bool)
        return np.asarray(rows(column), dtype=bool)

    def inverse_on_domain(
        self, column: NDArray[np.float64], parameter_index: int
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """One parameter's inverse link of its predictors ``column``, and where it has no value.

        The one place a SuperLSS turns a predictor into a parameter, but for the posterior
        draws of one its link keeps between two walls (``posterior_parameters``): a predictor
        outside the link's declared domain (``outside_domain``) is read at one
        inside it instead, since at its own the inverse can overflow, or a floor
        in it quote a value; the caller refuses those rows or sets them to NaN.
        """
        from superglm.links import interior_eta

        state = self.layout.predictors[parameter_index]
        outside = self._outside_domain(column, parameter_index)
        if np.any(outside):
            column = np.where(outside, interior_eta(state.link), column)
        # Overflow is refused by the callers' support checks.
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(state.link.inverse(column), dtype=np.float64)
        if values.shape != np.shape(column):
            raise ValueError(f"inverse link for {state.name!r} returned an invalid shape")
        return values, outside

    def values_or_gaps(
        self, column: NDArray[np.float64], parameter_index: int
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Return inverse-link values (stand-in off-domain, NaN on float64 gaps) and the gap mask.

        Extends ``inverse_on_domain`` for prediction and scoring readers: declared-domain
        exits keep their interior stand-in, entries rounded onto a non-zero open support
        bound move inside (``ParameterSupport.inside``), finite predictors that overflow
        or underflow outside parameter support become NaN (replaced via ``borrow_law``),
        and any remaining out-of-support values (such as non-finite predictors) are
        refused via ``_require_support``. Search trials and shape repair keep
        ``inverse_on_domain``.
        """
        values, outside = self.inverse_on_domain(column, parameter_index)
        support = self.family.parameters[parameter_index].support
        values = support.inside(values)
        held = support.contains(values)
        if not np.all(held):
            lost = np.isfinite(column) & ~held
            self._require_support(values[~lost], parameter_index)
            values, outside = np.where(lost, np.nan, values), outside | lost
        return values, outside

    def parameters_from_eta(
        self, eta: NDArray[np.float64], *, outside_domain: str = "raise"
    ) -> NDArray[np.float64]:
        """Apply each parameter's inverse link to its linear predictor column."""
        theta = np.empty_like(eta)
        for parameter_index in range(len(self.layout.predictors)):
            theta[:, parameter_index] = self.parameter_from_eta(
                eta, parameter_index, outside_domain=outside_domain
            )
        return _readonly(theta)

    def parameter_from_eta(
        self, eta: NDArray[np.float64], parameter_index: int, *, outside_domain: str = "trial"
    ) -> NDArray:
        """One parameter's column of ``parameters_from_eta(eta)``, by the same operations.

        A row whose predictor leaves the link's declared domain has no value
        (``outside_domain``): ``"raise"`` refuses missing values (including
        overflow and underflow) with ``NoPredictedMeanError`` for scoring readers;
        ``"interior"`` supplies an interior stand-in for prediction readers to
        replace with NaN; ``"trial"`` uses ``inverse_on_domain`` directly, refusing
        declared-domain exits with ``NoPredictedMeanError`` and any value on or
        outside an open parameter support bound with ``ValueError``.
        """
        state = self.layout.predictors[parameter_index]
        read = self.inverse_on_domain if outside_domain == "trial" else self.values_or_gaps
        values, outside = read(eta[:, parameter_index], parameter_index)
        if outside_domain != "interior" and np.any(outside):
            from superglm.links import declared_eta_domain
            from superglm.model.base import NoPredictedMeanError, _shown_positions

            positions = np.flatnonzero(outside)
            raise NoPredictedMeanError(
                f"prediction parameter {state.name!r} has no value on {positions.size} of the "
                f"{outside.size} rows read (positions among them {_shown_positions(positions)}): "
                f"the {type(state.link).__name__} has none at their linear predictor",
                positions=positions,
                n_rows=int(outside.size),
                link=type(state.link).__name__,
                what="the scores",
                advice=""
                if declared_eta_domain(state.link) is None
                else ", or refit with a log link",
                value=f"value of {state.name!r}",
            )
        if outside_domain == "trial":
            self._require_support(values, parameter_index)
        return values

    def predict(
        self,
        X: FrameLike | EagerFrame,
        *,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> NDArray[np.float64]:
        """Return the family-defined default prediction quantity."""
        family = self.family
        if isinstance(family, DefaultPredictionFamily):
            read = family.default_prediction
        elif isinstance(family, MedianPredictionFamily):
            read = family.predicted_median
        else:
            raise NotImplementedError(
                "this distributional family has no default prediction; use predict_parameters()"
            )
        theta, outside = self._predicted_parameters(X, offsets)
        if not len(theta):
            return _readonly(np.empty((0, *response_spec(family).shape)))
        missing = outside.any(axis=1)
        if np.any(missing) and np.all(borrow_law(theta)):  # No row has a law to read.
            values = np.full((len(theta), *response_spec(family).shape), np.nan)
        else:
            values = np.asarray(read(theta), dtype=np.float64)
        return _readonly_default_prediction(values, missing)

    def _on_predicted_laws(
        self,
        X: FrameLike | EagerFrame,
        offsets: Mapping[str, NDArray] | None,
        values: NDArray | float,
        evaluate: Callable[[NDArray, NDArray], NDArray],
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Return ``evaluate(values, theta)`` per row and a boolean mask of rows without a law.

        Declared-domain exits evaluate at their interior stand-in and are blanked;
        float64 overflow/underflow rows carry NaN and borrow another row's law via
        ``borrow_law`` (skipping evaluation if all rows are NaN or empty). Rows
        rejected by ``family.has_law`` use ``family.with_law`` stand-ins so amounts
        and probabilities are validated before the caller blanks masked entries.
        """
        theta, outside = self._predicted_parameters(X, offsets)
        warn_on_separated_prediction(self.compiled_predictors, X)
        amounts = np.broadcast_to(np.asarray(values, dtype=np.float64), (len(theta),))
        missing = outside.any(axis=1)
        if not len(theta):  # Families need not accept zero-row parameter arrays.
            return amounts, missing
        if np.any(missing) and np.all(borrow_law(theta)):  # No row has a law to read.
            return np.full(len(theta), np.nan), missing
        has_law = getattr(self.family, "has_law", None)
        lawful = None if has_law is None else has_law(theta)
        if lawful is None or np.all(lawful):
            return np.asarray(evaluate(amounts, theta), dtype=np.float64), missing
        from superglm.model.base import warn_no_law

        stand_in = np.where(lawful[:, None], theta, self.family.with_law(theta))
        result = np.asarray(evaluate(amounts, stand_in), dtype=np.float64)
        warn_no_law(~lawful & ~missing, self.family.no_law_reason)
        return result, missing | ~lawful

    def _distribution_function_family(self) -> DistributionFunctionFamily:
        if not isinstance(self.family, DistributionFunctionFamily):
            raise NotImplementedError(
                "this distributional family has no distribution function; use predict_parameters()"
            )
        return self.family

    def predict_cdf(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray | float,
        *,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> NDArray[np.float64]:
        """Return ``P(Y <= y)`` per row from the fitted natural parameters."""
        require_scalar_response(self.family, "CDF")
        family = self._distribution_function_family()
        return _readonly(*self._on_predicted_laws(X, offsets, y, family.cdf))

    def predict_zero(
        self, X: FrameLike | EagerFrame, *, offsets: Mapping[str, NDArray] | None = None
    ) -> dict[str, NDArray[np.float64]]:
        """Return ``P(Y = 0)`` per row under key ``"zero"``, plus ``"extra"`` and ``"own"`` for zero-inflated families."""
        require_scalar_response(self.family, "chance of a zero")
        family: Any = self._distribution_function_family()
        at = np.zeros(1)
        if not point_masses(family):
            raise NotImplementedError(
                f"{family_label(family)} has no point mass at zero. Use ZIP, ZINB, ZIT, "
                "Hurdle, a count family, TweedieLSS or BetaLSS(zeros=True)."
            )
        chances = getattr(family, "zero_chances", lambda theta: {"zero": family.cdf(at, theta)})
        found: dict[str, NDArray] = {}

        def read(_, theta):
            found.update(chances(theta))
            return found["zero"]

        _, missing = self._on_predicted_laws(X, offsets, 0.0, read)
        if not found:  # No row's law ran: one dummy row names the chances.
            from superglm.links import interior_eta

            links = [state.link for state in self.fit_state.layout.predictors]
            row = [link.inverse(np.full(1, interior_eta(link))) for link in links]
            read(None, np.column_stack(row))
            found = {name: np.full(len(missing), np.nan) for name in found}
        return {name: _readonly(each, missing) for name, each in found.items()}

    def predict_pdf(
        self,
        X: FrameLike | EagerFrame,
        y: NDArray | float,
        *,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> NDArray[np.float64]:
        """Return each row's unit-weight density at ``y``; ``0`` outside the support."""
        from superglm.distributional.row_law import require_row_law, row_density

        require_row_law(self.family, "predict_pdf")
        return _readonly_default_prediction(
            *self._on_predicted_laws(X, offsets, y, partial(row_density, self.family))
        )

    def predict_mean_excess(
        self,
        X: FrameLike | EagerFrame,
        v: NDArray | float,
        *,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> NDArray[np.float64]:
        """Return ``E[Y - v | Y > v]`` per row; ``inf`` where the row's mean is infinite."""
        from superglm.distributional.row_law import require_row_law, row_mean_excess

        require_row_law(self.family, "predict_mean_excess", kind="mean_excess")
        return _readonly_default_prediction(
            *self._on_predicted_laws(X, offsets, v, partial(row_mean_excess, self.family))
        )

    def predict_quantile(
        self,
        X: FrameLike | EagerFrame,
        p: NDArray | float,
        *,
        offsets: Mapping[str, NDArray] | None = None,
    ) -> NDArray[np.float64]:
        """Return the ``p``-quantile per row from the fitted natural parameters."""
        require_scalar_response(self.family, "quantile")
        family = self._distribution_function_family()
        found = self._on_predicted_laws(X, offsets, p, family.quantile)
        if not len(found[0]):  # No row's law ran to validate the quantile levels.
            probabilities(np.ravel(p), np.size(p))
        return _readonly(*found)


def _clone_predictor_templates(predictors: Sequence[Predictor]) -> tuple[Predictor, ...]:
    templates: list[Predictor] = []
    for predictor in predictors:
        if not isinstance(predictor, Predictor):
            raise TypeError("predictors must contain only Predictor values")
        templates.append(
            Predictor(
                predictor.name,
                copy.deepcopy(dict(predictor.features)),
                link=copy.deepcopy(predictor.link),
                intercept=predictor.intercept,
                interactions=tuple(predictor.interactions),
                interaction_specs=copy.deepcopy(dict(predictor.interaction_specs)),
                interaction_order=tuple(predictor.interaction_order),
                offset=getattr(predictor, "offset", None),
            )
        )
    if not templates:
        raise ValueError("predictors must not be empty")
    return tuple(templates)


def _held_by_levels(
    lambdas: Mapping[str, float], compiled: Sequence[CompiledPredictor], names: Sequence[str]
) -> dict[str, float]:
    """Return ``lambdas`` without penalty names for interaction levels absent in this fit.

    When a fold lacks a declared level of a curve-by-level interaction (or lacks its reference
    level, turning the replacement base into the uncurved level), that level has no penalty
    component in ``names``. Only complete component names matching ``names`` suffixes are
    dropped, never any active name in ``names`` or any misspelt key.
    """
    gone: set[str] = set()
    for predictor in compiled:
        terms = predictor.compiled
        for name, spec in terms.interaction_specs.items():
            curve = f"{predictor.name}:{name}["
            ends = {own[own.rindex("]") :] for own in names if own.startswith(curve)}
            for factor in (terms.specs.get(parent) for parent in spec.parent_names):
                absent = [*getattr(factor, "_pinned_levels", ())]
                absent += (getattr(factor, "_base_fallback", None) or ())[1:]
                gone |= {f"{curve}{level}{end}" for level in absent for end in ends}
    return {k: v for k, v in lambdas.items() if k in names or k not in gone}


def _fixed_fit_lambdas(
    layout: StackedLayout,
    supplied: Mapping[str, float] | None,
    selected_lines: tuple[str, ...] = (),
    level_constant_floors: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """The fit's lambda for every penalty component, in layout order.

    Components of ``select=True`` ``sz`` terms (prefixes in ``selected_lines``)
    refuse zero: an unpenalized level with no rows would make the system singular.
    An fs ``null_0`` in ``level_constant_floors`` refuses a zero lambda and warns
    below its floor (``check_fs_level_constants``).
    """
    values: Mapping[str, float] = {} if supplied is None else supplied
    if not isinstance(values, Mapping):
        raise TypeError("lambdas must be a qualified penalty-name mapping")
    unknown = set(reported_lambdas(values)) - set(layout.penalty_names)
    if unknown:
        raise ValueError(f"unknown penalty lambda names: {sorted(unknown)}")

    resolved: dict[str, float] = {}
    missing: list[str] = []
    for component in layout.penalties:
        policy = component.lambda_policy
        if policy is not None and policy.mode == "fixed":
            if policy.value is None:
                raise ValueError(f"fixed policy for {component.name!r} has no value")
            value = policy.value
        elif component.name in values:
            value = values[component.name]
        else:
            missing.append(component.name)
            continue
        if isinstance(value, bool):
            raise ValueError(f"lambda for {component.name!r} must be finite and nonnegative")
        numeric = float(value)
        if not np.isfinite(numeric) or numeric < 0.0:
            raise ValueError(f"lambda for {component.name!r} must be finite and nonnegative")
        resolved[component.name] = numeric
    unpenalized = sorted(
        name for name, value in resolved.items() if value == 0.0 and name.startswith(selected_lines)
    )
    if unpenalized:
        raise ValueError(
            f"select=True penalizes every level's line beside its wiggle, but lambdas fixes "
            f"{unpenalized!r} at zero, which leaves part of every level unpenalized. Use "
            "select=False for unpenalized lines, or pass a positive lambda."
        )
    if missing:
        raise ValueError(
            "fit() does not estimate smoothing parameters; call fit_reml() to estimate them, "
            f"or supply every value in lambdas=; missing penalty lambda names: {sorted(missing)}"
        )
    _refuse_aliased_level_constants(resolved, level_constant_floors or {})
    return resolved


def _refuse_aliased_level_constants(
    lambdas: Mapping[str, float], floors: Mapping[str, float]
) -> None:
    """Refuse each fs ``null_0`` in ``floors`` whose lambda sits below its floor."""
    from superglm.features.factor_smooth import check_fs_level_constants

    for name, floor in floors.items():
        if name in lambdas:
            check_fs_level_constants(name.removesuffix("#null_0"), lambdas[name], floor)


def _level_constant_floors(
    family: DistributionalFamily,
    layout: StackedLayout,
    compiled: Sequence[CompiledPredictor],
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    lambdas: Mapping[str, float] | None,
) -> dict[str, float]:
    """The REML floor of each fixed fs ``null_0`` whose levels' constants alias an intercept.

    ``LAMBDA_FLOOR`` times its predictor's information unit (``_lambda_box``) at the
    family's starting parameters, or at the prior weights for a family without expected
    information. A predictor without an intercept identifies the constants itself.
    """
    from superglm._lambda_box import LAMBDA_FLOOR, information_unit
    from superglm.distributional.family import expected_information_provider
    from superglm.distributional.solver.derivatives import transform_natural_information
    from superglm.distributional.solver.packing import packed_pairs
    from superglm.features.factor_smooth import FactorSmooth

    fixed = {
        component.name
        for component in layout.penalties
        if component.lambda_policy is not None and component.lambda_policy.mode == "fixed"
    } | set(lambdas or ())
    held = {
        f"{predictor.name}:{name}#null_0": predictor.parameter_index
        for predictor in compiled
        if predictor.intercept
        for name, spec in predictor.compiled.interaction_specs.items()
        if isinstance(spec, FactorSmooth) and spec.basis == "fs"
    }
    held = {name: index for name, index in held.items() if name in fixed}
    if not held:
        return {}
    weights = likelihood_plan.weights.values
    size = float(likelihood_plan.weights.likelihood_count)
    provider = expected_information_provider(family, likelihood_plan)
    if provider is None:
        return {name: LAMBDA_FLOOR * information_unit(weights, size) for name in held}
    theta = family.initialize(y, likelihood_plan).theta
    links = [state.link for state in layout.predictors]
    eta = np.column_stack([link.link(theta[:, index]) for index, link in enumerate(links)])
    information = transform_natural_information(
        provider.expected_information_natural(theta, likelihood_plan), eta, links
    )
    diagonal = {
        left: at for at, (left, right) in enumerate(packed_pairs(len(links))) if left == right
    }
    return {
        name: LAMBDA_FLOOR * information_unit(information[:, diagonal[index]], size)
        for name, index in held.items()
    }


def _selected_line_prefixes(compiled: Sequence[CompiledPredictor]) -> tuple[str, ...]:
    """Penalty-name prefixes of every ``select=True`` ``sz`` term, ``"<parameter>:<term>#"``."""
    from superglm.features.factor_smooth import FactorSmooth

    return tuple(
        f"{predictor.name}:{name}#"
        for predictor in compiled
        for name, spec in predictor.compiled.interaction_specs.items()
        if isinstance(spec, FactorSmooth) and spec._selects_lines
    )


def _class_counts(
    family: DistributionalFamily, predictors: Sequence[Predictor], y: NDArray
) -> NDArray | None:
    """Return per-row ``(class, reference)`` counts for every predictor, or ``None`` when unused.

    Evaluates ``family.predictor_counts(y)`` only when the family provides it and at least one
    predictor contains a term that opts in to blank values.
    """
    counts = getattr(family, "predictor_counts", None)
    asked = any(takes_blanks(spec) for each in predictors for spec in each.features.values())
    return counts(y) if asked and counts is not None else None


def _awaited_change_points(
    compiled: Sequence[CompiledPredictor], frame: EagerFrame, weight: NDArray
) -> Placements | None:
    """Where each change point of the compiled terms stands, all waiting, or None without one.

    Refuses those that no fit can place. ``frame`` and ``weight`` are the rows fitted.
    """
    terms = terms_of(compiled)
    points = [point for _, _, spec in terms.values() for point in change_points_of(spec)]
    if not points:
        return None
    for _, column, spec in terms.values():
        if to_find(spec):
            spec._support = support(spec, frame.column_array(column), weight)
    check_combinations(
        {name: spec for name, (_, _, spec) in terms.items()},
        {name: column for name, (_, column, _) in terms.items()},
    )
    return Placements(points)


def _fit_candidate(
    frame: EagerFrame, y: NDArray, *, predictor_templates: Sequence[Predictor], **settings: Any
) -> DistributionalFitState:
    """The fit of ``predictor_templates``, with jumps, kinks and interactions to find in place.

    Places are found at the smoothing of a first fit, with no jump or kink and each interaction
    on its widest stretch, and then typed.
    """
    templates = _clone_predictor_templates(predictor_templates)
    specs = {f"{p.name}:{name}": spec for p in templates for name, spec in p.features.items()}
    for p in templates:
        note_stretches(p.features, p.interaction_specs)
    if not any(map(finds_points, specs.values())):
        return _fit_once(frame, y, predictor_templates=predictor_templates, **settings)
    for spec in specs.values():
        if getattr(spec, "_found", None) is not None:
            spec._found = None
    with quiet_warnings():
        # A vector to start from has the columns of the points, which this fit has not.
        first = _fit_once(frame, y, predictor_templates=templates, **{**settings, "initial": None})
    from superglm.model.change_point_ops import type_places, warn_nothing_fitted

    terms = terms_of(first.compiled_predictors)
    built = {name: spec for name, (*_, spec) in terms.items() if change_points_of(spec)}
    type_places(first.change_points, built, specs)
    if not first.change_points.positions:
        warn_nothing_fitted(built)
    return _fit_once(
        frame, y, predictor_templates=templates, placements=first.change_points, **settings
    )


def _fit_once(
    frame: EagerFrame,
    y: NDArray,
    *,
    family: DistributionalFamily,
    predictor_templates: Sequence[Predictor],
    sample_weight: NDArray | None,
    weight_contract: WeightContract,
    offsets: Mapping[str, NDArray] | None,
    lambdas: Mapping[str, float] | float | None,
    config: DenseSolverConfig | None,
    efs_config: DistributionalEFSConfig | None,
    initial: NDArray | None,
    revision: int,
    retain_rows: bool,
    discrete: bool = False,
    n_bins: int | dict[str, int] = 256,
    chunk_size: ChunkSize | None = None,
    phase_recorder: FitPhaseRecorder | None = None,
    separation: str = "warn",
    truncation: BoundPair = None,
    censored: CensoredRows = None,
    placements: Placements | None = None,
    cluster: Hashable | None = None,
    horizon: int | None = None,
    _input_positions: list[NDArray] | None = None,
) -> DistributionalFitState:
    """One fit; ``placements``, given, are where an earlier one put the change points."""
    if not isinstance(weight_contract, WeightContract):
        raise TypeError("weight_contract must be a WeightContract")
    separation_policy = validate_separation_policy(separation)
    original_n = len(frame)
    original_y = unvalidated_response(
        y, family=family, n_rows=original_n, input_index=getattr(frame.native, "index", None)
    )
    original_offsets = _unvalidated_offset_shapes(offsets, original_n)
    declared_offsets = shape_fit_offsets(predictor_templates, frame) if offsets is None else None
    if response_spec(family).shape and (truncation is not None or censored is not None):
        raise UnsupportedLikelihoodContractError(
            "scalar truncation and censoring bounds do not apply to vector responses"
        )
    original_bounds = unvalidated_bound_arrays(truncation, censored, original_n)
    resolved_weights = resolve_likelihood_weights(
        sample_weight,
        n_observations=original_n,
        contract=weight_contract,
    )
    positions = resolved_weights.input_positions
    retained_frame = as_eager_frame(frame.take_rows(positions))
    retained_y = np.array(original_y[positions], copy=True)
    retained_offsets = (
        sum_offset_sources(declared_offsets, positions)
        if declared_offsets is not None
        else _take_unvalidated_offsets(original_offsets, positions)
    )
    observation = bounded_observation(
        resolve_response_bounds(
            retained_y,
            None if original_bounds is None else tuple(a[positions] for a in original_bounds),
            positions,
        )
    )
    if not observation.is_complete and not getattr(
        getattr(family, "capabilities", None), "censored_response", False
    ):
        raise UnsupportedLikelihoodContractError(
            f"{family_label(family)} does not fit truncated or censored rows. "
            "Every built-in scalar family except BetaLSS, GammaMixtureLSS, PoissonLS, ZIP, ZINB, "
            "ZIT and Hurdle supports these observations; use a compatible family or drop "
            "truncation= and censored= to read every row as complete"
        )
    # Inherited capability must not bypass a custom family's ordinary binder.
    # Bounded rows are always bound eagerly.
    preparation_contract = _likelihood_reuse_contract(family)
    bind = (
        family.bind_chunked_likelihood
        if chunk_size is not None
        and observation.is_complete
        and preparation_contract is not None
        and preparation_contract.derived_prepared_fields
        and isinstance(family, ChunkPreparedLikelihoodFamily)
        else family.bind_likelihood
    )
    likelihood_plan = bind(retained_y, resolved_weights, observation)
    # The family receives retained raw values first; generic float conversion
    # must not hide nullable integers, bools or invalid composition inputs.
    retained_y = validated_response_array(retained_y, family=family, n_rows=len(positions))
    if not isinstance(likelihood_plan, FamilyLikelihoodPlan):
        raise UnsupportedLikelihoodContractError(
            "family.bind_likelihood() must return a FamilyLikelihoodPlan"
        )
    if not isinstance(likelihood_plan.weights, ResolvedLikelihoodWeights):
        raise UnsupportedLikelihoodContractError(
            "family likelihood plans must own resolved likelihood weights"
        )
    if likelihood_plan.weights.root_digest != resolved_weights.root_digest:
        raise UnsupportedLikelihoodContractError(
            "the family likelihood changed the fitted likelihood weights"
        )
    if not observation.is_complete and not isinstance(
        getattr(likelihood_plan, "observation", None), ObservationContract
    ):
        raise UnsupportedLikelihoodContractError(
            f"{family_label(family)} bound truncated or censored rows into a plan with no "
            "observation contract; a bounds-aware plan exposes it as plan.observation, which "
            "the diagnostics, the corrected covariance and the curvature choice read"
        )
    certificate_problem = legacy_identifier_problem(likelihood_plan)
    if certificate_problem is not None:
        raise UnsupportedLikelihoodContractError(certificate_problem)
    bound_rows = plan_observation(likelihood_plan).bounds
    learned = resolved_weights
    if (totals := getattr(likelihood_plan, "row_totals", None)) is not None:
        # Weight geometry (averages, bases and knots) by each row's response total;
        # likelihood weights stay unchanged.
        learned = replace(learned, geometry_values=learned.geometry_values * totals)
    with measure_phase(phase_recorder, "predictor_compilation"):
        templates = _clone_predictor_templates(predictor_templates)
        # The scalar scanner reads each Categorical's level universe, so scan the
        # compiled terms before fitting; compile_predictors reports count mismatches.
        scanned = scanned_response(retained_y, bound_rows, family)
        response_ends, curves_read = None, (None, scanned)
        if len(family.parameters) == len(templates):
            links = resolve_predictor_links(family.parameters, templates)
            response_ends = predictor_response_boundaries(family, links)
            curves_read = response_ends, scanned
            if bound_rows is not None:
                curves_read = curve_scan(family, bound_rows, links, *curves_read)
        separation_boundaries = None if separation_policy == "ignore" else response_ends
        read = [(t.features, t.interaction_specs.values(), t.name) for t in templates]
        mark_dates(retained_frame, read)
        with naming_blanks(retained_frame, read):
            check_numbers(retained_frame, read)
            compiled = compile_predictors(
                retained_frame,
                learned,
                family.parameters,
                templates,
                offsets=retained_offsets,
                model_discrete=discrete,
                n_bins_config=n_bins,
                separation_boundaries=None if separation_boundaries is None else curves_read[0],
                separation_response=curves_read[1],
                separation_counts=_class_counts(family, templates, retained_y),
                claims=level_claims(family, response_ends, retained_y, likelihood_plan)
                if response_ends is not None
                and any(
                    _has_free_lines(s) and s.group not in t.features
                    for t in templates
                    for s in t.interaction_specs.values()
                )
                else {},
                response_ends=curves_read[0],
            )
        warn_no_level(designs_of(compiled))
    if getattr(family, "count_response", False):
        warn_exposure_twice(compiled[0].offset, resolved_weights.values)
    if placements is None:
        placements = _awaited_change_points(compiled, retained_frame, learned.geometry_values)
    separation_findings = []
    if separation_boundaries is not None:
        separation_findings = scan_predictor_separation(
            compiled,
            retained_frame,
            scanned,
            resolved_weights.values,
            boundaries=separation_boundaries,
            classes=class_predictors(family),
        )
        if separation_policy == "error":
            apply_separation_policy(separation_findings, separation_policy, stacklevel=4)
    if bound_rows is not None and separation_policy != "ignore":
        apply_separation_policy(
            scan_censored_separation(
                compiled,
                retained_frame,
                bound_rows,
                resolved_weights.values,
                recession=censored_recession(family, bound_rows, [p.link for p in compiled]),
            ),
            separation_policy,
            stacklevel=4,
            formatter=format_censored_separation_message,
        )
    given_weights, left_out = resolved_weights.values, rows_left_out(compiled)
    if left_out.size:
        # Out for every parameter, as a row of weight 0 is; the scans above read them.
        kept = np.delete(np.arange(len(positions)), left_out)
        compiled = tuple(
            replace(
                p,
                compiled=p.compiled.on_rows(kept),
                offset=p.offset[kept],
            )
            for p in compiled
        )
        resolved_weights = without_rows(resolved_weights, left_out)
        retained_y, scanned = retained_y[kept], scanned[kept]
        curves_read = curves_read[0], curves_read[1][kept]
        retained_frame = as_eager_frame(retained_frame.take_rows(kept))
        likelihood_plan = bind(retained_y, resolved_weights, observation.take(kept))
    if _input_positions is not None:
        _input_positions.append(resolved_weights.input_positions)
    if response_ends is not None:
        # Recorded under every policy, as SuperGLM records them: "ignore"
        # silences the warning, never the prediction rule.
        record_factor_smooth_levels(
            compiled,
            retained_y if scanned.ndim == 1 else scanned,
            resolved_weights.values,
            boundaries=response_ends,
            policy=separation_policy,
            stacklevel=4,
        )
    with measure_phase(phase_recorder, "layout_penalty_assembly"):
        plain = build_stacked_layout(compiled)
        searches = efs_config is not None
        weights = resolved_weights.values
        layout = with_held(plain, family, weights, scales=True) if searches else plain
    clusters = None
    if cluster is not None:
        # Imported here: a saved model is read and scored without the scalar model's code.
        from superglm.distributional.cluster_fit import (
            Searched,
            publish_shared_noise,
            refuse_unsupported,
            search_shared_noise,
        )
        from superglm.model.cluster_ops import read_clusters

        clusters = read_clusters(retained_frame, weights, cluster, horizon)
        assert clusters is not None
        refuse_unsupported(family, likelihood_plan, layout, compiled, templates, clusters)
        searched = Searched()
    if isinstance(lambdas, int | float):  # Apply one scalar smoothing strength to every penalty.
        lambdas = dict.fromkeys(layout.penalty_names, float(lambdas))
    elif isinstance(lambdas, Mapping):
        lambdas = _held_by_levels(lambdas, compiled, layout.penalty_names)
    floors = _level_constant_floors(
        family,
        layout,
        compiled,
        retained_y,
        likelihood_plan,
        lambdas if efs_config is None else None,
    )
    if efs_config is None:
        with measure_phase(phase_recorder, "layout_penalty_assembly"):
            ordered_lambdas = _fixed_fit_lambdas(
                layout, lambdas, _selected_line_prefixes(compiled), floors
            )
            penalty = layout.penalty_matrix(ordered_lambdas)
        result = fit_dense_fixed_lambda(
            family,
            layout,
            retained_y,
            likelihood_plan,
            penalty,
            initial=initial,
            config=config,
            chunk_size=chunk_size,
            phase_recorder=phase_recorder,
        )
        smoothing = None
    else:
        _refuse_aliased_level_constants(
            {
                component.name: float(cast(float, component.lambda_policy.value))
                for component in layout.penalties
                if component.name in floors and component.lambda_policy is not None
            },
            floors,
        )
        smoothing = fit_distributional_efs(
            family,
            layout,
            retained_y,
            likelihood_plan,
            lambdas=lambdas,
            solver_config=config,
            efs_config=efs_config,
            initial=initial,
            chunk_size=chunk_size,
            phase_recorder=phase_recorder,
        )
        if clusters is not None:
            rows = family, layout, compiled, retained_y, likelihood_plan, clusters
            smoothing, searched = search_shared_noise(
                *rows, smoothing, config=config or DenseSolverConfig(), chunk_size=chunk_size
            )
        layout = left_by(layout, smoothing)
        ordered_lambdas = dict(smoothing.lambdas)
        result = smoothing.terminal_fit
    # Without held columns (plain fit() or a search with none), check for parameters at a limit or
    # a scale floor and refit so dropped directions leave the curvature and published covariance.
    # Never refit an unconverged fit, which could stop with converged=True after the extra steps.
    if not layout.held:
        layout = slopes_left(family, layout, result, retained_y, likelihood_plan)
    if layout.informed is not None and not layout.held and result.converged:
        history = result.history
        result = fit_dense_fixed_lambda(
            family,
            layout,
            retained_y,
            likelihood_plan,
            result.penalty,
            initial=result.coefficients,
            config=config,
            chunk_size=chunk_size,
            phase_recorder=phase_recorder,
            coefficient_face=result.coefficient_face,
        )
        history += result.history
        result = replace(result, iterations=len(history), history=history)
        if smoothing is not None:
            fits = list(smoothing.coefficient_fits)
            fits[smoothing.terminal_fit_index] = result
            smoothing = replace(smoothing, coefficient_fits=tuple(fits))
    shape_fit = None
    before_rules = None
    rule_free = result
    shape = shape_rows(layout, compiled)
    if shape is not None:
        # Smoothing was chosen without the rules; refit the coefficients under them.
        result, shape_fit = refit_with_shape_rules(
            family,
            layout,
            retained_y,
            likelihood_plan,
            result.penalty,
            result,
            shape,
            lambdas=ordered_lambdas,
            config=config,
            chunk_size=chunk_size,
            phase_recorder=phase_recorder,
        )
    if placements is not None:
        from superglm.distributional.solver import change_points

        if not placements.reports:
            result, shape_fit, _ = change_points.search(
                placements,
                layout,
                compiled,
                ordered_lambdas,
                rule_free,
                change_points.Ended(result, shape_fit),
                smoothed=smoothing is not None,
                frame=retained_frame,
                data=(family, retained_y, likelihood_plan),
                config=config,
                chunk_size=chunk_size,
                phase_recorder=phase_recorder,
            )
        if shape_fit is not None:
            shape_fit = change_points.as_read(shape_fit, placements, compiled)
    if result is not rule_free and isinstance(result.coefficient_face, ShapeFace):
        # The rows that bind are estimated, so the fit reports the covariance it had
        # before the rules, not the one conditional on those rows.
        before_rules = rule_free
    shared = None
    if clusters is not None:
        with measure_phase(phase_recorder, "inference_edf"):
            shared = publish_shared_noise(
                family,
                layout,
                compiled,
                retained_y,
                likelihood_plan,
                clusters,
                result,
                ordered_lambdas,
                column=cluster,
                horizon=horizon,
                searched=searched,
            )
    with measure_phase(phase_recorder, "inference_edf"):
        candidate = prepare_distributional_fit_state(
            family,
            templates,
            compiled,
            layout,
            ordered_lambdas,
            result,
            smoothing,
            retained_y,
            likelihood_plan,
            revision=revision,
            retain_rows=retain_rows,
            requested_discrete=discrete,
            requested_n_bins=n_bins,
            requested_chunk_size=chunk_size,
            shape_fit=shape_fit,
            rule_free=before_rules,
            change_points=placements,
            shared_noise=shared,
        )
    if (
        bound_rows is None
        and np.ndim(retained_y) == 1
        and isinstance(family, DefaultPredictionFamily)
    ):
        record_claims(
            designs_of(compiled)[:1],  # Observed/expected totals apply to the first parameter only.
            retained_frame,
            retained_y,
            resolved_weights.values,
            lambda: family.default_prediction(cast(NDArray, result.theta)),
        )
    disclose_predictor_separation(
        separation_findings,
        compiled,
        given_weights,
        classes=isinstance(family, ClassFamily),
        note=getattr(family, "separation_note", ""),
    )
    read = None
    if separation_boundaries is not None and curves_read[0] is not None:
        read = retained_frame, curves_read[1], resolved_weights.values, curves_read[0]
    disclose_driven_curves(compiled, layout, result.coefficients, read)
    curves = [
        (f"{predictor.name}:{term}", spec)
        for predictor in compiled
        for term, spec in predictor.compiled.interaction_specs.items()
    ]
    amounts = not isinstance(family, ResponseBoundaryFamily)
    disclose_levels_without_curves(curves, separation_policy, amounts=amounts)
    disclose_factors_of_groups(curves)
    return candidate


def fit_dense_distributional(
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    family: DistributionalFamily,
    predictors: Sequence[Predictor],
    weight_contract: WeightContract,
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    lambdas: Mapping[str, float] | float | None = None,
    config: DenseSolverConfig | None = None,
    efs_config: DistributionalEFSConfig | None = None,
    initial: NDArray | None = None,
    retain_rows: bool = True,
    discrete: bool = False,
    n_bins: int | dict[str, int] = 256,
    chunk_size: ChunkSize | None = None,
    phase_recorder: FitPhaseRecorder | None = None,
    separation: str = "warn",
    revision: int = 1,
    truncation: BoundPair = None,
    censored: CensoredRows = None,
    cluster: Hashable | None = None,
    horizon: int | None = None,
    _input_positions: list[NDArray] | None = None,
) -> DenseDistributionalModel:
    """Compile every terminal artifact privately, then publish one fitted revision.

    ``revision`` numbers the published fitted state; a facade that refits in
    place passes its next revision so successive fits stay distinguishable.
    ``_input_positions``, when given, receives the input positions of the
    retained rows. ``cluster`` names the column of ``X`` identifying rows that
    share noise, and ``horizon`` gives how many consecutive sorted labels each
    response covers.
    """
    if not isinstance(family, DistributionalFamily):
        raise TypeError("family must implement DistributionalFamily")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise ValueError("revision must be a positive integer")
    if not isinstance(retain_rows, bool):
        raise TypeError("retain_rows must be bool")
    if not isinstance(discrete, bool):
        raise TypeError("discrete must be bool")
    with measure_phase(phase_recorder, "fit_total"):
        with measure_phase(phase_recorder, "frame_normalization"):
            frame = as_eager_frame(X)
        candidate = _fit_candidate(
            frame,
            y,
            family=family,
            predictor_templates=tuple(predictors),
            sample_weight=sample_weight,
            weight_contract=weight_contract,
            offsets=offsets,
            lambdas=lambdas,
            config=config,
            efs_config=efs_config,
            initial=initial,
            revision=revision,
            retain_rows=retain_rows,
            discrete=discrete,
            n_bins=n_bins,
            chunk_size=chunk_size,
            phase_recorder=phase_recorder,
            separation=separation,
            truncation=truncation,
            censored=censored,
            cluster=cluster,
            horizon=horizon,
            _input_positions=_input_positions,
        )
        return DenseDistributionalModel(family=family, _fit_state=candidate)


def refit_dense_distributional(
    model: DenseDistributionalModel,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    lambdas: Mapping[str, float] | None = None,
    config: DenseSolverConfig | None = None,
    efs_config: DistributionalEFSConfig | None = None,
    initial: NDArray | None = None,
    retain_rows: bool | None = None,
    phase_recorder: FitPhaseRecorder | None = None,
    separation: str = "warn",
    truncation: BoundPair = None,
    censored: CensoredRows = None,
) -> DenseDistributionalModel:
    """Replace a fitted revision only after its complete candidate validates.

    Bounds describe the rows being fitted, so a refit takes the caller's
    ``truncation`` and ``censored`` as ``fit`` does; none are carried over.
    """
    if not isinstance(model, DenseDistributionalModel):
        raise TypeError("model must be a DenseDistributionalModel")
    with measure_phase(phase_recorder, "fit_total"):
        with measure_phase(phase_recorder, "frame_normalization"):
            frame = as_eager_frame(X)
        previous, shared = model.fit_state, model.fit_state.shared_noise
        resolved_lambdas = model.lambdas if lambdas is None else lambdas
        resolved_config = previous.requested_solver_config if config is None else config
        resolved_efs = efs_config
        if resolved_efs is None and model.smoothing is not None:
            resolved_efs = model.smoothing.config
        resolved_retain_rows = (
            previous.retained_rows is not None if retain_rows is None else retain_rows
        )
        candidate = _fit_candidate(
            frame,
            y,
            family=model.family,
            predictor_templates=previous.predictor_templates,
            # A refit re-states the published model's contract rather than
            # re-defaulting: what the weights mean was settled at the first fit.
            weight_contract=previous.weight_contract,
            sample_weight=sample_weight,
            offsets=offsets,
            lambdas=resolved_lambdas,
            config=resolved_config,
            efs_config=resolved_efs,
            initial=initial,
            revision=previous.revision + 1,
            retain_rows=resolved_retain_rows,
            discrete=previous.requested_discrete,
            n_bins=(
                previous.requested_n_bins
                if isinstance(previous.requested_n_bins, int)
                else dict(previous.requested_n_bins)
            ),
            chunk_size=previous.requested_chunk_size,
            phase_recorder=phase_recorder,
            # The fit state records no separation policy, so a refit takes
            # the caller's argument rather than re-stating a stored one.
            separation=separation,
            truncation=truncation,
            censored=censored,
            cluster=None if shared is None else shared.column,
            horizon=None if shared is None else shared.horizon,
        )
        model._publish(candidate)
        return model


__all__ = [
    "DenseDistributionalModel",
    "fit_dense_distributional",
    "refit_dense_distributional",
]
