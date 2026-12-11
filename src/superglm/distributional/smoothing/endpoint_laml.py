"""Penalty determinant primitives for distributional infinity-face LAML."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.family import (
    DistributionalFamily,
    FamilyLikelihoodPlan,
)
from superglm.distributional.layout import StackedLayout
from superglm.distributional.results.endpoint_evidence import (
    ANALYTIC_DIRECTION_AUTHORITY,
    DIRECTION_AUTHORITIES,
    FINITE_DIFFERENCE_DIRECTION_AUTHORITY,
    EndpointDirectionDecision,
    EndpointDirectionEvidence,
)
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.solver import DenseSolverResult
from superglm.distributional.smoothing.endpoint_direction import (
    analytic_curvature_direction,
    finite_difference_curvature_direction,
)
from superglm.distributional.smoothing.penalty_face import PenaltyFace
from superglm.distributional.smoothing.penalty_geometry import (
    EndpointLaplaceError,
    _admit_penalty_logdet,
    _finite_penalty_evaluation_from_components,
    _PenaltyEvaluationMemo,
)
from superglm.distributional.smoothing.penalty_geometry import (
    _projected_penalty_group_indices as _projected_penalty_group_indices,
)
from superglm.reml.penalty_algebra import _PenaltyLogdetEvaluation, penalty_component_dense_matrix
from superglm.solvers._structured.arrow import (
    Arrow,
    ArrowBasis,
    Matrix,
    kept,
    levels_of,
    same_matrix,
)


@dataclass(frozen=True)
class EndpointLaplaceDerivative:
    """Analytic one-sided derivative of negative LAML at τ = 1/λ = 0+."""

    authority_identifier: str
    decision: EndpointDirectionDecision
    derivative: float
    profile_score_term: float
    curvature_schur_term: float
    curvature_drift_term: float
    numerical_error: float
    lower_bound: float
    upper_bound: float

    def __post_init__(self) -> None:
        if self.authority_identifier not in DIRECTION_AUTHORITIES:
            raise ValueError("unknown endpoint derivative authority")
        if self.decision not in {"endpoint", "finite", "unresolved"}:
            raise ValueError("invalid endpoint derivative decision")
        for name in (
            "derivative",
            "profile_score_term",
            "curvature_schur_term",
            "curvature_drift_term",
            "numerical_error",
            "lower_bound",
            "upper_bound",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite real scalar")
            object.__setattr__(self, name, float(value))
        if self.numerical_error < 0.0:
            raise ValueError("endpoint derivative error must be nonnegative")
        if self.lower_bound != self.derivative - self.numerical_error:
            raise ValueError("endpoint derivative lower bound is inconsistent")
        if self.upper_bound != self.derivative + self.numerical_error:
            raise ValueError("endpoint derivative upper bound is inconsistent")
        expected: EndpointDirectionDecision
        if self.lower_bound > 0.0:
            expected = "endpoint"
        elif self.upper_bound < 0.0:
            expected = "finite"
        else:
            expected = "unresolved"
        if self.decision != expected:
            raise ValueError("endpoint derivative decision is inconsistent with its bounds")


def resolve_endpoint_direction(
    endpoint_objective: float,
    *,
    analytic: EndpointLaplaceDerivative,
) -> EndpointDirectionEvidence:
    """Publish analytic endpoint evidence for one fitted exact face."""
    if isinstance(endpoint_objective, bool) or not isinstance(endpoint_objective, Real):
        raise TypeError("endpoint_objective must be a finite real scalar")
    endpoint = float(endpoint_objective)
    if not np.isfinite(endpoint):
        raise ValueError("endpoint_objective must be finite")
    if not isinstance(analytic, EndpointLaplaceDerivative):
        raise TypeError("analytic must be EndpointLaplaceDerivative")
    return EndpointDirectionEvidence(
        authority_identifier=analytic.authority_identifier,
        decision=analytic.decision,
        endpoint_objective=endpoint,
        analytic_derivative=analytic.derivative,
        profile_score_term=analytic.profile_score_term,
        curvature_schur_term=analytic.curvature_schur_term,
        curvature_drift_term=analytic.curvature_drift_term,
        numerical_error=analytic.numerical_error,
        lower_bound=analytic.lower_bound,
        upper_bound=analytic.upper_bound,
    )


@dataclass(frozen=True)
class ProjectedPenaltyLogDet:
    """Rank and log pseudo-determinant of retained projected penalties."""

    component_names: tuple[str, ...]
    rank: int
    log_pdet: float

    def __post_init__(self) -> None:
        if isinstance(self.component_names, (str, bytes)):
            raise TypeError("component_names must be a sequence of names")
        component_names = tuple(self.component_names)
        if any(not isinstance(name, str) or not name for name in component_names):
            raise ValueError("component_names must contain nonempty strings")
        if len(set(component_names)) != len(component_names):
            raise ValueError("component_names must be unique")
        if isinstance(self.rank, bool) or not isinstance(self.rank, Integral):
            raise TypeError("rank must be a nonnegative integer")
        rank = int(self.rank)
        if rank < 0 or (rank > 0 and not component_names):
            raise ValueError("rank must be compatible with retained components")
        if isinstance(self.log_pdet, bool) or not isinstance(self.log_pdet, Real):
            raise TypeError("log_pdet must be a finite real value")
        log_pdet = float(self.log_pdet)
        if not np.isfinite(log_pdet) or (rank == 0 and log_pdet != 0.0):
            raise ValueError("log_pdet must be finite and zero when rank is zero")
        object.__setattr__(self, "component_names", component_names)
        object.__setattr__(self, "rank", rank)
        object.__setattr__(self, "log_pdet", log_pdet)


@dataclass(frozen=True)
class EndpointLaplaceEvaluation:
    """Exact negative-LAML terms on one already-fitted penalty face."""

    objective: float
    face_component_names: tuple[str, ...]
    finite_component_names: tuple[str, ...]
    reduced_width: int
    hessian_rank: int
    penalty_rank: int
    hessian_log_pdet: float
    penalty_log_pdet: float

    def __post_init__(self) -> None:
        names: dict[str, tuple[str, ...]] = {}
        for field_name in ("face_component_names", "finite_component_names"):
            value = getattr(self, field_name)
            if isinstance(value, (str, bytes)):
                raise TypeError(f"{field_name} must be a sequence of names")
            normalized = tuple(value)
            if any(not isinstance(name, str) or not name for name in normalized):
                raise ValueError(f"{field_name} must contain nonempty strings")
            if len(set(normalized)) != len(normalized):
                raise ValueError(f"{field_name} must contain unique names")
            names[field_name] = normalized
        if set(names["face_component_names"]).intersection(names["finite_component_names"]):
            raise ValueError("face and finite component names must be disjoint")

        integers: dict[str, int] = {}
        for field_name in ("reduced_width", "hessian_rank", "penalty_rank"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{field_name} must be a nonnegative integer")
            normalized = int(value)
            if normalized < 0:
                raise ValueError(f"{field_name} must be nonnegative")
            integers[field_name] = normalized
        for rank_name in ("hessian_rank", "penalty_rank"):
            if integers[rank_name] > integers["reduced_width"]:
                raise ValueError(f"{rank_name} cannot exceed reduced_width")

        numerics: dict[str, float] = {}
        for field_name in ("objective", "hessian_log_pdet", "penalty_log_pdet"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field_name} must be a finite real value")
            normalized = float(value)
            if not np.isfinite(normalized):
                raise ValueError(f"{field_name} must be finite")
            numerics[field_name] = normalized
        for rank_name, log_name in (
            ("hessian_rank", "hessian_log_pdet"),
            ("penalty_rank", "penalty_log_pdet"),
        ):
            if integers[rank_name] == 0 and numerics[log_name] != 0.0:
                raise ValueError(f"{log_name} must be zero when {rank_name} is zero")

        for field_name, value in names.items():
            object.__setattr__(self, field_name, value)
        for field_name, value in integers.items():
            object.__setattr__(self, field_name, value)
        for field_name, value in numerics.items():
            object.__setattr__(self, field_name, value)


def _validated_complete_lambdas(
    layout: StackedLayout,
    lambdas: Mapping[str, float],
) -> dict[str, float]:
    if not isinstance(lambdas, Mapping):
        raise TypeError("lambdas must be a mapping")
    expected = set(layout.penalty_names)
    supplied = set(lambdas)
    unknown = supplied - expected
    missing = expected - supplied
    if unknown:
        raise ValueError(f"unknown penalty lambda names: {sorted(unknown)}")
    if missing:
        raise ValueError(f"missing penalty lambda names: {sorted(missing)}")

    resolved: dict[str, float] = {}
    for name in layout.penalty_names:
        value = lambdas[name]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"lambda for {name!r} must be a finite nonnegative real")
        numeric = float(value)
        if not np.isfinite(numeric) or numeric < 0.0:
            raise ValueError(f"lambda for {name!r} must be finite and nonnegative")
        resolved[name] = numeric
    return resolved


def _projected_finite_penalty_evaluation(
    *, layout: StackedLayout, lambdas: Mapping[str, float], face: PenaltyFace
) -> _PenaltyLogdetEvaluation:
    """Project frozen component roots, retaining their arithmetic evidence.

    The face basis is validated independently. A finite component is selected
    as a PSD representative before the projection F_i Q. Forming Q' P_i Q
    and selecting its rank again would change the represented penalty.
    """
    face.validate_layout(layout)
    resolved = _validated_complete_lambdas(layout, lambdas)
    return _finite_penalty_evaluation_from_components(
        components=layout.penalties, resolved=resolved, face=face
    )


def _spectral_norm(matrix: NDArray) -> float:
    values = np.asarray(matrix, dtype=np.float64)
    if values.size == 0:
        return 0.0
    return float(np.linalg.norm(values, ord=2))


def _whitened_range(
    penalty: NDArray[np.float64], base: NDArray[np.float64], selected_rank: int, width: int
) -> NDArray[np.float64]:
    """A basis R, within ``base``'s span, of the range of this rank there, with RᵀSR = I."""
    projected = base.T @ penalty @ base
    projected = 0.5 * (projected + projected.T)
    try:
        values, vectors = np.linalg.eigh(projected)
    except np.linalg.LinAlgError as exc:
        raise EndpointLaplaceError("endpoint penalty range could not be decomposed") from exc
    if selected_rank < 1 or selected_rank > len(values):
        raise EndpointLaplaceError("endpoint penalty has an inconsistent constrained rank")
    first = len(values) - selected_rank
    scale = float(np.max(np.abs(values), initial=0.0))
    resolution = 64.0 * max(len(values), 1) * np.finfo(np.float64).eps * scale
    if (
        scale == 0.0
        or float(np.max(np.abs(values[:first]), initial=0.0)) > resolution
        or float(values[first]) <= 8.0 * resolution
    ):
        raise EndpointLaplaceError("endpoint penalty range is not numerically resolved")
    selected = base @ vectors[:, first:]
    basis = selected * (1.0 / np.sqrt(values[first:]))[None, :]
    identity_error = _spectral_norm(basis.T @ penalty @ basis - np.eye(selected_rank))
    identity_bound = 512.0 * max(width, 1) * np.finfo(np.float64).eps
    if identity_error > identity_bound:
        raise EndpointLaplaceError("endpoint penalty whitening failed its residual check")
    return basis


def _selected_whitened_basis(
    layout: StackedLayout,
    *,
    component_name: str,
    finite_face: PenaltyFace | None,
    endpoint_face: PenaltyFace,
    retained: Matrix | None = None,
) -> Matrix:
    """Return a selected-range basis R with RᵀSⱼR = I, as the face's null basis ``retained`` is kept."""

    previous_names = () if finite_face is None else finite_face.component_names
    expected_names = tuple(
        name for name in layout.penalty_names if name in {*previous_names, component_name}
    )
    if endpoint_face.component_names != expected_names or component_name in previous_names:
        raise EndpointLaplaceError("endpoint face does not add exactly the selected component")
    components = {component.name: component for component in layout.penalties}
    component = components.get(component_name)
    if component is None:
        raise EndpointLaplaceError("endpoint component is absent from the fitted layout")
    selected_rank = endpoint_face.constraint_rank - (
        0 if finite_face is None else finite_face.constraint_rank
    )
    width = layout.n_coefficients
    if isinstance(retained, ArrowBasis) and component.group_sl == retained.levels:
        return replace(retained, border=retained.border[:, :0], whole=True)
    local = np.asarray(penalty_component_dense_matrix(component), dtype=np.float64)
    if isinstance(retained, ArrowBasis):
        # No other component shares its coefficients, so its range is its own block's.
        columns = np.zeros((width, selected_rank))
        columns[component.group_sl] = _whitened_range(
            local, np.eye(len(local)), selected_rank, width
        )
        return replace(retained, border=columns[retained.small_indices], whole=False)
    full = np.zeros((width, width), dtype=np.float64)
    full[component.group_sl, component.group_sl] = local
    base = np.eye(width) if finite_face is None else finite_face.null_basis
    return _whitened_range(full, base, selected_rank, width)


# The columns of a Schur complement over an arrow's levels formed at a time.
_SCHUR_COLUMNS = 256


def _profiled_curvature(
    curvature: Matrix, retained: Matrix, selected: Matrix, retained_inverse: Matrix
) -> tuple[NDArray[np.float64], float, float]:
    """``N'HR`` and, of the Schur complement ``R'HR - R'HN G N'HR``, its trace and its size.

    The size is the sum of its entries' magnitudes. Over an arrow's levels it is formed a few
    columns at a time.
    """
    if isinstance(curvature, Arrow):
        cross = retained.cross(curvature, selected)
        moved = retained_inverse @ cross
        own, profiled = selected.congruence(curvature), -cross.T
        trace = size = 0.0
        for start in range(0, selected.shape[1], _SCHUR_COLUMNS):
            columns = slice(start, start + _SCHUR_COLUMNS)
            part = profiled @ moved[:, columns]
            if isinstance(own, Arrow):
                part[columns] += np.diag(own.d[columns])
            else:
                part += own[:, columns]
            trace += float(np.trace(part[columns]))
            size += float(np.sum(np.abs(part)))
        return cross, trace, size
    cross = retained.T @ curvature @ selected
    selected_curvature = selected.T @ curvature @ selected
    schur = selected_curvature - cross.T @ retained_inverse @ cross
    return cross, float(np.trace(schur)), float(np.sum(np.abs(schur), dtype=np.float64))


def _predictor_direction(
    layout: StackedLayout,
    coefficient_direction: NDArray[np.float64],
) -> NDArray[np.float64]:
    values = np.asarray(coefficient_direction, dtype=np.float64)
    if values.shape != (layout.n_coefficients,) or not np.all(np.isfinite(values)):
        raise EndpointLaplaceError("endpoint coefficient direction is invalid")
    n_observations = layout.predictors[0].design.n
    result = np.empty((n_observations, len(layout.predictors)), dtype=np.float64)
    for state in layout.predictors:
        local = values[state.coefficient_slice]
        intercept = int(state.intercept_index is not None)
        channel = np.full(
            n_observations,
            local[0] if intercept else 0.0,
            dtype=np.float64,
        )
        if state.design.p:
            channel += state.design.matvec(local[intercept:])
        result[:, state.parameter_index] = channel
    if not np.all(np.isfinite(result)):
        raise EndpointLaplaceError("endpoint predictor direction is not finite")
    return result


@dataclass(frozen=True)
class _EndpointDrift:
    """Along one predictor direction, each row's part of the log-determinant's change.

    ``certificate`` bounds each part's error (None: zero on every row).
    """

    authority_identifier: str
    rows: NDArray[np.float64]
    certificate: NDArray[np.float64] | None


@dataclass(frozen=True)
class _AxisRows:
    """A face fit's rows, differentiated by the family along every predictor.

    With ``G_i = X_i Q X_i'`` row ``i``'s leverage block, ``Q`` the fit's inverse penalised
    curvature, ``D1_q`` the derivative of the packed row curvature along predictor ``q``, known
    to within ``C1_q``, and ``w`` two on an off-diagonal packed channel: ``leverage[i, q]`` is
    ``<D1_q[i], G_i>_w`` and ``certificate[i, q]`` is ``<C1_q[i], |G_i|>_w`` (None: zero on
    every row).
    """

    leverage: NDArray[np.float64]
    certificate: NDArray[np.float64] | None

    def along(self, eta_direction: NDArray[np.float64]) -> _EndpointDrift:
        """The rows' derivatives along the predictors, combined."""
        certificate = self.certificate
        return _EndpointDrift(
            ANALYTIC_DIRECTION_AUTHORITY,
            eta_direction * self.leverage,
            None if certificate is None else np.abs(eta_direction) * certificate,
        )


@dataclass(frozen=True)
class _DirectionRows:
    """A face fit's rows, for a family without its own derivative along every predictor.

    ``weighted_blocks`` holds each row's ``G_i w`` (:class:`_AxisRows`).
    """

    family: DistributionalFamily
    y: NDArray
    eta: NDArray[np.float64]
    links: tuple
    likelihood_plan: FamilyLikelihoodPlan
    weighted_blocks: NDArray[np.float64]

    def along(self, eta_direction: NDArray[np.float64]) -> _EndpointDrift:
        """The rows' derivative along the direction, the family's own or differenced."""
        arguments = (
            self.family,
            self.y,
            self.eta,
            eta_direction,
            self.links,
            self.likelihood_plan,
        )
        try:
            analytic = analytic_curvature_direction(*arguments)
            if analytic is not None:
                authority, (values, certificate) = ANALYTIC_DIRECTION_AUTHORITY, analytic
            else:
                numeric = finite_difference_curvature_direction(*arguments)
                authority = FINITE_DIFFERENCE_DIRECTION_AUTHORITY
                values, certificate = numeric.values, numeric.certificate
        except (TypeError, ValueError, FloatingPointError, OverflowError) as exc:
            raise EndpointLaplaceError(
                "family could not evaluate the endpoint curvature direction"
            ) from exc
        blocks = self.weighted_blocks
        if values.shape != blocks.shape or (
            certificate is not None
            and (certificate.shape != blocks.shape or np.any(certificate < 0.0))
        ):
            raise EndpointLaplaceError("family returned an invalid endpoint curvature direction")
        return _EndpointDrift(
            authority,
            blocks * values,
            None if certificate is None else np.abs(blocks) * certificate,
        )


#: What every endpoint derivative at one face fit reads of its rows (``derivatives._endpoint_rows``).
#: Neither kind reads the component, so one serves every component of the face.
_EndpointRows = _AxisRows | _DirectionRows


def evaluate_endpoint_laplace_derivative(
    layout: StackedLayout,
    *,
    lambdas: Mapping[str, float],
    component_name: str,
    finite_face: PenaltyFace | None,
    endpoint_face: PenaltyFace,
    endpoint_fit: DenseSolverResult,
    rows: Callable[[], _EndpointRows],
) -> EndpointLaplaceDerivative:
    """Evaluate the analytic local negative-LAML derivative at one exact face.

    ``rows()`` is the pass over ``endpoint_fit``'s rows, asked for once the fit and the
    component have passed every other test; nothing else here reads a row.
    """

    eta = endpoint_fit.eta
    if eta is None:
        raise EndpointLaplaceError("endpoint derivative requires retained predictor rows")
    if endpoint_fit.coefficient_face is not endpoint_face:
        raise EndpointLaplaceError("endpoint derivative requires the fitted endpoint face")
    endpoint_face.validate_layout(layout)
    if finite_face is not None:
        finite_face.validate_layout(layout)
    if (
        endpoint_fit.terminal_curvature.actual_source != "observed"
        or endpoint_fit.terminal_curvature.fallback_count != 0
    ):
        raise EndpointLaplaceError("endpoint derivative requires unfallbacked observed curvature")
    _validated_complete_lambdas(layout, lambdas)
    curvature = endpoint_fit.terminal_penalized_curvature
    retained_basis = (
        kept(endpoint_face, "null_basis")
        if isinstance(curvature, Arrow)
        else endpoint_face.null_basis
    )
    selected_basis = _selected_whitened_basis(
        layout,
        component_name=component_name,
        finite_face=finite_face,
        endpoint_face=endpoint_face,
        retained=retained_basis,
    )
    retained_width = endpoint_face.reduced_width
    selected_rank = selected_basis.shape[1]
    retained_rank = endpoint_fit.terminal_reduced_rank
    if retained_rank is None or retained_rank.rank != retained_width:
        raise EndpointLaplaceError("endpoint derivative requires full retained curvature rank")
    if not isinstance(curvature, Arrow):  # an arrow's face is of blocks that are their own
        penalty_cross = np.asarray(endpoint_fit.penalty, dtype=np.float64) @ selected_basis
        penalty_cross_scale = _spectral_norm(endpoint_fit.penalty) * _spectral_norm(selected_basis)
        penalty_cross_bound = (
            512.0
            * max(layout.n_coefficients, 1)
            * np.finfo(np.float64).eps
            * max(penalty_cross_scale, np.finfo(np.float64).tiny)
        )
        if _spectral_norm(penalty_cross) > penalty_cross_bound:
            raise EndpointLaplaceError(
                "endpoint derivative currently requires an isolated penalty component"
            )

    retained_inverse = retained_rank.pseudo_inverse()
    cross_curvature, curvature_schur_term, schur_size = _profiled_curvature(
        curvature, retained_basis, selected_basis, retained_inverse
    )
    selected_score = selected_basis.T @ endpoint_fit.terminal_score
    profiled_cross = retained_inverse @ (cross_curvature @ selected_score)
    coefficient_direction = selected_basis @ selected_score - retained_basis @ profiled_cross
    eta_direction = _predictor_direction(layout, coefficient_direction)
    # tr(R^-1 B' (sum_i X_i' D_i X_i) B) = sum_i <D_i, G_i>_w, D_i the change of row i's
    # curvature along the coefficient direction.
    drift = rows().along(eta_direction)
    curvature_drift_term = float(np.sum(drift.rows, dtype=np.float64))
    # Half the drift term's error: each row's is contracted before the rows are summed, so
    # rows of mixed sign cancel none of it.
    certificate_error = (
        0.0
        if drift.certificate is None
        else 0.5 * float(np.sum(drift.certificate, dtype=np.float64))
    )
    if not np.isfinite(curvature_drift_term) or not np.isfinite(certificate_error):
        raise EndpointLaplaceError("family returned an invalid endpoint curvature direction")

    profile_score_term = -float(selected_score @ selected_score)
    derivative = 0.5 * (profile_score_term + curvature_schur_term + curvature_drift_term)
    magnitude = max(
        abs(profile_score_term) + abs(curvature_schur_term) + abs(curvature_drift_term),
        schur_size,
    )
    operations = max(eta.shape[0], layout.n_coefficients, selected_rank, 1)
    error_scale = 65536.0 * operations * np.finfo(np.float64).eps * magnitude
    if magnitude == 0.0:
        numerical_error = certificate_error
    elif error_scale < np.finfo(np.float64).tiny:
        # ``tiny`` only identifies underflow; the fallback retains derivative units.
        numerical_error = magnitude + certificate_error
    else:
        numerical_error = float(np.nextafter(error_scale + certificate_error, np.inf))
    lower = derivative - numerical_error
    upper = derivative + numerical_error
    decision: EndpointDirectionDecision
    if lower > 0.0:
        decision = "endpoint"
    elif upper < 0.0:
        decision = "finite"
    else:
        decision = "unresolved"
    return EndpointLaplaceDerivative(
        authority_identifier=drift.authority_identifier,
        decision=decision,
        derivative=derivative,
        profile_score_term=profile_score_term,
        curvature_schur_term=curvature_schur_term,
        curvature_drift_term=curvature_drift_term,
        numerical_error=numerical_error,
        lower_bound=lower,
        upper_bound=upper,
    )


def evaluate_endpoint_laplace(
    result: DenseSolverResult,
    *,
    layout: StackedLayout,
    lambdas: Mapping[str, float],
    face: PenaltyFace,
    penalty_memo: _PenaltyEvaluationMemo | None = None,
    objective_tolerance: float = DistributionalEFSConfig.objective_tolerance,
) -> EndpointLaplaceEvaluation:
    """Evaluate negative LAML on an exact, already-fitted coefficient face."""
    if not isinstance(result, DenseSolverResult):
        raise TypeError("result must be a DenseSolverResult")
    if result.coefficient_face is not face:
        raise EndpointLaplaceError("result does not carry the supplied coefficient face")
    face.validate_layout(layout)

    penalty_evaluation = _projected_finite_penalty_evaluation(
        layout=layout,
        lambdas=lambdas,
        face=face,
    )
    if penalty_memo is not None:
        penalty_memo.put(layout, lambdas, face, penalty_evaluation)
    projected_penalty = ProjectedPenaltyLogDet(
        component_names=tuple(penalty_evaluation.gradient),
        rank=penalty_evaluation.rank,
        log_pdet=penalty_evaluation.logdet,
    )
    endpoint_lambdas = dict(_validated_complete_lambdas(layout, lambdas))
    for name in face.component_names:
        endpoint_lambdas[name] = 0.0
    expected = layout.penalty_matrix(endpoint_lambdas, levels_of(result.penalty))
    if not same_matrix(result.penalty, expected):
        raise EndpointLaplaceError("result penalty does not match the endpoint lambdas")

    reduced_rank = result.terminal_reduced_rank
    if reduced_rank is None or reduced_rank.width != face.reduced_width:
        raise EndpointLaplaceError("result is missing the face's reduced terminal rank")
    hessian_log_pdet = float(reduced_rank.log_pdet)
    penalized_optimizing = result.penalized_optimizing_log_likelihood
    assert penalized_optimizing is not None
    objective = -float(penalized_optimizing) + 0.5 * (hessian_log_pdet - projected_penalty.log_pdet)
    _admit_penalty_logdet(penalty_evaluation, objective, objective_tolerance)
    evaluation = EndpointLaplaceEvaluation(
        objective=objective,
        face_component_names=face.component_names,
        finite_component_names=projected_penalty.component_names,
        reduced_width=face.reduced_width,
        hessian_rank=reduced_rank.rank,
        penalty_rank=projected_penalty.rank,
        hessian_log_pdet=hessian_log_pdet,
        penalty_log_pdet=projected_penalty.log_pdet,
    )
    return evaluation
