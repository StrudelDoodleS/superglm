"""Exact infinity-face assessment: direction checks, joint faces, revalidation, retraction."""

from __future__ import annotations

import math
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.family import DistributionalFamily, FamilyLikelihoodPlan
from superglm.distributional.layout import StackedLayout
from superglm.distributional.results.endpoint_evidence import (
    ANALYTIC_DIRECTION_AUTHORITY,
    JOINT_ANALYTIC_DIRECTION_AUTHORITY,
    JOINT_FINITE_DIFFERENCE_DIRECTION_AUTHORITY,
    EndpointAssessmentFailureReason,
    JointEndpointDirectionEvidence,
)
from superglm.distributional.results.iteration import (
    DistributionalEFSConfig,
    DistributionalEFSIteration,
)
from superglm.distributional.results.solver import (
    DenseSolverConfig,
    DenseSolverResult,
    _assessment_is_numerically_stationary,
    _assessment_unchanged_failed_cap,
)
from superglm.distributional.smoothing.authority import (
    _endpoint_retained_rank,
    _endpoint_shared_provenance,
    _face_authority_config,
    _fit_endpoint_authority_stationary,
    _is_sole_cap_outside_face,
    _optional_penalty_face,
)
from superglm.distributional.smoothing.derivatives import _endpoint_rows
from superglm.distributional.smoothing.endpoint_laml import (
    EndpointDirectionEvidence,
    EndpointLaplaceDerivative,
    EndpointLaplaceError,
    _EndpointRows,
    evaluate_endpoint_laplace_derivative,
    resolve_endpoint_direction,
)
from superglm.distributional.smoothing.evidence import _FreshRawEvidence
from superglm.distributional.smoothing.objective import (
    _complete_mapping,
    _laplace_objective,
    no_higher_within_rounding,
)
from superglm.distributional.smoothing.penalty_face import (
    PenaltyFace,
    PenaltyFaceError,
)
from superglm.distributional.solver.binned_rows import BinnedRows
from superglm.distributional.solver.chunks import ChunkSize
from superglm.distributional.solver.solver import _DenseObservedReuseSession
from superglm.distributional.timing import FitPhaseRecorder, measure_phase


@dataclass(frozen=True)
class _FacePromotion:
    """One accepted exact-face transition at the current finite state."""

    component_names: tuple[str, ...]
    face: PenaltyFace
    fit: DenseSolverResult
    objective: float
    direction: EndpointDirectionEvidence | JointEndpointDirectionEvidence
    assessment_fits: tuple[DenseSolverResult, ...]


@dataclass(frozen=True)
class _FaceDirectionCheck:
    """One endpoint direction together with its reusable finite-cap fit."""

    cap_fit: DenseSolverResult
    cap_objective: float
    endpoint_fit: DenseSolverResult
    endpoint_objective: float
    direction: EndpointDirectionEvidence
    coefficient_tolerance: float

    @property
    def assessment_fits(self) -> tuple[DenseSolverResult, ...]:
        """Tight finite-cap and exact-endpoint fits."""

        return (self.cap_fit, self.endpoint_fit)

    def no_higher_than(self, objective: float, fit: DenseSolverResult, tolerance: float) -> bool:
        """Whether the face's objective is no higher than the finite state ``fit``'s.

        Inside the rounding of the two the endpoint derivative, which the face
        resolves, decides alone.
        """

        return no_higher_within_rounding(
            self.endpoint_objective, self.endpoint_fit, objective, fit, tolerance
        )


@dataclass(frozen=True)
class _FaceDirectionAttempt:
    """All coefficient fits executed while trying one endpoint direction."""

    check: _FaceDirectionCheck | None
    assessment_fits: tuple[DenseSolverResult, ...]
    coefficient_tolerance: float
    failure_reason: EndpointAssessmentFailureReason | None


@dataclass(frozen=True)
class _JointFaceDirectionAttempt:
    """The sole fitted joint face and its all-or-nothing direction receipt."""

    component_names: tuple[str, ...]
    direction: JointEndpointDirectionEvidence | None
    assessment_fits: tuple[DenseSolverResult, ...]
    coefficient_tolerance: float
    failure_reason: EndpointAssessmentFailureReason | None


@dataclass(frozen=True)
class _FaceRetraction:
    """A terminal face component whose endpoint direction no longer certifies."""

    component_names: tuple[str, ...]
    fit: DenseSolverResult
    objective: float
    direction: EndpointDirectionEvidence | JointEndpointDirectionEvidence | None
    failure_reason: EndpointAssessmentFailureReason | None
    coefficient_tolerance: float
    assessment_fits: tuple[DenseSolverResult, ...]


@dataclass(frozen=True)
class _FaceRecheck:
    """Successful component checks followed by an optional whole-face rollback."""

    checks: tuple[tuple[str, _FaceDirectionCheck], ...]
    retraction: _FaceRetraction | None


class _EndpointDerivativeMemo:
    """The endpoint derivatives taken at one face fit.

    Within a search ``evaluate_endpoint_laplace_derivative`` is a function of the
    endpoint fit and the component: the endpoint face is the fit's own and the
    finite face is that face without the component. A promotion and the
    revalidation of the stop it ends on assess one fit, so the second finds the
    derivative here; another component at that fit reads the rows its pass left here.
    Owner: the smoothing loop; lifetime: that loop; assessing another fit empties it.
    A lookup matches only the same fit object, which is held weakly.
    """

    __slots__ = ("_fit", "_rows", "_taken")

    def __init__(self) -> None:
        self._fit: weakref.ReferenceType[DenseSolverResult] | None = None
        self._rows: _EndpointRows | None = None
        self._taken: dict[str, EndpointLaplaceDerivative] = {}

    def _at(self, fit: DenseSolverResult) -> None:
        if self._fit is None or self._fit() is not fit:
            self._fit, self._rows, self._taken = weakref.ref(fit), None, {}

    def hold(self, fit: DenseSolverResult, rows: _EndpointRows) -> None:
        """Keep the rows a gradient pass read at ``fit``, for the derivatives there."""
        self._at(fit)
        self._rows = rows

    def derivative(
        self,
        family: DistributionalFamily,
        layout: StackedLayout,
        y: NDArray,
        likelihood_plan: FamilyLikelihoodPlan,
        *,
        component_name: str,
        endpoint_fit: DenseSolverResult,
        tables: BinnedRows | None = None,
        **kwargs,
    ) -> EndpointLaplaceDerivative:
        """``evaluate_endpoint_laplace_derivative`` of these arguments, taken once.

        ``tables`` is a reader of ``layout``'s bins the caller keeps (``binned_rows``).
        """
        self._at(endpoint_fit)

        def rows() -> _EndpointRows:
            if self._rows is None:
                self._rows = _endpoint_rows(
                    family, layout, y, likelihood_plan, fit=endpoint_fit, tables=tables
                )
            return self._rows

        if component_name not in self._taken:
            self._taken[component_name] = evaluate_endpoint_laplace_derivative(
                layout,
                component_name=component_name,
                endpoint_fit=endpoint_fit,
                rows=rows,
                **kwargs,
            )
        return self._taken[component_name]


def _binned_reader(
    session: _DenseObservedReuseSession | None, layout: StackedLayout
) -> BinnedRows | None:
    return None if session is None else session.binned_reader(layout)


def _check_face_direction(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    lambdas: Mapping[str, float],
    component_name: str,
    finite_face: PenaltyFace | None,
    endpoint_face: PenaltyFace,
    initial: NDArray,
    endpoint_fit: DenseSolverResult | None = None,
    allow_nonstationary_cap: bool = False,
    source_fit: DenseSolverResult | None = None,
    solver_config: DenseSolverConfig,
    objective_tolerance: float,
    chunk_size: ChunkSize | None,
    phase_recorder: FitPhaseRecorder | None,
    _reuse_session: _DenseObservedReuseSession | None = None,
    derivatives: _EndpointDerivativeMemo | None = None,
) -> _FaceDirectionAttempt:
    """Evaluate one τ = 0+ direction, refusing unstable fit provenance.

    ``endpoint_fit`` is reused on ``endpoint_face`` when already stationary at ``lambdas``:
    refitting from its own solution moves coefficients only by round-off, which would make
    verdicts platform-dependent. When ``endpoint_fit`` has a higher objective than the later
    finite-face fit (for example because a separated coefficient keeps drifting across refits),
    the endpoint face is refitted from the finite fit as at a promotion.
    """
    authority_config = _face_authority_config(solver_config)
    objective_at = partial(
        _laplace_objective, layout=layout, lambdas=lambdas, objective_tolerance=objective_tolerance
    )

    def refused(
        reason: EndpointAssessmentFailureReason | None,
        *fits: DenseSolverResult,
    ) -> _FaceDirectionAttempt:
        return _FaceDirectionAttempt(
            check=None,
            assessment_fits=tuple(fits),
            coefficient_tolerance=authority_config.tolerance,
            failure_reason=reason,
        )

    cap = float(lambdas[component_name])
    if cap <= 0.0 or not math.isfinite(cap):
        return refused(None)
    cap_fit = _fit_endpoint_authority_stationary(
        family,
        layout,
        y,
        likelihood_plan,
        lambdas=lambdas,
        face=finite_face,
        initial=initial,
        config=authority_config,
        chunk_size=chunk_size,
        phase_recorder=phase_recorder,
        _reuse_session=_reuse_session,
    )
    # For a sole cap, authority comes from the strict exact-face fit and its
    # boundary derivative. A stalled unchanged cap is only a warm start;
    # preserve its failure and compare promotion with the converged source.
    if not cap_fit.converged and not (
        allow_nonstationary_cap and _assessment_unchanged_failed_cap(cap_fit, source_fit)
    ):
        return refused("cap_not_converged", cap_fit)
    cap_stationary = cap_fit.converged and _assessment_is_numerically_stationary(
        cap_fit,
        authority_config.tolerance,
    )
    if not cap_stationary and not allow_nonstationary_cap:
        return refused("cap_not_stationary", cap_fit)
    with measure_phase(phase_recorder, "efs_update_backtracking"):
        cap_objective = objective_at(cap_fit, face=finite_face)
        if (
            endpoint_fit is not None
            and cap_stationary
            and not no_higher_within_rounding(
                objective_at(endpoint_fit, face=endpoint_face),
                endpoint_fit,
                cap_objective,
                cap_fit,
                objective_tolerance,
            )
        ):
            endpoint_fit = None
    if endpoint_fit is None:
        endpoint_fit = _fit_endpoint_authority_stationary(
            family,
            layout,
            y,
            likelihood_plan,
            lambdas=lambdas,
            face=endpoint_face,
            initial=cap_fit.coefficients,
            config=authority_config,
            chunk_size=chunk_size,
            phase_recorder=phase_recorder,
            _reuse_session=_reuse_session,
        )
    if not endpoint_fit.converged:
        return refused("endpoint_not_converged", cap_fit, endpoint_fit)
    if not _assessment_is_numerically_stationary(
        endpoint_fit,
        authority_config.tolerance,
    ):
        return refused(
            "endpoint_not_stationary" if cap_stationary else "analytic_unavailable",
            cap_fit,
            endpoint_fit,
        )
    if not cap_stationary:
        endpoint_rank = _endpoint_retained_rank(endpoint_fit)
        endpoint_curvature = endpoint_fit.terminal_curvature
        if (
            endpoint_rank is None
            or endpoint_rank.rank != endpoint_face.reduced_width
            or endpoint_curvature.requested_source != "observed"
            or endpoint_curvature.actual_source != "observed"
            or endpoint_curvature.fallback_count != 0
        ):
            return refused("analytic_unavailable", cap_fit, endpoint_fit)
    if _endpoint_shared_provenance(endpoint_fit) != _endpoint_shared_provenance(cap_fit):
        return refused("provenance_changed", cap_fit, endpoint_fit)
    with measure_phase(phase_recorder, "efs_update_backtracking"):
        resolved_endpoint_objective = objective_at(endpoint_fit, face=endpoint_face)
        try:
            analytic = (derivatives or _EndpointDerivativeMemo()).derivative(
                family,
                layout,
                y,
                likelihood_plan,
                lambdas=lambdas,
                component_name=component_name,
                finite_face=finite_face,
                endpoint_face=endpoint_face,
                endpoint_fit=endpoint_fit,
                tables=_binned_reader(_reuse_session, layout),
            )
        except EndpointLaplaceError:
            return refused("analytic_unavailable", cap_fit, endpoint_fit)
    with measure_phase(phase_recorder, "efs_update_backtracking"):
        direction = resolve_endpoint_direction(
            resolved_endpoint_objective,
            analytic=analytic,
        )
    check = _FaceDirectionCheck(
        cap_fit=cap_fit,
        cap_objective=cap_objective,
        endpoint_fit=endpoint_fit,
        endpoint_objective=resolved_endpoint_objective,
        direction=direction,
        coefficient_tolerance=authority_config.tolerance,
    )
    return _FaceDirectionAttempt(
        check=check,
        assessment_fits=check.assessment_fits,
        coefficient_tolerance=authority_config.tolerance,
        failure_reason=None,
    )


def _assess_joint_face_directions(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    lambdas: Mapping[str, float],
    component_names: tuple[str, ...],
    joint_face: PenaltyFace,
    finite_faces: tuple[tuple[str, PenaltyFace | None], ...],
    source_fit: DenseSolverResult,
    source_objective: float,
    endpoint_fit: DenseSolverResult | None = None,
    solver_config: DenseSolverConfig,
    efs_config: DistributionalEFSConfig,
    chunk_size: ChunkSize | None,
    phase_recorder: FitPhaseRecorder | None,
    _reuse_session: _DenseObservedReuseSession | None = None,
    derivatives: _EndpointDerivativeMemo | None = None,
) -> _JointFaceDirectionAttempt:
    """Evaluate named directions from one strict common exact-face fit.

    ``endpoint_fit`` is that fit when the caller already stands on it (see
    ``_check_face_direction``); a promotion leaves it out and fits the face.
    """
    authority_config = _face_authority_config(solver_config)

    def refused(
        reason: EndpointAssessmentFailureReason | None,
        fit: DenseSolverResult,
        *,
        direction: JointEndpointDirectionEvidence | None = None,
    ) -> _JointFaceDirectionAttempt:
        return _JointFaceDirectionAttempt(
            component_names=component_names,
            direction=direction,
            assessment_fits=(fit,),
            coefficient_tolerance=authority_config.tolerance,
            failure_reason=reason,
        )

    if endpoint_fit is None:
        endpoint_fit = _fit_endpoint_authority_stationary(
            family,
            layout,
            y,
            likelihood_plan,
            lambdas=lambdas,
            face=joint_face,
            initial=source_fit.coefficients,
            config=authority_config,
            chunk_size=chunk_size,
            phase_recorder=phase_recorder,
            _reuse_session=_reuse_session,
        )
    if not endpoint_fit.converged:
        return refused("joint_endpoint_not_converged", endpoint_fit)
    if not _assessment_is_numerically_stationary(
        endpoint_fit,
        authority_config.tolerance,
    ):
        return refused("joint_endpoint_not_stationary", endpoint_fit)
    source_rank = _endpoint_retained_rank(source_fit)
    endpoint_rank = _endpoint_retained_rank(endpoint_fit)
    endpoint_curvature = endpoint_fit.terminal_curvature
    if (
        source_rank is None
        or endpoint_rank is None
        or endpoint_fit.family_likelihood_plan_identifier
        != source_fit.family_likelihood_plan_identifier
        or endpoint_fit.execution_backend_identifier != source_fit.execution_backend_identifier
        or endpoint_rank.policy_version != source_rank.policy_version
        or endpoint_curvature.requested_source != "observed"
        or endpoint_curvature.actual_source != "observed"
        or endpoint_curvature.fallback_count != 0
    ):
        return refused("joint_analytic_unavailable", endpoint_fit)

    with measure_phase(phase_recorder, "efs_update_backtracking"):
        try:
            endpoint_objective = _laplace_objective(
                endpoint_fit,
                layout=layout,
                lambdas=lambdas,
                face=joint_face,
                objective_tolerance=efs_config.objective_tolerance,
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return refused("joint_analytic_unavailable", endpoint_fit)
    if not no_higher_within_rounding(
        endpoint_objective,
        endpoint_fit,
        source_objective,
        source_fit,
        efs_config.objective_tolerance,
    ):
        return refused("joint_objective_rejected", endpoint_fit)

    component_directions: list[tuple[str, EndpointDirectionEvidence]] = []
    derivatives = derivatives or _EndpointDerivativeMemo()
    with measure_phase(phase_recorder, "efs_update_backtracking"):
        for name, finite_face in finite_faces:
            try:
                analytic = derivatives.derivative(
                    family,
                    layout,
                    y,
                    likelihood_plan,
                    lambdas=lambdas,
                    component_name=name,
                    finite_face=finite_face,
                    endpoint_face=joint_face,
                    endpoint_fit=endpoint_fit,
                    tables=_binned_reader(_reuse_session, layout),
                )
            except EndpointLaplaceError:
                return refused("joint_analytic_unavailable", endpoint_fit)
            component_directions.append(
                (
                    name,
                    resolve_endpoint_direction(endpoint_objective, analytic=analytic),
                )
            )
    direction = JointEndpointDirectionEvidence(
        authority_identifier=(
            JOINT_ANALYTIC_DIRECTION_AUTHORITY
            if all(
                evidence.authority_identifier == ANALYTIC_DIRECTION_AUTHORITY
                for _name, evidence in component_directions
            )
            else JOINT_FINITE_DIFFERENCE_DIRECTION_AUTHORITY
        ),
        component_directions=tuple(component_directions),
    )
    return _JointFaceDirectionAttempt(
        component_names=component_names,
        direction=direction,
        assessment_fits=(endpoint_fit,),
        coefficient_tolerance=authority_config.tolerance,
        failure_reason=None,
    )


def _direction_leaves_face(
    direction: EndpointDirectionEvidence | JointEndpointDirectionEvidence | None,
) -> bool:
    """Whether a rechecked face holds a component the objective falls on releasing.

    A face is an active bound and its endpoint derivative is the bound's
    multiplier. One certified negative is not a failed check: it says how to
    go on, by taking the bound out of the active set and continuing (Gill,
    Murray and Wright 1981, sec. 8.3.1.2). An unresolved sign decides nothing.
    """
    return direction is not None and direction.decision == "finite"


def _joint_direction_is_endpoint(attempt: _JointFaceDirectionAttempt) -> bool:
    direction = attempt.direction
    return bool(
        direction is not None
        and all(
            component_direction.decision == "endpoint" and component_direction.lower_bound > 0.0
            for _name, component_direction in direction.component_directions
        )
    )


def _try_joint_exact_face(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    lambdas: Mapping[str, float],
    current_face: PenaltyFace | None,
    current_fit: DenseSolverResult,
    current_objective: float,
    terminal_evidence: _FreshRawEvidence,
    solver_config: DenseSolverConfig,
    efs_config: DistributionalEFSConfig,
    chunk_size: ChunkSize | None,
    phase_recorder: FitPhaseRecorder | None,
    _reuse_session: _DenseObservedReuseSession | None = None,
    derivatives: _EndpointDerivativeMemo | None = None,
) -> tuple[_FacePromotion | None, _JointFaceDirectionAttempt | None]:
    """Assess all capped non-active components from one common exact-face fit."""

    active_names = () if current_face is None else current_face.component_names
    active = frozenset(active_names)
    estimated = frozenset(terminal_evidence.estimated_names)
    positive_pressure = frozenset(terminal_evidence.unresolved_upper_bound)
    candidate_names = tuple(
        name
        for name in layout.penalty_names
        if name in estimated and name not in active and lambdas[name] == efs_config.upper(name)
    )
    nominated_names = tuple(name for name in candidate_names if name in positive_pressure)
    if not nominated_names or len(candidate_names) < 2:
        return None, None

    selected = frozenset((*active_names, *candidate_names))
    joint_names = tuple(name for name in layout.penalty_names if name in selected)
    try:
        joint_face = _optional_penalty_face(layout, joint_names, _reuse_session)
        assert joint_face is not None
        finite_faces = tuple(
            (
                name,
                _optional_penalty_face(
                    layout,
                    tuple(item for item in joint_face.component_names if item != name),
                    _reuse_session,
                ),
            )
            for name in candidate_names
        )
    except PenaltyFaceError:
        return None, None

    attempt = _assess_joint_face_directions(
        family,
        layout,
        y,
        likelihood_plan,
        lambdas=lambdas,
        component_names=candidate_names,
        joint_face=joint_face,
        finite_faces=finite_faces,
        source_fit=current_fit,
        source_objective=current_objective,
        solver_config=solver_config,
        efs_config=efs_config,
        chunk_size=chunk_size,
        phase_recorder=phase_recorder,
        _reuse_session=_reuse_session,
        derivatives=derivatives,
    )
    if not _joint_direction_is_endpoint(attempt):
        return None, attempt
    direction = attempt.direction
    assert direction is not None
    endpoint_fit = attempt.assessment_fits[0]
    return (
        _FacePromotion(
            component_names=candidate_names,
            face=joint_face,
            fit=endpoint_fit,
            objective=direction.endpoint_objective,
            direction=direction,
            assessment_fits=attempt.assessment_fits,
        ),
        attempt,
    )


def _try_exact_face(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    lambdas: Mapping[str, float],
    current_face: PenaltyFace | None,
    current_fit: DenseSolverResult,
    current_objective: float,
    terminal_evidence: _FreshRawEvidence,
    solver_config: DenseSolverConfig,
    efs_config: DistributionalEFSConfig,
    chunk_size: ChunkSize | None,
    phase_recorder: FitPhaseRecorder | None,
    _reuse_session: _DenseObservedReuseSession | None = None,
    derivatives: _EndpointDerivativeMemo | None = None,
) -> tuple[_FacePromotion | None, _FaceDirectionAttempt | None]:
    """Promote one capped coordinate only after a resolved τ = 0+ test."""
    if not terminal_evidence.unresolved_upper_bound:
        return None, None
    component_name = terminal_evidence.unresolved_upper_bound[0]
    active_names = () if current_face is None else current_face.component_names
    selected_names = frozenset((*active_names, component_name))
    try:
        face = _optional_penalty_face(layout, tuple(selected_names), _reuse_session)
    except PenaltyFaceError:
        return None, None
    assert face is not None
    sole_capped_component = _is_sole_cap_outside_face(
        layout,
        lambdas,
        component_name=component_name,
        finite_face=current_face,
        config=efs_config,
    )
    attempt = _check_face_direction(
        family,
        layout,
        y,
        likelihood_plan,
        lambdas=lambdas,
        component_name=component_name,
        finite_face=current_face,
        endpoint_face=face,
        initial=current_fit.coefficients,
        allow_nonstationary_cap=sole_capped_component,
        source_fit=current_fit,
        solver_config=solver_config,
        objective_tolerance=efs_config.objective_tolerance,
        chunk_size=chunk_size,
        phase_recorder=phase_recorder,
        _reuse_session=_reuse_session,
        derivatives=derivatives,
    )
    check = attempt.check
    if check is None:
        return None, attempt
    if not sole_capped_component:
        return None, attempt
    cap_stationary = check.cap_fit.converged and _assessment_is_numerically_stationary(
        check.cap_fit,
        check.coefficient_tolerance,
    )
    tolerance = efs_config.objective_tolerance
    if (
        check.direction.decision != "endpoint"
        or check.direction.lower_bound <= 0.0
        or not check.no_higher_than(current_objective, current_fit, tolerance)
        or (
            cap_stationary
            and not check.no_higher_than(check.cap_objective, check.cap_fit, tolerance)
        )
    ):
        return None, attempt
    return (
        _FacePromotion(
            component_names=(component_name,),
            face=face,
            fit=check.endpoint_fit,
            objective=check.endpoint_objective,
            direction=check.direction,
            assessment_fits=check.assessment_fits,
        ),
        attempt,
    )


def _recheck_exact_face(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    lambdas: Mapping[str, float],
    face: PenaltyFace,
    current_fit: DenseSolverResult,
    current_objective: float,
    solver_config: DenseSolverConfig,
    efs_config: DistributionalEFSConfig,
    chunk_size: ChunkSize | None,
    phase_recorder: FitPhaseRecorder | None,
    _reuse_session: _DenseObservedReuseSession | None = None,
    other_caps_stationary: bool = False,
    derivatives: _EndpointDerivativeMemo | None = None,
) -> _FaceRecheck:
    """Revalidate every active component at the terminal finite smoothing state.

    A scalar endpoint test certifies a component only as the sole cap outside
    the face, unless ``other_caps_stationary``: a stationary Newton endgame's
    exact gradient has already put every other capped component within the bar.
    """
    checks: list[tuple[str, _FaceDirectionCheck]] = []
    canonical_fit = current_fit
    accepted_objective = current_objective
    for component_name in face.component_names:
        remaining_names = tuple(name for name in face.component_names if name != component_name)
        sole_capped_component = False
        try:
            finite_face = _optional_penalty_face(layout, remaining_names, _reuse_session)
        except PenaltyFaceError:
            attempt = None
        else:
            sole_capped_component = _is_sole_cap_outside_face(
                layout,
                lambdas,
                component_name=component_name,
                finite_face=finite_face,
                config=efs_config,
            )
            attempt = _check_face_direction(
                family,
                layout,
                y,
                likelihood_plan,
                lambdas=lambdas,
                component_name=component_name,
                finite_face=finite_face,
                endpoint_face=face,
                initial=canonical_fit.coefficients,
                endpoint_fit=canonical_fit,
                allow_nonstationary_cap=sole_capped_component,
                source_fit=canonical_fit,
                solver_config=solver_config,
                objective_tolerance=efs_config.objective_tolerance,
                chunk_size=chunk_size,
                phase_recorder=phase_recorder,
                _reuse_session=_reuse_session,
                derivatives=derivatives,
            )
        check = None if attempt is None else attempt.check
        # A certified zero endpoint slope gives no reason to leave the exact face.
        direction_resolved = (
            (sole_capped_component or other_caps_stationary)
            and check is not None
            and (
                check.direction.decision == "endpoint"
                or check.direction.lower_bound == check.direction.upper_bound == 0.0
            )
        )
        objective_resolved = False
        if check is not None:
            cap_stationary = check.cap_fit.converged and _assessment_is_numerically_stationary(
                check.cap_fit,
                check.coefficient_tolerance,
            )
            tolerance = efs_config.objective_tolerance
            objective_resolved = check.no_higher_than(
                accepted_objective, canonical_fit, tolerance
            ) and (
                not cap_stationary
                or check.no_higher_than(check.cap_objective, check.cap_fit, tolerance)
            )
        if not direction_resolved or not objective_resolved:
            authority_config = _face_authority_config(solver_config)
            cap_fit = _fit_endpoint_authority_stationary(
                family,
                layout,
                y,
                likelihood_plan,
                lambdas=lambdas,
                face=None,
                initial=canonical_fit.coefficients,
                config=authority_config,
                chunk_size=chunk_size,
                phase_recorder=phase_recorder,
                _reuse_session=_reuse_session,
            )
            cap_objective = _laplace_objective(
                cap_fit,
                layout=layout,
                lambdas=lambdas,
                face=None,
                objective_tolerance=efs_config.objective_tolerance,
            )
            failed_assessments = () if attempt is None else attempt.assessment_fits
            return _FaceRecheck(
                checks=tuple(checks),
                retraction=_FaceRetraction(
                    component_names=face.component_names,
                    fit=cap_fit,
                    objective=cap_objective,
                    direction=(
                        check.direction
                        if check is not None and check.direction.decision != "endpoint"
                        else None
                    ),
                    failure_reason=None,
                    coefficient_tolerance=authority_config.tolerance,
                    assessment_fits=(*failed_assessments, cap_fit),
                ),
            )
        checks.append((component_name, check))
        canonical_fit = check.endpoint_fit
        accepted_objective = check.endpoint_objective
    return _FaceRecheck(checks=tuple(checks), retraction=None)


def _face_assessment_refusal_iteration(
    *,
    iteration: int,
    source_fit_index: int,
    coefficient_fit_indices: tuple[int, ...],
    coefficient_tolerance: float,
    component_names: tuple[str, ...],
    direction: EndpointDirectionEvidence | JointEndpointDirectionEvidence | None,
    failure_reason: EndpointAssessmentFailureReason | None,
    lambdas: Mapping[str, float],
    objective: float,
    evidence: _FreshRawEvidence,
    source_fit: DenseSolverResult,
) -> DistributionalEFSIteration:
    """Record an endpoint assessment that left the accepted state unchanged."""

    update = evidence.update
    if update is None:
        raise RuntimeError("a face assessment requires a fresh EFS update")
    zeros = {name: 0.0 for name in lambdas}
    return DistributionalEFSIteration(
        iteration=iteration,
        source_fit_index=source_fit_index,
        lambdas_before=lambdas,
        proposed_lambdas=lambdas,
        lambdas_after=lambdas,
        proposed_log_steps=zeros,
        accepted_log_steps=zeros,
        quadratic_forms=_complete_mapping(lambdas, update.quadratic_forms, missing=0.0),
        trace_terms=_complete_mapping(lambdas, update.trace_terms, missing=0.0),
        objective_before=objective,
        objective_after=objective,
        objective_relative_change=0.0,
        max_proposed_log_step=0.0,
        max_accepted_log_step=0.0,
        accepted=False,
        acceleration_outcome="disabled",
        acceleration_refusal_reason=None,
        accelerated_fit_index=None,
        backtracks=0,
        raw_backtracks=0,
        coefficient_fit_indices=coefficient_fit_indices,
        accepted_fit_index=None,
        coefficient_tolerances=(coefficient_tolerance,) * len(coefficient_fit_indices),
        update_curvature=source_fit.terminal_curvature,
        accepted_curvature=None,
        refused_face_components=component_names,
        endpoint_direction_evidence=direction,
        endpoint_assessment_failure_reason=failure_reason,
    )


def _face_transition_iteration(
    *,
    iteration: int,
    source_fit_index: int,
    accepted_fit_index: int,
    coefficient_fit_indices: tuple[int, ...],
    lambdas: Mapping[str, float],
    objective_before: float,
    promotion: _FacePromotion,
    evidence: _FreshRawEvidence,
    coefficient_tolerance: float,
    source_fit: DenseSolverResult,
) -> DistributionalEFSIteration:
    update = evidence.update
    if update is None:
        raise RuntimeError("a face transition requires a fresh EFS update")
    zeros = {name: 0.0 for name in lambdas}
    quadratic_forms = _complete_mapping(lambdas, update.quadratic_forms, missing=0.0)
    trace_terms = _complete_mapping(lambdas, update.trace_terms, missing=0.0)
    relative_change = abs(promotion.objective - objective_before) / (1.0 + abs(objective_before))
    return DistributionalEFSIteration(
        iteration=iteration,
        source_fit_index=source_fit_index,
        lambdas_before=lambdas,
        proposed_lambdas=lambdas,
        lambdas_after=lambdas,
        proposed_log_steps=zeros,
        accepted_log_steps=zeros,
        quadratic_forms=quadratic_forms,
        trace_terms=trace_terms,
        objective_before=objective_before,
        objective_after=promotion.objective,
        objective_relative_change=relative_change,
        max_proposed_log_step=0.0,
        max_accepted_log_step=0.0,
        accepted=True,
        acceleration_outcome="disabled",
        acceleration_refusal_reason=None,
        accelerated_fit_index=None,
        backtracks=0,
        raw_backtracks=0,
        coefficient_fit_indices=coefficient_fit_indices,
        accepted_fit_index=accepted_fit_index,
        coefficient_tolerances=(coefficient_tolerance,) * len(coefficient_fit_indices),
        update_curvature=source_fit.terminal_curvature,
        accepted_curvature=promotion.fit.terminal_curvature,
        activated_face_components=promotion.component_names,
        endpoint_direction_evidence=promotion.direction,
    )


def _indexed_direction(
    direction: EndpointDirectionEvidence,
    fit_indices: tuple[int, ...],
    coefficient_tolerance: float,
) -> EndpointDirectionEvidence:
    if len(fit_indices) != 2:
        raise RuntimeError("endpoint assessment omitted coefficient fits")
    return replace(
        direction,
        fit_indices=fit_indices,
        coefficient_tolerance=coefficient_tolerance,
    )


def _indexed_joint_direction(
    direction: JointEndpointDirectionEvidence,
    fit_indices: tuple[int, ...],
    coefficient_tolerance: float,
) -> JointEndpointDirectionEvidence:
    if len(fit_indices) != 1:
        raise RuntimeError("joint endpoint assessment omitted its common coefficient fit")
    return replace(
        direction,
        endpoint_fit_index=fit_indices[0],
        coefficient_tolerance=coefficient_tolerance,
    )


def _face_revalidation_iteration(
    *,
    iteration: int,
    source_fit_index: int,
    accepted_fit_index: int,
    coefficient_fit_indices: tuple[int, ...],
    component_name: str,
    lambdas: Mapping[str, float],
    objective_before: float,
    check: _FaceDirectionCheck,
    direction: EndpointDirectionEvidence,
    evidence: _FreshRawEvidence,
    source_fit: DenseSolverResult,
) -> DistributionalEFSIteration:
    update = evidence.update
    zeros = {name: 0.0 for name in lambdas}
    quadratic_forms = (
        zeros if update is None else _complete_mapping(lambdas, update.quadratic_forms, missing=0.0)
    )
    trace_terms = (
        zeros if update is None else _complete_mapping(lambdas, update.trace_terms, missing=0.0)
    )
    relative_change = abs(check.endpoint_objective - objective_before) / (
        1.0 + abs(objective_before)
    )
    return DistributionalEFSIteration(
        iteration=iteration,
        source_fit_index=source_fit_index,
        lambdas_before=lambdas,
        proposed_lambdas=lambdas,
        lambdas_after=lambdas,
        proposed_log_steps=zeros,
        accepted_log_steps=zeros,
        quadratic_forms=quadratic_forms,
        trace_terms=trace_terms,
        objective_before=objective_before,
        objective_after=check.endpoint_objective,
        objective_relative_change=relative_change,
        max_proposed_log_step=0.0,
        max_accepted_log_step=0.0,
        accepted=True,
        acceleration_outcome="disabled",
        acceleration_refusal_reason=None,
        accelerated_fit_index=None,
        backtracks=0,
        raw_backtracks=0,
        coefficient_fit_indices=coefficient_fit_indices,
        accepted_fit_index=accepted_fit_index,
        coefficient_tolerances=(check.coefficient_tolerance,) * len(coefficient_fit_indices),
        update_curvature=source_fit.terminal_curvature,
        accepted_curvature=check.endpoint_fit.terminal_curvature,
        revalidated_face_components=(component_name,),
        endpoint_direction_evidence=direction,
    )


def _joint_face_revalidation_iteration(
    *,
    iteration: int,
    source_fit_index: int,
    accepted_fit_index: int,
    coefficient_fit_indices: tuple[int, ...],
    component_names: tuple[str, ...],
    lambdas: Mapping[str, float],
    objective_before: float,
    endpoint_fit: DenseSolverResult,
    direction: JointEndpointDirectionEvidence,
    coefficient_tolerance: float,
    evidence: _FreshRawEvidence,
    source_fit: DenseSolverResult,
) -> DistributionalEFSIteration:
    update = evidence.update
    zeros = {name: 0.0 for name in lambdas}
    quadratic_forms = (
        zeros if update is None else _complete_mapping(lambdas, update.quadratic_forms, missing=0.0)
    )
    trace_terms = (
        zeros if update is None else _complete_mapping(lambdas, update.trace_terms, missing=0.0)
    )
    return DistributionalEFSIteration(
        iteration=iteration,
        source_fit_index=source_fit_index,
        lambdas_before=lambdas,
        proposed_lambdas=lambdas,
        lambdas_after=lambdas,
        proposed_log_steps=zeros,
        accepted_log_steps=zeros,
        quadratic_forms=quadratic_forms,
        trace_terms=trace_terms,
        objective_before=objective_before,
        objective_after=direction.endpoint_objective,
        objective_relative_change=abs(direction.endpoint_objective - objective_before)
        / (1.0 + abs(objective_before)),
        max_proposed_log_step=0.0,
        max_accepted_log_step=0.0,
        accepted=True,
        acceleration_outcome="disabled",
        acceleration_refusal_reason=None,
        accelerated_fit_index=None,
        backtracks=0,
        raw_backtracks=0,
        coefficient_fit_indices=coefficient_fit_indices,
        accepted_fit_index=accepted_fit_index,
        coefficient_tolerances=(coefficient_tolerance,),
        update_curvature=source_fit.terminal_curvature,
        accepted_curvature=endpoint_fit.terminal_curvature,
        revalidated_face_components=component_names,
        endpoint_direction_evidence=direction,
    )


def _face_retraction_iteration(
    *,
    iteration: int,
    source_fit_index: int,
    accepted_fit_index: int,
    coefficient_fit_indices: tuple[int, ...],
    lambdas: Mapping[str, float],
    objective_before: float,
    retraction: _FaceRetraction,
    evidence: _FreshRawEvidence,
    source_fit: DenseSolverResult,
) -> DistributionalEFSIteration:
    update = evidence.update
    zeros = {name: 0.0 for name in lambdas}
    quadratic_forms = (
        zeros if update is None else _complete_mapping(lambdas, update.quadratic_forms, missing=0.0)
    )
    trace_terms = (
        zeros if update is None else _complete_mapping(lambdas, update.trace_terms, missing=0.0)
    )
    return DistributionalEFSIteration(
        iteration=iteration,
        source_fit_index=source_fit_index,
        lambdas_before=lambdas,
        proposed_lambdas=lambdas,
        lambdas_after=lambdas,
        proposed_log_steps=zeros,
        accepted_log_steps=zeros,
        quadratic_forms=quadratic_forms,
        trace_terms=trace_terms,
        objective_before=objective_before,
        objective_after=retraction.objective,
        objective_relative_change=abs(retraction.objective - objective_before)
        / (1.0 + abs(objective_before)),
        max_proposed_log_step=0.0,
        max_accepted_log_step=0.0,
        accepted=True,
        acceleration_outcome="disabled",
        acceleration_refusal_reason=None,
        accelerated_fit_index=None,
        backtracks=0,
        raw_backtracks=0,
        coefficient_fit_indices=coefficient_fit_indices,
        accepted_fit_index=accepted_fit_index,
        coefficient_tolerances=(retraction.coefficient_tolerance,) * len(coefficient_fit_indices),
        update_curvature=source_fit.terminal_curvature,
        accepted_curvature=retraction.fit.terminal_curvature,
        deactivated_face_components=retraction.component_names,
        endpoint_direction_evidence=retraction.direction,
        endpoint_assessment_failure_reason=retraction.failure_reason,
    )
