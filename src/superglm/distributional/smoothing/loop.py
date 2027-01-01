"""Safeguarded EFS orchestration for dense distributional models."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.family import (
    DistributionalFamily,
    FamilyLikelihoodPlan,
    expected_information_provider,
)
from superglm.distributional.layout import StackedLayout
from superglm.distributional.results.endpoint_evidence import (
    EFSAccelerationOutcome,
    EFSConvergenceReason,
    JointEndpointDirectionEvidence,
)
from superglm.distributional.results.iteration import (
    DistributionalEFSConfig,
    DistributionalEFSIteration,
    _maximum_relative_natural_parameter_change,
)
from superglm.distributional.results.smoothing import (
    DistributionalEFSResult,
    SearchWork,
    _practical_outward_window,
)
from superglm.distributional.results.solver import (
    DenseSolverConfig,
    DenseSolverResult,
    _assessment_is_numerically_stationary,
)
from superglm.distributional.smoothing.acceleration import (
    AccelerationRefusalReason,
    MultisecantProposal,
    WindowedTypeIIAnderson,
)
from superglm.distributional.smoothing.authority import (
    _face_authority_config,
    _fit_endpoint_authority_stationary,
    _fit_fixed_state,
    _optional_penalty_face,
)
from superglm.distributional.smoothing.endpoint_laml import (
    EndpointDirectionEvidence,
    EndpointLaplaceError,
)
from superglm.distributional.smoothing.evidence import (
    _fresh_raw_evidence,
    _FreshRawEvidence,
    _lower_bound_pressure,
)
from superglm.distributional.smoothing.faces import (
    _assess_joint_face_directions,
    _direction_leaves_face,
    _EndpointDerivativeMemo,
    _face_assessment_refusal_iteration,
    _face_retraction_iteration,
    _face_revalidation_iteration,
    _face_transition_iteration,
    _FaceDirectionAttempt,
    _FaceDirectionCheck,
    _FacePromotion,
    _FaceRetraction,
    _indexed_direction,
    _indexed_joint_direction,
    _joint_direction_is_endpoint,
    _joint_face_revalidation_iteration,
    _JointFaceDirectionAttempt,
    _recheck_exact_face,
    _try_exact_face,
    _try_joint_exact_face,
)
from superglm.distributional.smoothing.held import (
    HeldPace,
    HeldStep,
    at_one_level,
    determinant_inverse,
    held_log_determinant,
    held_response,
    held_step,
    lacks_a_peak,
    largest_change,
    least_held_step,
    slopes_left,
)
from superglm.distributional.smoothing.history import compact_coefficient_history
from superglm.distributional.smoothing.initialization import (
    _estimated,
    has_second_start,
    prepare_distributional_initialization,
)
from superglm.distributional.smoothing.newton import (
    BracketAttempt,
    BracketRelease,
    EndgameState,
    EntryGradient,
    NewtonEndgameOutcome,
    StopSlope,
    bracket_refused_component,
    entry_gradient,
    fellner_schall_stop_slope,
    newton_direction,
    newton_iteration_record,
    run_newton_endgame,
    should_hand_off,
)
from superglm.distributional.smoothing.objective import (
    _complete_mapping,
    _laplace_objective,
    _maximum_step,
    no_higher_within_rounding,
    rank_matched_objectives,
    remaining_fall,
    same_retained_subspace,
)
from superglm.distributional.smoothing.penalty_face import PenaltyFace, PenaltyFaceError
from superglm.distributional.smoothing.penalty_geometry import _PenaltyEvaluationMemo
from superglm.distributional.smoothing.proposals import (
    _accelerated_proposal,
    _acceleration_provenance,
    _endpoint_proposal,
    _ordered_log_lambdas,
    _ordered_steps,
    _scaled_proposal,
    endpoint_trial_names,
    resolved_flat_tails,
)
from superglm.distributional.solver.chunks import ChunkSize, large_effect, layout_chunk_size
from superglm.distributional.solver.solver import _DenseObservedReuseSession, fit_dense_fixed_lambda
from superglm.distributional.timing import FitPhaseRecorder, measure_phase
from superglm.reml.efs_update import EFSUpdateResult
from superglm.reml.penalty_support import PenaltyNumericalError


def _within_ceiling(
    current: DenseSolverResult,
    current_objective: float,
    trial: DenseSolverResult,
    trial_objective: float,
    config: DistributionalEFSConfig,
) -> bool:
    """Accept a trial no worse than the current objective, on a common subspace.

    A rise inside the rounding of the two objectives is none the objective
    resolves (``no_higher_within_rounding``), and beside a penalty held at its
    bound in the data's coordinates that rounding is several times the
    tolerance. The tie goes to the proposal: halving a step answers a rise the
    objective shows (Wood and Fasiolo, Biometrics 73(4), 2017, sec. 2), so no
    step length is chosen inside it.
    """
    reference, candidate = rank_matched_objectives(
        current, current_objective, trial, trial_objective
    )
    return no_higher_within_rounding(
        candidate, trial, reference, current, config.objective_tolerance
    )


def _trial_laplace_objective(
    result: DenseSolverResult,
    *,
    layout: StackedLayout,
    lambdas: Mapping[str, float],
    face: PenaltyFace | None,
    objective_tolerance: float,
    penalty_memo: _PenaltyEvaluationMemo | None = None,
) -> float | None:
    """Reject an uncertifiable penalty trial without changing accepted state."""
    try:
        return _laplace_objective(
            result,
            layout=layout,
            lambdas=lambdas,
            face=face,
            objective_tolerance=objective_tolerance,
            penalty_memo=penalty_memo,
        )
    except PenaltyNumericalError:
        return None
    except EndpointLaplaceError as exc:
        if isinstance(exc.__cause__, PenaltyNumericalError):
            return None
        raise


def _efs_result(
    *,
    layout: StackedLayout,
    config: DistributionalEFSConfig,
    initial_lambdas: Mapping[str, float],
    lambdas: Mapping[str, float],
    initial_objective: float,
    objective: float,
    converged: bool,
    reason: EFSConvergenceReason,
    terminal_evidence: _FreshRawEvidence,
    history: list[DistributionalEFSIteration],
    coefficient_fits: list[DenseSolverResult],
    terminal_fit_index: int,
    terminal_endpoint_directions: Mapping[str, EndpointDirectionEvidence] | None = None,
    endgame: NewtonEndgameOutcome | None = None,
    beyond_cap_components: tuple[str, ...] = (),
    stop_slope: StopSlope = StopSlope(),
) -> DistributionalEFSResult:
    compact_coefficient_history(
        coefficient_fits, history, terminal_fit_index=terminal_fit_index, config=config
    )
    derivatives = None if endgame is None else endgame.derivatives
    gradient = certificate = hessian = hessian_certificate = response = None
    projected_norm = None if endgame is None else endgame.projected_gradient_norm
    if derivatives is not None:
        gradient = dict(zip(derivatives.names, derivatives.gradient.tolist(), strict=True))
        certificate = dict(
            zip(derivatives.names, derivatives.gradient_certificate.tolist(), strict=True)
        )
        # With held scales the search uses averaged Hessians; corrected covariance replays a full pass.
        if not layout.held_scales:
            hessian = derivatives.hessian
            hessian_certificate = derivatives.hessian_certificate
            response = derivatives.response
    elif reason == "stationary" and not terminal_evidence.estimated_names:
        # Every estimated smoothing parameter is on a validated exact face.
        gradient, certificate, projected_norm = {}, {}, 0.0
    return DistributionalEFSResult(
        config=config,
        initial_lambdas=initial_lambdas,
        lambdas=lambdas,
        initial_objective=initial_objective,
        objective=objective,
        converged=converged,
        convergence_reason=reason,
        terminal_raw_max_log_step=terminal_evidence.maximum,
        unresolved_upper_bound=terminal_evidence.unresolved_upper_bound,
        iterations=len(history),
        history=tuple(history),
        coefficient_fits=tuple(coefficient_fits),
        terminal_fit_index=terminal_fit_index,
        terminal_endpoint_directions=(
            {} if terminal_endpoint_directions is None else terminal_endpoint_directions
        ),
        terminal_gradient=gradient,
        terminal_gradient_certificate=certificate,
        terminal_raw_log_steps=(
            {
                name: (
                    terminal_evidence.update.raw_log_steps[name]
                    if name in terminal_evidence.estimated_names
                    else 0.0
                )
                for name in lambdas
            }
            if terminal_evidence.update is not None and terminal_evidence.estimated_names
            else None
        ),
        terminal_projected_gradient_norm=projected_norm,
        smoothing_hessian=hessian,
        smoothing_hessian_certificate=hessian_certificate,
        smoothing_response=response,
        newton_iterations=sum(item.stage == "newton" for item in history),
        bfgs_fallback_iterations=sum(item.step_source == "bfgs" for item in history),
        beyond_cap_components=tuple(beyond_cap_components),
        efs_stop_gradient=stop_slope.gradient,
        efs_stop_gradient_certificate=stop_slope.certificate,
        efs_stop_gradient_withheld=stop_slope.withheld,
        held_slopes=layout.held_slopes,
        held_bend=layout.held_bend,
        lost=layout.lost,
        informed=layout.informed,
    )


# The plateau finish's bar as a fraction of the plateau's stationarity tolerance.
_FINISH_TOLERANCE = 0.1
# Maximum Newton iterations for a plateau finish without held coefficients; past this count
# the exact gradient has no quick descent and the fit keeps its plateau. Held coefficients
# defer fine steps under ``_HELD_IN_A_ROUND`` to the finish and are not capped here.
_FINISH_ITERATIONS = 16


# Minimum held-coefficient step (in local standard errors) taken inside a Fellner--Schall round.
_HELD_IN_A_ROUND = 1.0
# Maximum half squared Newton decrement (predicted criterion fall) to hand a held-scale search
# to the finish early (Boyd and Vandenberghe 2004, secs. 9.5.1 and 9.6).
_NEAR = 1.0 / 32.0
# Maximum linear-predictor change below which the final tilted refit is treated as unchanged.
_SAME_PREDICTORS = 1e-5


class _OuterMode(NamedTuple):
    """What a search mode (``DistributionalEFSConfig.outer``) does beside its rounds."""

    has_endgame: bool  # a Newton endgame on the exact gradient can take the search
    # Fellner--Schall has no exact-gradient test, and its plateau can leave V several
    # stationarity bars short, so ``"efs+finish"`` ends a practical plateau with Wood,
    # Pya and Saefken's (2016) Newton iteration on the components off the active face.
    # A finish that cannot reach stationarity leaves the fit at its plateau.
    finishes_plateau: bool
    hands_off: bool  # the rounds hand the search to the endgame where it takes over
    stationary: bool  # the search ends only where the exact gradient is stationary


_OUTER_MODES = {
    #                            has_endgame  finishes_plateau  hands_off  stationary
    "efs":            _OuterMode(False,       False,            False,     False),
    "efs+finish":     _OuterMode(True,        True,             False,     False),
    "efs+newton":     _OuterMode(True,        False,            True,      False),
    "efs+stationary": _OuterMode(True,        False,            True,      True),
}  # fmt: skip


def _endgame_config(config: DistributionalEFSConfig) -> DistributionalEFSConfig:
    """The config the Newton endgame runs on.

    ``"efs+finish"`` finishes a plateau on the exact gradient, an order tighter
    than the plateau's own bar, and sets aside a finish that is not stationary. The
    other schedules publish whatever state their endgame ends at, so that endgame
    takes the exact Hessian's path.
    """
    if not _OUTER_MODES[config.outer].finishes_plateau:
        return replace(config, newton_hessian="exact")
    return replace(config, outer="efs+newton", tolerance=_FINISH_TOLERANCE * config.tolerance)


class _Trial(NamedTuple):
    """One trial fit of a round whose objective could be judged."""

    fit: DenseSolverResult
    fit_index: int
    lambdas: Mapping[str, float]
    log_steps: Mapping[str, float]
    objective: float


@dataclass(slots=True)
class _Round:
    """One Fellner--Schall round as it is tried: the history row it becomes.

    The proposed point is the plain update's until a trial at another point (the
    bound, or the accelerator's) is accepted. A round with no accepted trial
    leaves the accepted state where it was.
    """

    iteration: int
    update: EFSUpdateResult
    max_proposed_step: float
    # Held-coefficient start shift from the accepted fit, and backtracking scale applied to it.
    shift: NDArray[np.float64] | float = 0.0
    shift_scale: float = 1.0
    proposed_lambdas: Mapping[str, float] = field(default_factory=dict)
    proposed_log_steps: Mapping[str, float] = field(default_factory=dict)
    quadratic_forms: Mapping[str, float] = field(default_factory=dict)
    trace_terms: Mapping[str, float] = field(default_factory=dict)
    endpoint_names: tuple[str, ...] = ()
    acceleration_outcome: EFSAccelerationOutcome = "disabled"
    acceleration_refusal_reason: AccelerationRefusalReason | None = None
    accelerated: MultisecantProposal | None = None
    provenance: tuple[object, ...] | None = None
    accelerated_fit_index: int | None = None
    fit_indices: list[int] = field(default_factory=list)
    tolerances: list[float] = field(default_factory=list)
    any_converged_trial: bool = False
    plateau_eligible: bool = True
    raw_backtracks: int = 0
    accepted: _Trial | None = None
    endpoint_evidence: _FreshRawEvidence | None = None  # an accepted endpoint trial's
    # What the accepted trial moved; a rejected round's row moves nothing.
    objective_change: float = 0.0
    max_accepted_step: float = 0.0
    ordinary_step: float = 0.0  # the largest step of the components not taken to a bound
    kept_subspace: bool = True  # the accepted fit retains the subspace of the one before

    def accept_as_proposed(self, trial: _Trial, names: tuple[str, ...]) -> None:
        """Accept a trial made away from the plain update: its point is the one proposed."""
        self.accepted = trial
        self.proposed_lambdas = trial.lambdas
        self.proposed_log_steps = trial.log_steps
        self.max_proposed_step = max((abs(trial.log_steps[name]) for name in names), default=0.0)

    def row(self, before: EndgameState) -> DistributionalEFSIteration:
        """The round's history row, built from the accepted state it started at."""
        trial = self.accepted
        return DistributionalEFSIteration(
            iteration=self.iteration,
            source_fit_index=before.terminal_fit_index,
            lambdas_before=before.lambdas,
            proposed_lambdas=self.proposed_lambdas,
            lambdas_after=before.lambdas if trial is None else trial.lambdas,
            proposed_log_steps=self.proposed_log_steps,
            accepted_log_steps=(
                {name: 0.0 for name in before.lambdas} if trial is None else trial.log_steps
            ),
            quadratic_forms=self.quadratic_forms,
            trace_terms=self.trace_terms,
            objective_before=before.objective,
            objective_after=before.objective if trial is None else trial.objective,
            objective_relative_change=self.objective_change,
            max_proposed_log_step=self.max_proposed_step,
            max_accepted_log_step=self.max_accepted_step,
            accepted=trial is not None,
            acceleration_outcome=self.acceleration_outcome,
            acceleration_refusal_reason=self.acceleration_refusal_reason,
            accelerated_fit_index=self.accelerated_fit_index,
            backtracks=len(self.fit_indices) - 1,
            raw_backtracks=self.raw_backtracks,
            coefficient_fit_indices=tuple(self.fit_indices),
            accepted_fit_index=None if trial is None else trial.fit_index,
            coefficient_tolerances=tuple(self.tolerances),
            update_curvature=before.fit.terminal_curvature,
            accepted_curvature=None if trial is None else trial.fit.terminal_curvature,
            step_source="efs" if self.endpoint_evidence is None else "endpoint",
            endpoint_components=self.endpoint_names,
        )


@dataclass(slots=True)
class _PlateauWindows:
    """The plateau tests' runs over the accepted rounds; a new set or step starts them again."""

    plateau_run: int = 0
    practical_run: int = 0
    plateau_qualified: bool = False
    previous_accepted_step: float = math.inf
    # Consecutive rounds that took the plain update at full length on one retained
    # coefficient subspace, the map whose linear rate Aitken's estimate reads.
    ordinary_run: int = 0


type _AitkenFinish = Literal["available", "running", "spent"]

#: The early finish's lifecycle as (state, event) -> next state. Aitken's estimate
#: starts it once in a search (``hand_off``), and it is spent by its stall
#: (``stall``, which rewinds the search to where the finish started) or by the
#: next Fellner--Schall round (``round``). A round rejected at every length goes to
#: the plateau's finish (``reject``) whenever no early finish is running, and spends
#: Aitken's hand-off: a stall there leaves the round's verdict. A finish that
#: converges ends the search.
_AITKEN_MOVES: Mapping[tuple[_AitkenFinish, str], _AitkenFinish] = MappingProxyType(
    {
        ("available", "hand_off"): "running",
        ("available", "reject"): "spent",
        ("available", "round"): "available",
        ("running", "stall"): "spent",
        ("running", "round"): "spent",
        ("spent", "reject"): "spent",
        ("spent", "round"): "spent",
    }
)


@dataclass(frozen=True, slots=True)
class _SearchMark:
    """Every piece of search state a Newton finish can change, to rewind it whole."""

    state: EndgameState
    coefficient_fits: tuple[DenseSolverResult, ...]
    history_length: int
    newton_budget: int
    endpoint_tried: frozenset[str]
    endpoint_caps: frozenset[str]
    endgame_outcome: NewtonEndgameOutcome | None


# LAML objective margin (one hundredth of a log-likelihood unit) treated as the same
# answer from two starts; keeping the first stops rounding from choosing between them.
_SAME_OBJECTIVE = 0.01
# NEON: The start a family without expected information goes to from one that failed: the one
# GB2LSS declares. On 20 tables of 200 levels with 5 rows each, LogLogisticLSS starts there with a
# REML criterion 65 to 527 lower than from 0.1.
_SECOND_START = 10.0


class _FailedStartError(Exception):
    """NEON: A coefficient fit made before the first accepted round did not converge.

    Its arguments are the search's ``SearchWork`` and whether the start fit itself failed, which
    leaves the search nowhere to go.
    """


def fit_distributional_efs(
    family: DistributionalFamily,
    layout: StackedLayout,
    y: NDArray,
    likelihood_plan: FamilyLikelihoodPlan,
    *,
    lambdas: Mapping[str, float] | None = None,
    solver_config: DenseSolverConfig | None = None,
    efs_config: DistributionalEFSConfig | None = None,
    initial: NDArray | None = None,
    chunk_size: ChunkSize | None = None,
    phase_recorder: FitPhaseRecorder | None = None,
) -> DistributionalEFSResult:
    """Fit smoothing parameters with fresh joint coefficient geometry each iteration.

    When ``has_second_start`` holds, a truncated or censored fit is searched twice:
    first from the fallback start, then from starts and a default search box scaled by
    complete-row expected information. Both searches evaluate the bounded likelihood.
    Neither start is safe alone because the LAML objective can have multiple minima:
    the fallback start is almost unsmoothed on many rows and can stop on a spike where
    rows are few, while the smoother start can stop on a flattened curve as the
    objective levels off at large smoothing parameters. The first answer is kept
    unless the second converges and either lowers the objective by more than
    ``_SAME_OBJECTIVE`` or the first did not converge. The other search's work is
    recorded on the result in ``set_aside``.

    NEON: The fallback start can also leave so little smoothing that a scale or shape runs off on
    rows a level fits by itself, where coefficient fits fail (Wood, Pya and Säfken 2016, sec.
    3.1, outer step 1, asks for starts away from a term's largest degrees of freedom). Where its
    start or first round has such a failed fit, the first search starts again from
    ``_SECOND_START``, and is run from the fallback only if that one does not converge. A start
    fit that failed ends the first search, so there a converged second one is the answer.
    """
    inner_config = DenseSolverConfig() if solver_config is None else solver_config
    outer_config = DistributionalEFSConfig() if efs_config is None else efs_config
    if not isinstance(inner_config, DenseSolverConfig):
        raise TypeError("solver_config must be DenseSolverConfig")
    if not isinstance(outer_config, DistributionalEFSConfig):
        raise TypeError("efs_config must be DistributionalEFSConfig")

    only_scales = layout.held == layout.held_scales != () and not _estimated(layout)

    def searched(
        bounded_as_complete: bool, config: DistributionalEFSConfig = outer_config, leave=False
    ) -> DistributionalEFSResult:
        search = _SmoothingSearch(
            family,
            layout,
            y,
            likelihood_plan,
            inner_config,
            config,
            chunk_size,
            phase_recorder,
        )
        search.leaves_failed_start = leave
        with np.errstate(all="ignore"):  # A scale on zero-scatter rows can underflow towards zero.
            started = only_scales and search.start_from_the_likelihood(lambdas, initial)
        if not started:
            search.fit_start(lambdas, initial, bounded_as_complete)
        return search.run()

    # NEON: The start is the family's own fallback strength, not one scaled by its information.
    fallback = (
        not (lambdas or outer_config.initial_lambda is not None)
        and getattr(family, "starting_lambda", 0.1) < _SECOND_START
        and expected_information_provider(family, likelihood_plan) is None
    )
    first, second, ended = None, None, False
    left: list[SearchWork] = []
    try:
        first = searched(False, leave=fallback and bool(_estimated(layout)))
    except _FailedStartError as failed:
        work, ended = failed.args
        left.append(work)
    if has_second_start(family, layout, likelihood_plan, lambdas, outer_config):
        second = searched(True)
    if first is None and not (ended and second and second.converged):
        first = searched(False, replace(outer_config, initial_lambda=_SECOND_START))
        if not first.converged:
            left.append(SearchWork.of(first))
            first = searched(False)
    if first is None or (
        second
        and second.converged
        and not (first.converged and second.objective >= first.objective - _SAME_OBJECTIVE)
    ):
        first, second = second, first
    assert first is not None  # NEON: A search was left only for another.
    left += [SearchWork.of(second)] if second else []
    return replace(first, set_aside=SearchWork(*map(sum, zip(*left)))) if left else first


class _SmoothingSearch:
    """One smoothing-parameter search, for one call of ``fit_distributional_efs``.

    Its Fellner--Schall rounds, cap and face decisions and Newton endgame share
    the accepted state and the bookkeeping held here.
    """

    def __init__(
        self,
        family: DistributionalFamily,
        layout: StackedLayout,
        y: NDArray,
        likelihood_plan: FamilyLikelihoodPlan,
        inner_config: DenseSolverConfig,
        outer_config: DistributionalEFSConfig,
        chunk_size: ChunkSize | None,
        phase_recorder: FitPhaseRecorder | None,
    ) -> None:
        self.family = family
        self.layout = layout
        self.y = y
        self.likelihood_plan = likelihood_plan
        self.inner_config = inner_config
        self.outer_config = replace(
            outer_config, observations=float(likelihood_plan.weights.likelihood_count)
        )
        # Resolved once, as the rule reads every design of the layout.
        self.chunk_size = None if chunk_size is None else layout_chunk_size(layout, chunk_size)
        self.phase_recorder = phase_recorder
        self.reuse_session = _DenseObservedReuseSession(owns_design=True)
        self.reuse_session.levels = large_effect(
            layout,
            self.reuse_session.pass_factors(),
            chunk_size=chunk_size,
            solver_config=inner_config,
            keeps_history=outer_config.retain_history_rows,
        )
        self.penalty_memo = _PenaltyEvaluationMemo()
        self.endpoint_derivatives = _EndpointDerivativeMemo()
        # ``fit_start`` sets the start (``initial_lambdas``, ``initial_objective``) and the
        # accepted state (``state``, ``estimated_names``, ``history``, ``coefficient_fits``)
        # and ``endgame_config``, which carries the start's lambda units.
        self.mode = _OUTER_MODES[outer_config.outer]
        self.accelerator = (
            WindowedTypeIIAnderson(
                history=outer_config.acceleration_history,
                max_amplification=outer_config.acceleration_max_amplification,
            )
            if outer_config.acceleration == "multisecant"
            else None
        )
        # Under plain Fellner--Schall a cap whose promotion is refused is held as an
        # active bound while the other components move (Burke and Moré 1988), so a cap
        # does not stop them. ``cap_held`` names those caps and ``refused_fit`` is the fit
        # the last refusal judged. Every stop returns the held caps to the evidence, so
        # they are judged again where the other components end; ``caps_final`` records
        # that, and from then on a refusal is the fit's answer.
        self.cap_held: frozenset[str] = frozenset()
        self.refused_fit: DenseSolverResult | None = None
        self.caps_final = False
        # A multiplicative update keeps every iterate interior, as an interior-point method
        # does (Zhou, Hu, Zhou and Lange, arXiv 1509.07426), so a component heading for its
        # upper bound never arrives. One whose working problem falls all the way there is
        # tried at the bound once (``endpoint_tried``), and the objective and the evidence
        # at the bound decide. An accepted trial (``endpoint_caps``) holds its components at
        # their caps like a refused promotion's, so the other components' fits stay off the
        # face and it is assessed once, where they end. That stop is theirs: ``endgame_due``
        # returns a search whose endgame waits on the assessment straight to it, and
        # ``plateau_earned`` keeps a practical plateau through it. The exact gradient in log
        # lambda vanishes at a cap whatever the multiplier of the bound tau = 1/lambda >= 0,
        # which is what decides an optimum on it (Mishchenko, Holmgren and Ronnegard, arXiv
        # 0711.2619, section 4.3), so a stationary endgame hands the caps a trial reached to
        # the assessor (``handed_over``), whose refusal leaves its verdict standing.
        # A round rejected at every length, beside such a cap or not, goes to the
        # finish. It has earned no plateau (``unearned``), so a finish that stalls
        # before another round is accepted leaves the round's verdict.
        self.endpoint_tried: set[str] = set()
        self.endpoint_caps: set[str] = set()
        self.endgame_due = False
        self.handed_over = False
        self.plateau_earned = False
        self.unearned = False
        # The Newton endgame's bookkeeping.  ``endgame_outcome`` is the last run's
        # outcome (its derivatives are the result's terminal gradient and Hessian);
        # ``endgame_stationary`` routes a stationary outcome through the strict stop
        # so an active exact face is revalidated exactly as an EFS stop would;
        # ``pending_cap`` is the cap-pressure outcome the cap decision is deciding;
        # ``beyond_cap`` holds the raised upper bound of every component the
        # bracketed search released above ``maximum_lambda``.
        self.endgame_outcome: NewtonEndgameOutcome | None = None
        self.endgame_stationary = False
        self.pending_cap: NewtonEndgameOutcome | None = None
        self.newton_budget = (
            (
                _FINISH_ITERATIONS
                if self.mode.finishes_plateau and not layout.held
                else outer_config.max_iterations
            )
            if outer_config.max_newton_iterations is None
            else outer_config.max_newton_iterations
        )
        self.beyond_cap: dict[str, float] = {}
        # The objective's fall over the last two accepted Fellner--Schall rounds.
        self.fall = self.previous_fall = math.inf
        self.windows = _PlateauWindows()
        # Fellner--Schall converges linearly near the optimum (Wood and Fasiolo 2017,
        # Theorem 3), so ``"efs+finish"`` hands over once Aitken's estimate of the
        # fall left is within the plateau's bar, before the practical plateau's
        # fitted-parameter test is met. That finish runs once in a search
        # (``_AITKEN_MOVES``) with every arm of its stop at the objective's
        # resolution; a stall leaves the rounds to go on to the plateau.
        self.aitken: _AitkenFinish = "available"
        # The exact gradient a round's descent test took at the accepted fit; the
        # endgame that starts there reuses it as its first pass.
        self.entry: EntryGradient | None = None
        # State for held coefficients (layout.held): post-stop movement flag, cached round shift, and step pace.
        self.held_moved = False
        self.held_shift: tuple[DenseSolverResult, NDArray[np.float64]] | None = None
        self.held_pace = HeldPace(least_held_step(outer_config.stationarity_tolerance))
        # Tilted layout of the accepted fit when held scales were free (``start_from_the_likelihood``),
        # and whether the one-step correction already met the stopping bar.
        self.left: StackedLayout | None = None
        self.settled = False
        self.leaves_failed_start = False

    def _judge_start(self, converged: bool, ended: bool = False) -> None:
        """NEON: Leave a start whose coefficient fit failed before a round was accepted, if asked to."""
        if self.leaves_failed_start and not converged and not self.history:
            inner = sum(fit.iterations for fit in self.coefficient_fits)
            raise _FailedStartError(SearchWork(0, len(self.coefficient_fits), inner), ended)

    def start_from_the_likelihood(
        self, lambdas: Mapping[str, float] | None, initial: NDArray | None
    ) -> bool:
        """Start a scale-only unsmoothed fit with one warm tilted refit from the likelihood mode.

        Both fits leave scales free; the second subtracts the slope and curvature
        of ``0.5 * log|H_bb|`` evaluated at the first. Returns ``False`` when that
        cannot be formed (unestimated scale, failed derivatives or non-convergence),
        falling back to the standard held-scale start.
        """
        self.fit_start(lambdas, initial, free=True)
        fit, held = self.state.fit, self._held_here() if self.state.fit.converged else None
        if held is None:
            return False
        tilted = slopes_left(self.family, self.layout, fit, self.y, self.likelihood_plan, held)
        if tilted.lost is not None:
            return False
        slopes = tuple(np.array(tilted.held_slopes) + held.gradient)
        tilted = replace(tilted, held_slopes=slopes)
        fit = self._tilted_fit(tilted, fit.coefficients + held.directions @ held.step, fit)
        objective = self._objective_of(fit, self.state.lambdas) if fit.converged else None
        if objective is None:
            return False
        objective -= tilted.tilt(fit.coefficients)
        objective -= 0.5 * held_log_determinant(self.layout, fit)
        self.coefficient_fits.append(fit)
        self.state = replace(self.state, fit=fit, objective=objective, terminal_fit_index=1)
        self.entry, self.left = None, tilted
        # Over the step the subtracted determinant slope changes by roughly four times ``change``;
        # require a safety margin of ten times ``change * held.length`` before skipping further steps.
        change = largest_change(self.layout, held.step)
        self.settled = 10.0 * change * held.length <= self.held_pace.least
        return True

    def fit_start(
        self,
        lambdas: Mapping[str, float] | None,
        initial: NDArray | None,
        bounded_as_complete: bool = False,
        free: bool = False,
    ) -> None:
        """Fit the start: its smoothing parameters, coefficients, objective and evidence.

        With ``bounded_as_complete=True``, a truncated or censored plan is read
        as complete rows only for starting smoothing parameters and the search
        box (via ``prepare_distributional_initialization``); the start fit
        itself keeps the bounded likelihood. Each held scale's overall level is
        warmed from a free-scale fit before being held; with ``free=True`` (for
        scale-only fits), that free-scale fit is returned directly.
        """
        with measure_phase(self.phase_recorder, "layout_penalty_assembly"):
            current_lambdas, initial, lambda_units = prepare_distributional_initialization(
                self.family,
                self.layout,
                self.y,
                self.likelihood_plan,
                supplied=lambdas,
                config=self.outer_config,
                solver_config=self.inner_config,
                initial=initial,
                chunk_size=self.chunk_size,
                reuse_session=self.reuse_session,
                phase_recorder=self.phase_recorder,
                bounded_as_complete=bounded_as_complete,
            )
            if lambda_units:
                self.outer_config = replace(self.outer_config, lambda_units=lambda_units)
            initial_penalty = self.layout.penalty_matrix(current_lambdas, self.reuse_session.levels)
        self.initial_lambdas = dict(current_lambdas)
        self.coefficient_fits, self.entry = [], None
        self.history: list[DistributionalEFSIteration] = []
        initial_fit = self._first_fit(initial_penalty, initial, free)
        self._judge_start(initial_fit.converged, ended=True)
        terminal_fit_index = len(self.coefficient_fits) - 1
        current_fit = initial_fit
        current_face: PenaltyFace | None = None
        with measure_phase(self.phase_recorder, "efs_update_backtracking"):
            current_objective = _laplace_objective(
                initial_fit,
                layout=self.layout,
                lambdas=current_lambdas,
                face=current_face,
                objective_tolerance=self.outer_config.objective_tolerance,
                penalty_memo=self.penalty_memo,
            )
            if free:
                current_objective -= 0.5 * held_log_determinant(self.layout, initial_fit)
        self.initial_objective = current_objective
        del initial_fit  # current_fit and history own it until their live window ends.
        with measure_phase(self.phase_recorder, "efs_update_backtracking"):
            terminal_evidence = _fresh_raw_evidence(
                self.layout,
                current_lambdas,
                current_fit,
                self.outer_config,
                face=current_face,
                penalty_memo=self.penalty_memo,
            )
        self.state = EndgameState(
            lambdas=current_lambdas,
            fit=current_fit,
            objective=current_objective,
            face=current_face,
            evidence=terminal_evidence,
            terminal_fit_index=terminal_fit_index,
        )
        self.estimated_names = terminal_evidence.estimated_names
        self.endgame_config = _endgame_config(self.outer_config)

    def _first_fit(
        self, penalty: NDArray, initial: NDArray | None, free: bool
    ) -> DenseSolverResult:
        """Compute the initial coefficient fit, recording each trial in ``self.coefficient_fits``.

        When scales are held, fits once with them free (keeping any non-scale held
        columns fixed). With ``free=True``, returns that fit directly. Otherwise
        reduces each held scale to one level via ``at_one_level`` and refits with
        ``self.layout``; if either fit fails to converge, falls back to a held fit
        from ``initial``.
        """
        layout, scales = self.layout, self.layout.held_scales

        def fitted(layout: StackedLayout, start: NDArray | None) -> DenseSolverResult:
            fit = fit_dense_fixed_lambda(
                self.family,
                layout,
                self.y,
                self.likelihood_plan,
                penalty,
                initial=start,
                config=self.inner_config,
                chunk_size=self.chunk_size,
                phase_recorder=self.phase_recorder,
                _reuse_session=self.reuse_session,
            )
            self.coefficient_fits.append(fit)
            return fit

        if scales:
            beside = tuple(at for at in layout.held if at not in scales)
            fit = fitted(replace(layout, held=beside), initial)
            if free:
                return fit
            if fit.converged:
                rows = self.likelihood_plan.weights.values
                fit = fitted(layout, at_one_level(self.family, layout, fit, initial, rows))
                if fit.converged:
                    return fit
        return fitted(layout, initial)

    def run(self) -> DistributionalEFSResult:
        """Search from the start fit until a phase returns the result."""
        if not self.estimated_names or not self.state.fit.converged:
            while (result := self._unsearched_result()) is None:
                pass
            return result
        while True:
            compact_coefficient_history(
                self.coefficient_fits,
                self.history,
                terminal_fit_index=self.state.terminal_fit_index,
                config=self.outer_config,
            )
            evidence = self.state.evidence
            if evidence.unresolved_upper_bound:
                result = self._decide_caps()
            elif self._stop_earned() or (
                not evidence.working_infinity and evidence.maximum <= self.outer_config.tolerance
            ):
                result = self._strict_stop()
            elif len(self.history) >= self.outer_config.max_iterations:
                result = self._out_of_rounds()
            elif (self.beyond_cap and self.mode.hands_off) or self.held_moved:
                # A component released beyond the cap never meets the FS proposal's box.
                self.held_moved = False
                result = self._run_endgame()
            else:
                result = self._fellner_schall_round()
            if result is not None:
                return result

    def _move_held(self) -> bool:
        """Take one held-coefficient step on the LAML criterion at fixed smoothing parameters.

        Returns ``True`` when the step lowers the criterion and the search should continue
        from the new fit, or ``False`` when the step is below ``held_pace.least`` or rejected.
        """
        held = self._held_here()
        if held is None:
            return False
        length, newton = held.length, held.step
        held = self.held_pace.step(held, held)
        step, slope = held.directions @ held.step, -float(held.gradient @ held.step)
        for halving in range(self.outer_config.max_backtracks + 1):
            if 0.5**halving * length <= self.held_pace.least:
                break
            fit, _, stationary = self._trial_fit(self.state.lambdas, 0.5**halving * step)
            self.coefficient_fits.append(fit)
            # A shifted start that falls back to the accepted fit returns it unchanged;
            # rejecting an unmoved fit avoids repeating the same held step indefinitely.
            moved = stationary and not np.array_equal(fit.coefficients, self.state.fit.coefficients)
            objective = self._objective_of(fit, self.state.lambdas) if moved else None
            if objective is None:
                continue
            trial = _Trial(fit, len(self.coefficient_fits) - 1, self.state.lambdas, {}, objective)
            before, after = rank_matched_objectives(
                self.state.fit, self.state.objective, fit, objective
            )
            # Sufficient decrease (Nocedal and Wright 2006, sec. 3.1): reject gains under 1% of
            # the predicted first-order drop so rounding noise cannot sustain tiny steps.
            if before - after >= 0.01 * 0.5**halving * slope:
                self._take(trial)
                self.held_pace.last = None if halving else (newton, held.step)
                self.held_pace.learn(0.5**halving)
                self.left = None
                self.endgame_due = self.handed_over = self.plateau_earned = False
                self._active_set_changed()
                self.held_moved = bool(
                    self.mode.has_endgame and self.estimated_names and self._endgame_budget() > 0
                )
                return True
        return False

    def _held_here(self) -> HeldStep | None:
        """Return the held-coefficient step at the accepted fit, reusing the endgame's last pass if available."""
        endgame, held = self.endgame_outcome, None
        if endgame is not None and endgame.derivatives is not None:
            if endgame.state.fit is self.state.fit:
                held = endgame.derivatives.held
        if held is None:
            if self.entry is None:
                self.entry = self._derivatives_here()
            held = None if self.entry is None else self.entry.derivatives.held
        return held

    def _derivatives_here(self, want_hessian: bool = False) -> EntryGradient | None:
        """Return a LAML derivative pass at the accepted fit, or ``None`` if it cannot be formed."""
        return entry_gradient(
            self.family,
            self.layout,
            self.y,
            self.likelihood_plan,
            state=self.state,
            config=self.endgame_config,
            phase_recorder=self.phase_recorder,
            reuse_session=self.reuse_session,
            want_hessian=want_hessian,
        )

    def _exact_held(self) -> HeldStep | None:
        """Return the full-Hessian held step when non-scale columns are held, or ``None``."""
        if self.layout.held == self.layout.held_scales:
            return None
        exact = self._derivatives_here(want_hessian=True)
        return None if exact is None else exact.derivatives.held

    def _read_held(self) -> StackedLayout:
        """Record terminal ``slopes_left`` and refit once at the accepted fit to restore held curvature.

        Estimating the held coefficients under their recorded slopes gives the published
        fit their covariance block and lets shape-constrained refits reproduce them,
        moving coefficients by less than the inner tolerance if at all.
        """
        if self.left is not None:
            return self.left
        ended = self.state.fit
        held = self._held_here() if self.layout.held_scales else None
        # Without a likelihood peak the refit would drift; anchor it with the criterion's curvature.
        peakless = lacks_a_peak(self.family, self.layout, ended)
        if peakless:
            held = self._exact_held() or held
        rows = self.y, self.likelihood_plan
        left = slopes_left(self.family, self.layout, ended, *rows, held)
        if held is not None and not peakless and (left.lost is not None or left.held_bend is None):
            # A gradient pass carries only profile curvature for non-scale held columns; form one
            # Hessian pass before leaving a direction unestimated or dropping the bend anchor.
            last = getattr(self.endgame_outcome, "derivatives", None)
            full = last is not None and last.held is held and last.hessian is not None
            if not full and (exact := self._exact_held()) is not None:
                left = slopes_left(self.family, self.layout, ended, *rows, exact)
        fit = self._tilted_fit(left, ended.coefficients)
        if ended.converged and not fit.converged:
            assert fit.eta is not None and ended.eta is not None
            # Near-zero scale on equal-value rows can mask the mean's score under rounding;
            # keep convergence when the refit stays within ``_SAME_PREDICTORS`` of the start.
            if np.max(np.abs(fit.eta - ended.eta)) < _SAME_PREDICTORS:
                fit = replace(fit, converged=True, convergence_reason=ended.convergence_reason)
        self.coefficient_fits[self.state.terminal_fit_index] = fit
        self.state = replace(self.state, fit=fit)
        return left

    def _tilted_fit(
        self,
        layout: StackedLayout,
        start: NDArray[np.float64],
        source: DenseSolverResult | None = None,
    ) -> DenseSolverResult:
        """Refit from ``start`` with held columns free under the tilt recorded in ``layout``."""
        ended = self.state.fit
        return fit_dense_fixed_lambda(
            self.family,
            layout,
            self.y,
            self.likelihood_plan,
            ended.penalty,
            initial=start,
            config=ended.config,
            chunk_size=self.chunk_size,
            phase_recorder=self.phase_recorder,
            coefficient_face=self.state.face,
            _reuse_session=self.reuse_session,
            _reuse_source=source,
        )

    def _held_shift(self) -> NDArray[np.float64]:
        """Return the starting coefficient shift for a round's trial fits from the held step.

        Uses a Newton step on the penalised log-likelihood from the accepted fit (zeroed
        within ``_HELD_IN_A_ROUND`` standard errors so the endgame handles fine steps).
        Without an endgame, or when scales are held, switches to the LAML criterion step
        once inside ``handoff_step``.
        """
        fit = self.state.fit
        if not self.mode.has_endgame or self.layout.held_scales:
            near = self.state.evidence.maximum <= self.outer_config.handoff_step
            if near and (held := self._held_here()) is not None:
                if self.mode.has_endgame and held.length <= _HELD_IN_A_ROUND:
                    return np.zeros(self.layout.n_coefficients)
                return held.directions @ self.held_pace.step(held, held).step
        if self.held_shift is None or self.held_shift[0] is not fit:
            inverse = determinant_inverse(self.layout, fit)
            directions, score, curvature = held_response(self.layout, fit, inverse)
            none = np.zeros((0, len(score)))
            try:
                held = held_step(
                    self.layout, directions, -score, curvature, none, directions[:, :0]
                )
            except np.linalg.LinAlgError:  # No formable held axes; termination reports it.
                return np.zeros(self.layout.n_coefficients)
            shift = held.directions @ held.step * (held.length > _HELD_IN_A_ROUND)
            self.held_shift = fit, shift
        return self.held_shift[1]

    def _unsearched_result(self) -> DistributionalEFSResult | None:
        """End at the start: nothing is estimated, or its coefficient fit did not converge."""
        converged = self.state.fit.converged
        return self._result(
            converged=False if self.estimated_names else converged,
            reason="fixed_only" if converged else "coefficient_not_converged",
        )

    # What every phase reads and writes: evidence, fits, held caps, resets, the result.

    def _evidence_at(
        self,
        lambdas: Mapping[str, float],
        fit: DenseSolverResult,
        memo: _PenaltyEvaluationMemo | None = None,
        held: frozenset[str] | None = None,
    ) -> _FreshRawEvidence:
        """Fresh evidence at one state on the current face, less the caps ``held`` there."""
        with measure_phase(self.phase_recorder, "efs_update_backtracking"):
            return _fresh_raw_evidence(
                self.layout,
                lambdas,
                fit,
                self.outer_config,
                face=self.state.face,
                penalty_memo=memo,
                held=self.cap_held if held is None else held,
                states=self.state.evidence.components,
            )

    def _adopt(self, evidence: _FreshRawEvidence) -> _FreshRawEvidence:
        """Take ``evidence`` as the accepted state's: the caps it holds are the ones still held."""
        self.cap_held = frozenset(evidence.cap_held)
        return evidence

    def _evidence(self, memo: _PenaltyEvaluationMemo | None = None) -> _FreshRawEvidence:
        """The evidence at the accepted state, adopted: the caps it holds stay held."""
        return self._adopt(self._evidence_at(self.state.lambdas, self.state.fit, memo))

    def _hand_over(self) -> None:
        """The accepted fit reads in full, at every entry that holds it: a result publishes arrays.

        The past fits keep no matrices (``compact_coefficient_history``).
        """
        last = self.state.fit
        fit = last.dense()
        self.coefficient_fits[:] = [fit if held is last else held for held in self.coefficient_fits]
        self.state = replace(self.state, fit=fit)

    def _append_fits(self, fits: Sequence[DenseSolverResult]) -> tuple[int, ...]:
        """Append ``fits`` to the search's coefficient fits and return their indices."""
        first = len(self.coefficient_fits)
        self.coefficient_fits.extend(fits)
        return tuple(range(first, len(self.coefficient_fits)))

    def _release_held_caps(self) -> bool:
        """Return the held caps to the evidence; true when one is still pressed outward."""
        if not self.cap_held:
            return False
        self.cap_held = frozenset()
        self.state = replace(self.state, evidence=self._evidence(self.penalty_memo))
        self.caps_final = bool(self.state.evidence.unresolved_upper_bound)
        return self.caps_final

    def _foreign_cap(self) -> bool:
        """Whether a component the search does not hold stands at its cap off the face.

        A face is promoted with every cap in it, so beside such a component the held
        ones cannot be.
        """
        return any(
            self.state.lambdas[name] == self.outer_config.upper(name)
            for name in self.estimated_names
            if name not in self.cap_held
        )

    def _active_set_changed(self, *, held_promoted: bool = False) -> None:
        """A face was promoted or released: the plateau and the endgame's verdict were the old set's.

        ``held_promoted`` is the promotion of caps held while the other components
        reached a practical plateau, which that plateau survives.
        """
        self.plateau_earned = self.plateau_earned and held_promoted
        self.fall = self.previous_fall = math.inf
        self._forget_endgame()  # its derivatives named the old set's components
        self.state = replace(self.state, evidence=self._evidence(self.penalty_memo))
        self.estimated_names = self.state.evidence.estimated_names
        self._restart_windows()

    def _forget_endgame(self) -> None:
        """Drop the endgame's verdict and the cap pressure it reported."""
        self.endgame_outcome = None
        self.endgame_stationary = False
        self.pending_cap = None

    def _restart_windows(self) -> None:
        """Start the plateau windows and the accelerator's secant history again."""
        self.windows = _PlateauWindows()
        if self.accelerator is not None:
            self.accelerator.reset()

    def _result(
        self,
        *,
        converged: bool,
        reason: EFSConvergenceReason,
        terminal_endpoint_directions: Mapping[str, EndpointDirectionEvidence] | None = None,
    ) -> DistributionalEFSResult | None:
        """Return the search result at the accepted state, or ``None`` if held coefficients step further."""
        if converged and self.layout.held and not self.settled:
            bar, left = 2.0 * self.outer_config.score_bar(self.state.objective), self._held_here()
            if left is None:  # Uncomputable criterion gradient cannot certify an optimum.
                converged, reason = False, "derivative_unavailable"
            elif self._move_held():
                return None
            elif left.length**2 > bar and (self._exact_held() or left).length ** 2 > bar:
                # Refused at every step length while predicting a criterion drop (0.5 * length**2)
                # above the stationarity bar under both the gradient pass and full Hessian.
                converged, reason = False, "objective_rejected"
        self._release_held_caps()  # a result names every cap still pressed
        evidence = self.state.evidence
        endgame = self.endgame_outcome
        if converged and self.endgame_stationary:
            # The exact gradient voids a Fellner--Schall cap nomination, including
            # one on evidence refreshed after an exact-face revalidation. That
            # revalidation judged the endgame's own fit, so the derivatives the
            # endgame published are already those of the published fit.
            evidence = replace(evidence, unresolved_upper_bound=())
        # A plain search makes no claim on the exact slope; on a family whose
        # derivatives are exact one pass measures it, for diagnose to disclose.
        stop_slope = (
            fellner_schall_stop_slope(
                self.family,
                self.layout,
                self.y,
                self.likelihood_plan,
                state=self.state,
                config=self.outer_config,
                phase_recorder=self.phase_recorder,
                reuse_session=self.reuse_session,
            )
            if converged
            and not self.mode.has_endgame
            and getattr(getattr(self.family, "capabilities", None), "continuous_curvature", False)
            else StopSlope()
        )
        layout = self._read_held() if self.layout.held else self.layout
        self._hand_over()
        return _efs_result(
            layout=layout,
            config=self.outer_config,
            initial_lambdas=self.initial_lambdas,
            lambdas=self.state.lambdas,
            initial_objective=self.initial_objective,
            objective=self.state.objective,
            converged=converged,
            reason=reason,
            terminal_evidence=evidence,
            history=self.history,
            coefficient_fits=self.coefficient_fits,
            terminal_fit_index=self.state.terminal_fit_index,
            terminal_endpoint_directions=terminal_endpoint_directions,
            endgame=endgame,
            beyond_cap_components=tuple(
                name for name in self.state.lambdas if name in self.beyond_cap
            ),
            stop_slope=stop_slope,
        )

    # When a cap is pressed outward.

    def _decide_caps(self) -> DistributionalEFSResult | None:
        """A cap is pressed outward: promote it to an exact face, or answer for the refusal."""
        if (len(self.history) >= self.outer_config.max_iterations and not self.plateau_earned) or (
            self.caps_final and self.state.fit is self.refused_fit
        ):
            # No round is left, or these caps were refused at this very fit. Held caps
            # no assessment has refused were never judged: the search ran out of rounds.
            # Judging the caps of a plateau already earned is its terminal check, not a
            # search step, so the round limit does not refuse it.
            unjudged = self.caps_final and self.refused_fit is None
            return self._result(
                converged=False, reason="max_iterations" if unjudged else "lambda_cap_unresolved"
            )
        promotion, attempt = self._assess_caps()
        if promotion is None:
            return self._caps_refused(attempt)
        return self._promote(promotion, attempt)

    def _assess_caps(
        self,
    ) -> tuple[_FacePromotion | None, _FaceDirectionAttempt | _JointFaceDirectionAttempt | None]:
        """Assess the pressed caps jointly, or one by one when the joint assessor has no answer."""
        for assess in (_try_joint_exact_face, _try_exact_face):
            promotion, attempt = assess(
                self.family,
                self.layout,
                self.y,
                self.likelihood_plan,
                lambdas=self.state.lambdas,
                current_face=self.state.face,
                current_fit=self.state.fit,
                current_objective=self.state.objective,
                terminal_evidence=self.state.evidence,
                solver_config=self.inner_config,
                efs_config=self.outer_config,
                chunk_size=self.chunk_size,
                phase_recorder=self.phase_recorder,
                _reuse_session=self.reuse_session,
                derivatives=self.endpoint_derivatives,
            )
            if promotion is not None or attempt is not None:
                return promotion, attempt
        return None, None

    def _caps_refused(
        self, attempt: _FaceDirectionAttempt | _JointFaceDirectionAttempt | None
    ) -> DistributionalEFSResult | None:
        """After a refusal: the exact gradient decides first, the caps are held, or the fit ends."""
        if self.handed_over:
            pass  # the endgame's verdict stands, with the refusal recorded
        elif self.mode.has_endgame and self.pending_cap is None:
            if self._endgame_budget() > 0 and self.estimated_names:
                # The FS proposal nominated this cap; the exact gradient decides
                # before a refusal is recorded (these assessment fits are dropped).
                return self._run_endgame()
        elif self.mode.hands_off and self.pending_cap is not None:
            bracket = self._bracket_after_refusal(attempt)
            if isinstance(bracket, BracketRelease):
                self._accept_bracket_release(bracket, attempt)
                self.pending_cap = None
                return self._run_endgame()
            if isinstance(bracket, BracketAttempt):
                self._record_bracket_attempt(bracket)
        self._record_refusal(attempt)
        if self.handed_over:
            self.endpoint_caps.difference_update(self.state.evidence.unresolved_upper_bound)
            self.endgame_due = self.handed_over = False
            self.state = replace(
                self.state, evidence=replace(self.state.evidence, unresolved_upper_bound=())
            )
            return None
        if not self.mode.has_endgame and not self.caps_final:
            self.refused_fit = self.state.fit
            self.cap_held |= frozenset(self.state.evidence.unresolved_upper_bound)
            self.state = replace(self.state, evidence=self._evidence(self.penalty_memo))
            return None
        return self._result(converged=False, reason="lambda_cap_unresolved")

    def _record_refusal(
        self, attempt: _FaceDirectionAttempt | _JointFaceDirectionAttempt | None
    ) -> None:
        """Record a refused assessment that made fits as one history row."""
        if attempt is None or not attempt.assessment_fits:
            return
        assessment_indices = self._append_fits(attempt.assessment_fits)
        if isinstance(attempt, _JointFaceDirectionAttempt):
            component_names = attempt.component_names
            refusal_direction = (
                None
                if attempt.direction is None
                else _indexed_joint_direction(
                    attempt.direction, assessment_indices, attempt.coefficient_tolerance
                )
            )
        else:
            component_names = (self.state.evidence.unresolved_upper_bound[0],)
            refusal_direction = (
                None
                if attempt.check is None
                else _indexed_direction(
                    attempt.check.direction, assessment_indices, attempt.coefficient_tolerance
                )
            )
        self.history.append(
            _face_assessment_refusal_iteration(
                iteration=len(self.history) + 1,
                source_fit_index=self.state.terminal_fit_index,
                coefficient_fit_indices=assessment_indices,
                coefficient_tolerance=attempt.coefficient_tolerance,
                component_names=component_names,
                direction=refusal_direction,
                failure_reason=attempt.failure_reason,
                lambdas=self.state.lambdas,
                objective=self.state.objective,
                evidence=self.state.evidence,
                source_fit=self.state.fit,
            )
        )

    def _promote(
        self,
        promotion: _FacePromotion,
        attempt: _FaceDirectionAttempt | _JointFaceDirectionAttempt | None,
    ) -> DistributionalEFSResult | None:
        """Take the assessed exact face: record the promotion and adopt its fit."""
        source_fit_index = self.state.terminal_fit_index
        assessment_indices = self._append_fits(promotion.assessment_fits)
        self.state = replace(self.state, terminal_fit_index=assessment_indices[-1])
        if attempt is None:
            raise RuntimeError("an accepted exact face requires an authority assessment")
        coefficient_tolerance = attempt.coefficient_tolerance
        indexed_direction = (
            _indexed_joint_direction(promotion.direction, assessment_indices, coefficient_tolerance)
            if isinstance(promotion.direction, JointEndpointDirectionEvidence)
            else _indexed_direction(promotion.direction, assessment_indices, coefficient_tolerance)
        )
        promotion = replace(promotion, direction=indexed_direction)
        self.history.append(
            _face_transition_iteration(
                iteration=len(self.history) + 1,
                source_fit_index=source_fit_index,
                accepted_fit_index=self.state.terminal_fit_index,
                coefficient_fit_indices=assessment_indices,
                lambdas=self.state.lambdas,
                objective_before=self.state.objective,
                promotion=promotion,
                evidence=self.state.evidence,
                coefficient_tolerance=coefficient_tolerance,
                source_fit=self.state.fit,
            )
        )
        self.state = replace(
            self.state, face=promotion.face, fit=promotion.fit, objective=promotion.objective
        )
        self._active_set_changed(held_promoted=True)
        resume = self.endgame_due and bool(self.estimated_names)
        # A stationary verdict whose handed caps were all that was left to estimate
        # stands: there is no gradient to take again.
        self.endgame_stationary = self.handed_over and not self.estimated_names
        self.endgame_due = self.handed_over = False
        if resume:
            return self._run_endgame()
        return None

    def _bracket_after_refusal(
        self, attempt: _FaceDirectionAttempt | _JointFaceDirectionAttempt | None
    ) -> BracketRelease | BracketAttempt | None:
        """Search beyond the cap for the first refused component with a finite verdict."""
        if attempt is None or self.pending_cap is None or self.pending_cap.derivatives is None:
            return None
        directions: dict[str, EndpointDirectionEvidence] = {}
        if isinstance(attempt, _JointFaceDirectionAttempt):
            if attempt.direction is not None:
                directions = dict(attempt.direction.component_directions)
        elif attempt.check is not None:
            directions = {self.state.evidence.unresolved_upper_bound[0]: attempt.check.direction}
        for name, direction in directions.items():
            if direction.decision != "finite":
                continue
            found = bracket_refused_component(
                self.family,
                self.layout,
                self.y,
                self.likelihood_plan,
                name=name,
                endpoint_derivative=float(direction.analytic_derivative),
                pending=self.pending_cap,
                state=self.state,
                solver_config=self.inner_config,
                efs_config=self.outer_config,
                chunk_size=self.chunk_size,
                phase_recorder=self.phase_recorder,
                reuse_session=self.reuse_session,
                penalty_memo=self.penalty_memo,
            )
            if found is not None:
                return found
        return None

    def _accept_bracket_release(
        self,
        release: BracketRelease,
        attempt: _FaceDirectionAttempt | _JointFaceDirectionAttempt | None,
    ) -> None:
        """Record the released component as one accepted bracket iteration."""
        assert self.pending_cap is not None and self.pending_cap.derivatives is not None
        assessment_fits = () if attempt is None else tuple(attempt.assessment_fits)
        indices = self._append_fits((*assessment_fits, *release.fits))
        tolerances = (
            *(() if attempt is None else (attempt.coefficient_tolerance,) * len(assessment_fits)),
            *((release.tolerance,) * len(release.fits)),
        )
        evidence = _fresh_raw_evidence(
            self.layout,
            release.lambdas,
            release.fit,
            self.outer_config,
            face=self.state.face,
            penalty_memo=self.penalty_memo,
            states=self.state.evidence.components,
        )
        self.history.append(
            newton_iteration_record(
                iteration=len(self.history) + 1,
                state=self.state,
                proposed_lambdas=release.lambdas,
                lambdas_after=release.lambdas,
                objective_after=release.objective,
                evidence=evidence,
                fit_indices=indices,
                tolerances=tolerances,
                accepted_fit=release.fit,
                step_source="bracket",
                derivatives=self.pending_cap.derivatives,
                projected_gradient_norm=self.pending_cap.projected_gradient_norm or 0.0,
                hessian_certificate=None,
                ridge=None,
                estimated_names=self.estimated_names,
            )
        )
        self.state = replace(
            self.state,
            lambdas=dict(release.lambdas),
            fit=release.fit,
            objective=release.objective,
            terminal_fit_index=indices[-1],
            evidence=evidence,
        )
        self.beyond_cap[release.name] = self.outer_config.conditioning_limit(release.name)

    def _record_bracket_attempt(self, attempt: BracketAttempt) -> None:
        """Record a search that found no root as one rejected bracket iteration."""
        assert self.pending_cap is not None and self.pending_cap.derivatives is not None
        indices = self._append_fits(attempt.fits)
        self.history.append(
            newton_iteration_record(
                iteration=len(self.history) + 1,
                state=self.state,
                proposed_lambdas=self.state.lambdas,
                lambdas_after=self.state.lambdas,
                objective_after=self.state.objective,
                evidence=self.state.evidence,
                fit_indices=indices,
                tolerances=(attempt.tolerance,) * len(indices),
                accepted_fit=None,
                step_source="bracket",
                derivatives=self.pending_cap.derivatives,
                projected_gradient_norm=self.pending_cap.projected_gradient_norm or 0.0,
                hessian_certificate=None,
                ridge=None,
                estimated_names=self.estimated_names,
            )
        )

    # When the free components have stopped, or no round is left.

    def _stop_earned(self) -> bool:
        """Whether a stationary endgame or an earned plateau has stopped the search."""
        return self.endgame_stationary or self.plateau_earned

    def _strict_stop(self) -> DistributionalEFSResult | None:
        """The free components have stopped: judge held caps, hand off, revalidate the face."""
        if self.cap_held:
            # The free terms have stopped: judge the stop again with the caps in it.
            self._release_held_caps()
            return None
        if self._stop_hands_off():
            return self._run_endgame()
        face = self.state.face
        if face is None:
            return self._converged({})
        revalidation_events = 1 if len(face.component_names) > 1 else len(face.component_names)
        # Revalidating the face of a stationary endgame or an earned plateau is
        # its terminal check, not a search step, so the iteration budget does not
        # refuse it.
        if (
            not self._stop_earned()
            and len(self.history) + revalidation_events > self.outer_config.max_iterations
        ):
            return self._result(converged=False, reason="max_iterations")
        if len(face.component_names) > 1:
            return self._revalidate_joint_face(face)
        return self._revalidate_scalar_face(face)

    def _stop_hands_off(self) -> bool:
        """Whether the stop goes to the endgame, whose exact gradient has not judged it."""
        return bool(
            not self.endgame_stationary
            and self.estimated_names
            and (self.mode.stationary or self._endgame_budget() > 0)
            and should_hand_off(
                "objective_plateau" if self.windows.plateau_qualified else "lambda_change",
                max_accepted_step=0.0,
                iterations=len(self.history),
                config=self.outer_config,
            )
        )

    def _revalidate_joint_face(self, face: PenaltyFace) -> DistributionalEFSResult | None:
        """Keep a joint face whose direction is still its endpoint's, or release it."""
        authority_config = _face_authority_config(self.inner_config)
        joint_attempt = self._assess_joint_face(face, authority_config)
        if _joint_direction_is_endpoint(joint_attempt):
            return self._keep_joint_face(face, joint_attempt)
        return self._retract(*self._joint_retraction(face, joint_attempt, authority_config))

    def _assess_joint_face(
        self, face: PenaltyFace, authority_config: DenseSolverConfig
    ) -> _JointFaceDirectionAttempt:
        """The joint face's direction at the accepted fit, or why it cannot be had."""
        try:
            finite_faces = tuple(
                (
                    name,
                    _optional_penalty_face(
                        self.layout,
                        tuple(item for item in face.component_names if item != name),
                        self.reuse_session,
                    ),
                )
                for name in face.component_names
            )
        except PenaltyFaceError:
            return _JointFaceDirectionAttempt(
                component_names=face.component_names,
                direction=None,
                assessment_fits=(),
                coefficient_tolerance=authority_config.tolerance,
                failure_reason="joint_analytic_unavailable",
            )
        return _assess_joint_face_directions(
            self.family,
            self.layout,
            self.y,
            self.likelihood_plan,
            lambdas=self.state.lambdas,
            component_names=face.component_names,
            joint_face=face,
            finite_faces=finite_faces,
            source_fit=self.state.fit,
            source_objective=self.state.objective,
            endpoint_fit=self.state.fit,
            solver_config=self.inner_config,
            efs_config=self.outer_config,
            chunk_size=self.chunk_size,
            phase_recorder=self.phase_recorder,
            _reuse_session=self.reuse_session,
            derivatives=self.endpoint_derivatives,
        )

    def _keep_joint_face(
        self, face: PenaltyFace, joint_attempt: _JointFaceDirectionAttempt
    ) -> DistributionalEFSResult | None:
        """Keep the joint face at its endpoint fit and record the revalidation."""
        source_fit_index = self.state.terminal_fit_index
        source_fit = self.state.fit
        objective_before = self.state.objective
        assessment_indices = self._append_fits(joint_attempt.assessment_fits)
        self.state = replace(self.state, terminal_fit_index=assessment_indices[0])
        endpoint_fit = joint_attempt.assessment_fits[0]
        direction = joint_attempt.direction
        assert direction is not None
        indexed_direction = _indexed_joint_direction(
            direction, assessment_indices, joint_attempt.coefficient_tolerance
        )
        self.history.append(
            _joint_face_revalidation_iteration(
                iteration=len(self.history) + 1,
                source_fit_index=source_fit_index,
                accepted_fit_index=self.state.terminal_fit_index,
                coefficient_fit_indices=assessment_indices,
                component_names=face.component_names,
                lambdas=self.state.lambdas,
                objective_before=objective_before,
                endpoint_fit=endpoint_fit,
                direction=indexed_direction,
                coefficient_tolerance=joint_attempt.coefficient_tolerance,
                evidence=self.state.evidence,
                source_fit=source_fit,
            )
        )
        self.state = replace(
            self.state, fit=endpoint_fit, objective=indexed_direction.endpoint_objective
        )
        terminal_endpoint_directions = dict(indexed_direction.component_directions)
        self.state = replace(self.state, evidence=self._evidence(self.penalty_memo))
        return self._stop_after_revalidation(terminal_endpoint_directions)

    def _joint_retraction(
        self,
        face: PenaltyFace,
        joint_attempt: _JointFaceDirectionAttempt,
        authority_config: DenseSolverConfig,
    ) -> tuple[_FaceRetraction, tuple[int, ...]]:
        """Refit off a joint face that did not hold: the retraction and its fits' indices."""
        rollback_initial = (
            self.state.fit.coefficients
            if not joint_attempt.assessment_fits
            else joint_attempt.assessment_fits[-1].coefficients
        )
        rollback_fit = _fit_endpoint_authority_stationary(
            self.family,
            self.layout,
            self.y,
            self.likelihood_plan,
            lambdas=self.state.lambdas,
            face=None,
            initial=rollback_initial,
            config=authority_config,
            chunk_size=self.chunk_size,
            phase_recorder=self.phase_recorder,
            _reuse_session=self.reuse_session,
        )
        rollback_objective = _laplace_objective(
            rollback_fit,
            layout=self.layout,
            lambdas=self.state.lambdas,
            face=None,
            objective_tolerance=self.outer_config.objective_tolerance,
            penalty_memo=self.penalty_memo,
        )
        rollback_fits = (*joint_attempt.assessment_fits, rollback_fit)
        assessment_indices = self._append_fits(rollback_fits)
        retraction_direction = joint_attempt.direction
        if retraction_direction is not None:
            retraction_direction = _indexed_joint_direction(
                retraction_direction, assessment_indices[:1], joint_attempt.coefficient_tolerance
            )
        retraction = _FaceRetraction(
            component_names=face.component_names,
            fit=rollback_fit,
            objective=rollback_objective,
            direction=retraction_direction,
            failure_reason=(
                joint_attempt.failure_reason if joint_attempt.assessment_fits else None
            ),
            coefficient_tolerance=joint_attempt.coefficient_tolerance,
            assessment_fits=rollback_fits,
        )
        return retraction, assessment_indices

    def _revalidate_scalar_face(self, face: PenaltyFace) -> DistributionalEFSResult | None:
        """Recheck the face one component at a time; release it where one turns finite."""
        recheck = _recheck_exact_face(
            self.family,
            self.layout,
            self.y,
            self.likelihood_plan,
            lambdas=self.state.lambdas,
            face=face,
            current_fit=self.state.fit,
            current_objective=self.state.objective,
            solver_config=self.inner_config,
            efs_config=self.outer_config,
            chunk_size=self.chunk_size,
            phase_recorder=self.phase_recorder,
            _reuse_session=self.reuse_session,
            derivatives=self.endpoint_derivatives,
            other_caps_stationary=self.endgame_stationary,
        )
        resolved_directions: dict[str, EndpointDirectionEvidence] = {}
        for component_name, check in recheck.checks:
            resolved_directions[component_name] = self._keep_face_component(component_name, check)
        if recheck.retraction is not None:
            return self._retract(*self._scalar_retraction(recheck.retraction))
        return self._stop_after_revalidation(resolved_directions)

    def _keep_face_component(
        self, component_name: str, check: _FaceDirectionCheck
    ) -> EndpointDirectionEvidence:
        """Keep one component on the face at its endpoint fit and record the revalidation."""
        source_fit_index = self.state.terminal_fit_index
        source_fit = self.state.fit
        objective_before = self.state.objective
        assessment_indices = self._append_fits(check.assessment_fits)
        self.state = replace(self.state, terminal_fit_index=assessment_indices[-1])
        direction = _indexed_direction(
            check.direction, assessment_indices, check.coefficient_tolerance
        )
        self.history.append(
            _face_revalidation_iteration(
                iteration=len(self.history) + 1,
                source_fit_index=source_fit_index,
                accepted_fit_index=self.state.terminal_fit_index,
                coefficient_fit_indices=assessment_indices,
                component_name=component_name,
                lambdas=self.state.lambdas,
                objective_before=objective_before,
                check=check,
                direction=direction,
                evidence=self.state.evidence,
                source_fit=source_fit,
            )
        )
        self.state = replace(self.state, fit=check.endpoint_fit, objective=check.endpoint_objective)
        self.state = replace(self.state, evidence=self._evidence(self.penalty_memo))
        return direction

    def _scalar_retraction(
        self, retraction: _FaceRetraction
    ) -> tuple[_FaceRetraction, tuple[int, ...]]:
        """The scalar recheck's retraction, with its fits appended and its direction indexed."""
        assessment_indices = self._append_fits(retraction.assessment_fits)
        if retraction.direction is not None:
            if not isinstance(retraction.direction, EndpointDirectionEvidence):
                raise RuntimeError("scalar revalidation produced joint evidence")
            retraction = replace(
                retraction,
                direction=_indexed_direction(
                    retraction.direction, assessment_indices[:2], retraction.coefficient_tolerance
                ),
            )
        return retraction, assessment_indices

    def _retract(
        self, retraction: _FaceRetraction, assessment_indices: tuple[int, ...]
    ) -> DistributionalEFSResult | None:
        """Leave a face that did not hold; the search goes on if its direction leaves the face."""
        self.history.append(
            _face_retraction_iteration(
                iteration=len(self.history) + 1,
                source_fit_index=self.state.terminal_fit_index,
                accepted_fit_index=assessment_indices[-1],
                coefficient_fit_indices=assessment_indices,
                lambdas=self.state.lambdas,
                objective_before=self.state.objective,
                retraction=retraction,
                evidence=self.state.evidence,
                source_fit=self.state.fit,
            )
        )
        self.state = replace(
            self.state,
            terminal_fit_index=assessment_indices[-1],
            face=None,
            fit=retraction.fit,
            objective=retraction.objective,
        )
        if _direction_leaves_face(retraction.direction):
            self._active_set_changed()
            return None
        self.state = replace(self.state, evidence=self._evidence(self.penalty_memo))
        return self._result(converged=False, reason="endpoint_revalidation_failed")

    def _stop_after_revalidation(
        self, directions: Mapping[str, EndpointDirectionEvidence]
    ) -> DistributionalEFSResult | None:
        """End on the revalidated face, unless its fresh evidence sends the search on."""
        if not self._stop_earned() and (
            self.state.evidence.working_infinity
            or self.state.evidence.maximum > self.outer_config.tolerance
        ):
            return None
        return self._converged(directions)

    def _converged(
        self, directions: Mapping[str, EndpointDirectionEvidence]
    ) -> DistributionalEFSResult | None:
        """The strict stop's converged result, with the directions that kept its face."""
        return self._result(
            converged=True, reason=self._strict_reason(), terminal_endpoint_directions=directions
        )

    def _strict_reason(self) -> EFSConvergenceReason:
        """Why the strict stop converged: an earned plateau, a stationary endgame, or the step."""
        if self.plateau_earned:
            return "practical_plateau"
        if self.endgame_stationary or (
            self.mode.stationary and not self.state.evidence.estimated_names
        ):
            return "stationary"
        return "objective_plateau" if self.windows.plateau_qualified else "lambda_change"

    def _out_of_rounds(self) -> DistributionalEFSResult | None:
        """No round is left: the held caps go back to the evidence and the fit ends."""
        if self._release_held_caps() and self.state.fit is self.refused_fit:
            return None
        # The other components ran out of rounds; the result names the held caps.
        return self._result(converged=False, reason="max_iterations")

    # The Newton endgame: for a component released beyond the cap, and every hand-off.

    def _endgame_budget(self, pending: int = 0) -> int:
        """The endgame iterations left once ``pending`` more rounds are recorded.

        ``max_iterations`` bounds warm-up and endgame together.
        """
        return min(
            self.newton_budget, self.outer_config.max_iterations - len(self.history) - pending
        )

    def _run_endgame(self) -> DistributionalEFSResult | None:
        """Run the endgame from the accepted state; a result ends the fit, ``None`` continues."""
        budget = self._endgame_budget()
        if budget <= 0:
            return self._result(converged=False, reason="max_iterations")
        # A plateau's finish is a few steps, so the held caps are judged first and its
        # exact gradient is taken on the face they belong to. A search handed to the
        # endgame runs it off the face, as it does beside another component's cap, and
        # the gradient decides the caps.
        pause = self.mode.finishes_plateau and not self._foreign_cap()
        self.endgame_due = self._release_held_caps() and pause
        if self.endgame_due:
            self.entry = None  # the caps are judged first, at another fit
            return None
        # An early finish that stalls leaves no trace: the rounds go on from where it
        # started, with the budget and endpoint trials the plateau's finish would have had.
        mark = self._mark() if self.aitken == "running" else None
        outcome, stalled = self._endgame_from_here(budget)
        if stalled and mark is not None:
            self._rewind(mark)
            self._move_aitken("stall")
            return None
        if stalled:
            return self._after_stalled_finish()
        return self._after_endgame(outcome)

    def _move_aitken(self, event: str) -> None:
        """Make the early finish's move ``event``; the only writer of ``aitken``."""
        target = _AITKEN_MOVES.get((self.aitken, event))
        if target is None:
            raise ValueError(f"an early finish {self.aitken} has no {event!r} move")
        self.aitken = target

    def _mark(self) -> _SearchMark:
        return _SearchMark(
            self.state,
            tuple(self.coefficient_fits),
            len(self.history),
            self.newton_budget,
            frozenset(self.endpoint_tried),
            frozenset(self.endpoint_caps),
            self.endgame_outcome,
        )

    def _rewind(self, mark: _SearchMark) -> None:
        self.state = mark.state
        self.coefficient_fits[:] = mark.coefficient_fits
        del self.history[mark.history_length :]
        self.newton_budget = mark.newton_budget
        self.endpoint_tried = set(mark.endpoint_tried)
        self.endpoint_caps = set(mark.endpoint_caps)
        self.endgame_outcome = mark.endgame_outcome

    def _endgame_from_here(self, budget: int) -> tuple[NewtonEndgameOutcome, bool]:
        """Run the endgame from the current state and return ``(outcome, stalled)``.

        A stalled finish that tried any step on the penalty-only Hessian restarts from its
        entry point on the exact Hessian, except on a family with discontinuous curvature
        whose final rejected step already used the exact Hessian. A finish stopped early by
        ``max_iterations`` below its own budget is not treated as stalled and keeps the state
        it reached.
        """
        mark = self._mark()
        entry = mark.state
        outcome = self._endgame_at(entry, budget)
        stalled = self._stalled(outcome, budget)
        # A Newton step (it records its ridge) with no exact Hessian pass is one on the
        # derivative-free Hessian, whatever its row names: it may have landed on a bound,
        # and a refused one still spent the finish's budget.
        retry = stalled and any(
            step.newton_ridge is not None and step.hessian_certificate is None
            for step in self.history[mark.history_length :]
        )
        exact_last = retry and self.history[-1].hessian_certificate is not None
        if exact_last and outcome.kind == "objective_rejected":
            capabilities = getattr(self.family, "capabilities", None)
            retry = getattr(capabilities, "continuous_curvature", True)
        if retry:
            self._rewind(mark)
            outcome = self._endgame_at(entry, budget, exact=True)
            stalled = self._stalled(outcome, budget)
        if stalled:
            # The plateau held where the finish started, not where it stalled, so a
            # finish that cannot reach stationarity leaves the search where it was.
            self.coefficient_fits[:] = mark.coefficient_fits
            del self.history[mark.history_length :]
            outcome = replace(outcome, state=entry, derivatives=None, endpoint_rows=None)
        if outcome.endpoint_rows is not None:
            # Handed to the face's recheck, whose memo owns them from here.
            self.endpoint_derivatives.hold(outcome.state.fit, outcome.endpoint_rows)
            outcome = replace(outcome, endpoint_rows=None)
        self.newton_budget -= outcome.newton_iterations
        self.endpoint_caps.update(outcome.endpoint_components)
        self.endgame_outcome = outcome
        state = outcome.state
        self.state = replace(
            self.state,
            lambdas=dict(state.lambdas),
            fit=state.fit,
            objective=state.objective,
            terminal_fit_index=state.terminal_fit_index,
            evidence=state.evidence,
        )
        return outcome, stalled

    def _stalled(self, outcome: NewtonEndgameOutcome, budget: int) -> bool:
        """Whether a plateau's finish, given ``budget`` iterations, ended short of stationarity."""
        cut = outcome.kind == "max_iterations" and budget < self.newton_budget
        return (
            self.mode.finishes_plateau
            and outcome.kind not in ("stationary", "cap_pressure")
            and not cut
        )

    def _endgame_at(
        self, entry: EndgameState, budget: int, *, exact: bool = False
    ) -> NewtonEndgameOutcome:
        """The Newton endgame from ``entry``, for at most ``budget`` iterations.

        ``exact`` steps on the exact Hessian whatever the schedule's finish steps on.
        """
        config = self._finish_config()
        if exact:
            config = replace(config, newton_hessian="exact")
        return run_newton_endgame(
            self.family,
            self.layout,
            self.y,
            self.likelihood_plan,
            state=entry,
            solver_config=self.inner_config,
            efs_config=config,
            chunk_size=self.chunk_size,
            phase_recorder=self.phase_recorder,
            reuse_session=self.reuse_session,
            history=self.history,
            coefficient_fits=self.coefficient_fits,
            upper_bounds=self.beyond_cap,
            budget=budget,
            cap_tolerance=self.outer_config.tolerance,
            endpoint_trial=self._endpoint_names,
            entry=self._take_entry(),
            penalty_memo=self.penalty_memo,
        )

    def _take_entry(self) -> EntryGradient | None:
        """The descent test's gradient pass, once: its workspace holds the row blocks."""
        entry, self.entry = self.entry, None
        return entry

    def _finish_config(self) -> DistributionalEFSConfig:
        """The finish's config: an early finish stops, on every arm, at the objective's resolution.

        An early finish (one Aitken's estimate started) begins before the plateau,
        farther along a flat direction, where a stop at the plateau finish's bar can
        leave the objective short by more than that bar. A finish started by a
        rejected round, beside a cap, with held coefficients, or with zero
        ``objective_tolerance`` keeps the endgame's own tolerance.
        """
        config = self.endgame_config
        if self.aitken != "running" or self.layout.held:
            return config
        resolution = self.outer_config.objective_tolerance
        return replace(config, tolerance=min(config.tolerance, resolution or config.tolerance))

    def _after_stalled_finish(self) -> DistributionalEFSResult | None:
        """A plateau's finish stalled: the plateau stands, or the search goes on.

        One a rejected round came to (``unearned``), at once or after the caps it
        held were judged, has no plateau and leaves that round's verdict.
        """
        self.endgame_outcome = None
        if self.unearned:
            return self._result(converged=False, reason="objective_rejected")
        if self.state.face is None and not self.state.evidence.unresolved_upper_bound:
            return self._result(converged=True, reason="practical_plateau")
        # Only the strict stop revalidates a face, and a stall decides nothing about
        # a nominated cap, so both carry on with the finish spent.
        self._resume_fellner_schall()
        return None

    def _after_endgame(self, outcome: NewtonEndgameOutcome) -> DistributionalEFSResult | None:
        """Act on the endgame's verdict: resume, wait on the cap assessment, or end."""
        if outcome.kind == "derivative_unavailable":
            if self.beyond_cap or self.mode.stationary:
                # EFS proposals use the original finite box and cannot safely
                # continue from a component released above that box.
                self.endgame_outcome = None
                return self._result(converged=False, reason="derivative_unavailable")
            self._resume_fellner_schall()
            return None
        if outcome.kind == "stationary":
            # The exact gradient is the authority now: no component is at the cap
            # with an outward gradient, so a Fellner--Schall nomination is void,
            # but for the caps handed to the assessor.
            self.endgame_stationary = True
            self.pending_cap = None
            handed = self._handed_caps()
            self.endgame_due = self.handed_over = bool(handed)
            self.state = replace(
                self.state, evidence=replace(self.state.evidence, unresolved_upper_bound=handed)
            )
            return None
        if outcome.kind == "cap_pressure":
            self.pending_cap = outcome
            self.endgame_due = True  # the endgame goes on from a face promoted for this pressure
            nominated = set(self.state.evidence.unresolved_upper_bound) | set(outcome.cap_pressure)
            self.state = replace(
                self.state,
                evidence=replace(
                    self.state.evidence,
                    unresolved_upper_bound=tuple(
                        name for name in self.state.lambdas if name in nominated
                    ),
                ),
            )
            return None
        return self._result(converged=False, reason=outcome.kind)

    def _handed_caps(self) -> tuple[str, ...]:
        """The caps a stationary endgame hands to the face assessor.

        They are the pressed caps an endpoint trial reached, where the endgame's
        budget is left to take the gradient on their face, and no other component
        stands at its cap, beside which none could be promoted. ``max_iterations``
        only stops the search: a search it stops before the caps are judged ends
        unconverged at the limit.
        """
        pressed = self.state.evidence.unresolved_upper_bound
        capped = [
            name
            for name in self.estimated_names
            if self.state.lambdas[name] == self.outer_config.upper(name)
        ]
        if (
            not pressed
            or any(name not in self.endpoint_caps or name not in pressed for name in capped)
            or self.newton_budget <= 0
        ):
            return ()
        return pressed

    def _resume_fellner_schall(self) -> None:
        """Keep the accepted fit; drop what cannot describe the next EFS step.

        Disabling handoff bounds the recovery by the ordinary outer budget.
        """
        self._forget_endgame()
        self.newton_budget = 0
        self._restart_windows()

    # Otherwise: one Fellner--Schall round.

    def _fellner_schall_round(self) -> DistributionalEFSResult | None:
        """One round: propose, try the bound, the accelerated point and shorter steps."""
        self._move_aitken("round")
        round_ = self._propose()
        if round_.endpoint_names:
            self._try_endpoint(round_)
        if round_.accelerated is not None:
            self._try_accelerated(round_, round_.accelerated)
        if round_.accepted is None:
            self._backtrack(round_)
        trial = round_.accepted
        if trial is None:
            return self._rejected_round(round_)
        before = self.state.fit
        self._adopt_round(round_, trial)
        self._count_plateau(round_, before)
        return self._stop_or_hand_off(round_)

    def _propose(self) -> _Round:
        """The plain proposal at the accepted fit, the accelerator's, and the bounds to try."""
        with measure_phase(self.phase_recorder, "efs_update_backtracking"):
            update = self.state.evidence.update
            if update is None:
                raise RuntimeError("estimated smoothing components require a raw EFS update")
            max_proposed_step = _maximum_step(update, self.estimated_names)
        round_ = _Round(len(self.history) + 1, update, max_proposed_step)
        if self.layout.held:
            round_.shift = self._held_shift()
        if self.accelerator is not None:
            self._propose_acceleration(round_, self.accelerator)
        lambdas = self.state.lambdas
        round_.proposed_lambdas = _complete_mapping(lambdas, update.lambdas, missing=lambdas)
        round_.proposed_log_steps = _complete_mapping(lambdas, update.log_steps, missing=0.0)
        round_.quadratic_forms = _complete_mapping(lambdas, update.quadratic_forms, missing=0.0)
        round_.trace_terms = _complete_mapping(lambdas, update.trace_terms, missing=0.0)
        round_.endpoint_names = self._endpoint_names(
            self.state, update.log_steps, self.estimated_names
        )
        return round_

    def _propose_acceleration(self, round_: _Round, accelerator: WindowedTypeIIAnderson) -> None:
        """Give the accelerator the accepted state and take its proposal, or why it has none."""
        update = round_.update
        if not all(update.proposal_kinds[name] == "gfs" for name in self.estimated_names):
            accelerator.reset()
            round_.acceleration_outcome = "refused"
            round_.acceleration_refusal_reason = "non_gfs_proposal"
            return
        with measure_phase(self.phase_recorder, "efs_update_backtracking"):
            round_.provenance = _acceleration_provenance(self.estimated_names, self.state.fit)
            accelerator.record_accepted(
                log_lambdas=_ordered_log_lambdas(self.state.lambdas, self.estimated_names),
                raw_residual=_ordered_steps(update.raw_log_steps, self.estimated_names),
                provenance=round_.provenance,
            )
            decision = accelerator.propose(
                max_log_step=self.outer_config.max_log_step,
                minimum_log_lambda=np.array(
                    [math.log(self.outer_config.lower(name)) for name in self.estimated_names]
                ),
                maximum_log_lambda=np.array(
                    [math.log(self.outer_config.upper(name)) for name in self.estimated_names]
                ),
            )
        round_.accelerated = decision.proposal
        if decision.proposal is not None:
            return
        if decision.refusal_reason == "warming":
            round_.acceleration_outcome = "warming"
        elif decision.refusal_reason is None:
            raise RuntimeError("multisecant refusal must identify its reason")
        else:
            round_.acceleration_outcome = "refused"
            round_.acceleration_refusal_reason = decision.refusal_reason

    def _endpoint_names(
        self, state: EndgameState, log_steps: Mapping[str, float], names: tuple[str, ...]
    ) -> tuple[str, ...]:
        """The components to try at their bounds beside the step ``log_steps`` from ``state``.

        Each is tried once in a search. The accelerator extrapolates the same
        fixed-point map, so an accelerated search makes no endpoint trial. A
        practical plateau reads the objective, so ``"efs"`` and ``"efs+finish"``
        with one make no trial for a fall within the score bar, unless the step
        itself puts a tail on its bound (``resolved_flat_tails``). A strict stop,
        and the hand-off of the other searches, read the step, which a flat tail
        never shrinks: there every tail is tried.
        """
        if self.accelerator is not None:
            return ()
        flat_tail = state.evidence.flat_tail
        plateau = self.outer_config.practical_convergence and not self.mode.hands_off
        resolution = self.outer_config.score_bar(state.objective) if plateau else -math.inf
        # The steps ``_scaled_proposal`` assigns the bound to.
        arriving = [
            name
            for name in flat_tail
            if log_steps[name]
            >= math.log(self.outer_config.upper(name)) - math.log(state.lambdas[name])
        ]
        tails = resolved_flat_tails(flat_tail, self.endpoint_tried, resolution, arriving)
        chosen = endpoint_trial_names(tails, log_steps, names, self.endpoint_tried)
        self.endpoint_tried.update(chosen)
        return chosen

    def _try_endpoint(self, round_: _Round) -> None:
        """Try the components whose working problem falls to their bounds at those bounds."""
        names = round_.endpoint_names
        with measure_phase(self.phase_recorder, "efs_update_backtracking"):
            lambdas, log_steps = _endpoint_proposal(
                self.state.lambdas,
                round_.update.log_steps,
                self.estimated_names,
                names,
                self.outer_config,
            )
        # Keep held coefficients fixed so this trial judges only the move to box bounds.
        round_.shift_scale = 0.0
        trial = self._trial(round_, lambdas, log_steps)
        if trial is None or not self._no_worse(trial):
            return
        evidence = self._evidence_at(
            lambdas, trial.fit, self.penalty_memo, self.cap_held | frozenset(names)
        )
        if not frozenset(names) <= frozenset(evidence.cap_held):
            return  # A bound overshoots: the evidence there asks for a finite value.
        self.endpoint_caps.update(names)
        round_.endpoint_evidence = evidence
        round_.accept_as_proposed(trial, self.estimated_names)

    def _try_accelerated(self, round_: _Round, proposal: MultisecantProposal) -> None:
        """Try the accelerator's proposal; the accelerator hears when it is not accepted."""
        with measure_phase(self.phase_recorder, "efs_update_backtracking"):
            values = _accelerated_proposal(
                self.state.lambdas,
                self.estimated_names,
                proposal.log_lambdas,
                proposal.log_step,
                self.outer_config,
            )
        if values is None:
            round_.acceleration_outcome = "refused"
            round_.acceleration_refusal_reason = "box_blocked"
            return
        round_.acceleration_outcome = "rejected"
        lambdas, log_steps = values
        trial = self._trial(round_, lambdas, log_steps)
        round_.accelerated_fit_index = round_.fit_indices[-1]  # the fit the trial made
        if (
            trial is None
            or _acceleration_provenance(self.estimated_names, trial.fit) != round_.provenance
        ):
            round_.plateau_eligible = False
        elif self._no_worse(trial):
            round_.acceleration_outcome = "accepted"
            round_.accept_as_proposed(trial, self.estimated_names)
        if round_.accepted is None:
            assert self.accelerator is not None
            self.accelerator.reject()

    def _backtrack(self, round_: _Round) -> None:
        """Try the plain proposal at shorter and shorter steps until one is no worse.

        Once a step is judged worse, the shorter ones are not tried along a
        direction the exact gradient certifies uphill (``_uphill``). The test waits
        for a proposal no bound cut short (``_clipped``): only then are the shorter
        proposals along its direction.
        """
        tested = False
        for raw_backtrack in range(self.outer_config.max_backtracks + 1):
            step_scale = self.outer_config.backtrack_factor**raw_backtrack
            with measure_phase(self.phase_recorder, "efs_update_backtracking"):
                lambdas, log_steps = _scaled_proposal(
                    self.state.lambdas,
                    round_.update.log_steps,
                    self.estimated_names,
                    step_scale,
                    self.outer_config,
                )
            round_.shift_scale = step_scale
            trial = self._trial(round_, lambdas, log_steps)
            round_.raw_backtracks = raw_backtrack
            if trial is None:
                round_.plateau_eligible = False
            elif self._no_worse(trial):
                round_.accepted = trial
                return
            elif not tested and not self._clipped(lambdas):
                tested = True
                if self._uphill(log_steps):
                    return

    def _clipped(self, lambdas: Mapping[str, float]) -> bool:
        """Whether a bound cut a moving coordinate of the proposal ``lambdas`` short.

        ``_scaled_proposal`` clips each coordinate on its own, so a clipped proposal
        points another way than the shorter ones, and its slope does not settle
        theirs. A coordinate already at its bound stays there at every length.
        """
        current, config = self.state.lambdas, self.outer_config
        return any(
            value != current[name] and value in (config.lower(name), config.upper(name))
            for name, value in lambdas.items()
        )

    def _uphill(self, log_steps: Mapping[str, float]) -> bool:
        """Whether the exact gradient certifies ``log_steps`` no descent direction.

        Backtracking makes progress only along a descent direction (Nocedal and
        Wright 2006, sec. 3.1). With the certificates ``c`` bounding the gradient's
        error, the slope is certified non-negative where ``g'd - sum_k c_k |d_k| >= 0``;
        within its error the search goes on with shorter steps, as Shi, Xie, Byrd
        and Nocedal (arXiv 2010.04352, sec. 4.2) do. Where a rejected round hands
        off, an uphill step goes to the exact-gradient endgame at once, which
        starts from this gradient pass. The round is recorded before it hands off,
        so it counts against the budget the endgame needs.
        """
        if not self._rejection_hands_off("objective_rejected", pending=1):
            return False
        entry = entry_gradient(
            self.family,
            self.layout,
            self.y,
            self.likelihood_plan,
            state=self.state,
            config=self.endgame_config,
            phase_recorder=self.phase_recorder,
            reuse_session=self.reuse_session,
        )
        if entry is None:
            return False
        self.entry = entry
        derivatives = entry.derivatives
        steps = np.array([log_steps.get(name, 0.0) for name in derivatives.names])
        slope = float(derivatives.gradient @ steps)
        return slope - float(derivatives.gradient_certificate @ np.abs(steps)) >= 0.0

    def _trial(
        self, round_: _Round, lambdas: Mapping[str, float], log_steps: Mapping[str, float]
    ) -> _Trial | None:
        """Fit one trial state from the accepted fit and record it in the round.

        ``None`` when the fit is not stationary or its objective cannot be
        certified.
        """
        fit, tolerance, stationary = self._trial_fit(lambdas, round_.shift_scale * round_.shift)
        self.coefficient_fits.append(fit)
        fit_index = len(self.coefficient_fits) - 1
        round_.fit_indices.append(fit_index)
        round_.tolerances.append(tolerance)
        round_.any_converged_trial = round_.any_converged_trial or stationary
        self._judge_start(stationary)
        if not stationary:
            return None
        objective = self._objective_of(fit, lambdas)
        if objective is None:
            return None
        return _Trial(fit, fit_index, lambdas, log_steps, objective)

    def _objective_of(self, fit: DenseSolverResult, lambdas: Mapping[str, float]) -> float | None:
        with measure_phase(self.phase_recorder, "efs_update_backtracking"):
            return _trial_laplace_objective(
                fit,
                layout=self.layout,
                lambdas=lambdas,
                face=self.state.face,
                objective_tolerance=self.outer_config.objective_tolerance,
                penalty_memo=self.penalty_memo,
            )

    def _trial_fit(
        self, lambdas: Mapping[str, float], shift: NDArray | float
    ) -> tuple[DenseSolverResult, float, bool]:
        """Fit at ``lambdas`` starting from ``shift`` off the accepted fit, returning ``(fit, tol, stationary)``."""
        initial = self.state.fit.coefficients + shift
        if self.state.face is None:
            tolerance = self.inner_config.tolerance
            fit = _fit_fixed_state(
                self.family,
                self.layout,
                self.y,
                self.likelihood_plan,
                lambdas=lambdas,
                face=None,
                initial=initial,
                config=self.inner_config,
                chunk_size=self.chunk_size,
                phase_recorder=self.phase_recorder,
                _reuse_session=self.reuse_session,
                _reuse_source=self.state.fit,
            )
            return fit, tolerance, fit.converged
        authority_config = _face_authority_config(self.inner_config)
        tolerance = authority_config.tolerance
        fit = _fit_endpoint_authority_stationary(
            self.family,
            self.layout,
            self.y,
            self.likelihood_plan,
            lambdas=lambdas,
            face=self.state.face,
            initial=initial,
            config=authority_config,
            chunk_size=self.chunk_size,
            phase_recorder=self.phase_recorder,
            _reuse_session=self.reuse_session,
            _reuse_source=self.state.fit,
        )
        return (
            fit,
            tolerance,
            fit.converged and _assessment_is_numerically_stationary(fit, tolerance),
        )

    def _no_worse(self, trial: _Trial) -> bool:
        """Whether ``trial``'s objective is no worse than the accepted state's."""
        return _within_ceiling(
            self.state.fit, self.state.objective, trial.fit, trial.objective, self.outer_config
        )

    def _rejected_round(self, round_: _Round) -> DistributionalEFSResult | None:
        """No trial was accepted: record the round, then hand off, judge held caps, or stop."""
        self.history.append(round_.row(self.state))
        self.windows.ordinary_run = 0
        reason: EFSConvergenceReason = (
            "objective_rejected" if round_.any_converged_trial else "coefficient_not_converged"
        )
        # A step rejected at every length leaves Fellner--Schall no way on from this
        # state; under ``"efs+finish"`` the early finish takes it on the exact
        # gradient, and a stall leaves the round's verdict (``unearned``).
        self.unearned = reason == "objective_rejected" and self.mode.finishes_plateau
        if self._rejection_hands_off(reason):
            if self.unearned:
                self._move_aitken("reject")
            return self._run_endgame()
        if self._release_held_caps():
            return None
        return self._result(converged=False, reason=reason)

    def _rejection_hands_off(self, reason: EFSConvergenceReason, pending: int = 0) -> bool:
        """Whether a round rejected for ``reason`` goes to the endgame.

        ``pending`` counts the rounds still to be recorded before it would.
        """
        return self._endgame_budget(pending) > 0 and (
            (reason == "objective_rejected" and self.mode.finishes_plateau)
            or should_hand_off(
                reason,
                max_accepted_step=0.0,
                iterations=len(self.history) + pending,
                config=self.outer_config,
            )
        )

    def _adopt_round(self, round_: _Round, trial: _Trial) -> None:
        """Record the round from the state it started at, then take its trial as the state."""
        names = self.estimated_names
        round_.objective_change = abs(trial.objective - self.state.objective) / (
            1.0 + abs(self.state.objective)
        )
        round_.max_accepted_step = max((abs(trial.log_steps[name]) for name in names), default=0.0)
        # A component taken to its bound has no next step to judge the search by: the
        # hand-off reads the ordinary steps of the others.
        round_.ordinary_step = (
            round_.max_accepted_step
            if round_.endpoint_evidence is None
            else max(
                (abs(trial.log_steps[name]) for name in names if name not in round_.endpoint_names),
                default=0.0,
            )
        )
        round_.kept_subspace = same_retained_subspace(self.state.fit, trial.fit)
        self.history.append(round_.row(self.state))
        self.unearned = False  # a rejected round's verdict lasts until a round is accepted
        self.previous_fall, self.fall = self.fall, self.state.objective - trial.objective
        self._take(trial, round_.endpoint_evidence)
        if self.state.evidence.estimated_names != self.estimated_names:
            raise RuntimeError("estimated smoothing names changed inside one EFS fit")

    def _take(self, trial: _Trial, evidence: _FreshRawEvidence | None = None) -> None:
        """Promote ``trial`` to the accepted state, computing its evidence if ``evidence`` is ``None``."""
        self.entry = None
        self.state = replace(
            self.state,
            lambdas=trial.lambdas,
            fit=trial.fit,
            objective=trial.objective,
            terminal_fit_index=trial.fit_index,
        )
        self.state = replace(
            self.state,
            evidence=self._evidence(self.penalty_memo)
            if evidence is None
            else self._adopt(evidence),
        )

    def _count_plateau(self, round_: _Round, before: DenseSolverResult) -> None:
        """Count the accepted round, which left the fit ``before``, in the plateau windows."""
        config, windows = self.outer_config, self.windows
        # The step test alone is first-order on a harmonic tail, so require both
        # a flat objective and a contracting step before nominating a plateau.
        # The practical policy below accepts its own sustained plateau and keeps
        # the larger strict residual in the result.
        # An unusable trial can force a tiny accepted step while leaving the
        # objective at the longer step unknown. It breaks both windows.
        comparable_flat_step = (
            round_.plateau_eligible and round_.objective_change <= config.plateau_tolerance
        )
        windows.plateau_run = windows.plateau_run + 1 if comparable_flat_step else 0
        ordinary = (
            round_.plateau_eligible
            and round_.kept_subspace
            and round_.endpoint_evidence is None
            and round_.acceleration_outcome != "accepted"
            and round_.raw_backtracks == 0
        )
        windows.ordinary_run = windows.ordinary_run + 1 if ordinary else 0
        windows.plateau_qualified = (
            windows.plateau_run >= config.plateau_iterations
            and round_.max_accepted_step <= windows.previous_accepted_step
        )
        if config.practical_convergence:
            assert self.state.evidence.update is not None
            lower_pressure = _lower_bound_pressure(
                self.state.evidence,
                self.state.lambdas,
                self.state.evidence.update.raw_log_steps,
                config,
            )
            windows.practical_run = (
                windows.practical_run + 1
                if comparable_flat_step
                and round_.max_accepted_step <= windows.previous_accepted_step
                and not lower_pressure
                # Last, as it alone reads the rows.
                and _maximum_relative_natural_parameter_change(before.theta, self.state.fit.theta)
                <= config.practical_parameter_tolerance
                else 0
            )
        windows.previous_accepted_step = (
            round_.max_accepted_step if round_.plateau_eligible else math.inf
        )

    def _outward_plateau(self) -> bool:
        """Whether the objective has settled while a penalty goes on moving outward.

        A finite profile can settle so. Substantial accepted probes are required
        before this policy may preempt the next cap or endpoint decision; the raw
        pressure is retained.
        """
        evidence = self.state.evidence
        return (
            self.outer_config.practical_convergence
            and self.windows.plateau_run >= self.outer_config.plateau_iterations
            and self.state.face is None
            and evidence.maximum > self.outer_config.tolerance
            and evidence.update is not None
            and _practical_outward_window(
                history=self.history,
                coefficient_fits=self.coefficient_fits,
                terminal_raw_log_steps={
                    name: (
                        evidence.update.raw_log_steps[name]
                        if name in evidence.estimated_names
                        else 0.0
                    )
                    for name in self.state.lambdas
                },
                config=self.outer_config,
            )
        )

    def _stop_or_hand_off(self, round_: _Round) -> DistributionalEFSResult | None:
        """After an accepted round: a plateau, a hand-off to the endgame, or another round.

        A practical plateau is an interior stop of the components off the active
        face: while one sits at the cap with outward pressure or is a working
        infinity, an outward plateau stops here and otherwise the top of the loop
        decides (promote an exact face, or refuse with a named reason). A promotion
        restarts the plateau's count. Off the cap, either plateau hands to a finish
        where one is available, so which of the two a fit meets first does not
        decide its outcome.
        """
        config, evidence = self.outer_config, self.state.evidence
        outward = self._outward_plateau()
        practical = outward or self.windows.practical_run >= config.plateau_iterations
        interior = not evidence.unresolved_upper_bound and not evidence.working_infinity
        finishes = self.mode.finishes_plateau and self._endgame_budget() > 0
        if self.mode.stationary and practical:
            return self._run_endgame()
        if outward and not (finishes and interior):
            return self._plateau_result()
        if (
            config.practical_convergence
            # Plain Fellner--Schall has no other exit from a face. A spent finish leaves
            # a face to the strict stop, and a Newton endgame takes it at its hand-off.
            and (self.state.face is None or finishes or not self.mode.has_endgame)
            and practical
            and evidence.maximum > config.tolerance
            and interior
        ):
            if self._endgame_budget() > 0 and (
                finishes
                or should_hand_off(
                    "practical_plateau",
                    max_accepted_step=round_.ordinary_step,
                    iterations=len(self.history),
                    config=config,
                )
            ):
                return self._run_endgame()
            return self._plateau_result()
        if self._aitken_hands_off():
            self._move_aitken("hand_off")
            return self._run_endgame()
        if self._endgame_budget() > 0 and should_hand_off(
            None,
            max_accepted_step=round_.ordinary_step,
            iterations=len(self.history),
            config=config,
        ):
            return self._run_endgame()
        return None

    def _aitken_hands_off(self) -> bool:
        """Whether the fall left, by Aitken's estimate from two ordinary rounds, is within the bar.

        The estimate (``remaining_fall``) is the stop of Boehning et al. (1994) for
        linearly converging sequences, consulted once under the plateau hand-off gates
        (interior, finish budget left). When coefficients are
        held and their round shift is zero inside ``handoff_step``, hands off even
        when ``practical_convergence`` is disabled, requiring ``_newton_is_near()``
        whenever a scale is held. NEON: beside a variance close to zero the cheap Hessian that test
        reads stays indefinite, so the last rounds go to the finish without it.
        """
        config, evidence = self.outer_config, self.state.evidence
        update = evidence.update
        if (
            update is None
            or not self.mode.finishes_plateau
            or self.aitken != "available"
            or self.windows.ordinary_run < 2
            or self._endgame_budget() <= 0
            or evidence.maximum <= config.tolerance
            or evidence.unresolved_upper_bound
            or evidence.working_infinity
        ):
            return False
        if self.layout.held and evidence.maximum <= config.handoff_step:
            # NEON: A search whose rounds would run out keeps the finish its own steps.
            done, last = len(self.history), config.max_iterations - _FINISH_ITERATIONS
            if not np.any(self._held_shift()) and (
                not self.layout.held_scales
                or done >= max(last, _FINISH_ITERATIONS)
                or self._newton_is_near()
            ):
                return True
        if not config.practical_convergence:
            return False
        scale = 1.0 + abs(self.state.objective)
        fall_left = remaining_fall(
            self.fall, self.previous_fall, config.objective_tolerance * scale
        )
        return fall_left <= config.plateau_tolerance * scale

    def _newton_is_near(self) -> bool:
        """Return whether the cheap smoothing Newton step at ``self.entry`` is near its optimum.

        Reuses the gradient and penalty-only Hessian already formed for the held
        scale's step (eliminating held coefficients without third derivatives). True
        only when that Hessian is positive definite as it stands, the step is uncut
        by ``max_log_step``, and half the squared Newton decrement (predicted fall) is
        at most ``_NEAR`` (Boyd and Vandenberghe 2004, secs. 9.5.1 and 9.6).
        """
        if self.entry is None or (held := self.entry.derivatives.held) is None:
            return False
        read = self.entry.derivatives
        gradient = read.gradient + held.response.T @ held.gradient
        hessian, every = read.penalty_hessian - held.reduction, np.ones(len(gradient), np.bool_)
        longest = self.endgame_config.max_log_step
        try:
            step, raised = newton_direction(gradient, hessian, every, max_log_step=longest)
        except np.linalg.LinAlgError:
            return False
        ordinary = raised == 0.0 and np.max(np.abs(step)) < longest
        return bool(ordinary and -0.5 * gradient @ step <= _NEAR)

    def _plateau_result(self) -> DistributionalEFSResult | None:
        """End at a practical plateau, or go on (``None``).

        A plateau reads one round's change, which a slow steady drift keeps small, so
        a search with an active bound, an exact face or a cap a trial holds for one,
        goes on while its objective is on course to fall further than the plateau's
        tolerance (``remaining_fall``). Either bound asks the same question, so it
        does not matter to the stop when a held cap is promoted. The held caps are
        judged before the plateau stands, but for caps no assessment has refused
        beside another component's cap, where none could be promoted: the result
        names those. A face is revalidated by the strict stop the earned plateau
        goes to.
        """
        ceiling = self.outer_config.plateau_tolerance * (1.0 + abs(self.state.objective))
        resolution = self.outer_config.objective_tolerance * (1.0 + abs(self.state.objective))
        bound = self.state.face is not None or not self.endpoint_caps.isdisjoint(self.cap_held)
        if bound and remaining_fall(self.fall, self.previous_fall, resolution) > ceiling:
            return None
        if (self.refused_fit is not None or not self._foreign_cap()) and self._release_held_caps():
            self.plateau_earned = True
            return None
        if self.state.face is None:
            return self._result(converged=True, reason="practical_plateau")
        self.plateau_earned = not self.cap_held
        return None
