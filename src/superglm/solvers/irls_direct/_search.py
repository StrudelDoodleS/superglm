"""The direct IRLS fit's shared line search (``_IRLSDirectTrialSearch``)."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from superglm._family_link import pair_of
from superglm.links import declared_eta_domain
from superglm.solvers.constrained_qp import _homogeneous_feasible_start
from superglm.solvers.irls_direct._qp import _QP_FEASIBILITY_TOL
from superglm.solvers.irls_state import (
    StateInvalid,
    _IRLSState,
    _IRLSStepDecision,
    _link_domain_halving_budget,
    _poisson_sqrt_halving_budget,
    _select_irls_trial,
    _stable_penalized_deviance_delta,
    _state_is_finite,
    interior_start_intercept,
    mean_space_intercept_shift,
    published_predictor_violates,
    published_representability_rows,
    unclipped_binomial_deviance_delta,
)
from superglm.solvers.working_rows import coefficient_initial_intercept

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from superglm.distributions import Distribution
    from superglm.links import Link
    from superglm.solvers.irls_direct._fit import _IRLSDirectFit

# the package's logger: its records keep the name they had when the solver was one module
logger = logging.getLogger(__package__)


def trial_refusal(
    family: Distribution,
    link: Link,
    committed: _IRLSState,
    weights: NDArray,
    other: StateInvalid | None,
    *,
    dm: Any = None,
    offset: NDArray | None = None,
    on_domain_reject: Callable[[], None] | None = None,
    on_representability_reject: Callable[[], None] | None = None,
) -> StateInvalid | None:
    """The line search's refusal of a trial that leaves what the committed state is inside, else ``other``.

    The family's mean space (``FamilyLinkPair.mean_space_violation``) and the link's own
    domain (``FamilyLinkPair.link_domain_violation``) are each convex, so halving from a state
    inside one finds a trial inside it (Nocedal & Wright 2006, section 3.1,
    backtracking with a feasibility test).  A committed state outside one has
    no such guarantee, and that domain is not tested.  ``other`` is the
    route's own refusal, the feasible set or finite observed rows.
    """
    refusal = other
    pair = pair_of(family, link)
    for outside in (pair.mean_space_violation, pair.link_domain_violation):
        if outside is not None and not outside(committed.eta_unclipped, weights):
            if dm is not None and offset is not None:
                refusal = _refuses_published(
                    outside,
                    family,
                    link,
                    dm,
                    offset,
                    weights,
                    refusal,
                    on_domain_reject=on_domain_reject,
                    on_representability_reject=on_representability_reject,
                )
            else:
                refusal = _refuses(outside, weights, refusal, on_domain_reject=on_domain_reject)
    return refusal


def extended_halving_budget(
    fit: _IRLSDirectFit, committed: _IRLSState, proposal: _IRLSState, lowered: Callable | None
) -> Callable[[], int]:
    """The line search's extended halving budget: the Poisson/sqrt rule's, or a lowered start's if larger."""
    max_halving = fit.max_halving
    return lambda: max(
        _poisson_sqrt_halving_budget(
            committed=committed,
            proposal=proposal,
            y=fit.y,
            weights=fit.weights,
            family=fit.family,
            link=fit.link,
            default=max_halving,
        ),
        _link_domain_halving_budget(
            committed=committed,
            proposal=proposal,
            weights=fit.weights,
            family=fit.family,
            link=fit.link,
            default=max_halving,
        ),
        max_halving if lowered is None else lowered(),
    )


def retain_trial(
    fit: _IRLSDirectFit, retained: _IRLSState, decision: _IRLSStepDecision, t0: float
) -> None:
    """Write the retained state's predictor, mean, coefficients and deviance to the fit.

    The trial evaluations, timed from ``t0``, count as deviance time.
    """
    evaluation_elapsed = time.perf_counter() - t0
    fit.recorder.t_deviance += evaluation_elapsed
    fit.recorder.t_deviance_eval += evaluation_elapsed
    fit.eta_unclipped = retained.eta_unclipped
    fit.eta = retained.eta
    fit.mu = retained.mu
    fit.beta = retained.beta.copy()
    fit.intercept, fit.dev = retained.intercept, retained.deviance
    fit.n_halvings, fit.decision, fit.retained = decision.step_halvings, decision, retained


def newton_model_decrease(
    fit: _IRLSDirectFit, committed: _IRLSState, proposal: _IRLSState
) -> float:
    """The decrease of the penalised deviance the iteration's quadratic model predicts for its full step.

    ``Q(eta) - Q(eta_prop)`` for ``Q = sum W (z - eta)^2 + beta' S beta``, the
    working least squares the step minimised: half the squared Newton
    decrement, ``sum W s^2 + d' S d`` for the step's predictor move ``s`` and
    coefficient move ``d``.  ``inf`` where it passes float64's range.
    """
    # The minimiser's identity sums non-negative terms; the difference of the two
    # quadratics cancels where rows past the guard carry large opposed responses.
    step = proposal.eta_unclipped - committed.eta_unclipped
    move = proposal.beta - committed.beta
    with np.errstate(over="ignore", invalid="ignore"):
        try:
            model = math.fsum(fit.W * step * step)
        except OverflowError:  # partial sums of non-negative terms pass float64 only with the total
            return math.inf
        return model + float(move @ fit.penalty_matvec(move))


def damped_newton_step(
    fit: _IRLSDirectFit, committed: _IRLSState, proposal: _IRLSState
) -> tuple[float, float] | None:
    """A Newton step's damped fraction and the decrease it is proved to give, else ``None``.

    Sun & Tran-Dinh (2019, Math. Program. 178(1), Theorem 2 for order 2):
    with ``|l_i'''| <= M l_i''`` on every row, the fraction ``ln(1 + b) / b``
    of the Newton step, ``b`` its largest predictor move times ``M``,
    decreases the objective by at least ``lambda^2 ((1 + b) ln(1 + b) - b) /
    b^2``, ``lambda^2`` the squared Newton decrement, from any start: the row
    bound keeps the Hessian within ``e^b`` along the step.  The fraction here
    is the largest at which no positive-weight row's guarded predictor has
    moved more than ``ln(1 + b) / M``, with ``b`` measured from the guarded
    start: their fraction when no row is past the guard, and a row past the
    guard moves the deviance only once back inside.  ``None`` without an ``M``
    (``FamilyLinkPair.newton_self_concordance``), for a proposal without a
    finite move, which the search then refuses as it is, or where the full
    step is the damped one.
    """
    constant = fit.curvature.newton_self_concordance
    if constant is None:
        return None
    rows = fit.weights > 0.0
    start, guarded = committed.eta_unclipped[rows], committed.eta[rows]
    target = proposal.eta_unclipped[rows]
    move = constant * float(np.max(np.abs(target - guarded), initial=0.0))
    if move == 0.0 or not math.isfinite(move):
        return None
    reach = math.log1p(move) / constant
    # the rows whose guarded predictor the full step moves further than ``reach``
    far = np.abs(proposal.eta[rows] - guarded) > reach
    if not np.any(far):
        return None
    with np.errstate(divide="ignore"):
        fraction = float(
            np.min((np.abs(start - guarded)[far] + reach) / np.abs(target - start)[far])
        )
    if not fraction < 1.0:
        return None
    # (1 + b) ln(1 + b) - b, by its series where the difference cancels
    gain = (
        move * move * (0.5 - move / 6.0 + move * move / 12.0)
        if move < 1e-3
        else (1.0 + move) * math.log1p(move) - move
    )
    return fraction, 2.0 * newton_model_decrease(fit, committed, proposal) * gain / (move * move)


def _refuses(
    outside: Callable[[NDArray, NDArray], bool],
    weights: NDArray,
    other: StateInvalid | None,
    *,
    on_domain_reject: Callable[[], None] | None = None,
) -> StateInvalid:
    def invalid(candidate: _IRLSState) -> bool:
        if outside(candidate.eta_unclipped, weights):
            if on_domain_reject is not None:
                on_domain_reject()
            return True
        return other is not None and other(candidate)

    return invalid


def _refuses_published(
    outside: Callable[[NDArray, NDArray], bool],
    family: Distribution,
    link: Link,
    dm: Any,
    offset: NDArray,
    weights: NDArray,
    other: StateInvalid | None,
    *,
    on_domain_reject: Callable[[], None] | None = None,
    on_representability_reject: Callable[[], None] | None = None,
) -> StateInvalid:
    def invalid(candidate: _IRLSState) -> bool:
        if outside(candidate.eta_unclipped, weights):
            if on_domain_reject is not None:
                on_domain_reject()
            return True
        if published_predictor_violates(outside, family, link, dm, offset, weights, candidate):
            if on_representability_reject is not None:
                on_representability_reject()
            return True
        return other is not None and other(candidate)

    return invalid


class _IRLSDirectTrialSearch:
    """The line search of every step without its own: QR, dense, the QP and structured.

    Each iteration evaluates the step's proposal and halves along the segment
    from the committed state (``irls_state._select_irls_trial``) until the
    penalised objective decreases, from a Newton step's damped fraction where its
    full step does not decrease it as much (``damped_newton_step``).  A trial is
    refused, without its deviance counting, when it leaves what the committed state
    keeps:

    - the family's mean space and the link's own domain, while the committed
      state is inside them (this unit's predicates);
    - a constrained fit's feasible set ``A beta >= b``, the feasibility
      contract's predicate (``_IRLSDirectQPStep.feasible``);
    - finite observed rows, on a fit taking Newton steps
      (``_IRLSDirectCurvaturePolicy.observed_rows_invalid``).

    The binomial/log overlay adds its first halving, a lowered start's budget and Newton merit
    (``_IRLSDirectMeanSpaceOverlay.line_search``).  From a shape-infeasible state, recovery
    uses a finite feasible QP proposal or a phase-one point. It raises proposals into the link's
    domain and, from a start inside the mean space, lowers them into it: to the intercept's own
    maximum, else as a start is, with the QP slopes and the predictor formed from the coefficients;
    the overlay certifies later stops.  A proposal still outside is rejected. Only a certified
    full step retains the QP certificate. Rejection restores the initial active set.

    ``search(fit, it)`` writes the retained state and its ``eta``, ``mu`` and
    deviance, ``beta`` and ``intercept``, the decision, ``n_halvings``,
    ``step_rejected`` and ``proposal_state``.  The unit keeps nothing.
    """

    __slots__ = ()

    def search(self, fit: _IRLSDirectFit, it: int) -> None:
        """Iteration ``it``'s line search from the committed state to the step's proposal."""
        beta, intercept, committed = fit.beta, fit.intercept, fit.committed
        qp, newton_score, mean_space = fit.qp, fit.newton_score, fit.mean_space
        y, weights = fit.y, fit.weights
        family, link = fit.family, fit.link
        max_halving, penalty_matvec = fit.max_halving, fit.penalty_matvec
        evaluate_state, recorder = fit.evaluate_state, fit.recorder
        _t0 = time.perf_counter()
        proposal = evaluate_state(
            beta,
            intercept,
            phase="proposal",
            iteration=it + 1,
            alpha=1.0,
            centred_intercept=fit.proposal_centred_intercept,
        )
        trial_cache: dict[float, _IRLSState] = {1.0: proposal}
        trial_directions: tuple[NDArray, float, NDArray] | None = None

        def evaluate_trial(alpha: float) -> _IRLSState:
            nonlocal trial_directions
            if trial_directions is None:
                trial_directions = (
                    proposal.beta - committed.beta,
                    proposal.intercept - committed.intercept,
                    proposal.eta_unclipped - committed.eta_unclipped,
                )
            beta_direction, intercept_direction, eta_direction = trial_directions
            beta_trial = committed.beta + alpha * beta_direction
            intercept_trial = committed.intercept + alpha * intercept_direction
            started = time.perf_counter()
            eta_trial = committed.eta_unclipped + alpha * eta_direction
            recorder.eta_formed(time.perf_counter() - started)
            centred_trial = None
            if committed.centred_intercept is not None and proposal.centred_intercept is not None:
                centred_trial = committed.centred_intercept + alpha * (
                    proposal.centred_intercept - committed.centred_intercept
                )
            candidate = evaluate_state(
                beta_trial,
                intercept_trial,
                phase="line_search_trial",
                iteration=it + 1,
                alpha=alpha,
                eta_unclipped=eta_trial,
                enclosing_proposal_state_id=proposal.state_id,
                centred_intercept=centred_trial,
            )
            trial_cache[alpha] = candidate
            return candidate

        committed_constraints_feasible = True
        proposal_constraints_feasible = True
        curvature = fit.curvature
        constraint_trial_is_invalid = (
            curvature.observed_rows_invalid if curvature.observed else None
        )
        if qp is not None:
            # the feasibility contract, on the QP step's constraint system
            committed_constraints_feasible = qp.feasible(committed.beta)
            proposal_constraints_feasible = qp.feasible(proposal.beta)

            def constraint_trial_is_invalid(candidate: _IRLSState) -> bool:
                return not qp.feasible(candidate.beta)

        domain_rejected = False
        rep_rejected = False

        def mark_domain_rejected() -> None:
            nonlocal domain_rejected
            domain_rejected = True

        def mark_rep_rejected() -> None:
            nonlocal rep_rejected
            rep_rejected = True

        trial_is_invalid = trial_refusal(
            family,
            link,
            committed,
            weights,
            constraint_trial_is_invalid,
            dm=fit.dm,
            offset=fit.offset,
            on_domain_reject=mark_domain_rejected,
            on_representability_reject=mark_rep_rejected,
        )
        # the mean space's hooks (``_IRLSDirectMeanSpaceOverlay.line_search``):
        # its first halving, a lowered start's budget and, under Newton steps,
        # the merit on the model's own deviance
        first_halving = lowered_budget = newton_delta = newton_roundoff = None
        if mean_space is not None:
            first_halving, lowered_budget, newton_delta, newton_roundoff = mean_space.line_search(
                fit, committed, proposal, newton_score
            )

        def trial_deviance_delta(candidate: _IRLSState, base: _IRLSState) -> float | None:
            if newton_delta is not None:
                return newton_delta(candidate, base)
            return unclipped_binomial_deviance_delta(
                family, link, y, weights, candidate.eta_unclipped, base.eta_unclipped
            )

        decision = _select_irls_trial(
            committed=committed,
            proposal=proposal,
            evaluate_state=evaluate_trial,
            invalid_state=trial_is_invalid,
            max_halving=max_halving,
            extended_max_halving=extended_halving_budget(fit, committed, proposal, lowered_budget),
            merit_scale=fit.objective_merit_scale,
            merit_delta=lambda candidate, base: _stable_penalized_deviance_delta(
                candidate,
                base,
                penalty_matvec,
                deviance_delta=trial_deviance_delta(candidate, base),
            ),
            merit_roundoff=newton_roundoff,
            first_halving=first_halving,
            # A Newton step of a self-concordant pair keeps its full step where that
            # decreases the objective as much as its damped fraction is proved to,
            # else takes the damped step and halves from it: each iteration then
            # decreases the objective at least by that proved amount.
            damped_step=damped_newton_step(fit, committed, proposal)
            if curvature.observed
            else None,
        )
        if decision.skipped:
            recorder.count("irls_halvings_skipped", decision.skipped)
        if (
            qp is not None
            and decision.step_rejected
            and not committed_constraints_feasible
            and not (proposal_constraints_feasible and _state_is_finite(proposal))
        ):
            # The QP formed at an infeasible start gave no feasible
            # proposal: the fit restarts from the phase-one point, where
            # each violated block sits at its feasible zero.
            feasible_beta = _homogeneous_feasible_start(
                committed.beta, qp.A_all, qp.b_all, _QP_FEASIBILITY_TOL
            )
            if feasible_beta is not None:
                proposal = evaluate_state(
                    feasible_beta,
                    committed.intercept,
                    phase="proposal",
                    iteration=it + 1,
                    alpha=1.0,
                    centred_intercept=(
                        None
                        if committed.centred_intercept is None
                        else committed.centred_intercept
                        + math.fsum(fit._state_center * (feasible_beta - committed.beta))
                    ),
                )
                trial_cache[1.0] = proposal
                qp.proposal_converged = False
                proposal_constraints_feasible = True
        if (
            qp is not None
            and decision.step_rejected
            and not committed_constraints_feasible
            and proposal_constraints_feasible
            and _state_is_finite(proposal)
        ):
            # The objective comparison is not allowed to prefer an
            # inadmissible state over a finite feasible QP proposal. Once
            # this proposal is committed, convexity of A beta >= b and the
            # invalid-state predicate above preserve feasibility on every
            # subsequent accepted line-search segment.
            pair = pair_of(family, link)
            outside_link_domain = pair.link_domain_violation
            # the mean space holds the proposal when it holds the committed
            # state, as it holds a trial (``trial_refusal``)
            outside_mean_space = pair.mean_space_violation
            if outside_mean_space is not None and outside_mean_space(
                committed.eta_unclipped, weights
            ):
                outside_mean_space = None
            lowered = False
            if any(
                outside is not None and outside(proposal.eta_unclipped, weights)
                for outside in (outside_link_domain, outside_mean_space)
            ):
                # Outside the link's domain, or the mean space the committed
                # state is inside, the proposal is no state of the model. No
                # constraint row holds the intercept, so it is moved: below
                # the mean space's edge to its own likelihood's maximum there,
                # else, or when that state's predictor formed again from its
                # coefficients is still outside, as a start's is.  The state
                # is then not the QP's solution.
                unmoved = proposal

                def moved(raise_by: float) -> _IRLSState:
                    return evaluate_state(
                        unmoved.beta,
                        unmoved.intercept + raise_by,
                        phase="proposal",
                        iteration=it + 1,
                        alpha=1.0,
                        eta_unclipped=(
                            None
                            if outside_mean_space is not None
                            else unmoved.eta_unclipped + raise_by
                        ),
                        centred_intercept=(
                            None
                            if unmoved.centred_intercept is None
                            else unmoved.centred_intercept + raise_by
                        ),
                    )

                raise_by = (
                    None
                    if outside_mean_space is None
                    else mean_space_intercept_shift(y, weights, unmoved.eta_unclipped)
                )
                if raise_by is not None:
                    proposal = moved(raise_by)
                if raise_by is None or not (
                    _state_is_finite(proposal)
                    and not outside_mean_space(proposal.eta_unclipped, weights)
                ):
                    proposal = moved(
                        interior_start_intercept(
                            family,
                            link,
                            unmoved.eta_unclipped,
                            weights,
                            0.0,
                            level=coefficient_initial_intercept(
                                distribution=family, link=link, y=y, sample_weight=weights
                            ),
                        )
                    )
                trial_cache[1.0] = proposal
                qp.proposal_converged = False
                lowered = outside_mean_space is not None
            if outside_mean_space is None or (
                _state_is_finite(proposal)
                and not outside_mean_space(proposal.eta_unclipped, weights)
            ):
                if lowered and mean_space is not None:
                    # the fit's stops are then certified on the model's own score
                    mean_space.repair_lowered = True
                decision = _IRLSStepDecision(
                    alpha=1.0,
                    step_halvings=0,
                    step_rejected=False,
                    trials_attempted=decision.trials_attempted,
                )
                logger.info(
                    "  irls_direct iter=%d: accepted finite feasible constrained "
                    "proposal after objective line search found no admissible trial",
                    it + 1,
                )
            else:
                # One lowering cannot show that no state is inside both the
                # feasible set and the space: the step stays rejected at the
                # committed state, which the fit names by its broken constraint.
                logger.info(
                    "  irls_direct iter=%d: feasible constrained proposal, its intercept "
                    "lowered, is still outside the mean space; step rejected",
                    it + 1,
                )
        retained = committed if decision.step_rejected else trial_cache[decision.alpha]
        if qp is not None:
            # Rejection retains coefficients from the preceding working
            # problem, while damping retains an interpolation.  Neither
            # state is the current H/g solution whose stationarity and
            # dual feasibility the inner QP certified, and a certificate
            # retained from the preceding iteration belongs to other
            # working weights: only a certified full proposal of this
            # iteration's working problem sets the flag.
            qp.retained_converged = bool(
                not decision.step_rejected and decision.alpha == 1.0 and qp.proposal_converged
            )
        retain_trial(fit, retained, decision, _t0)
        step_rejected = decision.step_rejected
        if step_rejected and qp is not None:
            # the rejected proposal's active set belongs to no retained state;
            # the finaliser reads the committed state's binding rows
            qp.active_set = qp.committed_active_set
        if decision.step_halvings and not step_rejected:
            logger.info(
                "  irls_direct iter=%d: accepted step fraction %.5g after %d halvings, dev=%.2e",
                it + 1,
                decision.alpha,
                decision.step_halvings,
                fit.dev,
            )
        fit.proposal_state = proposal
        fit.step_rejected = step_rejected
        nonfinite_rejected = any(
            not _state_is_finite(cand)
            for alpha, cand in trial_cache.items()
            if step_rejected or alpha > decision.alpha
        )
        fit.domain_guard_rejected = bool(domain_rejected or nonfinite_rejected)
        fit.representability_guard_rejected = bool(
            rep_rejected
            or (
                (decision.step_halvings > 0 or step_rejected)
                and declared_eta_domain(link) is not None
                and bool(
                    np.any(
                        published_representability_rows(
                            link,
                            fit.dm,
                            fit.offset,
                            weights,
                            retained.beta,
                            retained.intercept,
                            eta_unclipped=retained.eta_unclipped,
                            centred_intercept=retained.centred_intercept,
                            factor=2.0,
                        )
                    )
                )
            )
        )
