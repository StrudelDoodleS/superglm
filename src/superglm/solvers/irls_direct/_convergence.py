"""The direct IRLS fit's stop rule (``_IRLSDirectConvergence``): one verdict per iteration."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from superglm.solvers.irls_state import (
    _irls_means_settled,
    _irls_objective_relative_change,
    newton_model_decrease,
)
from superglm.solvers.mode_score import has_stagnated, rate_exhausts_budget, stagnation_window

if TYPE_CHECKING:
    from superglm.solvers.irls_direct._fit import _IRLSDirectFit
    from superglm.solvers.mode_score import ModeResidual
    from superglm.solvers.pirls import TerminationReason


def _change_stop_uncertified(fit: _IRLSDirectFit) -> bool:
    """Return whether a damped, domain-truncated, or guard-pinned step still predicts decrease.

    Checked on observed-Newton fits of NB2/log, probit and cloglog
    (``_IRLSDirectCurvaturePolicy.guards_held_rows``) when not under ``fit.clip``,
    on any damped step (``alpha != 1``) of a pair that declares ``newton_self_concordance``,
    and on any iteration where domain or mean-space rejection forced step-halving
    (``fit.domain_guard_rejected`` with ``alpha != 1``).
    """
    domain_rejected = bool(getattr(fit, "domain_guard_rejected", False))
    newton_guarded = bool(
        fit.curvature.observed and fit.curvature.guards_held_rows and fit.clip is None
    )
    damped = fit.decision.alpha != 1.0
    self_concordant = fit.curvature.newton_self_concordance is not None
    if not (newton_guarded or domain_rejected or (damped and self_concordant)):
        return False
    retained, committed, proposal = fit.retained, fit.committed, fit.proposal_state
    if not damped:
        if not newton_guarded or not np.any(
            (retained.eta_unclipped != retained.eta) & (fit.weights > 0.0)
        ):
            return False
    # A change reads the step taken.  A damped step is a fraction of the Newton step
    # (a halving, domain rejection, or ``_search.damped_newton_step``'s, which the row
    # moved furthest sets whatever its weight), so its change can fall below the tolerance
    # far from the mode; and the deviance reads a row past the predictor guard at the guard,
    # flat in its predictor, so a step that leaves rows there can change it by nothing.
    # The quadratic model the step minimised can then still predict more.  That
    # predicted decrease is half the squared Newton decrement, and a stop needs it
    # below the tolerance as the change is (Boyd & Vandenberghe 2004, Convex
    # Optimization, section 9.5.1).
    model = newton_model_decrease(fit.W, committed, proposal, fit.penalty_matvec)
    objective = (
        committed.deviance if committed.penalized_deviance is None else committed.penalized_deviance
    )
    if not (math.isfinite(model) and math.isfinite(objective)):
        return True
    predicted = _irls_objective_relative_change(
        objective=objective - model, previous=objective, objective_scale=fit.objective_merit_scale
    )
    if not predicted < fit.tol:
        return True
    if domain_rejected and damped and fit.convergence in ("coefficients", "mode_score"):
        beta_move = float(
            np.max(
                np.abs(proposal.beta - committed.beta) / np.maximum(1.0, np.abs(proposal.beta)),
                initial=0.0,
            )
        )
        intercept_move = abs(proposal.intercept - committed.intercept) / max(
            1.0, abs(proposal.intercept)
        )
        if not max(beta_move, intercept_move) < fit.tol:
            return True
    return False


def _objective_vanished(fit: _IRLSDirectFit) -> bool:
    """Return whether the penalised objective has fallen to float64 eps on the data's scale.

    True when the penalised objective (the deviance when unpenalised) is at
    most ``eps`` and also at most ``eps`` times the total prior weight.  The
    weight check guards against tiny prior weights whose deviance starts below
    ``eps`` without separation.
    """
    retained, eps = fit.retained, float(np.finfo(np.float64).eps)
    objective = (
        retained.deviance if retained.penalized_deviance is None else retained.penalized_deviance
    )
    return objective <= eps and objective <= eps * float(np.sum(fit.weights))


class _IRLSDirectConvergence:
    """The fit's stop rule: whether an iteration's retained state ends the solve, and why.

    ``judge`` gives one verdict per iteration, each step able to overrule the ones before: the
    fit's ``convergence`` criterion and the step-rejected veto (``_criterion``); the
    binomial/log mean space's judge on the model's own score
    (``_IRLSDirectMeanSpaceOverlay.judge``) when the fit holds the overlay; and a constrained
    fit's inner-QP KKT veto, then the termination reason (``_terminate``). The verdict is
    written to the fit (``converged_this_iter``, ``termination_reason``, ``convergence_value``
    and the rest). The rule keeps the mode score's ratios, last residual and stagnation window,
    and no reference to the fit; it is not pure, as the criterion may switch the fit's curvature
    to Newton steps and the judge may engage the mean space's Newton steps.
    """

    __slots__ = ("stagnation_window", "_mode_ratios", "last_mode_residual", "_means_before")

    def __init__(self, max_iter: int, mode_bar: float) -> None:
        # iterations over which a resolved score must at least halve
        self.stagnation_window = stagnation_window(max_iter, mode_bar)
        # the certificate ratio at every iterate of a mode_score solve, for the
        # stagnation stop
        self._mode_ratios: list[float] = []
        self.last_mode_residual: ModeResidual | None = None
        # Fitted means from the state before the currently committed one.
        self._means_before: NDArray | None = None

    def restart(self) -> None:
        """Forget the mode score's history: the fit's rows changed (``_IRLSDirectClipOverlay``)."""
        self._mode_ratios.clear()
        self.last_mode_residual = None

    def judge(self, fit: _IRLSDirectFit, it: int) -> None:
        """Iteration ``it``'s verdict on the retained state, in the order above."""
        self._criterion(fit, it)
        mean_space = fit.mean_space
        if mean_space is not None:
            mean_space.judge(fit, self.stagnation_window, it)
        self._terminate(fit, it)

    def _criterion(self, fit: _IRLSDirectFit, it: int) -> None:
        """The criterion the fit's ``convergence`` names, then the step-rejected veto.

        - ``"mode_score"``, once a step has set the score's centre: the
          certificate's relative score against the bar, the stagnation stop,
          the Gamma/log switch to Newton steps and the float64 fixed point.
        - ``"coefficients"``, and ``"mode_score"`` on a route that sets no
          centre: the largest relative change in the coefficients and the
          intercept.
        - ``"deviance"``: the relative change in the penalised objective,
          followed by settled fitted means (``_irls_means_settled``).
          Rules excluding zero also require the data deviance to settle.
        """
        convergence, tol, beta = fit.convergence, fit.tol, fit.beta
        intercept, retained, committed = fit.intercept, fit.retained, fit.committed
        beta_prev, intercept_prev = committed.beta, committed.intercept
        step_rejected = fit.step_rejected
        _mode_ratios, _stagnation_window = self._mode_ratios, self.stagnation_window
        _last_mode_residual = self.last_mode_residual
        # a stagnated score ends the loop, so every iteration starts unstagnated
        score_stagnated = False
        dev_rel_change = None
        coef_change = None
        fit.convergence_label = convergence
        fit.convergence_tolerance = tol
        if np.isfinite(fit.dev):
            if convergence == "mode_score" and fit._score_centre is not None:
                # Stop on the certificate's own score (centred coordinates,
                # identified coefficients) once it meets the bar, with no
                # margin.  The step length is only reported.
                coef_change = float(
                    np.max(np.abs(beta - beta_prev) / np.maximum(1.0, np.abs(beta)), initial=0.0)
                )
                residual = fit.mode_residual(
                    beta, intercept, fit.mu, fit.eta, centred_intercept=retained.centred_intercept
                )
                convergence_value = fit.mode_bar * residual.ratio()
                converged_this_iter = residual.ratio() <= 1.0
                _last_mode_residual = residual
                _mode_ratios.append(residual.ratio())
                # A score that stopped contracting is at its limiting accuracy:
                # the solve ends uncertified and the caller discloses it.
                score_stagnated = (
                    not converged_this_iter
                    and residual.resolved
                    and has_stagnated(_mode_ratios, _stagnation_window)
                )
                switched_curvature, curvature = False, fit.curvature
                if (
                    curvature.stagnation_newton_available
                    and not curvature.observed
                    and not converged_this_iter
                    and (
                        score_stagnated
                        or (
                            residual.resolved
                            and rate_exhausts_budget(
                                _mode_ratios, _stagnation_window, it + 1, fit.max_iter
                            )
                        )
                    )
                ):
                    # Fisher scoring near the mode contracts too slowly to meet
                    # the bar in the budget: the rest take Newton steps.
                    curvature.switch_to_newton(fit.recorder)
                    score_stagnated = False
                    switched_curvature = True
                    _mode_ratios.clear()
                if (
                    not converged_this_iter
                    and not switched_curvature
                    and not step_rejected
                    and intercept == intercept_prev
                    and retained.centred_intercept == committed.centred_intercept
                    and np.array_equal(beta, beta_prev)
                ):
                    # A full step that left the state bitwise unchanged is a
                    # float64 fixed point: the step-tolerance stop of Dennis &
                    # Schnabel (1996, section 7.2) at its strictest.  The centred
                    # intercept is compared too, since the raw one can round
                    # still while it moves.  The floors are resolved whatever
                    # the relative score (an exact fit's score scale is itself
                    # rounding); within its floor the score is certified, above
                    # it the fit is published as not converged.
                    residual = fit.mode_residual(
                        beta,
                        intercept,
                        fit.mu,
                        fit.eta,
                        centred_intercept=retained.centred_intercept,
                        resolve_cap=math.inf,
                    )
                    convergence_value = fit.mode_bar * residual.ratio()
                    converged_this_iter = residual.ratio() <= 1.0
                    score_stagnated = not converged_this_iter
                    _last_mode_residual = residual
                    _mode_ratios[-1] = residual.ratio()
            elif convergence in ("coefficients", "mode_score"):
                coef_change = float(
                    np.max(np.abs(beta - beta_prev) / np.maximum(1.0, np.abs(beta)), initial=0.0)
                )
                coef_change = max(
                    coef_change,
                    abs(intercept - intercept_prev) / max(1.0, abs(intercept)),
                )
                convergence_value = coef_change
                converged_this_iter = coef_change < tol
            else:
                objective = (
                    retained.deviance
                    if retained.penalized_deviance is None
                    else retained.penalized_deviance
                )
                # the committed state's objective: the iteration's base
                objective_prev = (
                    committed.deviance
                    if committed.penalized_deviance is None
                    else committed.penalized_deviance
                )
                if np.isfinite(objective_prev):
                    dev_rel_change = _irls_objective_relative_change(
                        objective=objective,
                        previous=objective_prev,
                        objective_scale=fit.objective_merit_scale,
                    )
                    if fit.qp is not None and fit.qp.excludes_origin:
                        # Anchors can force a bend at a smoothing strength chosen for
                        # a straight line. Its unavoidable penalty can dwarf the change
                        # in deviance while the free intercept is still moving.
                        data_change = _irls_objective_relative_change(
                            objective=retained.deviance,
                            previous=committed.deviance,
                            objective_scale=fit.objective_merit_scale,
                        )
                        dev_rel_change = max(dev_rel_change, data_change)
                converged_this_iter = dev_rel_change is not None and dev_rel_change < tol
                if converged_this_iter:
                    means = (retained.mu, committed.mu, self._means_before)
                    converged_this_iter = _irls_means_settled(
                        fit.y, fit.weights, fit.family, means, tol
                    )
                convergence_value = dev_rel_change
        else:
            converged_this_iter = False
            convergence_value = None
        if (
            converged_this_iter
            and not (convergence == "mode_score" and fit._score_centre is not None)
            and _change_stop_uncertified(fit)
        ):
            # a change stop on a damped step, a domain-truncated step, or a pinned row
            # needs the step's model to agree
            converged_this_iter = False
        if (
            converged_this_iter
            and not (convergence == "mode_score" and fit._score_centre is not None)
            and getattr(fit, "representability_guard_rejected", False)
        ):
            # A step damped by the published-predictor representability guard
            # cannot certify convergence on a small objective/coefficient move.
            converged_this_iter = False
            step_rejected = True
            fit.step_rejected = True
        if step_rejected:
            # a rejected step never stops the fit
            converged_this_iter = False
        if (
            fit.pair.starts_on_tail_rows
            and convergence in ("coefficients", "mode_score")
            and not converged_this_iter
            and _objective_vanished(fit)
        ):
            # Under perfect separation there is no finite maximum. Once the
            # penalised objective is at or below eps times the smaller of 1 and
            # the total prior weight, any further drop is at most its own value,
            # at the rounding floor of that scale, while each step still moves
            # the coefficients. A ``coefficients`` solve ends converged (unless
            # the step was rejected); a ``mode_score`` solve ends
            # ``score_stagnated`` so the search sees its mode has no
            # certificate.
            converged_this_iter = convergence == "coefficients" and not step_rejected
            score_stagnated = convergence == "mode_score"
        self._means_before = committed.mu
        fit.dev_rel_change, fit.coef_change = dev_rel_change, coef_change
        fit.convergence_value, fit.converged_this_iter = convergence_value, converged_this_iter
        fit.score_stagnated, self.last_mode_residual = score_stagnated, _last_mode_residual

    def _terminate(self, fit: _IRLSDirectFit, it: int) -> None:
        """The inner QP's KKT veto on a constrained fit, then the termination reason.

        The certificate stands for primal feasibility too: the inner QP
        certifies a solve only where its own feasibility test passes at the
        contract's tolerance, and the line search hands the certificate only to
        the full proposal it solved (``_IRLSDirectQPStep.retained_converged``),
        so a retained state outside ``A beta >= b`` never stops the fit.  The
        state's feasibility still names the reason a fit ends on.
        """
        converged_this_iter, step_rejected = fit.converged_this_iter, fit.step_rejected
        dev, max_iter, qp = fit.dev, fit.max_iter, fit.qp
        constraints_feasible_this_iter = True
        if qp is not None:
            constraints_feasible_this_iter = qp.feasible(fit.beta)
            # Outer stagnation cannot replace the inner QP's KKT certificate;
            # keep iterating while budget remains.
            if not qp.retained_converged:
                converged_this_iter = False

        terminal_constraint_infeasible = bool(
            not constraints_feasible_this_iter
            and (step_rejected or not np.isfinite(dev) or it + 1 == max_iter)
        )
        terminal_constraint_kkt_incomplete = bool(
            qp is not None
            and not qp.retained_converged
            and (step_rejected or not np.isfinite(dev) or it + 1 == max_iter)
        )

        termination_reason: TerminationReason
        if terminal_constraint_infeasible:
            termination_reason = "constraint_infeasible"
        elif step_rejected and qp is not None and qp.restart_after_rejection(fit, it):
            termination_reason = "continue"
        elif terminal_constraint_kkt_incomplete:
            termination_reason = "constraint_kkt_incomplete"
        elif step_rejected:
            termination_reason = "step_rejected"
        elif not np.isfinite(dev):
            termination_reason = "nonfinite_deviance"
        elif converged_this_iter:
            termination_reason = "converged"
        elif fit.score_stagnated:
            termination_reason = "score_stagnated"
        elif it + 1 == max_iter:
            termination_reason = "max_iter"
        else:
            termination_reason = "continue"
        fit.converged_this_iter, fit.termination_reason = converged_this_iter, termination_reason
