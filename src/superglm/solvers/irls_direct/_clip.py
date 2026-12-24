"""The direct IRLS fit's reading of binomial rows the working clip holds (``_IRLSDirectClipOverlay``)."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from superglm._family_link import pair_of
from superglm.solvers.clip_rows import (
    ClipRows,
    count_held_against,
    exported_working_rows,
    likelihood_deviance,
    likelihood_working_rows,
    note_held_against,
    note_solve,
    published_rows,
    tail_working_rows,
)
from superglm.solvers.irls_state import _irls_objective_relative_change

if TYPE_CHECKING:
    from superglm.solvers.clip_rows import ClipRowsState
    from superglm.solvers.irls_direct._fit import _IRLSDirectFit
    from superglm.solvers.irls_state import _IRLSState
    from superglm.solvers.pirls import TerminationReason
    from superglm.solvers.working_rows import CoefficientWorkingRows

# the loop's own exits: the reasons a held row may rename
_LOOP_EXITS = ("converged", "max_iter", "step_rejected", "score_stagnated")


def _flat_scores_matter(fit: _IRLSDirectFit) -> bool:
    """Whether the likelihood's score on the rows a Newton fit reads flat past the guard could move its stop.

    ``held_rows_guarded`` gives a row held on its outcome's side no score, as the
    deviance reads it, so that deviance has a kink at the guard; the likelihood's
    score there is small per unit of weight, not per unit of frequency weight.  A
    row the last iteration held so, at its start, its proposal or the state it
    kept (a fit can stop on either side of the kink), is read at the retained
    predictor from the likelihood (``tail_working_rows``): its own Newton step
    takes ``score^2 / weight`` off the deviance, and their sum is measured
    against the fit's tolerance as a change is.
    """
    retained = fit.retained
    states = [(fit.working_eta_unclipped, fit.working_eta, fit.working_mu)] + [
        (state.eta_unclipped, state.eta, state.mu)
        for state in (fit.proposal_state, retained)
        if state is not None
    ]
    masks = [fit.curvature.flat_held_rows(*state) for state in states]
    if masks[0] is None:
        return False
    flat = np.logical_or.reduce(masks)
    if not np.any(flat):
        return False
    eta = retained.eta_unclipped[flat]
    weight, response = tail_working_rows(
        fit.link, fit.y[flat], eta, fit.weights[flat], observed=True
    )
    with np.errstate(over="ignore", invalid="ignore"):
        decrease = float(np.sum(weight * (response - eta) ** 2))
    objective = (
        retained.deviance if retained.penalized_deviance is None else retained.penalized_deviance
    )
    change = _irls_objective_relative_change(
        objective=objective - decrease,
        previous=objective,
        objective_scale=fit.objective_merit_scale,
    )
    return not change < fit.tol


class _IRLSDirectClipOverlay:
    """A binomial fit's rows where the working clip holds one, on every route.

    Held (``clip``) when the clip can hold a row against its outcome
    (``FamilyLinkPair.clip_can_hold_against``), else ``None``; it keeps no reference to the fit.
    A logit fit moves to ``likelihood`` in ``__init__`` (``note_solve``) and runs on it from the
    first iteration.  Probit, cloglog and other links start on ``working``, where the overlay does
    nothing until the loop ends so a clear fit is the solver's own bit for bit;
    ``moves_to_likelihood`` then moves to ``likelihood`` to carry on, or ends ``clip_held``.
    Under ``likelihood``, held rows read ``clip_rows.tail_rows`` in their unclipped predictor
    (``deviance`` and ``patched``), while rows inside the guard keep the solver's arithmetic.
    """

    # ``moves_to_likelihood`` counts rows held against their outcome, once.  With any, or
    # with rows a Newton fit read flat whose likelihood score could move its stop
    # (``_flat_scores_matter``), a pair declaring tail rows moves to ``likelihood``; one
    # declaring none, or past float64, ends ``clip_held``.

    __slots__ = (
        "rows",
        "declared",
        "settles",
        "held_against",
        "unfinished",
        "information_underflowed",
    )

    def __init__(
        self, family: object, link: object, shared: ClipRows | None, convergence: str
    ) -> None:
        self.rows = ClipRows() if shared is None else shared
        # A smoothing search reads half log|H| at the mode, which a settled row's
        # predictor still moves by about a half per unit; its solves (``shared``
        # rows or the ``mode_score`` stop) therefore keep every row's exact score.
        self.settles = shared is None and convergence != "mode_score"
        note_solve(self.rows, family, link)
        self.declared = pair_of(family, link).tail_rows
        # rows held against their outcome at the state the working rows' loop ended on
        self.held_against = 0
        # the move to the likelihood's rows came with no iteration left to solve them
        self.unfinished = False
        # the returned rows' total information is too small for float64 to invert (``exported``)
        self.information_underflowed = False

    @property
    def likelihood(self) -> bool:
        return self.rows.state == "likelihood"

    def published(self, fit: _IRLSDirectFit) -> ClipRowsState:
        """Return the label of the returned state (``clip_rows.published_rows``)."""
        return published_rows(
            self.rows, fit.family, fit.link, fit.weights, fit.eta_unclipped, fit.eta, fit.mu
        )

    def deviance(self, fit: _IRLSDirectFit, state: _IRLSState) -> float:
        """A state's deviance with every held row's term read from the likelihood."""
        return likelihood_deviance(
            fit.family,
            fit.link,
            fit.y,
            fit.weights,
            state.eta_unclipped,
            state.eta,
            state.mu,
            state.deviance,
        )

    def patched(
        self,
        fit: _IRLSDirectFit,
        rows: CoefficientWorkingRows,
        eta_unclipped: NDArray,
        eta: NDArray,
        mu: NDArray,
        *,
        observed: bool,
    ) -> CoefficientWorkingRows:
        """``rows`` with every held row's weight and response read from the likelihood.

        A held row's response is about its unclipped predictor
        (``clip_rows.tail_working_rows``), which is every other row's own, so
        ``weights * (response - eta_unclipped)`` is the likelihood's score,
        except on settled rows and where total information underflowed, whose
        response is their own predictor.
        """
        weights, response = likelihood_working_rows(
            fit.family,
            fit.link,
            fit.y,
            fit.weights,
            eta_unclipped,
            eta,
            mu,
            rows.weights,
            rows.response,
            observed=observed,
            settles=self.settles,
        )
        if weights is rows.weights:
            return rows
        return replace(rows, weights=weights, response=response)

    def exported(
        self,
        fit: _IRLSDirectFit,
        rows: CoefficientWorkingRows,
        eta_unclipped: NDArray,
        eta: NDArray,
        mu: NDArray,
    ) -> CoefficientWorkingRows:
        """``rows`` as the fit returns them: every held row's weight its Fisher information alone.

        Where the rows' total information is too small for float64 to invert
        (``clip_rows.exported_working_rows``), ``rows`` come back as they are,
        and ``information_underflowed`` says so.
        """
        weights, response, self.information_underflowed = exported_working_rows(
            fit.family,
            fit.link,
            fit.y,
            fit.weights,
            eta_unclipped,
            eta,
            mu,
            rows.weights,
            rows.response,
        )
        if weights is rows.weights:
            return rows
        return replace(rows, weights=weights, response=response)

    def moves_to_likelihood(self, fit: _IRLSDirectFit, it: int) -> bool:
        """Whether the working rows' loop ended on a row held against its outcome and carries on.

        One pass over the retained state's rows.  With such a row and tail
        rows float64 can hold there (a finite ``deviance``, which no state
        with a non-finite working row has), the fit's ``ClipRows`` moves to
        ``likelihood``, the retained state is evaluated again on those rows
        and becomes the base of the iterations left.  ``True`` when one is
        left.
        """
        if not np.isfinite(fit.dev):
            return False
        retained = fit.retained
        self.held_against = count_held_against(
            fit.family,
            fit.link,
            fit.y,
            fit.weights,
            retained.eta_unclipped,
            retained.eta,
            retained.mu,
        )
        if not self.declared or not (self.held_against or _flat_scores_matter(fit)):
            return False
        if not np.isfinite(self.deviance(fit, retained)):
            return False
        note_held_against(self.rows)
        fit.curvature.newton_on_likelihood_rows()
        state = fit.evaluate_state(
            retained.beta,
            retained.intercept,
            phase="initial",
            iteration=it + 1,
            eta_unclipped=retained.eta_unclipped,
            centred_intercept=retained.centred_intercept,
        )
        fit.committed = fit.retained = state
        fit.eta_unclipped, fit.eta, fit.mu, fit.dev = (
            state.eta_unclipped,
            state.eta,
            state.mu,
            state.deviance,
        )
        fit.converged = False
        fit.stop_rule.restart()
        fit.recorder.count("irls_clip_likelihood_switches")
        self.unfinished = it + 1 >= fit.max_iter
        return not self.unfinished

    def final(
        self, converged: bool, termination_reason: TerminationReason
    ) -> tuple[bool, TerminationReason]:
        """The retained state's verdict where the clip held a row against its outcome.

        A fit left on the working rows with such a row stopped where the clip,
        not the likelihood, put it: never converged, and ``clip_held`` in place
        of the loop's own exit.  A fit that moved to the likelihood's rows with
        no iteration left to solve them ran out of budget.
        """
        if self.held_against and not self.likelihood:
            return False, "clip_held" if termination_reason in _LOOP_EXITS else termination_reason
        if self.unfinished:
            return False, "max_iter" if termination_reason == "converged" else termination_reason
        return converged, termination_reason
