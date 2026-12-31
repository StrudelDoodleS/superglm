"""The QP step: an active-set QP on the centred normal equations, for a fit with linear constraints."""

from __future__ import annotations

import logging
import math
import time
import warnings
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from superglm._family_link import pair_of
from superglm._roundoff import gamma as _gamma
from superglm.solvers.constrained_qp import (
    QPResult,
    _constraint_structure,
    _ConstraintStructure,
    _feasibility_slack,
    _homogeneous_feasible_start,
    _is_feasible,
    _qp_iteration_budget,
    solve_constrained_qp,
)
from superglm.solvers.irls_direct._centred import _system_offset_mean
from superglm.solvers.irls_direct._finalise import _finalise_centred
from superglm.solvers.irls_direct._step import _IRLSDirectStep, _note_svd_fallback
from superglm.solvers.irls_state import (
    _state_is_finite,
)
from superglm.types import stack_group_constraints

if TYPE_CHECKING:
    from superglm.distributions import Distribution
    from superglm.links import Link
    from superglm.solvers.irls_direct._fit import _IRLSDirectFit
    from superglm.types import GroupSlice

# One logger for the whole package, so every submodule's records share its name.
logger = logging.getLogger(__package__)

# The feasibility contract's tolerance on the scaled slack of ``A beta >= b``
# (``constrained_qp._is_feasible``).
_QP_FEASIBILITY_TOL = 1e-12
_SHORT_QP_BUDGET = 200


def _solve_constrained_qp_with_cold_retry(
    H: NDArray,
    g: NDArray,
    A: NDArray,
    b: NDArray,
    active_set_init: list[int] | None,
    *,
    structure: _ConstraintStructure | None = None,
    max_iter: int | None = None,
    beta_start: NDArray | None = None,
) -> QPResult:
    """Retry a failed warm active set without weakening the KKT contract.

    A warm active set is only a hint: near a boundary, rounding can make the
    warm solve withhold its KKT certificate where a cold start certifies.  A
    failed warm solve is retried cold, and the retry replaces the first result
    only when it certifies.  ``structure`` is ``_constraint_structure(A)``,
    shared by both solves; ``max_iter`` and ``beta_start`` go to both.
    """
    result = solve_constrained_qp(
        H,
        g,
        A,
        b,
        active_set_init=active_set_init,
        max_iter=max_iter,
        beta_start=beta_start,
        _structure=structure,
    )
    if active_set_init and not result.converged:
        cold_result = solve_constrained_qp(
            H,
            g,
            A,
            b,
            active_set_init=None,
            max_iter=max_iter,
            beta_start=beta_start,
            _structure=structure,
        )
        chosen, other = (cold_result, result) if cold_result.converged else (result, cold_result)
        if other._budget_hits:
            return replace(chosen, _budget_hits=chosen._budget_hits + other._budget_hits)
        return chosen
    return result


def _binding_rows(A: NDArray, b: NDArray, beta: NDArray, column_scale: NDArray) -> NDArray:
    """The rows of ``A beta >= b`` that bind at ``beta``, each scaled by a power of two.

    ``column_scale`` is the working columns' norms.  A slack below
    ``_QP_FEASIBILITY_TOL`` of the fit's largest column contribution reads as
    zero, whatever the coefficient's own size.
    """
    # Each row and its bound scaled by the one power of two that brings the
    # row's largest entry into [1/2, 1) (exact), so the fit's reading and the
    # row norms do not depend on a row's magnitude; a bound far larger than its
    # row leaves the row's norm in range.
    exponent = np.frexp(np.max(np.abs(A), axis=1))[1]
    held = np.ldexp(A, -exponent[:, None])
    bound = np.ldexp(b, -exponent)
    # A row binds when its slack is zero to rounding on its own scale
    # (overflow-safe) or on the whole fit's, the largest column contribution
    # |beta_j| ||x_j||_W read back in each column's units: a term the
    # constraint holds flat has coefficients at round-off, which its own scale
    # reads as free slopes.
    bar = _QP_FEASIBILITY_TOL + _gamma(A.shape[1] + 2)
    reach = float(np.max(np.abs(beta) * column_scale, initial=0.0))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        per_unit = np.divide(
            reach, column_scale, out=np.zeros_like(column_scale), where=column_scale > 0.0
        )
        # summed over the columns each row touches: a column it does not touch
        # cannot carry another column's overflow into it as 0 * inf
        reached = np.sum(np.abs(held) * per_unit, axis=1, where=held != 0.0)
        fit_scale = np.maximum(np.abs(bound), reached)
        on_fit = (held @ beta - bound) / fit_scale
    # Beyond float64's range (or at a zero scale) the fit's reading abstains;
    # the row's own reading is on the unscaled row, where a bound that
    # overflows when scaled stays readable.
    on_fit = np.isfinite(fit_scale) & (fit_scale > 0.0) & (on_fit <= bar)
    return held[(_feasibility_slack(A, beta, b) <= bar) | on_fit]


class _IRLSDirectQPStep(_IRLSDirectStep):
    """The fit's step when a group has linear constraints ``A beta >= b``: an active-set QP.

    Each iteration solves the centred normal equations (intercept profiled
    out) subject to the stacked constraints, warm-started from the last active
    set.  The step keeps the constraint system and what every solve reads from
    it (``constrained_qp._constraint_structure``), the active sets, the
    proposal's and retained state's KKT certificates and the report latch, and
    no reference to the fit.  The line search writes ``retained_converged`` and,
    on a rejected step, restores the starting active set.
    """

    __slots__ = (
        "A_all b_all abs_A_all qp_structure excludes_origin active_set committed_active_set"
        " proposal_converged"
        " retained_converged _reported_nonconvergence _zero_bounded _iteration_budget _budget_hits"
        " _equal _read"
    ).split()
    backend = "gram"
    finalise = _finalise_centred

    def __init__(self, groups: list[GroupSlice], p: int, family: Distribution, link: Link) -> None:
        self.A_all, self.b_all, placed = stack_group_constraints(groups, p)
        # A zero effect satisfies A beta >= b exactly when no right-hand side is positive.
        self.excludes_origin = bool(np.any(self.b_all > 0.0))
        ruled = (g.constraints for g in groups if g.constraints is not None)
        equal = [
            i for at, rows in zip(placed, ruled) for i in range(at.start, at.start + rows.n_equal)
        ]
        # The system is fixed for the whole fit, so what every QP solve reads
        # from it alone is built once; the feasibility tests read ``|A_all|``.
        self.qp_structure = _constraint_structure(self.A_all, equal)
        self._equal, self._read = equal, (np.ones(p, dtype=bool), self.A_all, self.qp_structure)
        self.abs_A_all = self.qp_structure.abs_entries
        self.active_set: list[int] | None = None
        self.committed_active_set: list[int] | None = None
        # A constrained fit-entry state has not been certified by the inner QP.
        self.proposal_converged = False
        self.retained_converged = False
        self._iteration_budget = _SHORT_QP_BUDGET
        self._budget_hits = 0
        # transient note once; terminal authority is separate
        self._reported_nonconvergence = False
        # Under a link whose domain is bounded at zero (``FamilyLinkPair.link_domain_violation``)
        # rows at that edge can leave the working QP unbounded.
        self._zero_bounded = pair_of(family, link).link_domain_violation is not None

    def propose(self, fit: _IRLSDirectFit, it: int) -> bool | None:
        """Solve this iteration's working QP; ``True`` when the fit ends at its committed state.

        A ``ValueError`` from the working QP under a link bounded at zero
        (``_zero_bounded``) is not raised: an infeasible committed state
        restarts from its phase-one point, as one whose QP proposal stays
        infeasible does (``_IRLSDirectTrialSearch``), and any other committed
        state is returned unconverged and disclosed.
        """
        active_set = self.active_set
        self.committed_active_set = None if active_set is None else list(active_set)
        # Only a budget increase continues a rejected step. Start that solve
        # at the restored coefficients with no rows, retaining their old face
        # for reporting if the new proposal is rejected too.
        restart = it > 0 and fit.step_rejected
        # Gram path: form X'WX via per-group gram, solve (p+1)×(p+1).
        _t0 = time.perf_counter()
        z_off = fit.z - fit.offset
        newton_score = fit.newton_score
        centered = fit.get_centered_system(fit.W, z_off)
        if newton_score is not None:
            # the mean space's Newton score in the right-hand side
            centered, _ = fit.mean_space.centred_rhs(centered, newton_score, fit.dm)
        fit._last_working_centered = centered
        fit.recorder.t_gram += time.perf_counter() - _t0

        # Solve the constrained system in its existing coordinate space.
        _t0 = time.perf_counter()
        # A column that neither the data nor any fit-time rule reads, such as one held out by
        # REML, stays at 0; leaving it in the QP would make the Hessian singular.
        read = self.abs_A_all.any(axis=0) | (np.diag(centered.hessian) > 0.0)
        read |= centered.rhs != 0.0
        if not np.array_equal(read, self._read[0]):
            A = self.A_all[:, read]
            self._read = read, A, _constraint_structure(A, self._equal)
        read, A, structure = self._read
        try:
            qp_result = _solve_constrained_qp_with_cold_retry(
                centered.hessian if read.all() else centered.hessian[np.ix_(read, read)],
                centered.rhs[read],
                A,
                self.b_all,
                None if restart else active_set,
                structure=structure,
                max_iter=self._iteration_budget,
                # After escalation, keep the feasible primal point on every
                # IRLS step. The row indices alone do not warm-start a
                # primal method if the projected unconstrained point is infeasible.
                beta_start=fit.committed.beta[read]
                if self._iteration_budget > _SHORT_QP_BUDGET
                else None,
            )
        except ValueError as error:
            self._budget_hits = 0
            if not self._zero_bounded:
                raise
            if self._unbounded(fit, error):
                return True
            _note_svd_fallback(fit)
            return None
        self._budget_hits = qp_result._budget_hits
        beta = np.zeros(read.size)
        beta[read] = qp_result.beta
        fit.intercept = centered.mean_z - float(centered.mean_x @ beta)
        _state_center = fit._state_center
        if _state_center is not None:
            # the intercept about the state's centre, as the unconstrained
            # solve forms it: shape rows act on the coefficients only, so the
            # centred state is the same
            proposal_centred_intercept = centered.mean_z - math.fsum(
                _system_offset_mean(fit.dm, fit.W, centered, _state_center) * beta
            )
            fit.proposal_centred_intercept = proposal_centred_intercept
            fit.intercept = proposal_centred_intercept - math.fsum(_state_center * beta)
        self.proposal_converged = bool(qp_result.converged)
        self.active_set = qp_result.active_set
        # Reported once per fit; the retained state is judged in ``_finish``.
        if not qp_result.converged and not self._reported_nonconvergence:
            self._reported_nonconvergence = True
            logger.info(
                "fit_irls_direct: constrained QP did not converge at "
                "iteration %d; its KKT certificate is incomplete. "
                "A later IRLS iteration may recover; subsequent inner "
                "failures in this fit are not reported here.",
                it + 1,
            )
        # Report what the QP actually inverted.
        fit._used_svd = qp_result.used_svd_fallback
        fit._cond_est = qp_result.condition
        fit.recorder.t_solve += time.perf_counter() - _t0
        fit.beta = beta
        _note_svd_fallback(fit)
        return None

    def restart_after_rejection(self, fit: _IRLSDirectFit, it: int) -> bool:
        """Spend a remaining IRLS step on a wider QP at the retained feasible state."""
        if self.proposal_converged or not self._budget_hits or it + 1 >= fit.max_iter:
            return False
        budget = _qp_iteration_budget(self.A_all)
        if budget <= self._iteration_budget or not _state_is_finite(fit.committed):
            return False
        for outside in (fit.pair.mean_space_violation, fit.pair.link_domain_violation):
            if outside is not None and outside(fit.committed.eta_unclipped, fit.weights):
                return False
        self._iteration_budget = budget
        return True

    def _unbounded(self, fit: _IRLSDirectFit, error: ValueError) -> bool:
        """After the working QP raised: a phase-one restart (``False``), or the fit's end (``True``).

        An infeasible committed state restarts from its phase-one point, where
        each violated block sits at its feasible zero, its intercept held.  A
        feasible one, or one with no phase-one point, ends the fit there,
        unconverged, with a ``ConvergenceWarning``: the iteration's line search
        and stop rule do not run, and the retained state is the committed one.
        """
        committed = fit.committed
        restart_beta = (
            None
            if self.feasible(committed.beta)
            else _homogeneous_feasible_start(
                committed.beta, self.A_all, self.b_all, _QP_FEASIBILITY_TOL
            )
        )
        if restart_beta is None:
            from superglm.diagnostics.convergence import ConvergenceWarning

            link, family = fit.link, fit.family
            # fit_irls_direct's frame: _unbounded, propose, run, _fit_irls_direct_once, it
            warnings.warn(
                "The coefficient fit stopped early and returns its last "
                "accepted coefficients, not converged: some rows' linear "
                "predictor sits at zero, the edge of the "
                f"range the {type(link).__name__} allows a "
                f"{type(family).__name__} mean, where the next working problem "
                "is unbounded. This link may not suit these data; a log link "
                f"cannot reach that edge. The working problem reported: {error}",
                ConvergenceWarning,
                stacklevel=5,
            )
            # the committed state, uncertified by this iteration's working problem
            self.proposal_converged = self.retained_converged = False
            fit.beta, fit.intercept = committed.beta.copy(), committed.intercept
            fit.retained, fit.dev, fit.step_rejected = committed, committed.deviance, True
            # the final refusal (``_IRLSDirectFit._finish``) names the reason
            fit.termination_reason = "constraint_kkt_incomplete"
            return True
        # the intercept held, as the phase-one restart of the line search holds it
        fit.beta = restart_beta
        fit.intercept = committed.intercept
        if committed.centred_intercept is not None:
            fit.proposal_centred_intercept = committed.centred_intercept + math.fsum(
                fit._state_center * (restart_beta - committed.beta)
            )
        self.proposal_converged = False
        self.active_set = None
        # no system was inverted this iteration
        fit._used_svd, fit._cond_est = False, math.nan
        return False

    def binding_rows(self, beta: NDArray, column_scale: NDArray) -> NDArray:
        """The rows of the last solve's active set that bind at ``beta`` (``_binding_rows``)."""
        active_rows = np.asarray([] if self.active_set is None else self.active_set, dtype=np.intp)
        return _binding_rows(self.A_all[active_rows], self.b_all[active_rows], beta, column_scale)

    def feasible(self, beta: NDArray) -> bool:
        """Whether ``beta`` satisfies ``A beta >= b`` within the feasibility contract's tolerance."""
        return _is_feasible(self.A_all, beta, self.b_all, _QP_FEASIBILITY_TOL, abs_A=self.abs_A_all)

    def certificate_inputs(self) -> tuple:
        """The constraint rows active at the proposal: the certificate's KKT residual reads them."""
        active_set = self.active_set
        return None, self.A_all[list(active_set)] if active_set else None
