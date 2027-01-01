"""The direct IRLS fit: ``fit_irls_direct``, its method object ``_IRLSDirectFit`` and their helpers.

The package's ``__init__`` describes the solver and re-exports the names other modules use.
"""

from __future__ import annotations

import logging
import math
import time
import warnings
from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, replace
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm._family_link import pair_of
from superglm._fit_trace import TraceRun
from superglm._utils import weighted_row_sum
from superglm._weight_units import objective_weight_exponent, scale_penalties
from superglm.diagnostics.convergence import inspect_initial_precision
from superglm.distributions import (
    Binomial,
    Distribution,
    Gamma,
    Gaussian,
    Poisson,
    Tweedie,
    scale_is_known,
)
from superglm.group_matrix import (
    CategoricalGroupMatrix,
    DenseGroupMatrix,
    DesignMatrix,
    GroupMatrix,
    SparseSSPGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)
from superglm.links import IdentityLink, Link, LogLink
from superglm.solvers._structured.selection import (
    resolve_structured_backend,
)
from superglm.solvers.centered_system import (
    CenteredSystem,
    CenteringState,
    _FisherDataReuse,
    _InitialDataReuse,
    build_centered_system,
    centered_penalty_factor,
    grouped_augmented_factor,
    grouped_augmented_factor_rhs,
    null_column_error,
    refresh_centered_rhs,
    serves_initial_data,
)
from superglm.solvers.clip_rows import ClipRows
from superglm.solvers.constrained_qp import _feasibility_slack
from superglm.solvers.dispersion import (
    CASE_WEIGHTS,
    FREQUENCY_WEIGHTS,
    PRIOR_WEIGHTS,
    hat_diagonal,
    training_divisor,
)
from superglm.solvers.irls_direct._clip import _IRLSDirectClipOverlay
from superglm.solvers.irls_direct._convergence import _IRLSDirectConvergence
from superglm.solvers.irls_direct._dense import _IRLSDirectDenseStep
from superglm.solvers.irls_direct._finalise import _IRLSDirectFinalGeometry, _projected_rank
from superglm.solvers.irls_direct._mean_space import _IRLSDirectMeanSpaceOverlay
from superglm.solvers.irls_direct._qp import _QP_FEASIBILITY_TOL, _IRLSDirectQPStep
from superglm.solvers.irls_direct._qr import _IRLSDirectQRStep
from superglm.solvers.irls_direct._recorder import _IRLSDirectRecorder
from superglm.solvers.irls_direct._search import _IRLSDirectTrialSearch
from superglm.solvers.irls_direct._step import _IRLSDirectStep
from superglm.solvers.irls_direct._structured import _IRLSDirectStructuredStep
from superglm.solvers.irls_state import (
    _evaluate_irls_state,
    _irls_objective_scale,
    _IRLSState,
    boundary_disclosure_detail,
    interior_start,
    interior_start_intercept,
    mean_space_boundary_rows,
    published_representability_rows,
    working_eta,
)
from superglm.solvers.mode_score import (
    MODE_CERTIFICATION_BAR,
    MODE_RESOLVE_CAP,
    ModeResidual,
    centred_intercept_remainder,
    centred_matvec,
    penalized_mode_residual,
    prior_weighted_centre,
)
from superglm.solvers.pirls import (
    PIRLSResult,
    TerminationReason,
    _positive_working_weight_stats,
)
from superglm.solvers.rank import (
    RankDecomposition,
    RankInfo,
    _IndefiniteGramError,
    decompose_factor,
    decompose_gram_if_authoritative,
    decompose_symmetric,
)
from superglm.solvers.working_rows import (
    CoefficientWorkingRows,
    coefficient_initial_intercept,
    coefficient_working_rows,
    fisher_working_weights,
    pearson_chi2,
)
from superglm.types import GroupSlice, LinearConstraintSet, PenaltyComponent

# the package's logger: its records keep the name they had when the solver was one module
logger = logging.getLogger(__package__)


# What a solve says of how it ended, which its statistics do not decide.
_VERDICT = (
    "converged",
    "termination_reason",
    "iteration_log",
    "mean_space_boundary_rows",
    "mean_space_true_mode",
    "mean_space_boundary_unresolved",
    "mean_space_wall_verdict",
    "truncated_directions",
    "clip_held_rows",
    "separation_message",
    "separation_groups",
)


@dataclass
class Settled:
    """Where a solve ended: its result, and the rows its last working QP held and certified.

    A solve given an empty one fills it. Given a filled one, started at its coefficients, a
    solve runs no iteration: it returns that result with the statistics it is asked for, so
    many solves can be compared on coefficients alone and one of them published.
    """

    result: PIRLSResult | None = None
    active_set: list[int] | None = None
    certified: bool = False

    def take(self, output: tuple, qp: _IRLSDirectQPStep | None) -> tuple:
        """A solve's ``output``: kept when this is empty, else with this result's verdict."""
        if self.result is not None:
            verdict = {name: getattr(self.result, name) for name in _VERDICT}
            return replace(output[0], **verdict), *output[1:]
        self.result = output[0]
        if qp is not None:
            self.active_set, self.certified = qp.active_set, qp.retained_converged
        return output


@dataclass(frozen=True)
class _CenteredFactorCertification:
    """One fit-local factor certificate tied to immutable centered geometry."""

    system: CenteredSystem
    factor: NDArray
    decomposition: RankDecomposition
    transformed_rhs: NDArray | None


def _separation_weight_ratio(
    curvature_source: str,
    w_ratio: float,
    *,
    family,
    link,
    mu: NDArray,
    eta: NDArray,
    weights: NDArray,
) -> float:
    """The working-weight ratio the separation bar was set on: expected curvature.

    Observed rows scale each Fisher weight by alpha = 1 + (y - mu)(V'/V + g''/g'),
    (2 - p) + (p - 1) y / mu for Tweedie/log, whose spread is not separation.
    """
    if curvature_source == "fisher":
        return w_ratio
    fisher = fisher_working_weights(
        distribution=family, link=link, mu=mu, eta=eta, sample_weight=weights
    )
    return _positive_working_weight_stats(fisher)[2]


def _build_penalty_matrix(
    group_matrices: list[GroupMatrix],
    groups: list[GroupSlice],
    lambda2: float | dict[str, float],
    p: int,
    reml_penalties: list[PenaltyComponent] | None = None,
) -> NDArray:
    """Backward-compatible wrapper for the shared REML penalty builder."""
    from superglm.reml.penalty_algebra import build_penalty_matrix

    return build_penalty_matrix(
        group_matrices,
        groups,
        lambda2,
        p,
        reml_penalties=reml_penalties,
    )


def _safe_decompose_H(H: NDArray, residual_tol: float = 1e-6) -> tuple[NDArray, float, bool]:
    """Compatibility wrapper returning inverse, pseudo-logdet, and fast-path flag."""
    decomposition = decompose_symmetric(H, residual_tol=residual_tol)
    cholesky_ok = decomposition.method in {"cholesky", "pivoted_cholesky"}
    return decomposition.pseudo_inverse(), decomposition.log_pdet, cholesky_ok


def fit_irls_direct(
    X: NDArray | DesignMatrix,
    y: NDArray,
    weights: NDArray,
    family: Distribution,
    link: Link,
    groups: list[GroupSlice],
    lambda2: float | dict[str, float],
    offset: NDArray | None = None,
    beta_init: NDArray | None = None,
    intercept_init: float | None = None,
    max_iter: int = 100,
    tol: float = 1e-8,
    return_xtwx: bool = False,
    profile: dict | None = None,
    cache_out: dict | None = None,
    record_diagnostics: bool = False,
    direct_solve: str = "auto",
    convergence: str = "deviance",
    S_override: NDArray | None = None,
    reml_penalties: list[PenaltyComponent] | None = None,
    debug_recorder=None,
    debug_context: dict[str, object] | None = None,
    compute_rank_info: bool = True,
    _return_working_system: bool = False,
    _compute_fit_statistics: bool = True,
    _compute_reml_geometry: bool = True,
    _retain_reml_decomposition: bool = False,
    _use_observed_newton: bool = True,
    _working_newton: bool = False,
    _newton_latch: list[bool] | None = None,
    _deviance_init: float | None = None,
    trace_run: TraceRun | None = None,
    trace_purpose: str = "fit",
    separation: str = "warn",
    *,
    weight_semantics: str,
    _weight_unit: bool = False,
    _initial_data_reuse: _InitialDataReuse | None = None,
    _raw_moment_policy: CenteringState | None = None,
    _fisher_data_reuse: _FisherDataReuse | None = None,
    _laplace_excluded: tuple[int, ...] = (),
    _mode_bar: float | None = None,
    _compensate_centred_intercept: bool = True,
    _centred_init: tuple[float, NDArray] | None = None,
    _defer_rank_info: list[Callable[[], RankInfo]] | None = None,
    _clip_rows: ClipRows | None = None,
    _published: bool = False,
    _wall_state_discarded: bool = False,
    _settled: Settled | None = None,
) -> tuple[PIRLSResult, NDArray] | tuple[PIRLSResult, NDArray, NDArray]:
    """Fit by direct IRLS (``_IRLSDirectFit``, whose docstring documents the parameters).

    ``separation`` governs the runtime separation backstop: ``"warn"``
    (default) warns, ``"error"`` raises ``SeparationError``, ``"ignore"`` skips
    it, and ``"record"`` only records its finding on the result
    (``PIRLSResult.separation_message``), which a model's own solves pass so
    that only the fit it publishes speaks.

    A structured factor that cannot proceed raises ``StructuredSolverError``
    under every ``direct_solve``: no fit is rerun on another solver.  A
    Fisher-data reuse cache is cleared when the fit fails or ends unconverged.
    """
    from superglm._group_matrix._raw_gemm import raw_gemm_cache_scope
    from superglm.diagnostics.separation import validate_solver_separation_mode

    validate_solver_separation_mode(separation)
    result = None
    try:
        if max_iter < 1:
            raise ValueError(f"max_iter must be at least 1, got {max_iter}")
        with raw_gemm_cache_scope():
            result = _fit_irls_direct_once(
                X=X,
                y=y,
                weights=weights,
                family=family,
                link=link,
                groups=groups,
                lambda2=lambda2,
                offset=offset,
                beta_init=beta_init,
                intercept_init=intercept_init,
                max_iter=max_iter,
                tol=tol,
                return_xtwx=return_xtwx,
                profile=profile,
                cache_out=cache_out,
                record_diagnostics=record_diagnostics,
                direct_solve=direct_solve,
                convergence=convergence,
                S_override=S_override,
                reml_penalties=reml_penalties,
                debug_recorder=debug_recorder,
                debug_context=debug_context,
                compute_rank_info=compute_rank_info,
                _return_working_system=_return_working_system,
                _compute_fit_statistics=_compute_fit_statistics,
                _compute_reml_geometry=_compute_reml_geometry,
                _retain_reml_decomposition=_retain_reml_decomposition,
                _use_observed_newton=_use_observed_newton,
                _working_newton=_working_newton,
                _newton_latch=_newton_latch,
                _deviance_init=_deviance_init,
                trace_run=trace_run,
                trace_purpose=trace_purpose,
                separation=separation,
                weight_semantics=weight_semantics,
                _weight_unit=_weight_unit,
                _initial_data_reuse=_initial_data_reuse,
                _raw_moment_policy=_raw_moment_policy,
                _fisher_data_reuse=_fisher_data_reuse,
                _laplace_excluded=_laplace_excluded,
                _mode_bar=_mode_bar,
                _compensate_centred_intercept=_compensate_centred_intercept,
                _centred_init=_centred_init,
                _defer_rank_info=_defer_rank_info,
                _clip_rows=_clip_rows,
                _published=_published,
                _wall_state_discarded=_wall_state_discarded,
                _settled=_settled,
            )
        return result
    finally:
        if _fisher_data_reuse is not None and (result is None or not result[0].converged):
            _fisher_data_reuse.clear()


def _certify_centered_factor(
    dm: DesignMatrix,
    _fisher_data_reuse: _FisherDataReuse | None,
    cache: list[_CenteredFactorCertification | None],
    system: CenteredSystem,
    W_current: NDArray,
    *,
    response: NDArray | None = None,
) -> _CenteredFactorCertification:
    """Return a factor certificate for one immutable centered geometry.

    The certificate's ``factor`` is a factor ``F`` of the Hessian, ``F'F = D +
    S``, and nothing more is promised of its rows.  Asked without a
    ``response``, it is ``[F_D; P]`` (``grouped_augmented_factor``).  With
    one, it is the joint QR of ``[F_D, z; P, 0]`` less its response column
    (``grouped_augmented_factor_rhs``), whose rows mix data and penalty.  The
    cache returns that one to a later call without a response, so a reader
    takes ``F``'s Gram, as a face decomposition does, and never its rows: the
    face's EDF reads its own projected rows (``rank.influence_on_basis``).
    """
    if _fisher_data_reuse is not None:
        _fisher_data_reuse.clear()
    cached = cache[0]
    same_geometry = bool(
        cached is not None
        and cached.system.data_gram is system.data_gram
        and cached.system.penalty is system.penalty
        and cached.system.hessian is system.hessian
        and cached.system.mean_x is system.mean_x
        and cached.system.sum_w == system.sum_w
    )
    # A refreshed RHS can share the exact weighted Gram while differing in
    # a factor-resolvable direction that normal equations round away. The
    # immutable CenteredSystem instance identifies one RHS generation, so
    # transformed RHS reuse needs only identity—not an O(n) response copy
    # and comparison. Geometry-only terminal consumers may reuse the same
    # compact factor across refreshed constant-weight systems.
    if (
        same_geometry
        and cached is not None
        and (response is None or (cached.system is system and cached.transformed_rhs is not None))
    ):
        return cached

    centre, centre_lo = system.centre_pair()
    if response is None:
        factor = grouped_augmented_factor(
            dm,
            W_current,
            system.penalty,
            center=centre,
            center_lo=centre_lo,
            smooth_factor=centered_penalty_factor(system),
        )
        transformed_rhs = None
    else:
        factor, transformed_rhs = grouped_augmented_factor_rhs(
            dm,
            W_current,
            system.penalty,
            response=response,
            center=centre,
            center_lo=centre_lo,
            smooth_factor=centered_penalty_factor(system),
        )
    factor_decomposition = decompose_factor(
        factor,
        retain_factor_solve=transformed_rhs is not None,
        column_error=null_column_error(dm, system, W_current),
    )
    cached = _CenteredFactorCertification(
        system=system,
        factor=factor,
        decomposition=factor_decomposition,
        transformed_rhs=transformed_rhs,
    )
    cache[0] = cached
    return cached


def _authoritative_gram_rank(
    dm: DesignMatrix,
    memo: list[tuple[NDArray, RankDecomposition | None] | None],
    groups: list[GroupSlice],
    system: CenteredSystem,
    W: NDArray,
) -> RankDecomposition | None:
    """Return the Gram rank of the system's Hessian, cached per immutable matrix.

    Tries :func:`decompose_gram_if_authoritative`, then :func:`_projected_rank`
    when a column under a fit-time rule is copied. Returns ``None`` to defer to
    the weighted factor when ``null_column_error`` flags spline-column rounding
    or neither route certifies (a negative eigenvalue with non-negative working
    weights defers rather than raising). Owner and lifetime: this solve
    (``memo`` is a one-entry list), caching only read-only arrays that own
    their data so the step and finaliser share one verdict, and clearing any
    earlier entry's ``factor_inverse`` before decomposing another matrix.
    """
    if null_column_error(dm, system, W) is not None:
        return None
    matrix = system.hessian
    held = memo[0]
    if held is not None and held[0] is matrix:
        return held[1]
    if held is not None and held[1] is not None and held[1].factor_inverse:
        held[1].factor_inverse.clear()  # no reader is left for an earlier system's inverse
    spectrum: dict = {}
    try:
        decomposition = decompose_gram_if_authoritative(
            matrix, spectrum=spectrum, rows=dm.n, keep_inverse=True
        )
    except _IndefiniteGramError:
        if np.any(W < 0.0):
            raise
        decomposition = None
    if decomposition is None:
        decomposition = _projected_rank(dm, groups, W, system, matrix, spectrum)
    if not matrix.flags.writeable and matrix.flags.owndata:
        memo[0] = (matrix, decomposition)
    return decomposition


def _fit_irls_direct_once(**kwargs):
    """Run one ``_IRLSDirectFit``: the module-level name callers and tests wrap."""
    return _IRLSDirectFit(**kwargs).run()


class _IRLSDirectCurvaturePolicy:
    """Fisher scoring or the observed information: the curvature of the fit's working rows.

    Decided once at setup from the family, the link and the route, and
    switched at most once, by the stop rule:

    - ``observed``: the working rows carry the observed information (Newton
      steps), not Fisher's.  Every line search of an observed fit rejects a
      trial whose observed rows are not finite (``observed_rows_invalid``).
    - ``stagnation_newton_available``: a declared Newton pair kept on Fisher
      rows for its constant weights (Gamma/log), which switches to Newton if
      its Fisher score stagnates (``switch_to_newton``), and starts on Newton
      when an earlier solve of the same REML fit switched (the latch).
    - ``weighted_gram_reuse``: the working weights are the same at every iterate (constant
      Fisher weights on a route whose centred system caches them), so the fit's centred
      system may reuse its weighted Gram and the caller's Fisher data until the switch.
    - ``guards_held_rows``, ``newton_self_concordance``: a Newton fit's stop on, and rows
      for, a row past the predictor guard, and the ``M`` that damps its step, else ``None``.

    Each is read where it is used, never cached past the switch.  The policy forms the
    working rows in its curvature (``working_rows``) and keeps the family, link, response
    and prior weights they read, and no reference to the fit.
    """

    __slots__ = (
        "observed stagnation_newton_available weighted_gram_reuse _latch _family _link _y _weights"
        " _concave_newton_available guards_held_rows _held_rows_flat newton_self_concordance"
        " _trial_rows"
    ).split()

    def __init__(
        self,
        family: Distribution,
        link: Link,
        y: NDArray,
        weights: NDArray,
        *,
        use_observed_newton: bool,
        working_newton: bool,
        return_working_system: bool,
        latch: list[bool] | None,
        has_constraints: bool,
        use_structured: bool,
    ) -> None:
        # Laplace-approximate REML is built on the observed Hessian, so its PIRLS
        # runs on full-Newton weights (Wood 2011, JRSSB 73(1), section 3; Wood, Pya
        # & Saefken 2016, JASA, section 3.3): Fisher scoring shares the mode but
        # converges only linearly under a non-canonical link. Newton starts on
        # every pair whose observed rows are never negative
        # (``observed_rows_concave``), so its penalized Hessian is positive
        # semi-definite as Fisher's is, and whose Fisher weights vary, so no
        # constant-weight Gram or Fisher-data cache exists for it to invalidate:
        # Tweedie/log, NB2/log and binomial probit and cloglog. Gamma/log keeps
        # Fisher: its constant Fisher weights reuse one weighted Gram that Newton
        # would rebuild every iteration; the mode certificate's bar is set by the
        # REML tolerance (``mode_score.mode_certification_bar``), which Fisher's linear rate
        # reaches wherever Fisher scoring contracts.  It need not: Fisher's error
        # map ``I - F^-1 H`` has an eigenvalue below -1 where the observed
        # information ``w y / mu`` exceeds twice the Fisher information ``w``
        # along a direction, as heavy-tailed severities give, and there the score
        # stagnates above the bar; nearer 0 Fisher contracts too slowly to reach
        # it in the budget.  Such a solve switches to Newton once its resolved
        # score shows it (``mode_score.rate_exhausts_budget``; Green 1984, JRSSB
        # 46, section 2.3), and keeps it to the end; a solve whose Fisher score
        # reaches the bar in time never switches.
        # The exported geometry is Fisher either way (``export_rows``), and the
        # weighted-Gram cache is off while Newton runs. Otherwise the curvature
        # is decided once here from the family, the link and the route.
        # An observed iterate whose Hessian the structured factor refuses as not
        # positive definite takes a Levenberg shift inside the same curvature
        # (``_levenberg_shifted_operator``), and a trial whose observed rows are
        # not finite is rejected by the line search.
        # The fREML performance iteration (``_return_working_system``) takes
        # Newton rows when its optimizer asks (``_working_newton``): the discrete
        # route's working model then carries the observed curvature its REML
        # criterion is (``reml.discrete``).
        pair = pair_of(family, link)
        # The solver reuses ``X'WX`` only when the Fisher weights are constant.
        constant_weights = pair.constant_fisher_weight is not None
        observed = bool(
            use_observed_newton
            and not has_constraints
            and (
                (working_newton and pair.observed_rows_concave)
                if return_working_system
                else pair.observed_rows_concave and not constant_weights
            )
        )
        stagnation_newton_available = bool(
            use_observed_newton
            and not has_constraints
            and not return_working_system
            and pair.observed_newton
            and not observed
        )
        if stagnation_newton_available and latch is not None and latch[0]:
            observed = True
        self.observed = observed
        self.stagnation_newton_available = stagnation_newton_available
        # Observed rows are not the constant Fisher weights this reuse assumes.
        self.weighted_gram_reuse = constant_weights and not use_structured and not observed
        self._latch = latch
        self._family, self._link, self._y, self._weights = family, link, y, weights
        # The last trial's mean, predictor and observed rows (``observed_rows_invalid``).
        self._trial_rows: tuple[NDArray, NDArray, CoefficientWorkingRows] | None = None
        # Newton steps a fit on the likelihood's own rows may take (``newton_on_likelihood_rows``)
        self._concave_newton_available = bool(
            use_observed_newton
            and not has_constraints
            and not return_working_system
            and pair.observed_rows_concave
        )
        # The pairs whose Newton steps read the concave rows, not a kernel of their
        # own (``observed_newton``: Gamma/log and Tweedie/log keep their rows on
        # every held row), stop on a row the predictor guard holds only with a
        # certificate (``_convergence._change_stop_uncertified``); the binomial ones
        # also read such a row as the deviance does (``held_rows_guarded``).
        # The fREML performance iteration (``return_working_system``) keeps every held
        # row's own rows and the plain stop: its working rows are its search's criterion.
        self.guards_held_rows = (
            pair.observed_rows_concave and not pair.observed_newton and not return_working_system
        )
        self._held_rows_flat = self.guards_held_rows and pair.tail_rows
        # Damping applies where the pair declares ``M`` and the working rows are the
        # Newton rows (``_search.damped_newton_step``): always for a canonical pair
        # (where Fisher information equals the observed curvature), including during
        # fREML performance iteration, and for a non-canonical pair on observed rows
        # only when solving to the mode (performance iteration keeps its one-step
        # update whole on observed rows).
        self.newton_self_concordance = (
            pair.newton_self_concordance
            if pair.fisher_equals_observed or (observed and not return_working_system)
            else None
        )

    def held_rows_guarded(
        self,
        rows: CoefficientWorkingRows,
        eta_unclipped: NDArray,
        eta: NDArray,
        mu: NDArray,
        origin: NDArray,
    ) -> CoefficientWorkingRows:
        """Newton ``rows`` on the rows the predictor guard holds.

        Past the guard (``eta_unclipped != eta``) a row's rows are formed at the
        guard's predictor, not its own, and the deviance the line search compares
        reads its mean there, flat in the predictor.  On a binomial pair, whose
        band ordinary fits reach (cloglog's upper edge sits at a mean of
        ``1 - 2e-7``), the row's observed curvature is then no model of anything
        the fit compares.  ``origin`` is the predictor the rows were formed at
        (``working_response_eta``).
        """
        # NB2/log keeps its rows: past either edge its log-likelihood is linear in
        # the predictor (slope ``-theta`` above, ``y`` below), so they are the
        # likelihood's own, a score and a vanishing curvature; the damped step bounds
        # how far one step moves the row (``_search.damped_newton_step``) and a stop
        # on it needs the step's model to agree (``_convergence._change_stop_uncertified``).
        aligned = self.flat_held_rows(eta_unclipped, eta, mu)
        if aligned is None:
            return rows
        against = (eta_unclipped != eta) & (self._weights > 0.0) & ~aligned
        if not (np.any(aligned) or np.any(against)):
            return rows
        y = self._y
        # A row held on the side its outcome lies takes no score: the step is then
        # the gradient of that deviance in a positive metric, a descent direction
        # (Green 1984, JRSSB 46(2), section 1.2), and its curvature keeps it where it
        # is.  A row held against its outcome keeps its score towards the guard and
        # takes the larger curvature of its observed and Fisher rows, the shorter of
        # the two steps on it.  The working clip reads either from the likelihood
        # once the loop ends on it for probit and cloglog, the first where its
        # likelihood score could still move the stop (``_IRLSDirectClipOverlay``);
        # a logit fit reads both from the likelihood from its first iteration.
        weights, response = rows.weights.copy(), rows.response.copy()
        response[aligned] = eta_unclipped[aligned]
        if np.any(against):
            fisher = coefficient_working_rows(
                distribution=self._family,
                link=self._link,
                y=y,
                mu=mu,
                eta=origin,
                sample_weight=self._weights,
                prefer_observed=False,
            )
            with np.errstate(invalid="ignore"):
                take = against & ~(weights >= fisher.weights)
            weights[take], response[take] = fisher.weights[take], fisher.response[take]
        return replace(rows, weights=weights, response=response)

    def flat_held_rows(self, eta_unclipped: NDArray, eta: NDArray, mu: NDArray) -> NDArray | None:
        """The positive-weight rows past the guard on their outcome's side, which ``held_rows_guarded`` reads flat.

        ``None`` on a fit that keeps every held row's own rows.
        """
        if not (self.observed and self._held_rows_flat):
            return None
        y = self._y
        on_side = ((eta_unclipped < eta) & (y <= mu)) | ((eta_unclipped > eta) & (y >= mu))
        return on_side & (self._weights > 0.0)

    def working_rows(self, mu: NDArray, eta: NDArray) -> CoefficientWorkingRows:
        """The iterate's working rows in the current curvature (``coefficient_working_rows``).

        An iterate that is the last trial takes the rows its acceptance was tested
        on: a state's arrays are frozen, so the same arrays are the same rows.
        """
        trial, self._trial_rows = self._trial_rows, None
        if self.observed and trial is not None and trial[0] is mu and trial[1] is eta:
            return trial[2]
        return coefficient_working_rows(
            distribution=self._family,
            link=self._link,
            y=self._y,
            mu=mu,
            eta=eta,
            sample_weight=self._weights,
            prefer_observed=self.observed,
        )

    def observed_rows_invalid(self, candidate: _IRLSState) -> bool:
        """Whether a trial's observed rows are not finite, which rejects it.

        Finiteness is the sole condition the declared observed rows must meet:
        a trial without finite rows is not a state the next Newton step can
        start from. Every line search of an observed fit checks it.
        """
        rows = coefficient_working_rows(
            distribution=self._family,
            link=self._link,
            y=self._y,
            mu=candidate.mu,
            eta=candidate.eta,
            sample_weight=self._weights,
            prefer_observed=True,
        )
        self._trial_rows = candidate.mu, candidate.eta, rows
        return rows.rejection_reason is not None

    def newton_on_likelihood_rows(self) -> None:
        """Newton steps for a fit that reads the likelihood's rows where the clip holds one.

        Probit and cloglog reach these rows by holding a row against its outcome,
        whose observed information is of order one where Fisher's is near zero (probit:
        ``l1 (l1 + eta)`` against ``l1 l0``), so Fisher scoring there contracts linearly
        at a rate the mismatch sets and a deviance stop lands short of the root (Green
        1984, JRSSB 46, section 2.3).  A pair whose observed rows are never negative
        (``FamilyLinkPair.observed_rows_concave``; Pratt 1981) takes Newton steps on
        them instead, off the constrained routes and the fREML performance iteration,
        which keep their own rows.  The logit's observed rows are its Fisher rows, and
        it keeps them.
        """
        if self._concave_newton_available:
            self.observed = True

    def switch_to_newton(self, recorder: _IRLSDirectRecorder) -> None:
        """Newton steps on the observed information for the iterations left.

        Fisher scoring near the mode contracts too slowly to meet the bar in
        the budget, or not at all: the observed information is positive for
        Gamma/log (``w y / mu``), so the penalized Hessian stays positive
        definite.  The weights now change at every iterate, so the weighted
        Gram is no longer reused, and the REML fit's later solves start on
        Newton (the latch).
        """
        self.observed = True
        self.weighted_gram_reuse = False
        if self._latch is not None:
            self._latch[0] = True
        recorder.count("irls_fisher_newton_switches")


class _IRLSDirectFitFields:
    """The fit's state beyond its parameters, by the method that first sets it.

    Slots, not an instance dict: a field is read and written at a fixed offset, not
    hashed into a dict of some two hundred entries, and a misspelt field is an error.
    """

    __slots__ = (
        # run
        "recorder"
        # _setup_design
        " pair dm n p gms objective_merit_scale structured_decision _use_structured step"
        " _direct_fallback_reason _state_center beta intercept _start_lowered S"
        " _penalty_curvature penalty_rows _physical_weights weight_exponent"
        # _setup_routes
        " qp curvature"
        # _setup_systems
        " mean_space clip _constant_centered_cache _constant_centered_z"
        " certify_centered_factor authoritative_gram_rank _initial_data_key"
        " _centering_state"
        " fixed_owners _initial_data_pending"
        # _setup_loop
        " converged _last_working_centered _last_working_offset_mean _score_centre"
        " stop_rule trial_search"
        " eta_unclipped eta mu max_halving _consecutive_svd"
        " termination_reason mode_bar committed"
        " domain_guard_rejected representability_guard_rejected _representability_boundary_rows"
        # _working
        " rank_truncated used_rank_certification proposal_centred_intercept"
        " working_eta_unclipped working_eta working_mu working_rows W z newton_score"
        " w_ratio"
        # the step (``step.propose``)
        " _cond_est _used_svd"
        # the line search (``trial_search``, or the step's own)
        " step_rejected dev n_halvings decision proposal_state retained"
        # the stop rule (``stop_rule``) and the mean space's judge
        " convergence_label convergence_tolerance dev_rel_change coef_change"
        " convergence_value converged_this_iter score_stagnated"
        # run's loop, after the verdict
        " deviance_relative_change"
        # _finish
        " centred_intercept_lo separation_message separation_groups"
        # _terminal_rows
        " export_rows"
    ).split()

    # Set by the line search (``_search.retain_trial``), outside this class's methods.
    retained: _IRLSState


@dataclass(eq=False, repr=False, slots=True)
class _IRLSDirectFit(_IRLSDirectFitFields):
    """Fit a penalised GLM via direct IRLS (no BCD).

    Solves β = (X'WX + S)⁻¹ X'Wz at each iteration.  Uses gram-based
    operations to form X'WX without materialising the full (n, p) dense
    matrix.  For discretized groups (DiscretizedSSPGroupMatrix), this
    reduces the per-iteration cost from O(n·p²) to O(n_bins·K²).

    Returns (PIRLSResult, XtWX_S_inv) where XtWX_S_inv is the (p, p)
    profiled-intercept slope inverse from the final iteration, reusable for
    REML trace terms.

    Parameters
    ----------
    X : DesignMatrix or ndarray
        Design matrix (per-group or dense).
    y : (n,) array
        Response variable.
    weights : (n,) array
        Fitting weights.  ``weight_semantics`` says what they mean, and
        decides only the likelihood size the published dispersion divides by;
        the working weights themselves are the same under either reading.
    family : Distribution
        GLM family (Poisson, Gamma, NB2, etc.).
    link : Link
        Link function.
    groups : list of GroupSlice
        Group structure.
    lambda2 : float or dict
        Smoothing penalty weight(s).
    offset : (n,) array, optional
        Offset term.
    beta_init : (p,) array, optional
        Warm-start coefficients.
    intercept_init : float, optional
        Warm-start intercept.
    max_iter : int
        Maximum IRLS iterations (default 100).
    tol : float
        Deviance convergence tolerance (default 1e-8).
    return_xtwx : bool
        If True, also return the final weighted Gram matrix X'WX. Used by the
        REML outer loop to avoid rebuilding X'WX in cheap iterations when W is
        held fixed.
    compute_rank_info : bool
        If False, skip data-subspace metadata used only by retained-fit
        inference. Intermediate REML fits still compute the coefficient and
        augmented decompositions needed for their objective and EDF.
    _defer_rank_info : list, optional
        With ``compute_rank_info=False``, a list to which a dense fit with
        statistics appends a zero-argument callable returning the
        ``RankInfo`` it skipped, bit-for-bit what ``compute_rank_info=True``
        attaches. For a caller that learns only after the fit whether it is
        the one published (NB2 auto-theta REML refits).
    _return_working_system : bool
        Internal fREML performance-iteration mode. Return the centered system
        used for the last coefficient update instead of rebuilding it at the
        proposed coefficients. The authoritative final fit must leave this
        False so exported inference remains tied to the retained model.
    _compute_fit_statistics : bool
        Internal optimization switch. If False, omit EDF and scale summaries
        that the fREML outer loop does not consume. The authoritative final
        fit must leave this True.
    _compensate_centred_intercept : bool
        Internal switch for in-loop REML fits that compute statistics (the
        bootstrap, and traced candidates and trials): False keeps their eta
        the solver's ``alpha + X~ beta`` bit for bit.  With it and
        ``_compute_fit_statistics`` True, a centred Gaussian identity fit
        publishes its intercept as the compensated pair ``(alpha, alpha_lo)``
        (``mode_score.centred_intercept_remainder``) and its deviance and
        scale at that predictor.
    _centred_init : (float, ndarray), optional
        The warm start's centred state ``(alpha, c)``: its predictor is
        ``alpha + (X - 1 c') beta_init + offset`` (``PIRLSResult.centred_intercept``
        and ``state_center``; ``centred_warm_start``).  The fit carries it to
        its own centre exactly instead of taking it back from
        ``intercept_init``, whose rounding cancels ``c' beta`` at a column's
        offset.  Ignored without ``beta_init`` (the state's own ``beta``) or
        when ``intercept_init`` is not the start.
    _compute_reml_geometry : bool
        Internal switch. If False, omit the generic profiled slope inverse,
        determinant, and rank. This requires both retained rank metadata and
        fit statistics to be disabled. Public and terminal fits must leave
        this True.
    _newton_latch : list of one bool, optional
        Internal, shared by the PIRLS solves of one REML fit.  A Gamma/log
        solve that switched from Fisher to Newton sets it, and a later solve
        of the fit that finds it set starts on Newton steps.  ``None`` (the
        default) shares nothing.
    _working_newton : bool
        Internal, read only with ``_return_working_system``: the fREML
        performance iteration's update takes observed (Newton) rows instead
        of Fisher's, for a pair whose observed rows are never negative
        (``FamilyLinkPair.observed_rows_concave``).  The discrete optimizer
        asks for it when the pair's binned REML curvature is observed
        (``classify_binned_reml_curvature``), so its working model is the
        criterion it publishes.
    _use_observed_newton : bool
        Internal curvature switch. When enabled, a fit whose observed rows
        are never negative and whose Fisher weights vary (Tweedie/log, NB2/log,
        binomial probit and cloglog) takes exact observed-Newton steps on
        every iteration; a Gamma/log fit, whose Fisher weights are constant,
        starts on Fisher scoring and switches to Newton only when its resolved
        score is measured to stall (``_IRLSDirectCurvaturePolicy``) or when
        ``_newton_latch`` is set; a rejected step never switches the curvature.
        As to this switch, unsupported pairs and
        constrained routes retain Fisher scoring, and the fREML performance
        iteration (``_return_working_system``) takes Newton rows only when
        ``_working_newton`` asks.  The binomial/log mean space's Newton steps
        are separate: they run on the dense, QP and structured routes once its
        certificate engages them (``_IRLSDirectMeanSpaceOverlay``).  Public
        callers should leave this True.
    _deviance_init : float, optional
        Previously evaluated deviance at ``beta_init``/``intercept_init``.
        Used by private fREML steps to avoid repeating a full response scan.
    record_diagnostics : bool
        If True, record per-iteration W/mu/eta stats on the result.
    S_override : (p, p) ndarray, optional
        Pre-built penalty matrix.  When provided, skips internal
        ``_build_penalty_matrix`` call entirely.
    reml_penalties : list of PenaltyComponent, optional
        Forwarded to ``_build_penalty_matrix`` for the multi-penalty path.

    Returns
    -------
    result : PIRLSResult
    XtWX_S_inv : (p, p) ndarray
        Slope block of the full augmented Hessian inverse after profiling the
        intercept: ``(X_c' W X_c + S)^+``.
    """

    X: NDArray | DesignMatrix
    y: NDArray
    weights: NDArray
    family: Distribution
    link: Link
    groups: list[GroupSlice]
    lambda2: float | dict[str, float]
    offset: NDArray | None = None
    beta_init: NDArray | None = None
    intercept_init: float | None = None
    max_iter: int = 100
    tol: float = 1e-8
    return_xtwx: bool = False
    profile: dict | None = None
    cache_out: dict | None = None
    record_diagnostics: bool = False
    direct_solve: str = "auto"
    convergence: str = "deviance"
    S_override: NDArray | None = None
    reml_penalties: list[PenaltyComponent] | None = None
    debug_recorder: Any = None
    debug_context: dict[str, object] | None = None
    compute_rank_info: bool = True
    _return_working_system: bool = False
    _compute_fit_statistics: bool = True
    _compute_reml_geometry: bool = True
    _retain_reml_decomposition: bool = False
    _use_observed_newton: bool = True
    _working_newton: bool = False
    _newton_latch: list[bool] | None = None
    _deviance_init: float | None = None
    trace_run: TraceRun | None = None
    trace_purpose: str = "fit"
    separation: str = "warn"
    _: KW_ONLY
    weight_semantics: str
    _weight_unit: bool = False
    _initial_data_reuse: _InitialDataReuse | None = None
    _raw_moment_policy: CenteringState | None = None
    _fisher_data_reuse: _FisherDataReuse | None = None
    _laplace_excluded: tuple[int, ...] = ()
    _mode_bar: float | None = None
    _compensate_centred_intercept: bool = True
    _centred_init: tuple[float, NDArray] | None = None
    _centred_init_intercept: float | None = None
    _defer_rank_info: list[Callable[[], RankInfo]] | None = None
    # Shared by the PIRLS solves of one REML fit: which rows a binomial fit reads where the working
    # clip holds one (``solvers.clip_rows``). A logit solve moves it to the likelihood's rows when
    # it starts; a probit or cloglog solve ending on a row held against its outcome moves it, and a
    # later solve that finds it moved starts on them. None shares nothing.
    _clip_rows: ClipRows | None = None
    # This solve's exported rows are the ones a model publishes (covariance, EDF): a binomial pair with
    # tail rows then exports the likelihood's information on every held row. In-loop REML solves leave
    # it False, so the search reads its usual rows unless the fit moved to the likelihood's.
    _published: bool = False
    # A search discards this in-loop solve's state where it ends on the mean-space wall: a
    # candidate, trial or restoration probe it rejects there. Such a solve ends at its wall
    # verdict. Any other is carried to the constrained maximum on the wall
    # (``_mean_space._constrained_maximum``), since its caller reads the state: a model publishes
    # it, or a search seeds, starts or decides from it.
    _wall_state_discarded: bool = False
    _settled: Settled | None = None

    def run(self) -> tuple[PIRLSResult, NDArray] | tuple[PIRLSResult, NDArray, NDArray]:
        self._setup_design()
        self.recorder = recorder = _IRLSDirectRecorder(self)
        self._setup_routes()
        self._setup_systems()
        recorder.start()
        self._setup_loop()
        settled = self._settled
        if settled is not None and settled.result is not None:
            it = self._settle(settled)
        else:
            it = self._iterate(0)
            clip = self.clip
            if clip is not None and not clip.likelihood and clip.moves_to_likelihood(self, it):
                # the loop ended on a row the clip holds against its outcome: the
                # iterations left solve the likelihood's own rows from there
                it = self._iterate(it + 1)
        recorder.stop(it)
        self._finish(it)
        self._terminal_rows()
        recorder.profile_fit(self, it)
        # the step's finaliser: the retained model's geometry
        output = self._publish(it, self.step.finalise(self))
        return output if settled is None else settled.take(output, self.qp)

    def _settle(self, settled: Settled) -> int:
        """Stand where ``settled`` ended, in place of the loop; its last iteration."""
        result, qp = settled.result, self.qp
        assert result is not None
        self._working(0)
        self.retained, self.dev, self.step_rejected = self.committed, self.committed.deviance, False
        self.converged = result.converged
        self.termination_reason = result.termination_reason or "converged"
        # its own finding stands (``Settled.take``)
        self.separation = "ignore"
        if qp is not None:
            qp.active_set, qp.retained_converged = settled.active_set, settled.certified
        return result.n_iter - 1

    def _iterate(self, first: int) -> int:
        """Run the loop from iteration ``first`` until a verdict or the budget ends it; the last iteration."""
        step, stop_rule, recorder = self.step, self.stop_rule, self.recorder
        search = self.trial_search.search
        for it in range(first, self.max_iter):
            self._working(it)
            if step.propose(self, it):
                break
            search(self, it)
            stop_rule.judge(self, it)
            recorder.iteration(self, it)
            # Taken from the state the iteration started at, before the retained
            # state is committed, because the post-loop separation backstop needs
            # the final iteration's movement: read after the loop it would compare
            # the retained state with itself, identically zero under budget
            # exhaustion, and any stagnation test on it would be vacuous.
            dev, dev_prev = self.dev, self.committed.deviance
            deviance_relative_change = abs(dev - dev_prev) / (abs(dev_prev) + 1)
            self.deviance_relative_change = deviance_relative_change
            logger.info(
                "  irls_direct iter=%3d  dev=%12.1f  delta=%10.2e",
                it + 1,
                dev,
                deviance_relative_change,
            )

            if not np.isfinite(dev):
                logger.warning(f"IRLS direct non-finite deviance at iter={it + 1}: dev={dev:.2e}")
                break
            if recorder.record_debug_rows:
                recorder.debug_row(self, it)

            if self.step_rejected:
                if self.termination_reason == "continue":
                    continue
                logger.warning(
                    "IRLS direct rejected all trial steps at iter=%d; restored committed state",
                    it + 1,
                )
                break

            self.committed = self.retained
            if self.converged_this_iter:
                self.converged = True
                break
            if self.score_stagnated:
                break
        return it

    def _setup_design(self) -> None:
        X, family, link, groups, weights = self.X, self.family, self.link, self.groups, self.weights
        offset, S_override, intercept_init = self.offset, self.S_override, self.intercept_init
        self.pair = pair = pair_of(family, link)
        if isinstance(X, DesignMatrix):
            dm = X
        else:
            from superglm.solvers.pirls import _wrap_dense_X

            dm = _wrap_dense_X(X, groups)

        n = dm.n
        p = dm.p
        gms = dm.group_matrices

        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (n,):
            raise ValueError("weights must match the design row count")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("weights must be finite and non-negative")
        # REML and moment-reuse callers retain their existing units. Only the
        # ordinary model fit opts in, and it discards the returned inverse.
        use_weight_unit = (
            self._weight_unit
            and self.cache_out is None
            and not self.return_xtwx
            and not self._return_working_system
            and self.S_override is None
            and self._deviance_init is None
            and self._initial_data_reuse is None
            and self._fisher_data_reuse is None
        )
        if use_weight_unit:
            w_max = float(np.max(weights, initial=0.0))
            has_positive_weight = w_max > 0.0
        else:
            has_positive_weight = bool(np.any(weights > 0.0))
        if not has_positive_weight:
            raise ValueError("weights must contain at least one positive value")
        self._physical_weights = weights
        self.weight_exponent = 0
        if use_weight_unit:
            self.weight_exponent = objective_weight_exponent(
                w_max,
                gms,
                groups,
                self.lambda2,
                self.reml_penalties,
                response=self.y,
                offset=offset,
                family=family,
                link=link,
            )
            if self.weight_exponent:
                weights = np.ldexp(weights, self.weight_exponent)
                self.lambda2 = scale_penalties(self.lambda2, self.weight_exponent)
        objective_merit_scale = _irls_objective_scale(y=self.y, weights=weights, family=family)

        structured_decision = resolve_structured_backend(
            gms,
            groups,
            direct_solve=self.direct_solve,
            coefficient_width=p,
            lambda2=self.lambda2,
            S_override=S_override,
            nesting_cache=getattr(dm, "_structured_layout_cache", None),
            wall_constrained=self.pair.mean_space_violation is not None,
        )
        if (
            structured_decision.use_structured
            and S_override is None
            and self.reml_penalties is None
        ):
            reason = (
                "the structured candidate requires compact reml_penalties "
                "when S_override is not supplied"
            )
            if self.direct_solve == "structured":
                raise ValueError(f"direct_solve='structured' is ineligible: {reason}.")
            structured_decision = replace(
                structured_decision,
                use_structured=False,
                fallback_reason=reason,
            )
        _use_structured = structured_decision.use_structured
        _direct_fallback_reason = structured_decision.fallback_reason
        # The structured step is chosen with its route, from the structure alone,
        # because its layout fixes the state's centre; QR or Gram is chosen in
        # ``_setup_systems``.
        _state_center: NDArray | None = None
        if _use_structured:
            self.step = step = _IRLSDirectStructuredStep(dm, groups, structured_decision)
            _state_center = step.state_centre(weights, p)

        if offset is None:
            offset = np.zeros(n)

        beta = self.beta_init.copy() if self.beta_init is not None else np.zeros(p)

        if intercept_init is not None:
            intercept = intercept_init
        else:
            intercept = coefficient_initial_intercept(
                distribution=family,
                link=link,
                y=self.y,
                sample_weight=weights,
            )
        # Whether the default start below was lowered into the family's mean space
        # (binomial/log; a start raised into an inverse link's domain is not).
        _start_lowered = False
        if intercept_init is None and (
            pair.mean_space_violation is not None or pair.link_domain_violation is not None
        ):
            # The domain guards below keep every accepted state inside the mean
            # space and the link's domain only from a start inside them, and the
            # default intercept is chosen before the offset: move it until the
            # start is inside (``irls_state.interior_start_intercept``), or move
            # every coefficient where the intercept cannot (``interior_start``).
            # A caller's warm start is moved into the link's domain below.
            base_eta = dm.matvec(beta) + offset if np.any(beta) else offset
            start_intercept = interior_start_intercept(
                family,
                link,
                intercept + base_eta,
                weights,
                intercept,
                level=intercept,
                y=self.y,
                base_eta=base_eta,
                has_features=bool(p > 0),
            )
            interior = interior_start(dm, offset, weights, family, link, beta, start_intercept)
            if interior is not None:
                beta, start_intercept = interior
            if interior is not None or start_intercept != intercept:
                intercept = start_intercept
                self._deviance_init = None
                _start_lowered = pair.mean_space_violation is not None
        elif pair.link_domain_violation is not None:
            # A warm start outside the link's domain is raised the same way, to
            # the default start's level ``g(mean)``. Step halving keeps states
            # inside only from a start inside (Marschner 2011), and a clipped row
            # outside carries a Fisher weight no solve can use. A warm start that
            # carries its centred state is read in it (design §3.8), not by
            # cancelling X beta against the raw intercept.
            _centred_init = self._centred_init
            is_centred_warm = _centred_init is not None and np.shape(_centred_init[1]) == beta.shape
            if (
                _state_center is None
                and not _use_structured
                and hasattr(dm, "group_matrices")
                and (is_centred_warm or np.any(beta))
            ):
                _state_center = prior_weighted_centre(dm, weights)
            use_centred_eval = is_centred_warm or (
                _state_center is not None and _state_center.shape == beta.shape and np.any(beta)
            )
            eval_centre: NDArray | None = None
            eval_alpha = float(intercept)
            if use_centred_eval:
                if is_centred_warm:
                    assert _centred_init is not None
                    warm_alpha = float(_centred_init[0])
                    warm_centre_arr = np.asarray(_centred_init[1], dtype=np.float64)
                    eval_centre = (
                        _state_center
                        if (_state_center is not None and _state_center.shape == beta.shape)
                        else warm_centre_arr
                    )
                    eval_alpha = warm_alpha + (
                        0.0
                        if eval_centre is warm_centre_arr
                        else math.fsum((eval_centre - warm_centre_arr) * beta)
                    )
                else:
                    assert _state_center is not None
                    eval_centre = _state_center
                    eval_alpha = float(intercept) + math.fsum(eval_centre * beta)
                x_centred_warm = centred_matvec(dm, beta, eval_centre)
                # Evaluate in the exact addition order and centre used at commit.
                start_eta = (eval_alpha + x_centred_warm) + offset
            else:
                base_eta_warm = dm.matvec(beta) + offset if np.any(beta) else offset
                start_eta = intercept + base_eta_warm
            if pair.link_domain_violation(start_eta, weights):
                new_anchor = interior_start_intercept(
                    family,
                    link,
                    start_eta,
                    weights,
                    eval_alpha if use_centred_eval else intercept,
                    level=coefficient_initial_intercept(
                        distribution=family, link=link, y=self.y, sample_weight=weights
                    ),
                    y=self.y,
                    base_eta=x_centred_warm if use_centred_eval else base_eta_warm,
                    add_offset=offset if use_centred_eval else None,
                    has_features=bool(p > 0),
                )
                if use_centred_eval:
                    assert eval_centre is not None
                    self._centred_init = (new_anchor, eval_centre)
                    intercept = new_anchor - math.fsum(eval_centre * beta)
                    self._centred_init_intercept = intercept
                else:
                    intercept = new_anchor
                self._deviance_init = None

        # Dense paths retain the existing p x p penalty oracle. Structured paths
        # add each penalty directly to A or d, unless a caller already supplied a
        # dense override (which remains authoritative).
        S: NDArray | None
        if _use_structured:
            S = None if S_override is None else np.asarray(S_override, dtype=np.float64)
        elif S_override is not None:
            S = S_override
        else:
            S = _build_penalty_matrix(
                gms, groups, self.lambda2, p, reml_penalties=self.reml_penalties
            )
        self.dm, self.n, self.p, self.gms, self.weights = dm, n, p, gms, weights
        self.offset, self.objective_merit_scale = offset, objective_merit_scale
        self.structured_decision, self._use_structured = structured_decision, _use_structured
        self._direct_fallback_reason, self._state_center = _direct_fallback_reason, _state_center
        self.beta, self.intercept, self._start_lowered, self.S = beta, intercept, _start_lowered, S
        from superglm.inference.covariance import declared_penalty_factor

        self.penalty_rows = declared_penalty_factor(
            gms, groups, groups, self.lambda2, self.reml_penalties, S_override
        )
        # diag(S), formed once per call on first use by the mode score (S is fixed)
        self._penalty_curvature: list[NDArray] = []

    def penalty_matvec(self, beta_values: NDArray, *, magnitude: bool = False) -> NDArray:
        """Apply the fitted penalty without expanding an identity random-effect block.

        With ``magnitude``, return ``|S| |beta|``, the magnitude this product
        sums, which bounds its rounding componentwise.
        """
        S, lambda2 = self.S, self.lambda2
        values = np.asarray(beta_values, dtype=np.float64)
        if magnitude:
            values = np.abs(values)
        if S is not None:
            return (np.abs(S) if magnitude else S) @ values
        if self.reml_penalties is None:  # pragma: no cover - validated above
            raise RuntimeError("Structured penalty components are unavailable.")
        from superglm.reml.penalty_algebra import (
            penalty_component_magnitude_matvec,
            penalty_component_matvec,
        )

        apply = penalty_component_magnitude_matvec if magnitude else penalty_component_matvec
        product = np.zeros_like(values)
        for component in self.reml_penalties:
            lam = float(lambda2[component.name]) if isinstance(lambda2, dict) else float(lambda2)
            if lam == 0.0:
                continue
            product[component.group_sl] += lam * apply(
                component,
                values[component.group_sl],
                self.gms[component.group_index],
            )
        return product

    def penalty_rounding(self) -> int:
        """``k`` with ``fl(S v)`` within ``gamma_k fl(|S| |v|)`` (``penalty_product_rounding``)."""
        from superglm.reml.penalty_algebra import penalty_product_rounding

        return penalty_product_rounding(self.p, None if self.S is not None else self.reml_penalties)

    def penalty_curvature(self) -> NDArray:
        """``diag(S)``: the dense penalty's diagonal, or the components' without forming ``S``."""
        lambda2, reml_penalties = self.lambda2, self.reml_penalties
        if self.S is not None:
            return np.diag(self.S).astype(np.float64, copy=True)
        from superglm.reml.identified import penalty_diagonal

        lambdas = (
            lambda2
            if isinstance(lambda2, dict)
            else {component.name: float(lambda2) for component in reml_penalties or ()}
        )
        return penalty_diagonal(self.p, lambdas, reml_penalties)

    def penalty_quadratic(self, beta_values: NDArray) -> float:
        values = np.asarray(beta_values, dtype=np.float64)
        return float(values @ self.penalty_matvec(values))

    def mode_residual(
        self,
        beta_values: NDArray,
        intercept_value: float,
        mu_values: NDArray,
        eta_values: NDArray,
        centred_intercept: float | None = None,
        resolve_cap: float = MODE_RESOLVE_CAP,
    ) -> ModeResidual:
        """The observed-REML certificate's score at an iterate (``convergence="mode_score"``).

        The row score from Fisher rows (the score itself does not depend on
        the curvature the rows carry), centred on the system the last solve
        linearised about (``_score_centre``), its floors and weak tests
        resolved once every relative score is within ``MODE_RESOLVE_CAP``
        (``solvers.mode_score``).  The floors read the iterate's intercept
        about ``mean_x``; a centred state reads it from its own ``alpha`` and
        the offset of ``mean_x`` from the centre (``_system_offset_mean``), not
        from the raw intercept, which cancels ``c' beta`` at a column's offset.
        """
        _penalty_curvature = self._penalty_curvature
        assert self._score_centre is not None
        mean_x, sum_w, diagonal, excluded_indices, offset_mean, unresolved = self._score_centre
        rows = coefficient_working_rows(
            distribution=self.family,
            link=self.link,
            y=self.y,
            mu=mu_values,
            eta=eta_values,
            sample_weight=self.weights,
            prefer_observed=False,
        )
        # the origin of the rows' response: a held row's is its unclipped predictor
        origin, clip = eta_values, self.clip
        if clip is not None and clip.likelihood:
            origin = self.eta_unclipped
            rows = clip.patched(self, rows, origin, eta_values, mu_values, observed=False)
        with np.errstate(invalid="ignore", divide="ignore"):
            scale = np.sqrt(np.abs(diagonal) / sum_w)
        excluded = np.zeros(self.p, dtype=bool)
        excluded[list(excluded_indices)] = True
        # the slopes the REML fit's Laplace approximation leaves out
        # (``reml.identified``, design §3.9): flagged and kept, never gated
        excluded[list(self._laplace_excluded)] = True
        if centred_intercept is None or offset_mean is None:
            shift = float(mean_x @ beta_values)
            alpha = float(intercept_value) + shift
            eta_tilde = eta_values - self.offset - float(intercept_value) - shift
        else:
            shift = float(offset_mean @ beta_values)
            alpha = float(centred_intercept) + shift
            eta_tilde = eta_values - self.offset - float(centred_intercept) - shift
        if not _penalty_curvature:
            _penalty_curvature.append(self.penalty_curvature())
        return penalized_mode_residual(
            dm=self.dm,
            row_score=rows.weights * (rows.response - origin),
            fisher_weights=rows.weights,
            positive_prior=self.weights > 0.0,
            mean_x=mean_x,
            centered_scale=np.where(np.isfinite(scale), scale, 0.0),
            alpha=alpha,
            eta_tilde=eta_tilde,
            penalty_score=self.penalty_matvec(beta_values),
            penalty_magnitude=self.penalty_matvec(beta_values, magnitude=True),
            penalty_curvature=_penalty_curvature[0],
            sum_w=sum_w,
            bar=self.mode_bar,
            excluded=excluded,
            resolve_cap=resolve_cap,
            penalty_rounding=self.penalty_rounding(),
            unresolved=unresolved,
        )

    def evaluate_state(
        self,
        beta_values: NDArray,
        intercept_value: float,
        *,
        phase: str,
        iteration: int,
        alpha: float | None = None,
        deviance: float | None = None,
        eta_unclipped: NDArray | None = None,
        enclosing_proposal_state_id: int | None = None,
        emit_trace: bool = True,
        centred_intercept: float | None = None,
    ) -> _IRLSState:
        recorder, _state_center = self.recorder, self._state_center
        if recorder.trace_enabled:
            trace_run = recorder.trace_run
            assert trace_run is not None
            state_id = trace_run.next_state_id()
            evaluation_id = trace_run.next_evaluation_id()
        else:
            state_id = None
            evaluation_id = None
        if _state_center is not None:
            # Keep the state as (alpha, beta) about the fixed prior-weighted
            # centre, with eta = alpha + X~ beta + offset and the raw intercept
            # derived from it; a state entering from raw coordinates (initial
            # or warm start) is centred once.
            shift = math.fsum(_state_center * np.asarray(beta_values, dtype=np.float64))
            if centred_intercept is None:
                centred_intercept = float(intercept_value) + shift
            if eta_unclipped is None:
                started = time.perf_counter()
                eta_unclipped = (
                    centred_intercept
                    + centred_matvec(self.dm, beta_values, _state_center)
                    + self.offset
                )
                recorder.eta_formed(time.perf_counter() - started)
            intercept_value = centred_intercept - shift
        state = _evaluate_irls_state(
            self.dm,
            self.y,
            self.weights,
            self.family,
            self.link,
            self.offset,
            beta_values,
            intercept_value,
            deviance=deviance,
            eta_unclipped=eta_unclipped,
            state_id=state_id,
            evaluation_id=evaluation_id,
            basis_id=recorder.trace_basis_id,
            lambdas=recorder.resolved_lambdas,
            eta_clock=recorder.eta_formed,
        )
        clip = self.clip
        if clip is not None and clip.likelihood and deviance is None:
            state = replace(state, deviance=clip.deviance(self, state))
        state = replace(
            state,
            penalized_deviance=float(state.deviance + self.penalty_quadratic(state.beta)),
        )
        if centred_intercept is not None:
            state = replace(state, centred_intercept=float(centred_intercept))
        if emit_trace:
            recorder.emit_evaluation(
                state,
                phase=phase,
                iteration=iteration,
                alpha=alpha,
                enclosing_proposal_state_id=enclosing_proposal_state_id,
                deviance_reused=deviance is not None,
            )
        return state

    def _setup_routes(self) -> None:
        family, link, groups = self.family, self.link, self.groups
        _state_center, compute_rank_info = self._state_center, self.compute_rank_info
        _return_working_system = self._return_working_system
        # ── Constrained QP support (monotone splines) ──
        # The step with linear constraints is chosen with its route: it builds
        # the constraint system, fixed for the whole fit, which the feasibility
        # contract reads whatever the step (``qp``; ``None`` without constraints).
        has_constraints = any(g.constraints is not None for g in groups)
        qp = _IRLSDirectQPStep(groups, self.p, family, link) if has_constraints else None
        self.qp = qp
        if qp is not None:
            self.step = qp

        if (
            _state_center is None
            and not self._use_structured
            and hasattr(self.dm, "group_matrices")
        ):
            # The nested chain's centred state on gram's centred system too: eta
            # about the fixed prior-weighted centre, so a column at 1e8
            # contributes rows of its spread, not of its offset, and the
            # objective the line search compares keeps its digits (stage-1
            # verifier: a raw-1e8 column left the penalized deviance noisy at
            # 1e-11 relative, so no Newton step near the mode was accepted and
            # the score stalled at 1e-6).
            _state_center = prior_weighted_centre(self.dm, self.weights)
        if compute_rank_info and self._defer_rank_info is not None:
            raise ValueError("deferred rank metadata requires compute_rank_info=False")
        if (not self._compute_fit_statistics and compute_rank_info) or (
            _return_working_system and (compute_rank_info or has_constraints)
        ):
            raise ValueError("intermediate REML shortcuts require rank metadata to be disabled")
        if not self._compute_reml_geometry and (compute_rank_info or self._compute_fit_statistics):
            raise ValueError(
                "omitting generic REML geometry requires rank metadata and fit statistics "
                "to be disabled"
            )
        # The curvature of the working rows, decided here once from the family,
        # the link and the route, and switched at most once by the stop rule.
        self.curvature = _IRLSDirectCurvaturePolicy(
            family,
            link,
            self.y,
            self.weights,
            use_observed_newton=self._use_observed_newton,
            working_newton=self._working_newton,
            return_working_system=_return_working_system,
            latch=self._newton_latch,
            has_constraints=has_constraints,
            use_structured=self._use_structured,
        )
        self._state_center = _state_center

    def _setup_systems(self) -> None:
        dm, family, link, groups, gms = self.dm, self.family, self.link, self.groups, self.gms
        has_constraints = self.qp is not None
        _use_structured, _raw_moment_policy = self._use_structured, self._raw_moment_policy
        _fisher_data_reuse = self._fisher_data_reuse
        # The fit's one step method, chosen here unless it is structured
        # (``_setup_design``) or QP (``_setup_routes``): QR materialises the
        # full design once.
        # Constrained QP requires Gram path — force it if constraints present;
        # a design with no columns has nothing to factor, and the Gram path solves
        # its intercept
        _use_qr = self.direct_solve == "qr" and self.p > 0 and not has_constraints
        # The binomial/log mean space's overlay, ``None`` for a family and link
        # whose means cannot leave their space: its certificate judges every
        # route, and its Newton steps are available off the QR route (whose
        # least squares cannot carry a zero-curvature row's score) and the fREML
        # performance iteration.
        self.mean_space = (
            None
            if self.pair.mean_space_violation is None
            else _IRLSDirectMeanSpaceOverlay(
                available=not (_use_qr or self._return_working_system),
                start_lowered=self._start_lowered,
                wall_checked=not self._return_working_system,
                published=self._published,
                adopts_maximum=not self._wall_state_discarded,
            )
        )
        # The working clip's overlay, ``None`` unless the clip can hold a
        # binomial row against its outcome (``FamilyLinkPair.clip_can_hold_against``).
        self.clip = (
            _IRLSDirectClipOverlay(family, link, self._clip_rows, self.convergence)
            if self.pair.clip_can_hold_against
            else None
        )
        if self.clip is not None and self.clip.likelihood:
            self.curvature.newton_on_likelihood_rows()
        if not (_use_structured or has_constraints):
            self.step: _IRLSDirectStep = (
                _IRLSDirectQRStep(gms, self.S, self.p, self.penalty_rows)
                if _use_qr
                else _IRLSDirectDenseStep()
            )

        dm.execution_plan.validate_group_spans(groups)
        _centering_state = CenteringState()
        fixed_owners = ()
        if _raw_moment_policy is not None or _fisher_data_reuse is not None:
            # A negative route choice is safe for changed W; no accepted preflight,
            # weighted system or penalty survives. Fixed-coordinate QP is eligible.
            fixed_owners = (
                (dm, dm.execution_plan, family, link, *gms, *groups)
                if type(dm) is DesignMatrix
                and self.pair.keys_fixed_caches
                and all(
                    type(gm)
                    in (
                        CategoricalGroupMatrix,
                        DenseGroupMatrix,
                        SparseSSPGroupMatrix,
                        SupportCompressedSSPGroupMatrix,
                    )
                    for gm in gms
                )
                and all(
                    type(group) is GroupSlice
                    and (
                        group.constraints is None or type(group.constraints) is LinearConstraintSet
                    )
                    for group in groups
                )
                and not (_use_qr or _use_structured)
                and self.debug_recorder is None
                and self.trace_run is None
                else ()
            )
            if _raw_moment_policy is not None:
                _centering_state.raw_moment_eligible = _raw_moment_policy.seed_raw_rejection(
                    fixed_owners
                )
                if not fixed_owners:
                    _raw_moment_policy = None
        if _fisher_data_reuse is not None and not (
            fixed_owners and type(family) is Gamma and type(link) is LogLink and not has_constraints
        ):
            _fisher_data_reuse.clear()
            _fisher_data_reuse = None
        self._constant_centered_cache: CenteredSystem | None = None
        self._constant_centered_z: NDArray | None = None
        # the factor certificate and its one-entry cache (``_certify_centered_factor``)
        self.certify_centered_factor = partial(
            _certify_centered_factor, dm, _fisher_data_reuse, [None]
        )
        # the last Gram decomposition and the matrix it was taken of (``_authoritative_gram_rank``)
        self.authoritative_gram_rank = partial(_authoritative_gram_rank, dm, [None], self.groups)
        _initial_data_pair = (type(family) is Poisson and type(link) is LogLink) or (
            type(family) is Gaussian
            and type(link) is IdentityLink
            and self.pair.linear_model
            and self.pair.link_is_shipped
        )
        _initial_data_pending = (
            self._initial_data_reuse is not None
            and _initial_data_pair
            and serves_initial_data(dm)
            and self.direct_solve != "qr"
            and not (_use_qr or _use_structured or has_constraints)
            and self.debug_recorder is None
            and self.trace_run is None
        )
        # Canonicalize valid weight-semantics strings to module constants so the
        # identity check in ``_SystemData.take`` distinguishes changed contracts
        # without missing on non-interned copies of the same contract name.
        _semantics_key = {
            PRIOR_WEIGHTS: PRIOR_WEIGHTS,
            FREQUENCY_WEIGHTS: FREQUENCY_WEIGHTS,
            CASE_WEIGHTS: CASE_WEIGHTS,
        }.get(self.weight_semantics, self.weight_semantics)
        # An entry compares these objects by identity, and holds them for the owner's run. It
        # relies on the synchronous fixed-coordinate optimizer contract (in-place edits to a
        # group's underlying arrays are outside the contract, matching ``_FisherDataReuse``); a
        # new design or replaced group matrix misses, and weights/response compare bit for bit.
        self._initial_data_key = (
            (
                dm,
                dm.execution_plan,
                family,
                link,
                _semantics_key,
                *gms,
            )
            if _initial_data_pending
            else None
        )
        self._centering_state = _centering_state
        self.fixed_owners = fixed_owners
        self._raw_moment_policy, self._fisher_data_reuse = _raw_moment_policy, _fisher_data_reuse
        self._initial_data_pending = _initial_data_pending

    def get_centered_system(
        self, W_current: NDArray, z_off_current: NDArray, *, retain: bool = False
    ) -> CenteredSystem:
        """The centred system at the working weights and response.

        The fit's first system is served from the owner's entries when they hold these weights
        (``_InitialDataReuse``); ``retain`` hands the built system's data to the owner as the
        initial system of a fit that starts from this one's end.
        """
        _centering_state, curvature = self._centering_state, self.curvature
        # read on every call: the Gamma/log switch turns it off mid-fit
        _can_reuse_weighted_gram = curvature.weighted_gram_reuse
        _constant_centered_cache = self._constant_centered_cache
        initial = self._initial_data_pending
        reuse = self._initial_data_reuse if initial or (retain and self._initial_data_key) else None
        self._initial_data_pending = False
        before = replace(_centering_state) if reuse is not None else None
        if initial:
            penalty = np.asarray(self.S, dtype=float)
            if penalty.shape != (self.dm.p, self.dm.p):
                raise ValueError("penalty must have shape (p, p)")
            reused = reuse.take(
                self._initial_data_key,
                W_current,
                z_off_current,
                _centering_state,
                penalty,
            )
            if reused is not None:
                system = replace(reused, penalty_rows=self.penalty_rows)
                if (
                    self._raw_moment_policy is not None
                    and _centering_state.raw_moment_eligible is False
                ):
                    self._raw_moment_policy.raw_moment_eligible = False
                if _can_reuse_weighted_gram:
                    # Mirror the fresh path so the fit's own terminal system reuses
                    # this constant-weight system rather than rebuilding it.
                    self._constant_centered_cache = system
                    self._constant_centered_z = z_off_current.copy()
                return system
        if (
            _can_reuse_weighted_gram
            and _constant_centered_cache is not None
            and self._constant_centered_z is not None
        ):
            if np.array_equal(z_off_current, self._constant_centered_z):
                return _constant_centered_cache
            self._constant_centered_cache = refresh_centered_rhs(
                system=_constant_centered_cache,
                dm=self.dm,
                W=W_current,
                z_off=z_off_current,
            )
            self._constant_centered_z = z_off_current.copy()
            return self._constant_centered_cache
        # reuse is off whenever the rows are observed (``_IRLSDirectCurvaturePolicy``)
        fisher = self._fisher_data_reuse if _can_reuse_weighted_gram else None
        data = (
            fisher.take((*self.fixed_owners, self.weight_semantics), W_current)
            if fisher is not None
            else None
        )
        system = build_centered_system(
            dm=self.dm,
            W=W_current,
            z_off=z_off_current,
            penalty=np.asarray(self.S),
            centering_state=_centering_state,
            profile=self.profile,
            _data=data,
        )
        if fisher is not None and fisher.data is None:
            fisher.remember(W_current, system)
        if self.penalty_rows is not None:
            system = replace(system, penalty_rows=self.penalty_rows)
        if self._raw_moment_policy is not None and _centering_state.raw_moment_eligible is False:
            self._raw_moment_policy.raw_moment_eligible = False
        if initial:
            reuse.remember(
                self._initial_data_key,
                W_current,
                z_off_current,
                before,
                _centering_state,
                system,
            )
        if reuse is not None and retain:
            reuse.retain_final(
                self._initial_data_key,
                W_current,
                z_off_current,
                before,
                _centering_state,
                system,
            )
        if _can_reuse_weighted_gram:
            self._constant_centered_cache = system
            self._constant_centered_z = z_off_current.copy()
        return system

    def _setup_loop(self) -> None:
        _state_center = self._state_center
        self.converged = False
        self._last_working_centered: CenteredSystem | None = None
        # its mean_x less the state's centre (``_system_offset_mean``), None without one
        self._last_working_offset_mean: NDArray | None = None
        # convergence="mode_score": the centring of the certificate's score at the
        # iterate each solve linearised about -- (mean_x, sum_w, centred diagonal,
        # coefficients the factor truncated as weakly identified, mean_x less the
        # state's centre or None without one) -- or None on a
        # route that forms no centred system (linear constraints), which
        # keeps the coefficient-step test.
        self._score_centre: tuple | None = None
        # the certificate's bar (``mode_score.mode_certification_bar``): the REML
        # fit passes the one its stopping tolerance needs
        mode_bar = MODE_CERTIFICATION_BAR if self._mode_bar is None else float(self._mode_bar)
        self.stop_rule = _IRLSDirectConvergence(self.max_iter, mode_bar)
        self.trial_search = _IRLSDirectTrialSearch()
        # Re-centre a warm start onto this fit's centre directly:
        # alpha + (X - 1 c_warm') beta = alpha_c + (X - 1 c') beta gives
        # alpha_c = alpha + fsum((c - c_warm) beta), exact on every column the
        # two centres share. Rebuilding from the raw intercept instead would err
        # by u |c' beta| in every row's eta.
        centred_start: float | None = None
        if (
            self._centred_init is not None
            and _state_center is not None
            and self.beta_init is not None
            and self.intercept_init is not None
            and self.intercept
            == (
                self._centred_init_intercept
                if self._centred_init_intercept is not None
                else self.intercept_init
            )
        ):
            warm_alpha, warm_centre = self._centred_init
            warm_centre = np.asarray(warm_centre, dtype=np.float64)
            if warm_centre.shape == _state_center.shape:
                centred_start = float(warm_alpha) + math.fsum(
                    (_state_center - warm_centre) * self.beta
                )
        # Freeze the fit-entry state so iteration-one trial safety has a baseline.
        # The caller may pass the starting deviance. For a pair that moved to
        # the likelihood's rows later (probit, cloglog), that figure may come
        # from the clipped rows and is formed again; a logit fit reads it as
        # given because every solve starts on the likelihood's rows.
        clip = self.clip
        moved = clip is not None and clip.likelihood and not self.pair.starts_on_tail_rows
        committed = self.evaluate_state(
            self.beta,
            self.intercept,
            phase="initial",
            iteration=0,
            deviance=None if moved else self._deviance_init,
            centred_intercept=centred_start,
        )
        self.recorder.emit_state_commit(
            committed,
            iteration=0,
            fit_converged=False,
            convergence_value=None,
            termination_reason=None,
        )
        self.eta_unclipped = committed.eta_unclipped
        self.eta = committed.eta
        self.mu = committed.mu

        self.max_halving = 20  # max step-halving attempts per iteration
        self._consecutive_svd = 0  # for auto-mode warning
        # Declared, not bound: the stop rule's chain (``_IRLSDirectConvergence``)
        # and the final refusals are the whole set of reasons this solver can end
        # on, and declaring them against the shared vocabulary is what ties the
        # two together. A tenth reason invented there is a type error on its own
        # assignment until ``TerminationReason`` carries it, so the consumers that
        # switch on the field cannot be handed a string they have never been shown.
        self.termination_reason: TerminationReason
        self.mode_bar, self.committed = mode_bar, committed
        self.domain_guard_rejected = False
        self.representability_guard_rejected = False
        self._representability_boundary_rows = 0

    @property
    def working_response_eta(self) -> NDArray:
        """Origin of z before subtracting the offset in the working least squares."""
        if self.clip is not None and self.clip.likelihood:
            # every row's own predictor: a held row's response is about it
            return self.eta_unclipped
        offset = self.offset
        if offset is not None and type(self.family) is Tweedie and type(self.link) is LogLink:
            lower = (self.eta_unclipped < self.eta) & (offset < 0)
            if np.any(lower):
                # The guarded mean supplies score and curvature. A negative fixed
                # offset may itself cross the lower guard: retain its contribution
                # to z, while limiting the free predictor at the same guard as usual.
                origin = self.eta.copy()
                origin[lower] = np.maximum(
                    self.eta_unclipped[lower], self.eta[lower] + offset[lower]
                )
                return origin
        return self.eta

    def _working(self, it: int) -> None:
        committed, family, link = self.committed, self.family, self.link
        recorder, mean_space = self.recorder, self.mean_space
        self.rank_truncated: bool | None = None
        self.used_rank_certification = False
        self.proposal_centred_intercept: float | None = None

        # Working quantities from current eta/mu (already computed)
        _t0 = time.perf_counter()
        clip = self.clip
        if clip is not None and clip.likelihood:
            # the solver's rows inside the guard, the likelihood's on every held row
            guarded_rows = self.curvature.working_rows(self.mu, self.eta)
            working_rows = clip.patched(
                self,
                guarded_rows,
                self.eta_unclipped,
                self.eta,
                self.mu,
                observed=guarded_rows.curvature_source == "observed",
            )
        else:
            guarded_rows = working_rows = self.curvature.held_rows_guarded(
                self.curvature.working_rows(self.mu, self.working_response_eta),
                self.eta_unclipped,
                self.eta,
                self.mu,
                self.working_response_eta,
            )
        if it == 0:
            inspect_initial_precision(
                self.groups, working_rows, self.eta_unclipped, link, self.weights
            )
        W = working_rows.weights
        z = working_rows.response
        # the mean space's Newton rows once engaged, in score form
        # (``_IRLSDirectMeanSpaceOverlay.newton_rows``)
        newton_score: NDArray | None = None
        if mean_space is not None and mean_space.available:
            newton_rows = mean_space.newton_rows(self, committed)
            if newton_rows is not None:
                W, newton_score, z = newton_rows
        if working_rows.rejection_reason is not None:
            # Every accepted trial of an observed fit had finite rows (the
            # line search rejects the others), so only the entry state can
            # get here: the declared curvature has no step to take.
            raise ValueError(
                "IRLS direct cannot start: the observed-Newton rows of "
                f"{type(family).__name__} with a {type(link).__name__} are not finite at "
                "the starting coefficients."
            )
        if working_rows.curvature_source == "observed":
            recorder.count("irls_observed_newton_iters")
        self.working_eta_unclipped = self.eta_unclipped
        self.working_eta = self.eta
        self.working_mu = self.mu
        # the diagnostics read the working rows' own curvature; the separation
        # backstop reads Fisher's, which its bar was set on (``_separation_weight_ratio``)
        # A logit fit measures both on the guarded rows, where that bar was set:
        # held rows carry either the likelihood's own weight (which a large
        # offset alone makes tiny, a false alarm) or a settled row's raised
        # bound (which hides a drifting level).
        rated_rows = guarded_rows if self.pair.starts_on_tail_rows else working_rows
        positive_w_min, positive_w_max, w_ratio = _positive_working_weight_stats(rated_rows.weights)
        recorder.t_working += time.perf_counter() - _t0

        if w_ratio > 1e12:
            logger.debug(
                "IRLS direct iter=%d: extreme W ratio %.1e (positive W range [%.2e, %.2e])",
                it + 1,
                w_ratio,
                positive_w_min,
                positive_w_max,
            )
        self.working_rows, self.W, self.z, self.newton_score = working_rows, W, z, newton_score
        self.w_ratio = w_ratio

    def _finish(self, it: int) -> None:
        retained, family, link, beta = self.retained, self.family, self.link, self.beta
        weights, eta_unclipped, eta, mu = self.weights, self.eta_unclipped, self.eta, self.mu
        dev, converged, qp = self.dev, self.converged, self.qp
        termination_reason = self.termination_reason

        # A published Gaussian identity fit carries its centred intercept as the
        # compensated pair (alpha, alpha_lo): alpha's weighted mean rounds by a
        # kernel-dependent ulp or more, and alpha + (x - c) beta ties at every row
        # when alpha* is the midpoint of two adjacent floats, so a one-ulp signal
        # between two levels collapsed on some BLAS kernels.  The deviance and
        # scale published below are the compensated predictor's, the eta every
        # consumer reads (``mode_score.linear_predictor``).
        centred_intercept_lo: float | None = None
        if (
            self._compensate_centred_intercept
            and self._compute_fit_statistics
            and retained.centred_intercept is not None
            and self._state_center is not None
            and self.pair.linear_model
        ):
            contribution = centred_matvec(self.dm, beta, self._state_center)
            centred_intercept_lo = centred_intercept_remainder(
                self.y, weights, self.offset, retained.centred_intercept, contribution
            )
            if centred_intercept_lo is not None:
                contribution += centred_intercept_lo
                from superglm._family_link import working_mean

                eta_unclipped = (retained.centred_intercept + contribution) + self.offset
                eta = working_eta(family, link, eta_unclipped, weights)
                mu = working_mean(family, link, eta)
                dev = weighted_row_sum(weights, family.deviance_unit, self.y, mu)

        # Runtime separation backstop (issue #341).  Two terminal signatures mark
        # a coefficient that walked toward +/-infinity instead of converging:
        #
        # * the retained linear predictor is pinned at the link's overflow guard
        #   on rows that carry weight -- the guard, not the likelihood, stopped
        #   the walk, and it also manufactures "convergence" by freezing the
        #   coefficient once eta saturates;
        # * the budget ran out with a frozen deviance while the coefficient
        #   criterion still failed -- the field trace of issue #340/#341.
        #
        # Both require the extreme working-weight range that a drifting cell
        # produces.  The build-time scan names cell separation before fitting
        # starts; this catches what the design scan cannot see (non-categorical
        # indicator structure; ``separation.runtime_finding``).  The finding is
        # recorded on the returned state; ``separation`` "warn" and "error" also
        # warn or refuse here, for a direct caller, and "record" leaves it to the
        # fit that publishes the state (``separation.disclose_runtime_separation``):
        # a REML candidate, a theta or power evaluation or a line-search trial
        # describes only itself.
        self.separation_message, self.separation_groups = None, ()
        if self.separation != "ignore" and np.isfinite(dev):
            from superglm.diagnostics.separation import (
                STAGNANT_DEVIANCE_DELTA,
                SeparationError,
                SeparationWarning,
                runtime_finding,
            )

            finding = runtime_finding(
                self.dm,
                self.groups,
                beta,
                family=family,
                ratio=_separation_weight_ratio(
                    self.working_rows.curvature_source,
                    self.w_ratio,
                    family=family,
                    link=link,
                    mu=self.working_mu,
                    eta=self.working_eta,
                    weights=weights,
                ),
                n_iter=it + 1,
                exhausted_stagnant=(
                    not converged
                    # A warm-started micro-budget solve (REML performance
                    # iterations run max_iter=1) exhausts its budget by
                    # construction; only a real budget makes exhaustion-with-
                    # stagnation evidence of a drift (the field trace ran 100).
                    and self.max_iter >= 10
                    and it + 1 >= self.max_iter
                    and not self.step_rejected
                    and self.deviance_relative_change < STAGNANT_DEVIANCE_DELTA
                ),
                eta=eta,
                eta_unclipped=eta_unclipped,
                weights=weights,
            )
            if finding is not None:
                self.separation_message, self.separation_groups = finding.message, finding.groups
            if self.separation_message is not None and self.separation == "error":
                raise SeparationError(self.separation_message)
            if self.separation_message is not None and self.separation == "warn":
                # fit_irls_direct's frame: _finish, run, _fit_irls_direct_once, it
                warnings.warn(self.separation_message, SeparationWarning, stacklevel=4)

        # A state holding rows at a clipped probability or link predictor clip floor is on the
        # mean-space boundary, whatever stopped the loop
        # (``mean_space_boundary_rows``); a broken shape constraint names its own stop.
        if self.mean_space is None and mean_space_boundary_rows(
            family, link, eta_unclipped, weights
        ):
            converged, termination_reason = False, "mean_space_boundary"

        rep_boundary_rows = 0
        if self.representability_guard_rejected and not converged:
            rep_boundary_rows = int(
                np.count_nonzero(
                    published_representability_rows(
                        link,
                        self.dm,
                        self.offset,
                        weights,
                        beta,
                        self.intercept,
                        eta_unclipped=eta_unclipped,
                        centred_intercept=retained.centred_intercept,
                        factor=2.0,
                    )
                )
            )
            if rep_boundary_rows:
                converged, termination_reason = False, "mean_space_boundary"
        self._representability_boundary_rows = rep_boundary_rows

        if qp is not None:
            if not qp.feasible(beta):
                minimum_scaled_slack = float(np.min(_feasibility_slack(qp.A_all, beta, qp.b_all)))
                converged = False
                termination_reason = "constraint_infeasible"
                logger.warning(
                    "fit_irls_direct: retained coefficient mode violates hard constraints "
                    "(minimum scaled slack %.3e, tolerance %.1e); fit is not converged.",
                    minimum_scaled_slack,
                    _QP_FEASIBILITY_TOL,
                )
            elif not qp.retained_converged:
                converged = False
                termination_reason = "constraint_kkt_incomplete"
                logger.warning(
                    "fit_irls_direct: retained coefficient mode has no complete "
                    "constrained-QP KKT certificate; fit is not converged."
                )

        # A returned state with a row outside the link's domain is no fitted model,
        # whatever stopped the loop (``FamilyLinkPair.link_domain_violation``), and its reason
        # says so: a caller never reads it as a mode short of its certificate.
        outside_link_domain = self.pair.link_domain_violation
        published_eta = (
            self.dm.matvec(beta) + self.intercept + self.offset
            if outside_link_domain is not None and retained.centred_intercept is None
            else None
        )
        if outside_link_domain is not None and (
            outside_link_domain(eta_unclipped, weights)
            or (published_eta is not None and outside_link_domain(published_eta, weights))
        ):
            from superglm.diagnostics.convergence import ConvergenceWarning

            converged, termination_reason = False, "link_domain_infeasible"
            # fit_irls_direct's frame: _finish, run, _fit_irls_direct_once, it
            warnings.warn(
                "The coefficient fit returns its last iterate, not converged: some rows' "
                f"linear predictor lies outside the range the {type(link).__name__} allows "
                f"a {type(family).__name__} mean. This link may not suit these data; a "
                f"{'logit' if isinstance(family, Binomial) else 'log'} link cannot leave that "
                "range.",
                ConvergenceWarning,
                stacklevel=4,
            )

        # the mean space's boundary verdict on the returned state (F04)
        mean_space = self.mean_space
        if mean_space is not None:
            converged, termination_reason = mean_space.final(
                self, eta_unclipped, converged, termination_reason
            )
        # the working clip's verdict on the returned state
        if self.clip is not None:
            converged, termination_reason = self.clip.final(converged, termination_reason)
        self.centred_intercept_lo = centred_intercept_lo
        self.eta_unclipped, self.eta, self.mu, self.dev = eta_unclipped, eta, mu, dev
        self.converged, self.termination_reason = converged, termination_reason

    def _terminal_rows(self) -> None:
        W, z = self.W, self.z
        # Every public/exported matrix and rank claim is evaluated at the retained
        # model. Private fREML performance iterations deliberately reuse the
        # working system used for their one coefficient update.
        if not self._return_working_system:
            clip = self.clip
            # A published fit of a pair with tail rows exports the likelihood's
            # information on every row the clip holds, whichever rows its
            # iteration read: a clipped row's weight is the clip's, and the
            # covariance reads these.  An in-loop solve exports the rows it read.
            # Either way a held row's exported weight is its Fisher information
            # alone: the iteration's bound on it is no information.  Where the
            # rows' total information is too small for float64 to invert, the
            # clipped rows are returned and the result says so
            # (``PIRLSResult.information_underflowed``).
            tail_rows = clip is not None and clip.declared and (clip.likelihood or self._published)
            export_rows = coefficient_working_rows(
                distribution=self.family,
                link=self.link,
                y=self.y,
                mu=self.mu,
                eta=self.eta if tail_rows else self.working_response_eta,
                sample_weight=self.weights,
                prefer_observed=False,
            )
            if tail_rows:
                export_rows = clip.exported(
                    self, export_rows, self.eta_unclipped, self.eta, self.mu
                )
            W = export_rows.weights
            z = export_rows.response
            self.export_rows = export_rows
        self.W, self.z = W, z

    def _publish(
        self, it: int, final: _IRLSDirectFinalGeometry
    ) -> tuple[PIRLSResult, NDArray] | tuple[PIRLSResult, NDArray, NDArray]:
        _compute_fit_statistics, family, y = self._compute_fit_statistics, self.family, self.y
        weights, p_eff, retained = self.weights, final.p_eff, self.retained
        XtWX_S_inv_beta, mean_space = final.XtWX_S_inv_beta, self.mean_space
        _resolved_direct_backend = self.step.backend
        self.recorder.disclose_backend(self, _resolved_direct_backend, final.structured_factor)

        # Pearson-based phi for estimated-scale families.  The numerator is the
        # same under either weight contract; only the denominator's likelihood
        # size distinguishes them.
        if _compute_fit_statistics and not scale_is_known(family):
            pearson_sum = pearson_chi2(distribution=family, y=y, mu=self.mu, sample_weight=weights)
            # Under case weights both numerator and denominator scale linearly with the
            # solver weight unit, so dividing in the lifted unit gives physical phi directly.
            denom_weights = (
                weights if self.weight_semantics == CASE_WEIGHTS else self._physical_weights
            )
            inverse = final.face_inverse or (lambda: XtWX_S_inv_beta)
            df_resid, divisor_ratio = training_divisor(
                denom_weights,
                p_eff,
                lambda: hat_diagonal(self.dm, self.W, inverse(), final.centered_final),
                weight_semantics=self.weight_semantics,
            )
            phi = pearson_sum / df_resid
        else:
            phi, divisor_ratio = 1.0, None
        if not self._compute_reml_geometry or not _compute_fit_statistics:
            # Stats-skipping in-loop REML fits have no
            # retained-fit statistics. NaN makes accidental publication fail
            # visibly instead of presenting 0 EDF or unit dispersion as if either
            # had been evaluated; published statistics come from the terminal
            # refit, which always computes them.
            p_eff = float("nan")
            phi = float("nan")

        exponent = self.weight_exponent
        solver_phi = (
            phi
            if exponent and not scale_is_known(family) and self.weight_semantics != CASE_WEIGHTS
            else None
        )
        deviance, log_det_H = self.dev, final.log_det_H
        iteration_log = self.recorder.iteration_log if self.record_diagnostics else None
        if exponent:
            deviance = float(np.ldexp(deviance, -exponent))
            if solver_phi is not None:
                phi = float(np.ldexp(phi, -exponent))
            if log_det_H is not None:
                log_det_H -= final.reml_hessian_rank * exponent * math.log(2.0)
            if iteration_log is not None:
                iteration_log = [
                    replace(
                        row,
                        deviance=float(np.ldexp(row.deviance, -exponent)),
                        w_min=float(np.ldexp(row.w_min, -exponent)),
                        w_max=float(np.ldexp(row.w_max, -exponent)),
                        raw_w_min=(
                            None
                            if row.raw_w_min is None
                            else float(np.ldexp(row.raw_w_min, -exponent))
                        ),
                        raw_w_max=(
                            None
                            if row.raw_w_max is None
                            else float(np.ldexp(row.raw_w_max, -exponent))
                        ),
                    )
                    for row in iteration_log
                ]

        result = PIRLSResult(
            beta=self.beta,
            intercept=self.intercept,
            n_iter=it + 1,
            deviance=deviance,
            converged=self.converged,
            phi=phi,
            effective_df=p_eff,
            edf_rounding=final.edf_rounding,
            iteration_log=iteration_log,
            log_det_H=log_det_H,
            reml_hessian_rank=final.reml_hessian_rank,
            reml_geometry=final.reml_geometry_summary,
            reml_slope_decomposition=final.retained_reml_decomposition,
            rank_info=final.rank_info,
            state_id=retained.state_id,
            evaluation_id=retained.evaluation_id,
            state_space=retained.state_space,
            basis_id=retained.basis_id,
            termination_reason=self.termination_reason,
            direct_backend=_resolved_direct_backend,
            direct_fallback_reason=self._direct_fallback_reason,
            centred_intercept=retained.centred_intercept,
            state_center=None if retained.centred_intercept is None else self._state_center,
            centred_intercept_lo=self.centred_intercept_lo,
            mean_space_boundary_rows=(
                mean_space.boundary_rows
                if mean_space is not None
                else max(
                    mean_space_boundary_rows(self.family, self.link, self.eta_unclipped, weights),
                    self._representability_boundary_rows,
                )
                if self.termination_reason == "mean_space_boundary"
                else 0
            ),
            mean_space_boundary_detail=(
                boundary_disclosure_detail(
                    self.family,
                    self.link,
                    self.eta_unclipped,
                    self.eta,
                    weights,
                    representability=bool(self._representability_boundary_rows),
                )
                if (self.termination_reason == "mean_space_boundary" and mean_space is None)
                or self.termination_reason == "clip_held"
                else None
            ),
            mean_space_true_mode=bool(
                self.converged and mean_space is not None and mean_space.true_confirmed
            ),
            truncated_directions=() if mean_space is None else mean_space.published_truncated,
            mean_space_boundary_unresolved=(
                mean_space is not None and mean_space.boundary_unresolved
            ),
            mean_space_wall_verdict=mean_space is not None and mean_space.wall is not None,
            mean_space_wall_point=(
                mean_space.wall.point
                if self._wall_state_discarded
                and mean_space is not None
                and mean_space.wall is not None
                else None
            ),
            weight_exponent=exponent,
            solver_phi=solver_phi,
            pearson_divisor_ratio=divisor_ratio,
            clip_rows="working" if self.clip is None else self.clip.published(self),
            clip_held_rows=(
                self.clip.held_against if self.termination_reason == "clip_held" else 0
            ),
            information_underflowed=(self.clip is not None and self.clip.information_underflowed),
            separation_message=self.separation_message,
            separation_groups=self.separation_groups,
        )

        if self.return_xtwx:
            return result, XtWX_S_inv_beta, final.XtWX_beta
        return result, XtWX_S_inv_beta
