"""REML result types and basis-mapping utilities."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray

from superglm.group_matrix import (
    DiscretizedSplineCategoricalGroupMatrix,
    DiscretizedSSPGroupMatrix,
    SparseSSPGroupMatrix,
    SplineCategoricalGroupMatrix,
)
from superglm.types import PenaltyComponent

_SSP_LIKE = (
    SparseSSPGroupMatrix
    | SplineCategoricalGroupMatrix
    | DiscretizedSplineCategoricalGroupMatrix
    | DiscretizedSSPGroupMatrix
)


@dataclass
class PenaltyCache:
    """Pre-computed per-group penalty eigenstructure for REML optimization.

    Computed once at ``fit_reml()`` entry and reused across all Newton /
    fixed-point iterations, avoiding redundant eigendecompositions of Ω.
    """

    omega_ssp: NDArray | None  # (p_g, p_g) = R_inv.T @ omega @ R_inv
    log_det_omega_plus: float  # log|Ω|₊ (constant across lambda iterations)
    rank: float  # rank(Ω) = r_j
    eigvals_omega: NDArray | None  # positive eigenvalues of Ω_ssp
    _source: PenaltyComponent | None = field(default=None, repr=False, compare=False)


# Terminal conditions recorded on ``REMLResult.termination_reason``.
# Includes every live REML search stop (``reml.direct``, ``reml.discrete``,
# ``reml.convergence``), the post-fit edit marker (``model.fit_state``), and
# legacy stops still carried by saved models from retired engines (scalar EFS
# and SCOP: ``lambda_tolerance``, ``objective_plateau``, ``line_search_stalled``,
# ``bootstrap_uncertified``).
type REMLTerminationReason = Literal[
    "active_set_stationary",
    "bootstrap_uncertified",
    "coefficients_revised",
    "converged_at_precision",
    "fixed_lambdas",
    "lambda_tolerance",
    "line_search_failed",
    "line_search_stalled",
    "max_reml_iter",
    "mean_space_boundary",
    "mean_space_wall_optimum",
    "newton_step_tolerance",
    "objective_plateau",
    "overflow_guard",
    "score_objective_tolerance",
    "shared_noise_settled",
    "shared_noise_unsettled",
    "start_objective_tolerance",
]

# Stop reasons written by subclass ``NCVResult`` (``ncv.result.StopReason``).
type _NCVStopReason = Literal[
    "gradient",
    "no_smoothing_parameters",
    "criterion_settled",
    "max_iter",
    "line_search",
    "no_finite_criterion",
]

type SmoothingTerminationReason = REMLTerminationReason | _NCVStopReason

# Runtime vocabulary matching :type:`REMLTerminationReason` (PEP 695 aliases
# resolve lazily, so ``get_args`` reads ``__value__``).
REML_TERMINATION_REASONS: frozenset[str] = frozenset(get_args(REMLTerminationReason.__value__))


@dataclass
class REMLResult:
    """Result of REML smoothing parameter estimation.

    A result saved from a model fitted on the retired SCOP engine may also
    carry that engine's legacy fields, such as ``scop_newton_fallback``, which
    diagnostics read via ``getattr``. Subclass ``NCVResult`` stores NCV stop
    reasons (``ncv.result.STOP_REASONS``) in ``termination_reason``.
    """

    lambdas: dict[str, float]  # group_name -> estimated lambda_j
    pirls_result: object  # PIRLSResult from final iteration
    n_reml_iter: int
    converged: bool
    lambda_history: list[dict[str, float]] = field(default_factory=list)
    objective: float | None = None
    reml_penalties: list | None = None  # merged PenaltyComponents
    objective_history: list[float] | None = None  # REML objective per outer step
    curvature_source: str | None = None  # retained coefficient-Hessian geometry
    termination_reason: SmoothingTerminationReason | None = None  # outer-optimiser stop reason
    # The final refit's termination reason when it missed its convergence
    # certificate (``converged`` is then False), else None.
    terminal_refit_termination: str | None = None
    # Smoothing parameters whose penalized maximum sat on the mean-space
    # boundary (a binomial/log probability of 1) and that ``reml.direct``
    # restored to an interior start.
    mean_space_restorations: int = 0
    # The search's fit-invariant Tweedie saturated-density cache, reused by the
    # terminal REML evaluations. A memo, so excluded from equality and repr.
    tweedie_scale_data: object | None = field(default=None, repr=False, compare=False)
    # The search box (``_lambda_box.LambdaBox``) in the fit's own units; None
    # on a result saved before the box was relative, whose box is the unit one.
    lambda_box: object | None = None
    # ``(component, "floor" | "ceiling")`` for each component that box held
    # back at the returned smoothing parameters (``_lambda_box.bound_pressure``).
    bound_pressure: tuple = ()
    # The REML profile of phi at the published mode where ``pirls_result.phi_likelihood``
    # holds another estimate (``estimate_p(fit_mode="reml")`` publishes the ML ``phi_hat``
    # for its densities); variance components pair lambda with it. None elsewhere.
    variance_component_phi: float | None = None
    # The smoothing criterion the search minimised (``fit_method.FitMethodTraits.criterion``);
    # a result saved before the field reads the class default.
    criterion: str = "reml"
    # Scalar comparisons at the smoothing search's stop. The final coefficient
    # refit can publish a different candidate and has its own stop.
    stop_evidence: dict | None = None
    # Per-parameter smoothing costs cached on first read by ``inference.information``.
    smoothing_shares: dict[str, float] | None = field(default=None, repr=False, compare=False)


def _map_beta_between_bases(
    beta: NDArray,
    old_gms: list,
    new_gms: list,
    groups: list,
) -> NDArray:
    """Map coefficient vector from old SSP basis to new when R_inv changes.

    For SSP groups, coefficients are in the reparametrised space:
    beta_bspline = R_inv_old @ beta_old. When R_inv changes (due to a new
    lambda), we solve for the new beta: beta_new = R_inv_new^{-1} @ beta_bspline.

    Non-SSP groups are copied unchanged.
    """
    beta_new = beta.copy()
    for gm_old, gm_new, g in zip(old_gms, new_gms, groups):
        if isinstance(gm_old, _SSP_LIKE) and isinstance(gm_new, _SSP_LIKE):
            if gm_old is gm_new or gm_old.R_inv is gm_new.R_inv:
                continue
            # Map through B-spline space: old_R_inv @ beta_old = new_R_inv @ beta_new
            beta_bspline = gm_old.R_inv @ beta_new[g.sl]
            beta_new[g.sl] = np.linalg.lstsq(gm_new.R_inv, beta_bspline, rcond=None)[0]
    return beta_new


def _map_centred_state_between_bases(
    centred: tuple[float, NDArray] | None,
    beta: NDArray,
    old_gms: Sequence,
    new_gms: Sequence,
    groups: Sequence,
) -> tuple[float, NDArray] | None:
    """A warm centred state ``(alpha, c)`` read with ``_map_beta_between_bases``' coefficients.

    A rebuilt block has new columns, so its ``c' beta`` at the old ``beta``
    moves into ``alpha`` and its centre becomes zero. A reused block keeps
    its centre and coefficients bit for bit.
    """
    if centred is None:
        return None
    alpha, centre = centred
    moved = np.zeros(len(centre), dtype=bool)
    for gm_old, gm_new, g in zip(old_gms, new_gms, groups):
        if gm_old is not gm_new:
            moved[g.sl] = True
    if not np.any(moved & (centre != 0.0)):
        return alpha, centre
    shift = math.fsum(centre[moved] * np.asarray(beta, dtype=np.float64)[moved])
    return float(alpha) - shift, np.where(moved, 0.0, centre)
