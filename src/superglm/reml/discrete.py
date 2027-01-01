"""Cached-W fREML optimizer (discrete path).

Performance Oriented Iteration (mgcv bam-style): interleaves one
PIRLS step (W update) with one Newton lambda step on the working
model's REML criterion.

References
----------
- Wood (2011) Section 6.2.
"""

from __future__ import annotations

import math
import time as _time
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm._family_link import pair_of
from superglm._fit_trace import TraceRun
from superglm._lambda_box import LambdaBox, bound_pressure, glm_lambda_box
from superglm._roundoff import NEWTON_EIGENVALUE_FLOOR
from superglm._roundoff import gamma as _gamma
from superglm.diagnostics.separation import (
    disclose_solver_separation,
    validate_solver_separation_mode,
)
from superglm.distributions import Binomial, scale_is_known
from superglm.dm_builder import rebuild_design_matrix_with_lambdas
from superglm.group_matrix import (
    DesignMatrix,
    DiscretizedTensorGroupMatrix,
    FactorSmoothGroupMatrix,
    RandomEffectGroupMatrix,
)
from superglm.reml.convergence import (
    FLAT_DIRECTION_FREEZE_FLOOR,
    bound_held_directions,
    bound_held_step,
    classify_dead_feasible_exit,
    coefficient_walk_guard_stopped,
    concave_live_directions,
    dead_search_evidence,
    direction_penalty_ranks,
    evaluate_reml_candidate,
    fixed_freeze_record,
    flat_score_bar,
    flat_tail_trial,
    freeze_flat_directions,
    freeze_record,
    mask_frozen_stop_gradient,
    newton_predicted_decrease,
    newton_step_evidence,
    newton_step_resolved,
    newton_step_same_terms,
    newton_step_settled,
    newton_step_stop_bar,
    objective_change_evidence,
    project_reml_gradient,
    revalidate_stop,
    trial_counts_as_precision_evidence,
)
from superglm.reml.gradient import isolated_penalties, reml_direct_gradient, reml_direct_hessian
from superglm.reml.identified import IdentifiedLaplace, dense_hessian
from superglm.reml.objective import (
    REMLObjectiveEvaluation,
    reml_laml_objective,
)
from superglm.reml.observed_geometry import (
    ObservedModeNotConvergedError,
    classify_binned_reml_curvature,
    mode_certification_hint,
)
from superglm.reml.penalty_algebra import (
    build_penalty_context,
    build_penalty_matrix,
    build_tensor_pair_logdet_summaries,
    coerce_reml_penalties,
    compute_penalty_nullity,
    compute_total_penalty_rank,
    evaluate_tensor_pair_logdet_summaries,
    penalty_component_quadratic,
    total_penalty_quadratic,
)
from superglm.reml.penalty_support import PenaltyNumericalError
from superglm.reml.result import (
    REMLResult,
    _map_beta_between_bases,
    _map_centred_state_between_bases,
)
from superglm.reml.scale import prepare_reml_scale_data, tweedie_rows
from superglm.reml.second_start import SearchEnd
from superglm.solvers._structured.assembly import (
    solve_cached_structured,
)
from superglm.solvers._structured.balance_tree import (
    SumToZeroLeafSystem,
)
from superglm.solvers._structured.block_leaves import (
    FactorSmoothLeafSystem,
)
from superglm.solvers._structured.moments import (
    NestedStructuredSystem,
)
from superglm.solvers._structured.selection import (
    record_auto_backend_decision,
    resolve_structured_backend,
)
from superglm.solvers.centered_system import penalty_factor
from superglm.solvers.clip_rows import ClipRows, likelihood_deviance, published_rows
from superglm.solvers.dispersion import lazy_likelihood_size
from superglm.solvers.hessian_factor import as_hessian_factor
from superglm.solvers.irls_direct import (
    StructuredSolverError,
    _structured_solver_errors,
    fit_irls_direct,
)
from superglm.solvers.mode_score import (
    centred_matvec,
    centred_warm_start,
    linear_predictor,
    prior_weighted_centre,
)
from superglm.solvers.pirls import PIRLSResult
from superglm.solvers.rank import SHARED_RANK_POLICY, decompose_factor, decompose_gram
from superglm.solvers.working_rows import fisher_working_weights, null_fit_eta
from superglm.types import GroupSlice, PenaltyComponent

# A working update the link's overflow guard stopped reached no coefficient mode
# at its smoothing parameters, and the REML score is defined only at one. After
# two such updates in a row whose line searches rejected every trial, the second
# of which left the score where the first did, within the rounding of the two
# values, neither the smoothing parameters nor the coefficients move: the search
# ends there, not converged (``"overflow_guard"``). A guard-stopped update that
# moves the score seeds the next one, so it does not end the search.
_GUARD_STALL_ITERATIONS = 2
# A search the guard holds at this many outer iterations in a row, whatever its
# line searches do, is not converging and ends there as ``"overflow_guard"``.
# The ``max_reml_iter`` cap above it only stops runaway searches.
_GUARD_HELD_ITERATIONS = 20


def _profiled_formation_error(
    centered_XtWX: NDArray, S: NDArray, mean_x: NDArray, sum_W: float, n_rows: int
) -> NDArray:
    """``g`` with ``|dH_ij| <= sqrt(g_i g_j)`` between the cached ``H_c`` and its exact value.

    ``H_c = X_c' W X_c + S`` is PSD by construction, so its only negative curvature is rounding.
    A centred-Gram entry of at most ``n`` three-product terms is within ``gamma_{n+2}
    sqrt(M_i M_j)`` (Higham 2002, eq. 3.13, and Cauchy-Schwarz), ``M_i`` the second moment about
    the centre. A raw-moment rung's ``a a' / s`` adds ``2 gamma_{n+1} + gamma_{n-1}`` of
    ``sqrt(R_ii R_jj)`` and admits a column only when ``s mean_i^2 <= C_ii``, so
    ``|dG_ij| <= 5 gamma_{n+4} sqrt(M_i M_j)``, ``M_i = min(R_ii, 2 C_ii)``, while ``n u < 1/5``.
    A penalty block adds ``gamma_{2p+2} sqrt(S_ii S_jj)``, ``G + S`` adds ``gamma_2 sqrt(d_i d_j)``
    and forming ``g`` adds nine to each count (Higham 2002, Lemma 3.3). An under-estimate only
    refuses a semidefinite matrix, never accepts one its rounding cannot explain.
    """
    p = int(np.size(mean_x))
    data = np.maximum(np.diag(centered_XtWX), 0.0)
    moment = np.minimum(data + sum_W * np.square(mean_x), 2.0 * data)
    penalty = np.maximum(np.diag(S), 0.0)
    formed = 9
    return (
        5.0 * _gamma(int(n_rows) + 4 + formed) * moment
        + _gamma(2 * p + 2 + formed) * penalty
        + _gamma(2 + formed) * (data + penalty)
    )


def _solve_cached_profiled_system(
    centered_XtWX: NDArray,
    S: NDArray,
    centered_XtWz: NDArray,
    mean_x: NDArray,
    sum_W: float,
    mean_z: float,
    *,
    n_rows: int | None = None,
    disclosure: dict | None = None,
    null_factor: tuple[NDArray, NDArray] | None = None,
) -> tuple[NDArray, float, float, int]:
    """Solve one cached trial in the authoritative intercept-profiled geometry.

    With working weights cached, each lambda needs one ``p x p``
    decomposition of ``H_c = X_c' W X_c + S``, which solves the coefficients,
    applies the retained-rank policy and gives ``log(sum(W)) + log|H_c|_+``.
    With ``n_rows``, a negative eigenvalue within formation rounding
    (``_profiled_formation_error``) is taken as semidefinite and counted in
    ``disclosure["formation_limited"]``. ``null_factor``, a spline column's
    rounding bound and the weighted rows' compact factor ``F`` where that
    rounding may decide the rank, decomposes ``[F; sqrt(S)]`` under it, as
    the fit does: ``S`` leaves those columns, and so the verdict, unchanged.
    """
    if not np.isfinite(sum_W) or sum_W <= 0.0:
        raise ValueError("cached sum_W must be positive and finite")
    if null_factor is not None:
        column_error, data_factor = null_factor
        decomposition = decompose_factor(
            np.vstack((data_factor, penalty_factor(S))), column_error=column_error
        )
        beta = decomposition.solve(centered_XtWz)
        log_det_H = float(np.log(sum_W) + decomposition.log_pdet)
        return beta, float(mean_z - mean_x @ beta), log_det_H, 1 + decomposition.rank
    hessian = np.asarray(centered_XtWX + S, dtype=np.float64)
    diagonal = np.diag(hessian)
    beta = None
    log_pdet = None
    slope_rank = None
    if np.all(np.isfinite(hessian)) and np.all(diagonal > 0.0):
        column_scale = np.sqrt(diagonal)
        equilibrated = hessian / np.outer(column_scale, column_scale)
        equilibrated = 0.5 * (equilibrated + equilibrated.T)
        try:
            factor = scipy.linalg.cholesky(equilibrated, lower=True, check_finite=False)
            matrix_norm = float(np.linalg.norm(equilibrated, ord=1))
            reciprocal_condition, info = scipy.linalg.get_lapack_funcs("pocon", (factor,))(
                factor,
                matrix_norm,
                uplo="L",
            )
            safely_full_rank = (
                info == 0
                and np.isfinite(reciprocal_condition)
                and reciprocal_condition
                > SHARED_RANK_POLICY.certification_band * SHARED_RANK_POLICY.gram_rcond
            )
            if safely_full_rank:
                probe = np.arange(1.0, len(diagonal) + 1.0)
                rhs = np.column_stack((centered_XtWz / column_scale, probe))
                solutions = scipy.linalg.cho_solve(
                    (factor, True),
                    rhs,
                    check_finite=False,
                )
                probe_residual = np.linalg.norm(equilibrated @ solutions[:, 1] - probe) / max(
                    np.linalg.norm(probe),
                    np.finfo(float).tiny,
                )
                if probe_residual <= 1.0e-6:
                    beta = solutions[:, 0] / column_scale
                    log_pdet = 2.0 * float(np.sum(np.log(np.diag(factor)))) + 2.0 * float(
                        np.sum(np.log(column_scale))
                    )
                    slope_rank = len(diagonal)
        except (np.linalg.LinAlgError, ValueError):
            pass
    if beta is None or log_pdet is None or slope_rank is None:
        decomposition = decompose_gram(
            hessian,
            formation_error=(
                None
                if n_rows is None
                else _profiled_formation_error(centered_XtWX, S, mean_x, sum_W, n_rows)
            ),
        )
        if decomposition.formation_limited and disclosure is not None:
            disclosure["formation_limited"] = disclosure.get("formation_limited", 0) + 1
        beta = decomposition.solve(centered_XtWz)
        log_pdet = decomposition.log_pdet
        slope_rank = decomposition.rank
    intercept = float(mean_z - mean_x @ beta)
    log_det_H = float(np.log(sum_W) + log_pdet)
    return beta, intercept, log_det_H, 1 + slope_rank


def _cached_centred_intercept(mean_z: float, offset_mean: NDArray, beta: NDArray) -> float:
    """A cached trial's centred intercept ``alpha = mean_z - (mean_x - c)' beta``.

    Formed as the PIRLS centred system forms it, so a cached trial and a full
    fit with the same ``beta`` hold the same state; the raw intercept would
    cancel ``|mean_x|' |beta|``. ``offset_mean = mean_x - c`` is the PIRLS's
    own, formed on centred rows (``mode_score.centre_offset_mean``).
    """
    offset_mean = np.asarray(offset_mean, dtype=np.float64)
    return float(mean_z) - math.fsum(offset_mean * np.asarray(beta, dtype=np.float64))


def _shared_tensor_group_names(penalties: list[PenaltyComponent], group_matrices: list) -> set[str]:
    grouped: dict[str, list[PenaltyComponent]] = {}
    for pc in penalties:
        grouped.setdefault(pc.group_name, []).append(pc)

    out: set[str] = set()
    for group_name, pcs in grouped.items():
        if len(pcs) <= 1:
            continue
        gm = group_matrices[pcs[0].group_index]
        if isinstance(gm, DiscretizedTensorGroupMatrix):
            out.add(group_name)
    return out


def _shared_tensor_penalty_pairs(
    penalties: list[PenaltyComponent], group_matrices: list
) -> list[tuple[str, tuple[int, int]]]:
    grouped: dict[str, list[int]] = {}
    for i, pc in enumerate(penalties):
        grouped.setdefault(pc.group_name, []).append(i)

    out: list[tuple[str, tuple[int, int]]] = []
    for group_name, idxs in grouped.items():
        if len(idxs) != 2:
            continue
        gm = group_matrices[penalties[idxs[0]].group_index]
        if isinstance(gm, DiscretizedTensorGroupMatrix):
            out.append((group_name, (idxs[0], idxs[1])))
    return out


def _tensor_trust_ratios(
    delta: NDArray,
    names: list[str],
    shared_tensor_pairs: list[tuple[str, tuple[int, int]]],
    frozen: NDArray,
    base_cap: float,
    cap_v: float,
) -> list[tuple[str, float]]:
    """Constraint ratios of ``delta`` against the shared-tensor trust region.

    The region is the box ``|delta_k| <= base_cap`` on every coordinate,
    intersected for every shared tensor pair whose two margins are both
    active with ``|(d_i - d_j) / 2| <= cap_v``. The coordinate box already
    bounds ``|(d_i + d_j) / 2|`` by ``base_cap``. A ratio at or below 1.0
    is feasible.
    """
    ratios = [(f"base_cap:{names[k]}", abs(float(delta[k])) / base_cap) for k in range(delta.size)]
    for group_name, (i, j) in shared_tensor_pairs:
        if frozen[i] or frozen[j]:
            continue
        v = 0.5 * (float(delta[i]) - float(delta[j]))
        ratios.append((f"{group_name}:v", abs(v) / cap_v))
    return ratios


def _bound_shoulder_in_pair(
    own_step: float, other_step: float, cap_v: float
) -> tuple[float, float]:
    """A shoulder's step inside its shared tensor pair's cap.

    The pair's half-difference ``|d_own - d_other| / 2`` must stay within
    ``cap_v``.  The shoulder's step is shortened toward its partner's when
    that keeps its direction; returned with a scale of 1.  When the cap
    would turn it uphill (the partner moves the other way by more than
    ``2 cap_v``), the shoulder stays put and the whole step is scaled so the
    partner's move fits the cap: scaling keeps the step a descent direction,
    where shortening the partner alone would not.  Returns the shoulder's
    step and the scale for the whole step.
    """
    bounded = min(max(own_step, other_step - 2.0 * cap_v), other_step + 2.0 * cap_v)
    if bounded * own_step > 0.0:
        return bounded, 1.0
    half_gap = 0.5 * abs(other_step)
    return 0.0, (cap_v / half_gap if half_gap > cap_v else 1.0)


def _damped_tensor_newton_step(
    eigvecs: NDArray,
    eigvals_pd: NDArray,
    grad_sub: NDArray,
    active_idx: NDArray,
    m: int,
    names: list[str],
    shared_tensor_pairs: list[tuple[str, tuple[int, int]]],
    frozen: NDArray,
    base_cap: float,
    cap_v: float,
) -> tuple[NDArray, float, list[str]]:
    """Damped modified-Newton step inside the shared-tensor trust region.

    With positive eigenvalues, ``delta(mu) = -(H_pd + mu I)^-1 g`` has
    ``g . delta < 0`` for every nonzero gradient and ``mu >= 0``. Unlike
    coordinate clipping, damping preserves that descent property.

    Tries the undamped step, then brackets a feasible damping with
    ``|delta|_2 <= |g|_2 / mu`` and bisects on ``log mu``. Constraints need
    not be monotone in mu, so this is neither the smallest feasible damping
    nor the box-constrained minimizer. Returns the step, damping and binding
    constraints.
    """
    vt_g = eigvecs.T @ grad_sub

    def step_at(mu: float) -> NDArray:
        delta = np.zeros(m)
        delta[active_idx] = -(eigvecs * (1.0 / (eigvals_pd + mu))) @ vt_g
        return delta

    def worst(delta: NDArray) -> float:
        ratios = _tensor_trust_ratios(delta, names, shared_tensor_pairs, frozen, base_cap, cap_v)
        return max((r for _, r in ratios), default=0.0)

    def binding(delta: NDArray) -> list[str]:
        ratios = _tensor_trust_ratios(delta, names, shared_tensor_pairs, frozen, base_cap, cap_v)
        return [name for name, r in ratios if r >= 1.0 - 1e-6]

    delta = step_at(0.0)
    if worst(delta) <= 1.0:
        return delta, 0.0, binding(delta)

    pair_active = any(not (frozen[i] or frozen[j]) for _, (i, j) in shared_tensor_pairs)
    radius = min(base_cap, cap_v) if pair_active else base_cap
    mu_hi = max(float(np.linalg.norm(grad_sub)) / radius, np.finfo(float).tiny)
    for _ in range(64):  # round-off guard on the analytic bound
        if worst(step_at(mu_hi)) <= 1.0:
            break
        mu_hi *= 2.0
    else:  # pragma: no cover - delta(mu) -> 0 as mu -> inf
        raise RuntimeError(
            "Discrete tensor trust region could not be satisfied by damping: "
            f"mu={mu_hi:.6g}, violation ratio={worst(step_at(mu_hi)):.6g}."
        )
    mu_lo = 0.5 * mu_hi
    for _ in range(64):
        if worst(step_at(mu_lo)) > 1.0:
            break
        mu_hi = mu_lo
        mu_lo *= 0.5
    else:
        delta = step_at(mu_hi)
        return delta, mu_hi, binding(delta)
    for _ in range(64):
        if mu_hi <= mu_lo * (1.0 + 1e-9):
            break
        mid = float(np.sqrt(mu_lo * mu_hi))
        if worst(step_at(mid)) <= 1.0:
            mu_hi = mid
        else:
            mu_lo = mid
    delta = step_at(mu_hi)
    return delta, mu_hi, binding(delta)


def random_effect_seed_lambda(
    group_matrix: RandomEffectGroupMatrix, information: NDArray, box: LambdaBox
) -> float | None:
    """A random effect's bootstrap smoothing parameter: its levels' mean information.

    The search starts with each term's effective degrees of freedom away from
    their extremes (Wood, Pya & Saefken 2016, JASA 111, sec. 3.1; mgcv's
    ``initial.sp`` documentation targets an average of 1/2). With the diagonal
    approximation ``edf_g = A_gg / (A_gg + lambda)``, ``A`` the
    intercept-centred Fisher Gram at the intercept-only fit (``A_gg = d_g
    (1 - d_g / sum W)``), ``lambda = tr(A) / q`` puts the typical level at
    1/2 in the units of the REML optimum, clipped to ``box``. None unless
    positive and finite.
    """
    level_weight = np.asarray(group_matrix.rmatvec(information), dtype=np.float64)
    total = float(np.sum(information))
    seed = float(np.sum(level_weight * (1.0 - level_weight / total))) / group_matrix.n_levels
    if not (math.isfinite(seed) and seed > 0.0):
        return None
    return box.clip(seed)


def bootstrap_seed_lambdas(
    penalties: list[PenaltyComponent],
    warm_lambdas: Mapping[str, float] | None,
    lambdas: Mapping[str, float],
    estimated_mask: NDArray,
    group_matrices: Sequence[Any],
    *,
    groups: Sequence[GroupSlice],
    distribution: Any,
    link: Any,
    y: NDArray,
    sample_weight: NDArray,
    offset: NDArray,
    weight_semantics: str,
    box: LambdaBox,
) -> dict[str, float]:
    """The smoothing parameters the Newton engines' bootstrap fit is taken at.

    Cold seeds, followed by one Fellner-Schall step: 1e-4 (almost
    unpenalized), except

    - an interaction's components (``GroupSlice.interaction``), 1.0, as rich
      tensor bases can explode unpenalized;
    - random effects, their levels' mean information
      (``random_effect_seed_lambda``), since an unidentified level near zero
      penalty makes the Fellner-Schall step return about ``lambda`` times a
      constant; 1e-4 when the intercept-only fit has no valid mode.

    ``warm_lambdas`` replaces the seed of each component it names, and
    fixed-policy components start at their fixed value; every seed is clipped
    to ``box``.
    """
    seeds = {
        pc.name: box.clip(1.0 if groups[pc.group_index].interaction else 1e-4) for pc in penalties
    }
    # Start unshrunk random effects at 0.0: the first fit determines what separated levels publish.
    seeds.update({pc.name: 0.0 for pc in penalties if pc.is_free_effect})
    cold_random_effects = [
        pc
        for index, pc in enumerate(penalties)
        if estimated_mask[index]
        and pc.name not in (warm_lambdas or {})
        and isinstance(group_matrices[pc.group_index], RandomEffectGroupMatrix)
    ]
    eta = (
        null_fit_eta(
            distribution=distribution,
            link=link,
            y=y,
            sample_weight=sample_weight,
            offset=offset,
            weight_semantics=weight_semantics,
        )
        if cold_random_effects
        else None
    )
    if eta is not None:
        from superglm._family_link import working_mean

        information = fisher_working_weights(
            distribution=distribution,
            link=link,
            mu=working_mean(distribution, link, eta),
            eta=eta,
            sample_weight=np.asarray(sample_weight, dtype=np.float64),
        )
        for pc in cold_random_effects:
            seed = random_effect_seed_lambda(group_matrices[pc.group_index], information, box)
            if seed is not None:
                seeds[pc.name] = seed
    if not warm_lambdas:
        return seeds
    for index, pc in enumerate(penalties):
        if pc.name in warm_lambdas and estimated_mask[index]:
            seeds[pc.name] = box.clip(warm_lambdas[pc.name])
        elif not estimated_mask[index]:
            seeds[pc.name] = float(lambdas[pc.name])
    return seeds


def on_reml_plateau(leverage_df: float, scale_df: float) -> bool:
    """Whether a fit with an estimated scale lies on the REML plateau, from its residual d.f.

    With the scale profiled and the working weights ``W`` held, the criterion's slope
    along a common scale ``c`` of the smoothing parameters is ``(nu_H - nu_phi) / 2``:
    ``nu_H = N - EDF`` (``leverage_df``) the residual degrees of freedom by leverage,
    ``nu_phi = N - M_p - P / phi`` (``scale_df``) those the profiled scale counts
    (``D / phi`` for a Gaussian), with ``N`` the likelihood's size, ``P`` the penalty
    and ``M_p`` its null space. That is the whole slope for a Gaussian with the
    identity link. Where ``W`` moves with the fit (Gamma, Tweedie) the slope also has
    ``tr[H^-1 X' (dW / d log c) X] / 2``, which the readings leave out: there they are a
    heuristic. Both tend to 0 as ``c -> 0`` exactly when the design's rank on the rows
    carrying weight is ``N``: there the criterion is flat and a Fellner-Schall step
    only rescales the seeds. Since ``EDF <= rank``, ``nu_H < 1`` forces that rank;
    ``nu_phi < 1`` puts less than one degree of freedom in the residuals. On the
    plateau when both are below 1 (NaN is not).
    """
    return leverage_df < 1.0 and scale_df < 1.0


def plateau_reachable_components(
    penalties: Sequence[PenaltyComponent],
    estimated_mask: NDArray,
    warm_lambdas: Mapping[str, float] | None,
    *,
    distribution: Any,
    coefficient_width: int,
    likelihood_size: Callable[[], float],
) -> list[PenaltyComponent]:
    """The cold components of a fit that can reach the REML plateau; none for any other fit.

    Such a fit has its scale profiled, every component estimated and at least
    ``N - 1`` coefficients for its ``N`` likelihood units, so its design can
    reproduce every row: as all lambda tend to 0 the criterion tends to a finite
    limit, flat along their common scale (``on_reml_plateau``). The fixed seeds
    (``bootstrap_seed_lambdas``) sit near that limit, where Newton steps on the
    smoothing parameters only creep; a start where the criterion is flat is
    replaced by the default one (mgcv's ``magic`` documentation), which keeps
    each term's degrees of freedom away from their extremes (Wood, Pya & Saefken
    2016, sec. 3.1, outer step 1). Such a fit is outside the Laplace
    approximation's ``dim(beta) = O(n**alpha)``, ``alpha < 1/3`` (ibid., sec. 2).
    """
    if (
        scale_is_known(distribution)
        or not bool(np.all(estimated_mask))
        or 1 + coefficient_width <= likelihood_size() - 1.0
    ):
        return []
    return [pc for pc in penalties if pc.name not in (warm_lambdas or {})]


def require_finite_structured_outer_step(gradient: NDArray, hessian: NDArray) -> None:
    """Raise the structured solver's clear error unless the REML outer gradient and Hessian are finite.

    Prior weights near float64's range edge can make the structured trace
    terms non-finite, and then no Newton step on the smoothing parameters
    exists.
    """
    if not (np.all(np.isfinite(hessian)) and np.all(np.isfinite(gradient))):
        raise StructuredSolverError(
            "The structured solver cannot proceed: the REML outer gradient or Hessian "
            "is not finite at these smoothing parameters. This should not happen for a "
            "model its data identify; direct_solve='gram' fits it with the dense solver "
            "instead."
        )


def _weighted_gram_trace(group_matrix: Any, weights: NDArray) -> float:
    """``tr(X' W X)`` of one term, from per-level blocks where a factor smooth keeps them."""
    if not isinstance(group_matrix, FactorSmoothGroupMatrix):
        return float(np.trace(group_matrix.gram(weights)))
    rows = np.zeros(group_matrix.shape[0], dtype=np.float64)
    local_gram = group_matrix.factor_smooth_sufficient_stats(weights, rows)[0]
    traces = np.trace(local_gram, axis1=1, axis2=2)
    if group_matrix.factor_basis == "fs":
        return float(np.sum(traces))
    # sum-to-zero coordinates add the last level's block to every diagonal block
    levels = group_matrix.coefficient_levels
    return float(np.sum(traces[:levels]) + levels * traces[-1])


def plateau_start_lambdas(
    penalties: Sequence[PenaltyComponent],
    group_matrices: Sequence[Any],
    *,
    distribution: Any,
    link: Any,
    y: NDArray,
    sample_weight: NDArray,
    offset: NDArray,
    weight_semantics: str,
    box: LambdaBox,
) -> dict[str, float]:
    """Where a REML search starts these components from the published start.

    An exact search takes it where its cold fit is on the plateau, and the
    cached-W search on every fit that can reach the plateau
    (``plateau_reachable_components``).

    Each starts where its term's typical penalized coefficient has about half a
    degree of freedom (Wood, Pya & Saefken 2016, sec. 3.1; mgcv's ``initial.sp``):
    ``(tr A_g / p_g) / (tr S_j / rank S_j)``, ``A_g`` the term's intercept-centred
    Fisher Gram at the intercept-only fit, which is ``random_effect_seed_lambda``
    for ``S = I``. A component whose value is not positive and finite (a term the
    weighted rows do not inform) is left out and keeps its own start.
    """
    eta = null_fit_eta(
        distribution=distribution,
        link=link,
        y=y,
        sample_weight=sample_weight,
        offset=offset,
        weight_semantics=weight_semantics,
    )
    if eta is None:
        return {}
    from superglm._family_link import working_mean

    information = fisher_working_weights(
        distribution=distribution,
        link=link,
        mu=working_mean(distribution, link, eta),
        eta=eta,
        sample_weight=np.asarray(sample_weight, dtype=np.float64),
    )
    total = float(np.sum(information))
    per_coefficient: dict[int, float] = {}
    start: dict[str, float] = {}
    for pc in penalties:
        gm = group_matrices[pc.group_index]
        if isinstance(gm, RandomEffectGroupMatrix):
            seed = random_effect_seed_lambda(gm, information, box)
        elif pc.eigvals_omega is None or pc.rank <= 0:
            seed = None
        else:
            if pc.group_index not in per_coefficient:
                moments = np.asarray(gm.rmatvec(information), dtype=np.float64)
                trace = _weighted_gram_trace(gm, information) - float(moments @ moments) / total
                per_coefficient[pc.group_index] = trace / gm.shape[1]
            value = per_coefficient[pc.group_index] * pc.rank / float(np.sum(pc.eigvals_omega))
            seed = box.clip(value) if math.isfinite(value) and value > 0.0 else None
        if seed is not None:
            start[pc.name] = seed
    return start


def optimize_discrete_reml_cached_w(
    dm: DesignMatrix,
    distribution: Any,
    link: Any,
    groups: list[GroupSlice],
    y: NDArray,
    sample_weight: NDArray,
    offset_arr: NDArray,
    reml_groups: list[tuple[int, GroupSlice]],
    penalty_ranks: dict[str, float],
    lambdas: dict[str, float],
    *,
    level_hold=None,
    weight_semantics: str,
    max_reml_iter: int,
    reml_tol: float,
    verbose: bool,
    penalty_caches: dict | None = None,
    profile: dict | None = None,
    direct_solve: str = "auto",
    pirls_tol: float = 1e-6,
    max_pirls_iter: int = 100,
    reml_penalties: list[PenaltyComponent] | None = None,
    estimated_names: set[str] | None = None,
    debug_recorder=None,
    trace_run: TraceRun | None = None,
    warm_lambdas: Mapping[str, float] | None = None,
    start_out: dict | None = None,
    start_objective_tol: float | None = None,
    lambda_box: LambdaBox | None = None,
    separation: str = "warn",
    end_out: dict | None = None,
) -> REMLResult:
    """POI fREML optimizer for the discrete path.

    ``start_out`` makes this run a start for another engine (the exact
    path's ``presolve``): the final full refit is skipped, and the last
    working-model mode is written into ``start_out`` as ``beta``,
    ``intercept`` and ``centred``, read in the coordinates of the ``dm``
    passed in, with ``residual_dfs``, that candidate's two plateau readings
    (``on_reml_plateau``; NaN where the scale is known or nothing was read).
    The returned result then carries that last candidate, not a converged
    refit.  ``start_objective_tol`` (with ``start_out``) also ends
    the run once one working-model update moves the objective by less than
    that fraction of its scale. ``lambda_box`` is the search box
    (``_lambda_box``); None reads it from the data.

    Performance Oriented Iteration (Wood 2011, sec. 6.2; mgcv ``bam``): one
    PIRLS step (W update) then one Newton lambda step on the working model's
    REML criterion; the line search re-solves the cached centred system
    (O(p^3), no data pass) per trial. Where the REML surface is flat in noise
    directions it may stop at a nearby stationary point with large but not
    maximal noise lambdas.

    ``separation`` governs the runtime separation finding on the returned
    state as ``fit_irls_direct``'s keyword does: ``"warn"`` (default) warns
    at the caller, ``"error"`` refuses, ``"ignore"`` and ``"record"`` say
    nothing.  Its trial and candidate solves only record.

    A search (not a ``start_out`` run) on a fit that can reach the REML plateau
    starts its cold components from ``plateau_start_lambdas``, read on the
    design and penalties passed in (``plateau_reachable_components``).

    ``end_out`` has the same meaning as in ``optimize_direct_reml``.
    """
    validate_solver_separation_mode(separation)

    # The declared contract's likelihood size (``lazy_likelihood_size``).
    _contract_size = lazy_likelihood_size(sample_weight, weight_semantics=weight_semantics)
    box = (
        lambda_box
        if lambda_box is not None
        else glm_lambda_box(
            distribution=distribution,
            link=link,
            y=y,
            sample_weight=sample_weight,
            offset=offset_arr,
            weight_semantics=weight_semantics,
        )
    )

    input_group_matrices = dm.group_matrices
    penalties = coerce_reml_penalties(
        reml_groups=reml_groups,
        reml_penalties=reml_penalties,
        group_matrices=dm.group_matrices,
        penalty_caches=penalty_caches,
    )
    scale_known = scale_is_known(distribution)
    scale_profile = prepare_reml_scale_data(
        distribution, y, sample_weight, weight_semantics=weight_semantics
    )
    # The REML curvature is a function of family and link
    # (``classify_binned_reml_curvature``); the working model, the result and
    # the terminal refit all use it, so the criterion stepped on is published.
    reml_curvature = classify_binned_reml_curvature(distribution, link)
    working_newton = reml_curvature == "observed"
    group_names = [pc.name for pc in penalties]
    m = len(group_names)
    # Rebuilding the working basis preserves the partition into term blocks.
    isolated = isolated_penalties(penalties)
    allow_tail_trial = True
    penalty_fit = np.full(m, np.nan)
    shared_tensor_pairs = _shared_tensor_penalty_pairs(penalties, dm.group_matrices)
    shared_tensor_groups = _shared_tensor_group_names(penalties, dm.group_matrices)
    _t_reml_start = _time.perf_counter()
    _t_pirls = 0.0
    _t_objective = 0.0
    _t_newton = 0.0
    _t_linesearch = 0.0
    _t_linesearch_solve = 0.0
    _t_structured_cache_solve = 0.0
    _t_block_structured_cache_solve = 0.0
    _t_linesearch_full_obj = 0.0
    _t_rebuild_dm = 0.0
    _t_map_beta = 0.0
    _t_penalty_context = 0.0
    _t_tensor_summary = 0.0
    penalty_context_cache: dict = {}
    _t0 = _time.perf_counter()
    tensor_pair_summaries = build_tensor_pair_logdet_summaries(
        dm.group_matrices,
        penalties,
        cache=penalty_context_cache,
    )
    _t_tensor_summary += _time.perf_counter() - _t0
    use_tensor_linesearch = scale_known and bool(shared_tensor_groups)
    # estimated_mask[i] = True  => component i is free to be optimized
    #                     False => component i has a fixed lambda (policy)
    if estimated_names is not None:
        estimated_mask = np.array([pc.name in estimated_names for pc in penalties], dtype=bool)
    else:
        estimated_mask = np.ones(m, dtype=bool)
    log_lo, log_hi = box.log_floor, box.log_ceiling
    p = dm.p
    # The Laplace approximation's identified part (``reml.identified``):
    # decided once, from the design and prior weights.
    identified = IdentifiedLaplace.for_design(
        dm, sample_weight, penalties, y=y, distribution=distribution, link=link
    )
    # The cached trials' linear predictor is about the fixed prior-weighted
    # centre, as every PIRLS state is, so a large column offset cannot cancel.
    trial_centre = prior_weighted_centre(dm, sample_weight)
    pair = pair_of(distribution, link)
    # NEON: the search never holds an estimated component at zero, whatever it starts at, and the
    # working fits choose their solver at the values searched.
    free = (pc.name for pc, estimated in zip(penalties, estimated_mask) if estimated)
    structured_decision = resolve_structured_backend(
        list(dm.group_matrices),
        groups,
        direct_solve=direct_solve,
        coefficient_width=p,
        lambda2={**lambdas, **{name: box.clip(lambdas[name]) for name in free}},
        nesting_cache=getattr(dm, "_structured_layout_cache", None),
        wall_constrained=pair.mean_space_violation is not None,
    )
    use_structured = structured_decision.use_structured
    record_auto_backend_decision(profile, direct_solve, structured_decision)

    lambda_history: list[dict[str, float]] = [lambdas.copy()]
    # The REML objective at each candidate the loop scores, then at the final refit.
    objective_history: list[float] = []
    warm_beta: NDArray | None = None
    warm_intercept: float | None = None
    # the warm state's centred predictor (alpha, c), carried with warm_beta and
    # warm_intercept (``mode_score.centred_warm_start``)
    warm_centred: tuple[float, NDArray] | None = None
    warm_deviance: float | None = None
    # Once a binomial solve ends on a row the working clip holds against its
    # outcome, later solves and trials read the likelihood's rows there, and a
    # logit solve reads them from its start (``solvers.clip_rows``).
    clip_rows = ClipRows()
    max_newton_step = 5.0
    max_halving = 25
    _tol = max(float(reml_tol), 1e-12)

    best_obj = np.inf
    best_lambdas = lambdas.copy()
    last_bound_pressure: tuple[tuple[str, str], ...] = ()
    best_pirls = None
    converged = False
    termination_reason = "max_reml_iter"
    all_lambdas_fixed = not bool(np.any(estimated_mask))
    # consecutive iterations ending on a guard-stopped working update and a dead line search
    guard_stalls = 0
    # consecutive iterations whose working update the guard stopped
    guard_held = 0

    _n_newton_steps = 0
    _n_linesearch_evals = 0
    _n_structured_cache_solves = 0
    _n_block_structured_cache_solves = 0
    _n_linesearch_full_evals = 0
    _n_dead_line_searches = 0
    _n_refused_structured_trials = 0
    # A trial whose unclipped predictor leaves the link's domain or the family's
    # mean space has no REML objective (it would be scored on clipped means) and
    # is refused. So is one holding a row where ``clip_mu`` caps the mean
    # (``mean_space_boundary``): its clipped deviance is flat there, and a
    # cached solve carries no certificate that the cap is the model's own
    # maximum. No trial state warm-starts a solve.
    domain_violation = pair.boundary_violation
    _n_domain_refused_trials = 0
    # full fits at the smoothing parameters of a refused trial (one per line search)
    _n_refused_trial_full_fits = 0
    # score-test stops refused because a concave shoulder was live
    _n_concave_stop_refusals = 0
    # cached trials whose Hessian was negative only within its formation
    # rounding, solved as the semidefinite matrix (``_solve_cached_profiled_system``)
    _cached_solve_disclosure: dict[str, int] = {}
    _outer_step_stats: list[dict[str, Any]] = []
    _tensor_post_stall_unlocked = False
    _prev_tensor_v: float | None = None
    cold = (
        plateau_reachable_components(
            penalties,
            estimated_mask,
            warm_lambdas,
            distribution=distribution,
            coefficient_width=p,
            likelihood_size=_contract_size,
        )
        if start_out is None
        else []
    )
    plateau_start = (
        plateau_start_lambdas(
            cold,
            dm.group_matrices,
            distribution=distribution,
            link=link,
            y=y,
            sample_weight=sample_weight,
            offset=offset_arr,
            weight_semantics=weight_semantics,
            box=box,
        )
        if cold
        else {}
    )
    if plateau_start:
        warm_lambdas = {**(warm_lambdas or {}), **plateau_start}
        if profile is not None:
            profile["reml_plateau_start"] = sorted(plateau_start)
    # === Bootstrap: one FP step from the seeds ===
    # Seeds from ``bootstrap_seed_lambdas``.
    boot_lambdas = bootstrap_seed_lambdas(
        penalties,
        warm_lambdas,
        lambdas,
        estimated_mask,
        dm.group_matrices,
        groups=groups,
        distribution=distribution,
        link=link,
        y=y,
        sample_weight=sample_weight,
        offset=offset_arr,
        weight_semantics=weight_semantics,
        box=box,
    )
    _t0 = _time.perf_counter()
    # A pre-solve is an implementation choice of the exact search. Use its
    # ordinary bootstrap basis and coefficient curvature to anchor a price.
    exact_anchor = level_hold is not None and start_out is not None
    dm_boot = (
        dm
        if exact_anchor
        else rebuild_design_matrix_with_lambdas(
            dm,
            groups,
            boot_lambdas,
            sample_weight,
        )
    )
    _t_rebuild_dm += _time.perf_counter() - _t0
    _t0 = _time.perf_counter()
    penalties_boot, penalty_caches_boot, penalty_ranks_boot = build_penalty_context(
        dm_boot.group_matrices,
        reml_groups,
        cache=penalty_context_cache,
        _reuse_raw_from=penalties,
    )
    _t_penalty_context += _time.perf_counter() - _t0
    S_boot = (
        None
        if use_structured
        else build_penalty_matrix(
            dm_boot.group_matrices,
            groups,
            boot_lambdas,
            p,
            reml_penalties=penalties_boot,
        )
    )
    _pirls_start = _time.perf_counter()
    cache: dict = {}
    bootstrap_fit = (
        fit_irls_direct if level_hold is None else partial(level_hold.bootstrap, fit_irls_direct)
    )
    boot_result, boot_inv, boot_xtwx = bootstrap_fit(
        X=dm_boot,
        y=y,
        weights=sample_weight,
        family=distribution,
        link=link,
        groups=groups,
        lambda2=boot_lambdas,
        offset=offset_arr,
        max_iter=max_pirls_iter,
        tol=pirls_tol,
        return_xtwx=True,
        compute_rank_info=False,
        _return_working_system=not exact_anchor,
        _working_newton=working_newton and not exact_anchor,
        _compute_fit_statistics=exact_anchor,
        _compensate_centred_intercept=not exact_anchor,
        profile=profile,
        cache_out=cache,
        direct_solve=direct_solve,
        S_override=S_boot,
        reml_penalties=penalties_boot,
        debug_recorder=debug_recorder,
        debug_context={"phase": "bootstrap", "reml_iteration": 0},
        trace_run=trace_run,
        trace_purpose="reml_bootstrap",
        separation="record",
        weight_semantics=weight_semantics,
        _clip_rows=clip_rows,
    )
    _t_pirls += _time.perf_counter() - _pirls_start
    dm = dm_boot
    penalties = penalties_boot
    penalty_caches = penalty_caches_boot
    penalty_ranks = penalty_ranks_boot
    shared_tensor_pairs = _shared_tensor_penalty_pairs(penalties, dm.group_matrices)
    shared_tensor_groups = _shared_tensor_group_names(penalties, dm.group_matrices)
    _t0 = _time.perf_counter()
    tensor_pair_summaries = build_tensor_pair_logdet_summaries(
        dm.group_matrices,
        penalties,
        cache=penalty_context_cache,
    )
    _t_tensor_summary += _time.perf_counter() - _t0
    warm_beta = boot_result.beta.copy()
    warm_intercept = float(boot_result.intercept)
    warm_centred = centred_warm_start(boot_result)
    warm_deviance = float(boot_result.deviance)

    # Bootstrap FP step for initial rho
    boot_phi = 1.0
    boot_inv_phi = 1.0
    boot_penalty_rank_total = compute_total_penalty_rank(penalties)
    if not scale_known and penalty_caches is not None:
        pq_boot = total_penalty_quadratic(
            boot_result.beta,
            boot_lambdas,
            penalties,
            list(dm.group_matrices),
        )
        if boot_result.reml_hessian_rank is None:
            raise RuntimeError("discrete REML bootstrap is missing full-H rank metadata")
        M_p = compute_penalty_nullity(
            S_boot,
            hessian_rank=boot_result.reml_hessian_rank,
            penalties=penalties,
            lambdas=boot_lambdas,
            coefficient_width=p,
        )
        penalized_deviance = float(boot_result.deviance + pq_boot)
        if scale_profile is not None:
            boot_scale = scale_profile.profile(penalized_deviance, M_p)
            boot_phi = boot_scale.phi
            boot_inv_phi = boot_scale.inverse_phi
        else:
            boot_phi = max(
                penalized_deviance / max(_contract_size() - M_p, 1.0),
                1e-10,
            )
            boot_inv_phi = 1.0 / max(boot_phi, 1e-10)
    else:
        pq_boot = total_penalty_quadratic(
            boot_result.beta,
            boot_lambdas,
            penalties,
            list(dm.group_matrices),
        )
    bootstrap_log_step_cap = 4.0

    # Store original fixed lambda values for exact restoration after exp->clip
    fixed_lambdas: dict[str, float] = {}
    for i, pc in enumerate(penalties):
        if not estimated_mask[i]:
            fixed_lambdas[pc.name] = float(lambdas[pc.name])

    rho = np.zeros(m, dtype=np.float64)
    _bootstrap_component_stats: list[dict[str, float | int | str]] = []
    for i, pc in enumerate(penalties):
        if not estimated_mask[i]:
            fixed_val = fixed_lambdas[pc.name]
            rho[i] = np.clip(np.log(max(fixed_val, box.floor)), log_lo, log_hi)
            continue
        if warm_lambdas and pc.name in warm_lambdas:
            # The warm start is the iterate; no Fellner-Schall step from it.
            rho[i] = np.clip(np.log(boot_lambdas[pc.name]), log_lo, log_hi)
            continue
        beta_g = boot_result.beta[pc.group_sl]
        gm = dm.group_matrices[pc.group_index]
        quad = penalty_component_quadratic(pc, beta_g, gm)
        trace_term = as_hessian_factor(boot_inv).trace_inverse_penalty(pc)
        r_j = pc.rank if pc.rank > 0 else (penalty_ranks[pc.name] if penalty_ranks else 0.0)
        denom = boot_inv_phi * quad + trace_term
        lam_fp = r_j / denom if denom * box.unit > 1e-12 else box.clip(1.0)
        lam_fp_clipped = box.clip(lam_fp)
        _bootstrap_component_stats.append(
            {
                "name": pc.name,
                "group_name": pc.group_name,
                "rank": float(r_j),
                "quad": quad,
                "trace_term": trace_term,
                "denom": denom,
                "lam_fp_raw": float(lam_fp),
                "lam_fp_clipped": lam_fp_clipped,
                "beta_norm": float(np.linalg.norm(beta_g)),
                "omega_frob": (
                    float(np.sqrt(pc.group_sl.stop - pc.group_sl.start))
                    if pc.penalty_kind == "identity"
                    else float(np.linalg.norm(pc.omega_ssp))
                ),
                "block_dim": int(beta_g.shape[0]),
            }
        )
        lam_prev = max(float(lambdas.get(pc.name, 1e-4)), box.floor)
        log_prev = np.log(lam_prev)
        log_target = np.log(max(lam_fp, box.floor))
        if groups[pc.group_index].interaction:
            log_target = np.clip(
                log_target,
                log_prev - bootstrap_log_step_cap,
                log_prev + bootstrap_log_step_cap,
            )
        rho[i] = np.clip(log_target, log_lo, log_hi)

    if verbose:
        boot_lam_str = ", ".join(
            f"{name}={np.exp(rho[i]):.4g}" for i, name in enumerate(group_names)
        )
        print(f"  REML bootstrap: lambdas=[{boot_lam_str}]")

    def working_fit(candidate_lambdas: dict[str, float], iteration: int):
        """One working-model update at these smoothing parameters, from the warm state."""
        nonlocal _t_pirls
        S_cand = (
            None
            if use_structured
            else build_penalty_matrix(
                dm.group_matrices,
                groups,
                candidate_lambdas,
                p,
                reml_penalties=penalties,
            )
        )
        _t0 = _time.perf_counter()
        cache: dict = {}
        pirls_result, XtWX_S_inv, XtWX = fit_irls_direct(
            X=dm,
            y=y,
            weights=sample_weight,
            family=distribution,
            link=link,
            groups=groups,
            lambda2=candidate_lambdas,
            offset=offset_arr,
            beta_init=warm_beta,
            intercept_init=warm_intercept,
            _centred_init=warm_centred,
            max_iter=1,
            tol=pirls_tol,
            return_xtwx=True,
            compute_rank_info=False,
            _return_working_system=True,
            _working_newton=working_newton,
            _compute_fit_statistics=False,
            _deviance_init=warm_deviance,
            profile=profile,
            cache_out=cache,
            direct_solve=direct_solve,
            S_override=S_cand,
            reml_penalties=penalties,
            debug_recorder=debug_recorder,
            debug_context={"phase": "candidate", "reml_iteration": iteration},
            trace_run=trace_run,
            trace_purpose="reml_candidate",
            separation="record",
            weight_semantics=weight_semantics,
            _clip_rows=clip_rows,
        )
        _t_pirls += _time.perf_counter() - _t0
        return S_cand, pirls_result, XtWX_S_inv, XtWX, cache

    def cold_fit(
        candidate_lambdas: dict[str, float],
        iteration: int,
        phase: str = "mean_space_restoration",
        S_cold: NDArray | None = None,
        cache_out: dict | None = None,
        wall_state_read: bool = False,
    ):
        """The full penalized fit at these smoothing parameters from a cold start.

        A state with rows at the mean-space boundary is no start (its clipped
        deviance is flat there), so a fit that must judge the boundary starts
        here. ``wall_state_read``: the search reads a fit's state on the wall
        (``fit_irls_direct``'s ``_wall_state_discarded`` otherwise). Returns the
        result, its inverse factor and ``X'WX``.
        """
        nonlocal _t_pirls
        _t0 = _time.perf_counter()
        if S_cold is None and not use_structured:
            S_cold = build_penalty_matrix(
                dm.group_matrices, groups, candidate_lambdas, p, reml_penalties=penalties
            )
        result, inverse, xtwx = fit_irls_direct(
            X=dm,
            y=y,
            weights=sample_weight,
            family=distribution,
            link=link,
            groups=groups,
            lambda2=candidate_lambdas,
            offset=offset_arr,
            max_iter=max_pirls_iter,
            tol=pirls_tol,
            return_xtwx=True,
            compute_rank_info=False,
            _compute_fit_statistics=False,
            profile=profile,
            direct_solve=direct_solve,
            S_override=S_cold,
            reml_penalties=penalties,
            debug_recorder=debug_recorder,
            debug_context={"phase": phase, "reml_iteration": iteration},
            separation="record",
            weight_semantics=weight_semantics,
            cache_out=cache_out,
            _clip_rows=clip_rows,
            _wall_state_discarded=not wall_state_read,
        )
        _t_pirls += _time.perf_counter() - _t0
        return result, inverse, xtwx

    def penalty_at(trial_lambdas: dict[str, float]):
        """The penalty a dense fit at these smoothing parameters holds; ``None`` structured."""
        if use_structured:
            return None
        return build_penalty_matrix(
            dm.group_matrices, groups, trial_lambdas, p, reml_penalties=penalties
        )

    def cold_trial(
        trial_lambdas: dict[str, float],
        S_trial,
        iteration: int,
        phase: str,
        wall_state_read: bool = False,
    ):
        """A cold full fit and its criterion: ``(result, criterion)``.

        ``criterion()`` evaluates the criterion at the fit's mode when called,
        as ``(value, rounding)``, ``None`` with no mode: a fit that ends on the
        wall has none, as every PIRLS stop beside it is judged. The fit raises
        what ``cold_fit`` raises.
        """
        trial_cache: dict | None = {} if identified and not use_structured else None
        result, inverse, xtwx = cold_fit(
            trial_lambdas, iteration, phase, S_trial, trial_cache, wall_state_read
        )

        def criterion() -> tuple[float, float] | None:
            nonlocal _n_refused_structured_trials
            if not result.converged:
                return None
            dense = dense_hessian(trial_cache)
            try:
                value = reml_laml_objective(
                    dm,
                    distribution,
                    link,
                    groups,
                    y,
                    result,
                    trial_lambdas,
                    sample_weight,
                    offset_arr,
                    XtWX=xtwx,
                    penalty_caches=penalty_caches,
                    log_det_H=identified.log_det(inverse, result.log_det_H, dense),
                    hessian_rank=(
                        identified.rank(result.reml_hessian_rank, inverse, dense)
                        if identified
                        else None
                    ),
                    S_override=S_trial,
                    reml_penalties=penalties,
                    tensor_pair_evaluations=evaluate_tensor_pair_logdet_summaries(
                        tensor_pair_summaries, trial_lambdas
                    ),
                    scale_profile=scale_profile,
                    weight_semantics=weight_semantics,
                    return_evaluation=True,
                )
            except PenaltyNumericalError:
                return None
            except StructuredSolverError:
                _n_refused_structured_trials += 1
                return None
            if isinstance(value, REMLObjectiveEvaluation):
                return float(value.value), float(value.roundoff)
            return float(value), 0.0

        return result, criterion

    def full_trial_objective(trial_lambdas: dict[str, float], S_trial, iteration: int):
        """A trial's criterion on a cold full fit: ``(result, objective)``, or ``None`` with no mode.

        Its cached trials left the domain, so the wall may hold this fit's
        maximum (``cold_trial``). A fit the structured factor refuses has no
        objective either, as an exact trial has none; no other solver is tried.
        """
        nonlocal _n_refused_structured_trials
        try:
            result, criterion = cold_trial(
                trial_lambdas, S_trial, iteration, "line_search_full_fit"
            )
        except StructuredSolverError:
            _n_refused_structured_trials += 1
            return None
        value = criterion()
        return None if value is None else (result, value[0])

    def restoration_point(rho_start: NDArray, offset: float):
        """``(rho, lambdas)`` on the restoration's ray: every estimated log penalty up by ``offset``."""
        rho_ray = np.where(estimated_mask, np.clip(rho_start + offset, log_lo, log_hi), rho_start)
        ray_lambdas = lambdas.copy()
        for name, val in zip(group_names, np.exp(rho_ray), strict=False):
            ray_lambdas[name] = box.clip(val)
        ray_lambdas.update(fixed_lambdas)
        return rho_ray, ray_lambdas

    # === POI loop: one PIRLS step + one Newton lambda step ===
    n_mean_space_restorations = 0
    # The restorations so far, for the rule that ends a search back on the
    # wall (below): whether one raised the penalties off it, the rows their
    # boundary fits held on it, and the lowest criterion one reached, with
    # its rounding.
    restored = False
    restored_rows = np.zeros(y.shape[0], dtype=bool)
    restored_criterion: tuple[float, float] | None = None

    def wall_rows(result) -> NDArray:
        """The positive-weight rows a fit's state holds on the mean-space wall."""
        boundary = pair.mean_space_boundary
        if boundary is None:
            return np.zeros(0, dtype=np.intp)
        eta = linear_predictor(dm, result, offset_arr)
        return np.flatnonzero(boundary(eta) & (sample_weight > 0.0))

    # whether a dead line search still scores its largest refused step on a full fit
    refused_step_full_fits = True
    prev_obj = np.inf
    current_roundoff = None
    stop_evidence = None
    # The stop judges the active set only: a flat frozen direction keeps a
    # tiny gradient forever, and counting it would spin to max_reml_iter.
    stop_criterion_frozen_d = None
    previous_step = np.inf
    previous_idx: NDArray | None = None
    end_residual_dfs = (math.nan, math.nan)
    for poi_iter in range(max_reml_iter):
        end_residual_dfs = (math.nan, math.nan)
        rho_clipped = np.clip(rho, log_lo, log_hi)
        # The shared-tensor trust region: coordinates within base_cap, shared
        # pairs' half-differences within cap_v, widened after one accepted full
        # step. A concave shoulder's step is that box's edge.
        base_cap = 1.0 if not _tensor_post_stall_unlocked else 2.5
        cap_v = 0.25 if not _tensor_post_stall_unlocked else 1.0
        shoulder_step = base_cap if use_tensor_linesearch else max_newton_step
        cand_lambdas = lambdas.copy()
        for name, val in zip(group_names, np.exp(rho_clipped), strict=False):
            cand_lambdas[name] = box.clip(val)
        cand_lambdas.update(fixed_lambdas)

        # --- Step 1: One PIRLS step (W update) ---
        S_cand, pirls_result, XtWX_S_inv, XtWX, cache = working_fit(cand_lambdas, poi_iter + 1)
        if (
            pirls_result.termination_reason == "mean_space_boundary"
            and pair.mean_space_violation is not None
        ):
            # No interior mode here, as in direct.py: a cold full fit confirms
            # it (a warm one-step update can overshoot), then every estimated
            # penalty rises in doubling log-steps until a cold fit is interior.
            # The search goes on from that first interior fit: its Newton step
            # reads the criterion's own gradient and curvature there, which
            # selects within the bracket better than a point placed by the
            # bracket's ends.
            #
            # A search back on the wall after a restoration restores again
            # only onto a new wall and to a lower criterion. It stops on the
            # boundary (B) before doubling, when the rows its boundary fit
            # holds are none or include a row an earlier restoration's held,
            # or (A) once interior, when the restored criterion is not below
            # the lowest an earlier restoration reached by more than both
            # values' rounding. The one-step updates lag the wall at the
            # smoothing parameters they step to, so without the rule they
            # return to the same wall and restore there again, a cycle.
            # Termination: every restoration after the first holds a
            # nonempty set of rows disjoint from all earlier ones (B), so a
            # search restores at most one more time than it has rows,
            # whatever its budget, each restoration a finite doubling to the
            # upper bound; and the restored criteria
            # strictly fall (A), so no restored point recurs, as a filter
            # method's restoration phase must deliver a point its filter
            # accepts (Fletcher & Leyffer 2002, Math. Program. 91, 239-269).
            restoration_step = 1.0
            rho_at_boundary, boundary_lambdas = rho_clipped, cand_lambdas
            cold, cold_criterion = cold_trial(
                cand_lambdas,
                penalty_at(cand_lambdas),
                poi_iter + 1,
                "mean_space_restoration",
                wall_state_read=True,
            )
            boundary = cold
            held = wall_rows(cold) if cold.termination_reason == "mean_space_boundary" else None
            repeated_rows = bool(held is not None and np.any(restored_rows[held]))
            returned = bool(restored and held is not None and (held.size == 0 or repeated_rows))
            at_upper_bound = no_lower_criterion = False
            while cold.termination_reason == "mean_space_boundary":
                at_upper_bound = not bool(np.any(estimated_mask & (rho_clipped < log_hi)))
                if returned or at_upper_bound:
                    termination_reason = "mean_space_boundary"
                    break
                rho_clipped, cand_lambdas = restoration_point(rho_at_boundary, restoration_step)
                restoration_step *= 2.0
                n_mean_space_restorations += 1
                # a probe on the wall is discarded, except at the upper bound, where it ends the search
                cold, cold_criterion = cold_trial(
                    cand_lambdas,
                    penalty_at(cand_lambdas),
                    poi_iter + 1,
                    "mean_space_restoration",
                    wall_state_read=not bool(np.any(estimated_mask & (rho_clipped < log_hi))),
                )
            if restoration_step > 1.0 and termination_reason != "mean_space_boundary":
                value = cold_criterion()
                lower = bool(
                    value is not None
                    and (
                        restored_criterion is None
                        or restored_criterion[0] - value[0] > restored_criterion[1] + value[1]
                    )
                )
                if restored and not lower:
                    returned = no_lower_criterion = True
                    termination_reason = "mean_space_boundary"
                    rho_clipped, cand_lambdas, cold = rho_at_boundary, boundary_lambdas, boundary
                else:
                    assert held is not None
                    restored_rows[held] = True
                    if lower:
                        restored_criterion = value
            rho = rho_clipped
            if restoration_step > 1.0 and not returned:
                previous_step, previous_idx = np.inf, None
                restored = True
            warm_beta, warm_intercept = cold.beta.copy(), float(cold.intercept)
            warm_centred, warm_deviance = centred_warm_start(cold), float(cold.deviance)
            if termination_reason == "mean_space_boundary":
                # No penalty moves the rows, or the search came back to the
                # wall after a restoration: the criterion is undefined there.
                pirls_result, candidate_group_matrices = cold, dm.group_matrices
                if lambda_history[-1] != cand_lambdas:
                    lambda_history.append(cand_lambdas.copy())
                stop_evidence = {
                    "test": "mean_space_boundary",
                    "iter": poi_iter + 1,
                    "boundary_row_count": int(cold.mean_space_boundary_rows),
                    "unresolved_direction": bool(cold.mean_space_boundary_unresolved),
                    "estimated_at_upper_bound": bool(np.any(estimated_mask)) and at_upper_bound,
                    "returned_after_restoration": not at_upper_bound,
                    "restoration_repeated_rows": repeated_rows,
                    "restoration_no_lower_criterion": no_lower_criterion,
                }
                break
            S_cand, pirls_result, XtWX_S_inv, XtWX, cache = working_fit(cand_lambdas, poi_iter + 1)
        # A working update that leaves a row outside the link's domain is no
        # state of the model and is never scored. The update repeats from it at
        # these smoothing parameters, as PIRLS iterates, within PIRLS's budget;
        # the warm start's guard moves each start into the domain where an
        # intercept shift can (``fit_irls_direct``). An update that returns the
        # coefficients it started from is a fixed point outside the domain.
        # Either way no state inside was found, the criterion does not exist,
        # and the search raises the typed error the exact route raises, which
        # power searches route around.
        domain_updates = 1
        while pirls_result.termination_reason == "link_domain_infeasible":
            start = pirls_result
            if domain_updates < max_pirls_iter:
                warm_beta, warm_intercept = start.beta.copy(), float(start.intercept)
                warm_centred, warm_deviance = centred_warm_start(start), float(start.deviance)
                S_cand, pirls_result, XtWX_S_inv, XtWX, cache = working_fit(
                    cand_lambdas, poi_iter + 1
                )
                domain_updates += 1
            if pirls_result is not start and not (
                pirls_result.termination_reason == "link_domain_infeasible"
                and pirls_result.intercept == start.intercept
                and np.array_equal(pirls_result.beta, start.beta)
            ):
                continue
            raise ObservedModeNotConvergedError(
                "REML smoothing selection found no coefficient state that keeps every "
                f"row's linear predictor inside the range the {type(link).__name__} allows "
                f"a {type(distribution).__name__} mean, so its criterion does not exist. "
                "This link may not suit these data, or the offset puts rows outside that "
                f"range; a {'logit' if isinstance(distribution, Binomial) else 'log'} link "
                "cannot leave it.",
                hint=mode_certification_hint(distribution),
            )
        # The candidate is one working-model update; its convergence flag says
        # the working model has settled at these lambdas (a stationary mode).
        candidate_mode_stationary = bool(pirls_result.converged)
        candidate_group_matrices = dm.group_matrices
        # The next working update starts from this state, or from the mode of
        # an accepted full-fit trial.
        carried = pirls_result
        warm_beta = pirls_result.beta.copy()
        warm_intercept = float(pirls_result.intercept)
        warm_centred = centred_warm_start(pirls_result)
        warm_deviance = float(pirls_result.deviance)

        # the identified part of the Laplace approximation; a
        # dense one restricts the centred Hessian this PIRLS decomposed
        full_inverse = XtWX_S_inv
        full_dense = None if use_structured else dense_hessian(cache)
        XtWX_S_inv = identified.inverse(full_inverse, full_dense)
        c_centered_XtWX = cache.get("centered_XtWX")
        c_structured_system = cache.get("structured_system")
        if use_structured and not isinstance(
            c_structured_system,
            FactorSmoothLeafSystem | SumToZeroLeafSystem | NestedStructuredSystem,
        ):
            raise RuntimeError("Structured discrete REML cache is missing its block system.")
        c_centered_XtWz = cache["centered_rhs"]
        c_mean_x = cache["mean_x"]
        c_mean_z = cache["mean_z"]
        c_sum_W = cache["sum_W"]
        c_null_factor = cache.get("null_column_factor")
        # The cached trials hold the candidate PIRLS's centred state: its
        # centre and its means' offset from it (``mode_score.centre_offset_mean``).
        cand_centre = (
            trial_centre if pirls_result.state_center is None else pirls_result.state_center
        )
        c_offset_mean = cache.get("centre_offset_mean")
        if c_offset_mean is None:
            c_offset_mean = np.asarray(c_mean_x, dtype=np.float64) - cand_centre

        # Evaluate REML objective
        _t0 = _time.perf_counter()
        cand_tensor_pair_evals = evaluate_tensor_pair_logdet_summaries(
            tensor_pair_summaries, cand_lambdas
        )
        objective_evaluation = reml_laml_objective(
            dm,
            distribution,
            link,
            groups,
            y,
            pirls_result,
            cand_lambdas,
            sample_weight,
            offset_arr,
            XtWX=XtWX,
            penalty_caches=penalty_caches,
            log_det_H=identified.log_det(full_inverse, pirls_result.log_det_H, full_dense),
            hessian_rank=(
                identified.rank(pirls_result.reml_hessian_rank, full_inverse, full_dense)
                if identified
                else None
            ),
            S_override=S_cand,
            reml_penalties=penalties,
            tensor_pair_evaluations=cand_tensor_pair_evals,
            scale_profile=scale_profile,
            weight_semantics=weight_semantics,
            return_evaluation=True,
        )

        phi_hat = 1.0
        inverse_phi = 1.0
        inverse_phi_derivative = None
        penalty_nullity: float | None = None
        previous_roundoff = current_roundoff
        current_roundoff = None
        if isinstance(objective_evaluation, REMLObjectiveEvaluation):
            obj = objective_evaluation.value
            current_roundoff = objective_evaluation.roundoff
            penalty_nullity = objective_evaluation.penalty_nullity
            profiled_scale = objective_evaluation.profiled_scale
        else:
            obj = float(objective_evaluation)
            profiled_scale = None
        if not scale_known:
            if profiled_scale is not None:
                phi_hat = profiled_scale.phi
                inverse_phi = profiled_scale.inverse_phi
                inverse_phi_derivative = profiled_scale.d_inverse_phi_d_penalized_deviance
            else:
                if penalty_nullity is None:
                    if pirls_result.reml_hessian_rank is None:
                        raise RuntimeError(
                            "discrete REML iteration is missing full-H rank metadata"
                        )
                    penalty_nullity = compute_penalty_nullity(
                        S_cand,
                        hessian_rank=pirls_result.reml_hessian_rank,
                        penalties=penalties,
                        lambdas=cand_lambdas,
                        coefficient_width=p,
                    )
                if isinstance(objective_evaluation, REMLObjectiveEvaluation):
                    penalized_deviance = objective_evaluation.penalized_deviance
                else:
                    pq = total_penalty_quadratic(
                        pirls_result.beta,
                        cand_lambdas,
                        penalties,
                        list(dm.group_matrices),
                    )
                    penalized_deviance = float(pirls_result.deviance + pq)
                phi_hat = max(
                    penalized_deviance / max(_contract_size() - penalty_nullity, 1.0),
                    1e-10,
                )
                inverse_phi = 1.0 / max(phi_hat, 1e-10)
        _t_objective += _time.perf_counter() - _t0
        objective_history.append(float(obj))
        if trace_run is not None and trace_run.enabled:
            if pirls_result.state_id is None:  # pragma: no cover - trace contract
                raise RuntimeError("traced discrete REML candidate is missing its state ID")
            trace_run.emit_lazy(
                "evaluation",
                lambda: {
                    "state_id": pirls_result.state_id,
                    "evaluation_id": pirls_result.evaluation_id,
                    "solver": "discrete_reml",
                    "phase": "candidate",
                    "outer_iteration": poi_iter + 1,
                    "objective": float(obj),
                    "lambdas": cand_lambdas,
                    "dispersion": float(phi_hat),
                },
                channel="reml",
                purpose="reml_candidate",
                authoritative=False,
            )

        if obj < best_obj:
            best_obj = obj
            best_lambdas = cand_lambdas.copy()
            best_pirls = pirls_result
        lambda_history.append(cand_lambdas.copy())

        if all_lambdas_fixed:
            rho = rho_clipped
            if profile is not None:
                profile["reml_freeze_decision"] = fixed_freeze_record(
                    group_names,
                    direction_penalty_ranks(penalties, penalty_ranks),
                    objective=obj,
                    estimated_mask=estimated_mask,
                )
            converged = True
            termination_reason = "fixed_lambdas"
            break

        # --- Step 2: Newton step on lambda ---
        _t0 = _time.perf_counter()
        grad = reml_direct_gradient(
            dm.group_matrices,
            pirls_result,
            XtWX_S_inv,
            cand_lambdas,
            reml_penalties=penalties,
            phi_hat=phi_hat,
            inverse_phi=inverse_phi,
            tensor_pair_evaluations=cand_tensor_pair_evals,
            penalty_fit_out=penalty_fit,
        )
        if start_out is not None and not scale_known and penalty_nullity is not None:
            # By the profiled scale N - M_p - P / phi; by leverage, that plus
            # twice the slope along a common lambda scale, the gradient's sum.
            scale_df = _contract_size() - penalty_nullity - float(np.sum(penalty_fit))
            end_residual_dfs = (scale_df + 2.0 * float(np.sum(grad)), scale_df)
        # Decide whether these lambdas are terminal before any new Newton step.
        proj_grad_d = project_reml_gradient(
            grad,
            rho_clipped,
            estimated_mask,
            log_lower=log_lo,
            log_upper=log_hi,
        )
        stop_grad_d = mask_frozen_stop_gradient(
            proj_grad_d, stop_criterion_frozen_d, objective=obj, tolerance=_tol
        )
        candidate_convergence = evaluate_reml_candidate(
            iteration=poi_iter,
            objective=obj,
            previous_objective=prev_obj,
            projected_gradient=stop_grad_d,
            tolerance=_tol,
        )
        score_scale_d = candidate_convergence.score_scale
        last_bound_pressure = bound_pressure(
            grad,
            rho_clipped,
            estimated_mask,
            group_names,
            box,
            bar=max(_tol, FLAT_DIRECTION_FREEZE_FLOOR) * score_scale_d,
        )
        proj_grad_norm = candidate_convergence.projected_gradient_norm
        obj_change = candidate_convergence.objective_change
        if (
            start_out is not None
            and start_objective_tol is not None
            and poi_iter > 0
            and obj_change < start_objective_tol * score_scale_d
        ):
            rho = rho_clipped
            termination_reason = "start_objective_tolerance"
            break
        if verbose:
            lam_str = ", ".join(f"{name}={cand_lambdas[name]:.4g}" for name in group_names)
            print(
                f"  POI iter {poi_iter + 1}  obj={obj:.4f}  "
                f"|grad|={proj_grad_norm:.6f}  delta_obj={obj_change:.6g}  [{lam_str}]"
            )
        hess = reml_direct_hessian(
            dm.group_matrices,
            distribution,
            XtWX_S_inv,
            cand_lambdas,
            gradient=grad,
            penalty_caches=penalty_caches,
            pirls_result=pirls_result,
            n_obs=_contract_size(),
            phi_hat=phi_hat,
            inverse_phi=inverse_phi,
            d_inverse_phi_d_penalized_deviance=inverse_phi_derivative,
            penalty_nullity=penalty_nullity if not scale_known else None,
            reml_penalties=penalties,
            tensor_pair_evaluations=cand_tensor_pair_evals,
        )
        if candidate_convergence.converged:
            # The first-order stop, rechecked against this Hessian (``revalidate_stop``).
            stop, refused = revalidate_stop(
                proj_grad_d,
                hess,
                stop_criterion_frozen_d,
                estimated_mask,
                objective=obj,
                tolerance=_tol,
                score_scale=score_scale_d,
                step_bound=shoulder_step,
                names=group_names,
                iteration=poi_iter + 1,
                profile=profile,
                concave_live=concave_live_directions,
                freeze=freeze_flat_directions,
                ranks=lambda: direction_penalty_ranks(penalties, penalty_ranks),
            )
            _n_concave_stop_refusals += refused
            if stop:
                rho = rho_clipped
                prev_obj = obj
                converged = True
                termination_reason = "score_objective_tolerance"
                _t_newton += _time.perf_counter() - _t0
                break
        prev_obj = obj
        if use_structured:
            require_finite_structured_outer_step(grad, hess)

        # Active-set: freeze components with negligible gradient and Hessian
        # (bars in reml/convergence.py).
        direction_ranks = direction_penalty_ranks(penalties, penalty_ranks)
        freeze_decision = freeze_flat_directions(
            proj_grad_d,
            hess,
            direction_ranks,
            estimated_mask,
            objective=obj,
            tolerance=_tol,
            step_bound=shoulder_step,
            guard_stopped=coefficient_walk_guard_stopped(pirls_result),
        )
        frozen_d = freeze_decision.frozen
        # Concave shoulders take the trust-region boundary step below, not
        # the flipped-curvature Newton step (``freeze_flat_directions``).
        shoulder_d = np.asarray(freeze_decision.shoulder, dtype=bool)
        # Projected Newton: a direction its bound holds stays out of the Newton
        # system and steps onto that bound alone (``bound_held_directions``).
        bound_held_d = bound_held_directions(
            grad, rho_clipped, estimated_mask, log_lower=log_lo, log_upper=log_hi
        )
        bound_step_d = bound_held_step(
            grad, rho_clipped, bound_held_d & ~frozen_d, log_lower=log_lo, log_upper=log_hi
        )
        active_idx_d = np.where(~frozen_d & ~shoulder_d & ~bound_held_d)[0]
        # A step that also moves a shoulder or a bound-held direction is not
        # Newton's own: no stop and no contraction rate is read from it.
        off_newton_d = bool(shoulder_d.any() or bound_step_d.any())
        # A shared pair's half-difference is bounded while both margins take a
        # Newton or shoulder step; one frozen or held by its bound leaves the
        # other the coordinate box.
        pair_exempt_d = frozen_d | bound_held_d
        stop_criterion_frozen_d = frozen_d.copy()
        if profile is not None:
            profile["reml_freeze_decision"] = freeze_record(
                group_names,
                proj_grad_d,
                hess,
                freeze_decision,
                score_scale=score_scale_d,
                estimated_mask=estimated_mask,
            )

        # Modified Newton: eigendecompose, flip negatives, floor small eigenvalues
        if active_idx_d.size == 0 and not off_newton_d:
            rho = rho_clipped
            _t_newton += _time.perf_counter() - _t0
            if poi_iter == 0:
                # Do not let a deliberately loose tolerance bypass the
                # two-evaluation convergence contract.
                continue
            if not (obj_change < _tol * score_scale_d) or np.any(
                mask_frozen_stop_gradient(proj_grad_d, frozen_d, objective=obj, tolerance=_tol)
            ):
                # One working-model update per iteration, so an all-frozen
                # verdict can come at a nonstationary mode; exit only once the
                # objective arm agrees the mode has stabilized and no term is
                # held on the looser bar of a guard-stopped coefficient fit.
                continue
            # The evidence reads the gradient under the hold set the stop used.
            candidate_convergence = candidate_convergence.under_holds(
                mask_frozen_stop_gradient(proj_grad_d, frozen_d, objective=obj, tolerance=_tol)
            )
            converged = True
            termination_reason = "active_set_stationary"
            break

        delta = np.zeros(m)
        if active_idx_d.size:
            if active_idx_d.size < m:
                hess_sub_d = hess[np.ix_(active_idx_d, active_idx_d)]
                grad_sub_d = grad[active_idx_d]
            else:
                hess_sub_d = hess
                grad_sub_d = grad

            eigvals_h, eigvecs_h = np.linalg.eigh(hess_sub_d)
            max_eig_d = max(abs(eigvals_h).max(), 1e-12)
            eig_floor_d = max_eig_d * NEWTON_EIGENVALUE_FLOOR
            eigvals_pd = np.maximum(np.abs(eigvals_h), eig_floor_d)
            delta_sub_d = -(eigvecs_h * (1.0 / eigvals_pd)) @ (eigvecs_h.T @ grad_sub_d)
            delta[active_idx_d] = delta_sub_d

        tensor_step_diag = None
        trust_mu = 0.0
        trust_binding: list[str] = []
        gdot_newton = float(grad @ delta)
        gdot_damped = gdot_newton
        if use_tensor_linesearch and active_idx_d.size:
            # Damp the whole step to the trust region; widened after one full
            # step so a margin can move as its partner approaches infinity.
            delta_newton = delta
            delta, trust_mu, trust_binding = _damped_tensor_newton_step(
                eigvecs_h,
                eigvals_pd,
                grad_sub_d,
                active_idx_d,
                m,
                group_names,
                shared_tensor_pairs,
                pair_exempt_d | shoulder_d,
                base_cap,
                cap_v,
            )
            gdot_damped = float(grad @ delta)
            # Descent holds by construction up to the dot product's round-off;
            # a violation is an inconsistent eigen floor or active set: raise.
            descent_slack = 1e-12 * float(np.sum(np.abs(grad * delta)))
            if gdot_damped > descent_slack:
                raise RuntimeError(
                    "Damped discrete tensor step is not a descent direction: "
                    f"iteration {poi_iter + 1}, mu={trust_mu:.6g}, "
                    f"g.delta={gdot_damped:.6g} (undamped {gdot_newton:.6g}), "
                    f"binding={trust_binding}, active={active_idx_d.size}/{m}."
                )
            for group_name, (i, j) in shared_tensor_pairs:
                if pair_exempt_d[i] or pair_exempt_d[j]:
                    continue
                tensor_step_diag = {
                    "group_name": group_name,
                    "delta_u_raw": 0.5 * float(delta_newton[i] + delta_newton[j]),
                    "delta_u_used": 0.5 * float(delta[i] + delta[j]),
                    "delta_v_raw": 0.5 * float(delta_newton[i] - delta_newton[j]),
                    "delta_v_used": 0.5 * float(delta[i] - delta[j]),
                    "cap_u": base_cap,
                    "cap_v": cap_v,
                    "base_cap": base_cap,
                }
                break

        # A concave shoulder's trust-region step: the step bound, downhill.
        delta[shoulder_d] = -np.sign(proj_grad_d[shoulder_d]) * shoulder_step
        if use_tensor_linesearch and shoulder_d.any():
            # A shoulder in an active shared pair keeps the pair's
            # half-difference within cap_v (``_bound_shoulder_in_pair``).
            for _group_name, (i, j) in shared_tensor_pairs:
                if pair_exempt_d[i] or pair_exempt_d[j]:
                    continue
                for own, other in ((i, j), (j, i)):
                    if not shoulder_d[own]:
                        continue
                    delta[own], scale = _bound_shoulder_in_pair(
                        float(delta[own]), float(delta[other]), cap_v
                    )
                    if scale < 1.0:
                        delta *= scale
        delta += bound_step_d
        if use_tensor_linesearch and not active_idx_d.size:
            delta_newton = delta
        # Step capping on the generic path: scale the whole vector.
        if not use_tensor_linesearch:
            local_max_newton_step = max_newton_step
            max_delta = float(np.max(np.abs(delta)))
            max_delta_raw = max_delta
            if max_delta > local_max_newton_step:
                delta *= local_max_newton_step / max_delta
        else:
            max_delta = float(np.max(np.abs(delta)))
            max_delta_raw = float(np.max(np.abs(delta_newton)))
        # The stop on the Newton step left, at a settled working model: each step
        # updates the working weights once, so a small step can precede a weight
        # move. Two running, as a settled model can still move once more.
        step_bar = newton_step_stop_bar(_tol)
        if (
            start_out is None
            and candidate_mode_stationary
            and active_idx_d.size
            and not off_newton_d
            and newton_step_same_terms(previous_idx, active_idx_d)
            and previous_step <= step_bar
            and newton_step_settled(max_delta_raw, previous_step, bar=step_bar)
            and newton_step_resolved(hess_sub_d, grad_sub_d, bar=step_bar)
        ):
            stop_evidence = newton_step_evidence(
                poi_iter + 1, max_delta_raw, previous_step, step_bar, step_taken=False
            )
            if profile is not None:
                if np.any(frozen_d & estimated_mask):
                    # The current gradient and Hessian just reproduced the
                    # held set that the preceding accepted step used.
                    profile["reml_freeze_revalidated"] = True
                profile["reml_newton_step_stop"] = stop_evidence
            rho = rho_clipped
            converged = True
            termination_reason = "newton_step_tolerance"
            _t_newton += _time.perf_counter() - _t0
            break
        # A shoulder's trust-region move shifts the working weights like any step.
        previous_step = max(max_delta_raw, max_delta)
        previous_idx = None
        _t_newton += _time.perf_counter() - _t0
        _n_newton_steps += 1

        # --- Step 3: Line search (step halving on working-model REML) ---
        _t0 = _time.perf_counter()
        accepted = False
        step = 1.0
        halving_count = 0
        had_feasible_trial = False
        evaluated_feasible_trial = False
        # the largest trial the domain refused: (step, rho, lambdas, S)
        first_refused = None
        # With A = H_pd + mu I, delta = -A^-1 g, the quadratic predicts descent
        # at every step in (0, 1], so it cannot filter damped steps; higher
        # order terms can still need a small one, so keep the full budget.
        local_max_halving = max_halving
        if use_tensor_linesearch and max_delta < 1e-12:
            local_max_halving = 0
        # Relaxed Armijo for a noisy objective (Shi, Xie, Byrd & Nocedal 2022,
        # SIAM J. Optim. 32(1); Hamaguchi, Marumo & Takeda 2026, arXiv
        # 2603.10642, eq. 4): when the predicted decrease -g'd is below the stop
        # resolution ``tol (1 + |V|)``, accept a trial no worse than that
        # resolution, leaving the decision to the gradient. Otherwise strict.
        resolution = _tol * score_scale_d
        unresolvable_step = -float(grad @ delta) <= resolution
        tail_delta = (
            flat_tail_trial(
                delta,
                proj_grad_d,
                grad,
                penalty_fit,
                isolated,
                freeze_decision,
                bar=flat_score_bar(_tol),
                step_cap=max_newton_step,
            )
            if allow_tail_trial
            and _tol <= 1e-9
            and not use_tensor_linesearch
            and not shoulder_d.any()
            else None
        )
        if tail_delta is not None:
            allow_tail_trial = False
        for _ls in range(local_max_halving + int(tail_delta is not None)):
            taking_tail = tail_delta is not None and _ls == 0
            if tail_delta is not None and _ls == 1:
                step = 1.0  # The unmodified Newton proposal still gets its full trial.
            direction = tail_delta if tail_delta is not None and taking_tail else delta
            rho_trial = np.clip(rho + step * direction, log_lo, log_hi)
            if use_tensor_linesearch and bool(np.all(np.abs(rho_trial - rho_clipped) <= 1e-12)):
                # Every moving coordinate is pinned at a bound; a shorter
                # step moves even less. Nothing feasible was tried.
                break
            had_feasible_trial = True
            trial_lambdas = lambdas.copy()
            for name, val in zip(group_names, np.exp(rho_trial), strict=False):
                trial_lambdas[name] = box.clip(val)
            trial_lambdas.update(fixed_lambdas)

            _n_linesearch_evals += 1
            if use_tensor_linesearch:
                _tfull0 = _time.perf_counter()

            S_trial = (
                None
                if use_structured
                else build_penalty_matrix(
                    dm.group_matrices,
                    groups,
                    trial_lambdas,
                    p,
                    reml_penalties=penalties,
                )
            )

            # Solve the cached profiled-intercept system analytically
            # (O(p^3), no data pass).
            _tls0 = _time.perf_counter()
            if use_structured:
                if not isinstance(
                    c_structured_system,
                    FactorSmoothLeafSystem | SumToZeroLeafSystem | NestedStructuredSystem,
                ):  # pragma: no cover - validated above
                    raise RuntimeError("Structured cached solve has no block system.")
                try:
                    with _structured_solver_errors():
                        cached_solution = solve_cached_structured(
                            c_structured_system,
                            list(dm.group_matrices),
                            groups,
                            trial_lambdas,
                            reml_penalties=penalties,
                        )
                    log_det_H_trial = cached_solution.log_det_H
                    hessian_rank_trial = cached_solution.hessian_rank
                    if identified:
                        # the trial factor's identified part, inside the same
                        # refusal handling: a factor that refuses it supplies
                        # no objective either
                        trial_factor = getattr(cached_solution, "factor", None)
                        log_det_H_trial = identified.log_det(trial_factor, log_det_H_trial)
                        hessian_rank_trial = identified.rank(hessian_rank_trial, trial_factor)
                except StructuredSolverError:
                    # A trial the factor cannot certify has no objective: try a
                    # shorter step, as the exact engine does; no other solver.
                    _n_refused_structured_trials += 1
                    step *= 0.5
                    halving_count += 1
                    continue
                beta_trial = cached_solution.beta
                factor_alpha = cached_solution.centred_intercept
                factor_centre = cached_solution.state_center
                if factor_alpha is None or factor_centre is None:  # pragma: no cover - invariant
                    raise RuntimeError("Structured cached solve omitted its centred state.")
                # the factor's centred alpha, carried to the candidate's centre;
                # never from the raw intercept, which cancels c' beta at an offset
                centred_intercept_trial = float(factor_alpha) + math.fsum(
                    (cand_centre - factor_centre) * beta_trial
                )
                intercept_trial = centred_intercept_trial - math.fsum(cand_centre * beta_trial)
            else:
                if c_centered_XtWX is None or S_trial is None:
                    raise RuntimeError("Dense cached solve is missing matrix geometry.")
                beta_trial, intercept_trial, log_det_H_trial, hessian_rank_trial = (
                    _solve_cached_profiled_system(
                        c_centered_XtWX,
                        S_trial,
                        c_centered_XtWz,
                        c_mean_x,
                        c_sum_W,
                        c_mean_z,
                        n_rows=dm.n,
                        disclosure=_cached_solve_disclosure,
                        null_factor=c_null_factor,
                    )
                )
                centred_intercept_trial = _cached_centred_intercept(
                    c_mean_z, c_offset_mean, beta_trial
                )
                intercept_trial = centred_intercept_trial - math.fsum(cand_centre * beta_trial)
                if identified:
                    # the identified part of the same trial Hessian H_c, under
                    # the same formation bound, restricted to its kept slopes
                    trial_dense = (
                        c_centered_XtWX + S_trial,
                        float(c_sum_W),
                        _profiled_formation_error(
                            c_centered_XtWX, S_trial, c_mean_x, c_sum_W, dm.n
                        ),
                    )
                    log_det_H_trial = identified.log_det(None, log_det_H_trial, trial_dense)
                    hessian_rank_trial = identified.rank(hessian_rank_trial, None, trial_dense)
            cached_solve_elapsed = _time.perf_counter() - _tls0
            _t_linesearch_solve += cached_solve_elapsed
            if use_structured:
                _t_structured_cache_solve += cached_solve_elapsed
                _n_structured_cache_solves += 1
                if isinstance(
                    c_structured_system,
                    FactorSmoothLeafSystem | SumToZeroLeafSystem,
                ):
                    _t_block_structured_cache_solve += cached_solve_elapsed
                    _n_block_structured_cache_solves += 1

            # Only the true objective can accept this trial.
            eta_unclipped_trial = (
                centred_intercept_trial + centred_matvec(dm, beta_trial, cand_centre) + offset_arr
            )
            if domain_violation is not None and domain_violation(
                eta_unclipped_trial, sample_weight
            ):
                _n_domain_refused_trials += 1
                if first_refused is None and not taking_tail:
                    first_refused = (step, rho_trial, trial_lambdas, S_trial)
                step *= 0.5
                halving_count += 1
                continue
            from superglm.solvers.irls_state import state_at

            eta_trial, mu_trial, dev_trial = state_at(
                distribution, link, eta_unclipped_trial, y, sample_weight
            )
            if clip_rows.state == "likelihood":
                dev_trial = likelihood_deviance(
                    distribution,
                    link,
                    y,
                    sample_weight,
                    eta_unclipped_trial,
                    eta_trial,
                    mu_trial,
                    dev_trial,
                )
            trial_pirls = PIRLSResult(
                beta=beta_trial,
                intercept=intercept_trial,
                deviance=dev_trial,
                n_iter=0,
                converged=True,
                phi=phi_hat,
                effective_df=0.0,
                log_det_H=log_det_H_trial,
                reml_hessian_rank=hessian_rank_trial,
                centred_intercept=centred_intercept_trial,
                state_center=cand_centre,
                clip_rows=published_rows(
                    clip_rows,
                    distribution,
                    link,
                    sample_weight,
                    eta_unclipped_trial,
                    eta_trial,
                    mu_trial,
                ),
            )
            trial_tensor_pair_evals = evaluate_tensor_pair_logdet_summaries(
                tensor_pair_summaries, trial_lambdas
            )
            try:
                trial_obj = reml_laml_objective(
                    dm,
                    distribution,
                    link,
                    groups,
                    y,
                    trial_pirls,
                    trial_lambdas,
                    sample_weight,
                    offset_arr,
                    XtWX=XtWX,
                    penalty_caches=penalty_caches,
                    log_det_H=log_det_H_trial,
                    S_override=S_trial,
                    reml_penalties=penalties,
                    tensor_pair_evaluations=trial_tensor_pair_evals,
                    scale_profile=scale_profile,
                    weight_semantics=weight_semantics,
                )
            except PenaltyNumericalError:
                # A trial whose penalty geometry is refused has no objective:
                # try a shorter step, as the exact engine does.
                step *= 0.5
                halving_count += 1
                continue
            if isinstance(trial_obj, REMLObjectiveEvaluation):
                raise TypeError("Trial objective must be scalar when return_evaluation=False")
            _n_linesearch_full_evals += 1
            if use_tensor_linesearch:
                _t_linesearch_full_obj += _time.perf_counter() - _tfull0
            # The cached trial solve is an exact solve of the profiled
            # working-model system, so the trial's own mode is stationary
            # by construction; a finite rejected objective is evidence.
            if (
                not taking_tail
                and np.any(rho_trial != rho_clipped)
                and trial_counts_as_precision_evidence(trial_pirls.converged, trial_obj)
            ):
                evaluated_feasible_trial = True

            if trial_obj < obj or (
                not taking_tail and unresolvable_step and trial_obj <= obj + resolution
            ):
                if taking_tail:
                    allow_tail_trial = True
                elif not off_newton_d and step == 1.0:
                    previous_idx = active_idx_d.copy()
                rho = rho_trial
                warm_beta = beta_trial.copy()
                warm_intercept = intercept_trial
                warm_centred = (centred_intercept_trial, cand_centre)
                warm_deviance = dev_trial
                accepted = True
                break

            step *= 0.5
            halving_count += 1

        if not accepted and first_refused is not None and refused_step_full_fits:
            # A line search that accepted no cached trial scores its largest
            # domain-refused step on a full fit, as every exact trial is
            # (outer iteration; Wood 2008, JRSS-B 70(3)): the working model's
            # solution left the domain there, the criterion's own mode need
            # not. The fit starts cold, since the candidate may hold rows at
            # the boundary; one with no converged mode stays refused. The
            # first full fit that is not accepted ends these fits for the rest
            # of the search, so a search that gains nothing from them pays one.
            refused_step_full_fits = False
            full_step, rho_full, full_lambdas, S_full = first_refused
            _n_refused_trial_full_fits += 1
            full_trial = full_trial_objective(full_lambdas, S_full, poi_iter + 1)
            if full_trial is not None:
                full_result, full_obj = full_trial
                if np.any(rho_full != rho_clipped) and trial_counts_as_precision_evidence(
                    True, full_obj
                ):
                    evaluated_feasible_trial = True
                if full_obj < obj or (unresolvable_step and full_obj <= obj + resolution):
                    if not off_newton_d and full_step == 1.0:
                        previous_idx = active_idx_d.copy()
                    step, rho, carried, accepted = full_step, rho_full, full_result, True
                    refused_step_full_fits = True
                    warm_beta = full_result.beta.copy()
                    warm_intercept = float(full_result.intercept)
                    warm_centred = centred_warm_start(full_result)
                    warm_deviance = float(full_result.deviance)

        _t_linesearch += _time.perf_counter() - _t0
        if use_tensor_linesearch and accepted and halving_count == 0:
            _tensor_post_stall_unlocked = True

        if not accepted:
            # Every trial was rejected: keep the evaluated candidate, never an
            # unscored fallback the criterion did not accept.
            rho = rho_clipped

        if use_tensor_linesearch:
            tensor_names = [pc.name for pc in penalties if pc.group_name in shared_tensor_groups]
            tensor_lams = {name: float(cand_lambdas[name]) for name in tensor_names}
            tensor_log_ratio = None
            if len(tensor_names) == 2:
                tensor_log_ratio = float(
                    np.log(max(cand_lambdas[tensor_names[0]], 1e-12))
                    - np.log(max(cand_lambdas[tensor_names[1]], 1e-12))
                )
            _outer_step_stats.append(
                {
                    "iter": poi_iter + 1,
                    "grad_norm": proj_grad_norm,
                    "max_delta_raw": max_delta_raw,
                    "max_delta_used": float(np.max(np.abs(delta))),
                    # the shared-tensor box the step was held to (generic path: None)
                    "base_cap": float(base_cap) if use_tensor_linesearch else None,
                    "cap_v": float(cap_v) if use_tensor_linesearch else None,
                    "accepted_step": step if accepted else 0.0,
                    "halvings": halving_count,
                    "accepted": accepted,
                    "dead_search": bool(not accepted and had_feasible_trial),
                    "candidate_mode_stationary": candidate_mode_stationary,
                    "trust_mu": trust_mu,
                    "trust_binding": list(trust_binding),
                    "gdot_newton": gdot_newton,
                    "gdot_damped": gdot_damped,
                    "tensor_log_ratio": tensor_log_ratio,
                    "tensor_lambdas": tensor_lams,
                    "tensor_uv": tensor_step_diag,
                    "tensor_v_sign_flip": (
                        None
                        if tensor_log_ratio is None or _prev_tensor_v is None
                        else bool(
                            (_prev_tensor_v > 0 and tensor_log_ratio < 0)
                            or (_prev_tensor_v < 0 and tensor_log_ratio > 0)
                        )
                    ),
                }
            )
            if tensor_log_ratio is not None:
                _prev_tensor_v = tensor_log_ratio

        if not accepted and had_feasible_trial:
            # A rejected step cannot supply a contraction rate. On the generic
            # path, a settled working objective and a small PD Newton step can
            # instead ask the shared precision test about a scored rejection.
            _n_dead_line_searches += 1
            if (
                poi_iter > 0
                and candidate_mode_stationary
                and (
                    use_tensor_linesearch
                    or (
                        evaluated_feasible_trial
                        and not shoulder_d.any()
                        and active_idx_d.size
                        and obj_change < resolution
                        and max_delta_raw <= step_bar
                        and newton_step_resolved(hess_sub_d, grad_sub_d, bar=step_bar)
                    )
                )
            ):
                active_grad_norm = (
                    float(np.max(np.abs(np.where(frozen_d, 0.0, proj_grad_d))))
                    if proj_grad_d.size
                    else 0.0
                )
                evidence = evaluated_feasible_trial and trial_counts_as_precision_evidence(
                    candidate_mode_stationary, obj
                )
                # The decrement arm, as on the exact engine: the undamped
                # Newton step's predicted decrease, withheld when the trust
                # region damped the step (mu > 0) or the Hessian needed
                # modification.
                predicted_decrease = (
                    None
                    if trust_mu > 0.0 or bool(shoulder_d.any()) or not active_idx_d.size
                    else newton_predicted_decrease(
                        grad_sub_d, eigvals_h, eigvecs_h, eigenvalue_floor=eig_floor_d
                    )
                )
                termination_reason = classify_dead_feasible_exit(
                    active_grad_norm,
                    objective=obj,
                    tolerance=_tol,
                    evaluated_trial=evidence,
                    predicted_decrease=predicted_decrease,
                )
                # Second order gates the score-test exit only, as in direct.py.
                converged = termination_reason == "converged_at_precision"
                stop_evidence = dead_search_evidence(
                    poi_iter + 1,
                    termination_reason,
                    objective=obj,
                    tolerance=_tol,
                    gradient=active_grad_norm,
                    predicted_decrease=predicted_decrease,
                    evaluated_trial=evidence,
                    mode_stationary=candidate_mode_stationary,
                )
                stop_evidence["candidate_objective_roundoff"] = current_roundoff
                if profile is not None:
                    profile["reml_dead_line_search"] = stop_evidence
                break

        guard_stopped = coefficient_walk_guard_stopped(pirls_result)
        guard_held = guard_held + 1 if guard_stopped else 0
        guard_stalls = (
            guard_stalls + 1 if not accepted and had_feasible_trial and guard_stopped else 0
        )
        roundoff = (
            None
            if current_roundoff is None or previous_roundoff is None
            else current_roundoff + previous_roundoff
        )
        if (
            guard_stalls >= _GUARD_STALL_ITERATIONS
            and roundoff is not None
            and obj_change <= roundoff
        ):
            termination_reason = "overflow_guard"
            stop_evidence = {
                "test": "overflow_guard",
                "iter": poi_iter + 1,
                "consecutive_iterations": guard_stalls,
                "objective": float(obj),
                "gradient_norm": float(proj_grad_norm),
                **objective_change_evidence(float(obj_change), float(roundoff)),
            }
            break
        if guard_held >= _GUARD_HELD_ITERATIONS:
            termination_reason = "overflow_guard"
            stop_evidence = {
                "test": "overflow_guard",
                "iter": poi_iter + 1,
                "guard_held_iterations": guard_held,
                "objective": float(obj),
                "gradient_norm": float(proj_grad_norm),
            }
            break

        current_lambdas = lambdas.copy()
        for name, val in zip(group_names, np.exp(np.clip(rho, log_lo, log_hi)), strict=False):
            current_lambdas[name] = box.clip(val)
        current_lambdas.update(fixed_lambdas)

        old_gms = dm.group_matrices
        _t0 = _time.perf_counter()
        dm = rebuild_design_matrix_with_lambdas(
            dm,
            groups,
            current_lambdas,
            sample_weight,
        )
        _t_rebuild_dm += _time.perf_counter() - _t0
        _t0 = _time.perf_counter()
        warm_beta = _map_beta_between_bases(
            carried.beta,
            old_gms,
            dm.group_matrices,
            groups,
        )
        _t_map_beta += _time.perf_counter() - _t0
        warm_intercept = float(carried.intercept)
        warm_centred = _map_centred_state_between_bases(
            centred_warm_start(carried),
            carried.beta,
            old_gms,
            dm.group_matrices,
            groups,
        )
        warm_deviance = float(carried.deviance)
        _t0 = _time.perf_counter()
        penalties, penalty_caches, penalty_ranks = build_penalty_context(
            dm.group_matrices,
            reml_groups,
            cache=penalty_context_cache,
            _reuse_raw_from=penalties,
        )
        _t_penalty_context += _time.perf_counter() - _t0
        shared_tensor_pairs = _shared_tensor_penalty_pairs(penalties, dm.group_matrices)
        shared_tensor_groups = _shared_tensor_group_names(penalties, dm.group_matrices)
        _t0 = _time.perf_counter()
        tensor_pair_summaries = build_tensor_pair_logdet_summaries(
            dm.group_matrices,
            penalties,
            cache=penalty_context_cache,
        )
        _t_tensor_summary += _time.perf_counter() - _t0

    if end_out is not None and converged and not all_lambdas_fixed and S_cand is not None:
        end_out["end"] = SearchEnd(
            objective=float(obj),
            curvatures=[c_centered_XtWX],
            coefficients=pirls_result.beta,
            components=penalties,
            phi=phi_hat,
            excluded=identified.excluded,
        )

    # === Final full IRLS refit at converged lambdas ===
    rho_clipped = np.clip(rho, log_lo, log_hi)
    final_lambdas = lambdas.copy()
    for name, val in zip(group_names, np.exp(rho_clipped), strict=False):
        final_lambdas[name] = box.clip(val)
    final_lambdas.update(fixed_lambdas)
    if start_out is not None:
        # A start, not a result: the caller's own engine refits and certifies.
        start_out["beta"] = _map_beta_between_bases(
            pirls_result.beta, list(candidate_group_matrices), list(input_group_matrices), groups
        )
        start_out["centred"] = _map_centred_state_between_bases(
            centred_warm_start(pirls_result),
            pirls_result.beta,
            candidate_group_matrices,
            input_group_matrices,
            groups,
        )
        start_out["intercept"] = float(pirls_result.intercept)
        start_out["residual_dfs"] = end_residual_dfs
        if profile is not None:
            profile["reml_optimizer_s"] = _time.perf_counter() - _t_reml_start
            profile["reml_n_outer_iter"] = poi_iter + 1
        disclose_solver_separation(getattr(pirls_result, "separation_message", None), separation)
        return REMLResult(
            lambdas=final_lambdas,
            pirls_result=pirls_result,
            n_reml_iter=poi_iter + 1,
            converged=converged,
            lambda_history=lambda_history,
            objective_history=objective_history,
            objective=None if termination_reason == "mean_space_boundary" else float(obj),
            curvature_source=reml_curvature,
            termination_reason=termination_reason,
            reml_penalties=penalties,
            lambda_box=box,
            bound_pressure=last_bound_pressure,
            mean_space_restorations=n_mean_space_restorations,
        )

    if stop_evidence is None and not all_lambdas_fixed:
        stop_evidence = candidate_convergence.stop_evidence(
            termination_reason,
            objective=obj,
            tolerance=_tol,
            iteration_limit=max_reml_iter,
            roundoff=(
                current_roundoff + previous_roundoff
                if current_roundoff is not None and previous_roundoff is not None
                else None
            ),
        )

    old_gms_final = dm.group_matrices
    _t0 = _time.perf_counter()
    dm = rebuild_design_matrix_with_lambdas(
        dm,
        groups,
        final_lambdas,
        sample_weight,
    )
    _t_rebuild_dm += _time.perf_counter() - _t0
    _t0 = _time.perf_counter()
    if warm_beta is None:
        warm_beta, warm_centred = pirls_result.beta, centred_warm_start(pirls_result)
    warm_centred = _map_centred_state_between_bases(
        warm_centred, warm_beta, old_gms_final, dm.group_matrices, groups
    )
    warm_beta = _map_beta_between_bases(
        warm_beta,
        old_gms_final,
        dm.group_matrices,
        groups,
    )
    _t_map_beta += _time.perf_counter() - _t0
    _t0 = _time.perf_counter()
    penalties, penalty_caches, penalty_ranks = build_penalty_context(
        dm.group_matrices,
        reml_groups,
        cache=penalty_context_cache,
        _reuse_raw_from=penalties,
    )
    _t_penalty_context += _time.perf_counter() - _t0
    shared_tensor_pairs = _shared_tensor_penalty_pairs(penalties, dm.group_matrices)
    shared_tensor_groups = _shared_tensor_group_names(penalties, dm.group_matrices)
    _t0 = _time.perf_counter()
    tensor_pair_summaries = build_tensor_pair_logdet_summaries(
        dm.group_matrices,
        penalties,
        cache=penalty_context_cache,
    )
    _t_tensor_summary += _time.perf_counter() - _t0
    S_final = (
        None
        if use_structured
        else build_penalty_matrix(
            dm.group_matrices,
            groups,
            final_lambdas,
            dm.p,
            reml_penalties=penalties,
        )
    )
    _t0 = _time.perf_counter()
    final_cache: dict | None = {} if identified and not use_structured else None
    # No rank metadata: the objective reads the REML geometry summary, and
    # ``finalize_reml_fit`` refits and publishes its own ``rank_info``, so an
    # O(n p^2) data-rank factor here would be wasted.
    final_result, final_inv, final_xtwx = fit_irls_direct(
        X=dm,
        y=y,
        weights=sample_weight,
        family=distribution,
        link=link,
        groups=groups,
        lambda2=final_lambdas,
        offset=offset_arr,
        beta_init=warm_beta,
        intercept_init=warm_intercept,
        _centred_init=warm_centred,
        max_iter=max_pirls_iter,
        tol=pirls_tol,
        return_xtwx=True,
        profile=profile,
        direct_solve=direct_solve,
        S_override=S_final,
        reml_penalties=penalties,
        debug_recorder=debug_recorder,
        debug_context={"phase": "optimizer_final", "reml_iteration": poi_iter + 1},
        trace_run=trace_run,
        trace_purpose="reml_optimizer_final",
        separation="record",
        weight_semantics=weight_semantics,
        cache_out=final_cache,
        compute_rank_info=False,
        _clip_rows=clip_rows,
    )
    final_dense = dense_hessian(final_cache)
    _t_pirls += _time.perf_counter() - _t0
    _t0 = _time.perf_counter()
    final_tensor_pair_evals = evaluate_tensor_pair_logdet_summaries(
        tensor_pair_summaries, final_lambdas
    )
    # A boundary stop has no criterion to evaluate (see the loop's restoration),
    # nor has a refit whose maximum holds rows on the mean-space boundary
    # (``reml_finalize`` publishes no objective for one either).
    boundary_stop = termination_reason == "mean_space_boundary" or (
        final_result.termination_reason == "mean_space_boundary"
        and pair.mean_space_violation is not None
    )
    final_obj = (
        None
        if boundary_stop
        else reml_laml_objective(
            dm,
            distribution,
            link,
            groups,
            y,
            final_result,
            final_lambdas,
            sample_weight,
            offset_arr,
            XtWX=final_xtwx,
            penalty_caches=penalty_caches,
            log_det_H=identified.log_det(final_inv, final_result.log_det_H, final_dense),
            hessian_rank=(
                identified.rank(final_result.reml_hessian_rank, final_inv, final_dense)
                if identified
                else None
            ),
            S_override=S_final,
            reml_penalties=penalties,
            tensor_pair_evaluations=final_tensor_pair_evals,
            scale_profile=scale_profile,
            weight_semantics=weight_semantics,
        )
    )
    _t_objective += _time.perf_counter() - _t0
    # Publish the final refit; the POI loop's working-model surrogates must
    # not leak out.
    best_obj = final_obj
    best_lambdas = final_lambdas.copy()
    best_pirls = final_result
    if not boundary_stop:
        lambda_history.append(final_lambdas.copy())
        objective_history.append(
            float(final_obj.value if isinstance(final_obj, REMLObjectiveEvaluation) else final_obj)
        )

    if profile is not None:
        if _bootstrap_component_stats:
            profile["reml_bootstrap_summary"] = {
                "boot_phi": float(boot_phi),
                "boot_inv_phi": float(boot_inv_phi),
                "boot_deviance": float(boot_result.deviance),
                "boot_penalty_quad": float(pq_boot),
                "boot_penalty_rank_total": float(boot_penalty_rank_total),
                "n_components": len(_bootstrap_component_stats),
                "lam_fp_min": float(
                    min(row["lam_fp_clipped"] for row in _bootstrap_component_stats)
                ),
                "lam_fp_max": float(
                    max(row["lam_fp_clipped"] for row in _bootstrap_component_stats)
                ),
                "n_components_at_lower_bound": int(
                    sum(
                        row["lam_fp_clipped"] <= box.floor * (1.0 + 1e-7)
                        for row in _bootstrap_component_stats
                    )
                ),
            }
            profile["reml_bootstrap_components"] = _bootstrap_component_stats
        profile["reml_optimizer_s"] = _time.perf_counter() - _t_reml_start
        profile["reml_pirls_s"] = _t_pirls
        profile["reml_objective_s"] = _t_objective
        profile["reml_gradient_s"] = 0.0
        profile["reml_w_correction_s"] = 0.0
        profile["reml_hessian_newton_s"] = _t_newton
        profile["reml_linesearch_s"] = _t_linesearch
        profile["reml_linesearch_solve_s"] = _t_linesearch_solve
        profile["reml_structured_cache_solve_s"] = _t_structured_cache_solve
        profile["reml_n_structured_cache_solves"] = _n_structured_cache_solves
        profile["reml_block_structured_cache_solve_s"] = _t_block_structured_cache_solve
        profile["reml_n_block_structured_cache_solves"] = _n_block_structured_cache_solves
        # Lambda-only Schur re-solves read cached O(q² + Kq) moments, never
        # row-scale design data.
        profile["reml_structured_cache_data_passes"] = 0
        profile["reml_block_structured_cache_data_passes"] = 0
        profile["reml_linesearch_full_obj_s"] = _t_linesearch_full_obj
        profile["reml_rebuild_dm_s"] = _t_rebuild_dm
        profile["reml_map_beta_s"] = _t_map_beta
        profile["reml_penalty_context_s"] = _t_penalty_context
        profile["reml_tensor_summary_s"] = _t_tensor_summary
        profile["reml_fp_update_s"] = 0.0
        profile["reml_n_linesearch_fits"] = _n_linesearch_evals
        profile["reml_n_linesearch_full_evals"] = _n_linesearch_full_evals
        profile["reml_n_dead_line_searches"] = _n_dead_line_searches
        profile["reml_n_refused_structured_trials"] = _n_refused_structured_trials
        profile["reml_n_domain_refused_trials"] = _n_domain_refused_trials
        profile["reml_n_refused_trial_full_fits"] = _n_refused_trial_full_fits
        profile["reml_n_concave_stop_refusals"] = _n_concave_stop_refusals
        profile["reml_n_formation_limited_trials"] = _cached_solve_disclosure.get(
            "formation_limited", 0
        )
        profile["reml_n_outer_iter"] = poi_iter + 1
        profile["reml_n_analytical_iters"] = _n_newton_steps
        profile["reml_laplace_exclusion_unsupported"] = int(identified.unsupported)
        if _outer_step_stats:
            profile["reml_outer_step_stats"] = _outer_step_stats

    disclose_solver_separation(getattr(best_pirls, "separation_message", None), separation)
    return REMLResult(
        lambdas=best_lambdas,
        pirls_result=best_pirls,
        n_reml_iter=poi_iter + 1,
        converged=converged,
        lambda_history=lambda_history,
        objective_history=objective_history,
        objective=None if best_obj is None else float(best_obj),
        curvature_source=reml_curvature,
        termination_reason=termination_reason,
        tweedie_scale_data=tweedie_rows(scale_profile),
        reml_penalties=penalties,
        lambda_box=box,
        bound_pressure=last_bound_pressure,
        stop_evidence=stop_evidence,
        mean_space_restorations=n_mean_space_restorations,
    )
