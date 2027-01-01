"""Post-fit shape repair operations for SuperGLM."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import scipy.linalg  # noqa: F401  (scipy.special enters it; tests/test_import_compat.py)
from numpy.typing import NDArray
from scipy.special import logsumexp

from superglm._family_link import pair_of
from superglm._frame import as_eager_frame
from superglm._utils import weighted_row_sum
from superglm._warn import warn_caller
from superglm.distributions import (
    Poisson,
    scale_is_known,
)
from superglm.features._spline_build import counted_rows
from superglm.features.constraint import rules_of
from superglm.features.hand_drawn import carrying, drawn_on, drawn_part, follows
from superglm.features.missing import curve_alone, numbers_of, record_claims
from superglm.group_matrix import DesignMatrix, GroupMatrix
from superglm.links import IdentityLink, _is_shifted_log_link
from superglm.model import fit_method
from superglm.model.fit_state import (
    FittedStateRevision,
    canonical_intercept_shift,
    given_weights,
    move_public_intercept,
    publish_revised_coefficients,
)
from superglm.model.runtime_canonicalize import recorded_centring_weight
from superglm.solvers.dispersion import (
    CASE_WEIGHTS,
    model_weight_semantics,
    training_divisor,
)
from superglm.solvers.working_rows import fisher_working_weights
from superglm.types import PenaltyComponent


def _grid_weights(spec, x_col, sample_weight, n_grid: int):
    hist_counts, bin_edges = np.histogram(x_col, bins=n_grid, weights=sample_weight)
    x_grid = np.linspace(spec._lo, spec._hi, n_grid)
    grid_weights = np.interp(
        x_grid,
        0.5 * (bin_edges[:-1] + bin_edges[1:]),
        hist_counts.astype(np.float64) + 1.0,
    )
    return np.maximum(grid_weights, 1e-6)


# The metric a post-fit repair projects in. A repair keeps the fit's smoothing
# parameters, so the standard estimate is the constrained penalized fit at them,
# and its first Newton step from the unconstrained fit is the projection of the
# fitted coefficients onto the shape cone in X'WX + S_lambda: the penalized
# Hessian (Wood 2026, Statistical Modelling 26(4), section 4.1; Mammen, Marron,
# Turlach & Wand 2001, Statistical Science 16(3), Proposition 2 and section 5.1,
# where the penalty in the norm is what keeps the projection smooth). It is the
# second-order model of the penalized objective the publication rule judges, with
# the other terms held and the intercept profiled, as the rule holds and profiles
# them, so the zero term, a feasible point, can never beat the projection there.
# The grid's L2 metric omits S_lambda and sees the wiggly fitted-basis directions
# of a sparse region only weakly, and its projection travels far along them.
def _term_indices(groups) -> NDArray:
    return np.concatenate([np.arange(g.start, g.end) for g in groups])


def _term_penalty_block(terms, indices: NDArray, width: int) -> NDArray:
    """``S_lambda`` on the term's coefficients, as ``_smooth_penalty_value`` reads it."""
    if isinstance(terms, _CompactPenaltyTerms):
        from superglm.reml.penalty_algebra import total_penalty_matvec

        # A component off the term's coefficients adds exact zeros to the entries read.
        own = [
            component
            for component in terms.penalties
            if np.any((indices >= component.group_sl.start) & (indices < component.group_sl.stop))
        ]
        block = np.zeros((indices.size, indices.size))
        for column, index in enumerate(indices):
            unit = np.zeros(width)
            unit[index] = 1.0
            product = total_penalty_matvec(unit, terms.lambdas, own, list(terms.group_matrices))
            block[:, column] = product[indices]
        return 0.5 * (block + block.T)
    from superglm.reml.penalty_algebra import ssp_penalty_matrix

    block = np.zeros((indices.size, indices.size))
    for group_slice, lam, omega, raw_projection in terms:
        where = np.flatnonzero((indices >= group_slice.start) & (indices < group_slice.stop))
        if where.size == 0:
            continue
        if omega is None:
            omega_arr = raw_projection.T @ raw_projection
        elif raw_projection is not None:
            # Formed as the fit forms it (``build_penalty_matrix``): the Gram of a
            # transported root keeps the penalty's null space, where the congruence
            # ``R' Omega R`` leaves rounding that a large lambda makes curvature.
            omega_arr = ssp_penalty_matrix(raw_projection, omega)
        else:
            omega_arr = np.asarray(omega, dtype=np.float64)
        local = indices[where] - group_slice.start
        block[np.ix_(where, where)] += lam * omega_arr[np.ix_(local, local)]
    return block


def _kept_data_gram(model, indices: NDArray, W: NDArray) -> NDArray | None:
    """The term's block of the centred data Gram the fit kept at ``W``, or ``None``.

    A fit records the Gram it decided its rank from, ``X'WX`` centred at the weighted
    column means, with a fingerprint of its weights (``RankInfo.data_gram``). It is read
    in place, so the fit's first inference still takes it.
    """
    from superglm.solvers.rank import weights_fingerprint

    record = getattr(getattr(model, "_solver_result", None), "rank_info", None)
    if record is None or record.data_gram is None:
        return None
    if record.data_gram_weights != weights_fingerprint(W):
        return None
    gram = record.data_gram
    selected = np.asarray(record.selected_columns)
    position = np.minimum(np.searchsorted(selected, indices), max(selected.size - 1, 0))
    if selected.size == 0 or not np.array_equal(selected[position], indices):
        return None
    block = np.asarray(gram, dtype=np.float64)[np.ix_(position, position)]
    return 0.5 * (block + block.T)


def _term_group_matrices(model, groups) -> list:
    by_key = {
        (g.name, g.start, g.end): gm
        for gm, g in zip(model._dm.group_matrices, model._groups, strict=True)
    }
    return [by_key[(g.name, g.start, g.end)] for g in groups]


def _term_rmatvec(model, groups, rows: NDArray) -> NDArray:
    """``X_j' rows`` over the term's fitted columns."""
    return np.concatenate(
        [
            np.asarray(gm.rmatvec(rows), dtype=np.float64)
            for gm in _term_group_matrices(model, groups)
        ]
    )


def _term_data_hessian(model, groups, W: NDArray) -> NDArray:
    """``X_j' W X_j`` over the fitted rows at the fit's working weights ``W``, intercept profiled.

    Without the fit's kept Gram, it is formed as inference forms it: from the columns
    centred at their weighted means (``build_centered_system``). The Schur complement
    ``X'WX - (X'W1)(1'WX) / 1'W`` cancels catastrophically where a term's curvature is
    small beside its raw moments, as the textbook variance formula does (Chan, Golub &
    LeVeque 1983).
    """
    kept = _kept_data_gram(model, _term_indices(groups), W)
    if kept is not None:
        return kept
    from superglm.model.state_ops import _rank_centered_data_gram

    design = DesignMatrix(
        _term_group_matrices(model, groups), n=model._dm.n, p=sum(g.size for g in groups)
    )
    gram = _rank_centered_data_gram(design, np.asarray(W, dtype=np.float64))
    return 0.5 * (gram + gram.T)


def _term_penalized_hessian(model, groups, smooth_penalty_terms, working_weights) -> NDArray:
    """``X'WX + S_lambda`` on one term's coefficients: the metric its repair projects in.

    ``working_weights`` are the unconstrained fit's, which every term of one call
    projects from.
    """
    indices = _term_indices(groups)
    penalty = _term_penalty_block(smooth_penalty_terms, indices, model.result.beta.size)
    return _term_data_hessian(model, groups, working_weights) + penalty


def _repairer(kind: str):
    from superglm.constraints import CurvatureRepairer, MonotoneRepairer

    if kind in {"increasing", "decreasing"}:
        return MonotoneRepairer(direction=kind)
    if kind in {"convex", "concave"}:
        return CurvatureRepairer(kind=kind)
    raise ValueError(f"Unsupported postfit shape kind: {kind!r}")


def _invalidate_repair_caches(model) -> None:
    for attr in ("_coef_covariance", "_fit_active_info", "_fit_inference_info", "_group_edf"):
        try:
            delattr(model, attr)
        except AttributeError:
            pass
    model._fit_metrics_cache = None
    model._fit_metrics_cache_signature = None
    model._summary_cache = None
    model._fit_mu = None
    model._fit_null_mu = None
    model._fit_stats = None


def _replace_result_beta(model, beta) -> None:
    """Update public, solver, and aliased REML results in private revision state."""
    updated: set[int] = set()
    for result_name in ("_result", "_solver_result"):
        result = getattr(model, result_name, None)
        if result is None or id(result) in updated:
            continue
        result.beta = np.asarray(beta, dtype=np.float64).copy()
        updated.add(id(result))


def _term_publishes_a_centred_contribution(model, groups) -> bool:
    """Whether the published basis for this term asserts a zero-mean contribution.

    Runtime canonicalization records ``column_means`` for every term it
    registered and folds ``means @ beta`` into the public intercept, so a
    registered term's contribution has mean zero and a repair cannot move it;
    an unregistered term (such as an ``OrderedCategorical`` wrapper, which does
    not expose ``_basis_matrix``) asserts no zero-mean invariant here, so its
    ``select=True`` columns do not refuse a repair. The other guards
    (certificate feasibility and objective against the zero-term fallback) run
    on every term regardless.
    """
    runtime_state = getattr(model, "_runtime_canonical_state", None)
    if not isinstance(runtime_state, dict):
        return False
    registered = {
        tuple(group_state["solver_slice"])
        for term_state in runtime_state.get("terms", {}).values()
        if term_state.get("applied_to_public_model", False)
        for group_state in term_state.get("groups", [])
    }
    return any((group.start, group.end) in registered for group in groups)


@dataclass(frozen=True)
class _CompactPenaltyTerms:
    """Owned compact penalty geometry for one fitted REML result."""

    lambdas: float | dict[str, float]
    penalties: tuple[PenaltyComponent, ...]
    group_matrices: tuple[GroupMatrix, ...]


_LegacyPenaltyTerms = tuple[tuple[slice, float, object, object], ...]


def _build_smooth_penalty_terms(
    model, *, weight_exponent=0
) -> _CompactPenaltyTerms | _LegacyPenaltyTerms:
    """Prepare block/component quadratic terms without allocating a global ``p x p`` S."""
    from superglm._weight_units import scale_penalties
    from superglm.group_matrix import (
        DiscretizedSplineCategoricalGroupMatrix,
        DiscretizedSSPGroupMatrix,
        SparseSSPGroupMatrix,
        SplineCategoricalGroupMatrix,
        penalty_coordinate_map,
    )
    from superglm.model.fit_state import fitted_lambda2
    from superglm.reml.penalty_algebra import resolve_component_lambda, resolve_group_lambda

    lambda2 = scale_penalties(fitted_lambda2(model), weight_exponent)
    group_matrices = model._dm.group_matrices
    groups = model._groups
    reml_penalties = getattr(model, "_reml_penalties", None)
    if reml_penalties is not None:
        return _CompactPenaltyTerms(
            lambdas=lambda2,
            penalties=tuple(reml_penalties),
            group_matrices=tuple(group_matrices),
        )

    terms: list[tuple[slice, float, object, object]] = []
    penalty_matrix_types = (
        SparseSSPGroupMatrix,
        SplineCategoricalGroupMatrix,
        DiscretizedSplineCategoricalGroupMatrix,
        DiscretizedSSPGroupMatrix,
    )

    def smooth_term(gm, group, weight, omega, suffix):
        coordinate_map = penalty_coordinate_map(gm)
        root = (getattr(gm, "term_roots", None) or {}).get(suffix)
        if root is None:
            return group.sl, weight, omega, coordinate_map
        # ||R C beta||² reads the same root as the fit. The identity between
        # these rows and themselves needs no stored matrix.
        return group.sl, weight, None, root @ coordinate_map

    for gm, group in zip(group_matrices, groups, strict=True):
        if not group.penalized:
            continue
        if isinstance(gm, penalty_matrix_types):
            omega_components = getattr(gm, "omega_components", None)
            if omega_components is not None:
                for suffix, omega_j in omega_components:
                    lam_j = float(resolve_component_lambda(lambda2, group.name, suffix))
                    if lam_j == 0.0:
                        continue
                    terms.append(smooth_term(gm, group, lam_j, omega_j, suffix))
                continue
            lam = resolve_group_lambda(lambda2, group.name)
            lam_float = float(lam)
            if lam_float == 0.0:
                continue
            omega = gm.omega
            if omega is not None:
                terms.append(smooth_term(gm, group, lam_float, omega, ""))
            continue
        lam = resolve_group_lambda(lambda2, group.name)
        lam_float = float(lam)
        if lam_float == 0.0:
            continue
        if group.scop_reparameterization is not None:
            terms.append(
                (
                    group.sl,
                    lam_float,
                    group.scop_reparameterization.penalty_matrix(),
                    None,
                )
            )
    return tuple(terms)


def _smooth_penalty_value(
    beta,
    terms: _CompactPenaltyTerms | _LegacyPenaltyTerms,
) -> float:
    """Evaluate exact ``beta' S beta`` from compact block/component terms."""
    beta_arr = np.asarray(beta, dtype=np.float64)
    if isinstance(terms, _CompactPenaltyTerms):
        from superglm.reml.penalty_algebra import total_penalty_quadratic

        return float(
            total_penalty_quadratic(
                beta_arr,
                terms.lambdas,
                list(terms.penalties),
                list(terms.group_matrices),
            )
        )
    value = 0.0
    for group_slice, lam, omega, raw_projection in terms:
        group_beta = beta_arr[group_slice]
        penalty_beta = (
            group_beta
            if raw_projection is None
            else np.asarray(raw_projection @ group_beta, dtype=np.float64)
        )
        action = (
            penalty_beta if omega is None else np.asarray(omega, dtype=np.float64) @ penalty_beta
        )
        value += lam * float(penalty_beta @ action)
    return float(value)


def _residual_rounding(y, mu, eta, dmu_deta) -> np.ndarray:
    """Higham's ``gamma_n`` times the terms a residual ``y - mu`` is formed from.

    The response, the mean and the rounded predictor (through ``dmu/deta``) each
    carry rounding that the residual keeps however well they cancel.
    """
    from superglm._roundoff import gamma
    from superglm.constraints import _ROW_STEPS

    return float(gamma(_ROW_STEPS)) * (np.abs(y) + np.abs(mu) + np.abs(dmu_deta * eta))


def _deviance_rounding(model, eta, *, y, weights) -> float:
    """The rounding a weighted deviance keeps from its residuals.

    Each unit deviance is evaluated without cancellation given its mean, and its
    derivative in the mean is ``-2 (y - mu) / V(mu)``.  It keeps each residual's
    rounding times that, which near a perfect fit is proportional to the
    residual, not to its square as the deviance is.
    """
    from superglm._family_link import working_mean
    from superglm.distributions import _VARIANCE_FLOOR
    from superglm.links import stabilize_eta

    carried = np.asarray(weights) != 0.0
    response, mass = np.asarray(y)[carried], np.asarray(weights)[carried]
    eta_safe = stabilize_eta(np.asarray(eta, dtype=np.float64)[carried], model._link)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mu = working_mean(model._distribution, model._link, eta_safe)
        variance = np.maximum(
            np.asarray(model._distribution.variance(mu), dtype=np.float64),
            _VARIANCE_FLOOR,
        )
        dmu_deta = np.asarray(model._link.deriv_inverse(eta_safe), dtype=np.float64)
        rows = np.abs(mass * (response - mu) / variance) * _residual_rounding(
            response, mu, eta_safe, dmu_deta
        )
    return 2.0 * float(np.sum(rows, dtype=np.float64))


class _InterceptState(NamedTuple):
    """The deviance and score at one intercept shift, and the rounding the deviance keeps there."""

    deviance: float
    mean_rounding: float
    deviance_rounding: float
    score: float
    score_scale: float
    score_rounding: float
    information: float
    #: The rows a clamp holds there, where a rerun reads them (``_searched_intercept``).
    clamped: NDArray | None = None
    #: Half the scored deviance's second derivative in the shift, where it is formed: near a
    #: stationary shift of a pairing whose deviance is not convex (``_searched_intercept``).
    curvature: float = np.nan
    #: Whether the scored deviance's own slope, flat on the rows a clamp holds, is stationary
    #: there to the looser test, where the first run keeps those rows' scores.
    scored: bool = True


def _profile_repaired_intercept(
    model,
    eta,
    *,
    y,
    weights,
) -> tuple[np.ndarray, float, float, float | None]:
    """Minimize deviance over the unpenalized intercept for fixed coefficients.

    Returns the profiled predictor, its shift, the deviance's rounding there
    (``_deviance_rounding``) and the weighted deviance there, which the search holds
    (``None`` for the closed form), as ``_shape_candidate_objective`` forms it. A profile
    holding a binomial row against its outcome takes the likelihood's intercept; a logit
    profile also reads any positive-weight held row's deviance from the likelihood
    (``_searched_intercept``, ``clip_rows``). A repair call reads a profile it has formed
    from its memo (``constraints.reuse_repair_evidence``): the zero-term fallback's in a
    second publication check, a continued repair's start.
    """
    from superglm.constraints import _fingerprint, _reused

    eta_base = np.asarray(eta, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    weights_arr = np.asarray(weights, dtype=np.float64)

    def compute() -> tuple[float, float, float | None]:
        _, shift, rounding, deviance = _searched_intercept(
            model, eta_base, y=y_arr, weights=weights_arr
        )
        return shift, rounding, deviance

    # The memo holds the shift, not a predictor of the rows: ``eta_base + shift`` is the
    # profiled predictor the search returns, formed by the same operation.
    key = ("intercept", _fingerprint(eta_base, y_arr, weights_arr))
    shift, rounding, deviance = _reused(model, key, compute)
    return eta_base + shift, shift, rounding, deviance


def _searched_intercept(
    model, eta_base: NDArray, *, y: NDArray, weights: NDArray
) -> tuple[np.ndarray, float, float, float | None]:
    from superglm._roundoff import gamma
    from superglm.constraints import _ROW_STEPS, shape_sum_tolerance
    from superglm.distributions import _VARIANCE_FLOOR
    from superglm.links import stabilize_eta

    y_arr, weights_arr = y, weights
    pair = pair_of(model._distribution, model._link)
    row_gamma = float(gamma(_ROW_STEPS))
    if eta_base.shape != y_arr.shape or weights_arr.shape != y_arr.shape:
        raise RuntimeError(
            "Unsafe shape repair rejected before publication: incoherent intercept geometry"
        )
    sum_weights = float(np.sum(weights_arr, dtype=np.float64))
    if not np.isfinite(sum_weights) or sum_weights <= 0.0:
        raise RuntimeError(
            "Unsafe shape repair rejected before publication: invalid scoring weights"
        )

    # Gaussian/identity has an exact conditional solution.  Keeping this
    # algebraic also preserves frequency-weight/physical-row replication to
    # floating-point precision when a repair leaves only a constant fit.
    if pair.linear_model:
        weighted_residuals = weights_arr * (y_arr - eta_base)
        residual_sum = float(np.sum(weighted_residuals, dtype=np.float64))
        roundoff = (
            64.0
            * np.finfo(np.float64).eps
            * float(np.sum(np.abs(weighted_residuals), dtype=np.float64))
        )
        shift = 0.0 if abs(residual_sum) <= roundoff else residual_sum / sum_weights
        profiled_eta = eta_base + shift
        if not np.isfinite(shift) or not np.all(np.isfinite(profiled_eta)):
            raise RuntimeError(
                "Unsafe shape repair rejected before publication: invalid profiled intercept"
            )
        return (
            profiled_eta,
            shift,
            _deviance_rounding(model, profiled_eta, y=y_arr, weights=weights_arr),
            None,
        )

    carried = weights_arr != 0.0
    # The rows the link's clamp (``stabilize_eta``) or the family's (``clip_mu``) holds at
    # the fitted shift, read by its evaluation. To the first run, a trial that clamps any
    # other row is outside the search's domain: there the clamp flattens the deviance, which
    # no longer has the score's slope. The rerun (``clamps``) searches the deviance the rule
    # scores, clamps and all: a clamped row's slope is that deviance's, zero, and a trial may
    # enter a clamp where the row's own deviance still falls (a separated binomial row, whose
    # cap only understates the fall), but not where it rises: there the cap would hold the
    # row at its worst, and a minimum past it is the cap's. (Its unclamped slope instead,
    # beside a floored variance, is vast and meaningless.)
    held: NDArray | None = None
    # Whether a search's root is compared with its start (below): not where every row's
    # deviance is convex in its predictor and no row is held.
    checked = not pair.deviance_convex_in_eta
    # Where the deviance is not convex, a stationary shift can be a maximum, at which the
    # Fisher information is still positive: a search's stationary shift is then a minimum only
    # where the deviance's own curvature there is positive (``_deviance_curvature``).
    nonconvex = checked
    # Only a Poisson/identity profile that both ordinary searches fail retries
    # with its observed curvature. In particular a zero-count row contributes
    # no curvature, although its Fisher information diverges beside mean zero.
    observed_poisson = False

    def evaluate(
        shift: float, compared: bool, clamps: bool = False, origin=None
    ) -> _InterceptState | None:
        """The state at ``shift``, or ``None`` outside the run's domain. ``origin``, the shift
        a rerun steps from and the rows clamped there, decides which clamps it may enter."""
        nonlocal held
        trial_eta = eta_base + shift
        eta_safe = stabilize_eta(trial_eta, model._link)
        # Each row vector is dropped once the clamp test has read it: at book size each
        # is megabytes, beside the evaluation's own.
        clamped = eta_safe != trial_eta
        del trial_eta
        from superglm._family_link import clip_working_mu

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            unclipped = model._link.inverse(eta_safe)
            mu = clip_working_mu(unclipped, model._distribution, model._link)
            clamped |= mu != unclipped
            del unclipped
            clamped &= carried
            if held is None:
                held = clamped
            elif not clamps and np.any(clamped & ~held):
                return None
            variance = np.maximum(
                np.asarray(model._distribution.variance(mu), dtype=np.float64),
                _VARIANCE_FLOOR,
            )
            dmu_deta = np.asarray(model._link.deriv_inverse(eta_safe), dtype=np.float64)
            score_rows = weights_arr * (y_arr - mu) * dmu_deta / variance
            residual_rounding = _residual_rounding(y_arr, mu, eta_safe, dmu_deta)
            score_rounding = np.abs(weights_arr * dmu_deta / variance) * residual_rounding
            # ``_deviance_rounding`` from this pass's rows, over the carried rows. A row a clamp
            # holds has its mean at the clamp's own constant, which keeps nothing from the
            # predictor's rounding: its unit deviance's rounding is the sum's alone. (Its slope
            # in the mean, beside a floor of 1e-50, would make the bound 1e40 and every
            # comparison a tie.)
            deviance_rows = np.where(clamped, 0.0, np.abs(weights_arr * (y_arr - mu) / variance))[
                carried
            ]
            deviance_rounding = 2.0 * float(
                np.sum(deviance_rows * residual_rounding[carried], dtype=np.float64)
            )
            information_rows = fisher_working_weights(
                distribution=model._distribution,
                link=model._link,
                mu=mu,
                eta=eta_safe,
                sample_weight=weights_arr,
                dmu_deta=dmu_deta,
                variance=variance,
            )
            if observed_poisson:
                information_rows *= y_arr / mu
            if clamps and origin is not None:
                # A row's score is minus half its deviance's slope, so a step enters the
                # row's clamp rising where the two have opposite signs.
                entering = clamped & ~origin[1]
                if np.any(entering & (score_rows * (shift - origin[0]) < 0.0)):
                    return None
            if clamps:
                score_rows[clamped] = 0.0
                score_rounding[clamped] = 0.0
                information_rows = np.where(clamped, 0.0, information_rows)
            score = float(np.sum(score_rows, dtype=np.float64))
            information = float(np.sum(information_rows, dtype=np.float64))
            score_scale = float(np.sum(np.abs(score_rows), dtype=np.float64))
            score_rounding_sum = float(np.sum(score_rounding, dtype=np.float64))
            curvature, scored = np.nan, True
            if abs(score) <= 1e-9 * score_scale + score_rounding_sum:
                if nonconvex:
                    curvature = _deviance_curvature(
                        model, y_arr, mu, eta_safe, dmu_deta, variance, weights_arr, clamped
                    )
                if not clamps and np.any(clamped):
                    free = ~clamped
                    scored = abs(float(np.sum(score_rows[free], dtype=np.float64))) <= 1e-9 * float(
                        np.sum(np.abs(score_rows[free]), dtype=np.float64)
                    ) + float(np.sum(score_rounding[free], dtype=np.float64))
            # The deviance only where it is read: every trial a bracket is kept by, a start
            # compared, and the stationary shift a search returns, which publication reads.
            # Where compared, with what it keeps from the mean alone: each unit deviance is
            # evaluated without cancellation given the mean (``_deviance_rounding``), so the
            # residual's cancellation does not enter it, while beside a pole it would be vast.
            # One that is not finite is publication's to refuse.
            deviance = mean_rounding = np.nan
            if compared or abs(score) <= 1e-11 * score_scale + score_rounding_sum:
                deviance = weighted_row_sum(
                    weights_arr, model._distribution.deviance_unit, y_arr, mu
                )
                if compared or checked:
                    mean_terms = (np.abs(mu) + np.abs(dmu_deta * eta_safe))[carried]
                    mean_rounding = (
                        2.0
                        * row_gamma
                        * float(np.sum(deviance_rows * mean_terms, dtype=np.float64))
                    )
        # Where a clamp holds every row the rerun's deviance is flat: no information.
        if not (
            np.isfinite(score)
            and np.isfinite(information)
            and (information > 0.0 or (clamps and information == 0.0))
        ):
            raise RuntimeError(
                "Unsafe shape repair rejected before publication: invalid profiled intercept"
            )
        return _InterceptState(
            deviance=deviance,
            mean_rounding=mean_rounding,
            deviance_rounding=deviance_rounding,
            score=score,
            score_scale=score_scale,
            score_rounding=score_rounding_sum,
            information=information,
            clamped=clamped if clamps else None,
            curvature=curvature,
            scored=scored,
        )

    # The shifts at which a run stopped on a stationary point that is not a minimum.
    maxima: list[float] = []

    def stationary(state: _InterceptState, relative: float, shift: float) -> bool:
        # Relative to the scores' own size, and never tighter than the rounding
        # their residuals carry; a minimum, where the deviance is not convex.
        if not abs(state.score) <= relative * state.score_scale + state.score_rounding:
            return False
        if nonconvex and state.information > 0.0 and not state.curvature > 0.0:
            maxima.append(shift)
            return False
        return True

    start = evaluate(0.0, checked)
    assert start is not None and held is not None  # the first evaluation holds its rows
    if not checked and held.any():
        # A held row's deviance is flat in the shift until it leaves the clamp, so the
        # profile can bend there: its root is compared with the start after all.
        checked = True
        start = evaluate(0.0, True)
        assert start is not None
    # The shifts the link's clamp leaves the rows it does not hold (none held: unbounded).
    free = carried & ~held
    eta_floor, eta_ceiling = stabilize_eta(np.array([-np.inf, np.inf]), model._link)
    lower = float(eta_floor - np.min(eta_base, where=free, initial=np.inf))
    upper = float(eta_ceiling - np.max(eta_base, where=free, initial=-np.inf))
    plateau_low = float(eta_floor - np.max(eta_base, where=carried, initial=-np.inf))
    plateau_high = float(eta_ceiling - np.min(eta_base, where=carried, initial=np.inf))
    del free

    def higher(state: _InterceptState, than: _InterceptState) -> bool:
        # Beyond the two deviances' rounding: of each sum (Higham, section 3.1) and what each
        # keeps from its mean. One not formed is no lower.
        return not state.deviance <= than.deviance + (
            shape_sum_tolerance(max(state.deviance, than.deviance), len(y_arr))
            + state.mean_rounding
            + than.mean_rounding
        )

    def search(rerun: bool) -> tuple[float, _InterceptState] | None:
        """The stationary shift a run reaches, or ``None``."""
        shift, state = 0.0, (evaluate(0.0, True, True) if rerun else start)
        assert state is not None
        # Beyond these the link's clamp holds every row, and the deviance is flat.
        low, high = (plateau_low, plateau_high) if rerun else (lower, upper)
        below, above = -np.inf, np.inf
        last = before_last = np.inf
        for _ in range(_INTERCEPT_STEPS):
            if state.information > 0.0 and stationary(state, 1e-11, shift):
                return shift, state
            if maxima and maxima[-1] == shift:
                return None  # a maximum, where the Fisher step is null
            if state.score > 0.0:
                below = shift
            else:
                above = shift
            step = state.score / state.information if state.information > 0.0 else np.nan
            proposal = shift + step
            if not (below < proposal < above) or abs(2.0 * step) > abs(before_last):
                if np.isfinite(below) and np.isfinite(above):
                    proposal = below + 0.5 * (above - below)
            proposal = min(max(proposal, low), high)
            if not np.isfinite(proposal) or proposal == shift:
                break
            trial = evaluate(proposal, rerun, rerun, (shift, state.clamped) if rerun else None)
            if trial is None or (rerun and (trial.information == 0.0 or higher(trial, state))):
                # Past a clamp, flat or higher: a minimum lies short of this trial.
                below, above = (below, proposal) if proposal > shift else (proposal, above)
                continue
            before_last, last = last, proposal - shift
            shift, state = proposal, trial
        if not (state.information > 0.0 and stationary(state, 1e-9, shift)):
            return None
        if np.isnan(state.deviance):
            state = evaluate(shift, True)  # stationary only to the looser test
            assert state is not None  # a shift the search has held
        return shift, state

    # The score is minus half the deviance's slope in the shift, so a minimum lies above a
    # shift whose score is positive and below one whose score is negative. The search is
    # Newton's method kept inside the bracket those signs give, bisecting where Newton would
    # leave it or does not halve its step every two steps (Press et al., Numerical Recipes,
    # 3rd ed., 2007, section 9.4, rtsafe), with Fisher scoring's step. A side the bracket
    # leaves open is bounded by the link's clamp, and a trial past either clamp bounds it.
    # Where the deviance is not convex in the shift (a square-root link's branches meet at a
    # pole), a root of the score can lie higher than the start; where it is, and no row is
    # held, no row is clamped between them, so the root is the minimum. Where the root lies
    # higher than the start, or is not reached (a minimum past a row's clamp), the search runs
    # again on the deviance the rule scores, clamped rows and all, keeping the bracket by
    # deviances as Brent's search with derivatives keeps it (Press et al., Numerical Recipes
    # in Fortran 77, 2nd ed., 1992, section 10.3, dbrent): the shift held is the lowest found
    # and a trial no lower ends its side, so the bracket holds a minimum no higher than the
    # start.
    found = search(rerun=False)
    if (
        found is None
        or not found[1].scored
        or (
            checked
            and np.isfinite(start.deviance)
            and np.isfinite(found[1].deviance)
            and higher(found[1], start)
        )
    ):
        # The first run's root is a held row's balance, not the scored deviance's minimum,
        # where that row's kept score is not small beside the others (under the identity link
        # a clamped mean's is (y - mu) / mu): the rerun reads the deviance scored.
        found = search(rerun=True)
    if found is None and maxima:
        # A run stopped on a maximum, where the Fisher step is null and neither run can leave:
        # the derivative-free search decides, as SuperLSS's does.
        found = _derivative_free_intercept(eta_base[carried], evaluate)
    if found is None and type(model._distribution) is Poisson and type(model._link) is IdentityLink:
        found = _poisson_identity_boundary(eta_base, y_arr, weights_arr, evaluate)
        if found is None:
            # Between zero-row corners the score is smooth and decreasing, with
            # curvature sum(w*y/mu**2). Reuse the safeguarded Newton search with
            # that curvature: Fisher steps can stall just short of this root.
            observed_poisson = True
            found = search(rerun=True)
    if found is None:
        from superglm.constraints import _InterceptSearchError

        raise _InterceptSearchError(
            "Unsafe shape repair rejected before publication: conditional intercept "
            "optimization did not converge"
        )
    shift, state = found
    # The fit's own rule (``clip_rows``): a profile holding a row against its outcome stopped where
    # the clip put it, because the clipped rows drop that row's score. Its intercept is then
    # searched again on the likelihood's rows, the one root of a concave problem with the curve as
    # its offset (``likelihood_intercept``). Any other profile, or one with no finite root, keeps
    # the searched shift; the deviance reads ``rescored_held_rows`` from the likelihood either way.
    from superglm.solvers.clip_rows import likelihood_intercept, rescored_held_rows, tail_rows

    family, link = model._distribution, model._link
    profiled = eta_base + shift
    tail = rescored_held_rows(family, link, y_arr, weights_arr, profiled)
    if tail is not None and tail.against(weights_arr):
        root = likelihood_intercept(family, link, y_arr, weights_arr, eta_base, start=shift)
        if root is not None:
            shift, state = root, evaluate(root, True, True)
            assert state is not None  # a rerun's evaluation enters any clamp
            profiled = eta_base + shift
            tail = rescored_held_rows(family, link, y_arr, weights_arr, profiled)
    deviance, rounding = state.deviance, state.deviance_rounding
    if tail is not None:
        deviance += tail.deviance_gap(weights_arr)
        # A row read from the likelihood keeps its predictor's rounding through its own
        # slope, minus twice its score.
        tail_eta = profiled[tail.index]
        slope = weights_arr[tail.index] * tail_rows(link, tail.y, tail_eta)[1]
        rounding += 2.0 * row_gamma * float(np.sum(np.abs(slope * tail_eta), dtype=np.float64))
    return profiled, shift, rounding, deviance


def _poisson_identity_boundary(eta, y, weights, evaluate):
    """A zero-count corner whose one-sided scores bracket zero, or ``None``.

    With positive-count means inside their domain, Poisson/identity deviance is
    convex. A zero count contributes ``2 w max(eta + shift, 0)``: at its corner
    the score drops by ``w``. Optimality is a nonnegative left score and a
    nonpositive right score, rather than a smooth zero (Boyd and Vandenberghe,
    Convex Optimization, 2004, section 4.2.3). The ordinary Fisher search can
    stall there because its information diverges although this row's deviance
    is linear. This exceptional search bisects the ordered zero-row corners.
    """
    carried = weights != 0.0
    positive = carried & (y > 0.0)
    corners = np.unique(-eta[carried & (y == 0.0)])
    # No positive-count row may enter its lower clamp: the constant deviance
    # beyond it is not the Poisson likelihood's continuation through mean zero.
    lower = float(np.max(-eta[positive], initial=-np.inf))
    corners = corners[corners > lower]
    low, high = 0, corners.size
    while low < high:
        middle = (low + high) // 2
        shift = float(corners[middle])
        state = evaluate(shift, True, True)
        if state is None or np.any(state.clamped[positive]):
            return None
        touch = carried & (y == 0.0) & (eta + shift == 0.0)
        left = state.score
        right = left - float(np.sum(weights[touch], dtype=np.float64))
        tolerance = 1e-11 * state.score_scale + state.score_rounding
        if left >= -tolerance and right <= tolerance:
            return shift, state
        if right > tolerance:
            low = middle + 1
        else:
            high = middle
    return None


#: Evaluations each run of the conditional intercept search takes at most: bisection
#: resolves a bracket as wide as the log link's clamp to the last bit in about 60.
_INTERCEPT_STEPS = 100


def _deviance_curvature(model, y, mu, eta, dmu_deta, variance, weights, clamped) -> float:
    """Half the weighted deviance's second derivative in the intercept, on the rows no clamp
    holds; NaN where the family or link gives no second derivative.

    A row's score, ``w (y - mu) mu' / V``, is minus half its deviance's slope, so half the
    curvature is minus the score's derivative, ``w (mu'^2 - (y - mu) (mu'' - mu'^2 V' / V)) / V``:
    the Fisher information's term less the residual's, which the expectation drops. ``V'`` is
    zero where the variance floor holds.
    """
    from superglm.distributions import _VARIANCE_FLOOR

    second = getattr(model._link, "deriv2_inverse", None)
    slope = getattr(model._distribution, "variance_derivative", None)
    if not (callable(second) and callable(slope)):
        return np.nan
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        d2mu = np.asarray(second(eta), dtype=np.float64)
        dvariance = np.where(
            variance > _VARIANCE_FLOOR, np.asarray(slope(mu), dtype=np.float64), 0.0
        )
        rows = (
            weights
            * (dmu_deta * dmu_deta - (y - mu) * (d2mu - dmu_deta * dmu_deta * dvariance / variance))
            / variance
        )
        rows = np.where(clamped | (weights == 0.0), 0.0, rows)
        return float(np.sum(rows, dtype=np.float64))


def _derivative_free_intercept(eta, evaluate) -> tuple[float, _InterceptState] | None:
    """The shift minimising the deviance the rule scores by bracketing and Brent alone
    (``distributional.shape_repair._derivative_free_minimum``), in units of the carried rows'
    predictor ``eta``; ``None`` when it still falls where the shift overflows.

    ``evaluate`` is ``_searched_intercept``'s, read on its first run's domain: a shift that
    clamps a row the start does not hold is infinitely high, since past a clamp holding a row
    at its worst the capped deviance has minima the model does not have.

    Where the deviance is flat in the shift to its rounding at the start (a saturated link's
    plateau), the side the search leaves by is decided by differences beyond that rounding
    (``shape_repair._off_the_plateau``), never by the last bits of a flat deviance.
    """
    from superglm.constraints import shape_sum_tolerance
    from superglm.distributional.shape_repair import _derivative_free_minimum, _intercept_scale

    unit = _intercept_scale(eta, 0.0)
    values: dict[float, float] = {}
    roundings: dict[float, float] = {}

    def record(t: float, state: _InterceptState | None) -> None:
        # The deviance at ``t`` and its rounding, as ``higher`` reads it in
        # ``_searched_intercept``: of the sum (Higham, section 3.1) and what it keeps from its
        # mean. A deviance not formed is infinitely high, and carries none.
        deviance = np.inf if state is None else state.deviance
        values[t] = deviance if np.isfinite(deviance) else np.inf
        carried = np.inf
        if np.isfinite(deviance):
            carried = shape_sum_tolerance(abs(deviance), eta.size) + state.mean_rounding
        roundings[t] = carried if np.isfinite(carried) else 0.0

    def objective(t: float) -> float:
        if t not in values:
            try:
                state = evaluate(unit * t, True)
            except RuntimeError:
                state = None
            record(t, state)
        return values[t]

    def rounding(t: float) -> float:
        objective(t)
        return roundings[t]

    # Where the start's deviance or its rounding is not formed, the values' own order.
    start = evaluate(0.0, True)
    formed = start is not None and np.isfinite(start.deviance) and np.isfinite(start.mean_rounding)
    if formed:
        record(0.0, start)
    best = _derivative_free_minimum(objective, 0.0, unit, rounding=rounding if formed else None)
    if best is None or not np.isfinite(objective(best)):
        return None
    state = evaluate(unit * best, True)
    assert state is not None  # a shift whose deviance was formed
    return unit * best, state


def _shape_candidate_objective(
    model,
    beta,
    *,
    eta,
    y,
    weights,
    smooth_penalty_terms,
    selection_penalty,
    deviance=None,
) -> tuple[float, float]:
    """Return weighted deviance and the fitted penalized merit for a coefficient state.

    ``deviance``, where given, is the weighted deviance at ``eta`` as the intercept profile
    formed it (``_profile_repaired_intercept``), by the operations below; it is not formed again.
    Either way held rows are scored from the likelihood when ``clip_rows.rescored_held_rows``
    returns them (for a logit fit, any positive-weight held row; for probit and cloglog, once a
    row is held against its outcome), so two candidates are compared on the deviance a model
    published at each would print.
    """
    beta_arr = np.asarray(beta, dtype=np.float64)
    if beta_arr.shape != model.result.beta.shape or not np.all(np.isfinite(beta_arr)):
        raise RuntimeError("Unsafe shape repair rejected before publication: invalid coefficients")

    eta = np.asarray(eta, dtype=np.float64)
    if eta.shape != (model._dm.n,):
        raise RuntimeError("Unsafe shape repair rejected before publication: invalid predictor")
    if not np.all(np.isfinite(eta)):
        raise RuntimeError(
            "Unsafe shape repair rejected before publication: non-finite linear predictor"
        )
    from superglm._family_link import working_mean
    from superglm.links import stabilize_eta

    if deviance is None:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            eta_safe = stabilize_eta(eta, model._link)
            mu = working_mean(model._distribution, model._link, eta_safe)
            deviance_units = np.asarray(model._distribution.deviance_unit(y, mu), dtype=np.float64)
        carried = np.asarray(weights, dtype=np.float64) != 0.0
        if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(deviance_units[carried])):
            deviance = np.nan
        else:
            from superglm.solvers.clip_rows import rescored_held_rows

            deviance = weighted_row_sum(weights, lambda units: units, deviance_units)
            held = rescored_held_rows(model._distribution, model._link, y, weights, eta)
            if held is not None:
                deviance += held.deviance_gap(weights)
    if not np.isfinite(deviance):
        raise RuntimeError(
            "Unsafe shape repair rejected before publication: invalid link-domain predictions"
        )
    smooth_value = _smooth_penalty_value(beta_arr, smooth_penalty_terms)
    selection_value = 2.0 * float(selection_penalty.eval(beta_arr, model._groups))
    merit = deviance + smooth_value + selection_value
    if not np.isfinite(deviance) or not np.isfinite(merit):
        raise RuntimeError(
            "Unsafe shape repair rejected before publication: non-finite fitted objective"
        )
    return deviance, merit


def _term_kernels(model, groups):
    """The retained group kernels of one term, with their groups, in fitted order."""
    keys = {(group.name, group.start, group.end) for group in groups}
    return [
        (group_matrix, group)
        for group_matrix, group in zip(model._dm.group_matrices, model._groups, strict=True)
        if (group.name, group.start, group.end) in keys
    ]


def _shape_term_eta_delta(model, current_beta, candidate_beta, groups) -> np.ndarray:
    """Evaluate one public-term coefficient change through retained group kernels."""
    current = np.asarray(current_beta, dtype=np.float64)
    candidate = np.asarray(candidate_beta, dtype=np.float64)
    delta = candidate - current
    contribution = np.zeros(model._dm.n, dtype=np.float64)
    for group_matrix, group in _term_kernels(model, groups):
        contribution += np.asarray(group_matrix.matvec(delta[group.sl]), dtype=np.float64)
    contribution -= canonical_intercept_shift(model, delta)
    if not np.all(np.isfinite(contribution)):
        raise RuntimeError(
            "Unsafe shape repair rejected before publication: non-finite term predictor"
        )
    return contribution


def _binned(group_matrix) -> bool:
    """Whether a fitted kernel reads its rows at bin representatives, a lossy binned route."""
    from superglm.model.design_summary import _representation_metadata

    return _representation_metadata(group_matrix).specialised_discrete_route is not None


def _scored_centre_level(model, delta, groups, weight) -> float:
    """``(mean(X) - m)' delta``: the level the recorded centre ``m`` leaves on a binned term.

    ``m`` is the public centre, recorded on the exact basis (``runtime_canonicalize``);
    ``mean(X)`` is the same mean of the binned kernels the repair scores on, off by the
    binning, so a centred change ``X delta - m' delta`` carries this level there. On an
    exact term the level is zero: the guard then compares ``mean(X)`` with ``m`` itself.
    """
    from superglm.model.runtime_canonicalize import _group_column_means

    kernels = _term_kernels(model, groups)
    if not any(_binned(group_matrix) for group_matrix, _ in kernels):
        return 0.0
    design_level = sum(
        float(_group_column_means(group_matrix, model._dm.n, weight) @ delta[group.sl])
        for group_matrix, group in kernels
    )
    return design_level - canonical_intercept_shift(model, delta)


def _certified_curve_scale(target: NDArray, weights: NDArray) -> float:
    """The scale a repairer certifies its projection at: the curve it repaired, as a weighted RMS.

    As ``constraints._project_shape_in_fitted_basis`` takes it: in units of a power of two
    near the curve's largest value, which is exact, and 1 for the zero curve.
    """
    target = np.asarray(target, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    largest = float(np.max(np.abs(target), initial=0.0))
    unit = float(np.ldexp(1.0, int(np.frexp(largest)[1]))) if largest > 0.0 else 1.0
    mean_square = float(np.dot(weights, (target / unit) ** 2)) / float(np.sum(weights))
    return unit * float(np.sqrt(mean_square)) or 1.0


def _settled_on_rule(spec, kind, beta, grid, share, certified_scale) -> NDArray | None:
    """``beta`` as its rule publishes it, or ``None`` when it breaks the rule beyond rounding.

    A repairer certifies its projection at ``certified_scale``, the larger of the result's
    norm and the curve's (``_certified_curve_scale``); a later reader judges the result at
    its own norm. A result off its rule there by no more than its certified rounding is moved
    strictly inside the cone along the repairer's own inside ray by twice the violation: the
    least slack is superadditive in the coefficients, so every slack is then at least the
    violation, and the curve moves by a rounding of the curve repaired. Where the basis holds
    no ray strictly inside (a natural curvature boundary), the result is published as
    certified. ``share`` is the grid's weights, summing to one.
    """
    from superglm.constraints import (
        _fitted_basis,
        _inside_ray,
        shape_constraint_certificate,
        shape_slack_tolerance,
    )

    violation = -shape_constraint_certificate(spec, beta, kind).minimum_scaled_slack
    if violation <= shape_slack_tolerance(beta):
        return beta
    if violation > shape_slack_tolerance(beta, certified_scale):
        return None
    ray = _inside_ray(_fitted_basis(spec, grid), grid, share, kind)
    ray_slack = shape_constraint_certificate(spec, ray, kind).minimum_scaled_slack
    return beta + (2.0 * violation / ray_slack) * ray if ray_slack > 0.0 else beta


class _WorseThanFallbackError(RuntimeError):
    """The rule's finding that the feasible zero term beats a candidate in its merit: the
    candidate is continued, and the term published flat where that is beaten too."""


def _validate_repair_for_publication(
    model,
    *,
    spec,
    kind,
    groups,
    repair_result,
    grid_weights,
    y,
    scoring_weights,
    smooth_penalty_terms,
    selection_penalty,
    current_eta,
    certified_scale=None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Certify fitted geometry and objective quality before changing private state.

    ``certified_scale`` is the scale a continued repair's result is certified at; by
    default the curve it repaired (``_certified_curve_scale``), as for a projection.
    """
    from superglm.constraints import _fitted_basis, shape_slack_tolerance, shape_sum_tolerance
    from superglm.distributional.shape_repair import _zero_to_rounding

    current_beta = np.asarray(model.result.beta, dtype=np.float64)
    candidate_beta = np.asarray(repair_result.repaired_beta_reparam, dtype=np.float64)
    if candidate_beta.shape != current_beta.shape or not np.all(np.isfinite(candidate_beta)):
        raise RuntimeError("Unsafe shape repair rejected before publication: invalid coefficients")

    grid = np.asarray(repair_result.grid, dtype=np.float64)
    if grid.ndim != 1 or grid.size < 3 or not np.all(np.isfinite(grid)):
        raise RuntimeError("Unsafe shape repair rejected before publication: invalid repair grid")
    term_beta = np.concatenate([candidate_beta[group.sl] for group in groups])
    current_term_beta = np.concatenate([current_beta[group.sl] for group in groups])
    fitted_scale = float(np.linalg.norm(current_term_beta))
    if certified_scale is not None:
        fitted_scale = max(fitted_scale, certified_scale)
    fitted_basis = _fitted_basis(spec, grid)
    if fitted_basis.shape != (grid.size, term_beta.size):
        raise RuntimeError(
            "Unsafe shape repair rejected before publication: incoherent fitted-basis geometry"
        )
    # A term within the slack's rounding of zero at the fitted term's scale, or the larger
    # one a continued repair was certified at, in its coefficients or along its curve, is
    # the zero term, and is published as exactly that: a later call sees only the published
    # term, and would judge the rounding at its own scale (``_zero_to_rounding``).
    if _zero_to_rounding(
        term_beta, lambda: fitted_basis, shape_slack_tolerance(term_beta, fitted_scale)
    ):
        candidate_beta = candidate_beta.copy()
        for group in groups:
            candidate_beta[group.sl] = 0.0
        term_beta = np.zeros_like(term_beta)
    repaired_curve = fitted_basis @ term_beta
    if not np.all(np.isfinite(repaired_curve)):
        raise RuntimeError(
            "Unsafe shape repair rejected before publication: non-finite repair curve"
        )

    if kind in {"increasing", "decreasing", "convex", "concave"}:
        from superglm.constraints import shape_constraint_certificate

        # Judged at the scale the repairer certified at, as SuperLSS's repair judges it.
        weights = np.asarray(grid_weights, dtype=np.float64)
        if certified_scale is None:
            certified_scale = _certified_curve_scale(repair_result.original_log_effect, weights)
        settled = _settled_on_rule(
            spec, kind, term_beta, grid, weights / float(np.sum(weights)), certified_scale
        )
        if settled is None:
            constraint_name = (
                "monotonicity" if kind in {"increasing", "decreasing"} else "curvature"
            )
            raise RuntimeError(
                f"Unsafe shape repair rejected before publication: infeasible {constraint_name}"
            )
        if settled is not term_beta:
            candidate_beta = candidate_beta.copy()
            offset = 0
            for group in groups:
                candidate_beta[group.sl] = settled[offset : offset + group.size]
                offset += group.size
            term_beta = settled
            repaired_curve = fitted_basis @ term_beta
        certificate = shape_constraint_certificate(spec, term_beta, kind)

    candidate_eta_delta = _shape_term_eta_delta(
        model,
        current_beta,
        candidate_beta,
        groups,
    )
    # Preserve the term's recorded centring convention on the scored design (a binned design's
    # own centre differs from the unbinned public centre).
    weight = recorded_centring_weight(model)
    centred_delta, count = counted_rows(candidate_eta_delta, weight)
    mean_shift = float(np.average(centred_delta, weights=count)) - _scored_centre_level(
        model, candidate_beta - current_beta, groups, weight
    )
    centering_tolerance = shape_sum_tolerance(
        float(np.max(np.abs(centred_delta))), centred_delta.size
    )
    if not np.isfinite(mean_shift):
        raise RuntimeError(
            "Unsafe shape repair rejected before publication: fitted centering changed"
        )
    if abs(mean_shift) > centering_tolerance and _term_publishes_a_centred_contribution(
        model, groups
    ):
        raise RuntimeError(
            "Unsafe shape repair rejected before publication: fitted centering changed"
        )

    fallback_beta = current_beta.copy()
    for group in groups:
        fallback_beta[group.sl] = 0.0
    fallback_eta_delta = _shape_term_eta_delta(
        model,
        current_beta,
        fallback_beta,
        groups,
    )
    candidate_eta, candidate_intercept_shift, candidate_rounding, candidate_profiled = (
        _profile_repaired_intercept(
            model,
            np.asarray(current_eta, dtype=np.float64) + candidate_eta_delta,
            y=y,
            weights=scoring_weights,
        )
    )
    fallback_eta, _, fallback_rounding, fallback_profiled = _profile_repaired_intercept(
        model,
        np.asarray(current_eta, dtype=np.float64) + fallback_eta_delta,
        y=y,
        weights=scoring_weights,
    )
    candidate_deviance, candidate_merit = _shape_candidate_objective(
        model,
        candidate_beta,
        eta=candidate_eta,
        y=y,
        weights=scoring_weights,
        smooth_penalty_terms=smooth_penalty_terms,
        selection_penalty=selection_penalty,
        deviance=candidate_profiled,
    )
    fallback_deviance, fallback_merit = _shape_candidate_objective(
        model,
        fallback_beta,
        eta=fallback_eta,
        y=y,
        weights=scoring_weights,
        smooth_penalty_terms=smooth_penalty_terms,
        selection_penalty=selection_penalty,
        deviance=fallback_profiled,
    )
    deviance_rounding = candidate_rounding + fallback_rounding
    deviance_tolerance = shape_sum_tolerance(abs(fallback_deviance), len(y)) + deviance_rounding
    merit_tolerance = shape_sum_tolerance(abs(fallback_merit), len(y)) + deviance_rounding
    if (
        candidate_deviance > fallback_deviance + deviance_tolerance
        or candidate_merit > fallback_merit + merit_tolerance
    ):
        raise _WorseThanFallbackError(
            "Unsafe shape repair rejected before publication: candidate objective is worse "
            "than the feasible zero-term fallback"
        )

    repair_result.repaired_beta_reparam = candidate_beta
    repair_result.repaired_log_effect = repaired_curve.copy()
    if kind in {"increasing", "decreasing", "convex", "concave"}:
        # The certificate of the coefficients published: moved inside the rule, zeroed or
        # continued, they are not the projection's.
        repair_result.max_violation_after = certificate.violation
        repair_result.certificate = certificate
    return candidate_beta, candidate_eta, candidate_intercept_shift


# A repair's projection is the first step of the constrained penalized fit at the fit's
# smoothing parameters, and is exact only where the merit is quadratic. Under a log link,
# where the rule holds the curve far from the fit, the fit's quadratic model can rank a
# feasible curve the zero term beats in true merit. That step is then continued as
# iteratively re-weighted cone projection (Liao & Meyer, J. Stat. Softw. 89(5), 2019,
# section 1.2), the SQP of a convex merit over a polyhedral cone (Masselot et al.,
# arXiv:2509.18406, 2025, supplement B): at each feasible iterate the merit's Fisher model,
# intercept profiled, is minimised over the cone by the same repairer, and the next iterate
# lies on the segment back to the current one, which the cone holds, at Armijo's sufficient
# decrease by halving (Nocedal & Wright, Numerical Optimization, 2nd ed., 2006, section
# 3.1). The merit is convex and the zero term is feasible, so the iterates approach a curve
# no worse than it. A group-lasso selection penalty enters the line search, not the model.
#: Cone projections a continued repair takes at most; it stops long before where it converges.
_CONTINUED_STEPS = 50
#: Armijo's sufficient-decrease fraction, the customary 1e-4 (Nocedal & Wright, section 3.1).
_ARMIJO = 1e-4
#: Halvings of one continued step before the continuation stops.
_STEP_HALVINGS = 20


def _continued_repair(
    model,
    *,
    spec,
    kind,
    groups,
    repair_result,
    grid_weights,
    n_grid,
    y,
    scoring_weights,
    smooth_penalty_terms,
    selection_penalty,
    current_eta,
    inward=False,
    worst=None,
):
    """The refused repair continued towards the constrained penalized fit, and the scale it is
    certified at; or ``None``.

    Starts from the refused candidate and stops where the model's predicted decrease or a
    step's actual decrease is within the merit's rounding, or a step finds no decrease.
    ``None`` when no step is taken; the publication rule judges the result as before, at
    the scale returned (``_continued_scale``). The model reads no derivative from a row a
    clamp holds, or with ``inward``, only from one held at its worst (see the loop); a step
    that meets such a row appends to ``worst``, a list, where one is given. At a state scored
    on the likelihood's rows it reads every held row's derivatives from the likelihood.
    """
    from dataclasses import replace

    from superglm.constraints import (
        _ConeWarmStart,
        _fitted_basis,
        _InterceptSearchError,
        shape_constraint_certificate,
        shape_sum_tolerance,
        warm_started_projections,
    )
    from superglm.distributions import _VARIANCE_FLOOR
    from superglm.links import stabilize_eta
    from superglm.solvers.clip_rows import rescored_held_rows, tail_rows

    current_beta = np.asarray(model.result.beta, dtype=np.float64)
    base_eta = np.asarray(current_eta, dtype=np.float64)
    indices = _term_indices(groups)
    penalty = _term_penalty_block(smooth_penalty_terms, indices, current_beta.size)
    repairer = _repairer(kind)

    def scored(beta):
        delta = _shape_term_eta_delta(model, current_beta, beta, groups)
        eta, _, rounding, deviance = _profile_repaired_intercept(
            model, base_eta + delta, y=y, weights=scoring_weights
        )
        _, merit = _shape_candidate_objective(
            model,
            beta,
            eta=eta,
            y=y,
            weights=scoring_weights,
            smooth_penalty_terms=smooth_penalty_terms,
            selection_penalty=selection_penalty,
            deviance=deviance,
        )
        return merit, eta, shape_sum_tolerance(abs(merit), len(y)) + rounding

    beta = np.asarray(repair_result.repaired_beta_reparam, dtype=np.float64)
    try:
        merit, eta, tolerance = scored(beta)
    except _InterceptSearchError:
        # A failed candidate profile says nothing about the cone's other curves.
        # Its apex is feasible; continue from its profiled intercept instead.
        beta = beta.copy()
        beta[indices] = 0.0
        merit, eta, tolerance = scored(beta)
    certified = _certified_curve_scale(repair_result.original_log_effect, grid_weights)
    moved = False
    # Each step projects onto the same cone, so each starts from the last one's working set.
    warm_start = _ConeWarmStart()
    for _ in range(_CONTINUED_STEPS):
        eta_safe = stabilize_eta(eta, model._link)
        from superglm._family_link import clip_working_mu

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            unclipped = model._link.inverse(eta_safe)
            mu = clip_working_mu(unclipped, model._distribution, model._link)
            variance = np.maximum(
                np.asarray(model._distribution.variance(mu), dtype=np.float64),
                _VARIANCE_FLOOR,
            )
            dmu_deta = np.asarray(model._link.deriv_inverse(eta_safe), dtype=np.float64)
            score = scoring_weights * (y - mu) * dmu_deta / variance
            # The deviance scored is flat on a row a clamp holds, so the model reads no
            # derivative there: its Fisher weight can be vast (1e50 under the identity link at
            # clip_mu's floor), and its target then rounds back to the current coefficients.
            # A row held at its worst, though, whose deviance falls on leaving the clamp, has
            # no slope to lead it back inside; with ``inward`` it keeps its own derivatives,
            # which do (the line search still judges each step on the merit scored).
            flat = (eta_safe != eta) | (mu != unclipped)
            # Where ``rescored_held_rows`` reads held rows from the likelihood (any
            # positive-weight held row for a logit fit; probit and cloglog once a row is held
            # against its outcome), no held row is flat: the model reads them too.
            held = rescored_held_rows(model._distribution, model._link, y, scoring_weights, eta)
            if held is not None:
                flat[held.index] = False
            if np.any(flat):
                back = np.where(
                    eta_safe != eta,
                    np.sign(eta_safe - eta),
                    np.sign(mu - unclipped) * np.sign(dmu_deta),
                )
                at_worst = flat & (score * back > 0.0)
                if np.any(at_worst):
                    if worst is not None:
                        worst.append(True)
                    if inward:
                        flat = flat & ~at_worst
            score = np.where(flat, 0.0, score)
        W = fisher_working_weights(
            distribution=model._distribution,
            link=model._link,
            mu=mu,
            eta=eta_safe,
            sample_weight=scoring_weights,
            dmu_deta=dmu_deta,
            variance=variance,
        )
        W = np.where(flat, 0.0, W)
        if held is not None:
            # Their observed information, as the fit's iterations on these rows read it.
            mass = scoring_weights[held.index]
            _, tail_score, _, tail_information = tail_rows(model._link, held.y, eta[held.index])
            with np.errstate(invalid="ignore"):
                score[held.index] = np.where(mass > 0.0, mass * tail_score, 0.0)
                W[held.index] = np.where(mass > 0.0, mass * np.nan_to_num(tail_information), 0.0)
        if not np.sum(W) > 0.0:
            break  # a clamp holds every row: the scored deviance is flat
        term = beta[indices]
        H = _term_data_hessian(model, groups, W) + penalty
        # Half the merit's gradient with the intercept profiled: the Schur complement's.
        profiled_score = _term_rmatvec(model, groups, score) - _term_rmatvec(
            model, groups, W
        ) * float(np.sum(score) / np.sum(W))
        gradient = penalty @ term - profiled_score
        target = beta.copy()
        try:
            target[indices] = term - np.linalg.solve(H, gradient)
            with warm_started_projections(warm_start):
                projected = repairer.repair(
                    spec, target, groups, weights=grid_weights, n_grid=n_grid, metric=H
                )
        except (np.linalg.LinAlgError, RuntimeError):
            break
        cone_point = np.asarray(projected.repaired_beta_reparam, dtype=np.float64)[indices]
        step = cone_point - term
        slope = float(gradient @ step)
        if not slope < 0.0 or -2.0 * (slope + 0.5 * float(step @ H @ step)) <= tolerance:
            break
        length = 1.0
        for _ in range(_STEP_HALVINGS):
            trial = beta.copy()
            # On the segment, exact at its ends.
            trial[indices] = (1.0 - length) * term + length * cone_point
            try:
                trial_merit, trial_eta, trial_tolerance = scored(trial)
            except RuntimeError:
                trial_merit = np.inf
            if trial_merit <= merit + _ARMIJO * length * 2.0 * slope:
                break
            length *= 0.5
        else:
            break
        decrease = merit - trial_merit
        certified = _continued_scale(certified, term, cone_point, projected, grid_weights)
        beta, merit, eta, tolerance = trial, trial_merit, trial_eta, trial_tolerance
        moved = True
        if decrease <= tolerance:
            break
    if not moved:
        return None
    curve = _fitted_basis(spec, repair_result.grid) @ beta[indices]
    continued = replace(
        repair_result,
        repaired_beta_reparam=beta,
        repaired_log_effect=curve,
        projection_residual=float(np.max(np.abs(curve - repair_result.original_log_effect))),
        certificate=shape_constraint_certificate(spec, beta[indices], kind),
    )
    return continued, certified


def _continued_scale(certified, current, cone_point, projected, grid_weights) -> float:
    """The scale a continued step's iterate is certified at, from ``certified``, its start's.

    The iterate lies on the segment from ``current`` to ``cone_point``, which the repairer
    certified at the scale of the curve it projected (``projected.original_log_effect``,
    ``_certified_curve_scale``). The least slack is superadditive in the coefficients, so
    the iterate breaks its rule by no more than the larger of its ends' violations: it is
    certified at the largest of their scales and norms, at least the start's.
    """
    return max(
        certified,
        float(np.linalg.norm(current)),
        float(np.linalg.norm(cone_point)),
        _certified_curve_scale(projected.original_log_effect, grid_weights),
    )


def _publishable_repair(model, repair_result, n_grid, scoring):
    """The publication of ``repair_result`` (``_validate_repair_for_publication``'s values) and
    the record it publishes, its continuation's where the rule refuses it as worse than the
    dropped term; ``None`` where no curve the rule allows beats the dropped term, or the
    intercept with the curve held cannot be re-estimated.
    """
    from superglm.constraints import _InterceptSearchError

    try:
        return _validate_repair_for_publication(
            model, repair_result=repair_result, **scoring
        ), repair_result
    except (_InterceptSearchError, _WorseThanFallbackError):
        pass
    worst: list[bool] = []
    # Continued on the deviance scored; where that is still refused and it met rows a clamp
    # holds at their worst, once more with them led back inside (``_continued_repair``).
    for inward in (False, True):
        if inward and not worst:
            break
        continued = _continued_repair(
            model, repair_result=repair_result, n_grid=n_grid, inward=inward, worst=worst, **scoring
        )
        if continued is None:
            continue
        try:
            return _validate_repair_for_publication(
                model, repair_result=continued[0], certified_scale=continued[1], **scoring
            ), continued[0]
        except (_WorseThanFallbackError, _InterceptSearchError):
            continue
    return None


def flat_publication_message(term: str, kind: str) -> str:
    """The warning of a post-fit repair that publishes ``term`` flat, on SuperGLM and SuperLSS."""
    return (
        f"The post-fit repair of the term {term} could not improve on dropping the term, so "
        f"the term is published flat: its curve is zero, which obeys the {kind!r} rule. "
        f"Constraint.fit.{kind} chooses the smoothing under the rule and finds the "
        "constrained optimum; refit with it for a curve with the shape."
    )


def total_keeping_shift(before: NDArray, after: NDArray, weights: NDArray) -> float:
    """Return the log-link intercept shift that gives ``after`` the weighted total of ``before``.

    Multiplies every mean by one common factor (Lindholm and Wüthrich, *Scand. Actuar. J.* 2026(5),
    section 3).
    """
    kept = weights > 0.0
    return float(np.subtract(*(logsumexp(eta[kept], b=weights[kept]) for eta in (before, after))))


def say_a_moved_total(before: NDArray, after: NDArray, weights: NDArray) -> None:
    """Warn when a post-fit repair moves the weighted predicted total by over 1% of its magnitude."""
    if before.ndim != 1:  # Multi-class probability arrays have no scalar total.
        return
    old, moved = float(weights @ before), float(weights @ (after - before))
    size = float(weights @ np.abs(before))
    if abs(moved) > 0.01 * size:
        warn_caller(
            f"apply_shape_postfit moved the predicted total of the training rows from "
            f"{old:,.6g} to {old + moved:,.6g} ({moved / size:+.1%}) because the total was not "
            "held by an intercept shift. A repair preserves the total for a log-linked mean with "
            "an intercept, except on edited models, binned Poisson fits, or where holding the "
            "total leaves a row without a valid distribution.",
            RuntimeWarning,
        )


@dataclass
class _PendingRepair:
    """One term whose declared post-fit shape has to be projected.

    ``spec`` is the feature as the model holds it; ``curve_spec`` is the object whose
    coefficient space the repair works in.  They are the same for a plain spline and
    differ for a wrapper such as ``OrderedCategorical`` (an inner spline over mapped
    level scores): geometry comes from ``curve_spec`` while the column, groups and
    recorded result stay keyed to the declared feature.
    """

    name: str
    spec: object
    curve_spec: object
    kind: str
    groups: list[object]


def _curve_spec(name: str, spec):
    """The basis whose coefficient space a shape repair operates in.

    Selection is by declaration but resolution is by type, and the two can drift: a
    spec that grows a ``constraint=`` without being a spline (a ``Piecewise`` with a
    monotone segment) would reach consumers that read spline internals (``_lo``,
    ``_hi``, ``_knots``, ``reconstruct``).  Refuse by name instead, with
    ``NotImplementedError`` (an engine never written for the basis in hand, as in
    ``_reject_structured_fit_constraints``).
    """
    from superglm.features.ordered_categorical import OrderedCategorical
    from superglm.features.spline import _SplineBase

    curve_spec = spec._basis_spline if isinstance(spec, OrderedCategorical) else spec
    if not isinstance(curve_spec, _SplineBase):
        raise NotImplementedError(
            f"Feature {name!r} declares a post-fit shape constraint, but post-fit "
            f"repair is only implemented for spline bases; {type(curve_spec).__name__} "
            "states no curve geometry to project. Drop the constraint, or use a "
            "Spline basis."
        )
    return curve_alone(curve_spec)


def _pending_repairs(model) -> list[_PendingRepair]:
    """Return repairs that can change coefficients without cloning fitted state.

    Selects on the declaration (a spec that names a post-fit shape) rather than on
    the spec's type, so a constraint declared on a wrapped spline is not skipped.
    The repair is about the smooth, so it takes the feature's spline blocks through
    the shared filter: an ordered term with ``specials=`` owns an unpenalized
    free-level block that must not be read as the spline's trailing coefficients.
    """
    from superglm.inference._term_helpers import spline_groups

    beta = model.result.beta
    pending: list[_PendingRepair] = []
    for name, spec in model._specs.items():
        # A post-fit repair is always one whole-curve shape (``Constraint.postfit`` refuses
        # combinations), so no rule collection reaches ``_repairer``.
        postfit = next((rule for rule in rules_of(spec) if rule.mode == "postfit"), None)
        if postfit is None:
            continue
        kind = postfit.kind
        groups = spline_groups([group for group in model._groups if group.feature_name == name])
        edited = drawn_on(spec) is not None
        if groups and (edited or any(np.any(beta[group.sl] != 0.0) for group in groups)):
            repair = _PendingRepair(name, spec, _curve_spec(name, spec), kind, groups)
            # Leave an edited curve as drawn when it already obeys its post-fit rule.
            if not edited or _repair_changes_coefficients(model, repair):
                pending.append(repair)
    return pending


def _repair_axis_column(pending_repair, frame) -> tuple[NDArray, NDArray]:
    """The numeric axis the term's shape lives on, and its per-row weights mask.

    A plain spline's axis IS its column. A wrapped ordinal term's column carries
    labels, and its shape lives on the inner spline's level-score axis, so the
    axis has to be resolved through the wrapper -- and rows held out of the
    smooth by ``specials=`` occupy no point on it.
    """
    from superglm.features.ordered_categorical import OrderedCategorical

    spec = pending_repair.spec
    if isinstance(spec, OrderedCategorical):
        return spec.shape_axis(frame.column_array(pending_repair.name))
    column = numbers_of(spec, frame.column_array(pending_repair.name))
    valued = ~np.isnan(column)
    return column[valued], valued


def _repair_changes_coefficients(model, pending_repair: _PendingRepair) -> bool:
    """Return whether span-wise certification requires a coefficient projection."""
    from superglm.constraints import shape_constraint_is_roundoff_feasible

    term_beta = np.concatenate([model.result.beta[group.sl] for group in pending_repair.groups])
    if drawn_on(pending_repair.spec) is not None:
        return not follows(pending_repair.curve_spec, term_beta, pending_repair.kind)
    return not shape_constraint_is_roundoff_feasible(
        pending_repair.curve_spec, term_beta, pending_repair.kind
    )


def _drawn_in_basis(curve, beta, x, weights, n_grid: int) -> tuple[float, NDArray]:
    """Return the intercept shift and coefficients closest to an edited curve in its basis."""
    from superglm.editor.apply import _solve_with_intercept
    from superglm.editor.terms import grid_edges

    at = np.linspace(curve._lo, curve._hi, n_grid)
    # Weight each grid point by its binned row weight, as the editor does,
    # so values without rows do not pull the curve.
    grid_weights = np.maximum(np.histogram(x, bins=grid_edges(at), weights=weights)[0], 1e-12)
    return _solve_with_intercept(curve.transform(at), curve.score(at, beta), grid_weights)


def _edits_in_coefficients(model, repairs, frame, n_grid: int) -> list[_PendingRepair]:
    """Project rule-breaking hand edits into ``model``'s coefficients and return repairs still needed.

    Each broken edited curve is replaced by the weighted least-squares curve in its basis,
    giving post-fit repair the same starting point before any cone projection.
    """
    edited = [repair for repair in repairs if drawn_on(repair.spec) is not None]
    if not edited:
        return repairs
    before = np.array(model.result.beta, dtype=np.float64)
    beta, weights = before.copy(), np.asarray(model._fit_weights, dtype=np.float64)
    specs = dict(model._specs)
    for repair in edited:
        x, rows = _repair_axis_column(repair, frame)
        own = _term_indices(repair.groups)
        shift, beta[own] = _drawn_in_basis(repair.curve_spec, beta[own], x, weights[rows], n_grid)
        move_public_intercept(model, shift)
        specs[repair.name] = carrying(repair.spec, None)
    model._specs, model._prediction_plan = specs, None
    _replace_result_beta(model, beta)
    publish_revised_coefficients(model, before)
    # Exclude any projected curve that already obeys its rule so it is not re-projected or flattened.
    return [
        repair for repair in _pending_repairs(model) if _repair_changes_coefficients(model, repair)
    ]


def _refresh_repaired_geometry(model, prior_working_weights, prior_selected_names) -> None:
    """Rebuild exact fitted geometry after any published coefficient revision."""
    from types import SimpleNamespace

    from superglm.model import state_ops
    from superglm.model.fit_state import fitted_penalty
    from superglm.solvers.pirls import _selection_local_curvature_depends_on_beta
    from superglm.solvers.rank import selected_group_name_set

    current_working_weights = state_ops._solver_space_working_weights(model)
    coefficient_state = SimpleNamespace(beta=model._solver_result.beta, rank_info=None)
    current_selected_names = selected_group_name_set(
        coefficient_state,
        model._groups,
        penalty=fitted_penalty(model),
    )
    weights_unchanged = np.array_equal(current_working_weights, prior_working_weights)
    selection_unchanged = current_selected_names == prior_selected_names
    curvature_changes = _selection_local_curvature_depends_on_beta(fitted_penalty(model))
    record = model._solver_result.rank_info
    if weights_unchanged and selection_unchanged and not curvature_changes and record is not None:
        return

    # A repair moves only its own term's coefficients and the intercept, so a record
    # of the rows a constrained fit held is formed again at the new weights over the
    # active design; it is kept only where every column was selected, else dropped.
    refreshed = (
        state_ops.face_record_at(model, current_working_weights)
        if record is not None
        and record.face_rows is not None
        and selection_unchanged
        and record.selected_columns.size == record.mean_x.size
        else None
    )
    updated: set[int] = set()
    for result_name in ("_result", "_solver_result"):
        result = getattr(model, result_name, None)
        if result is None or id(result) in updated:
            continue
        result.rank_info = refreshed
        updated.add(id(result))

    inference = state_ops.fit_inference_info(model)
    effective_df = 1.0 + float(inference.get("slope_edf", np.sum(inference["edf"])))
    updated.clear()
    for result_name in ("_result", "_solver_result"):
        result = getattr(model, result_name, None)
        if result is None or id(result) in updated:
            continue
        result.effective_df = effective_df
        result.edf_rounding = float(inference.get("edf_rounding", result.edf_rounding))
        updated.add(id(result))
    model.__dict__["_fit_inference_info"] = inference


def _refresh_repaired_scale_and_statistics(
    model, scored, *, hessian_rank: int | None = None
) -> None:
    """Pair the repaired coefficients and final EDF with a coherent scale.

    ``scored`` is the refreshed means' ``ScoredRows``: the statistics read the rows the
    working clip holds as the repaired deviance does.
    """
    from superglm.distributions import _VARIANCE_FLOOR
    from superglm.inference.metrics import training_leverage
    from superglm.model.fit_ops import _compute_fit_stats
    from superglm.model.reml_finalize import has_group_spread

    y = np.asarray(model._fit_y_ref, dtype=np.float64)
    weights = np.asarray(model._fit_weights, dtype=np.float64)
    from superglm._weight_units import likelihood_scale, solved_weights, solver_weights

    scoring_weights = solver_weights(weights, model._solver_result)
    own_weights = solved_weights(weights, model._solver_result)
    solver_phi = divisor_ratio = None
    mu = np.asarray(model._fit_mu, dtype=np.float64)
    distribution = model._distribution
    if scale_is_known(distribution):
        phi = 1.0
    else:
        # Standard errors read Pearson's estimate at the repaired mean on every route.
        variance = np.maximum(distribution.variance(mu), _VARIANCE_FLOOR)
        # a zero-weight row holds an exact 0, as in ``weighted_row_sum`` (#369)
        carried = scoring_weights != 0.0
        terms = np.zeros_like(scoring_weights)
        terms[carried] = (
            scoring_weights[carried] * (y[carried] - mu[carried]) ** 2 / variance[carried]
        )
        pearson = float(np.sum(terms))
        semantics = model_weight_semantics(model)
        denom_weights = scoring_weights if semantics == CASE_WEIGHTS else own_weights
        residual_df, divisor_ratio = training_divisor(
            denom_weights,
            model._solver_result.free_df,
            lambda: training_leverage(model),
            weight_semantics=semantics,
        )
        phi = pearson / residual_df
        if model._solver_result.weight_exponent and semantics != CASE_WEIGHTS:
            solver_phi = phi
            phi = float(np.ldexp(phi, -model._solver_result.weight_exponent))

    updated: set[int] = set()
    for result_name in ("_result", "_solver_result"):
        result = getattr(model, result_name, None)
        if result is None or id(result) in updated:
            continue
        result.phi = float(phi)
        result.solver_phi = solver_phi
        result.pearson_divisor_ratio = divisor_ratio
        updated.add(id(result))

    # Densities and variance components read the likelihood scale at the repaired mean:
    # the REML profile after fit_reml, the exact likelihood's ML after fit().
    # ``hessian_rank`` is the unrepaired fit's certified rank: a repair moves coefficients,
    # not the design, so its REML nullity is the one the fit's own profile used.
    from superglm.solvers.dispersion import (
        ML_AT_MEAN,
        lifted_ml_scale,
        profile_likelihood_scale,
        scale_fields,
    )

    likelihood_phi = solver_likelihood_phi = None
    likelihood_method = ML_AT_MEAN
    if scale_is_known(distribution):
        pass
    elif fit_method.traits_of(model).profiles_scale:
        from superglm.model.reml_finalize import profiled_likelihood_scale

        likelihood_phi, likelihood_method = profiled_likelihood_scale(
            model,
            y=y,
            sample_weight=own_weights,
            lambdas=model._reml_lambdas,
            reml_penalties=model._reml_penalties,
            pirls_result=model._solver_result,
            hessian_rank=hessian_rank,
        )
    elif solver_phi is not None:
        solver_likelihood_phi = lifted_ml_scale(
            distribution,
            y,
            weights,
            mu,
            weight_semantics=model_weight_semantics(model),
            exponent=model._solver_result.weight_exponent,
        )
    elif model._solver_result.weight_exponent and model_weight_semantics(model) == CASE_WEIGHTS:
        likelihood_phi = lifted_ml_scale(
            distribution,
            y,
            weights,
            mu,
            weight_semantics=CASE_WEIGHTS,
            exponent=model._solver_result.weight_exponent,
        )
    else:
        likelihood_phi = profile_likelihood_scale(
            distribution,
            y,
            weights,
            weight_semantics=model_weight_semantics(model),
            deviance=weighted_row_sum(weights, distribution.deviance_unit, y, mu),
        )
    for result in {id(r): r for r in (model._result, model._solver_result) if r}.values():
        for name, value in scale_fields(
            result,
            distribution=distribution,
            likelihood_phi=likelihood_phi,
            likelihood_method=likelihood_method,
            solver_likelihood_phi=solver_likelihood_phi,
        ).items():
            setattr(result, name, value)
    model._fit_stats = _compute_fit_stats(
        y,
        mu,
        weights,
        model._fit_offset,
        distribution,
        model._link,
        likelihood_scale(model._solver_result).phi,
        null_mu=model._fit_null_mu,
        weight_semantics=model_weight_semantics(model),
        solver_result=model._solver_result,
        likelihood_eta=scored.likelihood_eta,
        null_held=scored.null_held,
        row_noise=has_group_spread(model),
    )
    model._summary_cache = None


def apply_shape_postfit(model, X, sample_weight=None, offset=None, *, n_grid: int = 500):
    """Repair the shapes of a fitted model's smooths after the fit."""
    from superglm.constraints import reuse_repair_evidence

    with reuse_repair_evidence():
        return _apply_shape_postfit(model, X, sample_weight, offset, n_grid=n_grid)


def _apply_shape_postfit(model, X, sample_weight, offset, *, n_grid: int):
    if model._result is None:
        raise RuntimeError("Model must be fitted before calling apply_shape_postfit().")
    if not getattr(model, "_retain_fit_state", True):
        raise RuntimeError(
            "Post-fit shape repair requires row-scale fitted state; refit with "
            "retain_fit_state=True before calling apply_shape_postfit()."
        )

    pending_repairs = _pending_repairs(model)
    if not pending_repairs:
        return model

    y_ref = getattr(model, "_fit_y_ref", None)
    if y_ref is None:
        raise RuntimeError("Post-fit shape repair requires retained fit features and response.")
    from superglm.model.fit_data_guard import require_unchanged_fit_data

    # One adapter for every check of ``X`` in this call, so its digest is formed once; an
    # ``X`` it cannot read is refused by the guard, as before.
    try:
        checked = as_eager_frame(X)
    except (TypeError, ValueError):
        checked = None
    require_unchanged_fit_data(model, X, y_ref, frame=checked)
    frame = as_eager_frame(X) if checked is None else checked
    from superglm.model.input_validation import check_offset_index, rows_of

    check_offset_index(offset, frame)
    if sample_weight is not None:
        sample_weight = rows_of(model, y_ref, sample_weight)[1]
    fit_data_guard = model._fit_data_guard
    if not fit_data_guard.matches(
        frame,
        y_ref,
        sample_weight,
        offset,
        fit_weights=given_weights(model),
        fit_offset=getattr(model, "_fit_offset", None),
        own_frame=X is getattr(model, "_fit_X_ref", None),
    ):
        raise RuntimeError(
            "post-fit sample_weight and offset must match the fitted data; "
            "refit before repairing with different scoring geometry"
        )
    if not any(_repair_changes_coefficients(model, repair) for repair in pending_repairs):
        # Shape-feasible terms are an exact publication no-op: no metadata,
        # revision, convergence flag, accepted REML state, or result identity changes.
        return model
    if any(group.monotone_engine == "scop" for group in model._groups):
        raise RuntimeError(
            "Post-fit shape repair cannot be combined with fitted SCOP terms until "
            "the repaired mode can rebuild one coherent joint SCOP inference geometry."
        )

    from superglm.model import state_ops
    from superglm.model.fit_state import fitted_penalty
    from superglm.solvers.rank import selected_group_name_set

    prior_working_weights = state_ops._solver_space_working_weights(model)
    prior_selected_names = selected_group_name_set(
        model._solver_result,
        model._groups,
        penalty=fitted_penalty(model),
    )

    certified_rank = model._solver_result.reml_hessian_rank
    revision = FittedStateRevision.start(model)
    work_model = revision.model
    work_model._shape_repairs = dict(getattr(model, "_shape_repairs", {}))
    work_model._monotone_repairs = dict(getattr(model, "_monotone_repairs", {}))
    pending_repairs = _edits_in_coefficients(work_model, pending_repairs, frame, n_grid)
    revision_beta = np.array(work_model.result.beta, dtype=np.float64)

    scoring_weights_arr = np.asarray(work_model._fit_weights, dtype=np.float64)
    from superglm._weight_units import solver_weights

    scoring_weights_arr = solver_weights(scoring_weights_arr, work_model._solver_result)
    scoring_offset = offset if offset is not None else getattr(work_model, "_fit_offset", None)

    selection_penalty = fitted_penalty(work_model)
    smooth_penalty_terms = _build_smooth_penalty_terms(
        work_model, weight_exponent=work_model._solver_result.weight_exponent
    )
    from superglm.solvers.mode_score import linear_predictor

    current_eta = linear_predictor(
        work_model._dm,
        work_model._solver_result,
        None if scoring_offset is None else np.asarray(scoring_offset, dtype=np.float64),
    )
    # Add hand edits kept on unaffected terms, which the fitted design omits.
    beside = {name: spec for name, spec in work_model._specs.items() if drawn_on(spec) is not None}
    for name, spec in beside.items():
        current_eta = current_eta + drawn_part(spec, frame.column_array(name))

    # An ordered term carrying `specials=` passes the centering check below because
    # the wrapper builds its inner spline on the ordered rows alone and zero-fills the
    # special rows afterwards: the identifiability projection is a column sum over
    # exactly the rows the block is nonzero on, so any delta confined to the spline
    # block leaves the fitted mean alone (`_validate_repair_for_publication` refuses
    # repairs that move it).  Building the block over all rows would break this
    # silently.
    from superglm.constraints import _flat_repair, _IndefiniteMetricError

    flat: list[str] = []  # one warning per term published flat, once the revision commits
    for pending in pending_repairs:
        name, kind, groups = pending.name, pending.kind, pending.groups
        curve_spec = pending.curve_spec
        beta = work_model.result.beta
        beta_before = np.asarray(beta, dtype=np.float64).copy()
        x_col, axis_rows = _repair_axis_column(pending, frame)
        # Rows a `specials=` level holds out of the smooth carry no coordinate on the
        # axis, so the histogram behind the grid weights loses the same rows.
        axis_weights = scoring_weights_arr if axis_rows.all() else scoring_weights_arr[axis_rows]
        grid_weights = _grid_weights(curve_spec, x_col, axis_weights, n_grid)

        try:
            repair_result = _repairer(kind).repair(
                curve_spec,
                beta,
                groups,
                weights=grid_weights,
                n_grid=n_grid,
                metric=_term_penalized_hessian(
                    work_model, groups, smooth_penalty_terms, prior_working_weights
                ),
            )
        except _IndefiniteMetricError:
            repair_result = _flat_repair(kind, curve_spec, beta, groups, n_grid)
        repair_result.feature_name = name

        scoring = dict(
            spec=curve_spec,
            kind=kind,
            groups=groups,
            grid_weights=grid_weights,
            y=np.asarray(y_ref, dtype=np.float64),
            scoring_weights=scoring_weights_arr,
            smooth_penalty_terms=smooth_penalty_terms,
            selection_penalty=selection_penalty,
            current_eta=current_eta,
        )
        published = _publishable_repair(work_model, repair_result, n_grid, scoring)
        if published is None:
            # No curve the rule allows beats the dropped term, so the term is published flat,
            # its intercept the dropped term's profile, which the rule has formed; it is
            # refused where that profile cannot be formed or its likelihood is not finite.
            repair_result = _flat_repair(kind, curve_spec, beta, groups, n_grid, repair_result)
            published = (
                _validate_repair_for_publication(
                    work_model, repair_result=repair_result, **scoring
                ),
                repair_result,
            )
        (candidate_beta, current_eta, intercept_shift), repair_result = published
        # Recorded only if this term's coefficients actually moved.  The early exit
        # above concerns the whole model: once any term binds the loop runs for every
        # pending term, and an already-feasible term comes back unchanged.  Recording it
        # as repaired would withhold its published inference although no cone projection
        # happened.
        projected = not np.array_equal(candidate_beta, beta_before)
        _replace_result_beta(work_model, candidate_beta)
        move_public_intercept(work_model, intercept_shift)
        if projected:
            if not np.any(candidate_beta[_term_indices(groups)]):
                # The zero curve, however it was reached: disclosed, its record the flat one's.
                repair_result.flat = True
                repair_result.projection_residual = float(
                    np.max(np.abs(repair_result.original_log_effect), initial=0.0)
                )
                flat.append(flat_publication_message(repr(name), kind))
            work_model._shape_repairs[name] = repair_result
            if kind in {"increasing", "decreasing"}:
                work_model._monotone_repairs[name] = repair_result

    from superglm.model.base import predict_eta_exact

    # Score rows as ``predict`` does rather than on a binned grid. Canonical links (such as
    # Poisson-log) hold the design's total via the likelihood; edited models have left the fit's total.
    link, weights = work_model._link, scoring_weights_arr
    before, after = (
        predict_eta_exact(at, frame, scoring_offset, warn=False) for at in (model, work_model)
    )
    holds = pair_of(work_model._distribution, link).fisher_equals_observed
    if _is_shifted_log_link(link) and not holds and not getattr(model, "_editor_edits", None):
        shift = total_keeping_shift(before, after, weights)
        move_public_intercept(work_model, shift)
        after = after + shift
    means = link.inverse(before), link.inverse(after)

    publish_revised_coefficients(work_model, revision_beta)
    _invalidate_repair_caches(work_model)
    from superglm.editor.apply import _refresh_fit_statistics

    scored = _refresh_fit_statistics(
        work_model,
        X=X,
        y=y_ref,
        sample_weight=work_model._fit_weights,
        offset=scoring_offset,
        # The rows are the fitted ones, verified above. A binned fit's statistics are its
        # bins', as unrepaired; an exact fit's are read through its predictions.
        use_fitted_design=not beside
        and any(_binned(matrix) for matrix in work_model._dm.group_matrices),
        frame=frame,
        # Formed once the repaired scale is (_refresh_repaired_scale_and_statistics).
        statistics=False,
    )
    given, mean = work_model._fit_weights, work_model._fit_mu
    record_claims([(work_model._specs, ())], frame, y_ref, given, lambda: mean, again=True)
    # The adapter holds every column the checks and the refreshed means read; nothing
    # after them reads the frame.
    del frame, checked
    _refresh_repaired_geometry(work_model, prior_working_weights, prior_selected_names)
    _refresh_repaired_scale_and_statistics(work_model, scored, hessian_rank=certified_rank)
    committed = revision.commit()
    for message in flat:
        warnings.warn(message, RuntimeWarning, stacklevel=4)
    say_a_moved_total(*means, weights)
    return committed
