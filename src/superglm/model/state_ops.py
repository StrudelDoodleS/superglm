"""Covariance and inference-state computations for fitted models."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import partial
from typing import cast

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from superglm._weight_units import (
    coefficient_covariance,
    scale_penalties,
    solver_dispersion,
    solver_weights,
)
from superglm.features._spline_runtime import closes
from superglm.features.numeric import Numeric
from superglm.group_matrix import DesignMatrix
from superglm.inference._metrics_design import MappedColumnFactor, factor_from_gram
from superglm.inference.covariance import (
    BinaryScaledCovariance,
    StructuredCovarianceAccessor,
    StructuredSlopeCovarianceAccessor,
    penalty_times,
)
from superglm.model.fit_state import fitted_lambda2, fitted_penalty
from superglm.model.reml_level_hold import (
    held_direction_moves,
    held_direction_support,
    held_level_edf,
    inference_design,
    open_directions,
)
from superglm.model.retired_state import retained_linear_state
from superglm.model.separated_levels import separated_coefficients, separated_sets_of
from superglm.solvers._structured.balance_tree import (
    ProfiledSumToZeroTreeFactor,
)
from superglm.solvers._structured.geometry import (
    BorderNullSpace,
    centered_operator_coefficient_estimable,
    centered_operator_contrast_estimability,
)
from superglm.solvers._structured.operators import (
    CenteredBlockOperator,
)
from superglm.solvers._structured.state import (
    StructuredLinearSystemState,
)
from superglm.solvers.rank import (
    RankDecomposition,
    SharedDirections,
    decide_data_rank,
    decompose_factor,
    decompose_gram,
    decompose_gram_if_authoritative,
    diagonal_of_square,
    influence_diagonals,
    penalized_rank_certified,
    selected_group_name_set,
)
from superglm.solvers.working_rows import fisher_working_weights
from superglm.types import GroupSlice, reported_edf


def _solver_space_working_weights(model) -> NDArray:
    """Working weights computed against the solver-space fit state."""
    from superglm._family_link import working_mean
    from superglm.solvers.clip_rows import likelihood_information
    from superglm.solvers.irls_state import working_eta
    from superglm.solvers.mode_score import linear_predictor

    solver = model._solver_pirls_result()
    sample_weight = solver_weights(model._fit_weights, solver)
    # the fitted mode's own eta, from its centred state when it carries one
    eta_unclipped = linear_predictor(model._dm, solver, model._fit_offset)
    eta = working_eta(model._distribution, model._link, eta_unclipped, sample_weight)
    mu = working_mean(model._distribution, model._link, eta)
    weights = fisher_working_weights(
        distribution=model._distribution,
        link=model._link,
        mu=mu,
        eta=eta,
        sample_weight=sample_weight,
    )
    # a binomial row the working clip holds reads the likelihood's information
    return likelihood_information(
        model._distribution, model._link, eta_unclipped, eta, mu, sample_weight, weights
    )


def _public_intercept_shift(model, active_groups, p_active: int) -> NDArray:
    """Return the solver-to-public intercept shift in active coordinates."""
    runtime_state = getattr(model, "_runtime_canonical_state", None)
    intercept_shift = np.zeros(p_active, dtype=np.float64)
    if runtime_state is None or p_active <= 0:
        return intercept_shift
    for term_state in runtime_state.get("terms", {}).values():
        if not term_state.get("applied_to_public_model", False):
            continue
        for group_state in term_state.get("groups", []):
            active_group = next(
                (group for group in active_groups if group.name == group_state["group_name"]),
                None,
            )
            if active_group is None:
                continue
            column_means = np.asarray(group_state["column_means"], dtype=np.float64).ravel()
            intercept_shift[active_group.sl] = column_means
    return intercept_shift


def _public_augmented_covariance(model, XtWX_inv_aug: NDArray, active_groups) -> NDArray:
    """Map solver-space augmented covariance into the public runtime state."""
    p_active = XtWX_inv_aug.shape[0] - 1
    intercept_shift = _public_intercept_shift(model, active_groups, p_active)

    if not np.any(intercept_shift):
        return XtWX_inv_aug

    feature_covariance = XtWX_inv_aug[1:, 1:]
    original_cross = XtWX_inv_aug[0, 1:].copy()
    shifted_cross = original_cross + intercept_shift @ feature_covariance
    result = np.array(XtWX_inv_aug, dtype=np.float64, copy=True)
    result[0, 0] = (
        XtWX_inv_aug[0, 0]
        + 2.0 * float(intercept_shift @ original_cross)
        + float(intercept_shift @ feature_covariance @ intercept_shift)
    )
    result[0, 1:] = shifted_cross
    result[1:, 0] = shifted_cross
    return result


def _grouped_active_state(model, selected_names: set[str]):
    """Return a compact grouped design and its original selected columns."""
    active_groups: list[GroupSlice] = []
    active_matrices = []
    rebuilt_columns: list[int] = []
    col = 0
    for gm, group in zip(inference_design(model).group_matrices, model._groups, strict=True):
        if group.name not in selected_names:
            continue
        active_matrices.append(gm)
        rebuilt_columns.extend(range(group.start, group.end))
        active_groups.append(replace(group, start=col, end=col + group.size))
        col += group.size
    return (
        DesignMatrix(active_matrices, n=model._dm.n, p=col),
        active_groups,
        np.asarray(rebuilt_columns, dtype=np.intp),
    )


def _rank_active_state(model, rank_info):
    """Return the explicitly selected grouped design in rank-info order."""
    design, active_groups, rebuilt_columns = _grouped_active_state(
        model,
        set(rank_info.selected_group_names),
    )
    if not np.array_equal(
        rebuilt_columns,
        np.asarray(rank_info.selected_columns, dtype=np.intp),
    ):
        raise ValueError("rank metadata selected columns do not match active groups")
    return design, active_groups


def _legacy_rank_state(model, solver, W: NDArray):
    """The selected grouped design, its centred system at ``W`` and their rank decisions.

    Returns ``design, active_groups, centered, coefficient_rank,
    profile_rank, data_rank``: the raw and centred Hessians' and the data
    Gram's decompositions, decided as the fit decides them, and ``None`` for
    the last four when no column is selected.
    """
    from superglm.inference.covariance import _active_penalty_matrix
    from superglm.solvers.centered_system import (
        build_centered_system,
        centered_penalty_factor,
        grouped_augmented_factor,
        grouped_projected_factor,
        grouped_structural_nulls,
        grouped_weighted_factor,
    )

    selected_names = selected_group_name_set(
        solver,
        model._groups,
        penalty=fitted_penalty(model),
    )
    design, active_groups, _ = _grouped_active_state(model, selected_names)
    lam2 = scale_penalties(fitted_lambda2(model), getattr(solver, "weight_exponent", 0))
    curvature = np.array(
        _active_penalty_matrix(
            model._dm.group_matrices,
            model._groups,
            active_groups,
            lam2,
            reml_penalties=getattr(model, "_reml_penalties", None),
        ),
        dtype=np.float64,
        copy=True,
    )
    from superglm.solvers.pirls import _add_selection_local_curvature, _selected_penalty_rows

    original_by_name = {group.name: group for group in model._groups}
    original_active_groups = [original_by_name[group.name] for group in active_groups]
    _add_selection_local_curvature(
        curvature=curvature,
        penalty=fitted_penalty(model),
        beta=np.asarray(solver.beta, dtype=np.float64),
        original_groups=original_active_groups,
        active_groups=active_groups,
    )
    if design.p == 0:
        return design, active_groups, None, None, None, None

    centered = build_centered_system(
        dm=design,
        W=W,
        z_off=np.zeros(design.n),
        penalty=curvature,
    )
    rows = _selected_penalty_rows(
        model._dm.group_matrices,
        model._groups,
        active_groups,
        lam2,
        getattr(model, "_reml_penalties", None),
        fitted_penalty(model),
        solver.beta,
    )
    centered = replace(centered, penalty_rows=rows)
    raw_gram, _, _, _ = centered.raw_weighted_moments()
    # Working weights are non-negative, so an indefinite Gram is formation rounding
    # and the weighted factor decides the rank.
    coefficient_rank = decompose_gram_if_authoritative(
        raw_gram + curvature, psd_by_construction=True
    )
    # rows centred about the system's exact centre pair
    centre, centre_lo = centered.centre_pair()
    # The fit's route (``rank.decide_data_rank``); unpenalized, the data rank
    # is also the profile rank below, so the full factor decides it, as in
    # the fit.
    data_rank = decide_data_rank(
        centered.data_gram,
        lambda: decompose_factor(
            grouped_weighted_factor(design, W, center=centre, center_lo=centre_lo)
        ),
        project=lambda basis: grouped_projected_factor(
            design, W, basis, center=centre, center_lo=centre_lo
        ),
        structural=lambda: grouped_structural_nulls(design, W, center=centre, center_lo=centre_lo),
        rows=design.n,
        psd_by_construction=True,
        certify=not np.any(curvature),
    )
    if coefficient_rank is None:
        certified = decompose_factor(
            grouped_augmented_factor(
                design, W, curvature, smooth_factor=centered_penalty_factor(centered)
            )
        )
        coefficient_rank = certified
    if not np.any(curvature):
        profile_rank = data_rank
    else:
        profile_rank = decompose_gram_if_authoritative(
            centered.data_gram + curvature, psd_by_construction=True
        )
        if profile_rank is None:
            certified = decompose_factor(
                grouped_augmented_factor(
                    design,
                    W,
                    curvature,
                    center=centre,
                    center_lo=centre_lo,
                    smooth_factor=centered_penalty_factor(centered),
                )
            )
            profile_rank = certified
    return design, active_groups, centered, coefficient_rank, profile_rank, data_rank


def _legacy_active_state(model, solver, W: NDArray):
    """Rebuild inference geometry with grouped, centred coefficient algebra.

    Returns the influence as a zero-argument callable (or ``None`` when no column is active)
    because most callers do not read it.
    """
    from superglm.solvers.centered_system import centered_penalty_factor, grouped_weighted_factor

    design, active_groups, centered, coefficient_rank, profile_rank, data_rank = _legacy_rank_state(
        model, solver, W
    )
    if centered is None:
        sum_w = float(np.sum(W))
        augmented = np.array([[1.0 / sum_w]]) if sum_w > 0.0 else np.array([[0.0]])
        data_rank = decompose_gram(np.empty((0, 0)))
        return (
            design,
            active_groups,
            np.empty((0, 0)),
            _public_augmented_covariance(model, augmented, active_groups),
            np.empty((0, 0)),
            np.empty((0, 0)),
            None,
            data_rank,
        )
    _, xtw1, _, _ = centered.raw_weighted_moments()
    coefficient_inverse = coefficient_rank.pseudo_inverse()
    profile_inverse = profile_rank.pseudo_inverse()
    mean_x = xtw1 / centered.sum_w
    intercept_cross = -(profile_inverse @ mean_x)
    augmented = np.empty((design.p + 1, design.p + 1), dtype=np.float64)
    augmented[0, 0] = 1.0 / centered.sum_w + float(mean_x @ profile_inverse @ mean_x)
    augmented[0, 1:] = intercept_cross
    augmented[1:, 0] = intercept_cross
    augmented[1:, 1:] = profile_inverse
    augmented = _public_augmented_covariance(model, augmented, active_groups)
    centre, centre_lo = centered.centre_pair()
    return (
        design,
        active_groups,
        coefficient_inverse,
        augmented,
        centered.data_gram,
        profile_inverse,
        lambda sharp=False: influence_diagonals(
            profile_rank,
            centered.data_gram,
            centered.penalty,
            design.n,
            lambda: grouped_weighted_factor(design, W, center=centre, center_lo=centre_lo),
            partial(centered_penalty_factor, centered),
            inverse=profile_inverse,
            sharp=sharp,
        ),
        data_rank,
    )


# Widest block-solved (structured) fit expanded densely to re-read EDF from the training rows
# (expanding takes about 1.5 s at 1,000 columns and 14 s at 2,000).
_WIDEST_EXPANDED = 1_000


def edf_from_rows(model) -> tuple[dict[str, float], float, float] | None:
    """Return ``(group_edf, slope_edf, edf_rounding)`` re-read from the training rows, or ``None``.

    Forces the row route (``sharp=True``) on penalised fits — on the active constraint face when
    one is recorded, else over the active slope columns — regardless of the fit's own rounding.
    Both ``group_edf`` (keyed by active group name) and ``slope_edf`` read only the free design,
    omitting any REML level-hold counts. Returns ``None`` when the design matrix was released,
    the fit has no active slopes, or a block-solved fit exceeds ``_WIDEST_EXPANDED`` columns.
    """
    solver, design = model._solver_pirls_result(), getattr(model, "_dm", None)
    if design is None:
        return None
    if solver.direct_backend == "structured" and design.p > _WIDEST_EXPANDED:
        return None
    W, record = _solver_space_working_weights(model), solver.rank_info
    if record is not None and record.face is not None:
        record, groups = face_record_at(model, W, sharp=True), model._groups
        edf, total, rounding = record.feature_edf, record.slope_edf, record.edf_rounding
    else:
        _, groups, *_, influence, _ = _legacy_active_state(model, solver, W)
        if influence is None:
            return None
        edf, _, total, rounding = influence(sharp=True)
    return {group.name: float(np.sum(edf[group.sl])) for group in groups}, total, rounding


def face_record_at(model, W: NDArray, *, sharp: bool = False):
    """Return the fit's rank record re-formed at working weights ``W``, on its recorded face.

    The active constraint face and its binding rows are the fit's: a revision leaving every
    constrained term's coefficients unchanged keeps the same binding rows. Each decomposition
    (on and off the face), the EDF and the centre are formed at ``W`` as the fit forms them;
    ``sharp=True`` forces the row route for EDF on penalised fits, and ``data_gram`` is stored
    for the first inference pass at ``W`` to take.
    """
    from superglm.solvers.centered_system import (
        centered_penalty_factor,
        grouped_augmented_factor,
        grouped_projected_factor,
        grouped_weighted_factor,
    )
    from superglm.solvers.irls_direct import _face_decomposition, _feature_edf
    from superglm.solvers.rank import weights_fingerprint

    solver = model._solver_pirls_result()
    record = solver.rank_info
    design, active_groups, centered, coefficient, augmented, data = _legacy_rank_state(
        model, solver, W
    )
    curvature, face = centered.penalty, record.face
    centre, centre_lo = centered.centre_pair()

    def factor(exponent: int = 0) -> NDArray:
        return grouped_augmented_factor(
            design,
            np.ldexp(W, -exponent),
            np.ldexp(curvature, -exponent),
            center=centre,
            center_lo=centre_lo,
            smooth_factor=centered_penalty_factor(centered, exponent),
        )

    def projected_rows(exponent: int = 0) -> NDArray:
        return grouped_projected_factor(
            design, np.ldexp(W, -exponent), face, center=centre, center_lo=centre_lo
        )[0]

    face_augmented = face_coefficient = None
    if face is not None:
        face_augmented = _face_decomposition(centered.hessian, face, factor, design.n)
        raw = centered.hessian + centered.sum_w * np.outer(centered.mean_x, centered.mean_x)
        face_coefficient = _face_decomposition(
            raw,
            face,
            lambda: grouped_augmented_factor(
                design, W, curvature, smooth_factor=centered_penalty_factor(centered)
            ),
            design.n,
        )
    feature_edf, feature_edf1, slope_edf, edf_rounding = _feature_edf(
        centered,
        augmented if face is None else face_augmented,
        factor if face is None else projected_rows,
        face,
        data_rows=lambda: grouped_weighted_factor(design, W, center=centre, center_lo=centre_lo),
        n=design.n,
        sharp=sharp,
    )
    feature_edf[np.abs(feature_edf) < 100.0 * np.finfo(float).eps] = 0.0
    feature_edf.setflags(write=False)
    if feature_edf1 is not None:
        feature_edf1.setflags(write=False)
    return replace(
        record,
        sum_w=centered.sum_w,
        mean_x=centered.mean_x,
        data=data,
        augmented=augmented,
        coefficient=coefficient,
        feature_edf=feature_edf,
        group_edf={group.name: float(np.sum(feature_edf[group.sl])) for group in active_groups},
        data_gram=centered.data_gram,
        data_gram_weights=weights_fingerprint(W),
        face_augmented=face_augmented,
        face_coefficient=face_coefficient,
        feature_edf1=feature_edf1,
        slope_edf=slope_edf,
        edf_rounding=edf_rounding,
    )


def _rank_centered_data_gram(X_active: DesignMatrix, W: NDArray) -> NDArray:
    """Build the selected centered Gram without a full observation-row matrix."""
    from superglm.solvers.centered_system import build_centered_system

    p_active = X_active.p
    if p_active == 0:
        return np.empty((0, 0))
    return build_centered_system(
        dm=X_active,
        W=W,
        z_off=np.zeros(len(W)),
        penalty=np.zeros((p_active, p_active)),
    ).data_gram


def _rank_edf1(rank_info, data_gram: NDArray, edf: NDArray) -> NDArray:
    """Return Wood's alternative EDF ``diag(2F - F^2)`` in the retained coefficient space.

    Returns ``rank_info.feature_edf1`` when the solver recorded it (unpenalised fits,
    through-the-penalty or row-factor reads, and proximal BCD without quadratic curvature)
    without reading ``data_gram``. Otherwise forms ``2 * edf - diag(F^2)`` from ``data_gram``:
    off a face with ``F = H^+ D``, and on an active constraint face ``Z`` with
    ``F = Z (Z' H Z)^+ (Z' D Z) Z'`` so ``edf1`` agrees with ``feature_edf`` per coefficient.
    """
    import scipy.linalg

    if rank_info.feature_edf1 is not None:
        return rank_info.feature_edf1[rank_info.selected_columns].copy()
    decomposition = rank_info.augmented
    if decomposition.rank == 0:
        return np.zeros_like(edf)

    if decomposition.cholesky_factor is not None and rank_info.face is None:
        active = decomposition.active_columns
        scale = decomposition.column_scale[active]
        retained_gram = data_gram[np.ix_(active, active)] / np.outer(scale, scale)
        retained_inverse = scipy.linalg.cho_solve(
            (decomposition.cholesky_factor, True),
            np.eye(decomposition.rank),
            check_finite=False,
        )
        retained_F = retained_inverse @ retained_gram
        edf1 = 2.0 * edf
        edf1[active] -= diagonal_of_square(retained_F)
        return edf1

    if rank_info.face is None or rank_info.face_augmented is None:
        F = rank_info.augmented_inverse() @ data_gram
    else:  # Read F = Z M Z' in face coordinates, matching feature_edf.
        basis = sp.csr_array(rank_info.face)
        on_face = rank_info.face_augmented.pseudo_inverse() @ (basis.T @ data_gram @ basis)
        F = basis @ on_face @ basis.T
    return 2.0 * edf - diagonal_of_square(F)


def _rank_augmented_covariance(model, rank_info, active_groups):
    """Transform centered retained covariance to solver and public intercepts."""
    solver_covariance = _uncentred(
        rank_info.covariance_inverse(),
        rank_info.mean_x[rank_info.selected_columns],
        1.0 / rank_info.sum_w if rank_info.sum_w > 0.0 else 0.0,
    )
    return _public_augmented_covariance(model, solver_covariance, active_groups)


def _uncentred(slopes: NDArray, centre: NDArray, own: float) -> NDArray:
    """Build the augmented ``(intercept, slopes)`` covariance from centred-column ``slopes``.

    ``own`` is the independent variance of the centred intercept.
    """
    cross = -(slopes @ centre)
    corner = own + float(centre @ slopes @ centre)
    return np.block([[corner, cross], [cross[:, None], slopes]])


def _structured_covariance_state(
    model,
    state: StructuredLinearSystemState,
) -> tuple[
    StructuredSlopeCovarianceAccessor,
    StructuredCovarianceAccessor,
    list[GroupSlice],
]:
    """Build lazy covariance views over one retained structured fit."""
    active_groups = list(model._groups)
    shift = _public_intercept_shift(
        model,
        active_groups,
        state.profiled_factor.shape[0],
    )
    augmented = StructuredCovarianceAccessor(
        state.profiled_factor,
        intercept_shift=shift,
    )
    # The slope covariance M_ss, the slope block of the augmented inverse: no
    # raw-coordinate coefficient factor exists.
    return augmented.slopes, augmented, active_groups


def with_group_part(model, inverse, active_groups, exponent=None):
    """Return ``B + B M B`` so scaling by ``phi`` gives the two-dispersion covariance.

    ``M`` sums ``(phi_spread / phi - 1) * lambda * Omega`` over random-effect
    and factor-smooth penalties so row noise scales by ``phi`` while each group
    spread scales by its own ``variance_component_scale``. ``inverse`` covers
    the active coefficients (with or without a leading intercept) in weight
    unit ``2**exponent`` (defaulting to the fit's unit) and is returned
    unchanged when every penalty uses ``phi``.
    """
    from superglm.model.reml_finalize import variance_component_scale

    components = getattr(model, "_reml_penalties", None)
    if not components:
        return inverse
    solver = model._solver_pirls_result()
    if exponent is None:
        exponent = getattr(
            solver, "_geometry_weight_exponent", getattr(solver, "weight_exponent", 0)
        )
    noise, lambdas = solver_dispersion(solver), scale_penalties(fitted_lambda2(model), exponent)
    lead = inverse.shape[0] - sum(group.size for group in active_groups)
    at = {group.name: slice(lead + group.start, lead + group.end) for group in active_groups}
    pieces = []
    for component in components:
        spread = solver_dispersion(variance_component_scale(model, component))
        if component.group_name in at and spread != noise and noise > 0.0:
            weight = (spread / noise - 1.0) * lambdas[component.name]
            pieces.append((replace(component, group_sl=at[component.group_name]), weight))
    if not pieces:
        return inverse
    if isinstance(inverse, StructuredCovarianceAccessor):
        return inverse.with_group_part(pieces)
    result = np.array(inverse, dtype=np.float64)
    for component, weight in pieces:
        own = inverse[component.group_sl]
        result += weight * (own.T @ penalty_times(component, own))
    return result


def unscaled_covariance(model):
    """Return the inference record's unscaled ``with_group_part`` inverse (callers multiply by ``phi``), cached once."""
    record = model._fit_inference_info
    if "unscaled_covariance" not in record:
        shared = getattr(model, "_shared_noise", None)
        record["unscaled_covariance"] = (
            with_group_part(model, record["XtWX_inv_aug"], record["active_groups"])
            if shared is None
            else shared.unscaled(model._solver_pirls_result())
        )
    return record["unscaled_covariance"]


def independent_covariance(model):
    """Return ``unscaled_covariance`` as if rows were independent, ignoring ``cluster=``.

    Uses the fit's inverse with its random-effect group spreads.
    """
    record = model._fit_inference_info
    if getattr(model, "_shared_noise", None) is None:
        return unscaled_covariance(model)
    return with_group_part(model, record["XtWX_inv_aug"], record["active_groups"])


def recorded_coef_covariance(model):
    """Return the phi-scaled active-slope covariance and groups from the inference record (used by structured and released fits)."""
    augmented = unscaled_covariance(model)
    slopes = augmented.slopes if hasattr(augmented, "slopes") else augmented[1:, 1:]
    covariance = coefficient_covariance(slopes, model._solver_pirls_result())
    return covariance, model._fit_inference_info["active_groups"]


def coefficient_solve_inverse(model):
    """Return the unscaled solve inverse over active coefficients in solver weight units and the active groups.

    For structured fits the returned accessor includes the intercept (``.slopes`` drops it).
    """
    solver = model._solver_pirls_result()
    scop_inference = getattr(solver, "scop_inference", None)
    if scop_inference is not None:
        if solver.rank_info is not None:
            _, active_groups = _rank_active_state(model, solver.rank_info)
            selected = np.asarray(solver.rank_info.selected_columns, dtype=np.intp)
        else:
            _, active_groups, selected = _grouped_active_state(
                model,
                {group.name for group in model._groups},
            )
        mapped_covariance = np.asarray(scop_inference.augmented_inverse)[1:, 1:]
        return mapped_covariance[np.ix_(selected, selected)], active_groups
    linear_state = retained_linear_state(model)
    if isinstance(linear_state, StructuredLinearSystemState):
        return _structured_covariance_state(model, linear_state)[1:]
    if solver.rank_info is not None:
        _, active_groups = _rank_active_state(model, solver.rank_info)
        return solver.rank_info.covariance_inverse(), active_groups
    W = _solver_space_working_weights(model)
    _, active_groups, _, _, _, profile_inverse, _, _ = _legacy_active_state(model, solver, W)
    return profile_inverse, active_groups


def coef_covariance(model):
    """Phi-scaled Bayesian covariance for active coefficients."""
    if (
        isinstance(retained_linear_state(model), StructuredLinearSystemState)
        or getattr(model, "_shared_noise", None) is not None
    ):
        return recorded_coef_covariance(model)
    inverse, active_groups = coefficient_solve_inverse(model)
    inverse = with_group_part(model, inverse, active_groups)
    return coefficient_covariance(inverse, model._solver_pirls_result()), active_groups


def augmented_covariance(model):
    """Return the phi-scaled public covariance over ``(intercept, active coefficients)`` and active groups.

    Reads no training rows: dense fits uncentre their cached slope covariance, while fits
    without a rank record (repaired, edited, or older saved models) use ``_fit_inference_info``.
    """
    solver = model._solver_pirls_result()
    state, rank_info = retained_linear_state(model), solver.rank_info
    shared = getattr(model, "_shared_noise", None)
    if isinstance(state, StructuredLinearSystemState) or rank_info is None or shared is not None:
        active_groups = model._fit_inference_info["active_groups"]
        return coefficient_covariance(unscaled_covariance(model), solver), active_groups
    slopes, active_groups = model._coef_covariance
    own = coefficient_covariance(np.array([[1.0 / rank_info.sum_w]]), solver)
    centre = rank_intercept_centre(model, rank_info)[rank_info.selected_columns]
    if isinstance(slopes, BinaryScaledCovariance):  # Both share the solver's objective unit.
        whole = _uncentred(slopes.base, centre, own.base[0, 0])
        return BinaryScaledCovariance(whole, slopes.exponent), active_groups
    return _uncentred(slopes, centre, own[0, 0]), active_groups


def fit_active_info(model):
    """Grouped active design, weights, and (X'WX+S)^{-1} from fit state."""
    solver = model._solver_pirls_result()
    # first: a retired state without its design raises the refit message here
    linear_state = retained_linear_state(model)
    W = _solver_space_working_weights(model)
    scop_inference = getattr(solver, "scop_inference", None)
    if scop_inference is not None:
        if solver.rank_info is not None:
            X_active, active_groups = _rank_active_state(model, solver.rank_info)
            selected = np.asarray(solver.rank_info.selected_columns, dtype=np.intp)
        else:
            X_active, active_groups, selected = _grouped_active_state(
                model,
                {group.name for group in model._groups},
            )
        inverse = np.asarray(scop_inference.coefficient_inverse)[np.ix_(selected, selected)]
        augmented_indices = np.concatenate(([0], selected + 1))
        augmented = np.asarray(scop_inference.augmented_inverse)[
            np.ix_(augmented_indices, augmented_indices)
        ]
        augmented = _public_augmented_covariance(model, augmented, active_groups)
        return X_active, W, inverse, augmented, active_groups
    if isinstance(linear_state, StructuredLinearSystemState):
        inverse, augmented, active_groups = _structured_covariance_state(
            model,
            linear_state,
        )
        return inference_design(model), W, inverse, augmented, active_groups
    if solver.rank_info is not None:
        X_active, active_groups = _rank_active_state(model, solver.rank_info)
        inverse = solver.rank_info.coefficient_inverse()
        augmented = _rank_augmented_covariance(model, solver.rank_info, active_groups)
        return X_active, W, inverse, augmented, active_groups

    X_active, active_groups, inverse, augmented, _, _, _, _ = _legacy_active_state(
        model,
        solver,
        W,
    )
    return X_active, W, inverse, augmented, active_groups


def _fit_record(model):
    """The fit's own record of its rank: a structured fit's retained system, a dense fit's rank record."""
    state = retained_linear_state(model)
    return state if state is not None else model._solver_pirls_result().rank_info


def _fit_decomposition(record):
    """What a fit's covariance is inverted from: its structured factor, or its dense record's."""
    penalized = getattr(record, "profiled_factor", None)
    return penalized if penalized is not None else getattr(record, "augmented", None)


def _positive_definite(penalized, held: int) -> bool:
    """Whether a decomposition of a penalized Hessian certifies it as positive definite.

    A dense one certifies itself by ``rank.penalized_rank_certified``, a structured factor by
    truncating no direction, each allowing for ``held`` directions known to be null.
    """
    if isinstance(penalized, RankDecomposition):
        return penalized_rank_certified(penalized, held)
    return penalized.rank == penalized.shape[0] - held


def _names_an_unpriced_level(model) -> bool:
    """Whether the fit's own records name a level or region the data cannot price.

    Its coefficient walks towards infinity and stops where the data still hold it, so the
    penalized Hessian keeps full rank there; these records name it:

    - on an interaction: an ``sz`` term's levels left out of its population curve
      (``_left_out``: thin, separated, or without weight unless ``select=True``), a
      varying coefficient's separated levels and a crossed term's separated cells;
    - a categorical level the build-time scan found separated;
    - the runtime separation finding (``PIRLSResult.separation_message``);
    - a slope REML reports as weakly identified, or a set it found separated or held.
    """
    records = "_left_out", "_separated_ranges", "_separated_places", "_separated_cells_at_fit"
    for spec in model._interaction_specs.values():
        if any(getattr(spec, record, None) for record in records):
            return True
    if separated_sets_of(model._specs, model._interaction_specs):
        return True
    # A separated numeric term's own error is blanked from its record; no other column drifts with it.
    levels = (spec for spec in model._specs.values() if not isinstance(spec, Numeric))
    if any(getattr(spec, "_separated_levels_at_fit", ()) for spec in levels):
        return True
    if getattr(model._solver_pirls_result(), "separation_message", None) is not None:
        return True
    profile = getattr(model, "_reml_profile", None) or {}
    return bool(
        profile.get("reml_weakly_identified")
        or profile.get("reml_laplace_separated")
        or profile.get("reml_held_separated_labels")
    )


def _holds_every_named_level(model) -> bool:
    """Return whether held directions cover every coefficient flagged by ``_names_an_unpriced_level``.

    True when the REML level hold removed those rows so no coefficient drifts. False for
    a base level beside a mean-space wall, an excluded ``sz`` level, or an older saved model.
    """
    solver, profile = model._solver_pirls_result(), getattr(model, "_reml_profile", None) or {}
    if getattr(solver, "held_level_lines", None) is None or solver.separation_message is not None:
        return False
    moved = cast(NDArray, held_direction_support(open_directions(model)))
    named = np.zeros(len(moved), dtype=bool)
    for record in ("reml_weakly_identified", "reml_laplace_separated"):
        named[list(profile.get(record) or ())] = True
    flagged = separated_coefficients(model._groups, model._specs, model._interaction_specs)
    if flagged is not None:
        named |= flagged[:-1]
    left_out = any(getattr(spec, "_left_out", None) for spec in model._interaction_specs.values())
    return not left_out and bool(np.all(moved[named]))


def penalized_fit_certified(model, penalized) -> bool:
    """Whether every coefficient ``model`` published has a standard error read from ``penalized``.

    ``penalized`` is what the covariance in hand is inverted from: the fit's own
    decomposition, or the one ``metrics`` re-forms on other rows or weights.  The published
    coefficients must be the optimum of a quadratic penalty, and the penalty
    must determine what the data leave open:

    - the coefficient solve converged: one that stopped short of its convergence test, or
      whose curves were changed after fitting (a shape repair or an editor edit), has no
      optimum for the penalized Hessian to belong to;
    - no selection penalty: the coefficients would not be the optimum the penalised Hessian
      belongs to (a fit-time shape rule does not disqualify the fit; its standard errors use
      the penalised Hessian of the same model without the rule);
    - no level or region the fit's records name as unpriced (``_names_an_unpriced_level``),
      except those held by the REML level hold (whose affected contrasts in ``open_directions``
      remain blank);
    - ``penalized`` positive definite (``_positive_definite``);
    - the fit's own decomposition positive definite too: ``null(D + S)`` is
      ``null(D)`` meeting ``null(S)``, so that is the penalty holding every direction the
      fit's data leave open, each on the decomposition's own column scale.  Rows the fit
      never saw can make a Hessian re-formed on them positive definite, and say nothing
      about the coefficients it published.
    """
    solver = model._solver_pirls_result()
    if not getattr(solver, "converged", True):
        return False
    lambda1 = getattr(fitted_penalty(model), "lambda1", None)
    if lambda1 is not None and lambda1 != 0.0:
        return False
    held = len(getattr(solver, "held_level_columns", ()))
    if _names_an_unpriced_level(model) and not (held and _holds_every_named_level(model)):
        return False
    own = _fit_decomposition(_fit_record(model))
    lines = getattr(solver, "held_level_lines", None)
    open_ = held + (0 if lines is None else round(float(lines[0].sum())))
    return (
        own is not None
        and _positive_definite(own, open_)
        and (penalized is own or _positive_definite(penalized, held))
    )


def standard_error_mask(model, penalized, data_mask) -> NDArray:
    """Which coefficients show a standard error, for every reader of ``model``.

    Every coefficient when the penalized fit is certified (``penalized_fit_certified``): the
    penalty then determines what the data alone leave open, and ``sqrt(phi diag V)`` is each
    coefficient's posterior standard deviation.  Otherwise those the data alone determine,
    ``data_mask()``; a record saved before fits recorded this rule keeps that mask whatever its
    rank (``RankInfo.standard_error_mask``).  None where float64 holds none of the
    likelihood's information on the fit's rows (``PIRLSResult.information_underflowed``):
    the data identify no coefficient there, the intercept included.  A coefficient a held
    separated set's direction moves has none (``open_directions``).
    """
    solver = model._solver_pirls_result()
    if getattr(solver, "information_underflowed", False):
        return np.zeros(len(solver.beta), dtype=bool)
    record = _fit_record(model)
    if getattr(record, "standard_error_mask", "data") == "penalized" and penalized_fit_certified(
        model, penalized
    ):
        mask = np.ones(len(solver.beta), dtype=bool)
    else:
        mask = data_mask()
    held = held_direction_support(open_directions(model))
    return mask if held is None else mask & ~held


def rank_standard_error_mask(model, rank_info) -> NDArray:
    """``standard_error_mask`` of a dense fit read from its own rank record."""
    return standard_error_mask(model, rank_info.augmented, rank_info.coefficient_estimable)


def _near_copies(model) -> list[int]:
    """Return slope indices named by a structured REML fit's near-copy warning."""
    return list((getattr(model, "_reml_profile", None) or {}).get("reml_near_copies", ()))


def _record_coefficient_mask(model) -> NDArray | None:
    """Which coefficients the default covariance shows a standard error for, from the fit's
    rank record or structured state; ``None`` for a fit with neither.
    """
    solver = model._solver_pirls_result()
    state, rank_info = retained_linear_state(model), solver.rank_info
    if getattr(solver, "scop_inference", None) is not None:
        if rank_info is None:
            return np.ones(len(solver.beta), dtype=bool)
        return cast(NDArray, rank_info.coefficient_estimable())
    if isinstance(state, StructuredLinearSystemState):
        factor = state.profiled_factor
        # an sz factor reads the data's null space on the balance tree of the data
        # (SumToZeroTreeFactor.coefficient_estimable)
        mask = standard_error_mask(
            model,
            factor,
            lambda: (
                factor.coefficient_estimable()
                if isinstance(factor, ProfiledSumToZeroTreeFactor)
                else centered_operator_coefficient_estimable(state.centered_data_operator)
            ),
        )
        return mask & ~np.isin(np.arange(len(mask)), _near_copies(model))
    return None if rank_info is None else rank_standard_error_mask(model, rank_info)


def fit_coefficient_mask(model) -> NDArray:
    """``fit_inference_info``'s ``coefficient_estimable`` without forming the rest of that
    record: the cached record's, else ``_record_coefficient_mask``, else the record's.
    """
    if "_fit_inference_info" not in model.__dict__:
        mask = _record_coefficient_mask(model)
        if mask is not None:
            return mask
    return cast(NDArray, model._fit_inference_info["coefficient_estimable"])


def fit_contrast_estimable(model, inference: dict):
    """``is_estimable`` of the decomposition ``inference``'s coefficient mask was read from,
    over the fitted coefficients, or ``None`` for a fit without one.

    A dense fit's is its rank record's (``RankDecomposition.is_estimable``); a structured
    fit's is its compact data geometry's (``_structured_contrast_estimable``); one with
    neither, the data rank ``fit_inference_info`` rebuilt its mask from, kept where that
    mask leaves a coefficient open. A contrast along a held separated direction is not
    determined (``held_direction_moves``); when the penalised fit is certified, every other is.
    """
    if inference.get("structured_covariance"):
        decide = partial(_structured_contrast_estimable, inference, retained_linear_state(model))
    else:
        rank_info = model._solver_pirls_result().rank_info
        decide = (
            inference.get("contrast_estimable") if rank_info is None else rank_info.is_estimable
        )
    if getattr(model._solver_pirls_result(), "held_directions", None) is not None:
        centre = fit_intercept_centre(model, inference)
        decide = beside_held(model, decide, centre, _fit_decomposition(_fit_record(model)))
    return _where_clusters_judge(model, decide, inference)


def _where_clusters_judge(model, decide, inference: dict):
    """Wrap ``decide`` to reject contrasts settled by one cluster when ``cluster=`` found any."""
    shared = getattr(model, "_shared_noise", None)
    if shared is None or not np.any(shared.silent):
        return decide
    return partial(_judged_contrast, decide, shared.alone, fit_intercept_centre(model, inference))


def _judged_contrast(
    decide, alone, centre, contrast, intercept=0.0, design_rows=False, **options
) -> bool:
    """Reject contrasts along the directions ``alone``; otherwise defer to ``decide``.

    ``intercept`` multiplies the intercept alongside slope columns centred on ``centre``. When
    ``design_rows=True``, ``contrast`` is a boolean column mask and any such column rejects it.
    """
    if design_rows:
        judged = not np.any(np.asarray(contrast, dtype=bool) & alone.moved[1:])
    else:
        public = contrast if centre is None else contrast + intercept * centre
        judged = alone.judges(public, intercept)
    return judged and (decide is None or decide(contrast, intercept, design_rows, **options))


def beside_held(model, decide, centre, penalized):
    """Wrap ``decide`` to reject contrasts moved by ``open_directions(model)``.

    When ``penalized`` certifies the fit (``penalized_fit_certified``), every contrast
    unmoved by ``open_directions`` is determined without deferring to ``decide``.
    """
    held = open_directions(model)
    if decide is None or held is None:
        return decide
    if penalized is not None and penalized_fit_certified(model, penalized):
        decide = None
    exact = len(model._solver_pirls_result().held_level_columns)
    return partial(_held_contrast_estimable, decide, held, exact, centre)


def _held_contrast_estimable(
    decide, held, exact, centre, contrast, intercept=0.0, design_rows=False, **options
) -> bool:
    """Reject contrasts moved by ``held``; otherwise defer to ``decide`` (or accept if ``None``)."""
    if design_rows:
        if np.any(np.asarray(contrast, dtype=bool) & held_direction_support(held)):
            return False
    elif held_direction_moves(held, contrast, intercept, centre, exact):
        return False
    return decide is None or decide(contrast, intercept, design_rows, **options)


def rank_intercept_centre(model, rank_info) -> NDArray:
    """The public column mean a dense fit's rank record was centred on, over the fitted coefficients.

    The record centres the solver's columns on ``mean_x``; the public columns sit
    ``_public_intercept_shift`` below them.
    """
    width = len(rank_info.mean_x)
    return rank_info.mean_x - _public_intercept_shift(model, model._groups, width)


def fit_intercept_centre(model, inference: dict) -> NDArray | None:
    """``build_coef_rows``' ``intercept_centre`` beside ``fit_contrast_estimable``, or ``None``.

    A structured fit's is its factor's column mean ``xtw / sum_w``, the mean its geometry
    reads (``_structured_contrast_estimable``), less the same shift to the public
    columns.  A fit with neither keeps the one beside its rebuilt rank, else ``None``.
    """
    if inference.get("structured_covariance"):
        factor = retained_linear_state(model).profiled_factor
        width = len(factor.xtw)
        return factor.xtw / factor.sum_w - _public_intercept_shift(model, model._groups, width)
    rank_info = model._solver_pirls_result().rank_info
    if rank_info is None:
        return inference.get("intercept_centre")
    return rank_intercept_centre(model, rank_info)


def _structured_contrast_estimable(
    inference: dict,
    state,
    contrast: NDArray,
    intercept: float = 0.0,
    design_rows: bool = False,
    shared: SharedDirections | None = None,
    group_columns: NDArray | None = None,
) -> bool:
    """Whether a structured fit's data determine ``contrast``, by its coefficient mask's rule.

    The mask's geometry (``fit_inference_info``) is formed again on the first contrast a
    reader asks about, and kept in ``inference``, the fit's inference record: it lives and
    is dropped with that record.  One saved before it kept the columns' mean decides no
    intercept, and is formed again from the retained factor.  ``intercept`` is
    ``RankInfo.is_estimable``'s, which the geometry decides with that mean
    (``BorderNullSpace.is_estimable``).  With ``design_rows``, ``contrast`` marks a term's
    coefficients and the answer is of its fitted function (``function_estimable``).
    Any zero-intercept contrast or term weighing a named near copy is non-estimable.
    """
    if not intercept and np.any(np.asarray(contrast)[inference.get("near_copies", [])]):
        return False
    factor = state.profiled_factor
    population = shared is not None and isinstance(factor, ProfiledSumToZeroTreeFactor)
    decision = _structured_decision(inference, state, population)
    if design_rows:
        if isinstance(decision, BorderNullSpace):
            return decision.function_estimable(
                np.asarray(contrast, dtype=bool), shared=shared, group_columns=group_columns
            )
        return decision.function_estimable(np.asarray(contrast, dtype=bool), shared=shared)
    if isinstance(decision, RankDecomposition):
        return decision.is_estimable(contrast, abs(intercept) / math.sqrt(factor.sum_w))
    return decision.is_estimable(contrast, intercept)


def _structured_decision(inference: dict, state, population: bool):
    """The structured geometry ``_structured_contrast_estimable`` decides with, formed and kept
    in ``inference`` on first use: the population curves' with ``population``."""
    factor = state.profiled_factor
    key = "population_estimability" if population else "contrast_estimability"
    decision = inference.get(key)
    if decision is None or (isinstance(decision, BorderNullSpace) and decision.centre is None):
        decision = (
            factor.border_estimability(state.centered_data_operator, all_slopes=population)
            if isinstance(factor, ProfiledSumToZeroTreeFactor)
            else centered_operator_contrast_estimability(
                state.centered_data_operator, factor.xtw / factor.sum_w
            )
        )
        inference[key] = decision
    return decision


def fit_data_contrast_estimable(model):
    """``fit_contrast_estimable`` on the fit's inference record, over data alone, or ``None``.

    It decides each contrast and intercept weight as that decider does, and holds neither
    the model nor anything that reads it, so a result keeps the fit's decisions past a
    refit, a copy, a pickle or the model's release.  A dense fit's is its rank record's data
    rank on the columns it selected (``estimability_only``), a structured fit's its resolved
    geometry, and one without a record the decider of the data rank it rebuilt.
    """
    from superglm.inference.metrics import _active_contrast_estimable

    inference = model._fit_inference_info
    rank_info = model._solver_pirls_result().rank_info
    if inference.get("structured_covariance"):
        state = retained_linear_state(model)
        decision = _structured_decision(inference, state, population=False)
        if isinstance(decision, BorderNullSpace):
            decide = decision.is_estimable
        else:
            columns, sum_w = np.arange(decision.width), state.profiled_factor.sum_w
            decide = partial(_active_contrast_estimable, decision, columns, sum_w=sum_w)
    elif rank_info is None:
        decide = inference.get("contrast_estimable")
    else:
        data_rank, columns = rank_info.data.estimability_only(), rank_info.selected_columns
        decide = partial(_active_contrast_estimable, data_rank, columns, sum_w=rank_info.sum_w)
    return _where_clusters_judge(model, decide, inference)


def refit_shows_every_standard_error(model, penalized=None) -> bool:
    """Whether ``model`` was saved before fits recorded the rule, and a fit today would be certified.

    ``penalized`` is the decomposition the mask in hand was decided on, the fit's own when
    omitted.  Only such a saved record keeps blanks a refit would show, so every other record
    answers ``False`` without reading a decomposition.
    """
    record = _fit_record(model)
    if getattr(record, "standard_error_mask", "penalized") != "data":
        return False
    if penalized is None:
        penalized = _fit_decomposition(record)
    return penalized is not None and penalized_fit_certified(model, penalized)


def saved_standard_error_note(model, mask: NDArray, refit_shows: bool | None = None) -> str | None:
    """A summary's line for a saved model whose blank standard errors a refit would show.

    ``refit_shows`` is ``refit_shows_every_standard_error`` on the decomposition ``mask`` was
    decided on, read here from the fit's own when omitted.
    """
    blank = int(np.size(mask) - np.count_nonzero(mask))
    if not blank:
        return None
    if refit_shows is None:
        refit_shows = refit_shows_every_standard_error(model)
    if not refit_shows:
        return None
    subject, them = (
        ("1 standard error is", "it") if blank == 1 else (f"{blank} standard errors are", "them")
    )
    return (
        f"{subject} blank because this model was saved by an earlier superglm, which showed only "
        f"those the data alone determine. Refit the model to show {them}."
    )


def _structured_small_data_factor(operator: CenteredBlockOperator) -> MappedColumnFactor:
    """Store the exact centered dense-small Gram factor on mapped columns."""
    raw = operator.raw
    small_indices = np.asarray(raw.small_indices, dtype=np.intp)
    if not len(small_indices):
        return MappedColumnFactor(np.empty((0, 0)), small_indices, operator.shape[0])
    cross = operator.cross[small_indices]
    center = operator.center[small_indices]
    data_gram = (
        raw.A
        - np.outer(cross, center)
        - np.outer(center, cross)
        + operator.total * np.outer(center, center)
    )
    return MappedColumnFactor(factor_from_gram(data_gram), small_indices, operator.shape[0])


def _structured_own_influence(state: StructuredLinearSystemState, columns: slice) -> NDArray:
    """Return the own influence block ``F_tt`` for a structured fit whose ``R_a`` omits cross-level moments."""
    own = np.zeros((state.profiled_factor.shape[0], columns.stop - columns.start))
    own[columns] = np.eye(own.shape[1])
    return state.profiled_factor.solve(own).T @ state.centered_data_operator.matvec(own)


def fit_inference_info(model):
    """Return coefficient-space inference quantities for ``model.summary()``.

    Forms the working weights W and per-group Gram blocks rather than the
    n×p active design, so ``model.summary()`` is O(n + p³).

    Returns a dict with:
        W : (n,) working weights
        XtWX_inv : (p_active, p_active) = (X'WX + S)^{-1}
        XtWX_inv_aug : (p_active+1, p_active+1) augmented inverse incl. intercept
        active_groups : list of GroupSlice re-indexed to active columns
        R_a : rectangular factor whose Gram is the required centred X'WX block
        edf : per-coefficient EDF vector
        edf1 : Wood's alternative EDF vector
        slope_edf : total slope EDF incl. held levels; absent on structured, SCOP and empty
            fits (sum ``edf``)
        edf_rounding : rounding error in ``slope_edf``; absent on structured, SCOP and empty
            fits (structured fits carry theirs on ``PIRLSResult.edf_rounding``)
        group_edf_map : per-group summed EDF dict
    """
    info = _free_inference_info(model)
    if getattr(model._solver_pirls_result(), "held_level_repeats", None) is not None:
        count_held_levels(model, info)
    info["group_edf_map"] = reported_edf(info["active_groups"], info["group_edf_map"])
    shared = getattr(model, "_shared_noise", None)
    if shared is not None and np.any(shared.silent):
        info["coefficient_estimable"] = (
            np.asarray(info["coefficient_estimable"], dtype=bool) & ~shared.silent[1:]
        )
    return info


def count_held_levels(model, info) -> None:
    """Add the fit's held-column EDF contributions (``held_level_edf``) to ``info`` in place."""
    result, names = model._solver_pirls_result(), {group.name for group in info["active_groups"]}
    active = [j for g in model._groups if g.name in names for j in range(g.start, g.end)]
    free = np.zeros(len(result.beta))
    free[active] = info["edf"]
    share = held_level_edf(result, free)[active]
    info["edf"], info["edf1"] = info["edf"] + share, info["edf1"] + share
    if "slope_edf" in info:
        info["slope_edf"] += float(share.sum())
    for group in info["active_groups"]:
        info["group_edf_map"][group.name] += float(share[group.sl].sum())


def _free_inference_info(model):
    """Compute ``fit_inference_info`` from the free design's rank record (held columns have EDF 0)."""
    solver = model._solver_pirls_result()
    # first: a retired state without its design raises the refit message here
    linear_state = retained_linear_state(model)
    W = _solver_space_working_weights(model)
    scop_inference = getattr(solver, "scop_inference", None)
    if scop_inference is not None:
        rank_info = solver.rank_info
        if rank_info is not None:
            X_active, active_groups = _rank_active_state(model, rank_info)
            selected = np.asarray(rank_info.selected_columns, dtype=np.intp)
        else:
            X_active, active_groups, selected = _grouped_active_state(
                model,
                {group.name for group in model._groups},
            )
        inverse = np.asarray(scop_inference.coefficient_inverse)[np.ix_(selected, selected)]
        augmented_indices = np.concatenate(([0], selected + 1))
        augmented = np.asarray(scop_inference.augmented_inverse)[
            np.ix_(augmented_indices, augmented_indices)
        ]
        augmented = _public_augmented_covariance(model, augmented, active_groups)
        edf = np.asarray(scop_inference.feature_edf)[selected].copy()
        edf1 = np.asarray(scop_inference.feature_edf1)[selected].copy()
        # The fit's Gram, when the SCOP solve left one at these weights; either
        # way the record holds none afterwards.
        data_gram = None if rank_info is None else rank_info.take_data_gram(W)
        if X_active.p == 0:
            R_a = np.empty((0, 0))
        else:
            if data_gram is None:
                data_gram = _rank_centered_data_gram(X_active, W)
            R_a = factor_from_gram(data_gram)
        return {
            "W": W,
            "XtWX_inv": inverse,
            "XtWX_inv_aug": augmented,
            "active_groups": active_groups,
            "R_a": R_a,
            "edf": edf,
            "edf1": edf1,
            "group_edf_map": dict(scop_inference.group_edf),
            "coefficient_estimable": _record_coefficient_mask(model),
        }
    if isinstance(linear_state, StructuredLinearSystemState):
        inverse, augmented, active_groups = _structured_covariance_state(
            model,
            linear_state,
        )
        edf = linear_state.profiled_factor.inverse_operator_diagonal(
            linear_state.centered_data_operator,
        )
        edf[np.abs(edf) < 100.0 * np.finfo(float).eps] = 0.0
        edf1 = 2.0 * edf - linear_state.profiled_factor.inverse_operator_square_diagonal(
            linear_state.centered_data_operator,
        )
        group_edf_map = {group.name: float(np.sum(edf[group.sl])) for group in active_groups}
        return {
            "W": W,
            "XtWX_inv": inverse,
            "XtWX_inv_aug": augmented,
            "active_groups": active_groups,
            "closed_influence": {
                group.name: _structured_own_influence(linear_state, group.sl)
                for group in active_groups
                if closes(model._specs, model._interaction_specs, group.feature_name)
            },
            "R_a": _structured_small_data_factor(linear_state.centered_data_operator),
            "edf": edf,
            "edf1": edf1,
            "group_edf_map": group_edf_map,
            "coefficient_estimable": _record_coefficient_mask(model),
            "near_copies": _near_copies(model),
            "structured_covariance": True,
        }
    if solver.rank_info is not None:
        rank_info = solver.rank_info
        X_active, active_groups = _rank_active_state(model, rank_info)
        inverse = rank_info.coefficient_inverse()
        augmented = _rank_augmented_covariance(model, rank_info, active_groups)
        # The fit formed this Gram to decide the data rank, at the weights it
        # ended on; only a record without it forms the Gram again.
        data_gram = rank_info.take_data_gram(W)
        if X_active.shape[1] == 0:
            return {
                "W": W,
                "XtWX_inv": inverse,
                "XtWX_inv_aug": augmented,
                "active_groups": active_groups,
                "R_a": np.empty((0, 0)),
                "edf": np.array([]),
                "edf1": np.array([]),
                "group_edf_map": dict(rank_info.group_edf),
                "coefficient_estimable": _record_coefficient_mask(model),
            }
        if data_gram is None:
            data_gram = _rank_centered_data_gram(X_active, W)
        edf = rank_info.feature_edf[rank_info.selected_columns].copy()
        edf1 = _rank_edf1(rank_info, data_gram, edf)
        R_a = factor_from_gram(data_gram)
        return {
            "W": W,
            "XtWX_inv": inverse,
            "XtWX_inv_aug": augmented,
            "active_groups": active_groups,
            "R_a": R_a,
            "edf": edf,
            "edf1": edf1,
            "slope_edf": np.sum(edf) if rank_info.slope_edf is None else rank_info.slope_edf,
            "edf_rounding": rank_info.edf_rounding,
            "group_edf_map": dict(rank_info.group_edf),
            "coefficient_estimable": _record_coefficient_mask(model),
        }

    (
        X_active,
        active_groups,
        inverse,
        augmented,
        data_gram,
        profile_inverse,
        influence,
        data_rank,
    ) = _legacy_active_state(model, solver, W)
    if X_active.p == 0:
        return {
            "W": W,
            "XtWX_inv": inverse,
            "XtWX_inv_aug": augmented,
            "active_groups": active_groups,
            "R_a": np.empty((0, 0)),
            "edf": np.array([]),
            "edf1": np.array([]),
            "group_edf_map": {},
            "coefficient_estimable": np.zeros(len(solver.beta), dtype=bool),
        }

    edf, edf1, slope_edf, edf_rounding = influence()
    if edf1 is None:
        edf1 = 2.0 * edf - diagonal_of_square(profile_inverse @ data_gram)

    R_a = factor_from_gram(data_gram)

    group_edf_map: dict[str, float] = {}
    for ag in active_groups:
        group_edf_map[ag.name] = float(np.sum(edf[ag.sl]))
    coefficient_estimable = np.zeros(len(solver.beta), dtype=bool)
    active_estimable = data_rank.coefficient_estimable()
    original_by_name = {group.name: group for group in model._groups}
    for active_group in active_groups:
        coefficient_estimable[original_by_name[active_group.name].sl] = active_estimable[
            active_group.sl
        ]

    inference = {
        "W": W,
        "XtWX_inv": inverse,
        "XtWX_inv_aug": augmented,
        "active_groups": active_groups,
        "R_a": R_a,
        "edf": edf,
        "edf1": edf1,
        "slope_edf": slope_edf,
        "edf_rounding": edf_rounding,
        "group_edf_map": group_edf_map,
        "coefficient_estimable": coefficient_estimable,
    }
    if not np.all(coefficient_estimable):
        # The data rank the mask was read from decides each contrast the mask leaves open;
        # the intercept's is centred on the columns' weighted mean, in public columns.
        from superglm.inference.metrics import _active_centre, _contrast_estimability

        width, sum_w = len(solver.beta), float(np.sum(W, dtype=np.float64))
        inference["contrast_estimable"] = _contrast_estimability(
            data_rank, model._groups, active_groups, width, sum_w
        )
        shift = _public_intercept_shift(model, active_groups, X_active.p)
        inference["intercept_centre"] = _active_centre(
            X_active.rmatvec(W), W, model._groups, active_groups, width, shift
        )
    return inference


def group_edf(model) -> dict[str, float] | None:
    """Per-group effective degrees of freedom via F = (X'WX+S)^{-1} X'WX."""
    if model._dm is None or model._result is None:
        return None
    return cast(dict[str, float] | None, model._fit_inference_info["group_edf_map"])
