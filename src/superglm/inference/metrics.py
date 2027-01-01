"""Comprehensive GLM diagnostics: information criteria, residuals, influence."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import cache, cached_property, partial
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import scipy.linalg
import scipy.spatial
from numpy.typing import NDArray

from superglm._count_lattice import negative_binomial_tail
from superglm._quantile_tails import LOG_LEAST_TAIL, drawn_log_tails, normal_scores
from superglm._roundoff import UNIT_ROUNDOFF
from superglm._tweedie import _compound_survival
from superglm._weight_units import (
    dispersion_standard_deviation,
    likelihood_scale,
    scale_penalties,
    scaled_standard_errors,
    solved_weights,
    solver_dispersion,
    unit_log_likelihood,
)
from superglm.diagnostics.separation import left_out_notes
from superglm.distributions import nothing_claimed
from superglm.features.missing import without_level
from superglm.features.points import curve_grid
from superglm.group_matrix import DesignMatrix
from superglm.inference._metrics_design import (
    EvaluationDesign,
    MetricsDesign,
    ProjectedDesign,
    augmented_row_quadratic_forms,
    factor_from_gram,
    iter_dense_chunks,
    quadratic_form_diagonal,
    weighted_center,
    weighted_moments,
)
from superglm.inference.coef_tables import (  # noqa: F401
    build_basis_detail,
    build_coef_rows,
    rule_reach_record,
    term_test_bases,
)
from superglm.inference.covariance import (  # noqa: F401
    _active_penalty_matrix,
    _active_penalty_root,
    _second_diff_penalty,
    augmented_group_diagonal,
    covariance_selected_block,
    covariance_selected_diagonal,
    covariance_slope_view,
)
from superglm.inference.information import (
    CountedParameters,
    counted_parameters,
    ebic_term,
    information_criteria,
)
from superglm.inference.summary import ModelSummary, _CoefRow
from superglm.model.fit_state import fitted_lambda2, fitted_penalty, given_weights
from superglm.model.retired_state import retained_linear_state
from superglm.model.state_ops import (
    _grouped_active_state,
    _public_augmented_covariance,
    _public_intercept_shift,
    _rank_active_state,
    _rank_augmented_covariance,
    _solver_space_working_weights,
    beside_held,
    fit_contrast_estimable,
    fit_intercept_centre,
    rank_intercept_centre,
    rank_standard_error_mask,
    refit_shows_every_standard_error,
    saved_standard_error_note,
    standard_error_mask,
    unscaled_covariance,
    with_group_part,
)
from superglm.penalties.base import selection_shrunk_group_names
from superglm.profiling._reporting import (
    cached_tweedie_profile_ci,
    reported_size,
)
from superglm.solvers.centered_system import (
    chunked_projected_factor,
    grouped_projected_factor,
    grouped_structural_nulls,
    penalty_factor,
    weighted_mean_pair,
)
from superglm.solvers.clip_rows import (
    HeldRows,
    exported_information,
    held_likelihood_rows,
    on_likelihood_rows,
    unheld_weights,
    weighted_deviance_sum,
)
from superglm.solvers.dispersion import likelihood_scale_method, scale_method, training_divisor
from superglm.solvers.mode_score import corrected_two_pass_pair
from superglm.solvers.rank import (
    RankDecomposition,
    SharedDirections,
    decide_data_rank,
    decompose_factor,
    decompose_gram,
    decompose_gram_if_authoritative,
    diagonal_of_square,
    face_pseudo_inverse,
    influence_diagonals,
    influence_on_face,
    selected_group_name_set,
    streamed_weighted_factor,
)
from superglm.solvers.working_rows import fisher_working_weights, pearson_chi2
from superglm.types import GroupSlice

if TYPE_CHECKING:
    from superglm._frame import EagerFrame, FrameLike
    from superglm.model import SuperGLM


def _active_feature_columns(
    feature_name: str,
    groups: list[GroupSlice],
    active_subs: list[GroupSlice],
) -> NDArray:
    return np.concatenate(
        [
            np.arange(group.start, group.end) - groups[0].start
            for group in groups
            if any(
                active_group.feature_name == feature_name and active_group.name == group.name
                for active_group in active_subs
            )
        ]
    )


def _selected_group_state(
    result,
    groups: list[GroupSlice],
    *,
    penalty=None,
) -> tuple[NDArray, list[GroupSlice]]:
    """Return selected original columns and compact active-group slices."""
    selected_names = selected_group_name_set(result, groups, penalty=penalty)
    selected_columns: list[int] = []
    active_groups: list[GroupSlice] = []
    column = 0
    for group in groups:
        if group.name not in selected_names:
            continue
        selected_columns.extend(range(group.start, group.end))
        active_groups.append(replace(group, start=column, end=column + group.size))
        column += group.size
    selected_columns_array = np.asarray(selected_columns, dtype=np.intp)
    rank_info = getattr(result, "rank_info", None)
    if rank_info is not None and not np.array_equal(
        selected_columns_array,
        np.asarray(rank_info.selected_columns, dtype=np.intp),
    ):
        raise ValueError("rank metadata selected columns do not match active groups")
    return selected_columns_array, active_groups


def _profiled_augmented_covariance(
    data_gram: NDArray,
    penalty: NDArray,
    xtw1: NDArray,
    sum_w: float,
    *,
    profiled_inverse: NDArray | None = None,
) -> NDArray:
    """Invert after profiling the intercept, then map back to raw coordinates.

    ``profiled_inverse`` is the profiled slopes' inverse when the caller has it
    (``ModelMetrics._covariance_profiled_inverse``); else ``D + S`` is decomposed here.
    """
    if profiled_inverse is None:
        profiled_inverse = decompose_gram(data_gram + penalty).pseudo_inverse()
    mean_x = xtw1 / sum_w
    intercept_cross = -(profiled_inverse @ mean_x)
    augmented = np.empty((len(xtw1) + 1, len(xtw1) + 1), dtype=np.float64)
    augmented[0, 0] = 1.0 / sum_w + float(mean_x @ profiled_inverse @ mean_x)
    augmented[0, 1:] = intercept_cross
    augmented[1:, 0] = intercept_cross
    augmented[1:, 1:] = profiled_inverse
    return augmented


def _centre_pair(design: MetricsDesign, W: NDArray) -> tuple[NDArray, NDArray | None]:
    """``(hi, lo)``: the working-weighted column means as an exact pair, for row centring.

    A grouped design pairs its ``DenseGroupMatrix`` columns
    (``centered_system.weighted_mean_pair``); an evaluated design's columns
    are all dense blocks, so each is paired (``corrected_two_pass_pair``).
    About the one-float ``X'W1 / sum W`` a column at an offset rounds at ``u
    |c|`` in every row: two Numeric columns at 1e16 aliased in the fit read
    rank 2 and finite standard errors in ``metrics()``.
    """
    W = np.asarray(W, dtype=np.float64)
    sum_w = float(np.sum(W))
    if isinstance(design, DesignMatrix):
        _, hi, lo = weighted_mean_pair(design, W, sum_w)
        return hi, lo
    return corrected_two_pass_pair(
        lambda: iter_dense_chunks(design), W, sum_w, int(design.shape[1])
    )


def _certified_data_rank(
    design: MetricsDesign,
    W: NDArray,
    data_gram: NDArray,
    xtw1: NDArray,
    penalty: NDArray,
):
    """Certify ambiguous centered data geometry with observation rows.

    The fit's own route (``rank.decide_data_rank``): the Gram when it
    certifies itself, else its grey subspace, a pass over the rows projected
    onto the directions the Gram cannot resolve, else the full factor.
    Unpenalized, the data rank is also the profiled Hessian's, whose
    pseudo-inverse is the covariance (``_certified_profile_rank``), so the
    full factor decides it, as in the fit.
    """
    centre: list = []

    def centre_pair() -> tuple[NDArray, NDArray | None]:
        if not centre:
            centre.extend(_centre_pair(design, W))
        return centre[0], centre[1]

    def factor() -> RankDecomposition:
        center, center_lo = centre_pair()
        return decompose_factor(
            streamed_weighted_factor(
                iter_dense_chunks(design), W, center=center, center_lo=center_lo
            )
        )

    def project(basis: NDArray):
        center, center_lo = centre_pair()
        if isinstance(design, DesignMatrix):
            return grouped_projected_factor(design, W, basis, center=center, center_lo=center_lo)
        return chunked_projected_factor(
            lambda: iter_dense_chunks(design),
            int(design.shape[0]),
            W,
            basis,
            center=center,
            center_lo=center_lo,
        )

    def structural():
        if not isinstance(design, DesignMatrix):
            return []
        center, center_lo = centre_pair()
        return grouped_structural_nulls(design, W, center=center, center_lo=center_lo)

    rows = int(design.shape[0])
    return decide_data_rank(
        data_gram,
        factor,
        project=project,
        structural=structural,
        # a grouped design's Gram is the fit's (``build_centered_system``);
        # chunked moments also merge one co-moment per chunk, at most ``n``
        rows=rows if isinstance(design, DesignMatrix) else 2 * rows,
        psd_by_construction=True,
        certify=not np.any(penalty),
    )


def _centred_rows(design: MetricsDesign, W: NDArray) -> NDArray:
    """Return the compact QR factor ``R`` of ``W``-weighted rows centred on their means.

    Centres rows on the error-free working-weighted mean pair from :func:`_centre_pair`, so
    ``R'R`` is the centred data Gram (``D``, or ``Z'DZ`` for a :class:`ProjectedDesign`).
    """
    center, center_lo = _centre_pair(design, W)
    return streamed_weighted_factor(
        iter_dense_chunks(design), W, center=center, center_lo=center_lo
    )


def _face_influence(profile: tuple, root: NDArray, W: NDArray, scale: NDArray):
    """Return :class:`Influence` on an active constraint face for a re-formed face profile.

    ``profile`` is ``(rows, face, decomposition, data_gram)`` from
    ``ModelMetrics._reformed_ranks``, with full-coordinate quadratic penalty root ``root``
    (``P'P = S``), working weights ``W`` and full-coordinate column scale ``scale``
    (``sqrt(diag(D + S))``). Projects ``root`` onto the face and calls :func:`influence_on_face`
    with lazy projected rows from :func:`_centred_rows`. Evaluated while re-forming covariance
    so ``ModelMetrics`` stores no unpicklable closure.
    """
    rows, face, decomposition, data_gram = profile
    projected = root @ face
    return influence_on_face(
        decomposition,
        data_gram,
        projected.T @ projected,
        face,
        len(W),
        partial(_centred_rows, rows, W),
        lambda: root,
        scale,
    )


def _penalized_factor(
    design: MetricsDesign,
    W: NDArray,
    penalty: NDArray,
    *,
    centred: bool = False,
    root: NDArray | None = None,
) -> NDArray:
    """``[sqrt(W) X; P]`` with ``P'P = S``, its rows centred on the weighted mean when ``centred``.

    ``P`` is ``root`` when given, else ``penalty_factor(S)``.
    """
    center, center_lo = _centre_pair(design, W) if centred else (None, None)
    factor = streamed_weighted_factor(
        iter_dense_chunks(design),
        W,
        center=center,
        center_lo=center_lo,
    )
    smooth_factor = penalty_factor(penalty) if root is None else root
    if smooth_factor.shape[0]:
        factor = np.vstack((factor, smooth_factor))
    return factor


def _certified_coefficient_rank(
    design: MetricsDesign,
    W: NDArray,
    raw_gram: NDArray,
    penalty: NDArray,
    *,
    root: NDArray | None = None,
):
    """Certify ambiguous raw penalized geometry with observation rows."""
    decomposition = decompose_gram_if_authoritative(raw_gram + penalty, psd_by_construction=True)
    if decomposition is not None:
        return decomposition
    return decompose_factor(_penalized_factor(design, W, penalty, root=root))


def _certified_profile_rank(
    design: MetricsDesign,
    W: NDArray,
    data_gram: NDArray,
    xtw1: NDArray,
    penalty: NDArray,
    data_rank,
    *,
    root: NDArray | None = None,
):
    """Return the certified centered Hessian decomposition for covariance."""
    if not np.any(penalty):
        return data_rank
    decomposition = decompose_gram_if_authoritative(data_gram + penalty, psd_by_construction=True)
    if decomposition is not None:
        return decomposition
    return decompose_factor(_penalized_factor(design, W, penalty, centred=True, root=root))


def _face_ranks(design: MetricsDesign, W: NDArray, root: NDArray, face: NDArray):
    """``Z'(X'WX + S)Z`` and ``Z'(D + S)Z`` decomposed from the rows projected on the face ``Z``.

    Returns the projected rows, their centred Gram ``Z'DZ`` and the two decompositions, for
    ``face_pseudo_inverse``, each certified as the unconstrained one is. Rows are projected
    before any product (``ProjectedDesign``): ``Z' M Z`` from the full Gram carries ``u`` times
    the curvature off the face, which no factorization detects while it stays definite. The
    face penalty is ``(PZ)'(PZ)`` from the stacked root ``P'P = S`` (``_active_penalty_root``),
    PSD and the penalty's factor: ``Z'SZ`` formed directly cancels to rounding of either sign in
    the null space, and a root of the summed ``S`` loses a term below rounding of another.
    """
    rows = ProjectedDesign(design, face)
    raw_gram, xtw1, data_gram = weighted_moments(rows, W)
    projected_penalty = root @ face
    face_penalty = projected_penalty.T @ projected_penalty
    face_penalty = 0.5 * face_penalty + 0.5 * face_penalty.T
    coefficient = _certified_coefficient_rank(
        rows, W, raw_gram, face_penalty, root=projected_penalty
    )
    data_rank = (
        None
        if np.any(face_penalty)
        else _certified_data_rank(rows, W, data_gram, xtw1, face_penalty)
    )
    profile = _certified_profile_rank(
        rows, W, data_gram, xtw1, face_penalty, data_rank, root=projected_penalty
    )
    return rows, data_gram, coefficient, profile


def _coefficient_estimability(
    data_rank,
    groups: list[GroupSlice],
    active_groups: list[GroupSlice],
    width: int,
) -> NDArray:
    """Map active-data rank estimability back to full fitted coordinates."""
    estimable = np.zeros(width, dtype=bool)
    original_by_name = {group.name: group for group in groups}
    active_estimable = data_rank.coefficient_estimable()
    for active_group in active_groups:
        original = original_by_name[active_group.name]
        estimable[original.sl] = active_estimable[active_group.sl]
    return estimable


def _contrast_estimability(
    data_rank,
    groups: list[GroupSlice],
    active_groups: list[GroupSlice],
    width: int,
    sum_w: float,
):
    """``data_rank.is_estimable`` read on a contrast over the full fitted coordinates.

    A contrast that weighs an inactive coefficient is not determined, as
    ``_coefficient_estimability`` leaves those coefficients blank.  The reader lives as
    long as the metrics object and is pickled with it: a ``partial`` of a module
    function, over only the null-space part of ``data_rank`` and the weight total
    ``sum_w`` it was centred with.
    """
    original_by_name = {group.name: group for group in groups}
    columns = np.empty(sum(group.size for group in active_groups), dtype=np.intp)
    for active_group in active_groups:
        columns[active_group.sl] = np.arange(width)[original_by_name[active_group.name].sl]
    return partial(_active_contrast_estimable, data_rank.estimability_only(), columns, sum_w=sum_w)


def _active_centre(
    XtW1: NDArray,
    W: NDArray,
    groups: list[GroupSlice],
    active_groups: list[GroupSlice],
    width: int,
    shift: NDArray | None = None,
) -> NDArray:
    """The weighted mean ``X'W1 / sum(W)`` of the active columns less ``shift``, over the
    full fitted coordinates, zero on the inactive ones: ``build_coef_rows``' ``intercept_centre``.
    """
    total = float(np.sum(W))
    mean = np.asarray(XtW1, dtype=np.float64) / total if total > 0.0 else np.zeros(len(XtW1))
    if shift is not None:
        mean = mean - shift
    original_by_name = {group.name: group for group in groups}
    centre = np.zeros(width)
    for active_group in active_groups:
        centre[original_by_name[active_group.name].sl] = mean[active_group.sl]
    return centre


def _active_contrast_estimable(
    data_rank,
    columns: NDArray,
    contrast: NDArray,
    intercept: float = 0.0,
    design_rows: bool = False,
    sum_w=None,
    shared: SharedDirections | None = None,
    group_columns: NDArray | None = None,
) -> bool:
    """Whether ``data_rank`` determines ``contrast``, whose active coordinates sit at ``columns``.

    ``intercept`` and ``design_rows`` are ``RankInfo.is_estimable``'s; a reader saved
    without ``sum_w`` decides the contrast alone.
    """
    if design_rows:
        return bool(
            data_rank.function_estimable(
                np.asarray(contrast, dtype=bool)[columns],
                shared=None if shared is None else shared[columns],
            )
        )
    outside = np.ones(len(contrast), dtype=bool)
    outside[columns] = False
    if np.any(contrast[outside] != 0.0):
        return False
    determined = 0.0 if sum_w is None else abs(intercept) / math.sqrt(sum_w)
    return bool(data_rank.is_estimable(contrast[columns], determined))


def _requires_wood_inference(model, active_groups: list[GroupSlice]) -> bool:
    """Whether active summary rows contain a smooth term requiring Wood's test."""
    from superglm.features.interaction import SplineCategorical, TensorInteraction
    from superglm.features.ordered_categorical import OrderedCategorical
    from superglm.features.spline import _SplineBase

    active_names = {group.name for group in active_groups}
    for group in model._groups:
        if group.name not in active_names:
            continue
        spec = model._specs.get(group.feature_name) or model._interaction_specs.get(
            group.feature_name
        )
        if isinstance(spec, _SplineBase) and group.subgroup_type != "linear":
            return True
        # A Piecewise/Polynomial inner basis is an unpenalized parametric
        # block: its test is a plain Wald chi-square, never Wood's smooth
        # test, so it must not trigger the smooth-inference machinery.
        if isinstance(spec, OrderedCategorical) and spec.basis_kind == "spline":
            return True
        if isinstance(spec, SplineCategorical | TensorInteraction):
            return True
    return False


def _keeps_constrained_covariance(result) -> bool:
    """Whether leverage and degrees of freedom must retain a fit's restrictions.

    A QP fit whose shape rows bind records its active face on its rank record
    (``RankInfo.face``, from the rows ``irls_direct._binding_rows`` reads as
    binding at the fit).  Its leverage and degrees of freedom are the
    equality-constrained fit's on that face, so the training rows, recognised
    by content, read the fit's own record, and other rows re-form them on that
    face.  Its covariance holds no row (``RankInfo.covariance_inverse``).
    """
    if (
        getattr(result, "held_level_columns", ())
        or getattr(result, "scop_inference", None) is not None
    ):
        return True
    rank_info = getattr(result, "rank_info", None)
    return rank_info is not None and getattr(rank_info, "face", None) is not None


def _point_mass_pit(y: NDArray, mu: NDArray, rng: np.random.Generator) -> NDArray:
    """The randomised PIT of ``y`` under the point mass at ``mu``: uniform on ``[F(y-), F(y)]``.

    Dunn and Smyth (1996, *JCGS* 5(3), 236-244) draw a response's PIT uniformly from its
    distribution function's jump. At a point mass the jump is ``[0, 1]`` where ``y`` is ``mu``,
    and the PIT is 0 below the mean and 1 above it. A response within ``64 u`` of the two
    values' size is the mean, so a fitted mean an ulp from its response reads as tied.
    """
    tied = np.abs(y - mu) <= 64.0 * UNIT_ROUNDOFF * np.abs(y) + 64.0 * UNIT_ROUNDOFF * np.abs(mu)
    lower = np.where(tied | (y < mu), 0.0, 1.0)
    upper = np.where(tied | (y > mu), 1.0, 0.0)
    return rng.uniform(lower, upper)


#: A GLM quantile residual reads ``Phi^-1`` of its PIT inside ``[_PIT_CLIP, 1 - _PIT_CLIP]``
#: and its log tails outside it.
_PIT_CLIP = 1e-10


def _large_shape_gamma_rows(probability, shape, log_ratio, *, upper=False):
    """Overwrite ``P(a, x)`` (``Q(a, x)`` with ``upper``) where the gamma shape ``a`` is large.

    ``probability`` holds SciPy's values; ``log_ratio`` is ``log(x / a)``.
    Above :data:`LARGE_GAMMA_SHAPE` SciPy sums the series of ``P`` for at most
    2,000 terms, too few more than 4.5 standard deviations below the mean from
    shape about 1e6, so those rows read the generalised gamma log tail at
    ``Q = a**-0.5``, as ``GammaLS``'s CDF does. Other rows keep SciPy's values,
    as do rows whose shape overflowed (a prior weight past the float64 range),
    where SciPy's value is the saturated one.
    """
    from superglm.distributional.kernels.generalized_gamma import (
        LARGE_GAMMA_SHAPE,
        log_tail_cdf,
    )

    large = np.isfinite(shape) & (shape > LARGE_GAMMA_SHAPE)
    if np.any(large):
        root = np.sqrt(shape[large])
        probability[large] = log_tail_cdf(root * log_ratio[large], 1.0 / root, upper=upper)
    return probability


def training_leverage(model) -> NDArray:
    """Return per-row leverages on the model's retained training rows.

    When ``_fit_mu`` is absent, the fitted mean is rebuilt in solver
    coordinates to match ``model._dm``. Leverage does not depend on observed
    responses, so ``mu`` stands in for ``y`` with the weight-contract check
    skipped.
    """
    from superglm.solvers.mode_score import linear_predictor

    mu, rows = model._fit_mu, dict(sample_weight=model._fit_weights, offset=model._fit_offset)
    if mu is None:
        solved = model._solver_pirls_result()
        mu = model._link.inverse(linear_predictor(model._dm, solved, model._fit_offset))
    checked = dict(_fit_data_matches=True, _contract_checked=True)
    return ModelMetrics(model, y=mu, _mu=mu, **checked, **rows).leverage


class ModelMetrics:
    """Post-fit diagnostics for a SuperGLM model.

    Parameters
    ----------
    model : SuperGLM
        A fitted model.
    X : pandas or eager Polars DataFrame, optional
        Feature matrix used for evaluation. Defaults to the training frame
        retained on ``model`` when omitted.
    y : array-like
        Observed response values aligned with ``X``.
    sample_weight : array-like, optional
        Non-negative observation weights aligned with ``X``, interpreted under
        the model's ``weight_semantics``. Defaults to ones.
    offset : array-like, optional
        Known link-scale offset aligned with ``X``. Defaults to zeros.

    Notes
    -----
    The fitted mean and linear predictor are the model's predictions on ``X``,
    the values ``predict`` returns, and the deviance, likelihoods, Pearson
    statistic and ``residuals()`` are computed from them. They do not depend
    on whether ``X``, ``y``, ``sample_weight`` and ``offset`` are the objects
    the model was fitted on: a discrete fit's own mean belongs to its binned
    design, which ``predict`` does not reproduce.  ``SuperGLM.summary``
    reports the fit's own statistics instead.  One kind of row is not read
    at ``predict``'s mean: a logit, probit or cloglog binomial row predicted
    outside the range the solver works in, which is 1e-7 to 1 - 1e-7, or to
    1 - 2e-7 under cloglog.  Where a row of positive weight out there
    contradicts its outcome, on these rows or at the end of the fit, every
    such row is read from the likelihood at its own linear predictor, and a
    loss float64 cannot hold is reported as infinite.  Where none does, they
    are read at the edge of that range, as the fit's own statistics read
    them: at most 4e-7 of deviance a unit of weight above the likelihood's.

    On the frame a model was fitted on, leverage and effective degrees of
    freedom come from the fit itself, and so do the standardized residuals
    and Cook's distance built on that leverage. Equal copies of that frame,
    or a pickled model, are recognised as the training rows only when the
    model holds level coefficients or keeps a structured or shape-constrained
    covariance. Otherwise leverage is re-formed on the rows passed, which for
    a discrete fit can differ slightly from its binned fit. For a fit whose
    shape constraints bind, the inverse re-formed for leverage and effective
    degrees of freedom is restricted to the subspace of coefficients left free
    by the binding constraints: with ``Z`` a basis of that subspace, it is
    ``Z (Z' (X' W X + S) Z)^+ Z'`` on the rows passed (and ``Z = I`` when no
    constraint binds). The covariance behind standard errors and intervals
    does not freeze binding constraints, because which constraints bind is
    itself estimated.
    """

    def __init__(
        self,
        model: SuperGLM,
        X=None,
        y=None,
        sample_weight=None,
        offset=None,
        *,
        _fit_data_matches: bool | None = None,
        _mu: NDArray | None = None,
        _contract_checked: bool = False,
    ):
        # Snapshot this fit's ``__dict__`` on a shell instance; refitting swaps
        # ``model.__dict__`` cleanly without mutating this fit's record.
        self._model = object.__new__(type(model))
        self._model.__dict__ = model.__dict__
        self._contract_checked = _contract_checked
        self._family = model._distribution
        self._link = model._link
        self._groups = model._groups
        self._dm = model._dm
        self._result = model.result
        fit_X = getattr(model, "_fit_X_ref", None)
        self._X = fit_X if X is None else X
        if offset is not None and self._X is not None:
            from superglm._frame import as_eager_frame
            from superglm.model.input_validation import check_offset_index

            check_offset_index(offset, as_eager_frame(self._X))
        same_fit_object = X is None or X is fit_X
        if _fit_data_matches is None:
            fit_data_guard = getattr(model, "_fit_data_guard", None)
            if fit_data_guard is None:
                _fit_data_matches = same_fit_object
            else:
                _fit_data_matches = bool(
                    same_fit_object
                    and fit_data_guard.matches(
                        self._X,
                        y,
                        sample_weight,
                        offset,
                        fit_weights=given_weights(model),
                        fit_offset=getattr(model, "_fit_offset", None),
                        own_frame=self._X is fit_X,
                    )
                )
        self._uses_fit_rows = bool(same_fit_object and _fit_data_matches)

        from superglm._utils import contract_weights
        from superglm.solvers.dispersion import model_weight_semantics

        self._weight_semantics = model_weight_semantics(model)
        self._y = np.asarray(y, dtype=np.float64)
        n = len(self._y)
        self._weights = contract_weights(
            sample_weight, n, family=self._family, weight_semantics=self._weight_semantics
        )
        self._offset = np.zeros(n) if offset is None else np.asarray(offset, dtype=np.float64)
        fitted, guard = (getattr(model, at, None) for at in ("_fit_weights", "_fit_geometry_guard"))
        if left_out_notes(model._interaction_specs) and np.shape(fitted) == (n,):
            kept, own = np.where(fitted == 0.0, 0.0, self._weights), self._X is fit_X
            if guard and guard.matches_training(
                self._X, self._y, kept, self._offset, own_frame=own
            ):
                # On the training rows, as the summary: without those the fit left out.
                self._weights = kept
        fit_offset = getattr(model, "_fit_offset", None)
        fit_offset_array = np.zeros(n) if fit_offset is None else np.asarray(fit_offset)
        self._uses_fit_design = bool(
            self._uses_fit_rows
            and self._offset.shape == fit_offset_array.shape
            and np.array_equal(self._offset, fit_offset_array)
        )
        fit_weights = getattr(model, "_fit_weights", None)
        geometry_guard = getattr(model, "_fit_geometry_guard", None)
        if self._dm is None and geometry_guard is not None:
            self._fit_geometry_matches = geometry_guard.matches(
                self._X,
                self._weights,
                self._offset,
                own_frame=self._X is fit_X,
            )
        else:
            # Equal copies of the training rows (after a pickle round trip) are recognised by a
            # content fingerprint of X, y, weights and offset. Only a fit whose metrics always read
            # its retained covariance or holds level coefficients then reads the fit design.
            keeps_fit_covariance = retained_linear_state(
                model
            ) is not None or _keeps_constrained_covariance(self._result)
            self._fit_geometry_matches = bool(
                self._uses_fit_design
                and fit_weights is not None
                and np.shape(fit_weights) == np.shape(self._weights)
                and np.array_equal(np.asarray(fit_weights), self._weights)
            ) or bool(
                keeps_fit_covariance
                and geometry_guard is not None
                and geometry_guard.matches_training(
                    self._X, self._y, self._weights, self._offset, own_frame=self._X is fit_X
                )
            )
        self._uses_compact_fit_inference = bool(
            (
                self._dm is None
                and "_fit_inference_info" in model.__dict__
                and self._fit_geometry_matches
            )
            or (retained_linear_state(model) is not None and self._fit_geometry_matches)
        )
        self._counted  # Capture eagerly in case the model is refitted before AIC is read.

        if _mu is not None:
            self._mu = _mu
        else:
            from superglm.model import base

            # ``predict``'s values without its warning: a library evaluation
            self._mu = base.predict_exact(model, self._X, offset=offset, warn=False)

        # Evaluation takes its own rows and weights, so the fit-time check does not cover it: a
        # holdout whose `w * y` is not integral would silently fabricate the log-likelihood and
        # quantile residuals. This also applies to unweighted holdouts (all-ones weights still
        # define a lattice). It runs after predict(), which validates the frame and offset, so
        # `-W error` surfaces those errors first; predict never looks at `y`, so check its length.
        if len(self._y) != len(self._mu):
            raise ValueError(
                f"y has {len(self._y)} rows but X predicts {len(self._mu)}; "
                "they must describe the same observations"
            )
        from superglm.model.base import disclose_capped_rows, require_priced_rows, score_rows

        require_priced_rows(model, self._mu, self._weights, "the deviance and likelihood")
        #: The capped-mean warning, which a cached instance repeats on every hit.
        self._capped_warning = None
        if _mu is None:
            # a binomial row past the solver's clip is read from the likelihood (``_held``)
            frame = cast("FrameLike | EagerFrame", self._X)  # validated by predict()
            self._capped_warning = disclose_capped_rows(
                model, frame, offset, self._mu, self._weights
            )
            self._mu, self.__dict__["_held"] = score_rows(
                model, frame, offset, self._y, self._weights, self._mu
            )

        # `explain_ops.metrics` sets `_contract_checked` when the caller passed the verified
        # training arrays: the fit already checked them, so do not report the condition twice.
        # Holdout rows were never checked, which is the case the check exists for.
        if not _contract_checked:
            from superglm.model.input_validation import check_weight_contract

            check_weight_contract(
                self._y,
                self._weights,
                self._family,
                self._weight_semantics,
            )

    @cached_property
    def _fit_working_weights(self) -> NDArray:
        """Working weights represented by the retained fitted-rank state."""
        return _solver_space_working_weights(self._model)

    def _working_weights_match_fit(self, working_weights: NDArray) -> bool:
        """Whether fitted rank/covariance factors are valid for this evaluation."""
        rank_info = getattr(self._result, "rank_info", None)
        return bool(
            rank_info is not None
            and self._fit_geometry_matches
            and np.shape(getattr(self._model, "_fit_weights", None)) == np.shape(working_weights)
        )

    @cached_property
    def _working_eta_mu(self) -> tuple[NDArray, NDArray]:
        """The predicted eta on these rows and its guarded mu.

        Always computed from ``predict`` rather than the fit's internal linear
        predictor so discrete fits and identical inputs produce the same
        ``eta`` regardless of object identity.
        """
        from superglm._family_link import working_mean
        from superglm.links import interior_eta, stabilize_eta

        raw = self._raw_eta
        missing = self._unpriced
        if np.any(missing):
            # A row with no mean, only a zero-weight one here, is inverted and differentiated
            # at a stand-in inside the domain: at its clipped predictor a power near zero
            # overflows. Its residuals read NaN through ``mu``, and ``eta`` its raw predictor.
            raw = np.where(missing, interior_eta(self._link), raw)
        eta = stabilize_eta(raw, self._link)
        mu = working_mean(self._family, self._link, eta)
        return eta, mu

    @cached_property
    def _design_frame(self) -> FrameLike | EagerFrame:
        """These rows as the model reads them (``offset_frame``), for their evaluation design."""
        from superglm.offset_input import offset_frame

        return offset_frame(self._model, self._X, self._offset)

    @cached_property
    def _raw_eta(self) -> NDArray:
        """``predict``'s linear predictor on these rows before the stabilizer, without its warning."""
        from superglm.model import base

        return base.predict_eta_raw_exact(self._model, self._X, self._offset, warn=False)

    # ── Scalar properties ─────────────────────────────────────────

    @property
    def n_obs(self) -> int:
        """Number of physical rows in the evaluation dataset."""
        return len(self._y)

    @property
    def effective_df(self) -> float:
        """Effective degrees of freedom of the fitted model."""
        return self._result.effective_df

    @property
    def phi(self) -> float:
        """The scale standard errors, intervals and Wald tests read."""
        return self._result.phi

    @property
    def phi_likelihood(self) -> float:
        """The scale densities read: the log-likelihood, AIC/BIC and quantile residuals."""
        return likelihood_scale(self._result).phi

    @cached_property
    def _geometry_weight_exponent(self) -> int:
        """Unit of this evaluation's geometry, which can differ from the fit's."""
        from superglm._weight_units import evaluation_weight_exponent

        exponent = self._result.weight_exponent
        if not exponent or self._fit_geometry_matches:
            return exponent
        if np.max(self._weights, initial=0.0) >= 2.0**-512:
            return 0
        # A new evaluation may extrapolate far beyond the fit's columns.
        # Read its existing bounded chunks only on the exceptional unit path;
        # no observation-level matrix or transformed columns are retained.
        columns = np.arange(len(self._result.beta), dtype=np.intp)
        # This non-compact evaluation's frame was validated by predict().
        design = EvaluationDesign(self._model, self._design_frame, columns)
        eta, mu = self._working_eta_mu
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            moment_weights = fisher_working_weights(
                distribution=self._family,
                link=self._link,
                mu=mu,
                eta=eta,
                sample_weight=self._weights,
            )
        return evaluation_weight_exponent(
            self._weights,
            self._result,
            group_matrices=(design,),
            response=self._y,
            offset=self._offset,
            mean=mu,
            moment_weights=moment_weights,
        )

    @cached_property
    def _geometry_prior_weights(self):
        exponent = self._geometry_weight_exponent
        return np.ldexp(self._weights, exponent) if exponent else self._weights

    @cached_property
    def _solve_counts(self):
        """Return the weights and EDF of the solve on matching training rows, else all rows."""
        if not self._fit_geometry_matches:
            return self._weights, self.effective_df
        return solved_weights(self._weights, self._result), self._result.free_df

    @cached_property
    def _held(self) -> HeldRows | None:
        """These rows the working clip holds, where they are read from the likelihood; else ``None``.

        The deviance, likelihoods, Pearson statistic and residuals read such a
        row in the unclipped predictor (``solvers.clip_rows``), not at the
        clipped mean the sums hold.  ``base.score_rows`` gives them for
        ``predict``'s means; a mean the caller passed is read from the
        likelihood only by a fit that ended on its rows.
        """
        if not on_likelihood_rows(self._result):
            return None
        return held_likelihood_rows(self._family, self._link, self._y, self._raw_eta)

    def _weighted_deviance(self, weights: NDArray, mu: NDArray, held: HeldRows | None) -> float:
        return weighted_deviance_sum(self._family, self._y, weights, mu, held)

    def _log_likelihood(self, mu: NDArray, held: HeldRows | None) -> float:
        if math.isnan(getattr(self._model._fit_stats, "log_likelihood", 0.0)):
            return math.nan  # Unbounded likelihood on an exact fit (``distributions.no_spread``).
        value = unit_log_likelihood(
            self._family,
            self._y,
            mu,
            unheld_weights(held, self._weights),
            self._result,
            weight_semantics=self._weight_semantics,
            report_contract=not self._contract_checked,
        )
        return value if held is None else value + held.log_likelihood_sum(self._weights)

    @cached_property
    def deviance(self) -> float:
        """Weighted residual deviance on this object's evaluation rows."""
        return self._weighted_deviance(self._weights, self._mu, self._held)

    @cached_property
    def log_likelihood(self) -> float:
        """Weighted log-likelihood on the evaluation rows."""
        return self._log_likelihood(self._mu, self._held)

    @cached_property
    def _null(self) -> tuple[NDArray, HeldRows | None]:
        """Authoritative offset-aware intercept-only null prediction, and its held rows."""
        from superglm.model.fit_ops import _null_state

        return _null_state(
            self._y,
            self._geometry_prior_weights,
            self._offset,
            self._family,
            self._link,
            weight_semantics=self._weight_semantics,
            likelihood_rows=on_likelihood_rows(self._result) or self._held is not None,
        )

    @property
    def _null_mu(self) -> NDArray:
        return self._null[0]

    @cached_property
    def null_log_likelihood(self) -> float:
        """Log-likelihood at the intercept-only (null) model."""
        if nothing_claimed(self._family, self._y, self._weights):
            return 0.0
        return self._log_likelihood(*self._null)

    @cached_property
    def null_deviance(self) -> float:
        """Weighted deviance of the intercept-only (null) model."""
        if nothing_claimed(self._family, self._y, self._weights):
            return 0.0
        return self._weighted_deviance(self._weights, *self._null)

    @cached_property
    def explained_deviance(self) -> float:
        """1 - deviance / null_deviance. Analogous to R-squared."""
        from superglm._utils import _explained_deviance

        if self._geometry_weight_exponent:
            return _explained_deviance(
                self._weighted_deviance(self._geometry_prior_weights, self._mu, self._held),
                self._weighted_deviance(self._geometry_prior_weights, *self._null),
                self._y,
                self._null_mu,
                self._geometry_prior_weights,
            )
        return _explained_deviance(
            self.deviance,
            self.null_deviance,
            self._y,
            self._null_mu,
            self._weights,
        )

    @cached_property
    def _counted(self) -> CountedParameters:
        return counted_parameters(self._model, self._likelihood_size)

    @property
    def aic_df(self) -> float:
        """Parameter count used by AIC and AICc.

        Sums ``effective_df``, what choosing the smoothing cost, 1 for each
        family parameter the fit estimated (dispersion, Tweedie power or
        negative binomial size), and the ``effective_df`` of any terms held in
        an editor refit's offset.
        """
        return self._counted.aic_df

    @property
    def _information_criteria(self) -> dict[str, float]:
        return information_criteria(self.log_likelihood, self._counted, self._likelihood_size)

    @property
    def aic(self) -> float:
        """Akaike information criterion, ``-2 * log_likelihood + 2 * aic_df``."""
        return self._information_criteria["aic"]

    @cached_property
    def _likelihood_size(self) -> float:
        """Contract-consistent observation count used by finite-sample criteria (BIC, AICc)."""
        from superglm.solvers.dispersion import observation_count

        return observation_count(
            self._weights,
            weight_semantics=self._weight_semantics,
        )

    @property
    def bic(self) -> float:
        """Bayesian information criterion, ``-2 * log_likelihood + log(n) * df``.

        Here ``df`` is ``effective_df`` plus 1 for each family parameter the fit
        estimated (plus any offset-held terms, omitting the smoothing's part)
        and ``n`` is the weight contract's observation count.
        """
        return self._information_criteria["bic"]

    @property
    def aicc(self) -> float:
        """Small-sample corrected AIC (``inf`` unless ``n - aic_df - 1`` clears EDF rounding)."""
        return self._information_criteria["aicc"]

    def ebic(self, gamma: float = 0.5) -> float:
        """Extended BIC (Chen & Chen 2008)."""
        return self.bic + ebic_term(len(self._groups), self.n_active_groups, gamma)

    def _pearson_chi2(self, weights: NDArray) -> float:
        held = self._held
        total = pearson_chi2(
            distribution=self._family,
            y=self._y,
            mu=self._mu,
            sample_weight=unheld_weights(held, weights),
            variance_floor=0.0,
        )
        return total if held is None else total + held.pearson_sum(weights)

    @cached_property
    def pearson_chi2(self) -> float:
        """Weighted Pearson chi-square statistic on the evaluation rows."""
        return self._pearson_chi2(self._weights)

    @cached_property
    def n_active_groups(self) -> int:
        """Number of selected (active) coefficient groups in the fitted model."""
        return len(
            selected_group_name_set(
                self._result,
                self._groups,
                penalty=fitted_penalty(self._model),
            )
        )

    @cached_property
    def eta(self) -> NDArray:
        """Linear predictor (link-scale fitted values).

        A row with no predicted mean, which only a row of weight zero can be
        here, reads its raw linear predictor, not the stabilized value.
        """
        eta = self._working_eta_mu[0]
        missing = self._unpriced
        return np.where(missing, self._raw_eta, eta) if np.any(missing) else eta

    @cached_property
    def _unpriced(self) -> NDArray:
        """The rows with no predicted mean (``base.unpriced_rows``): only zero-weight ones here."""
        from superglm.model.base import unpriced_rows

        return unpriced_rows(self._model, self._mu)

    # ── Residuals ─────────────────────────────────────────────────

    def residuals(self, kind: str = "deviance", *, seed: int | None = 42) -> NDArray:
        """Compute residuals of the specified type.

        Deviance and Pearson residuals are multiplied by ``sqrt(sample_weight)`` so a weighted
        row's squared residual equals the sum over literal replicated rows; response, working
        and quantile residuals keep per-row semantics. Under ``weight_semantics="prior"`` the
        weight is part of the row's distribution and stays in every diagnostic that depends on
        it. Influence diagnostics describe deletion of the whole weighted cell.

        Parameters
        ----------
        kind : str
            One of "deviance", "pearson", "response", "working", "quantile".
        seed : int or None
            Random seed for quantile residuals (discrete families, and a continuous
            family's rows with no spread). Default 42.
            Ignored for other types.
        """
        y, mu, w = self._y, self._mu, self._weights
        family = self._family
        # a fit on the likelihood's rows reads its held rows there (``_held``)
        held = self._held

        if kind == "deviance":
            if self._geometry_weight_exponent:
                sign, d = self._signed_weighted_deviance(self._geometry_prior_weights)
                return np.ldexp(sign * np.sqrt(d), -(self._geometry_weight_exponent // 2))
            sign, d = self._signed_weighted_deviance(w)
            return sign * np.sqrt(d)

        if kind == "pearson":
            V = family.variance(mu)
            residual = np.sqrt(w) * (y - mu) / np.sqrt(V)
            return residual if held is None else held.patched(residual, held.pearson(w))

        if kind == "response":
            return y - mu if held is None else held.patched(y - mu, held.residual)

        if kind == "working":
            # At the working predictor: a row with no mean reads NaN through ``mu``, and its
            # raw predictor is outside the derivative's domain.
            dmu_deta = self._link.deriv_inverse(self._working_eta_mu[0])
            residual = (y - mu) / dmu_deta
            return residual if held is None else held.patched(residual, held.working_residual)

        if kind == "quantile":
            return self._quantile_residuals(seed=seed)

        raise ValueError(
            f"Unknown residual type '{kind}'. "
            "Use 'deviance', 'pearson', 'response', 'working', or 'quantile'."
        )

    def _signed_weighted_deviance(self, weights: NDArray) -> tuple[NDArray, NDArray]:
        """Per row, the sign of ``y - mu`` and ``weights`` times the unit deviance.

        A held row's product is its own (``HeldRows.weighted_deviance``): an exact 0 at
        weight 0, where a unit deviance float64 cannot hold would give ``0 * inf``.
        """
        sign = np.sign(self._y - self._mu)
        d = weights * self._family.deviance_unit(self._y, self._mu)
        held = self._held
        if held is None:
            return sign, d
        return (
            held.patched(sign, np.sign(held.residual)),
            held.patched(d, held.weighted_deviance(weights)),
        )

    def _quantile_residuals(self, seed: int | None = 42) -> NDArray:
        """Randomized quantile residuals (Dunn & Smyth 1996): a discrete family's PIT is jittered
        on [F(y-1), F(y)]; a continuous one's is the CDF, or the point mass at the mean where
        ``phi / w`` is zero (``_point_mass_pit``). A prior weight enters the law, a replication
        weight does not. ``seed=None`` is non-deterministic.

        A PIT in ``[1e-10, 1 - 1e-10]`` reads ``Phi^-1`` of it; past that the row is read from its
        log tails (``drawn_log_tails``): exactly for the Gaussian, to 38.47 for the others. A
        point mass keeps the clip, its tails being 0 and 1 in law.
        """
        from scipy import special
        from scipy.stats import gamma as gamma_dist
        from scipy.stats import norm, poisson

        from superglm.distributions import (
            Binomial,
            Gamma,
            Gaussian,
            NegativeBinomial,
            Poisson,
            Tweedie,
        )

        y, mu, w = self._y, self._mu, self._weights
        # A row with no predicted mean (only a zero-weight row can be one here) is drawn at a
        # stand-in mean inside every family's mean space, and at unit weight, which keeps a prior
        # weight's family parameters valid: every other row keeps its seeded draw, and its
        # residual reads NaN.
        missing = self._unpriced
        if np.any(missing):
            mu = np.where(missing, 0.5, mu)
            w = np.where(missing, 1.0, w)
        rng = np.random.default_rng(seed)
        # A randomized quantile residual is a probability-integral transform of the row's own
        # marginal. A replicated row has the unit-weight marginal (CDFs below use w = 1); a prior
        # weight is part of the distribution (Gaussian variance, Gamma shape, count lattice).
        prior = self._weight_semantics == "prior"
        density_scale = likelihood_scale(self._result)  # a PIT reads the density's scale
        phi = density_scale.phi
        unit_phi = density_scale.solver_phi

        n = len(y)
        # A continuous row's jump is the point F(y), drawn at r = 1; a discrete row's draw r
        # places it in its jump. ``tails(rows)`` gives the rows' four log tails, log F(y-),
        # log F(y), log P(Y >= y) and log P(Y > y), each read on its own side.
        r = np.ones(n)

        def log(p):
            with np.errstate(divide="ignore"):
                return np.log(p)

        def point_tails(lower, upper):
            return lower, lower, upper, upper

        def normal_cdf(residual, root):
            # A row with no spread (root 0) is read by ``_point_mass_pit`` below.
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                standardized = residual / root
            return norm.cdf(standardized)

        def normal_tails(residual, root):
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                standardized = residual / root
            return point_tails(special.log_ndtr(standardized), special.log_ndtr(-standardized))

        def no_spread(w_eff):
            # Each row's phi / w is zero: an exact fit's point mass.
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.divide(phi, w_eff) == 0.0

        # The rows of a continuous family whose law is the point mass at the mean, and those
        # whose gamma shape or weighted count overflowed, whose law float64 cannot hold (SciPy
        # saturates its tails): both keep the clip.
        point = None
        saturated = np.zeros(n, dtype=bool)

        if isinstance(self._family, Binomial):
            # Binomial is contract-invariant here by necessity. The prior construction
            # `w Y ~ Binomial(w, mu)` lives on {0, 1/w, ..., 1}, but y is pinned to {0, 1}, so the
            # reported likelihood's two masses (1-mu)**w and mu**w sum to one only at w == 1 and no
            # PIT of it exists. Splitting [0, 1] at 1 - mu keeps the transform exactly uniform,
            # at the cost of inverting the unit-weight marginal (warned at fit time by
            # PriorWeightLatticeWarning).
            non_event = 1.0 - mu
            log_event, log_non_event = log(mu), log(non_event)
            if self._held is not None:
                non_event = self._held.patched(non_event, self._held.complement)
                log_event = self._held.patched(log_event, self._held.log_p)
                log_non_event = self._held.patched(log_non_event, self._held.log_q)
            zero = y == 0
            a = np.where(zero, 0.0, non_event)
            b = np.where(zero, non_event, 1.0)
            r = rng.uniform(size=n)
            u = a + (b - a) * r

            def tails(rows):
                at_zero, below, above = zero[rows], log_non_event[rows], log_event[rows]
                return (
                    np.where(at_zero, -np.inf, below),
                    np.where(at_zero, below, 0.0),
                    np.where(at_zero, 0.0, above),
                    np.where(at_zero, above, -np.inf),
                )

        elif isinstance(self._family, Poisson):
            count = np.round(w * y) if prior else np.round(y)
            lam = w * mu if prior else mu
            saturated = ~np.isfinite(count)

            def poisson_tail(k, rate, *, above=False):
                # P(K <= k) = Q(k + 1, rate); P(K > k) = P(k + 1, rate).
                shape = k + 1.0
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_ratio = np.log1p((rate - shape) / shape)
                value = poisson.sf(k, rate) if above else poisson.cdf(k, rate)
                return _large_shape_gamma_rows(value, shape, log_ratio, upper=not above)

            a = poisson_tail(count - 1, lam)
            # F is nondecreasing. Near one, F(k - 1) and F(k) can be a rounding apart, and
            # either side of the shape switch they come from different routines; neither
            # may reverse the interval the draw reads.
            b = np.maximum(a, poisson_tail(count, lam))
            r = rng.uniform(size=n)
            u = a + (b - a) * r

            def tails(rows):
                k, rate = count[rows], lam[rows]
                at_or_above = poisson_tail(k - 1, rate, above=True)
                above = np.minimum(at_or_above, poisson_tail(k, rate, above=True))
                return log(a[rows]), log(b[rows]), log(at_or_above), log(above)

        elif isinstance(self._family, NegativeBinomial):
            theta = float(self._family.theta)
            count = np.round(w * y) if prior else np.round(y)
            saturated = ~np.isfinite(count)
            w_eff = np.broadcast_to(w if prior else 1.0, y.shape)
            n_param = np.broadcast_to(w_eff * theta, y.shape)
            q_nb = mu / (mu + theta)
            p_nb = theta / (mu + theta)
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                mean_nb = w_eff * mu
                sd_nb = np.sqrt(mean_nb * (1.0 + mu / theta))

            def nb_tail(k, rows, *, above=False):
                size, mean_v, sd_v = n_param[rows], mean_nb[rows], sd_nb[rows]
                with np.errstate(invalid="ignore", divide="ignore"):
                    val = negative_binomial_tail(k, size, p_nb[rows], q_nb[rows], above=above)
                    # Above size >= 1e16 and mean >= 1e14, skewness <= 3e-7 while
                    # SciPy's betainc/betaincc either loses digits (SciPy 1.15) or
                    # returns NaN (SciPy 1.18), so route directly to the CLT normal.
                    use_clt = (
                        (k >= 0.0)
                        & np.isfinite(k)
                        & (sd_v > 0.0)
                        & np.isfinite(sd_v)
                        & (~np.isfinite(val) | ((mean_v >= 1e14) & (size >= 1e16)))
                    )
                    if bool(np.any(use_clt)):
                        limit = norm.sf if above else norm.cdf
                        val = np.where(use_clt, limit(((k - mean_v) + 0.5) / sd_v), val)
                    return val

            a = nb_tail(count - 1.0, slice(None))
            b = np.maximum(a, nb_tail(count, slice(None)))
            r = rng.uniform(size=n)
            u = a + (b - a) * r

            def tails(rows):
                at_or_above = nb_tail(count[rows] - 1.0, rows, above=True)
                above = np.minimum(at_or_above, nb_tail(count[rows], rows, above=True))
                return log(a[rows]), log(b[rows]), log(at_or_above), log(above)

        elif isinstance(self._family, Gamma):
            # log(x / a) at x = a y / mu; -inf where y / mu rounds to zero, where P = 0.
            with np.errstate(divide="ignore"):
                log_ratio = np.log1p((y - mu) / mu)
            normal = np.zeros(n, dtype=bool)
            if unit_phi is not None:
                root = dispersion_standard_deviation(w if prior else np.ones_like(w), density_scale)
                point = root == 0.0
                normal = root < 2.0**-256
                u = np.empty_like(y)
                # At shape > 2**512 the normal-limit CDF's O(sqrt(phi))
                # correction is far below binary64 rounding, including at mu.
                u[normal] = normal_cdf((y[normal] - mu[normal]) / mu[normal], root[normal])
                other = ~normal
                with np.errstate(divide="ignore", over="ignore"):
                    shape = (1.0 / root) ** 2
                    x = y / mu * shape
                if np.any(other):
                    u[other] = _large_shape_gamma_rows(
                        gamma_dist.cdf(x[other], a=shape[other]),
                        shape[other],
                        log_ratio[other],
                    )
            else:
                point = no_spread(w if prior else np.ones_like(w))
                with np.errstate(divide="ignore", invalid="ignore"):
                    shape = np.broadcast_to(np.divide(w if prior else 1.0, phi), y.shape)
                    scale = mu * phi / (w if prior else 1.0)
                    x = y / scale
                    u = _large_shape_gamma_rows(
                        gamma_dist.cdf(y, a=shape, scale=scale), shape, log_ratio
                    )

            saturated = ~np.isfinite(shape) & ~normal

            def tails(rows):
                if unit_phi is not None and np.any(normal[rows]):
                    found = np.empty((4, len(rows)))
                    near = normal[rows]
                    found[:, near] = normal_tails(
                        (y[rows][near] - mu[rows][near]) / mu[rows][near], root[rows][near]
                    )
                    found[:, ~near] = tails(rows[~near]) if np.any(~near) else 0.0
                    return tuple(found)
                a_rows, x_rows, ratio = shape[rows], x[rows], log_ratio[rows]
                return point_tails(
                    log(_large_shape_gamma_rows(gamma_dist.cdf(x_rows, a=a_rows), a_rows, ratio)),
                    log(
                        _large_shape_gamma_rows(
                            gamma_dist.sf(x_rows, a=a_rows), a_rows, ratio, upper=True
                        )
                    ),
                )

        elif isinstance(self._family, Gaussian):
            if unit_phi is not None:
                sigma = dispersion_standard_deviation(
                    w if prior else np.ones_like(w), density_scale
                )
                point = sigma == 0.0
                u = normal_cdf(y - mu, sigma)
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    variance = phi / w if prior else np.full_like(y, phi)
                    sigma = np.sqrt(variance)
                    u = norm.cdf(y, loc=mu, scale=sigma)
                point = sigma == 0.0

            def tails(rows):
                return normal_tails(y[rows] - mu[rows], sigma[rows])

        elif isinstance(self._family, Tweedie):
            # Tweedie p in (1,2): compound Poisson-Gamma.
            # With weights: lambda and scale both depend on w.
            p_tw = self._family.p
            normal_rows = np.zeros(n, dtype=bool)
            u = np.empty_like(y)
            if unit_phi is not None:
                w_eff = w if prior else np.ones_like(w)
                with np.errstate(divide="ignore"):
                    log_row_phi = (
                        np.log(unit_phi)
                        - density_scale.weight_exponent * np.log(2.0)
                        - np.log(w_eff)
                    )
                log_relative_variance = log_row_phi + (p_tw - 2.0) * np.log(mu)
                normal_rows = log_relative_variance < -512 * np.log(2.0)
                root = dispersion_standard_deviation(w_eff, density_scale)
                point = root == 0.0
                normal_root = root * np.power(mu, p_tw / 2.0)
                u[normal_rows] = normal_cdf(
                    y[normal_rows] - mu[normal_rows], normal_root[normal_rows]
                )
                # Evaluate the existing compound parameters in logarithmic
                # units where no common physical phi/w can be represented.
                other = ~normal_rows
                lam = np.zeros_like(mu)
                scale_tw = np.ones_like(mu)
                with np.errstate(over="ignore"):
                    lam[other] = np.exp(
                        (2.0 - p_tw) * np.log(mu[other]) - np.log(2.0 - p_tw) - log_row_phi[other]
                    )
                    scale_tw[other] = np.exp(
                        log_row_phi[other] + np.log(p_tw - 1.0) + (p_tw - 1.0) * np.log(mu[other])
                    )

            # Weight-adjusted Poisson rate and compound Gamma parameters.  A
            # replicated row's marginal is the unit-weight one, so the
            # frequency contract evaluates the compound distribution at w = 1.
            else:
                w_eff = w if prior else np.ones_like(w)
                point = no_spread(w_eff)
                with np.errstate(divide="ignore", invalid="ignore"):
                    lam = w_eff * np.power(mu, 2 - p_tw) / ((2 - p_tw) * phi)
                scale_tw = phi * (p_tw - 1) * np.power(mu, p_tw - 1) / w_eff
            p_zero = np.exp(-lam)
            alpha_tw = (2 - p_tw) / (p_tw - 1)  # Gamma shape per claim

            # y = 0: jitter in [0, P(Y=0)]
            zero_mask = (y == 0) & ~point & ~normal_rows
            if np.any(zero_mask):
                r[zero_mask] = rng.uniform(size=np.count_nonzero(zero_mask))
                u[zero_mask] = p_zero[zero_mask] * r[zero_mask]

            # y > 0: F(y) = P(Y=0) + sum_k P(N=k) * Gamma_CDF(y; k*alpha, scale), and above its
            # median the survival is summed in its own right (``_compound_survival``): there
            # 1 - F holds no digit of a small tail, and a truncated sum omits the claims that
            # carry it.
            survival = np.full(n, np.nan)
            pos_mask = ~zero_mask & ~point & ~normal_rows
            if np.any(pos_mask):
                y_p = y[pos_mask]
                lam_p = lam[pos_mask]
                p_zero_p = p_zero[pos_mask]
                alpha_p = alpha_tw  # scalar
                scale_p = scale_tw[pos_mask]

                # Truncate Poisson sum where tail prob < 1e-12
                lam_max = float(np.max(lam_p))
                k_max = max(int(lam_max + 6 * np.sqrt(max(lam_max, 1))) + 1, 5)

                # A row above its mean reads its survival alone: the law is skewed right, so
                # there the survival is the smaller tail, or near half. The others sum the
                # distribution function's series, and one above its median by it reads its
                # survival as well.
                upper_half = y_p > mu[pos_mask]
                cdf_rows = np.flatnonzero(~upper_half)
                cdf_vals = np.empty(len(y_p))
                cdf_vals[cdf_rows] = p_zero_p[cdf_rows]
                for k in range(1, k_max + 1 if cdf_rows.size else 1):
                    pk = poisson.pmf(k, lam_p[cdf_rows])
                    gk = gamma_dist.cdf(y_p[cdf_rows], a=k * alpha_p, scale=scale_p[cdf_rows])
                    cdf_vals[cdf_rows] += pk * gk

                upper_half[cdf_rows] = cdf_vals[cdf_rows] > 0.5
                if np.any(upper_half):
                    s = _compound_survival(
                        y_p[upper_half], lam_p[upper_half], alpha_p, scale_p[upper_half]
                    )
                    survival[np.flatnonzero(pos_mask)[upper_half]] = s
                    cdf_vals[upper_half] = 1.0 - s
                u[pos_mask] = cdf_vals

            def tails(rows):
                found = np.empty((4, len(rows)))
                at_zero, near = zero_mask[rows], normal_rows[rows]
                rate = lam[rows][at_zero]
                found[0, at_zero], found[1, at_zero] = -np.inf, -rate
                found[2, at_zero], found[3, at_zero] = 0.0, log(-np.expm1(-rate))
                if np.any(near):
                    found[:, near] = normal_tails(
                        y[rows][near] - mu[rows][near], normal_root[rows][near]
                    )
                positive = ~at_zero & ~near
                summed = survival[rows][positive]
                read = ~np.isnan(summed)
                below = u[rows][positive]
                with np.errstate(divide="ignore"):
                    found[:, positive] = point_tails(
                        np.where(read, np.log1p(-summed), log(below)),
                        np.where(read, log(summed), np.log1p(-below)),
                    )
                return tuple(found)

        else:
            raise NotImplementedError(
                f"Quantile residuals not implemented for {type(self._family).__name__}."
            )

        if point is not None and np.any(point):
            u[point] = _point_mass_pit(y[point], mu[point], rng)
        clipped = np.clip(u, _PIT_CLIP, 1.0 - _PIT_CLIP)
        quantile = norm.ppf(clipped)
        # Past the clip a row is read from its log tails, so a far residual is drawn where it
        # is; a point mass keeps the clip, its tails being 0 and 1 in law.
        far = (u != clipped) & ~saturated
        if point is not None:
            far &= ~point
        if np.any(far):
            rows = np.flatnonzero(far)
            log_a, log_b, log_sa, log_sb = tails(rows)
            log_u, log_q = drawn_log_tails(log_a, log_b, log_sa, log_sb, r[rows])
            # A tail SciPy's probability rounds to zero lies below float64's range, and is read
            # at its least positive float, the farthest residual float64 holds, 38.47.
            log_u, log_q = (np.where(np.isneginf(t), LOG_LEAST_TAIL, t) for t in (log_u, log_q))
            quantile[rows] = normal_scores(log_u, log_q)
        return np.where(missing, np.nan, quantile)

    # ── Influence diagnostics (lazy) ──────────────────────────────

    @cached_property
    def _reads_retained_covariance(self) -> bool:
        """Whether this evaluation reads the fit's retained covariance and EDF.

        A compact fit on its own rows, and a fit that kept a SCOP covariance
        on any rows.
        """
        return (
            self._uses_compact_fit_inference
            or getattr(self._result, "scop_inference", None) is not None
        )

    @cached_property
    def _active_info(
        self,
    ) -> tuple[MetricsDesign, NDArray, NDArray, NDArray, list[GroupSlice]]:
        """Shared computation for leverage and SEs.

        Returns (X_a, W, XtWX_inv, XtWX_inv_aug, active_groups) where:
        - X_a: grouped/chunked active design (legacy fits may return a dense array)
        - W: (n,) working weights
        - XtWX_inv: (p_active, p_active) = (X'WX + S)^{-1}, unscaled by phi
        - XtWX_inv_aug: (p_active+1, p_active+1) augmented inverse incl. intercept
        - active_groups: list of GroupSlice for active groups (re-indexed to X_a columns)
        """
        if self._dm is None and not self._uses_compact_fit_inference:
            raise RuntimeError(
                "retain_fit_state=False discarded the fitted design and the requested "
                "inference geometry does not match the fit geometry; refit with "
                "retain_fit_state=True for diagnostics on alternate rows, weights, or offsets"
            )
        beta = self._result.beta
        rank_info = getattr(self._result, "rank_info", None)
        if self._fit_geometry_matches and self._dm is not None:
            W = self._fit_working_weights
            underflowed = bool(getattr(self._result, "information_underflowed", False))
        else:
            eta, mu = self._working_eta_mu
            prior = self._geometry_prior_weights
            if self._fit_geometry_matches:
                prior = solved_weights(prior, self._result)
            W = fisher_working_weights(
                distribution=self._family,
                link=self._link,
                mu=mu,
                eta=eta,
                sample_weight=prior,
            )
            # A binomial row the working clip holds reads the likelihood's information, as the
            # fit's own rows do (``_solver_space_working_weights``): the same rows give the same
            # standard errors and leverage, whichever frame holds them.  An unpriced row is its
            # stand-in, which the clip does not hold.
            raw = np.where(self._unpriced, eta, self._raw_eta)
            W, underflowed = exported_information(self._family, self._link, raw, eta, mu, prior, W)
        # rows that hold none of the likelihood's information show no standard error
        self.__dict__["_information_underflowed"] = underflowed

        uses_fitted_rank = self._working_weights_match_fit(W)
        # The training rows of a constrained fit, by identity or by content,
        # read its face through its rank record below, as the fit itself does.
        constrained_training_rows = (
            _keeps_constrained_covariance(self._result) and self._fit_geometry_matches
        )
        if self._reads_retained_covariance:
            fit_inference = self._model._fit_inference_info
            inverse = fit_inference["XtWX_inv"]
            augmented = fit_inference["XtWX_inv_aug"]
            active_groups = fit_inference["active_groups"]
            # The fit's covariance pairs with the fit's design: rows matched by
            # content are the training rows, and their public design is shifted
            # from it (centred on all rows, the fit's on the positive-weight
            # rows), which x' V x does not absorb.
            if self._uses_fit_design or (self._dm is not None and self._fit_geometry_matches):
                fit_X_a, _, _, _, _ = self._model._fit_active_info
                X_a = fit_X_a
            else:
                rank_info = getattr(self._result, "rank_info", None)
                if rank_info is not None:
                    selected_columns = np.asarray(rank_info.selected_columns, dtype=np.intp)
                    self.__dict__["_coefficient_estimable"] = rank_info.coefficient_estimable()
                else:
                    selected_columns, _ = _selected_group_state(
                        self._result,
                        self._groups,
                        penalty=fitted_penalty(self._model),
                    )
                    self.__dict__["_coefficient_estimable"] = np.ones(len(beta), dtype=bool)
                # A structured covariance keeps the fit's coordinates, whose columns
                # sit ``intercept_shift`` above the public ones wherever zero prior
                # weights moved the fit's centring; released rows are mapped back.
                X_a = EvaluationDesign(
                    self._model,
                    self._design_frame,
                    selected_columns,
                    shift=getattr(augmented, "intercept_shift", None),
                )
            compact_estimable = fit_inference.get("coefficient_estimable")
            self.__dict__["_contrast_estimable"] = (
                fit_contrast_estimable(self._model, fit_inference)
                if compact_estimable is not None
                else getattr(rank_info, "is_estimable", None)
            )
            self.__dict__["_intercept_centre"] = (
                fit_intercept_centre(self._model, fit_inference)
                if compact_estimable is not None
                else None
                if rank_info is None
                else rank_intercept_centre(self._model, rank_info)
            )
            if compact_estimable is not None:
                self.__dict__["_coefficient_estimable"] = compact_estimable
            elif "_coefficient_estimable" not in self.__dict__:
                if rank_info is not None:
                    self.__dict__["_coefficient_estimable"] = rank_info.coefficient_estimable()
                else:
                    self.__dict__["_coefficient_estimable"] = np.ones(len(beta), dtype=bool)
            return X_a, W, inverse, augmented, active_groups

        # Re-formed on other rows or weights, a constrained fit's inverse is
        # restricted to the face its binding rows leave free; ``None``
        # (nothing binds, or no shape rows) is the unconstrained inverse.
        face = getattr(rank_info, "face", None)
        if not (self._uses_fit_design or constrained_training_rows):
            selected_columns, active_groups = _selected_group_state(
                self._result,
                self._groups,
                penalty=fitted_penalty(self._model),
            )
            X_a = EvaluationDesign(self._model, self._design_frame, selected_columns)
            # public rows: the decomposition's centre is theirs
            inverse, augmented = self._reformed_covariance(
                X_a, W, active_groups, self._model._dm.group_matrices, face, centre_shift=None
            )
            return X_a, W, inverse, augmented, active_groups

        if uses_fitted_rank:
            X_a, active_groups = _rank_active_state(self._model, rank_info)
            inverse = rank_info.coefficient_inverse()
            augmented = _rank_augmented_covariance(self._model, rank_info, active_groups)
            self.__dict__["_coefficient_estimable"] = rank_standard_error_mask(
                self._model, rank_info
            )
            self.__dict__["_contrast_estimable"] = fit_contrast_estimable(self._model, {})
            self.__dict__["_intercept_centre"] = rank_intercept_centre(self._model, rank_info)
            return X_a, W, inverse, augmented, active_groups

        _, active_groups = _selected_group_state(
            self._result,
            self._groups,
            penalty=fitted_penalty(self._model),
        )
        X_a, active_groups, _ = _grouped_active_state(
            self._model, {group.name for group in active_groups}
        )
        # solver rows, whose public columns sit ``_public_intercept_shift`` below them
        inverse, augmented = self._reformed_covariance(
            X_a,
            W,
            active_groups,
            self._dm.group_matrices,
            face,
            centre_shift=_public_intercept_shift(self._model, active_groups, X_a.p),
        )
        augmented = _public_augmented_covariance(self._model, augmented, active_groups)
        return X_a, W, inverse, augmented, active_groups

    @cached_property
    def _unscaled_covariance(self):
        """Return the augmented inverse with two-dispersion group terms for these metrics.

        On rows or weights other than the fit's, returns the training fit's own inverse
        because the reported standard errors belong to the fitted coefficients.
        """
        shared = getattr(self._model, "_shared_noise", None) is not None
        if self._reads_retained_covariance or not self._fit_geometry_matches or shared:
            return unscaled_covariance(self._model)
        _, _, _, augmented, active_groups = self._active_info
        exponent = self._geometry_weight_exponent
        return with_group_part(self._model, augmented, active_groups, exponent)

    def _augmented_inverse(self, scaled: bool):
        """Return ``_unscaled_covariance`` when ``scaled`` is true, or the plain fit inverse for raw standard errors."""
        return self._unscaled_covariance if scaled else self._error_record[0]

    @cached_property
    def _error_record(self) -> tuple[Any, list[GroupSlice]]:
        """Return ``(inverse, active_groups)`` used to read coefficient standard errors.

        Uses this evaluation's record on the training rows and weights, and the training
        fit's own record on any other rows or weights.
        """
        if self._fit_geometry_matches:
            return self._active_info[3], self._active_info[4]
        fit = self._model._fit_inference_info
        return fit["XtWX_inv_aug"], fit["active_groups"]

    def _reformed_covariance(self, X_a, W, active_groups, group_matrices, face, *, centre_shift):
        """The coefficient inverse and augmented covariance re-formed on these rows and weights.

        Forming them decides, and records on this reader, the coefficient mask
        (``_decide_standard_errors``), the contrast rule, the intercept centre (the
        rows' weighted column mean less ``centre_shift``) and the centred data Gram.
        """
        beta = self._result.beta
        lam2 = scale_penalties(fitted_lambda2(self._model), self._geometry_weight_exponent)
        penalty_terms = (group_matrices, self._groups, active_groups, lam2)
        reml_penalties = getattr(self._model, "_reml_penalties", None)
        S_active = _active_penalty_matrix(*penalty_terms, reml_penalties=reml_penalties)
        XtWX, XtW1, centered_data_gram = weighted_moments(X_a, W)
        self.__dict__["_active_centered_data_gram"] = centered_data_gram
        data_rank = _certified_data_rank(X_a, W, centered_data_gram, XtW1, S_active)
        # one stacked root for the face's decompositions and the covariance's
        root = cache(partial(_active_penalty_root, *penalty_terms, reml_penalties=reml_penalties))
        inverse, profile_rank = self._reformed_ranks(
            X_a, W, XtWX, XtW1, centered_data_gram, S_active, data_rank, face, root
        )
        self._decide_standard_errors(
            profile_rank,
            partial(_coefficient_estimability, data_rank, self._groups, active_groups, len(beta)),
        )

        self.__dict__["_intercept_centre"] = centre = _active_centre(
            XtW1, W, self._groups, active_groups, len(beta), centre_shift
        )
        self.__dict__["_contrast_estimable"] = beside_held(
            self._model,
            _contrast_estimability(
                data_rank, self._groups, active_groups, len(beta), float(np.sum(W))
            ),
            centre,
            profile_rank,
        )
        augmented = _profiled_augmented_covariance(
            centered_data_gram,
            S_active,
            XtW1,
            float(np.sum(W)),
            profiled_inverse=self._covariance_profiled_inverse(
                X_a, W, centered_data_gram, XtW1, S_active, data_rank, profile_rank, face, root
            ),
        )
        self.__dict__["_reformed_influence"] = (
            influence_diagonals(
                profile_rank,
                augmented[1:, 1:],
                centered_data_gram,
                S_active,
                len(W),
                partial(_centred_rows, X_a, W),
                root,
            )
            if face is None
            else _face_influence(
                self.__dict__["_face_profile"],
                root(),
                W,
                np.sqrt(np.diag(centered_data_gram) + np.diag(S_active)),
            )
        )
        return inverse, augmented

    def _covariance_profiled_inverse(
        self,
        X_a,
        W,
        centered_data_gram,
        XtW1,
        S_active,
        data_rank,
        profile_rank,
        face,
        penalty_root,
    ):
        """The profiled slopes' inverse a re-formed covariance reads, by the fit's policy.

        ``profile_rank`` decomposes ``D + S`` off a face and ``Z'(D + S)Z`` on one, which
        leverage and the degrees of freedom read. A fit whose covariance holds no shape row
        (``RankInfo.covariance_inverse``) inverts ``D + S`` itself, factored from the stacked
        root ``penalty_root()`` as the face's is (``_face_ranks``); a record saved before
        keeps the face's, ``Z (Z'(D + S)Z)^+ Z'``.
        """
        if face is None:
            return profile_rank.pseudo_inverse()
        rank_info = getattr(self._result, "rank_info", None)
        if getattr(rank_info, "covariance_policy", "face") == "face":
            return face_pseudo_inverse(profile_rank, face)
        # A root of the summed ``S`` cuts a term below ``u`` times another, which can be all
        # the curvature some direction has; each term's own root keeps it.
        return _certified_profile_rank(
            X_a, W, centered_data_gram, XtW1, S_active, data_rank, root=penalty_root()
        ).pseudo_inverse()

    def _decide_standard_errors(self, profile_rank, data_mask) -> None:
        """Decide which coefficients show a standard error on a re-formed inverse.

        ``state_ops.standard_error_mask`` on ``profile_rank``, the decomposition the re-formed
        covariance is inverted from.  A saved model's note is decided on the same pair, here,
        while the decomposition is in hand: only its answer is kept (``summary``).
        """
        self.__dict__["_coefficient_estimable"] = standard_error_mask(
            self._model, profile_rank, data_mask
        )
        self.__dict__["_refit_shows_every_standard_error"] = refit_shows_every_standard_error(
            self._model, profile_rank
        )

    def _standard_error_note(self) -> str | None:
        """``state_ops.saved_standard_error_note`` for the mask this reader shows.

        The mask is read first: forming it is what decides the note of a re-formed inverse
        (``_decide_standard_errors``).
        """
        mask = self._current_coefficient_estimable
        return saved_standard_error_note(
            self._model, mask, self.__dict__.get("_refit_shows_every_standard_error")
        )

    def _reformed_ranks(
        self, X_a, W, XtWX, XtW1, centered_data_gram, S_active, data_rank, face, penalty_root
    ):
        """The re-formed coefficient inverse and the profiled decomposition, on ``face`` if any.

        Without a face, ``(X'WX + S)^+`` and the decomposition of ``D + S``.
        On one, ``Z (Z'(X'WX + S)Z)^+ Z'`` and the decomposition of ``Z'(D +
        S)Z``, both from the rows projected on it and the penalty's stacked
        root ``penalty_root()`` (``_face_ranks``), which are kept for
        leverage and EDF (``_face_projection``).
        """
        if face is None:
            inverse = _certified_coefficient_rank(X_a, W, XtWX, S_active).pseudo_inverse()
            profile_rank = _certified_profile_rank(
                X_a, W, centered_data_gram, XtW1, S_active, data_rank
            )
            return inverse, profile_rank
        rows, face_gram, coefficient_rank, profile_rank = _face_ranks(X_a, W, penalty_root(), face)
        self.__dict__["_face_profile"] = (rows, face, profile_rank, face_gram)
        return face_pseudo_inverse(coefficient_rank, face), profile_rank

    @cached_property
    def _face_projection(self) -> tuple[ProjectedDesign, NDArray, NDArray, NDArray] | None:
        """The rows passed on the fit's active face ``Z``, for an inverse re-formed on it.

        ``(XZ, Z, (Z'(D + S)Z)^+, Z'DZ)``: the rows projected on the face, the
        face, the pseudo-inverse of the profiled decomposition the face
        covariance was formed from, and the centred data Gram of the
        projected rows.  Leverage and EDF are read in these coordinates
        (``ProjectedDesign``).  ``None`` when no face restricts the re-formed
        inverse, whose leverage and EDF are read in full coordinates.
        """
        _ = self._active_info
        stored = self.__dict__.get("_face_profile")
        if stored is None:
            return None
        rows, face, profile_rank, face_gram = stored
        return rows, face, profile_rank.pseudo_inverse(), face_gram

    @cached_property
    def _active_R_factor(self) -> NDArray:
        """Upper-triangular factor used by Wood-style smooth tests.

        The smooth-term test operates on the relevant columns of the
        weighted, intercept-profiled design factor rather than the raw
        ``n x p_g`` design block. For active design ``X_a`` and working
        weights ``W``, ``R.T @ R`` is the centered data Gram after profiling
        the intercept. The Wood test therefore operates on columns of this
        factor, not on the raw design or an augmented ``[X; sqrt(S)]`` system.
        """
        X_a, W, _, _, _ = self._active_info
        if X_a.shape[1] == 0:
            return np.empty((0, 0))

        if self._reads_retained_covariance:
            return self._model._fit_inference_info["R_a"]

        if self._working_weights_match_fit(W):
            return self._model._fit_inference_info["R_a"]

        data_gram = self._active_centered_data_gram
        return factor_from_gram(data_gram)

    @cached_property
    def _influence_edf(self) -> tuple[NDArray, NDArray]:
        """Per-coefficient edf and edf1 from influence matrix F.

        edf = diag(F) where F = (X'WX + S)^{-1} X'WX
        edf1 = 2*edf - diag(F @ F)  (Wood's alternative EDF)
        """
        X_a, W, _, _, _ = self._active_info

        if X_a.shape[1] == 0:
            return np.array([]), np.array([])

        if self._reads_retained_covariance:
            inference = self._model._fit_inference_info
            return inference["edf"], inference["edf1"]

        if self._working_weights_match_fit(W):
            inference = self._model._fit_inference_info
            return inference["edf"], inference["edf1"]

        stored = self.__dict__.get("_reformed_influence")
        if stored is not None and stored[1] is not None:
            return stored[0], stored[1]
        projection = self._face_projection
        if projection is None:
            influence = self._active_info[3][1:, 1:] @ self._active_centered_data_gram
        else:
            # Form ``Z M Z'`` with ``M = (Z'(D + S)Z)^+ Z'DZ`` for ``edf1`` on the Gram
            # route; omits off-face curvature coupling (``rank.influence_on_basis``).
            _, face, inverse, data_gram = projection
            influence = face @ (inverse @ data_gram) @ face.T
        # Fallback for saved metrics that omit ``_reformed_influence``.
        edf = np.diag(influence).copy() if stored is None else stored[0]
        return edf, 2.0 * edf - diagonal_of_square(influence)

    @property
    def _known_scale(self) -> bool:
        """Whether the fitted family defines rather than estimates dispersion."""
        return bool(getattr(self._family, "scale_known", False))

    @cached_property
    def _hat_diag(self) -> NDArray:
        """Hat matrix diagonal: the influence-matrix diagonal with the intercept.

        ``h_i = w_i a_i' H_aug^+ a_i`` with ``a_i = [1, x_i]``, equal to ``w_i / sum w +
        w_i x~_i' M_ss x~_i`` for ``x~`` centred on the working-weighted mean. It is invariant
        to a column shift, sums to the model's edf, and is the ``h`` in ``phi (1 - h_i)`` for
        Cook's distance and standardized residuals. A structured fit evaluates the quadratic
        forms in the augmented factor's centred coordinates; other covariances centre rows on
        the shifted working-weighted mean (``weighted_center``), and one re-formed on a
        constrained fit's active face evaluates them on the rows projected on it
        (``_face_projection``).
        """
        W, sum_w, forms, augmented = self._hat_rows()
        if sum_w <= 0.0:
            return np.zeros(self.n_obs)
        if forms is None:
            return np.clip(W / sum_w, 0.0, 1.0)
        return np.clip(W * forms if augmented else W / sum_w + W * forms, 0.0, 1.0)

    def _hat_rows(self) -> tuple[NDArray, float, NDArray | None, bool]:
        """``W``, ``sum W`` and each row's quadratic form ``q`` of ``_hat_diag``.

        ``h = W / sum W + W q`` with ``q`` about the working-weighted centre, or ``h = W
        q`` where the last entry says ``q`` holds the intercept (a structured fit's
        augmented factor).  ``q`` is ``None`` with no total weight or no column.
        """
        X_a, W, _, augmented, _ = self._active_info
        W = np.asarray(W, dtype=np.float64)
        sum_w = float(np.sum(W))
        if sum_w <= 0.0 or X_a.shape[1] == 0:
            return W, sum_w, None, False
        factor = getattr(augmented, "augmented_factor", None)
        projection = self._face_projection
        if projection is not None:
            rows, _, inverse, _ = projection
            center = weighted_center(rows, W)
            return W, sum_w, quadratic_form_diagonal(rows, inverse, center=center), False
        if hasattr(factor, "row_quadratic_forms"):
            return W, sum_w, augmented_row_quadratic_forms(X_a, factor, W), True
        slopes = getattr(augmented, "slopes", None)
        slopes = np.asarray(augmented)[1:, 1:] if slopes is None else np.asarray(slopes)
        rank_info = getattr(self._result, "rank_info", None)
        if rank_info is not None and rank_info.face is not None:
            # The fit's own rows: leverage is the face fit's, while ``augmented`` is the
            # covariance, which holds no shape row.
            slopes = rank_info.augmented_inverse()
        center = weighted_center(X_a, W)
        return W, sum_w, quadratic_form_diagonal(X_a, slopes, center=center), False

    def _held_cooks_distance(self, held: HeldRows, denom: NDArray) -> NDArray:
        """Cook's distance on held rows from the likelihood score.

        There ``h = W g`` with ``W = w p'^2 / (p (1 - p))`` the likelihood's information
        (``_active_info``) and ``g`` the row's form of ``_hat_rows``, so ``w r^2 h`` is
        ``(w s)^2 g`` for the likelihood's score ``s``. Combining binary exponents
        preserves the result when intermediate products leave the float64 range.
        """
        _, sum_w, forms, augmented = self._hat_rows()
        index = held.index
        share = 1.0 / sum_w if sum_w > 0.0 else 0.0
        if forms is None:
            form = np.full(index.shape, share)
        else:
            form = forms[index] if augmented else share + forms[index]
        weights = self._weights[index]
        active = (weights > 0.0) & (form > 0.0)
        weight, score, form = weights[active], held.score[active], form[active]
        denominator = denom[index][active]
        w, w_exp = np.frexp(weight)
        s, s_exp = np.frexp(score)
        g, g_exp = np.frexp(form)
        d, d_exp = np.frexp(denominator)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            distance = np.ldexp((w * s) ** 2 * g / d, 2 * (w_exp + s_exp) + g_exp - d_exp)
            # At finite eta only the cloglog non-event score can overflow.
            far = np.isneginf(score)
            if np.any(far):
                log_score = held.eta[active][far] + np.log1p(-held.y[active][far])
                distance[far] = np.exp(
                    2 * (np.log(weight[far]) + log_score)
                    + np.log(form[far])
                    - np.log(denominator[far])
                )
        rows = np.zeros_like(weights)
        rows[active] = distance
        return rows

    @property
    def leverage(self) -> NDArray:
        """Compressed-row hat diagonal under the supplied evaluation weights.

        This is the influence of one weighted cell as represented in the
        compressed design, not the leverage of each literal expanded copy.
        It includes the intercept: ``sum(h)`` is the effective degrees of
        freedom of the rows in the solve, and every value is invariant to a
        shift of a column; rows excluded by the level hold have leverage 0.
        """
        return self._hat_diag

    @cached_property
    def cooks_distance(self) -> NDArray:
        """Compressed-row aggregate Cook's distance.

        Both the Pearson residual contribution and leverage correspond to
        deletion of the supplied weighted cell, rather than deletion of one
        literal expanded copy.
        """
        h = self._hat_diag
        if self._result.weight_exponent:
            if solver_dispersion(self._result) <= 0.0:
                return np.zeros_like(h)
            return (
                self.std_pearson_residuals**2
                * h
                / (self._result.free_df * np.maximum(1.0 - h, 1e-10))
            )
        r_p = self.residuals("pearson")
        p = self._result.free_df
        phi = self.phi
        denom = (1.0 - h) ** 2 * p * phi
        denom = np.where(denom > 0, denom, np.inf)
        held = self._held
        if held is None or self._current_information_underflowed:
            return r_p**2 * h / denom
        with np.errstate(over="ignore", invalid="ignore"):
            return held.patched(r_p**2 * h / denom, self._held_cooks_distance(held, denom))

    @cached_property
    def std_deviance_residuals(self) -> NDArray:
        """Standardized compressed-row deviance residuals.

        Equal to ``r_dev / sqrt(phi * (1 - h))`` using aggregate weighted
        residual and compressed-row leverage, so it represents deletion of the
        whole weighted cell rather than one literal expanded copy.
        """
        if self._result.weight_exponent:
            return self._unit_standardized_residuals("deviance")
        h = self._hat_diag
        r = self.residuals("deviance")
        scale = np.sqrt(self.phi * np.maximum(1.0 - h, 1e-10))
        return r / scale

    @cached_property
    def std_pearson_residuals(self) -> NDArray:
        """Standardized compressed-row Pearson residuals.

        Equal to ``r_pear / sqrt(phi * (1 - h))`` using aggregate weighted
        residual and compressed-row leverage, so it represents deletion of the
        whole weighted cell rather than one literal expanded copy.
        """
        if self._result.weight_exponent:
            return self._unit_standardized_residuals("pearson")
        h = self._hat_diag
        r = self.residuals("pearson")
        scale = np.sqrt(self.phi * np.maximum(1.0 - h, 1e-10))
        return r / scale

    def _unit_standardized_residuals(self, kind):
        weights = self._geometry_prior_weights
        if kind == "deviance":
            sign, d = self._signed_weighted_deviance(weights)
            r = sign * np.sqrt(d)
        else:
            r = np.sqrt(weights) * (self._y - self._mu) / np.sqrt(self._family.variance(self._mu))
            if self._held is not None:
                r = self._held.patched(r, self._held.pearson(weights))
        dispersion = solver_dispersion(self._result)
        exponent = -self._geometry_weight_exponent
        if self._result.solver_phi is not None:
            exponent += self._result.weight_exponent
        standardized = r / np.sqrt(dispersion * np.maximum(1.0 - self._hat_diag, 1e-10))
        return np.ldexp(standardized, exponent // 2)

    # ── Coefficient standard errors ──────────────────────────────

    @property
    def _current_contrast_estimable(self):
        """``RankDecomposition.is_estimable`` of the decomposition the coefficient mask
        was read from, over the fitted coefficients, or ``None``.
        """
        if not self._fit_geometry_matches:
            return fit_contrast_estimable(self._model, self._model._fit_inference_info)
        _ = self._active_info
        return self.__dict__.get("_contrast_estimable")

    @property
    def _current_information_underflowed(self) -> bool:
        """Whether float64 holds none of the likelihood's information on these rows
        (``clip_rows.information_underflowed``): no coefficient is then determined.
        """
        _ = self._active_info
        return bool(self.__dict__.get("_information_underflowed", False))

    @property
    def _current_intercept_centre(self) -> NDArray | None:
        """The public column mean that decomposition was centred on (``build_coef_rows``)."""
        if not self._fit_geometry_matches:
            return fit_intercept_centre(self._model, self._model._fit_inference_info)
        _ = self._active_info
        return self.__dict__.get("_intercept_centre")

    @cached_property
    def _current_coefficient_estimable(self) -> NDArray:
        """Coefficient estimability mask for reported standard errors.

        Uses the training fit's mask on rows or weights other than the fit's (``_error_record``).
        """
        shared = getattr(self._model, "_shared_noise", None) is not None
        if shared or not self._fit_geometry_matches:
            return np.asarray(self._model._fit_inference_info["coefficient_estimable"], dtype=bool)
        if self._current_information_underflowed:
            return np.zeros(len(self._result.beta), dtype=bool)
        cached = self.__dict__.get("_coefficient_estimable")
        if cached is not None:
            return cached
        rank_info = getattr(self._result, "rank_info", None)
        if rank_info is not None:
            return rank_info.coefficient_estimable()
        return np.ones(len(self._result.beta), dtype=bool)

    @cached_property
    def _coefficient_dispersion(self) -> float:
        """Dispersion for the quasi-likelihood SE accessor.

        Under ``cluster=``, the covariance already incorporates all shared noise, so this returns
        the fit's own scale.
        """
        if not self._known_scale or getattr(self._model, "_shared_noise", None) is not None:
            return max(float(solver_dispersion(self._result)), 0.0)
        if self._fit_geometry_matches:
            return self._pearson_dispersion
        model: Any = self._model
        weights = getattr(model, "_fit_weights", None)
        if weights is None:
            _ = self._active_info  # Raises naming the retained state required.
        from superglm.solvers.dispersion import CASE_WEIGHTS

        residual_df, _ = training_divisor(
            solved_weights(weights, self._result),
            self._result.free_df,
            partial(training_leverage, model),
            weight_semantics=self._weight_semantics,
        )
        # Scale into the fit inverse's objective unit, matching ``_pearson_dispersion``.
        unit = 0 if self._weight_semantics == CASE_WEIGHTS else self._result.weight_exponent
        return max(float(np.ldexp(model._fit_stats.pearson_chi2, unit)) / residual_df, 0.0)

    @cached_property
    def _pearson_dispersion(self) -> float:
        """Return Pearson's statistic divided by its residual df, using solved rows on training data."""
        from superglm.solvers.dispersion import CASE_WEIGHTS, pearson_dispersion_denominator

        denom_weights, edf = self._solve_counts
        if exponent := self._geometry_weight_exponent:
            scaled = np.ldexp(denom_weights, exponent)
            pearson = self._pearson_chi2(scaled)
            if self._weight_semantics == CASE_WEIGHTS:
                denom_weights = scaled
        else:
            pearson = self._pearson_chi2(denom_weights)
        semantics, own = self._weight_semantics, self._X is getattr(self._model, "_fit_X_ref", None)
        residual_df = pearson_dispersion_denominator(denom_weights, edf, weight_semantics=semantics)
        guard = getattr(self._model, "_fit_geometry_guard", None)
        rows = self._X, self._y, self._weights, self._offset
        if semantics == CASE_WEIGHTS and guard and guard.matches_training(*rows, own_frame=own):
            residual_df *= self._result.pearson_divisor_ratio or 1.0
            if self._known_scale:
                residual_df, _ = training_divisor(
                    denom_weights, edf, lambda: self._hat_diag, weight_semantics=semantics
                )
        return max(float(pearson) / residual_df, 0.0)

    def _se_unit_exponent(self, scaled):
        exponent = self._result.weight_exponent  # Every standard error uses the fit's covariance.
        if not scaled:
            return exponent
        if self._known_scale:
            from superglm.solvers.dispersion import CASE_WEIGHTS

            return exponent if self._weight_semantics == CASE_WEIGHTS else 0
        return exponent if getattr(self._result, "solver_phi", None) is None else 0

    def _restore_se_unit(self, errors, scaled):
        exponent = self._se_unit_exponent(scaled)
        return np.ldexp(errors, exponent // 2) if exponent else errors

    def _variance_standard_errors(self, variance, *, scaled):
        dispersion = self._coefficient_dispersion if scaled else 1.0
        if self._result.weight_exponent:
            return scaled_standard_errors(variance, dispersion, self._se_unit_exponent(scaled))
        value = dispersion * variance if scaled else variance
        return self._restore_se_unit(np.sqrt(np.maximum(value, 0.0)), scaled)

    @cached_property
    def coefficient_se(self) -> dict[str, NDArray]:
        """Per-group coefficient standard errors scaled by the fit's Pearson dispersion.

        Scaled by the training fit's Pearson dispersion for every family: for
        Poisson, binomial and negative binomial fits that is
        ``pearson_chi2 / residual_df`` under the fit's ``weight_semantics``; for
        Gaussian, gamma and Tweedie fits it is the fitted Pearson dispersion
        ``phi``. ``summary()`` uses the family's own scale instead (1 for
        Poisson, binomial and negative binomial; fitted ``phi`` otherwise). Use
        :attr:`coefficient_se_raw` to match ``summary()`` on Poisson, binomial
        and negative binomial fits; on estimated-scale families,
        :attr:`coefficient_se` matches ``summary()``.

        On rows or weights other than the training fit's, returns the training
        fit's standard errors. Inactive groups receive zeros. These standard
        errors are conditional on the selected penalised model and do not
        include model-selection uncertainty.
        """
        return self._group_standard_errors(self._groups, scaled=True)

    @cached_property
    def coefficient_se_raw(self) -> dict[str, NDArray]:
        """Per-group coefficient standard errors at unit dispersion (``phi = 1``).

        Equals ``summary()``'s coefficient standard errors for Poisson, binomial
        and negative binomial fits, without the Pearson dispersion scaling
        applied by :attr:`coefficient_se`. For Gaussian, gamma and Tweedie fits,
        this omits the fitted dispersion ``phi`` (use :attr:`coefficient_se` to
        match ``summary()``). Inactive groups receive zeros. On a ``cluster=``
        fit, these are the standard errors assuming independent rows.
        """
        return self._group_standard_errors(self._groups, scaled=False)

    @cached_property
    def _separated_coefficients(self) -> NDArray | None:
        from superglm.model.separated_levels import separated_coefficients

        return separated_coefficients(
            self._groups, self._model._specs, self._model._interaction_specs
        )

    def _group_standard_errors(self, groups, *, scaled: bool) -> dict[str, NDArray]:
        """Per-group SEs of the augmented covariance, times the dispersion when ``scaled``."""
        selected_names = selected_group_name_set(
            self._result,
            self._groups,
            penalty=fitted_penalty(self._model),
        )

        result: dict[str, NDArray] = {}
        separated = self._separated_coefficients
        for g in groups:
            if g.name not in selected_names:
                values = np.zeros(g.size)
            else:
                ag = next(ag for ag in self._error_record[1] if ag.name == g.name)
                var_diag = augmented_group_diagonal(self._augmented_inverse(scaled), ag)
                values = self._variance_standard_errors(var_diag, scaled=scaled)
                values[~self._current_coefficient_estimable[g.sl]] = np.nan
            if separated is not None:
                values[separated[g.sl]] = np.nan
            result[g.name] = values
        return result

    @cached_property
    def intercept_se(self) -> float:
        """Intercept standard error scaled by the fit's Pearson dispersion.

        Computed from the ``[0, 0]`` entry of the training fit's augmented
        covariance inverse, accounting for covariance between the intercept and
        all other coefficients. Scaled by the training fit's Pearson dispersion
        for every family (``pearson_chi2 / residual_df`` for Poisson, binomial
        and negative binomial; fitted ``phi`` for Gaussian, gamma and Tweedie).
        ``summary()`` uses the family's own scale instead (1 for Poisson,
        binomial and negative binomial; fitted ``phi`` otherwise): use
        :attr:`intercept_se_raw` to match ``summary()`` on known-scale families
        (on estimated-scale families, :attr:`intercept_se` matches
        ``summary()``).
        """
        return self._intercept_standard_error(scaled=True)

    @cached_property
    def intercept_se_raw(self) -> float:
        """Intercept standard error at unit dispersion (``phi = 1``).

        Equals ``summary()``'s intercept standard error for Poisson, binomial
        and negative binomial fits; for estimated-scale families it omits
        ``phi``.
        """
        return self._intercept_standard_error(scaled=False)

    def _intercept_standard_error(self, *, scaled: bool) -> float:
        separated = self._separated_coefficients
        if separated is not None and separated[-1]:
            return np.nan
        if (
            self._current_information_underflowed
            if self._fit_geometry_matches
            else getattr(self._result, "information_underflowed", False)
        ):
            return np.nan
        if getattr(self._result, "held_directions", None) is not None:
            # Uncentred intercept equals centred intercept minus ``centre @ beta``, as in summary().
            centre = np.asarray(self._current_intercept_centre)
            if not self._current_contrast_estimable(-centre, intercept=1.0):
                return np.nan
        shared = getattr(self._model, "_shared_noise", None)
        if shared is not None and shared.silent[0]:
            return np.nan
        icpt_var = float(self._augmented_inverse(scaled)[0, 0])
        if icpt_var <= 0:
            return 0.0
        return float(self._variance_standard_errors(icpt_var, scaled=scaled))

    def _feature_se_impl(
        self,
        name: str,
        n_points: int = 200,
        *,
        phi_scale: bool = True,
        _restore_units: bool = True,
    ) -> dict[str, Any]:
        """SE of the log-relativity curve/levels for a feature, from the coefficient covariance.

        Splines return ``{x, se_log_relativity}`` on a grid, categoricals
        ``{levels, se_log_relativity}``, numerics ``{se_coef}``. ``phi_scale=True`` uses the
        quasi-likelihood dispersion of :attr:`coefficient_se`.

        Parameters
        ----------
        name : str
            Feature name (e.g. "DrivAge"); a ``select=True`` spline's subgroups are gathered.
        """
        from superglm.features.categorical import Categorical
        from superglm.features.interaction import average_numbers

        groups = self._model._feature_groups(name)
        spec = self._model._specs[name]
        factor = isinstance(spec, Categorical)
        if factor and not average_numbers(name, self._model._interaction_specs):
            return {
                "levels": spec._non_base,
                "base_level": spec._base_level,
                "se_log_relativity": self._group_standard_errors(groups, scaled=phi_scale)[name],
            }
        exponent = self._se_unit_exponent(phi_scale)
        phi_unit = None
        if self._result.weight_exponent:
            phi_unit = self._coefficient_dispersion if phi_scale else 1.0
            if phi_unit > 0.0:
                phi_power = math.frexp(phi_unit)[1]
                phi_power -= phi_power & 1
                phi_unit = math.ldexp(phi_unit, -phi_power)
                exponent += phi_power
        if exponent and _restore_units:
            values = self._feature_se_impl(
                name, n_points, phi_scale=phi_scale, _restore_units=False
            )
            return {
                key: np.ldexp(value, exponent // 2) if key.startswith("se") else value
                for key, value in values.items()
            }
        from superglm.features.factor_smooth import population_curve_terms
        from superglm.features.numeric import Numeric
        from superglm.features.ordered_categorical import OrderedCategorical
        from superglm.features.piecewise import Piecewise
        from superglm.features.random_effect import RandomEffect
        from superglm.features.spline import _SplineBase
        from superglm.inference._term_covariance import (
            Determinacy,
            feature_se_from_cov,
            knot_map,
            withhold_undetermined,
        )

        # Inactive feature: return zeros (all subgroups zeroed)
        selected_names = selected_group_name_set(
            self._result,
            self._groups,
            penalty=fitted_penalty(self._model),
        )
        if factor or (isinstance(spec, OrderedCategorical) and spec.basis == "spline"):
            XtWX_inv_aug, active_groups = self._augmented_inverse(phi_scale), self._error_record[1]
            phi = (
                phi_unit
                if phi_unit is not None
                else (self._coefficient_dispersion if phi_scale else 1.0)
            )
            se = feature_se_from_cov(
                name,
                covariance_slope_view(XtWX_inv_aug, scale=phi),
                active_groups,
                self._result,
                self._groups,
                self._model._specs,
                self._model._interaction_specs,
                n_points=n_points,
                determines=Determinacy(
                    self._current_coefficient_estimable, self._current_contrast_estimable
                ),
            )
            levels = spec._non_base if factor else spec._ordered_levels
            if factor:
                se = se[[list(spec._levels).index(level) for level in levels]]
            return {"levels": levels, "base_level": spec._base_level, "se_log_relativity": se}

        if not any(group.name in selected_names for group in groups):
            if isinstance(spec, _SplineBase):
                x_grid = np.linspace(spec._lo, spec._hi, n_points)
                return {"x": x_grid, "se_log_relativity": np.zeros(n_points)}
            elif isinstance(spec, Piecewise):
                return {
                    "x": spec._knots.copy(),
                    "se_log_relativity": np.zeros(spec._knots.size),
                }
            else:
                return {"se_coef": 0.0}

        # Gather covariance from all active subgroups (use augmented inverse)
        XtWX_inv_aug, active_groups = self._augmented_inverse(phi_scale), self._error_record[1]
        phi = (
            phi_unit
            if phi_unit is not None
            else (self._coefficient_dispersion if phi_scale else 1.0)
        )
        active_subs = without_level(ag for ag in active_groups if ag.feature_name == name)
        if not active_subs:
            if isinstance(spec, _SplineBase):
                x_grid = np.linspace(spec._lo, spec._hi, n_points)
                return {"x": x_grid, "se_log_relativity": np.zeros(n_points)}
            elif isinstance(spec, Piecewise):
                return {
                    "x": spec._knots.copy(),
                    "se_log_relativity": np.zeros(spec._knots.size),
                }
            else:
                return {"se_coef": 0.0}

        indices = np.concatenate([np.arange(ag.start, ag.end) for ag in active_subs])
        aug_indices = indices + 1  # offset by 1 for intercept row/col
        if isinstance(spec, RandomEffect):
            se = feature_se_from_cov(
                name,
                covariance_slope_view(XtWX_inv_aug, scale=phi),
                active_groups,
                self._result,
                self._groups,
                self._model._specs,
                self._model._interaction_specs,
            )
            return {"se": se}
        # Each error the fit does not determine is NaN, as on the summary's rows.
        determines = Determinacy(
            self._current_coefficient_estimable, self._current_contrast_estimable
        )
        if isinstance(spec, _SplineBase) and population_curve_terms(
            name, self._model._interaction_specs
        ):
            se = feature_se_from_cov(
                name,
                covariance_slope_view(XtWX_inv_aug, scale=phi),
                active_groups,
                self._result,
                self._groups,
                self._model._specs,
                self._model._interaction_specs,
                n_points=n_points,
                determines=determines,
            )
            return {"x": curve_grid(spec, n_points), "se_log_relativity": se}
        Cov_g = phi * covariance_selected_block(XtWX_inv_aug, aug_indices)
        active_cols = _active_feature_columns(name, groups, active_subs)
        columns = groups[0].start + active_cols

        if isinstance(spec, _SplineBase):
            x_grid = curve_grid(spec, n_points)
            M = np.asarray(spec.transform(x_grid), dtype=np.float64)
            M = M[:, active_cols]

            Q = M @ Cov_g
            se = np.sqrt(np.maximum(np.sum(Q * M, axis=1), 0.0))
            return {
                "x": x_grid,
                "se_log_relativity": withhold_undetermined(se, determines, columns, M),
            }

        elif isinstance(spec, Piecewise):
            # One SE per knot with a hard zero at the base, matching
            # `term_inference(...).se_log_relativity`; the unlabelled `{"se": diag}` fallback has
            # no knot vector, so zipping it against knots misaligns every SE from the base onward.
            M = knot_map(spec)
            Q = M @ Cov_g
            se = np.sqrt(np.maximum(np.sum(Q * M, axis=1), 0.0))
            return {
                "x": spec._knots.copy(),
                "se_log_relativity": withhold_undetermined(se, determines, columns, M),
            }

        elif isinstance(spec, Numeric):
            se = np.array([np.sqrt(max(Cov_g[0, 0], 0.0))])
            return {
                "se_coef": float(withhold_undetermined(se, determines, columns, np.ones((1, 1)))[0])
            }

        else:
            se = np.sqrt(np.maximum(np.diag(Cov_g), 0.0))
            return {"se": withhold_undetermined(se, determines, columns, np.eye(se.size))}

    def feature_se(self, name: str, n_points: int = 200) -> dict[str, Any]:
        """Standard error of a feature's curve, levels or coefficient, scaled by Pearson dispersion.

        Scaled by the training fit's Pearson dispersion for every family, using
        the same dispersion convention as :attr:`coefficient_se`. ``summary()``
        uses the family's own scale instead (1 for Poisson, binomial and
        negative binomial; fitted ``phi`` for Gaussian, gamma and Tweedie).
        There is no ``_raw`` feature accessor on :class:`ModelMetrics`: use
        :meth:`SuperGLM.term_inference` or :meth:`SuperGLM.relativities` (with
        ``with_se=True``) for feature standard errors on ``summary()``'s scale,
        and :attr:`coefficient_se_raw` for raw per-coefficient standard errors.

        Raises ``RuntimeError`` for a term carrying a post-fit shape repair,
        where ``summary()`` also withholds standard errors.
        """
        from superglm.model.explain_ops import _shape_repaired

        if _shape_repaired(self._model, name):
            raise RuntimeError(
                f"Feature {name!r} carries a post-fit shape repair, so its standard errors "
                "would be propagated from the unconstrained fit's covariance around "
                "constrained coefficients -- the quantity summary() withholds for this term. "
                "Fit the constraint (Constraint.fit.*) if you need a band."
            )
        from superglm.model.fit_ops import _ensure_factor_smooth_levels_recorded

        _ensure_factor_smooth_levels_recorded(self._model)
        return self._feature_se_impl(name, n_points=n_points, phi_scale=True)

    # ── Summary ───────────────────────────────────────────────────

    def _build_coef_rows(self, alpha: float = 0.05) -> list[_CoefRow]:
        """Build coefficient table rows for the summary, on the fit's own rows and weights."""
        X_a, W, _, fit_inverse, active_groups = self._active_info
        wood_inference = _requires_wood_inference(self._model, active_groups)
        R_a = self._active_R_factor if wood_inference else None
        edf, edf1 = self._influence_edf
        uses_fitted_rank = self._working_weights_match_fit(W)
        selected_names = {group.name for group in active_groups}
        centered_data_gram = self.__dict__.get("_active_centered_data_gram")
        precomputed_moments = (
            (np.empty((0, 0)), np.empty(0), centered_data_gram)
            if centered_data_gram is not None
            else None
        )
        from superglm.model.report_ops import (
            _withhold_repaired_term_inference,
            mark_binding_rules,
            mark_interaction_rules,
            rules_enforced,
            shape_repaired_feature_names,
        )

        repaired = shape_repaired_feature_names(self._model)
        group_edf_map = dict(self._result.rank_info.group_edf) if uses_fitted_rank else None
        if uses_fitted_rank and self._model._result is self._result:
            # Include levels held by a REML fit, which its rank record omits.
            group_edf_map = dict(self._model._fit_inference_info["group_edf_map"])
        rows = build_coef_rows(
            groups=self._groups,
            specs=self._model._specs,
            interaction_specs=self._model._interaction_specs,
            result=self._result,
            X_a=X_a,
            W=W,
            XtWX_inv_aug=self._unscaled_covariance,
            active_groups=active_groups,
            known_scale=self._known_scale,
            group_edf_map=group_edf_map,
            reml_lambdas=getattr(self._model, "_reml_lambdas", None),
            lambda2=fitted_lambda2(self._model),
            n_obs=self.n_obs,
            alpha=alpha,
            monotone_repairs=repaired,
            rules_enforced=rules_enforced(self._model),
            change_points=getattr(self._model, "_change_points", None),
            # A shape repair republishes coefficients from a constrained
            # estimator; the marker and the withholding that go with it belong
            # on every summary surface, not only ``model.summary()``.
            precomputed_R_a=R_a,
            precomputed_edf=edf,
            precomputed_edf1=edf1,
            precomputed_design_moments=precomputed_moments,
            test_bases=term_test_bases(self._model) if wood_inference else None,
            closed_influence=(
                self._model._fit_inference_info.get("closed_influence")
                if self._reads_retained_covariance
                else None
            ),
            fit_inverse=fit_inverse,
            coefficient_estimable_override=self._current_coefficient_estimable,
            contrast_estimable=self._current_contrast_estimable,
            information_underflowed=self._current_information_underflowed,
            intercept_centre=self._current_intercept_centre,
            shared_noise=getattr(self._model, "_shared_noise", None),
            selected_group_names=selected_names,
            group_matrices=(
                self._dm.group_matrices if self._uses_fit_design and self._dm is not None else None
            ),
            sample_weights=self._solve_counts[0],
            weight_semantics=self._weight_semantics,
            selection_shrunk_group_names=selection_shrunk_group_names(
                fitted_penalty(self._model), self._groups
            ),
        )
        _withhold_repaired_term_inference(rows, repaired)
        mark_binding_rules(self._model, rows)
        mark_interaction_rules(self._model, rows)
        if getattr(self._model, "_editor_inference_stale", False):
            # A hand edit is held to no rule, so no line says what a rule reaches.
            for row in rows:
                if row.monotone_reaches or row.monotone_held:
                    row.monotone = None
        return rows

    def summary(
        self,
        alpha: float = 0.05,
        detail: str = "compact",
        level_display: str = "expanded",
    ) -> ModelSummary:
        """Formatted model summary with coefficient table.

        The rendered table uses fitted-family covariance (``phi=1`` for known-scale families,
        the fitted ``phi`` otherwise), not the Pearson quasi-likelihood accessors
        :attr:`coefficient_se`, :attr:`intercept_se` or :attr:`feature_se`. The dict-like
        ``standard_errors`` payload keeps the ``coefficient_se`` key for the explicit
        quasi-likelihood accessor.

        Parameters
        ----------
        alpha : float
            Significance level for confidence intervals (default 0.05 → 95% CI).
        detail : str
            ``"compact"`` (default) shows one row per spline group; ``"full"`` adds
            per-coefficient rows (ASCII inline; HTML as a pre-expanded ``<details>``).
        level_display : str
            ``"expanded"`` (default) shows exact original levels; ``"grouped"`` shows one
            row per fitted group with a membership legend.

        Returns
        -------
        ModelSummary
            Object with ``__str__`` (ASCII), ``_repr_html_`` (HTML), and dict-like access.
        """
        from superglm.inference.summary_levels import (
            build_level_universes,
            build_summary_level_display,
            validate_level_display,
        )

        level_display = validate_level_display(level_display)
        shared = getattr(self._model, "_shared_noise", None) is not None
        data = {
            # Same record as `model.summary()`: the two payloads are read as one
            # surface and are tested for agreement.
            "level_universes": build_level_universes(
                self._model._specs, self._model._interaction_specs
            ),
            "information_criteria": {
                "log_likelihood": self.log_likelihood,
                "null_log_likelihood": self.null_log_likelihood,
                "aic": self.aic,
                "bic": self.bic,
                "aicc": self.aicc,
                "ebic": self.ebic(),
            },
            "deviance": {
                "deviance": self.deviance,
                "null_deviance": self.null_deviance,
                "explained_deviance": self.explained_deviance,
            },
            "fit": {
                "phi": self.phi,
                "phi_likelihood": self.phi_likelihood,
                "effective_df": self.effective_df,
                "aic_df": self.aic_df,
                "pearson_chi2": self.pearson_chi2,
                "n_obs": self.n_obs,
                "n_active_groups": self.n_active_groups,
            },
            "standard_errors": {
                "coefficient_se": self.coefficient_se,
                "coefficient_se_raw": self.coefficient_se_raw,
                "coefficient_se_scale": "clusters" if shared else "quasi-likelihood",
                "rendered_coefficient_se_scale": "clusters" if shared else "fitted-family",
            },
            "diagnostic_contract": {
                "deviance_pearson_residuals": "compressed-row aggregate",
                "response_working_quantile_residuals": "per-row",
                "leverage_standardized_residuals_cooks_distance": (
                    "compressed weighted-cell deletion"
                ),
            },
        }
        from superglm.model.report_ops import (
            add_change_points,
            add_shared_noise,
            how_fitted,
            rules_enforced,
        )

        reach = rule_reach_record(
            self._groups,
            self._model._specs,
            self._model._interaction_specs,
            rules_enforced=rules_enforced(self._model),
            placements=getattr(self._model, "_change_points", None),
        )
        if reach is not None and not getattr(self._model, "_editor_inference_stale", False):
            data["rule_reach"] = reach

        link_name = type(self._link).__name__
        if link_name.endswith("Link"):
            link_name = link_name[:-4]

        model_info = {
            "family": type(self._family).__name__,
            "link": link_name,
            **how_fitted(self._model),
            "n_obs": self.n_obs,
            "effective_df": self.effective_df,
            **self._counted.summary_info(self._likelihood_size),
            "phi": self.phi,
            "phi_method": scale_method(self._result),
            "phi_likelihood": self.phi_likelihood,
            "phi_likelihood_method": likelihood_scale_method(self._result),
            "pearson_divisor_ratio": self._result.pearson_divisor_ratio,
            "deviance": self.deviance,
            "log_likelihood": self.log_likelihood,
            "aic": self.aic,
            "aicc": self.aicc,
            "bic": self.bic,
            "ebic": self.ebic(),
            "standard_error_note": self._standard_error_note(),
        }

        add_change_points(self._model, data, model_info)
        add_shared_noise(self._model, data, model_info)

        # NB theta profile info
        nb_pr = getattr(self._model, "_nb_profile_result", None)
        if nb_pr is not None:
            model_info.update(reported_size(nb_pr, alpha))

        # Tweedie p profile info
        tw_pr = getattr(self._model, "_tweedie_profile_result", None)
        if tw_pr is not None:
            ci, ci_status = cached_tweedie_profile_ci(tw_pr, alpha)
            model_info["tweedie_p"] = tw_pr.p_hat
            model_info["tweedie_p_ci"] = ci
            model_info["tweedie_p_ci_status"] = ci_status
            model_info["tweedie_phi"] = tw_pr.phi_hat

        from superglm.model.report_ops import (
            _drop_repaired_basis_detail,
            add_blank_notes,
            add_thin_factor_note,
            shape_repaired_feature_names,
        )

        specs = self._model._specs
        if self._fit_geometry_matches:
            coef_rows = self._build_coef_rows(alpha=alpha)
            add_blank_notes(self._model, coef_rows, model_info, alpha)
            add_thin_factor_note(self._model, coef_rows, model_info)

            XtWX_inv_aug, active_groups = self._unscaled_covariance, self._active_info[4]
            basis_detail = build_basis_detail(
                groups=self._groups,
                specs=specs,
                interaction_specs=self._model._interaction_specs,
                result=self._result,
                XtWX_inv_aug=XtWX_inv_aug,
                active_groups=active_groups,
                known_scale=self._known_scale,
                alpha=alpha,
                coefficient_estimable_override=self._current_coefficient_estimable,
                selected_group_names={group.name for group in active_groups},
                shared_noise=getattr(self._model, "_shared_noise", None),
            )
            # `build_basis_detail` is an independent pass, so without this `summary()` would print
            # per-coefficient detail for exactly the quantities a term row withholds.
            _drop_repaired_basis_detail(
                basis_detail, self._groups, shape_repaired_feature_names(self._model)
            )
        else:
            # Reuse the training fit's coefficient table so errors, tests and intervals belong to it.
            own = self._model.summary(alpha=alpha, detail=detail)
            coef_rows, basis_detail = own._coef_rows, own._basis_detail
            model_info["blank_notes"] = own._info.get("blank_notes")
            model_info["report_notes"] = [
                *own._info.get("report_notes", ()),
                "Coefficients, standard errors, tests and intervals come from the training fit "
                "because they describe its estimates; counts, deviance and likelihood are "
                "computed on the supplied rows and weights.",
            ]

        level_presentation = build_summary_level_display(
            coef_rows,
            specs=specs,
            groups=self._groups,
            level_display=level_display,
        )
        return ModelSummary(
            data,
            model_info,
            coef_rows,
            alpha=alpha,
            detail=detail,
            basis_detail=basis_detail,
            level_presentation=level_presentation,
        )
