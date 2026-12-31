"""Shared build-path helpers for spline feature specs."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from superglm._group_matrix import _group_matrix_support as row_supports
from superglm.features._spline_config import (
    clear_scop_state,
    fit_time_select_message,
    warn_scop_retired,
)
from superglm.features._spline_identifiability import (
    apply_identifiability,
    apply_identifiability_for_spec,
    build_identifiability_projection_for_spec,
    null_explicit_coordinates,
    term_null_basis,
)
from superglm.features._spline_penalties import _gapped_rank, structural_penalty_ranks
from superglm.features._spline_select import build_select
from superglm.features._spline_subclass_ops import prepare_shape_rules
from superglm.features._stretch import stretch_rows
from superglm.features.constraint import postfit_token, reaches_interactions, rules_of
from superglm.features.points import columns, points_of
from superglm.types import GroupInfo, LinearConstraintSet, NullCoordinates, TensorMarginalInfo

# Largest norm share of its raw basis that a centred curve may keep and count as rounding in
# ``stands_still``. Measured across 400 random curves, a column holding one value keeps at most
# 6e-16, while one moving by 1e-10 of the curve's range keeps about 1.5e-9. Setting the cut-off
# to 2**-40 (about 9e-13, midway on a log scale) also catches a constant column that carries
# rounding of its own.
STILL = 2.0**-40


def build_multi_m_components(
    *,
    m_orders: tuple[int, ...],
    build_penalty_for_order: Callable[[int], NDArray],
    apply_constraints: Callable[[Any, NDArray], tuple[Any, NDArray, int, NDArray | None]],
    apply_identifiability: Callable[[NDArray, NDArray | None], tuple[NDArray, int, NDArray | None]],
) -> list[tuple[str, NDArray]]:
    """Build per-order penalty components through shared constraint projections."""
    components: list[tuple[str, NDArray]] = []
    for order in m_orders:
        omega_raw = build_penalty_for_order(order)
        _, omega_c, _, constraint_proj = apply_constraints(None, omega_raw)
        omega_c, _, _ = apply_identifiability(omega_c, constraint_proj)
        components.append((f"d{order}", omega_c))
    return components


def _uses_fit_time_shape_constraints(spec: Any) -> bool:
    """Whether the spec requests any fit-time shape-constrained build path."""
    return any(rule.mode == "fit" for rule in rules_of(spec))


def shape_engine(spec: Any) -> Literal["qp"] | None:
    """The engine that fits ``spec``'s fit-time shape constraint, or None.

    ``"qp"`` for every basis that states its shape as rows on the raw
    coefficients. None without a fit-time constraint, or when no engine can
    build it.
    """
    if not _uses_fit_time_shape_constraints(spec):
        return None
    if hasattr(spec, "_build_monotone_constraints_raw"):
        return "qp"
    return None


def saved_on_scop(spec: Any) -> bool:
    """Whether ``spec`` is a spline saved fitted on SCOP, not yet built since.

    A P-spline pickled by 0.41.0 or earlier, before ``shape_engine`` existed,
    reads the class default None; one pickled by a later build that still had
    SCOP keeps the ``"scop"`` it was declared with, which a spline constructed
    now never stores (it warns and stores ``"qp"``).  A spline declared with
    no kind that such a fit built as one is marked None when it loads
    (``mark_kindless_saved_on_scop``).
    """
    return _uses_fit_time_shape_constraints(spec) and getattr(spec, "shape_engine", "qp") in (
        None,
        "scop",
    )


def held_splines(spec: Any) -> list[Any]:
    """The splines ``spec`` holds: itself, or an ordered term's declared basis and its built copy.

    An ordered term builds its ``_spline``, a copy of the declared
    ``_spline_obj`` clamped to its levels, which the editor clones again;
    both carry the basis's ``shape_engine``.
    """
    from superglm.features.ordered_categorical import OrderedCategorical

    if not isinstance(spec, OrderedCategorical):
        return [spec]
    held = (getattr(spec, "_spline_obj", None), getattr(spec, "_spline", None))
    return [spline for spline in held if spline is not None]


def mark_kindless_saved_on_scop(model) -> None:
    """Mark each kindless declaration that ``model``'s saved fit built as a SCOP P-spline.

    A spline declared with no kind beside a constrained P-spline was once
    fitted as a ``ps`` on SCOP. Every refit now builds the declaration as it
    reads (a ``cr`` on the QP), so its first build warns. An ordered term's
    declared basis is marked alike and its fitted spec takes the declaration
    back as ``_spline_obj``; its built ``_spline`` stays the ``ps``, which
    predicts as saved.
    """
    import copy

    from superglm.features.ordered_categorical import OrderedCategorical
    from superglm.features.spline import PSpline

    specs = getattr(model, "_specs", None) or {}
    templates = getattr(getattr(model, "_config", None), "feature_templates", ())
    for name, template in templates:
        fitted = specs.get(name)
        ordered = isinstance(fitted, OrderedCategorical) and isinstance(
            template, OrderedCategorical
        )
        fitted_basis = getattr(fitted, "_spline_obj", None) if ordered else fitted
        declared = getattr(template, "_spline_obj", None) if ordered else template
        if not (
            isinstance(fitted_basis, PSpline)
            and saved_on_scop(fitted_basis)
            and not isinstance(declared, PSpline)
            and getattr(declared, "_kindless_args", None) is not None
            and _uses_fit_time_shape_constraints(declared)
        ):
            continue
        for spline in held_splines(template):
            spline.shape_engine = None
        if ordered:
            fitted._spline_obj = copy.deepcopy(declared)


def _warn_if_saved_on_scop(spec: Any, feature_name: str | None) -> None:
    """Warn once that a spline saved fitted on SCOP (``saved_on_scop``) now fits on the QP.

    The build marks the spec ``"qp"``, which stops a second build of the same
    spec warning again, and a fit that commits marks the model's template
    (``fit_state._scop_templates_marked_qp``), so a saved model warns once,
    not on every refit.
    """
    if saved_on_scop(spec):
        warn_scop_retired(saved=True, feature_name=feature_name)
        spec.shape_engine = "qp"


def _raise_if_unsupported_fit_shape_constraint(spec: Any) -> None:
    """Reject fit-time shape constraints that no current engine can build, or under ``select``."""
    if not _uses_fit_time_shape_constraints(spec):
        return
    if shape_engine(spec) is not None:
        if spec.select:
            raise NotImplementedError(fit_time_select_message(rules_of(spec)))
        return
    rules = rules_of(spec)
    token = postfit_token(rules)
    if token:
        raise NotImplementedError(
            f"Fit-time {rules.describe()} constraints are not implemented yet. Use {token} instead."
        )
    raise NotImplementedError(
        f"Fit-time {rules.describe()} constraints are not implemented for this spline kind yet. "
        "Constraint.postfit repairs one whole-curve shape and cannot take them; "
        "use kind='cr', kind='ps' or kind='bs', or drop the rules."
    )


def qp_geometry(
    spec: Any, engine: str | None, projection: NDArray | None
) -> tuple[LinearConstraintSet | None, str | None, NDArray | None]:
    """The QP rows, engine tag and raw-to-solver map a built group carries, or three Nones.

    A group with no inequality row has no work for the QP and takes the ordinary
    route: a term whose rules all went into its basis (a flat stretch) holds them
    there, and a constrained group would be refused under a selection penalty and
    fitted by the direct solver for nothing. A term with a change point carries the
    tag without rows too, because the fit gives it rows once it has a position.
    """
    if engine != "qp":
        return None, None, None
    raw = spec._build_monotone_constraints_raw()
    if raw.A.shape[0] == 0:
        return (None, "qp", projection) if rules_of(spec).change_points else (None, None, None)
    return (raw if projection is None else raw.compose(projection)), "qp", projection


def counted_rows(x: NDArray, weight: NDArray | None) -> tuple[NDArray, NDArray | None]:
    """Return positive-weight entries of ``x`` and their weights, or ``None`` when all kept weights equal 1."""
    if weight is None:
        return x, None
    weight = np.asarray(weight, dtype=np.float64).ravel()
    kept = weight > 0.0
    x, weight = np.asarray(x)[kept], weight[kept]
    return x, None if np.all(weight == 1.0) else weight


def value_counts(x: NDArray, weight: NDArray | None) -> tuple[NDArray, NDArray[np.float64]]:
    """Return the sorted distinct values of ``x`` and the total ``weight`` (or row count) at each."""
    if weight is None or np.all(weight == 1.0):  # Unit weights need counts only.
        support, counts = np.unique(x, return_counts=True)
        return support, counts.astype(np.float64)
    support, index = np.unique(x, return_inverse=True)
    return support, np.bincount(index, weights=weight)


def training_basis_mean(spec: Any, x: NDArray, weight: NDArray | None = None) -> NDArray:
    """The mean of the raw basis over the training rows ``x``, each counted ``weight`` times.

    ``m @ c`` is the average of the curve ``c`` that its printed values leave
    out. Evaluated once per distinct value.
    """
    support, counts = value_counts(np.asarray(x, dtype=np.float64).ravel(), weight)
    stretch = spec._stretch_inside is not None
    basis = stretch_rows(spec, support) if stretch else spec._basis_matrix(support)
    total = np.asarray(basis.T @ counts, dtype=np.float64).ravel()
    return total / float(counts.sum())


def average_row(spec: Any, x: NDArray, weight: NDArray | None) -> NDArray:
    """Return ``training_basis_mean`` followed by the means of any spline point columns."""
    mean = training_basis_mean(spec, x, weight)
    if points_of(spec):
        mean = np.append(mean, np.average(columns(spec, x), axis=0, weights=weight))
    return mean


def _store_training_basis_mean(spec: Any, x: NDArray, sample_weight: NDArray | None) -> None:
    """Store the training basis mean for fit-time relativity caps and anchors, or clear it if absent.

    Computes the mean over the build's geometry weights (``dm_builder.knot_geometry_weight``:
    counts under frequency weights, 1 per positive-weight row otherwise), matching the printed
    curve's centre (``runtime_canonicalize._centring_weight``). Later rebuilds of constraint
    rows reuse this stored mean.
    """
    centred = _uses_fit_time_shape_constraints(spec) and any(
        rule.kind in ("cap", "anchor") for rule in rules_of(spec)
    )
    if not centred:
        spec._training_basis_mean = None
        return
    x, sample_weight = counted_rows(x, sample_weight)
    spec._training_basis_mean = average_row(spec, x, sample_weight)
    if spec._given is not None:
        given = spec._given(np.asarray(x, dtype=np.float64))
        spec._given_mean = float(np.average(given, weights=sample_weight))
        spec._given_crossed = [
            (other, along and along.less_average(x, sample_weight), across)
            for other, along, across in spec._given_crossed
        ]


def _is_unpenalised(omega: NDArray) -> bool:
    """Whether a built penalty is identically zero.

    Only polynomial ranges covering every knot interval produce one. The term
    is then an unpenalised polynomial and is built like a parametric term,
    with no penalty matrix, so REML has no smoothing parameter to estimate.
    """
    return not np.any(omega)


def _with_row_support(info: GroupInfo, value_rows, index: NDArray | None, basis) -> GroupInfo:
    """``info`` with the row support of ``basis``, found on its rows per value (``value_rows``).

    Only while ``info`` holds ``basis``, which ``value_rows[index]`` is.
    """
    if index is not None and info.columns is basis:
        info.row_support = row_supports.detect_cell_support(
            value_rows,
            index,
            nnz=int(basis.nnz),
            replaced_bytes=row_supports.stored_csr_bytes(basis),
        )
    return info


def _interaction_projection(
    spec: Any,
    centred: Callable[[NDArray | None], NDArray | None],
    omega_raw: NDArray,
    projection: NDArray | None,
) -> NDArray | None:
    """The projection interactions inherit: the main effect's, less flat stretches that stay in it.

    ``projection`` is the main effect's constraint and identifiability
    projection. Flat stretches bind the main-effect curve only unless the
    term's rules reach its interactions, so with flat rows that do not reach
    the interaction projection is rebuilt from the other equality rows, by ``centred``.
    """
    if spec._flat_rows is None or not spec._flat_rows.shape[0] or reaches_interactions(spec):
        return projection
    _, _, _, constraint = spec._apply_constraints(None, omega_raw, main_effect=False)
    return centred(constraint)


def build_group_info(
    spec: Any,
    x: NDArray,
    sample_weight: NDArray | None = None,
    *,
    find_row_support: bool = False,
    precision_weight: NDArray | None = None,
    feature_name: str | None = None,
) -> GroupInfo | list[GroupInfo]:
    """Build the main GroupInfo payload for a spline spec.

    The basis is evaluated once per distinct value of ``x`` and gathered to
    its rows (``distinct_values``).  ``find_row_support`` also finds its row
    support on those rows (``GroupInfo.row_support``), for the design
    builder to store without scanning the basis.
    """
    _raise_if_unsupported_fit_shape_constraint(spec)
    _warn_if_saved_on_scop(spec, feature_name)
    clear_scop_state(spec)
    engine = shape_engine(spec)

    x = np.asarray(x, dtype=np.float64).ravel()
    spec._place_knots(x, sample_weight)
    spec._validate_m_orders_build()
    prepare_shape_rules(spec, stacklevel=3, feature_name=feature_name)
    _store_training_basis_mean(spec, x, sample_weight)
    distinct = row_supports.distinct_values(x)
    if distinct is None:
        value_rows = index = None
        basis = spec._basis_matrix(x).tocsr()
    else:
        value_rows = spec._basis_matrix(distinct[0]).tocsr()
        index = distinct[1] if find_row_support else None
        basis = row_supports.gather_rows(value_rows, distinct[1])
    full = basis

    if spec.select:
        info = build_select(spec, x, basis, sample_weight)
        info.structural_ranks = structural_penalty_ranks(spec, info)
        return _with_row_support(info, value_rows, index, full)

    omega_raw = spec._build_penalty()
    basis, omega, n_cols, projection = spec._apply_constraints(basis, omega_raw)
    omega, n_cols, projection = apply_identifiability_for_spec(
        spec,
        x,
        omega,
        projection,
        sample_weight,
    )
    centred = partial(_centred_on_rows, spec, x, sample_weight)
    spec._interaction_projection = _interaction_projection(spec, centred, omega_raw, projection)

    penalty_components = None
    if len(spec._m_orders) > 1:
        penalty_components = build_multi_m_components(
            m_orders=spec._m_orders,
            build_penalty_for_order=spec._build_penalty_for_order,
            apply_constraints=spec._apply_constraints,
            apply_identifiability=lambda penalty, constraint: apply_identifiability_for_spec(
                spec, x, penalty, constraint, sample_weight
            ),
        )
        omega = cast(
            NDArray,
            sum(component_omega for _, component_omega in penalty_components),
        )
    if _is_unpenalised(omega):
        omega, penalty_components = None, None

    constraints, monotone_engine, raw_to_solver_map = qp_geometry(spec, engine, projection)

    info = GroupInfo(
        columns=basis,
        n_cols=n_cols,
        penalty_matrix=omega,
        reparametrize=(spec.penalty == "ssp"),
        projection=projection,
        penalty_components=penalty_components,
        constraints=constraints,
        monotone_engine=monotone_engine,
        raw_to_solver_map=raw_to_solver_map,
    )
    # Knots and centring use geometry weights. Visibility asks whether the
    # solver's weighted observations identify the unpenalised columns.
    weights = sample_weight if precision_weight is None else precision_weight
    if distinct is None:
        finish_penalties(spec, info, full, weights)
    else:
        counts = np.bincount(distinct[1], weights=weights, minlength=len(distinct[0]))
        finish_penalties(spec, info, value_rows, counts)
    return _with_row_support(info, value_rows, index, full)


def finish_penalties(spec: Any, info: GroupInfo, basis, weights: NDArray | None) -> GroupInfo:
    """``info`` with the spec's lambda policies, the rank of each named penalty and its null basis.

    A ``lambda_policy`` names a one-penalty term's penalty ``"wiggle"``, and the
    ranks are keyed by penalty name, so they are found after it. Each raw design
    row in ``basis`` carries the combined weight of the observations it represents.
    """
    if (
        spec._lambda_policy is not None
        and info.penalty_components is None
        and info.penalty_matrix is not None
    ):
        info.penalty_components = [("wiggle", info.penalty_matrix)]
        info.component_types = {"wiggle": "difference"}
    info.lambda_policies = spec._resolve_lambda_policies(info)
    info.structural_ranks = structural_penalty_ranks(spec, info)
    info.still = stands_still(basis, weights, info.projection)
    info.null_coordinates = declared_null_coordinates(spec, info, basis, weights)
    return info


def declared_null_coordinates(
    spec: Any, info: GroupInfo, basis, weights: NDArray | None
) -> NullCoordinates | None:
    """The term's exact penalty null spaces and penalty roots in ``info``'s coordinates, if stated.

    A built-in kind states, for each penalty order, the raw polynomials the
    penalty annihilates (``_penalty_null_basis``) and its square root
    (``_penalty_root_for_order``). ``term_null_basis`` keeps the polynomials
    the constraints and centring leave, which must account for the whole
    null space each penalty's rank leaves: the structural rank where the
    kind declares one, else the penalty's own rank across a gap (a
    difference penalty's spectrum resolves it). A multi-order term's null
    spaces nest, the polynomials of lower degree inside those of higher, so
    its penalties share one basis (``_nested_null_basis``). A subclass may
    build other penalties, so it states none.

    The null directions are unpenalised, so only the rows can identify them:
    ``d`` centred polynomial directions need ``d + 1`` distinct values among
    the rows of positive weight. With fewer, a null coordinate's column is
    zero but for rounding, and an exactly unpenalised one would be fitted to
    that rounding; such a term states none.

    A main curve whose column stands still (holds one value over the rows of
    positive weight, ``info.still``) states its null coordinates anyway. The
    design builder writes its rows as exact zeros, so no rounding is left to
    fit.

    A basis function that no row of positive weight reaches has an exactly
    zero data column, and where the penalty does not reach it either (a zero
    lambda) the fit's rank counts it exactly. No orthogonal ``T`` keeps both
    that column and the null basis on coordinate axes, because the
    polynomials have coefficients inside and outside the empty support (their
    projectors do not commute), so a rotation would leave that count to
    rounding; such a term states none and keeps the data's coordinates.

    Centring cancels a null direction whose polynomial is nearly constant on
    the rows (``x`` clustered within a small share of the knot span). Each
    basis value is a rounded float, so a unit coefficient vector's column
    ``B m`` carries rounding of order ``u ||W^(1/2) B||_2``, which centring
    (an exact or once-rounded subtraction, Higham 2002, sec. 2.2 and 3.1)
    does not reduce. When the centred null columns' smallest weighted norm,
    ``sigma_min(W^(1/2) B M)`` for the orthonormal null members ``M``, falls
    below ``sqrt(u) ||W^(1/2) B||_2``, that rounding exceeds ``sqrt(u)`` of
    the column: more than half its digits are lost, the order of the fit's
    ``sqrt(eps) = sqrt(2 u)`` rank cut, so the fit's rank would count the
    direction's rounding. Such a term states none.
    """
    from superglm.features.spline import _BUILT_IN_SPLINES

    if type(spec) not in _BUILT_IN_SPLINES or info.penalty_matrix is None:
        return None
    named = info.penalty_components or [("", info.penalty_matrix)]
    orders = spec._m_orders if len(named) > 1 else spec._m_orders[:1]
    thetas, roots = [], []
    for (suffix, omega), order in zip(named, orders, strict=True):
        null_raw, root = spec._penalty_null_basis(order), spec._penalty_root_for_order(order)
        rank = (info.structural_ranks or {}).get(suffix)
        if rank is None:
            rank = _gapped_rank(np.linalg.eigvalsh(omega))
        if null_raw is None or root is None or rank is None:
            return None
        theta = term_null_basis(null_raw, info.projection, info.n_cols - rank)
        if theta is None:
            return None
        thetas.append(theta)
        roots.append(root if info.projection is None else root @ info.projection)
    null_basis = _nested_null_basis(thetas)
    if null_basis is None:
        return None
    members = null_basis if info.projection is None else info.projection @ null_basis
    if not info.still and not _rows_identify(basis, weights, members):
        return None
    return NullCoordinates(null_basis, tuple(t.shape[1] for t in thetas), tuple(roots))


def stands_still(basis, weights: NDArray | None, projection: NDArray | None) -> bool:
    """Return whether ``basis`` on positive-weight rows (projected if given) holds only rounding.

    A column stands still when it holds one value over the positive-weight rows, or one value up
    to its own rounding. Because a curve is centred, its projected basis there is zero up to
    rounding whatever its shape. Without a ``projection``, the rows of ``basis`` themselves are
    checked: a spline that places its own knots on one value has an all-zero basis and stands
    still. ``weights`` are per-row weights of ``basis`` (``None`` keeps every row).
    """
    kept = np.arange(basis.shape[0]) if weights is None else np.flatnonzero(weights > 0.0)
    if not kept.size:
        return False
    for some in (kept[[0, -1]], kept):  # Two rows reject almost every varying curve.
        rows = basis[some]
        read = rows if projection is None else rows @ projection
        norm, size = (np.linalg.norm(e.data if sparse.issparse(e) else e) for e in (read, rows))
        if norm > STILL * size:
            return False
    return True


def _rows_identify(basis, weights: NDArray | None, members: NDArray) -> bool:
    """Whether the weighted raw design rows identify the unpenalised raw directions ``members``.

    The three conditions ``declared_null_coordinates`` states, on the rows the
    fit reads: more rows of positive weight than directions, every basis
    function reached by one, and no direction's centred column within
    ``sqrt(u)`` of the basis's rounding. ``weights`` are the solver's
    precision weights, summed over the observations each row of ``basis``
    stands for.
    """
    nullity = members.shape[1]
    occupied = basis.shape[0] if weights is None else np.count_nonzero(weights > 0)
    if occupied <= nullity:
        return False
    rows = basis
    if weights is not None:
        scale = (np.sqrt(weights) / np.sqrt(np.max(weights)))[:, None]
        rows = basis.multiply(scale) if sparse.issparse(basis) else scale * basis
    if sparse.issparse(rows):
        column_squares = np.asarray(rows.multiply(rows).sum(axis=0)).ravel()
    else:
        column_squares = np.einsum("ij,ij->j", rows, rows)
    if not np.all(column_squares > 0.0):
        return False
    if nullity:
        smallest = np.linalg.svd(rows @ members, compute_uv=False)[-1]
        # The Frobenius norm bounds the spectral norm from above, so most
        # terms pass without a Gram. Only its largest eigenvalue is needed
        # for the original cutoff; the small singular value uses B M itself.
        resolution = np.sqrt(2.0**-53)
        if smallest < resolution * np.sqrt(column_squares.sum()):
            gram = rows.T @ rows
            if sparse.issparse(gram):
                gram = gram.toarray()
            if smallest < resolution * np.sqrt(np.linalg.eigvalsh(gram)[-1]):
                return False
    return True


def _rows_identify_null_products(
    rows1: NDArray,
    rows2: NDArray,
    nullities: tuple[int, int],
    weights: NDArray | None,
    *,
    intercept: bool,
) -> bool:
    """Whether the weighted rows identify a tensor's null coordinates beside any intercept.

    ``rows1``/``rows2`` are the margins' bases on the rows (or occupied cells) the fit reads,
    null coordinates first, with the solver's precision ``weights``. The tensor's null
    coordinates are the margins' row-wise products; each margin's own are identified
    (``_rows_identify``), but a product is not centred, and on rows where it is constant
    (``x z = 1``) its weighted centring leaves only rounding, of order ``u`` times the design's
    weighted Frobenius norm. Below ``sqrt(u)`` of that norm in the (with an ``intercept``)
    centred products' smallest weighted singular value, more than half the digits are lost, as
    for a margin; a genuine spread below it is lost with them.
    """
    if weights is None:
        scale = np.ones(rows1.shape[0])
    else:
        scale = np.sqrt(weights) / np.sqrt(np.max(weights))
    products = np.einsum(
        "i,ij,ik->ijk", scale, rows1[:, : nullities[0]], rows2[:, : nullities[1]]
    ).reshape(scale.size, -1)
    if intercept:
        products -= np.outer(scale, (scale @ products) / (scale @ scale))
    row_squares = np.einsum("ij,ij->i", rows1, rows1) * np.einsum("ij,ij->i", rows2, rows2)
    smallest = np.linalg.svd(products, compute_uv=False)[-1]
    return bool(smallest >= np.sqrt(2.0**-53) * np.sqrt((scale * scale) @ row_squares))


def _nested_null_basis(thetas: list[NDArray]) -> NDArray | None:
    """One orthonormal basis whose leading columns span each of the null bases ``thetas``.

    Taken from the narrowest up, each must hold the basis so far, which is
    then extended by its own directions orthogonal to it. A narrower null
    space inside a wider one leaves it a residual of rounding, ``O(u)``; one
    outside leaves at least the share of a polynomial the wider kind does
    not annihilate, so the shared factor resolution ``sqrt(eps)`` decides, as
    in ``term_null_basis``. Null spaces that do not nest share no such
    basis, and the term declares none.
    """
    from superglm.solvers.rank import SHARED_RANK_POLICY

    basis = thetas[0][:, :0]
    for theta in sorted(thetas, key=lambda t: t.shape[1]):
        width = basis.shape[1]
        if width:
            inside = theta.T @ basis
            if np.linalg.norm(basis - theta @ inside, 2) > SHARED_RANK_POLICY.factor_rcond:
                return None
            theta = theta @ np.linalg.qr(inside, mode="complete")[0][:, width:]
        basis = np.hstack([basis, theta])
    return basis


def build_knots_and_penalty(
    spec: Any,
    x: NDArray,
    sample_weight: NDArray | None = None,
    n_bins: int | None = None,
    *,
    feature_name: str | None = None,
) -> tuple[NDArray | None, int, NDArray | None]:
    """Place knots and return projected penalty info without building the full basis."""
    _raise_if_unsupported_fit_shape_constraint(spec)
    _warn_if_saved_on_scop(spec, feature_name)
    clear_scop_state(spec)

    x = np.asarray(x, dtype=np.float64).ravel()
    spec._place_knots(x, sample_weight, n_bins)
    spec._validate_m_orders_build()
    prepare_shape_rules(spec, stacklevel=3, feature_name=feature_name)
    _store_training_basis_mean(spec, x, sample_weight)
    return projected_penalty(spec, partial(_centred_on_rows, spec, x, sample_weight))


def _centred_on_rows(
    spec: Any, x: NDArray, sample_weight: NDArray | None, constraint: NDArray | None
) -> NDArray | None:
    return build_identifiability_projection_for_spec(spec, x, constraint, sample_weight)


def projected_penalty(
    spec: Any, centred: Callable[[NDArray | None], NDArray | None]
) -> tuple[NDArray | None, int, NDArray | None]:
    """Compute ``(penalty, n_cols, projection)`` for a knot-placed spline using ``centred``.

    ``centred`` refines the constraint projection to remove the row-average direction; also sets
    the projections and penalty components read by interactions and binned builds.
    """
    omega = spec._build_penalty()
    _, omega_constrained, n_cols, projection = spec._apply_constraints(None, omega)

    if spec.select:
        if len(spec._m_orders) > 1:
            max_order = max(spec._m_orders)
            omega_for_eigen = spec._build_penalty_for_order(max_order)
            _, omega_for_select, _, _ = spec._apply_constraints(None, omega_for_eigen)
            spec._eigendecompose_select(omega_for_select, projection)
        else:
            spec._eigendecompose_select(omega_constrained, projection)
        spec._interaction_projection = centred(projection)
        return omega_constrained, n_cols, projection

    def identified(omega: NDArray, constraint: NDArray | None):
        return apply_identifiability(
            omega=omega,
            projection=constraint,
            projection_ident=centred(constraint),
            absorbs_intercept=spec.absorbs_intercept,
        )

    omega_ident, n_cols, projection = identified(omega_constrained, projection)
    spec._interaction_projection = _interaction_projection(spec, centred, omega, projection)

    if len(spec._m_orders) > 1:
        spec._penalty_components = build_multi_m_components(
            m_orders=spec._m_orders,
            build_penalty_for_order=spec._build_penalty_for_order,
            apply_constraints=spec._apply_constraints,
            apply_identifiability=identified,
        )
        omega_ident = cast(
            NDArray,
            sum(component_omega for _, component_omega in spec._penalty_components),
        )
    else:
        spec._penalty_components = None
    if _is_unpenalised(omega_ident):
        omega_ident, spec._penalty_components = None, None

    return omega_ident, n_cols, projection


def tensor_marginal_info(
    spec: Any,
    x: NDArray,
    *,
    support: NDArray | None = None,
    counts: NDArray | None = None,
    precision: NDArray | None = None,
    root_coordinates: bool = True,
) -> TensorMarginalInfo:
    """Compute tensor-product marginal ingredients for an already-built spline spec.

    ``precision`` is the fit's precision weight on each evaluation point
    (``counts`` without one): the rows it weights decide whether the margin
    states its penalty's null coordinates (``_rows_identify``).
    ``root_coordinates=False`` keeps the centred basis and its formed penalty
    ``P' Omega P`` as they are, without the penalty's root or null coordinates.
    """
    if not spec._tensor_supported:
        raise NotImplementedError(
            f"{type(spec).__name__} does not support tensor marginal ingredients. "
            f"Use kind='cr' or kind='ps' for tensor product interactions."
        )

    reasons: list[str] = []
    if spec.select:
        reasons.append("select=True")
    if len(spec._m_orders) > 1:
        reasons.append(f"m={spec._m_orders}")
    if reasons:
        detail = " and ".join(reasons)
        raise NotImplementedError(
            f"Tensor interactions require single-penalty parent smooths, but "
            f"{type(spec).__name__} was configured with {detail}. "
            "This matches the mgcv te()/ti() marginal-smooth contract."
        )

    x = np.asarray(x, dtype=np.float64).ravel()
    if (support is None) != (counts is None):
        raise ValueError("support and counts must be provided together")
    evaluation_points = x if support is None else np.asarray(support, dtype=np.float64).ravel()
    support_counts = None if counts is None else np.asarray(counts, dtype=np.float64).ravel()
    if support_counts is not None and support_counts.shape != evaluation_points.shape:
        raise ValueError("counts must match the tensor marginal support")

    from superglm.features.spline import _BUILT_IN_SPLINES

    # A margin of superglm's own spline reads that spline's basis, so past the training range
    # it continues, holds or refuses as the spline does; a subclass's reads its raw basis.
    follows_policy = type(spec) in _BUILT_IN_SPLINES

    def raw_rows(points: NDArray) -> NDArray:
        if spec._stretch_inside is not None:
            return stretch_rows(spec, points)
        if follows_policy:
            return spec._basis_matrix(points).toarray()
        return spec._raw_basis_matrix(points)

    distinct = row_supports.distinct_values(evaluation_points)
    if distinct is None:
        value_rows = basis_raw = raw_rows(evaluation_points)
    else:
        value_rows = np.asarray(raw_rows(distinct[0]))
        basis_raw = value_rows[distinct[1]]
    omega = spec._build_penalty()
    _, omega_constrained, _, projection_constraints = spec._apply_constraints(
        None, omega, main_effect=False
    )
    if spec.period is not None:
        # Orthogonalise the closed margin by its values at the knots (Wood, Biometrics 62(4), 2006,
        # section 2) so the tensor norm does not depend on where the circle is cut; QR handles
        # fewer columns than knots when a flat stretch removes directions.
        E = raw_rows(np.append(spec._lo, spec.fitted_knots)) @ projection_constraints
        to = np.linalg.inv(np.linalg.qr(E, mode="r"))
        projection_constraints = projection_constraints @ to
        omega_constrained = to.T @ omega_constrained @ to

    if projection_constraints is not None:
        basis_constrained = basis_raw @ projection_constraints
    else:
        basis_constrained = basis_raw

    centered_direction = (
        basis_constrained.sum(axis=0)
        if support_counts is None
        else support_counts @ basis_constrained
    )
    centered_norm = np.linalg.norm(centered_direction)
    # A margin on a stretch holds no constant, so nothing in it repeats a main effect
    # and it is not centred.
    if centered_norm < 1e-12 or spec._stretch_inside is not None:
        projection_ident = np.eye(basis_constrained.shape[1])
    else:
        centered_direction = centered_direction / centered_norm
        q, _ = np.linalg.qr(centered_direction[:, None], mode="complete")
        projection_ident = q[:, 1:]

    basis = basis_constrained @ projection_ident
    penalty = projection_ident.T @ omega_constrained @ projection_ident
    if projection_constraints is not None:
        projection = projection_constraints @ projection_ident
    else:
        projection = projection_ident
    order = spec._m_orders[0]
    structural = spec._structural_penalty_for_order(order)
    structural_proj = None if structural is None else projection.T @ structural @ projection
    visible = support_counts if precision is None else np.asarray(precision, np.float64)
    if distinct is not None:
        visible = np.bincount(distinct[1], weights=visible, minlength=len(distinct[0]))
    still = stands_still(value_rows, visible, projection)
    penalty_root = None
    penalty_nullity = None
    raw_root = spec._penalty_root_for_order(order) if follows_policy and root_coordinates else None
    # A zero penalty (a column with one value) has no root to state.
    if raw_root is not None and np.any(raw_root):
        width = projection.shape[1]
        rank_reference = structural_proj if structural_proj is not None else penalty
        rank = _gapped_rank(np.linalg.eigvalsh(rank_reference))
        null_raw = spec._penalty_null_basis(order)
        theta = None
        if rank is not None and null_raw is not None:
            theta = term_null_basis(null_raw, projection, width - rank)
        # An unpenalised coordinate the rows do not identify would be fitted to
        # rounding (``declared_null_coordinates``): such a margin keeps the data's
        # coordinates and its formed penalty.
        if theta is None or still or _rows_identify(value_rows, visible, projection @ theta):
            penalty_root = raw_root @ projection
            if theta is not None:
                penalty_nullity = width - rank
                turn = null_explicit_coordinates(theta)
                # Diagonalise only the range, directly on the rectangular
                # factor. Both Kronecker components then keep their small
                # positive curvatures and all their coordinate zeros.
                span = turn[:, penalty_nullity:]
                _, singular, vh = np.linalg.svd(penalty_root @ span, full_matrices=False)
                if singular.size == rank:
                    turn[:, penalty_nullity:] = span @ vh.T
                    projection = projection @ turn
                    basis = basis @ turn
                    penalty_root = np.zeros((rank, width))
                    penalty_root[:, penalty_nullity:] = np.diag(singular)
                    if structural is not None:
                        structural_proj = projection.T @ structural @ projection
                else:
                    penalty_nullity = None
            penalty = penalty_root.T @ penalty_root
    elif spec._straight_margin and root_coordinates:
        # The penalty is zero, so every coordinate is a null one.
        penalty_root, penalty_nullity = np.zeros((0, projection.shape[1])), projection.shape[1]

    if still:  # Write exact zeros so no product with the other margin fits rounding.
        basis = 0.0 * basis
    info = TensorMarginalInfo(
        basis=basis,
        penalty=penalty,
        knots=spec._knots.copy(),
        lo=spec._lo,
        hi=spec._hi,
        projection=projection,
        K_eff=projection.shape[1],
        degree=spec.degree,
        raw_basis_eval=spec._raw_basis_matrix,
        normalize_penalty=False,
        structural_penalty=structural_proj,
        penalty_root=penalty_root,
        penalty_nullity=penalty_nullity,
        follows_policy=follows_policy,
        inside=spec._stretch_inside,
    )
    if distinct is not None:
        info.distinct = distinct
    return info
