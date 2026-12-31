"""Internal covariance, SE, and simultaneous-band helpers for term inference."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import scipy.sparse as sp
from numpy.typing import NDArray

from superglm._roundoff import EPS, SQRT_EPS, TINY
from superglm.features.grouping import read_at
from superglm.features.missing import curve_alone, without_level
from superglm.features.points import curve_grid
from superglm.inference._term_helpers import _spline_se, mean_centered_variance
from superglm.inference._term_types import _safe_exp, critical_value

if TYPE_CHECKING:
    from superglm.solvers.pirls import PIRLSResult
    from superglm.solvers.rank import SharedDirections
    from superglm.types import GroupSlice


def _active_subgroup_columns(
    feature_name: Hashable,
    feature_groups: list[GroupSlice],
    active_subs: list[GroupSlice],
) -> NDArray:
    return np.concatenate(
        [
            np.arange(group.start, group.end) - feature_groups[0].start
            for group in feature_groups
            if any(
                active_group.feature_name == feature_name and active_group.name == group.name
                for active_group in active_subs
            )
        ]
    )


def _covariance_apply(covariance, vector: NDArray) -> NDArray:
    """``Cov @ vector`` without materialising a compact covariance.

    A structured accessor stores a factorisation, applies the inverse through
    ``solve`` and refuses to hand back a large dense block at all -- which is
    why the random-effect branch below reads a selected diagonal rather than a
    submatrix.  One matvec is all the centering correction needs from it.
    """
    solve = getattr(covariance, "solve", None)
    if solve is not None:
        return np.asarray(solve(vector), dtype=np.float64)
    return cast(NDArray, np.asarray(covariance, dtype=np.float64) @ vector)


def _centre_weights(n_rows: int, centre_on: NDArray | None) -> NDArray:
    """The weights over a level table's rows whose sum is its centre: each row's ``1/n``,
    or over the rows ``centre_on`` marks."""
    if centre_on is None:
        return np.full(n_rows, 1.0 / n_rows, dtype=np.float64)
    return cast(NDArray, centre_on / float(np.count_nonzero(centre_on)))


def _scatter_centered_variance(
    diagonal: NDArray,
    covariance_block: NDArray,
    row_of_column: NDArray,
    n_rows: int,
    centre_on: NDArray | None = None,
) -> NDArray:
    """``diag(C V C')`` where each report row reads at most one coefficient.

    A categorical level table and an ordered-categorical step table are both
    ``V = A Cov A'`` for a selection ``A``; ``row_of_column[j]`` is the row
    coefficient ``j`` lands on, and rows it never names (the base, any pinned
    level) carry a zero row of ``V``: SE zero under ``native``, ``p'Vp`` under
    centering.  ``C = I - 1p'`` with ``p`` the mean over the rows ``centre_on``
    marks (every row when ``None``).
    """
    weights = _centre_weights(n_rows, centre_on)[row_of_column]
    column = covariance_block @ weights
    cross = np.zeros(n_rows, dtype=np.float64)
    cross[row_of_column] = column
    variance = np.zeros(n_rows, dtype=np.float64)
    variance[row_of_column] = diagonal
    return mean_centered_variance(variance, cross, float(weights @ column))


def _population_curve_map(
    spline_spec,
    name: Hashable,
    feature_groups: list[GroupSlice],
    active_groups: list[GroupSlice],
    Cov_active,
    interaction_specs: Mapping[Any, Any] | None,
    x_grid: NDArray,
    *,
    center: bool,
    groups: list[GroupSlice],
    determines: Determinacy | None = None,
) -> tuple[NDArray, NDArray] | None:
    """Return the covariance and estimability mask for a reported ``sz`` population curve.

    Evaluates ``f(x) = M(x) gamma + B(x) L' beta`` via ``population_curve_columns``
    and forms its covariance in one product with ``population_curve_contrasts``.
    With ``center=True``, removes the grid column means from ``M`` and ``B``.
    Returns ``None`` if no active ``sz`` term shifts the curve or the curve is inactive.
    """
    from superglm.features.factor_smooth import (
        population_curve_columns,
        population_curve_contrasts,
        population_curve_terms,
    )

    active_subs = [ag for ag in active_groups if ag.feature_name == name]
    blocks = {ag.feature_name: ag.sl for ag in active_groups}
    columns = population_curve_columns(
        name, spline_spec, x_grid, interaction_specs, blocks, Cov_active.shape[0]
    )
    if columns is None or not active_subs:
        return None
    B, lifted = columns
    indices = np.concatenate([np.arange(ag.start, ag.end) for ag in active_subs])
    M = np.asarray(spline_spec.transform(x_grid), dtype=np.float64)
    M = M[:, _active_subgroup_columns(name, feature_groups, active_subs)]
    if center:
        M = M - M.mean(axis=0)
        B = B - B.mean(axis=0)
    scores, contrasts = population_curve_contrasts(M, indices, B, lifted)
    V_f = scores @ (contrasts.T @ _covariance_apply(Cov_active, contrasts)) @ scores.T
    shown = np.ones(len(x_grid), dtype=bool)
    if determines is not None:
        terms = population_curve_terms(name, interaction_specs)
        shown = _population_grid_determined(
            name, terms, groups, active_groups, indices, M, B, lifted, determines
        )
    return 0.5 * (V_f + V_f.T), shown


def _population_grid_determined(
    name, terms, groups, active_groups, indices, M, B, lifted, determines
) -> NDArray:
    """Which population rows are invariant to aliases with other terms?

    Internal thin-level wiggles use the fitted smooth's convention. If an external
    transfer can keep the sz blocks level-constant, its centered effect also equals
    that on the average identified level curve. A data-estimable row of that average
    then certifies the reported row. Otherwise only the reported row itself can certify it.
    A constant shift moves neither the native nor the centred curve because the
    intercept absorbs it (``_population_level``).
    """
    from superglm.features.factor_smooth import population_curve_level_constants

    width = len(determines.coefficient_estimable)
    own_names = {name, *(key for key, _ in terms)}
    own = np.zeros(width, dtype=bool)
    for group in groups:
        own[group.sl] = group.feature_name in own_names
    if np.all(determines.coefficient_estimable[own]):
        return np.ones(len(M), dtype=bool)
    mask, decide = determines.coefficient_estimable, determines.contrast_estimable
    shared = population_curve_level_constants(terms, groups, width)
    if function_determined(own, mask, decide, shared=shared):
        return np.ones(len(M), dtype=bool)
    original = {group.name: group for group in groups}
    active = np.concatenate(
        [np.arange(original[g.name].start, original[g.name].end) for g in active_groups]
    )
    # The sz reader needs the tree's level rows of the null space as well as its border.
    point_rule = Determinacy(mask, None if decide is None else partial(decide, shared=shared))

    def row(i: int) -> NDArray:
        """Grid row ``i`` over the active coefficients, formed alone and never the whole grid."""
        values = lifted @ B[i]
        values[indices] = M[i]
        return values

    determined = _determined_rows(point_rule, active, map(row, range(len(M))))
    if decide is None or np.all(determined):
        return determined

    # Can all external transfers be made in the main effect and shared constants,
    # up to a null direction confined to the curve's own terms?
    main_axes = sp.csr_matrix(
        (np.ones(len(indices)), (active[indices], np.arange(len(indices)))),
        shape=(width, len(indices)),
    )
    if not function_determined(
        own, mask, decide, shared=sp.hstack((shared, main_axes), format="csr")
    ):
        return determined
    by_feature = {g.feature_name: g for g in active_groups}
    level_weights = []
    column = 0
    for key, term in terms:
        excluded = term._left_out
        weights = np.array([i not in excluded for i in range(len(term._levels))], dtype=float)
        if not np.any(weights):
            return determined
        weights /= weights.sum()
        # Free blocks store every level but the last, which is minus their sum.
        level_weights.append(
            (by_feature[key].sl, slice(column, column + term.k), weights[:-1] - weights[-1])
        )
        column += term.k

    def averaged(i: int) -> NDArray:
        """Row ``i`` on the average identified level curve of each term."""
        values = row(i)
        for block, basis, weights in level_weights:
            values[block] = np.outer(weights, B[i, basis]).ravel()
        return values

    open_rows = np.flatnonzero(~determined)
    determined[open_rows] = _determined_rows(point_rule, active, map(averaged, open_rows))
    return determined


def _population_curve_se(
    spline_spec,
    name: Hashable,
    feature_groups: list[GroupSlice],
    active_groups: list[GroupSlice],
    Cov_active,
    interaction_specs: Mapping[Any, Any] | None,
    *,
    n_points: int,
    center: bool,
    groups: list[GroupSlice],
    determines: Determinacy | None = None,
) -> NDArray | None:
    """The errors of a main-effect curve on its ``sz`` population curve (``_population_curve_map``).

    The grid and covariance have the same centering. Each row receives the decision
    of ``_population_grid_determined``.
    """
    x_grid = curve_grid(spline_spec, n_points)
    mapped = _population_curve_map(
        spline_spec,
        name,
        feature_groups,
        active_groups,
        Cov_active,
        interaction_specs,
        x_grid,
        center=center,
        groups=groups,
        determines=determines,
    )
    if mapped is None:
        return None
    covariance, shown = mapped
    return np.where(shown, np.sqrt(np.maximum(np.diag(covariance), 0.0)), np.nan)


def _held_levels(spec, name, interaction_specs):
    """``(levels, keys, identified)`` where an ``sz`` term folds main term ``spec``, or ``None``.

    ``keys`` are the reported levels it holds, which report the mean over the identified
    levels (``factor_smooth.with_held_group_levels``).
    """
    from superglm.features.categorical import Categorical
    from superglm.features.factor_smooth import group_term_report_levels, held_group_levels
    from superglm.features.ordered_categorical import OrderedCategorical

    record = held_group_levels(name, interaction_specs)
    if (
        record is None
        or not isinstance(spec, Categorical | OrderedCategorical)
        or spec._grouping is not None
    ):
        return None
    levels = list(spec._ordered_levels if isinstance(spec, OrderedCategorical) else spec._levels)
    held, identified = record
    keys = [key for key in group_term_report_levels(spec, held) if key in levels]
    return (levels, keys, identified) if keys else None


def _level_rows(spec, levels, held, columns) -> NDArray:
    """``L_l - L_base`` over the term's ``columns`` for each of ``levels``.

    ``L`` is the term's rows at its levels; the levels ``held`` names, a pair ``(keys,
    identified)``, each have the identified rows' mean in place of their own.
    """
    from superglm.features.factor_smooth import at_each_level

    def rows(labels):
        return np.asarray(spec.transform(labels), dtype=np.float64)[:, columns]

    L = rows(read_at(spec, levels))
    base = L[levels.index(spec._base_level)]
    L = L - base
    if held is not None:
        keys, identified = held
        # the identified levels' rows as ``predict`` scores them: a level the term
        # does not know has the zero row an unseen level gets
        found = at_each_level(rows, identified)
        mean = (
            np.mean([np.zeros(L.shape[1]) if row is None else row for row in found], axis=0) - base
        )
        L[[levels.index(key) for key in keys]] = mean
    return L


def _held_level_se(
    spec,
    name,
    feature_groups,
    active_groups,
    Cov_active,
    interaction_specs,
    *,
    center: bool,
    determines: Determinacy | None = None,
) -> NDArray | None:
    """The level errors of a main term an ``sz`` term folds, or ``None``.

    Its held levels report the mean over the identified levels
    (``factor_smooth.with_held_group_levels``), so each reported level is
    ``(L_l - L_base) gamma`` with ``L`` the term's rows at its levels and a
    held level's row the identified rows' mean: the errors are those of that
    map, and centring maps it through ``I - 11'/n``.  ``determines`` leaves NaN
    each one it does not determine (``withhold_undetermined``).
    """
    active_subs = [ag for ag in active_groups if ag.feature_name == name]
    record = _held_levels(spec, name, interaction_specs) if active_subs else None
    if record is None:
        return None
    levels, keys, identified = record
    columns = _active_subgroup_columns(name, feature_groups, active_subs)
    L = _level_rows(spec, levels, (keys, identified), columns)
    indices = np.concatenate([np.arange(ag.start, ag.end) for ag in active_subs])
    Cov_g = np.asarray(Cov_active[np.ix_(indices, indices)], dtype=np.float64)
    if center:
        L = L - L.mean(axis=0)
    variance = np.einsum("ij,jk,ik->i", L, Cov_g, L, optimize=True)
    se = cast(NDArray, np.sqrt(np.maximum(variance, 0.0)))
    return withhold_undetermined(se, determines, feature_groups[0].start + columns, L)


class Determinacy(NamedTuple):
    """What ``contrast_determined`` reads of a covariance: its coefficient mask over the
    fitted coefficients, and the decider of the decomposition the mask came from
    (``RankDecomposition.is_estimable``), or ``None``.
    """

    coefficient_estimable: NDArray
    contrast_estimable: Callable[..., bool] | None


@dataclass(frozen=True)
class FitRule:
    """A fit's decider of a contrast, which reads the fit on each call (``decide``), beside
    the same rule over data alone (``data_only``), formed on request for a result that
    outlives this reading of the fit (``KnotCombinations``).
    """

    decide: Callable[..., bool]
    data_only: Callable[[], Callable[..., bool] | None]

    def __call__(self, *args, **kwargs) -> bool:
        return self.decide(*args, **kwargs)


def reads_determinacy(spec: Any) -> bool:
    """Whether ``feature_se_from_cov`` puts a main term's errors to ``determines``.

    It does for every main-effect class but a random effect, whose levels are reported as
    they are.
    """
    from superglm.features.categorical import Categorical
    from superglm.features.numeric import Numeric
    from superglm.features.ordered_categorical import OrderedCategorical
    from superglm.features.piecewise import Piecewise
    from superglm.features.polynomial import Polynomial
    from superglm.features.spline import _SplineBase

    reads = (_SplineBase, OrderedCategorical, Categorical, Polynomial, Piecewise, Numeric)
    return isinstance(spec, reads)


def as_determinacy(determines: Any, width: int) -> Determinacy | None:
    """``determines`` as a ``Determinacy`` over ``width`` fitted coefficients.

    A bare decider of one contrast, the form the readers took before the mask came with
    it, shows no coefficient: every contrast with a nonzero weight is put to it.  It was
    never asked about a term's fitted function, which stays reported.
    """
    if determines is None or isinstance(determines, Determinacy):
        return determines

    def decide(
        contrast: NDArray,
        design_rows: bool = False,
        shared: SharedDirections | None = None,
        group_columns: NDArray | None = None,
    ) -> bool:
        return design_rows or bool(determines(contrast))

    return Determinacy(np.zeros(width, dtype=bool), decide)


def contrast_determined(
    contrast: NDArray,
    coefficient_estimable: NDArray,
    contrast_estimable: Callable[..., bool] | None,
    intercept: float = 0.0,
) -> bool:
    """Whether a covariance determines ``contrast @ beta``, by its coefficient mask's rule.

    A contrast whose coefficients the mask ``coefficient_estimable`` all shows is
    determined, as the determined functions form a subspace; any other is decided by
    ``contrast_estimable`` (``RankDecomposition.is_estimable`` of the decomposition the
    mask came from), and is not without it.  ``intercept`` is the weight the same
    estimate puts on the intercept beside the centred columns (``RankInfo.is_estimable``).
    """
    if np.all(coefficient_estimable[contrast != 0.0]):
        return True
    if contrast_estimable is None:
        return False
    if intercept:
        return bool(contrast_estimable(contrast, intercept=intercept))
    return bool(contrast_estimable(contrast))


def intercept_determined(
    specs: Mapping[Any, Any],
    groups: list[GroupSlice],
    selected: set[str],
    intercept_centre: NDArray | None,
    coefficient_estimable: NDArray,
    contrast_estimable: Callable[..., bool] | None,
    interaction_specs: Mapping[Any, Any] | None = None,
) -> bool:
    """Whether a covariance determines the summary's intercept, by its coefficient mask's rule.

    The reported intercept is the one at each ordered term's base level
    (``ordered_reference_beta_contrast``) on the ``selected`` groups' coefficients, less
    ``intercept_centre' beta`` when the decider's decomposition was centred there; the
    centred intercept's unit weight is then decided with it (``contrast_determined``).
    Beside an ``sz`` population curve, it also weighs the ``sz`` level constants
    using the same null-space allowance as ``_population_grid_determined``.
    """
    from superglm.features.factor_smooth import (
        population_curve_level_constants,
        population_curve_terms,
    )
    from superglm.inference._ordered_reference import ordered_reference_beta_contrast

    width = len(coefficient_estimable)
    contrast = ordered_reference_beta_contrast(width, list(specs), specs, groups, interaction_specs)
    terms = [term for name in specs for term in population_curve_terms(name, interaction_specs)]
    if terms and contrast_estimable is not None:
        shared = population_curve_level_constants(terms, groups, width)
        contrast_estimable = partial(contrast_estimable, shared=shared)
    if intercept_centre is not None:
        contrast = contrast - np.asarray(intercept_centre, dtype=np.float64)
    selected_columns = np.zeros(width, dtype=bool)
    for group in groups:
        selected_columns[group.sl] = group.name in selected
    return contrast_determined(
        np.where(selected_columns, contrast, 0.0),
        coefficient_estimable,
        contrast_estimable,
        intercept=0.0 if intercept_centre is None else 1.0,
    )


def function_determined(
    columns: NDArray,
    coefficient_estimable: NDArray,
    contrast_estimable: Callable[..., bool] | None,
    *,
    shared: SharedDirections | None = None,
    group_columns: NDArray | None = None,
) -> bool:
    """Whether a covariance determines each design row's part on the coefficients ``columns`` marks.

    That is the fitted function of a term whose coefficients are the marked ones.  It is
    determined when the mask shows them all; otherwise
    ``contrast_estimable(columns, design_rows=True)`` decides
    (``RankDecomposition.function_estimable``), and it is not without it.
    """
    if np.all(coefficient_estimable[columns]):
        return True
    if contrast_estimable is None:
        return False
    if shared is None and group_columns is None:
        return bool(contrast_estimable(columns, design_rows=True))
    return bool(
        contrast_estimable(columns, design_rows=True, shared=shared, group_columns=group_columns)
    )


def withhold_undetermined(
    se: NDArray, determines: Determinacy | None, columns: NDArray, rows: NDArray
) -> NDArray:
    """``se`` with NaN where ``determines`` leaves its row of ``rows`` open (``contrast_determined``).

    ``rows`` is the map the errors were formed with, over the fitted coefficients
    ``columns``, which are a term's active ones: the selected model holds its others at
    zero.  A mask that shows all of ``columns`` determines every row, and none is decided
    apart; ``None`` reports every one.
    """
    if determines is None or np.all(determines.coefficient_estimable[columns]):
        return se
    return np.where(_determined_rows(determines, columns, rows), se, np.nan)


def _determined_rows(determines: Determinacy, columns: NDArray, rows: Iterable[NDArray]) -> NDArray:
    """Apply the coefficient mask's contrast rule to report rows on selected columns.

    ``rows`` is read one row at a time, so a caller can form each on demand.
    """
    mask, rule = determines.coefficient_estimable, determines.contrast_estimable
    contrast = np.zeros(len(mask))

    def decide(row: NDArray) -> bool:
        contrast[columns] = row
        return contrast_determined(contrast, mask, rule)

    return np.fromiter(map(decide, rows), dtype=bool)


def slopes_beside(
    name: Any, interaction_specs: Any, active_groups: list, groups: list
) -> list[tuple[NDArray, NDArray, NDArray]]:
    """Return ``(averages, cov_indices, beta_indices)`` for active per-level slopes on ``name``.

    Each entry pairs the numeric input's per-level training averages with the slope's indices
    in the active covariance and in the full coefficient vector.
    """
    from superglm.features.interaction import average_numbers

    at = {g.feature_name: np.arange(g.start, g.end) for g in groups}
    averages = average_numbers(name, interaction_specs)
    return [
        (averages[g.feature_name], np.arange(g.start, g.end), at[g.feature_name])
        for g in active_groups
        if g.feature_name in averages
    ]


def level_covariance(covariance: Any, indices: NDArray, slopes: Sequence[tuple]) -> NDArray:
    """Return the covariance of a factor's non-base level effects at ``slopes``' averages.

    ``indices`` locates the factor's own coefficients in ``covariance`` (empty if selected out).
    """
    from superglm.inference.covariance import covariance_selected_block

    blocks = [(1.0, indices)] * bool(len(indices)) + [(at, own) for at, own, _ in slopes]
    read = np.concatenate([own for _, own in blocks])
    unit = np.eye(len(blocks[0][1]))
    added = np.vstack([at * unit for at, _ in blocks])
    return added.T @ covariance_selected_block(covariance, read) @ added


def _withhold_undetermined_levels(
    se: NDArray,
    determines: Determinacy | None,
    columns: NDArray,
    levels: list,
    non_base: list,
    centre_weights: NDArray | None,
    slopes: Sequence[tuple[NDArray, NDArray, NDArray]] = (),
) -> NDArray:
    """``withhold_undetermined`` of a level table, its map formed one row at a time.

    Level ``l``'s row reads the coefficient at ``columns`` that ``non_base`` names it by
    (none for the base or a pinned level), less ``centre_weights`` over the levels when
    centring: the map ``_scatter_centered_variance`` reads, never formed whole.
    ``slopes`` (from ``slopes_beside``) adds each level's slope at its numeric average.
    """
    read = np.concatenate([columns, *(own for _, _, own in slopes)])
    if determines is None or np.all(determines.coefficient_estimable[read]):
        return se
    row_of = {level: row for row, level in enumerate(levels)}
    row_of_column = np.array([row_of[level] for level in non_base], dtype=np.intp)
    centre = np.zeros(len(determines.coefficient_estimable))
    if centre_weights is not None:
        centre[columns] = centre_weights[row_of_column]
    column_of_row = dict(zip(row_of_column.tolist(), columns.tolist(), strict=True))
    determined = np.empty(len(se), dtype=bool)
    for row in range(len(se)):
        contrast = -centre
        if row in column_of_row:
            contrast[column_of_row[row]] += 1.0
        for at, _, own in slopes:
            contrast[own] = at * contrast[columns]
        determined[row] = contrast_determined(
            contrast, determines.coefficient_estimable, determines.contrast_estimable
        )
    return np.where(determined, se, np.nan)


def knot_map(spec) -> NDArray:
    """A Piecewise term's knot values as rows over its coefficients.

    ``_raw_basis_matrix`` at the knots is the identity; its retained columns are the
    identity with a zero row at the base knot, so the base knot's error is 0 without a
    special case.
    """
    return spec._columns_of(spec._raw_basis_matrix(spec._knots))


def blank_level(
    spec,
    name: Hashable,
    groups: list[GroupSlice],
    beta: NDArray,
    *,
    centre: NDArray | None = None,
    covariance: tuple[Any, list[GroupSlice]] | None = None,
    determines: Determinacy | None = None,
) -> tuple[float, float | None]:
    """Return ``(log_effect, se)`` for a non-categorical term's blank rows on its reporting scale.

    Evaluates the blank design row minus the mean over ``centre`` on a mean-centred
    curve, or minus the base row on an ordered term. Returns ``se=None`` without
    ``covariance``, and ``NaN`` where ``determines`` marks the contrast undetermined.
    """
    from superglm.model.separated_levels import separated_labels

    own, blank = [g for g in groups if g.feature_name == name], np.array([np.nan])
    row = spec.transform(blank)[0]
    if spec._term_kind == "ordered":
        centre = read_at(spec, [spec._base_level])
    if centre is not None:
        row = row - spec.transform(centre).mean(axis=0)
    value = float(row @ np.concatenate([beta[g.sl] for g in own]))
    if covariance is None:
        return value, None
    if spec._term_kind == "numeric" and row[0] != 0.0 and separated_labels(spec):
        return value, np.nan  # Moves with the separated slope, which has no finite estimate.
    slopes, active = covariance
    se = _spline_se(
        spec, name, own, active, slopes, x_eval=blank, reference_x=centre, determines=determines
    )
    return value, float(se[0])


@dataclass(frozen=True, eq=False, repr=False)
class KnotCombinations:
    """A Piecewise term's knot covariance before any value was blanked, beside the rule
    (``determines`` on the knot rows ``rows`` over the fitted coefficients ``columns``)
    that decides which combinations of its knot values the fit determines.

    The rule is the fit's over data alone (``FitRule.data_only``), so the record keeps the
    fit's decisions past a refit and travels with copies and pickles, holding no model.
    """

    covariance: NDArray
    determines: Determinacy
    columns: NDArray
    rows: NDArray
    knots: NDArray
    log_relativity: NDArray
    blank: NDArray

    def determined(self, weights: NDArray) -> NDArray:
        """Which rows of ``weights``, each weighing the knot values, the fit determines."""
        return _determined_rows(self.determines, self.columns, weights @ self.rows)

    def describes(self, knots: NDArray, log_relativity: NDArray, knot_covariance: NDArray) -> bool:
        """Whether the displayed knots, estimates and masked covariance match this fit."""
        return (
            np.array_equal(knots, self.knots, equal_nan=True)
            and np.array_equal(log_relativity, self.log_relativity, equal_nan=True)
            and np.array_equal(
                knot_covariance, np.where(self.blank, np.nan, self.covariance), equal_nan=True
            )
        )


def withhold_undetermined_knots(
    spec,
    log_relativity: NDArray,
    se: NDArray,
    knot_covariance: NDArray,
    determines,
    columns: NDArray,
    *,
    center: bool,
    centre_on: NDArray | None = None,
) -> tuple[NDArray, NDArray, KnotCombinations | None]:
    """``se`` and ``knot_covariance`` of a Piecewise term with each knot value ``determines``
    leaves open blank (``withhold_undetermined`` on ``knot_map``, centred with ``center`` on
    the knots ``centre_on``),
    and the ``KnotCombinations`` a display reads between knots, which keeps a ``FitRule``'s
    rule over data alone: ``None`` with none blank, or with any other rule.

    An open value's covariance with any value is NaN but with the base's, identically
    zero; two determined values ``a'b``, ``c'b`` keep theirs, as ``a' G c`` is one number
    for every generalised inverse ``G`` of the information when both lie in its range.
    """
    if determines is None or np.all(determines.coefficient_estimable[columns]):
        return se, knot_covariance, None
    rows = knot_map(spec)
    if center:
        rows = rows - rows[slice(None) if centre_on is None else centre_on].mean(axis=0)
    shown = ~np.isnan(withhold_undetermined(se, determines, columns, rows)) | np.isnan(se)
    if shown.all():
        return se, knot_covariance, None
    moving = np.any(rows != 0.0, axis=1)
    blank = np.outer(~shown, moving) | np.outer(moving, ~shown)
    covariance = np.where(blank, np.nan, np.asarray(knot_covariance, dtype=np.float64))
    rule = determines.contrast_estimable
    rule = rule.data_only() if isinstance(rule, FitRule) else None
    combinations = None
    if rule is not None:
        mask = np.array(determines.coefficient_estimable, dtype=bool)
        combinations = KnotCombinations(
            knot_covariance,
            Determinacy(mask, rule),
            columns,
            rows,
            spec._knots.copy(),
            log_relativity.copy(),
            blank,
        )
    return np.where(shown, se, np.nan), covariance, combinations


def feature_se_from_cov(
    name: Hashable,
    Cov_active: NDArray,
    active_groups: list[GroupSlice],
    result: PIRLSResult,  # not read; kept for the exported signature
    groups: list[GroupSlice],
    specs: Mapping[Any, Any],
    interaction_specs: Mapping[Any, Any],
    n_points: int = 200,
    center: bool = False,
    flags=None,
    determines: Determinacy | None = None,
) -> NDArray:
    """Compute feature-level SEs from a precomputed covariance matrix.

    ``center=True`` returns the errors of the mean-centered report, the
    estimable contrast ``C b`` with ``C = I - 11'/L`` and covariance
    ``C V C'``. An inactive term returns zeros either way.  ``flags`` takes the
    calling reader's ``separated_levels.separation_flags``.  ``determines``
    leaves NaN each reported error whose row of the map it was formed with the
    covariance does not determine (``withhold_undetermined``); a random effect's
    levels are reported as they are. Any level carrying no positive-weight
    training rows returns ``NaN`` on every path (``levels_without_rows``).
    """
    from superglm.features.categorical import Categorical, levels_without_rows
    from superglm.features.numeric import Numeric
    from superglm.features.ordered_categorical import OrderedCategorical
    from superglm.features.piecewise import Piecewise
    from superglm.features.polynomial import Polynomial
    from superglm.features.random_effect import RandomEffect
    from superglm.features.spline import _SplineBase
    from superglm.inference.covariance import BinaryScaledCovariance

    if isinstance(Cov_active, BinaryScaledCovariance):
        se = feature_se_from_cov(
            name,
            Cov_active.base,
            active_groups,
            result,
            groups,
            specs,
            interaction_specs,
            n_points=n_points,
            center=center,
            flags=flags,
            determines=determines,
        )
        return np.ldexp(se, Cov_active.exponent // 2)

    feature_groups = [g for g in groups if g.feature_name == name]
    spec = specs.get(name) or interaction_specs.get(name)
    held = _held_level_se(
        spec,
        name,
        feature_groups,
        active_groups,
        Cov_active,
        interaction_specs,
        center=center,
        determines=determines,
    )
    if held is not None:
        return np.where(levels_without_rows(spec), np.nan, held)
    if isinstance(spec, OrderedCategorical):
        if spec.basis == "spline":
            from superglm.model.separated_levels import level_flags

            every = np.array(spec._ordered_levels, dtype=object)
            separated, valued = level_flags(
                groups,
                dict(specs),
                dict(interaction_specs),
                name,
                every,
                centering="mean" if center else "native",
                flags=flags,
            )
            valued = valued if center else None
            read, base = read_at(spec, every), read_at(spec, [spec._base_level])
            se = _spline_se(
                spec,
                name,
                feature_groups,
                active_groups,
                Cov_active,
                x_eval=read,
                reference_x=base if valued is None else read[valued],
                center=center and valued is None,
                determines=determines,
            )
            blank = levels_without_rows(spec)
            return np.where(blank if separated is None else blank | separated, np.nan, se)
        active_subs = [ag for ag in active_groups if ag.feature_name == name]
        if not active_subs:
            return np.zeros(len(spec._ordered_levels))
        indices = np.concatenate([np.arange(ag.start, ag.end) for ag in active_subs])
        Cov_g = Cov_active[np.ix_(indices, indices)]
        if spec._R_inv is not None:
            Cov_orig = spec._R_inv @ Cov_g @ spec._R_inv.T
        else:
            Cov_orig = Cov_g
        levels = list(spec._ordered_levels)
        if center:
            rows = np.array([levels.index(lev) for lev in spec._non_base], dtype=np.intp)
            return cast(
                NDArray,
                np.sqrt(
                    _scatter_centered_variance(
                        np.maximum(np.diag(Cov_orig), 0.0), Cov_orig, rows, len(levels)
                    )
                ),
            )
        se_nonbase = np.sqrt(np.maximum(np.diag(Cov_orig), 0.0))
        se_all = np.zeros(len(levels))
        for i, lev in enumerate(levels):
            if lev != spec._base_level:
                idx = spec._non_base.index(lev)
                se_all[i] = se_nonbase[idx]
        return se_all

    active_subs = without_level(ag for ag in active_groups if ag.feature_name == name)
    slopes = slopes_beside(name, interaction_specs, active_groups, groups)
    if not active_subs and not slopes:
        if isinstance(spec, _SplineBase | Polynomial):
            return np.zeros(n_points)
        if isinstance(spec, Categorical):
            return np.where(levels_without_rows(spec), np.nan, 0.0)
        if isinstance(spec, RandomEffect):
            return np.zeros(len(spec._levels))
        if isinstance(spec, Piecewise):
            # One SE per knot, base included, so the CI arrays match the term's
            # log_relativity vector, which every renderer zips against.
            return np.zeros(spec._knots.size)
        return np.zeros(1)

    indices = np.concatenate([np.arange(ag.start, ag.end) for ag in active_subs] or [[]]).astype(
        int
    )

    if isinstance(spec, RandomEffect):
        from superglm.inference.covariance import covariance_selected_diagonal
        from superglm.model.separated_levels import level_flags

        variance = np.maximum(covariance_selected_diagonal(Cov_active, indices), 0.0)
        separated, centre_on = level_flags(
            groups,
            dict(specs),
            dict(interaction_specs),
            name,
            spec._levels,
            centering="mean" if center else "native",
            flags=flags,
        )
        if center:
            # One coefficient per level and no base, so the map is a pure
            # selection and ``Vp`` is one matvec against the FULL covariance --
            # the block itself is the one this accessor may refuse to form.
            weights = np.zeros(Cov_active.shape[0], dtype=np.float64)
            over = indices if centre_on is None else indices[centre_on]
            weights[over] = 1.0 / len(over)
            column = _covariance_apply(Cov_active, weights)
            variance = mean_centered_variance(variance, column[indices], float(weights @ column))
        return np.where(False if separated is None else separated, np.nan, np.sqrt(variance))

    if slopes:
        Cov_g = level_covariance(Cov_active, indices, slopes)
        columns = np.arange(feature_groups[0].start, feature_groups[-1].end)
    else:
        Cov_g = Cov_active[np.ix_(indices, indices)]
        columns = feature_groups[0].start + _active_subgroup_columns(
            name, feature_groups, active_subs
        )

    if isinstance(spec, _SplineBase):
        shifted = _population_curve_se(
            spec,
            name,
            feature_groups,
            active_groups,
            Cov_active,
            interaction_specs,
            n_points=n_points,
            center=center,
            groups=groups,
            determines=determines,
        )
        if shifted is not None:
            return shifted
        return _spline_se(
            spec,
            name,
            feature_groups,
            active_groups,
            Cov_active,
            n_points=n_points,
            center=center,
            determines=determines,
        )

    if isinstance(spec, Numeric | Polynomial):
        from superglm.model.separated_levels import separated_coefficients

        # Blank where a separated numeric value or base-level slope moves the term.
        moved = separated_coefficients(groups, dict(specs), dict(interaction_specs), flags=flags)
        if moved is not None and moved[columns].any():
            return np.full(n_points if isinstance(spec, Polynomial) else 1, np.nan)

    if isinstance(spec, Polynomial):
        x_grid = np.linspace(spec._lo, spec._hi, n_points)
        M = np.asarray(curve_alone(spec).transform(x_grid), dtype=np.float64)
        if center:
            M = M - M.mean(axis=0)
        Q = M @ Cov_g
        se = np.sqrt(np.maximum(np.sum(Q * M, axis=1), 0.0))
        return withhold_undetermined(se, determines, columns, M)

    if isinstance(spec, Categorical):
        levels = list(spec._levels)
        # ``_non_base`` leaves out the levels no row carries, which are blanked below.
        position = {lev: j for j, lev in enumerate(spec._non_base)}
        # A contrast a separating direction moves has no finite estimate, so it has
        # no standard error, and the centre is the mean over the levels it leaves
        # determined (``separated_levels.level_flags``).
        from superglm.model.separated_levels import level_flags

        separated, centre_on = level_flags(
            groups,
            dict(specs),
            dict(interaction_specs),
            name,
            levels,
            centering="mean" if center else "native",
            flags=flags,
        )
        if center:
            rows = np.array([levels.index(lev) for lev in spec._non_base], dtype=np.intp)
            se_all = np.sqrt(
                _scatter_centered_variance(
                    np.maximum(np.diag(Cov_g), 0.0),
                    Cov_g,
                    rows,
                    len(levels),
                    centre_on,
                )
            )
        else:
            se_nonbase = np.sqrt(np.maximum(np.diag(Cov_g), 0.0))
            se_all = np.zeros(len(levels))
            for i, lev in enumerate(levels):
                idx = position.get(lev)
                if idx is not None:
                    se_all[i] = se_nonbase[idx]
        if separated is not None:
            se_all[separated] = np.nan
        se_all[levels_without_rows(spec)] = np.nan
        centre = _centre_weights(len(levels), centre_on) if center else None
        return _withhold_undetermined_levels(
            se_all, determines, columns, levels, spec._non_base, centre, slopes
        )

    if isinstance(spec, Piecewise):
        from superglm.model.separated_levels import level_flags

        of = groups, dict(specs), dict(interaction_specs), name, spec._knots
        separated, centre_on = level_flags(
            *of, centering="mean" if center else "native", flags=flags
        )
        M = knot_map(spec)
        if center:
            M = M - M[slice(None) if centre_on is None else centre_on].mean(axis=0)
        Q = M @ Cov_g
        se = np.sqrt(np.maximum(np.sum(Q * M, axis=1), 0.0))
        se = se if separated is None else np.where(separated, np.nan, se)
        return withhold_undetermined(se, determines, columns, M)

    if isinstance(spec, Numeric):
        # A single reported value: ``centering="mean"`` declines to shift it,
        # so there is no contrast to propagate and ``center`` cannot apply.
        se = np.array([np.sqrt(max(Cov_g[0, 0], 0.0))])
        return withhold_undetermined(se, determines, columns, np.ones((1, 1)))

    variance = np.maximum(np.diag(Cov_g), 0.0)
    if center:
        size = variance.size
        rows = np.arange(size, dtype=np.intp)
        variance = _scatter_centered_variance(variance, Cov_g, rows, size)
    return cast(NDArray, np.sqrt(variance))


def piecewise_knot_covariance(
    name: str,
    Cov_active: NDArray,
    active_groups: list[GroupSlice],
    specs: dict[str, Any],
) -> NDArray | None:
    """Covariance of a Piecewise term's per-knot log relativities.

    ``(J+2, J+2)`` with the base row/column identically zero, built through
    the same raw-basis-at-the-knots map as ``feature_se_from_cov``'s SE
    branch, so ``sqrt(diag(V))`` is that SE vector.  Carried on
    ``TermInference.knot_covariance`` because the variance BETWEEN knots is
    the quadratic form of both adjacent hats with their covariance --
    ``var f(x) = h1^2 V11 + 2 h1 h2 V12 + h2^2 V22`` -- which pointwise knot
    SEs cannot reproduce.  Returns ``None`` when no subgroup is active.
    """
    spec = specs[name]
    from superglm.inference.covariance import BinaryScaledCovariance

    if isinstance(Cov_active, BinaryScaledCovariance):
        covariance = piecewise_knot_covariance(name, Cov_active.base, active_groups, specs)
        if covariance is None:
            return None
        with np.errstate(over="ignore"):
            return np.ldexp(covariance, Cov_active.exponent)
    active_subs = without_level(ag for ag in active_groups if ag.feature_name == name)
    if not active_subs:
        return None
    indices = np.concatenate([np.arange(ag.start, ag.end) for ag in active_subs])
    Cov_g = Cov_active[np.ix_(indices, indices)]
    M = knot_map(spec)
    return cast(NDArray, M @ Cov_g @ M.T)


def _principal_root(covariance: NDArray) -> NDArray:
    """The principal square root ``V diag(sqrt(lambda)) V'`` of a covariance.

    A positive-semidefinite matrix has exactly one positive-semidefinite square
    root (Higham, *Functions of Matrices*, ch. 6), so normal draws ``z @ root``
    follow the covariance alone: not the basis an eigensolver picks inside a
    repeated eigenvalue's eigenspace, nor the eigenvectors' signs, nor whether
    a factorisation completes; rescaling the covariance by ``c^2`` rescales the
    root by ``c``.  An eigenvalue within ``k eps lambda_max`` of zero, the
    eigensolver's resolution (LAPACK Users' Guide, sec. 4.7.1), is a null
    direction: the root is only Hoelder-1/2 in its eigenvalues there, so their
    rounding would otherwise reach ``sqrt(eps)`` of the draws.
    """
    values, vectors = np.linalg.eigh(covariance)
    resolved = values > covariance.shape[0] * EPS * values[-1]
    return (vectors * np.sqrt(np.where(resolved, values, 0.0))) @ vectors.T


def simultaneous_band_and_critical_value(
    feature: str,
    *,
    result: PIRLSResult,
    groups: list[GroupSlice],
    specs: dict[str, Any],
    covariance_fn,
    alpha: float = 0.05,
    n_sim: int = 10_000,
    n_points: int = 200,
    seed: int = 42,
    center: bool = False,
    interaction_specs: Mapping[Any, Any] | None = None,
    determines: Determinacy | None = None,
    interval_df: float | None = None,
) -> tuple[pd.DataFrame, float]:
    """Simultaneous confidence bands for a spline feature, and their critical value.

    The critical value is the simulated quantile itself, since backing it out
    of exponentiated endpoints loses it below their rounding. ``center=True``
    bands the mean-centered curve, whose quantile of ``max_x |f(x)| / se(x)``
    differs, so it is computed through the centered map. A curve an ``sz``
    term moves onto its population curve is banded on that curve with its
    covariance ``V_f`` (``_population_curve_map``). Every covariance is drawn
    through its principal square root (``_principal_root``).  ``determines`` leaves
    NaN each error it does not determine, and then no band: the band is one
    statement about every point. When ``interval_df`` is set, both bands use
    Student's t on that many degrees of freedom instead of the normal distribution.
    """
    from superglm.features.spline import _SplineBase

    spec = specs.get(feature)
    if not isinstance(spec, _SplineBase):
        raise TypeError(
            f"simultaneous_bands() only supports spline features, "
            f"got {type(spec).__name__} for '{feature}'."
        )

    Cov_active, active_groups = covariance_fn()
    from superglm.inference.covariance import BinaryScaledCovariance

    exponent = 0
    if isinstance(Cov_active, BinaryScaledCovariance):
        Cov_active, exponent = Cov_active.base, Cov_active.exponent
    beta = result.beta
    feature_groups = without_level(g for g in groups if g.feature_name == feature)

    active_subs = without_level(ag for ag in active_groups if ag.feature_name == feature)
    if not active_subs:
        raise ValueError(f"Feature '{feature}' is inactive (all coefficients zeroed).")

    indices = np.concatenate([np.arange(ag.start, ag.end) for ag in active_subs])
    Cov_g = Cov_active[np.ix_(indices, indices)]

    x_grid = curve_grid(spec, n_points)
    M = np.asarray(spec.transform(x_grid), dtype=np.float64)
    active_cols = _active_subgroup_columns(feature, feature_groups, active_subs)
    M = M[:, active_cols]
    if center:
        M = M - M.mean(axis=0)

    Q = M @ Cov_g
    se = np.sqrt(np.maximum(np.sum(Q * M, axis=1), 0.0))

    beta_g = np.concatenate(
        [
            beta[g.sl]
            for g in feature_groups
            if any(ag.feature_name == feature and ag.name == g.name for ag in active_subs)
        ]
    )
    log_rel = M @ beta_g

    rng = np.random.default_rng(seed)
    mapped = _population_curve_map(
        spec,
        feature,
        feature_groups,
        active_groups,
        Cov_active,
        interaction_specs,
        x_grid,
        center=center,
        groups=groups,
        determines=determines,
    )
    if mapped is not None:
        from superglm.features.factor_smooth import population_curve_shift

        shift = population_curve_shift(feature, spec, x_grid, interaction_specs, groups, beta)
        log_rel = log_rel + (shift - np.mean(shift) if center else shift)
        covariance, shown = mapped
        se = np.where(shown, np.sqrt(np.maximum(np.diag(covariance), 0.0)), np.nan)
        f_sim = (
            rng.standard_normal((n_sim, se.size)) @ _principal_root(covariance)
            if shown.all()
            else None
        )
    else:
        se = withhold_undetermined(se, determines, feature_groups[0].start + active_cols, M)
        f_sim = None
        if not np.isnan(se).any():
            beta_sim = rng.standard_normal((n_sim, Cov_g.shape[0])) @ _principal_root(Cov_g)
            f_sim = beta_sim @ M.T

    # A standard error below the rounding of the largest one carries no
    # information; the floor is relative, so rescaling the response moves it too.
    c_sim = np.nan
    if f_sim is not None:
        se_safe = np.maximum(se, max(SQRT_EPS * float(np.max(se)), TINY))
        T_sim = np.max(np.abs(f_sim) / se_safe[np.newaxis, :], axis=1)
        if interval_df is not None and np.isfinite(interval_df):
            # One noise estimate scales the whole curve, so one draw scales each simulation.
            T_sim /= np.sqrt(rng.chisquare(interval_df, n_sim) / interval_df)
        c_sim = float(np.quantile(T_sim, 1.0 - alpha))

    z = critical_value(alpha, interval_df)

    if exponent:
        se = np.ldexp(se, exponent // 2)

    bands = pd.DataFrame(
        {
            "x": x_grid,
            "log_relativity": log_rel,
            "relativity": _safe_exp(log_rel),
            "se": se,
            "ci_lower_pointwise": _safe_exp(log_rel - z * se),
            "ci_upper_pointwise": _safe_exp(log_rel + z * se),
            "ci_lower_simultaneous": _safe_exp(log_rel - c_sim * se),
            "ci_upper_simultaneous": _safe_exp(log_rel + c_sim * se),
        }
    )
    return bands, c_sim


def simultaneous_bands(feature: str, **kwargs: Any) -> pd.DataFrame:
    """The bands of :func:`simultaneous_band_and_critical_value`, without the critical value.

    Deprecated: ``superglm.inference`` and ``superglm.inference.term`` serve
    it with a FutureWarning; ``SuperGLM.simultaneous_bands`` is the public form.
    """
    return simultaneous_band_and_critical_value(feature, **kwargs)[0]


__all__ = [
    "feature_se_from_cov",
    "piecewise_knot_covariance",
    "simultaneous_band_and_critical_value",
]
