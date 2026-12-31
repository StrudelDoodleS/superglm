"""NEON: Learn each term again from what sums of raw rows say, as a build learns it.

``TermFacts`` holds what the rows kept say of one term: averages of its columns and its squeezed rows.
``learned`` returns the term as a build on those rows would make it: the levels, pairs and blank
rows that have a column, and its maps (a polynomial's components, a blank row's average, a
tensor's or a level curve's centring, the average a slope is measured from). ``own_columns`` gives
its raw rows in those coordinates and ``columns_left`` which of them the rows kept leave a column.
``keep_slope_averages`` records what ``inference._number_slope.keep_averages`` does. Knots,
boundaries, and the smoothing transform, which the fit moves, are not touched here.

Not here: the raw columns (``model.raw_rows``) and the design blocks (``model.squeezed_design``).
"""

from __future__ import annotations

import copy
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, cast

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from superglm._predictor_compiler import curve_info
from superglm.features._spline_build import projected_penalty, tensor_marginal_info
from superglm.features._spline_identifiability import projection_centred_on
from superglm.features._spline_penalties import structural_penalty_ranks
from superglm.features.categorical import Categorical
from superglm.features.interaction import (
    CategoricalInteraction,
    NumericCategorical,
    PolynomialCategorical,
    PolynomialInteraction,
    SplineCategorical,
    SplineNumeric,
    TensorInteraction,
    _declare_curve,
    _normalize_cardinal_margin,
    _normalize_tensor_penalty,
    _zero_at_blanks,
)
from superglm.features.missing import (
    BLOCK,
    LEVEL,
    has_level,
    require_pair,
    require_value,
    takes_blanks,
)
from superglm.features.numeric import NumberScale, scale_of
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.piecewise import Piecewise
from superglm.features.polynomial import Polynomial
from superglm.features.spline import CardinalCRSpline
from superglm.model.squeezed_rows import level_rows
from superglm.types import GroupInfo, GroupSlice, TensorMarginalInfo


@dataclass(frozen=True)
class TermFacts:
    """NEON: What the rows kept say of one term.

    ``average`` and ``weighted`` are the averages of its raw columns, and ``averaged`` and
    ``fitted`` those of its ``averaged_rows``: the first of each pair under the weights a build
    centres on, the second under the fit's weights. ``counts`` and ``met`` are the rows behind each
    raw and each averaged column, and ``total`` all rows. ``distinct`` counts the numbers each
    level reads (``SqueezedRows.distinct``), the base level's first. ``only`` holds, for each
    number the term reads (``raw_rows.numbers_read``), its value if it takes a single one: an
    average would miss it by a rounding, which a fit would take for data. ``shift`` is the weighted
    total of the offset on a main effect's blank rows.
    """

    average: NDArray[np.float64]
    weighted: NDArray[np.float64]
    averaged: NDArray[np.float64]
    fitted: NDArray[np.float64]
    counts: NDArray[np.float64]
    met: NDArray[np.float64]
    total: int
    distinct: tuple[int, ...]
    only: tuple[float | None, ...]
    shift: float
    rows: NDArray[np.float64]
    weights: NDArray[np.float64]


def learned(
    name: Hashable, spec: Any, facts: Mapping[Hashable, TermFacts], terms: Mapping[Hashable, Any]
) -> Any:
    """NEON: Return a copy of the first fit's ``spec`` as a build on the rows kept would make it.

    ``terms`` holds the main effects already learned, which an interaction reads.
    """
    found, its = copy.deepcopy(spec), facts[name]
    if isinstance(found, CategoricalInteraction):
        _place_pairs(found, spec, its, [facts[parent] for parent in spec.parent_names], terms)
    elif isinstance(found, TensorInteraction):
        require_pair(found.parent_names, its.met[0] > 0.0)
        _learn_margins(found, its, terms)
    elif isinstance(found, SplineCategorical | NumericCategorical | PolynomialCategorical):
        factor = terms[found.cat_name]
        found._non_base, found._base_level = list(factor._non_base), factor._base_level
        if isinstance(found, NumericCategorical):
            only = facts[found.num_name].only[0]
            found._number = _scale(cast(NumberScale, found._number), its.averaged, only)
        elif isinstance(found, PolynomialCategorical):
            found._poly = _zero_at_blanks(terms[found.poly_name])
        else:
            require_pair(found.parent_names, its.met[0] > 0.0)
            found._unseen, found._unseen_constant = {}, {}
    elif isinstance(found, PolynomialInteraction):
        # NEON: The first raw column is one on a row that has both numbers.
        require_pair(found.parent_names, its.counts[0] > 0.0)
        found._poly1 = _zero_at_blanks(terms[found.poly1_name])
        found._poly2 = _zero_at_blanks(terms[found.poly2_name])
    else:
        _learn_main_effect(name, found, spec, its)
    return found


def own_columns(
    first: Any, found: Any, facts: TermFacts, rows: NDArray[np.float64]
) -> NDArray[np.float64]:
    """NEON: Return raw ``rows`` of ``first`` in ``found``'s coordinates, blank rows filled in.

    ``found`` is ``learned`` from ``first``, whose every level keeps its columns here. A curve's
    columns stay on its raw basis, where its block's own projection reads them.
    """
    if isinstance(found, TensorInteraction):
        assert found._marginal1 is not None and found._marginal2 is not None
        return rows @ np.kron(found._marginal1.projection, found._marginal2.projection)
    if isinstance(found, PolynomialInteraction):
        return rows @ np.kron(_components(found._poly1), _components(found._poly2))
    if isinstance(found, PolynomialCategorical):
        return rows @ np.kron(np.eye(len(first._non_base)), _components(found._poly))
    if getattr(found, "_blank", None) is None:
        return _in_components(found, rows)
    own, gap = _in_components(found, rows[:, :-1]), rows[:, -1:]
    blank = _at_a_blank(found, facts)
    still = any(value is not None for value in facts.only)
    own = np.tile(blank, (len(rows), 1)) if still else own + gap * blank
    return np.column_stack([own, gap]) if has_level(first) else own


def columns_left(first: Any, found: Any, group: GroupSlice) -> list[int] | slice:
    """NEON: Return which of a ``first`` fit's ``group``'s own columns ``found`` still has."""
    if group.subgroup_type == BLOCK:
        return slice(None) if has_level(found) else []
    if group.level is not None:
        return slice(None) if group.level in found._non_base else []
    if group.subgroup_type == "special":
        had, has = first._active_special_cols, found._active_special_cols
    elif isinstance(first, CategoricalInteraction):
        had, has = first._pairs, set(found._pairs)
    elif isinstance(first, Categorical | NumericCategorical):
        had, has = first._non_base, set(found._non_base)
    else:
        return slice(None)
    return [j for j, each in enumerate(had) if each in has]


# ── main effects ──────────────────────────────────────────────────────────────


def polynomial_behind(spec: Any) -> Polynomial | None:
    """NEON: Return the polynomial behind a main effect, an ordered term's inner one included."""
    inner = spec._basis_spline if isinstance(spec, OrderedCategorical) else spec
    return inner if isinstance(inner, Polynomial) else None


def _components(spec: Any) -> NDArray[np.float64]:
    """NEON: Return the map from Legendre columns, the constant first, to a polynomial's columns."""
    poly = cast(Polynomial, polynomial_behind(spec))
    whole = scipy.linalg.solve_triangular(poly._R, np.eye(poly.degree + 1), lower=False)
    return whole[:, list(poly.powers)]


def _in_components(spec: Any, rows: NDArray[np.float64]) -> NDArray[np.float64]:
    """NEON: Return raw rows of a main effect with a polynomial's columns in its components."""
    poly = polynomial_behind(spec)
    if poly is None:
        return rows
    # NEON: The columns of an ordered term's free levels follow the polynomial's.
    own = poly.degree + 1
    return np.column_stack([rows[:, :own] @ _components(spec), rows[:, own:]])


def _learn_main_effect(name: Hashable, found: Any, first: Any, facts: TermFacts) -> None:
    """NEON: Set ``found``'s levels, components and what a blank row reads, in place."""
    poly, blank = polynomial_behind(found), getattr(found, "_blank", None)
    if blank is not None:
        require_value(name, facts.met[:1])
        gaps = int(facts.counts[-1])
        fitted = blank.fitted and gaps > 0
        found._blank = blank = replace(blank, fitted=fitted, n_rows=gaps, claims=None)
    inner, active = found, []
    if isinstance(found, Categorical):
        _place_levels(name, found, facts)
    elif isinstance(found, OrderedCategorical):
        inner, active = (
            found._basis_spline,
            found._active_special_cols if found.has_specials else [],
        )
    # NEON: The columns of an ordered term's free levels and of blank rows follow the others.
    stop = len(facts.counts) - len(active) - (blank is not None)
    if active:
        effective = np.zeros(len(found._specials))
        effective[active] = facts.counts[stop : stop + len(active)]
        found._place_specials(effective, str(name))
    if poly is not None:
        # NEON: The components are orthonormal over the rows it reads: no blank ones and no free levels.
        own = poly._factor_of(facts.rows[:, : poly.degree + 1], facts.weights)
        poly._R = own / np.sqrt(facts.weighted[0])
    if isinstance(inner, Piecewise):
        _check_breaks(name, facts, stop)
    if blank is None:
        return
    row = _at_a_blank(found, facts)
    if isinstance(found, OrderedCategorical):
        shares = _stream(found, facts.averaged, facts.fitted)
        row = np.zeros(len(shares) - 1) if blank.fitted else shares[1:] / shares[0]
    elif isinstance(found, Categorical):
        left = [level in found._non_base for level in first._non_base if level != LEVEL]
        row = np.empty(0) if blank.fitted else row[: len(left)][left]
    found._blank = replace(blank, row=row)


def _check_breaks(name: Hashable, facts: TermFacts, stop: int) -> None:
    """NEON: Raise, as ``Piecewise._validate_support`` does, if the rows kept miss one of its breaks.

    Its columns are the raw ones before ``stop``; the others mark the rows it does not read.
    """
    there = 1.0 - facts.rows[:, stop:].sum(axis=1)
    whole = np.sqrt(facts.weights)[:, None] * np.column_stack([there, facts.rows[:, :stop]])
    if np.linalg.matrix_rank(whole) < whole.shape[1]:
        raise ValueError(
            f"NEON: The rows kept of {name!r} do not reach every break of its Piecewise basis, so its "
            "slopes are not settled; keep more rows, or fit again with fewer breaks."
        )


def _stream(spec: Any, average: NDArray, weighted: NDArray) -> NDArray[np.float64]:
    """NEON: Return the averages under the weights ``spec``'s build learns from."""
    return average if getattr(spec, "_build_weight", "sample") == "geometry" else weighted


def _at_a_blank(spec: Any, facts: TermFacts) -> NDArray[np.float64]:
    """NEON: Return what a blank row reads in a main effect's own columns, beside any level's."""
    average = _stream(spec, facts.average, facts.weighted)[:-1]
    # NEON: A level measured from the base, not from the average (``_predictor_compiler._average_row``).
    if has_level(spec) and isinstance(spec, Categorical | OrderedCategorical | Piecewise):
        average = np.zeros_like(average)
    there = _stream(spec, facts.averaged, facts.fitted)[0]
    return _in_components(spec, average[None] / there)[0]


def _place_levels(name: Hashable, found: Categorical, facts: TermFacts) -> None:
    """NEON: Give each level with a row kept a column and pin the others, as a build does."""
    at = found._non_base_indices()
    rows, share = np.zeros(len(found._levels)), np.zeros(len(found._levels))
    rows[at], share[at] = facts.counts[: len(at)], facts.weighted[: len(at)]
    # NEON: The base level has the other rows: counts are whole numbers, so the difference is exact.
    rows[found._levels.index(found._base_level)] = facts.total - facts.counts.sum()
    effective = np.where(rows > 0.0, np.maximum(share, np.finfo(np.float64).tiny), 0.0)
    averaged = takes_blanks(found) and found._levels[-1] == LEVEL and not has_level(found)
    found._place_levels(effective, averaged, share, feature_name=str(name))


# ── interactions ──────────────────────────────────────────────────────────────


def _place_pairs(
    found: CategoricalInteraction,
    first: CategoricalInteraction,
    facts: TermFacts,
    factors: Sequence[TermFacts],
    terms: Mapping,
) -> None:
    """NEON: Give each pair of levels the rows kept identify a column, as a build does, in place."""
    names = [first._base1, *first._non_base1], [first._base2, *first._non_base2]
    width, rows = len(names[1]) + 1, np.zeros((len(names[0]), len(names[1])))
    # NEON: Rows where one factor reads its average, by the other's level (``raw_rows._blank_pairs``).
    beside, under, both = np.split(facts.met, [len(rows), len(rows) + width - 1])
    for (level, across), count in zip(first._pairs, facts.counts, strict=True):
        rows[names[0].index(level), names[1].index(across)] = count
    rows[1:, 0] = factors[0].counts[: len(rows) - 1] - rows[1:].sum(axis=1) - beside[1:]
    rows[0, 1:] = factors[1].counts[: width - 2] - rows[:, 1:].sum(axis=0) - under[1:]
    rows[0, 0] = facts.total - rows.sum() - facts.met.sum()
    parents = one, other = [terms[parent] for parent in found.parent_names]
    found._read_parents(one, other)
    order = [
        [its.index(level) for level in (factor._base_level, *factor._non_base)]
        for its, factor in zip(names, parents, strict=True)
    ]

    def blank_pairs() -> NDArray[np.intp]:
        wide = len(order[1]) + 1
        first_at, second_at = (
            np.flatnonzero(b[o]) for b, o in ((beside, order[0]), (under, order[1]))
        )
        met = [first_at * wide + wide - 1, second_at - wide, np.flatnonzero(both) - 1]
        return np.unique(np.concatenate(met))

    seen = rows[np.ix_(*order)] > 0.0
    if not seen[1:, 1:].any():
        raise ValueError(
            f"NEON: The rows kept have no pair of levels of {found.parent_names[0]!r} and "
            f"{found.parent_names[1]!r} beside their base levels, so their interaction has nothing to "
            "estimate; keep more rows, or fit again without it."
        )
    found._place_cells(seen, one, other, blank_pairs)


def _scale(first: NumberScale, averaged: NDArray, only: float | None) -> NumberScale:
    """NEON: Return a number's scale from averages of its place in the ``first`` fit's range."""
    if only is not None:
        return first._replace(centre=only, spread=0.0, step=1.0)
    there, (place, square, decimals) = averaged[0], averaged[-3:]
    middle, span = float(place / there), (first.hi - first.lo) or 1.0
    spread = float(span * np.sqrt(max(square / there - middle**2, 0.0)))
    return scale_of(first.lo, first.hi, first.lo + span * middle, spread, whole=decimals == 0.0)


def _learn_margins(found: TensorInteraction, facts: TermFacts, terms: Mapping) -> None:
    """NEON: Centre both margins of ``found`` on the rows kept, in place."""
    first, second = cast(TensorMarginalInfo, found._marginal1), found._marginal2
    assert second is not None
    width, (one, other) = first.projection.shape[0], (each is not None for each in facts.only)
    if isinstance(found, SplineNumeric):
        found._number = _scale(cast(NumberScale, found._number), facts.averaged, facts.only[1])
        # The curve is centred on the fitting weights (``SplineNumeric._marginal_ingredients``).
        found._marginal1 = _centred(
            first, facts.fitted[1 : 1 + width], terms[found.feat1_name], one
        )
        found._marginal2 = replace(second, projection=found._in_spreads(second.knots[1:-1]))
        return
    found._marginal1 = _centred(first, facts.averaged[1 : 1 + width], terms[found.feat1_name], one)
    found._marginal2 = _centred(second, facts.averaged[1 + width :], terms[found.feat2_name], other)


def _centred(
    margin: TensorMarginalInfo, average: NDArray, parent: Any, still: bool
) -> TensorMarginalInfo:
    """NEON: Return ``margin`` centred on rows whose raw basis columns have this ``average``.

    ``tensor_marginal_info`` reads the rows only through that average, so it is given a few points
    of the range with (signed) weights under which the basis has it. ``still`` says the margin
    reads one value: nothing is left of it once centred, and rounding must not stand in for it.
    """
    spline: Any = cast(Any, margin.raw_basis_eval).__self__
    ends = np.concatenate([[margin.lo], np.sort(spline.fitted_knots), [margin.hi]])
    points = np.unique(ends[:-1, None] + np.diff(ends)[:, None] * np.linspace(0.0, 1.0, 6))
    basis = np.asarray(spline._basis_matrix(points).toarray())
    found = tensor_marginal_info(
        spline,
        points,
        support=points,
        counts=np.linalg.lstsq(basis.T, average, rcond=None)[0],
        precision=np.ones(len(points)),
        root_coordinates=margin.penalty_root is not None,
    )
    inner = parent._basis_spline if isinstance(parent, OrderedCategorical) else parent
    borrowed = isinstance(spline, CardinalCRSpline) and not isinstance(inner, CardinalCRSpline)
    if borrowed or spline.period is not None:
        _normalize_cardinal_margin(found)
    projection = found.projection * (not still)
    return replace(found, basis=np.empty((0, found.K_eff)), projection=projection)


def curve_info_of(
    first: Any, spec: Any, facts: TermFacts, group: GroupSlice, rows: NDArray, weights: NDArray
) -> GroupInfo:
    """NEON: Return the penalty of a curve, or of a level's curve, centred on the rows kept.

    ``rows`` are its squeezed raw columns, which say whether the rows settle its straight part: for
    a level's curve its own rows alone.
    """
    if not isinstance(spec, SplineCategorical):
        curve = spec._basis_spline if isinstance(spec, OrderedCategorical) else spec
        centred = partial(projection_centred_on, facts.average[: rows.shape[1]])
        return curve_info(curve, *projected_penalty(curve, centred), rows, weights)
    curve = spec._spline_spec
    projected_penalty(curve, partial(projection_centred_on, facts.averaged[1:]))
    projection = spec._projection = curve._interaction_projection
    omega = curve._build_penalty()
    omega = omega if projection is None else projection.T @ omega @ projection
    info = GroupInfo(
        columns=None,
        n_cols=len(omega),
        penalty_matrix=omega,
        reparametrize=True,
        projection=projection,
    )
    info.structural_ranks = structural_penalty_ranks(curve, info)
    values = facts.distinct[1 + first._non_base.index(group.level)]
    _declare_curve(spec, group.level, info, *level_rows(rows, weights, values), True)
    return info


def tensor_infos(spec: TensorInteraction, split: bool) -> list[GroupInfo]:
    """NEON: Return the groups of a ``learned`` tensor: its penalties in its new coordinates.

    ``split`` says whether the first fit gave a decomposed tensor its bilinear group.
    """
    m1, m2 = cast(TensorMarginalInfo, spec._marginal1), cast(TensorMarginalInfo, spec._marginal2)
    first, second = (
        _normalize_tensor_penalty(m.penalty) if m.normalize_penalty else m.penalty for m in (m1, m2)
    )
    omegas = np.kron(first, np.eye(m2.K_eff)), np.kron(np.eye(m1.K_eff), second)
    infos = spec._build_group_infos(*omegas, unidentified=int(spec._decompose and not split))
    return [infos] if isinstance(infos, GroupInfo) else infos


def keep_slope_averages(
    lines: Mapping[Hashable, Any],
    number: Hashable,
    interactions: Mapping[Hashable, Any],
    facts: Mapping[Hashable, TermFacts],
    sums: NDArray[np.float64],
) -> None:
    """NEON: Record on each curve-by-number term what the number's other slopes add on average.

    ``lines`` holds the first fit's terms linear in ``number``, and ``sums`` their weighted
    ``raw_rows.slope_rows``. Rows of a level with one value of the number are left out, as the
    level's own slope has no finite estimate.
    """
    slopes = [interactions[name] for name, line in lines.items() if isinstance(line, SplineNumeric)]
    by_factor = [name for name, line in lines.items() if isinstance(line, NumericCategorical)]
    table = sums.reshape(1 + sum(len(facts[name].distinct) for name in by_factor), -1)
    totals, left_out, start = table[0], {}, 1
    for name in by_factor:
        spec, line, values = interactions[name], lines[name], np.array(facts[name].distinct)
        its, start = table[start : start + len(values)], start + len(values)
        if not np.any(values == 1):
            continue
        if left_out:
            raise ValueError(
                f"NEON: {number!r} takes one value on a level of {[*left_out][0]!r} and on one of "
                f"{spec.cat_name!r}, whose rows update() cannot leave out together; call "
                "fit_reml() on all the rows to keep instead."
            )
        single = [(line._base_level, *line._non_base)[j] for j in np.flatnonzero(values == 1)]
        left_out[spec.cat_name] = [x for x in (spec._base_level, *spec._non_base) if x in single]
        totals = its[values != 1].sum(axis=0)
    if not totals[0] > 0.0:
        totals, left_out = table[0], {}
    averages, beside, at = totals[1:] / totals[0], {}, 0
    for name, line in lines.items():
        spec = interactions[name]
        if isinstance(spec, SplineNumeric):
            projection = cast(TensorMarginalInfo, spec._marginal1).projection
            own, at = averages[at : at + len(projection)], at + len(projection)
            beside[name] = spec._per_spread(own @ projection)
        elif isinstance(spec, NumericCategorical):
            own, at = averages[at : at + len(line._non_base)], at + len(line._non_base)
            beside[name] = own[[level in spec._non_base for level in line._non_base]]
        else:
            own, at = averages[at : at + 1], at + 1
            squared = len(set(spec.parent_names)) == 1
            beside[name] = 2.0 * own + slopes[0]._number.step if squared else own
    for slope in slopes:
        slope._beside, slope._levels_out = beside, left_out
