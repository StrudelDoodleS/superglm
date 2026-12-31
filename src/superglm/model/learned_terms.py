"""Re-learning each term's data-dependent state from per-label squeezed rows.

``TermFacts`` holds what the rows kept say of one term. ``learned`` rebuilds each term's
active levels, factor pairs, blank-row averages, polynomial components, margin centring and
numeric scales as a fresh build on the rows kept would; ``own_columns`` maps raw columns into
those coordinates; ``columns_left`` selects the columns still active; ``curve_info_of`` and
``tensor_infos`` build projected smoothing penalties; ``polynomial_behind`` unwraps a term's
polynomial; and ``keep_slope_averages`` records per-number average slopes. Knots, boundaries
and the smoothing reparametrisation are left untouched.

Not here: raw column evaluation (``model.raw_rows``) and design assembly
(``model.squeezed_design``).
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
from superglm.features._spline_build import (
    projected_penalty,
    stands_still,
    tensor_marginal_info,
)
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
    """What the rows kept say of one term.

    ``average`` and ``weighted`` are the means of its raw columns, and ``averaged`` and ``fitted``
    those of its ``averaged_rows``: the first of each pair under geometry weights (used to centre
    terms), the second under the fit's sample weights. ``counts`` and ``met`` hold unweighted sums
    of the raw and averaged columns over positive-weight real rows, and ``total`` is the total
    positive-weight real-row count. ``distinct`` gives the capped distinct-value count per factor
    level (base first, ``SqueezedRows.distinct``). ``only`` holds each numeric stream's single
    value if constant (``raw_rows.numbers_read``), avoiding rounding drift that a fit would mistake
    for variation. ``shift`` is the weighted offset total on a main effect's blank rows, and
    ``rows`` and ``weights`` are the term's squeezed raw columns and faded weights.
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
    """Return a copy of the first fit's ``spec`` with its learned state rebuilt for the rows kept.

    ``terms`` holds the already-learned main effects needed when rebuilding an interaction.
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
        # Raw column 0 is the degree-(0, 0) product: 1 on rows with both values, 0 otherwise.
        require_pair(found.parent_names, its.counts[0] > 0.0)
        found._poly1 = _zero_at_blanks(terms[found.poly1_name])
        found._poly2 = _zero_at_blanks(terms[found.poly2_name])
    else:
        _learn_main_effect(name, found, spec, its)
    return found


def own_columns(
    first: Any, found: Any, facts: TermFacts, rows: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Map ``first``'s raw ``rows`` into ``found``'s learned coordinates, filling in blank rows.

    ``found`` is rebuilt from ``first`` via ``learned``; all of ``first``'s level columns remain
    present here (filtered later by ``columns_left``). Spline curves stay on their raw basis so
    each block applies its own identifiability projection.
    """
    if isinstance(found, TensorInteraction):
        assert found._marginal1 is not None and found._marginal2 is not None
        one, other = found._marginal1.projection, found._marginal2.projection
        # Write exact zeros when either margin stands still (holds one value over the rows). Check
        # ``facts.only`` first, then each curve's rows for a value carrying rounding: each raw
        # margin basis sums to one, so summing over the other margin recovers a margin's rows
        # instead of testing products (which shrink below rounding when both inputs barely move).
        # A plain number checks ``facts.only`` only: far from the first fit's range its linear
        # basis rows are large, inflating both its norm and the cancellation rounding in the
        # curve's sums.
        pairs = rows.reshape(len(rows), len(one), len(other))
        still = any(value is not None for value in facts.only)
        still = still or stands_still(pairs.sum(axis=2), None, one)
        if not isinstance(found, SplineNumeric):
            still = still or stands_still(pairs.sum(axis=1), None, other)
        return (rows @ np.kron(one, other)) * (not still)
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
    """Return the indices or slice of ``first``'s ``group`` columns still active in ``found``."""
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
    """Return the ``Polynomial`` behind ``spec`` (unwrapping ordered terms), or ``None``."""
    inner = spec._basis_spline if isinstance(spec, OrderedCategorical) else spec
    return inner if isinstance(inner, Polynomial) else None


def _components(spec: Any) -> NDArray[np.float64]:
    """Return the map from raw Legendre columns (degree ``0`` first) to polynomial components."""
    poly = cast(Polynomial, polynomial_behind(spec))
    whole = scipy.linalg.solve_triangular(poly._R, np.eye(poly.degree + 1), lower=False)
    return whole[:, list(poly.powers)]


def _in_components(spec: Any, rows: NDArray[np.float64]) -> NDArray[np.float64]:
    """Map any leading polynomial columns in ``rows`` into ``spec``'s orthogonal components."""
    poly = polynomial_behind(spec)
    if poly is None:
        return rows
    # Free special-level columns of an OrderedCategorical follow its polynomial columns.
    own = poly.degree + 1
    return np.column_stack([rows[:, :own] @ _components(spec), rows[:, own:]])


def _learn_main_effect(name: Hashable, found: Any, first: Any, facts: TermFacts) -> None:
    """Update ``found``'s active levels, polynomial factor and blank-row average in place."""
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
    # Special-level columns and the trailing blank indicator follow the term's own columns.
    stop = len(facts.counts) - len(active) - (blank is not None)
    if active:
        effective = np.zeros(len(found._specials))
        effective[active] = facts.counts[stop : stop + len(active)]
        found._place_specials(effective, str(name))
    if poly is not None:
        # Orthonormalise only over rows the polynomial reads (excluding blanks and specials).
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
    """Raise ``ValueError`` if the rows kept leave a ``Piecewise`` break unidentified.

    Matches ``Piecewise._validate_support``; raw columns ``:stop`` hold the piecewise basis and
    ``stop:`` mark rows the piecewise basis does not read.
    """
    there = 1.0 - facts.rows[:, stop:].sum(axis=1)
    whole = np.sqrt(facts.weights)[:, None] * np.column_stack([there, facts.rows[:, :stop]])
    if np.linalg.matrix_rank(whole) < whole.shape[1]:
        raise ValueError(
            f"The rows kept for {name!r} do not reach every break of its Piecewise basis, so its "
            "slopes are not identified; keep more rows, or call fit_reml() with fewer breaks."
        )


def _stream(spec: Any, average: NDArray, weighted: NDArray) -> NDArray[np.float64]:
    """Return ``average`` or ``weighted`` according to the weights ``spec``'s build learns from."""
    return average if getattr(spec, "_build_weight", "sample") == "geometry" else weighted


def _at_a_blank(spec: Any, facts: TermFacts) -> NDArray[np.float64]:
    """Return a blank row's filled values in a main effect's own columns."""
    average = _stream(spec, facts.average, facts.weighted)[:-1]
    # Fitted blank levels measure from base rather than mean (_predictor_compiler._average_row).
    if has_level(spec) and isinstance(spec, Categorical | OrderedCategorical | Piecewise):
        average = np.zeros_like(average)
    there = _stream(spec, facts.averaged, facts.fitted)[0]
    return _in_components(spec, average[None] / there)[0]


def _place_levels(name: Hashable, found: Categorical, facts: TermFacts) -> None:
    """Activate levels present in the rows kept and pin absent ones on ``found``."""
    # Keep the base level the first fit settled on rather than an absent one pinned by
    # ``bind_levels``. Asking for the absent level again would fall back to this window's own base.
    if found._pinned_base is not None:
        found._pinned_base = found._base_level
    at = found._non_base_indices()
    rows, share = np.zeros(len(found._levels)), np.zeros(len(found._levels))
    rows[at], share[at] = facts.counts[: len(at)], facts.weighted[: len(at)]
    # Base-level row count is exact integer subtraction from the total positive-weight rows.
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
    """Rebuild active and aliased factor pairs on ``found`` from the rows kept, in place."""
    names = [first._base1, *first._non_base1], [first._base2, *first._non_base2]
    width, rows = len(names[1]) + 1, np.zeros((len(names[0]), len(names[1])))
    # Split blank-average counts: first blank by second level, second blank by first, both blank.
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
            f"The rows kept contain no pair of non-base levels for {found.parent_names[0]!r} and "
            f"{found.parent_names[1]!r}, so their interaction has nothing to estimate; keep more "
            "rows, or call fit_reml() without this interaction."
        )
    found._place_cells(seen, one, other, blank_pairs)


def _scale(first: NumberScale, averaged: NDArray, only: float | None) -> NumberScale:
    """Rebuild a ``NumberScale`` from normalised-position moments relative to ``first``'s range."""
    if only is not None:
        return first._replace(centre=only, spread=0.0, step=1.0)
    there, (place, square, decimals) = averaged[0], averaged[-3:]
    middle, span = float(place / there), (first.hi - first.lo) or 1.0
    spread = float(span * np.sqrt(max(square / there - middle**2, 0.0)))
    return scale_of(first.lo, first.hi, first.lo + span * middle, spread, whole=decimals == 0.0)


def _learn_margins(found: TensorInteraction, facts: TermFacts, terms: Mapping) -> None:
    """Re-centre both margins of ``found`` on the rows kept, in place."""
    first, second = cast(TensorMarginalInfo, found._marginal1), found._marginal2
    assert second is not None
    width = first.projection.shape[0]
    if isinstance(found, SplineNumeric):
        found._number = _scale(cast(NumberScale, found._number), facts.averaged, facts.only[1])
        # The curve is centred on the fitting weights (``SplineNumeric._marginal_ingredients``).
        found._marginal1 = _centred(first, facts.fitted[1 : 1 + width], terms[found.feat1_name])
        found._marginal2 = replace(second, projection=found._in_spreads(second.knots[1:-1]))
        return
    found._marginal1 = _centred(first, facts.averaged[1 : 1 + width], terms[found.feat1_name])
    found._marginal2 = _centred(second, facts.averaged[1 + width :], terms[found.feat2_name])


def _centred(margin: TensorMarginalInfo, average: NDArray, parent: Any) -> TensorMarginalInfo:
    """Re-centre ``margin`` on rows whose raw basis columns have mean ``average``.

    Passes grid points across the range with signed least-squares weights matching ``average``,
    which is all ``tensor_marginal_info`` reads.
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
    return replace(found, basis=np.empty((0, found.K_eff)))


def curve_info_of(
    first: Any, spec: Any, facts: TermFacts, group: GroupSlice, rows: NDArray, weights: NDArray
) -> GroupInfo:
    """Build a spline or level-curve ``GroupInfo`` centred on the rows kept.

    ``rows`` are the squeezed raw columns used to test whether the rows kept identify the curve's
    linear part (for a level's curve, restricted to that level's recovered rows).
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
    """Build ``GroupInfo`` entries and penalties for a ``learned`` ``TensorInteraction``.

    ``split`` indicates whether the first fit emitted a bilinear group for a decomposed tensor.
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
    """Record average partner-slope contributions on each ``SplineNumeric`` term for ``number``.

    ``lines`` maps the first fit's terms linear in ``number`` and ``sums`` holds their weighted
    ``raw_rows.slope_rows`` totals. Levels where ``number`` takes only one value are excluded
    because their per-level slope has no finite estimate.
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
                f"Column {number!r} takes only one value on a level of {[*left_out][0]!r} and on "
                f"a level of {spec.cat_name!r}, whose rows update() cannot leave out together; "
                "call fit_reml() on all the rows to keep instead."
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
