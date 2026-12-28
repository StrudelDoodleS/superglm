"""Where a term's change points may be placed, and its rows once they are.

A change point's position is a knot of the term's spline or an end of its
range, or a level of an ordered term; a jump's or a break's is a value of the column. A rule
whose stretch a position leaves empty binds nothing: a turn at an end of the
range is a curve that only rises or only falls. A combination gives every change
point of a term its position.
"""

from __future__ import annotations

import copy
import itertools
import math
import numbers
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Literal, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from superglm.features import _shape_rule_rows, _spline_subclass_ops
from superglm.features.change_point import ChangePoint
from superglm.features.constraint import (
    _CURVATURE_KINDS,
    _DIRECTION_KINDS,
    ConstraintRules,
    ConstraintSpec,
    rules_of,
)
from superglm.features.given_curve import closest_miss
from superglm.features.missing import level_in_cap
from superglm.features.ordered_categorical import _LEVEL_RULE_KINDS, OrderedCategorical
from superglm.features.piecewise import Piecewise
from superglm.features.points import (
    jump_places,
    of_term,
    points_of,
    to_find,
    with_places,
    yet_to_find,
)
from superglm.solvers.change_point_search import MAX_COMBINATIONS
from superglm.types import GroupSlice, LinearConstraintSet

type Ends = tuple[Any, Any]
# A position is a value of the input, or the label of an ordered term's level.
type Positions = Mapping[ChangePoint, Any]
type Nesting = Literal["free", "stronger_above", "stronger_below"]


class PlacedRows(NamedTuple):
    """Constraint rows on raw coefficients at one combination, widened flats, and any base-knot row.

    ``base`` is the base-knot design row from ``Piecewise._rows_with``, or ``None`` for other terms.
    """

    rows: LinearConstraintSet
    widened: list[_spline_subclass_ops.WidenedFlat]
    base: NDArray | None = None


class Combinations(NamedTuple):
    """One term's combinations of positions, and those its rules refuse, each with why."""

    placeable: list[dict[ChangePoint, Any]]
    left_out: list[tuple[dict[ChangePoint, Any], str]]


def _levels(term: OrderedCategorical) -> list:
    """An ordered term's levels on its curve, in level order."""
    return sorted(term._smooth_levels, key=term._level_to_value.__getitem__)


def _takes_an_end(term: OrderedCategorical, level: Any) -> bool:
    try:
        term._stretch_end_value(level)
    except ValueError:
        return False
    return True


def change_points_of(spec: Any) -> tuple[ChangePoint, ...]:
    """The change points a term's rules end at, then its jumps, kinks and interactions to find."""
    ends = (
        end for _, ends in stretches_to_find(spec) for end in ends if isinstance(end, ChangePoint)
    )
    return tuple(dict.fromkeys((*rules_of(spec).change_points, *to_find(spec), *ends)))


def stretches_to_find(spec: Any) -> tuple[tuple[Any, Ends], ...]:
    """The stretches of a term, by interaction, that end where its fit has yet to find."""
    return getattr(spec, "_stretches", ()) if yet_to_find(spec) else ()


def kinds_at(spec: Any, point: ChangePoint | None) -> tuple[str, ...]:
    """What has a place at ``point``: a term's jump or kink, or a stretch of its interactions."""
    ends_at = (name for name, ends in stretches_to_find(spec) if point and point in ends)
    stretches = (f"stretch in {name}" for name in ends_at)
    return (*(p.kind for p in getattr(spec, "_points", ()) if p.at == point), *stretches)


def ended_rules(spec: Any) -> tuple[ConstraintSpec, ...]:
    """A term's rules, and its :func:`interaction_ends`."""
    return (*rules_of(spec), *interaction_ends(spec))


def interaction_ends(spec: Any) -> tuple[ConstraintSpec, ...]:
    """A level stretch where each of a term's interactions with an end to find is 1.0.

    An interaction can do all that it can on a shorter stretch, so the best fit cannot place
    its end, as it cannot place the end of a level stretch.
    """
    ends = [ends for _, ends in stretches_to_find(spec)]
    above = (ConstraintSpec("fit", "flat", lo=hi) for _, hi in ends if isinstance(hi, ChangePoint))
    below = (ConstraintSpec("fit", "flat", hi=lo) for lo, _ in ends if isinstance(lo, ChangePoint))
    return (*above, *below)


def stretch_at(spec: Any, ends: Ends, positions: Positions) -> Ends:
    """A stretch of a built term, its change points at ``positions`` or the widest on offer."""

    def end(x: Any, widest: int) -> Any:
        if not isinstance(x, ChangePoint):
            return x
        if x in positions:
            return positions[x]
        tried = candidates(spec, x)
        if not tried:
            _refuse_few_positions(spec, Combinations([], []), [])
        return tried[widest]

    return end(ends[0], 0), end(ends[1], -1)


def candidates(spec: Any, point: ChangePoint | None = None, *, whole: bool = False) -> tuple:
    """The positions of a built term that ``point`` may take, or a rule's may, lowest first.

    The ends of a spline's range and its interior knots, or the levels of an ordered
    term that a stretch may end at, inside ``within=`` unless ``whole``. A kink and an
    interaction take no end, a jump has ``points.jump_places``, and a ``Piecewise`` break
    ``_break_places``.
    """
    if isinstance(spec, Piecewise):
        if point is None:
            return spec._lo, spec._hi
        return _break_places(spec, whole and point.within is not None)[point]
    within = None if point is None or whole else point.within
    kinds = kinds_at(spec, point)
    if isinstance(spec, OrderedCategorical):
        levels = [level for level in _levels(spec) if _takes_an_end(spec, level)]
        levels = levels[1:-1] if kinds else levels
        if within is None:
            return tuple(levels)
        lo, hi = map(spec._stretch_end_value, within)
        if not lo < hi:
            raise ValueError(
                f"{point!r} needs its first level before its second in level order; swap them"
            )
        return tuple(level for level in levels if lo <= spec._level_to_value[level] <= hi)
    lo, hi = spec._lo, spec._hi
    if spec._support is not None and any(kind.startswith("stretch") for kind in kinds):
        lo, hi = spec._support[0].min(), spec._support[0].max()  # with rows on each side
    inside = spec._knots[(spec._knots > lo) & (spec._knots < hi)]
    if "jump" in kinds and spec._support is not None:  # known once the design is built
        knots = jump_places(spec)
        if point in rules_of(spec).change_points:
            knots = knots[knots < spec._hi]  # where a rule above would hold nowhere
    else:
        knots = np.unique(inside if kinds else [spec._lo, *inside, spec._hi])
    return tuple((knots if within is None else knots[_inside(point, knots)]).tolist())


def _inside(point: ChangePoint, values: NDArray) -> NDArray:
    """Which ``values`` are inside the ``within=`` of ``point``."""
    if point.within is None:
        return np.ones(len(values), dtype=bool)
    lo, hi = point.within
    if not all(isinstance(end, numbers.Real) for end in point.within):
        raise ValueError(f"{point!r} names levels, and the term is a numeric spline; give numbers")
    if not lo < hi:
        raise ValueError(f"{point!r} needs its first end below its second; swap them")
    return (values >= lo) & (values <= hi)


def _break_places(spec: Piecewise, whole: bool) -> dict[ChangePoint, tuple]:
    """Where each break that a built ``Piecewise`` finds is looked for, or ``whole`` could be.

    At the column's values between the typed breaks beside it, inside ``within=``; where those
    have over ``MAX_COMBINATIONS`` in order, at the most weighted quantiles of them that have not.
    """
    values, weight = spec._support
    points, breaks = to_find(spec), cast(list[Any], spec.breaks)
    typed = [math.nan if x in points else x for x in (spec._lo, *breaks, spec._hi)]
    least, most = np.fmax.accumulate(typed), np.fmin.accumulate(typed[::-1])[::-1]
    between = {
        x: (lo < values) & (values < hi) & (whole or _inside(x, values))
        for x, lo, hi in zip(breaks, least[1:], most[1:])
        if x in points
    }

    def thinned(n: int) -> Iterator[NDArray]:
        for rows in map(np.flatnonzero, between.values()):
            if len(rows) > n:
                share, i = np.cumsum(weight[rows]), np.arange(n)
                at = np.searchsorted(share, share[-1] * (i + 1) / (n + 1))
                at = np.maximum.accumulate(at - i) + i  # the next one, where a value has several
                rows = rows[np.minimum(at, len(rows) - n + i)]
            yield rows

    def in_order(n: int) -> float:
        ways, last = np.ones(1), np.array([-1])
        for rows in thinned(n):
            ways, last = np.append(0.0, np.cumsum(ways))[np.searchsorted(last, rows)], rows
        return ways.sum()

    tried = itertools.chain([len(values)], range(MAX_COMBINATIONS, 0, -1))
    n = next(n for n in tried if whole or in_order(n) <= MAX_COMBINATIONS)
    return {x: tuple(values[rows].tolist()) for x, rows in zip(between, thinned(n))}


def _span(spec: Any, rule: ConstraintSpec) -> tuple[float, float]:
    """The part of a built term's range that a placed ``rule`` holds on, on its curve's axis."""
    ordered = isinstance(spec, OrderedCategorical)
    curve, axis = (spec._basis_spline, spec._stretch_end_value) if ordered else (spec, float)
    lo, hi = (None if end is None else axis(end) for end in rule.stretch)
    return (
        curve._lo if lo is None else min(max(lo, curve._lo), curve._hi),
        curve._hi if hi is None else min(max(hi, curve._lo), curve._hi),
    )


def _binding(spec: Any, rules: ConstraintRules) -> ConstraintRules:
    """The placed ``rules`` of a built term whose stretch is not a single point."""
    return ConstraintRules(tuple(rule for rule in rules if len(set(_span(spec, rule))) > 1))


def holds_throughout(spec: Any, point: ChangePoint, positions: Positions) -> list[str]:
    """The kinds of the rules ending at ``point`` that hold on all of a built term's range."""
    ends = ConstraintRules(tuple(r for r in rules_of(spec) if point in r.change_points))
    whole = _span(spec, ConstraintSpec("fit", "flat"))
    return [rule.kind for rule in ends.at(positions) if _span(spec, rule) == whole]


def _on_the_curve(spec: Any, positions: Positions) -> tuple[Any, ConstraintRules]:
    """A term's spline, its points and its rules placed at ``positions`` on that spline's axis."""
    typed, found = rules_of(spec).placed(positions)
    placed = typed & _binding(spec, found)
    if not isinstance(spec, OrderedCategorical):
        return with_places(spec, positions), placed
    shape = placed._split(_LEVEL_RULE_KINDS)[1]
    spec._refuse_stretches_in_levels(shape)
    return spec._basis_spline, shape._resolve(spec._stretch_end_value)


def change_point_rows(spec: Any, positions: Positions) -> PlacedRows:
    """Every row of a built term with its change points at ``positions``, on raw coefficients.

    A rule with no position yet is left out. Raises what a build raises for the
    same rules typed, and warns of nothing.
    """
    curve, placed = _on_the_curve(spec, positions)
    if isinstance(spec, Piecewise):
        rows, base = spec._rows_with(curve)
        return PlacedRows(rows, [], base)
    rows, widened = _spline_subclass_ops.placed_rule_rows(curve, placed)
    if isinstance(spec, OrderedCategorical) and spec._level_rules:
        level = spec._level_rows()
        rows = replace(rows, A=np.vstack([rows.A, level.A]), b=np.concatenate([rows.b, level.b]))
    return PlacedRows(rows, widened)


def keeps_typed_rows(spec: Any, positions: Positions) -> bool:
    """Whether a built term's rows at ``positions`` hold those its typed rules have on their own.

    A shape beside a level stretch, or beside the other kind of shape, can be stated by rows
    that ask for less.
    """
    typed, placed = spec._build_monotone_constraints_raw(), change_point_rows(spec, positions).rows
    rows = set(map(tuple, np.column_stack([placed.A, placed.b]).tolist()))
    return rows.issuperset(map(tuple, np.column_stack([typed.A, typed.b]).tolist()))


def rows_at(
    specs: Mapping[Any, Any],
    groups: Sequence[GroupSlice],
    matrices: Sequence[Any],
    positions: Positions,
) -> dict[int, LinearConstraintSet | None]:
    """The rows of every group whose term has a change point, in solver coordinates.

    Keyed by the group's place in ``groups``; None where no row is left. The
    other groups keep the rows they have. ``groups`` hold a block for the points found.
    """
    placed: dict[int, LinearConstraintSet | None] = {}
    n_found = {g.feature_name: g.size for g in groups if g.subgroup_type == "found"}
    for at, group in enumerate(groups):
        spec = specs.get(group.feature_name)
        if group.monotone_engine != "qp" or not (rules_of(spec).change_points or to_find(spec)):
            continue
        (rows, _, base), name = change_point_rows(spec, positions), group.feature_name
        rows = _shape_rule_rows.with_bends(of_term(rows, name, n_found.get(name, 0)), spec)
        rows = level_in_cap(spec, name, rows, base)
        if positions and getattr(spec, "_unmet", None) and closest_miss(rows.whole, rows.b):
            raise ValueError("no coefficients meet the constraints at this change-point position")
        current = getattr(matrices[at], "R_inv", None)
        if current is not None:
            rows = rows.compose(current)
        placed[at] = rows if rows.n_constraints else None
    return placed


def always_level(spec: Any, point: ChangePoint | None = None) -> ConstraintRules:
    """The level stretches every position gives a term's curve, or those that end at ``point``.

    There are none when one of the positions leaves the level stretch no length, as the end of
    the range does. Otherwise the curve is held level there in the basis, so the smoothing is
    chosen with it, as it is for a typed level stretch. On the axis of the curve.
    """
    known = getattr(spec, "_always_level", None)
    rules = [
        rule
        for rule in rules_of(spec)
        if rule.kind == "flat" and rule.change_points and point in (None, *rule.change_points)
    ]
    if known is not None or not rules:
        return known or ConstraintRules(())
    axis = spec._stretch_end_value if isinstance(spec, OrderedCategorical) else float
    every = candidates(spec)
    first, last = axis(every[0]), axis(every[-1])

    def places(end: Any, missing: float) -> list[float]:
        if isinstance(end, ChangePoint):
            return [axis(position) for position in candidates(spec, end)]
        return [missing if end is None else min(max(axis(end), first), last)]

    held = []
    for rule in rules:
        try:
            starts, stops = places(rule.lo, first), places(rule.hi, last)
        except ValueError:  # a ``within=`` that ``check_combinations`` refuses
            continue
        lo = max((x for x in starts if x <= max(stops, default=first)), default=last)
        hi = min((x for x in stops if x >= min(starts, default=last)), default=first)
        if lo < hi:
            lo, hi = (None if end is None else x for end, x in zip(rule.stretch, (lo, hi)))
            held.append(replace(rule, lo=lo, hi=hi))
    return ConstraintRules(tuple(held))


def without_always_level(spec: Any) -> Any:
    """A copy of a built term whose rows, and not its basis, hold its found level stretches."""
    spline = copy.copy(getattr(spec, "_basis_spline", spec))
    spline._always_level = ConstraintRules(())
    _spline_subclass_ops.prepare_shape_rules(spline)
    if not isinstance(spec, OrderedCategorical):
        return spline
    term = copy.copy(spec)
    term._spline = spline
    return term


def _ends_cross(rules: ConstraintRules, at: Mapping[ChangePoint, float]) -> bool:
    """Whether two change points, at ``at`` on the term's axis, run the wrong way round.

    Either one stretch ends before it starts, or two that may not overlap do so
    between one change point and another. One that ends where it starts binds nothing,
    and one that ends at a change point ``at`` leaves out is not looked at.
    """

    def placed(end: Any, where_open: float) -> tuple[float, bool]:
        """An end's place on the axis, and whether it is a change point."""
        if isinstance(end, ChangePoint):
            return at[end], True
        return (float(end) if isinstance(end, numbers.Real) else where_open), False

    known = [rule for rule in rules if at.keys() >= set(rule.change_points)]
    for kinds in (_DIRECTION_KINDS, _CURVATURE_KINDS, ("flat",)):
        spans = [
            (placed(rule.lo, -math.inf), placed(rule.hi, math.inf))
            for rule in known
            if rule.kind in kinds
        ]
        if any(lo[1] and hi[1] and lo[0] > hi[0] for lo, hi in spans):
            return True
        for a, b in itertools.combinations(spans, 2):
            start, stop = max(a[0], b[0]), min(a[1], b[1])
            if start[1] and stop[1] and start[0] < stop[0]:
                return True
    return False


def _ends_before_it_starts(spec: Any, positions: Positions) -> bool:
    """Whether a stretch of the term's interactions has no room at ``positions``."""
    axis = spec._stretch_end_value if isinstance(spec, OrderedCategorical) else float
    placed = [stretch_at(spec, ends, positions) for _, ends in stretches_to_find(spec)]
    return any(None not in ends and axis(ends[0]) >= axis(ends[1]) for ends in placed)


def searched(terms: Mapping[Any, Any]) -> dict[ChangePoint, tuple]:
    """The positions each change point of the built ``terms`` is tried at, lowest first.

    One on several terms is tried at the positions they all have, as the first has them.
    """
    found: dict[ChangePoint, tuple] = {}
    for spec in terms.values():
        for point in change_points_of(spec):
            own = candidates(spec, point)
            found[point] = _in_common(found[point], own) if point in found else own
    return found


def _in_common(ours: tuple, theirs: tuple) -> tuple:
    """The positions of ``ours`` that are in ``theirs`` too: places to rounding, or levels."""
    if ours and theirs and all(isinstance(x, float) for x in (*ours, *theirs)):
        at = np.array(theirs)
        near = _shape_rule_rows.knot_rounding(at)
        return tuple(x for x in ours if np.min(np.abs(at - x)) <= near)
    both = [x for x in ours if x in theirs]
    return tuple(both) if both == [x for x in theirs if x in ours] else ()


def joined(possible: Iterable[list[dict[ChangePoint, Any]]]) -> list[dict[ChangePoint, Any]]:
    """Every choice of one combination per term that puts a shared change point in one place."""
    whole: list[dict[ChangePoint, Any]] = [{}]
    for placeable in possible:
        whole = [
            {**before, **after}
            for before, after in itertools.product(whole, placeable)
            if all(before.get(point, x) == x for point, x in after.items())
        ]
    return whole


def together(possible: Mapping[Any, list[dict[ChangePoint, Any]]]) -> dict[tuple, list[dict]]:
    """Group terms that share change points and return all valid position choices per group.

    Terms sharing no change point form separate groups whose choices can be combined freely.
    """
    sets: list[tuple[list, set]] = []
    for name, placeable in possible.items():
        own, names = {point for positions in placeable[:1] for point in positions}, [name]
        for others in [x for x in sets if own & x[1]]:
            sets.remove(others)
            names, own = [*others[0], *names], own | others[1]
        sets.append((names, own))
    return {tuple(names): joined(possible[n] for n in names) for names, _ in sets}


def combinations(spec: Any, tried: Mapping[ChangePoint, tuple] | None = None) -> Combinations:
    """Every combination of positions of a built term's change points, lowest first.

    ``tried`` are the positions to try, all of the term's own when left out. Each combination
    is built a change point at a time, and one the term's rules refuse is left out as it
    stands, with the message. One whose only fault is two change points the wrong way round, or one
    at an end of the range, where the rules have no room for it, or two points of a curve in one
    place, is in neither list. Once there are more than ``MAX_COMBINATIONS`` the rest are not built.
    """
    rules = rules_of(spec)
    points = change_points_of(spec)
    every = candidates(spec)
    ordered = isinstance(spec, OrderedCategorical)
    on_axis = rules_of(spec._basis_spline) if ordered else rules
    if tried is None:
        tried = searched({None: spec})
    places = [tried[point] for point in points]
    found = Combinations([], [])
    begun: list[dict[ChangePoint, Any]] = [{}]
    while begun and len(found.placeable) <= MAX_COMBINATIONS:
        positions = begun.pop()
        at = {p: spec._level_to_value[x] if ordered else x for p, x in positions.items()}
        if _ends_cross(on_axis, at) or _ends_before_it_starts(spec, positions):
            continue
        curve = with_places(spec, positions)
        taken = [p.at for p in points_of(curve)]
        if sorted(set(taken)) != (taken if isinstance(spec, Piecewise) else sorted(taken)):
            continue
        try:
            if isinstance(curve, Piecewise):
                curve._settle()
            else:
                _spline_subclass_ops.placed_pieces(*_on_the_curve(spec, positions))
        except ValueError as why:
            if not {every[0], every[-1]}.intersection(positions.values()):
                found.left_out.append((positions, str(why)))
            continue
        if len(positions) == len(points):
            found.placeable.append(positions)
            continue
        point, at_each = points[len(positions)], places[len(positions)]
        begun += [{**positions, point: x} for x in reversed(at_each)]
    return found


def _shown(position: Any) -> str:
    return f"{position:.6g}" if isinstance(position, float) else repr(position)


@contextmanager
def _naming(name: Any) -> Iterator[None]:
    """Name the term ``name`` in what a check of it refuses."""
    try:
        yield
    except ValueError as why:
        raise ValueError(f"feature {name!r}: {why}") from None


def _refuse_low_degree(spec: Any) -> None:
    if isinstance(spec, Piecewise):
        return  # its rules hold on straight lines
    degree = getattr(spec, "_basis_spline", spec).degree
    for rule in rules_of(spec):
        if rule.change_points and rule.kind != "flat":
            _shape_rule_rows.refuse_low_degree(rule.kind, degree, rule.describe())


def _refuse_the_same_rule(spec: Any) -> None:
    """Refuse one rule on both sides of a change point, unless a jump or a kink there is free of it."""
    rules = [rule for rule in rules_of(spec) if rule.change_points]
    points = getattr(spec, "_points", ())
    for below, above in itertools.permutations(rules, 2):
        free = [p.at for p in points if p.kind == "jump" or below.kind in _CURVATURE_KINDS]
        found = isinstance(below.hi, ChangePoint) and below.hi not in free
        if found and below.hi == above.lo and below.kind == above.kind:
            whole = replace(below, hi=above.hi)
            ConstraintRules._validate_one(whole)
            raise ValueError(
                f"{below.describe()} & {above.describe()} is the same rule on both sides of the "
                "change point, so it asks for the same shape wherever the point lands; write "
                f"{whole.describe()} and drop the change point"
            )


def _refuse_different_knots(point: ChangePoint, specs: Mapping[Any, Any], name: Any) -> None:
    """Refuse a ``point`` of two terms with no position in common but the ends of the range."""
    (owner, theirs), spec = next(iter(specs.items())), specs[name]
    own, every = candidates(spec, point), candidates(spec)
    inside = set(own).difference((every[0], every[-1]))
    if inside and inside.isdisjoint(_in_common(own, candidates(theirs, point))):
        same = "levels, in the same order" if isinstance(spec, OrderedCategorical) else "knots"
        raise ValueError(
            f"{point!r} is also on {owner!r}, and the two terms have no position in common inside "
            f"the range; give them the same {same}, or declare a second change_point() for {name!r}"
        )


def _refuse_few_positions(spec: Any, found: Combinations, placeable: list[dict]) -> None:
    """Refuse a change point of a term that has fewer than two positions in ``placeable``."""
    ordered = isinstance(spec, OrderedCategorical)
    for point in change_points_of(spec):
        left = list(dict.fromkeys(positions[point] for positions in placeable))
        if len(left) > 1:
            continue
        where = f"1 position to search ({_shown(left[0])})" if left else "0 positions to search"
        more = ["widen within="] if point.within is not None else []
        more += [] if ordered or isinstance(spec, Piecewise) else ["give the term more knots"]
        typed = "name the level" if ordered else "type the position"
        advice = ", ".join([*more, f"or {typed}"]) if more else typed
        refused = ((p[point], why) for p, why in found.left_out if point in p)
        at, why = next(((x, why) for x, why in refused if x not in left), (None, ""))
        reason = f"; {_shown(at)} could not be placed: {why}" if why else ""
        raise ValueError(f"{point!r} leaves {where}; {advice}{reason}")


def check_combinations(
    specs: Mapping[Any, Any], inputs: Mapping[Any, Hashable] | None = None
) -> None:
    """Refuse change points the built terms ``specs`` leave too few or too many positions for.

    ``inputs`` names the input of every term, where that is not its own name.
    """
    terms = {name: spec for name, spec in specs.items() if change_points_of(spec)}
    owners: dict[ChangePoint, dict[Any, Any]] = {}
    for name, spec in terms.items():
        for point in change_points_of(spec):
            on = owners.setdefault(point, {})
            on[name] = spec
            first = next(iter(on))
            if first != name and (inputs is None or inputs[first] != inputs[name]):
                raise ValueError(
                    f"{point!r} is used on {first!r} and on {name!r}; a change point is "
                    f"one position on one input. Declare a second change_point() for {name!r}"
                )
    for name, spec in terms.items():
        with _naming(name):
            _refuse_low_degree(spec)
            _refuse_the_same_rule(spec)
            for point in change_points_of(spec):
                _refuse_different_knots(point, owners[point], name)
    tried = searched(terms)
    found = {name: combinations(spec, tried) for name, spec in terms.items()}
    for name, term in found.items():
        if len(term.placeable) > MAX_COMBINATIONS:
            _refuse_many([name], f"more than {MAX_COMBINATIONS}")
    for names, choices in together({name: term.placeable for name, term in found.items()}).items():
        for name in names:
            with _naming(name):
                _refuse_few_positions(terms[name], found[name], choices)
        if len(choices) > MAX_COMBINATIONS:
            _refuse_many(names, f"{len(choices):,}")


def _refuse_many(names: Iterable[Any], many: str) -> None:
    *first, last = map(repr, names)
    on = f"{', '.join(first)} and {last}" if first else last
    raise ValueError(
        f"the change points on {on} give {many} combinations of positions, and a fit "
        f"searches at most {MAX_COMBINATIONS}; narrow them with within="
    )


def _sides(
    rules: Iterable[ConstraintSpec], point: ChangePoint
) -> tuple[list[ConstraintSpec], list[ConstraintSpec]]:
    """The rules that start at ``point``, then the rules that end at it."""
    return [r for r in rules if r.lo == point], [r for r in rules if r.hi == point]


def _implies(strong: list[ConstraintSpec], weak: list[ConstraintSpec]) -> bool:
    """Whether the rules ``strong`` hold every rule of ``weak`` on their own stretch."""
    kinds = {rule.kind for rule in strong}
    return bool(kinds) and ("flat" in kinds or kinds.issuperset(rule.kind for rule in weak))


def nesting(rules: Sequence[Iterable[ConstraintSpec]], point: ChangePoint) -> Nesting:
    """Which side of ``point`` holds the stronger rule, on every term that uses it.

    The stronger rules imply the other side's, so the curves a position allows
    are also allowed by every position that gives those rules a shorter stretch.
    A level stretch implies the four shapes, and any rule implies none.
    """
    sides = [_sides(term, point) for term in rules]
    above = all(_implies(above, below) for above, below in sides)
    below = all(_implies(below, above) for above, below in sides)
    if above == below:
        return "free"
    return "stronger_above" if above else "stronger_below"


def _strong_and_weak(
    rules: Iterable[ConstraintSpec], point: ChangePoint, side: Nesting
) -> tuple[list[ConstraintSpec], list[ConstraintSpec]]:
    """The rules on the stronger ``side`` of a nested ``point``, then those on the other.

    The first of them is the stronger rule, which the stretch, its cost and the words are
    read from: a level stretch before any other, then one that runs on to the end of the range.
    """
    above, below = _sides(rules, point)
    strong, weak = (above, below) if side == "stronger_above" else (below, above)
    return sorted(strong, key=lambda rule: (rule.kind != "flat", None not in rule.stretch)), weak


def stretch(spec: Any, point: ChangePoint) -> Callable[[Positions], float]:
    """How long the stronger rule's stretch at a nested ``point`` is, at a term's positions.

    A difference in the term's own units, or on an ordered term the number of
    steps between its levels.
    """
    rules = ended_rules(spec)
    rule = _strong_and_weak(rules, point, nesting([rules], point))[0][0]
    if isinstance(spec, OrderedCategorical):
        values = [spec._level_to_value[level] for level in _levels(spec)]
        lo, hi = 0.0, float(len(values) - 1)

        def place(end: Any) -> float:
            return float(values.index(spec._stretch_end_value(end)))
    else:
        lo, hi = spec._lo, spec._hi

        def place(end: Any) -> float:
            return min(max(float(end), lo), hi)

    def length(positions: Positions) -> float:
        first, last = (positions.get(end, end) for end in rule.stretch)
        return (hi if last is None else place(last)) - (lo if first is None else place(first))

    return length


def where_it_asks_nothing(spec: Any, point: ChangePoint, positions: Positions) -> Any:
    """Where a nested ``point`` leaves its stronger rule no stretch, the others at ``positions``."""
    rules = ended_rules(spec)
    side = nesting([rules], point)
    rule = _strong_and_weak(rules, point, side)[0][0]
    end = rule.hi if side == "stronger_above" else rule.lo
    if end is None:
        return candidates(spec)[-1 if side == "stronger_above" else 0]
    return positions.get(end, end)


__all__ = [
    "Combinations",
    "PlacedRows",
    "always_level",
    "candidates",
    "change_point_rows",
    "change_points_of",
    "check_combinations",
    "combinations",
    "ended_rules",
    "holds_throughout",
    "keeps_typed_rows",
    "kinds_at",
    "nesting",
    "rows_at",
    "stretch",
    "stretch_at",
    "stretches_to_find",
    "together",
    "where_it_asks_nothing",
    "without_always_level",
]
