"""A jump or a kink in a spline term's curve: one unpenalised column each, beside the spline.

A partial spline model (Wahba, NASA report 19890004538, section 6). The spline keeps its own
knots, penalty and centring, and the columns are a second block of the same term.
"""

from __future__ import annotations

import copy
import itertools
import math
import numbers
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm._group_matrix._group_matrix_bins import discretize_column
from superglm.features.change_point import ChangePoint
from superglm.features.constraint import (
    _CURVATURE_KINDS,
    ConstraintRules,
    ConstraintSpec,
    _fmt,
    rules_of,
)
from superglm.features.missing import numbers_of
from superglm.types import GroupInfo, LinearConstraintSet

# The spline degree at which the curve has a step, or a corner, at no knot of its own.
_LEAST_DEGREE = {"jump": 1, "kink": 2}


@dataclass(frozen=True)
class Point:
    """A place where a term's curve jumps, or where its slope changes.

    ``at`` is a ``ChangePoint`` while the fit has the place to find, and ``found`` is the
    place as it prints once it has.
    """

    kind: str
    at: Any
    found: str | None = field(default=None, kw_only=True)

    def __str__(self) -> str:
        return f"{self.kind} at {self.found or _fmt(self.at)}"


def found_points(spec: Any) -> tuple[Point, ...]:
    """A term's points whose place its fit has found."""
    at = {} if getattr(spec, "_found", None) is None else spec._found.reports
    places = [(p, at[p.at]) for p in getattr(spec, "_points", ()) if p.at in at]
    return tuple(replace(p, at=r.position, found=_fmt(r.shown(r.position))) for p, r in places)


def points_of(spec: Any) -> tuple[Point, ...]:
    """A term's points that have a place: those typed, then those its fit has found.

    A found break of a ``Piecewise`` is a knot of it, and no longer a point.
    """
    typed = (p for p in getattr(spec, "_points", ()) if not isinstance(p.at, ChangePoint))
    found = () if getattr(spec, "_term_kind", None) == "piecewise" else found_points(spec)
    return (*typed, *found)


def finds_points(spec: Any) -> bool:
    """Whether a term has a jump, kink, break or interaction's end at a place the fit finds."""
    found = any(isinstance(p.at, ChangePoint) for p in getattr(spec, "_points", ()))
    return found or bool(getattr(spec, "_stretches", ()))


def yet_to_find(spec: Any) -> bool:
    """Whether a term's fit has yet to find such a place, which columns of the design move with."""
    return finds_points(spec) and getattr(spec, "_found", None) is None


def note_stretches(specs: Mapping[Any, Any], interactions: Mapping[Any, Any]) -> None:
    """Give each term its stretches in ``interactions`` that end at a change point."""
    for spec in specs.values():
        if getattr(spec, "_stretches", ()):
            spec._stretches = ()
    for name, interaction in interactions.items():
        for parent, ends in zip(interaction.parent_names, getattr(interaction, "_stretch", ())):
            if any(isinstance(end, ChangePoint) for end in ends or ()):
                spec = specs[parent]
                spec._stretches = (*getattr(spec, "_stretches", ()), (name, ends))


def to_find(spec: Any) -> tuple[ChangePoint, ...]:
    """The change points of a term's jumps, kinks and breaks that its fit has yet to find."""
    if getattr(spec, "_found", None) is not None:
        return ()
    return tuple(p.at for p in getattr(spec, "_points", ()) if isinstance(p.at, ChangePoint))


def with_places(spec: Any, positions: Mapping[ChangePoint, Any]) -> Any:
    """A built term with the points of ``positions`` typed, after its own, and no others."""
    if not to_find(spec):
        return spec
    if spec._term_kind == "piecewise":
        return spec._with_breaks(positions)
    spec, typed = copy.copy(spec), points_of(spec)
    found = [replace(p, at=positions[p.at]) for p in spec._points if p.at in positions]
    spec._points = (*typed, *found)
    if found and not (spec._training_basis_mean is None and spec._blank is None):
        values, *counts = spec._support
        block = columns(spec, values)
        means = [np.average(block, axis=0, weights=count)[len(typed) :] for count in counts]
        if spec._training_basis_mean is not None:
            spec._training_basis_mean = np.append(spec._training_basis_mean, means[0])
        if spec._blank is not None:
            spec._blank = replace(spec._blank, row=np.append(spec._blank.row, means[-1]))
    return spec


def support(spec: Any, x: NDArray, weight: NDArray) -> tuple[NDArray, ...]:
    """The values of a spline's column on its rows of positive weight, and how much each counts.

    That is a row as one, or as its weight where the curve is centred on the weights. A
    ``Piecewise`` line stores these at build time. Blank rows are excluded; the final
    element holds each distinct value's weight sum for blank-row averaging.
    """
    if spec._term_kind == "piecewise":
        return spec._support
    from superglm.features._spline_runtime import prepare_eval_points

    values, _ = prepare_eval_points(spec, numbers_of(spec, x))
    weight = np.asarray(weight, dtype=np.float64)
    kept = (weight > 0.0) & ~np.isnan(values)
    values, at = np.unique(values[kept], return_inverse=True)
    mass = np.bincount(at, weights=weight[kept])
    return values, mass if spec._weighted_centre else np.bincount(at), mass


def jump_places(spec: Any) -> NDArray:
    """Where a jump is looked for: at each value of the column but the lowest.

    A column of more than 256 values is cut into as many bins, and has the lowest in each.
    """
    values = spec._support[0]
    _, bins = discretize_column(values)
    return values[np.unique(bins, return_index=True)[1]][1:]


def with_point(spec: Any, kind: str, at: Any, *, column: Hashable, term: str) -> Any:
    """A copy of ``spec`` with one more point; ``term`` is how the term on ``column`` reads."""
    what = f"{term}.{kind}(at={_fmt(at)})"
    if getattr(spec, "_term_kind", None) != "spline":
        raise ValueError(f"{what}: only a spline on a number, as in s({column!r}), takes a {kind}")
    if not isinstance(at, ChangePoint):
        if isinstance(at, bool) or not isinstance(at, numbers.Real) or not math.isfinite(at):
            raise ValueError(f"{what}: at= takes a number, a value of {column!r}")
        at = float(at)
    if spec.period is not None:
        raise ValueError(
            f"{what}: a closed curve with period= must return to its start, and a single {kind} "
            "does not; model the break as a separate term instead."
        )
    same = next((point for point in spec._points if point.at == at), None)
    if same is not None:
        raise ValueError(
            f"{term} has a {same} already, and a term takes one point at a place; drop one"
        )
    if spec.polynomial_ranges:
        raise ValueError(
            f"{what}: a spline with polynomial ranges takes no jump or kink; use a range's "
            'join="kink", or drop the ranges'
        )
    if any(rule.mode == "postfit" for rule in rules_of(spec)):
        raise ValueError(
            f"{what}: Constraint.postfit repairs one smooth curve and cannot take a {kind}; "
            "use Constraint.fit"
        )
    if spec.degree < _LEAST_DEGREE[kind]:
        has = "step" if spec.degree == 0 else "corner"
        raise ValueError(
            f"{what}: a spline of degree {spec.degree} has a {has} at every knot already; use "
            "degree 3, or Piecewise"
        )
    spec = copy.deepcopy(spec)
    spec._points = (*spec._points, Point(kind, at))
    return spec


def _opens_down(spec: Any, point: Point) -> bool:
    """Whether a kink's column lies below it, which leaves a level stretch above it level."""

    def above(rule: ConstraintSpec) -> bool:
        lo, hi = rule.stretch
        if not isinstance(lo, ChangePoint):
            return lo is not None and lo >= point.at
        if isinstance(hi, ChangePoint):
            hi = hi.within and hi.within[1]
        return hi is None or hi > point.at

    return any(above(rule) for rule in rules_of(spec) if rule.kind == "flat")


def columns(spec: Any, x: NDArray) -> NDArray:
    """A spline's points at ``x``, a column each: 1 from a jump up, the distance past a kink.

    A found break's is the hat of its knot. The distance is above the kink, or below it where a
    level stretch lies above. ``x`` outside the fitted range is read as the spline's
    ``extrapolation`` reads it.
    """
    from superglm.features._spline_runtime import prepare_eval_points

    if spec._term_kind == "piecewise":
        return spec._raw_basis_matrix(x)[:, np.isin(spec._knots, [p.at for p in spec._points])]
    x, _ = prepare_eval_points(spec, x)
    return np.column_stack(
        [
            (x >= point.at).astype(np.float64)
            if point.kind == "jump"
            else np.maximum(point.at - x if _opens_down(spec, point) else x - point.at, 0.0)
            for point in points_of(spec)
        ]
    )


def runs_across(rule: ConstraintSpec, point: Point) -> bool:
    """Whether a placed rule's stretch holds ``point`` strictly inside it."""
    return (rule.lo is None or rule.lo < point.at) and (rule.hi is None or point.at < rule.hi)


def refuse_rules(spec: Any, rules: ConstraintRules) -> None:
    """Refuse a placed rule that cannot hold beside the term's points."""
    for point, rule in itertools.product(points_of(spec), rules):
        smooth = rule.kind in _CURVATURE_KINDS or rule.per is not None
        if runs_across(rule, point) and (rule.kind == "flat" or smooth and point.kind == "jump"):
            sides = f"{replace(rule, hi=point.at)._text()} & {replace(rule, lo=point.at)._text()}"
            remedy = "Drop" if point.kind == "kink" else f"Write it on each side, {sides}, or drop"
            raise ValueError(
                f"{rule.describe()} cannot hold across the {point}. {remedy} one of the two"
            )
        above = rule.lo is not None and rule.lo >= point.at
        if rule.kind == "flat" and point.kind == "kink" and above != _opens_down(spec, point):
            raise ValueError(
                f"cannot place the {point} between two level stretches yet; drop one of the three"
            )


def of_term(rows: LinearConstraintSet, name: Hashable, n_found: int = 0) -> LinearConstraintSet:
    """Rows linked to a term's points, with their blocks named as in the design.

    The last ``n_found`` points have a block of their own, beside a design without them.
    """
    linked = []
    for block, part in rows.linked:
        typed, found = np.hsplit(part, [part.shape[1] - n_found])
        linked += [(f"{name}:{block}", typed), (f"{name}:found", found)]
    return replace(rows, linked=tuple((block, part) for block, part in linked if part.shape[1]))


def points_block(spec: Any, x: NDArray, sample_weight: NDArray) -> GroupInfo:
    """The points of a built spline as a block of unpenalised columns, read from its rows ``x``.

    Refused when a point has no row of positive weight on one of its sides.
    """
    values = support(spec, x, sample_weight)[0]
    lo, hi = values[0], values[-1]
    for point in points_of(spec):
        if not (lo < point.at < hi or point.kind == "jump" and point.at == hi):
            raise ValueError(
                f"the {point} has rows on one side of it only; the values run from {_fmt(lo)} to "
                f"{_fmt(hi)}. Move it inside"
            )
    block = columns(spec, x)
    return GroupInfo(columns=block, n_cols=block.shape[1], penalized=False, subgroup_name="points")


def curve_grid(spec: Any, n_points: int) -> NDArray:
    """The grid a spline's curve is reported on: ``n_points`` evenly spaced, plus its points."""
    return with_points_on(np.linspace(spec._lo, spec._hi, n_points), spec)


def with_points_on(grid: NDArray, spec: Any) -> NDArray:
    """``grid`` with the points of a spline on it.

    A jump adds the last value below it and its own value, so the curve has both sides of it.
    """
    points = points_of(spec)
    if not points:
        return grid
    below = [np.nextafter(point.at, -np.inf) for point in points if point.kind == "jump"]
    return np.union1d(grid, [*below, *(point.at for point in points)])


@dataclass(frozen=True)
class TermPoint(Point):
    """A fitted jump or kink of a term, on the scale of the linear predictor.

    ``size`` is how far the curve moves at a jump, or how much its slope changes at a kink.
    ``se`` is the error of the size: None when none was asked for, NaN where the fit leaves
    it open.
    """

    size: float
    se: float | None

    def effect(self, x: NDArray) -> NDArray:
        """The jump, or the bend, by itself at ``x``: 0 below its place."""
        return self.size * (x >= self.at if self.kind == "jump" else np.maximum(x - self.at, 0.0))

    def sentence(self, log_link: bool, parameter: str | None = None) -> str:
        """The size in words, as a summary prints it; ``parameter`` is the one of a SuperLSS."""
        of = "" if parameter is None else f" of the {parameter}"
        at, size = self.found or _fmt(self.at), f"{abs(self.size):.3g}"
        if self.kind == "kink":
            of = f"{'log relativity' if log_link else 'linear predictor'}{of}"
            way = "falls" if self.size < 0 else "rises"
            return f"At {at}, the slope of the {of} {way} by {size} per unit."
        if log_link:
            moved = f"the relativity{of} just above the jump is {np.exp(self.size):.3g} times that"
        else:
            way = "lower" if self.size < 0 else "higher"
            moved = f"the linear predictor{of} just above the jump is {size} {way} than"
        return f"At {at}, {moved} just below it; {at} itself is above."
