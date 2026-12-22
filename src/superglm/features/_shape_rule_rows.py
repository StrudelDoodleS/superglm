"""Rows for shape rules confined to a stretch [a, b] of a B-spline curve.

A rule on [a, b] is stated on the coefficients of ``f^(order)`` after ``a`` and
``b`` are inserted into the derivative spline's knot vector to full
multiplicity (knot insertion; Lyche & Mørken, *Spline Methods*, ch. 4). The
refined space contains ``f^(order)`` exactly and splits at ``a`` and ``b``, so
its coefficients on [a, b] bound ``f^(order)`` there (partition of unity) and
constrain nothing outside the stretch. Their first and last coefficients are
the values of ``f^(order)`` at ``a`` and ``b``.

Inequality rows follow the full-range builders in ``_spline_constraints``:
``A @ c >= 0`` means the rule holds, decreasing and concave rows are negated,
and each row is scaled by its largest entry. A rule on the whole range uses
those builders' rows, which exist at every degree.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import replace
from typing import Any, cast

import numpy as np
import scipy.linalg
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from scipy.interpolate import BSpline

from superglm._roundoff import UNIT_ROUNDOFF, gamma
from superglm._warn import warn_feature
from superglm.features._spline_constraints import (
    build_curvature_difference_constraints,
    build_monotone_difference_constraints,
)
from superglm.features._spline_penalties import _polynomial_coefficients
from superglm.features._spline_ranges import derivative_design
from superglm.features.constraint import ConstraintRules, ConstraintSpec, names_level
from superglm.features.given_curve import GivenCurve
from superglm.types import LinearConstraintSet

ShapePiece = tuple[str, float, float]
# Where a slope limit applies, and the least and the most the log curve's slope may be there.
SlopeLimit = tuple[float, float, float, float]

_SIGN = {"increasing": 1.0, "decreasing": -1.0, "convex": 1.0, "concave": -1.0}
_DIRECTION = ("increasing", "decreasing")
_CURVATURE = ("convex", "concave")
# A cap's rows read a curve on at least this many knot intervals across its range.
_CAP_INTERVALS = 32


def derivative_value_row(knots: NDArray, degree: int, x: float, order: int) -> NDArray:
    """The row ``r`` with ``r @ c = f^(order)(x)``."""
    return derivative_design(knots, degree, np.array([float(x)]), order)[0]


def full_range_rows(
    knots: NDArray,
    degree: int,
    kind: str,
    *,
    domain: tuple[float, float],
    natural_ends: bool,
) -> NDArray:
    """The rows ``A @ c >= 0`` a direction or curvature rule on the whole range builds.

    Direction rules use the coefficient differences, curvature rules the
    knot-scaled curvature rows bounded at ``domain``. With ``natural_ends``
    the first and last curvature rows are dropped: the natural boundary
    conditions already hold ``f''`` at zero there as equalities, and their
    round-off projections would read as active inequalities in the QP.
    """
    if kind in _DIRECTION:
        return build_monotone_difference_constraints(len(knots) - degree - 1, kind).A
    rows = build_curvature_difference_constraints(knots, degree, kind, domain=domain).A
    return rows[1:-1] if natural_ends else rows


def clamped_coefficients(
    curve: Callable[[NDArray], NDArray], knots: NDArray, degree: int, parts: int = 1
) -> tuple[NDArray, NDArray]:
    """Rows ``R`` with ``R @ c`` a curve's B-spline coefficients on ``[knots[0], knots[-1]]``.

    ``curve(x) @ c`` is the curve at the points ``x``, a spline of ``degree`` on
    ``knots``, which run from one end of the stretch to the other. The
    coefficients are those on that stretch alone: both ends are repeated to full
    multiplicity, and each interval is cut into ``parts`` equal parts, which
    brings the coefficients closer to the curve. Also returns that knot vector.
    """
    knots = np.asarray(knots, dtype=np.float64)
    whole = np.unique(knots)
    cuts = whole[:-1, None] + np.diff(whole)[:, None] * np.arange(1, parts) / parts
    inner = np.sort(np.concatenate([knots, cuts.ravel()]))
    t = np.concatenate([np.full(degree, knots[0]), inner, np.full(degree, knots[-1])])
    greville = sliding_window_view(t[1:-1], degree).mean(axis=1).clip(knots[0], knots[-1])
    return np.linalg.solve(BSpline.design_matrix(greville, t, degree).toarray(), curve(greville)), t


def knot_rounding(knots: NDArray) -> float:
    """How far apart two places on ``knots`` can be by rounding alone: 16 unit roundoffs."""
    return 16.0 * UNIT_ROUNDOFF * float(np.max(np.abs(knots)))


def _refined(
    knots: NDArray, degree: int, order: int, lo: float, hi: float, parts: int = 1
) -> tuple[NDArray, NDArray]:
    """The rows of :func:`refined_derivative_rows` and their clamped knot vector."""
    p = degree - order
    if p < 1:
        raise ValueError(
            f"a shape rule on a stretch needs a spline of degree {order + 1} or more, got "
            f"degree {degree}; raise the degree (degree=3 is a cubic)"
        )
    knots = np.asarray(knots, dtype=np.float64)
    t_r = knots[order : len(knots) - order]
    # A knot at an end but for rounding is that end: no point lies between the two.
    beside = knot_rounding(knots)
    stretch = np.concatenate([[lo], t_r[(t_r > lo + beside) & (t_r < hi - beside)], [hi]])
    return clamped_coefficients(
        lambda x: derivative_design(knots, degree, x, order), stretch, p, parts
    )


def refined_derivative_rows(
    knots: NDArray, degree: int, order: int, lo: float, hi: float
) -> NDArray:
    """Rows ``R`` with ``R @ c`` the coefficients of ``f^(order)`` on [lo, hi].

    The coefficients are those of the degree ``p = degree - order`` spline on
    the derivative knots ``knots[order:-order]`` refined by ``lo`` and ``hi``
    at multiplicity ``p + 1``, keeping the basis functions supported in
    [lo, hi]. Full multiplicity makes the refined space a direct sum of the
    pieces left of, inside and right of the stretch, so the kept coefficients
    are found by collocating on [lo, hi] alone, at the Greville abscissae of
    its clamped knot vector (Schoenberg–Whitney holds there; de Boor, *A
    Practical Guide to Splines*, ch. XIII). Collocating the whole refined space
    at once would repeat the abscissa at each split point and is singular.
    ``f^(order)`` must be continuous at ``hi``, which holds when the knot
    multiplicity there is at most ``p``, as for every simple interior knot.
    """
    return _refined(knots, degree, order, lo, hi)[0]


def _outside(a: float, b: float, holes: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """[a, b] less the union of ``holes``, as non-empty intervals."""
    parts = []
    for s, e in sorted(holes):
        if s > a:
            parts.append((a, min(s, b)))
        a = max(a, e)
    parts.append((a, b))
    return [(s, e) for s, e in parts if s < e]


def _placed(
    rule: ConstraintSpec,
    lo: float,
    hi: float,
    *,
    feature: str | None,
    warning_feature: str | None,
    stacklevel: int,
    warn: bool = True,
) -> tuple[float, float]:
    """The stretch of ``rule`` inside [lo, hi], as :func:`shape_pieces` places it."""
    where = "" if feature is None else f"feature {feature!r}: "
    if any(map(names_level, rule.stretch)):
        raise ValueError(
            f"{where}{rule.describe()} ends at a band label, which only an ordered categorical "
            "feature can place; give the stretch in the feature's own values"
        )
    a = lo if rule.lo is None else float(cast(float, rule.lo))
    b = hi if rule.hi is None else float(cast(float, rule.hi))
    if not (a < hi and b > lo):
        raise ValueError(
            f"{where}{rule.describe()} lies outside the feature's range [{lo:g}, {hi:g}]; "
            "move the stretch inside the range or drop the rule"
        )
    if a < lo or b > hi:
        a, b = max(a, lo), min(b, hi)
        if warn:
            warn_feature(
                f"{where}{rule.describe()} reaches past the feature's range [{lo:g}, {hi:g}]; "
                f"the rule applies on [{a:g}, {b:g}]",
                warning_feature,
                stacklevel=stacklevel + 1,
            )
    return a, b


def shape_pieces(
    rules: ConstraintRules | ConstraintSpec,
    lo: float,
    hi: float,
    *,
    feature: str | None = None,
    warning_feature: str | None = None,
    stacklevel: int = 1,
    warn: bool = True,
) -> list[ShapePiece]:
    """The direction, curvature and flat rules as numeric pieces on [lo, hi].

    Open ends become ``lo`` or ``hi``. A reversed stretch, or two that overlap
    within a rule group, is refused (``ConstraintRules.validate_stretches``). A
    stretch reaching past the range is clipped with a warning; one with no
    overlap is refused. Direction and
    curvature pieces are split around flat pieces, where a flat curve already
    satisfies them. Caps and step limits are not pieces and are skipped.
    ``feature`` names the feature in messages; ``stacklevel`` counts frames
    above this function for the clipping warning, 1 being its caller, which
    ``warn=False`` leaves out.
    """
    if isinstance(rules, ConstraintSpec):
        rules = ConstraintRules((rules,))
    rules.validate_stretches()
    pieces = []
    for rule in rules:
        if rule.kind not in _DIRECTION + _CURVATURE + ("flat",):
            continue
        a, b = _placed(
            rule,
            lo,
            hi,
            feature=feature,
            warning_feature=warning_feature,
            stacklevel=stacklevel + 1,
            warn=warn,
        )
        pieces.append((rule.kind, a, b))
    flats = [(a, b) for kind, a, b in pieces if kind == "flat"]
    split = [
        (kind, s, e) for kind, a, b in pieces if kind != "flat" for s, e in _outside(a, b, flats)
    ]
    return split + [("flat", a, b) for a, b in flats]


def slope_limits(
    rules: Iterable[ConstraintSpec],
    lo: float,
    hi: float,
    *,
    warning_feature: str | None = None,
    stacklevel: int = 1,
) -> list[SlopeLimit]:
    """The step limits given a distance (``per=``), placed as :func:`shape_pieces` places rules."""
    return [
        (
            *_placed(
                rule,
                lo,
                hi,
                feature=None,
                warning_feature=warning_feature,
                stacklevel=stacklevel + 1,
            ),
            *rule._slope,
        )
        for rule in rules
        if rule.per is not None
    ]


def _zero_regions(knots: NDArray, flats: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Where flat stretches hold ``f'`` at zero: the knot spans they meet, merged.

    Regions that touch or overlap are merged, since ``f'`` is zero on their
    union.
    """
    spans = sorted((knots[knots <= a].max(), knots[knots >= b].min()) for a, b in flats)
    merged: list[tuple[float, float]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def flat_zero_regions(knots: NDArray, pieces: list[ShapePiece]) -> list[tuple[float, float]]:
    """Where the flat pieces hold the curve constant: every whole knot span they touch, merged."""
    flats = [(a, b) for kind, a, b in pieces if kind == "flat"]
    return _zero_regions(np.asarray(knots, dtype=np.float64), flats)


def held_flat_regions(
    knots: NDArray, degree: int, pieces: list[ShapePiece], *, natural_ends: bool
) -> list[tuple[float, float]]:
    """Where the flat pieces hold the curve constant: the knot spans whose slope is held at zero.

    ``f'`` vanishes on a knot span exactly when every first-derivative
    coefficient active there is zero. The flat rows hold every coefficient whose
    support meets a zero region (:func:`flat_zero_regions`). A natural end holds
    ``f''`` at zero, a multiple of the difference of the two end coefficients, so
    holding either holds both. The curve is therefore also constant on the
    boundary span beside a zero region that starts at a natural spline's first
    interior knot, and on a gap between two zero regions fewer than ``degree``
    knot spans wide, since every coefficient active in such a gap meets one of
    them.
    """
    knots = np.asarray(knots, dtype=np.float64)
    zero = flat_zero_regions(knots, pieces)
    if not zero:
        return []
    n_basis = len(knots) - degree - 1
    lo, hi = knots[1:n_basis], knots[degree + 1 : degree + n_basis]
    held = _held_at_zero(lo, hi, zero)
    if natural_ends:
        held[:2] = held[:2].any()
        held[-2:] = held[-2:].any()
    edges = np.unique(knots[degree : n_basis + 1])
    regions: list[tuple[float, float]] = []
    for s, e in zip(edges[:-1], edges[1:], strict=True):
        if not held[(lo < e) & (hi > s)].all():
            continue
        if regions and regions[-1][1] == s:
            regions[-1] = (regions[-1][0], e)
        else:
            regions.append((s, e))
    return regions


def flat_covers_curve(
    knots: NDArray, degree: int, pieces: list[ShapePiece], *, natural_ends: bool
) -> bool:
    """Whether the flat pieces hold every first-derivative coefficient at zero.

    The curve is then constant on the whole base interval, and its one free
    column is confounded with the intercept.
    """
    knots = np.asarray(knots, dtype=np.float64)
    n_basis = len(knots) - degree - 1
    regions = held_flat_regions(knots, degree, pieces, natural_ends=natural_ends)
    return regions == [(knots[degree], knots[n_basis])]


def _held_at_zero(lo: NDArray, hi: NDArray, zero: list[tuple[float, float]]) -> NDArray:
    """Which supports [lo, hi] overlap a stretch where ``f'`` is held at zero."""
    held = np.zeros(np.shape(lo), dtype=bool)
    for s, e in zero:
        held |= (lo < e) & (hi > s)
    return held


def _slope_operator(knots: NDArray, degree: int) -> NDArray:
    """Rows ``D`` with ``D @ c`` the curve's own first-derivative coefficients.

    ``d_j = degree (c[j+1] - c[j]) / (t[j+degree+1] - t[j+1])``.
    """
    n_basis = len(knots) - degree - 1
    spans = knots[degree + 1 : degree + n_basis] - knots[1:n_basis]
    return degree * np.diff(np.eye(n_basis), axis=0) / spans[:, None]


def _flat_rows(
    knots: NDArray,
    degree: int,
    zero: list[tuple[float, float]],
    natural_ends: bool,
    absorbed: list[tuple[float, float]],
) -> NDArray:
    """Rows holding ``f' = 0`` on the zero regions, less any a natural end or ``absorbed`` implies.

    Each region is a union of whole knot spans, and B-splines are linearly
    independent on every span, so ``f' = 0`` there exactly when every
    first-derivative coefficient (:func:`_slope_operator`) whose support meets
    a region is zero. Those rows are a subset of a full-row-rank difference
    operator, so they are independent however the regions sit. A natural
    spline's ``f''`` at an end of its clamped base interval is a combination of
    the two derivative coefficients there, so a region reaching that end drops
    the second. ``absorbed`` are the zero regions the basis holds already.
    """
    n_basis = len(knots) - degree - 1
    if not zero:
        return np.zeros((0, n_basis))
    held = _held_at_zero(knots[1:n_basis], knots[degree + 1 : degree + n_basis], zero)
    known = _held_at_zero(knots[1:n_basis], knots[degree + 1 : degree + n_basis], absorbed)
    if natural_ends:
        held[1] &= not any(s == knots[degree] for s, _ in zero)
        held[-2] &= not any(e == knots[n_basis] for _, e in zero)
        known[:2] = known[:2].any()
        known[-2:] = known[-2:].any()
    return _slope_operator(knots, degree)[held & ~known]


def refuse_low_degree(kind: str, degree: int, rule: str) -> None:
    """Refuse a direction or curvature rule on a stretch that a spline's degree cannot state."""
    order = 1 if kind in _DIRECTION else 2
    if degree - order < 1:
        raise ValueError(
            f"{rule} needs a spline of degree {order + 1} or more, and this term has degree "
            f"{degree}; raise the degree (degree=3 is a cubic) or give the rule on the whole range"
        )


def shape_rows(
    knots: NDArray,
    degree: int,
    pieces: list[ShapePiece],
    *,
    domain: tuple[float, float],
    natural_ends: bool,
    absorbed: Sequence[ShapePiece] = (),
    whole: Collection[str] = _SIGN.keys(),
) -> tuple[LinearConstraintSet, NDArray]:
    """Inequality rows ``A @ c >= 0`` and flat equality rows ``E @ c = 0``.

    ``E`` leaves out what the flat pieces ``absorbed``, which the basis holds, hold already.

    A piece on the whole of ``domain`` (the feature's range), of a kind in ``whole``,
    takes the rows :func:`full_range_rows` builds. A piece on a stretch takes the refined
    rows, which need ``degree - order >= 1``: a direction stretch needs
    degree 2 or more, a curvature stretch degree 3 or more.

    A direction piece with a curvature piece on the same stretch keeps one
    end-slope row: with ``f'`` monotone on [a, b], its sign there is its sign
    at one end (increasing & concave: ``f'(b) >= 0``; increasing & convex:
    ``f'(a) >= 0``; decreasing & convex: ``f'(b) <= 0``; decreasing & concave:
    ``f'(a) <= 0``).

    A polynomial that is constant on part of a knot span is constant on all
    of it, so a flat stretch holds ``f'`` and ``f''`` at zero on every knot
    span it meets. The flat rows ``E`` state ``f' = 0`` on those spans through
    the spline's own derivative coefficients, which keeps them independent.

    Inequality rows the equalities already hold at zero are dropped, since
    they compose to round-off and degrade the QP's active set: every refined
    coefficient whose basis function is active on a zero region, and, at a
    piece end inside a closed zero region, the first ``p`` coefficients, which
    are fixed by ``f^(order)`` and its ``p - 1`` derivatives there (continuous
    at a simple knot, so zero). With ``natural_ends``, ``f''`` is held at zero
    at the ends of the knot vector's base interval, where a natural spline
    (clamped at its range) puts its boundary conditions: a curvature piece
    drops its coefficient there, and a zero region reaching that end drops the
    flat row the boundary row implies. The rows above are dropped wherever the
    curve is held constant (:func:`held_flat_regions`): on the zero regions, on
    the boundary span a natural end holds flat beside one, and on a gap under
    ``degree`` knot spans between two.
    """
    knots = np.asarray(knots, dtype=np.float64)
    n_basis = len(knots) - degree - 1
    flats = [(a, b) for kind, a, b in pieces if kind == "flat"]
    zero = _zero_regions(knots, flats)
    held_zero = held_flat_regions(knots, degree, pieces, natural_ends=natural_ends)
    ends = (knots[degree], knots[n_basis])
    curvature = {(a, b): kind for kind, a, b in pieces if kind in _CURVATURE}

    blocks = [np.zeros((0, n_basis))]
    for kind, a, b in pieces:
        if kind == "flat":
            continue
        sign = _SIGN[kind]
        if kind in _DIRECTION and (a, b) in curvature:
            end = b if sign * _SIGN[curvature[(a, b)]] < 0 else a
            if not any(s <= end <= e for s, e in held_zero):
                blocks.append(sign * derivative_value_row(knots, degree, end, 1)[None, :])
            continue
        if (a, b) == tuple(domain) and kind in whole:
            rows = full_range_rows(knots, degree, kind, domain=domain, natural_ends=natural_ends)
            blocks.append(rows)
            continue
        refuse_low_degree(kind, degree, f"{kind} on the stretch [{a:g}, {b:g}]")
        order = 1 if kind in _DIRECTION else 2
        rows, t_ref = _refined(knots, degree, order, a, b)
        m, p = rows.shape[0], degree - order
        keep = ~_held_at_zero(t_ref[:m], t_ref[p + 1 :], held_zero)
        if any(s <= a <= e for s, e in held_zero):
            keep[:p] = False
        if any(s <= b <= e for s, e in held_zero):
            keep[m - p :] = False
        if order == 2 and natural_ends:
            keep[0] &= a != ends[0]
            keep[-1] &= b != ends[1]
        blocks.append(sign * rows[keep])
    A = np.vstack(blocks)
    A = A / np.max(np.abs(A), axis=1, keepdims=True) if A.shape[0] else A
    E = _flat_rows(knots, degree, zero, natural_ends, flat_zero_regions(knots, list(absorbed)))
    return LinearConstraintSet(A=A, b=np.zeros(A.shape[0])), E


def inside_coefficients(
    knots: NDArray, degree: int, lo: float, hi: float, *, intervals: int = 1
) -> tuple[NDArray, NDArray]:
    """Rows ``R`` with ``R @ c`` the curve's coefficients on knots inside [lo, hi], and the knots.

    B-splines are a non-negative partition of unity, so the curve there lies
    between its coefficients. The knots stop at ``lo`` and ``hi``, so that none
    stands for the curve outside, and every interval is cut into equal parts
    until there are ``intervals`` of them: the gap between a coefficient and the
    curve shrinks as O(h^2 |f''|) in their width h (Lyche & Mørken, *Spline
    Methods*, Lemma 9.17, Thm 9.18).
    """
    if degree == 0 or lo == hi:  # a step curve takes only its coefficients' values; no range
        return np.eye(len(knots) - degree - 1), knots
    inside = np.count_nonzero((knots > lo) & (knots < hi))
    return _refined(knots, degree, 0, lo, hi, math.ceil(intervals / (inside + 1)))


def rows_beside(
    basis: Callable[[NDArray], NDArray],
    knots: NDArray,
    degree: int,
    lo: float,
    hi: float,
    curve: GivenCurve,
    intervals: int = _CAP_INTERVALS,
) -> tuple[NDArray, NDArray]:
    """Rows ``R`` and numbers ``g``: on [lo, hi] the spline less ``curve`` is inside ``R @ c - g``.

    ``basis(x) @ c`` is the spline. Between neighbouring cuts of the two, each is a polynomial,
    and so is their difference, which lies between its Bernstein coefficients there. The cuts
    are refined as :func:`inside_coefficients` refines knots. A curve that steps is read at
    ``lo`` and ``hi`` as well, where its value can be that of a band that ends there. Several
    curves at once have a column of ``g`` each.
    """
    if degree == 0:
        raise ValueError("a cap against a given curve needs a spline of degree 1 or more")
    beside = knot_rounding(knots)
    cuts = np.unique(np.concatenate([knots, curve.cuts]))
    cuts = cuts[(cuts > lo + beside) & (cuts < hi - beside)]
    ends = np.concatenate([[lo], cuts[np.diff(cuts, prepend=-np.inf) > beside], [hi]])
    widths = np.diff(ends)[:, None]
    parts = math.ceil(intervals / len(widths))
    edges = np.append(ends[:-1, None] + widths * np.arange(parts) / parts, hi)

    def read(x: NDArray) -> NDArray:
        return np.column_stack([basis(x), curve(x)])

    q = max(degree, curve.degree)
    u = (np.arange(q + 1) + 0.5) / (q + 1)
    bernstein = BSpline.design_matrix(u, np.repeat([0.0, 1.0], q + 1), q).toarray()
    inside = read((edges[:-1, None] + np.diff(edges)[:, None] * u).ravel())
    rows = np.linalg.solve(bernstein, inside.reshape(-1, q + 1, inside.shape[1]))
    if not curve.steps:  # a piece starts where the one before it ended
        rows = np.vstack([rows[0, :1], *rows[:, 1:]])
    else:
        rows = np.vstack([*rows, read(np.array([lo, hi]))])
    own = rows.shape[1] - math.prod(curve.pieces.shape[2:])
    return rows[:, :own], rows[:, own:]


def slope_rows(
    knots: NDArray,
    degree: int,
    limits: Sequence[SlopeLimit],
    *,
    held_zero: list[tuple[float, float]],
) -> LinearConstraintSet:
    """Rows ``A @ c >= b`` holding the curve's slope inside each of ``limits``.

    The slope on [lo, hi] is a weighted average of its coefficients there
    (:func:`refined_derivative_rows`), so bounds on those bound it at every
    point, exactly up to degree 2 and on the safe side above. On degree 1 the
    slope is constant on each knot span, and the rows are its value on every
    span that meets [lo, hi]. A coefficient the curve's flat regions
    ``held_zero`` hold at zero takes no row. Each row is scaled by its largest
    entry, with its bound.
    """
    knots = np.asarray(knots, dtype=np.float64)
    n_basis = len(knots) - degree - 1
    blocks, bounds = [np.zeros((0, n_basis))], [np.zeros(0)]
    for lo, hi, least, most in limits:
        if degree == 1:
            rows = _slope_operator(knots, 1)
            starts, stops = knots[1:n_basis], knots[2 : n_basis + 1]
            keep = (starts < hi) & (stops > lo) & ~_held_at_zero(starts, stops, held_zero)
        else:
            rows, t_ref = _refined(knots, degree, 1, lo, hi)
            keep = ~_held_at_zero(t_ref[: len(rows)], t_ref[degree:], held_zero)
        rows = rows[keep]
        scale = np.max(np.abs(rows), axis=1)
        scaled = rows / scale[:, None]
        blocks += [scaled, -scaled]
        bounds += [least / scale, -most / scale]
    return LinearConstraintSet(A=np.vstack(blocks), b=np.concatenate(bounds))


def rule_rows(
    knots: NDArray,
    degree: int,
    pieces: list[ShapePiece],
    limits: Sequence[SlopeLimit],
    *,
    domain: tuple[float, float],
    natural_ends: bool,
) -> LinearConstraintSet:
    """The inequality rows of ``pieces`` (:func:`shape_rows`), then of ``limits``."""
    shape, _ = shape_rows(knots, degree, pieces, domain=domain, natural_ends=natural_ends)
    if not limits:
        return shape
    held = held_flat_regions(knots, degree, pieces, natural_ends=natural_ends)
    slope = slope_rows(knots, degree, limits, held_zero=held)
    return LinearConstraintSet(
        A=np.vstack([shape.A, slope.A]), b=np.concatenate([shape.b, slope.b])
    )


def reads_only_bends(A: NDArray, knots: NDArray, degree: int) -> NDArray[np.bool_]:
    """Which rows of ``A``, on raw coefficients, are zero on every straight line.

    A line's coefficients are its values at the knot averages (Marsden's identity), so a
    curvature row cancels on them to the rounding of its own terms, whatever the knots
    (Higham 2002, sec. 3.1). A direction row reads the distance between two knots there,
    which is over that rounding unless the knots are as close as it.
    """
    lines = _polynomial_coefficients(knots, degree, 2)
    rounding = gamma(64 * A.shape[1]) * (np.abs(A) @ np.abs(lines))
    return np.all(np.abs(A @ lines) <= rounding, axis=1)


def with_bends(rows: LinearConstraintSet, spec: Any) -> LinearConstraintSet:
    """``rows`` on a built term's raw coefficients, saying which only a bend moves, on a spline."""
    from superglm.features.spline import _SplineBase

    curve = getattr(spec, "_basis_spline", spec)
    if not isinstance(curve, _SplineBase) or curve.degree < 1:
        return rows
    return replace(rows, bends=reads_only_bends(rows.A, curve._knots, curve.degree))


def scaled_rows(A: NDArray, b: NDArray, log: bool = False) -> LinearConstraintSet:
    """The rows ``A @ c >= b`` without those that bound nothing.

    Each is scaled by its largest entry, or with ``log`` left on the log scale, on which a
    refusal says by how much they miss (``given_curve.refuse_unmeetable``).
    """
    scale = np.max(np.abs(A), axis=1)
    keep = (scale > 0.0) & (b > -np.inf)
    if log:
        # A reference can require two levels held at the same value to differ.
        # Such a row says 0 >= b with b positive. It determines the closest miss.
        keep |= b > 0.0
        scale = np.ones_like(scale)
    return LinearConstraintSet(A=A[keep] / scale[keep, None], b=b[keep] / scale[keep])


def spline_cap_rows(
    knots: NDArray,
    degree: int,
    mean_row: NDArray,
    log_bounds: NDArray,
    *,
    domain: tuple[float, float],
    monotone: bool,
    against: tuple[GivenCurve, float] | None = None,
    lines: NDArray | None = None,
) -> LinearConstraintSet:
    """Rows ``A @ c >= b`` holding the printed curve ``(B(x) - m) @ c`` in ``[log lo, log hi]``.

    ``m`` (``mean_row``) is the training basis mean whose product with ``c`` is
    the shift the printed curve is centred by. A curve ``monotone`` on the whole
    of ``domain`` has its extremes at the two ends, and the rows bound it there,
    which is exact. Otherwise they bound every coefficient of
    :func:`inside_coefficients`, ``log lo <= (r_j - m) @ c <= log hi``, which is
    sufficient. Both are invariant to adding a constant to ``c``, since ``m`` and
    every ``r_j`` sum to one. Each row is scaled by its largest entry; a zero row
    bounds nothing and is dropped, as is an open side's. ``lines`` are the coefficients of more
    columns on this basis, which go after its own in ``A`` and in ``m``.

    ``against`` is a curve and its mean over the training rows, and the printed curve is
    then held around that curve, centred (:func:`rows_beside`), on the log scale.
    """
    knots = np.asarray(knots, dtype=np.float64)
    given = 0.0
    if against is not None:
        curve, average = against
        values, given = rows_beside(
            lambda x: derivative_design(knots, degree, x, 0), knots, degree, *domain, curve
        )
        given = given[:, 0] - average
    elif monotone:
        values = derivative_design(knots, degree, np.asarray(domain, dtype=np.float64), 0)
    else:
        values, _ = inside_coefficients(knots, degree, *domain, intervals=_CAP_INTERVALS)
    if lines is not None:
        values = np.column_stack([values, values @ lines])
    shifted = values - np.asarray(mean_row, dtype=np.float64)[None, :]
    A = np.vstack([shifted, -shifted])
    log_lo, log_hi = log_bounds
    n = len(shifted)
    b = np.concatenate([np.full(n, log_lo) + given, np.full(n, -log_hi) - given])
    return scaled_rows(A, b, log=against is not None)


__all__ = [
    "ShapePiece",
    "SlopeLimit",
    "clamped_coefficients",
    "derivative_value_row",
    "flat_covers_curve",
    "flat_zero_regions",
    "full_range_rows",
    "held_flat_regions",
    "inside_coefficients",
    "refuse_low_degree",
    "refined_derivative_rows",
    "reads_only_bends",
    "rows_beside",
    "rule_rows",
    "shape_pieces",
    "shape_rows",
    "slope_limits",
    "slope_rows",
    "spline_cap_rows",
    "with_bends",
]
