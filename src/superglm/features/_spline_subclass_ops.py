"""Subclass-specific spline helper operations."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import pairwise
from typing import Any, NamedTuple, cast

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from scipy.optimize import linprog

from superglm._warn import warn_feature
from superglm.features import _shape_rule_rows
from superglm.features._spline_ranges import constraint_null_space
from superglm.features.constraint import (
    _CURVATURE_KINDS,
    _DIRECTION_KINDS,
    CONSTRAINT_KINDS,
    ConstraintRules,
    rules_of,
)
from superglm.features.points import columns, points_of, refuse_rules, runs_across
from superglm.types import LinearConstraintSet


def assemble_open_knot_vector(spec: Any, interior: NDArray) -> None:
    """Build the padded open knot vector used by unconstrained B-splines."""
    x_range = spec._hi - spec._lo
    lo_effective = spec._lo - 0.001 * x_range
    hi_effective = spec._hi + 0.001 * x_range

    inner = np.concatenate([[lo_effective], interior, [hi_effective]])
    dx_lo = inner[1] - inner[0]
    dx_hi = inner[-1] - inner[-2]

    lower = lo_effective - dx_lo * np.arange(spec.degree, 0, -1)
    upper = hi_effective + dx_hi * np.arange(1, spec.degree + 1)

    spec._knots = np.concatenate([lower, inner, upper])
    spec._n_basis = len(spec._knots) - spec.degree - 1


def assemble_clamped_knot_vector(spec: Any, interior: NDArray) -> None:
    """Build the exact-boundary clamped knot vector used by cubic regression splines."""
    spec._knots = np.concatenate(
        [
            np.repeat(spec._lo, spec.degree + 1),
            interior,
            np.repeat(spec._hi, spec.degree + 1),
        ]
    )
    spec._n_basis = len(spec._knots) - spec.degree - 1


def has_natural_ends(spec: Any) -> bool:
    """Whether the spec's equality rows hold ``f''`` at zero at its boundary.

    True for a cubic or higher ``NaturalSpline`` and for a
    ``CubicRegressionSpline`` with an end no polynomial range reaches.
    """
    from superglm.features.spline import CubicRegressionSpline, NaturalSpline

    if isinstance(spec, NaturalSpline):
        return spec.degree >= 3
    return isinstance(spec, CubicRegressionSpline) and any(spec._free_ends())


# The least and the most slope a direction rule leaves a curve.
_SLOPES = {"increasing": (0.0, math.inf), "decreasing": (-math.inf, 0.0)}
# The rules that say which way a point inside their stretch may go.
_DECIDES = {"jump": _DIRECTION_KINDS, "kink": _CURVATURE_KINDS}


def _is_rule_collection(spec: Any) -> bool:
    """Whether the spec's fit-time rules are anything but one full-range shape.

    Reads the legacy ``monotone`` fields of a spec saved before ``constraint_kind``.
    """
    kind = getattr(spec, "constraint_kind", getattr(spec, "monotone", None))
    mode = getattr(spec, "constraint_mode", getattr(spec, "monotone_mode", "postfit"))
    return kind is not None and mode == "fit" and kind not in CONSTRAINT_KINDS


def refuse_spline_rules(spec: Any) -> None:
    """Refuse a step limit with no distance, a cap that could only be flat, and an anchor on a
    curve with steps, jumps or kinks."""
    for rule in rules_of(spec):
        if rule.kind == "anchor" and (spec.degree == 0 or getattr(spec, "_points", ())):
            raise ValueError(
                f"{rule.describe()} needs a continuous spline: degree 1 or more, and no jump or kink"
            )
        if rule.kind == "max_step" and rule.per is None:
            up, down = (f"{100 * bound:g}%" for bound in cast(tuple, rule.bounds))
            change = up if up == down else f"{up} up and {down} down"
            raise ValueError(
                f"{rule.describe()} limits the step between adjacent levels, and a spline term "
                "has no levels; give per=, the distance the limit is for, as in "
                f"{replace(rule, per=1.0).describe()} for {change} per unit of the input, or "
                "band the feature with OrderedCategorical"
            )
        if rule.kind == "cap" and {None, 1.0} == set(cast(tuple, rule.bounds)):
            raise ValueError(
                f"{rule.describe()} has a bound at 1.0, and a spline's relativity averages 1.0, "
                "so the curve could only be flat; move the bound away from 1.0"
            )


def _at_a_knot(spec: Any, end: float) -> float:
    """A stretch's ``end``, or the interior knot it is at but for rounding.

    Evenly placed knots often miss a round number by a rounding error, and a flat stretch
    covers every knot span it meets.
    """
    knot = float(spec._knots[np.argmin(np.abs(spec._knots - end))])
    inside = spec._lo < end < spec._hi
    near = abs(knot - end) <= _shape_rule_rows.knot_rounding(spec._knots)
    return knot if inside and near else end


def _at_knots(spec: Any, pieces: list) -> list:
    """``pieces`` with each end read by :func:`_at_a_knot`."""
    return [(kind, _at_a_knot(spec, a), _at_a_knot(spec, b)) for kind, a, b in pieces]


def _typed_rules(spec: Any) -> ConstraintRules:
    """The spec's rules that end at no change point."""
    return rules_of(spec).placed({})[0]


def _built_rules(spec: Any) -> ConstraintRules:
    """The rules the spec's own build holds: the typed ones, and ``always_level``."""
    from superglm.features._change_point_rows import always_level

    return _typed_rules(spec) & always_level(spec)


def _collection_pieces(spec: Any, *, stacklevel: int, feature_name: str | None = None) -> list:
    """The rules the spec's build holds as pieces on its range, refusing ones it cannot fit."""
    refuse_spline_rules(spec)
    pieces = _shape_rule_rows.shape_pieces(
        _built_rules(spec),
        spec._lo,
        spec._hi,
        stacklevel=stacklevel + 1,
        warning_feature=feature_name,
    )
    return _at_knots(spec, pieces)


def _collection_limits(
    spec: Any, *, stacklevel: int, feature_name: str | None = None
) -> list[_shape_rule_rows.SlopeLimit]:
    """The spec's slope limits (``max_step`` given ``per=``), placed on its range."""
    limits = _shape_rule_rows.slope_limits(
        rules_of(spec),
        spec._lo,
        spec._hi,
        stacklevel=stacklevel + 1,
        warning_feature=feature_name,
    )
    return [(_at_a_knot(spec, a), _at_a_knot(spec, b), *slope) for a, b, *slope in limits]


def placed_rules(spec: Any) -> tuple[list, list[_shape_rule_rows.SlopeLimit]]:
    """The spec's shape pieces and slope limits: those its build resolved, or resolved now."""
    if spec._shape_pieces is not None:
        return spec._shape_pieces, spec._slope_limits or []
    return _collection_pieces(spec, stacklevel=2), _collection_limits(spec, stacklevel=2)


def _fmt_end(x: float) -> str:
    return f"{x:.6g}"


def _shown_and_held(spec: Any, rule: Any, lo: float, hi: float) -> tuple[Any, str]:
    """Return a flat rule and the ground it holds on ``[lo, hi]``, in the term's own words.

    An ordered term's basis (``_axis_levels``) names the rule's ends and the levels it holds
    rather than their numeric values. On a closed curve, ground reaching one end holds the other.
    """
    levels = spec._axis_levels
    joined = spec.period is not None and (lo <= spec._lo) != (hi >= spec._hi)
    if levels is None:
        held = f"[{_fmt_end(lo)}, {_fmt_end(hi)}]"
        if joined:
            other = spec._hi if lo <= spec._lo else spec._lo
            held += f" (and {_fmt_end(other)}, the same place)"
        return rule, held
    label = dict(levels)
    shown = replace(rule, lo=label.get(rule.lo, rule.lo), hi=label.get(rule.hi, rule.hi))
    covered = [
        name for value, name in levels if lo <= value <= hi or (joined and value == spec._hi)
    ]
    if spec.period is not None:
        return shown, f"the levels {covered!r}"
    return shown, f"the levels {covered[0]!r} to {covered[-1]!r}"


class WidenedFlat(NamedTuple):
    """Flat rules that hold a curve level on ``[lo, hi]``, more than they say.

    ``said`` and ``held`` are the rules and that range in the term's own words.
    """

    rules: tuple
    lo: float
    hi: float
    said: str
    held: str
    reason: str
    fixes: tuple[str, ...]


def _widened_flats(spec: Any, pieces: list, rules: ConstraintRules) -> list[WidenedFlat]:
    """Where flat stretches of ``rules``, whose pieces are ``pieces``, hold on more than they state.

    They do when an end is not a knot (the whole knot spans it touches), when a
    natural end holds the boundary span flat beside them, and when two sit fewer
    than ``degree`` knot spans apart, which holds the gap between them flat
    (``held_flat_regions``). An end at the feature's boundary is exact: the
    curve is read on its range. An ordered term's basis (``_axis_levels``)
    names its ends and the levels the stretch holds on rather than their values.
    """
    levels = spec._axis_levels
    label = {} if levels is None else dict(levels)
    flat_rules = [rule for rule in rules if rule.kind == "flat"]
    flat_pieces = [piece for piece in pieces if piece[0] == "flat"]
    zero = _shape_rule_rows.flat_zero_regions(spec._knots, pieces)
    regions = _shape_rule_rows.held_flat_regions(
        spec._knots, spec.degree, pieces, natural_ends=has_natural_ends(spec)
    )
    # A level stretch that ends at a kink ends there, however far the spline's own runs on.
    exact = (spec._lo, spec._hi, *(p.at for p in points_of(spec) if p.kind == "kink"))
    widened = []
    for s, e in regions:
        inside = [z for z in zero if s <= z[0] and z[1] <= e]
        held_flats = [
            (rule, a, b)
            for rule, (_, a, b) in zip(flat_rules, flat_pieces, strict=True)
            if s <= a and b <= e
        ]
        extended = s < inside[0][0] or e > inside[-1][1]
        ends = dict.fromkeys(end for _, a, b in held_flats for end in (a, b))
        missing = [
            repr(label[end]) if end in label else _fmt_end(end)
            for end in ends
            if end not in exact and not np.any(spec._knots == end)
        ]
        if not missing and not extended and len(inside) == 1:
            continue
        reason = "the whole knot spans it touches"
        fixes = []
        if missing:
            where = (
                "a knot at " + missing[0]
                if len(missing) == 1
                else "knots at " + " and ".join(missing)
            )
            fixes.append(f"put {where} for exact edges")
        if extended:
            reason += " and the boundary span its natural end holds flat beside them"
            fixes.append("put a knot inside the boundary span to keep it free")
        if len(inside) > 1:
            reason += f" and the gap between them, under {spec.degree} knot spans wide"
            fixes.append(f"leave at least {spec.degree} knot spans between flat stretches")
        lo, hi = max(s, spec._lo), min(e, spec._hi)
        shown = [_shown_and_held(spec, rule, lo, hi)[0].describe() for rule, _, _ in held_flats]
        held = _shown_and_held(spec, held_flats[0][0], lo, hi)[1]
        there = tuple(rule for rule, _, _ in held_flats)
        widened.append(WidenedFlat(there, lo, hi, " & ".join(shown), held, reason, tuple(fixes)))
    return widened


def _warn_widened_flats(
    spec: Any, pieces: list, *, stacklevel: int, feature_name: str | None
) -> None:
    """Warn once when the typed flat stretches hold on more than they state (``_widened_flats``)."""
    typed = set(_typed_rules(spec))
    widened = [
        w for w in _widened_flats(spec, pieces, _built_rules(spec)) if typed.issuperset(w.rules)
    ]
    if widened:
        lines = [f"{w.said} holds on {w.held}, {w.reason}; {'; '.join(w.fixes)}" for w in widened]
        warn_feature("; ".join(lines), feature_name, stacklevel=stacklevel + 1)


def _refuse_flat_over_curve(spec: Any, pieces: list, rules: ConstraintRules) -> None:
    """Refuse flat stretches that hold the whole curve constant.

    Every first-derivative coefficient is then held at zero, which leaves one
    column, the constant, confounded with the intercept: the term has no effect
    to report, and its rounding would print a varying one. A flat rule needs a
    stretch for the same reason.
    """
    natural = has_natural_ends(spec)
    if not _shape_rule_rows.flat_covers_curve(
        spec._knots, spec.degree, pieces, natural_ends=natural
    ):
        return
    regions = _shape_rule_rows.held_flat_regions(
        spec._knots, spec.degree, pieces, natural_ends=natural
    )
    lo, hi = max(regions[0][0], spec._lo), min(regions[-1][1], spec._hi)
    flat_rules = [rule for rule in rules if rule.kind == "flat"]
    shown, held = zip(*(_shown_and_held(spec, rule, lo, hi) for rule in flat_rules), strict=True)
    zero = _shape_rule_rows.flat_zero_regions(spec._knots, pieces)
    natural = regions[0][0] < zero[0][0] or regions[-1][1] > zero[-1][1]
    gaps = len(zero) > 1
    raise ValueError(
        f"{' & '.join(rule.describe() for rule in shown)} holds the curve flat on {held[0]}, "
        "the whole knot spans it touches"
        + (" and the boundary spans its natural ends hold flat beside them" if natural else "")
        + (f" and the gaps between them, under {spec.degree} knot spans wide" if gaps else "")
        + ", which is the feature's whole range and leaves the term with no effect; remove the "
        "term, or narrow the stretch to leave part of the range free"
        + (", or put a knot inside a boundary span" if natural else "")
        + (f", or leave at least {spec.degree} knot spans between flat stretches" if gaps else "")
    )


def leaves_a_constant(spec: Any, C: NDArray, ruled: bool) -> bool:
    """Return whether equality rows ``C`` (and shape rows when ``ruled``) reduce a closed curve to a constant.

    A constant always closes, so ``_n_basis - 1`` independent rows leave nothing else. Shape
    inequalities ``A c >= 0`` collapse to ``A c = 0`` when ``A.T y = 0`` for some ``y > 0``
    (Stiemke's theorem), leaving the curve flat or straight on every constrained stretch.
    """
    if C.shape[0] >= spec._n_basis - 1:
        return True
    pieces, domain = spec._shape_pieces if ruled else None, (spec._lo, spec._hi)
    if not pieces:
        return False
    rows, _ = _shape_rule_rows.shape_rows(
        spec._knots, spec.degree, pieces, domain=domain, natural_ends=False
    )
    A = rows.A @ constraint_null_space(C)
    found = linprog(np.zeros(len(A)), A_eq=A.T, b_eq=-A.sum(axis=0)) if len(A) else None
    return found is not None and found.status == 0


def _warn_extended_limits(
    spec: Any, limits: list, *, stacklevel: int, feature_name: str | None
) -> None:
    """Warn once when a slope limit reaches an end the curve runs on past and it does not hold.

    A clipped curve is flat past its range and one with natural ends is a straight
    line there, so the limit carries on; any other extended curve runs on as its end
    polynomial, whose slope keeps changing.
    """
    if spec.extrapolation != "extend" or has_natural_ends(spec):
        return
    if any(lo == spec._lo or hi == spec._hi for lo, hi, _, _ in limits):
        rules = " & ".join(rule.describe() for rule in rules_of(spec) if rule.per is not None)
        warn_feature(
            f"{rules} holds inside the fitted range [{spec._lo:g}, {spec._hi:g}]; with "
            "extrapolation='extend' the curve runs on past it and the limit is not held there. "
            "Use extrapolation='clip' to keep it",
            feature_name,
            stacklevel=stacklevel + 1,
        )


def prepare_shape_rules(spec: Any, *, stacklevel: int = 1, feature_name: str | None = None) -> None:
    """Resolve the rules the spec's build holds on its placed knots, once per build.

    Stores the pieces (``_shape_pieces``) and slope limits (``_slope_limits``)
    the inequality rows are built from, and the flat equality rows
    (``_flat_rows``) the main effect absorbs, so every later rebuild of the rows
    (the REML restore, the design compiler) reads them without warning again.
    Refusals and warnings are raised here, at the build. A rule that ends at a
    change point waits for its position (``placed_rule_rows``). ``stacklevel``
    counts frames above this function, 1 being its caller.
    """
    spec._shape_pieces = None
    spec._slope_limits = None
    spec._flat_rows = None
    refuse_rules(spec, _built_rules(spec))
    if not _is_rule_collection(spec):
        return
    pieces = _collection_pieces(spec, stacklevel=stacklevel + 1, feature_name=feature_name)
    limits = _collection_limits(spec, stacklevel=stacklevel + 1, feature_name=feature_name)
    _refuse_flat_over_curve(spec, pieces, _built_rules(spec))
    _warn_widened_flats(spec, pieces, stacklevel=stacklevel + 1, feature_name=feature_name)
    _warn_extended_limits(spec, limits, stacklevel=stacklevel + 1, feature_name=feature_name)
    _, flat_rows = _shape_rule_rows.shape_rows(
        spec._knots,
        spec.degree,
        pieces,
        domain=(spec._lo, spec._hi),
        natural_ends=has_natural_ends(spec),
    )
    spec._shape_pieces = pieces
    spec._slope_limits = limits
    spec._flat_rows = flat_rows


def _rows_with_points(
    spec: Any, rules: ConstraintRules, pieces: list, limits: list
) -> LinearConstraintSet:
    """The inequality rows of placed ``rules`` on a spline's whole curve, its points included.

    Between two points a point's column is a line, whose spline coefficients are its values at
    the Greville abscissae, so there a row of the spline's reads the whole curve through them.
    Entries on the points are linked under their block's own name (``points.of_term``).
    """
    knots, degree, points = spec._knots, spec.degree, points_of(spec)
    natural, width = has_natural_ends(spec), len(knots) - degree - 1
    greville = sliding_window_view(knots[1:-1], degree).mean(axis=1)
    level = _shape_rule_rows.held_flat_regions(knots, degree, pieces, natural_ends=natural)
    on_point = np.eye(width + len(points))[width:]
    # A point has no curvature beside it, so the spline's own is the curve's.
    curved = [piece for piece in pieces if piece[0] not in _SLOPES]
    bent, _ = _shape_rule_rows.shape_rows(
        knots, degree, curved, domain=(spec._lo, spec._hi), natural_ends=natural
    )
    signs = [
        _shape_rule_rows._SIGN[rule.kind] * row
        for point, row in zip(points, on_point, strict=True)
        for rule in rules
        if rule.kind in _DECIDES[point.kind] and runs_across(rule, point)
    ]
    A = [np.pad(bent.A, ((0, 0), (0, len(points)))), *signs]
    b = [bent.b, np.zeros(len(signs))]
    sloped = [*limits, *((*piece, *_SLOPES[kind]) for kind, *piece in pieces if kind in _SLOPES)]
    inside = [_at_a_knot(spec, at) for at in (p.at for p in points) if spec._lo < at < spec._hi]
    caps = []
    for s, e in pairwise(sorted([spec._lo, *inside, spec._hi])):
        x = s + (e - s) * np.array([0.25, 0.75])
        values = columns(spec, x)
        slopes = np.diff(values, axis=0)[0] / np.diff(x)
        lines = values[0] + np.outer(greville - x[0], slopes)
        here = [(max(a, s), min(z, e), *most) for a, z, *most in sloped if max(a, s) < min(z, e)]
        rows = _shape_rule_rows.slope_rows(knots, degree, here, held_zero=level)
        A.append(np.column_stack([rows.A, rows.A @ lines]))
        b.append(rows.b)
        # Where the spline is held level its rows are left out, and the slope is the points'.
        held = [bounds for a, z, *bounds in here if any(u <= z and a <= v for u, v in level)]
        if held and slopes.any():
            least, most = max(low for low, _ in held), min(high for _, high in held)
            A += [slopes @ on_point, -slopes @ on_point]
            b.append(np.array([least, -most]))
        caps.append(_cap_rows(spec, (s, e), lines))
    if any(point.at == spec._hi for point in points):  # a jump, on that one value
        top = np.tile(columns(spec, np.array([spec._hi])), (width, 1))
        caps.append(_cap_rows(spec, (spec._hi, spec._hi), top))
    for cap in (each for each in caps if each is not None):
        A.append(cap.A)
        b.append(cap.b)
    rows, bound = np.vstack(A), np.concatenate(b)
    rows, bound = rows[np.isfinite(bound)], bound[np.isfinite(bound)]
    return LinearConstraintSet(rows[:, :width], bound, linked=(("points", rows[:, width:]),))


def build_shape_constraints_raw(spec: Any) -> LinearConstraintSet:
    """Build fit-time shape constraints on raw spline coefficients.

    A single full-range rule uses the full-range builders. A rule collection
    uses the pieces ``prepare_shape_rules`` resolved at the build; its flat
    rows are equalities the main effect absorbs, not rows here.
    """
    if points_of(spec):
        return _rows_with_points(spec, _built_rules(spec), *placed_rules(spec))
    kind = spec.constraint_kind
    if kind in CONSTRAINT_KINDS:
        rows = _shape_rule_rows.full_range_rows(
            spec._knots,
            spec.degree,
            kind,
            domain=(spec._lo, spec._hi),
            natural_ends=has_natural_ends(spec),
        )
        return LinearConstraintSet(A=rows, b=np.zeros(rows.shape[0]))
    if not _is_rule_collection(spec):
        raise ValueError(f"Unsupported fit-time shape kind: {kind!r}")
    pieces, limits = placed_rules(spec)
    rows = _shape_rule_rows.rule_rows(
        spec._knots,
        spec.degree,
        pieces,
        limits,
        domain=(spec._lo, spec._hi),
        natural_ends=has_natural_ends(spec),
    )
    limits = [each for each in (_cap_rows(spec), _anchor_rows(spec)) if each is not None]
    if not limits:
        return rows
    sets = [rows, *limits]
    return LinearConstraintSet(
        A=np.vstack([each.A for each in sets]), b=np.concatenate([each.b for each in sets])
    )


def placed_pieces(spec: Any, rules: ConstraintRules) -> list:
    """Placed ``rules`` as pieces on a built spline, refused as typed ones are, without a warning."""
    refuse_rules(spec, rules)
    pieces = _at_knots(spec, _shape_rule_rows.shape_pieces(rules, spec._lo, spec._hi, warn=False))
    _refuse_flat_over_curve(spec, pieces, rules)
    return pieces


def placed_rule_rows(
    spec: Any, rules: ConstraintRules
) -> tuple[LinearConstraintSet, list[WidenedFlat]]:
    """Every row of a built spline under ``rules``, its change points placed, on raw coefficients.

    A flat stretch the basis does not hold is a row and its opposite; a cap and a
    slope limit keep their own rows. A shape that a position, or a level stretch at
    one, can cut is stated as on a stretch where it covers the whole range too: its
    full-range rows ask for more, and positions are compared on the same rules.
    Beside the rows, where the curve is held level on more than a rule with a placed
    change point says.
    """
    pieces, natural = placed_pieces(spec, rules), has_natural_ends(spec)
    cut = any(rule.kind == "flat" and rule.change_points for rule in rules_of(spec))
    whole = () if cut else {rule.kind for rule in rules if rule.stretch == (None, None)}
    shape, flat = _shape_rule_rows.shape_rows(
        spec._knots,
        spec.degree,
        pieces,
        domain=(spec._lo, spec._hi),
        natural_ends=natural,
        absorbed=spec._shape_pieces or (),
        whole=whole,
    )
    flat = flat / np.max(np.abs(flat), axis=1, keepdims=True) if flat.shape[0] else flat
    if points_of(spec):
        sets = [_rows_with_points(spec, rules, pieces, spec._slope_limits or [])]
    else:
        held = _shape_rule_rows.held_flat_regions(
            spec._knots, spec.degree, pieces, natural_ends=natural
        )
        slope = _shape_rule_rows.slope_rows(
            spec._knots, spec.degree, spec._slope_limits or (), held_zero=held
        )
        limits = (_cap_rows(spec), _anchor_rows(spec))
        sets = [rows for rows in (shape, slope, *limits) if rows is not None]
    n_equal = 2 * flat.shape[0]
    rows = LinearConstraintSet(
        np.vstack([flat, -flat, *(each.A for each in sets)]),
        np.concatenate([np.zeros(n_equal), *(each.b for each in sets)]),
        linked=tuple((name, np.pad(p, ((n_equal, 0), (0, 0)))) for name, p in sets[0].linked),
        n_equal=n_equal,
    )
    typed = set(_typed_rules(spec))
    widened = [w for w in _widened_flats(spec, pieces, rules) if not typed.issuperset(w.rules)]
    return rows, widened


def _anchor_rows(spec: Any) -> LinearConstraintSet | None:
    """The rows of the spec's anchors on its printed curve, or ``None`` without an anchor.

    The curve is centred as a cap's is, by the training basis mean. Each anchor is a row and
    its opposite, both limits: the rows ``LinearConstraintSet.n_equal`` counts are bounded by zero.
    """
    anchors = [rule for rule in rules_of(spec) if rule.kind == "anchor"]
    if not anchors:
        return None
    mean = spec._training_basis_mean
    if mean is None:
        raise RuntimeError(
            f"{anchors[0].describe()} needs the training basis mean stored when the term was "
            "built; build the term on its training rows before building its constraint rows"
        )
    positions = np.array([rule.at for rule in anchors], dtype=np.float64)
    outside = [r for r in anchors if not spec._lo <= cast(float, r.at) <= spec._hi]
    if outside:
        raise ValueError(
            f"{outside[0].describe()} is outside the training range "
            f"[{spec._lo:g}, {spec._hi:g}]; give a point inside it"
        )
    rows = spec._basis_matrix(positions).toarray() - mean
    values = np.log(np.array([rule.value for rule in anchors], dtype=np.float64))
    return LinearConstraintSet(np.vstack([rows, -rows]), np.concatenate([values, -values]))


def _cap_rows(
    spec: Any, stretch: tuple[float, float] | None = None, lines: NDArray | None = None
) -> LinearConstraintSet | None:
    """The rows of the spec's cap on its printed curve, or ``None`` without a cap.

    The curve is monotone on its whole range when a direction rule covers it,
    and its cap is then stated at the two ends. ``stretch`` states it there alone, with
    ``lines``, the spline coefficients of its points' columns there.
    """
    rules = rules_of(spec)
    cap = next((rule for rule in rules if rule.kind == "cap"), None)
    if cap is None:
        return None
    mean = spec._training_basis_mean
    if mean is None:
        raise RuntimeError(
            f"{cap.describe()} needs the training basis mean stored when the term was built; "
            "build the term on its training rows before building its constraint rows"
        )
    monotone = any(
        rule.kind in ("increasing", "decreasing") and rule.stretch == (None, None) for rule in rules
    )
    lo, hi = stretch or (spec._lo, spec._hi)
    if cap.against is not None and (hi < spec._hi or any(p.at == hi for p in points_of(spec))):
        # The value at a point belongs to the next stretch (or a jump at the top).
        hi = np.nextafter(hi, lo)
    return _shape_rule_rows.spline_cap_rows(
        spec._knots,
        spec.degree,
        mean,
        cap._log_bounds,
        domain=(lo, hi),
        monotone=monotone or (stretch is not None and stretch[0] == stretch[1]),
        against=None if cap.against is None else (spec._given, spec._given_mean),
        lines=lines,
    )
