"""Rules on an interaction (``constraint=``): what it takes, and the rows that hold them in a fit.

Read each input through numbers that are non-negative and sum to one (a spline's
B-splines, a factor's levels) and the interaction's log table at ``(x, z)`` is

    f(x, z) = sum_ij phi_i(x) psi_j(z) Theta_ij,

a weighted average of a small grid ``Theta`` that is linear in its coefficients. A cap on
``Theta`` is a cap on ``f``, and where the second differences of ``Theta`` across both
inputs are all of one sign, so are those of ``f`` (Wu and Zhang, *Ann. Statist.* 40(3),
2012, section 2.2). Along levels those rows are the rule itself; along a spline they are on
the safe side. No main effect depends on both inputs, so a second difference of ``f`` is
one of the predictor.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import replace
from typing import Any, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from superglm._roundoff import SQRT_EPS
from superglm._warn import warn_caller
from superglm.features._reach import _BOUNDS, _CLEARANCE, _REACH_INTERVALS, _solver_map
from superglm.features._shape_rule_rows import clamped_coefficients, knot_rounding, rows_beside
from superglm.features._stretch import _inside
from superglm.features.constraint import (
    DIFFERENCES_KINDS,
    ConstraintRules,
    ConstraintSpec,
    rules_of,
)
from superglm.features.given_curve import meetable
from superglm.features.numeric import Numeric
from superglm.types import GroupSlice, LinearConstraintSet


def interaction_rules(
    constraint: ConstraintSpec | ConstraintRules,
    parents: tuple[Hashable, Hashable],
    stretches: Mapping[Any, Any],
) -> ConstraintRules:
    """The rules an interaction of ``parents`` stores, refusing the ones it cannot keep.

    ``stretches`` gives the stretch of each curve parent, or ``None`` when whole.
    """
    rules = ConstraintRules((constraint,)) if isinstance(constraint, ConstraintSpec) else constraint
    on = f"interaction '{parents[0]}:{parents[1]}'"
    if sum(rule.against is not None for rule in rules) > 1:
        raise ValueError(f"give at most one cap with against= on {on}")
    for rule in rules:
        whole = rule.stretch == (None, None) and not rule.interactions
        if not whole or rule.kind not in (*DIFFERENCES_KINDS, "cap", "max_step"):
            raise ValueError(
                f"{rule!r} is on {on}, which takes increasing_differences, "
                "decreasing_differences, cap(lo, hi) or max_step(up, down) and nothing after "
                "them. To hold a rule along one input, on a term together with its "
                "interactions, write it on that term with .with_interactions"
            )
        for parent, stretch in stretches.items():
            if stretch is not None and None not in stretch and rule.kind in DIFFERENCES_KINDS:
                raise ValueError(
                    f"{rule.describe()} on {on}: the interaction is 1.0 at both ends of the "
                    f"stretch of {parent!r}, so it could only be 1.0 throughout. Leave one end "
                    "open, or drop the rule"
                )
    return rules


def rules_text(ispec: Any, specs: Mapping[Any, Any]) -> str:
    """An interaction's rules as written, and which of a factor's two levels is over the other."""
    rules = rules_of(ispec)
    text = rules.describe()
    if any(rule.kind in DIFFERENCES_KINDS for rule in rules):
        parents = [specs[name] for name in ispec.parent_names]
        factors = [spec._levels for spec in parents if spec._term_kind == "categorical"]
        text = ", ".join([text, *(f"{second} over {first}" for first, second in factors)])
    return text


def rules_outcome(rows: int, binding: int, change: float | None, log_scale: bool) -> str:
    """What an interaction's own rules did to the fit, as a summary says it.

    ``change`` is the most they moved the linear predictor from the fit without them, None
    where there is no such fit.
    """
    if not binding:
        return f"not needed: none of {rows} checkpoints binds"
    text = f"held: {binding} of {rows} checkpoints bind"
    if change is None:
        return text
    # A cell with no response runs off without its rule, and by how far is no estimate.
    if log_scale and change > np.log(11.0):
        return f"{text}, moved it by more than 1,000%"
    moved = f"{100.0 * np.expm1(change):.1f}%" if log_scale else f"{change:.3g}"
    return f"{text}, moved it by at most {moved}"


class Side(NamedTuple):
    """One input of an interaction: rows on the basis the interaction reads it through."""

    values: NDArray  # the numbers the table averages along this input, which a cap bounds
    rises: NDArray | None  # each such number less the one before it; None: the input has no order
    # Maps the interaction's own coefficients along this input to that basis; None if identical.
    to_basis: NDArray | None
    levels: bool = False  # an ordered term, whose rises are its steps from level to level
    spans: NDArray | None = None  # along a curve, how far along the input each rise takes
    given: NDArray | None = None  # beside ``values``, the other interaction a cap is against
    closed: bool = False  # rises go once round a circle, so their sum is zero

    def limits(self, rule: ConstraintSpec) -> NDArray | None:
        """The least and the most a ``max_step`` lets each rise be; None where it limits none."""
        if self.levels:
            return np.array(replace(rule, per=None)._slope)[:, None]
        return None if rule.per is None or self.spans is None else np.outer(rule._slope, self.spans)


def spline_coefficients(
    spline: Any, lo: float, hi: float, intervals: int = 1
) -> tuple[NDArray, NDArray]:
    """Rows on ``spline``'s raw basis: its curve's B-spline coefficients on knots inside [lo, hi].

    Each interval is cut until there are ``intervals``. Also returns the knots.
    """
    beside = knot_rounding(spline._knots)
    inner = spline._knots[(spline._knots > lo + beside) & (spline._knots < hi - beside)]
    parts = math.ceil(intervals / (inner.size + 1))
    ends = np.concatenate([[lo], inner, [hi]])
    return clamped_coefficients(spline._raw_basis_matrix, ends, spline.degree, parts)


def spline_side(
    spec: Any,
    spline: Any,
    to_basis: NDArray,
    coefficients: Callable[[int], tuple[NDArray, NDArray]],
    scored: Callable[[NDArray], NDArray],
    given: Any = None,
    places: Any = (),
) -> Side:
    """The side of a term read through ``spline``: its curve, or an ordered term's levels.

    ``coefficients(intervals)`` reads the curve's B-spline coefficients, with their knots, and
    ``scored(x)`` its values. Past a stretch's end the table is 1.0, so the step to it is among
    the rises. The curve's slope is a spline on the same knots, and its coefficients are the rises
    over the knots each spans, by the degree (de Boor, *A Practical Guide to Splines*, ch. X).
    """
    if spec._term_kind == "ordered":
        values = level_rows(spec, spline, scored)
        beside = None if given is None else np.array([*given.values()])
        rises = np.diff(values, axis=0)
        closed = spline._stretch_inside is None and spec._step_across_the_join() is not None
        if closed:
            rises = np.vstack([rises, values[:1] - values[-1:]])
        return Side(values, rises, to_basis, levels=True, given=beside, closed=closed)
    stretch = spline._stretch_inside
    ends = (0, 0) if stretch is None else tuple(map(int, np.isfinite(stretch[:2])))
    own, knots = coefficients(1)
    rises = np.diff(np.pad(own, (ends, (0, 0))), axis=0)
    p = spline.degree
    spans = np.pad((knots[p + 1 : -1] - knots[1 : -p - 1]) / p, ends)
    for side, held, end in zip((0, -1), places, stretch or ()):
        if np.isfinite(held) and np.isfinite(end):
            # From there the curve fades to 1.0, at most 1.5 times as steep as a line.
            spans[side] = abs(end - held) / 1.5
    values, beside = coefficients(_REACH_INTERVALS)[0], None
    if given is not None:
        knots = np.concatenate([spline._knots, np.clip(places, spline._lo, spline._hi)])
        values, beside = rows_beside(
            scored, knots, spline.degree, spline._lo, spline._hi, given, _REACH_INTERVALS
        )
    closed = spline.period is not None
    return Side(values, rises, to_basis, spans=spans, given=beside, closed=closed)


def level_rows(spec: Any, spline: Any, scored: Callable[[NDArray], NDArray]) -> NDArray:
    """Rows reading a curve over an ordered term at each of its levels in order, as scored there.

    A level outside the stretch reads nothing; one past the training range, the range's end.
    """
    at = np.sort([float(spec._level_to_value[level]) for level in spec._smooth_levels])
    rows, stretch = scored(np.clip(at, spline._lo, spline._hi)), spline._stretch_inside
    return rows if stretch is None else rows * _inside(at, *stretch)[:, None]


def level_side(levels: Sequence[Hashable], level: Hashable, given: Any = None) -> Side:
    """A categorical's side of the table of one of its ``levels``, the base's being 1.0.

    Two levels are in the order they are listed in, whichever is the base.
    """
    rises = np.array([[1.0 if level == levels[1] else -1.0]]) if len(levels) == 2 else None
    return Side(np.eye(1), rises, np.eye(1), given=None if given is None else given[level][None, :])


def attach_interaction_rows(
    specs: Mapping[str, Any],
    interaction_specs: Mapping[str, Any],
    groups: Sequence[GroupSlice],
    matrices: Sequence[Any],
    warn: bool = True,
) -> None:
    """State each interaction's own rules as rows on its groups, in current solver coordinates.

    When ``warn`` is true, warns where a bound on a numeric-partner interaction stops being
    enforced outside the training range.
    """
    for group, matrix in zip(groups, matrices, strict=True):
        ispec: Any = interaction_specs.get(group.feature_name)
        rules = rules_of(ispec)
        if not rules:
            continue
        _refuse_flat(group.feature_name, rules, ispec, specs)
        sides = ispec._rule_sides(group.level, specs)
        _refuse_unordered(group.feature_name, rules, ispec.parent_names, sides)
        rows = _table_rows(rules, sides, _solver_map(matrix))
        meetable(group.name, ispec, rows)
        if rows.n_constraints:
            group.monotone_engine, group.constraints = "qp", rows
        number, bounds = specs.get(ispec.parent_names[1]), rules._split(_BOUNDS)[0]
        if warn and bounds and isinstance(number, Numeric) and number.boundary is None:
            warn_caller(
                f"Interaction {group.feature_name!r}: {bounds.describe()} holds along "
                f"{ispec.feat1_name!r} for {ispec._held_text()}"
            )


def _refuse_flat(
    name: Hashable, rules: ConstraintRules, ispec: Any, specs: Mapping[Any, Any]
) -> None:
    """NEON: Refuse a cap with a bound at no effect along a whole curve, which averages no effect."""
    for parent, stretch in zip(ispec.parent_names, getattr(ispec, "_stretch", ())):
        kind = specs[parent]._term_kind
        for rule in rules if stretch is None and kind != "categorical" else ():
            at = rule._shown.no_effect
            if rule.kind == "cap" and at in cast(tuple, rule.bounds):
                only = at if rule.against is None else "what it is against"
                stretched = "" if kind == "numeric" else f", or put {parent!r} on a stretch"
                raise ValueError(
                    f"NEON: Interaction {name!r}: {rule.describe()} has a bound at {at}, and the "
                    f"interaction averages {at} along {parent!r}, so it could only be {only} "
                    f"everywhere. Move the bound away from {at}{stretched}"
                )


def _refuse_unordered(
    name: Hashable, rules: ConstraintRules, parents: Sequence[Hashable], sides: Sequence[Side]
) -> None:
    """Refuse a rule that needs an order the interaction's inputs do not have."""
    for rule in rules:
        if rule.kind == "max_step" and all(side.limits(rule) is None for side in sides):
            raise ValueError(
                f"Interaction {name!r}: {rule.describe()} limits the step between adjacent levels "
                "of an ordered term, and neither input is one. Declare one with "
                "OrderedCategorical, give the distance along a spline that the limit is for, as "
                "in max_step(0.1, per=1), or use cap"
            )
        for parent, side in zip(parents, sides, strict=True):
            if rule.kind in DIFFERENCES_KINDS and side.rises is None:
                raise ValueError(
                    f"Interaction {name!r}: {rule.describe()} needs an order on both inputs, and "
                    f"{parent!r} is a categorical without exactly two levels. Declare it as an "
                    "ordered term (OrderedCategorical), group it to two levels, or drop the rule"
                )
            if rule.kind in DIFFERENCES_KINDS and side.closed:
                raise ValueError(
                    f"Interaction {name!r}: {rule.describe()} round the circle of {parent!r} "
                    "leaves only 1.0 throughout, because a closed curve must return to its start; "
                    "drop the rule."
                )


def _table_rows(
    rules: ConstraintRules, sides: Sequence[Side], onto: NDArray | None
) -> LinearConstraintSet:
    """The rows that hold ``rules`` on one table of two ``sides``.

    ``onto`` takes solver coefficients to the interaction's own. A row the basis already holds
    at zero, as at a stretch's end, is rounding and is dropped.
    """
    first, second = sides
    # Along the first input, along the second, and the least their product may be.
    tables: list[tuple[Any, Any, Any]]
    blocks: list[tuple[Any, Any, Any]] = []
    for rule in rules:
        if rule.kind in DIFFERENCES_KINDS:
            sign = 1.0 if rule.kind == "increasing_differences" else -1.0
            blocks.append((sign * cast(NDArray, first.rises), second.rises, 0.0))
            continue
        if rule.kind == "cap":
            shift: Any = 0.0
            if rule.against is not None:
                shift = cast(NDArray, first.given) @ cast(NDArray, second.given).T
            tables = [(first.values, second.values, rule._predictor_bounds[:, None, None] + shift)]
        else:
            along, across = first.limits(rule), second.limits(rule)
            tables = [] if along is None else [(first.rises, second.values, along[:, :, None])]
            tables += [] if across is None else [(first.values, second.rises, across)]
        for a, c, (least, most) in tables:
            blocks += [(a, c, least), (-a, c, -most)]
    along, across = (
        [part if side.to_basis is None else part @ side.to_basis for part in parts]
        for side, parts in zip(sides, list(zip(*blocks))[:2], strict=True)
    )
    A = np.vstack(list(map(np.kron, along, across)))
    b = np.concatenate([np.broadcast_to(d, (len(a), len(c))).ravel() for a, c, d in blocks])
    A = A if onto is None else A @ onto
    scale = np.max(np.abs(A), axis=1)
    keep = (scale > SQRT_EPS * np.max(scale, initial=0.0)) | (b > 0.0)
    keep &= b > -np.inf  # Also drop pairs absent from the reference interaction (NaN).
    # Rows against another interaction keep the log scale, as ``spline_cap_rows`` does.
    A, b, scale = A[keep], b[keep], np.ones_like(scale[keep]) if rules.against else scale[keep]
    b = np.where(b > 0.0, b, np.minimum(b, -_CLEARANCE))
    return LinearConstraintSet(A / scale[:, None], b / scale)
