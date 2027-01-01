"""Rule rows that reach a term's interactions (``.with_interactions``).

Hold every other input fixed and move the term: the fitted surface then traces
a slice, the term's own basis on the coefficient vector

    gamma(z) = c + sum_k sum_v w_kv(z_k) Gamma_k(v),

with ``c`` the term's raw coefficients and ``Gamma_k(v)`` the corner vectors of
interaction ``k``, linear in that interaction's coefficients. The weights are
the partner's B-splines at its value ``z_k``, on knots that stop at the ends of
its range (or the indicators of its levels), non-negative and summing to one,
so ``gamma(z)`` is a weighted average of the vectors
``c + sum_k Gamma_k(v_k)``, one for each combination of corners. A rule row
``a @ gamma >= b`` that holds at every combination therefore holds on every
slice, and the row theory of the term's own rule then gives the rule on that
slice. Levels attain their corners, so across a factor, or an ordered term read
at its levels (``ordered_partner``), the rows are also necessary; across a spline
partner they are on the safe side.

An interaction on a stretch of the partner has one more corner, the
interaction left out (``spline_partner``), and so has one on a stretch of the
term itself, whose curve has knots of its own (``Hold.margin``).

Interactions read at the same partner value share one set of corners, so the
combinations run over distinct partners, never over interactions. Two that read
one column on different knots or stretches keep a set each and take the
combinations some value of the column weighs. The term's own rows stay as they
are and these rows are added after them.

An ordered term's slice is its inner curve's, read at the levels, so its cap
and step limit are rows on that curve like any other. A capped categorical's
slice is one number for each level, its own effect plus what each interaction
adds to the level at the partner's value: the same form with the levels'
indicators as the basis.

Prior art: rows of this kind on one tensor's coefficients are Bollaerts, Eilers
and Van Mechelen (2006) and Hofner, Kneib and Hothorn (2016, section 4.3).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import pairwise
from types import MappingProxyType
from typing import Any, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import block_diag

from superglm._roundoff import SQRT_EPS
from superglm._warn import warn_caller
from superglm.features import _shape_rule_rows
from superglm.features._change_point_rows import (
    Positions,
    _on_the_curve,
    change_point_rows,
    change_points_of,
)
from superglm.features._spline_config import set_shape_rules
from superglm.features._spline_ranges import derivative_design
from superglm.features._spline_subclass_ops import has_natural_ends, placed_pieces, placed_rules
from superglm.features._stretch import held_taper, stretch_rows
from superglm.features.categorical import Categorical
from superglm.features.constraint import CONSTRAINT_KINDS, reaches_interactions, rules_of
from superglm.features.given_curve import (
    GivenCurve,
    _levels,
    by_level,
    given_slice,
    meetable,
    round_the_circle,
    side_by_side,
)
from superglm.features.points import columns, points_of
from superglm.features.spline import (
    BSplineSmooth,
    CardinalCRSpline,
    CubicRegressionSpline,
    NaturalSpline,
    PSpline,
)
from superglm.types import GroupSlice, LinearConstraintSet

# The spline classes a reaching rule's term, and its partner, may be built on, by exact
# type: only the package's own classes are known to draw a term and its interaction
# margins on one basis, with non-negative functions that sum to one.
_RULED = frozenset({PSpline, BSplineSmooth, CubicRegressionSpline})
_PARTNERS = _RULED | {NaturalSpline}
# A reaching cap's rows read a slice, and a cap's or a step limit's read a spline partner, on
# at least this many knot intervals: fewer than the term's own rows, since these multiply over
# the corners and the solver is slow on many rows that nearly depend on each other.
_REACH_INTERVALS = 12
# No effect meets every row of a difference, of a direction and of a bound at 1.0, and a solver
# standing where many rows meet may not find its way off. Relaxing each bound by this much gives
# it room there, as Gill, Murray, Saunders and Wright (1989) do, and by less than a reader of the
# table sees.
_CLEARANCE = 1e-11
# The derivative a rule is stated on.
_ORDER = {"increasing": 1, "decreasing": 1, "convex": 2, "concave": 2}
# The rules that bound a slice's level or its slope. Their rows read a spline partner on
# ``_REACH_INTERVALS``; a direction or curvature rule's read its own coefficients.
_BOUNDS = frozenset({"cap", "max_step"})


class UnreachableError(ValueError):
    """Why an interaction cannot take a term's reaching rule, ending with what to change."""


class Hold(NamedTuple):
    """A corner whose curve is read at the term's value held to ``[lo, hi]``.

    ``mean`` is the curve's raw basis averaged over the training rows at their
    held values: what a cap subtracts from this corner's curve. ``margin`` is the
    spline of an interaction on a stretch of the term, whose curve is on that basis.
    """

    lo: float
    hi: float
    mean: NDArray | None
    margin: Any = None


def _held_means(holds: Sequence[Hold]) -> list[NDArray]:
    """Each held corner's training average, which a cap subtracts from its curve; a fit that
    declared no cap kept none. A corner without a margin is a held level on the whole term."""
    means = [hold.mean for hold in holds]
    levels = [hold.margin is None for hold in holds if hold.mean is None]
    if any(levels):
        raise UnreachableError(
            "A cap that reaches an interaction with a held level (one whose curve keeps its value "
            "past the first or last value where its responses vary) reads that level's training "
            "average, which the fit in force did not keep; declare the cap in code and refit."
        )
    if levels:
        raise UnreachableError(
            "A cap that reaches an interaction on a stretch of this term reads the "
            "interaction's training averages, which the fit in force did not keep; "
            "declare the cap in code and refit."
        )
    return cast(list[NDArray], means)


class Spans(NamedTuple):
    """Where on a partner's column each corner carries weight.

    Corner ``corner[i]`` does on ``[start[i], stop[i]]``, and nowhere outside its spans.
    """

    column: Hashable
    corner: NDArray
    start: NDArray
    stop: NDArray


@dataclass(frozen=True)
class Corners:
    """How one interaction enters its parent's slices.

    ``partner`` names the weights: interactions with equal ``partner`` are read
    at one partner value and share their ``count`` corners. With ``absent``,
    corner 0 is the interaction left out (``Gamma = 0``), the weight a partner
    value outside the interaction carries. ``maps(group)`` gives, for one of the
    interaction's groups, the corners its coefficients enter and one matrix per
    such corner from the group's coefficients, before its solver map, to
    ``Gamma``; ``None`` where that matrix is the identity. ``held`` names the
    corners whose curve is read at a held value of the term, or is on a stretch of
    it. ``within`` is the partner's range the corners span, given where the
    interaction runs on past it, and ``spans`` where on a spline partner's column
    each corner carries weight. ``weights`` reads those weights, after that of the
    interaction left out, with their knots and degree, unless some level is held.
    """

    partner: Hashable
    count: int
    absent: bool
    maps: Callable[[GroupSlice], tuple[NDArray, NDArray | None]]
    held: Mapping[int, Hold] = field(default_factory=dict)
    within: tuple[float, float] | None = None
    spans: Spans | None = None
    weights: tuple[Callable[[NDArray], NDArray], NDArray, int] | None = None


def spline_partner(
    column: Hashable,
    knots: NDArray,
    degree: int,
    domain: tuple[float, float],
    inside: tuple[float, float, bool] | None,
    *,
    intervals: int,
    held: bool = False,
) -> tuple[NDArray, dict[str, Any]]:
    """Rows reading a spline partner's corners off its raw coefficients, and their ``Corners`` fields.

    The margin is a spline on ``knots`` over ``domain``, read on the stretch ``inside`` when
    there is one. Its corners are its coefficients on knots that stop at the ends of ``domain``
    and are cut to ``intervals`` (``inside_coefficients``). ``held`` says some level's curve is
    read at a held value, whose weights it then keeps at other values of the column.
    """
    reads, knots = _shape_rule_rows.inside_coefficients(knots, degree, *domain, intervals=intervals)
    n_basis = len(reads)
    corner = np.arange(n_basis)
    # Past its range a spline reads the range's end.
    start = np.where(knots[:n_basis] <= domain[0], -np.inf, knots[:n_basis])
    stop = np.where(knots[degree + 1 :] >= domain[1], np.inf, knots[degree + 1 :])
    kept = np.ones(n_basis, dtype=bool)
    if inside is not None:
        # On the stretch the weights are the spline's, non-negative and summing to one. Outside
        # they are zero, and a held curve tapered to the stretch's end has a share of them. They
        # sum to at most one everywhere, so what is missing is the weight of one more corner,
        # the interaction left out: the rule at the corners holds on both sides of each end.
        # A fade holds the ``degree`` coefficients at its end at zero: that same corner.
        lo, hi, levels = inside
        if not levels:
            kept[:degree] = np.isinf(lo)
            kept[n_basis - degree :] &= np.isinf(hi)
        reads = reads[kept]
        corner = np.append(np.where(kept, np.cumsum(kept), 0), [0, 0])
        start = np.append(np.maximum(start, lo), [-np.inf, hi])
        stop = np.append(np.minimum(stop, hi), [lo, np.inf])

    def weights(z: NDArray) -> NDArray:
        own = derivative_design(knots, degree, np.clip(z, *domain), 0)[:, kept]
        return np.column_stack([1.0 - own.sum(axis=1), own])

    return reads, dict(
        partner=("spline", column, degree, knots.tobytes(), inside),
        count=len(reads) + (inside is not None),
        absent=inside is not None,
        spans=None if held else Spans(column, corner, start, stop),
        weights=None if held else (weights, knots, degree),
    )


def ordered_partner(column: Hashable, levels: int) -> dict[str, Any]:
    """The ``Corners`` fields of an ordered partner: a corner for each level, which weighs alone."""
    return dict(partner=("ordered", column), count=levels, absent=False)


def partner_refusal(name: str, spec: Any) -> str | None:
    """Why a spline partner cannot weigh a reaching rule's corners, or ``None`` when it can."""
    if type(spec) in _PARTNERS:
        return None
    if type(spec) is CardinalCRSpline:
        return (
            f"{name!r} is on kind='cr_cardinal', a basis whose functions go negative, so rows "
            f"at its coefficients do not hold the rule between its knots; give {name!r} "
            "kind='cr', 'ps' or 'bs', or drop .with_interactions"
        )
    return (
        f"{name!r} is built on {type(spec).__name__}, which is not one of the package's own "
        "spline classes, and only those are known to weigh an interaction by non-negative "
        f"numbers that sum to one; give {name!r} Spline(kind='cr'), 'ps' or 'bs', or drop "
        ".with_interactions"
    )


def _curve(spec: Any) -> Any:
    """The spline an interaction reads for a term: the term, or an ordered term's inner spline."""
    return getattr(spec, "_basis_spline", spec)


def _on_a_stretch(holds: Sequence[Hold]) -> bool:
    return any(hold.margin is not None for hold in holds)


class _SplineRows:
    """A spline term's rule rows, on a slice whose interaction curves may be held.

    Without a hold the rows (``raw``) are the term's own, a cap's read on fewer
    knot intervals, stated at ``c + sum Gamma``. A held corner's curve is
    ``B(clip(x)) @ Gamma``: it moves with the term on ``[lo, hi]`` only and is
    constant beyond, so the slice is the term's basis on ``c`` plus the corners
    that move where they move, and constants. ``slice_rows`` states the rules
    on that curve. When ``bounds`` is supplied, state only those bounds. A whole
    direction still tells the cap where its extremes are.
    """

    def __init__(
        self,
        term: Any,
        positions: Positions = MappingProxyType({}),
        bounds: frozenset[str] | None = None,
    ) -> None:
        spec, placed = _on_the_curve(term, positions)
        self.spec, self.points = spec, points_of(spec)
        self.knots, self.degree = np.asarray(spec._knots, dtype=np.float64), spec.degree
        self.n_basis = len(self.knots) - self.degree - 1
        self.domain = (float(spec._lo), float(spec._hi))
        self.natural = has_natural_ends(spec)
        kind = spec.constraint_kind
        has_change_points = bool(change_points_of(term))
        if has_change_points:
            self.pieces, self.limits = placed_pieces(spec, placed), spec._slope_limits or []
        elif kind in CONSTRAINT_KINDS:
            self.pieces, self.limits = [(kind, *self.domain)], []
        else:
            self.pieces, self.limits = placed_rules(spec)
        rules = rules_of(spec)
        cap = next((rule for rule in rules if rule.kind == "cap"), None)
        self.cap = None if cap is None else cap._predictor_bounds
        self.mean = spec._training_basis_mean
        self.given = spec._given if rules.against else None
        self.monotone = any(
            rule.kind in ("increasing", "decreasing") and rule.stretch == (None, None)
            for rule in rules
        )
        if bounds is not None:
            # A flat stretch stays: where the curve is held level a step limit bounds nothing.
            self.pieces = [piece for piece in self.pieces if piece[0] == "flat"]
            if "cap" not in bounds:
                self.cap, self.given = None, None
            if "max_step" not in bounds:
                self.limits = []
        if self.cap is not None or bounds is not None:
            A, _, b = self.slice_rows([], [])
        else:
            rows = (
                change_point_rows(term, positions).rows
                if has_change_points
                else term._build_monotone_constraints_raw()
            )
            A, b = np.hstack([rows.A, *(block for _, block in rows.linked)]), rows.b
        own = A[:, : self.n_basis]
        bends = _shape_rule_rows.reads_only_bends(own, self.knots, self.degree)
        self.raw = LinearConstraintSet(A, b, bends=bends)

    def _values(self, x: Any) -> NDArray:
        """The term's raw basis at the points ``x``, one row a point.

        A hold can lie outside the term's range, where the curve is read as the
        term's extrapolation draws it.
        """
        return self.spec._basis_matrix(np.asarray(x, dtype=np.float64)).toarray()

    def _inside(self, hold: Hold) -> tuple[float, float]:
        """The part of the term's range the held corner's curve moves on."""
        lo, hi = np.clip([hold.lo, hold.hi], *self.domain)
        return float(lo), float(hi)

    def _stretches(self, holds: Sequence[Hold]) -> list[tuple[float, float, list[bool]]]:
        """The range cut at the holds' ends: each stretch, and which held corners move on it."""
        inside = [self._inside(hold) for hold in holds]
        edges = sorted({end for ends in inside for end in ends} | set(self.domain))
        return [
            (s, e, [a <= s and e <= b for a, b in inside])
            for s, e in zip(edges[:-1], edges[1:], strict=True)
        ]

    def slice_rows(
        self, holds: Sequence[Hold], alone: Sequence[bool]
    ) -> tuple[NDArray, list[NDArray], NDArray]:
        """Rows ``W @ c + sum_i W_i @ Gamma_i >= b`` for a slice with held corners ``holds``.

        Returns ``(W, [W_i], b)``; a corner that is not held takes ``W``.
        Direction, curvature and slope rows are stated stretch by stretch on the
        corners that move there. On a stretch where a corner stands still the
        slice is the one with that corner absent, which that combination's own
        rows hold when the corner is ``alone`` at its partner's value (no
        other interaction is read there), so such a stretch adds no rows. A
        cap is stated on the whole range, each corner's curve read at its held
        value and measured against its own training mean.
        """
        if _on_a_stretch(holds) or self.points or self.given is not None:
            return self._together(holds, alone)
        flats = [piece for piece in self.pieces if piece[0] == "flat"]
        still = np.zeros((0, self.n_basis))
        blocks: list[tuple[NDArray, list[NDArray], NDArray]] = []
        for s, e, moves in self._stretches(holds):
            if not all(moves) and all(free for free, move in zip(alone, moves) if not move):
                continue
            # A rule on part of the range needs a curve of higher degree than its own order
            # (``shape_rows``); below that the whole piece is stated, which is on the safe side.
            on_stretch = [
                (kind, max(a, s), min(b, e)) if self.degree > _ORDER[kind] else (kind, a, b)
                for kind, a, b in self.pieces
                if kind != "flat" and max(a, s) < min(b, e)
            ]
            limits = [
                (max(a, s), min(b, e), least, most)
                for a, b, least, most in self.limits
                if max(a, s) < min(b, e)
            ]
            if not on_stretch and not limits:
                continue
            rows = _shape_rule_rows.rule_rows(
                self.knots,
                self.degree,
                on_stretch + flats,
                limits,
                domain=self.domain,
                natural_ends=self.natural,
            )
            parts = [rows.A if move else np.zeros_like(rows.A) for move in moves]
            blocks.append((rows.A, parts, rows.b))
        if self.cap is not None:
            blocks.extend(self._cap_rows(holds))
        return (
            np.vstack([still, *(own for own, _, _ in blocks)]),
            [np.vstack([still, *(parts[i] for _, parts, _ in blocks)]) for i in range(len(holds))],
            np.concatenate([np.zeros(0), *(b for _, _, b in blocks)]),
        )

    def _cap_rows(self, holds: Sequence[Hold]) -> list[tuple[NDArray, list[NDArray], NDArray]]:
        """The cap on a slice with held corners, as ``slice_rows`` blocks.

        A slice monotone on the whole range has its extremes at the two ends.
        Any other is bounded through its coefficients on each stretch between
        the holds' ends (``inside_coefficients``), where the slice is the
        term's basis on the corners that move there plus the held corners'
        constants.
        """
        cells: list[tuple[NDArray, list[NDArray]]] = []
        if self.monotone:
            ends = np.asarray(self.domain)
            reads = [self._values(np.clip(ends, hold.lo, hold.hi)) for hold in holds]
            cells.append((self._values(ends), reads))
        else:
            for s, e, moves in self._stretches(holds):
                values, _ = _shape_rule_rows.inside_coefficients(
                    self.knots, self.degree, s, e, intervals=_REACH_INTERVALS
                )
                reads = [
                    values
                    if move
                    else self._values([np.clip(s, hold.lo, hold.hi)]).repeat(len(values), axis=0)
                    for hold, move in zip(holds, moves, strict=True)
                ]
                cells.append((values, reads))
        assert self.cap is not None
        log_lo, log_hi = self.cap
        means = _held_means(holds)
        blocks = []
        for values, reads in cells:
            own = values - self.mean
            scale = np.max(np.abs(own), axis=1, keepdims=True)
            parts = [own, *(read - mean for read, mean in zip(reads, means, strict=True))]
            signed = [np.vstack([part, -part]) / np.vstack([scale, scale]) for part in parts]
            bound = np.repeat([log_lo, -log_hi], len(own)) / np.tile(scale[:, 0], 2)
            own, *moved = (part[bound > -np.inf] for part in signed)
            blocks.append((own, moved, bound[bound > -np.inf]))
        return blocks

    def _together(
        self, holds: Sequence[Hold], alone: Sequence[bool]
    ) -> tuple[NDArray, list[NDArray], NDArray]:
        """``slice_rows`` with a corner on a stretch of the term, whose curve has its own knots,
        or with a point on the term, which every slice has, or against a given curve.

        ``_joint_rows`` states the rows on every curve's coefficients side by side. One that a
        corner ``alone`` at its partner's value does not enter, as outside its stretch, is a
        row of the combination with that corner absent.
        """

        def read(x: NDArray) -> NDArray:
            curves = [self._values(x)]
            if self.points:
                curves.append(columns(self.spec, x))
            for lo, hi, _, margin in holds:
                held = np.clip(x, lo, hi)
                if margin is None:
                    curves.append(self._values(held))
                else:
                    fade = held_taper(x, (lo, hi), margin)
                    curves.append(stretch_rows(margin, held) * fade[:, None])
            return np.hstack(curves)

        rows = self._joint_rows(read, holds)
        widths = [self.n_basis + len(self.points)]
        widths += [(hold.margin or self.spec)._n_basis for hold in holds]
        own, *moved = np.split(rows.A, np.cumsum(widths)[:-1], axis=1)
        keep = np.ones(len(own), dtype=bool)
        for part, hold, free in zip(moved, holds, alone, strict=True):
            # A margin's raw basis runs on past the end that its curves stop at.
            drawn = getattr(hold.margin, "_interaction_projection", None)
            if free:
                enters = part if drawn is None else part @ drawn
                keep &= np.max(np.abs(enters), axis=1) > SQRT_EPS
        return own[keep], [part[keep] for part in moved], rows.b[keep]

    def _joint_rows(
        self, read: Callable[[NDArray], NDArray], holds: Sequence[Hold]
    ) -> LinearConstraintSet:
        """The rules on the curve ``read(x)`` draws: rows ``A @ c >= b`` on its coefficients.

        Each curve is a spline on the knots of them all, since one on a stretch reaches zero at
        its end as smoothly as at a knot (``_stretch._contact_orders``). So is their sum, whose
        B-spline coefficients take the rows the term's own take: a spline and its derivatives
        lie between their coefficients (the convex-hull property). A value a curve is held at,
        or a point's place, cuts it in two, and the value at a jump is of the part above it.
        """
        lo, hi = self.domain
        knots, ends = [self.knots], [lo, hi, *(p.at for p in self.points if lo < p.at < hi)]
        jumps = [point.at for point in self.points if point.kind == "jump"]
        for hold in holds:
            held = self._inside(hold)
            ends += held
            if hold.margin is not None:
                stretch = np.clip(hold.margin._knots, hold.margin._lo, hold.margin._hi)
                knots.append(stretch)
                if held != self.domain:  # a held curve's fade is bent where it stops
                    ends += [stretch[0], stretch[-1]]
        cuts = np.unique(np.concatenate(knots))
        beside = _shape_rule_rows.knot_rounding(self.knots)
        A, b = [], []
        capped: list[tuple[NDArray, Any]] = []
        if hi in jumps or self.given is None and (self.monotone or self.points):
            around = 0.0
            if self.given is not None:
                around = self.given(np.array(self.domain)) - self.spec._given_mean
            capped.append((read(np.array(self.domain)), around))
        for s, e in pairwise(sorted(set(ends))):
            inner = cuts[(cuts > s + beside) & (cuts < e - beside)]
            inner = inner[np.diff(inner, prepend=-np.inf) > beside]
            last = np.nextafter(e, s) if e in jumps else e
            to_spline, t = _shape_rule_rows.clamped_coefficients(
                lambda x: read(np.minimum(x, last)), np.concatenate([[s], inner, [e]]), self.degree
            )
            rows = _shape_rule_rows.rule_rows(
                t,
                self.degree,
                [(k, max(u, s), min(v, e)) for k, u, v in self.pieces if max(u, s) < min(v, e)],
                [
                    (max(u, s), min(v, e), least, most)
                    for u, v, least, most in self.limits
                    if max(u, s) < min(v, e)
                ],
                domain=(s, e),
                natural_ends=self.natural and (s, e) == self.domain,
            )
            A.append(rows.A @ to_spline)
            b.append(rows.b)
            if self.given is not None:
                values, given = _shape_rule_rows.rows_beside(
                    read, cuts, self.degree, s, last, self.given, _REACH_INTERVALS
                )
                capped.append((values, given[:, 0] - self.spec._given_mean))
            elif self.cap is not None and not self.monotone:
                inside, _ = _shape_rule_rows.inside_coefficients(
                    t, self.degree, s, e, intervals=_REACH_INTERVALS
                )
                capped.append((inside @ to_spline, 0.0))
        if self.cap is not None:
            values = np.vstack([each for each, _ in capped])
            values -= np.concatenate([self.mean, *_held_means(holds)])
            middle = np.concatenate([np.full(len(each), at) for each, at in capped])
            A += [values, -values]
            b += [self.cap[0] + middle, -self.cap[1] - middle]
        return _shape_rule_rows.scaled_rows(
            np.vstack(A), np.concatenate(b), log=self.given is not None
        )

    def bend_rows(self, hold: Hold) -> NDArray:
        """Rows ``W @ Gamma >= 0`` keeping a curvature rule across a held corner's two bends.

        The corner's curve stops moving at ``lo`` and ``hi``, where the slice's
        slope steps by the curve's own slope there: up at ``hi`` when that
        slope is negative, up at ``lo`` when it is positive. A convex rule
        needs both steps up, a concave rule both down. A bend where the curve
        is held flat has no step.
        """
        flat = _shape_rule_rows.held_flat_regions(
            self.knots, self.degree, self.pieces, natural_ends=self.natural
        )
        a, b = self._inside(hold)
        curve = hold.margin or self.spec
        rows = [
            sign * _shape_rule_rows._SIGN[kind] * self._slope(end, curve)
            for kind, s, e in self.pieces
            if kind in _shape_rule_rows._CURVATURE
            for end, sign in ((a, 1.0), (b, -1.0))
            if s < end < e and not any(u <= end <= v for u, v in flat)
        ]
        return np.vstack([np.zeros((0, curve._n_basis)), *rows])

    def _slope(self, x: float, curve: Any) -> NDArray:
        row = _shape_rule_rows.derivative_value_row(curve._knots, curve.degree, x, 1)
        return row / np.max(np.abs(row))


class _OrderedRows(_SplineRows):
    """An ordered term's rule rows: its curve's shape rows, then its cap and step limit.

    The cap and the step limit compare a slice at two levels. A held corner's
    curve is read at each level's held value, so ``slice_rows`` states them on
    the levels as they are scored: the cap on the base and the other level,
    the step limit on both adjacent levels.
    """

    def __init__(
        self, term: Any, positions: Positions, bounds: frozenset[str] | None = None
    ) -> None:
        if bounds is not None:
            term = copy(term)
            term._level_rules = term._level_rules._split(bounds)[0]
        self.term = term
        super().__init__(term, positions, bounds)

    def slice_rows(
        self, holds: Sequence[Hold], alone: Sequence[bool]
    ) -> tuple[NDArray, list[NDArray], NDArray]:
        own, moved, bound = super().slice_rows(holds, alone)
        if not self.term._level_rules or _on_a_stretch(holds):
            return own, moved, bound
        level, at = self.term._level_differences()
        reads = [self.term._level_differences((hold.lo, hold.hi))[0] for hold in holds]
        rows = _shape_rule_rows.scaled_rows(
            np.hstack([level, *reads]), at, log=self.term._level_rules.against
        )
        level, *reads = np.hsplit(rows.A, 1 + len(holds))
        return (
            np.vstack([own, level]),
            [np.vstack(pair) for pair in zip(moved, reads, strict=True)],
            np.concatenate([bound, rows.b]),
        )

    def _joint_rows(
        self, read: Callable[[NDArray], NDArray], holds: Sequence[Hold]
    ) -> LinearConstraintSet:
        """The same rules at the levels, the only places these slices are read.

        A stretch is a set of levels, and its curve steps to zero past the last of them.
        """
        del holds
        at = np.sort([float(self.term._level_to_value[one]) for one in self.term._smooth_levels])
        seen = np.clip(at, *self.domain) if self.spec.extrapolation == "error" else at
        values = read(seen)
        slopes = np.diff(values, axis=0) / np.diff(at)[:, None]
        A = [np.zeros((0, values.shape[1]))]
        for kind, first, last in self.pieces:
            if kind != "flat":  # held in the basis
                order = _ORDER[kind]
                rows = _shape_rule_rows._SIGN[kind] * np.diff(slopes, n=order - 1, axis=0)
                A.append(rows[(at[:-order] >= first) & (at[order:] <= last)])
        shape = np.vstack(A)
        level, bound = self.term._level_differences(curve=values)
        return _shape_rule_rows.scaled_rows(
            np.vstack([shape, level]),
            np.concatenate([np.zeros(len(shape)), bound]),
            log=self.term._level_rules.against,
        )


class _CapRows:
    """A capped categorical's rule rows: the cap on each level's log relativity against the base.

    A slice is one number for each level, its own effect plus what its
    interactions add at the partners' values, and the base level's is zero.
    No curve is read along the term, so no corner is held.
    """

    def __init__(self, spec: Any, *_: Any) -> None:
        self.raw = spec._build_monotone_constraints_raw()
        self.n_basis = self.raw.n_params


def _refuse(name: str, spec: Any, iname: str, why: str) -> ValueError:
    return ValueError(
        f"feature {name!r}: {rules_of(spec).describe()} cannot reach the interaction "
        f"{iname!r}: {why}"
    )


def _reached(
    name: str,
    spec: Any,
    specs: Mapping[str, Any],
    interaction_specs: Mapping[str, Any],
    warn: bool,
    intervals: int,
) -> list[tuple[str, Corners]]:
    """The corners of every interaction that contains ``name``, refusing what no rows can hold.

    A spline partner's corners are its coefficients on knots cut to ``intervals``.
    """
    reached = []
    for iname, ispec in interaction_specs.items():
        if name not in ispec.parent_names:
            continue
        left, right = ispec.parent_names
        if left == right:
            raise _refuse(
                name,
                spec,
                iname,
                f"it crosses {name!r} with itself, so moving {name!r} moves both of its margins "
                "at once, and the rule's rows hold one margin's direction with the other fixed; "
                "drop the interaction, or drop .with_interactions",
            )
        other = right if left == name else left
        build = getattr(ispec, "_reach_corners", None)
        if build is None:
            raise NotImplementedError(
                f"feature {name!r}: {rules_of(spec).describe()} cannot reach the interaction "
                f"{iname!r} yet: no rows are built for a {type(ispec).__name__}; drop "
                ".with_interactions to hold the rule on the term alone"
            )
        partner: Any = specs.get(other)
        try:
            reached.append((iname, build(name, _curve(spec), partner, intervals)))
        except UnreachableError as why:
            raise _refuse(name, spec, iname, str(why)) from None
        within = reached[-1][1].within
        # An explicit ``Numeric(boundary=...)`` already declares the intended range: skip warning.
        if warn and within is not None and partner.boundary is None:
            words = f"{rules_of(spec).describe()} on {name!r} holds for "
            if not isinstance(spec, Categorical):
                warn_caller(f"{words}{ispec._held_text()}")
                continue
            warn_caller(
                f"{words}{other!r} inside its "
                f"training range [{within[0]:g}, {within[1]:g}]; each level's line continues "
                f"past it, where the rule is not held. Keep {other!r} inside that range when "
                "you predict, or state a wider range with sg.Numeric(boundary=(lo, hi))"
            )
        if warn and getattr(_curve(partner), "extrapolation", None) == "extend":
            lo, hi = _curve(partner)._lo, _curve(partner)._hi
            warn_caller(
                f"{rules_of(spec).describe()} on {name!r} holds for {other!r} inside its fitted "
                f"range [{lo:g}, {hi:g}]; with extrapolation='extend' on {other!r} the surface "
                f"continues past it and the rule is not held there. Use extrapolation='clip' on "
                f"{other!r} to keep it"
            )
    if warn and reached and getattr(_curve(spec), "extrapolation", None) == "extend":
        lo, hi = _curve(spec)._lo, _curve(spec)._hi
        # A clipped curve turns flat at the end of its range, a bend a curvature rule can refuse.
        curved = any(rule.kind in _shape_rule_rows._CURVATURE for rule in rules_of(spec))
        remedy = (
            "The guarantee ends at that range: extrapolation='clip' does not carry a convex or "
            "concave rule past it either"
            if curved
            else "Use extrapolation='clip' to keep it"
        )
        warn_caller(
            f"{rules_of(spec).describe()} on {name!r} holds inside its fitted range "
            f"[{lo:g}, {hi:g}]; with extrapolation='extend' the term and its interactions "
            f"continue past it and the rule is not held there. {remedy}"
        )
    return reached


def _solver_map(matrix: Any) -> NDArray | None:
    """A group's map from solver coordinates to its term's coefficients; ``None``, the identity."""
    return getattr(matrix, "R_inv", None)


def _without_bounds(spec: Any) -> Any:
    """Keep the original shape builder, including placed stretches and jump and kink signs."""
    shape = copy(spec)
    if _curve(spec) is spec:
        rules = rules_of(spec)._split(_BOUNDS)[1]
        set_shape_rules(shape, rules)
        if getattr(spec, "_found", None) is not None:
            shape._found = spec._found._replace(rules=rules)
        shape._slope_limits = []
    else:
        # An ordered term already carries only the shapes on its inner spline.
        shape._level_rules = spec._level_rules._split(_BOUNDS)[1]
    return shape


def attach_reaching_rows(
    specs: Mapping[str, Any],
    interaction_specs: Mapping[str, Any],
    groups: Sequence[GroupSlice],
    matrices: Sequence[Any],
    *,
    terms: Iterable[str] | None = None,
    positions: Positions = MappingProxyType({}),
    warn: bool = True,
) -> None:
    """Add, to each reaching term's rows, the same rows at every corner of its interactions.

    ``groups`` carry each term's own rows in current solver coordinates and
    ``matrices`` the groups' current maps. The reaching rows go after the
    term's own on the group that carries them, their entries on the
    interactions' groups as linked parts. Every reached interaction is checked
    first, whether or not the term has rows for the QP: a term whose rules are
    all flat stretches holds them in the interactions' bases. ``terms`` are those
    whose rows to add, all when left out, with their change points at ``positions``.
    ``warn=False`` rebuilds rows that were announced when the design was compiled.
    """
    for name in specs if terms is None else terms:
        spec = specs[name]
        if not reaches_interactions(spec):
            continue
        rules = rules_of(spec).describe()
        parents = [i.parent_names for i in interaction_specs.values() if name in i.parent_names]
        others = {other for pair in parents for other in pair} - {name}
        for other, *_ in spec._given_crossed if rules_of(spec).against else ():
            if other not in others:
                raise ValueError(
                    f"feature {name!r}: {rules} is against a model with an interaction of {name!r} "
                    f"and {other!r}, and this one has none; add it, or drop .with_interactions"
                )
        owner = next(
            (
                i
                for i, group in enumerate(groups)
                if group.feature_name == name and group.constraints is not None
            ),
            None,
        )
        if not parents:
            if warn and owner is not None:
                if not meetable(name, spec, cast(Any, groups[owner].constraints)):
                    groups[owner].constraints = None
            continue
        curve = _curve(spec)
        if isinstance(spec, Categorical):
            rows: Callable[..., Any] = _CapRows
        elif type(curve) in _RULED:
            rows = _SplineRows if curve is spec else _OrderedRows
        else:
            raise ValueError(
                f"feature {name!r}: {rules} cannot reach its interactions: "
                f"{type(curve).__name__} is not one of the package's own spline classes, and "
                "only those are known to draw a term and its interaction margins on one "
                "basis; use Spline(kind='cr'), 'ps' or 'bs', or drop .with_interactions"
            )
        kinds = {rule.kind for rule in rules_of(spec)}
        bounds = _BOUNDS & kinds
        fine = _REACH_INTERVALS if bounds else 1
        reached = _reached(name, spec, specs, interaction_specs, warn, fine)
        if any(rule.kind == "flat" and rule.change_points for rule in rules_of(spec)):
            raise ValueError(
                f"feature {name!r}: {rules}: a level stretch that reaches the term's interactions "
                "cannot end at a change point yet; type the position, or drop .with_interactions"
            )
        if owner is None:
            continue
        stages: list[tuple[list[Any], list[tuple[str, Corners]]]] = []
        against = rules_of(spec).against
        if bounds and not kinds.isdisjoint(CONSTRAINT_KINDS):
            # Direction and curvature rows at the partner's own coefficients, the cap's and the
            # step limit's at finer corners. Each finer corner is an average of the coarser ones
            # (knot insertion), so direction rows there would hold the slices more loosely, and a
            # bound that binds nowhere would move the fit.
            coarse = _reached(name, spec, specs, interaction_specs, False, 1)
            if against:  # its own rows are dropped, so no corner is left out
                coarse = [(iname, replace(each, absent=False)) for iname, each in coarse]
            stages.append(([rows(_without_bounds(spec), positions)], coarse))
        slices = [spec]
        if against:
            # Only the cap compares the two models. Keep a step limit on its original knots.
            if "max_step" in bounds:
                step = [(iname, replace(each, absent=False)) for iname, each in reached]
                stages.append(([rows(spec, positions, frozenset({"max_step"}))], step))
                bounds = bounds - {"max_step"}
            reached, slices = _beside_the_given(name, spec, specs, others, reached)
        at_corners = [rows(each, positions, bounds if stages else None) for each in slices]
        stages.append((at_corners, reached))
        _attach(stages, owner, groups, matrices)
        if warn and not meetable(name, spec, cast(Any, groups[owner].constraints)):
            groups[owner].constraints = None


def _beside_the_given(
    name: str,
    spec: Any,
    specs: Mapping[str, Any],
    others: Iterable[str],
    reached: list[tuple[str, Corners]],
) -> tuple[list[tuple[str, Corners]], list[Any]]:
    """The corners of a term whose cap is against a model, and the term against its slice at each.

    Between cuts of both models' curves along a spline partner, a slice of either is a
    polynomial in the partner's value. The corners are its Bernstein coefficients there, which
    weigh the slices of both alike (``rows_beside``).
    """
    names, (_, corners) = [iname for iname, _ in reached], reached[0]
    refuse = partial(_refuse, name, spec, names[0])
    if len({each.partner for _, each in reached}) > 1:
        raise refuse(
            "a cap against a model reaches the interactions with one other term, all of it or one "
            f"stretch; drop {' or '.join(map(repr, names))}, or drop .with_interactions"
        )
    if not spec._given_crossed:
        return [(i, replace(each, absent=False)) for i, each in reached], [spec] * corners.count
    _, along, across = zip(*spec._given_crossed)
    (other,) = others
    partner = specs[other]
    curved = partner._term_kind == "spline"
    if spec._term_kind == partner._term_kind == "categorical":
        raise refuse(
            f"a cap against a model does not reach two factors crossed; give the cap to {name!r} "
            "and to the interaction, and drop .with_interactions"
        )
    if not all(isinstance(part, GivenCurve if curved else dict) for part in across):
        raise refuse(
            f"it needs {name!r} crossed alike in both models, with a spline, an ordered term or "
            "a factor; change one, or drop .with_interactions"
        )
    if curved and corners.weights is None:
        raise refuse(
            "a level's curve is held past its last response, and a ceiling alone does not say "
            "how far below it may be; give the cap a floor, or drop .with_interactions"
        )
    rule, ends = rules_of(spec).describe(), partner.fitted_boundary if curved else ()
    across = side_by_side([round_the_circle(part, partner, rule, ends) for part in across])
    along = side_by_side([spec._given, *along])
    for column, part in ((name, along), (other, across)):
        own = by_level(specs[column], part) if isinstance(part, dict) else {}
        lacks = [each for each, logs in own.items() if np.isnan(logs).any()]
        if lacks:
            raise refuse(
                f"the model it is against has no estimate of it for {lacks} of {column!r}; give "
                "both models the same levels, or drop .with_interactions"
            )
    if curved:
        read, knots, degree = cast(Any, corners.weights)
        lo, hi = partner.fitted_boundary
        moved, weights = _shape_rule_rows.rows_beside(read, knots, degree, lo, hi, across, 1)
    else:
        across = by_level(partner, across)
        weights = np.array([across[level] for level in _levels(partner)])
        moved = np.eye(corners.count)[-len(weights) :]
    if curved or len(weights) < corners.count:  # a corner may stand for none of them
        reached = [(iname, _moved(each, moved[:, -each.count :])) for iname, each in reached]
    reached = [(iname, replace(each, absent=False)) for iname, each in reached]
    return reached, [given_slice(spec, along, [1.0, *row]) for row in weights]


def _moved(corners: Corners, moved: NDArray) -> Corners:
    """The corners that are the weighted averages ``moved`` of ``corners``."""

    def maps(group: GroupSlice) -> tuple[NDArray, NDArray]:
        bears, to_gamma = cast(Any, corners.maps(group))
        return np.arange(len(moved)), np.tensordot(moved[:, bears], to_gamma, 1)

    held = {at: hold for hold in corners.held.values() for at in range(len(moved))}
    return replace(corners, count=len(moved), maps=maps, held=held)


class _Part(NamedTuple):
    """One group of a reached interaction: where it sits in the stacked rows, and its corners."""

    group: int  # its position among the design's groups
    columns: slice  # its columns in the stacked rows
    interaction: int  # its interaction's position among those reached
    axis: int  # the partner its corners are read at
    where: NDArray  # corner -> its matrix in ``to_gamma``, -1 where the group does not enter
    to_gamma: NDArray  # one matrix per corner entered, from solver coefficients to ``Gamma``


def _read_together(corners: Sequence[Corners], grid: NDArray) -> NDArray:
    """Which combinations of corners some value of the one column they are read at weighs.

    ``grid`` has a row for each of ``corners`` and a column for each combination.
    """
    spans = [each.spans for each in corners if each.spans is not None]
    # Spans that share a value share one of their ends; an open end is past every other.
    values = np.unique(np.nan_to_num([end for each in spans for end in (*each.start, *each.stop)]))
    weighed = np.ones((len(values), grid.shape[1]), dtype=bool)
    for each, picked in zip(spans, grid, strict=True):
        within = (each.start <= values[:, None]) & (values[:, None] <= each.stop)
        weighs = np.zeros((len(values), each.corner.max() + 1), dtype=bool)
        np.logical_or.at(weighs, (slice(None), each.corner), within)
        weighed &= weighs[:, picked]
    return weighed.any(axis=0)


class _Layout(NamedTuple):
    """The stacked rows' columns: the owner's with its points', then each reached group's."""

    own: slice
    own_map: NDArray | None  # the owner's columns from solver coordinates; ``None``, the identity
    groups: Mapping[int, slice]  # a reached group's position among the design's -> its columns
    width: int


def _attach(
    stages: Sequence[tuple[Sequence[Any], Sequence[tuple[str, Corners]]]],
    owner: int,
    groups: Sequence[GroupSlice],
    matrices: Sequence[Any],
) -> None:
    """Stack rules at every combination of the reached interactions' corners onto their owner.

    Each stage pairs the owner's rows with the corners they are stated at. The rows are one
    ``_SplineRows``, ``_OrderedRows`` or ``_CapRows``, or one for each corner, against a model's
    slice there. Those hold the term's own curve too, as a slice or an average of them, and its
    own rows, against another, are dropped. Every stage reaches the same interactions.
    """
    own_rows = groups[owner].constraints
    assert own_rows is not None
    if any(len(at_corners) > 1 for at_corners, _ in stages):
        none = tuple((block, part[:0]) for block, part in own_rows.linked)
        bends = None if own_rows.bends is None else own_rows.bends[:0]
        own_rows = replace(own_rows, A=own_rows.A[:0], b=own_rows.b[:0], linked=none, bends=bends)
    own_map, size = _solver_map(matrices[owner]), groups[owner].size
    # The term's points, in every slice alike, sit beside its own columns.
    entries: list[tuple[str, slice]] = []
    width = size
    for block, part in own_rows.linked:
        entries.append((block, slice(width, width + part.shape[1])))
        width += part.shape[1]
    own_columns = slice(0, width)
    if own_map is not None and entries:
        own_map = block_diag(own_map, np.eye(width - size))
    placed: dict[int, slice] = {}
    for iname, _ in stages[0][1]:
        for i, group in enumerate(groups):
            if group.feature_name == iname:
                placed[i] = slice(width, width + group.size)
                entries.append((group.name, placed[i]))
                width = placed[i].stop
    layout = _Layout(own_columns, own_map, placed, width)
    blocks: list[NDArray] = []
    bounds: list[NDArray] = []
    read: list[NDArray] = []
    for at_corners, reached in stages:
        rows, bound = _at_every_corner(at_corners, reached, groups, matrices, layout)
        blocks += rows
        bounds += bound
        read += [np.zeros(len(block), dtype=bool) for block in rows]
        # The first block is the rule's own rows at each corner, which read what they read.
        own = at_corners[0].raw.bends
        if own is not None and len(own):
            read[-len(rows)] = np.tile(own, len(rows[0]) // len(own))

    reaching = np.vstack(blocks)
    b = np.concatenate([own_rows.b, *bounds])
    before = {name: np.zeros((len(own_rows.b), at.stop - at.start)) for name, at in entries}
    before.update(own_rows.linked)
    groups[owner].constraints = replace(
        own_rows,
        A=np.vstack([own_rows.A, reaching[:, :size]]),
        b=np.where(b > 0.0, b, np.minimum(b, -_CLEARANCE)),
        linked=tuple((name, np.vstack([before[name], reaching[:, at]])) for name, at in entries),
        bends=None if own_rows.bends is None else np.concatenate([own_rows.bends, *read]),
    )


def _at_every_corner(
    at_corners: Sequence[Any],
    reached: Sequence[tuple[str, Corners]],
    groups: Sequence[GroupSlice],
    matrices: Sequence[Any],
    layout: _Layout,
) -> tuple[list[NDArray], list[NDArray]]:
    """The rows ``at_corners`` at every combination of the ``reached`` corners, and their bounds."""
    rule, against = at_corners[0], len(at_corners) > 1
    partners = list(dict.fromkeys(corners.partner for _, corners in reached))
    axes = [partners.index(corners.partner) for _, corners in reached]
    weighed = [reached[axes.index(axis)][1] for axis in range(len(partners))]
    counts = [corners.count for corners in weighed]
    grid = np.indices(counts).reshape(len(counts), -1)
    # The combination with every interaction left out is the term on its own: its own rows.
    if all(corners.absent for _, corners in reached):
        grid = grid[:, 1:]
    by_column: dict[Hashable, list[int]] = {}
    for axis, corners in enumerate(weighed):
        if corners.spans is not None:
            by_column.setdefault(corners.spans.column, []).append(axis)
    for shared in by_column.values():
        if len(shared) > 1:
            grid = grid[:, _read_together([weighed[axis] for axis in shared], grid[shared])]

    parts: list[_Part] = []
    for at, (iname, corners) in enumerate(reached):
        for i, group in enumerate(groups):
            if group.feature_name != iname:
                continue
            bears, to_gamma = corners.maps(group)
            current = _solver_map(matrices[i])
            if to_gamma is None:
                to_gamma = (np.eye(rule.n_basis) if current is None else current)[None]
            elif current is not None:
                to_gamma = to_gamma @ current
            where = np.full(corners.count, -1)
            where[bears] = np.arange(len(bears))
            parts.append(_Part(i, layout.groups[i], at, axes[at], where, to_gamma))

    def stack(combos: NDArray, own: NDArray, held: Mapping[int, NDArray]) -> NDArray:
        """Rows ``own`` at each of ``combos``: on the owner, and on every group at its corner.

        ``held`` gives an interaction whose corner is held its own rows in place of ``own``.
        """
        rows = np.zeros((combos.shape[1], len(own), layout.width))
        rows[:, :, layout.own] = own if layout.own_map is None else own @ layout.own_map
        for part in parts:
            picked = part.where[combos[part.axis]]
            enters = picked >= 0
            if enters.any():
                curve = held.get(part.interaction, own[:, : rule.n_basis])
                rows[enters, :, part.columns] = curve @ part.to_gamma[picked[enters]]
        return rows.reshape(-1, layout.width)

    holds = {
        (at, corner): hold
        for at, (_, corners) in enumerate(reached)
        for corner, hold in corners.held.items()
    }
    # A held corner that is the only one read at its partner's value, and can be left out.
    alone = [corners.absent and axes.count(axis) == 1 for (_, corners), axis in zip(reached, axes)]
    is_held = np.full(grid.shape[1], against)
    for at, corner in holds:
        is_held |= grid[axes[at]] == corner
    blocks = [stack(grid[:, ~is_held], rule.raw.A, {})]
    bounds = [np.tile(rule.raw.b, int(np.count_nonzero(~is_held)))]
    stated: dict[tuple, Any] = {}  # combinations that differ elsewhere share their rows
    for combo in grid[:, is_held].T:
        now = tuple(pair for pair in enumerate(combo[axes]) if pair in holds)
        here, key = (at_corners[combo[0]], combo[0]) if against else (rule, now)
        if key not in stated:
            held = [holds[pair] for pair in now], [alone[at] for at, _ in now]
            stated[key] = here.slice_rows(*held) if now else (here.raw.A, [], here.raw.b)
        own, moved, bound = stated[key]
        parts_moved = {at: part for (at, _), part in zip(now, moved, strict=True)}
        blocks.append(stack(combo[:, None], own, parts_moved))
        bounds.append(bound)
    for (at, corner), hold in holds.items():
        bend = rule.bend_rows(hold)
        rows = np.zeros((len(bend), layout.width))
        for part in parts:
            if part.interaction == at and part.where[corner] >= 0:
                rows[:, part.columns] = bend @ part.to_gamma[part.where[corner]]
        blocks.append(rows)
        bounds.append(np.zeros(len(bend)))
    return blocks, bounds


__all__ = [
    "Corners",
    "Hold",
    "UnreachableError",
    "attach_reaching_rows",
    "ordered_partner",
    "partner_refusal",
    "spline_partner",
]
