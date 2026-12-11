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
interaction left out (``spline_partner``).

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

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from superglm._warn import warn_caller
from superglm.features import _shape_rule_rows
from superglm.features._spline_subclass_ops import has_natural_ends, placed_rules
from superglm.features._stretch import stretch_words
from superglm.features.categorical import Categorical
from superglm.features.constraint import CONSTRAINT_KINDS, reaches_interactions, rules_of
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


class UnreachableError(ValueError):
    """Why an interaction cannot take a term's reaching rule, ending with what to change."""


class Hold(NamedTuple):
    """A corner whose curve is read at the term's value held to ``[lo, hi]``.

    ``mean`` is the term's raw basis averaged over the training rows at their
    held values: what a cap subtracts from this corner's curve.
    """

    lo: float
    hi: float
    mean: NDArray | None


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
    corners whose curve is read at a held value of the term. ``within`` is the
    partner's range the corners span, given where the interaction runs on past it,
    and ``spans`` where on a spline partner's column each corner carries weight.
    """

    partner: Hashable
    count: int
    absent: bool
    maps: Callable[[GroupSlice], tuple[NDArray, NDArray | None]]
    held: Mapping[int, Hold] = field(default_factory=dict)
    within: tuple[float, float] | None = None
    spans: Spans | None = None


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
    if inside is not None:
        # On the stretch the weights are the spline's, non-negative and summing to one. Outside
        # they are zero, and a held curve tapered to the stretch's end has a share of them. They
        # sum to at most one everywhere, so what is missing is the weight of one more corner,
        # the interaction left out: the rule at the corners holds on both sides of each end.
        # A fade holds the ``degree`` coefficients at its end at zero: that same corner.
        lo, hi, levels = inside
        kept = np.ones(n_basis, dtype=bool)
        if not levels:
            kept[:degree] = np.isinf(lo)
            kept[n_basis - degree :] &= np.isinf(hi)
        reads = reads[kept]
        corner = np.append(np.where(kept, np.cumsum(kept), 0), [0, 0])
        start = np.append(np.maximum(start, lo), [-np.inf, hi])
        stop = np.append(np.minimum(stop, hi), [lo, np.inf])
    return reads, dict(
        partner=("spline", column, degree, knots.tobytes(), inside),
        count=len(reads) + (inside is not None),
        absent=inside is not None,
        spans=None if held else Spans(column, corner, start, stop),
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


class _SplineRows:
    """A spline term's rule rows, on a slice whose interaction curves may be held.

    Without a hold the rows (``raw``) are the term's own, a cap's read on fewer
    knot intervals, stated at ``c + sum Gamma``. A held corner's curve is
    ``B(clip(x)) @ Gamma``: it moves with the term on ``[lo, hi]`` only and is
    constant beyond, so the slice is the term's basis on ``c`` plus the corners
    that move where they move, and constants. ``slice_rows`` states the rules
    on that curve.
    """

    def __init__(self, spec: Any, raw: LinearConstraintSet | None = None) -> None:
        self.raw = spec._build_monotone_constraints_raw() if raw is None else raw
        self.spec = spec
        self.knots, self.degree = np.asarray(spec._knots, dtype=np.float64), spec.degree
        self.n_basis = len(self.knots) - self.degree - 1
        self.domain = (float(spec._lo), float(spec._hi))
        self.natural = has_natural_ends(spec)
        kind = spec.constraint_kind
        if kind in CONSTRAINT_KINDS:
            self.pieces, self.limits = [(kind, *self.domain)], []
        else:
            self.pieces, self.limits = placed_rules(spec)
        rules = rules_of(spec)
        cap = next((rule for rule in rules if rule.kind == "cap"), None)
        self.cap = None if cap is None else cap._log_bounds
        self.mean = spec._training_basis_mean
        self.monotone = any(
            rule.kind in ("increasing", "decreasing") and rule.stretch == (None, None)
            for rule in rules
        )
        if self.cap is not None:
            own, _, bound = self.slice_rows([], [])
            self.raw = LinearConstraintSet(A=own, b=bound)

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
        blocks = []
        for values, reads in cells:
            own = values - self.mean
            scale = np.max(np.abs(own), axis=1, keepdims=True)
            parts = [own, *(read - hold.mean for read, hold in zip(reads, holds, strict=True))]
            signed = [np.vstack([part, -part]) / np.vstack([scale, scale]) for part in parts]
            bound = np.repeat([log_lo, -log_hi], len(own)) / np.tile(scale[:, 0], 2)
            own, *moved = (part[bound > -np.inf] for part in signed)
            blocks.append((own, moved, bound[bound > -np.inf]))
        return blocks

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
        rows = [
            sign * _shape_rule_rows._SIGN[kind] * self._slope(end)
            for kind, s, e in self.pieces
            if kind in _shape_rule_rows._CURVATURE
            for end, sign in ((a, 1.0), (b, -1.0))
            if s < end < e and not any(u <= end <= v for u, v in flat)
        ]
        return np.vstack([np.zeros((0, self.n_basis)), *rows])

    def _slope(self, x: float) -> NDArray:
        row = _shape_rule_rows.derivative_value_row(self.knots, self.degree, x, 1)
        return row / np.max(np.abs(row))


class _OrderedRows(_SplineRows):
    """An ordered term's rule rows: its curve's shape rows, then its cap and step limit.

    The cap and the step limit compare a slice at two levels. A held corner's
    curve is read at each level's held value, so ``slice_rows`` states them on
    the levels as they are scored: the cap on the base and the other level,
    the step limit on both adjacent levels.
    """

    def __init__(self, term: Any) -> None:
        super().__init__(term._basis_spline, term._build_monotone_constraints_raw())
        self.term = term

    def slice_rows(
        self, holds: Sequence[Hold], alone: Sequence[bool]
    ) -> tuple[NDArray, list[NDArray], NDArray]:
        own, moved, bound = super().slice_rows(holds, alone)
        if not self.term._level_rules:
            return own, moved, bound
        level, at = self.term._level_differences()
        reads = [self.term._level_differences((hold.lo, hold.hi))[0] for hold in holds]
        scale = np.max(np.abs([level, *reads]), axis=(0, 2))
        keep = scale > 0.0
        level, *reads = (part[keep] / scale[keep, None] for part in (level, *reads))
        return (
            np.vstack([own, level]),
            [np.vstack(pair) for pair in zip(moved, reads, strict=True)],
            np.concatenate([bound, at[keep] / scale[keep]]),
        )


class _CapRows:
    """A capped categorical's rule rows: the cap on each level's log relativity against the base.

    A slice is one number for each level, its own effect plus what its
    interactions add at the partners' values, and the base level's is zero.
    No curve is read along the term, so no corner is held.
    """

    def __init__(self, spec: Any) -> None:
        self.raw = spec._build_monotone_constraints_raw()
        self.n_basis = self.raw.n_params


def _refuse(name: str, spec: Any, iname: str, why: str) -> ValueError:
    return ValueError(
        f"feature {name!r}: {rules_of(spec).describe()} cannot reach the interaction "
        f"{iname!r}: {why}"
    )


def _reached(
    name: str, spec: Any, specs: Mapping[str, Any], interaction_specs: Mapping[str, Any], warn: bool
) -> list[tuple[str, Corners]]:
    """The corners of every interaction that contains ``name``, refusing what no rows can hold."""
    reached = []
    bounded = any(rule.kind in ("cap", "max_step") for rule in rules_of(spec))
    intervals = _REACH_INTERVALS if bounded else 1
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
        stretch = getattr(ispec, "_stretch", (None, None))[ispec.parent_names.index(name)]
        if stretch is not None:
            raise _refuse(
                name,
                spec,
                iname,
                f"it is on a stretch of {name!r} itself, {stretch_words(*stretch)}, where its "
                "curve has knots of its own, and the rule needs the interaction on the term's "
                f"knots; declare the interaction on the whole of {name!r}, or drop "
                ".with_interactions",
            )
        build = getattr(ispec, "_reach_corners", None)
        if build is None:
            raise NotImplementedError(
                f"feature {name!r}: {rules_of(spec).describe()} cannot reach the interaction "
                f"{iname!r} yet: no rows are built for a {type(ispec).__name__}; drop "
                ".with_interactions to hold the rule on the term alone"
            )
        partner = specs.get(other)
        try:
            reached.append((iname, build(name, _curve(spec), partner, intervals)))
        except UnreachableError as why:
            raise _refuse(name, spec, iname, str(why)) from None
        within = reached[-1][1].within
        if warn and within is not None:
            warn_caller(
                f"{rules_of(spec).describe()} on {name!r} holds for {other!r} inside its "
                f"training range [{within[0]:g}, {within[1]:g}]; each level's line continues "
                f"past it, where the rule is not held. Keep {other!r} inside that range when "
                "you predict"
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


def attach_reaching_rows(
    specs: Mapping[str, Any],
    interaction_specs: Mapping[str, Any],
    groups: Sequence[GroupSlice],
    matrices: Sequence[Any],
    *,
    warn: bool = True,
) -> None:
    """Add, to each reaching term's rows, the same rows at every corner of its interactions.

    ``groups`` carry each term's own rows in current solver coordinates and
    ``matrices`` the groups' current maps. The reaching rows go after the
    term's own on the group that carries them, their entries on the
    interactions' groups as linked parts. Every reached interaction is checked
    first, whether or not the term has rows for the QP: a term whose rules are
    all flat stretches holds them in the interactions' bases. ``warn=False``
    rebuilds rows that were announced when the design was compiled.
    """
    for name, spec in specs.items():
        if not reaches_interactions(spec):
            continue
        if not any(name in ispec.parent_names for ispec in interaction_specs.values()):
            continue
        rules = rules_of(spec).describe()
        curve = _curve(spec)
        if isinstance(spec, Categorical):
            rows: Callable[[Any], Any] = _CapRows
        elif type(curve) in _RULED:
            rows = _SplineRows if curve is spec else _OrderedRows
        else:
            raise ValueError(
                f"feature {name!r}: {rules} cannot reach its interactions: "
                f"{type(curve).__name__} is not one of the package's own spline classes, and "
                "only those are known to draw a term and its interaction margins on one "
                "basis; use Spline(kind='cr'), 'ps' or 'bs', or drop .with_interactions"
            )
        reached = _reached(name, spec, specs, interaction_specs, warn)
        owner = next(
            (
                i
                for i, group in enumerate(groups)
                if group.feature_name == name and group.constraints is not None
            ),
            None,
        )
        if owner is not None:
            _attach(rows(spec), owner, reached, groups, matrices)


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


def _attach(
    rule: Any,
    owner: int,
    reached: Sequence[tuple[str, Corners]],
    groups: Sequence[GroupSlice],
    matrices: Sequence[Any],
) -> None:
    """Stack ``rule`` at every combination of the reached interactions' corners onto its owner.

    ``rule`` is the owner's rows: ``_SplineRows``, ``_OrderedRows`` or ``_CapRows``.
    """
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

    own_map = _solver_map(matrices[owner])
    own_columns = slice(0, groups[owner].size)
    width = own_columns.stop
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
            columns = slice(width, width + group.size)
            parts.append(_Part(i, columns, at, axes[at], where, to_gamma))
            width = columns.stop

    def stack(combos: NDArray, own: NDArray, held: Mapping[int, NDArray]) -> NDArray:
        """Rows ``own`` at each of ``combos``: on the owner, and on every group at its corner.

        ``held`` gives an interaction whose corner is held its own rows in place of ``own``.
        """
        rows = np.zeros((combos.shape[1], len(own), width))
        rows[:, :, own_columns] = own if own_map is None else own @ own_map
        for part in parts:
            picked = part.where[combos[part.axis]]
            enters = picked >= 0
            rows[enters, :, part.columns] = (
                held.get(part.interaction, own) @ part.to_gamma[picked[enters]]
            )
        return rows.reshape(-1, width)

    holds = {
        (at, corner): hold
        for at, (_, corners) in enumerate(reached)
        for corner, hold in corners.held.items()
    }
    # A held corner that is the only one read at its partner's value, and can be left out.
    alone = [corners.absent and axes.count(axis) == 1 for (_, corners), axis in zip(reached, axes)]
    is_held = np.zeros(grid.shape[1], dtype=bool)
    for at, corner in holds:
        is_held |= grid[axes[at]] == corner
    blocks = [stack(grid[:, ~is_held], rule.raw.A, {})]
    bounds = [np.tile(rule.raw.b, int(np.count_nonzero(~is_held)))]
    for combo in grid[:, is_held].T:
        now = [at for at, axis in enumerate(axes) if (at, combo[axis]) in holds]
        own, moved, bound = rule.slice_rows(
            [holds[(at, combo[axes[at]])] for at in now], [alone[at] for at in now]
        )
        blocks.append(stack(combo[:, None], own, dict(zip(now, moved, strict=True))))
        bounds.append(bound)
    for (at, corner), hold in holds.items():
        bend = rule.bend_rows(hold)
        rows = np.zeros((len(bend), width))
        for part in parts:
            if part.interaction == at and part.where[corner] >= 0:
                rows[:, part.columns] = bend @ part.to_gamma[part.where[corner]]
        blocks.append(rows)
        bounds.append(np.zeros(len(bend)))

    own_rows = groups[owner].constraints
    assert own_rows is not None
    reaching = np.vstack(blocks)
    b = np.concatenate([own_rows.b, *bounds])
    before = own_rows.n_constraints
    groups[owner].constraints = LinearConstraintSet(
        A=np.vstack([own_rows.A, reaching[:, own_columns]]),
        b=np.where(b > 0.0, b, np.minimum(b, -_CLEARANCE)),
        linked=tuple(
            (
                groups[part.group].name,
                np.vstack(
                    [
                        np.zeros((before, part.columns.stop - part.columns.start)),
                        reaching[:, part.columns],
                    ]
                ),
            )
            for part in parts
        ),
    )


__all__ = [
    "Corners",
    "Hold",
    "UnreachableError",
    "attach_reaching_rows",
    "ordered_partner",
    "partner_refusal",
    "spline_partner",
]
