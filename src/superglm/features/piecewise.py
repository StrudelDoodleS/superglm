"""Piecewise-linear feature: a hat basis on stated breakpoints.

Continuous but deliberately not smooth.  Free joins are already a binned
``Categorical`` and smooth joins are already a ``Spline``; this occupies the one
remaining cell of that lattice.  Every coefficient is the log-relativity of a
knot against the base knot, so the summary row, the editor handle and the
workbook cell are the same number.

Hosted inside an ``OrderedCategorical`` (``basis=Piecewise(...)``) the same
term runs on the LEVEL axis: breaks may be stated as band names, and
``degrees=`` states a per-segment polynomial degree -- the classical grafted /
segmented polynomial (Fuller 1969; Gallant & Fuller 1973, JASA 68:144-147)
with the degree-0 plateau tail of Anderson & Nelson (1975, Biometrics
31:303-318).  On the numeric axis both stay refused: the exported workbook is
exact under linear interpolation only at degree 1, and band names have no
numeric meaning.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from superglm._row_arrays import as_numbers, typed_end
from superglm._warn import quiet_warnings, warn_feature
from superglm.features._shape_rule_rows import scaled_rows
from superglm.features._spline_config import EXTRAPOLATIONS, _normalize_constraint
from superglm.features._spline_knots import weighted_quantile_knots
from superglm.features.change_point import ChangePoint, Found
from superglm.features.constraint import (
    _CURVATURE_KINDS,
    ConstraintRules,
    ConstraintSpec,
    RuledTerm,
    rules_of,
)
from superglm.features.hand_drawn import cuts_of, with_drawn
from superglm.features.missing import (
    Blank,
    curve_alone,
    numbers_of,
    off_stretches,
    option_text,
    own_columns,
    rows_at,
    set_option,
    with_level,
)
from superglm.features.points import Point, columns, to_find
from superglm.types import GroupInfo, LinearConstraintSet

# Placement rules for int-mode ``breaks``, kept as a frozenset so a second rule
# can land without an API change.  Only weighted quantiles are used: the case for
# k-means binning (Labovich 2025, arXiv:2505.12460) does not address weighted
# quantiles, the only kind an exposure-weighted tariff computes.
_STRATEGIES = frozenset({"quantile"})

# A segment carrying less than this fraction of the total weight warns (rule
# 11).  This is a data-support diagnostic: the hat basis stays well conditioned
# under any knot placement, but X'WX degrades on a starved segment.
_SMALL_SEGMENT_WEIGHT_FRACTION = 0.005

# Rule-10 rank probe routing.  Up to this many distinct x values the probe is an
# SVD on the weighted factor sqrt(W)H; above it, the (J+2)x(J+2) weighted Gram
# accumulated by bincount.  Module globals so a test can lower the ceiling and
# reach the Gram arm.
_RANK_PROBE_MAX_FACTOR_ROWS = 10_000
_GRAM_CHUNK_ROWS = 1 << 20
_GRAM_PROBE_RELATIVE_TOL = 1e-8


def _finite_x(x: NDArray) -> NDArray[np.float64]:
    """Coerce *x* to a flat float64 array, rejecting NaN and inf (rule 1)."""
    values = np.asarray(x, dtype=np.float64).ravel()
    if not np.all(np.isfinite(values)):
        n_nan = int(np.count_nonzero(np.isnan(values)))
        n_inf = int(values.size - n_nan - np.count_nonzero(np.isfinite(values)))
        raise ValueError(
            f"Piecewise requires finite x, got {n_nan} NaN and {n_inf} infinite value(s)."
        )
    return values


def _conforming_weights(
    sample_weight: NDArray | None,
    n_rows: int,
) -> NDArray[np.float64]:
    """Return per-row weights as float64, defaulting to ones (part of rule 1).

    Mirrors ``_spline_knots.knot_geometry_data``: a negative or non-finite
    frequency weight is refused here rather than surfacing as a NaN in the rule-10
    rank probe.  Zero weights are legal and excluded from learned geometry.
    """
    if sample_weight is None:
        return np.ones(n_rows, dtype=np.float64)
    weights = np.asarray(sample_weight, dtype=np.float64).ravel()
    if weights.size != n_rows:
        raise ValueError(f"sample_weight must have length {n_rows}, got {weights.size}.")
    if not np.all(np.isfinite(weights)):
        n_bad = int(np.count_nonzero(~np.isfinite(weights)))
        raise ValueError(
            f"Piecewise requires finite sample_weight, got {n_bad} non-finite value(s)."
        )
    if np.any(weights < 0.0):
        n_neg = int(np.count_nonzero(weights < 0.0))
        raise ValueError(
            f"Piecewise requires non-negative sample_weight, got {n_neg} negative "
            "value(s). A frequency weight counts replicated rows, so a negative "
            "count has no meaning here."
        )
    if not np.any(weights > 0.0):
        raise ValueError(
            "Piecewise requires at least one row with positive sample_weight: an "
            "all-zero weight vector represents no replicated rows at all, so there "
            "is no data to place knots on."
        )
    return weights


def _format_values(values: NDArray) -> str:
    """Render an array of knot or weight values for an error message."""
    return "[" + ", ".join(f"{float(v):.10g}" for v in np.asarray(values).ravel()) + "]"


def _breaks_contain_names(breaks: Any) -> bool:
    """Whether a breaks sequence states any break as a level name."""
    if isinstance(breaks, int | np.integer):
        return False
    return any(isinstance(entry, str) for entry in breaks)


def _validate_degrees(degrees: Sequence[int] | None, breaks: Any) -> tuple[int, ...] | None:
    """Validate a ``degrees=`` declaration at construction time."""
    if degrees is None:
        return None
    if isinstance(breaks, int | np.integer):
        raise ValueError(
            "Piecewise degrees= requires stated breaks: degrees are per-segment "
            "statements, and int-mode breaks are placed from the data, so there "
            "are no stated segments to attach them to."
        )
    items = list(degrees)
    if len(list(breaks)) == 0:
        # Refuse early: build()'s rule 2 would advise "use Numeric() instead", wrong for
        # degrees=, whose single global polynomial segment is a Polynomial.
        raise ValueError(
            "Piecewise(breaks=[], degrees=...) states one global polynomial "
            "segment with no breaks, which is a Polynomial: use "
            "Polynomial(degree=d) on a numeric axis, or "
            "OrderedCategorical(basis=Polynomial(...)) on a band axis."
        )
    n_segments = len(list(breaks)) + 1
    if len(items) != n_segments:
        raise ValueError(
            f"Piecewise degrees= must state one degree per segment: "
            f"{len(list(breaks))} break(s) make {n_segments} segments, got "
            f"{len(items)} degree(s)."
        )
    cleaned: list[int] = []
    for d in items:
        if isinstance(d, bool) or not isinstance(d, int | np.integer):
            raise ValueError(f"Piecewise degrees must be integers >= 0, got {d!r}")
        if d < 0:
            raise ValueError(f"Piecewise degrees must be >= 0, got {int(d)}")
        cleaned.append(int(d))
    if all(d == 0 for d in cleaned):
        raise ValueError(
            "Piecewise degrees are all 0: every segment flat is a constant, "
            "which the model intercept already carries. State at least one "
            "non-flat segment, or drop the term."
        )
    adjacent_flat = [i for i in range(len(cleaned) - 1) if cleaned[i] == 0 and cleaned[i + 1] == 0]
    if adjacent_flat:
        i = adjacent_flat[0]
        raise ValueError(
            f"Piecewise degrees {cleaned} state consecutive flat segments "
            f"({i} and {i + 1}): value continuity makes them one plateau, so the "
            "break between them states no kink. Remove that break, or give one "
            "side a degree."
        )
    return tuple(cleaned)


@dataclass(frozen=True)
class StructuralContrastRow:
    """One reported structural contrast of a (possibly segmented) piecewise term.

    ``kind == "slope_change"`` carries a contrast vector over the retained
    columns whose value is the change of slope at the stated break --
    the truncated-power coefficient of the fixed-knot spline parameterization,
    whose t/Wald row is ordinary linear-model inference (Smith 1979,
    Am. Statist. 33(2):57-62; the known-changeover case is Sprent 1961).

    ``kind == "curvature"`` carries the retained column indices of one
    segment's within-segment curvature freedoms (degree >= 2), tested jointly:
    "is this stretch actually curved?".  Under C0 seams these are the only
    honest per-segment questions -- the segments are coupled, so per-segment
    orthogonal per-power z-statistics do not exist in this design.
    """

    kind: str  # "slope_change" | "curvature"
    # Knot index of the break (slope_change) or segment index (curvature).
    index: int
    contrast: NDArray[np.float64] | None = None
    column_indices: tuple[int, ...] = ()


class Piecewise(RuledTerm):
    """Continuous piecewise-linear feature on stated breakpoints.

    Given ``J`` breakpoints the knot vector is ``[lower, *breaks, upper]`` (``J + 2``
    knots) and the basis is the degree-1 B-spline (hat) basis on those knots,
    evaluated directly so the outer segments extend linearly past the boundary
    knots.  The hat at a base knot ``t_r`` is dropped for identifiability against
    the intercept, so the group has ``J + 1`` columns and each retained
    coefficient is ``v_j = f(t_j) - f(t_r)``, the log relativity at knot ``j``.

    Parameters
    ----------
    breaks : sequence of float, or int
        The breakpoints.  A sequence states where the kinks are, and one that is a
        :func:`~superglm.change_point` is found by the fit.  An int places
        that many at exposure-weighted quantiles of *x*, snapped to observed
        values (for exploration, not a filed tariff); heaped data can collapse tied
        quantiles, so fewer may be realised, with a warning.  As the ``basis=`` of
        an :class:`OrderedCategorical` the breaks may be band names
        (``breaks=["Mi060", "Mi066"]``), resolved to level positions when the
        ordered term is constructed; string breaks refuse at ``build()`` on the
        numeric axis.
    degrees : sequence of int, optional
        One polynomial degree per segment (``len(breaks) + 1`` entries), default
        all 1.  ``0`` is a flat segment (plateau tail); ``2`` and above add
        within-segment curvature.  Seams stay value-continuous (Gallant & Fuller
        1973; Anderson & Nelson 1975).  Legal only as the ``basis=`` of an
        :class:`OrderedCategorical`, where the export is one row per band; a
        numeric-axis build with any degree != 1 refuses.  Requires stated breaks.
    constraint : ConstraintSpec or ConstraintRules, optional
        Fit-time shape rules on the line, such as
        ``Constraint.fit.increasing.above(60) & Constraint.fit.cap(0.8, 2.0)``:
        ``increasing``, ``decreasing``, ``convex``, ``concave``, ``flat``, ``cap``
        and ``max_step(..., per=)``.  A stretch ends at knots, a found break
        among them, and a cap is measured from the base knot.  The rules hold exactly.
    base : float or {'most_exposed', 'first'}
        Reference knot, mirroring ``Categorical``.  ``'most_exposed'`` picks the
        knot carrying the largest hat-carried mass under the fit weights (the
        most rows when no ``sample_weight`` is given).  A float must equal
        exactly one knot.  The resolved base is sticky across ``build()`` calls
        (``_base_knot``), so after a refit whose knot set changed,
        ``base='first'`` can remain on a surviving interior knot.
    strategy : {'quantile'}
        Placement rule, consulted only when *breaks* is an int.
    lower, upper : float, optional
        Pin the outermost knots; default ``min(x)`` / ``max(x)``.  Pinning wider
        than the data states a rated range the tariff must cover.  Pinning
        narrower is allowed; rows outside ``[lower, upper]`` follow
        ``extrapolation``: under ``"clip"`` they group onto the boundary knots
        (the tail-grouping idiom), under ``"extend"`` they load the linear
        tails, whose leverage lands on the two boundary slopes, and under
        ``"error"`` the build refuses.
    extrapolation : {'clip', 'extend', 'error'}
        Behaviour outside ``[lower, upper]``, mirroring ``Spline``.  ``"clip"``
        (default) holds the boundary knot's value, so ``Piecewise(breaks, upper=u)``
        fits identically to ``x.clip(max=u)``; ``"extend"`` continues the boundary
        segments at their slopes; ``"error"`` raises.  The policy binds at
        ``build()`` as well as at prediction.
    missing : {"error", "level", "average"}, default "error"
        How to handle blank values (``NaN``, ``None``, pandas ``NA``, Polars
        ``null``) in this column. ``"error"`` refuses them. ``"level"`` gives
        blank rows an unpenalised number of their own, measured from the base
        knot. ``"average"`` gives them no level and reads the term's average.

    Notes
    -----
    Outside ``[t_0, t_{J+1}]`` the term follows ``extrapolation``; the default
    mirrors this library's splines and holds the boundary knot's value flat.
    Under ``"extend"`` the exported table prints the two boundary slopes, so the
    rule outside the tabulated range is reproducible by hand, and the exported
    workbook states whichever rule is in force.

    In the editor the term gets one control handle per knot (the handle is the
    coefficient).  The editor's hard cap of 24 handles still applies, so a term
    with more knots displays a subsample and the rest cannot be dragged.
    """

    # What the term is, and the weights its build learns from
    # (``_predictor_compiler._Build.weight``). Breaks and centring follow the model geometry.
    _term_kind = "piecewise"
    _build_weight = "geometry"
    # Blank-value policy and the built term's blank-row state (``features.missing``).
    missing: Literal["error", "level", "average"] = "error"
    _blank: Blank | None = None

    # Opt out of the editor's 12-handle default (see `editor/controls.py`): every
    # column is a reported coefficient with a knot to sit on.
    _editor_wants_all_handles = True

    # What the search for a change point reads of any term: the breaks the fit finds, where it
    # has found them, and that no level stretch is in the basis.
    _points: tuple[Point, ...] = ()
    _found: Found | None = None
    _always_level = ConstraintRules(())
    _support: tuple[NDArray, NDArray]

    def __init__(
        self,
        breaks: Sequence[float | str | ChangePoint] | int,
        *,
        base: float | Literal["most_exposed", "first"] | str = "most_exposed",
        strategy: Literal["quantile"] = "quantile",
        lower: float | None = None,
        upper: float | None = None,
        extrapolation: Literal["clip", "extend", "error"] = "clip",
        degrees: Sequence[int] | None = None,
        constraint: ConstraintSpec | ConstraintRules | None = None,
        missing: Literal["error", "level", "average"] = "error",
    ):
        set_option(self, missing)
        # Validated here, not in build(): a typo'd mode must fail where it is
        # written.  The message mirrors Spline's for the same parameter.
        if extrapolation not in EXTRAPOLATIONS:
            raise ValueError(
                f"extrapolation must be one of ('clip', 'extend', 'error'), got {extrapolation!r}"
            )
        stated = [] if isinstance(breaks, int | np.integer) else breaks
        found = [entry for entry in stated if isinstance(entry, ChangePoint)]
        if found and degrees is not None:
            raise ValueError(
                "Piecewise takes no degrees= beside a break the fit finds; drop degrees=, or type "
                "the break"
            )
        self._points = tuple(Point("break", entry) for entry in found)
        # Finiteness is validated here because NaN passes every ordering comparison
        # (rules 4 and 6) and would surface at build() as a rank/SVD failure.  Name-mode
        # breaks defer: a level name is resolved against an OrderedCategorical's levels,
        # and a numeric-axis build refuses it.
        if not isinstance(breaks, int | np.integer) and not _breaks_contain_names(breaks):
            typed = [entry for entry in breaks if entry not in found]
            requested = as_numbers(typed).ravel()
            if not np.all(np.isfinite(requested)):
                raise ValueError(
                    f"Piecewise breaks must be finite, got {_format_values(requested)}."
                )
        for bound_name, bound in (("lower", lower), ("upper", upper)):
            if bound is not None and not np.isfinite(typed_end(bound)):
                raise ValueError(
                    f"Piecewise {bound_name} must be finite, got {typed_end(bound):.10g}."
                )
        self.breaks = breaks if isinstance(breaks, int | np.integer) else list(breaks)
        self.base = base
        self.strategy = strategy
        self.lower = lower
        self.upper = upper
        self.extrapolation = extrapolation
        self.degrees = _validate_degrees(degrees, breaks)
        self._constraint_rules = _normalize_constraint(constraint)[0]
        self._refuse_rules()
        # Set by OrderedCategorical on ITS deep copy when this spec is hosted
        # as an inner basis: the axis is then level positions 0..L-1, where
        # name resolution has happened and per-segment degrees are table-exact.
        self._on_level_axis = False
        # Fitted state, all resolved in build().
        self._knots: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._base_index: int = 0
        self._base_knot: float | None = None
        self._non_base_indices: NDArray[np.intp] = np.empty(0, dtype=np.intp)
        self._strategy_actual: str = "explicit"
        self._n_breaks_requested: int | None = None
        # Segmented (degrees != all-1) fitted structure; None on the legacy path.
        self._seg_value_groups: list[NDArray[np.intp]] | None = None
        self._seg_base_group: int = 0
        self._seg_bubbles: list[tuple[int, int]] = []
        self._seg_retained: NDArray[np.intp] | None = None

    def __setstate__(self, state: dict) -> None:
        # Pickles predating segmented degrees lack the new state; default it
        # state so a restored spec keeps transforming on the legacy path.
        state = dict(state)
        state.setdefault("degrees", None)
        state.setdefault("_on_level_axis", False)
        state.setdefault("_seg_value_groups", None)
        state.setdefault("_seg_base_group", 0)
        state.setdefault("_seg_bubbles", [])
        state.setdefault("_seg_retained", None)
        self.__dict__.update(state)

    @property
    def _degrees_active(self) -> bool:
        """Whether any stated degree differs from 1 (the segmented build path).

        ``degrees=[1, ..., 1]`` deliberately routes through the legacy hat
        path: it states the default, and the default's basis is contractually
        bit-identical to the un-stated form.
        """
        return self.degrees is not None and any(d != 1 for d in self.degrees)

    def __repr__(self) -> str:
        breaks = self.breaks
        if isinstance(breaks, int | np.integer):
            shown = str(breaks)
        elif self._points or _breaks_contain_names(breaks):
            shown = "[" + ", ".join(repr(entry) for entry in breaks) + "]"
        else:
            shown = _format_values(as_numbers(breaks))
        head = f"Piecewise(breaks={shown}, base={self.base!r}{option_text(self, ', ')})"
        if self.degrees is not None:
            head = f"{head[:-1]}, degrees={list(self.degrees)})"
        if self._knots.size:
            ref = float(self._knots[self._base_index])
            return f"{head[:-1]}, {self._knots.size} knots, ref={ref:.10g})"
        return head

    # ── shape rules ──────────────────────────────────────────────────

    def _refuse_rules(self) -> None:
        """Refuse rules the line cannot hold, whatever its knots."""
        rules = self._constraint_rules
        rules.validate_stretches()
        if self._degrees_active and rules:
            raise ValueError(f"{rules.describe()} needs straight pieces; drop degrees=")
        for rule in rules:
            if rule.kind == "anchor":
                why = "needs a continuous spline; a Piecewise term is measured from its base knot"
            elif rule.mode != "fit":
                why = "repairs a spline after the fit; a Piecewise term takes Constraint.fit rules"
            elif rule.interactions:
                why = "holds for interactions, which a Piecewise term has none of; drop it"
            elif not {point.at for point in self._points}.issuperset(rule.change_points):
                why = (
                    "ends at a change point, and a Piecewise rule ends at a knot; type the knot, or "
                    "put the change point in breaks="
                )
            elif rule.against is not None:
                why = "is against a given curve, which a Piecewise term does not take; use a spline"
            elif rule.kind == "max_step" and rule.per is None:
                why = "needs per=, the distance the limit is for, as in max_step(0.1, per=1)"
            elif rule.kind == "cap" and self.extrapolation == "extend":
                why = (
                    "cannot hold on a line that runs on past its end knots; use "
                    "extrapolation='clip'"
                )
            else:
                continue
            raise ValueError(f"{rule!r} {why}")

    @property
    def _placed_rules(self) -> ConstraintRules:
        """The rules less those that end at a break the fit has yet to find."""
        return rules_of(self).placed({})[0]

    def _segments(self, rule: ConstraintSpec) -> slice:
        """The segments of the line ``rule`` holds on."""
        t = self._knots
        stretch = cast(tuple[Any, Any], rule.stretch)
        ends = [float(t[k] if x is None else x) for k, x in zip((0, -1), stretch)]
        for end in ends:
            if end not in t:
                near = _format_values(np.concatenate([t[t < end][-1:], t[t > end][:1]]))
                raise ValueError(
                    f"{rule.describe()} needs a knot at {end:.10g}, and the nearest are {near}; end "
                    f"the stretch at a knot, or add {end:.10g} to breaks="
                )
        return slice(*np.searchsorted(t, ends))

    @property
    def _knot_column(self) -> NDArray[np.intp]:
        """The column each knot's value is, -1 at the base.

        The knots of a flat stretch share one, so the line is level there in the basis.
        """
        rises = np.ones(self._knots.size, dtype=np.intp)
        rises[0] = 0
        for rule in self._placed_rules:
            if rule.kind == "flat":
                rises[1:][self._segments(rule)] = 0
        level = np.cumsum(rises)
        base = level[self._base_index]
        return np.where(level == base, -1, level - (level > base))

    def _columns_of(self, hats: NDArray[np.float64]) -> NDArray[np.float64]:
        """The term's columns from its hats: all but the base's, a flat stretch's added up."""
        kept = self._non_base_indices
        if kept.size == self._knots.size - 1:
            return hats[:, kept]
        return hats @ np.equal.outer(self._knot_column, np.arange(kept.size)).astype(np.float64)

    def _build_monotone_constraints_raw(self) -> LinearConstraintSet:
        """Rows ``A @ beta >= b`` holding the rules, each exact on a straight line."""
        return self._rule_rows(self._columns_of(np.eye(self._knots.size)))

    def _rule_rows(self, values: NDArray[np.float64]) -> LinearConstraintSet:
        """The rules' rows on the coefficients that make ``values`` of the knots, a row each."""
        slopes = np.diff(values, axis=0) / np.diff(self._knots)[:, None]
        A, b = [values[:0]], [np.zeros(0)]
        for rule in self._placed_rules:
            rows = slopes[self._segments(rule)]
            if rule.kind == "cap":
                rows, (least, most) = values, rule._predictor_bounds
            elif rule.kind == "max_step":
                least, most = rule._slope
            elif rule.kind == "flat":
                least, most = 0.0, 0.0
            else:
                rows = np.diff(rows, axis=0) if rule.kind in _CURVATURE_KINDS else rows
                up = rule.kind in ("increasing", "convex")
                least, most = (0.0, np.inf) if up else (-np.inf, 0.0)
            A += [rows, -rows]
            b += [np.full(len(rows), least), np.full(len(rows), -most)]
        return scaled_rows(np.vstack(A), np.concatenate(b))

    # ── breaks the fit finds ─────────────────────────────────────────

    # The ends of the line, under the names a spline has them.
    _lo = property(lambda self: float(self._knots[0]))
    _hi = property(lambda self: float(self._knots[-1]))

    def _breaks_at(self, positions: Mapping[ChangePoint, Any]) -> list:
        """The breaks, with those of ``positions`` placed and no others to find."""
        breaks = cast(list, self.breaks)
        return [
            positions.get(b, b) for b in breaks if b in positions or not isinstance(b, ChangePoint)
        ]

    def _with_breaks(self, positions: Mapping[ChangePoint, Any]) -> Piecewise:
        """A copy of this built term with the breaks that ``positions`` places as knots."""
        line = copy.copy(self)
        line._knots = np.array([self._lo, *self._breaks_at(positions), self._hi])
        line._points = tuple(
            replace(point, at=positions[point.at])
            for point in self._points
            if point.at in positions
        )
        line._constraint_rules = rules_of(self).at(positions)
        line._base_knot = None
        if self._blank is not None:
            # Blank rows carry zeros in the break columns when they have a fitted level, regardless of base.
            values, counts = self._support
            counts = counts * off_stretches(values, self._blank.claimless)
            row = np.average(columns(line, values), axis=0, weights=counts)
            line._blank = replace(
                self._blank, row=np.zeros_like(row) if self._blank.fitted else row
            )
        return line

    def _settle(self) -> None:
        """Take the base, and refuse the knots, that a build of ``_with_breaks`` would."""
        x, weights = self._support
        seg, frac = self._hat_entries(x)
        self._resolve_base(self._knot_mass(seg, frac, weights, signed=True))
        with quiet_warnings():
            self._validate_support(x, seg, frac, weights, None)

    def _rows_with(self, line: Piecewise) -> tuple[LinearConstraintSet, NDArray]:
        """Return constraint rows for ``line`` and the design row at its base knot.

        Both span this term's own columns followed by one column per placed break. The
        base-knot row is the reference from which a relativity cap measures, and is
        non-zero when a placed break moves the base knot.
        """
        line._settle()
        own = curve_alone(self).transform(line._knots)
        values = np.hstack([own, columns(line, line._knots)])
        base = values[line._base_index]
        rows = line._rule_rows(values - base)
        A, found = np.hsplit(rows.A, [self._non_base_indices.size])
        return replace(rows, A=A, linked=(("found", found),)), base

    # ── basis ────────────────────────────────────────────────────────

    def _require_fitted(self) -> None:
        if self._knots.size == 0:
            raise RuntimeError("Piecewise has no knots yet: call build() before transform().")

    def _segment_index(self, x: NDArray[np.float64]) -> NDArray[np.intp]:
        """Index of the segment each row falls in, clamped to the outer segments."""
        n_seg = self._knots.size - 1
        return np.clip(np.searchsorted(self._knots, x, side="right") - 1, 0, n_seg - 1)

    def _hat_entries(self, x: NDArray[np.float64]) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        """The segment each row falls in, and how far along it the row is."""
        t, seg = self._knots, self._segment_index(x)
        return seg, (x - t[seg]) / (t[seg + 1] - t[seg])

    def _policy_x(self, x: NDArray[np.float64], lo: float, hi: float) -> NDArray[np.float64]:
        """Apply the extrapolation policy against a resolved ``[lo, hi]`` range.

        ``clip`` clamps and ``extend`` passes through. ``error`` raises beyond
        a scale-aware tolerance; admitted points retain their coordinates
        and evaluate on the outer segment's line.
        """
        if self.extrapolation == "clip":
            return np.clip(x, lo, hi)
        if self.extrapolation == "extend":
            return x
        scale = max(1.0, abs(lo), abs(hi), abs(hi - lo))
        tol = 1e-12 * scale
        if np.any(x < lo - tol) or np.any(x > hi + tol):
            raise ValueError(
                f"Piecewise received values outside the rated range "
                f"[{lo:.6g}, {hi:.6g}] with extrapolation='error'."
            )
        return x

    def _hat_values(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate all ``J+2`` hats at *x*, with the policy already applied.

        The rows sum to exactly 1 everywhere, including outside the knot span; at the
        knots the values are exactly the identity; and outside the span they continue
        the boundary segment's line (the ``"extend"`` behaviour, never reached by
        ``"clip"`` because x is already clamped).
        """
        t = self._knots
        seg = self._segment_index(x)
        # UNCLIPPED on purpose: w < 0 below t_0 and w > 1 above t_{J+1} continue the
        # boundary segment's line; clipping w would re-impose "clip" on an "extend" term.
        w = (x - t[seg]) / (t[seg + 1] - t[seg])
        H = np.zeros((x.size, t.size), dtype=np.float64)
        rows = np.arange(x.size)
        H[rows, seg] = 1.0 - w
        H[rows, seg + 1] = w
        return H

    def _hat_basis(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate the hats at *x* under the extrapolation policy."""
        self._require_fitted()
        t = self._knots
        return self._hat_values(self._policy_x(x, float(t[0]), float(t[-1])))

    def _raw_basis_matrix(self, x: NDArray) -> NDArray[np.float64]:
        """Return the dense ``(n, J+2)`` raw hat basis, base column included.

        This is the duck-typed hook the editor's control-handle recovery looks
        for.  It returns **all** ``J + 2`` raw columns -- not the identifiable
        ``J + 1`` subset that ``transform`` returns -- so that a handle exists
        at every knot, the base knot included.
        """
        if self._degrees_active:
            # Handle-per-knot recovery assumes a coefficient per knot, which a merged flat
            # run and a curvature column both break.  Unreachable from shipped surfaces, so
            # a future caller fails loudly.
            raise RuntimeError(
                "Piecewise with per-segment degrees has no per-knot handle basis; "
                "its columns are knot-value groups plus curvature columns."
            )
        return self._hat_basis(_finite_x(numbers_of(self, x)))

    # ── segmented (degrees=) structure ───────────────────────────────

    def _resolve_segmented_structure(self) -> None:
        """Derive the segmented column structure from ``_knots``/``degrees``.

        Runs after ``_resolve_base``; the base column becomes the knot-value group holding the base
        knot. The grafted-polynomial space (per-segment degrees, C0 seams) is spanned locally by one
        knot-value column per knot group (a run of degree-0 segments merges its knots) and, for
        each segment of degree d >= 2, columns ``u**p - u`` (p = 2..d, ``u`` the within-segment
        coordinate) zero at both seams. Evaluating at the knots reads off the knot-value
        coefficients: the truncated-power span (Smith 1979) in a better-conditioned basis.
        """
        degrees = self.degrees
        assert degrees is not None
        n_knots = self._knots.size
        if len(degrees) != n_knots - 1:
            raise ValueError(
                f"Piecewise degrees state {len(degrees)} segment(s) but the resolved "
                f"knots make {n_knots - 1}."
            )
        groups: list[list[int]] = [[0]]
        for segment, degree in enumerate(degrees):
            right_knot = segment + 1
            if degree == 0:
                groups[-1].append(right_knot)
            else:
                groups.append([right_knot])
        self._seg_value_groups = [np.asarray(g, dtype=np.intp) for g in groups]
        knot_to_group = {int(k): gi for gi, g in enumerate(groups) for k in g}
        self._seg_base_group = knot_to_group[int(self._base_index)]
        self._seg_bubbles = [
            (segment, power)
            for segment, degree in enumerate(degrees)
            for power in range(2, degree + 1)
        ]
        n_value = len(groups)
        n_full = n_value + len(self._seg_bubbles)
        retained = [j for j in range(n_value) if j != self._seg_base_group]
        retained.extend(range(n_value, n_full))
        self._seg_retained = np.asarray(retained, dtype=np.intp)

    def _segmented_basis_full(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """All segmented columns (knot-value groups first, then curvature).

        *x* must already have the extrapolation policy applied; on the level
        axis every value is in range, so the policy never binds anyway.
        """
        groups = self._seg_value_groups
        assert groups is not None
        H = self._hat_values(x)
        cols = [H[:, g].sum(axis=1) for g in groups]
        t = self._knots
        for segment, power in self._seg_bubbles:
            t0, t1 = float(t[segment]), float(t[segment + 1])
            u = (x - t0) / (t1 - t0)
            inside = (x >= t0) & (x <= t1)
            cols.append(np.where(inside, u**power - u, 0.0))
        return np.column_stack(cols)

    def _segmented_transform(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Retained segmented columns under the extrapolation policy."""
        self._require_fitted()
        assert self._seg_retained is not None
        t = self._knots
        policy_x = self._policy_x(x, float(t[0]), float(t[-1]))
        return self._segmented_basis_full(policy_x)[:, self._seg_retained]

    # ── knot, base and support resolution ────────────────────────────

    def _resolve_knots(
        self,
        x: NDArray[np.float64],
        weights: NDArray[np.float64],
        sample_weight: NDArray | None,
        feature_name: str | None,
    ) -> NDArray[np.float64]:
        """Resolve the knot vector (validation rules 2-6).

        Returns *x* with the extrapolation policy applied against the resolved
        range, because the policy binds at build() too: placement, support
        counting and the basis must all see the same rows the tariff rates.
        """
        breaks = self.breaks
        int_mode = isinstance(breaks, int | np.integer)

        # Rule 2 -- no breakpoints at all.  A piecewise term with no breaks is a
        # straight line, which is a feature this library already ships.
        if int_mode:
            if int(breaks) < 1:
                raise ValueError(
                    f"Piecewise(breaks={int(breaks)}) requests no breakpoints: a piecewise "
                    "term with no breaks is a straight line. Use Numeric() instead."
                )
            requested = np.empty(0, dtype=np.float64)
        else:
            reports = {} if self._found is None else self._found.reports
            at = self._breaks_at({point: found.position for point, found in reports.items()})
            requested = as_numbers(at).ravel()
            if requested.size == 0 and not self._points:
                raise ValueError(
                    "Piecewise(breaks=[]) has no breakpoints: a piecewise term with no "
                    "breaks is a straight line. Use Numeric() instead."
                )

        # Rule 3 -- strategy is an extension point, validated even in sequence
        # mode (where it is not consulted) so a typo'd keyword still fails loud.
        if self.strategy not in _STRATEGIES:
            raise ValueError(
                f"strategy must be one of {sorted(_STRATEGIES)}, got {self.strategy!r}."
            )

        # Rule 4 -- a sequence must be strictly increasing.  This one is the
        # caller's own mistake, so it raises with the offending pair named.
        if not int_mode:
            bad = np.flatnonzero(np.diff(requested) <= 0.0)
            if bad.size:
                j = int(bad[0])
                raise ValueError(
                    "Piecewise breaks must be strictly increasing with no duplicates; "
                    f"breaks[{j}]={requested[j]:.10g} is not below breaks[{j + 1}]="
                    f"{requested[j + 1]:.10g}. Got {_format_values(requested)}."
                )

        # Rule 6a -- the rated range, resolved before int-mode placement.  Learned
        # geometry comes from positive-weight rows only (``knot_geometry_data``): a zero
        # frequency weight is zero replicated rows and must not widen the defaults or
        # move data-adaptive knots.
        positive = weights > 0.0
        lo = float(x[positive].min()) if self.lower is None else typed_end(self.lower)
        hi = float(x[positive].max()) if self.upper is None else typed_end(self.upper)
        if not lo < hi:
            raise ValueError(
                f"Piecewise needs lower < upper, got lower={lo:.10g}, upper={hi:.10g}."
            )

        # The extrapolation policy binds here, before placement: "clip" groups outside
        # rows onto the boundary knots; "error" refuses a narrower-than-the-data pin.
        x = self._policy_x(x, lo, hi)

        # Rule 5 -- int mode places breakpoints at exposure-weighted quantiles of the
        # positive-weight rows, so a zero-weight row cannot pull a quantile or a snap.
        if int_mode:
            n_requested = int(breaks)
            inside = (x >= lo) & (x <= hi) & positive
            x_q = x[inside]
            w_q = None if sample_weight is None else weights[inside]
            placed = weighted_quantile_knots(x_q, n_requested, 1.0, sample_weight=w_q)
            # Snap each quantile onto an observed value before deduplicating.  The weighted
            # CDF interpolates, so on heaped data it returns breakpoints in gaps that bracket
            # no rows, which rule 9 would reject.  Snapping makes every segment non-empty and
            # is what collapses tied quantiles (why realised J can fall short).
            distinct = np.unique(x_q)
            if placed.size and distinct.size > 1:
                right = np.clip(np.searchsorted(distinct, placed), 1, distinct.size - 1)
                below, above = distinct[right - 1], distinct[right]
                placed = np.unique(np.where(placed - below <= above - placed, below, above))
            # A break on or outside a boundary is dropped: at a boundary it is a
            # knot that is already there, outside it is not in the rated range.
            placed = placed[(placed > lo) & (placed < hi)]
            if placed.size == 0:
                raise ValueError(
                    f"Piecewise(breaks={n_requested}) realised no breakpoints strictly "
                    f"inside (lower, upper) = ({lo:.10g}, {hi:.10g}): x has too few "
                    "distinct values in the rated range. State the breakpoints explicitly."
                )
            if placed.size < n_requested:
                warn_feature(
                    f"Piecewise(breaks={n_requested}) realised only {placed.size} distinct "
                    f"breakpoint(s) ({n_requested} requested, {placed.size} realised): "
                    "tied weighted quantiles collapse on heaped x. The term therefore has "
                    f"edf = {placed.size + 1}, not {n_requested + 1}. "
                    f"Breakpoints: {_format_values(placed)}.",
                    feature_name,
                    stacklevel=3,
                )
            requested = placed
            self._strategy_actual = self.strategy
            self._n_breaks_requested = n_requested
        else:
            self._strategy_actual = "explicit"
            self._n_breaks_requested = None

        # Rule 6b -- every break strictly inside the rated range.
        outside = requested[(requested <= lo) | (requested >= hi)]
        if outside.size:
            raise ValueError(
                f"Piecewise breaks must lie strictly inside (lower, upper) = "
                f"({lo:.10g}, {hi:.10g}); {_format_values(outside)} do not. A break at or "
                "past a boundary is a knot that is already there."
            )

        self._knots = np.concatenate(([lo], requested, [hi])).astype(np.float64)
        return x

    def _knot_mass(
        self,
        seg: NDArray[np.intp],
        frac: NDArray[np.float64],
        weights: NDArray[np.float64],
        *,
        signed: bool,
    ) -> NDArray[np.float64]:
        """Per-knot hat-carried mass, ``H.T @ w``, without materialising ``H``.

        A hat row has exactly two entries -- ``1 - frac`` at column ``seg`` and
        ``frac`` at column ``seg + 1`` -- so the column sums are two bincounts.
        ``signed=False`` takes ``|h|`` first, which is rule 8's form.
        """
        k = self._knots.size
        left = 1.0 - frac
        right = frac
        if not signed:
            left = np.abs(left)
            right = np.abs(right)
        mass = np.bincount(seg, weights=weights * left, minlength=k) + np.bincount(
            seg + 1, weights=weights * right, minlength=k
        )
        # asarray, not astype: with weights= the bincounts are already float64,
        # so this is a no-copy identity that states the dtype the type
        # checker's bincount stubs get wrong.
        return np.asarray(mass, dtype=np.float64)

    def _weighted_gram(
        self,
        seg: NDArray[np.intp],
        frac: NDArray[np.float64],
        weights: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Accumulate the ``(J+2, J+2)`` weighted Gram ``H'WH`` from the hat pairs.

        Hat locality makes the Gram symmetric tridiagonal (a row touches only
        columns ``seg`` and ``seg + 1``), so three bincounts per chunk build it
        with no array taller than the chunk and nothing wider than ``J + 2``.
        """
        k = self._knots.size
        diag = np.zeros(k, dtype=np.float64)
        off = np.zeros(k - 1, dtype=np.float64)
        for start in range(0, seg.size, _GRAM_CHUNK_ROWS):
            block = slice(start, start + _GRAM_CHUNK_ROWS)
            s = seg[block]
            left = 1.0 - frac[block]
            right = frac[block]
            w = weights[block]
            diag += np.bincount(s, weights=w * left * left, minlength=k)
            diag += np.bincount(s + 1, weights=w * right * right, minlength=k)
            off += np.bincount(s, weights=w * left * right, minlength=k - 1)[: k - 1]
        gram = np.diag(diag)
        idx = np.arange(k - 1)
        gram[idx, idx + 1] = off
        gram[idx + 1, idx] = off
        return gram

    def _resolve_base(self, signed_mass: NDArray[np.float64]) -> None:
        """Resolve the base knot and the retained column indices (rule 7).

        *signed_mass* is the signed hat-carried mass ``H.T @ w`` per knot.
        """
        t = self._knots

        # Reuse a base fixed by an earlier build() when it still names a knot,
        # so a refit or a CV fold cannot silently redefine every coefficient.
        r: int | None = None
        if self._base_knot is not None:
            prior = np.flatnonzero(t == self._base_knot)
            if prior.size == 1:
                r = int(prior[0])

        if r is None:
            if isinstance(self.base, str):
                if self.base == "first":
                    r = 0
                elif self.base == "most_exposed":
                    # Signed mass, not |h|: h_j(x_i) is row i's share of knot j, and a tail row's
                    # negative share is genuinely negative support.  Weights are ones when none were
                    # given, so this is the knot carrying the most rows.
                    r = int(np.argmax(signed_mass))
                else:
                    raise ValueError(
                        f"base must be 'most_exposed', 'first', or a knot value, got "
                        f"{self.base!r}. Knots: {_format_values(t)}."
                    )
            else:
                target = float(self.base)
                matches = np.flatnonzero(t == target)
                if matches.size != 1:
                    raise ValueError(
                        f"base={target:.10g} must equal exactly one knot, matched "
                        f"{matches.size}. Knots: {_format_values(t)}."
                    )
                r = int(matches[0])

        self._base_index = r
        self._base_knot = float(t[r])
        _, first = np.unique(self._knot_column, return_index=True)
        self._non_base_indices = first[1:]

    def _validate_support(
        self,
        x: NDArray[np.float64],
        seg: NDArray[np.intp],
        frac: NDArray[np.float64],
        weights: NDArray[np.float64],
        feature_name: str | None,
    ) -> None:
        """Check the data can carry the knots that were asked for (rules 8-11).

        Callers pass unique x values with per-value aggregated weights, plus the
        segment index and within-segment fraction that fix each row's two hat entries;
        every rule is linear in the weights.  Only the rank probe's capped factor is
        materialised.
        """
        t = self._knots

        # Rule 8 -- a knot whose column is identically zero.  Uses |h_j|: with bounds
        # pinned narrower than the data, tail rows carry negative entries and a non-zero
        # column can sum to zero by cancellation.
        mass = self._knot_mass(seg, frac, weights, signed=False)
        empty_knots = np.flatnonzero(mass == 0.0)
        if empty_knots.size:
            raise ValueError(
                f"Piecewise knot(s) {_format_values(t[empty_knots])} carry zero hat mass, "
                "so their design columns are identically zero and their coefficients are "
                f"unidentifiable. Per-knot mass over knots {_format_values(t)}: "
                f"{_format_values(mass)}."
            )

        # Rules 9 and 11 count IN-RANGE support only.  `_segment_index` clamps an
        # outside row into the nearest boundary segment, right for evaluating the basis
        # and wrong for counting support, so extrapolating rows are separated out and
        # reported rather than credited.  They exist only under extrapolation="extend":
        # under "clip" x is already grouped onto the boundary knots and under "error" the
        # build has refused them.
        n_seg = t.size - 1
        inside = (x >= t[0]) & (x <= t[-1])
        seg_weight = np.bincount(seg[inside], weights=weights[inside], minlength=n_seg)
        extrapolating = float(weights[~inside].sum())
        tails = (
            ""
            if extrapolating <= 0.0
            else (
                f" A further {extrapolating:.10g} of weight lies outside "
                f"[{t[0]:.10g}, {t[-1]:.10g}]; those rows load the boundary segments' "
                "slopes but support no segment, so they are excluded from the counts above."
            )
        )

        # Rule 9 -- a segment bracketing no data: a data-support rule, not
        # identifiability (that is rule 10).
        starved = np.flatnonzero(seg_weight <= 0.0)
        if starved.size:
            edges = ", ".join(f"[{t[j]:.10g}, {t[j + 1]:.10g}]" for j in starved)
            raise ValueError(
                f"Piecewise segment(s) {edges} carry no in-range weight, so the term rates a "
                "distinction the data cannot support. Per-segment weight over segments "
                f"{_format_values(t)}: {_format_values(seg_weight)}.{tails}"
            )

        # Rule 10 -- catches degeneracy that rules 8 and 9 pass (one distinct x per
        # segment).  The rank is taken on ALL J+2 weighted hat columns: the hats are a
        # partition of unity, so the weighted intercept sqrt(w) is their row sum, and
        # rank(sqrt(w) H) == rank([sqrt(w) 1, sqrt(w) H_retained]).  The retained columns
        # alone would miss collinearity with the intercept.
        if self._degrees_active:
            self._validate_segmented_rank(x, weights)
            self._warn_thin_segments(t, seg_weight, tails, feature_name)
            return
        # A flat stretch's knots are one column, at the base too.
        merge = np.equal.outer(self._knot_column, np.unique(self._knot_column)).astype(np.float64)
        n_cols = merge.shape[1] - 1
        if x.size <= _RANK_PROBE_MAX_FACTOR_ROWS:
            # The factor, never the Gram, is the reliable rank object (eigensolver probes on
            # a Gram are not driver-stable near the cutoff), so the SVD on sqrt(W)H stays
            # authoritative while its dense factor is affordable.
            H = self._hat_values(x) @ merge
            scaled = np.sqrt(weights)[:, None] * H
            rank = int(np.linalg.matrix_rank(scaled))
        else:
            # Backstop above the factor ceiling.  The Gram squares the condition number, so
            # this arm uses a generous relative tolerance and only catches EXACT deficiency
            # (an empty or single-point segment), whose null eigenvalue is round-off orders
            # below the cut under any LAPACK driver; rules 8/9/11 catch graded deficiency.
            gram = merge.T @ self._weighted_gram(seg, frac, weights) @ merge
            eigenvalues = np.linalg.eigvalsh(gram)
            cutoff = _GRAM_PROBE_RELATIVE_TOL * max(float(eigenvalues[-1]), 0.0)
            rank = int(np.count_nonzero(eigenvalues > cutoff))
        if rank < n_cols + 1:
            raise ValueError(
                f"Piecewise design is rank deficient against the intercept: rank {rank} of "
                f"{n_cols + 1} ({n_cols} retained column(s) plus the intercept they are "
                f"identified against, deficiency {n_cols + 1 - rank}). The knots ask for more "
                f"distinct positions than x supplies. Knots: {_format_values(t)}."
            )

        # Rule 11 -- positive but thin.  A warning, not an error; the per-segment weight
        # tells an actuary which breakpoint to move.
        self._warn_thin_segments(t, seg_weight, tails, feature_name)

    @staticmethod
    def _warn_thin_segments(
        t: NDArray[np.float64],
        seg_weight: NDArray[np.float64],
        tails: str,
        feature_name: str | None,
    ) -> None:
        total = float(seg_weight.sum())
        thin = np.flatnonzero(seg_weight < _SMALL_SEGMENT_WEIGHT_FRACTION * total)
        if thin.size:
            edges = ", ".join(f"[{t[j]:.10g}, {t[j + 1]:.10g}]" for j in thin)
            warn_feature(
                f"Piecewise segment(s) {edges} carry under "
                f"{_SMALL_SEGMENT_WEIGHT_FRACTION:.1%} of the in-range weight. "
                f"Per-segment weight over segments {_format_values(t)}: "
                f"{_format_values(seg_weight)}.{tails}",
                feature_name,
                stacklevel=4,
            )

    def _validate_segmented_rank(
        self,
        x: NDArray[np.float64],
        weights: NDArray[np.float64],
    ) -> None:
        """Segmented rule 10: refuse a degenerate segmented basis loudly.

        Two refusals (never regularization): a per-segment distinct-support count that
        names the starved segment and its degree, then an SVD rank probe on the
        weighted factor over ALL segmented columns.  The knot-value groups are a
        partition of unity, so full column rank is identifiability against the
        intercept.  The row count (distinct level positions) is far under the factor
        ceiling, so no Gram fallback is needed.
        """
        degrees = self.degrees
        assert degrees is not None
        t = self._knots
        for segment, degree in enumerate(degrees):
            if degree < 2:
                continue
            inside = (x >= t[segment]) & (x <= t[segment + 1]) & (weights > 0.0)
            n_distinct = int(np.unique(x[inside]).size)
            if n_distinct < degree + 1:
                raise ValueError(
                    f"Piecewise segment [{t[segment]:.10g}, {t[segment + 1]:.10g}] states "
                    f"degree {degree}, which needs at least {degree + 1} distinct "
                    f"positions with positive weight in the segment; the data carry "
                    f"{n_distinct}. Lower the degree or move the break."
                )
        B = self._segmented_basis_full(x)
        scaled = np.sqrt(weights)[:, None] * B
        rank = int(np.linalg.matrix_rank(scaled))
        n_full = B.shape[1]
        if rank < n_full:
            assert self._seg_retained is not None
            raise ValueError(
                f"Piecewise segmented design is rank deficient against the intercept: "
                f"rank {rank} of {n_full} ({self._seg_retained.size} retained column(s) "
                f"plus the intercept they are identified against, deficiency "
                f"{n_full - rank}). The stated degrees ask for more distinct positions "
                f"than x supplies. Knots: {_format_values(t)}; degrees: "
                f"{list(degrees)}."
            )

    # ── feature-spec contract ────────────────────────────────────────

    def build(
        self,
        x: NDArray[np.floating],
        sample_weight: NDArray[np.floating] | None = None,
        *,
        feature_name: str | None = None,
    ) -> GroupInfo:
        """Resolve knots and base from *x*, validate, and return the ``J+1`` columns.

        Validation order is part of the contract: (1) finite x, (2) non-empty breaks,
        (3) known strategy, (4) increasing sequence breaks, (6a) lower < upper, then
        the extrapolation policy binds, (5) int-mode placement, (6b) breaks strictly
        inside, (7) base resolves to one knot, (8) no zero-mass knot, (9) no in-range
        empty segment, (10) full column rank against the intercept, (11) thin-segment
        warning.  Band-name breaks and per-segment ``degrees=`` refuse first unless an
        ``OrderedCategorical`` hosts this spec as its ``basis=``.
        """
        if not self._on_level_axis:
            if _breaks_contain_names(self.breaks):
                names = [entry for entry in self.breaks if isinstance(entry, str)]
                raise ValueError(
                    f"Piecewise breaks {names!r} are stated as band names, which only "
                    "resolve against the declared levels of an OrderedCategorical "
                    "(pass this spec as its basis=). On a numeric axis, state the "
                    "breaks as numbers."
                )
            if self._degrees_active:
                raise ValueError(
                    f"Piecewise degrees={list(self.degrees or ())} on a numeric axis: "
                    "per-segment degrees are only legal when this Piecewise is the "
                    "basis= of an OrderedCategorical, where the export contract is "
                    "one row per band and the table is exact at any degree. On a "
                    "numeric axis the exported workbook is exact under linear "
                    "interpolation only at degree 1; for smooth curvature use "
                    "Spline, whose .kink(at=...) adds a corner."
                )
        self.__dict__.pop("_drawn", None)  # Every build starts without a hand edit.
        x = _finite_x(x)
        weights = _conforming_weights(sample_weight, x.size)
        x = self._resolve_knots(x, weights, sample_weight, feature_name)
        # Deduplicate before anything scales with n.  Every rule is weight-linear, so
        # unique values with aggregated weights give the same masses, segment counts and
        # rank verdict as the row-level design; this is deduplication, not binning.  The
        # policy is already applied to x, so raw segment arithmetic is right here.
        x_unique, inverse = np.unique(x, return_inverse=True)
        # asarray is a no-copy identity (bincount already returns float64); it fixes the
        # checker's integer-array stubs.
        w_agg = np.asarray(
            np.bincount(inverse, weights=weights, minlength=x_unique.size),
            dtype=np.float64,
        )
        # Work from the two hat entries per row (segment index and within-segment
        # fraction) rather than a dense (n_unique, J+2) basis: the same information at
        # O(n) with identical arithmetic (`_hat_values` computes `1 - frac` and `frac`).
        seg, frac = self._hat_entries(x_unique)
        if self._points:
            self._support = x_unique[w_agg > 0.0], w_agg[w_agg > 0.0]
        self._resolve_base(self._knot_mass(seg, frac, w_agg, signed=True))
        if self._degrees_active:
            self._resolve_segmented_structure()
            self._validate_support(x_unique, seg, frac, w_agg, feature_name)
            assert self._seg_retained is not None
            # Dense on purpose: the segmented path exists only on a level axis,
            # where the distinct rows number at most the level count.
            columns_dense = self._segmented_basis_full(x_unique)[:, self._seg_retained][inverse]
            return GroupInfo(
                columns=columns_dense,
                n_cols=int(columns_dense.shape[1]),
            )
        self._seg_value_groups = None
        self._seg_bubbles = []
        self._seg_retained = None
        self._validate_support(x_unique, seg, frac, w_agg, feature_name)
        # Emitted sparse (at most two non-zeros per row) so the builder re-detects the
        # repeated rows; equal x gives bit-identical hat arithmetic.
        columns = self._emit_unique_csr(seg, frac)[inverse]
        rows = self._build_monotone_constraints_raw() if self._constraint_rules else None
        ruled = rows is not None and rows.n_constraints > 0
        waits = bool(to_find(self) and self._constraint_rules)  # a break can give a rule its rows
        return GroupInfo(
            columns=columns,
            n_cols=int(columns.shape[1]),
            supports_row_compression=True,
            constraints=rows if ruled else None,
            monotone_engine="qp" if ruled or waits else None,
        )

    def _emit_unique_csr(
        self,
        seg: NDArray[np.intp],
        frac: NDArray[np.float64],
    ) -> sp.csr_matrix:
        """Emit the retained hat columns over the unique rows as canonical CSR.

        Built straight from the two per-row entries, never via a dense
        intermediate.  An x exactly on a knot puts an exact ``0.0`` in its
        neighbour knot's entry; ``eliminate_zeros`` drops it, so the CSR
        stores only the nonzero hat entries.
        """
        n = seg.size
        row = np.tile(np.arange(n, dtype=np.intp), 2)
        col = self._knot_column[np.concatenate([seg, seg + 1])]
        data = np.concatenate([1.0 - frac, frac])
        keep = col >= 0
        row, col, data = row[keep], col[keep], data[keep]
        emitted = sp.csr_matrix(
            (data, (row, col)),
            shape=(n, self._non_base_indices.size),
            dtype=np.float64,
        )
        emitted.eliminate_zeros()
        return emitted

    def transform(self, x: NDArray) -> NDArray[np.float64]:
        """Evaluate the identifiable retained columns on new data.

        Out-of-range x follows the term's ``extrapolation`` policy.  On the
        legacy (all-degree-1) path these are the ``J+1`` non-base hats; on the
        segmented path, the non-base knot-value groups then the curvature
        columns.
        """
        return with_level(self, x, rows_at(self, x, Piecewise._at))

    def _at(self, x: NDArray) -> NDArray[np.float64]:
        x = _finite_x(numbers_of(self, x))
        if self._degrees_active:
            return self._segmented_transform(x)
        return self._columns_of(self._hat_basis(x))

    def score(self, x: NDArray, beta: NDArray[np.floating]) -> NDArray[np.floating]:
        """Score the fitted piecewise contribution directly on new data."""
        beta = np.asarray(beta, dtype=np.float64).ravel()
        return with_drawn(self, x, self.transform(x) @ beta)

    def reconstruct(self, beta: NDArray[np.floating]) -> dict[str, Any]:
        """Coefficients -> per-knot relativities and derived segment slopes."""
        self._require_fitted()
        beta = own_columns(self, np.asarray(beta, dtype=np.float64).ravel())
        if self._degrees_active:
            return self._reconstruct_segmented(beta)
        t, at_knots = self._knots, np.append(beta, 0.0)[self._knot_column]
        x = np.union1d(t, cuts_of(self))  # Include breakpoints introduced by any hand edit.
        log_rel = with_drawn(self, x, np.interp(x, t, at_knots))
        # Derived, not fitted: the slopes carry no independent p-value.
        slopes = np.diff(at_knots) / np.diff(t)
        return {
            # "x" is the generic key every x-bearing spec returns; dispatchers such as
            # `model.relativities()` are if/elif chains with no else, so a spec without it
            # is silently dropped.  "knots" is the same vector under its local name.
            "x": x,
            "knots": t.copy(),
            "base_knot": float(t[self._base_index]),
            "base_index": int(self._base_index),
            "log_relativity": log_rel,
            "relativity": np.exp(log_rel),
            "slopes": slopes,
            "boundary_slopes": (float(slopes[0]), float(slopes[-1])),
            # The out-of-range rule travels with the numbers: the exported
            # workbook and the editor's offset scoring both need to know
            # whether the boundary slopes continue or the end values hold.
            "extrapolation": self.extrapolation,
        }

    def _reconstruct_segmented(self, beta: NDArray[np.float64]) -> dict[str, Any]:
        """Segmented reconstruct: a display grid dense enough for curvature.

        Reachable only from an ``OrderedCategorical`` host, which overwrites
        the relativities with base-shifted values and derives its own per-level
        table; the keys here serve the shared curve-display contract ("x",
        "log_relativity", "relativity") plus the knot bookkeeping.  Per-segment
        slopes are deliberately absent: a curved segment has no single slope.
        """
        degrees = self.degrees
        assert degrees is not None
        t = self._knots
        pieces = []
        for segment, degree in enumerate(degrees):
            n_pts = 2 if degree <= 1 else 25
            pieces.append(np.linspace(float(t[segment]), float(t[segment + 1]), n_pts))
        x_grid = np.unique(np.concatenate([*pieces, cuts_of(self)]))
        log_rel = self.score(x_grid, beta)
        knot_log_rel = self.score(t, beta)
        return {
            "x": x_grid,
            "knots": t.copy(),
            "base_knot": float(t[self._base_index]),
            "base_index": int(self._base_index),
            "log_relativity": log_rel,
            "relativity": np.exp(log_rel),
            "knot_log_relativity": knot_log_rel,
            "degrees": list(degrees),
            "extrapolation": self.extrapolation,
        }

    # ── structural contrast rows (level-axis reporting) ──────────────

    def ordered_structural_rows(self) -> list[StructuralContrastRow]:
        """Structural contrasts of a fitted piecewise term, for summaries.

        One slope-change contrast per stated break and one curvature family per segment
        of degree >= 2: the fixed-knot truncated-power vocabulary, where each is an
        ordinary Wald/F test (Smith 1979, Am. Statist. 33(2):57-62; Sprent 1961 for
        the known-changeover two-phase case).  Not per-segment per-power z-rows: under
        C0 seams within-segment components are not free parameters.  Contrast vectors
        are over the retained columns of ``transform`` and invariant to the base choice.
        """
        self._require_fitted()
        t = self._knots
        n_segments = t.size - 1
        degrees = self.degrees if self.degrees is not None else (1,) * n_segments
        if self._degrees_active:
            groups = self._seg_value_groups
            retained = self._seg_retained
            bubbles = self._seg_bubbles
            base_group = self._seg_base_group
            assert groups is not None and retained is not None
        else:
            groups = [np.asarray([k], dtype=np.intp) for k in range(t.size)]
            bubbles = []
            base_group = int(self._base_index)
            retained = np.asarray([g for g in range(t.size) if g != base_group], dtype=np.intp)
        knot_to_group = {int(k): gi for gi, g in enumerate(groups) for k in g}
        n_value = len(groups)
        # Retained position of each full column (value groups then bubbles).
        position_of = {int(full): pos for pos, full in enumerate(retained)}
        bubble_position = {
            (segment, power): position_of[n_value + i] for i, (segment, power) in enumerate(bubbles)
        }

        n_retained = len(position_of)

        def add_value(c: NDArray[np.float64], knot: int, coefficient: float) -> None:
            group = knot_to_group[knot]
            if group != base_group:
                c[position_of[group]] += coefficient

        rows: list[StructuralContrastRow] = []
        for k in range(1, t.size - 1):
            c = np.zeros(n_retained, dtype=np.float64)
            if degrees[k] > 0:
                h = float(t[k + 1] - t[k])
                add_value(c, k + 1, 1.0 / h)
                add_value(c, k, -1.0 / h)
                for segment, power in bubbles:
                    if segment == k:
                        # d/dx (u**p - u) at u=0 is -1/h for every p >= 2.
                        c[bubble_position[(segment, power)]] += -1.0 / h
            if degrees[k - 1] > 0:
                h = float(t[k] - t[k - 1])
                add_value(c, k, -1.0 / h)
                add_value(c, k - 1, 1.0 / h)
                for segment, power in bubbles:
                    if segment == k - 1:
                        # d/dx (u**p - u) at u=1 is (p - 1)/h; subtracted as
                        # part of the left slope.
                        c[bubble_position[(segment, power)]] -= (power - 1.0) / h
            rows.append(StructuralContrastRow(kind="slope_change", index=k, contrast=c))
        for segment, degree in enumerate(degrees):
            if degree < 2:
                continue
            columns = tuple(bubble_position[(segment, power)] for power in range(2, degree + 1))
            rows.append(
                StructuralContrastRow(kind="curvature", index=segment, column_indices=columns)
            )
        return rows


_PIECEWISE_BUILD = Piecewise.build
