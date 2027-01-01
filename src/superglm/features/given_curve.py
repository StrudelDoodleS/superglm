"""What a cap is measured against: a term or an interaction of a fitted model, or a table."""

from __future__ import annotations

import copy
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.polynomial import chebyshev
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog

from superglm._row_arrays import PER_SECOND, as_numbers
from superglm._warn import warn_caller, warn_feature
from superglm.features._spline_runtime import on_axis, period_of
from superglm.features.constraint import ConstraintSpec, _fmt, rules_of
from superglm.features.hand_drawn import cuts_of
from superglm.features.missing import refuse_counts
from superglm.features.numeric import NumberScale, number_scale
from superglm.features.points import points_of, to_find
from superglm.types import LinearConstraintSet

# How far past a rule, on the log scale, the closest curve may be before the rule is refused.
_MISS = 1e-6
# Minimum log-scale gap between adjacent pieces treated as a jump rather than rounding.
_STEP = 1e-9


@dataclass(frozen=True, eq=False)
class GivenCurve:
    """NEON: An effect on the linear predictor, a polynomial between neighbours in ``ends`` and past both.

    ``pieces`` has a column of Chebyshev coefficients for each, and for several curves at once a
    third axis. ``closed_right`` says that the value at an end is the piece's below it, as in a
    band ``(25, 30]``. ``span`` holds the outer edges of bands; ``period`` is the turn length of a
    closed curve; ``jump`` records ``(last, first, change)`` where an open comparator read round a
    circle steps across the join.
    """

    ends: NDArray
    pieces: NDArray
    closed_right: bool = False
    span: tuple[float, float] | None = None
    period: float | None = None
    jump: tuple[float, float, Any] | None = None

    @classmethod
    def read(cls, curve: Any, cuts: Any, degree: int, closed_right: bool = False) -> GivenCurve:
        """``curve``, a polynomial of ``degree`` between neighbours in ``cuts`` and beyond them."""
        cuts = np.unique(np.asarray(cuts, dtype=np.float64))
        beyond = np.ptp(cuts) or 1.0
        ends = np.concatenate([[cuts[0] - beyond], cuts, [cuts[-1] + beyond]])
        u = chebyshev.chebpts1(degree + 1)
        x = (ends[:-1] + ends[1:] + np.outer(u, np.diff(ends))) / 2
        values = np.asarray(curve(x.ravel()))
        pieces = np.linalg.solve(chebyshev.chebvander(u, degree), values.reshape(len(u), -1))
        return cls(ends, pieces.reshape(*x.shape, *values.shape[1:]), closed_right)

    @property
    def cuts(self) -> NDArray:
        return self.ends[1:-1]

    @property
    def degree(self) -> int:
        return len(self.pieces) - 1

    @property
    def steps(self) -> bool:
        """Return whether any adjacent pieces meet with a log-scale jump above ``_STEP``."""
        start, stop = np.tensordot(
            chebyshev.chebvander(np.array([-1.0, 1.0]), self.degree), self.pieces, 1
        )
        return bool(np.any(np.abs(start[1:] - stop[:-1]) > _STEP))

    @property
    def moves_between(self) -> tuple[float, float]:
        """Return the cuts beyond which the curve is constant, or ``+-inf`` where it never flattens."""
        moves = np.flatnonzero(np.any(np.abs(self.pieces[1:]) > _STEP, axis=0))
        first, last = moves[[0, -1]] if moves.size else (0, len(self.ends))
        return (
            float(self.ends[first]) if first > 1 else -np.inf,
            float(self.ends[last + 1]) if last < len(self.ends) - 3 else np.inf,
        )

    def _place(self, x: NDArray) -> tuple[NDArray, NDArray]:
        """The piece each of ``x`` is on, and where on it, from -1 to 1."""
        at = np.searchsorted(self.cuts, x, side="left" if self.closed_right else "right")
        lo, hi = self.ends[at], self.ends[at + 1]
        return at, (2 * x - lo - hi) / (hi - lo)

    def __call__(self, x: NDArray) -> NDArray:
        at, u = self._place(x)
        u = u if self.pieces.ndim == 2 else u[:, None]
        return chebyshev.chebval(u, self.pieces[:, at], tensor=False)

    def less_average(self, x: NDArray, weight: NDArray | None) -> GivenCurve:
        """Several curves, each less its average over the rows ``x``."""
        at, u = self._place(np.asarray(x, dtype=np.float64))
        count = np.ones(len(u)) if weight is None else weight
        powers = chebyshev.chebvander(u, self.degree).T
        totals = [np.bincount(at, count * power, self.pieces.shape[1]) for power in powers]
        pieces = self.pieces.copy()
        pieces[0] -= np.tensordot(totals, pieces, 2) / np.sum(count)
        return replace(self, pieces=pieces)


@dataclass(frozen=True, eq=False)
class Given:
    """NEON: What ``against=`` read: the curve, or the effects by level, of each (parameter, term).

    A table's are under None. ``crossed`` has a model's interactions, each as a part by column,
    curves or rows by level: the effect is the product of the two. None is a part of a
    kind that takes no cap. NEON: ``links`` names each parameter's link, None in a cap saved when
    only log links were read. ``table`` is a table as given, read once the cap's link is known.
    """

    label: str
    curves: Mapping[Hashable, GivenCurve]
    levels: Mapping[Hashable, Mapping[Hashable, float]]
    crossed: Mapping[Hashable, Mapping[Hashable, Any]]
    links: Mapping[str, str] | None = None
    table: pd.Series | None = None

    def on(self, cap: ConstraintSpec, parameter: str) -> Given:
        """NEON: The same as effects on ``cap``'s link; refuses a model that shows another kind of
        number on ``parameter``."""
        from superglm._link_display import transform_named

        if self.table is not None:
            return _read_table(self.table, cap)
        link = (self.links or {}).get(parameter, cap.link)
        own, theirs = cap._shown.number, transform_named(link or "log").number
        if own != theirs:
            raise ValueError(
                f"NEON: {cap.describe()} bounds {own}, and the {parameter} of the model it is "
                f"against shows {theirs}; give a model on the same link, or a table"
            )
        return self


def given(against: Any) -> Given:
    """Read ``against=``, keeping the numbers and not the model."""
    from superglm.distributional.api import SuperLSS
    from superglm.model.api import SuperGLM

    if isinstance(against, SuperGLM):
        specs = against._specs, against._interaction_specs
        mean = ("mean", against.result.beta, *specs, against._groups, against._link)
        return _from_terms("SuperGLM", [mean])
    if isinstance(against, SuperLSS):
        fitted = against._require_fitted()
        return _from_terms(
            "SuperLSS",
            [
                (
                    each.name,
                    fitted.predictor_coefficients[each.name][int(each.intercept) :],
                    each.compiled.specs,
                    each.compiled.interaction_specs,
                    each.compiled.groups,
                    each.link,
                )
                for each in fitted.compiled_predictors
            ],
        )
    if isinstance(against, Mapping | pd.Series):
        table = against if isinstance(against, pd.Series) else pd.Series(dict(against))
        return Given("table", {}, {}, {}, table=_checked_table(table))
    raise TypeError(
        "against= takes a fitted SuperGLM, a fitted SuperLSS, or a table: a dict or "
        f"a pandas Series from values, bands or levels to relativities; got {against!r}"
    )


def _from_terms(label: str, predictors: Iterable[tuple]) -> Given:
    """NEON: The splines, the sets of levels and the interactions of the predictors."""
    from superglm._link_display import link_name
    from superglm.features.categorical import Categorical
    from superglm.features.ordered_categorical import OrderedCategorical
    from superglm.features.spline import _SplineBase

    curves, levels, crossed, links = {}, {}, {}, {}
    for parameter, beta, specs, interactions, groups, link in predictors:
        links[parameter] = link_name(link)
        for name, spec in {**specs, **interactions}.items():
            own = np.concatenate([beta[g.sl] for g in groups if g.feature_name == name])
            if isinstance(spec, _SplineBase):
                curve = _main_curve(name, spec, own, interactions, groups, beta)
                curves[parameter, name] = _in_seconds(curve, spec)
            elif isinstance(spec, Categorical | OrderedCategorical):
                levels[parameter, name] = _level_logs(spec, own)
            elif name in interactions:
                parts = zip(spec.parent_names, _parts(spec, specs, own) or (None, None))
                crossed[parameter, _crossing(spec)] = {
                    column: _by_original(specs[column], part) if isinstance(part, dict) else part
                    for column, part in parts
                }
    return Given(label, curves, levels, crossed, links)


def _crossing(ispec: Any) -> frozenset:
    """What an interaction crosses: each column, with the stretch of it."""
    return frozenset(zip(ispec.parent_names, getattr(ispec, "_stretch", (None, None)), strict=True))


def _parts(ispec: Any, specs: Mapping[Hashable, Any], beta: NDArray) -> tuple[Any, Any] | None:
    """A fitted interaction's two parts (``Given.crossed``); None for a kind that takes no cap."""
    from superglm.features import interaction as kinds
    from superglm.features._interaction_rules import level_rows
    from superglm.model.separated_levels import separated_labels

    def part(column: Hashable, spline: Any, read: Callable[[NDArray], NDArray], *held: Any) -> Any:
        spec = specs[column]
        if spec._term_kind == "ordered":
            return dict(zip(_levels(spec), level_rows(spec, spline, read), strict=True))
        curve = _spline_curve(spline, read, np.clip(np.ravel(held), *spline.fitted_boundary))
        return _in_seconds(curve, spec)

    if isinstance(ispec, kinds.CategoricalInteraction):
        read = ispec.reconstruct(beta)
        logs = dict(zip(read["pairs"], read["pair_log_relativities"], strict=True))
        none = {*separated_labels(ispec), *read["pruned_pairs"]}  # with no rows, or no responses
        logs = {pair: log for pair, log in logs.items() if pair not in none}
        return _by_pair(logs, read["levels1"], read["levels2"])
    if isinstance(ispec, kinds.SplineCategorical):
        read = partial(ispec.level_log_deviations, beta=beta)
        held = getattr(ispec, "_level_clip", {}).values()
        curves = part(ispec.spline_name, ispec._spline_spec, read, *held)
        levels = [ispec._base_level, *ispec._non_base]
        return curves, dict(zip(levels, np.eye(len(levels))[:, 1:], strict=True))
    if isinstance(ispec, kinds.TensorInteraction):
        left, right = cast(Any, (ispec._marginal1, ispec._marginal2))
        own = beta if ispec._R_inv is None else ispec._R_inv @ beta
        own = own.reshape(ispec._p1, ispec._p2)
        rows = ispec._centered_marginal_dense
        first = left.raw_basis_eval.__self__, lambda x: rows(x, left) @ own
        second = right.raw_basis_eval.__self__, lambda x: rows(x, right)
        return part(ispec.feat1_name, *first), part(ispec.feat2_name, *second)
    return None


def _by_pair(
    logs: Mapping[Hashable, float], first: Sequence[Hashable], second: Sequence[Hashable]
) -> tuple[dict, dict]:
    """Two factors' parts of log relativities by pair of levels, NaN for a pair that has none.

    A pair with either base, the first of its levels, is at 0.
    """
    at_base = {(a, b): 0.0 for a in first for b in second if a == first[0] or b == second[0]}
    logs = {**at_base, **logs}
    rows = {a: np.array([logs.get((a, b), np.nan) for b in second]) for a in first}
    return rows, dict(zip(second, np.eye(len(second)), strict=True))


def logs_of_pairs(ispec: Any) -> NDArray:
    """The given interaction's log relativity at each pair of levels of ``ispec``, NaN for none."""
    logs = []
    for a, b in ispec._pairs:
        along, across = ispec._given[0][a], ispec._given[1][b]
        logs.append(along[across != 0.0] @ across[across != 0.0])
    cap = next(rule for rule in rules_of(ispec) if rule.against is not None)
    says = f"Interaction '{':'.join(ispec.parent_names)}': {cap.describe()} has no relativity for"
    free = [pair for pair, log in zip(ispec._pairs, logs, strict=True) if np.isnan(log)]
    if len(free) == len(logs):
        raise ValueError(
            f"{says} any of its pairs of levels. Give one as the levels are written, or drop the cap"
        )
    if free:
        warn_feature(f"{says} {free}, which it leaves free", None)
    return np.array(logs)


def _levels(spec: Any) -> list[Hashable]:
    """A factor's levels, its base first, or an ordered term's in order."""
    if spec._term_kind == "categorical":
        return [spec._base_level, *spec._non_base]
    return sorted(spec._smooth_levels, key=spec._level_to_value.__getitem__)


def _main_curve(
    name: Hashable, spec: Any, own: NDArray, interactions: Mapping, groups: Any, beta: NDArray
) -> GivenCurve:
    """Return a spline term's reported curve, including any ``sz`` population-curve shift.

    Ensures ``Constraint.fit.cap(..., against=...)`` and ``given()`` read the population curve
    rather than raw main-effect coefficients when an ``sz`` term omits sparse levels.
    """
    from superglm.features.factor_smooth import population_curve_shift, population_curve_terms

    beside = [cast(Any, term._spline) for _, term in population_curve_terms(name, interactions)]

    def read(x: NDArray) -> NDArray:
        shift = population_curve_shift(name, spec, x, interactions, groups, beta)
        return spec.score(x, beta=own) + shift

    places = [at for each in beside for at in (*each.fitted_boundary, *each.fitted_knots)]
    return _spline_curve(spec, read, places, max(spec.degree, *(each.degree for each in beside), 0))


def _spline_curve(
    spec: Any,
    read: Callable[[NDArray], NDArray],
    places: Iterable[float] = (),
    degree: int | None = None,
) -> GivenCurve:
    """Return ``read(x)`` as a ``GivenCurve``, held flat past an ``extrapolation="error"`` range or one closed turn."""
    ends = spec.fitted_boundary
    one_turn = spec.extrapolation == "error" or spec.period is not None
    held = ends if one_turn else (-np.inf, np.inf)
    curve = GivenCurve.read(
        lambda x: read(np.clip(x, *held)),
        [*ends, *spec.fitted_knots, *(p.at for p in points_of(spec)), *cuts_of(spec), *places],
        spec.degree if degree is None else degree,
    )
    return replace(curve, period=spec.period)


def _in_seconds(curve: GivenCurve, spec: Any) -> GivenCurve:
    """Rescale ``curve``'s axis endpoints from ``spec``'s recorded date unit to seconds."""
    return replace(curve, ends=curve.ends / PER_SECOND[getattr(spec, "_dates_in", "s")])


def _level_logs(spec: Any, beta: NDArray) -> dict[Hashable, float]:
    """The log relativities a fitted term gives its levels, less those its rows did not determine."""
    from superglm.model.separated_levels import separated_labels

    read = spec.reconstruct(beta)
    pinned = (*read.get("pinned_levels", ()), *read.get("pinned_specials", ()))
    unknown = {*pinned, *separated_labels(spec)}
    logs = read[
        "level_log_relativities" if "level_log_relativities" in read else "log_relativities"
    ]
    return _by_original(spec, {level: log for level, log in logs.items() if level not in unknown})


class _GroupName(str):
    """Reference-model group label, distinct from an original level sharing the same name."""


def _by_original(spec: Any, given: Mapping[Hashable, Any]) -> dict[Hashable, Any]:
    """Expand a fitted term's level map so each merged original level inherits its group value."""
    groups = {} if spec._grouping is None else spec._grouping.original_to_group
    members = {} if spec._grouping is None else spec._grouping.group_to_originals
    # A name shared by a group and an original level stands for the original level, taking its
    # own group's value (or none if unknown).
    named = {
        _GroupName(level) if level in members else level: own
        for level, own in given.items()
        if level not in groups
    }
    return named | {level: given[group] for level, group in groups.items() if group in given}


def given_at(
    spec: Any, given: Mapping[Hashable, Any], levels: Iterable[Hashable], *, table: bool = False
) -> dict[Hashable, list]:
    """Return reference values from ``given`` for each of this model's ``levels``.

    A merged level collects the reference values of its constituent original levels. Its own
    group name is used as a fallback only when none of those has a value, no original level
    shares that name, and it is not a reference-model group name (``_GroupName``); for a plain
    ``table`` lacking any non-group original names, lookup falls back directly to group names.
    """
    from superglm.features.ordered_categorical import _declared_matcher

    grouping = spec._grouping
    members = {} if grouping is None else grouping.group_to_originals
    originals = {} if grouping is None else grouping.original_to_group
    # A grouping holds its members' labels as text.
    match = _declared_matcher(list(given), numeric_strings=grouping is not None)

    def known(names: Iterable[Hashable], group: bool = False) -> list:
        found = [own for own in map(match, names) if own in given]
        return [given[own] for own in found if not (group and isinstance(own, _GroupName))]

    if table and not known(originals.keys() - members.keys()):
        members, originals = {}, {}
    return {
        level: known(members.get(level, ()))
        or known(() if level in originals else (level,), level in members)
        for level in levels
    }


# Two levels given one value by the reference fit can differ by float64 rounding (4e-16 seen);
# on the log scale, 1e-9 is one part in a billion of the relativity.
_SAME = 1e-9


def by_level(spec: Any, given: Mapping[Hashable, NDArray]) -> dict[Hashable, NDArray]:
    """Map ``given`` to this model's levels, taking a merged level's shared value or NaN."""
    none = np.full(len(next(iter(given.values()))), np.nan)
    return {
        level: own[0]
        if own and all(np.allclose(each, own[0], 0.0, _SAME, equal_nan=True) for each in own)
        else none
        for level, own in given_at(spec, given, _levels(spec)).items()
    }


def _pairs_by_level(specs: Sequence[Any], parts: Sequence[Mapping]) -> tuple[dict, dict]:
    """Re-index two crossed factors' reference parts onto this model's levels in either order.

    A merged pair takes the log relativity shared by its constituent reference pairs, or NaN
    when they disagree or any is missing.
    """
    a, b = (np.array([*part.values()]) for part in parts)
    none = (np.isnan(a) @ (b != 0.0).T) | ((a != 0.0) @ np.isnan(b).T)
    logs = np.where(none, np.nan, np.nan_to_num(a) @ np.nan_to_num(b).T)
    least, most = logs, logs
    for spec, part in zip(specs, parts, strict=True):
        places = given_at(spec, {level: i for i, level in enumerate(part)}, _levels(spec)).values()
        none = np.full(least.shape[1], np.nan)
        least = np.array([least[at].min(axis=0) if at else none for at in places]).T
        most = np.array([most[at].max(axis=0) if at else none for at in places]).T
    first, second = map(_levels, specs)
    shared = np.where(most - least <= _SAME, least, np.nan)
    return dict(zip(first, shared)), dict(zip(second, np.eye(len(second))))


def _checked_table(table: pd.Series) -> pd.Series:
    """NEON: A table by numbers, by bands or by levels, in order; refuses one that is none of them."""
    labels = pd.Index(table.index.tolist(), tupleize_cols=False)  # a pair of levels is one label
    table = pd.Series(table.to_numpy(dtype=np.float64), index=labels)
    bands = isinstance(table.index, pd.IntervalIndex)
    if bands or pd.api.types.is_numeric_dtype(table.index):
        table = table.sort_index()
    index = table.index
    meet = not bands or (
        index.is_non_overlapping_monotonic and np.array_equal(index.left[1:], index.right[:-1])
    )
    numbers = np.isfinite(table).all()
    if len(table) < 2 or not (meet and index.is_unique and numbers) or index.hasnans:
        raise ValueError(
            "NEON: against= needs a table of two or more values, levels, or bands that meet, each "
            "given once with a finite number"
        )
    return table


def _read_table(table: pd.Series, cap: ConstraintSpec) -> Given:
    """NEON: A checked table as effects on ``cap``'s link, straight between numbers on that scale."""
    if cap._shown.no_effect and not (table > 0).all():
        raise ValueError(
            f"NEON: {cap.describe()} bounds {cap._shown.number}, so its table needs numbers above 0"
        )
    logs, index, curves = cap._on_predictor(table.to_numpy()), table.index, {}
    if isinstance(index, pd.IntervalIndex):
        left, right = as_numbers(index.left), as_numbers(index.right)
        at = left[1:]
        steps = GivenCurve.read(
            lambda x: logs[np.searchsorted(at, x)], at, 0, index.closed == "right"
        )
        curves[None] = replace(steps, span=(left[0], right[-1]))
    elif pd.api.types.is_numeric_dtype(index):
        curves[None] = GivenCurve.read(lambda x: np.interp(x, index, logs), index, 1)
    return Given("table", curves, {None: dict(zip(index, logs, strict=True))}, {})


def round_the_circle(part: Any, spec: Any, rule: str, x: ArrayLike) -> Any:
    """Read a given curve over ``spec``'s range round whichever circle either curve has.

    A closed comparator is read round its own circle everywhere; an open comparator is read once
    round ``spec``'s circle with a straight bridge from its last value to its first (refusing one
    longer than a turn under ``rule``). Returns ``part`` unchanged when neither has a period. Uses
    the span of ``x`` when ``spec`` has no explicit boundary.
    """
    if not isinstance(part, GivenCurve) or (period := part.period or period_of(spec)) is None:
        return part
    x = np.asarray(x, dtype=np.float64)
    lo, hi = spec._explicit_boundary or (np.nanmin(x), np.nanmax(x))
    first, last = part.span or part.cuts[[0, -1]]
    gap, beside = first + period - last, 1e-12 * max(abs(first), abs(last), period)
    if not (np.isfinite(gap) and gap >= -beside):
        raise ValueError(
            f"{rule} is against {first:.12g} to {last:.12g}, more than one turn of "
            f"period={period:.12g}. Refit the comparator model with period={period:.12g}, "
            "or pass a table of one turn."
        )
    change = (part(np.array([first])) - part(np.array([last])))[0]
    jump = (last, first, change) if np.max(np.abs(change)) > _STEP else None
    # Take the left piece at a cut, except for half-open [a, b) bands.
    below = part.closed_right or not part.steps

    def read(x: NDArray) -> NDArray:
        x = np.clip(x, lo + beside, hi - beside if below else hi + beside)
        at = first + np.mod(x - first, period)
        past = np.clip((at - last) / gap, 0.0, 1.0) if gap > beside else np.zeros_like(at)
        return part(np.minimum(at, last)) + np.multiply.outer(past, change)

    turns = np.arange(np.floor((lo - last) / period), np.ceil((hi - first) / period) + 1.0)
    cuts = np.add.outer(period * turns, [first, last, *part.cuts])
    cuts = cuts[(cuts > lo + beside) & (cuts < hi - beside)]
    curve = GivenCurve.read(read, [lo, hi, *cuts], max(part.degree, 1), below)
    return replace(curve, jump=jump)


def say_apart(name: Hashable, column: Hashable, number: NumberScale, given: GivenCurve) -> None:
    """Warn when ``column`` has disjoint training ranges here and in the model passed to ``against=``.

    Call on the main thread so ``warn_caller`` attributes the warning to the fit call.
    """
    lo, hi = given.cuts[[0, -1]]
    if number.lo > hi or lo > number.hi:
        warn_caller(
            f"Cap on {name!r}: {column!r} runs from {_fmt(number.lo)} to {_fmt(number.hi)} "
            f"here and from {_fmt(lo)} to {_fmt(hi)} in the model passed to against=, with no "
            "value in common. That model's curve is read at this model's training average, "
            "outside the values it was fitted on, along its straight line. If the two models "
            "count this column from different origins, use one fixed origin in both (for "
            "example, years since 2020)."
        )


def read_given(
    spec: Any,
    name: Hashable,
    parameter: str,
    x: NDArray,
    number: Callable[[Hashable], NumberScale | None],
) -> None:
    """Attach ``parameter``'s comparator curve or level table to a capped term before building.

    ``x`` is the term's column as its curve reads it; ``number(column)`` returns a numeric term's
    ``NumberScale`` over training rows that hold both values, or ``None``. When the model passed
    to ``against=`` pairs this term with a number, its curve is shifted to that average so both
    curves represent the same value.
    """
    cap = next((rule for rule in rules_of(spec) if rule.against is not None), None)
    if cap is None:
        return
    levels, against = spec._term_kind != "spline", cap.against.on(cap, parameter)
    read = against.levels if levels else against.curves
    spec._given = read.get((parameter, name), read.get(None))
    if spec._given is None:
        found, by = ("numbers by level", "level") if levels else ("curve", "value or band")
        raise ValueError(
            f"{cap.describe()} has no {found} for this term on the {parameter}. Give against= a "
            f"model that has, or a table by {by}"
        )
    if isinstance(spec._given, GivenCurve):
        table = against.label == "table"
        remedy = "the table's values in seconds" if table else "a refitted comparator model"
        refuse_counts(spec, name, spec._given.cuts, f"pass {remedy}")
    crossed = [
        (other, parts[name], part)
        for (owner, _), parts in against.crossed.items()
        if owner == parameter and name in parts
        for other, part in parts.items()
        if other != name
    ]
    for other, along, across in () if cap.interactions else crossed:
        own = number(other) if isinstance(across, GivenCurve) else None
        if own is not None:
            say_apart(name, other, own, across)
            weights = np.append(1.0, across(np.array([own.centre])))
            spec._given = weighed(side_by_side([spec._given, along]), weights)
    close = partial(round_the_circle, spec=spec, rule=cap.describe(), x=x)
    spec._given = close(spec._given)
    spec._given_crossed = [
        (other, close(along), across) for other, along, across in crossed if cap.interactions
    ]


def side_by_side(parts: Sequence[Any]) -> Any:
    """Several parts along one column as one: curves, or a row for each level that all have."""
    if isinstance(parts[0], dict):
        levels = [level for level in parts[0] if all(level in part for part in parts)]
        return {level: np.hstack([part[level] for part in parts]) for level in levels}
    curve = GivenCurve.read(
        lambda x: np.column_stack([part(x) for part in parts]),
        np.concatenate([part.cuts for part in parts]),
        max(part.degree for part in parts),
    )
    return replace(curve, period=parts[0].period)


def weighed(given: Any, weights: Any) -> Any:
    """Combine stacked reference parts along one column into a single part using ``weights``."""
    if isinstance(given, GivenCurve):
        return replace(given, pieces=given.pieces @ weights)
    return {level: logs @ weights for level, logs in given.items()}


def given_slice(spec: Any, given: Any, weights: Any) -> Any:
    """The term with its cap against the parts ``given``, weighed."""
    slice_ = copy.copy(spec)
    slice_._given = weighed(given, weights)
    return slice_


def read_given_crossing(
    ispec: Any, name: Hashable, parameter: str, parents: Sequence[tuple]
) -> None:
    """Give an interaction whose cap is against another that one, before its build.

    ``parents`` holds each parent's spec, column array and margin-centring weights.
    Both interactions are measured from the same baseline: a curve's mean over
    this model's rows (under its margin-centring weights), a number's training
    average (plain over positive-weight rows that have both values, weighted only
    under ``weight_semantics="frequency"``), a factor's base level, or outside a
    stretch.
    """
    cap = next((rule for rule in rules_of(ispec) if rule.against is not None), None)
    if cap is None:
        return
    specs = [spec for spec, _, _ in parents]
    try:
        against = cap.against.on(cap, parameter)
    except ValueError as exc:
        raise ValueError(f"Interaction {name!r}: {exc}") from None
    parts = against.crossed.get((parameter, _crossing(ispec)), {})
    parts = [parts.get(column) for column in ispec.parent_names]
    factors = all(spec._term_kind == "categorical" for spec in specs)
    if None in against.levels and factors:  # A pair table uses this model's level names.
        parts = list(_by_pair(against.levels[None], *map(_levels, specs)))
    elif factors and all(isinstance(own, dict) for own in parts):
        parts = list(_pairs_by_level(specs, cast(Any, parts)))
    else:
        both = zip(specs, parts)
        parts = [by_level(spec, own) if isinstance(own, dict) else own for spec, own in both]
    curves = "spline", "numeric"
    kinds = [GivenCurve if spec._term_kind in curves else dict for spec in specs]
    if not all(map(isinstance, parts, kinds)):
        raise ValueError(
            f"Interaction {name!r}: {cap.describe()} has nothing to follow on the {parameter}. "
            "Give against= a model that crosses the same two terms, on the same stretch, or, for "
            "two factors, a table by pairs of levels"
        )
    ispec._given = []
    ends = getattr(ispec, "_stretch", (None, None))
    for part, (spec, x, weight), end in zip(parts, parents, ends, strict=True):
        if spec._term_kind == "numeric":
            z, part = np.asarray(x, dtype=np.float64), cast(Any, part)
            number = number_scale(z, weight, getattr(ispec, "_claims_at", None))
            part = part.less_average(np.array([number.centre]), None)
            # A constant numeric column has no slope to constrain, so zero out the target.
            varies = float(number.spread > 0.0)
            ispec._given.append(replace(part, pieces=varies * part.pieces))
            continue
        if isinstance(part, GivenCurve):
            if not end:
                x = on_axis(spec, x)
                part = round_the_circle(part, spec, cap.describe(), x).less_average(x, weight)
            ispec._given.append(part)
            continue
        levels = _levels(spec)
        lacking = [level for level in levels if np.isnan(part[level]).all()]
        if lacking and not factors:
            raise ValueError(
                f"Interaction {name!r}: {cap.describe()} has relativities missing for {lacking}. "
                "Group those levels with others, or drop the cap"
            )
        rows = np.array([part[level] for level in levels])
        if spec._term_kind == "categorical":
            rows = rows - rows[0]
        elif not end:
            at = [spec._level_to_value[level] for level in levels]
            counts = np.bincount(np.searchsorted(at, x), weight, len(at))
            rows = rows - counts @ rows / np.sum(counts)
        ispec._given.append(dict(zip(levels, rows, strict=True)))


def cap_shifts(spec: Any, levels: Sequence[Hashable]) -> NDArray:
    """What ``against=`` adds to a cap's floor, and to its ceiling, at each of ``levels``.

    Both curves are measured from the base level. A group of levels is held to each it
    has a relativity for. NaN at a level with none.
    """
    against = next((rule.against for rule in rules_of(spec) if rule.against is not None), None)
    if against is None:
        return np.zeros((2, len(levels)))
    every = (*levels, spec._base_level)
    given = given_at(spec, spec._given or {}, every, table=against.label == "table")
    least, most = np.array(
        [(min(own), max(own)) if own else (np.nan,) * 2 for own in map(given.get, every)]
    ).T
    return np.array([most[:-1] - least[-1], least[:-1] - most[-1]])


def say_free_levels(spec: Any) -> None:
    """Say which levels of a built term its cap does not hold, and refuse one that holds none."""
    if not isinstance(getattr(spec, "_given", None), Mapping):
        return
    cap = next(rule for rule in rules_of(spec) if rule.kind == "cap")
    free = np.isnan(cap_shifts(spec, spec._non_base)[0])
    if free.all():
        raise ValueError(
            f"{cap.describe()} needs a relativity for the base level, {spec._base_level!r}, and "
            "for one more; choose a base level it has one for, with base="
        )
    if free.any():
        names = [level for level, is_free in zip(spec._non_base, free, strict=True) if is_free]
        warn_feature(f"{cap.describe()} has no relativity for {names}, which it leaves free", None)


def closest_miss(A: NDArray, b: NDArray) -> float:
    """By how much the closest coefficients to the rows ``A c >= b`` miss a limit, or 0.

    The rows bounded by 0, a shape's, are met: only the limits give.
    """
    # Halfway between a floor and a ceiling, where the least squares fall, is often in reach.
    if np.all(A @ np.linalg.lstsq(A, b)[0] >= b):
        return 0.0
    n = A.shape[1]
    closest = linprog(
        np.append(np.zeros(n), 1.0),
        A_ub=-np.column_stack([A, b != 0.0]),
        b_ub=-b,
        bounds=[(None, None)] * n + [(0.0, None)],
    )
    return closest.x[-1] if closest.x is not None and closest.x[-1] > _MISS else 0.0


def meetable(name: Hashable, spec: Any, rows: LinearConstraintSet) -> bool:
    """Return whether coefficients can meet ``rows``; raise ``ValueError`` if not.

    Without ``against=`` or an anchor, the zero curve is feasible and this returns ``True``.
    If the term has a change point to search for, an unmeetable rule returns ``False`` and
    stores the refusal message on ``spec._unmet`` so the initial fit can run unconstrained.
    """
    rules = rules_of(spec)

    def moved(change: float, digits: int) -> str:
        factor = next(iter(rules))._shown.no_effect
        return f"{100 * np.expm1(change):.{digits}g}%" if factor else f"{change:.{digits}g}"

    anchored, refusal = any(rule.kind == "anchor" for rule in rules), None
    if (rules.against or anchored) and (miss := closest_miss(rows.whole, rows.b)):
        remedy = "move an anchor or change its value" if anchored else "widen the cap"
        if (jump := getattr(getattr(spec, "_given", None), "jump", None)) is not None:
            last, first, change = jump
            remedy = (
                f"the comparator changes by {moved(change, 3)} from {last:.12g} "
                f"to {first:.12g}, across the join, where a curve with "
                f"period={spec.period:.12g} runs through and cannot stay within the limits on "
                f"these knots; refit an open comparator model with period=, {remedy}"
            )
        elif getattr(getattr(spec, "_given", None), "steps", False) and not points_of(spec):
            # The comparator curve jumps, while this term has no jump of its own.
            remedy = (
                "the comparator curve jumps, and a smooth curve without a jump cannot stay inside "
                f"a narrow cap there: add .jump(at=) at the jump, {remedy}"
            )
        elif (
            rules.against
            and len(rules) == 1
            and not isinstance(spec._given, dict)
            and rules.rules[0].against.label != "table"
        ):
            # A curve with no other rule can take the comparator's shape on the same knots;
            # factors and tables have no knots, and another rule may conflict with it regardless.
            remedy = (
                "a curve whose knots or boundary differ between models can miss a narrow cap: "
                f"pass the same knots= and boundary= in both models, {remedy}"
            )
        refusal = (
            f"Feature {name!r}: nothing meets {rules.describe()}. The closest misses by "
            f"{moved(miss, 2)}; {remedy}, or drop a rule"
        )
    if to_find(spec):
        spec._unmet = refusal
    elif refusal is not None:
        raise ValueError(refusal)
    return refusal is None
