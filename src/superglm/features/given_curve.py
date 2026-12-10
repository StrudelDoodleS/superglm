"""What a cap is measured against: a curve, or levels, read from a fitted model or a table."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.polynomial.chebyshev import chebpts1, chebval, chebvander
from numpy.typing import NDArray
from scipy.optimize import linprog

from superglm._warn import warn_feature
from superglm.features.constraint import rules_of
from superglm.features.points import points_of
from superglm.links import _is_shifted_log_link
from superglm.types import LinearConstraintSet

# How far past a rule, on the log scale, the closest curve may be before the rule is refused.
_MISS = 1e-6


@dataclass(frozen=True, eq=False)
class GivenCurve:
    """A log relativity that is a polynomial between neighbours in ``ends``, and on past both.

    ``pieces`` has a column of Chebyshev coefficients for each. ``steps`` says that they need
    not meet, and ``closed_right`` that the value at an end is the piece's below it, as in a
    band ``(25, 30]``.
    """

    ends: NDArray
    pieces: NDArray
    steps: bool = False
    closed_right: bool = False

    @classmethod
    def read(
        cls, curve: Any, cuts: Any, degree: int, steps: bool = False, closed_right: bool = False
    ) -> GivenCurve:
        """``curve``, a polynomial of ``degree`` between neighbours in ``cuts`` and beyond them."""
        cuts = np.unique(np.asarray(cuts, dtype=np.float64))
        beyond = np.ptp(cuts) or 1.0
        ends = np.concatenate([[cuts[0] - beyond], cuts, [cuts[-1] + beyond]])
        u = chebpts1(degree + 1)
        x = (ends[:-1] + ends[1:] + np.outer(u, np.diff(ends))) / 2
        values = np.asarray(curve(x.ravel())).reshape(x.shape)
        return cls(ends, np.linalg.solve(chebvander(u, degree), values), steps, closed_right)

    @property
    def cuts(self) -> NDArray:
        return self.ends[1:-1]

    @property
    def degree(self) -> int:
        return len(self.pieces) - 1

    def __call__(self, x: NDArray) -> NDArray:
        at = np.searchsorted(self.cuts, x, side="left" if self.closed_right else "right")
        lo, hi = self.ends[at], self.ends[at + 1]
        return chebval((2 * x - lo - hi) / (hi - lo), self.pieces[:, at], tensor=False)


@dataclass(frozen=True, eq=False)
class Given:
    """What ``against=`` read: the curve, or log relativities by level, of each (parameter, term).

    A table's are under None.
    """

    label: str
    curves: Mapping[Hashable, GivenCurve]
    levels: Mapping[Hashable, Mapping[Hashable, float]]


def given(against: Any) -> Given:
    """Read ``against=``, keeping the numbers and not the model."""
    from superglm.distributional.api import SuperLSS
    from superglm.model.api import SuperGLM

    if isinstance(against, SuperGLM):
        mean = ("mean", against.result.beta, against._specs, against._groups, against._link)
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
                    each.compiled.groups,
                    each.link,
                )
                for each in fitted.compiled_predictors
            ],
        )
    if isinstance(against, Mapping | pd.Series):
        return _from_table(against if isinstance(against, pd.Series) else pd.Series(dict(against)))
    raise TypeError(
        "against= takes a fitted SuperGLM, a fitted SuperLSS, or a table: a dict or "
        f"a pandas Series from values, bands or levels to relativities; got {against!r}"
    )


def _from_terms(label: str, predictors: Iterable[tuple]) -> Given:
    """The splines and the sets of levels of the fitted predictors on a log link."""
    from superglm.features.categorical import Categorical
    from superglm.features.ordered_categorical import OrderedCategorical
    from superglm.features.spline import _SplineBase

    curves, levels = {}, {}
    for parameter, beta, specs, groups, link in predictors:
        for name, spec in specs.items() if _is_shifted_log_link(link) else ():
            own = np.concatenate([beta[g.sl] for g in groups if g.feature_name == name])
            if isinstance(spec, _SplineBase):
                curves[parameter, name] = _spline_curve(spec, own)
            elif isinstance(spec, Categorical | OrderedCategorical):
                levels[parameter, name] = _level_logs(spec, own)
    return Given(label, curves, levels)


def _spline_curve(spec: Any, beta: NDArray) -> GivenCurve:
    """A fitted spline as it predicts; flat past a range it refuses to predict past."""
    ends = spec.fitted_boundary
    held = ends if spec.extrapolation == "error" else (-np.inf, np.inf)
    places = [point.at for point in points_of(spec)]
    return GivenCurve.read(
        lambda x: spec.score(np.clip(x, *held), beta),
        [*ends, *spec.fitted_knots, *places],
        spec.degree,
        steps=any(point.kind == "jump" for point in points_of(spec)),
    )


def _level_logs(spec: Any, beta: NDArray) -> dict[Hashable, float]:
    """The log relativities a fitted term gives its levels, less those its rows did not determine."""
    from superglm.model.separated_levels import separated_labels

    read = spec.reconstruct(beta)
    pinned = (*read.get("pinned_levels", ()), *read.get("pinned_specials", ()))
    unknown = {*pinned, *separated_labels(spec)}
    logs = read[
        "level_log_relativities" if "level_log_relativities" in read else "log_relativities"
    ]
    logs = {level: log for level, log in logs.items() if level not in unknown}
    groups = {} if spec._grouping is None else spec._grouping.original_to_group
    return logs | {level: logs[group] for level, group in groups.items() if group in logs}


def _from_table(table: pd.Series) -> Given:
    """A table by numbers, straight between them on the log scale, by bands or by levels."""
    table = pd.Series(table.to_numpy(dtype=np.float64), index=pd.Index(table.index.tolist()))
    bands = isinstance(table.index, pd.IntervalIndex)
    if bands or pd.api.types.is_numeric_dtype(table.index):
        table = table.sort_index()
    index, usable = table.index, (table > 0) & (table < np.inf)
    meet = not bands or (
        index.is_non_overlapping_monotonic and np.array_equal(index.left[1:], index.right[:-1])
    )
    if len(table) < 2 or not (meet and index.is_unique and usable.all()) or index.hasnans:
        raise ValueError(
            "against= needs a table of two or more values, levels, or bands that meet, each given "
            "once with a relativity that is a finite number above 0"
        )
    logs, curves = np.log(table.to_numpy()), {}
    if bands:
        at = index.left[1:]
        curves[None] = GivenCurve.read(
            lambda x: logs[np.searchsorted(at, x)], at, 0, True, index.closed == "right"
        )
    elif pd.api.types.is_numeric_dtype(index):
        curves[None] = GivenCurve.read(lambda x: np.interp(x, index, logs), index, 1)
    return Given("table", curves, {None: dict(zip(index, logs, strict=True))})


def read_given(spec: Any, name: Hashable, parameter: str) -> None:
    """Give a term whose cap is against a curve ``parameter``'s curve, or levels, before its build."""
    cap = next((rule for rule in rules_of(spec) if rule.against is not None), None)
    if cap is None:
        return
    levels = spec._term_kind != "spline"
    read = cap.against.levels if levels else cap.against.curves
    spec._given = read.get((parameter, name), read.get(None))
    if spec._given is None:
        found, by = ("relativities by level", "level") if levels else ("curve", "value or band")
        raise ValueError(
            f"{cap.describe()} has no {found} for this term on the {parameter}. Give against= a model that has, "
            f"on a log link, or a table of relativities by {by}"
        )


def cap_shifts(spec: Any, levels: Sequence[Hashable]) -> NDArray:
    """What ``against=`` adds to a cap's floor, and to its ceiling, at each of ``levels``.

    Both curves are measured from the base level. A group of levels is held to each it
    has a relativity for. NaN at a level with none.
    """
    from superglm.features.ordered_categorical import _declared_matcher

    if not rules_of(spec).against:
        return np.zeros((2, len(levels)))
    logs = spec._given or {}
    # A grouping holds its members' labels as text.
    match = _declared_matcher(list(logs), numeric_strings=spec._grouping is not None)
    members = {} if spec._grouping is None else spec._grouping.group_to_originals
    least, most = np.full((2, len(levels) + 1), np.nan)
    for i, level in enumerate((*levels, spec._base_level)):
        known = [logs[own] for own in map(match, (*members.get(level, ()), level)) if own in logs]
        if known:
            least[i], most[i] = min(known), max(known)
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
    n = A.shape[1]
    closest = linprog(
        np.append(np.zeros(n), 1.0),
        A_ub=-np.column_stack([A, b != 0.0]),
        b_ub=-b,
        bounds=[(None, None)] * n + [(0.0, None)],
    )
    return closest.x[-1] if closest.x is not None and closest.x[-1] > _MISS else 0.0


def refuse_unmeetable(name: Hashable, spec: Any, rows: LinearConstraintSet) -> None:
    """Refuse rows no coefficients meet, saying by how much the closest miss a limit.

    Without ``against=`` the zero curve meets every rule, so there is nothing to ask.
    """
    whole = np.hstack([rows.A, *(part for _, part in rows.linked)])
    if rules_of(spec).against and (miss := closest_miss(whole, rows.b)):
        raise ValueError(
            f"Feature {name!r}: nothing meets {rules_of(spec).describe()}. The closest misses by "
            f"{100 * np.expm1(miss):.2g}%; widen the cap, or drop a rule"
        )
