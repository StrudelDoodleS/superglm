"""Post-fit detection and prediction-time disclosure of boundary-driven smooth curves.

``driven_curves`` inspects a predictor's fitted main-effect splines, ordered splines, and
``FactorSmooth`` (``fs``/``sz``) level curves against training responses via
``diagnostics.separation.driven_ranges``, recording any boundary-driven ranges on each term
without altering the fit. ``predicted_on_driven`` counts prediction rows landing on or past
those recorded ranges.

Not here: ``SplineCategorical`` level curves are checked at build and post-fit time by
``SplineCategorical._name_driven_ranges`` in ``features/interaction.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm._warn import quiet_warnings
from superglm.diagnostics.separation import (
    DRIVEN_SHARE,
    UPPER_BOUNDARIES,
    SeparatedCurve,
    SeparatedRange,
    driven_ranges,
    range_text,
)
from superglm.features._spline_runtime import on_axis
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.interaction import SplineCategorical, _level_responses
from superglm.features.missing import numbers_of
from superglm.features.ordered_categorical import (
    OrderedCategorical,
    axis_names,
    resolve_interaction_parent,
)
from superglm.features.spline import _SplineBase
from superglm.links import LogitLink

#: Number of evenly spaced evaluation points used to pre-screen each curve.
_GRID = 256


def _curve_of(spec: Any) -> Any | None:
    """Return the underlying spline of a plain or ordered main-effect term, or ``None``."""
    if isinstance(spec, OrderedCategorical):
        return spec._basis_spline if spec.basis_kind == "spline" else None
    return spec if isinstance(spec, _SplineBase) else None


def _on_curve(spec: Any, column: NDArray) -> NDArray[np.float64]:
    """Map a main-effect column onto its spline axis, returning NaN for blanks and off-curve levels."""
    if isinstance(spec, OrderedCategorical):
        return spec._map_to_numeric(spec._resolved_labels(column))
    return numbers_of(spec, on_axis(spec, column))


def driven_curves(
    specs: Mapping[str, Any],
    interaction_specs: Mapping[str, Any],
    groups: Sequence[Any],
    beta: NDArray,
    frame: Any,
    rows: tuple[NDArray, NDArray, Sequence[str]],
    *,
    link: Any | None = None,
    rises: bool = False,
) -> list[SeparatedCurve]:
    """Find and record plain, ordered, ``fs``, and ``sz`` curves driven to a response boundary.

    Evaluates fitted curves from ``beta`` (without intercept) against ``rows``
    (``(y, sample_weight, boundaries)`` on ``frame``) and stores each hit on the owning term's
    ``_separated_curves``. ``link`` and ``rises`` pass through to ``driven_ranges``. Only curves
    whose range across the spline domain clears the pre-screen threshold are scanned row by row.
    Each ``FactorSmooth`` level is evaluated together with any main-effect spline on the same
    variable, omitting ranges already reported on the main effect.
    """
    y, weights, boundaries = rows
    if not boundaries:
        return []
    # Pre-screen threshold on the linear-predictor span; probit and cloglog saturate much faster than logit.
    least = -0.9 * np.log(DRIVEN_SHARE) if isinstance(link, LogitLink | None) else 0.2
    live = (weights > 0.0) & ~np.isnan(y)
    lower = (y <= 0.0) & ("zero" in boundaries)
    upper = np.zeros(len(y), dtype=bool)
    for name in {*boundaries} - {"zero"}:
        upper |= y >= UPPER_BOUNDARIES[name]

    def ranges(x: NDArray, at: NDArray, read: Callable) -> list[SeparatedRange]:
        at = at[live[at] & np.isfinite(x[at])]
        if not at.size:  # Declared level with no positive-weight finite rows.
            return []
        value, idx = np.unique(x[at], return_inverse=True)
        flags = tuple(
            np.bincount(idx[kind[at]], minlength=len(value)) > 0
            for kind in (lower, upper, ~lower & ~upper)
        )
        level = _level_responses(value, flags, idx, x[at], weights[at], y[at])
        return driven_ranges(level, read, link, rises=rises)

    def coefficients(term: Any) -> NDArray:
        return np.concatenate([beta[g.sl] for g in groups if g.feature_name == term])

    mains: dict[Any, tuple[Callable, list]] = {}
    found: list[SeparatedCurve] = []
    for name, spec in specs.items():
        if (curve := _curve_of(spec)) is None:
            continue
        own = coefficients(name)
        read = partial(curve.score, beta=own if curve is spec else spec._split_beta(own)[0])
        drove: list[SeparatedRange] = []
        if np.ptp(read(np.linspace(curve._lo, curve._hi, _GRID))) >= least:
            x = _on_curve(spec, frame.column_array(name))
            drove = ranges(x, np.arange(len(x)), read)
        # FactorSmooth terms beside an OrderedCategorical read the raw numeric column, not the ordered axis.
        if curve is spec:
            mains[name] = read, drove
        curves = [(None, drove)] if drove else []
        found += _recorded(name, spec, name, curves, axis_names(spec))
    for name, spec in interaction_specs.items():
        if not isinstance(spec, FactorSmooth):
            continue
        main, shared = mains.get(spec.variable, (np.zeros_like, []))
        own, grid = coefficients(name), np.linspace(spec._spline._lo, spec._spline._hi, _GRID // 4)
        moves = np.ptp(spec.level_log_deviations(grid, own) + main(grid)[:, None], axis=0)
        # Levels collapsed onto the population curve have no separate deviation to check.
        apart = [*spec._left_out, *spec._levels_at_population()]
        wide = np.setdiff1d(np.flatnonzero(moves >= least), apart)
        curves = []
        if wide.size:
            columns = (frame.column_array(parent) for parent in spec.parent_names)
            x, codes = spec.validate_prediction_values(*columns)
            order = np.argsort(codes, kind="stable")
            starts = np.searchsorted(codes[order], np.arange(len(spec._levels) + 1))
        for code in wide:
            level = spec._levels[code]

            def read(values: NDArray, level=level) -> NDArray:
                group = np.full(len(values), level, dtype=object)
                return main(values) + spec.score(values, group, own)

            drove = [
                r
                for r in ranges(x, order[starts[code] : starts[code + 1]], read)
                if not any(r.low <= s.high and s.low <= r.high for s in shared)
            ]
            curves += [(level, drove)] if drove else []
        found += _recorded(name, spec, spec.variable, curves)
    return found


def _recorded(name: Any, spec: Any, covariate: Any, curves: list, names: tuple = ()) -> list:
    """Store ``SeparatedCurve`` records on ``spec._separated_curves`` and return them as a list."""
    spec._separated_curves = tuple(
        SeparatedCurve(name, str(covariate), level, tuple(ranges), "", False, names)
        for level, ranges in curves
    )
    return list(spec._separated_curves)


def predicted_on_driven(
    specs: Mapping[str, Any], interaction_specs: Mapping[str, Any], frame: Any, prefix: str = ""
) -> list[str]:
    """Return formatted counts of ``frame`` rows landing on any recorded boundary-driven curve range.

    Ranges touching either end of the training covariate values also match prediction rows past that end.
    """
    told = []
    for name, spec in (*specs.items(), *interaction_specs.items()):
        driven = [
            (curve, r)
            for curve in getattr(spec, "_separated_curves", ())
            for r in curve.ranges
            if r.driven_to is not None
        ]
        if not driven:
            continue
        levels: list = [None]
        if name in specs:
            x, codes = _on_curve(spec, frame.column_array(name)), np.zeros(len(frame))
        else:
            x, group = (frame.column_array(parent) for parent in spec.parent_names)
            if isinstance(spec, SplineCategorical):
                parents = (specs.get(parent) for parent in spec.parent_names)
                x, group = (
                    resolve_interaction_parent(parent, column)[1]
                    for parent, column in zip(parents, (x, group), strict=True)
                )
                with quiet_warnings():  # Unseen-level warnings were already emitted during scoring.
                    codes = spec.level_index(group) + 1
                levels = [spec._base_level, *spec._non_base]
            else:
                x, codes = spec.validate_prediction_values(x, group)
                levels = spec._levels
        for curve, r in driven:
            on = codes == levels.index(curve.level)
            on &= ((x >= r.low) | (r.past < 0)) & ((x <= r.high) | (r.past > 0))
            if count := np.count_nonzero(on):
                level = "" if curve.level is None else f" level {curve.level!r}"
                where = range_text(r, curve)[0] + " or past it" * bool(r.past)
                told.append(f"{prefix + str(name)!r}{level}: {count} at {where}")
    return told
