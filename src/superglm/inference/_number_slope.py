"""Slope summaries for a numeric term varying along a curve (``SplineNumeric``).

``keep_averages`` records, after build, what each linear interaction of the
number adds per unit on average over the training rows (stored on
``SplineNumeric._beside``). ``average_slope`` computes the overall log factor
for one display step averaged over those rows, and ``number_slope`` builds the
full table of total and extra relativities and standard errors used by
``relativities``, ``term_inference``, ``plot`` and ``plot_data``.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from superglm.features.categorical import _codes_against
from superglm.features.interaction import (
    NumericCategorical,
    NumericInteraction,
    SplineNumeric,
    _categorical_build_labels,
)
from superglm.features.missing import LEVEL, numbers_of, valued, without_level
from superglm.features.ordered_categorical import resolve_interaction_parent
from superglm.inference._term_covariance import Determinacy, withhold_undetermined
from superglm.inference._term_types import _safe_exp
from superglm.inference.covariance import covariance_selected_block

if TYPE_CHECKING:
    from superglm.types import GroupSlice


# Interaction classes whose linear predictor is linear in a numeric parent.
_LINES_IN_A_NUMBER = NumericInteraction, NumericCategorical, SplineNumeric


def keep_averages(X: Any, specs: Mapping, interaction_specs: Mapping, weight: NDArray) -> None:
    """Record training-row average per-unit slope contributions on each ``SplineNumeric``.

    Called once separated factor levels are known. Every partner interaction of
    a number is averaged over the same ``weight`` vector, excluding rows in any
    factor level whose own numeric slope has no finite estimate, and rows where
    the numeric column is blank (where its partner is blank, the pair contributes 0).
    """
    slopes = [ispec for ispec in interaction_specs.values() if isinstance(ispec, SplineNumeric)]
    for number in {slope.feat2_name for slope in slopes}:
        own = [slope for slope in slopes if slope.feat2_name == number]
        z = numbers_of(specs[number], X.column_array(number))
        there = valued(specs[number], z)
        z, its = z[there], weight[there]
        columns: dict[Hashable, NDArray] = {}
        kept, levels_out = its, {}
        for name, ispec in interaction_specs.items():
            if not isinstance(ispec, _LINES_IN_A_NUMBER) or number not in ispec.parent_names:
                continue
            first, second = ispec.parent_names
            other = second if first == number else first
            column = resolve_interaction_parent(specs[other], X.column_array(other)[there])[1]
            if first == second:  # Quadratic z * z: a step adds 2 * z * step + step ** 2.
                column = 2.0 * z + own[0]._number.step
            elif isinstance(ispec, NumericCategorical):
                levels = [ispec._base_level, *ispec._non_base]
                labels = _categorical_build_labels(column, specs[other], context=other)
                # 0 denotes the base level, and the trailing index an averaged blank row.
                places = [*ispec._non_base, *[LEVEL] * len(ispec._blank_shares)]
                column = _codes_against(labels, places) + 1
                own_level = np.where(column < len(levels), its, 0.0)
                is_open = _open_levels(ispec, levels, column, z, own_level)
                if is_open.any():
                    shared = np.any(ispec._blank_shares.get(other, 0.0) * is_open[1:])
                    kept = np.where(np.append(is_open, shared)[column], 0.0, kept)
                    levels_out[other] = [levels[i] for i in np.flatnonzero(is_open)]
            columns[name] = column
        if not kept.any():
            kept, levels_out = its, {}
        beside = {name: _average(interaction_specs[name], columns[name], kept) for name in columns}
        for slope in own:
            slope._beside, slope._levels_out = beside, levels_out


def _open_levels(
    ispec: NumericCategorical, levels: list, codes: NDArray, z: NDArray, weight: NDArray
) -> NDArray:
    """Return a boolean mask of levels with no identified numeric slope.

    A level is marked when its positive-weight rows take only one value of ``z``
    or when separation checks flagged it in ``_separated_places``.
    """
    lowest, highest = np.full(len(levels), np.inf), np.full(len(levels), -np.inf)
    seen = weight > 0.0
    np.minimum.at(lowest, codes[seen], z[seen])
    np.maximum.at(highest, codes[seen], z[seen])
    separated = getattr(ispec, "_separated_places", None) or {}
    return (lowest == highest) | np.array([level in separated for level in levels])


def _average(ispec: Any, column: NDArray, weight: NDArray) -> NDArray:
    """Return the weighted mean per-unit contribution of ``ispec`` per coefficient.

    ``column`` holds numeric partner values or 1-based non-base level codes (0 for the base
    and, past the non-base levels, an averaged blank reading each level by its share).
    """
    if isinstance(ispec, SplineNumeric):
        return ispec.average_slope_row(column, weight)
    if isinstance(ispec, NumericCategorical):
        totals = np.bincount(column, weight, len(ispec._non_base) + 2)
        shares = ispec._blank_shares.get(ispec.cat_name, 0.0)
        return (totals[1:-1] + totals[-1] * shares) / weight.sum()
    return np.atleast_1d(weight @ np.asarray(column, dtype=np.float64) / weight.sum())


def _unit_rows(
    slope: SplineNumeric, interaction_specs: Mapping, points: NDArray | None = None
) -> dict[Hashable, NDArray]:
    """Return per-unit contrast rows for every linear term involving ``slope``'s numeric parent.

    When ``points`` are given, all pairs sharing ``slope.parent_names`` (including
    separate stretches) are evaluated at ``points`` rather than averaged.
    """
    rows: dict[Hashable, NDArray] = {slope.feat2_name: np.ones(1)}
    for name, row in slope._beside.items():
        ispec = interaction_specs[name]
        if points is not None and ispec.parent_names == slope.parent_names:
            rows[name] = ispec.slope_rows(points)
            continue
        R_inv = getattr(ispec, "_R_inv", None)
        rows[name] = row if R_inv is None else row @ R_inv
    return rows


def _slices(groups: Sequence[GroupSlice]) -> dict[Hashable, slice]:
    """Map each term name to its coefficient slice, excluding any blank-row level block."""
    return {group.feature_name: group.sl for group in without_level(groups)}


def average_slope(
    name: Hashable, interaction_specs: Mapping, groups: Sequence[GroupSlice], beta: NDArray
) -> tuple[float, list[Hashable]]:
    """Return the training-row average log factor per step and the other partner pairs averaged over."""
    slope, at = interaction_specs[name], _slices(groups)
    rows = _unit_rows(slope, interaction_specs)
    total = sum(float(row @ beta[at[term]]) for term, row in rows.items())
    over = [
        term for term in slope._beside if interaction_specs[term].parent_names != slope.parent_names
    ]
    return slope._number.step * total, over


def number_slope(
    name: Hashable,
    specs: Mapping,
    interaction_specs: Mapping,
    groups: Sequence[GroupSlice],
    beta: NDArray,
    *,
    n_points: int = 200,
    within: tuple[float, float] | None = None,
    covariance_fn: Callable[[], tuple] | None = None,
    determines: Determinacy | None = None,
) -> dict[str, Any]:
    """Return the slope columns reported by ``relativities()`` for ``SplineNumeric`` term ``name``.

    Evaluates along ``x`` (either ``within``, the curve's drawn range, or the
    levels of an ordered parent). Omits standard-error columns when
    ``covariance_fn`` is ``None``, and returns ``NaN`` where the data do not
    determine the slope.
    """
    slope, at = interaction_specs[name], _slices(groups)
    lo, hi = within or slope.drawn
    x = points = np.linspace(lo, hi, n_points)
    parent = specs[slope.feat1_name]
    if parent._term_kind == "ordered":
        x = np.array(parent._declared_smooth_levels, dtype=object)
        points = resolve_interaction_parent(parent, x)[1]
    rows = _unit_rows(slope, interaction_specs, points)
    step = slope._number.step
    # A constant numeric column carries no slope information; withhold its standard errors.
    known = step if slope._number.spread else np.nan
    columns = {"x": x, "per": step}
    for part, own in {"total": rows, "extra": {name: rows[name]}}.items():
        log = step * sum(row @ beta[at[term]] for term, row in own.items())
        columns |= {f"{part}_relativity": _safe_exp(log), f"log_{part}_relativity": log}
        if covariance_fn is not None:
            se = _errors(own, len(x), at, covariance_fn, determines)
            columns[f"se_log_{part}_relativity"] = known * se
    return columns


def _errors(
    rows: Mapping[Hashable, NDArray],
    n: int,
    at: Mapping[Hashable, slice],
    covariance_fn: Callable[[], tuple],
    determines: Determinacy | None,
) -> NDArray:
    """Compute standard errors for the ``n`` linear contrasts defined by ``rows``."""
    covariance, active = covariance_fn()
    read = [group for group in without_level(active) if group.feature_name in rows]
    if not read:
        return np.zeros(n)  # Every contributing term was dropped by selection.
    contrast = np.hstack([np.broadcast_to(rows[g.feature_name], (n, g.size)) for g in read])
    inner = np.concatenate([np.arange(g.start, g.end) for g in read])
    outer = np.concatenate(
        [np.arange(at[g.feature_name].start, at[g.feature_name].stop) for g in read]
    )
    block = covariance_selected_block(covariance, inner)
    se = np.sqrt(np.maximum(np.sum(contrast @ block * contrast, axis=1), 0.0))
    return withhold_undetermined(se, determines, outer, contrast)
