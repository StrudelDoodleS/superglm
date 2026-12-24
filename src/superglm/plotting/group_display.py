"""Display-only grouped-level projections for main-effect plots."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import EagerFrame
from superglm.features.ordered_categorical import OrderedCategorical, group_axis_position
from superglm.inference._term_types import SmoothCurve, TermInference


@dataclass(frozen=True)
class GroupedTermDisplay:
    """Term projection plus mapping back to original categorical levels."""

    term: TermInference
    source_levels: list[list[str]]
    source_indices: list[list[int]]
    collapsed: bool


def project_grouped_term_for_display(
    model: Any,
    ti: TermInference,
    mode: str = "auto",
) -> GroupedTermDisplay:
    """Return a display projection for a grouped categorical term.

    The returned ``term`` may have grouped labels such as ``"A+B"`` for plotting,
    but the fitted model and inference object remain expanded over original levels.
    """
    resolved = resolve_grouped_level_display(mode, model, ti)
    levels = [str(level) for level in (ti.levels or [])]
    expanded = GroupedTermDisplay(
        term=ti,
        source_levels=[[level] for level in levels],
        source_indices=[[i] for i in range(len(levels))],
        collapsed=False,
    )
    grouping = _grouping_from_model(model, ti)
    if grouping is None or not levels or resolved == "expanded":
        return expanded

    groups = _source_groups(levels, grouping)
    group_indices = [group["indices"] for group in groups]
    if all(len(indices) == 1 for indices in group_indices):
        return expanded

    log_rel = _collapse_array(ti.log_relativity, group_indices)
    if log_rel is None:
        return expanded
    display_levels = [
        str(group["label"]) if len(group["indices"]) > 1 else levels[group["indices"][0]]
        for group in groups
    ]
    display_term = replace(
        ti,
        levels=display_levels,
        log_relativity=log_rel,
        relativity=np.exp(log_rel),
        se_log_relativity=_collapse_array(ti.se_log_relativity, group_indices),
        ci_lower=_collapse_array(ti.ci_lower, group_indices),
        ci_upper=_collapse_array(ti.ci_upper, group_indices),
        spline=None,
        level_is_special=_collapse_special_mask(ti.level_is_special, group_indices),
        smooth_curve=_collapsed_smooth_curve(ti, group_indices),
        # a group's members are one fitted level, so they are flagged alike
        separated=(
            None
            if ti.separated is None
            else np.asarray([bool(np.any(ti.separated[i])) for i in group_indices])
        ),
    )
    return GroupedTermDisplay(
        term=display_term,
        source_levels=[[levels[i] for i in indices] for indices in group_indices],
        source_indices=group_indices,
        collapsed=True,
    )


def resolve_grouped_level_display(mode: str, model: Any, ti: TermInference) -> str:
    """Resolve grouped level display mode for one term."""
    valid = {"auto", "expanded", "collapsed"}
    if mode not in valid:
        raise ValueError(
            f"grouped_level_display={mode!r} is not valid, expected one of {sorted(valid)}."
        )
    if mode != "auto":
        return mode
    grouping = _grouping_from_model(model, ti)
    if grouping is None:
        return "expanded"
    return "collapsed" if _is_ordered_categorical(model, ti) else "expanded"


def grouped_level_exposure(
    display: GroupedTermDisplay | None,
    X: EagerFrame | None,
    sample_weight: NDArray | None,
) -> NDArray | None:
    """Aggregate exposure for displayed categorical levels."""
    if display is None or X is None or sample_weight is None or display.term.name not in X.columns:
        return None
    raw = (
        pd.DataFrame(
            {
                "level": pd.Series(
                    X.column_array(display.term.name),
                    name=display.term.name,
                ).astype(str),
                "sample_weight": sample_weight,
            }
        )
        .groupby("level", sort=False)["sample_weight"]
        .sum()
    )
    return np.asarray(
        [
            float(sum(raw.get(source_level, 0.0) for source_level in source_levels))
            for source_levels in display.source_levels
        ],
        dtype=np.float64,
    )


def _grouping_from_model(model: Any, ti: TermInference) -> Any | None:
    spec = getattr(model, "_specs", {}).get(ti.name) if model is not None else None
    return getattr(spec, "_grouping", None)


def _is_ordered_categorical(model: Any, ti: TermInference) -> bool:
    spec = getattr(model, "_specs", {}).get(ti.name) if model is not None else None
    return isinstance(spec, OrderedCategorical)


def _source_groups(levels: list[str], grouping: Any) -> list[dict[str, Any]]:
    index_by_level = {str(level): i for i, level in enumerate(levels)}
    used: set[int] = set()
    groups: list[dict[str, Any]] = []
    for level in levels:
        index = index_by_level[level]
        if index in used:
            continue
        group_label = str(grouping.original_to_group.get(level, level))
        originals = [
            str(member) for member in grouping.group_to_originals.get(group_label, [level])
        ]
        indices = [index_by_level[original] for original in originals if original in index_by_level]
        if not indices:
            indices = [index]
        groups.append({"label": group_label, "indices": indices})
        used.update(indices)
    return groups


def _collapse_array(values: NDArray | None, groups: list[list[int]]) -> NDArray | None:
    """Average a per-level quantity onto its display groups.

    A group's members carry identical values, so this is a projection. It is
    exact in floating point only for power-of-two group sizes
    (``np.mean([0.1, 0.1, 0.1])`` is ``0.10000000000000002``), so round-trip
    tests need a tolerance except on ``level_x``, which is exact.
    """
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return np.asarray([float(np.mean(arr[indices])) for indices in groups], dtype=np.float64)


def _collapse_special_mask(mask: NDArray | None, groups: list[list[int]]) -> NDArray | None:
    """Collapse the free-level mask onto display groups.

    A group is free only when every member is; a grouping may not mix a special
    with ordered levels, so this is an all-or-nothing test.
    """
    if mask is None:
        return None
    arr = np.asarray(mask, dtype=bool)
    return np.asarray([bool(arr[indices].all()) for indices in groups], dtype=bool)


def _collapsed_smooth_curve(
    ti: TermInference,
    groups: list[list[int]],
) -> SmoothCurve | None:
    """Keep the fitted curve and move each marker to its group's own position.

    The curve is never rebuilt: re-interpolating through collapsed markers
    would draw a shape the model never fitted. A group sits at
    ``group_axis_position``, the definition the spec uses, summed in the same
    order (``_source_groups`` iterates ``group_to_originals[label]``), so the
    round trip is bitwise; do not reorder ``_source_groups``. An all-special
    group has no position on the curve's axis and is dropped; the renderers
    place it from ``level_is_special``.
    """
    curve = ti.smooth_curve
    if curve is None:
        return None
    if curve.level_x is None:
        # Without level positions there is nothing to collapse, and handing the
        # uncollapsed curve to a display term with fewer levels would put the
        # markers and the curve on incompatible axes.
        return None
    level_x = np.asarray(curve.level_x, dtype=np.float64)
    n_levels = len(ti.levels or [])
    special = (
        np.asarray(ti.level_is_special, dtype=bool)
        if ti.level_is_special is not None
        else np.zeros(n_levels, dtype=bool)
    )
    # Position of each smooth display level within level_x.
    smooth_pos = np.cumsum(~special) - 1
    collapsed: list[float] = []
    for indices in groups:
        idx = np.asarray(indices, dtype=np.intp)
        smooth_idx = idx[~special[idx]]
        if smooth_idx.size == 0:
            continue  # an all-free group has no place on the fitted curve
        collapsed.append(group_axis_position(level_x[smooth_pos[smooth_idx]], ti.spline))
    return replace(curve, level_x=np.asarray(collapsed, dtype=np.float64))
