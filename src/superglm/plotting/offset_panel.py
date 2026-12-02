"""Locked panels: a model's offset, and terms a "Refit offsets" clone holds fixed.

An offset is a term whose coefficient is fixed at 1, so its panel is the line
``log relativity = offset``: a factor ``exp(offset)`` drawn on a log axis
against the offset itself, with no interval because nothing is estimated.
A clone returned by ``EditorSession.refit_with_edited_offset`` also holds the
edited terms at their edited curves; each is drawn as a locked panel from the
curves stored on the clone, and its ``"(offset)"`` panel shows the caller's
own offset alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm.offset_input import OFFSET

OFFSET_LABEL = "fixed at 1, not estimated"
HELD_LABEL = "held at the edit, not estimated"
#: The editor's tag for a refit that holds edited terms as an offset.
EDITOR_OFFSET_V1 = "superglm.editor.offset.v1"
EDITOR_OFFSET_V2 = "superglm.editor.offset.v2"
#: Display bins the density strip is binned into before smoothing.
_DENSITY_BINS = 400


@dataclass(frozen=True)
class LockedPanel:
    """One locked panel: the offset (``kind="offset"``) or a held term (``kind="held"``).

    ``x`` is a numeric grid, or ``levels`` the categories, with
    ``log_relativity`` beside them on the link scale. ``density`` is the fit
    rows' weight density over ``density_x``, or None.
    """

    name: str
    kind: str
    label: str
    log_relativity: NDArray
    x: NDArray | None = None
    levels: list[str] | None = None
    density_x: NDArray | None = None
    density: NDArray | None = None
    note: str | None = None
    # Read as a term inference by the figure's knot legend; a locked panel has none.
    spline: None = None

    @property
    def relativity(self) -> NDArray:
        return np.exp(self.log_relativity)


def _binned_density(values: NDArray, weights: NDArray, grid: NDArray) -> NDArray:
    """A weight density on ``grid``, peak 1: a Gaussian smooth of the binned weights.

    Binning before smoothing is the binned kernel estimator (Wand 1994, "Fast
    computation of multivariate kernel estimators", *J. Comput. Graph. Stat.*
    3, 433-445), here with simple binning: a pass over the rows and a small
    grid-by-bin product, so it never forms a grid-by-row matrix.
    """
    lo, hi = float(grid[0]), float(grid[-1])
    if not hi > lo:
        return np.zeros_like(grid)
    edges = np.linspace(lo, hi, _DENSITY_BINS + 1)
    mass, _ = np.histogram(values, bins=edges, weights=weights)
    centres = (edges[:-1] + edges[1:]) / 2.0
    bandwidth = 0.03 * (hi - lo)
    kernel = np.exp(-0.5 * ((grid[:, None] - centres[None, :]) / bandwidth) ** 2)
    density = kernel @ mass
    peak = float(density.max())
    return density / peak if peak > 0.0 else np.zeros_like(density)


def _editor_tag(model) -> dict[str, Any] | None:
    tag = getattr(model, "_editor_offset", None)
    return tag if isinstance(tag, dict) else None


def _user_offset(model) -> tuple[NDArray | None, str | None]:
    """The caller's own offset on the fit rows, and a note when it cannot be separated."""
    fit_offset = getattr(model, "_fit_offset", None)
    tag = _editor_tag(model)
    if tag is None:
        return fit_offset, None
    if tag.get("format") == EDITOR_OFFSET_V2:
        user = tag.get("user_offset")
        return (None if user is None else np.asarray(user, dtype=np.float64)), None
    held = ", ".join(map(str, tag.get("terms", [])))
    return fit_offset, (
        f"This offset includes the held terms ({held}); the refit was saved without their "
        "curves, so they cannot be drawn apart"
    )


def _offset_panel(model, n_points: int) -> LockedPanel | None:
    offset, note = _user_offset(model)
    if offset is None:
        return None
    values = np.asarray(offset, dtype=np.float64)
    lo, hi = float(values.min()), float(values.max())
    grid = np.linspace(lo, hi, n_points) if hi > lo else np.linspace(lo - 1.0, lo + 1.0, n_points)
    weights = getattr(model, "_fit_weights", None)
    density = (
        None
        if weights is None or len(weights) != len(values)
        else _binned_density(values, np.asarray(weights, dtype=np.float64), grid)
    )
    return LockedPanel(
        name=OFFSET,
        kind="offset",
        label=OFFSET_LABEL,
        log_relativity=grid.copy(),
        x=grid,
        density_x=None if density is None else grid,
        density=density,
        note=note,
    )


def _held_panel(entry: dict[str, Any], n_points: int) -> LockedPanel:
    name = str(entry["name"])
    if entry["kind"] == "levels":
        return LockedPanel(
            name=name,
            kind="held",
            label=HELD_LABEL,
            levels=[str(level) for level in entry["levels"]],
            log_relativity=np.asarray(entry["log_values"], dtype=np.float64),
        )
    if entry["kind"] == "per_unit":
        stored = entry.get("x")
        grid = (
            np.linspace(0.0, 1.0, n_points)
            if stored is None
            else np.asarray(stored, dtype=np.float64)
        )
        return LockedPanel(
            name=name,
            kind="held",
            label=HELD_LABEL,
            x=grid,
            log_relativity=grid * float(entry["slope"]),
        )
    return LockedPanel(
        name=name,
        kind="held",
        label=HELD_LABEL,
        x=np.asarray(entry["x"], dtype=np.float64),
        log_relativity=np.asarray(entry["log_values"], dtype=np.float64),
    )


def locked_panels(model, n_points: int = 200) -> list[LockedPanel]:
    """The model's locked panels in drawing order: held terms, then the offset last."""
    tag = _editor_tag(model)
    held = (
        [_held_panel(entry, n_points) for entry in tag.get("held", [])]
        if tag is not None and tag.get("format") == EDITOR_OFFSET_V2
        else []
    )
    offset = _offset_panel(model, n_points)
    return held if offset is None else [*held, offset]


def locked_payload(panel: LockedPanel, *, show_density: bool) -> dict[str, Any]:
    """A locked panel in ``plot_data``'s main-effect payload shape."""
    if panel.levels is not None:
        effect = pd.DataFrame(
            {
                "level": panel.levels,
                "log_relativity": panel.log_relativity,
                "relativity": panel.relativity,
            }
        )
    else:
        effect = pd.DataFrame(
            {"x": panel.x, "log_relativity": panel.log_relativity, "relativity": panel.relativity}
        )
    density = (
        pd.DataFrame({"x": panel.density_x, "density": panel.density})
        if show_density and panel.density is not None
        else None
    )
    return {
        "name": panel.name,
        "term_kind": panel.kind,
        "effect": effect,
        "smooth_curve": None,
        "density": density,
        "knots": None,
        "bases": None,
        "metadata": {
            "active": True,
            "locked": True,
            "label": panel.label,
            "note": panel.note,
            "alpha": None,
            "centering_mode": "none",
            "edf": 0.0,
            "smoothing_lambda": None,
        },
    }


def draw_locked_panel(ax, ax_density, panel: LockedPanel) -> None:
    """Draw a locked panel: its factor on a log axis, the label, and the density strip."""
    from superglm.plotting.common import (
        _EXP_EDGE,
        _EXP_EDGE_LW,
        _EXP_FILL,
        _LINE_COLOR,
        _LINE_WIDTH,
        _REF_COLOR,
        _REF_LW,
        _style_matplotlib_axis,
    )

    ax.axhline(1.0, linestyle="--", linewidth=_REF_LW, color=_REF_COLOR, zorder=0)
    if panel.levels is not None:
        positions = np.arange(len(panel.levels))
        ax.plot(positions, panel.relativity, "o", color=_LINE_COLOR, zorder=5)
        ax.set_xticks(positions, panel.levels, rotation=45, ha="right")
    else:
        ax.plot(panel.x, panel.relativity, color=_LINE_COLOR, linewidth=_LINE_WIDTH, zorder=5)
    ax.set_yscale("log")
    ax.text(
        0.02,
        0.96,
        panel.label if panel.note is None else f"{panel.label}\n{panel.note}",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        color=_REF_COLOR,
    )
    _style_matplotlib_axis(ax, title=f"{panel.name} (locked)")
    if ax_density is not None and panel.density is not None:
        ax_density.fill_between(
            panel.density_x, 0.0, panel.density, color=_EXP_FILL, alpha=0.95, linewidth=0
        )
        ax_density.plot(panel.density_x, panel.density, color=_EXP_EDGE, linewidth=_EXP_EDGE_LW)
        ax_density.set_ylim(0.0, 1.05)
        ax_density.set_yticks([])
        _style_matplotlib_axis(ax_density, support=True)


__all__ = [
    "HELD_LABEL",
    "OFFSET_LABEL",
    "LockedPanel",
    "draw_locked_panel",
    "locked_panels",
    "locked_payload",
]
