"""Shared styling constants and KDE helpers for plotting."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm.features.missing import LEVEL

if TYPE_CHECKING:
    from superglm._frame import EagerFrame
    from superglm.distributional.terms import ParameterTermEffect
    from superglm.inference._term_types import MissingLevel, SmoothCurve

# ── Matplotlib visual-language constants ───────────────────────────
_LINE_COLOR = "#1768A6"
_LINE_WIDTH = 2.0
_PW_FILL = _LINE_COLOR
_PW_ALPHA = 0.14
_PW_EDGE_ALPHA = 0.3
_PW_EDGE_LW = 0.7
_SIM_FILL = "#74869B"
_SIM_ALPHA = 0.16
_SIM_EDGE_ALPHA = 0.4
_SIM_EDGE_LW = 0.7
_NEUTRAL_FILL = "#D3D9DF"
_EXP_FILL = "#F4D35E"
_EXP_EDGE = "#D8A10F"
_EXP_EDGE_LW = 0.8
_REF_COLOR = "#89939E"
_REF_LW = 0.8
_KNOT_COLOR = _LINE_COLOR
_CAT_BAR_COLOR = _LINE_COLOR
_SPECIAL_COLOR = "#CF6A32"
_CHANGE_POINT_COLOR = "#8B6BA5"
_TEXT_COLOR = "#263445"
_MUTED_COLOR = "#647181"
_GRID_COLOR = "#E5E9ED"

# ── Plotly-specific color overrides ────────────────────────────────
_PLOTLY_LINE_COLOR = _LINE_COLOR
_PLOTLY_PW_FILL = _PW_FILL
_PLOTLY_SIM_FILL = _SIM_FILL
_PLOTLY_EXP_FILL = _EXP_FILL
_PLOTLY_EXP_EDGE = _EXP_EDGE
_PLOTLY_KNOT_COLOR = _KNOT_COLOR
_PLOTLY_CAT_BAR_COLOR = _CAT_BAR_COLOR
_PLOTLY_SPECIAL_COLOR = _SPECIAL_COLOR
_PLOTLY_PAPER = "#FFFFFF"
_PLOTLY_PANEL = "#FFFFFF"
_PLOTLY_GRID = _GRID_COLOR
_PLOTLY_AXIS = "#BDC6CE"
_PLOTLY_TEXT = _TEXT_COLOR
_PLOTLY_FONT = "Avenir Next, Segoe UI, Helvetica Neue, sans-serif"
_PLOTLY_COLORWAY = [
    _LINE_COLOR,
    _SPECIAL_COLOR,
    "#278277",
    "#8B6BA5",
    "#B4913E",
    "#5E819D",
    "#A65572",
    "#5F7653",
]
_PLOTLY_SURFACE_SCALE = [
    [0.0, "#163C8C"],
    [0.22, "#1E67D8"],
    [0.48, "#F8F3E7"],
    [0.72, "#FFD323"],
    [1.0, "#E10600"],
]
_PLOTLY_DENSITY_SCALE = [
    [0.0, "rgba(255, 255, 255, 0.0)"],
    [0.14, "rgba(255, 212, 71, 0.0)"],
    [0.34, "rgba(255, 212, 71, 0.16)"],
    [0.58, "rgba(255, 170, 0, 0.42)"],
    [0.82, "rgba(220, 61, 38, 0.68)"],
    [1.0, "rgba(120, 0, 0, 0.9)"],
]


def _ordered_level_spacing(x: NDArray) -> float:
    """Smallest positive gap between ordered-category level positions.

    Used by both backends to size exposure bars and axis padding when
    ``SmoothCurve.level_x`` places levels at their fitted x-positions
    rather than at consecutive integers.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size <= 1:
        return 1.0
    diffs = np.diff(np.sort(x))
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return 1.0
    return float(diffs.min())


def _ordered_level_step(x: NDArray) -> float:
    """Median positive spacing of ordered level positions (1.0 when unknown)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size < 2:
        return 1.0
    diffs = np.diff(np.sort(arr))
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return 1.0
    return float(np.median(diffs))


def _special_level_positions(
    level_x: NDArray, n_specials: int, *, gap_steps: float = 2.0
) -> NDArray:
    """X positions for free (special) levels, set off after the ordered levels.

    Each special takes one level-step, starting ``gap_steps`` steps past the
    last ordered level so the detached points read as a separate block.  With
    the default ``level_x = 0..K-1`` spacing this puts them on the integer
    positions ``K+1, K+2, ...``, one empty slot clear of the curve.
    """
    if n_specials <= 0:
        return np.empty(0, dtype=np.float64)
    arr = np.asarray(level_x, dtype=np.float64)
    step = _ordered_level_step(arr)
    start = (float(arr.max()) if arr.size else 0.0) + gap_steps * step
    return start + step * np.arange(n_specials, dtype=np.float64)


def _level_positions_with_specials(
    level_x: NDArray, level_is_special: NDArray | None, n_levels: int
) -> NDArray:
    """Positions for every displayed level, ordered levels first.

    ``level_x`` is ``SmoothCurve.level_x`` — the ordered levels only — and
    ``level_is_special`` is the mask parallel to ``TermInference.levels``.
    The result is ``n_levels`` long so callers can zip it against ``levels``
    without plotly truncating to ``min(len(x), len(y))`` and dropping the
    specials from markers, bars and tick labels.
    """
    arr = np.asarray(level_x, dtype=np.float64)
    mask = (
        np.zeros(n_levels, dtype=bool)
        if level_is_special is None
        else np.asarray(level_is_special, dtype=bool)
    )
    if mask.size != n_levels:
        raise ValueError(f"level_is_special has {mask.size} entries for {n_levels} levels.")
    n_ordered = int((~mask).sum())
    if arr.size != n_ordered:
        raise ValueError(
            f"level_x carries {arr.size} positions for {n_ordered} ordered levels; "
            "it must cover the ordered levels only."
        )
    positions = np.empty(n_levels, dtype=np.float64)
    positions[~mask] = arr
    positions[mask] = _special_level_positions(arr, int(mask.sum()))
    return positions


def value_range(values: NDArray) -> tuple[float, float]:
    """Return ``(min, max)`` of ``values``, ignoring blanks."""
    return float(np.nanmin(values)), float(np.nanmax(values))


def level_texts(name: str, X: EagerFrame) -> pd.Series:
    """Return column ``name`` as text labels with blanks mapped to ``"(missing)"``."""
    column = pd.Series(X.column_array(name), name=name)
    return column.astype(str).mask(column.isna(), LEVEL)


def level_weights(name: str, X: EagerFrame, sample_weight: NDArray) -> pd.Series:
    """Sum ``sample_weight`` by ``level_texts``."""
    return pd.Series(sample_weight).groupby(level_texts(name, X).to_numpy(), sort=False).sum()


def blank_place(x: NDArray) -> tuple[float, float]:
    """Return ``(marker_x, divider_x)`` placing a blank-row marker past the upper end of ``x``."""
    low, high = value_range(x)
    step = 0.05 * (high - low) or 1.0
    return high + 2.0 * step, high + step


def blank_name(name: str, level: MissingLevel, value: str | None = None, what: str = "") -> str:
    """Format the legend label for a term's blank-row level, NEON: with its ``value`` as written."""
    if level.held_by is not None:
        return f"{name}[{LEVEL}]: level in {level.held_by!r}"
    return LEVEL if value is None else f"{name}[{LEVEL}]: {value}, {what}"


def link_interval(level: MissingLevel, alpha: float) -> tuple[float | None, float | None]:
    """Return ``(lower, upper)`` for ``level`` on the link scale, or ``(None, None)`` without an SE."""
    import scipy.spatial
    from scipy.stats import norm

    from superglm.inference._term_types import critical_value

    if level.se_log_relativity is None:
        return None, None
    df = getattr(level, "interval_df", None)
    reach = float(norm.isf(alpha / 2.0)) if df is None else critical_value(alpha, df)
    half = reach * level.se_log_relativity
    return level.log_relativity - half, level.log_relativity + half


# Marker shapes ``(matplotlib, plotly)`` for in-range, above-axis, and below-axis blank levels.
_BLANK_SHAPES = (("D", "diamond"), ("^", "triangle-up"), ("v", "triangle-down"))


@dataclass(frozen=True)
class BlankMark:
    """Plot geometry and legend label for a blank-row marker beside a continuous curve.

    Holds the extended y-axis ``axis``, clipped marker height ``at``, lower/upper
    whisker lengths ``arms``, ``(matplotlib, plotly)`` marker ``shape``, and legend ``name``.
    """

    axis: tuple[float, float]
    at: float
    arms: list[list[float]]
    shape: tuple[str, str]
    name: str


def mark_blank(
    name: str,
    level: MissingLevel,
    drawn: Sequence[float],
    value: float,
    *ends: float | None,
    write: Callable[[float], str] = "{:.4g}".format,
) -> BlankMark:
    """Compute a ``BlankMark`` for ``value`` and its optional interval ``ends`` beside ``drawn``.

    Extends the y-axis by at most the curve's own span so the curve keeps at least
    half the height, clipping further values to the edge (a flat curve expands freely).
    NEON: ``write`` turns the value of a clipped mark into the text of its legend.
    """
    held = [value, *(end for end in ends if end is not None and np.isfinite(end))]
    low, high = drawn
    if high - low <= 1e-6 * max(1.0, abs(low), abs(high)):
        low, high = min(low, *held), max(high, *held)
    low, high = low - 0.05 * (high - low), high + 0.05 * (high - low)
    height = high - low
    for inside in (held, held[:1]):
        lower = min(low, min(inside) - 0.05 * height)
        upper = max(high, max(inside) + 0.05 * height)
        if upper - lower <= 2.0 * height:
            break
    else:
        lower, upper = max(lower, low - height), min(upper, high + height)
    at = min(max(value, lower), upper)
    below, above = (value if end is None else end for end in ends)
    return BlankMark(
        axis=(lower, upper),
        at=at,
        arms=[[max(at - max(below, lower), 0.0)], [max(min(above, upper) - at, 0.0)]],
        shape=_BLANK_SHAPES[1 if value > at else 2 if value < at else 0],
        name=blank_name(name, level, None if at == value else write(value), "off the axis"),
    )


def drawn_blank(effect: ParameterTermEffect) -> MissingLevel | None:
    """Return ``effect.missing`` aligned to the chart's plotting scale.

    For a linear numeric term, shifts the blank-row level beside the plotted line
    at the column's training average rather than against 0.
    """
    level = effect.missing
    if level is None or level.average is None:
        return level
    at = float(np.interp(level.average, cast(NDArray, effect.x), effect.effect))
    return replace(
        level,
        log_relativity=at + cast(float, level.log_against_average),
        se_log_relativity=level.se_against_average,
    )


#: Kernel values a density forms at once: a block of rows against the whole grid.
_KDE_BLOCK_VALUES = 2**19


def _kernel(grid, values, bw, period):
    """Return unnormalised Gaussian kernel values for ``values`` (columns) on ``grid`` (rows), wrapping distances modulo ``period`` when set."""
    kernel = np.subtract.outer(grid, values)
    if period is not None:
        kernel -= period * np.rint(kernel / period)
    kernel /= bw
    np.square(kernel, out=kernel)
    kernel *= -0.5
    return np.exp(kernel, out=kernel)


def _exposure_kde(x_vals, sample_weight, grid, bw_factor=0.03, period=None):
    """Weighted Gaussian KDE of the rows' weight on *grid*, scaled to peak 1.

    The bandwidth is ``bw_factor`` times the grid's range, and every row adds its
    weight times the kernel at each grid value, however far it lies. The sum runs
    over blocks of rows, each forming at most ``_KDE_BLOCK_VALUES`` kernel values in
    place, so memory stays bounded at any row count while the estimate is the
    exact one. A strip with no positive peak (no weight near the grid) is empty.
    With ``period`` set, distances are measured round the circle so both ends of
    the strip match. Blank rows are omitted from the density strip.
    """
    grid = np.asarray(grid, dtype=np.float64)
    bw = bw_factor * (grid[-1] - grid[0])
    if bw == 0:
        # A zero-width display range cannot carry a density strip.
        return np.zeros_like(grid, dtype=np.float64)
    values = np.asarray(x_vals, dtype=np.float64)
    weights = np.asarray(sample_weight, dtype=np.float64)
    if (blank := np.isnan(values)).any():
        values, weights = values[~blank], weights[~blank]
    step = max(1, _KDE_BLOCK_VALUES // grid.size)
    density = np.zeros(grid.shape, dtype=np.float64)
    for start in range(0, values.size, step):
        rows = slice(start, start + step)
        density += _kernel(grid, values[rows], bw, period) @ weights[rows]
    peak = density.max()
    return density / peak if peak > 0 else np.zeros_like(density)


def change_point_marks(ti, levels=None) -> tuple[list[float], list[float]]:
    """Where a term's change points are on its axis, and the positions that fit about as well.

    Where ``levels`` are drawn one step apart, a place is a level's in that order.
    """

    def place(report, position):
        return report.place(position) if levels is None else float(levels.index(str(position)))

    found = [report for report in ti.change_points if report.position is not None]
    near = [place(report, x) for report in found for x in report.about_as_well]
    return [place(report, report.position) for report in found], near


def parted_at_jumps(ti):
    """``ti`` as it is drawn: a row of NaN at each jump, where the line and its bands break."""
    from dataclasses import replace

    jumps = [point.at for point in ti.points if point.kind == "jump"]
    if not jumps:
        return ti
    rows = np.searchsorted(ti.x, jumps)
    curves = {
        name: np.insert(value, rows, np.nan)
        for name, value in vars(ti).items()
        if isinstance(value, np.ndarray) and value.shape == ti.x.shape
    }
    return replace(ti, **curves)


def drawn_curve(curve: SmoothCurve | None, n_points: int = 200) -> SmoothCurve | None:
    """Return ``curve`` on a grid of at least ``n_points`` values for drawing.

    Leaves curves with at least ``n_points`` points unchanged. Shorter grids, such as a
    piecewise basis evaluated at its knots, gain the level positions and are interpolated
    linearly on the log scale, so the drawn curve meets every level on the relativity scale.
    Resampled curves carry no standard errors or confidence bands.
    """
    if curve is None or len(curve.x) >= n_points:
        return curve
    x = np.asarray(curve.x, dtype=np.float64)
    marks = x if curve.level_x is None else np.clip(np.append(x, curve.level_x), x[0], x[-1])
    grid = np.union1d(marks, np.linspace(x[0], x[-1], n_points))
    log_relativity = np.interp(grid, x, curve.log_relativity)
    return replace(
        curve,
        x=grid,
        log_relativity=log_relativity,
        relativity=np.exp(log_relativity),
        se_log_relativity=None,
        ci_lower=None,
        ci_upper=None,
    )


def band_outline(x: NDArray, upper: NDArray, lower: NDArray) -> NDArray:
    """A band's outline, along its top and back along its bottom, for each side of a jump."""
    cuts = np.flatnonzero(np.isnan(x))
    sides = zip(np.split(upper, cuts), np.split(lower, cuts), strict=True)
    return np.concatenate([edge for top, bottom in sides for edge in (top, bottom[::-1])])


def piecewise_display_term(ti, n_points: int = 200):
    """Resample a piecewise ``TermInference`` onto a dense display grid.

    The log effect interpolates linearly between knots, but its variance in a
    segment is ``var f(x) = h1^2 V11 + 2 h1 h2 V12 + h2^2 V22`` (both adjacent
    hats and their covariance), so the standard error and the exponentiated
    limits do not interpolate linearly. This evaluates that form on a grid that
    includes every knot and rebuilds the CI and the response-scale curve. Between
    two knots with their own degrees of freedom, the smaller applies.

    A term without ``knot_covariance`` is returned unchanged (a knots-only band
    is honest, an interpolated one is not), as is any other kind of term.
    """
    from dataclasses import replace

    from superglm.inference._term_types import _safe_exp, critical_value

    if getattr(ti, "kind", None) != "piecewise" or ti.x is None or ti.log_relativity is None:
        return ti
    knots = np.asarray(ti.x, dtype=np.float64)
    if knots.size < 2:
        return ti
    has_band = ti.ci_lower is not None or ti.se_log_relativity is not None
    if has_band and ti.knot_covariance is None:
        return ti

    grid = np.unique(np.concatenate([knots, np.linspace(knots[0], knots[-1], n_points)]))
    knot_log_rel = np.asarray(ti.log_relativity, dtype=np.float64)
    log_rel = np.interp(grid, knots, knot_log_rel)
    se = ci_lo = ci_hi = None
    df = ti.interval_df
    if has_band:
        V = np.asarray(ti.knot_covariance, dtype=np.float64)
        seg = np.clip(np.searchsorted(knots, grid, side="right") - 1, 0, knots.size - 2)
        h2 = (grid - knots[seg]) / (knots[seg + 1] - knots[seg])
        h1 = 1.0 - h2
        # Between knots, a term with an open knot value reads the covariance from before
        # any was blanked, at the points the fit determines (``KnotCombinations``), while
        # that is the covariance it publishes.
        combinations = getattr(ti, "_knot_combinations", None)
        if combinations is not None and not combinations.describes(knots, knot_log_rel, V):
            combinations = None
        U = V if combinations is None else combinations.covariance
        variance = (
            h1 * h1 * U[seg, seg] + 2.0 * h1 * h2 * U[seg, seg + 1] + h2 * h2 * U[seg + 1, seg + 1]
        )
        # A knot reads its own variance alone, which a neighbour the fit leaves open (a NaN
        # row of the covariance) does not reach.
        variance = np.where(
            h2 == 0.0, V[seg, seg], np.where(h1 == 0.0, V[seg + 1, seg + 1], variance)
        )
        if combinations is not None:
            inside = np.flatnonzero((h1 != 0.0) & (h2 != 0.0))
            weights = np.zeros((inside.size, knots.size))
            weights[np.arange(inside.size), seg[inside]] = h1[inside]
            weights[np.arange(inside.size), seg[inside] + 1] = h2[inside]
            variance[inside[~combinations.determined(weights)]] = np.nan
        se = np.sqrt(np.maximum(variance, 0.0))
        if np.ndim(df):
            fewer = np.minimum(df[seg], df[seg + 1])
            df = np.where(h2 == 0.0, df[seg], np.where(h1 == 0.0, df[seg + 1], fewer))
        z = critical_value(ti.alpha, df)
        ci_lo = np.asarray(_safe_exp(log_rel - z * se))
        ci_hi = np.asarray(_safe_exp(log_rel + z * se))

    return replace(
        ti,
        x=grid,
        log_relativity=log_rel,
        relativity=np.asarray(_safe_exp(log_rel)),
        se_log_relativity=se,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        interval_df=df,
    )


def _kde_2d(
    x1_vals: NDArray,
    x2_vals: NDArray,
    weights: NDArray,
    x1_grid: NDArray,
    x2_grid: NDArray,
    bw_factor: float = 0.05,
    periods: tuple[float | None, float | None] = (None, None),
) -> NDArray:
    """Return a weighted 2D Gaussian KDE on a meshgrid, normalised to [0, 1].

    Rows blank in either coordinate are excluded. ``periods`` gives each axis's period
    (or ``None`` for an open axis) so distances wrap round closed axes. Rows are summed
    in blocks to bound peak memory regardless of row count.
    """
    if (blank := np.isnan(x1_vals) | np.isnan(x2_vals)).any():
        x1_vals, x2_vals, weights = x1_vals[~blank], x2_vals[~blank], weights[~blank]
    bw1 = bw_factor * (x1_grid[-1] - x1_grid[0])
    bw2 = bw_factor * (x2_grid[-1] - x2_grid[0])

    step = max(1, _KDE_BLOCK_VALUES // (x1_grid.size + x2_grid.size))
    D = np.zeros((x2_grid.size, x1_grid.size), dtype=np.float64)
    for start in range(0, x1_vals.size, step):
        rows = slice(start, start + step)
        # Weighted outer-product sum: D[j, i] = Σ_k w_k * d1[i,k] * d2[j,k]
        d2 = _kernel(x2_grid, x2_vals[rows], bw2, periods[1]) * weights[rows]
        D += d2 @ _kernel(x1_grid, x1_vals[rows], bw1, periods[0]).T
    peak = D.max()
    if peak > 0:
        D /= peak
    return D


def _hex_to_rgba(color: str, alpha: float) -> str:
    """Convert '#RRGGBB' to an rgba string."""
    color = color.lstrip("#")
    if len(color) != 6:
        return color
    r = int(color[0:2], 16)
    g = int(color[2:4], 16)
    b = int(color[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def _apply_plotly_theme(
    fig,
    *,
    height: int | None = None,
    hovermode: str = "closest",
    showlegend: bool = True,
    legend_orientation: str | None = "h",
    legend_y: float = -0.08,
    legend_x: float = 0.5,
    margin: dict | None = None,
) -> None:
    """Apply the shared effect, uncertainty and support palette."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=_PLOTLY_PAPER,
        plot_bgcolor=_PLOTLY_PANEL,
        colorway=_PLOTLY_COLORWAY,
        font=dict(family=_PLOTLY_FONT, size=13, color=_PLOTLY_TEXT),
        hoverlabel=dict(
            bgcolor="rgba(255, 255, 255, 0.96)",
            bordercolor="rgba(24, 33, 43, 0.14)",
            font=dict(family=_PLOTLY_FONT, size=12, color=_PLOTLY_TEXT),
        ),
        hovermode=hovermode,
        showlegend=showlegend,
    )
    if height is not None:
        fig.update_layout(height=height)
    if legend_orientation is not None:
        fig.update_layout(
            legend=dict(
                orientation=legend_orientation,
                yanchor="top",
                y=legend_y,
                xanchor="center",
                x=legend_x,
                bgcolor="rgba(255, 255, 255, 0.88)",
                borderwidth=0,
            )
        )
    if margin is not None:
        fig.update_layout(margin=margin)

    fig.update_xaxes(
        showline=True,
        linewidth=1,
        linecolor=_PLOTLY_AXIS,
        showgrid=False,
        gridcolor=_PLOTLY_GRID,
        zeroline=False,
        ticks="outside",
        tickcolor=_PLOTLY_AXIS,
    )
    fig.update_yaxes(
        showline=True,
        linewidth=1,
        linecolor=_PLOTLY_AXIS,
        gridcolor=_PLOTLY_GRID,
        zeroline=False,
        ticks="outside",
        tickcolor=_PLOTLY_AXIS,
    )


def _apply_plotly_scene_style(
    fig,
    *,
    x_title: str,
    y_title: str,
    z_title: str,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    z_range: tuple[float, float] | None = None,
) -> None:
    """Apply consistent 3D styling for Plotly scene plots."""
    scene = dict(
        bgcolor=_PLOTLY_PAPER,
        aspectmode="manual",
        aspectratio=dict(x=1.18, y=1.0, z=0.72),
        camera=dict(eye=dict(x=1.55, y=1.35, z=0.88)),
        xaxis=dict(
            title=x_title,
            showbackground=True,
            backgroundcolor=_PLOTLY_PANEL,
            gridcolor=_PLOTLY_GRID,
            linecolor=_PLOTLY_AXIS,
            zerolinecolor=_PLOTLY_GRID,
            ticks="outside",
            showspikes=False,
        ),
        yaxis=dict(
            title=y_title,
            showbackground=True,
            backgroundcolor=_PLOTLY_PANEL,
            gridcolor=_PLOTLY_GRID,
            linecolor=_PLOTLY_AXIS,
            zerolinecolor=_PLOTLY_GRID,
            ticks="outside",
            showspikes=False,
        ),
        zaxis=dict(
            title=z_title,
            showbackground=True,
            backgroundcolor=_PLOTLY_PANEL,
            gridcolor=_PLOTLY_GRID,
            linecolor=_PLOTLY_AXIS,
            zerolinecolor=_PLOTLY_GRID,
            ticks="outside",
            showspikes=False,
        ),
    )
    if x_range is not None:
        scene["xaxis"]["range"] = list(x_range)
    if y_range is not None:
        scene["yaxis"]["range"] = list(y_range)
    if z_range is not None:
        scene["zaxis"]["range"] = list(z_range)
    fig.update_layout(scene=scene)


def _style_matplotlib_axis(ax, *, title: str | None = None, support: bool = False):
    """Style this axis only; leave the caller's rcParams untouched."""
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(False)
    if not support:
        ax.grid(axis="y", color=_GRID_COLOR, linewidth=0.7)
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)
    for name in ("left", "bottom"):
        ax.spines[name].set_color("#BDC6CE")
        ax.spines[name].set_linewidth(0.7)
    if support:
        ax.spines["left"].set_visible(False)
    ax.tick_params(axis="both", labelsize=9, colors=_MUTED_COLOR, width=0.7, length=3)
    ax.xaxis.label.set(size=10, color=_MUTED_COLOR)
    ax.yaxis.label.set(size=8 if support else 10, color=_MUTED_COLOR)
    ax.title.set(fontsize=12, fontweight="bold", color=_TEXT_COLOR)
    if title is not None:
        # Keep the standard title artist so ax.get_title() still returns the name.
        ax.set_title(
            title,
            loc="center",
            x=0.0,
            ha="left",
            fontsize=12,
            fontweight="bold",
            color=_TEXT_COLOR,
            pad=10,
        )


def _finish_matplotlib_figure(fig, handles, labels, title, subtitle):
    """Reserve physical space for the heading above the constrained axes layout."""
    import math

    fig.set_facecolor("white")
    height = fig.get_figheight()
    y = 1.0 - 0.12 / height
    if title:
        fig.suptitle(
            title,
            x=0.065,
            y=y,
            ha="left",
            va="top",
            fontsize=16,
            fontweight="bold",
            color=_TEXT_COLOR,
        )
        # An explicit y keeps constrained_layout from moving the heading, while
        # leaving it in layout includes it in savefig(bbox_inches="tight").
        y -= 0.34 * len(title.splitlines()) / height
    if subtitle:
        fig.text(0.065, y, subtitle, ha="left", va="top", fontsize=10, color=_MUTED_COLOR)
        y -= 0.22 * len(subtitle.splitlines()) / height
    if handles:
        ncols = min(len(handles), max(1, int(fig.get_figwidth() / 2.1)))
        fig.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(0.065, y),
            ncol=ncols,
            frameon=False,
            fontsize=9,
            borderaxespad=0,
            labelcolor=_MUTED_COLOR,
            handlelength=2.0,
        )
        y -= 0.25 * math.ceil(len(handles) / ncols) / height
    top = max(0.25, y - 0.12 / height)
    # Constrained layout's rect stores left, bottom, width and height.
    fig.set_layout_engine("constrained", rect=(0, 0, 1, top), h_pad=0.08, w_pad=0.08)


def actual_expected_bars(payload) -> tuple[NDArray[np.float64], str, str]:
    """Return bar heights, bar axis label and title prefix for an actual-expected plot.

    Totals tables plot ``weight``; tables with ``above=`` plot row counts (replicated by
    frequency weights, or summed weights labelled ``"case weight"`` under case semantics)
    and prefix the title with the threshold.
    """
    if payload.above is None:
        return np.asarray(payload.weight, dtype=np.float64), "exposure", ""
    rows = payload.n if payload.weight_semantics == "prior" else payload.weight
    name = "case weight" if payload.weight_semantics == "case" else "rows"
    amount = "each row's own amount" if payload.above == "per_row" else f"{payload.above:,.10g}"
    return np.asarray(rows, dtype=np.float64), name, f"rows above {amount}, "


def _make_effect_axes(fig, main_spec, support_spec=None):
    """Create an effect panel and optional support strip with linked x limits."""
    ax = fig.add_subplot(main_spec)
    if support_spec is not None:
        ax_support = fig.add_subplot(support_spec, sharex=ax)
        ax.tick_params(axis="x", labelbottom=False)
        return ax, ax_support
    return ax, None


def _make_continuous_figure(
    needs_strip: bool,
    figsize: tuple[float, float] | None,
) -> tuple:
    """Create a figure for a continuous term with optional density strip.

    Returns (fig, ax_main, ax_density_or_None).
    """
    import html

    import matplotlib.pyplot as plt

    if figsize is None:
        figsize = (7, 5.5 if needs_strip else 4.5)
    fig = plt.figure(figsize=figsize)
    if needs_strip:
        gs = fig.add_gridspec(2, 1, height_ratios=[4.2, 1.0], hspace=0.04)
        ax, ax_den = _make_effect_axes(fig, gs[0], gs[1])
    else:
        ax, ax_den = _make_effect_axes(fig, fig.add_gridspec(1, 1)[0])
    return fig, ax, ax_den
