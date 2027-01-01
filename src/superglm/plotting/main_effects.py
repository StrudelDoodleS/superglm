"""Main-effect relativity plotting (spline, numeric, categorical panels)."""

from __future__ import annotations

import html
import math
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm.features._spline_runtime import on_axis
from superglm.plotting.common import (
    _CHANGE_POINT_COLOR,
    _EXP_EDGE,
    _EXP_EDGE_LW,
    _EXP_FILL,
    _KNOT_COLOR,
    _LINE_COLOR,
    _LINE_WIDTH,
    _PW_ALPHA,
    _PW_EDGE_ALPHA,
    _PW_EDGE_LW,
    _PW_FILL,
    _REF_COLOR,
    _REF_LW,
    _SIM_ALPHA,
    _SIM_EDGE_ALPHA,
    _SIM_EDGE_LW,
    _SIM_FILL,
    _SPECIAL_COLOR,
    _exposure_kde,
    _finish_matplotlib_figure,
    _level_positions_with_specials,
    _make_continuous_figure,
    _make_effect_axes,
    _ordered_level_spacing,
    _style_matplotlib_axis,
    blank_name,
    blank_place,
    change_point_marks,
    mark_blank,
    parted_at_jumps,
    piecewise_display_term,
    value_range,
)
from superglm.plotting.group_display import (
    GroupedTermDisplay,
    grouped_level_exposure,
    project_grouped_term_for_display,
)
from superglm.plotting.offset_panel import LockedPanel, draw_locked_panel
from superglm.plotting.shown import FACTOR, Shown, shown_term

if TYPE_CHECKING:
    from superglm.distributional.terms import ParameterTermEffect
    from superglm.inference._term_types import TermInference


# ── New TermInference-based plotting ─────────────────────────────


def _mark_change_points(ax, ti: TermInference | ParameterTermEffect, levels=None) -> None:
    """A line at each change point, and a tick on the axis where one fits about as well."""
    found, near = change_point_marks(ti, levels)
    line = {"color": _CHANGE_POINT_COLOR, "linewidth": 1.2, "zorder": 2}
    for x in found:
        ax.axvline(x, label="Change point", **line)
    if near:
        ax.plot(
            near,
            np.zeros(len(near)),
            transform=ax.get_xaxis_transform(),
            color=_CHANGE_POINT_COLOR,
            linestyle="None",
            marker="|",
            markersize=14,
            markeredgewidth=1.6,
            label="Fits about as well",
            zorder=6,
        )


def _mark_blank(ax, ti: TermInference, interval: str | None, place: float) -> None:
    """Draw the blank-row marker and interval at ``place`` after the main curve is plotted."""
    level = ti.missing
    if level is None or level.relativity is None:
        return
    ends = (None, None) if interval is None else (level.ci_lower, level.ci_upper)
    mark = mark_blank(ti.name, level, ax.dataLim.intervaly, level.relativity, *ends)
    if np.any(mark.arms):
        ax.errorbar(
            [place],
            [mark.at],
            yerr=mark.arms,
            fmt="none",
            ecolor=_SPECIAL_COLOR,
            capsize=3,
            zorder=5,
        )
    ax.plot(
        [place],
        [mark.at],
        color=_SPECIAL_COLOR,
        linestyle="None",
        marker=mark.shape[0],
        markersize=5,
        clip_on=False,
        label=mark.name,
        zorder=6,
    )
    ax.set_ylim(mark.axis)


def _plot_spline_panel(
    ax, ti: TermInference, interval: str | None, show_knots: bool, model=None, shown: Shown = FACTOR
):
    """Render a spline/polynomial relativity panel."""
    ti = parted_at_jumps(ti)
    x = ti.x
    rel = ti.relativity

    ax.axhline(shown.no_effect, linestyle="--", linewidth=_REF_LW, color=_REF_COLOR, zorder=0)

    # Simultaneous band (outer)
    if interval in ("simultaneous", "both") and ti.ci_lower_simultaneous is not None:
        sim_lo = ti.ci_lower_simultaneous
        sim_hi = ti.ci_upper_simultaneous
        ax.fill_between(
            x,
            sim_lo,
            sim_hi,
            color=_SIM_FILL,
            alpha=_SIM_ALPHA,
            label=f"{100.0 * (1.0 - ti.alpha):g}% simultaneous band",
            zorder=1,
        )
        ax.plot(
            x,
            sim_lo,
            color=_SIM_FILL,
            linestyle="--",
            linewidth=_SIM_EDGE_LW,
            alpha=_SIM_EDGE_ALPHA,
            zorder=2,
        )
        ax.plot(
            x,
            sim_hi,
            color=_SIM_FILL,
            linestyle="--",
            linewidth=_SIM_EDGE_LW,
            alpha=_SIM_EDGE_ALPHA,
            zorder=2,
        )

    # Pointwise band (inner)
    if interval in ("pointwise", "both") and ti.ci_lower is not None:
        pw_lo = ti.ci_lower
        pw_hi = ti.ci_upper
        ax.fill_between(
            x,
            pw_lo,
            pw_hi,
            color=_PW_FILL,
            alpha=_PW_ALPHA,
            label=f"{100.0 * (1.0 - ti.alpha):g}% pointwise CI",
            zorder=3,
        )
        ax.plot(
            x,
            pw_lo,
            color=_PW_FILL,
            linestyle="--",
            linewidth=_PW_EDGE_LW,
            alpha=_PW_EDGE_ALPHA,
            zorder=4,
        )
        ax.plot(
            x,
            pw_hi,
            color=_PW_FILL,
            linestyle="--",
            linewidth=_PW_EDGE_LW,
            alpha=_PW_EDGE_ALPHA,
            zorder=4,
        )

    ax.plot(x, rel, color=_LINE_COLOR, linewidth=_LINE_WIDTH, label=shown.name, zorder=5)
    # Beside an unpenalised-line sz term on this variable, cap the y-axis at 3x the curve maximum
    # so wide confidence bands do not flatten the line.
    terms = () if model is None else model._interaction_specs.values()
    if any(getattr(t, "_own_rows", None) is not None and t.variable == ti.name for t in terms):
        low, high = ax.get_ylim()
        if shown.multiplies:
            ax.set_ylim(top=min(high, 3.0 * np.max(rel)))
        elif reach := np.ptp(rel):  # NEON: the line keeps a third of the height
            ax.set_ylim(max(low, np.min(rel) - reach), min(high, np.max(rel) + reach))

    if show_knots and ti.spline is not None and ti.spline.interior_knots.size > 0:
        knots = ti.spline.interior_knots
        ax.xaxis.set_minor_locator(FixedLocator(knots))
        ax.tick_params(
            axis="x",
            which="minor",
            length=4,
            width=1.0,
            color=_KNOT_COLOR,
            direction="in",
        )

    _mark_change_points(ax, ti)
    if ti.missing is not None:  # Draw blank level past the upper axis limit behind a dotted line.
        place, line = blank_place(x)
        ax.axvline(line, linestyle=":", linewidth=_REF_LW, color=_REF_COLOR, zorder=1)
        _mark_blank(ax, ti, interval, place)
    _style_matplotlib_axis(ax, title=ti.name)


def _plot_density_strip(
    ax_d,
    ti: TermInference,
    X: EagerFrame,
    sample_weight: NDArray,
    x_grid: NDArray,
    show_knots: bool,
    knots: NDArray | None,
):
    """Render the sample_weight density strip beneath a spline panel."""
    x_vals = on_axis(ti.spline, X.column_array(ti.name, dtype=np.float64))
    density = _exposure_kde(
        x_vals, sample_weight, x_grid, period=getattr(ti.spline, "period", None)
    )

    ax_d.fill_between(x_grid, 0.0, density, color=_EXP_FILL, alpha=0.95, linewidth=0)
    ax_d.plot(x_grid, density, color=_EXP_EDGE, linewidth=_EXP_EDGE_LW)
    ax_d.set_ylim(0.0, 1.05)
    ax_d.set_yticks([])
    ax_d.set_xlabel(ti.name)

    if show_knots and knots is not None and len(knots) > 0:
        ax_d.xaxis.set_minor_locator(FixedLocator(knots))
        ax_d.tick_params(
            axis="x",
            which="minor",
            length=4,
            width=1.0,
            color=_KNOT_COLOR,
            direction="in",
        )

    _style_matplotlib_axis(ax_d, support=True)


def _plot_numeric_panel_continuous(
    ax,
    ti: TermInference,
    interval: str | None,
    x_grid: NDArray,
    shown: Shown,
):
    """Render a numeric term as a flat line + flat CI band over the feature range.

    Uses the same continuous visual language as spline panels: horizontal
    relativity line across ``x_grid`` with optional constant CI band(s).
    """
    rel = float(np.asarray(ti.relativity).ravel()[0])
    x = x_grid

    # Reference line
    ax.axhline(shown.no_effect, linestyle="--", color=_REF_COLOR, linewidth=_REF_LW, zorder=0)

    # CI band (flat, constant across x range)
    if interval is not None and ti.ci_lower is not None:
        ci_lo = float(np.asarray(ti.ci_lower).ravel()[0])
        ci_hi = float(np.asarray(ti.ci_upper).ravel()[0])
        ax.fill_between(
            x,
            ci_lo,
            ci_hi,
            color=_PW_FILL,
            alpha=_PW_ALPHA,
            linewidth=0,
            label=f"{100.0 * (1.0 - ti.alpha):g}% pointwise CI",
        )
        ax.plot(
            x,
            np.full_like(x, ci_lo),
            color=_PW_FILL,
            alpha=_PW_EDGE_ALPHA,
            linewidth=_PW_EDGE_LW,
            linestyle="--",
        )
        ax.plot(
            x,
            np.full_like(x, ci_hi),
            color=_PW_FILL,
            alpha=_PW_EDGE_ALPHA,
            linewidth=_PW_EDGE_LW,
            linestyle="--",
        )

    # Flat relativity line
    ax.plot(x, np.full_like(x, rel), color=_LINE_COLOR, linewidth=_LINE_WIDTH, label=shown.name)
    if ti.missing is not None:  # Whole factor against 0: show in legend rather than per-unit axis.
        value = ti.missing.relativity
        ax.plot([], [], " ", label=blank_name(ti.name, ti.missing, value, "against a value of 0"))

    ax.set_ylabel(shown.name)
    _style_matplotlib_axis(ax, title=ti.name)


def plot_term(
    ti: TermInference,
    *,
    model=None,
    X: FrameLike | None = None,
    sample_weight: NDArray | None = None,
    interval: str | None = "pointwise",
    show_exposure: bool = True,
    show_knots: bool = False,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    grouped_level_display: str = "auto",
    shown: Shown = FACTOR,
) -> Figure:
    """Plot a single term's relativity.

    This is the core single-term plotting function.  All term types
    (spline, polynomial, numeric, categorical) are handled.

    Parameters
    ----------
    ti : TermInference
        Inference result from :meth:`SuperGLM.term_inference`.
    X : pandas or eager Polars DataFrame, optional
        Training data for observation-support strips.
    sample_weight : array-like, optional
        Weights for the display-density overlay: replication
        weights or Tweedie EDM prior weights.
    interval : {"pointwise", "simultaneous", "both", None}
        Band style.  For categoricals, simultaneous/both fall back to pointwise.
    show_exposure : bool
        Show the observation distribution below the effects: a density
        strip for continuous terms, bars for categorical terms.
    show_knots : bool
        Show interior knot ticks (spline only).
    figsize : tuple, optional
        Figure size.
    title, subtitle : str, optional
        Title and subtitle.
    shown : Shown
        NEON: Which numbers are drawn and what they are called; the factor by default.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    frame = None if X is None else as_eager_frame(X)
    weighted = sample_weight is not None
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=np.float64)
    elif frame is not None and show_exposure:
        # Fall back to uniform weights (observation counts) when no
        # sample_weight is provided.
        sample_weight = np.ones(len(frame), dtype=np.float64)

    density_label = "Weight\ndensity" if weighted else "Obs.\ndensity"
    weight_label = "Weight" if weighted else "Count"
    has_density = show_exposure and frame is not None and sample_weight is not None

    display: GroupedTermDisplay | None = None
    if ti.kind == "categorical":
        display = project_grouped_term_for_display(model, ti, grouped_level_display)
        ti = display.term
    elif ti.kind == "piecewise":
        # Bands and density both need a display grid: the knot grid draws a
        # CI band whose interior linearly interpolates the knot limits, which
        # the covariance says is wrong between knots.
        ti = piecewise_display_term(ti)
    ti = shown_term(ti, shown)

    if ti.kind in ("spline", "polynomial", "piecewise"):
        needs_strip = has_density and ti.name in frame.columns
        fig, ax, ax_den = _make_continuous_figure(needs_strip, figsize)

        _plot_spline_panel(ax, ti, interval, show_knots, model, shown)
        ax.set_ylabel(shown.name)

        if ax_den is not None:
            knots = ti.spline.interior_knots if ti.spline is not None else None
            _plot_density_strip(ax_den, ti, frame, sample_weight, ti.x, show_knots, knots)
            ax_den.set_ylabel(density_label, fontsize=8)

    elif ti.kind == "numeric":
        needs_strip = has_density and ti.name in frame.columns
        if frame is not None and ti.name in frame.columns:
            x_vals = frame.column_array(ti.name, dtype=np.float64)
            x_grid = np.linspace(*value_range(x_vals), 200)
        else:
            x_grid = np.linspace(0.0, 1.0, 200)

        fig, ax, ax_den = _make_continuous_figure(needs_strip, figsize)
        _plot_numeric_panel_continuous(ax, ti, interval, x_grid, shown)

        if ax_den is not None:
            _plot_density_strip(ax_den, ti, frame, sample_weight, x_grid, False, None)
            ax_den.set_ylabel(density_label, fontsize=8)

    elif ti.kind == "categorical" and ti.smooth_curve is not None:
        needs_strip = has_density and ti.name in frame.columns
        if figsize is None:
            figsize = (max(7, min(14, len(ti.levels) * 0.5 + 2)), 5.5 if needs_strip else 4.5)
        fig, ax, ax_den = _make_continuous_figure(needs_strip, figsize)
        _plot_ordered_spline_panel(
            ax,
            ti,
            interval,
            shown=shown,
            X=frame,
            sample_weight=sample_weight if has_density else None,
            weight_label=weight_label,
            display=display,
            ax_support=ax_den,
        )

    elif ti.kind == "categorical":
        needs_strip = has_density and ti.name in frame.columns
        if figsize is None:
            figsize = (max(7, min(14, len(ti.levels) * 0.6 + 2)), 5.5 if needs_strip else 4.5)
        fig, ax, ax_den = _make_continuous_figure(needs_strip, figsize)
        _plot_categorical_panel_vertical(
            ax,
            ti,
            interval,
            shown=shown,
            X=frame,
            sample_weight=sample_weight if has_density else None,
            weight_label=weight_label,
            display=display,
            ax_support=ax_den,
        )

    else:
        if figsize is None:
            figsize = (7, 4.5)
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, f"Unknown term kind: {ti.kind!r}", transform=ax.transAxes, ha="center")

    # ── Legend ──
    all_axes = fig.get_axes()
    legend_handles = []
    legend_labels = []
    for a in all_axes:
        for h, lab in zip(*a.get_legend_handles_labels()):
            if lab not in legend_labels:
                legend_handles.append(h)
                legend_labels.append(lab)

    if (
        show_knots
        and ti.kind in ("spline", "polynomial")
        and ti.spline is not None
        and ti.spline.interior_knots.size > 0
    ):
        knot_handle = Line2D(
            [0],
            [0],
            color=_KNOT_COLOR,
            marker="|",
            linestyle="None",
            markersize=9,
            markeredgewidth=1.1,
            label="Interior knots",
        )
        legend_handles.append(knot_handle)
        legend_labels.append("Interior knots")

    _finish_matplotlib_figure(fig, legend_handles, legend_labels, title, subtitle)
    return fig


def _plot_level_support(ax, x_pos, X, sample_weight, weight_label, display):
    """Draw support on the same level coordinates as the effect markers."""
    exp_vals = grouped_level_exposure(display, X, sample_weight)
    assert exp_vals is not None, "Level support requires a display projection and weights."
    ax.bar(
        x_pos,
        exp_vals,
        width=_ordered_level_spacing(x_pos) * 0.6,
        color=_EXP_FILL,
        edgecolor=_EXP_EDGE,
        linewidth=_EXP_EDGE_LW,
        alpha=0.95,
    )
    ymax = float(exp_vals.max()) if exp_vals.size else 0.0
    ax.set_ylim(0.0, ymax * 1.12 if ymax > 0 else 1.0)
    ax.set_ylabel(weight_label)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=2, min_n_ticks=2))
    _style_matplotlib_axis(ax, support=True)
    ax.tick_params(axis="y", labelsize=7, length=0)


def _set_level_ticks(ax, levels, x_pos):
    """Rotate dense or long level labels without duplicating them on the effect."""
    rotate = len(levels) > 8 or max((len(str(level)) for level in levels), default=0) > 12
    ax.set_xticks(x_pos)
    ax.set_xticklabels(levels, rotation=45 if rotate else 0, ha="right" if rotate else "center")


def _plot_ordered_spline_panel(
    ax,
    ti: TermInference,
    interval: str | None,
    *,
    shown: Shown,
    X: EagerFrame | None = None,
    sample_weight: NDArray | None = None,
    weight_label: str = "Weight",
    display: GroupedTermDisplay | None = None,
    ax_support=None,
):
    """Render an OrderedCategorical(spline) panel.

    Ordered levels sit at their spline x-positions under the fitted curve.
    Free (special) levels are detached points past the end of the curve,
    separated by a visible gap, with their own ticks and exposure bars.
    """
    levels = list(ti.levels)
    level_rel = np.asarray(ti.relativity)
    n_levels = len(levels)
    curve = ti.smooth_curve
    is_special = (
        np.asarray(ti.level_is_special, dtype=bool)
        if ti.level_is_special is not None
        else np.zeros(n_levels, dtype=bool)
    )
    level_x = (
        np.asarray(curve.level_x, dtype=np.float64)
        if curve is not None and curve.level_x is not None
        # Fallback grid covers the ordered levels only, as level_x itself does.
        else np.arange(int((~is_special).sum()), dtype=np.float64)
    )
    x_pos = _level_positions_with_specials(level_x, ti.level_is_special, n_levels)
    # Smallest positive gap over the *displayed* positions, so bars sized here
    # never overlap either the ordered levels or the detached free block.
    spacing = _ordered_level_spacing(x_pos)

    if ax_support is not None:
        _plot_level_support(ax_support, x_pos, X, sample_weight, weight_label, display)

    ax.axhline(shown.no_effect, linestyle="--", linewidth=_REF_LW, color=_REF_COLOR, zorder=0)

    # Fitted smooth curve (never an interpolation through the markers)
    if curve is not None:
        ax.plot(
            np.asarray(curve.x, dtype=np.float64),
            np.asarray(curve.relativity, dtype=np.float64),
            color=_LINE_COLOR,
            linewidth=_LINE_WIDTH,
            zorder=4,
        )

    # Per-level dots with error bars — ordered and free levels drawn separately;
    # any trailing blank-row level is drawn by ``_mark_blank``.
    free = is_special & (ti.missing is None or np.arange(n_levels) < n_levels - 1)
    marker_specs = (
        (shown.name, ~is_special, "o", _LINE_COLOR),
        ("Free levels", free, "D", _SPECIAL_COLOR),
    )
    if interval is not None and ti.ci_lower is not None:
        ci_lo = np.asarray(ti.ci_lower)
        ci_hi = np.asarray(ti.ci_upper)
        yerr = np.vstack([level_rel - ci_lo, ci_hi - level_rel])
        for label, mask, marker, color in marker_specs:
            if not mask.any():
                continue
            ax.errorbar(
                x_pos[mask],
                level_rel[mask],
                yerr=yerr[:, mask],
                fmt=marker,
                color=color,
                markersize=5,
                ecolor=color,
                elinewidth=1.0,
                capsize=3,
                label=label,
                zorder=5,
            )
    else:
        for label, mask, marker, color in marker_specs:
            if not mask.any():
                continue
            ax.scatter(
                x_pos[mask],
                level_rel[mask],
                color=color,
                s=25,
                marker=marker,
                zorder=5,
                label=label,
            )

    _mark_blank(ax, ti, interval, float(x_pos[-1]))
    if is_special.any() and (~is_special).any():
        divider = 0.5 * (float(x_pos[~is_special].max()) + float(x_pos[is_special].min()))
        ax.axvline(divider, linestyle=":", linewidth=_REF_LW, color=_REF_COLOR, zorder=1)
        if ax_support is not None:
            ax_support.axvline(divider, linestyle=":", linewidth=_REF_LW, color=_REF_COLOR)

    _mark_change_points(ax, ti)
    _set_level_ticks(ax if ax_support is None else ax_support, levels, x_pos)
    # The limits are the union of the marker padding and the curve's extent, so
    # neither clips the other: in ``expanded`` mode a merged end group leaves
    # the curve short of the outer markers, and a ``specials=`` block reaches past it.
    lo = float(x_pos.min()) - spacing / 2.0
    hi = float(x_pos.max()) + spacing / 2.0
    if curve is not None:
        curve_x = np.asarray(curve.x, dtype=np.float64)
        if curve_x.size:
            lo = min(lo, float(curve_x.min()))
            hi = max(hi, float(curve_x.max()))
    ax.set_xlim(lo, hi)
    ax.set_ylabel(shown.name)
    _style_matplotlib_axis(ax, title=ti.name)


def _plot_categorical_panel_vertical(
    ax,
    ti: TermInference,
    interval: str | None,
    *,
    shown: Shown,
    X: EagerFrame | None = None,
    sample_weight: NDArray | None = None,
    weight_label: str = "Weight",
    display: GroupedTermDisplay | None = None,
    ax_support=None,
):
    """Render a categorical panel with vertical orientation.

    Levels on x-axis, relativity on y-axis, with optional support below.
    """
    levels = list(ti.levels)
    rel = np.asarray(ti.relativity)
    x_pos = np.arange(len(levels))

    if ax_support is not None:
        _plot_level_support(ax_support, x_pos, X, sample_weight, weight_label, display)

    # Unordered levels have independent effects, so draw points without a connecting line.
    if interval is not None and ti.ci_lower is not None:
        ci_lo = np.asarray(ti.ci_lower)
        ci_hi = np.asarray(ti.ci_upper)
        ax.errorbar(
            x_pos,
            rel,
            yerr=[rel - ci_lo, ci_hi - rel],
            fmt="o",
            color=_LINE_COLOR,
            markersize=5,
            ecolor=_LINE_COLOR,
            elinewidth=1.0,
            capsize=3,
            label=shown.name,
            zorder=5,
        )
    else:
        ax.scatter(x_pos, rel, color=_LINE_COLOR, s=25, zorder=5, label=shown.name)
    if ti.missing is not None and ti.missing.held_by is not None:
        # Categorical blanks plot with the other levels; add a legend entry naming the holder.
        ax.plot([], [], " ", label=blank_name(ti.name, ti.missing))

    ax.axhline(shown.no_effect, linestyle="--", color=_REF_COLOR, linewidth=_REF_LW, zorder=0)
    _set_level_ticks(ax if ax_support is None else ax_support, levels, x_pos)
    ax.set_ylabel(shown.name)
    _style_matplotlib_axis(ax, title=ti.name)


def plot_relativities(
    terms: list[TermInference],
    *,
    model=None,
    X: FrameLike | None = None,
    sample_weight: NDArray | None = None,
    ncols: int = 2,
    figsize: tuple[float, float] | None = None,
    with_ci: bool = True,
    interval: str | None = "pointwise",
    show_exposure: bool = True,
    show_knots: bool = False,
    title: str | None = None,
    subtitle: str | None = None,
    grouped_level_display: str = "auto",
    shown: Shown = FACTOR,
) -> Figure:
    """Create a grid of relativity plots from ``TermInference`` objects.

    Parameters
    ----------
    terms : list[TermInference]
        Per-term inference objects from :meth:`SuperGLM.term_inference`.
    X : pandas or eager Polars DataFrame, optional
        Training data for observation-support strips.
    sample_weight : array-like, optional
        Weights for the display-density overlay: replication
        weights or Tweedie EDM prior weights.
    ncols : int
        Number of subplot columns (default 2).
    figsize : tuple, optional
        Figure size.  Auto-sized if *None*.
    with_ci : bool
        When *False*, forces ``interval=None`` (no bands).
    interval : {"pointwise", "simultaneous", "both", None}
        ``"pointwise"``: blue pointwise CI band only.
        ``"simultaneous"``: grey-blue simultaneous band only.
        ``"both"``: nested (simultaneous outside, pointwise inside).
        ``None``: no uncertainty bands.
        For categorical/numeric terms, ``"simultaneous"`` and ``"both"``
        silently fall back to pointwise CI.
    show_exposure : bool
        Show support below each panel: density for continuous terms, weight
        or count bars for categorical terms (default *True*).
    show_knots : bool
        Show interior knot positions as minor x-axis ticks (default *False*).
    title, subtitle : str, optional
        Figure-level title and subtitle.
    shown : Shown
        NEON: Which numbers are drawn and what they are called; the factor by default.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if not with_ci:
        interval = None
    X = None if X is None else as_eager_frame(X)
    import matplotlib.pyplot as plt

    n = len(terms)
    if n == 0:
        fig, _ = plt.subplots()
        return fig

    weighted = sample_weight is not None
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=np.float64)
    elif X is not None and show_exposure:
        sample_weight = np.ones(len(X), dtype=np.float64)

    density_label = "Weight\ndensity" if weighted else "Obs.\ndensity"
    weight_label = "Weight" if weighted else "Count"
    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)

    has_density = show_exposure and X is not None and sample_weight is not None
    supported_kinds = ("spline", "polynomial", "piecewise", "numeric", "categorical")
    any_density = (
        has_density and any(ti.kind in supported_kinds and ti.name in X.columns for ti in terms)
    ) or (
        show_exposure
        and any(isinstance(ti, LockedPanel) and ti.density is not None for ti in terms)
    )

    if figsize is None:
        figsize = (5.5 * ncols, (4.5 if any_density else 3.5) * nrows + 0.7)
    fig = plt.figure(figsize=figsize)
    outer = fig.add_gridspec(nrows, 1, hspace=0.16)
    rows = [
        outer[row].subgridspec(2, ncols, height_ratios=[4.2, 1.0], hspace=0.04, wspace=0.08)
        for row in range(nrows)
    ]
    main_axes = []
    density_axes = []
    for idx, ti in enumerate(terms):
        uses_strip = (has_density and ti.kind in supported_kinds and ti.name in X.columns) or (
            show_exposure and isinstance(ti, LockedPanel) and ti.density is not None
        )
        row, col = divmod(idx, ncols)
        gs = rows[row]
        ax_main, ax_den = (
            _make_effect_axes(fig, gs[0, col], gs[1, col])
            if uses_strip
            else _make_effect_axes(fig, gs[:, col])
        )
        main_axes.append(ax_main)
        density_axes.append(ax_den)
    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        fig.add_subplot(rows[row][:, col]).set_visible(False)

    # ── Render each panel ──
    for idx, ti in enumerate(terms):
        ax = main_axes[idx]
        ax_den = density_axes[idx]
        if isinstance(ti, LockedPanel):
            draw_locked_panel(ax, ax_den, ti)
            added = "Added amount" if shown.multiplies else shown.name
            label = "Relativity" if ti.multiplies else added
            ax.set_ylabel(label if idx % ncols == 0 else "")
            if ax_den is not None:
                ax_den.set_ylabel(density_label if idx % ncols == 0 else "", fontsize=8)
            continue
        display: GroupedTermDisplay | None = None
        display_ti = ti
        if ti.kind == "categorical":
            display = project_grouped_term_for_display(model, ti, grouped_level_display)
            display_ti = display.term
        elif ti.kind == "piecewise":
            display_ti = piecewise_display_term(ti)
        display_ti = shown_term(display_ti, shown)

        if display_ti.kind in ("spline", "polynomial", "piecewise"):
            _plot_spline_panel(ax, display_ti, interval, show_knots, model, shown)

            if ax_den is not None:
                knots = display_ti.spline.interior_knots if display_ti.spline is not None else None
                _plot_density_strip(
                    ax_den, display_ti, X, sample_weight, display_ti.x, show_knots, knots
                )
                ax_den.set_xlabel("")

        elif display_ti.kind == "categorical" and display_ti.smooth_curve is not None:
            _plot_ordered_spline_panel(
                ax,
                display_ti,
                interval,
                shown=shown,
                X=X,
                sample_weight=sample_weight if has_density else None,
                weight_label=weight_label,
                display=display,
                ax_support=ax_den,
            )

        elif display_ti.kind == "categorical":
            _plot_categorical_panel_vertical(
                ax,
                display_ti,
                interval,
                shown=shown,
                X=X,
                sample_weight=sample_weight if has_density else None,
                weight_label=weight_label,
                display=display,
                ax_support=ax_den,
            )

        elif display_ti.kind == "numeric":
            if X is not None and display_ti.name in X.columns:
                x_vals = X.column_array(display_ti.name, dtype=np.float64)
                x_grid = np.linspace(*value_range(x_vals), 200)
            else:
                x_grid = np.linspace(0.0, 1.0, 200)
            _plot_numeric_panel_continuous(ax, display_ti, interval, x_grid, shown)

            if ax_den is not None:
                _plot_density_strip(ax_den, display_ti, X, sample_weight, x_grid, False, None)
                ax_den.set_xlabel("")

        else:
            ax.set_visible(False)

        ax.set_ylabel(shown.name if idx % ncols == 0 else "")
        if ax_den is not None:
            support_label = weight_label if display_ti.kind == "categorical" else density_label
            ax_den.set_ylabel(support_label if idx % ncols == 0 else "", fontsize=8)

    # ── Figure-level legend ──
    legend_handles = []
    legend_labels = []
    for ax in main_axes:
        h, lab = ax.get_legend_handles_labels()
        for hi, li in zip(h, lab):
            if li not in legend_labels:
                legend_handles.append(hi)
                legend_labels.append(li)

    if show_knots and any(
        ti.spline is not None and ti.spline.interior_knots.size > 0
        for ti in terms
        if ti.kind in ("spline", "polynomial")
    ):
        knot_handle = Line2D(
            [0],
            [0],
            color=_KNOT_COLOR,
            marker="|",
            linestyle="None",
            markersize=9,
            markeredgewidth=1.1,
            label="Interior knots",
        )
        legend_handles.append(knot_handle)
        legend_labels.append("Interior knots")

    _finish_matplotlib_figure(fig, legend_handles, legend_labels, title, subtitle)
    return fig
