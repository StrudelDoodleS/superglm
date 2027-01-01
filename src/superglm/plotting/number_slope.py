"""Plotting helpers for a numeric slope varying along a curve (``SplineNumeric``).

``slope_panel`` prepares the curve, pointwise confidence band, training-row
average and caption from ``term_inference``; ``draw_slope_mpl`` and
``draw_slope_plotly`` render the panel using the main-effect plotters.
"""

from __future__ import annotations

from textwrap import fill
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm._frame import EagerFrame
from superglm.features.constraint import _fmt
from superglm.features.missing import numbers_of, valued
from superglm.inference._number_slope import average_slope
from superglm.inference._term_helpers import _build_spline_metadata
from superglm.inference._term_types import TermInference, _safe_exp, critical_value
from superglm.plotting.common import _LINE_COLOR, _style_matplotlib_axis
from superglm.plotting.shown import FACTOR, Shown

# Quantile endpoints used when ``X`` is provided so sparse extreme tails do not dominate the axes.
_ENDS = np.array([0.001, 0.999])


def slope_panel(
    model: Any,
    name: str,
    n_points: int,
    with_ci: bool,
    alpha: float,
    X: EagerFrame | None,
    sample_weight: NDArray | None,
    shown: Shown = FACTOR,
) -> dict[str, Any]:
    """Build the plot payload for ``SplineNumeric`` term ``name`` using validated ``sample_weight``.

    Falls back to the pair's extra relativity when the data cannot determine
    the overall slope of the numeric term.
    """
    from superglm.diagnostics.separation import _format_labels
    from superglm.model.explain_ops import term_inference

    ispec, specs = model._interaction_specs[name], model._interaction_specs
    curve, number = ispec.parent_names
    spec = model._specs[curve]
    levels = spec._term_kind == "ordered"
    closed = not levels and spec.period is not None
    within = None
    if X is not None and curve in X.columns and not levels and not closed:
        from superglm.distributional.checks._aggregate import _weighted_quantiles

        rows = numbers_of(spec, X.column_array(curve))
        weight = np.ones(len(rows)) if sample_weight is None else sample_weight
        there = valued(spec, rows)
        ends = _weighted_quantiles(rows[there], weight[there], _ENDS)
        first, last = np.clip(ends, *ispec.drawn)
        within = (first, last) if first < last else None
    read = term_inference(model, name, n_points=n_points, alpha=alpha, within=within)
    step = f"{number} up by {_fmt(read.per)}"
    log, se = read.log_total_relativity, read.se_log_total_relativity
    if se is not None and np.isnan(se).all():
        average, over, label = None, [], f"Extra {shown.name.lower()} for {step}"
        log, se = read.log_extra_relativity, read.se_log_extra_relativity
        caption = (
            f"Showing extra {shown.name.lower()} only: the data cannot determine the overall slope of "
            f"{number} (shared with another term, or only one value in the rows)"
        )
    else:
        average, over = average_slope(name, specs, model._groups, model.result.beta)
        average = float(np.exp(average) if shown.multiplies else average)
        label = f"{shown.name} for {step}"
        caption = f"Dashed line: {shown.write(average, '.4f')}, averaged over training rows"
    if over:
        caption += f"; slope also averages over {', '.join(map(str, over))}"
        for factor, out in ispec._levels_out.items():
            caption += f"; excluding {factor} {_format_labels(out)}"
    # Factor smooths of the number are curves in it rather than linear slopes.
    left_out = [
        other
        for other in specs
        if number in specs[other].parent_names and other not in ispec._beside
    ]
    if left_out:
        caption += f"; without {', '.join(map(str, left_out))}"
    band: dict[str, Any] = {}
    if with_ci and se is not None and not np.isnan(se).all():
        shared, df = getattr(model, "_shared_noise", None), None
        if shared is not None:
            drawn = (name,) if average is None else (name, number, *over)
            own = [g for g in model._groups if g.feature_name in drawn]
            df = shared.freedom(np.concatenate([np.arange(1 + g.start, 1 + g.end) for g in own]))
        z = critical_value(alpha, df)
        band = {"ci_lower": _safe_exp(log - z * se), "ci_upper": _safe_exp(log + z * se)}
        band |= {"se_log_relativity": se, "interval_df": df}
    term = TermInference(
        name=curve,
        kind="categorical" if levels else "spline",
        active=read.active,
        x=None if levels else read.x,
        levels=[str(level) for level in read.x] if levels else None,
        spline=_build_spline_metadata(spec) if closed else None,
        log_relativity=log,
        relativity=np.asarray(_safe_exp(log)),
        alpha=alpha,
        **band,
    )
    return {
        "slope": term,
        "average": average,
        "caption": caption,
        "label": label,
        "shown": shown,
        "X": X,
        "sample_weight": sample_weight,
    }


def draw_slope_mpl(panel: dict[str, Any], name: str, figsize: tuple[float, float] | None) -> Any:
    """Render a varying-slope panel in matplotlib via ``plot_term``, adding the dashed average."""
    from superglm.plotting.main_effects import plot_term

    width = 7.0 if figsize is None else figsize[0]
    fig = plot_term(
        panel["slope"],
        X=panel["X"],
        sample_weight=panel["sample_weight"],
        figsize=figsize,
        # Wrap at ~11 characters per inch to match subtitle font size.
        subtitle=fill(panel["caption"], int(11 * width)),
        shown=panel["shown"],
    )
    ax = fig.axes[0]
    # Dotted no-effect line so the dashed line marks only the training-row average.
    next(line for line in ax.lines if line.get_zorder() == 0).set_linestyle(":")
    if panel["average"] is not None:
        ax.axhline(panel["average"], linestyle="--", linewidth=1.2, color=_LINE_COLOR, zorder=4)
    ax.set_ylabel(panel["label"])
    _style_matplotlib_axis(ax, title=name)
    return fig


def draw_slope_plotly(panel: dict[str, Any], name: str) -> Any:
    """Render a varying-slope panel in Plotly via the main-effects explorer, adding the dashed average."""
    from superglm.plotting.main_effects_plotly import plot_main_effects_plotly

    fig = plot_main_effects_plotly(
        None,
        [panel["slope"]],
        X=panel["X"],
        sample_weight=panel["sample_weight"],
        title=name,
        subtitle=fill(panel["caption"], 90).replace("\n", "<br>"),
        shown=panel["shown"],
    )
    fig.layout.shapes[0].line.dash = "dot"  # Dotted no-effect line; average is dashed.
    if panel["average"] is not None:
        fig.add_hline(y=panel["average"], line_dash="dash", line_color=_LINE_COLOR, row=1, col=1)
    # Remove the link-scale toggle (it would not rescale the average line) and let Plotly
    # autorange so the y-axis includes both the confidence band and the dashed average.
    fig.layout.updatemenus = fig.layout.annotations = ()
    fig.update_layout(margin_t=90)
    fig.update_yaxes(title_text=panel["label"], range=None, autorange=True, row=1, col=1)
    return fig
