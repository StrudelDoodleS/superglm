"""Tests for blank values (``missing=``) in ``SuperGLM`` and ``SuperLSS`` plots.

Covers matplotlib and Plotly; reference is ``term_inference(...).missing`` for the blank marker,
and non-blank rows for density and axis ranges.
"""

import matplotlib
import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional import GammaLS
from superglm.plotting import plot_term_comparison
from superglm.plotting.distributional import plot_actual_expected
from superglm.plotting.distributional_plotly import plotly_actual_expected

from .test_missing_level import NUMBER, OPTION, SHORT, book, in_turn, model
from .test_missing_level_factors import bands
from .test_missing_level_interactions import book as crossed
from .test_missing_level_interactions import pair
from .test_missing_level_lss import severity
from .test_missing_level_reports import FACTOR, LEVEL

matplotlib.use("Agg")
go = pytest.importorskip("plotly.graph_objects")


def markers(ax):
    """Return matplotlib blank-marker ``(label, x, y)`` tuples from ``ax``."""
    return [
        (line.get_label(), *np.transpose(line.get_data())[0])
        for line in ax.get_lines()
        if line.get_marker() in ("D", "^", "v") and len(line.get_xdata())
    ]


def traced(figure, term, words=LEVEL):
    """Return Plotly traces for ``term`` whose name contains ``words``."""
    return [t for t in figure.data if words in str(t.name) and term in str(t.legendgroup or term)]


def points(ax, words=LEVEL):
    """Return matplotlib scatter ``(label, x, y)`` tuples on a ``SuperLSS`` panel matching ``words``."""
    found = [drawn for drawn in ax.collections if words in str(drawn.get_label())]
    return [(drawn.get_label(), *point) for drawn in found for point in drawn.get_offsets()]


def amounts(X, y, *mean):
    family = GammaLS()
    return sg.SuperLSS(family, family.mean(*mean), family.scale()).fit_reml(X, y)


def wide(kind, claims=1):
    """Build a model with three blank rows carrying ``[claims, 0, 0]`` so the blank interval or
    level sits far from the curve."""
    name = "region" if kind == "ordered" else "age"
    declare = FACTOR["curve"] if kind == "ordered" else NUMBER[kind]
    X = (bands if kind == "ordered" else book)()[0]
    X = X[X[name].notna()].reset_index(drop=True)
    shape = np.sin(3.0 * X[name].astype(float).rank(pct=True) - 1.5)
    y = np.random.default_rng(5).poisson(0.15 * np.exp(0.6 * shape)).astype(float)
    y[:3] = [claims, 0, 0]
    X[name] = X[name].where(np.arange(len(X)) > 2, None if kind == "ordered" else np.nan)
    beside = "age" if kind == "ordered" else sg.cat("area")
    return lambda **o: model(declare(**o), beside), name, X, y


@in_turn("kind, missing", ["cr", "points", "polynomial", "line"], OPTION)
def test_a_number_terms_blank_is_a_marker_past_the_end_of_its_axis(kind, missing):
    """Number-term blanks render past the right end of the axis in matplotlib and on both Plotly scales.

    An ordinary interval fits within the y-axis, and the density strip uses non-blank rows only.
    """
    X, y, _ = book()
    fitted = model(NUMBER[kind](missing=missing), sg.cat("area")).fit_reml(X, y)
    level = fitted.term_inference("age").missing
    figure = fitted.plot("age", X=X)
    ((label, place, value),) = markers(figure.axes[0])
    assert label == LEVEL and place > np.nanmax(X.age)
    assert value == pytest.approx(level.relativity)
    # An interval of ordinary width fits completely within the y-axis.
    low, high = figure.axes[0].get_ylim()
    assert missing == "average" or low < level.ci_lower < level.ci_upper < high
    # The density strip below matches plotting the non-blank rows alone.
    seen = X.age.notna()
    alone = fitted.plot("age", X=X[seen])
    for one, other in zip(figure.axes[1].lines, alone.axes[1].lines, strict=True):
        np.testing.assert_array_equal(one.get_ydata(), other.get_ydata())
    assert markers(fitted.plot(X=X).axes[0]) == [(label, place, value)]
    figure = fitted.plot(engine="plotly", X=X)
    (trace,) = traced(figure, "age")
    index = list(figure.data).index(trace)
    link = figure.layout.updatemenus[0].buttons[1].args[0]["y"][index]
    assert (trace.y[0], link[0]) == pytest.approx((level.relativity, level.log_relativity))
    up = trace.error_y.array[0]
    assert missing == "average" or trace.y[0] + up == pytest.approx(level.ci_upper)
    density = [t for t in figure.data if t.legendgroup == "age:density"]
    assert np.isfinite(density[0].y).all() and max(density[0].y) == 1.0


def test_a_slopes_blank_is_named_beside_its_factor_per_unit():
    """A linear slope reports its blank relativity in the legend rather than on the per-unit axis.

    The blank level is a total relativity against 0, which has different units from the per-unit slope.
    """
    X, y, _ = book()
    fitted = model(NUMBER["slope"](missing="level"), sg.cat("area")).fit_reml(X, y)
    value = fitted.term_inference("age").missing.relativity
    words = f"age[{LEVEL}]: {value:.4g}, against a value of 0"
    figure = fitted.plot("age", X=X)
    assert words in [text.get_text() for text in figure.legends[0].get_texts()]
    assert markers(figure.axes[0]) == []
    assert all(np.isfinite(line.get_xdata()).all() for line in fitted.plot(X=X).axes[0].lines)
    (trace,) = traced(fitted.plot(engine="plotly", X=X), "age")
    assert trace.name == words and trace.y == (None,)


def height(figure):
    """Return the Plotly y-axis span from an explicit range or from visible traces and error bars."""
    if figure.layout.yaxis.range is not None:
        return np.ptp(figure.layout.yaxis.range)
    ends = []
    for trace in figure.data:
        if trace.yaxis in (None, "y") and trace.visible is not False:
            arms = [getattr(trace.error_y, arm, None) for arm in ("arrayminus", "array")]
            for sign, arm in zip((-1.0, 1.0), arms, strict=True):
                ends += [*(np.asarray(trace.y, float) + sign * np.asarray(arm or 0.0, float))]
    return np.nanmax(ends) - np.nanmin(ends)


@pytest.mark.parametrize("kind", ["points", "line", "ordered"])
def test_a_wide_interval_leaves_the_curve_half_the_height(kind):
    """A very wide blank interval is clipped so the main curve keeps at least half the y-axis height.

    Otherwise an imprecise blank level would flatten the curve to a line in both plotting engines.
    """
    built, name, X, y = wide(kind)
    seen = X[name].notna()
    fitted = built(missing="level").fit_reml(X, y)
    alone = built().fit_reml(X[seen], y[seen])
    level = fitted.term_inference(name).missing
    curve = alone.term_inference(name).relativity
    assert level.ci_upper - level.ci_lower > 8.0 * np.ptp(curve)
    both = [(fitted, X), (alone, X[seen])]
    tall, own = (np.ptp(m.plot(name, X=x).axes[0].get_ylim()) for m, x in both)
    assert tall <= 2.05 * own
    # The Plotly explorer opens on the first term without needing an explicit term name.
    for scale in ("response", "link"):
        tall, own = (height(m.plot(engine="plotly", X=x, scale=scale)) for m, x in both)
        assert tall <= 2.3 * own


def test_a_value_beyond_the_axis_stands_at_its_edge_and_is_named():
    built, _, X, y = wide("cr", claims=60)
    fitted = built(missing="level").fit_reml(X, y)
    level = fitted.term_inference("age").missing
    ax = fitted.plot("age", X=X).axes[0]
    ((label, _, value),) = markers(ax)
    assert value == ax.get_ylim()[1] < level.relativity
    assert label == f"age[{LEVEL}]: {level.relativity:.4g}, off the axis"
    (trace,) = traced(fitted.plot(engine="plotly", X=X), "age")
    assert trace.y[0] < level.relativity and f"{level.relativity:.4f}" in trace.hovertemplate
    # The Plotly error bar is clipped to the portion of the interval inside the y-axis.
    ends = trace.y[0] - trace.error_y.arrayminus[0], trace.y[0] + trace.error_y.array[0]
    assert ends == (min(level.ci_lower, trace.y[0]), trace.y[0])


def test_a_flat_curves_axis_holds_the_blanks_level():
    """When a shape constraint holds the curve flat, the y-axis still expands to show the blank level.

    A flat curve has no vertical span to preserve, so the blank marker must remain visible.
    """
    X, y, _ = book()
    y = np.where(X.age.isna(), y, np.where(X.age < 40, 2.0, 0.0))
    term = NUMBER["increasing"](missing="level")
    fitted = model(term, sg.cat("area")).fit_reml(X, y)
    found = fitted.term_inference("age")
    assert np.ptp(found.relativity) < 1e-6
    explorer = fitted.plot(X=X, engine="plotly").layout.yaxis.range
    for low, high in (fitted.plot("age", X=X).axes[0].get_ylim(), explorer):
        assert low < found.missing.relativity < high


@pytest.mark.parametrize("declare", [NUMBER["cr"], NUMBER["slope"], FACTOR["factor"]])
def test_a_held_terms_plot_names_the_holder(declare):
    X, y, _ = book()
    X["region"] = np.where(X.age.isna(), None, np.where(X.area == "A", "3", X.area))
    X["flag"] = np.where(X.age.isna(), "yes", "no")
    term = declare(missing="level")
    fitted = model(term, sg.cat("flag")).fit_reml(X, y)
    name = next(iter(fitted._specs))
    words = f"{name}[{LEVEL}]: level in 'flag'"
    legend = fitted.plot(name, X=X).legends[0]
    assert words in [text.get_text() for text in legend.get_texts()]
    assert traced(fitted.plot(engine="plotly", X=X), name, words)


def test_a_factors_blank_rows_count_in_its_bar():
    X, y, rows = bands()
    weight = rows["sample_weight"]
    fitted = model(sg.cat("region", missing="level"), "age").fit_reml(X, y, **rows)
    data = {term["name"]: term for term in fitted.plot_data(X=X, sample_weight=weight)["terms"]}
    strip = data["region"]["density"].set_index("level").relative_density
    peak = pd.Series(weight).groupby(X.region.fillna(LEVEL)).sum().max()
    assert strip[LEVEL] == pytest.approx(weight[X.region.isna()].sum() / peak)
    bars = fitted.plot("region", X=X, sample_weight=weight).axes[1].patches
    levels = list(fitted.term_inference("region").levels)
    assert bars[levels.index(LEVEL)].get_height() == pytest.approx(weight[X.region.isna()].sum())
    explorer = fitted.plot(engine="plotly", X=X, sample_weight=weight)
    (drawn,) = (trace for trace in explorer.data if trace.type == "bar" and LEVEL in trace.x)
    bar = dict(zip(drawn.x, drawn.y, strict=True))
    assert bar[LEVEL] / max(drawn.y) == pytest.approx(strip[LEVEL])


def test_a_surfaces_density_is_that_of_the_rows_with_both_values():
    X, y, _ = crossed()
    terms, columns = pair("surface")
    fitted = model(*terms).fit(X, y)
    frames, (name,) = (X, X[X[columns].notna().all(axis=1)]), fitted._interaction_specs
    whole, some = (fitted.plot_data(name, X=frame)["density"] for frame in frames)
    pd.testing.assert_frame_equal(whole, some)
    drawn = [fitted.plot(name, X=frame, engine="plotly").to_json() for frame in frames]
    assert drawn[0] == drawn[1]


@pytest.mark.parametrize("kind", ["factor", "curve"])
def test_a_comparison_draws_what_a_blank_reads_and_a_curve_over_its_values(kind):
    X, y, _ = bands()
    X["age"] = X.age.where(np.arange(len(X)) % 9 != 0)
    fits = {
        missing: model(FACTOR[kind](missing=missing), sg.s("age", k=5, missing=missing)).fit_reml(
            X, y
        )
        for missing in ("level", "average")
    }
    figure = plot_term_comparison(models=fits, X=X)
    levels, curves = (
        {t.name: t for t in figure.data if t.name in fits and t.mode == mode}
        for mode in ("markers+lines", "lines")
    )
    for name, fitted in fits.items():
        printed = fitted.relativities()["region"].set_index("level").relativity
        drawn = pd.Series(levels[name].y, index=levels[name].x)
        assert drawn.index[-1] == LEVEL
        # Ordered curves centre on their own average while factors anchor at base, so ratios differ
        # only by a constant factor across levels.
        shift = (drawn / printed).to_numpy()
        np.testing.assert_allclose(shift, shift[0], rtol=1e-12)
    for curve in curves.values():
        assert (curve.x[0], curve.x[-1]) == (X.age.min(), X.age.max())
        assert np.isfinite(np.asarray(curve.y, dtype=float)).all()


@in_turn("kind, missing", SHORT, OPTION)
def test_a_superlss_panel_marks_a_number_terms_blank_in_both_engines(kind, missing):
    X, _, _ = book()
    fitted = amounts(X, severity(X), NUMBER[kind](missing=missing), sg.cat("area"))
    found = fitted.term_inference("mean", "age")
    pair = X[:2].assign(age=[np.nan, found.x[9]], area="A")
    step = -np.diff(np.log(fitted.predict_parameters(pair)["mean"]))[0]
    ax = fitted.plot("mean", "age").axes[0]
    ((label, place, value),) = points(ax)
    assert label == LEVEL and place > np.nanmax(X.age)
    assert value == pytest.approx(found.effect[9] + step)
    (trace,) = traced(fitted.plot("mean", "age", engine="plotly"), "age")
    assert (trace.x[0], trace.y[0]) == pytest.approx((place, value))
    if missing == "average":
        assert trace.error_y.array is None
        return
    # In SuperLSS a slope is drawn about its training average, so its blank uses ``se_against_average``.
    level = found.missing
    half = 1.959964 * (level.se_against_average if kind == "slope" else level.se_log_relativity)
    assert (trace.error_y.arrayminus[0], trace.error_y.array[0]) == pytest.approx((half, half))
    assert ax.get_ylim()[0] <= value - half and value + half <= ax.get_ylim()[1]


def test_a_superlss_curve_keeps_half_the_height_beside_a_far_level():
    X, _, _ = book()
    gap = np.arange(len(X)) < 3
    X["age"] = np.where(gap, np.nan, np.random.default_rng(4).integers(18, 81, len(X)))
    fitted = amounts(X, severity(X) * np.where(gap, 40.0, 1.0), NUMBER["cr"](missing="level"))
    effect = fitted.term_inference("mean", "age")
    height = np.ptp([effect.lower_simultaneous, effect.upper_simultaneous])
    ax = fitted.plot("mean", "age").axes[0]
    ((label, _, value),) = points(ax)
    trace_of = fitted.plot("mean", "age", engine="plotly")
    (trace,) = traced(trace_of, "age")
    value_of_blank = effect.missing.log_relativity
    for limits, shown in ((ax.get_ylim(), value), (trace_of.layout.yaxis.range, trace.y[0])):
        assert np.ptp(limits) <= 2.3 * height and limits[1] == shown < value_of_blank
    assert label == trace.name == f"age[{LEVEL}]: {value_of_blank:.4g}, off the axis"


def test_actual_over_expected_has_the_blank_rows_as_its_last_bar():
    """Actual-versus-expected charts place the ``(missing)`` bar last in matplotlib and Plotly.

    Applies both to total responses and to threshold exceedance counts under ``above=``.
    """
    X, _, _ = book()
    fitted = amounts(X, severity(X), NUMBER["cr"](missing="level"))
    for above in (None, 1.5):
        table = fitted.actual_expected(X, severity(X), "age", above=above)
        ax, bars = plot_actual_expected(table).axes
        drawn = plotly_actual_expected(table)
        assert ax.get_xticklabels()[-1].get_text() == drawn.layout.xaxis3.ticktext[-1] == LEVEL
        for heights in ([bar.get_height() for bar in bars.patches], drawn.data[4].y):
            assert heights[-1] == X.age.isna().sum() and sum(heights) == len(X)


@pytest.mark.parametrize("declare", [NUMBER["cr"], FACTOR["factor"]])
def test_a_superlss_panel_names_the_holder(declare):
    X, _, _ = book()
    X["region"] = np.where(X.age.isna(), None, np.where(X.area == "A", "3", X.area))
    X["flag"] = np.where(X.age.isna(), "yes", "no")
    fitted = amounts(X, severity(X), declare(missing="level"), sg.cat("flag"))
    name = next(iter(fitted._model.layout.term_slices)).split(":")[1]
    words = f"{name}[{LEVEL}]: level in 'flag'"
    legend = fitted.plot("mean", name).axes[0].get_legend()
    assert words in [text.get_text() for text in legend.get_texts()]
    assert traced(fitted.plot("mean", name, engine="plotly"), name, words)
