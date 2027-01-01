"""Regression tests for link-appropriate display scales and ``scale=`` in ``SuperGLM.plot()``."""

from dataclasses import replace

import matplotlib
import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.features.factor_smooth import FactorSmooth

matplotlib.use("Agg")

Z = 1.959963984540054
ORDER = ["1", "2", "3", "4"]
AMOUNT = "Added amount"


def book(n=1500):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "x": rng.uniform(0, 10, n),
            "v": rng.uniform(0, 1, n),
            "z": rng.normal(0, 1, n),
            "u": rng.normal(0, 1, n),
            "g": rng.choice(list("ABC"), n),
            "h": rng.choice(["s", "t"], n),
            "o": rng.choice(ORDER, n),
        }
    )
    eta = (
        0.8 * np.sin(X.x)
        + X.g.map({"A": 0.0, "B": 1.0, "C": -0.5})
        + 0.3 * X.z * (1 + X.v)
        + 0.2 * X.o.astype(float)
        + 0.3 * X.v * (X.g == "B")
    )
    return X, eta.to_numpy(), rng


def ordered(**options):
    basis = sg.Spline(kind="ps", k=5)
    return sg.term("o", sg.OrderedCategorical(order=ORDER, basis=basis, **options))


def fitted(terms, size=300.0, blank=None, far=0.0, **how):
    """Fit a Gaussian model (or the family in ``how``) with effects of scale ``size``.

    When ``blank`` names a column, roughly 5% of its rows are set missing with
    a shift of ``far`` on the base linear predictor.
    """
    X, eta, rng = book()
    if blank is not None:
        X[blank] = X[blank].where(rng.uniform(size=len(X)) > 0.05)
        eta = eta + far * X[blank].isna()
    y = size * (eta + rng.normal(0, 0.3, len(X)))
    if how.get("family") == "poisson":
        y = rng.poisson((3 + 0.5 * eta) ** 2).astype(float)
    elif how.get("family") == "binomial":
        y = (eta + rng.normal(size=len(X)) > 0.3).astype(float)
    how = {"family": "gaussian"} | how
    return sg.SuperGLM(selection_penalty=0.0, terms=terms, **how).fit_reml(X, y)


@pytest.fixture(scope="module")
def mains():
    broken = sg.term("v", sg.Piecewise(breaks=[0.3, 0.6]))
    terms = [sg.s("x", k=8), sg.cat("g", base="A"), ordered(), sg.term("z", sg.Numeric()), broken]
    return fitted([*terms, sg.term("u", sg.Polynomial(degree=2)), sg.re("h")])


PAIRS = ["x:g", "g:h", "z:g", "z:u", "v:z", "x:v"]


def crossed(size):
    x, v, g, h = sg.s("x", k=7), sg.s("v", k=5), sg.cat("g", base="A"), sg.cat("h", base="s")
    z, u = sg.term("z", sg.Numeric()), sg.term("u", sg.Numeric())
    both = [(x, g), (g, h), (z, g), (z, u), (v, z), (x, v)]
    return fitted([x, v, g, h, z, u, *(sg.interaction(*pair) for pair in both)], size=size)


@pytest.fixture(scope="module")
def pairs():
    return crossed(3e5)


def three_digits(values):
    return [float(f"{value:.3g}") for value in values]


def points(ax):
    """Return ``(x, y)`` for the fitted line or categorical markers on ``ax``."""
    named = [line for line in ax.lines if line.get_label() == ax.get_ylabel()]
    (line,) = named or [line for line in ax.lines if line.get_marker() == "o"]
    return line.get_xdata(), line.get_ydata()


def reference(ax):
    """Return the y-coordinate of the panel's no-effect reference line (``zorder == 0``)."""
    return next(line.get_ydata()[0] for line in ax.lines if line.get_zorder() == 0)


@pytest.mark.parametrize("name", ["x", "g", "o", "z", "v", "u", "h"])
def test_a_term_on_an_identity_link_is_drawn_as_the_amount_it_adds(mains, name):
    """Pin all main-effect kinds on an identity link to additive amounts, CIs and 0 baseline.

    Without this, an effect of 300 plots at ``exp(300)`` on an axis labelled "Relativity".
    """
    term = mains.term_inference(name)
    ax = mains.plot(name).axes[0]
    at, drawn = points(ax)
    effect, half = np.asarray(term.log_relativity), Z * np.asarray(term.se_log_relativity)
    if term.kind == "piecewise":
        drawn = np.interp(term.x, at, drawn)
    np.testing.assert_allclose(drawn, np.broadcast_to(effect, drawn.shape), rtol=1e-12, atol=1e-9)
    assert (ax.get_ylabel(), reference(ax)) == (AMOUNT, 0.0)
    low, high = ax.get_ylim()
    assert low <= (effect - half).min() and (effect + half).max() <= high
    assert high - low < 1.2 * (max(0.0, (effect + half).max()) - min(0.0, (effect - half).min()))


@pytest.mark.parametrize("name", PAIRS)
def test_an_interaction_on_an_identity_link_is_drawn_as_the_amount_it_adds(pairs, name):
    """Pin all interaction kinds on an identity link to additive amounts matching ``plot_data()``.

    Without this, interaction curves, cells, bars, slopes and surfaces exponentiate amounts,
    and surface ``plot_data()`` recovers ``log_relativity`` from a clipped exponential.
    """
    with np.errstate(over="ignore"):
        table = pairs.plot_data(name, n_points=40)["effect"]
    figure = pairs.plot(name, n_points=40)
    solid = pairs.plot(name, n_points=40, engine="plotly").data
    ax = figure.axes[0]
    effect = table[next(c for c in table if c.startswith("log_") or c == "coef")].to_numpy()
    if name == "x:g":
        drawn = [np.concatenate([line.get_ydata() for line in ax.lines[:3]])]
        drawn.append(np.concatenate([trace.y for trace in solid]))
    elif name == "g:h":
        assert [float(text.get_text()) for text in ax.texts] == three_digits(effect)
        drawn = [ax.images[0].get_array().ravel(), np.ravel(solid[0].z)]
    elif name in ("z:g", "z:u"):
        drawn = [[bar.get_height() for bar in ax.patches], solid[0].y]
    elif name == "v:z":
        effect = table["log_total_relativity"].to_numpy()
        drawn = [
            points_of_slope.get_ydata()
            for points_of_slope in ax.lines
            if points_of_slope.get_zorder() == 5
        ]
        drawn.append(next(trace.y for trace in solid if trace.name == AMOUNT))
    else:
        levels = ax.collections[0].levels
        assert effect.min() > levels[0] and effect.max() < levels[-1]
        drawn = [np.ravel(solid[0].z)]
    for values in drawn:
        np.testing.assert_allclose(values, effect, rtol=1e-12, atol=1e-6)
    titles = [ax.get_ylabel(), figure.axes[-1].get_ylabel()]
    assert any(title.startswith(AMOUNT) for title in titles)


def test_a_small_amount_is_not_written_as_zero():
    """Pin significant-figure formatting for additive labels (3 digits) and tooltips (4 digits).

    Without this, small amounts such as 0.00031 format as 0.00, -0.00 or 0.000 in heatmap cells,
    bars, captions and tooltips; factors keep their fixed decimal formats.
    """
    from superglm.plotting.shown import FACTOR, shown_as

    model = crossed(1e-3)
    for name in ("g:h", "z:g", "z:u"):
        table = model.plot_data(name)["effect"]
        effect = table[next(c for c in table if c.startswith("log_") or c == "coef")]
        trace = model.plot(name, engine="plotly").data[0]
        assert [float(text) for text in np.ravel(trace.text)] == three_digits(effect)
        assert ":.4r}" in trace.hovertemplate and "%{text}" not in trace.hovertemplate
    cells = [float(text.get_text()) for text in model.plot("g:h").axes[0].texts]
    assert cells == three_digits(model.plot_data("g:h")["effect"].log_relativity)
    slope = model.plot("v:z")
    (said,) = three_digits([slope.axes[0].lines[-1].get_ydata()[0]])
    assert said > 0 and f"Dashed line: {said:g}, averaged" in slope.texts[0].get_text()

    hovers = [trace.hovertemplate for trace in model.plot(engine="plotly").data]
    assert all(":.4r}" in hover for hover in hovers if hover)
    (number,) = [hover for hover in hovers if (hover or "").startswith("z: per unit")]
    low = model.term_inference("z")
    low = low.log_relativity[0] - Z * low.se_log_relativity[0]
    assert f"CI: [{low:.4g}, " in number

    amount = shown_as(model._link, None)
    written = {0.00031346: "0.000313", 13182.5: "13200", 375.3: "375", -0.0: "0", -2.5: "-2.5"}
    assert [amount.write(value) for value in written] == list(written.values())
    assert FACTOR.write(0.00031346, ".2f") == "0.00"


@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_a_factor_smooths_curves_and_bands_are_amounts(basis):
    """Pin ``FactorSmooth`` curves and confidence bands on an identity link to ``factor_smooth()``.

    Without this, per-level curves and intervals exponentiate additive effects.
    """
    own = sg.interaction(FactorSmooth("x", group="g", basis=basis, name="own"))
    model = fitted([own] if basis == "fs" else [sg.s("x", k=8), own])
    curves = model.factor_smooth("own", grid=30).curves
    ax = model.plot("own", n_points=30).axes[0]
    lines = [line.get_ydata() for line in ax.lines if line.get_label() in "ABC"]
    for level, line in zip("ABC", lines, strict=True):
        rows = curves[curves.level == level]
        seen = np.isfinite(line)
        np.testing.assert_allclose(line[seen], rows.effect[seen])
    assert (ax.get_ylabel(), ax.lines[-1].get_ydata()[0]) == (AMOUNT, 0.0)
    ends = np.concatenate([path.vertices[:, 1] for c in ax.collections for path in c.get_paths()])
    inside = curves if basis == "fs" else curves[curves.own_range]
    assert ends.min() == pytest.approx(inside.lower.min())
    assert ends.max() == pytest.approx(inside.upper.max())


LINKS = [
    ({"family": "poisson"}, "Relativity"),
    ({"family": "poisson", "link": "sqrt"}, "Added amount (sqrt link)"),
    ({"family": "binomial"}, "Relativity"),
    ({"family": "binomial", "link": "probit"}, "Added amount (probit link)"),
    ({"family": "gaussian"}, AMOUNT),
]


@pytest.mark.parametrize("how, acts", LINKS, ids=["log", "sqrt", "logit", "probit", "identity"])
def test_scale_chooses_the_numbers_on_every_link(how, acts):
    """Pin default, ``scale="response"`` and ``scale="link"`` values and labels in both engines.

    Without this, matplotlib ignores ``scale="link"`` and non-identity additive links (probit,
    square root) default to relativities.
    """
    model = fitted([sg.s("x", k=8), sg.cat("g", base="A")], size=1.0, **how)
    term = model.term_inference("g")
    factors = term.relativity, term.ci_upper
    amounts = term.log_relativity, term.log_relativity + Z * term.se_log_relativity
    for scale, name in ((None, acts), ("response", "Relativity"), ("link", "η (link scale)")):
        drawn, top = factors if name == "Relativity" else amounts
        given = {} if scale is None else {"scale": scale}
        ax = model.plot("g", **given).axes[0]
        explorer = model.plot(["g", "x"], engine="plotly", **given)
        trace = explorer.data[0]
        np.testing.assert_allclose(points(ax)[1], drawn, rtol=1e-12)
        np.testing.assert_allclose(trace.y, drawn, rtol=1e-12)
        np.testing.assert_allclose(np.add(trace.y, trace.error_y.array), top, rtol=1e-12)
        none = 1.0 if name == "Relativity" else 0.0
        assert (ax.get_ylabel(), reference(ax)) == (name, none)
        assert (explorer.layout.yaxis.title.text, explorer.layout.shapes[0].y0) == (name, none)


def drawn_reach(figure, visible):
    """Return the min and max y across visible upper-panel traces, error bars included."""
    shown = [t for t, seen in zip(figure.data, visible, strict=True) if seen and t.yaxis == "y"]
    ends = [np.asarray(trace.y, dtype=float) for trace in shown]
    bars = [trace for trace in shown if trace.error_y.array is not None]
    ends += [np.add(trace.y, trace.error_y.array) for trace in bars]
    ends += [np.subtract(trace.y, trace.error_y.arrayminus) for trace in bars]
    return np.nanmin(np.concatenate(ends)), np.nanmax(np.concatenate(ends))


def test_the_explorer_of_amounts_keeps_them_when_the_term_is_switched(mains):
    """Pin the additive Plotly explorer to one scale, consistent term switching and full y-ranges.

    Without this, the term dropdown resets panels to ``exp(effect)``, offers redundant scale
    buttons, or omits confidence bands, error bars, bases and the zero line from the y-range.
    """
    figure = mains.plot(engine="plotly", show_bases=True)
    assert figure.layout.yaxis.range == tuple(
        figure.layout.updatemenus[0].buttons[0].args[1]["yaxis.range"]
    )
    (menu,) = figure.layout.updatemenus
    assert [button.label for button in menu.buttons] == mains._feature_order
    for name, button in zip(mains._feature_order, menu.buttons, strict=True):
        restyle, relayout = button.args
        effect = mains.term_inference(name).log_relativity
        own = [
            np.asarray(y, dtype=float)
            for y, trace in zip(restyle["y"], figure.data, strict=True)
            if trace.name == AMOUNT and trace.legendgroup.startswith(f"{name}:")
        ]
        assert np.ptp(own[0]) == pytest.approx(np.ptp(effect))
        assert relayout["yaxis.title.text"] == AMOUNT and relayout["shapes[0].y0"] == 0.0
        assert "updatemenus[0].active" not in relayout
        low, high = drawn_reach(figure, restyle["visible"])
        bottom, top = relayout["yaxis.range"]
        assert bottom < min(low, 0.0) and max(high, 0.0) < top
        assert top - bottom == pytest.approx(1.3 * (max(high, 0.0) - min(low, 0.0)))
        assert all(f"{AMOUNT}: " in hover for hover in restyle["hovertemplate"] if hover)
    bases = [trace for trace in figure.data if trace.legendgroup == "x:basis"]
    assert bases and all(trace.visible is True for trace in bases)


@pytest.mark.filterwarnings("error")
def test_amounts_in_the_thousands_are_drawn_without_an_overflow():
    """Pin large additive effects (> 709) against overflow and clip factors at ``exp(±500)``.

    Without this, ``exp(effect)`` overflows float64 and raises error-bar or axis-limit errors.
    """
    from superglm.plotting import plot_interaction

    own = sg.interaction(FactorSmooth("x", group="h", basis="sz", name="own"))
    model = fitted([sg.s("x", k=8), sg.cat("g", base="A"), ordered(), own], size=3000.0)
    for name in ("x", "g", "o", "own"):
        low, high = model.plot(name).axes[0].get_ylim()
        assert -2e4 < low < high < 2e4
    plot_interaction(model, "own")
    explorer = model.plot(engine="plotly")
    assert all(np.isfinite(trace.y).all() for trace in explorer.data)
    with np.errstate(over="ignore"):
        _, factors = points(model.plot("g", scale="response").axes[0])
        explorer = model.plot(["g", "x"], engine="plotly", scale="response")
        assert np.isfinite(model.plot("own", scale="response").axes[0].get_ylim()).all()
    np.testing.assert_array_equal(factors, np.exp([0.0, 500.0, -500.0]))
    np.testing.assert_array_equal(explorer.data[0].y, factors)


@pytest.mark.pins_behaviour
def test_a_number_in_small_units_keeps_its_factor():
    """Pin a slope above 500 per unit, as a column that runs from 0 to 0.002 has.

    Cut at ``exp(500)`` like the other terms, a mean that triples over the column would be drawn
    as 2.7 times, outside its own interval.
    """
    X = pd.DataFrame({"x": np.tile([0.0, 0.0, 0.002, 0.002], 200), "g": ["a", "b"] * 400})
    model = sg.SuperGLM(family="poisson", selection_penalty=0, terms=["x", sg.cat("g")])
    model.fit(X, np.tile([1.0, 3.0, 5.0, 7.0], 200))
    wanted = np.log(3) / 0.002
    line = next(one for one in model.plot("x").axes[0].lines if one.get_label() == "Relativity")
    bar = next(one for one in model.plot(engine="plotly").data if one.legendgroup == "x:line")
    drawn = np.log([line.get_ydata()[0], bar.y[0]])
    np.testing.assert_allclose(drawn, wanted, rtol=1e-6)
    assert bar.error_y.arrayminus[0] > 0


@pytest.mark.parametrize("term", ["x", "o"])
def test_a_blank_level_stands_at_the_amount_it_adds(term):
    """Pin blank-row markers and intervals on an identity link to additive amounts in both engines.

    Without this, the blank-row marker and its error bars exponentiate the effect beside an
    additive curve.
    """
    declared = sg.s("x", k=8, missing="level") if term == "x" else ordered(missing="level")
    model = fitted([declared, sg.cat("g", base="A")], blank=term)
    level = model.term_inference(term).missing
    ax = model.plot(term).axes[0]
    (marker,) = [line for line in ax.lines if line.get_label() == "(missing)"]
    assert marker.get_ydata()[0] == pytest.approx(level.log_relativity)
    figure = model.plot(engine="plotly")
    (trace,) = [trace for trace in figure.data if trace.name == "(missing)"]
    assert "Added amount: " in trace.hovertemplate
    assert trace.y[-1] == pytest.approx(level.log_relativity)
    assert trace.error_y.array[-1] == pytest.approx(Z * level.se_log_relativity)


@pytest.mark.parametrize("term", ["x", "o"])
def test_a_far_blank_level_is_marked_at_the_edge_and_the_curve_keeps_its_height(term):
    """Pin clipped out-of-range blank-row markers to the panel edge in matplotlib and Plotly.

    Without this, Plotly places an "off the axis" marker inside the curve's confidence band,
    and an ordered factor's extreme blank level flattens the fitted curve.
    """
    declared = sg.s("x", k=8, missing="level") if term == "x" else ordered(missing="level")
    model = fitted([declared, sg.cat("g", base="A")], blank=term, far=-100.0)
    ax, figure = model.plot(term).axes[0], model.plot(engine="plotly")
    (mark,) = [trace for trace in figure.data if "off the axis" in (trace.name or "")]
    amount = model.term_inference(term).missing.log_relativity
    assert mark.name == f"{term}[(missing)]: {round(amount, -2):.0f}, off the axis"
    assert mark.name in [line.get_label() for line in ax.lines]
    bottom, top = figure.layout.yaxis.range
    others = [trace.visible and trace is not mark for trace in figure.data]
    low, high = drawn_reach(figure, others)
    assert mark.y[0] == pytest.approx(bottom) and mark.marker.symbol == "triangle-down"
    assert bottom < low < high < top < 2e3 and high - low > 0.4 * (top - bottom)


def test_the_line_of_a_change_point_crosses_the_whole_panel():
    """Pin Plotly change-point lines to span the full y-axis range past the confidence band.

    Without this, a change-point vertical line stops inside the curve's confidence band.
    """
    rising, falling = sg.Constraint.fit.increasing, sg.Constraint.fit.decreasing
    found = sg.change_point(within=(1.0, 4.0))
    hill = sg.s("x", k=8, constraint=rising.below(found) & falling.above(found))
    figure = fitted([hill, sg.cat("g", base="A")]).plot(engine="plotly")
    line = next(trace for trace in figure.data if trace.name == "Change point")
    assert line.y == pytest.approx(figure.layout.yaxis.range)
    marks = ("Change point", "Fits about as well")
    low, high = drawn_reach(figure, [t.visible and t.name not in marks for t in figure.data])
    assert line.y[0] < low and high < line.y[1]


def test_the_link_button_shows_the_chosen_term_and_calls_nothing_a_relativity():
    """Pin the Plotly Link toggle to isolate the active term's bases and clear relativity labels.

    Without this, clicking Link shows basis traces for every term at once, keeps "Relativity"
    in ordered-curve tooltips, and leaves exponentiated blank-level values in numeric legends.
    """
    terms = [ordered(), sg.s("x", k=6), sg.s("v", k=5), sg.term("z", sg.Numeric(missing="level"))]
    model = fitted(terms, blank="z", family="poisson", link="log")
    opened = model.plot(engine="plotly", show_bases=True)
    (response, _), (link, _) = (b.args for b in opened.layout.updatemenus[0].buttons)
    assert "visible" not in response and "visible" not in link
    assert all("Relativity" not in hover for hover in link["hovertemplate"] if hover)
    level = model.term_inference("z").missing
    for restyle, value in ((response, level.relativity), (link, level.log_relativity)):
        assert f"z[(missing)]: {value:.4g}, against a value of 0" in restyle["name"]
    for name, button in zip(
        model._feature_order, opened.layout.updatemenus[1].buttons, strict=True
    ):
        for trace, seen in zip(opened.data, button.args[0]["visible"], strict=True):
            if (trace.legendgroup or "").endswith(":basis"):
                assert bool(seen) == trace.legendgroup.startswith(f"{name}:")
    for i, trace in enumerate(opened.data):
        if (trace.legendgroup or "").endswith(":basis"):
            assert len(trace.y) == len(response["y"][i]) == 0 < len(link["y"][i])
    linked = model.plot(engine="plotly", show_bases=True, scale="link")
    assert [trace.name for trace in linked.data] == link["name"]
    assert [trace.hovertemplate for trace in linked.data] == link["hovertemplate"]


OFFSETS = {
    "poisson": {"link": "η (link scale)"},
    "gaussian": {None: AMOUNT, "response": "Relativity"},
    "binomial": {None: "Relativity"},
}


@pytest.mark.parametrize("family", OFFSETS)
def test_an_offset_is_drawn_as_the_terms_beside_it_are(family):
    """Pin locked offset panels to match the figure's display scale across families and engines.

    Without this, the offset panel draws factors beside link-scale effects on Poisson, or
    additive amounts under a "Relativity" label on logit and Gaussian ``scale="response"``.
    """
    X, eta, rng = book()
    offset = np.log(rng.uniform(0.5, 2.0, len(X)))
    eta = 0.5 * eta + offset
    y = {
        "poisson": rng.poisson(np.exp(eta)).astype(float),
        "gaussian": eta + rng.normal(0, 0.1, len(X)),
        "binomial": (rng.uniform(size=len(X)) < 1 / (1 + np.exp(-eta))).astype(float),
    }[family]
    terms = [sg.cat("g"), sg.cat("h")]
    model = sg.SuperGLM(family=family, selection_penalty=0.0, terms=terms).fit(X, y, offset=offset)
    for scale, name in OFFSETS[family].items():
        factor = name == "Relativity"
        titled = {ax.get_title(): ax for ax in model.plot(scale=scale).axes}
        locked = titled["(offset) (locked)"]
        assert (locked.get_ylabel(), reference(locked)) == (name, 1.0 if factor else 0.0)
        assert locked.get_yscale() == ("log" if factor else "linear")
        line = next(line for line in locked.lines if len(line.get_xdata()) == 200)
        drawn = np.exp(line.get_xdata()) if factor else line.get_xdata()
        np.testing.assert_array_equal(line.get_ydata(), drawn)
        figure = model.plot(engine="plotly", scale=scale)
        (trace,) = [trace for trace in figure.data if trace.name.startswith("(offset)")]
        np.testing.assert_array_equal(trace.y, drawn)
        relayout = figure.layout.updatemenus[-1].buttons[-1].args[1]
        if family != "poisson":  # Log-link term dropdown resets to response-scale factors.
            assert relayout["yaxis.title.text"] == name and f"{name}: " in trace.hovertemplate
            assert relayout["shapes[0].y0"] == (1.0 if factor else 0.0)


def test_a_wide_band_beside_a_factor_smooth_leaves_the_line_a_third_of_the_height():
    """Pin the additive y-axis limit beside an ``sz`` term, skipping ``NaN`` jump gaps.

    Without its own span rule, the multiplicative ``3 * max`` upper limit lies below negative
    additive curves and flattens or clips the line.
    """
    from superglm.plotting import plot_term
    from superglm.plotting.shown import shown_as

    own = sg.interaction(FactorSmooth("x", group="g", basis="sz"))
    model = fitted([sg.s("x", k=8).jump(at=5.0), own])
    term = model.term_inference("x")
    wide = replace(term, se_log_relativity=1000.0 * term.se_log_relativity)
    ax = plot_term(wide, model=model, shown=shown_as(model._link, None)).axes[0]
    assert np.ptp(ax.get_ylim()) == pytest.approx(3.0 * np.ptp(term.log_relativity))
