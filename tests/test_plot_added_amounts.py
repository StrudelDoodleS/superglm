"""NEON: ``SuperGLM.plot()`` draws a term as it acts on the link: a factor, or an amount added."""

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
    """NEON: A Gaussian fit of amounts of about ``size`` unless ``how`` names a family, with the
    blank rows ``far`` times as large an amount away."""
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
    """NEON: The fitted line's heights, or the markers' of a panel of levels."""
    named = [line for line in ax.lines if line.get_label() == ax.get_ylabel()]
    (line,) = named or [line for line in ax.lines if line.get_marker() == "o"]
    return line.get_xdata(), line.get_ydata()


def reference(ax):
    """NEON: The height of the line of no effect, the first one drawn across the panel."""
    return next(line.get_ydata()[0] for line in ax.lines if line.get_zorder() == 0)


@pytest.mark.parametrize("name", ["x", "g", "o", "z", "v", "u", "h"])
def test_a_term_on_an_identity_link_is_drawn_as_the_amount_it_adds(mains, name):
    """NEON: Without this a level 300 above the base is drawn at ``exp(300)`` on an axis called
    "Relativity": here every kind of term, its interval and the line of no effect are in the
    units of the response."""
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
    """NEON: Without this an interaction's curves, cells, bars, slopes and surface are exponentials
    of amounts in the units of the response. The effects are those ``plot_data()`` lists, which
    for a surface were the logarithm of a cut-off exponential."""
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
    """NEON: Without this an effect of 0.00031 reads 0.00, -0.00 or 0.000 in the cells, the bars,
    the caption and the tooltips. A cell, a bar or a caption has three significant digits, a
    tooltip four; a factor keeps its decimals."""
    from superglm.plotting.shown import FACTOR, Shown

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

    amount = Shown(AMOUNT, multiplies=False)
    written = {0.00031346: "0.000313", 13182.5: "13200", 375.3: "375", -0.0: "0", -2.5: "-2.5"}
    assert [amount.write(value) for value in written] == list(written.values())
    assert FACTOR.write(0.00031346, ".2f") == "0.00"


@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_a_factor_smooths_curves_and_bands_are_amounts(basis):
    """NEON: Without this each level's curve and its interval are exponentials of amounts; the
    plotted ends are those of ``factor_smooth()``."""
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
    """NEON: Without this ``scale="link"`` changes nothing in a matplotlib plot, and the default
    calls a term on a probit or square-root link a relativity. Both engines draw the same
    numbers, whichever scale is asked for."""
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
    """NEON: The lowest and highest point of the shown traces of the upper panel, bars included."""
    shown = [t for t, seen in zip(figure.data, visible, strict=True) if seen and t.yaxis == "y"]
    ends = [np.asarray(trace.y, dtype=float) for trace in shown]
    bars = [trace for trace in shown if trace.error_y.array is not None]
    ends += [np.add(trace.y, trace.error_y.array) for trace in bars]
    ends += [np.subtract(trace.y, trace.error_y.arrayminus) for trace in bars]
    return np.nanmin(np.concatenate(ends)), np.nanmax(np.concatenate(ends))


def test_the_explorer_of_amounts_keeps_them_when_the_term_is_switched(mains):
    """NEON: Without this the explorer's term menu puts every term back to ``exp(effect)``. An
    explorer of amounts has one scale, so it offers no scale buttons. Each term's axis holds its
    bands, error bars and bases, and the line of no effect."""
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
    """NEON: Effects above 709 have no float64 exponential: ``plot("g")`` stopped with "'yerr' must
    not contain negative values", and a curve was missing where its exponential was infinite.
    ``scale="response"`` still asks for the exponential: it is cut where its interval is."""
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


@pytest.mark.parametrize("term", ["x", "o"])
def test_a_blank_level_stands_at_the_amount_it_adds(term):
    """NEON: Without this the marker of the blank rows and its interval are exponentials beside a
    curve of amounts. A wide interval is still cut, so the curve keeps half the height."""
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
    """NEON: Without this the explorer's marker "off the axis" lies inside the band of a curve, and
    an ordered factor's blank level stretches the axis until the curve is flat. matplotlib and the
    explorer place it alike."""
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
    """NEON: Without this the explorer's line at a change point ends inside the curve's band."""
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
    """NEON: Without this the Link button of a log link shows every term at once when there are
    bases, and keeps "Relativity" in an ordered curve's tooltip and the factor of a number's blank
    rows in the legend. The dropdown alone says which traces are visible, and bases have points on
    the link scale only."""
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


OFFSETS = [
    ("poisson", "link", "η (link scale)"),
    ("gaussian", None, AMOUNT),
    ("gaussian", "response", "Relativity"),
    ("binomial", None, "Relativity"),
]


@pytest.mark.parametrize("family, scale, name", OFFSETS)
def test_an_offset_is_drawn_as_the_terms_beside_it_are(family, scale, name):
    """NEON: Without this the offset's panel is a factor beside effects (a log link with
    ``scale="link"``), or an amount under an axis called "Relativity" with no effect at 1 (a
    Gaussian with ``scale="response"``, and a logit)."""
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
    if family != "poisson":  # NEON: the log link's dropdown goes back to the factors
        assert relayout["yaxis.title.text"] == name and f"{name}: " in trace.hovertemplate
        assert relayout["shapes[0].y0"] == (1.0 if factor else 0.0)


@pytest.mark.parametrize("jump", [False, True])
def test_a_wide_band_beside_a_factor_smooth_leaves_the_line_a_third_of_the_height(jump):
    """NEON: A factor's axis stops at three times the curve's maximum there, which for an amount
    below 0 lies under the curve. Without its own rule the line of amounts is flat or cut off.
    A curve with a jump is drawn with a gap, a ``NaN``, which the limit must pass over."""
    from superglm.plotting import plot_term
    from superglm.plotting.shown import shown_as

    own = sg.interaction(FactorSmooth("x", group="g", basis="sz"))
    curve = sg.s("x", k=8).jump(at=5.0) if jump else sg.s("x", k=8)
    model = fitted([curve, own])
    term = model.term_inference("x")
    wide = replace(term, se_log_relativity=1000.0 * term.se_log_relativity)
    ax = plot_term(wide, model=model, shown=shown_as(model._link, None)).axes[0]
    assert np.ptp(ax.get_ylim()) == pytest.approx(3.0 * np.ptp(term.log_relativity))
