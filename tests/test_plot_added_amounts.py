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


def fitted(terms, size=300.0, blank=None, **how):
    """NEON: A Gaussian fit of amounts of about ``size`` unless ``how`` names a family."""
    X, eta, rng = book()
    if blank is not None:
        X[blank] = X[blank].where(rng.uniform(size=len(X)) > 0.05)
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


@pytest.fixture(scope="module")
def pairs():
    x, v, g, h = sg.s("x", k=7), sg.s("v", k=5), sg.cat("g", base="A"), sg.cat("h", base="s")
    z, u = sg.term("z", sg.Numeric()), sg.term("u", sg.Numeric())
    crossed = [(x, g), (g, h), (z, g), (z, u), (v, z), (x, v)]
    return fitted([x, v, g, h, z, u, *(sg.interaction(*pair) for pair in crossed)])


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
    of amounts in the units of the response. The effects are those ``plot_data()`` lists."""
    table = pairs.plot_data(name, n_points=40)["effect"]
    figure = pairs.plot(name, n_points=40)
    solid = pairs.plot(name, n_points=40, engine="plotly").data
    ax = figure.axes[0]
    effect = table[next(c for c in table if c.startswith("log_") or c == "coef")].to_numpy()
    if name == "x:g":
        drawn = [np.concatenate([line.get_ydata() for line in ax.lines[:3]])]
        drawn.append(np.concatenate([trace.y for trace in solid]))
    elif name == "g:h":
        assert [float(text.get_text()) for text in ax.texts] == list(np.round(effect, 2))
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
        np.testing.assert_allclose(values, effect, rtol=1e-12, atol=1e-9)
    titles = [ax.get_ylabel(), figure.axes[-1].get_ylabel()]
    assert any(title.startswith(AMOUNT) for title in titles)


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


def test_the_explorer_of_amounts_keeps_them_when_the_term_is_switched(mains):
    """NEON: Without this the explorer's term menu puts every term back to ``exp(effect)``. An
    explorer of amounts has one scale, so it offers no scale buttons."""
    figure = mains.plot(engine="plotly", show_bases=True)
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
        assert relayout["yaxis.autorange"] is True and "updatemenus[0].active" not in relayout
        assert all(f"{AMOUNT}: " in hover for hover in restyle["hovertemplate"] if hover)
    bases = [trace for trace in figure.data if trace.legendgroup == "x:basis"]
    assert bases and all(trace.visible is True for trace in bases)


@pytest.mark.filterwarnings("error")
def test_amounts_in_the_thousands_are_drawn_without_an_overflow():
    """NEON: Effects above 709 have no float64 exponential: ``plot("g")`` stopped with "'yerr' must
    not contain negative values", and a curve was missing where its exponential was infinite."""
    own = sg.interaction(FactorSmooth("x", group="h", basis="sz", name="own"))
    model = fitted([sg.s("x", k=8), sg.cat("g", base="A"), ordered(), own], size=3000.0)
    for name in ("x", "g", "o", "own"):
        low, high = model.plot(name).axes[0].get_ylim()
        assert -2e4 < low < high < 2e4
    explorer = model.plot(engine="plotly")
    assert all(np.isfinite(trace.y).all() for trace in explorer.data)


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
    if term == "x":
        (trace,) = [trace for trace in figure.data if trace.name == "(missing)"]
        assert "Added amount: " in trace.hovertemplate
    else:
        trace = next(trace for trace in figure.data if trace.name == "Free levels")
    assert trace.y[-1] == pytest.approx(level.log_relativity)
    assert trace.error_y.array[-1] == pytest.approx(Z * level.se_log_relativity)


def test_an_offset_is_drawn_on_the_link_scale_with_the_terms():
    """NEON: Without this ``scale="link"`` drew the offset's panel as a factor on a log axis beside
    terms drawn as their effects."""
    X, eta, rng = book()
    offset = np.log(rng.uniform(0.5, 2.0, len(X)))
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=[sg.cat("g")])
    model.fit(X, rng.poisson(np.exp(0.5 * eta + offset)).astype(float), offset=offset)
    titled = {ax.get_title(): ax for ax in model.plot(scale="link").axes}
    locked = titled["(offset) (locked)"]
    assert locked.get_yscale() == "linear" and reference(locked) == 0.0
    line = next(line for line in locked.lines if len(line.get_xdata()) == 200)
    np.testing.assert_array_equal(line.get_ydata(), line.get_xdata())


def test_a_wide_band_beside_a_factor_smooth_leaves_the_line_a_third_of_the_height():
    """NEON: A factor's axis stops at three times the curve's maximum there, which for an amount
    below 0 lies under the curve. Without its own rule the line of amounts is flat or cut off."""
    from superglm.plotting import plot_term
    from superglm.plotting.shown import shown_as

    own = sg.interaction(FactorSmooth("x", group="g", basis="sz"))
    model = fitted([sg.s("x", k=8), own])
    term = model.term_inference("x")
    wide = replace(term, se_log_relativity=1000.0 * term.se_log_relativity)
    ax = plot_term(wide, model=model, shown=shown_as(model._link, None)).axes[0]
    assert np.ptp(ax.get_ylim()) == pytest.approx(3.0 * np.ptp(term.log_relativity))
