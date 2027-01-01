"""The offset drawn as a locked term in ``plot()`` and ``plot_data()`` (row O7).

An offset's coefficient is fixed at 1, so its panel is the line
``log relativity = offset`` on the grid: the effect must equal the grid
exactly, with no interval. A "Refit offsets" clone draws each held term from
its stored curve, which must equal ``EditorSession.edited_offset`` on that
grid to the last bit.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import json

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.editor import EditorSession

U = np.finfo(np.float64).eps / 2


def _book(seed: int = 4, n: int = 2_000):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"region": rng.choice(["A", "B", "C"], n), "x": rng.uniform(0.0, 10.0, n)})
    exposure = rng.uniform(0.05, 1.0, n)
    y = rng.poisson(0.3 * exposure * np.exp(0.05 * X["x"])).astype(float)
    weights = rng.uniform(0.5, 1.5, n)
    return X, y, np.log(exposure), weights


@pytest.fixture(scope="module")
def offset_model():
    X, y, o, w = _book()
    model = sg.SuperGLM(
        family="poisson",
        selection_penalty=0,
        features={"region": sg.Categorical(), "x": sg.Spline(k=6)},
    ).fit(X, y, sample_weight=w, offset=o)
    return model, X, y, o, w


def test_the_offset_panel_comes_last_as_the_line_y_equals_x(offset_model):
    model, _, _, o, w = offset_model
    payload = model.plot_data(n_points=50)
    names = [term["name"] for term in payload["terms"]]
    assert names == ["region", "x", sg.OFFSET]
    panel = payload["terms"][-1]
    assert panel["term_kind"] == "offset"
    assert panel["metadata"]["locked"] is True
    assert panel["metadata"]["label"] == "fixed at 1, not estimated"
    effect = panel["effect"]
    grid = np.linspace(o.min(), o.max(), 50)
    np.testing.assert_array_equal(effect["x"], grid)
    np.testing.assert_array_equal(effect["log_relativity"], grid)
    np.testing.assert_array_equal(effect["relativity"], np.exp(grid))
    assert list(effect.columns) == ["x", "log_relativity", "relativity"]
    density = panel["density"]
    np.testing.assert_array_equal(density["x"], grid)
    assert density["density"].max() == 1.0


def test_the_offset_panel_can_be_named_alone(offset_model):
    model, *_ = offset_model
    payload = model.plot_data(terms=sg.OFFSET, n_points=20)
    assert [term["name"] for term in payload["terms"]] == [sg.OFFSET]


def test_plot_draws_the_locked_panel_last_on_a_log_axis(offset_model):
    model, *_ = offset_model
    figure = model.plot()
    titled = [ax for ax in figure.axes if ax.get_title()]
    assert titled[-1].get_title() == "(offset) (locked)"
    assert titled[-1].get_yscale() == "log"


def test_a_large_additive_offset_draws_its_locked_panel():
    """An identity link accepts an offset near 1,000; its panel reads the factor relative to
    the middle offset and draws the line it adds on a linear axis."""
    x = np.linspace(-1, 1, 100)
    o = 1000 + np.linspace(0, 1, 100)
    X = pd.DataFrame({"x": x})
    model = sg.SuperGLM(family="gaussian", selection_penalty=0, features={"x": sg.Numeric()})
    model.fit(X, o + 2 + 0.5 * x + 0.01 * np.sin(np.arange(100)), offset=o)
    panel = model.plot_data(n_points=50)["terms"][-1]
    grid = np.linspace(o.min(), o.max(), 50)
    reference = 0.5 * (grid[0] + grid[-1])
    np.testing.assert_array_equal(panel["effect"]["log_relativity"], grid - reference)
    np.testing.assert_array_equal(panel["effect"]["relativity"], np.exp(grid - reference))
    assert panel["metadata"]["reference"] == reference
    locked = [ax for ax in model.plot().axes if ax.get_title()][-1]
    assert locked.get_yscale() == "linear"
    line = next(line for line in locked.lines if len(line.get_xdata()) == 200)
    np.testing.assert_array_equal(line.get_ydata(), np.linspace(o.min(), o.max(), 200))


@pytest.mark.pins_behaviour
def test_a_model_without_an_offset_keeps_its_plot_data_terms():
    """Pins that a model fitted without an offset gets no extra panel: the payload's
    terms are the model's features in order, each with the established keys."""
    X, y, _, _ = _book(n=600)
    model = sg.SuperGLM(
        family="poisson", features={"region": sg.Categorical(), "x": sg.Spline(k=5)}
    ).fit(X, y)
    payload = model.plot_data()
    assert set(payload) == {"kind", "terms"}
    assert [term["name"] for term in payload["terms"]] == ["region", "x"]
    for term in payload["terms"]:
        assert set(term) == {
            "name",
            "term_kind",
            "effect",
            "smooth_curve",
            "density",
            "knots",
            "bases",
            "metadata",
        }


@pytest.mark.pins_behaviour
def test_a_refit_offsets_clone_draws_its_held_terms_and_the_user_offset_alone(offset_model):
    """Pin that a held curve is plotted at the offset applied to its rows within floating-point rounding."""
    model, X, y, o, w = offset_model
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_levels("region", ["B"]).shift("region", 0.3)
    session.select_x("x", 2.0, 6.0).shift("x", -0.2)
    clone = session.refit_with_edited_offset(terms=["region", "x"], method="fit")
    assert clone._editor_offset["format"] == "superglm.editor.offset.v2"

    payload = clone.plot_data(n_points=30)
    terms = {term["name"]: term for term in payload["terms"]}
    assert [term["name"] for term in payload["terms"]][-3:] == ["region", "x", sg.OFFSET]

    held_x = terms["x"]["effect"]
    assert terms["x"]["term_kind"] == "held"
    assert terms["x"]["metadata"]["label"] == "held at the edit, not estimated"
    grid = held_x["x"].to_numpy()
    on_grid = session.edited_offset("x", X=pd.DataFrame({"x": grid}))
    np.testing.assert_allclose(held_x["log_relativity"].to_numpy(), on_grid, rtol=0, atol=1e-12)

    held_region = terms["region"]["effect"]
    levels = held_region["level"].tolist()
    by_level = session.edited_offset("region", X=pd.DataFrame({"region": levels}))
    np.testing.assert_array_equal(held_region["log_relativity"].to_numpy(), by_level)

    # The offset panel draws the caller's offset alone, not the held curves added to it.
    user = terms[sg.OFFSET]["effect"]
    np.testing.assert_array_equal(user["x"], np.linspace(o.min(), o.max(), 30))


def _held_region_clone(offset_model):
    model, *_ = offset_model
    first = EditorSession.from_model(model, terms=["region", "x"])
    first.select_levels("region", ["B"]).shift("region", 0.3)
    return first, first.refit_with_edited_offset(terms=["region"], method="fit")


@pytest.mark.pins_behaviour
def test_a_refit_offsets_clone_refitted_again_keeps_both_held_terms_and_the_user_offset(
    offset_model,
):
    """Pin holding ``region``, opening that clone, and then holding ``x``.

    The second clone's offset is the user's, ``region``'s curve and ``x``'s; it draws both
    held terms from the edits, in the order they were held, and its offset panel the user's
    offset alone.
    """
    _, X, _, o, _ = offset_model
    first, clone = _held_region_clone(offset_model)
    second = EditorSession.from_model(clone, terms=["x"])
    second.select_x("x", 2.0, 6.0).shift("x", -0.2)
    again = second.refit_with_edited_offset(terms=["x"], method="fit")
    held = first.edited_offset("region", X=X) + second.edited_offset("x", X=X)
    np.testing.assert_allclose(again._fit_offset, o + held, rtol=0, atol=8 * U * np.abs(o).max())
    assert again._editor_offset["terms"] == ["region", "x"]

    payload = again.plot_data(n_points=30)
    terms = {term["name"]: term for term in payload["terms"]}
    assert [term["name"] for term in payload["terms"]][-3:] == ["region", "x", sg.OFFSET]
    levels = terms["region"]["effect"]["level"].tolist()
    np.testing.assert_array_equal(
        terms["region"]["effect"]["log_relativity"].to_numpy(),
        first.edited_offset("region", X=pd.DataFrame({"region": levels})),
    )
    grid = terms["x"]["effect"]["x"].to_numpy()
    np.testing.assert_allclose(
        terms["x"]["effect"]["log_relativity"].to_numpy(),
        second.edited_offset("x", X=pd.DataFrame({"x": grid})),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        terms[sg.OFFSET]["effect"]["x"], np.linspace(o.min(), o.max(), 30)
    )


def test_a_refit_of_a_clone_saved_without_curves_names_every_held_term(offset_model):
    """A clone tagged before held curves were stored cannot draw them apart from the offset.

    Refitted again on its own offset, the new clone says that of both held terms.
    """
    from superglm.plotting.offset_panel import EDITOR_OFFSET_V1

    _, clone = _held_region_clone(offset_model)
    clone._editor_offset = {"format": EDITOR_OFFSET_V1, "terms": ["region"], "link_scale": True}
    second = EditorSession.from_model(clone, terms=["x"])
    second.select_x("x", 2.0, 6.0).shift("x", -0.2)
    again = second.refit_with_edited_offset(terms=["x"], method="fit")
    assert again._editor_offset["format"] == EDITOR_OFFSET_V1
    panels = {term["name"]: term for term in again.plot_data(n_points=30)["terms"]}
    assert "region" not in panels and "x" not in panels
    assert panels[sg.OFFSET]["metadata"]["note"].startswith(
        "This offset includes the held terms (region, x)"
    )


@pytest.mark.parametrize("scale", [1.0, 50.0], ids=["amounts", "amounts_past_exp_range"])
def test_an_identity_link_clone_draws_its_held_terms_as_the_amounts_they_add(scale):
    """Pin identity-link held panels to amounts by default and factors with ``scale="response"``.

    Held terms follow the figure's scale: additive amounts on a linear axis by default, and
    exponentiated factors on a log axis with ``scale="response"``; without this, locked panels
    mismatch the surrounding terms. At amounts past 700, ``plot_data`` keeps factors finite
    relative to the midpoint of the held range, matching the offset panel.
    """
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({"g": rng.choice(["a", "b", "c"], n), "x": rng.uniform(0.0, 1.0, n)})
    o = rng.uniform(0.0, 1.0, n)
    amounts = X["g"].map({"a": 0.0, "b": 11.0, "c": 20.0}).to_numpy() * scale
    y = o + amounts + 2.0 * X["x"].to_numpy() + rng.standard_normal(n)
    model = sg.SuperGLM(
        family="gaussian",
        selection_penalty=0,
        features={"g": sg.Categorical(), "x": sg.Numeric()},
    ).fit(X, y, offset=o)
    session = EditorSession.from_model(model, terms=["g"])
    clone = session.refit_with_edited_offset(terms=["g"], method="fit")
    by_level = session.edited_offset("g", X=pd.DataFrame({"g": ["a", "b", "c"]}))

    locked = next(ax for ax in clone.plot().axes if ax.get_title() == "g (locked)")
    assert locked.get_yscale() == "linear"
    (points,) = [line for line in locked.lines if len(line.get_xdata()) == 3]
    np.testing.assert_array_equal(points.get_ydata(), by_level)
    factors = next(ax for ax in clone.plot(scale="response").axes if ax.get_title() == "g (locked)")
    middle = 0.0 if scale == 1.0 else 0.5 * (by_level.min() + by_level.max())
    (points,) = [line for line in factors.lines if len(line.get_xdata()) == 3]
    np.testing.assert_array_equal(points.get_ydata(), np.exp(by_level - middle))
    assert factors.get_yscale() == "log"

    held = {term["name"]: term for term in clone.plot_data()["terms"]}["g"]
    effect = held["effect"]
    reference = held["metadata"]["reference"]
    assert np.max(np.abs(effect["log_relativity"])) <= 700.0
    np.testing.assert_array_equal(effect["relativity"], np.exp(effect["log_relativity"]))
    np.testing.assert_allclose(
        effect["log_relativity"] + reference,
        by_level,
        rtol=0,
        atol=8 * U * np.max(np.abs(by_level)),
    )

    pytest.importorskip("plotly")
    figure = clone.plot(engine="plotly")
    names = [trace.name for trace in figure.data]
    trace = figure.data[names.index("g: held at the edit, not estimated")]
    np.testing.assert_array_equal(trace.y, by_level)
    (menu,) = figure.layout.updatemenus
    relayouts = {button.label: button.args[1] for button in menu.buttons}
    assert all(relayout.get("yaxis.type", "linear") == "linear" for relayout in relayouts.values())
    assert {relayout["yaxis.title.text"] for relayout in relayouts.values()} == {"Added amount"}


def test_a_refit_offsets_clone_without_a_user_offset_draws_only_held_terms():
    X, y, _, _ = _book(n=800)
    model = sg.SuperGLM(
        family="poisson",
        selection_penalty=0,
        features={"region": sg.Categorical(), "x": sg.Spline(k=5)},
    ).fit(X, y)
    session = EditorSession.from_model(model, terms=["region"])
    session.select_levels("region", ["C"]).shift("region", 0.2)
    clone = session.refit_with_edited_offset(terms=["region"], method="fit")
    names = [term["name"] for term in clone.plot_data()["terms"]]
    assert names == ["x", "region"]


# --------------------------------------------------------------------------- #
# SuperLSS: one locked panel per parameter with an offset, last in its figure.
# --------------------------------------------------------------------------- #


def _lss_book(seed: int = 3, n: int = 1_500):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"g": rng.choice(["u", "v", "w"], n), "age": rng.uniform(18, 80, n)})
    X["o_mean"] = np.log(rng.uniform(0.05, 1.0, n))
    X["o_cv"] = rng.normal(0.0, 0.4, n)
    y = rng.gamma(2.0, np.exp(5.0 + 0.7 * X["o_mean"] + 0.01 * X["age"]) / 2.0)
    return X, y, rng.uniform(0.5, 1.5, n)


def _lss(*, offsets: bool):
    family = sg.GammaLS()
    return sg.SuperLSS(
        family,
        family.mean(sg.cat("g"), sg.s("age", k=5), offset="o_mean" if offsets else None),
        family.scale(sg.s("age", k=4), offset="o_cv" if offsets else None),
    )


@pytest.fixture(scope="module")
def lss_offset_model():
    X, y, w = _lss_book()
    return _lss(offsets=True).fit_reml(X, y, sample_weight=w), X, w


def _locked_line(ax, n_points):
    (line,) = [line for line in ax.lines if len(line.get_xdata()) == n_points]
    return np.asarray(line.get_xdata()), np.asarray(line.get_ydata())


def test_a_superlss_draws_each_offset_last_as_the_line_y_equals_x(lss_offset_model):
    model, X, _ = lss_offset_model
    figures = model.plot()
    for parameter, column, title in (("mean", "o_mean", "Mean"), ("scale", "o_cv", "CV")):
        titled = [ax for ax in figures[parameter].axes if ax.get_title()]
        locked = titled[-1]
        assert locked.get_title() == f"{title} · {column} (locked)"
        x, y = _locked_line(locked, 200)
        grid = np.linspace(X[column].min(), X[column].max(), 200)
        np.testing.assert_array_equal(x, grid)
        np.testing.assert_array_equal(y, grid)
        assert [text.get_text() for text in locked.texts] == ["fixed at 1, not estimated"]
        assert not locked.collections  # no interval
        assert locked.patches  # the weight strip


def test_superlss_plot_data_gives_the_locked_panel_with_its_weight_density(lss_offset_model):
    from superglm.plotting.common import _exposure_kde

    model, X, w = lss_offset_model
    payload = model.plot_data("term", parameter="mean", term=sg.OFFSET, n_points=50)
    json.dumps(payload)
    grid = np.linspace(X["o_mean"].min(), X["o_mean"].max(), 50)
    np.testing.assert_array_equal(payload["x"], grid)
    np.testing.assert_array_equal(payload["effect"], grid)
    np.testing.assert_array_equal(payload["multiplier"], np.exp(grid))
    np.testing.assert_array_equal(
        payload["density"], _exposure_kde(X["o_mean"].to_numpy(), w, grid)
    )
    assert (payload["locked"], payload["label"], payload["title"]) == (
        True,
        "fixed at 1, not estimated",
        "Mean · o_mean",
    )
    assert payload["se"] is payload["lower"] is payload["upper"] is None
    figure = model.plot("mean", terms=sg.OFFSET)
    assert [ax.get_title() for ax in figure.axes if ax.get_title()] == ["Mean · o_mean (locked)"]


@pytest.mark.pins_behaviour
def test_a_superlss_without_an_offset_keeps_its_plot_keys_and_figure():
    """Pins that a SuperLSS fitted without an offset draws what it drew before: a figure
    per parameter with terms, whose titled panels are exactly its terms in order, and
    term payloads with the established keys."""
    X, y, w = _lss_book(n=800)
    model = _lss(offsets=False).fit_reml(X, y, sample_weight=w)
    figures = model.plot()
    assert list(figures) == ["mean", "scale"]
    for parameter, terms in (("mean", ["g", "age"]), ("scale", ["age"])):
        expected = [
            f"{parameter}: {term} (edf {model.term_inference(parameter, term).edf:.2f})"
            for term in terms
        ]
        assert [ax.get_title() for ax in figures[parameter].axes if ax.get_title()] == expected
    assert set(model.plot_data("term", parameter="scale", term="age")) == {
        "schema_version",
        "parameter",
        "link",
        "term",
        "kind",
        "x",
        "levels",
        "special",
        "effect",
        "se",
        "lower",
        "upper",
        "lower_simultaneous",
        "upper_simultaneous",
        "critical_value",
        "multiplier",
        "edf",
        "lambdas",
        "covariance_kind",
        "alpha",
    }


# --------------------------------------------------------------------------- #
# The plotly explorer draws the same locked panels.
# --------------------------------------------------------------------------- #


def test_the_plotly_explorer_offers_the_offset_line_and_its_density(offset_model):
    pytest.importorskip("plotly")
    from superglm.plotting.offset_panel import locked_panels

    model, X, _, o, _ = offset_model
    figure = model.plot(engine="plotly", X=X)
    assert [button.label for button in figure.layout.updatemenus[1].buttons] == [
        "region",
        "x",
        sg.OFFSET,
    ]
    names = [trace.name for trace in figure.data]
    line = figure.data[names.index("(offset): fixed at 1, not estimated")]
    grid = np.linspace(o.min(), o.max(), 200)
    np.testing.assert_array_equal(line.x, grid)
    np.testing.assert_array_equal(line.y, np.exp(grid))
    link = figure.layout.updatemenus[0].buttons[1].args[0]["y"][names.index(line.name)]
    np.testing.assert_array_equal(link, grid)
    (panel,) = locked_panels(model)
    np.testing.assert_array_equal(figure.data[names.index("Weight density")].y, panel.density)


@pytest.mark.pins_behaviour
def test_the_plotly_explorer_without_x_opens_no_lower_panel(offset_model):
    """Pins master's one-panel explorer without ``X`` on a model with an offset: no ordinary term
    has a density there, so the locked panel must not open a lower panel either."""
    pytest.importorskip("plotly")
    model, *_ = offset_model
    figure = model.plot(engine="plotly")
    assert figure.layout.height == 520
    assert "yaxis2" not in figure.layout.to_plotly_json()
    assert {trace.yaxis for trace in figure.data} == {"y"}


def test_the_plotly_explorer_draws_a_locked_panel_on_a_log_axis(offset_model):
    """The offset's Relativity view is a straight line on a log axis, as in matplotlib;
    the Link view and every ordinary term stay on a linear axis. The term dropdown
    rewrites the Response button so it restores the active term's axis type."""
    pytest.importorskip("plotly")
    model, *_ = offset_model
    figure = model.plot(engine="plotly")
    toggle, dropdown = figure.layout.updatemenus
    relayouts = {button.label: button.args[1] for button in dropdown.buttons}
    assert relayouts[sg.OFFSET]["yaxis.type"] == "log"
    assert relayouts[sg.OFFSET]["yaxis.autorange"] is True
    assert relayouts[sg.OFFSET]["updatemenus[0].buttons[0].args[1]"]["yaxis.type"] == "log"
    for name in ("region", "x"):
        assert relayouts[name]["yaxis.type"] == "linear"
        assert relayouts[name]["updatemenus[0].buttons[0].args[1]"]["yaxis.type"] == "linear"
    assert toggle.buttons[1].args[1]["yaxis.type"] == "linear"
    assert figure.layout.yaxis.type == "linear"


def test_the_plotly_explorer_offers_a_refit_clones_held_terms(offset_model):
    pytest.importorskip("plotly")
    model, *_ = offset_model
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_levels("region", ["B"]).shift("region", 0.3)
    clone = session.refit_with_edited_offset(terms=["region"], method="fit")
    figure = clone.plot(engine="plotly")
    assert [button.label for button in figure.layout.updatemenus[1].buttons] == [
        "x",
        "region",
        sg.OFFSET,
    ]
    names = [trace.name for trace in figure.data]
    held = names.index("region: held at the edit, not estimated")
    levels = list(figure.data[held].x)
    by_level = session.edited_offset("region", X=pd.DataFrame({"region": levels}))
    link = figure.layout.updatemenus[0].buttons[1].args[0]["y"][held]
    np.testing.assert_array_equal(link, by_level)


def test_the_superlss_plotly_grid_draws_the_locked_panel(lss_offset_model):
    pytest.importorskip("plotly")
    model, X, _ = lss_offset_model
    figure = model.plot("scale", engine="plotly")
    assert [a.text for a in figure.layout.annotations] == ["scale:age", "CV · o_cv (locked)"]
    line = next(
        trace for trace in figure.data if trace.name == "CV · o_cv: fixed at 1, not estimated"
    )
    grid = np.linspace(X["o_cv"].min(), X["o_cv"].max(), 200)
    np.testing.assert_array_equal(line.x, grid)
    np.testing.assert_array_equal(line.y, grid)
