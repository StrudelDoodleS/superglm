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

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.editor import EditorSession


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


def test_a_refit_offsets_clone_draws_its_held_terms_and_the_user_offset_alone(offset_model):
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
    np.testing.assert_array_equal(held_x["log_relativity"].to_numpy(), on_grid)

    held_region = terms["region"]["effect"]
    levels = held_region["level"].tolist()
    by_level = session.edited_offset("region", X=pd.DataFrame({"region": levels}))
    np.testing.assert_array_equal(held_region["log_relativity"].to_numpy(), by_level)

    # The offset panel draws the caller's offset alone, not the held curves added to it.
    user = terms[sg.OFFSET]["effect"]
    np.testing.assert_array_equal(user["x"], np.linspace(o.min(), o.max(), 30))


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
