"""The editor's free-level comparison on a SuperLSS, and on fits made with compare_free_levels."""

from contextlib import nullcontext

import numpy as np
import pytest

from superglm import (
    Categorical,
    GaussianLS,
    NegativeBinomialLS,
    OrderedCategorical,
    Spline,
    SuperGLM,
    SuperLSS,
    term,
)
from superglm.diagnostics.separation import SeparationWarning
from superglm.editor import EditorSession
from tests.test_fit_free_levels import _ordered, _rows

pytestmark = pytest.mark.usefixtures("stub_editor_server")


@pytest.mark.parametrize(
    ("declared", "column", "specials"),
    [(int, float, None), (str, int, None), (float, int, None), (int, float, [6])],
)
def test_fitted_free_levels_are_named_as_the_ordered_term_names_them(declared, column, specials):
    X, y, _ = _rows()
    X = X.astype({"age band": column})
    band = OrderedCategorical(
        order=[declared(level) for level in range(1, 7)], basis=Spline(k=4), specials=specials
    )
    model = SuperGLM(family="gaussian", features={"age band": band})
    model.fit(X, y, compare_free_levels=True)
    widget = EditorSession.from_model(model, train_data=(X, y)).widget()
    try:
        overlay = widget._free_level_comparison("age band")
        assert not overlay["gaps"]
        assert overlay["levels"] == [str(declared(level)) for level in range(1, 7 - bool(specials))]
    finally:
        widget.close()


@pytest.mark.parametrize("prefitted", [True, False])
def test_lss_editor_draws_the_selected_predictors_free_levels(prefitted):
    X, y, weights = _rows()
    age = _ordered("age band")
    family = GaussianLS()
    lss = SuperLSS(family, family.location(age), family.scale(age))
    lss.fit(
        X,
        y,
        weights,
        lambdas={"location:age band#wiggle": 1.0, "scale:age band#wiggle": 1.0},
        compare_free_levels=(lss.family.location, age) if prefitted else False,
    )
    session = EditorSession.from_model(lss, train_data=(X, y, weights))
    widget = session.widget()
    try:
        overlay = widget._free_level_comparison("location:age band")
        reference = SuperLSS(
            family, family.location({"age band": Categorical()}), family.scale(age)
        )
        reference.fit(X, y, weights, lambdas={"scale:age band#wiggle": 1.0})
        effects = reference.term_inference("location", "age band")
        expected = dict(zip(map(float, effects.levels), effects.effect, strict=True))
        source_base = session.model._specs["location:age band"]._base_level
        np.testing.assert_allclose(
            overlay["y"],
            [expected[float(level)] - expected[float(source_base)] for level in overlay["levels"]],
            atol=1e-8,
        )
        assert overlay["gaps"] == ["7"]
        assert overlay["prefitted"] is prefitted
        assert session.model.lss is lss
    finally:
        widget.close()


@pytest.mark.parametrize("source", ["array", "column"])
def test_lss_editor_fits_free_levels_with_the_models_weights_and_offsets(source):
    X, y, weights = _rows()
    offset = np.linspace(-0.6, 0.6, len(y))
    X = X.assign(shift=offset)
    declared = offset if source == "array" else "shift"
    family = GaussianLS()
    age = _ordered("age band")
    lss = SuperLSS(
        family, family.location(age, offset=declared), family.scale(age), weight_semantics="case"
    ).fit_reml(X, y + offset, weights)
    given = {"location": offset} if source == "array" else None
    widget = EditorSession.from_model(lss, train_data=(X, y + offset, weights, given)).widget()
    try:
        overlay = widget._free_level_comparison("location:age band")
    finally:
        widget.close()
    expected = SuperLSS(
        family,
        family.location(term("age band", Categorical()), offset=declared),
        family.scale(age),
        weight_semantics="case",
    ).fit_reml(X, y + offset, weights)
    effect = expected.term_inference("location", "age band")
    free = {str(int(float(level))): value for level, value in zip(effect.levels, effect.effect)}
    shown = dict(zip(overlay["levels"], overlay["y"], strict=True))
    np.testing.assert_allclose(
        [shown[level] - shown["1"] for level in shown],
        [free[level] - free["1"] for level in shown],
        atol=1e-6,
    )


@pytest.mark.parametrize("distributional", [False, True])
def test_editor_groups_numeric_levels_on_the_categorical_alternate(distributional):
    X, y, weights = _rows()
    age = _ordered("age band")
    if distributional:
        family = GaussianLS()
        primary = SuperLSS(family, family.location(age), family.scale())
        primary.fit(
            X, y, weights, lambdas={"location:age band#wiggle": 1.0}, compare_free_levels=True
        )
        key = "location:age band"
    else:
        primary = SuperGLM(family="gaussian", terms=[age])
        primary.fit(X, y, weights, compare_free_levels=True)
        key = "age band"

    before = primary.predict(X)
    session = EditorSession.from_model(primary.free_levels_model_, train_data=(X, y, weights))
    session.stage_structural("collapse", key, {"levels": ["2", "4"], "group_label": "pooled"})
    session.refit_pending()
    grouped = session.model.lss if distributional else session.model

    pooled = X["age band"].isin([2.0, 4.0]).to_numpy()
    np.testing.assert_allclose(
        grouped.predict(X)[pooled], np.average(y[pooled], weights=weights[pooled])
    )
    np.testing.assert_array_equal(primary.predict(X), before)


def test_glm_editor_reuses_free_levels_and_recognizes_an_in_place_refit():
    X, y, weights = _rows()
    glm = SuperGLM(family="gaussian", terms=[_ordered("age band")])
    glm.fit(X, y, weights, compare_free_levels=True)
    session = EditorSession.from_model(glm)
    widget = session.widget()
    try:
        first = widget._free_level_comparison("age band")
        assert first["prefitted"]
        glm.fit(X, 2 * y, weights, compare_free_levels=True)
        second = widget._free_level_comparison("age band")
        assert second["fit_token"] != first["fit_token"]
        np.testing.assert_allclose(second["y"], 2 * np.array(first["y"]))
    finally:
        widget.close()


def test_editor_free_levels_follow_the_noise_that_clusters_share():
    """Free-level intervals reflect cluster noise and display a cluster notice.

    Uses 40 weekly clusters (one age band per week) with a cluster shock matching row noise.
    """
    X, _, _ = _rows()
    X["week"] = np.repeat(np.arange(40), 6)
    X["age band"] = X["week"] % 6 + 1.0
    rng = np.random.default_rng(9)
    y = rng.standard_normal(40)[X["week"]] + rng.standard_normal(len(X))
    width = {}
    for cluster in (None, "week"):
        model = SuperGLM(family="gaussian", terms=[_ordered("age band")], cluster=cluster)
        model.fit(X, y)
        widget = EditorSession.from_model(model, train_data=(X, y)).widget()
        try:
            overlay = widget._free_level_comparison("age band")
        finally:
            widget.close()
        width[cluster] = np.mean(np.subtract(overlay["upper"], overlay["lower"])[1:])
        assert ("cluster=" in (overlay["notice"] or "")) == (cluster is not None)
    # A week mean has variance 1 + 1/6, whereas independent rows would give 2/6.
    assert width["week"] / width[None] == pytest.approx(np.sqrt((1 + 1 / 6) / (2 / 6)), rel=0.2)


@pytest.mark.parametrize(
    ("policy", "in_code"), [("warn", True), ("warn", False), ("ignore", True), ("error", False)]
)
@pytest.mark.parametrize("distributional", [False, True])
def test_editor_free_levels_leaves_a_gap_at_a_separated_level(distributional, policy, in_code):
    X, _, weights = _rows()
    weights = np.rint(weights * 5)
    age = _ordered("age band")
    rng = np.random.default_rng(542)
    counts = rng.negative_binomial(3, 0.55, size=len(X))
    counts[X["age band"] == 2] = 0
    if distributional:
        family = NegativeBinomialLS()
        model = SuperLSS(
            family,
            family.mean(age),
            family.theta(),
            weight_semantics="frequency",
            separation=policy,
        )
        name = "mean:age band"
        options = {"lambdas": {f"{name}#wiggle": 0.5}}
    else:
        model = SuperGLM(family="poisson", terms=[age], separation=policy)
        name = "age band"
        options = {}
    warned = pytest.warns(SeparationWarning) if policy == "warn" and in_code else nullcontext()
    with warned:
        model.fit(X, counts, weights, compare_free_levels=in_code, **options)
    widget = EditorSession.from_model(model, train_data=(X, counts, weights)).widget()
    try:
        overlay = widget._free_level_comparison(name)
        assert "2" in overlay["gaps"] and "2" not in overlay["levels"]
        assert "1" in overlay["levels"]
        assert overlay["notice"]
    finally:
        widget.close()
