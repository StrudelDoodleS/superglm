import numpy as np
import pandas as pd
import pytest

from superglm import (
    GaussianLS,
    LambdaPolicy,
    OrderedCategorical,
    Spline,
    SuperGLM,
    SuperLSS,
    term,
)
from superglm.editor import EditorSession
from superglm.editor.cv import _declared_template
from superglm.editor.errors import EditorValueError
from superglm.editor.payloads import session_payload

pytestmark = pytest.mark.usefixtures("stub_editor_server", "compact_editor_sessions")


def _data():
    rng = np.random.default_rng(209)
    n = 150
    age = np.array(list("ABCDEF"))[np.arange(n) % 6]
    x = rng.uniform(size=n)
    data = pd.DataFrame({"age": age, "x": x})
    y = np.sin(5 * x) + 0.3 * (age == "A") + rng.normal(scale=0.7, size=n)
    return data, y


@pytest.mark.parametrize("distributional", [False, True])
def test_reml_smoothing_is_staged_and_can_go_back_to_auto(distributional):
    X, y = _data()
    spec = OrderedCategorical(order=list("ABCDEF"), basis=Spline(kind="cr", k=5))
    if distributional:
        family = GaussianLS()
        model = SuperLSS(family, family.location({"age": spec}), family.scale()).fit_reml(X, y)
        key = "location:age"
    else:
        model = SuperGLM(family="gaussian", features={"age": spec}).fit_reml(X, y)
        key = "age"
    session = EditorSession.from_model(model, train_data=(X, y))
    cell = session_payload(session)[key]["smoothing"][0]
    assert cell["mode"] == "auto"
    stage = {"component": cell["name"], "mode": "fixed", "value": 0.65}
    session.stage_structural("smoothing", key, stage)
    waiting = session_payload(session)[key]["smoothing"][0]
    assert waiting["value"] == cell["value"]
    assert waiting["pending"] == {"mode": "fixed", "value": 0.65}
    session.refit_pending()
    fixed = session_payload(session)[key]["smoothing"][0]
    assert fixed["value"] == 0.65 and fixed["mode"] == "fixed"
    session.stage_structural("smoothing", key, {"component": fixed["name"], "mode": "auto"})
    session.refit_pending()
    assert session_payload(session)[key]["smoothing"][0]["mode"] == "auto"


def test_fixed_glm_refit_keeps_other_strengths_when_an_edit_is_undone():
    X, y = _data()
    features = {
        "age": OrderedCategorical(order=list("ABCDEF"), basis=Spline(kind="cr", k=5)),
        "x": Spline(kind="cr", k=6),
    }
    model = SuperGLM(family="gaussian", features=features, spline_penalty=0.8).fit(X, y)
    session = EditorSession.from_model(model, train_data=(X, y))
    payload = session_payload(session)
    for name, value in [("age", 0.65), ("x", 2.0)]:
        component = payload[name]["smoothing"][0]["name"]
        with pytest.raises(EditorValueError, match="finite|nonnegative"):
            session.stage_structural(
                "smoothing", name, {"component": component, "mode": "fixed", "value": -1}
            )
        session.stage_structural(
            "smoothing", name, {"component": component, "mode": "fixed", "value": value}
        )
    session.undo()
    session.refit_pending()
    expected = SuperGLM(
        family="gaussian", features=features, spline_penalty={"age": 0.65, "x": 0.8}
    ).fit(X, y)
    np.testing.assert_allclose(
        session.model.predict(X), expected.predict(X), rtol=1e-10, atol=1e-10
    )


def test_fixed_lss_smoothing_edits_compose_on_one_term_and_undo_independently():
    X, y = _data()
    family = GaussianLS()

    def make(**kwargs):
        return Spline(kind="cr", k=6, select=True, **kwargs)

    model = SuperLSS(family, family.location({"x": make()}), family.scale())
    model.fit(X, y, lambdas={"location:x#wiggle": 0.3, "location:x#null": 0.2})
    session = EditorSession.from_model(model, train_data=(X, y))
    for component, value in (("wiggle", 0.65), ("null", 0.9)):
        session.stage_structural(
            "smoothing",
            "location:x",
            {"component": f"location:x#{component}", "mode": "fixed", "value": value},
        )
    session.undo()
    session.refit_pending()
    expected = SuperLSS(
        family,
        family.location({"x": make(lambda_policy={"wiggle": LambdaPolicy.fixed(0.65)})}),
        family.scale(),
    ).fit(X, y, lambdas={"location:x#null": 0.2})
    assert dict(session.model.lss.smoothing_parameters_) == dict(expected.smoothing_parameters_)
    np.testing.assert_allclose(
        session.model.lss.predict_parameters(X), expected.predict_parameters(X)
    )


@pytest.mark.parametrize("smoothing_first", [True, False])
@pytest.mark.parametrize(
    ("operation", "params"),
    [
        ("collapse", {"levels": ["B", "C"]}),
        ("knots", {"count": 2, "strategy": "uniform"}),
        ("basis", {"kind": "ps"}),
        ("shape", {"lo": "A", "hi": "C", "degree": 1}),
    ],
)
def test_a_fixed_strength_holds_beside_another_change_to_its_term(
    operation, params, smoothing_first
):
    X, y = _data()
    spec = OrderedCategorical(order=list("ABCDEF"), basis=Spline(kind="cr", k=5))
    model = SuperGLM(family="gaussian", features={"age": spec}).fit_reml(X, y)
    session = EditorSession.from_model(model, train_data=(X, y))
    component = session_payload(session)["age"]["smoothing"][0]["name"]
    changes = [
        ("smoothing", {"component": component, "mode": "fixed", "value": 0.65}),
        (operation, params),
    ]
    for name, given in changes if smoothing_first else reversed(changes):
        session.stage_structural(name, "age", given)
    session.refit_pending()
    (cell,) = session_payload(session)["age"]["smoothing"]
    assert (cell["value"], cell["mode"]) == (0.65, "fixed")


def test_an_edited_strength_stays_in_its_predictor_and_undo_returns_to_the_old_comparison():
    X, y = _data()
    family = GaussianLS()
    age = term("age", OrderedCategorical(order=list("ABCDEF"), basis=Spline(kind="cr", k=5)))
    model = SuperLSS(family, family.location(age), family.scale(age))
    model.fit_reml(X, y, compare_free_levels=True)
    session = EditorSession.from_model(model, train_data=(X, y))
    widget = session.widget()
    try:
        first = widget._free_level_comparison("location:age")
        assert first["prefitted"] and first["joint"]
        params = {"component": "scale:age#wiggle", "mode": "fixed", "value": 9.0}
        session.stage_structural("smoothing", "scale:age", params)
        assert widget._free_level_comparison("location:age")["fit_token"] == first["fit_token"]
        session.refit_pending()
        payload = session_payload(session)
        assert payload["scale:age"]["smoothing"][0]["value"] == 9.0
        assert payload["location:age"]["smoothing"][0]["mode"] == "auto"
        refitted = widget._free_level_comparison("location:age")
        assert refitted["fit_token"] != first["fit_token"]
        assert not refitted["prefitted"] and not refitted["joint"]
        session.undo()
        back = widget._free_level_comparison("location:age")
        assert back["fit_token"] != refitted["fit_token"] and back["y"] == first["y"]
        assert [step.term for step in session.pending] == ["scale:age"]
        session.redo()
        again = widget._free_level_comparison("location:age")
        assert again["y"] == refitted["y"] and not session.pending
    finally:
        widget.close()


def test_a_strength_set_on_a_holdout_smoothed_fit_reaches_run_cv_and_final_fit():
    X, y = _data()
    spline = Spline(kind="cr", k=6, lambda_policy=LambdaPolicy.estimate())
    age = OrderedCategorical(order=list("ABCDEF"), basis=Spline(kind="cr", k=5))
    model = SuperGLM(family="gaussian", features={"x": spline, "age": age})
    model.fit_ncv(X, y, groups=np.arange(len(y)) % 6)
    session = EditorSession.from_model(model, train_data=(X, y))
    before = session_payload(session)
    assert not before["x"]["smoothing"][0]["allow_auto"]
    params = {"component": before["x"]["smoothing"][0]["name"], "mode": "fixed", "value": 400.0}
    session.stage_structural("smoothing", "x", params)
    session.refit_pending()
    after = session_payload(session)
    assert after["x"]["smoothing"][0]["value"] == 400.0
    assert after["age"]["smoothing"][0]["value"] == before["age"]["smoothing"][0]["value"]
    template = _declared_template(session, False).fit(X, y)
    np.testing.assert_allclose(template.predict(X), session.model.predict(X), rtol=1e-10)


def _shrinking_session(fit):
    """A session on a term with both penalties, the term's key and each strength by component."""
    X, y = _data()
    spline = Spline(kind="cr", k=6, select=True)
    if fit == "lss":
        family = GaussianLS()
        model = SuperLSS(family, family.location({"x": spline}), family.scale()).fit_reml(X, y)
        key = "location:x"
    else:
        model = SuperGLM(family="gaussian", features={"x": spline}, spline_penalty=0.8)
        getattr(model, fit)(X, y)
        key = "x"
    return EditorSession.from_model(model, train_data=(X, y)), key


def _strengths(session, key):
    return {cell["component"]: cell for cell in session_payload(session)[key]["smoothing"]}


def _hold(session, key, component, value):
    name = _strengths(session, key)[component]["name"]
    session.stage_structural("smoothing", key, {"component": name, "mode": "fixed", "value": value})


@pytest.mark.parametrize("order", ["strength first", "shrink off first", "a refit between"])
def test_a_strength_a_plain_fit_holds_survives_turning_shrink_off(order):
    session, key = _shrinking_session("fit")
    if order == "shrink off first":
        session.stage_structural("basis", key, {"select": False})
    _hold(session, key, "wiggle", 0.65)
    if order == "a refit between":
        session.refit_pending()
    if order != "shrink off first":
        session.stage_structural("basis", key, {"select": False})
    session.refit_pending()
    held = {name: cell["value"] for name, cell in _strengths(session, key).items()}
    assert held == {"wiggle": 0.65}
    X, y = _data()
    template = _declared_template(session, False).fit(X, y)
    np.testing.assert_allclose(template.predict(X), session.model.predict(X), rtol=1e-10)


@pytest.mark.parametrize("fit", ["fit", "fit_reml", "lss"])
def test_a_shrinkage_strength_set_here_goes_when_shrink_is_turned_off(fit):
    session, key = _shrinking_session(fit)
    _hold(session, key, "null", 0.65)
    session.refit_pending()
    assert _strengths(session, key)["null"]["value"] == 0.65
    assert session_payload(session)[key]["knots"]["select_available"] is True
    # The spline is rebuilt as another kind first, and is still known to have it from the panel.
    session.stage_structural("basis", key, {"kind": "bs"})
    session.stage_structural("basis", key, {"select": False})
    session.refit_pending()
    assert list(_strengths(session, key)) == ["wiggle"]
    session.undo()
    assert _strengths(session, key)["null"]["value"] == 0.65


@pytest.mark.parametrize("fit", ["fit", "fit_reml", "lss"])
def test_a_shrinkage_strength_is_refused_while_shrink_off_waits(fit):
    session, key = _shrinking_session(fit)
    session.stage_structural("basis", key, {"select": False})
    with pytest.raises(EditorValueError, match="Shrink off waits"):
        _hold(session, key, "null", 0.65)
    assert [step.operation for step in session.pending] == ["basis"]


def test_a_strength_leaves_the_reference_for_the_final_fit_to_choose():
    rng = np.random.default_rng(31)
    band = np.repeat(list("ABCD"), [30, 60, 90, 40])
    X, y = pd.DataFrame({"band": band}), rng.normal(size=len(band))
    spec = OrderedCategorical(order=list("ABCD"), basis=Spline(k=4), base="most_exposed")
    model = SuperGLM(family="gaussian", features={"band": spec}).fit_reml(X, y)
    session = EditorSession.from_model(model, train_data=(X, y))
    _hold(session, "band", "wiggle", 0.65)
    session.refit_pending()
    assert session.model.reconstruct_feature("band")["base_level"] == "C"
    # On the final fit's rows B is the most exposed level, not C.
    kept = np.r_[0:90, 90:120, 180:220]
    final = _declared_template(session, False).fit_reml(X.iloc[kept], y[kept])
    assert final.reconstruct_feature("band")["base_level"] == "B"


@pytest.mark.parametrize("shrink_off_first", [True, False])
def test_one_strength_set_here_splits_a_policy_declared_for_the_whole_term(shrink_off_first):
    X, y = _data()
    spline = Spline(kind="cr", k=6, select=True, lambda_policy=LambdaPolicy.fixed(2.0))
    model = SuperGLM(family="gaussian", features={"x": spline}).fit_reml(X, y)
    session = EditorSession.from_model(model, train_data=(X, y))
    if shrink_off_first:
        session.stage_structural("basis", "x", {"select": False})
    _hold(session, "x", "wiggle", 0.65)
    if not shrink_off_first:
        session.refit_pending()
        held = {name: cell["value"] for name, cell in _strengths(session, "x").items()}
        assert held == {"null": 2.0, "wiggle": 0.65}
        session.stage_structural("basis", "x", {"select": False})
    session.refit_pending()
    held = {name: cell["value"] for name, cell in _strengths(session, "x").items()}
    assert held == {"wiggle": 0.65}
