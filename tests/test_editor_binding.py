"""Binding locations use the fitted face, never a visually flat curve."""

import copy
import dataclasses

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.editor import EditorSession
from superglm.editor.payloads import session_payload
from tests._lss_editor_fixtures import FitCase, open_case


def _session(lss=False, cap=False):
    x = np.linspace(0, 10, 300)
    X = pd.DataFrame({"x": x})
    rng = np.random.default_rng(42)
    y = np.exp((0.3 if cap else -0.3) * x + rng.normal(0, 0.1, len(x)))
    rule = sg.Constraint.fit.increasing
    if cap:
        rule = rule & sg.Constraint.fit.cap(0.9, 1 / 0.9)
    term = sg.s("x", k=6, constraint=rule)
    if lss:
        family = sg.GammaLS()
        fitted = sg.SuperLSS(family, family.mean(term), family.scale()).fit_reml(X, y)
        return open_case(FitCase(fitted, X, y, None, None)), "mean:x"
    fitted = sg.SuperGLM(family="gamma", terms=[term]).fit(X, y)
    return EditorSession.from_model(fitted), "x"


@pytest.mark.parametrize("lss", [False, True])
def test_binding_checkpoints_name_the_rule_and_the_boundary(lss):
    session, key = _session(lss)
    binding = session_payload(session)[key]["marks"]["rules"][0]["binding"]
    assert binding["available"]
    assert len(binding["points"]) >= 3
    assert all(point["boundary"] == "slope" for point in binding["points"])
    assert {point["x"] for point in binding["points"]} >= {0.0, 10.0}
    assert "an unmarked place may bind too" in binding["note"]


@pytest.mark.parametrize("lss", [False, True])
def test_cap_checkpoints_are_on_the_cap_and_not_attributed_to_increasing(lss):
    session, key = _session(lss, cap=True)
    up, cap = session_payload(session)[key]["marks"]["rules"]
    assert cap["binding"]["available"]
    points = cap["binding"]["points"]
    assert {point["boundary"] for point in points} == {"floor", "ceiling"}
    assert {point["x"] for point in points} >= {0.0, 10.0}
    assert all(point["boundary"] == "slope" for point in up["binding"]["points"])
    payload = session_payload(session)[key]
    for point in points:
        if point["x"] in (0.0, 10.0):
            value = np.interp(point["x"], payload["x"], payload["y"])
            assert value == pytest.approx(0.9 if point["boundary"] == "floor" else 1 / 0.9)


def test_binding_evidence_is_withheld_after_an_edit_or_pending_change():
    session, key = _session()
    session.select_x(key, 0, 10).shift(key, 0.1)
    marks = session_payload(session)[key]["marks"]
    assert marks["held"] is None and "binding" not in marks["rules"][0]
    session.undo()
    assert session_payload(session)[key]["marks"]["rules"][0]["binding"]["available"]
    session.stage_structural("rules", key, {"rules": [{"kind": "decreasing"}], "points": []})
    term = session_payload(session)[key]
    assert "binding" not in term["marks"]["rules"][0]
    assert "binding" not in term["pending"]["marks"]["rules"][0]


@pytest.mark.parametrize("lss", [False, True])
def test_reopening_a_hand_edited_model_does_not_restore_the_old_binding_face(lss):
    session, key = _session(lss)
    session.select_x(key, 0, 10).shift(key, 0.1)
    train = session._evaluation_data.get("train")
    reopened = EditorSession.from_model(
        session.to_model(),
        train_data=None if train is None else (train.X, train.y, train.sample_weight, train.offset),
    )
    marks = session_payload(reopened)[key]["marks"]
    assert marks["held"] is None
    assert not marks["rules"][0]["binding"]["available"]


def test_a_flat_fit_without_retained_active_rows_has_no_binding_locations():
    session, key = _session()
    model = copy.deepcopy(session.model)
    result = model._solver_pirls_result()
    model._solver_result = dataclasses.replace(
        result, rank_info=dataclasses.replace(result.rank_info, face_rows=None)
    )
    marks = session_payload(EditorSession.from_model(model))[key]["marks"]
    assert not marks["rules"][0]["binding"]["available"]


def test_partial_binding_marks_the_held_stretch_without_painting_the_free_stretch():
    x = np.linspace(0, 10, 300)
    X = pd.DataFrame({"x": x})
    fitted = sg.SuperGLM(
        family="gamma", terms=[sg.s("x", k=8, constraint=sg.Constraint.fit.increasing)]
    ).fit(X, np.exp(0.1 * (x - 5) ** 2))
    points = session_payload(EditorSession.from_model(fitted))["x"]["marks"]["rules"][0]["binding"][
        "points"
    ]
    assert points and min(point["x"] for point in points) == 0
    assert max(point["x"] for point in points) < 10
    binding = session_payload(EditorSession.from_model(fitted))["x"]["marks"]["rules"][0]["binding"]
    (span,) = binding["spans"]
    assert span["lo"] == 0 < span["hi"] < 10
    rates = fitted.predict(pd.DataFrame({"x": np.linspace(span["lo"], span["hi"], 101)}))
    np.testing.assert_allclose(rates, rates[0], rtol=1e-8)
    assert fitted.predict(pd.DataFrame({"x": [10.0]}))[0] > rates[-1] + 0.1


@pytest.mark.parametrize(
    ("rule", "signal", "boundary"),
    [
        (sg.Constraint.fit.max_step(0.02, per=1), lambda x: 0.4 * x, "up"),
        (sg.Constraint.fit.max_step(0.02, per=1), lambda x: -0.4 * x, "down"),
        (sg.Constraint.fit.convex, lambda x: -0.05 * (x - 5) ** 2, "curvature"),
        (sg.Constraint.fit.concave, lambda x: 0.05 * (x - 5) ** 2, "curvature"),
    ],
)
def test_whole_binding_spans_match_the_fitted_change(rule, signal, boundary):
    x = np.linspace(0, 10, 300)
    model = sg.SuperGLM(family="gamma", terms=[sg.s("x", k=8, constraint=rule)]).fit(
        pd.DataFrame({"x": x}), np.exp(signal(x))
    )
    binding = session_payload(EditorSession.from_model(model))["x"]["marks"]["rules"][0]["binding"]
    assert binding["available"]
    assert binding["spans"] == [{"lo": 0.0, "hi": 10.0, "boundary": boundary}]
    grid = pd.DataFrame({"x": np.arange(11, dtype=float)})
    slopes = np.diff(np.log(model.predict(grid)))
    if boundary == "curvature":
        np.testing.assert_allclose(np.diff(slopes), 0.0, atol=1e-8)
    else:
        np.testing.assert_allclose(np.exp(slopes), 1.02 if boundary == "up" else 0.98, atol=1e-8)


def test_a_strictly_increasing_fit_does_not_get_a_binding_span():
    x = np.linspace(0, 10, 300)
    model = sg.SuperGLM(
        family="gamma", terms=[sg.s("x", k=8, constraint=sg.Constraint.fit.increasing)]
    ).fit(pd.DataFrame({"x": x}), np.exp(0.3 * x))
    binding = session_payload(EditorSession.from_model(model))["x"]["marks"]["rules"][0]["binding"]
    assert binding["points"] == [] and binding["spans"] == []


@pytest.mark.parametrize("kind", ["increasing", "convex"])
def test_a_curve_at_a_bound_that_no_rule_holds_is_not_marked(kind):
    """A response of 1 throughout needs no curve, and the zero curve meets both rules' bounds."""
    X = pd.DataFrame({"x": np.linspace(0, 10, 300)})
    term = sg.s("x", k=8, constraint=getattr(sg.Constraint.fit, kind))
    model = sg.SuperGLM(family="gamma", terms=[term]).fit(X, np.ones(300))
    np.testing.assert_array_equal(model.predict(X), 1.0)
    binding = session_payload(EditorSession.from_model(model))["x"]["marks"]["rules"][0]["binding"]
    assert binding["available"] and binding["points"] == binding["spans"] == []


def test_a_line_the_smoothing_leaves_is_marked_by_its_cap_and_not_by_its_curvature_rule():
    """The smoothing holds the curve straight, and the cap's floor and ceiling hold its two ends."""
    x = np.linspace(0, 10, 400)
    X, y = pd.DataFrame({"x": x}), np.exp(0.1 * x) * np.tile([0.7, 1.3, 1.3, 0.7], 100)
    family, rules = sg.GammaLS(), sg.Constraint.fit.convex & sg.Constraint.fit.cap(0.8, 1.25)
    term = sg.s("x", k=8, constraint=rules)
    fitted = sg.SuperLSS(family, family.mean(term), family.scale()).fit_reml(X, y)
    payload = session_payload(open_case(FitCase(fitted, X, y, None, None)))["mean:x"]
    convex, cap = (mark["binding"] for mark in payload["marks"]["rules"])
    assert convex["available"] and convex["points"] == convex["spans"] == []
    ends = [{"x": 0.0, "boundary": "floor"}, {"x": 10.0, "boundary": "ceiling"}]
    assert cap["points"] == ends and cap["spans"] == []


def test_fixed_flat_basis_stretches_are_not_misattributed_to_an_active_inequality():
    x = np.linspace(0, 10, 300)
    X = pd.DataFrame({"x": x})
    rules = sg.Constraint.fit.increasing & sg.Constraint.fit.flat.below(3)
    fitted = sg.SuperGLM(family="gamma", terms=[sg.s("x", k=8, constraint=rules)]).fit(
        X, np.exp(-0.3 * x)
    )
    binding = session_payload(EditorSession.from_model(fitted))["x"]["marks"]["rules"][0]["binding"]
    assert not binding["available"]
    assert not binding["points"]


def test_inverse_theta_cap_names_the_boundary_on_the_displayed_overdispersion():
    x = np.linspace(0, 10, 1000)
    X = pd.DataFrame({"x": x})
    theta = np.exp(0.3 * x)
    y = np.random.default_rng(42).negative_binomial(theta, theta / (theta + 10))
    family = sg.NegativeBinomialLS()
    term = sg.s(
        "x", k=6, constraint=sg.Constraint.fit.increasing & sg.Constraint.fit.cap(0.9, 1 / 0.9)
    )
    fitted = sg.SuperLSS(family, family.mean(), family.theta(term)).fit_reml(X, y)
    session = open_case(FitCase(fitted, X, y, None, None))
    payload = session_payload(session)["theta:x"]
    points = payload["marks"]["rules"][1]["binding"]["points"]
    assert points
    for point in points:
        if point["x"] in (0.0, 10.0):
            value = np.interp(point["x"], payload["x"], payload["y"])
            assert value == pytest.approx(0.9 if point["boundary"] == "floor" else 1 / 0.9)


def test_an_anchor_is_a_point_with_its_displayed_target_not_a_full_range_rule():
    x = np.linspace(0, 10, 100)
    X = pd.DataFrame({"x": x})
    term = sg.s("x", k=6, constraint=sg.Constraint.fit.anchor(at=4, value=1.1))
    fitted = sg.SuperGLM(family="gamma", terms=[term]).fit(X, np.exp(0.2 * x))
    mark = session_payload(EditorSession.from_model(fitted))["x"]["marks"]["rules"][0]
    assert (mark["at"], mark["value"]) == (4.0, 1.1)
