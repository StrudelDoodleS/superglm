"""Point anchors survive editor staging and name the training-centred relativity."""

import json
import pickle

import numpy as np
import pytest
from sklearn.model_selection import KFold

import superglm as sg
from superglm.editor import EditorSession
from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit
from superglm.editor.errors import EditorValueError
from superglm.editor.payloads import pending_payload, session_payload
from superglm.features.constraint import rules_of
from superglm.structure import read_structure
from tests._lss_editor_fixtures import open_case
from tests.test_editor_cv import _Context
from tests.test_editor_rules import SMALL, _change, _fit, _lss, _model, _open, _rows

pytestmark = pytest.mark.usefixtures("compact_editor_sessions")


def test_anchor_palette_and_staging_keep_the_exact_point_and_export_python():
    session = _open(n=SMALL)
    tools = session_payload(session)["x"]["rule_tools"]
    assert "anchor" in tools["kinds"]
    assert "anchor" not in tools["refused"]
    anchor = {"kind": "anchor", "at": 8.1234, "value": 1.1}
    session.stage_structural("rules", "x", _change({"kind": "increasing"}, anchor))
    waiting = session_payload(session)["x"]["pending"]["marks"]["declared"]["rules"]
    assert waiting[-1] == {**anchor, "lo": None, "hi": None}
    (pending,) = json.loads(json.dumps(pending_payload(session)))
    exec(pending["params"]["python"], namespace := {"sg": sg})
    rule = tuple(rules_of(namespace["x"].spec))[-1]
    assert (rule.kind, rule.at, rule.value) == ("anchor", 8.1234, 1.1)
    session.refit_pending()
    tools = session_payload(session)["x"]["rule_tools"]
    assert all(tools["refused"][kind] for kind in ("jump", "kink", "reach"))


def _multiplier(model, at, parameter=None, rows=None):
    """The curve at ``at`` over its geometric mean on the training rows, from predictions alone."""
    X = _rows(SMALL)[0] if rows is None else rows
    alike = X.assign(**{c: X[c].iloc[0] for c in X if c != "x"})
    read = (alike, alike.iloc[:1].assign(x=float(at)))
    if parameter is None:
        eta, there = (np.log(model.predict(each)) for each in read)
    else:
        eta, there = (model.predict_link(each)[parameter].to_numpy() for each in read)
    return float(np.exp(there[0] - eta.mean()))


def test_a_refitted_anchor_holds_through_every_later_change_undo_and_copy():
    """The value is read off the predictions of each model the editor puts in force."""
    session = _open(n=SMALL)
    anchor = {"kind": "anchor", "at": 8.0, "value": 1.3}
    session.stage_structural("rules", "x", _change(anchor))
    session.refit_pending()
    anchored = session.model
    assert _multiplier(anchored, 8) == pytest.approx(1.3, rel=1e-8)
    free = _multiplier(session.reference_model, 8)
    assert abs(free - 1.3) > 0.01

    turn = {"find": [2.0, 8.0], "name": "new"}
    falls, rises = {"kind": "decreasing", "hi": turn}, {"kind": "increasing", "lo": turn}
    for operation, term, change in (
        ("knots", "x", {"count": 9, "strategy": "uniform"}),
        ("basis", "x", {"kind": "bs"}),
        ("collapse", "area", {"levels": ["P", "Q"]}),
        ("rules", "x", _change(anchor, falls, rises)),
    ):
        session.stage_structural(operation, term, change)
        session.refit_pending()
        assert session.model is not anchored
        assert _multiplier(session.model, 8) == pytest.approx(1.3, rel=1e-8), operation
    declared = session_payload(session)["x"]["marks"]["declared"]["rules"]
    assert declared[0] == {**anchor, "lo": None, "hi": None}

    # A SuperGLM hand edit may leave the point. It is still declared, and a refit holds it again.
    session.select_x("x", 7.5, 8.5).shift("x", 0.2)
    mark = session_payload(session)["x"]["marks"]["rules"][0]
    assert (mark["at"], mark["value"]) == (8.0, 1.3)
    session.undo()

    reopened = EditorSession.from_model(pickle.loads(pickle.dumps(session.model)))
    assert reopened.export_structure() == session.export_structure()
    built = read_structure(json.loads(session.export_structure())).apply(_model())
    assert _multiplier(built.fit(*_rows(SMALL)), 8) == pytest.approx(1.3, rel=1e-8)
    while session.model is not session.reference_model:
        session.undo()
    assert _multiplier(session.model, 8) == pytest.approx(free, rel=1e-12)
    session.redo()
    assert session.model is anchored


def test_a_superlss_hand_edit_and_a_refit_keep_the_anchored_mean():
    """A SuperLSS keeps a hand edit inside its rules, the anchor's among them."""
    X, _ = _rows(450)
    session = open_case(_lss(450), with_se=False)
    session.stage_structural(
        "rules", "mean:x", _change({"kind": "anchor", "at": 8.0, "value": 1.3})
    )
    session.refit_pending()
    fitted = session.model.lss
    assert _multiplier(fitted, 8, "mean", X) == pytest.approx(1.3, rel=1e-8)
    session.select_x("mean:x", 6, 9).shift("mean:x", 0.2)
    assert session.edited_terms() == ["mean:x"]
    edited = session.to_model()
    moved = edited.predict_link(X)["mean"] - fitted.predict_link(X)["mean"]
    assert np.max(np.abs(moved)) > 0.01  # the edit moved the curve, and not at its point
    assert _multiplier(edited, 8, "mean", X) == pytest.approx(1.3, rel=1e-8)


@pytest.mark.parametrize(
    ("anchors", "said"),
    [
        ([{"at": 40, "value": 1.1}], "outside the training range"),
        ([{"at": 8, "value": 0}], "a value above 0"),
        ([{"at": None, "value": 1.1}], "finite numeric at"),
        ([{"at": 2, "value": 1.4}, {"at": 8, "value": 0.7}], "nothing meets"),
    ],
)
def test_an_anchor_no_fit_can_hold_is_refused_as_it_is_staged_and_waits_for_nothing(anchors, said):
    for session, term in ((_open(n=SMALL), "x"), (open_case(_lss(450), with_se=False), "mean:x")):
        change = _change({"kind": "increasing"}, *({"kind": "anchor"} | each for each in anchors))
        with pytest.raises(EditorValueError, match=said):
            session.stage_structural("rules", term, change)
        assert not session.pending


def test_an_anchor_taken_off_leaves_the_next_rules_their_own_reasons():
    """With its anchor off, a term may reach. What stops a cap then is not the fitted anchor."""
    X, y = _rows(SMALL)
    C = sg.Constraint.fit
    x, area = sg.s("x", k=8, constraint=C.increasing & C.anchor(at=8, value=1.3)), sg.cat("area")
    terms = [x, area, sg.interaction(x, area)]
    model = sg.SuperGLM(family="gamma", spline_penalty=1.0, terms=terms).fit(X, y)
    session = EditorSession.from_model(model, train_data=(X, y))
    session.stage_structural("rules", "x", _change({"kind": "increasing", "interactions": True}))
    refused = session_payload(session)["x"]["rule_tools"]["refused"]
    assert "a basis of its own" in refused["cap"] and "a basis of its own" in refused["max_step"]


def test_every_fold_and_the_final_fit_hold_an_anchor_set_in_the_editor(monkeypatch):
    X, y = _rows(SMALL)
    folds = sg.cross_validate(_model(), X, y, cv=KFold(2), return_estimators=True)
    session = EditorSession.from_model(_fit(SMALL), train_data=(X, y), cv=folds)
    session.stage_structural("rules", "x", _change({"kind": "anchor", "at": 8, "value": 1.3}))
    session.refit_pending()
    fits, fit = [], sg.SuperGLM.fit

    def kept(self, X, *args, **kwargs):
        fits.append((self, X))
        return fit(self, X, *args, **kwargs)

    monkeypatch.setattr(sg.SuperGLM, "fit", kept)
    run_cv(capture_cv_run(session), _Context())
    fits.append((run_final_fit(capture_final_fit(session), _Context()).model, X))
    assert [len(rows) for _, rows in fits[:2]] == [SMALL // 2] * 2 and len(fits) >= 3
    for model, rows in fits:
        assert _multiplier(model, 8, rows=rows) == pytest.approx(1.3, rel=1e-8)


def test_inverse_theta_anchor_keeps_the_relativity_the_editor_names():
    session = open_case(_lss(450), with_se=False)
    step = session.stage_structural(
        "rules", "theta:x", _change({"kind": "anchor", "at": 8, "value": 1.25})
    )
    (rule,) = rules_of(step.draft_spec)
    assert rule.value == pytest.approx(0.8)
    drawn = session_payload(session)["theta:x"]["pending"]["marks"]["declared"]["rules"]
    assert drawn == [{"kind": "anchor", "lo": None, "hi": None, "at": 8.0, "value": 1.25}]


@pytest.mark.parametrize("case", ["jump", "reach", "identity"])
def test_anchor_palette_explains_unsupported_combinations(case):
    X, y = _rows(SMALL)
    if case == "identity":
        model = sg.SuperGLM(family="gaussian", terms=[sg.s("x", k=8)]).fit(X, np.log(y))
    elif case == "jump":
        model = _model(x=sg.s("x", k=8).jump(at=4)).fit(X, y)
    else:
        model = _model(
            x=sg.s("x", k=8, constraint=sg.Constraint.fit.increasing.with_interactions)
        ).fit(X, y)
    tools = session_payload(_open(model, n=SMALL))["x"]["rule_tools"]
    assert "anchor" in tools["kinds"]
    said = {"jump": "jump or a kink", "reach": "With interactions off", "identity": "point anchor"}
    assert said[case] in tools["refused"]["anchor"]
