"""What the editor's chart is told of a term's rules, change points, jumps and kinks."""

import copy
import dataclasses

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.editor import EditorSession
from superglm.editor.lss.display import INVERSE_THETA
from superglm.editor.lss.rules import point_payload
from superglm.editor.payloads import session_payload
from superglm.editor.rules import rule_tools
from tests._lss_editor_fixtures import FitCase, open_case

pytestmark = pytest.mark.usefixtures("compact_editor_sessions")

C = sg.Constraint.fit


def _rows(n=250):
    rng = np.random.default_rng(4)
    X = pd.DataFrame({"x": rng.uniform(0, 10, n), "z": rng.uniform(0, 10, n)})
    X["band"] = rng.choice(list("ABCDE"), n)
    mean = np.exp(1 + 0.05 * (X.x - 5) ** 2 + 0.2 * X.z + 0.6 * (X.z >= 4))
    return X, rng.gamma(4.0, mean / 4.0)


def _brackets(payload):
    marks = payload["marks"]["rules"]
    assert " & ".join(rule["text"] for rule in marks) == payload["rules"]["text"]
    return [(rule["label"], rule["lo"], rule["hi"]) for rule in marks]


def test_each_rule_is_drawn_on_its_stretch_and_each_point_at_its_place():
    X, y = _rows(100)
    turn, step = sg.change_point(), sg.change_point(within=(3, 5))
    band = sg.OrderedCategorical(
        order=list("ABCDE"),
        basis=sg.Spline(kind="cr", k=4, constraint=C.increasing.within("B", "D")),
    )
    x = sg.s("x", k=5, constraint=C.decreasing.below(turn) & C.increasing.above(turn))
    z = sg.s("z", k=4).jump(at=step).kink(at=7)
    model = sg.SuperGLM(family="gamma", terms=[x, z, sg.term("band", band)]).fit(X, y)
    payload = session_payload(EditorSession.from_model(model))

    found = model.change_point(turn)
    at = pytest.approx(found.shown(found.position))
    assert _brackets(payload["x"]) == [("decreasing", None, at), ("increasing", at, None)]
    assert _brackets(payload["band"]) == [("increasing", "B", "D")]
    assert payload["z"]["marks"]["rules"] == []
    (search,) = payload["x"]["marks"]["found"]
    assert search["sentences"] == list(found.sentences)

    kink, jump = payload["z"]["points"]  # those typed, then those found
    (search,) = payload["z"]["marks"]["found"]
    assert jump["at"] == search["position"] == model.change_point(step).position
    assert (kink["at"], kink["title"]) == (7.0, "kink at 7")
    notes = model.summary()._info["point_notes"]
    assert [f"z: {point['sentence']}" for point in (kink, jump)] == notes
    sizes = [point.size for point in model.term_inference("z").points]
    assert kink["label"] == f"kink {sizes[0]:+.3g} per unit"
    assert jump["label"] == f"jump ×{np.exp(sizes[1]):.3g}"


def test_a_stretch_is_not_drawn_over_levels_out_of_its_order():
    """Two of the levels are fitted as one, and the chart draws all in the alphabet's order."""
    X, y = _rows()
    rules = C.increasing.within("C", "B") & C.cap(0.5, 2.0)
    basis = sg.Spline(kind="cr", k=4, constraint=rules)
    drawn = []
    for grouping in (None, sg.collapse_levels(X.band, groups={"E+D": ["E", "D"]})):
        band = sg.OrderedCategorical(order=list("EDCBA"), basis=basis, grouping=grouping)
        model = sg.SuperGLM(family="gamma", terms=[sg.term("band", band)]).fit(X, y)
        marks = session_payload(EditorSession.from_model(model))["band"]["marks"]
        drawn.append([rule["label"] for rule in marks["rules"]])
    assert drawn == [["increasing", "cap(0.5, 2)"], ["cap(0.5, 2)"]]


def test_a_jump_on_log_odds_is_labelled_as_the_odds_it_is_drawn_on():
    X, y = _rows()
    terms = [sg.s("z", k=6).jump(at=4)]
    model = sg.SuperGLM(family="binomial", terms=terms).fit(X, (y > np.median(y)) * 1.0)
    (jump,) = session_payload(EditorSession.from_model(model))["z"]["points"]
    (point,) = model.term_inference("z").points
    assert jump["label"] == f"jump ×{np.exp(point.size):.3g}"


@pytest.mark.parametrize(
    ("kind", "label"), [("jump", "jump ×0.819"), ("kink", "kink -0.2 per unit")]
)
def test_a_place_on_an_overdispersion_has_the_size_it_is_drawn_with(kind, label):
    point = sg.TermPoint(kind, 4.0, 0.2, None)
    assert point_payload(point, INVERSE_THETA)["label"] == label


@pytest.mark.parametrize("lss", [False, True])
def test_a_term_says_whether_the_fit_holds_its_curve_to_its_rules(lss):
    X, y = _rows()
    terms = sg.s("x", k=6, constraint=C.increasing), sg.s("z", k=6, constraint=C.increasing)
    if lss:
        y, family = np.round(y), sg.NegativeBinomialLS()
        theta = family.theta(sg.s("z", k=6, constraint=C.increasing.below(5)))
        model = sg.SuperLSS(family, family.mean(*terms), theta).fit(X, y, lambdas=10.0)
        payload = session_payload(open_case(FitCase(model, X, y, None, None), with_se=False))
        # The chart draws 1/theta, which falls where theta rises.
        assert _brackets(payload.pop("theta:z")) == [("decreasing", None, 5.0)]
    else:
        model = sg.SuperGLM(family="gamma", spline_penalty=1.0, terms=list(terms)).fit(X, y)
        payload = session_payload(EditorSession.from_model(model))
    # y falls and then rises in x, and rises throughout in z.
    held = {name.removeprefix("mean:"): term["marks"]["held"] for name, term in payload.items()}
    assert held == {"x": True, "z": False}


def test_each_mark_names_its_rule_and_each_term_says_which_rules_it_takes():
    """A bracket and a diamond name their item among those declared, which the drawn order is not.

    The band's stretch rule is not drawn on levels out of its order, and the found jump is drawn
    after the typed kink.
    """
    X, y = _rows()
    X["area"] = np.random.default_rng(5).choice(list("PQR"), len(X))
    basis = sg.Spline(kind="cr", k=4, constraint=C.increasing.within("C", "B") & C.cap(0.5, 2.0))
    grouping = sg.collapse_levels(X.band, groups={"E+D": ["E", "D"]})
    band = sg.OrderedCategorical(order=list("EDCBA"), basis=basis, grouping=grouping)
    z = sg.s("z", k=6).jump(at=sg.change_point(within=(3, 5))).kink(at=7)
    terms = [sg.term("band", band), z, sg.s("x", k=6), sg.cat("area")]
    session = EditorSession.from_model(sg.SuperGLM(family="gamma", terms=terms).fit(X, y))
    payload = session_payload(session)
    assert [rule["index"] for rule in payload["band"]["marks"]["rules"]] == [1]
    assert [point["index"] for point in payload["z"]["points"]] == [1, 0]
    tools = {name: term["rule_tools"] for name, term in payload.items()}
    assert tools["area"]["kinds"] == ["cap"] and "max_step" in tools["band"]["kinds"]
    assert (tools["band"]["points"], tools["z"]["points"]) == (False, True)
    assert (tools["band"]["axis"], tools["z"]["axis"]) == (["E+D", "C", "B", "A"], None)
    assert tools["z"]["python"].endswith(".kink(at=7.0)")

    flat = copy.deepcopy(session.model)
    beta = flat.result.beta.copy()
    beta[next(g.sl for g in flat._groups if g.feature_name == "area")] = 0.0
    flat._result = dataclasses.replace(flat.result, beta=beta)
    said = "The curve is flat at 1; a cap would hold nothing."
    assert rule_tools(flat, session.terms["area"])["refused"] == {"cap": said}
    session.stage_structural("shape", "x", {"lo": 3, "hi": 5, "degree": 0})
    ranged = session_payload(session)["x"]["rule_tools"]
    assert "has shaped ranges" in ranged["reason"] and (ranged["points"], ranged["reaches"]) == (
        True,
        False,
    )
    special = sg.OrderedCategorical(order=list("ABCD"), specials=["E"], basis=sg.Spline(k=4))
    terms = [sg.s("x", kind="ps", degree=0, k=7), sg.term("band", special)]
    payload = session_payload(EditorSession.from_model(sg.SuperGLM(terms=terms).fit(X, y)))
    stepped, specials = payload["x"]["rule_tools"], payload["band"]["rule_tools"]
    assert stepped["defaults"]["cap"] and stepped["refused"]["max_step"].startswith("A shape rule")
    assert specials["refused"]["cap"].startswith("A cap binds the relativities of the ordered")
    for family, said in [
        ("gaussian", "'x' is on the identity link"),
        ("binomial", "'x' is on the logit link"),
    ]:
        added = sg.SuperGLM(family=family, terms=[sg.s("x", k=6)]).fit(X, (y > np.median(y)) * 1.0)
        refused = session_payload(EditorSession.from_model(added))["x"]["rule_tools"]["refused"]
        assert set(refused) == {"cap", "max_step", "anchor"}
        assert said in refused["cap"] and said in refused["anchor"]


def test_a_cap_and_a_step_limit_take_the_reach_a_waiting_change_leaves():
    """Rules that reach an interaction offer a cap and a step limit, and still do, read on the
    term alone, once a waiting change turns the reach off. A fit that released its design says
    why it offers none."""
    X, y = _rows()
    x, band = sg.s("x", k=6, constraint=C.increasing.with_interactions), sg.cat("band")
    terms = [x, band, sg.interaction(x, band)]
    session = EditorSession.from_model(sg.SuperGLM(family="gamma", terms=terms).fit(X, y))
    reached = session_payload(session)["x"]["rule_tools"]
    session.stage_structural("rules", "x", {"rules": [{"kind": "increasing"}], "points": []})
    alone = session_payload(session)["x"]["rule_tools"]
    assert alone["refused"] == {} and set(reached["refused"]) == {"anchor"}
    assert "turn With interactions off first" in reached["refused"]["anchor"]
    assert reached["defaults"] != alone["defaults"]
    released = sg.SuperGLM(family="gamma", terms=terms, retain_fit_state=False).fit(X, y)
    session = EditorSession.from_model(released, train_data=(X, y))
    assert "retain_fit_state=True" in session_payload(session)["x"]["rule_tools"]["refused"]["cap"]
