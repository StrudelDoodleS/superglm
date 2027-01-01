"""A change to a term's rules, jumps and kinks: it waits, is refitted and is taken back."""

import functools
import json
from urllib.parse import unquote

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.editor import EditorSession
from superglm.editor.errors import EditorValueError
from superglm.editor.payloads import pending_payload, session_payload
from superglm.editor.server import _guarded_export_download, _stage_params
from superglm.features.constraint import ConstraintRules, rules_of
from tests._lss_editor_fixtures import FitCase, open_case

pytestmark = pytest.mark.usefixtures("pooled_editor_server", "compact_editor_sessions")

C = sg.Constraint.fit
# Other test modules rely on the 1,500-row default; tests here mostly pass SMALL.
ROWS, SMALL = 1500, 260
TURN = {"find": [2, 8], "name": "turn"}
FALLS_THEN_RISES = [{"kind": "decreasing", "hi": TURN}, {"kind": "increasing", "lo": TURN}]
CAP = {"kind": "cap", "bounds": [0.8, 1.25]}


def _change(*rules, points=()):
    return {"rules": list(rules), "points": list(points)}


@functools.cache
def _rows(n=ROWS):
    rng = np.random.default_rng(4)
    X = pd.DataFrame({"x": rng.uniform(0, 10, n), "z": rng.uniform(0, 10, n)})
    X["band"], X["area"] = rng.choice(list("ABCDE"), n), rng.choice(list("PQR"), n)
    mean = np.exp(0.05 * (X.x - 5) ** 2 + 0.6 * (X.z >= 4) + 0.5 * (X.area == "R"))
    return X, rng.gamma(4.0, mean / 4.0)


def _model(tol=1e-6, **declared):
    band = sg.OrderedCategorical(order=list("ABCDE"), basis=sg.Spline(kind="ps", k=6))
    terms = {"x": sg.s("x", k=8), "z": sg.s("z", k=8), "area": sg.cat("area")}
    terms = terms | {"band": sg.term("band", band)} | declared
    return sg.SuperGLM(family="gamma", spline_penalty=1.0, tol=tol, terms=list(terms.values()))


@functools.cache
def _fit(n=ROWS):
    return _model().fit(*_rows(n))


def _open(model=None, n=ROWS):
    return EditorSession.from_model(model or _fit(n), train_data=_rows(n))


@functools.cache
def _lss(n=ROWS):
    X, y = _rows(n)
    family, y = sg.NegativeBinomialLS(), np.round(y)
    model = sg.SuperLSS(
        family, family.mean(sg.s("x", k=6), sg.cat("area")), family.theta(sg.s("x", k=6))
    ).fit_reml(X, y)
    return FitCase(model, X, y, None, None)


def _waiting(session, term):
    pending = session_payload(session)[term]["pending"]
    rules = [(rule["label"], rule.get("waiting", False)) for rule in pending["marks"]["rules"]]
    return rules + [(point["kind"], point.get("waiting", False)) for point in pending["points"]]


@pytest.mark.parametrize(
    ("term", "change", "label", "waits"),
    [
        (
            "x",
            _change(*FALLS_THEN_RISES),
            "set decreasing.below(change_point(within=(2, 8))) & "
            "increasing.above(change_point(within=(2, 8))) in x",
            [("decreasing", True), ("increasing", True)],
        ),
        (
            "z",
            _change(
                {"kind": "increasing"},
                points=[{"kind": "jump", "at": {"find": None}}, {"kind": "kink", "at": 7}],
            ),
            "set increasing & jump at change_point() & kink at 7 in z",
            [("increasing", True), ("jump", True), ("kink", True)],
        ),
        (
            "band",
            _change({"kind": "increasing", "lo": "B", "hi": "D"}),
            "set increasing.within('B', 'D') in band",
            [("increasing", True)],
        ),
        ("area", _change(CAP), "set cap(0.8, 1.25) in area", [("cap(0.8, 1.25)", True)]),
    ],
)
def test_a_change_waits_and_its_refit_is_the_model_its_python_declares(term, change, label, waits):
    X, y = _rows(SMALL)
    session = _open(n=SMALL)
    session.select_indices(term, [0])
    session.shift(term, 0.1)
    posted = _stage_params({"params": json.loads(json.dumps(change))})
    step = session.stage_structural("rules", term, posted)

    assert step.label == label
    assert _waiting(session, term) == waits
    (waiting,) = json.loads(json.dumps(pending_payload(session)))
    exec(waiting["params"]["python"], block := {"sg": sg})
    declared = block[term]

    session.refit_pending()
    expected = _model(**{term: declared}).fit(X, y)
    np.testing.assert_allclose(session.model.predict(X), expected.predict(X), rtol=1e-6)
    payload = session_payload(session)[term]
    assert payload["marks"]["rules"] or payload["points"]
    assert len(payload["marks"]["found"]) == ("find" in str(change))
    # The refit restructured the term, so its hand edit is gone until it is undone.
    assert session.edited_terms() == [] and "marks" not in payload["pending"]
    session.undo()
    assert session.edited_terms() == [term] and _waiting(session, term) == waits
    session.undo()
    assert session.pending == []
    session.redo()
    session.redo()
    assert session_payload(session)[term]["rules"] == payload["rules"]
    assert [item["message"] for item in session.editor_history_records()][1] == label


@pytest.mark.parametrize("rules_first", [False, True])
@pytest.mark.parametrize(
    ("operation", "term", "params", "keeps"),
    [
        ("knots", "x", {"count": 9, "strategy": "uniform"}, lambda spec: spec.n_knots == 9),
        ("basis", "x", {"kind": "ps"}, lambda spec: isinstance(spec, sg.PSpline)),
        ("special", "band", {"levels": ["A"]}, lambda spec: spec._special_display == ["A"]),
        ("collapse", "area", {"levels": ["P", "Q"]}, lambda spec: "P+Q" in spec._levels),
    ],
)
def test_a_rules_change_joins_another_whichever_comes_first(
    operation, term, params, keeps, rules_first
):
    rules = {"x": FALLS_THEN_RISES, "band": [{"kind": "increasing"}], "area": [CAP]}[term]
    points = [{"kind": "jump", "at": 4}] if term == "x" else []
    session = _open(n=SMALL)
    changes = [(operation, params), ("rules", _change(*rules, points=points))]
    for name, change in reversed(changes) if rules_first else changes:
        session.stage_structural(name, term, change)
    session.refit_pending()
    spec = session.model._specs[term]
    assert keeps(spec)
    assert "rules" in json.loads(session.export_structure())["features"][term]
    assert [rule.kind for rule in rules_of(spec)] == [rule["kind"] for rule in rules]
    assert [point.at for point in getattr(spec, "_points", ())] == [4.0] * len(points)


def test_shaped_ranges_and_rules_refuse_each_other_and_say_what_to_do():
    shape = "shape", "x", {"lo": 6, "hi": 8, "degree": 0}
    rule = "rules", "x", _change({"kind": "flat", "lo": 6, "hi": 8})
    for first, second, sentence in [
        (shape, rule, "'x' has shaped ranges, which take no rule, jump or kink; undo the ranges"),
        (rule, shape, "Remove the term's shape constraint to add shaped ranges."),
    ]:
        session = _open(n=SMALL)
        session.stage_structural(*first)
        with pytest.raises(EditorValueError, match=sentence):
            session.stage_structural(*second)


def test_a_rule_taken_off_leaves_the_others_as_they_are():
    X, y = _rows(SMALL)
    turn = sg.change_point()
    rules = C.decreasing.below(turn) & C.increasing.above(turn)
    against = C.cap(0.5, 2.0, against=_fit(SMALL)) & C.max_step(0.5, per=1)
    terms = {"x": sg.s("x", k=8, constraint=rules & against), "z": sg.s("z", k=8).jump(at=4)}
    session = _open(_model(**terms).fit(X, y), n=SMALL)
    marks = session_payload(session)["x"]["marks"]
    change = json.loads(json.dumps(marks["declared"]))
    assert change["rules"].pop()["kind"] == "max_step"

    step = session.stage_structural("rules", "x", change)
    assert step.label == "take off max_step(0.5, per=1) in x"
    pending = session_payload(session)["x"]["pending"]
    # The turn is drawn where the fit put it, and the cap is the one it was, but where the fit
    # held them says nothing of the next one.
    assert all(rule.pop("binding") for rule in marks["rules"])
    assert pending["marks"]["rules"] == marks["rules"][:-1]
    assert pending["marks"]["found"] == marks["found"]
    kept = ConstraintRules((rules & against).rules[:-1])
    assert rules_of(step.draft_spec).describe() == kept.describe()
    changed = change["rules"][2] | {"bounds": [0.9, 1.1]}
    with pytest.raises(EditorValueError, match="A cap against another curve is set in code"):
        session.stage_structural("rules", "x", _change(changed))

    session.stage_structural("rules", "x", _change())
    assert session_payload(session)["x"]["pending"]["marks"]["found"] == []
    session.stage_structural("rules", "z", _change())
    session.refit_pending()
    assert not rules_of(session.model._specs["x"]) and not session.model._specs["z"]._points


def test_a_structure_file_builds_the_rules_jumps_and_kinks_set_in_the_editor():
    X, y = _rows(SMALL)
    declared = _model(area=sg.cat("area", constraint=C.cap(0.8, 1.25)))
    session = _open(declared.clone_unfitted().fit(X, y), n=SMALL)
    jump, kink = {"kind": "jump", "at": {"find": [3.5, 4.5]}}, {"kind": "kink", "at": 7}
    for term, change in {
        "x": _change(*FALLS_THEN_RISES),
        "z": _change({"kind": "increasing"}, points=[jump, kink]),
        "band": _change({"kind": "increasing", "lo": "B", "hi": "D"}),
        "area": _change(),
    }.items():
        session.stage_structural("rules", term, change)
    session.refit_pending()

    applied = sg.read_structure(json.loads(session.export_structure())).apply(declared)
    # A place to find is still one to find, and one typed is still typed.
    assert len(rules_of(applied._specs["x"]).change_points) == 1
    assert [str(p) for p in applied._specs["z"]._points] == [
        "jump at change_point(within=(3.5, 4.5))",
        "kink at 7",
    ]
    assert not rules_of(applied._specs["area"])
    expected = session.model.predict(X)
    np.testing.assert_allclose(applied.fit(X, y).predict(X), expected, rtol=1e-6)


def test_a_structure_file_says_which_rule_it_leaves_out():
    X, y = _rows(SMALL)
    against = C.cap(0.5, 2.0, against=_fit(SMALL))
    terms = {"x": sg.s("x", k=8, constraint=against), "z": sg.s("z", k=8).jump(at=4)}
    session = _open(_model(**terms).fit(X, y), n=SMALL)
    change = session_payload(session)["x"]["marks"]["declared"]
    change["rules"].append({"kind": "max_step", "bounds": [0.5, 0.5], "per": 1.0})
    session.stage_structural("rules", "x", change)
    session.refit_pending()

    said = r"The structure file leaves out cap\(0.5, 2, against=SuperGLM\) of 'x'"
    with pytest.warns(UserWarning, match=said):
        features = json.loads(session.export_structure())["features"]
    assert [rule["kind"] for rule in features["x"]["rules"]["rules"]] == ["max_step"]
    assert "rules" not in features["z"]  # its jump is the declaration's
    widget = session.widget()
    try:
        reply = _guarded_export_download(lambda: widget._export_bytes("structure"), log_message="")
    finally:
        widget.close()
    assert "leaves out cap" in unquote(reply.headers["x-superglm-validation"])


def test_a_rule_holds_on_the_curve_a_theta_term_draws():
    session = open_case(_lss(450), with_se=False)
    floor = {"kind": "cap", "bounds": [0.8, None]}
    step = session.stage_structural("rules", "theta:x", _change({"kind": "increasing"}, floor))
    assert step.label == "set increasing & cap(0.8, None) in theta:x"
    session.stage_structural("rules", "mean:area", _change(CAP))
    session.stage_structural("rules", "mean:x", _change(points=[{"kind": "jump", "at": 4}]))
    session.refit_pending()
    payload = session_payload(session)
    assert [(point["kind"], point["at"]) for point in payload["mean:x"]["points"]] == [("jump", 4)]
    drawn = np.array(payload["theta:x"]["y"])
    assert payload["theta:x"]["rules"]["text"] == "increasing & cap(0.8, None)"
    assert np.all(np.diff(drawn) >= -1e-9) and 0.8 - 1e-6 <= drawn.min() < drawn.max()
    assert payload["mean:area"]["rules"]["text"] == "cap(0.8, 1.25)"


@pytest.mark.parametrize(
    ("term", "change", "sentence"),
    [
        ("x", _change({"kind": "increasing", "lo": 20}), "lies outside the feature's range"),
        ("x", _change({"kind": "increasing", "hi": {"find": [5, 5.01]}}), "0 positions to search"),
        ("x", _change(points=[{"kind": "jump", "at": 20}]), "has rows on one side of it only"),
        ("band", _change(points=[{"kind": "jump", "at": "B"}]), "only a spline on a number"),
        ("area", _change({"kind": "increasing"}), "takes only a cap"),
        ("area", _change({"kind": "cap"}), "Give each rule its kind and numbers"),
        ("mean:x", _change({"kind": "increasing", "lo": 20}), "lies outside the feature's range"),
        ("mean:x", _change(points=[{"kind": "jump", "at": 20}]), "has rows on one side of it only"),
    ],
)
def test_what_a_term_cannot_take_is_refused_at_once_in_the_librarys_words(term, change, sentence):
    session = open_case(_lss(450), with_se=False) if ":" in term else _open(n=SMALL)
    with pytest.raises(EditorValueError, match=sentence):
        session.stage_structural("rules", term, change)
    assert session.pending == []


@pytest.mark.parametrize("term", ["x", "area", "power:x"])
def test_a_cap_of_factors_is_refused_where_the_curve_is_an_amount(term):
    """Factor bounds on an additive-link term are refused when staged rather than at refit.

    Without link validation during staging, invalid bounds queue up and fail only on refit.
    """
    X, y = _rows(SMALL)
    family = sg.TweedieLSS()
    if ":" in term:
        y = np.where(y < 1, 0, y)
        model = sg.SuperLSS(family, family.mu(), family.phi(), family.p(sg.s("x", k=4)))
        session = open_case(FitCase(model.fit(X, y, lambdas=10.0), X, y, None, None))
    else:
        terms = [sg.s("x", k=6), sg.cat("area")]
        session = _open(sg.SuperGLM(family="gaussian", terms=terms).fit(X, y), n=SMALL)
    with pytest.raises(EditorValueError, match="bounds that contain 0"):
        session.stage_structural("rules", term, _change(CAP))


@functools.cache
def _curves(n=350):
    """Uniform ``x`` and ``z``, skewed ``q`` and six levels ``b`` whose second and third rise together."""
    rng = np.random.default_rng(349)
    b = rng.choice(list("ABCDEF"), n)
    X = pd.DataFrame({"x": rng.uniform(0, 10, n), "q": rng.lognormal(0, 1.35, n), "b": b})
    return X.assign(z=rng.uniform(0, 10, n))


def _defaults_case(case):
    """A fitted session, the terms to stage the palette's defaults on, the stretches a step limit
    is staged on, and what it predicts."""
    X, rng = _curves(), np.random.default_rng(6)
    if case == "theta":
        theta = np.exp(0.1 - 0.04 * X.x + 0.55 * np.maximum(X.x - 5, 0))
        y = rng.negative_binomial(theta, theta / (theta + 10)).astype(float)
        family = sg.NegativeBinomialLS()
        model = sg.SuperLSS(
            family, family.mean(sg.s("x", k=6)), family.theta(sg.s("x", k=6).kink(at=5))
        ).fit(X, y, lambdas={"mean:x#wiggle": 1.0, "theta:x#wiggle": 10.0}, inner_tol=1e-10)
        session = open_case(FitCase(model, X, y, None, None), with_se=False)
        return (
            session,
            ["mean:x", "theta:x"],
            [(None, None)],
            lambda: session.model._fitted.predict_parameters(X),
        )
    if case == "steep":
        X, y = _rows(450)
        y = y * np.exp(1.2 / (1 + np.exp(-(X.x - 6) / 0.08)))
        model = _model(1e-12, x=sg.s("x", k=20)).fit(X, y)
        session = EditorSession.from_model(model, train_data=(X, y))
        return session, ["x", "band", "area"], [(None, None)], lambda: session.model.predict(X)
    grouped = sg.collapse_levels(X.b, groups={"BC": ["B", "C"]})
    ordered = sg.OrderedCategorical(
        values={level: 10 * (i + 1) for i, level in enumerate("ABCDEF")},
        basis=sg.Spline(kind="ps", k=6),
        grouping=grouped,
    )
    x, b, top = sg.s("x", k=7, constraint=C.increasing.with_interactions), sg.cat("b"), X.x.max()
    reach = ((x, b, sg.interaction(x, b)), 0.12 * X.x + 0.04 * X.x * (X.b == "B"), {})
    z = sg.term("z", sg.Numeric(boundary=(0, 10)))
    term, log_mean, opened = {
        "kink": (sg.s("x", k=7).kink(at=5), 0.6 * np.maximum(X.x - 5, 0) - 0.05 * X.x, {}),
        "jump": (sg.s("x", k=16).jump(at=5), 0.8 * np.sin(1.8 * X.x) + 1.5 * (X.x >= 5), {}),
        "top": (sg.s("x", k=16).jump(at=top), 0.8 * np.sin(1.8 * X.x) + 1.5 * (X.x >= top), {}),
        "reach": reach,
        # Frequency weights centre the curve, its interaction and any relativity cap on counts alike.
        "weighted": reach,
        # Prior weights centre SplineNumeric on fitting weights, unlike other interaction types.
        "slope": ((x, z, sg.interaction(x, z)), 0.12 * X.x + 0.03 * X.x * (X.z - 5.0), {}),
        "tensor": (
            (
                sg.s("x", kind="ps", k=7, constraint=C.increasing.with_interactions),
                sg.s("z", kind="ps", k=6),
                sg.ti("x", "z"),
            ),
            0.12 * X.x + 0.04 * X.x * X.z,
            {},
        ),
        "quantile": (
            sg.s("q", kind="ps", k=12, knot_strategy="quantile"),
            0.6 * np.sin(5 * X.q),
            {"n_points": 200},
        ),
        "mean": (sg.s("q", k=10), 0.4 * np.log(X.q), {"centering": "mean"}),
        "grouped": (sg.term("b", ordered), 1.3 * X.b.isin(["B", "C"]), {}),
        "categorical": (sg.cat("b", base="first"), 0.22 * X.b.map(ord), {"centering": "mean"}),
    }[case.partition(" ")[0]]
    y = rng.gamma(8, np.exp(log_mean) / 8)
    terms = list(term) if isinstance(term, tuple) else [term]
    weighted = case.startswith(("weighted", "tensor", "slope"))
    w = np.where(X.x > 5, 50.0, 1.0) if weighted else None
    if case.startswith("slope SuperLSS"):
        kept = not case.endswith("released")
        family, lambdas = sg.GammaLS(), {"mean:x#wiggle": 1.0, "mean:x:z#wiggle": 1.0}
        semantics = "frequency" if "counts" in case else "prior"
        model = sg.SuperLSS(family, family.mean(*terms), family.scale(), weight_semantics=semantics)
        model.fit(X, y, sample_weight=w, lambdas=lambdas, inner_tol=1e-10, retain_rows=kept)
        session = open_case(FitCase(model, X, y, w, None), with_se=False)
        read = lambda: session.model._fitted.predict_parameters(X)  # noqa: E731
        return session, ["mean:x"], [(None, None)], read
    semantics = "frequency" if case in ("weighted", "tensor") else "prior"
    model = sg.SuperGLM(
        family="gamma", spline_penalty=0.1, tol=1e-12, terms=terms, weight_semantics=semantics
    ).fit(X, y, sample_weight=w)
    session = EditorSession.from_model(model, train_data=(X, y, w), **opened)
    # A jump at the top of the range leaves no stretch above it.
    sides = {"jump": [(None, 5.0), (5.0, None)], "top": [(None, top)]}.get(case, [(None, None)])
    named = [name for name, spec in model._specs.items() if not isinstance(spec, sg.Numeric)]
    return session, named, sides, lambda: session.model.predict(X)


@pytest.mark.parametrize(
    "case",
    "steep kink jump top quantile mean grouped categorical theta reach weighted tensor slope".split()
    + ["slope SuperLSS", "slope SuperLSS counts", "slope SuperLSS counts released"],
)
def test_a_cap_and_a_step_limit_at_the_palettes_numbers_change_no_prediction(case):
    """The defaults the Rules row stages for a cap and a step limit do not bind.

    They are read off the library's own rows at the fitted coefficients: a short steep rise, a
    kink or a jump, quantile knots on a skewed column, effects shown mean-centred, grouped bands,
    a theta term, and rules that reach an interaction. The new rules reach the same interaction,
    including a tensor under frequency weights. The step limit applies on each side of a jump
    or below a jump at the top. We fit to 1e-12 because at the default tolerance even a cap
    that never binds can leave the two fits about 1e-5 apart.
    """
    session, terms, sides, predicted = _defaults_case(case)
    before, staged = predicted(), {}
    for term in terms:
        payload = session_payload(session)[term]
        tools, declared = payload["rule_tools"], payload["marks"]["declared"]
        # A cap's bounds are dragged on the chart only where the curve is drawn on its scale.
        assert tools["cap_handles"] is (case not in ("mean", "categorical"))
        reach = (
            {"interactions": True} if any(r.get("interactions") for r in declared["rules"]) else {}
        )
        rules = [*declared["rules"], {"kind": "cap", "bounds": tools["defaults"]["cap"], **reach}]
        if "max_step" in tools["kinds"]:
            step = {"kind": "max_step", **tools["defaults"]["max_step"], **reach}
            rules += [{**step, "lo": lo, "hi": hi} for lo, hi in sides]
        session.stage_structural("rules", term, _change(*rules, points=declared["points"]))
        staged[term] = [rule["kind"] for rule in rules]
    session.refit_pending()
    assert {t: [r.kind for r in rules_of(session.model._specs[t])] for t in terms} == staged
    np.testing.assert_allclose(predicted(), before, rtol=1e-6)


@pytest.mark.parametrize("case", ["plain", "jump", "capped"])
def test_a_saved_model_centred_over_rows_starts_a_cap_that_does_not_bind(monkeypatch, case):
    """A saved frequency-weighted model with row-centred curves starts an editor cap that does not bind on refit.

    Covers plain splines, jumps and existing caps so refitting on the new count-weighted centre
    leaves predictions unchanged.
    """
    from superglm.features import _spline_build
    from superglm.model import runtime_canonicalize

    X = _curves()
    w = np.where(X.x > 5, 50.0, 1.0)
    jump = case == "jump"
    log_mean = 0.03 * X.x + 0.9 * (X.x >= 5) if jump else 0.12 * X.x
    y = np.random.default_rng(6).gamma(8, np.exp(log_mean) / 8)
    x = sg.s("x", kind="ps", k=7, constraint=C.cap(0.2, 4) if case == "capped" else None)
    terms = [x.jump(at=5) if jump else x]
    model = sg.SuperGLM(
        family="gamma", spline_penalty=0.1, tol=1e-12, terms=terms, weight_semantics="frequency"
    )
    with monkeypatch.context() as patch:
        patch.setattr(runtime_canonicalize, "_centring_weight", lambda model: None)
        patch.setattr(_spline_build, "counted_rows", lambda x, weight: (x, None))
        model.fit(X, y, sample_weight=w)
    model._runtime_canonical_state["centre_rows"] = "positive_weight"
    session = EditorSession.from_model(model, train_data=(X, y, w))
    before = session.model.predict(X)
    item = session_payload(session)["x"]
    cap, points = item["rule_tools"]["defaults"]["cap"], item["marks"]["declared"]["points"]
    session.stage_structural("rules", "x", _change({"kind": "cap", "bounds": cap}, points=points))
    session.refit_pending()
    np.testing.assert_allclose(session.model.predict(X), before, rtol=1e-6)


def test_the_palette_defaults_are_worked_out_once_per_fit_in_force(monkeypatch):
    """A payload built on every drag reuses the defaults of the fit in force; a Refit's new
    model, and a model refitted in place, get their own."""
    import superglm.editor.rules as rules

    calls = []
    real = rules._defaults
    monkeypatch.setattr(rules, "_defaults", lambda *a: calls.append(a[0]) or real(*a))
    session = _open(_model().fit(*_rows(SMALL)), n=SMALL)
    session_payload(session)
    first = len(calls)
    session_payload(session)
    assert first and len(calls) == first and all(model is session.model for model in calls)
    session.stage_structural("knots", "z", {"count": 6, "strategy": "quantile"})
    session.refit_pending()
    session_payload(session)
    assert len(calls) > first and calls[-1] is session.model
    # The same model object refitted in place and opened again gets its new fit's defaults.
    model, refitted = session.model, len(calls)
    model.fit(*_rows(SMALL))
    session_payload(_open(model, n=SMALL))
    assert len(calls) > refitted


def test_a_reaching_cap_the_fit_cannot_check_says_so_in_words():
    """A term whose rules reach an interaction on a stretch of it, fitted without a cap, keeps no
    averages for that stretch, so the palette cannot start a cap there and says why."""
    X = _curves()
    rng = np.random.default_rng(6)
    x = sg.s("x", kind="ps", k=7, constraint=sg.Constraint.fit.increasing.with_interactions)
    b = sg.cat("b")
    y = rng.gamma(8, np.exp(0.12 * X.x + 0.3 * X.x * (X.b == "B")) / 8)
    terms = [x, b, sg.interaction(x.below(6), b)]
    model = sg.SuperGLM(family="gamma", spline_penalty=0.1, terms=terms).fit(X, y)
    tools = session_payload(EditorSession.from_model(model, train_data=(X, y)))["x"]["rule_tools"]
    assert tools["refused"]["cap"].startswith("A cap that reaches an interaction on a stretch")


def test_the_editor_opens_when_a_level_is_held_on_a_reaching_term():
    """A level with no claims past some value of the term is held there, and its curve read at the
    held value, whose averages a fit without a cap did not keep: the editor opens, the palette
    says why there is no cap to start, and it starts a step limit, which reads no averages."""
    X = _curves()
    rng = np.random.default_rng(6)
    x = sg.s("x", kind="ps", k=7, constraint=sg.Constraint.fit.increasing.with_interactions)
    b = sg.cat("b")
    y = rng.poisson(np.exp(-1 + 0.12 * X.x)).astype(float)
    y[(X.b == "B") & (X.x > 7)] = 0.0
    model = sg.SuperGLM(family="poisson", spline_penalty=0.1, terms=[x, b, sg.interaction(x, b)])
    model.fit(X, y)
    tools = session_payload(EditorSession.from_model(model, train_data=(X, y)))["x"]["rule_tools"]
    assert tools["refused"]["cap"].startswith("A cap that reaches an interaction with a held level")
    assert "max_step" not in tools["refused"] and min(tools["defaults"]["max_step"]["bounds"]) > 0


def test_rules_staged_to_reach_an_interaction_fitted_on_its_own_basis_say_so_in_words():
    """A cr term whose rules do not reach its interaction has it fitted on a basis of its own;
    staged to reach it, the palette cannot read the fit's rows there and says to refit."""
    X = _curves()
    y = np.random.default_rng(6).gamma(8, np.exp(0.12 * X.x) / 8)
    x, b = sg.s("x", kind="cr", k=7), sg.cat("b")
    model = sg.SuperGLM(family="gamma", spline_penalty=0.1, terms=[x, b, sg.interaction(x, b)])
    session = EditorSession.from_model(model.fit(X, y), train_data=(X, y))
    session.stage_structural("rules", "x", _change({"kind": "increasing", "interactions": True}))
    refused = session_payload(session)["x"]["rule_tools"]["refused"]
    assert all("fitted on a basis of its own" in refused[kind] for kind in ("cap", "max_step"))


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_a_model_scored_on_other_rows_keeps_its_palette_cap_honest(semantics):
    """A model exported after scoring other rows holds those rows, not its fit's: under prior
    weights the cap's default does not read them and stays where it was; under frequency weights,
    where it must read the fit's rows, it is refused in words."""
    X = _curves()
    y = np.random.default_rng(6).gamma(8, np.exp(0.12 * X.x + 0.25 * X.x * (X.b == "B")) / 8)
    w = np.where(X.x > 5, 50.0, 1.0)
    x = sg.s("x", kind="ps", k=7, constraint=sg.Constraint.fit.increasing.with_interactions)
    b = sg.cat("b")
    model = sg.SuperGLM(
        family="gamma",
        spline_penalty=0.1,
        weight_semantics=semantics,
        terms=[x, b, sg.interaction(x, b)],
    ).fit(X, y, sample_weight=w)

    def tools(m):
        return session_payload(EditorSession.from_model(m, train_data=(X, y, w)))["x"]["rule_tools"]

    before = tools(model)
    other = X[X.x > 6].reset_index(drop=True)
    session = EditorSession.from_model(model, train_data=(other, y[X.x > 6]))
    session.set_values("b", [1], [float(session.terms["b"].edited_log_effect[1]) + 0.1])
    exported = session.to_model()
    after = tools(exported)
    if semantics == "prior":
        assert after["defaults"]["cap"] == before["defaults"]["cap"]
    else:
        assert after["refused"]["cap"].startswith("A cap that reaches an interaction reads the")
