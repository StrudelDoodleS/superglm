"""The editor's basis controls: the spline's kind and Shrink (select=True), as waiting changes."""

from __future__ import annotations

import json
import urllib.error

import numpy as np
import pytest

from superglm import (
    Categorical,
    Constraint,
    LambdaPolicy,
    OrderedCategorical,
    Spline,
    SuperGLM,
    read_structure,
)
from superglm.editor import EditorSession
from superglm.editor.errors import EditorValueError
from superglm.editor.payloads import session_payload
from superglm.features._spline_penalties import _general_difference_penalty
from superglm.features.ordered_categorical import _spline_kind_name
from superglm.model_code import term_block
from tests.test_editor import _post_json, _post_refit_at_once
from tests.test_editor_knots import _book, _declared, _knots


@pytest.fixture(scope="module")
def book():
    X, y, w = _book()
    return _declared().fit(X, y, sample_weight=w), X, y, w


def _session(book) -> EditorSession:
    model, X, y, w = book
    return EditorSession.from_model(model, train_data=(X, y, w))


def _fitted(model, term: str):
    spec = model._specs[term]
    return spec._basis_spline if isinstance(spec, OrderedCategorical) else spec


def _basis(model, term: str) -> tuple[str, bool]:
    spline = _fitted(model, term)
    return _spline_kind_name(spline), bool(spline.select)


def _refused(session, term: str, params) -> str:
    with pytest.raises(EditorValueError) as refused:
        session.stage_structural("basis", term, params)
    return str(refused.value)


@pytest.mark.parametrize(
    ("term", "kind"),
    [
        ("age", "ps"),
        ("age", "bs"),
        ("age", "ns"),
        ("band", "bs"),
        ("band", "cr"),
        ("band", "ns"),
    ],
)
def test_a_kind_change_waits_refits_and_undo_puts_back_the_original_fit(book, term, kind):
    """age is declared cr and band's basis ps; each switch keeps the knots in force."""
    model, X, *_ = book
    session = _session(book)
    declared = _basis(model, term)
    assert session_payload(session)[term]["knots"]["kind"] == declared[0]

    step = session.stage_structural("basis", term, {"kind": kind})
    assert step.label == f"kind {kind} in {term}"
    python = term_block(term, step.draft_spec)
    assert step.params == {"kind": kind, "select": False, "python": python}
    payload = session_payload(session)[term]
    assert payload["pending"]["basis"] == {"kind": kind, "select": False}
    assert payload["knots"]["kind"] == declared[0]
    np.testing.assert_array_equal(session.model.predict(X), model.predict(X))

    session.refit_pending()
    assert _basis(session.model, term) == (kind, False)
    np.testing.assert_array_equal(_knots(session.model, term), _knots(model, term))
    assert _fitted(session.model, term).degree == 3
    payload = session_payload(session)[term]
    assert (payload["knots"]["kind"], payload["pending"]["basis"]) == (kind, None)

    session.undo()
    np.testing.assert_array_equal(session.model.predict(X), model.predict(X))
    assert [step.operation for step in session.pending] == ["basis"]
    session.undo()
    assert session.pending == []
    assert _basis(session.model, term) == declared
    np.testing.assert_array_equal(session.model.predict(X), model.predict(X))


@pytest.mark.parametrize("term", ["age", "band"])
def test_shrink_turns_the_double_penalty_on_and_off_one_step_each(book, term):
    model, X, *_ = book
    session = _session(book)
    assert session_payload(session)[term]["knots"]["select_available"] is True

    session.replace_with_basis(term, {"select": True})
    assert session.structure_history[-1].label == f"shrinkage on in {term}"
    assert _basis(session.model, term) == (_basis(model, term)[0], True)
    # The penalty's null space, the straight line, is penalised as a component of its own.
    assert _fitted(session.model, term)._U_null is not None
    knots = session_payload(session)[term]["knots"]
    assert (knots["select"], knots["select_available"]) == (True, True)

    session.replace_with_basis(term, {"select": False})
    assert session.structure_history[-1].label == f"shrinkage off in {term}"
    assert _basis(session.model, term) == _basis(model, term)
    np.testing.assert_array_equal(session.model.predict(X), model.predict(X))
    session.undo()
    session.undo()
    np.testing.assert_array_equal(session.model.predict(X), model.predict(X))


def test_basis_changes_refuse_in_fixed_sentences(book):
    session = _session(book)
    kind = (
        'Choose the basis kind: P-spline ("ps"), B-spline ("bs"), cubic regression ("cr") '
        'or natural ("ns").'
    )
    forms = "Give a basis kind or a shrinkage setting, one at a time."
    refusals = [
        (
            "area",
            {"kind": "ps"},
            "The basis kind is set for spline terms and ordered terms with a spline basis.",
        ),
        ("age", {"kind": "tp"}, kind),
        ("age", {"kind": "cr_cardinal"}, kind),
        ("age", {"kind": "cr"}, "'age' is already a cubic regression spline."),
        ("age", {"select": "yes"}, "Shrinkage is on (true) or off (false)."),
        ("age", {"select": False}, "Shrinkage is already off for 'age'."),
        ("age", {}, forms),
        ("age", {"kind": "ps", "select": True}, forms),
    ]
    for term, params, sentence in refusals:
        assert _refused(session, term, params) == sentence
    assert session.pending == []


def test_a_shaped_range_holds_the_kinds_that_take_ranges_and_refuses_shrinkage(book):
    session = _session(book)
    session.stage_structural("shape", "age", {"lo": 40.0, "hi": 60.0, "degree": 1})
    for kind in ("ps", "ns"):
        assert _refused(session, "age", {"kind": kind}) == (
            "Shaped ranges need a B-spline or a cubic regression spline, and 'age' has shaped "
            "ranges; choose one of those kinds, or undo the ranges first."
        )
    assert _refused(session, "age", {"select": True}) == (
        "Shrinkage cannot be combined with shaped ranges; undo the ranges of 'age' first."
    )
    knots = session_payload(session)["age"]["knots"]
    assert (knots["select_available"], knots["select_reason"]) == (
        False,
        "Shrinkage cannot be combined with shaped ranges; undo the ranges of 'age' first.",
    )
    # A B-spline takes the range: the two changes refit as one.
    session.stage_structural("basis", "age", {"kind": "bs"})
    session.refit_pending()
    spec = session.model._specs["age"]
    assert _spline_kind_name(spec) == "bs"
    assert [(r.lo, r.hi, r.degree) for r in spec.polynomial_ranges] == [(40.0, 60.0, 1)]


@pytest.mark.parametrize(
    ("term", "shape"),
    [
        ("age", {"lo": 50.0, "hi": 70.0, "degree": 1}),
        ("band", {"lo": "B4", "hi": "B7", "degree": 1}),
    ],
)
def test_shrinkage_waiting_holds_a_new_range_as_shrinkage_in_force_does(book, term, shape):
    """The range is drawn on the term as its waiting changes leave it, so the refit never drops
    the waiting shrinkage."""
    session = _session(book)
    session.stage_structural("basis", term, {"select": True})
    sentence = (
        "Shrinkage cannot be combined with shaped ranges, and a waiting change turns it on for "
        f"{term!r}; turn Shrink off first."
    )
    assert session_payload(session)[term]["shape"]["available"] is False
    assert session_payload(session)[term]["shape"]["reason"] == sentence
    with pytest.raises(EditorValueError) as refused:
        session.stage_structural("shape", term, shape)
    assert str(refused.value) == sentence
    assert [step.operation for step in session.pending] == ["basis"]
    session.refit_pending()
    assert _basis(session.model, term)[1] is True


@pytest.mark.parametrize(
    ("declared", "change"),
    [
        (Spline(kind="ps", n_knots=6, select=True), {"select": False}),
        (Spline(kind="cr_cardinal", n_knots=6), {"kind": "cr"}),
    ],
    ids=["shrink-off", "cardinal-to-cr"],
)
def test_a_waiting_basis_change_that_allows_ranges_takes_a_range_before_the_refit(declared, change):
    """The fitted spline refuses ranges; the waiting one takes them, and both refit as one."""
    X, y, w = _book(n=4000)
    model = _declared(age=declared).fit(X, y, sample_weight=w)
    session = EditorSession.from_model(model, train_data=(X, y, w))
    assert session_payload(session)["age"]["shape"]["available"] is False
    session.stage_structural("basis", "age", change)
    assert session_payload(session)["age"]["shape"]["available"] is True
    session.stage_structural("shape", "age", {"lo": 50.0, "hi": 70.0, "degree": 1})
    session.refit_pending()
    spec = session.model._specs["age"]
    assert not spec.select
    assert [(r.lo, r.hi, r.degree) for r in spec.polynomial_ranges] == [(50.0, 70.0, 1)]


def test_shrink_off_is_refused_where_the_lambda_policy_sets_the_shrinkage_penalty():
    """Without shrinkage the term has no "null" penalty for its policy to set."""
    X, y, w = _book(n=4000)
    age = Spline(kind="ps", n_knots=6, select=True, lambda_policy={"null": LambdaPolicy.fixed(1.0)})
    model = _declared(age=age).fit_reml(X, y, sample_weight=w)
    session = EditorSession.from_model(model, train_data=(X, y, w))
    sentence = (
        "The lambda_policy of 'age' sets the shrinkage penalty (\"null\"), which it has only "
        "with Shrink on; change lambda_policy in code to turn Shrink off."
    )
    knots = session_payload(session)["age"]["knots"]
    assert (knots["select_available"], knots["select_reason"]) == (False, sentence)
    assert _refused(session, "age", {"select": False}) == sentence
    assert session.pending == []


def test_a_natural_spline_refuses_uneven_knots_and_shrinkage_and_takes_even_knots_only(book):
    session = _session(book)
    session.stage_structural("knots", "age", {"count": 6, "strategy": "quantile"})
    assert _refused(session, "age", {"kind": "ns"}) == (
        "A natural spline's penalty needs evenly spaced knots, and the knots of 'age' are not "
        "evenly spaced; place them by even spacing first, or choose another kind."
    )
    session.pending.clear()
    session.stage_structural("basis", "age", {"kind": "ns"})
    shrink = (
        "A natural spline cannot take shrinkage. To shrink 'age', choose another kind; to make "
        "it a natural spline, turn Shrink off first."
    )
    assert _refused(session, "age", {"select": True}) == shrink
    knots = session_payload(session)["age"]["knots"]
    assert (knots["select_available"], knots["select_reason"]) == (False, shrink)
    # The Knots tool follows the waiting kind: a natural spline takes evenly spaced knots only.
    assert knots["even_only"].startswith("'age' is a natural spline")
    session.pending.clear()
    session.replace_with_basis("age", {"select": True})
    assert _refused(session, "age", {"kind": "ns"}) == shrink


def test_a_p_spline_switched_from_uneven_knots_takes_the_general_difference_penalty(book):
    session = _session(book)
    placed = session.stage_structural("knots", "age", {"count": 6, "strategy": "quantile"})
    session.stage_structural("basis", "age", {"kind": "ps"})
    session.refit_pending()
    spec = session.model._specs["age"]
    assert (_spline_kind_name(spec), spec._knot_strategy_actual) == ("ps", "quantile")
    np.testing.assert_array_equal(spec.fitted_base_knots, placed.metadata["positions"])
    general = _general_difference_penalty(spec._knots, spec.degree, 2)[0]
    np.testing.assert_array_equal(spec._build_penalty(), general)


def test_a_penalty_order_above_the_degree_holds_its_kind_and_refuses_shrinkage():
    X, y, w = _book(n=3000)
    model = _declared(age=Spline(kind="ps", n_knots=5, m=4)).fit(X, y, sample_weight=w)
    session = EditorSession.from_model(model, train_data=(X, y, w))
    for kind, name in (("bs", "B-spline"), ("cr", "cubic regression spline")):
        assert _refused(session, "age", {"kind": kind}) == (
            f"A {name}'s penalty needs a penalty order m no higher than its degree, 3, and "
            "'age' has m=4; choose a P-spline or a natural spline, or lower m in code."
        )
    shrink = (
        "Shrinkage on a P-spline needs a penalty order m of 2 or less, and 'age' has m=4; "
        "choose a cubic regression spline, or change m in code."
    )
    assert _refused(session, "age", {"select": True}) == shrink
    assert session_payload(session)["age"]["knots"]["select_reason"] == shrink
    session.replace_with_basis("age", {"kind": "ns"})
    assert _spline_kind_name(session.model._specs["age"]) == "ns"


def test_a_shape_constraint_holds_the_natural_spline_and_shrinkage_off():
    X, y, w = _book(n=3000)
    age = Spline(kind="cr", n_knots=5, constraint=Constraint.fit.decreasing)
    model = _declared(age=age).fit(X, y, sample_weight=w)
    session = EditorSession.from_model(model, train_data=(X, y, w))
    assert _refused(session, "age", {"kind": "ns"}) == (
        "A natural spline takes no shape constraint, and 'age' has one; choose another kind, "
        "or remove the constraint in code."
    )
    assert _refused(session, "age", {"select": True}) == (
        "Shrinkage cannot be combined with a shape constraint the fit enforces, which 'age' "
        "has; leave Shrink off, or apply the constraint after the fit (Constraint.postfit) in "
        "code."
    )
    # Another kind keeps the constraint, mapped back to its public token.
    session.replace_with_basis("age", {"kind": "bs"})
    spec = session.model._specs["age"]
    assert (_spline_kind_name(spec), spec.constraint_kind, spec.constraint_mode) == (
        "bs",
        "decreasing",
        "fit",
    )


def test_a_level_change_waiting_on_an_ordered_term_holds_its_basis(book):
    session = _session(book)
    session.stage_structural("collapse", "band", {"levels": ["B6", "B7"]})
    sentence = "A waiting change on 'band' changes its levels; refit it before changing the basis."
    assert _refused(session, "band", {"kind": "cr"}) == sentence
    knots = session_payload(session)["band"]["knots"]
    assert (knots["select_available"], knots["select_reason"]) == (False, sentence)


def test_a_term_used_by_an_interaction_keeps_its_basis():
    X, y, w = _book(n=3000)
    model = SuperGLM(
        family="poisson",
        features={"age": Spline(kind="cr", n_knots=5), "area": Categorical()},
        interactions=[("age", "area")],
        spline_penalty=10.0,
    ).fit(X, y, sample_weight=w)
    session = EditorSession.from_model(model, train_data=(X, y, w))
    knots = session_payload(session)["age"]["knots"]
    assert (knots["kind"], knots["kinds"], knots["select_available"]) == (None, [], False)
    assert _refused(session, "age", {"kind": "ps"}).startswith(
        "Cannot change the basis for term 'age' because it is used by interaction(s): "
    )


def test_a_cardinal_spline_is_named_not_offered_and_still_takes_shrinkage():
    X, y, w = _book(n=3000)
    model = _declared(age=Spline(kind="cr_cardinal", n_knots=5)).fit(X, y, sample_weight=w)
    session = EditorSession.from_model(model, train_data=(X, y, w))
    knots = session_payload(session)["age"]["knots"]
    assert (knots["kind"], knots["kinds"]) == ("cr_cardinal", ["ps", "bs", "cr", "ns"])
    session.replace_with_basis("age", {"select": True})
    assert _basis(session.model, "age") == ("cr_cardinal", True)


@pytest.mark.parametrize(
    ("term", "params", "basis"),
    [
        ("age", {"kind": "ps"}, {"kind": "ps", "select": False}),
        ("age", {"select": True}, {"kind": "cr", "select": True}),
        ("band", {"kind": "cr"}, {"kind": "cr", "select": False}),
        ("band", {"select": True}, {"kind": "ps", "select": True}),
    ],
)
def test_the_structure_export_records_the_basis_and_applies_it_to_the_declaration(
    book, term, params, basis
):
    model, X, y, w = book
    session = _session(book)
    session.replace_with_basis(term, params)
    exported = json.loads(session.export_structure())
    assert exported["features"][term]["basis"] == basis
    applied = read_structure(exported).apply(_declared()).fit(X, y, sample_weight=w)
    assert _basis(applied, term) == (basis["kind"], basis["select"])
    np.testing.assert_array_equal(applied.predict(X), session.model.predict(X))
    # The code's own basis is not recorded.
    assert "basis" not in json.loads(_session(book).export_structure())["features"][term]


def test_a_p_spline_shaped_after_its_kind_changed_keeps_the_record_of_its_basis(book):
    """A shaped range makes a P-spline a B-spline; the file must say so, or apply keeps cr."""
    model, X, y, w = book
    session = _session(book)
    session.replace_with_basis("age", {"kind": "ps"})
    session.stage_structural("shape", "age", {"lo": 40.0, "hi": 60.0, "degree": 1})
    assert session_payload(session)["age"]["pending"]["basis"] == {"kind": "bs", "select": False}
    session.refit_pending()
    exported = json.loads(session.export_structure())
    assert exported["features"]["age"]["basis"] == {"kind": "bs", "select": False}
    applied = read_structure(exported).apply(_declared(), X=X).fit(X, y, sample_weight=w)
    assert _spline_kind_name(applied._specs["age"]) == "bs"
    np.testing.assert_array_equal(applied.predict(X), session.model.predict(X))


def test_a_cardinal_spline_made_cubic_regression_takes_ranges_through_a_structure_file():
    X, y, w = _book(n=3000)

    def declared():
        return _declared(age=Spline(kind="cr_cardinal", n_knots=5))

    model = declared().fit(X, y, sample_weight=w)
    session = EditorSession.from_model(model, train_data=(X, y, w))
    session.replace_with_basis("age", {"kind": "cr"})
    session.replace_with_shaped_range("age", lo=40.0, hi=60.0, degree=1)
    exported = json.loads(session.export_structure())
    applied = read_structure(exported).apply(declared(), X=X).fit(X, y, sample_weight=w)
    assert _spline_kind_name(applied._specs["age"]) == "cr"
    np.testing.assert_array_equal(applied.predict(X), session.model.predict(X))


def test_a_p_spline_or_b_spline_takes_the_degree_declared_in_code():
    """bs(degree=2) made cr is cubic; made ps again it is quadratic, as the file applies it."""
    X, y, w = _book(n=3000)

    def declared():
        return _declared(age=Spline(kind="bs", degree=2, n_knots=5))

    model = declared().fit(X, y, sample_weight=w)
    session = EditorSession.from_model(model, train_data=(X, y, w))
    session.stage_structural("basis", "age", {"kind": "cr"})
    session.stage_structural("basis", "age", {"kind": "ps"})
    session.refit_pending()
    spec = session.model._specs["age"]
    assert (_spline_kind_name(spec), spec.degree) == ("ps", 2)
    exported = json.loads(session.export_structure())
    applied = read_structure(exported).apply(declared()).fit(X, y, sample_weight=w)
    np.testing.assert_array_equal(applied.predict(X), session.model.predict(X))


def test_the_widget_stages_a_basis_change_and_refits_one_at_once(book):
    session = _session(book)
    widget = session.widget()
    try:
        staged = _post_json(
            f"{widget.url}/stage",
            {"operation": "basis", "term": "age", "params": {"kind": "bs"}},
        )
        assert staged["state"]["terms"]["age"]["pending"]["basis"] == {
            "kind": "bs",
            "select": False,
        }
        assert staged["state"]["pending"][0]["label"] == "kind bs in age"
        session.pending.clear()
        refit = _post_refit_at_once(widget, "basis", "band", {"select": True})
        assert refit["state"]["terms"]["band"]["knots"]["select"] is True
        assert _basis(session.model, "band") == ("ps", True)
        with pytest.raises(urllib.error.HTTPError) as refused:
            _post_refit_at_once(widget, "basis", "age", {"kind": "cr"})
        assert json.loads(refused.value.read().decode("utf-8"))["error"] == (
            "'age' is already a cubic regression spline."
        )
    finally:
        widget.close()
    session.undo()
    assert _basis(session.model, "band") == ("ps", False)


def test_rebased_spline_keeps_every_rule():
    from superglm.features.constraint import rules_of
    from superglm.features.rebuild import rebased_spline

    C = Constraint.fit
    rules = C.increasing & C.concave.above(30) & C.max_step(0.2)
    source = Spline(kind="ps", k=12, constraint=rules)
    rebased = rebased_spline(source, kind="bs", select=False)
    assert rebased.constraint_rules == source.constraint_rules == rules
    assert (rebased.constraint_kind, rebased.constraint_mode) == (rules.describe(), "fit")
    # A single rule, stretched or not, passes through as the bare rule.
    for single in (C.decreasing, C.decreasing.below(40), Constraint.postfit.convex):
        again = rebased_spline(Spline(kind="ps", k=12, constraint=single), kind="bs", select=False)
        assert rules_of(again).rules == (single,)
    assert (
        len(rebased_spline(Spline(kind="ps", k=12), kind="bs", select=False).constraint_rules) == 0
    )


def _offset_book(n: int = 800):
    import pandas as pd

    rng = np.random.default_rng(42)
    x = rng.uniform(0, 1, n)
    area = rng.choice(["a", "b", "c"], size=n)
    offset = x**2 + (area == "c") * 0.5
    y = rng.gamma(8, np.exp(0.3 * x + 0.35 * offset) / 8)
    X = pd.DataFrame({"x": x, "area": area})
    return X, y, offset


def test_offset_smooth_refit_after_turning_off_shrink_computes_shape_support_and_weights():
    """Turning Shrink off on ``offset_smooth`` and refitting builds ``shape_support`` from offset."""
    import superglm as sg

    X, y, offset = _offset_book()
    X_copy = X.assign(o=offset)

    model = sg.SuperGLM(
        family="gamma",
        terms=[sg.s("x", k=5), sg.offset_smooth(k=7)],
    ).fit(X, y, offset=offset)
    ref = sg.SuperGLM(
        family="gamma",
        terms=[sg.s("x", k=5), sg.s("o", k=7, select=True)],
    ).fit(X_copy, y, offset=offset)

    session = EditorSession.from_model(model, train_data=(X, y, None, offset))
    ref_session = EditorSession.from_model(ref, train_data=(X_copy, y, None, offset))
    np.testing.assert_allclose(session.terms[sg.OFFSET].weights, ref_session.terms["o"].weights)

    session.stage_structural("basis", sg.OFFSET, {"select": False})
    session.refit_pending()
    ref_session.stage_structural("basis", "o", {"select": False})
    ref_session.refit_pending()

    assert session.model._specs[sg.OFFSET].select is False
    assert (
        session.terms[sg.OFFSET].metadata["shape_support"]
        == ref_session.terms["o"].metadata["shape_support"]
    )
    assert session.terms[sg.OFFSET].metadata["shape_support"] is not None
    assert session_payload(session)[sg.OFFSET]["shape"]["available"] is True
    np.testing.assert_allclose(
        session.model.predict(X, offset=offset),
        ref_session.model.predict(X_copy, offset=offset),
        rtol=1e-9,
    )

    # Changing basis kind and knots on OFFSET also refits and exports cleanly.
    session.stage_structural("basis", sg.OFFSET, {"kind": "ps"})
    session.stage_structural("knots", sg.OFFSET, {"count": 4, "strategy": "quantile"})
    session.refit_pending()
    assert _basis(session.model, sg.OFFSET) == ("ps", False)
    ns: dict[str, object] = {"X": X, "y": y, "offset": offset}
    exec(session.export_python(), ns)
    np.testing.assert_allclose(
        ns["model"].predict(X, offset=offset),  # type: ignore[union-attr]
        session.model.predict(X, offset=offset),
        rtol=1e-9,
    )


def test_offset_smooth_accepts_shaped_range_and_rules_after_turning_off_shrink():
    """After turning Shrink off on ``offset_smooth``, shaped ranges and rules refit and export."""
    import superglm as sg

    X, y, offset = _offset_book()
    X_copy = X.assign(o=offset)
    model = sg.SuperGLM(
        family="gamma",
        terms=[sg.s("x", k=5), sg.offset_smooth(k=7)],
    ).fit(X, y, offset=offset)

    # Shaped range on OFFSET after turning off Shrink.
    s_shape = EditorSession.from_model(model, train_data=(X, y, None, offset))
    s_shape.stage_structural("basis", sg.OFFSET, {"select": False})
    s_shape.refit_pending()
    s_shape.stage_structural("shape", sg.OFFSET, {"lo": 0.2, "hi": 0.8, "degree": 1})
    s_shape.refit_pending()
    assert len(session_payload(s_shape)[sg.OFFSET]["shape"]["ranges"]) == 1
    ns: dict[str, object] = {"X": X, "y": y, "offset": offset}
    exec(s_shape.export_python(), ns)
    np.testing.assert_allclose(
        ns["model"].predict(X, offset=offset),  # type: ignore[union-attr]
        s_shape.model.predict(X, offset=offset),
        rtol=1e-9,
    )

    # Monotonicity rule on OFFSET staged together with turning off Shrink.
    ref = sg.SuperGLM(
        family="gamma",
        terms=[sg.s("x", k=5), sg.s("o", k=7, select=True)],
    ).fit(X_copy, y, offset=offset)
    s_rules = EditorSession.from_model(model, train_data=(X, y, None, offset))
    ref_rules = EditorSession.from_model(ref, train_data=(X_copy, y, None, offset))
    rule_params = {"rules": [{"kind": "increasing", "lo": None, "hi": None}], "points": []}
    s_rules.stage_structural("basis", sg.OFFSET, {"select": False})
    s_rules.stage_structural("rules", sg.OFFSET, rule_params)
    s_rules.refit_pending()
    ref_rules.stage_structural("basis", "o", {"select": False})
    ref_rules.stage_structural("rules", "o", rule_params)
    ref_rules.refit_pending()
    assert session_payload(s_rules)[sg.OFFSET]["rule_tools"]["available"] is True
    np.testing.assert_allclose(
        s_rules.model.predict(X, offset=offset),
        ref_rules.model.predict(X_copy, offset=offset),
        rtol=1e-9,
    )


def test_offset_spline_without_shrink_opens_with_offset_and_refuses_missing_offset():
    """Opening a model reading ``OFFSET`` with ``train_data`` needs its offset and refuses its absence."""
    import superglm as sg

    X, y, offset = _offset_book()
    X_copy = X.assign(o=offset)
    model = sg.SuperGLM(
        family="gamma",
        features={"x": sg.Spline(k=5), sg.OFFSET: sg.Spline(k=7, select=False)},
    ).fit(X, y, offset=offset)
    ref = sg.SuperGLM(
        family="gamma",
        features={"x": sg.Spline(k=5), "o": sg.Spline(k=7, select=False)},
    ).fit(X_copy, y, offset=offset)

    with_offset = EditorSession.from_model(model, train_data=(X, y, None, offset))
    ref_session = EditorSession.from_model(ref, train_data=(X_copy, y, None, offset))
    assert (
        with_offset.terms[sg.OFFSET].metadata["shape_support"]
        == ref_session.terms["o"].metadata["shape_support"]
    )
    np.testing.assert_allclose(with_offset.terms[sg.OFFSET].weights, ref_session.terms["o"].weights)

    with pytest.raises(EditorValueError, match=r"train_data=\(X, y, sample_weight, offset\)"):
        EditorSession.from_model(model, train_data=(X, y))


def test_free_level_comparison_reads_offset_column_from_train_data_offset():
    """``free_level_comparison`` resolves ``OFFSET`` from ``train_data.offset``."""
    import pandas as pd

    import superglm as sg
    from superglm.editor.free_levels import free_level_comparison

    rng = np.random.default_rng(7)
    n = 600
    x = rng.uniform(0, 1, n)
    levels = [0.0, 0.3, 0.7, 1.1, 1.5]
    offset = rng.choice(levels, size=n)
    y = rng.gamma(8, np.exp(0.3 * x + 0.4 * offset) / 8)
    X = pd.DataFrame({"x": x})
    X_copy = X.assign(o=offset)

    ordered = sg.OrderedCategorical(order=levels, basis=sg.Spline(kind="cr", n_knots=4))
    model = sg.SuperGLM(
        family="gamma",
        features={"x": sg.Spline(k=5), sg.OFFSET: ordered},
    ).fit(X, y, offset=offset)
    ref = sg.SuperGLM(
        family="gamma",
        features={"x": sg.Spline(k=5), "o": ordered},
    ).fit(X_copy, y, offset=offset)

    session = EditorSession.from_model(model, train_data=(X, y, None, offset))
    ref_session = EditorSession.from_model(ref, train_data=(X_copy, y, None, offset))
    payload = free_level_comparison(session, sg.OFFSET)
    ref_payload = free_level_comparison(ref_session, "o")
    assert payload["levels"] == ref_payload["levels"]
    np.testing.assert_allclose(payload["y"], ref_payload["y"], rtol=1e-9)


def test_interaction_view_reads_offset_column_when_offset_is_not_in_opened_terms():
    """``interaction_views`` reads ``OFFSET`` from ``train_data.offset`` when it is not opened."""
    import superglm as sg
    from superglm.editor.interaction_view import interaction_views

    X, y, offset = _offset_book()
    X_copy = X.assign(o=offset)
    model = sg.SuperGLM(
        family="gamma",
        features={"area": sg.Categorical(), sg.OFFSET: sg.Spline(k=6, select=True)},
        interactions=[("area", sg.OFFSET)],
    ).fit(X, y, offset=offset)
    ref = sg.SuperGLM(
        family="gamma",
        features={"area": sg.Categorical(), "o": sg.Spline(k=6, select=True)},
        interactions=[("area", "o")],
    ).fit(X_copy, y, offset=offset)

    session = EditorSession.from_model(model, terms=["area"], train_data=(X, y, None, offset))
    ref_session = EditorSession.from_model(
        ref, terms=["area"], train_data=(X_copy, y, None, offset)
    )
    views = interaction_views(session)
    ref_views = interaction_views(ref_session)
    assert len(views) == len(ref_views) == 1
    np.testing.assert_allclose(
        views[f"{sg.OFFSET}:area"]["x"],
        ref_views["o:area"]["x"],
        rtol=1e-9,
    )


def test_refit_pending_with_override_offset_updates_exposure_shape_support_and_undo_redo():
    """Refitting with an override ``offset=`` updates weights, ``shape_support``, and undo/redo."""
    import superglm as sg

    X, y, offset = _offset_book()
    shifted = offset + 3.0
    model = sg.SuperGLM(
        family="gamma",
        terms=[sg.s("x", k=5), sg.offset_smooth(k=7)],
    ).fit(X, y, offset=offset)

    session = EditorSession.from_model(model, train_data=(X, y, None, offset))
    orig_weights = session.terms[sg.OFFSET].weights.copy()

    session.stage_structural("basis", sg.OFFSET, {"select": False})
    session.refit_pending(offset=shifted)

    X_shifted = X.assign(o=shifted)
    ref = sg.SuperGLM(
        family="gamma",
        terms=[sg.s("x", k=5), sg.s("o", k=7, select=False)],
    ).fit(X_shifted, y, offset=shifted)
    ref_session = EditorSession.from_model(ref, train_data=(X_shifted, y, None, shifted))

    np.testing.assert_allclose(session.terms[sg.OFFSET].weights, ref_session.terms["o"].weights)
    assert (
        session.terms[sg.OFFSET].metadata["shape_support"]
        == ref_session.terms["o"].metadata["shape_support"]
    )
    np.testing.assert_array_equal(session._evaluation_data["train"].offset, shifted)

    # Undo restores the original training offset and exposure weights.
    session.undo()
    np.testing.assert_array_equal(session._evaluation_data["train"].offset, offset)
    np.testing.assert_allclose(session.terms[sg.OFFSET].weights, orig_weights)

    # Redo restores the override offset, exposure weights, and shape_support.
    session.redo()
    np.testing.assert_array_equal(session._evaluation_data["train"].offset, shifted)
    np.testing.assert_allclose(session.terms[sg.OFFSET].weights, ref_session.terms["o"].weights)
    assert (
        session.terms[sg.OFFSET].metadata["shape_support"]
        == ref_session.terms["o"].metadata["shape_support"]
    )


def test_widget_refit_share_passes_base_offset_for_edited_offset_smooth():
    """Widget's Refit offsets share calculation passes ``offset`` when ``OFFSET`` is edited."""
    import superglm as sg
    from superglm.editor.widget import _refit_share

    X, y, offset = _offset_book()
    X_copy = X.assign(o=offset)
    model = sg.SuperGLM(
        family="gamma",
        terms=[sg.s("x", k=5), sg.offset_smooth(k=7)],
    ).fit(X, y, offset=offset)
    ref = sg.SuperGLM(
        family="gamma",
        terms=[sg.s("x", k=5), sg.s("o", k=7, select=True)],
    ).fit(X_copy, y, offset=offset)

    session = EditorSession.from_model(model, train_data=(X, y, None, offset))
    ref_session = EditorSession.from_model(ref, train_data=(X_copy, y, None, offset))
    session.select_x(sg.OFFSET, 0.2, 0.8).shift(sg.OFFSET, 0.15)
    ref_session.select_x("o", 0.2, 0.8).shift("o", 0.15)

    refit_model = session.refit_with_edited_offset(terms=[sg.OFFSET], method="fit")
    ref_refit = ref_session.refit_with_edited_offset(terms=["o"], method="fit")
    share = _refit_share(session, refit_model, [sg.OFFSET])
    ref_share = _refit_share(ref_session, ref_refit, ["o"])
    assert share is not None and ref_share is not None
    assert share["n_rows"] == ref_share["n_rows"] == len(X)
    assert share["share"] == pytest.approx(ref_share["share"], rel=1e-9)
    assert share["se"] == pytest.approx(ref_share["se"], rel=1e-9)


def test_open_refuses_explicit_train_data_missing_fitted_spline_column():
    """Explicit ``train_data`` missing a fitted term's column is refused with EditorValueError."""
    import superglm as sg

    X, y, _ = _offset_book(n=400)
    model = sg.SuperGLM(family="gamma", terms=[sg.s("x", k=5), sg.cat("area")]).fit(X, y)
    renamed = X.rename(columns={"x": "z"})
    with pytest.raises(EditorValueError, match=r"missing column\(s\).*'x'"):
        EditorSession.from_model(model, train_data=(renamed, y))


def test_open_refuses_caller_supplied_reserved_offset_column_in_train_data():
    """A caller frame carrying the reserved ``'(offset)'`` column is refused on open."""
    import superglm as sg

    X, y, offset = _offset_book(n=400)
    model = sg.SuperGLM(
        family="gamma",
        terms=[sg.s("x", k=5), sg.offset_smooth(k=7)],
    ).fit(X, y, offset=offset)
    with_reserved = X.assign(**{sg.OFFSET: offset})
    with pytest.raises(EditorValueError, match=r"already has a column named '\(offset\)'"):
        EditorSession.from_model(model, train_data=(with_reserved, y))
    with pytest.raises(EditorValueError, match=r"already has a column named '\(offset\)'"):
        EditorSession.from_model(model, train_data=(with_reserved, y, None, offset))


def test_ungroup_after_refit_with_override_offset_refits_on_override_offset():
    """Ungrouping does not reuse a pre-collapse model fitted on a different training offset."""
    import superglm as sg

    X, y, offset = _offset_book(n=400)
    shifted = offset + 3.0
    model = sg.SuperGLM(
        family="gamma",
        terms=[sg.cat("area", base="a"), sg.offset_smooth(k=7)],
    ).fit(X, y, offset=offset)

    session = EditorSession.from_model(model, train_data=(X, y, None, offset))
    session.select_levels("area", ["b", "c"])
    session.stage_structural("collapse", "area", {"levels": ["b", "c"]})
    session.refit_pending(offset=shifted, method="fit")
    session.select_levels("area", ["b", "c"])
    session.replace_with_ungrouped_levels("area", method="fit")

    expected = sg.SuperGLM(
        family="gamma",
        terms=[sg.cat("area", base="a"), sg.offset_smooth(k=7)],
    ).fit(X, y, offset=shifted)
    np.testing.assert_allclose(
        session.model.predict(X, offset=shifted),
        expected.predict(X, offset=shifted),
        rtol=1e-7,
    )
    assert float(np.sum(session.terms[sg.OFFSET].weights)) == pytest.approx(float(len(X)))


def test_open_validates_all_model_columns_even_when_terms_is_subset():
    """Opening with a subset of ``terms`` still refuses ``train_data`` missing other fitted columns."""
    import superglm as sg

    X, y, _ = _offset_book(n=400)
    model = sg.SuperGLM(family="gamma", terms=[sg.cat("area"), sg.s("x", k=5)]).fit(X, y)
    with pytest.raises(EditorValueError, match=r"missing column\(s\).*'x'"):
        EditorSession.from_model(model, terms=["area"], train_data=(X[["area"]], y))


@pytest.mark.parametrize("when", ["before_collapse", "between_collapse_and_ungroup"])
def test_pre_collapse_reuse_refuses_in_place_mutated_training_offset(when):
    """In-place mutation of ``train_data.offset`` disables pre-collapse model reuse."""
    import superglm as sg

    X, y, base_offset = _offset_book(n=400)
    offset = base_offset.copy()
    model = sg.SuperGLM(
        family="gamma",
        terms=[sg.cat("area", base="a"), sg.offset_smooth(k=7)],
    ).fit(X, y, offset=offset)

    session = EditorSession.from_model(model, train_data=(X, y, None, offset))
    if when == "before_collapse":
        offset += 3.0
    session.select_levels("area", ["b", "c"])
    session.replace_with_collapsed_levels("area", method="fit")
    if when == "between_collapse_and_ungroup":
        offset += 3.0
    session.select_levels("area", ["b", "c"])
    session.replace_with_ungrouped_levels("area", method="fit")

    expected = sg.SuperGLM(
        family="gamma",
        terms=[sg.cat("area", base="a"), sg.offset_smooth(k=7)],
    ).fit(X, y, offset=offset)
    np.testing.assert_allclose(
        session.model.predict(X, offset=offset),
        expected.predict(X, offset=offset),
        rtol=1e-7,
    )
    assert float(np.sum(session.terms[sg.OFFSET].weights)) == pytest.approx(float(len(X)))


def test_revert_to_reference_model_restores_initial_training_dataset():
    """``revert_to_reference_model`` restores the opened training dataset (explicit and retained)."""
    import superglm as sg

    X, y, offset = _offset_book(n=400)
    shifted = offset + 3.0
    model = sg.SuperGLM(
        family="gamma",
        terms=[sg.cat("area", base="a"), sg.offset_smooth(k=7)],
    ).fit(X, y, offset=offset)

    # Explicit train_data: collapse -> refit(o+3) -> revert restores o and exposure.
    session = EditorSession.from_model(model, train_data=(X, y, None, offset))
    orig_weights = session.terms[sg.OFFSET].weights.copy()
    session.stage_structural("collapse", "area", {"levels": ["b", "c"]})
    session.refit_pending(offset=shifted, method="fit")
    session.revert_to_reference_model()

    np.testing.assert_array_equal(session._evaluation_data["train"].offset, offset)
    np.testing.assert_allclose(session.terms[sg.OFFSET].weights, orig_weights)
    assert float(np.sum(session.terms[sg.OFFSET].weights)) == pytest.approx(float(len(X)))
    session.select_levels("area", ["b", "c"])
    session.replace_with_collapsed_levels("area", method="fit")
    session.select_levels("area", ["b", "c"])
    session.replace_with_ungrouped_levels("area", method="fit")
    np.testing.assert_allclose(
        session.model.predict(X, offset=offset),
        model.predict(X, offset=offset),
        rtol=1e-7,
    )

    # Retained fit data (no explicit train_data): refit(o+3) -> revert removes override train_data.
    retained = EditorSession.from_model(model)
    retained_weights = retained.terms[sg.OFFSET].weights.copy()
    retained.stage_structural("basis", sg.OFFSET, {"select": False})
    retained.refit_pending(offset=shifted, method="fit")
    assert "train" in retained._evaluation_data
    retained.revert_to_reference_model()
    assert retained._evaluation_data.get("train") is None
    np.testing.assert_allclose(retained.terms[sg.OFFSET].weights, retained_weights)


def test_warm_widget_metrics_recompute_original_after_override_offset_and_undo():
    """Warm widget metrics invalidate cached ``original`` train scores when train data changes."""
    import superglm as sg

    X, y, offset = _offset_book(n=400)
    shifted = offset + 3.0
    model = sg.SuperGLM(
        family="gamma",
        terms=[sg.s("x", k=5), sg.offset_smooth(k=7)],
    ).fit(X, y, offset=offset)

    session = EditorSession.from_model(model, train_data=(X, y, None, offset))
    warm = session.widget()
    try:
        # Warm the original train metrics cache before refitting with an override offset.
        before = warm._metrics("deviance", dataset="train")
        assert before["original"] is not None

        session.stage_structural("basis", sg.OFFSET, {"select": False})
        session.refit_pending(offset=shifted, method="fit")

        warm_after = warm._metrics("deviance", dataset="train")
        fresh_after = session.widget()
        try:
            expected_after = fresh_after._metrics("deviance", dataset="train")
        finally:
            fresh_after.close()
        assert warm_after["original"] == pytest.approx(expected_after["original"], rel=1e-12)
        assert warm_after["delta"] == pytest.approx(expected_after["delta"], rel=1e-12)

        session.undo()
        warm_undone = warm._metrics("deviance", dataset="train")
        fresh_undone = session.widget()
        try:
            expected_undone = fresh_undone._metrics("deviance", dataset="train")
        finally:
            fresh_undone.close()
        assert warm_undone["original"] == pytest.approx(expected_undone["original"], rel=1e-12)
        assert warm_undone["delta"] == pytest.approx(expected_undone["delta"], rel=1e-12)
    finally:
        warm.close()


def test_reprofile_distribution_carries_override_offset_into_session_state():
    """``reprofile_distribution(..., offset=...)`` updates session train data and exposure."""
    import pandas as pd

    import superglm as sg

    rng = np.random.default_rng(11)
    n = 400
    x = rng.uniform(0, 1, n)
    offset = x**2 - 0.5
    shifted = offset + 3.0
    mu = np.exp(0.3 * x + 0.4 * offset)
    theta_true = 2.0
    y = rng.poisson(rng.gamma(theta_true, mu / theta_true)).astype(float)
    X = pd.DataFrame({"x": x})

    model = sg.SuperGLM(
        family=sg.NegativeBinomial(theta=2.0),
        terms=[sg.s("x", k=5), sg.offset_smooth(k=7)],
    ).fit(X, y, offset=offset)

    session = EditorSession.from_model(model, train_data=(X, y, None, offset))
    session.reprofile_distribution(
        "theta",
        offset=shifted,
        fit_mode="fit",
        theta_bounds=(0.5, 10.0),
        xatol=0.2,
    )
    np.testing.assert_array_equal(session._evaluation_data["train"].offset, shifted)
    assert float(np.sum(session.terms[sg.OFFSET].weights)) == pytest.approx(float(len(X)))

    # A subsequent structural refit uses the override offset carried by the session.
    session.stage_structural("basis", sg.OFFSET, {"select": False})
    session.refit_pending(method="fit")
    np.testing.assert_array_equal(session._evaluation_data["train"].offset, shifted)
    assert float(np.sum(session.terms[sg.OFFSET].weights)) == pytest.approx(float(len(X)))


def test_warm_widget_metrics_recompute_after_in_place_offset_mutation():
    """Mutating ``train_data.offset`` in place invalidates warm widget ``original`` train metrics."""
    import superglm as sg

    X, y, base_offset = _offset_book(n=400)
    offset = base_offset.copy()
    model = sg.SuperGLM(
        family="gamma",
        terms=[sg.cat("area", base="a"), sg.offset_smooth(k=7)],
    ).fit(X, y, offset=offset)

    session = EditorSession.from_model(model, train_data=(X, y, None, offset))
    warm = session.widget()
    try:
        before = warm._metrics("deviance", dataset="train")
        assert before["original"] is not None

        offset += 3.0
        session.select_levels("area", ["b", "c"])
        session.replace_with_collapsed_levels("area", method="fit")
        session.select_levels("area", ["b", "c"])
        session.replace_with_ungrouped_levels("area", method="fit")

        warm_after = warm._metrics("deviance", dataset="train")
        fresh = session.widget()
        try:
            expected = fresh._metrics("deviance", dataset="train")
        finally:
            fresh.close()
        assert warm_after["original"] == pytest.approx(expected["original"], rel=1e-12)
        assert warm_after["delta"] == pytest.approx(expected["delta"], rel=1e-12)
    finally:
        warm.close()


def test_revert_and_redo_preserve_snapshotted_offset_after_in_place_mutation():
    """``revert_to_reference_model`` and ``redo`` restore snapshotted offsets, not mutated arrays."""
    import superglm as sg

    X, y, base_offset = _offset_book(n=400)
    offset = base_offset.copy()
    model = sg.SuperGLM(
        family="gamma",
        terms=[sg.cat("area", base="a"), sg.offset_smooth(k=7)],
    ).fit(X, y, offset=offset)

    session = EditorSession.from_model(model, train_data=(X, y, None, offset))
    offset += 3.0
    session.select_levels("area", ["b", "c"])
    session.replace_with_collapsed_levels("area", method="fit")
    session.select_levels("area", ["b", "c"])
    session.replace_with_ungrouped_levels("area", method="fit")

    session.revert_to_reference_model()
    np.testing.assert_array_equal(session._evaluation_data["train"].offset, base_offset)
    assert float(np.sum(session.terms[sg.OFFSET].weights)) == pytest.approx(float(len(X)))

    session.undo()
    np.testing.assert_array_equal(session._evaluation_data["train"].offset, base_offset + 3.0)
    assert float(np.sum(session.terms[sg.OFFSET].weights)) == pytest.approx(float(len(X)))

    session.redo()
    np.testing.assert_array_equal(session._evaluation_data["train"].offset, base_offset)
    assert float(np.sum(session.terms[sg.OFFSET].weights)) == pytest.approx(float(len(X)))


@pytest.mark.pins_behaviour
def test_revert_after_superlss_follows_new_training_rows_keeps_followed_split():
    """Pins that reverting after a ``SuperLSS`` follows new training rows keeps the followed split."""
    import pandas as pd

    import superglm as sg
    from superglm.editor.lss.availability import session_availability, session_refit_reason

    rng = np.random.default_rng(19)
    X1 = pd.DataFrame({"x": rng.uniform(0, 1, 100)})
    y1 = rng.gamma(6.0, np.exp(0.4 * X1["x"].to_numpy()) / 6.0)
    X2 = pd.DataFrame({"x": rng.uniform(0, 1, 150)})
    y2 = rng.gamma(6.0, np.exp(0.4 * X2["x"].to_numpy()) / 6.0)
    w2 = np.full(150, 1.5)

    family = sg.GammaLS()
    lss = sg.SuperLSS(family, family.mean(sg.s("x", k=5)), family.scale()).fit_reml(X1, y1)
    session = EditorSession.from_model(lss, train_data=(X1, y1))

    # Refit the model in place on 150 weighted rows (total weight 225) and let the session follow.
    lss.fit_reml(X2, y2, sample_weight=w2)
    with pytest.warns(UserWarning):
        session.select_x("mean:x", 0.2, 0.8).shift("mean:x", 0.1)
    assert float(np.sum(session.terms["mean:x"].weights)) == pytest.approx(225.0)

    session.revert_to_reference_model()
    assert float(np.sum(session.terms["mean:x"].weights)) == pytest.approx(225.0)
    assert session_refit_reason(session) is None
    assert "refit" not in session_availability(session)
    assert "final_fit" not in session_availability(session)
