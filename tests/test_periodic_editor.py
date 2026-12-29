"""Regression tests for closed curves in the browser editor (handles, edits, exposure, basis, knots)."""

import functools

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import OrderedCategorical, Spline, SuperGLM, collapse_levels
from superglm.editor import EditorSession
from superglm.editor.errors import EditorValueError
from superglm.editor.payloads import session_payload
from superglm.features.rebuild import respaced_spline
from tests.test_periodic_levels import MONTHS
from tests.test_periodic_readers import _counted_on, _rows, _same
from tests.test_periodic_spline import _book

pytestmark = pytest.mark.usefixtures("stub_editor_server")

MONTH = {
    "number": lambda: Spline(period=12),
    "a cut at 3": lambda: Spline(period=12, boundary=(3, 15), extrapolation="wrap"),
    "name": lambda: OrderedCategorical(order=MONTHS, basis=Spline(period=12)),
    "two ends": lambda: Spline(),
    "name, stated knots": lambda: OrderedCategorical(
        order=MONTHS, basis=Spline(period=12, knots=[1, 5, 9])
    ),
}


def _data(how):
    X, claims, _ = _book()
    column = X["month"].to_numpy()
    if how.startswith("name"):
        column = np.array(MONTHS)[column.astype(int) - 1]
    return pd.DataFrame({"x": column}), claims


@functools.cache
def _model(how):
    return SuperGLM(family="poisson", features={"x": MONTH[how]()}).fit_reml(*_data(how))


def _open(how, **settings):
    return EditorSession.from_model(_model(how), **settings)


def _change(session, at):
    """Return the log prediction change of the edited session model against the reference fit at ``at``."""
    rows = pd.DataFrame({"x": at})
    return np.log(session.to_model().predict(rows) / session.reference_model.predict(rows))


# -- Handles and hand edits ----------------------------------------------------------


@pytest.mark.parametrize(
    "how, at", [("number", range(1, 13)), ("a cut at 3", range(4, 16)), ("name", range(12))]
)
def test_a_handle_stands_at_each_knot_and_the_joins_at_the_upper_end(how, at):
    np.testing.assert_allclose(_open(how).control_points("x")["x"], list(at), atol=1e-12)


@pytest.mark.parametrize("handle", [0, 5, 11])
@pytest.mark.parametrize("how", ["number", "a cut at 3", "name"])
def test_a_moved_handle_leaves_the_curve_closed_and_the_model_as_drawn(how, handle):
    session = _open(how)
    before = session.terms["x"].edited_log_effect.copy()
    start = session.control_points("x")["log_effect"][handle]
    session.move_control_point("x", handle, start + 0.3)
    term = session.terms["x"]
    drawn = term.edited_log_effect - before
    assert np.max(np.abs(drawn)) == pytest.approx(
        0.2, abs=1e-3
    )  # Cubic B-spline peaks at 2/3 of the move.
    if how != "name":
        assert drawn[0] == pytest.approx(drawn[-1], abs=1e-12)
    if handle == 11:
        # Join handle peaks on December and moves January and November by about a sixth each.
        last, first = (drawn[-1], drawn[0]) if how == "name" else np.interp([12, 1], term.x, drawn)
        assert how == "a cut at 3" or (last > 0.19 and first > 0.04)
    got = _change(session, MONTHS if how == "name" else term.x)
    np.testing.assert_allclose(got - got[0], drawn - drawn[0], atol=1e-9)


def test_a_month_raised_by_hand_is_raised_alone():
    for month in MONTHS:
        session = _open("name")
        session.select_levels("x", [month]).shift("x", np.log(1.1))
        raised = np.where(np.array(MONTHS) == month, np.log(1.1), 0.0)
        np.testing.assert_allclose(_change(session, MONTHS), raised, atol=1e-6)


def test_december_grouped_with_january_is_the_model_written_in_code_and_comes_apart():
    session = _open("name")
    session.select_levels("x", ["Dec", "Jan"])
    session.replace_with_collapsed_levels("x", group_label="Winter")
    winter = collapse_levels(MONTHS, groups={"Winter": ["Dec", "Jan"]})
    term = OrderedCategorical(order=MONTHS, basis=Spline(period=12), grouping=winter)
    model = SuperGLM(family="poisson", features={"x": term}).fit_reml(*_data("name"))
    rows = pd.DataFrame({"x": MONTHS})
    np.testing.assert_allclose(session.to_model().predict(rows), model.predict(rows), rtol=1e-6)
    session.select_levels("x", ["Dec", "Jan"]).replace_with_ungrouped_levels("x")
    np.testing.assert_allclose(_change(session, MONTHS), 0.0, atol=1e-6)


# -- Browser payloads ----------------------------------------------------------------


@pytest.mark.parametrize("how", ["number", "a cut at 3", "name"])
def test_each_months_exposure_is_drawn_at_its_share(how):
    drawn = session_payload(_open(how))["x"]["exposure"]
    x, y = np.array(drawn["x"]), np.array(drawn["y"])
    share = np.bincount(_book()[0]["month"].astype(int))[1:] / len(_book()[0])
    if drawn["kind"] == "density":
        months = np.arange(1, 13) if how == "number" else [13, 14, 15, *range(4, 13)]
        assert y[0] == pytest.approx(y[-1], abs=1e-12)
        y = np.array([y[np.abs(x - month) < 0.25].max() for month in months])
    np.testing.assert_allclose(y / y.sum(), share, rtol=1e-3)


@pytest.mark.parametrize("how", ["number", "name"])
def test_the_browser_is_given_the_period_and_the_cubic_kind_alone(how):
    term = session_payload(_open(how))["x"]
    assert term["period"] == 12.0 and term["knots"]["kinds"] == ["cr"]
    with pytest.raises(EditorValueError, match="period=12"):
        _open(how).replace_with_basis("x", {"kind": "ps"})
    plain = session_payload(_open("two ends"))["x"]
    assert "period" not in plain and len(plain["knots"]["kinds"]) == 4


def test_what_a_circle_does_not_take_is_off_with_its_reason():
    closed, plain = (session_payload(_open(how))["x"] for how in ("number", "two ends"))
    for term, on in ((plain, True), (closed, False)):
        assert term["rule_tools"]["points"] is on
        assert "anchor" not in term["rule_tools"]["refused"]
        for available, reason in (
            (term["knots"]["select_available"], term["knots"]["select_reason"]),
            (term["shape"]["available"], term["shape"]["reason"]),
        ):
            assert available is on and (on or "period=12" in reason)
    with pytest.raises(EditorValueError, match="period=12"):
        _open("number").replace_with_basis("x", {"select": True})
    with pytest.raises(EditorValueError, match="period=12"):
        _open("number").replace_with_shaped_range("x", lo=3, hi=6, degree=0)
    to_find = {"kind": "flat", "hi": {"find": [2, 5], "name": "a"}}
    with pytest.raises(EditorValueError, match="0 and 12 are one place"):
        _open("number").stage_structural("rules", "x", {"rules": [to_find], "points": []})


def test_the_browsers_table_says_which_turn_its_rows_cover():
    notes = []
    for how in ("number", "two ends"):
        widget = _open(how, train_data=_data(how)).widget()
        try:
            notes.append(widget._rating_table("x")["note"])
        finally:
            widget.close()
    assert "whole turns" in notes[0] and notes[1] is None


@pytest.mark.parametrize("how", ["glm", "lss"])
def test_a_column_beyond_the_circle_gives_the_browser_the_same(how):
    """Multi-turn columns produce the same editor payloads and edited offsets as single-turn columns."""
    _, claims, _, amounts = _rows()
    payloads, offsets = [], []
    for X in (_counted_on(_rows()[0]), _rows()[0]):
        month = sg.s("month", period=12, extrapolation="wrap")
        hour = sg.s("hour", period=24, extrapolation="wrap")
        if how == "glm":
            model = SuperGLM(family="poisson", terms=[month, hour, sg.s("age")], discrete=True)
            session = EditorSession.from_model(model.fit(X, claims))
            offsets.append(session.edited_offset(["month", "hour"]))
        else:
            family = sg.GammaLS()
            model = sg.SuperLSS(family, family.mean(month, sg.s("age")), family.scale(hour))
            session = EditorSession.from_model(
                model.fit(X, amounts, lambdas=1.0), train_data=(X, amounts)
            )
        payloads.append(session_payload(session))
    _same(*payloads)
    _same(offsets[:1], offsets[1:])


# -- Knots ---------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["number", "name"])
def test_knots_changed_in_the_editor_keep_the_curve_closed(how):
    session = _open(how)
    session.replace_with_knots("x", {"count": 7, "strategy": "uniform"})
    session.replace_with_knots("x", {"count": 11, "strategy": "uniform"})
    shown = session_payload(session)["x"]["knots"]
    first = 1.0 if how == "number" else 0.0
    np.testing.assert_allclose(shown["positions"], first + np.arange(11), atol=1e-12)
    assert (shown["lo"], shown["hi"]) == (first - 1, first + 11)
    by_hand = [first - 0.5, *shown["positions"][1:]]
    session.replace_with_knots("x", {"positions": by_hand})
    spec = session.model._specs["x"]
    basis = getattr(spec, "_basis_spline", spec)
    assert basis.period == 12.0
    np.testing.assert_allclose(basis.fitted_knots, [0.5, *range(2, 12)], atol=1e-12)
    assert len(session.control_points("x")["x"]) == 12


@pytest.mark.parametrize("change", [{"count": 1, "strategy": "uniform"}, {"positions": [5.0]}])
@pytest.mark.parametrize("how", ["number", "name"])
def test_a_circle_takes_two_knots_beside_its_join_at_least(how, change):
    with pytest.raises(EditorValueError, match="at least 2 knots"):
        _open(how).replace_with_knots("x", change)
    with pytest.raises(ValueError, match="2 interior knots"):
        respaced_spline(Spline(period=12), n_knots=1)


def test_a_knot_stated_at_january_lets_the_levels_change():
    """With a knot placed at January (inside ``(0, 12)``), freeing or grouping other months keeps the knots valid."""
    freed, grouped = _open("name, stated knots"), _open("name, stated knots")
    freed.replace_with_special_levels("x", ["Jun"])
    grouped.select_levels("x", ["Jul", "Aug"]).replace_with_collapsed_levels("x")
    for session in (freed, grouped):
        basis = session.model._specs["x"]._basis_spline
        np.testing.assert_allclose(basis.fitted_knots, [1, 5, 9], atol=1e-12)


def test_a_quantile_rule_that_fails_at_midnight_counts_both_its_names():
    """Rows split between 0 and 24 at midnight combine into one 30% mass in the crowded-knot refusal."""
    rng = np.random.default_rng(8)
    hour = np.round(rng.uniform(0.5, 23.5, 500), 1)
    hour[:75], hour[75:150] = 0.0, 24.0
    X = pd.DataFrame({"hour": hour})
    claims = rng.poisson(0.5, 500).astype(float)
    model = SuperGLM(family="poisson", features={"hour": Spline(period=24)}).fit(X, claims)
    session = EditorSession.from_model(model, train_data=(X, claims))
    with pytest.raises(EditorValueError, match=r"\(30% of its rows are at 24\)"):
        session.replace_with_knots("hour", {"count": 11, "strategy": "quantile_rows"})
