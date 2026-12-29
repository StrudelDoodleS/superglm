"""The distribution panel under a splice term's chart, and the threshold the threshold views mark
(stage 5b plan §6.4; A14, A21).

Simulated data only (``tests/_splice_editor_cases.py``). The references are each piece's own
``predict_parameters`` and the chance above's ``predict``, through SciPy's inverse links, and the
splice's own ``predict_quantile`` for the amount axis.
"""

from __future__ import annotations

import functools
import json
import urllib.error
import urllib.request
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import special

import superglm as sg
import superglm.editor as ed
from superglm.editor.checks import check_body, check_inputs
from superglm.editor.lss.panel import N_COLUMNS, N_ROWS
from superglm.editor.splice.panel import BODY_LINK_NOT_DRAWN, LEVELS_NOT_DRAWN, panel_payload
from superglm.editor.widget import EditorWidget
from superglm.links import PowerLink
from tests._splice_editor_cases import (
    U,
    _fit,
    book,
    compact_case,
    forget_levels_elsewhere,
    tail_term,
)
from tests._splice_editor_cases import compact_layer_case as layer_case
from tests._splice_editor_cases import compact_split_case as split_case

pytestmark = pytest.mark.usefixtures("pooled_editor_server")


CASES = {"split": split_case, "layer": layer_case}


def _open(case, **kwargs):
    return ed.edit(case.splice, train_data=case.train_data, with_se=False, **kwargs)


@functools.cache
def _opened(kind: str):
    """A session left as opened, for the tests that read and never edit."""
    return _open(CASES[kind]())


def _frame(payload) -> pd.DataFrame:
    """The panel's rows as a frame of every column the splice reads: the reference row, with the
    swept column at each row's value (a level read as its training value's type)."""
    reference = {item["column"]: item["value"] for item in payload["reference"]}
    rows = payload["rows"]
    values = [row["x"] if row["level"] is None else row["level"] for row in rows]
    frame = pd.DataFrame({name: [value] * len(rows) for name, value in reference.items()})
    frame[payload["feature"]] = values
    return frame


def _links(model) -> list:
    return [state.link for state in model._require_fitted().layout.predictors]


def _parameters_from(model, eta: np.ndarray) -> np.ndarray:
    """The natural parameters of a piece's link-scale predictors, through each link's inverse."""
    return np.column_stack([link.inverse(eta[:, j]) for j, link in enumerate(_links(model))])


def _zero_offsets(model, n: int) -> dict[str, np.ndarray]:
    return {name: np.zeros(n) for name in model._require_fitted().parameter_names}


def _set(payload, which: str, piece: str) -> np.ndarray:
    return np.array([row[piece] for row in payload["pieces"][which]["rows"]], dtype=np.float64)


# --------------------------------------------------------------------------- A21: per-row laws


@pytest.mark.parametrize(
    ("kind", "key"),
    [
        ("split", "body.mean:age"),
        ("split", "exceedance:group"),
        ("split", "tail.scale:group"),
        ("layer", "body.scale:group"),
        ("layer", "tail.scale:age"),
    ],
)
def test_each_rows_predictors_are_each_pieces_own_at_the_reference_row(kind, key):
    """Every row's body and tail predictors give the piece's own ``predict_parameters`` at the
    reference row with the swept column set, and the chance above's gives its ``predict``
    (SciPy's ``expit``); the layer method has none. Mutation check: the tail read with the
    body's predictors fails."""
    session = _opened(kind)
    splice = session.model.splice
    payload = panel_payload(session, key)
    assert payload["kind"] == "splice"
    frame = _frame(payload)
    n = len(frame)
    for piece, model in (("body", splice.body_), ("tail", splice.tail_)):
        expected = model.predict_parameters(frame, offsets=_zero_offsets(model, n)).to_numpy()
        found = _parameters_from(model, _set(payload, "fitted", piece))
        np.testing.assert_allclose(found, expected, rtol=1e-12, err_msg=piece)
    chance = [row["exceedance"] for row in payload["pieces"]["fitted"]["rows"]]
    if kind == "layer":
        assert chance == [None] * n
    else:
        expected = splice.exceedance_.predict(frame, offset=np.zeros(n))
        np.testing.assert_allclose(special.expit(chance), expected, rtol=1e-12)
    # Unedited, the edited predictors are the fitted ones.
    assert payload["pieces"]["edited"] == payload["pieces"]["fitted"]


def test_a_numeric_term_sweeps_its_column_and_a_level_term_its_levels():
    """A numeric term's panel has ``N_ROWS`` ridge rows and ``N_COLUMNS`` fan columns evenly over
    the column's range on the counted rows; a level term one row and one column per level."""
    case = split_case()
    session = _opened("split")
    numeric = panel_payload(session, "body.mean:age")
    ages = np.asarray(case.X["age"], dtype=np.float64)[case.counts > 0]
    assert numeric["sweep"] == "numeric"
    assert [row["x"] for row in numeric["rows"]] == np.linspace(
        ages.min(), ages.max(), N_ROWS
    ).tolist()
    assert len(numeric["columns"]) == N_COLUMNS
    assert len(numeric["pieces"]["fitted"]["columns"]) == N_COLUMNS
    levels = panel_payload(session, "exceedance:region")
    assert levels["sweep"] == "levels"
    assert [row["level"] for row in levels["rows"]] == session.terms["exceedance:region"].levels
    assert [column["level"] for column in levels["columns"]] == [
        row["level"] for row in levels["rows"]
    ]
    assert levels["pieces"]["fitted"]["columns"] == levels["pieces"]["fitted"]["rows"]
    assert {item["column"] for item in levels["reference"]} == {"age", "group"}


@pytest.mark.parametrize("kind", ["split", "layer"])
def test_the_amount_axis_spans_whole_decades_around_the_splices_own_quantiles(kind):
    """The axis is whole decades around the rows' 0.001 and 0.999 quantiles, read here from the
    splice's ``predict_quantile`` at the panel's rows. Mutation check: the axis read from the
    body's quantiles alone, which never reach past the threshold, fails."""
    session = _opened(kind)
    splice = session.model.splice
    payload = panel_payload(session, "body.mean:group")
    frame = _frame(payload)
    low = splice.predict_quantile(frame, 0.001)
    high = splice.predict_quantile(frame, 0.999)
    axis = payload["amount_axis"]
    assert axis["max"] == int(np.ceil(np.log10(high.max())))
    assert axis["min"] == int(np.floor(np.log10(low.min())))
    assert axis["clipped_below"] is False
    assert axis["max"] > np.log10(U)


def test_the_panel_reads_every_offset_at_zero():
    """A body Mean fitted with an offset is read at an offset of zero, as the SuperLSS panel
    reads its own. Mutation check: the training offsets passed to the body fail."""
    case = compact_case("offset")
    session = _open(case)
    payload = panel_payload(session, "body.mean:group")
    frame = _frame(payload)
    body = case.splice.body_
    expected = body.predict_parameters(frame, offsets=_zero_offsets(body, len(frame))).to_numpy()
    found = _parameters_from(body, _set(payload, "fitted", "body"))
    np.testing.assert_allclose(found, expected, rtol=1e-12)


# --------------------------------------------------------------------------- A21: the preview


@pytest.mark.parametrize(
    ("kind", "key", "slot"),
    [
        ("split", "body.mean:group", ("body", 0)),
        ("split", "exceedance:group", ("exceedance", 0)),
        ("layer", "body.scale:group", ("body", 1)),
        ("layer", "tail.scale:group", ("tail", 0)),
        ("split", "tail.scale:age", ("tail", 0)),
    ],
)
def test_a_committed_edit_moves_only_its_slot_by_the_curves_change(kind, key, slot):
    """``slot`` names the predictor the term moves. After an edit is committed, the panel's edited
    predictors are the opened ones with the term's change in effect added to that predictor
    alone: at each row's level, or, for a whole numeric curve moved, everywhere. This is what the
    browser's drag preview adds, so the preview's law is the committed edit's law. The in-force
    pieces are the session's edited splice's. Mutation check: an edit read into every piece's
    predictor fails."""
    session = _open(CASES[kind]())
    term = session.terms[key]
    before = np.array(term.edited_log_effect, dtype=np.float64)
    opened = panel_payload(session, key)
    assert (opened["slot"]["piece"], opened["slot"]["index"]) == slot
    chosen = [1, 3] if term.levels is not None else np.arange(term.size)
    session.select_indices(key, chosen)
    session.shift(key, 0.25)
    change = np.array(session.terms[key].edited_log_effect, dtype=np.float64) - before
    committed = panel_payload(session, key)
    piece, index = slot
    for name, moved in (("rows", committed["rows"]), ("columns", committed["columns"])):
        old = opened["pieces"]["edited"][name]
        new = committed["pieces"]["edited"][name]
        for at, (a, b) in zip(moved, zip(old, new, strict=True), strict=True):
            step = (
                change[term.levels.index(at["level"])]
                if term.levels is not None
                else float(np.interp(at["x"], term.x, change))
            )
            for other in ("body", "tail", "exceedance"):
                if other == piece:
                    continue
                assert a[other] == b[other], (name, other)
            if piece == "exceedance":
                assert b[piece] == pytest.approx(a[piece] + step, rel=0, abs=1e-12)
            else:
                assert b[piece][index] == pytest.approx(a[piece][index] + step, rel=0, abs=1e-12)
                kept = [j for j in range(len(a[piece])) if j != index]
                assert [b[piece][j] for j in kept] == [a[piece][j] for j in kept]
    # The fitted predictors stay the opened splice's, and the edited ones are the edited
    # splice's own at the same rows.
    assert committed["pieces"]["fitted"] == opened["pieces"]["fitted"]
    edited = session.to_model()
    frame = _frame(committed)
    model = getattr(edited, f"{piece}_")
    if piece == "exceedance":
        expected = model.predict(frame, offset=np.zeros(len(frame)))
        np.testing.assert_allclose(
            special.expit(_set(committed, "edited", piece)), expected, rtol=1e-12
        )
    else:
        expected = model.predict_parameters(frame, offsets=_zero_offsets(model, len(frame)))
        found = _parameters_from(model, _set(committed, "edited", piece))
        np.testing.assert_allclose(found, expected.to_numpy(), rtol=1e-12)


def test_the_widget_serves_the_panel_of_the_splice_in_force():
    """``/distribution`` on a splice term answers the drawn panel, and an edit moves its edited
    predictors. Mutation check: the opened pieces served as the edited ones fail."""
    session = _open(split_case())
    widget = EditorWidget(session)
    try:
        payload = widget._distribution("exceedance:group")
        assert payload["kind"] == "splice"
        assert payload["pieces"]["edited"] == payload["pieces"]["fitted"]
        session.select_indices("exceedance:group", [0])
        session.shift("exceedance:group", 0.5)
        moved = widget._distribution("exceedance:group")
        level = session.terms["exceedance:group"].levels[0]
        at = [row["level"] for row in moved["rows"]].index(level)
        fitted = moved["pieces"]["fitted"]["rows"][at]["exceedance"]
        assert moved["pieces"]["edited"]["rows"][at]["exceedance"] == pytest.approx(
            fitted + 0.5, abs=1e-12
        )
    finally:
        widget.close()


def _post(widget, path: str, body: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        f"{widget.url}{path}",
        data=json.dumps(body).encode(),
        headers={"X-SuperGLM-Editor-Token": widget._token, "Content-Type": "application/json"},
    )
    try:
        response = urllib.request.urlopen(request, timeout=120)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        return response.code, json.loads(response.read())


@pytest.mark.parametrize("tail_reads", ["error", "base", "saved before"])
def test_a_level_only_the_body_fitted_is_drawn_unless_the_splice_was_saved_before(tail_reads):
    """The distribution panel draws trained body-only levels when cross-piece records are present.

    If this fails, the distribution panel either hides a trained level that has no tail rows or
    crashes on a saved splice that lacks cross-piece level records instead of omitting and naming
    the level. Mutation check: on ``617a73092`` ``body-only`` is omitted in all three cases.
    """
    rng = np.random.default_rng(515)
    group = np.repeat(["body-only", "both-1", "both-2"], [120, 60, 60])
    X = pd.DataFrame({"group": group})
    y = np.minimum(rng.gamma(3.0, 25.0, size=len(X)), 220.0)
    above = (group != "body-only") & (rng.random(len(X)) < 0.3)
    y[above] = 250.0 + rng.pareto(5.0, size=above.sum()) * 1000.0
    body, tail = sg.GammaLS(), sg.GeneralizedParetoLSS()
    splice = sg.Splice.from_models(
        body=sg.SuperLSS(body, body.mean(sg.cat("group")), body.scale()),
        tail=sg.SuperLSS(tail, tail.scale(tail_term(tail_reads)), tail.shape()),
        exceedance=sg.SuperGLM(family="binomial", terms=[sg.cat("group")]),
        threshold=250.0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splice.fit_reml(X, y)
    drawn, note = ["body-only", "both-1", "both-2"], None
    if tail_reads == "saved before":
        forget_levels_elsewhere(splice)
        drawn = drawn[1:]
        note = LEVELS_NOT_DRAWN.format(levels="body-only", pieces="values above the threshold")
    widget = EditorWidget(ed.edit(splice, train_data=(X, y), with_se=False))
    try:
        status, payload = _post(widget, "/distribution", {"feature": "body.mean:group"})
    finally:
        widget.close()
    assert status == 200, payload
    assert payload["kind"] == "splice"
    assert [row["level"] for row in payload["rows"]] == drawn
    assert payload["cap_note"] == note


# --------------------------------------------------------------------------- not drawn


def test_a_generalized_gamma_body_is_not_drawn_and_says_so():
    """The browser has no generalized-gamma maths: the panel says it does not draw that body,
    and still names the term's column and slot."""
    session = _open(compact_case("gg_body"))
    payload = panel_payload(session, "body.mean:group")
    assert payload["kind"] == "unavailable"
    assert payload["empty_reason"] == (
        "The distribution panel does not draw a splice with GeneralizedGammaLSS up to the threshold yet; the "
        "rest of the editor works for it."
    )
    assert payload["feature"] == "group"
    assert payload["slot"] == {"piece": "body", "index": 0}
    assert payload["amount_axis"] is None


def test_a_body_on_a_link_the_browser_does_not_read_says_the_link_is_not_drawn():
    """A gamma body is drawn on its log links. Fitted with an inverse power mean link, the panel
    is unavailable with the link's own sentence, which does not say the family is undrawn.
    Mutation check: the link guard reading the family alone draws the panel."""
    X, y, counts = book(250)
    family = sg.GammaLS()
    splice = _fit(
        sg.Splice(
            family, family.mean(sg.cat("group"), link=PowerLink(-1)), threshold=U, method="layer"
        ),
        X,
        y,
        counts,
        lambdas={},
    )
    session = ed.edit(splice, train_data=(X, y, counts), with_se=False)
    payload = panel_payload(session, "body.mean:group")
    assert payload["kind"] == "unavailable"
    assert payload["empty_reason"] == BODY_LINK_NOT_DRAWN
    assert "GammaLS" not in payload["empty_reason"]


# --------------------------------------------------------------------------- A14: the mark


@pytest.mark.parametrize("kind", ["split", "layer"])
def test_both_threshold_views_name_the_splices_threshold(kind):
    """Calibration by threshold and Edit against fit's By threshold name the splice's threshold
    (``threshold_mark``), which the page marks on their axis. Mutation check: the mark left out of
    the By threshold body fails."""
    session = _open(CASES[kind]())
    dataset = session._evaluation_data["train"]
    inputs = check_inputs(session.model, session.terms)
    calibration = check_body("check_threshold_calibration", session.model, dataset, inputs=inputs)
    assert calibration["available"], calibration
    assert calibration["threshold_mark"] == U
    session.select_indices("body.mean:group", [1])
    session.shift("body.mean:group", 0.1)
    edited = session.to_model()
    fit = session.model.fit_in_force
    facet = check_body(
        "check_compare_threshold",
        edited,
        dataset,
        inputs=inputs,
        graph_inputs=(),
        posterior=fit,
        against=fit,
    )
    assert facet["available"], facet
    assert facet["threshold_mark"] == U


def test_a_superlss_threshold_view_names_no_threshold():
    """A SuperLSS has no threshold: its Calibration by threshold body names none. Mutation check:
    a mark read from any model's family fails."""
    case = split_case()
    keep = case.counts > 0
    X = case.X[keep].reset_index(drop=True)
    y = case.y[keep]
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean(sg.cat("group")), family.scale()).fit(X, y)
    session = ed.edit(model, train_data=(X, y), with_se=False)
    dataset = session._evaluation_data["train"]
    inputs = check_inputs(session.model, session.terms)
    body = check_body("check_threshold_calibration", session.model, dataset, inputs=inputs)
    assert body["available"], body
    assert body["threshold_mark"] is None
