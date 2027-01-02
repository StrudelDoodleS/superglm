"""Explain for a splice session (stage 5b plan §6.3; A18, A19, A20, A25 for Explain's text).

Simulated data only (``tests/_splice_editor_cases.py``). Each risk's per-piece predictors are
checked against each fitted piece's own public ``predict_parameters`` (or the chance above's
``predict``) at the completed risk rows, with every offset at zero, read through NumPy and SciPy
inverse links. The layer line is checked against NumPy sums over the split's rows and the
splice's public ``predict_layer``.
"""

from __future__ import annotations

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
from superglm.editor.errors import EditorValueError
from superglm.editor.splice import risk as splice_risk
from superglm.editor.splice.panel import LEVELS_NOT_DRAWN
from superglm.editor.widget import EditorWidget
from tests._splice_editor_cases import book, compact_case, forget_levels_elsewhere, tail_term
from tests._splice_editor_cases import compact_layer_case as layer_case
from tests._splice_editor_cases import compact_split_case as split_case

pytestmark = pytest.mark.usefixtures("pooled_editor_server")

U = 10_000.0


@pytest.fixture
def widget_of():
    opened: list[EditorWidget] = []

    def open_widget(session) -> EditorWidget:
        widget = EditorWidget(session)
        opened.append(widget)
        return widget

    yield open_widget
    for widget in opened:
        widget.close()


def _session(case, **kwargs):
    kwargs.setdefault("with_se", False)
    return ed.edit(case.splice, train_data=case.train_data, **kwargs)


def _frame(case, payload) -> pd.DataFrame:
    """The completed risks as rows of the training frame's own columns and dtypes."""
    rows = case.X.iloc[np.zeros(len(payload["risks"]), dtype=np.intp)].reset_index(drop=True)
    for column in payload["risks"][0]["values"]:
        values = [risk["values"][column] for risk in payload["risks"]]
        dtype = case.X[column].dtype
        rows[column] = (
            pd.Categorical(values, categories=dtype.categories)
            if isinstance(dtype, pd.CategoricalDtype)
            else np.asarray(values, dtype=dtype)
        )
    return rows


def _zeros(model, n):
    return {name: np.zeros(n) for name in model.parameter_names_}


def _assert_pieces_are_the_pieces_own(splice, frame, payload, side):
    """Each risk's predictors under ``side`` against ``splice``'s pieces at ``frame``'s rows,
    every offset at zero: log links for the body and the tail scale, the walls' logistic for
    the tail shape, the logistic for the chance above."""
    n = len(frame)
    body = splice.body_.predict_parameters(frame, offsets=_zeros(splice.body_, n)).to_numpy()
    tail = splice.tail_.predict_parameters(frame, offsets=_zeros(splice.tail_, n)).to_numpy()
    pieces = [risk["pieces"][side] for risk in payload["risks"]]
    got_body = np.array([p["body"] for p in pieces])
    got_tail = np.array([p["tail"] for p in pieces])
    np.testing.assert_allclose(np.exp(got_body), body, rtol=1e-12)
    np.testing.assert_allclose(np.exp(got_tail[:, 0]), tail[:, 0], rtol=1e-12)
    np.testing.assert_allclose(special.expit(got_tail[:, 1]), tail[:, 1], rtol=1e-12)
    if splice.exceedance_ is None:
        assert all(p["exceedance"] is None for p in pieces)
    else:
        q = splice.exceedance_.predict(frame, offset=np.zeros(n))
        got = np.array([p["exceedance"] for p in pieces])
        np.testing.assert_allclose(special.expit(got), q, rtol=1e-12)


RISKS = [{}, {"age": 22.0, "group": "E"}, {"age": 70.0, "group": "A"}]


@pytest.mark.parametrize("kind", ["split", "layer", "excluded_split", "offset"])
def test_each_risk_carries_each_pieces_own_predictors_with_every_offset_at_zero(kind, widget_of):
    """The pieces' predictors at the completed risks, every offset at zero: a column offset of
    the chance above (``excluded_split``, whose reference row holds a non-zero ``shift``) and an
    array offset of the body mean (``offset``) included."""
    case = compact_case(kind)
    widget = widget_of(_session(case))
    payload = widget._risk(RISKS)
    assert payload["kind"] == "splice" and payload["reason"] is None
    frame = _frame(case, payload)
    for side in ("fitted", "edited"):
        _assert_pieces_are_the_pieces_own(case.splice, frame, payload, side)
    assert payload["risks"][1]["values"]["age"] == 22.0
    assert payload["risks"][1]["values"]["group"] == "E"
    assert payload["reference"]["fitted"] == payload["risks"][0]["pieces"]["fitted"]
    facts = payload["splice"]
    assert facts["threshold"] == case.splice.threshold
    assert facts["method"] == case.splice.method
    assert facts["body_family"] == "gamma"
    assert facts["tail_links"][1]["kind"] == "bounded_logit"
    assert (facts["exceedance_link"] is None) == (case.splice.exceedance_ is None)


@pytest.mark.parametrize("case", [split_case, layer_case], ids=["split", "layer"])
def test_an_edit_moves_only_its_piece_and_the_edited_side_reads_the_splice_in_force(
    case, widget_of
):
    case = case()
    session = _session(case)
    widget = widget_of(session)
    key = "body.mean:group"
    session.select_indices(key, np.arange(session.terms[key].size))
    session.shift(key, 0.2)
    payload = widget._risk(RISKS)
    frame = _frame(case, payload)
    _assert_pieces_are_the_pieces_own(case.splice, frame, payload, "fitted")
    _assert_pieces_are_the_pieces_own(session.to_model(), frame, payload, "edited")
    for risk in payload["risks"]:
        fitted, edited = risk["pieces"]["fitted"], risk["pieces"]["edited"]
        assert edited["body"][0] == pytest.approx(fitted["body"][0] + 0.2, rel=1e-12)
        assert edited["body"][1] == fitted["body"][1]
        assert edited["tail"] == fitted["tail"] and edited["exceedance"] == fitted["exceedance"]


def test_the_amount_axis_holds_every_risks_middle_998_in_1000(widget_of):
    case = split_case()
    widget = widget_of(_session(case))
    payload = widget._risk(RISKS)
    frame = _frame(case, payload)
    low = case.splice.predict_quantile(frame, 0.001)
    high = case.splice.predict_quantile(frame, 0.999)
    axis = payload["amount_axis"]
    assert axis["min"] <= np.log10(low.min()) and np.log10(high.max()) <= axis["max"]
    assert axis["max"] - axis["min"] <= 10


# --------------------------------------------------------------------------- A19: the layer


def _layer_reference(splice, X, y, counts, a, b) -> dict[str, float]:
    keep = counts > 0
    w, yy = counts[keep], np.asarray(y, dtype=np.float64)[keep]
    expected = splice.predict_layer(X[keep], a, b - a)
    return {
        "observed": float(np.sum(w * np.minimum(np.maximum(yy - a, 0.0), b - a))),
        "expected": float(np.sum(w * expected)),
        "rows_reaching": float(np.sum(w * (yy > a))),
    }


@pytest.mark.parametrize("case", [split_case, layer_case], ids=["split", "layer"])
def test_the_layer_line_reads_the_validation_split_under_the_splice_in_force(case, widget_of):
    case = case()
    held = book(n=300, seed=7)
    session = _session(case, validation_data=held)
    widget = widget_of(session)
    layer = {"attachment": 15_000.0, "end": 40_000.0}
    check = widget._risk([{}], layer=layer)["layer_check"]
    assert {key: check[key] for key in ("split", "label", "attachment", "end")} == {
        "split": "validation",
        "label": "Validation",
        "attachment": 15_000.0,
        "end": 40_000.0,
    }
    reference = _layer_reference(case.splice, *held, 15_000.0, 40_000.0)
    for key, value in reference.items():
        assert check[key] == pytest.approx(value, rel=1e-12), key
    assert reference["rows_reaching"] > 0 and reference["observed"] > 0
    # An edit moves the expected value, read from the splice in force.
    key = "tail.scale:group"
    session.select_indices(key, np.arange(session.terms[key].size))
    session.shift(key, 0.3)
    edited = widget._risk([{}], layer=layer)["layer_check"]
    moved = _layer_reference(session.to_model(), *held, 15_000.0, 40_000.0)
    assert edited["expected"] == pytest.approx(moved["expected"], rel=1e-12)
    assert edited["expected"] > check["expected"]
    assert edited["observed"] == check["observed"]


def test_without_a_held_out_split_the_layer_line_reads_the_training_rows(widget_of):
    case = split_case()
    widget = widget_of(_session(case))
    check = widget._risk([{}], layer={"attachment": 0.0, "end": 12_000.0})["layer_check"]
    assert check["split"] == "train"
    reference = _layer_reference(case.splice, case.X, case.y, case.counts, 0.0, 12_000.0)
    for key, value in reference.items():
        assert check[key] == pytest.approx(value, rel=1e-12), key
    assert widget._risk([{}])["layer_check"] is None


@pytest.mark.parametrize(
    ("layer", "sentence"),
    [
        ({"attachment": "20k", "end": 5.0}, splice_risk.LAYER_NOT_NUMBERS),
        ({"attachment": 1.0}, splice_risk.LAYER_NOT_NUMBERS),
        ({"attachment": True, "end": 5.0}, splice_risk.LAYER_NOT_NUMBERS),
        ([1.0, 2.0], splice_risk.LAYER_NOT_NUMBERS),
        ({"attachment": -1.0, "end": 5.0}, splice_risk.LAYER_BELOW_ZERO),
        ({"attachment": 5.0, "end": 5.0}, splice_risk.LAYER_EMPTY),
        ({"attachment": 20_000.0, "end": 10_000.0}, splice_risk.LAYER_EMPTY),
    ],
)
def test_a_layer_that_does_not_read_is_refused_in_a_sentence(layer, sentence, widget_of):
    widget = widget_of(_session(split_case()))
    head = sentence.split("{")[0]
    with pytest.raises(EditorValueError, match=f"^{head[:20]}"):
        widget._risk([{}], layer=layer)


def test_the_server_passes_the_layer_and_refuses_a_bad_one_in_its_sentence(widget_of):
    widget = widget_of(_session(split_case()))

    def post(body):
        request = urllib.request.Request(
            f"{widget.url}/risk",
            data=json.dumps(body).encode(),
            headers={
                "X-SuperGLM-Editor-Token": widget._token,
                "Content-Type": "application/json",
            },
        )
        try:
            response = urllib.request.urlopen(request, timeout=120)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.code, json.loads(response.read())

    status, answer = post({"risks": [{}], "layer": {"attachment": 20_000, "end": 50_000}})
    assert status == 200
    assert answer["layer_check"]["end"] == 50_000.0
    status, answer = post({"risks": [{}], "layer": {"attachment": 50_000, "end": 20_000}})
    assert status == 400
    assert "A layer ends above where it starts" in json.dumps(answer)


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
def test_explain_offers_every_trained_level_unless_the_splice_was_saved_before(
    tail_reads, widget_of
):
    """Explain offers trained body-only levels, and omits them only when cross-piece records are absent.

    If this fails, Explain either blocks predictions for a trained level absent from the tail or
    fails with a server error on a saved splice lacking cross-piece level records. Mutation check:
    on ``617a73092`` ``body-only`` is refused in all three cases.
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
    if tail_reads == "saved before":
        forget_levels_elsewhere(splice)
    widget = widget_of(ed.edit(splice, train_data=(X, y), with_se=False))
    sentence = LEVELS_NOT_DRAWN.format(levels="body-only", pieces="values above the threshold")

    status, answer = _post(widget, "/risk", {"risks": [{}]})
    assert status == 200, answer
    (feature,) = answer["features"]
    if tail_reads != "saved before":
        assert (feature["levels"], feature["note"]) == (["body-only", "both-1", "both-2"], None)
        assert _post(widget, "/risk", {"risks": [{"group": "body-only"}]})[0] == 200
        assert _post(widget, "/risk_row", {"index": 0})[0] == 200
        return
    assert feature["levels"] == ["both-1", "both-2"]
    assert feature["note"] == sentence
    for risk in ({"group": "both-1"}, {"group": "both-2"}):
        assert _post(widget, "/risk", {"risks": [risk]})[0] == 200
    status, answer = _post(widget, "/risk", {"risks": [{"group": "body-only"}]})
    assert status == 400 and sentence in json.dumps(answer), answer
    status, answer = _post(widget, "/risk_row", {"index": 0})
    assert status == 400 and sentence in json.dumps(answer), answer
    for _ in range(10):
        status, answer = _post(widget, "/risk_row", {})
        assert status == 200 and answer["values"]["group"] != "body-only", answer


_DECLARED, _NUMBER = (
    sg.term("zone", sg.Categorical(levels=[1, 2, 3])),
    sg.term("zone", sg.Numeric()),
)


@pytest.mark.parametrize(
    "body_reads, tail_reads",
    [
        (_DECLARED, _DECLARED),
        (_DECLARED, _NUMBER),
        (sg.cat("zone"), _DECLARED),
        (_NUMBER, sg.cat("zone")),
    ],
    ids=["declared", "tail reads numbers", "two spellings", "level 2 only below the threshold"],
)
@pytest.mark.parametrize("storage", [int, float])
def test_whole_numbers_any_piece_reads_as_levels_are_a_list(storage, body_reads, tail_reads):
    """A level has one label, whichever way a piece writes it: 1, or 1.0 in a column of decimals."""
    rng = np.random.default_rng(516)
    X = pd.DataFrame({"zone": np.resize([1, 2, 3, 2], 400).astype(storage)})
    y = np.minimum(rng.gamma(3.0, 25.0, size=len(X)), 220.0)
    above = rng.random(len(X)) < 0.3
    if body_reads is _NUMBER:
        above &= (X["zone"] != 2).to_numpy()
    y[above] = 250.0 + rng.pareto(5.0, size=above.sum()) * 1000.0
    body, tail = sg.GammaLS(), sg.GeneralizedParetoLSS()
    splice = sg.Splice.from_models(
        body=sg.SuperLSS(body, body.mean(body_reads), body.scale()),
        tail=sg.SuperLSS(tail, tail.scale(tail_reads), tail.shape()),
        exceedance=sg.SuperGLM(family="binomial", terms=[_DECLARED]),
        threshold=250.0,
    ).fit(X, y)
    session = ed.edit(splice, train_data=(X, y), with_se=False)
    third = splice_risk.risk_row(session, 2)["values"]
    payload = splice_risk.risk_payload(session, [{}, third], edited=None)
    (feature,) = payload["features"]
    labels = {float(label): label for label in feature["levels"]}
    assert (feature["kind"], len(feature["levels"]), {*labels}) == ("levels", 3, {1.0, 2.0, 3.0})
    assert (feature["reference"], third) == (labels[2.0], {"zone": labels[3.0]})
    frame = pd.DataFrame({"zone": np.array([2, 3], dtype=storage)})
    _assert_pieces_are_the_pieces_own(splice, frame, payload, "fitted")


# --------------------------------------------------------------------------- unavailable


def test_a_generalized_gamma_body_is_not_drawn_and_says_so(widget_of):
    widget = widget_of(_session(compact_case("gg_body")))
    payload = widget._risk(RISKS, layer={"attachment": 20_000.0, "end": 50_000.0})
    assert payload["kind"] == "unavailable"
    assert payload["reason"] == splice_risk.NOT_DRAWN.format(family="GeneralizedGammaLSS")
    assert payload["amount_axis"] is None and payload["layer_check"] is None
    # The wire names no body family; contracts.js allows that, and spliceRiskUnavailable() mirrors it.
    assert payload["splice"]["body_family"] is None
    # The risks keep their predictors: the body's three, the tail's two and the chance above.
    pieces = payload["risks"][1]["pieces"]["fitted"]
    assert len(pieces["body"]) == 3 and len(pieces["tail"]) == 2
    assert isinstance(pieces["exceedance"], float)


# --------------------------------------------------------------------------- the book row


def test_a_row_from_the_book_names_the_terms_columns_alone_and_is_taken_back_as_a_risk(widget_of):
    """The chance above's offset column (``shift``) is no term's column: a book row leaves it
    out, so the row asks for a risk the payload completes."""
    case = compact_case("excluded_split")
    widget = widget_of(_session(case))
    row = widget._risk_row(int(np.flatnonzero(case.counts > 0)[0]))
    assert set(row["values"]) == {"age", "group", "region"}
    payload = widget._risk([row["values"]])
    assert payload["risks"][0]["values"] == row["values"]
    columns = [feature["column"] for feature in payload["features"]]
    assert columns == ["age", "group", "region"]
