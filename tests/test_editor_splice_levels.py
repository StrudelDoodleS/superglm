"""Values one piece of a splice never fitted, met by every editor route (stage 5b).

A split splice fits its body to the rows up to the threshold and its tail to those above, so a
level can be the body's alone, and a column the body reads as a number the tail may read by
levels. Every route a user can reach is driven on such splices, opened and with every piece
edited: none may answer 5xx or log an error, a refusal is the sentence that names the values,
and a computation over a split's rows reads the rows every piece can read and names the others.
Simulated data only; the references are the splice's public ``scores`` and ``predict_layer``
on the rows every piece fitted.
"""

from __future__ import annotations

import functools
import logging
import warnings

import numpy as np
import pandas as pd
import pytest

import superglm as sg
import superglm.editor as ed
from superglm.editor.checks import CHECK_REPORTS, GRAPH_ARGUMENTS, GRAPH_FACETS
from superglm.editor.splice.levels import ROWS_LEFT_OUT
from superglm.editor.splice.panel import VALUES_SWEPT
from superglm.editor.widget import EditorWidget
from superglm.features.grouping import collapse_levels
from tests.test_editor_splice_payloads import _client

THRESHOLD = 250.0
#: The sentence every refusal of a value some piece never fitted starts with.
NOT_DRAWN = "Not drawn: "


def _amounts(rng, n: int, above: np.ndarray) -> np.ndarray:
    y = np.minimum(rng.gamma(3.0, 25.0, size=n), 220.0)
    y[above] = THRESHOLD + rng.pareto(5.0, size=above.sum()) * 1000.0
    return y


def _group_rows(seed: int, each: int = 150) -> tuple[pd.DataFrame, np.ndarray]:
    """Rows whose ``body-only`` level never goes above the threshold."""
    rng = np.random.default_rng(seed)
    group = np.repeat(["body-only", "both-1", "both-2"], [2 * each, each, each])
    X = pd.DataFrame({"group": group, "age": rng.uniform(20.0, 70.0, len(group))})
    return X, _amounts(rng, len(X), (group != "body-only") & (rng.random(len(X)) < 0.3))


def _x_rows(seed: int, n: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": rng.integers(1, 7, n), "age": rng.uniform(20.0, 70.0, n)})
    return X, _amounts(rng, n, rng.random(n) < 0.3)


def _group_case(where: str, unseen: str):
    """The tail's ``where`` (scale or shape) reads ``group``, one level of which it never saw."""
    body, tail = sg.GammaLS(), sg.GeneralizedParetoLSS()
    term = sg.cat("group", unseen=unseen)
    pieces = (
        (tail.scale(term), tail.shape()) if where == "scale" else (tail.scale(), tail.shape(term))
    )
    splice = sg.Splice.from_models(
        body=sg.SuperLSS(body, body.mean(sg.cat("group"), sg.s("age", k=5)), body.scale()),
        tail=sg.SuperLSS(tail, *pieces),
        exceedance=sg.SuperGLM(family="binomial", terms=[sg.cat("group")]),
        threshold=THRESHOLD,
    )
    return splice, _group_rows(869), _group_rows(4, each=75)


def _x_case(unseen: str):
    """The body reads ``x`` as a spline, the tail and the chance above by its levels 1 to 6;
    the held-out rows hold a value between them."""
    body, tail = sg.GammaLS(), sg.GeneralizedParetoLSS()
    splice = sg.Splice.from_models(
        body=sg.SuperLSS(body, body.mean(sg.s("x", k=5), sg.s("age", k=5)), body.scale()),
        tail=sg.SuperLSS(tail, tail.scale(sg.cat("x", unseen=unseen)), tail.shape()),
        exceedance=sg.SuperGLM(family="binomial", terms=[sg.cat("x")]),
        threshold=THRESHOLD,
    )
    X, y = _x_rows(276, 900)
    held_X, held_y = _x_rows(5, 150)
    held_X["x"] = np.where(held_X.index < 40, 3.5, held_X["x"])
    return splice, (X, y), (held_X, held_y)


def _missing_case():
    """A number only the tail's shape reads, missing on every row the tail was not fitted on,
    as a field recorded only for amounts above the threshold is."""
    body, tail = sg.GammaLS(), sg.GeneralizedParetoLSS()
    splice = sg.Splice.from_models(
        body=sg.SuperLSS(body, body.mean(sg.cat("group"), sg.s("age", k=5)), body.scale()),
        tail=sg.SuperLSS(tail, tail.scale(), tail.shape("size")),
        exceedance=sg.SuperGLM(family="binomial", terms=[sg.cat("group")]),
        threshold=THRESHOLD,
    )

    def rows(seed: int, each: int = 150) -> tuple[pd.DataFrame, np.ndarray]:
        X, y = _group_rows(seed, each)
        size = np.random.default_rng(seed + 1).uniform(1.0, 5.0, len(y))
        return X.assign(size=np.where(y > THRESHOLD, size, np.nan)), y

    return splice, rows(869), rows(4, each=75)


CASES = {
    "missing": _missing_case,
    "scale": lambda: _group_case("scale", "error"),
    "scale-base": lambda: _group_case("scale", "base"),
    "shape": lambda: _group_case("shape", "error"),
    "x": lambda: _x_case("error"),
    "x-base": lambda: _x_case("base"),
}


@functools.cache
def _fitted(name: str):
    """Fitted splice and splits shared across tests; each test opens its own editor session."""
    splice, train, held = CASES[name]()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splice.fit_reml(*train)
    return splice, train, held


def _opened(name: str):
    splice, train, held = _fitted(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = ed.edit(splice, train_data=train, validation_data=held, with_se=False)
    return splice, train, held, session


def _inputs(report: str, columns: list[str]) -> list[str] | None:
    kind, count, _ = GRAPH_ARGUMENTS.get(GRAPH_FACETS.get(report, report), ("none", 0, 0))
    if kind == "columns":
        return columns[:count]
    if kind == "threshold":
        return [str(2 * THRESHOLD)]
    return [] if kind == "split" else None


def _requests(session, X: pd.DataFrame) -> list[tuple[str, str, dict | None]]:
    """Every request a user can make that reads the splice: the state and Summary, each term's
    panel, Explain at the reference, at each value of each column and between two numbers, with
    and without a layer, a book row, every report and check the Assess list offers, and the
    export."""
    asked: list[tuple[str, str, dict | None]] = [
        ("GET", "/state", None),
        *(("POST", "/summary", {"source": source}) for source in ("in_force", "original")),
        *(("POST", "/distribution", {"feature": key}) for key in session.terms),
        ("POST", "/risk", {"risks": [{}]}),
        ("POST", "/risk", {"risks": [{}], "layer": {"attachment": 300.0, "end": 2000.0}}),
        ("POST", "/risk_row", {}),
        *(("POST", "/risk_row", {"index": int(i)}) for i in (0, len(X) - 1)),
        ("GET", "/download_export?format=joblib", None),
    ]
    for column in X.columns:
        present = pd.unique(X[column].dropna())
        values = [v.item() if hasattr(v, "item") else v for v in present[:8]]
        if X[column].dtype.kind in "if":
            values.append(float(np.sort(present)[:2].mean()))
        asked.extend(("POST", "/risk", {"risks": [{column: v}]}) for v in values)
    reports = {"validation", "cv", "final", "diagnose", *CHECK_REPORTS, *GRAPH_ARGUMENTS}
    asked.extend(
        ("POST", "/report", {"report": report, "inputs": _inputs(report, list(X.columns))})
        for report in sorted(reports | set(GRAPH_FACETS))
    )
    return asked


def _walk(widget, session, X) -> dict[str, dict]:
    """Every request of ``_requests``, failing on a 5xx and on a refusal that is neither the
    sentence naming the values nor that of a missing value; each JSON answer by its request."""
    client = _client(widget)
    answers = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for method, path, body in _requests(session, X):
            answer = client.get(path) if method == "GET" else client.post(path, json=body)
            asked = f"{method} {path} {body}"
            assert answer.status_code in (200, 400), (asked, answer.json())
            if answer.status_code == 400:
                error = answer.json()["error"]
                refused = error.startswith(NOT_DRAWN) or "is not a level of" in error
                assert refused or "missing value" in error, (asked, error)
            answers[asked] = answer.json() if path != "/download_export?format=joblib" else None
    return answers


def _edit_every_piece(session) -> None:
    """Move the first level or knot of one term in each piece that holds one, as a user drags
    it; the tail's shape terms are never opened."""
    for piece in ("body", "exceedance", "tail"):
        key = next((key for key in session.terms if key.startswith(piece)), None)
        if key is None:
            continue
        session.select_indices(key, np.array([0]))
        session.shift(key, 0.05)


@pytest.mark.parametrize("name", ["missing", "scale", "shape", "x"])
def test_every_route_reads_only_values_every_piece_fitted(name, caplog):
    """Editor routes must not fail with 5xx or log errors on split splices with values fitted by
    only one piece, both before (one categorical and one numeric case) and after editing."""
    _, (X, _), _, session = _opened(name)
    widget = EditorWidget(session)
    try:
        with caplog.at_level(logging.ERROR):
            if name in ("scale", "x"):
                _walk(widget, session, X)
            _edit_every_piece(session)
            _walk(widget, session, X)
    finally:
        widget.close()
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []


def test_a_tail_input_missing_below_the_threshold_leaves_those_rows_out_of_the_shape():
    """A number only the tail's shape reads, missing on every row below the threshold: the
    editor opens, and the card reads the shape over the rows with it, saying how many. Mutation
    check: on ``1b6136c0f`` the state request raised the shape term's invalid contribution, so
    the editor could not open, and the export answered 500."""
    from superglm.editor.splice.summary import SHAPE_SCOPE

    _, (X, _), _, session = _opened("missing")
    widget = EditorWidget(session)
    try:
        shape = widget._state()["splice"]["tail_shape"]
    finally:
        widget.close()
    assert shape["value"] is not None
    assert shape["scope"] == SHAPE_SCOPE.format(rows=f"{int(X['size'].notna().sum()):,}")


def test_a_split_missing_a_level_column_on_every_row_still_opens():
    """A held-out split whose ``group`` is missing on every row: the editor opens, and the split's
    missing values are its own check's to refuse, not the level reading's. Mutation check: on
    ``f26049bda`` the level reading indexed an empty list of labels and raised ``IndexError``,
    so the state request failed and the editor could not open."""
    splice, train, (held_X, held_y) = _fitted("scale")
    held_X = held_X.assign(group=pd.Series([None] * len(held_X), dtype="object"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session = ed.edit(splice, train_data=train, validation_data=(held_X, held_y), with_se=False)
    widget = EditorWidget(session)
    try:
        assert widget._state()["splice"]["threshold"] == THRESHOLD
    finally:
        widget.close()


def _scored_mean(splice, X, y, which: str = "log") -> float:
    return float(splice.scores(X, y, which=(which,))[which].mean())


@pytest.mark.parametrize("name", ["scale", "scale-base", "shape", "x", "x-base"])
def test_every_split_computation_reads_a_trained_level_and_names_a_value_no_row_had(name):
    """Validation, model checks and the layer check include trained body-only levels and exclude unseen values.

    If this fails, editor reports either drop rows whose level was fitted in the body only or
    silently accept values unseen during training instead of leaving them out and naming them.
    Mutation check: on ``617a73092`` ``splice.scores`` rejects ``body-only`` under
    ``unseen="error"``, and the editor drops its rows from both splits.
    """
    splice, (X, y), (held_X, held_y), session = _opened(name)
    keep, sentence = np.ones(len(held_X), dtype=bool), None
    if name.startswith("x"):
        keep = (held_X["x"] != 3.5).to_numpy()
        pieces = "chance of passing the threshold and the values above the threshold"
        sentence = ROWS_LEFT_OUT.format(rows="40", pieces=pieces, levels="x 3.5")
    widget = EditorWidget(session)
    try:
        client = _client(widget)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = client.post("/report", json={"report": "validation"}).json()
            # Checks share the filtered split; run all seven on one case per kind, PIT on the rest.
            every = (*CHECK_REPORTS, "check_threshold_calibration")
            asked = every if name in ("scale", "x") else ("check_pit",)
            checks = {
                check: client.post("/report", json={"report": check}).json() for check in asked
            }
            layer = {"attachment": 300.0, "end": 2000.0}
            risk = client.post("/risk", json={"risks": [{}], "layer": layer}).json()
            read = held_X[keep], held_y[keep]
            scored = _scored_mean(splice, X, y), _scored_mean(splice, *read)
            expected = float(np.sum(splice.predict_layer(read[0], layer["attachment"], 1700.0)))
    finally:
        widget.close()
    for split, score, said in zip(report["splits"], scored, (None, sentence), strict=True):
        assert split["metrics"]["edited"]["log_score"] == pytest.approx(score, rel=1e-10)
        assert split.get("left_out") == said, split
    for check, payload in checks.items():
        assert payload["available"] is True, (check, payload["reason"])
        assert payload["split"].get("left_out") == sentence, check
    check = risk["layer_check"]
    assert (check["reason"], check.get("left_out")) == (None, sentence)
    assert check["expected"] == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("reads", ["factor", "grouped", "effect"])
def test_a_tail_term_shows_and_edits_the_levels_the_tail_has_rows_at(reads):
    """A tail term shows only levels with tail rows, stays editable, and keeps all rows in Validation.

    If this fails, a level absent from the tail locks or breaks the tail term card in the editor
    or causes Validation to drop its rows after editing. Mutation check: with the ``617a73092``
    editor on this library, the plain factor lists ``body-only`` and refuses edits, the grouped
    factor fails to open, and Validation drops 300 rows for the random effect.
    """
    (X, y), held = _group_rows(869), _group_rows(4)
    one = collapse_levels(X["group"], groups={"one": ["both-1"]})
    term = {
        "factor": sg.cat("group"),
        "grouped": sg.cat("group", grouping=one, unseen="one"),
        "effect": sg.re("group", unseen="error"),
    }[reads]
    body, tail = sg.GammaLS(), sg.GeneralizedParetoLSS()
    declared = body.mean(sg.cat("group")), tail.scale(term)
    splice = sg.Splice(body, *declared, tail=tail, threshold=THRESHOLD, method="layer")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splice.fit_reml(X, y)
        session = ed.edit(splice, train_data=(X, y), validation_data=held, with_se=False)
        widget = EditorWidget(session)
        try:
            assert session.terms["tail.scale:group"].levels == ["both-1", "both-2"]
            session.select_indices("tail.scale:group", np.array([0]))
            session.shift("tail.scale:group", 0.05)
            report = _client(widget).post("/report", json={"report": "validation"}).json()
        finally:
            widget.close()
    assert [split.get("left_out") for split in report["splits"]] == [None, None]
    train = report["splits"][0]["metrics"]
    assert train["edited"]["log_score"] != train["original"]["log_score"]


@pytest.mark.parametrize("name", ["x", "x-base"])
def test_a_number_the_tail_reads_by_levels_is_swept_and_scored_at_its_levels(name):
    """The body's ``x`` panel sweeps the values the tail and the chance above fitted, saying
    so; Validation reads the held-out rows at those values and names the others. Mutation
    check: on ``fc271caf0`` the panel sweeps values between them, raising the tail's
    unseen-level error (500), or under ``unseen="base"`` reading them at its base; Validation
    refuses the held-out split, or reads its 3.5 rows at the tail's base."""
    splice, _, (held_X, held_y), session = _opened(name)
    widget = EditorWidget(session)
    try:
        client = _client(widget)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            panel = client.post("/distribution", json={"feature": "body.mean:x"}).json()
            report = client.post("/report", json={"report": "validation"}).json()
    finally:
        widget.close()
    train, held = report["splits"]
    pieces = "chance of passing the threshold and the values above the threshold"
    keep = held_X["x"] != 3.5
    expected = _scored_mean(splice, held_X[keep], held_y[keep])
    assert held["metrics"]["edited"]["log_score"] == pytest.approx(expected, rel=1e-10)
    assert (train.get("left_out"), held.get("left_out")) == (
        None,
        ROWS_LEFT_OUT.format(rows="40", pieces=pieces, levels="x 3.5"),
    )
    assert [row["x"] for row in panel["rows"]] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert panel["cap_note"] == VALUES_SWEPT.format(column="x", pieces=pieces)
