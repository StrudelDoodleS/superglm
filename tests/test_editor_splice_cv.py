"""Tests for the editor's Cross-validation view and Run CV on a splice."""

from __future__ import annotations

import dataclasses
import functools
import pickle
import re

import numpy as np
import pytest
from sklearn.model_selection import KFold

import superglm as sg
from superglm.editor import edit
from superglm.editor.carry import model_with_edited_curves
from superglm.editor.cv import (
    FINGERPRINT_MISMATCH,
    capture_cv_run,
    fold_log_curves,
    run_cv,
    run_cv_reason,
)
from superglm.editor.errors import EditorValueError
from superglm.editor.splice import open as splice_open
from superglm.editor.splice.availability import SPLICE_UNAVAILABLE
from superglm.editor.splice.view import piece_key
from tests._lss_editor_fixtures import assert_cv_tab_draws_the_editor_curves
from tests._splice_editor_cases import U, book, build_case

FOLDS = KFold(3, shuffle=True, random_state=4)
TWO_FOLDS = KFold(2, shuffle=True, random_state=4)
SCORES = ("nll", "crps", "gini", "actual_expected")


class _Context:
    def __init__(self):
        self.phases = []

    def check(self):
        return None

    def progress(self, phase, **details):
        self.phases.append(phase)


@functools.cache
def _case(kind):
    """A splice case and the result ``cross_validate`` gives on its rows."""
    case = build_case(kind)
    result = sg.cross_validate(
        case.splice,
        case.X,
        case.y,
        cv=FOLDS if kind == "split" else TWO_FOLDS,
        sample_weight=case.counts,
        return_estimators=True,
        error_score="raise",
    )
    return case, result


def _open(kind, **kw):
    case, result = _case(kind)
    return edit(case.splice, train_data=case.train_data, cv=result, **kw)


def _report(session):
    widget = session.widget()
    try:
        return widget._report("cv")
    finally:
        widget.close()


def _shift(session, key, at, by):
    session.select_indices(key, at)
    session.shift(key, by)


EDITED = (
    "body.mean:group",
    "body.scale:group",
    "exceedance:region",
    "tail.scale:group",
    "body.mean:age",
    "exceedance:age",
)


@functools.cache
def _edited_run():
    session = _open("split")
    for key in EDITED[:4]:
        _shift(session, key, [1], 0.6)
    for key in EDITED[4:]:
        _shift(session, key, list(range(60, 120)), 0.4)
    plan = capture_cv_run(session)
    return session, plan, run_cv(plan, _Context())


def test_the_tab_shows_a_supplied_result_part_by_part():
    """A supplied CV result shows all four scores and every opened term's fold curves grouped by
    part and parameter in sidebar order and colours, with Final fit disabled."""
    case, result = _case("split")
    session = _open("split")
    report = _report(session)
    assert report["header"] == {"supplied": True, "n_folds": 3, "splitter": "KFold", "n_rows": 3000}
    assert report["run_cv"] == {"available": True, "reason": None, "note": None}
    assert not report["final_fit"]["available"] and report["final_fit"]["note"] is None
    assert report["final_fit"]["reason"] == SPLICE_UNAVAILABLE["final_fit"]
    assert [m["label"] for m in report["metrics"]] == [
        "Log score",
        "CRPS",
        "Gini",
        "Actual / expected",
    ]
    shown = report["results"][0]
    assert not shown["stale"] and shown["held_out"] and len(shown["folds"]) == 3
    for name in SCORES:
        assert shown["mean"][name] == pytest.approx(result.mean_scores[name])
    items = report["relativities"]["terms"]
    assert {item["name"] for item in items} == set(session.terms)
    groups = list(dict.fromkeys((item["group_key"], item["group"], item["role"]) for item in items))
    assert groups == [
        ("body:mean", "Values up to 10,000 · Mean", "body"),
        ("body:scale", "Values up to 10,000 · CV", "body"),
        ("exceedance", "Chance of passing 10,000", "exceedance"),
        ("tail:scale", "Values above 10,000 · Scale", "tail"),
    ]
    assert all(len(item["folds"]) == 3 for item in items)
    assert {item["weight_label"] for item in items} == {"rows"}
    assert_cv_tab_draws_the_editor_curves(session, items)


def test_fold_curves_are_each_fold_pieces_own_term_effects():
    case, result = _case("split")
    session = _open("split")
    for splice in result.estimators:
        curves = fold_log_curves(splice, session.terms)
        assert set(curves) == set(session.terms)
        for key, values in curves.items():
            piece, local = piece_key(key)
            own = fold_log_curves(getattr(splice, f"{piece}_"), {local: session.terms[key]})
            np.testing.assert_array_equal(values, own[local])


@pytest.mark.parametrize("kind", ["split", "offset", "mixed_offsets"])
def test_run_cv_on_the_unchanged_splice_repeats_the_supplied_scores(kind):
    """Run CV reproduces the supplied fold and pooled scores on split, layer-with-offset, and
    mixed-offset splices, including when zero-count rows hold missing values."""
    _, result = _case(kind)
    session = _open(kind)
    assert run_cv_reason(session) is None
    context = _Context()
    run = run_cv(capture_cv_run(session), context)
    for name in SCORES:
        assert run.result.mean_scores[name] == pytest.approx(result.mean_scores[name], rel=1e-9)
    for name in result.pooled_scores:
        assert run.result.pooled_scores[name] == pytest.approx(result.pooled_scores[name], rel=1e-9)
    assert context.phases == ["fold", "fold_done"] * len(result.estimators) + ["curves"]
    assert not run.carried and {item["name"] for item in run.terms} == set(session.terms)


@pytest.mark.parametrize("other", [{"threshold": 12_000.0}, {"method": "layer"}])
def test_folds_of_another_threshold_or_method_are_refused(other):
    """Opening a splice with ``cv=`` from another threshold or method is refused, so another
    model's fold curves are not drawn under this splice's threshold and parts."""
    case, result = _case("split")
    fold = sg.Splice(sg.GammaLS(), **{"threshold": U, "terms": [sg.cat("group")], **other})
    # The mismatch check inspects each fold's specification, so the folds stay unfitted.
    folds = dataclasses.replace(result, estimators=[fold] * 3)
    with pytest.raises(EditorValueError, match="folds of another model"):
        edit(case.splice, train_data=case.train_data, cv=folds)


def test_run_cv_fits_with_the_offsets_of_the_rows_the_folds_index():
    """When ``cv_data=`` supplies a larger dataset than ``train_data=``, Run CV fits each fold
    with the CV rows' body and exceedance offsets rather than the training fit's offsets."""
    X, y, counts = book(3_000)
    arrays = {"body.mean": np.linspace(-0.3, 0.3, 3_000), "exceedance": np.cos(np.arange(3_000))}

    def rows(n):
        return X[:n], y[:n], counts[:n], {name: values[:n] for name, values in arrays.items()}

    def splice(n):
        group = sg.cat("group")
        return sg.Splice(
            sg.LogNormalLS(),
            threshold=U,
            terms=[group],
            exceedance_terms=[group],
            offsets=rows(n)[3],
        )

    result = sg.cross_validate(
        splice(3_000), X, y, cv=TWO_FOLDS, sample_weight=counts, error_score="raise"
    )
    fitted = splice(2_000).fit_reml(*rows(2_000)[:3])
    session = edit(fitted, train_data=rows(2_000), cv=result, cv_data=rows(3_000))
    assert run_cv_reason(session) is None
    run = run_cv(capture_cv_run(session), _Context())
    assert run.result.mean_scores == pytest.approx(result.mean_scores, rel=1e-9)


@pytest.mark.pins_behaviour
def test_run_cv_puts_an_edit_of_every_part_back_on_each_fold():
    """Pins that hand edits in the body, exceedance and tail are carried onto every fold as held curves,
    producing the same fold scores as fitting, editing and scoring each fold manually."""
    case, result = _case("split")
    session, plan, run = _edited_run()
    assert _report(session)["results"][0]["stale"]
    assert run.carried == tuple(sorted(EDITED))
    items = {item["name"]: item for item in run.terms}
    for key in EDITED:
        assert items[key]["held"] and items[key]["fold_gap"] is None
        for fold in items[key]["folds"]:
            np.testing.assert_allclose(fold["values"], items[key]["edited"], rtol=1e-6)
    assert not items["tail.scale:age"]["held"]
    train, test = result.fold_indices[1]
    X, y, counts = case.X, case.y, case.counts
    fold = model_with_edited_curves(
        result.estimators[1],
        plan.edited,
        X.iloc[train],
        y[train],
        counts[train],
        n_points=plan.n_points,
    )
    table = fold.scores(X.iloc[test], y[test], sample_weight=counts[test])
    row = run.result.fold_scores.loc[1]
    assert row["nll"] == pytest.approx(table["log"].sum() / counts[test].sum(), rel=1e-9)
    assert row["crps"] == pytest.approx(table["crps"].sum() / counts[test].sum(), rel=1e-9)
    for piece in ("body_", "exceedance_", "tail_"):
        assert getattr(fold, piece) is not getattr(result.estimators[1], piece)
    assert abs(run.result.mean_scores["nll"] - result.mean_scores["nll"]) > 1e-3


def test_run_cv_scores_a_reopened_splice_with_the_edits_it_was_saved_with():
    """Reopening a saved edited splice drops its saved hand edits in Run CV."""
    case, result = _case("split")
    session, _, run = _edited_run()
    saved = pickle.loads(pickle.dumps(session.to_model()))
    reopened = edit(saved, train_data=case.train_data, cv=result)
    before, after = run.result, run_cv(capture_cv_run(reopened), _Context()).result
    assert after.mean_scores["nll"] == pytest.approx(before.mean_scores["nll"], rel=1e-9)
    assert abs(after.mean_scores["nll"] - result.mean_scores["nll"]) > 1e-3


def test_the_widget_runs_cv_in_the_background_and_undo_makes_it_current_again():
    session = _open("split")
    _shift(session, "tail.scale:group", [0], 0.3)
    widget = session.widget()
    try:
        status = widget._job_status(widget._job_start("cv")["job_id"], wait=True)
        while status["status"] == "running":
            status = widget._job_status(status["job_id"], wait=True)
        assert status["status"] == "done" and status["result"]["headline"]["label"] == "Log score"
        report = widget._report("cv")
        assert [r["label"] for r in report["results"]] == ["As supplied", "Current model"]
        assert [r["stale"] for r in report["results"]] == [True, False]
        assert report["relativities"]["origin"] == "run"
        session.undo()
        assert [r["stale"] for r in widget._report("cv")["results"]] == [False, True]
        with pytest.raises(EditorValueError, match=re.escape(SPLICE_UNAVAILABLE["final_fit"])):
            widget._job_start("final_fit")
    finally:
        widget.close()


def test_cv_data_is_read_as_a_split_of_the_splice_is():
    """``cv_data=`` requires splice-keyed offsets and flags a fingerprint mismatch when its
    offset values differ from the cross-validated data."""
    case, result = _case("offset")
    X, y, counts, offsets = case.train_data
    assert run_cv_reason(_open("offset", cv_data=case.train_data)) is None
    moved = {"body.mean": offsets["body.mean"] + 0.5}
    session = _open("offset", cv_data=(X, y, counts, moved))
    assert run_cv_reason(session) == FINGERPRINT_MISMATCH.format(data="CV data", rows=len(y))
    with pytest.raises(EditorValueError) as refused:
        _open("offset", cv_data=(X, y, counts, offsets["body.mean"]))
    assert str(refused.value) == splice_open.OFFSETS_BY_NAME.format(
        names="body.mean, body.scale, tail.scale and tail.shape", split="cv", given="an array"
    )
