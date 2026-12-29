"""Regression tests for editor term-payload caching, factor weight counting and metric reuse."""

import contextlib
import json
from enum import StrEnum

import numpy as np
import pandas as pd
import pytest

import superglm as sg
import superglm.editor.payloads as payloads
from superglm.editor import EditorSession, edit, terms
from superglm.editor._types import EditableTerm
from superglm.editor.errors import EditorClientError
from superglm.editor.evaluation import named_metrics_dataset
from superglm.editor.io import jsonable
from superglm.editor.metrics import compute_dataset_metrics
from superglm.editor.payloads import KeptTerms, session_payload
from superglm.editor.terms import _level_texts, term_weights_from_data
from tests._lss_editor_fixtures import lognormal_case, open_case
from tests._splice_editor_cases import compact_split_case as split_case

pytestmark = pytest.mark.usefixtures("stub_editor_server")

COMPACT = {"with_se": False, "n_points": 30}


def _glm_rows() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(20261227)
    n = 300
    X = pd.DataFrame({"x": rng.uniform(0, 10, n), "z": rng.uniform(0, 10, n)})
    X["band"], X["grade"] = rng.choice(list("ABCD"), n), rng.choice(list("abcde"), n)
    X["code"] = rng.choice([10, 20, 30], n)
    y = rng.gamma(4.0, np.exp(0.1 * X.x + 0.2 * (X.band == "B") + 0.05 * X.z) / 4.0)
    return X, y


def _glm_session() -> EditorSession:
    """Return a fitted SuperGLM session with smooths, factors, ordered levels and a reaching cap.

    The ``x`` smooth carries a relativity cap reaching its interaction with ``band``.
    """
    X, y = _glm_rows()
    x = sg.s("x", k=6, constraint=sg.Constraint.fit.cap(0.5, 2.0).with_interactions)
    band = sg.cat("band")
    grade = sg.OrderedCategorical(order=list("abcde"), basis=sg.Spline(kind="cr", k=4))
    main = [x, sg.s("z", k=6), band, sg.term("grade", grade), sg.cat("code")]
    model = sg.SuperGLM(family="gamma", terms=[*main, sg.interaction(x, band)]).fit(X, y)
    return edit(model, train_data=(X, y, None, None), **COMPACT)


SESSIONS = {
    "SuperGLM": _glm_session,
    "SuperLSS": lambda: open_case(lognormal_case(), **COMPACT),
    "Splice": lambda: edit(split_case().splice, train_data=split_case().train_data, **COMPACT),
}


def _moves(session, rng):
    """Return a random term name and a map of candidate editor moves on it.

    Moves a term does not support raise ``EditorClientError`` when called.
    """
    name = str(rng.choice(list(session.terms)))
    size = session.terms[name].size
    some = rng.choice(size, size=min(size, int(rng.integers(1, 4))), replace=False)
    levels = session.terms[name].levels or ["none"]
    return name, {
        "select": lambda: session.select_indices(name, some),
        "shift": lambda: session.select_indices(name, some).shift(name, 0.1),
        "undo": session.undo,
        "redo": session.redo,
        "order": lambda: session.select_indices(name, [1]).reorder_levels(name, target_index=0),
        "new levels": lambda: session.set_unseen(name, str(rng.choice(["base", "error"]))),
        "knots": lambda: session.stage_structural(
            "knots", name, {"count": int(rng.integers(4, 8)), "strategy": "uniform"}
        ),
        "group": lambda: session.stage_structural("collapse", name, {"levels": levels[-2:]}),
    }


def _text(payload) -> str:
    return json.dumps(jsonable(payload))


@pytest.mark.parametrize("kind", SESSIONS)
def test_a_payload_given_again_is_what_a_fresh_build_gives_after_any_move(kind):
    session, rng = SESSIONS[kind](), np.random.default_rng(3)
    kept, counts, again, done = KeptTerms(), {}, 0, set()
    shown = session_payload(session, counts, kept)
    for step in range(27):
        name, moves = _moves(session, rng)
        moves["handles"] = lambda: counts.__setitem__(name, int(rng.integers(4, 12)))
        if step % len(moves) == 0:
            order = rng.permutation(list(moves))
        move = str(order[step % len(moves)])
        with contextlib.suppress(EditorClientError):
            moves[move]()
            done.add(move)
        now = session_payload(session, counts, kept)
        assert _text(now) == _text(session_payload(session, counts)), (move, name)
        again += sum(now[each] is shown[each] for each in now)
        shown = now
    offered = {"select", "shift", "undo", "redo", "order", "handles"}
    assert done >= (offered if kind == "Splice" else offered | {"knots", "group"})
    assert again > 12 * len(shown)


def test_an_edit_that_moves_nothing_still_shows_the_curve_before_it():
    session, kept = _glm_session(), KeptTerms()
    assert session_payload(session, None, kept)["z"]["previous_y"] is None
    session.select_indices("z", [2])
    session_payload(session, None, kept)
    session.shift("z", 0.0)
    now = session_payload(session, None, kept)["z"]
    assert now["previous_y"] == now["y"]


def test_a_dragged_level_put_back_by_a_reset_is_drawn_back_in_its_place():
    """Resetting level order with nothing selected must redraw the levels in their original order.

    A level-order reset writes no history record and leaves selection unchanged, so a stale
    cached payload would leave the dragged order on screen.
    """
    session, kept = _glm_session(), KeptTerms()
    shown = []
    for move in (
        lambda: session.select_indices("code", [2]).reorder_levels("code", target_index=0),
        lambda: session.select_indices("code", []),
        lambda: session.reset_level_order("code"),
    ):
        move()
        term = session_payload(session, None, kept)["code"]
        assert _text(term) == _text(session_payload(session)["code"])
        shown.append((term["levels"], term["level_order_changed"]))
    dragged = (["30", "10", "20"], True)
    assert shown == [dragged, dragged, (["10", "20", "30"], False)]


@pytest.mark.parametrize("kind", SESSIONS)
def test_an_edit_builds_the_edited_term_alone(kind, monkeypatch):
    session, kept, built = SESSIONS[kind](), KeptTerms(), []
    session_payload(session, None, kept)
    build = payloads._term_payload
    monkeypatch.setattr(
        payloads, "_term_payload", lambda *args: built.append(args[1]) or build(*args)
    )
    # ``x`` carries a relativity cap reaching an interaction, so its slices always rebuild.
    reaching = ["x"] if kind == "SuperGLM" else []
    name = "z" if kind == "SuperGLM" else next(iter(session.terms))
    session_payload(session, None, kept)
    assert built == reaching

    session.select_indices(name, [2]).shift(name, 0.1)
    session_payload(session, None, kept)
    assert built == [*reaching, *reaching, name.removeprefix("body.")]


def test_a_model_fitted_again_in_place_is_drawn_from_its_new_fit():
    session, kept = _glm_session(), KeptTerms()
    before = session_payload(session, None, kept)
    X, y = _glm_rows()
    session.model.fit(X, y * np.exp(0.2 * (X.z > 5)))
    after = session_payload(session, None, kept)
    assert _text(after) == _text(session_payload(session))
    assert after["z"]["y"] != before["z"]["y"]


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    ("column", "levels"),
    [
        (["a", "b", "c", "b"], ["b", "a"]),
        ([1, 2, 1, 4], ["1.0", "2.0", "3.0"]),
        ([1.0, np.nan, 2.0, np.nan], ["1", "nan", "2.0"]),
        ([0.0, -0.0, 1.0, 0.0], ["-0.0", "0.0"]),
        (np.array([1, 1.0, True, "1", None], dtype=object), ["1", "1.0", "True", "None"]),
        ([True, False, True, True], ["False", "True"]),
        (["a", "b", "a", "b"], ["a", "a", "b"]),
    ],
    ids=["text", "numbers", "blanks", "signed zero", "mixed", "true and false", "one level twice"],
)
def test_a_levels_weight_is_the_sum_over_the_rows_whose_text_is_its_own(column, levels):
    """Pin that distinct-value aggregation matches row-by-row level weight sums.

    A mismatch across text, numeric, signed-zero, missing, mixed or repeated levels would draw
    wrong exposure bars under categorical terms in the editor.
    """
    weights = np.array([1.0, 2.0, 4.0, 8.0, 16.0])[: len(column)]
    term = EditableTerm("c", "categorical", *(np.zeros(len(levels)),) * 2, levels=levels)
    texts = _level_texts(column, levels)
    expected = [weights[texts == level].sum() for level in levels]
    found = term_weights_from_data(pd.DataFrame({"c": column}), weights, "c", term)
    np.testing.assert_array_equal(found, expected)
    assert found.sum() > 0


def test_a_factors_rows_are_named_once_per_distinct_value(monkeypatch):
    """Factor bar weights resolve level text once per distinct value rather than once per row.

    Resolving all 900 rows instead of the 3 distinct codes would slow down opening models with
    large datasets and many categorical terms.
    """
    named = []
    texts = terms._level_texts
    monkeypatch.setattr(
        terms, "_level_texts", lambda values, *a: named.append(len(values)) or texts(values, *a)
    )
    X, _ = _glm_rows()
    term = EditableTerm("code", "categorical", np.zeros(2), np.zeros(2), levels=["10", "20"])
    counts = term_weights_from_data(X, None, "code", term)
    np.testing.assert_array_equal(counts, [(X.code == 10).sum(), (X.code == 20).sum()])
    assert named == [3]


def test_an_unedited_model_is_scored_once_for_the_metrics():
    session = _glm_session()
    widget, scored = session.widget(), []
    score = widget._dataset_metrics_for_evidence
    try:
        widget._dataset_metrics_for_evidence = lambda *a: scored.append(a[0]) or score(*a)
        metrics = widget._metrics("deviance")
        assert metrics["edited"] == metrics["original"]
        assert scored == ["original"]
        session.select_indices("z", [2]).shift("z", 0.1)
        changed = widget._metrics("deviance")
        assert changed["edited"] != changed["original"]
        assert scored[1:] == ["original", "current"]
    finally:
        widget.close()


def test_a_model_fitted_again_in_place_is_scored_again():
    """Refitting the model object in place must recompute the current model's live metrics.

    Otherwise the editor would display the previous fit's score as the current model's score.
    """
    X, y = _glm_rows()
    model = sg.SuperGLM(family="poisson", terms=[sg.term("z", sg.Numeric())]).fit(X, y)
    session = edit(model, train_data=(X, y, None, None), validation_data=(X, y, None, None))
    widget = session.widget()
    try:
        first = widget._metrics("deviance", dataset="validation")
        model.fit(X, y * np.exp(0.2 * X.z))
        widget._state()
        again = widget._metrics("deviance", dataset="validation")
        rows = named_metrics_dataset(session, "validation")
        assert again["edited"] == compute_dataset_metrics(model, rows)["deviance"]
        assert again["edited"] != first["edited"]
    finally:
        widget.close()


def test_a_curve_drawn_on_another_centring_is_drawn_afresh():
    session, kept = _glm_session(), KeptTerms()
    session.set_unseen("code", "base")
    session_payload(session, None, kept)
    session.centering = "mean"
    assert _text(session_payload(session, None, kept)) == _text(session_payload(session))


def test_a_factor_of_labels_that_cannot_be_pickled_opens():
    """Models whose categorical labels come from a local class must open and update in the editor.

    A class defined inside a function has no importable name and cannot be pickled, so relying on
    pickling for payload caching would raise an error on open or leave edits stale.
    """

    class Cover(StrEnum):
        FULL = "full"
        PART = "part"

    X = pd.DataFrame({"cover": np.tile(np.array(list(Cover), dtype=object), 50)}, dtype=object)
    model = sg.SuperGLM(family="poisson", terms=[sg.cat("cover")]).fit(X, np.tile([3.0, 1.0], 50))
    session, kept = edit(model, train_data=(X, np.tile([3.0, 1.0], 50), None, None)), KeptTerms()
    session_payload(session, None, kept)
    session.select_indices("cover", [1]).shift("cover", 0.1)
    assert _text(session_payload(session, None, kept)) == _text(session_payload(session))
