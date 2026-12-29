"""The editor's splice session: opening through ``edit``, one history across the pieces, the
routing table and following the splice (stage 5b, T4).

The references are independent of the session: the opened pieces' own parameters moved by
hand and rebuilt with SciPy, a plain Python list model of one history, and the library's own
sentences. Every event is forced: a refit in place, a piece refitted outside, other rows.
"""

from __future__ import annotations

import functools
import inspect
import re
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import superglm as sg
from superglm.editor import EditorSession, edit
from superglm.editor.apply import materialize_edit_request
from superglm.editor.errors import EditorKeyError, EditorValueError
from superglm.editor.session import OPEN_SPLICE, EditorFitReplacedWarning
from superglm.editor.splice import open as splice_open
from superglm.editor.splice.availability import SPLICE_UNAVAILABLE
from superglm.editor.splice.session import (
    _EDITS_NOT_CARRIED,
    _NOT_FOLLOWED,
    _REFUSED_AS,
    HISTORY_MOVES,
    NO_CV_REPORT,
    SCORED_ON_ITS_ROWS,
    SPLICE_FOLLOW_CHANGES,
    SPLICE_ROUTES,
    Place,
    SpliceFollow,
    SpliceSession,
    _Entry,
)
from superglm.editor.splice.view import SpliceModelView
from tests._splice_editor_cases import U, _fit, book, build_case, compact_case
from tests._splice_editor_cases import compact_layer_case as layer_case
from tests._splice_editor_cases import compact_split_case as split_case

CASES = {"split": split_case, "layer": layer_case}
SPLIT_KEYS = [
    "body.mean:age",
    "body.mean:group",
    "body.scale:group",
    "exceedance:age",
    "exceedance:group",
    "exceedance:region",
    "tail.scale:age",
    "tail.scale:group",
]


def _open(case, **kwargs):
    kwargs.setdefault("train_data", case.train_data)
    kwargs.setdefault("with_se", False)
    kwargs.setdefault("n_points", 50)
    return edit(case.splice, **kwargs)


def _curves(session) -> dict[str, np.ndarray]:
    return {key: term.edited_log_effect.copy() for key, term in session.terms.items()}


# --------------------------------------------------------------------------- opening (A1, A3)


def test_edit_opens_a_splice_session_over_its_pieces():
    """``edit`` gives a splice session whose terms are its pieces' own, under splice keys in
    piece then parameter order, with every split and the amount unit reaching it."""
    case = split_case()
    X, y, counts = case.X, case.y, case.counts
    session = edit(
        case.splice,
        train_data=case.train_data,
        validation_data=(X.iloc[:500], y[:500], counts[:500]),
        amount_unit="EUR",
        with_se=False,
    )
    assert type(session) is SpliceSession
    assert session.model is session.reference_model
    assert session.model.splice is case.splice and session.model.amount_unit == "EUR"
    assert session._evaluation_data["validation"].n_obs == 500
    assert session.model._train is session._evaluation_data["train"]
    assert list(session.terms) == SPLIT_KEYS
    assert list(session.pieces) == ["body", "exceedance", "tail"]
    assert session.terms["exceedance:region"] is session.pieces["exceedance"].terms["region"]
    assert session.terms["tail.scale:age"] is session.pieces["tail"].terms["scale:age"]
    assert list(_open(layer_case()).pieces) == ["body", "tail"]


@pytest.mark.pins_behaviour
def test_opening_through_edit_refuses_in_each_sentence():
    """Pins each splice opening refusal raised through ``superglm.editor.edit`` so callers
    receive the expected message for every invalid argument."""
    case = split_case()
    X, y, counts = case.X, case.y, case.counts
    with pytest.raises(RuntimeError, match=re.escape(splice_open.UNFITTED)):
        edit(sg.Splice(sg.GammaLS(), threshold=U), train_data=(X, y, counts))
    refusals = [
        (splice_open.NEEDS_ROWS, {"train_data": None}),
        (splice_open.NATIVE_ONLY, {"centering": "mean"}),
        (
            splice_open.OTHER_ROW_COUNT.format(given=len(y) - 1, fitted=len(y)),
            {"train_data": (X.iloc[:-1], y[:-1], counts[:-1])},
        ),
        (splice_open.OTHER_COUNTS, {"train_data": (X, y)}),
    ]
    for sentence, kwargs in refusals:
        with pytest.raises(EditorValueError, match=re.escape(sentence)):
            edit(case.splice, **{"train_data": case.train_data, **kwargs})
    for name in ("bogus", "tail.scale:bogus"):
        with pytest.raises(
            EditorKeyError, match=re.escape(splice_open.NOT_FOUND.format(name=name))
        ):
            edit(case.splice, terms=[name], train_data=case.train_data)
    with pytest.raises(EditorValueError, match=re.escape(NO_CV_REPORT)):
        EditorSession.from_model(case.splice, train_data=case.train_data, cv_report={"folds": 5})
    # The same rows and the same counted rows, with two counted amounts swapped across the
    # threshold: only which rows lie above it changes.
    below = np.flatnonzero((counts > 0) & (y <= U))[0]
    above = np.flatnonzero((counts > 0) & (y > U))[0]
    swapped = y.copy()
    swapped[[below, above]] = y[[above, below]]
    with pytest.raises(EditorValueError) as refused:
        edit(case.splice, train_data=(X, swapped, counts))
    assert str(refused.value) == splice_open.OTHER_ABOVE.format(threshold=U)
    censored = compact_case("censored")
    with pytest.raises(EditorValueError, match=re.escape(splice_open.CENSORED.format(n=5))):
        edit(censored.splice, train_data=censored.train_data)


def test_interactions_and_columns_not_named_by_strings_are_refused_through_edit():
    interaction = compact_case("interaction")
    for name in ("body.mean:age:spread", "age:spread"):
        with pytest.raises(
            EditorValueError, match=re.escape(splice_open.INTERACTION.format(name=name))
        ):
            edit(interaction.splice, terms=[name], train_data=interaction.train_data)
    X, y, counts = book(300)
    X = X.rename(columns={"group": 7})
    splice = sg.Splice(sg.GammaLS(), threshold=U, terms=[sg.cat(7)], method="layer")
    _fit(splice, X, y, counts, lambdas={})
    with pytest.raises(EditorValueError, match=re.escape(splice_open.UNNAMED.format(column=7))):
        edit(splice, train_data=(X, y, counts))


def test_a_splice_opens_only_as_its_pieces():
    """The session's own constructor refuses a splice, or the editor's view of one, and says
    how to open it; only the splice session composes pieces. Mutation check: without the
    constructor's refusal ``EditorSession(splice, {})`` opens an empty session."""
    case = split_case()
    view = _open(case).model
    assert isinstance(view, SpliceModelView)
    for model in (case.splice, view):
        with pytest.raises(EditorValueError) as refused:
            EditorSession(model, {})
        assert str(refused.value) == OPEN_SPLICE
    with pytest.raises(EditorValueError, match=re.escape(OPEN_SPLICE)):
        SpliceSession(case.splice, {}, evaluation_data={})


# --------------------------------------------------------------------------- edits (A6, A22)


def _scipy_cdf(case, X, amounts):
    """Each row's spliced cdf at ``amounts``, rebuilt with SciPy from the opened pieces' own
    parameters moved by hand: body mean x e^0.1 on group B, tail scale x e^0.15 on group C and,
    in the split method, the chance above +0.2 on the logit scale on region R2."""
    splice = case.splice
    group = X["group"].astype(str).to_numpy()
    body = splice.body_.predict_parameters(X).to_numpy()
    mean = body[:, 0] * np.exp(0.1 * (group == "B"))
    k = 1.0 / body[:, 1] ** 2
    gamma = stats.gamma(k, scale=mean / k)
    tail = splice.tail_.predict_parameters(X).to_numpy()
    gpd = stats.genpareto(tail[:, 1], scale=tail[:, 0] * np.exp(0.15 * (group == "C")))
    if splice.method == "split":
        region = X["region"].astype(str).to_numpy()
        q = special.expit(special.logit(splice.exceedance_.predict(X)) + 0.2 * (region == "R2"))
        below = (1.0 - q) * gamma.cdf(np.minimum(amounts, U)) / gamma.cdf(U)
    else:
        q = gamma.sf(U)
        below = gamma.cdf(np.minimum(amounts, U))
    return below + q * gpd.cdf(np.maximum(amounts - U, 0.0))


def _edit_each_piece(session):
    session.select_levels("body.mean:group", ["B"]).shift("body.mean:group", 0.1)
    session.select_levels("tail.scale:group", ["C"]).shift("tail.scale:group", 0.15)
    if "exceedance" in session.pieces:
        session.select_levels("exceedance:region", ["R2"]).shift("exceedance:region", 0.2)


@pytest.mark.parametrize("method", ["split", "layer"])
def test_edits_in_the_session_change_the_splice_as_by_hand(method):
    """A6 end to end: an edit to a body, chance-above or tail-scale term changes the splice in
    force exactly as the same edit made to that piece by hand; the opened splice still answers
    bit for bit."""
    case = CASES[method]()
    splice = case.splice
    X = case.X.iloc[np.arange(0, len(case.y), 15)]
    before = splice.predict(X)
    session = _open(case)
    _edit_each_piece(session)
    edited = session.to_model()
    assert type(edited) is type(splice) and edited is not splice
    amounts = np.array([0.4 * U, U, 1.3 * U, 4.0 * U])
    actual = np.stack([edited.predict_cdf(X, np.full(len(X), a)) for a in amounts])
    np.testing.assert_allclose(actual, _scipy_cdf(case, X, amounts[:, None]), rtol=1e-10)
    np.testing.assert_array_equal(splice.predict(X), before)
    with pytest.raises(EditorValueError, match=re.escape(SCORED_ON_ITS_ROWS)):
        session.to_model(X=case.X)


@pytest.mark.parametrize("method", ["split", "layer"])
def test_an_unedited_session_gives_the_opened_splice(method):
    """A22: with nothing edited, or every edit taken back, the model is the opened splice."""
    case = CASES[method]()
    session = _open(case)
    assert session.to_model() is case.splice
    _edit_each_piece(session)
    assert session.to_model() is not case.splice
    for _ in session.pieces:
        session.undo()
    assert session.edited_terms() == []
    assert session.to_model() is case.splice


def test_save_model_writes_the_edited_splice_with_its_history(tmp_path):
    case = split_case()
    session = _open(case)
    plain = joblib.load(session.save_model(tmp_path / "plain"))
    assert type(plain) is type(case.splice) and plain._editor_history == []
    np.testing.assert_array_equal(plain.predict(case.X), case.splice.predict(case.X))
    session.select_levels("exceedance:region", ["R2"]).shift("exceedance:region", 0.2)
    session.select_levels("body.mean:group", ["B"]).shift("body.mean:group", 0.1)
    edited = joblib.load(session.save_model(tmp_path / "edited"))
    np.testing.assert_array_equal(edited.predict(case.X), session.to_model().predict(case.X))
    assert edited._editor_history == session.editor_history_records()
    assert [record["predictor"] for record in edited._editor_history] == [
        "exceedance",
        "body.mean",
    ]
    assert [record["term"] for record in edited._editor_history] == [
        "exceedance:region",
        "body.mean:group",
    ]


# --------------------------------------------------------------------------- one history (A7)


class _ListHistory:
    """One history as a plain list: each action is (term, every curve before, every curve
    after); a revert's term is None and its curves after are the opened ones."""

    def __init__(self, curves: dict[str, np.ndarray]) -> None:
        self.opened = {key: value.copy() for key, value in curves.items()}
        self.curves = dict(self.opened)
        self.done: list[tuple] = []
        self.undone: list[tuple] = []

    def act(self, term, after) -> None:
        self.done.append((term, self.curves, after))
        self.curves = after
        self.undone.clear()

    def shift(self, term, indices, delta) -> None:
        moved = self.curves[term].copy()
        moved[indices] = self.curves[term][indices] + delta
        self.act(term, {**self.curves, term: moved})

    def revert(self) -> None:
        self.act(None, dict(self.opened))

    def undo(self) -> None:
        if self.done:
            action = self.done.pop()
            self.curves = action[1]
            self.undone.append(action)

    def redo(self) -> None:
        if self.undone:
            action = self.undone.pop()
            self.curves = action[2]
            self.done.append(action)


def _agrees(session, model: _ListHistory, step: int) -> None:
    for key, term in session.terms.items():
        np.testing.assert_array_equal(term.edited_log_effect, model.curves[key], err_msg=f"{step}")
    done, undone = session.timeline_items()
    assert [item.term for item, _ in done] == [action[0] for action in model.done], step
    assert [item.term for item, _ in undone] == [action[0] for action in reversed(model.undone)]
    target = session.undo_target()
    assert (target is None) == (not model.done)
    if model.done:
        assert target.term == model.done[-1][0]


@pytest.mark.parametrize("method", ["split", "layer"])
def test_one_history_across_pieces_against_a_list_model(method):
    """A7: 200 seeded actions (edits on any piece, Undo, Redo, Revert) against one plain
    list. Undo takes back the latest action whichever piece it was in, Redo replays in order,
    a new edit after an Undo empties every piece's Redo, and Revert is one action. Mutation
    checks: Undo routed by piece order, and a new edit ending only its own piece's Redo."""
    session = _open(CASES[method](), n_points=30)
    model = _ListHistory(_curves(session))
    keys = list(session.terms)
    rng = np.random.default_rng(20261205)
    for step in range(200):
        action = rng.choice(["edit", "undo", "redo", "revert"], p=[0.45, 0.25, 0.22, 0.08])
        if action == "edit":
            key = keys[rng.integers(len(keys))]
            size = session.terms[key].size
            lo = int(rng.integers(size))
            indices = np.arange(lo, int(rng.integers(lo, size)) + 1)
            delta = float(rng.normal(0.0, 0.1))
            session.select_indices(key, indices).shift(key, delta)
            model.shift(key, indices, delta)
        elif action == "revert":
            session.revert_to_reference_model()
            model.revert()
        else:
            getattr(session, action)()
            getattr(model, action)()
        _agrees(session, model, step)
    assert {action[0] for action in model.done} - {None}, "the sequence never kept an edit"


def test_a_revert_is_one_action_across_every_piece():
    """Revert takes back every piece's edits at once; one Undo restores them all, and one Redo
    reverts again."""
    session = _open(split_case())
    opened = _curves(session)
    _edit_each_piece(session)
    edited = _curves(session)
    session.revert_to_reference_model()
    for key, curve in _curves(session).items():
        np.testing.assert_array_equal(curve, opened[key])
    done, _ = session.timeline_items()
    assert [item.term for item, _ in done][-1] is None and len(done) == 4
    assert session.undo_target().label == "revert to original model"
    session.undo()
    for key, curve in _curves(session).items():
        np.testing.assert_array_equal(curve, edited[key])
    assert session.redo_target().label == "revert to original model"
    session.redo()
    assert session.edited_terms() == []
    assert session.redo_target() is None


def test_a_change_that_ends_part_of_a_revert_ends_all_of_it():
    """After a revert is undone, a reset of a body term ends the body's Redo of its part of the
    revert, as a change ends a step's Redo in any session; the revert then leaves Redo whole,
    in every piece. Mutation check: a revert torn this way that leaves the other pieces' Redo
    in place."""
    session = _open(split_case())
    _edit_each_piece(session)
    session.revert_to_reference_model()
    session.undo()
    assert session.redo_target().label == "revert to original model"
    session.reset("body.mean:group")
    assert session.redo_target() is None
    assert [piece.redo_target() for piece in session.pieces.values()] == [None, None, None]
    assert _terms(session.timeline_items()[0]) == ["tail.scale:group", "exceedance:region"]
    session.redo()
    assert session.edited_terms() == ["exceedance:region", "tail.scale:group"]


def test_a_reset_that_changes_a_curve_ends_every_redo():
    """A7: a reset that changes a curve is a new action, as an edit is, though it takes no
    step of its own, so it ends every piece's Redo: undone edits in its own piece and others,
    and an undone revert. A reset that changes nothing ends nothing. Mutation check: a reset
    that leaves the other pieces' Redo lets the tail's undone edit come back."""
    body, scale, tail = "body.mean:group", "body.scale:group", "tail.scale:group"
    session = _open(split_case())
    session.select_levels(body, ["B"]).shift(body, 0.1)
    session.select_levels(scale, ["A"]).shift(scale, 0.05)
    session.select_levels(tail, ["C"]).shift(tail, 0.2)
    session.undo().undo()
    assert _terms(session.timeline_items()[1]) == [scale, tail]
    session.reset("exceedance:region")
    assert _terms(session.timeline_items()[1]) == [scale, tail]
    session.reset(body)
    assert session.timeline_items() == ([], [])
    assert [piece.redo_target() for piece in session.pieces.values()] == [None, None, None]
    session.redo()
    assert session.edited_terms() == []

    session = _open(split_case())
    _edit_each_piece(session)
    session.revert_to_reference_model()
    session.undo().undo()
    assert _terms(session.timeline_items()[1]) == ["exceedance:region", None]
    session.reset(tail)
    assert session.redo_target() is None
    assert [piece.redo_target() for piece in session.pieces.values()] == [None, None, None]
    assert _terms(session.timeline_items()[0]) == [body]
    session.redo()
    assert session.edited_terms() == [body]


def test_rebuilds_keep_the_sessions_with_se(monkeypatch):
    """A session opened with ``with_se=False`` shows no bands after a rebuild either: a
    splice's Revert, its Undo and its Redo, and a SuperGLM session's re-profiled fit. Mutation
    check: a structural step or a profile rebuilt at the default ``with_se=True`` shows bands."""
    session = _open(split_case())
    _edit_each_piece(session)
    for move in (session.revert_to_reference_model, session.undo, session.redo):
        move()
        assert [
            key for key, term in session.terms.items() if term.ci_lower_log_effect is not None
        ] == []

    rng = np.random.default_rng(20261205)
    X = pd.DataFrame({"x": rng.uniform(0.0, 10.0, 120), "g": rng.choice(["a", "b", "c"], 120)})
    y = np.sin(X["x"].to_numpy()) + 0.3 * (X["g"] == "b").to_numpy() + rng.normal(0.0, 0.1, 120)
    model = sg.SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=0.1,
        features={"x": sg.Spline(n_knots=6), "g": sg.Categorical(base="first")},
    )
    model.fit(X, y)

    def profiled(self, X, y, sample_weight=None, offset=None, **kwargs):
        self.fit(X, y, sample_weight=sample_weight, offset=offset)

    monkeypatch.setattr(type(model), "estimate_p", profiled)
    for with_se in (True, False):
        glm = EditorSession.from_model(model, train_data=(X, y, None), with_se=with_se)
        glm.reprofile_distribution("tweedie_p")
        assert glm.model is not model
        banded = [term.ci_lower_log_effect is not None for term in glm.terms.values()]
        assert banded == [with_se] * len(glm.terms), with_se


def _terms(items) -> list[str | None]:
    return [item.term for item, _ in items]


def test_undo_and_redo_of_one_term_stay_in_the_one_history():
    """``undo(term)`` takes back that term's latest edit in its own piece, and a plain Redo
    then puts back the latest undone, across pieces."""
    session = _open(split_case())
    key, tail = "body.mean:group", "tail.scale:group"
    session.select_levels(key, ["B"]).shift(key, 0.1)
    session.select_levels(tail, ["C"]).shift(tail, 0.15)
    session.select_levels(key, ["D"]).shift(key, 0.2)
    session.undo(key)
    done, undone = session.timeline_items()
    assert _terms(done) == [key, tail] and _terms(undone) == [key]
    session.redo(key)
    assert _terms(session.timeline_items()[0]) == [key, tail, key]
    session.undo(key)
    session.undo(key)
    done, undone = session.timeline_items()
    assert _terms(done) == [tail] and _terms(undone) == [key, key]
    session.redo()
    group = session.terms[key]
    b = group.levels.index("B")
    assert group.edited_log_effect[b] == group.original_log_effect[b] + 0.1
    assert (
        group.edited_log_effect[group.levels.index("D")]
        == (group.original_log_effect[group.levels.index("D")])
    )


# --------------------------------------------------------------------------- routes (A9)


def test_every_public_method_of_a_session_has_a_route():
    """The routing table classifies every public method of ``EditorSession``; a method added
    there and not here fails this walk. Composed and forwarded methods are the splice
    session's own, inherited ones are the base's."""
    public = {
        name
        for name, member in inspect.getmembers(EditorSession)
        if not name.startswith("_") and callable(member)
    }
    assert public == {name for name in SPLICE_ROUTES if not name.startswith("_")}
    assert set(SPLICE_ROUTES.values()) == {"forward", "compose", "inherit", "refuse"}
    for name, route in SPLICE_ROUTES.items():
        assert (name in vars(SpliceSession)) == (route != "inherit"), name
    assert set(_REFUSED_AS) == {name for name, route in SPLICE_ROUTES.items() if route == "refuse"}


def test_every_refuse_route_raises_its_sentence():
    session = _open(split_case())
    for name, tool in _REFUSED_AS.items():
        call = SpliceSession.load if name == "load" else getattr(session, name)
        with pytest.raises(EditorValueError) as refused:
            call("body.mean:group", model=session.model.splice)
        assert str(refused.value) == SPLICE_UNAVAILABLE[tool], name
    assert session.timeline_items() == ([], [])


def test_every_forward_route_reaches_only_the_terms_piece(monkeypatch):
    """Each forwarded call goes to the piece that holds the term, under that piece's own key,
    with its arguments; the composite answers for a piece that answered with itself."""
    session = _open(split_case())
    owners = {
        "body.mean:group": ("body", "mean:group"),
        "exceedance:region": ("exceedance", "region"),
        "tail.scale:age": ("tail", "scale:age"),
    }
    answer = object()
    for name in (name for name, route in SPLICE_ROUTES.items() if route == "forward"):
        for key, (owner, local) in owners.items():
            calls: list = []
            for piece, piece_session in session.pieces.items():

                def record(*args, _piece=piece, **kwargs):
                    calls.append((_piece, args, kwargs))
                    return answer

                monkeypatch.setattr(piece_session, name, record)
            assert getattr(session, name)(key, 1, flag=True) is answer, name
            assert calls == [(owner, (local, 1), {"flag": True})], name
            itself = session.pieces[owner]
            monkeypatch.setattr(itself, name, lambda *args, _s=itself, **kwargs: _s)
            assert getattr(session, name)(key) is session, name
            monkeypatch.undo()
    with pytest.raises(EditorKeyError, match=re.escape("Unknown editable term: 'body.mean:bogus'")):
        session.shift("body.mean:bogus", 0.1)
    narrow = _open(split_case(), terms=["body.mean:group"])
    with pytest.raises(EditorKeyError, match="Unknown editable term"):
        narrow.select_indices("tail.scale:age", [0])


#: Each editing route with the kind of term it acts on, the points it selects and its args.
_EDITS = {
    "shift": ("group", [1, 2], (0.1,)),
    "set_value": ("group", [1, 2], (0.3,)),
    "set_values": ("group", None, ([0, 2], [0.2, 0.4])),
    "weighted_average": ("group", [0, 1, 2], ()),
    "level_left": ("group", [0, 1, 2], ()),
    "level_right": ("group", [0, 1, 2], ()),
    "snap_highest": ("group", [0, 1, 2], ()),
    "snap_lowest": ("group", [0, 1, 2], ()),
    "linear_interpolate": ("age", range(3, 20), (1.0,)),
    "isotonic": ("age", "all", ("increasing",)),
    "smooth": ("age", range(3, 20), (1.0,)),
    "move_control_point": ("age", None, (1, 0.3)),
    "reset": ("group", [], ()),
}
_PIECE_KEYS = {
    "body": {"group": "body.mean:group", "age": "body.mean:age"},
    "exceedance": {"group": "exceedance:group", "age": "exceedance:age"},
    "tail": {"group": "tail.scale:group", "age": "tail.scale:age"},
}


@pytest.mark.parametrize("name", sorted(_EDITS))
def test_each_editing_route_changes_only_its_pieces_terms(name):
    session = _open(split_case(), n_points=30)
    kind, selection, args = _EDITS[name]
    for piece, keys in _PIECE_KEYS.items():
        key = keys[kind]
        if name == "reset":
            session.select_indices(key, [1]).shift(key, 0.5).clear_selection(key)
        before = _curves(session)
        if selection == "all":
            session.select_indices(key, np.arange(session.terms[key].size))
        elif selection is not None:
            session.select_indices(key, list(selection))
        assert getattr(session, name)(key, *args) is session
        after = _curves(session)
        moved = {other for other in after if not np.array_equal(after[other], before[other])}
        assert moved == {key}, (name, piece, moved)


def test_each_inherit_route_answers_on_a_splice():
    case = split_case()
    session = _open(case)
    key = "body.mean:group"
    session.select_levels(key, ["B"]).shift(key, 0.1)
    assert session.edited_terms() == [key]
    request = session.capture_materialization_request()
    assert request.base_model is session.model and list(request.terms) == [key]
    assert session.materialization_request_is_current(request)
    assert session.cached_materialized_model(session.edit_epoch) is None
    model = materialize_edit_request(request)
    assert session.publish_materialized_model(request, model)
    assert session.cached_materialized_model(session.edit_epoch) is model
    entry = session.timeline_items()[0][0][0].step_id
    session.set_step_note(entry, "  B moved  ")
    assert session.step_notes == {entry: "B moved"}
    assert session.editor_history_records()[0]["note"] == "B moved"
    with pytest.raises(EditorKeyError):
        session.set_step_note("nope", "x")
    session.select_levels(key, ["C"]).shift(key, 0.1)
    assert not session.materialization_request_is_current(request)
    widget = session.widget(mode="server")
    try:
        assert widget.session is session
    finally:
        widget.close()
    opened = SpliceSession.from_model(case.splice, train_data=case.train_data, with_se=False)
    assert type(opened) is SpliceSession and list(opened.terms) == SPLIT_KEYS


# --------------------------------------------------------------------------- the history table


def test_the_history_moves_walk_their_table():
    """Every (place, event) of the one history moves as ``HISTORY_MOVES`` declares, through its
    one writer; any other move is refused and leaves the entry where it was."""
    session = _open(layer_case())
    events = sorted({event for _, event in HISTORY_MOVES})
    for place in (None, Place.DONE, Place.UNDONE):
        for event in events:
            entry = _Entry("x", (("body", "x"),))
            if place is not None:
                session._move(entry, "act")
            if place is Place.UNDONE:
                session._move(entry, "undo")
            assert session._place(entry) is place
            if (place, event) in HISTORY_MOVES:
                session._move(entry, event)
                assert session._place(entry) is HISTORY_MOVES[place, event]
            else:
                with pytest.raises(RuntimeError, match="has no"):
                    session._move(entry, event)
                assert session._place(entry) is place
            if session._place(entry) is not None:
                session._move(entry, "forget")
    assert session._done == [] and session._undone == []


# --------------------------------------------------------------------------- following (§4.4)


def _parts(session) -> dict[str, object]:
    """The parts of a session ``SPLICE_FOLLOW_CHANGES`` names, read without following."""
    return {
        "pieces": tuple(map(id, session.pieces.values())),
        "terms": {key: id(term) for key, term in session.terms.items()},
        "history": (tuple(map(id, session._done)), tuple(map(id, session._undone))),
        "selection": {
            (piece, key): tuple(chosen)
            for piece, piece_session in session.pieces.items()
            for key, chosen in piece_session._selection.items()
        },
        "model_revision": session.model_revision,
    }


def _changed(before, after) -> set[str]:
    return {part for part in before if before[part] != after[part]}


def test_the_session_follows_its_splice_through_every_outcome():
    """``SpliceFollow`` walked with forced events: untouched, the session is in step; a refit
    in place restarts every piece on the new fit and drops the edits, with a notice, and
    drops a selection alone with the same notice; a piece refitted outside the splice refuses
    every public method in the library's words; a refit on other rows refuses; a refit on the
    session's rows restarts again. Mutation checks: a follow that keeps the pieces' edits
    across a refit, and one that warns only when there was history, fail here."""
    case = build_case("split", 500, fixed=True)
    splice, X, y, counts = case.splice, case.X, case.y, case.counts
    refit = functools.partial(_fit, splice, lambdas=splice.lambdas_)
    session = _open(case)
    _edit_each_piece(session)
    session.select_levels("tail.scale:group", ["A"])
    before = _parts(session)
    assert session._follow_fit_in_place() is SpliceFollow.IN_STEP
    assert _changed(before, _parts(session)) == set(SPLICE_FOLLOW_CHANGES[SpliceFollow.IN_STEP])

    refit(X, y, counts)
    with pytest.warns(EditorFitReplacedWarning, match=re.escape(_EDITS_NOT_CARRIED)):
        assert session._follow_fit_in_place() is SpliceFollow.RESTARTED
    after = _parts(session)
    assert _changed(before, after) == SPLICE_FOLLOW_CHANGES[SpliceFollow.RESTARTED]
    assert session._take_notice() == _EDITS_NOT_CARRIED
    assert session.edited_terms() == [] and session.timeline_items() == ([], [])
    assert session.pieces["body"].model.lss is splice.body_
    assert session.pieces["exceedance"].model is splice.exceedance_
    assert list(session.terms) == SPLIT_KEYS
    assert session.to_model() is splice

    refit(X, y, counts)
    with warnings.catch_warnings():
        warnings.simplefilter("error", EditorFitReplacedWarning)
        session.timeline_items()
    assert session._take_notice() is None

    # A selection alone, with no history, is dropped by a restart too, and says so.
    session.select_levels("body.mean:group", ["B"])
    assert session.timeline_items() == ([], [])
    refit(X, y, counts)
    with pytest.warns(EditorFitReplacedWarning, match=re.escape(_EDITS_NOT_CARRIED)):
        assert session._follow_fit_in_place() is SpliceFollow.RESTARTED
    assert session._take_notice() == _EDITS_NOT_CARRIED
    assert not any(
        np.size(chosen) for piece in session.pieces.values() for chosen in piece._selection.values()
    )

    rows = np.flatnonzero((counts > 0) & (y <= U))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splice.body_.fit(X.iloc[rows], y[rows], counts[rows], lambdas=1.0)
    with pytest.raises(ValueError) as library:
        splice.predict(X)
    sentence = str(library.value)
    assert "body was refitted outside the splice" in sentence
    before = _parts(session)
    for name, route in SPLICE_ROUTES.items():
        if name.startswith("_") or name in ("from_model", "load"):
            continue
        with pytest.raises(EditorValueError) as refused:
            getattr(session, name)()
        assert str(refused.value) == sentence, (name, route)
    assert _changed(before, _parts(session)) == set()
    with pytest.raises(EditorValueError) as opened:
        edit(splice, train_data=case.train_data)
    assert str(opened.value) == sentence

    refit(X.iloc[:-1], y[:-1], counts[:-1])
    reason = splice_open.OTHER_ROW_COUNT.format(given=len(y), fitted=len(y) - 1)
    with pytest.raises(EditorValueError) as refused:
        session.timeline_items()
    assert str(refused.value) == _NOT_FOLLOWED.format(reason=reason)

    refit(X, y, counts)
    assert session._follow_fit_in_place() is SpliceFollow.RESTARTED
    session.select_levels("body.mean:group", ["B"]).shift("body.mean:group", 0.1)
    assert session.to_model() is not splice
