"""Unit tests for the editor session ``Timeline`` state owner."""

from __future__ import annotations

import copy

import numpy as np

from superglm.editor._types import EditRecord, PendingStep, SessionState, StructuralStep
from superglm.editor.timeline import Timeline
from superglm.editor.unseen import UnseenChoice


def _edit(term: str, op: str = "shift", idx: tuple[int, ...] = (0, 1)) -> EditRecord:
    arr = np.asarray(idx, dtype=np.intp)
    return EditRecord(
        term=term,
        operation=op,
        indices=arr,
        before=np.zeros(arr.size, dtype=np.float64),
        after=np.ones(arr.size, dtype=np.float64),
    )


def _pending(term: str, history_position: int, label: str = "collapse") -> PendingStep:
    return PendingStep(
        operation="collapse",
        term=term,
        label=label,
        params={},
        draft_spec=None,
        history_position=history_position,
    )


def _state(timeline: Timeline, marker: str) -> SessionState:
    return SessionState(
        model=marker,
        terms={},
        selection={},
        level_orders={},
        history=list(timeline.history),
        redo_stack=list(timeline.redo_stack),
        pending=tuple(timeline.pending),
        pending_redo=tuple(timeline.pending_redo),
    )


def test_timeline_new_actions_clear_all_redo_stacks():
    """Recording an edit or staging a waiting change clears all three redo stacks."""
    tl = Timeline()
    tl.redo_stack.append(_edit("x"))
    tl.pending_redo.append(_pending("x", 0))
    tl.structure_redo.append(StructuralStep(_state(tl, "m0"), "refit_pending", None, "Refit"))

    tl.record_edit(_edit("x"))
    assert len(tl.history) == 1
    assert tl.redo_stack == []
    assert tl.pending_redo == []
    assert tl.structure_redo == []

    tl.redo_stack.append(_edit("y"))
    tl.pending_redo.append(_pending("y", 1))
    tl.structure_redo.append(StructuralStep(_state(tl, "m1"), "refit_pending", None, "Refit"))

    tl.stage_pending(_pending("y", 1))
    assert len(tl.pending) == 1
    assert tl.redo_stack == []
    assert tl.pending_redo == []
    assert tl.structure_redo == []


def test_timeline_interleaved_undo_redo_and_items_order():
    """Interleaved edits, waiting changes and structural steps undo/redo in exact reverse order."""
    tl = Timeline()
    e1 = _edit("x", "shift")
    tl.record_edit(e1)
    p1 = _pending("g", len(tl.history), "collapse g")
    tl.stage_pending(p1)
    e2 = _edit("x", "scale")
    tl.record_edit(e2)

    done, undone = tl.items()
    assert [(item, status) for item, status in done] == [
        (e1, "edit"),
        (p1, "waiting"),
        (e2, "edit"),
    ]
    assert undone == []

    # Undo walks e2 -> p1 -> e1.
    assert tl.undo_target() is e2
    idx = tl.latest_edit_index(None)
    assert idx is not None
    assert tl.undo_edit(idx) is e2
    assert tl.undo_target() is p1
    assert tl.undo_pending() is p1
    assert tl.undo_target() is e1
    idx = tl.latest_edit_index(None)
    assert idx is not None
    assert tl.undo_edit(idx) is e1
    assert tl.undo_target() is None

    done, undone = tl.items()
    assert done == []
    assert [(item, status) for item, status in undone] == [
        (e1, "edit"),
        (p1, "waiting"),
        (e2, "edit"),
    ]

    # Redo walks back in original order e1 -> p1 -> e2.
    assert tl.redo_target() is e1
    assert tl.redo_edit(None) is e1
    assert tl.redo_target() is p1
    assert tl.redo_pending() is p1
    assert tl.redo_target() is e2
    assert tl.redo_edit(None) is e2
    assert tl.redo_target() is None


def test_timeline_rewrite_history_shifts_pending_positions():
    """Dropping an earlier edit shifts pending positions; undo keeps pending_redo positions."""
    tl = Timeline()
    e0, e1 = _edit("x"), _edit("y")
    tl.record_edit(e0)
    tl.record_edit(e1)
    p_live = _pending("g", 2)
    p_undone = _pending("h", 2)
    tl.pending.append(p_live)
    tl.pending_redo.append(p_undone)

    # Undoing e0 shifts live pending down by 1, but leaves pending_redo untouched.
    tl.undo_edit(0)
    assert tl.history == [e1]
    assert tl.pending[0].history_position == 1
    assert tl.pending_redo[0].history_position == 2

    # Permanently dropping the remaining edit shifts both pending and pending_redo.
    tl.rewrite_history([None], undone=False)
    assert tl.history == []
    assert tl.pending[0].history_position == 0
    assert tl.pending_redo[0].history_position == 1


def test_timeline_rollback_staged_restores_redo_stacks():
    """Rolling back a staged change restores the exact redo stacks that staging cleared."""
    tl = Timeline()
    r_edit = _edit("x")
    r_pending = _pending("g", 0)
    r_step = StructuralStep(_state(tl, "m0"), "refit_pending", None, "Refit")
    tl.redo_stack.append(r_edit)
    tl.pending_redo.append(r_pending)
    tl.structure_redo.append(r_step)

    saved = tl.snapshot_redo()
    change = _pending("g", 0, "new")
    tl.stage_pending(change)
    assert tl.redo_stack == [] and tl.pending_redo == [] and tl.structure_redo == []

    tl.rollback_staged(change, saved)
    assert tl.pending == []
    assert tl.redo_stack == [r_edit]
    assert tl.pending_redo == [r_pending]
    assert tl.structure_redo == [r_step]


def test_timeline_clear_and_trim_preserve_unseen_choices():
    """Clearing or trimming a term's curve edits keeps ``UnseenChoice`` entries in ``history``."""
    tl = Timeline()
    curve_edit = _edit("g", idx=(0, 1, 2))
    choice = UnseenChoice(
        term="g",
        operation="set_unseen",
        indices=np.empty(0, dtype=np.intp),
        before=np.empty(0, dtype=np.float64),
        after=np.empty(0, dtype=np.float64),
        params={"unseen": "base", "previous": "error"},
    )
    tl.record_edit(curve_edit)
    tl.record_edit(choice)

    tl.trim_term_history("g", np.array([1], dtype=np.intp))
    assert len(tl.history) == 2
    assert tl.history[0].indices.tolist() == [0, 2]
    assert tl.history[1] is choice

    tl.clear_term_history("g")
    assert tl.history == [choice]


def test_timeline_swap_step_and_copy_isolation():
    """Swapping structural steps restores live stacks, and ``copy()`` isolates list mutations."""
    tl = Timeline()
    e1 = _edit("x")
    tl.record_edit(e1)
    before = _state(tl, "before")
    step = StructuralStep(before, "refit_pending", None, "Refit")
    tl.begin_fresh_live()
    tl.push_step(step)
    assert tl.history == [] and len(tl.structure_history) == 1

    undone = tl.swap_step(undo=True, capture_state=lambda: _state(tl, "after"))
    assert undone is step
    assert tl.history == [e1]
    assert tl.structure_history == [] and len(tl.structure_redo) == 1

    cloned = tl.copy()
    cloned.pending.append(_pending("g", 1))
    cloned.history.clear()
    assert tl.history == [e1]
    assert tl.pending == []


def test_editor_session_shallow_copy_does_not_alias_timeline():
    """``copy.copy(session)`` gives an independent ``Timeline`` so ``begin_refit`` cannot alias."""
    import pandas as pd

    from superglm import Categorical, SuperGLM
    from superglm.editor import EditorSession

    rng = np.random.default_rng(7)
    X = pd.DataFrame({"g": rng.choice(["a", "b", "c"], 60)})
    y = rng.poisson(1.5, 60).astype(np.float64)
    model = SuperGLM(
        family="poisson", selection_penalty=0.0, features={"g": Categorical(base="first")}
    ).fit(X, y)
    session = EditorSession.from_model(model, terms=["g"], train_data=(X, y))
    session.select_levels("g", ["a", "b"])
    session.stage_structural("collapse", "g", {"levels": ["a", "b"]})

    copied = copy.copy(session)
    assert copied._timeline is not session._timeline
    copied.pending = []
    assert len(session.pending) == 1


def test_timeline_remap_term_indices_and_live_identity():
    """``remap_term_indices`` accepts a dict mapping and live clear keeps list identity."""
    tl = Timeline()
    e_g = _edit("g", idx=(0, 2))
    e_other = _edit("x", idx=(0, 1))
    r_g = _edit("g", idx=(1,))
    tl.record_edit(e_g)
    tl.record_edit(e_other)
    tl.redo_stack.append(r_g)

    tl.remap_term_indices("g", {0: 2, 1: 0, 2: 1})
    assert e_g.indices.tolist() == [2, 1]
    assert r_g.indices.tolist() == [0]
    assert e_other.indices.tolist() == [0, 1]

    assert tl.latest_edit_index("g") == 0
    assert tl.redo_edit("x") is None
    assert tl.redo_edit("g") is r_g

    saved = tl.snapshot_live()
    old_history_id, old_redo_id, old_pending_id = (
        id(tl.history),
        id(tl.redo_stack),
        id(tl.pending),
    )
    tl.begin_fresh_live()
    tl.commit_cleared_live(saved)
    assert id(tl.history) == old_history_id and tl.history == []
    assert id(tl.redo_stack) == old_redo_id and tl.redo_stack == []
    assert id(tl.pending) != old_pending_id and tl.pending == []


def test_timeline_undo_and_redo_defer_append_until_apply_succeeds():
    """If ``apply`` raises, the destination stack does not receive the failed record."""
    tl = Timeline()
    e1 = _edit("x")
    tl.record_edit(e1)

    def boom(_record: EditRecord) -> None:
        raise IndexError("out of range")

    try:
        tl.undo_edit(0, apply=boom)
    except IndexError:
        pass
    assert tl.redo_stack == []

    tl.redo_stack.append(e1)
    try:
        tl.redo_edit(None, apply=boom)
    except IndexError:
        pass
    assert tl.history == []
