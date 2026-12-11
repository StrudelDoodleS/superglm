"""Refit as a background job: it runs beside the page, says where its search is, and can be stopped."""

import contextlib
import threading

import numpy as np
import pytest

from superglm.editor import widget as widget_module
from superglm.editor.errors import EditorValueError
from superglm.editor.jobs import JOB_MOVES, JobContext, JobRunner
from superglm.editor.payloads import session_payload
from tests._lss_editor_fixtures import open_case
from tests.test_editor_rules import CAP, FALLS_THEN_RISES, _change, _lss, _open

CASES = [(_open, "x", "z"), (lambda: open_case(_lss()), "mean:x", "theta:x")]


def _turned(opened, term, other):
    """A session with a turn to find waiting on ``term``, and a hand edit of ``other``."""
    session = opened()
    session.stage_structural("rules", term, _change(*FALLS_THEN_RISES))
    session.select_indices(other, [0])
    session.shift(other, 0.2)
    return session


@contextlib.contextmanager
def _refitting(session, monkeypatch):
    """A widget whose Refit's search waits at its second place for ``release``."""
    told, held, release = [], threading.Event(), threading.Event()
    progress = JobContext.progress

    def hold(context, phase, **details):
        progress(context, phase, **details)
        told.append(details["place"])
        if len(told) == 2:
            held.set()
            assert release.wait(60)

    monkeypatch.setattr(JobContext, "progress", hold)
    monkeypatch.setattr(widget_module, "_REFIT_ANSWER_S", 0.0)
    widget = session.widget()
    try:
        job = widget._refit_pending()["job"]
        assert held.wait(60)
        monkeypatch.setattr(widget_module, "_REFIT_ANSWER_S", 60.0)
        yield widget, job["job_id"], release, told
    finally:
        release.set()
        widget.close()


@pytest.mark.parametrize("case", CASES, ids=["glm", "lss"])
def test_a_refit_runs_off_the_lock_and_lands_as_the_callers_does(case, monkeypatch):
    session, twin = _turned(*case), _turned(*case)
    with _refitting(session, monkeypatch) as (widget, job_id, release, told):
        # A page still reads the session, and learns of the job and of how far it is.
        [running] = widget._state()["jobs_running"]
        assert (running["job_id"], running["kind"]) == (job_id, "refit")
        [_, place] = running["progress"]
        assert place["place"] == 2 < place["places"]
        assert session.structure_history == []
        release.set()
        landed = widget._refit_pending(job_id)
    assert told == list(range(1, place["places"] + 1))
    assert landed["timing"]["operation"] == "refit_pending"
    assert landed["state"]["pending"] == []

    twin.refit_pending()
    entries = [[step.label for step in of.structure_history] for of in (session, twin)]
    assert entries[0] == entries[1] and len(entries[0]) == 2  # the Refit, and the edit carried
    for name, curve in session_payload(twin).items():
        np.testing.assert_allclose(landed["state"]["terms"][name]["y"], curve["y"], rtol=1e-9)
    session.undo()
    session.undo()
    assert len(session.pending) == len(session.history) == 1


def test_a_stopped_refit_changes_nothing_and_keeps_no_other_waiting(monkeypatch):
    session = _turned(*CASES[0])
    model, [turn] = session.model, session.pending
    with _refitting(session, monkeypatch) as (widget, stopped, release, told):
        widget._job_cancel(stopped)
        monkeypatch.setattr(widget_module, "_REFIT_ANSWER_S", 0.0)
        assert widget._refit_pending(stopped)["job"]["cancel_requested"]
        assert session.model is model and session.pending == [turn]

        # The next lands while the stopped one is still at its second place, which is its last.
        monkeypatch.setattr(widget_module, "_REFIT_ANSWER_S", 60.0)
        session.undo()
        session.undo()
        session.stage_structural("rules", "z", _change(CAP))
        assert widget._refit_pending()["state"]["pending"] == []
        refitted = session.model
        [running] = [t for t in threading.enumerate() if t.name.endswith(stopped)]
        release.set()
        running.join(60)
        assert widget._jobs.latest("refit")["status"] == "done"
    assert told == [1, 2] and session.model is refitted


def test_a_refit_whose_changes_moved_on_is_refused_and_leaves_them(monkeypatch):
    session = _turned(*CASES[0])
    model = session.model
    with _refitting(session, monkeypatch) as (widget, job_id, release, _):
        step = session.stage_structural("rules", "area", _change(CAP))
        release.set()
        with pytest.raises(EditorValueError, match="moved on while the refit ran"):
            widget._refit_pending(job_id)
    assert session.model is model and session.pending[1:] == [step]


def test_two_stopped_jobs_that_still_run_keep_the_next_waiting():
    runner, end = JobRunner(name="test"), threading.Event()
    for _ in range(2):
        runner.cancel(runner.start("refit", lambda _: end.wait(60), dict))
    with pytest.raises(EditorValueError, match="still ending"):
        runner.start("refit", lambda _: None, dict)
    end.set()


@pytest.mark.parametrize("state", JOB_MOVES)
def test_a_job_moves_only_as_its_table_says(state):
    runner = JobRunner(name="test")
    for to in JOB_MOVES:
        runner._jobs["cv-1"] = {"status": state}
        assert runner._move("cv-1", to) == (to in JOB_MOVES[state])
        assert runner._jobs["cv-1"]["status"] == (to if to in JOB_MOVES[state] else state)
