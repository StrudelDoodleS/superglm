"""Distribution-parameter profile jobs on the shared ``JobRunner``."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from superglm import Categorical, NegativeBinomial, Spline, SuperGLM
from superglm.editor import EditorSession
from superglm.editor.errors import EditorKeyError, EditorValueError


def _nb2_session() -> EditorSession:
    rng = np.random.default_rng(20261219)
    n = 240
    x = rng.uniform(0.0, 1.0, n)
    g = rng.choice(["a", "b", "c"], n)
    eta = 0.4 + 0.5 * np.sin(2.0 * np.pi * x) + 0.3 * (g == "b")
    theta = 2.0
    mu = np.exp(eta)
    y = rng.negative_binomial(theta, theta / (theta + mu)).astype(np.float64)
    frame = pd.DataFrame({"x": x, "g": g})
    model = SuperGLM(
        family=NegativeBinomial(theta=theta),
        selection_penalty=0.0,
        spline_penalty=0.1,
        features={"x": Spline(kind="ps", n_knots=5), "g": Categorical(base="first")},
    ).fit(frame, y)
    return EditorSession.from_model(model, terms=["x", "g"], train_data=(frame, y))


def _fake_nb_result(theta: float = 2.4) -> SimpleNamespace:
    return SimpleNamespace(
        theta_hat=theta,
        nll=0.25,
        evaluations=pd.DataFrame({"theta": [1.8, theta], "nll": [0.31, 0.25]}),
        _caution=None,
        _ci_cautions={},
    )


def test_profile_job_rejects_a_second_concurrent_run(monkeypatch):
    """Starting a second profile while one runs is refused rather than spawning two threads."""
    session = _nb2_session()
    entered, release = threading.Event(), threading.Event()

    def blocking_theta(self, X, y, *args, progress_callback=None, **kwargs):
        if progress_callback is not None:
            progress_callback("profiling", {"profile_trace": [{"theta": 1.8, "nll": 0.31}]})
        entered.set()
        assert release.wait(timeout=5.0)
        self.fit(X, y)
        return _fake_nb_result()

    monkeypatch.setattr(SuperGLM, "estimate_theta", blocking_theta)
    widget = session.widget()
    try:
        started = widget._start_profile_distribution_job("nb2_theta")
        assert entered.wait(timeout=5.0)
        with pytest.raises(EditorValueError, match="already running"):
            widget._start_profile_distribution_job("nb2_theta")
        release.set()
        done = widget._profile_distribution_status(started["job_id"], wait=True)
        assert done["status"] == "complete"
    finally:
        release.set()
        widget.close()


def test_profile_job_runs_off_the_widget_lock_and_refuses_moved_model(monkeypatch):
    """Profile search runs off ``widget._lock`` and refuses to overwrite a model that moved on."""
    session = _nb2_session()
    original_model = session.model
    entered, release = threading.Event(), threading.Event()

    def blocking_theta(self, X, y, *args, progress_callback=None, **kwargs):
        if progress_callback is not None:
            progress_callback("profiling", {"profile_trace": [{"theta": 1.8, "nll": 0.31}]})
        entered.set()
        assert release.wait(timeout=5.0)
        self.fit(X, y)
        return _fake_nb_result()

    monkeypatch.setattr(SuperGLM, "estimate_theta", blocking_theta)
    widget = session.widget()
    state_done = threading.Event()
    state_holder: list[dict] = []
    state_thread: threading.Thread | None = None
    try:
        started = widget._start_profile_distribution_job("nb2_theta")
        assert entered.wait(timeout=5.0)

        def read_state() -> None:
            state_holder.append(widget._state())
            state_done.set()

        state_thread = threading.Thread(target=read_state, daemon=True)
        state_thread.start()
        assert state_done.wait(timeout=0.5), "widget._state() blocked on the running profile search"
        assert state_holder[0]["model_revision"] == session.model_revision

        # Mutate the session while the search runs off-lock; publishing must refuse it.
        session.select_indices("g", [0])
        session.shift("g", 0.1)
        release.set()
        finished = widget._profile_distribution_status(started["job_id"], wait=True)
        assert finished["status"] == "error"
        assert "moved on" in (finished["error"] or "")
        assert session.model is original_model
        assert session.edited_terms() == ["g"]
    finally:
        release.set()
        if state_thread is not None:
            state_thread.join(timeout=5.0)
        widget.close()


def test_profile_job_can_be_cancelled_without_replacing_the_model(monkeypatch):
    """Cancelling a running profile aborts on the next progress check and publishes nothing."""
    session = _nb2_session()
    original_model = session.model
    entered, release = threading.Event(), threading.Event()

    def blocking_theta(self, *args, progress_callback=None, **kwargs):
        assert progress_callback is not None
        progress_callback("profiling", {"profile_trace": [{"theta": 1.8, "nll": 0.31}]})
        entered.set()
        assert release.wait(timeout=5.0)
        progress_callback("profiling", {"profile_trace": [{"theta": 2.4, "nll": 0.25}]})
        return _fake_nb_result()

    monkeypatch.setattr(SuperGLM, "estimate_theta", blocking_theta)
    widget = session.widget()
    try:
        started = widget._start_profile_distribution_job("nb2_theta")
        job_id = started["job_id"]
        assert entered.wait(timeout=5.0)

        cancelled = widget._job_cancel(job_id)
        assert cancelled["cancel_requested"] is True
        release.set()

        raw = widget._job_status(job_id, wait=True)
        formatted = widget._profile_distribution_status(job_id)
        assert raw["status"] == "cancelled"
        assert formatted["status"] == "error"
        assert formatted["phase"] == "cancelled"
        assert formatted["cancel_requested"] is True
        assert session.model is original_model
    finally:
        release.set()
        widget.close()


def test_closing_widget_cancels_running_profile_job_and_refuses_new_ones(monkeypatch):
    """``widget.close()`` cancels any running profile job and refuses subsequent starts."""
    session = _nb2_session()
    original_model = session.model
    entered, release = threading.Event(), threading.Event()

    def blocking_theta(self, *args, progress_callback=None, **kwargs):
        assert progress_callback is not None
        progress_callback("profiling", {"profile_trace": [{"theta": 1.8, "nll": 0.31}]})
        entered.set()
        assert release.wait(timeout=5.0)
        return _fake_nb_result()

    monkeypatch.setattr(SuperGLM, "estimate_theta", blocking_theta)
    widget = session.widget()
    try:
        started = widget._start_profile_distribution_job("nb2_theta")
        job_id = started["job_id"]
        assert entered.wait(timeout=5.0)

        widget.close()
        with pytest.raises(RuntimeError, match="closed"):
            widget._start_profile_distribution_job("nb2_theta")

        release.set()
        raw = widget._job_status(job_id, wait=True)
        assert raw["status"] == "cancelled"
        assert session.model is original_model
    finally:
        release.set()
        widget.close()


@pytest.mark.pins_behaviour
def test_profile_status_rejects_non_profile_job_id():
    """Pins that routing profile jobs through the shared ``JobRunner`` still rejects non-profile
    job ids on the profile status endpoint without waiting for the foreign job to finish.
    """
    session = _nb2_session()
    widget = session.widget()
    entered, release = threading.Event(), threading.Event()
    try:
        cv_id = widget._jobs.start(
            "cv",
            lambda _ctx: (entered.set(), release.wait(timeout=5.0)),
            lambda _val: {},
        )
        assert entered.wait(timeout=5.0)
        with pytest.raises(EditorKeyError, match="Unknown profile job"):
            widget._profile_distribution_status(cv_id, wait=True)
    finally:
        release.set()
        widget.close()


def test_profile_job_evicts_older_finished_jobs(monkeypatch):
    """Completed profile jobs share ``JobRunner`` eviction instead of growing unboundedly."""
    session = _nb2_session()

    def quick_theta(self, X, y, *args, **kwargs):
        self.fit(X, y)
        return _fake_nb_result()

    monkeypatch.setattr(SuperGLM, "estimate_theta", quick_theta)
    widget = session.widget()
    try:
        assert not hasattr(widget, "_profile_jobs")
        first = widget._start_profile_distribution_job("nb2_theta")["job_id"]
        assert widget._profile_distribution_status(first, wait=True)["status"] == "complete"
        second = widget._start_profile_distribution_job("nb2_theta")["job_id"]
        assert widget._profile_distribution_status(second, wait=True)["status"] == "complete"
        with pytest.raises(EditorKeyError, match="Unknown profile job"):
            widget._profile_distribution_status(first)
    finally:
        widget.close()
