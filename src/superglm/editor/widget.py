"""Notebook/editor frontend for editor sessions.

The default renderer is a tiny local HTML app served by the Python kernel. This
avoids custom Jupyter widget modules, which are often unavailable in VS Code.
"""

from __future__ import annotations

import atexit
import functools
import hashlib
import html
import io
import itertools
import json
import logging
import math
import os
import secrets
import threading
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from superglm._frame import as_eager_frame
from superglm.editor import metrics as metrics_module
from superglm.editor import persistence, rating_preview, staging
from superglm.editor.apply import materialize_edit_request, model_for_split_scoring
from superglm.editor.checks import (
    CHECK_REPORTS,
    GRAPH_ARGUMENTS,
    GRAPH_FACETS,
    NullReplicates,
    SimulationCancelled,
    check_body,
    check_input_kinds,
    check_inputs,
    check_report_payload,
    graph_arguments,
    null_replicates,
    offered_checks,
)
from superglm.editor.cv import (
    FINAL_NOT_RUN,
    FINAL_STALE,
    SUPERSEDED,
    CVRun,
    FinalFit,
    InForce,
    _fit_in_force,
    _fit_serial,
    capture_cv_run,
    capture_final_fit,
    headline_score,
    run_cv,
    run_final_fit,
)
from superglm.editor.display import directed_operation, display_for, spread_parameters
from superglm.editor.errors import (
    EditorClientError,
    EditorKeyError,
    EditorSupersededError,
    EditorValueError,
)
from superglm.editor.evaluation import (
    default_metrics_dataset,
    evaluation_datasets,
    named_metrics_dataset,
    training_export_dataset,
)
from superglm.editor.evaluation_cache import (
    DatasetMetricRequest,
    EvaluationCache,
    EvaluationKey,
    model_metric_signature,
)
from superglm.editor.evidence import EvidenceCoordinator, EvidenceKey
from superglm.editor.explain import glm_payload, risk_row
from superglm.editor.interaction_view import interaction_views
from superglm.editor.io import jsonable
from superglm.editor.jobs import INTERNAL_ERROR, JobContext, JobRunner
from superglm.editor.lss import is_lss
from superglm.editor.lss.availability import (
    require_available,
    session_availability,
    unavailable_evidence,
)
from superglm.editor.lss.panel import NOT_SUPERLSS, distribution_panel_payload
from superglm.editor.lss.risk import risk_payload
from superglm.editor.mean_checks import MEAN_REPORTS, response_kind, split_columns
from superglm.editor.metrics import metric_comparison_payload, metrics_payload
from superglm.editor.native_dialogs import open_directory_path
from superglm.editor.notebook import NotebookTransport, notebook_view_class
from superglm.editor.payloads import (
    KeptTerms,
    pending_payload,
    session_payload,
    timeline_payload,
    undo_redo_payload,
)
from superglm.editor.rating_preview import PREVIEW_IMPACT_BINS, RatingPreview
from superglm.editor.reports import report_metrics, report_payload, split_metrics_payload
from superglm.editor.rule_cost import rule_cost_job
from superglm.editor.server import EditorAppServer, create_editor_app
from superglm.editor.splice import panel as splice_panel
from superglm.editor.splice import risk as splice_risk
from superglm.editor.splice.availability import (
    SPLICE_UNAVAILABLE,
    splice_unavailable_evidence,
)
from superglm.editor.splice.payloads import splice_notice, splice_state_fields
from superglm.editor.splice.summary import splice_summary_payload
from superglm.editor.splice.validation import splice_diagnose_payload
from superglm.editor.splice.view import is_splice
from superglm.editor.summaries import offset_label_payload, summary_payload
from superglm.editor.threshold_checks import THRESHOLD_REPORTS
from superglm.inference.summary_levels import validate_level_display
from superglm.profiling._reporting import (
    cached_tweedie_profile_ci,
    reported_size,
)
from superglm.solvers import change_point_search

_LIVE_WIDGETS: set[EditorWidget] = set()
#: Threshold views' bodies a widget keeps (``_threshold_bodies``): about 60 KB each.
_THRESHOLD_BODIES = 8
#: Reports answered by one body, the model in force's, with no fitted body beside it.
_ONE_BODY = frozenset({"check_compare", *THRESHOLD_REPORTS})
# How long a Refit's route waits for the fit before it answers with the job.
_REFIT_ANSWER_S = 0.5
_LOGGER = logging.getLogger(__name__)

_EXPORT_MEDIA_TYPES = {
    "joblib": "application/octet-stream",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "final": "application/octet-stream",
    "structure": "application/json",
    "python": "text/x-python",
    "report": "text/html",
}
_EXPORT_DEFAULT_FILENAMES = {
    "joblib": "superglm_edited_model.joblib",
    "xlsx": "superglm_rating_tables.xlsx",
    "final": "superglm_final_model.joblib",
    "structure": "superglm_structure.json",
    "python": "superglm_model.py",
    "report": "superglm_report.html",
}
_EXCEL_NEEDS_TRAINING_DATA = (
    "Excel export requires train_data or retained fit data; "
    "validation/test data are not substituted."
)


@dataclass(frozen=True)
class ExportResult:
    """Complete revision-pinned export ready for download or disk."""

    data: bytes
    filename: str
    media_type: str
    model_revision: int
    validation_scope: str | None = None


def _normalise_export_format(format: str) -> str:
    """Normalize user-facing export aliases to canonical formats."""
    normalized = str(format).strip().lower().lstrip(".")
    if normalized in {"joblib", "model"}:
        return "joblib"
    if normalized in {"xlsx", "excel"}:
        return "xlsx"
    if normalized in {"final", "final_fit"}:
        return "final"
    if normalized in {"structure", "json"}:
        return "structure"
    if normalized in {"python", "py"}:
        return "python"
    if normalized in {"report", "html"}:
        return "report"
    raise EditorValueError(f"Unsupported export format: {format!r}")


def _safe_export_filename(format: str, filename: str | None) -> str:
    """Return a basename with the canonical suffix for ``format``."""
    name = filename or _EXPORT_DEFAULT_FILENAMES[format]
    if not name or Path(name).name != name or "/" in name or "\\" in name:
        raise EditorValueError("filename must not contain directory separators")
    if any(ord(character) < 32 or ord(character) == 127 for character in name):
        raise EditorValueError("filename must not contain control characters")
    suffix = Path(name).suffix.lower()
    expected = Path(_EXPORT_DEFAULT_FILENAMES[format]).suffix
    if suffix and suffix != expected:
        raise EditorValueError(f"filename extension must be {expected} for {format} exports")
    if not suffix:
        name = f"{name}{expected}"
    return name


class _FollowingLock:
    """The widget's re-entrant lock. Whoever takes it sees the session follow its model's fit
    first (``session.FitFollow``), so that move, like every other write, runs under the lock.
    """

    def __init__(self, session_of: Callable[[], Any]):
        self._lock = threading.RLock()
        self._session_of = session_of

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if not self._lock.acquire(blocking, timeout):
            return False
        try:
            self._session_of()._follow_fit_in_place()
        except BaseException:
            self._lock.release()
            raise
        return True

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> _FollowingLock:
        self.acquire()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._lock.release()

    def _is_owned(self) -> bool:
        """Whether the calling thread holds the lock (``RLock``'s own private check)."""
        return getattr(self._lock, "_is_owned")()


class _RequestSupersededError(Exception):
    """Raised when a model-in-force checkpoint sees the request's model has moved on."""

    def __init__(
        self,
        model_revision: int | None,
        request_sequence: int | None,
        in_force: str | None = None,
        *,
        status: str = "superseded",
    ) -> None:
        super().__init__(status)
        self.model_revision = model_revision
        self.request_sequence = request_sequence
        self.in_force = in_force
        self.status = status

    def payload(self) -> dict[str, Any]:
        """Turn this superseded checkpoint into the JSON reply the browser expects."""
        reply = _superseded_payload(self.model_revision, self.request_sequence, self.in_force)
        if self.status != "superseded":
            reply["status"] = self.status
        return reply


def _catch_superseded[**P](fn: Callable[P, dict[str, Any]]) -> Callable[P, dict[str, Any]]:
    """Convert any ``_RequestSupersededError`` raised inside ``fn`` into its reply payload."""

    @functools.wraps(fn)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> dict[str, Any]:
        try:
            return fn(*args, **kwargs)
        except _RequestSupersededError as exc:
            return exc.payload()

    return wrapped


class EditorWidget:
    """Lightweight iframe app for an :class:`EditorSession`.

    In ``"server"`` mode the app uses a local HTTP server rather than a custom
    Jupyter widget model. It renders in VS Code as plain HTML and updates the
    live Python session via JSON requests to the kernel process. That needs a
    browser on the kernel's machine; ``"notebook"`` mode runs the same app
    inside the notebook cell instead and carries its requests over widget
    messages, for hosted notebooks such as Databricks (see
    :mod:`superglm.editor.notebook`).
    """

    def __init__(self, session, *, mode: str | None = None, **kwargs: Any):
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected EditorWidget argument(s): {unknown}")
        self.mode = _display_mode(mode)
        if self.mode == "notebook":
            notebook_view_class()  # anywidget is optional: say so before starting anything
        self.session = session
        self.control_counts: dict[str, int] = {}
        self._offset_refit_model = None
        self._offset_refit_terms: list[str] = []
        self._offset_refit_labels: list[dict[str, Any]] = []
        # The share of the edit the refit undid (``_refit_share``), with the refit's lifetime.
        self._offset_refit_undo: dict[str, Any] | None = None
        self._offset_refit_revision: int | None = None
        # The Cross-validation tab's results, each kept with the revision it
        # ran on: a newer revision marks them stale rather than dropping them.
        self._cv_run: CVRun | None = None
        self._diagnose_folds: tuple[Any, list[dict[str, Any]]] | None = None
        # Keyed by the model and its fit in force (``cv._fit_in_force``).
        self._diagnose_all_rows: tuple[tuple[Any, Any], dict[str, Any] | None] | None = None
        self._final_fit: FinalFit | None = None
        # Counts the Run CV and Final fit jobs that ended, done, failed or cancelled: the
        # reports read their outcome but no other part of the state shows it, so a page that
        # missed a job's end sees this move.
        self._results_generation = 0
        # Run CV, Final fit, Refit and distribution profiling: one background job of each kind at
        # a time. A starter captures a job's inputs under the widget lock and returns its work
        # (run off the lock) and its publish step (which re-takes it).
        self._jobs = JobRunner(name=f"editor-{id(self):x}")
        self._job_starters: dict[
            str,
            Callable[[], tuple[Callable[[JobContext], Any], Callable[[Any], dict[str, Any]]]],
        ] = {"cv": self._cv_job, "final_fit": self._final_fit_job, "refit": self._refit_job}
        self._rating_preview: RatingPreview | None = None
        # Free-level comparisons and Unsmoothed lines by term, for the fit in
        # force. A hand edit changes neither, so only a new fit, its token,
        # puts them aside. An Unsmoothed line is its payload, or the sentence
        # that refused it.
        self._fit_model: Any = None
        self._fit_token = 0
        self._free_levels: dict[str, dict[str, Any]] = {}
        self._unsmoothed: dict[str, dict[str, Any] | str] = {}
        self._token = secrets.token_urlsafe(24)
        self._kept_terms = KeptTerms()
        self.terms = session_payload(session, self.control_counts, self._kept_terms)
        self.selected_term = next(iter(self.terms), "")
        self._state_generation = 0
        self._chart_generation = 0
        self._lock = _FollowingLock(lambda: self.session)
        self._closed = False
        self._evaluation_cache = EvaluationCache()
        # Four evidence lanes, each running one job at a time. The Editor lane retains every
        # waiting request for the model in force so multiple windows or panels do not supersede
        # each other; the other three lanes retain only the latest waiting request. They are
        # the Editor's (edit materialisation and scores), the checks', the threshold views' and
        # the rule comparisons', whose two refits hold no other up. A check's first
        # simulation on a held-out split runs for seconds, and on its own lane the Editor never
        # waits behind it; a threshold view reads every row at 200 thresholds, for seconds on a
        # large split, and on its own lane no check waits behind it.
        self._evidence = EvidenceCoordinator(f"editor-{id(self):x}", shared=True)
        self._check_evidence = EvidenceCoordinator(f"checks-{id(self):x}")
        self._threshold_evidence = EvidenceCoordinator(f"thresholds-{id(self):x}")
        self._rule_costs = EvidenceCoordinator(f"rules-{id(self):x}")
        # Set by ``close``: a running simulation reads it at each block of rows and stops, so
        # closing never waits for one and its worker ends within a block.
        self._closing = threading.Event()
        # The checks' evidence, read and written only by jobs on the check lane, which runs them
        # one at a time; it lives as long as the widget. Each entry keeps its fit's
        # ``_check_signature`` and inputs, and the fit and the split it was read from, both
        # compared by identity: two fits can hold the same arrays and read other designs. The
        # entries are the fitted model's body of each check, with the inputs it reads, on a
        # split, and on a split one simulation for the fitted model and one for a refit in
        # force, which the hand edits on each read. A body is kept only while its fit is the
        # opened model's, so a new fit's first body drops the bodies of the fit before.
        self._original_checks: dict[
            tuple[str, tuple[str, ...], str], tuple[tuple[Any, ...], Any, Any, dict]
        ] = {}
        self._check_replicates: dict[
            tuple[str, str], tuple[tuple[Any, ...], Any, Any, NullReplicates]
        ] = {}
        # The threshold views' bodies by their job's key (the model in force, the report, its
        # arguments, the split's name, and the opened model's fit serial and signature), so a
        # second window's ask, or an undo back to a model already read, reads none again. Read
        # and written only by jobs on the threshold lane, one at a time. Each entry keeps the
        # opened model's fit and the split it was read from, both compared by identity: a refit
        # or new rows read again. It holds the last ``_THRESHOLD_BODIES`` bodies of one fit, the
        # opened model's: a new fit's first body drops the others.
        self._threshold_bodies: OrderedDict[EvidenceKey, tuple[Any, Any, dict[str, Any]]] = (
            OrderedDict()
        )
        self._server: EditorAppServer | None = None
        self._notebook: NotebookTransport | None = None
        self.host: str | None = None
        self.port: int | None = None
        self.url: str | None = None
        self.app_url: str | None = None
        if self.mode == "notebook":
            self._notebook = NotebookTransport(create_editor_app(self), self._token)
        else:
            # A local iframe avoids Jupyter widget-extension dependencies while
            # still letting Python own the authoritative edit state.
            self._server = EditorAppServer(self)
            self.host, self.port = self._server.host, self._server.port
            self.url = f"http://127.0.0.1:{self.port}"
            self.app_url = f"{self.url}?token={self._token}"
            self._server.start()
        _LIVE_WIDGETS.add(self)

    def _repr_mimebundle_(self, include=None, exclude=None) -> dict[str, Any] | None:
        if self._notebook is None:
            return None
        return self._notebook.mimebundle()

    def _repr_html_(self) -> str | None:
        if self.app_url is None:
            return None
        src = html.escape(self.app_url, quote=True)
        display_url = html.escape(self.app_url, quote=True)
        return (
            "<div style='width:100%;max-width:1180px'>"
            f"<iframe src='{src}' width='100%' height='720' "
            "style='border:1px solid #d0d7de;border-radius:6px;background:white'></iframe>"
            "<div style='font:12px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;"
            "color:#57606a;margin-top:4px'>"
            f"SuperGLM editor running at <a href='{display_url}' target='_blank'>{display_url}</a>"
            "</div></div>"
        )

    def close(self) -> None:
        """Stop the local editor server, or the in-notebook view."""
        if self._closed:
            return
        self._closed = True
        _LIVE_WIDGETS.discard(self)
        self._closing.set()
        self._jobs.close()
        self._evidence.close()
        self._check_evidence.close()
        self._threshold_evidence.close()
        self._rule_costs.close()
        if self._server is not None:
            self._server.close()
        if self._notebook is not None:
            self._notebook.close()

    def _state(self) -> dict[str, Any]:
        with self._lock:
            self.terms = session_payload(self.session, self.control_counts, self._kept_terms)
            state = {
                "model_revision": self.session.model_revision,
                # Equal on two snapshots exactly when they hold one model: an undo gives back the
                # token the edit replaced, so evidence asked for before the edit is current again.
                "in_force": InForce.of(self.session).token,
                "fit_token": self._current_fit_token(),
                "selected_term": self.selected_term,
                "terms": self.terms,
                "interactions": interaction_views(self.session),
                "selection": {
                    name: self.session.selection(name).astype(int).tolist()
                    for name in self.session.terms
                },
                "undo_redo": undo_redo_payload(self.session),
                "timeline": timeline_payload(self.session),
                "pending": pending_payload(self.session),
                # With the live edits, this says whether Revert has anything to
                # change: a structural step or a re-profile each make it False.
                "in_force_is_original": self.session.model is self.session.reference_model,
                # What a refit in place could not carry over (``session.FitFollow``), once.
                "notice": self.session._take_notice(),
                # A job still running when the page loads, for its progress to pick up.
                "jobs_running": self._running_jobs(),
                # Why Export does not offer the Final fit model or the model report;
                # None where offered.
                "exports_off": {
                    "export_final": self._final_fit_off(),
                    "export_report": persistence.report_off(self.session),
                },
                "results_generation": self._results_generation,
            }
            if is_splice(self.session.model):
                state.update(splice_state_fields(self.session))
                state["notice"] = splice_notice(self.session, state["notice"])
            elif is_lss(self.session.model):
                state["unavailable"] = session_availability(self.session)
                state["spread_parameters"] = spread_parameters(self.session.model)
                state["response_kind"] = response_kind(self.session.model.lss.family)
                state["split_columns"] = split_columns(default_metrics_dataset(self.session))
            state["checks"] = offered_checks(self.session.model)
            state["check_inputs"] = check_input_kinds(self.session.model, self.session.terms)
            self._state_generation += 1
            state["state_generation"] = self._state_generation
            state["chart_generation"] = self._chart_generation
            return state

    def _select_term(self, term: str) -> None:
        if term not in self.session.terms:
            raise EditorKeyError(f"Unknown editable term: {term!r}")
        self.selected_term = term

    def _set_term(self, term: str) -> dict[str, Any]:
        with self._lock:
            self._select_term(term)
            return self._state()

    def _note_view(self, term: str, indices: list[int]) -> dict[str, Any]:
        """Record the term a page shows and its selection, which the page itself owns.

        An edit reads the selection from the session, and a reload starts from it.
        """
        with self._lock:
            self._select_term(term)
            self.session.select_indices(term, indices)
            # The note arrives while the page shows the term, before any edit of it.
            self.session._prepare_edit(term)
        return {"ok": True}

    def _select(self, term: str, indices: list[int]) -> dict[str, Any]:
        with self._lock:
            self._note_view(term, indices)
            return self._state()

    def _operate(self, operation: str, term: str | None = None) -> dict[str, Any]:
        with self._lock:
            if term is not None:
                self._select_term(term)
            target = self.selected_term
            operation, sign = directed_operation(self.session.model, target, operation)
            if operation in {"shift_up", "shift_down"}:
                self.session.shift(target, sign * self._step(target, operation == "shift_up"))
            elif operation in {"isotonic_increasing", "increasing"}:
                self.session.isotonic(target, "increasing")
            elif operation in {"isotonic_decreasing", "decreasing"}:
                self.session.isotonic(target, "decreasing")
            elif operation == "smooth":
                self.session.smooth(target, 1.0)
            elif operation == "average":
                self._average_relativity(target)
            elif operation in {"linearise", "linearize"}:
                self.session.linear_interpolate(target, strength=0.5)
            elif operation == "level_left":
                self.session.level_left(target)
            elif operation == "level_right":
                self.session.level_right(target)
            elif operation == "snap_highest":
                self.session.snap_highest(target)
            elif operation == "snap_lowest":
                self.session.snap_lowest(target)
            elif operation == "reset_order":
                self.session.reset_level_order(target)
            elif operation == "reset":
                self.session.reset(target)
            elif operation == "select_all":
                editable = self.session.terms[target]
                self.session.select_indices(target, np.arange(editable.size, dtype=np.intp))
            elif operation == "undo":
                self.session.undo()
            elif operation == "redo":
                self.session.redo()
            else:
                raise EditorValueError(f"Unknown editor operation: {operation!r}")
            # A fixed-offset refit is conditional on the current edited factors,
            # so any value-changing edit invalidates the stored refit result.
            if operation not in {"select_all", "reset_order"}:
                self._invalidate_refit()
            if operation != "select_all":
                self._chart_generation += 1
            return self._state()

    def _drag(
        self,
        term: str,
        indices: list[int],
        delta: float = 0.0,
        values: list[float] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._select_term(term)
            self.session.select_indices(term, indices)
            if values is None:
                self.session.shift(term, float(delta))
            else:
                shown = display_for(self.session.model, term)
                self.session.set_values(term, indices, shown.from_display(values))
            self._invalidate_refit()
            self._chart_generation += 1
            return self._state()

    def _control(
        self,
        term: str,
        handle_index: int,
        value: float,
        handle_count: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._select_term(term)
            if handle_count is not None:
                controls = self.session.control_points(term, n_handles=int(handle_count))
                self.control_counts[term] = int(controls["x"].size)
            self.session.move_control_point(
                term,
                int(handle_index),
                float(display_for(self.session.model, term).from_display(value)),
                n_handles=self.control_counts.get(term),
            )
            self._invalidate_refit()
            self._chart_generation += 1
            return self._state()

    def _set_control_count(self, term: str, count: int) -> dict[str, Any]:
        with self._lock:
            self._select_term(term)
            controls = self.session.control_points(term, n_handles=int(count))
            self.control_counts[term] = int(controls["x"].size)
            self._chart_generation += 1
            return self._state()

    def _step(self, term: str, up: bool) -> float:
        """Increase's or Decrease's change to ``term``'s effect: x1.05 or x0.95 on a
        relativity, plus or minus ``additive_step`` on a curve of the effect itself."""
        if display_for(self.session.model, term).kind == "additive":
            step = self.session.additive_step(term)
            return step if up else -step
        return float(np.log(1.05 if up else 0.95))

    def _average_relativity(self, term: str) -> None:
        # Average on the displayed relativity scale. This matches analyst
        # expectations for leveling factors better than averaging log effects.
        idx = self.session.selection(term)
        if idx.size == 0:
            raise EditorValueError(f"No points selected for term {term!r}.")
        idx = self.session._expand_collapsed_level_indices(term, idx)
        editable = self.session.terms[term]
        weights = np.ones(idx.size, dtype=np.float64)
        if editable.weights is not None:
            weights = np.asarray(editable.weights[idx], dtype=np.float64)
        if float(np.sum(weights)) <= 0.0:
            weights = None
        shown = display_for(self.session.model, term)
        value = float(
            np.average(shown.to_display(editable.edited_log_effect[idx]), weights=weights)
        )
        self.session.set_values(term, idx, np.full(idx.size, shown.from_display(value)))

    def _asked_is_in_force(self, model_revision: int | None, in_force: str | None) -> bool:
        """Whether a request names the model in force; the caller holds the lock.

        The page names it by its ``in_force`` token, which an undo gives back, so a request
        made before an edit and its undo still asks for the model in force. A caller that
        names only a revision is answered while that revision stands.
        """
        if in_force is not None:
            return in_force == InForce.of(self.session).token
        return model_revision is None or int(model_revision) == self.session.model_revision

    def _current_model_for_evidence(
        self, *, statistics: bool = True, expected: InForce | None = None
    ) -> tuple[Any, InForce]:
        """The model in force with its edits applied, and what it was made for.

        Materialized off the widget lock; ``(None, source)`` once ``source`` is no longer in
        force, or when newer work replaced it in the queue.
        """
        with self._lock:
            source = InForce.of(self.session)
            if expected is not None and source.token != expected.token:
                return None, expected
            if not source.edits:
                return self.session.model, source
            request = self.session.capture_materialization_request()
            assert request is not None

        # One model in force is one calculation: a request made after an edit and its undo
        # shares the one still running for it.
        key = EvidenceKey(source.token, "materialize", "statistics" if statistics else "predictor")

        def prepare_model():
            model = (
                self.session._materialize_current_statistics(request)
                if statistics
                else model_for_split_scoring(request.base_model, request.terms, request.dataset)
            )
            return {"model": model}

        made = self._ask_in_force(self._evidence, source, key, prepare_model)
        with self._lock:
            current = made is not None and source.describes(self.session)
            return (made["model"] if current else None), source

    def _ask_in_force(
        self,
        lane: EvidenceCoordinator,
        source: InForce,
        key: EvidenceKey,
        compute: Callable[[], dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Submit ``compute`` to ``lane`` only while ``source`` stays in force, returning ``None`` otherwise.

        Admits the work under ``self._lock`` so a stale request overtaken by an edit cannot
        enter the queue and supersede requests for the newer model in force.
        """
        with self._lock:
            if not source.describes(self.session):
                return None
            work = lane.submit(key, compute)
        outcome = work.result()
        return None if outcome.status == "superseded" else outcome.payload

    def _model_materialized_for_dataset(self, dataset) -> tuple[Any, InForce]:
        """Materialize the model in force against one purpose-specific dataset without caching it."""
        with self._lock:
            source = InForce.of(self.session)
            request = self.session.capture_materialization_request(
                dataset=dataset,
                include_unchanged=True,
            )
            assert request is not None

        model = materialize_edit_request(request)

        with self._lock:
            return (model if source.describes(self.session) else None), source

    def _require_asked_in_force(
        self,
        model_revision: int | None,
        request_sequence: int | None,
        in_force: str | None,
    ) -> None:
        """Raise ``_RequestSupersededError`` unless the asked revision or token is still in force."""
        if not self._asked_is_in_force(model_revision, in_force):
            raise _RequestSupersededError(model_revision, request_sequence, in_force)

    def _require_source_in_force(
        self,
        source: InForce,
        revision: int | None,
        request_sequence: int | None = None,
    ) -> None:
        """Raise ``_RequestSupersededError`` if ``source`` no longer describes the session."""
        if not source.describes(self.session):
            raise _RequestSupersededError(revision, request_sequence, source.token)

    @_catch_superseded
    def _metrics(
        self,
        metric: str,
        source: str | None = None,
        *,
        dataset: str | None = None,
        model_revision: int | None = None,
        request_sequence: int | None = None,
        in_force: str | None = None,
    ) -> dict[str, Any]:
        selected_source = "in_force" if source is None or source == "selected" else source
        with self._lock:
            calm = _unavailable_evidence(
                self.session.model,
                "metrics",
                model_revision=self.session.model_revision,
                request_sequence=request_sequence,
                metric=metric,
                source=selected_source,
            )
        if calm is not None:
            return calm
        with self._lock:
            revision = self.session.model_revision
            self._require_asked_in_force(model_revision, request_sequence, in_force)
            reference_model = getattr(self.session, "reference_model", self.session.model)
            model_source = InForce.of(self.session)
            eval_dataset = named_metrics_dataset(self.session, dataset)
            if reference_model is None or eval_dataset is None:
                return {
                    **metrics_payload(
                        self.session,
                        metric,
                        source=selected_source,
                        dataset=dataset,
                        model_revision=revision,
                        request_sequence=request_sequence,
                    ),
                    "in_force": model_source.token,
                }

        if selected_source == "original":
            selected_model = reference_model
        else:
            selected_model, model_source = self._current_model_for_evidence(
                statistics=False, expected=model_source
            )
        if selected_model is None:
            raise _RequestSupersededError(revision, request_sequence, model_source.token)

        with self._lock:
            self._require_source_in_force(model_source, revision, request_sequence)
            # The reply is for the model checked here, so it carries that model's revision.
            revision = self.session.model_revision

        original_metrics = self._dataset_metrics_for_evidence(
            "original", reference_model, eval_dataset, model_source
        )
        if original_metrics is None:
            raise _RequestSupersededError(revision, request_sequence, model_source.token)
        edited_metrics: dict[str, float | str]
        if selected_model is reference_model:
            edited_metrics = original_metrics
        else:
            current_metrics = self._dataset_metrics_for_evidence(
                "current", selected_model, eval_dataset, model_source
            )
            if current_metrics is None:
                raise _RequestSupersededError(revision, request_sequence, model_source.token)
            edited_metrics = current_metrics
        payload = metric_comparison_payload(
            metric,
            eval_dataset,
            original_metrics,
            edited_metrics,
            model_revision=revision,
            request_sequence=request_sequence,
        )
        with self._lock:
            self._require_source_in_force(model_source, revision, request_sequence)
        payload["in_force"] = model_source.token
        return payload

    def _dataset_metrics_for_evidence(
        self,
        role: Literal["original", "current"],
        model,
        dataset,
        source: InForce,
    ) -> dict[str, float | str] | None:
        """``model``'s scores on ``dataset``, or None once ``source`` is no longer in force.

        The scores are cached for the revision they were asked at, and returned while their
        model is in force even after the revision moved on.
        """
        self._validate_dataset_offset(dataset, model=model)
        with self._lock:
            if not source.describes(self.session):
                return None
            revision = self.session.model_revision
            dataset_epoch = self.session.dataset_epoch if dataset.name == "train" else 0
            dataset_sig = _dataset_content_signature(dataset)
            self._evaluation_cache.advance_current_revision(revision)
            key = EvaluationKey(
                role=role,
                model_revision=0 if role == "original" else revision,
                dataset_epoch=dataset_epoch,
                split=dataset.name,
                metric_signature=(*_scored_fit(role, model), dataset_sig),
            )
            cached = self._evaluation_cache.get(key)
            if cached is not None:
                return cached
            request = DatasetMetricRequest(key=key, model=model, dataset=dataset)

        evidence_key = EvidenceKey(
            source.token,
            "score",
            f"{role}:{dataset.name}:{dataset_epoch}:{request.key.metric_signature!r}",
        )

        def compute_metrics(request: DatasetMetricRequest = request) -> dict[str, Any]:
            metrics, scores = metrics_module.compute_dataset_metrics(
                request.model, request.dataset, keep_scores=True
            )
            return {"metrics": metrics, "scores": scores}

        scored = self._ask_in_force(self._evidence, source, evidence_key, compute_metrics)
        if scored is None:
            return None
        values = scored["metrics"]
        with self._lock:
            if not source.describes(self.session):
                return None
            if revision == self.session.model_revision:
                self._evaluation_cache.put(request.key, values, scored.get("scores"))
            return dict(values)

    def _validate_dataset_offset(self, dataset, *, model=None) -> None:
        """Refuse a cached or live read when a SuperGLM split's Series offset was mutated out of order."""
        target = self.session.model if model is None else model
        if dataset is None or dataset.offset is None or is_lss(target) or is_splice(target):
            return
        from superglm.model.input_validation import check_offset_index

        check_offset_index(dataset.offset, as_eager_frame(dataset.X))

    def _paired_for_evidence(
        self, edited, reference, dataset, source: InForce
    ) -> dict[str, Any] | None:
        """``edited``'s paired changes against ``reference`` on ``dataset``
        (``metrics.paired_metrics``), or None once ``source`` is no longer in force.

        Computed on the Editor's lane and kept in the evaluation cache's current map beside the
        revision's scalars, keyed by both models' metric signatures, and cleared with them. The
        per-row scores the two models' scalars were summed from, where the cache holds them,
        are paired rather than scored again.
        """
        self._validate_dataset_offset(dataset, model=edited)
        with self._lock:
            if not source.describes(self.session):
                return None
            revision = self.session.model_revision
            dataset_epoch = self.session.dataset_epoch if dataset.name == "train" else 0
            dataset_sig = _dataset_content_signature(dataset)
            self._evaluation_cache.advance_current_revision(revision)
            scores = tuple(
                self._evaluation_cache.scores(
                    EvaluationKey(
                        role=role,
                        model_revision=0 if role == "original" else revision,
                        dataset_epoch=dataset_epoch,
                        split=dataset.name,
                        metric_signature=(*_scored_fit(role, model), dataset_sig),
                    )
                )
                for role, model in (("current", edited), ("original", reference))
            )
            key = EvaluationKey(
                role="current",
                model_revision=revision,
                dataset_epoch=dataset_epoch,
                split=dataset.name,
                metric_signature=(
                    "paired",
                    model_metric_signature(edited),
                    _scored_fit("original", reference),
                    dataset_sig,
                ),
            )
            cached = self._evaluation_cache.get(key)
            if cached is not None:
                return cached
        evidence_key = EvidenceKey(
            source.token, "paired", f"{dataset.name}:{dataset_epoch}:{key.metric_signature!r}"
        )

        def compute_paired() -> dict[str, Any]:
            return {"paired": metrics_module.paired_metrics(edited, reference, dataset, scores)}

        scored = self._ask_in_force(self._evidence, source, evidence_key, compute_paired)
        if scored is None:
            return None
        values = scored["paired"]
        with self._lock:
            if not source.describes(self.session):
                return None
            if revision == self.session.model_revision:
                self._evaluation_cache.put(key, values)
            return dict(values)

    @_catch_superseded
    def _summary(
        self,
        source: str,
        *,
        level_display: str = "expanded",
        model_revision: int | None = None,
        request_sequence: int | None = None,
        in_force: str | None = None,
    ) -> dict[str, Any]:
        if source == "selected":
            source = "in_force"
        if source in {"edited", "collapse"}:
            source = "in_force"
        source = source if source in {"original", "in_force", "refit"} else "in_force"
        if is_splice(self.session.model):
            return self._splice_summary(
                source,
                model_revision=model_revision,
                request_sequence=request_sequence,
                in_force=in_force,
            )
        with self._lock:
            calm = unavailable_evidence(
                self.session.model,
                "summary",
                model_revision=self.session.model_revision,
                request_sequence=request_sequence,
                source=source,
                level_display=level_display,
            )
        if calm is not None:
            return calm

        with self._lock:
            current_revision = self.session.model_revision
            self._require_asked_in_force(model_revision, request_sequence, in_force)
            asked = InForce.of(self.session)
            # A notebook-side edit advances the revision without passing through
            # this widget, so a stored fixed-offset refit can outlive its edits.
            if self._offset_refit_revision != current_revision:
                self._invalidate_refit()

        offset_terms_override: list[str] | None = None
        offset_labels_override: list[dict[str, Any]] | None = None
        revision = current_revision
        if source == "in_force":
            model, in_force_source = self._current_model_for_evidence(expected=asked)
            if model is None:
                raise _RequestSupersededError(revision, request_sequence, in_force_source.token)
        else:
            with self._lock:
                in_force_source = InForce.of(self.session)
                if source == "original":
                    model = self.session.reference_model
                else:
                    model = self._offset_refit_model
                    offset_terms_override = list(self._offset_refit_terms)
                    offset_labels_override = list(self._offset_refit_labels)

        payload = summary_payload(
            self,
            source,
            model_override=model,
            offset_terms_override=offset_terms_override,
            offset_labels_override=offset_labels_override,
            level_display=level_display,
        )
        with self._lock:
            self._require_source_in_force(in_force_source, revision, request_sequence)
            revision = self.session.model_revision
        payload["model_revision"] = revision
        payload["request_sequence"] = request_sequence
        payload["in_force"] = in_force_source.token
        return payload

    def _splice_summary(
        self,
        source: str,
        *,
        model_revision: int | None,
        request_sequence: int | None,
        in_force: str | None,
    ) -> dict[str, Any]:
        """The Summary tab's splice payload (``kind: "splice"``), which the threshold card reads
        too: the opened splice's figures and the share above the threshold of the splice in
        force, or of the opened splice for ``source="original"``."""
        with self._lock:
            self._require_asked_in_force(model_revision, request_sequence, in_force)
            asked = InForce.of(self.session)
            view = self.session.model
        model = view
        if source != "original":
            # The share is the edited splice's; predictions alone give it.
            model, asked = self._current_model_for_evidence(statistics=False, expected=asked)
            if model is None:
                raise _RequestSupersededError(model_revision, request_sequence, asked.token)
        payload = splice_summary_payload(view, model)
        with self._lock:
            self._require_source_in_force(asked, model_revision, request_sequence)
            revision = self.session.model_revision
        return {
            **payload,
            "source": source,
            "model_revision": revision,
            "request_sequence": request_sequence,
            "in_force": asked.token,
        }

    @_catch_superseded
    def _report(
        self,
        report: str = "validation",
        *,
        inputs: Sequence[str] | None = None,
        model_revision: int | None = None,
        request_sequence: int | None = None,
        in_force: str | None = None,
    ) -> dict[str, Any]:
        """The ``/report`` payload of ``report``. ``inputs`` are the arguments a check of
        ``GRAPH_ARGUMENTS`` reads, as many as it takes; any other report takes none."""
        graph_inputs = _graph_inputs(report, inputs)
        with self._lock:
            revision = self.session.model_revision
            self._require_asked_in_force(model_revision, request_sequence, in_force)
            asked = InForce.of(self.session)
        if report in CHECK_REPORTS or report in GRAPH_ARGUMENTS or report in GRAPH_FACETS:
            return self._check_report(
                report,
                graph_inputs=graph_inputs,
                model_revision=model_revision,
                request_sequence=request_sequence,
                in_force=in_force,
            )
        if is_splice(asked.model) and report in ("final", "diagnose"):
            return self._splice_report(report, revision, request_sequence, asked)
        if report in ("cv", "diagnose"):
            # Each captures what it reads, and the model in force with it, under one hold of
            # the lock; the payload names that model.
            payload = report_payload(self, report, request_sequence=request_sequence)
            with self._lock:
                if payload["in_force"] != InForce.of(self.session).token:
                    raise _RequestSupersededError(
                        payload["model_revision"], request_sequence, payload["in_force"]
                    )
            return payload
        edited_model, source = self._current_model_for_evidence(
            statistics=report == "final" and not is_lss(asked.model), expected=asked
        )
        if edited_model is None:
            raise _RequestSupersededError(revision, request_sequence, source.token)

        with self._lock:
            self._require_source_in_force(source, revision, request_sequence)
            revision = self.session.model_revision
            datasets = tuple(evaluation_datasets(self.session))
            final_fit = self._final_fit
            reference_model = getattr(self.session, "reference_model", self.session.model)
            # The report's flags are decided here, with the model it describes: an edit and its
            # undo while it is built put that model back, so they must not change what it says.
            compares_edit = reference_model is not self.session.model or bool(source.edits)
            final_fit_stale = (
                None if final_fit is None else not final_fit.source.describes(self.session)
            )
            if reference_model is None:
                return {
                    **report_payload(
                        self,
                        report,
                        model_revision=revision,
                        request_sequence=request_sequence,
                        compares_edit=compares_edit,
                        final_fit_stale=final_fit_stale,
                    ),
                    "in_force": source.token,
                }

        metric_pairs: dict[str, tuple[dict[str, float | str], dict[str, float | str]]] = {}
        for eval_dataset in datasets:
            original = self._dataset_metrics_for_evidence(
                "original", reference_model, eval_dataset, source
            )
            if original is None:
                raise _RequestSupersededError(revision, request_sequence, source.token)
            # The model in force is the reference itself until something changes it: score it once.
            edited = (
                original
                if edited_model is reference_model
                else self._dataset_metrics_for_evidence(
                    "current", edited_model, eval_dataset, source
                )
            )
            if edited is None:
                raise _RequestSupersededError(revision, request_sequence, source.token)
            metric_pairs[eval_dataset.name] = (original, edited)
        paired: dict[str, dict[str, Any]] = {}
        if compares_edit and edited_model is not reference_model:
            for eval_dataset in datasets:
                scored = metric_pairs[eval_dataset.name]
                if eval_dataset.name == "train" or any("error" in pair for pair in scored):
                    continue
                found = self._paired_for_evidence(
                    edited_model, reference_model, eval_dataset, source
                )
                if found is None:
                    raise _RequestSupersededError(revision, request_sequence, source.token)
                if found:  # a family whose Validation metrics compare cannot pair has no ±
                    paired[eval_dataset.name] = found
        splits = split_metrics_payload(
            datasets, metric_pairs, report_metrics(reference_model), paired
        )
        payload = report_payload(
            self,
            report,
            splits=splits,
            model_revision=revision,
            request_sequence=request_sequence,
            model_override=edited_model,
            final_fit=final_fit,
            compares_edit=compares_edit,
            final_fit_stale=final_fit_stale,
        )
        with self._lock:
            self._require_source_in_force(source, revision, request_sequence)
        payload["in_force"] = source.token
        return payload

    def _splice_report(
        self, report: str, revision: int, request_sequence: int | None, asked: InForce
    ) -> dict[str, Any]:
        """A splice's Final fit page, which says it is not offered yet, and its Smoothing search:
        each piece's own search."""
        if report == "diagnose":
            payload = splice_diagnose_payload(
                asked.model, model_revision=revision, request_sequence=request_sequence
            )
        else:
            payload = splice_unavailable_evidence(
                "final_fit",
                report=report,
                title="Final Fit Report",
                model_revision=revision,
                request_sequence=request_sequence,
                note=SPLICE_UNAVAILABLE["final_fit"],
            )
        with self._lock:
            self._require_source_in_force(asked, revision, request_sequence)
        return {**payload, "in_force": asked.token}

    def _check_report(
        self,
        report: str,
        *,
        graph_inputs: tuple[str, ...],
        model_revision: int | None,
        request_sequence: int | None,
        in_force: str | None,
    ) -> dict[str, Any]:
        """``report``, one of ``CHECK_REPORTS``, ``GRAPH_ARGUMENTS`` or ``GRAPH_FACETS`` with the
        ``graph_inputs`` it reads, for the model in force and, after an edit, the fitted model,
        on the default split. Edit against fit and its By threshold facet are one body, the edit
        against the fitted model; Calibration by threshold reads the model in force alone. The
        threshold views run on their own lane, and keep their bodies (``_threshold_bodies``)."""
        named = graph_inputs if report in GRAPH_ARGUMENTS or report in GRAPH_FACETS else None
        with self._lock:
            self._require_asked_in_force(model_revision, request_sequence, in_force)
            revision = self.session.model_revision
            asked = InForce.of(self.session)
            dataset = default_metrics_dataset(self.session)
            reference = self.session.reference_model
            # The fits the simulations key on and run on, captured once: a refit in place
            # replaces a model's fit, so reading the model again could read another.
            reference_fit = _fit_in_force(reference)
            compares_edit = reference is not self.session.model or bool(asked.edits)
            inputs = tuple(check_inputs(self.session.model, self.session.terms))
            if not (is_lss(asked.model) or is_splice(asked.model)):
                # No check reads a SuperGLM: its body says so without a model or a split. It is
                # built under the lock that captured the revision, so no edit can come between.
                body = check_body(
                    report, asked.model, dataset, inputs=inputs, graph_inputs=graph_inputs
                )
                payload = check_report_payload(
                    report,
                    dataset=dataset,
                    compares_edit=compares_edit,
                    edited=body,
                    original=body if compares_edit else None,
                    inputs=named,
                )
                return {
                    **payload,
                    "model_revision": revision,
                    "request_sequence": request_sequence,
                    "in_force": asked.token,
                }
        # The edit is materialised on the Editor's lane, where the Validation scores share the
        # same calculation, and only the bodies run on the check lane.
        edited, source = self._current_model_for_evidence(statistics=False, expected=asked)
        if edited is None:
            raise _RequestSupersededError(revision, request_sequence, source.token)

        def compute_bodies() -> dict[str, Any]:
            # The mean cards and threshold views draw their own replicates, from the fit the edit
            # was made on.
            replicates = None
            if report not in MEAN_REPORTS and report not in THRESHOLD_REPORTS:
                replicates = self._check_replicates_for(
                    asked.model, asked.fit, reference_fit, dataset, inputs
                )
            bodies = {
                "edited": check_body(
                    report,
                    edited,
                    dataset,
                    inputs=inputs,
                    graph_inputs=graph_inputs,
                    replicates=replicates,
                    posterior=asked.fit,
                    against=reference_fit if compares_edit else None,
                ),
                "original": None,
            }
            if compares_edit and report not in _ONE_BODY:
                bodies["original"] = self._fitted_check(
                    report, graph_inputs, reference, reference_fit, dataset, inputs
                )
            return bodies

        # Keyed on the opened model's captured fit too: a request made after a refit in place
        # names the same edited model, yet compares it with another fit. The fit's identity
        # joins its signature, which two fits with the same arrays and other designs share.
        try:
            signature = _check_signature(reference_fit)
        except ValueError:
            # A splice refitted outside the editor since this request was asked: its captured
            # reading refuses, so the request is superseded and the newer state asks again.
            raise _RequestSupersededError(revision, request_sequence, source.token) from None
        fitted = hashlib.blake2b(repr(signature).encode(), digest_size=16).hexdigest()
        fitted = f"{_fit_serial(reference_fit)}-{fitted}"
        # The arguments join the key: two graphs of one check read other inputs or thresholds.
        arguments = _argument_key(report, graph_inputs)
        key = EvidenceKey(
            source.token, "check", f"{report}:{list(arguments)!r}:{dataset.name}:{fitted}"
        )
        lane, compute = self._check_evidence, compute_bodies
        if report in THRESHOLD_REPORTS:
            lane = self._threshold_evidence

            def compute() -> dict[str, Any]:
                return self._threshold_bodies_for(
                    key, reference, reference_fit, dataset, compute_bodies
                )

        # Admitted only while its model is in force: a request that fell behind an edit on its
        # way here would otherwise take the lane's one waiting place from the newer request.
        with self._lock:
            self._require_source_in_force(source, revision, request_sequence)
            work = lane.submit(key, compute)
        try:
            outcome = work.result()
        except SimulationCancelled:  # the widget closed during the simulation
            raise _RequestSupersededError(revision, request_sequence, source.token) from None
        if outcome.status == "superseded" or outcome.payload is None:
            # Another check took the lane's waiting place: while this one's model is in force,
            # the page asks it again rather than show it failed.
            with self._lock:
                given_away = source.describes(self.session) and not self._closing.is_set()
            raise _RequestSupersededError(
                revision,
                request_sequence,
                source.token,
                status="displaced" if given_away else "superseded",
            )
        with self._lock:
            # The comparison stands only while both of its fits are in force: the edited
            # model's, which ``source`` names, and the opened model's, captured with it.
            stale = _fit_in_force(reference) is not reference_fit or self._closing.is_set()
            if stale or not source.describes(self.session):
                raise _RequestSupersededError(revision, request_sequence, source.token)
            revision = self.session.model_revision
        payload = check_report_payload(
            report,
            dataset=dataset,
            compares_edit=compares_edit,
            edited=outcome.payload["edited"],
            original=outcome.payload["original"],
            inputs=named,
        )
        return {
            **payload,
            "model_revision": revision,
            "request_sequence": request_sequence,
            "in_force": source.token,
        }

    def _check_replicates_for(
        self, model, fit, reference_fit, dataset, inputs: tuple[str, ...]
    ) -> NullReplicates:
        """``fit``'s one simulation on ``dataset``, shared by its four checks and by every hand
        edit made on it. ``fit`` is the fit of ``model``, the fitted model in force, and
        ``reference_fit`` the opened model's, both captured under the lock; the key and the
        simulation read ``fit``, never ``model`` again. Run only inside a check job.

        A hand edit keeps its fit's covariance, and the levels rest on the split, the design and
        that covariance, so an edit reads its fit's levels. Its bodies still read their own
        statistics against them. A refit has a covariance of its own, and so a simulation of
        its own, which the hand edits made on it read.
        """
        self._validate_dataset_offset(dataset, model=model)
        key = (_check_signature(fit), inputs)
        for held, held_fit, held_dataset, replicates in self._check_replicates.values():
            if held == key and held_fit is fit and held_dataset is dataset:
                return replicates
        replicates = null_replicates(
            model, dataset, inputs=inputs, fitted=fit, cancelled=self._closing.is_set
        )
        if self._closing.is_set():  # closed during the final scoring: nothing is kept
            raise SimulationCancelled
        role = "original" if fit is reference_fit else "in_force"
        self._check_replicates[(role, dataset.name)] = (key, fit, dataset, replicates)
        return replicates

    def _threshold_bodies_for(
        self,
        key: EvidenceKey,
        reference,
        reference_fit,
        dataset,
        compute: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """A threshold view's bodies for ``key``: kept ones while their fit, ``reference_fit``
        (the opened model's, captured under the lock), and their split stand, else ``compute``'s,
        kept while that fit is still the opened model's. Run only inside a threshold job."""
        self._validate_dataset_offset(dataset, model=reference)
        held = self._threshold_bodies.get(key)
        if held is not None and held[0] is reference_fit and held[1] is dataset:
            self._threshold_bodies.move_to_end(key)
            return held[2]
        bodies = compute()
        if _fit_in_force(reference) is reference_fit:
            kept = self._threshold_bodies.items()
            self._threshold_bodies = OrderedDict((k, e) for k, e in kept if e[0] is reference_fit)
            self._threshold_bodies[key] = (reference_fit, dataset, bodies)
            while len(self._threshold_bodies) > _THRESHOLD_BODIES:
                self._threshold_bodies.popitem(last=False)
        return bodies

    def _fitted_check(
        self,
        report: str,
        graph_inputs: tuple[str, ...],
        reference,
        reference_fit,
        dataset,
        inputs: tuple[str, ...],
    ) -> dict[str, Any]:
        """The fitted model's body of ``report`` on ``dataset`` over ``graph_inputs``, read from
        ``reference_fit``, that model's fit as captured under the lock, statistics and band
        alike, and kept while that fit, the split and the inputs stand. Run only inside a check
        job."""
        self._validate_dataset_offset(dataset, model=reference)
        fitted = _check_signature(reference_fit)
        arguments = _argument_key(report, graph_inputs)
        held = self._original_checks.get((report, arguments, dataset.name))
        if held is not None:
            key, held_fit, held_dataset, body = held
            if key == (fitted, inputs) and held_fit is reference_fit and held_dataset is dataset:
                return body
        replicates = None
        if report not in MEAN_REPORTS:
            replicates = self._check_replicates_for(
                reference, reference_fit, reference_fit, dataset, inputs
            )
        body = check_body(
            report,
            reference,
            dataset,
            inputs=inputs,
            graph_inputs=graph_inputs,
            replicates=replicates,
            fitted=reference_fit,
        )
        if self._closing.is_set():
            raise SimulationCancelled
        # Kept under the captured fit's key only while that is still the model's fit; the
        # bodies of any other fit are dropped then, so the cache holds one fit's bodies.
        if _fit_in_force(reference) is reference_fit:
            self._original_checks = {
                key: entry
                for key, entry in self._original_checks.items()
                if entry[1] is reference_fit
            }
            self._original_checks[(report, arguments, dataset.name)] = (
                (fitted, inputs),
                reference_fit,
                dataset,
                body,
            )
        return body

    def _export_bytes(
        self, format: str, filename: str | None = None, clusters: str = "null"
    ) -> ExportResult:
        """Build one validated export from one captured model revision.

        ``clusters`` is JSON-encoded (``"null"``, ``"false"`` or a column name) and used only
        for the model report.
        """
        canonical_format = _normalise_export_format(format)
        if canonical_format != "joblib":
            _refuse_for_splice(self.session.model, f"export_{canonical_format}")
        if canonical_format == "structure":
            require_available(self.session.model, "export_structure")
        safe_name = _safe_export_filename(canonical_format, filename)

        validation_scope: str | None = None
        # An export is pinned to one revision, not only to the model in force: the file
        # carries the edit history, which an edit and its undo change.
        with self._lock:
            revision = self.session.model_revision
        if canonical_format == "structure":
            # No fit and no rows to score: built under the lock, on one revision.
            with self._lock, warnings.catch_warnings(record=True) as left_out:
                warnings.simplefilter("always")
                revision = self.session.model_revision
                data = self.session.export_structure().encode("utf-8")
            validation_scope = " ".join(str(said.message) for said in left_out) or None
        elif canonical_format == "python":
            with self._lock:
                revision = self.session.model_revision
                text = self.session.export_python()
            data = text.encode("utf-8")
            # What the text leaves out: its head lines after the first.
            head = itertools.takewhile(lambda line: line.startswith("# "), text.splitlines()[1:])
            validation_scope = " ".join(line[2:] for line in head) or None
        elif canonical_format in {"joblib", "final"}:
            model, _source = (
                self._final_fit_for_export()
                if canonical_format == "final"
                else self._current_model_for_evidence()
            )
            if model is None:
                raise EditorSupersededError("Export request was superseded.")
            with self._lock:
                history = self.session.editor_history_records()
            data, validation = persistence.serialize_validated_model(
                persistence.with_editor_history(model, history),
                dataset=default_metrics_dataset(self.session),
            )
            validation_scope = validation.scope
        elif canonical_format == "report":
            model, _source = self._current_model_for_evidence()
            if model is None:
                raise EditorSupersededError("Export request was superseded.")
            text = persistence.report_html(self.session, model, json.loads(clusters))
            data = text.encode("utf-8")
        else:
            tables, _source = self._rating_table_payload()
            if tables is None:
                raise EditorSupersededError("Export request was superseded.")
            buffer = io.BytesIO()
            tables.write(buffer)
            data = buffer.getvalue()

        with self._lock:
            if revision != self.session.model_revision:
                raise EditorSupersededError(
                    "Export request was superseded by a newer model revision."
                )
        return ExportResult(
            data=data,
            filename=safe_name,
            media_type=_EXPORT_MEDIA_TYPES[canonical_format],
            model_revision=revision,
            validation_scope=validation_scope,
        )

    def _rating_table_payload(self, *, impact_bins: tuple[int, ...] | None = None):
        """The Excel export's rating tables for the current revision, as ``RatingTables``.

        One path for the workbook and its preview: the training split, the
        model materialised on it, and the builder's defaults, except the
        ``impact_bins`` the preview passes (a SuperGLM's). A SuperLSS builds
        one table set per parameter and is the only branch on the session's
        kind. ``(None, source)`` once the model in force is no longer the one
        materialised.
        """
        dataset = training_export_dataset(self.session)
        if dataset is None:
            raise EditorValueError(_EXCEL_NEEDS_TRAINING_DATA)
        model, source = self._model_materialized_for_dataset(dataset)
        if model is None:
            return None, source
        if is_lss(self.session.model):
            from superglm.export.lss_rating_tables import build_lss_rating_table_payload

            try:
                payload = build_lss_rating_table_payload(
                    model, dataset.X, dataset.sample_weight, offsets=dataset.offset
                )
            except ValueError as error:  # the library's sentences, one per parameter left out
                raise EditorValueError(str(error)) from error
            with self._lock:
                term_keys = list(self.session.terms)
            return rating_preview.lss_rating_tables(payload, term_keys), source
        from superglm.export.rating_tables import build_rating_table_payload

        options: dict[str, Any] = {} if impact_bins is None else {"impact_bins": impact_bins}
        payload = build_rating_table_payload(
            model,
            dataset.X,
            dataset.y,
            sample_weight=dataset.sample_weight,
            offset=dataset.offset,
            **options,
        )
        return rating_preview.glm_rating_tables(payload), source

    def _current_fit_token(self) -> int:
        """A token that changes only when the fitted model in force is replaced."""
        fit = _fit_in_force(self.session.model)
        if fit is not self._fit_model:
            self._fit_model = fit
            self._fit_token += 1
            self._free_levels = {}
            self._unsmoothed = {}
        return self._fit_token

    def _free_level_comparison(self, term: str) -> dict[str, Any]:
        """``term``'s curve beside its levels fitted free, refitted once per fit in force.

        The refit is a full fit, like Refit, and holds the session while it
        runs.
        """
        from superglm.editor.free_levels import free_level_comparison

        _refuse_for_splice(self.session.model, "free_levels")
        with self._lock:
            self._validate_dataset_offset(self.session._evaluation_data.get("train"))
            token = self._current_fit_token()
            if term not in self._free_levels:
                self._free_levels[term] = free_level_comparison(self.session, term)
            return {**self._free_levels[term], "fit_token": token}

    def _unsmoothed_line(self, term: str) -> dict[str, Any]:
        """``term``'s curve with its smoothing off, fitted once per fit in force.

        The fit runs without the lock, on what the session held when it was
        asked for, so the editor stays free while it runs. Its line, or the
        sentence refusing it, is kept only while that fit is still in force.
        """
        from superglm.editor.unsmoothed import unsmoothed_job

        _refuse_for_splice(self.session.model, "unsmoothed")
        with self._lock:
            self._validate_dataset_offset(self.session._evaluation_data.get("train"))
            token = self._current_fit_token()
            found = self._unsmoothed.get(term)
            job = None if found is not None else unsmoothed_job(self.session, term)
        if job is not None:
            try:
                found = job()
            except EditorValueError as refusal:
                found = refusal.public_message
            with self._lock:
                if self._current_fit_token() == token:
                    self._unsmoothed[term] = found
        if isinstance(found, str):
            raise EditorValueError(found)
        assert found is not None
        return {**found, "fit_token": token}

    @_catch_superseded
    def _rule_cost(
        self,
        term: str,
        index: int,
        *,
        model_revision: int | None = None,
        request_sequence: int | None = None,
        in_force: str | None = None,
    ) -> dict[str, Any]:
        """What rule ``index`` of ``term`` costs the fit in force (``rule_cost.rule_cost_job``).

        Its two fits run without the lock, on a lane of their own: one comparison at a time, the
        latest asked for next, and one asked for again while it runs is shared.
        """
        _refuse_for_splice(self.session.model, "refit")
        with self._lock:
            self._require_asked_in_force(model_revision, request_sequence, in_force)
            source, revision = InForce.of(self.session), self.session.model_revision
            job = rule_cost_job(self.session, term, index)
        key = EvidenceKey(source.token, "rule_cost", f"{term}#{index}")
        cost = self._ask_in_force(self._rule_costs, source, key, job)
        if cost is None:
            raise _RequestSupersededError(revision, request_sequence, source.token)
        with self._lock:
            self._require_source_in_force(source, revision, request_sequence)
            return {
                **cost,
                "model_revision": self.session.model_revision,
                "request_sequence": request_sequence,
                "in_force": source.token,
            }

    @_catch_superseded
    def _distribution(self, feature: str) -> dict[str, Any]:
        """The distribution panel's data for ``feature``, the model in force beside the fitted one."""
        if is_splice(self.session.model):
            with self._lock:
                return splice_panel.panel_payload(self.session, feature, edited=None)
        if not is_lss(self.session.model):
            raise EditorValueError(NOT_SUPERLSS)
        model, source = self._current_model_for_evidence()
        with self._lock:
            if model is None or not source.describes(self.session):
                raise _RequestSupersededError(self.session.model_revision, None, source.token)
            return distribution_panel_payload(self.session, feature, edited=model)

    @_catch_superseded
    def _risk(self, risks: list[Any], layer: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return the Explain payload for ``risks`` (plus ``layer`` checks for a splice)."""
        splice = is_splice(self.session.model)
        # A splice's laws are read from its pieces' predictors alone.
        model, source = self._current_model_for_evidence(statistics=not splice)
        with self._lock:
            if model is None or not source.describes(self.session):
                raise _RequestSupersededError(self.session.model_revision, None, source.token)
            if splice:
                return splice_risk.risk_payload(self.session, risks, edited=model, layer=layer)
            own = risk_payload if is_lss(self.session.model) else glm_payload
            return own(self.session, risks, edited=model)

    def _risk_row(self, index: int | None = None) -> dict[str, Any]:
        """One training row's feature values, drawn at random when ``index`` is ``None``."""
        with self._lock:
            if is_splice(self.session.model):
                return splice_risk.risk_row(self.session, index)
            return risk_row(self.session, index)

    def _rating_table(self, term: str) -> dict[str, Any]:
        """``term``'s block of the Excel rating table, for the Table view.

        Built once per model revision, outside the lock like the export, and
        reused while the revision stands.
        """
        _refuse_for_splice(self.session.model, "rating_table")
        offset_valid = True
        with self._lock:
            if term not in self.session.terms:
                raise EditorKeyError(f"Unknown editable term: {term!r}")
            revision = self.session.model_revision
            preview = self._rating_preview
            try:
                self._validate_dataset_offset(training_export_dataset(self.session))
            except ValueError:
                offset_valid = False
                preview = None
                self._rating_preview = None
        if preview is None or preview.model_revision != revision:
            preview = self._build_rating_preview(revision)
            if offset_valid:
                with self._lock:
                    if preview.model_revision == self.session.model_revision:
                        self._rating_preview = preview
        return rating_preview.term_rating_table(preview, term)

    def _build_rating_preview(self, revision: int) -> RatingPreview:
        try:
            payload, _source = self._rating_table_payload(impact_bins=PREVIEW_IMPACT_BINS)
        except EditorClientError as exc:
            return RatingPreview(revision, None, exc.public_message)
        except (NotImplementedError, OverflowError, ValueError):
            # The builder's refusals carry backend text; the browser gets a
            # fixed sentence and the log keeps the cause.
            _LOGGER.info("The rating-table preview was refused.", exc_info=True)
            return RatingPreview(revision, None, rating_preview.refusal_reason(self.session.model))
        if payload is None:
            return RatingPreview(revision, None, rating_preview.SUPERSEDED)
        return RatingPreview(revision, payload, None)

    def _final_fit_off(self) -> str | None:
        """Return why Export does not offer the Final fit model, or ``None`` if current."""
        if self._final_fit is None:
            return FINAL_NOT_RUN
        return None if self._final_fit.source.describes(self.session) else FINAL_STALE

    def _final_fit_for_export(self) -> tuple[Any, InForce]:
        """The Final fit model and what it was fitted for; refused before a run or once the model
        in force is another one. The export checks its revision again before it writes, so a
        change made while it serialises supersedes it."""
        with self._lock:
            final = self._final_fit
            if (reason := self._final_fit_off()) or final is None:
                raise EditorValueError(str(reason))
            return final.model, final.source

    def _export_file(
        self,
        format: str,
        *,
        directory: str = ".",
        filename: str | None = None,
        path: str | None = None,
        clusters: str = "null",
    ) -> dict[str, Any]:
        """Atomically write a completed export while its revision is current."""
        canonical_format = _normalise_export_format(format)
        if path:
            requested_path = Path(path).expanduser()
            safe_name = _safe_export_filename(canonical_format, requested_path.name)
            target = requested_path.with_name(safe_name)
        else:
            safe_name = _safe_export_filename(canonical_format, filename)
            target = Path(directory).expanduser() / safe_name

        result = self._export_bytes(canonical_format, target.name, clusters)
        with self._lock:
            if result.model_revision != self.session.model_revision:
                raise EditorSupersededError(
                    "Export request was superseded by a newer model revision."
                )
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(result.data)

        saved_path = target.resolve()
        return {
            "path": str(saved_path),
            "directory": str(saved_path.parent),
            "filename": saved_path.name,
            "message": f"Exported {saved_path.name} to {saved_path.parent}",
            "model_revision": result.model_revision,
            "validation_scope": result.validation_scope,
        }

    def _open_directory(self, path: str | None = None) -> dict[str, str]:
        opened = open_directory_path(path)
        return {"path": str(opened)}

    def _save_directory(self, path: str | None = None) -> dict[str, Any]:
        target = Path(path).expanduser() if path else Path.cwd()
        resolved = target.resolve()
        if not resolved.exists():
            raise EditorValueError("The selected directory does not exist.")
        if not resolved.is_dir():
            resolved = resolved.parent
        entries: list[dict[str, str]] = []
        for child in resolved.iterdir():
            try:
                if child.is_dir():
                    entries.append(
                        {
                            "kind": "directory",
                            "name": child.name,
                            "path": str(child.resolve()),
                        }
                    )
                elif child.is_file():
                    entries.append(
                        {
                            "kind": "file",
                            "name": child.name,
                            "path": str(child.resolve()),
                        }
                    )
            except OSError:
                continue
        entries.sort(key=lambda item: (item["kind"] != "directory", item["name"].casefold()))
        parent = resolved.parent
        rows = default_metrics_dataset(self.session)
        names = () if rows is None else as_eager_frame(rows.X).columns
        return {
            "cwd": str(Path.cwd().resolve()),
            "path": str(resolved),
            "parent": None if parent == resolved else str(parent),
            "entries": entries,
            # Column names offered for the model report's "Rows that belong together" choice.
            "columns": [name for name in names if isinstance(name, str)],
        }

    def _refit_offset(
        self,
        method: str = "auto",
        *,
        level_display: str = "expanded",
    ) -> dict[str, Any]:
        _refuse_for_splice(self.session.model, "refit_offset")
        require_available(self.session.model, "refit_offset")
        level_display = validate_level_display(level_display)
        with self._lock:
            terms = self.session._hand_edited_terms()
            if not terms:
                return {
                    "available": False,
                    "source": "refit",
                    "level_display": level_display,
                    "error": "No edited terms are available for a fixed-offset refit.",
                }
            refit_model = self.session.refit_with_edited_offset(method=method)
            self._offset_refit_model = refit_model
            self._offset_refit_terms = list(terms)
            self._offset_refit_labels = offset_label_payload(self.session, terms)
            self._offset_refit_undo = _refit_share(self.session, refit_model, terms)
            self._offset_refit_revision = self.session.model_revision
            return summary_payload(self, "refit", level_display=level_display)

    def _profile_distribution(
        self,
        parameter: str,
        *,
        level_display: str = "expanded",
        progress_callback=None,
        **options: Any,
    ) -> dict[str, Any]:
        _refuse_for_splice(self.session.model, "profile_distribution")
        level_display = validate_level_display(level_display)
        with self._lock:
            profile_options = dict(options)
            if progress_callback is not None:
                profile_options["progress_callback"] = progress_callback
            result = self.session.reprofile_distribution(parameter, **profile_options)
            return self._finalise_profile_payload(
                result,
                parameter,
                level_display=level_display,
                progress_callback=progress_callback,
            )

    def _finalise_profile_payload(
        self,
        result: Any,
        parameter: str,
        *,
        level_display: str,
        progress_callback=None,
    ) -> dict[str, Any]:
        """Build the summary and trace payload after a profile lands; caller holds ``_lock``."""
        estimate = _profile_estimate_payload(result, parameter)
        if progress_callback is not None:
            progress_callback("finalizing", {"profile_estimate": estimate})
        if self.selected_term not in self.session.terms:
            self.selected_term = next(iter(self.session.terms), "")
        self._invalidate_refit()
        self._chart_generation += 1
        payload = summary_payload(self, "in_force", level_display=level_display)
        payload["profile_trace"] = _profile_trace_rows(result)
        payload["profile_estimate"] = estimate
        return payload

    def _start_profile_distribution_job(
        self,
        parameter: str,
        *,
        level_display: str = "expanded",
        **options: Any,
    ) -> dict[str, Any]:
        """Start a distribution-parameter profile job on the shared runner."""
        _refuse_for_splice(self.session.model, "profile_distribution")
        require_available(self.session.model, "profile_distribution")
        level_display = validate_level_display(level_display)
        profile_options = dict(options)
        meta = {
            "parameter": parameter,
            "level_display": level_display,
            "options": jsonable(profile_options),
        }

        def make_progress(context: JobContext, *, check_cancel: bool):
            def callback(phase: str, payload: dict[str, Any] | None = None) -> None:
                if check_cancel:
                    context.check()
                details: dict[str, Any] = {}
                if payload:
                    if payload.get("profile_estimate") is not None:
                        details["profile_estimate"] = _normalise_profile_estimate(
                            payload["profile_estimate"]
                        )
                    rows = payload.get("profile_trace")
                    if rows:
                        details["profile_trace"] = list(rows)
                context.progress(phase, **details)

            return callback

        def work(context: JobContext) -> tuple[Any, Any, JobContext]:
            context.check()
            with self._lock:
                search, apply = self.session._begin_reprofile(
                    parameter,
                    progress_callback=make_progress(context, check_cancel=True),
                    **profile_options,
                )
            result = search()
            context.check()
            return apply, result, context

        def publish(outcome: tuple[Any, Any, JobContext]) -> dict[str, Any]:
            apply, result, context = outcome
            with self._lock:
                apply(result)
                payload = self._finalise_profile_payload(
                    result,
                    parameter,
                    level_display=level_display,
                    progress_callback=make_progress(context, check_cancel=False),
                )
            self._notify_changed()
            return payload

        job_id = self._jobs.start("profile", work, publish, meta=meta)
        return self._profile_distribution_status(job_id)

    def _profile_distribution_status(self, job_id: str, *, wait: bool = False) -> dict[str, Any]:
        """Return the current profile job status, optionally waiting for completion."""
        try:
            job = self._jobs.status(str(job_id), wait=False)
        except EditorKeyError as exc:
            raise EditorKeyError(f"Unknown profile job: {job_id!r}") from exc
        if job["kind"] != "profile":
            raise EditorKeyError(f"Unknown profile job: {job_id!r}")
        if wait and job["status"] == "running":
            try:
                job = self._jobs.status(str(job_id), wait=True)
            except EditorKeyError as exc:
                raise EditorKeyError(f"Unknown profile job: {job_id!r}") from exc
        return _format_profile_job_status(job)

    def _notify_changed(self) -> None:
        """Tell every in-notebook view that a job changed what they show."""
        if self._notebook is not None:
            self._notebook.notify_changed()

    def _job_start(self, kind: str) -> dict[str, Any]:
        """Capture a job's inputs under the lock, then start it off the lock."""
        starter = self._job_starters.get(kind)
        if starter is None:
            raise EditorValueError("Unknown job kind.")
        _refuse_for_splice(self.session.model, kind)
        with self._lock:
            work, publish = starter()
        return self._jobs.status(self._jobs.start(kind, work, publish, self._count_job_end))

    def _count_job_end(self) -> None:
        """A job ended without publishing: it still moves the count, as a publication does."""
        with self._lock:
            self._results_generation += 1

    def _running_jobs(self) -> list[dict[str, Any]]:
        latest = (self._jobs.latest(kind) for kind in self._job_starters)
        return [job for job in latest if job is not None and job["status"] == "running"]

    def _cv_job(self):
        """Run CV on the in-force structure; the caller holds the lock."""
        plan = capture_cv_run(self.session)

        def publish(run: CVRun) -> dict[str, Any]:
            with self._lock:
                # Kept while the model it ran on is in force, as an undo puts it back.
                if not plan.source.describes(self.session):
                    raise EditorValueError(SUPERSEDED)
                self._cv_run = run
                self._results_generation += 1
            self._notify_changed()
            return {
                "model_revision": plan.model_revision,
                "n_folds": len(plan.folds),
                "headline": headline_score(plan.model, run.result),
            }

        return (lambda context: run_cv(plan, context)), publish

    def _final_fit_job(self):
        """Final fit on train and validation rows; the caller holds the lock."""
        plan = capture_final_fit(self.session)

        def publish(final: FinalFit) -> dict[str, Any]:
            with self._lock:
                if not plan.source.describes(self.session):
                    raise EditorValueError(SUPERSEDED)
                self._final_fit = final
                self._results_generation += 1
            self._notify_changed()
            return {"model_revision": plan.model_revision, "n_rows": final.n_rows}

        return (lambda context: run_final_fit(plan, context)), publish

    def _refit_job(self):
        """Refit every waiting change; the caller holds the lock."""
        fit, apply = staging.begin_refit(self.session)

        def work(context: JobContext):
            def tell(place: int, places: int) -> None:
                context.check()
                context.progress("place", place=place, places=places)

            change_point_search.on_refit.set(tell)  # for this job's own thread
            return fit()

        def publish(fitted) -> dict[str, Any]:
            self._structural_step("refit_pending", lambda _target: apply(fitted))
            self._notify_changed()
            return {}

        return work, publish

    def _job_status(self, job_id: str, *, wait: bool = False) -> dict[str, Any]:
        return self._jobs.status(job_id, wait=wait)

    def _job_cancel(self, job_id: str) -> dict[str, Any]:
        return self._jobs.cancel(job_id)

    def _structural_transition(
        self,
        operation: str,
        *,
        operation_start: float,
        fit_start: float,
        fit_end: float,
        level_display: str = "expanded",
    ) -> dict[str, Any]:
        with self._lock:
            summary_start = time.perf_counter()
            # A model without a summary (a SuperLSS) answers with the calm payload its route gives.
            calm = (
                self._splice_transition_summary()
                if is_splice(self.session.model)
                else unavailable_evidence(
                    self.session.model,
                    "summary",
                    model_revision=self.session.model_revision,
                    source="in_force",
                    level_display=level_display,
                )
            )
            summary = (
                calm
                if calm is not None
                else jsonable(summary_payload(self, "in_force", level_display=level_display))
            )
            summary_end = time.perf_counter()
            state_start = time.perf_counter()
            state = jsonable(self._state())
            state_end = time.perf_counter()
            return {
                "state": state,
                "summary": summary,
                "timing": {
                    "operation": operation,
                    "fit_ms": _elapsed_ms(fit_start, fit_end),
                    "summary_ms": _elapsed_ms(summary_start, summary_end),
                    "state_ms": _elapsed_ms(state_start, state_end),
                    "server_total_ms": _elapsed_ms(operation_start, state_end),
                },
            }

    def _splice_transition_summary(self) -> dict[str, Any]:
        """A splice's Summary payload after Revert, read under the lock. Revert leaves no edit,
        so the splice in force is the opened one, read without materialising anything."""
        asked = InForce.of(self.session)
        view = self.session.model
        in_force = (
            view
            if not asked.edits
            else model_for_split_scoring(
                view, self.session.terms, default_metrics_dataset(self.session)
            )
        )
        return {
            **splice_summary_payload(view, in_force),
            "source": "in_force",
            "model_revision": self.session.model_revision,
            "in_force": asked.token,
        }

    def _structural_step(
        self,
        operation: str,
        apply: Callable[[str], Any],
        *,
        term: str | None = None,
        level_display: str = "expanded",
    ) -> dict[str, Any]:
        """Run one structural session change and return its atomic transition envelope."""
        level_display = validate_level_display(level_display)
        with self._lock:
            operation_start = time.perf_counter()
            if term is not None:
                self._select_term(term)
            target = self.selected_term
            selected_indices = self.session.selection(target).astype(int).tolist()
            selected_levels = self._selected_level_labels(target)
            fit_start = time.perf_counter()
            apply(target)
            fit_end = time.perf_counter()
            self._invalidate_refit()
            self._restore_selection(target, selected_levels, selected_indices)
            self._chart_generation += 1
            return self._structural_transition(
                operation,
                operation_start=operation_start,
                fit_start=fit_start,
                fit_end=fit_end,
                level_display=level_display,
            )

    def _stage(
        self,
        operation: str,
        term: str,
        params: dict[str, Any],
        *,
        keep_reference: bool = True,
        level_display: str = "expanded",
        refit: bool = False,
    ) -> dict[str, Any]:
        """Stage one structural change and return its transition envelope.

        Nothing is fitted, so the model revision, its evidence and any
        fixed-offset refit all stand; only the chart redraws what waits.
        With ``refit``, as Settings' "Refit after every structural change"
        asks, the change is staged and every waiting change refitted at once:
        one step, which one Undo takes back.
        """
        _refuse_for_splice(self.session.model, "structural")
        if refit:
            return self._structural_step(
                staging._REFIT_AT_ONCE.get(operation, operation),
                lambda target: staging.stage_and_refit(
                    self.session, operation, target, params, keep_reference=keep_reference
                ),
                term=term,
                level_display=level_display,
            )
        level_display = validate_level_display(level_display)
        with self._lock:
            operation_start = time.perf_counter()
            self._select_term(term)
            stage_start = time.perf_counter()
            self.session.stage_structural(operation, term, params, keep_reference=keep_reference)
            stage_end = time.perf_counter()
            self._chart_generation += 1
            return self._structural_transition(
                "stage",
                operation_start=operation_start,
                fit_start=stage_start,
                fit_end=stage_end,
                level_display=level_display,
            )

    def _refit_pending(
        self, job_id: str | None = None, *, level_display: str = "expanded"
    ) -> dict[str, Any]:
        """Start the Refit of every waiting change, or ask after the one ``job_id`` names.

        Its transition envelope once it is in force, its refusal raised, or else its job.
        """
        asked = job_id or self._job_start("refit")["job_id"]
        job = self._jobs.status(asked, wait=True, timeout=_REFIT_ANSWER_S)
        if job["status"] == "failed":
            refused = job["error"] != INTERNAL_ERROR
            raise (EditorValueError if refused else RuntimeError)(job["error"])
        if job["status"] != "done":
            if job_id is None:
                self._notify_changed()  # the notebook's other views wait for it too
            return {"job": {**job, "progress": job["progress"][-1:]}}
        end = time.perf_counter()
        start = end - job["elapsed_s"]
        return self._structural_transition(
            "refit_pending",
            operation_start=start,
            fit_start=start,
            fit_end=end,
            level_display=level_display,
        )

    def _set_unseen(self, term: str, unseen: str) -> dict[str, Any]:
        """Choose where the term's new levels go; nothing is refit."""
        _refuse_for_splice(self.session.model, "unseen")
        with self._lock:
            self._select_term(term)
            self.session.set_unseen(term, unseen)
            # A fixed-offset refit was cloned with the policy it replaces.
            self._invalidate_refit()
            return self._state()

    def _set_note(self, step_id: str, note: str) -> dict[str, Any]:
        """Write a note on one timeline entry; a note changes no model, so nothing is refit."""
        with self._lock:
            self.session.set_step_note(step_id, note)
            return {"ok": True, "state": self._state()}

    def _reorder_levels(self, term: str | None = None, target_index: int = 0) -> dict[str, Any]:
        with self._lock:
            if term is not None:
                self._select_term(term)
            self.session.reorder_levels(self.selected_term, target_index=int(target_index))
            self._chart_generation += 1
            return self._state()

    def _revert_to_original(self, *, level_display: str = "expanded") -> dict[str, Any]:
        return self._structural_step(
            "revert_to_original",
            lambda _target: self.session.revert_to_reference_model(),
            level_display=level_display,
        )

    def _selected_level_labels(self, term: str) -> list[str]:
        editable = self.session.terms.get(term)
        if editable is None or editable.levels is None:
            return []
        labels = editable.levels
        return [
            labels[int(index)]
            for index in self.session.selection(term)
            if 0 <= int(index) < len(labels)
        ]

    def _restore_selection(
        self,
        term: str,
        levels: list[str],
        fallback_indices: list[int],
    ) -> None:
        editable = self.session.terms.get(term)
        if editable is None:
            return
        if editable.levels is not None and levels:
            available = set(editable.levels)
            restored_levels = [level for level in levels if level in available]
            if restored_levels:
                self.session.select_levels(term, restored_levels)
                return
        valid_indices = [
            int(index) for index in fallback_indices if 0 <= int(index) < editable.size
        ]
        if valid_indices:
            self.session.select_indices(term, valid_indices)

    def _invalidate_refit(self) -> None:
        self._offset_refit_model = None
        self._offset_refit_terms = []
        self._offset_refit_labels = []
        self._offset_refit_undo = None
        self._offset_refit_revision = None


def _refuse_for_splice(model: Any, tool: str) -> None:
    """Refuse ``tool`` with its sentence when ``model`` is a splice that does not offer it
    (``SPLICE_UNAVAILABLE``)."""
    if is_splice(model) and tool in SPLICE_UNAVAILABLE:
        raise EditorValueError(SPLICE_UNAVAILABLE[tool])


def _unavailable_evidence(model: Any, tool: str, **fields: Any) -> dict[str, Any] | None:
    """The calm payload an evidence route answers for a tool a SuperLSS or a splice does not
    offer, else None."""
    if is_splice(model):
        return splice_unavailable_evidence(tool, **fields)
    return unavailable_evidence(model, tool, **fields)


def _superseded_payload(
    model_revision: int | None,
    request_sequence: int | None,
    in_force: str | None = None,
) -> dict[str, Any]:
    """The answer to a request whose model is no longer in force, naming the model it asked for."""
    return {
        "status": "superseded",
        "model_revision": None if model_revision is None else int(model_revision),
        "request_sequence": request_sequence,
        "in_force": in_force,
    }


def _graph_inputs(report: str, inputs: Sequence[str] | None) -> tuple[str, ...]:
    """The arguments a ``/report`` request names for ``report``: as many as a check of
    ``GRAPH_ARGUMENTS`` reads, or a facet's graph, and none for any other report. A threshold is
    text a finite number reads from."""
    given = () if inputs is None else tuple(inputs)
    kind, least, most = graph_arguments(report)
    if not least <= len(given) <= most:
        takes = f"{least}" if least == most else f"{least} or {most}"
        reads = f"reads {takes} inputs" if most else "reads no inputs"
        raise EditorValueError(f"The {report} report {reads}; the request named {list(given)!r}.")
    if kind == "threshold":
        _threshold(given[0])
    return given


def _threshold(text: str) -> float:
    """The finite number a threshold's text reads as; any other text is refused in words."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        value = float("nan")
    if not math.isfinite(value):
        raise EditorValueError(
            f"The threshold must be a finite number; the request named {text!r}. Type a number."
        )
    return value


def _argument_key(report: str, graph_inputs: tuple[str, ...]) -> tuple[str, ...]:
    """``graph_inputs`` as a key reads them: a threshold by its number's shortest text, so two
    texts of one number name one graph; any other argument as given."""
    if graph_arguments(report)[0] != "threshold":
        return graph_inputs
    return (repr(_threshold(graph_inputs[0]) + 0.0),)


def _scored_fit(role: str, model) -> tuple[Any, ...]:
    """Return the cache key for ``model``'s scores: its metric signature plus the original fit.

    Original scores are cached across revisions and Python can refit the original model in
    place, so the fit serial is appended for ``role == "original"``. Current scores already
    key on the session revision.
    """
    signature = model_metric_signature(model)
    return (*signature, _fit_serial(_fit_in_force(model))) if role == "original" else signature


def _dataset_content_signature(dataset) -> tuple[Any, ...]:
    """Content digest of ``dataset``'s mutable numeric vectors (y, sample_weight, offset)."""
    from superglm.model.fit_data_guard import _numeric_vector_digest

    def _digest(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, Mapping):
            return tuple((k, _digest(v)) for k, v in sorted(value.items()))
        try:
            return _numeric_vector_digest(value)
        except (TypeError, ValueError, OverflowError):
            return None

    return (
        _digest(getattr(dataset, "y", None)),
        _digest(getattr(dataset, "sample_weight", None)),
        _digest(getattr(dataset, "offset", None)),
    )


def _refit_share(session, refit_model, terms) -> dict[str, Any] | None:
    """The share of the edit that "Refit offsets" undid (:func:`superglm.refit_undo`), on the
    rows the refit used, or None when there is none to read.

    The refit predicts with the edited terms held as an offset beside the rows' own, so its
    predictions are read with both; the fit in force and the edited model with the rows' own.
    The share is read on the log scale, so an edit that moves no prediction, or a prediction
    that is not above zero, has none.
    """
    from superglm.editor.evaluation import edited_statistics_dataset
    from superglm.evaluation.refit import refit_undo

    X_ref, _, w_ref, base_offset = session._resolve_refit_data(None, None, None, None)
    held = np.asarray(
        session.edited_offset(list(terms), X=X_ref, offset=base_offset), dtype=np.float64
    )
    if base_offset is not None:
        held = np.asarray(base_offset, dtype=np.float64).ravel() + held
    edited = model_for_split_scoring(
        session.model, session.terms, edited_statistics_dataset(session)
    )
    moved = np.asarray(refit_model.predict(X_ref, held), dtype=np.float64)
    try:
        undone = refit_undo(
            session.model, edited, moved, X_ref, sample_weight=w_ref, offset=base_offset
        )
    except ValueError:
        return None
    share = undone.to_json()
    return {"share": share["share"], "se": share["se"], "n_rows": share["n_rows"]}


def _check_signature(fit) -> tuple[Any, ...]:
    """What a SuperLSS's checks read from ``fit``, its fitted model (``cv._fit_in_force``): the
    family, the coefficients and a digest of the covariance the posterior draws read. A hand
    edit keeps the fit's covariance; a refit in place may keep the coefficients and move the
    covariance. Two fits can hold the same arrays and read other designs, so a cache entry is
    read only for the fit object it was computed from."""
    from superglm.distributional.link_predictors import _drawn_covariance
    from superglm.distributional.splice_law import SplicedFit

    if isinstance(fit, SplicedFit):
        # Each piece's fit, revision and coefficients; a hand edit keeps every covariance.
        return fit.signature()
    coefficients = np.asarray(fit.coefficients, dtype=np.float64)
    covariance = np.ascontiguousarray(_drawn_covariance(fit), np.float64)
    digest = hashlib.blake2b(covariance.tobytes(), digest_size=16).hexdigest()
    family = (type(fit.family).__qualname__, repr(fit.family.to_config()))
    return (*family, coefficients.tobytes(), covariance.shape, digest)


_NOTEBOOK_FALLBACK = (
    "On Databricks the editor runs inside the notebook cell, which needs anywidget, and "
    "anywidget is not installed. The editor uses its local server instead, which a "
    "Databricks browser cannot reach. Install it with: %pip install 'superglm[notebook]'"
)


def _display_mode(mode: str | None) -> str:
    """The editor's display mode: ``mode``, else notebook on Databricks.

    A Databricks notebook's browser never reaches the cluster's local
    addresses, so the local server's page cannot load there. Without
    anywidget the automatic choice stays the local server and warns how to
    install it.
    """
    if mode is None:
        if not os.environ.get("DATABRICKS_RUNTIME_VERSION"):
            return "server"
        try:
            notebook_view_class()
        except ImportError:
            warnings.warn(_NOTEBOOK_FALLBACK, UserWarning, stacklevel=4)
            return "server"
        return "notebook"
    if mode not in {"server", "notebook"}:
        raise EditorValueError("mode must be 'server', 'notebook' or None.")
    return mode


def _close_live_widgets() -> None:
    for widget in list(_LIVE_WIDGETS):
        widget.close()


def _profile_trace_rows(result: Any) -> list[dict[str, Any]]:
    evaluations = result.evaluations
    # An infeasible power has no objective to plot.
    feasible = evaluations[np.isfinite(evaluations["nll"])]
    return [jsonable({"step": step, **row}) for step, row in enumerate(feasible.to_dict("records"))]


def _profile_estimate_payload(result: Any, parameter: str) -> dict[str, Any]:
    key = parameter.lower().replace("-", "_")
    is_tweedie = key in {"tweedie", "tweedie_p", "p"}
    if is_tweedie:
        value = getattr(result, "p_hat", None)
        label = "p_hat"
        name = "p"
    elif key in {"nb2", "nb2_theta", "negative_binomial", "theta"}:
        value = getattr(result, "theta_hat", None)
        label = "theta_hat"
        name = "theta"
    else:
        value = None
        label = parameter
        name = parameter

    ci_low = None
    ci_high = None
    ci_status = None
    if is_tweedie:
        cached_ci, ci_status = cached_tweedie_profile_ci(result, 0.05)
        if cached_ci is not None:
            ci_low, ci_high = cached_ci
    elif name == "theta":
        # The recorded interval keeps its censoring and caution, which ci()
        # drops, and reading it raises no warning.
        try:
            shown = reported_size(result, 0.05)
            (ci_low, ci_high), ci_status = shown["nb_theta_ci"], shown["nb_theta_ci_status"]
        except Exception:
            ci_status = "not computed"

    estimate = {
        "parameter": name,
        "label": label,
        "value": value,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "objective": getattr(result, "nll", None),
        "objective_label": "loss",
        "lower_is_better": True,
    }
    if ci_status is not None:
        estimate["ci_status"] = ci_status
    return _normalise_profile_estimate(estimate)


def _normalise_profile_estimate(estimate: dict[str, Any]) -> dict[str, Any]:
    payload = dict(estimate)
    payload.setdefault("parameter", "")
    payload.setdefault("label", str(payload.get("parameter") or "estimate"))
    payload.setdefault("value", None)
    payload.setdefault("ci_low", None)
    payload.setdefault("ci_high", None)
    if payload.get("parameter") == "p":
        payload.setdefault(
            "ci_status",
            "available"
            if payload.get("ci_low") is not None and payload.get("ci_high") is not None
            else "not computed",
        )
    payload.setdefault("objective", None)
    payload.setdefault("objective_label", "loss")
    payload.setdefault("lower_is_better", True)
    return jsonable(payload)


def _format_profile_job_status(job: dict[str, Any]) -> dict[str, Any]:
    """Translate a shared ``JobRunner`` record into the profile-status payload."""
    meta = job.get("meta") or {}
    phase = "profiling"
    trace: list[dict[str, Any]] = []
    profile_estimate: dict[str, Any] | None = None
    for entry in job.get("progress") or ():
        phase = entry.get("phase") or phase
        if "profile_estimate" in entry:
            profile_estimate = entry["profile_estimate"]
        for row in entry.get("profile_trace") or ():
            trace.append({"step": len(trace), **row})

    raw_status = job["status"]
    if raw_status == "done":
        payload = job["result"] or {}
        trace = payload.get("profile_trace", trace)
        if payload.get("profile_estimate") is not None:
            profile_estimate = _normalise_profile_estimate(payload["profile_estimate"])
        status = "complete"
        phase = "complete"
        result = payload
        error = None
    elif raw_status == "cancelled":
        status = "error"
        phase = "cancelled"
        result = None
        error = "Profile search was cancelled."
    elif raw_status == "failed":
        status = "error"
        phase = "error"
        result = None
        error = job["error"]
    else:
        status = "running"
        result = None
        error = None

    formatted: dict[str, Any] = {
        "job_id": job["job_id"],
        "parameter": meta.get("parameter", ""),
        "level_display": meta.get("level_display", "expanded"),
        "options": meta.get("options", {}),
        "status": status,
        "phase": phase,
        "trace": trace,
        "result": result,
        "error": error,
        "cancel_requested": bool(job.get("cancel_requested", False)),
        "started_at": job["started_at"],
        "finished_at": job["finished_at"],
    }
    if profile_estimate is not None:
        formatted["profile_estimate"] = profile_estimate
    return jsonable(formatted)


def _elapsed_ms(start: float, end: float) -> float:
    return max(0.0, (end - start) * 1000.0)


atexit.register(_close_live_widgets)


__all__ = ["EditorWidget"]
