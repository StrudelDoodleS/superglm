"""Cancellable background jobs for the editor app.

Run CV, Final fit, Refit and distribution profiling take one fit or many, so
they run off the request thread, each on its own daemon thread, and the browser
polls them by id. A job never holds the widget lock while it works: ``work``
runs on state captured beforehand, and ``publish`` takes the lock itself and
stores the result only if that state is still current. A cancel is a flag
the work checks between steps (folds, Refit's places, or profile evaluations);
once the work has returned, publication can no longer be cancelled, so a
cancelled job never publishes anything. A job that ends without publishing,
cancelled or failed, calls its ``unpublished`` step before its status turns
terminal. A finished job evicts the finished jobs of its kind before it, so the
runner keeps the last of each kind.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from superglm.editor.errors import EditorClientError, EditorKeyError, EditorValueError
from superglm.editor.io import jsonable

_LOGGER = logging.getLogger(__name__)

_ALREADY_RUNNING = "That job is already running. Wait for it, or cancel it first."
_STILL_ENDING = "The jobs you stopped are still ending. Try again in a moment."
_UNKNOWN_JOB = "Unknown job. It may have finished and been replaced by a newer one."
INTERNAL_ERROR = "internal editor error"

# The states a job moves to from each. ``stopping`` is a cancel its work has not met yet, and a
# job ``publishing`` is past one; to the page both are ``"running"``.
JOB_MOVES: Mapping[str, tuple[str, ...]] = {
    "running": ("stopping", "publishing", "failed"),
    "stopping": ("cancelled", "failed"),
    "publishing": ("done", "failed"),
    "done": (),
    "failed": (),
    "cancelled": (),
}


class JobCancelledError(Exception):
    """Raised by :meth:`JobContext.check` once the job's cancel flag is set."""


@dataclass(frozen=True)
class JobContext:
    """What a job's work sees: its id, a cancel check and a progress channel."""

    job_id: str
    _cancel: threading.Event = field(repr=False)
    _report: Callable[[dict[str, Any]], None] = field(repr=False)

    def check(self) -> None:
        """Raise :class:`JobCancelledError` if a cancel was requested."""
        if self._cancel.is_set():
            raise JobCancelledError

    def progress(self, phase: str, **details: Any) -> None:
        """Append one progress entry the status route returns."""
        self._report({"phase": phase, **details})


class JobRunner:
    """Start, poll and cancel the editor's background jobs."""

    def __init__(self, *, name: str, wait_timeout: float = 30.0) -> None:
        self._name = name
        self._wait_timeout = float(wait_timeout)
        self._condition = threading.Condition(threading.RLock())
        self._jobs: dict[str, dict[str, Any]] = {}
        self._flags: dict[str, threading.Event] = {}
        self._counter = 0
        self._closed = False

    def start(
        self,
        kind: str,
        work: Callable[[JobContext], Any],
        publish: Callable[[Any], dict[str, Any]],
        unpublished: Callable[[], None] | None = None,
        *,
        meta: Mapping[str, Any] | None = None,
    ) -> str:
        """Run ``work`` on a new thread, then ``publish`` its value; return the job id.

        ``unpublished`` runs instead of a publication that never happened, on a cancel or a
        failure, before the job's status says so. Optional ``meta`` is stored on the job record
        and evicted with it when a later job of the same kind finishes. One job asked to stop
        keeps no other waiting; two do, since each still holds its memory until it ends.
        """
        with self._condition:
            if self._closed:
                raise RuntimeError("The job runner is closed.")
            going = [
                job["status"]
                for job_id, job in self._jobs.items()
                if job["kind"] == kind and not self._ended(job_id)
            ]
            if going.count("stopping") < len(going):
                raise EditorValueError(_ALREADY_RUNNING)
            if len(going) > 1:
                raise EditorValueError(_STILL_ENDING)
            self._counter += 1
            job_id = f"{kind}-{self._counter}"
            flag = threading.Event()
            self._flags[job_id] = flag
            record: dict[str, Any] = {
                "job_id": job_id,
                "kind": kind,
                "status": "running",
                "progress": [],
                "result": None,
                "error": None,
                "started_at": time.time(),
                "finished_at": None,
            }
            if meta is not None:
                record["meta"] = jsonable(dict(meta))
            self._jobs[job_id] = record
        threading.Thread(
            target=self._run,
            args=(job_id, work, publish, flag, unpublished),
            name=f"superglm-{self._name}-{job_id}",
            daemon=True,
        ).start()
        return job_id

    def status(
        self, job_id: str, *, wait: bool = False, timeout: float | None = None
    ) -> dict[str, Any]:
        """Return a job's status; with ``wait``, first wait until it stops running."""
        with self._condition:
            self._require(job_id)
            if wait:
                self._condition.wait_for(
                    lambda: job_id not in self._jobs or self._ended(job_id),
                    timeout=self._wait_timeout if timeout is None else timeout,
                )
            return self._snapshot(self._require(job_id))

    def cancel(self, job_id: str) -> dict[str, Any]:
        """Ask a running job to stop at its next check; a finished job is left as it is."""
        with self._condition:
            job = self._require(job_id)
            if self._move(job_id, "stopping"):
                self._flags[job_id].set()
            told = self._snapshot(job)
            return {key: told[key] for key in ("job_id", "status", "cancel_requested")}

    def latest(self, kind: str) -> dict[str, Any] | None:
        """The most recently started job of ``kind``, or None."""
        with self._condition:
            jobs = [job for job in self._jobs.values() if job["kind"] == kind]
            return self._snapshot(jobs[-1]) if jobs else None

    def close(self) -> None:
        """Ask every running job to stop; refuse new ones."""
        with self._condition:
            self._closed = True
            for job_id in self._jobs:
                self.cancel(job_id)

    def _move(self, job_id: str, state: str) -> bool:
        """Move a job to ``state``, the one way its status changes; False where it cannot."""
        with self._condition:
            job = self._jobs[job_id]
            if state not in JOB_MOVES[job["status"]]:
                return False
            job["status"] = state
            self._condition.notify_all()
            return True

    def _ended(self, job_id: str) -> bool:
        return not JOB_MOVES[self._jobs[job_id]["status"]]

    def _run(self, job_id, work, publish, flag: threading.Event, unpublished=None) -> None:
        context = JobContext(job_id, flag, lambda entry: self._append(job_id, entry))
        try:
            value = work(context)
            if not self._move(job_id, "publishing"):
                raise JobCancelledError
            result = publish(value)
        except JobCancelledError:
            self._finish_unpublished(job_id, unpublished, "cancelled")
        except EditorClientError as exc:
            self._finish_unpublished(job_id, unpublished, "failed", error=exc.public_message)
        except Exception:
            _LOGGER.exception("Unhandled SuperGLM editor job error.")
            self._finish_unpublished(job_id, unpublished, "failed", error=INTERNAL_ERROR)
        else:
            self._finish(job_id, "done", result=result)

    def _finish_unpublished(self, job_id: str, unpublished, status: str, **details: Any) -> None:
        if unpublished is not None:
            try:
                unpublished()
            except Exception:
                _LOGGER.exception("Unhandled SuperGLM editor job error.")
        self._finish(job_id, status, **details)

    def _append(self, job_id: str, entry: dict[str, Any]) -> None:
        with self._condition:
            self._jobs[job_id]["progress"].append(jsonable(entry))
            self._condition.notify_all()

    def _finish(self, job_id: str, status: str, *, result=None, error: str | None = None) -> None:
        with self._condition:
            job = self._jobs[job_id]
            job.update(result=jsonable(result), error=error, finished_at=time.time())
            self._move(job_id, status)
            self._flags.pop(job_id, None)
            kind = [other for other, its in self._jobs.items() if its["kind"] == job["kind"]]
            for evicted in [other for other in kind if self._ended(other)][:-1]:
                del self._jobs[evicted]

    def _require(self, job_id: str) -> dict[str, Any]:
        job = self._jobs.get(str(job_id))
        if job is None:
            raise EditorKeyError(_UNKNOWN_JOB)
        return job

    @staticmethod
    def _snapshot(job: dict[str, Any]) -> dict[str, Any]:
        status = job["status"]
        snapshot = {
            **job,
            "status": "running" if JOB_MOVES[status] else status,
            "cancel_requested": status in ("stopping", "cancelled"),
            "progress": list(job["progress"]),
        }
        # The browser's clock may differ from this machine's, so it is told how long.
        snapshot["elapsed_s"] = (job["finished_at"] or time.time()) - job["started_at"]
        return jsonable(snapshot)


__all__ = ["JobCancelledError", "JobContext", "JobRunner"]
