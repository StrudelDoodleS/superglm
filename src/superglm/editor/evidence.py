"""Bounded background execution for editor evidence cache misses."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future, InvalidStateError, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class EvidenceKey:
    """Identify one evidence calculation for the model it is about."""

    # The model in force the work is for (``InForce.token``): an edit and its undo give back
    # the same model, so the same key.
    model: int | str
    kind: str
    discriminator: str


@dataclass(frozen=True, slots=True)
class EvidenceOutcome:
    """Describe completed work or a pending request replaced by newer work."""

    status: Literal["complete", "superseded"]
    key: EvidenceKey
    payload: dict[str, Any] | None = None


@dataclass(slots=True)
class _WorkItem:
    key: EvidenceKey
    compute: Callable[[], dict[str, Any]]
    future: Future[EvidenceOutcome]


class EvidenceCoordinator:
    """Run one evidence calculation at a time.

    Normally retains only the latest waiting request, superseding earlier ones;
    with ``shared=True``, retains every waiting request for the same model as
    the latest so multiple windows or panels querying one model are all served.
    """

    def __init__(self, name: str, *, shared: bool = False) -> None:
        self._shared = shared
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=f"superglm-{name}",
        )
        self._running: _WorkItem | None = None
        self._pending: list[_WorkItem] = []
        self._closed = False
        self._active = 0
        self._max_active = 0

    @property
    def max_active(self) -> int:
        """Return the greatest number of concurrently executing calculations."""
        with self._lock:
            return self._max_active

    def submit(
        self,
        key: EvidenceKey,
        compute: Callable[[], dict[str, Any]],
    ) -> Future[EvidenceOutcome]:
        """Return shared work for ``key`` or retain it as the latest pending work."""
        superseded: list[_WorkItem] = []
        with self._lock:
            if self._closed:
                raise RuntimeError("Evidence coordinator is closed.")
            for asked in (self._running, *self._pending):
                if asked is not None and asked.key == key:
                    return asked.future

            item = _WorkItem(key, compute, Future())
            if self._running is None:
                self._start_locked(item)
            else:
                kept = [
                    waiting
                    for waiting in self._pending
                    if self._shared and waiting.key.model == key.model
                ]
                superseded = [waiting for waiting in self._pending if waiting not in kept]
                self._pending = [*kept, item]

        for waiting in superseded:
            self._set_superseded(waiting)
        return item.future

    def _start_locked(self, item: _WorkItem) -> None:
        self._running = item
        worker = self._executor.submit(self._execute, item)
        worker.add_done_callback(lambda completed: self._finish(item, completed))

    def _execute(self, item: _WorkItem) -> EvidenceOutcome:
        with self._lock:
            self._active += 1
            self._max_active = max(self._max_active, self._active)
        try:
            payload = item.compute()
            return EvidenceOutcome("complete", item.key, payload)
        finally:
            with self._lock:
                self._active -= 1

    def _finish(self, item: _WorkItem, worker: Future[EvidenceOutcome]) -> None:
        try:
            outcome = worker.result()
        except BaseException as exc:
            outcome = None
            error: BaseException | None = exc
        else:
            error = None

        with self._lock:
            if self._running is item:
                self._running = None
                if self._pending and not self._closed:
                    self._start_locked(self._pending.pop(0))

        try:
            if error is not None:
                item.future.set_exception(error)
            else:
                assert outcome is not None
                item.future.set_result(outcome)
        except InvalidStateError:
            # A caller may cancel its public future while the private worker is running.
            pass

    @staticmethod
    def _set_superseded(item: _WorkItem) -> None:
        try:
            item.future.set_result(EvidenceOutcome("superseded", item.key))
        except InvalidStateError:
            # Cancellation is already a terminal state for the public future.
            pass

    def close(self) -> None:
        """Reject new work and supersede queued work without waiting for the runner."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending, self._pending = self._pending, []

        for waiting in pending:
            self._set_superseded(waiting)
        self._executor.shutdown(wait=False)


__all__ = ["EvidenceCoordinator", "EvidenceKey", "EvidenceOutcome"]
