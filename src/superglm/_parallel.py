"""Worker counts for superglm's pooled kernels: one parallelism level, capped by memory.

A pooled kernel splits its work into tasks whose partition does not depend on
the worker count, runs them on Python threads, and pins BLAS to one thread for
the duration (``_blas_threads.pooled_blas_threads``), so the pool is the only
parallelism level and the result is the same for any number of workers.  This
module only decides how many workers a kernel may use:

``n_jobs``
    The most workers any pooled kernel starts.  ``"auto"`` (the default) is the
    number of physical cores (``joblib.cpu_count(only_physical_cores=True)``,
    which also honours CPU affinity and cgroup quota).
``max_memory``
    Bytes the concurrently running tasks may hold.  ``"auto"`` is a quarter of
    the memory the process may use (physical memory, or its cgroup limit where
    tighter).  The worker count is ``min(n_jobs, tasks, max_memory //
    task_bytes)``, at least one.

Both are ``SuperGLM`` parameters: a fit runs inside :func:`estimator_scope`, and
``"auto"`` there defers to the process default, which comes from
``SUPERGLM_N_JOBS`` and ``SUPERGLM_MAX_MEMORY`` (an integer, ``auto``, or for
memory a number with a ``K``/``M``/``G``/``T`` binary suffix).  :func:`parallel_config`
overrides both for one context.

The pooled kernels are the data-rank factor's TSQR leaves, the Gram's blocks,
the lookup tables' sweeps, block products and leverages, the solved-row stop
passes, the interaction terms' builds, a design's own products, and SuperLSS's
row kernels.  A design's products (:func:`pooled_passes`) and the SuperLSS
kernels run on :func:`pooled_for` (through :func:`pooled_row_blocks` for rows),
whose tasks are too short for an executor's dispatch; :func:`pooled_map` serves
the stop passes and interaction builds, and the Gram's blocks have a queue of
their own (``_block_queue``).  All three run on the one crew of threads a fit
keeps (:func:`fit_pool`), and start threads for the one section outside a fit or
from a task already on a pool's thread.  The TSQR leaves and the lookup tables'
sweeps start an executor each time, sized by :func:`pool_workers`.  The SuperLSS
kernels were numba ``prange`` loops, so
numba's thread count also caps them (:func:`section_threads`).
A GLM's compiled row passes (``_family_rows``) run on :func:`pooled_for` too, on
at most four threads.
"""

from __future__ import annotations

import math
import os
import queue
import sys
import threading
import warnings
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import numpy as np

from superglm._warn import quiet_warnings

if TYPE_CHECKING:
    from concurrent.futures import Future

_N_JOBS_ENV = "SUPERGLM_N_JOBS"
_MAX_MEMORY_ENV = "SUPERGLM_MAX_MEMORY"
# Share of physical memory the pooled tasks may hold by default, and the
# budget when the platform does not report its memory.
_MEMORY_FRACTION = 0.25
_FALLBACK_MAX_MEMORY = 2 << 30
_SUFFIXES = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}
# Where a Linux process reads its cgroup path and its controllers' limits.
_PROC_CGROUP = "/proc/self/cgroup"
_CGROUP_ROOT = "/sys/fs/cgroup"


@dataclass(frozen=True)
class _Override:
    n_jobs: int | None
    max_memory: int | None


_override: ContextVar[_Override | None] = ContextVar("superglm_parallel_override", default=None)
# Bytes a fit keeps for its whole duration (its TSQR support tables), which
# every pooled section charges to ``max_memory`` before sizing its workers.
_retained: ContextVar[Callable[[], int] | None] = ContextVar(
    "superglm_parallel_retained", default=None
)
# The worker threads a fit keeps between its pooled sections (``fit_pool``),
# and the mark that tells a pool thread it is one.
_fit_threads: ContextVar[_FitThreads | None] = ContextVar("superglm_fit_threads", default=None)
_on_pool_thread = threading.local()


def _mark_pool_thread() -> None:
    _on_pool_thread.inside = True


def on_pool_thread() -> bool:
    """Whether the caller is executing inside an active pooled section."""
    return bool(getattr(_on_pool_thread, "inside", False))


class _Crew:
    """Worker threads that run posted jobs, started on demand and ended with :meth:`close`.

    A job is posted with one queue put, about a third of an executor's submit cost,
    which sections of a few hundred microseconds per task need.  ``size`` is the
    most threads the crew may hold; :meth:`grow` starts them as sections admit
    helpers.  A worker drops every reference to a finished job before reporting it
    done, since the job's closure holds the section's buffers.  Each thread has its own
    inbox and a section posts its ``k``-th helper to thread ``k``: a thread keeps the
    arena its scratch grew in for the fit, so narrow sections stay on few threads.
    """

    def __init__(self, size: int, started: int = 0) -> None:
        self.size = size
        self._inboxes: list[queue.SimpleQueue] = []
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        try:
            self.grow(started)
        except BaseException:
            self.close()  # a failed start must not strand the threads already started
            raise

    def grow(self, count: int) -> None:
        """Start threads until the crew holds ``min(count, size)``."""
        with self._lock:
            while len(self._threads) < min(count, self.size):
                inbox: queue.SimpleQueue = queue.SimpleQueue()
                thread = threading.Thread(
                    target=self._run, args=(inbox,), name="superglm-map-crew", daemon=True
                )
                # Recorded before it starts: a start interrupted once the thread
                # runs must still leave it for close to end.
                self._inboxes.append(inbox)
                self._threads.append(thread)
                thread.start()

    def _run(self, inbox: queue.SimpleQueue) -> None:
        _mark_pool_thread()
        while True:
            item = inbox.get()
            if item is None:
                return
            job, done = item
            del item
            try:
                job()
            finally:
                del job
                done.put(None)

    def post(self, job: Callable[[], None], done: queue.SimpleQueue, slot: int = 0) -> None:
        """Run ``job`` on thread ``slot``, which puts ``None`` on ``done`` once it holds no reference to it."""
        self._inboxes[slot].put((job, done))

    def close(self) -> None:
        with self._lock:
            threads, self._threads = self._threads, []
            inboxes, self._inboxes = self._inboxes, []
        # The last thread first: glibc gives a new thread the arena freed last, so the next
        # crew's thread ``k`` takes over thread ``k``'s, and a wide section's scratch does not
        # settle in other arenas fit after fit.
        for inbox, thread in zip(reversed(inboxes), reversed(threads), strict=True):
            inbox.put(None)  # a thread that never ran leaves its own unread
            if thread.is_alive():
                thread.join()


class _CrewSection:
    """An executor's ``submit`` for one section on a crew: its ``k``-th job runs on thread ``k``.

    An executor gives a job to whichever of its threads wakes, so a few large jobs a section
    leave their scratch in every thread's arena by the end of a fit; here it stays in the first.
    """

    def __init__(self, crew: _Crew, workers: int) -> None:
        crew.grow(workers)
        self._crew = crew
        self._width = min(workers, crew.size)
        self._done: queue.SimpleQueue = queue.SimpleQueue()
        self._posted = 0

    def submit(self, fn: Callable, *args) -> Future:
        from concurrent.futures import Future

        future: Future = Future()

        def job() -> None:
            try:
                future.set_result(fn(*args))
            except BaseException as exc:  # raised to whoever reads the future
                future.set_exception(exc)

        self._crew.post(job, self._done, self._posted % self._width)
        self._posted += 1
        return future

    def wait(self) -> None:
        for _ in range(self._posted):
            self._done.get()


class _FitThreads:
    """The fit's worker threads, created by its first pooled section and closed with the fit."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._crew: _Crew | None = None

    def crew(self) -> _Crew:
        with self._lock:
            if self._crew is None:
                self._crew = _Crew(resolve_n_jobs())  # threads start as sections admit helpers
            return self._crew

    def close(self) -> None:
        with self._lock:
            crew, self._crew = self._crew, None
        if crew is not None:
            crew.close()


@contextmanager
def fit_pool() -> Iterator[None]:
    """Keep one set of worker threads for a fit whose pooled sections are many and short.

    Starting and joining a pool costs about the same as a few milliseconds of
    kernel, which a SuperLSS fit pays hundreds of times (a Tweedie or negative
    binomial row kernel per iteration, a row block's Gram queue per contraction).
    Inside this scope :func:`pooled_for`, :func:`pooled_map` and the Gram's block
    queue (both by :func:`section_executor`) run on one crew of threads, which
    sections start as they need them and the scope ends, instead of starting
    their own.  Owner: this scope;
    lifetime: the fit.  A section that runs on one of these threads (a nested
    map) starts its own executor, so a nested section cannot wait on threads
    its caller holds.  Nothing
    changes numerically: a section's partition never depends on the workers.
    """
    if _fit_threads.get() is not None:
        yield
        return
    threads = _FitThreads()
    token = _fit_threads.set(threads)
    try:
        yield
    finally:
        _fit_threads.reset(token)
        threads.close()


def on_fit_threads() -> bool:
    """Whether a section started here runs on the threads its fit keeps (:func:`fit_pool`)."""
    return _fit_threads.get() is not None and not getattr(_on_pool_thread, "inside", False)


@contextmanager
def section_executor(workers: int, name: str) -> Iterator:
    """An executor for one section's ``workers`` jobs: on the fit's crew (:func:`fit_pool`), else its own.

    A section that runs on one of the fit's threads starts its own, so it cannot wait on
    threads its caller holds. No job outlives the section.
    """
    if on_fit_threads():
        section = _CrewSection(_fit_threads.get().crew(), workers)
        try:
            yield section
        finally:
            section.wait()
        return
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix=name, initializer=_mark_pool_thread
    ) as pool:
        yield pool


@contextmanager
def parallel_config(
    *, n_jobs: int | str | None = None, max_memory: int | str | None = None
) -> Iterator[None]:
    """Override ``n_jobs`` and ``max_memory`` for the current context.

    ``None`` keeps the enclosing value.  The override follows the calling
    thread's context, so concurrent fits in other threads keep their own.
    """
    outer = _override.get()
    resolved = _Override(
        n_jobs=_parse_n_jobs(n_jobs) if n_jobs is not None else (outer and outer.n_jobs),
        max_memory=(
            _parse_memory(max_memory) if max_memory is not None else (outer and outer.max_memory)
        ),
    )
    token = _override.set(resolved)
    try:
        yield
    finally:
        _override.reset(token)


def _parse_n_jobs(value: int | str) -> int:
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "auto"):
            return physical_cores()
        value = int(text)
    if isinstance(value, bool) or int(value) < 1:
        raise ValueError(f"n_jobs must be a positive integer or 'auto', got {value!r}")
    return int(value)


def _parse_memory(value: int | str) -> int:
    if isinstance(value, str):
        text = value.strip().upper()
        if text == "AUTO":
            return default_max_memory()
        text = text.removesuffix("B").removesuffix("I")
        if not text:
            raise ValueError(f"max_memory must be a positive byte count or 'auto', got {value!r}")
        scale = _SUFFIXES.get(text[-1:], 1)
        number = float(text[:-1] if text[-1:] in _SUFFIXES else text) * scale
        if not math.isfinite(number):
            raise ValueError(f"max_memory must be a finite byte count, got {value!r}")
        value = int(number)
    if isinstance(value, bool) or int(value) < 1:
        raise ValueError(f"max_memory must be a positive byte count or 'auto', got {value!r}")
    return int(value)


@lru_cache(maxsize=1)
def physical_cores() -> int:
    """Physical cores available to this process, at least one."""
    try:
        import joblib

        with quiet_warnings():
            # joblib warns when it falls back to logical cores; that fallback
            # is still a usable worker count.
            count = int(joblib.cpu_count(only_physical_cores=True))
    except Exception:  # pragma: no cover - joblib is a dependency
        count = os.cpu_count() or 1
    return max(count, 1)


def _physical_memory() -> int | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and size > 0:
            return int(pages) * int(size)
    except (AttributeError, OSError, ValueError):
        pass
    if sys.platform == "win32":  # pragma: no cover - platform specific
        try:
            import ctypes

            class _MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatus()
            status.dwLength = ctypes.sizeof(_MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        except Exception:
            return None
    return None


def _cgroup_limit(path: Path) -> int | None:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    try:
        limit = int(text)
    except ValueError:  # cgroup v2 writes "max" for no limit
        return None
    return limit if limit > 0 else None


def _cgroup_memory_limit() -> int | None:
    """The tightest memory limit on this process's cgroup and its ancestors, else ``None``.

    cgroup v2 ``memory.max`` and v1 ``memory.limit_in_bytes``, read along the
    path ``/proc/self/cgroup`` gives up to the mount root, which is where a
    container sees its own limit.  A v1 "unlimited" value is a page-counter
    maximum far above physical memory, so taking the minimum ignores it.
    """
    try:
        lines = Path(_PROC_CGROUP).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    limits = []
    for line in lines:
        hierarchy, _, rest = line.partition(":")
        controllers, _, path = rest.partition(":")
        if hierarchy == "0" and controllers == "":
            base, name = Path(_CGROUP_ROOT), "memory.max"
        elif "memory" in controllers.split(","):
            base, name = Path(_CGROUP_ROOT) / "memory", "memory.limit_in_bytes"
        else:
            continue
        relative = PurePosixPath(path or "/")
        for directory in (relative, *relative.parents):
            limit = _cgroup_limit(base / str(directory).lstrip("/") / name)
            if limit is not None:
                limits.append(limit)
    return min(limits) if limits else None


@lru_cache(maxsize=1)
def default_max_memory() -> int:
    """A quarter of the memory this process may use, or 2 GiB where the platform does not say.

    The tighter of physical memory and the process's cgroup limit, so a
    memory-limited container or scope sizes the pool by its own limit, not
    the host's RAM.
    """
    sizes = [size for size in (_physical_memory(), _cgroup_memory_limit()) if size is not None]
    if not sizes:
        return _FALLBACK_MAX_MEMORY
    return max(int(min(sizes) * _MEMORY_FRACTION), 1)


def _from_env(name: str, parse) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        return parse(raw)
    except ValueError:
        warnings.warn(
            f"{name}={raw!r} is not a positive value or 'auto'; using the automatic default",
            stacklevel=4,
        )
        return None


def retained_bytes() -> int:
    """Bytes the current fit keeps for its whole duration (``_retained``), else 0."""
    source = _retained.get()
    return 0 if source is None else int(source())


def resolve_n_jobs() -> int:
    """The context's ``n_jobs``, else ``SUPERGLM_N_JOBS``, else the physical cores."""
    override = _override.get()
    if override is not None and override.n_jobs is not None:
        return override.n_jobs
    from_env = _from_env(_N_JOBS_ENV, _parse_n_jobs)
    return physical_cores() if from_env is None else from_env


def resolve_max_memory() -> int:
    """The context's ``max_memory``, else ``SUPERGLM_MAX_MEMORY``, else a quarter of RAM."""
    override = _override.get()
    if override is not None and override.max_memory is not None:
        return override.max_memory
    from_env = _from_env(_MAX_MEMORY_ENV, _parse_memory)
    return default_max_memory() if from_env is None else from_env


def validate_n_jobs(value: int | str) -> int | str:
    """An estimator's ``n_jobs`` as given, once checked: ``"auto"`` or a positive integer."""
    if isinstance(value, str) and value.strip().lower() == "auto":
        return "auto"
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or int(value) < 1:
        raise ValueError(f"n_jobs must be a positive integer or 'auto', got {value!r}")
    return int(value)


def validate_max_memory(value: int | str) -> int | str:
    """An estimator's ``max_memory`` as given, once checked.

    ``"auto"``, a positive byte count, or a string such as ``"4G"`` or
    ``"512M"`` (binary suffixes ``K``, ``M``, ``G``, ``T``).
    """
    if isinstance(value, str) and value.strip().lower() == "auto":
        return "auto"
    if isinstance(value, bool) or not isinstance(value, int | np.integer | str):
        raise ValueError(f"max_memory must be a positive byte count or 'auto', got {value!r}")
    try:
        _parse_memory(value if isinstance(value, str) else int(value))
    except ValueError as exc:
        raise ValueError(
            f"max_memory must be a positive byte count, a size such as '4G', or 'auto', "
            f"got {value!r}"
        ) from exc
    return value if isinstance(value, str) else int(value)


@contextmanager
def estimator_scope(n_jobs: int | str = "auto", max_memory: int | str = "auto") -> Iterator[None]:
    """Apply an estimator's ``n_jobs`` and ``max_memory`` for one fit; ``"auto"`` keeps the default.

    The fit's pooled sections share one set of worker threads (:func:`fit_pool`): an iteration
    has several sections of about a millisecond each, which starting a thread a time would cost.
    """
    with (
        parallel_config(
            n_jobs=None if n_jobs == "auto" else n_jobs,
            max_memory=None if max_memory == "auto" else max_memory,
        ),
        fit_pool(),
    ):
        yield


def pool_workers(n_tasks: int, task_bytes: int, held: int = 0) -> int:
    """Workers for ``n_tasks`` tasks of ``task_bytes`` each: ``n_jobs`` capped by tasks and memory.

    ``held`` is memory the kernel keeps beside its tasks for as long as they
    run, and the fit's retained bytes (``retained_bytes``) are memory it keeps
    for its whole duration; the larger is charged to the budget first, since
    a kernel's ``held`` is part of what the fit retains whenever both are set.
    At least one, so a task larger than the whole budget still runs (alone).
    """
    charged = max(int(held), retained_bytes())
    by_memory = max(resolve_max_memory() - charged, 0) // max(int(task_bytes), 1)
    return max(1, min(resolve_n_jobs(), int(n_tasks), int(by_memory)))


def section_threads() -> int:
    """The most threads a :func:`pooled_for` section runs: ``n_jobs``, capped by numba's thread count.

    The sections replaced numba ``prange`` loops, whose width ``NUMBA_NUM_THREADS``
    and ``numba.set_num_threads`` set, so both still cap them.  numba keeps that
    count per thread (a thread that never set it has ``NUMBA_NUM_THREADS``), and
    this reads the calling thread's, as a ``prange`` started there would.  An
    ``n_jobs`` the context sets explicitly (:func:`parallel_config`, an
    estimator's ``n_jobs``) is used as given.
    """
    override = _override.get()
    if override is not None and override.n_jobs is not None:
        return override.n_jobs
    import numpy.random
    from numba import get_num_threads

    return min(resolve_n_jobs(), get_num_threads())


def pooled_map(fn: Callable, items: list, item_bytes: int) -> Generator:
    """``fn(item)`` for every item, yielded in item order, on ``pool_workers`` threads.

    One parallelism level: BLAS runs on one thread for the whole map, serial
    or pooled (``_blas_threads.pooled_blas_threads``), so an item's arithmetic
    is the same whichever worker runs it, and a caller that reduces the
    results in the order they are yielded gets the same bits at every worker
    count.  Each task runs in a copy of the caller's context, which carries
    ``np.errstate`` as the serial loop has it.  Every item is submitted at
    once and its result is held until it is yielded, not after; ``item_bytes`` is the
    working set one item holds while it runs, and a result the caller keeps
    anyway (a built design term) adds nothing over the serial loop.
    """
    import contextvars
    from concurrent.futures import Future

    from superglm._blas_threads import pooled_blas_threads

    workers = pool_workers(len(items), item_bytes)
    with pooled_blas_threads():
        if workers <= 1:
            for item in items:
                yield fn(item)
            return
        # The section posts ``workers`` runners that claim items in order from one
        # counter, so the fit's crew starts threads only as wide as the sections it
        # served.  Each item gets its own copy of the caller's context (which carries
        # ``np.errstate``).
        caller = contextvars.copy_context()
        slots = [Future() for _ in items]
        lock = threading.Lock()
        claimed = [0]
        stop = threading.Event()

        def runner() -> None:
            while not stop.is_set():
                with lock:
                    index = claimed[0]
                    claimed[0] = index + 1
                if index >= len(items):
                    return
                try:
                    slots[index].set_result(caller.copy().run(fn, items[index]))
                except BaseException as exc:  # raised to the consumer, in item order
                    slots[index].set_exception(exc)

        # Leaving the section waits for its runners: its kernels write the caller's buffers.
        with section_executor(workers, "superglm-map") as pool:
            try:
                for _ in range(workers):
                    pool.submit(runner)
                for index, slot in enumerate(slots):
                    result = slot.result()
                    slots[index] = None  # a yielded result is the caller's to keep or drop
                    yield result
            finally:
                stop.set()


def pooled_for(
    fn: Callable,
    items: list,
    item_bytes: int,
    *,
    max_workers: int | None = None,
    kernels: tuple = (),
    long_items: bool = False,
) -> list:
    """``[fn(item), ...]`` in item order, the calling thread working beside its helpers.

    At most ``pool_workers`` threads, capped by :func:`section_threads` and by
    ``max_workers``, which narrows this section alone and leaves the fit's crew
    at the fit's width.  For sections of many short tasks, where :func:`pooled_map` spends more waking
    workers and collecting futures than a task runs.  The caller and its helpers
    claim items in order from one counter, and only about half as many helpers as
    items are woken, or a thread an item for ``long_items``, which each run far longer
    than waking one takes.  Each item's result goes to its own slot, so the list is the
    same at any worker count.  Same parallelism level, memory budget and
    nested-section rule as :func:`pooled_map`, but each helper runs all its items in
    one copy of the caller's context, so ``fn`` must not set a ``ContextVar``.  The
    first failure in item order is raised once every started task has ended, and
    items after a failure are not started.  An interruption while the caller waits
    is raised at once.  Helpers run on the fit's crew (:func:`fit_pool`) or, outside
    a fit or in a nested section, on threads started for this call.

    ``kernels`` are compiled (Numba) kernels every item calls. Numba loads a kernel
    from its cache once per process, under one lock, and helpers that reach it
    together queue behind that load at several times its cost; so while one of them
    has no compiled signature, the caller runs items alone, and the helpers start
    once each is loaded.
    """
    import contextvars

    from superglm._blas_threads import pooled_blas_threads

    count = len(items)
    workers = min(pool_workers(count, item_bytes), section_threads())
    if max_workers is not None:
        workers = min(workers, max_workers)
    with pooled_blas_threads():
        if workers <= 1 or count <= 1:
            return [fn(item) for item in items]
        fit_threads = _fit_threads.get()
        if getattr(_on_pool_thread, "inside", False):
            fit_threads = None
        helpers = min(workers - 1, count - 1 if long_items else (count + 1) // 2)
        if fit_threads is None:
            crew = _Crew(helpers, started=helpers)
        else:
            crew = fit_threads.crew()
            helpers = min(helpers, crew.size)
            crew.grow(helpers)
        results: list = [None] * count
        failures: dict[int, BaseException] = {}
        lock = threading.Lock()
        claimed = [0]
        finished: queue.SimpleQueue = queue.SimpleQueue()

        def claim(alone: bool = False) -> None:
            while not failures and not (alone and all(k.signatures for k in kernels)):
                with lock:
                    index = claimed[0]
                    claimed[0] = index + 1
                if index >= count:
                    return
                try:
                    results[index] = fn(items[index])
                except BaseException as exc:  # re-raised below, after every task has ended
                    failures[index] = exc
                    return

        posted = 0
        was_inside = bool(getattr(_on_pool_thread, "inside", False))
        try:
            _on_pool_thread.inside = True
            claim(alone=True)
            for slot in range(helpers):
                crew.post(partial(contextvars.copy_context().run, claim), finished, slot)
                posted += 1
            claim()
        except BaseException as exc:  # an interruption while posting: stop the posted helpers
            failures.setdefault(-1, exc)
            raise
        finally:
            _on_pool_thread.inside = was_inside
            try:
                for _ in range(posted):  # only the jobs that were queued will report
                    finished.get()
            finally:  # an interruption while waiting still ends this call's helpers
                if fit_threads is None:
                    crew.close()
        if failures:
            raise failures[min(failures)]
        return results


# Rows below which a pass over them is shorter than sharing it out among threads, and the rows
# one thread takes at a time where a pass is shared by its rows.
ROW_BLOCK = 2**16


def pooled_passes(
    fn: Callable, items: list, n_rows: int, *, item_bytes: int | None = None, kernels: tuple = ()
) -> list:
    """``[fn(item), ...]`` where each item is a pass over a design's ``n_rows`` rows.

    :func:`pooled_for` where the rows are many enough to share out, else a plain loop, as on a
    pool's own thread. ``item_bytes`` is by default one vector as long as the rows.
    """
    if n_rows <= ROW_BLOCK or on_pool_thread():
        return [fn(item) for item in items]
    return pooled_for(fn, items, 8 * n_rows if item_bytes is None else item_bytes, kernels=kernels)


# Items a long pass is cut into: 4, 6, 8, 12, 16 and 24 workers share them evenly, and 10 nearly,
# so none works on alone after the rest. Fixed, as a sum's rounding follows the cut.
EVEN_ITEMS = 48


def even_rows(n_rows: int, least: int, most: int) -> int:
    """The rows a block takes for a pass to be :data:`EVEN_ITEMS` blocks, from ``least`` to ``most``."""
    return min(most, max(least, math.ceil(n_rows / EVEN_ITEMS)))


def pooled_row_blocks(
    fn: Callable[[int, int], object],
    n_rows: int,
    block_rows: int,
    *,
    kernels: tuple = (),
    item_bytes: int = 1 << 12,
    long_items: bool = False,
) -> list:
    """``[fn(start, stop), ...]`` over consecutive blocks of ``block_rows`` rows, in row order.

    The blocks depend on ``n_rows`` and ``block_rows`` alone, never on the
    worker count, so a kernel whose rows write only their own outputs gives
    the same bits whichever worker runs a block and however many there are.
    The kernels run on :func:`pooled_for` (they must release the GIL to run
    side by side); a block's working set is ``item_bytes`` (defaults to a
    few hundred bytes of kernel scratch against outputs the caller already
    holds). ``kernels`` are the compiled kernels every block calls.
    """
    starts = list(range(0, n_rows, block_rows))
    return pooled_for(
        lambda start: fn(start, min(start + block_rows, n_rows)),
        starts,
        item_bytes,
        kernels=kernels,
        long_items=long_items,
    )
