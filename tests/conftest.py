"""Shared pytest fixtures and hooks."""

import os
import sys
from contextlib import contextmanager

import pytest

from ._editor_server import (  # noqa: F401
    compact_editor_sessions,
    pooled_editor_server,
    stub_editor_server,
)

# Git exports these to its hooks (``git rev-parse --local-env-vars``), naming
# the repository being pushed. A test that builds a throwaway repository with
# ``git init`` and ``git config`` would act on that repository instead, as a
# suite run from the pre-push hook once did to the shared ``.git/config``.
GIT_REPOSITORY_ENV = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CONFIG",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
    "GIT_OBJECT_DIRECTORY",
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_GRAFT_FILE",
    "GIT_INDEX_FILE",
    "GIT_NO_REPLACE_OBJECTS",
    "GIT_REPLACE_REF_BASE",
    "GIT_PREFIX",
    "GIT_SHALLOW_FILE",
    "GIT_COMMON_DIR",
)
for _name in GIT_REPOSITORY_ENV:
    os.environ.pop(_name, None)


def pytest_addoption(parser):
    parser.addoption("--run-browser", action="store_true", help="run Playwright editor tests")
    parser.addoption(
        "--regenerate-golden",
        action="store_true",
        help="rewrite the distributional reorganisation golden record",
    )


def pytest_configure(config):
    # pytest-xdist rebuilds workers' warnings by importing their modules in one
    # receiver thread per worker. Threads that first import different
    # subpackages can deadlock on CPython's parent/child import locks and get a
    # half-initialised module, so a parallel run imports the package's modules
    # here, on the main thread, before any worker starts: ``import superglm``
    # alone loads none of them, so every module its names come from is imported.
    # Serial runs skip the cost.
    if getattr(config.option, "numprocesses", None):
        import importlib

        import superglm

        for module, names in superglm._LAZY_EXPORTS.items():
            importlib.import_module(module)
            # Read every name now, so a test that patches a module before the package root
            # cannot make the root keep its double: the root reads a name on first access.
            for name in names:
                getattr(superglm, name)
        # The editor is a subpackage the root does not export, and it defines warnings too.
        # Its body is lazy as well, and every name it exports comes from ``editor.session``.
        importlib.import_module("superglm.editor.session")
    if not getattr(config.option, "collectonly", False):
        _register_numba_numpy_overloads()


def _register_numba_numpy_overloads() -> None:
    """Compile once in every process, before any test can swap a NumPy function.

    Numba registers its NumPy overloads (``np.empty``, ``np.zeros``, ...) against
    the function objects it finds at its first compile in a process. Several
    tests guard allocations by swapping ``np.empty`` or ``np.zeros``; when a
    worker's first compile lands inside one, the overload is keyed on the guard
    and every later ``np.zeros`` compile in that worker fails with "Use of
    unsupported NumPy function 'numpy.empty'". Which worker that is depends on
    how test files are assigned, so it surfaced as one shard failing on
    every platform. Measured in a fresh process: a first compile under a guarded
    ``np.empty`` breaks the next ``np.zeros`` compile; one compile before it
    does not.
    """
    import numba

    numba.njit(cache=False)(_first_compile)(1)


def _first_compile(n):
    return n + 1


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-browser"):
        return
    skip = pytest.mark.skip(reason="pass --run-browser to run Playwright editor tests")
    for item in items:
        if "browser" in item.keywords:
            item.add_marker(skip)


def skip_mark_reason(mark) -> str:
    """The reason pytest would report for this ``skip`` or ``skipif`` *mark*.

    ``_pytest.skipping`` builds a ``Skip`` dataclass from ``*mark.args,
    **mark.kwargs``, whose single field is ``reason`` -- so ``skip("why")`` and
    ``skip(reason="why")`` are the same mark to pytest, and a reader that only
    looked at ``kwargs`` would see the sentinel on one and not the other.  A
    ``skipif`` takes its reason from ``kwargs`` only, its positional slot being
    the condition.
    """
    if "reason" in mark.kwargs:
        return str(mark.kwargs["reason"])
    if mark.name == "skip" and mark.args:
        return str(mark.args[0])
    return ""


def skipif_is_active(mark) -> bool:
    """Whether pytest's own evaluation would skip on this ``skipif`` *mark*.

    Mirrors ``_pytest.skipping.evaluate_skip_marks``: the condition may be
    positional *or* passed as ``condition=``, and a ``skipif`` carrying no
    condition at all is an unconditional skip.  Reading only ``mark.args`` --
    which this hook did -- silently escalated one of those three forms and let
    the other two skip with nothing to say so.

    Measured on pytest 9.1.1, three marks carrying the same sentinel reason:
    pytest skipped all three, ``any(mark.args)`` escalated one.  That is the
    single failure mode of this design that leaves no trace, and the trace is
    the whole point -- a real-data job that goes green having skipped is
    exactly what #261 was.

    A *string* condition is pytest's deferred-eval form, evaluated against the
    test module's globals.  Reproducing that here would be a second
    implementation of the thing this function exists to agree with, so it
    refuses rather than guessing; a dataset guard is built from
    ``_datasets.skip_reason`` and has never needed one.

    The refusal describes the MARK and names no caller.  It used to open with
    ``SUPERGLM_REQUIRE_DATA``, which was true of the only caller it had and
    became a lie as soon as it had two: ``tests/test_dataset_guard.py`` calls it
    with the switch unset and irrelevant.
    """
    conditions = (mark.kwargs["condition"],) if "condition" in mark.kwargs else mark.args
    if any(isinstance(condition, str) for condition in conditions):
        pytest.fail(
            f"cannot decide whether this skipif skips: its condition {conditions!r} is a "
            "string, which pytest defers and evaluates against the test module's globals. "
            "Pass the condition as a value.",
            pytrace=False,
        )
    return not conditions or any(conditions)


#: The mark names pytest turns into a skip, and which this hook therefore has to
#: reach.  ``skip`` was missing: a guard written
#: ``@pytest.mark.skip(reason=_datasets.skip_reason(...))`` carries the sentinel,
#: skips exactly like the ``skipif`` beside it, and was never escalated --
#: measured, ``1 skipped`` under an armed switch.  A ``skip`` has no condition,
#: so it always skips and therefore always escalates.
#:
#: That makes ``skip`` reachable here, NOT a shape a data-guarded suite may use.
#: With the parquet present -- the real-data job's own machine -- ``skip_reason``
#: returns ``None``, so the reason is the string ``"None"``, the sentinel is gone
#: and this hook is blind again while the mark still skips unconditionally.
#: ``tests/test_dataset_guard.py`` rejects a ``skip`` in those three suites on
#: sight, and IMPORTS this tuple to do it: the two halves were widened apart once
#: -- the hook here, not the discovery there -- and a one-line
#: ``@pytest.mark.skip`` bought a green tick in the window between.
_SKIPPING_MARKS = ("skip", "skipif")


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Under ``SUPERGLM_REQUIRE_DATA``, turn a dataset skip into a FAILURE.

    Scoped to the items actually carrying a dataset skip, which is the whole
    point of doing it here rather than raising from :mod:`tests._datasets`.
    Raising at import time collapses the importing module's entire collection,
    so one unreadable parquet deleted ~33 synthetic tests with no stake in it --
    a worse diagnostic than the silent skip it replaced, and one that would fire
    on a transient fetch failure once CI carries the dataset.

    ``tryfirst`` so this runs before pytest's own skipping plugin evaluates the
    ``skipif`` and turns the item into a skip we can no longer see.  Load-bearing
    and measured: dropping it turns the escalation back into a silent skip.

    The sentinel is checked before the condition, so the string-condition
    refusal in :func:`skipif_is_active` can only ever reach a mark this project
    built.
    """
    from . import _datasets

    if not _datasets.require_data():
        return
    for name in _SKIPPING_MARKS:
        for mark in item.iter_markers(name=name):
            reason = skip_mark_reason(mark)
            if not reason.startswith(_datasets.SKIP_SENTINEL):
                continue
            if mark.name == "skip" or skipif_is_active(mark):
                pytest.fail(f"SUPERGLM_REQUIRE_DATA is set, but {reason}", pytrace=False)


@pytest.fixture
def no_endpoint_trial(monkeypatch):
    """Let a flat smoothing component walk to its bound: the search makes no endpoint trial.

    For a test whose subject is what such a walk leads to, as an outward plateau
    or a cap reached late.
    """
    from superglm.distributional.smoothing import loop

    monkeypatch.setattr(loop, "endpoint_trial_names", lambda *_: ())


@pytest.fixture
def no_aitken_finish(monkeypatch):
    """Leave the default search's finish to its plateau: Aitken's estimate hands nothing over.

    For a test whose subject is the plateau the rounds reach, or the finish there.
    """
    from superglm.distributional.smoothing import loop

    monkeypatch.setattr(loop._SmoothingSearch, "_aitken_hands_off", lambda self: False)


@pytest.fixture
def no_uphill_handoff(monkeypatch):
    """Let the rounds backtrack along an uphill step: no exact gradient cuts a round short.

    For a test whose subject is the plateau the rounds reach, or the finish there.
    """
    from superglm.distributional.smoothing import loop

    monkeypatch.setattr(loop._SmoothingSearch, "_uphill", lambda self, log_steps: False)


@contextmanager
def scales_at_the_fitted_means():
    """Keep unpenalised scale columns inside coefficient fits at the penalised-likelihood mode, as in ``fit``.

    For tests whose subject is a smoothing-search step that they count or replace.
    """
    with pytest.MonkeyPatch.context() as patch:  # Isolate from any patches the test undoes.
        patch.setattr("superglm.distributional.layout.SCALE_POWERS", {})
        yield


@pytest.fixture
def scale_at_the_fitted_means():
    """Apply ``scales_at_the_fitted_means`` for the whole test."""
    with scales_at_the_fitted_means():
        yield


@pytest.fixture
def every_sz_level_has_a_curve(monkeypatch):
    """Disable sparse-level curve dropping so every ``sz`` level keeps its own curve.

    Used by tests that pin legacy saved-model behaviour or models carrying a redundant main
    term on the grouping column.
    """
    monkeypatch.setattr("superglm.dm_builder._level_claims", lambda *args: None, raising=False)
    every = "superglm.distributional.model.level_claims"
    monkeypatch.setattr(every, lambda *args: {}, raising=False)


@pytest.fixture
def amounts_keep_every_curve(monkeypatch):
    """Keep every ``sz`` level's curve in unbounded ``SuperGLM`` (Gaussian/Gamma) fits.

    Used by solver and reporting tests that exercise free thin-level lines (as in legacy
    saves or terms where fewer than two groups would retain a curve); the thin-group rule
    itself is tested in ``test_sz_thin_groups.py``.
    """
    from superglm import dm_builder

    claims = dm_builder._level_claims
    monkeypatch.setattr(
        dm_builder, "_level_claims", lambda *args: claims(*args) if args[-1] else None
    )


@pytest.fixture(autouse=True)
def _close_matplotlib_figures():
    """Close all matplotlib figures after each test to prevent resource leaks."""
    yield
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is not None:
        plt.close("all")


@pytest.fixture(scope="session")
def chromium_browser():
    playwright_api = pytest.importorskip("playwright.sync_api")
    with playwright_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        yield browser
        browser.close()
