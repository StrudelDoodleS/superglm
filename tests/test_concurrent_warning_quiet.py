"""A probe's quiet window ignores only its own context's warnings.

Python's filter list is shared by every thread on 3.12, 3.13 and the default 3.14 build, so a
probe quieted with ``catch_warnings`` and an ``ignore`` filter dropped the warnings any other
thread raised meanwhile: a concurrent fit came back unconverged without its ``ConvergenceWarning``.
"""

from __future__ import annotations

import re
import threading
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.utils.parallel import Parallel, delayed

from superglm import Categorical, ConvergenceWarning, Numeric, SuperGLM
from superglm._warn import _CONTEXT_FILTERS, quiet_warnings

shared_filters = pytest.mark.skipif(
    _CONTEXT_FILTERS, reason="context-aware warnings give each context its own filters"
)


def test_a_probe_on_another_thread_leaves_this_fits_convergence_warning(monkeypatch):
    """Thread A is held inside ``resolve_binding``'s quiet probe while this thread fits.

    The fit stops after one iteration and must warn. The probe's own warning stays quiet.
    Mutation check: quieting ``resolve_binding`` with ``catch_warnings`` and
    ``simplefilter("ignore")`` drops the fit's warning.
    """
    original = Categorical.build
    inside, release = threading.Event(), threading.Event()
    held: dict = {}

    def held_build(self, *args, **kwargs):
        if threading.current_thread() is held.get("thread"):
            warnings.warn("probe-only warning", UserWarning)
            inside.set()
            assert release.wait(60)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Categorical, "build", held_build)
    rng = np.random.default_rng(0)
    z = rng.normal(size=200)
    X = pd.DataFrame({"z": z})
    y = rng.gamma(shape=2.0, scale=np.exp(0.5 + 0.6 * z) / 2.0)
    labels = np.array(["a", "b", "a", "c"], dtype=object)
    bindings: list = []

    def probe():
        bindings.append(Categorical(base="first").resolve_binding(labels))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        held["thread"] = threading.Thread(target=probe)
        held["thread"].start()
        try:
            assert inside.wait(60)
            model = SuperGLM(
                family="gamma", link="log", max_iter=1, tol=1e-14, features={"z": Numeric()}
            ).fit(X, y)
        finally:
            release.set()
            held["thread"].join(60)
    assert not held["thread"].is_alive() and len(bindings) == 1
    assert bindings[0].levels == ("a", "b", "c")
    assert not model.result.converged
    assert [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    assert not [w for w in caught if "probe-only" in str(w.message)]


@pytest.mark.pins_behaviour
def test_a_probe_stays_quiet_under_an_error_filter_set_after_an_earlier_probe():
    """Pins that a quiet window outranks an ``error`` filter added after the last one opened.

    ``catch_warnings`` with an ``ignore`` filter did this too; the standing gate must keep it.
    """
    with warnings.catch_warnings():
        with quiet_warnings():
            pass
        warnings.simplefilter("error")
        with quiet_warnings():
            warnings.warn("probe", UserWarning)
        with pytest.raises(UserWarning, match="caller"):
            warnings.warn("caller", UserWarning)


def _repeat() -> None:
    warnings.warn("one location", UserWarning)


@pytest.mark.pins_behaviour
def test_a_quieted_warning_is_not_registered_and_its_first_real_occurrence_shows():
    """Pins that a quieted warning is not entered in the ``default`` registry.

    Under ``default`` a warning shows once per location; a quieted one does not count.

    Mutation check: quieting by replacing ``showwarning`` registers the location and hides it.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        with quiet_warnings(UserWarning, "one loc"):
            _repeat()
        _repeat()
        _repeat()
    assert [str(w.message) for w in caught] == ["one location"]


@pytest.mark.skipif(
    _CONTEXT_FILTERS,
    reason="context-aware quiet windows are catch_warnings, which resets registries",
)
def test_a_probe_keeps_default_deduplication_of_the_callers_warnings():
    """A warning shown once under ``default`` stays shown once across a probe.

    Mutation check: quieting with ``catch_warnings`` and an ``ignore`` filter resets every
    module's registry, so the second warning from the same line shows again.
    """
    labels = np.array(["a", "b", "a"], dtype=object)
    Categorical(base="first").resolve_binding(labels)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        _repeat()
        Categorical(base="first").resolve_binding(labels)
        _repeat()
    assert [str(w.message) for w in caught] == ["one location"]


def test_a_probe_stays_quiet_under_an_error_filter_on_a_tuple_of_categories():
    """A filter's category may be a tuple of classes, which overlaps the gate's ``Warning``."""
    with warnings.catch_warnings():
        with quiet_warnings():
            pass
        warnings.simplefilter("error", (UserWarning, FutureWarning))
        with quiet_warnings():
            warnings.warn("probe", UserWarning)
        with pytest.raises(UserWarning, match="caller"):
            warnings.warn("caller", UserWarning)


class _ScanWarning(UserWarning):
    pass


class _PausedFilters(list):
    """A filter list whose ``insert`` lets a paused scan run on before inserting."""

    def __init__(self, items, scan_resumes, scan_done):
        super().__init__(items)
        self.scan_resumes, self.scan_done = scan_resumes, scan_done

    def insert(self, index, item):
        self.scan_resumes.set()
        self.scan_done.wait(10)
        super().insert(index, item)


class _PauseOnce:
    """A filter message that never matches, and holds the first scan that reaches it."""

    def __init__(self, reached, resume):
        self.reached, self.resume = reached, resume

    def match(self, text):
        if not self.reached.is_set():
            self.reached.set()
            assert self.resume.wait(10)
        return None


@shared_filters
def test_moving_the_gate_never_lets_another_threads_scan_skip_a_filter():
    """A scan paused past the gate while a probe moves it still reaches the ``error`` filter.

    The filters, front first: an ``always`` filter that overlaps the gate's category (so the
    probe moves the gate), the gate, a filter that pauses the scan, the user's ``error``, then
    an ``ignore``. Mutation check: moving the gate by ``del`` then ``insert(0, ...)``, with the
    scan running on between the two, shifts ``error`` under the scan, which then ignores.
    """
    reached, resume, done = threading.Event(), threading.Event(), threading.Event()
    with warnings.catch_warnings():
        with quiet_warnings(_ScanWarning):
            pass
        gate = next(f for f in warnings.filters if f[2] is _ScanWarning and f[0] == "ignore")
        warnings.filters = _PausedFilters(
            [
                ("always", re.compile("never matches"), Warning, None, 0),
                gate,
                ("ignore", _PauseOnce(reached, resume), _ScanWarning, None, 0),
                ("error", None, _ScanWarning, None, 0),
                ("ignore", None, _ScanWarning, None, 0),
            ],
            resume,
            done,
        )
        raised: list = []

        def scan():
            try:
                warnings.warn("scanned", _ScanWarning)
            except _ScanWarning as err:
                raised.append(err)
            finally:
                done.set()

        scanner = threading.Thread(target=scan)
        scanner.start()
        try:
            assert reached.wait(10)
            with quiet_warnings(_ScanWarning):
                resume.set()
        finally:
            resume.set()
            scanner.join(10)
    assert not scanner.is_alive()
    assert [str(err) for err in raised] == ["scanned"]


def test_scikit_learn_runs_after_a_probe_and_keeps_its_warnings():
    """scikit-learn's ``Parallel`` sets every warning filter again from its pattern."""

    def work():
        warnings.warn("from the worker", UserWarning)
        return "done"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with quiet_warnings():
            pass
        assert Parallel()([delayed(work)()]) == ["done"]
    assert "from the worker" in [str(w.message) for w in caught]
