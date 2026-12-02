"""A probe's quiet window ignores only its own context's warnings.

Python's filter list is shared by every thread on 3.12, 3.13 and the default 3.14 build, so a
probe quieted with ``catch_warnings`` and an ``ignore`` filter dropped the warnings any other
thread raised meanwhile: a concurrent fit came back unconverged without its ``ConvergenceWarning``.
"""

from __future__ import annotations

import threading
import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import Categorical, ConvergenceWarning, Numeric, SuperGLM
from superglm._warn import quiet_warnings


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


def test_a_probe_stays_quiet_under_an_error_filter_set_after_an_earlier_probe():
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


def test_a_quieted_warning_is_not_registered_and_its_first_real_occurrence_shows():
    """Under ``default`` a warning shows once per location; a quieted one does not count.

    Mutation check: quieting by replacing ``showwarning`` registers the location and hides it.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        with quiet_warnings(UserWarning, "one loc"):
            _repeat()
        _repeat()
        _repeat()
    assert [str(w.message) for w in caught] == ["one location"]
