"""Warning attribution for callers and feature builds, and quiet windows for internal probes."""

from __future__ import annotations

import functools
import os
import re
import sys
import threading
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import local
from typing import Any, cast

# Frames under this directory are superglm's own; a warning skips them to land
# on the caller's line however deep the call (Python 3.12, skip_file_prefixes).
_PACKAGE_PREFIX = os.path.dirname(os.path.abspath(__file__)) + os.sep
_feature_warnings = local()


def warn_caller(message: str | Warning, category: type[Warning] = UserWarning) -> None:
    """Warn at the first frame outside superglm (a ``Warning`` instance keeps its own class)."""
    warnings.warn(message, category, skip_file_prefixes=(_PACKAGE_PREFIX,))


def warn_left_out(names: str) -> None:
    """NEON: Warn that the rows of the fit are read without ``names``, what it was fitted with."""
    # NEON: wording of the message; score_test_zi() and dispersion_test() take no weights.
    warn_caller(
        f"these are the rows the model was fitted on, read without the {names} it was fitted with, "
        f"so the numbers are not the fit's; pass {names} where the method takes it"
    )


class FeatureBuildError(ValueError):
    """One feature's own build refused it; ``feature`` names the feature.

    SuperLSS reads it as the mark of a rule its term cannot take, which it drops with a
    warning. Any other ``ValueError`` of a compile refuses the declaration.
    """

    feature: Any = None


@contextmanager
def feature_build_messages(name: str, refuse: Callable[[], None] | None = None) -> Iterator[None]:
    """Name a feature's errors and report its built-in warnings at the build's caller.

    When ``refuse`` is given, it runs before wrapping a ``ValueError`` so a more
    specific refusal can be raised first.
    """
    pending: list[tuple[str, type[Warning]]] = []
    previous = getattr(_feature_warnings, "build", (None, None))
    _feature_warnings.build = name, pending
    try:
        yield
    except ValueError as err:
        if refuse is not None:
            refuse()
        refused = FeatureBuildError(f"Feature {name!r}: {err}")
        refused.feature = name
        raise refused from err
    finally:
        _feature_warnings.build = previous
    for message, category in pending:
        # This generator, contextlib.__exit__, the build, then its caller.
        warnings.warn(message, category, stacklevel=4)


def warn_feature(
    message: str,
    feature_name: str | None,
    category: type[Warning] = UserWarning,
    *,
    stacklevel: int | None = 1,
) -> None:
    """Use the active build's name for delegated warnings on the emitting thread.

    Outside a build, a named warning or a stacklevel of None uses the first
    caller outside superglm. An unnamed warning with a stacklevel uses that frame.
    """
    name, pending = getattr(_feature_warnings, "build", (None, None))
    if feature_name is None:
        feature_name = name
    if feature_name is None and stacklevel is not None:
        warnings.warn(message, category, stacklevel=stacklevel + 1)
        return
    if feature_name is not None:
        message = f"Feature {feature_name!r}: {message}"
    if pending is None:
        warn_caller(message, category)
    else:
        pending.append((message, category))


# Python 3.14 can give ``catch_warnings`` to the running context alone; 3.12, 3.13 and the
# default 3.14 build share one filter list between threads.
_CONTEXT_FILTERS = bool(getattr(sys.flags, "context_aware_warnings", False))


class _Gate:
    """The message pattern of an ``ignore`` filter that matches only in a context quieting it."""

    __slots__ = ("_pattern",)
    # scikit-learn sets every filter again by its pattern, in its workers: one that never matches.
    pattern = "(?!)"

    def __init__(self, message: str) -> None:
        self._pattern = re.compile(message, re.I)

    def match(self, text: str) -> re.Match[str] | None:
        return self._pattern.match(text) if self in _quieted.get() else None


_quieted: ContextVar[tuple[_Gate, ...]] = ContextVar("superglm_quieted_warnings", default=())
# Named through its module: ``Lock`` is a function on 3.12 and a class from 3.13, and nothing
# this module imports by name may differ between Python versions.
_installing = threading.Lock()


@functools.cache
def _gate_filter(category: type[Warning], message: str) -> tuple:
    return ("ignore", _Gate(message), category, None, 0)


def _reached_first(entry: tuple) -> bool:
    """Whether ``entry`` is in the filters ahead of any that act on its warnings but to ignore."""
    category = entry[2]
    for item in warnings.filters:
        if item is entry:
            return True
        # A filter's category may be a tuple of classes; it overlaps if any member does.
        members = item[2] if isinstance(item[2], tuple) else (item[2],)
        overlaps = any(
            issubclass(category, other) or (isinstance(other, type) and issubclass(other, category))
            for other in members
        )
        if item[0] != "ignore" and overlaps:
            return False
    return False


@contextmanager
def quiet_warnings(category: type[Warning] = Warning, message: str = "") -> Iterator[None]:
    """Ignore warnings of ``category`` whose text ``message`` matches, in this context only.

    ``message`` is a regular expression matched at the start of the text, as in ``filterwarnings``.

    ``catch_warnings`` with ``filterwarnings("ignore", message, category)``, except that every
    other thread keeps its warnings. Where the filter list is shared, one standing ``ignore``
    filter per ``(category, message)`` sits ahead of any filter that would act on its warnings,
    and matches only while a context variable names it: the block's own thread, and superglm's
    pool tasks, which run in a copy of their caller's context. An ignored warning is not entered
    in the ``once``/``default`` registry, and the standing filter clears no registry.
    """
    if _CONTEXT_FILTERS:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message, category)
            yield
        return
    entry = _gate_filter(category, message)
    with _installing:
        if not _reached_first(entry):
            # One slice assignment moves the gate to the front: every other entry keeps its
            # index or moves one later, so a warning scanning the list by index on another
            # thread can read an entry twice but never skip one.
            filters = cast(list, warnings.filters)
            filters[:] = [entry, *(item for item in filters if item is not entry)]
    token = _quieted.set((*_quieted.get(), entry[1]))
    try:
        yield
    finally:
        _quieted.reset(token)
