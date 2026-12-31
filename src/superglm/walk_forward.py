"""Walk-forward cross-validation splitter over time-ordered labels and incremental update stepping.

``WalkForward`` splits a table by whole date or group labels rather than by rows. ``on_table``
resolves the labels and gap for :func:`~superglm.cross_validate` and returns a ``Walk`` bound to
one table. ``Updates`` drives ``fit_mode="update"`` by identifying new rows for each fold and
stepping the fitted model forward, while ``require_updatable`` rejects incompatible models before
any fold runs and ``labels_given`` normalises caller-supplied ``groups=`` labels.

Not here: the fold loop and scoring (``model_selection``), label parsing
(``model.cluster_ops.read_labels``), cluster ordering (``reml.cluster_noise.Clusters``) and the
model update itself (``model.update_ops``).

Method: rolling-origin evaluation (Tashman, *Int. J. Forecasting* 16, 2000). The gap between
training and test blocks is the one-sided form of h-block cross-validation (Burman, Chow and
Nolan, *Biometrika* 81, 1994), also called purging in finance: because all training rows precede
the test block, no rows are left out after it.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm.distributions import resolve_distribution
from superglm.links import resolve_link
from superglm.model.base import validate_selection_penalty_for_reml
from superglm.model.cluster_ops import read_labels, require_cluster_column, require_time_order
from superglm.model.fit_state import configured_family, configured_link, configured_penalty
from superglm.model.update_checks import check_declared, check_model, check_window
from superglm.reml.cluster_noise import Clusters

#: The columns ``fold_scores`` gains for a ``WalkForward``: labels, both ends included.
DATE_COLUMNS = ("trained from", "trained to", "tested from", "tested to")


@dataclass(frozen=True)
class WalkForward:
    """Time-ordered cross-validation splitter that trains on the past and tests on later dates.

    A splitter for :func:`~superglm.cross_validate` and any tool that accepts a scikit-learn
    splitter. It counts whole labels — each distinct value of the date or grouping column, such
    as a single trading date — rather than rows, so a date is never split across training and
    test sets and rows may appear in any order.

    Test blocks are counted backwards from the newest label. Each block holds ``test`` labels,
    blocks follow one another without omissions, and the newest label is always tested. Labels
    too old to fill a training window or a test block are only trained on or left out.

    Labels must sort in chronological order: dates, numbers or ISO 8601 text such as
    ``2024-01-31``. Other text is refused. In :func:`~superglm.cross_validate`, labels come from
    the model's ``cluster=`` column unless ``groups=`` is passed. In other tools, pass ``groups=``
    (use ``groups=np.arange(len(X))`` for one label per row in table order).

    In :func:`~superglm.cross_validate`, only labels carrying at least one row of positive sample
    weight are counted, matching ``horizon=``. A zero-weight row goes with its own label, or with
    the latest earlier positive-weight label when its own has none (and enters no fold if none
    precedes it or its label is missing).

    Parameters
    ----------
    test : int
        Number of labels in each test block (at least 1).
    train : int
        Number of labels before the gap that each fold trains on (at least 1).
    expanding : bool, default False
        If ``True``, train on every label before the gap (at least ``train`` labels) instead of a
        fixed rolling window of ``train`` labels.
    gap : int, optional
        Number of labels left out between each fold's training set and its test block. Defaults to
        ``horizon - 1`` in :func:`~superglm.cross_validate` for a model with ``horizon=``, so no
        training response overlaps the test block and every training response was known on the
        first test date. Defaults to ``0`` for any other model and in any other tool. An explicit
        value is used as given.

    See Also
    --------
    cross_validate : Supports ``fit_mode="update"`` to step a model from fold to fold with
        :meth:`SuperGLM.update <superglm.SuperGLM.update>`.

    Examples
    --------
    >>> import numpy as np
    >>> from superglm import WalkForward
    >>> dates = np.repeat([1, 2, 3, 4, 5], 2)
    >>> for train, test in WalkForward(test=1, train=2, gap=1).split(dates, groups=dates):
    ...     print(dates[train], dates[test])
    [1 1 2 2] [4 4]
    [2 2 3 3] [5 5]
    """

    test: int
    train: int
    expanding: bool = field(default=False, kw_only=True)
    gap: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.expanding, bool | np.bool_):
            raise ValueError(
                f"WalkForward expanding must be True or False, got {self.expanding!r}."
            )
        gap = 0 if self.gap is None else self.gap
        for name, value, least in (
            ("test", self.test, 1),
            ("train", self.train, 1),
            ("gap", gap, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < least:
                raise ValueError(
                    f"WalkForward {name} must be a whole number of labels (at least {least}), "
                    f"got {value!r}."
                )
            if getattr(self, name) is not None:
                # Convert NumPy unsigned integers to Python int so backwards subtraction cannot
                # underflow.
                object.__setattr__(self, name, int(value))

    def split(self, X: Any = None, y: Any = None, groups: Any = None) -> Iterator:
        """Yield ``(train, test)`` row-position arrays for each fold in chronological order.

        Parameters
        ----------
        X, y : array-like, optional
            Used only to verify that their row counts match ``groups``.
        groups : array-like
            Label for each row (required).

        Returns
        -------
        iterator of tuple of ndarray
            ``(train, test)`` row positions for each fold, ordered label by label and in original
            row order within each label.
        """
        return self._walk(*_given(groups, X, y), "groups", self.gap or 0).split()

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Return the number of folds defined by ``groups``; parameters match :meth:`split`."""
        return len(self._walk(*_given(groups, X, y), "groups", self.gap or 0).bounds)

    def _walk(self, clusters: Clusters, labels: pd.Index, column: Hashable, gap: int) -> Walk:
        """Build a :class:`Walk` over ``labels`` with ``gap`` labels omitted before each test."""
        require_time_order(column, labels, "WalkForward")
        count, needed = clusters.count, self.train + gap + self.test
        if count < needed:
            raise ValueError(
                f"WalkForward(test={self.test}, train={self.train}) with a gap of {gap} needs "
                f"{needed} labels of {column!r} for one fold, and there are {count}. Reduce "
                f"train= and test= to at most {max(count - gap, 0)} together."
            )
        blocks = (count - self.train - gap) // self.test
        tested = count - self.test * np.arange(blocks, 0, -1)
        stop = tested - gap
        start = np.zeros_like(stop) if self.expanding else stop - self.train
        rows = clusters.order
        rows.setflags(write=False)  # Each fold slices a view of this shared array.
        bounds = np.column_stack([start, stop, tested, tested + self.test])
        return Walk(rows, clusters.start, labels, bounds)


@dataclass(frozen=True)
class Walk:
    """A :class:`WalkForward` split bound to one table.

    ``rows`` lists row positions in label order, ``start`` marks each label's slice boundary in
    ``rows``, ``labels`` holds the ordered positive-weight labels and ``bounds`` stores each
    fold's half-open ``[train_start, train_stop, test_start, test_stop]`` label ranges.
    """

    rows: NDArray[np.intp]
    start: NDArray[np.intp]
    labels: pd.Index
    bounds: NDArray[np.intp]

    @property
    def rolls(self) -> bool:
        """Return whether a later fold drops labels that the first fold trains on."""
        return bool(self.bounds[-1, 0] > self.bounds[0, 0])

    def split(self, X: Any = None, y: Any = None, groups: Any = None) -> Iterator:
        """Yield each fold's ``(train, test)`` row positions as read-only views of ``rows``."""
        for a, b, c, d in self.start[self.bounds]:
            yield self.rows[a:b], self.rows[c:d]

    def before_any_test(self, weights: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return ``weights`` zeroed outside the first fold's training rows.

        :func:`~superglm.cross_validate` uses these weights to pick factor base levels before the
        first fold, so no test row or later row influences an earlier forecast.
        """
        start, stop = self.start[self.bounds[0, :2]]
        found, rows = np.zeros(len(weights)), self.rows[start:stop]
        found[rows] = weights[rows]
        return found

    def ends(self, fold: int) -> dict[str, Hashable]:
        """Return the inclusive start and end labels of ``fold``, keyed by ``DATE_COLUMNS``."""
        return dict(zip(DATE_COLUMNS, self.labels[self.bounds[fold] - [0, 1, 0, 1]], strict=True))


def on_table(cv: WalkForward, model, frame, groups, weights: NDArray[np.float64]) -> Walk:
    """Bind ``cv`` to ``cross_validate``'s labels: ``groups`` when given, else ``cluster=``.

    When ``cv.gap`` is ``None``, the gap defaults to ``horizon - 1`` in labels of ``cluster=``.
    Passing ``groups`` that partition the rows differently from ``cluster=`` therefore requires an
    explicit ``gap=``.
    """
    column, reach = getattr(model, "_cluster", None), (getattr(model, "_horizon", None) or 1) - 1
    if column is None or groups is not None:
        found, column = _given(groups, weights=weights), "groups"
        if cv.gap is None and reach:
            own = _in_order(frame, model._cluster, weights)[0]
            if not np.array_equal(own.codes, found[0].codes):
                raise ValueError(
                    f"horizon= counts labels of {model._cluster!r}, whereas groups= divides the "
                    "rows differently, so WalkForward cannot infer the gap. Pass gap= in labels "
                    "of groups=, or omit groups=."
                )
    else:
        found = _in_order(frame, column, weights)
    return cv._walk(*found, column, reach if cv.gap is None else cv.gap)


def labels_given(groups) -> NDArray:
    """Convert ``groups=`` to a NumPy array, keeping the time zone on a Polars datetime column."""
    zoned = getattr(getattr(groups, "dtype", None), "time_zone", None) is not None
    return np.array(groups.to_list(), dtype=object) if zoned else np.asarray(groups)


def _given(
    groups, *rows: Any, weights: NDArray[np.float64] | None = None
) -> tuple[Clusters, pd.Index]:
    """Order ``groups=`` via ``_in_order``, weighting rows equally when ``weights`` is ``None``.

    Each non-``None`` array or frame in ``rows`` must have the same row count as ``groups``.
    """
    if groups is None:
        raise ValueError(
            "WalkForward counts labels such as dates, but none were supplied. Set cluster= on the "
            "model or pass groups= (use groups=np.arange(len(X)) for one label per row in table "
            "order)."
        )
    groups = labels_given(groups)
    for each in rows:
        if each is not None and np.shape(each)[0] != len(groups):
            raise ValueError(
                f"groups= has {len(groups)} labels for {np.shape(each)[0]} rows. Pass one label "
                "per row."
            )
    frame = as_eager_frame(pd.DataFrame({"groups": groups}))
    return _in_order(
        frame, "groups", np.ones(len(frame)) if weights is None else weights, "groups="
    )


def _in_order(
    frame, column: Hashable, weights: NDArray[np.float64], named: str = "cluster="
) -> tuple[Clusters, pd.Index]:
    """Return ordered positive-weight labels and a ``Clusters`` mapping each row to its label index.

    Matches the label counting of ``horizon=`` and ``update(last=)``. A zero-weight row is assigned
    to its own label, or to the latest earlier positive-weight label when its own has none; rows
    with no earlier positive-weight label or a missing label receive code ``-1`` (omitted from all
    folds).
    """
    require_cluster_column(frame, column)
    on = weights > 0.0
    labelled = ~np.asarray(pd.isna(frame.column_labels(column)))
    codes, labels = read_labels(frame, column, on | labelled, named)
    weighed = np.bincount(codes[on], minlength=len(labels)) > 0
    place = np.append(np.cumsum(weighed) - 1, -1)  # The last entry is read by code -1.
    return Clusters(place[codes], int(weighed.sum())), labels[weighed]


# ── fit_mode="update" ─────────────────────────────────────────────────────────


class Updates:
    """Incremental fold stepper for ``fit_mode="update"``.

    ``model`` holds the previous fold's fitted estimator, or ``None`` when the next fold must fit
    afresh. Each training set must consist of whole labels with new labels appended at the end and
    dropped labels removed only from the start. Labels come from ``cluster=`` (counted by
    ``update(last=)``), else ``groups=``, else one label per row.
    """

    def __init__(
        self,
        model,
        splitter: str,
        frame,
        groups,
        weights: NDArray[np.float64],
        rolls: bool = False,
    ) -> None:
        """Validate ``model`` for updating and index the labels that fold training sets must follow.

        ``rolls`` indicates that later folds drop older labels, which requires ``cluster=``.
        """
        require_updatable(model, weights)
        if rolls and model._cluster is None:
            raise ValueError(
                "Rolling folds drop older labels, which update() can only do on the model's "
                "cluster= column. Set cluster=, or pass expanding=True to WalkForward, or use "
                "fit_mode='fit_reml'."
            )
        self.model: Any = None
        self.last: int | None = None
        self._splitter, self._held, self._column = splitter, None, model._cluster
        if model._cluster is not None:
            self._clusters = _in_order(frame, model._cluster, weights)[0]
        elif groups is not None:
            self._clusters = _given(groups, weights=weights)[0]
        else:
            self._clusters = Clusters(np.arange(len(frame)), len(frame))

    def rows_to_fit(self, fold: int, train: NDArray[np.intp]) -> NDArray[np.intp]:
        """Return the rows of ``train`` to pass to this fold's fit, setting ``self.last``.

        Returns only the newly added rows when updating ``self.model``, or all of ``train`` when
        fitting afresh. Any ``ValueError`` raised here reflects an invalid splitter or model setup
        for the whole ``cross_validate`` call rather than a single fold failure.
        """
        codes, sizes = self._clusters.codes[train], np.diff(self._clusters.start)
        counts = np.bincount(codes[codes >= 0], minlength=len(sizes))
        before, held = self._held, np.flatnonzero(counts)
        whole = np.array_equal(counts[held], sizes[held])
        if not whole and self._column is not None:
            raise ValueError(
                f"Fold {fold} of {self._splitter} trains on part of a label of {self._column!r}, "
                "but update() requires whole labels of the model's cluster= column. Use "
                "cv=WalkForward(...) without groups=, or use fit_mode='fit_reml'."
            )
        follows = whole and len(held) > 0
        if follows and before is not None:
            stay = np.array_equal(held[held <= before[-1]], before[before >= held[0]])
            follows = stay and held[-1] > before[-1]
        if not follows:
            raise ValueError(
                f"Fold {fold} of {self._splitter} breaks the sequence fit_mode='update' requires: "
                "training sets must hold whole labels with new ones added at the end and old ones "
                "dropped only from the start. Use cv=WalkForward(...), or use fit_mode='fit_reml'."
            )
        self._held = held
        if before is None or self.model is None:
            return train
        self.last = len(held) if held[0] > before[0] else None
        with _naming_the_mode():
            check_model(self.model)
            check_window(self.model, self.last, None, False)
        return train[codes > before[-1]]

    def step(self) -> tuple[Any, Callable, dict[str, Any]]:
        """Return ``(model, model.update, {"last": self.last})`` for the next incremental fold.

        Uses a shallow copy because ``update()`` replaces all fitted state atomically, leaving the
        previous fold's estimator unchanged without duplicating arrays.
        """
        model = copy.copy(self.model)
        return model, model.update, {"last": self.last}


def require_updatable(model, weights: NDArray[np.float64] | None = None) -> None:
    """Raise ``ValueError`` before any fold if ``model`` cannot be updated.

    Runs the pre-fit compatibility checks for ``update()`` and appends the
    ``fit_mode='fit_reml'`` fallback to any refusal.
    """
    with _naming_the_mode():
        if not hasattr(model, "update"):
            raise ValueError(
                f"{type(model).__name__} does not support update(), which is only available on "
                "SuperGLM."
            )
        validate_selection_penalty_for_reml(configured_penalty(model))
        family = resolve_distribution(configured_family(model))
        link = resolve_link(configured_link(model), family)
        check_declared(model, family, link, model._retain_fit_state, weights)


@contextmanager
def _naming_the_mode():
    """Append the ``fit_mode='fit_reml'`` alternative to any ``ValueError`` raised inside."""
    try:
        yield
    except ValueError as refused:
        raise ValueError(f"{refused} In cross_validate, use fit_mode='fit_reml'.") from refused
