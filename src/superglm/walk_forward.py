"""NEON: Walk forward over dates: the folds, and one model stepped through them by ``update()``.

``WalkForward`` is the splitter a user writes; ``on_table`` gives it a model's labels and gap for
``cross_validate`` and returns the ``Walk`` over that table; ``Updates`` is ``fit_mode="update"``:
which rows of a training set are new, and the model that takes them.

Not here: the fold loop and the scores (``model_selection``), how labels are read
(``model.cluster_ops.read_labels``) and put in order (``reml.cluster_noise.Clusters``), and the
update itself (``model.update_ops``).

Method: rolling-origin evaluation (Tashman, *Int. J. Forecasting* 16, 2000). The gap is one side of
h-block cross-validation (Burman, Chow and Nolan, *Biometrika* 81, 1994), "purging" in finance:
training rows all lie before the test block, so nothing is left out after it.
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
    """NEON: Folds that train on the past and test on the dates after it, moving forward in time.

    facts: a splitter for ``cross_validate``, or for any tool that takes a scikit-learn one. It
    counts labels, not rows: a label (a date) is never cut in two, and rows may lie in any order.
    Test blocks are counted back from the newest label: each holds ``test`` labels, they follow
    each other without a hole, and the newest label is always tested; labels too old to fill a
    training set or a block are only trained on or left out.

    Labels must sort in time: dates, numbers or ISO text such as ``2024-01-31``; other text is
    refused. In ``cross_validate`` they are the model's ``cluster=`` column, or ``groups=`` when
    given; in any other tool, ``groups=``. ``groups=np.arange(len(X))`` says one row a label, in
    this order.

    In ``cross_validate``, only labels with a row of positive weight are counted, as ``horizon=``
    counts them. A row of zero weight goes with its label, or with the label before it when its own
    has no weight.

    Parameters
    ----------
    test : int
        NEON: labels in each test block, at least 1.
    train : int
        NEON: labels each fold trains on: the ``train`` labels before the gap.
    expanding : bool, default False
        NEON: train on every label before the gap instead, at least ``train`` of them.
    gap : int, optional
        NEON: labels left out between training and test. By default ``horizon - 1`` in
        ``cross_validate`` for a model with ``horizon=``, so that no training response reaches into
        the test block and each was known on the block's first date; 0 for any other model and in
        any other tool. A number given stands as given.

    See Also
    --------
    cross_validate : NEON: ``fit_mode="update"`` steps from fold to fold by ``update()``.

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
            raise ValueError(f"NEON: expanding must be True or False, got {self.expanding!r}.")
        gap = 0 if self.gap is None else self.gap
        for name, value, least in (
            ("test", self.test, 1),
            ("train", self.train, 1),
            ("gap", gap, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < least:
                raise ValueError(
                    f"NEON: {name} must be a whole number of labels, at least {least}, got {value!r}."
                )
            if getattr(self, name) is not None:
                object.__setattr__(
                    self, name, int(value)
                )  # NEON: An unsigned one cannot count back.

    def split(self, X: Any = None, y: Any = None, groups: Any = None) -> Iterator:
        """NEON: Yield ``(train, test)`` row positions of each fold, in time order.

        Parameters
        ----------
        X, y : array-like, optional
            NEON: read for their number of rows only.
        groups : array-like
            NEON: each row's label. Required.

        Returns
        -------
        iterator of tuple of ndarray
            NEON: positions run label by label, within a label in row order.
        """
        return self._walk(*_given(groups, X, y), "groups", self.gap or 0).split()

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """NEON: Return the number of folds ``groups`` holds; parameters as in :meth:`split`."""
        return len(self._walk(*_given(groups, X, y), "groups", self.gap or 0).bounds)

    def _walk(self, clusters: Clusters, labels: pd.Index, column: Hashable, gap: int) -> Walk:
        """NEON: the folds over ``labels`` with ``gap`` labels left out before each test block."""
        require_time_order(column, labels, "WalkForward")
        count, needed = clusters.count, self.train + gap + self.test
        if count < needed:
            raise ValueError(
                f"NEON: WalkForward(test={self.test}, train={self.train}) with a gap of {gap} "
                f"needs {needed} labels of {column!r} for one fold, and there are {count}: "
                f"train= and test= can be {max(count - gap, 0)} together."
            )
        blocks = (count - self.train - gap) // self.test
        tested = count - self.test * np.arange(blocks, 0, -1)
        stop = tested - gap
        start = np.zeros_like(stop) if self.expanding else stop - self.train
        rows = clusters.order
        rows.setflags(write=False)  # NEON: every fold is a view of this one array.
        bounds = np.column_stack([start, stop, tested, tested + self.test])
        return Walk(rows, clusters.start, labels, bounds)


@dataclass(frozen=True)
class Walk:
    """NEON: a ``WalkForward`` on one table: ``rows`` in label order, where each label's ``start``.

    ``bounds``: one row a fold, the half-open ranges of labels trained on and tested.
    """

    rows: NDArray[np.intp]
    start: NDArray[np.intp]
    labels: pd.Index
    bounds: NDArray[np.intp]

    @property
    def rolls(self) -> bool:
        """NEON: whether a later fold drops labels the first one trains on."""
        return bool(self.bounds[-1, 0] > self.bounds[0, 0])

    def split(self, X: Any = None, y: Any = None, groups: Any = None) -> Iterator:
        """NEON: yield each fold's ``(train, test)`` rows, read-only views of ``rows``."""
        for a, b, c, d in self.start[self.bounds]:
            yield self.rows[a:b], self.rows[c:d]

    def before_any_test(self, weights: NDArray[np.float64]) -> NDArray[np.float64]:
        """NEON: ``weights``, but zero on every row the first fold does not train on.

        ``cross_validate`` chooses base levels by weight before the first fold; so chosen, no row
        a fold tests, or any later one, has a say in a forecast.
        """
        start, stop = self.start[self.bounds[0, :2]]
        found, rows = np.zeros(len(weights)), self.rows[start:stop]
        found[rows] = weights[rows]
        return found

    def ends(self, fold: int) -> dict[str, Hashable]:
        """NEON: the first and last label fold ``fold`` trains on and tests (``DATE_COLUMNS``)."""
        return dict(zip(DATE_COLUMNS, self.labels[self.bounds[fold] - [0, 1, 0, 1]], strict=True))


def on_table(cv: WalkForward, model, frame, groups, weights: NDArray[np.float64]) -> Walk:
    """NEON: ``cv`` over the labels ``cross_validate`` gives it: ``groups``, else ``cluster=``.

    ``gap=None`` becomes the model's ``horizon - 1``, which counts labels of ``cluster=``; so
    ``groups`` that divide the rows in another way need a gap of their own.
    """
    column, reach = getattr(model, "_cluster", None), (getattr(model, "_horizon", None) or 1) - 1
    if column is None or groups is not None:
        found, column = _given(groups, weights=weights), "groups"
        if cv.gap is None and reach:
            own = _in_order(frame, model._cluster, weights)[0]
            if not np.array_equal(own.codes, found[0].codes):
                raise ValueError(
                    f"NEON: horizon= counts labels of {model._cluster!r} and groups= gives others, "
                    "so WalkForward cannot tell the gap; pass gap= in labels of groups=, or leave "
                    "groups= out."
                )
    else:
        found = _in_order(frame, column, weights)
    return cv._walk(*found, column, reach if cv.gap is None else cv.gap)


def labels_given(groups) -> NDArray:
    """NEON: ``groups=`` as an array; a Polars column of times keeps its time zone."""
    zoned = getattr(getattr(groups, "dtype", None), "time_zone", None) is not None
    return np.array(groups.to_list(), dtype=object) if zoned else np.asarray(groups)


def _given(
    groups, *rows: Any, weights: NDArray[np.float64] | None = None
) -> tuple[Clusters, pd.Index]:
    """NEON: ``_in_order`` for labels given as ``groups=``; every row counts without ``weights``.

    ``rows``: what the labels go with, each of as many rows or ``None``.
    """
    if groups is None:
        raise ValueError(
            "NEON: WalkForward counts labels such as dates, and has none: give the model cluster= "
            "or pass groups=; groups=np.arange(len(X)) says one row a label, in this order."
        )
    groups = labels_given(groups)
    for each in rows:
        if each is not None and np.shape(each)[0] != len(groups):
            raise ValueError(
                f"NEON: groups= has {len(groups)} labels for {np.shape(each)[0]} rows; give one "
                "label a row."
            )
    frame = as_eager_frame(pd.DataFrame({"groups": groups}))
    return _in_order(
        frame, "groups", np.ones(len(frame)) if weights is None else weights, "groups="
    )


def _in_order(
    frame, column: Hashable, weights: NDArray[np.float64], named: str = "cluster="
) -> tuple[Clusters, pd.Index]:
    """NEON: the labels with a row of positive weight, in order, and each row's place among them.

    These are the labels ``horizon=`` and ``update(last=)`` count. A row of zero weight goes with
    its label, or with the one before when its own has no weight; -1, in no fold, where there is
    none before or no label.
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
    """NEON: ``fit_mode="update"``: ``model`` is the fold before's, or ``None`` to fit afresh.

    A training set must follow from the one before: whole labels, some added at the end, any left
    out at the start. Labels are those of ``cluster=``, which ``update(last=)`` counts; without it,
    of ``groups``, and with neither each row is one.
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
        """NEON: ``rolls``: the folds are known to drop old labels, which takes ``cluster=``."""
        require_updatable(model, weights)
        if rolls and model._cluster is None:
            raise ValueError(
                "NEON: these folds drop their oldest labels, and update() can only drop labels of "
                "the model's cluster= column; give the model cluster=, or pass expanding=True to "
                "WalkForward, or use fit_mode='fit_reml'."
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
        """NEON: the rows of ``train`` this fold's fit reads: the new ones where ``model`` is held.

        Sets ``last``. What raises here is the whole call's fault, not one fold's.
        """
        codes, sizes = self._clusters.codes[train], np.diff(self._clusters.start)
        counts = np.bincount(codes[codes >= 0], minlength=len(sizes))
        before, held = self._held, np.flatnonzero(counts)
        whole = np.array_equal(counts[held], sizes[held])
        if not whole and self._column is not None:
            raise ValueError(
                f"NEON: fold {fold} of {self._splitter} trains on part of a label of "
                f"{self._column!r}, and update() takes whole labels of the model's cluster= "
                "column. Use cv=WalkForward(...) without groups=, or fit_mode='fit_reml'."
            )
        follows = whole and len(held) > 0
        if follows and before is not None:
            stay = np.array_equal(held[held <= before[-1]], before[before >= held[0]])
            follows = stay and held[-1] > before[-1]
        if not follows:
            raise ValueError(
                f"NEON: fit_mode='update' needs training sets that follow each other: whole labels, "
                f"new ones added at the end and old ones dropped at the start; fold {fold} of "
                f"{self._splitter} is not so. Use cv=WalkForward(...), or fit_mode='fit_reml'."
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
        """NEON: this fold's model before it takes its rows, its ``update`` and the arguments.

        ``update()`` replaces all that a model holds, so a copy that shares every array with the
        fold before's leaves that one as it was, and costs nothing.
        """
        model = copy.copy(self.model)
        return model, model.update, {"last": self.last}


def require_updatable(model, weights: NDArray[np.float64] | None = None) -> None:
    """NEON: raise ``update()``'s own refusal of ``model``, before any fit and whatever the rows."""
    with _naming_the_mode():
        if not hasattr(model, "update"):
            raise ValueError(f"NEON: a {type(model).__name__} has no update().")
        validate_selection_penalty_for_reml(configured_penalty(model))
        family = resolve_distribution(configured_family(model))
        link = resolve_link(configured_link(model), family)
        check_declared(model, family, link, model._retain_fit_state, weights)


@contextmanager
def _naming_the_mode():
    """NEON: add to a refusal of ``update()`` what ``cross_validate`` calls the way out."""
    try:
        yield
    except ValueError as refused:
        raise ValueError(f"{refused} NEON: In cross_validate: fit_mode='fit_reml'.") from refused
