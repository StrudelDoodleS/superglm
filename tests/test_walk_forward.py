"""NEON: ``WalkForward`` and ``cross_validate(..., fit_mode="update")``.

facts: the folds are held to ones drawn label by label with sets, and to scikit-learn's
``TimeSeriesSplit`` where a label is one row; a fold's updated model is held to one ``fit_reml`` on
that fold's rows with the first fold's knots written out, to a millionth of a standard error.
"""

from __future__ import annotations

import logging
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit, cross_val_score

import superglm as sg
from superglm import WalkForward, cat, cross_validate, s
from tests._update_reference import assert_same

SHARES = 12


def drawn(labels, weights, test, train, expanding, gap):
    """Every fold as two sets of rows, drawn one label at a time from the newest back."""
    order = sorted(set(labels[weights > 0]))
    place = {}
    for row, label in enumerate(labels):
        earlier = [i for i, other in enumerate(order) if other <= label]
        place[row] = earlier[-1] if earlier else None
    folds, last = [], len(order)
    while last - test - gap - train >= 0:
        first = last - test
        oldest = 0 if expanding else first - gap - train
        trained = {row for row, at in place.items() if at in range(oldest, first - gap)}
        folds.insert(0, (trained, {row for row, at in place.items() if at in range(first, last)}))
        last = first
    return folds


@pytest.mark.parametrize("seed", range(12))
def test_every_fold_holds_the_labels_drawn_one_at_a_time(seed):
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.repeat(np.sort(rng.choice(200, 40, False)), rng.integers(1, 7, 40)))
    weights = np.where(rng.random(len(labels)) < 0.2, 0.0, 1.0)
    weights[np.isin(labels, rng.choice(labels, 3))] = 0.0  # Some labels have no weight at all.
    test, train, gap = (int(each) for each in rng.integers([1, 1, 0], [6, 12, 6]))
    cv = WalkForward(test, train, expanding=bool(seed % 2), gap=gap)
    frame, y = pd.DataFrame({"day": labels, "x": rng.random(len(labels))}), rng.random(len(labels))
    model = sg.SuperGLM(family="gaussian", terms=["x"], cluster="day")
    found = cross_validate(model, frame, y, cv=cv, sample_weight=weights)
    expected = drawn(labels, weights, test, train, cv.expanding, gap)
    assert [(set(a), set(b)) for a, b in found.fold_indices] == expected
    # Without a model every row counts.
    plain = [(set(a), set(b)) for a, b in cv.split(frame, groups=labels)]
    assert plain == drawn(labels, np.ones(len(labels)), test, train, cv.expanding, gap)
    assert cv.get_n_splits(groups=labels) == len(plain)
    # What the user is promised, read off the plain folds.
    days = np.unique(labels)
    tested = [np.unique(labels[[*rows]]) for _, rows in plain]
    np.testing.assert_array_equal(np.concatenate(tested), days[-test * len(plain) :])
    for (rows, _), block in zip(plain, tested, strict=True):
        apart = np.searchsorted(days, block[0]) - np.searchsorted(days, max(labels[[*rows]]))
        assert apart == gap + 1


@pytest.mark.parametrize("expanding", [False, True])
def test_one_row_a_label_gives_the_folds_of_time_series_split(expanding):
    n = 47
    cv = WalkForward(test=5, train=11, expanding=expanding, gap=3)
    ours = list(cv.split(np.zeros(n), groups=np.arange(n)))
    kept = None if expanding else 11
    theirs = TimeSeriesSplit(len(ours), test_size=5, gap=3, max_train_size=kept)
    for found, expected in zip(ours, theirs.split(np.zeros(n)), strict=True):
        np.testing.assert_array_equal(found[0], expected[0])
        np.testing.assert_array_equal(found[1], expected[1])
    with pytest.raises(ValueError):  # And no more of them would fit.
        list(TimeSeriesSplit(len(ours) + 1, test_size=5, gap=3 + 11).split(np.zeros(n)))


def test_other_tools_and_other_models_take_it():
    rng = np.random.default_rng(2)
    day = rng.permutation(np.repeat(np.arange(30), 8))
    X, cv = pd.DataFrame({"a": rng.random(240)}), WalkForward(test=5, train=15)
    y = np.exp(X["a"] + 0.3 * rng.normal(size=240))
    assert cross_val_score(LinearRegression(), X, y, groups=day, cv=cv).shape == (3,)
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean("a"), family.scale())
    found = cross_validate(model, X, y, cv=cv, groups=day)
    assert found.fold_scores["converged"].all()
    assert found.fold_scores["tested from"].tolist() == [15, 20, 25]


@pytest.fixture(scope="module")
def book():
    """60 dates of 12 shuffled rows: a curve, a factor, blanks, weights (some zero), an offset."""
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2024-01-01", periods=60)
    day = rng.permutation(np.repeat(np.arange(60), SHARES))
    n = len(day)
    frame = pd.DataFrame({"date": dates[day], "a": rng.random(n), "b": rng.random(n)})
    frame["f"] = rng.choice(["u", "v", "w"], n, p=[0.5, 0.3, 0.2])
    frame["c"] = np.where(rng.random(n) < 0.15, np.nan, rng.random(n))
    y = np.sin(5 * frame["a"]) + 0.4 * (frame["f"] == "v") + 0.3 * rng.normal(size=60)[day]
    y = (y + 0.5 * rng.normal(size=n)).to_numpy()
    weights = np.where(rng.random(n) < 0.1, 0.0, rng.choice([0.5, 1.0, 2.0], n))
    return SimpleNamespace(
        frame=frame, y=y, day=day, weights=weights, offset=0.2 * rng.normal(size=n)
    )


def model_of(terms=("a",), horizon=3, **options):
    options = {"family": "gaussian", "cluster": "date", "horizon": horizon, **options}
    return sg.SuperGLM(terms=list(terms), **options)


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("kind", ["dates", "text", "numbers"])
def test_dates_text_and_numbers_give_the_same_folds_and_name_their_ends(book, kind, backend):
    days = np.unique(book.frame["date"])
    labels = {
        "dates": lambda date: date,
        "text": lambda date: date.dt.strftime("%Y-%m-%d"),
        "numbers": lambda date: (date - days[0]).dt.days,
    }[kind]
    frame = book.frame[["date", "a"]].assign(date=labels(book.frame["date"]))
    frame = pl.from_pandas(frame) if backend == "polars" else frame
    found = cross_validate(model_of(), frame, book.y, cv=WalkForward(test=10, train=20))
    # The horizon of 3 leaves 2 dates out: folds test dates 30 to 39, 40 to 49 and 50 to 59.
    for (train, test), first in zip(found.fold_indices, (30, 40, 50), strict=True):
        assert set(train) == set(np.flatnonzero((book.day >= first - 22) & (book.day < first - 2)))
        assert set(test) == set(np.flatnonzero((book.day >= first) & (book.day < first + 10)))
    ends = found.fold_scores[["trained from", "trained to", "tested from", "tested to"]]
    expected = labels(pd.Series(days[[8, 27, 30, 39]]))
    assert [pd.Timestamp(e) if kind == "dates" else e for e in ends.iloc[0]] == list(expected)
    assert list(found.mean_scores) == ["deviance"]
    assert found.splitter == "WalkForward"


def test_the_gap_is_the_models_horizon_unless_one_is_given(book):
    def left_out(model, cv, groups=None):
        found = cross_validate(model, book.frame, book.y, cv=cv, groups=groups)
        train, test = found.fold_indices[-1]
        return book.day[test].min() - book.day[train].max() - 1

    assert left_out(model_of(horizon=6), WalkForward(10, 20)) == 5
    assert left_out(model_of(horizon=6), WalkForward(10, 20), groups=book.day) == 5
    assert left_out(model_of(horizon=6), WalkForward(10, 20, gap=1)) == 1
    assert left_out(model_of(horizon=None), WalkForward(10, 20)) == 0
    # Weeks are not the labels the horizon counts, so the gap in weeks must be given.
    with pytest.raises(ValueError, match="'date'.*gap="):
        left_out(model_of(horizon=6), WalkForward(2, 4), groups=book.day // 5)
    assert left_out(model_of(horizon=6), WalkForward(2, 4, gap=1), groups=book.day // 5) == 5


def test_what_cannot_be_walked_is_refused_with_what_would_do(book):
    with pytest.raises(ValueError, match="needs 72 labels of 'date'.* are 60.* 58 together"):
        cross_validate(model_of(), book.frame, book.y, cv=WalkForward(test=20, train=50))
    assert WalkForward(20, 38, gap=2).get_n_splits(groups=book.day) == 1
    unlabelled = model_of(cluster=None, horizon=None)
    with pytest.raises(ValueError, match=r"cluster=.*groups=np\.arange"):
        cross_validate(unlabelled, book.frame, book.y, cv=WalkForward(10, 20))
    with pytest.raises(ValueError, match=r"groups=np\.arange"):
        next(WalkForward(10, 20).split(book.frame))
    quarters = np.array([f"Q{1 + day // 15}_2024" for day in book.day])
    with pytest.raises(ValueError, match="WalkForward.*Q1_2024"):
        WalkForward(1, 1).get_n_splits(groups=quarters)
    with pytest.raises(ValueError, match="missing label.*groups="):
        WalkForward(1, 1).get_n_splits(groups=np.where(book.day == 3, np.nan, book.day))
    for wrong in ({"test": 0}, {"train": 2.5}, {"gap": -1}, {"test": True}):
        with pytest.raises(ValueError, match=f"{[*wrong][0]} must be a whole number"):
            WalkForward(**{"test": 1, "train": 1, **wrong})
    with pytest.raises(ValueError, match="expanding must be True or False, got 'false'"):
        WalkForward(1, 1, expanding="false")
    with pytest.raises(ValueError, match="700 labels for 720 rows"):
        WalkForward(10, 20).get_n_splits(book.frame, groups=book.day[:700])
    with pytest.raises(ValueError, match="'2024-01-01'.*name one time"):
        WalkForward(1, 1).get_n_splits(groups=["2024-01-01", "2024-01-02", "2024-01-02T00:00"])


def test_unsigned_counts_and_times_of_a_zone_are_read_as_given():
    counts = {"test": np.uint32(2), "train": np.uint32(4), "gap": np.uint32(1)}
    assert WalkForward(**counts).get_n_splits(groups=np.arange(10)) == 2
    midnight = pd.date_range("2024-03-28", periods=8, tz="Europe/Berlin")
    X, y = pd.DataFrame({"a": np.arange(8.0) % 3}), np.arange(8.0)
    model = model_of(cluster=None, horizon=None)
    for groups in (midnight, pl.from_pandas(midnight.to_series(index=range(8)))):
        found = cross_validate(model, X, y, cv=WalkForward(test=2, train=6), groups=groups)
        assert found.fold_scores["tested from"][0] == midnight[6]
    # The clocks change within them: the first texts end in +01:00, the last in +02:00.
    texts = [time.isoformat() for time in midnight]
    assert texts[0][-6:] != texts[-1][-6:]
    assert WalkForward(test=2, train=6).get_n_splits(groups=texts) == 1


@pytest.mark.parametrize("fit_mode", ["fit_reml", "update"])
def test_no_row_from_the_first_test_date_on_has_a_say_in_its_forecast(book, fit_mode):
    """NEON: Not even in which level is the base, chosen by weight before the first fold."""
    a, f = s("a", k=8), cat("f")
    later = book.weights * np.where((book.day >= 30) & (book.frame["f"] == "v"), 50.0, 1.0)
    forecasts = []
    for weights in (book.weights, later):
        found = cross_validate(
            model_of([a, f, sg.interaction(a, f)]),
            book.frame,
            book.y,
            cv=WalkForward(test=10, train=20),
            fit_mode=fit_mode,
            sample_weight=weights,
            return_oof=True,
        )
        forecasts.append(found.oof_predictions[found.fold_indices[0][1]])
    np.testing.assert_array_equal(*forecasts)


def knots_of(fitted):
    """Each curve's knots and range as the fit placed them, for ``s()``."""
    return {
        name: {"knots": [*spec.fitted_knots], "boundary": (spec._lo, spec._hi)}
        for name, spec in fitted._specs.items()
        if hasattr(spec, "fitted_knots")
    }


def two_curves(a=None, b=None):
    return [s("a", **(a or {"k": 8})), s("b", **(b or {"k": 6}))]


def levels_and_blanks(a=None, c=None):
    return [s("a", **(a or {"k": 8})), cat("f"), s("c", missing="level", **(c or {"k": 6}))]


@pytest.mark.parametrize(
    ("terms", "cv"),
    [(two_curves, WalkForward(4, 26, expanding=True)), (levels_and_blanks, WalkForward(1, 26))],
)
def test_every_updated_fold_is_fit_reml_on_its_rows(book, terms, cv):
    """NEON: 8 and 32 folds, each against one ``fit_reml`` with the first fold's knots."""
    given = {"sample_weight": book.weights, "offset": book.offset}
    found = cross_validate(
        model_of(terms()),
        book.frame,
        book.y,
        cv=cv,
        fit_mode="update",
        return_estimators=True,
        return_oof=True,
        **given,
    )
    assert len(found.estimators) == 32 // cv.test
    assert [*found.fold_scores["updated"]] == [False] + [True] * (32 // cv.test - 1)
    assert found.fold_scores["n_reml_iter"].min() > 0
    written = model_of(terms(**knots_of(found.estimators[0])))
    whole = cross_validate(
        written,
        book.frame,
        book.y,
        cv=cv,
        fit_mode="fit_reml",
        warm_start=False,
        return_estimators=True,
        return_oof=True,
        **given,
    )
    for fold, (its, expected) in enumerate(zip(found.estimators, whole.estimators, strict=True)):
        assert its._result.converged
        at = book.frame.iloc[found.fold_indices[fold][1]]
        assert_same(its, expected, at, np.zeros(len(at)))
    np.testing.assert_allclose(found.oof_predictions, whole.oof_predictions, atol=1e-7)
    np.testing.assert_allclose(found.fold_scores["deviance"], whole.fold_scores["deviance"], 1e-7)


def test_each_fold_keeps_its_own_model_and_blanks_come_before_the_first_block(book):
    call = {"cv": WalkForward(test=8, train=20), "fit_mode": "update", "return_oof": True}
    model = model_of([s("a", k=6)])
    kept = cross_validate(model, book.frame, book.y, return_estimators=True, **call)
    assert len({id(model) for model in kept.estimators}) == len(kept.fold_indices) == 4
    for model, (_, test) in zip(kept.estimators, kept.fold_indices, strict=True):
        np.testing.assert_array_equal(
            model.predict(book.frame.iloc[test]), kept.oof_predictions[test]
        )
    np.testing.assert_array_equal(np.isnan(kept.oof_predictions), book.day < 60 - 4 * 8)
    assert not kept.fold_indices[0][0].flags.owndata  # No copy of the rows for each fold.
    dropped = cross_validate(model_of([s("a", k=6)]), book.frame, book.y, **call)
    assert dropped.estimators is None
    np.testing.assert_array_equal(dropped.oof_predictions, kept.oof_predictions)
    # A scorer that keeps the models it is handed finds each fold's own.
    seen = []
    cross_validate(
        model_of([s("a", k=6)]),
        book.frame,
        book.y,
        scoring=lambda model, *_, **__: seen.append(model) or 0.0,
        **call,
    )
    assert len({id(model) for model in seen}) == 4


def test_the_folds_curves_can_be_drawn(book):
    pytest.importorskip("plotly")
    model = model_of([s("a", k=6)])
    call = {"cv": WalkForward(test=10, train=20), "fit_mode": "update"}
    found = cross_validate(model, book.frame, book.y, return_estimators=True, **call)
    drawn_by_fold = found.plot_terms_by_fold(book.frame, y=book.y, terms="a")
    assert {trace.name for trace in drawn_by_fold.data} >= {"fold_0", "fold_1", "fold_2"}
    assert set(found.curve_similarity) == {"a"}


def test_a_level_that_comes_later_fails_its_fold_and_the_next_starts_afresh(book, caplog):
    f = book.frame["f"]
    frame = book.frame.assign(f=np.where(f != "w", f, np.where(book.day >= 34, "new", "u")))
    call = {"cv": WalkForward(test=5, train=20), "fit_mode": "update"}
    model = model_of([s("a", k=6), cat("f")])
    with caplog.at_level(logging.WARNING, logger="superglm.model_selection"):
        found = cross_validate(model, frame, book.y, return_estimators=True, **call)
    # Training ends at dates 22, 27, 32, 37, 42, 47 and 52: the fourth fold meets the level.
    assert [*found.fold_scores["updated"]] == [False, True, True, False, False, True, True]
    assert [each is None for each in found.estimators] == [False] * 3 + [True] + [False] * 3
    assert np.isnan(found.fold_scores["deviance"]).tolist() == [False] * 3 + [True] + [False] * 3
    assert "Fold 3 failed" in caplog.text and "'new'" in caplog.text
    assert "new" in set(found.estimators[4].relativities()["f"]["level"])
    with pytest.raises(ValueError, match="'new'"):
        cross_validate(model, frame, book.y, error_score="raise", **call)


class _Named:
    """A splitter that draws the folds it is given."""

    def __init__(self, *folds):
        self.folds = folds

    def split(self, X, y, groups):
        yield from self.folds


def test_training_sets_that_do_not_follow_are_refused_by_the_splitters_name(book):
    model = model_of()

    def refused(cv, frame=book.frame, y=book.y, name=None):
        with pytest.raises(ValueError, match=f"{name or type(cv).__name__}.*WalkForward"):
            cross_validate(model, frame, y, cv=cv, groups=book.day[: len(y)], fit_mode="update")

    refused(KFold(3))
    refused(GroupKFold(3))
    weekly = model_of(cluster="week", horizon=None)
    frame = book.frame.assign(week=book.day // 5)
    with pytest.raises(ValueError, match="part of a label of 'week'.*without groups="):
        cross_validate(
            weekly, frame, book.y, cv=WalkForward(3, 12), groups=book.day, fit_mode="update"
        )
    order = np.argsort(book.day, kind="stable")
    refused(TimeSeriesSplit(4, test_size=30), book.frame.iloc[order], book.y[order])

    def days(first, last):
        return np.flatnonzero((book.day >= first) & (book.day < last))

    def folds(*trained):
        return _Named(*((rows, days(55, 60)) for rows in trained))

    refused(folds(days(5, 30), days(0, 40)))  # Older dates come in.
    refused(folds(days(0, 30), days(0, 30)))  # Nothing new.
    refused(folds(days(0, 30), days(0, 20)))
    middle = np.setdiff1d(days(0, 40), days(10, 12))
    refused(folds(days(0, 30), middle))  # Dates leave from the middle.
    refused(folds(days(0, 30), days(0, 40)[1:]))  # A date is cut in two.
    # One row a date is not cut by TimeSeriesSplit, whose training sets then do follow.
    first = np.unique(book.day, return_index=True)[1]
    alone = cross_validate(
        model_of([s("a", k=5)], horizon=None),
        book.frame.iloc[first],
        book.y[first],
        cv=TimeSeriesSplit(4, max_train_size=30),
        fit_mode="update",
    )
    assert [*alone.fold_scores["updated"]] == [False, True, True, True]


@pytest.mark.parametrize(
    ("options", "said"),
    [
        ({"family": "poisson"}, "family='gaussian'"),
        ({"terms": [sg.re("f")]}, "'f'"),
        ({"retain_fit_state": False}, "retain_fit_state=True"),
        ({"selection_penalty": 0.1}, "selection penalties"),
    ],
)
def test_a_model_update_cannot_take_is_refused_before_any_fold(book, options, said):
    splits = SimpleNamespace(split=None)
    splits.split = lambda *_: pytest.fail("a fold was drawn")
    with pytest.raises(ValueError, match=f"{re.escape(said)}.*fit_mode='fit_reml'"):
        cross_validate(model_of(**options), book.frame, abs(book.y), cv=splits, fit_mode="update")


def test_a_model_without_cluster_grows_but_does_not_roll(book):
    model = model_of([s("a", k=6)], cluster=None, horizon=None)
    call = {"groups": book.day, "fit_mode": "update", "return_oof": True}
    grown = cross_validate(
        model, book.frame, book.y, cv=WalkForward(10, 30, expanding=True), **call
    )
    assert [*grown.fold_scores["updated"]] == [False, True, True]
    model.fit_reml = lambda *_: pytest.fail("a fold was fitted")
    with pytest.raises(ValueError, match="cluster=, or pass expanding=True.*fit_mode='fit_reml'"):
        cross_validate(model, book.frame, book.y, cv=WalkForward(10, 30), **call)
    family = sg.GammaLS()
    lss = sg.SuperLSS(family, family.mean(s("a")), family.scale())
    with pytest.raises(ValueError, match="SuperLSS"):
        cross_validate(lss, book.frame, book.y, cv=WalkForward(10, 30), **call)
