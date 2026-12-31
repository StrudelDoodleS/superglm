"""The Cross-validation tab: carried edits, stored folds, Run CV and Final fit."""

from __future__ import annotations

import dataclasses
import functools
import json
import pickle
import threading
import urllib.error
import urllib.request
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from superglm import Categorical, Numeric, Spline, SuperGLM, WalkForward, cat, cross_validate, s
from superglm.editor import EditorSession
from superglm.editor.cv import FINAL_NOT_RUN
from superglm.editor.lss.availability import LSS_UNAVAILABLE
from superglm.model_selection import _NO_LSS_FOLD_PLOT
from superglm.reml.observed_geometry import (
    ObservedGeometryInfeasibleError,
    ObservedModeNotCertifiedError,
)

pytestmark = pytest.mark.usefixtures("pooled_editor_server", "compact_editor_sessions")

_U = np.finfo(np.float64).eps / 2
# A fold that never saw a level holds it pinned, and the fit says so.
_EXPECTED_PIN = "ignore:.*pinned to.*:UserWarning"


def _model(selection_penalty=0.0) -> SuperGLM:
    return SuperGLM(
        family="poisson",
        selection_penalty=selection_penalty,
        features={
            "age": Spline(n_knots=4),
            "power": Numeric(),
            "region": Categorical(base="first"),
        },
    )


@pytest.fixture(scope="module")
def cv_frame():
    """120 rows: train 0-83, validation 84-101, test 102-119.

    Region's rows meet C first; the model orders its levels A, B, C.
    """
    rng = np.random.default_rng(20261003)
    n = 120
    X = pd.DataFrame(
        {
            "age": rng.uniform(18.0, 80.0, n),
            "power": rng.normal(0.0, 1.0, n),
            "region": rng.choice(["C", "A", "B"], n, p=[0.4, 0.35, 0.25]),
        }
    )
    eta = (
        -0.5
        + 0.2 * np.sin(X["age"].to_numpy() / 12.0)
        + 0.1 * X["power"].to_numpy()
        + np.select([X["region"] == "B", X["region"] == "C"], [0.25, -0.15], 0.0)
    )
    y = rng.poisson(np.exp(eta)).astype(np.float64)
    w = rng.uniform(0.5, 1.5, n)
    return X, y, w


@pytest.fixture(scope="module")
def cv_fit(cv_frame):
    """The model on the train rows, and a 3-fold cross_validate() of it there."""
    X, y, w = cv_frame
    train = slice(0, 84)
    model = _model().fit(X.iloc[train], y[train], sample_weight=w[train])
    supplied = cross_validate(
        _model(),
        X.iloc[train],
        y[train],
        cv=KFold(3, shuffle=True, random_state=0),
        sample_weight=w[train],
        scoring=("deviance", "gini", "nll"),
        return_estimators=True,
    )
    return model, supplied


def _splits(cv_frame):
    X, y, w = cv_frame
    return {
        "train_data": (X.iloc[:84], y[:84], w[:84]),
        "validation_data": (X.iloc[84:102], y[84:102], w[84:102]),
        "test_data": (X.iloc[102:], y[102:], w[102:]),
    }


def _post_json(url: str, payload: dict):
    from superglm.editor.widget import _LIVE_WIDGETS

    origin = url.rsplit("/", 1)[0]
    token = next(widget._token for widget in _LIVE_WIDGETS if widget.url == origin)
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "X-SuperGLM-Editor-Token": token},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _get_json(url: str):
    from superglm.editor.widget import _LIVE_WIDGETS

    origin = url.rsplit("/", 1)[0]
    token = next(widget._token for widget in _LIVE_WIDGETS if widget.url == origin)
    request = urllib.request.Request(url, headers={"X-SuperGLM-Editor-Token": token})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _post_error(url: str, payload: dict) -> tuple[int, dict]:
    with pytest.raises(urllib.error.HTTPError) as error:
        _post_json(url, payload)
    return error.value.code, json.loads(error.value.read().decode("utf-8"))


# ── Carrying hand edits onto another fit (D5) ────────────────────


def test_carried_spline_edit_is_clamped_past_a_narrower_fold_range(cv_frame, cv_fit):
    from superglm.editor.apply import _as_dense
    from superglm.editor.carry import model_with_edited_curves
    from superglm.plotting.comparison import _feature_beta

    X, y, w = cv_frame
    model, _supplied = cv_fit
    session = EditorSession.from_model(
        model, terms=["age"], train_data=(X.iloc[:84], y[:84], w[:84])
    )
    term = session.terms["age"]
    # A straight line lies in every spline basis, so the carried curve can
    # match it exactly; only its centring constant may move.
    line = 0.01 * term.x
    session.set_values("age", np.arange(term.size), line)
    narrow = X["age"].to_numpy()[:84] < 55.0
    fold = _model().fit(X.iloc[:84][narrow], y[:84][narrow], sample_weight=w[:84][narrow])

    carried = model_with_edited_curves(
        fold,
        {"age": session.terms["age"].copy()},
        X.iloc[:84][narrow],
        y[:84][narrow],
        w[:84][narrow],
        n_points=session.n_points,
    )

    spec = carried._specs["age"]
    lo, hi = spec.fitted_boundary
    beta = _feature_beta(carried, "age")
    curve = spec.score(term.x, beta)
    inside = term.x <= hi
    assert hi < term.x[-1]
    assert np.all(np.isfinite(curve))
    # Past the fold's range the spline holds its end value, as it does at
    # predict time: equal to it up to two dot products' rounding (Higham sec. 3.1).
    end_row = _as_dense(spec.transform(np.array([hi])))[0]
    end_tol = 2 * end_row.size * _U * np.sum(np.abs(end_row * beta))
    assert np.max(np.abs(curve[~inside] - spec.score(np.array([hi]), beta)[0])) <= end_tol
    # Inside it, the edited line plus one constant. A least-squares fit of a
    # representable target is accurate to about cond(design) * n * u * |target|
    # (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., sec. 20.1).
    grid = np.linspace(lo, hi, session.n_points)
    design = np.column_stack([np.ones(grid.size), _as_dense(spec.transform(grid))])
    tol = np.linalg.cond(design) * grid.size * _U * np.max(np.abs(line))
    assert np.ptp(curve[inside] - line[inside]) <= tol
    assert np.all(np.isfinite(carried.predict(X.iloc[:84][~narrow])))


def test_carried_level_edit_keeps_its_change_when_the_reference_moves():
    from superglm.editor.carry import model_with_edited_curves

    rng = np.random.default_rng(7)

    def rows(n, shares):
        x = rng.uniform(0.0, 10.0, n)
        region = rng.choice(["A", "B", "C"], n, p=shares)
        eta = -0.4 + 0.1 * np.sin(x) + np.select([region == "B", region == "C"], [0.3, -0.2], 0.0)
        return pd.DataFrame({"x": x, "region": region}), rng.poisson(np.exp(eta)).astype(float)

    X_train, y_train = rows(160, [0.5, 0.3, 0.2])
    X_more, y_more = rows(160, [0.1, 0.7, 0.2])
    X_all = pd.concat([X_train, X_more], ignore_index=True)
    y_all = np.concatenate([y_train, y_more])

    def fit(X, y):
        features = {"x": Spline(n_knots=6), "region": Categorical(base="most_exposed")}
        return SuperGLM(family="poisson", selection_penalty=0.0, features=features).fit(X, y)

    model = fit(X_train, y_train)
    refit = fit(X_all, y_all)
    assert (model._specs["region"]._base_level, refit._specs["region"]._base_level) == ("A", "B")
    session = EditorSession.from_model(model, train_data=(X_train, y_train))
    session.select_levels("region", ["C"])
    session.shift("region", 0.1)
    term = session.terms["region"]

    carried = model_with_edited_curves(
        refit, {"region": term.copy()}, X_all, y_all, n_points=session.n_points
    )

    probe = pd.DataFrame({"x": [5.0] * 3, "region": term.levels})
    log_carried = np.log(carried.predict(probe))
    change = log_carried - np.log(refit.predict(probe))
    edit = term.edited_log_effect - term.original_log_effect
    exposure = np.array([np.sum(X_all["region"] == level) for level in term.levels], dtype=float)
    # Per level: the carry's shift and difference from the base, predict's sum
    # (u|log| each), exp (2u) and log (2u|log|); a relativity is two levels and
    # two differences, about 16u max(1, |log|), and the weighted change adds three
    # 3-level means (gamma_6 each) and refit's predict, about 33u.
    tol = 64 * _U * max(1.0, np.max(np.abs(log_carried)))
    # The edited relativities hold exactly...
    np.testing.assert_allclose(
        log_carried - log_carried[0],
        term.edited_log_effect - term.edited_log_effect[0],
        rtol=0.0,
        atol=tol,
    )
    # ...and so does the edit's exposure-weighted change, whatever base the refit chose.
    assert abs(np.average(change, weights=exposure) - np.average(edit, weights=exposure)) <= tol


@pytest.mark.parametrize("kind", ["ordered", "categorical"])
def test_final_fit_carries_an_edit_on_an_integer_column_as_on_the_same_column_as_floats(kind):
    """band declares the levels 1.0 to 6.0 and is fitted on an int64 column, or on it as float64.

    The fit codes the row 1 as the level 1.0, but the editor weighed a level by
    the rows whose text matched its own, and "1" is not "1.0": every level
    weighed 0 on the int64 column. The carried edit was then centred by an
    unweighted mean, and Final fit's predictions moved by up to 3e-4.
    """
    from superglm import OrderedCategorical
    from superglm.editor.cv import capture_final_fit, run_final_fit

    levels = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    counts = [80, 10, 10, 10, 10, 40]
    band = np.repeat(np.arange(1, 7, dtype=np.int64), counts)
    rng = np.random.default_rng(1)
    power = rng.normal(0.0, 1.0, band.size)
    y = 1.0 + 0.1 * band + 0.2 * power + rng.normal(0.0, 0.05, band.size)
    weights, predictions = [], []
    for dtype in (np.int64, np.float64):
        X = pd.DataFrame({"band": band.astype(dtype), "power": power})
        if kind == "ordered":
            term = OrderedCategorical(order=levels, basis=Spline(kind="bs", n_knots=4))
        else:
            term = Categorical(base="first", levels=levels)
        features = {"band": term, "power": Numeric()}
        model = SuperGLM(family="gaussian", selection_penalty=0.0, features=features).fit(X, y)
        session = EditorSession.from_model(model, train_data=(X, y), validation_data=(X, y))
        session.select_levels("band", ["2.0", "3.0"])
        session.shift("band", 0.3)
        weights.append(session.terms["band"].weights)
        predictions.append(run_final_fit(capture_final_fit(session), _Context()).model.predict(X))

    np.testing.assert_array_equal(weights[0], counts)
    np.testing.assert_array_equal(weights[0], weights[1])
    # The two columns hold the same numbers, so the fits and the carry do the
    # same arithmetic in this thread: the same predictions.
    np.testing.assert_array_equal(predictions[0], predictions[1])


@functools.cache
def _whole_ages(extrapolation="clip"):
    """Whole ages 18 to 85 with a normal response: the rows 25 to 70 train, the rest validate."""
    from superglm.editor.cv import capture_final_fit, run_final_fit

    age = np.tile(np.arange(18.0, 86.0), 12)
    X = pd.DataFrame({"age": age})
    y = np.sin(age / 9.0) + np.random.default_rng(6).normal(0.0, 0.1, age.size)
    train = (age >= 25.0) & (age <= 70.0)
    curve = Spline(kind="cr", n_knots=6, extrapolation=extrapolation)
    model = SuperGLM(family="gaussian", selection_penalty=0.0, features={"age": curve})
    model.fit(X[train], y[train])
    splits = {"train_data": (X[train], y[train]), "validation_data": (X[~train], y[~train])}

    def final(session):
        return run_final_fit(capture_final_fit(session), _Context()).model

    return model, splits, final


def _apart(model, *ages):
    """The predictions at ``ages``, each less the one at age 60."""
    values = model.predict(pd.DataFrame({"age": [60.0, *ages]}))
    return values[1:] - values[0]


@pytest.mark.parametrize("counts", [(200, 249), (249, 200)])
def test_final_fit_keeps_a_second_edit_whose_chart_has_other_points(counts):
    """A user adding a second edit after reopening a saved curve on a different grid count (200 vs 249 points) would see the second edit attenuated in Final fit."""
    model, splits, final = _whole_ages()
    first = EditorSession.from_model(model, n_points=counts[0], **splits)
    first.select_x("age", 30.0, 35.0).shift("age", 0.2)
    second = EditorSession.from_model(first.to_model(), n_points=counts[1], **splits)
    second.select_x("age", 45.0, 48.0).shift("age", 0.3)
    ages = np.arange(25.0, 71.0)
    drawn = second.to_model()
    np.testing.assert_allclose(_apart(final(second), *ages), _apart(drawn, *ages), atol=1e-3)
    saved = EditorSession.from_model(pickle.loads(pickle.dumps(drawn)), **splits)
    np.testing.assert_allclose(_apart(final(saved), *ages), _apart(drawn, *ages), atol=1e-3)


@pytest.mark.parametrize("extrapolation", ["extend", "clip"])
def test_final_fit_keeps_an_edited_curve_past_the_training_ends_as_predict_does(extrapolation):
    """A user running Final fit across validation rows outside the training range (18 to 85 vs 25 to 70) would see an extending edited spline flattened at the training ends instead of continuing as ``predict()`` does."""
    model, splits, final = _whole_ages(extrapolation)
    session = EditorSession.from_model(model, **splits)
    session.select_x("age", 40.0, 50.0).shift("age", 0.2)
    ages = [18.0, 21.0, 25.0, 45.0, 70.0, 78.0, 85.0]
    np.testing.assert_allclose(
        _apart(final(session), *ages), _apart(session.to_model(), *ages), atol=1e-3
    )


# ── Stored folds and the supplied result's rows ──────────────────


def test_stored_folds_replays_indices_with_a_hook_between_folds(cv_frame, cv_fit):
    from superglm.editor.cv import StoredFolds

    X, y, w = cv_frame
    _model_unused, supplied = cv_fit
    folds = tuple(supplied.fold_indices)
    events = []

    def score(model, X_val, y_val, *, sample_weight=None, offset=None):
        events.append(("score", len(y_val)))
        return {"rows": float(len(y_val))}

    replayed = cross_validate(
        _model(),
        X.iloc[:84],
        y[:84],
        cv=StoredFolds(folds, before_fold=lambda index: events.append(("before", index))),
        sample_weight=w[:84],
        scoring=score,
    )

    expected = []
    for index, (_train, test) in enumerate(folds):
        expected += [("before", index), ("score", len(test))]
    assert events == expected
    for (train, test), (again_train, again_test) in zip(folds, replayed.fold_indices, strict=True):
        np.testing.assert_array_equal(again_train, train)
        np.testing.assert_array_equal(again_test, test)


def test_run_cv_refuses_a_result_whose_columns_could_not_be_fingerprinted():
    """Two unequal objects print "same"; the model fits them as two levels.

    A result made under the recipe but without a fingerprint could not
    fingerprint its columns, so its rows cannot be checked. It was replayed
    with the older results' row-count note, and a swap of two such rows
    moved Run CV's deviance with Run CV still enabled.
    """
    from superglm.editor.cv import UNFINGERPRINTED, run_cv_reason

    class Tag:
        def __init__(self, k):
            self.k = k

        def __str__(self):
            return "same"

        def __eq__(self, other):
            return isinstance(other, Tag) and other.k == self.k

        def __hash__(self):
            return hash(self.k)

        def __lt__(self, other):
            return self.k < other.k

    x = np.array([Tag(1), Tag(1), Tag(1), Tag(2)] * 30, dtype=object)
    y = np.tile([1.0, 1.0, 1.0, 3.0], 30)
    X = pd.DataFrame({"x": x})
    model = SuperGLM(family="gaussian", selection_penalty=0.0, features={"x": Categorical()})
    supplied = cross_validate(model, X, y, cv=KFold(2))
    swapped = X.copy()
    swapped.iloc[[0, 81], 0] = X["x"].iloc[[81, 0]].to_numpy()

    session = EditorSession.from_model(model.fit(X, y), cv=supplied, cv_data=(swapped, y))

    assert session.cv_check.rows is None
    assert run_cv_reason(session) == UNFINGERPRINTED


def test_cv_data_is_checked_against_the_folds(cv_frame, cv_fit):
    from superglm.editor.cv import (
        FINGERPRINT_MISMATCH,
        NO_CV,
        NO_FINGERPRINT,
        ROWS_MISMATCH,
        TRAIN_ROWS_MISMATCH,
    )

    X, y, w = cv_frame
    model, supplied = cv_fit
    rows = (X.iloc[:84], y[:84], w[:84])

    matched = EditorSession.from_model(model, terms=["region"], train_data=rows, cv=supplied)
    assert (matched.cv_check.reason, matched.cv_check.note) == (None, None)
    assert matched.cv_check.rows.n_obs == 84

    fewer = EditorSession.from_model(
        model, terms=["region"], cv=supplied, cv_data=(X.iloc[:83], y[:83], w[:83])
    )
    assert fewer.cv_check.rows is None
    assert fewer.cv_check.reason == ROWS_MISMATCH.format(rows=83, expected=84)

    wider = EditorSession.from_model(
        model, terms=["region"], train_data=(X.iloc[:102], y[:102], w[:102]), cv=supplied
    )
    assert wider.cv_check.reason == TRAIN_ROWS_MISMATCH.format(rows=102, expected=84)

    reordered = (X.iloc[:84][::-1], y[:84][::-1], w[:84][::-1])
    moved = EditorSession.from_model(model, terms=["region"], cv=supplied, cv_data=reordered)
    assert moved.cv_check.reason == FINGERPRINT_MISMATCH.format(data="CV data", rows=84)

    older = dataclasses.replace(
        supplied, n_rows=None, data_fingerprint=None, fingerprint_version=None
    )
    noted = EditorSession.from_model(model, terms=["region"], cv=older, cv_data=reordered)
    assert noted.cv_check.reason is None
    assert noted.cv_check.note == NO_FINGERPRINT
    # Without a fingerprint the row count is still checked, and refuses with no note.
    older_fewer = EditorSession.from_model(
        model, terms=["region"], cv=older, cv_data=(X.iloc[:83], y[:83], w[:83])
    )
    assert older_fewer.cv_check.rows is None
    assert (older_fewer.cv_check.reason, older_fewer.cv_check.note) == (
        ROWS_MISMATCH.format(rows=83, expected=84),
        None,
    )
    older_wider = EditorSession.from_model(
        model, terms=["region"], train_data=(X.iloc[:102], y[:102], w[:102]), cv=older
    )
    assert (older_wider.cv_check.reason, older_wider.cv_check.note) == (
        TRAIN_ROWS_MISMATCH.format(rows=102, expected=84),
        None,
    )

    assert EditorSession.from_model(model, terms=["region"]).cv_check.reason == NO_CV
    with pytest.raises(TypeError, match="not a splitter"):
        EditorSession.from_model(model, cv=KFold(3))


def test_a_fingerprint_mismatch_names_the_rows_and_what_can_differ(cv_frame, cv_fit):
    """The same values in another backend or dtype are other data; an extra column is not.

    The folds replay only on the rows they were drawn on, so a column the
    model reads in another backend or dtype is refused, in a sentence that
    says what can differ and what to pass. A column the model never reads is
    outside the fingerprint, so the same rows with one added are accepted.
    """
    import polars as pl

    X, y, w = cv_frame
    model, supplied = cv_fit
    train = X.iloc[:84]
    sentence = (
        f"The {{}} {84} rows are not the ones the folds were drawn on: their columns, dtypes, row "
        "order or values differ (a pandas frame and a polars one differ too). Pass the X, y, "
        "sample_weight and offset given to cross_validate as cv_data."
    )
    for frame in (pl.from_pandas(train), train.astype({"power": "float32"})):
        supplied_rows = (frame, y[:84], w[:84])
        session = EditorSession.from_model(
            model, terms=["region"], cv=supplied, cv_data=supplied_rows
        )
        assert session.cv_check.reason == sentence.format("CV data's")
        session = EditorSession.from_model(
            model, terms=["region"], cv=supplied, train_data=supplied_rows
        )
        assert session.cv_check.reason == sentence.format("train data's")
    extra = (train.assign(z=[[i] for i in range(84)]), y[:84], w[:84])
    session = EditorSession.from_model(model, terms=["region"], cv=supplied, cv_data=extra)
    assert session.cv_check.reason is None


def test_a_fingerprint_another_recipe_made_is_refused_as_such(cv_frame, cv_fit):
    """A result pickled before the fingerprint recipe was versioned cannot be compared.

    That is not a change in the data, and the reason says what it is.
    """
    from superglm.editor.cv import FINGERPRINT_OTHER_VERSION

    model, supplied = cv_fit
    older = dataclasses.replace(supplied, fingerprint_version=None)

    session = EditorSession.from_model(model, cv=older, **_splits(cv_frame))

    assert (session.cv_check.rows, session.cv_check.reason) == (None, FINGERPRINT_OTHER_VERSION)
    assert FINGERPRINT_OTHER_VERSION == (
        "This result's data fingerprint predates this version of superglm or comes from another "
        "one, so its rows cannot be checked; run cross_validate again with this version."
    )


def test_cv_data_with_rows_swapped_between_equal_responses_is_refused():
    # Rows 0 and 100 share their response and weight, so swapping them leaves
    # y and the weights byte for byte the same. Replaying the GroupKFold folds
    # on the swapped frame would put groups A and F on both sides of a fold.
    from sklearn.model_selection import GroupKFold

    from superglm.editor.cv import FINGERPRINT_MISMATCH

    n = 120
    X = pd.DataFrame({"group": np.repeat(list("ABCDEF"), 20), "x": np.linspace(-1.0, 1.0, n)})
    y = np.tile([0.0, 1.0], n // 2)

    def template():
        return SuperGLM(family="binomial", selection_penalty=0.0, features={"x": Numeric()})

    model = template().fit(X, y)
    supplied = cross_validate(template(), X, y, cv=GroupKFold(3), groups=X["group"].to_numpy())
    swapped = X.copy()
    swapped.iloc[[0, 100]] = X.iloc[[100, 0]].to_numpy()
    groups = swapped["group"].to_numpy()
    leaked = [set(groups[train]) & set(groups[test]) for train, test in supplied.fold_indices]
    assert {"A", "F"} <= set().union(*leaked)

    same = EditorSession.from_model(model, cv=supplied, cv_data=(X.copy(), y, np.ones(n)))
    assert (same.cv_check.reason, same.cv_check.note) == (None, None)
    moved = EditorSession.from_model(model, cv=supplied, cv_data=(swapped, y))
    mismatch = FINGERPRINT_MISMATCH.format(data="CV data", rows=n)
    assert moved.cv_check.reason == mismatch
    offset = EditorSession.from_model(model, cv=supplied, cv_data=(X, y, None, np.full(n, 0.5)))
    assert offset.cv_check.reason == mismatch


def test_edit_takes_split_data_and_a_cv_result(cv_frame, cv_fit):
    from superglm.editor import edit
    from superglm.editor.evaluation import evaluation_datasets

    model, supplied = cv_fit
    session = edit(model, ["region"], cv=supplied, **_splits(cv_frame))

    assert session.cv is supplied
    assert [dataset.name for dataset in evaluation_datasets(session)] == [
        "train",
        "validation",
        "test",
    ]
    assert session.cv_check.reason is None


# ── The tab from a supplied result ───────────────────────────────


def test_cv_report_shows_a_supplied_result_least_stable_first(cv_frame, cv_fit):
    from superglm.plotting.curve_similarity import _summarize_against_fold_mean

    X, _y, _w = cv_frame
    model, supplied = cv_fit
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    widget = session.widget()
    try:
        report = _post_json(f"{widget.url}/report", {"report": "cv"})
    finally:
        widget.close()

    assert report["report"] == "cv"
    assert report["header"] == {"supplied": True, "n_folds": 3, "splitter": "KFold", "n_rows": 84}
    assert [metric["name"] for metric in report["metrics"]] == ["deviance", "gini", "nll"]
    [result] = report["results"]
    assert (result["label"], result["origin"], result["stale"]) == (
        "As supplied",
        "supplied",
        False,
    )
    assert [fold["n_test"] for fold in result["folds"]] == [
        len(t) for _, t in supplied.fold_indices
    ]
    assert result["mean"]["deviance"] == supplied.mean_scores["deviance"]
    assert result["pooled"]["deviance"] == supplied.pooled_scores["deviance"]
    assert report["run_cv"] == {"available": True, "reason": None, "note": None}

    relativities = report["relativities"]
    assert relativities["origin"] == "supplied"
    # A linear term is one slope, so it has no curve to compare.
    assert {item["name"] for item in relativities["terms"]} == {"age", "region"}
    spreads = [item["fold_gap"] for item in relativities["terms"]]
    assert spreads == sorted(spreads, reverse=True)
    region = next(item for item in relativities["terms"] if item["name"] == "region")
    assert list(pd.unique(X["region"])) != ["A", "B", "C"]
    assert region["levels"] == ["A", "B", "C"]
    weights = np.asarray(region["weights"])
    curves = {fold["label"]: np.asarray(fold["values"]) for fold in region["folds"]}
    level = np.average(np.log(region["fit"]), weights=weights)
    centred = {}
    for label, values in curves.items():
        log_values = np.log(values)
        # Each fold sits at the fit's exposure-weighted mean log; the tab's alignment (a
        # 3-level weighted mean of logs no larger than 2|c|, gamma_6, and a subtraction), its
        # exp (2u, absolute in log), this log (2u|c|) and this mean (gamma_6): about
        # 21u|c| + 2u <= 23u max(1, |c|).
        tol = 64 * _U * max(1.0, np.max(np.abs(log_values)))
        assert abs(np.average(log_values, weights=weights) - level) <= tol
        centred[label] = np.exp(log_values - np.average(log_values, weights=weights))
    # The stability measure reads the shape alone, so it does not move with the level drawn.
    assert region["fold_gap"] == pytest.approx(
        _summarize_against_fold_mean(centred, weights)["rmse_to_mean"].mean(), rel=1e-12
    )


@pytest.mark.parametrize("unseen", ["error", "base"])
def test_cv_report_reads_integer_coded_fold_models_after_a_collapse(unseen):
    """A collapse gives the in-force term text labels; fold models fitted on integers still score.

    Under ``unseen="error"`` the text labels were refused and the term left
    the list; under ``"base"`` every fold read flat at 1.
    """
    from superglm.editor.cv import capture_cv_view, cv_tab_payload

    rng = np.random.default_rng(7)
    n = 240
    cls = rng.choice([10, 1, 2, 3], n, p=[0.4, 0.3, 0.2, 0.1])
    X = pd.DataFrame({"age": rng.uniform(18.0, 80.0, n), "cls": cls})
    eta = -0.5 + np.select([cls == 2, cls == 3], [0.3, -0.2], 0.0)
    y = rng.poisson(np.exp(eta)).astype(np.float64)

    def make():
        return SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"age": Spline(n_knots=6), "cls": Categorical(base=1, unseen=unseen)},
        )

    supplied = cross_validate(
        make(), X, y, cv=KFold(2, shuffle=True, random_state=0), return_estimators=True
    )
    session = EditorSession.from_model(make().fit(X, y), cv=supplied, train_data=(X, y))

    def cls_folds():
        view = capture_cv_view(session, run=None, final_fit=None)
        terms = cv_tab_payload(view, jobs={})["relativities"]["terms"]
        item = next((item for item in terms if item["name"] == "cls"), None)
        assert item is not None, [item["name"] for item in terms]
        return item["levels"], np.array([fold["values"] for fold in item["folds"]])

    levels, before = cls_folds()
    session.select_levels("cls", ["2", "3"])
    session.replace_with_collapsed_levels("cls", method="fit")
    assert session.terms["cls"].metadata["native_levels"] == ["1", "2", "3", "10"]
    after_levels, after = cls_folds()

    # The supplied folds are the same models, read on the same levels and
    # aligned with the same weights (row counts, exact in float64), so the
    # curves differ only by the one constant the collapse moves the fit's level by.
    assert after_levels == levels == ["1", "2", "3", "10"]
    assert np.ptp(after[:, 2]) > 0.0
    assert np.ptp(np.log(after) - np.log(before), axis=1).max() < 1e-12


@pytest.mark.parametrize("edited", [False, True])
def test_the_cv_tab_draws_each_term_as_the_editor_tab_does(cv_frame, cv_fit, edited):
    from tests._lss_editor_fixtures import assert_cv_tab_draws_the_editor_curves

    model, supplied = cv_fit
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    if edited:
        session.select_indices("age", [3, 4])
        session.shift("age", 0.2)
        session.select_indices("region", [1])
        session.shift("region", -0.3)
    widget = session.widget()
    try:
        items = widget._report("cv")["relativities"]["terms"]
    finally:
        widget.close()
    assert {item["name"] for item in items} == {"age", "region"}
    assert_cv_tab_draws_the_editor_curves(session, items)
    # A term's curve is anchored as the Editor tab anchors it, not re-centred on its mean:
    # its fit is the relativity of the term's own effect.
    age = next(item for item in items if item["name"] == "age")
    np.testing.assert_allclose(
        age["fit"], np.exp(session.terms["age"].original_log_effect), rtol=1e-12, atol=0.0
    )


def test_cv_report_says_how_to_get_what_is_missing(cv_frame, cv_fit):
    from superglm.editor.cv import NO_CV, NO_ESTIMATORS

    model, supplied = cv_fit
    bare = dataclasses.replace(supplied, estimators=None)
    with_bare = EditorSession.from_model(model, cv=bare, **_splits(cv_frame)).widget()
    without = EditorSession.from_model(model, **_splits(cv_frame)).widget()
    try:
        bare_report = with_bare._report("cv")
        empty_report = without._report("cv")
    finally:
        with_bare.close()
        without.close()

    assert bare_report["relativities"] == {
        "available": False,
        "origin": None,
        "stale": False,
        "note": NO_ESTIMATORS,
        "terms": [],
    }
    assert (empty_report["note"], empty_report["results"]) == (NO_CV, [])
    assert empty_report["run_cv"]["reason"] == NO_CV
    assert empty_report["final_fit"]["available"] is True


# ── A fold that never saw a level ────────────────────────────────


@pytest.fixture(scope="module")
def rare_level(cv_frame, cv_fit):
    """Rows with region D only in fold 0's test split, plus their CV result and full fit."""
    X, y, w = cv_frame
    _model_unused, supplied = cv_fit
    X_rows = X.iloc[:84].reset_index(drop=True).copy()
    y_rows, w_rows = y[:84], w[:84]
    first_test = supplied.fold_indices[0][1]
    X_rows.loc[first_test[y_rows[first_test] > 0][:3], "region"] = "D"
    with pytest.warns(UserWarning, match="pinned to"):
        on_rows = cross_validate(
            _model(),
            X_rows,
            y_rows,
            cv=KFold(3, shuffle=True, random_state=0),
            sample_weight=w_rows,
            scoring=("deviance", "gini", "nll"),
            return_estimators=True,
        )
    for (train, test), (again_train, again_test) in zip(
        supplied.fold_indices, on_rows.fold_indices, strict=True
    ):
        np.testing.assert_array_equal(again_train, train)
        np.testing.assert_array_equal(again_test, test)
    full_model = _model().fit(X_rows, y_rows, sample_weight=w_rows)
    return X_rows, y_rows, w_rows, on_rows, full_model


def _rare_level_folds(rare_level, how: str) -> list[SuperGLM]:
    """The fold models: fitted on their own rows ("unseen"), or by cross_validate ("pinned").

    cross_validate shares one level universe across folds, so there the first
    fold holds D pinned to its base; a hand-rolled fold loop never sees D.
    """
    X_rows, y_rows, w_rows, supplied, _full_model = rare_level
    if how == "unseen":
        return [
            _model().fit(X_rows.iloc[train], y_rows[train], sample_weight=w_rows[train])
            for train, _test in supplied.fold_indices
        ]
    return supplied.estimators


@pytest.mark.filterwarnings(_EXPECTED_PIN)
@pytest.mark.parametrize("how", ["unseen", "pinned"])
def test_cv_report_gives_a_fold_that_never_saw_a_level_a_gap_there(rare_level, how):
    """A level only one fold's test rows hold: that fold has no value there.

    The fold keeps its place in the term's chart with a gap (null) at the
    level, every curve is centred on the levels all folds share, and the
    ranking reads each fold on the levels it has.
    """
    from superglm.plotting.curve_similarity import _summarize_against_fold_mean

    X_rows, y_rows, w_rows, supplied, model = rare_level
    fold_models = _rare_level_folds(rare_level, how)
    first = fold_models[0]._specs["region"]
    if how == "unseen":
        assert "D" not in first._levels
    else:
        assert list(first._pinned_levels) == ["D"]
    assert all("D" not in fold._specs["region"]._pinned_levels for fold in fold_models[1:])
    result = dataclasses.replace(supplied, estimators=fold_models)
    session = EditorSession.from_model(model, cv=result, train_data=(X_rows, y_rows, w_rows))
    widget = session.widget()
    try:
        report = _post_json(f"{widget.url}/report", {"report": "cv"})
    finally:
        widget.close()

    region = next(item for item in report["relativities"]["terms"] if item["name"] == "region")
    assert region["levels"] == ["A", "B", "C", "D"]
    folds = {fold["label"]: fold["values"] for fold in region["folds"]}
    assert list(folds) == ["Fold 1", "Fold 2", "Fold 3"]
    assert folds["Fold 1"][3] is None
    assert all(value is not None for value in folds["Fold 1"][:3])
    assert all(value is not None for label in ("Fold 2", "Fold 3") for value in folds[label])
    weights = np.asarray(region["weights"])
    shared = slice(0, 3)
    level = np.average(np.log(region["fit"])[shared], weights=weights[shared])
    centred = {}
    for label, values in folds.items():
        log_values = np.log(np.asarray(values, dtype=np.float64))
        centre = np.average(log_values[shared], weights=weights[shared])
        # Each fold sits at the fit's mean log over the shared levels; as in the
        # supplied-result test: about 21u|c| + 2u <= 23u max(1, |c|).
        assert abs(centre - level) <= 64 * _U * max(1.0, np.max(np.abs(log_values[shared])))
        centred[label] = np.exp(log_values - centre)
    # The spread is the summary of the curves on the shape alone, so it does not move with the
    # level the curves are drawn at.
    assert np.isfinite(region["fold_gap"])
    assert region["fold_gap"] == pytest.approx(
        _summarize_against_fold_mean(centred, weights)["rmse_to_mean"].mean(), rel=1e-12
    )


@pytest.mark.filterwarnings(_EXPECTED_PIN)
def test_carried_level_edit_leaves_a_pinned_level_at_its_pin(rare_level):
    """Run CV's carry onto a fold that holds a level pinned: the rest of the edit lands."""
    from superglm.editor.carry import model_with_edited_curves

    X_rows, y_rows, w_rows, supplied, model = rare_level
    fold = _rare_level_folds(rare_level, "pinned")[0]
    train = supplied.fold_indices[0][0]
    session = EditorSession.from_model(model, train_data=(X_rows, y_rows, w_rows))
    session.select_levels("region", ["C", "D"])
    session.shift("region", 0.1)
    term = session.terms["region"]

    carried = model_with_edited_curves(
        fold,
        {"region": term.copy()},
        X_rows.iloc[train],
        y_rows[train],
        w_rows[train],
        n_points=session.n_points,
    )

    probe = pd.DataFrame({"age": [40.0] * 4, "power": [0.0] * 4, "region": ["A", "B", "C", "D"]})
    log_carried = np.log(carried.predict(probe))
    edited = term.edited_log_effect[[term.levels.index(level) for level in "ABC"]]
    # Two levels' carry, coefficient, predict's sum, exp and log, and two
    # differences: about 16u max(1, |log|), as in the reference-move test.
    tol = 64 * _U * max(1.0, np.max(np.abs(log_carried)))
    np.testing.assert_allclose(
        log_carried[:3] - log_carried[0], edited - edited[0], rtol=0.0, atol=tol
    )
    # D has no coefficient in this fold: it predicts as the base level, A.
    assert log_carried[3] == log_carried[0]


@pytest.mark.filterwarnings(_EXPECTED_PIN)
def test_carried_ordered_edit_leaves_a_pinned_special_at_its_pin():
    """The same for an ordered term's special level that one fold never saw.

    The special has no column in that fold, so its target is no row of the
    projection: an edit that also moves it carries exactly as one that does not.
    """
    from superglm import OrderedCategorical
    from superglm.editor.carry import model_with_edited_curves

    rng = np.random.default_rng(5)
    n = 300
    band = rng.choice(["1", "2", "3", "4", "5"], n).astype(object)
    y = rng.poisson(np.exp(-0.3 + 0.1 * band.astype(int))).astype(np.float64)
    band[[i for i in range(100) if y[i] > 0][:3]] = "MISSING"  # the first fold's test rows
    X = pd.DataFrame({"band": band})

    def model():
        feature = OrderedCategorical(
            order=["1", "2", "3", "4", "5"], specials=["MISSING"], basis=Spline(n_knots=2)
        )
        return SuperGLM(family="poisson", selection_penalty=0.0, features={"band": feature})

    fold = cross_validate(model(), X, y, cv=KFold(3), return_estimators=True).estimators[0]
    assert list(fold._specs["band"]._pinned_specials) == ["MISSING"]
    train = np.arange(100, n)
    probe = pd.DataFrame({"band": ["1", "2", "3", "4", "5", "MISSING"]})
    carried = []
    for levels in (["5"], ["5", "MISSING"]):
        session = EditorSession.from_model(model().fit(X, y), train_data=(X, y))
        session.select_levels("band", levels)
        session.shift("band", 0.1)
        edited = {"band": session.terms["band"].copy()}
        carried.append(model_with_edited_curves(fold, edited, X.iloc[train], y[train]))

    only_five, with_special = (np.log(model_.predict(probe)) for model_ in carried)
    assert np.all(np.isfinite(only_five))
    assert not np.array_equal(only_five, np.log(fold.predict(probe)))
    np.testing.assert_array_equal(with_special, only_five)


# ── Background jobs ──────────────────────────────────────────────


def _blocking_job(entered, release, published):
    """A job that stops after its first step until ``release`` is set."""

    def work(context):
        context.progress("fold", fold=1, n_folds=2)
        entered.set()
        assert release.wait(30)
        context.check()
        context.progress("fold", fold=2, n_folds=2)
        return "value"

    def publish(value):
        published.append(value)
        return {"published": value}

    return work, publish


def test_job_runner_cancel_between_steps_publishes_nothing():
    from superglm.editor.jobs import JobRunner

    runner = JobRunner(name="test")
    entered, release, published = threading.Event(), threading.Event(), []
    job_id = runner.start("cv", *_blocking_job(entered, release, published))
    assert entered.wait(30)

    requested = runner.cancel(job_id)
    release.set()
    finished = runner.status(job_id, wait=True)
    runner.close()

    assert requested == {"job_id": job_id, "status": "running", "cancel_requested": True}
    assert finished["status"] == "cancelled"
    assert finished["progress"] == [{"phase": "fold", "fold": 1, "n_folds": 2}]
    assert published == []


def test_job_runner_cancel_after_the_work_returns_publishes_nothing():
    """A cancel that lands after the work's last check of its own still stops the publish."""
    from superglm.editor.jobs import JobRunner

    runner = JobRunner(name="test")
    started, job, published = threading.Event(), [], []

    def work(context):
        context.check()
        assert started.wait(30)
        runner.cancel(job[0])
        return "value"

    job.append(runner.start("cv", work, lambda value: published.append(value) or {}))
    started.set()
    finished = runner.status(job[0], wait=True)
    runner.close()

    assert finished["status"] == "cancelled"
    assert published == []


def test_job_runner_runs_one_job_per_kind_and_keeps_the_last_of_each():
    from superglm.editor.errors import EditorKeyError, EditorValueError
    from superglm.editor.jobs import JobRunner

    runner = JobRunner(name="test")
    entered, release, published = threading.Event(), threading.Event(), []
    first = runner.start("cv", *_blocking_job(entered, release, published))
    assert entered.wait(30)
    with pytest.raises(EditorValueError, match="already running"):
        runner.start("cv", *_blocking_job(entered, release, published))
    other = runner.start("final_fit", lambda context: "other", lambda value: {"value": value})
    release.set()
    assert runner.status(first, wait=True)["result"] == {"published": "value"}
    assert runner.status(other, wait=True)["status"] == "done"

    second = runner.start("cv", *_blocking_job(entered, release, published))

    assert runner.status(second, wait=True)["status"] == "done"
    with pytest.raises(EditorKeyError):
        runner.status(first)
    assert runner.latest("cv")["job_id"] == second
    assert runner.latest("final_fit")["job_id"] == other
    assert published == ["value", "value"]
    runner.close()


def test_job_runner_reports_fixed_sentences_when_a_job_fails():
    from superglm.editor.errors import EditorValueError
    from superglm.editor.jobs import JobRunner

    def leak(context):
        raise RuntimeError("backend detail that must not reach the browser")

    def refuse(context):
        raise EditorValueError("A sentence written for the browser.")

    runner = JobRunner(name="test")
    leaked = runner.status(runner.start("cv", leak, lambda value: {}), wait=True)
    refused = runner.status(runner.start("final_fit", refuse, lambda value: {}), wait=True)
    runner.close()

    assert (leaked["status"], leaked["error"]) == ("failed", "internal editor error")
    assert (refused["status"], refused["error"]) == (
        "failed",
        "A sentence written for the browser.",
    )


def test_job_routes_run_a_job_off_the_widget_lock(cv_fit):
    model, _supplied = cv_fit
    widget = EditorSession.from_model(model, terms=["region"]).widget()
    entered, release, published = threading.Event(), threading.Event(), []
    widget._job_starters["probe"] = lambda: _blocking_job(entered, release, published)
    try:
        started = _post_json(f"{widget.url}/job_start", {"kind": "probe"})
        assert entered.wait(30)
        # The work is mid-run; a request that takes the widget lock still answers.
        assert _get_json(f"{widget.url}/state")["selected_term"] == "region"
        cancelled = _post_json(f"{widget.url}/job_cancel", {"job_id": started["job_id"]})
        release.set()
        finished = _post_json(
            f"{widget.url}/job_status", {"job_id": started["job_id"], "wait": True}
        )
        unknown = _post_error(f"{widget.url}/job_start", {"kind": "nonsense"})
    finally:
        release.set()
        widget.close()

    assert started["status"] == "running"
    assert cancelled["cancel_requested"] is True
    assert finished["status"] == "cancelled"
    assert published == []
    assert unknown == (400, {"error": "Unknown job kind."})


@pytest.mark.parametrize("kind", ["cv", "final_fit"])
def test_a_job_cancelled_or_failed_moves_the_count_a_reconnecting_page_compares(cv_fit, kind):
    """A Run CV or Final fit that ends with no result still moves ``results_generation``."""
    from superglm.editor.errors import EditorValueError

    def refused(context):
        raise EditorValueError("A sentence written for the browser.")

    model, _supplied = cv_fit
    widget = EditorSession.from_model(model, terms=["region"]).widget()
    entered, release, published = threading.Event(), threading.Event(), []
    try:
        opened = widget._state()["results_generation"]
        widget._job_starters[kind] = lambda: _blocking_job(entered, release, published)
        cancelled = widget._job_start(kind)["job_id"]
        assert entered.wait(30)
        widget._job_cancel(cancelled)
        release.set()
        assert widget._job_status(cancelled, wait=True)["status"] == "cancelled"
        after_cancel = widget._state()["results_generation"]
        widget._job_starters[kind] = lambda: (refused, lambda value: {})
        failed = widget._job_start(kind)["job_id"]
        assert widget._job_status(failed, wait=True)["status"] == "failed"
        after_failure = widget._state()["results_generation"]
    finally:
        release.set()
        widget.close()

    assert opened < after_cancel < after_failure
    assert published == []


# ── Run CV and Final fit ─────────────────────────────────────────


class _Context:
    """A job context that never cancels and records progress."""

    def __init__(self):
        self.entries = []

    def check(self):
        return None

    def progress(self, phase, **details):
        self.entries.append({"phase": phase, **details})


@pytest.fixture
def fit_rows(monkeypatch):
    """The row count of every SuperGLM.fit call, in order."""
    rows = []
    fit = SuperGLM.fit

    def counted(self, X, y, *args, **kwargs):
        rows.append(len(y))
        return fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(SuperGLM, "fit", counted)
    return rows


def test_run_cv_reproduces_the_supplied_scores_when_nothing_is_edited(cv_frame, cv_fit, fit_rows):
    from superglm.editor.cv import capture_cv_run, run_cv

    model, supplied = cv_fit
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    context = _Context()

    run = run_cv(capture_cv_run(session), context)

    assert fit_rows == [len(train) for train, _test in supplied.fold_indices]
    assert [entry["fold"] for entry in context.entries if entry["phase"] == "fold"] == [1, 2, 3]
    # The same folds, structure and scorers in this thread: the same numbers.
    for name in ("deviance", "gini", "nll"):
        np.testing.assert_array_equal(run.result.fold_scores[name], supplied.fold_scores[name])
    assert run.result.pooled_scores == supplied.pooled_scores
    assert run.result.splitter == "KFold"


def test_run_cv_job_puts_the_hand_edits_back_on_every_fold(cv_frame, cv_fit, fit_rows):
    model, supplied = cv_fit
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    session.select_levels("region", ["C"])
    session.shift("region", 0.1)
    widget = session.widget()
    try:
        started = _post_json(f"{widget.url}/job_start", {"kind": "cv"})
        finished = _post_json(
            f"{widget.url}/job_status", {"job_id": started["job_id"], "wait": True}
        )
        report = _post_json(f"{widget.url}/report", {"report": "cv"})
    finally:
        widget.close()

    assert finished["status"] == "done"
    assert [entry["fold"] for entry in finished["progress"] if entry["phase"] == "fold"] == [
        1,
        2,
        3,
    ]
    assert len(fit_rows) == 3
    supplied_result, current = report["results"]
    assert (current["label"], current["origin"], current["stale"]) == (
        "Current model",
        "run",
        False,
    )
    for edited_fold, supplied_fold in zip(current["folds"], supplied_result["folds"], strict=True):
        assert edited_fold["scores"]["deviance"] != supplied_fold["scores"]["deviance"]
    assert report["relativities"]["origin"] == "run"
    region = next(item for item in report["relativities"]["terms"] if item["name"] == "region")
    # Every fold carries the edited curve, so the folds agree on region up to
    # the carry's shift and difference from the base (u|log| each) and each
    # curve's 3-level centring (gamma_6 + u) and exp (2u): about 17u max(1, |log|)
    # + 4u relative.
    for fold in region["folds"]:
        np.testing.assert_allclose(fold["values"], region["edited"], rtol=64 * _U)
    # Its spread measures nothing, so region reads as held, after the measured terms.
    assert (region["held"], region["fold_gap"], region["min_correlation"]) == (True, None, None)
    age, held = report["relativities"]["terms"]
    assert (age["name"], age["held"], held["name"]) == ("age", False, "region")
    assert age["fold_gap"] > 0.0


def test_run_cv_replays_a_walk_forward_by_updates_and_refuses_what_update_does():
    """NEON: a result of ``fit_mode="update"``: same folds, same updates, same scores; with a hand
    edit put back; and a model ``update()`` does not take is refused with its reason."""
    from superglm.editor.cv import capture_cv_run, run_cv, run_cv_reason

    rng = np.random.default_rng(7)
    day = rng.permutation(np.repeat(np.arange(40), 12))
    X = pd.DataFrame({"day": day, "a": rng.random(480), "f": rng.choice(list("uvw"), 480)})
    y = np.abs(np.sin(5 * X["a"]) + (X["f"] == "v") + 0.4 * rng.normal(size=480)).to_numpy()

    def model(family="gaussian"):
        terms = [s("a", k=6), cat("f", base="u")]
        return SuperGLM(family=family, terms=terms, cluster="day", horizon=3)

    folds = {"cv": WalkForward(test=6, train=20), "fit_mode": "update", "return_estimators": True}
    supplied = cross_validate(model(), X, y, **folds)
    fitted = model().fit_reml(X, y)
    session = EditorSession.from_model(fitted, cv=supplied, train_data=(X, y))
    run = run_cv(capture_cv_run(session), _Context())
    assert run.result.fit_mode == "update" and run.result.splitter == "WalkForward"
    assert [*run.result.fold_scores["updated"]] == [False, True, True]
    np.testing.assert_array_equal(
        run.result.fold_scores["deviance"], supplied.fold_scores["deviance"]
    )
    assert len(run.fold_fits) == 3

    session.select_levels("f", ["w"])
    session.shift("f", 0.5)
    edited = run_cv(capture_cv_run(session), _Context())
    assert np.all(edited.result.fold_scores["deviance"] > supplied.fold_scores["deviance"])
    other = EditorSession.from_model(
        model("poisson").fit_reml(X, y), cv=supplied, train_data=(X, y)
    )
    assert "family='gaussian'" in run_cv_reason(other)


def test_run_cv_replays_a_walk_over_the_dates_given_as_groups():
    """NEON: The model names no ``cluster=``, so the result has to keep the dates of its rows."""
    from superglm.editor.cv import capture_cv_run, run_cv

    rng = np.random.default_rng(8)
    day = rng.permutation(np.repeat(np.arange(30), 10))
    X = pd.DataFrame({"a": rng.random(300), "f": rng.choice(list("uvw"), 300)})
    y = np.abs(np.sin(5 * X["a"]) + 0.4 * rng.normal(size=300)).to_numpy()
    model = SuperGLM(family="gaussian", terms=[s("a", k=6), cat("f", base="u")])
    walk = {"cv": WalkForward(test=5, train=15, expanding=True), "fit_mode": "update"}
    supplied = cross_validate(model, X, y, groups=day, return_estimators=True, **walk)
    session = EditorSession.from_model(model.fit_reml(X, y), cv=supplied, train_data=(X, y))
    found = run_cv(capture_cv_run(session), _Context()).result.fold_scores
    assert [*found["updated"]] == [False, True, True]
    np.testing.assert_array_equal(found["deviance"], supplied.fold_scores["deviance"])


def test_a_reopened_model_keeps_the_edits_it_was_saved_with(cv_frame, cv_fit):
    """Reopening a saved edited model drops its saved hand edits in Run CV, further edits or Refit."""
    from superglm.editor.cv import capture_cv_run, run_cv

    model, _ = cv_fit
    X_all, y_all, w_all = cv_frame
    supplied = cross_validate(
        _model(),
        X_all.iloc[:84],
        y_all[:84],
        cv=KFold(2, shuffle=True, random_state=0),
        sample_weight=w_all[:84],
        scoring=("deviance",),
    )

    def opened(m):
        return EditorSession.from_model(m, cv=supplied, **_splits(cv_frame))

    def edit(session, level, by):
        session.select_levels("region", [level])
        session.shift("region", by)

    def deviance(session):
        return run_cv(capture_cv_run(session), _Context()).result.mean_scores["deviance"]

    session = opened(model)
    edit(session, "C", 0.4)
    reopened = opened(pickle.loads(pickle.dumps(session.to_model())))
    session_dev = deviance(session)
    assert deviance(reopened) == pytest.approx(session_dev, rel=1e-9)
    assert session_dev != pytest.approx(supplied.mean_scores["deviance"], rel=1e-3)

    for each in (session, reopened):
        edit(each, "B", 0.3)
    assert deviance(reopened) == pytest.approx(deviance(session), rel=1e-9)

    for each in (session, reopened):
        each.stage_structural("knots", "age", {"count": 3, "strategy": "uniform"})
        each.refit_pending(method="fit")
    X = cv_frame[0]
    np.testing.assert_allclose(
        reopened.to_model().predict(X), session.to_model().predict(X), rtol=1e-9
    )


def test_the_tab_says_when_a_saved_model_lost_the_curves_of_its_edits(cv_frame, cv_fit):
    """Reopening a model saved without stored edited curves leaves Run CV silent about omitted edits."""
    from superglm.editor.cv import EDITS_NOT_KEPT, capture_cv_view, cv_tab_payload

    model, supplied = cv_fit
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    session.select_levels("region", ["C"])
    session.shift("region", 0.4)
    saved = pickle.loads(pickle.dumps(session.to_model()))
    del saved._editor_edits["curves"]
    reopened = EditorSession.from_model(saved, cv=supplied, **_splits(cv_frame))
    report = cv_tab_payload(capture_cv_view(reopened, run=None, final_fit=None), jobs={})
    assert report["run_cv"]["available"]
    assert report["run_cv"]["note"] == EDITS_NOT_KEPT.format(names="'region'")


def test_least_stable_first_puts_a_term_without_a_spread_after_the_measured_ones():
    """Wavy varies across folds, stable does not, and block's folds share no level.

    Block's spread is NaN since 484c18df, and as a sort key NaN compares
    false both ways, so it split the measured terms: stable, block, wavy,
    the least stable last.
    """
    from superglm.editor.cv import _least_stable_first

    items = [
        {"name": "stable", "role": None, "held": False, "fold_gap": 0.0},
        {"name": "block", "role": None, "held": False, "fold_gap": float("nan")},
        {"name": "wavy", "role": None, "held": False, "fold_gap": 0.31604010556933493},
        {"name": "dropped", "role": None, "held": True, "fold_gap": float("nan")},
    ]

    ordered = [item["name"] for item in sorted(items, key=_least_stable_first)]

    assert ordered == ["wavy", "stable", "block", "dropped"]


def test_least_stable_first_keeps_spread_groups_contiguous():
    """Multiple spread groups (such as Dispersion and Power) never interleave."""
    from superglm.editor.cv import _least_stable_first

    items = [
        {
            "name": "dispersion:age",
            "group": "Dispersion",
            "role": "spread",
            "held": False,
            "fold_gap": 0.4,
        },
        {"name": "power:age", "group": "Power", "role": "spread", "held": False, "fold_gap": 0.3},
        {
            "name": "dispersion:region",
            "group": "Dispersion",
            "role": "spread",
            "held": False,
            "fold_gap": 0.1,
        },
        {
            "name": "power:region",
            "group": "Power",
            "role": "spread",
            "held": False,
            "fold_gap": 0.05,
        },
        {"name": "mean:age", "group": "Mean", "role": "average", "held": False, "fold_gap": 0.01},
    ]

    ordered = [item["name"] for item in sorted(items, key=_least_stable_first)]

    assert ordered == [
        "mean:age",
        "dispersion:age",
        "dispersion:region",
        "power:age",
        "power:region",
    ]


def test_min_r_is_unavailable_when_a_fold_curve_is_flat(cv_fit):
    """A fold the selection penalty dropped a term on reads it flat, with no correlation.

    The term's min r skipped that fold, so it showed the shaped folds'
    agreement with the mean (1.00) while one fold had dropped the term.
    """
    from superglm.editor.cv import fold_term_items

    model, _supplied = cv_fit
    term = EditorSession.from_model(model).terms["age"]
    shape = term.original_log_effect
    fold_curves = {0: {"age": np.zeros_like(shape)}, 1: {"age": shape}, 2: {"age": 1.1 * shape}}

    [age] = fold_term_items({"age": term}, fold_curves)

    assert age["fold_gap"] > 0.0
    assert np.isnan(age["min_correlation"])


def test_run_cv_puts_the_hand_edits_back_on_each_fold_with_that_folds_training_rows(
    cv_frame, cv_fit
):
    """Each fold's edits are carried with the rows that fold was fitted on.

    The oracle replays every fold by hand: the same clone and fit as
    ``cross_validate``, the edited curves carried with that fold's training
    rows, then the built-in scores on its test rows. The same operations in
    the same thread give the same numbers.
    """
    from superglm.editor.carry import model_with_edited_curves
    from superglm.editor.cv import capture_cv_run, run_cv
    from superglm.model_selection import _BUILTIN_SCORERS, _clone_model

    model, supplied = cv_fit
    session = EditorSession.from_model(model, cv=supplied, n_points=200, **_splits(cv_frame))
    session.select_indices("age", list(range(120, 200)))
    session.shift("age", 0.3)
    session.select_levels("region", ["C"])
    session.shift("region", 0.1)
    plan = capture_cv_run(session)

    run = run_cv(plan, _Context())

    frame = plan.rows.X
    y = np.asarray(plan.rows.y, dtype=np.float64)
    w = np.asarray(plan.rows.sample_weight, dtype=np.float64)
    for index, (train, test) in enumerate(plan.folds):
        fold = _clone_model(plan.model)
        getattr(fold, plan.fit_mode)(frame.iloc[train], y[train], sample_weight=w[train])
        fold = model_with_edited_curves(
            fold,
            plan.edited,
            frame.iloc[train],
            y[train],
            w[train],
            None,
            n_points=plan.n_points,
        )
        for name in ("deviance", "gini", "nll"):
            expected = _BUILTIN_SCORERS[name](
                fold, frame.iloc[test], y[test], sample_weight=w[test], offset=None
            )
            assert run.result.fold_scores[name][index] == expected, (index, name)


def test_run_cv_is_refused_with_its_reason(cv_frame, cv_fit):
    from superglm.editor.cv import ROWS_MISMATCH

    X, y, w = cv_frame
    model, supplied = cv_fit
    waiting = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    waiting.stage_structural("collapse", "region", {"levels": ["B", "C"], "group_label": None})
    mismatched = EditorSession.from_model(model, cv=supplied, cv_data=(X.iloc[:83], y[:83], w[:83]))
    seen = {}
    for name, session in {"waiting": waiting, "mismatched": mismatched}.items():
        widget = session.widget()
        try:
            report = widget._report("cv")
            seen[name] = (report, _post_error(f"{widget.url}/job_start", {"kind": "cv"}))
        finally:
            widget.close()

    report, refused = seen["waiting"]
    assert report["run_cv"] == {
        "available": False,
        "reason": "Refit first: 1 change is waiting.",
        "note": None,
    }
    assert refused == (400, {"error": "Refit first: 1 change is waiting."})
    assert report["final_fit"]["note"] == "Final fit: 1 waiting change is not included."
    report, refused = seen["mismatched"]
    assert report["run_cv"]["reason"] == ROWS_MISMATCH.format(rows=83, expected=84)
    assert refused == (400, {"error": report["run_cv"]["reason"]})


def test_run_cv_cancelled_mid_run_publishes_nothing(cv_frame, cv_fit, fit_rows, monkeypatch):
    from superglm.editor.jobs import JobContext

    model, supplied = cv_fit
    widget = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame)).widget()
    progress = JobContext.progress

    def cancel_before_the_second_fold(self, phase, **details):
        progress(self, phase, **details)
        if details.get("fold") == 2:
            widget._job_cancel(self.job_id)

    monkeypatch.setattr(JobContext, "progress", cancel_before_the_second_fold)
    try:
        started = _post_json(f"{widget.url}/job_start", {"kind": "cv"})
        finished = _post_json(
            f"{widget.url}/job_status", {"job_id": started["job_id"], "wait": True}
        )
        report = widget._report("cv")
    finally:
        widget.close()

    assert finished["status"] == "cancelled"
    starts = [entry["fold"] for entry in finished["progress"] if entry["phase"] == "fold"]
    assert starts == [1, 2]
    assert len(fit_rows) == 1
    assert [result["origin"] for result in report["results"]] == ["supplied"]
    assert report["relativities"]["origin"] == "supplied"
    assert report["jobs"]["cv"]["status"] == "cancelled"


@pytest.mark.parametrize("how", ["carry", "fit"])
def test_run_cv_stops_at_a_fold_that_fails_and_publishes_nothing(how, monkeypatch):
    """A fold that cannot be fitted or scored stops Run CV with its reason.

    ``carry``: the CV rows reach past the editor's train rows, and the edited
    term refuses them (``extrapolation="error"``) when the hand edits are put
    back on the first fold. ``fit``: the second fold's fit fails. Either way
    the folds that did score are not averaged as if they were all.
    """
    from superglm import Piecewise

    rng = np.random.default_rng(1)
    n = 150
    age = rng.uniform(18.0, 80.0, n)
    X = pd.DataFrame({"age": age, "power": rng.normal(0.0, 1.0, n)})
    y = rng.poisson(np.exp(-0.5 + 0.01 * (age - 50.0))).astype(np.float64)
    supplied = cross_validate(
        _model_without_region(), X, y, cv=KFold(3, shuffle=True, random_state=0)
    )
    if how == "carry":
        inner = (age > 25.0) & (age < 70.0)
        piecewise = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={
                "age": Piecewise(breaks=[30.0, 50.0], extrapolation="error"),
                "power": Numeric(),
            },
        ).fit(X[inner], y[inner])
        session = EditorSession.from_model(
            piecewise, cv=supplied, cv_data=(X, y), train_data=(X[inner], y[inner])
        )
        session.select_indices("age", [1])
        session.shift("age", 0.1)
        fold, reason = 1, "Term 'age' received values outside the rated range"
    else:
        session = EditorSession.from_model(
            _model_without_region().fit(X, y), cv=supplied, cv_data=(X, y)
        )
        fit = SuperGLM.fit
        calls = []

        def second_fit_fails(self, *args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("boom")
            return fit(self, *args, **kwargs)

        monkeypatch.setattr(SuperGLM, "fit", second_fit_fails)
        fold, reason = 2, "That fold could not be fitted or scored."
    widget = session.widget()
    try:
        started = _post_json(f"{widget.url}/job_start", {"kind": "cv"})
        finished = _post_json(
            f"{widget.url}/job_status", {"job_id": started["job_id"], "wait": True}
        )
        report = widget._report("cv")
    finally:
        widget.close()

    assert finished["status"] == "failed"
    assert finished["error"].startswith(
        f"Run CV stopped at fold {fold} and kept no result. {reason}"
    )
    assert widget._cv_run is None
    assert [result["origin"] for result in report["results"]] == ["supplied"]


def _model_without_region() -> SuperGLM:
    return SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"age": Spline(n_knots=6), "power": Numeric()},
    )


def test_run_cv_result_is_dropped_when_the_model_changes_mid_run(cv_frame, cv_fit, monkeypatch):
    from superglm.editor.cv import SUPERSEDED
    from superglm.editor.jobs import JobContext

    model, supplied = cv_fit
    widget = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame)).widget()
    progress = JobContext.progress

    def edit_during_the_first_fold(self, phase, **details):
        progress(self, phase, **details)
        if details.get("fold") == 1:
            widget._drag("region", [1], delta=0.1)

    monkeypatch.setattr(JobContext, "progress", edit_during_the_first_fold)
    try:
        started = _post_json(f"{widget.url}/job_start", {"kind": "cv"})
        finished = _post_json(
            f"{widget.url}/job_status", {"job_id": started["job_id"], "wait": True}
        )
        report = widget._report("cv")
    finally:
        widget.close()

    assert (finished["status"], finished["error"]) == ("failed", SUPERSEDED)
    assert [result["origin"] for result in report["results"]] == ["supplied"]


@pytest.mark.parametrize(("kind", "phase"), [("cv", "fold"), ("final_fit", "fitting")])
def test_a_job_finishing_after_an_edit_and_its_undo_is_kept(
    cv_frame, cv_fit, monkeypatch, kind, phase
):
    """A job is kept when the model it ran on is in force again, whatever the revision says.

    An edit and its undo while Run CV or Final fit runs put back the very model the job read,
    so the result describes the model in force and is published as current.
    """
    from superglm.editor.jobs import JobContext

    model, supplied = cv_fit
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    widget = session.widget()
    progress = JobContext.progress
    revisions = []

    def edit_and_undo_mid_run(self, step, **details):
        progress(self, step, **details)
        if step == phase and details.get("fold", 1) == 1 and not revisions:
            widget._drag("region", [1], delta=0.1)
            widget._operate("undo", "region")
            revisions.append(session.model_revision)

    monkeypatch.setattr(JobContext, "progress", edit_and_undo_mid_run)
    try:
        started = _post_json(f"{widget.url}/job_start", {"kind": kind})
        finished = _post_json(
            f"{widget.url}/job_status", {"job_id": started["job_id"], "wait": True}
        )
        report = widget._report("cv")
    finally:
        widget.close()

    assert revisions == [2]
    assert (finished["status"], finished["error"]) == ("done", None)
    if kind == "cv":
        run = [result for result in report["results"] if result["origin"] == "run"]
        assert [result["stale"] for result in run] == [False]
    else:
        assert (report["final_fit"]["done"], report["final_fit"]["stale"]) == (True, False)


def test_a_fit_freed_inside_the_serial_registry_is_forgotten_without_a_hang(monkeypatch):
    """A fit's serial is forgotten wherever the fit dies, the registry's own locked block too.

    A fit held only by a garbage cycle dies at the next collection, and an allocation inside the
    locked block can start one; the fit's callback then runs on the thread holding the lock.
    """
    import gc
    import itertools

    from superglm.editor import cv as cv_module

    class Fit:
        pass

    serials = itertools.count(1)

    class CollectingCount:
        def __next__(self):
            n = next(serials)
            # Skip call 1 so cyclic stays in gen 0 and a gen-0 collection frees it.
            if n > 1:
                gc.collect(0)
            return n

    monkeypatch.setattr(cv_module, "_FIT_SERIALS", {})
    monkeypatch.setattr(cv_module, "_FIT_SERIAL_LOCK", type(cv_module._FIT_SERIAL_LOCK)())
    monkeypatch.setattr(cv_module, "_NEXT_FIT_SERIAL", CollectingCount())
    live, given = Fit(), []
    worker = threading.Thread(target=lambda: given.append(cv_module._fit_serial(live)), daemon=True)
    automatic = gc.isenabled()
    gc.disable()
    try:
        cyclic = Fit()
        cyclic.self = cyclic
        assert cv_module._fit_serial(cyclic) == 1
        del cyclic
        worker.start()
        worker.join(timeout=10)
    finally:
        if automatic:
            gc.enable()

    assert not worker.is_alive(), "the registry waited on its own lock"
    assert given == [2]
    assert list(cv_module._FIT_SERIALS) == [id(live)]


def test_the_final_fit_report_counts_the_changes_waiting_now(cv_frame, cv_fit):
    """One change waits when Final fit runs; it is undone, then another is staged.

    Staging and undoing a waiting change leave the model revision as it is,
    so the report is not stale, and its waiting count was the one captured
    when the job started: it warned about the undone change and missed the
    new one.
    """
    model, supplied = cv_fit
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    session.stage_structural("collapse", "region", {"levels": ["B", "C"], "group_label": None})
    widget = session.widget()
    try:
        started = _post_json(f"{widget.url}/job_start", {"kind": "final_fit"})
        _post_json(f"{widget.url}/job_status", {"job_id": started["job_id"], "wait": True})
        at_fit = widget._report("final")["final_fit"]
        session.undo()
        after_undo = widget._report("final")["final_fit"]
        session.stage_structural("collapse", "region", {"levels": ["A", "B"], "group_label": None})
        session.stage_structural("set_reference", "region", {"level": "C"})
        after_staging = widget._report("final")["final_fit"]
    finally:
        widget.close()

    assert [at_fit["pending"], after_undo["pending"], after_staging["pending"]] == [1, 0, 2]
    assert not (at_fit["stale"] or after_undo["stale"] or after_staging["stale"])


def test_results_describe_the_model_again_once_an_edit_is_undone(cv_frame, cv_fit):
    """A result describes the model it was made on, whatever the revision says.

    Run CV and Final fit on an edited model, edit again, then undo: the undo puts back the very
    model both results were made on, so neither is out of date and the Final fit exports.
    """
    model, supplied = cv_fit
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    session.select_levels("region", ["C"])
    session.shift("region", 0.1)
    widget = session.widget()
    try:
        for kind in ("cv", "final_fit"):
            started = _post_json(f"{widget.url}/job_start", {"kind": kind})
            _post_json(f"{widget.url}/job_status", {"job_id": started["job_id"], "wait": True})
        widget._drag("region", [0], delta=0.05)
        edited = widget._report("cv")
        session.undo()
        undone = widget._report("cv")
        state = _get_json(f"{widget.url}/state")
        exported = widget._export_bytes("final")
    finally:
        widget.close()

    def current(report):
        return [result["stale"] for result in report["results"] if result["origin"] == "run"]

    assert (current(edited), edited["final_fit"]["stale"]) == ([True], True)
    assert (current(undone), undone["final_fit"]["stale"]) == ([False], False)
    assert undone["relativities"]["stale"] is False
    assert state["final_fit"] == {"available": True, "stale": False}
    assert exported.filename == "superglm_final_model.joblib"


def test_putting_an_edited_terms_levels_in_another_order_changes_no_result(cv_frame, cv_fit):
    """Display order is not part of the model: a reorder leaves Run CV and Final fit current."""
    model, supplied = cv_fit
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    session.select_levels("region", ["C"])
    session.shift("region", 0.1)
    widget = session.widget()
    try:
        for kind in ("cv", "final_fit"):
            started = _post_json(f"{widget.url}/job_start", {"kind": kind})
            _post_json(f"{widget.url}/job_status", {"job_id": started["job_id"], "wait": True})
        before = list(session.terms["region"].levels)
        session.select_levels("region", [before[-1]])
        session.reorder_levels("region", target_index=0)
        assert session.terms["region"].levels != before
        report = widget._report("cv")
        exported = widget._export_bytes("final")
    finally:
        widget.close()

    assert [r["stale"] for r in report["results"] if r["origin"] == "run"] == [False]
    assert report["final_fit"]["stale"] is False
    assert exported.filename == "superglm_final_model.joblib"


def test_final_fit_refits_train_and_validation_and_export_offers_it(cv_frame, cv_fit, fit_rows):
    from superglm.editor.cv import FINAL_NOT_RUN, FINAL_STALE
    from superglm.editor.errors import EditorValueError
    from superglm.editor.persistence import joblib_load_bytes

    model, supplied = cv_fit
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    session.select_levels("region", ["C"])
    session.shift("region", 0.1)
    edited = session.terms["region"].edited_log_effect.copy()
    widget = session.widget()
    try:
        with pytest.raises(EditorValueError) as before:
            widget._export_bytes("final")
        started = _post_json(f"{widget.url}/job_start", {"kind": "final_fit"})
        finished = _post_json(
            f"{widget.url}/job_status", {"job_id": started["job_id"], "wait": True}
        )
        state = _get_json(f"{widget.url}/state")
        section = widget._report("final")["final_fit"]
        exported = widget._export_bytes("final")
        history = session.editor_history_records()
        kept = widget._final_fit.model
        widget._drag("region", [0], delta=0.05)
        with pytest.raises(EditorValueError) as stale:
            widget._export_bytes("final")
    finally:
        widget.close()

    assert before.value.public_message == FINAL_NOT_RUN
    assert finished["status"] == "done"
    # Train and validation rows, one fit; the test split stays held out (D6).
    assert finished["result"]["n_rows"] == 102
    assert fit_rows == [102]
    assert state["final_fit"] == {"available": True, "stale": False}
    assert (section["n_rows"], section["splits"], section["carried"]) == (
        102,
        ["train", "validation"],
        ["region"],
    )
    assert exported.filename == "superglm_final_model.joblib"
    final_model = joblib_load_bytes(exported.data)
    # Like the edited model's export, it carries the editor's history; the
    # Final fit model the widget keeps is left without it.
    assert final_model._editor_history == history
    assert not hasattr(kept, "_editor_history")
    probe = pd.DataFrame({"age": [40.0] * 3, "power": [0.0] * 3, "region": ["A", "B", "C"]})
    log_mu = np.log(final_model.predict(probe))
    # The hand edit is put back as set: the final model's region relativities are the edited ones,
    # up to the carry and predict on two levels: about 16u max(1, |log|), as in the carry tests.
    np.testing.assert_allclose(
        log_mu - log_mu[0],
        edited - edited[0],
        rtol=0.0,
        atol=64 * _U * max(1.0, np.max(np.abs(log_mu))),
    )
    assert stale.value.public_message == FINAL_STALE


@pytest.mark.parametrize(
    ("column", "lacking"),
    [
        ("offset", "validation"),
        ("offset", "train"),
        ("sample_weight", "validation"),
        ("sample_weight", "train"),
    ],
)
def test_final_fit_refuses_an_offset_or_weights_only_one_split_carries(cv_frame, column, lacking):
    """Stacking the splits must not fill in an offset or weights one split lacks.

    A Poisson book fitted on log exposure, with the validation rows passed
    without it, would otherwise be fitted on exposure 1 there.
    """
    from superglm.editor.cv import FINAL_SPLIT_MISSING, capture_cv_view, capture_final_fit
    from superglm.editor.errors import EditorValueError

    X, y, w = cv_frame
    values = np.log(w) if column == "offset" else w
    given = {
        split: None if split == lacking else values[rows]
        for split, rows in (("train", slice(0, 84)), ("validation", slice(84, 102)))
    }
    model = _model().fit(X.iloc[:84], y[:84], **{column: given["train"]})

    def split(name, rows):
        extra = {"sample_weight": None, "offset": None, column: given[name]}
        return (X.iloc[rows], y[rows], extra["sample_weight"], extra["offset"])

    session = EditorSession.from_model(
        model,
        train_data=split("train", slice(0, 84)),
        validation_data=split("validation", slice(84, 102)),
    )
    have = "train" if lacking == "validation" else "validation"
    expected = FINAL_SPLIT_MISSING.format(
        column="offsets" if column == "offset" else "sample weights", have=have, lack=lacking
    )

    assert capture_cv_view(session, run=None, final_fit=None).final_reason == expected
    with pytest.raises(EditorValueError) as refused:
        capture_final_fit(session)
    assert refused.value.public_message == expected


def test_final_fit_stacks_a_split_without_weights_beside_unit_weights(cv_frame):
    """A model that kept unweighted fit data holds weights of 1: the validation rows match them.

    Guards the refusal above against refusing what the fill gets exactly right.
    """
    from superglm.editor.cv import _union_rows, capture_cv_view, capture_final_fit

    X, y, _w = cv_frame
    model = _model().fit(X.iloc[:84], y[:84])
    session = EditorSession.from_model(model, validation_data=(X.iloc[84:102], y[84:102]))

    assert capture_cv_view(session, run=None, final_fit=None).final_reason is None
    plan = capture_final_fit(session)
    _X, stacked_y, weights, offset = _union_rows(plan.datasets, plan.template)
    assert stacked_y.size == 102 and offset is None
    np.testing.assert_array_equal(weights, np.ones(102))


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_final_fit_stacks_splits_that_order_or_type_their_columns_otherwise(cv_frame, backend):
    """The validation rows order their columns otherwise, add one, and hold power as float32.

    The model does not read the added column; it reads features by name and
    power as float64. So each split is
    valid on its own, but pl.concat(how="vertical_relaxed") needs one
    schema, and the Polars Final fit failed as an internal editor error.
    """
    import polars as pl

    from superglm.editor.cv import capture_final_fit, run_final_fit

    X, y, w = cv_frame
    # Quarter steps, so float32 holds every power exactly.
    X = X.assign(power=np.round(4.0 * X["power"]) / 4.0)
    train = X.iloc[:84]
    validation = X.iloc[84:102][["region", "power", "age"]].assign(
        power=lambda frame: frame["power"].astype(np.float32), meta="unused"
    )
    frame = pd.DataFrame if backend == "pandas" else pl.from_pandas
    model = _model().fit(frame(train), y[:84], sample_weight=w[:84])
    session = EditorSession.from_model(
        model,
        train_data=(frame(train), y[:84], w[:84]),
        validation_data=(frame(validation), y[84:102], w[84:102]),
    )

    final = run_final_fit(capture_final_fit(session), _Context()).model

    expected = _model().fit(frame(X.iloc[:102]), y[:102], sample_weight=w[:102])
    np.testing.assert_array_equal(final.predict(frame(X)), expected.predict(frame(X)))


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_final_fit_refuses_a_column_its_splits_declare_otherwise(cv_frame, backend):
    """Region is categorical in the train rows, which declares its levels, and text in validation.

    Stacked, region became text: the declared universe was dropped without
    a sign (Polars and pandas alike), and Final fit fitted another model.
    """
    import polars as pl

    import superglm.editor.cv as cv
    from superglm.editor.cv import capture_final_fit, run_final_fit
    from superglm.editor.errors import EditorValueError

    X, y, w = cv_frame
    levels = ["A", "B", "C"]
    if backend == "pandas":
        train = X.iloc[:84].astype({"region": pd.CategoricalDtype(levels)})
        validation = X.iloc[84:102]
    else:
        train = pl.from_pandas(X.iloc[:84]).cast({"region": pl.Enum(levels)})
        validation = pl.from_pandas(X.iloc[84:102])
    model = _model().fit(train, y[:84], sample_weight=w[:84])
    session = EditorSession.from_model(
        model,
        train_data=(train, y[:84], w[:84]),
        validation_data=(validation, y[84:102], w[84:102]),
    )

    with pytest.raises(EditorValueError) as refused:
        run_final_fit(capture_final_fit(session), _Context())

    assert refused.value.public_message == cv.FINAL_COLUMN_TYPES.format(column="region")


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_final_fit_stacks_a_level_column_whose_splits_hold_integers_of_two_widths(
    cv_frame, backend
):
    """Region is coded 1, 2, 3: int64 in the train rows, int32 in validation (CSV beside Parquet).

    Both widths read as the same level text, but Final fit refused the column
    as one whose dtype differs between the splits.
    """
    import polars as pl

    from superglm.editor.cv import capture_final_fit, run_final_fit

    X, y, w = cv_frame
    X = X.assign(region=X["region"].map({"A": 1, "B": 2, "C": 3}).astype(np.int64))
    train = X.iloc[:84]
    validation = X.iloc[84:102].astype({"region": np.int32})
    frame = pd.DataFrame if backend == "pandas" else pl.from_pandas
    model = _model().fit(frame(train), y[:84], sample_weight=w[:84])
    session = EditorSession.from_model(
        model,
        train_data=(frame(train), y[:84], w[:84]),
        validation_data=(frame(validation), y[84:102], w[84:102]),
    )

    final = run_final_fit(capture_final_fit(session), _Context()).model

    expected = _model().fit(frame(X.iloc[:102]), y[:102], sample_weight=w[:102])
    np.testing.assert_array_equal(final.predict(frame(X)), expected.predict(frame(X)))


def test_final_fit_keeps_a_categorical_universe_whose_splits_differ_in_order_flag(cv_frame):
    """Region's categories are A, B, C and an unobserved D in both splits; only validation is ordered.

    pandas stacks two categoricals whose ordered flags differ as object, so
    D, which only the dtype declares, left the universe and Final fit fitted
    another model.
    """
    from superglm.editor.cv import capture_final_fit, run_final_fit

    X, y, w = cv_frame
    levels = ["A", "B", "C", "D"]
    X = X.astype({"region": pd.CategoricalDtype(levels)})
    train = X.iloc[:84]
    validation = X.iloc[84:102].astype({"region": pd.CategoricalDtype(levels, ordered=True)})
    model = _model().fit(train, y[:84], sample_weight=w[:84])
    session = EditorSession.from_model(
        model,
        train_data=(train, y[:84], w[:84]),
        validation_data=(validation, y[84:102], w[84:102]),
    )

    final = run_final_fit(capture_final_fit(session), _Context()).model

    expected = _model().fit(X.iloc[:102], y[:102], sample_weight=w[:102])
    assert list(final._specs["region"]._levels) == list(expected._specs["region"]._levels)
    np.testing.assert_array_equal(final.predict(X), expected.predict(X))


def test_final_fit_stacks_a_numeric_term_read_from_categoricals_of_two_number_kinds():
    """x is a Numeric term held as categoricals: of 0, 1, 2 in train, of 0.0, 1.0, 2.0 in validation.

    A numeric term reads the numbers, not the categories, but 801e2e8b
    compared the categories for every column, so Final fit refused a pair the
    fit reads the same way.
    """
    from superglm.editor.cv import capture_final_fit, run_final_fit

    x_train, x_valid = np.tile([0, 1, 2], 30), np.tile([0.0, 1.0, 2.0], 30)
    train = pd.DataFrame({"x": pd.Categorical(x_train, categories=[0, 1, 2])})
    validation = pd.DataFrame(
        {"x": pd.Categorical(x_valid, categories=[0.0, 1.0, 2.0], ordered=True)}
    )
    y_train, y_valid = 1.0 + 2.0 * x_train, 1.0 + 2.0 * x_valid

    def declared():
        return SuperGLM(family="gaussian", selection_penalty=0.0, features={"x": Numeric()})

    session = EditorSession.from_model(
        declared().fit(train, y_train),
        train_data=(train, y_train),
        validation_data=(validation, y_valid),
    )

    final = run_final_fit(capture_final_fit(session), _Context()).model

    union = pd.DataFrame({"x": np.concatenate([x_train, x_valid]).astype(np.float64)})
    expected = declared().fit(union, np.concatenate([y_train, y_valid]))
    np.testing.assert_array_equal(final.predict(union), expected.predict(union))


@pytest.mark.parametrize("group", ["text", "float"])
def test_run_cv_and_final_fit_name_a_missing_value_in_a_factor_smooth_group(cv_frame, group):
    """The factor smooth's group holds one missing value in validation, of one dtype in both splits.

    The splits read alike, so the stacking check let the column through, and
    the jobs' missing-level check covered the main effects only: the fit
    refused the group's missing value and Final fit said only that it could
    not fit the rows. Both jobs share that check, and it names the group.
    """
    import superglm.editor.cv as cv
    from superglm import FactorSmooth
    from superglm.editor.cv import _covering_template, capture_final_fit, run_final_fit
    from superglm.editor.errors import EditorValueError

    X, y, w = cv_frame
    urban = X["power"] > 0.0
    X = X.assign(urban=urban.map({True: "yes", False: "no"}) if group == "text" else urban * 1.0)
    train, validation = X.iloc[:84], X.iloc[84:102].copy()
    validation.iloc[3, validation.columns.get_loc("urban")] = None if group == "text" else np.nan
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"age": Spline(n_knots=6)},
        interactions=[FactorSmooth("age", group="urban", basis="fs", k=5)],
    )
    model.fit_reml(train, y[:84], sample_weight=w[:84], max_reml_iter=2)
    session = EditorSession.from_model(
        model,
        train_data=(train, y[:84], w[:84]),
        validation_data=(validation, y[84:102], w[84:102]),
    )

    with pytest.raises(EditorValueError) as final:
        run_final_fit(capture_final_fit(session), _Context())
    with pytest.raises(EditorValueError) as run:
        _covering_template(model, validation, "Run CV")

    for job, refused in (("Final fit", final), ("Run CV", run)):
        assert refused.value.public_message == cv.MISSING_LEVELS.format(job=job, term="urban")


def _missing_label_session(where: str, missing_rows, folds):
    """120 rows of age and a label column (a factor smooth's group, or a level term), with
    ``missing_rows`` of the label missing; the CV result is drawn with ``folds``."""
    from superglm import FactorSmooth

    rng = np.random.default_rng(11)
    n = 120
    age = rng.uniform(18.0, 80.0, n)
    label = rng.choice(["yes", "no"], n).astype(object)
    label[missing_rows] = None
    X = pd.DataFrame({"age": age, "urban": label})
    y = rng.poisson(np.exp(-0.5 + 0.2 * np.sin(age / 12.0))).astype(np.float64)

    def declared():
        if where == "group":
            return SuperGLM(
                family="poisson",
                selection_penalty=0.0,
                features={"age": Spline(n_knots=4)},
                interactions=[FactorSmooth("age", group="urban", basis="fs", k=5)],
            )
        features = {"age": Spline(n_knots=4), "urban": Categorical(base="first")}
        return SuperGLM(family="poisson", selection_penalty=0.0, features=features)

    fit_mode = "fit_reml" if where == "group" else "fit"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        supplied = cross_validate(
            declared(), X, y, cv=folds, fit_mode=fit_mode, scoring=("deviance",)
        )
    model = getattr(declared(), fit_mode)(X.iloc[:80], y[:80])
    return EditorSession.from_model(model, cv=supplied, cv_data=(X, y)), supplied


@pytest.mark.parametrize("where", ["group", "level"])
def test_run_cv_names_a_missing_label_only_a_test_fold_reads(where):
    """TimeSeriesSplit(2): the last block, which only the last fold tests on, holds a missing value.

    Run CV checked missing values on the rows its folds train on, which is
    right for a level outside the universe (a test-only row is scored as the
    term predicts new levels), but a factor smooth's group and every level
    term refuse a missing value when they predict too: the last fold failed
    while scoring, and Run CV said only that it could not be fitted or scored.
    """
    from sklearn.model_selection import TimeSeriesSplit

    import superglm.editor.cv as cv
    from superglm.editor.cv import capture_cv_run, run_cv
    from superglm.editor.errors import EditorValueError

    session, _ = _missing_label_session(where, [119], TimeSeriesSplit(2))

    with pytest.raises(EditorValueError) as run:
        run_cv(capture_cv_run(session), _Context())

    assert run.value.public_message == cv.MISSING_LEVELS.format(job="Run CV", term="urban")


@pytest.mark.parametrize("where", ["group", "level"])
def test_run_cv_leaves_a_missing_label_on_rows_no_fold_reads_alone(where):
    """The folds read rows 0-99 only, and the label is missing in rows 105-119.

    No fold fits or scores those rows, and the supplied result scored every
    fold, so Run CV must replay it as supplied: checking every CV row, not the
    rows its folds read, would refuse a result that is whole.
    """
    from superglm.editor.cv import StoredFolds, capture_cv_run, run_cv

    rows = np.arange(120)
    folds = StoredFolds(((rows[:50], rows[50:100]), (rows[50:100], rows[:50])))
    session, supplied = _missing_label_session(where, np.arange(105, 120), folds)

    run = run_cv(capture_cv_run(session), _Context())

    np.testing.assert_array_equal(
        run.result.fold_scores["deviance"], supplied.fold_scores["deviance"]
    )


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_final_fit_refuses_a_factor_smooth_group_held_as_bool_beside_integers(cv_frame, backend):
    """The factor smooth's group column is True/False in the train rows and int8 0/1 in validation.

    The group's levels are labels (True is not 1), but the column was not
    taken for a level column, so since c235ab7a the pair stacked as float64:
    the fit learned levels 0.0 and 1.0, and the kept model put every row of
    bool-typed data on the population curve without a word.
    """
    import polars as pl

    import superglm.editor.cv as cv
    from superglm import FactorSmooth
    from superglm.editor.cv import capture_final_fit, run_final_fit
    from superglm.editor.errors import EditorValueError

    X, y, w = cv_frame
    X = X.assign(urban=X["power"] > 0.0)
    train = X.iloc[:84]
    validation = X.iloc[84:102].astype({"urban": np.int8})
    frame = pd.DataFrame if backend == "pandas" else pl.from_pandas
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"age": Spline(n_knots=6)},
        interactions=[FactorSmooth("age", group="urban", basis="fs", k=5)],
    )
    model.fit_reml(frame(train), y[:84], sample_weight=w[:84], max_reml_iter=2)
    session = EditorSession.from_model(
        model,
        train_data=(frame(train), y[:84], w[:84]),
        validation_data=(frame(validation), y[84:102], w[84:102]),
    )

    with pytest.raises(EditorValueError) as refused:
        run_final_fit(capture_final_fit(session), _Context())

    assert refused.value.public_message == cv.FINAL_COLUMN_TYPES.format(column="urban")


def test_final_fit_refuses_categories_that_are_equal_numbers_but_other_levels():
    """Train categories -0.0, 1.0, 2.0 and validation's 0.0, 1.0, 2.0 (validation ordered).

    The model reads a level's text, so "-0.0" and "0.0" are two levels, but
    the categories compared equal as numbers, so 0a87d5a6 cast validation to
    the train dtype and relabelled its 0.0 rows as the reference -0.0. The
    two splits declare different universes, and Final fit refuses them in
    its dtype sentence.
    """
    import superglm.editor.cv as cv
    from superglm import collapse_levels
    from superglm.editor.cv import capture_final_fit, run_final_fit
    from superglm.editor.errors import EditorValueError

    values = np.tile([-0.0, 1.0, 2.0], 30)
    train = pd.DataFrame({"x": pd.Categorical(values, categories=[-0.0, 1.0, 2.0])})
    validation = pd.DataFrame(
        {
            "x": pd.Categorical(
                np.tile([0.0, 1.0, 2.0], 30), categories=[0.0, 1.0, 2.0], ordered=True
            )
        }
    )
    grouping = collapse_levels(pd.Series(values), groups={"Other": ["1.0", "2.0"]})
    features = {"x": Categorical(base="-0.0", grouping=grouping, unseen="Other")}
    model = SuperGLM(family="gaussian", selection_penalty=0.0, features=features)
    model.fit(train, np.tile([1.0, 4.0, 4.0], 30))
    session = EditorSession.from_model(
        model,
        train_data=(train, np.tile([1.0, 4.0, 4.0], 30)),
        validation_data=(validation, np.full(90, 4.0)),
    )

    with pytest.raises(EditorValueError) as refused:
        run_final_fit(capture_final_fit(session), _Context())

    assert refused.value.public_message == cv.FINAL_COLUMN_TYPES.format(column="x")


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_final_fit_stacks_a_boolean_numeric_column_beside_integers(cv_frame, backend):
    """Power is 0/1 integers in the train rows and True/False in validation.

    Numeric reads both as the numbers 0 and 1, but bool was not on the
    numeric stacking path, so Final fit refused the pair.
    """
    import polars as pl

    from superglm.editor.cv import capture_final_fit, run_final_fit

    X, y, w = cv_frame
    X = X.assign(power=(X["power"] > 0.0).astype(np.int64))
    train = X.iloc[:84]
    validation = X.iloc[84:102].astype({"power": bool})
    frame = pd.DataFrame if backend == "pandas" else pl.from_pandas
    model = _model().fit(frame(train), y[:84], sample_weight=w[:84])
    session = EditorSession.from_model(
        model,
        train_data=(frame(train), y[:84], w[:84]),
        validation_data=(frame(validation), y[84:102], w[84:102]),
    )

    final = run_final_fit(capture_final_fit(session), _Context()).model

    expected = _model().fit(frame(X.iloc[:102]), y[:102], sample_weight=w[:102])
    np.testing.assert_array_equal(final.predict(frame(X)), expected.predict(frame(X)))


def test_final_fit_stacks_a_nullable_numeric_column_beside_a_numpy_one(cv_frame):
    """Power is a NumPy float in the train rows and a pandas Int64 in validation.

    A guard, not a regression: a review read the nullable column as an object
    array, and so as text that Final fit would refuse. The frame boundary
    reads a masked column with no missing value as its NumPy dtype (Int64 as
    int64), so this is int64 beside float64 on a numeric term, which stacks
    as float64. (A Float64 column reads as float64, the same as the train
    column, and needs no cast at all.)
    """
    nullable = "Int64"
    from superglm.editor.cv import capture_final_fit, run_final_fit

    X, y, w = cv_frame
    X = X.assign(power=np.round(4.0 * X["power"]))
    train = X.iloc[:84]
    validation = X.iloc[84:102].astype({"power": nullable})
    model = _model().fit(train, y[:84], sample_weight=w[:84])
    session = EditorSession.from_model(
        model,
        train_data=(train, y[:84], w[:84]),
        validation_data=(validation, y[84:102], w[84:102]),
    )

    final = run_final_fit(capture_final_fit(session), _Context()).model

    expected = _model().fit(X.iloc[:102], y[:102], sample_weight=w[:102])
    np.testing.assert_array_equal(final.predict(X), expected.predict(X))


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_final_fit_names_a_missing_value_in_an_integer_level_column(cv_frame, backend):
    """Region is coded 1, 2, 3, and one validation row is missing.

    A missing value makes the column float64 (pandas) or a null Polars Int64,
    which reads as float64, so Final fit said the column's dtype differs and
    asked for one dtype, where Run CV names the missing value.
    """
    import polars as pl

    import superglm.editor.cv as cv
    from superglm.editor.cv import capture_final_fit, run_final_fit
    from superglm.editor.errors import EditorValueError

    X, y, w = cv_frame
    X = X.assign(region=X["region"].map({"A": 1, "B": 2, "C": 3}).astype(np.int64))
    train, validation = X.iloc[:84], X.iloc[84:102].copy()
    validation["region"] = validation["region"].astype("Int64")
    validation.iloc[3, validation.columns.get_loc("region")] = pd.NA
    if backend == "pandas":
        validation = validation.astype({"region": "float64"})
    else:
        train, validation = pl.from_pandas(train), pl.from_pandas(validation)
    model = _model().fit(train, y[:84], sample_weight=w[:84])
    session = EditorSession.from_model(
        model,
        train_data=(train, y[:84], w[:84]),
        validation_data=(validation, y[84:102], w[84:102]),
    )

    with pytest.raises(EditorValueError) as refused:
        run_final_fit(capture_final_fit(session), _Context())

    assert refused.value.public_message == cv.MISSING_LEVELS.format(job="Final fit", term="region")


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("other", [np.float64, np.uint64])
def test_final_fit_refuses_a_level_column_an_integer_cast_would_respell(cv_frame, backend, other):
    """An int64 region beside float64 (1 beside 1.0) or uint64 (which pandas stacks as float)."""
    import polars as pl

    import superglm.editor.cv as cv
    from superglm.editor.cv import capture_final_fit, run_final_fit
    from superglm.editor.errors import EditorValueError

    X, y, w = cv_frame
    X = X.assign(region=X["region"].map({"A": 1, "B": 2, "C": 3}).astype(np.int64))
    train, validation = X.iloc[:84], X.iloc[84:102].astype({"region": other})
    frame = pd.DataFrame if backend == "pandas" else pl.from_pandas
    model = _model().fit(frame(train), y[:84], sample_weight=w[:84])
    session = EditorSession.from_model(
        model,
        train_data=(frame(train), y[:84], w[:84]),
        validation_data=(frame(validation), y[84:102], w[84:102]),
    )

    with pytest.raises(EditorValueError) as refused:
        run_final_fit(capture_final_fit(session), _Context())

    assert refused.value.public_message == cv.FINAL_COLUMN_TYPES.format(column="region")


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_final_fit_names_a_column_a_split_lacks(cv_frame, backend):
    """The validation rows lack power, which the model reads.

    The refusal said power's dtype differs between the splits and asked for
    one dtype, when the column is missing from one of them.
    """
    import polars as pl

    import superglm.editor.cv as cv
    from superglm.editor.cv import capture_final_fit, run_final_fit
    from superglm.editor.errors import EditorValueError

    X, y, w = cv_frame
    train, validation = X.iloc[:84], X.iloc[84:102][["age", "region"]]
    if backend == "polars":
        train, validation = pl.from_pandas(train), pl.from_pandas(validation)
    model = _model().fit(train, y[:84], sample_weight=w[:84])
    session = EditorSession.from_model(
        model,
        train_data=(train, y[:84], w[:84]),
        validation_data=(validation, y[84:102], w[84:102]),
    )

    with pytest.raises(EditorValueError) as refused:
        run_final_fit(capture_final_fit(session), _Context())

    assert refused.value.public_message == cv.FINAL_COLUMN_MISSING.format(column="power")


def test_run_cv_and_final_fit_fit_off_the_widget_lock(cv_frame, cv_fit, monkeypatch):
    """While each fit of a real Run CV or Final fit runs, another thread can take the lock.

    The widget lock is re-entrant, so a probe from the job's own thread would
    get it even if the job held it; the probe takes it from a thread of its own.
    """
    model, supplied = cv_fit
    widget = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame)).widget()
    fit = SuperGLM.fit
    taken = []

    def probed(self, X, y, *args, **kwargs):
        got = []

        def take():
            # An unheld lock is taken at once; the timeout only bounds a regression.
            if widget._lock.acquire(timeout=5):
                widget._lock.release()
                got.append(True)

        other = threading.Thread(target=take)
        other.start()
        other.join()
        taken.append(bool(got))
        return fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(SuperGLM, "fit", probed)
    finished = {}
    try:
        for kind in ("cv", "final_fit"):
            started = _post_json(f"{widget.url}/job_start", {"kind": kind})
            status = widget._job_status(started["job_id"], wait=True)
            finished[kind] = status["status"]
    finally:
        widget.close()

    assert finished == {"cv": "done", "final_fit": "done"}
    # Three fold fits, then the Final fit.
    assert taken == [True, True, True, True]


def test_run_cv_and_final_fit_refit_the_structure_from_the_last_refit(cv_frame, cv_fit):
    """After a Refit that collapses region B and C, every fold and the Final fit keep them as one.

    The source model fits B and C apart, so only the refitted structure
    gives them one value.
    """
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit

    model, supplied = cv_fit
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    session.stage_structural("collapse", "region", {"levels": ["B", "C"], "group_label": None})
    session.refit_pending(method="fit")

    run = run_cv(capture_cv_run(session), _Context())
    final = run_final_fit(capture_final_fit(session), _Context())

    region = next(item for item in run.terms if item["name"] == "region")
    assert region["levels"] == ["A", "B", "C"]
    assert [fold["label"] for fold in region["folds"]] == ["Fold 1", "Fold 2", "Fold 3"]
    # B and C read one group's coefficient, centred and exponentiated element
    # by element, so they are equal bit for bit, in every fold and in predict
    # (the probe's one age value is scored once; every other step is row-wise).
    for fold in region["folds"]:
        _a, b, c = fold["values"]
        assert b == c
    probe = pd.DataFrame({"age": [40.0] * 3, "power": [0.0] * 3, "region": ["A", "B", "C"]})
    log_mu = np.log(final.model.predict(probe))
    assert log_mu[2] == log_mu[1]


def _poisson(x_term=None) -> SuperGLM:
    features = {"power": Numeric()} | ({} if x_term is None else {"x": x_term})
    return SuperGLM(family="poisson", selection_penalty=0.0, features=features)


@functools.cache
def _new_levels_rows(fit_mode="fit", missing=False):
    """Train (A–D), validation (A/B/N/E), combined rows and inferred-level CV.
    With ``missing=True``, ``x`` is ``None`` on three validation rows."""
    rng = np.random.default_rng(20261006)

    def rows(levels, n):
        x = rng.choice(levels, n).astype(object)
        power = rng.normal(0.0, 1.0, n)
        eta = -0.3 + 0.1 * power + 0.3 * (x == "B") - 0.2 * np.isin(x, ["C", "D"])
        return pd.DataFrame({"power": power, "x": x}), rng.poisson(np.exp(eta)).astype(float)

    train, validation = rows(["A", "B", "C", "D"], 80), rows(["A", "B", "N", "E"], 24)
    if missing:
        validation[0].loc[:2, "x"] = None
    X = pd.concat([train[0], validation[0]], ignore_index=True)
    y = np.concatenate([train[1], validation[1]])
    supplied = cross_validate(
        _poisson(Categorical(base="first")),
        X,
        y,
        cv=KFold(2, shuffle=True, random_state=0),
        scoring=("deviance",),
        fit_mode=fit_mode,
        error_score=np.nan,
    )
    return train, validation, (X, y), supplied


def _validation_rows_session(term, *, fit_mode="fit", bind=False, missing=False) -> EditorSession:
    train, validation, rows, supplied = _new_levels_rows(fit_mode, missing)
    opened = _poisson(term)
    if bind:
        opened.bind_levels(train[0])
    return EditorSession.from_model(
        getattr(opened, fit_mode)(*train),
        cv=supplied,
        cv_data=rows,
        train_data=train,
        validation_data=validation,
    )


def _new_levels_session(unseen, levels=None, *, collapse=True, bind=False) -> EditorSession:
    session = _validation_rows_session(Categorical(base="first", levels=levels), bind=bind)
    if collapse:
        session.select_levels("x", ["C", "D"])
        session.replace_with_collapsed_levels("x", group_label="Other")
    if unseen != "error":
        session.set_unseen("x", unseen)
    return session


@pytest.mark.filterwarnings(_EXPECTED_PIN)
@pytest.mark.filterwarnings("ignore:Routing rows with categorical levels unseen:UserWarning")
def test_run_cv_and_final_fit_place_levels_only_their_rows_hold_in_the_new_levels_group():
    """The grouping, built on the train rows, does not cover N and E; New levels sends them to Other.

    The fit refused a level its grouping does not cover, so both jobs failed
    as an internal editor error. They fit N and E in Other, as the in-force
    model predicts them.
    """
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit

    session = _new_levels_session("Other")

    final = run_final_fit(capture_final_fit(session), _Context()).model
    run = run_cv(capture_cv_run(session), _Context())

    probe = pd.DataFrame({"power": [0.0] * 4, "x": ["C", "D", "N", "E"]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        log_mu = np.log(final.predict(probe))
    # One group's coefficient, read row by row: equal bit for bit, and no
    # level is unseen to the Final fit model.
    assert (log_mu == log_mu[0]).all()
    assert final._specs["x"]._levels == ["A", "B", "Other"]
    assert np.isfinite(run.result.fold_scores["deviance"]).all()


@pytest.mark.filterwarnings(_EXPECTED_PIN)
@pytest.mark.filterwarnings("ignore:Routing rows with categorical levels unseen:UserWarning")
def test_run_cv_and_final_fit_put_an_edit_back_as_set_on_a_group_they_widen(monkeypatch):
    """Other (C and D) is shifted by 0.1; Run CV and Final fit also place N and E in it.

    N and E kept their refit value, and the group's coefficient, their
    exposure-weighted mean with C and D, diluted the edit.
    """
    import superglm.editor.cv as cv
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit

    session = _new_levels_session("Other")
    session.select_levels("x", ["C", "D"])
    session.shift("x", 0.1)
    edited = dict(zip(session.terms["x"].levels, session.terms["x"].edited_log_effect))
    carried = []
    carry = cv.model_with_edited_curves

    def recorded(*args, **kwargs):
        carried.append(carry(*args, **kwargs))
        return carried[-1]

    monkeypatch.setattr(cv, "model_with_edited_curves", recorded)
    run_final_fit(capture_final_fit(session), _Context())
    run_cv(capture_cv_run(session), _Context())

    probe = pd.DataFrame({"power": [0.0] * 6, "x": ["A", "B", "C", "D", "N", "E"]})
    expected = np.array([edited[level] - edited["A"] for level in "ABCDCC"])
    assert len(carried) == 3
    for model in carried:
        log_mu = np.log(model.predict(probe))
        # C, D, N and E read Other's one coefficient, so they predict alike.
        assert (log_mu[2:] == log_mu[2]).all()
        # The carry and predict on two levels, about 16u max(1, |log|) as in
        # the carry tests, plus N and E's two-member weighted mean of the
        # carried C and D (gamma_2) and the group's four-member exposure-
        # weighted mean in _level_target_map (gamma_4): about 22u.
        np.testing.assert_allclose(
            log_mu - log_mu[0],
            expected,
            rtol=0.0,
            atol=64 * _U * max(1.0, np.max(np.abs(log_mu))),
        )


@pytest.mark.parametrize(
    ("unseen", "levels", "bind", "sentence"),
    [
        ("error", None, False, "UNCOVERED_LEVELS"),
        ("base", None, False, "UNCOVERED_LEVELS"),
        ("Other", ["A", "B", "C", "D"], False, "OUTSIDE_DECLARED_LEVELS"),
        ("Other", None, True, "OUTSIDE_DECLARED_LEVELS"),
    ],
)
def test_run_cv_and_final_fit_refuse_levels_no_group_takes_in_one_sentence(
    unseen, levels, bind, sentence
):
    """Without a group for new levels, or under a universe that leaves them out, they are refused.

    Placing them in Other would widen the model's declaration, whether
    levels= made it or bind_levels did (the last case widened the grouping
    past the binding, and Final fit fitted N and E in Other without a word).
    """
    import superglm.editor.cv as cv
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit
    from superglm.editor.errors import EditorValueError

    session = _new_levels_session(unseen, levels, bind=bind)

    with pytest.raises(EditorValueError) as final:
        run_final_fit(capture_final_fit(session), _Context())
    with pytest.raises(EditorValueError) as run:
        run_cv(capture_cv_run(session), _Context())

    for job, refused in (("Final fit", final), ("Run CV", run)):
        assert refused.value.public_message == getattr(cv, sentence).format(
            job=job, term="x", levels=["E", "N"]
        )


@pytest.mark.filterwarnings("ignore:Routing rows with categorical levels unseen:UserWarning")
def test_run_cv_and_final_fit_keep_a_reference_level_named_first_when_placing_new_levels(
    monkeypatch,
):
    """The reference is the level "first", the most exposed; C and D are collapsed as CD.

    Placing N, which only the validation and CV rows hold, rebuilds x. Read
    as the policy, the reference "first" would become the first level, A,
    and under selection_penalty=10 that moves the fit.
    """
    import superglm.editor.cv as cv
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit

    def declared():
        features = {"x": Categorical(base="most_exposed")}
        return SuperGLM(family="gaussian", selection_penalty=10.0, features=features)

    train = (
        pd.DataFrame({"x": np.tile(["A", "first", "C", "D"], 30)}),
        np.tile([1.0, 2.0, 4.0, 8.0], 30),
        np.tile([1.0, 4.0, 1.0, 1.0], 30),
    )
    validation = (
        pd.DataFrame({"x": np.tile(["A", "first", "N"], 10)}),
        np.tile([1.0, 2.0, 5.0], 10),
        np.ones(30),
    )
    rows = tuple(
        pd.concat([a, b], ignore_index=True) if isinstance(a, pd.DataFrame) else np.r_[a, b]
        for a, b in zip(train, validation, strict=True)
    )
    model = declared().fit(*train)
    assert model._specs["x"]._base_level == "first"
    supplied = cross_validate(
        declared(), *rows[:2], sample_weight=rows[2], cv=KFold(3, shuffle=True, random_state=0)
    )
    session = EditorSession.from_model(
        model, cv=supplied, cv_data=rows, train_data=train, validation_data=validation
    )
    session.select_levels("x", ["C", "D"])
    session.replace_with_collapsed_levels("x", group_label="CD")
    session.set_unseen("x", "CD")
    assert session.model._specs["x"]._base_level == "first"

    fold_references = []
    score = cv._FoldRecorder.score

    def recorded(self, model, X, y, **kwargs):
        fold_references.append(model._specs["x"]._base_level)
        return score(self, model, X, y, **kwargs)

    monkeypatch.setattr(cv._FoldRecorder, "score", recorded)
    final = run_final_fit(capture_final_fit(session), _Context()).model
    run_cv(capture_cv_run(session), _Context())

    assert final._specs["x"]._base_level == "first"
    assert fold_references == ["first"] * 3


def test_run_cv_and_final_fit_refuse_levels_outside_a_grouped_term_s_bound_universe():
    """x is opened grouped (Other = C + D, where new levels go) and bound by bind_levels to A-D.

    The binding names x's universe, but the placement read only levels=, so
    it widened the grouping past the binding and Final fit fitted N and E in
    Other without a word. Both jobs refuse them as outside the universe.
    """
    import superglm.editor.cv as cv
    from superglm import collapse_levels
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit
    from superglm.editor.errors import EditorValueError

    grouping = collapse_levels(list("ABCD"), groups={"Other": ["C", "D"]})
    session = _validation_rows_session(
        Categorical(base="first", grouping=grouping, unseen="Other"), bind=True
    )

    with pytest.raises(EditorValueError) as final:
        run_final_fit(capture_final_fit(session), _Context())
    with pytest.raises(EditorValueError) as run:
        run_cv(capture_cv_run(session), _Context())

    for job, refused in (("Final fit", final), ("Run CV", run)):
        assert refused.value.public_message == cv.OUTSIDE_DECLARED_LEVELS.format(
            job=job, term="x", levels=["E", "N"]
        )


@pytest.mark.parametrize("bind", [False, True], ids=["levels", "bind_levels"])
def test_run_cv_and_final_fit_refuse_levels_outside_an_ungrouped_term_s_universe(bind):
    """x is ungrouped, its universe A/B/C/D declared with levels= or bound by bind_levels.

    N and E, which only the validation rows hold, lie outside it, and an
    ungrouped term has no group to take them. The fit refused them with a bare
    ValueError: Final fit failed as an internal editor error and Run CV's fold
    as one that "could not be fitted or scored". Both refuse in one sentence.
    """
    import superglm.editor.cv as cv
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit
    from superglm.editor.errors import EditorValueError

    levels = None if bind else ["A", "B", "C", "D"]
    session = _new_levels_session("error", levels, collapse=False, bind=bind)

    with pytest.raises(EditorValueError) as final:
        run_final_fit(capture_final_fit(session), _Context())
    with pytest.raises(EditorValueError) as run:
        run_cv(capture_cv_run(session), _Context())

    for job, refused in (("Final fit", final), ("Run CV", run)):
        assert refused.value.public_message == cv.OUTSIDE_DECLARED_LEVELS.format(
            job=job, term="x", levels=["E", "N"]
        )


@pytest.mark.parametrize(
    ("kind", "sentence"),
    [
        ("ordered", "OUTSIDE_ORDERED_LEVELS"),
        ("collapsed ordered", "OUTSIDE_ORDERED_GROUPS"),
        ("random effect, levels=", "OUTSIDE_DECLARED_LEVELS"),
        ("random effect, bind_levels", "OUTSIDE_DECLARED_LEVELS"),
    ],
)
def test_run_cv_and_final_fit_refuse_levels_outside_an_ordered_or_random_effect_term(
    kind, sentence
):
    """x is an ordered term with order=A/B/C/D, or a random effect over A/B/C/D.

    N and E, which only the validation rows hold, lie outside its levels, and
    neither kind of term has a group to take them. The fit refused them with a
    bare ValueError: Final fit failed as an internal editor error and Run CV's
    fold as one that "could not be fitted or scored". Both refuse in one
    sentence.
    """
    import superglm.editor.cv as cv
    from superglm import OrderedCategorical, RandomEffect
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit
    from superglm.editor.errors import EditorValueError

    if kind.endswith("ordered"):
        basis = Spline(kind="bs", n_knots=2, degree=2)
        term = OrderedCategorical(order=["A", "B", "C", "D"], basis=basis)
        session = _validation_rows_session(term)
    else:
        bind = kind.endswith("bind_levels")
        term = RandomEffect(levels=None if bind else ["A", "B", "C", "D"])
        session = _validation_rows_session(term, fit_mode="fit_reml", bind=bind)
    if kind == "collapsed ordered":
        session.select_levels("x", ["C", "D"])
        session.replace_with_collapsed_levels("x", group_label="CD")

    with pytest.raises(EditorValueError) as final:
        run_final_fit(capture_final_fit(session), _Context())
    with pytest.raises(EditorValueError) as run:
        run_cv(capture_cv_run(session), _Context())

    for job, refused in (("Final fit", final), ("Run CV", run)):
        assert refused.value.public_message == getattr(cv, sentence).format(
            job=job, term="x", levels=["E", "N"]
        )


@pytest.mark.parametrize("kind", ["categorical", "ordered", "random effect"])
def test_run_cv_and_final_fit_refuse_missing_values_of_a_level_term_in_one_sentence(kind):
    """Three validation rows, and so three CV rows, leave x missing.

    The session opens and offers Final fit. The fit refused the missing values
    with a bare ValueError: Final fit failed as an internal editor error and
    Run CV's fold as one that "could not be fitted or scored".
    """
    import superglm.editor.cv as cv
    from superglm import OrderedCategorical, RandomEffect
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit
    from superglm.editor.errors import EditorValueError

    if kind == "categorical":
        session = _validation_rows_session(Categorical(base="first"), missing=True)
    elif kind == "ordered":
        basis = Spline(kind="bs", n_knots=2, degree=2)
        term = OrderedCategorical(order=["A", "B", "C", "D", "N", "E"], basis=basis)
        session = _validation_rows_session(term, missing=True)
    else:
        session = _validation_rows_session(RandomEffect(), fit_mode="fit_reml", missing=True)

    with pytest.raises(EditorValueError) as final:
        run_final_fit(capture_final_fit(session), _Context())
    with pytest.raises(EditorValueError) as run:
        run_cv(capture_cv_run(session), _Context())

    for job, refused in (("Final fit", final), ("Run CV", run)):
        assert refused.value.public_message == cv.MISSING_LEVELS.format(job=job, term="x")


@pytest.mark.parametrize("split", ["train", "validation"])
def test_final_fit_refuses_rows_its_fit_refuses_in_a_fixed_sentence(cv_frame, split):
    """A validation row holds a missing power, or the session has train rows only and one of those does.

    The session opens and offers Final fit. The fit refused the row with a
    bare ValueError, and Final fit failed as an internal editor error.
    """
    import superglm.editor.cv as cv
    from superglm.editor.cv import capture_final_fit, run_final_fit
    from superglm.editor.errors import EditorValueError

    X, y, w = cv_frame
    splits = _splits(cv_frame)
    model = _model().fit(*splits["train_data"][:2], sample_weight=w[:84])
    rows, response, weights = splits[f"{split}_data"]
    rows = rows.copy()
    rows.iloc[0, rows.columns.get_loc("power")] = np.nan
    splits[f"{split}_data"] = (rows, response, weights)
    if split == "train":
        del splits["validation_data"]
    session = EditorSession.from_model(model, **splits)

    with pytest.raises(EditorValueError) as refused:
        run_final_fit(capture_final_fit(session), _Context())

    together = "train and validation" if split == "validation" else "train"
    assert refused.value.public_message == cv.FINAL_NOT_FITTED.format(rows=together)


def test_run_cv_and_final_fit_name_a_separated_design_as_such():
    """N, which only the validation rows hold, has no claims, and the model refuses separation.

    The train and validation fit, like a fold that trains on N, raised
    SeparationError, and Final fit told the user to look for missing values
    or an undeclared level.
    """
    import superglm.editor.cv as cv
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit
    from superglm.editor.errors import EditorValueError

    def declared(**options):
        features = {"x": Categorical(base="first")}
        return SuperGLM(family="poisson", features=features, **options)

    rng = np.random.default_rng(20261006)
    train = pd.DataFrame({"x": np.tile(["A", "B", "C"], 40)}), rng.poisson(1.0, 120) + 1.0
    x = np.tile(["A", "B", "N"], 8)
    validation = pd.DataFrame({"x": x}), np.where(x == "N", 0.0, rng.poisson(1.0, 24) + 1.0)
    X = pd.concat([train[0], validation[0]], ignore_index=True)
    y = np.concatenate([train[1], validation[1]])
    supplied = cross_validate(
        declared(selection_penalty=1.0, separation="ignore"),
        X,
        y,
        cv=KFold(2),
        scoring=("deviance",),
    )
    model = declared(selection_penalty=0.0, separation="error").fit(*train)
    session = EditorSession.from_model(
        model, cv=supplied, cv_data=(X, y), train_data=train, validation_data=validation
    )

    with pytest.raises(EditorValueError) as final:
        run_final_fit(capture_final_fit(session), _Context())
    with pytest.raises(EditorValueError) as run:
        run_cv(capture_cv_run(session), _Context())

    assert final.value.public_message == cv.FINAL_SEPARATED.format(rows="train and validation")
    assert run.value.public_message == cv.FOLD_FAILED.format(fold=1, reason=cv.FOLD_SEPARATED)


def test_final_fit_gives_level_advice_only_for_a_separated_level(monkeypatch):
    """Grouping a level with a neighbour is the remedy for a level's finding, not the solver's.

    A strict template of one numeric spline is refitted with every solve
    recording the runtime backstop's finding (forced at the check both solvers
    read), so the refit is refused.  Final fit says the fit ran a coefficient
    off and that the log names the terms, not to group a level the model does
    not have.  A fold's sentence is chosen the same way.  Mutation check: with
    level advice for every refusal, Final fit told the user to group a level.
    """
    import superglm.diagnostics.separation as separation_module
    import superglm.editor.cv as cv
    from superglm.diagnostics.separation import (
        RuntimeFinding,
        SeparationError,
        format_runtime_message,
    )
    from superglm.editor.cv import capture_final_fit, run_final_fit
    from superglm.editor.errors import EditorValueError

    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 100)})
    y = rng.poisson(np.exp(0.3 + np.sin(3.0 * frame["x"].to_numpy()))).astype(float)
    train, validation = (frame.iloc[:80], y[:80]), (frame.iloc[80:], y[80:])
    template = SuperGLM(
        family="poisson", features={"x": Spline(kind="cr", k=8)}, separation="error"
    ).fit_reml(*train, max_reml_iter=2)
    session = EditorSession.from_model(template, train_data=train, validation_data=validation)
    message = format_runtime_message(1e35, 5, ["x"], True)
    finding = RuntimeFinding(message, ("x",))
    monkeypatch.setattr(separation_module, "runtime_finding", lambda *_a, **_k: finding)

    with pytest.raises(EditorValueError) as final:
        run_final_fit(capture_final_fit(session), _Context())

    assert final.value.public_message == cv.FINAL_DIVERGED.format(rows="train and validation")
    sentences = (cv.FOLD_SEPARATED, cv.FOLD_DIVERGED)
    fold = cv._fit_failure(SeparationError(message), sentences, "", "")
    level = cv._fit_failure(SeparationError("level", levels=True), sentences, "", "")
    assert (fold, level) == sentences[::-1]


def test_run_cv_gives_level_advice_only_for_a_separated_level(monkeypatch):
    """A fold refused for a coefficient run off is told so, not to group a level it lacks.

    The editor's model is strict about separation. The runtime backstop's finding
    (a slope pinned at the log link's guard) is forced on the second fold's fit
    alone, so that fold is refused, named, and told its coefficient diverged; that a
    real walk reaches the guard is the backstop's own test
    (``test_every_route_decides_a_row_at_the_guard_as_fit_does``). Mutation check:
    with Run CV passing the level sentence for both refusals, it told the user to
    group a level.
    """
    import superglm.diagnostics.separation as separation_module
    import superglm.editor.cv as cv
    from superglm.diagnostics.separation import RuntimeFinding, format_runtime_message
    from superglm.editor.cv import capture_cv_run, run_cv
    from superglm.editor.errors import EditorValueError

    x = np.tile([0.0, 1.0], 64)
    X, y = pd.DataFrame({"x": x}), 1.0 + x
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        supplied = cross_validate(
            SuperGLM(family="poisson", features={"x": Numeric()}, selection_penalty=1.0),
            X,
            y,
            cv=KFold(2),
            scoring=("deviance",),
        )
        model = SuperGLM(family="poisson", features={"x": Numeric()}, separation="error").fit(X, y)
    session = EditorSession.from_model(model, cv=supplied, cv_data=(X, y), train_data=(X, y))
    message = format_runtime_message(1e35, 5, ["x"], True)
    real_fit, real_finding = SuperGLM.fit, separation_module.runtime_finding
    fits: list[bool] = []

    def fold_fit(self, *args, **kwargs):
        fits.append(len(fits) == 1)  # the second fold's
        try:
            return real_fit(self, *args, **kwargs)
        finally:
            fits[-1] = False

    def finding(*args, **kwargs):
        if fits and fits[-1]:
            return RuntimeFinding(message, ("x",))
        return real_finding(*args, **kwargs)

    monkeypatch.setattr(SuperGLM, "fit", fold_fit)
    monkeypatch.setattr(separation_module, "runtime_finding", finding)
    with pytest.raises(EditorValueError) as run:
        run_cv(capture_cv_run(session), _Context())

    assert len(fits) == 2
    assert run.value.public_message == cv.FOLD_FAILED.format(fold=2, reason=cv.FOLD_DIVERGED)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("slope_scale", [0.0, 1.5])
def test_final_fit_warns_about_separation_in_the_model_it_returns(slope_scale, monkeypatch):
    """Final fit's runtime warning describes the model after the carried edits.

    Pins what the runtime separation backstop reports when both build-time scans (which catch
    a binary indicator earlier) are disabled.

    The refit of a claim-free numeric indicator walks its slope to the log
    link's guard.  An edit setting the slope to zero makes every returned
    prediction 1, and Final fit says nothing about collapsed predictions; an
    edit steeper than the refit's keeps the indicator's rows at the guard,
    and it warns once.  Mutation check: with the refit's warning given before
    the edits, the zero-slope model was said to have collapsed.
    """
    import superglm.diagnostics.separation as separation_module
    from superglm import SeparationWarning
    from superglm.editor.cv import capture_final_fit, run_final_fit

    monkeypatch.setattr(separation_module, "separated_slopes", lambda *_a, **_k: [])
    monkeypatch.setattr(separation_module, "separated_sets", lambda *_a: None, raising=False)
    z = np.repeat([0.0, 1.0], 64)
    X, y = pd.DataFrame({"z": z}), 1.0 - z
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SuperGLM(
            family="poisson", features={"z": Numeric()}, convergence="coefficients", max_iter=150
        ).fit(X, y)
    session = EditorSession.from_model(model, terms=["z"], train_data=(X, y))
    term = session.terms["z"]
    term.edited_log_effect = term.original_log_effect * slope_scale
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        final = run_final_fit(capture_final_fit(session), _Context())

    claims = [c for c in caught if issubclass(c.category, SeparationWarning)]
    assert final.carried == ("z",)
    if slope_scale == 0.0:
        np.testing.assert_allclose(final.model.predict(X), 1.0, rtol=1e-6)
        assert claims == []
    else:
        assert len(claims) == 1
        assert "overflow guard" in str(claims[0].message)


@pytest.mark.pins_behaviour
def test_final_fit_keeps_a_finding_from_a_fit_short_of_the_guard_after_an_edit(monkeypatch):
    """A control: a runtime finding from a stagnant fit short of the guard stands after any edit.

    Master warned here too (it held nothing back); this pins that the edit hold-back added
    with Final fit's post-edit warning does not drop a finding the edit cannot answer. The
    finding is forced through ``runtime_finding``, the backstop's one check since #676, so on
    code before #676 the test fails for want of that name, not of the warning.

    The refit's backstop is forced to report the exhausted-budget signature while its
    predictor stays interior: every log prediction lies well inside the guard. An edit
    steepening the slope by 1% cannot answer that finding, so Final fit still warns, with
    the refit's finding. Mutation check: holding the warning back unless a row sits at the
    guard drops it.
    """
    import superglm.diagnostics.separation as separation_module
    from superglm import SeparationWarning
    from superglm.diagnostics.separation import RuntimeFinding, format_runtime_message
    from superglm.editor.cv import capture_final_fit, run_final_fit

    z = np.repeat([0.0, 1.0], 64)
    X, y = pd.DataFrame({"z": z}), 1.0 + np.tile([0.0, 2.0], 64) + z
    model = SuperGLM(family="poisson", features={"z": Numeric()}).fit(X, y)
    session = EditorSession.from_model(model, terms=["z"], train_data=(X, y))
    term = session.terms["z"]
    term.edited_log_effect = term.original_log_effect * 1.01
    message = format_runtime_message(1e35, 30, ["z"], False)
    finding = RuntimeFinding(message, ("z",))
    monkeypatch.setattr(separation_module, "runtime_finding", lambda *_a, **_k: finding)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        final = run_final_fit(capture_final_fit(session), _Context())

    claims = [str(c.message) for c in caught if issubclass(c.category, SeparationWarning)]
    assert final.carried == ("z",)
    assert np.all(np.abs(np.log(final.model.predict(X))) < 5.0)  # interior, far from the guard
    assert claims == [message]


@pytest.mark.parametrize(
    "error",
    [
        lambda: np.linalg.LinAlgError("Matrix is singular."),
        lambda: FloatingPointError("overflow encountered"),
        lambda: ObservedGeometryInfeasibleError("indefinite penalized Hessian"),
        lambda: ObservedModeNotCertifiedError(1e-3, 1e-8),
    ],
    ids=["linalg", "floating point", "observed geometry", "mode not certified"],
)
def test_run_cv_and_final_fit_name_a_solver_failure_as_such(cv_frame, cv_fit, monkeypatch, error):
    """The solver fails numerically on every fit.

    Final fit blamed the rows for a ValueError among these and reported the
    others as an internal editor error.
    """
    import superglm.editor.cv as cv
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit
    from superglm.editor.errors import EditorValueError

    model, supplied = cv_fit
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))

    def fails(self, *args, **kwargs):
        raise error()

    monkeypatch.setattr(SuperGLM, "fit", fails)
    with pytest.raises(EditorValueError) as final:
        run_final_fit(capture_final_fit(session), _Context())
    with pytest.raises(EditorValueError) as run:
        run_cv(capture_cv_run(session), _Context())

    assert final.value.public_message == cv.FINAL_SOLVER_FAILED.format(rows="train and validation")
    assert run.value.public_message == cv.FOLD_FAILED.format(fold=1, reason=cv.FOLD_SOLVER_FAILED)


@pytest.mark.filterwarnings("ignore:Routing rows with categorical levels unseen:UserWarning")
@pytest.mark.parametrize("grouped", [False, True], ids=["levels", "grouping"])
@pytest.mark.parametrize(
    ("splitter", "unseen"), [("time series", "base"), ("rows in no fold", "error")]
)
def test_run_cv_checks_only_the_rows_its_folds_fit(grouped, splitter, unseen):
    """N sits only in the last 40 rows, outside x's levels A/B/C/D or its groups.

    No fold fits those rows: TimeSeriesSplit only tests on its last block, and
    the other folds leave the last 100 rows out altogether. Run CV refused N
    all the same, because it checked every CV row, though each fold fits and
    scores as the supplied result did.
    """
    from sklearn.model_selection import TimeSeriesSplit

    from superglm.editor.cv import StoredFolds, capture_cv_run, run_cv
    from superglm.features.grouping import collapse_levels

    rng = np.random.default_rng(3)
    n = 120
    x = rng.choice(["A", "B", "C", "D"], n).astype(object)
    x[-15:] = "N"
    power = rng.normal(size=n)
    X = pd.DataFrame({"power": power, "x": x})
    y = rng.poisson(np.exp(-0.3 + 0.1 * power)).astype(np.float64)
    train = (X.iloc[:80], y[:80])

    def declared():
        if grouped:
            grouping = collapse_levels(train[0]["x"], groups={"Other": ["C", "D"]})
            term = Categorical(base="first", grouping=grouping, unseen=unseen)
        else:
            term = Categorical(base="first", levels=["A", "B", "C", "D"], unseen=unseen)
        return SuperGLM(
            family="poisson", selection_penalty=0.0, features={"power": Numeric(), "x": term}
        )

    rows = np.arange(n)
    folds = (
        TimeSeriesSplit(2)
        if splitter == "time series"
        else StoredFolds(((rows[:50], rows[50:100]), (rows[50:100], rows[:50])))
    )
    supplied = cross_validate(declared(), X, y, cv=folds, scoring=("deviance",))
    session = EditorSession.from_model(
        declared().fit(*train), cv=supplied, cv_data=(X, y), train_data=train
    )

    run = run_cv(capture_cv_run(session), _Context())

    np.testing.assert_array_equal(
        run.result.fold_scores["deviance"], supplied.fold_scores["deviance"]
    )


@pytest.mark.parametrize(("fit_mode", "selection"), [("fit", "auto"), ("fit_reml", 0.0)])
def test_run_cv_and_final_fit_recalibrate_the_declared_penalties_after_a_refit(
    cv_frame, fit_mode, selection
):
    """A Refit that changes nothing leaves Run CV and Final fit as they were.

    The Refit's model declares the selection penalty and smoothing its own fit
    chose on all the training rows. Each fold and the Final fit choose them
    again on their own rows, as the opened model declares.
    """
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit

    X, y, w = cv_frame
    rows = (X.iloc[:84], y[:84])
    model = getattr(_model(selection), fit_mode)(*rows, sample_weight=w[:84])
    supplied = cross_validate(
        _model(selection),
        *rows,
        cv=KFold(2, shuffle=True, random_state=0),
        sample_weight=w[:84],
        fit_mode=fit_mode,
        scoring=("deviance", "gini", "nll"),
    )
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    before = run_final_fit(capture_final_fit(session), _Context()).model
    session.stage_structural("set_reference", "region", {"level": "A"})
    session.refit_pending()

    run = run_cv(capture_cv_run(session), _Context())
    after = run_final_fit(capture_final_fit(session), _Context()).model

    for name in ("deviance", "gini", "nll"):
        np.testing.assert_array_equal(run.result.fold_scores[name], supplied.fold_scores[name])
    assert after.selection_penalty_ == before.selection_penalty_
    np.testing.assert_array_equal(after.predict(X.iloc[102:]), before.predict(X.iloc[102:]))


def test_run_cv_and_final_fit_keep_a_selection_penalty_given_to_a_refit(cv_frame):
    """A ``lambda1`` passed to a Refit is what Run CV and Final fit use.

    The opened model declares ``selection_penalty="auto"``. A Refit given
    ``lambda1=0.05`` replaces that choice, and a later Refit without one keeps
    it, so every fold and the Final fit fit at 0.05 instead of calibrating.
    """
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit

    X, y, w = cv_frame
    rows = (X.iloc[:84], y[:84])
    folds = KFold(2, shuffle=True, random_state=0)
    scoring = ("deviance", "gini", "nll")
    model = _model("auto").fit(*rows, sample_weight=w[:84])
    supplied = cross_validate(
        _model("auto"), *rows, cv=folds, sample_weight=w[:84], scoring=scoring
    )
    fixed = cross_validate(_model(0.05), *rows, cv=folds, sample_weight=w[:84], scoring=scoring)
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    session.stage_structural("set_reference", "region", {"level": "A"})
    session.refit_pending(lambda1=0.05)
    session.stage_structural("set_reference", "region", {"level": "A"})
    session.refit_pending()

    run = run_cv(capture_cv_run(session), _Context())
    final = run_final_fit(capture_final_fit(session), _Context()).model

    for name in scoring:
        np.testing.assert_array_equal(run.result.fold_scores[name], fixed.fold_scores[name])
    assert final.selection_penalty_ == 0.05


def test_run_cv_and_final_fit_fit_after_a_refit_given_lambda2_none(cv_frame, cv_fit):
    """A Refit given lambda2=None fits with no smoothing penalty, 0.0, as its clone reads None.

    The Refit recorded None itself, so every fold and the Final fit were
    given lambda2=None and the spline's design build raised TypeError: Run
    CV stopped at fold 1, and Final fit failed as an internal editor error.
    """
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit

    model, supplied = cv_fit
    session = EditorSession.from_model(model, cv=supplied, **_splits(cv_frame))
    session.stage_structural("set_reference", "region", {"level": "B"})
    session.refit_pending(lambda2=None)

    run = run_cv(capture_cv_run(session), _Context())
    final = run_final_fit(capture_final_fit(session), _Context()).model

    assert (session.model.lambda2, final.lambda2) == (0.0, 0.0)
    assert np.isfinite(run.result.fold_scores["deviance"]).all()


@pytest.mark.parametrize("given", ["collapse", "ungroup"])
def test_an_ungroup_that_restores_the_opened_structure_keeps_a_selection_penalty_given(
    cv_frame, given
):
    """``lambda1=0.05`` is given to the collapse of B and C, or to the ungroup that undoes it.

    The ungroup removes the last group, and the fit from before the collapse
    has that structure, so it was reused. But that fit is the opened one,
    calibrated by "auto": the 0.05 was dropped from the in-force model, and
    Final fit calibrated again.
    """
    from superglm.editor.cv import capture_final_fit, run_final_fit
    from superglm.editor.refit import EXPLICIT_PENALTY_ATTRIBUTE

    X, y, w = cv_frame
    model = _model("auto").fit(X.iloc[:84], y[:84], sample_weight=w[:84])
    assert model.selection_penalty_ != 0.05
    session = EditorSession.from_model(model, **_splits(cv_frame))
    penalty = {"lambda1": 0.05}
    session.select_levels("region", ["B", "C"])
    session.replace_with_collapsed_levels(
        "region", method="fit", **(penalty if given == "collapse" else {})
    )
    session.select_levels("region", ["B", "C"])
    session.replace_with_ungrouped_levels(
        "region", method="fit", **(penalty if given == "ungroup" else {})
    )
    final = run_final_fit(capture_final_fit(session), _Context()).model

    assert session.model._specs["region"]._grouping is None
    assert getattr(session.model, EXPLICIT_PENALTY_ATTRIBUTE, {}) == penalty
    assert session.model.selection_penalty_ == final.selection_penalty_ == 0.05


def test_run_cv_and_final_fit_estimate_a_declared_auto_theta_again_after_a_refit(cv_frame):
    """A Refit that changes nothing leaves an NB2 ``theta="auto"`` estimated per fold.

    The Refit's model declares the theta its own fit estimated on all the
    training rows. Each fold and the Final fit estimate it again on their own
    rows, as the opened model declares.
    """
    from superglm.distributions import NegativeBinomial
    from superglm.editor.cv import capture_cv_run, capture_final_fit, run_cv, run_final_fit

    X, _, w = cv_frame
    rng = np.random.default_rng(20261004)
    mu = np.exp(0.2 + 0.4 * (X["region"] == "B").to_numpy() + 0.2 * X["power"].to_numpy())
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mu)).astype(np.float64)
    rows = (X.iloc[:84], y[:84])

    def declared():
        features = {"power": Numeric(), "region": Categorical(base="first")}
        return SuperGLM(
            family=NegativeBinomial(theta="auto"), selection_penalty=0.0, features=features
        )

    model = declared().fit(*rows, sample_weight=w[:84])
    supplied = cross_validate(
        declared(),
        *rows,
        cv=KFold(2, shuffle=True, random_state=0),
        sample_weight=w[:84],
        scoring=("deviance", "gini", "nll"),
    )
    session = EditorSession.from_model(model, cv=supplied, **_splits((X, y, w)))
    before = run_final_fit(capture_final_fit(session), _Context()).model
    session.stage_structural("set_reference", "region", {"level": "A"})
    session.refit_pending()

    run = run_cv(capture_cv_run(session), _Context())
    after = run_final_fit(capture_final_fit(session), _Context()).model

    for name in ("deviance", "gini", "nll"):
        np.testing.assert_array_equal(run.result.fold_scores[name], supplied.fold_scores[name])
    # The Final fit's rows are the training and validation rows, not the
    # training rows the Refit estimated its theta on.
    assert after.theta_ == before.theta_ != model.theta_
    np.testing.assert_array_equal(after.predict(X.iloc[102:]), before.predict(X.iloc[102:]))


def test_run_cv_takes_the_recorded_fit_method_and_the_supplied_scorers(cv_frame, cv_fit):
    from superglm.editor.cv import NO_FIT_MODE, capture_cv_run, capture_cv_view, cv_tab_payload

    X, y, w = cv_frame
    model, supplied = cv_fit
    reml = _model().fit_reml(X.iloc[:84], y[:84], sample_weight=w[:84])
    scores = supplied.fold_scores
    deviance_only = dataclasses.replace(supplied, fold_scores=scores.drop(columns=["gini", "nll"]))
    no_builtins = dataclasses.replace(
        supplied, fold_scores=scores.drop(columns=["deviance", "gini", "nll"])
    )
    # A result made before cross_validate recorded its fit method.
    older = dataclasses.replace(supplied, fit_mode=None)

    def session(fitted, result):
        return EditorSession.from_model(fitted, cv=result, **_splits(cv_frame))

    def plan(fitted, result):
        return capture_cv_run(session(fitted, result))

    def note(fitted, result):
        view = capture_cv_view(session(fitted, result), run=None, final_fit=None)
        return cv_tab_payload(view, jobs={})["run_cv"]["note"]

    assert supplied.fit_mode == "fit"
    assert plan(model, supplied).fit_mode == "fit"
    assert plan(reml, supplied).fit_mode == "fit"
    assert (plan(reml, older).fit_mode, note(reml, older)) == (
        "fit_reml",
        NO_FIT_MODE.format(method="fit_reml"),
    )
    assert note(reml, supplied) is None
    assert plan(model, deviance_only).scoring == ("deviance",)
    assert plan(model, no_builtins).scoring == ("deviance", "gini", "nll")


def test_run_cv_refuses_scores_a_callable_made_under_a_built_in_name(cv_frame, cv_fit):
    """The supplied deviance is a callable named deviance, and gini a key a callable returned.

    Run CV computed the built-in scorers under those names, so the tab
    compared unlike numbers as if structure and edits made the difference.
    A result made before cross_validate recorded its built-in scorers is
    replayed by name, and the tab says so.
    """
    from superglm.editor.cv import (
        NO_SCORERS,
        OTHER_SCORERS,
        capture_cv_view,
        cv_tab_payload,
        run_cv_reason,
    )

    X, y, w = cv_frame
    model, supplied = cv_fit

    def deviance(model, X, y, *, sample_weight=None, offset=None):
        return float(np.mean(np.abs(y - model.predict(X, offset=offset))))

    def ranking(model, X, y, *, sample_weight=None, offset=None):
        return {"gini": 0.5}

    custom = cross_validate(
        _model(),
        X.iloc[:84],
        y[:84],
        cv=KFold(2, shuffle=True, random_state=0),
        sample_weight=w[:84],
        scoring=(deviance, "nll", ranking),
    )
    older = dataclasses.replace(supplied, builtin_scores=None)

    assert (supplied.builtin_scores, custom.builtin_scores) == (
        ("deviance", "gini", "nll"),
        ("nll",),
    )
    session = EditorSession.from_model(model, cv=custom, **_splits(cv_frame))
    assert run_cv_reason(session) == OTHER_SCORERS.format(names=["deviance", "gini"])
    view = capture_cv_view(
        EditorSession.from_model(model, cv=older, **_splits(cv_frame)), run=None, final_fit=None
    )
    assert cv_tab_payload(view, jobs={})["run_cv"]["note"] == NO_SCORERS.format(
        names=["deviance", "gini", "nll"]
    )


def test_run_cv_on_a_reml_model_replays_a_result_fitted_with_fit(cv_frame, cv_fit, fit_rows):
    """The supplied folds were fitted with fit, the default; the opened model with fit_reml.

    Run CV took the opened model's method, so with nothing edited its scores
    differed from the supplied ones with no reason shown. It replays the
    folds with the recorded method: the same folds, structure and scorers
    give the same numbers.
    """
    from superglm.editor.cv import capture_cv_run, run_cv

    X, y, w = cv_frame
    _fitted, supplied = cv_fit
    reml = _model().fit_reml(X.iloc[:84], y[:84], sample_weight=w[:84])
    session = EditorSession.from_model(reml, cv=supplied, **_splits(cv_frame))

    run = run_cv(capture_cv_run(session), _Context())

    for name in ("deviance", "gini", "nll"):
        np.testing.assert_array_equal(run.result.fold_scores[name], supplied.fold_scores[name])
    assert run.result.fit_mode == "fit"


def test_run_cv_replays_the_recorded_warm_start_and_fit_kwargs(cv_frame):
    """A result made with ``warm_start=False`` and ``fit_kwargs`` is replayed with both.

    Run CV replayed the method, splitter and scorers but neither of these,
    so it fitted the folds at the defaults (``warm_start=True``, no
    ``fit_kwargs``) and the difference read as the edits'. 7ed61b05 recorded
    neither; with the record kept and the replay dropped, the run's result
    reads ``(True, {})``. With nothing edited the run now gives the supplied
    numbers. A result that records neither predates both and was fitted
    cold, with no extra arguments, so it is replayed that way.
    """
    from superglm.editor.cv import capture_cv_run, run_cv

    X, y, w = cv_frame
    train = slice(0, 84)
    reml = _model().fit_reml(X.iloc[train], y[train], sample_weight=w[train])
    supplied = cross_validate(
        _model(),
        X.iloc[train],
        y[train],
        cv=KFold(2, shuffle=True, random_state=0),
        sample_weight=w[train],
        fit_mode="fit_reml",
        scoring=("deviance", "gini", "nll"),
        warm_start=False,
        fit_kwargs={"max_reml_iter": 4},
    )
    assert (supplied.warm_start, supplied.fit_kwargs) == (False, {"max_reml_iter": 4})
    session = EditorSession.from_model(reml, cv=supplied, **_splits(cv_frame))

    plan = capture_cv_run(session)
    run = run_cv(plan, _Context())

    assert (plan.warm_start, plan.fit_kwargs) == (False, {"max_reml_iter": 4})
    assert (run.result.warm_start, run.result.fit_kwargs) == (False, {"max_reml_iter": 4})
    assert run.result.fold_scores["warm_started"].tolist() == [False, False]
    for name in ("deviance", "gini", "nll"):
        np.testing.assert_array_equal(run.result.fold_scores[name], supplied.fold_scores[name])
    older = dataclasses.replace(supplied, warm_start=None, fit_kwargs=None)
    plan = capture_cv_run(EditorSession.from_model(reml, cv=older, **_splits(cv_frame)))
    assert (plan.warm_start, plan.fit_kwargs) == (False, {})


@pytest.mark.filterwarnings(_EXPECTED_PIN)
def test_run_cv_scores_every_fold_when_one_fold_never_trained_on_a_level(rare_level):
    """Run CV on rows where region D sits in the first fold's test rows only.

    cross_validate's shared universe gives that fold D with no training
    rows, so it holds D pinned. The edit, which moves D too, still lands on
    the rest of that fold's region: every fold scores, and the first fold's
    region curve has a gap at D instead of a value.
    """
    from superglm.editor.cv import capture_cv_run, run_cv

    X_rows, y_rows, w_rows, supplied, model = rare_level
    session = EditorSession.from_model(model, cv=supplied, train_data=(X_rows, y_rows, w_rows))
    session.select_levels("region", ["C", "D"])
    session.shift("region", 0.1)
    assert session.cv_check.reason is None

    run = run_cv(capture_cv_run(session), _Context())

    for name in ("deviance", "gini", "nll"):
        assert np.all(np.isfinite(run.result.fold_scores[name]))
    region = next(item for item in run.terms if item["name"] == "region")
    assert region["levels"] == ["A", "B", "C", "D"]
    folds = {fold["label"]: np.asarray(fold["values"]) for fold in region["folds"]}
    assert list(folds) == ["Fold 1", "Fold 2", "Fold 3"]
    assert np.isnan(folds["Fold 1"][3])
    assert not np.isnan(folds["Fold 2"]).any() and not np.isnan(folds["Fold 3"]).any()
    # Each fold carries the edit wherever it has a value, up to about
    # 17u max(1, |log|) + 4u relative, as in the Run CV job test.
    for values in folds.values():
        valued = ~np.isnan(values)
        np.testing.assert_allclose(values[valued], region["edited"][valued], rtol=64 * _U)


# ── The tab in the app ───────────────────────────────────────────


def test_app_has_an_assess_tab_and_a_final_fit_export():
    from pathlib import Path

    import superglm.editor

    root = Path(superglm.editor.__file__).parent / "app"
    html = (root / "index.html").read_text()

    assert 'id="assessTab"' in html and 'data-view="assess"' in html
    for gone in ("validationTab", "cvTab", "finalTab", "diagnoseTab"):
        assert f'id="{gone}"' not in html
    assert '<link rel="stylesheet" href="/assets/styles/assess.css">' in html
    assert 'id="exportFinalFit" type="radio" name="exportFormat" value="final"' in html
    assert '<link rel="stylesheet" href="/assets/styles/cv.css">' in html


@pytest.mark.parametrize("text", [FINAL_NOT_RUN, LSS_UNAVAILABLE["metrics"], _NO_LSS_FOLD_PLOT])
def test_messages_name_the_assess_entry_not_a_tab(text):
    assert "under Assess" in text and " tab" not in text


def test_cv_report_folds_carry_their_own_fold_number(cv_frame, cv_fit):
    """A term's fold curves name their fold, so a fold missing from a term
    keeps its colour and its place in the tab's charts."""
    from superglm.editor.cv import capture_cv_view, cv_tab_payload

    model, supplied = cv_fit
    estimators = list(supplied.estimators)
    estimators[1] = None
    session = EditorSession.from_model(
        model, cv=dataclasses.replace(supplied, estimators=estimators), **_splits(cv_frame)
    )

    view = capture_cv_view(session, run=None, final_fit=None)
    terms = cv_tab_payload(view, jobs={})["relativities"]["terms"]

    assert {item["name"] for item in terms} == {"age", "region"}
    for item in terms:
        assert [(fold["fold"], fold["label"]) for fold in item["folds"]] == [
            (0, "Fold 1"),
            (2, "Fold 3"),
        ]
