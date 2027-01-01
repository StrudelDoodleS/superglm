"""``cross_validate`` on a SuperLSS whose rows are censored or truncated."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import stats
from sklearn.model_selection import GroupKFold, KFold

import superglm as sg
from superglm import GammaLS, PoissonLS, SuperLSS, cat, cross_validate, s
from superglm.distributional.weights import LikelihoodWeightError

N = 600
FOLDS = KFold(3, shuffle=True, random_state=2)
LAMBDAS = {"mean:x#wiggle": 1.0}


def _model(shift=None) -> SuperLSS:
    family = GammaLS()
    mean = family.mean(s("x", kind="cr", k=5), cat("group", base="a"), offset=shift)
    return SuperLSS(family, mean, family.scale(), weight_semantics="frequency")


@pytest.fixture(scope="module")
def rows():
    """Amounts with their row's own limits: seen inside ``(low, high]``, capped at either end."""
    rng = np.random.default_rng(5)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, N), "group": rng.choice(list("ab"), N)})
    shift = rng.normal(0.0, 0.2, N)
    y = rng.gamma(4.0, np.exp(1.0 + X["x"] + shift) / 4.0)
    low, high = rng.uniform(0.5, 2.0, N), rng.uniform(6.0, 12.0, N)
    return X, y, shift, low, high, rng.integers(1, 4, N).astype(float)


def _seen(y, low, high, kind):
    """The rows a recorder of ``kind`` keeps, what it writes down and the bounds it knows."""
    rows = np.arange(len(y))
    if kind == "right-censored":
        return rows, np.minimum(y, high), {"censored": y > high}
    if kind == "left-censored":
        return rows, np.maximum(y, low), {"censored": np.where(y <= low, "left", "none")}
    kept = rows[y > low]
    if kind == "truncated":
        kept = kept[y[kept] <= high[kept]]
        return kept, y[kept], {"truncation": (low[kept], high[kept])}
    return (
        kept,
        np.minimum(y, high)[kept],
        {"truncation": (low[kept], None), "censored": (y > high)[kept]},
    )


def _at(bounds, rows):
    """The bounds of ``rows``, taken by hand."""
    taken = {}
    if "truncation" in bounds:
        taken["truncation"] = tuple(None if b is None else b[rows] for b in bounds["truncation"])
    if "censored" in bounds:
        taken["censored"] = bounds["censored"][rows]
    return taken


def _scipy_log_score(parameters, y, bounds):
    """``-log`` of the probability of what was seen of each gamma row, written out with SciPy."""
    mean, cv = parameters["mean"].to_numpy(), parameters["scale"].to_numpy()
    law = stats.gamma(1.0 / cv**2, scale=mean * cv**2)
    low, high = bounds.get("truncation", (None, None))
    low, high = (0.0 if low is None else low), (np.inf if high is None else high)
    side = np.asarray(bounds.get("censored", np.zeros(len(y), bool)))
    above, below = (side, np.zeros(len(y), bool)) if side.dtype == bool else (False, side == "left")
    seen = np.select(
        [above, below], [law.cdf(high) - law.cdf(y), law.cdf(y) - law.cdf(low)], law.pdf(y)
    )
    return np.log(law.cdf(high) - law.cdf(low)) - np.log(seen)


@pytest.mark.parametrize("kind", ["right-censored", "left-censored", "truncated", "both"])
def test_every_fold_is_the_one_fitted_and_scored_by_hand(rows, kind):
    """Each fold equals ``fit`` on its training rows and ``scores`` on its held-out rows under
    their own bounds, with frequency weights and an offset, and SciPy's probability of what was
    seen gives the same number; the pooled score is the total log score over the total count."""
    X, y, shift, low, high, counts = rows
    kept, seen, bounds = _seen(y, low, high, kind)
    X, shift, counts = X.iloc[kept].reset_index(drop=True), shift[kept], counts[kept]
    result = cross_validate(
        _model(shift),
        X,
        seen,
        cv=FOLDS,
        sample_weight=counts,
        fit_kwargs={"lambdas": LAMBDAS},
        error_score="raise",
        return_oof=True,
        return_estimators=True,
        **bounds,
    )
    assert result.builtin_scores == ("nll",)
    total = 0.0
    for fold, (train, test) in enumerate(result.fold_indices):
        model = _model(shift[train]).fit(
            X.iloc[train], seen[train], counts[train], lambdas=LAMBDAS, **_at(bounds, train)
        )
        own = {"mean": shift[test]}
        scores = model.scores(
            X.iloc[test],
            seen[test],
            which=("log",),
            sample_weight=counts[test],
            offsets=own,
            **_at(bounds, test),
        )["log"]
        total += scores.sum()
        row = result.fold_scores.loc[fold]
        assert row["nll"] == pytest.approx(scores.sum() / counts[test].sum(), rel=1e-12)
        assert row["converged"]
        parameters = model.predict_parameters(X.iloc[test], offsets=own)
        by_scipy = counts[test] * _scipy_log_score(parameters, seen[test], _at(bounds, test))
        assert row["nll"] == pytest.approx(by_scipy.sum() / counts[test].sum(), rel=1e-9)
        mean = model.predict(X.iloc[test], offsets=own)
        np.testing.assert_allclose(result.oof_predictions[test], mean, rtol=1e-12)
        state = result.estimators[fold]._require_fitted().fit_state
        given = model._require_fitted().fit_state
        assert state.censored_row_count == given.censored_row_count
        assert state.truncated_row_count == given.truncated_row_count
        assert state.censored_row_count + state.truncated_row_count > 0
    assert result.pooled_scores["nll"] == pytest.approx(total / counts.sum(), rel=1e-12)


def _cv(rows, model=None, **given):
    """Right-censored rows at their own limits, unless ``given`` says otherwise."""
    X, y, _shift, _low, high, _counts = rows
    given = {"cv": FOLDS, "fit_kwargs": {"lambdas": LAMBDAS}, "error_score": "raise", **given}
    seen = given.pop("y", np.minimum(y, high))
    return cross_validate(model or _model(), given.pop("X", X), seen, **given)


def test_bounds_that_leave_every_row_complete_change_nothing(rows):
    """Open bounds are no bounds, so every built-in score and the fingerprint are today's to the
    last bit; a limit flagged only on rows of weight zero is open too."""
    _X, y, *_ = rows
    counts = np.ones(N)
    counts[:40] = 0.0
    wild = np.where(counts == 0.0, "no flag", "none")
    plain = _cv(rows, y=y, sample_weight=counts)
    assert plain.builtin_scores == ("nll", "crps", "gini", "actual_expected")
    for given in (
        {"truncation": (None, None)},
        {"truncation": (-np.inf, np.full(N, np.inf)), "censored": False},
        {"censored": wild},
    ):
        result = _cv(rows, y=y, sample_weight=counts, **given)
        columns = list(plain.builtin_scores)
        assert result.fold_scores[columns].equals(plain.fold_scores[columns])
        assert result.pooled_scores == plain.pooled_scores
        assert result.data_fingerprint == plain.data_fingerprint


def test_a_window_nothing_lies_near_gives_the_complete_score_to_the_last_bit(rows):
    """A window that starts at the edge of the amounts' range cuts nothing off, so ``"nll"`` is
    the complete rows' number."""
    _X, y, *_ = rows
    plain = _cv(rows, y=y, scoring="nll")
    windowed = _cv(rows, y=y, scoring="nll", truncation=(0.0, None))
    assert windowed.fold_scores["nll"].equals(plain.fold_scores["nll"])
    assert windowed.pooled_scores == plain.pooled_scores


@pytest.mark.parametrize("given", ["scalar", "series", "polars", "list", "walk-forward", "groups"])
def test_each_row_keeps_its_own_bounds_however_they_are_given(rows, given):
    """Bounds are read by position, as ``fit`` reads them, whatever holds them and whatever draws
    the folds."""
    X, y, _shift, _low, high, _counts = rows
    limit = np.full(N, 8.0) if given == "scalar" else high
    capped, seen = y > limit, np.minimum(y, limit)
    extra = {}
    if given in ("walk-forward", "groups"):
        extra["groups"] = np.random.default_rng(1).integers(0, 12, N)
        extra["cv"] = sg.WalkForward(test=3, train=5) if given == "walk-forward" else GroupKFold(3)
    top = np.where(capped, np.inf, limit + 1.0)  # a window no row's amount lies outside
    bounds = {"truncation": (None, top), "censored": capped}
    given_as = {
        "scalar": {"truncation": (0.001, None), "censored": capped},
        "series": {
            "truncation": (None, pd.Series(top, index=np.arange(N)[::-1])),
            "censored": pd.Series(capped, index=np.arange(N)[::-1]),
        },
        "polars": {"truncation": (None, pl.Series(top)), "censored": pl.Series(capped)},
        "list": {
            "truncation": [None, list(top)],
            "censored": ["right" if flag else False for flag in capped],
        },
    }.get(given, bounds)
    if given == "scalar":
        bounds = {"truncation": (np.full(N, 0.001), np.full(N, np.inf)), "censored": capped}
    result = _cv(rows, y=seen, **extra, **given_as)
    for fold, (train, test) in enumerate(result.fold_indices):
        model = _model().fit(X.iloc[train], seen[train], lambdas=LAMBDAS, **_at(bounds, train))
        log = model.scores(X.iloc[test], seen[test], which=("log",), **_at(bounds, test))["log"]
        assert result.fold_scores.loc[fold, "nll"] == pytest.approx(log.mean(), rel=1e-12)


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"censored": np.zeros(3, bool)}, r"censored= has shape \(3,\) for 600 rows"),
        ({"truncation": (np.zeros(3), None)}, r"truncation lower bound must be .*\(600 rows\)"),
        ({"censored": [None] + [False] * (N - 1)}, "censored= is missing .* first at input row 0"),
        ({"truncation": (None, 1.0)}, "outside the truncation bounds"),
        ({"censored": True, "scoring": "crps"}, r"\['crps'\] cannot score truncated or censored"),
        (
            {"censored": True, "scoring": ("nll", "gini", "actual_expected")},
            r"\['gini', 'actual_expected'\] cannot score truncated or censored",
        ),
        (
            {"fit_kwargs": {"lambdas": LAMBDAS, "censored": True}},
            r"cannot set \['censored'\].*pass truncation= and censored= as its own",
        ),
        ({"censored": True, "model": "poisson"}, "PoissonLS does not fit truncated or censored"),
        ({"censored": True, "model": "glm"}, "SuperGLM reads every row as complete"),
        ({"fit_kwargs": {"censored": True}, "model": "glm"}, "SuperGLM reads every row"),
        ({"censored": True, "model": "splice"}, r"splice\.scores\(X, y, which=\('log',\)"),
        ({"model": "fitted"}, "fitted with 0 truncated and .* censored rows.*pass truncation="),
    ],
)
def test_what_cannot_be_read_is_refused_before_any_fold(rows, given, message, monkeypatch):
    X, y, _shift, _low, high, _counts = rows
    given, counts = dict(given), PoissonLS()
    models = {
        "poisson": SuperLSS(counts, counts.mean(s("x", k=5))),
        "glm": sg.SuperGLM(family="gamma", terms=[s("x")]),
        "splice": sg.Splice(sg.LogNormalLS(), threshold=6.0),
    }
    if given.get("model") == "fitted":
        models["fitted"] = _model().fit(X, np.minimum(y, high), lambdas=1.0, censored=y > high)
    model = models.get(given.pop("model", None))
    for kind in (SuperLSS, sg.SuperGLM):
        monkeypatch.setattr(kind, "fit", lambda *a, **k: pytest.fail("a fold was fitted"))
    with pytest.raises((ValueError, LikelihoodWeightError), match=message):
        _cv(rows, model, **given)


def test_a_model_fitted_on_censored_rows_is_cross_validated_under_their_bounds(rows):
    """A fitted model's folds are its declaration's, and ``truncation=(None, None)`` says the
    rows are complete."""
    X, y, _shift, _low, high, _counts = rows
    seen, capped = np.minimum(y, high), y > high
    fitted = _model().fit(X, seen, lambdas=LAMBDAS, censored=capped)
    assert _cv(rows, fitted, censored=capped).pooled_scores == (
        _cv(rows, censored=capped).pooled_scores
    )
    complete = _cv(rows, fitted, y=y, truncation=(None, None))
    assert complete.pooled_scores == _cv(rows, y=y).pooled_scores
    assert fitted._require_fitted().fit_state.censored_row_count == int(capped.sum())


def test_a_callable_reads_its_rows_limits_from_the_frame(rows):
    """A callable gets the model, rows, response, weights and offsets it gets for complete rows,
    so a limit kept as a column no term reads reaches ``model.scores``."""
    X, y, _shift, _low, high, _counts = rows
    capped = y > high

    def own(model, X, y, *, sample_weight, offset):
        return model.scores(X, y, which=("log",), censored=X["capped"])["log"].mean()

    result = _cv(rows, X=X.assign(capped=capped), censored=capped, scoring=("nll", own))
    assert result.builtin_scores == ("nll",)
    np.testing.assert_allclose(result.fold_scores["own"], result.fold_scores["nll"], rtol=1e-12)


def test_a_fold_that_cannot_be_fitted_keeps_error_score(rows):
    """Rows all censored on one side fail their own fold only."""
    _X, y, _shift, _low, high, _counts = rows
    order = np.argsort(y > high)
    folds = [(np.arange(N)[:0], order), (order[: N // 2], order[N // 2 :])]
    cv = type("Stored", (), {"split": lambda self, *a: iter(folds)})()
    result = _cv(rows, cv=cv, censored=y > high, error_score=-1.0)
    assert result.fold_scores["nll"][0] == -1.0
    assert np.isfinite(result.fold_scores["nll"][1]) and result.fold_scores["converged"][1]


def test_censored_rows_never_pass_for_complete_ones(rows):
    """The fingerprint tells censored rows from the same amounts read as complete, and one limit
    from another."""
    _X, y, _shift, _low, high, _counts = rows
    capped = y > high
    found = [
        _cv(rows, **bounds).data_fingerprint
        for bounds in ({}, {"censored": capped}, {"truncation": (None, 99.0), "censored": capped})
    ]
    assert len(set(found)) == 3
