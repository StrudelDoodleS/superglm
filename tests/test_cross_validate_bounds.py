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
from superglm.distributional.solver import solver
from superglm.distributional.weights import LikelihoodWeightError
from superglm.editor.cv import BOUNDED_ROWS, check_cv_data
from superglm.editor.evaluation import EvaluationDataset

N = 600
FOLDS = KFold(3, shuffle=True, random_state=2)
LAMBDAS = {"mean:x#wiggle": 1.0}


def _model(shift=None, **options) -> SuperLSS:
    family = GammaLS()
    mean = family.mean(s("x", kind="cr", k=5), cat("group", base="a"), offset=shift)
    return SuperLSS(family, mean, family.scale(), weight_semantics="frequency", **options)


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


@pytest.fixture(scope="module")
def censored(rows):
    """Cross-validated right-censored gamma folds shared by comparison tests."""
    return _cv(rows, censored=rows[1] > rows[4])


def _never_fitted(monkeypatch):
    for kind in (SuperLSS, sg.SuperGLM):
        monkeypatch.setattr(kind, "fit", lambda *a, **k: pytest.fail("a fold was fitted"))


def _stored(*folds):
    """Return a splitter yielding the given ``(train, test)`` index pairs."""
    return type("Stored", (), {"split": lambda self, *a: iter(folds)})()


def test_bounds_that_cut_nothing_off_change_nothing(rows):
    """Pin that open bounds, a zero lower bound on gamma, and flags on zero-weight rows match
    complete rows to the last bit, preventing lost built-in scores or altered fingerprints."""
    _X, y, *_ = rows
    counts = np.ones(N)
    counts[:40] = 0.0
    wild = np.where(counts == 0.0, "no flag", "none")
    plain = _cv(rows, y=y, sample_weight=counts)
    assert plain.builtin_scores == ("nll", "crps", "gini", "actual_expected")
    for given in (
        {"truncation": (None, None)},
        {"truncation": (0.0, None)},
        {"truncation": (-np.inf, np.full(N, np.inf)), "censored": False},
        {"censored": wild},
    ):
        result = _cv(rows, y=y, sample_weight=counts, **given)
        columns = list(plain.builtin_scores)
        assert result.fold_scores[columns].equals(plain.fold_scores[columns])
        assert result.pooled_scores == plain.pooled_scores
        assert result.data_fingerprint == plain.data_fingerprint


@pytest.mark.parametrize("family", [sg.NegativeBinomialLS(), sg.TweedieLSS()])
def test_a_window_from_zero_binds_a_family_with_a_mass_at_zero(rows, family):
    """Pin that ``(0, None)`` binds families with a point mass at zero while ``(-1, None)`` does
    not, so zero-excluded counts are not scored as complete and redundant limits stay inactive."""
    model, y = SuperLSS(family, mean=[]), np.ceil(rows[1])
    plain = _cv(rows, model, y=y, fit_kwargs={})
    below = _cv(rows, model, y=y, fit_kwargs={}, truncation=(-1.0, None))
    assert below.pooled_scores == plain.pooled_scores
    assert below.data_fingerprint == plain.data_fingerprint and not below.bounded
    above = _cv(rows, model, y=y, fit_kwargs={}, truncation=(0.0, None), error_score=np.nan)
    assert above.bounded and above.builtin_scores == ("nll",)
    assert above.data_fingerprint != plain.data_fingerprint


def test_bounds_are_read_by_position_whatever_holds_them(rows):
    """Pin positional reading for reindexed pandas Series, Polars Series, label lists and scalars
    against NumPy arrays, preventing row misalignment or type-dependent fold scores."""
    _X, y, _shift, _low, high, _counts = rows
    capped, back = y > high, np.arange(N)[::-1]
    top = np.where(capped, np.inf, high + 1.0)  # a window no row's amount lies outside

    def nll(window, flags):
        return _cv(rows, truncation=window, censored=flags).fold_scores["nll"]

    arrays = nll((None, top), capped)
    series = pd.Series(top, index=back), pd.Series(capped, index=back)
    assert nll((None, series[0]), series[1]).equals(arrays)
    assert nll((None, pl.Series(top)), pl.Series(capped)).equals(arrays)
    labels = ["right" if flag else False for flag in capped]
    assert nll([None, list(top)], labels).equals(arrays)
    repeated = np.full(N, 0.001), np.full(N, np.inf)
    assert nll((0.001, None), capped).equals(nll(repeated, capped))


@pytest.mark.parametrize("cv", [sg.WalkForward(test=3, train=5), GroupKFold(3)])
def test_each_row_keeps_its_own_bounds_whatever_draws_the_folds(rows, cv):
    X, y, _shift, _low, high, _counts = rows
    capped, seen = y > high, np.minimum(y, high)
    groups = np.random.default_rng(1).integers(0, 12, N)
    result = _cv(rows, cv=cv, groups=groups, censored=capped)
    for fold, (train, test) in enumerate(result.fold_indices):
        model = _model().fit(X.iloc[train], seen[train], lambdas=LAMBDAS, censored=capped[train])
        log = model.scores(X.iloc[test], seen[test], which=("log",), censored=capped[test])["log"]
        assert result.fold_scores.loc[fold, "nll"] == pytest.approx(log.mean(), rel=1e-12)


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"censored": np.zeros(3, bool)}, r"censored= has shape \(3,\) for 600 rows"),
        ({"truncation": (np.zeros(3), None)}, r"truncation lower bound must be .*\(600 rows\)"),
        ({"censored": [None] + [False] * (N - 1)}, "censored= is missing .* first at input row 0"),
        ({"truncation": (None, 1.0)}, "outside the truncation bounds"),
        ({"censored": True, "scoring": "crps"}, "'crps' cannot score truncated or censored"),
        (
            {"censored": True, "scoring": ("nll", "actual_expected")},
            "'actual_expected' cannot score truncated or censored",
        ),
        (
            {"censored": True, "scoring": "gini", "model": "median"},
            "'gini' cannot .* scoring='nll'",
        ),
        (
            {"fit_kwargs": {"lambdas": LAMBDAS, "censored": True}},
            r"cannot set \['censored'\].* slices truncation and censored per fold",
        ),
        ({"censored": True, "model": "poisson"}, "PoissonLS does not fit truncated or censored"),
        ({"censored": np.ones(N, int), "model": "poisson"}, "do not say which rows are censored"),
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
        "median": SuperLSS(sg.BoxCoxTLSS(), location=[s("x", k=5)]),
        "glm": sg.SuperGLM(family="gamma", terms=[s("x")]),
        "splice": sg.Splice(sg.LogNormalLS(), threshold=6.0),
    }
    if given.get("model") == "fitted":
        models["fitted"] = _model().fit(X, np.minimum(y, high), lambdas=1.0, censored=y > high)
    model = models.get(given.pop("model", None))
    _never_fitted(monkeypatch)
    with pytest.raises((ValueError, TypeError, LikelihoodWeightError), match=message):
        _cv(rows, model, **given)


def test_a_family_of_several_responses_is_told_that_bounds_are_not_for_it(monkeypatch):
    """Pin that vector families refuse bounds before any fold in ``fit``'s vector-response wording,
    rather than failing with an unclear shape error."""
    law = sg.MultinomialLSS(("a", "b", "c"))
    model = SuperLSS(law, **{law.parameters[0].name: [s("x", k=5)]})
    X, y = pd.DataFrame({"x": np.linspace(0.0, 1.0, 60)}), np.tile(list("abc"), 20)
    _never_fitted(monkeypatch)
    with pytest.raises(LikelihoodWeightError, match="do not apply to vector responses"):
        sg.cross_validate(model, X, y, cv=FOLDS, censored=True)


def test_a_limit_below_every_count_bounds_no_fold():
    """Pin that a negative lower truncation bound on counts is cleared before fold fits, so a
    Fisher-curvature fold training only on those rows does not fail and drop out of the pool."""
    row = np.arange(240)
    y = np.random.default_rng(42).negative_binomial(3, 0.5, 240)
    capped = (row >= 180) & (y > 4)
    model = SuperLSS(sg.NegativeBinomialLS(), mean=[], coefficient_curvature="fisher")
    below, none = (
        sg.cross_validate(
            model,
            pd.DataFrame({"row": row}),
            np.where(capped, 4, y),
            cv=sg.WalkForward(train=6, test=3, expanding=False),
            groups=row // 20,
            fit_mode="fit",
            truncation=(np.where(row < 40, limit, -np.inf), None),
            censored=capped,
        )
        for limit in (-1.0, -np.inf)
    )
    assert np.isfinite(below.fold_scores["nll"]).all()
    assert below.pooled_scores == none.pooled_scores


class _Shuffled:
    """Holdout splitter that shuffles one index array in place and yields views of it."""

    def split(self, X, y=None, groups=None):
        order, rng = np.arange(len(X)), np.random.default_rng(1)
        for _ in range(3):
            rng.shuffle(order)
            yield order[: N // 2], order[N // 2 :]


def test_a_splitter_that_reuses_its_array_keeps_its_folds(rows):
    """Pin that materialising splits for bounded preflight copies each fold's indices, so a
    splitter reusing one buffer does not overwrite earlier folds with the last."""
    _X, y, _shift, _low, high, _counts = rows
    given = {"y": np.minimum(y, high), "censored": y > high}
    found = _cv(rows, **given, cv=_Shuffled())
    folds = [(np.array(train), np.array(test)) for train, test in _Shuffled().split(np.zeros(N))]
    for (_, test), (_, wanted) in zip(found.fold_indices, folds, strict=True):
        np.testing.assert_array_equal(test, wanted)


def test_a_missing_response_of_weight_0_is_not_read(rows):
    """Pin that ``pd.NA`` in a zero-weight row is ignored as in ``fit``, preventing a ``TypeError``
    when checking bounds over nullable response series."""
    _X, y, _shift, _low, high, _counts = rows
    seen, weight = pd.Series(np.minimum(y, high), dtype="Float64"), np.ones(N)
    given = {
        "censored": y > high,
        "cv": sg.WalkForward(test=3, train=5),
        "groups": np.arange(N) // 50,
    }
    weight[3] = 0.0
    whole = _cv(rows, y=seen.copy(), sample_weight=weight, **given)
    seen[3] = pd.NA
    missing = _cv(rows, y=seen, sample_weight=weight, **given)
    assert missing.pooled_scores == whole.pooled_scores


@pytest.mark.parametrize("family", [GammaLS(), sg.NegativeBinomialLS()])
def test_an_impossible_row_is_named_by_its_place_in_the_table(rows, family, monkeypatch):
    """Pin that zero-probability bounded rows raise before any fit with their input row index,
    preventing ``error_score`` from dropping one fold and silently pooling the rest."""
    at = np.arange(N) == 509
    y, given = np.where(at, 0.0, rows[1]), {"censored": np.where(at, "left", "none")}
    if not isinstance(family, GammaLS):
        y, given = (
            np.where(at, 1.1, np.ceil(y)),
            {"censored": at, "truncation": (None, np.where(at, 1.9, np.inf))},
        )
    _never_fitted(monkeypatch)
    with pytest.raises(ValueError, match="zero probability.*input row 509"):
        _cv(rows, SuperLSS(family, mean=[]), y=y, fit_kwargs={}, error_score=np.nan, **given)


def test_training_rows_that_fit_refuses_are_refused_before_the_first_fit(rows, monkeypatch):
    """Pin that training-fold curvature refusals raise in ``fit``'s wording before any fold runs
    while test-only bounds succeed, preventing partial-fold pooling under ``error_score``."""
    X, y, _shift, _low, high, _counts = rows
    last = y > np.where(np.arange(N) < N - 50, np.inf, high)
    assert last.any()
    given = {"y": np.where(last, high, y), "censored": last, "error_score": np.nan}
    early = (np.arange(N - 50), np.arange(N - 50, N))
    fisher = _model(coefficient_curvature="fisher")
    for model in (fisher, _model(cluster="day")):
        result = _cv(rows, model, X=X.assign(day=np.arange(N) // 10), cv=_stored(early), **given)
        assert result.fold_scores["converged"].all() and np.isfinite(result.pooled_scores["nll"])

    with pytest.raises(ValueError) as own:
        fisher.fit(X, given["y"], lambdas=LAMBDAS, censored=last)
    _never_fitted(monkeypatch)
    with pytest.raises(ValueError) as refused:
        _cv(rows, fisher, cv=_stored(early, early[::-1]), **given)
    assert str(refused.value) == str(own.value)

    def whole_rows_only(family, plan):
        if not plan.observation.is_complete:
            raise ValueError("the fit's own words")

    monkeypatch.setattr(solver, "require_cluster_curvature", whole_rows_only)
    with pytest.raises(ValueError, match="the fit's own words"):
        _cv(rows, _model(cluster="group"), cv=_stored(early, early[::-1]), **given)


def test_a_model_fitted_on_censored_rows_is_cross_validated_under_their_bounds(rows, censored):
    """A fitted model's folds are its declaration's, and ``truncation=(None, None)`` says the
    rows are complete."""
    X, y, _shift, _low, high, _counts = rows
    seen, capped = np.minimum(y, high), y > high
    fitted = _model().fit(X, seen, lambdas=LAMBDAS, censored=capped)
    assert _cv(rows, fitted, censored=capped).pooled_scores == censored.pooled_scores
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


def test_a_fold_that_trains_on_censored_rows_only(rows):
    """Pin that an all-right-censored training fold warns on separation and records ``error_score``
    under ``separation="error"``, so one separated fold neither goes silent nor fails others."""
    _X, y, _shift, _low, high, _counts = rows
    capped = np.flatnonzero(y > high)
    whole = np.setdiff1d(np.arange(N), capped)
    given = {"cv": _stored((capped, whole), (whole, capped)), "censored": y > high}
    with pytest.warns(UserWarning, match="ensor.*separation"):
        _cv(rows, **given)
    result = _cv(rows, _model(separation="error"), error_score=-1.0, **given)
    assert result.fold_scores["nll"][0] == -1.0
    assert np.isfinite(result.fold_scores["nll"][1]) and result.fold_scores["converged"][1]


def test_censored_rows_never_pass_for_complete_ones(rows, censored):
    """Pin that ``data_fingerprint`` distinguishes complete, censored and differently bounded rows
    and that editor Run CV returns ``BOUNDED_ROWS`` rather than misreporting a data mismatch."""
    X, y, _shift, _low, high, _counts = rows
    data = EvaluationDataset("cv", "CV", X, np.minimum(y, high))
    limited = _cv(rows, truncation=(None, 99.0), censored=y > high)
    found = [_cv(rows), censored, limited]
    assert len({result.data_fingerprint for result in found}) == 3
    said = [check_cv_data(result, data, None).reason for result in found]
    assert said == [None, BOUNDED_ROWS, BOUNDED_ROWS]
