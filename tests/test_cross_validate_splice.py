"""Tests for ``cross_validate`` on a ``Splice``: folds, scores, offsets and refusals."""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold, KFold

import superglm as sg
from superglm import cat, s
from superglm._frame import as_eager_frame
from superglm.distributional.weights import LikelihoodWeightError
from superglm.editor import edit
from superglm.model.base import NoPredictedMeanError
from superglm.validation import _normalized_gini
from tests._splice_editor_cases import U, book

FOLDS = KFold(3, shuffle=True, random_state=2)
SCORE_FOLDS = KFold(2, shuffle=True, random_state=2)
SCORES = ("nll", "crps", "gini", "actual_expected")


class _Stored:
    def __init__(self, folds):
        self.folds = folds

    def split(self, X=None, y=None, groups=None):
        yield from self.folds


@pytest.fixture(scope="module")
def rows():
    X, y, counts = book(600)
    return X.assign(shift=np.linspace(-0.2, 0.2, len(y))), y, counts


def _splice(method="split", offsets=None, body=None, chance=None, **kw):
    family = sg.LogNormalLS() if body is None else body
    group = cat("group", base="A")
    if method == "split":
        kw["exceedance_terms"] = chance or [group, s("age", kind="cr", k=5)]
    return sg.Splice(
        family,
        family.mean(group, s("age", kind="cr", k=5)),
        threshold=U,
        terms=[group],
        method=method,
        offsets=offsets,
        **kw,
    )


def _offsets(method, n):
    """An array on the body, a column on the tail and, under ``split``, an array on the chance."""
    declared = {"body.mean": np.linspace(-0.3, 0.3, n), "tail.scale": "shift"}
    if method == "split":
        declared["exceedance"] = np.cos(np.arange(n)) / 5.0
    return declared


def _at(offsets, rows):
    return {k: v if isinstance(v, str) else v[rows] for k, v in (offsets or {}).items()} or None


@pytest.fixture(scope="module")
def scored_folds(rows):
    X, y, counts = rows

    @cache
    def run(method, counted, offsets):
        return sg.cross_validate(
            _splice(method, _offsets(method, len(y)) if offsets else None),
            X,
            y,
            cv=SCORE_FOLDS,
            sample_weight=counts if counted else None,
            return_oof=True,
            error_score="raise",
        )

    return run


@pytest.mark.parametrize("offsets", [False, True], ids=["no_offsets", "offsets"])
@pytest.mark.parametrize("counted", [False, True], ids=["claims", "counts"])
@pytest.mark.parametrize("method", ["split", "layer"])
def test_every_score_is_the_one_a_by_hand_fold_gets(rows, scored_folds, method, counted, offsets):
    """Fold scores, pooled scores, EDF and out-of-fold means match fitting a fresh splice on
    each fold's training rows and scoring held-out rows directly."""
    X, y, counts = rows
    weights = counts if counted else None
    declared = _offsets(method, len(y)) if offsets else None
    result = scored_folds(method, counted, offsets)
    assert result.builtin_scores == SCORES and result.fit_mode == "fit_reml"
    sums = np.zeros((3, 2))
    for fold, (train, test) in enumerate(result.fold_indices):
        held = None if weights is None else weights[test]
        given = {k: v for k, v in (_at(declared, test) or {}).items() if not isinstance(v, str)}
        splice = _splice(method, _at(declared, train)).fit_reml(
            X.iloc[train], y[train], None if weights is None else weights[train]
        )
        table = splice.scores(X.iloc[test], y[test], sample_weight=held, offsets=given or None)
        mean = splice.predict(X.iloc[test], offsets=given or None)
        size = np.ones(len(test)) if held is None else held
        parts = np.array(
            [
                [table["log"].sum(), size.sum()],
                [table["crps"].sum(), size.sum()],
                [np.sum(size * y[test]), np.sum(size * mean)],
            ]
        )
        sums += parts
        row = result.fold_scores.loc[fold]
        for name, (top, bottom) in zip(("nll", "crps", "actual_expected"), parts, strict=True):
            assert row[name] == pytest.approx(top / bottom, rel=1e-9)
        assert row["gini"] == pytest.approx(_normalized_gini(y[test], mean, held), rel=1e-9)
        np.testing.assert_allclose(result.oof_predictions[test], mean, rtol=1e-9)
        pieces = [splice.body_, splice.tail_]
        edf = sum(piece.result_.total_effective_df for piece in pieces)
        edf += splice.exceedance_.result.effective_df if method == "split" else 0.0
        assert row["converged"] and row["effective_df"] == pytest.approx(edf, rel=1e-9)
    for name, (top, bottom) in zip(("nll", "crps", "actual_expected"), sums, strict=True):
        assert result.pooled_scores[name] == pytest.approx(top / bottom, rel=1e-9)
    assert "gini" not in result.pooled_scores


def test_given_smoothing_is_held_and_a_fitted_splice_without_it_is_refused(rows):
    """Passing ``lambdas=splice.lambdas_`` holds every piece's smoothing fixed across folds.
    Omitting ``lambdas`` with ``fit_mode='fit'`` on a fitted splice raises before any fold,
    naming the unset penalties."""
    X, y, counts = rows
    splice = _splice().fit_reml(X, y, counts)
    result = sg.cross_validate(
        splice,
        X,
        y,
        cv=FOLDS,
        sample_weight=counts,
        fit_kwargs={"lambdas": splice.lambdas_},
        return_estimators=True,
        error_score="raise",
    )
    assert result.fit_mode == "fit" and result.curve_similarity is None
    for fold in result.estimators:
        assert fold.lambdas_ == pytest.approx(splice.lambdas_)
    with pytest.raises(ValueError, match=r"fit_mode='fit' holds .*'body\.mean:age"):
        sg.cross_validate(splice, X, y, cv=FOLDS, fit_mode="fit")


def test_a_warm_fold_starts_every_piece_from_the_first_folds_smoothing(rows, monkeypatch):
    X, y, _ = rows
    started = []
    fit_reml = sg.Splice.fit_reml

    def spy(self, *args, lambdas=None, **kw):
        started.append(lambdas)
        return fit_reml(self, *args, lambdas=lambdas, **kw)

    monkeypatch.setattr(sg.Splice, "fit_reml", spy)
    result = sg.cross_validate(
        _splice(), X, y, cv=FOLDS, warm_start=True, return_estimators=True, error_score="raise"
    )
    first = result.estimators[0].lambdas_
    assert started[0] is None and set(started[1]) and set(started[1]) <= set(first)
    assert started[1] == started[2] == pytest.approx({name: first[name] for name in started[1]})
    assert list(result.fold_scores["warm_started"]) == [False, True, True]


@pytest.mark.parametrize("source", ["from_models", "edited"])
def test_the_declaration_is_cross_validated_not_the_fit_or_its_edits(rows, source, scored_folds):
    """A splice built via ``Splice.from_models`` or edited by hand cross-validates from its
    declared piece templates, without carrying edits or mutating the input splice."""
    X, y, counts = rows
    if source == "from_models":
        config = _splice()._config
        splice = sg.Splice.from_models(
            body=config.body, tail=config.tail, exceedance=config.exceedance, threshold=U
        )
    else:
        fitted = _splice().fit_reml(X, y, counts)
        session = edit(fitted, train_data=(X, y, counts))
        session.select_indices("body.mean:group", [1])
        session.shift("body.mean:group", 1.0)
        splice = session.to_model()
        assert not np.allclose(splice.predict(X), fitted.predict(X))
        before = splice.predict(X)
    result = sg.cross_validate(splice, X, y, cv=SCORE_FOLDS, sample_weight=counts)
    expected = scored_folds("split", True, False)
    pd.testing.assert_frame_equal(
        result.fold_scores[list(SCORES)], expected.fold_scores[list(SCORES)]
    )
    if source == "edited":
        np.testing.assert_array_equal(splice.predict(X), before)


def test_a_fold_with_no_loss_above_the_threshold_fails_alone(rows):
    """A fold with no training rows above the threshold fails alone under ``error_score`` while
    other folds keep their scores. With ``error_score='raise'``, the splice's own error is
    raised."""
    X, y, _ = rows
    below, everything = np.flatnonzero(y <= U), np.arange(len(y))
    split = len(below) // 2
    folds = [(below[:split], below[split:]), (everything[::2], everything[1::2])]
    result = sg.cross_validate(_splice(), X, y, cv=_Stored(folds))
    assert result.fold_scores.loc[0, list(SCORES)].isna().all()
    assert not result.fold_scores.loc[0, "converged"]
    assert np.isfinite(result.fold_scores.loc[1, list(SCORES)].astype(float)).all()
    with pytest.raises(ValueError, match="both sides of the threshold"):
        sg.cross_validate(_splice(), X, y, cv=_Stored(folds), error_score="raise")


def test_a_level_no_large_loss_has_is_scored_in_every_fold(rows):
    """A category present in the data but absent above the threshold is still scored on held-out
    rows because level universes are bound across all positive-count rows."""
    X, y, _ = rows
    region = np.where((y <= U) & (np.arange(len(y)) % 20 == 0), "Z", X["region"])
    X = X.assign(region=region)
    tail = sg.GeneralizedParetoLSS()
    result = sg.cross_validate(
        sg.Splice(sg.LogNormalLS(), tail.scale(cat("region")), tail=tail, threshold=U),
        X,
        y,
        cv=FOLDS,
        return_oof=True,
        error_score="raise",
    )
    assert np.isfinite(result.oof_predictions[region == "Z"]).all()


def test_held_strengths_keep_the_reference_level_they_were_fitted_with(rows):
    """Cross-validation with held splice smoothing strengths keeps the reference level implied by those strengths on each fold, even when another level has more rows in a piece, rather than failing with unknown lambda names."""
    X, y, _ = rows
    above, place = y > U, np.arange(len(y)) % 100
    X = X.assign(area=np.where(place < np.where(above, 95, 48), "A", "B"))
    assert np.mean(X["area"] == "A") > 0.5 > np.mean(X["area"][~above] == "A")
    body, tail = sg.LogNormalLS(), sg.GeneralizedParetoLSS()

    def crossed(**area):
        age, by = s("age", kind="cr", k=5), cat("area", **area)
        return [age, by, sg.interaction(age, by)]

    def splice(mean, scale):
        return sg.Splice(body, body.mean(*mean), tail.scale(*scale), tail=tail, threshold=U)

    held = splice(crossed(), crossed()).fit_reml(X, y).lambdas_
    assert {"body.mean:age:area[A]#wiggle", "tail.scale:age:area[B]#wiggle"} <= set(held)
    result = sg.cross_validate(
        splice(crossed(), crossed()),
        X,
        y,
        cv=FOLDS,
        fit_mode="fit",
        fit_kwargs={"lambdas": held},
        error_score="raise",
    )
    for k, (train, test) in enumerate(FOLDS.split(X)):
        by_hand = splice(crossed(base="B"), crossed(base="A"))
        by_hand.fit(X.iloc[train], y[train], lambdas=held)
        expected = by_hand.scores(X.iloc[test], y[test], which=("log",))["log"].mean()
        assert result.fold_scores.loc[k, "nll"] == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("dtype", ["object", "category"])
def test_held_strengths_of_a_level_held_out_whole_are_left_out_of_its_fold(rows, dtype):
    """When an entire level sits in a test fold, cross-validation drops that level's held smoothing strengths from the training fold instead of failing with unknown lambda names."""
    X, y, _ = rows
    X = X.assign(area=np.array(["A", "A", "B", "C"])[np.arange(len(y)) % 4]).astype({"area": dtype})
    away = (X["area"] == "C").to_numpy()
    curves = [f"age{at}" for at in ("", ":area[B]", ":area[C]")]
    held = {f"exceedance.{curve}": 2.0 for curve in curves}
    held |= {f"{at}:{curve}#wiggle": 2.0 for at in ("body.mean", "tail.scale") for curve in curves}

    def splice():
        age, by = s("age", kind="cr", k=5), cat("area", base="A")
        return sg.Splice(sg.LogNormalLS(), threshold=U, terms=[age, by, sg.interaction(age, by)])

    result = sg.cross_validate(
        splice(),
        X,
        y,
        cv=_Stored([(np.flatnonzero(~away), np.flatnonzero(away)), next(FOLDS.split(X))]),
        fit_mode="fit",
        fit_kwargs={"lambdas": held},
        error_score="raise",
    )
    held = {name: value for name, value in held.items() if "[C]" not in name}
    by_hand = splice().fit(X[~away].astype({"area": object}), y[~away], lambdas=held)
    # Held-out level C falls back to the reference level.
    expected = by_hand.scores(X[away].assign(area="A"), y[away], which=("log",))["log"].mean()
    assert result.fold_scores.loc[0, "nll"] == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("method", ["split", "layer"])
def test_a_fold_whose_tail_has_one_level_is_scored_without_that_factor(rows, method):
    """Score a fold whose tail has only one level by omitting that factor and its interactions.

    If this fails, holding out all large observations of one level breaks cross-validation with
    fixed smoothing parameters instead of dropping the single-level factor and its unused lambdas
    from that fold's tail. Mutation check: on ``617a73092`` the fold fails with
    ``"Categorical needs >= 2 levels, got 1"``.
    """
    X, y, _ = rows
    fold, rng = np.arange(len(y)) % 3, np.random.default_rng(27)
    X = X.assign(
        area=np.where((fold > 0) & (y > U), "A", rng.choice(["A", "B"], len(y), p=[0.7, 0.3]))
    )
    folds = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(3)]
    age, area, tail = s("age", kind="cr", k=5), cat("area"), sg.GeneralizedParetoLSS()

    def splice(*declared):
        terms = [age, area, sg.interaction(age, area)]
        return sg.Splice(
            sg.LogNormalLS(), *declared, tail=tail, threshold=U, terms=terms, method=method
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        held = splice().fit_reml(X, y).lambdas_
        result = sg.cross_validate(
            splice(),
            X,
            y,
            cv=_Stored(folds),
            fit_mode="fit",
            fit_kwargs={"lambdas": held},
            error_score="raise",
        )
        train, test = folds[0]
        held = {name: value for name, value in held.items() if "tail.scale:age:" not in name}
        by_hand = splice(tail.scale(age)).fit(X.iloc[train], y[train], lambdas=held)
        expected = by_hand.scores(X.iloc[test], y[test], which=("log",))["log"].mean()
    assert result.fold_scores["nll"].notna().all()
    assert result.fold_scores.loc[0, "nll"] == pytest.approx(expected, rel=1e-10)


def test_groups_columns_and_offsets_enter_as_for_a_superlss(rows):
    """``groups`` reach the splitter, and the data fingerprint includes only columns read by the
    pieces (including exceedance offset columns), ignoring unused columns."""
    X, y, _ = rows
    groups = np.arange(len(y)) // 50
    result = sg.cross_validate(
        _splice(exceedance_offset="shift"),
        X,
        y,
        cv=GroupKFold(3),
        groups=groups,
        error_score="raise",
    )
    for train, test in result.fold_indices:
        assert set(groups[train]).isdisjoint(groups[test])
    assert result.fingerprint_columns == ("age", "group", "shift")


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"offset": "zeros"}, r"takes no offset= for a Splice"),
        ({"fit_mode": "fit_ncv"}, "a Splice has no fit_ncv"),
        ({"fit_kwargs": {"censored": True}}, r"which=\('log',\), censored=\.\.\.\)"),
        ({"scoring": "deviance"}, "Unknown scorer 'deviance'"),
        ({"sample_weight": "halves"}, "exact non-negative integers"),
    ],
)
def test_what_a_splice_cannot_do_is_refused_before_any_fold(rows, given, message, monkeypatch):
    X, y, _ = rows
    arrays = {"zeros": np.zeros(len(y)), "halves": np.full(len(y), 0.5)}
    given = {k: arrays.get(v, v) if isinstance(v, str) else v for k, v in given.items()}
    monkeypatch.setattr(sg.Splice, "_fit", lambda *a, **k: pytest.fail("a fold was fitted"))
    with pytest.raises((ValueError, LikelihoodWeightError), match=message):
        sg.cross_validate(_splice(), X, y, cv=FOLDS, **given)


@pytest.mark.parametrize("name", ["y", "sample_weight", "groups"])
def test_labelled_rows_out_of_the_frames_order_are_refused(rows, name, monkeypatch):
    """A labelled ``y``, ``sample_weight`` or ``groups`` whose index does not match ``X`` in row
    order is refused before any fold runs, so misaligned rows are not paired silently."""
    X, y, counts = rows
    order = np.random.default_rng(4).permutation(len(y))
    given = {"y": y[order], "sample_weight": counts[order], "groups": order // 50}
    given[name] = pd.Series(given[name], index=order).sort_index()
    monkeypatch.setattr(sg.Splice, "_fit", lambda *a, **k: pytest.fail("a fold was fitted"))
    with pytest.raises(ValueError, match=f"{name} index must match X in row order"):
        sg.cross_validate(_splice(), X.iloc[order], given.pop("y"), cv=GroupKFold(3), **given)


@pytest.mark.parametrize("method", ["split", "layer"])
def test_a_splice_fitted_with_censored_rows_is_refused(rows, method):
    """A splice fitted with censored rows is refused, so censoring bounds are not fitted and
    scored as uncensored amounts."""
    X, y, _ = rows
    limit = 18_000.0
    splice = _splice(method).fit_reml(X, np.minimum(y, limit), censored=y > limit)
    with pytest.raises(ValueError, match=f"fitted with {int(np.sum(y > limit))} censored rows"):
        sg.cross_validate(splice, X, np.minimum(y, limit), cv=FOLDS)


def test_a_fold_of_only_zero_counts_leaves_every_mean(rows):
    X, y, _ = rows
    counts = np.where(np.arange(len(y)) < len(y) // 3, 0.0, 1.0)
    result = sg.cross_validate(_splice(), X, y, cv=KFold(3), sample_weight=counts)
    assert result.fold_scores.loc[0, list(SCORES)].isna().all()
    assert result.mean_scores["gini"] == pytest.approx(result.fold_scores["gini"][1:].mean())


def test_a_term_on_the_chances_own_offset_covers_a_band_a_fold_holds_out(rows):
    """A categorical term on the exceedance model's own offset resolves its levels across all
    positive-count rows, so holding out an entire level does not fail a fold."""
    X, y, _ = rows
    X = X.assign(band=np.repeat([0.0, 0.1, 0.2], len(y) // 3))
    result = sg.cross_validate(
        _splice(exceedance_offset="band", chance=[cat(sg.OFFSET)]),
        X,
        y,
        cv=KFold(3),
        error_score="raise",
    )
    assert np.isfinite(result.fold_scores["nll"]).all()


def test_fold_curves_are_left_to_the_editor(rows):
    X, y, _ = rows
    result = sg.cross_validate(_splice(), X, y, cv=FOLDS, return_estimators=True)
    with pytest.raises(ValueError, match=r"edit\(model, cv=result\)"):
        result.plot_terms_by_fold(X)


def test_held_out_rows_without_a_law_are_named_by_their_place_in_the_frame(rows, monkeypatch):
    """Held-out rows with no valid predicted law refuse that fold's scores without failing the
    fold, naming their frame positions in the refusal and leaving their out-of-fold means NaN."""
    X, y, _ = rows
    X = X.assign(row=np.arange(len(y), dtype=float))
    lawless = np.array([7.0, 40.0])
    law = sg.Splice._law

    def without(self, frame, offsets):
        *kept, valid = law(self, frame, offsets)
        at = np.asarray(as_eager_frame(frame).column_array("row"))
        return *kept, valid & ~np.isin(at, lawless)

    monkeypatch.setattr(sg.Splice, "_law", without)
    folds = list(KFold(3).split(X))[::2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sg.cross_validate(_splice(), X, y, cv=_Stored(folds), return_oof=True)
    assert "row positions 7, 40 in the frame" in result.fold_scores.loc[0, "score refused"]
    assert result.fold_scores.loc[0, "converged"] and np.isnan(result.fold_scores.loc[0, "nll"])
    assert np.isfinite(result.fold_scores.loc[1, "nll"])
    first = result.oof_predictions[folds[0][1]]
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(first)), [7, 40])
    with pytest.raises(NoPredictedMeanError) as refused:
        sg.cross_validate(_splice(), X, y, cv=_Stored(folds), error_score="raise")
    np.testing.assert_array_equal(refused.value.positions, [7, 40])
