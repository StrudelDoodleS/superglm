"""The editor's mean cards (Mean reliability, Exceedance reliability, Edit against fit), the
Validation table's paired SE and the share of an edit a refit undid, against the library and
independent references."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import mpmath as mp
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import isotonic_regression

import superglm as sg
from superglm import (
    ZIP,
    Categorical,
    GammaLS,
    GaussianLS,
    LogNormalLS,
    NegativeBinomialLS,
    Spline,
    SuperGLM,
    SuperLSS,
    TweedieLSS,
    cat,
    s,
)
from superglm._frame import as_eager_frame
from superglm.distributional.checks.calibration import reliability_curve
from superglm.distributional.posterior import posterior_draws, posterior_parameters
from superglm.editor import EditorSession, checks, mean_checks
from superglm.editor import widget as widget_module
from superglm.editor.apply import model_for_split_scoring
from superglm.editor.checks import GRAPH_ARGUMENTS, check_body, offered_checks
from superglm.editor.errors import EditorValueError
from superglm.editor.evaluation import EvaluationDataset, edited_statistics_dataset
from superglm.editor.lss.validation import lss_dataset_metrics
from superglm.editor.mean_checks import (
    COMPARE_QUANTILES,
    compare_body,
    exceedance_body,
    exceedance_probability,
    mean_body,
)
from superglm.editor.widget import EditorWidget
from superglm.evaluation import Forecast, refit_undo
from tests.test_editor_checks import (
    GROUPS,
    Case,
    _ask,
    _average,
    _calm_case,
    _close_widgets,
    _session,
    _validation,
    _with_covariance,
)

#: The PR C payloads of the checks this PR leaves alone, as master gave them.
PR_C_FIXTURE = Path(__file__).parent / "fixtures" / "editor_pr_c_check_payloads.json"
#: The words the editor never shows (``tests/editor_frontend/neutral_copy.js``), with the
#: insurance words of the owner's list.
BANNED = (
    "claim", "exposure", "premium", "policy", "frequency", "severity", "loss", "losses",
    "pricing", "priced", "price", "charged", "book", "burning cost", "underpriced",
    "insurance", "actuarial",
)  # fmt: skip
#: The unit roundoff of float64.
U = 2.0**-53


@pytest.fixture(scope="module")
def calm() -> Case:
    return _calm_case()


def _halved(session: EditorSession) -> None:
    """The edit every card sees: the Mean's curve in ``x`` scaled by half about its mean."""
    curve = session.terms["mean:x"].edited_log_effect
    session.set_values("mean:x", np.arange(curve.size), curve.mean() + 0.5 * (curve - curve.mean()))


@pytest.fixture(scope="module")
def halved(calm):
    session = _session(calm)
    _halved(session)
    yield model_for_split_scoring(session.model, session.terms)
    _close_widgets(session)


def _lss(model):
    return getattr(model, "lss", model)


def _with_columns(dataset: EvaluationDataset) -> EvaluationDataset:
    """``dataset`` with columns the model does not read: a year, a number of many values, a code
    of 40 values and a label with holes."""
    rng = np.random.default_rng(11)
    n = dataset.n_obs
    holes = np.where(rng.uniform(size=n) < 0.2, None, rng.choice(["u", "v"], n)).astype(object)
    X = dataset.X.assign(
        year=rng.choice([2019, 2020, 2021, 2022], n),
        z=rng.normal(size=n),
        code=[f"c{i % 40}" for i in range(n)],
        hole=holes,
    )
    return dataclasses.replace(dataset, X=X)


def _strings(value, found: list[str]) -> list[str]:
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            _strings(key, found)
            _strings(item, found)
    elif isinstance(value, list):
        for item in value:
            _strings(item, found)
    return found


def _banned(text: str) -> list[str]:
    def pattern(word: str) -> str:
        stem = word.replace(" ", r"\s+")
        return rf"\b(?:{stem}|{stem[:-1]}ies)\b" if word.endswith("y") else rf"\b{stem}(?:s|es)?\b"

    return [word for word in BANNED if re.search(pattern(word), text, re.IGNORECASE)]


# --------------------------------------------------------------------------- #
# Mean reliability
# --------------------------------------------------------------------------- #


def test_mean_body_equals_library_on_fitted_rows(calm):
    """On the rows the model was fitted on, Mean reliability is the library's chart at 99
    redraws and the checks' seed, read at the model's own law, its notes left to the editor.
    Mutation check: 199 redraws fail it."""
    body = mean_body(calm.lss, None, calm.train)
    library = sg.mean_reliability(
        calm.lss, calm.train.X, calm.train.y, n_redraws=99, seed=42
    ).to_json()
    library["notes"] = []
    assert body["reliability"] == library
    assert (body["level_source"], body["n_draws"], body["level_note"]) == ("known", 0, None)
    steps = len(library["blocks"]["recalibrated"])
    assert (body["available"], body["cells"], body["outside"]) == (True, steps, library["outside"])
    assert body["flagged"] is (library["outside"] > 0)
    assert len(body["strip"]["edges"]) == 41 and body["strip"]["log"] is True
    assert sum(body["strip"]["weight"]) == pytest.approx(calm.train.n_obs, rel=1e-12)
    assert body["response"]["kind"] == "amount" and body["notes"] == []
    assert (body["score_label"], body["unit_label"]) == ("Gamma deviance", "per row")
    json.dumps(body, allow_nan=False)


def test_held_out_band_draws_its_outcomes_apart_from_the_posterior(calm):
    """The held-out band by hand: 99 coefficient sets from the fit's posterior at fixed
    smoothing and ``MEAN_SEED``, each pushed to the rows, and each row's outcome drawn from its
    Gamma law there by a generator of ``MEAN_OUTCOME_SEED``, a stream apart from the one the
    coefficients read. The card's band is the library's band of those replicates. Mutation
    check: outcomes drawn from ``MEAN_SEED``, the coefficients' own stream, move the band."""
    rows = calm.validation
    fit = calm.lss._require_fitted()
    draws = posterior_draws(fit, 99, covariance="fixed", seed=mean_checks.MEAN_SEED)
    blocks = posterior_parameters(fit, rows.X, draws, name_levels=False)
    theta = np.concatenate([block for _, block in blocks], axis=1)
    rng = np.random.default_rng(mean_checks.MEAN_OUTCOME_SEED)
    replicates = []
    for mean, cv in theta.transpose(0, 2, 1):
        shape = 1.0 / (cv * cv)
        replicates.append(rng.gamma(shape, mean / shape))
    library = sg.mean_reliability(
        calm.lss, rows.X, rows.y, replicates=replicates, band_source="holdout_predictive"
    ).to_json()["blocks"]
    body = mean_body(calm.lss, None, rows)
    assert body["level_source"] == "simulated"
    mine = body["reliability"]["blocks"]
    for key in ("lower", "upper"):
        np.testing.assert_allclose(mine[key], library[key], rtol=1e-12, atol=0)
    assert mine["flagged"] == library["flagged"]


def test_held_out_band_forms_the_rows_design_once(calm, monkeypatch):
    """The band pushes its 99 draws to the rows ten at a time (forced by a block of 4,000
    floats on 200 rows of two parameters) and forms the rows' prediction design once for all
    ten blocks, with the same band to the rounding of the route (``_assert_pinned``): another
    BLAS forms the blocks' products in another order. Mutation check: forming it for each block
    makes 10."""
    from superglm.distributional import posterior

    rows = calm.validation
    whole = mean_body(calm.lss, None, rows)
    formed = posterior.map_design_blocks
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return formed(*args, **kwargs)

    monkeypatch.setattr(posterior, "map_design_blocks", counted)
    monkeypatch.setattr(mean_checks, "_DRAW_BLOCK_FLOATS", 4000)
    blocked = mean_body(calm.lss, None, rows)
    assert len(calls) == 1
    _assert_pinned(blocked["reliability"]["blocks"], whole["reliability"]["blocks"], "blocks")


def _known_truth_book(seed: int, n_fit: int = 400, n_held: int = 4000):
    """A GammaLS whose log Mean is linear in ``x`` (in the spline's null space), fitted on
    ``n_fit`` rows and read on ``n_held`` more from the same law."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n_fit + n_held)})
    mean = np.exp(0.5 + X["x"].to_numpy())
    y = rng.gamma(1.0 / 0.36, mean * 0.36)
    family = GammaLS()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lss = SuperLSS(family, family.mean(s("x", k=4)), family.scale()).fit(
            X.iloc[:n_fit], y[:n_fit], lambdas={"mean:x#wiggle": 1.0}
        )
    held = _validation(X.iloc[n_fit:].reset_index(drop=True), y[n_fit:])
    return lss, held


@pytest.mark.slow
def test_mean_band_flags_about_one_calibrated_book_in_twenty():
    """200 correct GammaLS fits on 400 rows, each read on 4,000 held-out rows: the holdout
    predictive band flags between 2% and 9% of them, near its rank test's 5%. Measured: 6.5%
    here and 5.9% over 5,000 other books; 9.2% when the band's quantiles were read from the
    replicates alone. Mutation check: the model law's band on the held-out rows ignores the
    fit's noise and flags 63%."""
    flags = 0
    for seed in range(200):
        lss, held = _known_truth_book(20261203 + seed)
        body = mean_body(lss, None, held)
        assert body["level_source"] == "simulated"
        flags += body["flagged"]
    assert 0.02 <= flags / 200 <= 0.09


def test_an_edit_that_scales_the_mean_scales_its_band(calm):
    """Every level of the Mean's categorical term raised by log 1.1 multiplies every predicted
    Mean by 1.1. A Gamma law at a fixed CV scales with its mean, and the edit's replicates are
    the fit's draws shifted by the edit with the fit's random numbers, so read on the rows with
    every outcome also scaled by 1.1 (the band reads the observed staircase too), the staircase,
    its predictions and its band all scale by 1.1. Mutation check: the edit's replicates drawn
    about the fit (no shift) keep the fit's band."""
    session = _session(calm)
    try:
        values = session.terms["mean:g"].edited_log_effect
        session.set_values("mean:g", np.arange(values.size), values + np.log(1.1))
        edited = model_for_split_scoring(session.model, session.terms)
        fit = _lss(session.model)._require_fitted()
        scaled = dataclasses.replace(calm.validation, y=1.1 * np.asarray(calm.validation.y))
        ours = mean_body(edited, fit, scaled)
        theirs = mean_body(calm.lss, None, calm.validation)
    finally:
        _close_widgets(session)
    assert ours["level_source"] == theirs["level_source"] == "simulated"
    mine, fitted = ours["reliability"]["blocks"], theirs["reliability"]["blocks"]
    for key in ("recalibrated", "x_lo", "x_hi", "lower", "upper"):
        np.testing.assert_allclose(mine[key], 1.1 * np.asarray(fitted[key]), rtol=1e-12, atol=0)


def test_zero_weight_rows_leave_the_mean_body_unchanged(calm):
    """Rows of weight zero, with outcomes and inputs no row of weight has, are not rows of the
    card: the body equals the one on the split without them, band included, to the rounding of
    the route (``_assert_pinned``)."""
    rows = calm.validation
    X = pd.concat([rows.X, pd.DataFrame({"x": [5.0, -3.0], "g": ["a", "c"]})], ignore_index=True)
    y = np.concatenate([rows.y, [1e9, 1e-9]])
    weights = np.concatenate([np.ones(rows.n_obs), [0.0, 0.0]])
    padded = _validation(X, y, weights)
    _assert_pinned(mean_body(calm.lss, None, padded), mean_body(calm.lss, None, rows))


def test_staircase_over_the_cap_is_unavailable(calm, monkeypatch):
    """A staircase of more steps than a view draws is a sentence, never a payload. Forced by
    a cap of 3; the steps are SciPy's isotonic regression's blocks."""
    monkeypatch.setattr(mean_checks, "MEAN_MAX_STEPS", 3)
    predicted = Forecast.from_model(calm.lss, calm.train.X, calm.train.y).mean
    order = np.argsort(predicted, kind="stable")
    steps = len(isotonic_regression(calm.train.y[order]).blocks) - 1
    body = mean_body(calm.lss, None, calm.train)
    assert body == {
        "available": False,
        "reason": f"The staircase has {steps:,} steps, more than the 3 this view draws.",
        "flagged": False,
        "outside": 0,
        "cells": 0,
    }


def test_a_count_pearson_dispersion_reads_its_own_law():
    """The count card's Pearson dispersion is Pearson's statistic over the NB2 law's variance
    ``m + m^2 / theta``, by hand from the fitted parameters, so counts drawn from the law read
    near 1: Sol's 10,000 rows at Mean 2 and size 0.5, then rows of prior weights 1 to 3, each
    the rate ``N / w`` of ``N ~ NB(2 w, 0.5 w)``. Mutation check: the Poisson score's variance
    ``m`` reads 4.74."""
    rng = np.random.default_rng(42)
    n = 10_000
    X = pd.DataFrame({"g": rng.choice(GROUPS, n)})
    family = NegativeBinomialLS()
    for weight in (np.ones(n), rng.choice([1.0, 2.0, 3.0], n)):
        y = rng.negative_binomial(0.5 * weight, 0.5 / 2.5) / weight
        lss = SuperLSS(family, family.mean(), family.theta()).fit(X, y, sample_weight=weight)
        rows = EvaluationDataset(name="train", label="Train", X=X, y=y, sample_weight=weight)
        reliability = mean_body(lss, None, rows)["reliability"]
        assert reliability["weight_reading"] == "prior"
        m, size = lss.predict_parameters(X).to_numpy().T
        want = np.sum(weight * (y - m) ** 2 / (m + m * m / size)) / n
        assert reliability["pearson_dispersion"] == pytest.approx(want, rel=1e-12, abs=0)
        assert 0.85 < want < 1.15


def test_an_inflated_counts_pearson_dispersion_reads_its_own_law():
    """Editor Pearson dispersion uses the zero-inflated family's variance rather than NB2's formula."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"g": rng.choice(GROUPS, 4_000)})
    y = np.where(rng.random(4_000) < 0.4, 0.0, rng.poisson(2.0, 4_000))
    family = ZIP()
    lss = SuperLSS(family, family.mean(), family.extra_zero()).fit(X, y)
    body = mean_body(lss, None, EvaluationDataset(name="train", label="Train", X=X, y=y))
    assert 0.9 < body["reliability"]["pearson_dispersion"] < 1.1


def test_a_score_undefined_on_the_rows_is_a_sentence_never_another_score():
    """An amount of exactly zero has no Gamma deviance: the card says so, in the split's words,
    and does not switch scores. A Lomax law admits zero, so its card reads Tweedie 1.5 there."""
    from superglm.editor.mean_checks import _score_reason

    zeros = Forecast.from_arrays(np.full(6, 2.0), np.r_[np.zeros(3), 1.0, 2.0, 3.0], score=2.0)
    assert _score_reason(zeros.default_score, zeros, "Validation") == (
        "Gamma deviance needs every value above zero; 3 rows in Validation are zero."
    )
    family = sg.LomaxLSS()
    rng = np.random.default_rng(5)
    X = pd.DataFrame({"g": rng.choice(GROUPS, 400)})
    y = rng.pareto(4.0, 400) * 3.0 + 0.01
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lss = SuperLSS(family, family.scale(cat("g")), family.shape()).fit(X, y)
    held = _validation(X.iloc[:50].reset_index(drop=True), np.r_[np.zeros(3), y[3:50]])
    body = mean_body(lss, None, held)
    assert body["available"] and body["score_label"] == "Tweedie deviance, power 1.5"


def test_a_row_without_a_distribution_is_a_sentence_on_the_mean_card():
    """A held-out row whose generalised gamma parameters have no valid distribution under the model would crash the editor's mean card instead of marking it unavailable with the affected row's original split position (including zero-weight rows)."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"g": rng.choice(GROUPS, 600)})
    y = rng.gamma(2.0, 500.0, 600)
    lss = SuperLSS(sg.GeneralizedGammaLSS(), mean=[cat("g")]).fit(X, y)
    split = dataclasses.replace(
        _validation(X.iloc[:50], y[:50], sample_weight=np.r_[0.0, np.ones(49)]),
        offset={"shape": np.where(np.arange(50) == 3, -5.0, 0.0)},
    )
    body = check_body("check_mean", lss, split, inputs=[])
    assert not body["available"]
    assert body["reason"].startswith(
        "1 of 50 rows have no prediction under this model (row positions 3)"
    )


# --------------------------------------------------------------------------- #
# Exceedance reliability
# --------------------------------------------------------------------------- #


def test_exceedance_numbers_equal_reliability_curve():
    """Rows under prior weights are each read once, the weight inside the row's law, as
    ``reliability_curve`` reads a binary forecast: the Brier score's MCB, DSC and UNC and the
    staircase equal it on SciPy's chances of the prior-weighted Gamma law. Mutation check:
    weighting the rows by their prior weights fails it."""
    rng = np.random.default_rng(7)
    n = 800
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n), "g": rng.choice(GROUPS, n)})
    w = rng.uniform(0.5, 3.0, n)
    mean = np.exp(1.0 + 0.5 * X["x"].to_numpy())
    y = rng.gamma(w / 0.36, mean * 0.36 / w)
    family = GammaLS()
    lss = SuperLSS(family, family.mean(s("x", k=5), cat("g")), family.scale()).fit(
        X, y, sample_weight=w, lambdas={"mean:x#wiggle": 1.0}
    )
    rows = EvaluationDataset(name="train", label="Train", X=X, y=y, sample_weight=w)
    body = exceedance_body(lss, None, rows, 3.5)
    theta = lss.predict_parameters(X).to_numpy()
    shape = w / theta[:, 1] ** 2
    chance = stats.gamma.sf(3.5, shape, scale=theta[:, 0] / shape)
    curve = reliability_curve(chance, (y >= 3.5).astype(float))
    chart = body["reliability"]
    for ours, theirs in (("mcb", "mcb"), ("dsc", "dsc"), ("unc", "unc"), ("mean_score", "brier")):
        assert chart[ours] == pytest.approx(getattr(curve, theirs), rel=1e-12, abs=1e-15)
    blocks = chart["blocks"]
    by_row = np.repeat(blocks["recalibrated"], np.asarray(blocks["rows"], dtype=int))
    np.testing.assert_allclose(by_row, np.repeat(curve.calibrated, curve.count), rtol=1e-12)
    assert (body["threshold"], body["event_label"], body["score_label"]) == (
        3.5,
        "at least 3.5",
        "Brier score",
    )
    assert body["unit_label"] == "per row"


@pytest.mark.slow
def test_exceedance_band_flags_about_one_calibrated_book_in_twenty():
    """200 correct GammaLS fits on 400 rows, read on 4,000 held-out rows at the event "at least
    4": the band for the whole staircase flags between 2% and 9% of them, near its rank test's
    5%. Measured: 7.0% here and 5.8% over 5,000 other books; 9.5% here when the band's quantiles
    were read from the replicates alone. Mutation check: a pointwise band flags 54%."""
    flags = 0
    for seed in range(200):
        lss, held = _known_truth_book(20261203 + seed)
        body = exceedance_body(lss, None, held, 4.0)
        assert body["level_source"] == "simulated"
        flags += body["flagged"]
    assert 0.02 <= flags / 200 <= 0.09


def _nb_at_least(count: int, mean: float, size: float) -> float:
    """``P(N >= count)`` of an NB2 count, the regularised incomplete beta ``I_q(count, size)``
    with ``q = mean / (size + mean)``, at 300 digits."""
    with mp.workdps(300):
        m, r = mp.mpf(mean), mp.mpf(size)
        return float(mp.betainc(count, r, 0, m / (r + m), regularized=True))


def test_exceedance_probability_at_extreme_parameters():
    """``P(Y >= t)`` far in the tail, against mpmath: a Gamma at CV 1e-3 with ``t`` ten SDs above
    its Mean, and a negative binomial at the largest size its kernels take. Every value lies in
    [0, 1], and a threshold at or below the support is certain. Mutation check: ``1 - cdf``
    rounds the Gamma's tail to zero."""
    gamma = GammaLS()
    shape, threshold = 1e6, 1.0 + 10.0 * 1e-3
    got = exceedance_probability(gamma, np.array([[1.0, 1e-3]]), threshold, None)[0]
    with mp.workdps(50):
        want = mp.gammainc(mp.mpf(shape), mp.mpf(threshold) * shape, mp.inf, regularized=True)
    assert got == pytest.approx(float(want), rel=1e-9, abs=0)
    from superglm.distributional.kernels._negative_binomial_numba import DOMAIN_MAX

    nb = NegativeBinomialLS()
    theta = np.array([[2.0, 2.5], [2.0, DOMAIN_MAX], [0.01, 0.4]])
    want = [_nb_at_least(6, mean, size) for mean, size in theta]
    for t in (6.0, 5.5):
        got = exceedance_probability(nb, theta, t, None)
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=0)
    weights = np.array([2.0, 0.5, 4.0])
    got = exceedance_probability(nb, theta[:1].repeat(3, axis=0), 1.5, weights)
    # N / w >= 1.5 is N >= 3, 1 and 6, for counts of mean w mu and size w theta.
    want = [_nb_at_least(k, 2.0 * v, 2.5 * v) for k, v in zip((3, 1, 6), weights, strict=True)]
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=0)
    assert exceedance_probability(gamma, np.array([[1.0, 0.5]]), 0.0, None).tolist() == [1.0]
    tweedie = TweedieLSS()
    assert exceedance_probability(tweedie, np.array([[1.0, 1.0, 1.5]]), 0.0, None).tolist() == [1.0]
    spread = exceedance_probability(gamma, np.array([[1.0, 0.5]] * 4), 1e300, None)
    assert np.all((spread >= 0.0) & (spread <= 1.0))


def _least_count(threshold: float, weight: float) -> int:
    """The least count whose recorded rate ``k / w``, rounded as an outcome's rate is, reaches
    ``threshold``, by search."""
    k = max(0, int(threshold * weight) - 3)
    while k / weight < threshold:
        k += 1
    return k


def test_a_count_threshold_reads_the_least_count_whose_recorded_rate_reaches_it():
    """Under prior weight ``w`` the event "at least t" is ``N >= k``, ``k`` the least count whose
    recorded rate ``k / w`` reaches ``t``. Walked over a threshold at the recorded rate of every
    count from 1 to 60 at seven weights, where the rounded ``t w`` falls on either side of
    ``k``, and the reviews' two cases, against SciPy's NB2 survival function at that ``k``.
    Mutation check: dropping the upward step fails Sol's and Codex's cases; dropping the
    downward step fails the grid."""
    nb = NegativeBinomialLS()
    cases = [(6.25, 2.72), (30.0, 1.1)]
    for w in (1.1, 2.72, 0.3, 3.7, 1.0 / 3.0, 0.7, 12.9):
        cases += [(k / w, w) for k in range(1, 61)]
    for t, w in cases:
        mean, size = 0.8 * t, 4.0
        got = exceedance_probability(nb, np.array([[mean, size]]), t, np.array([w]))[0]
        k = _least_count(t, w)
        want = stats.nbinom.sf(k - 1, w * size, size / (size + mean))
        assert got == pytest.approx(want, rel=1e-9, abs=0), (t, w, k)


@pytest.mark.parametrize("size", [0.5, 1e8, 1e16, 1e20])
def test_both_negative_binomial_samplers_draw_their_law_into_the_poisson_limit(size):
    """The SuperLSS and SuperGLM NB2 samplers draw ``N / w``, ``N ~ NB(w m, w theta)``: over
    200,000 rows at ``m = 2`` and weights 1 and 3, each weight's average is ``m`` and its share
    of zeros ``(1 + m / theta)^(-w theta)`` within six standard errors, at sizes from 0.5 to
    past ``m / u``, where the law is Poisson. Mutation check: forming the success probability
    ``theta / (theta + m)`` draws only zeros at 1e20 and averages 2.24 at 1e16."""
    from superglm.distributions import NegativeBinomial
    from superglm.evaluation.forecast import _direct_sampler, _glm_law_sampler

    n, m = 200_000, 2.0
    w = np.tile([1.0, 3.0], n // 2)
    samplers = {
        "lss": _direct_sampler(NegativeBinomialLS(), np.tile([m, size], (n, 1)), w),
        "glm": _glm_law_sampler(NegativeBinomial(theta=size), np.full(n, m), w, 1.0),
    }
    for name, draw in samplers.items():
        y = draw(np.random.default_rng(42))
        for weight in (1.0, 3.0):
            at = y[w == weight]
            sd = np.sqrt((m + m * m / size) / weight / at.size)
            assert abs(at.mean() - m) < 6.0 * sd, (name, weight, at.mean())
            zero = np.exp(-weight * size * np.log1p(m / size))
            share = np.mean(at == 0.0)
            assert abs(share - zero) < 6.0 * np.sqrt(zero * (1.0 - zero) / at.size), (name, share)


def test_a_near_poisson_negative_binomial_band_holds_poisson_rows(monkeypatch):
    """An NB2 law whose size passes its Mean by far more than ``1 / u`` is Poisson in float64,
    and its band is drawn from that law: on Sol's 10,000 Poisson(2) rows (seed 42) read at Mean
    2 and size 1e20, neither Mean reliability nor Exceedance reliability at 1 flags, and each
    band's top is above zero. The size is forced through the fitted model's parameters.
    Mutation check: forming ``theta / (theta + m)`` draws only zeros, and both cards flag a
    band at zero."""
    n = 10_000
    y = np.random.default_rng(42).poisson(2.0, n) * 1.0
    X = pd.DataFrame({"g": np.random.default_rng(1).choice(GROUPS, n)})
    family = NegativeBinomialLS()
    lss = SuperLSS(family, family.mean(), family.theta()).fit(X, y)
    fitted = lss._require_fitted()
    forced = lambda self, eta, **_: np.tile([2.0, 1e20], (len(eta), 1))  # noqa: E731
    monkeypatch.setattr(type(fitted), "parameters_from_eta", forced)
    rows = EvaluationDataset(name="train", label="Train", X=X, y=y)
    for body in (mean_body(lss, None, rows), exceedance_body(lss, None, rows, 1.0)):
        assert body["available"] and body["level_source"] == "known"
        assert not body["flagged"]
        assert min(body["reliability"]["blocks"]["upper"]) > 0.0


def test_an_event_no_row_reaches_or_every_row_reaches_is_still_checked(calm):
    """Outcomes all on one side of the threshold still test the chances, which say how many
    rows should cross it. Sol's NB split with every held-out count 0, read at 1 where the model
    expects 46.5 rows to reach it, is a staircase at 0% that leaves its band, with the sentence
    that says no row reaches 1; a Gamma split at 1e9 and at 0 is a staircase at 0% and at 100%,
    each inside its band. Mutation check: refusing a constant event reads "nothing to check"."""
    full, _, held, _ = _two_nb_models()
    zero = dataclasses.replace(held, y=np.zeros(held.n_obs))
    body = exceedance_body(full, None, zero, 1.0)
    assert body["available"] and body["flagged"]
    blocks = body["reliability"]["blocks"]
    assert set(blocks["recalibrated"]) == {0.0}
    assert sum(blocks["expected"]) == pytest.approx(46.49, abs=0.005)
    assert body["notes"][0] == (
        "No row in Validation is at least 1: every step's actual is 0%, and the band says whether "
        "the model's chances allow that."
    )
    for threshold, height, sentence in (
        (1e9, 0.0, "No row in Validation is at least 1,000,000,000: every step's actual is 0%"),
        (0.0, 1.0, "Every row in Validation is at least 0: every step's actual is 100%"),
    ):
        body = exceedance_body(calm.lss, None, calm.validation, threshold)
        assert body["available"] and not body["flagged"]
        assert set(body["reliability"]["blocks"]["recalibrated"]) == {height}
        assert body["notes"][0].startswith(sentence)


# --------------------------------------------------------------------------- #
# Edit against fit
# --------------------------------------------------------------------------- #


@pytest.mark.pins_behaviour
def test_compare_body_equals_library(calm, halved):
    """The mean diagram, the overall difference and the power sweep are ``compare``'s, edit
    minus fit; the sweep's names are the card's own and its notes the editor's. Mutation check:
    the fit compared against the edit flips every sign.
    Pins the editor card's numbers against ``compare(..., which="gamma")``."""
    body = compare_body(halved, calm.lss, calm.validation, None)
    library = sg.compare(
        halved, calm.lss, calm.validation.X, calm.validation.y, which="gamma", murphy="mean"
    ).to_json()
    assert body["mean"] == library["murphy"]
    assert body["overall"] == library["overall"]
    keys = ("power", "mean_diff", "se", "t", "defined", "heavy_tail")
    assert [{k: e[k] for k in keys} for e in body["power_sweep"]] == [
        {k: e[k] for k in keys} for e in library["power_sweep"]
    ]
    assert [e["score"] for e in body["power_sweep"]][:3] == [
        "Squared error",
        "Poisson deviance",
        "Tweedie deviance, power 1.1",
    ]
    assert all(e["note"] is None for e in body["power_sweep"])
    assert (body["score_label"], body["unit_label"], body["fitted_rows"]) == (
        "Gamma deviance",
        "per row",
        False,
    )
    assert (body["flagged"], body["outside"], body["cells"]) == (False, 0, 101)


def _pinball(q, y, level):
    return ((y <= q).astype(float) - level) * (q - y)


def test_quantile_curves_equal_library(calm, halved):
    """Each quantile level's diagram is ``compare``'s at that level, with its sup-t band, and
    its total is the quantile score's paired difference read from SciPy's Gamma quantiles."""
    body = compare_body(halved, calm.lss, calm.validation, None)
    X, y = calm.validation.X, calm.validation.y
    assert body["quantile"]["levels"] == list(COMPARE_QUANTILES) and body["quantile_reason"] is None
    edited, fitted = (_lss(model).predict_parameters(X).to_numpy() for model in (halved, calm.lss))
    for level in COMPARE_QUANTILES:
        curve = dict(body["quantile"]["curves"][str(level)])
        total = curve.pop("total")
        assert curve == sg.compare(halved, calm.lss, X, y, murphy_quantile=level).murphy.to_json()
        assert curve["sup_t"] is not None and curve["sup_t"] > 1.96
        a, b = (
            stats.gamma.ppf(level, 1 / t[:, 1] ** 2, scale=t[:, 0] * t[:, 1] ** 2)
            for t in (edited, fitted)
        )
        d = _pinball(a, y, level) - _pinball(b, y, level)
        assert total["mean_diff"] == pytest.approx(d.mean(), rel=1e-9, abs=1e-15)
        assert total["se"] == pytest.approx(d.std(ddof=1) / np.sqrt(len(d)), rel=1e-9)
        assert total["n"] == len(d)


def test_a_quantile_total_survives_a_large_common_outcome(calm, halved):
    """A quantile score's paired difference is formed without subtracting two losses. With every
    held-out outcome at 1e20, above both models' quantiles, each row's difference is
    ``-level (a - b)``, and each level's total is its mean ± SE from SciPy's Gamma quantiles.
    The difference is walked below both quantiles, between them and above both, at outcomes to
    1e20, against exact rationals. Mutation check: subtracting the two losses reads 0 ± 0 at the
    0.9 level (Sol's case; 0.2587 ± 0.0640 is right)."""
    from fractions import Fraction

    a = np.array([1.0, 2.0, 2.0, 1e10, 3.0, 1.0, 5.0, 1e-3])
    b = np.array([2.0, 1.0, 1.0 + 2**-40, 1e10 + 1.0, 3.5, 1.0 + 1e-9, 4.0, 2e-3])
    for y in (0.0, 1.5, 1.0 + 2**-41, 3.2, 4.5, 1e10 + 0.5, 1e16, 1e20):
        for level in COMPARE_QUANTILES:
            got = mean_checks._pinball_gap(a, b, np.full(a.size, y), level)
            for i in range(a.size):
                q, r, t, z = Fraction(a[i]), Fraction(b[i]), Fraction(level), Fraction(y)
                exact = ((z <= q) - t) * (q - z) - ((z <= r) - t) * (r - z)
                assert got[i] == pytest.approx(float(exact), rel=0, abs=8 * U * abs(a[i] - b[i]))
    far = dataclasses.replace(calm.validation, y=np.full(calm.validation.n_obs, 1e20))
    body = compare_body(halved, calm.lss, far, None)
    X = far.X
    edited, fitted = (_lss(model).predict_parameters(X).to_numpy() for model in (halved, calm.lss))
    for level in COMPARE_QUANTILES:
        q_a, q_b = (
            stats.gamma.ppf(level, 1 / t[:, 1] ** 2, scale=t[:, 0] * t[:, 1] ** 2)
            for t in (edited, fitted)
        )
        d = -level * (q_a - q_b)
        total = body["quantile"]["curves"][str(level)]["total"]
        assert total["mean_diff"] == pytest.approx(d.mean(), rel=1e-9, abs=0)
        assert total["se"] == pytest.approx(d.std(ddof=1) / np.sqrt(len(d)), rel=1e-9, abs=0)


#: Edit against fit's bodies as stage A (797ad6bfb) gave them, from ``_compare_pin_bodies``.
COMPARE_PIN_FIXTURE = Path(__file__).parent / "fixtures" / "editor_compare_body_stage_a.json"
#: A sup-t critical value is a quantile of 10,000 Gaussian draws pushed through the principal
#: square root of the correlation across cut-offs, which the correlation alone fixes, so a
#: covariance summed in another order moves it only by its rounding. The root is Hoelder-1/2 in
#: an eigenvalue just above its cut (``_principal_root``), where that rounding reaches about
#: ``sqrt(u)`` of the draws; ``1e-6`` holds it with room.
SUP_T_PIN_RTOL = 1e-6


def _compare_pin_bodies(calm, halved) -> dict:
    """The bodies the pin reads: held-out rows split by a column, the fitted rows, held-out
    rows with weights (some zero), and a log-normal and a Gaussian edit split by group."""
    rows = _with_columns(calm.validation)
    rng = np.random.default_rng(14)
    weights = np.where(rng.uniform(size=rows.n_obs) < 0.1, 0.0, rng.uniform(0.5, 2.0, rows.n_obs))
    bodies = {
        "validation_by_year": compare_body(halved, calm.lss, rows, "year"),
        "train": compare_body(halved, calm.lss, calm.train, None),
        "weighted": compare_body(
            halved, calm.lss, dataclasses.replace(rows, sample_weight=weights), None
        ),
    }
    for name, full, flat, (_, held), _ in _family_cases():
        if name in ("lognormal", "gaussian"):
            bodies[name] = compare_body(full, flat, held, "g")
    return bodies


def _assert_pinned(new, old, path: str = "", rows: int | None = None) -> None:
    """``new`` equals ``old``: numbers within ``64 u`` times the list maximum (their own for a
    scalar, the mean score's for MCB, its luck line, DSC and R*, the per-row differences' for a
    paired summary, and ``sqrt(rows)`` times the list maximum for curve SEs), sup-t within
    ``SUP_T_PIN_RTOL``, the rest identical. ``rows`` is the body's row count when absent."""
    if isinstance(old, dict):
        assert isinstance(new, dict) and new.keys() == old.keys(), path
        overall = old.get("overall")
        rows = overall["n"] if isinstance(overall, dict) and "n" in overall else rows
        if _PAIRED_SUMMARY <= old.keys():
            _assert_paired_summary(new, old, path, old.get("n", rows))
        for key in old.keys() - (_PAIRED_SUMMARY if _PAIRED_SUMMARY <= old.keys() else set()):
            if key in _DECOMPOSITION and isinstance(old[key], float):
                _assert_decomposition(new, old, key, f"{path}.{key}")
            else:
                _assert_pinned(new[key], old[key], f"{path}.{key}", rows)
    elif isinstance(old, list) and old and all(isinstance(v, float) for v in old):
        assert isinstance(new, list) and len(new) == len(old), path
        size = max(abs(v) for v in old)
        if path.endswith(".difference_se"):  # Same sqrt(rows) scale as _assert_paired_summary.
            size *= math.sqrt(rows or 1)
        assert all(abs(a - b) <= 64 * U * size for a, b in zip(new, old, strict=True)), path
    elif isinstance(old, list):
        assert isinstance(new, list) and len(new) == len(old), path
        for i, (a, b) in enumerate(zip(new, old, strict=True)):
            _assert_pinned(a, b, f"{path}[{i}]", rows)
    elif isinstance(old, float) and path.endswith(".sup_t"):
        assert new == pytest.approx(old, rel=SUP_T_PIN_RTOL, abs=0), path
    elif isinstance(old, float):
        assert isinstance(new, float) and abs(new - old) <= 64 * U * abs(old), path
    else:
        assert new == old and type(new) is type(old), path


#: A reliability body's parts that are differences of mean scores (MCB's luck line is the MCB
#: of redrawn outcomes).
_DECOMPOSITION = ("mcb", "dsc", "r_star", "mcb_luck")

#: A paired summary: the weighted mean of per-row score differences, its SE and t.
_PAIRED_SUMMARY = {"mean_diff", "se", "t"}


def _assert_paired_summary(new: dict, old: dict, path: str, rows: int | None) -> None:
    """The mean difference within ``64 u`` times the size of the per-row differences it averages
    (``se sqrt(rows)``, or the mean if larger), and ``t`` within that over SE: a mean of
    differences carries its rows' rounding, not its own. SE within ``64 u sqrt(rows)`` of
    itself: its variance sums the squares of the same differences, so it carries their
    rounding too (a pin at ``64 u`` failed on Linux ARM64 at 1.01 times that bound)."""
    size = max(abs(old["mean_diff"]), old["se"] * math.sqrt(rows or 1))
    assert abs(new["mean_diff"] - old["mean_diff"]) <= 64 * U * size, f"{path}.mean_diff"
    assert abs(new["t"] - old["t"]) <= 64 * U * size / old["se"], f"{path}.t"
    spread = old["se"] * math.sqrt(rows or 1)
    assert abs(new["se"] - old["se"]) <= 64 * U * spread, f"{path}.se"


def _assert_decomposition(new: dict, old: dict, key: str, path: str) -> None:
    """MCB and DSC within ``64 u`` times the mean score's size, and ``R* = (DSC - MCB) / UNC``
    within that over UNC: a difference of mean scores carries their rounding, not its own."""
    size = max(abs(old["mean_score"]), abs(old["unc"]))
    size = size / old["unc"] if key == "r_star" else size
    assert isinstance(new[key], float), path
    assert abs(new[key] - old[key]) <= 64 * U * size, path


@pytest.mark.pins_behaviour
def test_compare_body_is_stage_a_body(calm, halved):
    """Pins Edit against fit's body to stage A's (797ad6bfb) on five splits: held-out rows split
    by a column, the fitted rows, weighted rows with zero weights, and log-normal and Gaussian
    edits. Numbers agree to ``64 u`` times the size of the list they sit in, sup-t values to
    ``SUP_T_PIN_RTOL`` (see there), everything else exactly; the speed-up changed only the
    order sums are taken in. Quantile mode's split tables are newer than stage A and are left
    out (``test_quantile_mode_has_its_own_split_table`` reads them). ``threshold_mode``, the
    By threshold mode's availability, is the one field added since, re-pinned with it alone
    (``test_check_compare_gains_only_threshold_mode`` reads it)."""
    pinned = json.loads(COMPARE_PIN_FIXTURE.read_text(encoding="utf-8"))
    bodies = json.loads(json.dumps(_compare_pin_bodies(calm, halved)))
    curves = [c for b in bodies.values() if b["quantile"] for c in b["quantile"]["curves"].values()]
    for curve in curves:
        curve.pop("segments", None)
    _assert_pinned(bodies, pinned)


def test_compare_body_reads_each_quantile_once(calm, halved, monkeypatch):
    """Each model's quantile at each of the four levels is computed once, and no log score is
    computed: the quantile mode reads the quantiles alone."""
    calls = {"quantile": 0, "log": 0}
    quantile = GammaLS.quantile

    def counted(self, *args, **kwargs):
        calls["quantile"] += 1
        return quantile(self, *args, **kwargs)

    from superglm.distributional.checks import compare as compare_module

    log_score = compare_module._retained_log_score

    def logged(*args, **kwargs):
        calls["log"] += 1
        return log_score(*args, **kwargs)

    monkeypatch.setattr(GammaLS, "quantile", counted)
    monkeypatch.setattr(compare_module, "_retained_log_score", logged)
    assert compare_body(halved, calm.lss, calm.validation, None)["available"]
    assert calls == {"quantile": 2 * len(COMPARE_QUANTILES), "log": 0}


#: Mean and Exceedance reliability's bodies before the speed-up (9f90b02e7), from
#: ``_reliability_pin_bodies``.
RELIABILITY_PIN_FIXTURE = Path(__file__).parent / "fixtures" / "editor_mean_bodies_stage_a2.json"


def _reliability_pin_bodies(calm, halved) -> dict:
    """The bodies the pin reads: a Gamma fit and its edit on held-out rows (band drawn from the
    posterior, the edit's shifted), the fitted rows, held-out rows under prior weights, and
    log-normal and negative binomial fits, each card at a threshold inside the outcomes."""
    rows, fit = calm.validation, calm.lss._require_fitted()
    middle = float(np.median(rows.y))
    rng = np.random.default_rng(15)
    weighted = dataclasses.replace(rows, sample_weight=rng.uniform(0.5, 2.0, rows.n_obs))
    bodies = {
        "fit_held_out": mean_body(calm.lss, None, rows),
        "edit_held_out": mean_body(halved, fit, rows),
        "fit_rows": mean_body(calm.lss, None, calm.train),
        "weighted": mean_body(calm.lss, None, weighted),
        "event_fit": exceedance_body(calm.lss, None, rows, middle),
        "event_edit": exceedance_body(halved, fit, rows, middle),
        "event_weighted": exceedance_body(calm.lss, None, weighted, middle),
    }
    for name, full, _, (_, held), threshold in _family_cases():
        if name in ("lognormal", "nb"):
            bodies[f"{name}_mean"] = mean_body(full, None, held)
            bodies[f"{name}_event"] = exceedance_body(full, None, held, threshold)
    return bodies


@pytest.mark.pins_behaviour
def test_mean_and_exceedance_bodies_are_stage_a2_bodies(calm, halved):
    """Pins Mean and Exceedance reliability's bodies to those before the speed-up (9f90b02e7):
    numbers to ``64 u`` times the size of the list they sit in, flags and counts exactly. The
    speed-up forms each design and each window boundary once; it draws the same numbers."""
    pinned = json.loads(RELIABILITY_PIN_FIXTURE.read_text(encoding="utf-8"))
    _assert_pinned(json.loads(json.dumps(_reliability_pin_bodies(calm, halved))), pinned)


def _two_nb_models():
    rng = np.random.default_rng(8)
    X = pd.DataFrame({"g": rng.choice(GROUPS, 600)})
    mean = np.where(X["g"] == "b", 0.6, 0.25)
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float)
    family = NegativeBinomialLS()
    full = SuperLSS(family, family.mean(cat("g")), family.theta()).fit(X.iloc[:400], y[:400])
    flat = SuperLSS(family, family.mean(), family.theta()).fit(X.iloc[:400], y[:400])
    held = _validation(X.iloc[400:].reset_index(drop=True), y[400:])
    return full, flat, held, (X.iloc[:400], y[:400])


def test_count_family_has_no_quantile_mode():
    """Counts' quantiles take one or two values, so a count family's body has no quantile mode
    and says why; its mean mode reads the Poisson deviance."""
    full, flat, held, _ = _two_nb_models()
    body = compare_body(full, flat, held, None)
    assert body["available"] and body["quantile"] is None
    assert body["quantile_reason"] == (
        "Quantile mode is left out for counts: their quantiles take one or two values, so the "
        "chart would be one or two steps."
    )
    assert body["score_label"] == "Poisson deviance" and body["cells"] == 61


def test_no_edit_and_the_fitted_rows_are_said(calm):
    body = compare_body(calm.lss, calm.lss, calm.validation, None)
    assert body["reason"] == (
        "There is nothing to compare: the current model is the original. Change it in the "
        "Editor and this view shows where these rows prefer the current model or the original."
    )


@pytest.mark.pins_behaviour
def test_split_by_equals_compare_by(calm, halved):
    """A column the model does not read, by level: each group's difference, SE and t are
    ``compare``'s by segment, its weight the group's rows.
    Pins the editor card's split table against ``compare(..., which="gamma")``."""
    rows = _with_columns(calm.validation)
    body = compare_body(halved, calm.lss, rows, "year")
    library = sg.compare(halved, calm.lss, rows.X, rows.y, which="gamma", by="year").by_segment
    assert body["by"]["column"] == "year" and body["by"]["kind"] == "levels"
    segments = body["by"]["segments"]
    assert [segment["label"] for segment in segments] == ["2019", "2020", "2021", "2022"]
    for segment, (year, row) in zip(segments, library.iterrows(), strict=True):
        assert segment["label"] == str(year)
        assert segment["n"] == row["n"] == segment["weight"]
        for key in ("mean_diff", "se", "t"):
            assert segment[key] == row[key]


def test_quantile_mode_has_its_own_split_table(calm):
    """In Quantile mode the split's table reads the level's quantile score, as the chart and its
    total do: each group's difference ± SE is the quantile score's paired difference over its
    rows, from SciPy's Gamma quantiles, with the mean table's label and weight. Sol's case: an
    edit of the CV alone by 1.5 leaves the mean table at zero and moves every quantile score.
    Mutation check: Quantile mode keeps the mean table, which reads 0 at every level."""
    session = _session(calm)
    try:
        curve = session.terms["scale:g"].edited_log_effect
        session.set_values("scale:g", np.arange(curve.size), curve + np.log(1.5))
        edited = model_for_split_scoring(session.model, session.terms)
        rows = _with_columns(calm.validation)
        rows = dataclasses.replace(rows, X=rows.X.assign(one=np.ones(rows.n_obs)))
        X, y = rows.X, rows.y
        parameters = [_lss(m).predict_parameters(X).to_numpy() for m in (edited, calm.lss)]
        for column in ("one", "year"):
            body = compare_body(edited, calm.lss, rows, column)
            mean_table = body["by"]["segments"]
            assert column != "one" or mean_table[0]["mean_diff"] == 0.0
            labels = X[column].to_numpy()
            for level in COMPARE_QUANTILES:
                a, b = (
                    stats.gamma.ppf(level, 1 / t[:, 1] ** 2, scale=t[:, 0] * t[:, 1] ** 2)
                    for t in parameters
                )
                d = _pinball(a, y, level) - _pinball(b, y, level)
                table = body["quantile"]["curves"][str(level)]["segments"]
                assert [(g["label"], g["weight"]) for g in table] == [
                    (g["label"], g["weight"]) for g in mean_table
                ]
                for group, value in zip(table, sorted(set(labels)), strict=True):
                    inside = d[labels == value]
                    assert group["n"] == inside.size
                    assert group["mean_diff"] == pytest.approx(inside.mean(), rel=1e-9, abs=0)
                    se = inside.std(ddof=1) / np.sqrt(inside.size)
                    assert group["se"] == pytest.approx(se, rel=1e-9, abs=0)
    finally:
        _close_widgets(session)


@pytest.mark.pins_behaviour
def test_split_by_bands_a_numeric_column(calm, halved):
    """A numeric column of more than 30 values is cut into five bands of equal weight, each
    labelled by its least and greatest value.
    Pins the editor card's banded split against ``compare(..., which="gamma")``."""
    rows = _with_columns(calm.validation)
    body = compare_body(halved, calm.lss, rows, "z")
    z = rows.X["z"].to_numpy()
    band = np.empty(len(z), dtype=int)
    band[np.argsort(z, kind="stable")] = np.arange(len(z)) * 5 // len(z)
    labels = np.array([f"{z[band == k].min():.6g} to {z[band == k].max():.6g}" for k in band])
    library = sg.compare(halved, calm.lss, rows.X, rows.y, which="gamma", by=labels).by_segment
    segments = body["by"]["segments"]
    assert body["by"]["kind"] == "number"
    assert [segment["label"] for segment in segments] == [
        f"{z[band == k].min():.6g} to {z[band == k].max():.6g}" for k in range(5)
    ]
    for segment in segments:
        row = library.loc[segment["label"]]
        assert segment["n"] == row["n"] == segment["weight"] == len(z) // 5
        assert segment["mean_diff"] == row["mean_diff"] and segment["se"] == row["se"]


@pytest.mark.pins_behaviour
def test_split_groups_keep_their_identities_when_their_names_read_alike(calm, halved):
    """Rows are grouped by value, never by the text the table writes. Numbers whose six-figure
    texts coincide (Sol's 0.12345671 and 0.12345672, Codex's 1.0000001 and 1.0000002) are two
    groups of half the rows, each written in full with ``compare``'s numbers for its value, and
    a literal "(missing)" level and missing values are two groups. Mutation check: grouping by
    the written text gives one group of every row and one of none.
    Pins the editor card's segment values against ``compare(..., which="gamma")``."""
    rows = calm.validation
    n = rows.n_obs
    alternate = np.arange(n) % 2 == 0
    for pair in ((0.12345671, 0.12345672), (1.0000001, 1.0000002)):
        z = np.where(alternate, *pair)
        split = dataclasses.replace(rows, X=rows.X.assign(z=z))
        segments = compare_body(halved, calm.lss, split, "z")["by"]["segments"]
        library = sg.compare(halved, calm.lss, split.X, split.y, which="gamma", by=z).by_segment
        assert [segment["label"] for segment in segments] == [repr(value) for value in pair]
        for segment, (_, row) in zip(segments, library.iterrows(), strict=True):
            assert segment["n"] == row["n"] == segment["weight"] == n // 2
            assert [segment[key] for key in ("mean_diff", "se", "t")] == [
                row[key] for key in ("mean_diff", "se", "t")
            ]
    holes = np.where(alternate, "(missing)", None).astype(object)
    split = dataclasses.replace(rows, X=rows.X.assign(hole=holes))
    segments = compare_body(halved, calm.lss, split, "hole")["by"]["segments"]
    labels = np.where(alternate, "a literal level", "a missing value")
    library = sg.compare(halved, calm.lss, split.X, split.y, which="gamma", by=labels).by_segment
    assert [segment["n"] for segment in segments] == [n // 2, n // 2]
    assert [segment["mean_diff"] for segment in segments] == list(library["mean_diff"])


def test_split_by_a_column_whose_values_sit_only_on_rows_of_no_weight(calm, halved):
    """A numeric column of more than 30 values, each on a row of weight zero, with every
    weighted row missing (Sol's case: 0 to 30 on the first 31 rows): its one band has no weight
    and reads None, and the missing group holds every scored row with the overall difference.
    Mutation check: cutting bands from no retained value raises IndexError."""
    rows = calm.validation
    n = rows.n_obs
    z = np.full(n, np.nan)
    z[:31] = np.arange(31)
    weight = np.where(np.arange(n) < 31, 0.0, 1.0)
    split = dataclasses.replace(rows, X=rows.X.assign(z=z), sample_weight=weight)
    body = compare_body(halved, calm.lss, split, "z")
    assert body["by"]["kind"] == "number"
    first, last = body["by"]["segments"]
    assert first == {
        "label": "0 to 30", "n": 0, "mean_diff": None, "se": None, "t": None, "weight": 0.0,
    }  # fmt: skip
    assert last["label"] == "(missing)" and last["n"] == last["weight"] == n - 31
    assert [last[key] for key in ("mean_diff", "se", "t")] == [
        body["overall"][key] for key in ("mean_diff", "se", "t")
    ]


def test_split_by_refuses_a_wide_text_column(calm, halved):
    rows = _with_columns(calm.validation)
    assert compare_body(halved, calm.lss, rows, "code")["reason"] == (
        "code has 40 values; Split the gap by reads at most 30 groups. Pick a column with fewer "
        "values."
    )
    assert compare_body(halved, calm.lss, rows, "region")["reason"] == (
        "These rows have no column region. Pick another."
    )


@pytest.mark.pins_behaviour
def test_split_by_missing_values_are_one_segment(calm, halved):
    """A missing label is one group, "(missing)", after the levels.
    Pins the editor card's missing-value segment against ``compare(..., which="gamma")``."""
    rows = _with_columns(calm.validation)
    body = compare_body(halved, calm.lss, rows, "hole")
    labels = rows.X["hole"].fillna("(missing)").to_numpy()
    library = sg.compare(halved, calm.lss, rows.X, rows.y, which="gamma", by=labels).by_segment
    segments = body["by"]["segments"]
    assert [segment["label"] for segment in segments] == ["u", "v", "(missing)"]
    for segment in segments:
        assert segment["mean_diff"] == library.loc[segment["label"], "mean_diff"]


@pytest.mark.pins_behaviour
def test_split_segment_of_zero_weight_reads_none(calm, halved):
    """A group whose rows all have weight zero has no rows to read: its numbers are None and
    its weight 0, and the other groups read the rows of weight.
    Pins the editor card's zero-weight segment handling against ``compare(..., which="gamma")``."""
    rows = _with_columns(calm.validation)
    weights = np.where(rows.X["year"] == 2022, 0.0, 1.0)
    weighted = dataclasses.replace(rows, sample_weight=weights)
    segments = compare_body(halved, calm.lss, weighted, "year")["by"]["segments"]
    assert segments[-1] == {
        "label": "2022", "n": 0, "mean_diff": None, "se": None, "t": None, "weight": 0.0,
    }  # fmt: skip
    kept = rows.X["year"] != 2022
    library = sg.compare(
        halved, calm.lss, rows.X[kept], rows.y[kept.to_numpy()], which="gamma", by="year"
    ).by_segment
    np.testing.assert_allclose(
        [s["mean_diff"] for s in segments[:3]], library["mean_diff"], rtol=1e-12, atol=0
    )


def test_unscorable_split_gives_every_new_card_the_split_sentence(calm, halved):
    """A level the fit never saw: every new card gives the sentence Validation and the other
    checks give, never an internal editor error."""
    X = calm.validation.X.copy()
    X.loc[:4, "g"] = "unseen"
    rows = dataclasses.replace(calm.validation, X=X)
    sentence = lss_dataset_metrics(calm.lss, rows)["error"]
    assert check_body("check_ae", calm.lss, rows, inputs=["x", "g"])["reason"] == sentence
    assert mean_body(calm.lss, None, rows)["reason"] == sentence
    assert exceedance_body(calm.lss, None, rows, 5.0)["reason"] == sentence
    assert compare_body(halved, calm.lss, rows, None)["reason"] == sentence


def test_payloads_stay_small_at_their_caps(calm, halved):
    """A staircase of 2,000 steps, a split of 30 groups and four quantile levels each send
    well under a megabyte."""
    rng = np.random.default_rng(12)
    n = 2000
    X = pd.DataFrame(
        {"x": rng.uniform(0.0, 1.0, n), "g": rng.choice(GROUPS, n), "k": rng.integers(0, 30, n)}
    )
    # Outcomes equal to the predictions: every prediction is a step of its own.
    y = Forecast.from_model(calm.lss, X, np.ones(n)).mean
    rows = _validation(X, y)
    staircase = mean_body(calm.lss, None, rows)
    assert staircase["cells"] == n
    assert len(json.dumps(staircase, allow_nan=False)) < 1_000_000
    gap = compare_body(halved, calm.lss, rows, "k")
    assert len(gap["by"]["segments"]) == 30 and len(gap["quantile"]["curves"]) == 4
    assert len(json.dumps(gap, allow_nan=False)) < 1_000_000


def _family_cases():
    """A fitted model and an intercept-only one for each family read here, with their splits."""
    rng = np.random.default_rng(21)
    n = 500
    X = pd.DataFrame({"g": rng.choice(GROUPS, n)})
    level = np.where(X["g"] == "b", 1.5, 1.0)
    cases = {
        "gamma": (GammaLS(), rng.gamma(4.0, 2.0 * level / 4.0), "scale"),
        "lognormal": (LogNormalLS(), 2.0 * level * np.exp(0.4 * rng.normal(size=n)), "scale"),
        "nb": (NegativeBinomialLS(), rng.negative_binomial(2.0, 2.0 / (2.0 + level)) * 1.0, "theta"),
        "gaussian": (GaussianLS(), 3.0 * level + rng.normal(size=n), "scale"),
    }  # fmt: skip
    for name, (family, y, spread) in cases.items():
        first = "location" if name == "gaussian" else "mean"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full = SuperLSS(
                family, getattr(family, first)(cat("g")), getattr(family, spread)()
            ).fit(X.iloc[:300], y[:300])
            flat = SuperLSS(family, getattr(family, first)(), getattr(family, spread)()).fit(
                X.iloc[:300], y[:300]
            )
        train = EvaluationDataset(name="train", label="Train", X=X.iloc[:300], y=y[:300])
        held = _validation(X.iloc[300:].reset_index(drop=True), y[300:])
        yield name, full, flat, (train, held), float(np.median(y))


def test_no_body_string_holds_a_banned_word():
    """Every string of every body, keys included: four families, counts and amounts, the fitted
    and the held-out rows, and the sentences of an event no row reaches and of no edit."""
    found = []
    for _, full, flat, splits, middle in _family_cases():
        for rows in splits:
            bodies = [
                mean_body(full, None, rows),
                exceedance_body(full, None, rows, middle),
                exceedance_body(full, None, rows, 1e12),
                compare_body(full, flat, rows, "g"),
                compare_body(full, full, rows, None),
            ]
            assert all(body["available"] for body in (bodies[0], bodies[1], bodies[3]))
            found.extend(_strings(bodies, []))
    words = {word for text in found for word in _banned(text)}
    assert words == set(), words


# --------------------------------------------------------------------------- #
# The check lane, keys and snapshot
# --------------------------------------------------------------------------- #


def test_report_round_trips_each_new_kind(calm):
    """After an edit, each new kind's ``/report`` names its arguments and carries the bodies the
    module gives: the edit's drawn from the fit's posterior, the fit's beside it, and Edit
    against fit's one body with no fitted half."""
    session = _session(calm)
    try:
        widget = session.widget()
        _halved(session)
        edited, _ = widget._current_model_for_evidence(statistics=False)
        fit = _lss(session.model)._require_fitted()
        rows = session._evaluation_data["validation"]
        expected = {
            "check_mean": ((), mean_body(edited, fit, rows), mean_body(calm.lss, None, rows)),
            "check_exceedance": (
                ("5",),
                exceedance_body(edited, fit, rows, 5.0),
                exceedance_body(calm.lss, None, rows, 5.0),
            ),
            "check_compare": (("g",), compare_body(edited, fit, rows, "g"), None),
        }
        for report, (inputs, ours, theirs) in expected.items():
            payload = _ask(widget, report, inputs=list(inputs))
            json.dumps(payload, allow_nan=False)
            assert payload["report"] == report and payload["compares_edit"] is True
            assert payload.get("inputs") == (list(inputs) if report in GRAPH_ARGUMENTS else None)
            assert payload["models"] == {"edited": ours, "original": theirs}, report
            assert payload["available"] is True
    finally:
        _close_widgets(session)


def test_threshold_text_is_canonical_and_refused_when_not_finite(calm):
    """Texts of one number name one graph: one fitted body is kept for them. Text that reads as
    no finite number is refused in words."""
    session = _session(calm)
    try:
        widget = session.widget()
        _average(session, 6)
        for text in ("5", "5.0", "5e0", "+5.000"):
            payload = _ask(widget, "check_exceedance", inputs=[text])
            assert payload["inputs"] == [text]
            assert payload["models"]["edited"]["threshold"] == 5.0
        held = [key for key in widget._original_checks if key[0] == "check_exceedance"]
        assert held == [("check_exceedance", ("5.0",), "validation")]
        for text in ("inf", "-inf", "nan", "five", ""):
            with pytest.raises(EditorValueError, match="The threshold must be a finite number"):
                _ask(widget, "check_exceedance", inputs=[text])
        with pytest.raises(EditorValueError, match="check_compare report reads 0 or 1 inputs"):
            _ask(widget, "check_compare", inputs=["g", "x"])
    finally:
        _close_widgets(session)


def test_inputs_join_the_job_key_for_new_kinds(calm):
    """Two thresholds asked in turn each get their own bodies, the fitted one from the cache of
    fitted bodies included. Mutation check: a key without the threshold serves the second the
    first's fitted body."""
    session = _session(calm)
    try:
        widget = session.widget()
        _average(session, 6)
        first = _ask(widget, "check_exceedance", inputs=["5"])["models"]
        second = _ask(widget, "check_exceedance", inputs=["8"])["models"]
        assert first["original"]["event_label"] == "at least 5"
        assert second["original"]["event_label"] == "at least 8"
        assert second["edited"]["threshold"] == second["original"]["threshold"] == 8.0
    finally:
        _close_widgets(session)


def test_snapshot_lists_response_kind_and_split_columns(calm):
    session = _session(calm)
    try:
        state = session.widget()._state()
        assert state["response_kind"] == "amount"
        assert state["split_columns"] == [
            {"name": "x", "kind": "number"},
            {"name": "g", "kind": "levels"},
        ]
    finally:
        _close_widgets(session)
    full, _, held, fitted_rows = _two_nb_models()
    session = EditorSession.from_model(
        full, train_data=fitted_rows, validation_data=(held.X, held.y)
    )
    try:
        assert session.widget()._state()["response_kind"] == "count"
    finally:
        _close_widgets(session)


@pytest.fixture(scope="module")
def poisson_session():
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 800), "g": rng.choice(GROUPS, 800)})
    y = rng.poisson(np.exp(0.3 + np.sin(2.0 * np.pi * X["x"]) + 0.4 * (X["g"] == "b")))
    features = {"x": Spline(n_knots=6), "g": Categorical(base="first")}
    glm = SuperGLM(family="poisson", selection_penalty=0.0, features=features).fit(X, y * 1.0)
    session = EditorSession.from_model(
        glm,
        terms=["x", "g"],
        train_data=(X.iloc[:500], y[:500] * 1.0),
        validation_data=(X.iloc[500:].reset_index(drop=True), y[500:] * 1.0),
    )
    yield session
    _close_widgets(session)


@pytest.mark.pins_behaviour
def test_glm_offers_no_mean_cards(poisson_session):
    """Pins that a SuperGLM's check lane stays closed: no card is offered, the snapshot names no
    outcome kind or split columns, and a card asked for says it reads SuperLSS models."""
    widget = poisson_session.widget()
    state = widget._state()
    assert state["checks"] == [] and offered_checks(poisson_session.model) == []
    assert "response_kind" not in state and "split_columns" not in state
    for report, inputs in (("check_mean", []), ("check_exceedance", ["2"]), ("check_compare", [])):
        assert _ask(widget, report, inputs=inputs)["reason"] == checks._NOT_LSS


def test_fitted_mean_body_is_cached_per_fit_and_dropped_on_a_refit(calm, monkeypatch):
    """The fitted model's Mean reliability is read once per fit: asked again it comes from the
    cache, and once the fit is replaced in place (the same coefficients, another covariance) it
    is read again from the new fit. Mutation check: a cached body kept without its fit's
    identity serves the old covariance's band."""
    lss = copy.deepcopy(calm.lss)
    session = _session(calm._replace(lss=lss))
    read = []
    real = mean_checks.report_body

    def counted(report, model, dataset, graph_inputs, **kwargs):
        read.append(kwargs["scored"])
        return real(report, model, dataset, graph_inputs, **kwargs)

    monkeypatch.setattr(mean_checks, "report_body", counted)
    try:
        widget = session.widget()
        _average(session, 6)
        fit = lss._require_fitted()
        first = _ask(widget, "check_mean")["models"]["original"]
        _ask(widget, "check_mean")
        assert sum(scored is fit for scored in read) == 1
        lss._model = _with_covariance(lss, 9.0)
        after = _ask(widget, "check_mean")["models"]["original"]
        assert sum(scored is lss._model for scored in read) == 1
        assert after["reliability"]["blocks"]["upper"] != first["reliability"]["blocks"]["upper"]
        assert after == mean_body(lss, None, session._evaluation_data["validation"])
    finally:
        _close_widgets(session)


@pytest.mark.pins_behaviour
def test_pr_a_and_pr_c_payloads_unchanged(calm):
    """Pins the payloads of PR C's three checks (residuals by input, the residual map and the
    worm plot) on the calm fit's held-out split, as master gave them before the mean cards;
    PR A's four are pinned by ``test_the_assess_checks_fixture_is_current``."""
    from tests.test_editor_checks import _assert_close_json

    stored = json.loads(PR_C_FIXTURE.read_text(encoding="utf-8"))
    _assert_close_json(stored, _pr_c_payloads(calm))


def _pr_c_payloads(calm) -> dict:
    """PR C's three payloads, as fitted and as edited (the Mean's curve halved)."""
    asks = {
        "check_residuals": [],
        "check_residual_map": ["x", "g"],
        "check_worm": ["g"],
    }
    cases = {}
    for name, edit in (("calm", None), ("edited", _halved)):
        session = _session(calm)
        try:
            widget = session.widget()
            if edit is not None:
                edit(session)
            answers = {
                report: _ask(widget, report, inputs=inputs) for report, inputs in asks.items()
            }
        finally:
            _close_widgets(session)
        for answer in answers.values():
            for key in ("model_revision", "request_sequence", "in_force"):
                answer.pop(key)
            del answer["split"]["rows_id"]
        cases[name] = answers
    return json.loads(json.dumps(cases, allow_nan=False))


# --------------------------------------------------------------------------- #
# The Validation "± SE"
# --------------------------------------------------------------------------- #


def test_validation_se_equals_compare_on_the_split(calm, poisson_session):
    """The ± is in the table's own scale. A SuperLSS's log score and CRPS are means per row:
    their change and SE are ``compare``'s, and the change is the cell's. A SuperGLM's Deviance is
    a total: its change and SE are ``compare``'s per unit of weight times the split's weight,
    and the change is the cell's Δ; ``per_weight`` keeps the per-weight figures. Mutation check:
    the per-weight figures in the total's cell are 500 times too small."""
    session = _session(calm)
    try:
        widget = session.widget()
        _halved(session)
        edited, _ = widget._current_model_for_evidence(statistics=False)
        row = next(r for r in _ask(widget, "validation")["splits"] if r["name"] == "validation")
    finally:
        _close_widgets(session)
    X, y = calm.validation.X, calm.validation.y
    for metric, which in (("log_score", "log"), ("crps", "crps")):  # means per row
        overall = sg.compare(_lss(edited), calm.lss, X, y, which=which).overall
        paired = row["metrics"]["paired"][metric]
        assert paired == {
            "difference": overall["mean_diff"],
            "se": overall["se"],
            "t": overall["t"],
            "n": overall["n"],
            "per_weight": None,
        }
        scale = abs(row["metrics"]["edited"][metric])
        assert abs(paired["difference"] - row["metrics"]["delta"][metric]) <= 1e-12 * scale

    widget = poisson_session.widget()
    poisson_session.select_indices("x", [3, 4])
    poisson_session.shift("x", 0.3)
    try:
        edited, _ = widget._current_model_for_evidence(statistics=False)
        rows = {r["name"]: r for r in _ask(widget, "validation")["splits"]}
    finally:
        poisson_session.undo()
    held = poisson_session._evaluation_data["validation"]
    overall = sg.compare(edited, poisson_session.reference_model, held.X, held.y).overall
    paired = rows["validation"]["metrics"]["paired"]["deviance"]  # a total over the split
    total = float(held.n_obs)  # unit weights: the split's weight is its rows
    assert paired["difference"] == pytest.approx(
        rows["validation"]["metrics"]["delta"]["deviance"], rel=1e-9
    )
    assert paired["se"] == overall["se"] * total
    assert paired["per_weight"] == {"mean_diff": overall["mean_diff"], "se": overall["se"]}
    assert (paired["t"], paired["n"]) == (overall["t"], overall["n"])
    assert "paired" not in rows["train"]["metrics"]


def test_validation_pairs_the_scores_it_formed(calm, monkeypatch):
    """With an edit, Validation scores each model's CRPS once per split, four in all; the ±
    pairs the held-out scores those formed rather than scoring the rows again, with the same
    numbers ``compare`` gives (``test_validation_se_equals_compare_on_the_split``). Mutation
    check: the ± scored through ``compare`` makes six."""
    from superglm.distributional.checks import compare as compare_module
    from superglm.distributional.checks import scores as scores_module
    from superglm.editor.lss import validation as validation_module

    calls = []
    crps = scores_module._retained_crps

    def counted(*args, **kwargs):
        calls.append(1)
        return crps(*args, **kwargs)

    for module in (scores_module, compare_module, validation_module):
        monkeypatch.setattr(module, "_retained_crps", counted, raising=False)
    session = _session(calm)
    try:
        widget = session.widget()
        _halved(session)
        row = next(r for r in _ask(widget, "validation")["splits"] if r["name"] == "validation")
    finally:
        _close_widgets(session)
    assert set(row["metrics"]["paired"]) == {"log_score", "crps"}
    assert len(calls) == 4


def test_train_row_has_no_se(calm):
    """On the rows the model was fitted on, a paired SE understates the noise: no ±."""
    session = _session(calm)
    try:
        widget = session.widget()
        _halved(session)
        rows = {r["name"]: r for r in _ask(widget, "validation")["splits"]}
    finally:
        _close_widgets(session)
    assert "paired" not in rows["train"]["metrics"]
    assert set(rows["validation"]["metrics"]["paired"]) == {"log_score", "crps"}


@pytest.mark.parametrize("family", ["nb2", "nb2_near_poisson", "binomial"])
def test_family_without_its_deviance_in_compare_has_no_se(family):
    """``compare`` scores no NB2 or binomial deviance row by row as the table sums it, so those
    families' Deviance has no ±; an NB2 whose ``theta`` of 1e13 makes its variance agree with
    the Poisson's near means of 1 and 2 is still an NB2. Mutation check: reading the family
    by its variance at 1 and 2 gives that NB2 the Poisson deviance's SE (Sol's case)."""
    rng = np.random.default_rng(4)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 600)})
    mean = np.exp(-0.5 + X["x"].to_numpy())
    y = (
        rng.binomial(1, mean / (1.0 + mean))
        if family == "binomial"
        else rng.negative_binomial(3.0, 3.0 / (3.0 + mean))
    ) * 1.0
    thetas = {"nb2": 3.0, "nb2_near_poisson": 1e13}
    law = sg.families.nb2(theta=thetas[family]) if family in thetas else family
    glm = SuperGLM(family=law, selection_penalty=0.0, features={"x": Spline(n_knots=5)}).fit(
        X.iloc[:400], y[:400]
    )
    session = EditorSession.from_model(
        glm, terms=["x"], validation_data=(X.iloc[400:].reset_index(drop=True), y[400:])
    )
    try:
        widget = session.widget()
        session.select_indices("x", [2, 3])
        session.shift("x", 0.2)
        row = next(r for r in _ask(widget, "validation")["splits"] if r["name"] == "validation")
    finally:
        _close_widgets(session)
    assert row["metrics"]["delta"]["deviance"] != 0.0
    assert "paired" not in row["metrics"]


# --------------------------------------------------------------------------- #
# The refit's share
# --------------------------------------------------------------------------- #


def _refit_expected(session, widget) -> dict:
    """``refit_undo`` on the refit's rows: the refit predicted with the edited terms as its
    offset, the fit in force and the edited model with the rows' own."""
    X_ref, _, w_ref, base = session._resolve_refit_data(None, None, None, None)
    held = session.edited_offset(widget._offset_refit_terms, X=X_ref)
    held = held if base is None else np.asarray(base) + held
    edited = model_for_split_scoring(
        session.model, session.terms, edited_statistics_dataset(session)
    )
    moved = widget._offset_refit_model.predict(X_ref, held)
    share = refit_undo(session.model, edited, moved, X_ref, sample_weight=w_ref, offset=base)
    return {key: share.to_json()[key] for key in ("share", "se", "n_rows")}


def test_refit_payload_carries_the_share_refit_undo_gives(poisson_session):
    """ "Refit offsets" answers with the share of the edit the refit undid, as ``refit_undo``
    gives it on the refit's rows, and the refit's summary keeps it while the refit stands.
    Mutation check: the edited model and the refit swapped give another share."""
    widget = EditorWidget(poisson_session)
    try:
        poisson_session.select_indices("x", [3, 4])
        poisson_session.shift("x", 0.3)
        payload = widget._refit_offset("fit")
        assert payload["refit_undo"] == _refit_expected(poisson_session, widget)
        assert 0.0 < payload["refit_undo"]["share"] < 1.0
        assert widget._summary("refit")["refit_undo"] == payload["refit_undo"]
    finally:
        poisson_session.undo()
        widget.close()


def test_refit_payload_without_a_moving_edit_has_no_share(poisson_session, monkeypatch):
    """An edit that moves no prediction has no share to read: the payload carries None. Forced
    by an edited model equal to the fit."""
    widget = EditorWidget(poisson_session)
    monkeypatch.setattr(
        widget_module, "model_for_split_scoring", lambda model, terms, dataset=None: model
    )
    try:
        poisson_session.select_indices("x", [3, 4])
        poisson_session.shift("x", 0.3)
        assert widget._refit_offset("fit")["refit_undo"] is None
    finally:
        poisson_session.undo()
        widget.close()


def test_an_unseen_level_draws_anew_in_every_block_of_draws(monkeypatch):
    """A user checking unseen random-effect levels across draw blocks would get repeated draws between blocks (replicates 0 and 30 identical) if every block reused the same seed."""
    monkeypatch.setattr(mean_checks, "_DRAW_BLOCK_FLOATS", 60)
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"g": np.repeat(np.arange(20), 10).astype(str)})
    y = rng.gamma(5.0, np.exp(rng.normal(0.0, 0.6, 20)).repeat(10) / 5.0)
    fit = SuperLSS(GammaLS(), mean=[sg.re("g")]).fit_reml(X, y)._model
    rows = SimpleNamespace(positions=np.arange(1), frame=as_eager_frame(X[:1].assign(g="new")))
    rows.offsets = None
    draws = posterior_draws(fit, 90)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        blocks = mean_checks._DrawBlocks(fit, rows, draws, None)
        known = draws.coefficients[:, 0]
        effect = np.array([np.log(blocks(b)[0, 0]) for b in range(90)]) - known
    assert blocks.size == 30
    assert np.unique(effect.round(9)).size == 90
    lam = fit.lambdas["mean:g#wiggle"]
    assert np.std(effect) == pytest.approx(lam**-0.5, rel=0.25)
