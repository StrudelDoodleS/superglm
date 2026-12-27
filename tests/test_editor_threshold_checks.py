"""The editor's threshold views (Calibration by threshold, Edit against fit's By threshold mode)
against the library, independent references and the check lane's rules.

Acceptance row 29 of the model-checking scope: the bodies equal ``crps_by_threshold``'s and
``compare``'s payloads, and Calibration by threshold flags about one calibrated model in twenty.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import threading
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import GammaLS, SuperLSS, s
from superglm.distributional.families.tweedie import TweedieLSS
from superglm.distributional.kernels._common import UnrepresentableLawError
from superglm.distributional.posterior import posterior_draws, posterior_parameters
from superglm.editor import EditorSession, checks, mean_checks, threshold_checks
from superglm.editor import widget as widget_module
from superglm.editor.checks import GRAPH_FACETS, check_body, offered_checks
from superglm.editor.cv import InForce
from superglm.editor.errors import EditorValueError
from superglm.editor.evaluation import EvaluationDataset
from superglm.editor.lss.validation import lss_dataset_metrics
from superglm.editor.mean_checks import compare_body
from superglm.editor.threshold_checks import (
    THRESHOLD_REPORTS,
    calibration_body,
    compare_threshold_body,
    threshold_mode,
)
from tests.test_editor_checks import (
    GROUPS,
    _ask,
    _average,
    _calm_case,
    _close_widgets,
    _session,
    _validation,
    _with_covariance,
)
from tests.test_editor_mean_checks import (
    _banned,
    _family_cases,
    _halved,
    _strings,
    _two_nb_models,
    _with_columns,
)

#: The unit roundoff of float64.
U = 2.0**-53


@pytest.fixture(scope="module")
def calm():
    return _calm_case()


@pytest.fixture(scope="module")
def halved(calm):
    """The calm fit with the Mean's curve in ``x`` halved about its mean, as the editor reads it."""
    from superglm.editor.apply import model_for_split_scoring

    session = _session(calm)
    _halved(session)
    yield model_for_split_scoring(session.model, session.terms)
    _close_widgets(session)


def _fitted(model):
    """The fitted model ``model`` is or views."""
    return getattr(model, "lss", model)._require_fitted()


def _library(model, rows, **kwargs):
    """The library's payload on ``rows`` with its notes left to the editor."""
    payload = sg.crps_by_threshold(
        model, rows.X, rows.y, sample_weight=rows.sample_weight, **kwargs
    ).to_json()
    payload["notes"] = []
    return payload


# --------------------------------------------------------------------------- #
# Row 29: the bodies are the library's payloads
# --------------------------------------------------------------------------- #


def test_calibration_body_equals_library_on_fitted_rows(calm):
    """On the rows the model was fitted on, Calibration by threshold is the library's split at
    200 thresholds and 39 redraws from the model's own law, at the checks' seed; the flag is
    the count of thresholds above the luck line. Mutation check: 99 redraws fail it."""
    body = calibration_body(calm.lss, None, calm.train)
    library = _library(calm.lss, calm.train, decompose=True, n_redraws=39, seed=42)
    assert body["scores"] == library
    assert library["totals"]["a"]["luck_source"] == "model_law"
    assert (body["level_source"], body["n_draws"], body["level_note"]) == ("known", 0, None)
    outside = library["totals"]["a"]["outside"]
    assert (body["available"], body["cells"], body["outside"]) == (True, 200, outside)
    assert body["flagged"] is (outside > 0)
    assert (body["kind"], body["unit_label"], body["notes"]) == ("amount", "per row", [])
    json.dumps(body, allow_nan=False)


def _held_out_sampler(lss, rows, count: int = 39):
    """The held-out luck line's redraws by hand: ``count`` coefficient sets from the fit's
    posterior at fixed smoothing and ``MEAN_SEED``, each pushed to the rows, and each row's
    outcome drawn from its Gamma law there by the generator the library hands the sampler."""
    fit = lss._require_fitted()
    draws = posterior_draws(fit, count, covariance="fixed", seed=mean_checks.MEAN_SEED)
    blocks = posterior_parameters(fit, rows.X, draws, name_levels=False)
    theta = iter(np.concatenate([block for _, block in blocks], axis=1))

    def sampler(rng):
        mean, cv = next(theta).T
        shape = 1.0 / (cv * cv)
        return rng.gamma(shape, mean / shape)

    return sampler


def test_calibration_body_equals_library_with_the_holdout_sampler(calm):
    """On held-out rows the luck line is a holdout predictive check: the body is the library's
    split with ``samplers=`` drawing replicate ``b`` at the fit's posterior draw ``b``, from
    ``MEAN_OUTCOME_SEED``, a stream apart from the coefficients'. Mutation check: the model law
    in place of the sampler moves the luck line and its readings."""
    rows = calm.validation
    body = calibration_body(calm.lss, None, rows)
    library = _library(
        calm.lss, rows, decompose=True, n_redraws=39, seed=mean_checks.MEAN_OUTCOME_SEED,
        samplers={"a": _held_out_sampler(calm.lss, rows)},
    )  # fmt: skip
    assert (body["level_source"], body["n_draws"], body["level_note"]) == ("simulated", 39, None)
    assert library["totals"]["a"]["luck_source"] == "supplied"
    assert body["scores"] == library
    law = _library(calm.lss, rows, decompose=True, seed=42)
    assert body["scores"]["luck_a"] != law["luck_a"]


def test_compare_threshold_body_equals_library(calm, halved):
    """The By threshold mode is the library's pair, edit (``a``) against fit (``b``), at the
    checks' seed; its CRPS line is ``compare(..., which="crps")``'s, edit minus fit, which the
    curves' exact totals give to their rounding. Mutation check: the fit against the edit
    swaps the curves and flips the line's sign."""
    rows = calm.validation
    body = compare_threshold_body(halved, calm.lss, rows, None)
    library = _library(halved, rows, b=calm.lss, seed=42)
    assert body["scores"] == library
    overall = sg.compare(halved, calm.lss, rows.X, rows.y, which="crps").to_json()["overall"]
    assert body["overall"] == overall
    gap = library["totals"]["a"]["crps"] - library["totals"]["b"]["crps"]
    assert abs(overall["mean_diff"] - gap) <= 64 * U * library["totals"]["a"]["crps"]
    assert (body["fitted_rows"], body["by"], body["largest_count"]) == (False, None, None)
    assert (body["flagged"], body["outside"], body["cells"]) == (False, 0, 200)
    assert (body["kind"], body["unit_label"], body["notes"]) == ("amount", "per row", [])
    json.dumps(body, allow_nan=False)


def test_an_edit_reads_its_luck_line_from_the_fits_posterior_shifted_by_the_edit(calm, halved):
    """The edited model's held-out redraws are the fit's posterior draws shifted by the edit,
    so the edit and the fit share their random numbers: the edit's luck line is the library's
    with those redraws, which the shift moves off the fit's."""
    from superglm.editor.mean_checks import _law_sampler, _read, _source

    rows, fit = calm.validation, calm.lss._require_fitted()
    scored = _fitted(halved)
    split = _read("check_threshold_calibration", scored, rows)
    source = _source(scored, fit, rows, split, count=39)
    assert source.kind == "holdout_predictive" and source.count == 39
    build = _law_sampler(scored.family, split.rows)
    replicates = iter(range(39))
    library = _library(
        halved, rows, decompose=True, seed=mean_checks.MEAN_OUTCOME_SEED,
        samplers={"a": lambda rng: build(source.theta(next(replicates)))(rng)},
    )  # fmt: skip
    body = calibration_body(halved, fit, rows)
    assert body["scores"] == library
    shifted = np.asarray(source.theta(0))
    unshifted = np.asarray(_source(fit, fit, rows, split, count=39).theta(0))
    assert not np.array_equal(shifted, unshifted)


@pytest.mark.slow
def test_calibration_flags_about_one_calibrated_book_in_twenty():
    """200 correct GammaLS fits on 400 rows, each read on its own rows (the model law's luck
    line) and on 4,000 held-out rows (the holdout predictive one): each flags between 2% and
    12% of them, near its rank test's ``floor(0.05 * 40) / 40``. Measured: 3.5% on the fitted
    rows and 6.0% held out. Mutation checks: the model law's line on the held-out rows ignores
    the fit's noise and flags 15%; a pointwise line flags 54.5% on the fitted rows and 70%
    held out."""
    flags = {"train": 0, "validation": 0}
    for seed in range(200):
        lss, splits = _known_truth_splits(20261203 + seed)
        for rows in splits:
            body = calibration_body(lss, None, rows)
            assert body["level_source"] == ("known" if rows.name == "train" else "simulated")
            flags[rows.name] += body["flagged"]
    assert all(0.02 <= count / 200 <= 0.12 for count in flags.values()), flags


def _known_truth_splits(seed: int):
    """A GammaLS whose log Mean is linear in ``x`` (in the spline's null space), fitted on 400
    rows (the Train split) and read on 4,000 more from the same law."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 4400)})
    y = rng.gamma(1.0 / 0.36, np.exp(0.5 + X["x"].to_numpy()) * 0.36)
    family = GammaLS()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lss = SuperLSS(family, family.mean(s("x", k=4)), family.scale()).fit(
            X.iloc[:400], y[:400], lambdas={"mean:x#wiggle": 1.0}
        )
    train = EvaluationDataset(name="train", label="Train", X=X.iloc[:400], y=y[:400])
    return lss, (train, _validation(X.iloc[400:].reset_index(drop=True), y[400:]))


def test_count_bodies_read_whole_numbers():
    """A negative binomial's bodies read the whole numbers from 0, each a step to the next, so
    the chart draws bars; both bodies name the most events a row has, which the bars reach.
    Mutation check: a count of the rows' outcomes other than their largest."""
    full, flat, held, _ = _two_nb_models()
    calibration = calibration_body(full, None, held)
    gap = compare_threshold_body(full, flat, held, None)
    for body in (calibration, gap):
        z = body["scores"]["z"]
        assert body["available"] and body["scores"]["lattice"] is True and body["kind"] == "count"
        assert z == list(range(len(z))) and body["cells"] == len(z)
    for body in (calibration, gap):
        assert body["largest_count"] == int(np.max(held.y)) < len(body["scores"]["z"])


def test_a_model_of_events_per_year_reads_amounts():
    """Prior-weighted count models report rate thresholds as amounts rather than integer events.

    Prevents the editor threshold cards from labelling rates per unit weight as raw event
    counts. Mutation check: inspecting the family kind alone returns ``"count"``.
    """
    full, flat, held, _ = _two_nb_models()
    yearly = dataclasses.replace(held, y=held.y / 0.5, sample_weight=np.full(held.n_obs, 0.5))
    for body in (
        calibration_body(full, None, yearly),
        compare_threshold_body(full, flat, yearly, None),
    ):
        assert body["available"] and body["kind"] == "amount" and not body["scores"]["lattice"]


def test_count_calibration_names_a_largest_count_its_unc_cannot_place():
    """Every Validation row at 30 events makes UNC 0 at every count, so UNC cannot place the
    largest observed count; Calibration by threshold names it, as By threshold does, and the
    bars reach it. Mutation check: leaving ``largest_count`` out of the body."""
    full, _, held, _ = _two_nb_models()
    body = calibration_body(full, None, dataclasses.replace(held, y=np.full(held.n_obs, 30.0)))
    assert set(body["scores"]["unc"]) == {0.0}
    assert body["largest_count"] == 30
    assert body["scores"]["z"][-1] >= 30


#: The node tests' TweedieLSS bodies, which ``_tweedie_bodies`` writes.
TWEEDIE_FIXTURE = Path(__file__).parent / "editor_frontend" / "fixtures" / "threshold_tweedie.json"


def _tweedie_bodies() -> dict[str, dict]:
    """A TweedieLSS with its Mean by group, fitted on 300 rows with about 30% zeros, against the
    flat fit, read on 200 held-out rows where half the positive outcomes are 0: both
    threshold bodies. The fixture holds ``json.dumps`` of this."""
    rng = np.random.default_rng(23)
    X = pd.DataFrame({"g": rng.choice(GROUPS, 500)})
    y = rng.gamma(2.0, np.where(X["g"] == "b", 1.5, 1.0) / 2.0) * (rng.uniform(size=500) < 0.7)
    held_y = np.where(rng.uniform(size=200) < 0.5, 0.0, y[300:])
    family = TweedieLSS()
    full, flat = (
        SuperLSS(family, family.mu(*terms), family.phi(), family.p()).fit(X.iloc[:300], y[:300])
        for terms in ((sg.cat("g"),), ())
    )
    held = _validation(X.iloc[300:].reset_index(drop=True), held_y)
    return {
        "calibration": calibration_body(full, None, held),
        "compare": compare_threshold_body(full, flat, held, None),
    }


def test_a_tweedie_law_reads_its_zero_threshold():
    """TweedieLSS outcomes start at 0, where its law has an atom: its default thresholds start
    at 0, never below, and the threshold at 0 carries the zeros' Brier score and UNC. Here the
    held-out rows hold more zeros than the fit expects, so MCB at 0 is above its luck line and
    the card counts it. The node fixture is these bodies. Mutation check: the law's support
    read from the family's (absent) support object, the old ``-inf``, starts the grid below 0."""
    bodies = _tweedie_bodies()
    calibration, compare = bodies["calibration"], bodies["compare"]
    for body in bodies.values():
        assert body["available"] and body["kind"] == "amount"
        assert body["scores"]["z"][0] == 0.0 and min(body["scores"]["z"]) == 0.0
    scores = calibration["scores"]
    assert scores["brier_a"][0] > 0.0 and scores["unc"][0] > 0.0
    assert scores["mcb_a"][0] > scores["luck_a"][0] and calibration["outside"] > 0
    assert calibration["above_luck"]["low"] == 0.0
    assert compare["scores"]["brier_a"][0] > 0.0 and compare["scores"]["brier_b"][0] > 0.0
    stored = json.loads(TWEEDIE_FIXTURE.read_text(encoding="utf-8"))
    for name, body in bodies.items():
        assert stored[name]["outside"] == body["outside"]
        np.testing.assert_allclose(
            stored[name]["scores"]["z"], body["scores"]["z"], rtol=1e-9, atol=0
        )


def test_the_card_reads_where_mcb_is_above_its_luck_line():
    """``above_luck`` is the lowest and highest threshold whose MCB is above its luck line, the
    stretches of neighbouring thresholds they make, and the share of rows from the lowest to the
    highest, each row counted by its frequency weight, a count law's from the floor of the lowest;
    a threshold with no finite MCB or luck is not above, and none above is ``None``. Mutation
    checks: the rows counted once each, the stretches counted as thresholds, or a count range
    started at its lowest threshold."""
    from types import SimpleNamespace

    nan = float("nan")
    scores = SimpleNamespace(
        z=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        mcb_a=[0.1, 0.5, 0.6, 0.2, 0.7, nan, 0.9],
        luck_a=[0.2, 0.4, 0.4, 0.3, 0.3, 0.1, nan],
    )
    rows = SimpleNamespace(
        response=np.array([0.0, 1.5, 2.0, 4.0, 4.5, 9.0]),
        weights=np.array([1.0, 3.0, 1.0, 2.0, 1.0, 2.0]),
        semantics="frequency",
    )
    above = threshold_checks._above_luck(scores, rows, counts=False)
    assert above == {"low": 1.0, "high": 4.0, "stretches": 2, "share": 6.0 / 10.0}
    prior = SimpleNamespace(**{**vars(rows), "semantics": "prior"})
    assert threshold_checks._above_luck(scores, prior, counts=False)["share"] == 3.0 / 6.0
    below = SimpleNamespace(z=scores.z, mcb_a=[0.1] * 7, luck_a=[0.2] * 7)
    assert threshold_checks._above_luck(below, rows, counts=False) is None
    # A count threshold between whole numbers asks "at most floor(z) events": the range of a
    # count law starts at the floor of its lowest threshold, the count the card names.
    wide = SimpleNamespace(z=[10.3, 51.5], mcb_a=[0.5, 0.5], luck_a=[0.1, 0.1])
    counted = SimpleNamespace(
        response=np.array([10.0, 2050.0]), weights=np.ones(2), semantics="prior"
    )
    assert threshold_checks._above_luck(wide, counted, counts=True)["share"] == 0.5
    assert threshold_checks._above_luck(wide, counted, counts=False)["share"] == 0.0


def test_threshold_split_equals_compare_by(calm, halved):
    """Split the gap by a column the model does not read: each group's CRPS difference, SE and
    t are ``compare(..., which="crps")``'s by segment, its weight the group's rows. A group of
    rows of weight zero only reads ``None``, and rows with no label are one group, last."""
    rows = _with_columns(calm.validation)
    weights = np.where(rows.X["year"] == 2019, 0.0, 1.0)
    rows = dataclasses.replace(rows, sample_weight=weights)
    body = compare_threshold_body(halved, calm.lss, rows, "hole")
    assert body["by"]["column"] == "hole" and body["by"]["kind"] == "levels"
    labels = [segment["label"] for segment in body["by"]["segments"]]
    assert labels == ["u", "v", "(missing)"]
    codes = rows.X["hole"].map({"u": 0, "v": 1}).fillna(2).to_numpy()
    library = sg.compare(
        halved, calm.lss, rows.X, rows.y, which="crps", by=codes, sample_weight=weights
    ).by_segment
    for code, segment in enumerate(body["by"]["segments"]):
        expected = library.loc[code]
        assert segment["n"] == int(expected["n"])
        assert segment["weight"] == float(np.sum(weights[codes == code]))
        for key in ("mean_diff", "se", "t"):
            assert segment[key] == pytest.approx(float(expected[key]), rel=1e-12, abs=0)
    years = compare_threshold_body(halved, calm.lss, rows, "year")["by"]["segments"]
    assert years[0]["label"] == "2019" and years[0]["weight"] == 0.0
    assert (years[0]["n"], years[0]["mean_diff"], years[0]["se"]) == (0, None, None)


# --------------------------------------------------------------------------- #
# Refusals and the editor's sentences
# --------------------------------------------------------------------------- #


def _forced_tweedie_case(monkeypatch):
    """A TweedieLSS whose distribution function reads every row at Mean 1, dispersion 1e-4 and
    power 1.5, where its series passes its work budget."""
    rng = np.random.default_rng(23)
    X = pd.DataFrame({"g": rng.choice(GROUPS, 500)})
    y = rng.gamma(2.0, np.where(X["g"] == "b", 1.5, 1.0) / 2.0) * (rng.uniform(size=500) < 0.7)
    family = TweedieLSS()
    full, flat = (
        SuperLSS(family, family.mu(*terms), family.phi(), family.p()).fit(X.iloc[:300], y[:300])
        for terms in ((sg.cat("g"),), ())
    )
    real = TweedieLSS.cdf

    def tiny(self, values, theta):
        theta = np.array(theta, dtype=np.float64)
        theta[:, :] = (1.0, 1e-4, 1.5)
        return real(self, values, theta)

    monkeypatch.setattr(TweedieLSS, "cdf", tiny)
    return full, flat, _validation(X.iloc[300:].reset_index(drop=True), y[300:])


def test_each_refusal_is_a_sentence(calm, halved, monkeypatch):
    """Every view the model or split cannot answer gives the editor's own sentence, never an
    internal error: a GLM; prior weights on a family with no distribution function under them;
    a fit to censored rows; a level the fit never saw (Validation's own sentence); a Tweedie law
    past its series budget; a Mean that is not finite; frequency weights that are not whole
    counts (the split's sentence); no edit; and an edit that moves no row."""
    rows = calm.validation
    glm = sg.SuperGLM(family="poisson", features={"g": sg.Categorical()}).fit(
        rows.X, np.round(rows.y)
    )
    other = copy.deepcopy(glm)
    for body in (calibration_body(glm, None, rows), compare_threshold_body(glm, other, rows, None)):
        assert body["reason"] == "This check is available for SuperLSS models."

    rng = np.random.default_rng(24)
    X = pd.DataFrame({"g": rng.choice(GROUPS, 500)})
    level = np.where(X["g"] == "b", 1.5, 1.0)
    held_X = X.iloc[300:].reset_index(drop=True)
    family = sg.LogNormalLS()
    amounts = 2.0 * level * np.exp(0.4 * rng.normal(size=500))
    lognormal = SuperLSS(family, family.mean(sg.cat("g")), family.scale()).fit(
        X.iloc[:300], amounts[:300]
    )
    weighted = _validation(held_X, amounts[300:], rng.uniform(0.5, 2.0, 200))
    assert calibration_body(lognormal, None, weighted)["reason"] == (
        "This model's family has no distribution function under weights other than 1, so it "
        "has no calibration by threshold."
    )
    assert threshold_mode(lognormal, weighted)["reason"] == (
        "This model's family has no distribution function under weights other than 1, so it "
        "has no By threshold mode."
    )

    gamma = GammaLS()
    censored = SuperLSS(gamma, gamma.mean(sg.cat("g")), gamma.scale()).fit(
        X.iloc[:300], amounts[:300], censored=rng.uniform(size=300) < 0.1
    )
    assert calibration_body(censored, None, _validation(held_X, amounts[300:]))["reason"] == (
        "This model was fitted to rows known only within bounds (truncated or censored), and the "
        "calibration by threshold reads every row as a complete value, so this model has none."
    )

    X_unseen = rows.X.copy()
    X_unseen.loc[:4, "g"] = "unseen"
    unseen = dataclasses.replace(rows, X=X_unseen)
    sentence = lss_dataset_metrics(calm.lss, unseen)["error"]
    assert calibration_body(calm.lss, None, unseen)["reason"] == sentence
    assert compare_threshold_body(halved, calm.lss, unseen, None)["reason"] == sentence

    frequency = SuperLSS(
        gamma, gamma.mean(sg.cat("g")), gamma.scale(), weight_semantics="frequency"
    ).fit(X.iloc[:300], amounts[:300])
    fractional = _validation(held_X, amounts[300:], np.full(200, 1.5))
    assert (
        calibration_body(frequency, None, fractional)["reason"]
        == (lss_dataset_metrics(frequency, fractional)["error"])
    )
    assert compare_threshold_body(calm.lss, calm.lss, rows, None)["reason"] == (
        mean_checks._NO_EDIT
    )
    unmoved = copy.deepcopy(calm.lss)
    assert compare_threshold_body(unmoved, calm.lss, rows, None)["reason"] == (
        "The current model predicts the rows of Validation as the original does, so the two "
        "read the same at every threshold."
    )

    with monkeypatch.context() as patch:
        real = GammaLS.default_prediction

        def infinite(self, theta):
            mean = np.array(real(self, theta), dtype=np.float64)
            mean[:3] = np.inf
            return mean

        patch.setattr(GammaLS, "default_prediction", infinite)
        assert calibration_body(calm.lss, None, rows)["reason"] == (
            "The predicted distribution has no finite Mean on 3 rows of Validation, so it has no "
            "calibration by threshold."
        )
    tweedie, flat, held = _forced_tweedie_case(monkeypatch)
    for body in (
        calibration_body(tweedie, None, held),
        compare_threshold_body(tweedie, flat, held, None),
    ):
        assert body["reason"] == checks._UNREPRESENTED_LAW


def test_a_crps_that_is_not_finite_is_said_in_the_editors_words(calm, monkeypatch):
    """The library's refusal of a CRPS that is not finite is read by its type and said in the
    editor's words. Mutation check: catching it by its message reads nothing."""
    from superglm.evaluation.threshold import NonFiniteCrpsError

    def refusing(*args, **kwargs):
        raise NonFiniteCrpsError("model a's CRPS is not finite on 1 of 200 rows")

    monkeypatch.setattr(threshold_checks, "crps_by_threshold", refusing)
    assert calibration_body(calm.lss, None, calm.validation)["reason"] == (
        "The predicted distribution's CRPS is not finite on some rows of Validation, so it has no "
        "calibration by threshold."
    )


@pytest.mark.pins_behaviour
def test_held_out_luck_line_keeps_the_model_law_where_it_cannot_redraw(calm, monkeypatch):
    """Pins that where the posterior refuses its draws, or a redraw leaves the family's domain,
    a held-out luck line is the model law's, at the checks' seed, and the body says why in a
    luck line's words; rows of several, which it pinned before, now redraw each occurrence
    (``test_held_out_rows_of_several_redraw_each_occurrence``). Mutation check: a sampler error
    left uncaught makes the body an error."""
    rows = calm.validation
    law = _library(calm.lss, rows, decompose=True, seed=42)

    def known(body, note):
        assert (body["level_source"], body["n_draws"], body["level_note"]) == ("known", 0, note)
        assert body["scores"] == law

    with monkeypatch.context() as patch:

        def unsampled(*args, **kwargs):
            raise checks._NotSampled(checks._UNSAMPLED_FIT)

        patch.setattr(mean_checks, "_draws", unsampled)
        known(
            calibration_body(calm.lss, None, rows),
            "The luck line treats the fitted parameters as exact, because the fit's uncertainty "
            "could not be sampled.",
        )
    with monkeypatch.context() as patch:

        def outside(*args, **kwargs):
            raise UnrepresentableLawError("forced")

        patch.setattr(threshold_checks, "_law_sampler", lambda family, rows, **_: outside)
        known(
            calibration_body(calm.lss, None, rows),
            "The luck line treats the fitted parameters as exact, because these rows could not "
            "be simulated.",
        )


def test_held_out_rows_of_several_redraw_each_occurrence():
    """A held-out row of count ``m`` stands for ``m`` rows, so each redraw draws ``m`` outcomes
    at that row's parameters of its posterior draw: the luck line is the one the same rows
    written out once per occurrence give, to rounding, and the level is simulated. Mutation
    checks: the model law kept for rows of several makes the level known; one outcome per row
    is refused by the library's sampler reading."""
    _, _, held, fitted_rows = _two_nb_models()
    family = sg.NegativeBinomialLS()
    frequency = SuperLSS(
        family, family.mean(sg.cat("g")), family.theta(), weight_semantics="frequency"
    ).fit(*fitted_rows)
    counts = 1.0 + np.arange(held.n_obs) % 3
    each = np.repeat(np.arange(held.n_obs), counts.astype(np.int64))
    written = dataclasses.replace(
        held,
        X=held.X.iloc[each].reset_index(drop=True),
        y=np.asarray(held.y)[each],
        sample_weight=None,
    )
    body = calibration_body(frequency, None, dataclasses.replace(held, sample_weight=counts))
    reference = calibration_body(frequency, None, written)
    assert (body["level_source"], body["n_draws"], body["level_note"]) == ("simulated", 39, None)
    assert body["scores"]["totals"]["a"]["luck_source"] == "supplied"
    assert body["scores"]["z"] == reference["scores"]["z"]
    for name in ("brier_a", "mcb_a", "luck_a"):
        np.testing.assert_allclose(
            body["scores"][name], reference["scores"][name], rtol=1e-9, atol=64 * U
        )
    assert body["outside"] == reference["outside"]


def _tight_gaussian_case():
    """An intercept-only GaussianLS fitted to 100 outcomes ``10 + N(0, 1e-4^2)``
    (``default_rng(42)``), its edit the same model fitted to the outcomes moved by ``2e-4``, and
    the Train rows."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x": np.arange(100)})
    y = 10.0 + rng.normal(0.0, 1e-4, len(X))
    family = sg.GaussianLS()

    def model(response):
        return SuperLSS(family, family.location(), family.scale()).fit(X, response)

    return model(y), model(y + 2e-4), EvaluationDataset("train", "Train", X, y)


def test_a_missed_share_names_the_two_crps_it_compares():
    """The note on a grid that misses part of the CRPS says which two quantities it compares:
    each model's CRPS on these thresholds against its CRPS from the row scores. Sol's case, on
    Validation with one outcome at 100, misses 8% for each. Mutation check: the old sentence,
    "The curve of the edit misses 8% of its CRPS on these thresholds", fails it."""
    fit, edit, rows = _tight_gaussian_case()
    held = dataclasses.replace(
        rows, name="validation", label="Validation", y=np.r_[rows.y[:-1], 100.0]
    )
    body = compare_threshold_body(edit, fit, held, None)
    assert body["notes"] == [
        f"The {who}'s CRPS on these thresholds misses its CRPS from the row scores by 8%."
        for who in ("current model", "original")
    ]


def test_a_missed_share_beside_a_split_says_the_split_can_carry_the_grids_error():
    """On a grid that misses part of the CRPS the cell rule's split totals carry part of that
    error, so the MCB total can fall below 0: Sol's outlier case, the fit read on Validation
    with one outcome at 100, gives MCB -0.0635 beside "misses 8%". The library's share note
    then says the split's totals can carry the grid's error, as its unresolved note does,
    without sizing any one of them (the gap is their combined error), and the editor's
    sentence names the MCB, DSC and UNC it shows; without a split neither changes.
    Mutation check: the share note without the clause fails both."""
    fit, _, rows = _tight_gaussian_case()
    held = dataclasses.replace(
        rows, name="validation", label="Validation", y=np.r_[rows.y[:-1], 100.0]
    )
    chart = sg.crps_by_threshold(fit, held.X, held.y, decompose=True, n_redraws=39, seed=42)
    totals = chart.totals["a"]
    share = f"{100.0 * abs(totals['gap']) / totals['crps']:.2g}"
    assert totals["mcb"] < 0.0 and share == "8"
    assert chart.notes == (
        "model a's curve misses 8% of its CRPS on these thresholds, and the split's totals "
        "can carry the grid's error too; pass a finer or wider grid as thresholds=",
    )
    assert sg.crps_by_threshold(fit, held.X, held.y).notes == (
        "model a's curve misses 8% of its CRPS on these thresholds; pass a finer or wider grid "
        "as thresholds=",
    )
    body = calibration_body(fit, None, held)
    assert body["scores"]["totals"]["a"]["mcb"] < 0.0
    assert body["notes"] == [
        "The model's CRPS on these thresholds misses its CRPS from the row scores by 8%, and its "
        "MCB, DSC and UNC can carry the grid's error too."
    ]


def _far_count_case():
    """An NB fit with a numeric Mean predictor to two groups at ``x = -1`` and ``1`` with the
    same counts in each, read on two Validation rows at ``x = 1000``. Both fitted means are 2.6,
    but the posterior's slope reaches so far out there that a replicate's gamma rate passes the
    largest Poisson rate NumPy draws."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x": np.repeat([-1.0, 1.0], 100)})
    y = np.tile(rng.negative_binomial(2.0, 0.45, 100), 2).astype(float)
    family = sg.NegativeBinomialLS()
    fit = SuperLSS(family, family.mean("x"), family.theta()).fit(X, y)
    far = pd.DataFrame({"x": [1000.0, 1000.0]})
    return fit, EvaluationDataset("validation", "Validation", far, np.array([1.0, 2.0]))


def test_a_redraw_numpy_cannot_draw_keeps_the_model_law():
    """A held-out replicate whose Poisson rate NumPy refuses ("lam value too large") is rows the
    luck line cannot redraw: Calibration by threshold keeps the model law's luck line and says
    why, and the Mean card keeps its known-parameter band, as for a draw outside the family's
    domain. Mutation check: the samplers' generator calls left untranslated raise NumPy's
    ``ValueError`` out of both bodies."""
    fit, rows = _far_count_case()
    body = calibration_body(fit, None, rows)
    assert (body["level_source"], body["n_draws"], body["level_note"]) == (
        "known",
        0,
        "The luck line treats the fitted parameters as exact, because these rows could not be "
        "simulated.",
    )
    assert body["scores"] == _library(fit, rows, decompose=True, seed=42)
    mean = mean_checks.mean_body(fit, None, rows)
    assert mean["available"]
    assert (mean["level_source"], mean["level_note"]) == (
        "known",
        "The band treats the fitted parameters as exact, because these rows could not be "
        "simulated.",
    )


def _refused_draws():
    """Each generator call in the samplers at parameters NumPy refuses."""
    from superglm.distributions import Binomial, NegativeBinomial, Poisson
    from superglm.evaluation import forecast

    one, huge = np.ones(1), np.full(1, 1e30)
    return {
        "poisson": forecast._glm_law_sampler(Poisson(), huge, one, 1.0),
        "binomial": forecast._glm_law_sampler(Binomial(), np.full(1, np.nan), one, 1.0),
        "nb2": forecast._glm_law_sampler(NegativeBinomial(theta=1.0), huge, one, 1.0),
        "gamma": forecast._gamma_sampler(-one, one),
        "nb_lss": forecast._negative_binomial_sampler(huge, one, one),
    }


@pytest.mark.parametrize("name", ["poisson", "binomial", "nb2", "gamma", "nb_lss"])
def test_a_draw_numpy_refuses_is_an_unrepresentable_law(name):
    """Every generator call the samplers make turns NumPy's refusal of its parameters into
    ``UnrepresentableLawError``, the refusal a band reads as rows it cannot redraw. Mutation
    check: one call left untranslated raises a plain ``ValueError``."""
    with pytest.raises(UnrepresentableLawError, match="NumPy draws no"):
        _refused_draws()[name](np.random.default_rng(0))


def test_threshold_mode_reads_no_distribution_function(calm, halved, monkeypatch):
    """Edit against fit's body says whether it has its By threshold mode from the family and the
    rows alone: with the distribution function forced to raise, the mode still answers, as the
    body does. Mutation check: a mode that reads the curves raises."""

    def refusing(self, *args, **kwargs):
        raise AssertionError("the distribution function was read")

    monkeypatch.setattr(GammaLS, "cdf", refusing)
    monkeypatch.setattr(GammaLS, "cdf_prior_weighted", refusing)
    assert threshold_mode(halved, calm.validation) == {"available": True, "reason": None}
    assert compare_body(halved, calm.lss, calm.validation, None)["threshold_mode"] == {
        "available": True,
        "reason": None,
    }


def test_no_body_string_holds_a_banned_word():
    """Every string of every body, keys included: four families, counts and amounts, the fitted
    and the held-out rows, and the sentences of no edit and of an edit that moves no row."""
    found = []
    for _, full, flat, splits, _ in _family_cases():
        for rows in splits:
            bodies = [
                calibration_body(full, None, rows),
                compare_threshold_body(full, flat, rows, "g"),
                compare_threshold_body(full, full, rows, None),
                compare_threshold_body(copy.deepcopy(full), full, rows, None),
            ]
            assert bodies[0]["available"] and bodies[1]["available"]
            found.extend(_strings(bodies, []))
    words = {word for text in found for word in _banned(text)}
    assert words == set(), words


def test_payloads_stay_small_at_their_caps(calm, halved):
    """A count law read at whole numbers near their 2,048-threshold cap, and a split of 30
    groups, each send well under a megabyte."""
    rng = np.random.default_rng(25)
    n = 600
    X = pd.DataFrame({"g": rng.choice(GROUPS, n)})
    y = rng.negative_binomial(4.0, 4.0 / (4.0 + 300.0), n).astype(float)
    family = sg.NegativeBinomialLS()
    wide = SuperLSS(family, family.mean(sg.cat("g")), family.theta()).fit(X.iloc[:300], y[:300])
    flat = SuperLSS(family, family.mean(), family.theta()).fit(X.iloc[:300], y[:300])
    held = _validation(X.iloc[300:].reset_index(drop=True), y[300:])
    bodies = [calibration_body(wide, None, held), compare_threshold_body(wide, flat, held, None)]
    for body in bodies:
        assert body["scores"]["lattice"] and 1500 < body["cells"] <= 2048
        assert len(json.dumps(body, allow_nan=False)) < 1_000_000
    rows = _validation(calm.validation.X.assign(k=np.arange(200) % 30), calm.validation.y)
    gap = compare_threshold_body(halved, calm.lss, rows, "k")
    assert len(gap["by"]["segments"]) == 30
    assert len(json.dumps(gap, allow_nan=False)) < 1_000_000


# --------------------------------------------------------------------------- #
# Task 3: the lane, keys, memo and offer
# --------------------------------------------------------------------------- #


def test_report_round_trips_both_kinds(calm):
    """After an edit, each threshold view's ``/report`` carries the module's body, the model in
    force's alone: Calibration by threshold drawn from the fit's posterior, and the By threshold
    facet read with Edit against fit's column. Either refuses inputs its graph does not take."""
    session = _session(calm)
    try:
        widget = session.widget()
        _halved(session)
        edited, _ = widget._current_model_for_evidence(statistics=False)
        fit = _fitted(session.model)
        rows = session._evaluation_data["validation"]
        expected = {
            "check_threshold_calibration": ((), calibration_body(edited, fit, rows)),
            "check_compare_threshold": (("g",), compare_threshold_body(edited, fit, rows, "g")),
        }
        for report, (inputs, ours) in expected.items():
            payload = _ask(widget, report, inputs=list(inputs))
            json.dumps(payload, allow_nan=False)
            assert payload["report"] == report and payload["inputs"] == list(inputs)
            assert payload["models"] == {"edited": ours, "original": None}, report
            assert payload["compares_edit"] is True and payload["available"] is True
        with pytest.raises(EditorValueError, match="check_threshold_calibration report reads no"):
            _ask(widget, "check_threshold_calibration", inputs=["g"])
        with pytest.raises(EditorValueError, match="check_compare_threshold report reads 0 or 1"):
            _ask(widget, "check_compare_threshold", inputs=["g", "x"])
        state = widget._state()
        assert "check_threshold_calibration" in state["checks"]
        assert not set(GRAPH_FACETS) & set(state["checks"])
    finally:
        _close_widgets(session)


def _blocked(monkeypatch):
    """Threshold bodies that wait for the returned event to be set, and a flag set once one
    has started."""
    started, release = threading.Event(), threading.Event()
    real = threshold_checks.report_body

    def waiting(*args, **kwargs):
        started.set()
        assert release.wait(60)
        return real(*args, **kwargs)

    monkeypatch.setattr(threshold_checks, "report_body", waiting)
    return started, release


def test_the_check_lane_answers_while_a_threshold_body_runs(calm, monkeypatch):
    """A threshold view runs on its own lane: while one is held mid-computation, an actual over
    expected check is asked and answered. Mutation check: on the check lane, the check waits
    behind the held view and the request times out."""
    session = _session(calm)
    started, release = _blocked(monkeypatch)
    answers = {}
    try:
        widget = session.widget()
        asking = threading.Thread(
            target=lambda: answers.update(view=_ask(widget, "check_threshold_calibration"))
        )
        asking.start()
        assert started.wait(60)
        done = threading.Thread(target=lambda: answers.update(check=_ask(widget, "check_ae")))
        done.start()
        done.join(60)
        assert not done.is_alive() and answers["check"]["available"] is True
        assert "view" not in answers
        release.set()
        asking.join(60)
        assert answers["view"]["models"]["edited"]["available"] is True
    finally:
        release.set()
        _close_widgets(session)


def test_threshold_body_memo_returns_the_same_bits_and_drops_on_a_refit(calm, monkeypatch):
    """A threshold view asked again reads its kept body: the library is called once, and the
    payload is the bits a fresh read gives. An undo back to a model already read reads it from
    the memo too. Once the fit is replaced in place (the same coefficients, another
    covariance) the view is read again from the new fit, and the old fit's bodies are dropped.
    Mutation checks: a memo that keeps nothing reads the library on every ask; one that never
    drops a fit's bodies holds three."""
    lss = copy.deepcopy(calm.lss)
    session = _session(calm._replace(lss=lss))
    calls = []
    real = threshold_checks.crps_by_threshold

    def counted(*args, **kwargs):
        calls.append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(threshold_checks, "crps_by_threshold", counted)
    try:
        widget = session.widget()
        rows = session._evaluation_data["validation"]
        first = _ask(widget, "check_threshold_calibration")["models"]["edited"]
        again = _ask(widget, "check_threshold_calibration")["models"]["edited"]
        assert len(calls) == 1 and again == first
        assert first == calibration_body(lss, None, rows)
        _average(session, 6)
        _ask(widget, "check_threshold_calibration")
        assert len(calls) == 3  # the bypassed read above, then the edit
        session.undo()
        assert _ask(widget, "check_threshold_calibration")["models"]["edited"] == first
        assert len(calls) == 3 and len(widget._threshold_bodies) == 2
        lss._model = _with_covariance(lss, 9.0)
        after = _ask(widget, "check_threshold_calibration")["models"]["edited"]
        assert len(calls) == 4 and len(widget._threshold_bodies) == 1
        assert after["scores"]["luck_a"] != first["scores"]["luck_a"]
        assert after == calibration_body(lss, None, rows)
    finally:
        _close_widgets(session)


def test_threshold_body_memo_keeps_the_latest_bodies(calm, monkeypatch):
    """The memo holds the last ``_THRESHOLD_BODIES`` bodies read, the oldest dropped first: at
    one, an undo back to the model read before an edit reads it again. Mutation check: a memo
    that never drops a body reads it from the memo."""
    monkeypatch.setattr(widget_module, "_THRESHOLD_BODIES", 1)
    session = _session(calm)
    calls = []
    real = threshold_checks.crps_by_threshold
    monkeypatch.setattr(
        threshold_checks, "crps_by_threshold", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    try:
        widget = session.widget()
        _ask(widget, "check_threshold_calibration")
        _average(session, 6)
        _ask(widget, "check_threshold_calibration")
        session.undo()
        _ask(widget, "check_threshold_calibration")
        assert len(calls) == 3 and len(widget._threshold_bodies) == 1
    finally:
        _close_widgets(session)


def test_a_threshold_body_overtaken_by_an_edit_is_superseded(calm, monkeypatch):
    """A threshold view whose model is edited while it computes is answered as superseded,
    naming the model it was asked for, never with the body of a model no longer in force."""
    session = _session(calm)
    started, release = _blocked(monkeypatch)
    answers = {}
    try:
        widget = session.widget()
        asked = threading.Thread(
            target=lambda: answers.update(view=_ask(widget, "check_threshold_calibration"))
        )
        asked.start()
        assert started.wait(60)
        with widget._lock:
            asked_for = InForce.of(session).token
        _average(session, 6)
        release.set()
        asked.join(60)
        assert answers["view"]["status"] == "superseded"
        assert answers["view"]["in_force"] == asked_for and "models" not in answers["view"]
    finally:
        release.set()
        _close_widgets(session)


def test_check_compare_gains_only_threshold_mode(calm, halved):
    """Edit against fit's body says whether its By threshold mode reads these rows: yes for a
    fit of each family read here on unit rows, and no, with the mode's own sentence, for a fit
    to censored rows, whose Edit against fit still answers."""
    body = compare_body(halved, calm.lss, calm.validation, None)
    assert body["threshold_mode"] == {"available": True, "reason": None}
    for name, full, flat, (_, held), _ in _family_cases():
        mode = compare_body(full, flat, held, None)["threshold_mode"]
        assert mode == {"available": True, "reason": None} == threshold_mode(full, held), name
    rng = np.random.default_rng(24)
    X = pd.DataFrame({"g": rng.choice(GROUPS, 500)})
    y = rng.gamma(4.0, np.where(X["g"] == "b", 1.5, 1.0) / 4.0)
    family = GammaLS()
    censored = rng.uniform(size=300) < 0.1
    bounded = SuperLSS(family, family.mean(sg.cat("g")), family.scale()).fit(
        X.iloc[:300], y[:300], censored=censored
    )
    flat = SuperLSS(family, family.mean(), family.scale()).fit(X.iloc[:300], y[:300])
    held = _validation(X.iloc[300:].reset_index(drop=True), y[300:])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        body = compare_body(bounded, flat, held, None)
    assert body["available"] and body["threshold_mode"] == {
        "available": False,
        "reason": "This model was fitted to rows known only within bounds (truncated or "
        "censored), and the By threshold mode reads every row as a complete value, so this "
        "model has none.",
    }


@pytest.mark.pins_behaviour
def test_glm_offers_no_threshold_cards():
    """Pins that a SuperGLM's check lane stays closed to the threshold views as to every check:
    none is offered, and each asked says it reads SuperLSS models."""
    rng = np.random.default_rng(27)
    X = pd.DataFrame({"g": rng.choice(GROUPS, 400)})
    y = rng.poisson(np.where(X["g"] == "b", 2.0, 1.0)).astype(float)
    glm = sg.SuperGLM(family="poisson", features={"g": sg.Categorical()}).fit(X, y)
    session = EditorSession.from_model(
        glm,
        terms=["g"],
        train_data=(X.iloc[:300], y[:300]),
        validation_data=(X.iloc[300:].reset_index(drop=True), y[300:]),
    )
    try:
        widget = session.widget()
        assert offered_checks(glm) == [] and widget._state()["checks"] == []
        for report in ("check_threshold_calibration", "check_compare_threshold"):
            body = check_body(report, glm, None, inputs=[])
            assert body["reason"] == checks._NOT_LSS
    finally:
        _close_widgets(session)


def test_the_threshold_reports_are_one_list(calm):
    """The check lane's and the module's lists of threshold views agree, and a family without a
    distribution function is offered neither."""
    assert checks._THRESHOLD_REPORTS == set(THRESHOLD_REPORTS)
    assert set(GRAPH_FACETS) <= checks._THRESHOLD_REPORTS
    assert "check_threshold_calibration" in offered_checks(calm.lss)
    nb, _, _, _ = _two_nb_models()
    assert "check_threshold_calibration" in offered_checks(nb)
