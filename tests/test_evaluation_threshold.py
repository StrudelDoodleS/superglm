"""CRPS by threshold, its CORP split and luck line, and a SuperGLM's law for proper scores.

Acceptance rows 18 to 20 of the model-checking scope. References: Brier scores and CRPS summed
by hand over counts, SciPy's distributions and isotonic regression, the Tweedie compound
Poisson-gamma series written out here, ``vuong_test``'s per-row log-likelihood, and the
numbers lesson 13b printed.
"""

from __future__ import annotations

import dataclasses
import json
import tracemalloc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, special, stats
from scipy.optimize import brentq, isotonic_regression

import superglm as sg
from superglm._weight_units import likelihood_scale
from superglm.evaluation import _moments
from superglm.evaluation._law import row_law
from superglm.stats.model_tests import _per_obs_log_likelihood

U = 2.0**-53


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sg.ExperimentalWarning)
        yield


def _spread_book(seed: int, n: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Log-normal amounts whose median and spread both fall with ``x``."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    y = np.exp(7.5 - 0.6 * x + (1.3 - 0.8 * x) * rng.standard_normal(n))
    return pd.DataFrame({"x": x}), y


@pytest.fixture(scope="module")
def spread_models():
    """A: mean and spread smooth in x (the truth's form); B: one spread for every x. Fitted on
    20,000 rows and read on 3,000, so A's estimation error is small beside the held-out noise."""
    X, y = _spread_book(19, 20_000)
    family = sg.LogNormalLS()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        right = sg.SuperLSS(
            family, family.mean(sg.s("x", kind="cr", k=6)), family.scale(sg.s("x", kind="cr", k=5))
        ).fit_reml(X, y)
        flat = sg.SuperLSS(family, family.mean(sg.s("x", kind="cr", k=6)), family.scale()).fit_reml(
            X, y
        )
    held_X, held_y = _spread_book(20, 3000)
    return right, flat, held_X, held_y


@pytest.fixture(scope="module")
def counts():
    rng = np.random.default_rng(18)
    X = pd.DataFrame({"g": rng.choice(["a", "b", "c"], 600)})
    mean = np.where(X["g"] == "a", 0.3, np.where(X["g"] == "b", 1.2, 2.5))
    y = rng.poisson(mean).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperGLM(family="poisson", features={"g": sg.Categorical()}).fit(X, y)
    return model, X, y


# --------------------------------------------------------------------------- #
# Row 18: the curves, their areas and the difference's band
# --------------------------------------------------------------------------- #


def test_three_counts_sum_their_brier_scores_to_their_crps_by_hand(counts):
    """Row 18: for counts each Brier score holds from one whole number to the next, so the
    CRPS is the sum of the Brier scores over the counts: exact on three rows by hand."""
    model, X, _ = counts
    rows = X.iloc[[0, 1, 2]].reset_index(drop=True)
    y = np.array([0.0, 2.0, 5.0])
    mean = model.predict(rows)
    chart = sg.crps_by_threshold(model, rows, y)
    assert chart.lattice and np.array_equal(chart.z, np.arange(len(chart.z)))
    by_hand = np.array([np.mean((stats.poisson.cdf(k, mean) - (y <= k)) ** 2) for k in chart.z])
    np.testing.assert_allclose(chart.brier_a, by_hand, rtol=1e-13, atol=1e-16)
    assert chart.totals["a"]["area"] == pytest.approx(by_hand.sum(), rel=1e-13, abs=0)
    exact = np.mean(
        [
            sum((stats.poisson.cdf(k, m) - (v <= k)) ** 2 for k in range(200))
            for m, v in zip(mean, y)
        ]
    )
    assert chart.totals["a"]["crps"] == pytest.approx(exact, rel=1e-12, abs=0)
    # the grid stops where the counts beyond it hold under 1e-7 of the CRPS
    assert abs(chart.totals["a"]["gap"]) <= 1e-7 * exact


def test_the_area_under_each_curve_is_the_models_crps(spread_models):
    """Row 18: on amounts the curve's area equals the mean of ``scores(which="crps")`` to
    1e-4, for a SuperLSS and a splice; the payload carries both and their gap."""
    right, flat, X, y = spread_models
    chart = sg.crps_by_threshold(right, X, y, b=flat)
    for name, model in (("a", right), ("b", flat)):
        exact = model.scores(X, y, which=("crps",))["crps"].mean()
        assert chart.totals[name]["crps"] == pytest.approx(exact, rel=1e-12)
        assert abs(chart.totals[name]["area"] - exact) <= 1e-4 * exact
    assert chart.z[0] == 0.0 and np.all(np.diff(chart.z) > 0)
    rng = np.random.default_rng(3)
    big = rng.random(2000) < 0.06
    amounts = np.where(
        big, 1e4 + rng.pareto(3.0, 2000) * 5e3, np.minimum(rng.lognormal(7.0, 1.0, 2000), 1e4)
    )
    frame = pd.DataFrame({"g": np.zeros(2000)})
    splice = sg.Splice(sg.LogNormalLS(), threshold=1e4).fit(frame, amounts)
    spliced = sg.crps_by_threshold(splice, frame, amounts)
    exact = splice.scores(frame, amounts, which=("crps",))["crps"].mean()
    assert abs(spliced.totals["a"]["area"] - exact) <= 1e-4 * exact


def test_the_difference_and_its_band_are_the_paired_brier_scores(spread_models):
    """Row 18: the difference is ``brier_a - brier_b`` and its standard error at each
    threshold the HC1 one of the rows' Brier differences, worked by hand; with clusters, the
    CV1 one on ``G - 1`` degrees of freedom."""
    right, flat, X, y = spread_models
    chart = sg.crps_by_threshold(right, X, y, b=flat)
    np.testing.assert_allclose(chart.difference, chart.brier_a - chart.brier_b, atol=1e-15)
    a, b = row_law(right, X, y), row_law(flat, X, y)
    n = len(y)
    for j in (60, 100, 140):
        z = chart.z[j]
        d = (a.cdf(z, np.arange(n)) - (y <= z)) ** 2 - (b.cdf(z, np.arange(n)) - (y <= z)) ** 2
        se = np.sqrt(n / (n - 1) * np.sum((d - d.mean()) ** 2)) / n
        assert chart.difference[j] == pytest.approx(d.mean(), rel=1e-10, abs=1e-15)
        assert chart.difference_se[j] == pytest.approx(se, rel=1e-8)
    assert 1.96 < chart.sup_t < 4.0
    policy = np.arange(n) // 3
    grouped = sg.crps_by_threshold(right, X, y, b=flat, clusters=policy)
    j, z = 100, chart.z[100]
    d = (a.cdf(z, np.arange(n)) - (y <= z)) ** 2 - (b.cdf(z, np.arange(n)) - (y <= z)) ** 2
    sums = np.bincount(policy, weights=d - d.mean())
    groups = len(sums)
    cv1 = np.sqrt(groups / (groups - 1) * np.sum(sums**2)) / n
    assert grouped.difference_se[j] == pytest.approx(cv1, rel=1e-8)
    assert grouped.clusters == {"by": None, "groups": groups, "df": groups - 1}


def test_blocks_of_rows_give_the_one_block_curves(spread_models, monkeypatch):
    """The row pass reads rows in blocks of about ``_BLOCK_CELLS / thresholds`` rows: shrunk
    to blocks of seven rows (a ragged last block, and blocks that never split a cluster),
    every curve, area and standard error is the one-block answer up to the order of summation,
    ``gamma_n`` of the terms' magnitude."""
    right, flat, X, y = spread_models
    X, y = X.iloc[:400], y[:400]
    policy = np.arange(len(y)) // 4
    whole = sg.crps_by_threshold(right, X, y, b=flat, clusters=policy, n_points=50)
    monkeypatch.setattr(_moments, "_BLOCK_CELLS", 7 * 50)
    blocked = sg.crps_by_threshold(right, X, y, b=flat, clusters=policy, n_points=50)
    tolerance = 2.0 * 450 * U
    for name in ("brier_a", "brier_b", "difference"):
        np.testing.assert_allclose(
            getattr(blocked, name), getattr(whole, name), rtol=0, atol=tolerance
        )
    np.testing.assert_allclose(blocked.difference_se, whole.difference_se, rtol=1e-10)
    for name in ("a", "b"):
        assert blocked.totals[name]["area"] == pytest.approx(whole.totals[name]["area"], rel=1e-12)


def test_stored_means_a_censored_row_and_mismatched_rows_are_refused_in_words(spread_models):
    right, flat, X, y = spread_models
    with pytest.raises(TypeError, match="Stored predicted means carry no law"):
        sg.crps_by_threshold(np.full(len(y), y.mean()), None, y)
    splice_rows = row_law(right, X, y)
    with pytest.raises(ValueError, match="read the rows differently"):
        from superglm.evaluation._law import same_rows

        same_rows(splice_rows, row_law(flat, X.iloc[1:], y[1:]))
    rng = np.random.default_rng(4)
    amounts = np.minimum(rng.lognormal(7.0, 1.0, 600), 1e4)
    amounts[::10] = 1e4 + rng.pareto(3.0, 60) * 5e3
    frame = pd.DataFrame({"g": np.zeros(600)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splice = sg.Splice(sg.LogNormalLS(), threshold=1e4).fit(frame, amounts)
    censored = np.zeros(600, dtype=bool)
    censored[[10, 20]] = True
    law = row_law(splice, frame, amounts, censored=censored)
    with pytest.raises(ValueError, match="2 rows are censored .*Compare the log score instead"):
        law.crps()


# --------------------------------------------------------------------------- #
# Row 19: the CORP split and the luck line
# --------------------------------------------------------------------------- #


def _corp_brier(forecast: np.ndarray, event: np.ndarray) -> tuple[float, float, float]:
    """Lesson 13b's CORP Brier parts, SciPy's isotonic regression with ties pooled."""
    order = np.argsort(forecast, kind="stable")
    sorted_forecast = forecast[order]
    starts = np.flatnonzero(np.r_[True, np.diff(sorted_forecast) > 0])
    hits = np.add.reduceat(event[order], starts)
    sizes = np.diff(np.r_[starts, len(forecast)]).astype(float)
    fit = isotonic_regression(hits / sizes, weights=sizes).x
    recalibrated = np.empty_like(forecast)
    recalibrated[order] = np.repeat(fit, sizes.astype(int))
    brier = np.mean((forecast - event) ** 2)
    calibrated = np.mean((recalibrated - event) ** 2)
    marginal = np.mean((event.mean() - event) ** 2)
    return brier - calibrated, marginal - calibrated, marginal


def test_each_threshold_splits_into_corp_parts_that_sum_to_its_brier_score(spread_models):
    """Row 19 (Arnold et al. 2024, Proposition 2.1): at every threshold ``MCB(z), DSC(z) >= 0``
    and ``MCB - DSC + UNC`` is the Brier score; the parts are SciPy's isotonic CORP split;
    the totals sum to the curve's area."""
    right, flat, X, y = spread_models
    chart = sg.crps_by_threshold(right, X, y, b=flat, decompose=True, n_redraws=19)
    for name in ("a", "b"):
        mcb, dsc = getattr(chart, f"mcb_{name}"), getattr(chart, f"dsc_{name}")
        brier = getattr(chart, f"brier_{name}")
        assert np.all(mcb >= -64 * U) and np.all(dsc >= -64 * U)
        np.testing.assert_allclose(mcb - dsc + chart.unc, brier, rtol=0, atol=64 * U)
        entry = chart.totals[name]
        assert entry["mcb"] - entry["dsc"] + entry["unc"] == pytest.approx(entry["area"], rel=1e-12)
        assert entry["mcb"] > 0 and entry["dsc"] > 0
    law = row_law(right, X, y)
    for j in (40, 90, 150):
        z = chart.z[j]
        parts = _corp_brier(law.cdf(z, np.arange(len(y))), (y <= z).astype(float))
        np.testing.assert_allclose(
            (chart.mcb_a[j], chart.dsc_a[j], chart.unc[j]), parts, rtol=1e-12, atol=1e-15
        )


def test_forecasts_tied_within_a_level_split_as_scipys_isotonic_corp():
    """Row 19: a model of one factor ties each level's forecasts, and the CORP fit pools a
    tie group only as a whole. Every threshold's MCB and DSC are SciPy's isotonic split, so
    each MCB is at least 0. The PAV pass that let a group join the point being formed on
    its first row's outcome gave an MCB of -0.0098 at 3 claims where SciPy gives +8.6e-5.
    Mutation check: joining on the first row, or merging the last group unconditionally,
    fails it."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"g": rng.choice(["a", "b", "c", "d"], 1200)})
    rate = X["g"].map({"a": 0.4, "b": 2.0, "c": 5.0, "d": 12.0}).to_numpy()
    y = rng.poisson(rate).astype(float)
    model = sg.SuperGLM(family="poisson", features={"g": sg.Categorical()}).fit(X, y)
    chart = sg.crps_by_threshold(model, X, y, decompose=True, n_redraws=0)
    law = row_law(model, X, y)
    assert chart.mcb_a is not None and chart.dsc_a is not None
    for j, z in enumerate(chart.z):
        mcb, dsc, _ = _corp_brier(law.cdf(z, np.arange(len(y))), (y <= z).astype(float))
        np.testing.assert_allclose(
            (chart.mcb_a[j], chart.dsc_a[j]), (mcb, dsc), rtol=0, atol=64 * U, err_msg=str(z)
        )
    assert np.all(chart.mcb_a >= -64 * U)


def _tied_corp(
    forecast: np.ndarray, mass: np.ndarray, hits: np.ndarray
) -> tuple[np.ndarray, float]:
    """SciPy's isotonic fit over the distinct forecasts, per row, and the CORP Brier MCB of
    ``hits`` outcomes at or below the threshold among each row's ``mass``."""
    _, level = np.unique(forecast, return_inverse=True)
    weight, total = np.bincount(level, weights=mass), np.bincount(level, weights=hits)
    fit = isotonic_regression(total / weight, weights=weight).x[level]

    def brier(p: np.ndarray) -> float:
        return float(np.sum(hits * (1.0 - p) ** 2 + (mass - hits) * p**2) / np.sum(mass))

    return fit, brier(forecast) - brier(fit)


def test_the_pav_pass_pools_each_run_of_tied_forecasts_for_the_split_and_every_redraw():
    """Row 19: one PAV pass serves the observed split (summed outcomes) and every redraw
    (events of unit rows, counts of a row's outcomes), and each run of tied forecasts is one
    point in it, whichever side of the events the cross term is read from. On random tie cases
    every row's recalibration and every redraw's MCB are SciPy's isotonic CORP fit over the
    distinct forecasts, and the redraws' passes over their minority rows give the full pass's
    bits. Mutation check: a pass that pools a run on its first row's outcome, gives each row
    its own point, or merges the last run unconditionally fails it."""
    from superglm.evaluation._threshold_kernels import (
        count_redrawn_mcbs,
        native,
        observed_fit,
        tie_runs,
        unit_redrawn_mcbs,
        whole_sum,
    )

    rng = np.random.default_rng(11)
    for _ in range(300):
        n = int(rng.integers(1, 12))
        forecast = rng.integers(0, int(rng.integers(1, 5)), n) / 4.0
        mass = rng.choice([1.0, 2.0, 3.0], n)
        order = native(np.argsort(forecast), np.intp)
        sorted_forecast, sorted_mass = native(forecast[order]), native(mass[order])
        start, end = tie_runs(sorted_forecast)
        hits = rng.integers(0, mass.astype(np.int64) + 1)
        for ones_minor in (True, False):
            side = (ones_minor, *whole_sum(sorted_forecast, sorted_mass))
            _, _, recalibrated = observed_fit(
                order, sorted_forecast, sorted_mass, native(hits), *side
            )
            np.testing.assert_allclose(
                recalibrated, _tied_corp(forecast, mass, hits)[0], rtol=0, atol=64 * U
            )
            for unit in (True, False):
                weights = np.ones(n) if unit else mass
                sorted_weights = native(weights[order])
                draws = rng.integers(0, weights.astype(np.int64) + 1, (3, n))
                squares, total = float(np.dot(weights, forecast * forecast)), float(weights.sum())
                sides = (ones_minor, *whole_sum(sorted_forecast, sorted_weights))
                if unit:
                    events = native(draws, np.bool_)
                    mcb = unit_redrawn_mcbs(
                        order, sorted_forecast, start, end, events, *sides, squares, total
                    )
                else:
                    cumulative = native(np.concatenate(([0.0], np.cumsum(sorted_weights))))
                    mcb = count_redrawn_mcbs(
                        order, sorted_forecast, sorted_weights, cumulative, start, end,
                        native(draws, np.int64), *sides, squares, total,
                    )  # fmt: skip
                expected = [_tied_corp(forecast, weights, draw)[1] for draw in draws]
                np.testing.assert_allclose(mcb, expected, rtol=0, atol=64 * U)
                full = []
                for draw in draws:
                    outcome = native(draw.astype(np.float64))
                    cross, fitted, _ = observed_fit(
                        order, sorted_forecast, sorted_weights, outcome, *sides
                    )
                    full.append((squares - 2.0 * cross + fitted) / total)
                assert np.array_equal(mcb, full)


@pytest.fixture(scope="module")
def narrow_gaussian():
    """The review's law: an intercept-only Gaussian fitted to 100 alternating 100.9 and 101.1,
    so mean 101 and spread 0.1. At whole-number thresholds it rises wholly between 100 and 102,
    between two of the 50 thresholds a coarser luck line would read (98 and 102)."""
    X = pd.DataFrame({"g": np.zeros(100)})
    y = np.where(np.arange(100) % 2 == 0, 100.9, 101.1)
    model = sg.SuperGLM(family="gaussian", features={}).fit(X, y)
    spread = float(np.sqrt(likelihood_scale(model.result).phi))
    return model, X, float(model.predict(X)[0]), spread


def _null_mcb_quantile(chance: float, n: int, level: float) -> float:
    """The ``level`` quantile of a right model's MCB at a threshold where all ``n`` rows share
    the chance ``F``: every forecast is tied, so the recalibration is the events' share and the
    MCB is ``(F - B / n)^2``, ``B`` binomial of ``n`` trials at ``F``."""
    k = np.arange(n + 1)
    values, mass = (chance - k / n) ** 2, stats.binom.pmf(k, n, chance)
    order = np.argsort(values)
    return float(values[order][np.searchsorted(np.cumsum(mass[order]), level)])


def test_the_luck_line_is_read_at_every_threshold_a_law_can_rise_between(narrow_gaussian):
    """Row 19, the review's case: at thresholds 0 to 200 the law rises wholly between 100 and
    102, and at 101 a right model's MCB is above 0 with chance 0.92. At every threshold the
    luck line is at least the redraws' own envelope there, so above the null's 75% quantile,
    which the second largest of 40 curves falls below with chance under 1e-3. Mutation check:
    redrawing at 50 thresholds spread evenly and joining the line between them leaves it at 0
    at 101 (the review saw ``mcb_a[101] = 0.0004`` above it)."""
    model, X, mean, spread = narrow_gaussian
    z = np.arange(201.0)
    y = np.random.default_rng(3).normal(mean, spread, 100)
    chart = sg.crps_by_threshold(model, X, y, thresholds=z, decompose=True)
    floor = np.array([_null_mcb_quantile(f, 100, 0.75) for f in stats.norm.cdf(z, mean, spread)])
    assert floor[101] > 1e-3
    # Where no redraw can move, the line and the null's quantile are the same F^2 to its last bits.
    assert np.all(chart.luck_a >= floor * (1.0 - 64 * U))
    assert chart.totals["a"]["outside"] == np.count_nonzero(chart.mcb_a > chart.luck_a)


@pytest.mark.slow
def test_a_right_model_leaves_its_luck_line_no_more_often_than_its_level_anywhere(
    narrow_gaussian,
):
    """Row 19: 200 samples drawn from the review's law itself, each with its own redraws. The
    line holds for the whole curve at once, so a sample leaves it anywhere with chance at most
    ``floor(0.05 * 40) / 40``, and at each threshold no more often: both counts stay within
    the 99.9% bound of a binomial of 200 at that chance. Mutation check: the line joined
    between 50 thresholds is left at 101 by about 92% of the samples."""
    model, X, mean, spread = narrow_gaussian
    z = np.arange(201.0)
    samples = 200
    left = np.zeros(len(z), dtype=np.int64)
    anywhere = 0
    for seed in range(samples):
        y = np.random.default_rng(1000 + seed).normal(mean, spread, 100)
        chart = sg.crps_by_threshold(model, X, y, thresholds=z, decompose=True, seed=seed)
        outside = chart.mcb_a > chart.luck_a
        left += outside
        anywhere += int(outside.any())
    bound = stats.binom.ppf(0.999, samples, 2 / 40)
    assert anywhere <= bound
    assert np.all(left <= bound)


def test_the_luck_line_flags_one_spread_and_not_the_spread_that_moves(spread_models):
    """Row 19: on amounts whose spread falls with ``x``, the model with one spread has its MCB
    above its luck line and above the MCB a right model reaches by chance; the model whose
    spread moves with ``x`` stays under both. Passing the models the other way round swaps
    the verdicts with them."""
    right, flat, X, y = spread_models
    chart = sg.crps_by_threshold(right, X, y, b=flat, decompose=True)
    a, b = chart.totals["a"], chart.totals["b"]
    assert a["outside"] == 0 and a["mcb_p"] > 0.05 and a["mcb"] < a["mcb_luck"]
    assert b["outside"] > 0 and b["mcb_p"] <= 0.05 and b["mcb"] > b["mcb_luck"]
    swapped = sg.crps_by_threshold(flat, X, y, b=right, decompose=True)
    assert swapped.totals["a"]["outside"] > 0 and swapped.totals["b"]["outside"] == 0
    assert np.all(np.isfinite(chart.luck_a)) and len(chart.luck_a) == len(chart.z)
    payload = chart.to_json()
    assert (
        payload["kind"] == "threshold_scores" and payload["totals"]["b"]["outside"] == b["outside"]
    )


@pytest.mark.slow
@pytest.mark.pins_behaviour
def test_lesson_13bs_split_of_the_two_log_normal_severities():
    """A control: it pins lesson 13b's MCB/DSC split on the converged fit, re-pinned for the
    Aitken finish. Row 19: lesson 13b's totals on the gallery book. The lesson integrated a
    trapezoid on 900 thresholds (A: MCB 8.566, DSC 16.367; B: MCB 12.080, DSC 16.660; UNC 1,760.973);
    the cell rule on the same count of thresholds agrees within 0.02 (it reads 8.574 and
    12.079 at 1,800). The lesson's luck ticks (pointwise 95%, 100 redraws) were 7.835 for A and
    4.549 for B: the one spread's MCB is more than twice its luck, the moving spread's within
    a tenth of its own. B's pins (MCB 12.057, DSC 16.639) come from the converged fit after the
    Aitken finish; the lesson's 900-threshold figures came from master's earlier fit. Both CRPS
    pins come from fits with REML sigma (1753.0004 and 1756.2199 when sigma is fitted at the
    likelihood mode)."""
    from . import _gallery_book as book

    _, train = book.book(book.SEED)
    _, held = book.book(book.SEED + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        right = book.severity_lss(train, spread_by_age=True)
        flat = book.severity_lss(train, spread_by_age=False)
    X, y = held[["driver_age"]], held["amount"].to_numpy()
    chart = sg.crps_by_threshold(right, X, y, b=flat, decompose=True, n_points=900)
    a, b = chart.totals["a"], chart.totals["b"]
    assert a["crps"] == pytest.approx(1753.0072, abs=1e-3)
    assert b["crps"] == pytest.approx(1756.2209, abs=1e-3)
    for entry, mcb, dsc in ((a, 8.566, 16.367), (b, 12.057, 16.639)):
        assert entry["mcb"] == pytest.approx(mcb, abs=0.02)
        assert entry["dsc"] == pytest.approx(dsc, abs=0.02)
        assert entry["unc"] == pytest.approx(1760.973, abs=0.5)
    assert b["mcb"] > 2.0 * b["mcb_luck"]
    assert a["mcb"] < 1.1 * a["mcb_luck"]


# --------------------------------------------------------------------------- #
# Row 20: a SuperGLM scored like the matching SuperLSS
# --------------------------------------------------------------------------- #


def _tweedie_series(y, mean, dispersion, power):
    """Compound Poisson-gamma CDF and log density written out as their series."""
    rate = mean ** (2 - power) / (dispersion * (2 - power))
    shape = (2 - power) / (power - 1)
    scale = dispersion * (power - 1) * mean ** (power - 1)
    counts = np.arange(1, 400)[:, None]
    weights = stats.poisson.pmf(counts, rate)
    cdf = stats.poisson.pmf(0, rate) + np.sum(
        weights * stats.gamma.cdf(y, counts * shape, scale=scale), axis=0
    )
    density = np.sum(
        weights * stats.gamma.pdf(np.maximum(y, 1e-300), counts * shape, scale=scale), axis=0
    )
    log_density = np.where(y > 0, np.log(density), -rate)
    return cdf, log_density


@pytest.fixture(scope="module")
def glm_book():
    rng = np.random.default_rng(20)
    n = 500
    X = pd.DataFrame({"g": rng.choice(["a", "b", "c"], n)})
    level = np.where(X["g"] == "a", -0.2, np.where(X["g"] == "b", 0.5, 1.0))
    weight = rng.choice([0.5, 1.0, 2.0], n)
    counts = rng.poisson(np.exp(level) * weight)
    return X, level, weight, counts, rng


def _glm(family, X, y, weight):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sg.SuperGLM(
            family=family, features={"g": sg.Categorical()}, weight_semantics="prior"
        ).fit(X, y, sample_weight=weight)


def test_glm_laws_read_scipy_the_tweedie_series_and_vuongs_log_likelihood(glm_book):
    """Row 20: under prior weights, each SuperGLM's law has SciPy's CDF (Poisson and NB2 of
    the counts ``w y``, gamma of shape ``w / phi``) or the Tweedie series' (dispersion
    ``phi / w``), its log score is ``vuong_test``'s per-row log-likelihood, and its CRPS is the
    sum or integral of its squared CDF gap."""
    X, level, weight, counts, rng = glm_book
    n = len(counts)
    amounts = rng.gamma(2.0, np.exp(level + 6.0) / 2.0) / np.sqrt(weight)
    tweedie_y = (
        np.array([rng.gamma(2.0, 400.0, k).sum() for k in rng.poisson(0.6 * weight)]) / weight
    )
    cases = [
        ("poisson", counts / weight),
        (sg.NegativeBinomial(theta=2.0), counts / weight),
        ("gamma", amounts),
        (sg.Tweedie(1.5), tweedie_y),
    ]
    rows = np.arange(n)
    for family, y in cases:
        model = _glm(family, X, y, weight)
        law = row_law(model, X, y, sample_weight=weight)
        mean = model.predict(X)
        # the fitted dispersion the likelihood reads, as vuong_test reads it
        phi = float(likelihood_scale(model.result).phi)
        reference = -_per_obs_log_likelihood(model, X, y, sample_weight=weight)
        np.testing.assert_allclose(law.log_score(), reference, rtol=1e-12, atol=1e-12)
        for z in (0.0, 0.5, 1.7, 3.0, float(np.median(y))):
            if family == "poisson":
                expected = stats.poisson.cdf(np.floor(weight * z), weight * mean)
            elif isinstance(family, sg.NegativeBinomial):
                size = 2.0 * weight
                expected = stats.nbinom.cdf(
                    np.floor(weight * z), size, size / (size + weight * mean)
                )
            elif family == "gamma":
                expected = stats.gamma.cdf(z, weight / phi, scale=mean * phi / weight)
            else:
                expected = _tweedie_series(np.full(n, z), mean, phi / weight, 1.5)[0]
            np.testing.assert_allclose(law.cdf(z, rows), expected, rtol=1e-12, atol=1e-15)
        if isinstance(family, sg.Tweedie):
            _, series_log = _tweedie_series(y, mean, phi / weight, 1.5)
            np.testing.assert_allclose(-law.log_score(), series_log, rtol=1e-10, atol=1e-10)
        crps = law.crps()
        for i in range(5):
            if family in ("poisson",) or isinstance(family, sg.NegativeBinomial):
                grid = np.arange(0, 400) / weight[i]
                F = law.cdf  # piecewise constant between lattice points k / w
                values = np.array([F(z, np.array([i]))[0] for z in grid])
                expected = np.sum((values - (y[i] <= grid)) ** 2) / weight[i]
            else:
                f = lambda z, i=i: (law.cdf(z, np.array([i]))[0] - (y[i] <= z)) ** 2  # noqa: E731
                expected = (
                    integrate.quad(f, 0.0, y[i], limit=300, epsrel=1e-12)[0]
                    + integrate.quad(f, y[i], np.inf, limit=300, epsrel=1e-12)[0]
                )
            assert crps[i] == pytest.approx(expected, rel=1e-9)


def test_glms_go_through_compare_and_crps_by_threshold_like_superlss(glm_book):
    """Row 20: a Poisson GLM against a negative binomial one, on the whole law: compare's
    paired CRPS is the mean of the laws' CRPS differences, and by threshold the area of each
    count curve is its CRPS."""
    X, level, weight, counts, _ = glm_book
    y = counts.astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        poisson = sg.SuperGLM(family="poisson", features={"g": sg.Categorical()}).fit(X, y)
        negative = sg.SuperGLM(
            family=sg.NegativeBinomial(theta=3.0), features={"g": sg.Categorical()}
        ).fit(X, y)
    result = sg.compare(poisson, negative, X, y, which="crps")
    d = row_law(poisson, X, y).crps() - row_law(negative, X, y).crps()
    assert result.overall["mean_diff"] == pytest.approx(d.mean(), rel=1e-12)
    chart = sg.crps_by_threshold(poisson, X, y, b=negative, decompose=True, n_redraws=19)
    assert chart.lattice
    for name in ("a", "b"):
        assert abs(chart.totals[name]["gap"]) <= 1e-10 * chart.totals[name]["crps"]


# --------------------------------------------------------------------------- #
# The mean tools' review classes, walked on crps_by_threshold
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def amount_glms():
    """Two Gamma SuperGLMs of amounts with a log offset, under frequency weights."""
    rng = np.random.default_rng(47)
    n = 400
    X = pd.DataFrame({"g": rng.choice(["a", "b"], n)})
    offset = np.log(rng.uniform(0.5, 1.5, n))
    y = rng.gamma(2.0, 50.0 * np.exp(offset) * np.where(X["g"] == "a", 1.0, 1.6))
    fits = [
        sg.SuperGLM(family="gamma", features=features, weight_semantics="frequency").fit(
            X, y, offset=offset
        )
        for features in ({"g": sg.Categorical()}, {})
    ]
    return *fits, X, y, offset


def test_crps_by_threshold_reads_or_refuses_each_argument(amount_glms):
    """With a second model and the split, each documented argument changes the payload or is
    refused with a sentence; an offset of a kind neither SuperGLM takes is refused. With one
    model and no split, ``clusters=`` and the second model's offsets have nothing to act on
    and are refused; ``alpha``, ``seed`` and ``n_redraws`` set the band and the luck line,
    which that call does not draw."""
    a, b, X, y, offset = amount_glms
    n = len(y)
    arguments = {
        "thresholds": np.geomspace(1.0, 2000.0, 60),
        "clusters": np.arange(n) // 4,
        "sample_weight": np.where(np.arange(n) % 2 == 0, 1.0, 2.0),
        "offset": offset,
        "a_offset": offset,
        "b_offset": offset,
        "offsets": {"mean": offset},
        "a_offsets": {"mean": offset},
        "b_offsets": {"mean": offset},
        "n_points": 90,
        "n_redraws": 29,
        "alpha": 0.1,
        "seed": 7,
    }
    calls = {
        "pair": (dict(b=b, decompose=True), {"offsets", "a_offsets", "b_offsets"}),
        "one": (
            {},
            {"clusters", "b_offset", "b_offsets", "offsets", "a_offsets"},
        ),
    }
    for label, (common, refused) in calls.items():
        plain = json.dumps(sg.crps_by_threshold(a, X, y, **common).to_json())
        seen = set()
        for name, value in arguments.items():
            if label == "one" and name in ("alpha", "seed", "n_redraws"):
                continue
            try:
                read = sg.crps_by_threshold(a, X, y, **common, **{name: value})
            except ValueError:
                seen.add(name)
                continue
            assert json.dumps(read.to_json()) != plain, (label, name)
        assert seen == refused, label


def test_frequency_weights_are_never_expanded_into_rows(amount_glms):
    """Rows standing for 1e14 identical rows each: the curves, CRPS and split equal the
    unit-weight ones (the weights are equal), ``n_rows`` counts the rows they stand for, and
    the luck line is drawn, from a binomial count per row rather than 4e16 outcomes. Weights
    that are not whole counts leave the luck line out, and a note says so."""
    a, b, X, y, offset = amount_glms
    common = dict(b=b, decompose=True, offset=offset, n_redraws=19)
    heavy = sg.crps_by_threshold(a, X, y, sample_weight=np.full(len(y), 1e14), **common)
    unit = sg.crps_by_threshold(a, X, y, **common)
    assert heavy.n_rows == len(y) * 10**14
    for name in ("brier_a", "brier_b", "mcb_a", "dsc_b", "unc"):
        # each a weighted mean of Brier terms in [0, 1], summed in another order
        np.testing.assert_allclose(
            getattr(heavy, name), getattr(unit, name), rtol=0, atol=len(y) * U
        )
    assert heavy.totals["a"]["crps"] == pytest.approx(unit.totals["a"]["crps"], rel=1e-12, abs=0)
    assert np.all(np.isfinite(heavy.luck_a)) and heavy.totals["b"]["mcb_luck"] is not None
    halves = sg.crps_by_threshold(a, X, y, sample_weight=np.full(len(y), 1.5), **common)
    assert halves.luck_a is None and halves.totals["a"]["mcb_luck"] is None
    assert any("not whole counts" in note for note in halves.notes)


def test_a_row_of_many_outcomes_redraws_the_law_of_their_share():
    """A row of ``m`` outcomes redraws its share at or below each threshold as the empirical
    distribution of ``m`` draws: a binomial count over ``m`` that never falls, holds where
    ``F`` holds and is all of them where ``F`` is 1. Over 40000 redraws its mean is ``F``, its
    variance ``F (1 - F) / m`` and the covariance of two thresholds ``F1 (1 - F2) / m``, each
    within five standard errors."""
    from types import SimpleNamespace

    from superglm.evaluation.threshold import _Split

    counts = np.array([1.0, 3.0, 7.0])
    split = _Split(SimpleNamespace(mass=counts, response=np.zeros(3)), 40_000, 5)
    levels = [np.full(3, f) for f in (0.2, 0.5, 0.5, 0.9, 1.0)]
    shares = [split._redrawn_counts(level) / counts for level in levels]
    for before, after in zip(shares, shares[1:], strict=False):
        assert np.all(after >= before)
    np.testing.assert_array_equal(shares[1], shares[2])
    assert np.all(shares[-1] == 1.0)
    assert np.all(np.rint(shares[1] * counts) == shares[1] * counts)
    r = len(shares[0])
    for f, share in zip((0.2, 0.5, 0.9), (shares[0], shares[1], shares[3]), strict=True):
        variance = f * (1.0 - f) / counts
        assert np.all(np.abs(share.mean(axis=0) - f) <= 5.0 * np.sqrt(variance / r))
        kurtosis = 3.0 + (1.0 - 6.0 * f * (1.0 - f)) / (counts * f * (1.0 - f))
        # five standard errors, and the mean's own error squared where those vanish
        spread = 5.0 * np.sqrt((kurtosis - 1.0) / r) + 25.0 / r
        assert np.all(np.abs(share.var(axis=0) / variance - 1.0) <= spread)
    joint = np.mean((shares[0] - 0.2) * (shares[3] - 0.9), axis=0)
    expected = 0.2 * 0.1 / counts
    spread = np.sqrt(0.2 * 0.8 * 0.9 * 0.1) / counts
    assert np.all(np.abs(joint - expected) <= 5.0 * spread / np.sqrt(r))


def test_a_gaussian_glm_with_a_spread_below_one_hundredth_is_read_at_it():
    """A Gaussian SuperGLM of outcomes near 1e-3 with a standard deviation near 1e-5: its law
    is N(mu, phi / w) at that spread, with no floor under it. The CRPS is the normal's closed
    form (Gneiting and Raftery 2007, eq. 5), and compare's log score is SciPy's density."""
    rng = np.random.default_rng(48)
    n = 300
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n)})
    y = 1e-3 * (1.0 + X["x"].to_numpy()) + 1e-5 * rng.standard_normal(n)
    model = sg.SuperGLM(family="gaussian", features={"x": sg.Numeric()}).fit(X, y)
    flat = sg.SuperGLM(family="gaussian", features={}).fit(X, y)
    mu, sd = model.predict(X), np.sqrt(likelihood_scale(model.result).phi)
    z = (y - mu) / sd
    crps = sd * (
        z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - 1.0 / np.sqrt(np.pi)
    )
    chart = sg.crps_by_threshold(model, X, y)
    assert chart.totals["a"]["crps"] == pytest.approx(np.mean(crps), rel=1e-10, abs=0)
    flat_log = -stats.norm.logpdf(y, flat.predict(X), np.sqrt(likelihood_scale(flat.result).phi))
    log = sg.compare(model, flat, X, y, which="log").overall["mean_diff"]
    own = -stats.norm.logpdf(y, mu, sd)
    assert log == pytest.approx(np.mean(own - flat_log), rel=1e-10, abs=0)


# --------------------------------------------------------------------------- #
# Laws the grid cannot follow, the split's totals and the redraws' threads
# --------------------------------------------------------------------------- #


def test_a_law_the_thresholds_cannot_resolve_is_named_in_words():
    """A Gaussian SuperGLM with a standard deviation near 1e-9 on outcomes three apart, and
    one at dispersion 0 (twenty equal outcomes fitted exactly): each row's law rises from 0 to
    1 inside one cell, so the curve's area is no reading of a CRPS near 0. The note says so in
    words and never as a share of that CRPS (it read 1.4e+09% and 2.4e+153%). A coarse grid on
    a law it resolves keeps its share. Mutation check: the share note alone fails."""
    rng = np.random.default_rng(49)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 300)})
    line = 2.0 + 3.0 * X["x"].to_numpy()
    narrow = line + 1e-9 * rng.standard_normal(300)
    flat_X, flat_y = pd.DataFrame({"g": np.zeros(20)}), np.ones(20)
    cases = (
        (sg.SuperGLM(family="gaussian", features={"x": sg.Numeric()}).fit(X, narrow), X, narrow),
        (sg.SuperGLM(family="gaussian", features={}).fit(flat_X, flat_y), flat_X, flat_y),
    )
    for model, rows, outcomes in cases:
        chart = sg.crps_by_threshold(model, rows, outcomes, decompose=True, n_redraws=19)
        totals = chart.totals["a"]
        assert totals["area"] > 2.0 * max(totals["crps"], 0.0)  # the law outruns the grid
        assert not any("%" in note for note in chart.notes)
        assert any(
            "cannot resolve model a's law" in note and "split's totals" in note
            for note in chart.notes
        )
    wide = line + 0.7 * rng.standard_normal(300)
    model = sg.SuperGLM(family="gaussian", features={"x": sg.Numeric()}).fit(X, wide)
    grid = np.linspace(wide.min() - 1.0, wide.max() + 1.0, 9)
    coarse = sg.crps_by_threshold(model, X, wide, thresholds=grid)
    share = abs(coarse.totals["a"]["gap"]) / coarse.totals["a"]["crps"]
    assert 1e-3 < share < 1.0
    assert coarse.notes == (
        f"model a's curve misses {100.0 * share:.2g}% of its CRPS on these thresholds; pass a "
        "finer or wider grid as thresholds=",
    )


def test_the_split_totals_integrate_per_threshold_and_per_row_differences():
    """MCB and DSC are small beside the areas they separate, so their totals are integrated
    from per-threshold (counts) or per-row (amounts) differences, not as differences of
    integrated areas. Counts: each total is the sum of its bars to 64u (the areas' difference
    missed the MCB by 3e-12 of it). Amounts: point masses that every threshold recalibrates
    to themselves have an MCB of 0 at each threshold and a total of exactly 0, not the
    +-1e-18 two equal areas leave when summed in different orders. Mutation check: the MCB
    total as the forecast's area less the recalibration's fails both."""
    rng = np.random.default_rng(18)
    X = pd.DataFrame({"g": rng.choice(["a", "b", "c"], 2000), "x": rng.uniform(0.0, 1.0, 2000)})
    rate = np.where(X["g"] == "a", 0.3, np.where(X["g"] == "b", 1.2, 2.5))
    y = rng.poisson(rate * np.exp(0.5 * X["x"])).astype(float)
    full = sg.SuperGLM(family="poisson", features={"g": sg.Categorical(), "x": sg.Numeric()})
    level = sg.SuperGLM(family="poisson", features={"g": sg.Categorical()})
    chart = sg.crps_by_threshold(full.fit(X, y), X, y, b=level.fit(X, y), decompose=True)
    widths = np.append(np.diff(chart.z), 1.0)
    for name in ("a", "b"):
        totals = chart.totals[name]
        for part, bars in (("mcb", f"mcb_{name}"), ("dsc", f"dsc_{name}"), ("unc", "unc")):
            bar_sum = float(widths @ getattr(chart, bars))
            assert totals[part] == pytest.approx(bar_sum, rel=64 * U, abs=0), (name, part)
    amounts = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 300)})
    line = 2.0 + 3.0 * amounts["x"].to_numpy() + 1e-9 * rng.standard_normal(300)
    point = sg.SuperGLM(family="gaussian", features={"x": sg.Numeric()}).fit(amounts, line)
    grid = np.linspace(1.5, 5.5, 101)  # no outcome on a threshold
    chart = sg.crps_by_threshold(point, amounts, line, thresholds=grid, decompose=True)
    assert np.all(chart.mcb_a == 0.0)
    assert chart.totals["a"]["mcb"] == 0.0


def test_the_luck_line_has_the_same_bits_at_one_and_four_threads(spread_models, monkeypatch):
    """The redraws' fits run one redraw per pooled task: at four workers they run on more than
    one thread and every number of the payload is the one worker's to the bit."""
    import threading

    import superglm.evaluation._threshold_kernels as kernels
    from superglm._parallel import parallel_config

    right, flat, X, y = spread_models
    threads = set()
    kernel = kernels.unit_redrawn_mcbs

    def spy(*args):
        threads.add(threading.get_ident())
        return kernel(*args)

    monkeypatch.setattr(kernels, "unit_redrawn_mcbs", spy)
    charts = []
    for workers in (1, 4):
        with parallel_config(n_jobs=workers):
            chart = sg.crps_by_threshold(right, X, y, b=flat, decompose=True, n_redraws=19)
        charts.append(json.dumps(chart.to_json()))
    assert len(threads) > 1
    assert charts[0] == charts[1]


# --------------------------------------------------------------------------- #
# The band's covariance, the luck line's ranks and the curves' one integration rule
# --------------------------------------------------------------------------- #


def test_one_pass_moments_are_the_two_pass_sandwich_far_from_zero(monkeypatch):
    """Differences near 1e6 with a spread of 1e-3, and one column no row moves along, read by
    rows and by clusters, under prior weights and frequency masses, in one block and in many:
    the one-pass covariance is the two-pass sandwich (``PairedUnits.moments``, centred about
    the mean) to 1e-9, and the still column's covariance and standard error are exactly 0.
    The sandwich does not move with a common shift, so the reference reads the differences
    less the first row's, whose mean keeps the spread's digits (about 1e6 its mean rounds by
    6e-8 of the spread). Sums about 0 cancel every digit here (the spread is 1e-18 of the
    squares). Mutation checks: centring each block at 0, or not shifting by the first row,
    fails."""
    rng = np.random.default_rng(84)
    n, k = 600, 5
    values = 1e6 + 1e-3 * rng.standard_normal((n, k))
    values[:, 2] = 0.37
    moving = [0, 1, 3, 4]
    weight, mass = rng.uniform(0.5, 2.0, n), rng.integers(1, 4, n).astype(float)

    def block(rows):
        return values[rows], None

    def shifted(rows):
        return values[rows] - values[0], None

    for clusters in (None, rng.integers(0, 40, n)):
        for cells in (_moments._BLOCK_CELLS, 7 * k):
            monkeypatch.setattr(_moments, "_BLOCK_CELLS", cells)
            units = _moments.PairedUnits(weight, mass, clusters)
            once = _moments.one_pass_moments(units, block, k)
            twice = units.moments(shifted, k)
            np.testing.assert_allclose(once.mean, values[0] + twice.mean, rtol=64 * U, atol=0)
            np.testing.assert_allclose(
                once.covariance[np.ix_(moving, moving)],
                twice.covariance[np.ix_(moving, moving)],
                rtol=1e-9,
                atol=0,
            )
            assert np.all(once.covariance[2] == 0.0) and np.all(once.covariance[:, 2] == 0.0)


def test_the_difference_band_is_centred_where_some_thresholds_move_no_row():
    """Two intercept-only Gaussian SuperGLMs fitted to 500 draws and to 1.5 times them plus
    0.2, read on the next 200: at the thresholds below or above every outcome no row's paired
    Brier score moves. The band's standard errors are the centred HC1 of the paired scores
    computed here from SciPy's normal CDFs, exactly 0 where nothing moves, and the band's
    covariance is that one; its sup-t, a quantile of 10,000 Gaussian draws, is that
    covariance's to the draws' error (about 3.02, within 2%: four of its standard errors).
    Mutation check: the uncentred sums gave 11.17 from the spurious variance of the still
    thresholds."""
    from superglm.evaluation.murphy import sup_t_critical
    from superglm.evaluation.threshold import _row_pass

    rng = np.random.default_rng(42)
    train, held = rng.normal(size=500), rng.normal(size=200)
    X_train, X = pd.DataFrame(index=range(500)), pd.DataFrame(index=range(200))
    a = sg.SuperGLM(family="gaussian", features={}).fit(X_train, train)
    b = sg.SuperGLM(family="gaussian", features={}).fit(X_train, 1.5 * train + 0.2)
    chart = sg.crps_by_threshold(a, X, held, b=b)
    events = held[:, None] <= chart.z[None, :]

    def squares(model):
        mean, sd = model.predict(X)[0], np.sqrt(likelihood_scale(model.result).phi)
        return (stats.norm.cdf(chart.z, mean, sd)[None, :] - events) ** 2

    d = squares(a) - squares(b)
    shifted = d - d[0]
    centred = shifted - shifted.mean(axis=0)
    covariance = centred.T @ centred * (200.0 / 199.0) / 200.0**2
    still = np.ptp(d, axis=0) == 0.0
    assert np.count_nonzero(still) > 50
    np.testing.assert_allclose(chart.difference, d.mean(axis=0), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(chart.difference_se, np.sqrt(np.diag(covariance)), rtol=1e-9)
    assert np.all(chart.difference_se[still] == 0.0)
    moments = _row_pass([row_law(a, X, held), row_law(b, X, held)], chart.z, None, False)[2]
    scale = np.sqrt(np.diag(covariance)).max()
    np.testing.assert_allclose(moments.covariance, covariance, rtol=0, atol=1e-9 * scale**2)
    assert chart.sup_t == pytest.approx(
        sup_t_critical(covariance, alpha=0.05, seed=42), rel=0.02, abs=0
    )


def test_the_luck_lines_scale_ranks_the_observed_curve_among_its_redraws():
    """100 exchangeable curves of 40 points, each read in turn as the observed MCB curve
    against the other 99: exactly ``floor(0.05 * 100) = 5`` rise above their luck line. The
    median and quantile that scale the line are read from all ``s + 1`` curves (Myllymaki et
    al. 2017, Remark 2), so the 100 statistics are exchangeable and a curve leaves the line
    exactly when it is among the 5 most extreme, the rank test's level. Mutation check: scaled
    by the 99 redraws alone, more than 5 leave."""
    from superglm.evaluation.threshold import _upper_envelope

    rng = np.random.default_rng(2026)
    curves = np.abs(np.cumsum(rng.standard_normal((100, 40)), axis=1)) * np.linspace(0.5, 2, 40)
    outside = 0
    for index, curve in enumerate(curves):
        line, live, _ = _upper_envelope(np.delete(curves, index, axis=0), 0.05, curve)
        outside += bool(np.any(live & (curve > line)))
    assert outside == 5


def test_a_threshold_where_most_curves_tie_does_not_set_the_luck_lines_scale():
    """39 redraws and an observed MCB curve at 30 thresholds; at one, 38 of the 40 curves are
    0 and two redraws move (to 1e-6 and 2e-6), as at the docs figure's smallest amounts. The
    95% quantile there lies 5% of the way from the ties to a mover, so a mover's scaled
    excess would be 20 and would set the scale of the whole line. That threshold is scaled by
    its largest excess instead: the line everywhere else is the one read without it, and
    there it is the scale times the larger move. Mutation check: the interpolated quantile
    alone gave a scale of 20 and lifted the line at every threshold."""
    from superglm.evaluation.threshold import _upper_envelope

    rng = np.random.default_rng(7)
    sims = np.abs(rng.standard_normal((39, 30))) * np.linspace(1.0, 2.0, 30)
    observed = np.abs(rng.standard_normal(30))
    sims[:, 10], observed[10] = 0.0, 0.0
    sims[3, 10], sims[8, 10] = 1e-6, 2e-6
    line, live, scale = _upper_envelope(sims, 0.05, observed)
    rest = np.delete(np.arange(30), 10)
    alone, _, scale_alone = _upper_envelope(sims[:, rest], 0.05, observed[rest])
    assert 1.0 < scale == scale_alone < 5.0
    np.testing.assert_array_equal(line[rest], alone)
    assert live[10] and line[10] == scale * 2e-6


def test_tied_maxima_at_unit_scale_stay_inside_the_luck_line():
    """40 exchangeable curves across 6 thresholds where 2 curves per threshold jump from the
    tied median to a common maximum, so 12 curves tie at Barnard's unit cutoff (``scale == 1``)
    and ``0/40`` exceed it. On pairs like ``(0.05, 0.21)`` and ``(0.41, 0.91)``,
    ``median + 1.0 * (top - median)`` rounds strictly below ``top`` in float64 and falsely
    flags 4/40 curves; preserving the exact anchor keeps the luck line at ``top`` and flags 0."""
    from superglm.evaluation.threshold import _upper_envelope

    base = np.array([5, 22, 31, 41, 92, 96]) / 100.0
    tops = np.array([21, 30, 40, 91, 95, 99]) / 100.0
    curves = np.tile(base, (40, 1))
    for j, top in enumerate(tops):
        curves[2 * j : 2 * j + 2, j] = top
    outside = 0
    for i, curve in enumerate(curves):
        line, live, scale = _upper_envelope(np.delete(curves, i, axis=0), 0.05, curve)
        assert scale == 1.0
        np.testing.assert_array_equal(line, tops)
        outside += bool(np.any(live & (curve > line)))
    assert outside == 0


def test_explicit_thresholds_integrate_the_area_and_the_split_by_one_rule():
    """A Bernoulli SuperGLM at probability 1/2 on fifty 0s and fifty 1s. At whole-number
    thresholds ``[0, 1]`` the counts are steps: the area is the CRPS, 1/4, and
    ``mcb - dsc + unc`` is the same area. At ``[0, 0.5]`` both read the cell rule, and agree
    again (an area of 1/8). A Poisson model at its own whole numbers is its default grid's.
    Mutation check: the row pass choosing steps from the laws alone gives 0.25 against 1/3,
    and 0.375 against 0.125."""
    y = np.tile([0.0, 1.0], 50)
    X = pd.DataFrame(index=range(100))
    model = sg.SuperGLM(family="binomial", features={}).fit(X, y)
    for grid, area, lattice in (([0, 1], 0.25, True), ([0, 0.5], 0.125, False)):
        chart = sg.crps_by_threshold(model, X, y, thresholds=grid, decompose=True, n_redraws=0)
        totals = chart.totals["a"]
        assert chart.lattice is lattice
        assert totals["area"] == pytest.approx(area, rel=4 * U, abs=0)
        split = totals["mcb"] - totals["dsc"] + totals["unc"]
        assert split == pytest.approx(totals["area"], rel=16 * U, abs=0)
    rng = np.random.default_rng(50)
    counts = rng.poisson(1.5, 300).astype(float)
    frame = pd.DataFrame(index=range(300))
    poisson = sg.SuperGLM(family="poisson", features={}).fit(frame, counts)
    default = sg.crps_by_threshold(poisson, frame, counts, decompose=True, n_redraws=0)
    given = sg.crps_by_threshold(
        poisson, frame, counts, thresholds=default.z, decompose=True, n_redraws=0
    )
    # Two calls on one grid: equal to a few roundings of the area, on any BLAS.
    area = default.totals["a"]["area"]
    assert given.lattice and given.totals["a"]["area"] == pytest.approx(area, rel=64 * U, abs=0)
    mcb = default.totals["a"]["mcb"]
    assert given.totals["a"]["mcb"] == pytest.approx(mcb, rel=0, abs=64 * U * area)


def test_a_whole_line_grid_steps_out_to_a_law_far_from_the_outcomes():
    """An intercept-only Gaussian SuperGLM fitted to alternating 99s and 101s (mean 100,
    standard deviation 1), scored on zeros and then on 300s. Its CRPS is the normal's closed
    form (Gneiting et al. 2005, as Jordan, Krueger and Lerch 2019 give it), about 99.436 at
    0. The default grid steps out from the outcomes by distances doubling from their range
    until the law's Brier term beyond is negligible, so it reaches past the law to where
    ``(1 - F)^2`` (or ``F^2`` below 300) is under ``1e-7`` of the CRPS, and the curve's area
    is the CRPS to the cell rule's error on 200 thresholds, with no note. Mutation check:
    stepping by the range 64 times ends the grid at 64, with an area of 64, as the review
    found."""
    X = pd.DataFrame(index=range(200))
    model = sg.SuperGLM(family="gaussian", features={}).fit(X, np.tile([99.0, 101.0], 100))
    sd = float(np.sqrt(likelihood_scale(model.result).phi))
    law = stats.norm(float(model.predict(X)[0]), sd)
    for outcome, end in ((0.0, -1), (300.0, 0)):
        chart = sg.crps_by_threshold(model, X, np.full(200, outcome))
        z = (outcome - law.mean()) / sd
        normal = (
            z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - 1.0 / np.sqrt(np.pi)
        )
        totals = chart.totals["a"]
        assert totals["crps"] == pytest.approx(sd * normal, rel=64 * U, abs=0)
        beyond = law.sf(chart.z[end]) if end else law.cdf(chart.z[end])
        assert beyond**2 <= 1e-7 * totals["crps"]
        assert totals["area"] == pytest.approx(totals["crps"], rel=1e-3, abs=0)
        assert chart.notes == ()


@pytest.mark.parametrize(("lattice", "lower"), [(True, 0.0), (False, 0.0), (False, -np.inf)])
def test_a_default_grid_with_no_end_inside_the_float_range_says_so(lattice, lower):
    """A law with half its mass beyond every amount, for counts, amounts on zero and above,
    and the whole line: its Brier terms never fall away, so no end of the default grid
    leaves less than ``1e-7`` of the CRPS beyond it. Each search steps out of the float range
    and says so in words, rather than return a grid that leaves part of the CRPS out.
    Mutation check: a cap of 64 steps returns a grid ending at 64 times the range on the
    whole line, and one ending at 2^64 for amounts, without a word."""
    from superglm.evaluation._law import RowLaw
    from superglm.evaluation.threshold import _default_grid

    def unscored() -> np.ndarray:
        raise AssertionError("the grid reads no score")

    law = RowLaw(
        kind="law",
        source="SuperGLM",
        response=np.array([1.0, 2.0, 3.0]),
        mass=np.ones(3),
        positions=np.arange(3),
        n_input=3,
        weight_reading="prior",
        censored=np.zeros(3, dtype=bool),
        lattice=lattice,
        support_lower=lower,
        quasi_log=np.zeros(3, dtype=bool),
        cdf=lambda z, at: np.full(len(at), 0.5),
        _log_score=unscored,
        _crps=unscored,
    )
    with pytest.raises(
        ValueError,
        match=r"^the default thresholds found no end beyond which the models' Brier scores "
        r"leave less than 1e-07 of the CRPS: stepping out from \d+, they reached "
        r"-?\d\.\d+e\+30\d without one, .* pass thresholds= reaching across them$",
    ):
        _default_grid([law], 200, 1e-7)


#: An intercept-only SuperGLM's family, the values it is fitted to, the outcomes it is scored
#: on, and whether 200 thresholds resolve its law there: not a law narrower than their
#: spacing, one a few floats wide, or a gamma of shape 0.54 over the 11 decades from 1 to it.
_GRID_CASES = {
    "line, wider, outcomes equal": ("gaussian", np.tile([-1e8, 1e8], 20), np.zeros(40), True),
    "line, wider": ("gaussian", np.tile([-1e8, 1e8], 20), np.linspace(-10.0, 10.0, 40), True),
    "line, far": ("gaussian", np.tile([99.0, 101.0], 20), np.zeros(40), True),
    "line, narrower": (
        "gaussian",
        np.tile([5.0 - 1e-3, 5.0 + 1e-3], 20),
        np.linspace(-100.0, 100.0, 40),
        False,
    ),
    "line, a few floats wide": (
        "gaussian",
        np.tile([1e20 - 1e5, 1e20 + 1e5], 20),
        np.full(40, 1e20),
        False,
    ),
    "amounts, wider, outcomes equal": ("gamma", np.tile([5e8, 1.95e10], 20), np.ones(40), False),
    "amounts, outcomes at zero": ("gamma", np.tile([0.1, 1.9], 20), np.zeros(40), True),
    "amounts, far": ("gamma", np.tile([1e5, 1.9e6], 20), np.linspace(1.0, 10.0, 40), True),
    "amounts, narrower": (
        "gamma",
        np.tile([1e3 - 0.1, 1e3 + 0.1], 20),
        np.geomspace(900.0, 1100.0, 40),
        False,
    ),
    "counts, wider, outcomes equal": ("poisson", np.full(40, 500.0), np.zeros(40), True),
    "counts, narrower": ("poisson", np.r_[np.zeros(39), 1.0], np.arange(0.0, 400.0, 10.0), True),
    "counts, past the whole numbers": ("poisson", np.full(40, 1e4), np.zeros(40), True),
    "counts, far past them": ("poisson", np.full(40, 2e7), np.zeros(40), False),
}


def _omitted_ends(family: str, law, z: np.ndarray, lattice: bool) -> float:
    """SciPy's integral of ``F^2`` below the grid and ``(1 - F)^2`` above it."""
    if family == "poisson":
        top = z[-1]
        first = top + 1.0 if lattice else np.ceil(top)
        counts = np.arange(first, max(first, law.isf(1e-170) + 1.0))  # S^2 < 1e-340 past it
        rest = 0.0 if lattice else (first - top) * law.sf(np.floor(top)) ** 2
        return rest + float(np.sum(law.sf(counts) ** 2))

    def squared(f, lo, hi):
        return integrate.quad(lambda x: f(x) ** 2, lo, hi, limit=400, epsabs=0, epsrel=1e-10)[0]

    if family == "gaussian":  # 40 standard deviations further, F^2 is below 1e-300
        reach = 40.0 * law.std()
        return squared(law.cdf, z[0] - reach, z[0]) + squared(law.sf, z[-1], z[-1] + reach)
    return squared(law.sf, z[-1], max(z[-1], law.isf(1e-150)))


def test_every_default_grid_end_bounds_the_brier_terms_it_leaves_out():
    """Gaussian, gamma and Poisson SuperGLMs whose laws are far wider than the outcomes
    (outcomes all equal among them, as in the review's Gaussian fitted to alternating -1e8 and
    1e8 and scored on zeros), far narrower, or far from them. On every default grid what lies
    beyond the ends, ``int F^2`` below and ``int (1 - F)^2`` above by SciPy, is under ``1e-7``
    of the CRPS, the thresholds are distinct, and where 200 of them resolve the law the curve's
    area is the CRPS to ``1e-3`` with no note on it; where they cannot (a law narrower than
    their spacing, or one a few floats wide at 1e20), the note says so. Counts past 2,048 whole
    numbers get 200 levels read as lines. Mutation checks: an end sized by the outcomes' range,
    as before, gives the all-zero grid and area 0 the review found; a count or amount search
    starting at the outcomes rather than the CRPS stops at 1 or 10 below a law at 2e7 or 1e10;
    a grid of every count reaches 2e4 thresholds; and a first step below the floats' spacing
    at 1e20 repeats thresholds. On the review's law each end lies within 1% of the least
    distance the bound holds at; without halving back from the doubled distance it lies up
    to twice as far, and the area misses four times as much (4.7e-4 against 1.2e-4)."""
    for case, (family, fitted, outcomes, resolved) in _GRID_CASES.items():
        X = pd.DataFrame(index=range(len(fitted)))
        model = sg.SuperGLM(family=family, features={}).fit(X, fitted)
        mean, phi = float(model.predict(X)[0]), float(likelihood_scale(model.result).phi)
        law = {
            "gaussian": stats.norm(mean, np.sqrt(phi)),
            "gamma": stats.gamma(1.0 / phi, scale=mean * phi),
            "poisson": stats.poisson(mean),
        }[family]
        chart = sg.crps_by_threshold(model, X, outcomes)
        z, totals = chart.z, chart.totals["a"]
        assert np.all(np.diff(z) > 0.0), case
        if family == "poisson":
            assert chart.lattice == np.array_equal(z, np.arange(len(z))), case
            assert len(z) <= 2048, case
        omitted = _omitted_ends(family, law, z, chart.lattice)
        assert omitted <= 1e-7 * totals["crps"], (case, omitted / totals["crps"])
        named = [note for note in chart.notes if "model a" in note]
        if resolved:
            assert totals["area"] == pytest.approx(totals["crps"], rel=1e-3, abs=0), case
            assert named == [], case
        else:
            assert len(named) == 1, case
    # The review's law, centred on its outcomes: each end is within 1% of the least distance
    # d at which a stretch max(d, CRPS) wide holds SciPy's F^2 within the tolerance.
    X = pd.DataFrame(index=range(40))
    model = sg.SuperGLM(family="gaussian", features={}).fit(X, np.tile([-1e8, 1e8], 20))
    chart = sg.crps_by_threshold(model, X, np.zeros(40))
    crps, sd = chart.totals["a"]["crps"], float(np.sqrt(likelihood_scale(model.result).phi))
    least = brentq(
        lambda d: max(d, crps) * stats.norm.sf(d / sd) ** 2 - 1e-7 * crps, crps, 100.0 * sd
    )
    for end in (-chart.z[0], chart.z[-1]):
        assert least <= end <= 1.01 * least


def test_one_models_curve_forms_no_covariance_across_its_thresholds():
    """One Poisson model of 50 rows at 3,000 whole-number thresholds: no difference, so no
    3,000 by 3,000 covariance (72 MB, with as much again in temporaries). The call's traced
    peak stays under a quarter of one such matrix, and its curve is the pair's first one, to
    the roundings of a mean of 50 squares in [0, 1] that the two routes sum in their own
    order. Mutation check: forming the covariance at the thresholds' width peaks above
    200 MB."""
    import tracemalloc

    rng = np.random.default_rng(51)
    y = rng.poisson(2.0, 50).astype(float)
    X = pd.DataFrame(index=range(50))
    model = sg.SuperGLM(family="poisson", features={}).fit(X, y)
    grid = np.arange(3000.0)
    sg.crps_by_threshold(model, X, y, thresholds=grid[:10])  # warm the imports
    tracemalloc.start()
    try:
        chart = sg.crps_by_threshold(model, X, y, thresholds=grid)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 0.25 * 8 * len(grid) ** 2
    pair = sg.crps_by_threshold(model, X, y, b=model, thresholds=grid[:40])
    np.testing.assert_allclose(chart.brier_a[:40], pair.brier_a, rtol=64 * U, atol=0)


# --------------------------------------------------------------------------- #
# A SuperGLM's law at its edges: large counts, the Poisson limit, no spread, p near 2
# --------------------------------------------------------------------------- #


def test_a_count_near_five_quadrillion_keeps_its_central_mass():
    """Poisson rows of mean 5e15 (below 2^53) at outcomes 0, 1 and -3 standard deviations
    from it: the law is normal to a skewness of 1.4e-8, so its log score is the normal's
    ``log(2 pi l) / 2 + z^2 / 2`` and its CRPS the normal's closed form, both to 1e-6.
    Subtracting ``y log l``, ``l`` and ``log y!``, each near 1.8e17, rounded the central mass
    to 1: a CRPS of 1e16 and a log score of 0. Small counts still read SciPy's mass. Mutation
    check: the subtracted log mass fails the log score and the CRPS."""
    from superglm.evaluation._law import _poisson_law

    rate = 5e15
    sd = np.sqrt(rate)
    y = rate + sd * np.array([0.0, 1.0, -3.0])
    z = (y - rate) / sd
    normal_log = 0.5 * np.log(2.0 * np.pi * rate) + 0.5 * z * z
    normal_crps = sd * (
        z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - 1.0 / np.sqrt(np.pi)
    )
    _, log_score, crps = _poisson_law(np.full(3, rate), y, np.ones(3))
    np.testing.assert_allclose(log_score(), normal_log, rtol=1e-6, atol=0)
    np.testing.assert_allclose(crps(), normal_crps, rtol=1e-6, atol=0)
    small = np.array([0.0, 2.0, 7.0, 30.0])
    _, log_score, _ = _poisson_law(np.full(4, 3.0), small, np.ones(4))
    np.testing.assert_allclose(log_score(), -stats.poisson.logpmf(small, 3.0), rtol=1e-13)


@pytest.mark.parametrize("size", [1e12, 1e16, 1e18])
def test_a_negative_binomial_near_its_poisson_limit_reads_as_the_poisson(size):
    """NB2 SuperGLMs of size 1e12 to 1e18 on twenty counts repeating 0 to 3, beside the
    Poisson SuperGLM: the success chance ``size / (size + mu)`` rounds to 1 there, so the law
    reads ``1 - p = mu / (size + mu)``. Its CDF at 0 to 8 is the Poisson's within the laws'
    own difference ``mu^2 / size`` (0.22313 at 0, not 0.10856 or 1), and the paired log score
    of the two models is 0 to that bound, not 7.39 or a refusal of infinite scores. An NB2 of
    size 2 (``p < 1 - p``) and one of size 5 (``p > 1 - p``) still read SciPy's. Mutation checks: the beta at ``p``, or the
    subtracted log gammas, fail."""
    from superglm.evaluation._law import _negative_binomial_cdf

    y = np.tile([0.0, 1.0, 2.0, 3.0], 5)
    X = pd.DataFrame(index=range(20))
    nb = sg.SuperGLM(family=sg.NegativeBinomial(theta=size), features={}).fit(X, y)
    poisson = sg.SuperGLM(family="poisson", features={}).fit(X, y)
    mu = float(nb.predict(X)[0])
    bound = 4.0 * mu * mu / size + 64 * U
    law, counts = row_law(nb, X, y), np.arange(9.0)
    cdf = np.array([law.cdf(k, np.arange(1))[0] for k in counts])
    np.testing.assert_allclose(cdf, stats.poisson.cdf(counts, mu), rtol=0, atol=bound)
    paired = sg.compare(nb, poisson, X, y, which="log").overall
    assert abs(paired["mean_diff"]) <= bound
    means, sizes = np.array([6.0, 1.0]), np.array([2.0, 5.0])
    ordinary = _negative_binomial_cdf(means, sizes, np.ones(2))
    read = np.array([ordinary(k, np.arange(2)) for k in counts])
    reference = stats.nbinom.cdf(counts[:, None], sizes, sizes / (sizes + means))
    np.testing.assert_allclose(read, reference, rtol=1e-13, atol=0)


def test_count_log_scores_keep_their_digits_to_a_hundred_trillion_trials():
    """Poisson, NB2 (size 2) and binomial SuperGLMs under prior weights from 1e3 to 1e14,
    scored at whole counts ``w y`` at their mean and 0.5 to 3 standard deviations off it:
    each log score is mpmath's at the same floats to ``64 u`` of the score plus the rounding
    of a chance or mean's last bit, ``u |w y - w mu|``. ``log n! - log k! - log (n - k)!``
    and the likelihood terms each near ``n log n`` cancelled there, by about 0.2 at 1e14.
    The review's binomial comparison at 1e14 trials, chances 0.5 against 0.500000001 at
    outcome 0.5, gives the analytic ``-2e-4`` per row in favour of the first model, not
    ``+0.0039``. Mutation checks: the log-gamma form of the binomial, or the NB2 family's own
    log density, fails."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 50
    X = pd.DataFrame(index=range(6))
    ones = np.ones(6)

    def fit(family, y):
        return sg.SuperGLM(family=family, features={}, weight_semantics="prior").fit(
            X, y, sample_weight=ones
        )

    models = {
        "poisson": fit("poisson", np.array([0.0, 1.0, 2.0, 3.0, 1.0, 2.0])),
        "nb2": fit(sg.NegativeBinomial(theta=2.0), np.array([0.0, 1.0, 2.0, 3.0, 1.0, 2.0])),
        "binomial": fit("binomial", np.array([0.0, 1.0, 0.0, 0.0, 1.0, 0.0])),
    }

    def reference(name, count, mu, w):
        c, n = mp.mpf(float(count)), mp.mpf(float(w))
        if name == "binomial":
            p = mp.mpf(float(mu))
            log_mass = (
                mp.loggamma(n + 1) - mp.loggamma(c + 1) - mp.loggamma(n - c + 1)
                + c * mp.log(p) + (n - c) * mp.log1p(-p)
            )  # fmt: skip
        elif name == "nb2":
            m, r = mp.mpf(float(w * mu)), mp.mpf(float(w * 2.0))
            log_mass = (
                mp.loggamma(c + r) - mp.loggamma(r) - mp.loggamma(c + 1)
                + r * mp.log(r / (r + m)) + c * mp.log(m / (r + m))
            )  # fmt: skip
        else:
            m = mp.mpf(float(w * mu))
            log_mass = c * mp.log(m) - m - mp.loggamma(c + 1)
        return -float(log_mass)

    offsets = np.array([0.0, 0.5, 1.0, -1.0, 2.0, -3.0])
    for name, model in models.items():
        mu = float(model.predict(X)[0])
        for w in (1e3, 1e6, 1e9, 1e12, 1e14):
            variance = w * mu * ((1.0 - mu) if name == "binomial" else 1.0 + mu / 2.0)
            counts = np.rint(w * mu + offsets * np.sqrt(variance))
            weight = np.full(6, w)
            y = counts / w
            got = row_law(model, X, y, sample_weight=weight).log_score()
            expected = np.array([reference(name, c, mu, w) for c in weight * y])
            bound = 64 * U * (1.0 + np.abs(expected) + np.abs(weight * y - w * mu))
            assert np.all(np.abs(got - expected) <= bound), (name, w, got - expected)

    binomial = models["binomial"]
    tilt = np.full(6, float(np.log(0.500000001 / 0.499999999) - special.logit(0.5)))
    base = np.full(6, float(-special.logit(binomial.predict(X)[0])))
    share, trials = np.full(6, 0.5), np.full(6, 1e14)
    paired = sg.compare(
        binomial, binomial, X, share, which="log", sample_weight=trials,
        a_offset=base, b_offset=base + tilt,
    ).overall  # fmt: skip
    p_a, p_b = binomial.predict(X, base)[0], binomial.predict(X, base + tilt)[0]
    expected = reference("binomial", 5e13, p_a, 1e14) - reference("binomial", 5e13, p_b, 1e14)
    assert expected == pytest.approx(-2.0e-4, rel=1e-6)
    assert paired["mean_diff"] == pytest.approx(expected, rel=1e-6, abs=0)


def test_the_uncertainty_reads_the_share_above_from_its_own_count():
    """Row 19: ``UNC(z) = c (1 - c)`` reads the share above the threshold from the count above,
    not as one minus the rounded share below. Rows standing for 1e15 outcomes at or below and
    one outcome above give ``c = 1e15 / (1e15 + 1)``, whose rounded complement is off by
    8e-4 of itself; the split's UNC is ``1e15 / (1e15 + 1)^2`` to ``4 u``. Mutation check:
    ``1 - c`` misses it by 8e-4."""
    X = pd.DataFrame({"g": np.zeros(4)})
    model = sg.SuperGLM(family="gaussian", features={}, weight_semantics="frequency").fit(
        X, np.array([0.0, 2.0, 4.0, 10.0]), sample_weight=np.ones(4)
    )
    rows = X.iloc[:2]
    chart = sg.crps_by_threshold(
        model, rows, np.array([0.0, 10.0]), sample_weight=np.array([1e15, 1.0]),
        thresholds=[5.0, 6.0], decompose=True, n_redraws=0,
    )  # fmt: skip
    assert chart.unc[0] == pytest.approx(1e15 / (1e15 + 1.0) ** 2, rel=4 * U, abs=0)


def test_a_binomial_chance_that_rounds_to_one_keeps_the_complement_the_model_holds():
    """Row 20, the review's case: an intercept-only binomial on five zeros and five ones read
    at offsets 40 and 41, where the chance rounds to 1 and the model holds its complement
    (4.2e-18 at 40). A zero scores ``-log q``, 40 and 41, so ``compare(..., which="log")``
    gives -0.5 per row, and ``P(Y <= 0) = q``. Then the binomial at chances ``1 - 1e-12`` and
    ``1e-12``, 1 to 1e9 trials, at the counts where its mass lies and at the far end: each
    log mass and CRPS is mpmath's at 60 digits to ``64 u``, the law taken at the smaller
    chance the model holds, and each probability to ``512 u``, the incomplete beta's own
    accuracy in a tail of 1e-28. Mutation checks: ``1 - p`` in the log mass refuses the
    review's comparison; the incomplete beta read at ``p`` near 1 misses the far probabilities
    and the CRPS by about 1e-4 of themselves."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60
    X = pd.DataFrame({"g": np.zeros(10)})
    model = sg.SuperGLM(family="binomial", features={}, weight_semantics="prior").fit(
        X, np.repeat([0.0, 1.0], 5), sample_weight=np.ones(10)
    )
    y = np.repeat([0.0, 1.0], 5)
    paired = sg.compare(
        model, model, X, y, which="log", a_offset=np.full(10, 40.0), b_offset=np.full(10, 41.0)
    ).overall
    assert paired["mean_diff"] == pytest.approx(-0.5, rel=64 * U, abs=0)
    law = row_law(model, X, y, offset=np.full(10, 40.0))
    _, q = model._predict_with_complement(X, offset=np.full(10, 40.0))
    np.testing.assert_allclose(law.log_score()[:5], -np.log(q[:5]), rtol=4 * U, atol=0)
    np.testing.assert_allclose(law.cdf(0.0, np.arange(10)), q, rtol=4 * U, atol=0)

    def reference(n: int, rare: float, near_one: bool, counts: list[int], cells: list[int]):
        """Log masses and CRPS at ``counts`` and ``F`` at ``cells``, the rare outcome (a
        failure near chance 1, a success near 0) at chance ``rare``; past 60 of it the mass
        is below 1e-200, so the sums stop there."""
        chance, reach = mp.mpf(rare), min(n, 60)
        tail = [mp.binomial(n, i) * chance**i * (1 - chance) ** (n - i) for i in range(reach + 1)]

        def below(k: int):
            if near_one:
                return mp.fsum(tail[n - k :]) if n - k <= reach else mp.mpf(0)
            return mp.fsum(tail[: k + 1]) if k <= reach else mp.mpf(1)

        def crps(s: int):
            first, last = (max(0, n - reach - 1), n - 1) if near_one else (0, min(n - 1, reach))
            ones = max(0, first - s) + max(0, min(s, n) - (last + 1))
            return ones + mp.fsum((below(k) - (s <= k)) ** 2 for k in range(first, last + 1))

        def log_mass(x: int):
            i = n - x if near_one else x
            return mp.log(mp.binomial(n, i)) + i * mp.log(chance) + (n - i) * mp.log1p(-chance)

        return (
            [float(-log_mass(x)) for x in counts],
            [float(crps(x) / n) for x in counts],
            [float(below(k)) for k in cells],
        )

    for rare in (1e-12, 1.0 - 1e-12):
        eta = float(mp.log(mp.mpf(rare) / (1 - mp.mpf(rare))))
        for n in (1, 2, 10, 1000, 10**6, 10**9):
            offset = np.full(4, eta)
            rows = X.iloc[:4]
            p, q = (float(v[0]) for v in model._predict_with_complement(rows, offset=offset))
            near_one = q < p
            ends = [0, 1, 2] if not near_one else [n - 2, n - 1, n]
            counts = sorted({min(max(c, 0), n) for c in (*ends, 0 if near_one else n)})
            cells = sorted({min(max(c, 0), n - 1) for c in (*ends, n - 3)})
            logs, crps, probabilities = reference(n, q if near_one else p, near_one, counts, cells)
            share = np.array(counts, dtype=float) / n
            weights = np.full(len(counts), float(n))
            law = row_law(
                model, rows.iloc[: len(counts)], share, sample_weight=weights,
                offset=offset[: len(counts)],
            )  # fmt: skip
            np.testing.assert_allclose(law.log_score(), logs, rtol=64 * U, atol=0)
            np.testing.assert_allclose(law.crps(), crps, rtol=64 * U, atol=0)
            one = row_law(
                model, rows.iloc[:1], np.zeros(1), sample_weight=np.full(1, float(n)),
                offset=offset[:1],
            )  # fmt: skip
            read = [float(one.cdf(k / n, np.arange(1))[0]) for k in cells]
            np.testing.assert_allclose(read, probabilities, rtol=512 * U, atol=0)


def _squared_survival(law) -> float:
    """``int_0^inf S(x)^2 dx``, the CRPS of an amount's law at outcome 0, by quadrature
    between the law's quantiles."""
    levels = law.isf(np.array([1e-150, 1e-30, 1e-12, 1e-6, 1e-3, 0.1, 0.5, 0.9, 0.999]))
    edges = np.unique(np.concatenate(([0.0], levels[np.isfinite(levels)])))
    return sum(
        integrate.quad(lambda x: law.sf(x) ** 2, lo, hi, limit=400, epsabs=0, epsrel=1e-12)[0]
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    )


def test_every_score_at_the_edge_of_its_laws_support_is_its_integral():
    """The scores this module reads at the floor of each law's support. A gamma law (shapes
    1e-3 to 1e4) at outcome 0 and at 1e-310, where ``x^k e^-x / k!`` must vanish or keep its
    log, as read directly and through a gamma SuperGLM whose small prior weight gives it a
    shape of 1e-3: the CRPS is SciPy's ``int S^2`` to ``1e-10`` of the mean, 0.00138369 at
    mean 1 and shape 0.001, not 1.00433609. Poisson rates from 1e-300 and NB2 sizes from
    1e-3 at count 0, and binomial shares 0 and 1 at chances 1e-9 to 1 - 1e-9: CRPS is SciPy's
    sum of squared tails (the Poisson's to ``u`` times its rate, the size of Wei and Held's
    terms) and the log score its closed form. A splice whose body is far above
    its threshold, narrow, wide, or empty, or whose tail is heavy or absent, at the smallest
    positive amount and at the threshold: the CRPS is the quadrature of SciPy's mixture.
    Mutation checks: the Poisson mass with its mean floored at 1e-300, as the review found,
    fails the gamma rows."""
    from superglm.distributional.checks.scores import crps_closed_form
    from superglm.distributional.splice_scores import splice_crps
    from superglm.evaluation._law import _binomial_law, _negative_binomial_law, _poisson_law

    for shape in (1e-3, 0.1, 1.0, 10.0, 1e4):
        theta = np.tile([1.0, 1.0 / np.sqrt(shape)], (2, 1))
        expected = _squared_survival(stats.gamma(shape, scale=1.0 / shape))
        got = crps_closed_form(sg.GammaLS(), np.array([0.0, 1e-310]), theta)
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)
    rng = np.random.default_rng(61)
    X = pd.DataFrame(index=range(200))
    gamma = sg.SuperGLM(family="gamma", features={}, weight_semantics="prior").fit(
        X, rng.gamma(2.0, 0.5, 200), sample_weight=np.ones(200)
    )
    phi = float(likelihood_scale(gamma.result).phi)
    weight = np.full(3, 1e-3 * phi)
    law = row_law(gamma, X.iloc[:3], np.zeros(3), sample_weight=weight)
    mean = float(gamma.predict(X)[0])
    expected = _squared_survival(stats.gamma(1e-3, scale=mean * 1e3))
    np.testing.assert_allclose(law.crps(), expected, rtol=0, atol=1e-10 * mean)

    zero = np.zeros(1)
    for rate in (1e-300, 1e-8, 1.0, 1e3):
        _, log_score, crps = _poisson_law(np.array([rate]), zero, np.ones(1))
        tail = stats.poisson.sf(np.arange(int(rate + 60 * np.sqrt(rate) + 60)), rate)
        # Wei and Held's terms are each about the rate, so they cancel to u times it
        assert crps()[0] == pytest.approx(np.sum(tail**2), rel=1e-12, abs=64 * U * rate)
        assert log_score()[0] == pytest.approx(rate, rel=4 * U, abs=0)
    for mean, size in ((1.0, 1e-3), (1.0, 1.0), (1e3, 1e6)):
        _, log_score, crps = _negative_binomial_law(np.array([mean]), np.array([size]), zero, np.ones(1))  # fmt: skip
        chance = size / (size + mean)
        tail = stats.nbinom.sf(np.arange(int(stats.nbinom.isf(1e-20, size, chance)) + 2), size, chance)  # fmt: skip
        assert crps()[0] == pytest.approx(np.sum(tail**2), rel=1e-10, abs=0)
        assert log_score()[0] == pytest.approx(size * np.log1p(mean / size), rel=16 * U, abs=0)
    for trials in (1.0, 7.0, 1e5):
        cells = np.arange(trials)
        for chance in (1e-9, 0.3, 1.0 - 1e-9):
            p, n = np.array([chance]), np.array([trials])
            for share, outcome in ((0.0, stats.binom.sf), (1.0, stats.binom.cdf)):
                _, log_score, crps = _binomial_law(p, 1.0 - p, share * n, n)
                tail = outcome(cells, int(trials), chance)
                assert crps()[0] == pytest.approx(np.sum(tail**2) / trials, rel=1e-10, abs=1e-300)
                closed = -trials * (np.log1p(-chance) if share == 0.0 else np.log(chance))
                assert log_score()[0] == pytest.approx(closed, rel=64 * U, abs=0)

    u = 1.0e4
    amounts = np.where(
        rng.random(600) < 0.06,
        u + stats.genpareto.rvs(0.3, scale=4000.0, size=600, random_state=rng),
        np.minimum(rng.lognormal(7.0, 1.0, 600), u),
    )
    frame = pd.DataFrame({"g": np.zeros(600)})
    splice = sg.Splice(sg.LogNormalLS(), threshold=u).fit(frame, amounts)
    row = frame.iloc[:1]
    fitted = splice._law(row, None)[2][0]
    for body_mean, body_sd, exceedance, tail_shape in (
        (5e4, 0.01, -800.0, 0.0),  # a body far above u, every row in it
        (9e3, 0.01, 0.0, 0.0),  # narrow, just below u
        (1e3, 3.0, 0.0, 3.0),  # wide, under a tail of shape near 1
        (1e3, 1.0, 800.0, -5.0),  # an empty body below a tail of shape near 0
    ):
        offsets = {
            "body.mean": np.log([body_mean / fitted[0]]),
            "body.scale": np.log([body_sd / fitted[1]]),
            "exceedance": np.array([exceedance]),
            "tail.shape": np.array([tail_shape]),
        }
        law = splice._law(row, offsets)
        _, _, body, tail, q, m, _ = law
        sigma = body[0, 1]
        log_normal = stats.lognorm(sigma, scale=np.exp(np.log(body[0, 0]) - 0.5 * sigma**2))
        pareto = stats.genpareto(tail[0, 1], scale=tail[0, 0])

        def cdf(z, log_normal=log_normal, pareto=pareto, q=q[0], m=m[0]):
            if z <= u:
                return m * min(np.exp(log_normal.logcdf(z) - log_normal.logcdf(u)), 1.0)
            return m + q * pareto.cdf(z - u)

        for outcome in (1e-300, u):
            edges = sorted({0.0, outcome, *np.geomspace(1e-3, u, 15), *(u - np.geomspace(1e-3, 300.0, 8))})  # fmt: skip
            expected = sum(
                integrate.quad(
                    lambda z, y=outcome, cdf=cdf: (cdf(z) - (y <= z)) ** 2,
                    lo, hi, limit=400, epsabs=0, epsrel=1e-10,
                )[0]
                for lo, hi in zip(edges[:-1], edges[1:], strict=True)
            ) + integrate.quad(lambda z, cdf=cdf: (1.0 - cdf(z)) ** 2, u, np.inf, limit=400)[0]  # fmt: skip
            got = splice_crps(law, u, np.array([outcome]))[0]
            assert got == pytest.approx(expected, rel=1e-7, abs=0), (body_mean, body_sd, outcome)


@pytest.mark.parametrize("weight", [4.0, 0.25])
@pytest.mark.parametrize("family", ["gamma", "gaussian", "tweedie1.5"])
def test_an_exact_fit_under_prior_weights_scores_as_its_point_mass(family, weight):
    """Twenty equal outcomes fitted exactly (dispersion 0), compared with themselves under a
    prior weight of 4 or 1/4: the log score and the CRPS give a difference of 0, and
    ``crps_by_threshold`` a CRPS within a few u of 0. The least normal float holds the place
    of 0 in each row's ``phi / w``, after the weight, so the gamma's shape ``w / phi`` stays
    finite. Mutation check: flooring ``phi`` before dividing by 4 overflows that shape ('the
    final natural channel is not representable')."""
    law = sg.families.tweedie(p=1.5) if family.startswith("tweedie") else family
    X, y = pd.DataFrame(index=range(20)), np.ones(20)
    model = sg.SuperGLM(family=law, features={}).fit(X, y)
    weights = np.full(20, weight)
    for which in ("log", "crps"):
        compared = sg.compare(model, model, X, y, which=which, sample_weight=weights)
        assert compared.overall["mean_diff"] == 0.0 and compared.overall["n"] == 20
    chart = sg.crps_by_threshold(model, X, y, sample_weight=weights)
    assert abs(chart.totals["a"]["crps"]) <= 64 * U


def test_a_tweedie_near_power_two_reads_the_gamma_of_its_mean_and_variance():
    """A Tweedie SuperGLM at ``p = 2 - 1e-15`` on outcomes within 0.5% of 1: its compound
    Poisson rate passes the generator's because ``2 - p`` is small, not its dispersion, so
    its law is near the gamma of shape ``k = mu^(2 - p) / phi``, not a normal. The law reads
    that gamma (Seal 1977): its CDF at the mean is SciPy's gamma's (0.500470, not 0.5), its
    log score the model's own likelihood, and its CRPS the gamma CDF's quadrature. The mean
    tools' redraws draw the same gamma. Its CRPS holds at any shape: at CV 1e-3 to 1e-9 the
    Gamma's closed form is the quadrature too (its two leading terms cancelled, off by a
    factor of 4 at 1e-9, and SciPy's ``beta(1/2, k)`` was 1e-9 off at shape 1e6). The last
    power below 2 reads it on every row; the first above 1 is refused in words. Mutation
    checks: the normal limit fails the CDF and log score; the cancelling terms, or SciPy's
    beta, fail the CRPS; normal redraws fail the draws."""
    from superglm.distributional.checks.scores import crps_closed_form
    from superglm.distributional.families.gamma import GammaLS
    from superglm.evaluation.forecast import Forecast

    y = np.tile([0.995, 0.9975, 1.0, 1.0025, 1.005], 40)
    X = pd.DataFrame(index=range(200))
    power = 2.0 - 1e-15
    model = sg.SuperGLM(family=sg.Tweedie(p=power), features={}).fit(X, y)
    mu, phi = float(model.predict(X)[0]), float(likelihood_scale(model.result).phi)
    shape = mu ** (2.0 - power) / phi
    gamma = stats.gamma(shape, scale=mu / shape)
    law = row_law(model, X, y)
    assert law.cdf(mu, np.arange(1))[0] == pytest.approx(gamma.cdf(mu), rel=1e-12, abs=0)
    own = np.array(
        [-model._distribution.log_likelihood(y[i : i + 1], np.array([mu]), np.ones(1), phi)
         for i in range(5)]
    )  # fmt: skip
    np.testing.assert_allclose(law.log_score()[:5], own, rtol=1e-9, atol=0)
    np.testing.assert_allclose(law.log_score()[:5], -gamma.logpdf(y[:5]), rtol=1e-9, atol=0)
    sd = gamma.std()

    def quadrature(value, cdf, centre, spread):
        edges = sorted({centre - 40 * spread, value, centre + 40 * spread})
        return sum(
            integrate.quad(
                lambda t: (cdf(t) - (value <= t)) ** 2, lo, hi, epsabs=0, epsrel=1e-12, limit=400
            )[0]
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        )

    reference = [quadrature(v, gamma.cdf, mu, sd) for v in y[:5]]
    np.testing.assert_allclose(law.crps()[:5], reference, rtol=1e-7, atol=0)
    draws = Forecast.from_model(model, X, y).sampler(np.random.default_rng(3))
    np.testing.assert_allclose(
        draws, np.random.default_rng(3).gamma(shape, mu / shape, 200), rtol=1e-12, atol=0
    )
    for cv in (1e-3, 1e-6, 1e-9):
        k = 1.0 / cv**2
        close = stats.gamma(k, scale=2.0 / k)
        points = 2.0 + 2.0 * cv * np.array([-2.0, 0.0, 0.7, 3.0])
        theta = np.column_stack((np.full(4, 2.0), np.full(4, cv)))
        reference = [quadrature(v, close.cdf, 2.0, 2.0 * cv) for v in points]
        # the quadrature's amounts resolve the spread only to u / cv
        np.testing.assert_allclose(
            crps_closed_form(GammaLS(), points, theta), reference, rtol=1e-9 + 64 * U / cv
        )
    # one float below 2 at a dispersion near 0.1, whose rate the generator still draws
    wide = np.tile([0.6, 0.8, 1.0, 1.3, 1.7], 40)
    top = float(np.nextafter(2.0, 1.0))
    last = sg.SuperGLM(family=sg.Tweedie(p=top), features={}).fit(X, wide)
    mu, phi = float(last.predict(X)[0]), float(likelihood_scale(last.result).phi)
    shape = mu ** (2.0 - top) / phi
    assert mu ** (2.0 - top) / (phi * (2.0 - top)) < 9.2e18
    edge = row_law(last, X, wide).cdf(mu, np.arange(1))[0]
    assert edge == pytest.approx(stats.gamma.cdf(mu, shape, scale=mu / shape), rel=1e-12, abs=0)
    assert sg.compare(last, last, X, wide, which="log").overall["mean_diff"] == 0.0
    first = sg.SuperGLM(family=sg.Tweedie(p=float(np.nextafter(1.0, 2.0))), features={}).fit(X, y)
    with pytest.raises(ValueError, match="is the nearest float to 1"):
        sg.compare(first, first, X, y, which="log")


def _crps_by_unit_cells(cdf, y: float, top: int = 400) -> float:
    """``int (F - 1{y <= z})^2 dz`` for a law on the whole numbers from 0, cell by cell: the
    distribution function holds on ``[k, k + 1)`` and the cell holding ``y`` is split there."""
    total = 0.0
    for k in range(top):
        f = float(cdf(k))
        if y <= k:
            total += (f - 1.0) ** 2
        elif y >= k + 1:
            total += f * f
        else:
            total += (y - k) * f * f + (k + 1 - y) * (1.0 - f) ** 2
    return total


@pytest.mark.parametrize("family", ["poisson", "nb2", "binomial"])
def test_an_outcome_between_a_count_laws_whole_numbers_has_its_step_where_it_falls(family):
    """A count SuperGLM scored on outcomes between whole numbers (0.5, 2.25 and 3.75) beside
    whole ones. Its law's distribution function holds
    from one whole number to the next, but each outcome's event turns on where the outcome
    falls. The CRPS, summed by hand over unit cells from SciPy's distribution with the
    outcome's cell split at it, is the law's exact CRPS, the default grid's area (up to its
    omitted ends, ``1e-7`` of the CRPS) and ``mcb - dsc + unc``; the note says the outcomes are
    not whole numbers. Mutation checks: holding each threshold's event across its cell gives
    the Poisson an area of 0.212 against a CRPS of 0.344 at 0.5 (as the review found).

    For ``binomial``, interior proportions with unit trial weights are refused with the fit's
    error rather than scored as single-trial outcomes."""
    if family == "binomial":
        X, y = pd.DataFrame(index=range(4)), np.array([0.3, 0.9, 0.0, 1.0])
        with pytest.raises(ValueError, match="sample_weight=trials"):
            sg.crps_by_threshold(_count_glm(family), X, y)
        return
    rng = np.random.default_rng(61)
    counts = rng.poisson(1.3, 200).astype(float)
    y = np.array([0.5, 2.25, 1.0, 3.75])
    spec = sg.NegativeBinomial(theta=2.0) if family == "nb2" else family
    model = sg.SuperGLM(family=spec, features={}).fit(pd.DataFrame(index=range(200)), counts)
    X = pd.DataFrame(index=range(len(y)))
    mu = float(model.predict(X)[0])
    if family == "poisson":
        law = stats.poisson(mu)
    else:
        size = float(model._distribution.theta)
        law = stats.nbinom(size, size / (size + mu))
    reference = np.array([_crps_by_unit_cells(law.cdf, value) for value in y])
    np.testing.assert_allclose(row_law(model, X, y).crps(), reference, rtol=1e-9, atol=0)
    chart = sg.crps_by_threshold(model, X, y, decompose=True, n_redraws=0)
    totals = chart.totals["a"]
    assert chart.lattice
    assert totals["area"] == pytest.approx(np.mean(reference), rel=1e-6, abs=0)
    split = totals["mcb"] - totals["dsc"] + totals["unc"]
    assert split == pytest.approx(totals["area"], rel=1e-12, abs=0)
    fractional = int(np.count_nonzero(y != np.floor(y)))
    assert any(note.startswith(f"{fractional} outcomes are not whole") for note in chart.notes)


def test_rates_under_exposure_read_their_own_lattice_or_a_counts_placed_steps():
    """Claim rates ``k / e`` on exposures ``e`` from 0.05 to 1. Under the default prior
    reading each row's law is ``C / e``, on its own lattice ``k / e``, so no grid of whole
    numbers holds every law: the rows are integrated by the cell rule as amounts are, and the
    area nears the exact CRPS as the thresholds are refined. Read as frequency weights, or
    with no weight, the law is a count, and the rates are outcomes between its whole numbers:
    each one's step is placed where it falls, so the default grid's area is the exact CRPS
    and ``mcb - dsc + unc`` that area, and the note points to the prior reading. Mutation
    check: holding each threshold's event across its cell misses both counts' CRPS by more
    than 10%."""
    rng = np.random.default_rng(62)
    n = 4000
    X = pd.DataFrame({"g": rng.choice(["a", "b"], n)})
    exposure = rng.uniform(0.05, 1.0, n)
    rate = rng.poisson(np.where(X["g"] == "a", 0.1, 0.3) * exposure) / exposure
    features = {"g": sg.Categorical()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prior = sg.SuperGLM(family="poisson", features=features).fit(
            X, rate, sample_weight=exposure
        )
        frequency = sg.SuperGLM(
            family="poisson", features=features, weight_semantics="frequency"
        ).fit(X, rate, sample_weight=exposure)
        unweighted = sg.SuperGLM(family="poisson", features=features).fit(X, rate)
    chart = sg.crps_by_threshold(prior, X, rate, sample_weight=exposure)
    assert not chart.lattice
    gaps = [abs(chart.totals["a"]["gap"])]
    for points in (2_000, 20_000):
        grid = np.linspace(0.0, chart.z[-1], points)
        finer = sg.crps_by_threshold(prior, X, rate, sample_weight=exposure, thresholds=grid)
        gaps.append(abs(finer.totals["a"]["gap"]))
    assert gaps[2] < gaps[1] < gaps[0]
    assert gaps[2] < 1e-3 * chart.totals["a"]["crps"]
    for model, weight in ((frequency, exposure), (unweighted, None)):
        chart = sg.crps_by_threshold(
            model, X, rate, sample_weight=weight, decompose=True, n_redraws=0
        )
        totals = chart.totals["a"]
        assert chart.lattice
        assert totals["area"] == pytest.approx(totals["crps"], rel=1e-6, abs=0)
        split = totals["mcb"] - totals["dsc"] + totals["unc"]
        assert split == pytest.approx(totals["area"], rel=1e-12, abs=0)
        assert any('weight_semantics="prior"' in note for note in chart.notes)


class _CountedCdf:
    """SciPy's ``special``, counting each binomial distribution function value it gives and
    stopping the caller once it asks for more than ``budget``."""

    def __init__(self, budget: float) -> None:
        self.values = 0
        self.budget = budget

    def __getattr__(self, name: str):
        return getattr(special, name)

    def _counted(self, function, *args):
        self.values += np.broadcast(*args).size
        if self.values > self.budget:
            raise AssertionError(f"more than {self.budget:.0f} distribution function values")
        return function(*args)

    def bdtr(self, *args):
        return self._counted(special.bdtr, *args)

    def bdtrc(self, *args):
        return self._counted(special.bdtrc, *args)

    def betainc(self, *args):
        return self._counted(special.betainc, *args)

    def betaincc(self, *args):
        return self._counted(special.betaincc, *args)

    def pdtr(self, *args):
        return self._counted(special.pdtr, *args)

    def pdtrc(self, *args):
        return self._counted(special.pdtrc, *args)


def test_a_binomial_crps_reads_a_window_of_each_rows_law_not_every_trial(monkeypatch):
    """Three hundred binomial shares of 90,000 to 110,000 trials each (prior weights), at
    chances near 1e-4, 0.3 and 0.97, with outcomes from the law, at 0 and 1 (runs of about
    30,000 cells whose Brier term is 1), and proportions between whole counts inside and
    outside the bulk of the law, which are snapped to their nearest whole count.
    The CRPS is ``sum_k (F(k) - 1{s <= k})^2`` over every cell of the support, written out
    here with ``math.fsum`` from the incomplete beta's ``F(k)`` below ``s`` and ``1 - F(k)`` from it
    (on a row at chance 1e-4 within 7e-16 of a 40-digit sum, where SciPy's ``bdtr`` is 2e-12
    away); the law's CRPS is that to within
    ``m u`` of the score, ``m`` the 4,000 cells a window sums at most (Higham 2002, sec.
    4.2). Its distribution function is read about 20 times per standard deviation of each
    row's law, where a scan of every trial reads it 3e7 times. Mutation checks: summing a
    window without counting the 1s outside it misses the outcomes at 0 and 1; a window of one
    standard deviation held without its bound misses every row; the scan of every trial reads
    the function 3e7 times."""
    import math

    from superglm.evaluation import _law

    chances = np.array([1e-4, 0.3, 0.97])
    fitted_on = pd.DataFrame({"g": np.repeat(["a", "b", "c"], 2)})
    successes = np.column_stack((1.0 - chances, chances)).ravel() * 1e6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperGLM(family="binomial", features={"g": sg.Categorical()}).fit(
            fitted_on, np.tile([0.0, 1.0], 3), sample_weight=successes
        )
    rng = np.random.default_rng(71)
    n = 300
    X = pd.DataFrame({"g": rng.choice(["a", "b", "c"], n)})
    p = np.asarray(model.predict(X), dtype=np.float64)
    trials = rng.integers(90_000, 110_001, n).astype(float)
    y = rng.binomial(trials.astype(np.int64), p) / trials
    b, a = int(np.flatnonzero(X["g"] == "b")[0]), int(np.flatnonzero(X["g"] == "a")[0])
    y[[b, b + 1]] = 0.0, 1.0
    y[b + 2] = (np.floor(trials[b + 2] * p[b + 2]) + 0.5) / trials[b + 2]
    y[a] = 30.25 / trials[a]
    spread = np.sqrt(trials * p * (1.0 - p))
    counted = _CountedCdf(budget=40.0 * np.sum(spread + 1.0))
    assert counted.budget < 3e6
    monkeypatch.setattr(_law, "special", counted)
    scores = row_law(model, X, y, sample_weight=trials).crps()
    monkeypatch.undo()

    def every_cell(i: int) -> float:
        whole, count = int(trials[i]), np.rint(trials[i] * y[i])
        k = np.arange(whole, dtype=np.float64)
        below = special.betaincc(k + 1.0, whole - k, p[i])
        cells = np.where(count <= k, special.betainc(k + 1.0, whole - k, p[i]), below) ** 2
        return math.fsum(cells) / trials[i]

    picked = [b, b + 1, b + 2, a, *range(0, n, 37)]
    reference = np.array([every_cell(i) for i in picked])
    assert reference[0] > 2e4 / trials[b] and reference[1] > 6e4 / trials[b + 1]
    np.testing.assert_allclose(scores[picked], reference, rtol=4000 * U, atol=0)


def test_a_binomial_law_reads_a_count_of_trials_past_a_c_int():
    """Ten billion trials, beyond the ``2**31 - 1`` SciPy's ``bdtr`` can read, at the chance
    a fit gives (about 4e-7) and one success: the share's distribution function at its mean
    count is SciPy's binomial ``P(C <= k)``, and its CRPS is ``sum_k (F(k) - 1{1 <= k})^2 / n``
    over the cells up to forty standard deviations past the mean, beyond which ``F`` is 1 in
    float64. SciPy's binomial distribution is itself good to about 1e-12 here, so the
    tolerance is 1e-10. Mutation check: ``bdtr`` wraps the trials and gives a NaN
    distribution function."""
    import math

    fitted_on = pd.DataFrame({"g": ["a", "a", "b", "b"]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperGLM(family="binomial", features={"g": sg.Categorical()}).fit(
            fitted_on, np.tile([0.0, 1.0], 2), sample_weight=np.array([1.0, 1e-10, 1.0, 0.5])
        )
    X = pd.DataFrame({"g": ["a"]})
    p = float(model.predict(X)[0])
    trials = 1e10
    mean = trials * p
    assert trials > 2**31 and 1e3 < mean < 1e4
    law = row_law(model, X, np.array([1.0 / trials]), sample_weight=np.array([trials]))
    k = np.arange(int(mean + 40.0 * math.sqrt(mean)))
    cells = stats.binom.cdf(k, int(trials), p)
    assert cells[-1] == 1.0
    reference = math.fsum((cells - (k >= 1)) ** 2) / trials
    np.testing.assert_allclose(law.crps(), [reference], rtol=1e-10, atol=0)
    middle = int(mean)
    found = law.cdf(middle / trials, np.array([0]))
    np.testing.assert_allclose(found, cells[[middle]], rtol=1e-10, atol=0)


@pytest.mark.parametrize("family", ["poisson", "nb2", "binomial"])
def test_a_threshold_at_a_weighted_count_holds_that_counts_mass(family):
    """Under prior weights a count law's outcome ``y = k / w`` is the count ``k``, and a
    threshold at it is the same rounded ``k / w``, whose product with ``w`` can land one
    rounding below ``k``: ``0.7 (3 / 0.7)`` and ``49 (1 / 49)`` do. The Brier score at that
    threshold reads the law at the whole count, ``F(k)``, as SciPy's distribution function
    does, for the Poisson, NB2 and binomial laws. Mutation check: flooring ``w z`` reads
    ``F(k - 1)``, a Poisson Brier score of 0.33 against 0.12."""
    w, k = (49.0, 1.0) if family == "binomial" else (0.7, 3.0)
    z = k / w
    assert w * z < k
    fitted_on = pd.DataFrame({"g": ["a", "a", "b", "b"]})
    spec = sg.NegativeBinomial(theta=2.0) if family == "nb2" else family
    y_fit = (
        np.array([0.0, 1.0, 0.0, 1.0]) if family == "binomial" else np.array([2.0, 5.0, 1.0, 4.0])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperGLM(
            family=spec, features={"g": sg.Categorical()}, weight_semantics="prior"
        ).fit(fitted_on, y_fit, sample_weight=np.array([1.0, 3.0, 2.0, 1.0]))
    X = pd.DataFrame({"g": ["a", "b", "a", "b"]})
    y = np.array([z, z, 2.0 * z, 0.0])
    weight = np.full(4, w)
    mean = np.asarray(model.predict(X), dtype=np.float64)
    if family == "poisson":
        at_k = stats.poisson.cdf(k, w * mean)
    elif family == "nb2":
        size = 2.0 * w
        at_k = stats.nbinom.cdf(k, size, size / (size + w * mean))
    else:
        at_k = stats.binom.cdf(k, int(w), mean)
    chart = sg.crps_by_threshold(model, X, y, sample_weight=weight, thresholds=[0.5 * z, z])
    expected = np.mean((at_k - (y <= z)) ** 2)
    np.testing.assert_allclose(chart.brier_a[1], expected, rtol=64 * U, atol=0)


def test_a_decomposed_chart_reads_the_same_across_grid_blocks(monkeypatch):
    """A gamma SuperLSS law on 300 rows at 40 thresholds, its distribution function read over
    the grid in blocks of 37 cells and its thresholds swept in blocks of 7, so blocks end mid
    row and mid grid: every threshold's Brier score, the calibration split and the totals
    equal one block's to a few ``u``."""
    from superglm.evaluation import _law
    from superglm.evaluation import _moments as moments_module

    rng = np.random.default_rng(29)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 300)})
    y = rng.gamma(2.0, np.exp(0.5 + X["x"].to_numpy()) / 2.0)
    family = sg.GammaLS()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperLSS(family, family.mean(sg.s("x", k=5)), family.scale()).fit_reml(X, y)

    def chart():
        found = sg.crps_by_threshold(model, X, y, decompose=True, n_redraws=19, n_points=40)
        parts = (found.brier_a, found.mcb_a, found.dsc_a, found.luck_a)
        totals = [found.totals["a"][key] for key in ("crps", "area", "mcb", "dsc", "unc")]
        return np.concatenate([*parts, totals])

    whole = chart()
    monkeypatch.setattr(_law, "_GRID_CELLS", 37)
    monkeypatch.setattr(moments_module, "_BLOCK_CELLS", 7 * 300)
    blocked = chart()
    np.testing.assert_allclose(blocked, whole, rtol=16 * U, atol=16 * U * np.max(np.abs(whole)))


# --------------------------------------------------------------------------- #
# Outcomes a law cannot give: off a count's lattice, or below the support
# --------------------------------------------------------------------------- #


def _count_glm(family: str, n: int = 200):
    rng = np.random.default_rng(63)
    counts = rng.poisson(1.3, n).astype(float)
    if family == "binomial":
        counts = (counts > 1.0).astype(float)
    spec = sg.NegativeBinomial(theta=2.0) if family == "nb2" else family
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sg.SuperGLM(family=spec, features={}).fit(pd.DataFrame(index=range(n)), counts)


def _lattice_warnings(record) -> list[str]:
    return [str(w.message) for w in record if issubclass(w.category, sg.PriorWeightLatticeWarning)]


@pytest.mark.parametrize("family", ["poisson", "nb2", "binomial"])
def test_a_count_laws_log_score_off_its_lattice_is_the_fits_quasi_likelihood_and_said_once(
    family,
):
    """A count SuperGLM's log score at an outcome between whole counts is the fit's own
    reading, its per-row log-likelihood (the density at a fractional count), and ``compare``
    says so once per call with the fit's ``PriorWeightLatticeWarning``, naming the rows and
    the models; whole outcomes, and rates ``k / w`` under prior weights ``w``, warn nothing.
    Mutation checks: without the warning the fractional case is silent; testing ``y`` rather
    than ``w y`` warns on the rates.

    For ``binomial``, interior proportions without trial weights are refused with the fit's
    error instead of warning, because a multi-trial proportion cannot be scored as one trial."""
    model = _count_glm(family)
    X = pd.DataFrame(index=range(4))
    if family == "binomial":
        with pytest.raises(ValueError, match="sample_weight=trials"):
            sg.compare(model, model, X, np.array([0.3, 0.0, 1.0, 0.9]), which="log")
        return
    other = _count_glm({"poisson": "nb2", "nb2": "poisson"}[family])
    fractional, whole = np.array([0.5, 1.0, 2.25, 0.0]), np.array([0.0, 1.0, 2.0, 3.0])
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = sg.compare(model, other, X, fractional, which="log")
    said = _lattice_warnings(record)
    assert len(said) == 1
    assert said[0].startswith(
        "2 of 4 rows have an outcome that the count laws of models a and b cannot give"
    )
    assert "quasi-likelihood" in said[0] and "-log P(Y = y)" in said[0]
    reference = _per_obs_log_likelihood(other, X, fractional) - _per_obs_log_likelihood(
        model, X, fractional
    )
    assert result.overall["mean_diff"] == pytest.approx(reference.mean(), rel=1e-12, abs=1e-15)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        sg.compare(model, other, X, whole, which="log")
    assert _lattice_warnings(record) == []
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        sg.compare(model, _count_glm("gaussian"), X, fractional, which="log")
    said = _lattice_warnings(record)
    assert len(said) == 1 and said[0].startswith("2 of 4 rows have an outcome that model a's")
    rng = np.random.default_rng(64)
    exposure = rng.uniform(0.05, 1.0, 300)
    rate = rng.poisson(1.3 * exposure) / exposure
    rows = pd.DataFrame(index=range(300))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        sg.compare(model, other, rows, rate, sample_weight=exposure, which="log")
    assert _lattice_warnings(record) == []


def _support_walk():
    """Each law route's model with outcomes holding one below its support at row 1."""
    rng = np.random.default_rng(65)
    n = 200
    X = pd.DataFrame(index=range(n))
    counts = rng.poisson(1.3, n).astype(float)
    amounts = rng.gamma(2.0, 50.0, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        glm = {
            name: sg.SuperGLM(family=spec, features={}).fit(X, y)
            for name, spec, y in (
                ("Poisson", "poisson", counts),
                ("NegativeBinomial", sg.NegativeBinomial(theta=2.0), counts),
                ("Binomial", "binomial", (counts > 1.0).astype(float)),
                ("Gamma", "gamma", amounts),
                ("Tweedie", sg.Tweedie(1.5), np.where(counts > 1.0, amounts, 0.0)),
                ("Gaussian", "gaussian", amounts - 100.0),
            )
        }
        gamma, nb, tweedie = sg.GammaLS(), sg.NegativeBinomialLS(), sg.TweedieLSS()
        lss = {
            "GammaLS": sg.SuperLSS(gamma, gamma.mean(), gamma.scale()).fit(X, amounts),
            "NegativeBinomialLS": sg.SuperLSS(nb, nb.mean(), nb.theta()).fit(X, counts),
            "TweedieLSS": sg.SuperLSS(tweedie, tweedie.mu(), tweedie.phi(), tweedie.p()).fit(
                X, np.where(counts > 1.0, amounts, 0.0)
            ),
        }
    count_y = np.array([1.0, -1.0, 2.0, 0.0])
    amount_y = np.array([10.0, -5.0, 20.0, 30.0])
    return (
        glm,
        lss,
        {
            "Poisson": count_y,
            "NegativeBinomial": count_y,
            "Binomial": np.array([1.0, 1.5, 0.0, 0.0]),
            "Gamma": amount_y,
            "Tweedie": amount_y,
            "GammaLS": amount_y,
            "NegativeBinomialLS": count_y,
            "TweedieLSS": amount_y,
        },
    )


def test_an_outcome_below_a_laws_support_is_refused_in_words_on_every_law_route():
    """A negative count or amount, or a binomial share above 1, has no probability under the
    law: its log score is infinite and the CRPS formulas, written for outcomes the law gives,
    return NaN (Poisson) or a finite number that is not the CRPS (the others, as they did
    before). Every law route (``crps_by_threshold``, and ``compare`` on the log score and the
    CRPS) refuses the row before scoring, naming it and the support; a Gaussian's negative
    outcome is scored, and a splice's non-positive amount keeps its own refusal. Mutation
    checks: without the GLM's or the SuperLSS's refusal, and without the 0 floor of the
    families that declare no support, cases here are scored or refused for another cause."""
    glm, lss, outcomes = _support_walk()
    X = pd.DataFrame(index=range(4))
    anchor = glm["Poisson"]
    for name, model in {**glm, **lss}.items():
        if name == "Gaussian":
            continue
        refusal = (
            rf"^1 of 4 rows have an outcome below 0, where a {name} law gives no probability "
            r"\(rows \[1\]\)"
        )
        if name == "Binomial":  # Refused with the fit's response-support error.
            refusal = r"^Binomial family requires y in \[0, 1\].*\[1\.5\]"
        y = outcomes[name]
        with pytest.raises(ValueError, match=refusal):
            sg.crps_by_threshold(model, X, y)
        for which in ("crps", "log"):
            with pytest.raises(ValueError, match=refusal.replace("^", "^model a: ")):
                sg.compare(model, anchor if name in lss else model, X, y, which=which)
    gaussian = glm["Gaussian"]
    negative = np.array([-5.0, -120.0, 3.0, 0.0])
    assert np.all(np.isfinite(row_law(gaussian, X, negative).crps()))
    sg.crps_by_threshold(gaussian, X, negative)
    rng = np.random.default_rng(66)
    big = rng.random(400) < 0.1
    amounts = np.where(
        big, 1e4 + rng.pareto(3.0, 400) * 5e3, np.minimum(rng.lognormal(7.0, 1.0, 400), 1e4)
    )
    frame = pd.DataFrame({"g": np.zeros(400)})
    splice = sg.Splice(sg.LogNormalLS(), threshold=1e4).fit(frame, amounts)
    with pytest.raises(ValueError, match=r"positive, finite loss amount.*rows \[1\]"):
        sg.crps_by_threshold(splice, frame.iloc[:4], np.array([100.0, -5.0, 2e4, 30.0]))


# --------------------------------------------------------------------------- #
# Supplied redraws behind the luck line, and the distribution-function rule
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def gamma_book():
    """A GammaLS whose Mean moves with ``x`` (CV 0.5), fitted on 600 rows and read on 400."""
    rng = np.random.default_rng(61)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 1000)})
    y = rng.gamma(4.0, np.exp(1.0 + X["x"].to_numpy()) / 4.0)
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean(sg.s("x", k=5)), family.scale()).fit(
        X.iloc[:600], y[:600], lambdas={"mean:x#wiggle": 1.0}
    )
    return model, X.iloc[600:].reset_index(drop=True), y[600:]


def test_a_sampler_that_returns_the_outcomes_puts_every_redraw_on_the_observed_curve(
    gamma_book,
):
    """A sampler that gives back the observed outcomes makes every redraw's events the
    observed ones, so every redraw's MCB is the observed MCB at every threshold: no threshold
    is live, the line is the curve itself and ``mcb_p`` is 1, exactly. Mutation check: reading
    each supplied outcome as a uniform (``outcome <= F(z)``) moves every redraw."""
    model, X, y = gamma_book
    chart = sg.crps_by_threshold(model, X, y, decompose=True, samplers={"a": lambda rng: y.copy()})
    totals = chart.totals["a"]
    assert totals["luck_source"] == "supplied"
    assert (totals["mcb_p"], totals["outside"]) == (1.0, 0)
    np.testing.assert_array_equal(chart.luck_a, chart.mcb_a)
    assert totals["mcb_luck"] == totals["mcb_on_thresholds"]


@pytest.mark.slow
def test_a_sampler_of_the_models_own_law_keeps_the_luck_lines_level(gamma_book):
    """200 samples of 400 rows drawn from the fitted GammaLS's own law, each read with redraws
    supplied by a sampler of that law: the line holds for the whole curve at once, so a
    sample leaves it anywhere with chance ``floor(0.05 * 40) / 40``; the share that does is
    in [2%, 12%]. Measured: 4.5% (9 of 200), and 3.0% with the law's own redraws. Mutation
    check: each threshold read against its own 95% point, with no whole-curve scale, flags 66%."""
    model, X, y = gamma_book
    law = sg.Forecast.from_model(model, X, y).sampler
    flagged = 0
    for seed in range(200):
        drawn = law(np.random.default_rng(5000 + seed))
        chart = sg.crps_by_threshold(
            model, X, drawn, decompose=True, seed=seed, samplers={"a": law}
        )
        flagged += chart.totals["a"]["outside"] > 0
    assert 0.02 <= flagged / 200 <= 0.12


def test_samplers_refusals_say_what_to_do(gamma_book, amount_glms):
    """``samplers=`` is refused in words: without ``decompose=True``, at no redraws, under a
    key that names no model, for frequency weights that are not whole counts, and for a sampler
    that returns the wrong number of outcomes (one per row where a row stands for two) or one
    that is not finite."""
    model, X, y = gamma_book
    n = len(y)

    def ask(samplers, **kwargs):
        sg.crps_by_threshold(model, X, y, samplers=samplers, **{"decompose": True, **kwargs})

    good = {"a": lambda rng: y.copy()}
    with pytest.raises(ValueError, match=r"only decompose=True draws.*pass both, or leave"):
        ask(good, decompose=False)
    with pytest.raises(ValueError, match=r"n_redraws of at least 1"):
        ask(good, n_redraws=0)
    for key in ("b", "c"):
        with pytest.raises(ValueError, match=rf"names '{key}', which is not a model here"):
            ask({key: good["a"]})
    with pytest.raises(ValueError, match=r"shape \(399,\).*each of the 400 rows the model reads"):
        ask({"a": lambda rng: y[1:].copy()})
    holes = np.where(np.arange(n) % 7 == 0, np.nan, y)
    with pytest.raises(ValueError, match=r"returned 58 outcomes that are not finite in redraw 0"):
        ask({"a": lambda rng: holes})
    a, _, X_glm, y_glm, offset = amount_glms

    def counted(weight):
        sg.crps_by_threshold(
            a, X_glm, y_glm, offset=offset, sample_weight=np.full(len(y_glm), weight),
            decompose=True, samplers={"a": lambda rng: y_glm.copy()},
        )  # fmt: skip

    with pytest.raises(ValueError, match=r"not whole counts.*leave samplers out"):
        counted(2.5)
    with pytest.raises(
        ValueError, match=r"shape \(400,\).*each of the 800 occurrences.*weight m stands for m"
    ):
        counted(2.0)


def _counted_book(amount_glms):
    """``amount_glms``'s first model and rows with counts 1, 2 and 3 in turn, the same rows
    written out once per occurrence, and a sampler of a gamma law per occurrence."""
    a, _, X, y, offset = amount_glms
    counts = 1.0 + np.arange(len(y)) % 3
    each = np.repeat(np.arange(len(y)), counts.astype(np.int64))
    scale = 50.0 * np.exp(offset[each])
    rows = {"X": X, "y": y, "offset": offset, "sample_weight": counts}
    written = {"X": X.iloc[each].reset_index(drop=True), "y": y[each], "offset": offset[each]}
    return a, rows, written, y[each], lambda rng: rng.gamma(2.0, scale)


def test_a_sampler_on_counted_rows_draws_each_occurrence(amount_glms):
    """A row of count ``m`` takes ``m`` supplied outcomes in turn, and each threshold reads how
    many are at or below it: the luck line is the one the same outcomes give the rows written
    out once per occurrence, at every threshold. Mutation checks: each row's count read from
    the occurrences after its own, or one outcome per row, moves the line or is refused."""
    a, rows, written, _, law = _counted_book(amount_glms)
    z = np.geomspace(5.0, 2000.0, 80)
    counted = sg.crps_by_threshold(a, **rows, thresholds=z, decompose=True, samplers={"a": law})
    reference = sg.crps_by_threshold(
        a, **written, thresholds=z, decompose=True, samplers={"a": law}
    )
    assert counted.totals["a"]["luck_source"] == reference.totals["a"]["luck_source"] == "supplied"
    for name in ("mcb_a", "luck_a"):
        # A Brier term is at most 1, so each sum carries rounding of a few u absolutely.
        np.testing.assert_allclose(
            getattr(counted, name), getattr(reference, name), rtol=1e-9, atol=64 * U
        )
    for name in ("outside", "mcb_p"):
        assert counted.totals["a"][name] == reference.totals["a"][name]
    own = sg.crps_by_threshold(a, **rows, thresholds=z, decompose=True)
    assert own.totals["a"]["luck_source"] == "model_law"
    assert not np.allclose(counted.luck_a, own.luck_a, rtol=1e-6)


def test_counted_rows_given_back_their_outcomes_lie_on_the_observed_curve(amount_glms):
    """Each occurrence given back its row's observed outcome makes every redraw's counts the
    observed ones, so every redraw's MCB is the observed MCB at every threshold: the line is
    the curve itself and ``mcb_p`` is 1, exactly."""
    a, rows, _, observed, _ = _counted_book(amount_glms)
    chart = sg.crps_by_threshold(a, **rows, decompose=True, samplers={"a": lambda rng: observed})
    totals = chart.totals["a"]
    assert (totals["luck_source"], totals["mcb_p"], totals["outside"]) == ("supplied", 1.0, 0)
    np.testing.assert_array_equal(chart.luck_a, chart.mcb_a)


def test_counted_rows_supplied_in_pieces_hold_one_piece_at_a_time(amount_glms):
    """A sampler may give its outcomes in pieces. They read as the same outcomes in one array,
    to the bit, though pieces end inside rows of three; pieces that do not add up to
    one outcome per occurrence are refused in the array's words. The observed outcomes given
    back in pieces, at thresholds that are some of those outcomes, put every redraw on the
    observed curve: an outcome at a threshold is at or below it. Rows that stand for many keep
    only their counts between thresholds, never their outcomes: eight rows standing for a
    million occurrences complete under a tracemalloc peak below one redraw's outcomes held in
    one array, a 39th of what holding every redraw's takes. Mutation checks: the pieces held
    whole; a row's counts in two pieces not added up; an outcome at a threshold read above it."""
    a, rows, _, observed, law = _counted_book(amount_glms)
    occurrences = int(np.sum(rows["sample_weight"]))

    def pieces(rng, extra=0):
        # Occurrences 100, 400 and 700 each start a row's second occurrence of three.
        return iter(np.split(np.resize(law(rng), occurrences + extra), [100, 400, 700]))

    whole = sg.crps_by_threshold(a, **rows, decompose=True, samplers={"a": law})
    split = sg.crps_by_threshold(a, **rows, decompose=True, samplers={"a": pieces})
    assert split.totals["a"]["luck_source"] == "supplied"
    assert split.to_json() == whole.to_json()
    for extra in (-1, 1):
        with pytest.raises(
            ValueError, match=rf"shape \({occurrences + extra},\).*each of the {occurrences} occ"
        ):
            sg.crps_by_threshold(
                a, **rows, decompose=True, samplers={"a": lambda rng, e=extra: pieces(rng, e)}
            )
    ties = sg.crps_by_threshold(
        a, **rows, thresholds=np.unique(observed)[::40], decompose=True,
        samplers={"a": lambda rng: iter(np.split(observed, [100, 400, 700]))},
    )  # fmt: skip
    assert (ties.totals["a"]["mcb_p"], ties.totals["a"]["outside"]) == (1.0, 0)
    np.testing.assert_array_equal(ties.luck_a, ties.mcb_a)

    _, _, X, y, offset = amount_glms
    counts = np.full(8, 125_000.0)
    total = int(counts.sum())
    ends = np.cumsum(counts).astype(np.int64)
    scale = 50.0 * np.exp(offset[:8])

    def many(rng):
        for start in range(0, total, 1 << 16):
            at = np.arange(start, min(start + (1 << 16), total))
            yield rng.gamma(2.0, scale[np.searchsorted(ends, at, side="right")])

    tracemalloc.start()
    try:
        chart = sg.crps_by_threshold(
            a, X.iloc[:8], y[:8], offset=offset[:8], sample_weight=counts, decompose=True,
            samplers={"a": many},
        )  # fmt: skip
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert chart.totals["a"]["luck_source"] == "supplied" and chart.n_redraws == 39
    assert peak < 8 * total


def test_the_supplied_route_leaves_every_other_field_unchanged(gamma_book):
    """Supplied redraws move only the luck line and its readings: the thresholds, the Brier
    curve, MCB, DSC, UNC and the totals are the default call's to the bit. The redraws are the
    model's own law's, drawn by another generator, so the line moves too."""
    model, X, y = gamma_book
    law = sg.Forecast.from_model(model, X, y).sampler
    plain = sg.crps_by_threshold(model, X, y, decompose=True)
    supplied = sg.crps_by_threshold(model, X, y, decompose=True, samplers={"a": law})
    for name in ("z", "brier_a", "mcb_a", "dsc_a", "unc"):
        np.testing.assert_array_equal(getattr(supplied, name), getattr(plain, name))
    moved = ("mcb_luck", "mcb_p", "outside", "luck_source")
    kept = {k: v for k, v in plain.totals["a"].items() if k not in moved}
    assert {k: supplied.totals["a"][k] for k in kept} == kept
    assert plain.totals["a"]["luck_source"] == "model_law"
    assert supplied.totals["a"]["luck_source"] == "supplied"
    assert not np.array_equal(supplied.luck_a, plain.luck_a)
    assert supplied.notes == plain.notes and supplied.n_redraws == plain.n_redraws == 39


def test_a_curve_without_a_luck_line_names_no_source(amount_glms):
    """A luck line left out (weights that are not whole counts, or no redraws) has no source."""
    a, _, X, y, offset = amount_glms
    for kwargs in ({"sample_weight": np.full(len(y), 1.5)}, {"n_redraws": 0}):
        chart = sg.crps_by_threshold(a, X, y, offset=offset, decompose=True, **kwargs)
        assert chart.totals["a"]["luck_source"] is None and chart.luck_a is None


def test_distribution_function_reason_is_lss_cdfs_rule():
    """``distribution_function_reason`` and ``_lss_cdf`` enforce one CDF rule across all families.

    Any ``DistributionFunctionFamily`` answers at unit weight and any
    ``PriorWeightedDistributionFunctionFamily`` answers under prior weights (matching SciPy),
    while unsupported families refuse with the exact reason text. Mutation check: evaluating
    negative binomial rates at unit weight disagrees with SciPy.
    """
    from superglm.evaluation._law import _lss_cdf, distribution_function_reason

    at = np.arange(3)
    prior = np.array([1.0, 2.0, 4.0])
    nb = np.column_stack(([0.5, 2.0, 7.0], [1.5, 3.0, 0.7]))
    gamma = np.column_stack(([1.0, 3.0, 10.0], [0.5, 0.2, 1.1]))
    read = {
        ("NegativeBinomialLS", None): (
            sg.NegativeBinomialLS(), nb, 2.0,
            stats.nbinom.cdf(2, nb[:, 1], nb[:, 1] / (nb[:, 1] + nb[:, 0])),
        ),
        ("NegativeBinomialLS", "prior"): (
            sg.NegativeBinomialLS(), nb, 2.0,
            stats.nbinom.cdf(2 * prior, prior * nb[:, 1], nb[:, 1] / (nb[:, 1] + nb[:, 0])),
        ),
        ("GammaLS", None): (
            sg.GammaLS(), gamma, 2.0,
            stats.gamma.cdf(2.0, 1 / gamma[:, 1] ** 2, scale=gamma[:, 0] * gamma[:, 1] ** 2),
        ),
        ("GammaLS", "prior"): (
            sg.GammaLS(), gamma, 2.0,
            stats.gamma.cdf(
                2.0, prior / gamma[:, 1] ** 2, scale=gamma[:, 0] * gamma[:, 1] ** 2 / prior
            ),
        ),
    }  # fmt: skip
    for (name, weights), (family, theta, level, expected) in read.items():
        weighted = None if weights is None else prior
        assert distribution_function_reason(family, weighted) is None, name
        got = _lss_cdf(family, theta, weighted)(level, at)
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=0)
    assert distribution_function_reason(sg.LogNormalLS(), None) is None
    reason = distribution_function_reason(sg.LogNormalLS(), prior)
    assert reason == (
        "LogNormalLS under prior weights other than 1 gives no distribution "
        "function here, and the Brier score of each threshold reads one; compare the "
        "models' CRPS with superglm.compare(..., which='crps') instead"
    )
    with pytest.raises(ValueError) as refused:
        _lss_cdf(sg.LogNormalLS(), np.ones((3, 2)), prior)(1.0, at)
    assert str(refused.value) == reason


def test_a_crps_that_is_not_finite_is_its_own_refusal(gamma_book, monkeypatch):
    """A row whose CRPS is not finite is refused as ``NonFiniteCrpsError``, a ``ValueError``,
    so a caller tells it from every other refusal by its type."""
    from superglm.evaluation import _law
    from superglm.evaluation.threshold import NonFiniteCrpsError

    model, X, y = gamma_book
    real = _law._lss_law

    def broken(*args, **kwargs):
        law = real(*args, **kwargs)
        values = law.crps()
        values[3] = np.inf
        return dataclasses.replace(law, _crps=lambda: values)

    monkeypatch.setattr(_law, "_lss_law", broken)
    with pytest.raises(NonFiniteCrpsError, match=r"CRPS is not finite on 1 of 400 rows"):
        sg.crps_by_threshold(model, X, y)
    assert issubclass(NonFiniteCrpsError, ValueError)


#: ``_default_payloads`` as master gave it before ``samplers=`` (0d5915eb4).
DEFAULT_PAYLOADS = Path(__file__).parent / "fixtures" / "threshold_scores_default_payloads.json"


def _default_payloads() -> dict:
    """Default calls on a Poisson GLM's counts, decomposed, and on two GammaLS fits of amounts,
    compared and decomposed."""
    rng = np.random.default_rng(31)
    X = pd.DataFrame({"g": rng.choice(["a", "b", "c"], 400)})
    level = np.where(X["g"] == "a", 1.0, np.where(X["g"] == "b", 2.0, 3.0))
    counts = rng.poisson(level).astype(float)
    amounts = rng.gamma(4.0, level / 4.0)
    family = sg.GammaLS()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        glm = sg.SuperGLM(family="poisson", features={"g": sg.Categorical()}).fit(X, counts)
        full = sg.SuperLSS(family, family.mean(sg.cat("g")), family.scale()).fit(X, amounts)
        flat = sg.SuperLSS(family, family.mean(), family.scale()).fit(X, amounts)
        return {
            "counts": sg.crps_by_threshold(glm, X, counts, decompose=True).to_json(),
            "amounts": sg.crps_by_threshold(full, X, amounts, b=flat, decompose=True).to_json(),
        }


#: Curves that are differences of Brier scores, whose rounding is the Brier score's.
_SPLIT_CURVES = ("mcb", "dsc", "luck")

#: The payload's numbers pass through SciPy's distribution functions, whose agreement across
#: platforms is not a fixed multiple of ``u`` (a tail CDF is ``exp`` of a sum of tens, so one
#: ulp there is tens of ``u``): each number is held to the rounding contract, ``1e-12`` of
#: its scale.
_PLATFORM = 1e-12

#: The luck line is an order statistic of the redraws' MCB rescaled by their whole-curve
#: spread, which amplifies that rounding; the decision it drives, ``outside``, stays exact.
_LUCK_AMPLIFICATION = 16


def _assert_payload_pinned(new, old, path: str = "", size: float | None = None) -> None:
    """``new`` equals ``old``: a curve within ``_PLATFORM`` of its largest magnitude, or of
    the largest Brier score for the split's curves (each a difference of Brier scores, which
    carries their rounding; the luck line within ``_LUCK_AMPLIFICATION`` times that); a total
    within ``_PLATFORM`` of its model's largest total; ``sup_t`` within ``1e-6`` of itself (its
    Gaussian draws' covariance factor varies with the BLAS); anything else exactly."""
    if isinstance(old, dict):
        assert isinstance(new, dict) and new.keys() == old.keys(), path
        numbers = [abs(v) for v in old.values() if isinstance(v, float)]
        inner = max(numbers) if path.startswith(".totals.") and numbers else None
        briers = [abs(v) for key in ("brier_a", "brier_b") for v in old.get(key) or ()]
        for key in old:
            split = key.startswith(_SPLIT_CURVES) and briers
            _assert_payload_pinned(
                new[key], old[key], f"{path}.{key}", max(briers) if split else inner
            )
    elif isinstance(old, list) and old and all(isinstance(v, float) for v in old):
        luck = path.rsplit(".", 1)[-1].startswith("luck")
        bound = (_LUCK_AMPLIFICATION if luck else 1) * _PLATFORM * (size or max(map(abs, old)))
        assert len(new) == len(old) and all(
            abs(a - b) <= bound for a, b in zip(new, old, strict=True)
        ), path
    elif isinstance(old, float) and path.endswith(".sup_t"):
        assert new == pytest.approx(old, rel=1e-6, abs=0), path
    elif isinstance(old, float):
        assert isinstance(new, float) and abs(new - old) <= _PLATFORM * (size or abs(old)), path
    else:
        assert new == old and type(new) is type(old), path


@pytest.mark.pins_behaviour
def test_crps_by_threshold_default_payload_keeps_its_fields():
    """Pins a default call's JSON to master's before ``samplers=`` (0d5915eb4): the same fields
    and numbers, with ``luck_source`` the one field each decomposed total gains."""
    pinned = json.loads(DEFAULT_PAYLOADS.read_text(encoding="utf-8"))
    payloads = _default_payloads()
    sources = [
        t.pop("luck_source", "model_law") for p in payloads.values() for t in p["totals"].values()
    ]
    assert sources == ["model_law"] * 3
    for name, payload in payloads.items():
        _assert_payload_pinned(json.loads(json.dumps(payload)), pinned[name], "")


# --------------------------------------------------------------------------- #
# A grid of thresholds read at once
# --------------------------------------------------------------------------- #


def _exact_count_law(mp, law: int, parameters: tuple[float, ...]):
    """A count law's mass, distribution function and mode at mpmath's working precision."""
    from superglm.evaluation._threshold_kernels import NEGATIVE_BINOMIAL, POISSON

    if law == POISSON:
        rate = mp.mpf(parameters[0])
        return (
            lambda k: mp.exp(-rate) * rate**k / mp.factorial(k),
            lambda k: mp.gammainc(k + 1, rate, mp.inf, regularized=True),
            np.floor(parameters[0]),
        )
    if law == NEGATIVE_BINOMIAL:
        mean, size = (mp.mpf(value) for value in parameters)
        success = size / (size + mean)
        return (
            lambda k: (
                mp.exp(mp.loggamma(k + size) - mp.loggamma(size) - mp.loggamma(k + 1))
                * success**size
                * (1 - success) ** k
            ),
            # Each tail from its own incomplete beta, which converges where it is the smaller.
            lambda k: (
                mp.betainc(size, k + 1, 0, success, regularized=True)
                if k <= parameters[0]
                else 1 - mp.betainc(k + 1, size, 0, 1 - success, regularized=True)
            ),
            np.floor((parameters[1] - 1.0) * parameters[0] / parameters[1])
            if parameters[1] > 1.0
            else 0.0,
        )
    trials, chance = int(parameters[0]), mp.mpf(parameters[1])
    return (
        lambda k: mp.binomial(trials, k) * chance**k * (1 - chance) ** (trials - k),
        lambda k: (
            mp.betainc(trials - k, k + 1, 0, 1 - chance, regularized=True)
            if k <= trials * parameters[1]
            else 1 - mp.betainc(k + 1, trials - k, 0, chance, regularized=True)
        ),
        np.floor((trials + 1) * parameters[1]),
    )


def test_the_count_walk_reads_each_tail_to_its_rounding_against_forty_digits():
    """The walk alone (``lattice_cdf``), fed its mode's mass at 40 digits rounded once, on
    Poisson, NB2 and binomial laws with means from 1e-6 to 900 and NB2 sizes from 0.01 to 1e6,
    read at the counts -1 to 79, a spread to 520 and far past its window (1e6, ``2^53`` and
    infinity): each ``F`` is within ``(5R + 3) u min(F, 1 - F) + u`` of the law's, ``R`` the
    window's end (the masses' ``gamma_{4R}``, a tail sum's ``gamma_R``, the mode's rounding,
    and the ``u`` of ``1 - S`` with the ``u / 4`` left past ``R``), and ``(R + 1) 2^-1074``
    more where masses fall below the normal range, as a binomial of 500 trials at 0.9 has
    below count 94. The laws whose tails take more than ``_WALK_COUNTS`` counts to fall to
    ``u / 4`` (a Poisson of mean 900, NB2s of size 0.01 and of mean 500) are left to be read
    one threshold at a time.
    Mutation checks: a walk started at count 0 rather than at the mode misses, or overflows
    and leaves the law unwalked; leaving ``2^-40`` past the window misses the upper tails; a
    gather one count off and an NB2 ratio without its size each miss."""
    mp = pytest.importorskip("mpmath")
    from superglm.evaluation._threshold_kernels import (
        BINOMIAL,
        NEGATIVE_BINOMIAL,
        POISSON,
        lattice_cdf,
        native,
    )

    laws = [
        *((POISSON, (rate,)) for rate in (1e-6, 0.3, 4.0, 37.5, 300.0, 900.0)),
        *(
            (NEGATIVE_BINOMIAL, pair)
            for pair in (
                (0.5, 0.01), (3.0, 0.3), (3.0, 2.0), (19.0, 250.0), (40.0, 1e6), (500.0, 3.0)
            )
        ),
        *((BINOMIAL, pair) for pair in ((30.0, 0.2), (60.0, 0.97), (100.0, 0.5), (500.0, 0.9))),
    ]  # fmt: skip
    spread = [94.0, 100.0, 119.0, 200.0, 299.0, 300.0, 301.0, 380.0, 449.0, 450.0, 451.0]
    far = [480.0, 499.0, 500.0, 520.0, 1e6, 2.0**53, np.inf]
    counts = np.concatenate((np.arange(-1.0, 80.0), spread, far))
    misses, unwalked = [], []
    with mp.workdps(40):
        for law, parameters in laws:
            mass, cdf, mode = _exact_count_law(mp, law, parameters)
            if law == POISSON:
                ratio = (parameters[0],) * 3
            elif law == NEGATIVE_BINOMIAL:
                ratio = (parameters[0] / (parameters[0] + parameters[1]), parameters[1], 0.0)
            else:
                ratio = (parameters[1], 1.0 - parameters[1], parameters[0])
            out, ends = lattice_cdf(
                native([counts]), native([mode]), native([float(mass(int(mode)))]), law,
                *(native([value]) for value in ratio),
            )  # fmt: skip
            last = int(ends[0])
            if last < 0:
                unwalked.append((law, parameters))
                continue
            # Past the window, and past a binomial's trials, the law's F is 1 within far less
            # than u for every law here.
            top = parameters[0] if law == BINOMIAL else 1e5
            exact = [mp.mpf(0) if k < 0 else mp.mpf(1) if k >= top else cdf(int(k)) for k in counts]
            tails = np.array([float(min(f, 1 - f)) for f in exact])
            error = np.array([float(abs(mp.mpf(v) - f)) for v, f in zip(out[0], exact)])
            bound = (5 * last + 3) * U * tails + U + (last + 1) * 2.0**-1074
            if np.any(error > bound):
                misses.append((law, parameters, last, float(np.max(error / bound))))
    assert not misses, misses
    assert unwalked == [
        (POISSON, (900.0,)),
        (NEGATIVE_BINOMIAL, (0.5, 0.01)),
        (NEGATIVE_BINOMIAL, (500.0, 3.0)),
    ]


@pytest.fixture(scope="module")
def count_pairs():
    """Count GLM pairs, each a model with an input and one without it: Poisson and NB2 on
    counts, and Poisson on rates under exposure as prior weights."""
    rng = np.random.default_rng(73)
    n = 1500
    X = pd.DataFrame({"g": rng.choice(["a", "b", "c"], n), "h": rng.uniform(0.0, 1.0, n)})
    mean = np.where(X["g"] == "a", 0.3, np.where(X["g"] == "b", 1.2, 2.5)) * np.exp(X["h"])
    exposure = rng.uniform(0.1, 1.0, n)
    books = (
        ("poisson", rng.poisson(mean).astype(float), None),
        (sg.families.nb2(theta=1.5), rng.negative_binomial(1.5, 1.5 / (1.5 + mean)) * 1.0, None),
        ("poisson", rng.poisson(mean * exposure) / exposure, exposure),
    )
    pairs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for family, y, weight in books:
            full = sg.SuperGLM(
                family=family, features={"g": sg.Categorical(), "h": sg.Spline(n_knots=5)}
            ).fit(X, y, sample_weight=weight)
            flat = sg.SuperGLM(family=family, features={"h": sg.Spline(n_knots=5)}).fit(
                X, y, sample_weight=weight
            )
            pairs.append((full, flat, y, weight))
    return X, pairs


def test_count_curves_read_on_whole_numbers_are_the_per_threshold_readings(
    count_pairs, monkeypatch
):
    """A Poisson and an NB2 pair on their default whole-number grids, and Poisson rates under
    exposure on the thresholds 0 to 24 (each row's counts ``floor(z e)``), decomposed with
    their luck lines: every curve, total and band reads the same as with each threshold read
    alone, within ``2^12 u`` of each curve's scale (the walk's ``(5D + 3) u`` and the
    incomplete gamma's or beta's own few hundred ``u``, twice for a square), times the grid's
    width for an integral, and the band's critical value within 1e-9 of its own. Mutation
    check: an NB2 ratio without its size moves the NB2 pair's curves by far more."""
    from superglm.evaluation import _law

    X, pairs = count_pairs

    def charts(full, flat, y, weight):
        thresholds = None if weight is None else np.arange(0.0, 25.0)
        return sg.crps_by_threshold(
            full, X, y, b=flat, sample_weight=weight, thresholds=thresholds, decompose=True
        )

    walked = [charts(*pair) for pair in pairs]
    monkeypatch.setattr(
        _law, "_read_grid", lambda cdf, z, rows: np.column_stack([cdf(v, rows) for v in z])
    )
    for chart, pair in zip(walked, pairs, strict=True):
        alone = charts(*pair)
        assert chart.lattice == (pair[3] is None)
        np.testing.assert_array_equal(chart.z, alone.z)
        tolerance = 2**12 * U
        for name in (
            "brier_a", "brier_b", "difference", "difference_se", "unc",
            "mcb_a", "dsc_a", "luck_a", "mcb_b", "dsc_b", "luck_b",
        ):  # fmt: skip
            np.testing.assert_allclose(
                getattr(chart, name), getattr(alone, name), rtol=0, atol=tolerance, err_msg=name
            )
        # The band's critical value reads the covariance through its factorisation, whose
        # conditioning across neighbouring thresholds lifts their rounding to about 1e-11.
        assert chart.sup_t == pytest.approx(alone.sup_t, rel=1e-9, abs=0)
        for model, key in _numeric_totals(chart):
            assert chart.totals[model][key] == pytest.approx(
                alone.totals[model][key], rel=0, abs=tolerance * chart.z[-1]
            ), (model, key)


def _numeric_totals(chart):
    """Each model's numeric totals."""
    return [
        (model, key)
        for model, entries in chart.totals.items()
        for key, value in entries.items()
        if isinstance(value, float) and key != "mcb_p"
    ]


def test_a_count_walk_keeps_a_tail_below_the_normal_range_and_an_nb2_at_its_poisson_limit():
    """Two laws at the walk's edges. Shares of 500 trials at chance 0.9 on the counts 0 to
    119: ``P(C = 0) = 0.1^500`` is below the float range, while ``F(119)``, about 1e-269, is
    not, and the walk from the mode keeps every ``F`` within ``(5R + 3) u`` of each threshold
    read alone, plus the mode's log mass and the incomplete beta's own errors, relative to
    it. An NB2 of mean 100 at size 1e300 (its Poisson limit) on the counts 90 to 111, where
    SciPy's incomplete beta for the survival is NaN (asserted): its ratios are the
    Poisson's, and the walk, which reads no special function, gives the Poisson's
    distribution function within the same bound. Mutation checks: a walk started at count 0
    rather than at the mode misses the first law; an NB2 ratio without its size misses the
    second."""
    from superglm.evaluation._law import _binomial_law, _negative_binomial_cdf

    one = np.arange(1)
    shares = _binomial_law(np.array([0.9]), np.array([0.1]), np.zeros(1), np.array([500.0]))[0]
    z = np.arange(0.0, 120.0) / 500.0
    walked = shares.grid(z, one)
    alone = np.column_stack([shares(level, one) for level in z])
    assert 0.1**500 == 0.0 and 1e-280 < alone[0, -1] < 1e-260
    # The walk's (5R + 3) u over its 501 counts; the log mass at the mode, whose terms reach
    # the trials; and SciPy's few hundred u. Below the normal range SciPy's error is absolute.
    rtol = (5 * 500 + 3 + 2 * 500 + 2**9) * U
    np.testing.assert_allclose(walked, alone, rtol=rtol, atol=2.0**-1022)
    size, mean = 1e300, 100.0
    assert np.isnan(special.betainc(102.0, size, mean / (size + mean)))
    near = _negative_binomial_cdf(np.array([mean]), np.array([size]), np.ones(1))
    z = np.arange(90.0, 112.0)
    rtol = (5 * 200 + 3 + 2 * 100 + 2**9) * U
    np.testing.assert_allclose(near.grid(z, one)[0], stats.poisson.cdf(z, mean), rtol=rtol, atol=0)


def test_count_thresholds_read_no_special_function_on_a_walked_row(count_pairs, monkeypatch):
    """A Poisson and an NB2 law on the 40 whole numbers 0 to 39: one threshold at a time
    reads an incomplete gamma or beta 40 times per row; the walk reads none, only the log
    mass at the mode. Mutation check: reading each threshold alone exceeds the budget."""
    from superglm.evaluation import _law

    X, pairs = count_pairs
    z = np.arange(0.0, 40.0)
    for full, _, y, weight in pairs[:2]:
        law = row_law(full, X, y, sample_weight=weight)
        rows = np.arange(len(y))
        counted = _CountedCdf(budget=0)
        monkeypatch.setattr(_law, "special", counted)
        walked = law.cdf_grid(z, rows)
        monkeypatch.undo()
        alone = np.column_stack([law.cdf(level, rows) for level in z])
        np.testing.assert_allclose(walked, alone, rtol=0, atol=2**11 * U)


def test_an_amount_grid_is_read_in_blocks_of_rows_with_each_thresholds_numbers(
    spread_models, monkeypatch
):
    """A log-normal SuperLSS and a gamma SuperGLM on 200 amounts: the grid read as one family
    call per block of rows by thresholds gives each cell the expression one threshold at a
    time gives, so the two agree to the last ``u`` of a probability (an elementwise function
    may round differently by an array's layout), and the family is called a few times rather
    than once per threshold. Mutation check: repeating the thresholds where the rows should
    repeat gives other rows' numbers."""
    from superglm.evaluation._law import _GRID_CELLS

    right, _, X, y = spread_models
    gamma = sg.SuperGLM(family="gamma", features={"x": sg.Spline(n_knots=5)}).fit(X, y)
    z = np.concatenate(([0.0], np.geomspace(1.0, 1e6, 199)))
    rows = np.arange(len(y))
    for model, family in ((right, type(right.family)), (gamma, sg.GammaLS)):
        law = row_law(model, X, y)
        calls = []
        original = family.cdf
        monkeypatch.setattr(family, "cdf", lambda self, *a: calls.append(1) or original(self, *a))
        walked = law.cdf_grid(z, rows)
        monkeypatch.undo()
        alone = np.column_stack([law.cdf(level, rows) for level in z])
        np.testing.assert_allclose(walked, alone, rtol=0, atol=4 * U)
        assert len(calls) <= 1 + len(rows) * len(z) // _GRID_CELLS


# --------------------------------------------------------------------------- #
# A count walk's window: the law's own
# --------------------------------------------------------------------------- #


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(("link", "offset"), [("logit", 750.0), ("cloglog", 7.0)])
def test_a_saturated_binomial_reads_its_brier_scores_at_each_threshold(link, offset):
    """Pins master's reading of a binomial whose complement is exactly 0, which the count walk
    must keep: one-trial shares under a logit offset of 750 or a cloglog offset of 7 have all
    their mass on 1, so each Brier score is SciPy's and the CRPS is the share of zeros, 1/2.
    The walk's ratios divide by the complement, so such a law is read one threshold at a time.
    Mutation check: walking it divides by zero."""
    X = pd.DataFrame(index=range(10))
    y = np.repeat([0.0, 1.0], 5)
    model = sg.SuperGLM(family="binomial", link=link, features={}).fit(X, y)
    offsets = np.full(10, offset)
    p, q = model._predict_with_complement(X, offsets)
    assert np.all(q == 0.0)
    chart = sg.crps_by_threshold(model, X, y, offset=offsets)
    events = y[:, None] <= chart.z[None, :]
    expected = np.mean((stats.binom.cdf(chart.z, 1, p[:, None]) - events) ** 2, axis=0)
    np.testing.assert_allclose(chart.brier_a, expected, rtol=0, atol=4 * U)
    assert chart.totals["a"]["crps"] == pytest.approx(0.5, rel=4 * U, abs=0)


@pytest.mark.pins_behaviour
def test_two_rows_of_one_count_law_under_different_weights_are_one_forecast(monkeypatch):
    """Pins master's split of a tie, which the count walk must keep. Two Poisson rows under
    prior weights 0.25 and 1 with means 5.25 and 1.3125 per unit share one count law, Poisson
    of mean 1.3125 (the means are set exactly, so on every platform), and at threshold 0 are
    one forecast ``F``: the PAV fit pools them, and the split there is that block's, MCB
    ``(F - 1/2)^2`` and DSC 0, on the grid 0, 1, on the grid 0, 1, 3, and on the latter read
    in blocks of two thresholds. Mutation check: a walk anchored at each row's mode held
    inside its grid counts, as before, reads the two an ulp apart, and the PAV fit splits
    them."""
    X = pd.DataFrame(index=range(2))
    model = sg.SuperGLM(family="poisson", features={}).fit(X, [0.0, 2.0])
    monkeypatch.setattr(model, "predict", lambda X, offset=None: np.array([5.25, 1.3125]))
    w, y = np.array([0.25, 1.0]), np.array([4.0, 0.0])
    tied = stats.poisson.cdf(0.0, 1.3125)

    def split(thresholds: list[float]) -> tuple[float, float]:
        chart = sg.crps_by_threshold(
            model, X, y, sample_weight=w, thresholds=thresholds, decompose=True, n_redraws=0
        )
        return float(chart.mcb_a[0]), float(chart.dsc_a[0])

    readings = [split([0.0, 1.0]), split([0.0, 1.0, 3.0])]
    monkeypatch.setattr(_moments, "_BLOCK_CELLS", 4)
    readings.append(split([0.0, 1.0, 3.0]))
    for mcb, dsc in readings:
        assert mcb == pytest.approx((tied - 0.5) ** 2, rel=0, abs=8 * U)
        assert dsc == 0.0


def test_a_count_law_reads_one_f_at_each_count_whatever_its_weight_grid_or_block():
    """Rows that share a count law bit for bit, under prior weights from 0.25 to 4 (Poisson
    means 0.04 to 900, NB2 sizes 0.3 to 250) or at one count of trials (binomials of 1 to 400
    trials, whose law is its weight), read over grids of different extents and spacings, all
    rows at once and one row at a time: every reading of one law at one count is the same
    float, since the walk's window, anchor and tail ends are the law's own. Mutation check: a
    walk anchored at each row's mode held inside its grid counts, as before, reads one law's
    ``F`` differently on different grids."""
    from itertools import product

    from superglm._count_lattice import recorded_count
    from superglm.evaluation._law import (
        _binomial_law,
        _negative_binomial_cdf,
        _poisson_law,
        _read_grid,
    )

    weights = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    rate = np.repeat([0.04, 1.3125, 7.5, 900.0], len(weights))
    mean, size = np.repeat([0.3, 2.5, 40.0], len(weights)), np.repeat([0.3, 2.0, 250.0], 5)
    trials, chance = np.repeat([1.0, 12.0, 400.0], 3), np.repeat([0.3, 0.6, 0.97], 3)
    laws = [
        (_poisson_law(rate, rate, np.tile(weights, 4))[0], np.tile(weights, 4), len(weights)),
        (_negative_binomial_cdf(mean, size, np.tile(weights, 3)), np.tile(weights, 3), 5),
        (_binomial_law(chance, 1.0 - chance, trials, trials)[0], trials, 3),
    ]
    grids = (
        np.arange(0.0, 4.0),
        np.arange(0.0, 60.0),
        np.arange(25.0, 45.0),
        np.array([0.0, 1.0, 3.0, 7.5, 40.0, 1e3]),
    )
    parts = []
    for (family, (cdf, w, repeats)), z, alone in product(enumerate(laws), grids, (False, True)):
        rows = np.arange(len(w))
        if alone:
            block = np.vstack([_read_grid(cdf, z, rows[i : i + 1]) for i in rows])
        else:
            block = _read_grid(cdf, z, rows)
        counts = recorded_count(z[None, :], w[:, None])
        law = np.broadcast_to((100 * family + rows // repeats)[:, None], block.shape)
        parts.append(
            pd.DataFrame(
                {
                    "law": law.ravel(),
                    "count": counts.ravel(),
                    "weight": np.broadcast_to(w[:, None], block.shape).ravel(),
                    "bits": block.ravel().view(np.int64),
                }
            )
        )
    readings = pd.concat(parts).groupby(["law", "count"])
    assert readings["bits"].nunique().max() == 1
    # The laws are shared across weights at many counts, so the test reads across weights.
    assert (readings["weight"].nunique() > 1).sum() >= 100


@pytest.mark.parametrize(
    ("thresholds", "per_block"),
    [(np.arange(0.0, 4.0), None), (np.array([0.0, 1.0, 3.0, 7.5]), 2)],
)
def test_a_tie_heavy_split_reads_as_each_threshold_read_alone(monkeypatch, thresholds, per_block):
    """Four hundred Poisson rows of three count laws (means 0.4, 1.3125 and 3), each law shared
    by rows under prior weights from 0.25 to 2 with the mean per unit set to match, so the
    forecasts at a threshold tie in runs, one per law and count. Decomposed with their luck
    lines on the whole numbers 0 to 3, and on 0, 1, 3, 7.5 read in blocks of two thresholds,
    the walk's Brier
    curve, MCB, DSC, UNC and luck line are those of each threshold read alone within ``2^12
    u``: the PAV fit sees the same forecasts either way. Mutation check: a walk anchored at
    each row's mode held inside its grid counts, as before, splits the ties, and the split
    moves by far more."""
    from superglm.evaluation import _law

    rng = np.random.default_rng(83)
    n = 400
    X = pd.DataFrame(index=range(n))
    model = sg.SuperGLM(family="poisson", features={}).fit(X, rng.poisson(1.0, n) * 1.0)
    count_mean = rng.choice([0.4, 1.3125, 3.0], n)
    w = rng.choice([0.25, 0.5, 1.0, 2.0], n)
    y = rng.poisson(count_mean) / w
    monkeypatch.setattr(model, "predict", lambda X, offset=None: count_mean / w)
    if per_block is not None:
        monkeypatch.setattr(_moments, "_BLOCK_CELLS", per_block * n)

    def chart():
        found = sg.crps_by_threshold(
            model, X, y, sample_weight=w, thresholds=thresholds, decompose=True, n_redraws=19
        )
        return {
            name: getattr(found, name) for name in ("brier_a", "mcb_a", "dsc_a", "unc", "luck_a")
        }

    walked = chart()
    monkeypatch.setattr(
        _law, "_read_grid", lambda cdf, z, rows: np.column_stack([cdf(v, rows) for v in z])
    )
    alone = chart()
    for name, values in walked.items():
        np.testing.assert_allclose(values, alone[name], rtol=0, atol=2**12 * U, err_msg=name)


@pytest.mark.pins_behaviour
def test_weighted_thresholds_whose_counts_overflow_read_one():
    """Pins master's reading of thresholds whose weighted counts pass the float range, which
    the count walk must keep. Poisson rates under prior weights of 1e308 (a count mean near
    7e305) and 1e300 (a count mean near 2.7) put the thresholds 2 and 3 at infinite counts on
    the first row and at counts near 1e300 on the second: every ``F`` is 1 and each Brier score
    0, as SciPy reads those counts. The walk's window is the law's own and is never sized by a
    grid's counts. Mutation check: a window sized by the rows' grid counts raises."""
    X = pd.DataFrame(index=range(2))
    model = sg.SuperGLM(family="poisson", features={}).fit(X, [0.0, 2.0])
    w = np.array([1e308, 1e300])
    offset = np.array([-5.0, np.log(1e-300)])
    z = np.array([2.0, 3.0])
    with np.errstate(over="ignore"):
        counts = np.floor(z[None, :] * w[:, None])
    assert np.isinf(counts[0]).all() and np.isfinite(counts[1]).all()
    expected = (stats.poisson.cdf(counts, (w * model.predict(X, offset))[:, None]) - 1.0) ** 2
    np.testing.assert_array_equal(expected, 0.0)
    chart = sg.crps_by_threshold(
        model, X, np.zeros(2), sample_weight=w, offset=offset, thresholds=z
    )
    np.testing.assert_array_equal(chart.brier_a, 0.0)


@pytest.mark.pins_behaviour
def test_counts_at_the_binary64_integer_boundary_read_each_laws_own_f():
    """Pins master's reading at counts near ``2^53``, which the count walk must keep. A
    Poisson of mean ``2^53 - 1e8`` on the thresholds ``2^53 - 1`` and ``2^53``, where a count's
    successor rounds to itself: its Brier score at the first is the incomplete gamma's at the
    exact shape ``2^53``. Beside it a Poisson of mean 7.5 reads 1 at both. No walk steps a
    count past its law's window, a few thousand counts from 0, so the first law is read one
    threshold at a time and the second's ``F`` is 1 past its window. Mutation check: a window
    from the grid's first count, as before, counts the mass at ``2^53`` twice."""
    X = pd.DataFrame(index=range(2))
    model = sg.SuperGLM(family="poisson", features={}).fit(X, [0.0, 2.0])
    offset = np.log([2.0**53 - 1e8, 7.5])
    rate = model.predict(X, offset)
    chart = sg.crps_by_threshold(
        model, X, np.zeros(2), offset=offset, thresholds=[2.0**53 - 1.0, 2.0**53]
    )
    expected = ((special.gammaincc(2.0**53, rate[0]) - 1.0) ** 2 + 0.0) / 2.0
    assert chart.brier_a[0] == pytest.approx(expected, rel=16 * U, abs=0)
