"""CRPS by threshold, its CORP split and luck line, and a SuperGLM's law for proper scores.

Acceptance rows 18 to 20 of the model-checking scope. References: Brier scores and CRPS summed
by hand over counts, SciPy's distributions and isotonic regression, the Tweedie compound
Poisson-gamma series written out here, ``vuong_test``'s per-row log-likelihood, and the
numbers lesson 13b printed.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats
from scipy.optimize import isotonic_regression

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
    point in it. On random tie cases every row's recalibration and every redraw's MCB are
    SciPy's isotonic CORP fit over the distinct forecasts. Mutation check: a pass that
    pools a run on its first row's outcome, gives each row its own point, or merges the
    last run unconditionally fails it."""
    from superglm.evaluation._threshold_kernels import native, observed_fit, redrawn_mcbs

    rng = np.random.default_rng(11)
    for _ in range(300):
        n = int(rng.integers(1, 12))
        forecast = rng.integers(0, int(rng.integers(1, 5)), n) / 4.0
        mass = rng.choice([1.0, 2.0, 3.0], n)
        order = native(np.argsort(forecast), np.intp)
        sorted_forecast, sorted_mass = native(forecast[order]), native(mass[order])
        hits = rng.integers(0, mass.astype(np.int64) + 1)
        _, _, recalibrated = observed_fit(order, sorted_forecast, sorted_mass, native(hits))
        np.testing.assert_allclose(
            recalibrated, _tied_corp(forecast, mass, hits)[0], rtol=0, atol=64 * U
        )
        for unit in (True, False):
            weights = np.ones(n) if unit else mass
            draws = rng.integers(0, weights.astype(np.int64) + 1, (3, n))
            outcomes = native(draws, np.bool_) if unit else native(draws, np.int64)
            squares = float(np.dot(weights, forecast * forecast))
            mcb = redrawn_mcbs(
                order, sorted_forecast, native(weights[order]), outcomes, squares, weights.sum()
            )
            expected = [_tied_corp(forecast, weights, draw)[1] for draw in draws]
            np.testing.assert_allclose(mcb, expected, rtol=0, atol=64 * U)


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
def test_lesson_13bs_split_of_the_two_log_normal_severities():
    """Row 19: lesson 13b's totals on the gallery book. The lesson integrated a trapezoid on
    900 thresholds (A: MCB 8.566, DSC 16.367; B: MCB 12.080, DSC 16.660; UNC 1,760.973);
    the cell rule on the same count of thresholds agrees within 0.02 (it reads 8.574 and
    12.079 at 1,800). The lesson's luck ticks (pointwise 95%, 100 redraws) were 7.835 for A and
    4.549 for B: the one spread's MCB is more than twice its luck, the moving spread's within
    a tenth of its own."""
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
    assert a["crps"] == pytest.approx(1753.0004, abs=1e-3)
    assert b["crps"] == pytest.approx(1756.2199, abs=1e-3)
    for entry, mcb, dsc in ((a, 8.566, 16.367), (b, 12.080, 16.660)):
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
    kernel = kernels.redrawn_mcbs

    def spy(*args):
        threads.add(threading.get_ident())
        return kernel(*args)

    monkeypatch.setattr(kernels, "redrawn_mcbs", spy)
    charts = []
    for workers in (1, 4):
        with parallel_config(n_jobs=workers):
            chart = sg.crps_by_threshold(right, X, y, b=flat, decompose=True, n_redraws=19)
        charts.append(json.dumps(chart.to_json()))
    assert len(threads) > 1
    assert charts[0] == charts[1]
