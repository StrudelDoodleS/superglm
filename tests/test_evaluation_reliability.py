"""Mean reliability for any model: the staircase, its band and the score's three parts.

Each test checks what a user reads against an independent reference: a hand computation,
SciPy's isotonic regression, or a simulation from a known law.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import isotonic_regression

import superglm as sg
from superglm import (
    Categorical,
    GammaLS,
    GaussianLS,
    GeneralizedParetoLSS,
    LogNormalLS,
    NegativeBinomialLS,
    Splice,
    SuperGLM,
    SuperLSS,
    TwoPieceNormalLSS,
    cat,
)
from superglm.distributional.checks.calibration import reliability_curve
from superglm.evaluation import Forecast
from superglm.evaluation.reliability import directional_envelope
from tests._one_system import one_system

U = 2.0**-53

# Excluded from the zero-argument scalar-family loop: two vector-response families (no scalar mean check) and a link.
_TAKE_ARGUMENTS = ("DirichletLSS", "LowerBoundedLogLink", "MultinomialLSS")


def _poisson_deviance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The Poisson unit deviance written out, ``2 [y log(y / x) - (y - x)]``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0.0, y * np.log(y / x), 0.0)
    return 2.0 * (term - (y - x))


# --------------------------------------------------------------------------- #
# Row 1: a six-row staircase by hand, and SciPy's isotonic regression
# --------------------------------------------------------------------------- #


def test_six_rows_give_the_staircase_and_split_worked_by_hand() -> None:
    """Exposure-weighted PAV with ties pooled, worked by hand.

    Groups by forecast: 0.1 (exposure 3, rate 1/3), 0.2 (1, 1), 0.3 (1, 0), 0.4 (2, 0.75),
    0.5 (1, 2). The 0.2 and 0.3 groups violate the order and pool to 0.5 at weight 2.
    """
    x = np.array([0.1, 0.1, 0.2, 0.3, 0.4, 0.5])
    e = np.array([1.0, 2.0, 1.0, 1.0, 2.0, 1.0])
    rate = np.array([0.0, 0.5, 1.0, 0.0, 0.75, 2.0])
    chart = sg.mean_reliability(x, None, rate, sample_weight=e, score="poisson")

    assert chart.recalibrated.tolist() == pytest.approx([1 / 3, 0.5, 0.75, 2.0], rel=4 * U, abs=0)
    assert chart.x_lo.tolist() == [0.1, 0.2, 0.4, 0.5]
    assert chart.x_hi.tolist() == [0.1, 0.3, 0.4, 0.5]
    assert chart.weight.tolist() == [3.0, 2.0, 2.0, 1.0]
    assert chart.rows.tolist() == [2.0, 2.0, 1.0, 1.0]
    assert chart.unit == "per unit of sample weight"

    recalibrated = np.array([1 / 3, 1 / 3, 0.5, 0.5, 0.75, 2.0])
    climate = np.dot(e, rate) / e.sum()
    score = np.dot(e, _poisson_deviance(x, rate)) / e.sum()
    score_rc = np.dot(e, _poisson_deviance(recalibrated, rate)) / e.sum()
    score_mg = np.dot(e, _poisson_deviance(np.full(6, climate), rate)) / e.sum()
    assert chart.mean_score == pytest.approx(score, rel=1e-13, abs=0)
    assert chart.mcb == pytest.approx(score - score_rc, rel=1e-12, abs=0)
    assert chart.dsc == pytest.approx(score_mg - score_rc, rel=1e-12, abs=0)
    assert chart.unc == pytest.approx(score_mg, rel=1e-13, abs=0)
    assert abs(chart.mean_score - (chart.mcb - chart.dsc + chart.unc)) <= 1e-12
    assert chart.r_star == pytest.approx((chart.dsc - chart.mcb) / chart.unc, rel=4 * U, abs=0)


def test_the_staircase_is_scipys_isotonic_regression_at_book_size() -> None:
    rng = np.random.default_rng(5)
    n = 5000
    x = rng.gamma(2.0, 0.05, n)
    e = rng.uniform(0.1, 1.0, n)
    y = rng.poisson(x * e) / e
    chart = sg.mean_reliability(x, None, y, sample_weight=e, score="poisson")
    order = np.argsort(x)
    reference = isotonic_regression(y[order], weights=e[order]).x
    starts = np.searchsorted(x[order], chart.x_lo)
    assert np.array_equal(reference[starts], chart.recalibrated)
    assert abs(chart.mean_score - (chart.mcb - chart.dsc + chart.unc)) <= 1e-12


# --------------------------------------------------------------------------- #
# Row 2: counts with an offset and exposure= equal the rate model; exposure weighting
# --------------------------------------------------------------------------- #


def _cells(n: int, seed: int):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"g": rng.choice(list("abcd"), n), "h": rng.choice(list("xy"), n)})
    e = rng.uniform(0.1, 1.0, n)
    rate = 0.1 * np.where(X["g"] == "a", 2.0, 1.0) * np.where(X["h"] == "x", 1.5, 1.0)
    return X, e, rng.poisson(rate * e).astype(float)


def test_counts_with_an_offset_and_exposure_equal_the_rate_model() -> None:
    X, e, counts = _cells(3000, 11)

    def model() -> SuperGLM:
        return SuperGLM(
            family="poisson", features={"g": Categorical(), "h": Categorical()}, tol=1e-12
        )

    rates = model().fit(X, counts / e, sample_weight=e)
    totals = model().fit(X, counts, offset=np.log(e))
    by_rate = sg.mean_reliability(rates, X, counts / e, sample_weight=e, seed=3)
    by_count = sg.mean_reliability(totals, X, counts, exposure=e, offset=np.log(e), seed=3)

    assert by_count.n_steps == by_rate.n_steps
    for name in ("x_lo", "x_hi", "recalibrated", "weight", "actual", "expected"):
        np.testing.assert_allclose(getattr(by_count, name), getattr(by_rate, name), rtol=1e-12)
    for name in ("mean_score", "mcb", "dsc", "unc"):
        assert getattr(by_count, name) == pytest.approx(getattr(by_rate, name), rel=1e-12, abs=0)
    assert by_count.unit == "per unit of exposure"


def test_a_forecast_calibrated_under_exposure_sits_on_the_diagonal() -> None:
    """Wuthrich (2026) eq. 3.7: where short exposures carry higher rates, the policy-weighted
    mean differs from the exposure-weighted one. Each cohort's rates are chosen so that its
    exposure-weighted mean is its forecast exactly (0.2 a + 1.0 b = 1.2 x with a = 3x)."""
    forecast = np.repeat([0.1, 0.2, 0.4], 2)
    exposure = np.tile([0.2, 1.0], 3)
    rate = np.where(exposure == 0.2, 3.0 * forecast, 0.6 * forecast)
    chart = sg.mean_reliability(forecast, None, rate, sample_weight=exposure, score="poisson")
    np.testing.assert_allclose(chart.recalibrated, [0.1, 0.2, 0.4], rtol=8 * U)
    assert chart.mcb == pytest.approx(0.0, abs=1e-15)


# --------------------------------------------------------------------------- #
# Row 3: a step with no events
# --------------------------------------------------------------------------- #


def test_no_band_passes_the_largest_outcome_and_every_flag_stays() -> None:
    """The envelope's scaled edge passed 1 at the top step of a chance, which no average can."""
    rng = np.random.default_rng(3)
    q = np.sort(rng.uniform(0.5, 0.98, 60))
    upper = {}
    for name, y, outside in (
        ("drawn", rng.binomial(1, q), 0),
        ("none", np.zeros(60), 1),
        ("all", np.ones(60), 1),
    ):
        chart = sg.mean_reliability(
            q, None, y.astype(float), sampler=lambda r: r.binomial(1, q).astype(float)
        )
        assert np.max(chart.upper) <= 1.0 and np.min(chart.lower) >= 0.0
        assert chart.outside == outside
        upper[name] = np.max(chart.upper)
    assert upper["drawn"] == 1.0


@pytest.mark.pins_behaviour
def test_a_band_above_1_stays_where_the_outcome_is_not_a_chance() -> None:
    """Pins the upper limits of an amount whose observed values all lie below 1 while its law
    reaches past it, and of a few counts of 0 and 1: neither is cut at 1."""
    x = np.array([0.6, 0.7, 0.8, 0.9])
    amount = sg.mean_reliability(
        x, None, np.array([0.57, 0.68, 0.77, 0.93]), sampler=lambda r: r.normal(x, 0.15)
    )
    assert np.max(amount.upper) > 1.1
    sparse = np.repeat([0.5, 0.9], 3)
    few = sg.mean_reliability(
        sparse, None, np.array([0.0, 1, 0, 1, 1, 1]), sampler=lambda r: r.poisson(sparse) * 1.0
    )
    assert np.max(few.upper) > 1.5


def test_a_step_with_no_events_is_marked_zero_with_its_weight_and_expectation() -> None:
    rng = np.random.default_rng(8)
    x = np.concatenate((np.full(400, 0.002), rng.uniform(0.05, 0.4, 3000)))
    e = rng.uniform(0.2, 1.0, len(x))
    counts = rng.poisson(x * e).astype(float)
    counts[:400] = 0.0
    chart = sg.mean_reliability(
        x,
        None,
        counts / e,
        sample_weight=e,
        score="poisson",
        sampler=lambda r: r.poisson(x * e) / e,
        n_redraws=99,
    )
    assert chart.zero[0] and chart.recalibrated[0] == 0.0
    first = x <= chart.x_hi[0]
    assert np.all(counts[first] == 0.0) and first[:400].all()
    assert chart.actual[0] == 0.0
    assert chart.expected[0] == pytest.approx(np.dot(e[first], x[first]), rel=64 * U, abs=0)
    assert chart.weight[0] == pytest.approx(e[first].sum(), rel=64 * U, abs=0)
    assert not np.any(chart.zero[1:])
    assert chart.lower[0] == 0.0 and not chart.flagged[0]
    assert chart.to_json()["blocks"]["zero"][0] is True


# --------------------------------------------------------------------------- #
# Row 4: the whole-graph band holds its level on known-truth books
# --------------------------------------------------------------------------- #


@pytest.mark.slow
@one_system
def test_the_band_flags_about_one_calibrated_book_in_twenty() -> None:
    """On 400 books from a known Poisson rate model with 99 redraws, the whole-graph
    consistency band flags 2% to 9% and the Monte Carlo MCB p-value is uniform."""
    rng = np.random.default_rng(20261202)
    flagged, p_values = 0, []
    for book in range(400):
        n = 1500
        mean = rng.gamma(2.0, 0.08, n)
        exposure = rng.uniform(0.2, 1.0, n)
        rate = rng.poisson(mean * exposure) / exposure
        chart = sg.mean_reliability(
            mean,
            None,
            rate,
            sample_weight=exposure,
            score="poisson",
            sampler=lambda r, m=mean, e=exposure: r.poisson(m * e) / e,
            n_redraws=99,
            seed=book,
        )
        flagged += chart.outside > 0
        p_values.append(chart.mcb_p)
    assert 0.02 <= flagged / 400 <= 0.09
    assert stats.kstest(p_values, "uniform").pvalue > 0.01


# --------------------------------------------------------------------------- #
# Row 5: the staircase is the same under every score
# --------------------------------------------------------------------------- #


def test_every_score_gives_the_same_staircase_and_nonnegative_parts() -> None:
    rng = np.random.default_rng(9)
    n = 4000
    mean = np.exp(rng.normal(7.0, 0.4, n))
    forecast = mean * np.exp(rng.normal(0.0, 0.15, n))
    amount = rng.gamma(2.0, mean / 2.0)
    charts = [
        sg.mean_reliability(forecast, None, amount, score=score)
        for score in ("poisson", "gamma", 1.5, "squared_error")
    ]
    for chart in charts[1:]:
        assert np.array_equal(chart.recalibrated, charts[0].recalibrated)
        assert np.array_equal(chart.x_lo, charts[0].x_lo)
    for chart in charts:
        assert chart.mcb >= 0.0 and chart.dsc >= 0.0
        scale = 16 * U * chart.unc
        assert abs(chart.mean_score - (chart.mcb - chart.dsc + chart.unc)) <= max(1e-12, scale)
    assert [chart.score for chart in charts] == [
        "poisson",
        "gamma",
        "tweedie(1.5)",
        "squared_error",
    ]


def test_a_score_undefined_on_the_rows_is_refused_with_its_reason() -> None:
    with pytest.raises(ValueError, match="gamma score needs positive outcomes"):
        sg.mean_reliability([0.1, 0.2], None, [0.0, 1.0], score="gamma")
    with pytest.raises(ValueError, match="unknown score"):
        sg.mean_reliability([0.1, 0.2], None, [0.0, 1.0], score="absolute")


# --------------------------------------------------------------------------- #
# Row 6: SuperLSS, Splice, arrays with a sampler, censored rows, no finite mean
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def gamma_lss():
    rng = np.random.default_rng(12)
    n = 1500
    X = pd.DataFrame({"g": rng.choice(list("abc"), n)})
    mean = np.exp(1.0 + np.where(X["g"] == "a", 0.4, 0.0))
    y = rng.gamma(3.0, mean / 3.0)
    family = GammaLS()
    model = SuperLSS(family, family.mean(cat("g")), family.scale()).fit(X, y)
    return model, X, y


def test_the_arrays_route_equals_the_model_route(gamma_lss) -> None:
    """Stored predictions, an exposure and a sampler of the input rows give the model's
    chart, band included, when the sampler draws what the model's law draws."""
    model, X, y = gamma_lss
    exposure = np.random.default_rng(13).uniform(0.5, 2.0, len(y))
    by_model = sg.mean_reliability(model, X, y, exposure=exposure, seed=4, n_redraws=99)
    law = Forecast.from_model(model, X, y)
    by_arrays = sg.mean_reliability(
        model.predict(X),
        None,
        y,
        exposure=exposure,
        sampler=law.sampler,
        score="gamma",
        seed=4,
        n_redraws=99,
    )
    assert by_model.band_source == "model_law" and by_arrays.band_source == "supplied"
    left, right = by_model.to_json(), by_arrays.to_json()
    left.pop("band_source"), right.pop("band_source")
    assert left == right
    assert by_model.score == "gamma" and by_model.unit == "per unit of exposure"


def test_a_gamma_lss_redraws_from_its_prior_weighted_law() -> None:
    """Each redraw of a GammaLS row is ``Gamma(w / cv^2, mean cv^2 / w)``: its PIT under
    SciPy's gamma at the fitted parameters is uniform (KS)."""
    rng = np.random.default_rng(14)
    n = 3000
    X = pd.DataFrame({"g": rng.choice(list("abc"), n)})
    w = rng.uniform(0.2, 3.0, n)
    mean = np.exp(1.0 + np.where(X["g"] == "a", 0.4, 0.0))
    y = rng.gamma(4.0 * w, mean / (4.0 * w))
    family = GammaLS()
    model = SuperLSS(family, family.mean(cat("g")), family.scale()).fit(X, y, sample_weight=w)
    theta = model.predict_parameters(X).to_numpy()
    shape = w / theta[:, 1] ** 2
    draws = Forecast.from_model(model, X, y, sample_weight=w).sampler(np.random.default_rng(15))
    pit = stats.gamma.cdf(draws, shape, scale=theta[:, 0] / shape)
    assert stats.kstest(pit, "uniform").pvalue > 1e-3


def test_a_splice_reads_its_mean_and_a_tail_without_one_is_a_sentence(monkeypatch) -> None:
    rng = np.random.default_rng(570)
    n = 3000
    X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, n)})
    u = 100.0
    large = rng.random(n) < 0.25
    y = stats.gamma.ppf(rng.random(n) * stats.gamma.cdf(u, 3, scale=20), 3, scale=20)
    y[large] = u + stats.genpareto.rvs(0.25, scale=35, size=large.sum(), random_state=rng)
    body, tail = GammaLS(), GeneralizedParetoLSS()
    splice = Splice.from_models(
        body=SuperLSS(body, body.mean(), body.scale(), weight_semantics="frequency"),
        tail=SuperLSS(tail, tail.scale(), tail.shape(), weight_semantics="frequency"),
        exceedance=SuperGLM(family="binomial", features={}, weight_semantics="frequency"),
        threshold=u,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splice.fit(X, y)
    chart = sg.mean_reliability(splice, X, y, n_redraws=19)
    assert chart.score == "gamma" and chart.band_source == "model_law"
    np.testing.assert_allclose(chart.x_lo, splice.predict(X)[:1], rtol=0)
    assert Forecast.from_model(splice, X, y).kind == "spliced"

    law = splice._law

    def shape_one(*args, **kwargs):
        family, other, body_theta, tail_theta, q, cut, valid = law(*args, **kwargs)
        tail_theta = tail_theta.copy()
        tail_theta[5:, 1] = 1.0
        return family, other, body_theta, tail_theta, q, cut, valid

    monkeypatch.setattr(splice, "_law", shape_one)
    with pytest.raises(ValueError, match=r"tail shape of 1 or more \(first: row 5\)"):
        sg.mean_reliability(splice, X, y)


def test_censored_rows_and_infinite_means_are_refused_in_words(gamma_lss) -> None:
    model, X, y = gamma_lss
    flags = np.zeros(len(y), dtype=bool)
    flags[7] = True
    with pytest.raises(ValueError, match=r"1 rows are censored \(first: row 7\)"):
        sg.mean_reliability(model, X, y, censored=flags)
    with pytest.raises(ValueError, match=r"no finite predicted mean \(first: row 1\)"):
        sg.mean_reliability([1.0, np.inf, 2.0], None, [1.0, 2.0, 3.0])


def test_arrays_without_a_law_draw_the_staircase_and_say_why_there_is_no_band() -> None:
    chart = sg.mean_reliability([0.1, 0.2, 0.3], None, [0.0, 0.5, 0.2])
    assert chart.lower is None and chart.outside is None and chart.band_source == "none"
    assert "pass sampler= or replicates=" in chart.notes[0]
    assert chart.to_json()["blocks"]["lower"] is None


def test_supplied_replicates_make_the_band_and_are_named() -> None:
    rng = np.random.default_rng(6)
    x = rng.gamma(2.0, 0.1, 800)
    y = rng.poisson(x).astype(float)
    replicates = rng.poisson(x, size=(99, 800)).astype(float)
    chart = sg.mean_reliability(
        x, None, y, score="poisson", replicates=replicates, band_source="holdout_predictive"
    )
    assert chart.band_source == "holdout_predictive" and chart.n_redraws == 99
    assert chart.lower is not None and np.all(chart.lower <= chart.upper)


def test_with_sampler_names_its_band_source(gamma_lss) -> None:
    """A sampler put in a forecast's place draws its band and names what it draws from, so a
    holdout predictive band says so; the model's own law and a caller's sampler keep their
    names. Mutation check: naming every model forecast's band "model_law" fails it."""
    model, X, y = gamma_lss
    law = Forecast.from_model(model, X, y)
    assert law.sampler_source == "model_law"
    drawn = law.with_sampler(law.sampler, source="holdout_predictive")
    assert drawn.sampler_source == "holdout_predictive" and law.sampler_source == "model_law"
    ours = sg.mean_reliability(drawn, n_redraws=19, seed=3)
    theirs = sg.mean_reliability(law, n_redraws=19, seed=3)
    assert (ours.band_source, theirs.band_source) == ("holdout_predictive", "model_law")
    np.testing.assert_array_equal(ours.lower, theirs.lower)
    arrays = Forecast.from_arrays(law.mean, law.response, sampler=lambda rng: law.sampler(rng))
    assert arrays.sampler_source == "supplied"
    assert sg.mean_reliability(arrays, n_redraws=19).band_source == "supplied"
    with pytest.raises(ValueError, match="source must be"):
        law.with_sampler(law.sampler, source="posterior")  # type: ignore[arg-type]


def test_nb_direct_sampler_draws_its_law() -> None:
    """A NegativeBinomialLS row of mean ``m``, size ``theta`` and weight ``w`` redraws
    ``N / w`` with ``N ~ NB(w m, w theta)``, the law its window probabilities read: over 200
    seeds the randomised PIT of ``N`` under SciPy's ``nbinom(w theta, theta / (theta + m))`` is
    uniform, and the share of seeds whose KS test rejects at 1% is about 1%. Mutation check: a
    size of ``theta`` in place of ``w theta`` fails it."""
    from superglm.evaluation.forecast import _direct_sampler

    rng = np.random.default_rng(31)
    n = 400
    theta = np.column_stack([rng.uniform(0.05, 3.0, n), rng.uniform(0.3, 6.0, n)])
    w = np.where(np.arange(n) % 2 == 0, rng.integers(1, 5, n), rng.uniform(0.2, 3.0, n))
    draw = _direct_sampler(NegativeBinomialLS(), theta, w)
    size, success = w * theta[:, 1], theta[:, 1] / (theta[:, 1] + theta[:, 0])
    rejected, pits = 0, []
    for seed in range(200):
        counts = np.rint(draw(np.random.default_rng(seed)) * w)
        below = stats.nbinom.cdf(counts - 1.0, size, success)
        at = stats.nbinom.cdf(counts, size, success)
        pit = below + np.random.default_rng(1000 + seed).uniform(size=n) * (at - below)
        rejected += stats.kstest(pit, "uniform").pvalue < 0.01
        pits.append(pit)
    assert rejected / 200 <= 0.04
    assert stats.kstest(np.concatenate(pits), "uniform").pvalue > 1e-3
    model_rows = pd.DataFrame({"g": rng.choice(list("ab"), 300)})
    counts = rng.negative_binomial(2.0, 2.0 / 2.5, 300).astype(float)
    family = NegativeBinomialLS()
    lss = SuperLSS(family, family.mean(cat("g")), family.theta()).fit(model_rows, counts)
    forecast = Forecast.from_model(lss, model_rows, counts)
    assert forecast.sampler is not None and forecast.sampler_note is None


# --------------------------------------------------------------------------- #
# Row 11: the Brier parts of the exceedance CORP
# --------------------------------------------------------------------------- #


def test_the_exceedance_curve_carries_its_brier_parts_worked_by_hand() -> None:
    """Probabilities 0.2, 0.2, 0.6, 0.8 with events 0, 1, 0, 1: the 0.2 pair pools to 0.5,
    which the 0.6 row (event 0) violates, so the first three pool to 1/3."""
    probability = np.array([0.2, 0.2, 0.6, 0.8])
    event = np.array([0.0, 1.0, 0.0, 1.0])
    curve = reliability_curve(probability, event, n_boot=10, seed=1)
    recalibrated = np.array([1 / 3, 1 / 3, 1 / 3, 1.0])
    brier = np.mean((probability - event) ** 2)
    brier_rc = np.mean((recalibrated - event) ** 2)
    brier_mg = np.mean((0.5 - event) ** 2)
    assert curve.brier == pytest.approx(brier, rel=4 * U, abs=0)
    assert curve.mcb == pytest.approx(brier - brier_rc, rel=1e-14, abs=0)
    assert curve.dsc == pytest.approx(brier_mg - brier_rc, rel=1e-14, abs=0)
    assert curve.unc == pytest.approx(brier_mg, rel=4 * U, abs=0)
    assert abs(curve.brier - (curve.mcb - curve.dsc + curve.unc)) <= 1e-15
    assert curve.to_json()["mcb"] == curve.mcb


# --------------------------------------------------------------------------- #
# Discrete redraws, a common location, a saved splice, a law with no sampler
# --------------------------------------------------------------------------- #


def test_redraws_that_rarely_leave_their_median_stay_inside_the_band() -> None:
    """Fifty points stepping by 2; each redraw moves a point up by one 1% of the time, so at
    every point the 97.5% quantile is the median, yet 90 of 199 redraws move somewhere. The
    band holds all but at most ``alpha (s + 1) - 1`` of its own redraws (Barnard's rank,
    Myllymaki et al. 2017, Theorem 5.1), a staircase that is one of them is not flagged, and
    a point no redraw left keeps its median as both edges."""
    steps = 2.0 * np.arange(50)
    sims = steps + np.random.default_rng(30).binomial(1, 0.01, (199, 50))
    lower, upper, scale = directional_envelope(sims, 0.05)
    assert np.count_nonzero(np.any(sims != steps, axis=1)) == 90
    assert np.isfinite(scale)
    assert np.count_nonzero(np.any((sims < lower) | (sims > upper), axis=1)) <= 9
    still = np.all(sims == steps, axis=0)
    assert np.any(still)
    np.testing.assert_array_equal(upper[still], steps[still])
    chart = sg.mean_reliability(steps + 0.01, None, sims[1], replicates=sims)
    assert chart.outside == 0


def test_the_rank_tests_share_of_exchangeable_curves_leaves_the_band() -> None:
    """100 exchangeable curves of 40 points, each read in turn as the observed curve against
    the other 99: exactly ``floor(0.05 * 100) = 5`` leave their band. The band's median and
    quantiles are read from all ``s + 1`` curves (Myllymaki et al. 2017, Remark 2), so the 100
    statistics are exchangeable and a curve leaves the band exactly when it ranks among the 5
    most extreme, the rank test's level. Mutation check: quantiles read from the 99 replicates
    alone let 9 out."""
    rng = np.random.default_rng(2026)
    curves = np.cumsum(rng.standard_normal((100, 40)), axis=1) * np.linspace(0.5, 2.0, 40)
    outside = 0
    for index, curve in enumerate(curves):
        lower, upper, _ = directional_envelope(np.delete(curves, index, axis=0), 0.05, curve)
        outside += bool(np.any((curve < lower) | (curve > upper)))
    assert outside == 5


def test_steps_where_most_curves_tie_do_not_set_the_bands_scale() -> None:
    """199 redraws and an observed curve at 25 steps. At step 5, 195 of 200 curves tie at 0
    and 5 redraws move up to [0.01..0.02]; at step 15, 195 of 200 tie at 1 and 5 other redraws
    move down to [0.98..0.99]. The linear 97.5% / 2.5% quantiles sit 2.5% of the way from the
    median to a mover, giving all 10 movers a scaled deviation >= 40 and setting Barnard's
    10th-largest scale for the whole band to 40. Under the tie rule shared with
    ``crps_by_threshold`` (Myllymaki et al. 2017, Remark 1 and Theorem 4.2), those directions
    use the curves' largest deviation instead: the band everywhere else is the one read
    without them, and at the tied steps it is the scale times the largest move. Once a 6th
    mover lifts the ``method="lower"`` order statistic off the median, the quantile scale
    resumes. Mutation check: the interpolated quantile alone gives scale == 40 and shrinks the
    tied steps' scale by 40x."""
    rng = np.random.default_rng(7)
    sims = rng.standard_normal((199, 25)) * np.linspace(1.0, 2.0, 25)
    observed = rng.standard_normal(25)
    sims[:, 5], observed[5] = 0.0, 0.0
    sims[:5, 5] = [0.01, 0.01, 0.01, 0.02, 0.02]
    sims[:, 15], observed[15] = 1.0, 1.0
    sims[5:10, 15] = [0.98, 0.98, 0.99, 0.99, 0.99]

    lower, upper, scale = directional_envelope(sims, 0.05, observed)
    rest = np.delete(np.arange(25), [5, 15])
    alone_lo, alone_hi, scale_alone = directional_envelope(sims[:, rest], 0.05, observed[rest])

    assert 1.0 < scale == scale_alone < 5.0
    np.testing.assert_array_equal(lower[rest], alone_lo)
    np.testing.assert_array_equal(upper[rest], alone_hi)
    assert lower[5] == 0.0 and upper[5] == scale * 0.02
    assert upper[15] == 1.0 and lower[15] == 1.0 - scale * (1.0 - 0.98)

    # Negation symmetry: upper and lower tie rules mirror each other.
    neg_lo, neg_hi, neg_scale = directional_envelope(-sims, 0.05, -observed)
    assert neg_scale == pytest.approx(scale, rel=16 * U, abs=0)
    np.testing.assert_allclose(neg_lo, -upper, rtol=16 * U, atol=16 * U)
    np.testing.assert_allclose(neg_hi, -lower, rtol=16 * U, atol=16 * U)

    # Once 6 curves move above the median, method="lower" at 0.975 is strictly above median,
    # so the quantile scale (0.01) is used rather than the largest move (0.05).
    sims_six = sims.copy()
    sims_six[:6, 5] = [0.01, 0.01, 0.01, 0.01, 0.02, 0.05]
    _, upper_six, scale_six = directional_envelope(sims_six, 0.05, observed)
    assert upper_six[5] == pytest.approx(scale_six * 0.01, rel=16 * U, abs=0)


def test_mean_reliability_scales_a_mostly_zero_count_step_by_its_redraws() -> None:
    """A low-rate Poisson book whose first step ties at 0 in 195 of 200 curves (199 redraws plus
    observed) with 5 nonzero redraws. The interpolated 97.5% quantile is 2.5% of the smallest
    nonzero redraw, placing the unfixed upper band 24x below every nonzero redraw; the tie rule
    scales step 0 by the largest redraw height instead."""
    from superglm.evaluation._isotonic import PooledIsotonic
    from superglm.evaluation.reliability import _Steps

    rng = np.random.default_rng(109)
    mean = np.concatenate([np.full(500, 5e-5), rng.gamma(2.0, 0.05, 1500)])
    counts = rng.poisson(mean).astype(float)
    chart = sg.mean_reliability(
        mean,
        None,
        counts,
        score="poisson",
        sampler=lambda r: r.poisson(mean).astype(float),
        n_redraws=199,
        seed=9,
    )
    pooled = PooledIsotonic(mean, np.ones(len(mean)))
    fit = pooled.fit(counts)
    steps = _Steps(pooled, fit)
    draw_rng = np.random.default_rng(9)
    sims = np.empty((199, len(steps.starts)))
    for i in range(199):
        sims[i] = pooled.fit(draw_rng.poisson(mean).astype(float)).groups[steps.representative]

    curves0 = np.append(sims[:, 0], fit.block_values[0])
    assert np.count_nonzero(curves0 == 0.0) == 195
    top0 = float(np.max(curves0))
    _, _, scale = directional_envelope(sims, 0.05, fit.block_values)
    assert chart.lower[0] == 0.0
    assert chart.upper[0] == pytest.approx(scale * top0, rel=16 * U, abs=0)
    assert chart.upper[0] > top0


def test_tied_extrema_at_unit_scale_never_flag_curves_at_the_cutoff() -> None:
    """Exchangeable 100-curve binary books where 3 curves per step move to a common lower or
    upper extremum, so 18 curves tie at Barnard's unit cutoff (``scale == 1``) and the strict
    rank test flags ``0/100``. Reconstructing ``median - 1.0 * (median - minimum)`` or
    ``median + 1.0 * (maximum - median)`` rounds 1 ulp inside the extremum (e.g.
    ``0.03 - (0.03 - 0.01) > 0.01`` and ``0.05 + (0.21 - 0.05) < 0.21``), falsely flagging
    12/100 on the lower book and 6/100 on the upper book. Preserving the exact anchor at unit
    scale keeps every curve at the cutoff inside and pins the exact band edges."""
    # Curves 3j..3j+2 are identical, as are rows 18..99; hold out one representative per group.
    each = [*range(0, 18, 3), 99]
    lower_base = np.array([3, 12, 40, 91, 95, 99])
    lower_k = np.array([1, 4, 15, 41, 94, 98])
    lower_hits = np.tile(lower_base, (100, 1))
    for j, k in enumerate(lower_k):
        lower_hits[3 * j : 3 * j + 3, j] = k
    ys = (np.arange(100) < lower_hits[:, :, None]).reshape(100, -1).astype(float)
    x = np.repeat(lower_base / 100.0, 100)
    first = sg.mean_reliability(x, None, ys[0], replicates=np.delete(ys, 0, axis=0))
    np.testing.assert_array_equal(first.lower, lower_k / 100.0)
    outside = sum(
        sg.mean_reliability(x, None, ys[i], replicates=np.delete(ys, i, axis=0)).outside > 0
        for i in each
    )
    assert outside == 0
    curves = lower_hits / 100.0
    lo, _, scale = directional_envelope(np.delete(curves, 0, axis=0), 0.05, curves[0])
    assert scale == 1.0
    np.testing.assert_array_equal(lo, lower_k / 100.0)

    upper_base = np.array([5, 22, 31, 41, 92, 96])
    upper_k = np.array([21, 30, 40, 91, 95, 99])
    upper_hits = np.tile(upper_base, (100, 1))
    for j, k in enumerate(upper_k):
        upper_hits[3 * j : 3 * j + 3, j] = k
    ys_u = (np.arange(100) < upper_hits[:, :, None]).reshape(100, -1).astype(float)
    x_u = np.repeat(upper_base / 100.0, 100)
    first_u = sg.mean_reliability(x_u, None, ys_u[0], replicates=np.delete(ys_u, 0, axis=0))
    np.testing.assert_array_equal(first_u.upper, upper_k / 100.0)
    outside_u = sum(
        sg.mean_reliability(x_u, None, ys_u[i], replicates=np.delete(ys_u, i, axis=0)).outside > 0
        for i in each
    )
    assert outside_u == 0
    curves_u = upper_hits / 100.0
    _, hi_u, scale_u = directional_envelope(np.delete(curves_u, 0, axis=0), 0.05, curves_u[0])
    assert scale_u == 1.0
    np.testing.assert_array_equal(hi_u, upper_k / 100.0)


def test_the_luck_line_reads_the_same_under_a_common_location() -> None:
    """Predictions, outcomes and 199 redraws all moved by 1e8. Each redraw's MCB is that of
    the rows as given, which exact rational arithmetic computes from their isotonic fits; the
    luck line is its Barnard rank and ``mcb_p`` its Monte Carlo p."""
    from fractions import Fraction

    from superglm.stats.bands import monte_carlo_level

    rng = np.random.default_rng(42)
    base = np.linspace(-2.0, 2.0, 300)
    x = base + 1e8
    y = base + rng.normal(size=300) + 1e8
    replicates = base + rng.normal(size=(199, 300)) + 1e8
    chart = sg.mean_reliability(x, None, y, replicates=replicates)
    exact = np.empty(len(replicates))
    forecast = [Fraction(value) for value in x]
    for index, redraw in enumerate(replicates):
        outcome = [Fraction(value) for value in redraw]
        fitted = [Fraction(value) for value in isotonic_regression(redraw).x]
        total = sum(
            (r - f) ** 2 - (r - c) ** 2 for r, f, c in zip(outcome, forecast, fitted, strict=True)
        )
        exact[index] = float(total / len(x))
    luck = monte_carlo_level(exact, alpha=0.05, larger_is_extreme=True)
    assert chart.mcb_luck == pytest.approx(luck, rel=1e-12, abs=0)
    assert chart.mcb_p == (1 + np.count_nonzero(exact >= chart.mcb)) / 200


def test_the_observed_miscalibration_survives_outcomes_far_larger_than_it() -> None:
    """A hundred zero predictions against outcomes alternating 1e8 + 1 and -1e8 + 1: the tied
    isotonic fit is their mean, 1, so the squared-error MCB is exactly 1 and DSC exactly 0
    although each loss is about 1e16. Against 199 standard-normal redraws, whose exact MCBs
    are about 0.01, ``mcb_p`` is 1 / 200. A second group predicting 1 whose outcomes average 3
    gives DSC 1 and MCB 2.5, as exact rationals do."""
    from fractions import Fraction

    def mcb(outcomes: np.ndarray) -> Fraction:
        rows = [Fraction(value) for value in outcomes]
        fitted = sum(rows) / len(rows)
        return sum(r**2 - (r - fitted) ** 2 for r in rows) / len(rows)

    def squared(outcomes: np.ndarray, x: np.ndarray, fitted: np.ndarray) -> Fraction:
        pairs = zip(map(Fraction, outcomes), map(Fraction, x), map(Fraction, fitted), strict=True)
        return sum((r - f) ** 2 - (r - c) ** 2 for r, f, c in pairs) / len(outcomes)

    y = np.where(np.arange(100) % 2 == 0, 1e8 + 1.0, -1e8 + 1.0)
    replicates = np.random.default_rng(4).standard_normal((199, 100))
    chart = sg.mean_reliability(np.zeros(100), None, y, replicates=replicates)
    assert chart.mcb == float(mcb(y)) == 1.0
    assert chart.dsc == 0.0
    assert abs(chart.mean_score - (chart.mcb - chart.dsc + chart.unc)) <= 16 * U * chart.unc
    null = np.array([float(mcb(redraw)) for redraw in replicates])
    assert chart.mcb_p == (1 + np.count_nonzero(null >= chart.mcb)) / 200 == 0.005

    x = np.repeat([0.0, 1.0], 100)
    y = np.concatenate([y, y + 2.0])
    two = sg.mean_reliability(x, None, y, score="squared_error")
    fitted = np.repeat([1.0, 3.0], 100)
    assert two.mcb == float(squared(y, x, fitted)) == 2.5
    assert two.dsc == float(squared(y, np.full(200, 2.0), fitted)) == 1.0
    assert abs(two.mean_score - (two.mcb - two.dsc + two.unc)) <= 16 * U * two.unc


def test_a_saved_splice_forecast_keeps_the_law_it_was_built_from() -> None:
    """A Forecast of a fitted splice, then the splice refitted on twice the claims: the
    forecast's staircase and band are those of the law it was built from."""
    rng = np.random.default_rng(570)
    n = 500
    X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, n)})
    u = 100.0
    large = rng.random(n) < 0.25
    y = stats.gamma.ppf(rng.random(n) * stats.gamma.cdf(u, 3, scale=20), 3, scale=20)
    y[large] = u + stats.genpareto.rvs(0.25, scale=35, size=large.sum(), random_state=rng)
    body, tail = GammaLS(), GeneralizedParetoLSS()
    splice = Splice.from_models(
        body=SuperLSS(body, body.mean(), body.scale(), weight_semantics="frequency"),
        tail=SuperLSS(tail, tail.scale(), tail.shape(), weight_semantics="frequency"),
        exceedance=SuperGLM(family="binomial", features={}, weight_semantics="frequency"),
        threshold=u,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splice.fit(X, y)
        before = sg.mean_reliability(splice, X, y, n_redraws=19).to_json()
        saved = Forecast.from_model(splice, X, y)
        splice.fit(X, 2.0 * y)
    assert sg.mean_reliability(saved, n_redraws=19).to_json() == before


def test_a_binomial_law_without_whole_trials_keeps_its_mean_checks() -> None:
    """Weights of one half are no number of trials, so the law has no redraws: the staircase
    and scores are still those of its predictions, the band is absent with the reason, and
    supplied redraws make one."""
    rng = np.random.default_rng(8)
    X = pd.DataFrame({"g": rng.choice(list("ab"), 100)})
    y = rng.binomial(1, 0.3, 100).astype(float)
    w = np.full(100, 0.5)
    model = SuperGLM(family="binomial", features={"g": Categorical()}).fit(X, y)
    chart = sg.mean_reliability(model, X, y, sample_weight=w)
    by_arrays = sg.mean_reliability(model.predict(X), None, y, sample_weight=w)
    assert chart.band_source == "none" and "whole numbers of trials" in chart.notes[0]
    assert chart.to_json()["blocks"] == by_arrays.to_json()["blocks"]
    assert chart.mean_score == by_arrays.mean_score
    replicates = rng.binomial(1, 0.3, (19, 100)).astype(float)
    supplied = sg.mean_reliability(model, X, y, sample_weight=w, replicates=replicates)
    assert supplied.band_source == "supplied" and supplied.outside is not None
    flat = np.full(100, 0.3)
    compared = sg.compare(model, flat, X, y, sample_weight=w)
    assert compared.overall == sg.compare(model.predict(X), flat, None, y, sample_weight=w).overall


def _built_in_families():
    """Yield each exported family that needs no names of its own, with ``ZIP`` tied and untied."""
    import superglm.distributional.families as families

    for name in families.__all__:
        kind = getattr(families, name)
        if isinstance(kind, type) and name not in _TAKE_ARGUMENTS:
            yield name, kind(sg.GammaLS()) if name == "Hurdle" else kind()
    yield from (("ZIP", sg.ZIP()), ("ZIP(tied=True)", sg.ZIP(tied=True)))


@pytest.mark.pins_behaviour
def test_the_default_score_is_defined_across_each_familys_support() -> None:
    """Every family a mean check reads defaults to a score defined on outcomes inside its
    support: squared error where they can be negative, a deviance where they are amounts."""
    from superglm.distributional.family import DefaultPredictionFamily
    from superglm.evaluation.forecast import _lss_score

    checked = []
    for name, family in _built_in_families():
        support = getattr(family, "response_support", None)
        if not isinstance(family, DefaultPredictionFamily) or support is None:
            continue
        score = _lss_score(family, np.full((1, len(family.parameters)), 1.5))
        outcomes = np.array([-2.0, 0.0, 3.0] if support.lower is None else [0.5, 3.0])
        assert score.undefined(np.ones(len(outcomes)), outcomes) is None, name
        checked.append(name)
    assert {"TwoPieceNormalLSS", "GaussianLS", "GammaLS", "LogNormalLS"} <= set(checked)


def test_a_two_piece_normal_is_scored_by_squared_error() -> None:
    rng = np.random.default_rng(9)
    X = pd.DataFrame({"g": rng.choice(list("ab"), 500)})
    y = rng.normal(0.0, 1.0, 500)
    family = TwoPieceNormalLSS()
    model = SuperLSS(family, family.location(), family.scale(), family.skew()).fit(X, y)
    mean = model.predict(X)
    chart = sg.mean_reliability(model, X, y, n_redraws=19)
    assert chart.score == "squared_error"
    assert chart.mean_score == pytest.approx(np.mean((y - mean) ** 2), rel=1e-12, abs=0)
    flat = np.full(500, y.mean())
    result = sg.compare(model, flat, X, y)
    gain = np.mean((y - mean) ** 2 - (y - flat) ** 2)
    assert result.score == "squared_error"
    assert result.overall["mean_diff"] == pytest.approx(gain, rel=1e-10, abs=0)


def _exact_fit(case: str):
    """Twenty outcomes of one level fitted by an intercept, and the keywords a check reads."""
    family, level = case.split("@")
    X = pd.DataFrame({"g": np.zeros(20)})
    y = np.full(20, float(level))
    if family == "GammaLS":
        # its CV is about 1e-8 where the fit stops; this offset takes it below 1e-155, where the
        # shape 1 / CV^2 overflows to infinity
        lss = GammaLS()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # its null model stops short on equal outcomes
            model = SuperLSS(lss, lss.mean(), lss.scale()).fit(X, y)
        return model, X, y, {"offsets": {"scale": np.full(20, -360.0)}}
    law = sg.families.tweedie(p=float(family[7:])) if family.startswith("tweedie") else family
    return SuperGLM(family=law, features={}).fit(X, y), X, y, {}


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "case",
    [
        "gamma@1",
        "tweedie1.2@1",
        "tweedie1.5@1",
        "tweedie1.8@1",
        "gaussian@1",
        "GammaLS@1",
        "gamma@3.7",
        "tweedie1.5@3.7",
    ],
)
def test_a_law_with_no_spread_redraws_its_mean(case: str) -> None:
    """Twenty equal outcomes fitted exactly: at dispersion 0 each redraw is the point mass at
    the mean, so the band is the staircase, nothing is flagged and MCB is 0, and the
    comparison returns. At 3.7 the fit leaves a dispersion near 1e-32, whose Tweedie
    redraws, past the Poisson generator's range, stay finite and within a few u of the mean.
    Pins the reliability chart and self-comparison under a mean score for a zero-spread law."""
    model, X, y, keywords = _exact_fit(case)
    forecast = Forecast.from_model(model, X, y, **keywords)
    draw = forecast.sampler(np.random.default_rng(0))
    assert np.all(np.abs(draw - forecast.mean) <= 4096 * U * forecast.mean)
    chart = sg.mean_reliability(model, X, y, n_redraws=19, **keywords)
    assert chart.band_source == "model_law"
    assert np.all(np.isfinite(chart.lower)) and np.all(np.isfinite(chart.upper))
    # Two SuperLSS models default to the log score, which is undefined for a zero-spread law.
    which = "gamma" if case.startswith("GammaLS") else None
    compared = sg.compare(model, model, X, y, which=which, **keywords)
    assert compared.overall["mean_diff"] == 0.0 and compared.overall["n"] == 20
    if case.endswith("@1"):
        assert np.array_equal(draw, forecast.mean)
        assert chart.lower.tolist() == chart.upper.tolist() == chart.recalibrated.tolist()
        assert not chart.flagged.any() and chart.mcb == 0.0 and chart.outside == 0


def _outcomes_for(family, rng: np.random.Generator, n: int) -> np.ndarray:
    """Outcomes inside ``family``'s support: counts, real values, shares, or amounts with zeros."""
    from superglm.distributional.families import TweedieLSS

    if getattr(family, "count_response", False):
        return rng.poisson(2.0, n).astype(float)
    if isinstance(family, TweedieLSS | sg.Hurdle):
        return rng.gamma(2.0, 1.0, n) * rng.binomial(1, 0.7, n)
    if family.response_support.lower is None:
        return rng.normal(1.0, 1.0, n)
    if family.response_support.upper is not None:
        return rng.beta(2.0, 3.0, n)
    return rng.gamma(2.0, 1.0, n)


@pytest.mark.pins_behaviour
def test_every_lss_family_keeps_its_mean_checks_without_a_quantile_law() -> None:
    """Every SuperLSS family, read with and without prior weights: the comparison and the
    supplied-redraw chart equal the arrays route's. A family with no quantile law for those
    rows (under prior weights, every family without a prior-weighted one) has no sampler and
    says why, as an unsampleable binomial does, and its chart has no band. NegativeBinomialLS
    draws from its own generator, with or without prior weights."""
    from superglm.distributional.family import (
        DefaultPredictionFamily,
        DistributionFunctionFamily,
        PriorWeightedDistributionFunctionFamily,
    )

    rng = np.random.default_rng(12)
    n = 120
    X = pd.DataFrame({"g": rng.choice(list("ab"), n)})
    walked, unsampled = [], []
    for name, family in _built_in_families():
        if not isinstance(family, DefaultPredictionFamily):
            continue
        y = _outcomes_for(family, rng, n)
        predictors = [sg.bind_predictor(family, p.name) for p in family.parameters]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SuperLSS(family, *predictors).fit(X, y)
        replicates = y[rng.integers(0, n, (19, n))]
        for weights in (None, rng.uniform(0.5, 2.0, n)):
            forecast = Forecast.from_model(model, X, y, sample_weight=weights)
            law = (PriorWeightedDistributionFunctionFamily, DistributionFunctionFamily)
            if isinstance(family, NegativeBinomialLS):
                assert forecast.sampler is not None and forecast.sampler_note is None
            elif not isinstance(family, law[weights is None]):
                assert forecast.sampler is None and "no quantile function" in forecast.sampler_note
                bare = sg.mean_reliability(model, X, y, sample_weight=weights)
                assert bare.band_source == "none" and forecast.sampler_note in bare.notes[0]
                unsampled.append((name, weights is not None))
            mean = model.predict(X)
            flat = np.full(n, float(np.mean(y)) + 0.5)
            compared = sg.compare(model, flat, X, y, sample_weight=weights)
            by_arrays = sg.compare(mean, flat, None, y, sample_weight=weights, which=compared.score)
            assert compared.overall == by_arrays.overall, name
            chart = sg.mean_reliability(model, X, y, sample_weight=weights, replicates=replicates)
            same = sg.mean_reliability(
                mean, None, y, sample_weight=weights, replicates=replicates, score=chart.score
            )
            assert chart.band_source == "supplied" and chart.outside == same.outside, name
            assert chart.to_json()["blocks"] == same.to_json()["blocks"], name
        walked.append(name)
    assert {"NegativeBinomialLS", "GammaLS", "TweedieLSS", "TwoPieceNormalLSS"} <= set(walked)
    assert ("LogNormalLS", True) in unsampled


def test_a_tweedie_rate_past_the_generator_draws_its_normal_limit() -> None:
    """Prior weights of 1e24 put every row's Poisson rate past what the generator draws. The
    redraws follow the small-dispersion limit ``N(mu, phi mu^p / w)``: standardised by the
    Tweedie variance they have mean 0 and spread 1, to four standard errors over 400 rows."""
    from superglm._weight_units import likelihood_scale

    rng = np.random.default_rng(14)
    X = pd.DataFrame({"g": rng.choice(list("ab"), 400)})
    y = rng.gamma(2.0, 1.0, 400) * rng.binomial(1, 0.7, 400)
    model = SuperGLM(family=sg.families.tweedie(p=1.5), features={"g": Categorical()}).fit(X, y)
    w = np.full(400, 1e24)
    forecast = Forecast.from_model(model, X, y, sample_weight=w)
    phi = float(likelihood_scale(model.result).phi)
    z = (forecast.sampler(np.random.default_rng(0)) - forecast.mean) / np.sqrt(
        phi * forecast.mean**1.5 / w
    )
    assert abs(np.mean(z)) <= 4.0 / np.sqrt(400) and abs(np.std(z) - 1.0) <= 4.0 / np.sqrt(800)
    chart = sg.mean_reliability(model, X, y, sample_weight=w, n_redraws=19)
    assert chart.band_source == "model_law" and np.all(chart.upper > chart.lower)


# --------------------------------------------------------------------------- #
# Frequency weights stand for rows; they are never expanded into them
# --------------------------------------------------------------------------- #


def _intercept_lss(family, y: np.ndarray) -> SuperLSS:
    model = SuperLSS(family, family.location(), family.scale(), weight_semantics="frequency")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(pd.DataFrame({"x": np.zeros(len(y))}), y)


def test_frequency_weights_of_a_hundred_million_million_build_and_compare_unexpanded() -> None:
    """Ten rows that each stand for 1e14 identical rows. Building their forecast, comparing
    them and charting them with supplied replicates draw nothing, so nothing is expanded;
    every number equals the unit-weight one (the weights are equal), and ``n`` counts the
    rows they stand for. The log-normal law has no closed form for the mean of its draws."""
    rng = np.random.default_rng(41)
    y = np.exp(rng.normal(1.0, 0.5, 10))
    X = pd.DataFrame({"x": np.zeros(10)})
    a = _intercept_lss(LogNormalLS(parametrisation="location"), y)
    b = _intercept_lss(LogNormalLS(parametrisation="location"), 1.3 * y)
    heavy = np.full(10, 1e14)
    forecast = Forecast.from_model(a, X, y, sample_weight=heavy)
    assert forecast.n_rows == 10**15 and forecast.sampler is not None
    weighted = sg.compare(a, b, X, y, sample_weight=heavy)
    unit = sg.compare(a, b, X, y)
    assert weighted.overall["mean_diff"] == pytest.approx(unit.overall["mean_diff"], rel=1e-12)
    assert weighted.overall["n"] == 10**15
    replicates = np.exp(rng.normal(1.0, 0.5, (19, 10)))
    chart = sg.mean_reliability(a, X, y, sample_weight=heavy, replicates=replicates)
    reference = sg.mean_reliability(a, X, y, replicates=replicates)
    assert chart.mcb == pytest.approx(reference.mcb, rel=1e-12, abs=1e-15)
    np.testing.assert_allclose(chart.upper, reference.upper, rtol=16 * 2.0**-53, atol=0)


def test_a_gaussian_row_of_many_occurrences_draws_the_law_of_their_mean() -> None:
    """A GaussianLS row of frequency weight ``m`` redraws the mean of ``m`` normal outcomes,
    ``N(mu, sigma^2 / m)``, in one draw: at ``m = 1e14`` the standardised redraws are standard
    normal (400 redraws of 10 rows), and the chart draws its band."""
    rng = np.random.default_rng(42)
    y = rng.normal(5.0, 2.0, 10)
    X = pd.DataFrame({"x": np.zeros(10)})
    model = _intercept_lss(GaussianLS(), y)
    m = 1e14
    forecast = Forecast.from_model(model, X, y, sample_weight=np.full(10, m))
    sigma = float(np.asarray(model.predict_parameters(X))[0, 1])
    draws = np.stack([forecast.sampler(np.random.default_rng(k)) for k in range(400)])
    z = (draws - forecast.mean) * np.sqrt(m) / sigma
    assert abs(np.mean(z)) <= 4.0 / np.sqrt(4000) and abs(np.std(z) - 1.0) <= 4.0 / np.sqrt(8000)
    chart = sg.mean_reliability(model, X, y, sample_weight=np.full(10, m), n_redraws=19)
    assert chart.band_source == "model_law"


def test_frequency_weighted_redraws_read_the_same_across_occurrence_blocks(monkeypatch) -> None:
    """Rows of frequency weights 1 to 9 (61 occurrences), redrawn in blocks of 7 occurrences,
    so rows straddle block edges: each row's redraw is the mean of its own occurrences'
    quantiles at the same uniforms, formed here from one stream, to a few ``u``."""
    import superglm.evaluation.forecast as forecast_module

    rng = np.random.default_rng(43)
    y = np.exp(rng.normal(1.0, 0.5, 12))
    X = pd.DataFrame({"x": np.zeros(12)})
    family = LogNormalLS(parametrisation="location")
    model = _intercept_lss(family, y)
    counts = np.array([1, 9, 2, 7, 1, 3, 8, 5, 4, 6, 9, 6])
    theta = np.asarray(model.predict_parameters(X), dtype=np.float64)
    stream = np.random.default_rng(7).uniform(1e-12, 1.0 - 1e-12, int(counts.sum()))
    occurrences = family.quantile(stream, np.repeat(theta, counts, axis=0))
    reference = np.add.reduceat(occurrences, np.cumsum(counts) - counts) / counts
    for block in (forecast_module._OCCURRENCE_BLOCK, 7, 1):
        monkeypatch.setattr(forecast_module, "_OCCURRENCE_BLOCK", block)
        sampler = Forecast.from_model(model, X, y, sample_weight=counts).sampler
        drawn = sampler(np.random.default_rng(7))
        np.testing.assert_allclose(drawn, reference, rtol=16 * 2.0**-53, atol=0)


@pytest.mark.parametrize(
    "case",
    [
        "gamma@1",
        "tweedie1.2@1",
        "tweedie1.5@1",
        "tweedie1.8@1",
        "gaussian@1",
        "gamma@3.7",
        "tweedie1.5@3.7",
    ],
)
def test_a_glm_law_with_no_spread_scores_as_its_point_mass(case: str) -> None:
    """The exact fits above, read by the law routes: compare's log score and CRPS of the
    model with itself return a zero difference on all twenty rows, and ``crps_by_threshold``
    gives the point mass's CRPS, ``|y - mu|`` (a few u of the outcome here), MCB within a few
    u of 0 and no threshold above its luck line. A Tweedie row past the generator's rate
    (infinite at dispersion 0, about 1e32 at 3.7) reads the law's normal limit."""
    model, X, y, keywords = _exact_fit(case)
    for which in ("log", "crps"):
        compared = sg.compare(model, model, X, y, which=which, **keywords)
        assert compared.overall["mean_diff"] == 0.0 and compared.overall["n"] == 20
    chart = sg.crps_by_threshold(model, X, y, decompose=True, n_redraws=19, **keywords)
    totals = chart.totals["a"]
    assert abs(totals["crps"]) <= 64 * U * y[0]
    assert abs(totals["mcb"]) <= 64 * U * y[0] and totals["outside"] == 0
    assert np.all(np.isfinite(chart.brier_a)) and np.all(np.isfinite(chart.luck_a))


def test_crps_by_threshold_refuses_a_law_whose_crps_is_not_finite() -> None:
    """The GammaLS exact fit above, at a CV whose shape 1 / CV^2 overflows, has no finite CRPS
    on its rows: ``crps_by_threshold`` says so in words rather than return a NaN CRPS beside
    a negative MCB."""
    model, X, y, keywords = _exact_fit("GammaLS@1")
    with pytest.raises(ValueError, match="CRPS is not finite on 20 of 20 rows"):
        sg.crps_by_threshold(model, X, y, decompose=True, n_redraws=19, **keywords)


def test_a_redraw_equal_to_the_observations_ties_with_them_at_any_blas_threads() -> None:
    """One supplied redraw is the observed outcomes and 18 are the predictions themselves, whose
    MCB is zero, so the observed MCB ranks second of 20: ``mcb_p`` is 2/20 under one BLAS thread
    and under four. Ranking it against the observed MCB formed another way, by other sums or at
    other BLAS threads, turns the tie into a miss on one side or the other of these seeds."""
    from threadpoolctl import threadpool_limits

    n = 26_003
    for seed in (7, 16):
        rng = np.random.default_rng(seed)
        x = np.sort(rng.uniform(1.0, 2.0, n))
        y = x + rng.uniform(0.1, 0.2, n)
        w = rng.uniform(0.25, 2.0, n)
        draws = np.tile(x, (19, 1))
        draws[0] = y
        for threads in (1, 4):
            with threadpool_limits(limits=threads, user_api="blas"):
                chart = sg.mean_reliability(x, None, y, sample_weight=w, replicates=draws)
            assert chart.mcb_p == 2 / 20, (seed, threads)


@pytest.mark.pins_behaviour
def test_a_callers_sampler_runs_at_the_blas_threads_the_caller_set() -> None:
    """Pins that the redraws' one-thread BLAS cap covers only the library's own sums: a
    ``sampler=`` the caller passes runs at the BLAS threads the caller set, here two."""
    from threadpoolctl import threadpool_info, threadpool_limits

    def blas_threads() -> set[int]:
        return {pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "blas"}

    x = np.arange(1.0, 10.0)
    seen: list[set[int]] = []

    def sample(rng: np.random.Generator) -> np.ndarray:
        seen.append(blas_threads())
        return rng.poisson(x).astype(float)

    with threadpool_limits(limits=2, user_api="blas"):
        outside = blas_threads()
        if not outside:
            pytest.skip("threadpoolctl sees no BLAS pool here (the oldest supported versions)")
        sg.mean_reliability(x, None, x, sampler=sample, n_redraws=19, score="poisson")
    assert outside == {2}
    assert seen == [{2}] * 19


def _capture_redraw_statistics(monkeypatch) -> list:
    """Each ``_redraw_statistics`` result of the calls that follow: (staircases, null MCBs,
    the observed MCB they are ranked against)."""
    from superglm.evaluation import reliability

    captured = []
    original = reliability._redraw_statistics

    def spy(*args, **kwargs):
        captured.append(original(*args, **kwargs))
        return captured[-1]

    monkeypatch.setattr(reliability, "_redraw_statistics", spy)
    return captured


def test_predictions_eight_decades_apart_rank_the_observed_mcb_above_redraws_with_none(
    monkeypatch,
) -> None:
    """Predictions 1 and 1e8, outcomes 0.1 above each: MCB is 0.01, and 19 redraws equal to the
    predictions have MCB 0, so the observed MCB ranks first of 20 and ``mcb_p`` is 1/20. The MCB
    it is ranked by is the reported one: sums of the generator about a common centre lose the
    0.01 to cancellation at 1e8, to either side of 0 as the platform rounds."""
    captured = _capture_redraw_statistics(monkeypatch)
    x = np.array([1.0, 1e8])
    chart = sg.mean_reliability(
        x, None, x + 0.1, score="squared_error", replicates=np.tile(x, (19, 1))
    )
    assert chart.mcb == pytest.approx(0.01, rel=1e-6)
    assert captured[0][2] == pytest.approx(chart.mcb, rel=1e-12, abs=0.0)
    assert np.all(captured[0][1] == 0.0)
    assert chart.mcb_p == 1 / 20


def test_every_redraws_mcb_matches_exact_arithmetic_over_eight_decades(monkeypatch) -> None:
    """Predictions from 1 to 1e8 and 39 redraws within a few units of them: each redraw's MCB,
    and the observed one ranked against them, equals its exact rational value from the redraw's
    isotonic fit to 1e-12 relative."""
    from fractions import Fraction

    captured = _capture_redraw_statistics(monkeypatch)
    rng = np.random.default_rng(3)
    x = np.sort(np.exp(rng.uniform(0.0, np.log(1e8), 300)))
    y = x + rng.normal(0.0, 2.0, 300)
    replicates = x + rng.normal(0.0, 2.0, (39, 300))
    sg.mean_reliability(x, None, y, score="squared_error", replicates=replicates)

    def exact(outcome: np.ndarray) -> float:
        fitted = isotonic_regression(outcome, weights=np.ones(len(outcome))).x
        total = sum(
            (Fraction(c) - Fraction(r)) ** 2 - (Fraction(f) - Fraction(r)) ** 2
            for c, r, f in zip(x, outcome, fitted, strict=True)
        )
        return float(total / len(outcome))

    _, null_mcb, observed_mcb, _ = captured[0]
    reference = np.array([exact(redraw) for redraw in replicates])
    np.testing.assert_allclose(null_mcb, reference, rtol=1e-12, atol=0.0)
    assert observed_mcb == pytest.approx(exact(y), rel=1e-12, abs=0.0)


def test_an_ordinary_book_reads_every_mcb_from_its_centred_totals(monkeypatch) -> None:
    """Gamma amounts on predictions from 200 to 5,000 and 39 redraws from the law: every MCB's
    error bound from the centred totals is far inside a millionth of it, and no redraw comes
    near the observed MCB, so the per-row differences are read once, for the reported MCB."""
    from superglm.evaluation import reliability

    calls = []
    original = reliability._mcb

    def counted(*args, **kwargs):
        calls.append(len(args[0]))
        return original(*args, **kwargs)

    monkeypatch.setattr(reliability, "_mcb", counted)
    rng = np.random.default_rng(11)
    mean = np.exp(rng.uniform(np.log(200.0), np.log(5_000.0), 8_000))
    claims = rng.gamma(2.0, 1.1 * mean / 2.0)
    chart = sg.mean_reliability(
        mean,
        None,
        claims,
        score="gamma",
        sampler=lambda r: r.gamma(2.0, mean / 2.0),
        n_redraws=39,
    )
    assert chart.mcb_p == 1 / 40
    assert calls == [8_000]
