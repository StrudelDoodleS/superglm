"""Verify ``NegativeBinomialLS`` distribution methods and the fitted-model checks they unlock.

Checks CDF, left limit, quantile, survival and variance on raw counts and recorded rates
``N / w`` against 50-digit mpmath sums (``tests/_negative_binomial_window_oracle.py``) and
SciPy's ``nbinom`` at moderate sizes, without reusing production formulas.
"""

from __future__ import annotations

import mpmath as mp
import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import superglm as sg
from superglm import NegativeBinomialLS, SuperLSS
from superglm.distributional.residuals import _law_windows, _log_tails, _quantiles
from superglm.evaluation._law import _lss_cdf
from tests._negative_binomial_window_oracle import probability

FAMILY = NegativeBinomialLS()


def _chance(lower: float, upper: float, mean: float, size: float, w: float = 1.0) -> mp.mpf:
    """Return ``P(lower <= N <= upper)`` for ``N ~ NB2(w * mean, w * size)`` to 50 digits."""
    if upper < lower:
        return mp.mpf(0)
    with mp.workdps(50):
        law = (mp.mpf(float(w)) * mp.mpf(float(v)) for v in (mean, size))
        return probability(int(lower), upper if np.isinf(upper) else int(upper), *law)


def _laws(rng: np.random.Generator, n: int, largest_mean: float = 3.0) -> np.ndarray:
    """Generate ``n`` ``(mean, size)`` rows spanning means up to ``10**largest_mean`` and sizes from 0.01 to 1e15."""
    return np.column_stack(
        [10.0 ** rng.uniform(-4, largest_mean, n), 10.0 ** rng.uniform(-2, 15, n)]
    )


@pytest.mark.parametrize("exposure", [None, "a day to ten years"])
def test_the_distribution_function_sums_the_masses(exposure):
    """CDF and left limit match 50-digit summed masses on counts and prior-weighted rates up to 60.

    Checks non-integer thresholds, negative values and non-finite refusal. Mutation check:
    evaluating only the success probability loses the Poisson limit; ``floor(w * y)`` drops
    recorded rates; evaluating ``P(Y < y)`` at ``y - 1`` fails whenever ``w > 1``.
    """
    rng = np.random.default_rng(8)
    n = 100
    theta, count = _laws(rng, n), rng.integers(0, 61, n)
    w = np.ones(n) if exposure is None else 10.0 ** rng.uniform(-2.5, 1.0, n)
    y = count / w
    if exposure is None:
        at_most, below = FAMILY.cdf(y, theta), FAMILY.cdf_left_limit(y, theta)
        np.testing.assert_array_equal(FAMILY.cdf(y + 0.5, theta), at_most)
    else:
        at_most = FAMILY.cdf_prior_weighted(y, theta, w)
        below = FAMILY.cdf_left_limit(y, theta, weights=w)
    rows = list(zip(count.tolist(), *theta.T.tolist(), w.tolist(), strict=True))
    want = [float(_chance(0, k, m, s, e)) for k, m, s, e in rows]
    left = [float(_chance(0, k - 1, m, s, e)) for k, m, s, e in rows]
    np.testing.assert_allclose(at_most, want, rtol=1e-8, atol=1e-280)
    np.testing.assert_allclose(below, left, rtol=1e-8, atol=1e-280)
    assert not np.any(FAMILY.cdf_prior_weighted(-0.5, theta, w))
    with pytest.raises(ValueError, match="thresholds must be finite"):
        FAMILY.cdf(np.inf, theta)


def test_a_threshold_at_a_recorded_rate_holds_its_count():
    """Recorded rates such as 3 events in 125 days (8.76 per year) keep their whole count despite product round-off.

    Checks every count up to 400 over 1 to 365 days: the recorded rate and the float64 above
    it map to ``k``, while the float64 below maps to ``k - 1``.
    """
    from superglm._count_lattice import recorded_count

    days = np.arange(1, 366) / 365.0
    count = np.arange(401.0)[:, None]
    rate = count / days
    whole = np.broadcast_to(count, rate.shape)
    np.testing.assert_array_equal(recorded_count(rate, days), whole)
    np.testing.assert_array_equal(recorded_count(np.nextafter(rate, np.inf), days), whole)
    np.testing.assert_array_equal(recorded_count(np.nextafter(rate, -np.inf), days), whole - 1.0)
    theta, w = np.array([[0.4, 1.0]]), np.array([125.0 / 365.0])
    assert 3 / w[0] == 8.76 and np.floor(8.76 * w[0]) == 2.0
    want = pytest.approx(float(_chance(0, 3, 0.4, 1.0, w[0])), rel=1e-12)
    assert FAMILY.cdf_prior_weighted(8.76, theta, w)[0] == want
    assert _lss_cdf(FAMILY, theta, w)(8.76, np.zeros(1, dtype=int))[0] == want


def test_a_quantile_is_the_least_value_whose_chance_reaches_the_level():
    """If this fails, ``NegativeBinomialLS`` quantiles violate ``cdf(q) >= p > cdf_left_limit(q)`` or diverge from SciPy.

    Verifies 3,000 laws, round-trip at step probabilities ``F(k)``, ``NaN`` past ``2**53``,
    and refusal outside ``(0, 1)``. Mutation check: strict inequality returns ``k + 1`` at
    ``F(k)``, returning the lower bracket breaks ``cdf(q) >= p``, and stopping bisection
    a step early breaks ``p > cdf_left_limit(q)``.
    """
    rng = np.random.default_rng(12)
    n = 3000
    theta, w = _laws(rng, n, largest_mean=6.0), rng.uniform(0.003, 1.0, n)
    p = np.where(
        rng.uniform(size=n) < 0.5, rng.uniform(size=n), 1.0 - 10.0 ** rng.uniform(-6, 0, n)
    )
    q = FAMILY.quantile_prior_weighted(p, theta, w)
    assert np.all(FAMILY.cdf_prior_weighted(q, theta, w) >= p)
    assert np.all(FAMILY.cdf_left_limit(q, theta, w) < p)
    level = FAMILY.cdf_prior_weighted(q, theta, w)
    held = level < 1.0
    np.testing.assert_array_equal(
        FAMILY.quantile_prior_weighted(level[held], theta[held], w[held]), q[held]
    )
    mean, size = theta.T
    plain = (size < 1e4) & (mean < 1e3)
    want = stats.nbinom.ppf(p, w * size, size / (size + mean))
    np.testing.assert_array_equal(np.rint(q * w)[plain], want[plain])
    assert np.isnan(FAMILY.quantile(0.99, np.array([[1e17, 1.0]]))).all()
    with pytest.raises(ValueError, match="strictly inside"):
        FAMILY.quantile(1.0, theta)


def test_the_variance_is_that_of_the_count_over_its_weight():
    """Unit and prior-weighted variances match SciPy's count variance divided by ``w**2``."""
    rng = np.random.default_rng(4)
    theta, w = np.exp(rng.normal(size=(50, 2))), rng.uniform(0.003, 1.0, 50)
    mean, size = theta.T
    success = size / (size + mean)
    np.testing.assert_allclose(
        FAMILY.variance(theta), stats.nbinom.var(size, success), rtol=1e-13, atol=0
    )
    np.testing.assert_allclose(
        FAMILY.variance_prior_weighted(theta, w),
        stats.nbinom.var(w * size, success) / w**2,
        rtol=1e-13,
        atol=0,
    )


@pytest.mark.parametrize(
    "count, mean, size, w",
    [
        (4, 0.002, 1e6, 1.0),
        (9, 0.04, 1.0, 1.0),
        (13, 0.04, 1.0, 1.0),
        (5, 0.001, 1.0, 1.0),
        (9, 0.004, 1.0, 10.0),
    ],
)
def test_a_far_count_is_drawn_between_its_own_two_tails(count, mean, size, w):
    """Far-tail counts where both ``F(k - 1)`` and ``F(k)`` round to 1 still draw finite residuals across their jump.

    Compares ``survival`` and drawn quantile residuals against 50-digit mpmath upper tails.
    Mutation check: reading both ends at ``k`` collapses the jump (8.10 three times instead of
    7.11, 7.19, 7.40); treating a rounded 1 as the law's own upper bound gives infinity.
    """
    y, draw = np.full(3, count / w), np.array([0.1, 0.5, 0.9])
    theta, weights = np.tile([mean, size], (3, 1)), np.full(3, w)
    lower = FAMILY.cdf_left_limit(y, theta, weights)
    upper = FAMILY.cdf_prior_weighted(y, theta, weights)
    law = _law_windows(FAMILY, y, theta, None if w == 1.0 else weights)
    tails = _log_tails(lower, upper, law)
    found, clipped = _quantiles(lower + (upper - lower) * draw, draw, tails)
    reach, passed = (float(_chance(k, np.inf, mean, size, w)) for k in (count, count + 1))
    np.testing.assert_allclose(FAMILY.survival(y, theta, weights), passed, rtol=1e-8, atol=0)
    want = -special.ndtri(reach * (1.0 - draw) + passed * draw)
    np.testing.assert_allclose(found, want, rtol=1e-8, atol=0)
    assert not np.any(clipped)


def _is_the_total(book, mean: float, sd: float) -> None:
    """Assert a simulated portfolio total's mean and standard deviation lie within 4 SE of analytical values."""
    assert abs(book.total_mean - mean) < 4.0 * sd / np.sqrt(400)
    assert abs(book.total_sd / sd - 1.0) < 4.0 / np.sqrt(800)


@pytest.fixture(scope="module")
def count_book():
    """Simulate 3,000 exposure-offset count rows and fit a ``NegativeBinomialLS`` model."""
    rng = np.random.default_rng(5)
    n = 3000
    X = pd.DataFrame({"x": rng.uniform(size=n), "e": rng.choice([0.1, 1.0 / 3.0, 0.5, 1.0], n)})
    X["log_e"] = np.log(X["e"])
    mean, size = X["e"] * np.exp(-1.0 + X["x"]), 0.8 * X["e"]
    y = rng.negative_binomial(size, size / (size + mean)).astype(float)
    mean_term, theta_term = FAMILY.mean("x", offset="log_e"), FAMILY.theta(offset="log_e")
    return SuperLSS(FAMILY, mean_term, theta_term).fit(X, y), X, y


def test_a_count_model_answers_for_its_policies(count_book):
    """Fitted count-model CDFs, quantiles, calibration tails, actual-expected SEs, portfolio totals and posterior bounds match SciPy."""
    model, X, y = count_book
    fitted = model.predict_parameters(X)
    mean, size = fitted["mean"].to_numpy(), fitted["theta"].to_numpy()
    law = stats.nbinom(size, size / (size + mean))
    np.testing.assert_allclose(model.predict_cdf(X, 1), law.pmf(0) + law.pmf(1), rtol=1e-12)
    np.testing.assert_array_equal(model.predict_quantile(X, 0.99), law.ppf(0.99))

    tails = model.calibration(X, y, thresholds=(0, 1)).tails
    whole = tails[tails["group"] == "all"]
    assert whole["realised"].tolist() == [np.sum(y > 0), np.sum(y > 1)]
    chances = [np.sum(1.0 - law.pmf(0)), np.sum(1.0 - law.pmf(0) - law.pmf(1))]
    np.testing.assert_allclose(whole["expected"], chances, rtol=1e-12)

    table = model.actual_expected(X, y, "e", n_bins=1)
    assert table.variance_law == "family"
    np.testing.assert_allclose([*table.actual, *table.expected], [y.sum(), mean.sum()], rtol=1e-12)
    spread = np.sqrt(np.sum(mean * (1.0 + mean / size)))
    np.testing.assert_allclose(table.ratio_se, spread / mean.sum(), rtol=1e-12)
    _is_the_total(model.portfolio(X, n_draws=400, parameter_uncertainty=False), mean.sum(), spread)

    new = X.iloc[:5]
    zero = lambda theta: np.exp(-theta[:, 1] * np.log1p(theta[:, 0] / theta[:, 1]))  # noqa: E731
    for name, chance in (("cdf", zero), ("exceedance", lambda theta: 1.0 - zero(theta))):
        bounds = model.posterior_bounds(new, (name, 0), seed=3)
        by_hand = model.posterior_bounds(new, chance, seed=3)
        np.testing.assert_allclose(bounds, by_hand, rtol=1e-12)


def test_residuals_of_a_known_count_law_are_uniform():
    """Randomised PIT residuals of a correctly specified count model follow Uniform(0, 1).

    Checks Kolmogorov-Smirnov p-value, mean and variance on 20,000 counts. Mutation check:
    omitting randomisation across the probability jump fails uniformity.
    """
    rng = np.random.default_rng(21)
    n = 20_000
    y = rng.negative_binomial(0.7, 0.7 / (0.7 + 0.9), n).astype(float)
    X = pd.DataFrame({"x": np.zeros(n)})
    model = SuperLSS(FAMILY, FAMILY.mean(), FAMILY.theta()).fit(X, y)
    u = model.residuals(X, y, kind="pit", seed=2)
    assert stats.kstest(u, "uniform").pvalue > 0.01
    assert abs(np.mean(u) - 0.5) < 3.0 * np.sqrt(1.0 / 12.0 / n)
    assert abs(np.var(u) - 1.0 / 12.0) < 3.0 * np.sqrt(1.0 / 180.0 / n)


def test_a_simulated_far_count_is_drawn_across_its_jump(count_book, monkeypatch):
    """Simulated Q-Q envelopes randomise far-tail counts across their probability jump just like observed residuals.

    With every simulated count at 200 (where both CDF endpoints round to 1), the envelope
    keeps positive width. Mutation check: detecting jumps before reading log tails pins every
    draw to its upper endpoint.
    """
    from superglm.distributional.checks import qq

    model, X, y = count_book
    far = lambda _, frame, n, **__: np.full((n, len(frame)), 200.0)  # noqa: E731
    monkeypatch.setattr(qq, "posterior_predictive", far)
    residuals = model.residual_set(X[:40], y[:40])
    band = qq.qq_payload(model._require_fitted(), residuals, n_sim=20, X=X[:40])
    assert np.all(band.envelope_upper > band.envelope_lower)


def test_what_a_count_law_cannot_answer_says_what_can(count_book):
    """Continuous-density methods, numeric CRPS and truncated count residuals refuse and name the replacement call."""
    model, X, y = count_book
    theta = model.predict_parameters(X).to_numpy()
    for ask, answer in (
        (lambda: sg.distributional.crps_numeric(FAMILY, y, theta), "method='auto'"),
        (lambda: model.predict_pdf(X, 1.0), "predict_cdf"),
        (lambda: model.density_fan(X.iloc[0].to_dict(), "x", X_train=X), "predict_cdf"),
        (lambda: model.scores(X, y, which=("crps",), method="numeric"), "method='auto'"),
        (lambda: model.scores(X, y, thresholds=(1.0,)), "crps_by_threshold"),
        (lambda: model.residuals(X[y > 0], y[y > 0], truncation=(0.0, None)), "predict_cdf"),
    ):
        with pytest.raises(NotImplementedError, match=answer):
            ask()


def test_a_model_of_claimants_answers_before_the_cut(count_book):
    """A count model fitted with ``truncation=(0, None)`` predicts its untruncated parent law.

    ``predict_cdf(new, 0)`` equals ``(theta / (theta + mean)) ** theta`` and dividing
    ``predict(new)`` by ``1 - predict_cdf(new, 0)`` recovers the positive-count mean.
    """
    _, X, y = count_book
    X, y = X[y > 0], y[y > 0]
    model = SuperLSS(FAMILY, FAMILY.mean(), FAMILY.theta()).fit(X, y, truncation=(0.0, None))
    mean, size = model.predict_parameters(X.iloc[:1]).to_numpy()[0]
    none = model.predict_cdf(X.iloc[:1], 0)[0]
    assert none == pytest.approx((size / (size + mean)) ** size, rel=1e-12)
    assert model.predict(X.iloc[:1])[0] / (1.0 - none) == pytest.approx(y.mean(), rel=1e-4)


def test_claims_a_year_under_exposure_weights_score_by_threshold(count_book):
    """Prior-weighted rate count models integrate Brier curves to closed-form CRPS and simulate analytical portfolio totals.

    Verifies that each row uses its prior-weighted count law rather than the unit-weight law,
    which would double expected claims.
    """
    _, X, y = count_book
    e = X["e"].to_numpy()
    model = SuperLSS(FAMILY, FAMILY.mean("x"), FAMILY.theta()).fit(X, y / e, sample_weight=e)
    # Weights {0.1, 1/3, 0.5, 1} put rate jumps at integers; bracket each step for the linear rule.
    jumps = np.arange(1.0, 201.0)
    grid = np.r_[0.0, np.nextafter(jumps, 0.0), jumps]
    curve = sg.crps_by_threshold(model, X, y / e, sample_weight=e, thresholds=grid)
    assert curve.totals["a"]["area"] == pytest.approx(curve.totals["a"]["crps"], rel=1e-3)
    mean, size = model.predict_parameters(X).to_numpy().T
    claims = model.portfolio(X, n_draws=400, parameter_uncertainty=False, sample_weight=e)
    _is_the_total(claims, np.sum(e * mean), np.sqrt(np.sum(e * mean * (1.0 + mean / size))))
