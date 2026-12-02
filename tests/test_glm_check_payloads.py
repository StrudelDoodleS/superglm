"""GLM check payloads (``superglm.inference.checks``) against independent references.

References are SciPy's laws, statsmodels' fit of the same model, published exact Poisson
limits, and arrays stored from master's ``plot_diagnostics`` figure.
"""

from __future__ import annotations

import json
import math
import pathlib
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import superglm
from superglm import Categorical, Numeric, Spline, SuperGLM
from superglm.distributions import Binomial, Gamma, NegativeBinomial
from superglm.inference import checks
from superglm.stats import intervals
from tests.test_plot_diagnostics_master_pins import master_figure_arrays

U = 2.0**-53
CLIP = (1e-10, 1.0 - 1e-10)


def _rate_book(n: int, seed: int, *, zero_weights: int = 0):
    """Counts over a weight (a rate response with its weight as ``sample_weight``)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {"x": rng.uniform(0.0, 2.0, n), "g": rng.choice(np.array(["a", "b", "c", "d"]), n)}
    )
    w = rng.uniform(0.2, 1.5, n)
    w[:zero_weights] = 0.0
    eta = -0.3 + 0.5 * X["x"].to_numpy() + 0.4 * (X["g"].to_numpy() == "b")
    counts = rng.poisson(np.maximum(w, 1e-3) * np.exp(eta)).astype(float)
    y = np.where(w > 0.0, counts / np.where(w > 0.0, w, 1.0), 0.0)
    return X, y, w, counts


@pytest.fixture(scope="module")
def rate_model():
    X, y, w, counts = _rate_book(1_000, 11, zero_weights=5)
    model = SuperGLM(
        family="poisson",
        features={"x": Spline(n_knots=6), "g": Categorical()},
    )
    model.fit(X, y, sample_weight=w)
    return model, X, y, w, counts


# ── Garwood ───────────────────────────────────────────────────────


def test_garwood_interval_matches_published_exact_limits():
    """Garwood's (1936) 95% limits, as published to four or five figures.

    Mutation check: the upper limit on ``2 A`` degrees instead of ``2 A + 2`` (``A`` for
    ``A + 1`` in ``gammainccinv``) fails every count.
    """
    published = {0: (0.0, 3.689), 1: (0.0253, 5.572), 5: (1.6235, 11.668), 10: (4.7954, 18.390)}
    lower, upper = superglm.garwood_interval(np.array(list(published), dtype=float), 0.05)
    for position, (low, high) in enumerate(published.values()):
        # Half a unit in the last published place.
        assert lower[position] == pytest.approx(low, abs=5e-5)
        assert upper[position] == pytest.approx(high, abs=5e-4)


def test_garwood_interval_is_the_halved_chi_square_quantile_for_any_total():
    """A total of weighted counts need not be whole: the limits are SciPy's chi-square
    quantiles on ``2 A`` and ``2 A + 2`` degrees, halved."""
    totals = np.array([0.37, 2.5, 7.0, 31.25, 480.6])
    alpha = 0.01
    lower, upper = superglm.garwood_interval(totals, alpha)
    np.testing.assert_allclose(lower, stats.chi2.ppf(alpha / 2, 2 * totals) / 2, rtol=1e-12)
    np.testing.assert_allclose(upper, stats.chi2.isf(alpha / 2, 2 * totals + 2) / 2, rtol=1e-12)
    with pytest.raises(ValueError, match="finite number at least 0"):
        superglm.garwood_interval([-1.0])
    with pytest.raises(ValueError, match="alpha"):
        superglm.garwood_interval([1.0], 1.5)


# ── Residual rows ─────────────────────────────────────────────────


def _bracket_cases():
    rng = np.random.default_rng(5)
    n = 400
    x = rng.uniform(-1.0, 1.0, n)
    X = pd.DataFrame({"x": x})

    X_rate, y_rate, w_rate, _ = _rate_book(n, 6, zero_weights=3)
    poisson = SuperGLM(family="poisson", features={"x": Numeric(), "g": Categorical()})
    poisson.fit(X_rate, y_rate, sample_weight=w_rate)

    def poisson_law(rows, phi):
        lam = rows.weights * rows.mu
        count = np.rint(rows.weights * rows.y)
        return stats.poisson.cdf(count - 1, lam), stats.poisson.cdf(count, lam)

    y_bin = rng.binomial(1, special.expit(0.3 + 1.2 * x)).astype(float)
    binomial = SuperGLM(family=Binomial(), features={"x": Numeric()})
    binomial.fit(X, y_bin)

    def binomial_law(rows, phi):
        return stats.binom.cdf(rows.y - 1, 1, rows.mu), stats.binom.cdf(rows.y, 1, rows.mu)

    theta = 2.0
    mu_nb = np.exp(0.4 + 0.6 * x)
    y_nb = rng.negative_binomial(theta, theta / (theta + mu_nb)).astype(float)
    negative_binomial = SuperGLM(family=NegativeBinomial(theta=theta), features={"x": Numeric()})
    negative_binomial.fit(X, y_nb)

    def nb_law(rows, phi):
        p = theta / (theta + rows.mu)
        return stats.nbinom.cdf(rows.y - 1, theta, p), stats.nbinom.cdf(rows.y, theta, p)

    w_gamma = rng.uniform(0.5, 3.0, n)
    mu_gamma = np.exp(1.0 + 0.3 * x)
    y_gamma = rng.gamma(4.0 * w_gamma, mu_gamma / (4.0 * w_gamma))
    gamma = SuperGLM(family=Gamma(), features={"x": Numeric()})
    gamma.fit(X, y_gamma, sample_weight=w_gamma)

    def gamma_law(rows, phi):
        shape = rows.weights / phi
        value = stats.gamma.cdf(rows.y, shape, scale=rows.mu / shape)
        return value, value

    return {
        "poisson_prior": (poisson, X_rate, y_rate, w_rate, poisson_law),
        "binomial": (binomial, X, y_bin, None, binomial_law),
        "negative_binomial": (negative_binomial, X, y_nb, None, nb_law),
        "gamma_prior": (gamma, X, y_gamma, w_gamma, gamma_law),
    }


@pytest.fixture(scope="module")
def bracket_cases():
    return _bracket_cases()


@pytest.mark.parametrize("case", ["poisson_prior", "binomial", "negative_binomial", "gamma_prior"])
def test_pit_lies_in_the_jump_of_the_fitted_law(bracket_cases, case):
    """``F(y - 1) <= pit <= F(y)`` on every row, ``F`` SciPy's law at the fitted mean and the
    row's prior weight; a continuous family's ``pit`` is ``F(y)``. Both are clipped to
    ``[1e-10, 1 - 1e-10]`` as the residuals are, and ``pit = Phi(quantile)`` adds a few
    roundings.

    Mutation check: reading the rows without their weights (``model.metrics(X, y, None,
    offset)`` in ``_residual_rows``) fails the Poisson rate and the prior-weighted gamma.
    """
    model, X, y, w, law = bracket_cases[case]
    rows = checks.glm_residual_rows(model, X, y, sample_weight=w, seed=3)
    phi = model.metrics(X, y, w).phi_likelihood
    low, high = (np.clip(bound, *CLIP) for bound in law(rows, phi))
    tolerance = 64 * U
    assert np.all(rows.pit >= low - tolerance)
    assert np.all(rows.pit <= high + tolerance)
    np.testing.assert_allclose(rows.pit, special.ndtr(rows.quantile), rtol=0, atol=tolerance)
    if w is not None and np.any(w == 0.0):
        assert rows.n_rows == np.count_nonzero(w)
        np.testing.assert_array_equal(rows.index, np.flatnonzero(w))


def test_transform_of_the_observed_response_is_its_pit(rate_model):
    """A replicate is scored exactly as the rows are: the rows' transform of their own
    response is their ``pit``, under prior weights with zero-weight rows and under expanded
    frequency weights.

    Mutation check: scoring the replicate at the figure's seed rather than the residuals'
    stream (``seed`` for ``observed_seed`` in ``_residual_rows``) fails both.
    """
    model, X, y, w, counts = rate_model
    rows = checks.glm_residual_rows(model, X, y, sample_weight=w, seed=9)
    np.testing.assert_array_equal(rows.transform(rows.y), rows.pit)

    frequency = SuperGLM(family="poisson", features={"x": Numeric()}, weight_semantics="frequency")
    copies = np.where(w > 0.8, 4.0, 1.0)
    frequency.fit(X, counts, sample_weight=copies)
    expanded = checks.glm_residual_rows(frequency, X, counts, sample_weight=copies, seed=9)
    assert expanded.expanded and expanded.complete
    np.testing.assert_array_equal(expanded.transform(expanded.y), expanded.pit)


# ── Level balance ─────────────────────────────────────────────────


@pytest.mark.pins_behaviour
def test_poisson_level_balance_matches_statsmodels():
    """Pins the score-equation identity: an unpenalised Poisson GLM with an intercept and a
    categorical's levels has every level's in-sample actual over expected equal to 1, with
    the weights in both totals. statsmodels' fit of the same model (counts with the weight as
    exposure) is the independent reference for each level's expected total.

    Mutation check: an expected total without the weights (``weights=mu`` in ``_table``)
    fails both.
    """
    sm = pytest.importorskip("statsmodels.api")
    X, y, w, counts = _rate_book(2_000, 21)
    model = SuperGLM(
        family="poisson",
        features={"x": Numeric(), "g": Categorical()},
        selection_penalty=0.0,
    )
    model.fit(X, y, sample_weight=w)
    table = checks.actual_expected_table(model, X, y, X["g"].to_numpy(), name="g", sample_weight=w)
    np.testing.assert_allclose(table.ratio, 1.0, rtol=1e-8)

    design = sm.add_constant(pd.get_dummies(X, columns=["g"], drop_first=True, dtype=float))
    reference = sm.GLM(counts, design, family=sm.families.Poisson(), exposure=w).fit(tol=1e-12)
    levels = X["g"].to_numpy()
    expected = [reference.fittedvalues[levels == level].sum() for level in table.label]
    np.testing.assert_allclose(table.expected, expected, rtol=1e-8)


# ── Global levels under the model ─────────────────────────────────


@pytest.fixture(scope="module")
def null_flags(rate_model):
    """400 response sets drawn from the fitted model on its own rows, each read by the checks
    at the fitted means: their known-parameter levels then hold exactly."""
    model, X, _, w, _ = rate_model
    mu = model.predict(X)
    rng = np.random.default_rng(400)
    pit, qq, by_mean, by_level, z = [], [], [], [], []
    for draw in range(400):
        counts = rng.poisson(w * mu).astype(float)
        y = np.where(w > 0.0, counts / np.where(w > 0.0, w, 1.0), 0.0)
        rows = checks.glm_residual_rows(model, X, y, sample_weight=w, seed=draw)
        pit.append(checks.pit_check(rows).flagged)
        qq.append(checks.qq_check(rows).flagged)
        groups = np.asarray(X["g"])[rows.index]
        fitted = checks.residual_bins(rows, rows.mu, name="mean")
        levels = checks.residual_bins(rows, groups, name="g")
        by_mean.append(fitted.outside)
        by_level.append(levels.outside)
        z.append(np.r_[fitted.mean / fitted.se, levels.mean / levels.se])
    return np.array(pit), np.array(qq), np.array(by_mean), np.array(by_level), np.concatenate(z)


@pytest.mark.slow
def test_pit_and_qq_flag_a_correct_model_at_their_level(null_flags):
    """Over 400 response sets from the model, each check flags 2% to 9% of them.

    Mutation check: the PIT band at the pointwise level (``level_alpha / 2.0`` for
    ``level_alpha / (2.0 * bins)`` in ``pit_check``) flags more than 30%.
    """
    pit, qq, _, _, _ = null_flags
    assert 0.02 <= pit.mean() <= 0.09, pit.mean()
    assert 0.02 <= qq.mean() <= 0.09, qq.mean()


@pytest.mark.slow
def test_residual_mean_bands_hold_their_level(null_flags):
    """Each group's weighted mean residual is ``N(0, se^2)`` exactly, ``se = sqrt(sum w^2) /
    sum w``: over 400 sets the 5,600 standardised means ``mean / se`` have variance 1 (to
    about 2%), at most ``alpha`` of the groups leave their band, and a set leaves somewhere 2% to
    9% of the time, by the predicted mean (10 bins) and by a categorical (4).

    Mutation check: the unweighted ``1 / sqrt(n)`` for ``se``, 9% narrow at these weights,
    gives a variance near 1.19 and fails.
    """
    _, _, by_mean, by_level, z = null_flags
    assert 0.92 < np.var(z) < 1.08, np.var(z)
    for outside, groups in ((by_mean, 10), (by_level, 4)):
        assert outside.sum() / (len(outside) * groups) <= 0.05
        assert 0.02 <= np.mean(outside > 0) <= 0.09, np.mean(outside > 0)


# ── Weights ───────────────────────────────────────────────────────


def test_frequency_weights_equal_duplicated_rows():
    """Integer frequency weights read as the duplicated rows they stand for, check by check.

    Mutation check: keeping weighted rows instead of expanding them (the fractional branch of
    ``_diagnostic_rows`` for integer weights) fails the residual rows and every check on them.
    """
    rng = np.random.default_rng(31)
    n = 150
    X = pd.DataFrame({"x": rng.uniform(0.0, 2.0, n), "g": rng.choice(np.array(["a", "b"]), n)})
    y = rng.poisson(np.exp(0.2 + 0.5 * X["x"].to_numpy())).astype(float)
    w = rng.integers(1, 4, n).astype(float)
    model = SuperGLM(
        family="poisson",
        features={"x": Numeric(), "g": Categorical()},
        weight_semantics="frequency",
    )
    model.fit(X, y, sample_weight=w)
    repeat = np.repeat(np.arange(n), w.astype(int))
    X_dup, y_dup = X.iloc[repeat].reset_index(drop=True), y[repeat]

    rows = checks.glm_residual_rows(model, X, y, sample_weight=w, seed=4)
    dup = checks.glm_residual_rows(model, X_dup, y_dup, seed=4)
    for name in ("y", "mu", "pit", "quantile"):
        np.testing.assert_array_equal(getattr(rows, name), getattr(dup, name))
    np.testing.assert_array_equal(rows.index, repeat)

    qq, qq_dup = checks.qq_check(rows), checks.qq_check(dup)
    np.testing.assert_array_equal(qq.observed, qq_dup.observed)
    assert qq.outside == qq_dup.outside
    np.testing.assert_array_equal(checks.pit_check(rows).counts, checks.pit_check(dup).counts)
    by, by_dup = (
        checks.residual_bins(r, np.asarray(frame["g"])[r.index], name="g")
        for r, frame in ((rows, X), (dup, X_dup))
    )
    np.testing.assert_array_equal(by.mean, by_dup.mean)

    table = checks.actual_expected_table(model, X, y, sample_weight=w)
    table_dup = checks.actual_expected_table(model, X_dup, y_dup)
    np.testing.assert_array_equal(table.weight, table_dup.weight)
    np.testing.assert_array_equal(table.actual, table_dup.actual)
    # Each total is a sum of the same terms in another order: a few roundings apart.
    np.testing.assert_allclose(table.expected, table_dup.expected, rtol=4 * n * U, atol=0)


def test_prior_weighted_garwood_reads_the_count_total(rate_model):
    """With a rate response and its weight as ``sample_weight``, a Poisson model's interval is
    Garwood's on ``A = sum w y``, the counts on their own scale, divided by ``E``.

    Mutation check: an actual total without the weights (``weights=y`` in ``_table``) fails.
    """
    model, X, y, w, counts = rate_model
    table = checks.actual_expected_table(model, X, y, X["g"].to_numpy(), name="g", sample_weight=w)
    levels = X["g"].to_numpy()
    by_level = np.array([counts[(levels == level) & (w > 0)].sum() for level in table.label])
    np.testing.assert_allclose(table.actual, by_level, rtol=8 * len(y) * U, atol=0)
    assert table.interval == "exact_poisson"
    a = 0.05 / len(table.label)
    np.testing.assert_allclose(
        table.lower * table.expected, stats.chi2.ppf(a / 2, 2 * table.actual) / 2, rtol=1e-10
    )
    np.testing.assert_allclose(
        table.upper * table.expected, stats.chi2.isf(a / 2, 2 * table.actual + 2) / 2, rtol=1e-10
    )


# ── The figure ────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def master_figures():
    return master_figure_arrays()


def test_plot_diagnostics_draws_from_the_payloads(master_figures):
    """The figure's Q-Q panel is ``qq_envelope`` and its calibration panel the actual over
    expected table in 20 bands of the predicted mean, value for value."""
    for name in ("poisson", "gamma_prior", "binomial", "poisson_large"):
        model, X, y, w, kwargs, arrays, _ = master_figures[name]
        rows = checks.glm_residual_rows(model, X, y, sample_weight=w, seed=kwargs["seed"])
        envelope = checks.qq_envelope(model, rows, n_sim=kwargs["n_sim"], seed=kwargs["seed"])
        assert envelope.subsampled == (name == "poisson_large")
        np.testing.assert_array_equal(
            arrays["qq_observed"], np.column_stack([envelope.theoretical, envelope.observed])
        )
        np.testing.assert_array_equal(
            arrays["qq_median"], np.column_stack([envelope.theoretical, envelope.median])
        )
        fig, ax = plt.subplots()
        fill = ax.fill_between(envelope.theoretical, envelope.lower, envelope.upper)
        np.testing.assert_array_equal(arrays["qq_fill"], fill.get_paths()[0].vertices)
        plt.close(fig)
        table = checks.actual_expected_table(model, X, y, sample_weight=w, n_bins=20)
        np.testing.assert_array_equal(
            arrays["calibration_points"],
            np.column_stack([table.center, table.actual / table.weight]),
        )
    assert envelope.n_points == 50_000 and envelope.n_sim == 4


# ── Null replicates ───────────────────────────────────────────────


def test_coefficient_draws_match_statsmodels_prediction_se():
    """Each replicate's linear predictor is drawn from ``N(eta_hat, x' V x)``: on new rows the
    draws' standard deviation is statsmodels' standard error of the linear predictor for the
    same unpenalised model, to Monte Carlo accuracy (4,000 draws: about 1.1% each).

    Mutation check: leaving the intercept out of the draws (zeros for ``delta[:, :1]`` in
    ``_coefficient_shifts``) fails it.
    """
    sm = pytest.importorskip("statsmodels.api")
    X, y, w, counts = _rate_book(2_000, 41)
    model = SuperGLM(
        family="poisson",
        features={"x": Numeric(), "g": Categorical()},
        selection_penalty=0.0,
    )
    model.fit(X, y, sample_weight=w)
    new, _, _, _ = _rate_book(60, 42)
    shifts = checks._coefficient_shifts(model, new, 4_000, np.random.default_rng(5))
    design = sm.add_constant(pd.get_dummies(X, columns=["g"], drop_first=True, dtype=float))
    reference = sm.GLM(counts, design, family=sm.families.Poisson(), exposure=w).fit(tol=1e-12)
    new_design = sm.add_constant(pd.get_dummies(new, columns=["g"], drop_first=True, dtype=float))
    se = reference.get_prediction(new_design, which="linear").se
    ratio = shifts.std(axis=0) / se
    assert np.max(np.abs(ratio - 1.0)) < 0.06, ratio
    assert abs(np.mean(ratio) - 1.0) < 0.02


def test_replicate_totals_follow_the_weighted_law():
    """A row of frequency weight ``w`` is ``w`` rows of its law, so its replicate total is
    ``Poisson(w mu)``: the grand total has mean and variance ``sum w mu`` over 400 replicates
    (the variance to about 7%).

    Mutation check: drawing a row's total as ``w`` times one unit-law response (the frequency
    contract in ``_simulate_total``) triples the variance and fails.
    """
    rng = np.random.default_rng(51)
    n = 300
    X = pd.DataFrame({"x": rng.uniform(0.0, 2.0, n)})
    w = rng.integers(1, 5, n).astype(float)
    y = rng.poisson(np.exp(0.1 + 0.4 * X["x"].to_numpy())).astype(float)
    model = SuperGLM(family="poisson", features={"x": Numeric()}, weight_semantics="frequency")
    model.fit(X, y, sample_weight=w)
    rows = checks.glm_residual_rows(model, X, y, sample_weight=w)
    replicates = checks.glm_null_replicates(
        model, X, rows, n_draws=400, seed=2, parameter_uncertainty=False
    )
    assert replicates.pit.shape == (400, rows.n_rows)
    np.testing.assert_allclose(replicates.totals, np.rint(replicates.totals), rtol=0, atol=1e-9)
    grand = replicates.totals.sum(axis=1)
    mean = float(np.sum(w * model.predict(X)))
    assert abs(grand.mean() - mean) < 4 * math.sqrt(mean / 400)
    assert 0.75 < grand.var(ddof=1) / mean < 1.25


def _barnard(levels, alpha=0.05):
    rank = math.floor(alpha * (len(levels) + 1))
    return np.sort(levels)[rank - 1]


def test_checks_read_barnards_level_from_replicates(rate_model):
    """With replicates each check's level is Barnard's: the ``floor(alpha (B + 1))``-th
    smallest replicate statistic, each statistic recomputed here from SciPy's laws.

    Mutation check: reading the level at ``alpha / 2`` in ``_simulated`` fails the PIT,
    residual and actual over expected levels.
    """
    model, X, y, w, _ = rate_model
    rows = checks.glm_residual_rows(model, X, y, sample_weight=w, seed=1)
    replicates = checks.glm_null_replicates(model, X, rows, n_draws=39, seed=8)
    n, bins = rows.n_rows, 20

    pit = checks.pit_check(rows, replicates=replicates)
    counts = np.stack([np.histogram(r, bins=bins, range=(0, 1))[0] for r in replicates.pit])
    tails = np.minimum(
        stats.binom.cdf(counts, n, 1 / bins), stats.binom.sf(counts - 1, n, 1 / bins)
    ).min(axis=1)
    assert pit.level["level_source"] == "simulated" and pit.level["n_draws"] == 39
    assert pit.level["local_level"] == pytest.approx(_barnard(tails), rel=1e-12, abs=0)

    qq = checks.qq_check(rows, replicates=replicates)
    order = np.sort(replicates.pit, axis=1)
    i = np.arange(1, n + 1)
    beta = stats.beta.cdf(order, i, n + 1 - i)
    ell = (2 * np.minimum(beta, 1 - beta)).min(axis=1)
    assert qq.level["local_level"] == pytest.approx(_barnard(ell), rel=1e-9, abs=0)

    weights = rows.weights
    groups = np.asarray(X["g"])[rows.index]
    labels, codes = np.unique(groups, return_inverse=True)
    resid = checks.residual_bins(rows, groups, name="g", replicates=replicates)
    sums = np.stack([np.bincount(codes, weights * special.ndtri(r)) for r in replicates.pit])
    total = np.bincount(codes, weights)
    se = np.sqrt(np.bincount(codes, weights**2)) / total
    largest = np.abs(sums / total / se).max(axis=1)
    assert resid.level["local_level"] == pytest.approx(
        _barnard(2 * stats.norm.sf(largest)), rel=1e-9, abs=0
    )

    table = checks.actual_expected_table(
        model, X, y, X["g"].to_numpy(), name="g", sample_weight=w, replicates=replicates
    )
    kept = w > 0
    level_codes = np.unique(np.asarray(X["g"])[kept], return_inverse=True)[1]
    simulated = np.rint(np.stack([np.bincount(level_codes, t[kept]) for t in replicates.totals]))
    exact = 2 * np.minimum(
        stats.poisson.sf(simulated - 1, table.expected),
        stats.poisson.cdf(simulated, table.expected),
    )
    assert table.level["local_level"] == pytest.approx(
        _barnard(np.minimum(exact, 1).min(axis=1)), rel=1e-9, abs=0
    )


def test_one_level_holds_over_several_tables(rate_model):
    """A band held over several tables together, as the editor holds actual over expected over
    the predicted mean and every input: the tables drawn at ``alpha`` over all their cells are
    the Bonferroni tables of that many cells, and with replicates the joint level is Barnard's
    over the least of each replicate's statistics across the tables.

    Mutation check: ignoring a given level (``_chosen`` returning the known level first) fails
    both.
    """
    model, X, y, w, _ = rate_model
    rows = checks.glm_residual_rows(model, X, y, sample_weight=w, seed=1)
    replicates = checks.glm_null_replicates(model, X, rows, n_draws=39, seed=8)
    by_level = X["g"].to_numpy()
    bands = checks.actual_expected_table(model, X, y, sample_weight=w, replicates=replicates)
    levels = checks.actual_expected_table(
        model, X, y, by_level, name="g", sample_weight=w, replicates=replicates
    )
    cells = len(bands.ratio) + len(levels.ratio)
    joint = np.minimum(bands.replicate_log_statistics, levels.replicate_log_statistics)
    level = _barnard(np.exp(joint))
    for by, name in ((None, None), (by_level, "g")):
        given = checks.actual_expected_table(
            model, X, y, by, name=name, sample_weight=w, local_level=0.05 / cells
        )
        a = 0.05 / cells
        np.testing.assert_allclose(
            given.lower * given.expected,
            stats.chi2.ppf(a / 2, 2 * given.actual) / 2,
            rtol=1e-10,
        )
        assert given.level["level_source"] == "given"
        simulated = checks.actual_expected_table(
            model, X, y, by, name=name, sample_weight=w, local_level=level
        )
        assert simulated.level["local_level"] == level
        excluded = (simulated.lower > 1.0) | (simulated.upper < 1.0)
        assert simulated.outside == np.count_nonzero(excluded)


# ── diagnostics_data ──────────────────────────────────────────────


def test_diagnostics_data_returns_each_check_as_json(rate_model):
    """Every kind is its builder's ``to_json()``, JSON with no NaN, naming the builder."""
    model, X, y, w, _ = rate_model
    calls = {
        "qq": {},
        "qq_envelope": {"n_sim": 5},
        "pit": {},
        "residuals_fitted": {},
        "residuals_by": {"covariate": "g"},
        "actual_expected": {"covariate": "x"},
    }
    for kind, kwargs in calls.items():
        payload = model.diagnostics_data(kind, X, y, sample_weight=w, **kwargs)
        json.dumps(payload, allow_nan=False)
        assert payload["check"] == kind
        assert payload["builder"] == checks.DIAGNOSTICS_KINDS[kind]
    assert (
        len(model.diagnostics_data("residuals_fitted", X, y, sample_weight=w)["groups"]["n"]) == 30
    )
    with pytest.raises(ValueError, match="kind must be one of"):
        model.diagnostics_data("worm", X, y)
    with pytest.raises(ValueError, match="reads no covariate"):
        model.diagnostics_data("qq", X, y, covariate="g")
    with pytest.raises(ValueError, match="needs covariate="):
        model.diagnostics_data("residuals_by", X, y, sample_weight=w)
    with pytest.raises(ValueError, match="not a column of X"):
        model.diagnostics_data("actual_expected", X, y, sample_weight=w, covariate="age")


def test_library_text_is_neutral():
    """The checks' docstrings and messages name no insurance quantity."""
    banned = re.compile(r"\b(claims?|polic(?:y|ies)|exposures?|premiums?|prices?|charged)\b", re.I)
    for module in (checks, intervals):
        text = pathlib.Path(module.__file__).read_text(encoding="utf-8")
        assert not banned.findall(text), (module.__name__, banned.findall(text))
    assert not banned.findall(SuperGLM.diagnostics_data.__doc__)
