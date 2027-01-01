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
from scipy import linalg, special, stats

import superglm
from superglm import Categorical, Numeric, Spline, SuperGLM
from superglm.distributions import Binomial, Gamma, NegativeBinomial
from superglm.inference import checks
from superglm.stats import intervals
from tests._beta_tail_oracle import lower_edge_z, mp
from tests._one_system import one_system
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
def test_pit_qq_and_residual_mean_bands_hold_their_level(null_flags):
    """Over 400 response sets from the model, PIT and Q-Q each flag 2% to 9% of them.

    Each group's weighted mean residual is ``N(0, se^2)`` exactly, ``se = sqrt(sum w^2) /
    sum w``: over 400 sets the 5,600 standardised means ``mean / se`` have variance 1 (to
    about 2%), at most ``alpha`` of the groups leave their band, and a set leaves somewhere 2% to
    9% of the time, by the predicted mean (10 bins) and by a categorical (4).

    Mutation checks: the PIT band at the pointwise level (``level_alpha / 2.0`` for
    ``level_alpha / (2.0 * bins)`` in ``pit_check``) flags more than 30%; the unweighted
    ``1 / sqrt(n)`` for ``se``, 9% narrow at these weights, gives a variance near 1.19.
    """
    pit, qq, by_mean, by_level, z = null_flags
    assert 0.02 <= pit.mean() <= 0.09, pit.mean()
    assert 0.02 <= qq.mean() <= 0.09, qq.mean()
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


# ── Review round 1 (#826) ─────────────────────────────────────────


def _unpenalised(family, X, y, *, sample_weight=None, **kwargs):
    model = SuperGLM(family=family, features={"x": Numeric()}, selection_penalty=0.0, **kwargs)
    model.fit(X, np.asarray(y, dtype=float), sample_weight=sample_weight)
    return model


def test_coefficient_draws_do_not_depend_on_units():
    """A predictor in other units carries the same uncertainty: the root is taken of the
    covariance equilibrated by powers of two, so no direction is cut as null for its units. The
    contrast between rows at -1 and +1 has the least-squares standard deviation ``2 sigma /
    sqrt(sum (s - s_bar)^2) = 0.20203`` at ``x = s`` and at ``x = 1e8 s``, to Monte Carlo
    accuracy (4,000 draws: about 1.1%).

    Mutation check: the principal root of the raw block (no equilibration in
    ``_covariance_draws``) cuts the slope at ``x = 1e8 s``, standard deviation 0.
    """
    s = np.tile([-1.0, 1.0], 50)
    y = 2.0 + s + np.tile([1.0, 1.0, -1.0, -1.0], 25)
    # The residuals tile([1, 1, -1, -1]) are orthogonal to 1 and s: Pearson's phi is 100 / 98.
    reference = 2.0 * math.sqrt(100.0 / 98.0) / 10.0
    for scale in (1.0, 1e8):
        model = _unpenalised("gaussian", pd.DataFrame({"x": scale * s}), y)
        ends = pd.DataFrame({"x": scale * np.array([-1.0, 1.0])})
        shifts = checks._coefficient_shifts(model, ends, 4_000, np.random.default_rng(3))
        assert np.std(shifts[:, 1] - shifts[:, 0]) == pytest.approx(reference, rel=0.05, abs=0)


def test_replicates_draw_around_the_unclipped_predictor():
    """A held-out row far past the data has the fitted logit ``138.63``, which the working clip
    stores as 20. A replicate adds its coefficient draw to the unclipped predictor before it
    reads the mean: the logit's standard error is ``sqrt(0.15625 (1 + 100^2)) = 39.5``, so a
    draw falls below 0 about twice in 10,000 and the row's success fraction over 1,000
    replicates is above 0.99.

    Mutation check: drawing around the stabilised predictor (``metrics.eta`` for ``raw_eta`` in
    ``_residual_rows``) gives 0.70.
    """
    x = np.repeat([-1.0, 1.0], 20)
    y = np.r_[np.ones(4), np.zeros(16), np.ones(16), np.zeros(4)]
    model = _unpenalised(Binomial(), pd.DataFrame({"x": x}), y)
    far = pd.DataFrame({"x": [100.0]})
    rows = checks.glm_residual_rows(model, far, np.array([1.0]))
    replicates = checks.glm_null_replicates(model, far, rows, n_draws=1_000, seed=8)
    assert replicates.totals.mean() > 0.99


@pytest.fixture(scope="module")
def structured_model():
    """A 300-level random effect on the structured backend, whose full block is refused."""
    g = np.tile(np.arange(300).astype(str), 5)
    rng = np.random.default_rng(5)
    x = rng.normal(size=1_500)
    y = 0.2 * x + rng.normal(size=1_500)
    X = pd.DataFrame({"x": x, "g": g})
    model = SuperGLM(
        family="gaussian",
        features={
            "x": Numeric(),
            "g": superglm.RandomEffect(lambda_policy=superglm.LambdaPolicy.fixed(2)),
        },
        selection_penalty=0.0,
    )
    model.fit_reml(X, y)
    return model, X, y


def test_structured_covariance_is_drawn_through_its_products(structured_model):
    """The replicates of a structured fit run without its full covariance block: ``C^{1/2} z``
    is Lanczos' approximation from the equilibrated covariance's products, which equals the dense
    principal root of the same matrix (formed here from 302 products) to ``1e-10`` of each draw.

    Mutation check: one Lanczos step (``_LANCZOS_STEPS = 1``) misses the root by more than 10%.
    """
    from superglm._weight_units import coefficient_covariance

    model, X, y = structured_model
    rows = checks.glm_residual_rows(model, X.iloc[:2], y[:2])
    replicates = checks.glm_null_replicates(model, X.iloc[:2], rows, n_draws=2)
    assert replicates.parameter_uncertainty and replicates.quantile.shape == (2, 2)

    covariance = coefficient_covariance(model._fit_inference_info["XtWX_inv_aug"], model.result)
    assert covariance.backend == "structured"
    with pytest.raises(RuntimeError, match="Refusing to materialize"):
        np.asarray(covariance)
    width = covariance.shape[0]
    dense = covariance.solve(np.eye(width))
    e = checks._root_exponents(covariance.selected_diagonal(np.arange(width)), 0)
    values, vectors = np.linalg.eigh(np.ldexp((dense + dense.T) / 2.0, -e[:, None] - e[None, :]))
    root = (vectors * np.sqrt(np.maximum(values, 0.0))) @ vectors.T
    z = np.random.default_rng(2).standard_normal((8, width))
    reference = np.ldexp(z @ root, e)
    gap = np.linalg.norm(checks._covariance_draws(covariance, z) - reference, axis=1)
    assert np.all(gap <= 1e-10 * np.linalg.norm(reference, axis=1)), gap


def test_structured_draws_cross_their_lanczos_blocks(structured_model):
    """``_covariance_draws`` runs Lanczos over blocks of ``_LANCZOS_BLOCK`` draws; 40 draws cross
    two block boundaries and end in a partial block, and every draw still equals the dense
    principal root of the equilibrated covariance to ``1e-10`` of its size.

    Mutation check: ``stop = start + _LANCZOS_BLOCK - 1`` leaves one row of each block unwritten,
    and the gap at those rows fails.
    """
    from superglm._weight_units import coefficient_covariance

    model, _, _ = structured_model
    covariance = coefficient_covariance(model._fit_inference_info["XtWX_inv_aug"], model.result)
    width = covariance.shape[0]
    dense = covariance.solve(np.eye(width))
    e = checks._root_exponents(covariance.selected_diagonal(np.arange(width)), 0)
    values, vectors = np.linalg.eigh(np.ldexp((dense + dense.T) / 2.0, -e[:, None] - e[None, :]))
    root = (vectors * np.sqrt(np.maximum(values, 0.0))) @ vectors.T
    count = 2 * checks._LANCZOS_BLOCK + 8
    z = np.random.default_rng(3).standard_normal((count, width))
    draws = checks._covariance_draws(
        covariance, z
    )  # before the reference, so no freed buffer holds it
    reference = np.ldexp(z @ root, e)
    gap = np.linalg.norm(draws - reference, axis=1)
    assert np.all(gap <= 1e-10 * np.linalg.norm(reference, axis=1)), gap


def test_gaussian_expected_totals_may_be_zero_or_negative():
    """A Gaussian model's expected total may be 0 or negative. Where every prediction is 0 the
    ratios are undefined, ``None`` in JSON, and ``plot_diagnostics`` draws its calibration point
    at the predicted and actual means, as master's figure did; Codex's fit, predictions -1 and
    1, draws too. Shifted by -2, the interval is ``ratio -/+ z sd / |E|`` with ``sd^2 = n phi``
    at the density's ``phi``: ``lower <= upper``.

    Mutation check: ``z sd / expected`` without the absolute value flips the shifted interval,
    and the overall ratio as a plain division raises ZeroDivisionError.
    """
    X = pd.DataFrame({"x": np.tile([-1.0, 1.0], 10)})
    y = np.tile([-1.0, 1.0, 1.0, -1.0], 5)
    zero = _unpenalised("gaussian", X, y)
    payload = json.loads(json.dumps(checks.actual_expected_table(zero, X, y).to_json()))
    assert payload["overall"]["ratio"] is None and payload["groups"]["ratio"] == [None]
    fig = zero.plot_diagnostics(X, y)
    np.testing.assert_array_equal(fig.axes[1].collections[0].get_offsets(), [[0.0, 0.0]])
    plt.close(fig)
    codex = _unpenalised("gaussian", pd.DataFrame({"x": [-1.0, -1.0, 1.0, 1.0]}), [-2, 0, 0, 2.0])
    plt.close(codex.plot_diagnostics(pd.DataFrame({"x": [-1.0, -1.0, 1.0, 1.0]}), [-2, 0, 0, 2.0]))

    shifted = _unpenalised("gaussian", X, y - 2.0)
    table = checks.actual_expected_table(shifted, X, y - 2.0)
    phi = np.mean((y - 2.0 - shifted.predict(X)) ** 2)
    half_width = stats.norm.isf(0.025) * math.sqrt(20.0 * phi) / 40.0
    np.testing.assert_allclose(table.lower, 1.0 - half_width, rtol=1e-9)
    np.testing.assert_allclose(table.upper, 1.0 + half_width, rtol=1e-9)
    assert table.interval == "normal"


def test_a_model_that_fits_exactly_reads_no_discrepancy_as_calm():
    """A Gaussian fit of a constant response has dispersion 0, so every group's total has no
    spread. Its matching totals read as calm, with and without null replicates, rather than as
    NaN or a refusal (Codex's case on #826: 20 rows, ``x = 0``, ``y = 1``); a total that differs
    from its prediction at zero spread is flagged.

    Mutation check: plain ``diff / sd`` gives NaN statistics and ``monte_carlo_level`` raises.
    """
    X = pd.DataFrame({"x": np.zeros(20)})
    y = np.ones(20)
    model = _unpenalised("gaussian", X, y)
    table = checks.actual_expected_table(model, X, y)
    assert not table.flagged and table.outside == 0
    rows = checks.glm_residual_rows(model, X, y)
    reps = checks.glm_null_replicates(model, X, rows, n_draws=19, parameter_uncertainty=False)
    with_reps = checks.actual_expected_table(model, X, y, replicates=reps)
    assert not with_reps.flagged and with_reps.outside == 0
    shifted = checks.actual_expected_table(model, X, y + 1.0)
    assert shifted.flagged


def test_a_gamma_fit_without_dispersion_replicates_its_means():
    """A Gamma fit of a constant response has dispersion 0, so its law is the point mass at each
    mean and every null replicate equals the means. Responses of twice the means are then flagged
    (Codex's case on #826: 20 rows, ``x = 0``, ``y = 1``, 99 replicates without parameter
    uncertainty).

    Mutation check: drawing ``rng.gamma`` at shape ``w / 0`` gives NaN totals, which read as
    extreme replicates, so the doubled responses are not flagged.
    """
    X = pd.DataFrame({"x": np.zeros(20)})
    y = np.ones(20)
    model = _unpenalised("gamma", X, y)
    rows = checks.glm_residual_rows(model, X, y)
    reps = checks.glm_null_replicates(model, X, rows, n_draws=99, parameter_uncertainty=False)
    np.testing.assert_array_equal(reps.totals, np.broadcast_to(rows.mu, reps.totals.shape))
    assert not checks.actual_expected_table(model, X, y, replicates=reps).flagged
    assert checks.actual_expected_table(model, X, 2.0 * y, replicates=reps).flagged


def test_an_observation_tied_with_every_replicate_is_not_extreme():
    """Barnard's rule: a statistic tied with the level is not beyond it. A held-out Poisson row
    at offset -15 has mean ``3e-7``, so every replicate draws the observed 0 and, scored by the
    rows' own transform, the observed residual. Neither the Q-Q check nor the one-group residual
    mean flags.

    Mutation check: deciding the Q-Q points by the band's inverted edges on the normal scale
    (``(z < lower) | (z > upper)``, the rule before this fix) flags the tie; scoring replicates as
    ``ndtri(pit)`` in ``residual_bins`` flags the residual mean.
    """
    X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 20)})
    model = SuperGLM(family="poisson", features={"x": Numeric()})
    model.fit(X, np.tile([0.0, 1.0, 2.0, 1.0], 5))
    first = X.iloc[:1]
    rows = checks.glm_residual_rows(model, first, [0.0], offset=[-15.0], seed=24)
    replicates = checks.glm_null_replicates(
        model, first, rows, n_draws=19, parameter_uncertainty=False
    )
    np.testing.assert_array_equal(replicates.pit, np.repeat(rows.pit[None], 19, 0))
    assert not checks.qq_check(rows, replicates=replicates).flagged
    assert not checks.residual_bins(rows, ["a"], name="g", replicates=replicates).flagged


def _rare_binomial():
    X = pd.DataFrame({"x": np.zeros(100)})
    return _unpenalised(Binomial(), X, np.r_[np.ones(10), np.zeros(90)])


def test_one_row_with_an_event_of_one_in_ten_does_not_flag():
    """A single Bernoulli row at ``p = 0.1`` with ``y = 1`` is not falsely flagged at 5%.

    Without replicates the table uses exact Clopper-Pearson limits (``binomial_or_normal``);
    with 99 replicates it uses Barnard's Monte Carlo level on ``normal_approximation`` and
    stays calm. Mutation check: a plain normal interval flags ``y = 1``; labelling every
    normal interval ``"normal"`` fails the interval check.
    """
    model = _rare_binomial()
    one = pd.DataFrame({"x": [0.0]})
    table = checks.actual_expected_table(model, one, [1.0])
    assert not table.flagged and table.interval == "binomial_or_normal"
    rows = checks.glm_residual_rows(model, one, [1.0])
    replicates = checks.glm_null_replicates(
        model, one, rows, n_draws=99, seed=3, parameter_uncertainty=False
    )
    held = checks.actual_expected_table(model, one, [1.0], replicates=replicates)
    assert not held.flagged and held.interval == "normal_approximation"


def test_a_total_that_is_not_a_poisson_count_is_not_called_exact():
    """Under frequency weights a row of weight 10.5 is no whole number of copies, and its total
    ``10.5 y`` no Poisson count: its interval is ``normal_approximation``. Ten whole copies are
    ``exact_poisson``, and so is a prior-weighted rate whose ``w y`` is a count.

    Mutation check: calling every Poisson total a count (``_poisson_counts`` returning the
    family test alone) fails the first.
    """
    X = pd.DataFrame({"x": np.zeros(40)})
    counts = np.tile([0.0, 1.0, 2.0, 1.0], 10)
    one = pd.DataFrame({"x": [0.0]})
    frequency = _unpenalised("poisson", X, counts, weight_semantics="frequency")
    with pytest.warns(UserWarning, match="non-integral sample_weight"):
        fractional = checks.actual_expected_table(frequency, one, [0.0], sample_weight=[10.5])
    assert fractional.interval == "normal_approximation"
    whole = checks.actual_expected_table(frequency, one, [0.0], sample_weight=[10.0])
    assert whole.interval == "exact_poisson"
    prior = _unpenalised("poisson", X, counts)
    rate = checks.actual_expected_table(prior, one, [2.0 / 10.5], sample_weight=[10.5])
    assert rate.interval == "exact_poisson"


def test_estimated_dispersion_is_drawn_from_its_scaled_chi_square():
    """Under the reference prior a Gaussian model's ``phi`` given the data is ``phi_hat nu /
    chi2_nu``, ``nu = n - edf``: at 8 rows and 2 coefficients ``nu = 6``, so the ratios follow
    ``InvGamma(3, scale=3)`` (Kolmogorov-Smirnov over 4,000 draws). A Poisson model's
    dispersion is known and is not drawn.

    Mutation check: ``nu = n`` (8) fails the test of the law.
    """
    X = pd.DataFrame({"x": np.tile([-1.0, 1.0], 4)})
    gaussian = _unpenalised("gaussian", X, np.random.default_rng(4).standard_normal(8))
    ratios = checks._dispersion_ratios(gaussian, 4_000, np.random.default_rng(6))
    assert stats.kstest(ratios, stats.invgamma(3.0, scale=3.0).cdf).pvalue > 1e-3
    rows = checks.glm_residual_rows(gaussian, X, np.zeros(8))
    assert checks.glm_null_replicates(gaussian, X, rows, n_draws=3).dispersion_drawn
    poisson = _unpenalised("poisson", X, np.tile([0.0, 1.0, 2.0, 1.0], 2))
    rows = checks.glm_residual_rows(poisson, X, np.ones(8))
    assert not checks.glm_null_replicates(poisson, X, rows, n_draws=3).dispersion_drawn


@pytest.mark.slow
@one_system
def test_held_out_gaussian_checks_hold_their_level_with_estimated_dispersion():
    """Eight fitted rows, 400 held out, both standard normal: the replicates carry the
    dispersion's uncertainty, and the PIT check flags 2% to 9% of 200 such books at 5% (39
    replicates each; measured 4.5% over 400).

    Mutation check: holding the dispersion at its estimate (``_dispersion_ratios`` returning
    ``None``) flags about 17%.
    """
    X = pd.DataFrame({"x": np.tile([-1.0, 1.0], 4)})
    held = pd.DataFrame({"x": np.tile([-1.0, 1.0], 200)})
    rng = np.random.default_rng(1263)
    flags = []
    for book in range(200):
        model = _unpenalised("gaussian", X, rng.standard_normal(8))
        y = rng.standard_normal(400)
        rows = checks.glm_residual_rows(model, held, y)
        replicates = checks.glm_null_replicates(model, held, rows, n_draws=39, seed=book)
        flags.append(checks.pit_check(rows, n_bins=8, replicates=replicates).flagged)
    assert 0.02 <= np.mean(flags) <= 0.09, np.mean(flags)


def test_replicate_residuals_and_totals_read_one_response_set(monkeypatch):
    """At each replicate index the residuals and the totals come from one set of responses: a
    Gaussian one-group residual mean and actual over expected are then the same statistic, and
    their replicate statistics agree (correlation above 0.999, against 0.015 for two sets).
    Under integer frequency weights whose expansion is capped, the copies left out are drawn as
    well: the grand total keeps the Poisson law ``Poisson(sum w mu)`` (400 replicates).

    Mutation check: drawing the totals from their own stream fails the correlation; leaving out
    the copies the cap dropped fails the mean.
    """
    X = pd.DataFrame({"x": np.arange(20.0)})
    y = 10.0 + np.tile([1.0, -1.0, -1.0, 1.0], 5)
    model = _unpenalised("gaussian", X, y)
    rows = checks.glm_residual_rows(model, X, y)
    replicates = checks.glm_null_replicates(
        model, X, rows, n_draws=999, parameter_uncertainty=False
    )
    group = np.full(20, "all")
    means = checks.residual_bins(rows, group, name="g", replicates=replicates)
    totals = checks.actual_expected_table(model, X, y, group, name="g", replicates=replicates)
    assert (
        np.corrcoef(means.replicate_log_statistics, totals.replicate_log_statistics)[0, 1] > 0.999
    )

    monkeypatch.setattr(checks, "_FREQUENCY_EXPANSION_CAP", 300)
    rng = np.random.default_rng(51)
    frame = pd.DataFrame({"x": rng.uniform(0.0, 2.0, 300)})
    w = rng.integers(1, 5, 300).astype(float)
    counts = rng.poisson(np.exp(0.1 + 0.4 * frame["x"].to_numpy())).astype(float)
    frequency = _unpenalised("poisson", frame, counts, weight_semantics="frequency")
    capped = checks.glm_residual_rows(frequency, frame, counts, sample_weight=w)
    assert not capped.complete
    grand = checks.glm_null_replicates(
        frequency, frame, capped, n_draws=400, seed=2, parameter_uncertainty=False
    ).totals.sum(axis=1)
    mean = float(np.sum(w * frequency.predict(frame)))
    assert abs(grand.mean() - mean) < 4 * math.sqrt(mean / 400)
    assert 0.75 < grand.var(ddof=1) / mean < 1.25


def _counting_model():
    X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 20)})
    model = SuperGLM(family="poisson", features={"x": Numeric()})
    model.fit(X, np.tile([0.0, 1.0, 2.0, 1.0], 5))
    return model, X


def test_the_pit_band_holds_exactly_the_counts_that_do_not_flag():
    """One held-out row, 20 bins, 19 replicates: every replicate's statistic is the tail of one
    row in one bin, so Barnard's level is that tail and the observed count of 1 does not flag.
    The band is drawn from the same log level as the decision, so it holds that count.

    Mutation check: drawing the band at ``exp`` of the log level (``cut=level.value`` without
    ``log``) leaves the band at 0 and the count of 1 outside it while unflagged.
    """
    model, X = _counting_model()
    rows = checks.glm_residual_rows(model, X.iloc[:1], [1.0])
    replicates = checks.glm_null_replicates(
        model, X.iloc[:1], rows, n_draws=19, parameter_uncertainty=False
    )
    pit = checks.pit_check(rows, replicates=replicates)
    inside = (pit.counts >= pit.band_lower) & (pit.counts <= pit.band_upper)
    assert pit.outside == np.count_nonzero(~inside) == 0


def _log_poisson_tail_at_least(n, x):
    """``log P(X >= n)`` for ``X ~ Poisson(x)``, the regularised lower gamma ``P(n, x)``, from
    the Poisson terms in logs."""
    k = np.arange(n, n + 4_000, dtype=float)
    return special.logsumexp(k * math.log(x) - special.gammaln(k + 1.0)) - x


def _log_poisson_tail_at_most(n, x):
    """``log P(X <= n)`` for ``X ~ Poisson(x)``, the regularised upper gamma ``Q(n + 1, x)``."""
    k = np.arange(0.0, n + 1.0)
    return special.logsumexp(k * math.log(x) - special.gammaln(k + 1.0)) - x


def test_poisson_intervals_hold_every_accepted_level():
    """Garwood's interval at every level the checks accept. Level 0 excludes nothing; level 1
    meets the medians of ``Gamma(A)`` and ``Gamma(A + 1)``; a level of ``exp(-1000)``, below
    float64's range, has limits whose Poisson tails are ``exp(-1000) / 2``, checked here from
    the Poisson terms in logs to ``1e-9`` (``A = 500``).

    Mutation check: the deep level read through its value (``garwood_interval(actual,
    level.value)`` for every level) raises at ``exp(-1000)``, 0 and 1.
    """
    X = pd.DataFrame({"x": np.zeros(40)})
    model = _unpenalised("poisson", X, np.tile([0.0, 1.0, 2.0, 1.0], 10))
    held = pd.DataFrame({"x": np.zeros(500)})
    y, group = np.ones(500), np.full(500, "all")

    def limits(level, log=False):
        table = checks.actual_expected_table(
            model, held, y, group, name="g", local_level=level, log=log
        )
        return table.lower[0] * table.expected[0], table.upper[0] * table.expected[0]

    assert limits(0.0) == (0.0, math.inf)
    low, high = limits(1.0)
    assert low == pytest.approx(stats.gamma.median(500.0), rel=1e-12, abs=0)
    assert high == pytest.approx(stats.gamma.median(501.0), rel=1e-12, abs=0)
    low, high = limits(-1000.0, log=True)
    target = -1000.0 - math.log(2.0)
    assert _log_poisson_tail_at_least(500, low) == pytest.approx(target, rel=1e-9, abs=0)
    assert _log_poisson_tail_at_most(500, high) == pytest.approx(target, rel=1e-9, abs=0)


def test_residual_means_do_not_depend_on_the_weights_unit():
    """Five identical weights at 1, ``1e180`` and ``1e-200``: the refitted predictions and
    quantile residuals agree, and so does the one-group mean's standard error ``1 / sqrt(5)``
    and its statistic; the weights are scaled by a power of two within their group before they
    are squared.

    Mutation check: squaring the unscaled weights gives an infinite and a zero standard error.
    """
    X = pd.DataFrame({"x": [-2.0, -1.0, 0.0, 1.0, 2.0]})
    y = np.array([3.0, 1.0, 2.0, 4.0, 5.0])
    statistics = []
    for unit in (1.0, 1e180, 1e-200):
        w = np.full(5, unit)
        model = _unpenalised("gaussian", X, y, sample_weight=w)
        rows = checks.glm_residual_rows(model, X, y, sample_weight=w)
        group = checks.residual_bins(rows, ["a"] * 5, name="g")
        assert group.se[0] == pytest.approx(1.0 / math.sqrt(5.0), rel=8 * U, abs=0)
        statistics.append(group.statistic)
    np.testing.assert_allclose(statistics, statistics[0], rtol=1e-9)


def test_nullable_missing_labels_form_their_own_group():
    """A pandas nullable string column's ``pd.NA`` is a missing value, read as its own group by
    ``residual_bins`` and by ``diagnostics_data``; its comparisons give NA, not a truth value.

    Mutation check: testing ``value != value`` raises ``boolean value of NA is ambiguous``.
    """
    model, X = _counting_model()
    y = np.tile([0.0, 1.0, 2.0, 1.0], 5)
    rows = checks.glm_residual_rows(model, X, y)
    column = pd.array(["a", pd.NA] * 10, dtype="string")
    groups = checks.residual_bins(rows, column, name="g")
    assert groups.label == ["a", "(missing)"] and list(groups.n) == [10, 10]
    payload = model.diagnostics_data("residuals_by", X.assign(g=column), y, covariate="g")
    assert payload["groups"]["label"] == ["a", "(missing)"]


def test_a_held_out_row_40_sds_out_leaves_a_band_at_a_replicate_level():
    """The reported case: a Gaussian fitted on 40 rows and read on 1,000 held-out rows, one of
    them 40 standard deviations above its mean. The replicates carry the fit's own noise, and
    their level is far below the known-parameter one (about ``1.7e-32``), so the band's top edge
    lies near 12.4. The row's residual is its standardised distance, out to the farthest float64
    holds (38.47), above that edge, and the check flags it.

    Demonstration: at f16f470f5 the residual stopped at ``Phi^-1(1 - 1e-10)`` = 6.36, inside the
    band, and nothing was flagged. Mutation check: clipping the residuals again does the same.
    """
    rng = np.random.default_rng(7)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 40)})
    model = SuperGLM(family="gaussian", features={"x": Numeric()})
    model.fit(X, 1.0 + 2.0 * X["x"].to_numpy() + rng.normal(0.0, 1.0, 40))
    held = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 1000)})
    y = 1.0 + 2.0 * held["x"].to_numpy() + rng.normal(0.0, 1.0, 1000)
    y[0] = model.predict(held.iloc[:1])[0] + 40.0 * math.sqrt(model.result.phi)
    rows = checks.glm_residual_rows(model, held, y)
    replicates = checks.glm_null_replicates(model, held, rows, n_draws=99, seed=7)
    qq = checks.qq_check(rows, replicates=replicates).to_json()
    metrics = model.metrics(held, y)
    distance = (y[0] - metrics._mu[0]) / math.sqrt(metrics.phi_likelihood)
    reach = -special.ndtri(2.0**-1074)
    assert rows.quantile[0] == pytest.approx(min(distance, reach), rel=1e-12) and distance > 39.0
    assert qq["local_level"] < 1e-20
    top = int(np.flatnonzero(np.asarray(qq["index"]) == rows.n_rows - 1)[0])
    assert qq["observed"][top] == rows.quantile[0] > qq["band_upper"][top]
    assert (qq["outside"], qq["flagged"]) == (1, True)


def test_a_qq_reads_the_upper_tail_of_a_residual_whose_pit_rounds_to_one():
    """A Gaussian fit to 1,000 rows, read with one row 9.5 standard deviations above its mean, at
    a given local level of ``1e-30``. The row's residual is drawn there, and its ``pit``,
    ``1 - 1.1e-21``, rounds to 1, but its upper tail is read from the residual: the top order
    statistic's two-sided tail, ``2 (1 - (1 - s)^n)`` at ``s = Phi(-9.5)``, read to 60 digits, is
    about ``2e-18``, above the level, so it stays inside the band.

    Demonstration: at f16f470f5 the residual stopped at 6.36. Mutation check: reading the upper
    tails from ``pit`` alone reads that tail as 0 and flags the row.
    """
    n, level = 1_000, 1e-30
    rng = np.random.default_rng(5)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n)})
    y = 1.0 + 2.0 * X["x"].to_numpy() + rng.normal(0.0, 1.0, n)
    model = SuperGLM(family="gaussian", features={"x": Numeric()})
    model.fit(X, y)
    metrics = model.metrics(X, y)
    far = y.copy()
    far[0] = metrics._mu[0] + 9.5 * math.sqrt(metrics.phi_likelihood)
    rows = checks.glm_residual_rows(model, X, far)
    assert rows.quantile[0] == pytest.approx(9.5, rel=1e-12) and rows.pit[0] == 1.0
    with mp.workdps(60):
        tail = -2 * mp.expm1(n * mp.log1p(-mp.ncdf(-mp.mpf(float(rows.quantile[0])))))
    assert tail > 1e6 * level
    qq = checks.qq_check(rows, local_level=level).to_json()
    assert (qq["outside"], qq["flagged"]) == (0, False)


@pytest.mark.parametrize("log_tail", [-720.0, -740.0])
def test_a_qq_reads_the_lower_tail_of_a_residual_whose_pit_underflows(log_tail):
    """One held-out Gaussian row whose lower tail ``Phi(z)`` is ``exp(log_tail)``, read at a
    given log level ``log_tail - 1``. ``ndtr`` rounds that tail to 0. With one row the order
    statistic is uniform, so its two-sided tail is ``2 Phi(z)``, above the level: the row lies
    inside its band's lower edge and stays inside, as its mirror image above the mean does.

    Demonstration: at 3205a31ff the lower tail was read as ``2**-1074``, and the row was flagged
    while its mirror image was not. Mutation check: reading ``pit`` as ``2**-1074`` where
    ``ndtr`` rounds to 0, and the lower tail as its log, does the same.
    """
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x": rng.normal(size=100)})
    y = rng.normal(size=100)
    model = SuperGLM(family="gaussian", features={"x": Numeric()}).fit(X, y)
    metrics = model.metrics(X, y)
    mean, sd = metrics._mu[0], math.sqrt(metrics.phi_likelihood)
    z = -special.ndtri_exp(log_tail)
    level = log_tail - 1.0
    assert math.log(2.0) + log_tail > level and special.ndtr(-z) == 0.0
    for sign in (-1.0, 1.0):
        rows = checks.glm_residual_rows(model, X.iloc[:1], [mean + sign * z * sd])
        assert rows.quantile[0] == pytest.approx(sign * z, rel=1e-9)
        qq = checks.qq_check(rows, local_level=level, log=True).to_json()
        assert qq["band_lower"][0] < rows.quantile[0] < qq["band_upper"][0]
        assert (qq["outside"], qq["flagged"]) == (0, False)


def test_held_binomial_rows_are_scored_from_the_likelihood_tail():
    """A binomial row at offset 35 with response 0 is past the working clip, and its residual
    reads the likelihood's tail at the unclipped predictor: a draw on ``[0, 1 - p]``, with
    ``log(1 - p)`` SciPy's ``log_expit(-eta)``, so ``pit`` lies below ``1 - p``, past the old
    ``1e-10`` floor. The rows' transform reads it the same way, so ``transform(y)`` is ``pit``, and
    a frequency weight of 2 reads as the duplicated rows do.

    Demonstration: at f16f470f5 ``pit`` stopped at the ``1e-10`` floor. Mutation check: scoring
    the transform at the clipped mean (``_held`` set to ``None`` in ``_quantile_transform``)
    gives ``2.3e-8``.
    """
    X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 20)})
    model = SuperGLM(family=Binomial(), features={"x": Numeric()}, weight_semantics="frequency")
    model.fit(X, np.tile([0.0, 1.0], 10), sample_weight=np.ones(20))
    first = X.iloc[:1]
    rows = checks.glm_residual_rows(model, first, [0.0], offset=[35.0])
    non_event = math.exp(special.log_expit(-float(rows._input_eta[0])))
    assert 0.0 < rows.pit[0] <= non_event * (1.0 + 64 * U) and non_event < 1e-14
    np.testing.assert_array_equal(rows.transform(rows.y), rows.pit)
    weighted = checks.glm_residual_rows(model, first, [0.0], sample_weight=[2.0], offset=[35.0])
    duplicated = checks.glm_residual_rows(
        model, pd.concat([first, first]), [0.0, 0.0], offset=[35.0, 35.0]
    )
    np.testing.assert_array_equal(weighted.pit, duplicated.pit)


def test_stale_inference_gives_plug_in_replicates_and_says_so():
    """Editing a coefficient leaves the fit's covariance describing coefficients the model no
    longer has (its summary reports ``inference_stale``). The replicates then keep the edited
    model's parameters, and the payloads say so.

    Mutation check: ignoring ``_editor_inference_stale`` draws from the old covariance.
    """
    from superglm import PSpline
    from superglm.editor import edit

    x = np.linspace(0.0, 1.0, 160)
    X = pd.DataFrame({"x": x})
    y = x + 0.25 * np.sin(4 * np.pi * x)
    model = SuperGLM(
        family="gaussian",
        features={"x": PSpline(n_knots=9)},
        selection_penalty=0.0,
        spline_penalty=0.1,
    )
    model.fit(X, y)
    session = edit(model)
    session.select_x("x", 0.3, 0.5).shift("x", 0.35)
    edited = session.to_model()
    rows = checks.glm_residual_rows(edited, X, y)
    replicates = checks.glm_null_replicates(edited, X, rows, n_draws=19)
    assert not replicates.parameter_uncertainty and replicates.inference_stale
    disclosed = checks.pit_check(rows, replicates=replicates).to_json()["replicates"]
    assert disclosed == {
        "parameter_uncertainty": False,
        "dispersion_drawn": False,
        "inference_stale": True,
    }


# ── Review round 2 (#826) ─────────────────────────────────────────


def test_a_prediction_at_the_training_mean_keeps_its_uncertainty():
    """A slope column ``0.75 + 1e-7 h`` (``h`` a Hadamard column) is nearly collinear with the
    intercept, so the prediction at the column means has about ``1e-14`` of the largest
    coefficient variance, yet it is well determined: leverage ``1 / 128``. The residual is the
    Hadamard matrix's last column, so ``phi = 128 / 119``, and a held-out row at the means with
    prior weight 10,000 has the Student-t predictive variance ``phi nu / (nu - 2) (1 / 10,000 + 1
    / 128)``, ``nu = 119``: standard deviation 0.0930398. The replicates' ``totals / 10,000``
    hold it to Monte Carlo accuracy (2,000 draws: about 1.6%; the explicit covariance's own
    rounding is below 1%).

    Mutation check: cutting the equilibrated block's eigenvalues below ``n eps`` of the largest,
    round 1's rule, gives 0.0102.
    """
    h = linalg.hadamard(128).astype(float)
    columns = np.column_stack([0.75 + 1e-7 * h[:, 1], h[:, 2:9] @ (np.eye(7) - 1.0 / 8.0)])
    names = [f"x{j}" for j in range(8)]
    X = pd.DataFrame(columns, columns=names)
    model = SuperGLM(
        family="gaussian", features={name: Numeric() for name in names}, selection_penalty=0.0
    )
    model.fit(X, 2.0 + h[:, 1] + h[:, -1])
    held = pd.DataFrame([[0.75] + [0.0] * 7], columns=names)
    rows = checks.glm_residual_rows(model, held, [2.0], sample_weight=[1e4])
    replicates = checks.glm_null_replicates(model, held, rows, n_draws=2_000, seed=33)
    reference = math.sqrt(128.0 / 117.0 * (1e-4 + 1.0 / 128.0))
    spread = np.std(replicates.totals[:, 0] / 1e4, ddof=1)
    assert spread == pytest.approx(reference, rel=0.06, abs=0)


@pytest.mark.parametrize(("penalty", "unit"), [(1e-6, 1e8), (1e-9, 1e10)])
def test_structured_draws_hold_each_predictions_variance(monkeypatch, penalty, unit):
    """A 300-level random effect barely penalised (``1e-6`` and ``1e-9`` against prior weights
    ``1e8`` and ``1e10``): the intercept's variance is ``1e12`` to ``1e17`` times a level's
    prediction's, the group mean's ``phi / (5 w)``. Three held-out rows of weight ``100 w`` have
    the predictive variance ``nu / (nu - 2) s^2 (1 / 100 + 1 / 5)`` in units of ``y``, ``nu =
    1,200`` and ``s^2`` the within-level mean square (NumPy here); the replicates' totals hold
    its standard deviation to Monte Carlo accuracy (2,000 draws: about 1.6%).

    Mutation checks: without reorthogonalisation the first gives 0.64, 38% over; without the
    restart below the locked directions' scale the second is over by a factor of about 13.
    """
    g = np.tile(np.arange(300), 5)
    y = np.random.default_rng(42).normal(size=1_500)
    X = pd.DataFrame({"g": g.astype(str)})
    effect = superglm.RandomEffect(lambda_policy=superglm.LambdaPolicy.fixed(penalty))
    model = SuperGLM(family="gaussian", features={"g": effect}, selection_penalty=0.0)
    model.fit_reml(X, y, sample_weight=np.full(1_500, unit))
    held = X.iloc[:3]
    rows = checks.glm_residual_rows(model, held, y[:3], sample_weight=np.full(3, 100.0 * unit))
    # NEON: a draw reads residuals alone, so none counts the fit's parameters from its rows again
    asked = []
    monkeypatch.setattr("superglm.inference.information.edf_from_rows", asked.append)
    replicates = checks.glm_null_replicates(model, held, rows, n_draws=2_000, seed=33)
    assert not asked
    within = np.sum((y - (np.bincount(g, y) / 5.0)[g]) ** 2) / 1_200.0
    reference = math.sqrt(1_200.0 / 1_198.0 * within * (1.0 / 100.0 + 1.0 / 5.0))
    spread = np.std(replicates.totals / (100.0 * unit), axis=0, ddof=1)
    np.testing.assert_allclose(spread, reference, rtol=0.06, atol=0)


def test_replicate_totals_of_claim_free_levels_stay_at_their_fitted_means():
    """A user running training checks on a factor with all-zero levels would get exploding replicate totals if extreme log-mean variance were not centred on training rows.

    On 60 levels of 6 rows, uncentred draws averaged 1e33 times the observed sum; positive levels
    and held-out rows keep uncentred normal draws.
    """
    rng = np.random.default_rng(0)
    level = np.repeat(np.arange(60), 6)
    y = rng.poisson(0.3 * np.exp(rng.normal(0.0, 0.5, 60)[level])).astype(float)
    assert np.any(np.bincount(level, y) == 0.0)
    X = pd.DataFrame({"g": level.astype(str)})
    model = SuperGLM(family="poisson", features={"g": superglm.Categorical()}).fit(X, y)
    claims = np.bincount(level, y)
    fitted, held_out = (
        checks.glm_null_replicates(model, X, checks.glm_residual_rows(model, X, on), n_draws=2_000)
        for on in (y, rng.permutation(y))
    )
    by_level = np.add.reduceat(fitted.totals, np.arange(0, 360, 6), axis=1).mean(axis=0)
    assert np.all(by_level[claims == 0.0] == 0.0)
    # A level's log mean has variance 1 / claims, and its normal draws average exp(v / 2) times it.
    claimed = claims > 0.0
    expected = np.sum(claims[claimed] * np.exp(0.5 / claims[claimed]))
    assert by_level.sum() == pytest.approx(expected, rel=0.03)
    assert held_out.totals.sum(axis=1).mean() > 1e6 * y.sum()


def test_structured_draws_resolve_directions_far_below_the_largest():
    """``C^{1/2} z`` from the products of a diagonal ``C``, exact to each entry's rounding as a
    solve with the fit's precision is in the directions the data determine: three eigenvalues
    near 1 and 57 between ``1e-12`` and ``3e-12``. Every draw matches ``sqrt(lambda) z`` to
    ``1e-8`` of ``|z|`` in ``C``'s inverse metric, where each direction's error is read against
    its own standard deviation (the run stops at ``1e-10``).

    Mutation checks: judging the run's scale by each step's own product leaves the small
    directions to the large products' rounding, ``8.5e-5``; 609a06652's Lanczos gives
    ``1.3e-5``.
    """
    values = np.r_[1.0, 0.7, 0.3, 1e-12 * np.linspace(1.0, 3.0, 57)]
    z = np.random.default_rng(4).standard_normal((60, 16))
    draws = checks._lanczos_root(lambda columns: values[:, None] * columns, z)
    exact = np.sqrt(values)[:, None] * z
    error = np.linalg.norm((draws - exact) / np.sqrt(values)[:, None], axis=0)
    assert np.all(error <= 1e-8 * np.linalg.norm(z, axis=0)), error


def test_a_fractional_weight_leaves_other_rows_frequency_totals_alone():
    """Under frequency weights a row of weight 10 is ten copies whatever the other rows'
    weights: beside a row of weight 0.5, its replicate total at prediction 1 (plug-in
    replicates) is Poisson(10), mean and variance 10 to Monte Carlo accuracy (2,000 draws:
    standard errors 0.07 and 0.32). The fractional row's total is 0.5 times one response.

    Mutation check: reading every total as ``w`` times one response once any weight is
    fractional, round 1's rule, gives variance 95.
    """
    X = pd.DataFrame({"x": np.tile([-1.0, 1.0], 10)})
    y = np.tile([0.0, 1.0, 2.0, 1.0], 5)
    model = _unpenalised("poisson", X, y, weight_semantics="frequency")
    rows = checks.glm_residual_rows(model, X.iloc[:2], y[:2], sample_weight=[10.0, 0.5])
    replicates = checks.glm_null_replicates(
        model, X.iloc[:2], rows, n_draws=2_000, seed=42, parameter_uncertainty=False
    )
    first, second = replicates.totals.T
    assert first.mean() == pytest.approx(10.0, abs=0.3)
    assert first.var(ddof=1) == pytest.approx(10.0, abs=1.5)
    np.testing.assert_array_equal(np.mod(second, 0.5), 0.0)


@pytest.mark.parametrize("response", [math.nan, -0.5, -1.0])
def test_poisson_tables_refuse_responses_that_are_not_counts(response):
    """A Poisson response must be finite and at least 0 on every row of positive weight;
    actual over expected refuses one that is not before it chooses its interval, with one
    message whatever the value.

    Mutation check: without the check NaN gives ``flagged=False``, -0.5 a ratio of -0.5, and
    -1 Garwood's own message.
    """
    model, X = _counting_model()
    with pytest.raises(ValueError, match="Poisson response must be a finite number at least 0"):
        checks.actual_expected_table(model, X.iloc[:1], [response])


def test_actual_over_expected_does_not_depend_on_the_weights_unit():
    """Codex's Gaussian fit and check at common weights 1, ``1e200`` and ``1e-200``: each
    group's roots are scaled by a power of two at its largest before they are squared, so the
    interval, the statistic and the flag agree, and ``y + 2`` is flagged at every unit.

    Mutation check: squaring the unscaled roots gives ``[-inf, inf]`` and no flag at ``1e200``,
    and an interval of width 0 at ``1e-200``.
    """
    X = pd.DataFrame({"x": np.tile([-1.0, 1.0], 20)})
    y = 2.0 + X["x"].to_numpy() + np.tile([-1.0, -1.0, 1.0, 1.0], 10)
    tables = []
    for unit in (1.0, 1e200, 1e-200):
        w = np.full(40, unit)
        model = _unpenalised("gaussian", X, y, sample_weight=w)
        tables.append(checks.actual_expected_table(model, X, y + 2.0, sample_weight=w))
    assert [table.flagged for table in tables] == [True, True, True]
    for name in ("lower", "upper"):
        values = np.array([getattr(table, name) for table in tables])
        np.testing.assert_allclose(values, np.broadcast_to(values[0], values.shape), rtol=64 * U)
    # Each refit rounds at its own unit, and the log level ``log 2 Phi(-|z|)`` at ``|z| = 8.94``
    # carries that rounding times about ``z^2 = 80``.
    logs = [table.log_statistic for table in tables]
    np.testing.assert_allclose(logs, logs[0], rtol=4096 * U)


def test_a_qq_upper_edge_within_u_of_one_is_drawn_where_it_lies():
    """A Gaussian fit to 1,000 rows, read on the same rows with one moved 40 standard
    deviations above its mean and one below, at a given local level of 1e-20. The top order
    statistics' upper Beta quantiles lie within ``u`` of 1, so as probabilities they read 1.
    Each edge is drawn where it lies, against a 60-digit inverse of the Beta tail; the upper edge
    of rank ``n + 1 - i`` is minus the lower edge of rank ``i``. The two moved rows' residuals
    are their standardised distances ``(y - mu) / sigma``, a Gaussian's quantile residual, out
    to the farthest float64 holds, ``-Phi^-1(2**-1074)`` = 38.47, and each one's two-sided tail
    at its end, read to 60 digits, lies far below the level, so both leave the band. Demonstration: at 42b5ed6f6 the top edges were ``Phi^-1(1)``, infinite and
    sent as null, while the bottom ones were finite; at f16f470f5 the two residuals stopped at
    ``Phi^-1(1 - 1e-10)`` = 6.36, inside the band, and nothing was flagged. Mutation checks:
    reading the upper edges from the band's probabilities again sends them as null; clipping the
    residuals again leaves both rows inside; reading the floored row's lower tail as ``ndtr``
    rounds it, 0, flags it at a log level of -800.
    """
    n, level = 1_000, 1e-20
    rng = np.random.default_rng(4)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n)})
    y = 1.0 + 2.0 * X["x"].to_numpy() + rng.normal(0.0, 1.0, n)
    model = SuperGLM(family="gaussian", features={"x": Numeric()})
    model.fit(X, y)
    far = y.copy()
    far[:2] += np.array([40.0, -40.0]) * math.sqrt(model.result.phi)
    rows = checks.glm_residual_rows(model, X, far)
    metrics = model.metrics(X, far)
    distance = (far[:2] - metrics._mu[:2]) / math.sqrt(metrics.phi_likelihood)
    reach = -special.ndtri(2.0**-1074)
    assert distance[0] > reach and distance[1] < -reach
    np.testing.assert_allclose(rows.quantile[:2], [reach, -reach], rtol=1e-12)
    qq = checks.qq_check(rows, local_level=level).to_json()
    json.dumps(qq, allow_nan=False)
    index = list(qq["index"])
    assert None not in qq["band_upper"] and None not in qq["band_lower"]
    lower, upper = dict(zip(index, qq["band_lower"])), dict(zip(index, qq["band_upper"]))
    for i in (1, 2, 3):
        edge = lower_edge_z(i, n + 1 - i, level)
        assert lower[i - 1] == pytest.approx(edge, rel=1e-9)
        assert upper[n - i] == pytest.approx(-edge, rel=1e-9)
    with mp.workdps(60):
        # Each end's two-sided tail, 2 (1 - (1 - s)^n) at its own tail s.
        top, bottom = (
            -2 * mp.expm1(n * mp.log1p(-mp.ncdf(-abs(mp.mpf(float(z))))))
            for z in (rows.quantile.max(), rows.quantile.min())
        )
    assert 0 < max(top, bottom) < level
    assert (qq["outside"], qq["flagged"]) == (2, True)
    # At a log level of -800 the band reaches 40.07 on either side. Each floored row's tail,
    # read at the least positive float, and its true tail, Phi(-40) = exp(-804.6), give its end
    # a two-sided tail near exp(-797), above the level, so neither leaves.
    deep = checks.qq_check(rows, local_level=-800.0, log=True).to_json()
    assert deep["band_upper"][-1] > 40.0 and deep["band_lower"][0] < -40.0
    assert (deep["outside"], deep["flagged"]) == (0, False)
