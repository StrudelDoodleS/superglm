"""NEON: Binomial rows of several trials: ``y`` the share of yeses, ``sample_weight`` the trials.

NEON: The reference is the same data written out one row a trial, R's ``glm`` on one small
table, and the binomial law from ``scipy.stats``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import superglm as sg
from superglm import _family_rows
from superglm.distributions import Binomial
from superglm.evaluation._law import row_law
from superglm.links import LogitLink
from superglm.solvers.irls_state import working_eta

KNOTS = {"knots": [2.0, 4.0, 6.0, 8.0], "boundary": (0.0, 10.0)}


def _table(seed: int = 1, n: int = 150, most: int = 60):
    """NEON: Rows of 2 to ``most`` trials: the columns, the yeses and the trials."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": rng.uniform(0.0, 10.0, n), "g": rng.choice(list("abc"), n)})
    trials = rng.integers(2, most + 1, n)
    eta = -1.6 + 0.5 * np.sin(0.6 * X["x"]) + X["g"].map({"a": 0.0, "b": 0.3, "c": -0.3})
    return X, rng.binomial(trials, np.exp(eta)).astype(float), trials.astype(float)


def _written_out(X, yes, trials):
    """NEON: The same table with one row a trial, 0 or 1 each."""
    each = trials.astype(int)
    rows = np.repeat(np.arange(len(X)), each)
    place = np.concatenate([np.arange(count) for count in each])
    return X.iloc[rows].reset_index(drop=True), (place < yes[rows]).astype(float)


def _model(**options):
    terms = [sg.s("x", **KNOTS), sg.cat("g", base="a")]
    return sg.SuperGLM(family="binomial", terms=terms, selection_penalty=0.0, **options)


@pytest.fixture(scope="module")
def fitted():
    X, yes, trials = _table()
    return X, yes, trials, _model().fit_reml(X, yes / trials, sample_weight=trials)


@pytest.mark.parametrize(
    ("link", "discrete"),
    [("logit", False), ("probit", False), ("cloglog", False), ("log", False), ("log", True)],
)
def test_shares_give_the_model_of_the_rows_written_out(link, discrete):
    """NEON: Without trials in every sum the curves, errors, degrees of freedom or p-values differ.
    The log likelihoods differ by the log of each row's "trials choose yes" alone."""
    X, yes, trials = _table()
    share, (long, each) = yes / trials, _written_out(X, yes, trials)
    model = _model(link=link, discrete=discrete).fit_reml(X, share, sample_weight=trials)
    rows = _model(link=link, discrete=discrete).fit_reml(long, each)
    (eta, se), (want, want_se) = (m.predict_link(X, se_fit=True) for m in (model, rows))
    assert np.max(np.abs(eta - want) / want_se) < 1e-5
    np.testing.assert_allclose(se, want_se, rtol=1e-5)
    assert model.result.effective_df == pytest.approx(rows.result.effective_df, abs=1e-5)
    own, whole = model.metrics(X, share, sample_weight=trials), rows.metrics(long, each)
    constants = float(np.sum(stats.binom.logpmf(yes, trials, 0.5) + trials * np.log(2.0)))
    assert own.log_likelihood - constants == pytest.approx(whole.log_likelihood, abs=1e-6)
    assert own.null_deviance - own.deviance == pytest.approx(
        whole.null_deviance - whole.deviance, abs=1e-6
    )
    dropped = model.drop1(X, share, sample_weight=trials)["p_value"]
    np.testing.assert_allclose(dropped, rows.drop1(long, each)["p_value"], rtol=1e-4)


def test_the_plain_fit_reads_as_r_glm():
    """NEON: R 4.5's ``glm(yes / trials ~ x + g, binomial, weights = trials)``: coefficients,
    deviance against the model that fits each share, log likelihood, AIC, BIC (over rows) and
    deviance residuals. Without the exact-fit term the deviance is 462 instead of 1.68."""
    X = pd.DataFrame({"x": np.linspace(-1.5, 2.0, 8), "g": list("abababab")})
    trials = np.array([12.0, 200.0, 3.0, 45.0, 80.0, 7.0, 150.0, 1.0])
    yes = np.array([2.0, 61.0, 1.0, 20.0, 38.0, 5.0, 110.0, 1.0])
    terms = [sg.term("x", sg.Numeric()), sg.cat("g", base="a")]
    model = sg.SuperGLM(family="binomial", terms=terms, selection_penalty=0.0, tol=1e-12)
    found = model.fit(X, yes / trials, sample_weight=trials).metrics(
        X, yes / trials, sample_weight=trials
    )
    at = pd.DataFrame({"x": [0.0, 1.0, 0.0], "g": ["a", "a", "b"]})
    eta = model.predict_link(at)
    np.testing.assert_allclose(
        [eta[0], eta[1] - eta[0], eta[2] - eta[0]],
        [-0.4014899907, 0.8855548932, 0.406728505],
        rtol=1e-8,
    )
    figures = [found.deviance, found.null_deviance, found.log_likelihood, found.aic, found.bic]
    reference = [1.68351324927, 73.8729190864, -13.9649675586, 33.9299351173, 34.1682597423]
    np.testing.assert_allclose(figures, reference, rtol=1e-9)
    residuals = [0.1533395095, 0.3679109904, 0.1223113975, -0.7636790233]
    residuals += [-0.6319208015, 0.0305303959, 0.4620457495, 0.5592260184]
    np.testing.assert_allclose(found.residuals("deviance"), residuals, rtol=1e-7)


def test_quantile_residuals_and_law_scores_read_each_rows_trials(fitted):
    """NEON: A residual is drawn in the jump of the row's own binomial law, and the log score and
    CRPS are that law's. Read as one trial, a share would sit in the jump of a 0 or a 1."""
    X, yes, trials, model = fitted
    share, p = yes / trials, model.predict(X)
    pit = stats.norm.cdf(
        model.metrics(X, share, sample_weight=trials).residuals("quantile", seed=5)
    )
    low, high = stats.binom.cdf(yes - 1.0, trials, p), stats.binom.cdf(yes, trials, p)
    draw = np.random.default_rng(5).uniform(size=len(X))
    np.testing.assert_allclose(pit, low + (high - low) * draw, rtol=1e-9)
    law = row_law(model, X, share, sample_weight=trials)
    np.testing.assert_allclose(law.log_score(), -stats.binom.logpmf(yes, trials, p), rtol=1e-10)
    crps = [
        np.sum((stats.binom.cdf(np.arange(n), n, q) - (np.arange(n) >= k)) ** 2) / n
        for k, n, q in zip(yes, trials, p, strict=True)
    ]
    np.testing.assert_allclose(law.crps(), crps, rtol=1e-9)


@pytest.mark.parametrize(("extra", "fits"), [(False, True), (True, False)])
def test_checks_pass_the_binomial_law_and_see_twice_its_variance(extra, fits):
    """NEON: Overdispersion shows on rows of several trials, in Pearson's statistic and in the
    residual checks against simulated rows. Draws of one trial a row would flag the right law."""
    rng = np.random.default_rng(80)
    X, _, trials = _table(seed=8, n=1200)
    p = 0.3 + 0.1 * np.sin(0.6 * X["x"].to_numpy())
    if extra:  # NEON: a beta-binomial of variance 2 n p (1 - p)
        size = np.maximum(trials - 2.0, 1e-3)
        p = rng.beta(p * size, (1.0 - p) * size)
    share = rng.binomial(trials.astype(int), p) / trials
    model = _model().fit_reml(X, share, sample_weight=trials)
    found = model.metrics(X, share, sample_weight=trials)
    spread = found.pearson_chi2 / (len(X) - found.effective_df)
    assert abs(spread - (1.0 if fits else 2.0)) < 0.25
    rows = sg.glm_residual_rows(model, X, share, sample_weight=trials)
    replicates = sg.glm_null_replicates(model, X, rows, n_draws=39)
    assert sg.qq_check(rows, replicates=replicates).flagged is not fits
    assert sg.pit_check(rows, replicates=replicates).flagged is not fits


@pytest.mark.parametrize(
    ("y", "trials", "semantics", "said"),
    [
        ([30.0, 2.0], [200.0, 5.0], "prior", "pass y / trials as y and sample_weight=trials"),
        ([0.15, 0.4], None, "prior", "BetaLSS"),
        ([0.15, 0.4], [200.0, 5.0], "frequency", 'weight_semantics="prior"'),
        ([0.15, 0.4], [200.0, 5.0], "case", 'weight_semantics="prior"'),
        ([0.15, 0.37], [200.0, 5.0], "prior", r"np.rint\(y \* trials\) / trials"),
        ([0.15, 0.4], [200.0, 2.5], "prior", "whole number of trials"),
    ],
)
def test_a_share_without_its_trials_is_refused_with_what_to_type(y, trials, semantics, said):
    """NEON: Counts for shares, no trials, weights that repeat rows, and shares of no whole count
    would each fit a different model in silence."""
    X = pd.DataFrame({"x": [0.0, 1.0]})
    model = sg.SuperGLM(family="binomial", features={}, weight_semantics=semantics)
    with pytest.raises(ValueError, match=said):
        model.fit(X, np.array(y), sample_weight=trials)


def test_readers_refuse_shares_without_their_trials(fitted):
    """NEON: A reader given the shares alone would read each row as one trial: ``metrics`` and
    ``offset_check`` say what to pass, and ``mean_reliability`` draws no band and says why."""
    X, yes, trials, model = fitted
    share = yes / trials
    with pytest.raises(ValueError, match="sample_weight=trials"):
        model.metrics(X, share)
    shift = np.full(len(X), 0.1)
    shifted = _model().fit(X, share, sample_weight=trials, offset=shift)
    with pytest.raises(ValueError, match="sample_weight=trials"):
        shifted.offset_check(X, share, offset=shift)
    alone = sg.Forecast.from_model(model, X, share)
    assert alone.sampler is None and "sample_weight=trials" in alone.sampler_note
    assert sg.Forecast.from_model(model, X, share, sample_weight=trials).sampler is not None


def test_whole_weights_on_rows_of_0_and_1_are_trials_and_warn_nothing():
    """NEON: A 1 at weight 5 is five yeses in five trials, a proper law: no warning, and its
    residual reads that law. At weight 2.5 there is no law and the warning stays."""
    rng = np.random.default_rng(3)
    X, y = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 80)}), rng.integers(0, 2, 80).astype(float)
    trials = rng.integers(1, 6, 80).astype(float)
    model = sg.SuperGLM(family="binomial", features={})
    with warnings.catch_warnings():
        warnings.simplefilter("error", sg.PriorWeightLatticeWarning)
        found = model.fit(X, y, sample_weight=trials).metrics(X, y, sample_weight=trials)
    p, draw = model.predict(X), np.random.default_rng(42).uniform(size=80)
    low, high = (stats.binom.cdf(trials * y - less, trials, p) for less in (1.0, 0.0))
    np.testing.assert_allclose(
        stats.norm.cdf(found.residuals("quantile")), low + (high - low) * draw, rtol=1e-9
    )
    with pytest.warns(sg.PriorWeightLatticeWarning, match="not a whole number"):
        model.fit(X, y, sample_weight=trials + 0.5)


def test_shares_typed_with_three_decimals_are_read_at_their_count():
    """NEON: 0.667 of 3 is 2 yeses. At the typed value the log likelihood is that of 2.001 yeses,
    the log score warns, and a count of rows above an amount is refused."""
    X, yes, trials = _table(most=300)
    typed = np.round(yes / trials, 3)
    assert np.max(np.abs(typed * trials - yes)) > 0.1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _model().fit_reml(X, typed, sample_weight=trials)
        found = model.metrics(X, typed, sample_weight=trials)
        score = row_law(model, X, typed, sample_weight=trials)
        above = sg.actual_expected_table(model, X, typed, sample_weight=trials, above=0.2)
    want = stats.binom.logpmf(yes, trials, model.predict(X))
    assert found.log_likelihood == pytest.approx(want.sum(), rel=1e-10)
    np.testing.assert_allclose(score.log_score(), -want, rtol=1e-10)
    assert not score.quasi_log.any()
    assert above.actual.sum() == np.count_nonzero(yes / trials > 0.2)


def test_a_share_past_the_solvers_clip_keeps_its_binomial_constant():
    """NEON: Yeses in ten thousand million trials have a chance below the 1e-7 the solver clips at,
    so the rows are read at their own predictor. Without "trials choose yes" the log likelihood is
    off by 130."""
    X, trials = pd.DataFrame({"x": np.arange(3.0)}), np.full(3, 1e10)
    yes = np.array([1.0, 3.0, 8.0])
    model = sg.SuperGLM(family="binomial", features={}).fit(X, yes / trials, sample_weight=trials)
    found = model.metrics(X.copy(), yes / trials, sample_weight=trials)
    at = float(np.mean(yes))  # NEON: a binomial this rare is Poisson to ten digits
    want = float(np.sum(stats.poisson.logpmf(yes, at)))
    assert found.log_likelihood == pytest.approx(want, rel=1e-6)
    exact = 2.0 * float(np.sum(yes * np.log(yes / at) - yes + at))
    assert found.deviance == pytest.approx(exact, rel=1e-6)
    assert model.result.deviance == pytest.approx(exact, rel=1e-6)


def test_the_compiled_rows_hold_the_deviance_of_a_share():
    """NEON: From 65,536 rows a fit reads its deviance in compiled blocks, whose 0/1 formula leaves
    out the model that fits each share."""
    rng = np.random.default_rng(6)
    trials = rng.integers(1, 9, _family_rows.MIN_ROWS).astype(float)
    eta = rng.normal(-1.0, 1.0, trials.size)
    share = rng.binomial(trials.astype(int), 0.3) / trials
    found = _family_rows.state_rows(Binomial(), LogitLink(), eta, share, trials)
    mu = LogitLink().inverse(working_eta(Binomial(), LogitLink(), eta, trials))
    log_mass = stats.binom.logpmf(np.rint(share * trials), trials, mu)
    own = stats.binom.logpmf(np.rint(share * trials), trials, share)
    assert found[2] == pytest.approx(2.0 * float(np.sum(own - log_mass)), rel=1e-10)


def test_a_level_of_shares_holds_both_outcomes_and_a_level_of_no_yes_does_not():
    """NEON: One row of 3 yeses in 10 has a finite effect, so only the level with no yes at all is
    named as separated."""
    X = pd.DataFrame({"g": ["a", "a", "b", "c", "c"]})
    trials, yes = np.array([20.0, 30.0, 10.0, 40.0, 5.0]), np.array([6.0, 12.0, 3.0, 0.0, 0.0])
    model = sg.SuperGLM(family="binomial", terms=[sg.cat("g", base="a")], selection_penalty=0.0)
    with pytest.warns(sg.SeparationWarning, match="'c'") as said:
        model.fit(X, yes / trials, sample_weight=trials)
    assert "1 categorical level" in str(said[0].message)
    assert model.predict(X)[2] == pytest.approx(0.3, rel=1e-8)
