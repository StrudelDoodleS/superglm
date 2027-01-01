"""Multi-trial binomial responses: ``y`` as success proportion, ``sample_weight`` as trial count.

Verified against expanded one-trial-per-row fits, R 4.5's ``glm``, and ``scipy.stats.binom``
(plus ``scipy.stats.poisson`` in the rare-event limit).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.model_selection import KFold, PredefinedSplit

import superglm as sg
from superglm import _family_rows
from superglm.distributions import Binomial
from superglm.editor import EditorSession
from superglm.editor.metrics import compute_dataset_metrics
from superglm.editor.rule_cost import rule_cost_job
from superglm.evaluation._law import row_law
from superglm.links import LogitLink
from superglm.solvers.irls_state import working_eta

KNOTS = {"knots": [2.0, 4.0, 6.0, 8.0], "boundary": (0.0, 10.0)}


def _table(seed: int = 1, n: int = 150, most: int = 60):
    """Return synthetic features, success counts and integer trial counts (2 to ``most``)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": rng.uniform(0.0, 10.0, n), "g": rng.choice(list("abc"), n)})
    trials = rng.integers(2, most + 1, n)
    eta = -1.6 + 0.5 * np.sin(0.6 * X["x"]) + X["g"].map({"a": 0.0, "b": 0.3, "c": -0.3})
    return X, rng.binomial(trials, np.exp(eta)).astype(float), trials.astype(float)


def _written_out(X, yes, trials):
    """Expand grouped trial rows into one 0/1 row per trial."""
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


@pytest.fixture(scope="module")
def shifted(fitted):
    X, yes, trials, _ = fitted
    return _model().fit(X, yes / trials, sample_weight=trials, offset=np.full(len(X), 0.1))


@pytest.mark.parametrize(
    ("link", "discrete"),
    [("logit", False), ("probit", False), ("cloglog", False), ("log", False), ("log", True)],
)
def test_shares_give_the_model_of_the_rows_written_out(link, discrete):
    """Pins parity with one-trial-per-row fits across four links and ``discrete=True``, as
    omitting trial counts from any sum shifts curves, standard errors, EDF, log-likelihood
    (beyond the binomial coefficients) or ``drop1`` p-values."""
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
    """Pins coefficients, saturated-adjusted deviance, null deviance, log-likelihood, AIC,
    BIC (over rows) and deviance residuals against R 4.5's ``glm(..., weights = trials)``;
    omitting the saturated term inflates deviance from 1.68 to about 462."""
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
    """Pins multi-trial binomial quantile residuals, log score and CRPS against
    ``scipy.stats.binom``; reading a proportion as one trial places it in a 0/1 interval."""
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
    """Pins that Pearson dispersion and simulated residual checks (QQ and PIT) pass true
    binomial rows and flag twice-variance overdispersion, where single-trial draws fail."""
    rng = np.random.default_rng(80)
    X, _, trials = _table(seed=8, n=1200)
    p = 0.3 + 0.1 * np.sin(0.6 * X["x"].to_numpy())
    if extra:  # Beta-binomial with dispersion 2 (variance 2 n p (1 - p)).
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
        ([0.15, 0.4], [200.0, 2.5], "prior", r"2\.5\)\. Pass the integer number of trials"),
    ],
)
def test_a_share_without_its_trials_is_refused_with_what_to_type(y, trials, semantics, said):
    """Pins that raw counts, omitted trials, non-prior weight contracts, fractional trials
    and off-lattice proportions are refused with remediation guidance instead of fitting
    an unintended model silently."""
    X = pd.DataFrame({"x": [0.0, 1.0]})
    model = sg.SuperGLM(family="binomial", features={}, weight_semantics=semantics)
    with pytest.raises(ValueError, match=said):
        model.fit(X, np.array(y), sample_weight=trials)


def _readers(model, other, shifted, X, y, trials):
    """Return every public scoring and diagnostic reader bound to ``y`` and ``trials``."""
    given, ones = {"sample_weight": trials}, np.ones(len(X)) if trials is None else trials
    shift, last = np.full(len(X), 0.1), PredefinedSplit(np.where(np.arange(len(X)) < 100, -1, 0))
    held = {"X_val": X, "y_val": y, "sample_weight_val": trials}
    return {
        "metrics": lambda: model.metrics(X, y, **given).log_likelihood,
        "residuals": lambda: sg.glm_residual_rows(model, X, y, **given).quantile,
        "table": lambda: sg.actual_expected_table(model, X, y, **given).actual,
        "above": lambda: sg.actual_expected_table(model, X, y, above=0.2, **given).actual,
        "law": lambda: row_law(model, X, y, **given).crps(),
        "log": lambda: model.compare(other, X, y, which="log", **given).overall["mean_diff"],
        "crps": lambda: model.compare(other, X, y, which="crps", **given).overall["mean_diff"],
        "mean": lambda: model.compare(other, X, y, which="squared_error", **given).overall["se"],
        "threshold": lambda: (
            sg.crps_by_threshold(model, X, y, thresholds=[0.3, 0.5], **given).brier_a
        ),
        "reliability": lambda: sg.mean_reliability(model, X, y, n_redraws=19, **given).actual,
        "offset": lambda: shifted.offset_check(X, y, offset=shift, **given).slope,
        "holdout": lambda: model.term_drop_diagnostics(X, y, mode="holdout", **held).iloc[:, 1],
        "bands": lambda: model.discretization_impact(X, y, **given).metrics["deviance_change"],
        "screen": lambda: model.screen_interactions(X, y, sample_weight=ones).iloc[:, 2:4],
        "vuong": lambda: sg.vuong_test(model, other, X, y, **given).statistic,
        "folds": lambda: sg.cross_validate(
            _model(), X, y, cv=last, scoring=["deviance", "nll"], error_score="raise", **given
        ).fold_scores[["deviance", "nll"]],
    }


@pytest.fixture(scope="module")
def readers_of(fitted, shifted):
    X, yes, trials, model = fitted
    other = sg.SuperGLM(family="binomial", features={}).fit(X, yes / trials, sample_weight=trials)
    return lambda y, w: _readers(model, other, shifted, X, y, w)


@pytest.mark.parametrize(
    ("y", "w", "said"),
    [
        (lambda k, n: k / n, lambda n: None, "every row has one trial"),
        (lambda k, n: k, lambda n: n, "pass y / trials as y and sample_weight=trials"),
        (lambda k, n: np.full(len(k), 0.1234), lambda n: n, "not a whole count of successes"),
    ],
)
def test_every_reader_refuses_what_the_fit_refuses(fitted, readers_of, y, w, said):
    """Pins that every scoring and diagnostic reader enforces the fit's binomial contract,
    preventing omitted trials, raw counts or off-lattice proportions from scoring silently."""
    _, yes, trials, _ = fitted
    for name, read in readers_of(y(yes, trials), w(trials)).items():
        with pytest.raises(ValueError, match=said):
            read()
            pytest.fail(f"{name} read the rows")


def test_shares_and_trials_held_out_alone_are_checked_before_any_fold():
    """Pins that ``cross_validate`` validates binomial rows before splitting folds, as a
    bad response only in held-out rows would otherwise bypass fold fits and corrupt scores."""
    X = pd.DataFrame({"x": np.arange(12.0)})
    y, trials = np.r_[np.full(8, 0.8), np.full(4, 8.0)], np.full(12, 10.0)
    model = sg.SuperGLM(family="binomial", features={})
    with pytest.raises(ValueError, match="pass y / trials as y"):
        sg.cross_validate(model, X, y, cv=PredefinedSplit([-1] * 8 + [0] * 4), sample_weight=trials)


def test_whole_weights_on_rows_of_0_and_1_are_trials_and_warn_nothing():
    """Pins that integer prior weights on 0/1 rows are treated as multi-trial binomials
    without warning, as warning or inverting a single-trial law would distort residuals."""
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


def test_typed_shares_and_trials_from_arithmetic_give_the_exact_rows_to_the_bit(fitted, readers_of):
    """Pins that three-decimal proportions and arithmetic-drifted trial counts snap to the
    underlying whole counts for fitting and every reader, avoiding count drift and refusals."""
    X, yes, trials, model = fitted
    typed, drifted = np.round(yes / trials, 3), (trials * 0.1) * 10.0
    assert np.max(np.abs(typed * trials - yes)) > 0.01 and np.any(drifted != trials)
    with warnings.catch_warnings():
        warnings.simplefilter("error", sg.PriorWeightLatticeWarning)
        again = _model().fit_reml(X, typed, sample_weight=drifted)
        np.testing.assert_array_equal(again.predict(X), model.predict(X))
        exact = readers_of(yes / trials, trials)
        for name, read in readers_of(typed, drifted).items():
            np.testing.assert_array_equal(read(), exact[name](), err_msg=name)


def test_rows_of_typed_shares_are_still_the_rows_of_the_fit(fitted, shifted):
    """Pins that training-row guards recognise typed rounded proportions as the fit's rows,
    so ``drop1`` reuses trials, omitted offsets warn, and ``random_effects`` accepts them."""
    X, yes, trials, model = fitted
    typed = np.round(yes / trials, 3)
    pd.testing.assert_frame_equal(model.drop1(X, typed), model.drop1(X, yes / trials))
    with pytest.warns(UserWarning, match="offset"):
        shifted.metrics(X, typed, sample_weight=trials)
    groups = sg.SuperGLM(family="binomial", terms=[sg.re("g")], selection_penalty=0.0)
    groups.fit_reml(X, typed, sample_weight=trials)
    own = groups.random_effects("g", X=X, y=typed, sample_weight=trials)
    pd.testing.assert_frame_equal(own.table, groups.random_effects("g").table)


def test_the_editor_and_the_tools_around_a_fit_read_the_same_rows(fitted):
    """Pins that ``EditorSession``, fold plotting and post-fit shape repair apply the same
    binomial row contract as fitting, refusing untrialed shares and snapping typed ones."""
    X, yes, trials, model = fitted
    exact, typed, drifted = yes / trials, np.round(yes / trials, 3), (trials * 0.1) * 10.0
    options = {"cv": KFold(2), "sample_weight": drifted, "return_estimators": True}
    folds = sg.cross_validate(_model(), X, typed, **options)
    given = {"train_data": (X, typed, drifted), "cv": folds}
    session = EditorSession.from_model(model, validation_data=(X, typed, drifted), **given)
    found = compute_dataset_metrics(model, session._evaluation_data["validation"])
    assert found["deviance"] == model.metrics(X, exact, sample_weight=trials).deviance
    assert session.cv_check.rows is not None
    folds.plot_terms_by_fold(X, y=typed, sample_weight=drifted, terms=["x"])
    with pytest.raises(ValueError, match="every row has one trial"):
        EditorSession.from_model(model, validation_data=(X, exact))
    rising = sg.s("x", k=8, constraint=sg.Constraint.postfit.increasing)
    repaired = sg.SuperGLM(family="binomial", terms=[rising], selection_penalty=0.0)
    repaired.fit_reml(X, typed, sample_weight=drifted).apply_shape_postfit(X, sample_weight=drifted)
    assert np.all(np.diff(repaired.predict(pd.DataFrame({"x": np.arange(11.0)}))) >= -1e-12)


@pytest.mark.parametrize("discrete", [False, True])
def test_the_smoothing_search_keeps_one_constant_past_the_solvers_clip(discrete):
    """Pins REML smoothing parity across the working clip for curves ending in zero runs,
    as dropping the saturated term on one side of the clip shifts the chosen EDF."""
    x, trials = np.linspace(0.0, 1.0, 100), np.full(100, 50.0)
    chance = 1.0 / (1.0 + np.exp(14.0 * x - 1.0 - 1.6 * np.sin(10.0 * x)))
    yes = np.random.default_rng(0).binomial(50, chance).astype(float)
    X = pd.DataFrame({"x": x})
    terms = [sg.s("x", k=8)]
    options = {"family": "binomial", "terms": terms, "selection_penalty": 0.0, "discrete": discrete}
    model = sg.SuperGLM(**options).fit_reml(X, yes / trials, sample_weight=trials)
    rows = sg.SuperGLM(**options).fit_reml(*_written_out(X, yes, trials))
    assert model._reml_result.converged
    assert model.result.effective_df == pytest.approx(rows.result.effective_df, abs=1e-5)
    np.testing.assert_allclose(model.predict(X), rows.predict(X), rtol=1e-5)


def test_a_share_past_the_solvers_clip_keeps_its_binomial_constant():
    """Pins log-likelihood and deviance for rare-event shares past the 1e-7 working clip,
    as omitting ``log C(n, k)`` on held rows shifts log-likelihood by about 130."""
    X, trials = pd.DataFrame({"x": np.arange(3.0)}), np.full(3, 1e10)
    yes = np.array([1.0, 3.0, 8.0])
    model = sg.SuperGLM(family="binomial", features={}).fit(X, yes / trials, sample_weight=trials)
    found = model.metrics(X.copy(), yes / trials, sample_weight=trials)
    at = float(np.mean(yes))  # At p ~ 1e-9, Binomial(1e10, p) matches Poisson to ~10 digits.
    want = float(np.sum(stats.poisson.logpmf(yes, at)))
    assert found.log_likelihood == pytest.approx(want, rel=1e-6)
    exact = 2.0 * float(np.sum(yes * np.log(yes / at) - yes + at))
    assert found.deviance == pytest.approx(exact, rel=1e-6)
    assert model.result.deviance == pytest.approx(exact, rel=1e-6)


def test_the_compiled_rows_hold_the_deviance_of_a_share():
    """Pins the compiled-block deviance path at ``MIN_ROWS`` for multi-trial proportions,
    as the 0/1 Bernoulli kernel omits the saturated-model term."""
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
    """Pins separation detection on proportions so a level with interior shares (3 of 10)
    keeps a finite effect and only the all-zero level is flagged as separated."""
    X = pd.DataFrame({"g": ["a", "a", "b", "c", "c"]})
    trials, yes = np.array([20.0, 30.0, 10.0, 40.0, 5.0]), np.array([6.0, 12.0, 3.0, 0.0, 0.0])
    model = sg.SuperGLM(family="binomial", terms=[sg.cat("g", base="a")], selection_penalty=0.0)
    with pytest.warns(sg.SeparationWarning, match="'c'") as said:
        model.fit(X, yes / trials, sample_weight=trials)
    assert "1 categorical level" in str(said[0].message)
    assert model.predict(X)[2] == pytest.approx(0.3, rel=1e-8)


def test_both_sides_of_a_comparison_read_typed_shares_alike(fitted):
    """NEON: A model equals its own stored predictions, and meets another family, on shares of three
    decimals and trials from arithmetic. Read by the binomial side alone they were taken for two
    different sets of rows, and every such comparison was refused."""
    X, yes, trials, model = fitted
    share, count = np.round(yes / trials, 3), trials * 0.1 * 10.0
    other = sg.SuperGLM(family="gaussian", terms=["x"]).fit(X, yes / trials, sample_weight=trials)
    own = sg.compare(model, model.predict(X), X, share, sample_weight=count, which="squared_error")
    assert own.overall["mean_diff"] == 0.0
    for which in ("squared_error", "crps"):
        given = sg.compare(model, other, X, share, sample_weight=count, which=which)
        exact = sg.compare(model, other, X, yes / trials, sample_weight=trials, which=which)
        assert given.overall["mean_diff"] == exact.overall["mean_diff"]
    chart = sg.crps_by_threshold(model, X, share, b=other, sample_weight=count)
    exact = sg.crps_by_threshold(model, X, yes / trials, b=other, sample_weight=trials)
    assert chart.totals["b"]["crps"] == exact.totals["b"]["crps"]


def test_the_editor_knows_the_rows_of_a_fit_whose_trials_came_from_arithmetic():
    """NEON: The fit read 3.0000000000000004 trials as 3. Compared with the number typed, the editor took
    the model's own rows for others and asked for a refit."""
    X = pd.DataFrame({"x": np.linspace(0.0, 1.0, 60)})
    term = sg.s("x", k=5, constraint=sg.Constraint.fit.increasing)
    model = sg.SuperGLM(family="binomial", terms=[term], selection_penalty=0.0)
    model.fit(X, np.repeat([0.667, 0.333], 30), sample_weight=np.full(60, 0.1 * 3 * 10))
    assert rule_cost_job(EditorSession.from_model(model), "x", 0)()["available"]
