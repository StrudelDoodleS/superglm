"""Contract and accuracy tests for ``MultinomialLSS``: derivatives, binomial/Poisson identities, intervals, scoring and edge cases."""

import pickle
import warnings

import mpmath as mp
import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional.kernels._curvature_direction import packed_tuples
from superglm.distributional.kernels.multinomial import (
    _rows,
    evaluate_multinomial_rows,
    multinomial_natural_derivatives,
)

CLASSES = ("Basic", "Plus", "Top cover")


def book(n=1500, seed=3):
    """Generate synthetic three-class data with a smooth age effect and a four-level area factor."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.uniform(18, 80, n), "area": rng.choice(list("ABCD"), n)})
    plus = -0.5 + 0.03 * (X.age - 45) + 0.4 * (X.area == "B")
    top = -1.0 + 0.8 * np.sin(X.age / 10) - 0.5 * (X.area == "C")
    p = np.exp(np.column_stack([0 * plus, plus, top]))
    p /= p.sum(axis=1, keepdims=True)
    drawn = (rng.uniform(size=n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
    return X, pd.Series(np.array(CLASSES)[drawn], name="cover")


def model(family, *terms, **options):
    return sg.SuperLSS(family, *family.all_odds(*terms), **options)


def test_rows_match_the_likelihood_written_out_to_the_fourth_derivative():
    """Row log-likelihoods and natural derivatives through order 4 must match arbitrary-precision differentiation."""
    counts, weight = np.array([[2.0, 0.0, 3.0, 1.0], [0.0, 1.0, 0.0, 0.0]]), np.array([1.5, 0.7])
    odds = np.array([[0.3, 2.0, 1.1], [4.0, 0.02, 0.6]])
    value, score, hessian, valid = evaluate_multinomial_rows(counts, odds, weight)
    third = np.empty((2, 10))
    _rows(
        *(np.array(a, order="C") for a in (counts.T, weight, odds.T)),
        *(0, 2, 3, value.copy(), score.copy(), hessian.copy(), third),
    )
    got = {1: score, 2: hessian, 3: third}
    got[4] = multinomial_natural_derivatives(counts, odds, weight, 4)
    assert valid.all()
    np.testing.assert_allclose(third, multinomial_natural_derivatives(counts, odds, weight, 3))
    for i in range(2):

        def law(*o, i=i):
            y = [mp.mpf(v) for v in counts[i]]
            total = 1 + sum(o)
            return mp.mpf(weight[i]) * (
                sum(a * mp.log(b) for a, b in zip(y, o)) - sum(y) * mp.log(total)
            )

        at = tuple(mp.mpf(v) for v in odds[i])
        assert value[i] == pytest.approx(float(law(*at)), rel=1e-14)
        for order, channel in got.items():
            for column, key in enumerate(packed_tuples(3, order)):
                want = mp.diff(law, at, tuple(key.count(j) for j in range(3)))
                assert channel[i, column] == pytest.approx(float(want), rel=1e-9)


def test_a_level_of_one_class_keeps_the_digits_of_its_curvature():
    """Near probability 1, log-odds curvature and higher derivatives must retain relative accuracy without sign loss."""
    # On the log-odds scale where every observation is in one class, derivatives scale with m p (1 - p) (~1e-13 here).
    counts, odds, one = np.array([[9.0, 0.0, 0.0]]), np.exp([[30.0, -5.0]]), np.ones(1)
    _, score, hessian, _ = evaluate_multinomial_rows(counts, odds, one)
    natural = [
        score,
        hessian,
        *(multinomial_natural_derivatives(counts, odds, one, k) for k in (3, 4)),
    ]
    scaled = [channel[0, 0] * odds[0, 0] ** k for k, channel in enumerate(natural, start=1)]
    rest = (1.0 + odds[0, 1]) / (1.0 + odds.sum())
    p = 1.0 - rest
    for shares, want in (
        ((1, 1), 1.0),
        ((1, 3, 1), 1.0 - 2.0 * p),
        ((1, 7, 6, 1), 1.0 - 6.0 * p * rest),
    ):
        assert np.dot(shares, scaled[: len(shares)]) == pytest.approx(
            -9.0 * p * rest * want, rel=1e-13
        )


@pytest.mark.parametrize("discrete", [False, True])
def test_two_classes_are_the_binomial(discrete):
    """With two classes, MultinomialLSS predictions, SEs, EDF, intervals and fixed-lambda fits must match binomial SuperGLM."""
    X, y = book()
    X, y = X[y != "Top cover"].reset_index(drop=True), y[y != "Top cover"].reset_index(drop=True)
    terms = [sg.s("age"), sg.cat("area")]
    ours = model(sg.MultinomialLSS(CLASSES[:2]), *terms, discrete=discrete).fit_reml(X, y)
    theirs = sg.SuperGLM(family="binomial", terms=terms, discrete=discrete)
    theirs.fit_reml(X, (y == "Plus").astype(float), reml_tol=1e-9)
    np.testing.assert_allclose(ours.predict(X)["Plus"], theirs.predict(X), rtol=1e-5)
    link, errors = ours.predict_link(X, se_fit=True)
    want_link, want_errors = theirs.predict_link(X, se_fit=True)
    np.testing.assert_allclose(link["Plus"], want_link, atol=2e-5)
    np.testing.assert_allclose(errors["Plus"], want_errors, rtol=1e-4)
    assert ours.summary().edf.sum() == pytest.approx(theirs.result.effective_df, rel=1e-4)
    interval, want = ours.mean_interval(X)["Plus"], theirs.mean_interval(X)
    np.testing.assert_allclose(interval[list(want)], want, rtol=1e-4)
    # Scalar lambdas= must match a scalar spline_penalty= in SuperGLM.
    ours.fit(X, y, lambdas=0.7, inner_tol=1e-10)
    theirs = sg.SuperGLM(family="binomial", terms=terms, discrete=discrete, spline_penalty=0.7)
    theirs.fit(X, (y == "Plus").astype(float), tol=1e-12)
    np.testing.assert_allclose(ours.predict(X)["Plus"], theirs.predict(X), rtol=1e-6)


def test_a_group_without_a_class_follows_that_classs_shared_curve():
    """A FactorSmooth(basis='sz') group missing one class must match binomial SuperGLM for two classes and, with three classes, drop only the missing class's curve while keeping finite draws."""
    X, y = book()
    inside = (X.area == "D").to_numpy()
    y = y.where(~inside | (y != "Plus"), "Top cover")  # No customer in area D has Plus.
    curves = (
        sg.s("age", kind="ps"),
        sg.interaction(sg.FactorSmooth("age", group="area", basis="sz")),
    )
    two = (y != "Top cover").to_numpy()
    binomial = sg.SuperGLM(family="binomial", terms=list(curves))
    with pytest.warns(sg.SeparationWarning, match="'D' .every response 0"):
        ours = model(sg.MultinomialLSS(CLASSES[:2]), *curves).fit_reml(X[two], y[two])
        binomial.fit_reml(X[two], (y[two] == "Plus").astype(float), reml_tol=1e-9)
    for own, want in zip(ours.predict_link(X, se_fit=True), binomial.predict_link(X, se_fit=True)):
        np.testing.assert_allclose(own["Plus"], want, rtol=1e-4, atol=2e-5)
    with pytest.warns(sg.SeparationWarning) as said:
        three = model(sg.MultinomialLSS(CLASSES), *curves).fit_reml(X, y)
    (text,) = [str(warning.message) for warning in said]
    assert "'Plus:age:area:sz': 1 of 4" in text and "Top_cover" not in text  # It keeps its curve.
    drawn = three.posterior_predictive(X[inside], 200)
    assert (drawn == "Plus").mean() == pytest.approx(
        three.predict(X[inside])["Plus"].mean(), rel=0.2
    )


def test_labels_and_a_table_of_counts_give_one_fit_and_named_probabilities():
    """Fitting on 1D class labels or a count table must give identical coefficients, unit-sum probabilities and matching odds."""
    X, y = book(600)
    family = sg.MultinomialLSS(CLASSES)
    labels = model(family, "age", sg.cat("area")).fit(X, y)
    table = pd.get_dummies(y, dtype=float)[["Top cover", "Basic", "Plus"]]
    counts = model(family, "age", sg.cat("area")).fit(X, table)
    assert labels.coef_ == counts.coef_
    probabilities = labels.predict(X)
    assert tuple(probabilities.columns) == CLASSES == labels.classes_
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-15)
    # With an intercept in every odds predictor, fitted probability totals equal observed class counts.
    np.testing.assert_allclose(probabilities.sum(), y.value_counts()[list(CLASSES)], rtol=1e-6)
    odds = labels.predict_parameters(X)
    assert tuple(odds.columns) == ("Plus", "Top_cover")
    np.testing.assert_allclose(odds["Top_cover"], probabilities["Top cover"] / probabilities.Basic)


@pytest.mark.parametrize("labels", [(3, 1, 2), (True, False, "unsure"), ("a b", "a-b", "class")])
def test_labels_of_any_kind_keep_their_order_and_come_back(labels):
    """Integer, boolean and space/hyphenated labels must preserve declared order, predictions and valid parameter names."""
    X, y = book(400)
    given = y.map(dict(zip(CLASSES, labels, strict=True)))
    family = sg.MultinomialLSS(labels)
    fitted = model(family, "age").fit(X, given)
    assert fitted.classes_ == labels == tuple(fitted.predict(X).columns)
    named = model(sg.MultinomialLSS(CLASSES), "age").fit(X, y)
    np.testing.assert_array_equal(fitted.predict(X), named.predict(X))
    column = model(family, "age").fit(X, given.astype("category"))
    np.testing.assert_array_equal(column.predict(X), named.predict(X))
    assert all(p.name.isidentifier() for p in family.parameters)


def test_counts_with_factors_are_the_poisson_model_with_a_factor_for_the_row():
    """Multinomial count fits must match the equivalent Poisson log-linear model and recover observed shares for one factor."""
    rng = np.random.default_rng(8)
    cells = pd.DataFrame([(a, b) for a in "xyz" for b in "uvwt"], columns=["a", "b"])
    counts = pd.DataFrame(rng.poisson(20.0, (12, 3)), columns=CLASSES)
    ours = model(sg.MultinomialLSS(CLASSES), sg.cat("a", base="x"), sg.cat("b", base="u"))
    ours.fit(cells, counts, inner_tol=1e-10)
    # Poisson-multinomial equivalence: conditioning a Poisson model with row intercepts on row totals gives the same likelihood.
    long = cells.assign(row=[f"r{i}" for i in range(12)]).loc[np.repeat(np.arange(12), 3)]
    long["cover"] = np.tile(CLASSES, 12)
    named = {}
    for cover in CLASSES[1:]:
        at = long.cover == cover
        named |= {f"{cover}:{v}": at & (long[c] == v) for c, v in zip("aabbb", "yzvwt")}
    long = long.assign(**{name: column.astype(float) for name, column in named.items()})
    poisson = sg.SuperGLM(
        family="poisson",
        terms=[sg.cat("row", base="r0"), sg.cat("cover", base="Basic"), *named],
    ).fit(long, counts.to_numpy(dtype=float).ravel())
    fitted = poisson.predict(long).reshape(12, 3)
    np.testing.assert_allclose(fitted.sum(axis=1), counts.sum(axis=1), rtol=1e-6)
    shares = fitted / fitted.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(ours.predict(cells), shares, rtol=1e-6)
    # With a single categorical factor, fitted probabilities equal the empirical class shares per level.
    one = model(sg.MultinomialLSS(CLASSES), sg.cat("a")).fit(cells, counts, inner_tol=1e-10)
    observed = counts.groupby(cells.a).sum()
    observed = observed.div(observed.sum(axis=1), axis=0).loc[cells.a]
    np.testing.assert_allclose(one.predict(cells), observed, rtol=1e-8)


def test_the_reference_class_changes_nothing_without_a_penalty():
    """Without smoothing penalties, changing the reference class must leave predicted probabilities and intervals unchanged."""
    X, y = book(800)
    fits = [
        model(sg.MultinomialLSS(CLASSES, reference=r), "age", sg.cat("area")).fit(
            X, y, inner_tol=1e-10
        )
        for r in CLASSES
    ]
    for other in fits[1:]:
        np.testing.assert_allclose(other.predict(X), fits[0].predict(X), rtol=1e-8)
        np.testing.assert_allclose(other.mean_interval(X), fits[0].mean_interval(X), rtol=1e-6)


def test_an_offset_and_terms_of_one_classs_own():
    """Class-specific predictors and log-odds offsets via odds() must give the expected predictions and link columns."""
    X, y = book(500)
    X["known"] = 0.02 * (X.age - 45)  # Fixed part of Plus's log odds absorbed by the offset.
    family = sg.MultinomialLSS(CLASSES)
    top = family.odds("Top cover", sg.cat("area"))
    free = sg.SuperLSS(family, family.odds("Plus", "age"), top).fit(X, y, inner_tol=1e-10)
    given = sg.SuperLSS(family, family.odds("Plus", "age", offset="known"), top)
    given.fit(X, y, inner_tol=1e-10)
    np.testing.assert_allclose(given.predict(X), free.predict(X), rtol=1e-8)
    link = free.predict_link(X)
    assert link["Top_cover"].nunique() == 4 and link["Plus"].nunique() == 500


def test_frequency_weights_are_repeated_rows():
    """Integer frequency weights must produce the same predicted probabilities as repeating each row."""
    X, y = book(300)
    weight = np.arange(300) % 3
    options = dict(weight_semantics="frequency")
    whole = model(sg.MultinomialLSS(CLASSES), "age", **options).fit(X, y, sample_weight=weight)
    at = np.repeat(np.arange(300), weight)
    rows = X.iloc[at].reset_index(drop=True), y.iloc[at].reset_index(drop=True)
    repeated = model(sg.MultinomialLSS(CLASSES), "age", **options).fit(*rows)
    np.testing.assert_allclose(whole.predict(X), repeated.predict(X), rtol=1e-9)


def test_a_level_without_a_class_or_without_the_reference_is_named():
    """Levels missing a class or the reference must trigger SeparationWarning, predict near-zero shares and withhold only absent-class SEs."""
    X, y = book(900)
    y[(X.area == "B") & (y == "Top cover")] = "Basic"
    y[(X.area == "D") & (y == "Basic")] = "Plus"
    with pytest.warns(sg.SeparationWarning) as caught:
        fitted = model(sg.MultinomialLSS(CLASSES), "age", sg.cat("area")).fit(X, y)
    text = " ".join(str(w.message) for w in caught)
    assert "Top_cover:area" in text and "Plus:area" in text and "reference class" in text
    with pytest.warns(sg.SeparationWarning):
        p = fitted.predict(X)
    assert p.loc[X.area == "B", "Top cover"].max() < 1e-4
    assert p.loc[X.area == "D", "Basic"].max() < 1e-4
    # With the factor alone, each level recovers its empirical shares and binomial SEs, with NaN SE only where a class is absent.
    with pytest.warns(UserWarning):
        alone = model(sg.MultinomialLSS(CLASSES), sg.cat("area")).fit(X, y)
        interval = alone.mean_interval(pd.DataFrame({"area": list("ABCD")})).swaplevel(axis=1)
    counts = pd.crosstab(X.area, y)[list(CLASSES)].to_numpy()
    seen = counts / counts.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(interval["mean"], seen, atol=1e-4)
    error = np.sqrt(seen * (1.0 - seen) / counts.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(interval["mean_se"], np.where(counts, error, np.nan), rtol=1e-3)


def test_a_level_without_the_reference_is_finite_where_another_odds_is_shared():
    """Keep finite standard errors for a multinomial level lacking the reference class when a shared odds anchors it.

    If this fails, the level raises a false separation warning, is refused under ``separation="error"``,
    and leaves its mean interval blank despite matching the closed-form shares and delta-method SEs.
    """
    counts = np.array([[210, 170, 120], [0, 7, 5]])
    X, f = pd.DataFrame({"branch": ["main", "small"]}), sg.MultinomialLSS(CLASSES)
    rows, plus = counts.sum(axis=1), counts[:, 1] / counts.sum(axis=1)
    rest = (rows - counts[:, 1]).sum()
    basic = counts[:, 0].sum() / rest  # The split of the other two classes, one for both branches.
    shares = np.column_stack([(1 - plus) * basic, plus, (1 - plus) * (1 - basic)])
    of_plus, of_basic = plus * (1 - plus) / rows, basic * (1 - basic) / rest
    errors = np.sqrt(
        np.column_stack(
            [
                basic**2 * of_plus + (1 - plus) ** 2 * of_basic,
                of_plus,
                (1 - basic) ** 2 * of_plus + (1 - plus) ** 2 * of_basic,
            ]
        )
    )
    odds = f.odds("Plus", sg.cat("branch")), f.odds("Top cover")
    with warnings.catch_warnings():
        warnings.simplefilter("error", sg.SeparationWarning)
        fitted = sg.SuperLSS(f, *odds, separation="error").fit(X, counts)
        interval = fitted.mean_interval(X).swaplevel(axis=1)
    np.testing.assert_allclose(interval["mean"], shares, rtol=1e-6)
    np.testing.assert_allclose(interval["mean_se"], errors, rtol=1e-6)
    # With a branch effect in both odds they rise without limit together.
    with pytest.warns(sg.SeparationWarning, match="branch"):
        model(f, sg.cat("branch")).fit(X, counts)


@pytest.mark.pins_behaviour
def test_a_level_without_the_reference_is_named_where_other_terms_rise_with_it():
    """Pin that a level lacking the reference class stays flagged when another odds' terms can rise with it.

    Top cover can rise in the north and fall equally for agents, lifting Plus and Top cover
    together on the small branch while lowering only the absent class elsewhere. If this fails,
    true separation passes ``separation="error"`` without warning and reports a finite standard error.
    """
    X = pd.DataFrame(
        {
            "branch": ["main", "main", "small", "main"],
            "region": ["S", "N", "N", "S"],
            "channel": ["web", "agent", "web", "agent"],
        }
    )
    counts = np.array([[170, 110, 50], [120, 80, 55], [0, 7, 5], [12, 3, 0]])
    f = sg.MultinomialLSS(CLASSES)
    odds = (
        f.odds("Plus", sg.cat("branch")),
        f.odds("Top cover", sg.cat("region"), sg.cat("channel")),
    )
    with pytest.raises(sg.SeparationError, match="branch"):
        sg.SuperLSS(f, *odds, separation="error").fit(X, counts)
    with pytest.warns(sg.SeparationWarning, match="branch"):
        fitted = sg.SuperLSS(f, *odds).fit(X, counts)
    with pytest.warns(UserWarning):
        shown = fitted.predict_link(X, se_fit=True)[1]["Plus"]
    np.testing.assert_array_equal(np.isnan(shown), X.branch == "small")


@pytest.mark.parametrize("term", ["flag", sg.cat("flag")], ids=["number", "factor"])
@pytest.mark.parametrize(
    "counts",
    [
        [(30, 20, 10, 40), (0, 60, 40, 0)],  # The reference and another never at 1.
        [(0, 40, 30, 10), (40, 60, 0, 10)],  # The reference never at 0, another never at 1.
        [(30, 40, 30, 5), (0, 60, 0, 0)],  # One class alone at 1.
        [(30, 5, 0, 0), (0, 0, 40, 50)],  # Two classes at 0, the other two at 1.
    ],
)
def test_beside_missing_classes_the_others_keep_their_errors_and_draws(counts, term):
    """Across missing-class patterns on a factor or two-value number, present classes must keep binomial standard errors, absent or sole classes must have NaN errors, and posterior_predictive must draw only observed classes."""
    counts, classes = np.array(counts), np.array(list("ABCD"))
    X = pd.DataFrame({"flag": np.repeat([0.0, 1.0], counts.sum(axis=1))})
    y = np.concatenate([np.repeat(classes, row) for row in counts])
    both = pd.DataFrame({"flag": [0.0, 1.0]})
    with pytest.warns(UserWarning):
        fitted = model(sg.MultinomialLSS(classes), term).fit(X, y)
        interval = fitted.mean_interval(both).swaplevel(axis=1)
        drawn = fitted.posterior_predictive(both, 400)
    seen = counts / counts.sum(axis=1, keepdims=True)
    error = np.sqrt(seen * (1.0 - seen) / counts.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(interval["mean"], seen, atol=1e-4)
    np.testing.assert_allclose(interval["mean_se"], np.where(error, error, np.nan), rtol=1e-3)
    for value in (0, 1):
        assert set(drawn[:, value]) == set(classes[counts[value] > 0])


def test_classes_told_apart_perfectly_are_fitted_with_a_warning():
    """Complete separation by a numeric covariate must warn on convergence while still separating the fitted probabilities."""
    X, _ = book(300)
    y = pd.Series(np.select([X.age < 35, X.age < 60], CLASSES[:2], CLASSES[2]))
    with pytest.warns(sg.ConvergenceWarning, match="apart perfectly"):
        p = model(sg.MultinomialLSS(CLASSES), "age").fit(X, y).predict(X)
    assert (p.to_numpy()[y.to_numpy()[:, None] == np.array(CLASSES)] > 0.5).all()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda y: y.replace({"Plus": "Basic"}), "'Plus'"),
        (lambda y: y.replace({"Basic": "Plus"}), "'Basic'"),
        (lambda y: y.where(y.index != 4, "Silver"), "row 4 is 'Silver'"),
        (lambda y: y.where(y.index != 7), "row 7 is nan"),
    ],
)
def test_a_class_without_rows_and_an_unknown_label_are_refused_by_name(change, message):
    """Absent training classes, unknown labels and missing labels must raise ValueError naming the offending class or row."""
    X, y = book(200)
    with pytest.raises(ValueError, match=message):
        model(sg.MultinomialLSS(CLASSES), "age").fit(X, change(y))


def test_declarations_that_cannot_be_read_are_refused():
    """Invalid class lists, unknown references and odds() on the reference class must raise ValueError."""
    with pytest.raises(ValueError, match="two or more"):
        sg.MultinomialLSS(("a",))
    with pytest.raises(ValueError, match="'z'"):
        sg.MultinomialLSS(CLASSES, reference="z")
    with pytest.raises(ValueError, match="'Basic'"):
        sg.MultinomialLSS(CLASSES).odds("Basic", "age")


@pytest.fixture(scope="module")
def fitted():
    X, y = book(1200)
    return X, y, model(sg.MultinomialLSS(CLASSES), sg.s("age"), sg.cat("area")).fit_reml(X, y)


def test_log_and_brier_scores_are_those_of_the_probabilities(fitted):
    """Log and Brier scores must match their definitions on single labels and average over individual outcomes on count rows."""
    X, y, cover = fitted
    p, hit = cover.predict(X).to_numpy(), y.to_numpy()[:, None] == np.array(CLASSES)
    scores = cover.scores(X, y, which=("log", "brier"))
    np.testing.assert_allclose(scores["log"], -np.log(p[hit]), rtol=1e-12)
    np.testing.assert_allclose(scores["brier"], ((p - hit) ** 2).sum(axis=1), rtol=1e-12)
    # Count rows score as the mean Brier score across their individual observations.
    counts = pd.DataFrame([[2.0, 1.0, 0.0], [0.0, 0.0, 3.0]], columns=CLASSES)
    of_class = 1.0 - 2.0 * p[:2] + (p[:2] ** 2).sum(axis=1, keepdims=True)
    found = cover.scores(X.iloc[:2], counts, which=("brier",))["brier"]
    np.testing.assert_allclose(found, (of_class * counts.to_numpy()).sum(axis=1) / 3.0)


def test_the_calibration_table_of_each_class_counts_labels_and_tables_alike(fitted):
    """Per-class calibration must match expected/observed totals and agree across single labels, count tables and frequency weights."""
    X, y, cover = fitted
    checks = cover.calibration(X, y, n_redraws=99)
    assert tuple(checks) == CLASSES
    for label, check in checks.items():
        assert check.actual.sum() == (y == label).sum() and check.rows.sum() == len(y)
        assert check.expected.sum() == pytest.approx(cover.predict(X)[label].sum())
        assert check.outside == 0  # Fitted on the same rows, so every group stays inside the band.
        wrong = cover.calibration(X, y.where(y != label, CLASSES[0]), n_redraws=99)
        assert label == CLASSES[0] or wrong[label].outside > 0
    # Doubling counts in one row must match duplicating the observation rows.
    twins = pd.concat([X, X], ignore_index=True), pd.concat([y, y], ignore_index=True)
    counts = 2.0 * pd.get_dummies(y, dtype=float)[list(CLASSES)]
    pairs, rows = (cover.calibration(*data, n_redraws=19) for data in ((X, counts), twins))
    np.testing.assert_allclose(pairs["Plus"].actual, rows["Plus"].actual)
    np.testing.assert_allclose(pairs["Plus"].expected, rows["Plus"].expected)
    # Frequency-weighted aggregated rows must match unaggregated rows in totals and band width.
    few = pd.concat([X.area, y], axis=1).value_counts().rename("n").reset_index()
    kinds = model(sg.MultinomialLSS(CLASSES), sg.cat("area"), weight_semantics="frequency")
    given = few[["area"]], few["cover"]
    short = kinds.fit(*given, sample_weight=few["n"]).calibration(*given, sample_weight=few["n"])
    whole = kinds.fit(X, y).calibration(X, y)
    for label in CLASSES:
        np.testing.assert_allclose(short[label].actual, whole[label].actual)
        band, wanted = (each[label].upper - each[label].lower for each in (short, whole))
        np.testing.assert_allclose(band, wanted, rtol=0.25)


@pytest.mark.parametrize("term", ["cat", "numeric", "spline"])
def test_blanks_read_the_average_customer_of_a_count_table(term):
    """Weight ``missing="average"`` and spline geometry by row totals so a count table matches individual rows.

    If this fails, unweighted table rows misprice blanks (28% instead of 13% for the third class)
    and shift spline knots and centring away from the individual-observation fit.
    """
    counts = np.array([[540, 270, 90], [10, 30, 60], [40, 25, 15]])
    X = pd.DataFrame({"channel": ["web", "broker", None], "x": [0.0, 1.0, np.nan]})
    if term == "spline":
        X = pd.DataFrame({"x": [*np.arange(20.0), np.nan]})
        counts = np.random.default_rng(4).integers(5, 40, (21, 3)) * np.r_[1:21, 4][:, None]
    each = np.repeat(np.arange(len(X)), counts.sum(axis=1))
    labels = np.concatenate([np.repeat(CLASSES, row) for row in counts])
    build = {
        "cat": lambda: sg.cat("channel", missing="average"),
        "numeric": lambda: sg.term("x", sg.Numeric(missing="average")),
        "spline": lambda: sg.s("x", k=5, missing="average"),
    }[term]
    how = "fit_reml" if term == "spline" else "fit"
    table, single = (
        getattr(model(sg.MultinomialLSS(CLASSES), build()), how)(rows, y).predict(X).to_numpy()
        for rows, y in ((X, counts), (X.iloc[each].reset_index(drop=True), labels))
    )
    np.testing.assert_allclose(table, single, rtol=1e-6)
    if term != "spline":
        left = counts - counts.sum(axis=1, keepdims=True) * table
        design = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 0.1]])
        np.testing.assert_allclose(design.T @ left, 0.0, atol=1e-4)
        log_odds = np.log(table[:, 1:] / table[:, :1])
        np.testing.assert_allclose(log_odds[2], 0.9 * log_odds[0] + 0.1 * log_odds[1], rtol=1e-6)


def test_simulated_classes_follow_the_probabilities(fitted):
    """Posterior predictive class draws must match fitted probabilities and widen book totals under parameter uncertainty."""
    X, _, cover = fitted
    few, p = X.iloc[:4], cover.predict(X)
    drawn = cover.posterior_predictive(few, 4000, parameter_uncertainty=False)
    for label in CLASSES:
        np.testing.assert_allclose((drawn == label).mean(axis=0), p[label].iloc[:4], atol=0.035)
    # Book-level total with parameter uncertainty should be centred near expected count and wider than binomial noise alone.
    total = cover.posterior_predictive(X, 400, reduce=lambda block: (block == "Plus").sum(axis=1))
    own = np.sqrt((p["Plus"] * (1.0 - p["Plus"])).sum())
    assert abs(total.mean() - p["Plus"].sum()) < 0.5 * own
    assert own < total.std() < 2.0 * own


def test_a_table_without_rows_gives_an_interval_without_rows(fitted):
    """Calling mean_interval() on an empty DataFrame must return a zero-row table with the same (class, figure) columns rather than failing."""
    X, _, cover = fitted
    pd.testing.assert_frame_equal(cover.mean_interval(X[:0]), cover.mean_interval(X)[:0])


def test_a_curve_of_probabilities_along_a_covariate(fitted):
    """mean_curve() must sweep numeric and categorical covariates identically to calling mean_interval() on the sweep grid."""
    X, _, cover = fitted
    curve = cover.mean_curve({"area": "B"}, "age", n_points=5)
    assert curve.index.name == "age" and curve.index[0] == X.age.min()
    grid = pd.DataFrame({"age": curve.index, "area": "B"})
    np.testing.assert_array_equal(curve, cover.mean_interval(grid))
    np.testing.assert_allclose(curve.xs("mean", axis=1, level=1), cover.predict(grid))
    assert (curve["Plus"]["mean_lower"] < curve["Plus"]["mean"]).all()
    assert list(cover.mean_curve({"age": 40.0}, "area").index) == list("ABCD")


def test_rating_tables_give_the_odds_of_each_class_and_say_how_to_read_them(fitted):
    """Rating tables must export odds relativities per non-reference class with the odds-to-probability conversion note."""
    X, _, cover = fitted
    payload = cover.rating_table_payload(X)
    assert set(payload.blocks()) == {f"{c}:{t}" for c in ("Plus", "Top_cover") for t in X}
    assert any("1 + the sum" in note for note in payload.notes)
    odds = cover.predict_parameters(pd.DataFrame({"age": [40.0, 40.0], "area": ["A", "C"]}))
    for table in payload.parameters:
        area = table.main_effects[1].table.set_index("area").Relativity
        moved = odds[table.parameter][1] / odds[table.parameter][0]
        assert moved == pytest.approx(area["C"] / area["A"], rel=1e-12)


def test_a_saved_model_and_its_python_predict_alike(fitted):
    """Pickled models and to_python() exports must preserve classes_ and reproduce predicted probabilities."""
    X, y, cover = fitted
    again = pickle.loads(pickle.dumps(cover))
    np.testing.assert_array_equal(again.predict(X), cover.predict(X))
    assert again.classes_ == CLASSES
    run = {"X": X, "y": y}
    exec(cover.to_python(), run)
    np.testing.assert_allclose(run["model"].predict(X), cover.predict(X), rtol=1e-12)


@pytest.mark.parametrize(
    "ask",
    [
        lambda m, X, y: m.predict_quantile(X, 0.5),
        lambda m, X, y: m.predict_cdf(X, np.zeros(len(X))),
        lambda m, X, y: m.residuals(X, y),
        lambda m, X, y: m.actual_expected(X, y, "age"),
        lambda m, X, y: m.risk_curves({}, "age"),
        lambda m, X, y: m.scores(X, y),
        lambda m, X, y: m.posterior_bounds(X, "mean"),
    ],
)
def test_what_classes_have_not_got_is_refused_in_one_sentence(fitted, ask):
    """Scalar-only diagnostics and prediction methods must refuse MultinomialLSS with a clear NotImplementedError."""
    X, y, cover = fitted
    with pytest.raises(NotImplementedError, match="model of classes"):
        ask(cover, X, y)
