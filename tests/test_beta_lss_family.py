"""Tests for ``BetaLSS``: row likelihoods against mpmath and SciPy, factorised fits, separation and precision warnings, checks with boundary masses and editor tables."""

import warnings
from itertools import combinations_with_replacement

import joblib
import mpmath as mp
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, special, stats

import superglm as sg
from superglm.distributional.checks.scores import crps_closed_form, crps_numeric
from superglm.distributional.family import COMPLETE_OBSERVATION, point_masses
from superglm.distributional.kernels import beta as kernel
from superglm.distributional.weights import UnsupportedLikelihoodContractError
from superglm.editor.lss.laws import amount_scale, law_tables
from superglm.editor.lss.panel import amount_axis
from superglm.evaluation._law import mixed_measures
from superglm.evaluation._tail import exceedance_probability, row_chance_above
from tests.test_declared_scalar_adapter import weights

PLAIN, BOTH = sg.BetaLSS(), sg.BetaLSS(zeros=True, ones=True)
FAMILIES = (PLAIN, sg.BetaLSS(zeros=True), sg.BetaLSS(ones=True), BOTH)
# Hours asleep as a share of the day, a U-shaped share, shares close to 0 and to 1, almost no scatter.
THETA = np.array(
    [
        [0.33, 40.0, 0.1, 0.02],
        [0.5, 0.3, 2.0, 5.0],
        [0.002, 5.0, 0.5, 1e-3],
        [0.998, 5e3, 1e-4, 0.7],
        [0.4, 1e6, 0.3, 0.3],
    ]
)


def _own(family, theta=THETA):
    """``theta`` cut to ``family``'s parameters."""
    return theta[:, [0, 1, *([2] * family.zeros), *([3] * family.ones)]]


def _evaluate(family, y, theta, order=2):
    plan = family.bind_likelihood(
        np.asarray(y, dtype=float), weights(np.ones(len(y))), COMPLETE_OBSERVATION
    )
    return family.evaluate_natural(plan.exact_response, theta, plan, derivative_order=order), plan


def _log_law(family, y):
    """The exact log law of one amount as an mpmath function of the natural parameters."""

    def law(mean, precision, *odds):
        whole = 1 + sum(odds)
        if y in (0.0, 1.0):
            return mp.log(odds[0 if y == 0.0 else -1] / whole)
        a, b = mean * precision, (1 - mean) * precision
        inside = (a - 1) * mp.log(mp.mpf(y)) + (b - 1) * mp.log(1 - mp.mpf(y))
        return inside + mp.loggamma(precision) - mp.loggamma(a) - mp.loggamma(b) - mp.log(whole)

    return law


def _book(n=3000, seed=1, *, zero=0.2, one=0.3):
    """Shares by age and region with masses at 0 and 1; the true parameters beside them."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.uniform(-1, 1, n), "region": rng.choice(list("abc"), n)})
    age, b = X["age"].to_numpy(), (X["region"] == "b").to_numpy()
    mean, precision = special.expit(0.2 + 0.8 * age + 0.4 * b), np.exp(2.0 + 0.6 * b)
    odds = zero * np.exp(0.7 * b - 0.3 * age), one * np.exp(0.9 * age)
    theta = np.column_stack([mean, precision, *odds])
    u, whole = rng.random(n), 1.0 + sum(odds)
    y = rng.beta(mean * precision, (1.0 - mean) * precision)
    y = np.where(u < odds[0] / whole, 0.0, np.where(u < sum(odds) / whole, 1.0, y))
    return X, y, theta


def _terms():
    return ["age", sg.cat("region", base="a")]


# -- the row law -----------------------------------------------------------------------------------


@pytest.mark.parametrize("family", FAMILIES, ids=repr)
def test_row_law_and_two_derivatives_match_mpmath(family):
    """A wrong log-likelihood, score or Hessian would send fits and standard errors to the wrong solution."""
    for theta in _own(family):
        spread = np.sqrt(theta[0] * (1 - theta[0]) / (1 + theta[1]))
        amounts = [min(max(theta[0] + spread, 1e-6), 1 - 1e-6), *family.point_masses]
        found, _ = _evaluate(family, amounts, np.tile(theta, (len(amounts), 1)))
        with mp.workdps(40):
            at = [mp.mpf(float(value)) for value in theta]
            # Per unit of each parameter's own size, so an entry that is almost zero is judged fairly.
            unit = np.array([theta[0] * (1 - theta[0]), *theta[1:]])
            for row, y in enumerate(amounts):
                law, k = _log_law(family, y), len(theta)
                orders = np.eye(k, dtype=int)
                score = [float(mp.diff(law, at, tuple(one))) for one in orders]
                pairs = list(combinations_with_replacement(range(k), 2))
                hessian = [float(mp.diff(law, at, tuple(orders[i] + orders[j]))) for i, j in pairs]
                assert found.reported_log_likelihood[row] == pytest.approx(
                    float(law(*at)), rel=1e-9
                )
                np.testing.assert_allclose(
                    found.score[row] * unit, score * unit, rtol=1e-8, atol=1e-10
                )
                units = np.array([unit[i] * unit[j] for i, j in pairs])
                np.testing.assert_allclose(
                    found.hessian_packed[row] * units, hessian * units, rtol=1e-8, atol=1e-10
                )


@pytest.mark.parametrize("family", FAMILIES, ids=repr)
def test_compiled_rows_and_higher_derivatives_agree_with_the_order_two_law(family):
    """Wrong third or fourth derivatives or unzeroed cross entries would break REML smoothing selection."""
    theta = _own(family)[[0, 1, 2]]
    y = np.array([0.4, 0.05, 0.01])
    if family.zeros:
        y[1] = 0.0
    if family.ones:
        y[2] = 1.0
    links = [spec.default_link for spec in family.parameters]
    eta = np.column_stack([link.link(value) for link, value in zip(links, theta.T)])
    _, plan = _evaluate(family, y, theta)
    k = theta.shape[1]
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, *eta.shape))

    def curvature(at):
        stack = np.empty((k * (k + 1) // 2 + k, len(y)))
        stack[:k] = at.T
        served, _ = family.predictor_rows(y, plan, links, False).evaluate(0, 0, len(y), stack, 2)
        assert served
        return stack[: k * (k + 1) // 2].T.copy()

    first = family.predictor_curvature_directional_derivative(y, eta, a, links, plan)
    second = family.predictor_curvature_second_directional_derivative(y, eta, a, b, links, plan)
    h = 1e-3

    def slope(at):
        near, far = (curvature(at + s * h * a) - curvature(at - s * h * a) for s in (1, 2))
        return (8 * near - far) / (12 * h)

    np.testing.assert_allclose(first, slope(eta), rtol=1e-7, atol=1e-7)
    bent = (slope(eta + h * b) - slope(eta - h * b)) / (2 * h)
    np.testing.assert_allclose(second, bent, rtol=1e-4, atol=1e-4)
    # The kernel writes every entry itself: a cross entry of the two parts is 0, not what memory held.
    jets = [np.full((len(y), size), np.nan) for size in (1, k, k * (k + 1) // 2)]
    third = np.full((len(y), k * (k + 1) * (k + 2) // 6), np.nan)
    table = kernel.share_table(y, family.zeros, family.ones)
    columns = np.array(theta.T, order="C")
    kernel.evaluate_rows(
        table, np.ones(3), columns, 0, 3, 3, jets[0][:, 0].copy(), *jets[1:], third
    )
    assert all(np.isfinite(jet).all() for jet in (*jets[1:], third))
    # A gradient pass's compiled third derivatives are those same directions.
    values = np.empty((k, len(y), k * (k + 1) // 2))
    assert family.predictor_third_rows(y, plan, links).blocks(eta, values)(0, len(y))
    np.testing.assert_allclose(np.einsum("iq,qic->ic", a, values), first, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("family", FAMILIES, ids=repr)
def test_expected_information_is_the_mean_negated_hessian(family):
    """Wrong expected Fisher information would distort Fisher-scoring fits and indefiniteness fallbacks."""
    theta = _own(family)[:1]
    law = stats.beta(theta[0, 0] * theta[0, 1], (1 - theta[0, 0]) * theta[0, 1])
    nodes, mass = np.polynomial.legendre.leggauss(200)
    y = np.concatenate([law.ppf(0.5 * (nodes + 1)), family.point_masses])
    chances = 1 / (1 + theta[0, 2:].sum())
    mass = np.concatenate([0.5 * mass * chances, theta[0, 2:] * chances])
    found, plan = _evaluate(family, y, np.repeat(theta, len(y), axis=0))
    expected = family.expected_information_natural(np.repeat(theta, len(y), axis=0), plan)[0]
    np.testing.assert_allclose(expected, -(mass @ found.hessian_packed), rtol=1e-4, atol=1e-8)


def test_law_functions_match_scipy_with_masses_at_both_ends():
    """Users would get wrong means, variances, CDFs, quantiles or expected shortfalls when 0 or 1 masses are on."""
    theta = THETA[:3]
    chance = theta[:, 2:] / (1 + theta[:, 2:].sum(axis=1, keepdims=True))
    zero, one = chance.T
    inside = 1 - zero - one
    law = stats.beta(theta[:, 0] * theta[:, 1], (1 - theta[:, 0]) * theta[:, 1])
    for y in (0.0, 0.2, 0.7):
        np.testing.assert_allclose(BOTH.cdf(y, theta), zero + inside * law.cdf(y), rtol=1e-12)
        window = BOTH.log_window_probability(y, 1.0, theta)
        np.testing.assert_allclose(np.exp(window), one + inside * law.sf(y), rtol=1e-12)
    assert np.all(BOTH.cdf(1.0, theta) == 1.0) and np.all(BOTH.cdf_left_limit(0.0, theta) == 0.0)
    np.testing.assert_allclose(BOTH.cdf_left_limit(1.0, theta), 1 - one, rtol=1e-12)
    mean = one + inside * theta[:, 0]
    np.testing.assert_allclose(BOTH.default_prediction(theta), mean, rtol=1e-14)
    second = one + inside * (law.var() + theta[:, 0] ** 2)
    np.testing.assert_allclose(BOTH.variance(theta), second - mean**2, rtol=1e-9)
    assert BOTH.quantile(0.5 * zero, theta).tolist() == [0.0] * 3
    assert BOTH.quantile(1 - 0.5 * one, theta).tolist() == [1.0] * 3
    middle = BOTH.quantile(zero + 0.3 * inside, theta)
    np.testing.assert_allclose(middle, law.ppf(0.3), rtol=1e-9)
    # The tail means are the averages of the quantiles, masses included.
    for p in (0.05, 0.6, 0.99):
        for row in range(2):
            one_row = theta[[row]]
            ends = np.clip([p, zero[row], 1 - one[row], 1], p, 1)
            area = sum(
                integrate.quad(lambda u: BOTH.quantile(u, one_row)[0], *pair, epsabs=1e-9)[0]
                for pair in zip(ends[:-1], ends[1:])
                if pair[0] < pair[1]
            )
            found = BOTH.expected_shortfall(p, one_row)[0]
            assert found == pytest.approx(area / (1 - p), rel=1e-6)


def test_far_tails_and_the_mean_excess_stay_accurate():
    """Far-tail probabilities and mean excesses would underflow to zero or lose accuracy on narrow beta laws."""
    # 100 standard deviations out, where the chance above is below float64's range.
    found = PLAIN.log_window_probability(0.9, 1.0, np.array([[0.5, 1e4]]))[0]
    excess = PLAIN.mean_excess(0.9, np.array([[0.5, 1e4]]))[0]
    with mp.workdps(40):
        density = lambda t: mp.power(t, 4999) * mp.power(1 - t, 4999)  # noqa: E731
        nodes = [
            mp.mpf(v) for v in ("0.9", "0.9002", "0.9005", "0.901", "0.902", "0.905", "0.92", "1")
        ]
        above = mp.quad(density, nodes)
        mean_above = mp.quad(lambda t: (t - mp.mpf("0.9")) * density(t), nodes) / above
        exact = mp.log(above) - mp.log(mp.beta(5000, 5000))
    assert found == pytest.approx(float(exact), rel=1e-10)
    assert excess == pytest.approx(float(mean_above), rel=1e-6)
    # Exceedance probability through evaluation._tail keeps the log tail instead of underflowing.
    chance, log_chance = row_chance_above(PLAIN, PLAIN.cdf, 0.9, np.array([[0.5, 1e4]]), None)
    assert log_chance[0] == pytest.approx(float(exact), rel=1e-10) and chance[0] < 1e-300


def test_mean_excess_keeps_its_figures_near_one():
    """Mean excess near 1 would suffer catastrophic cancellation instead of staying accurate."""
    # With a = 1, P(Y > v) = (1 - v)^b so the exact mean excess is (1 - v) / (1 + b).
    v, size = np.array([0.5, 0.9999, 1 - 1e-12]), 50.0
    theta = np.tile([1 / size, size], (3, 1))
    np.testing.assert_allclose(PLAIN.mean_excess(v, theta), (1 - v) / size, rtol=1e-9)


def test_quantile_levels_are_checked_and_a_tail_mean_stays_a_share():
    """Invalid quantile levels would fail silently and expected shortfall near 1 could exceed 1."""
    for level in (95.0, 1.0, 0.0, -0.1, np.nan):
        with pytest.raises(ValueError, match=r"strictly inside \(0, 1\)"):
            BOTH.quantile(level, THETA)
        with pytest.raises(ValueError, match=r"strictly inside \(0, 1\)"):
            BOTH.expected_shortfall(level, THETA)
    # Roughly a third of this beta law lies between the last float below 1 and 1.
    assert PLAIN.expected_shortfall(1 - 1e-14, np.array([[0.9, 0.3]]))[0] == 1.0


def test_a_row_on_a_mass_adds_nothing_to_fourth_derivatives():
    """Boundary rows with extreme interior means would produce NaN fourth derivatives during REML."""
    # A mean of 1e-87 overflows 1 / mean^4, so an unguarded 0 * inf would yield NaN on the mass row.
    family = sg.BetaLSS(zeros=True)
    (_, plan) = _evaluate(family, [0.0, 0.4], np.array([[0.5, 2.0, 1.0]] * 2))
    theta = np.array([[1e-87, 2.0, 1.0], [0.5, 2.0, 1.0]])
    found = family._natural_derivatives(theta, plan, 4)
    assert np.all(np.isfinite(found)) and np.count_nonzero(found[0]) == 1


# -- fits ------------------------------------------------------------------------------------------


def test_constant_fit_is_the_two_part_dirichlet_fit():
    """An intercept-only BetaLSS fit would disagree with the equivalent two-part DirichletLSS fit."""
    X, y, _ = _book(zero=0.0, one=0.0)
    fit = sg.SuperLSS(PLAIN, mean=[]).fit(X, y)
    dirichlet = sg.DirichletLSS(("y", "rest"))
    other = sg.SuperLSS(dirichlet, dirichlet.alpha("y"), dirichlet.alpha("rest"))
    other.fit(X, np.column_stack([y, 1 - y]))
    alpha = other.predict_parameters(X).to_numpy()[0]
    assert fit.result_.log_likelihood == pytest.approx(other.result_.log_likelihood, rel=1e-10)
    own = fit.predict_parameters(X).to_numpy()[0]
    np.testing.assert_allclose(own, [alpha[0] / alpha.sum(), alpha.sum()], rtol=1e-6)


def test_masses_and_the_inside_are_the_fits_of_the_parts():
    """Joint BetaLSS fits with masses would disagree with separate interior beta and multinomial fits."""
    X, y, _ = _book()
    inside = (y > 0) & (y < 1)
    whole = sg.SuperLSS(
        BOTH, mean=_terms(), precision=_terms(), zero_odds=_terms(), one_odds=_terms()
    )
    whole.fit(X, y)
    beta = sg.SuperLSS(PLAIN, mean=_terms(), precision=_terms()).fit(X[inside], y[inside])
    classes = sg.MultinomialLSS(("inside", "zero", "one"))
    masses = sg.SuperLSS(classes, *classes.all_odds(*_terms()))
    masses.fit(X, np.where(y == 0, "zero", np.where(y == 1, "one", "inside")))
    parts = np.concatenate([list(fit.coef_.values()) for fit in (beta, masses)])
    np.testing.assert_allclose(list(whole.coef_.values()), parts, rtol=1e-6, atol=1e-8)
    errors = [np.sqrt(np.diag(np.asarray(fit.covariance_))) for fit in (whole, beta, masses)]
    np.testing.assert_allclose(errors[0], np.concatenate(errors[1:]), rtol=1e-6)
    total = beta.result_.log_likelihood + masses.result_.log_likelihood
    assert whole.result_.log_likelihood == pytest.approx(total, rel=1e-10)
    # Constants alone give the shares of 0s and 1s in the data.
    chances = sg.SuperLSS(BOTH, mean=[]).fit(X, y).predict_zero(X.iloc[[0]]).iloc[0]
    assert chances.to_dict() == pytest.approx({"zero": np.mean(y == 0), "one": np.mean(y == 1)})


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_recoding_the_share_swaps_the_masses(method):
    """Recoding y as 1 - y and swapping zeros with ones would produce a different fit instead of the mirror image."""
    X, y, _ = _book(n=1500)
    age = "age" if method == "fit" else sg.s("age", k=6)
    near = sg.SuperLSS(
        BOTH, mean=[age], precision=["age"], zero_odds=[age], one_odds=[sg.cat("region")]
    )
    far = sg.SuperLSS(
        BOTH, mean=[age], precision=["age"], one_odds=[age], zero_odds=[sg.cat("region")]
    )
    near, far = getattr(near, method)(X, y), getattr(far, method)(X, 1 - y)
    assert near.result_.log_likelihood == pytest.approx(far.result_.log_likelihood, abs=1e-6)
    np.testing.assert_allclose(near.predict(X), 1 - far.predict(X), atol=1e-7)


@pytest.mark.parametrize(
    ("mean", "precision", "where"),
    [(0.002, 5.0, 0), (0.5, 0.3, 0), (0.998, 5e3, 0), (0.5, 5.0, 1), (0.998, 5.0, 2)],
)
def test_steep_slopes_reach_the_optimum_from_the_familys_own_start(mean, precision, where):
    """Fits with steep slopes or extreme means and precisions would fail to reach the likelihood optimum."""
    # The predictor runs from -6 to 6 around its level; the reference starts at the truth.
    rng = np.random.default_rng(4)
    n = 2000
    x = rng.uniform(-1, 1, n)
    eta = np.tile([special.logit(mean), np.log(precision), -1.5], (n, 1))
    eta[:, where] += 6 * x
    a, b = (special.expit(s * eta[:, 0]) * np.exp(eta[:, 1]) for s in (1, -1))
    y = np.clip(rng.beta(a, b), 1e-300, 1 - 2.0**-53)
    y[rng.random(n) < special.expit(eta[:, 2])] = 0.0
    inside = y > 0
    logs = np.log(np.where(inside, y, 0.5)), np.log1p(-np.where(inside, y, 0.5))

    def loss(beta):
        lines = np.tile(beta[:3], (n, 1))
        lines[:, where] += beta[3] * x
        p = np.exp(lines[:, 1])
        a, b = (special.expit(s * lines[:, 0]) * p for s in (1, -1))
        law = special.gammaln(p) - special.gammaln(a) - special.gammaln(b)
        law += (a - 1) * logs[0] + (b - 1) * logs[1]
        return -np.sum(np.where(inside, law, lines[:, 2]) - np.logaddexp(0, lines[:, 2])) / n

    start = np.array([special.logit(mean), np.log(precision), -1.5, 6.0])
    best = optimize.minimize(loss, start, method="BFGS", options={"gtol": 1e-7})
    names = ("mean", "precision", "zero_odds")
    fit = sg.SuperLSS(sg.BetaLSS(zeros=True), **{names[where]: ["x"]}).fit(
        pd.DataFrame({"x": x}), y
    )
    assert fit.result_.converged
    assert fit.result_.log_likelihood >= -n * best.fun - 1e-3


def test_reml_settles_beside_thin_levels_of_small_shares():
    """REML fits with thin random-effect levels near 0 would fail to converge when mean and precision couple."""
    # Near 0 the mean moves with the precision, so steps that take the two as unrelated never settle.
    rng = np.random.default_rng(0)
    level = rng.integers(0, 300, 1000)
    mean = special.expit(special.logit(0.002) + rng.normal(0, 0.6, 300)[level])
    y = np.clip(rng.beta(5 * mean, 5 * (1 - mean)), 1e-300, None)
    X = pd.DataFrame({"plant": level.astype(str)})
    fit = sg.SuperLSS(PLAIN, mean=[sg.re("plant")]).fit_reml(X, y)
    assert fit.result_.converged
    assert fit.result_.n_smoothing_iter < 30


def test_reml_precision_counts_the_means_coefficients():
    """Small-sample REML fits would inherit the upward bias of maximum-likelihood precision estimates."""
    rng = np.random.default_rng(1)
    ratios = []
    for _ in range(30):
        X = pd.DataFrame({"x": rng.uniform(-1, 1, 50), "g": rng.choice(list("abcd"), 50)})
        mean = special.expit(0.5 + X["x"].to_numpy())
        y = rng.beta(20 * mean, 20 * (1 - mean))
        found = [
            getattr(sg.SuperLSS(PLAIN, mean=["x", sg.cat("g")]), how)(X, y).predict_parameters(X)
            for how in ("fit", "fit_reml")
        ]
        ratios.append([frame["precision"].iloc[0] / 20 for frame in found])
    likelihood, reml = np.mean(ratios, axis=0)
    # Five mean coefficients in 50 rows: maximum likelihood overstates precision by about n / (n - 5).
    assert 1 < reml < likelihood - 0.05


# -- refusals and disclosures ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("family", "change", "words"),
    [
        (
            PLAIN,
            lambda y: np.r_[0.0, 0.0, 1.0, y[3:]],
            ["2 of 60", "1 of 60", "zeros=True, ones=True"],
        ),
        (
            sg.BetaLSS(zeros=True),
            lambda y: np.r_[0.0, 1.0, y[2:]],
            ["1 of 60", "zeros=True, ones=True"],
        ),
        (PLAIN, lambda y: 100 * y, ["60 of 60", "divide them by 100"]),
        (PLAIN, lambda y: np.r_[-0.1, y[1:]], ["1 of 60", "-0.1", "input row 0"]),
        (PLAIN, lambda y: np.r_[np.nan, np.nan, y[2:]], ["2 of 60"]),
        (BOTH, np.round, ["Binomial"]),
    ],
    ids=["masses", "one-mass", "percentages", "negative", "missing", "no-inside"],
)
def test_a_response_the_law_cannot_give_is_counted_and_answered(family, change, words):
    """Invalid shares (0s, 1s, percentages, negatives, missing or binary-only) would raise an unhelpful error."""
    y = np.linspace(0.1, 0.9, 60)
    with pytest.raises(ValueError) as refused:
        sg.SuperLSS(family, mean=[]).fit(pd.DataFrame({"x": y}), change(y))
    assert all(word in str(refused.value) for word in words), refused.value


def test_prior_weights_and_a_hurdle_are_refused_with_the_way_out():
    """Non-unit prior weights or Hurdle(BetaLSS()) would be accepted silently or fail without naming the fix."""
    y = np.linspace(0.1, 0.9, 60)
    X = pd.DataFrame({"x": y})
    with pytest.raises(UnsupportedLikelihoodContractError, match="weight_semantics"):
        sg.SuperLSS(PLAIN, mean=[]).fit(X, y, sample_weight=np.full(60, 2.0))
    with pytest.raises(TypeError, match=r"BetaLSS\(zeros=True\)"):
        sg.Hurdle(PLAIN)


@pytest.mark.parametrize(
    ("change", "chances", "named"),
    [
        (lambda y, r: np.zeros(len(y)), (1.0, 0.0), ("mean:region", "zero_odds:region")),
        (lambda y, r: np.ones(len(y)), (0.0, 1.0), ("mean:region", "one_odds:region")),
        (lambda y, r: np.where(y == 0, 0.5, y), (0.0, None), ("zero_odds:region",)),
        (lambda y, r: np.where(y == 1, 0.5, y), (None, 0.0), ("one_odds:region",)),
        (
            lambda y, r: (r.random(len(y)) < 0.7) * 1.0,
            (None, None),
            ("mean:region", "one_odds:region"),
        ),
    ],
    ids=["all-zero", "all-one", "no-zero", "no-one", "no-inside"],
)
def test_a_level_without_a_part_is_predicted_and_named(change, chances, named):
    """A level lacking 0s, 1s or interior shares would fail to converge, mispredict or omit separation warnings."""
    X, y, _ = _book(n=1200)
    at = (X["region"] == "c").to_numpy()
    y[at] = change(y[at], np.random.default_rng(2))
    terms = {name: [sg.cat("region")] for name in ("mean", "precision", "zero_odds", "one_odds")}
    with pytest.warns(sg.SeparationWarning) as said:
        fit = sg.SuperLSS(BOTH, **terms).fit(X, y)
    assert fit.result_.converged
    text = " ".join(str(w.message) for w in said)
    named_all = {f"{name}:region" for name in terms if f"'{name}:region' level 'c'" in text}
    assert set(named) <= named_all
    with pytest.warns(sg.SeparationWarning):
        rows = X[at].iloc[[0]]
        # A level with no inside value is its masses alone; a beta mean is not the plain average.
        alone = "mean:region" in named
        assert fit.predict(rows)[0] == pytest.approx(y[at].mean(), abs=1e-6 if alone else 0.02)
        found = fit.predict_zero(rows).iloc[0]
    for name, end, chance in zip(("zero", "one"), (0, 1), chances):
        want = np.mean(y[at] == end) if chance is None else chance
        assert found[name] == pytest.approx(want, abs=1e-3)
    # A parameter the level still informs keeps its standard error there; one it does not has none.
    with pytest.warns(sg.NonEstimablePredictionWarning):
        _, errors = fit.predict_link(rows, se_fit=True)
    for name in terms:
        assert np.isfinite(errors[name].iloc[0]) == (f"{name}:region" not in named_all), name


def test_a_slope_seen_in_a_level_without_ones_keeps_its_standard_error():
    """Separation in one_odds for a level would wrongly blank standard errors on the mean predictor."""
    # Only level "c" informs the slope, and no value there is 1: that ends its one_odds, not its mean.
    X, y, _ = _book(n=1200, zero=0.0)
    at = (X["region"] == "c").to_numpy()
    X["depth"], y = np.where(at, X["age"], 0.0), np.where(at & (y == 1), 0.5, y)
    region = [sg.cat("region")]
    with pytest.warns(sg.SeparationWarning, match="one_odds:region"):
        fit = sg.SuperLSS(sg.BetaLSS(ones=True), mean=["depth", *region], one_odds=region).fit(X, y)
    with pytest.warns(sg.NonEstimablePredictionWarning):
        _, errors = fit.predict_link(X[at].iloc[[0]], se_fit=True)
    assert 0 < errors["mean"].iloc[0] < 0.5
    assert np.isnan(errors["one_odds"].iloc[0])


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_level_without_an_inside_value_informs_the_one_odds_that_varies(method):
    """A level with zeros and ones but no interior shares would wrongly flag separation when only one odds varies."""
    # Site B has 80 zeros and 120 ones; shared one_odds means B's zero/one ratio identifies zero_odds.
    X = pd.DataFrame({"site": np.repeat(["A", "B"], [800, 200])})
    inside = np.random.default_rng(3).beta(2.5, 4.0, 500)
    y = np.concatenate([inside, np.zeros(120), np.ones(180), np.zeros(80), np.ones(120)])
    site = [sg.cat("site")]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = getattr(sg.SuperLSS(BOTH, mean=[], zero_odds=site), method)(X, y)
        odds = fit.predict_parameters(X.iloc[[-1]])["zero_odds"].iloc[0]
        error = fit.predict_link(X.iloc[[-1]], se_fit=True)[1]["zero_odds"].iloc[0]
    assert odds == pytest.approx(80 / 120 * (1 + 300 / 500), rel=1e-4)
    pooled = (300 / 800) ** 2 * (1 / 300 + 1 / 500)
    assert error == pytest.approx(np.sqrt(1 / 80 + 1 / 120 + pooled), rel=1e-3)
    # With both odds varying by site, B's zero_odds and one_odds diverge together.
    with pytest.warns(sg.SeparationWarning, match="one_odds:site"):
        getattr(sg.SuperLSS(BOTH, mean=[], zero_odds=site, one_odds=site), method)(X, y)


def test_a_reference_level_with_one_row_blanks_every_contrast_in_precision():
    """A one-row reference level in precision would report bogus contrast standard errors instead of blanking them."""
    X = pd.DataFrame({"g": ["a"] + ["b"] * 99 + ["c"] * 100})
    y, g = np.random.default_rng(11).beta(3.0, 3.0, 200), [sg.cat("g", base="a")]
    with pytest.warns(
        sg.ConvergenceWarning, match=r"no estimate for 'precision:g\[reference level\]'"
    ):
        fit = sg.SuperLSS(PLAIN, mean=g, precision=g).fit_reml(X, y)
    own = str(fit.summary()).split("precision: log link")[1]
    assert own.count("not determined by the training rows") == 3 and "3 levels, no test" in own
    with pytest.warns(sg.NonEstimablePredictionWarning):
        errors = fit.predict_link(X.iloc[[0, 1, -1]], se_fit=True)[1]["precision"]
    # The remaining levels' precisions keep the same standard errors as when fitted on their own rows.
    assert np.isnan(errors.iloc[0]) and np.all(np.abs(errors.iloc[1:] - 0.133) < 0.01)


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("base", ["a", "c"])
def test_a_level_without_an_inside_value_is_told_once(method, base):
    """A level with only boundary values would emit a duplicate no-scatter precision warning beside separation."""
    X, y, _ = _book(n=600, one=0.0)
    y[X["region"] == "c"] = 0.0
    region = [sg.cat("region", base=base)]
    model = sg.SuperLSS(sg.BetaLSS(zeros=True), mean=region, precision=region, zero_odds=region)
    with pytest.warns(UserWarning) as said:
        getattr(model, method)(X, y)
    assert sum(w.category is sg.SeparationWarning for w in said) == 1
    assert not any("no estimate for" in str(w.message) for w in said)


@pytest.mark.parametrize("rows", [1, 2, 40], ids=["one-row", "pair", "identical"])
def test_a_precision_level_without_scatter_ends_and_is_named(rows):
    """A precision level with no response spread would fail to converge or fail to warn the user."""
    X, y, _ = _book(n=600, zero=0.0, one=0.0)
    X.loc[: rows - 1, "region"], y[:rows] = "z", 0.25
    model = sg.SuperLSS(PLAIN, mean=[sg.cat("region")], precision=[sg.cat("region")])
    with pytest.warns(UserWarning, match="no estimate for 'precision:region"):
        fit = model.fit_reml(X, y)
    assert fit.result_.converged
    assert fit.predict(pd.DataFrame({"age": [0.0], "region": ["z"]}))[0] == pytest.approx(
        0.25, abs=1e-6
    )


def test_identical_values_throughout_end_with_a_prediction():
    """Fitting BetaLSS on a constant response would fail instead of warning and predicting that value."""
    X = pd.DataFrame({"g": np.tile(list("ab"), 100)})
    model = sg.SuperLSS(PLAIN, mean=[sg.cat("g")], precision=[sg.cat("g")])
    with pytest.warns(UserWarning, match="no estimate for 'precision"):
        fit = model.fit_reml(X, np.full(200, 0.25))
    np.testing.assert_allclose(fit.predict(X), 0.25, rtol=1e-6)


def test_a_mass_that_never_occurs_is_named_and_harmless():
    """Enabling ones=True with no 1s in the data would fail to warn or distort predictions."""
    X, y, _ = _book(n=800, one=0.0)
    with pytest.warns(UserWarning, match="none of the 800 values is exactly 1"):
        fit = sg.SuperLSS(BOTH, mean=["age"]).fit(X, y)
    alone = sg.SuperLSS(sg.BetaLSS(zeros=True), mean=["age"]).fit(X, y)
    np.testing.assert_allclose(fit.predict(X), alone.predict(X), rtol=1e-5)


def test_a_mass_that_never_occurs_is_not_said_to_vanish_where_its_odds_do_not():
    """A model whose absent boundary mass keeps non-vanishing fitted odds would emit a false vanishing-odds warning."""
    # Without an intercept, balanced x in {-1, 1} holds one_odds at 1 even when no response equals 1.
    X = pd.DataFrame({"x": np.tile([-1.0, 1.0], 300)})
    y, family = np.random.default_rng(4).beta(3.0, 5.0, 600), sg.BetaLSS(ones=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = sg.SuperLSS(family, mean=[], one_odds=family.one_odds("x", intercept=False)).fit(X, y)
    np.testing.assert_allclose(fit.predict_zero(X)["one"], 0.5, rtol=1e-6)


# -- checks, scores and what every family gets -----------------------------------------------------


@pytest.fixture(scope="module")
def fitted():
    X, y, _ = _book()
    model = sg.SuperLSS(
        BOTH, mean=_terms(), precision=_terms(), zero_odds=_terms(), one_odds=["age"]
    )
    return model.fit(X, y), X, y


def test_residuals_are_drawn_across_both_masses(fitted):
    """Quantile residuals on exact 0s and 1s would not be randomised across their point masses."""
    model, X, y = fitted
    residuals = model.residual_set(X, y)
    assert residuals.randomised_rows == np.sum((y == 0) | (y == 1))
    assert stats.kstest(residuals.quantile, "norm").pvalue > 1e-3
    chance = model.predict_zero(X)["one"].to_numpy()
    assert np.all(residuals.pit[y == 1] >= 1 - chance[y == 1] - 1e-12)
    # A rare 1 is still read from the lower end of its own jump.
    rare = np.array([[0.5, 5.0, 1.0, 1e-13]])
    row = sg.distributional.residuals
    windows = row._law_windows(BOTH, np.ones(1), rare, None)
    tails = row._log_tails(BOTH.cdf_left_limit(1.0, rare), BOTH.cdf(1.0, rare), windows)
    assert tails[0, 2] == pytest.approx(np.log(5e-14), rel=1e-3) and tails[0, 3] == -np.inf


def test_the_chance_of_one_leaves_out_what_lies_just_below_it():
    """Exceedance probability and residuals at 1 would fold continuous mass just below 1 into P(Y = 1)."""
    # This law places probability 0.0004 between 1 and the float just below it.
    theta = np.array([[0.46, 0.34, 1.0, 1e-9]])
    one = 1e-9 / (2 + 1e-9)
    assert exceedance_probability(BOTH, theta, 1.0, None)[0] == pytest.approx(one, rel=1e-6)
    row = sg.distributional.residuals
    windows = row._law_windows(BOTH, np.ones(1), theta, None)
    tails = row._log_tails(BOTH.cdf_left_limit(1.0, theta), BOTH.cdf(1.0, theta), windows)
    assert tails[0, 2] == pytest.approx(np.log(one), rel=1e-6)


def test_calibration_and_comparison_read_the_masses(fitted):
    """Calibration would miss randomised PIT and model comparison would ignore mixed mass-vs-density measures at 1."""
    model, X, y = fitted
    assert model.calibration(X, y).calibration_law == "randomised_pit"
    plainer = sg.SuperLSS(BOTH, mean=["age"]).fit(X, y)
    assert plainer.compare(model, X, y).overall["mean_diff"] > 0
    # An exact 1 has a probability in one law and none in the other.
    assert mixed_measures([BOTH, sg.BetaLSS(zeros=True)], np.array([0.5, 1.0]))
    assert not mixed_measures([BOTH, BOTH], np.array([0.0, 1.0]))
    assert point_masses(PLAIN) == () and point_masses(BOTH) == (0.0, 1.0)


@pytest.mark.parametrize("family", [PLAIN, BOTH], ids=repr)
def test_crps_is_the_integral_of_the_squared_difference(family):
    """Closed-form or threshold-weighted CRPS would disagree with numerical integration of the CDF difference."""
    theta = np.repeat(_own(family)[[0, 1]], 3, axis=0)
    y = np.array(
        [0.31, 0.9, 0.0 if family.zeros else 0.02, 0.4, 0.97, 1.0 if family.ones else 0.01]
    )
    closed = crps_closed_form(family, y, theta)
    for threshold in (None, 0.35):
        exact = [
            sum(
                integrate.quad(
                    lambda z: (family.cdf(z, theta[[i]])[0] - (z >= y[i])) ** 2, *pair, limit=400
                )[0]
                for pair in zip(ends[:-1], ends[1:])
            )
            for i in range(len(y))
            for ends in [np.clip([0.0, y[i], 1.0], threshold or 0.0, 1.0)]
        ]
        found = crps_numeric(family, y, theta, threshold=threshold)
        np.testing.assert_allclose(found, exact, rtol=1e-6, atol=1e-9)
        if threshold is None:
            np.testing.assert_allclose(closed, exact, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("family", [PLAIN, BOTH], ids=repr)
def test_threshold_scores_find_a_narrow_law(family):
    """Threshold-weighted CRPS on a narrow beta distribution would miss the peak and return an inaccurate score."""
    # Above threshold 0, threshold-weighted CRPS of a share on [0, 1] equals its full CRPS.
    rows = [
        (mean, precision, y)
        for mean in (0.002, 0.3, 0.51, 0.998)
        for precision in (1.0, 50.0, 5e3, 1e5)
        for y in (0.01, 0.5, 0.99)
    ]
    mean, precision, y = np.array(rows).T
    theta = _own(family, np.column_stack([mean, precision, 0.3 + 0 * y, 0.2 + 0 * y]))
    for threshold in (None, 0.0):
        found = crps_numeric(family, y, theta, threshold=threshold)
        np.testing.assert_allclose(found, crps_closed_form(family, y, theta), rtol=0, atol=1e-9)
    # When all mass sits between the threshold and y, threshold-weighted CRPS matches full CRPS.
    found = crps_numeric(PLAIN, np.array([0.99]), np.array([[0.51, 1e5]]), threshold=0.2)
    whole = crps_closed_form(PLAIN, np.array([0.99]), np.array([[0.51, 1e5]]))
    np.testing.assert_allclose(found, whole, rtol=0, atol=1e-9)


def test_mean_excess_and_survival_are_read_with_masses_on(fitted):
    """Mean excess and survival curves would be refused when point masses are on, or density wrongly allowed."""
    model, X, _ = fitted
    row = X.iloc[[0]]
    theta = model.predict_parameters(row).to_numpy()
    want = BOTH.mean_excess(0.4, theta)[0]
    assert model.predict_mean_excess(row, 0.4)[0] == pytest.approx(want, rel=1e-12)
    curve = model.distribution_curve(row, kind="mean_excess", y=np.array([0.4, 0.8]))
    assert curve.values[0] == pytest.approx(want, rel=1e-12)
    survival = model.distribution_curve(row, kind="survival", y=np.array([0.0, 0.4, 1.0])).values
    np.testing.assert_allclose(survival, 1 - np.array([BOTH.cdf(v, theta)[0] for v in (0, 0.4, 1)]))
    with pytest.raises(NotImplementedError, match="no density"):
        model.distribution_curve(row, kind="density")


def test_an_empty_frame_keeps_every_chance(fitted):
    """Calling predict_zero() on an empty DataFrame would drop the 'one' column."""
    model, X, _ = fitted
    empty = model.predict_zero(X.iloc[:0])
    assert list(empty.columns) == ["zero", "one"] and len(empty) == 0


def test_draws_can_be_refitted_and_folds_without_a_mass_scored(fitted):
    """Posterior predictive draws could round onto 0 or 1 and fail when refitted."""
    model, X, _ = fitted
    drawn = model.posterior_predictive(X, n_draws=2)[0]
    again = sg.SuperLSS(BOTH, mean=_terms(), zero_odds=["age"], one_odds=["age"]).fit(X, drawn)
    assert abs(again.predict(X) - model.predict(X)).max() < 0.1
    # Even a law that all but touches an end draws amounts strictly inside.
    extreme = PLAIN.quantile(np.array([1e-9, 1 - 1e-9]), np.array([[0.002, 0.3], [0.998, 0.3]]))
    assert 0 < extreme[0] and extreme[1] < 1


def test_weights_bins_offsets_and_saving(fitted, tmp_path):
    """Frequency weights, case weights, binned fits, offsets or joblib round-trips would fail or change predictions."""
    model, X, y = fitted
    counts = np.random.default_rng(2).integers(1, 4, len(y))
    terms = {"mean": _terms(), "precision": ["age"], "zero_odds": ["age"], "one_odds": ["age"]}
    rows = X.index.repeat(counts)
    repeated = sg.SuperLSS(BOTH, **terms).fit(
        X.loc[rows].reset_index(drop=True), np.repeat(y, counts)
    )
    for semantics, scale in (("frequency", 1), ("case", 0.5)):
        fit = sg.SuperLSS(BOTH, **terms, weight_semantics=semantics).fit(
            X, y, sample_weight=scale * counts
        )
        np.testing.assert_allclose(fit.predict(X), repeated.predict(X), rtol=1e-7)
    smooth = {name: [sg.s("age", k=6)] for name in terms}
    exact, binned = (
        sg.SuperLSS(BOTH, **smooth, discrete=on).fit_reml(X, y) for on in (False, True)
    )
    np.testing.assert_allclose(exact.predict(X), binned.predict(X), atol=2e-3)
    X = X.assign(shift=0.5 * X["age"])
    moved = sg.SuperLSS(BOTH, BOTH.mean(*_terms(), offset="shift")).fit(X, y)
    plain = sg.SuperLSS(BOTH, mean=_terms()).fit(X, y)
    change = plain.coef_by_predictor_["mean"] - moved.coef_by_predictor_["mean"]
    np.testing.assert_allclose(np.sort(np.abs(change))[-1], 0.5, atol=1e-5)
    joblib.dump(model, tmp_path / "model.joblib")
    np.testing.assert_array_equal(
        joblib.load(tmp_path / "model.joblib").predict(X), model.predict(X)
    )


def test_rating_tables_say_how_the_overall_mean_is_formed(fitted):
    """Rating tables for BetaLSS with masses would omit parameter tables or the overall-mean formula note."""
    model, X, _ = fitted
    tables = model.rating_table_payload(X)
    assert [table.parameter for table in tables.parameters] == [
        "mean",
        "precision",
        "zero_odds",
        "one_odds",
    ]
    assert any("(one_odds + mean) / (1 + zero_odds + one_odds)" in note for note in tables.notes)
    parameters = model.predict_parameters(X)
    whole = 1 + parameters["zero_odds"] + parameters["one_odds"]
    np.testing.assert_allclose(
        model.predict(X), (parameters["one_odds"] + parameters["mean"]) / whole, rtol=1e-12
    )


@pytest.mark.parametrize("family", FAMILIES, ids=repr)
def test_editor_tables_give_the_curve_and_the_chance_at_each_end(family):
    """Editor law tables for BetaLSS would misplace the linear axis, boundary masses or interior quantiles."""
    theta = _own(family, np.array([[0.33, 40.0, 0.1, 0.02], [0.5, 1.6, 2.0, 5.0]]))
    assert amount_scale(family) == "linear"
    for row, table in enumerate(law_tables(family, theta, scale="linear", tolerance=1e-4)):
        chances = family.zero_chances(theta[[row]])
        zero, one = table["zero"], table.get("one", 0.0)
        assert zero == pytest.approx(chances["zero"][0] if family.zeros else 0.0)
        assert one == pytest.approx(chances["one"][0] if family.ones else 0.0)
        p = zero + (1 - zero - one) * special.expit(np.array(table["u"]))
        drawn = family.quantile(p, np.repeat(theta[[row]], len(p), axis=0))
        np.testing.assert_allclose(table["t"], drawn, rtol=1e-6)
        assert table["error"] <= 1e-4


@pytest.mark.parametrize("odds", [(3000.0, 0.01), (0.01, 3000.0)], ids=["mostly-0", "mostly-1"])
def test_the_editors_axis_spans_the_shares_beside_a_large_mass(odds):
    """A large mass at 0 or 1 would collapse the editor's share axis instead of spanning [0, 1]."""
    # Over the full distribution both axis quantiles would collapse onto the dominant mass.
    axis, held = amount_axis(BOTH, np.array([[0.5, 6.0, *odds]]))
    assert held.all() and (axis["min"], axis["max"]) == (0.0, 1.0)
    one_sided = sg.BetaLSS(zeros=odds[0] > 1, ones=odds[1] > 1)
    axis, _ = amount_axis(one_sided, np.array([[0.5, 6.0, 3000.0]]))
    assert (axis["min"], axis["max"]) == (0.0, 1.0)
