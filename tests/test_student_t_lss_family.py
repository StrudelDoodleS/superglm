"""Tests for ``StudentTLSS``: row law, bounded observations, fits, limits and user messages."""

from itertools import combinations_with_replacement
from math import factorial

import joblib
import mpmath as mp
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, stats

import superglm as sg
from superglm.distributional.checks.scores import crps_closed_form
from superglm.distributional.family import COMPLETE_OBSERVATION, bounded_observation
from superglm.distributional.observation import ResponseBounds
from superglm.distributional.weights import UnsupportedLikelihoodContractError
from tests.test_declared_scalar_adapter import weights

FAMILY = sg.StudentTLSS()
# (mean, scale, df): ordinary, near the df = 1 bound, wide, large units, nearly normal, normal limit.
THETA = np.array(
    [
        [1.0, 2.0, 3.0],
        [0.0, 0.3, 1.01],
        [-4.0, 1.5, 17.0],
        [5e6, 2e5, 5.0],
        [2.0, 1.0, 1e5],
        [2.0, 1.0, 1e12],
    ]
)
INF = np.inf


def _log_density(y, mean, scale, df):
    z = (y - mean) / scale
    level = mp.loggamma((df + 1) / 2) - mp.loggamma(df / 2) - mp.log(df * mp.pi) / 2
    return level - mp.log(scale) - (df + 1) / 2 * mp.log1p(z * z / df)


def _above(y, mean, scale, df):
    """Return ``P(Y > y)`` in mpmath: hypergeometric series near the mean, incomplete beta in the tails."""
    z = (y - mean) / scale
    if abs(z) < 0.5:
        level = mp.gamma((df + 1) / 2) / mp.gamma(df / 2) / mp.sqrt(mp.pi * df)
        return mp.mpf(1) / 2 - level * z * mp.hyp2f1(0.5, (df + 1) / 2, 1.5, -z * z / df)
    tail = mp.betainc(df / 2, 0.5, 0, df / (df + z * z), regularized=True) / 2
    return tail if z > 0 else 1 - tail


def _log_window(lower, upper, *theta):
    if lower == -INF:
        return mp.log(1 - _above(mp.mpf(upper), *theta))
    high = 0 if upper == INF else _above(mp.mpf(upper), *theta)
    return mp.log(_above(mp.mpf(lower), *theta) - high)


def _evaluated(y, theta, plan):
    """Return the log-likelihood including its carrier and packed natural derivatives to order 4."""
    out = FAMILY.evaluate_natural(y, theta, plan)
    assert out.valid is None or out.valid.all()
    value = out.optimizing_log_likelihood + out.parameter_independent_carrier
    return value, out.score, out.hessian_packed, *FAMILY._higher(y, theta, plan, 4)


def _agrees_along(jets, row, law, tolerance):
    """Compare packed ``jets`` for one row against a 50-digit Taylor series of ``law``.

    Steps along random directions scaled to each parameter (``df - 1`` for ``df``).
    """
    size = np.array([row[1], row[1], row[2] - 1.0])
    for way in np.random.default_rng(0).normal(size=(3, 3)) * 0.3 * size:
        with mp.workdps(50):
            start, step = ([mp.mpf(float(v)) for v in part] for part in (row, way))
            series = mp.taylor(lambda t: law(*(a + t * b for a, b in zip(start, step))), 0, 4)
        for order, (jet, term) in enumerate(zip(jets, series, strict=True)):
            parts = np.ravel(jet) * [
                np.prod([way[j] ** at.count(j) / factorial(at.count(j)) for j in set(at)])
                for at in combinations_with_replacement(range(3), order)
            ]
            scale = max(1.0, np.abs(parts).max())
            assert parts.sum() == pytest.approx(float(term), abs=tolerance * scale)


@pytest.mark.parametrize("semantics", ["frequency", "prior"])
def test_the_law_and_its_derivatives_are_the_ts_to_order_four(semantics):
    """Row log-likelihood and derivatives to order 4 match mpmath across df 1.01 to 1e12.

    A failure means fits, standard errors or REML derivatives are wrong under frequency or
    prior weights.
    """
    for z in (0.0, 0.7, -6.0, 3e4):
        y = THETA[:, 0] + z * THETA[:, 1]
        plan = FAMILY.bind_likelihood(
            y, weights(np.full(len(y), 4), semantics), COMPLETE_OBSERVATION
        )
        jets = _evaluated(y, THETA, plan)
        for i, row in enumerate(THETA):
            if z == 3e4 and row[2] > 1e4:
                continue  # Skip z = 3e4 at near-normal df, where a 30,000-scale draw never occurs.

            def law(mean, scale, df):
                own = scale if semantics == "frequency" else scale / 2
                return (4 if semantics == "frequency" else 1) * _log_density(
                    mp.mpf(float(y[i])), mean, own, df
                )

            _agrees_along([jet[i] for jet in jets], row, law, 2.0**-42)


@pytest.mark.parametrize(
    ("side", "low", "high"),
    [
        (0, -1.0, INF),
        (0, -INF, 2.5),
        (0, -0.8, 1.3),
        (0, 0.4, 0.4001),
        (0, 3.0, 9.0),
        (1, -INF, INF),
        (-1, -INF, INF),
        (1, -2.0, 4.0),
        (-1, 0.2, INF),
    ],
)
def test_censored_and_truncated_rows_are_the_ts_to_order_four(side, low, high):
    """Censored and truncated row likelihoods and derivatives to order 4 match mpmath.

    A failure means bounded-observation fits or REML curvature err on open, two-sided, narrow
    or single-tail windows.
    """
    theta = THETA[:5]
    at = 0.40005 if high == 0.4001 else {3.0: 5.0}.get(low, 0.6)
    y, lower, upper = (theta[:, 0] + z * theta[:, 1] for z in (at, low, high))
    bounds = ResponseBounds.from_arrays(lower, upper, np.full(len(y), side))
    plan = FAMILY.bind_likelihood(y, weights(np.ones(len(y))), bounded_observation(bounds))
    jets = _evaluated(y, theta, plan)
    for i, row in enumerate(theta):

        def law(*own):
            if side == 0:
                value = _log_density(mp.mpf(float(y[i])), *own)
            else:
                ends = (y[i], upper[i]) if side > 0 else (lower[i], y[i])
                value = _log_window(*ends, *own)
            cut = np.isfinite([lower[i], upper[i]]).any()
            return value - (_log_window(lower[i], upper[i], *own) if cut else 0)

        _agrees_along([jet[i] for jet in jets], row, law, 1e-9)


@pytest.mark.parametrize("weight", [1.0, 4.0])
def test_predictions_are_scipys_t(weight):
    """CDF, log-window probability, quantiles, tail means, variance and Fisher information match SciPy.

    A failure means predictions, tail summaries or Fisher-scoring updates disagree with the
    unit or prior-weighted Student-t law.
    """
    prior = np.full(len(THETA), weight)
    laws = [stats.t(df, mean, scale / np.sqrt(weight)) for mean, scale, df in THETA]
    y = THETA[:, 0] - 1.7 * THETA[:, 1]
    np.testing.assert_allclose(
        FAMILY.cdf_prior_weighted(y, THETA, prior),
        [law.cdf(at) for law, at in zip(laws, y)],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        FAMILY.log_window_probability(y, INF, THETA, prior),
        [law.logsf(at) for law, at in zip(laws, y)],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        FAMILY.variance_prior_weighted(THETA, prior), [law.var() for law in laws], rtol=1e-12
    )
    for p in (1e-9, 0.2, 0.5, 0.995):
        level = FAMILY.quantile_prior_weighted(p, THETA, prior)
        np.testing.assert_allclose(level, [law.ppf(p) for law in laws], rtol=1e-8)
        # Every value above the p-quantile, averaged.
        shortfall = FAMILY.expected_shortfall_prior_weighted(p, THETA, prior)
        for i in (0, 2, 4):
            law = laws[i]
            above = integrate.quad(law.sf, level[i], INF, epsabs=0, epsrel=1e-10, limit=500)[0]
            assert shortfall[i] == pytest.approx(level[i] + above / (1.0 - p), rel=1e-7)
    np.testing.assert_allclose(
        FAMILY.expected_shortfall(0.2, THETA) - FAMILY.quantile(0.2, THETA),
        FAMILY.mean_excess(FAMILY.quantile(0.2, THETA), THETA),
        rtol=1e-7,
    )
    plan = FAMILY.bind_likelihood(y, weights(prior, "prior"), COMPLETE_OBSERVATION)
    found = FAMILY.expected_information_natural(THETA, plan)
    for i in (0, 1, 2):
        nodes, mass = np.polynomial.legendre.leggauss(2000)
        level = 0.5 * (nodes + 1.0)
        rows = np.tile(THETA[i], (len(level), 1))
        at = laws[i].ppf(level)
        own = FAMILY.bind_likelihood(
            at, weights(np.full(len(at), weight), "prior"), COMPLETE_OBSERVATION
        )
        average = 0.5 * mass @ FAMILY.evaluate_natural(at, rows, own).hessian_packed
        size = np.sqrt(found[i, [0, 0, 0, 3, 3, 5]] * found[i, [0, 3, 5, 3, 5, 5]])
        np.testing.assert_array_less(np.abs(found[i] + average), 1e-5 * size)


def test_the_crps_is_the_integral_of_the_squared_gap():
    """Closed-form CRPS matches direct integration of the squared CDF gap, including near df = 1.

    Guards against the 0/0 cancellation at and just above df = 1 that made scores,
    cross-validation and model comparisons non-finite.
    """
    ordinary = [tuple(THETA[i]) for i in (0, 2, 3, 4)]
    for mean, scale, df in [*ordinary, *((0.0, 1.0, 1.0 + over) for over in (0, 1e-15, 1e-9, 0.1))]:
        law = stats.t(df)
        for z in (0.0, -2.0, 8.0):
            below = integrate.quad(lambda t: law.cdf(t) ** 2, -INF, z, epsrel=1e-10, limit=500)[0]
            above = integrate.quad(lambda t: law.sf(t) ** 2, z, INF, epsrel=1e-10, limit=500)[0]
            found = crps_closed_form(FAMILY, np.array([mean + z * scale]), [[mean, scale, df]])[0]
            assert found == pytest.approx(scale * (below + above), rel=1e-6)


def _book(seed=1, n=1500, df=(3.0, 3.0), scale=(1.0, 2.0)):
    """Simulate reaction times against age across two devices with different scale and df."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.uniform(-1, 1, n), "device": rng.choice(["a", "b"], n)})
    b = (X["device"] == "b").to_numpy()
    truth = 3.0 + 1.5 * X["age"].to_numpy()
    y = truth + np.where(b, scale[1], scale[0]) * rng.standard_t(np.where(b, df[1], df[0]))
    return X, y, truth


@pytest.mark.parametrize("cut", ["none", "censored", "truncated"])
def test_a_fit_is_the_independent_optimum_with_its_standard_errors(cut):
    """Fitted coefficients and standard errors match SciPy on complete, censored and truncated rows.

    A failure means unpenalised fits or their uncertainty intervals drift from the
    Student-t maximum likelihood optimum.
    """
    X, y, _ = _book(df=(3.0, 6.0))
    device = sg.cat("device")
    kept, options = np.ones(len(y), dtype=bool), {}
    if cut == "censored":
        at = y > 5.0
        y, options = np.minimum(y, 5.0), {"censored": at}
    elif cut == "truncated":
        kept = y > 1.0
        options = {"truncation": (1.0, None)}
    X, y = X[kept].reset_index(drop=True), y[kept]
    model = sg.SuperLSS(FAMILY, mean=["age"], scale=[device], df=[device]).fit(X, y, **options)
    b = (X["device"] == "b").to_numpy()

    def loss(beta):
        law = stats.t(
            1.0 + np.exp(beta[4] + beta[5] * b),
            beta[0] + beta[1] * X["age"],
            0.01 + np.exp(beta[2] + beta[3] * b),
        )
        if cut == "censored":
            return -np.where(at, law.logsf(y), law.logpdf(y)).sum()
        return -(law.logpdf(y) - (law.logsf(1.0) if cut == "truncated" else 0.0)).sum()

    found = np.array(list(model.coef_.values()))
    best = optimize.minimize(loss, [3.0, 1.0, 0.0, 0.0, 1.0, 0.0], method="BFGS", tol=1e-8)
    steps = 1e-4 * np.eye(6)
    curvature = [
        [
            loss(found + a + b) - loss(found + a - b) - loss(found - a + b) + loss(found - a - b)
            for a in steps
        ]
        for b in steps
    ]
    errors = np.sqrt(np.diag(np.linalg.inv(np.array(curvature) / 4e-8)))
    assert model.result_.log_likelihood == pytest.approx(-best.fun, abs=1e-6)
    np.testing.assert_allclose((found - best.x) / errors, 0.0, atol=1e-3)
    np.testing.assert_allclose(np.sqrt(np.diag(model.covariance_)), errors, rtol=2e-3)
    assert not model.result_.warnings


@pytest.mark.parametrize("discrete", [False, True])
def test_curves_and_thin_levels_in_every_parameter_are_found(discrete):
    """REML recovers a mean curve, per-device scale curves and a 200-clinic df random effect.

    A failure means smooth or random-effect estimation breaks on unbinned or binned fits.
    """
    rng, n = np.random.default_rng(4), 6000
    X = pd.DataFrame(
        {
            "age": rng.uniform(-1, 1, n).round(2),
            "device": rng.choice(["a", "b"], n),
            "clinic": rng.integers(0, 200, n).astype(str),
        }
    )
    mean = 1e4 + 1e3 * np.sin(3.0 * X["age"].to_numpy())
    scale = 400.0 * np.exp(np.where(X["device"] == "a", 1.0, -1.0) * X["age"])
    df = 1.0 + 3.0 * np.exp(rng.normal(0.0, 0.5, 200))[X["clinic"].astype(int)]
    y = mean + scale * rng.standard_t(df)
    age, device = sg.s("age"), sg.cat("device")
    model = sg.SuperLSS(
        FAMILY,
        mean=[age],
        scale=[age, device, sg.interaction(age, device)],
        df=[sg.re("clinic")],
        discrete=discrete,
    ).fit_reml(X, y)
    found = model.predict_parameters(X)
    assert model.result_.converged and not model.result_.warnings
    assert np.sqrt(np.mean((found["mean"] - mean) ** 2)) < 0.08 * 400.0
    assert np.sqrt(np.mean(np.log(found["scale"] / scale) ** 2)) < 0.1
    assert np.corrcoef(np.log(found["df"]), np.log(df))[0, 1] > 0.4


@pytest.mark.parametrize("discrete", [False, True])
def test_wild_values_move_the_mean_curve_less_than_a_normal_fits(discrete):
    """With 5% extreme responses, the fitted mean curve stays much closer to truth than GaussianLS."""
    X, y, truth = _book(n=2000, df=(1e9, 1e9), scale=(0.5, 0.5))
    wild = np.random.default_rng(2).random(len(y)) < 0.05
    y = y + wild * np.random.default_rng(3).exponential(40.0, len(y))
    age = sg.s("age")
    ours = sg.SuperLSS(FAMILY, mean=[age], discrete=discrete).fit_reml(X, y)
    normal = sg.SuperLSS(sg.GaussianLS(), location=[age], discrete=discrete).fit_reml(X, y)
    assert ours.result_.converged
    ours, normal = (np.sqrt(np.mean((m.predict(X) - truth) ** 2)) for m in (ours, normal))
    assert ours < 0.1 < 1.0 < normal


@pytest.mark.parametrize(("seed", "df"), [(1, 3.0), (3, 1e9), (502, 1e9)])
def test_fisher_scoring_ends_where_newton_does(seed, df):
    """Fisher scoring converges to the same predictions as observed curvature on heavy-tailed and normal data.

    Guards against the normal start law reading Student-t expected information and against
    normal-data fits or null models failing to converge.
    """
    X, y, _ = _book(seed, n=600, df=(df, df))
    terms = {"mean": ["age"], "scale": [sg.cat("device")]}
    newton = sg.SuperLSS(FAMILY, **terms).fit(X, y)
    fisher = sg.SuperLSS(FAMILY, **terms, coefficient_curvature="fisher").fit(X, y)
    assert fisher.result_.converged
    assert len(fisher.result_.warnings) == len(newton.result_.warnings)
    np.testing.assert_allclose(fisher.predict(X), newton.predict(X), rtol=1e-5)


def test_the_df_derivatives_and_information_keep_their_digits_at_any_df():
    """The df score matches its 1 / df asymptotic term and expected information stays PSD up to df = 1e150.

    Guards against catastrophic cancellation in the df score from df = 1e14 upwards.
    """
    df = np.array([1e6, 1e14, 1e20, 1e60, 1e150])
    theta = np.column_stack((np.zeros(5), np.ones(5), df))
    for z in (0.5, 1.0, 5.0):
        plan = FAMILY.bind_likelihood(np.full(5, z), weights(np.ones(5)), COMPLETE_OBSERVATION)
        # Leading 1 / df term of df * d(log f)/d(df): -(z^4 - 2 z^2 - 1) / (4 df).
        first = -(z**4 - 2.0 * z**2 - 1.0) / 4.0 / df
        score = FAMILY.evaluate_natural(np.full(5, z), theta, plan).score[:, 2] * df
        np.testing.assert_allclose(score, first, rtol=1e-4)
    a, _, _, d, e, f = FAMILY.expected_information_natural(theta, plan).T
    assert np.all(a > 0) and np.all(d * (f * df * df) >= (e * df) ** 2)


@pytest.mark.parametrize("fit", ["fit", "fit_reml"])
def test_normal_responses_say_so_once_and_give_the_normal_fit(fit):
    """On normal responses with no finite df optimum, the fit warns once and matches GaussianLS.

    A failure means users miss the advice to use GaussianLS(), see a spurious df standard
    error, or get different mean and quantile predictions from a normal fit.
    """
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"age": rng.uniform(-1, 1, 3000)})
    y = np.sin(3.0 * X["age"].to_numpy()) + 0.8 * rng.normal(size=3000)
    options = {"lambdas": 1.0} if fit == "fit" else {}
    age = sg.s("age")
    ours = getattr(sg.SuperLSS(FAMILY, mean=[age]), fit)(X, y, **options)
    normal = getattr(sg.SuperLSS(sg.GaussianLS(), location=[age]), fit)(X, y, **options)
    assert ours.result_.converged
    (note,) = ours.result_.warnings
    assert "df:(intercept)" in note and "GaussianLS()" in note
    np.testing.assert_allclose(ours.predict(X), normal.predict(X), atol=1e-5)
    assert "not determined" in str(ours.summary())
    np.testing.assert_allclose(
        ours.predict_quantile(X, 0.99), normal.predict_quantile(X, 0.99), rtol=1e-3
    )


@pytest.mark.parametrize("rest", ["wide", "one value"])
def test_a_repeated_value_beats_the_normal_fit_and_the_note_says_so(rest):
    """When 600 of 1,000 rows equal 0, the fit finds the spike at 0 and names the repeated value.

    Guards against starting only from the normal fit, which settles 480 to 580 log-likelihood
    units lower at large df and wrongly advises GaussianLS().
    """
    other = 1.0 + 0.5 * np.random.default_rng(358100).uniform(-1.0, 1.0, 400)
    y = np.r_[np.zeros(600), other if rest == "wide" else np.ones(400)]
    model = sg.SuperLSS(FAMILY, mean=[]).fit(pd.DataFrame({"row": np.arange(1000)}), y)
    at_zero = stats.t.logpdf(y, 1.000001, 0.0, 0.01000001).sum()
    assert model.result_.converged and model.result_.log_likelihood > at_zero - 1e-3
    # The floor's own warning advises a smaller floor, which does not help here.
    (note,) = model.result_.warnings
    assert "one value 0" in note and "GaussianLS" not in note and "Refit" not in note


@pytest.mark.parametrize("group", [None, "a"])
def test_most_rows_on_one_value_end_and_say_so(group):
    """When 60% of all rows or of one device share one value, scale hits scale_floor and warns.

    A failure means a concentrated value crashes the fit, misses the repeated mean, or
    wrongly suggests GaussianLS().
    """
    X, y, _ = _book(n=1000)
    hit = np.random.default_rng(1).random(1000) < 0.6
    y = np.where(hit & (group is None or (X["device"] == group).to_numpy()), 5.0, y)
    own = [] if group is None else [sg.cat("device")]
    model = sg.SuperLSS(FAMILY, mean=own, scale=own).fit(X, y)
    assert np.isfinite(model.result_.log_likelihood)
    at = X["device"] == "a"
    np.testing.assert_allclose(model.predict(X)[at], 5.0, atol=0.02)
    notes = " ".join(model.result_.warnings)
    assert "scale_floor" in notes and "GaussianLS" not in notes


@pytest.mark.parametrize("df", [(1.4, 1e8), (4.0, 1.05), (0.7, 8.0)])
def test_a_note_on_one_groups_df_claims_no_direction(df):
    """With terms in df, an undetermined df warning names the coefficient without claiming a tail direction.

    Guards against reading a single global df and telling a df = 1 group its tails are normal
    or telling a normal group its tails are as heavy as possible.
    """
    rng = np.random.default_rng(1631)
    X = pd.DataFrame({"g": ["a"] * 1500 + ["b"] * 220})
    y = np.r_[rng.standard_t(df[0], 1500), rng.standard_t(df[1], 220)]
    g = sg.cat("g")
    model = sg.SuperLSS(FAMILY, mean=[g], scale=[g], df=[g]).fit(X, y)
    (note,) = model.result_.warnings
    assert "'df:" in note and "standard error is blank" in note
    assert not any(word in note for word in ("normal", "heaviest", "GaussianLS"))


def test_a_response_too_small_for_the_floor_gets_the_floor_note_once():
    y = 1e-4 * np.random.default_rng(2).standard_t(4, 500)
    model = sg.SuperLSS(FAMILY, mean=[]).fit(pd.DataFrame({"row": np.arange(500)}), y)
    assert sum("scale_floor" in note for note in model.result_.warnings) == 1


def test_a_window_far_out_at_a_large_df_is_differenced():
    """Windows over 15 scales out at df above 200 decline analytic higher derivatives so REML differences them.

    Guards against tail third and fourth derivatives losing accuracy far out at large df.
    """
    theta = np.array([[0.0, 2.0, 1e6], [0.0, 2.0, 100.0], [0.0, 2.0, 1e6]])
    y = np.array([200.0, 200.0, 20.0])
    bounds = ResponseBounds.from_arrays(np.full(3, -INF), np.full(3, INF), np.ones(3))
    for row, admitted in enumerate((False, True, True)):
        plan = FAMILY.bind_likelihood(
            y[[row]], weights(np.ones(1)), bounded_observation(bounds.take(np.array([row])))
        )
        if admitted:
            assert np.isfinite(FAMILY._higher(y[[row]], theta[[row]], plan, 4)[1]).all()
        else:
            with pytest.raises(
                UnsupportedLikelihoodContractError, match="difference the order-two"
            ):
                FAMILY._higher(y[[row]], theta[[row]], plan, 4)


@pytest.mark.parametrize(("df", "far"), [(1e9, 1e4), (1e30, 1e18)])
def test_a_typing_error_is_never_read_by_the_normal_law(df, far):
    """An extreme residual at huge df keeps the Student-t log density rather than substituting a normal.

    A failure means a single extreme observation receives a normal log-likelihood instead of
    the Student-t's heavier tail.
    """
    plan = FAMILY.bind_likelihood(np.array([far]), weights(np.ones(1)), COMPLETE_OBSERVATION)
    out = FAMILY.evaluate_natural(np.array([far]), np.array([[0.0, 1.0, df]]), plan)
    with mp.workdps(60):
        expected = float(_log_density(mp.mpf(far), 0, 1, mp.mpf(df)))
    assert out.optimizing_log_likelihood[0] == pytest.approx(expected, rel=1e-13)
    assert expected > 0.97 * stats.norm.logpdf(far)


def test_rows_with_a_frequency_are_repeated_rows_and_the_unit_only_changes_the_unit():
    X, y, _ = _book(n=600)
    counts = np.random.default_rng(3).integers(1, 4, len(y))
    at = np.repeat(np.arange(len(y)), counts)
    terms = {"mean": [sg.s("age")], "scale": [sg.cat("device")]}
    weighted = sg.SuperLSS(FAMILY, **terms, weight_semantics="frequency")
    weighted.fit_reml(X, y, sample_weight=counts)
    rows = sg.SuperLSS(FAMILY, **terms).fit_reml(X.iloc[at].reset_index(drop=True), y[at])
    np.testing.assert_allclose(weighted.predict(X), rows.predict(X), rtol=1e-6)
    scaled = sg.SuperLSS(sg.StudentTLSS(scale_floor=1e-8), **terms)
    scaled.fit_reml(X.iloc[at].reset_index(drop=True), 1e-6 * y[at])
    np.testing.assert_allclose(1e6 * scaled.predict(X), rows.predict(X), rtol=1e-5)


def test_a_saved_model_predicts_as_it_did_and_the_floor_is_checked(tmp_path):
    X, y, _ = _book(n=400)
    model = sg.SuperLSS(sg.StudentTLSS(scale_floor=0.2), mean=["age"]).fit(X, y)
    joblib.dump(model, tmp_path / "m")
    back = joblib.load(tmp_path / "m")
    assert back.family == sg.StudentTLSS(scale_floor=0.2)
    np.testing.assert_array_equal(back.predict_quantile(X, 0.9), model.predict_quantile(X, 0.9))
    with pytest.raises(ValueError, match="scale_floor"):
        sg.StudentTLSS(scale_floor=-1.0)
    with pytest.raises(ValueError, match="must be finite numbers \\("):
        sg.SuperLSS(FAMILY, mean=[]).fit(X, np.where(np.arange(400) == 3, np.inf, y))
