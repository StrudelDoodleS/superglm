"""Tests for ``GB2LSS``: row law and windows against mpmath, functionals against SciPy's beta-prime, fits, limits and messages.

Uses the standard ``(a, b, p, q)`` representation where ``(y / b)**a`` follows a beta-prime
``(p, q)`` distribution, implemented independently in :func:`_usual`. Cross-family contracts
also cover ``GB2LSS`` in ``test_row_law``, ``test_mean_excess_kernels``,
``test_lss_predictor_rows`` and ``test_likelihood_identity``.
"""

from itertools import combinations_with_replacement

import joblib
import mpmath as mp
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, special, stats

import superglm as sg
from superglm.distributional.checks.scores import crps_closed_form
from superglm.distributional.family import COMPLETE_OBSERVATION, bounded_observation
from superglm.distributional.observation import ResponseBounds
from superglm.distributional.weights import UnsupportedLikelihoodContractError
from tests.test_declared_scalar_adapter import weights

MEAN, LOCATION = sg.GB2LSS(), sg.GB2LSS(parametrisation="location")
FORMS = pytest.mark.parametrize("family", [MEAN, LOCATION], ids=["mean", "location"])
# Test parameter rows: ordinary, heavy upper tail, heavy lower tail, log-logistic and near generalised gamma.
THETA = np.array(
    [
        [3.0, 0.5, 0.4, 0.5],
        [2.0, 0.7, -0.6, 0.6],
        [1.0, 1.1, 1.8, 0.9],
        [0.5, 0.4, 0.0, 1.0],
        [2.5, 0.6, 0.7, 1e-3],
    ]
)


def _usual(first, scale, shape, tail, mean, m=np, beta=special.betaln):
    """Return standard GB2 parameters ``(a, log_b, p, q)`` for one row using NumPy or mpmath."""
    root = m.sqrt(shape**2 + 2 * tail)
    a, p, q = root / scale, 2 / (root * (root + shape)), 2 / (root * (root - shape))
    if mean:
        return a, m.log(first) + beta(p, q) - beta(p + 1 / a, q - 1 / a), p, q
    return a, first + m.log(q / p) / a, p, q


def _log_beta(p, q):
    return mp.loggamma(p) + mp.loggamma(q) - mp.loggamma(p + q)


def _log_density(y, *theta, mean):
    a, log_b, p, q = _usual(*theta, mean, mp, _log_beta)
    z = a * (mp.log(y) - log_b)
    return mp.log(a) - mp.log(y) + p * z - (p + q) * mp.log1p(mp.exp(z)) - _log_beta(p, q)


def _chance(low, high, *theta, mean):
    """Return ``P(low < Y <= high)`` in mpmath."""
    a, log_b, p, q = _usual(*theta, mean, mp, _log_beta)

    def share(y):
        x = mp.exp(a * (mp.log(y) - log_b)) if 0 < y < mp.inf else mp.mpf(0)
        return mp.mpf(1) if y == mp.inf else x / (1 + x)

    return mp.betainc(p, q, share(low), share(high), regularized=True)


def _log_side(y, *theta, mean, upper):
    """Return ``log P(Y > y)`` (``upper=True``) or ``log P(Y <= y)`` in mpmath without tail underflow."""
    a, log_b, p, q = _usual(*theta, mean, mp, _log_beta)
    z = a * (mp.log(y) - log_b)
    if (z < 0) == upper:
        return mp.log1p(-mp.exp(_log_side(y, *theta, mean=mean, upper=not upper)))
    one, other = (q, p) if upper else (p, q)
    return mp.log(mp.betainc(one, other, 0, 1 / (1 + mp.exp(abs(z))), regularized=True))


def _scipy(row, mean):
    """Return ``(cdf, sf, pdf)`` callables for one row from ``scipy.stats.betaprime``."""
    a, log_b, p, q = _usual(*row, mean)
    law = stats.betaprime(p, q)
    return (
        lambda y: law.cdf(np.exp(a * (np.log(y) - log_b))),
        lambda y: law.sf(np.exp(a * (np.log(y) - log_b))),
        lambda y: law.pdf(x := np.exp(a * (np.log(y) - log_b))) * a * x / y,
    )


def _assert_jets(family, y, theta, plan, law, tolerance, order=4):
    """Check value and directional derivatives up to ``order`` against ``law(row, *theta)`` at 50-digit precision."""
    rng, k = np.random.default_rng(0), theta.shape[1]
    out = family.evaluate_natural(y, theta, plan)
    higher = family._higher(y, theta, plan, 4) if order == 4 else ()
    value = out.optimizing_log_likelihood + out.parameter_independent_carrier
    for i, row in enumerate(theta):
        for way in rng.normal(size=(2, k)) * np.maximum(np.abs(row), 0.1):
            with mp.workdps(50):
                start, step = ([mp.mpf(float(v)) for v in part] for part in (row, way))
                series = mp.taylor(
                    lambda t: law(i, *(a + t * b for a, b in zip(start, step))), 0, order
                )
            for m, (jet, term) in enumerate(
                zip((value, out.score, out.hessian_packed, *higher), series, strict=True)
            ):
                powers = [
                    np.prod(
                        [way[j] ** at.count(j) / special.factorial(at.count(j)) for j in set(at)]
                    )
                    for at in combinations_with_replacement(range(k), m)
                ]
                parts = np.ravel(jet[i]) * powers
                scale = max(1.0, np.abs(parts).max())
                assert parts.sum() == pytest.approx(float(term), abs=tolerance * scale)


@FORMS
def test_the_law_and_its_derivatives_to_order_four(family):
    """Wrong log-density values or order 1–4 derivatives would corrupt fits, REML smoothing and standard errors."""
    y, mean = np.array([7.0, 45.0, 0.02, 1.7, 9.0]), family is MEAN
    plan = family.bind_likelihood(y, weights(np.full(5, 2)), COMPLETE_OBSERVATION)
    _assert_jets(
        family, y, THETA, plan, lambda i, *at: 2 * _log_density(y[i], *at, mean=mean), 1e-10
    )


@FORMS
def test_censored_and_truncated_rows_to_order_four(family):
    """Wrong censored or truncated window likelihoods or order 1–4 derivatives would bias bounded fits and smoothing."""
    y, mean = np.array([7.0, 0.8, 0.5, 2.0, 9.0]), family is MEAN
    low = np.array([-np.inf, -np.inf, 0.1, 0.5, -np.inf])
    high = np.array([np.inf, np.inf, 6.0, np.inf, 30.0])
    side = np.array([1, -1, 0, 1, -1])
    bounds = bounded_observation(ResponseBounds.from_arrays(low, high, side))
    plan = family.bind_likelihood(y, weights(np.ones(5)), bounds)

    def law(i, *at):
        ends = [mp.mpf(max(low[i], 0.0)), mp.mpf(high[i])]
        window = _chance(*ends, *at, mean=mean)
        if side[i] == 0:
            return _log_density(y[i], *at, mean=mean) - mp.log(window)
        ends[0 if side[i] > 0 else 1] = mp.mpf(y[i])
        return mp.log(_chance(*ends, *at, mean=mean)) - mp.log(window)

    _assert_jets(family, y, THETA, plan, law, 1e-7)


@FORMS
def test_rows_past_a_block_are_the_rows_on_their_own(family):
    """Data sets spanning more than one 128-row block would get wrong log-likelihoods or order 1–4 derivatives on complete, censored or truncated observations."""
    n, rng = 300, np.random.default_rng(3)
    theta = THETA[rng.integers(5, size=n)] * rng.uniform(0.9, 1.1, size=(n, 4))
    y, side = np.exp(rng.normal(1.0, 1.0, n)), np.tile([0, 1, -1], 100)
    low, high = np.full(n, -np.inf), np.where(np.arange(n) % 2, np.maximum(40.0, 2.0 * y), np.inf)

    def rows(at):
        bounds = bounded_observation(ResponseBounds.from_arrays(low[at], high[at], side[at]))
        plan = family.bind_likelihood(y[at], weights(np.ones(len(y[at]))), bounds)
        out = family.evaluate_natural(y[at], theta[at], plan)
        jets = (out.optimizing_log_likelihood, out.score, out.hessian_packed)
        return *jets, *family._higher(y[at], theta[at], plan, 4)

    parts = [rows(slice(start, start + 60)) for start in range(0, n, 60)]
    for whole, *split in zip(rows(slice(None)), *parts, strict=True):
        np.testing.assert_allclose(whole, np.concatenate(split), rtol=1e-12)


# Parameter rows whose beta-prime logit leaves float64 exponent range at ordinary amounts or probabilities.
FAR = np.array(
    [
        [1.1, 0.04, -0.07, 145.0],
        [10.0, 0.05, 0.5, 0.5],
        [2.0, 0.05, -10.0, 1.0],
        [2.0, 0.5, 10.0, 1.0],
        [1.5, 0.02, 0.0, 1000.0],
    ]
)


@FORMS
@pytest.mark.parametrize("side", [0, 1, -1], ids=["exact", "right", "left"])
def test_rows_far_from_the_body_keep_their_value_and_derivatives(family, side):
    """Extreme observations far from the body would be dropped or receive inaccurate complete and censored tail probabilities and derivatives."""
    mean = family is MEAN
    y = np.tile(np.exp([30.0, 3.0, -3.0, -30.0]), len(FAR))
    theta, n = np.repeat(FAR, 4, axis=0), len(y)
    ends, sides = (np.full(n, end) for end in (-np.inf, np.inf)), np.full(n, side)
    bounds = bounded_observation(ResponseBounds.from_arrays(*ends, sides))
    plan = family.bind_likelihood(y, weights(np.ones(n)), bounds if side else COMPLETE_OBSERVATION)

    def law(i, *at):
        if side == 0:
            return _log_density(y[i], *at, mean=mean)
        return _log_side(y[i], *at, mean=mean, upper=side > 0)

    _assert_jets(family, y, theta, plan, law, 1e-7, order=2)


@FORMS
def test_an_amount_far_from_the_rest_does_not_stop_the_fit(family):
    """A single extreme observation (1e12 among amounts near 10) would fail to converge or score worse than GeneralizedGammaLSS."""
    rng = np.random.default_rng(803)
    X = pd.DataFrame({"x": rng.normal(size=1000)})
    a, log_b, p, q = _usual(10.0, 0.05, 0.5, 0.5, True)
    y = np.exp(log_b) * _burr(rng, 1000, a, p, q)
    y[0] = 1e12
    simpler = sg.GeneralizedGammaLSS(parametrisation="location")
    models = [
        sg.SuperLSS(law, **{law.parameters[0].name: ["x"]}).fit(X, y) for law in (family, simpler)
    ]
    assert models[0].result_.converged
    assert models[0].result_.log_likelihood > models[1].result_.log_likelihood - 1e-6


def test_quantiles_and_probabilities_hold_where_the_beta_argument_underflows():
    """Extreme quantiles would fail to invert the CDF accurately, or simulated draws on heavy tails would collapse onto repeated values."""
    laws = [[0.0, 0.04, -0.07, 145.0], [0.0, 0.04, -30.0, 1000.0]]
    laws += [[0.0, 0.5, q, p] for q in (-10.0, 10.0) for p in (1e-12, 1e-4, 1.0)]
    levels = np.array([1e-30, 1e-10, 1e-5, 0.001, 0.5, 0.999, 0.9999, 1.0 - 1e-10])
    for row in laws:
        theta = np.tile(row, (len(levels), 1))
        at = LOCATION.quantile(levels, theta)
        np.testing.assert_allclose(LOCATION.cdf(at, theta), levels, rtol=1e-5, atol=0)
        with mp.workdps(40):
            for level, y in zip(levels, at):
                # A tail of 1e-12 is read as 1e-8, which moves a probability by under 1e-8.
                own = (*row[:3], max(row[3], 1e-8))
                got = _log_side(float(y), *own, mean=False, upper=level > 0.5)
                want = np.log(min(level, 1.0 - level))
                assert float(got) == pytest.approx(want, abs=1e-5)
    u = np.random.default_rng(1).uniform(size=20_000)
    assert len(np.unique(LOCATION.quantile(u, np.tile(laws[0], (len(u), 1))))) == len(u)


@FORMS
def test_predictions_are_the_laws(family):
    """Predicted means, variances, CDFs, quantiles and expected shortfalls would disagree with the GB2 distribution.

    Includes rows with upper tail indices 1.02 (barely finite mean) and, in location form, 0.98 (infinite mean).
    """
    near = [[1.0, 1.0 / 1.02, -0.5, 1.0], [1.0, 1.0 / 0.98, -0.5, 1.0]]
    for row in np.vstack((THETA, near[: 1 if family is MEAN else 2])):
        cdf, sf, density = _scipy(row, family is MEAN)
        a, log_b, p, q = _usual(*row, family is MEAN)
        moments = [
            np.exp(j * log_b + special.betaln(p + j / a, q - j / a) - special.betaln(p, q))
            if q * a > j
            else np.inf
            for j in (1, 2)
        ]
        theta = row[None]
        assert family.default_prediction(theta)[0] == pytest.approx(moments[0], rel=1e-11)
        variance = moments[1] - moments[0] ** 2 if moments[0] < np.inf else np.inf
        assert family.variance(theta)[0] == pytest.approx(variance, rel=1e-9)
        for chance in (1e-10, 0.01, 0.5, 0.9, 0.9999):
            at = family.quantile(chance, theta)
            assert cdf(at[0]) == pytest.approx(chance, rel=1e-9, abs=0)
            above = np.exp(family.log_window_probability(at, np.full(1, np.inf), theta))[0]
            assert above == pytest.approx(sf(at[0]), rel=1e-9, abs=0)
        cap = float(family.quantile(0.9, theta)[0])
        below = integrate.quad(lambda y: y * density(y), 0.0, cap, epsrel=1e-11, limit=200)[0]
        if moments[0] < np.inf:
            shortfall = (moments[0] - below) / 0.1
            assert family.expected_shortfall(0.9, theta)[0] == pytest.approx(shortfall, rel=1e-7)


@FORMS
def test_draws_and_the_crps_are_the_laws(family):
    """Closed-form CRPS or quantile-based draws would disagree with the distribution's integral and CDF."""
    y, u = family.quantile(0.8, THETA), (np.arange(20_000) + 0.5) / 20_000
    score = crps_closed_form(family, y, THETA)
    for i, row in enumerate(THETA):
        cdf, sf, _ = _scipy(row, family is MEAN)
        drawn = np.sort(family.quantile(u, np.tile(row, (len(u), 1))))
        at = np.searchsorted(drawn, family.quantile(0.75, row[None])[0]) / len(u)
        assert at == pytest.approx(0.75, abs=2e-4)
        cuts = np.log(y[i]) + np.array([-40.0, -8.0, -2.0, 0.0, 2.0, 8.0, 60.0])
        pieces = [
            integrate.quad(
                lambda v, side=side: side(np.exp(v)) ** 2 * np.exp(v), lo, hi, epsabs=0, limit=200
            )[0]
            for lo, hi, side in zip(cuts[:-1], cuts[1:], (cdf,) * 3 + (sf,) * 3)
        ]
        assert score[i] == pytest.approx(sum(pieces), rel=1e-6)


def test_the_crps_runs_on_through_the_mean_boundary():
    """CRPS would lose accuracy or diverge near and below upper tail index 1, where the mean becomes infinite."""
    index = np.array([0.6, 0.8, 0.999, 1.0, 1.001, 1.002, 1.01, 1.03, 1.099, 1.101, 1.3])
    theta = np.column_stack((0 * index, np.sqrt(2.0) / index, 0 * index, 1 + 0 * index))
    score = crps_closed_form(LOCATION, np.full(len(index), 1.7), theta)
    for a, got in zip(index, score):
        lower = integrate.quad(
            lambda v: special.expit(a * v) ** 2 * np.exp(v), -40.0, np.log(1.7), epsrel=1e-11
        )
        upper = integrate.quad(
            lambda v: np.exp(v + 2.0 * special.log_expit(-a * v)), np.log(1.7), np.inf, epsrel=1e-11
        )
        assert got == pytest.approx(lower[0] + upper[0], rel=1e-8)


def test_a_quantile_is_one_value_however_many_rows_share_its_law():
    """Quantile predictions on shared laws (Chebyshev path) would differ from single-row SciPy evaluations."""
    p = np.concatenate((np.linspace(0.001, 0.999, 300), [1e-60, 1e-12, 1.0 - 2.0**-52]))
    for row in ([1.0, 0.5, 0.4, 0.5], [1.0, 0.3, -2.5, 0.2], [1.0, 0.5, 0.0, 30.0]):
        together = LOCATION.quantile(p, np.tile(row, (len(p), 1)))
        alone = [LOCATION.quantile(p[i : i + 1], np.array([row]))[0] for i in range(len(p))]
        np.testing.assert_allclose(together, alone, rtol=1e-9)


def test_the_generalised_gamma_is_the_law_at_tail_zero():
    """Row likelihoods, scores, quantiles and tail probabilities would jump instead of approaching GeneralizedGammaLSS as tail nears 0."""
    y, theta = np.array([0.2, 2.0, 11.0]), np.tile([3.0, 0.6, 0.5, 0.0], (3, 1))
    limit = sg.GeneralizedGammaLSS()
    plan = limit.bind_likelihood(y, weights(np.ones(3)), COMPLETE_OBSERVATION)
    reference = limit.evaluate_natural(y, theta[:, :3], plan)
    want = reference.optimizing_log_likelihood + reference.parameter_independent_carrier
    for tail in (1e-9, 1e-12, 1e-15):
        theta[:, 3] = tail
        plan = MEAN.bind_likelihood(y, weights(np.ones(3)), COMPLETE_OBSERVATION)
        out = MEAN.evaluate_natural(y, theta, plan)
        got = out.optimizing_log_likelihood + out.parameter_independent_carrier
        np.testing.assert_allclose(got, want, atol=1e3 * tail + 1e-13)
        np.testing.assert_allclose(out.score[:, :3], reference.score, atol=1e4 * tail + 1e-12)
        for level in (0.01, 0.5, 0.99):
            np.testing.assert_allclose(
                MEAN.quantile(level, theta), limit.quantile(level, theta[:, :3]), rtol=1e-6
            )
    # Far in the tail the density rounds to 0, which is a valid value rather than a failure.
    theta[:, 3] = 1e-300
    for low, high in ((0.0, 0.2), (2.0, np.inf), (11.0, np.inf)):
        np.testing.assert_allclose(
            MEAN.log_window_probability(low, high, theta),
            limit.log_window_probability(low, high, theta[:, :3]),
            rtol=1e-9,
        )


def _burr(rng, n, a, p, q):
    """Draw ``(a, p, q)`` GB2 samples: Burr XII at ``p = 1``, Dagum at ``q = 1``, log-logistic at both."""
    return (rng.gamma(p, 1.0, n) / rng.gamma(q, 1.0, n)) ** (1.0 / a)


@pytest.mark.parametrize(
    "usual",
    [(1.8, 1.0, 2.5), (2.4, 0.5, 1.0), (2.2, 1.0, 1.0)],
    ids=["burr-xii", "dagum", "log-logistic"],
)
def test_a_fit_gives_a_named_laws_parameters_back(usual):
    """Fitting GB2LSS on Burr XII, Dagum or log-logistic data would fail to recover the generating parameters or match SciPy's maximum likelihood."""
    y = 3.0 * _burr(np.random.default_rng(4), 20_000, *usual)
    model = sg.SuperLSS(LOCATION, location=[]).fit(pd.DataFrame({"x": np.zeros(len(y))}), y)
    a, log_b, p, q = _usual(*model.predict_parameters(pd.DataFrame({"x": [0.0]})).iloc[0], False)
    np.testing.assert_allclose(np.log([a, p, q]), np.log(usual), atol=0.25)

    def loss(v):
        law = stats.betaprime(np.exp(v[2]), np.exp(v[3]))
        z = np.exp(v[0]) * (np.log(y) - v[1])
        return -np.sum(law.logpdf(np.exp(z)) + v[0] + z - np.log(y))

    best = optimize.minimize(loss, [np.log(a), log_b, np.log(p), np.log(q)], method="BFGS")
    assert model.result_.log_likelihood == pytest.approx(-best.fun, rel=1e-8)


def _spending(seed=1, n=2000, tail=0.5, scale=0.5, shape=0.4):
    """Simulate household spending by age and region; ``tail = 0`` draws from the generalised gamma."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.uniform(-1, 1, n), "region": rng.choice(["a", "b"], n)})
    mean = np.exp(1.0 + 0.6 * X["age"] + 0.4 * (X["region"] == "b")).to_numpy()
    if tail:
        a, log_b, p, q = _usual(mean, scale, shape, tail, True)
        return X, np.exp(log_b) * _burr(rng, n, a, p, q), mean
    k = shape**-2.0
    raw = rng.gamma(k, 1.0, n) ** (scale / shape)
    return X, mean * raw * np.exp(special.gammaln(k) - special.gammaln(k + scale / shape)), mean


def _fit(X, y, family=MEAN, **options):
    first = family.parameters[0].name
    terms = {first: ["age", sg.cat("region")], "scale": [sg.cat("region")]}
    return sg.SuperLSS(family, **terms, **options).fit(X, y)


@pytest.mark.parametrize("form", ["mean", "location"])
def test_data_without_a_heavier_tail_fit_as_the_generalised_gamma_and_say_so(form):
    """Data with no heavier tail than a generalised gamma would fail to converge, disagree with GeneralizedGammaLSS, omit the warning or report a spurious tail SE."""
    X, y, _ = _spending(seed=2, tail=0.0)
    model = _fit(X, y, sg.GB2LSS(parametrisation=form))
    simpler = _fit(X, y, sg.GeneralizedGammaLSS(parametrisation=form))
    assert model.result_.converged
    assert model.predict_parameters(X)["tail"].max() < 1e-5
    (message,) = [text for text in model.result_.warnings if "GeneralizedGammaLSS(" in text]
    assert "tail" in message and ("location" in message) == (form == "location")
    ours, theirs = model.result_.log_likelihood, simpler.result_.log_likelihood
    assert ours == pytest.approx(theirs, rel=1e-8)
    np.testing.assert_allclose(model.predict(X), simpler.predict(X), rtol=1e-5)
    _, errors = model.predict_link(X.iloc[:2], se_fit=True)
    np.testing.assert_array_equal(np.isnan(errors), [[False, False, False, True]] * 2)
    # Intervals that read tail are blank at the tail = 0 limit (as LomaxLSS's are); mean intervals are not.
    assert model.posterior_bounds(X.iloc[:3], ("quantile", 0.99))["sd"].isna().all()
    if form == "mean":
        spread = [m.posterior_bounds(X.iloc[:3], "mean")["sd"] for m in (model, simpler)]
        np.testing.assert_allclose(*spread, rtol=0.1)


def test_a_tail_that_is_there_is_not_called_absent():
    """Fits with a genuine tail, a large undetermined tail or an undetermined shape coefficient would falsely warn that tail is at 0."""
    X, y, mean = _spending()
    model = _fit(X, y)
    assert model.result_.converged and not model.result_.warnings
    np.testing.assert_allclose(model.predict(X), mean, rtol=0.1)
    draws = np.log(np.random.default_rng(34666).gamma(0.04, size=(2, 3000)))
    model = sg.SuperLSS(LOCATION, location=[]).fit(
        X.iloc[[0] * 3000], np.exp((draws[0] - draws[1]) / 75)
    )
    assert model.predict_parameters(X.iloc[:1])["tail"].iloc[0] > 100.0
    told = [*model.result_.warnings]
    X["region"] = np.where(np.arange(len(y)) == 0, "one row", X["region"])
    y = 3.0 * _burr(np.random.default_rng(764), len(y), 2.4, 0.6, 0.6)
    y[0] = 20.0
    model = sg.SuperLSS(LOCATION, location=[], shape=[sg.cat("region")]).fit(X, y)
    errors = model.predict_link(X.iloc[:2], se_fit=True)[1]
    assert np.isnan(errors["shape"].iloc[0]) and np.isfinite(errors["tail"]).all()
    told += model.result_.warnings
    assert not [text for text in told if "tail is at 0" in text]


@FORMS
@pytest.mark.parametrize("base", ["a", "b"])
def test_one_region_without_a_heavier_tail_does_not_condemn_the_law(family, base):
    """When only one level lacks a heavier tail, the fit would omit the affected coefficient name or wrongly advise switching to GeneralizedGammaLSS."""
    rng = np.random.default_rng(764)
    X = pd.DataFrame({"region": np.repeat(["a", "b"], 2200)})
    y = np.concatenate((_burr(rng, 2200, 2.5, 1.0, 1.0), np.exp(rng.normal(0.0, 0.5, 2200))))
    term = [sg.cat("region", base=base)]
    model = sg.SuperLSS(family, **{family.parameters[0].name: term, "scale": term, "tail": term})
    (message,) = model.fit(X, y).result_.warnings
    assert ("'tail:region'" if base == "a" else "'tail:region[reference level]'") in message
    assert "simpler tail term" in message and "GeneralizedGammaLSS" not in message


def test_a_row_without_a_mean_blanks_its_own_predictions_only():
    """Extrapolating one row outside the finite-mean region would fail or corrupt predictions on valid rows alongside it."""
    rng = np.random.default_rng(801)
    X = pd.DataFrame({"x": rng.uniform(-1, 1, 1000)})
    a, log_b, p, q = _usual(np.exp(1.0 + 0.3 * X["x"]), np.exp(0.5 * X["x"] - 0.5), 0.3, 0.6, True)
    y = np.exp(log_b) * _burr(rng, 1000, a, p, q)
    model = sg.SuperLSS(MEAN, mean=["x"], scale=["x"]).fit(X, y)
    far = pd.DataFrame({"x": [0.0, 25.0]})
    assert model.predict_parameters(far)["scale"].iloc[1] > 1.5e4
    for read in (
        lambda X: model.predict_quantile(X, 0.5),
        lambda X: model.predict_cdf(X, 1.0),
        lambda X: model.predict_mean_excess(X, 1.0),
    ):
        with pytest.warns(UserWarning):
            got = np.ravel(read(far))
        assert np.isnan(got[1]) and got[0] == np.ravel(read(far.iloc[:1]))[0]


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("hurdle", [False, True], ids=["bare", "hurdle"])
def test_a_fit_stopped_by_an_infinite_mean_names_the_location_form(method, hurdle):
    """A mean-form fit on infinite-mean data (index 0.8), via fit or fit_reml and bare or in Hurdle, would stall without advising parametrisation='location'."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"age": rng.uniform(-1, 1, 3000)})
    y = np.exp(1.0 + 0.5 * X["age"].to_numpy()) * _burr(rng, 3000, 1.6, 1.2, 0.5)
    family, zero = (sg.Hurdle(MEAN), {"zero": []}) if hurdle else (MEAN, {})
    y[:: 5 if hurdle else len(y)] *= 0.0 if hurdle else 1.0
    with pytest.warns(UserWarning, match="parametrisation='location'"):
        model = getattr(sg.SuperLSS(family, mean=["age"], **zero), method)(X, y)
    assert not model.result_.converged


def test_data_without_a_mean_fit_in_the_location_form():
    """Location-form GB2LSS would fail to fit infinite-mean data (index 0.8), return a finite mean instead of inf, or fail to return finite quantiles."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"age": rng.uniform(-1, 1, 3000)})
    y = np.exp(1.0 + 0.5 * X["age"].to_numpy()) * _burr(rng, 3000, 1.6, 1.2, 0.5)
    model = sg.SuperLSS(LOCATION, location=["age"]).fit(X, y)
    assert model.result_.converged and np.isinf(model.predict(X)).all()
    assert np.isfinite(model.predict_quantile(X, 0.99)).all()
    _, scale, shape, tail = model.predict_parameters(X).iloc[0]
    a, _, _, q = _usual(0.0, scale, shape, tail, False)
    assert a * q == pytest.approx(0.8, abs=0.1)
    rows = np.array([[3.0, 1.5, 0.0, 2.0], [3.0, 0.5, 0.0, 0.5]])
    np.testing.assert_array_equal(MEAN.has_law(rows), [False, True])


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_an_awkward_book_ends_at_the_optimum_found_from_the_truth(unit):
    """An ill-scaled REML design (raw calendar year, smooth, random effect, shape factor and 1e-6 to 1e6 response units) would fail to converge or recover parameters."""
    rng, n = np.random.default_rng(12), 4000
    X = pd.DataFrame({"year": rng.integers(2010, 2024, n) * 1.0, "age": rng.uniform(18, 90, n)})
    ward = rng.integers(0, 60, n)
    X["ward"] = [f"w{i:02d}" for i in ward]
    X["sex"] = rng.choice(["f", "m"], n)
    theta = np.column_stack(
        [
            0.12 * (X["year"] - 2016)
            + 0.8 * np.sin(X["age"] / 12.0)
            + rng.normal(0, 0.3, 60)[ward],
            np.exp(-0.6 + 0.4 * (X["sex"] == "m")),
            0.8 - 1.2 * (X["sex"] == "m"),
            np.full(n, 0.4),
        ]
    )
    a, log_b, p, q = _usual(*theta.T, False)
    y = unit * np.exp(log_b) * _burr(rng, n, a, p, q)
    terms = {
        "location": ["year", sg.s("age", k=8), sg.re("ward")],
        "scale": [sg.cat("sex")],
        "shape": [sg.cat("sex")],
    }
    model = sg.SuperLSS(LOCATION, **terms).fit_reml(X, y)
    assert model.result_.converged and not model.result_.warnings
    fitted = model.predict_parameters(X).to_numpy(copy=True)
    fitted[:, 0] -= np.log(unit)
    assert np.sqrt(np.mean((fitted[:, 0] - theta[:, 0]) ** 2)) < 0.12
    np.testing.assert_allclose(fitted[:, 1], theta[:, 1], rtol=0.15)
    np.testing.assert_allclose(fitted[:, 2], theta[:, 2], atol=0.35)
    plan = LOCATION.bind_likelihood(y / unit, weights(np.ones(n)), COMPLETE_OBSERVATION)
    values = [
        LOCATION.evaluate_natural(y / unit, at, plan).optimizing_log_likelihood.sum()
        for at in (fitted, theta)
    ]
    assert values[0] > values[1]


def test_curves_in_every_parameter_are_found():
    """REML with smooth curves in all four parameters would fail to converge or recover the mean and scale curves."""
    rng, n = np.random.default_rng(0), 3000
    X = pd.DataFrame({"age": rng.uniform(-1, 1, n)})
    wave = np.sin(3.0 * X["age"].to_numpy())
    theta = np.exp([1.0 + 0.7 * wave, -0.7 + 0.2 * wave, 0.0 * wave, -0.7 + 0.5 * wave])
    theta[2] = 0.3 - 0.4 * wave
    a, log_b, p, q = _usual(*theta, True)
    curves = {name: [sg.s("age")] for name in ("mean", "scale", "shape", "tail")}
    model = sg.SuperLSS(MEAN, **curves).fit_reml(X, np.exp(log_b) * _burr(rng, n, a, p, q))
    assert model.result_.converged
    np.testing.assert_allclose(model.predict(X), theta[0], rtol=0.15)
    np.testing.assert_allclose(model.predict_parameters(X)["scale"], theta[1], rtol=0.25)


@pytest.mark.parametrize("discrete", [False, True])
def test_smooth_and_random_terms_with_weights_agree_with_repeated_rows(discrete):
    """Frequency-weighted REML fits (exact or binned) would disagree with fitting the same replicated rows."""
    X, y, _ = _spending(n=1500)
    X["ward"] = [f"w{i}" for i in np.random.default_rng(2).integers(0, 12, len(y))]
    counts = np.random.default_rng(3).integers(1, 4, len(y))
    rows = np.repeat(np.arange(len(y)), counts)

    def predicted(X_fit, y_fit, **weight):
        terms = {"mean": [sg.s("age", k=6), sg.re("ward")], "shape": [sg.cat("region")]}
        model = sg.SuperLSS(MEAN, **terms, discrete=discrete, weight_semantics="frequency")
        return model.fit_reml(X_fit, y_fit, **weight).predict_parameters(X)

    repeated = predicted(X.iloc[rows].reset_index(drop=True), y[rows])
    np.testing.assert_allclose(predicted(X, y, sample_weight=counts), repeated, rtol=1e-3)


@FORMS
def test_a_pile_of_censored_rows_is_not_read_as_a_spike(family):
    """Heavy right-censoring at one limit (about 19% of rows) would mislead the starting fit into an extreme shape and tail."""
    truth = [np.exp(1.1), 0.37, 0.35, 1.25]
    a, log_b, p, q = _usual(*truth, True)
    y = np.exp(log_b) * _burr(np.random.default_rng(294018), 4500, a, p, q)
    X = pd.DataFrame({"x": np.zeros(len(y))})
    model = sg.SuperLSS(family, **{family.parameters[0].name: []})
    model.fit(X, np.minimum(y, 4.0), censored=y >= 4.0)
    assert model.result_.converged and not model.result_.warnings
    np.testing.assert_allclose(model.predict(X), truth[0], rtol=0.03)
    np.testing.assert_allclose(model.predict_parameters(X)["shape"], 0.35, atol=0.4)


def test_a_ward_with_no_completed_stay_is_named():
    """A categorical level whose rows are all right-censored would fail to raise SeparationError naming the separated location predictor."""
    X, y, _ = _spending(n=1500)
    open_still = (X["region"] == "b").to_numpy() | (y > np.quantile(y, 0.9))
    strict = sg.SuperLSS(LOCATION, location=[sg.cat("region")], separation="error")
    with pytest.raises(sg.SeparationError, match=r"(?s)Censoring separation.*'location:region'"):
        strict.fit(X, y, censored=open_still)


@FORMS
def test_censored_rows_recover_the_mean_of_the_complete_ones(family):
    """Right-censored observations would fail to recover the median and upper quantiles of the complete-data fit."""
    X, y, _ = _spending(n=4000)
    limit = np.quantile(y, 0.9)
    complete = _fit(X, y, family)
    first = family.parameters[0].name
    model = sg.SuperLSS(
        family, **{first: ["age", sg.cat("region")], "scale": [sg.cat("region")]}
    ).fit(X, np.minimum(y, limit), censored=y >= limit)
    assert model.result_.converged
    ratio = model.predict_quantile(X, 0.5) / complete.predict_quantile(X, 0.5)
    np.testing.assert_allclose(ratio, 1.0, atol=0.03)
    assert np.mean(model.predict_quantile(X, 0.95)) == pytest.approx(
        np.mean(complete.predict_quantile(X, 0.95)), rel=0.15
    )


def test_a_hurdle_takes_the_family():
    """Hurdle(GB2LSS()) would fail to match the zero probability and positive-row quantiles of GB2LSS fitted on positive rows alone."""
    X, y, _ = _spending(n=3000)
    zeros = np.where(np.arange(len(y)) % 4 == 0, 0.0, y)
    keep = zeros > 0.0
    model = sg.SuperLSS(sg.Hurdle(MEAN), mean=["age"], zero=[]).fit(X, zeros)
    alone = sg.SuperLSS(MEAN, mean=["age"]).fit(X[keep].reset_index(drop=True), zeros[keep])
    chance = model.predict_parameters(X)["zero"]
    np.testing.assert_allclose(chance, 0.25, rtol=1e-6)
    above = np.asarray(model.predict_quantile(X, 0.25 + 0.75 * 0.9))
    np.testing.assert_allclose(above, alone.predict_quantile(X, 0.9), rtol=0.02)


def test_a_hurdle_passes_on_what_the_family_has():
    """Hurdle(GB2LSS()) would lose the tail helper, the base family's starting_lambda or the Hurdle-wrapped GeneralizedGammaLSS warning at tail 0."""
    family = sg.Hurdle(MEAN)
    assert family.starting_lambda == MEAN.starting_lambda
    assert sg.Hurdle(sg.GammaLS()).starting_lambda == 1.0
    X, y, _ = _spending(seed=2, tail=0.0)
    y[::5] = 0.0
    model = sg.SuperLSS(family, family.mean("age"), family.tail(), zero=[]).fit(X, y)
    (message,) = model.result_.warnings
    assert "'tail:(intercept)'" in message and "Use Hurdle(GeneralizedGammaLSS())" in message


@FORMS
def test_a_saved_model_predicts_as_it_did(family, tmp_path):
    X, y, _ = _spending(n=800)
    model = _fit(X, y, family)
    joblib.dump(model, tmp_path / "model.joblib")
    loaded = joblib.load(tmp_path / "model.joblib")
    assert loaded.family == family and loaded.family.to_config() == family.to_config()
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    np.testing.assert_array_equal(loaded.predict_quantile(X, 0.99), model.predict_quantile(X, 0.99))


def test_what_the_family_refuses():
    with pytest.raises(ValueError, match="parametrisation"):
        sg.GB2LSS(parametrisation="median")
    with pytest.raises(ValueError, match="scale_floor"):
        sg.GB2LSS(scale_floor=-1.0)
    with pytest.raises(TypeError, match="got GB2LSS"):
        sg.Splice(MEAN, threshold=1.0)
    with pytest.raises(ValueError, match="above 0"):
        MEAN.bind_likelihood(np.zeros(1), weights([1]), COMPLETE_OBSERVATION)
    with pytest.raises(UnsupportedLikelihoodContractError, match="prior"):
        MEAN.bind_likelihood(np.ones(1), weights([2.0], "prior"), COMPLETE_OBSERVATION)
