"""Tests for ``BoxCoxTLSS``: row derivatives and windows against mpmath, fits against SciPy,
centile curves, scale-limit disclosures and refusal of mean-only readers."""

from itertools import combinations_with_replacement
from math import factorial

import joblib
import mpmath as mp
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, stats
from sklearn.model_selection import KFold

import superglm as sg
from superglm.distributional.checks.scores import crps_numeric
from superglm.distributional.family import COMPLETE_OBSERVATION, bounded_observation
from superglm.distributional.kernels import box_cox_t
from superglm.distributional.observation import ResponseBounds
from superglm.editor import mean_checks, threshold_checks
from superglm.editor.checks import offered_checks
from superglm.editor.evaluation import EvaluationDataset
from tests.test_declared_scalar_adapter import weights

HEAVY, LMS = sg.BoxCoxTLSS(), sg.BoxCoxTLSS(heavy_tails=False)
FORMS = pytest.mark.parametrize("family", [HEAVY, LMS], ids=["t", "normal"])
# (location, scale, power, df): ordinary; leaning far to the right; log scale; a wide law of which
# 27% is cut off at 0; almost no power with tails too heavy for a smooth cut-off; nearly normal.
THETA = np.array(
    [
        [100.0, 0.1, 1.0, 5.0],
        [2.0, 0.3, -1.5, 8.0],
        [1e-4, 0.2, 0.0, 5.0],
        [5.0, 1.2, 1.5, 6.0],
        [1.0, 0.15, -1e-3, 2.5],
        [1e5, 0.05, 2.0, 1e6],
    ]
)
INF = np.inf


def _own(family, theta=THETA):
    return theta[:, : len(family.parameters)]


def _above(z, df=None):
    """Return the standard Student-t (or normal when ``df is None``) survival probability above ``z``."""
    if z < 0:
        return 1 - _above(-z, df)
    if df is None:
        return mp.erfc(z / mp.sqrt(2)) / 2
    if z * z < 0.1 * df:
        height = mp.gamma((df + 1) / 2) / mp.gamma(df / 2) / mp.sqrt(mp.pi * df)
        return mp.mpf(1) / 2 - height * z * mp.hyp2f1(0.5, (df + 1) / 2, 1.5, -z * z / df)
    return mp.betainc(df / 2, 0.5, 0, df / (df + z * z), regularized=True) / 2


def _point(y, location, scale, power):
    x = mp.log(y / location)
    return (mp.expm1(power * x) / power if power else x) / scale


def _log_kept(scale, power, df=None):
    return mp.log1p(-_above(1 / (scale * abs(power)), df)) if power else mp.mpf(0)


def _log_density(y, location, scale, power, df=None):
    z, x = _point(y, location, scale, power), mp.log(y / location)
    if df is None:
        law = -z * z / 2 - mp.log(2 * mp.pi) / 2
    else:
        law = mp.loggamma((df + 1) / 2) - mp.loggamma(df / 2) - mp.log(df * mp.pi) / 2
        law -= (df + 1) / 2 * mp.log1p(z * z / df)
    return power * x - mp.log(y) - mp.log(scale) + law - _log_kept(scale, power, df)


def _chance(lower, upper, location, scale, power, df=None):
    """Return ``P(lower < Y <= upper)`` from the nearer tail of the standard law in mpmath."""
    end = -1 / (power * scale) if power else None
    low = (end if power > 0 else -mp.inf) if lower == 0 else _point(lower, location, scale, power)
    high = (end if power < 0 else mp.inf) if upper == INF else _point(upper, location, scale, power)
    if low + high < 0:
        low, high = -high, -low
    chance = _above(low, df) - (_above(high, df) if high != mp.inf else 0)
    return chance / mp.exp(_log_kept(scale, power, df))


def _agrees_along(jets, row, law, tolerance):
    """Assert packed ``jets`` match a 50-digit Taylor series of ``law`` along random directions."""
    size = np.array([row[0], row[1], 1.0, row[-1] - 1.0])[: len(row)]
    for way in np.random.default_rng(0).normal(size=(2, len(row))) * 0.2 * size:
        with mp.workdps(50):
            start, step = ([mp.mpf(float(v)) for v in part] for part in (row, way))
            series = mp.taylor(lambda t: law(*(a + t * b for a, b in zip(start, step))), 0, 4)
        for order, (jet, term) in enumerate(zip(jets, series, strict=True)):
            parts = np.ravel(jet) * [
                np.prod([way[j] ** at.count(j) / factorial(at.count(j)) for j in set(at)])
                for at in combinations_with_replacement(range(len(row)), order)
            ]
            scale = max(1.0, np.abs(parts).max())
            assert parts.sum() == pytest.approx(float(term), abs=tolerance * scale)


def _jets(family, y, theta, plan):
    out = family.evaluate_natural(y, theta, plan)
    assert out.valid is None or out.valid.all()
    value = out.optimizing_log_likelihood + out.parameter_independent_carrier
    return value, out.score, out.hessian_packed, *family._higher(y, theta, plan, 4)


@FORMS
def test_the_law_and_its_derivatives_are_right_to_order_four(family):
    """Log-density and natural derivatives through order 4 match mpmath near the median and in both tails.

    If this fails, score, Hessian and LAML smoothing derivatives are wrong. Mutation check:
    dropping the truncation term whenever its probability is below 1e-17 breaks fourth derivatives
    at ``power = -1e-3``.
    """
    theta = _own(family)
    for p in (1e-6, 0.3, 0.9, 1.0 - 1e-6):
        y = family.quantile(p, theta) * 1.01
        plan = family.bind_likelihood(y, weights(np.full(len(y), 2)), COMPLETE_OBSERVATION)
        jets = _jets(family, y, theta, plan)
        for i, row in enumerate(theta):
            at = mp.mpf(float(y[i]))
            law = lambda *own: 2 * _log_density(at, *own)  # noqa: E731
            _agrees_along([jet[i] for jet in jets], row, law, 1e-10)


@FORMS
@pytest.mark.parametrize(
    ("side", "low", "high"),
    [(0, 0.2, INF), (0, 0.0, 0.9), (0, 0.1, 0.8), (1, 0.0, INF), (-1, 0.0, INF), (1, 0.05, 0.99)]
    + [(2, 0.0, INF), (-2, 0.0, INF)],
)
def test_censored_and_truncated_rows_are_right_to_order_four(family, side, low, high):
    """Censored and truncated window probabilities and derivatives through order 4 match mpmath.

    Covers windows ending at extreme quantiles (``side`` 2 and -2 test censoring at 1e-12 beside
    the finite transformed endpoint). Mutation check: subtracting two tails makes those
    derivatives wrong by 2e-4 or NaN.
    """
    # At a power near 0 the t's far centiles leave float64.
    theta = _own(family, THETA[[0, 1, 3, 5]] if abs(side) == 2 else THETA)
    y = family.quantile({2: 1.0 - 1e-12, -2: 1e-12}.get(side, 0.6), theta)
    side = int(np.sign(side))
    lower = family.quantile(low, theta) if low else np.zeros(len(y))
    upper = family.quantile(high, theta) if high < INF else np.full(len(y), INF)
    bounds = ResponseBounds.from_arrays(lower, upper, np.full(len(y), side))
    plan = family.bind_likelihood(y, weights(np.ones(len(y))), bounded_observation(bounds))
    jets = _jets(family, y, theta, plan)
    for i, row in enumerate(theta):

        def law(*own):
            if side == 0:
                value = _log_density(mp.mpf(float(y[i])), *own)
            else:
                ends = (y[i], upper[i]) if side > 0 else (lower[i], y[i])
                value = mp.log(_chance(*map(mp.mpf, ends), *own))
            return value - mp.log(_chance(mp.mpf(lower[i]), mp.mpf(upper[i]), *own))

        _agrees_along([jet[i] for jet in jets], row, law, 1e-7)


@FORMS
def test_chances_and_centiles_are_the_laws_far_into_both_tails(family):
    """CDF, survival probabilities and quantiles stay accurate far into both tails and handle NaN and invalid levels.

    If this fails, extreme centiles underflow, overflow or diverge from the fitted CDF.
    """
    theta = _own(family)
    for p in (1e-9, 0.03, 0.5, 0.97, 1.0 - 1e-9):
        y = family.quantile(p, theta)
        np.testing.assert_allclose(family.cdf(y, theta), p, rtol=1e-6 if p < 0.5 else 1e-12)
    # At 1 - 1e-14, the gap to the finite transformed endpoint would cancel by subtraction.
    far = np.array([[1.0, 0.3, -3.0, 2.9], [1.0, 0.3, 3.0, 2.9]])
    found = [HEAVY.quantile(1.0 - 1e-14, far[:1])[0], 1.0 / HEAVY.quantile(1e-14, far[1:])[0]]
    np.testing.assert_allclose(found, 29139.315123, rtol=1e-3)
    assert found[0] == pytest.approx(29139.31512343899, rel=1e-9)
    for times in (1e-3, 0.5, 3.0, 1e4):
        y = times * theta[:, 0]
        above = np.exp(family.log_window_probability(y, INF, theta))
        below = np.exp(family.log_window_probability(0.0, y, theta))
        for i, row in enumerate(theta):
            ends = mp.mpf(float(y[i])), [mp.mpf(float(v)) for v in row]
            assert above[i] == pytest.approx(float(_chance(ends[0], INF, *ends[1])), rel=1e-7)
            assert below[i] == pytest.approx(float(_chance(0, ends[0], *ends[1])), rel=1e-7)
            assert family.cdf(y, theta)[i] == pytest.approx(below[i], abs=1e-14)
    np.testing.assert_array_equal(family.cdf(np.zeros(len(theta)), theta), 0.0)
    # Missing response yields NaN.
    assert np.isnan(family.cdf(np.full(len(theta), np.nan), theta)).all()
    for level in (0.0, 1.0, np.nan):
        with pytest.raises(ValueError, match="strictly inside"):
            family.quantile(level, theta)


def _below(family, theta, level):
    """Return the truncated expectation up to ``level`` minus ``level * P(Y > level)``."""
    read = lambda u: 1.0 - family.cdf(np.array([u]), theta)[0]  # noqa: E731
    share = 1.0 - family.cdf(np.array([level]), theta)[0]
    return integrate.quad(read, 0.0, level, epsrel=1e-10, limit=400)[0] - level * share


@pytest.mark.parametrize(
    ("row", "mean", "score"),
    [
        ((3.0, 0.4, 0.8, 5.0), True, True),
        ((3.0, 0.3, 0.2, 4.0), False, True),  # power * df = 0.8
        ((3.0, 0.3, 0.1, 4.0), False, False),
        ((3.0, 0.3, 0.0, 4.0), False, False),
        ((3.0, 0.3, -2.0, 4.0), True, True),
        ((3.0, 0.3, -0.7), False, True),
        ((3.0, 0.3, 0.0), True, True),
        ((3.0, 1.5, 3.0), True, True),
        ((1.5e-17, 5.8e8, 0.503), True, True),  # squared normal draws: location at 0
        ((3e18, 3.8e9, -0.503, 60.0), False, True),  # their reciprocals
        ((1.0, 0.65, -0.5001), False, True),
        ((1.0, 0.66, -0.5001, 3.9), False, True),
        ((1.0, 0.66, 0.51 / 3.9, 3.9), False, True),
        ((1.0, 0.4, -1.0001), True, True),
    ],
)
def test_tail_means_and_the_crps_exist_where_the_tail_index_allows(row, mean, score):
    """Mean excess, expected shortfall and CRPS match numerical integration and return inf where they diverge.

    Mutation check: integrating around ``location`` alone drops the mean excess and halves CRPS
    on the ``location = 1.5e-17`` row and severely understates CRPS at tail index 0.5001.
    """
    family, theta = (HEAVY if len(row) == 4 else LMS), np.array([row])
    index = family.tail_index(theta)[0]

    def above(y):
        return np.exp(family.log_window_probability(np.array([y]), INF, theta)[0])

    def integral(times, start):
        # In log(y): these tails can need amounts past 1e100. From the end on, a power law.
        points = start + np.array([0.0, 1.0, 5.0, 30.0, 100.0, 300.0 if index < 3.0 else 600.0])
        parts = zip(points[:-1], points[1:])
        end, read = np.exp(points[-1]), lambda x: above(np.exp(x)) ** times * np.exp(x)
        rest = above(end) ** times * end / (times * index - 1.0) if index < 3.0 else 0.0
        return rest + sum(integrate.quad(read, a, b, epsrel=1e-9, limit=400)[0] for a, b in parts)

    level = family.quantile(0.9, theta)[0]
    shortfall = family.expected_shortfall(0.9, theta)[0]
    excess = family.mean_excess(np.array([level]), theta)[0]
    if mean:
        truth = integral(1, np.log(level)) / 0.1
        assert excess == pytest.approx(truth, rel=1e-6)
        assert shortfall == pytest.approx(level + truth, rel=1e-6)
        whole = family.mean_excess(np.array([0.0]), theta)[0]
        assert whole == pytest.approx(level * 0.1 + truth * 0.1 + _below(family, theta, level))
        assert family.mean_excess(np.array([-1.0]), theta)[0] == pytest.approx(whole + 1.0)
        for far in (1e10, 1e100):
            assert 0.0 <= family.mean_excess(np.array([far]), theta)[0] < INF
    else:
        assert excess == shortfall == INF
    for y in (0.5, 3.0, 20.0):
        found = crps_numeric(family, np.array([y]), theta)[0]
        if not score:
            assert found == INF
            continue
        low = integrate.quad(lambda u: family.cdf(np.array([u]), theta)[0] ** 2, 0, y, limit=400)[0]
        high = integral(2, np.log(y))
        assert found == pytest.approx(low + high, rel=1e-6)


def _children(seed=1, n=1500, power=-1.0, df=6.0):
    """Generate a right-skewed positive body measurement against age (90 at birth to 150 at age 20)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.uniform(0.0, 20.0, n), "sex": rng.choice(["f", "m"], n)})
    age = X["age"].to_numpy()
    median, scale = 90.0 + 60.0 * np.sqrt(age / 20.0), 0.06 + 0.003 * age
    z = rng.standard_t(df, n) if np.isfinite(df) else rng.normal(size=n)
    grown = np.maximum(power * scale * z, -0.95)
    return X, median * (np.exp(np.log1p(grown) / power) if power else np.exp(scale * z)), median


@FORMS
@pytest.mark.parametrize("cut", ["none", "censored", "truncated", "detection limit"])
def test_a_fit_is_the_independent_optimum_with_its_standard_errors(family, cut):
    """Fitted coefficients and standard errors match SciPy's optimum on complete, censored and truncated data.

    The detection-limit case left-censors 45% of rows and includes one uninformative row
    right-censored at 0. Mutation check: reading left-censored rows as exact in the start traps
    the t fit at df = 1, and the row at 0 breaks both forms.
    """
    X, y, _ = _children()
    options, kept = {}, np.ones(len(y), dtype=bool)
    if cut == "censored":
        at = y > 170.0
        y, options = np.minimum(y, 170.0), {"censored": at}
    elif cut == "truncated":
        kept, options = y > 100.0, {"truncation": (100.0, None)}
    elif cut == "detection limit":
        limit = np.quantile(y, 0.45)
        at, y = y < limit, np.maximum(y, limit)
        side = np.where(at, "left", "none").astype(object)
        y[0], side[0], at[0] = 0.0, "right", False
        options = {"censored": side}
    X, y = X[kept].reset_index(drop=True), y[kept]
    model = sg.SuperLSS(family, location=["age"], scale=[sg.cat("sex")]).fit(X, y, **options)
    age, male = X["age"].to_numpy(), (X["sex"] == "m").to_numpy()
    heavy = len(family.parameters) == 4

    def loss(beta):
        scale, power = 0.001 + np.exp(beta[2] + beta[3] * male), beta[4]
        law = stats.t(1.0 + np.exp(beta[5])) if heavy else stats.norm
        end = law.cdf(1.0 / np.abs(scale * power))

        def point(value):
            return np.expm1(power * (np.log(value) - beta[0] - beta[1] * age)) / power / scale

        def above(value):
            return law.sf(point(value)) - (1.0 - end if power < 0.0 else 0.0)

        shown = np.where(y > 0.0, y, 1.0)
        x = np.log(shown) - beta[0] - beta[1] * age
        rows = law.logpdf(point(shown)) + power * x - np.log(shown) - np.log(scale)
        if cut == "censored":
            rows = np.where(at, np.log(above(y)), rows)
        base = end if cut != "truncated" else above(100.0)
        if cut == "detection limit":
            rows = np.where(at, np.log(base - above(shown)), np.where(y > 0.0, rows, np.log(base)))
        return -(rows - np.log(base)).sum()

    found = np.array(list(model.coef_.values()))
    start = np.array([4.6, 0.02, -2.5, 0.0, -1.0, 1.5])[: len(found)]
    best = optimize.minimize(loss, start, method="BFGS", options={"gtol": 1e-4})
    steps = 1e-4 * np.diag([1.0, 0.1, 1.0, 1.0, 1.0, 1.0])[: len(found), : len(found)]
    curvature = [
        [
            (loss(found + a + b) - loss(found + a - b) - loss(found - a + b) + loss(found - a - b))
            / (4.0 * a.sum() * b.sum())
            for a in steps
        ]
        for b in steps
    ]
    errors = np.sqrt(np.diag(np.linalg.inv(curvature)))
    assert model.result_.converged and not model.result_.warnings
    assert model.result_.log_likelihood == pytest.approx(-best.fun, abs=1e-5)
    np.testing.assert_allclose((found - best.x) / errors, 0.0, atol=5e-3)
    np.testing.assert_allclose(np.sqrt(np.diag(model.covariance_)), errors, rtol=5e-3)


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("fit", ["heavy", "lms"])
def test_centile_curves_split_the_rows_and_only_location_knows_the_unit(fit, discrete):
    """Fitted centile curves enclose the expected row shares, match ``predict()`` at the median, and scale cleanly with units.

    If this fails, changing measurement units alters ``scale`` or ``power`` or centiles mis-cover the data.
    """
    heavy = fit == "heavy"
    X, y, median = _children(n=4000, df=6.0 if heavy else INF)
    family = sg.BoxCoxTLSS(heavy_tails=heavy)
    age = sg.s("age")
    terms = {"location": [age], "scale": [age], "power": [age]}
    model, large = (
        sg.SuperLSS(family, **terms, discrete=discrete).fit_reml(X, unit * y) for unit in (1.0, 1e4)
    )
    assert model.result_.converged and not model.result_.warnings
    for level in (0.03, 0.1, 0.5, 0.9, 0.97):
        inside = np.mean(y <= model.predict_quantile(X, level))
        assert abs(inside - level) < 3.0 * np.sqrt(level * (1.0 - level) / len(y))
    assert np.sqrt(np.mean((model.predict(X) / median - 1.0) ** 2)) < 0.02
    np.testing.assert_allclose(model.predict(X), model.predict_quantile(X, 0.5), rtol=1e-12)
    ours, theirs = model.predict_parameters(X), large.predict_parameters(X)
    np.testing.assert_allclose(1e-4 * large.predict(X), model.predict(X), rtol=1e-5)
    for name in ("scale", "power"):
        np.testing.assert_allclose(theirs[name], ours[name], rtol=1e-3, atol=1e-3)


def test_normal_tails_say_so_once_and_give_the_lms_fit():
    """Normal-tailed data emit one warning naming ``heavy_tails=False`` while matching the LMS centiles.

    If this fails, users get spurious or missing advice when ``df`` has no finite estimate.
    """
    X, y, _ = _children(seed=6, n=3000, df=INF)
    terms = {"location": [sg.s("age")], "scale": ["age"]}
    ours, lms = (sg.SuperLSS(family, **terms).fit_reml(X, y) for family in (HEAVY, LMS))
    assert ours.result_.converged
    (note,) = ours.result_.warnings
    assert "df:(intercept)" in note and "heavy_tails=False" in note
    for level in (0.03, 0.5, 0.97):
        np.testing.assert_allclose(
            ours.predict_quantile(X, level), lms.predict_quantile(X, level), rtol=1e-4
        )


def test_levels_with_one_reading_leave_the_other_centiles_alone():
    """One-observation groups with their own scale leave the other groups' ``BoxCoxTLSS`` centiles intact.

    If this fails, one-observation levels drive the starting power to an extreme and ``fit_reml()``
    can report convergence on a degenerate fit with wrong centiles for every group.
    """
    level = np.repeat(list("abcde"), [400, 200, 40, 1, 1])
    median = np.repeat([1.5, 0.6, 0.35, 0.7, 0.8], [400, 200, 40, 1, 1])
    z = np.random.default_rng(0).normal(size=len(level))
    y = median * (1.0 + 0.4 * 0.4 * z) ** (1.0 / 0.4)
    X, kept = pd.DataFrame({"g": level}), level < "d"
    factor = [sg.cat("g", base="a")]
    model = sg.SuperLSS(LMS, location=factor, scale=factor).fit_reml(X, y)
    alone = sg.SuperLSS(LMS, location=factor, scale=factor)
    alone.fit_reml(X[kept].reset_index(drop=True), y[kept])
    assert model.result_.converged
    theta = model.predict_parameters(X).to_numpy()
    assert np.all(theta[:, 1] * np.abs(theta[:, 2]) < 1.0)
    rows = X.iloc[[0, 400, 600]]
    for p in (0.03, 0.5, 0.97):
        np.testing.assert_allclose(
            model.predict_quantile(rows, p), alone.predict_quantile(rows, p), rtol=5e-3
        )


def test_the_start_moves_each_row_by_its_own_scale_up_to_the_middle_one():
    """The Box-Cox start shifts each row's log location by the weighted median scaled residual times ``min(scale, median(scale))``.

    If this fails, the start weights, orders or scales residuals differently, letting tiny-scale or
    huge-scale rows distort the initial state passed to the solver.
    """
    location, scale = np.array([1.0, 2.0, 0.5, 3.0, 1.0]), np.array([0.02, 0.2, 0.4, 0.8, 4.0])
    count, step = np.array([3, 1, 1, 3, 2]), np.array([0.02, 0.2, 0.4, 0.4, 0.4])
    # Scaled residuals: -1 (weight 2), -0.5 (1), 0.25 (1), 0.75 (3, crosses half of 10), 3 (3).
    x = np.array([3.0, -0.5, 0.25, 0.75, -1.0]) * step
    shift, factor, power, _ = box_cox_t.box_cox_start(x, scale, count, heavy=False)
    assert shift == pytest.approx(0.75)
    left = x - 0.75 * step
    z = (np.expm1(power * left) / power if power else left) / scale
    assert factor == pytest.approx(np.sqrt(np.average(z**2, weights=count)))
    y, theta = location * np.exp(x), np.column_stack([location, scale, np.zeros(5)])
    plan = LMS.bind_likelihood(y, weights(count), COMPLETE_OBSERVATION)
    (start,) = LMS.starts_at(y, plan, theta)
    np.testing.assert_allclose(start.theta[:, 0], location * np.exp(0.75 * step))
    np.testing.assert_allclose(start.theta[:, 1], scale * factor)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_scale_slope_on_a_skewed_covariate_starts(method):
    """Pins that a ``BoxCoxTLSS`` scale slope on a right-skewed covariate starts without overflowing and recovers centiles on ordinary rows.

    If this fails, rows with a huge starting scale overflow their initial location and the fit
    raises or fails to converge.
    """
    rng = np.random.default_rng(10060)
    x = np.exp(rng.normal(0.0, 1.2, 400))
    truth = [np.exp(1.0 + 0.05 * np.minimum(x, 12.0)), np.exp(-2.0 + 0.25 * np.minimum(x, 12.0))]
    truth = np.column_stack([*truth, np.full(400, 0.5)])
    y = LMS.quantile(np.clip(rng.uniform(size=400), 1e-6, 1.0 - 1e-6), truth)
    X = pd.DataFrame({"x": x})
    model = getattr(sg.SuperLSS(LMS, location=["x"], scale=["x"]), method)(X, y)
    assert model.result_.converged
    rows = np.argsort(x)[[40, 200, 320]]
    for p in (0.1, 0.5, 0.9):
        np.testing.assert_allclose(
            model.predict_quantile(X.iloc[rows], p), LMS.quantile(p, truth[rows]), rtol=0.1
        )


@FORMS
def test_responses_crowded_at_zero_end_with_the_right_centiles(family):
    """Responses crowded towards 0 still produce accurate centiles, CDF and CRPS alongside one limit warning.

    If this fails, squared-normal-like data lose centile accuracy or emit noisy conditioning warnings.
    """
    y = np.random.default_rng(2).normal(size=3000) ** 2
    model = sg.SuperLSS(family, location=[]).fit(pd.DataFrame({"row": np.arange(3000)}), y)
    best = stats.chi2.logpdf(y, 1).sum()
    assert model.result_.log_likelihood > best - 0.5
    # Location and scale run off and have zero published variance; power keeps its standard error
    # with them left free in the curvature.
    error = np.sqrt(np.diag(model.covariance_))
    assert error[1] == 0.0 and 0.007 < error[2] < 0.02
    row = pd.DataFrame({"row": [0]})
    assert model.posterior_bounds(row, ("parameter", "power"), n_draws=50)["sd"][0] > 0.0
    for level in (0.1, 0.5, 0.9):
        found = model.predict_quantile(row, level)[0]
        assert np.mean(y <= found) == pytest.approx(level, abs=0.03)
        # Mutation check: near the end of the support this chance was a midpoint rule's, 0.02 off.
        assert model.predict_cdf(row, found)[0] == pytest.approx(level, abs=1e-6)
    # One runaway-limit warning, and CRPS matches the chi-squared truth.
    (note,) = [note for note in model.result_.warnings if "degrees of freedom" not in note]
    assert "3000 of 3000 rows" in note and "'scale:(intercept)'" in note and "column" not in note
    law = lambda u: stats.chi2.sf(u, 1)  # noqa: E731
    best = [integrate.quad(lambda u: law(u) ** 2, v, INF)[0] for v in (0.1, 2.0)]
    best = [
        b + integrate.quad(lambda u: (1 - law(u)) ** 2, 0, v)[0] for b, v in zip(best, (0.1, 2.0))
    ]
    np.testing.assert_allclose(model.scores(row.iloc[[0, 0]], [0.1, 2.0])["crps"], best, rtol=0.03)


@pytest.mark.parametrize("kind", ["at 0", "far", "equal"])
def test_rows_at_a_limit_are_counted_named_and_held(kind):
    """Limit rows are counted by frequency weight, named in the warning and summary, and held in draws.

    Mutation check: gating the warning on 50% of records hides a 900-row group of weight 5, and
    unheld limit rows abort posterior draws for the whole batch.
    """
    rng, n = np.random.default_rng(5), 3000
    group, z = np.arange(n) < 900, rng.normal(size=n)
    own = {"at 0": z**2, "far": z**-2.0, "equal": np.ones(n)}
    y = np.where(group, own[kind], np.exp(0.15 * rng.normal(size=n)))
    X = pd.DataFrame({"g": np.where(group, "b", "a")})
    terms = {name: [sg.cat("g", base="a")] for name in ("location", "scale", "power")}
    if kind == "equal":
        terms = {"location": [], "scale": terms["scale"]}
    model = sg.SuperLSS(LMS, weight_semantics="frequency", **terms)
    model.fit(X, y, sample_weight=np.where(group, 5.0, 1.0))
    (note,) = model.result_.warnings
    if kind != "equal":
        assert "4500 of 6600 rows" in note and "'location:g' and 'scale:g'" in note
        assert ("towards 0" if kind == "at 0" else "very large values") in note
        summary = " ".join(str(model.summary()).replace("║", " ").split())
        assert model.result_.limit_note in summary
    rows = X.iloc[[0, -1]]
    bounds = model.posterior_bounds(rows, ("quantile", 0.5), n_draws=200)
    assert np.isnan(bounds["sd"].iloc[0]) and 0.0 < bounds["sd"].iloc[1] < 0.02
    np.testing.assert_allclose(bounds["estimate"], model.predict(rows), rtol=1e-12)
    drawn = model.posterior_predictive(rows, 4000)
    for level in (0.25, 0.5, 0.75):
        below = np.mean(drawn <= model.predict_quantile(rows, level), axis=0)
        np.testing.assert_allclose(below, level, atol=0.03)


def test_a_crowded_group_too_small_to_tell_its_scale_from_infinite_says_so():
    """A crowded group stopping at a finite scale whose log SE exceeds 2 must still carry the Box-Cox limit warning and blank quantile bounds.

    If this fails, users get a misleading scatter warning or no warning at all, and finite intervals where the data cannot distinguish the scale from unbounded.
    """
    rng = np.random.default_rng(2)
    y = np.r_[np.exp(0.2 * rng.normal(size=600)), rng.normal(size=300) ** 2]
    X = pd.DataFrame({"g": np.repeat(["a", "b"], [600, 300])})
    terms = {name: [sg.cat("g")] for name in ("location", "scale", "power")}
    model = sg.SuperLSS(LMS, **terms).fit(X, y)
    _, scale, power = model.predict_parameters(X[-1:]).to_numpy()[0]
    assert 2.0 < scale * power < 100.0
    (note,) = model.result_.warnings
    assert "300 of 900 rows the responses crowd towards 0" in note and "'scale:g'" in note
    with pytest.warns(sg.NonEstimablePredictionWarning, match="1 row"):
        bounds = model.posterior_bounds(X.iloc[[0, -1]], ("quantile", 0.9), n_draws=50)
    assert np.isnan(bounds["sd"]).tolist() == [False, True]


def test_a_loose_scale_near_the_limit_is_named_blank_and_held():
    """A small sample crowded towards 0 whose link SE exceeds 2 must warn, blank quantile intervals and hold the law in predictive draws.

    If this fails, normal draws of the loose scale send the drawn 95th centile far above the fitted quantile with no warning.
    """
    y, X = np.random.default_rng(248).normal(size=60) ** 2, pd.DataFrame({"row": np.arange(60)})
    model = sg.SuperLSS(LMS, location=[]).fit(X, y)
    (note,) = model.result_.warnings
    assert "60 of 60 rows the responses crowd towards 0" in note and "'scale:(intercept)'" in note
    with pytest.warns(sg.NonEstimablePredictionWarning):
        bounds = model.posterior_bounds(X[:1], ("quantile", 0.95), n_draws=50)
        drawn = np.quantile(model.posterior_predictive(X[:1], 4000), 0.95)
    assert np.isnan(bounds["sd"][0])
    assert drawn == pytest.approx(model.predict_quantile(X[:1], 0.95)[0], rel=0.1)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_wide_scale_the_rows_determine_keeps_every_error(method):
    """Pins that a wide scale (scale * power > 1) determined by shared location and power keeps its standard errors without a warning.

    Failure means a group whose scale is well identified by the likelihood has its standard error blanked or its power standard error distorted.
    """
    rng = np.random.default_rng(0)
    width, frame = (
        np.repeat([0.15, 3.0], [800, 150]),
        pd.DataFrame({"g": ["a"] * 800 + ["b"] * 150}),
    )
    below = stats.norm.cdf(-1 / width)
    y = (1 + width * stats.norm.ppf(below + (1 - below) * rng.uniform(size=950))) ** 2
    model = getattr(sg.SuperLSS(LMS, location=[], scale=[sg.cat("g")]), method)(frame, y)
    assert model.result_.warnings == ()
    errors = model.predict_link(frame[-1:], se_fit=True)[1].to_numpy()[0]
    np.testing.assert_allclose(errors, [0.01062, 0.08840, 0.03904], rtol=0.02)


@pytest.mark.parametrize("base", ["a", "b"])
@pytest.mark.parametrize("own_power", [True, False], ids=["own powers", "one power"])
def test_a_lone_reading_leaves_the_other_groups_their_errors(own_power, base, monkeypatch):
    """A single-observation level at the Box-Cox limit must blank only itself and any diverging level, leaving healthy groups their standard errors under any reference.

    If this fails, healthy groups lose their standard errors alongside a lone observation. Under
    per-level powers the start is forced to a large power so the lone level reaches the limit
    instead of staying at its reading.
    """
    if own_power:
        start = (0.0, 1.0, 3.0, np.inf)
        monkeypatch.setattr(box_cox_t, "box_cox_start", lambda *args: start)
    laws = (
        [(10.0, 0.3, 1.5), (12.0, 0.33, 1.35)]
        if own_power
        else [(10.0, 0.3, 3.0), (12.0, 0.33, 2.7)]
    )
    rng = np.random.default_rng(3 if own_power else 123)
    low = 1e-4
    y = [LMS.quantile(rng.uniform(low, 1 - low, 150), np.tile(law, (150, 1))) for law in laws]
    y = np.r_[1000.0 if own_power else 50.0, np.concatenate(y)]
    frame = pd.DataFrame({"g": ["a"] + ["b"] * 150 + ["c"] * 150})
    names = ("location", "scale", "power") if own_power else ("location", "scale")
    model = sg.SuperLSS(LMS, **{name: [sg.cat("g", base=base)] for name in names})
    model.fit_reml(frame, y)
    with pytest.warns(sg.NonEstimablePredictionWarning):
        errors = model.predict_link(frame.drop_duplicates(), se_fit=True)[1].to_numpy()
    assert np.isnan(errors[0, :2]).all()
    known = [[0.02217, 0.07184], [0.02562, 0.08511]] if own_power else [[0.0884, 0.438]]
    np.testing.assert_allclose(errors[1 : 1 + len(known), :2], known, rtol=0.02)


@pytest.mark.pins_behaviour
def test_draws_of_a_small_crowded_sample_keep_to_its_fit():
    """Pins that predictive draws hold the whole row at its fitted law when Box-Cox location and scale are at their limit.

    If only scale were held, drawing location and power would push the drawn 95th centile well above the fitted quantile.
    """
    y = np.random.default_rng(37).normal(size=100) ** 2
    model = sg.SuperLSS(LMS, location=[]).fit(pd.DataFrame({"row": np.arange(100)}), y)
    row = pd.DataFrame({"row": [0]})
    drawn = np.quantile(model.posterior_predictive(row, 4000), 0.95)
    assert drawn == pytest.approx(model.predict_quantile(row, 0.95)[0], rel=0.1)


def test_a_repeated_value_is_named_and_the_floor_note_stays_away():
    """When over half of rows share one value, one warning names that value and suppresses the generic floor note.

    If this fails, users are told to lower ``scale_floor`` even though lowering it cannot fix a point mass.
    """
    y = np.r_[np.full(650, 100.0), 100.0 * np.exp(0.1 * np.random.default_rng(0).normal(size=350))]
    model = sg.SuperLSS(HEAVY, location=[]).fit(pd.DataFrame({"row": np.arange(1000)}), y)
    (note,) = model.result_.warnings
    assert "one value 100" in note and "median" in note and "Refit" not in note


@FORMS
@pytest.mark.parametrize("uncertain", [False, True])
def test_a_total_without_a_mean_prints_none(family, uncertain):
    """When any row has no finite mean, ``portfolio()`` warns, blanks mean and SD, serialises null, and keeps quantiles.

    If this fails, simulated totals report misleading sample averages for infinite-mean laws.
    """
    X, y, _ = _children(n=1500, power=-0.7)
    y = 100.0 * (y / 100.0) ** 4.0  # power -0.175, scale 0.4
    model = sg.SuperLSS(family, location=["age"]).fit(X, y)
    with pytest.warns(UserWarning, match="finite mean"):
        book = model.portfolio(X.head(8), by="sex", parameter_uncertainty=uncertain)
    assert np.isnan(book.total_mean) and np.isnan(book.total_sd)
    assert book.by_segment["mean_total"].isna().all() and book.to_json()["total_mean"] is None
    assert np.isfinite(list(book.total_quantiles.values())).all()


@FORMS
def test_the_editors_checks_answer_or_refuse_in_a_sentence(family):
    """Editor checks that need no mean run on ``BoxCoxTLSS`` while Mean reliability refuses in one sentence.

    If this fails, the editor crashes or hides working quantile and threshold checks on median families.
    """
    X, y, _ = _children(n=500)
    terms = {"location": [sg.s("age", k=6), sg.cat("sex")], "scale": ["age"]}
    model, edited = (sg.SuperLSS(family, **terms).fit(X, y, lambdas=v) for v in (1.0, 1e4))
    held = EvaluationDataset(
        "validation", "Validation", *_children(2, 300)[:2], None, None, "validation"
    )
    asked = {
        "check_exceedance": ["120.0"],
        "check_compare": ["sex"],
        "check_compare_threshold": ["sex"],
    }
    read = (*mean_checks.MEAN_REPORTS, *threshold_checks.THRESHOLD_REPORTS)
    bodies = {
        report: (
            mean_checks if report in mean_checks.MEAN_REPORTS else threshold_checks
        ).report_body(report, edited, held, asked.get(report, []), against=model)
        for report in read
    }
    assert "median" in bodies.pop("check_mean")["reason"]
    assert all(body["available"] for body in bodies.values()), bodies
    offered = {"check_exceedance", "check_compare", "check_threshold_calibration"}
    assert offered <= set(offered_checks(edited))
    body = bodies["check_compare"]
    assert body["mean"] is None and "median" in body["mean_reason"]
    assert body["overall"] == body["quantile"]["curves"]["0.5"]["total"]
    assert [part["n"] for part in body["by"]["segments"]] == held.X[
        "sex"
    ].value_counts().sort_index().tolist()


def test_nothing_reads_the_median_as_a_mean():
    """Every API method that requires a predicted mean refuses ``BoxCoxTLSS`` with a sentence naming median.

    If this fails, callers silently treat the predicted median as an expected value or expected total.
    """
    X, y, _ = _children(n=400)
    model = sg.SuperLSS(HEAVY, location=["age"]).fit(X, y)
    small = X.head(5)
    calls = [
        lambda: model.actual_expected(X, y, "sex"),
        lambda: model.mean_interval(small),
        lambda: model.posterior_bounds(small, "mean"),
        lambda: model.parameter_spread(X, threshold=150.0),
        lambda: sg.Forecast.from_model(model, X, y),
        lambda: model.offset_check(X, y),
        lambda: sg.cross_validate(model, X, y, cv=KFold(3), scoring="gini"),
    ]
    for call in calls:
        with pytest.raises((NotImplementedError, ValueError), match="median"):
            call()
    assert np.isnan(model.distribution_curve(X.head(1)).mean)
    bounds = model.posterior_bounds(small, ("quantile", 0.5))
    np.testing.assert_allclose(bounds["estimate"], model.predict(small), rtol=1e-12)
    # Heavy-tailed data fitted with the LMS form trigger centile-focused overdispersion advice.
    X, y, _ = _children(n=2000, df=2.5)
    advice = str(sg.SuperLSS(LMS, location=["age"]).fit(X, y).summary())
    assert "too narrow" in advice and "centile" in advice and "For the mean" not in advice


def test_a_saved_model_predicts_as_it_did_and_options_are_checked(tmp_path):
    X, y, _ = _children(n=400)
    family = sg.BoxCoxTLSS(heavy_tails=False, scale_floor=0.02)
    model = sg.SuperLSS(family, location=["age"]).fit(X, y)
    joblib.dump(model, tmp_path / "m")
    back = joblib.load(tmp_path / "m")
    assert back.family == family and "df" not in back.predict_parameters(X)
    np.testing.assert_array_equal(back.predict_quantile(X, 0.9), model.predict_quantile(X, 0.9))
    with pytest.raises(ValueError, match="scale_floor"):
        sg.BoxCoxTLSS(scale_floor=-1.0)
    with pytest.raises(TypeError, match="heavy_tails"):
        sg.BoxCoxTLSS(heavy_tails=1)
    scored = sg.SuperLSS(family, location=["age"], coefficient_curvature="fisher").fit(X, y)
    np.testing.assert_allclose(scored.predict(X), model.predict(X), rtol=1e-5)
    with pytest.raises(ValueError, match="above 0"):
        sg.SuperLSS(family, location=[]).fit(X, np.where(np.arange(400) == 3, 0.0, y))
