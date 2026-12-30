"""``SHASHLSS`` row law, fitting, recovery and boundary disclosures."""

import math
from itertools import combinations_with_replacement

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import superglm as sg
from superglm.distributional.families.shash import SHASHLSS
from superglm.distributional.kernels import shash as kernel
from superglm.editor.lss.laws import law_moments

mp = pytest.importorskip("mpmath")

# Location, scale, skew, tail: nearly tail 0, light, normal, heavier, very heavy, and nearly the hard edge.
LAWS = [[1.3, 0.7, 0.4, 1e-4], [1.3, 0.7, -0.8, 0.3], [0, 2, 0, 1], [5, 1, 0.6, 1.8]]
LAWS = np.array([*LAWS, [0, 1, -0.3, 4], [2, 0.5, 1 - 2e-6, 0.5]])


def _response(w, location, scale, skew, tail, m=mp):
    return location + scale * (m.sinh(tail * w) + skew * (m.cosh(tail * w) - 1)) / tail


def _score(y, location, scale, skew, tail):
    """Return the normal score at ``y`` and radical ``R`` from the quadratic in ``exp(tail * w)``."""
    a = tail * (mp.mpf(y) - location) / scale + skew
    root = mp.sqrt(a * a + 1 - mp.mpf(skew) ** 2)
    return mp.sinh(mp.log((a + root) / (1 + mp.mpf(skew))) / tail), root


def _log_density(y, location, scale, skew, tail):
    z, root = _score(y, location, scale, skew, tail)
    return mp.log(mp.npdf(z) * mp.sqrt(1 + z * z) / (root * scale))


def _log_window(low, high, *theta):
    below, above = (y if mp.isinf(y) else _score(y, *theta)[0] for y in (low, high))
    if below > 0:
        below, above = -above, -below
    return mp.log(mp.ncdf(above) - mp.ncdf(below))


def _jet(function, theta, order):
    """Packed derivatives of ``order`` by high-precision differences."""
    keys = combinations_with_replacement(range(4), order)
    counts = [tuple(key.count(j) for j in range(4)) for key in keys]
    at = tuple(map(mp.mpf, theta))
    return np.array([float(mp.diff(function, at, n) if order else function(*at)) for n in counts])


@pytest.mark.parametrize("law", LAWS, ids=lambda law: f"tail {law[3]:g}")
def test_the_log_density_and_its_derivatives_match_mpmath(law):
    """Check log-density and orders 1 to 4 against mpmath across the series-to-closed-form split.

    Mutation check: disabling the power series near ``tail * residual = 0`` fails the first law.
    """
    reach = 4.0 if law[3] < 0.5 else 30.0 if law[2] < 0.9 else 1.9
    meets = min(0.29 / law[3], 1.0)
    y = law[0] + law[1] * np.array([-reach, -0.5, 1e-3, meets, reach])
    theta = np.tile(law, (len(y), 1))
    found = kernel.density_jets(y, theta, np.ones(len(y)), order=4)
    with mp.workdps(40):
        for row, value in enumerate(y):
            for order in range(5):
                want = _jet(lambda *p: _log_density(value, *p), law, order)
                got = found.jets[order][row] + (found.carrier[row] if order == 0 else 0.0)
                np.testing.assert_allclose(got, want, rtol=0, atol=1e-11 * np.abs(want).max())


@pytest.mark.parametrize("law", LAWS[[0, 1, 3, 5]], ids=lambda law: f"tail {law[3]:g}")
def test_window_chances_and_their_derivatives_match_mpmath(law):
    """Check censored, truncated and narrow-window log probabilities and derivatives against mpmath.

    Mutation check: omitting narrow-window quadrature fails the narrowest window.
    """
    m = law[0]
    windows = [(-np.inf, m), (m + 1, np.inf), (m, m + 2), (m, m + 1e-10)]
    jets, valid = kernel.window_jets(*np.array(windows).T, np.tile(law, (4, 1)), order=3)
    assert valid.all()
    with mp.workdps(50):
        for row, ends in enumerate(windows):
            for order in range(4):
                want = _jet(lambda *p: _log_window(*ends, *p), law, order)
                room = 1e-8 * abs(want).max()
                np.testing.assert_allclose(jets[order][row], want, rtol=0, atol=room)


@pytest.mark.parametrize("law", LAWS, ids=lambda law: f"tail {law[3]:g}")
def test_moments_quantiles_and_tail_means_match_quadrature(law):
    """Mean, variance, quantiles, CDF and expected shortfall match high-precision quadrature."""
    family, theta = SHASHLSS(), law[None, :]

    def amount(z):
        return _response(mp.asinh(z), *law)

    ends = [-12, -4, -1, 0, 1, 4, 12, 40]
    mean = mp.quad(lambda z: amount(z) * mp.npdf(z), ends)
    variance = mp.quad(lambda z: (amount(z) - mean) ** 2 * mp.npdf(z), ends)
    assert family.default_prediction(theta)[0] == pytest.approx(float(mean), rel=1e-10)
    assert family.variance(theta)[0] == pytest.approx(float(variance), rel=1e-8)
    for p in (0.001, 0.4, 0.99):
        z = stats.norm.ppf(p)
        cut = family.quantile(np.array([p]), theta)[0]
        assert cut == pytest.approx(float(amount(z)), rel=1e-10)
        assert family.cdf(np.array([cut]), theta)[0] == pytest.approx(p, rel=1e-9)
        above = mp.quad(lambda x: amount(x) * mp.npdf(x), [z, z + 1, z + 4, z + 12, z + 40])
        shortfall = family.expected_shortfall(np.array([p]), theta)[0]
        assert shortfall == pytest.approx(float(above / (1 - p)), rel=1e-9)


@pytest.mark.parametrize("law", LAWS[[1, 3, 5]], ids=lambda law: f"tail {law[3]:g}")
def test_expected_information_is_the_mean_squared_score(law):
    """Expected information matches the mean squared score and stays finite at extreme tails."""
    z, mass = np.polynomial.hermite_e.hermegauss(180)
    theta = np.tile(law, (180, 1))
    score = kernel.density_jets(kernel.at_score(z, theta), theta, np.ones(180), order=1).jets[1]
    want = (score.T * mass / mass.sum() @ score)[np.triu_indices(4)]
    found = kernel.expected_information(law[None, :], np.ones(1))[0]
    np.testing.assert_allclose(found, want, rtol=0, atol=1e-3 * np.abs(want).max())
    assert np.isfinite(kernel.expected_information([[0, 1, 0.3, 300.0]], np.ones(1))).all()
    # 50-digit quadrature at tail 1e-10, where differences of size tail are divided by tail twice.
    small = kernel.expected_information([[0, 1, 0.5, 1e-10]], np.ones(1))[0]
    np.testing.assert_allclose(small[[0, -1]], [2.344320, 0.5887192], rtol=1e-5)


def test_the_mean_excess_below_every_response_is_the_mean_less_the_threshold():
    """Mean excess far below the support equals ``E[Y] - v`` instead of returning 0 on score overflow."""
    theta, v = np.array([[20, 0.08, 0.99, 0.014], [0, 1, 0, 0.01]]), np.array([0.0, -1e5])
    family = SHASHLSS()
    found = family.mean_excess(v, theta)
    np.testing.assert_allclose(found, family.default_prediction(theta) - v, rtol=1e-12)
    np.testing.assert_array_equal(family.mean_excess(np.array([1e300, 1e300]), theta), 0.0)


@pytest.mark.filterwarnings("error")
def test_a_finite_moment_is_never_infinite_or_missing():
    """Large-tail moments match Jones and Pewsey's (2009) Bessel form, and overflowed spreads read as None in the editor."""

    def cosh_mean(q):
        half = special.kv(0.5 * (q + 1), 0.25) + special.kv(0.5 * (q - 1), 0.25)
        return math.exp(0.25) / math.sqrt(8 * math.pi) * half

    theta = np.array([[0, 1, 0, 72.0], [0, 1, 0.5, 72.0], [0, 1, 0.5, 150.0], [0, 1, 0, 150.0]])
    variance = cosh_mean(144) / (2 * 72**2) * np.array([1, 1.25])
    np.testing.assert_allclose(SHASHLSS().variance(theta)[:2], variance, rtol=0.04)
    mean = [0.5 * cosh_mean(150) / 150, 0]
    np.testing.assert_allclose(SHASHLSS().default_prediction(theta)[2:], mean, rtol=0.04)
    # The variance at tail 150 is past float64: the editor cannot tell it, and does not call it infinite.
    assert [law["spread"] for law in law_moments(SHASHLSS(), theta, scale="linear")][2:] == [
        None
    ] * 2


def _draw(rng, n, *law):
    return _response(np.arcsinh(rng.normal(size=n)), *law, m=np)


def _model(floor=0.01, **terms):
    return sg.SuperLSS(SHASHLSS(scale_floor=floor), **terms)


def _errors(model):
    return np.sqrt(np.diag(np.asarray(model.result_.covariance)))


def _heights(seed=1, n=3000, skew=0.5, tail=1.6):
    """Simulate a skewed, heavy-tailed response whose median curves and spread grows with age."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.uniform(0, 1, n), "site": rng.choice(["a", "b"], n)})
    scale = 0.4 * np.exp(0.6 * X["age"].to_numpy())
    return X, 2 + np.sin(4 * X["age"].to_numpy()) + _draw(rng, n, 0, scale, skew, tail)


def test_a_fit_recovers_the_law_and_predicts_the_mean(tmp_path):
    """A REML fit recovers parameters, keeps ``location`` at the median, returns the mean from ``predict()`` and round-trips through joblib."""
    X, y = _heights(n=8000)
    model = _model(location=[sg.s("age")], scale=["age"]).fit_reml(X, y)
    fitted = model.predict_parameters(X)
    assert model.result_.converged and not model.result_.warnings
    np.testing.assert_allclose(fitted[["skew", "tail"]].iloc[0], [0.5, 1.6], rtol=0, atol=0.1)
    assert model.coef_["scale:age"] == pytest.approx(0.6, abs=0.15)
    np.testing.assert_allclose(model.predict_quantile(X, 0.5), fitted["location"], rtol=1e-12)
    # The mean is above the median of a law that leans right, and it is what predict() returns.
    assert np.all(model.predict(X) > fitted["location"])
    assert model.predict(X).mean() == pytest.approx(y.mean(), abs=0.03)
    joblib.dump(model, tmp_path / "model.joblib")
    saved = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_array_equal(saved.predict_quantile(X, 0.9), model.predict_quantile(X, 0.9))


def test_mgcv_and_gamlss_give_the_same_regression():
    """With terms in ``location`` alone, slopes, SEs, log-likelihood and mapped constants match mgcv 1.9-3 (``shash``, ``phiPen = 0``) and gamlss 5.5-5 (``SHASHo2``)."""
    slopes = [0.850467785773351, -0.428579245386372, 0.788831073085403]
    errors = [0.0358035166798985, 0.0502724487120957, 0.0509213601107388]
    gamlss = [0.850467921674596, -0.428579372569218, 0.788831498444996]
    mu, sigma, tail = 0.549373615340399, 0.01 + math.exp(-0.189312200548355), math.exp(0.187373169679592)  # fmt: skip
    rng, n = np.random.default_rng(629801), 1800
    x, g = rng.uniform(-1, 1, n), rng.integers(0, 3, n)
    w = np.arcsinh(rng.normal(size=n)) + 0.28
    y = 0.6 + 0.85 * x + np.choose(g, [0.0, -0.5, 0.8]) + 0.8 / 1.25 * np.sinh(1.25 * w)
    X = pd.DataFrame({"x": x, "B": 1.0 * (g == 1), "C": 1.0 * (g == 2)})
    model = _model(location=["x", "B", "C"]).fit(X, y)
    result, error = model.result_, _errors(model)
    np.testing.assert_allclose(result.coefficients[1:4], slopes, rtol=0, atol=1e-7)
    np.testing.assert_allclose(error[1:4], errors, rtol=1e-6)
    np.testing.assert_allclose(result.coefficients[1:4], gamlss, rtol=0, atol=1e-5)
    assert result.log_likelihood == pytest.approx(-2486.84136063827, abs=1e-6)
    lean = tail * 0.307540767441725  # their epsilon
    mapped = [mu + sigma / tail * math.sinh(lean), sigma * math.cosh(lean), math.tanh(lean), tail]
    fitted = [result.coefficients[0], *model.predict_parameters(X).iloc[0, 1:]]
    np.testing.assert_allclose(fitted, mapped, rtol=0, atol=1e-6)


def test_normal_data_give_the_gaussian_curve():
    """On normal data, ``SHASHLSS`` matches ``GaussianLS`` on ``predict()`` with ``skew = 0`` and ``tail = 1`` inside 3 SEs."""
    rng = np.random.default_rng(11)
    X = pd.DataFrame({"age": rng.uniform(0, 1, 4000)})
    y = np.sin(4 * X["age"].to_numpy()) + 0.5 * rng.normal(size=4000)
    model = _model(location=[sg.s("age")]).fit_reml(X, y)
    normal = sg.SuperLSS(sg.GaussianLS(), location=[sg.s("age")]).fit_reml(X, y)
    np.testing.assert_allclose(model.predict(X), normal.predict(X), rtol=0, atol=0.01 * 0.5)
    # Skew 0 and tail 1 are 0 on their links.
    assert np.all(np.abs(model.result_.coefficients[-2:]) < 3 * _errors(model)[-2:])


@pytest.mark.parametrize("unit", [1e-3, 1e5])
def test_the_unit_of_the_response_changes_nothing(unit):
    """Rescaling the response leaves ``fit_reml`` predictions equivariant when ``scale_floor = 0``."""
    X, y = _heights(n=1500)
    terms = {"location": [sg.s("age"), sg.re("site")]}
    one, other = (_model(0.0, **terms).fit_reml(X, u * y).predict(X) / u for u in (1, unit))
    np.testing.assert_allclose(other, one, rtol=1e-4)


def test_a_tail_curve_by_group_starts_from_the_whole_sample():
    """A varying ``tail`` curve by group reaches the optimum from the quantile start instead of stalling."""
    rng = np.random.default_rng(24)
    x, g = rng.uniform(-1, 1, 900), rng.integers(0, 3, 900)
    tail = 1.9 * np.exp(0.4 * np.sin(3 * x) * (g - 1) + 0.12 * g)
    X, y = pd.DataFrame({"x": x, "g": g.astype(str)}), _draw(rng, 900, 1.3, 0.8, -0.55, tail)
    curve, group = sg.s("x", k=6), sg.cat("g")
    terms = {"location": [], "tail": [curve, group, sg.interaction(curve, group)]}
    model = _model(**terms).fit(X, y, lambdas=0.15)
    assert model.result_.converged and model.result_.log_likelihood > -1507
    assert model.predict(X).mean() == pytest.approx(y.mean(), abs=0.2)


@pytest.mark.parametrize("wild", [1e6, -1e12])
def test_one_wild_response_leaves_the_median_where_it_was(wild):
    """One extreme outlier leaves the fitted median curve near truth instead of diverging."""
    rng = np.random.default_rng(12)
    X = pd.DataFrame({"x": rng.uniform(-1, 1, 1000)})
    y = 2 + X["x"].to_numpy() + 0.5 * rng.normal(size=1000)
    y[0] = wild
    model = _model(location=["x"]).fit(X, y)
    assert model.result_.converged
    np.testing.assert_allclose(model.predict_parameters(X)["location"], 2 + X["x"], atol=0.35)


@pytest.mark.parametrize("shape, words", [("flat", "lighter tails"), ("exponential", "hard edge")])
def test_data_past_a_limit_end_with_one_message_and_the_right_law(shape, words):
    """Uniform and exponential data converge with one boundary warning and approximate the underlying quantiles.

    Neither law lies inside ``SHASHLSS`` (quantiles on exponential data are a few percent off);
    the family's own note stands in for the generic warning on flat data.
    """
    rng = np.random.default_rng(5)
    n = 500 if shape == "flat" else 5000
    X = pd.DataFrame({"age": rng.uniform(0, 1, n)})
    centre = np.sin(4 * X["age"].to_numpy())
    law = stats.uniform(-1, 2) if shape == "flat" else stats.expon()
    y = centre + law.rvs(n, random_state=rng)
    with pytest.warns(UserWarning):
        model = _model(location=[sg.s("age")]).fit_reml(X, y)
    (note,) = model.result_.warnings
    assert words in note and f"{n} of {n} rows" in note and model.result_.converged
    # Neither law identifies skew, so its published variance is zero.
    assert _errors(model)[-2] == 0.0
    np.testing.assert_allclose(model.predict(X), centre + law.mean(), rtol=0, atol=0.1)
    for p in (0.5, 0.9):
        found = model.predict_quantile(X, p) - centre
        np.testing.assert_allclose(found, law.ppf(p), rtol=0.1, atol=0.12)


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_tail_at_its_limit_is_held_in_draws_and_intervals(method):
    """A tail at 0 gets a blank SE and stays fixed in posterior draws and mean intervals."""
    y = np.random.default_rng(600105).uniform(9, 11, 800)
    X = pd.DataFrame({"x": np.random.default_rng(1).uniform(size=800)})
    terms = {"location": [sg.s("x")] if method == "fit_reml" else []}
    with pytest.warns(UserWarning, match="tail runs to 0"):
        model = getattr(_model(**terms), method)(X, y)
    assert len(model.result_.warnings) == 1 and _errors(model)[-1] == 0.0
    draws = model.posterior_predictive(X[:1], 1000)
    assert 8 < np.min(draws) and np.max(draws) < 12
    with pytest.warns(UserWarning, match="kept at the fitted tail"):
        _, low, high = model.mean_interval(X[:1]).to_numpy()[0]
    assert 9.8 < low < high < 10.2


def test_a_skew_the_rows_determine_is_no_hard_edge():
    """A steep but well-determined skew near 1 emits no hard-edge warning."""
    y = _draw(np.random.default_rng(3), 6000, 0, 1, 0.997, 2.8)
    model = _model(location=[]).fit(pd.DataFrame({"x": y}), y)
    assert model.predict_parameters(pd.DataFrame({"x": [0]}))["skew"][0] > 0.995
    assert not model.result_.warnings


@pytest.mark.parametrize("base", ["a", "b", "d"])
def test_each_limit_is_said_of_its_own_rows(base):
    """Each active limit reports only its own rows and edge direction, regardless of factor reference level."""
    rng = np.random.default_rng(8)
    wait = rng.exponential(size=1000)
    y = np.concatenate(
        (rng.normal(size=1200), rng.uniform(-1, 1, 400), 5 + wait[:600], -wait[600:])
    )
    X = pd.DataFrame({"g": np.repeat(["a", "b", "c", "d"], [1200, 400, 600, 400])})
    names = ("location", "scale", "skew", "tail")
    with pytest.warns(UserWarning):
        model = _model(**{name: [sg.cat("g", base=base)] for name in names}).fit(X, y)
    flat, above, below = model.result_.warnings
    assert "tail runs to 0" in flat and "400 of 2600 rows" in flat
    assert "skew runs to 1 in 600 of 2600 rows" in above and "nothing below about 4.8" in above
    assert "skew runs to -1 in 400 of 2600 rows" in below and "nothing above about 0.1" in below


@pytest.mark.pins_behaviour
def test_a_light_tail_another_groups_skew_tells_from_zero_keeps_its_error():
    """Pins that a light-tailed group identified by shared skew keeps its tail standard error and emits no warning.

    If this fails, a well-identified light tail is falsely blanked and location standard errors are distorted.
    """
    rng = np.random.default_rng(1)
    X, tail = pd.DataFrame({"g": np.repeat(["a", "b"], 2000)}), np.repeat([1.0, 0.15], 2000)
    w = tail * np.arcsinh(rng.normal(size=4000))
    y = (np.sinh(w) + 0.85 * (np.cosh(w) - 1)) / tail
    model = _model(location=[], tail=[sg.cat("g")]).fit(X, y)
    assert model.result_.warnings == ()
    errors = model.predict_link(X[-1:], se_fit=True)[1].to_numpy()[0]
    np.testing.assert_allclose(errors, [0.01398, 0.01028, 0.09464, 0.12318], rtol=0.02)


def test_a_loose_skew_beside_a_light_tail_is_named_for_what_it_is():
    """A light-tailed fit whose tail is estimated but whose skew link SE exceeds 2 must blank only skew and emit the light-tail skew note.

    If this fails, users see an unbounded-skew or lost-tail warning instead of a warning about skew alone.
    """
    uniform = np.random.default_rng(7010).uniform(1e-6, 1 - 1e-6, 2000)
    law = np.tile([0.0, 1.0, 0.7, 0.16], (2000, 1))
    X = pd.DataFrame({"row": np.arange(2000)})
    model = _model(location=[]).fit(X, sg.SHASHLSS().quantile(uniform, law))
    (note,) = model.result_.warnings
    assert "tail is close to 0" in note and "skew has no usable standard error" in note
    with pytest.warns(sg.NonEstimablePredictionWarning):
        errors = model.predict_link(X[:1], se_fit=True)[1].to_numpy()[0]
    assert np.isnan(errors).tolist() == [False, False, True, False]


def test_only_equal_responses_are_called_equal():
    """Repeated-value warnings count weighted repeats per group, while close distinct values trigger only the scale_floor note."""
    rng = np.random.default_rng(6)
    y, count = np.append(rng.normal(size=400), 1.2), np.append(np.ones(400), 600)
    X = pd.DataFrame({"x": y})
    with pytest.warns(UserWarning):
        model = _model(location=[], weight_semantics="frequency").fit(X, y, sample_weight=count)
    assert "600 of 1000 responses sit on a repeated value (1.2" in model.result_.warnings[0]
    y = np.append(rng.normal(size=1600), np.full(100, 2.0))
    X = pd.DataFrame({"g": np.repeat(["a", "b"], [1600, 100])})
    terms = {name: [sg.cat("g")] for name in ("location", "scale", "skew", "tail")}
    with pytest.warns(UserWarning):
        model = _model(**terms).fit(X, y)
    assert "100 of 1700 responses sit on a repeated value (2;" in model.result_.warnings[0]
    y = np.round(
        rng.normal(0, 0.006, 1600), 3
    )  # 6% to 7% of the rows share each of the commonest values
    with pytest.warns(UserWarning, match="Refit with a smaller scale_floor"):
        model = _model(location=[]).fit(pd.DataFrame({"x": y}), y)
    assert len(model.result_.warnings) == 1


def test_repeated_values_are_named_and_the_density_stays_bounded():
    """Repeated responses trigger a row-counted warning and keep ``|skew|`` bounded short of 1."""
    y = np.where(np.arange(300) < 180, 1.25, np.random.default_rng(7).normal(size=300))
    with pytest.warns(UserWarning):
        model = _model(location=[]).fit(X := pd.DataFrame({"age": y}), y)
    assert "180 of 300 responses" in model.result_.warnings[0]
    assert model.predict_parameters(X)["skew"].abs().max() <= 1 - 1e-6


def test_censored_and_truncated_rows_estimate_the_uncut_law():
    """Right-censored and right-truncated fits converge and agree with the complete-data fit within 3 SEs."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"age": rng.uniform(-1, 1, 1500)})
    y = 0.8 * X["age"].to_numpy() + _draw(rng, 1500, 1.2, 0.7, 0.4, 1.4)
    whole = _model(location=["age"]).fit(X, y)
    cap = np.quantile(y, 0.75)
    kept, side = y < cap, np.where(y > cap, "right", "none")
    capped = _model(location=["age"]).fit(X, np.minimum(y, cap), censored=side)
    cut = _model(location=["age"]).fit(X[kept], y[kept], truncation=(None, cap))
    for model in (capped, cut):
        assert model.result_.converged
        gap = model.result_.coefficients - whole.result_.coefficients
        assert np.all(np.abs(gap) < 3 * _errors(model))


def test_groups_with_heavy_tails_start_near_their_fit():
    """Heavy-tailed random-effect groups converge in well under 60 inner steps from the quantile start."""
    rng = np.random.default_rng([1, 5])
    X = pd.DataFrame({"plot": rng.integers(0, 300, 5000)})
    y = rng.normal(0, 0.6, 300)[X["plot"]] + _draw(rng, 5000, 3, 1, 0.8, 1.8)
    result = _model(location=[sg.re("plot")]).fit_reml(X.astype(str), y).result_
    assert result.converged and result.n_inner_iter < 60


def test_frequency_weights_repeat_rows_and_discrete_fits_agree():
    """Frequency weights match replicated rows, and binned fits agree closely with exact unbinned fits."""
    X, y = _heights(n=1200)
    count = np.random.default_rng(0).integers(1, 4, 1200)
    rows, terms = np.repeat(np.arange(1200), count), {"location": [sg.s("age")], "tail": ["age"]}
    weighted = _model(**terms, weight_semantics="frequency").fit_reml(X, y, sample_weight=count)
    written = _model(**terms).fit_reml(X.iloc[rows].reset_index(drop=True), y[rows])
    np.testing.assert_allclose(weighted.predict(X), written.predict(X), rtol=0, atol=1e-3)
    binned = _model(location=[sg.s("age")], discrete=True).fit_reml(X, y)
    exact = _model(location=[sg.s("age")]).fit_reml(X, y)
    np.testing.assert_allclose(binned.predict(X), exact.predict(X), rtol=0, atol=0.02)
