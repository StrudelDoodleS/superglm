"""The split method of Splice, with independent distribution and likelihood oracles."""

from __future__ import annotations

import pickle
from copy import deepcopy
from functools import cache

import mpmath
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, special, stats

from superglm import (
    GammaLS,
    GeneralizedGammaLSS,
    GeneralizedParetoLSS,
    LogNormalLS,
    Splice,
    SuperGLM,
    SuperLSS,
)
from superglm.distributional.weights import LikelihoodWeightError


def _components(family=None, *, frequency=True):
    family = GammaLS() if family is None else family
    tail = GeneralizedParetoLSS()
    semantics = "frequency" if frequency else "prior"
    center = (
        family.location()
        if isinstance(family, LogNormalLS) and family.parametrisation == "location"
        else family.mean()
    )
    return (
        SuperLSS(family, center, family.scale(), weight_semantics=semantics),
        SuperGLM(family="binomial", features={}, weight_semantics=semantics),
        SuperLSS(tail, tail.scale(), tail.shape(), weight_semantics=semantics),
    )


def _frame(n):
    return pd.DataFrame({"x": np.linspace(-1, 1, n)}, index=10 + np.arange(n) // 2)


def _fit(X, y, u, models=None, exceedance_offset=None, **kwargs):
    body, exceedance, tail = _components() if models is None else models
    splice = Splice.from_models(
        body=body,
        tail=tail,
        exceedance=exceedance,
        threshold=u,
        exceedance_offset=exceedance_offset,
    )
    return splice.fit(X, y, **kwargs)


def _sample(n=4000):
    rng = np.random.default_rng(570)
    large = rng.random(n) < 0.25
    y = stats.gamma.ppf(rng.random(n) * stats.gamma.cdf(100, 3, scale=20), 3, scale=20)
    y[large] = 100 + stats.genpareto.rvs(0.25, scale=35, size=large.sum(), random_state=rng)
    return _frame(n), y, 100.0


@pytest.fixture(scope="module")
def fitted():
    return _fit(*_sample())


@cache
def _layer_fit(law):
    X, y, u = _sample()
    if law == "lognormal":
        return _fit(X, y, u, _components(LogNormalLS(parametrisation="location")))
    return Splice(GeneralizedGammaLSS(), threshold=u).fit(X, y)


def _population(monkeypatch, splice, body, tail, q):
    # Keep the fitted splice, and supply known, row-varying population parameters.
    monkeypatch.setattr(
        splice.body_,
        "predict_parameters",
        lambda X, **kw: pd.DataFrame(np.broadcast_to(body, (len(X), len(body)))),
    )
    monkeypatch.setattr(
        splice.tail_,
        "predict_parameters",
        lambda X, **kw: pd.DataFrame(np.broadcast_to(tail, (len(X), 2))),
    )
    monkeypatch.setattr(
        splice.exceedance_, "predict", lambda X, **kw: np.broadcast_to(q, (len(X),))
    )
    monkeypatch.setattr(
        splice.exceedance_,
        "_predict_with_complement",
        lambda X, **kw: (np.broadcast_to(q, (len(X),)), np.broadcast_to(1 - q, (len(X),))),
    )


def test_exact_splice_and_boundary(monkeypatch, fitted):
    u, q = fitted.threshold, 0.25
    body = stats.gamma(3, scale=20)
    tail = stats.genpareto(0.25, scale=35)
    _population(monkeypatch, fitted, (60, 1 / np.sqrt(3)), (35, 0.25), q)
    y = np.array([-np.inf, 0, 2, 50, np.nextafter(u, 0), u, 101, 400, np.inf])
    X = _frame(len(y))
    expected = np.where(y <= u, (1 - q) * body.cdf(y) / body.cdf(u), 1 - q * tail.sf(y - u))
    values = fitted.predict_cdf(X, y)
    np.testing.assert_allclose(values, expected, rtol=2e-12, atol=1e-15)
    assert np.all(np.diff(values) >= 0)
    assert fitted.predict_survival(X[:1], u)[0] == q
    assert fitted.predict_cdf(X[:1], u)[0] == 1 - q
    assert fitted.predict_quantile(X[:1], 1 - q)[0] == u
    interior = np.array([1e-8, 0.2, 0.55, 0.74999, 0.75, 0.75001, 0.9, 0.99, 1 - 1e-12])
    quantiles = fitted.predict_quantile(X, interior)
    np.testing.assert_allclose(fitted.predict_cdf(X, quantiles), interior, rtol=2e-12)
    np.testing.assert_allclose(
        fitted.predict(X),
        (1 - q) * integrate.quad(lambda v: v * body.pdf(v), 0, u)[0] / body.cdf(u)
        + q * (u + tail.mean()),
        rtol=2e-12,
    )


def test_splice_cdf_keeps_body_mass_just_above_threshold(monkeypatch, fitted):
    u = fitted.threshold
    eta = 37.0
    x = _frame(2)
    y = np.array([u, np.nextafter(u, np.inf)])
    offset = np.full(len(x), eta - fitted.exceedance_.result.intercept)
    monkeypatch.setattr(
        fitted.tail_,
        "predict_parameters",
        lambda frame, **kw: pd.DataFrame(
            np.broadcast_to([350.0, 0.25], (len(frame), 2)), columns=["scale", "shape"]
        ),
    )
    odds = np.exp(-eta)
    expected = (odds + stats.genpareto.cdf(y - u, 0.25, scale=350.0)) / (1.0 + odds)
    actual = fitted.predict_cdf(x, y, offsets={"exceedance": offset})

    assert actual[1] > actual[0]
    np.testing.assert_allclose(actual, expected, rtol=2 * np.spacing(eta), atol=0.0)


def test_population_layer_matches_the_570_probe(monkeypatch):
    X, y, _ = _sample()
    shape = 1 / 1.2**2
    body = stats.gamma(shape, scale=5000 / shape)
    u = body.ppf(0.9)
    # The independently projected GPD matches the likelihood under the Gamma
    # population, using dimensionless excesses to condition the optimization.
    money = 5000 / shape
    gamma = stats.gamma(shape)
    nodes, weights = special.roots_laguerre(64)
    density = weights * np.exp(gamma.logpdf(u / money + nodes) + nodes) / 0.1

    def loss(params):
        xi, log_scale = params
        return (
            -density @ stats.genpareto.logpdf(nodes, xi, scale=np.exp(log_scale))
            if xi >= 0
            else np.inf
        )

    projection = optimize.minimize(loss, [0.03, 0.0], method="Nelder-Mead", options={"xatol": 1e-9})
    assert projection.success
    xi, scale = projection.x[0], money * np.exp(projection.x[1])
    splice = _fit(X, y * (u / 100), u)
    _population(monkeypatch, splice, (5000, 1.2), (scale, xi), 0.1)
    # The population projection parameters are calculated independently in the scope probe.
    below = splice.predict_layer(X[:1], 10_000, u - 10_000)[0]
    above = splice.predict_layer(X[:1], u, 20_000 - u)[0]
    total = splice.predict_layer(X[:1], 10_000, 10_000)[0]
    np.testing.assert_allclose([below, above, total], [317.398, 442.523, 759.921], atol=0.002)
    assert total == pytest.approx(below + above, rel=2e-13)


def _partial_moment_layer(moments, a, w, u, q):
    a, w, u, q = map(mpmath.mpf, (a, w, u, q))
    b = a + w
    mass, first_moment = moments(a, b)
    capped_mass, _ = moments(b, u)
    normalizer, _ = moments(0, u)
    return float(q * w + (1 - q) * (first_moment - a * mass + w * capped_mass) / normalizer)


def test_gamma_layers_against_partial_moments(monkeypatch, fitted):
    cases = [
        (1.0001452528582397, 0.009445593735401357, 0.999, 50.0, 1e-8),
        (1.0001452528582397, 0.009445593735401357, 10.0, 50.0, 1e-8),
        (1.0, 0.009, 1.0, 1e-5, 0.0),
        (20.0, 1.2, 0.9, 1e-10, 0.0),
        (20.0, 1.2, 10.0, 75.0, 0.02),
        (0.2, 1 / np.sqrt(2), 40.0, 50.0, 0.0),
    ]
    X = _frame(1)
    u = fitted.threshold
    with mpmath.workdps(50):
        for mean, cv, a, w, q in cases:
            shape = 1 / mpmath.mpf(cv) ** 2
            scale = mpmath.mpf(mean) / shape

            def moments(lo, hi):
                return (
                    mpmath.gammainc(shape, lo / scale, hi / scale, regularized=True),
                    mean * mpmath.gammainc(shape + 1, lo / scale, hi / scale, regularized=True),
                )

            _population(monkeypatch, fitted, (mean, cv), (5, 0.2), q)
            expected = _partial_moment_layer(moments, a, w, u, q)
            assert fitted.predict_layer(X, a, w)[0] == pytest.approx(expected, rel=2e-10, abs=0)


def test_lognormal_layers_against_partial_moments(monkeypatch):
    X, y, u = _sample(800)
    fitted = _fit(X, 10 * y, 10 * u, _components(LogNormalLS(parametrisation="location")))
    cases = [
        (0.0, 0.011, 1.0, 999.0, 0.0),
        (0.0009701, 0.0113818, 0.999, 999.0, 0.1),
        (0.0, 0.011, 10.0, 500.0, 1e-8),
        (0.0, 0.011, 1.0, 1e-9, 0.0),
        (2.0, 1.5, 10.0, 150.0, 0.02),
        (0.0, 0.2, 80.0, 800.0, 0.0),
    ]
    with mpmath.workdps(50):
        for mu, sigma, a, w, q in cases:
            mu_mp, sigma_mp = map(mpmath.mpf, (mu, sigma))
            mean = mpmath.exp(mu_mp + sigma_mp**2 / 2)

            def moments(lo, hi):
                z_lo = (mpmath.log(lo) - mu_mp) / sigma_mp
                z_hi = (mpmath.log(hi) - mu_mp) / sigma_mp
                return (
                    mpmath.ncdf(-z_lo) - mpmath.ncdf(-z_hi),
                    mean * (mpmath.ncdf(sigma_mp - z_lo) - mpmath.ncdf(sigma_mp - z_hi)),
                )

            _population(monkeypatch, fitted, (mu, sigma), (5, 0.2), q)
            expected = _partial_moment_layer(moments, a, w, fitted.threshold, q)
            assert fitted.predict_layer(X[:1], a, w)[0] == pytest.approx(expected, rel=2e-10, abs=0)


@pytest.mark.parametrize("lognormal", [False, True])
def test_narrow_deep_body_layers_and_deep_left_normalization(monkeypatch, fitted, lognormal):
    X = _frame(4)
    if lognormal:
        fitted = deepcopy(_layer_fit("lognormal"))
        body = stats.lognorm(0.1, scale=1.0)
        theta = (0.0, 0.1)
    else:
        body = stats.gamma(2, scale=0.1)
        theta = (0.2, 1 / np.sqrt(2))
    q = np.array([0.0, 0.0, 0.0, 1e-200])
    _population(monkeypatch, fitted, theta, (5, 0.2), q)
    a = np.array([0.9, 25.0, 68.0, 1e72])
    limit = np.array([1e-10, 3e-7, 5e-5, 1e70])
    u = fitted.threshold
    log_u = body.logcdf(u)
    expected = []
    for left, width in zip(a[:3], limit[:3], strict=True):
        log_sf_u = body.logsf(u)

        def sf(t):
            log_sf = body.logsf(left + width * t)
            return np.exp(log_sf - log_u) * -np.expm1(log_sf_u - log_sf)

        expected.append(width * integrate.quad(sf, 0, 1, epsabs=0)[0])
    layers = fitted.predict_layer(X, a, limit)
    np.testing.assert_allclose(layers[:3], expected, rtol=2e-10, atol=0)
    # The tail survival underflows on its own, as does the weighted probability.
    # A much larger width makes the layer itself representable in a second probe.
    _population(monkeypatch, fitted, theta, (5, 0.2), np.array([0.0, 0.0, 0.0, 1e-20]))
    log_tail_sf = stats.genpareto.logsf(a[-1] - u, 0.2, scale=5)
    assert layers[-1] == 0.0
    average = integrate.quad(
        lambda t: np.exp(
            stats.genpareto.logsf(a[-1] + t * limit[-1] - u, 0.2, scale=5) - log_tail_sf
        ),
        0,
        1,
    )[0]
    expected_tail = np.exp(np.log(1e-20) + np.log(limit[-1]) + log_tail_sf) * average
    assert fitted.predict_layer(X, a, limit)[-1] == pytest.approx(expected_tail, rel=2e-12, abs=0)

    if lognormal:
        u = fitted.threshold
        mu = np.log(u) + 42
        _population(monkeypatch, fitted, (mu, 1), (5, 0.2), 0.1)
        reference = stats.norm.logcdf(-42)
        y_at = u * np.exp(-0.02)
        expected_cdf = 0.9 * np.exp(stats.norm.logcdf(np.log(y_at) - mu) - reference)
        p = fitted.predict_cdf(X[:1], y_at)[0]
        assert p == pytest.approx(expected_cdf, rel=2e-12)
        assert fitted.predict_quantile(X[:1], p)[0] == pytest.approx(y_at, rel=2e-12)
        a0, w = u - 0.02, 0.03
        expected_layer = (
            integrate.quad(
                lambda t: -0.9 * np.expm1(stats.norm.logcdf(np.log(t) - mu) - reference) + 0.1,
                a0,
                u,
            )[0]
            + integrate.quad(lambda t: 0.1 * stats.genpareto.sf(t - u, 0.2, scale=5), u, a0 + w)[0]
        )
        assert fitted.predict_layer(X[:1], a0, w)[0] == pytest.approx(expected_layer, rel=2e-10)
    else:
        # The unconditioned Gamma CDF underflows here, although the truncated
        # CDF and its inverse are both ordinary float64 numbers.
        _population(monkeypatch, fitted, (1000, 1 / np.sqrt(1000)), (5, 0.2), 0.1)
        with mpmath.workdps(40):
            expected_cdf = 0.9 * float(mpmath.gammainc(1000, 0, 99) / mpmath.gammainc(1000, 0, u))
        p = fitted.predict_cdf(X[:1], 99)[0]
        assert p == pytest.approx(expected_cdf, rel=2e-11)
        assert fitted.predict_quantile(X[:1], p)[0] == pytest.approx(99, rel=2e-12)


@pytest.mark.parametrize("relative", [1e-9, 1e-6, 1e-3])
@pytest.mark.parametrize("law", ["gamma", "lognormal", "generalized gamma"])
def test_a_narrow_layer_ending_at_the_threshold_is_the_body_ramp_alone(
    monkeypatch, fitted, law, relative
):
    """The narrow-layer quadrature the body families own for the splice.

    With ``q = 0``, a layer ``(a, u]`` is ``E[(Y - a); a < Y <= u] / F(u)``, the body's
    ramp and nothing above it. Its partial moment less ``a`` times its probability cancels
    to 1e-4 to 1e-9 on layers this narrow, so only the quadrature fallback meets this
    reference, which integrates ``(y - a) f(y)`` with no difference of CDFs.
    """
    if law == "gamma":
        body, theta = stats.gamma(3, scale=20), (60.0, 1 / np.sqrt(3))
    elif law == "lognormal":
        fitted = deepcopy(_layer_fit(law))
        body, theta = stats.lognorm(0.3, scale=60.0), (np.log(60.0), 0.3)
    else:
        fitted = deepcopy(_layer_fit(law))
        # Prentice (mu, sigma, Q) = (log 60, 0.3, 0.5) is SciPy's gengamma(1/Q^2, Q/sigma,
        # scale=exp(mu + (sigma/Q) log Q^2)); the splice's body takes it in its mean form.
        mu, sigma, q = np.log(60.0), 0.3, 0.5
        location = GeneralizedGammaLSS(parametrisation="location")
        mean = location.default_prediction(np.array([[mu, sigma, q]]))[0]
        body = stats.gengamma(1 / q**2, q / sigma, scale=np.exp(mu + sigma / q * np.log(q * q)))
        theta = (mean, sigma, q)
    _population(monkeypatch, fitted, theta, (5, 0.2), 0.0)
    u = fitted.threshold
    a = u * (1 - relative)
    w = u - a  # exact (Sterbenz), so the layer ends at u
    ramp = integrate.quad(lambda t: t * body.pdf(a + w * t), 0, 1, epsabs=0, epsrel=1e-13)[0]
    expected = w * w * ramp / body.cdf(u)
    assert fitted.predict_layer(_frame(1), a, w)[0] == pytest.approx(expected, rel=2e-10, abs=0)


def test_gamma_quantile_with_overflowing_scale(fitted):
    X = _frame(1)
    link = fitted.body_.predict_link(X)
    body_offsets = {
        "mean": np.log(1e308) - link["mean"].to_numpy(),
        "scale": np.log(2.0) - link["scale"].to_numpy(),
    }
    q = fitted.exceedance_.predict(X)
    offsets = {f"body.{name}": value for name, value in body_offsets.items()}
    quantile = fitted.predict_quantile(X, (1 - q) / 2, offsets=offsets)
    # Through the threshold, exp(-y / scale) differs from 1 by less than
    # 3e-307. The conditional CDF is (y / u)**(1/4) to float64 accuracy.
    np.testing.assert_allclose(quantile, fitted.threshold / 16, rtol=2e-12, atol=0)


def test_extreme_exceedance_probabilities(monkeypatch, fitted):
    X = _frame(4)
    q = np.array([0.0, 1e-200, 1 - 2**-52, 1.0])
    u = fitted.threshold
    _population(monkeypatch, fitted, (60, 1 / np.sqrt(3)), (35, 0.25), q)
    np.testing.assert_array_equal(fitted.predict_cdf(X, u), 1 - q)
    np.testing.assert_array_equal(fitted.predict_survival(X, u), q)
    np.testing.assert_allclose(
        fitted.predict_survival(X, 500),
        q * stats.genpareto.sf(500 - u, 0.25, scale=35),
        rtol=2e-13,
        atol=0,
    )
    p = np.array([0.99, 0.99, (1 - q[2]) / 2, 1 - 2**-52])
    y = fitted.predict_quantile(X, p)
    assert np.all(y[:3] < u) and y[3] > u
    np.testing.assert_allclose(fitted.predict_cdf(X, y), p, rtol=2e-12, atol=0)


def test_the_body_keeps_its_mass_where_the_exceedance_probability_rounds_to_one(fitted):
    """An exceedance logit of +100 leaves the body a mass of ``e^-100``.

    The exceedance probability rounds to 1 there, and the body's mass was its
    difference from 1: the CDF at the threshold read 0, and the ``1e-45``
    quantile, which lies below the threshold, was placed in the tail.
    """
    X, u = _frame(2), fitted.threshold
    offset = 100.0 - fitted.exceedance_._predict_eta_raw_exact(X)
    assert np.all(fitted.exceedance_.predict(X, offset=offset) == 1.0)  # the control
    cdf = fitted.predict_cdf(X, u, offsets={"exceedance": offset})
    np.testing.assert_allclose(cdf, np.exp(-100.0), rtol=1e-12)
    assert np.all(fitted.predict_quantile(X, 1e-45, offsets={"exceedance": offset}) < u)


def test_prediction_rejects_unknown_offset_keys():
    X, y, u = _sample(800)
    splice = _fit(X, y, u)
    row = X.iloc[:1]
    for predict, args in (
        (splice.predict_layer, (u, 100)),
        (splice.predict, ()),
        (splice.predict_cdf, (u,)),
        (splice.predict_survival, (u,)),
        (splice.predict_quantile, (0.5,)),
    ):
        with pytest.raises(
            ValueError,
            match="exceedance_offsets. Accepted keys are body.mean, body.scale, tail.scale, "
            "tail.shape, exceedance.",
        ):
            predict(row, *args, offsets={"exceedance_offsets": np.array([4.0])})


def test_censoring_ties_weights_and_manual_fit_parity():
    X, y, u = _sample()
    y[:2] = u
    right = y > u + 60
    right[1] = True  # strictly above its known censoring limit, exactly u
    y = np.minimum(y, u + 60)
    count = np.resize(np.array([1, 2, 1, 3, 0]), len(X))
    mask = (y > u) | right
    body, binary, tail = _components(frequency=True)
    body.fit(X.iloc[~mask], y[~mask], count[~mask], truncation=(None, u))
    active = count > 0
    binary.fit(X.iloc[active], mask[active].astype(float), count[active])
    tail.fit(X.iloc[mask], y[mask] - u, count[mask], censored=right[mask])
    splice = _fit(
        X,
        pd.Series(y, index=X.index),
        u,
        censored=pd.Series(right, index=X.index),
        sample_weight=pd.Series(count, index=X.index),
    )
    X_test = X.iloc[::61]
    for model, manual in ((splice.body_, body), (splice.tail_, tail)):
        np.testing.assert_array_equal(
            model.predict_parameters(X_test), manual.predict_parameters(X_test)
        )
        assert (
            model.training_telemetry().inner_iterations
            == manual.training_telemetry().inner_iterations
        )
        assert (
            model.training_telemetry().execution_backend_identifier
            == manual.training_telemetry().execution_backend_identifier
        )
        work, reference = model.diagnose().profile, manual.diagnose().profile
        assert work is not None and reference is not None
        assert work.coefficient_fits == reference.coefficient_fits
    np.testing.assert_array_equal(splice.exceedance_.predict(X_test), binary.predict(X_test))
    assert splice.exceedance_.result.n_iter == binary.result.n_iter
    assert splice.exceedance_.result.direct_backend == binary.result.direct_backend
    for new in (pickle.loads(pickle.dumps(splice)),):
        assert new.threshold == u
        for fn, args in (
            ("predict_cdf", (105,)),
            ("predict_survival", (1000,)),
            ("predict_quantile", (0.95,)),
            ("predict", ()),
            ("predict_layer", (90, 16)),
        ):
            np.testing.assert_array_equal(
                getattr(new, fn)(X_test, *args), getattr(splice, fn)(X_test, *args)
            )


def test_a_piece_refitted_outside_the_splice_is_refused():
    X, y, u = _sample()
    large = y > u
    verified = _fit(X, y, u)
    verified.tail_.fit(X.iloc[large], y[large] - u)
    with pytest.raises(ValueError, match="tail was refitted.*refit the splice"):
        verified.predict(X.iloc[:1])


@pytest.mark.parametrize("name", ["y", "sample_weight", "censored"])
def test_series_row_alignment_is_checked_before_fit(name):
    X, y, u = _sample(100)
    args = dict(y=y, sample_weight=np.ones(len(y)), censored=np.zeros(len(y), dtype=bool))
    args[name] = pd.Series(args[name], index=X.index[::-1])
    with pytest.raises(ValueError, match=f"{name} index"):
        _fit(X, u=u, **args)


def test_ambiguous_censoring_and_fractional_counts_are_refused():
    X, y, u = _sample(100)
    with pytest.raises(ValueError, match="membership is unknown.*method='layer'"):
        _fit(X, y, u, censored=y < u)
    with pytest.raises(LikelihoodWeightError, match="integers"):
        _fit(X, y, u, sample_weight=np.full(len(y), 1.5))


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("component", ["body", "tail"])
def test_split_slices_declared_offsets(component):
    """Pins split-method declared offset slicing under explicit frequency piece semantics."""
    X, y, u = _sample(800)
    X["fixed"] = 0.15 * np.sin(y)
    X["array"] = 0.10 * np.cos(y)
    X["indexed"] = 0.07 * np.sin(y / 3)

    def models(sources):
        body, binary, tail = _components()
        if component == "body":
            family = body.family
            body = SuperLSS(
                family,
                family.mean(offset=sources),
                family.scale(),
                weight_semantics=body.weight_semantics,
            )
        else:
            family = tail.family
            tail = SuperLSS(
                family,
                family.scale(offset=sources),
                family.shape(),
                weight_semantics=tail.weight_semantics,
            )
        return body, binary, tail

    array = X["array"].to_numpy()
    indexed = X["indexed"]
    splice = _fit(X, y, u, models(("fixed", array, indexed)))
    column_splice = _fit(X, y, u, models(("fixed", "array", "indexed")))
    key = "mean" if component == "body" else "scale"
    offsets = {f"{component}.{key}": array + indexed}
    np.testing.assert_allclose(
        splice.predict_layer(X, 95, 15, offsets=offsets),
        column_splice.predict_layer(X, 95, 15),
        rtol=2e-13,
        atol=0,
    )
    _fit(X, y, u, (splice.body_, splice.exceedance_, splice.tail_))

    wrong_index = pd.Series(array, index=X.index[::-1])
    with pytest.raises(ValueError, match="index must match X on the original rows"):
        _fit(X, y, u, models(wrong_index))
    component_rows = y <= u if component == "body" else y > u
    with pytest.raises(ValueError, match=f"length {len(X)}"):
        _fit(X, y, u, models(array[component_rows]))


@pytest.mark.parametrize("sentinel", ["zero loss", "nonfinite loss", "ambiguous", "missing flag"])
def test_zero_frequency_rows_are_deleted_before_value_checks(sentinel):
    X, y, u = _sample(800)
    counts = np.resize([1, 2, 1, 3], len(X))
    counts[5] = 0
    keep = counts > 0
    offset = np.linspace(-0.2, 0.2, len(X))
    right = np.zeros(len(X), dtype=bool)
    expected = _fit(
        X.iloc[keep],
        y[keep],
        u,
        _components(frequency=True),
        sample_weight=counts[keep],
        exceedance_offset=offset[keep],
    )
    if sentinel == "zero loss":
        y[5] = 0.0
    elif sentinel == "nonfinite loss":
        y[5] = np.nan
    elif sentinel == "ambiguous":
        y[5], right[5] = u / 2, True
    else:
        right = right.astype(object)
        right[5] = pd.NA
    offset[5] = np.nan
    actual = _fit(
        X,
        pd.Series(y, index=X.index),
        u,
        _components(frequency=True),
        sample_weight=pd.Series(counts, index=X.index),
        censored=pd.Series(right, index=X.index),
        exceedance_offset=pd.Series(offset, index=X.index),
    )
    score = X.iloc[keep]
    np.testing.assert_array_equal(
        actual.predict_layer(score, 95, 15, offsets={"exceedance": offset[keep]}),
        expected.predict_layer(score, 95, 15, offsets={"exceedance": offset[keep]}),
    )


def test_seed_544_against_independent_fits():
    a, scale = 1 / 1.2**2, 5000 * 1.2**2
    truth = stats.gamma(a, scale=scale)
    u = truth.ppf(0.9)
    y = np.random.default_rng(544).gamma(a, scale, 200_000)
    X = _frame(len(y))
    large = y > u
    q = large.mean()
    scaled_body = y[~large] / scale
    # Gamma log-density is affine in y and log(y), so mean and geometric mean are sufficient.
    average, geometric = scaled_body.mean(), np.exp(np.log(scaled_body).mean())

    def nll(log_parameters):
        shape, unit_scale = np.exp(log_parameters)
        law = stats.gamma(shape, scale=unit_scale)
        return law.logcdf(u / scale) - law.logpdf(geometric) + (average - geometric) / unit_scale

    result = optimize.minimize(nll, [np.log(a), 0], method="Nelder-Mead", options={"xatol": 1e-9})
    assert result.success
    a_hat, scale_hat = np.exp(result.x)
    body = stats.gamma(a_hat, scale=scale_hat * scale)
    xi, _, beta = stats.genpareto.fit((y[large] - u) / scale, floc=0)
    tail = stats.genpareto(xi, scale=beta * scale)
    mean = (1 - q) * integrate.quad(lambda v: v * body.pdf(v), 0, u)[0] / body.cdf(u)
    mean += q * (u + tail.mean())
    p = np.array([0.5, 0.9, 0.99])
    quantiles = np.where(p <= 1 - q, body.ppf(p * body.cdf(u) / (1 - q)), u + tail.isf((1 - p) / q))
    splice = _fit(X, y, u)
    np.testing.assert_allclose(splice.predict_quantile(X.iloc[:3], p), quantiles, rtol=5e-5)
    assert splice.predict(X.iloc[:1])[0] == pytest.approx(mean, rel=5e-5)
    assert splice.predict_cdf(X.iloc[:1], u)[0] == pytest.approx(1 - q, abs=1e-8)
