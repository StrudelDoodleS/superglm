"""The offset check: bands by offset, exact intervals, and the free slope (rows O1, O5, O6, O9).

Each number is checked against an independent reference: a pandas groupby on
the same ``score_bins`` codes, SciPy's chi-square quantiles for Garwood's
limits, statsmodels' ``GLM(..., offset=log mu_hat, var_weights=w)`` with
``cov_type="HC0"`` for the GLM slope, and SciPy ``minimize`` of the gamma
log-density for a SuperLSS parameter's slope.
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, special, stats

import superglm as sg
from superglm import offset_diagnostics
from superglm._utils import score_bins
from superglm.export.rating_tables import OffsetRelationError
from superglm.model.base import NoPredictedMeanError

U = np.finfo(np.float64).eps / 2


def _poisson_book(seed: int = 3, n: int = 20_000):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"area": rng.choice(["a", "b", "c"], n)})
    exposure = np.round(rng.uniform(0.02, 1.0, n), 2)
    exposure[rng.random(n) < 0.25] = 1.0
    weights = rng.uniform(0.5, 2.0, n)
    y = rng.poisson(0.2 * exposure**0.7 * np.where(X["area"] == "b", 1.3, 1.0)).astype(float)
    return X.assign(Exposure=exposure), y, np.log(exposure), weights


@pytest.fixture(scope="module")
def poisson_fit():
    X, y, o, w = _poisson_book()
    glm = sg.SuperGLM(
        family="poisson", selection_penalty=0, features={"area": sg.Categorical()}
    ).fit(X, y, sample_weight=w, offset=o)
    return glm, X, y, o, w


# --------------------------------------------------------------------------- #
# O1: bands, exact intervals, the free slope against statsmodels
# --------------------------------------------------------------------------- #


def test_bands_sum_by_score_bins_with_garwood_limits_held_for_the_whole_graph(poisson_fit):
    glm, X, y, o, w = poisson_fit
    check = sg.offset_check(glm, X, y, sample_weight=w, offset=o)
    mu = glm.predict(X, offset=o)

    codes = score_bins(o, w, 10)
    grouped = pd.DataFrame({"code": codes, "a": w * y, "e": w * mu, "o": o}).groupby("code")
    sums = grouped[["a", "e"]].sum()
    assert check.n_bands == len(sums)
    tol = len(y) * U
    np.testing.assert_allclose(check.bands["actual"], sums["a"], rtol=tol, atol=0)
    np.testing.assert_allclose(check.bands["expected"], sums["e"], rtol=tol, atol=0)
    np.testing.assert_array_equal(check.bands["o_lo"], grouped["o"].min())
    np.testing.assert_array_equal(check.bands["o_hi"], grouped["o"].max())

    level = 0.05 / check.n_bands
    assert check.band_level == level
    assert check.interval == "garwood"
    a, e = sums["a"].to_numpy(), sums["e"].to_numpy()
    lower = np.where(a > 0, stats.chi2.ppf(level / 2, 2 * a) / 2, 0.0) / e
    upper = stats.chi2.ppf(1 - level / 2, 2 * a + 2) / 2 / e
    np.testing.assert_allclose(check.bands["lower"], lower, rtol=tol, atol=0)
    np.testing.assert_allclose(check.bands["upper"], upper, rtol=tol, atol=0)
    np.testing.assert_array_equal(check.bands["outside"], (lower > 1) | (upper < 1))


def test_free_slope_and_hc0_error_equal_statsmodels_recalibration(poisson_fit):
    sm = pytest.importorskip("statsmodels.api")
    glm, X, y, o, w = poisson_fit
    check = glm.offset_check(X, y, sample_weight=w, offset=o)
    mu = glm.predict(X, offset=o)
    reference = sm.GLM(
        y,
        np.column_stack([np.ones_like(o), o]),
        family=sm.families.Poisson(),
        offset=np.log(mu),
        var_weights=w,
    ).fit(cov_type="HC0", tol=1e-14)
    assert check.slope == pytest.approx(1 + reference.params[1], rel=1e-8, abs=0)
    assert check.slope_se == pytest.approx(reference.bse[1], rel=1e-8, abs=0)
    assert check.level_shift == pytest.approx(reference.params[0], rel=1e-8, abs=0)
    assert check.z == pytest.approx(reference.params[1] / reference.bse[1], rel=1e-8, abs=0)
    # The simulated slope is 0.7: the check reads it, and its interval excludes 1.
    assert check.slope + 1.96 * check.slope_se < 1


def _curved_book(family: str, n: int):
    """A book whose log mean bends in the offset, so a straight recalibration is misspecified."""
    rng = np.random.default_rng(42)
    x, o = rng.normal(size=n), rng.uniform(-2, 1, n)
    g, w = rng.gamma(2, 0.5, n), rng.uniform(0.5, 2, n)
    if family == "gamma":
        y = np.exp(2 + 0.7 * o + 0.3 * o**2) * g
    else:
        y = (rng.random(n) < 1 / (1 + np.exp(0.5 - 0.4 * o - 0.3 * o**2 - 0.3 * x))).astype(float)
    return pd.DataFrame({"x": x}), y, o, w


@pytest.mark.parametrize(
    "family, link, semantics, n",
    [
        ("gamma", "log", "prior", 400),
        ("gamma", "log", "frequency", 400),
        ("binomial", "probit", "frequency", 3_000),
        ("binomial", "cloglog", "frequency", 3_000),
    ],
)
def test_a_non_canonical_link_reads_hc0_from_the_observed_information(family, link, semantics, n):
    """The bread is the Jacobian of the score solved: statsmodels' HC0 at the same slope."""
    sm = pytest.importorskip("statsmodels.api")
    X, y, o, w = _curved_book(family, n)
    weights = w if semantics == "prior" else np.ceil(2 * w)
    glm = sg.SuperGLM(
        family=family,
        link=link,
        selection_penalty=0,
        features={"x": sg.Numeric()},
        weight_semantics=semantics,
    ).fit(X, y, sample_weight=weights, offset=o)
    check = glm.offset_check(X, y, sample_weight=weights, offset=o)
    links = {"log": sm.families.links.Log(), "probit": sm.families.links.Probit()}
    links["cloglog"] = sm.families.links.CLogLog()
    families = {"gamma": sm.families.Gamma, "binomial": sm.families.Binomial}
    reference = sm.GLM(
        y,
        np.column_stack([np.ones_like(o), o]),
        family=families[family](links[link]),
        offset=links[link](glm.predict(X, offset=o)),
        **{"var_weights" if semantics == "prior" else "freq_weights": weights},
    ).fit(cov_type="HC0", tol=1e-14)
    assert check.slope == pytest.approx(1 + reference.params[1], rel=1e-8, abs=0)
    assert check.slope_se == pytest.approx(reference.bse[1], rel=1e-8, abs=0)


def test_the_hc0_bread_is_the_central_difference_jacobian_of_the_score():
    """Gamma, log link, prior weights: the row score is ``w (y / mu - 1) [1, o]``."""
    X, y, o, w = _curved_book("gamma", 400)
    glm = sg.SuperGLM(
        family="gamma", link="log", selection_penalty=0, features={"x": sg.Numeric()}
    ).fit(X, y, sample_weight=w, offset=o)
    check = glm.offset_check(X, y, sample_weight=w, offset=o)
    eta = np.log(glm.predict(X, offset=o))
    columns = np.column_stack([np.ones_like(o), o])

    def score_rows(params):
        return (w * (y / np.exp(eta + columns @ params) - 1))[:, None] * columns

    at = np.array([check.level_shift, check.slope - 1])
    step = 1e-6
    jacobian = np.column_stack(
        [
            (score_rows(at + step * e).sum(axis=0) - score_rows(at - step * e).sum(axis=0))
            / (2 * step)
            for e in np.eye(2)
        ]
    )
    bread = np.linalg.inv(-jacobian)
    rows = score_rows(at)
    covariance = bread @ (rows.T @ rows) @ bread.T
    assert check.slope_se == pytest.approx(np.sqrt(covariance[1, 1]), rel=1e-6, abs=0)


def test_a_link_without_observed_curvature_reads_the_expected_information_and_says_so(
    monkeypatch,
):
    """Gamma, log link: the expected information is ``sum w z z'``, the bread it falls back to."""
    from superglm.inference import sandwich

    X, y, o, w = _curved_book("gamma", 400)
    glm = sg.SuperGLM(
        family="gamma", link="log", selection_penalty=0, features={"x": sg.Numeric()}
    ).fit(X, y, sample_weight=w, offset=o)
    monkeypatch.setattr(sandwich, "_observed_score_and_curvature", lambda *args: None)
    check = glm.offset_check(X, y, sample_weight=w, offset=o)
    assert offset_diagnostics.FISHER_BREAD_NOTE in check.notes
    columns = np.column_stack([np.ones_like(o), o])
    mu = np.exp(np.log(glm.predict(X, offset=o)) + columns @ [check.level_shift, check.slope - 1])
    rows = (w * (y / mu - 1))[:, None] * columns
    bread = np.linalg.inv((columns * w[:, None]).T @ columns)
    covariance = bread @ (rows.T @ rows) @ bread
    assert check.slope_se == pytest.approx(np.sqrt(covariance[1, 1]), rel=1e-8, abs=0)


def test_expectations_keep_the_refusal_predict_gives_rows_without_a_mean():
    """An inverse link has no mean at a predictor at or below zero, as predict and metrics say."""
    o = np.linspace(0.1, 0.2, 100)
    y = (1 + 0.05 * np.sin(np.arange(100))) / (2 + o)
    X = pd.DataFrame({"z": np.zeros(100)})
    glm = sg.SuperGLM(family="gamma", link="inverse", selection_penalty=0, features={})
    glm.fit(X, y, offset=o)
    with pytest.raises(NoPredictedMeanError) as refusal:
        glm.offset_check(X, y, offset=o - 5)
    assert str(refusal.value).startswith(
        "100 of 100 rows have no predicted mean under the InverseLink"
    )
    assert "so offset_check cannot be computed on them" in str(refusal.value)
    # A row of weight zero adds nothing and may have no mean; the rest read predict's means.
    shifted, weights = o.copy(), np.ones(100)
    shifted[:10], weights[:10] = o[:10] - 5, 0.0
    check = glm.offset_check(X, y, sample_weight=weights, offset=shifted)
    expected = glm.predict(X.iloc[10:], offset=shifted[10:]).sum()
    assert check.bands["expected"].sum() == pytest.approx(expected, rel=100 * U, abs=0)


def _inverse_gamma_book():
    o = np.linspace(0.1, 0.2, 100)
    y = (1 + 0.05 * np.sin(np.arange(100))) / (2 + o)
    X = pd.DataFrame({"z": np.zeros(100)})
    glm = sg.SuperGLM(family="gamma", link="inverse", selection_penalty=0, features={})
    return glm.fit(X, y, offset=o), X, y, o


def test_an_inverse_link_recalibration_halves_trials_with_no_mean():
    """Scaling y by 100 divides the inverse link's predictor, and so the slope, by 100.

    The gamma deviance is unchanged when y and mu scale together, so the optimum
    for ``100 y`` is the predictor ``(b + o + a + gamma o) / 100``: slope and its
    error over 100, and level ``(b + a) / 100 - b`` for the intercept ``b``. The
    full first step leaves the domain (a negative predictor), which is halved.
    """
    glm, X, y, o = _inverse_gamma_book()
    check = glm.offset_check(X, y, offset=o)
    scaled = glm.offset_check(X, 100 * y, offset=o)
    b = float(glm.result.intercept)
    assert scaled.notes == ()
    assert scaled.slope == pytest.approx(check.slope / 100, rel=1e6 * U, abs=0)
    assert scaled.slope_se == pytest.approx(check.slope_se / 100, rel=1e6 * U, abs=0)
    level = (b + check.level_shift) / 100 - b
    assert scaled.level_shift == pytest.approx(level, rel=1e6 * U, abs=0)


def test_a_recalibration_that_cannot_reach_a_mean_reads_no_slope(monkeypatch):
    """With no halving the full first step has no mean, so the line search fails."""
    glm, X, y, o = _inverse_gamma_book()
    monkeypatch.setattr(offset_diagnostics, "_MAX_HALVINGS", 0)
    check = glm.offset_check(X, 100 * y, offset=o)
    assert np.all(np.isnan([check.slope, check.slope_se, check.z, check.level_shift]))
    assert check.notes == (offset_diagnostics.LINE_SEARCH_NOTE,)


def test_a_gamma_log_check_reads_one_slope_at_a_hundred_times_the_response():
    """The reviewer's book: ``100 y`` raises the level by ``log 100`` and leaves the slope.

    The gamma deviance is unchanged when y and mu scale together, so under the log link
    the recalibration of ``100 y`` is that of ``y`` with its level ``log 100`` higher.
    """
    o = np.linspace(-0.5, 0.5, 200)
    y = np.exp(2 + o) * (1 + 0.05 * np.random.default_rng(2).normal(size=200))
    X = pd.DataFrame({"x": np.zeros(200)})
    glm = sg.SuperGLM(family="gamma", features={}).fit(X, y, offset=o)
    check = glm.offset_check(X, y, offset=o)
    scaled = glm.offset_check(X, 100 * y, offset=o)
    assert scaled.notes == ()
    assert round(check.slope, 6) == 0.995122
    assert scaled.slope == pytest.approx(check.slope, rel=1e4 * U, abs=0)
    assert scaled.slope_se == pytest.approx(check.slope_se, rel=1e4 * U, abs=0)
    assert scaled.level_shift - check.level_shift == pytest.approx(np.log(100), rel=1e4 * U, abs=0)


def _walk_draws(rng, eta, o, x):
    """Each GLM family's responses on ``eta``, whose slope on the offset is 0.8."""
    mu, p = np.exp(eta), special.expit(eta)
    return {
        "poisson": lambda: rng.poisson(mu).astype(float),
        "gamma": lambda: rng.gamma(2.0, mu / 2.0),
        "gamma_inverse": lambda: rng.gamma(2.0, 0.5 / (2.0 + 0.5 * o + 0.3 * x)),
        "gaussian": lambda: 2.0 + eta + 0.3 * rng.normal(size=len(o)),
        "gaussian_log": lambda: mu + 0.1 * rng.normal(size=len(o)),
        "tweedie": lambda: np.where(rng.random(len(o)) < 0.3, 0.0, rng.gamma(2.0, mu)),
        "nb": lambda: rng.negative_binomial(2.0, 2.0 / (2.0 + mu)).astype(float),
        "binomial": lambda: rng.binomial(1, p).astype(float),
    }


def _walk_book(family, link, draw):
    rng = np.random.default_rng(11)
    o, x = rng.uniform(-1, 1, 400), rng.normal(size=400)
    y = _walk_draws(rng, 0.3 + 0.8 * o + 0.2 * x, o, x)[draw]()
    X = pd.DataFrame({"x": x})
    glm = sg.SuperGLM(family=family, link=link, selection_penalty=0, features={"x": sg.Numeric()})
    return glm.fit(X, y, offset=o), X, y, o


def _walk_glm(family, link, draw):
    glm, X, y, o = _walk_book(family, link, draw)
    return lambda response, shift: glm.offset_check(X, response, offset=o + shift), y


def _walk_lss_fit(name):
    rng = np.random.default_rng(11)
    o, x = rng.uniform(-1, 1, 400), rng.normal(size=400)
    X = pd.DataFrame({"o": o, "s": 0.5 * x})
    gamma, gaussian, lognormal = sg.GammaLS(), sg.GaussianLS(), sg.LogNormalLS()
    if name.startswith("gamma"):
        shape = 1 / (0.6 * np.exp(0.4 * x)) ** 2
        y = rng.gamma(shape, 50 * np.exp(0.8 * o) / shape)
        model = sg.SuperLSS(gamma, gamma.mean(offset="o"), gamma.scale(offset="s"))
    elif name == "lognormal_mean":
        y = rng.lognormal(np.log(30 * np.exp(0.8 * o)) - 0.18, 0.6)
        model = sg.SuperLSS(lognormal, lognormal.mean(offset="o"), lognormal.scale())
    else:
        link = "log" if name == "gaussian_log_location" else "identity"
        y = (np.exp(2 + 0.8 * o) if link == "log" else 5 + 0.8 * o) * (
            1 + 0.05 * rng.normal(size=400)
        )
        model = sg.SuperLSS(gaussian, gaussian.location(offset="o", link=link), gaussian.scale())
    return model.fit(X, y), X, y


def _walk_lss(name):
    model, X, y = _walk_lss_fit(name)
    keyword = {"gamma_mean": {"parameter": "Mean"}, "gamma_cv": {"parameter": "CV"}}.get(name, {})
    column = "s" if name == "gamma_cv" else "o"

    def check(response, shift):
        return model.offset_check(X.assign(**{column: X[column] + shift}), response, **keyword)

    return check, y


_WALK = {
    # name: (the check and its response, the departure, its size)
    "poisson_log": (lambda: _walk_glm("poisson", "log", "poisson"), "scale", 2.0**10),
    "gamma_log_up": (lambda: _walk_glm("gamma", "log", "gamma"), "scale", 2.0**100),
    "gamma_log_down": (lambda: _walk_glm("gamma", "log", "gamma"), "scale", 2.0**-40),
    "gamma_inverse": (lambda: _walk_glm("gamma", "inverse", "gamma_inverse"), "offset", 30.0),
    "gaussian_identity": (lambda: _walk_glm("gaussian", "identity", "gaussian"), "shift", 2.0**10),
    "gaussian_log": (lambda: _walk_glm("gaussian", "log", "gaussian_log"), "scale", 2.0**20),
    "tweedie_log": (lambda: _walk_glm(sg.Tweedie(1.5), "log", "tweedie"), "scale", 2.0**20),
    "nb_log": (lambda: _walk_glm(sg.NegativeBinomial(2.0), "log", "nb"), "offset", -20.0),
    "binomial_logit": (lambda: _walk_glm("binomial", "logit", "binomial"), "offset", 12.0),
    "binomial_probit": (lambda: _walk_glm("binomial", "probit", "binomial"), "offset", -3.5),
    "binomial_cloglog": (lambda: _walk_glm("binomial", "cloglog", "binomial"), "offset", -8.0),
    "lss_gamma_mean": (lambda: _walk_lss("gamma_mean"), "scale", 2.0**200),
    "lss_gamma_cv": (lambda: _walk_lss("gamma_cv"), "offset", 8.0),
    "lss_gaussian_log_location": (lambda: _walk_lss("gaussian_log_location"), "scale", 2.0**20),
    "lss_gaussian_location": (lambda: _walk_lss("gaussian_location"), "shift", 2.0**10),
    "lss_lognormal_mean": (lambda: _walk_lss("lognormal_mean"), "scale", 2.0**-60),
}


@pytest.mark.parametrize("case", list(_WALK))
def test_every_family_and_link_reads_one_slope_under_a_level_departure(case):
    """Moving only the level moves only the recalibration's level, as the link says.

    A log link's response scaled by ``c`` (a power of two, so exactly) moves the level by
    ``log c``; an identity link's response shifted by ``c`` moves it by ``c``; for counts
    and binomial rows, an offset shifted by ``c`` (keeping every mean inside the family's
    clip) moves it by ``-c * slope``. Slope and SE are unchanged. The tolerance is
    ``1e4 u``: a sum over these 400 rows rounds to about ``n u``.
    """
    build, departure, c = _WALK[case]
    check, y = build()
    base = check(y, 0.0)
    if departure == "scale":
        moved, rise = check(c * y, 0.0), np.log(c)
    elif departure == "shift":
        moved, rise = check(y + c, 0.0), c
    else:
        moved, rise = check(y, c), -c * base.slope
    assert offset_diagnostics.NO_ESTIMATE_NOTE not in moved.notes
    assert moved.slope == pytest.approx(base.slope, rel=1e4 * U, abs=0)
    assert moved.slope_se == pytest.approx(base.slope_se, rel=1e4 * U, abs=0)
    assert moved.level_shift == pytest.approx(base.level_shift + rise, rel=1e4 * U, abs=0)


def _scored_outside_the_range(monkeypatch) -> list[bool]:
    """Each ``clip_mu`` call's verdict: whether it scored a mean outside the family's range."""
    from superglm import distributions

    clip, verdicts = distributions.clip_mu, []

    def recording(mu, family):
        domain = distributions.mean_domain(family)
        lower = 0.0 if domain.positive else -np.inf
        verdicts.append(bool(np.any((mu <= lower) | (mu >= domain.upper))))
        return clip(mu, family)

    monkeypatch.setattr(distributions, "clip_mu", recording)
    return verdicts


def _identity_book():
    o = np.linspace(0.1, 0.2, 100)
    return pd.DataFrame({"x": np.zeros(100)}), (2 + o) * (1 + 0.05 * np.sin(np.arange(100))), o


_SCALED = 2.0**-7
_IDENTITY_SCALED = {
    # the family checked at y, and the one checked at the scaled y
    "gamma": ("gamma", "gamma"),
    "poisson": ("poisson", "poisson"),
    "tweedie": (sg.Tweedie(1.5), sg.Tweedie(1.5)),
    "nb": (sg.NegativeBinomial(2.0), sg.NegativeBinomial(2.0 * _SCALED)),
}


@pytest.mark.parametrize("family", list(_IDENTITY_SCALED))
def test_an_identity_link_check_of_a_scaled_response_reads_the_scaled_slope(family, monkeypatch):
    """The reviewer's book: under the identity link the slope on ``c y`` is ``c`` times that on ``y``.

    An intercept-only fit's predictor ``b + o`` lies in the recalibration's span, so the check of
    ``c y`` fits ``c`` times the means of ``y``'s: the gamma, Poisson and Tweedie deviances scale
    by a constant when ``y`` and ``mu`` do, and the negative binomial's does with ``theta``
    scaled too. Slope and SE scale by ``c``, and the level so the means do. At ``c = 2^-7`` the
    level read from actual over expected gives rows a mean below 0, which these families do not
    allow under the identity link: no trial is scored on a clipped mean.
    """
    X, y, o = _identity_book()
    at_y, at_scaled = _IDENTITY_SCALED[family]
    fitted = sg.SuperGLM(family=at_y, link="identity", features={}).fit(X, y, offset=o)
    base = fitted.offset_check(X, y, offset=o)
    glm = sg.SuperGLM(family=at_scaled, link="identity", features={}).fit(X, y, offset=o)
    mu = glm.predict(X, offset=o)
    assert np.any(mu + np.mean(_SCALED * y - mu) <= 0)
    scored_outside = _scored_outside_the_range(monkeypatch)
    scaled = glm.offset_check(X, _SCALED * y, offset=o)
    assert not any(scored_outside)
    fitted_rows = offset_diagnostics.FITTED_ROWS_NOTE
    assert scaled.notes == tuple(note for note in base.notes if note != fitted_rows)
    assert scaled.slope == pytest.approx(_SCALED * base.slope, rel=1e4 * U, abs=0)
    assert scaled.slope_se == pytest.approx(_SCALED * base.slope_se, rel=1e4 * U, abs=0)
    level = _SCALED * (fitted.result.intercept + base.level_shift) - glm.result.intercept
    assert scaled.level_shift == pytest.approx(level, rel=1e4 * U, abs=0)


def _binary_book(link):
    """A binomial fit, and rows whose actual over expected puts some starting means outside (0, 1)."""
    rng = np.random.default_rng(7)
    if link == "identity":
        o = rng.uniform(0.0, 0.4, 400)
        y, checked = rng.binomial(1, 0.3 + o), rng.binomial(1, 0.1 + 0.25 * o)
    else:
        o = rng.uniform(-1.0, 0.0, 400)
        y, checked = rng.binomial(1, 0.3 * np.exp(o)), rng.binomial(1, 0.9 * np.exp(0.5 * o))
    X = pd.DataFrame({"x": np.zeros(400)})
    glm = sg.SuperGLM(family="binomial", link=link, features={}).fit(X, y.astype(float), offset=o)
    return glm, X, checked.astype(float), o


@pytest.mark.parametrize("link", ["identity", "log"])
def test_a_binomial_link_that_can_leave_the_unit_interval_reads_its_maximum(link, monkeypatch):
    """Binomial identity and log links reach means outside ``(0, 1)``; no trial is scored there.

    The level read from actual over expected puts some rows' starting means outside the unit
    interval. The likelihood is concave in ``(a, gamma)`` under either link, so the estimate is
    the maximum when its score, summed by hand, is zero: within ``1e4 u`` of the rows' sizes.
    The SE is the HC0 sandwich from the hand score and observed curvature (identity:
    ``y / mu - (1 - y) / (1 - mu)`` and ``y / mu^2 + (1 - y) / (1 - mu)^2``; log, in ``eta``:
    ``y - (1 - y) mu / (1 - mu)`` and ``(1 - y) mu / (1 - mu)^2``).
    """
    glm, X, y, o = _binary_book(link)
    mu = glm.predict(X, offset=o)
    start = mu + np.mean(y - mu) if link == "identity" else mu * np.sum(y) / np.sum(mu)
    assert np.any((start <= 0) | (start >= 1))
    scored_outside = _scored_outside_the_range(monkeypatch)
    check = glm.offset_check(X, y, offset=o)
    assert not any(scored_outside)
    assert check.notes == ()
    columns = np.column_stack([np.ones_like(o), o])
    eta = (mu if link == "identity" else np.log(mu)) + check.level_shift + (check.slope - 1) * o
    if link == "identity":
        score = y / eta - (1 - y) / (1 - eta)
        curvature = y / eta**2 + (1 - y) / (1 - eta) ** 2
    else:
        mean = np.exp(eta)
        score, curvature = y - (1 - y) * mean / (1 - mean), (1 - y) * mean / (1 - mean) ** 2
    rows = score[:, None] * columns
    assert np.all(np.abs(rows.sum(axis=0)) <= 1e4 * U * np.abs(rows).sum(axis=0))
    bread = np.linalg.inv((columns * curvature[:, None]).T @ columns)
    se = np.sqrt((bread @ (rows.T @ rows) @ bread)[1, 1])
    assert check.slope_se == pytest.approx(se, rel=1e4 * U, abs=0)


def test_a_check_with_no_valid_start_reads_no_slope_and_says_why():
    """No valid start: no slope, and a note that says so, where R's ``glm.fit`` stops too.

    One row's gamma prediction under the identity link is below 0, and the level read from
    actual over expected, ``mean(y - mu_hat) <= max y``, does not lift it above 0 either.
    """
    from superglm.model.base import CappedPredictionWarning

    X, y, o = _identity_book()
    glm = sg.SuperGLM(family="gamma", link="identity", features={}).fit(X, y, offset=o)
    shifted = o.copy()
    shifted[0] = -5.0
    assert glm.result.intercept + shifted[0] + y.max() <= 0
    with pytest.warns(CappedPredictionWarning):
        check = glm.offset_check(X, y, offset=shifted)
    assert np.all(np.isnan([check.slope, check.slope_se, check.z, check.level_shift]))
    assert check.notes == (offset_diagnostics.NO_START_NOTE,)


_PAST_THE_CLIP = {
    # link: the check's offset shift, and how many of the 400 rows it puts past the clip
    "cloglog": (3.0, 150),
    "logit": (25.0, 400),
    "probit": (9.0, 400),
}


@pytest.mark.parametrize("link", list(_PAST_THE_CLIP))
def test_a_binomial_check_near_certainty_reads_the_slope_of_its_likelihood(link):
    """Rows whose mean the binomial clip holds read the likelihood at their own predictor.

    Shifting the walk's binomial offset by ``c`` puts rows past the clip: SciPy gives their
    chance of no event below the clip's ``1e-7``. There the clipped mean is frozen while the
    row's score still pushes. The likelihood is the unshifted one with its level lower by
    ``c * slope``, so slope and SE are unchanged to the walk's ``1e4 u``.
    """
    glm, X, y, o = _walk_book("binomial", link, "binomial")
    c, rows = _PAST_THE_CLIP[link]
    eta = glm._predict_eta_raw_exact(X, o + c)
    complement = {
        "logit": special.expit(-eta),
        "probit": special.ndtr(-eta),
        "cloglog": np.exp(-np.exp(eta)),
    }[link]
    assert np.count_nonzero(complement < 1e-7) >= rows
    base, moved = glm.offset_check(X, y, offset=o), glm.offset_check(X, y, offset=o + c)
    assert moved.notes == ()
    assert moved.slope == pytest.approx(base.slope, rel=1e4 * U, abs=0)
    assert moved.slope_se == pytest.approx(base.slope_se, rel=1e4 * U, abs=0)
    assert moved.level_shift == pytest.approx(base.level_shift - c * base.slope, rel=1e4 * U, abs=0)


@pytest.mark.pins_behaviour
def test_a_row_of_weight_zero_whose_likelihood_float64_cannot_hold_adds_nothing():
    """Pins that a row of weight zero leaves a binomial check's slope as it is.

    Its cloglog log-likelihood at a predictor of 800 with no event, ``-e^800``, is not a
    float64 value, and a zero weight times it would not be 0.
    """
    glm, X, y, o = _walk_book("binomial", "cloglog", "binomial")
    base = glm.offset_check(X, y, offset=o)
    padded = glm.offset_check(
        pd.concat([X, X.iloc[:1]], ignore_index=True),
        np.append(y, 0.0),
        sample_weight=np.append(np.ones(400), 0.0),
        offset=np.append(o, 800.0),
    )
    assert padded.slope == pytest.approx(base.slope, rel=1e4 * U, abs=0)
    assert padded.slope_se == pytest.approx(base.slope_se, rel=1e4 * U, abs=0)


@pytest.mark.pins_behaviour
def test_an_identity_link_reads_a_slope_correction_of_thousands_in_the_responses_units():
    """Pins that the step cap grows: its radius doubles until a step is no longer capped.

    Under the Gaussian identity link the recalibration is least squares of ``y - mu_hat``
    on ``[1, o]``. With offsets over ``[0, 10^4]`` and rows whose slope is 0.5, the full
    step moves the predictor by about 2,500, far past the starting radius of 3.
    """
    rng = np.random.default_rng(4)
    o, x = rng.uniform(0, 1e4, 300), rng.normal(size=300)
    y = 100 + 0.5 * o + 3 * x + 10 * rng.normal(size=300)
    X = pd.DataFrame({"x": x})
    glm = sg.SuperGLM(family="gaussian", selection_penalty=0, features={"x": sg.Numeric()})
    check = glm.fit(X, y, offset=o).offset_check(X, y, offset=o)
    columns = np.column_stack([np.ones_like(o), o - o.mean()])
    residual = y - glm.predict(X, offset=o)
    bread = np.linalg.inv(columns.T @ columns)
    params = bread @ columns.T @ residual
    scores = columns * (residual - columns @ params)[:, None]
    se = np.sqrt((bread @ (scores.T @ scores) @ bread)[1, 1])
    assert offset_diagnostics.NO_ESTIMATE_NOTE not in check.notes
    assert check.slope == pytest.approx(1 + params[1], rel=1e4 * U, abs=0)
    assert check.slope_se == pytest.approx(se, rel=1e4 * U, abs=0)


@pytest.mark.parametrize(
    "value, spread",
    [(np.log(0.3), "equal"), (np.log(0.7), "equal"), (0.0, "equal"), (np.log(0.3), "one ulp")],
)
def test_a_constant_offset_reads_no_slope_and_keeps_its_bands(value, spread):
    """Constancy is read before centring: values an ulp apart are one value."""
    X = pd.DataFrame({"x": (np.arange(100) % 2).astype(float)})
    y = (np.arange(100) % 3).astype(float)
    o = np.full(100, value)
    glm = sg.SuperGLM(family="poisson", selection_penalty=0, features={"x": sg.Numeric()})
    glm.fit(X, y, offset=o)
    if spread == "one ulp":
        o[::2] = np.nextafter(o[::2], np.inf)
    check = glm.offset_check(X, y, offset=o)
    assert np.all(np.isnan([check.slope, check.slope_se, check.z, check.level_shift]))
    assert offset_diagnostics.CONSTANT_OFFSET_NOTE in check.notes
    assert check.bands["actual"].sum() == y.sum()


def _zero_claim_check():
    X = pd.DataFrame({"x": (np.arange(100) % 2).astype(float)})
    o = np.linspace(-2, 0, 100)
    glm = sg.SuperGLM(family="poisson", selection_penalty=0, features={"x": sg.Numeric()})
    glm.fit(X, (np.arange(100) % 3).astype(float), offset=o)
    return glm.offset_check(X, np.zeros(100), offset=o)


def test_rows_with_no_events_report_their_bands_and_say_the_slope_is_not_read():
    import json

    check = _zero_claim_check()
    assert np.all(np.isnan([check.slope, check.slope_se, check.z, check.level_shift]))
    assert check.notes == (offset_diagnostics.NO_EVENTS_NOTE,)
    assert check.headline.endswith("free slope not read")
    assert check.bands["actual"].sum() == 0 and np.all(check.bands["lower"] == 0)
    payload = check.to_json()
    json.dumps(payload, allow_nan=False)
    assert payload["slope"] is payload["slope_se"] is payload["level_shift"] is None


def test_a_separating_offset_has_no_finite_slope_and_says_so():
    rng = np.random.default_rng(5)
    o = np.linspace(-2, 2, 400)
    X = pd.DataFrame({"x": rng.normal(size=400)})
    glm = sg.SuperGLM(family="binomial", selection_penalty=0, features={"x": sg.Numeric()})
    glm.fit(X, rng.binomial(1, 0.5, 400).astype(float), offset=o)
    check = glm.offset_check(X, (o > 0).astype(float), offset=o)
    assert np.isnan(check.slope) and np.isnan(check.slope_se)
    assert check.notes == (offset_diagnostics.NO_ESTIMATE_NOTE,)


@pytest.mark.parametrize("model", ["poisson", "binomial", "PoissonLS"])
def test_claims_at_one_end_of_the_offset_have_no_finite_slope(model):
    """An offset check whose positive responses all sit at one end of the offset range would publish a diverging recalibration slope instead of NaN with ``NO_ESTIMATE_NOTE``."""
    o = np.repeat([np.log(0.04), 0.0], 500)
    X, y = pd.DataFrame({"o": o}), np.r_[np.zeros(500), np.ones(30), np.zeros(470)]
    trained = np.r_[np.ones(2), np.zeros(498), y[500:]]
    if model == "PoissonLS":
        fitted = sg.SuperLSS(sg.PoissonLS(), mean=[sg.offset("o")]).fit(X, trained)
        check = fitted.offset_check(X, y)
    else:
        fitted = sg.SuperGLM(family=model, features={}).fit(X[[]], trained, offset=o)
        check = fitted.offset_check(X[[]], y, offset=o)
    assert np.isnan(check.slope) and np.isnan(check.slope_se)
    assert check.notes == (offset_diagnostics.NO_ESTIMATE_NOTE,)


def test_a_row_of_weight_zero_makes_no_band_and_moves_no_level():
    """Zero-weight rows outside the active offset range would create empty bands and dilute the Bonferroni level instead of being excluded."""
    o = np.repeat([-2.0, -1.0, 0.0], 400)
    X, w = pd.DataFrame(index=range(1200)), np.repeat([0.0, 1.0, 1.0], 400)
    y = np.random.default_rng(1).poisson(0.3 * np.exp(o)).astype(float)
    glm = sg.SuperGLM(family="poisson", features={}).fit(X, y, offset=o)
    edges = [-3.0, -1.5, -0.5, 1.0]
    check = glm.offset_check(X, y, sample_weight=w, offset=o, edges=edges)
    read = glm.offset_check(X[400:], y[400:], offset=o[400:], edges=edges[1:])
    assert check.n_bands == 2 and check.band_level == 0.025
    pd.testing.assert_frame_equal(check.bands, read.bands)


def test_the_fit_rows_carry_the_attenuation_note_and_held_out_rows_do_not(poisson_fit):
    glm, X, y, o, w = poisson_fit
    assert sg.offset_check(glm, X, y, sample_weight=w, offset=o).rows_fitted
    assert "absorbed" in sg.offset_check(glm, X, y, sample_weight=w, offset=o).notes[0]
    held = sg.offset_check(glm, X.iloc[:5000], y[:5000], sample_weight=w[:5000], offset=o[:5000])
    assert not held.rows_fitted
    assert held.notes == ()


def test_the_fits_own_rows_read_without_its_weights_say_so(poisson_fit):
    """Pin that ``offset_check()`` warns when training rows omit the fitted ``sample_weight``.

    Without the warning, the free-slope check silently computes standard errors for unit weights.
    """
    glm, X, y, o, w = poisson_fit
    with pytest.warns(UserWarning, match="evaluated without the sample_weight it was fitted with"):
        glm.offset_check(X, y, offset=o)


def test_the_payload_is_json_clean_and_says_what_it_read(poisson_fit):
    import json

    glm, X, y, o, w = poisson_fit
    payload = sg.offset_check(glm, X, y, sample_weight=w, offset=o).to_json()
    assert payload["kind"] == "offset_check"
    assert payload["schema_version"] == 1
    assert payload["weight_semantics"] == "prior"
    assert payload["bands"]["source_lo"] == [None] * len(payload["bands"]["ratio"])
    json.dumps(payload, allow_nan=False)


def test_a_binomial_band_of_few_events_has_the_exact_limits():
    """Low-count binomial offset-check bands would use normal intervals instead of exact Clopper–Pearson limits matching SciPy."""
    n, o = 130, np.repeat([-1.0, 0.0], 130)
    y = np.r_[np.ones(4), np.zeros(126), np.ones(6), np.zeros(124)]
    X = pd.DataFrame(index=range(2 * n))
    glm = sg.SuperGLM(family="binomial", features={}).fit(X, y, offset=o)
    check = glm.offset_check(X, y, offset=o, edges=[-2.0, -0.5, 1.0])
    rate, events, level = glm.predict(X, offset=o)[[0, n]], np.array([4.0, 6.0]), 0.025
    lower = stats.beta.ppf(level / 2, events, n - events + 1) / rate
    upper = stats.beta.ppf(1 - level / 2, events + 1, n - events) / rate
    assert check.interval == "binomial_or_normal"
    np.testing.assert_allclose(check.bands["lower"], lower, rtol=1e-6)
    np.testing.assert_allclose(check.bands["upper"], upper, rtol=1e-6)


def test_a_source_level_of_weight_zero_is_no_level_of_the_source():
    """A discrete offset source with 20 active levels plus a zero-weight 21st level would drop out of discrete per-level banding instead of keeping all 20 active levels."""
    e = np.repeat(np.arange(1.0, 22.0) / 21.0, 30)
    X, o, w = pd.DataFrame({"e": e}), np.log(e), (e < 1.0).astype(float)
    y = np.random.default_rng(99).poisson(0.35 * e).astype(float)
    glm = sg.SuperGLM(family="poisson", features={}).fit(X, y, offset=o, sample_weight=w)
    kept = w > 0.0
    for source in ("e", X["e"]):
        check = glm.offset_check(X, y, offset=o, sample_weight=w, offset_source=source)
        read = glm.offset_check(X[kept], y[kept], offset=o[kept], offset_source="e")
        assert (check.relation, check.n_bands) == ("discrete", 20)
        pd.testing.assert_frame_equal(check.bands, read.bands)


def test_poisson_superlss_bands_have_the_exact_limits():
    """``PoissonLS.offset_check()`` would use normal intervals instead of matching a Poisson ``SuperGLM``'s exact Garwood limits."""
    o = np.repeat([-2.0, -1.0, 0.0], 300)
    X, y = pd.DataFrame({"o": o}), np.random.default_rng(1).poisson(0.05 * np.exp(o)).astype(float)
    glm = sg.SuperGLM(family="poisson", features={}).fit(X[[]], y, offset=o)
    lss = sg.SuperLSS(sg.PoissonLS(), mean=[sg.offset("o")]).fit(X, y)
    edges = [-3.0, -1.5, -0.5, 1.0]
    check, read = (
        lss.offset_check(X, y, edges=edges),
        glm.offset_check(X[[]], y, offset=o, edges=edges),
    )
    assert check.interval == read.interval == "garwood"
    pd.testing.assert_frame_equal(check.bands, read.bands, rtol=1e-6)


def test_a_superlss_band_of_few_claims_is_flagged_where_the_exact_limits_flag_it():
    """Low-count ``PoissonLS`` offset bands would over-flag modest count fluctuations instead of flagging only where exact Garwood limits do."""
    exposure, rows = np.array([1.0, 0.5, 0.25, 0.2, 0.1]), np.array([200, 400, 800, 1000, 2000])
    o, first = np.log(np.repeat(exposure, rows)), np.concatenate([np.arange(k) for k in rows])
    X, edges = pd.DataFrame({"o": o}), [-3.0, -2.0, -1.5, -1.0, -0.5, 1.0]
    trained = (first < 2).astype(float)
    glm = sg.SuperGLM(family="poisson", features={}).fit(X[[]], trained, offset=o)
    lss = sg.SuperLSS(sg.PoissonLS(), mean=[sg.offset("o")]).fit(X, trained)
    for claims, outside in ((6, 0), (9, 1)):
        y = np.where(o == 0.0, first < claims, trained).astype(float)
        assert glm.offset_check(X[[]], y, offset=o, edges=edges).n_outside == outside
        assert lss.offset_check(X, y, edges=edges).n_outside == outside


def test_a_gamma_glm_reads_its_band_interval_from_the_fitted_law():
    rng = np.random.default_rng(11)
    n = 8_000
    X = pd.DataFrame({"area": rng.choice(["a", "b"], n)})
    exposure = rng.uniform(0.1, 1.0, n)
    o = np.log(exposure)
    y = rng.gamma(2.0, 50.0 * exposure / 2.0)
    glm = sg.SuperGLM(family="gamma", selection_penalty=0, features={"area": sg.Categorical()})
    glm.fit(X, y, offset=o)
    check = glm.offset_check(X, y, offset=o, n_bins=5)
    mu = glm.predict(X, offset=o)
    codes = score_bins(o, np.ones(n), 5)
    phi = glm.result.phi
    totals = pd.DataFrame({"c": codes, "a": y, "e": mu, "v": phi * mu**2}).groupby("c").sum()
    ratio = totals["a"] / totals["e"]
    se = np.sqrt(totals["v"]) / totals["e"]
    z = stats.norm.isf(0.05 / 5 / 2)
    assert check.interval == "normal"
    tol = n * U
    np.testing.assert_allclose(check.bands["lower"], ratio - z * se, rtol=tol, atol=0)
    np.testing.assert_allclose(check.bands["upper"], ratio + z * se, rtol=tol, atol=0)


# --------------------------------------------------------------------------- #
# O5: a named source
# --------------------------------------------------------------------------- #


def test_a_per_unit_source_gives_the_band_ranges_in_its_units(poisson_fit):
    glm, X, y, o, w = poisson_fit
    check = glm.offset_check(X, y, sample_weight=w, offset=o, offset_source="Exposure")
    assert check.source == "Exposure"
    assert check.relation == "per_unit"
    plain = glm.offset_check(X, y, sample_weight=w, offset=o)
    pd.testing.assert_frame_equal(
        check.bands.drop(columns=["source_lo", "source_hi"]),
        plain.bands.drop(columns=["source_lo", "source_hi"]),
    )
    codes = score_bins(o, w, 10)
    by = pd.DataFrame({"c": codes, "s": X["Exposure"]}).groupby("c")["s"]
    np.testing.assert_array_equal(check.bands["source_lo"], by.min())
    np.testing.assert_array_equal(check.bands["source_hi"], by.max())


def test_edges_cut_in_source_units_right_closed(poisson_fit):
    glm, X, y, o, w = poisson_fit
    edges = [0.0, 1 / 12, 3 / 12, 6 / 12, 9 / 12, 0.999, 1.0]
    check = glm.offset_check(X, y, sample_weight=w, offset=o, offset_source="Exposure", edges=edges)
    expected_codes = pd.cut(X["Exposure"], edges, include_lowest=True).cat.codes
    np.testing.assert_array_equal(check.bands["rows"], np.bincount(expected_codes))
    assert check.band_level == 0.05 / 6


def test_a_discrete_source_gives_one_band_per_level():
    rng = np.random.default_rng(5)
    n = 6_000
    term = rng.choice([3, 6, 12], n)
    X = pd.DataFrame({"area": rng.choice(["a", "b"], n), "term": term})
    o = np.log(term / 12)
    y = rng.poisson(0.3 * np.exp(o)).astype(float)
    glm = sg.SuperGLM(family="poisson", selection_penalty=0, features={"area": sg.Categorical()})
    glm.fit(X, y, offset=o)
    check = glm.offset_check(X, y, offset=o, offset_source="term")
    assert check.relation == "discrete"
    assert check.bands["source_lo"].tolist() == [3, 6, 12]
    assert check.bands["rows"].tolist() == [int(np.sum(term == t)) for t in (3, 6, 12)]


def test_a_discrete_source_keeps_levels_that_share_an_offset_apart():
    """A band per level, in offset order then level: shared offsets and rounding make no band."""
    rng = np.random.default_rng(8)
    n = 3_000
    level = rng.choice(["x", "a", "b"], n)
    o = np.where(level == "a", np.log(2.0), 0.0)
    X = pd.DataFrame({"z": rng.normal(size=n), "level": level})
    y = rng.poisson(0.3 * np.exp(o)).astype(float)
    glm = sg.SuperGLM(family="poisson", selection_penalty=0, features={"z": sg.Numeric()})
    glm.fit(X, y, offset=o)
    rounded = o.copy()
    rounded[::2] = np.nextafter(rounded[::2], np.inf)
    check = glm.offset_check(X, y, offset=rounded, offset_source="level")
    order = ["b", "x", "a"]
    assert check.relation == "discrete"
    assert check.bands["source_lo"].tolist() == check.bands["source_hi"].tolist() == order
    by_level = pd.DataFrame({"level": level, "y": y}).groupby("level")["y"]
    np.testing.assert_array_equal(check.bands["rows"], by_level.size()[order].to_numpy())
    np.testing.assert_array_equal(check.bands["actual"], by_level.sum()[order].to_numpy())


def test_a_source_that_does_not_carry_the_offset_is_refused_by_name(poisson_fit):
    glm, X, y, o, w = poisson_fit
    noisy = X.assign(Noisy=X["Exposure"] * np.random.default_rng(0).uniform(0.9, 1.1, len(X)))
    with pytest.raises(OffsetRelationError) as refusal:
        glm.offset_check(noisy, y, sample_weight=w, offset=o, offset_source="Noisy")
    message = str(refusal.value)
    assert "offset_source 'Noisy' does not carry the offset" in message
    assert "Name the column the offset was computed from" in message


def test_edges_that_miss_rows_are_refused(poisson_fit):
    glm, X, y, o, w = poisson_fit
    with pytest.raises(ValueError, match="edges must cover every row: .* widen"):
        glm.offset_check(X, y, offset=o, offset_source="Exposure", edges=[0.1, 0.5, 1.0])


# --------------------------------------------------------------------------- #
# O6: one SuperLSS parameter's slope against SciPy
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def gamma_lss():
    rng = np.random.default_rng(7)
    n = 6_000
    X = pd.DataFrame(
        {
            "g": rng.choice(["u", "v"], n),
            "lm": np.log(rng.uniform(0.2, 3.0, n)),
            "ls": np.log(rng.uniform(0.5, 2.0, n)),
        }
    )
    mean = 100 * np.exp(X["lm"]) * np.where(X["g"] == "u", 1.0, 1.4)
    cv = 0.6 * np.exp(0.8 * X["ls"])
    shape = 1 / cv**2
    y = rng.gamma(shape, mean / shape)
    family = sg.GammaLS()
    model = sg.SuperLSS(
        family, family.mean(sg.cat("g"), offset="lm"), family.scale(offset="ls")
    ).fit(X, y)
    return model, X, y.to_numpy() if hasattr(y, "to_numpy") else y


def _gamma_rows(eta, theta, y, parameter_offset, params):
    cv = np.exp(eta[:, 1] + params[0] + params[1] * parameter_offset)
    shape = 1 / cv**2
    return stats.gamma.logpdf(y, shape, scale=theta[:, 0] / shape)


def _gamma_gradient_rows(eta, theta, y, parameter_offset, params):
    """Each row's gradient of ``_gamma_rows`` in ``(a, gamma)``, through the shape ``k``.

    ``d logpdf / dk = log(y k / m) + 1 - y / m - digamma(k)`` and ``dk / d eta = -2 k``.
    """
    cv = np.exp(eta[:, 1] + params[0] + params[1] * parameter_offset)
    shape, mean = 1 / cv**2, theta[:, 0]
    d_eta = -2 * shape * (np.log(y * shape / mean) + 1 - y / mean - special.digamma(shape))
    return np.column_stack([d_eta, d_eta * parameter_offset])


def test_the_cv_slope_equals_scipy_minimize_with_the_mean_held(gamma_lss):
    model, X, y = gamma_lss
    check = sg.offset_check(model, X, y, parameter="CV")
    assert check.parameter == "CV"
    fitted = model._require_fitted()
    eta = np.asarray(fitted.predict_eta(X))
    theta = np.asarray(fitted.parameters_from_eta(eta))
    o = X["ls"].to_numpy()
    result = optimize.minimize(
        lambda p: -np.sum(_gamma_rows(eta, theta, y, o, p)),
        np.zeros(2),
        jac=lambda p: -_gamma_gradient_rows(eta, theta, y, o, p).sum(axis=0),
        method="BFGS",
        options={"gtol": 1e-9},
    )
    assert check.slope == pytest.approx(1 + result.x[1], rel=1e-6, abs=0)
    assert check.level_shift == pytest.approx(result.x[0], rel=1e-6, abs=0)
    # The library's answer is a stationary point of the same log-likelihood.
    rows = _gamma_gradient_rows(eta, theta, y, o, [check.level_shift, check.slope - 1])
    assert np.all(np.abs(rows.sum(axis=0)) <= 1e-8 * np.abs(rows).sum(axis=0))

    # HC0 from per-row scores and the summed Hessian, by central differences.
    step = 1e-5
    basis = np.eye(2) * step
    scores = np.column_stack(
        [
            (
                _gamma_rows(eta, theta, y, o, result.x + basis[j])
                - _gamma_rows(eta, theta, y, o, result.x - basis[j])
            )
            / (2 * step)
            for j in range(2)
        ]
    )
    hessian = np.column_stack(
        [
            (
                np.array(
                    [
                        np.sum(_gamma_rows(eta, theta, y, o, result.x + basis[j] + basis[i]))
                        - np.sum(_gamma_rows(eta, theta, y, o, result.x + basis[j] - basis[i]))
                        for i in range(2)
                    ]
                )
                - np.array(
                    [
                        np.sum(_gamma_rows(eta, theta, y, o, result.x - basis[j] + basis[i]))
                        - np.sum(_gamma_rows(eta, theta, y, o, result.x - basis[j] - basis[i]))
                        for i in range(2)
                    ]
                )
            )
            / (4 * step**2)
            for j in range(2)
        ]
    )
    bread = np.linalg.inv(-hessian)
    covariance = bread @ (scores.T @ scores) @ bread
    assert check.slope_se == pytest.approx(np.sqrt(covariance[1, 1]), rel=1e-4, abs=0)


def test_each_parameter_with_an_offset_is_checked_on_its_own(gamma_lss):
    model, X, y = gamma_lss
    mean = model.offset_check(X, y, parameter="mean")
    cv = model.offset_check(X, y, parameter="CV")
    assert mean.parameter == "Mean" and cv.parameter == "CV"
    # The bands read the predicted mean, cut by each parameter's own offset.
    np.testing.assert_array_equal(mean.bands["o_lo"].iloc[[0]], [X["lm"].min()])
    np.testing.assert_array_equal(cv.bands["o_lo"].iloc[[0]], [X["ls"].min()])
    # Both offsets are right in the simulation: the mean's slope sits near 1.
    assert abs(mean.slope - 1) < 3 * mean.slope_se


@pytest.mark.pins_behaviour
def test_the_bands_of_a_superlss_expect_the_mean_and_not_the_first_parameter():
    """Pins ``offset_check`` expected totals to the predicted mean rather than the first parameter.

    Uses ``LogNormalLS(parametrisation="location")``, whose first parameter is ``E[log Y]``
    rather than ``E[Y]``.
    """
    rng = np.random.default_rng(5)
    X = pd.DataFrame({"o": rng.uniform(-1, 1, 400)})
    y = rng.lognormal(1.0 + X["o"], 0.6)
    family = sg.LogNormalLS(parametrisation="location")
    model = sg.SuperLSS(family, family.location(offset="o"), family.scale()).fit(X, y)
    bands = model.offset_check(X, y).bands
    assert bands["expected"].sum() == pytest.approx(model.predict(X).sum(), rel=1e-12)


def test_a_model_with_two_offsets_asks_which_parameter(gamma_lss):
    model, X, y = gamma_lss
    with pytest.raises(ValueError, match="Several parameters have an offset"):
        sg.offset_check(model, X, y)


def test_a_superlss_recalibration_halves_trials_that_leave_the_familys_support():
    """Scaling every response moves the recalibrated log mean by the log of the scale only."""
    rng = np.random.default_rng(42)
    o = np.linspace(-1, 1, 300)
    y = rng.gamma(2, 50 * np.exp(o))
    X = pd.DataFrame({"o": o})
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean(offset="o"), family.scale()).fit(X, y)
    check = model.offset_check(X, y)
    scaled = model.offset_check(X, 0.001 * y)
    assert scaled.slope == pytest.approx(check.slope, rel=1e-8, abs=0)
    assert scaled.slope_se == pytest.approx(check.slope_se, rel=1e-8, abs=0)
    assert scaled.level_shift - check.level_shift == pytest.approx(np.log(0.001), rel=1e-8, abs=0)


def _log_mean_gaussian():
    rng = np.random.default_rng(0)
    o = np.linspace(-0.5, 0.5, 200)
    y = np.exp(2 + o) * (1 + 0.05 * rng.standard_normal(200))
    X = pd.DataFrame({"o": o})
    family = sg.GaussianLS()
    model = sg.SuperLSS(family, family.location(offset="o", link="log"), family.scale())
    return model.fit(X, y), X, y


def test_a_superlss_recalibration_climbs_where_its_likelihood_is_not_concave():
    """Checking ``10 y`` reads the slope ``y`` reads, with the level raised by ``log 10``.

    The scale is held, so the scaled rows' loss is 100 times the loss at a mean ten
    times as large: the same slope and SE, and a level ``log 10`` higher. At the start,
    where the mean is a tenth of the rows', ``d2 l / d eta2 = (y - 2 mu) mu / sigma^2`` is
    positive: the observed Hessian is not negative definite.
    """
    model, X, y = _log_mean_gaussian()
    check = model.offset_check(X, y)
    scaled = model.offset_check(X, 10 * y)
    assert scaled.notes == ()
    assert scaled.slope == pytest.approx(check.slope, rel=1e-8, abs=0)
    assert scaled.slope_se == pytest.approx(check.slope_se, rel=1e-8, abs=0)
    assert scaled.level_shift - check.level_shift == pytest.approx(np.log(10), rel=1e-8, abs=0)


def test_a_superlss_recalibration_settles_where_the_likelihood_cannot_resolve_its_step():
    """The reviewer's book: the slope is the nonlinear least-squares slope, 0.99621831.

    With the scale held, the Gaussian log-location recalibration is least squares of
    ``y`` on ``exp(a + b o)``. Near the optimum the Newton step's predicted gain is
    about 1e-18, below the likelihood's rounding (about 1e-14), so likelihood
    comparisons cannot accept it; that is stationarity, read as settled. The
    reference is SciPy's Levenberg-Marquardt to its tightest tolerances; the two
    optimisers agree to 1e-9 of the slope, far inside its SE (1.5% of the slope).
    """
    o = np.linspace(-0.5, 0.5, 200)
    y = np.exp(2 + o) * (1 + 0.05 * np.random.default_rng(2).normal(size=200))
    X = pd.DataFrame({"o": o})
    family = sg.GaussianLS()
    model = sg.SuperLSS(family, family.location(offset="o", link="log"), family.scale())
    check = model.fit(X, y).offset_check(X, y)

    def mean(b):
        return np.exp(b[0] + b[1] * o)

    reference = optimize.least_squares(
        lambda b: mean(b) - y,
        [2.0, 1.0],
        jac=lambda b: np.column_stack([mean(b), o * mean(b)]),
        method="lm",
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    )
    assert offset_diagnostics.NO_ESTIMATE_NOTE not in check.notes
    assert check.slope == pytest.approx(reference.x[1], rel=1e-9, abs=0)
    assert round(check.slope, 8) == 0.99621831


def _noisy_inverse():
    glm, X, y, o = _inverse_gamma_book()

    def rows(check):
        """Each row's score of ``-deviance / 2`` in its predictor, ``mu - y``; the base; the answer."""
        base = 1 / glm.predict(X, offset=o)
        eta = base + check.level_shift + (check.slope - 1) * o
        return 1 / eta - 100 * y, base, eta

    return lambda: glm.offset_check(X, 100 * y, offset=o), rows


def _noisy_log():
    o = np.linspace(-0.5, 0.5, 200)
    y = np.exp(2 + o) * (1 + 0.1 * np.random.default_rng(5).normal(size=200))
    X = pd.DataFrame({"x": np.zeros(200)})
    glm = sg.SuperGLM(family="gamma", features={}).fit(X, y, offset=o)

    def rows(check):
        """The score ``y / mu - 1``, the base and the answer."""
        base = np.log(glm.predict(X, offset=o))
        eta = base + check.level_shift + (check.slope - 1) * o
        return 2.0**60 * y / np.exp(eta) - 1, base, eta

    return lambda: glm.offset_check(X, 2.0**60 * y, offset=o), rows


def _noisy_cv():
    model, X, y = _walk_lss_fit("gamma_cv")
    moved = X.assign(s=X["s"] + 8.0)
    fitted = model._require_fitted()
    eta = np.asarray(fitted.predict_eta(moved))
    theta = np.asarray(fitted.parameters_from_eta(eta))
    s = moved["s"].to_numpy()

    def rows(check):
        """The score in the CV's log, the base and the answer."""
        params = [check.level_shift, check.slope - 1]
        score = _gamma_gradient_rows(eta, theta, y, s, params)[:, 0]
        return score, eta[:, 1], eta[:, 1] + params[0] + params[1] * s

    return lambda: model.offset_check(moved, y, parameter="CV"), rows


_NOISY = {"glm_inverse": _noisy_inverse, "glm_log": _noisy_log, "superlss_cv": _noisy_cv}


@pytest.mark.parametrize("book", list(_NOISY))
def test_likelihood_noise_within_its_rounding_leaves_the_recalibration_as_read(book, monkeypatch):
    """Forced: the likelihood known only to ``q``, the rounding its rows' predictors carry.

    Forming a row's predictor ``eta_hat + a + gamma o`` and its mean takes four roundings;
    aligned, they move the likelihood by ``q = 4 u sum |d l_i / d eta_i| (|eta_hat_i| +
    |eta_i - eta_hat_i|)`` at the answer. A trial at most ``q`` above the best value so far
    reads ``q`` lower, so no comparison sees a smaller gain. Each book (an inverse link, a log
    link at ``2^60 y``, a SuperLSS CV with its offset moved by 8) takes a Newton step whose
    predicted gain lies between one ulp of the likelihood and ``q``, where Armijo's test
    cannot judge it. The check reads what it reads without the noise, with no note.
    """
    check, rows = _NOISY[book]()
    plain = check()
    score, base, eta = rows(plain)
    quantum = 4 * U * float(np.abs(score) @ (np.abs(base) + np.abs(eta - base)))
    ascend, hidden = offset_diagnostics._ascend, []

    def noisy(columns, start, evaluate, *rest):
        best = -np.inf

        def known(params):
            nonlocal best
            found = evaluate(params)
            if found is None:
                return None
            if found[1] <= best + quantum:
                hidden.append(found[1])
                found = (found[0], found[1] - quantum, *found[2:])
            best = max(best, found[1])
            return found

        return ascend(columns, start, known, *rest)

    monkeypatch.setattr(offset_diagnostics, "_ascend", noisy)
    forced = check()
    assert hidden and plain.notes == () and forced.notes == ()
    assert forced.slope == pytest.approx(plain.slope, rel=1e4 * U, abs=0)
    assert forced.slope_se == pytest.approx(plain.slope_se, rel=1e4 * U, abs=0)
    assert forced.level_shift == pytest.approx(plain.level_shift, rel=1e4 * U, abs=0)


def _downhill_first(found, calls: int):
    return replace(found, step=-found.step) if calls == 1 else found


def _damped(found, calls: int):
    # Short enough that its predicted gain is also below the likelihood's rounding.
    return replace(found, step=found.step * 2.0**-50, levenberg_shift=1.0)


@pytest.mark.parametrize("turn", [_downhill_first, _damped], ids=["downhill", "damped"])
def test_a_superlss_recalibration_reads_no_slope_from_a_step_it_cannot_trust(turn, monkeypatch):
    """No trial that lowers the likelihood is taken, and a damped step is never "settled".

    Forced: the first direction turned downhill, whose every halving lowers the
    likelihood; or every direction damped to a step far inside the convergence
    test, whose halvings also fail Armijo. Both end in a failed line search.
    """
    from superglm.distributional.solver import solver

    model, X, y = _log_mean_gaussian()
    ascent = solver._solve_direction
    calls = []

    def direction(matrix, score, config):
        calls.append(None)
        return turn(ascent(matrix, score, config), len(calls))

    monkeypatch.setattr(solver, "_solve_direction", direction)
    check = model.offset_check(X, y)
    assert np.all(np.isnan([check.slope, check.slope_se, check.z, check.level_shift]))
    assert offset_diagnostics.LINE_SEARCH_NOTE in check.notes
    assert offset_diagnostics.NO_ESTIMATE_NOTE not in check.notes


def test_line_search_failure_and_step_limit_give_distinct_notes_on_glm(monkeypatch):
    """A GLM whose line search fails on step 1 does not claim it ran out of steps."""
    glm, X, y, o = _inverse_gamma_book()
    with monkeypatch.context() as mp:
        mp.setattr(offset_diagnostics, "_MAX_HALVINGS", 0)
        line_search = glm.offset_check(X, 100 * y, offset=o)
    with monkeypatch.context() as mp:
        mp.setattr(offset_diagnostics, "_MAX_NEWTON_STEPS", 1)
        step_limit = glm.offset_check(X, 100 * y, offset=o)
    assert line_search.notes != step_limit.notes
    assert line_search.notes == (offset_diagnostics.LINE_SEARCH_NOTE,)
    assert step_limit.notes == (offset_diagnostics.NO_ESTIMATE_NOTE,)
    assert "steps" not in offset_diagnostics.LINE_SEARCH_NOTE
    assert "line search" in offset_diagnostics.LINE_SEARCH_NOTE


@pytest.mark.parametrize("book", ["glm", "superlss"])
def test_a_step_too_long_for_its_halvings_is_capped_and_reads_the_same_slope(book, monkeypatch):
    """Forced: the first step ``2^60`` times the Newton step, as where the curvature vanishes.

    Thirty halvings would leave it ``2^30`` times too long; the cap on the predictor's move
    shortens it at once, and the check reads the slope it reads unforced.
    """
    from superglm.distributional.solver import solver

    check, y = _walk_glm("gamma", "log", "gamma") if book == "glm" else _walk_lss("gamma_cv")
    unforced = check(y, 0.0)
    ascent = solver._solve_direction
    calls = []

    def direction(matrix, score, config):
        calls.append(None)
        found = ascent(matrix, score, config)
        return replace(found, step=found.step * 2.0**60) if len(calls) == 1 else found

    monkeypatch.setattr(solver, "_solve_direction", direction)
    forced = check(y, 0.0)
    assert calls and forced.notes == unforced.notes
    assert forced.slope == pytest.approx(unforced.slope, rel=1e4 * U, abs=0)
    assert forced.slope_se == pytest.approx(unforced.slope_se, rel=1e4 * U, abs=0)


def test_a_series_source_reads_the_retained_superlss_rows_as_the_column_does():
    """Zero-weight rows leave the check; a Series source is cut to the rows that stay."""
    rng = np.random.default_rng(3)
    n = 800
    exposure = rng.uniform(0.2, 1.0, n)
    X = pd.DataFrame({"g": rng.choice(["u", "v"], n), "exposure": exposure})
    X["log_exposure"] = np.log(exposure)
    y = rng.gamma(2.0, 50 * exposure)
    weights = np.ones(n)
    weights[:10] = 0.0
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean(sg.cat("g"), offset="log_exposure"), family.scale())
    model.fit(X, y, sample_weight=weights)
    by_name = model.offset_check(X, y, sample_weight=weights, offset_source="exposure")
    by_series = model.offset_check(X, y, sample_weight=weights, offset_source=X["exposure"])
    assert by_series.source == "exposure" and by_series.n_rows == n - 10
    pd.testing.assert_frame_equal(by_series.bands, by_name.bands)
    assert (by_series.slope, by_series.slope_se) == (by_name.slope, by_name.slope_se)


def test_an_unsettled_superlss_recalibration_reads_no_slope(gamma_lss, monkeypatch):
    model, X, y = gamma_lss
    monkeypatch.setattr(offset_diagnostics, "_MAX_NEWTON_STEPS", 1)
    check = model.offset_check(X, y, parameter="CV")
    assert np.all(np.isnan([check.slope, check.slope_se, check.z, check.level_shift]))
    assert offset_diagnostics.NO_ESTIMATE_NOTE in check.notes
    assert offset_diagnostics.LINE_SEARCH_NOTE not in check.notes


@pytest.fixture(scope="module")
def capped():
    """A Gaussian fit with an offset on rows capped at 2.2, and the rows before the cap."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"o": rng.uniform(-1, 1, 1_000)})
    whole = 2 + X["o"].to_numpy() + rng.normal(0, 0.5, 1_000)
    model = sg.SuperLSS(sg.GaussianLS(), location=[sg.offset("o")])
    return model.fit(X, np.minimum(whole, 2.2), censored=whole > 2.2), X, whole


def test_rows_with_limits_are_refused_and_told_the_ways_out(capped):
    model, X, whole = capped
    seen, flags = np.minimum(whole, 2.2), whole > 2.2
    for limits in ({}, {"censored": flags}, {"truncation": (None, 9.0)}):
        with pytest.raises(NotImplementedError, match=r"sg\.offset_smooth\(\)") as refusal:
            model.offset_check(X, seen, **limits)
        assert "truncation=(None, None)" in str(refusal.value)


def test_complete_rows_are_checked_after_a_fit_with_limits(capped):
    """Saying in either form that the rows are complete reads them without a word; with a constant
    scale the free slope is then least squares' of the errors on the offset."""
    model, X, whole = capped
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        checks = [
            model.offset_check(X, whole, **said)
            for said in ({"truncation": (None, None)}, {"censored": False})
        ]
    gamma = np.polyfit(X["o"], whole - model.predict(X), 1)[0]
    for check in checks:
        assert check.slope == pytest.approx(1.0 + gamma, rel=1e-9)
        np.testing.assert_allclose(check.bands["actual"].sum(), whole.sum(), rtol=1e-12)


def test_limits_on_rows_of_zero_weight_are_not_the_checks(capped):
    """Limits on zero-weight rows are ignored, leaving complete positive-weight rows unchanged."""
    model, X, whole = capped
    weight = np.where(whole > 2.2, 0.0, 1.0)
    for limits in (
        {"censored": whole > 2.2},
        {"truncation": (None, np.where(whole > 2.2, 9.0, np.inf))},
    ):
        check = model.offset_check(X, whole, sample_weight=weight, **limits)
        alone = model.offset_check(X[weight > 0], whole[weight > 0], truncation=(None, None))
        assert check.slope == pytest.approx(alone.slope, rel=1e-9)
    with pytest.raises(TypeError, match="censored="):  # Limits in a wrong form are named as such.
        model.offset_check(X, whole, censored=np.zeros(len(X), dtype=int))


def test_a_superglm_takes_no_limits(poisson_fit):
    with pytest.raises(TypeError, match="truncation= and censored= are for a SuperLSS"):
        sg.offset_check(poisson_fit[0], poisson_fit[1], poisson_fit[2], censored=True)


# --------------------------------------------------------------------------- #
# O9: what is refused, in plain words
# --------------------------------------------------------------------------- #


def test_a_splice_is_checked_part_by_part():
    splice = sg.Splice(sg.GammaLS(), threshold=1.0)
    with pytest.raises(TypeError) as refusal:
        sg.offset_check(splice, pd.DataFrame({"x": [1.0]}), np.array([1.0]))
    assert "splice.tail_" in str(refusal.value) and "splice.exceedance_" in str(refusal.value)
    assert "sg.offset_smooth()" in str(refusal.value)  # The body is truncated at the threshold.


def test_a_model_fitted_without_an_offset_has_nothing_to_check():
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"area": rng.choice(["a", "b"], 200)})
    y = rng.poisson(1.0, 200).astype(float)
    glm = sg.SuperGLM(family="poisson", features={"area": sg.Categorical()}).fit(X, y)
    with pytest.raises(ValueError, match="fitted without an offset, so there is no offset"):
        sg.offset_check(glm, X, y, offset=np.zeros(200))


def test_the_check_needs_the_rows_offset(poisson_fit):
    glm, X, y, _, _ = poisson_fit
    with pytest.raises(ValueError, match="needs these rows' offset; pass offset="):
        glm.offset_check(X, y)


def test_rows_whose_tail_has_no_mean_are_named():
    """``offset_check()`` reports rows whose fitted Lomax tail has no finite predicted mean;
    without the guard, ``grouped_ratio()`` fails with ``"denominator must be finite"``."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"o": rng.uniform(-0.5, 0.5, 600)})
    y = 100 * rng.pareto(1.3 * np.exp(X["o"].to_numpy()))
    lss = sg.SuperLSS(sg.LomaxLSS(), shape=[sg.offset("o")]).fit(X, y)
    with pytest.raises(ValueError, match="rows have no finite predicted mean"):
        lss.offset_check(X, y)
