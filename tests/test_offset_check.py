"""The offset check: bands by offset, exact intervals, and the free slope (rows O1, O5, O6, O9).

Each number is checked against an independent reference: a pandas groupby on
the same ``score_bins`` codes, SciPy's chi-square quantiles for Garwood's
limits, statsmodels' ``GLM(..., offset=log mu_hat, var_weights=w)`` with
``cov_type="HC0"`` for the GLM slope, and SciPy ``minimize`` of the gamma
log-density for a SuperLSS parameter's slope.
"""

from __future__ import annotations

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
    """With no halving the full first step has no mean, so there is no valid trial."""
    glm, X, y, o = _inverse_gamma_book()
    monkeypatch.setattr(offset_diagnostics, "_MAX_HALVINGS", 0)
    check = glm.offset_check(X, 100 * y, offset=o)
    assert np.all(np.isnan([check.slope, check.slope_se, check.z, check.level_shift]))
    assert check.notes == (offset_diagnostics.NO_ESTIMATE_NOTE,)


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


def test_the_fit_rows_carry_the_attenuation_note_and_held_out_rows_do_not(poisson_fit):
    glm, X, y, o, w = poisson_fit
    assert sg.offset_check(glm, X, y, sample_weight=w, offset=o).rows_fitted
    assert "absorbed" in sg.offset_check(glm, X, y, sample_weight=w, offset=o).notes[0]
    held = sg.offset_check(glm, X.iloc[:5000], y[:5000], sample_weight=w[:5000], offset=o[:5000])
    assert not held.rows_fitted
    assert held.notes == ()


def test_the_payload_is_json_clean_and_says_what_it_read(poisson_fit):
    import json

    glm, X, y, o, w = poisson_fit
    payload = sg.offset_check(glm, X, y, sample_weight=w, offset=o).to_json()
    assert payload["kind"] == "offset_check"
    assert payload["schema_version"] == 1
    assert payload["weight_semantics"] == "prior"
    assert payload["bands"]["source_lo"] == [None] * len(payload["bands"]["ratio"])
    json.dumps(payload, allow_nan=False)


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
    about 1e-18, below one ulp of the likelihood (about 1e-14), so likelihood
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


def _downhill_first(found, calls: int):
    return replace(found, step=-found.step) if calls == 1 else found


def _damped(found, calls: int):
    # Short enough that its predicted gain is also below the likelihood's ulp.
    return replace(found, step=found.step * 2.0**-50, levenberg_shift=1.0)


@pytest.mark.parametrize("turn", [_downhill_first, _damped], ids=["downhill", "damped"])
def test_a_superlss_recalibration_reads_no_slope_from_a_step_it_cannot_trust(turn, monkeypatch):
    """No trial that lowers the likelihood is taken, and a damped step is never "settled".

    Forced: the first direction turned downhill, whose every halving lowers the
    likelihood; or every direction damped to a step far inside the convergence test.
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
    assert offset_diagnostics.NO_ESTIMATE_NOTE in check.notes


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


def test_a_bounded_superlss_fit_warns_that_the_check_reads_rows_as_complete():
    rng = np.random.default_rng(42)
    o = rng.uniform(-1, 1, 1_000)
    latent = 2 + o + rng.normal(0, 0.5, 1_000)
    X = pd.DataFrame({"o": o})
    family = sg.GaussianLS()
    model = sg.SuperLSS(family, family.location(offset="o"), family.scale())
    model.fit(X, np.minimum(latent, 2.2), censored=latent > 2.2)
    with pytest.warns(UserWarning) as caught:
        model.offset_check(X, np.minimum(latent, 2.2))
    messages = [str(warning.message) for warning in caught]
    assert any(
        "censored rows, and offset_check reads every row it is given as complete" in message
        for message in messages
    )
    assert caught[0].filename == __file__


# --------------------------------------------------------------------------- #
# O9: what is refused, in plain words
# --------------------------------------------------------------------------- #


def test_a_splice_is_checked_part_by_part():
    splice = sg.Splice(sg.GammaLS(), threshold=1.0)
    with pytest.raises(TypeError) as refusal:
        sg.offset_check(splice, pd.DataFrame({"x": [1.0]}), np.array([1.0]))
    assert str(refusal.value) == (
        "Check a splice's parts on their own rows: splice.body_ and splice.tail_ "
        "(SuperLSS) and splice.exceedance_ (SuperGLM)"
    )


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
