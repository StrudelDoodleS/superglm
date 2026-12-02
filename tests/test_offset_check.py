"""The offset check: bands by offset, exact intervals, and the free slope (rows O1, O5, O6, O9).

Each number is checked against an independent reference: a pandas groupby on
the same ``score_bins`` codes, SciPy's chi-square quantiles for Garwood's
limits, statsmodels' ``GLM(..., offset=log mu_hat, var_weights=w)`` with
``cov_type="HC0"`` for the GLM slope, and SciPy ``minimize`` of the gamma
log-density for a SuperLSS parameter's slope.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

import superglm as sg
from superglm._utils import score_bins
from superglm.export.rating_tables import OffsetRelationError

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
# The Garwood helper
# --------------------------------------------------------------------------- #


def test_garwood_interval_is_the_chi_square_form():
    actual = np.array([0.0, 1.0, 7.0, 123.5])
    lower, upper = sg.stats.garwood_interval(actual, 0.01)
    expected_lower = np.where(actual > 0, stats.chi2.ppf(0.005, 2 * actual) / 2, 0.0)
    expected_upper = stats.chi2.ppf(0.995, 2 * actual + 2) / 2
    np.testing.assert_allclose(lower, expected_lower, rtol=4 * U, atol=0)
    np.testing.assert_allclose(upper, expected_upper, rtol=4 * U, atol=0)


def test_garwood_interval_refuses_a_negative_count():
    with pytest.raises(ValueError, match="nonnegative"):
        sg.stats.garwood_interval([-1.0], 0.05)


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
        method="BFGS",
        options={"gtol": 1e-9},
    )
    assert check.slope == pytest.approx(1 + result.x[1], rel=1e-6, abs=0)
    assert check.level_shift == pytest.approx(result.x[0], rel=1e-6, abs=0)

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
