"""Contract tests for the ``SuperLSS`` inference façade.

Every method under test is a delegation: what is asserted here is that it
reaches the right builder, on the right rows, with the weight in the right
slot, and returns that builder's payload.  Whether the statistics inside are
right is the business of the builders' own test files.
"""

from __future__ import annotations

import inspect
import json
import pickle
import warnings
from functools import partial

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import special

from tests.bound_predictor_fixtures import model_from_templates

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import superglm
from superglm import Categorical, Spline, SuperLSS
from superglm.distributional import Predictor
from superglm.distributional.checks.binned import BinnedCheck, BinnedCheck2D, binned_check
from superglm.distributional.checks.calibration import (
    ActualExpected,
    CalibrationPayload,
    actual_expected_check,
)
from superglm.distributional.checks.compare import Comparison, compare_models
from superglm.distributional.families.gamma import GammaLS
from superglm.distributional.families.gaussian import GaussianLS
from superglm.distributional.families.log_normal import LogNormalLS
from superglm.distributional.families.tweedie import TweedieLSS
from superglm.distributional.family import PriorWeightedVarianceFamily, VarianceFamily
from superglm.distributional.posterior import PosteriorDraws, posterior_bounds, posterior_predictive
from superglm.distributional.residuals import ResidualSet, compute_residuals
from superglm.distributional.surfaces import DensityFan, Portfolio, RiskCurves, Spread, portfolio
from superglm.distributional.terms import ParameterTermEffect, TermTest


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_review_training_defaults_own_positive_rows():
    from superglm._frame import as_eager_frame

    frame = pd.DataFrame({"x": np.r_[np.linspace(-1, 1, 30), 1e6]}, index=np.arange(31) + 70)
    original = frame.iloc[:30].copy()
    y = np.sin(frame["x"].to_numpy()) + np.random.default_rng(2).normal(0, 0.2, 31)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[Predictor("location", {"x": Spline("cr", k=4)}), Predictor("scale", {})],
    ).fit(frame, y, sample_weight=np.r_[np.ones(30), 0.0], lambdas={"location:x#wiggle": 1.0})
    retained = as_eager_frame(model._term_training_frame(None)).native
    pd.testing.assert_frame_equal(retained, original)
    frame.loc[:, "x"] = -999.0
    pd.testing.assert_frame_equal(as_eager_frame(model._term_training_frame(None)).native, original)
    effect = model.term_inference("location", "x")
    assert effect.x.max() <= 1.0
    explicit = original.assign(x=lambda df: df.x * 2)
    assert model._term_training_frame(explicit) is explicit


def test_review_mixed_categories_reach_surface_predictions():
    frame = pd.DataFrame({"g": np.array([1, "b"] * 20, dtype=object), "x": np.linspace(-1, 1, 40)})
    y = frame["x"].to_numpy() + np.random.default_rng(3).normal(0, 0.5, 40)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor("location", {"g": Categorical(), "x": Spline("cr", k=4)}),
            Predictor("scale", {}),
        ],
    ).fit(frame, y, lambdas={"location:x#wiggle": 1.0})
    swept = model.risk_curves({}, "g", n_draws=5)
    assert set(swept.levels) == {"1", "b"}
    assert np.all(np.isfinite(swept.values))
    referenced = model.density_fan({}, "x", n_points=4, n_y=30)
    assert referenced.reference["g"] == 1
    assert np.all(np.isfinite(referenced.density))


def test_review_surface_facades_align_call_time_weights_and_offsets(case):
    model, frame, _ = case
    X = frame.head(5).copy()
    X.iloc[3, X.columns.get_loc("x")] = np.nan
    weights = np.array([2.0, 3.0, 1.0, 0.0, 4.0])
    offset = np.array([0.1, 0.2, 0.3, np.nan, 0.4])
    kept = np.array([0, 1, 2, 4])
    full = model.parameter_spread(
        X, threshold=1, n_bins=2, sample_weight=weights, offsets={"location": offset}
    )
    retained = model.parameter_spread(
        X.iloc[kept],
        threshold=1,
        n_bins=2,
        sample_weight=weights[kept],
        offsets={"location": offset[kept]},
    )
    pd.testing.assert_frame_equal(full.identically_predicted, retained.identically_predicted)
    labels = np.array(["a", "a", "b", None, "b"], dtype=object)
    full_book = model.portfolio(
        X,
        sample_weight=weights,
        offsets={"location": offset},
        by=labels,
        n_draws=5,
        return_draws=True,
    )
    retained_book = model.portfolio(
        X.iloc[kept],
        sample_weight=weights[kept],
        offsets={"location": offset[kept]},
        by=labels[kept],
        n_draws=5,
        return_draws=True,
    )
    np.testing.assert_array_equal(full_book.total_draws, retained_book.total_draws)
    pd.testing.assert_frame_equal(full_book.by_segment, retained_book.by_segment)


@pytest.mark.parametrize("which", ["log", "crps"])
def test_review_compare_candidate_offsets(case, which):
    from superglm.distributional.checks.compare import murphy_diagram

    model, frame, y = case
    frame, y = frame.head(8).copy(), y[:8].copy()
    frame.iloc[2, frame.columns.get_loc("x")] = np.nan
    y[2] = np.nan
    weights = np.array([1, 1, 0, 1, 1, 1, 1, 1], dtype=float)
    a = {"location": np.full(8, 0.1)}
    b = {"location": np.full(8, 0.8)}
    a["location"][2] = b["location"][2] = np.nan
    result = model.compare(
        model,
        frame,
        y,
        which=which,
        sample_weight=weights,
        a_offsets=a,
        b_offsets=b,
        murphy_quantile=0.5,
    )
    a_score = model.scores(frame, y, which=(which,), sample_weight=weights, offsets=a)[which]
    b_score = model.scores(frame, y, which=(which,), sample_weight=weights, offsets=b)[which]
    assert result.overall["mean_diff"] == pytest.approx((a_score - b_score).mean())
    assert result.overall["mean_diff"] != 0
    kept = np.flatnonzero(weights)
    forecasts = [
        model.predict_parameters(frame.iloc[kept], offsets={"location": off["location"][kept]})[
            "location"
        ].to_numpy()
        for off in (a, b)
    ]
    expected_murphy = murphy_diagram(
        *forecasts, y[kept], level=0.5, thresholds=result.murphy.thresholds
    )
    np.testing.assert_array_equal(result.murphy.a, expected_murphy.a)
    np.testing.assert_array_equal(result.murphy.b, expected_murphy.b)
    with pytest.raises(ValueError, match="shared.*candidate|mix"):
        model.compare(model, frame, y, offsets=a, a_offsets=a)


def test_review_compare_different_candidate_predictor_names(weighted_fits):
    gaussian = weighted_fits["gaussian"][0]
    gamma, frame, y, _ = weighted_fits["gamma"]
    frame, y = frame.head(6), y[:6]
    a = {"location": np.full(6, 0.2)}
    b = {"mean": np.full(6, 0.4)}
    actual = compare_models(
        gaussian._require_fitted(), gamma._require_fitted(), frame, y, a_offsets=a, b_offsets=b
    )
    difference = (
        gaussian.scores(frame, y, offsets=a)["log"] - gamma.scores(frame, y, offsets=b)["log"]
    )
    assert actual.overall["mean_diff"] == pytest.approx(difference.mean())
    shifted = gaussian.compare(gamma, frame, y, b_offsets=b)
    assert shifted.overall["mean_diff"] != actual.overall["mean_diff"]


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def case():
    """A seeded Gaussian location-scale fit with a numeric and a level covariate."""
    rng = np.random.default_rng(20260903)
    n = 800
    x = rng.uniform(-1.0, 1.0, n)
    g = rng.choice(["a", "b", "c"], n)
    frame = pd.DataFrame({"x": x, "g": g})
    location = 0.6 * np.sin(2.4 * x) + np.where(g == "a", 0.3, np.where(g == "b", -0.2, 0.0))
    scale = np.exp(-1.0 + 0.5 * np.cos(1.8 * x))
    y = location + scale * rng.standard_normal(n)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor("location", {"x": Spline("cr", k=6), "g": Categorical()}),
            Predictor("scale", {"x": Spline("cr", k=5)}),
        ],
    ).fit_reml(frame, y)
    return model, frame, y


@pytest.fixture(scope="module")
def flat_model(case):
    """A comparison candidate with a constant scale."""
    _, frame, y = case
    return model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor("location", {"x": Spline("cr", k=6)}),
            Predictor("scale", {}),
        ],
    ).fit_reml(frame, y)


def _weighted_frame(rng, n):
    x = rng.uniform(-1.0, 1.0, n)
    return pd.DataFrame({"x": x}), x, rng.uniform(0.2, 1.0, n)


@pytest.fixture(scope="module")
def weighted_fits():
    """One prior-weighted fit per family that knows its closed-form variance."""
    rng = np.random.default_rng(4242)
    fits: dict[str, tuple] = {}

    frame, x, weights = _weighted_frame(rng, 240)
    mean = np.exp(0.5 + 0.4 * np.sin(2.0 * x))
    cv = np.exp(-0.6 + 0.2 * x)
    y = rng.gamma(weights / cv**2, mean * cv**2 / weights)
    fits["gamma"] = (
        model_from_templates(
            family=GammaLS(),
            predictors=[Predictor("mean", {"x": Spline("cr", k=5)}), Predictor("scale", {})],
        ).fit_reml(frame, y, weights),
        frame,
        y,
        weights,
    )

    location = 0.4 * np.sin(2.0 * x)
    sigma = np.exp(-0.5 + 0.3 * x)
    y = location + sigma / np.sqrt(weights) * rng.standard_normal(len(x))
    fits["gaussian"] = (
        model_from_templates(
            family=GaussianLS(),
            predictors=[Predictor("location", {"x": Spline("cr", k=5)}), Predictor("scale", {})],
        ).fit_reml(frame, y, weights),
        frame,
        y,
        weights,
    )

    power = 1.6
    mu = np.exp(0.3 + 0.4 * np.sin(2.0 * x))
    phi = 0.8
    rate = weights * mu ** (2.0 - power) / (phi * (2.0 - power))
    shape = (2.0 - power) / (power - 1.0)
    scale = phi * (power - 1.0) * mu ** (power - 1.0) / weights
    counts = rng.poisson(rate)
    y = np.where(counts > 0, rng.gamma(shape * np.maximum(counts, 1), scale), 0.0)
    fits["tweedie"] = (
        model_from_templates(
            family=TweedieLSS(),
            predictors=[
                Predictor("mean", {"x": Spline("cr", k=5)}),
                Predictor("dispersion", {}),
                Predictor("power", {}),
            ],
        ).fit_reml(frame, y, weights),
        frame,
        y,
        weights,
    )
    return fits


# --------------------------------------------------------------------------- #
# Residuals and checks
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("method", ["residuals", "scores", "calibration", "actual_expected"])
def test_the_fits_own_rows_read_without_its_weights_say_so(weighted_fits, method):
    """Pin that ``SuperLSS`` diagnostics warn when training rows omit fitted ``sample_weight``.

    Without the warning, prior-weighted rows are silently evaluated under unit-weight laws,
    distorting residual checks and interval coverage.
    """
    model, frame, y, weights = weighted_fits["gamma"]
    read = partial(
        getattr(model, method), **({"covariate": "x"} if method == "actual_expected" else {})
    )
    with pytest.warns(UserWarning, match="evaluated without the sample_weight it was fitted with"):
        read(frame, y)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*evaluated without the")
        read(frame, y, sample_weight=weights)
        read(frame[:100], y[:100])  # Other rows may well have weight 1.


@pytest.mark.parametrize("case", ["weights of zero", "class labels"])
def test_a_response_the_fit_holds_in_another_form_is_known_too(weighted_fits, case):
    """Pin that training-row matching handles zero-weight rows and ``MultinomialLSS`` class labels.

    Without matching retained positions and encoded class tables, omitting ``sample_weight`` on
    those training rows silently mis-scores the model.
    """
    _, frame, y, _ = weighted_fits["gaussian"]
    weights = np.where(np.arange(len(y)) < 3, 0.0, 1.0)
    model = SuperLSS(GaussianLS(), location=["x"])
    if case == "class labels":
        y, weights = np.where(y > np.median(y), "high", "low"), weights + 1.0
        family = superglm.MultinomialLSS(("low", "high"))
        model = SuperLSS(family, weight_semantics="frequency", high=["x"])
    model.fit(frame, y, weights)
    with pytest.warns(UserWarning, match="evaluated without the sample_weight it was fitted with"):
        model.scores(frame, y, which=("log",))


def test_an_unfitted_model_refuses_every_inference_method():
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[Predictor("location", {}), Predictor("scale", {})],
    )
    frame = pd.DataFrame({"x": [0.1, 0.2, 0.3]})
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict_parameters(frame)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.residuals(frame, np.zeros(3))
    with pytest.raises(RuntimeError, match="not fitted"):
        model.summary()


def test_residuals_return_the_builder_array(case):
    model, frame, y = case
    fitted = model._require_fitted()
    expected = compute_residuals(fitted, frame, y, seed=7)
    assert np.array_equal(model.residuals(frame, y, seed=7), expected.quantile)
    assert np.array_equal(model.residuals(frame, y, kind="pit", seed=7), expected.pit)
    payload = model.residual_set(frame, y, seed=7)
    assert isinstance(payload, ResidualSet)
    assert np.array_equal(payload.pit, expected.pit)


def test_check_accepts_a_column_name_or_an_array(case):
    model, frame, y = case
    named = model.check(frame, y, "x")
    assert isinstance(named, BinnedCheck)
    assert named.covariate == "x"
    given = model.check(frame, y, frame["x"].to_numpy(), name="x")
    assert np.array_equal(named.mean, given.mean)
    fitted = model._require_fitted()
    expected = binned_check(compute_residuals(fitted, frame, y), frame["x"].to_numpy(), name="x")
    assert np.array_equal(named.mean, expected.mean)


def test_check_2d_returns_the_two_dimensional_payload(case):
    model, frame, y = case
    payload = model.check_2d(frame, y, "x", frame["x"].to_numpy() ** 2, names=("x", "x squared"))
    assert isinstance(payload, BinnedCheck2D)
    assert int(payload.count.sum()) == len(frame)


def test_a_zero_weight_row_leaves_the_covariate_too(case):
    """A zero weight drops a row from the residuals, so the covariate is cut with it."""
    model, frame, y = case
    weights = np.ones(len(frame))
    weights[3] = 0.0
    checked = model.check(frame, y, "x", sample_weight=weights, n_bins=5, n_boot=8)
    assert int(checked.n.sum()) == len(frame) - 1
    pair = model.check_2d(
        frame, y, "x", frame["x"].to_numpy() ** 2, sample_weight=weights, n_bins=(4, 4)
    )
    assert int(pair.count.sum()) == len(frame) - 1
    figure = model.plot_diagnostics(frame, y, sample_weight=weights, n_sim=4)
    assert len(figure.axes) == 6
    worm = model.plot_data("worm", X=frame, y=y, covariate="x", sample_weight=weights)
    assert sum(panel["n"] for panel in worm["panels"]) == len(frame) - 1


def test_a_covariate_must_name_a_column_or_match_the_rows(case):
    model, frame, y = case
    with pytest.raises(ValueError, match="one value per row"):
        model.check(frame, y, np.zeros(3))
    with pytest.raises(ValueError, match="not a column of X"):
        model.check(frame, y, "nope")


def test_actual_expected_returns_the_ratio_table(case):
    model, frame, y = case
    table = model.actual_expected(frame, y, "x", n_bins=8)
    assert isinstance(table, ActualExpected)
    assert table.covariate == "x"
    assert len(table.ratio) == 8


def test_calibration_returns_the_four_tables(case):
    model, frame, y = case
    payload = model.calibration(frame, y, levels=(0.5, 0.9), quantile_grid=(0.1, 0.9))
    assert isinstance(payload, CalibrationPayload)
    assert set(payload.coverage["level"]) == {0.5, 0.9}


def test_scores_returns_one_column_per_score(case):
    model, frame, y = case
    table = model.scores(frame, y, which=("log", "crps"))
    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == ["log", "crps"]
    assert len(table) == len(frame)


def test_gamma_prior_crps_uses_cv_over_sqrt_weight_through_the_public_facade(weighted_fits):
    model, frame, y, weights = weighted_fits["gamma"]
    rows = frame.head(12)
    response = y[:12]
    law = weights[:12]
    theta = np.asarray(model.predict_parameters(rows), dtype=np.float64)
    mean = theta[:, 0]
    weighted_cv = theta[:, 1] / np.sqrt(law)
    shape = 1.0 / weighted_cv**2
    scale = mean * weighted_cv**2
    expected = (
        response * (2.0 * special.gammainc(shape, response / scale) - 1.0)
        - shape * scale * (2.0 * special.gammainc(shape + 1.0, response / scale) - 1.0)
        - scale / special.beta(0.5, shape)
    )

    closed = model.scores(
        rows,
        response,
        which=("crps",),
        sample_weight=law,
        method="closed",
    )["crps"].to_numpy()
    numeric = model.scores(
        rows,
        response,
        which=("crps",),
        sample_weight=law,
        method="numeric",
        n_nodes=64,
    )["crps"].to_numpy()

    assert np.allclose(closed, expected, rtol=1.0e-13, atol=1.0e-13)
    assert np.allclose(numeric, expected, rtol=1.0e-6, atol=1.0e-10)

    # A Gamma-specific cv / w mutation must not satisfy the independent law.
    mutated_cv = theta[:, 1] / law
    mutated_shape = 1.0 / mutated_cv**2
    mutated_scale = mean * mutated_cv**2
    mutated = (
        response * (2.0 * special.gammainc(mutated_shape, response / mutated_scale) - 1.0)
        - mutated_shape
        * mutated_scale
        * (2.0 * special.gammainc(mutated_shape + 1.0, response / mutated_scale) - 1.0)
        - mutated_scale / special.beta(0.5, mutated_shape)
    )
    assert not np.allclose(closed, mutated, rtol=1.0e-6, atol=1.0e-10)


def test_compare_scores_two_candidates(case, flat_model):
    model, frame, y = case
    payload = model.compare(flat_model, frame, y, which="log")
    assert isinstance(payload, Comparison)
    assert payload.overall["n"] == len(frame)


def test_compare_with_a_superglm_says_what_it_takes(case):
    """Passing a SuperGLM to SuperLSS.compare would fail with an opaque AttributeError instead of
    pointing the caller to superglm.compare."""
    model, frame, y = case
    glm = superglm.SuperGLM(family="gaussian", features={"x": superglm.Numeric()}).fit(frame, y)
    with pytest.raises(
        TypeError, match=r"two fitted SuperLSS models; got SuperGLM.*superglm\.compare"
    ):
        model.compare(glm, frame, y)
    assert superglm.compare(model, glm, frame, y, which="log").overall["n"] == len(frame)


def test_compare_explicitly_delegates_sample_weight(case, flat_model):
    """Dropping the named façade argument would hide this public contract."""
    model, frame, y = case
    weights = np.ones(len(frame))
    weights[17] = 0.0

    parameter = inspect.signature(SuperLSS.compare).parameters["sample_weight"]
    assert parameter.default is None
    actual = model.compare(flat_model, frame, y, which="log", sample_weight=weights)
    expected = compare_models(
        model._require_fitted(),
        flat_model._require_fitted(),
        frame,
        y,
        which="log",
        sample_weight=weights,
    )

    assert actual.overall == expected.overall
    assert actual.overall["n"] == len(frame) - 1


# --------------------------------------------------------------------------- #
# Term inference and summary
# --------------------------------------------------------------------------- #


def test_term_inference_uses_the_retained_training_frame(case):
    model, frame, _ = case
    effect = model.term_inference("scale", "x", n_points=40, n_sim=200)
    assert isinstance(effect, ParameterTermEffect)
    assert len(effect.effect) == 40
    assert effect.multiplier is not None
    outcome = model.term_test("location", "x")
    assert isinstance(outcome, TermTest)
    assert outcome.p_value < 1.0e-3


def test_summary_lists_every_intercept_and_term(case):
    model, frame, _ = case
    table = model.summary()
    assert list(table.columns) == [
        "parameter",
        "term",
        "edf",
        "lambda",
        "statistic",
        "rank",
        "p_value",
        "estimate",
        "se",
        "note",
    ]
    assert set(table["parameter"]) == {"location", "scale"}
    # No row is absorbed; a fit that stopped unconverged (this seeded fit ends
    # ``objective_rejected``) says so on every row instead of reading silent.
    if model.result_.converged:
        assert set(table["note"]) == {""}
    else:
        assert all(note.startswith("fit not converged: ") for note in table["note"])
    assert {"x", "g"} <= set(table["term"])


def test_a_restored_model_needs_the_training_frame(case):
    model, frame, _ = case
    restored = pickle.loads(pickle.dumps(model))
    with pytest.raises(RuntimeError, match="X_train"):
        restored.summary()
    with pytest.raises(RuntimeError, match="X_train"):
        restored.term_inference("location", "x")
    table = restored.summary(X_train=frame)
    assert table.equals(model.summary())


# --------------------------------------------------------------------------- #
# Posterior primitive and surfaces
# --------------------------------------------------------------------------- #


def test_posterior_methods_return_the_primitive_payloads(case):
    model, frame, _ = case
    draws = model.posterior_draws(64, seed=3)
    assert isinstance(draws, PosteriorDraws)
    assert draws.n_draws == 64
    bounds = model.posterior_bounds(frame.head(20), ("quantile", 0.9), n_draws=64, seed=3)
    assert list(bounds.columns) == ["estimate", "mean", "sd", "lower", "upper"]
    simulated = model.posterior_predictive(frame.head(20), 16, seed=3)
    assert simulated.shape == (16, 20)


def test_risk_curves_and_density_fan_sweep_a_covariate(case):
    model, frame, _ = case
    curves = model.risk_curves({"g": "a"}, "x", n_points=12, n_draws=64, quantiles=(0.5, 0.9))
    assert isinstance(curves, RiskCurves)
    assert curves.values.shape == (2, 12)
    fan = model.density_fan({"g": "a"}, "x", n_points=6, n_y=40)
    assert isinstance(fan, DensityFan)
    assert fan.density.shape == (6, 40)


def test_spread_and_portfolio_summarise_a_book(case):
    model, frame, y = case
    spread = model.parameter_spread(frame, threshold=float(np.quantile(y, 0.9)), n_bins=5)
    assert isinstance(spread, Spread)
    assert len(spread.identically_predicted) == 5
    book = model.portfolio(frame, n_draws=32, by="g", seed=5)
    assert isinstance(book, Portfolio)
    assert len(book.by_segment) == 3


# --------------------------------------------------------------------------- #
# Figures and payload dictionaries
# --------------------------------------------------------------------------- #


def test_plot_diagnostics_draws_the_six_panels(case):
    model, frame, y = case
    figure = model.plot_diagnostics(frame, y, n_sim=8)
    assert isinstance(figure, Figure)
    assert len(figure.axes) == 6


def test_plot_returns_one_figure_per_parameter(case):
    model, frame, _ = case
    single = model.plot(parameter="scale", n_sim=64)
    assert isinstance(single, Figure)
    every = model.plot(n_sim=64)
    assert set(every) == {"location", "scale"}
    assert all(isinstance(figure, Figure) for figure in every.values())
    named = model.plot(parameter="location", terms="x", n_sim=64)
    assert isinstance(named, Figure)


def test_plot_refuses_a_parameter_with_no_plottable_term(case, flat_model):
    _, frame, y = case
    with pytest.raises(ValueError, match="one-dimensional effect grid"):
        flat_model.plot(parameter="scale", n_sim=64)
    only_location = flat_model.plot(n_sim=64)
    assert set(only_location) == {"location"}
    flat = model_from_templates(
        family=GaussianLS(),
        predictors=[Predictor("location", {}), Predictor("scale", {})],
    ).fit_reml(frame, y)
    with pytest.raises(ValueError, match="no parameter has a term"):
        flat.plot()
    with pytest.raises(ValueError, match="among the terms asked for"):
        flat_model.plot(parameter="location", terms="nope", n_sim=64)


def _plot_data_arguments(frame, y, other):
    return {
        "qq": {"X": frame, "y": y, "n_sim": 8},
        "worm": {"X": frame, "y": y, "covariate": "x"},
        "pit": {"X": frame, "y": y},
        "binned": {"X": frame, "y": y, "covariate": "x", "n_boot": 16},
        "actual_expected": {"X": frame, "y": y, "covariate": "x", "n_bins": 6},
        "calibration": {"X": frame, "y": y, "levels": (0.9,), "quantile_grid": (0.5,)},
        "scores": {"X": frame, "y": y, "which": ("log",)},
        "comparison": {"other": other, "X": frame, "y": y},
        "term": {"parameter": "location", "term": "x", "n_points": 20, "n_sim": 64},
        "risk_curves": {
            "reference": {"g": "a"},
            "covariate": "x",
            "n_points": 6,
            "n_draws": 32,
            "quantiles": (0.9,),
        },
        "density_fan": {"reference": {"g": "a"}, "covariate": "x", "n_points": 4, "n_y": 20},
        "spread": {"X": frame, "threshold": float(np.quantile(y, 0.9)), "n_bins": 4},
        "portfolio": {"X": frame, "n_draws": 16},
    }


def test_plot_data_is_json_clean_for_every_kind(case, flat_model):
    model, frame, y = case
    arguments = _plot_data_arguments(frame, y, flat_model)
    for kind, keywords in arguments.items():
        payload = model.plot_data(kind, **keywords)
        assert json.loads(json.dumps(payload)) == payload, kind
    whole = model.plot_data("worm", X=frame, y=y)
    assert len(whole["panels"]) == 1 and whole["covariate"] is None
    records = model.plot_data("scores", X=frame, y=y, which=("log",))
    assert isinstance(records, list)
    assert len(records) == len(frame)


def test_plot_data_names_the_kinds_it_knows(case):
    model, frame, y = case
    with pytest.raises(ValueError, match="kind must be one of"):
        model.plot_data("nonsense", X=frame, y=y)


def test_the_plotting_package_exports_both_engines():
    """matplotlib names import with the base install; plotly names need the extra."""
    import superglm.plotting as plotting
    from superglm.plotting.distributional import plot_qq

    assert plotting.plot_qq is plot_qq
    assert "plot_diagnostics_figure" in plotting.__all__
    assert "plotly_diagnostics_figure" in dir(plotting)
    assert "plotly_diagnostics_figure" not in plotting.__all__
    with pytest.raises(AttributeError):
        plotting.plotly_nonsense


def test_plotly_engine_returns_a_plotly_figure(case):
    plotly = pytest.importorskip("plotly")
    import superglm.plotting as plotting

    assert plotting.plotly_diagnostics_figure.__name__ == "plotly_diagnostics_figure"
    model, frame, y = case
    figure = model.plot_diagnostics(frame, y, engine="plotly", n_sim=8)
    assert isinstance(figure, plotly.graph_objects.Figure)
    grid = model.plot(parameter="scale", engine="plotly", n_sim=64)
    assert isinstance(grid, plotly.graph_objects.Figure)


def test_an_unknown_engine_is_refused(case):
    model, frame, y = case
    with pytest.raises(ValueError, match="engine must be"):
        model.plot_diagnostics(frame, y, engine="ggplot")


# --------------------------------------------------------------------------- #
# Weights: which slot a sample weight reaches
# --------------------------------------------------------------------------- #


def test_a_prior_weight_reaches_the_row_law(weighted_fits):
    model, frame, _, weights = weighted_fits["gamma"]
    fitted = model._require_fitted()
    rows = frame.head(30)
    law = weights[:30]
    bounds = model.posterior_bounds(rows, ("quantile", 0.9), n_draws=32, seed=11, sample_weight=law)
    expected = posterior_bounds(fitted, rows, ("quantile", 0.9), n_draws=32, seed=11, weights=law)
    assert np.allclose(bounds["estimate"], expected["estimate"])
    assert not np.allclose(
        bounds["estimate"],
        posterior_bounds(fitted, rows, ("quantile", 0.9), n_draws=32, seed=11)["estimate"],
    )
    book = model.portfolio(frame, n_draws=16, seed=11, sample_weight=weights)
    assert np.isclose(
        book.total_mean,
        portfolio(fitted, frame, n_draws=16, seed=11, weights=weights).total_mean,
    )


def test_a_prior_weight_also_weighs_the_spread_table(weighted_fits):
    model, frame, y, weights = weighted_fits["gamma"]
    spread = model.parameter_spread(
        frame, threshold=float(np.quantile(y, 0.9)), n_bins=4, sample_weight=weights
    )
    unweighted = model.parameter_spread(frame, threshold=float(np.quantile(y, 0.9)), n_bins=4)
    assert not np.allclose(
        spread.identically_predicted["mean"], unweighted.identically_predicted["mean"]
    )


def test_a_frequency_weight_is_not_a_row_law(case):
    _, frame, y = case
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[Predictor("location", {"x": Spline("cr", k=5)}), Predictor("scale", {})],
        weight_semantics="frequency",
    ).fit_reml(frame, y)
    weights = np.full(len(frame), 2.0)
    with pytest.raises(ValueError, match="frequency"):
        model.posterior_predictive(frame.head(10), 4, sample_weight=weights[:10])
    with pytest.raises(ValueError, match="frequency"):
        model.portfolio(frame, n_draws=8, sample_weight=weights)


def test_an_aggregation_weight_reaches_the_table(weighted_fits):
    model, frame, y, weights = weighted_fits["gamma"]
    fitted = model._require_fitted()
    table = model.actual_expected(frame, y, "x", n_bins=5, sample_weight=weights)
    expected = actual_expected_check(
        fitted, frame, y, frame["x"].to_numpy(), name="x", n_bins=5, sample_weight=weights
    )
    assert np.allclose(table.expected, expected.expected)
    assert np.allclose(table.weight, expected.weight)


# --------------------------------------------------------------------------- #
# The family variance protocols
# --------------------------------------------------------------------------- #


def test_the_families_declare_the_variance_protocols():
    for family in (GaussianLS(), GammaLS(), TweedieLSS(), LogNormalLS()):
        assert isinstance(family, VarianceFamily), type(family).__name__
    for family in (GaussianLS(), GammaLS(), TweedieLSS()):
        assert isinstance(family, PriorWeightedVarianceFamily), type(family).__name__
    # LogNormalLS refuses non-unit prior weights outright, so it has no weighted
    # law to report a variance from.
    assert not isinstance(LogNormalLS(), PriorWeightedVarianceFamily)


def test_the_log_normal_variance_is_its_second_moment():
    """Both parametrisations report ``E[Y]^2 (exp(sigma^2) - 1)``."""
    theta = np.array([[2.0, 0.4], [5.0, 0.9]])
    mean_form = LogNormalLS().variance(theta)
    assert np.allclose(mean_form, theta[:, 0] ** 2 * (np.exp(theta[:, 1] ** 2) - 1.0))
    location = np.column_stack([np.log(theta[:, 0]) - 0.5 * theta[:, 1] ** 2, theta[:, 1]])
    assert np.allclose(LogNormalLS(parametrisation="location").variance(location), mean_form)


@pytest.mark.parametrize("name", ["gaussian", "gamma", "tweedie"])
def test_the_prior_weighted_variance_scales_the_unit_one(weighted_fits, name):
    model, frame, _, weights = weighted_fits[name]
    fitted = model._require_fitted()
    family = fitted.family
    theta = np.asarray(fitted.predict_parameters(frame), dtype=np.float64)
    assert np.allclose(
        family.variance_prior_weighted(theta, weights),
        np.asarray(family.variance(theta)) / weights,
        rtol=1.0e-12,
    )


@pytest.mark.parametrize(
    ("name", "n_rows", "n_draws"),
    [("gaussian", 24, 4000), ("gamma", 24, 4000), ("tweedie", 20, 1200)],
)
def test_the_prior_weighted_variance_matches_the_predictive_moment(
    weighted_fits, name, n_rows, n_draws
):
    model, frame, _, weights = weighted_fits[name]
    fitted = model._require_fitted()
    rows = frame.head(n_rows)
    law = weights[:n_rows]
    theta = np.asarray(fitted.predict_parameters(rows), dtype=np.float64)
    closed_form = np.asarray(fitted.family.variance_prior_weighted(theta, law), dtype=np.float64)
    simulated = posterior_predictive(
        fitted, rows, n_draws, parameter_uncertainty=False, seed=17, weights=law
    )
    ratio = np.var(simulated, axis=0, ddof=1) / closed_form
    error = float(np.std(ratio, ddof=1)) / np.sqrt(len(ratio))
    assert abs(float(ratio.mean()) - 1.0) < 4.0 * error


def test_actual_expected_reads_the_prior_weighted_variance(weighted_fits):
    model, frame, y, weights = weighted_fits["tweedie"]
    fitted = model._require_fitted()
    weighted = actual_expected_check(
        fitted, frame, y, frame["x"].to_numpy(), name="x", n_bins=5, sample_weight=weights
    )
    assert weighted.variance_law == "family_prior_weighted"
    assert np.all(np.isfinite(weighted.ratio_se))
    unit = actual_expected_check(fitted, frame, y, frame["x"].to_numpy(), name="x", n_bins=5)
    assert unit.variance_law == "family"
