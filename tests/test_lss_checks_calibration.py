"""Contract tests for binned residual checks, actual-versus-expected and calibration.

The fits here are small simulated ones; the assertions are about the statistical
contract each payload states -- a band that contains the truth on a correct
model and excludes it on a wrong one, a grouped mean that is a ratio of sums,
and a table that agrees with the literally replicated rows under frequency
weights.
"""

from __future__ import annotations

import json
import math
import tracemalloc
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from scipy import special, stats

from superglm import Categorical, Spline, SuperLSS
from superglm._frame import as_eager_frame
from superglm.distributional import Predictor, posterior
from superglm.distributional.checks.binned import (
    BinnedCheck,
    BinnedCheck2D,
    _covariate_bins,
    binned_check,
    binned_check_2d,
)
from superglm.distributional.checks.calibration import (
    ActualExpected,
    CalibrationPayload,
    ReliabilityCurve,
    VarianceFamily,
    actual_expected_check,
    calibration_payload,
    reliability_curve,
)
from superglm.distributional.families.gamma import GammaLS
from superglm.distributional.families.gaussian import GaussianLS
from superglm.distributional.families.tweedie import TweedieLSS
from superglm.distributional.model import (
    DenseDistributionalModel,
    fit_dense_distributional,
)
from superglm.distributional.residuals import ResidualSet, _sample_residuals, compute_residuals
from superglm.distributional.results.solver import DenseSolverConfig
from superglm.distributional.weights import WeightContract
from tests._beta_tail_oracle import mp
from tests.bound_predictor_fixtures import model_from_templates

# --------------------------------------------------------------------------- #
# Simulated data and fits
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_review_actual_expected_retained_response_guard_preserved(gaussian_case, bad):
    fitted, frame, response = gaussian_case
    frame = frame.head(12)
    response = response[:12].copy()
    response[0] = bad
    groups = np.full(12, "all")
    with pytest.raises(ValueError, match="retained.*finite"):
        actual_expected_check(fitted, frame, response, groups, name="group")
    weights = np.ones(12)
    weights[0] = 0.0
    excluded = actual_expected_check(
        fitted, frame, response, groups, name="group", sample_weight=weights
    )
    retained = actual_expected_check(fitted, frame.iloc[1:], response[1:], groups[1:], name="group")
    np.testing.assert_array_equal(excluded.actual, retained.actual)
    np.testing.assert_array_equal(excluded.expected, retained.expected)
    assert np.all(np.isfinite(excluded.actual))
    assert np.all(np.isfinite(excluded.expected))


def _gaussian_sample(n: int = 1500, seed: int = 20260903) -> tuple[pd.DataFrame, NDArray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n)
    g = rng.choice(["a", "b", "c"], n)
    location = 0.6 * np.sin(2.4 * x) + np.where(g == "a", 0.3, np.where(g == "b", -0.2, 0.0))
    scale = np.exp(-1.0 + 0.9 * np.cos(1.8 * x))
    return pd.DataFrame({"x": x, "g": g}), location + scale * rng.standard_normal(n)


def _gamma_sample(n: int = 1200, seed: int = 20260904) -> tuple[pd.DataFrame, NDArray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    mean = np.exp(1.0 + 0.8 * np.sin(3.0 * x))
    cv = np.exp(-0.5 + 0.3 * x)
    shape = 1.0 / (cv * cv)
    return pd.DataFrame({"x": x}), rng.gamma(shape, mean / shape)


def _burn_cost_sample(n: int = 1500, seed: int = 20260905) -> tuple[pd.DataFrame, NDArray, NDArray]:
    """Compound Poisson-gamma rows with exposure weights, drawn without the engine."""
    rng = np.random.default_rng(seed)
    first = rng.uniform(-1.0, 1.0, n)
    second = rng.uniform(-1.0, 1.0, n)
    weights = rng.uniform(0.2, 1.0, n)
    mean = np.exp(0.4 + 0.5 * np.sin(np.pi * first))
    dispersion = np.exp(-0.2 + 0.3 * second)
    power = np.full(n, 1.5)
    tail_index, jump_index = 2.0 - power, power - 1.0
    rate = weights * mean**tail_index / (dispersion * tail_index)
    jump_scale = dispersion * jump_index * mean**jump_index / weights
    counts = rng.poisson(rate)
    response = np.zeros(n, dtype=np.float64)
    claimed = counts > 0
    response[claimed] = rng.gamma(
        (tail_index / jump_index)[claimed] * counts[claimed], jump_scale[claimed]
    )
    return pd.DataFrame({"first": first, "second": second}), response, weights


@pytest.fixture(scope="module")
def gaussian_case() -> tuple[DenseDistributionalModel, pd.DataFrame, NDArray]:
    X, y = _gaussian_sample()
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor("location", {"x": Spline("cr", k=8), "g": Categorical()}),
            Predictor("scale", {"x": Spline("cr", k=6)}),
        ],
    ).fit_reml(X, y)
    return model._require_fitted(), X, y


@pytest.fixture(scope="module")
def missing_effect_case() -> tuple[DenseDistributionalModel, pd.DataFrame, NDArray]:
    """The same data with ``x`` left out of the location predictor."""
    X, y = _gaussian_sample()
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor("location", {"g": Categorical()}),
            Predictor("scale", {"x": Spline("cr", k=6)}),
        ],
    ).fit_reml(X, y)
    return model._require_fitted(), X, y


@pytest.fixture(scope="module")
def constant_scale_case() -> tuple[DenseDistributionalModel, pd.DataFrame, NDArray]:
    """The same data with a constant scale, so the second moment is wrong by region."""
    X, y = _gaussian_sample()
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor("location", {"x": Spline("cr", k=8), "g": Categorical()}),
            Predictor("scale", {}),
        ],
    ).fit_reml(X, y)
    return model._require_fitted(), X, y


@pytest.fixture(scope="module")
def gamma_case() -> tuple[DenseDistributionalModel, pd.DataFrame, NDArray]:
    X, y = _gamma_sample()
    model = model_from_templates(
        family=GammaLS(),
        predictors=[
            Predictor("mean", {"x": Spline("cr", k=8)}),
            Predictor("scale", {"x": Spline("cr", k=5)}),
        ],
    ).fit_reml(X, y)
    return model._require_fitted(), X, y


@pytest.fixture(scope="module")
def burn_cost_case() -> tuple[DenseDistributionalModel, pd.DataFrame, NDArray, NDArray]:
    frame, response, weights = _burn_cost_sample()
    model = fit_dense_distributional(
        frame,
        response,
        family=TweedieLSS(),
        predictors=(
            Predictor("mean", {"first": Spline(kind="cr", n_knots=6)}),
            Predictor("dispersion", {"second": Spline(kind="cr", n_knots=5)}),
            Predictor("power", {}),
        ),
        weight_contract=WeightContract("prior"),
        sample_weight=weights,
        config=DenseSolverConfig(coefficient_curvature="observed", tolerance=1.0e-8),
        lambdas={"mean:first#wiggle": 1.0, "dispersion:second#wiggle": 1.0},
        discrete=False,
        chunk_size=None,
    )
    return model, frame, response, weights


@pytest.fixture(scope="module")
def gaussian_residuals(
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> ResidualSet:
    fitted, X, y = gaussian_case
    return compute_residuals(fitted, X, y)


def _residual_set(
    values: NDArray,
    *,
    weights: NDArray | None = None,
    semantics: str = "prior",
) -> ResidualSet:
    """A residual payload built straight from quantile residuals, for the edge cases."""
    quantile = np.asarray(values, dtype=np.float64)
    rows = len(quantile)
    return ResidualSet(
        pit=stats.norm.cdf(quantile),
        quantile=quantile,
        theta=np.column_stack([np.zeros(rows), np.ones(rows)]),
        eta=np.column_stack([np.zeros(rows), np.zeros(rows)]),
        y=quantile,
        weights=np.ones(rows) if weights is None else np.asarray(weights, dtype=np.float64),
        prior_weights=np.ones(rows),
        clipped_rows=0,
        randomised_rows=0,
        weight_semantics=semantics,
    )


def _assert_json_leaves(payload: object) -> None:
    """Every leaf of a payload's JSON is a float, int, bool, str or None."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            assert isinstance(key, str)
            _assert_json_leaves(value)
        return
    if isinstance(payload, list):
        for value in payload:
            _assert_json_leaves(value)
        return
    assert payload is None or type(payload) in (float, int, bool, str), repr(payload)
    assert not (isinstance(payload, float) and math.isnan(payload))


# --------------------------------------------------------------------------- #
# Binned residual checks
# --------------------------------------------------------------------------- #


def test_binned_bands_contain_the_null_moments_on_the_true_model(
    gaussian_residuals: ResidualSet,
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    _fitted, X, _y = gaussian_case
    check = binned_check(gaussian_residuals, X["x"].to_numpy(), name="x", n_bins=20)

    assert isinstance(check, BinnedCheck)
    assert check.kind == "binned"
    assert check.schema_version == 1
    assert check.levels is None
    assert check.edges is not None
    assert len(check.edges) == 21
    assert len(check.centers) == 20
    assert int(check.n.sum()) == gaussian_residuals.n_rows
    assert np.all(check.mean_lower <= check.mean) and np.all(check.mean <= check.mean_upper)

    # The bands are pointwise, so a correct model still puts a bin or three of
    # twenty outside one of them; what a broken moment would give is far worse.
    contains_zero = (check.mean_lower <= 0.0) & (check.mean_upper >= 0.0)
    contains_one = (check.sd_lower <= 1.0) & (check.sd_upper >= 1.0)
    assert contains_zero.mean() >= 0.9
    assert contains_one.mean() >= 0.8


def test_binned_mean_flags_a_missing_covariate_effect(
    missing_effect_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    fitted, X, y = missing_effect_case
    residuals = compute_residuals(fitted, X, y)
    check = binned_check(residuals, X["x"].to_numpy(), name="x", n_bins=20)

    excludes_zero = (check.mean_lower > 0.0) | (check.mean_upper < 0.0)
    assert excludes_zero.mean() >= 0.3


def test_binned_sd_flags_a_constant_scale_misfit(
    constant_scale_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    fitted, X, y = constant_scale_case
    residuals = compute_residuals(fitted, X, y)
    check = binned_check(residuals, X["x"].to_numpy(), name="x", n_bins=20)

    excludes_one = (check.sd_lower > 1.0) | (check.sd_upper < 1.0)
    assert excludes_one.mean() >= 0.3
    assert np.all(np.isfinite(check.skew))


def test_binned_check_on_a_categorical_covariate_uses_one_bin_per_level(
    gaussian_residuals: ResidualSet,
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    _fitted, X, _y = gaussian_case
    check = binned_check(gaussian_residuals, X["g"].to_numpy(), name="g", n_bins=20)

    assert check.edges is None
    assert check.levels == ("a", "b", "c")
    assert np.array_equal(check.centers, np.arange(3.0))
    assert int(check.n.sum()) == gaussian_residuals.n_rows


def test_binned_check_reports_nan_moments_in_a_bin_below_three_rows() -> None:
    residuals = _residual_set(np.array([-1.0, -0.5, 0.0, 0.5, 1.0]))
    check = binned_check(residuals, np.arange(5.0), name="index", n_bins=2, n_boot=20)

    assert np.array_equal(check.n, np.array([2, 3]))
    assert np.isnan(check.mean[0]) and np.isnan(check.sd[0]) and np.isnan(check.skew[0])
    assert np.isnan(check.mean_lower[0]) and np.isnan(check.skew_upper[0])
    assert np.isfinite(check.mean[1]) and np.isfinite(check.sd[1]) and np.isfinite(check.skew[1])


def test_binned_check_expands_frequency_weights() -> None:
    values = np.linspace(-2.0, 2.0, 12)
    covariate = np.arange(12.0)
    counts = np.array([1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3], dtype=np.float64)
    weighted = binned_check(
        _residual_set(values, weights=counts, semantics="frequency"),
        covariate,
        name="index",
        n_bins=3,
        n_boot=25,
    )
    index = np.repeat(np.arange(12), counts.astype(int))
    replicated = binned_check(
        _residual_set(values[index]),
        covariate[index],
        name="index",
        n_bins=3,
        n_boot=25,
    )

    assert int(weighted.n.sum()) == int(counts.sum())
    assert np.array_equal(weighted.n, replicated.n)
    assert np.array_equal(weighted.mean, replicated.mean)
    assert np.array_equal(weighted.sd_lower, replicated.sd_lower)
    assert np.array_equal(weighted.skew_upper, replicated.skew_upper)


def test_binned_check_handles_a_constant_covariate(gaussian_residuals: ResidualSet) -> None:
    check = binned_check(
        gaussian_residuals,
        np.full(gaussian_residuals.n_rows, 3.0),
        name="constant",
        n_bins=8,
        n_boot=20,
    )

    assert len(check.centers) == 1
    assert int(check.n[0]) == gaussian_residuals.n_rows
    assert check.edges is not None and np.array_equal(check.edges, np.array([3.0, 3.0]))


def test_binned_check_2d_counts_sum_to_the_rows_and_empty_cells_are_nan(
    gaussian_residuals: ResidualSet,
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    _fitted, X, _y = gaussian_case
    x = X["x"].to_numpy()
    check = binned_check_2d(
        gaussian_residuals, x, gaussian_residuals.theta[:, 1], names=("x", "scale")
    )

    assert isinstance(check, BinnedCheck2D)
    assert check.kind == "binned2d"
    assert check.mean.shape == (12, 12)
    assert check.count.shape == (12, 12)
    assert int(check.count.sum()) == gaussian_residuals.n_rows
    assert np.all(np.isnan(check.mean[check.count == 0]))
    assert np.all(np.isfinite(check.mean[check.count > 0]))
    assert check.count.sum() > 0 and np.any(check.count == 0)


def test_covariate_bins_refuses_a_shapeless_covariate() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        _covariate_bins(np.zeros((2, 2)), 2)
    with pytest.raises(ValueError, match="one-dimensional"):
        _covariate_bins(np.zeros(0), 2)


def test_binned_check_validates_its_inputs(gaussian_residuals: ResidualSet) -> None:
    covariate = np.zeros(gaussian_residuals.n_rows)
    with pytest.raises(TypeError, match="ResidualSet"):
        binned_check(object(), covariate, name="x")
    with pytest.raises(ValueError, match="one value per residual row"):
        binned_check(gaussian_residuals, covariate[:-1], name="x")
    with pytest.raises(ValueError, match="at least one bin"):
        binned_check(gaussian_residuals, covariate, name="x", n_bins=0)
    with pytest.raises(ValueError, match="at least one resample"):
        binned_check(gaussian_residuals, covariate, name="x", n_boot=0)
    with pytest.raises(ValueError, match="finite"):
        binned_check(
            gaussian_residuals,
            np.where(np.arange(gaussian_residuals.n_rows) == 0, np.inf, 1.0),
            name="x",
        )
    labels = np.array(["a", "b", None], dtype=object)
    check = binned_check(_residual_set(np.array([0.1, 0.2, 0.3])), labels, name="g")
    assert list(check.levels) == ["a", "b", "(missing)"]


def test_binned_payloads_round_trip_through_json(
    gaussian_residuals: ResidualSet,
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    _fitted, X, _y = gaussian_case
    numeric = binned_check(gaussian_residuals, X["x"].to_numpy(), name="x", n_boot=20)
    levels = binned_check(gaussian_residuals, X["g"].to_numpy(), name="g", n_boot=20)
    two_d = binned_check_2d(
        gaussian_residuals, X["x"].to_numpy(), gaussian_residuals.theta[:, 0], names=("x", "loc")
    )

    for payload in (numeric, levels, two_d):
        encoded = payload.to_json()
        _assert_json_leaves(encoded)
        assert json.loads(json.dumps(encoded)) == encoded
    assert numeric.to_json()["levels"] is None
    assert levels.to_json()["edges"] is None
    assert levels.to_json()["levels"] == ["a", "b", "c"]


# --------------------------------------------------------------------------- #
# Stub fits for the exact actual-versus-expected arithmetic
# --------------------------------------------------------------------------- #


class _MeanOnlyFamily:
    """A family with a mean and nothing else: the minimum the table needs."""

    @property
    def default_prediction_name(self) -> str:
        return "mean"

    def default_prediction(self, theta: NDArray) -> NDArray:
        return np.asarray(theta, dtype=np.float64)[:, 0]


class _MeanVarianceFamily(_MeanOnlyFamily):
    """The same family with a closed-form predictive variance."""

    def variance(self, theta: NDArray) -> NDArray:
        return np.asarray(theta, dtype=np.float64)[:, 1]


class _NormalLikeFamily(_MeanOnlyFamily):
    """A family with a distribution function but no weighted law and no variance."""

    def cdf(self, y: NDArray, theta: NDArray) -> NDArray:
        values = np.asarray(theta, dtype=np.float64)
        return stats.norm.cdf(y, values[:, 0], np.sqrt(values[:, 1]))

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray:
        values = np.asarray(theta, dtype=np.float64)
        return stats.norm.ppf(p, values[:, 0], np.sqrt(values[:, 1]))


class _WeightedNormalLikeFamily(_NormalLikeFamily):
    """A family with a prior-weighted law but no closed-form weighted variance."""

    def cdf_prior_weighted(self, y: NDArray, theta: NDArray, weights: NDArray) -> NDArray:
        values = np.asarray(theta, dtype=np.float64)
        return stats.norm.cdf(y, values[:, 0], np.sqrt(values[:, 1] / weights))

    def quantile_prior_weighted(self, p: NDArray, theta: NDArray, weights: NDArray) -> NDArray:
        values = np.asarray(theta, dtype=np.float64)
        return stats.norm.ppf(p, values[:, 0], np.sqrt(values[:, 1] / weights))


class _NoPredictionFamily:
    """A family that names no default prediction."""


class _StubFitted:
    """The fitted-model interface used by calibration and residual checks."""

    def __init__(self, family: Any, semantics: str = "prior") -> None:
        self.family = family
        self.layout = SimpleNamespace(
            predictors=(SimpleNamespace(name="mu"), SimpleNamespace(name="var"))
        )
        self.fit_state = SimpleNamespace(
            weight_contract=WeightContract(semantics),
            predictor_templates=self.layout.predictors,
        )
        self.prediction_coefficients = None

    def _predict_eta_resolved(self, coefficients, X, offsets):
        return self.predict_parameters(X, offsets=offsets)

    def predict_eta(self, X: Any, offsets: Any = None) -> NDArray:
        return self.predict_parameters(X, offsets=offsets)

    def _predicted_parameters(self, X: Any, offsets: Any = None, *, warn: bool = True):
        theta = self.predict_parameters(X, offsets=offsets)
        return theta, np.zeros(theta.shape, dtype=bool)

    @staticmethod
    def parameters_from_eta(eta):
        return eta

    def predict_parameters(self, X: Any, offsets: Any = None) -> NDArray:
        frame = as_eager_frame(X)
        return np.column_stack(
            [
                frame.column_array("mu", dtype=np.float64),
                frame.column_array("var", dtype=np.float64),
            ]
        )


class _HeavyTailFitted(_StubFitted):
    def predict_parameters(self, X, offsets=None):
        frame = as_eager_frame(X)
        return np.column_stack(
            [frame.column_array(p.name, dtype=np.float64) for p in self.family.parameters]
        )


def _heavy_tail_case(kind, tail):
    from superglm.distributional.families.generalized_gamma import GeneralizedGammaLSS
    from superglm.distributional.families.generalized_pareto import GeneralizedParetoLSS

    if kind == "pareto":
        family = GeneralizedParetoLSS()
        theta = [[1.0, tail]]
    else:
        family = GeneralizedGammaLSS(parametrisation=kind)
        theta = [[2.0 if kind == "mean" else 0.0, tail, -1.0]]
    frame = pd.DataFrame(theta, columns=[p.name for p in family.parameters])
    return _HeavyTailFitted(family, "frequency"), frame


@pytest.mark.parametrize("kind", ["pareto", "mean", "location"])
@pytest.mark.parametrize("tail", [0.5, 0.75])
def test_heavy_tail_actual_expected_refuses_infinite_variance(kind, tail):
    fitted, frame = _heavy_tail_case(kind, tail)
    assert np.all(np.isfinite(fitted.family.default_prediction(frame.to_numpy())))
    # On the unfixed implementation this is a finite Monte Carlo SE, despite
    # a divergent population second moment. Include its value in RED output.
    try:
        result = actual_expected_check(fitted, frame, np.ones(1), np.array(["a"]), name="a")
    except ValueError as error:
        assert "finite" in str(error) and "variance" in str(error)
    else:
        pytest.fail(f"infinite population variance returned ratio_se={result.ratio_se!r}")


@pytest.mark.parametrize("kind", ["pareto", "mean", "location"])
def test_heavy_tail_analytic_variance_selects_rows_and_replicates(kind):
    fitted, frame = _heavy_tail_case(kind, 0.25)
    _, divergent = _heavy_tail_case(kind, 0.75)
    combined = pd.concat([frame, divergent], ignore_index=True)
    selected = actual_expected_check(
        fitted,
        combined,
        np.ones(2),
        np.array(["a", "a"]),
        name="a",
        sample_weight=np.array([3.0, 0.0]),
        n_draws=1,
    )
    repeated = actual_expected_check(
        fitted,
        pd.concat([frame] * 3),
        np.ones(3),
        np.array(["a"] * 3),
        name="a",
        n_draws=1,
    )
    assert selected.variance_law == repeated.variance_law == "family"
    assert selected.ratio_se == pytest.approx(repeated.ratio_se)
    assert np.all(np.isfinite(selected.ratio_se))


@pytest.mark.parametrize("variance", [-1.0, np.nan, np.inf])
def test_actual_expected_requires_finite_nonnegative_row_variance(variance):
    frame = pd.DataFrame({"mu": [1.0], "var": [variance]})
    with pytest.raises(ValueError, match="finite.*variance"):
        actual_expected_check(
            _StubFitted(_MeanVarianceFamily()), frame, np.ones(1), np.array(["a"]), name="a"
        )


def test_actual_expected_refuses_aggregate_variance_overflow_and_preserves_zero():
    frame = pd.DataFrame({"mu": [1.0, 1.0], "var": [1e308, 1e308]})
    with pytest.raises(ValueError, match="finite.*variance"):
        actual_expected_check(
            _StubFitted(_MeanVarianceFamily()), frame, np.ones(2), np.array(["a", "a"]), name="a"
        )
    frame["var"] = 0.0
    result = actual_expected_check(
        _StubFitted(_MeanVarianceFamily()), frame, np.ones(2), np.array(["a", "a"]), name="a"
    )
    assert result.ratio_se[0] == 0.0


@pytest.mark.parametrize("variance,expected", [(0.0, 0.0), (1e-300, 1e-150)])
def test_actual_expected_large_prior_weights_preserve_representable_variance(variance, expected):
    frame = pd.DataFrame({"mu": [1.0], "var": [variance]})
    result = actual_expected_check(
        _StubFitted(_MeanVarianceFamily()),
        frame,
        np.ones(1),
        np.array(["a"]),
        name="a",
        sample_weight=np.array([1e200]),
    )
    assert result.ratio_se[0] == pytest.approx(expected, rel=1e-13, abs=0)


@pytest.mark.parametrize("kind", ["gaussian", "gamma", "tweedie"])
def test_actual_expected_real_prior_variance_precedence(kind):
    family = {"gaussian": GaussianLS(), "gamma": GammaLS(), "tweedie": TweedieLSS()}[kind]
    # Gaussian: sigma²/w; Gamma: mean² sigma²/w; Tweedie: phi mean**p/w.
    theta, unit_variance = {
        "gaussian": ([2.0, 3.0], 9.0),
        "gamma": ([2.0, 3.0], 36.0),
        "tweedie": ([2.0, 3.0, 1.5], 3.0 * 2.0**1.5),
    }[kind]
    frame = pd.DataFrame([theta], columns=[p.name for p in family.parameters])
    result = actual_expected_check(
        _HeavyTailFitted(family),
        frame,
        np.ones(1),
        np.array(["a"]),
        name="a",
        sample_weight=np.array([4.0]),
        n_draws=1,
    )
    assert result.variance_law == "family_prior_weighted"
    assert result.ratio_se[0] == pytest.approx(np.sqrt(4 * unit_variance) / 8)


def test_actual_expected_is_the_ratio_of_weighted_totals() -> None:
    """Two rows in one bin: 14 over 4, not the mean of 2 and 4/3."""
    frame = pd.DataFrame({"mu": [1.0, 1.0], "var": [1.0, 1.0], "band": ["one", "one"]})
    response = np.array([2.0, 4.0])
    check = actual_expected_check(
        _StubFitted(_MeanVarianceFamily()),
        frame,
        response,
        frame["band"].to_numpy(),
        name="band",
        sample_weight=np.array([1.0, 3.0]),
    )

    assert isinstance(check, ActualExpected)
    assert check.kind == "actual_expected"
    assert check.levels == ("one",)
    assert check.weight == pytest.approx([4.0])
    assert check.actual == pytest.approx([14.0])
    assert check.expected == pytest.approx([4.0])
    assert check.ratio == pytest.approx([3.5])
    assert check.ratio_se == pytest.approx([math.sqrt(1.0 + 9.0) / 4.0])
    # A prior weight belongs inside the row's law, and this family cannot say
    # what its weighted variance is; the payload says which law it read.
    assert check.variance_law == "family_unit_law"


def test_actual_expected_frequency_weights_match_the_replicated_rows() -> None:
    rng = np.random.default_rng(11)
    rows = 24
    frame = pd.DataFrame(
        {
            "mu": rng.uniform(1.0, 3.0, rows),
            "var": rng.uniform(0.5, 2.0, rows),
            "band": rng.choice(["low", "high"], rows),
        }
    )
    response = rng.uniform(0.5, 5.0, rows)
    counts = rng.integers(1, 4, rows).astype(np.float64)
    fitted = _StubFitted(_MeanVarianceFamily(), semantics="frequency")

    weighted = actual_expected_check(
        fitted, frame, response, frame["band"].to_numpy(), name="band", sample_weight=counts
    )
    index = np.repeat(np.arange(rows), counts.astype(int))
    replicated = actual_expected_check(
        fitted,
        frame.iloc[index].reset_index(drop=True),
        response[index],
        frame["band"].to_numpy()[index],
        name="band",
    )

    assert weighted.levels == replicated.levels
    assert weighted.weight == pytest.approx(replicated.weight)
    assert weighted.actual == pytest.approx(replicated.actual)
    assert weighted.expected == pytest.approx(replicated.expected)
    assert weighted.ratio == pytest.approx(replicated.ratio)
    assert weighted.ratio_se == pytest.approx(replicated.ratio_se)
    assert weighted.variance_law == replicated.variance_law == "family"


def test_actual_expected_refuses_a_family_without_a_default_prediction() -> None:
    frame = pd.DataFrame({"mu": [1.0], "var": [1.0]})
    with pytest.raises(NotImplementedError, match="default prediction"):
        actual_expected_check(
            _StubFitted(_NoPredictionFamily()),
            frame,
            np.array([1.0]),
            np.array([0.0]),
            name="z",
        )


def test_actual_expected_validates_the_covariate_length() -> None:
    frame = pd.DataFrame({"mu": [1.0, 2.0], "var": [1.0, 1.0]})
    with pytest.raises(ValueError, match="one value per row"):
        actual_expected_check(
            _StubFitted(_MeanVarianceFamily()),
            frame,
            np.array([1.0, 2.0]),
            np.array([0.0]),
            name="z",
        )


def test_actual_expected_says_when_it_read_the_unit_law_under_prior_weights() -> None:
    """No weighted law and no closed-form variance: the payload names the fallback."""
    rng = np.random.default_rng(4)
    rows = 40
    frame = pd.DataFrame({"mu": rng.uniform(2.0, 4.0, rows), "var": rng.uniform(0.5, 1.5, rows)})
    response = frame["mu"].to_numpy() + 0.2 * rng.standard_normal(rows)
    check = actual_expected_check(
        _StubFitted(_NormalLikeFamily()),
        frame,
        response,
        np.arange(float(rows)),
        name="index",
        sample_weight=rng.uniform(0.5, 2.0, rows),
        n_bins=2,
        n_draws=64,
        seed=3,
    )

    assert check.variance_law == "unit_law_draws"
    assert np.all(check.ratio_se > 0.0)
    assert int(check.n.sum()) == rows


def test_actual_expected_simulates_when_the_family_has_no_closed_form_variance() -> None:
    """Both simulated laws: the unit one at unit weight, the weighted one under weights."""
    rng = np.random.default_rng(9)
    rows = 40
    frame = pd.DataFrame({"mu": rng.uniform(2.0, 4.0, rows), "var": rng.uniform(0.5, 1.5, rows)})
    response = frame["mu"].to_numpy() + 0.2 * rng.standard_normal(rows)
    covariate = np.arange(float(rows))

    unit = actual_expected_check(
        _StubFitted(_NormalLikeFamily()),
        frame,
        response,
        covariate,
        name="index",
        n_bins=2,
        n_draws=64,
        seed=3,
    )
    weighted = actual_expected_check(
        _StubFitted(_WeightedNormalLikeFamily()),
        frame,
        response,
        covariate,
        name="index",
        sample_weight=rng.uniform(0.5, 2.0, rows),
        n_bins=2,
        n_draws=64,
        seed=3,
    )

    assert unit.variance_law == "draws"
    assert weighted.variance_law == "prior_weighted_draws"
    assert np.all(unit.ratio_se > 0.0) and np.all(weighted.ratio_se > 0.0)


def test_simulated_variance_requires_two_draws_but_analytic_does_not():
    X = pd.DataFrame({"mu": [2.0, 3.0, 4.0], "var": [1.0, 1.0, 1.0]})
    for family in (_NormalLikeFamily(), _WeightedNormalLikeFamily()):
        with pytest.raises(ValueError, match="n_draws.*at least two"):
            actual_expected_check(
                _StubFitted(family),
                X,
                X.mu.to_numpy(),
                np.arange(3.0),
                name="x",
                n_bins=1,
                n_draws=1,
            )
    result = actual_expected_check(
        _StubFitted(_MeanVarianceFamily()),
        X,
        X.mu.to_numpy(),
        np.arange(3.0),
        name="x",
        n_bins=1,
        n_draws=1,
    )
    assert np.all(np.isfinite(result.ratio_se))


class _CountedNormalLikeFamily(_WeightedNormalLikeFamily):
    """The weighted normal-like family, recording how many cells each quantile call reads."""

    def __init__(self) -> None:
        self.cells: list[int] = []

    def quantile(self, p: NDArray, theta: NDArray) -> NDArray:
        self.cells.append(len(p))
        return super().quantile(p, theta)

    def quantile_prior_weighted(self, p: NDArray, theta: NDArray, weights: NDArray) -> NDArray:
        self.cells.append(len(p))
        return super().quantile_prior_weighted(p, theta, weights)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("weighted", [False, True])
def test_a_simulated_row_variance_read_in_blocks_is_the_variance_of_every_draw(
    weighted, monkeypatch
):
    """Pins that the blocks move nothing, in whatever order a pool reads them: 43 rows seven at
    a time, the last block one row wide. Every quantile call reads at most seven rows of draws, the draws are the ones drawn whole, and each row's variance is
    ``np.var`` of every draw less the row's first, bit for bit. Mutation check: drawing each
    block's uniforms on its own moves the draws."""
    rng = np.random.default_rng(11)
    rows = 43
    frame = pd.DataFrame({"mu": rng.uniform(2.0, 4.0, rows), "var": rng.uniform(0.5, 1.5, rows)})
    weights = rng.uniform(0.5, 2.0, rows) if weighted else None
    family = _CountedNormalLikeFamily()
    fitted = _StubFitted(family)
    options = {"seed": 3, "weights": weights}
    whole = posterior.posterior_predictive(
        fitted, frame, 64, parameter_uncertainty=False, **options
    )
    assert family.cells == [64 * rows]

    family.cells.clear()
    monkeypatch.setattr(posterior, "_QUANTILE_CELLS", 7 * 64)
    blocked = posterior.posterior_predictive(
        fitted, frame, 64, parameter_uncertainty=False, **options
    )
    variance = posterior._predictive_variance(fitted, frame, 64, **options)

    assert sorted(family.cells) == [64] * 2 + [7 * 64] * 12
    assert np.array_equal(blocked, whole)
    assert np.array_equal(variance, np.var(whole - whole[0], axis=0, ddof=1))


def test_a_row_variance_keeps_its_spread_at_a_location_far_larger_than_it():
    """Draws about 1e15 apart from zero and about 1 apart from each other: summed as they are,
    each sum rounds to a spacing of 8 or more and the mean loses the spread. Each row's draws
    less 1e15 are exact (Sterbenz), so their ``np.var`` is the reference, and the variance read
    agrees with it to rounding. Mutation check: summing the draws unshifted reads the variance
    tens of percent off."""
    rows, location = 5, 1e15 + 2.0
    frame = pd.DataFrame({"mu": np.full(rows, location), "var": np.ones(rows)})
    fitted = _StubFitted(_NormalLikeFamily())
    whole = posterior.posterior_predictive(fitted, frame, 200, parameter_uncertainty=False, seed=42)
    reference = np.var(whole - location, axis=0, ddof=1)
    variance = posterior._predictive_variance(fitted, frame, 200, seed=42)
    np.testing.assert_allclose(variance, reference, rtol=1e-12)


def test_a_simulated_row_variance_holds_one_chunk_of_draws_whatever_the_rows(monkeypatch):
    """Actual over expected on 20,000 and on 40,000 rows, each row's variance simulated from
    200 draws in chunks of 1,000 rows. The extra rows add their own arrays, measured at about
    70 bytes a row, never their draws: one draw matrix alone is 1,600 bytes a row. Mutation
    check: reading the variance from every row's draws at once adds about 3,200 bytes a row."""
    monkeypatch.setattr(posterior, "_CHUNK_BYTES", 8 * 200 * 2 * 1_000)
    rng = np.random.default_rng(12)

    def traced_peak(rows: int) -> int:
        frame = pd.DataFrame(
            {"mu": rng.uniform(2.0, 4.0, rows), "var": rng.uniform(0.5, 1.5, rows)}
        )
        response = frame["mu"].to_numpy() + rng.standard_normal(rows)
        covariate = rng.uniform(0.0, 1.0, rows)
        tracemalloc.start()
        try:
            result = actual_expected_check(
                _StubFitted(_NormalLikeFamily()), frame, response, covariate, name="x", n_bins=4
            )
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert result.variance_law == "draws" and np.all(result.ratio_se > 0.0)
        return peak

    smaller, larger = traced_peak(20_000), traced_peak(40_000)
    assert larger - smaller < 20_000 * 400


@pytest.mark.parametrize("change", ["X", "offset", "weights", "fit"])
def test_calibration_reuse_checks_current_evaluation(
    gaussian_case, gaussian_residuals, missing_effect_case, change
):
    fitted, X, y = gaussian_case
    kwargs = {}
    if change == "X":
        X = X.iloc[::-1].reset_index(drop=True)
    elif change == "offset":
        kwargs["offsets"] = {"location": np.full(len(y), 0.25)}
    elif change == "weights":
        kwargs["sample_weight"] = np.full(len(y), 2.0)
    else:
        fitted = missing_effect_case[0]
    with pytest.raises(ValueError, match="same.*evaluation"):
        calibration_payload(fitted, X, y, residuals=gaussian_residuals, **kwargs)


@pytest.mark.parametrize("count", [5000, 200000])
def test_frequency_atom_calibration_uses_occurrences_and_cap(count):
    class Atom(_NormalLikeFamily):
        parameters = (SimpleNamespace(name="mu"), SimpleNamespace(name="var"))

        def cdf(self, y, theta):
            return np.ones(len(y))

        def cdf_left_limit(self, y, theta, weights=None):
            return np.zeros(len(y))

    fitted = _StubFitted(Atom(), "frequency")
    fitted.predict_eta = fitted.predict_parameters
    X = pd.DataFrame({"mu": [2.0], "var": [1.0]})
    residuals = compute_residuals(
        fitted, X, np.zeros(1), sample_weight=np.array([float(count)]), seed=7
    )
    payload = calibration_payload(
        fitted,
        X.copy(),
        np.zeros(1),
        sample_weight=np.array([float(count)]),
        residuals=residuals,
        levels=(0.5, 0.9),
        quantile_grid=(0.25, 0.75),
        thresholds=(1.0,),
    )
    sample_n = min(count, 100000)
    overall = payload.coverage[payload.coverage.group == "all"]
    assert payload.n_rows == 1
    assert np.all(overall.n == sample_n)
    assert np.all(payload.quantiles.weight == sample_n)
    bound = np.sqrt(np.log(8e8) / (2 * sample_n))  # four indicators, familywise alpha 1e-8
    assert np.all(np.abs(overall.realised - [0.5, 0.9]) < bound)
    assert np.all(np.abs(payload.quantiles.realised_exceedance - [0.75, 0.25]) < bound)
    np.testing.assert_allclose(
        payload.coverage.se,
        np.sqrt(payload.coverage.realised * (1 - payload.coverage.realised) / payload.coverage.n),
    )
    assert payload.tails.weight.iloc[0] == count
    sample = _sample_residuals(residuals)
    # Each parameter has ten deciles of the same occurrence sample. Their
    # weighted rates reconstruct the overall nested coverage events.
    for parameter in ("mu", "var"):
        for level in (0.5, 0.9):
            deciles = payload.coverage[
                (payload.coverage.level == level)
                & payload.coverage.group.str.startswith(parameter + ":")
            ]
            assert deciles.n.sum() == sample_n
            margin = (1 - level) / 2
            expected = np.count_nonzero((sample.pit >= margin) & (sample.pit <= 1 - margin))
            assert np.sum(deciles.realised * deciles.n) == pytest.approx(expected)


def test_tied_forecasts_above_the_cap_share_one_decile():
    """Copies of one row are one forecast, so they fill one decile, never pure ones.

    Two rows share one Tweedie law, one observed at its median (inside the 50%
    interval) and one at its 99.5% quantile (outside), 100,000 times each.
    The one mean decile, the fifth, where the middle of the count lies, holds the
    whole capped sample, so its realised coverage is a binomial proportion near
    one half.
    """
    family = TweedieLSS()
    model = SuperLSS(family, family.mu(), family.phi(), family.p(), weight_semantics="frequency")
    rng = np.random.default_rng(100)
    model.fit(pd.DataFrame({"x": np.ones(300)}), rng.gamma(rng.poisson(2, size=300), 0.5))
    frame = pd.DataFrame({"x": [1.0, 1.0]})
    outcomes = family.quantile(np.array([0.5, 0.995]), model.predict_parameters(frame).to_numpy())
    table = model.calibration(
        frame,
        outcomes,
        sample_weight=np.full(2, 100_000.0),
        levels=(0.5,),
        thresholds=(),
        quantile_grid=(),
    ).coverage
    deciles = table[table.group.str.startswith("mean:")]
    assert deciles.group.tolist() == ["mean:decile 5"]
    np.testing.assert_array_equal(deciles.n, table[table.group == "all"].n)
    assert np.all(np.abs(deciles.realised - 0.5) < 6 * np.sqrt(0.25 / deciles.n))


def _tier_deciles(values: NDArray) -> NDArray:
    """Each distinct value's rows, whole, in decile ``ceil(10 * F) - 1`` at their middle."""
    _, tier, counts = np.unique(values, return_inverse=True, return_counts=True)
    twice_middle = 2 * np.cumsum(counts) - counts
    return (-(-10 * twice_middle // (2 * len(values))) - 1)[tier]


def test_deciles_keep_rows_sharing_a_law_together_whatever_their_order(gaussian_case):
    """Three covariate rows repeated, as a coarse tariff repeats them.

    Each parameter then has three tied tiers. Each tier sits whole in the decile
    holding the middle of its count, a decile's coverage and tail counts
    are those of its tiers' rows, and no row order changes either table.
    """
    fitted, X, _ = gaussian_case
    frame = X.iloc[np.repeat([3, 40, 77], [130, 250, 220])].reset_index(drop=True)
    theta = np.asarray(fitted.predict_parameters(frame), dtype=np.float64)
    rng = np.random.default_rng(11)
    y = rng.normal(theta[:, 0], theta[:, 1])
    threshold = float(np.quantile(y, 0.8))

    def tables(rows):
        payload = calibration_payload(
            fitted, frame.iloc[rows], y[rows], levels=(0.8,), thresholds=(threshold,)
        )
        return payload.coverage, payload.tails

    coverage, tails = tables(np.arange(len(y)))
    for got, want in zip(tables(rng.permutation(len(y))), (coverage, tails), strict=True):
        pd.testing.assert_frame_equal(got, want, check_exact=False, rtol=1e-13)

    lower, upper = stats.norm.ppf([[0.1], [0.9]], theta[:, 0], theta[:, 1])
    covered = (y >= lower) & (y <= upper)
    exceedance = stats.norm.sf(threshold, theta[:, 0], theta[:, 1])
    for name, values, table, event in (
        ("location", theta[:, 0], coverage, covered),
        ("scale", theta[:, 1], coverage, covered),
        ("exceedance", exceedance, tails, y > threshold),
    ):
        deciles = _tier_deciles(values)
        filled = np.unique(deciles)
        rows = table[table.group.str.startswith(name + ":")]
        assert rows.group.tolist() == [f"{name}:decile {d + 1}" for d in filled]
        np.testing.assert_array_equal(rows.n, [np.sum(deciles == d) for d in filled])
        realised = [np.sum(event[deciles == d]) for d in filled]
        if table is coverage:
            np.testing.assert_allclose(rows.realised, np.divide(realised, rows.n), rtol=1e-14)
        else:
            np.testing.assert_array_equal(rows.realised, realised)
            expected = [math.fsum(exceedance[deciles == d]) for d in filled]
            np.testing.assert_allclose(rows.expected, expected, rtol=1e-9)


def test_atom_binned_checks_keep_values_and_both_covariates_aligned():
    residuals = replace(
        _residual_set(
            np.array([-1.0, 1.0]), weights=np.array([200.0, 800.0]), semantics="frequency"
        ),
        pit_lower=np.array([0.0, 0.5]),
        pit_upper=np.array([0.5, 1.0]),
        randomised_rows=2,
    )
    sample = _sample_residuals(residuals)
    first = np.array([10.0, 20.0])
    second = np.array([200.0, 100.0])
    check = binned_check(residuals, first, name="first", n_bins=2, n_boot=10)
    expanded = _residual_set(sample.quantile)
    expected = binned_check(expanded, first[sample.rows], name="first", n_bins=2, n_boot=10)
    np.testing.assert_array_equal(check.mean, expected.mean)
    np.testing.assert_array_equal(check.sd_lower, expected.sd_lower)
    assert np.all(check.sd > 0)
    grid = binned_check_2d(residuals, first, second, names=("first", "second"), n_bins=(2, 2))
    expanded_grid = binned_check_2d(
        expanded, first[sample.rows], second[sample.rows], names=("first", "second"), n_bins=(2, 2)
    )
    np.testing.assert_array_equal(grid.count, expanded_grid.count)
    np.testing.assert_array_equal(grid.mean, expanded_grid.mean)


def test_calibration_reuse_accepts_equivalent_seed_and_refuses_weight_and_law_changes(
    gaussian_case,
):
    fitted, X, y = gaussian_case
    frequency = SimpleNamespace(
        family=fitted.family,
        fit_state=SimpleNamespace(
            weight_contract=WeightContract("frequency"),
            predictor_templates=fitted.fit_state.predictor_templates,
        ),
        predict_eta=fitted.predict_eta,
        predict_parameters=fitted.predict_parameters,
        prediction_coefficients=fitted.prediction_coefficients,
        _predict_eta_resolved=fitted._predict_eta_resolved,
        parameters_from_eta=fitted.parameters_from_eta,
    )
    counts = np.full(len(y), 2.0)
    residuals = compute_residuals(frequency, X, y, sample_weight=counts, seed=7)
    calibration_payload(
        frequency, X.copy(), y.copy(), sample_weight=counts.copy(), residuals=residuals, seed=42
    )
    for changed_counts in (counts + 1, np.r_[0.0, counts[1:]]):
        with pytest.raises(ValueError, match="same.*evaluation"):
            calibration_payload(frequency, X, y, sample_weight=changed_counts, residuals=residuals)
    with pytest.raises(ValueError, match="same.*evaluation"):
        calibration_payload(fitted, X, y, residuals=residuals)
    changed_law = SimpleNamespace(**vars(frequency))

    class ShiftedCDF:
        parameters = fitted.family.parameters
        quantile = fitted.family.quantile

        def cdf(self, response, theta):
            return fitted.family.cdf(response - 0.5, theta)

    changed_law.family = ShiftedCDF()
    with pytest.raises(ValueError, match="same.*evaluation"):
        calibration_payload(changed_law, X, y, sample_weight=counts, residuals=residuals)


def test_variance_family_protocol_recognises_only_a_family_with_variance() -> None:
    assert isinstance(_MeanVarianceFamily(), VarianceFamily)
    assert not isinstance(_MeanOnlyFamily(), VarianceFamily)


# --------------------------------------------------------------------------- #
# Actual versus expected on real fits
# --------------------------------------------------------------------------- #


def test_actual_expected_on_the_true_gaussian_model_is_within_its_error(
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    fitted, X, y = gaussian_case
    check = actual_expected_check(fitted, X, y, X["x"].to_numpy(), name="x", n_bins=10, n_draws=200)

    mu = fitted.family.default_prediction(fitted.predict_parameters(X))
    assert check.variance_law == "family"
    assert float(check.weight.sum()) == pytest.approx(float(len(y)))
    assert float(check.actual.sum()) == pytest.approx(float(y.sum()))
    assert float(check.expected.sum()) == pytest.approx(float(mu.sum()))
    assert np.all(check.ratio_se > 0.0)
    assert np.all(np.abs(check.ratio - 1.0) <= 3.0 * check.ratio_se)


def test_actual_expected_on_a_categorical_covariate(
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    fitted, X, y = gaussian_case
    check = actual_expected_check(fitted, X, y, X["g"].to_numpy(), name="g", n_draws=50)

    assert check.levels == ("a", "b", "c")
    assert check.edges is None
    assert int(check.n.sum()) == len(y)
    encoded = check.to_json()
    _assert_json_leaves(encoded)
    assert json.loads(json.dumps(encoded)) == encoded


def test_actual_expected_reads_the_prior_weighted_law_on_a_tweedie_fit(
    burn_cost_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray, NDArray],
) -> None:
    fitted, X, y, weights = burn_cost_case
    rows = slice(0, 200)
    check = actual_expected_check(
        fitted,
        X.iloc[rows].reset_index(drop=True),
        y[rows],
        X["first"].to_numpy()[rows],
        name="first",
        sample_weight=weights[rows],
        n_bins=4,
        n_draws=40,
    )

    assert check.variance_law == "family_prior_weighted"
    assert float(check.weight.sum()) == pytest.approx(float(weights[rows].sum()))
    assert float(check.actual.sum()) == pytest.approx(float((weights[rows] * y[rows]).sum()))
    assert np.all(np.isfinite(check.ratio)) and np.all(check.ratio_se > 0.0)


# --------------------------------------------------------------------------- #
# Calibration tables
# --------------------------------------------------------------------------- #


def test_coverage_matches_the_nominal_levels_on_the_true_model(
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
    gaussian_residuals: ResidualSet,
) -> None:
    fitted, X, y = gaussian_case
    payload = calibration_payload(fitted, X, y, residuals=gaussian_residuals, thresholds=())

    assert isinstance(payload, CalibrationPayload)
    assert payload.kind == "calibration"
    coverage = payload.coverage
    assert list(coverage.columns) == ["level", "group", "n", "weight", "realised", "se"]

    overall = coverage[coverage["group"] == "all"].set_index("level")["realised"]
    assert abs(float(overall.loc[0.9]) - 0.9) <= 0.03
    assert abs(float(overall.loc[0.5]) - 0.5) <= 0.05
    assert float(overall.loc[0.5]) < float(overall.loc[0.99])

    for name in ("location", "scale"):
        rows = coverage[(coverage["level"] == 0.9) & (coverage["group"].str.startswith(name))]
        assert len(rows) == 10
        assert int(rows["n"].sum()) == len(y)
        assert set(rows["group"]) == {f"{name}:decile {k}" for k in range(1, 11)}


def test_tail_expectations_are_within_the_poisson_binomial_error(
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    fitted, X, y = gaussian_case
    thresholds = (float(np.quantile(y, 0.9)), float(np.quantile(y, 0.99)))
    payload = calibration_payload(fitted, X, y, levels=(0.9,), thresholds=thresholds)

    tails = payload.tails
    assert list(tails.columns) == [
        "threshold",
        "group",
        "n",
        "weight",
        "expected",
        "realised",
        "se",
        "log_score",
    ]
    overall = tails[tails["group"] == "all"]
    assert len(overall) == 2
    assert np.all(np.abs(overall["expected"] - overall["realised"]) <= 3.0 * overall["se"])
    assert np.all(overall["log_score"] > 0.0)

    deciles = tails[(tails["threshold"] == thresholds[0]) & (tails["group"] != "all")]
    assert len(deciles) == 10
    assert int(deciles["n"].sum()) == len(y)
    assert float(deciles["expected"].sum()) == pytest.approx(float(overall["expected"].iloc[0]))
    assert set(payload.reliability) == set(thresholds)


def test_quantile_calibration_is_within_the_binomial_error(
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    fitted, X, y = gaussian_case
    payload = calibration_payload(fitted, X, y, levels=(0.9,))

    table = payload.quantiles
    assert list(table.columns) == ["p", "n", "weight", "expected", "realised_exceedance", "se"]
    assert len(table) == 9
    assert table["expected"].to_numpy() == pytest.approx(1.0 - table["p"].to_numpy())
    deviation = np.abs(table["realised_exceedance"] - table["expected"]).to_numpy()
    assert np.all(deviation <= 3.0 * table["se"].to_numpy() + 0.005)


def test_calibration_payload_without_deciles_reports_only_the_overall_group(
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    fitted, X, y = gaussian_case
    payload = calibration_payload(
        fitted,
        X,
        y,
        levels=(0.9,),
        thresholds=(float(np.quantile(y, 0.9)),),
        quantile_grid=(0.5,),
        by_parameter_deciles=False,
    )

    assert set(payload.coverage["group"]) == {"all"}
    assert set(payload.tails["group"]) == {"all"}
    assert len(payload.coverage) == 1
    assert payload.n_rows == len(y)
    assert payload.weight_semantics == "prior"


def test_calibration_payload_on_a_gamma_fit_exercises_the_log_link(
    gamma_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    fitted, X, y = gamma_case
    payload = calibration_payload(fitted, X, y, levels=(0.8, 0.95), quantile_grid=(0.1, 0.5, 0.9))

    overall = payload.coverage[payload.coverage["group"] == "all"].set_index("level")["realised"]
    assert abs(float(overall.loc[0.8]) - 0.8) <= 0.04
    assert abs(float(overall.loc[0.95]) - 0.95) <= 0.03
    assert np.all(payload.quantiles["realised_exceedance"] > 0.0)

    check = actual_expected_check(fitted, X, y, X["x"].to_numpy(), name="x", n_bins=8, n_draws=100)
    assert np.all(np.abs(check.ratio - 1.0) <= 3.0 * check.ratio_se)


def test_calibration_payload_on_the_tweedie_fit_covers_the_zero_atom(
    burn_cost_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray, NDArray],
) -> None:
    fitted, X, y, weights = burn_cost_case
    payload = calibration_payload(
        fitted,
        X,
        y,
        sample_weight=weights,
        levels=(0.9,),
        thresholds=(0.0,),
        quantile_grid=(0.5, 0.9),
        by_parameter_deciles=False,
    )

    assert payload.weight_semantics == "prior"
    # The atom is read through the randomised PIT, so the central interval holds
    # its nominal level rather than counting every zero as inside it.
    assert payload.calibration_law == "randomised_pit"
    realised = float(payload.coverage["realised"].iloc[0])
    assert abs(realised - 0.9) <= 3.0 * math.sqrt(0.9 * 0.1 / len(y))

    tail = payload.tails.iloc[0]
    assert float(tail["realised"]) == pytest.approx(float((y > 0.0).sum()))
    assert abs(float(tail["expected"]) - float(tail["realised"])) <= 3.0 * float(tail["se"])

    table = payload.quantiles.set_index("p")
    assert np.all(table["realised_exceedance"] <= table["expected"] + 3.0 * table["se"])


def test_atom_family_calibration_reads_the_randomised_pit(
    burn_cost_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray, NDArray],
) -> None:
    """The point mass makes the response reading wide; the randomised PIT does not.

    A zero response sits inside every central interval whose lower quantile has
    landed on the atom, so the response-based coverage of the central 50 % band
    reads high by the mass of those rows.  The randomised PIT is uniform under
    the model whatever the atom does, which is what the table now reads.
    """
    fitted, X, y, weights = burn_cost_case
    residuals = compute_residuals(fitted, X, y, sample_weight=weights)
    payload = calibration_payload(
        fitted,
        X,
        y,
        sample_weight=weights,
        residuals=residuals,
        levels=(0.5,),
        quantile_grid=(0.5,),
        by_parameter_deciles=False,
    )

    assert payload.calibration_law == "randomised_pit"
    assert residuals.randomised_rows == int((y == 0.0).sum()) > 0

    n_rows = len(y)
    error = math.sqrt(0.5 * 0.5 / n_rows)
    realised = float(payload.coverage["realised"].iloc[0])
    assert abs(realised - 0.5) <= 3.0 * error

    lower = fitted.family.quantile_prior_weighted(np.full(n_rows, 0.25), residuals.theta, weights)
    upper = fitted.family.quantile_prior_weighted(np.full(n_rows, 0.75), residuals.theta, weights)
    on_the_response = float(((y >= lower) & (y <= upper)).mean())
    assert on_the_response - 0.5 > 3.0 * error


def test_quantile_calibration_on_an_atom_family_tracks_one_minus_p(
    burn_cost_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray, NDArray],
) -> None:
    """Below the atom every predicted quantile is zero, so the response is flat."""
    fitted, X, y, weights = burn_cost_case
    payload = calibration_payload(
        fitted,
        X,
        y,
        sample_weight=weights,
        levels=(0.9,),
        by_parameter_deciles=False,
    )

    assert payload.calibration_law == "randomised_pit"
    table = payload.quantiles
    deviation = np.abs(table["realised_exceedance"] - table["expected"]).to_numpy()
    assert np.all(deviation <= 3.0 * table["se"].to_numpy())

    theta = compute_residuals(fitted, X, y, sample_weight=weights).theta
    n_rows = len(y)
    on_the_response = [
        float(
            (
                y
                > fitted.family.quantile_prior_weighted(
                    np.full(n_rows, probability), theta, weights
                )
            ).mean()
        )
        for probability in (0.01, 0.05)
    ]
    claim_rate = float((y > 0.0).mean())
    assert on_the_response == pytest.approx([claim_rate, claim_rate], abs=0.02)


def test_the_response_law_reads_the_prior_weighted_quantile(
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    """Without an atom the tables stay on the response -- of the weighted law."""
    fitted, X, y = gaussian_case
    weights = np.linspace(0.5, 2.0, len(y))
    payload = calibration_payload(
        fitted,
        X,
        y,
        sample_weight=weights,
        levels=(0.9,),
        quantile_grid=(0.5,),
        by_parameter_deciles=False,
    )

    assert payload.calibration_law == "response"
    theta = compute_residuals(fitted, X, y, sample_weight=weights).theta
    median = fitted.family.quantile_prior_weighted(np.full(len(y), 0.5), theta, weights)
    assert float(payload.quantiles["realised_exceedance"].iloc[0]) == float((y > median).mean())


def test_a_family_without_an_atom_keeps_the_response_law(
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
    gaussian_residuals: ResidualSet,
) -> None:
    """No atom, no randomisation: both tables stay the response-based ones."""
    fitted, X, y = gaussian_case
    levels, grid = (0.5, 0.9), (0.1, 0.9)
    payload = calibration_payload(
        fitted,
        X,
        y,
        residuals=gaussian_residuals,
        levels=levels,
        quantile_grid=grid,
        by_parameter_deciles=False,
    )

    assert payload.calibration_law == "response"
    assert gaussian_residuals.randomised_rows == 0

    theta = gaussian_residuals.theta
    n_rows = len(y)

    def quantile(probability: float) -> NDArray:
        return fitted.family.quantile(np.full(n_rows, probability), theta)

    coverage = [
        float(((y >= quantile(0.5 * (1.0 - level))) & (y <= quantile(0.5 * (1.0 + level)))).mean())
        for level in levels
    ]
    exceedance = [float((y > quantile(probability)).mean()) for probability in grid]

    assert np.array_equal(payload.coverage["realised"].to_numpy(), np.array(coverage))
    assert np.array_equal(payload.quantiles["realised_exceedance"].to_numpy(), np.array(exceedance))


def test_calibration_payload_validates_its_arguments(
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
    gaussian_residuals: ResidualSet,
) -> None:
    fitted, X, y = gaussian_case
    with pytest.raises(ValueError, match="strictly inside"):
        calibration_payload(fitted, X, y, levels=(1.0,))
    with pytest.raises(ValueError, match="strictly inside"):
        calibration_payload(fitted, X, y, quantile_grid=(0.0,))
    with pytest.raises(TypeError, match="ResidualSet"):
        calibration_payload(fitted, X, y, residuals=object())
    with pytest.raises(ValueError, match="same rows"):
        calibration_payload(fitted, X.iloc[:-1], y[:-1], residuals=gaussian_residuals)
    with pytest.raises(ValueError, match="same rows"):
        calibration_payload(fitted, X, y + 1.0, residuals=gaussian_residuals)


def test_calibration_payload_drops_zero_weight_rows(
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    """A zero-weight row leaves the tables the way it leaves the likelihood."""
    fitted, X, y = gaussian_case
    weights = np.ones(len(y))
    weights[:20] = 0.0
    payload = calibration_payload(
        fitted,
        X,
        y,
        sample_weight=weights,
        levels=(0.9,),
        quantile_grid=(0.5,),
        by_parameter_deciles=False,
    )

    assert payload.n_rows == len(y) - 20
    assert int(payload.coverage["n"].iloc[0]) == len(y) - 20


def test_calibration_refuses_a_family_without_a_distribution_function() -> None:
    rows = 6
    frame = pd.DataFrame({"mu": np.full(rows, 2.0), "var": np.ones(rows)})
    response = np.linspace(1.0, 3.0, rows)
    with pytest.raises(NotImplementedError, match="distribution function"):
        calibration_payload(
            _StubFitted(_MeanVarianceFamily()),
            frame,
            response,
            residuals=_residual_set(response),
            levels=(0.9,),
            quantile_grid=(0.5,),
            by_parameter_deciles=False,
        )


def test_calibration_refuses_a_family_without_its_prior_weighted_law() -> None:
    """Non-unit prior weights change the row law; the unit law is not a fallback."""
    rows = 6
    frame = pd.DataFrame({"mu": np.full(rows, 2.0), "var": np.ones(rows)})
    response = np.linspace(1.0, 3.0, rows)
    with pytest.raises(NotImplementedError, match="prior-weighted distribution function"):
        calibration_payload(
            _StubFitted(_NormalLikeFamily()),
            frame,
            response,
            residuals=_residual_set(response),
            sample_weight=np.linspace(0.5, 1.5, rows),
            levels=(0.9,),
            quantile_grid=(0.5,),
            by_parameter_deciles=False,
        )


def test_calibration_payload_round_trips_through_json(
    gaussian_case: tuple[DenseDistributionalModel, pd.DataFrame, NDArray],
) -> None:
    fitted, X, y = gaussian_case
    payload = calibration_payload(
        fitted,
        X,
        y,
        levels=(0.9,),
        thresholds=(float(np.quantile(y, 0.9)),),
        quantile_grid=(0.5,),
        by_parameter_deciles=False,
    )

    encoded = payload.to_json()
    _assert_json_leaves(encoded)
    assert json.loads(json.dumps(encoded)) == encoded
    assert encoded["kind"] == "calibration"
    assert set(encoded["reliability"]) == {str(float(np.quantile(y, 0.9)))}


# --------------------------------------------------------------------------- #
# CORP reliability curve
# --------------------------------------------------------------------------- #


def _bernoulli_forecast(n: int, *, shift: float = 0.0, seed: int = 7) -> tuple[NDArray, NDArray]:
    rng = np.random.default_rng(seed)
    probability = rng.uniform(0.05, 0.95, n)
    event = rng.uniform(size=n) < np.clip(probability + shift, 0.0, 1.0)
    return probability, event


def test_reliability_curve_is_monotone_and_spans_the_forecast_values() -> None:
    probability, event = _bernoulli_forecast(600)
    curve = reliability_curve(probability, event, n_boot=50, seed=3)

    assert isinstance(curve, ReliabilityCurve)
    assert curve.kind == "reliability"
    assert np.all(np.diff(curve.calibrated) >= -1.0e-12)
    assert np.all(np.diff(curve.x) > 0.0)
    assert float(curve.x[0]) == pytest.approx(float(probability.min()))
    assert float(curve.x[-1]) == pytest.approx(float(probability.max()))
    assert int(curve.count.sum()) == len(probability)
    assert np.all((curve.calibrated >= 0.0) & (curve.calibrated <= 1.0))
    assert np.all(curve.lower <= curve.upper)
    encoded = curve.to_json()
    _assert_json_leaves(encoded)
    assert json.loads(json.dumps(encoded)) == encoded


def test_reliability_band_brackets_a_calibrated_forecast_and_flags_a_biased_one() -> None:
    probability, event = _bernoulli_forecast(800, seed=5)
    calibrated = reliability_curve(probability, event, n_boot=200, seed=5)
    inside = (calibrated.calibrated >= calibrated.lower) & (
        calibrated.calibrated <= calibrated.upper
    )
    assert inside.mean() >= 0.8

    biased_probability, biased_event = _bernoulli_forecast(800, shift=0.25, seed=5)
    biased = reliability_curve(biased_probability, biased_event, n_boot=200, seed=5)
    outside = biased.calibrated > biased.upper
    assert outside.mean() >= 0.3


def test_reliability_curve_pools_ties_and_recalibrates_a_discrete_forecast() -> None:
    probability = np.repeat(np.array([0.2, 0.4, 0.6, 0.8]), 50)
    event = np.repeat(np.array([1.0, 0.0, 1.0, 1.0]), 50)
    curve = reliability_curve(probability, event, n_boot=20, seed=1)

    assert np.array_equal(curve.x, np.array([0.2, 0.4, 0.6, 0.8]))
    assert np.array_equal(curve.count, np.array([50, 50, 50, 50]))
    # The violating pair 1, 0 is pooled to their common mean, the rest stand.
    assert curve.calibrated == pytest.approx([0.5, 0.5, 1.0, 1.0])


def test_reliability_curve_validates_its_inputs() -> None:
    with pytest.raises(ValueError, match="one event per forecast"):
        reliability_curve(np.array([0.1, 0.2]), np.array([1.0]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        reliability_curve(np.array([1.5]), np.array([1.0]))
    with pytest.raises(ValueError, match="zero or one"):
        reliability_curve(np.array([0.5]), np.array([0.5]))
    with pytest.raises(ValueError, match="at least one resample"):
        reliability_curve(np.array([0.5]), np.array([1.0]), n_boot=0)
    with pytest.raises(ValueError, match="at least one row"):
        reliability_curve(np.zeros(0), np.zeros(0))


@pytest.mark.parametrize("case", ["gaussian_case", "gamma_case"])
def test_a_tail_table_keeps_a_deep_chance_float64_holds(case, request) -> None:
    """A threshold far above every row's law: each row's chance of ``y > t`` lies below
    ``2**-53``, where one minus the distribution function rounds to 0, yet float64 holds it.
    The expected count is their sum and its standard error ``sqrt(sum p (1 - p))``, each against
    SciPy's survival function at the row's own law (``loc, scale`` for the Gaussian, shape
    ``1 / cv^2`` and scale ``mean cv^2`` for the gamma). The strict event ``y > t`` is still
    counted: none of the rows lies there.

    Demonstration: at f16f470f5 the table read ``1 - F(t)``, and both were 0. Mutation check:
    reading the chance as ``1 - F(t)`` again gives 0.
    """
    fitted, X, y = request.getfixturevalue(case)
    theta = np.asarray(fitted.predict_parameters(X), dtype=np.float64)
    if case == "gaussian_case":
        threshold = float(np.max(theta[:, 0] + 12.0 * theta[:, 1]))
        chance = stats.norm.sf(threshold, loc=theta[:, 0], scale=theta[:, 1])
    else:
        shape, scale = theta[:, 1] ** -2.0, theta[:, 0] * theta[:, 1] ** 2
        threshold = float(np.max(stats.gamma.isf(1e-20, a=shape, scale=scale)))
        chance = stats.gamma.sf(threshold, a=shape, scale=scale)
    assert 0.0 < np.max(chance) < 2.0**-53
    payload = calibration_payload(fitted, X, y, thresholds=(threshold,), by_parameter_deciles=False)
    row = payload.tails.iloc[0]
    assert row["expected"] == pytest.approx(np.sum(chance), rel=1e-10, abs=0)
    assert row["se"] == pytest.approx(math.sqrt(np.sum(chance * (1.0 - chance))), rel=1e-10, abs=0)
    assert row["realised"] == 0.0


def test_a_tail_log_score_keeps_a_deep_chance_float64_holds(gamma_case) -> None:
    """Calibration tail log scores would read artificially low when an observed event exceeds a threshold with probability near 1e-20 instead of matching SciPy's ``-mean(log P(event))``."""
    fitted, X, y = gamma_case
    theta = np.asarray(fitted.predict_parameters(X), dtype=np.float64)
    law = stats.gamma(a=theta[:, 1] ** -2.0, scale=theta[:, 0] * theta[:, 1] ** 2)
    threshold = float(np.max(law.isf(1e-20)))
    y = np.where(np.arange(len(y)) == 0, 2.0 * threshold, y)
    payload = calibration_payload(fitted, X, y, thresholds=(threshold,), by_parameter_deciles=False)
    expected = -np.mean(np.where(y > threshold, law.logsf(threshold), law.logcdf(threshold)))
    assert payload.tails.iloc[0]["log_score"] == pytest.approx(expected, rel=1e-10, abs=0)


def test_a_tail_log_score_reads_the_law_below_every_row(gaussian_case) -> None:
    """Calibration tail log scores would turn infinite when thresholds sit 38–40 standard deviations below every row (where ``cdf`` underflows) instead of matching SciPy's ``logcdf``."""
    fitted, X, y = gaussian_case
    law = stats.norm(*np.asarray(fitted.predict_parameters(X), dtype=np.float64).T)
    thresholds = tuple(float(np.min(law.mean() - k * law.std())) for k in (38.0, 40.0))
    y = np.where(np.arange(len(y)) == 0, 2.0 * thresholds[1], y)
    payload = calibration_payload(fitted, X, y, thresholds=thresholds, by_parameter_deciles=False)
    for t, score in zip(payload.tails["threshold"], payload.tails["log_score"], strict=True):
        expected = -np.mean(np.where(y > t, law.logsf(t), law.logcdf(t)))
        assert score == pytest.approx(expected, rel=1e-10, abs=0)


def test_a_tail_table_se_float64_holds_is_read_from_both_tails(gaussian_case) -> None:
    """Thresholds 40 standard deviations above every GaussianLS row and 12 below every row. The
    standard error is ``sqrt(sum p q)``, each row's ``p = P(Y > t)`` and ``q = P(Y <= t)``: above,
    every ``p`` lies below float64's range though the SE, near ``1e-175``, does not; below, every
    ``q`` is near ``1e-33``, below the spacing of float64 at one. The reference sums
    ``log p + log q`` in logs from SciPy's ``log_ndtr`` and takes the root there.

    Demonstration: at 3205a31ff both SEs read 0, the variance formed from ``p (1 - p)`` once
    ``p`` had underflowed, or ``1 - p`` rounded to 0. Mutation check: forming each row's
    variance as ``p (1 - p)`` again does the same.
    """
    fitted, X, y = gaussian_case
    theta = np.asarray(fitted.predict_parameters(X), dtype=np.float64)
    for threshold in (
        float(np.max(theta[:, 0] + 40.0 * theta[:, 1])),
        float(np.min(theta[:, 0] - 12.0 * theta[:, 1])),
    ):
        z = (threshold - theta[:, 0]) / theta[:, 1]
        logs = special.log_ndtr(z) + special.log_ndtr(-z)
        expected = math.exp(0.5 * special.logsumexp(logs))
        payload = calibration_payload(
            fitted, X, y, thresholds=(threshold,), by_parameter_deciles=False
        )
        assert 0.0 < expected < 1e-12
        assert payload.tails.iloc[0]["se"] == pytest.approx(expected, rel=1e-9, abs=0)


@pytest.mark.pins_behaviour
def test_a_refused_window_sends_back_its_own_row_alone() -> None:
    """Pins per-row isolation of ``_log_windows`` when one row in a Tweedie batch is refused.

    Checks ``log P(Y > 100)`` (near ``log 3e-73``) against a 50-digit mpmath series alongside
    a refused row at mean ``1e-8``; residual far tails still rely on these windows while tail
    tables use ``TweedieLSS.survival``. Mutation check: discarding the whole batch on one
    refusal loses the first row's log probability.
    """
    from superglm.distributional.families.tweedie import TweedieLSS
    from superglm.distributional.residuals import _log_windows

    family = TweedieLSS()
    with mp.workdps(50):
        lam, x = mp.mpf(2), mp.mpf(200)
        survival = mp.fsum(
            mp.exp(-lam) * lam**k / mp.factorial(k) * mp.gammainc(k, x, mp.inf, regularized=True)
            for k in range(1, 600)
        )
    theta = np.array([[1.0, 1.0, 1.5], [1e-8, 1.0, 1.5]])
    t, top = np.full(2, 100.0), np.full(2, np.inf)
    alone = _log_windows(family, t[:1], top[:1], theta[:1], None)
    shared = _log_windows(family, t, top, theta, None)
    assert alone[0] == pytest.approx(float(mp.log(survival)), rel=1e-11)
    assert shared[0] == alone[0] and np.isnan(shared[1])
