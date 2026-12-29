"""Contract tests for per-parameter term inference on a distributional fit."""

from __future__ import annotations

import dataclasses
import json
import math
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from superglm import (
    Categorical,
    Constraint,
    GammaLS,
    NegativeBinomialLS,
    Numeric,
    Spline,
    SuperGLM,
    SuperLSS,
    cat,
    interaction,
    re,
    s,
    term,
)
from superglm.diagnostics.convergence import ConvergenceWarning
from superglm.distributional import Predictor
from superglm.distributional import terms as terms_module
from superglm.distributional.families.gaussian import GaussianLS
from superglm.distributional.model import DenseDistributionalModel
from superglm.distributional.prediction_design import DesignRows
from superglm.distributional.solver import chunks
from superglm.distributional.terms import (
    ParameterTermEffect,
    TermTest,
    summary_table,
    term_effect,
    term_test,
)
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.interaction import TensorInteraction
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.random_effect import RandomEffect
from superglm.solvers._structured.arrow import Arrow, ArrowInverse, kept
from tests.bound_predictor_fixtures import model_from_templates

SUMMARY_COLUMNS = (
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
)


def test_review_ordered_special_reporting_uses_block_wald(specials_case, monkeypatch):
    fitted, frame = specials_case
    original = terms_module.wood_test_smooth
    block_slice = fitted.layout.term_slices["location:band:special"]
    special_beta = np.asarray(fitted.coefficients)[block_slice]

    def refuse_special_smooth(beta, *args, **kwargs):
        if np.array_equal(beta, special_beta):
            raise AssertionError("a free special-level block must use Wald inference")
        return original(beta, *args, **kwargs)

    monkeypatch.setattr(terms_module, "wood_test_smooth", refuse_special_smooth)
    outcome = term_test(fitted, frame, "location", "band:special")
    beta = np.asarray(fitted.coefficients)[block_slice]
    covariance = np.asarray(fitted.inference.covariance)[block_slice, block_slice]
    expected = float(beta @ np.linalg.solve(covariance, beta))
    assert outcome.rank == 1.0
    assert outcome.statistic == pytest.approx(expected)
    assert outcome.p_value == pytest.approx(stats.chi2.sf(expected, 1))
    table = summary_table(fitted, frame)
    row = table[(table.parameter == "location") & (table.term == "band (special level)")].iloc[0]
    assert row["rank"] == 1.0
    assert row.p_value == pytest.approx(outcome.p_value)


def _simulated(n: int = 1200, seed: int = 20260903) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n)
    g = rng.choice(["a", "b", "c"], n)
    w = rng.uniform(-2.0, 2.0, n)
    location = (
        0.9 * np.sin(2.4 * x) + np.where(g == "a", 0.5, np.where(g == "b", -0.4, 0.0)) + 0.35 * w
    )
    scale = np.exp(-1.0 + 0.5 * np.cos(1.8 * x))
    frame = pd.DataFrame({"x": x, "g": g, "w": w})
    return frame, location + scale * rng.standard_normal(n)


def _fit(frame: pd.DataFrame, y: np.ndarray) -> DenseDistributionalModel:
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor(
                "location",
                {"x": Spline("cr", k=8), "g": Categorical(), "w": Numeric()},
            ),
            Predictor("scale", {"x": Spline("cr", k=6)}),
        ],
    ).fit_reml(frame, y, outer="efs+newton")
    return model._require_fitted()


@pytest.fixture(scope="module")
def fit_case() -> tuple[DenseDistributionalModel, pd.DataFrame]:
    frame, y = _simulated()
    return _fit(frame, y), frame


@pytest.fixture(scope="module")
def interaction_case() -> tuple[DenseDistributionalModel, pd.DataFrame]:
    rng = np.random.default_rng(4242)
    n = 600
    x1 = rng.uniform(-1.0, 1.0, n)
    x2 = rng.uniform(-1.0, 1.0, n)
    frame = pd.DataFrame({"x1": x1, "x2": x2})
    y = 0.8 * x1 * x2 + 0.4 * rng.standard_normal(n)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor(
                "location",
                {"x1": Spline("cr", k=5), "x2": Spline("cr", k=5)},
                interaction_specs={"x1:x2": TensorInteraction("x1", "x2", n_knots=(4, 4))},
            ),
            Predictor("scale", {"x1": Numeric()}, intercept=False),
        ],
    ).fit_reml(frame, y)
    return model._require_fitted(), frame


_SPECIAL_LEVELS = ("l1", "l2", "l3", "l4", "l5")


@pytest.fixture(scope="module")
def specials_case() -> tuple[DenseDistributionalModel, pd.DataFrame]:
    """An ordered categorical whose ``MISSING`` level sits beside the smooth."""
    rng = np.random.default_rng(20260903)
    n = 900
    draw = rng.choice(_SPECIAL_LEVELS, n)
    band = np.where(rng.uniform(size=n) < 0.12, "MISSING", draw)
    position = np.array(
        [_SPECIAL_LEVELS.index(value) if value in _SPECIAL_LEVELS else 0 for value in band],
        dtype=float,
    )
    x = rng.uniform(-1.0, 1.0, n)
    frame = pd.DataFrame({"band": band, "x": x})
    effect = np.where(band == "MISSING", 1.4, 0.35 * position)
    y = effect + 0.5 * x + 0.3 * rng.standard_normal(n)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor(
                "location",
                {
                    "band": OrderedCategorical(
                        order=list(_SPECIAL_LEVELS),
                        basis=Spline("cr", k=3),
                        specials=["MISSING"],
                    ),
                    "x": Numeric(),
                },
            ),
            Predictor("scale", {}),
        ],
    ).fit_reml(frame, y)
    return model._require_fitted(), frame


@pytest.fixture(scope="module")
def absorbed_case() -> tuple[DenseDistributionalModel, pd.DataFrame]:
    """A level term beside a constrained factor smooth on the same feature.

    The sz smooth's unpenalized per-level constants span the ``g`` indicators
    exactly, so the pair is an exact alias the rank decision has to split.
    """
    rng = np.random.default_rng(1)
    n = 900
    x = rng.uniform(-1.0, 1.0, n)
    g = rng.choice(["a", "b", "c"], n)
    level = pd.Series(g).map({"a": 0.4, "b": -0.3, "c": 0.0}).to_numpy()
    frame = pd.DataFrame({"x": x, "g": g})
    y = 0.7 * np.sin(2.2 * x) + level + level * x + 0.3 * rng.standard_normal(n)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor(
                "location",
                {"x": Spline("cr", k=6), "g": Categorical()},
                interaction_specs={"x:g:sz": FactorSmooth("x", group="g", basis="sz", k=6)},
            ),
            Predictor("scale", {}),
        ],
    ).fit(
        frame,
        y,
        lambdas={"location:x#wiggle": 1.0, "location:x:g:sz#wiggle": 1.0},
    )
    return model._require_fitted(), frame


def test_spline_effect_spans_the_training_range(fit_case) -> None:
    fitted, frame = fit_case
    effect = term_effect(fitted, frame, "location", "x")

    assert isinstance(effect, ParameterTermEffect)
    assert effect.parameter == "location"
    assert effect.term == "x"
    assert effect.kind == "spline"
    assert effect.link == "IdentityLink"
    assert effect.covariance_kind == "fixed"
    assert effect.alpha == 0.05
    assert effect.levels is None
    assert effect.x is not None
    assert effect.x.shape == (200,)
    assert effect.x[0] == pytest.approx(frame["x"].min())
    assert effect.x[-1] == pytest.approx(frame["x"].max())
    assert np.all(np.diff(effect.x) > 0.0)
    assert effect.effect.shape == effect.se.shape == (200,)
    assert np.all(effect.se > 0.0)
    assert np.all(effect.lower < effect.effect)
    assert np.all(effect.effect < effect.upper)
    assert effect.edf == pytest.approx(fitted.inference.term_edf["location:x"])
    assert dict(effect.lambdas) == {"location:x#wiggle": fitted.lambdas["location:x#wiggle"]}
    # Identity link: no multiplicative reading of a link-scale effect.
    assert effect.multiplier is None


def test_pointwise_band_is_the_normal_interval(fit_case) -> None:
    fitted, frame = fit_case
    effect = term_effect(fitted, frame, "location", "x", alpha=0.1, n_points=40)

    critical = stats.norm.ppf(0.95)
    assert effect.alpha == 0.1
    assert effect.lower == pytest.approx(effect.effect - critical * effect.se)
    assert effect.upper == pytest.approx(effect.effect + critical * effect.se)


def test_simultaneous_band_is_wider_than_pointwise(fit_case) -> None:
    fitted, frame = fit_case
    effect = term_effect(fitted, frame, "location", "x", n_points=60, n_sim=4000, seed=3)

    assert effect.critical_value is not None
    assert effect.critical_value >= stats.norm.ppf(0.975)
    assert effect.lower_simultaneous is not None
    assert effect.upper_simultaneous is not None
    assert np.all(effect.lower_simultaneous < effect.lower)
    assert np.all(effect.upper_simultaneous > effect.upper)


def test_simultaneous_band_can_be_switched_off(fit_case) -> None:
    fitted, frame = fit_case
    effect = term_effect(fitted, frame, "location", "x", n_points=20, simultaneous=False)

    assert effect.critical_value is None
    assert effect.lower_simultaneous is None
    assert effect.upper_simultaneous is None


def test_log_link_term_reports_a_multiplier(fit_case) -> None:
    fitted, frame = fit_case
    effect = term_effect(fitted, frame, "scale", "x", n_points=50)

    assert effect.link == "LowerBoundedLogLink"
    assert effect.multiplier is not None
    assert effect.multiplier == pytest.approx(np.exp(effect.effect))


def test_categorical_effect_is_one_row_per_level_against_the_reference(fit_case) -> None:
    fitted, frame = fit_case
    effect = term_effect(fitted, frame, "location", "g")
    spec = fitted.compiled_predictors[0].compiled.specs["g"]

    assert effect.kind == "categorical"
    assert effect.x is None
    assert effect.levels == tuple(str(level) for level in spec._levels)
    assert effect.lambdas == {}

    base = list(spec._levels).index(spec._base_level)
    assert effect.effect[base] == 0.0
    assert effect.se[base] == 0.0
    assert effect.lower[base] == 0.0
    assert effect.upper[base] == 0.0

    beta = np.asarray(fitted.coefficients)[fitted.layout.term_slices["location:g"]]
    for column, level in enumerate(spec._non_base):
        row = list(spec._levels).index(level)
        assert effect.effect[row] == pytest.approx(beta[column])
        assert effect.se[row] > 0.0
    assert np.all(effect.lower <= effect.effect)
    assert np.all(effect.effect <= effect.upper)


def test_single_column_numeric_term_is_reported_as_a_line(fit_case) -> None:
    fitted, frame = fit_case
    effect = term_effect(fitted, frame, "location", "w", n_points=30)

    assert effect.kind == "numeric"
    slope = float(np.asarray(fitted.coefficients)[fitted.layout.term_slices["location:w"]][0])
    # Read against the column's training median, as every other column is held there.
    assert effect.effect == pytest.approx(slope * (effect.x - np.median(frame["w"])))


@pytest.mark.parametrize("storage", ["float64", "object", "str"])
def test_a_linear_term_is_anchored_at_one_median_whatever_its_storage(storage) -> None:
    t = np.linspace(0.0, 1.0, 180)
    y = np.random.default_rng(617).gamma(20.0, np.exp(1.0 + 0.4 * t) / 20.0)
    family = GammaLS()
    X = pd.DataFrame({"x": 10.0 + t}).astype(storage)
    model = SuperLSS(family, family.mean(term("x", Numeric())), family.scale()).fit_reml(X, y)
    effect = model.term_inference("mean", "x", n_points=3, simultaneous=False)

    # A Numeric term reads every one of these storages as the same numbers, so its
    # effect is the mean's ratio to the mean at the numbers' median, 10.5.
    mean = model.predict_parameters(pd.DataFrame({"x": [*effect.x, 10.5]}))["mean"].to_numpy()
    np.testing.assert_allclose(effect.multiplier, mean[:-1] / mean[-1], rtol=1e-12, atol=0.0)
    assert effect.multiplier[1] == 1.0


def mixed_band_fit():
    """``band`` (levels 1-4) read as levels by the mean and as a number by the scale."""
    rng = np.random.default_rng(4)
    band = rng.integers(1, 5, 400)
    X = pd.DataFrame({"band": band, "z": rng.uniform(0.0, 1.0, 400)})
    y = rng.gamma(10.0, np.exp(0.2 * band + X["z"].to_numpy()) / 10.0)
    family = GammaLS()
    model = SuperLSS(
        family,
        family.mean(cat("band"), term("z", Numeric())),
        family.scale(term("band", Numeric())),
    ).fit_reml(X, y)
    return model, X, y


def scale_ratio_to_reference(model, X, bands) -> np.ndarray:
    """The scale at each of ``bands`` over the scale at the column's training centre.

    The mean reads ``band`` with levels, so its centre is its most frequent level.
    """
    reference = int(np.argmax(np.bincount(X["band"])))
    rows = pd.DataFrame({"band": [*np.asarray(bands).astype(int), reference], "z": 0.5})
    scale = model.predict_parameters(rows)["scale"].to_numpy()
    return scale[:-1] / scale[-1]


def test_a_column_linear_in_one_parameter_and_levels_in_another_has_effects() -> None:
    model, X, _ = mixed_band_fit()
    # The sweep runs between the levels the mean was fitted on, at 1.5 and 2.5.
    effect = model.term_inference("scale", "band", n_points=7, simultaneous=False)

    np.testing.assert_allclose(
        effect.multiplier[::2],
        scale_ratio_to_reference(model, X, effect.x[::2]),
        rtol=1e-12,
        atol=0.0,
    )
    assert np.all(np.isfinite(effect.multiplier))
    levels = model.term_inference("mean", "band", simultaneous=False)
    assert np.all(np.isfinite(levels.multiplier))


def test_effect_serialises_to_plain_json(fit_case) -> None:
    fitted, frame = fit_case
    payload = term_effect(fitted, frame, "location", "x", n_points=12).to_json()
    restored = json.loads(json.dumps(payload))

    assert restored == payload
    assert restored["schema_version"] == 1
    assert restored["kind"] == "spline"
    assert restored["multiplier"] is None
    assert len(restored["effect"]) == 12
    for key, value in restored.items():
        if key == "lambdas":
            assert all(isinstance(item, float) for item in value.values())
            continue
        assert isinstance(value, list | float | int | str | type(None))


@pytest.mark.parametrize("basis", [None, Spline("cr", k=3)], ids=["levels", "spline"])
def test_ordered_effect_is_a_contrast_with_its_reference_level(basis) -> None:
    rng = np.random.default_rng(20261104)
    order = ["low", "mid", "high", "top"]
    band = rng.choice(order, 600, p=[0.4, 0.3, 0.2, 0.1])
    frame = pd.DataFrame({"band": band})
    position = frame["band"].map({level: index for index, level in enumerate(order)}).to_numpy()
    y = 0.4 * position + rng.normal(0.0, 0.2, band.size)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor("location", {"band": OrderedCategorical(order=order, basis=basis)}),
            Predictor("scale", {}),
        ],
    ).fit_reml(frame, y)
    fitted = model._require_fitted()
    spec = fitted.compiled_predictors[0].compiled.specs["band"]

    effect = term_effect(fitted, frame, "location", "band")

    base = effect.levels.index(spec._base_level)
    assert effect.effect[base] == 0.0
    assert effect.se[base] == 0.0
    # Against the fit's own predictor at each level, which holds the term's centring.
    eta = model.predict_link(pd.DataFrame({"band": list(effect.levels)}))["location"].to_numpy()
    tolerance = 64 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(eta))))
    np.testing.assert_allclose(effect.effect, eta - eta[base], rtol=0.0, atol=tolerance)


def test_a_random_effect_has_no_reference_level_even_with_an_empty_label() -> None:
    rng = np.random.default_rng(42)
    groups = np.repeat(["", "a", "b"], 80)
    means = pd.Series(groups).map({"": 2.0, "a": 0.0, "b": -2.0}).to_numpy()
    frame = pd.DataFrame({"group": groups})
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[Predictor("location", {"group": RandomEffect()}), Predictor("scale", {})],
    ).fit_reml(frame, means + rng.normal(0.0, 0.5, groups.size))

    effect = term_effect(model._require_fitted(), frame, "location", "group")

    empty = list(effect.levels).index("")
    assert effect.effect[empty] > 1.0
    assert effect.se[empty] > 0.0


def test_categorical_effect_serialises_its_levels(fit_case) -> None:
    fitted, frame = fit_case
    payload = term_effect(fitted, frame, "location", "g", simultaneous=False).to_json()

    assert payload["x"] is None
    assert payload["levels"] == ["a", "b", "c"]
    assert payload["critical_value"] is None
    assert json.loads(json.dumps(payload)) == payload


def test_wood_test_rejects_a_real_smooth(fit_case) -> None:
    fitted, frame = fit_case
    outcome = term_test(fitted, frame, "location", "x")

    assert isinstance(outcome, TermTest)
    assert outcome.parameter == "location"
    assert outcome.term == "x"
    assert outcome.statistic > 0.0
    assert outcome.rank > 1.0
    assert outcome.p_value < 1e-6
    assert outcome.edf == pytest.approx(fitted.inference.term_edf["location:x"])
    assert json.loads(json.dumps(outcome.to_json())) == outcome.to_json()


def test_categorical_term_test_is_a_block_wald_test(fit_case, monkeypatch) -> None:
    from superglm.distributional import terms as module

    fitted, frame = fit_case

    def refuse(*args: object) -> None:
        raise AssertionError("a level block must not take the smooth-test path")

    monkeypatch.setattr(module, "wood_test_smooth", refuse)
    outcome = term_test(fitted, frame, "location", "g")

    term_slice = fitted.layout.term_slices["location:g"]
    beta = np.asarray(fitted.coefficients)[term_slice]
    block = np.asarray(fitted.inference.covariance)[term_slice, term_slice]
    expected = float(beta @ np.linalg.solve(block, beta))

    assert outcome.rank == pytest.approx(2.0)
    assert outcome.statistic == pytest.approx(expected, rel=1e-8)
    assert outcome.p_value == pytest.approx(stats.chi2.sf(expected, 2.0), rel=1e-8)
    assert outcome.p_value < 1e-6


def test_wood_test_keeps_null_p_values_calibrated() -> None:
    """A pure-noise smooth must not be declared significant seed after seed."""
    accepted = 0
    for seed in range(10):
        rng = np.random.default_rng(1000 + seed)
        n = 600
        x = rng.uniform(-1.0, 1.0, n)
        z = rng.uniform(-1.0, 1.0, n)
        frame = pd.DataFrame({"x": x, "z": z})
        scale = np.exp(-1.0 + 0.5 * np.cos(1.8 * x))
        y = 0.9 * np.sin(2.4 * x) + scale * rng.standard_normal(n)
        model = model_from_templates(
            family=GaussianLS(),
            predictors=[
                Predictor("location", {"x": Spline("cr", k=8), "z": Spline("cr", k=6)}),
                Predictor("scale", {"x": Spline("cr", k=6)}),
            ],
        ).fit_reml(frame, y)
        fitted = model._require_fitted()
        outcome = term_test(fitted, frame, "location", "z")
        assert 0.0 <= outcome.p_value <= 1.0
        accepted += int(outcome.p_value > 0.01)
    assert accepted >= 8


def test_summary_table_covers_every_term_and_intercept(fit_case) -> None:
    fitted, frame = fit_case
    table = summary_table(fitted, frame)

    assert tuple(table.columns) == SUMMARY_COLUMNS
    intercepts = [state for state in fitted.layout.predictors if state.intercept_index is not None]
    assert len(table) == len(fitted.layout.term_slices) + len(intercepts)
    assert list(table["parameter"]) == sorted(table["parameter"], key=["location", "scale"].index)

    terms = table[table["term"] != "(intercept)"]
    assert set(terms["parameter"] + ":" + terms["term"]) == set(fitted.layout.term_slices)
    assert np.all((terms["p_value"] >= 0.0) & (terms["p_value"] <= 1.0))
    assert np.all(terms["rank"] > 0.0)

    smooth = table[(table["parameter"] == "location") & (table["term"] == "x")].iloc[0]
    assert smooth["edf"] == pytest.approx(fitted.inference.term_edf["location:x"])
    assert smooth["lambda"] == pytest.approx(fitted.lambdas["location:x#wiggle"])
    assert math.isnan(smooth["estimate"])
    assert math.isnan(smooth["se"])

    line = table[(table["parameter"] == "location") & (table["term"] == "w")].iloc[0]
    beta = np.asarray(fitted.coefficients)
    assert line["estimate"] == pytest.approx(beta[fitted.layout.term_slices["location:w"]][0])
    assert math.isnan(line["lambda"])
    # The scale is modelled here, so the reference is chi-square and never an F.
    assert line["rank"] == pytest.approx(1.0)
    assert line["p_value"] == pytest.approx(
        stats.chi2.sf(line["statistic"], line["rank"]), rel=1e-9
    )

    row = table[(table["parameter"] == "scale") & (table["term"] == "(intercept)")].iloc[0]
    index = fitted.layout.predictor("scale").intercept_index
    covariance = np.asarray(fitted.inference.covariance)
    assert row["estimate"] == pytest.approx(beta[index])
    assert row["se"] == pytest.approx(math.sqrt(covariance[index, index]))
    assert row["rank"] == pytest.approx(1.0)
    assert row["p_value"] == pytest.approx(
        stats.chi2.sf((beta[index] / row["se"]) ** 2, 1.0), rel=1e-8
    )
    assert row["edf"] == pytest.approx(fitted.inference.intercept_edf["scale:(intercept)"])


def test_summary_prepares_a_later_missing_term_column_before_covariance(
    fit_case,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fitted, frame = fit_case
    slices = fitted.layout.term_slices
    reordered = {
        "location:g": slices["location:g"],
        "location:w": slices["location:w"],
        **{
            name: block
            for name, block in slices.items()
            if name not in {"location:g", "location:w"}
        },
    }
    layout = dataclasses.replace(fitted.layout, term_slices=reordered)
    state = dataclasses.replace(fitted.fit_state, layout=layout)
    ordered = DenseDistributionalModel(family=fitted.family, _fit_state=state)
    calls: list[str] = []

    def covariance_spy(model, kind="fixed") -> tuple[np.ndarray, str]:
        calls.append(kind)
        return np.asarray(model.inference.covariance), kind

    monkeypatch.setattr(terms_module, "_resolved_posterior_covariance", covariance_spy)
    with pytest.raises(KeyError, match="w"):
        summary_table(ordered, frame.drop(columns="w"), covariance="corrected")

    assert calls == []


def test_interaction_term_is_tested_on_the_training_design(interaction_case) -> None:
    fitted, frame = interaction_case
    outcome = term_test(fitted, frame, "location", "x1:x2")

    assert 0.0 <= outcome.p_value <= 1.0
    assert outcome.statistic >= 0.0

    table = summary_table(fitted, frame)
    labels = table["parameter"].str.cat(table["term"], sep=":").tolist()
    assert "location:x1:x2" in labels
    # The scale predictor carries no intercept, so the table gives it no row.
    assert "scale:(intercept)" not in labels

    with pytest.raises(NotImplementedError, match="one-dimensional"):
        term_effect(fitted, frame, "location", "x1:x2")


def _superglm_p(frame, y, spec=None) -> float:
    glm = SuperGLM("gaussian", terms=[term("x", spec or Spline("ps", k=9))]).fit_reml(frame, y)
    [p] = [row.wald_p for row in glm.summary()._coef_rows if row.wald_p is not None]
    return p


@pytest.mark.parametrize(("kind", "seed"), [("skewed column", 3), ("ordered factor", 7)])
def test_a_curve_is_tested_at_its_rows_as_superglm_tests_it(kind, seed) -> None:
    """A ``SuperLSS`` smooth on a skewed column or spline-backed ordered factor would miss a real effect by testing on an even grid or level by level instead of matching ``SuperGLM`` on the fitted rows."""
    rng, n = np.random.default_rng(seed), 600
    if kind == "skewed column":
        x, spec = np.exp(rng.normal(0.0, 1.2, n)), Spline("ps", k=9)
        effect = 0.35 * np.minimum(x / 2.0, 1.0)
    else:
        levels = [f"g{j}" for j in range(1, 11)]
        at = rng.integers(0, 10, n)
        x, spec = (
            np.array(levels)[at],
            OrderedCategorical(order=levels, basis=Spline(kind="cr", k=8)),
        )
        effect = 0.2 * np.sin(0.4 * at)
    frame, y = pd.DataFrame({"x": x}), effect + rng.normal(size=n)
    expected, law = _superglm_p(frame, y, spec), GaussianLS()
    lss = SuperLSS(law, law.location(term("x", spec)), law.scale()).fit_reml(frame, y)
    assert expected < 0.05
    assert lss.term_test("location", "x").p_value == pytest.approx(expected, rel=0.2)


def test_curves_by_level_are_told_from_none() -> None:
    """The ``"fs"`` simulated test would fail to separate an active curve-by-level term from an idle one in the same fit, or vary across repeated calls."""
    rng, n = np.random.default_rng([5, 2]), 800
    levels = np.array(list("ABCDEFGH"))
    frame = pd.DataFrame(
        {"x": rng.uniform(size=n), "z": rng.uniform(size=n), "g": rng.choice(levels, n)}
    )
    height = dict(zip(levels, rng.normal(size=8), strict=True))
    y = 0.25 * frame["g"].map(height) * np.sin(6.0 * frame["z"]) + rng.normal(size=n)
    curves = [interaction(FactorSmooth(v, group="g", basis="fs", k=5)) for v in "xz"]
    law = GaussianLS()
    model = SuperLSS(law, law.location(*curves), law.scale()).fit_reml(frame, y.to_numpy())
    idle, real = (model.term_test("location", f"{v}:g:fs").p_value for v in "xz")
    assert real < 0.1 < 0.3 < idle
    assert model.term_test("location", "z:g:fs").p_value == real


def _skewed_book(n=600, seed=3, height=0.35):
    rng = np.random.default_rng(seed)
    x = np.exp(rng.normal(0.0, 1.2, n))
    return pd.DataFrame({"x": x}), height * np.minimum(x / 2.0, 1.0) + rng.normal(size=n)


def _curve_fit(frame, y, w=None, spec=None, **options) -> SuperLSS:
    law, curve = GaussianLS(), term("x", spec or Spline("ps", k=9))
    return SuperLSS(law, law.location(curve), law.scale(), **options).fit_reml(
        frame, y, sample_weight=w
    )


def test_a_frequency_weight_counts_as_so_many_rows_in_a_curves_test() -> None:
    """A frequency-weighted spline-backed ordered factor would ignore row replication counts in its curve test instead of matching expanded rows and ``SuperGLM``."""
    rng, levels = np.random.default_rng(13), [f"g{j}" for j in range(10)]
    rng.normal(size=1200)
    at = rng.integers(10, size=600)
    frame, y = pd.DataFrame({"x": np.array(levels)[at]}), 0.2 * np.sin(0.4 * at)
    y, w = y + rng.normal(size=600), np.select([at > 6, at > 1], [18, 3], 1)
    spec = OrderedCategorical(order=levels, basis=Spline(kind="cr", k=8))
    copies = np.repeat(np.arange(600), w)
    written = frame.iloc[copies].reset_index(drop=True), y[copies]
    p = _curve_fit(frame, y, w.astype(float), spec, weight_semantics="frequency").term_test(
        "location", "x"
    )
    full = _curve_fit(*written, spec=spec).term_test("location", "x")
    assert p.p_value == pytest.approx(full.p_value, rel=1e-6)
    assert p.p_value == pytest.approx(_superglm_p(*written, spec), rel=0.2)


def test_a_saved_model_tests_the_rows_it_was_fitted_on() -> None:
    """Summarising a reloaded model with its original frame including zero-weight rows would shift a curve's p-value instead of matching the fitted rows."""
    book, y = _skewed_book()
    zeros = pd.DataFrame({"x": np.full(1800, book["x"].max())})
    frame, w = pd.concat([book, zeros], ignore_index=True), np.r_[np.ones(600), np.zeros(1800)]
    model = _curve_fit(frame, np.r_[y, np.zeros(1800)], w, weight_semantics="frequency")
    saved = pickle.loads(pickle.dumps(model)).term_test("location", "x", X_train=frame).p_value
    assert saved == model.term_test("location", "x").p_value
    assert saved == pytest.approx(_superglm_p(book, y), rel=0.2)


def test_a_binned_curve_is_tested_on_its_bins() -> None:
    """A binned ``SuperLSS`` curve test would evaluate unbinned columns instead of the binned design columns used by the fit."""
    frame, y = _skewed_book()
    model = _curve_fit(frame, y, discrete=True, n_bins=10)
    fitted = model._require_fitted()
    [columns] = fitted.compiled_predictors[0].compiled.design.group_matrices
    at = fitted.layout.term_slices["location:x"]
    own = terms_module._prepare_term_test(fitted, frame, "location", "x", n_points=20)
    _, expected, _ = terms_module.wood_test_smooth(
        fitted.coefficients[at],
        columns.toarray(),
        np.asarray(fitted.inference.covariance)[at, at],
        own.alternative_edf,
        term_basis=own.term_basis,
    )
    assert model.term_test("location", "x").p_value == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("how", ["every row", "binned", "zero-weight rows"])
def test_a_curves_rows_count_by_their_information(how) -> None:
    """A curve's p-value would ignore sample weights and fitted spread instead of weighting each row by its location information ``w / scale**2`` (across unbinned, binned and zero-weight fits)."""
    rng, n = np.random.default_rng(1), 400
    x, w = np.round(rng.beta(1, 3, n), 2), rng.choice([1.0, 9.0], n)
    y = 0.15 * np.sin(6 * x) + np.exp(2 * x - 1) * rng.normal(size=n) / np.sqrt(w)
    if how == "zero-weight rows":
        x, y, w = np.r_[x, x], np.r_[y, y + 9.0], np.r_[w, 0.0 * w]
    law, frame, curve = GaussianLS(), pd.DataFrame({"x": x}), term("x", Spline("cr", k=8))
    model = SuperLSS(law, law.location(curve), law.scale(curve), discrete=how == "binned")
    fitted = model.fit_reml(frame, y, sample_weight=w)._require_fitted()
    at = fitted.layout.term_slices["location:x"]
    [columns] = fitted.compiled_predictors[0].compiled.design.group_matrices
    own = terms_module._prepare_term_test(fitted, frame, "location", "x", n_points=20)
    information = w / model.predict_parameters(frame)["scale"].to_numpy() ** 2
    _, expected, _ = terms_module.wood_test_smooth(
        fitted.coefficients[at],
        np.sqrt(information[:n, None]) * columns.toarray()[:n],
        np.asarray(fitted.inference.covariance)[at, at],
        own.alternative_edf,
        term_basis=own.term_basis,
    )
    assert model.term_test("location", "x").p_value == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("pair", [[1.0, 3.0], [2.0, 2.0]], ids=["unequal", "equal"])
def test_case_weights_leave_curves_by_level_without_a_p_value(pair) -> None:
    """An ``"fs"`` term under non-unit case weights would report an uncalibrated p-value instead of withholding the test with a note, whereas frequency weights keep a valid p-value."""
    rng, n = np.random.default_rng(522), 240
    frame = pd.DataFrame({"x": rng.random(n), "g": rng.choice(list("ABC"), n)})
    curves = interaction(FactorSmooth("x", group="g", basis="fs", k=5))
    law, w, y = GaussianLS(), np.tile(pair, n // 2), rng.normal(size=n)
    for semantics in ("case", "frequency"):
        model = SuperLSS(law, law.location(curves), law.scale(), weight_semantics=semantics)
        model.fit(frame, y, sample_weight=w, lambdas=3.0)
        outcome = model.term_test("location", "x:g:fs")
        assert np.isnan(outcome.p_value) == (semantics == "case")
        assert ("case weights other than 1" in outcome.note) == (semantics == "case")
        assert ("case weights other than 1" in str(model.summary())) == (semantics == "case")


def test_the_simulated_test_is_run_once_on_few_choices_of_variance(monkeypatch) -> None:
    """Repeated summaries would re-simulate an ``"fs"`` test, or high difference orders would search exponentially many penalty combinations instead of grouping penalties from the third onward."""
    rng, n = np.random.default_rng(4), 300
    frame = pd.DataFrame({"x": rng.random(n), "g": rng.choice(list("ABC"), n)})
    curves = interaction(FactorSmooth("x", group="g", basis="fs", k=8, m=4))
    law = GaussianLS()
    model = SuperLSS(law, law.location(curves), law.scale())
    model.fit(frame, rng.normal(size=n), lambdas=3.0)
    real, calls, work = terms_module._drawn_curves_test, [], []
    eigh = np.linalg.eigh

    def counted(*args):
        calls.append(len(args[-1]))
        with monkeypatch.context() as patch:
            patch.setattr(np.linalg, "eigh", lambda *a, **k: work.append(1) or eigh(*a, **k))
            return real(*args)

    monkeypatch.setattr(terms_module, "_drawn_curves_test", counted)
    first, second = model.summary(), model.summary()
    assert calls == [5] and len(work) <= 9
    pd.testing.assert_frame_equal(first, second)


def test_the_simulated_test_does_not_read_signs(monkeypatch) -> None:
    """Simulated ``"fs"`` p-values must not follow eigensolver or basis-column signs,
    which moved one unchanged fit between 0.0177 and 0.0207 across builds and row orders."""
    rng = np.random.default_rng(0)
    rows, on = rng.normal(size=(60, 8)), np.repeat([[1.0, 0.0], [0.0, 1.0]], 4, axis=1)
    penalties = [np.diag(at) for at in on]
    block = np.linalg.inv(rows.T @ rows + 20.0 * sum(penalties))
    beta, own = block @ rows.T @ rng.normal(size=60), block @ rows.T @ rows
    eigh, tests = np.linalg.eigh, [terms_module._drawn_curves_test(beta, block, own, penalties)]
    for sign, column in rng.choice([-1.0, 1.0], (5, 2, 8)):
        turn = np.outer(column, column)
        with monkeypatch.context() as patch:
            patch.setattr(np.linalg, "eigh", lambda a: (eigh(a)[0], eigh(a)[1] * sign))
            tests.append(
                terms_module._drawn_curves_test(beta * column, block * turn, own * turn, penalties)
            )
    assert 0.01 < tests[0][2] < 0.99
    assert {p_value for _, _, p_value in tests} == {tests[0][2]}


def test_row_order_and_level_names_leave_the_test_of_a_balanced_sz_term() -> None:
    """Balanced ``"sz"`` smooths repeat every eigenvalue; shuffling rows or renaming levels must
    leave the statistic and p-value unchanged rather than moving them across 0.05."""
    rng = np.random.default_rng(40)
    x, level = np.tile(np.linspace(-1.0, 1.0, 40), 4), np.repeat(np.arange(4), 40)
    y, tests = rng.normal(size=160), []
    for names in ("ABCD", "ABCD", "ABCD", "CADB"):
        rows = rng.permutation(160) if tests else np.arange(160)
        frame = pd.DataFrame({"x": x, "g": np.array(list(names))[level]}).iloc[rows]
        family = GaussianLS()
        curves = interaction(FactorSmooth("x", group="g", k=6, basis="sz"))
        model = SuperLSS(family, family.location(s("x", kind="ps", k=6), curves), family.scale())
        model.fit(frame.reset_index(drop=True), y[rows], lambdas=15.0, inner_tol=1e-9)
        test = model.term_test("location", "x:g:sz")
        tests.append((test.statistic, test.p_value))
    np.testing.assert_allclose(tests, np.tile(tests[0], (4, 1)), rtol=1e-8)


def test_test_rank_is_woods_alternative_edf(fit_case) -> None:
    """Wood (2013) section 2.4: the rank is ``sum diag(2F - FF)``, not ``tr F``."""
    fitted, frame = fit_case
    influence = np.asarray(fitted.inference.influence)
    term_slice = fitted.layout.term_slices["location:x"]
    edf = fitted.inference.term_edf["location:x"]
    alternative = 2.0 * edf - float(np.trace(influence[term_slice, :] @ influence[:, term_slice]))

    outcome = term_test(fitted, frame, "location", "x")
    # The two candidate rules must be far enough apart here that the assertion
    # below is about the rule and not about floating point.
    assert alternative - edf > 0.1
    assert outcome.rank == pytest.approx(alternative, rel=1e-9)
    assert outcome.edf == pytest.approx(edf)


def test_the_smooth_test_is_told_the_scale_is_modelled(fit_case, monkeypatch) -> None:
    """A modelled scale means a chi-square reference, never an F reference."""
    from superglm.distributional import terms as module

    fitted, frame = fit_case
    seen: dict[str, float] = {}
    real = module.wood_test_smooth

    def spy(beta, design, block, edf1, res_df, **kwargs):
        seen["res_df"] = float(res_df)
        assert np.shape(kwargs.get("term_basis")) == (beta.size, beta.size)
        return real(beta, design, block, edf1, res_df, **kwargs)

    monkeypatch.setattr(module, "wood_test_smooth", spy)
    term_test(fitted, frame, "location", "x")
    assert seen["res_df"] <= 0.0


def test_helper_guards_hold_their_edges(fit_case, absorbed_case, specials_case) -> None:
    from superglm.distributional import terms as module

    fitted, _ = fit_case
    absorbed, _ = absorbed_case
    with_specials, _ = specials_case

    class _Unlinked:
        pass

    class _WrongShape:
        def deriv_inverse(self, eta):
            return np.ones(1)

    assert module._term_kind(_Unlinked()) == "other"
    assert module._is_shifted_log_link(_Unlinked()) is False
    assert module._is_shifted_log_link(_WrongShape()) is False
    assert module._level_domain(_Unlinked()) is None

    class _Ordered:
        _ordered_levels = ("low", "high")

    assert module._level_domain(_Ordered()) == ("low", "high")

    with pytest.raises(KeyError, match="unknown predictor"):
        module._compiled_spec(fitted, "nope", "x")
    with pytest.raises(ValueError, match="materially negative"):
        module._band_variance(DesignRows(np.eye(2), np.arange(2), (), 2), -np.eye(2))
    assert module._block_wald(np.zeros(2), np.zeros((2, 2)), 1e-6) == (0.0, 0.0, 1.0)
    assert module.json_number(float("nan")) is None
    assert module._json_array(None) is None
    assert module._special_domain(_Unlinked()) == ()
    assert module._summary_label("band") == "band"

    # The absorption note is a conjunction: an estimable term, a term with no
    # levels, and a level term no interaction is built on each read as silence.
    ones = np.ones(1)
    assert module._absorption_note(fitted, "location", "g", 1.0, ones) == ""
    assert module._absorption_note(fitted, "location", "g", 0.0, np.zeros(1)) == ""
    assert module._absorption_note(fitted, "location", "x", 0.0, ones) == ""
    assert module._absorption_note(with_specials, "location", "band", 0.0, ones) == ""
    assert module._interaction_on(absorbed, "location", "unrelated") is None


def test_a_level_whose_error_ran_away_hides_no_other() -> None:
    """One level with a runaway standard error would push a strongly significant level (z = 5) below the rank cutoff, leaving the factor's joint test at p = 1."""
    from superglm.distributional.terms import _block_wald

    errors = np.array([0.1, 1e6, 0.0])
    statistic, rank, p_value = _block_wald(np.array([0.5, 3.0, 0.0]), np.diag(errors**2), 1e-7)
    assert (statistic, rank) == (pytest.approx(25.0), 2.0) and p_value < 1e-5


def test_unknown_parameter_and_term_are_refused(fit_case) -> None:
    fitted, frame = fit_case

    with pytest.raises(KeyError, match="nope"):
        term_effect(fitted, frame, "nope", "x")
    with pytest.raises(KeyError, match="location:nope"):
        term_test(fitted, frame, "location", "nope")
    with pytest.raises(ValueError, match="n_points"):
        term_effect(fitted, frame, "location", "x", n_points=1)
    with pytest.raises(ValueError, match="n_points"):
        term_test(fitted, frame, "location", "x", n_points=1)
    with pytest.raises(ValueError, match="alpha"):
        term_effect(fitted, frame, "location", "x", alpha=1.5)


# --------------------------------------------------------------------------- #
# Special levels and absorbed level terms
# --------------------------------------------------------------------------- #


def test_special_levels_carry_their_own_effect_and_error(specials_case) -> None:
    """A free special level reads its own coefficient, not the smooth's zero."""
    fitted, frame = specials_case
    effect = term_effect(fitted, frame, "location", "band")

    assert effect.kind == "categorical"
    assert effect.levels == (*_SPECIAL_LEVELS, "MISSING")
    assert effect.special == (False, False, False, False, False, True)

    # Its own coefficient, read against the reference level as every other level is.
    smooth_slice = fitted.layout.term_slices["location:band"]
    special_slice = fitted.layout.term_slices["location:band:special"]
    beta = np.asarray(fitted.coefficients)
    coefficient = float(beta[special_slice][0])
    assert abs(coefficient) > 0.1
    base = fitted.compiled_predictors[0].compiled.specs["band"]._base_level
    _, state, _ = terms_module._resolve_term(fitted, "location", "band")
    rows = frame.iloc[[0, 0]].assign(band=[base, "MISSING"]).reset_index(drop=True)
    design = terms_module._term_design(fitted, rows, state, smooth_slice, special_slice)
    contrast = float((design[1] - design[0]) @ np.r_[beta[smooth_slice], beta[special_slice]])
    assert float(design[1][-1]) == 1.0
    assert float(effect.effect[-1]) == pytest.approx(contrast)
    assert float(effect.se[-1]) > 0.0
    assert float(effect.lower[-1]) < contrast < float(effect.upper[-1])
    assert np.all(effect.se[:-1] >= 0.0)

    assert effect.edf == pytest.approx(
        fitted.inference.term_edf["location:band"]
        + fitted.inference.term_edf["location:band:special"]
    )


def test_special_flags_serialise_beside_the_levels(specials_case) -> None:
    fitted, frame = specials_case
    payload = term_effect(fitted, frame, "location", "band", simultaneous=False).to_json()

    assert payload["special"] == [False, False, False, False, False, True]
    assert payload["levels"][-1] == "MISSING"
    assert json.loads(json.dumps(payload)) == payload


def test_a_term_without_special_levels_reports_none(fit_case) -> None:
    fitted, frame = fit_case
    effect = term_effect(fitted, frame, "location", "g", simultaneous=False)

    assert effect.special is None
    assert effect.to_json()["special"] is None
    assert effect.edf == pytest.approx(fitted.inference.term_edf["location:g"])


def test_summary_table_labels_the_special_block(specials_case) -> None:
    fitted, frame = specials_case
    table = summary_table(fitted, frame)

    assert "band:special" not in set(table["term"])
    row = table[table["term"] == "band (special level)"]
    assert len(row) == 1
    special_slice = fitted.layout.term_slices["location:band:special"]
    assert float(row["estimate"].iloc[0]) == pytest.approx(
        float(np.asarray(fitted.coefficients)[special_slice][0])
    )
    assert float(row["se"].iloc[0]) > 0.0
    assert set(table["note"]) == {""}


def test_summary_table_keeps_the_level_term_an_sz_smooth_aliases(absorbed_case) -> None:
    """sz on fs's natural parameterization (one-engine design section 3.5, decision 5).

    Each level's constant is then one unpenalized coordinate, exactly collinear
    with the level term's indicators, and the rank decision keeps the level
    term and drops the smooth's constants: ``g`` carries the level effect with
    its full ``K - 1`` EDF (an unpenalized retained column contributes exactly
    one) and the smooth carries the shapes, so no row is absorbed.  On the raw
    basis the same alias split between the two terms by seed and lambda --
    ``g`` kept 0 to ``K - 1`` columns over 12 seeds x 2 lambdas, K = 3 to 6 --
    and this fixture happened to give ``g`` none.

    Because the split between ``g`` and the smooth's level constants is not uniquely
    determined by the rows, ``g`` has blank standard errors and no test, while the
    smooth keeps its own test.
    """
    from superglm.distributional import terms as module

    fitted, frame = absorbed_case
    table = summary_table(fitted, frame)

    assert fitted.inference.term_edf["location:g"] == pytest.approx(2.0, abs=1e-12)
    kept = table[(table["parameter"] == "location") & (table["term"] == "g")].iloc[0]
    assert kept["note"] == module.UNTOLD_NOTE and np.isnan(kept["statistic"])
    assert set(table["note"]) == {"", module.UNTOLD_NOTE}
    assert table.loc[table["term"] == "x:g:sz", "statistic"].item() > 0.0
    # The location intercept is aliased with the base level's smooth constant; scale's is identified.
    assert np.isnan(table.loc[table["term"] == "(intercept)", "se"]).tolist() == [True, False]
    # The note itself: a level term left with no estimable direction names the
    # interaction that spans it.
    assert module._absorption_note(fitted, "location", "g", 0.0, np.ones(1)) == "absorbed by x:g:sz"


def test_absorption_note_finds_the_interaction_on_integer_labels() -> None:
    """The note's feature text resolves to the label the interaction's parents hold."""
    from superglm.distributional import terms as module

    rng = np.random.default_rng(1)
    n = 900
    x = rng.uniform(-1.0, 1.0, n)
    g = rng.choice(["a", "b", "c"], n)
    level = pd.Series(g).map({"a": 0.4, "b": -0.3, "c": 0.0}).to_numpy()
    frame = pd.DataFrame({0: x, 1: g})
    y = 0.7 * np.sin(2.2 * x) + level + level * x + 0.3 * rng.standard_normal(n)
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor(
                "location",
                {0: Spline("cr", k=6), 1: Categorical()},
                interaction_specs={"0:1:sz": FactorSmooth(0, group=1, basis="sz", k=6)},
            ),
            Predictor("scale", {}),
        ],
    ).fit(frame, y, lambdas={"location:0#wiggle": 1.0, "location:0:1:sz#wiggle": 1.0})
    fitted = model._require_fitted()
    for feature in (1, "1"):
        assert module._interaction_on(fitted, "location", feature) == "0:1:sz"
    assert module._absorption_note(fitted, "location", "1", 0.0, np.ones(1)) == "absorbed by 0:1:sz"


@pytest.mark.parametrize("folds", [False, True])
def test_a_terms_own_columns_are_the_ones_its_whole_predictor_gives(
    absorbed_case, monkeypatch, folds
):
    """Single-term designs match the whole predictor's columns, including folding ``sz`` terms.

    Dropping a folding ``sz`` term when building ``g``'s columns alone would produce wrong curve
    values and rating tables for absorbed group terms in SuperLSS.
    """
    from superglm.distributional import prediction_design
    from superglm.distributional import terms as module

    fitted, frame = absorbed_case
    state, built = fitted.layout.predictor("location"), []
    assign = prediction_design._assign_term

    def recorded(*args, term_name):
        built.append(term_name)
        assign(*args, term_name=term_name)

    monkeypatch.setattr(prediction_design, "_assign_term", recorded)
    monkeypatch.setattr(FactorSmooth, "_folds_group_term", property(lambda _: folds))
    for name, read in (("x", ["x"]), ("g", ["g", "x:g:sz"] if folds else ["g"])):
        block = fitted.layout.term_slices[f"location:{name}"]
        whole = np.asarray(module._term_rows(fitted, frame, state, block))
        built.clear()
        alone = np.asarray(module._term_rows(fitted, frame, state, block, term=name))
        np.testing.assert_array_equal(alone, whole)
        assert built == read


def test_corrected_covariance_without_retained_rows_discloses_fixed_bands(fit_case) -> None:
    fitted, frame = fit_case
    compact_state = dataclasses.replace(fitted.fit_state, retained_rows=None)
    compact = DenseDistributionalModel(family=fitted.family, _fit_state=compact_state)

    with pytest.warns(ConvergenceWarning, match="unavailable.*retained training rows"):
        effect = term_effect(compact, frame, "location", "x", covariance="corrected", n_points=8)
    fixed = term_effect(fitted, frame, "location", "x", covariance="fixed", n_points=8)
    assert effect.covariance_kind == "fixed"
    np.testing.assert_array_equal(effect.se, fixed.se)


def _mixture_tail(statistic: float, weights: np.ndarray) -> float:
    """``P[sum(w chi2_1) > statistic]`` by simulation, to about 0.0005."""
    draws = np.random.default_rng(0).chisquare(1.0, (200_000, weights.size)) @ weights
    return float(np.mean(draws > statistic))


def _random_effect_case(levels: int, rows: int, sd: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    g, x = rng.integers(0, levels, rows), rng.uniform(size=rows)
    y = rng.normal(0.0, sd, levels)[g] + np.sin(3.0 * x) + rng.normal(size=rows)
    frame = pd.DataFrame({"g": g.astype(str), "x": x})
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor("location", {"g": RandomEffect(), "x": Spline(n_knots=6)}),
            Predictor("scale", {}),
        ],
    ).fit_reml(frame, y)
    return model._require_fitted(), frame


def test_a_shrunk_random_effect_is_tested_against_what_shrinkage_leaves() -> None:
    """``b' V^-1 b`` against the eigenvalues of ``I - lambda V`` (Wood 2013, Biometrika 100(4))."""
    fitted, frame = _random_effect_case(50, 2000, 0.1)
    test = term_test(fitted, frame, "location", "g")

    at = fitted.layout.term_slices["location:g"]
    beta, block = fitted.fitted_result.coefficients[at], fitted.inference.covariance[at, at]
    (strength,) = term_effect(fitted, frame, "location", "g").lambdas.values()
    weights = 1.0 - strength * np.linalg.eigvalsh(block)
    assert test.statistic == pytest.approx(beta @ np.linalg.solve(block, beta), rel=1e-8)
    assert test.rank == test.edf == pytest.approx(np.sum(weights), rel=1e-6)
    assert test.p_value == pytest.approx(_mixture_tail(test.statistic, weights), abs=0.002)
    assert test.p_value < 0.05
    row = summary_table(fitted, frame).query("term == 'g'").iloc[0]
    assert (row["rank"], row["p_value"], row["note"]) == (test.rank, test.p_value, "")


def test_a_random_effects_p_value_is_small_for_an_effect_and_not_for_none() -> None:
    fitted, frame = _random_effect_case(200, 4000, 0.2)
    test = term_test(fitted, frame, "location", "g")
    assert test.p_value < 1e-6 and stats.chi2.sf(test.statistic, 200) > 0.01

    fitted, frame = _random_effect_case(50, 2000, 0.0, seed=11)
    test = term_test(fitted, frame, "location", "g")
    assert test.edf > 1.0
    assert 0.1 < test.p_value < 0.9


def test_a_strong_random_effect_is_tested_on_every_level() -> None:
    """The levels' common shift varies 10,000 times as much as their differences, which the test
    of them all must not take for rounding."""
    rng = np.random.default_rng(1)
    g = rng.integers(0, 20, 2000)
    frame = pd.DataFrame({"g": g.astype(str)})
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[Predictor("location", {"g": RandomEffect()}), Predictor("scale", {})],
    ).fit_reml(frame, rng.normal(size=20)[g] + rng.normal(0.0, 0.01, 2000))
    test = term_test(model._require_fitted(), frame, "location", "g")
    assert test.statistic > 1e6 and test.p_value == 0.0


def test_a_rare_level_hides_no_other_from_the_test_in_a_large_model() -> None:
    """Kills a rank tolerance that grows with the model's whole EDF: beside 40 levels of a random
    effect, a level of next to no weight left the other out of the test."""
    rng = np.random.default_rng(2)
    rows = 2000
    c, g = rng.integers(0, 2, rows), rng.integers(0, 40, rows)
    c[0] = 2
    weights = np.ones(rows)
    weights[0] = 5e-4
    y = rng.normal(size=40)[g] + 0.2 * c + rng.normal(size=rows)
    frame = pd.DataFrame({"c": np.array(["a", "b", "z"])[c], "g": g.astype(str)})
    family = GaussianLS()
    model = SuperLSS(family, family.location(cat("c"), re("g")), family.scale())
    fitted = model.fit_reml(frame, y, sample_weight=weights)._require_fitted()
    at = fitted.layout.term_slices["location:c"]
    beta, block = fitted.fitted_result.coefficients[at], fitted.inference.covariance[at, at]
    test = term_test(fitted, frame, "location", "c")
    assert test.rank == 2.0
    assert test.statistic == pytest.approx(beta @ np.linalg.solve(block, beta), rel=1e-6)


def test_a_random_effect_kept_as_an_arrow_is_tested_as_one_on_full_matrices(monkeypatch) -> None:
    """Kills a second effect read at the arrow's levels, and a summary that forms their block."""
    rng = np.random.default_rng(3)
    rows, levels = 6000, 60
    share = rng.lognormal(0.0, 1.0, levels)
    g, x = rng.choice(levels, rows, p=share / share.sum()), rng.uniform(size=rows)
    mean = np.exp(np.sin(3.0 * x) - 0.5 + rng.normal(0.0, 0.08, levels)[g])
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float)
    frame = pd.DataFrame({"x": x, "g": g.astype(str), "h": rng.integers(0, 8, rows).astype(str)})
    tests = {}
    for threshold in (levels + 1, levels):
        monkeypatch.setattr(chunks, "LARGE_EFFECT_LEVELS", threshold)
        family = NegativeBinomialLS()
        model = SuperLSS(
            family, family.mean(s("x", k=6), re("g"), re("h")), family.theta(), discrete=True
        ).fit_reml(frame, y)
        fitted = model._require_fitted()
        formed = Arrow.conversions
        kind = type(kept(fitted.inference, "covariance"))
        tests[kind] = [term_test(fitted, frame, "mean", name) for name in "gh"]
        assert Arrow.conversions == formed
    full, arrow = tests[np.ndarray], tests[ArrowInverse]
    for one, other in zip(full, arrow, strict=True):
        assert other.rank == other.edf
        assert other.statistic == pytest.approx(one.statistic, rel=1e-4)
        assert other.rank == pytest.approx(one.rank, rel=1e-4)
        assert other.p_value == pytest.approx(one.p_value, rel=1e-3)
    assert 0.001 < full[0].p_value < full[1].p_value < 0.2


def test_a_curve_with_a_negative_direction_keeps_its_p_value() -> None:
    """A curve whose observed information block has a negative direction would collapse to rank 0 and p-value 1 (instead of ~0.07, matching the near-linear fit's ~0.08) or change p-value when refitted in a different spline basis (``penalty="none"``)."""
    rng, n, law = np.random.default_rng(92), 100, NegativeBinomialLS()
    frame = pd.DataFrame({"x": rng.beta(1, 3, n)})
    y = rng.poisson(2 * rng.pareto(1.5, n)).astype(float)
    curve, same, line = (
        SuperLSS(law, mean=[], theta=[shape]).fit(frame, y, lambdas=3.0)
        for shape in (*(term("x", Spline("cr", k=8, penalty=k)) for k in ("ssp", "none")), "x")
    )
    fitted = curve._require_fitted()
    at = fitted.layout.term_slices["theta:x"]
    size = np.linalg.eigvalsh(np.asarray(fitted.result.terminal_data_curvature)[at, at])
    assert size[0] < -0.02 * size[-1]
    found, again, straight = (m.term_test("theta", "x").p_value for m in (curve, same, line))
    assert found == pytest.approx(straight, abs=0.03)
    assert found == pytest.approx(again, abs=1e-6)


def test_a_curve_with_a_negative_edf_has_no_test() -> None:
    """A converged fit whose curve has a negative EDF would report statistic 0 and p-value 1 instead of withholding the test with ``NaN`` and ``NO_RANK_NOTE`` in ``term_test()`` and ``summary()``."""
    rng, law = np.random.default_rng(12021), NegativeBinomialLS()
    frame = pd.DataFrame({"x": rng.beta(1, 3, 120)})
    y = rng.negative_binomial(1.5, 1.5 / 3.5, 120).astype(float)
    model = SuperLSS(law, mean=[], theta=[term("x", Spline("cr", k=8))]).fit(frame, y, lambdas=3.16)
    test, row = model.term_test("theta", "x"), model.summary().iloc[-1]
    assert model.result_.converged and test.edf < -0.5
    assert np.isnan([test.statistic, test.rank, test.p_value]).all()
    assert row[["statistic", "rank", "p_value"]].isna().all()
    assert test.note == terms_module.NO_RANK_NOTE and test.note in row["note"]


def test_a_free_curve_beside_a_binding_rule_is_tested_on_one_fit() -> None:
    """A free curve beside a binding fit-time shape rule would mix the unconstrained covariance with the constrained information and EDF (shifting the p-value from ~0.046 to ~0.076) instead of taking all three from the unconstrained fit."""
    rng, law = np.random.default_rng(6), GaussianLS()
    x, z = rng.beta(1.3, 1.2, 400), rng.random(400)
    frame, noise = pd.DataFrame({"x": x, "z": z}), rng.normal(size=400)
    y = 2 * np.exp(-6 * x) + 0.06 * np.sin(8 * z) + (0.01 + np.exp(2 * x - 1.5)) * noise
    ruled, free = (
        SuperLSS(
            law,
            location=[term("x", Spline("cr", k=7, constraint=rule)), term("z", Spline("cr", k=7))],
            scale=[term("x", Spline("cr", k=7))],
        )
        .fit(frame, y, lambdas=2.0)
        ._require_fitted()
        for rule in (Constraint.fit.increasing, None)
    )
    at = free.layout.term_slices["location:z"]
    influence = np.asarray(free.inference.influence)
    _, expected, _ = terms_module.wood_test_smooth(
        ruled.coefficients[at],
        np.linalg.cholesky(np.asarray(free.result.terminal_data_curvature)[at, at]).T,
        np.asarray(free.inference.covariance)[at, at],
        np.trace((2 * influence - influence @ influence)[at, at]),
        term_basis=terms_module._prepare_term_test(
            ruled, frame, "location", "z", n_points=20
        ).term_basis,
    )
    found = terms_module.term_test(ruled, frame, "location", "z").p_value
    assert found == pytest.approx(expected, rel=1e-6)
