"""Compact covariance and retained-state tests for random effects."""

from __future__ import annotations

import functools
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.optimize

import superglm.model.state_ops as state_ops
from superglm import FactorSmooth, LambdaPolicy, Numeric, RandomEffect, Spline, SuperGLM
from superglm.distributions import _VARIANCE_FLOOR, Binomial, Gamma, Gaussian, clip_mu
from superglm.inference.covariance import (
    StructuredCovarianceAccessor,
    StructuredSlopeCovarianceAccessor,
)
from superglm.inference.random_effects import (
    RandomEffectResult,
    vectorized_conditional_unpooled_effect,
)
from superglm.links import IdentityLink, LogitLink, LogLink, stabilize_eta
from superglm.solvers._structured.state import (
    StructuredLinearSystemState,
)
from tests._traced_memory import own_traced_peak


def _fit_pair(
    *,
    retain_fit_state: bool = True,
    n_levels: int = 18,
    fit_dense: bool = True,
    max_reml_iter: int = 7,
) -> tuple[SuperGLM | None, SuperGLM, pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(862)
    repeats = 18
    codes = np.repeat(np.arange(n_levels), repeats)
    rng.shuffle(codes)
    x = rng.normal(size=len(codes))
    exposure = rng.uniform(0.5, 1.8, size=len(codes))
    effects = rng.normal(scale=0.3, size=n_levels)
    y = rng.poisson(exposure * np.exp(-0.3 + 0.2 * x + effects[codes])).astype(float)
    X = pd.DataFrame(
        {
            "x": x,
            "broker": np.array([f"b{i}" for i in codes], dtype=object),
        }
    )
    common = {
        "family": "poisson",
        "features": {"x": Numeric(), "broker": RandomEffect()},
        "selection_penalty": 0,
        "retain_fit_state": retain_fit_state,
    }
    dense = SuperGLM(**common, direct_solve="gram") if fit_dense else None
    structured = SuperGLM(**common, direct_solve="structured")
    if dense is not None:
        dense.fit_reml(X, y, offset=np.log(exposure), max_reml_iter=max_reml_iter)
    structured.fit_reml(
        X,
        y,
        offset=np.log(exposure),
        max_reml_iter=max_reml_iter,
    )
    return dense, structured, X, y, exposure


_shared_pair = functools.cache(_fit_pair)


def test_random_effect_generic_term_surfaces_are_consistent():
    import matplotlib

    matplotlib.use("Agg")
    _, model, X, _, _ = _shared_pair(fit_dense=False, max_reml_iter=2)
    group = next(group for group in model._groups if group.name == "broker")

    term = model.term_inference("broker")
    assert term.kind == "categorical"
    assert term.levels == model._specs["broker"]._levels
    np.testing.assert_allclose(term.log_relativity, model.result.beta[group.sl])
    assert term.centering_mode == "population_zero"

    rel = model.relativities(with_se=True)["broker"]
    assert list(rel["level"]) == term.levels
    np.testing.assert_allclose(rel["log_relativity"], term.log_relativity)

    selected = model.plot_data(terms="broker", ci="pointwise")
    default = model.plot_data(ci=None)
    assert selected["terms"][0]["name"] == "broker"
    assert any(item["name"] == "broker" for item in default["terms"])

    axes = model.plot(terms="broker", ci=None)
    assert axes is not None
    default_axes = model.plot(ci=None)
    assert default_axes is not None

    assert model.summary()["fit"]["n_obs"] == len(X)
    assert np.all(np.isfinite(model.predict(X.iloc[:5])))
    restored = pickle.loads(pickle.dumps(model))
    restored_term = restored.term_inference("broker")
    np.testing.assert_allclose(restored_term.log_relativity, term.log_relativity)


def test_large_random_effect_generic_term_surfaces_use_covariance_diagonal(monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, model, _, _, exposure = _shared_pair(
        fit_dense=False,
        n_levels=270,
        max_reml_iter=2,
    )
    report = model.random_effects("broker", exposure=exposure)
    covariance, _ = model._coef_covariance
    assert isinstance(covariance, StructuredSlopeCovarianceAccessor)
    original_selected_block = covariance.selected_block

    def fail_selected_block(indices):
        if len(indices) > 256:
            raise AssertionError("full covariance block requested")
        return original_selected_block(indices)

    monkeypatch.setattr(covariance, "selected_block", fail_selected_block)

    term = model.term_inference("broker")
    assert term.se_log_relativity is not None
    np.testing.assert_allclose(
        term.se_log_relativity,
        report.table["posterior_se"].to_numpy(),
        rtol=2e-10,
        atol=2e-10,
    )

    relativities = model.relativities(with_se=True)["broker"]
    np.testing.assert_allclose(
        relativities["se_log_relativity"].to_numpy(),
        report.table["posterior_se"].to_numpy(),
        rtol=2e-10,
        atol=2e-10,
    )

    plot_data = model.plot_data(terms="broker")
    assert plot_data["terms"][0]["name"] == "broker"
    axes = model.plot(terms="broker")
    assert axes is not None
    plt.close("all")


@pytest.mark.parametrize("direct_solve", ["gram", "auto"])
def test_released_random_effect_report_is_backend_neutral(direct_solve: str):
    rng = np.random.default_rng(81)
    codes = np.repeat(np.arange(12), 10)
    X = pd.DataFrame({"group": np.array([f"g-{code}" for code in codes], dtype=object)})
    y = rng.normal(size=len(codes))
    model = SuperGLM(
        family="gaussian",
        features={"group": RandomEffect(lambda_policy=LambdaPolicy.fixed(1.2))},
        selection_penalty=0.0,
        direct_solve=direct_solve,
        retain_fit_state=False,
    ).fit_reml(X, y)

    assert model.result.direct_backend == "gram"
    report = model.random_effects("group")
    restored = pickle.loads(pickle.dumps(model)).random_effects("group")
    pd.testing.assert_frame_equal(restored.table, report.table)


def test_explicit_random_effect_rows_must_reproduce_training_inputs():
    _, model, X, y, exposure = _fit_pair(
        retain_fit_state=False,
        fit_dense=False,
        max_reml_iter=2,
    )
    weights = np.ones(len(y))
    offset = np.log(exposure)

    report = model.random_effects(
        "broker",
        X=X.copy(),
        y=y.copy(),
        sample_weight=weights,
        offset=offset,
    )
    assert report.diagnostics["row_source"] == "fit"

    changed_y = y.copy()
    changed_y[0] += 1.0
    with pytest.raises(ValueError, match="must reproduce fitted training rows"):
        model.random_effects(
            "broker",
            X=X,
            y=changed_y,
            sample_weight=weights,
            offset=offset,
        )

    evaluation = X.iloc[: len(X) // 2]
    with pytest.raises(ValueError, match="must reproduce fitted training rows"):
        model.random_effects(
            "broker",
            X=evaluation,
            y=y[: len(evaluation)],
            sample_weight=weights[: len(evaluation)],
            offset=offset[: len(evaluation)],
        )

    changed_weights = weights.copy()
    changed_weights[0] = 2.0
    with pytest.raises(ValueError, match="must reproduce fitted training rows"):
        model.random_effects(
            "broker",
            X=X,
            y=y,
            sample_weight=changed_weights,
            offset=offset,
        )

    changed_offset = offset.copy()
    changed_offset[0] += 0.1
    with pytest.raises(ValueError, match="must reproduce fitted training rows"):
        model.random_effects(
            "broker",
            X=X,
            y=y,
            sample_weight=weights,
            offset=changed_offset,
        )


def test_structured_selected_covariance_matches_dense_augmented_inverse(monkeypatch):
    dense, structured, _, _, _ = _fit_pair()
    assert dense is not None

    def fail_dense_legacy(*_args, **_kwargs):
        raise AssertionError("structured inference rebuilt a dense coefficient system")

    monkeypatch.setattr(state_ops, "_legacy_active_state", fail_dense_legacy)

    dense_augmented = dense._fit_inference_info["XtWX_inv_aug"]
    compact_info = structured._fit_inference_info
    compact = compact_info["XtWX_inv_aug"]

    assert isinstance(structured._linear_system_state, StructuredLinearSystemState)
    assert isinstance(compact, StructuredCovarianceAccessor)

    # Intercept, the numeric slope, and a few random-effect levels exercise
    # every augmented covariance block without asking for the full K x K block.
    selected = np.array([0, 1, 2, 5, 9], dtype=np.intp)
    np.testing.assert_allclose(
        compact.selected_block(selected),
        dense_augmented[np.ix_(selected, selected)],
        rtol=3e-8,
        atol=3e-9,
    )
    np.testing.assert_allclose(
        compact.selected_diagonal(selected),
        np.diag(dense_augmented)[selected],
        rtol=3e-8,
        atol=3e-9,
    )

    slope_indices = np.array([0, 1, 4, 8], dtype=np.intp)
    np.testing.assert_allclose(
        compact.slopes.selected_block(slope_indices),
        dense_augmented[1:, 1:][np.ix_(slope_indices, slope_indices)],
        rtol=3e-8,
        atol=3e-9,
    )
    np.testing.assert_allclose(
        compact.intercept_cross(slope_indices),
        dense_augmented[0, 1:][slope_indices],
        rtol=3e-8,
        atol=3e-9,
    )
    assert compact.intercept_variance() == pytest.approx(
        dense_augmented[0, 0],
        rel=3e-8,
        abs=3e-9,
    )
    assert compact_info["group_edf_map"]["broker"] == pytest.approx(
        dense._fit_inference_info["group_edf_map"]["broker"],
        rel=3e-8,
        abs=3e-9,
    )


def test_structured_covariance_boolean_selector_requires_exact_dimension():
    _, structured, _, _, _ = _shared_pair(
        fit_dense=False,
        max_reml_iter=2,
    )
    compact = structured._fit_inference_info["XtWX_inv_aug"]
    assert isinstance(compact, StructuredCovarianceAccessor)
    slopes = compact.slopes

    with pytest.raises(IndexError, match="boolean covariance index"):
        compact[np.ones(compact.shape[0] - 1, dtype=bool), 0]
    with pytest.raises(IndexError, match="boolean covariance index"):
        slopes[np.ones(slopes.shape[0] - 1, dtype=bool), 0]

    augmented_mask = np.zeros(compact.shape[0], dtype=bool)
    augmented_mask[[0, 2, 5]] = True
    augmented_indices = np.flatnonzero(augmented_mask)
    np.testing.assert_allclose(
        compact[augmented_mask, augmented_indices],
        compact.selected_block(augmented_indices),
    )

    slope_mask = np.zeros(slopes.shape[0], dtype=bool)
    slope_mask[[0, 1, 4]] = True
    slope_indices = np.flatnonzero(slope_mask)
    np.testing.assert_allclose(
        slopes[slope_mask, slope_indices],
        slopes.selected_block(slope_indices),
    )


def test_structured_summary_uses_selected_covariance_only(monkeypatch):
    _, structured, X, y, _ = _fit_pair()

    def fail_dense_legacy(*_args, **_kwargs):
        raise AssertionError("summary requested the legacy dense covariance path")

    monkeypatch.setattr(state_ops, "_legacy_active_state", fail_dense_legacy)

    summary = structured.summary()
    assert summary["fit"]["n_obs"] > 0
    assert np.isfinite(structured.metrics(X, y).coefficient_se["x"][0])


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("line", [False, True])
def test_metrics_summary_of_many_levels_gives_the_dense_numbers(line: bool, discrete: bool):
    """metrics().summary() reports the dense EDF and slope errors for a 300-level random effect without materialising a dense block.

    If this fails, calling ``metrics().summary()`` on a high-cardinality random
    effect raises a dense-block refusal error or drifts from the dense reference.
    """
    rng = np.random.default_rng(1)
    codes = np.repeat(np.arange(300), 4)
    x = rng.normal(size=len(codes))
    y = rng.poisson(np.exp(0.2 + 0.1 * x + rng.normal(0.0, 0.5, 300)[codes])).astype(float)
    X = pd.DataFrame({"broker": [f"b{code}" for code in codes], "x": x})
    features = {"broker": RandomEffect(), **({"x": Numeric()} if line else {})}
    model = SuperGLM(family="poisson", features=features, discrete=discrete).fit_reml(X, y)

    design = np.column_stack([np.eye(300)[codes], x])[:, : 300 + line]
    mu = model.predict(X)
    centred = design - mu @ design / mu.sum()
    gram = centred.T @ (mu[:, None] * centred)
    penalty = np.repeat([model._reml_lambdas["broker"], 0.0], [300, line])
    covariance = np.linalg.inv(gram + np.diag(penalty))
    rows = {row.name: row for row in model.metrics(X, y).summary()._coef_rows}

    edf = np.trace((covariance @ gram)[:300, :300])
    assert rows["broker"].edf == pytest.approx(edf, rel=1e-9)
    if line:
        assert rows["x"].se == pytest.approx(np.sqrt(covariance[-1, -1]), rel=1e-9)


@pytest.mark.parametrize("term", ["random_effect", "fs"])
def test_metrics_summary_of_3000_coefficients_forms_no_matrix_of_them(term: str):
    """metrics().summary() stays well below dense covariance memory on 3,000 structured coefficients."""
    rng = np.random.default_rng(2)
    n_levels = 3000 if term == "random_effect" else 500
    codes = np.repeat(np.arange(n_levels), 6000 // n_levels)
    X = pd.DataFrame({"g": [f"g{code}" for code in codes], "x": rng.uniform(size=len(codes))})
    y = rng.normal(size=len(codes)) + rng.normal(size=n_levels)[codes]
    if term == "random_effect":
        model = SuperGLM(family="gaussian", features={"g": RandomEffect()})
    else:
        model = SuperGLM(
            family="gaussian", features={}, interactions=[FactorSmooth("x", group="g", k=6)]
        )
    model.fit_reml(X, y, max_reml_iter=2)
    assert len(model.result.beta) == 3000

    peak, summary = own_traced_peak(lambda: model.metrics(X, y).summary())
    row = next(row for row in summary._coef_rows if row.structured_kind is not None)
    assert row.edf == model.summary()._coef_rows[1].edf > 1.0
    # A dense 3,000 x 3,000 float64 matrix takes 72 MB.
    assert peak < 3000**2 * 8 / 4


def test_structured_metrics_recompute_covariance_for_new_evaluation_weights():
    dense, structured, X, y, exposure = _fit_pair(n_levels=36, max_reml_iter=3)
    assert dense is not None
    evaluation_weights = np.linspace(0.2, 2.0, len(X))
    offset = np.log(exposure)

    dense_metrics = dense.metrics(
        X,
        y,
        sample_weight=evaluation_weights,
        offset=offset,
    )
    structured_metrics = structured.metrics(
        X,
        y,
        sample_weight=evaluation_weights,
        offset=offset,
    )

    assert not structured_metrics._uses_compact_fit_inference
    np.testing.assert_allclose(
        structured_metrics._active_info[2],
        dense_metrics._active_info[2],
        rtol=5e-8,
        atol=5e-9,
    )


def test_structured_summary_retains_ordinary_smooth_test_geometry():
    rng = np.random.default_rng(20260725)
    n_levels = 40
    codes = np.repeat(np.arange(n_levels), 8)
    x = rng.uniform(-1.0, 1.0, size=len(codes))
    effects = rng.normal(scale=0.25, size=n_levels)
    y = 0.4 + np.sin(2.5 * x) + effects[codes] + rng.normal(scale=0.15, size=len(codes))
    X = pd.DataFrame(
        {
            "x": x,
            "broker": np.array([f"b{code}" for code in codes], dtype=object),
        }
    )
    common = {
        "family": "gaussian",
        "features": {
            "x": Spline(k=7, lambda_policy=LambdaPolicy.fixed(1.4)),
            "broker": RandomEffect(lambda_policy=LambdaPolicy.fixed(1.1)),
        },
        "selection_penalty": 0.0,
    }
    dense = SuperGLM(**common, direct_solve="gram").fit_reml(
        X,
        y,
    )
    structured = SuperGLM(**common, direct_solve="structured").fit_reml(
        X,
        y,
    )

    dense_row = next(row for row in dense.summary()._coef_rows if row.name == "x")
    structured_row = next(row for row in structured.summary()._coef_rows if row.name == "x")
    smooth_group = next(group for group in structured._groups if group.name == "x")
    R_a = structured._fit_inference_info["R_a"]

    assert R_a.shape == (smooth_group.size, len(structured.result.beta))
    assert R_a.storage_nbytes <= smooth_group.size**2 * np.dtype(np.float64).itemsize * 2
    assert structured_row.wald_chi2 > 0.0
    assert 0.0 < structured_row.wald_p < 1.0
    assert structured_row.wald_chi2 == pytest.approx(dense_row.wald_chi2, rel=2e-7)
    assert structured_row.wald_p == pytest.approx(dense_row.wald_p, rel=2e-7)
    assert structured_row.ref_df == pytest.approx(dense_row.ref_df, rel=2e-7)


def test_structured_summary_marks_dense_small_aliases_nonestimable():
    x = np.linspace(-2.0, 2.0, 160)
    levels = np.array([f"g{i}" for i in np.arange(len(x)) % 40], dtype=object)
    X = pd.DataFrame({"x": x, "duplicate": x, "group": levels})
    y = 0.8 + 1.6 * x + 0.05 * np.sin(4.0 * x)
    model = SuperGLM(
        family="gaussian",
        features={
            "x": Numeric(),
            "duplicate": Numeric(),
            "group": RandomEffect(lambda_policy=LambdaPolicy.fixed(1.2)),
        },
        selection_penalty=0.0,
        direct_solve="structured",
    ).fit_reml(X, y)

    state = model._linear_system_state
    assert isinstance(state, StructuredLinearSystemState)
    assert state.profiled_factor.rank < state.profiled_factor.shape[0]
    rows = {row.name: row for row in model.summary()._coef_rows}
    for name in ("x", "duplicate"):
        assert not rows[name].estimable
        assert np.isnan(rows[name].se)
        assert np.isnan(rows[name].p)


def test_structured_estimability_uses_centered_data_geometry():
    rng = np.random.default_rng(20260726)
    n_levels = 40
    codes = np.repeat(np.arange(n_levels), 4)
    X = pd.DataFrame(
        {
            "constant": np.ones(len(codes)),
            "group": np.array([f"g{code}" for code in codes], dtype=object),
        }
    )
    y = np.sin(codes) + rng.normal(scale=0.01, size=len(codes))
    common = {
        "family": "gaussian",
        "features": {
            "constant": Numeric(),
            "group": RandomEffect(lambda_policy=LambdaPolicy.fixed(1.0)),
        },
        "selection_penalty": 0.0,
    }
    dense = SuperGLM(**common, direct_solve="gram").fit_reml(
        X,
        y,
    )
    structured = SuperGLM(**common, direct_solve="structured").fit_reml(
        X,
        y,
    )

    dense_mask = dense._fit_inference_info["coefficient_estimable"]
    structured_mask = structured._fit_inference_info["coefficient_estimable"]

    np.testing.assert_array_equal(structured_mask, dense_mask)
    assert not np.any(structured_mask)


def test_random_effect_summary_uses_one_structured_group_row():
    _, structured, _, _, _ = _shared_pair(fit_dense=False, max_reml_iter=2)

    row = next(row for row in structured.summary()._coef_rows if row.name == "broker")

    assert row.coef is None
    assert row.structured_kind == "random_effect"
    assert row.n_params == len(structured._specs["broker"]._levels)
    assert row.n_levels == row.n_params
    assert row.smoothing_lambdas == (("lambda", structured._reml_lambdas["broker"]),)
    assert "random effect" in str(structured.summary()).lower()


def test_released_structured_state_keeps_compact_factors_and_support():
    _, structured, X, _, exposure = _fit_pair(
        retain_fit_state=False,
        n_levels=48,
        fit_dense=False,
    )

    state = structured._linear_system_state
    assert isinstance(state, StructuredLinearSystemState)
    assert structured._dm is None
    assert structured._fit_weights is None
    assert structured._fit_X_ref is None
    assert isinstance(
        structured.__dict__["_fit_inference_info"]["XtWX_inv_aug"],
        StructuredCovarianceAccessor,
    )
    assert state.profiled_factor.shape == (len(structured.result.beta),) * 2
    assert state.augmented_factor.shape == (len(structured.result.beta) + 1,) * 2
    assert state.backend == "structured"
    assert "broker" in state.support_totals
    support = state.support_totals["broker"]
    assert int(np.sum(support.count)) == len(X)
    assert support.information.shape == (48,)

    predictions = structured.predict(X.head(8), offset=np.log(exposure[:8]))
    assert np.all(np.isfinite(predictions))
    assert structured.summary()["fit"]["n_obs"] == len(X)


def test_structured_state_has_no_dominant_square_array():
    _, structured, _, _, _ = _shared_pair(
        fit_dense=False,
        n_levels=270,
        max_reml_iter=2,
    )
    state = structured._linear_system_state
    assert isinstance(state, StructuredLinearSystemState)
    dominant_size = len(state.system.operator.structured_indices)

    arrays = [
        value
        for owner in (
            state,
            state.system,
            state.system.operator,
            state.augmented_factor,
        )
        for value in vars(owner).values()
        if isinstance(value, np.ndarray)
    ]
    assert all(array.shape != (dominant_size, dominant_size) for array in arrays)


def test_random_effect_report_matches_dense_and_poisson_actual_expected():
    dense, structured, X, y, exposure = _shared_pair()
    assert dense is not None

    dense_report = dense.random_effects("broker", exposure=exposure)
    report = structured.random_effects("broker", exposure=exposure)

    assert isinstance(report, RandomEffectResult)
    assert report.name == "broker"
    assert report.lambda_value == structured._reml_lambdas["broker"]
    assert report.tau_squared == pytest.approx(report.phi / report.lambda_value)
    assert report.variance_component == report.tau_squared
    assert report.standard_deviation == pytest.approx(np.sqrt(report.tau_squared))
    assert report.effective_df == pytest.approx(structured._group_edf["broker"])
    assert list(report.table.columns) == [
        "level",
        "count",
        "fit_weight",
        "exposure",
        "unpooled_effect",
        "effect",
        "relativity",
        "posterior_se",
        "credibility",
        "shrinkage",
        "finite",
        "has_information",
        "collapsed",
    ]

    spec = structured._specs["broker"]
    codes = spec._prediction_codes(X["broker"].to_numpy())
    population_mean = structured.predict(
        X,
        offset=np.log(exposure),
        random_effects="population",
    )
    actual = np.bincount(codes, weights=y, minlength=len(spec._levels))
    expected = np.bincount(
        codes,
        weights=population_mean,
        minlength=len(spec._levels),
    )
    np.testing.assert_allclose(
        report.table["unpooled_effect"],
        np.log(actual / expected),
        rtol=3e-10,
        atol=3e-10,
    )
    information = structured._linear_system_state.support_totals["broker"].information
    np.testing.assert_allclose(
        report.table["credibility"],
        information / (information + report.lambda_value),
        rtol=2e-13,
        atol=2e-13,
    )
    np.testing.assert_allclose(
        report.table["shrinkage"],
        1.0 - report.table["credibility"],
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        report.table[["unpooled_effect", "effect", "posterior_se", "credibility"]].to_numpy(),
        dense_report.table[["unpooled_effect", "effect", "posterior_se", "credibility"]].to_numpy(),
        rtol=4e-8,
        atol=4e-9,
    )

    local_se = np.sqrt(
        report.phi / (information + report.lambda_value),
    )
    assert np.max(np.abs(report.table["posterior_se"].to_numpy() - local_se)) > 1e-6


def test_random_effect_report_never_infers_exposure_from_offset():
    _, structured, X, y, exposure = _shared_pair()

    without_exposure = structured.random_effects("broker")
    assert without_exposure.table["exposure"].isna().all()

    with_exposure = structured.random_effects("broker", exposure=exposure)
    assert np.isclose(with_exposure.table["exposure"].sum(), exposure.sum())

    with pytest.raises(ValueError, match="exposure"):
        structured.random_effects("broker", exposure=exposure[:-1])
    with pytest.raises(ValueError, match="X and y"):
        structured.random_effects(
            "broker",
            X=X,
            y=None,
            offset=np.zeros(len(y)),
        )


def test_random_effect_report_aggregates_fit_weight_and_explicit_exposure():
    rng = np.random.default_rng(581)
    codes = np.repeat(np.arange(4), 30)
    sample_weight = rng.uniform(0.25, 2.0, size=len(codes))
    exposure = rng.uniform(0.4, 1.6, size=len(codes))
    truth = np.array([-0.3, 0.1, 0.25, -0.05])
    y = rng.poisson(exposure * np.exp(-0.2 + truth[codes])).astype(float)
    X = pd.DataFrame({"broker": np.array([f"b{i}" for i in codes], dtype=object)})
    model = SuperGLM(
        family="poisson",
        features={"broker": RandomEffect()},
        selection_penalty=0,
        direct_solve="structured",
    )
    model.fit_reml(
        X,
        y,
        sample_weight=sample_weight,
        offset=np.log(exposure),
        max_reml_iter=5,
    )

    report = model.random_effects("broker", exposure=exposure)

    np.testing.assert_allclose(
        report.table["fit_weight"],
        np.bincount(codes, weights=sample_weight),
    )
    np.testing.assert_allclose(
        report.table["exposure"],
        np.bincount(codes, weights=exposure),
    )


def test_released_random_effect_report_uses_precomputed_unpooled_effects():
    _, structured, _, _, _ = _fit_pair(
        retain_fit_state=False,
        n_levels=32,
        fit_dense=False,
    )

    report = structured.random_effects("broker")

    assert np.all(np.isfinite(report.table["unpooled_effect"]))
    assert np.all(np.isfinite(report.table["posterior_se"]))
    assert report.table["exposure"].isna().all()


def test_retained_random_effect_rows_defer_unpooled_solve(monkeypatch):
    import superglm.inference.random_effects as random_effects_module

    original = random_effects_module.vectorized_conditional_unpooled_effect
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(
        random_effects_module,
        "vectorized_conditional_unpooled_effect",
        counted,
    )
    _, structured, _, _, _ = _fit_pair(
        retain_fit_state=True,
        fit_dense=False,
        max_reml_iter=2,
    )

    assert calls == 0
    structured.random_effects("broker")
    assert calls == 1


def test_retained_random_effect_report_rejects_mutated_fit_rows():
    _, structured, X, y, _ = _fit_pair(
        retain_fit_state=True,
        fit_dense=False,
        max_reml_iter=2,
    )
    X.iloc[0, X.columns.get_loc("broker")] = X.iloc[1]["broker"]
    y[0] += 100.0

    with pytest.raises(RuntimeError, match="retained fit data were mutated"):
        structured.random_effects("broker")


@pytest.mark.parametrize("discrete", [False, True])
def test_auto_takes_gram_for_an_unpenalized_random_effect_whatever_its_weights(discrete: bool):
    """A random effect the user fixed at zero penalty is aliased with the intercept:
    gram by that specification alone, with the same reason whether or not a level
    has zero weight (the resolver reads no weights, one-engine design §6)."""
    rng = np.random.default_rng(20260726)
    n_levels = 40
    codes = np.repeat(np.arange(n_levels), 5)
    X = pd.DataFrame({"group": np.array([f"g{code}" for code in codes], dtype=object)})
    y = rng.normal(size=len(codes))
    reasons = []
    for weightless_level in (False, True):
        sample_weight = np.ones(len(codes))
        if weightless_level:
            sample_weight[codes == n_levels - 1] = 0.0
        model = SuperGLM(
            family="gaussian",
            features={"group": RandomEffect(lambda_policy=LambdaPolicy.off())},
            selection_penalty=0.0,
            direct_solve="auto",
            discrete=discrete,
        ).fit_reml(
            X,
            y,
            sample_weight=sample_weight,
        )
        assert model.result.direct_backend == "gram"
        reasons.append(model.result.direct_fallback_reason)
    assert reasons[0] == reasons[1]
    assert "zero penalty" in reasons[0] and "weight" not in reasons[0]


def test_unpenalized_random_effect_intercept_alias_falls_back_or_rejects():
    rng = np.random.default_rng(20260727)
    n_levels = 40
    codes = np.repeat(np.arange(n_levels), 6)
    X = pd.DataFrame({"group": np.array([f"g{code}" for code in codes], dtype=object)})
    y = rng.normal(scale=0.2, size=len(codes))
    common = {
        "family": "gaussian",
        "features": {
            "group": RandomEffect(lambda_policy=LambdaPolicy.off()),
        },
        "selection_penalty": 0.0,
    }

    automatic = SuperGLM(**common, direct_solve="auto").fit_reml(
        X,
        y,
    )

    assert automatic.result.direct_backend == "gram"
    assert "zero penalty" in automatic.result.direct_fallback_reason
    assert "intercept" in automatic.result.direct_fallback_reason
    with pytest.raises(
        ValueError,
        match=r"direct_solve='structured'.*zero penalty.*intercept",
    ):
        SuperGLM(**common, direct_solve="structured").fit_reml(
            X,
            y,
        )


def test_near_zero_positive_random_effect_penalty_remains_structured():
    rng = np.random.default_rng(20260727)
    n_levels = 40
    codes = np.repeat(np.arange(n_levels), 6)
    effects = rng.normal(scale=0.25, size=n_levels)
    X = pd.DataFrame({"group": np.array([f"g{code}" for code in codes], dtype=object)})
    y = 0.3 + effects[codes] + rng.normal(scale=0.1, size=len(codes))
    common = {
        "family": "gaussian",
        "features": {
            "group": RandomEffect(
                lambda_policy=LambdaPolicy.fixed(1.0e-8),
            ),
        },
        "selection_penalty": 0.0,
    }

    automatic = SuperGLM(**common, direct_solve="auto").fit_reml(
        X,
        y,
    )
    gram = SuperGLM(**common, direct_solve="gram").fit_reml(
        X,
        y,
    )

    assert automatic.result.direct_backend == "structured"
    assert automatic._reml_lambdas["group"] == pytest.approx(1.0e-8)
    np.testing.assert_allclose(
        automatic.predict(X),
        gram.predict(X),
        rtol=1.0e-8,
        atol=1.0e-8,
    )


def test_unpenalized_random_effect_reports_infinite_variance_component():
    X = pd.DataFrame({"group": np.repeat(["a", "b", "c"], 30)})
    y = np.tile([0.6, 1.0, 1.4], 30)
    model = SuperGLM(
        family="gaussian",
        features={"group": RandomEffect(lambda_policy=LambdaPolicy.off())},
        selection_penalty=0.0,
        direct_solve="gram",
    ).fit_reml(X, y)

    report = model.random_effects("group")

    assert report.lambda_value == 0.0
    assert np.isinf(report.tau_squared)
    assert np.isinf(report.standard_deviation)


@pytest.mark.parametrize(
    ("distribution", "link", "response"),
    [
        pytest.param(
            Gaussian(),
            IdentityLink(),
            lambda rng, eta: eta + rng.normal(scale=0.35, size=len(eta)),
            id="gaussian",
        ),
        pytest.param(
            Binomial(),
            LogitLink(),
            lambda rng, eta: rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(float),
            id="binomial",
        ),
        pytest.param(
            Gamma(),
            LogLink(),
            lambda rng, eta: rng.gamma(shape=4.0, scale=np.exp(eta) / 4.0),
            id="gamma",
        ),
    ],
)
def test_vectorized_unpooled_fisher_matches_scalar_score_roots(
    distribution,
    link,
    response,
):
    rng = np.random.default_rng(4008)
    n_levels = 3
    codes = np.repeat(np.arange(n_levels), 80)
    base_eta = rng.normal(scale=0.25, size=len(codes))
    truth = np.array([-0.4, 0.15, 0.55])
    y = response(rng, base_eta + truth[codes])
    # Guarantee finite logit roots without changing the vectorized contract.
    if isinstance(distribution, Binomial):
        for level in range(n_levels):
            rows = np.flatnonzero(codes == level)
            y[rows[0]] = 0.0
            y[rows[1]] = 1.0
    weights = rng.uniform(0.4, 1.8, size=len(codes))

    actual = vectorized_conditional_unpooled_effect(
        codes=codes,
        n_levels=n_levels,
        y=y,
        sample_weight=weights,
        base_eta=base_eta,
        distribution=distribution,
        link=link,
    )

    expected = np.empty(n_levels)
    for level in range(n_levels):
        rows = codes == level

        def score(effect):
            eta = stabilize_eta(base_eta[rows] + effect, link)
            mu = clip_mu(link.inverse(eta), distribution)
            variance = np.maximum(distribution.variance(mu), _VARIANCE_FLOOR)
            derivative = link.deriv_inverse(eta)
            return float(np.sum(weights[rows] * (y[rows] - mu) * derivative / variance))

        expected[level] = scipy.optimize.brentq(score, -30.0, 30.0)

    np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-9)


def test_random_effect_upper_boundary_is_reported_as_collapsed():
    X = pd.DataFrame({"broker": ["a"] * 24 + ["b"] * 24})
    y = np.concatenate((np.ones(24), np.full(24, 2.0)))
    model = SuperGLM(
        family="gaussian",
        features={
            "broker": RandomEffect(
                lambda_policy=LambdaPolicy.fixed(1.0e10),
            )
        },
        selection_penalty=0,
        direct_solve="structured",
    )
    model.fit_reml(X, y, max_reml_iter=2)

    with pytest.warns(UserWarning, match="collapsed"):
        report = model.random_effects("broker")

    assert report.collapsed
    assert report.at_upper_boundary
    assert not report.at_lower_boundary
    assert report.table["collapsed"].all()
    assert report.table["relativity"].isna().all()


def test_a_level_with_one_event_has_its_own_finite_unpooled_effect():
    """Safeguarded Newton finds finite unpooled random-effect estimates even when a level has one event out of two rows, and reports +/-inf with ``finite=False`` for all-event or zero-event levels."""
    level = np.repeat(["a", "b", "one of two", "all", "none", "off"], [500, 500, 2, 1, 60, 2])
    y = np.concatenate([np.arange(500) < 7, np.arange(500) < 9, [1, 0], [1], np.zeros(60), [1, 0]])
    X = pd.DataFrame({"g": level})
    model = SuperGLM(family="binomial", selection_penalty=0.0, features={"g": RandomEffect()})
    model.fit_reml(X, y.astype(float), sample_weight=(level != "off") * 1.0)
    with warnings.catch_warnings():
        # Zero-weight levels must not trigger invalid inf + (-inf) warnings.
        warnings.simplefilter("error")
        table = model.random_effects("g").table.set_index("level")
    own = np.log([7 / 493, 9 / 491, 1.0, np.inf]) - model.result.intercept
    np.testing.assert_allclose(table["unpooled_effect"][["a", "b", "one of two", "all"]], own)
    assert table["unpooled_effect"]["none"] == -np.inf
    assert table["finite"].to_dict() == {
        "a": True,
        "b": True,
        "one of two": True,
        "all": False,
        "none": False,
        "off": False,
    }


def test_a_level_of_events_only_stops_at_probability_one_under_a_log_link():
    """Under a binomial log link, an all-event level's unpooled effect must stop at probability 1 (``log(1) - intercept``) with ``finite=True``, rather than overshooting into probabilities above 1."""
    level = np.repeat(["a", "b", "all", "none"], [500, 500, 1, 6])
    y = np.concatenate([np.arange(500) < 23, np.arange(500) < 37, [1], np.zeros(6)])
    X = pd.DataFrame({"g": level})
    effect = {"g": RandomEffect(lambda_policy=LambdaPolicy.fixed(35.0))}
    model = SuperGLM(family="binomial", link="log", selection_penalty=0.0, features=effect)
    table = model.fit_reml(X, y.astype(float)).random_effects("g").table.set_index("level")
    own = np.log([23 / 500, 37 / 500, 1.0]) - model.result.intercept
    np.testing.assert_allclose(table["unpooled_effect"][["a", "b", "all"]], own, rtol=1e-8)
    assert table["finite"][["a", "b", "all"]].all()
    assert table["unpooled_effect"]["none"] == -np.inf
