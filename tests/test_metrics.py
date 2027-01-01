"""Tests for ModelMetrics diagnostics module."""

import copy
import pickle
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln, xlogy
from scipy.stats import poisson

from superglm import ConvergenceWarning, ModelMetrics, SuperGLM, generate_tweedie_cpg
from superglm.distributions import Binomial, Gamma, NegativeBinomial, Poisson, Tweedie
from superglm.features.categorical import Categorical
from superglm.features.numeric import Numeric
from superglm.features.spline import Spline
from superglm.group_matrix import DenseGroupMatrix, DesignMatrix, DiscretizedTensorGroupMatrix
from superglm.model.fit_state import FittedStateRevision
from superglm.profiling._scalar import Interval


def _publish_result_revision(model, **changes) -> None:
    revision = FittedStateRevision.start(model)
    for result_name in ("_result", "_solver_result"):
        result = getattr(revision.model, result_name)
        for name, value in changes.items():
            setattr(result, name, value)
    revision.commit()


# ── Fixtures ──────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def _poisson_data_shared():
    rng = np.random.default_rng(42)
    n = 500
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    eta = 0.5 + 0.3 * x1 - 0.2 * x2
    mu = np.exp(eta)
    y = rng.poisson(mu).astype(float)
    X = pd.DataFrame({"x1": x1, "x2": x2})
    w = np.ones(n)
    return X, y, w


@pytest.fixture
def poisson_data(_poisson_data_shared):
    """Small Poisson dataset with known structure."""
    X, y, w = _poisson_data_shared
    return X.copy(), y.copy(), w.copy()


@pytest.fixture(scope="module")
def _fitted_poisson_shared(_poisson_data_shared):
    X, y, w = _poisson_data_shared
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.001,
        features={"x1": Numeric(), "x2": Numeric()},
    )
    model.fit(X, y, sample_weight=w)
    return model, X, y, w


@pytest.fixture
def fitted_poisson(_fitted_poisson_shared):
    """Fitted Poisson model on the test data (copied so mutating tests stay isolated)."""
    return copy.deepcopy(_fitted_poisson_shared)


@pytest.fixture(scope="module")
def metrics_obj(_fitted_poisson_shared):
    model, X, y, w = _fitted_poisson_shared
    return model.metrics(X, y, sample_weight=w)


@pytest.mark.parametrize("discrete", [False, True])
def test_held_level_influence_matches_an_explicit_offset_on_any_rows(discrete):
    rng = np.random.default_rng(42)
    x = rng.uniform(size=500)
    y = rng.poisson(np.exp(np.sin(6 * x)))
    y[0] = 0
    singleton = np.arange(len(x)) == 0
    X = pd.DataFrame({"r": np.where(singleton, "Z", "A"), "x": x})

    def fit(features, offset=None):
        return SuperGLM(
            family="poisson",
            discrete=discrete,
            selection_penalty=0,
            features=features | {"x": Spline(n_knots=5)},
        ).fit_reml(X, y, offset=offset)

    model = fit({"r": Categorical(base="A")})
    offset = np.where(
        singleton, -40.0, 0.0
    )  # Large negative offset removes Z's row from the oracle.
    oracle = fit({}, offset)
    reference = oracle.metrics(X, y, offset=offset)
    own = model.metrics(X, y)
    assert own.leverage[0] == own.cooks_distance[0] == 0.0  # Z's row was excluded from the solve.
    restored = pickle.loads(pickle.dumps(model))
    rows = np.arange(0, len(y), 2)
    for observed, expected, rtol in [
        (own, reference, 1e-9),
        (model.metrics(X.copy(), y.copy()), reference, 1e-9),
        (restored.metrics(X, y), reference, 1e-9),
        (  # On a non-training slice, Z's row enters at its fitted ~6e-5 prediction.
            restored.metrics(X.iloc[rows], y[rows]),
            oracle.metrics(X.iloc[rows], y[rows], offset=offset[rows]),
            1e-5,
        ),
    ]:
        residuals = "std_pearson_residuals", "std_deviance_residuals"
        for key in ("leverage", *residuals, "cooks_distance"):
            np.testing.assert_allclose(
                getattr(observed, key)[1:], getattr(expected, key)[1:], rtol=rtol, atol=1e-9
            )
        assert observed.effective_df == pytest.approx(expected.effective_df + 1, rel=rtol)
        np.testing.assert_allclose(
            observed.coefficient_se_raw["x"], expected.coefficient_se_raw["x"], rtol=rtol
        )


# ── Log-likelihood ────────────────────────────────────────────────


class TestLogLikelihood:
    def test_poisson_ll_matches_scipy(self):
        """Poisson LL should match scipy.stats.poisson.logpmf."""
        y = np.array([0, 1, 2, 5, 10], dtype=float)
        mu = np.array([1.0, 2.0, 3.0, 4.0, 8.0])
        w = np.ones(5)
        ll = Poisson().log_likelihood(y, mu, w)
        expected = np.sum(poisson.logpmf(y.astype(int), mu))
        np.testing.assert_allclose(ll, expected, rtol=1e-10)

    def test_poisson_ll_with_weights(self):
        """Weighted LL should differ from unweighted."""
        y = np.array([1, 2, 3], dtype=float)
        mu = np.array([1.5, 2.5, 2.0])
        w1 = np.ones(3)
        w2 = np.array([2.0, 1.0, 0.5])
        ll1 = Poisson().log_likelihood(y, mu, w1)
        ll2 = Poisson().log_likelihood(y, mu, w2)
        assert ll1 != ll2

    def test_gamma_ll_formula(self):
        """Gamma LL should match manual computation."""
        y = np.array([1.0, 2.0, 3.0])
        mu = np.array([1.5, 2.5, 2.8])
        w = np.ones(3)
        phi = 0.5
        k = 1.0 / phi
        expected = float(np.sum(k * np.log(k * y / mu) - k * y / mu - np.log(y) - gammaln(k)))
        ll = Gamma().log_likelihood(y, mu, w, phi=phi)
        np.testing.assert_allclose(ll, expected, rtol=1e-10)

    def test_ll_from_metrics(self, metrics_obj):
        """LL accessed via metrics should be finite and negative."""
        assert np.isfinite(metrics_obj.log_likelihood)


def _offset_poisson_fit(discrete: bool):
    """A two-spline Poisson REML fit with an exposure offset (#441's shape)."""
    rng = np.random.default_rng(441)
    n = 4000
    X = pd.DataFrame({"a": rng.uniform(size=n), "b": rng.uniform(size=n)})
    exposure = rng.uniform(0.2, 1.0, n)
    offset = np.log(exposure)
    signal = -1.0 + np.sin(6.0 * X["a"].to_numpy()) + 0.5 * X["b"].to_numpy() ** 2
    y = rng.poisson(exposure * np.exp(signal)).astype(float)
    model = SuperGLM(
        family="poisson",
        features={"a": Spline(n_knots=12), "b": Spline(n_knots=12)},
        discrete=discrete,
    )
    model.fit_reml(X, y, offset=offset)
    return model, X, y, offset


class TestMetricsCaching:
    def test_metrics_on_training_data_use_the_models_predictions(self):
        """metrics() on a discrete fit's own objects evaluates predict, not the binned mean.

        The fit's own mean belongs to the binned design, about 1e-2 relative
        away from ``predict`` here, which is what reusing it reported (#441).
        """
        model, X, y, offset = _offset_poisson_fit(discrete=True)
        metrics = model.metrics(X, y, offset=offset)

        assert metrics._uses_fit_design  # the fit's own objects were recognised
        np.testing.assert_array_equal(metrics._mu, model.predict(X, offset=offset))

    @pytest.mark.parametrize("discrete", [True, False], ids=["discrete", "exact"])
    def test_metrics_do_not_depend_on_object_identity(self, discrete):
        """#441: the fit's own objects, equal copies and a pickled model agree exactly.

        A discrete fit's own mean is its binned design's.  Reusing it only when
        the arguments were the fit's own objects moved the deviance between
        these three calls.  Each call now runs the same code on equal inputs,
        so the results are identical, not merely close.
        """
        model, X, y, offset = _offset_poisson_fit(discrete)

        calls = {
            "fit objects": model.metrics(X, y, offset=offset),
            "copies": model.metrics(X.copy(), y.copy(), offset=offset.copy()),
            "pickled model": pickle.loads(pickle.dumps(model)).metrics(X, y, offset=offset),
        }

        # The first call took the fit's own branch; the others could not.
        assert calls["fit objects"] is model._fit_metrics_cache
        assert calls["fit objects"]._uses_fit_design
        assert not calls["copies"]._uses_fit_design
        assert not calls["pickled model"]._uses_fit_design

        reference = calls["copies"]
        for label, metrics in calls.items():
            for name in (
                "deviance",
                "log_likelihood",
                "null_deviance",
                "null_log_likelihood",
                "explained_deviance",
                "pearson_chi2",
                "aic",
                "bic",
            ):
                assert getattr(metrics, name) == getattr(reference, name), (label, name)
            np.testing.assert_array_equal(metrics.eta, reference.eta, err_msg=label)
            np.testing.assert_array_equal(
                metrics.residuals("deviance"), reference.residuals("deviance"), err_msg=label
            )
        np.testing.assert_array_equal(reference._mu, model.predict(X, offset=offset))

    def test_training_rows_do_not_repeat_a_custom_family_contract_warning(self):
        """The fit reports a custom family's prior-weight warning; its own rows do not again.

        Before #441 ``metrics`` reused the fit's likelihoods for the fit's own
        objects, so nothing re-evaluated them.  Recomputing them from
        ``predict`` must not repeat the warning the fit already gave, there or
        on the editor's training split; equal copies are new rows and still
        warn.
        """
        from superglm.editor.evaluation import EvaluationDataset
        from superglm.editor.metrics import compute_dataset_metrics

        from .test_family_conformance import InverseGaussianLike

        x = np.linspace(0.0, 1.0, 80)
        X = pd.DataFrame({"x": x})
        y = 1.0 + 0.3 * x + 0.1 * np.sin(17.0 * x)
        w = np.full(80, 2.0)
        model = SuperGLM(
            family=InverseGaussianLike(),
            features={"x": Numeric()},
            selection_penalty=0,
            weight_semantics="prior",
        )
        with pytest.warns(UserWarning, match="not a SuperGLM-shipped family"):
            model.fit(X, y, sample_weight=w)

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            own = model.metrics(X, y, sample_weight=w)
            log_likelihoods = (own.log_likelihood, own.null_log_likelihood)
            editor = compute_dataset_metrics(
                model, EvaluationDataset("train", "Train", X, y, sample_weight=w)
            )
            # The editor's own training split hands over the retained copies.
            retained = compute_dataset_metrics(
                model,
                EvaluationDataset(
                    "train",
                    "Train",
                    X,
                    y,
                    sample_weight=model._fit_weights,
                    offset=model._fit_offset,
                    source="retained_fit_data",
                ),
            )
        with pytest.warns(UserWarning, match="not a SuperGLM-shipped family"):
            copies = model.metrics(X.copy(), y.copy(), sample_weight=w.copy())
            assert (copies.log_likelihood, copies.null_log_likelihood) == log_likelihoods
        assert editor["log_likelihood"] == log_likelihoods[0]
        assert retained["log_likelihood"] == log_likelihoods[0]

    def test_metrics_returns_cached_object_for_same_fit_refs(self, fitted_poisson):
        """Repeated metrics() on the exact fit refs should return the cached object."""
        model, X, y, w = fitted_poisson
        metrics1 = model.metrics(X, y, sample_weight=w)
        metrics2 = model.metrics(X, y, sample_weight=w)

        assert metrics1 is metrics2

    def test_mutated_fit_response_invalidates_identity_cache(self, fitted_poisson):
        """Object identity must not make mutated caller data look unchanged."""
        model, X, y, w = fitted_poisson
        cached = model.metrics(X, y, sample_weight=w)
        y[0] += 25.0

        refreshed = model.metrics(X, y, sample_weight=w)
        independent = model.metrics(X.copy(), y.copy(), sample_weight=w.copy())

        assert refreshed is not cached
        assert refreshed.log_likelihood == pytest.approx(independent.log_likelihood)

    def test_mutated_fit_features_invalidate_identity_cache(self, fitted_poisson):
        model, X, y, w = fitted_poisson
        cached = model.metrics(X, y, sample_weight=w)
        X.loc[X.index[0], "x1"] += 3.0

        refreshed = model.metrics(X, y, sample_weight=w)
        independent = model.metrics(X.copy(), y.copy(), sample_weight=w.copy())

        assert refreshed is not cached
        assert not refreshed._uses_fit_design
        assert refreshed.log_likelihood == pytest.approx(independent.log_likelihood)
        np.testing.assert_allclose(refreshed.leverage, independent.leverage)
        np.testing.assert_allclose(refreshed._active_info[2], independent._active_info[2])
        np.testing.assert_array_equal(
            refreshed._current_coefficient_estimable,
            independent._current_coefficient_estimable,
        )

    def test_mutated_fit_weights_invalidate_identity_cache(self, fitted_poisson):
        model, X, y, w = fitted_poisson
        cached = model.metrics(X, y, sample_weight=w)
        w[0] *= 7.0

        refreshed = model.metrics(X, y, sample_weight=w)
        independent = model.metrics(X.copy(), y.copy(), sample_weight=w.copy())

        assert refreshed is not cached
        assert refreshed.log_likelihood == pytest.approx(independent.log_likelihood)

    @pytest.mark.pins_behaviour
    def test_mutated_fit_offset_invalidates_identity_cache(self):
        """Pin that mutating the fit offset in place invalidates the identity cache (uses a curved response because an exact fit has no finite likelihood to compare)."""
        x = np.linspace(-1.0, 1.0, 120)
        X = pd.DataFrame({"x": x})
        y = 0.4 + 0.7 * x + 0.1 * x**2
        offset = np.zeros_like(x)
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y, offset=offset)
        cached = model.metrics(X, y, offset=offset)
        offset[0] = 2.0

        refreshed = model.metrics(X, y, offset=offset)
        independent = model.metrics(X.copy(), y.copy(), offset=offset.copy())

        assert refreshed is not cached
        assert refreshed.log_likelihood == pytest.approx(independent.log_likelihood)

    def test_changed_offset_recomputes_inverse_from_evaluation_working_weights(self):
        """Fit-time rank inverses are invalid when a new offset changes Fisher weights."""
        rng = np.random.default_rng(20260710)
        n = 240
        x = rng.normal(size=n)
        X = pd.DataFrame({"x": x})
        y = rng.poisson(np.exp(0.2 + 0.35 * x)).astype(float)
        weights = np.ones(n)
        fit_offset = np.zeros(n)

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Numeric()},
        )
        model.fit(X, y, sample_weight=weights, offset=fit_offset)

        changed_offset = np.linspace(-0.8, 0.8, n)
        metrics = model.metrics(X, y, sample_weight=weights, offset=changed_offset)
        X_active, working_weights, inverse, _, _ = metrics._active_info
        X_active_dense = (
            X_active.toarray() if hasattr(X_active, "toarray") else np.asarray(X_active)
        )

        expected = np.linalg.inv(X_active_dense.T @ (working_weights[:, None] * X_active_dense))
        np.testing.assert_allclose(inverse, expected, rtol=1e-10, atol=1e-12)

        fit_inverse = model.result.rank_info.coefficient.pseudo_inverse()
        assert not np.allclose(inverse, fit_inverse, rtol=1e-5, atol=1e-8)

    def test_fit_rank_reuse_uses_solver_eta_before_binomial_mu_clipping(self):
        """Clipped public means must not change the retained fit working weights."""
        x = np.linspace(-1.0, 1.0, 120)
        X = pd.DataFrame({"x": x})
        y = (x > 0.0).astype(float)
        model = SuperGLM(
            family="binomial",
            selection_penalty=0.0,
            features={"x": Numeric()},
            max_iter=100,
        )
        model.fit(X, y)

        metrics = model.metrics(X, y)
        _, working_weights, inverse, _, _ = metrics._active_info

        np.testing.assert_array_equal(working_weights, metrics._fit_working_weights)
        assert metrics._working_weights_match_fit(working_weights)
        np.testing.assert_allclose(
            inverse,
            model.result.rank_info.coefficient.pseudo_inverse(),
            rtol=0.0,
            atol=0.0,
        )

    @pytest.mark.parametrize("link", ["logit", "probit", "cloglog", "cauchit"])
    def test_unchanged_binomial_fit_reuses_rank_without_roundtrip_weight_comparison(self, link):
        """Fit identity, not inverse-link roundoff, controls rank-state reuse."""
        rng = np.random.default_rng(20260714)
        x = rng.normal(size=300)
        X = pd.DataFrame({"x": x})
        probability = 1.0 / (1.0 + np.exp(-(-0.25 + 0.7 * x)))
        y = rng.binomial(1, probability).astype(float)
        model = SuperGLM(
            family="binomial",
            link=link,
            selection_penalty=0.0,
            features={"x": Numeric()},
        )
        model.fit(X, y)

        metrics = model.metrics(X, y)
        _, working_weights, inverse, _, _ = metrics._active_info

        assert metrics._working_weights_match_fit(working_weights)
        np.testing.assert_allclose(
            inverse,
            model.result.rank_info.coefficient.pseudo_inverse(),
            rtol=0.0,
            atol=0.0,
        )

    def test_changed_offset_discrete_metrics_use_one_public_coordinate_system(self):
        """Changed-offset means, Fisher weights, and design use the exact public basis."""
        from superglm.distributions import _VARIANCE_FLOOR, clip_mu
        from superglm.model import base

        rng = np.random.default_rng(20260715)
        x = np.linspace(-3.0, 3.0, 360)
        X = pd.DataFrame({"x": x})
        y = rng.poisson(np.exp(0.2 + 0.35 * np.sin(x))).astype(float)
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            discrete=True,
            n_bins=16,
            features={"x": Spline(n_knots=8, penalty="ssp")},
        )
        model.fit(X, y, offset=np.zeros(len(X)))

        changed_offset = np.linspace(-0.45, 0.35, len(X))
        metrics = model.metrics(X, y, offset=changed_offset)
        design, working_weights, _, _, _ = metrics._active_info
        eta, working_mu = metrics._working_eta_mu
        expected_eta = base.predict_eta_exact(model, X, offset=changed_offset)
        expected_mu = clip_mu(model._link.inverse(expected_eta), model._distribution)
        expected_weights = model._link.deriv_inverse(expected_eta) ** 2 / np.maximum(
            model._distribution.variance(expected_mu), _VARIANCE_FLOOR
        )

        np.testing.assert_allclose(eta, expected_eta, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(working_mu, metrics._mu, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(working_weights, expected_weights, rtol=1e-13, atol=1e-15)
        assert type(design).__name__ == "EvaluationDesign"

    def test_different_gaussian_X_uses_evaluation_design_despite_equal_working_weights(self):
        """Evaluation diagnostics must not reuse fit geometry merely because W is unchanged."""
        x_fit = np.linspace(-1.0, 1.0, 80)
        X_fit = pd.DataFrame({"x": x_fit})
        y_fit = 1.25 + 0.8 * x_fit

        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        )
        model.fit(X_fit, y_fit)

        x_eval = np.linspace(2.0, 5.0, len(X_fit))
        X_eval = pd.DataFrame({"x": x_eval})
        metrics = model.metrics(X_eval, 1.25 + 0.8 * x_eval)
        X_active, working_weights, inverse, _, _ = metrics._active_info
        X_active_dense = (
            X_active.toarray() if hasattr(X_active, "toarray") else np.asarray(X_active)
        )

        expected_design = x_eval[:, None]
        expected_inverse = np.linalg.inv(
            expected_design.T @ (working_weights[:, None] * expected_design)
        )
        # leverage is the influence diagonal with the intercept, w_i a_i' H_aug^-1 a_i
        # with a_i = [1, x_i], of the evaluation rows (one-engine design §3.10)
        augmented_design = np.hstack((np.ones((len(x_eval), 1)), expected_design))
        augmented_inverse = np.linalg.inv(
            augmented_design.T @ (working_weights[:, None] * augmented_design)
        )
        expected_leverage = working_weights * np.sum(
            (augmented_design @ augmented_inverse) * augmented_design,
            axis=1,
        )

        assert not metrics._working_weights_match_fit(working_weights)
        np.testing.assert_allclose(X_active_dense, expected_design, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(inverse, expected_inverse, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(metrics.leverage, expected_leverage, rtol=1e-12, atol=1e-12)

    def test_evaluation_large_translation_keeps_profiled_inference_stable(self):
        """Evaluation covariance must profile the intercept before rank work."""
        n = 1000
        x_fit = np.linspace(-1.0, 1.0, n)
        X_fit = pd.DataFrame({"x": x_fit})
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        )
        model.fit(X_fit, 1.0 + 0.75 * x_fit)

        x_eval = 1e12 + x_fit
        X_eval = pd.DataFrame({"x": x_eval})
        metrics = model.metrics(X_eval, 1.0 + 0.75 * x_fit)
        _, working_weights, _, inverse_augmented, _ = metrics._active_info

        anchored = x_eval - x_eval[0]
        centered = anchored - np.average(anchored, weights=working_weights)
        expected_gram = float(np.dot(working_weights, centered**2))

        assert metrics._active_centered_data_gram[0, 0] == pytest.approx(
            expected_gram,
            rel=1e-12,
        )
        assert inverse_augmented[1, 1] == pytest.approx(1.0 / expected_gram, rel=1e-12)

    def test_changed_offset_large_translation_uses_stable_grouped_centering(self):
        """Changed-W fit diagnostics must retain the fitted centered-system stability."""
        rng = np.random.default_rng(20260713)
        n = 500
        local_x = np.linspace(-1.0, 1.0, n)
        x = 1e10 + local_x
        X = pd.DataFrame({"x": x})
        y = rng.poisson(np.exp(0.1 + 0.2 * local_x)).astype(float)
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Numeric()},
        )
        model.fit(X, y, offset=np.zeros(n))

        metrics = model.metrics(X, y, offset=np.linspace(-0.3, 0.3, n))
        _, working_weights, _, inverse_augmented, _ = metrics._active_info
        anchored = x - x[0]
        centered = anchored - np.average(anchored, weights=working_weights)
        expected_gram = float(np.dot(working_weights, centered**2))

        assert metrics._active_centered_data_gram[0, 0] == pytest.approx(
            expected_gram,
            rel=1e-12,
        )
        assert inverse_augmented[1, 1] == pytest.approx(1.0 / expected_gram, rel=1e-12)

    def test_fit_discrete_tensor_inference_does_not_materialize_observation_rows(self, monkeypatch):
        """Fit-data SE, influence, and summary paths must stay on grouped tensor algebra."""
        support1 = np.linspace(18.0, 70.0, 12)
        support2 = np.linspace(0.0, 18.0, 9)
        pairs = np.array(np.meshgrid(support1, support2)).reshape(2, -1).T
        X = pd.DataFrame(
            {
                "age": np.tile(pairs[:, 0], 3),
                "vehicle_age": np.tile(pairs[:, 1], 3),
            }
        )
        eta = -0.7 + 0.012 * (X["age"].to_numpy() - 40.0) - 0.025 * X["vehicle_age"].to_numpy()
        rng = np.random.default_rng(20260711)
        y = rng.poisson(np.exp(eta)).astype(float)
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            discrete=True,
            n_bins=64,
            features={
                "age": Spline(n_knots=6, penalty="ssp"),
                "vehicle_age": Spline(n_knots=5, penalty="ssp"),
            },
            interactions=[("age", "vehicle_age")],
        )
        model.fit(X, y)
        assert any(
            isinstance(group_matrix, DiscretizedTensorGroupMatrix)
            for group_matrix in model._dm.group_matrices
        )
        metrics = model.metrics(X, y)

        monkeypatch.setattr(
            DiscretizedTensorGroupMatrix,
            "toarray",
            lambda _self: pytest.fail("metrics inference materialized full tensor rows"),
        )

        coefficient_se = metrics.coefficient_se
        edf, edf1 = metrics._influence_edf
        summary = metrics.summary()

        assert coefficient_se
        assert np.all(np.isfinite(edf))
        assert np.all(np.isfinite(edf1))
        assert summary._coef_rows

        _publish_result_revision(model, rank_info=None)
        legacy_metrics = ModelMetrics(model, X, y, _mu=model._fit_mu)
        assert legacy_metrics.coefficient_se
        assert legacy_metrics.summary()._coef_rows

        from superglm.model import state_ops

        legacy_design, _, _, _, _ = state_ops.fit_active_info(model)
        covariance, _ = state_ops.coef_covariance(model)
        assert isinstance(legacy_design, DesignMatrix)
        assert covariance.shape[0] == legacy_design.shape[1]

    def test_recomputed_influence_edf1_uses_centered_diag_f_squared(self):
        """Changed-W inference uses 2*diag(F)-diag(F@F) after profiling the intercept."""
        rng = np.random.default_rng(20260712)
        x = np.linspace(-2.0, 2.0, 240)
        X = pd.DataFrame({"x": x})
        y = rng.poisson(np.exp(0.1 + 0.4 * np.sin(1.5 * x))).astype(float)
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            spline_penalty=2.5,
            features={"x": Spline(n_knots=8, penalty="ssp")},
        )
        model.fit(X, y, offset=np.zeros(len(X)))

        changed_offset = np.linspace(-0.9, 0.7, len(X))
        metrics = model.metrics(X, y, offset=changed_offset)
        X_active, W, _, inverse_augmented, _ = metrics._active_info
        X_dense = X_active.toarray() if hasattr(X_active, "toarray") else np.asarray(X_active)

        sum_w = float(np.sum(W))
        mean_x = (X_dense.T @ W) / sum_w
        X_centered = X_dense - mean_x
        data_gram = X_centered.T @ (W[:, None] * X_centered)
        influence = inverse_augmented[1:, 1:] @ data_gram
        expected_edf = np.diag(influence)
        expected_edf1 = 2.0 * expected_edf - np.diag(influence @ influence)

        actual_edf, actual_edf1 = metrics._influence_edf

        np.testing.assert_allclose(actual_edf, expected_edf, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(actual_edf1, expected_edf1, rtol=1e-11, atol=1e-12)

    def test_coef_table_fallback_uses_diag_f_squared(self, monkeypatch):
        """Standalone coefficient rows use diag(F@F), not row squared norms."""
        from superglm.inference.coef_tables import build_coef_rows
        from superglm.stats import wood_pvalue

        x = np.linspace(-3.0, 3.0, 180)
        X = pd.DataFrame({"x": x})
        y = 0.3 + np.sin(x) + 0.05 * np.cos(4.0 * x)
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            spline_penalty=4.0,
            features={"x": Spline(n_knots=9, penalty="ssp")},
        )
        model.fit(X, y)
        p = len(model.result.beta)
        synthetic_rng = np.random.default_rng(411)
        factor = synthetic_rng.normal(size=(p, p))
        data_gram = factor.T @ factor + np.eye(p)
        penalty = np.diag(np.geomspace(0.05, 30.0, p))
        inverse = np.linalg.inv(data_gram + penalty)
        X_dense = np.linalg.cholesky(data_gram).T
        W = np.ones(p)
        inverse_augmented = np.zeros((p + 1, p + 1))
        inverse_augmented[0, 0] = 1.0 / p
        inverse_augmented[1:, 1:] = inverse
        active_groups = model._groups
        mean_x = np.mean(X_dense, axis=0)
        X_centered = X_dense - mean_x
        centered_data_gram = X_centered.T @ X_centered
        influence = inverse_augmented[1:, 1:] @ centered_data_gram
        expected_edf1 = 2.0 * np.diag(influence) - np.diag(influence @ influence)
        old_edf1 = 2.0 * np.diag(influence) - np.sum(influence * influence, axis=1)
        assert not np.allclose(expected_edf1, old_edf1, rtol=1e-8, atol=1e-10)
        grouped_design = DesignMatrix(
            [DenseGroupMatrix(X_dense)],
            n=p,
            p=p,
        )

        def expose_edf1(_beta, _X, _covariance, edf1, _residual_df):
            return 0.0, 1.0, float(edf1)

        monkeypatch.setattr(wood_pvalue, "wood_test_smooth", expose_edf1)
        rows = build_coef_rows(
            groups=model._groups,
            specs=model._specs,
            interaction_specs=model._interaction_specs,
            result=model.result,
            X_a=grouped_design,
            W=W,
            XtWX_inv_aug=inverse_augmented,
            active_groups=active_groups,
            known_scale=model._distribution.scale_known,
            group_edf_map=None,
            reml_lambdas=getattr(model, "_reml_lambdas", None),
            lambda2=model.lambda2,
            n_obs=p,
        )
        spline_row = next(row for row in rows if row.is_spline)

        assert spline_row.ref_df == pytest.approx(float(np.sum(expected_edf1)))

    def test_different_X_without_rank_info_uses_selected_evaluation_groups(self):
        """Legacy fitted results must not silently pair evaluation W with the fit design."""
        x_fit = np.linspace(-1.0, 1.0, 60)
        X_fit = pd.DataFrame({"x": x_fit})
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        )
        model.fit(X_fit, 0.5 + 1.7 * x_fit)
        _publish_result_revision(model, rank_info=None)

        x_eval = np.linspace(3.0, 7.0, len(X_fit))
        X_eval = pd.DataFrame({"x": x_eval})
        metrics = ModelMetrics(model, X_eval, 0.5 + 1.7 * x_eval)
        X_active, W, inverse, _, _ = metrics._active_info
        X_dense = X_active.toarray() if hasattr(X_active, "toarray") else np.asarray(X_active)
        expected = x_eval[:, None]

        np.testing.assert_allclose(X_dense, expected, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(
            inverse,
            np.linalg.inv(expected.T @ (W[:, None] * expected)),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_legacy_unpenalized_zero_coefficient_remains_selected(self):
        """Legacy fits must not confuse a valid zero estimate with deselection."""
        x = np.linspace(-1.0, 1.0, 100)
        X = pd.DataFrame({"x": x})
        y = 2.5 + 0.1 * np.cos(np.pi * x)
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        )
        model.fit(X, y)
        assert model.result.beta[0] == pytest.approx(0.0, abs=1e-14)
        _publish_result_revision(model, rank_info=None)

        metrics = ModelMetrics(model, X, y, _mu=model._fit_mu)
        design, _, _, _, active_groups = metrics._active_info

        assert design.shape[1] == 1
        assert [group.name for group in active_groups] == ["x"]
        assert metrics.leverage.sum() > 0.9
        summary_row = next(row for row in model.summary()._coef_rows if row.name == "x")
        assert summary_row.se > 0.0
        assert summary_row.edf > 0.9

    def test_direct_metrics_without_X_uses_retained_fit_frame(self, fitted_poisson):
        """The documented fit-frame fallback must pass the resolved frame to predict."""
        model, X, y, w = fitted_poisson

        metrics = ModelMetrics(model, y=y, sample_weight=w)

        assert metrics._X is X
        # Exact: ``_mu`` is the output of this same ``predict`` call on the same frame.
        np.testing.assert_allclose(metrics._mu, model.predict(X), rtol=0.0, atol=0.0)

    def test_evaluation_aliases_override_fit_time_estimability(self):
        """Rank loss on evaluation rows leaves the training fit's standard errors intact in ``summary()`` while still truncating the alias in evaluation-row leverage."""
        rng = np.random.default_rng(20260716)
        x1 = rng.normal(size=240)
        x2 = rng.normal(size=240)
        X_fit = pd.DataFrame({"x1": x1, "x2": x2})
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x1": Numeric(), "x2": Numeric()},
        )
        model.fit(X_fit, 0.5 + 0.8 * x1 - 0.3 * x2)

        X_eval = pd.DataFrame({"x1": x1, "x2": x1})
        metrics = model.metrics(X_eval, 0.5 + 0.5 * x1)
        own = {row.name: row.se for row in model.summary()._coef_rows}
        assert {row.name: row.se for row in metrics.summary()._coef_rows} == own
        # the influence diagonal sums to the edf with the intercept: 1 + one slope.
        # The alias is truncated, so the retained slope block is one-dimensional
        # and each row's quadratic form rounds within 8 u of its value; the sum
        # of n non-negative terms adds gamma_n (Higham 2002, section 3.1).
        roundings = (len(metrics.leverage) + 8) * np.finfo(float).eps / 2
        assert metrics.leverage.sum() == pytest.approx(2.0, rel=roundings, abs=0.0)

    @pytest.mark.parametrize("alias_scale", [1.0, 1e4, 1e6, 1e8])
    def test_evaluation_alias_rank_is_stable_across_column_scales(self, alias_scale):
        """Moment roundoff near the Gram cutoff must not revive an aliased column in evaluation-row leverage."""
        x = np.linspace(-2.0, 2.0, 120)
        X_fit = pd.DataFrame({"x1": x, "x2": np.cos(x)})
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x1": Numeric(), "x2": Numeric()},
        )
        model.fit(X_fit, 1.0 + 2.0 * x)

        X_eval = pd.DataFrame({"x1": x, "x2": alias_scale * x})
        metrics = model.metrics(X_eval, 1.0 + 2.0 * x)
        own = {row.name: row.se for row in model.summary()._coef_rows}
        assert {row.name: row.se for row in metrics.summary()._coef_rows} == own
        # the influence diagonal sums to the edf with the intercept: 1 + one slope.
        # The alias is truncated, so the retained slope block is one-dimensional
        # and each row's quadratic form rounds within 8 u of its value; the sum
        # of n non-negative terms adds gamma_n (Higham 2002, section 3.1).
        roundings = (len(metrics.leverage) + 8) * np.finfo(float).eps / 2
        assert metrics.leverage.sum() == pytest.approx(2.0, rel=roundings, abs=0.0)

    def test_evaluation_missing_category_keeps_the_levels_fitted_error(self):
        """A level absent from the evaluation rows keeps the standard error from its training fit in ``metrics().summary()``."""
        categories = ["A", "B", "C"]
        fit_levels = np.tile(categories, 60)
        X_fit = pd.DataFrame({"category": pd.Categorical(fit_levels, categories=categories)})
        y_fit = np.select(
            [fit_levels == "B", fit_levels == "C"],
            [1.5, 2.0],
            default=0.5,
        )
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"category": Categorical(base="first")},
        )
        model.fit(X_fit, y_fit)

        eval_levels = np.tile(["A", "B"], 60)
        X_eval = pd.DataFrame({"category": pd.Categorical(eval_levels, categories=categories)})
        metrics = model.metrics(X_eval, np.where(eval_levels == "B", 1.5, 0.5))
        own, read = (
            next(row for row in table._coef_rows if row.name == "category[C]")
            for table in (model.summary(), metrics.summary())
        )

        assert read.estimable and read.se == own.se > 0.0

    def test_numeric_evaluation_summary_does_not_build_smooth_R_factor(self, monkeypatch):
        """Parametric summaries must not eagerly pay for a Wood-test factorization."""
        import superglm.inference.coef_tables as coef_tables
        import superglm.inference.metrics as metrics_module

        x = np.linspace(-1.0, 1.0, 120)
        X_fit = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        )
        model.fit(X_fit, 0.5 + 1.2 * x)
        metrics = model.metrics(pd.DataFrame({"x": x + 2.0}), 0.5 + 1.2 * (x + 2.0))

        def unexpected_factor(_gram):
            pytest.fail("numeric summary built an unused smooth-test factor")

        monkeypatch.setattr(metrics_module, "factor_from_gram", unexpected_factor)
        monkeypatch.setattr(coef_tables, "factor_from_gram", unexpected_factor)

        assert metrics._build_coef_rows()

    def test_changed_weight_inference_skips_discarded_augmented_decomposition(self, monkeypatch):
        """Reweighted inference decomposes only the raw and profiled systems it consumes."""
        import superglm.inference.covariance as covariance_module
        import superglm.inference.metrics as metrics_module
        from superglm._group_matrix._group_matrix_execution import MatrixExecutionPlan

        rng = np.random.default_rng(20260718)
        X = pd.DataFrame({"x": rng.normal(size=180), "z": rng.normal(size=180)})
        y = 0.4 + 0.7 * X["x"].to_numpy() - 0.2 * X["z"].to_numpy()
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric(), "z": Numeric()},
        )
        model.fit(X, y)
        metrics = model.metrics(X, y, sample_weight=np.linspace(0.7, 1.3, len(X)))

        metrics_calls = 0

        # Both entry points count: a decomposition this path consumes is one it
        # performed, whether or not the shared policy had to certify it against
        # the observation factor.
        def counted_decomposition(module, name, bump):
            module_original = getattr(module, name)

            def counted(matrix, *args, **kwargs):
                bump()
                return module_original(matrix, *args, **kwargs)

            return counted

        def bump_metrics():
            nonlocal metrics_calls
            metrics_calls += 1

        monkeypatch.setattr(
            MatrixExecutionPlan,
            "moments",
            lambda *_args, **_kwargs: pytest.fail("rebuilt the grouped raw Gram"),
        )
        # This used to count every way out of ``inference/covariance.py`` -- the
        # Gram entry point and the factor route the certification band sends it
        # to -- and assert zero.  That claim now holds by construction: the dead
        # covariance chain was deleted (PR "Delete the covariance chain no
        # production fit reaches") and the module has no decomposition entry
        # point left to take.  Asserted rather than assumed, so reintroducing
        # one there reddens this test instead of slipping past it.
        assert not any(
            hasattr(covariance_module, name)
            for name in ("decompose_gram", "decompose_gram_if_authoritative", "decompose_factor")
        )
        for name in ("decompose_gram", "decompose_gram_if_authoritative", "decide_data_rank"):
            monkeypatch.setattr(
                metrics_module,
                name,
                counted_decomposition(metrics_module, name, bump_metrics),
            )

        _ = metrics._active_info

        assert metrics_calls == 2  # raw inverse + reusable profiled data rank

    def test_numeric_evaluation_does_not_allocate_full_fitted_penalty(self, monkeypatch):
        """Evaluation penalty assembly stays in compact active coordinates."""
        import superglm.reml.penalty_algebra as penalty_algebra

        rng = np.random.default_rng(20260719)
        X_fit = pd.DataFrame({f"x{i}": rng.normal(size=100) for i in range(12)})
        features = {name: Numeric() for name in X_fit}
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features=features,
        )
        model.fit(X_fit, 0.5 + 0.2 * X_fit["x0"].to_numpy())
        X_eval = X_fit.copy()

        monkeypatch.setattr(
            penalty_algebra,
            "build_penalty_matrix",
            lambda *_args, **_kwargs: pytest.fail("allocated a full fitted-width penalty"),
        )

        metrics = model.metrics(X_eval, 0.5 + 0.2 * X_eval["x0"].to_numpy())
        assert metrics.coefficient_se

    def test_evaluation_skips_transforms_for_unselected_terms(self, monkeypatch):
        """Sparse evaluation should transform only terms represented in active coordinates."""
        rng = np.random.default_rng(20260717)
        X_fit = pd.DataFrame({"x1": rng.normal(size=180), "x2": rng.normal(size=180)})
        model = SuperGLM(
            family="gaussian",
            selection_penalty=100.0,
            penalty_features=["x2"],
            features={"x1": Numeric(), "x2": Numeric()},
        )
        model.fit(X_fit, 1.0 + 0.7 * X_fit["x1"].to_numpy())
        assert model.result.rank_info.selected_group_names == ("x1",)
        monkeypatch.setattr(
            model._specs["x2"],
            "transform",
            lambda _values: pytest.fail("unselected x2 transform was evaluated"),
        )

        X_eval = X_fit.copy()
        metrics = model.metrics(X_eval, 1.0 + 0.7 * X_eval["x1"].to_numpy())

        assert metrics.coefficient_se

    def test_dense_weighted_moments_are_stable_under_large_translation(self):
        """Legacy dense designs use anchor-centered accumulation before profiling."""
        from superglm.inference._metrics_design import weighted_moments

        x = 1e12 + np.linspace(-1.0, 1.0, 80)
        weights = np.linspace(0.5, 1.5, len(x))
        _, _, centered = weighted_moments(x[:, None], weights)
        shifted = x - x[0]
        expected = np.dot(weights, (shifted - np.average(shifted, weights=weights)) ** 2)

        assert centered[0, 0] == pytest.approx(expected, rel=1e-12)

    def test_evaluation_chunk_budget_accounts_for_live_row_buffers(self):
        """Advertised row-buffer budget covers transform, projection, and algebra temporaries."""
        from superglm.inference._metrics_design import (
            _MAX_DESIGN_CHUNK_BYTES,
            EvaluationDesign,
        )

        width = 4096
        fake_model = SimpleNamespace(result=SimpleNamespace(beta=np.zeros(width)))
        design = EvaluationDesign(fake_model, pd.DataFrame({"x": [0.0]}), np.arange(width))
        one_buffer_bytes = design.chunk_rows * width * np.dtype(np.float64).itemsize

        assert 5 * one_buffer_bytes <= _MAX_DESIGN_CHUNK_BYTES

    def test_sparse_evaluation_chunk_size_uses_selected_term_width(self):
        """A wide inactive model must not force tiny batches for one selected term."""
        from superglm.inference._metrics_design import EvaluationDesign

        width = 4096
        prediction_plan = {
            "features": [
                {"beta_idx": np.array([0])},
                {"beta_idx": np.arange(1, width)},
            ],
            "interactions": [],
        }
        fake_model = SimpleNamespace(
            result=SimpleNamespace(beta=np.zeros(width)),
            _prediction_plan=prediction_plan,
        )

        design = EvaluationDesign(fake_model, pd.DataFrame({"x": [0.0]}), np.array([0]))

        assert design.chunk_rows == 8192

    def test_evaluation_summary_omits_fit_only_categorical_level_counts(self):
        """Evaluation summaries must not label training category counts as evaluation counts."""
        category_fit = np.array(["A"] * 40 + ["B"] * 40)
        X_fit = pd.DataFrame({"category": category_fit})
        y_fit = np.where(category_fit == "B", 2.0, 0.5)
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"category": Categorical(base="first")},
        )
        model.fit(X_fit, y_fit)

        category_eval = np.array(["A"] * 10 + ["B"] * 70)
        X_eval = pd.DataFrame({"category": category_eval})
        metrics = model.metrics(X_eval, np.where(category_eval == "B", 2.0, 0.5))
        category_row = next(row for row in metrics._build_coef_rows() if "category[" in row.name)

        assert category_row.level_n_obs is None
        assert category_row.level_exposure_share is None

    def test_evaluation_summary_reads_no_evaluation_row(self, monkeypatch):
        """Calling ``metrics(other_X, other_y).summary()`` reuses the training fit's summary without transforming the evaluation rows."""
        x_fit = np.linspace(-1.0, 1.0, 120)
        X_fit = pd.DataFrame({"x": x_fit})
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        )
        model.fit(X_fit, 0.25 + 0.6 * x_fit)

        x_eval = np.linspace(2.0, 4.0, len(X_fit))
        X_eval = pd.DataFrame({"x": x_eval})
        metrics = model.metrics(X_eval, 0.25 + 0.6 * x_eval)
        spec = model._specs["x"]
        original_transform = spec.transform
        transformed_rows: list[int] = []

        def counted_transform(values):
            transformed_rows.append(len(values))
            return original_transform(values)

        monkeypatch.setattr(spec, "transform", counted_transform)

        metrics.summary()

        assert transformed_rows == []

    def test_a_saved_evaluation_keeps_the_errors_of_the_fit_it_was_made_from(self):
        """A saved ``metrics()`` evaluation must keep the coefficients, standard errors and p-values of the fit it was built from after the model is refitted, rather than mixing the new fit's table with the old fit's deviance."""
        rng = np.random.default_rng(9153)
        X = pd.DataFrame({"x": rng.uniform(-1, 1, 400), "g": rng.choice(list("abc"), 400)})
        y = rng.poisson(np.exp(0.3 * X["x"])).astype(float)
        features = {"x": Spline(k=6), "g": Categorical(base="a")}
        model = SuperGLM(family="poisson", selection_penalty=0.0, features=features).fit(X, y)
        read_now, saved = (model.metrics(X[:100], y[:100]) for _ in range(2))

        def read(m):
            rows = [(row.name, row.coef, row.se, row.wald_p) for row in m.summary()._coef_rows]
            return rows, m.intercept_se, m.deviance

        first = read(read_now)
        model.fit(X, 5.0 * y)
        assert read(saved) == first != read(model.metrics(X[:100], y[:100]))

    def test_direct_metrics_without_X_uses_fitted_design(self, fitted_poisson):
        """Simulation diagnostics may supply fitted means without repeating fit X."""
        model, _, y, weights = fitted_poisson
        metrics = ModelMetrics(model, y=y, sample_weight=weights, _mu=model._fit_mu)

        X_active, _, _, _, _ = metrics._active_info

        assert X_active.shape[0] == len(y)


# ── Information criteria ──────────────────────────────────────────


class TestInformationCriteria:
    def test_aic_formula(self, metrics_obj):
        """AIC = -2*LL + 2*edf."""
        expected = -2.0 * metrics_obj.log_likelihood + 2.0 * metrics_obj.effective_df
        np.testing.assert_allclose(metrics_obj.aic, expected)

    def test_bic_formula(self, metrics_obj):
        """BIC = -2*LL + log(n)*edf."""
        expected = (
            -2.0 * metrics_obj.log_likelihood + np.log(metrics_obj.n_obs) * metrics_obj.effective_df
        )
        np.testing.assert_allclose(metrics_obj.bic, expected)

    def test_bic_ge_aic(self, metrics_obj):
        """BIC >= AIC when n >= e^2 ≈ 7.4 (which it always is here)."""
        assert metrics_obj.bic >= metrics_obj.aic - 1e-10

    def test_aicc_formula(self, metrics_obj):
        edf = metrics_obj.effective_df
        n = metrics_obj.n_obs
        expected = metrics_obj.aic + 2 * edf * (edf + 1) / (n - edf - 1)
        np.testing.assert_allclose(metrics_obj.aicc, expected)

    def test_ebic_ge_bic(self, metrics_obj):
        """EBIC(gamma>0) >= BIC."""
        assert metrics_obj.ebic(gamma=0.5) >= metrics_obj.bic - 1e-10

    def test_ebic_gamma_zero_equals_bic(self, metrics_obj):
        """EBIC(gamma=0) == BIC."""
        np.testing.assert_allclose(metrics_obj.ebic(gamma=0.0), metrics_obj.bic, atol=1e-10)

    def test_frequency_weighted_criteria_match_literal_row_replication(self):
        rng = np.random.default_rng(2190)
        n = 90
        x = rng.normal(size=n)
        y = 0.4 + 0.7 * x + rng.normal(scale=1.3, size=n)
        weights = rng.integers(1, 5, size=n).astype(float)
        X = pd.DataFrame({"x": x})
        weighted_model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
            weight_semantics="frequency",
        ).fit(X, y, sample_weight=weights)

        repeated_rows = np.repeat(np.arange(n), weights.astype(int))
        repeated_X = X.iloc[repeated_rows].reset_index(drop=True)
        repeated_y = y[repeated_rows]
        repeated_model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
            weight_semantics="frequency",
        ).fit(repeated_X, repeated_y)

        weighted = weighted_model.metrics(X, y, sample_weight=weights)
        repeated = repeated_model.metrics(repeated_X, repeated_y)
        assert weighted._likelihood_size == pytest.approx(np.sum(weights))
        assert weighted.bic == pytest.approx(repeated.bic, rel=2e-12)
        assert weighted.aicc == pytest.approx(repeated.aicc, rel=2e-12)
        assert weighted_model.summary()["information_criteria"]["bic"] == pytest.approx(
            repeated_model.summary()["information_criteria"]["bic"],
            rel=2e-12,
        )
        assert weighted_model.summary()["information_criteria"]["aicc"] == pytest.approx(
            repeated_model.summary()["information_criteria"]["aicc"],
            rel=2e-12,
        )

    def test_tweedie_prior_weights_keep_physical_row_count_in_criteria(self):
        rng = np.random.default_rng(2191)
        n = 100
        x = rng.normal(size=n)
        y = np.maximum(rng.gamma(shape=1.7, scale=np.exp(0.2 + 0.1 * x), size=n), 1e-8)
        weights = np.linspace(0.3, 3.0, n)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family=Tweedie(p=1.5),
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y, sample_weight=weights)
        metrics = model.metrics(X, y, sample_weight=weights)
        edf = metrics.effective_df + 1  # Include the estimated dispersion parameter.

        assert metrics._likelihood_size == float(n)
        assert metrics.bic == pytest.approx(-2.0 * metrics.log_likelihood + np.log(n) * edf)
        assert metrics.aicc == pytest.approx(
            metrics.aic + 2.0 * edf * (edf + 1.0) / (n - edf - 1.0)
        )
        assert model.summary()["information_criteria"]["bic"] == pytest.approx(metrics.bic)
        assert model.summary()["information_criteria"]["aicc"] == pytest.approx(metrics.aicc)


@pytest.mark.parametrize(
    ("family", "expected"),
    [
        pytest.param("poisson", True, id="poisson"),
        pytest.param("binomial", True, id="binomial"),
        pytest.param("negative_binomial", True, id="negative-binomial"),
        pytest.param("gaussian", False, id="gaussian"),
        pytest.param("gamma", False, id="gamma"),
        pytest.param("tweedie", False, id="tweedie"),
    ],
)
def test_metrics_known_scale_dispatch_matches_distribution_contract(family, expected):
    """Inference reference laws must follow the family's dispersion contract."""
    from superglm.distributions import Binomial, Gaussian, NegativeBinomial

    families = {
        "poisson": Poisson(),
        "binomial": Binomial(),
        "negative_binomial": NegativeBinomial(theta=2.5),
        "gaussian": Gaussian(),
        "gamma": Gamma(),
        "tweedie": Tweedie(p=1.5),
    }
    metrics = object.__new__(ModelMetrics)
    metrics._family = families[family]

    assert metrics._known_scale is expected


# ── Null model ────────────────────────────────────────────────────


class TestNullModel:
    @pytest.mark.pins_behaviour
    def test_a_log_link_subclass_with_its_own_mapping_takes_the_general_path(self):
        """A ``LogLink`` subclass that changes its mapping is not the built-in log link.

        A control against master, whose scoring evaluated the subclass's own mapping; it
        guards this change's closed-form shortcut, which first admitted any subclass.

        With ``link(mu) = log(mu)/2`` the null fit must minimise the deviance of that
        mapping, so its null deviance equals the deviance of the intercept-only fit
        through it, computed here by a 1-D minimisation. Mutation: the closed-form
        shortcut admitted any ``LogLink`` subclass and reported 0.473376.
        """
        from scipy.optimize import minimize_scalar

        from superglm.links import LogLink
        from superglm.model.fit_ops import _compute_null_mu

        class HalfLog(LogLink):
            def link(self, mu):
                return np.log(mu) / 2.0

            def inverse(self, eta):
                return np.exp(2.0 * eta)

            def deriv_inverse(self, eta):
                return 2.0 * np.exp(2.0 * eta)

        y = np.array([1.0, 4.0, 2.0, 5.0])
        w = np.ones(4)
        offset = np.array([-0.5, 0.5, -0.5, 0.5])
        family = Poisson()
        mu = _compute_null_mu(y, w, offset, family, HalfLog(), weight_semantics="prior")
        got = float(np.sum(family.deviance_unit(y, mu)))
        best = minimize_scalar(
            lambda b: float(np.sum(family.deviance_unit(y, np.exp(2.0 * (b + offset))))),
            bracket=(-2.0, 0.0, 2.0),
            tol=1e-12,
        )
        assert got == pytest.approx(best.fun, rel=1e-9)

    def test_null_mu_equals_weighted_mean(self):
        """_null_mu should be the weighted mean of y, not a zero-replaced mean."""
        rng = np.random.default_rng(42)
        n = 1000
        x = rng.standard_normal(n)
        # Sparse Poisson: many zeros
        eta = -1.5 + 0.3 * x
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"x": x})

        model = SuperGLM(family="poisson", selection_penalty=0, features={"x": Numeric()})
        model.fit(X, y)
        m = model.metrics(X, y)

        expected_null_mu = np.average(y, weights=np.ones(n))
        np.testing.assert_allclose(m._null_mu[0], expected_null_mu, rtol=1e-6)

    def test_null_mu_with_offset(self):
        """_null_mu with offset should satisfy the score equation, not ignore offset."""
        rng = np.random.default_rng(55)
        n = 500
        x = rng.standard_normal(n)
        offset = rng.standard_normal(n) * 0.5
        eta = 0.3 + 0.2 * x + offset
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"x": x})

        model = SuperGLM(family="poisson", selection_penalty=0, features={"x": Numeric()})
        model.fit(X, y, offset=offset)
        m = model.metrics(X, y, offset=offset)

        # Null mu should NOT be constant when offset is present
        assert m._null_mu.std() > 0.01
        # Score equation: sum(w*(y - mu)) should be near zero at the MLE
        score = np.sum(y - m._null_mu)
        assert abs(score) < 1.0

    def test_sqrt_offset_null_mu_matches_explicit_intercept_only_fit(self):
        """The sqrt-link null deviance is the minimum of its written-out deviance.

        It is never above an explicit intercept-only fit's, whose solver stops at
        its own tolerance (here 3e-10 relative above the minimum).
        """
        from scipy.optimize import minimize_scalar

        offset = np.tile([-3.0, -2.0, -1.0, 0.0, 1.0], 10)
        y = np.tile([5.0, 2.0, 1.0, 1.0, 3.0], 10)
        X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, len(y))})
        model = SuperGLM(
            family="poisson",
            link="sqrt",
            selection_penalty=0.0,
            features={"x": Numeric()},
            tol=1e-10,
        ).fit(X, y, offset=offset)
        explicit_null = SuperGLM(
            family="poisson",
            link="sqrt",
            selection_penalty=0.0,
            features={},
            tol=1e-10,
        ).fit(X, y, offset=offset)

        metrics = model.metrics(X.copy(), y.copy(), offset=offset.copy())

        def deviance(b):
            mu = (b + offset) ** 2
            with np.errstate(divide="ignore"):
                return 2.0 * np.sum(y * np.log(y / mu) - (y - mu))

        grid = np.linspace(-10.0, 10.0, 20001)
        start = grid[np.argmin([deviance(b) for b in grid])]
        reference = minimize_scalar(
            deviance,
            bounds=(start - 1e-3, start + 1e-3),
            method="bounded",
            options={"xatol": 1e-12},
        ).fun
        assert metrics.null_deviance == pytest.approx(reference, rel=2e-11, abs=2e-11)
        assert metrics.null_deviance <= explicit_null.result.deviance
        assert model._fit_stats.null_deviance == pytest.approx(metrics.null_deviance)

    def test_sqrt_offset_fit_reuses_null_mu_when_priming_caches(self, monkeypatch):
        import superglm.model.fit_ops as fit_ops

        offset = np.tile([-0.4, -0.2, 0.0, 0.2, 0.4], 8)
        y = np.tile([1.0, 2.0, 4.0, 3.0, 1.0], 8)
        X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, len(y))})
        original_compute_null_mu = fit_ops._compute_null_mu
        calls = 0

        def counted_compute_null_mu(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original_compute_null_mu(*args, **kwargs)

        monkeypatch.setattr(fit_ops, "_compute_null_mu", counted_compute_null_mu)

        model = SuperGLM(
            family="poisson",
            link="sqrt",
            selection_penalty=0.0,
            features={"x": Numeric()},
            tol=1e-10,
        ).fit(X, y, offset=offset)

        assert calls == 1
        np.testing.assert_array_equal(
            model._fit_null_mu,
            model.metrics(X, y, offset=offset)._null_mu,
        )

    @staticmethod
    def _wide_offset_null(family, half_span, weights):
        """An intercept-only fit on two offset groups, and its null deviance in closed form.

        Under the log link with variance mu**p the null intercept is
        ``log(sum(w*y*exp((1-p)*o)) / sum(w*exp((2-p)*o)))``. The unit deviance
        is written out per family, independently of the package.
        """
        y = np.tile([2.0, 4.0], 100)
        offset = np.repeat([-half_span, half_span], 100)
        power = {"poisson": 1.0, "gamma": 2.0}[family]
        intercept = np.log(np.sum(weights * y * np.exp((1.0 - power) * offset))) - np.log(
            np.sum(weights * np.exp((2.0 - power) * offset))
        )
        mu = np.exp(intercept + offset)
        unit = (
            y * np.log(y / mu) - (y - mu) if family == "poisson" else (y - mu) / mu - np.log(y / mu)
        )
        model = SuperGLM(family=family, link="log", features={}, n_jobs=1)
        model.fit(pd.DataFrame(index=range(y.size)), y, sample_weight=weights, offset=offset)
        return model, y, offset, 2.0 * np.sum(weights * unit)

    @pytest.mark.parametrize(
        ("family", "half_span", "fractional"),
        [("poisson", 40.0, False), ("gamma", 6.0, False), ("gamma", 6.0, True)],
    )
    def test_wide_offset_null_model_is_the_intercept_only_fit(self, family, half_span, fractional):
        """The offset-aware null model reaches its root however far the offsets put it.

        Offsets 80 log units apart left the Poisson null fit 14 units short of
        its root after 25 steps (null deviance 1.96e9 against 47236), and a
        Gamma start 5 units below its root overshot to the predictor bound and
        stayed there. The model fitted is itself the null model, so the
        explained deviance is 0. The deviance is stationary at the root, so
        1e-10 is far above what the root's rounding leaves in it.
        """
        weights = np.random.default_rng(3).uniform(0.2, 2.0, 200) if fractional else np.ones(200)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model, y, offset, reference = self._wide_offset_null(family, half_span, weights)
            deviance = model.summary()["deviance"]
            metrics = model.metrics(
                pd.DataFrame(index=range(y.size)), y, sample_weight=weights, offset=offset
            )
            assert model.result.converged
            assert metrics.null_deviance == pytest.approx(reference, rel=1e-10)
        assert deviance["null_deviance"] == pytest.approx(reference, rel=1e-10)
        assert deviance["explained_deviance"] == pytest.approx(0.0, abs=1e-10)
        assert metrics.explained_deviance == pytest.approx(0.0, abs=1e-10)

    @staticmethod
    def _null_metrics(family, y, offset, link=None, weights=None):
        """The public null figures of ``y`` under ``offset``, from an intercept-only model."""
        X = pd.DataFrame(index=range(len(y)))
        model = SuperGLM(family=family, link=link, features={}, n_jobs=1)
        model.fit(
            X,
            np.tile([1.0, 2.0], len(y) // 2)
            if family != "binomial"
            else np.tile([0.0, 1.0], len(y) // 2),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            metrics = model.metrics(X, y, sample_weight=weights, offset=offset)
            return SimpleNamespace(
                null_deviance=metrics.null_deviance,
                null_log_likelihood=metrics.null_log_likelihood,
            )

    @staticmethod
    def _nb_null_reference(y, offset, theta):
        """The NB2 null deviance at the root of its intercept score, written out."""
        from scipy.optimize import brentq

        def score(b):
            mu = np.exp(b + offset)
            return float(np.sum((y - mu) / (1.0 + mu / theta)))

        mu = np.exp(brentq(score, -50.0, 50.0, xtol=1e-15) + offset)
        return 2.0 * np.sum(y * np.log(y / mu) - (y + theta) * np.log((y + theta) / (mu + theta)))

    @pytest.mark.pins_behaviour
    def test_null_model_takes_the_limit_at_the_edge_of_the_means(self):
        """A response on the family's boundary has its null at the limit: deviance 0.

        Zero counts under offsets of +-25 reported a null deviance of 720.05 and
        all binomial successes under +-20 reported 390.23: a stand-in mean
        spread by the offset. The limit is the predictor bound, where a Poisson
        mean is exp(-80) and a binomial one the probability cap 1 - 1e-7.

        Master's 25 scoring steps also reached the limit here; it pins what the
        stand-in shortcut of an intermediate revision broke.
        """
        zeros = self._null_metrics("poisson", np.zeros(100), np.repeat([-25.0, 25.0], 50))
        assert 0.0 <= zeros.null_deviance <= 2e-10 * 100
        assert zeros.null_log_likelihood == pytest.approx(0.0, abs=2e-10 * 100)
        ones = self._null_metrics("binomial", np.ones(100), np.repeat([-20.0, 20.0], 50))
        assert ones.null_deviance == pytest.approx(-2.0 * 100 * np.log1p(-1e-7), rel=1e-6)

    @pytest.mark.parametrize("family", ["poisson", Tweedie(1.99)], ids=["poisson", "tweedie"])
    @pytest.mark.parametrize("spread", [0.0, 1e-12, 1.0])
    def test_a_claim_free_holdout_has_nothing_to_explain(self, family, spread):
        """A user evaluating ``metrics()`` on an all-zero Poisson or Tweedie holdout would see negative explained deviance (-13.3, or -4,249 with tiny offset spread) or inflated null deviance (8,987 at p=1.99) instead of 0."""
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"x": rng.uniform(size=500)})
        model = SuperGLM(family=family, selection_penalty=0.0, features={"x": Numeric()})
        model.fit(X, rng.poisson(0.2, 500).astype(float))
        held = X.iloc[:50]
        offset = np.linspace(0.0, spread, 50)
        metrics = model.metrics(held, np.zeros(50), offset=offset)
        assert metrics.null_deviance == metrics.null_log_likelihood == 0.0
        assert metrics.explained_deviance == 0.0

    @staticmethod
    def _missed_poisson_offsets_120_apart():
        from scipy.special import logsumexp

        y = np.r_[np.zeros(98), [4.0, 8.0]]
        offset = np.r_[np.full(98, -60.0), [60.0, 60.0]]
        eta = np.log(y.sum()) - logsumexp(offset) + offset
        positive = y > 0
        reference = 2.0 * (
            np.sum(y[positive] * (np.log(y[positive]) - eta[positive])) - np.sum(y - np.exp(eta))
        )
        return ("poisson", None, y, offset), reference, 1e-10

    @staticmethod
    def _missed_binomial_cauchit():
        from scipy.optimize import minimize_scalar

        y = np.tile([1.0, 0.0], 50)
        offset = np.tile([-4.0, 4.0], 50)

        def deviance(b):
            return -2.0 * np.sum(np.log(0.5 + np.arctan((2.0 * y - 1.0) * (b + offset)) / np.pi))

        grid = np.linspace(-30.0, 30.0, 6001)
        start = grid[np.argmin([deviance(b) for b in grid])]
        best = minimize_scalar(
            deviance,
            bounds=(start - 0.01, start + 0.01),
            method="bounded",
            options={"xatol": 1e-12},
        )
        return ("binomial", "cauchit", y, offset), best.fun, 1e-9

    @staticmethod
    def _missed_binomial_cloglog_offsets_40_apart(clipped: bool = False):
        from scipy.optimize import minimize_scalar

        from superglm.links import _CLOGLOG_LINK_ETA_MAX

        rng = np.random.default_rng(1)
        offset = np.repeat([-20.0, 20.0], 200)
        y = (rng.random(400) < np.where(offset > 0, 0.865, 0.0)).astype(float)
        cells, counts = np.unique(np.column_stack([offset, y]), axis=0, return_counts=True)
        u_offset, u_y, u_w = cells[:, 0], cells[:, 1], counts.astype(float)

        def clipped_deviance(b):
            # The package's clips: eta into [-20, its cap], the probability into 1e-7.
            eta = np.clip(np.atleast_1d(b)[:, None] + u_offset, -20.0, _CLOGLOG_LINK_ETA_MAX)
            mu = np.clip(-np.expm1(-np.exp(eta)), 1e-7, 1.0 - 1e-7)
            return -2.0 * np.sum(u_w * (u_y * np.log(mu) + (1.0 - u_y) * np.log1p(-mu)), axis=1)

        def likelihood_deviance(b):
            # The likelihood in the predictor, 1 - p = exp(-exp(eta)): the scored model
            # holds non-events past the cloglog cap, so its null is the likelihood's (#743).
            t = np.exp(np.atleast_1d(b)[:, None] + u_offset)
            with np.errstate(divide="ignore"):
                log_p = np.where(t > np.log(2.0), np.log1p(-np.exp(-t)), np.log(-np.expm1(-t)))
            # each term only where the response carries it: 0 * inf is not a row
            return -2.0 * np.sum(u_w * (np.where(u_y > 0.0, log_p, 0.0) - (1.0 - u_y) * t), axis=1)

        deviance = clipped_deviance if clipped else likelihood_deviance

        grid = np.linspace(-80.0, 80.0, 160001)
        start = grid[int(np.argmin(deviance(grid)))]
        best = minimize_scalar(
            lambda b: float(deviance(b)[0]),
            bounds=(start - 1e-3, start + 1e-3),
            method="bounded",
            options={"xatol": 1e-12},
        )
        return ("binomial", "cloglog", y, offset), best.fun, 1e-9

    @staticmethod
    def _missed_poisson_sqrt():
        # The intercept -3 puts both groups' means on their responses, 9 and 1.
        return ("poisson", "sqrt", np.tile([9.0, 1.0], 50), np.tile([0.0, 2.0], 50)), 0.0, 0.0

    def _missed_nb2_uniform_offsets(self):
        rng = np.random.default_rng(11)
        rng.uniform(size=4000)  # the draws of the reviewer's reproducer before its offsets
        offset = rng.uniform(-15.0, 15.0, 400)
        y = np.tile([2.0, 4.0], 200)
        reference = self._nb_null_reference(y, offset, 2.0)
        return (NegativeBinomial(theta=2.0), None, y, offset), reference, 1e-10

    @pytest.mark.parametrize(
        "case",
        [
            "poisson_offsets_120_apart",
            "binomial_cauchit",
            "binomial_cloglog_offsets_40_apart",
            "poisson_sqrt",
            "nb2_uniform_offsets",
        ],
    )
    def test_null_model_reaches_the_minimum_scoring_missed(self, case):
        """Null fits that Fisher scoring left short, or at the wrong minimum, silently or not.

        - Poisson/log with offsets 120 apart used every step before it found
          a bracket: 21,125,996 against the closed form 1.35919.
        - Binomial/cauchit stopped at the stationary point between two minima:
          510.26 against 360.57.
        - Poisson/sqrt kept the branch its start was on: 1418.18, where the
          intercept -3 fits both groups exactly (1e-8 bounds the minimiser's
          rounding there).
        - NB2/log with offsets uniform on -15 to 15 converged linearly from one
          side and warned at its step limit on a correct number.
        - Binomial/cloglog with offsets 40 apart: Brent's bounded method, given
          the bracket around the best candidate, settled on another plateau of
          the clipped deviance, 647.85 against 134.37; it now starts from the
          best candidate. The rows hold non-events past the cap, so the null
          read is the likelihood's (#743), 4e-5 below the clipped one.
        """
        (family, link, y, offset), reference, rel = getattr(self, f"_missed_{case}")()
        metrics = self._null_metrics(family, y, offset, link=link)
        assert metrics.null_deviance == pytest.approx(reference, rel=rel, abs=1e-8)

    @pytest.mark.pins_behaviour
    def test_clipped_cloglog_null_starts_from_the_best_candidate(self):
        """Pins: the clipped null search reaches its own minimum under cloglog offsets 40 apart.

        ``metrics()`` on those rows reads the likelihood's null since #743 (the
        case above).  A model that holds no row against its outcome still reads
        the clipped null, whose search is held to its minimum here: 134.37293,
        where Brent's bounded method once settled on a plateau at 647.85.
        """
        from superglm.links import CloglogLink
        from superglm.model.fit_ops import _compute_null_mu

        (_, _, y, offset), reference, rel = self._missed_binomial_cloglog_offsets_40_apart(
            clipped=True
        )
        mu = _compute_null_mu(
            y, np.ones(len(y)), offset, Binomial(), CloglogLink(), weight_semantics="frequency"
        )
        deviance = float(np.sum(Binomial().deviance_unit(y, mu)))
        assert deviance == pytest.approx(reference, rel=rel, abs=1e-8)

    @pytest.mark.pins_behaviour
    @pytest.mark.parametrize("family", ["binomial", "nb2", "nb2_wide"])
    def test_convex_null_model_takes_newton_steps(self, family):
        """A null deviance convex in the intercept is found in a few Newton steps.

        The binomial/logit and NB2/log null fits under exposure offsets take at
        most 8 Newton points and evaluate the deviance at most 4 times, only
        after a step that crossed the root; Brent's method alone evaluates it
        16 times or more, which doubled the logit null fit's time against
        master's scoring at 678k rows. Under offsets uniform on -15 to 15 the
        NB2 step needs the observed information: Fisher scoring there converges
        linearly and took 126 points. ``binomial`` and ``nb2`` pin master's
        cost; ``nb2_wide`` is a fix, which master's 25 scoring points failed.
        Mutations: skip the Newton path (all three), Fisher information in the
        step (``nb2_wide``).
        """
        from superglm.links import LogitLink, LogLink
        from superglm.model.fit_ops import _compute_null_mu

        rng = np.random.default_rng(0)
        n = 5000
        offset = np.log(rng.uniform(0.003, 1.0, n))
        weights = rng.uniform(0.5, 2.0, n)
        if family == "binomial":
            distribution, link = Binomial(), LogitLink()
            y = (rng.random(n) < 0.05 * np.exp(offset)).astype(float)
        elif family == "nb2_wide":
            distribution, link = NegativeBinomial(theta=2.0), LogLink()
            offset = rng.uniform(-15.0, 15.0, n)
            y = np.tile([2.0, 4.0], n // 2)
        else:
            distribution, link = NegativeBinomial(theta=1.5), LogLink()
            y = rng.poisson(0.04 * np.exp(offset)).astype(float)
        counts = {"deviance": 0, "points": 0}
        unit, derivative = distribution.deviance_unit, link.deriv_inverse

        def counted_unit(response, mean):
            counts["deviance"] += 1
            return unit(response, mean)

        def counted_derivative(eta):
            counts["points"] += 1
            return derivative(eta)

        distribution.deviance_unit = counted_unit
        link.deriv_inverse = counted_derivative
        _compute_null_mu(y, weights, offset, distribution, link, weight_semantics="prior")
        assert counts["points"] <= 8
        assert counts["deviance"] <= 4

    def test_null_model_with_no_predictor_for_the_mean_is_nan(self):
        """A null model whose link has no predictor for the mean response is NaN, with a warning.

        A Gaussian log-link holdout with a mean of zero or below has no null
        intercept: ``metrics()`` raised ``ValueError`` (an argmin of no
        candidates), as the null statistics of ``fit()`` on such a response
        did. Master returned NaN for the null figures.
        """
        rng = np.random.default_rng(0)
        n = 200
        offset = np.log(rng.uniform(0.2, 1.0, n))
        X = pd.DataFrame({"x": rng.uniform(size=n)})
        model = SuperGLM(family="gaussian", link="log", features={}, n_jobs=1)
        model.fit(X, np.exp(0.3 + offset) + rng.normal(0.0, 0.1, n), offset=offset)
        for holdout in (rng.normal(-0.2, 1.0, n), np.tile([-1.0, 1.0], n // 2)):
            with pytest.warns(ConvergenceWarning, match="null model .* has no fit") as caught:
                metrics = model.metrics(X, holdout, offset=offset)
                assert np.isnan(metrics.null_deviance)
                assert np.isnan(metrics.null_log_likelihood)
            assert sum("has no fit" in str(w.message) for w in caught) == 1

    def test_null_model_that_stops_short_says_so(self, monkeypatch):
        """A null fit stopped short warns that the null figures are its last step's.

        The limit is forced; the stopped null deviance is the last step's, above
        the root's. A claim-free response, whose null sits in the limit, needs no
        limit and stays silent even under offsets 80 apart, where the stand-in
        mean once gave a null deviance of 4.71e9.
        """
        import superglm.model.fit_ops as fit_ops

        offset = np.random.default_rng(11).uniform(-15.0, 15.0, 400)
        y = np.tile([2.0, 4.0], 200)
        X = pd.DataFrame(index=range(y.size))
        monkeypatch.setattr(fit_ops, "_NULL_MAX_ITER", 1, raising=False)
        model = SuperGLM(family=NegativeBinomial(theta=2.0), features={}, n_jobs=1)
        with pytest.warns(
            ConvergenceWarning, match="intercept-only null model .* used its step limit"
        ):
            model.fit(X, y, offset=offset)
            null_deviance = model.summary()["deviance"]["null_deviance"]
        assert null_deviance > self._nb_null_reference(y, offset, 2.0)
        monkeypatch.undo()

        claim_free = self._null_metrics("poisson", np.zeros(200), np.repeat([-40.0, 40.0], 100))
        assert 0.0 <= claim_free.null_deviance <= 2e-10 * 200


# ── Deviance ──────────────────────────────────────────────────────


class TestDeviance:
    def test_null_deviance_gt_residual(self, metrics_obj):
        """Model should improve on the null (intercept-only) model."""
        assert metrics_obj.null_deviance > metrics_obj.deviance

    def test_explained_deviance_in_range(self, metrics_obj):
        """Explained deviance should be in [0, 1] for a well-fitting model."""
        assert 0 <= metrics_obj.explained_deviance <= 1

    def test_pearson_chi2_positive(self, metrics_obj):
        assert metrics_obj.pearson_chi2 > 0

    def test_holdout_deviance_and_explained_deviance_use_holdout_rows(self):
        rng = np.random.default_rng(221)
        x_train = rng.normal(size=600)
        X_train = pd.DataFrame({"x": x_train})
        y_train = rng.poisson(np.exp(0.2 + 0.35 * x_train)).astype(float)
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X_train, y_train)

        x_holdout = rng.normal(size=180)
        X_holdout = pd.DataFrame({"x": x_holdout})
        y_holdout = rng.poisson(40.0 * np.exp(0.2 + 0.35 * x_holdout)).astype(float)
        weights = np.linspace(0.5, 2.0, len(y_holdout))
        metrics = model.metrics(X_holdout, y_holdout, sample_weight=weights)

        expected = float(
            np.sum(
                weights
                * model._distribution.deviance_unit(
                    y_holdout,
                    metrics._mu,
                )
            )
        )
        assert metrics.deviance == pytest.approx(expected)
        assert not np.isclose(metrics.deviance, model.result.deviance)
        assert metrics.explained_deviance == pytest.approx(1.0 - expected / metrics.null_deviance)

    def test_evaluation_zero_null_deviance_matches_fit_stats_guard(self):
        X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 40)})
        y = np.full(len(X), 3.5)
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y)

        metrics = model.metrics(X.copy(), y.copy())

        assert metrics.null_deviance == 0.0
        assert metrics.explained_deviance == 0.0
        assert metrics.summary()["deviance"]["explained_deviance"] == 0.0

    def test_roundoff_scale_null_deviance_uses_zero_null_convention_everywhere(self):
        from superglm.editor.metrics import _compute_metrics

        X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 41)})
        y = np.full(len(X), 0.3)
        weights = np.ones(len(X))
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y)

        metrics = model.metrics(X.copy(), y.copy())
        editor_metrics = _compute_metrics(model, X.copy(), y.copy(), weights, None)

        # np.average left the null mean of a constant 0.3 one ulp off, a
        # roundoff-scale null deviance; the refined weighted mean
        # (``compensated_weighted_mean``) returns 0.3 itself, so the null
        # deviance is the exact zero and the convention reads that branch
        assert metrics.null_deviance == 0.0
        assert model._fit_stats.null_deviance == 0.0
        assert metrics.explained_deviance == 0.0
        assert model._fit_stats.explained_deviance == 0.0
        assert editor_metrics["explained_deviance"] == 0.0

    def test_zero_weight_outlier_does_not_break_active_constant_null_guard(self):
        X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 42)})
        y = np.full(len(X), 0.3)
        y[-1] = 9.0
        weights = np.ones(len(X))
        weights[-1] = 0.0
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y, sample_weight=weights)

        metrics = model.metrics(
            X.copy(),
            y.copy(),
            sample_weight=weights.copy(),
        )

        # the weightless outlier leaves the refined null mean at the active
        # rows' 0.3 exactly (np.average's rounding made it roundoff-positive)
        assert metrics.null_deviance == 0.0
        assert metrics.explained_deviance == 0.0
        assert model._fit_stats.explained_deviance == 0.0

    @pytest.mark.parametrize("units", [1e-11, 1e-30])
    def test_gamma_null_mean_is_the_weighted_mean_in_any_units(self, units):
        """A Gamma/log fit and its deviance are unit-free, so its explained deviance is too."""
        rng = np.random.default_rng(12)
        X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 2000)})
        y = rng.gamma(3.0, np.exp(0.5 + 0.8 * X["x"].to_numpy()) / 3.0)

        def explained(scale):
            model = SuperGLM(family="gamma", selection_penalty=0.0, features={"x": Numeric()})
            model.fit(X, scale * y)
            return model.metrics(X, scale * y).explained_deviance, model

        reference, _ = explained(1.0)
        rescaled, model = explained(units)

        # Two converged fits differ in their coefficients by up to the solver's
        # tol (1e-6); the deviance is stationary there, so it moves by O(tol^2).
        assert rescaled == pytest.approx(reference, rel=1e-9)
        assert model._fit_stats.explained_deviance == pytest.approx(reference, rel=1e-9)

    @pytest.mark.pins_behaviour
    @pytest.mark.parametrize("link", ["identity", "inverse"])
    @pytest.mark.parametrize("units", [1e-11, 1e11])
    def test_offset_null_intercept_takes_the_same_steps_in_any_units(self, link, units):
        """The offset null model's stop does not depend on the response's units.

        Under the identity and inverse links the intercept carries the
        response's units or their inverse. A fixed ``|step| < 1e-8`` stopped a
        Gamma null model after one step, 7e-4 (identity, units 1e-11) and 8e-3
        (inverse, units 1e11) from its mean, and an absolute ``xatol`` on the
        intercept does the same to Brent's method. The Gamma deviance does not
        change with the units, and it is stationary at the null, so the
        rescaled null deviance agrees to ``gamma_n``; the means agree to the
        minimiser's resolution in the intercept, ``sqrt(u)`` relative.
        Mutation: ``"xatol": 1e-12``. It pins the units invariance master's
        scoring loop already had, restated for the minimiser.
        """
        from superglm._roundoff import gamma
        from superglm.links import IdentityLink, InverseLink
        from superglm.model.fit_ops import _compute_null_mu

        rng = np.random.default_rng(20261030)
        n = 500
        x = rng.uniform(0.0, 1.0, n)
        weights = rng.uniform(0.5, 2.0, n)
        wave = np.sin(6.0 * x)
        if link == "identity":
            link_fn, power = IdentityLink(), 1.0
            mean, offset = 2.0 + 0.8 * wave + 0.6 * x, 0.8 * wave
        else:
            link_fn, power = InverseLink(), -1.0
            mean, offset = 1.0 / (0.5 + 0.2 * wave + 0.1 * x), 0.2 * wave
        y = rng.gamma(4.0, mean / 4.0)

        def null_mean(scale):
            mu = _compute_null_mu(
                scale * y,
                weights,
                scale**power * offset,
                Gamma(),
                link_fn,
                weight_semantics="prior",
            )
            return mu / scale, float(np.sum(weights * Gamma().deviance_unit(y, mu / scale)))

        reference, reference_deviance = null_mean(1.0)
        rescaled, rescaled_deviance = null_mean(units)
        assert rescaled_deviance == pytest.approx(reference_deviance, rel=gamma(n), abs=0.0)
        np.testing.assert_allclose(rescaled, reference, rtol=np.sqrt(np.finfo(float).eps), atol=0.0)

    @pytest.mark.pins_behaviour
    def test_constant_response_null_within_eight_ulps_is_the_exact_null(self):
        """Pin the 8-ulp exact-null branch of ``_explained_deviance``, both ways.

        A constant response under a constant offset still reaches it: the
        null intercept ``0.3 - 1.0`` plus the offset rounds 1 ulp from 0.3
        (``(-0.7) + 1.0 == 0.30000000000000004`` in IEEE binary64, whereas
        ``(0.3 - 0.1) + 0.1 == 0.3`` is exact once the constant-offset path
        uses the compensated weighted mean), so the null deviance is
        roundoff-positive and the convention must read the null as exact
        (explained 0).  A null mean 16 ulps away is outside the convention
        and keeps the ratio.  Mutations: ``numerically_exact`` forced False
        fails the first two asserts, forced True the last.
        """
        from superglm._utils import _explained_deviance

        X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 41)})
        y = np.full(len(X), 0.3)
        offset = np.full(len(X), 1.0)
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y, offset=offset)
        metrics = model.metrics(X.copy(), y.copy(), offset=offset.copy())
        assert metrics.null_deviance > 0.0
        assert metrics.explained_deviance == 0.0

        weights = np.ones(len(y))
        ulp = np.spacing(0.3)
        far = y + 16.0 * ulp
        null_deviance = float(np.sum((y - far) ** 2))
        deviance = 0.25 * null_deviance
        assert _explained_deviance(deviance, null_deviance, y, far, weights) == pytest.approx(0.75)

    def test_ulp_guard_preserves_genuine_small_scale_signal(self):
        x = np.linspace(-1.0, 1.0, 41)
        X = pd.DataFrame({"x": x})
        y = 3e-8 + 2e-10 * x
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y)

        metrics = model.metrics(X.copy(), y.copy())

        assert 0.0 < metrics.null_deviance < 1e-15
        assert metrics.explained_deviance > 0.99
        assert model._fit_stats.explained_deviance > 0.99

    @pytest.mark.parametrize("base", [3e-8, 1e100])
    def test_ulp_guard_preserves_adjacent_float_two_level_signal(self, base):
        x = np.tile([0.0, 1.0], 50)
        X = pd.DataFrame({"x": x})
        adjacent = np.nextafter(base, np.inf)
        y = np.where(x == 0.0, base, adjacent)
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y)

        metrics = model.metrics(X.copy(), y.copy())
        raw_explained = 1.0 - metrics.deviance / metrics.null_deviance

        assert raw_explained > 0.5
        assert metrics.explained_deviance == pytest.approx(raw_explained)
        assert model._fit_stats.explained_deviance == pytest.approx(raw_explained)


# ── Residuals ─────────────────────────────────────────────────────


class TestResiduals:
    def test_deviance_residuals_sum_sq_approx_deviance(self, metrics_obj):
        """sum(r_dev^2) should approximately equal the deviance."""
        r = metrics_obj.residuals("deviance")
        np.testing.assert_allclose(np.sum(r**2), metrics_obj.deviance, rtol=0.01)

    @pytest.mark.parametrize("kind", ["deviance", "pearson"])
    def test_frequency_weighted_residual_squares_aggregate_literal_copies(self, kind):
        rng = np.random.default_rng(2196)
        n = 90
        x = rng.normal(size=n)
        y = rng.poisson(np.exp(0.1 + 0.3 * x)).astype(float)
        weights = rng.integers(1, 5, size=n).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Numeric()},
            weight_semantics="frequency",
        ).fit(X, y, sample_weight=weights)

        compressed = model.metrics(X, y, sample_weight=weights).residuals(kind)
        repeated_rows = np.repeat(np.arange(n), weights.astype(int))
        repeated_X = X.iloc[repeated_rows].reset_index(drop=True)
        repeated_y = y[repeated_rows]
        literal = model.metrics(repeated_X, repeated_y).residuals(kind)
        literal_squares_by_row = np.bincount(
            repeated_rows,
            weights=literal**2,
            minlength=n,
        )

        np.testing.assert_allclose(
            compressed**2,
            literal_squares_by_row,
            rtol=2e-12,
            atol=2e-12,
        )

    def test_pearson_residuals_mean_approx_zero(self, metrics_obj):
        """Pearson residuals should have mean approximately 0."""
        r = metrics_obj.residuals("pearson")
        assert abs(np.mean(r)) < 0.5  # rough check

    def test_response_residuals(self, metrics_obj):
        """Response residuals are just y - mu."""
        r = metrics_obj.residuals("response")
        np.testing.assert_allclose(r, metrics_obj._y - metrics_obj._mu)

    def test_working_residuals(self, metrics_obj):
        """Working residuals are (y - mu) / mu for log link."""
        r = metrics_obj.residuals("working")
        np.testing.assert_allclose(r, (metrics_obj._y - metrics_obj._mu) / metrics_obj._mu)

    def test_retained_sqrt_eta_and_working_residual_preserve_fitted_sign(
        self, _fitted_poisson_shared
    ):
        from superglm.links import SqrtLink

        # Fresh instance: this test mutates private attributes on ModelMetrics.
        model, X, y_fit, w = _fitted_poisson_shared
        metrics_obj = ModelMetrics(model, X, y_fit, sample_weight=w)

        # Seed the retained solver coordinate explicitly. This represents a
        # fitted state with both inverse-link branches and isolates metrics
        # from changes to the fitter's admissible eta domain.
        fitted_eta = np.linspace(-2.0, 2.0, metrics_obj.n_obs)
        mu = fitted_eta**2
        y = mu + np.linspace(0.1, 0.2, metrics_obj.n_obs)
        metrics_obj._link = SqrtLink()
        metrics_obj._mu = mu
        metrics_obj._y = y
        metrics_obj.__dict__["_working_eta_mu"] = (fitted_eta, mu)

        assert np.any(fitted_eta < 0.0)
        # Exact: the seeded array is returned, not recomputed.
        np.testing.assert_allclose(metrics_obj.eta, fitted_eta, rtol=0.0, atol=0.0)
        expected_working = (y - mu) / (2.0 * fitted_eta)
        np.testing.assert_allclose(
            metrics_obj.residuals("working"),
            expected_working,
            rtol=0.0,
            atol=0.0,
        )

    @pytest.mark.parametrize("retain_fit_state", [True, False])
    def test_public_sqrt_holdout_eta_and_working_residual_preserve_negative_branch(
        self,
        retain_fit_state,
    ):
        rng = np.random.default_rng(225)
        n = 600
        x = rng.normal(size=n)
        offset = rng.uniform(-3.0, 0.0, size=n)
        eta_true = 1.2 + 0.25 * x + offset
        y = rng.poisson(np.maximum(np.abs(eta_true), 0.2) ** 2).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            link="sqrt",
            selection_penalty=0.0,
            features={"x": Numeric()},
            max_iter=100,
            retain_fit_state=retain_fit_state,
        ).fit(X, y, offset=offset)

        holdout_X = X.copy()
        holdout_y = y.copy()
        holdout_offset = offset.copy()
        fitted_eta = model._predict_eta_exact(holdout_X, holdout_offset)
        assert np.any(fitted_eta < 0.0), "fixture must exercise the negative fitted branch"
        metrics = model.metrics(holdout_X, holdout_y, offset=holdout_offset)

        assert not metrics._uses_fit_design
        # Exact: both are the one exact-predictor routine on the same frame and offset.
        np.testing.assert_allclose(metrics.eta, fitted_eta, rtol=0.0, atol=0.0)
        expected_working = (y - metrics._mu) / (2.0 * fitted_eta)
        np.testing.assert_allclose(
            metrics.residuals("working"),
            expected_working,
            rtol=0.0,
            atol=0.0,
        )

    def test_unknown_residual_raises(self, metrics_obj):
        with pytest.raises(ValueError, match="Unknown residual type"):
            metrics_obj.residuals("bogus")

    def test_quantile_residuals_poisson(self, metrics_obj):
        """Quantile residuals should be approximately standard normal."""
        r = metrics_obj.residuals("quantile")
        assert abs(np.mean(r)) < 0.3
        assert 0.5 < np.std(r) < 1.5

    def test_quantile_residuals_gamma(self):
        """Quantile residuals for Gamma should be approximately N(0,1)."""
        rng = np.random.default_rng(42)
        n = 1000
        x = rng.standard_normal(n)
        mu = np.exp(1.0 + 0.3 * x)
        shape = 5.0  # phi = 1/shape = 0.2
        y = rng.gamma(shape, scale=mu / shape, size=n)
        X = pd.DataFrame({"x": x})

        model = SuperGLM(
            family="gamma",
            selection_penalty=0.001,
            features={"x": Numeric()},
        )
        model.fit(X, y)
        m = model.metrics(X, y)
        r = m.residuals("quantile")

        assert r.shape == (n,)
        assert abs(np.mean(r)) < 0.15
        assert 0.7 < np.std(r) < 1.3

    def test_poisson_quantile_residual_cdf_is_frequency_weight_invariant(self):
        rng = np.random.default_rng(2192)
        n = 160
        x = rng.normal(size=n)
        y = rng.poisson(np.exp(0.2 + 0.25 * x)).astype(float)
        weights = rng.integers(1, 5, size=n).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Numeric()},
            weight_semantics="frequency",
        ).fit(X, y, sample_weight=weights)

        weighted = model.metrics(X, y, sample_weight=weights).residuals(
            "quantile",
            seed=2192,
        )
        unit_weight = model.metrics(X.copy(), y.copy()).residuals(
            "quantile",
            seed=2192,
        )

        # Exact: the weights are all one, so no operand differs between the two runs.
        np.testing.assert_allclose(weighted, unit_weight, rtol=0.0, atol=0.0)

    def test_gaussian_quantile_residuals_match_frequency_row_replication(self):
        rng = np.random.default_rng(2193)
        n = 80
        x = rng.normal(size=n)
        y = 0.3 + 0.5 * x + rng.normal(scale=1.1, size=n)
        weights = rng.integers(1, 5, size=n).astype(float)
        X = pd.DataFrame({"x": x})
        weighted_model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
            weight_semantics="frequency",
        ).fit(X, y, sample_weight=weights)

        repeated_rows = np.repeat(np.arange(n), weights.astype(int))
        repeated_X = X.iloc[repeated_rows].reset_index(drop=True)
        repeated_y = y[repeated_rows]
        repeated_model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={"x": Numeric()},
            weight_semantics="frequency",
        ).fit(repeated_X, repeated_y)

        weighted = weighted_model.metrics(X, y, sample_weight=weights).residuals("quantile")
        repeated = repeated_model.metrics(repeated_X, repeated_y).residuals("quantile")
        np.testing.assert_allclose(
            repeated,
            weighted[repeated_rows],
            rtol=2e-12,
            atol=2e-12,
        )

    def test_quantile_residuals_tweedie(self):
        """Quantile residuals for Tweedie should be approximately standard normal."""
        rng = np.random.default_rng(42)
        n = 2000
        x = rng.standard_normal(n)
        mu = np.exp(1.0 + 0.3 * x)
        y = generate_tweedie_cpg(n, mu, phi=1.0, p=1.5, rng=rng)
        y = np.maximum(y, 0.0)
        X = pd.DataFrame({"x": x})

        model = SuperGLM(
            family=Tweedie(p=1.5),
            selection_penalty=0.001,
            features={"x": Numeric()},
        )
        model.fit(X, y)
        m = model.metrics(X, y)
        qr = m.residuals("quantile")

        assert qr.shape == (n,)
        assert np.all(np.isfinite(qr))
        # Well-specified model: quantile residuals should be ~N(0,1)
        assert abs(np.mean(qr)) < 0.15
        assert abs(np.std(qr) - 1.0) < 0.15

    def test_tweedie_quantile_residuals_retain_prior_weight_precision(self):
        rng = np.random.default_rng(2194)
        n = 180
        x = rng.normal(size=n)
        mu = np.exp(0.2 + 0.15 * x)
        weights = np.linspace(0.4, 2.5, n)
        y = generate_tweedie_cpg(
            n,
            mu,
            phi=0.8 / weights,
            p=1.5,
            rng=rng,
        )
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family=Tweedie(p=1.5),
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y, sample_weight=weights)

        prior_weighted = model.metrics(X, y, sample_weight=weights).residuals(
            "quantile",
            seed=2194,
        )
        unit_weighted = model.metrics(X.copy(), y.copy(), sample_weight=np.ones(n)).residuals(
            "quantile",
            seed=2194,
        )

        assert not np.allclose(prior_weighted, unit_weighted)

    def test_tweedie_metrics_reject_nonpositive_prior_weights(self):
        rng = np.random.default_rng(2195)
        n = 70
        X = pd.DataFrame({"x": rng.normal(size=n)})
        y = np.maximum(rng.gamma(shape=1.5, scale=1.0, size=n), 1e-8)
        model = SuperGLM(
            family=Tweedie(p=1.5),
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y, sample_weight=np.ones(n))
        invalid_weights = np.ones(n)
        invalid_weights[0] = 0.0

        with pytest.raises(ValueError, match="strictly positive"):
            model.metrics(X.copy(), y.copy(), sample_weight=invalid_weights)

    @pytest.mark.parametrize(
        ("case", "message"),
        [
            ("negative", "nonnegative"),
            ("all_zero", "not be all zero"),
            ("nan", "finite"),
        ],
    )
    def test_non_tweedie_metrics_reject_invalid_frequency_weights(
        self,
        fitted_poisson,
        case,
        message,
    ):
        model, X, y, _ = fitted_poisson
        weights = np.ones(len(y))
        if case == "negative":
            weights[0] = -1.0
        elif case == "all_zero":
            weights[:] = 0.0
        else:
            weights[0] = np.nan

        with pytest.raises(ValueError, match=message):
            model.metrics(X.copy(), y.copy(), sample_weight=weights)


# ── Leverage ──────────────────────────────────────────────────────


class TestLeverage:
    def test_leverage_bounded(self, metrics_obj):
        """All leverage values should be in [0, 1]."""
        h = metrics_obj.leverage
        assert np.all(h >= 0)
        assert np.all(h <= 1.0 + 1e-10)

    def test_leverage_sum_approx_edf(self, metrics_obj):
        """sum(h_i) should approximate effective_df."""
        h_sum = np.sum(metrics_obj.leverage)
        # Leverage sum ≈ p_active (not exactly edf due to shrinkage),
        # but should be in the right ballpark
        assert h_sum > 0
        assert h_sum < metrics_obj.n_obs


# ── Cook's distance ──────────────────────────────────────────────


class TestCooksDistance:
    def test_cooks_nonnegative(self, metrics_obj):
        assert np.all(metrics_obj.cooks_distance >= 0)

    def test_std_deviance_residuals_exist(self, metrics_obj):
        r = metrics_obj.std_deviance_residuals
        assert r.shape == (metrics_obj.n_obs,)
        assert np.all(np.isfinite(r))

    def test_std_pearson_residuals_exist(self, metrics_obj):
        r = metrics_obj.std_pearson_residuals
        assert r.shape == (metrics_obj.n_obs,)
        assert np.all(np.isfinite(r))


class TestInfluenceMatchesTextbook:
    """Leverage, standardised residuals and Cook's distance on an unpenalised Poisson fit.

    The reference is the textbook construction from the fitted means and a design
    the test builds itself: W = diag(mu) (the Poisson log link is canonical, so
    observed and expected information agree), h = diag of the hat matrix of
    W^(1/2) D, r_P = (y - mu) / sqrt(mu), r_D the signed deviance residual,
    standardised residuals r / sqrt(phi (1 - h)) and Cook's distance
    r_P^2 h / (p phi (1 - h)^2) (Williams, Applied Statistics 36, 1987;
    McCullagh and Nelder, Generalized Linear Models, 2nd ed., 1989, section 12.7).
    """

    @pytest.fixture
    def influence_case(self):
        rng = np.random.default_rng(20261125)
        n = 400
        x = rng.uniform(0.0, 2.0, n)
        x[0] = 8.0  # one row of high leverage, where the (1 - h) factors matter
        g = rng.choice(["a", "b", "c"], n)
        eta = -0.3 + 0.6 * x + np.where(g == "b", 0.4, np.where(g == "c", -0.5, 0.0))
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"x": x, "g": g})
        model = SuperGLM(
            family="poisson",
            features={"x": Numeric(), "g": Categorical(base="first")},
            selection_penalty=0.0,
        )
        model.fit(X, y)
        design = np.column_stack([np.ones(n), x, g == "b", g == "c"]).astype(np.float64)
        return model.metrics(X, y), y, np.asarray(model.predict(X), dtype=np.float64), design

    @staticmethod
    def _reference(y, mu, design):
        from scipy.linalg import qr
        from scipy.special import xlogy

        root_w = np.sqrt(mu)[:, None] * design
        q, _ = qr(root_w, mode="economic")
        h = np.sum(q**2, axis=1)
        r_p = (y - mu) / np.sqrt(mu)
        r_d = np.sign(y - mu) * np.sqrt(np.maximum(2.0 * (xlogy(y, y / mu) - (y - mu)), 0.0))
        # h from a QR of W^(1/2) D has error of order u cond^2 (an implementation
        # may use the normal equations); every comparison below scales from it.
        h_tol = 64.0 * UNIT_ROUNDOFF * np.linalg.cond(root_w) ** 2
        return h, r_p, r_d, h_tol

    def test_leverage_matches_the_hat_matrix_and_sums_to_the_coefficient_count(
        self, influence_case
    ):
        """Halved or otherwise wrong leverage would mislead every influence screen."""
        metrics, y, mu, design = influence_case
        h, _, _, h_tol = self._reference(y, mu, design)
        np.testing.assert_allclose(metrics.leverage, h, rtol=0, atol=h_tol)
        assert abs(np.sum(metrics.leverage) - design.shape[1]) <= len(y) * h_tol
        assert h[0] > 0.3, "fixture needs a high-leverage row"

    def test_standardised_residuals_match_their_textbook_definition(self, influence_case):
        """Standardised residuals 30% too large would flag ordinary rows as outliers."""
        metrics, y, mu, design = influence_case
        h, r_p, r_d, h_tol = self._reference(y, mu, design)
        assert metrics.phi == 1.0
        # d/dh of r / sqrt(1 - h) is r / (2 (1 - h)^1.5).
        for actual, r in (
            (metrics.std_pearson_residuals, r_p),
            (metrics.std_deviance_residuals, r_d),
        ):
            expected = r / np.sqrt(1.0 - h)
            atol = h_tol * np.max(np.abs(r)) / (1.0 - h.max()) ** 1.5 + 64.0 * UNIT_ROUNDOFF * (
                np.max(np.abs(expected))
            )
            np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)

    def test_cooks_distance_matches_its_textbook_definition(self, influence_case):
        """A Cook's distance short of one (1 - h) factor halves the most influential row's score."""
        metrics, y, mu, design = influence_case
        h, r_p, _, h_tol = self._reference(y, mu, design)
        p = design.shape[1]
        expected = r_p**2 * h / (p * (1.0 - h) ** 2)
        rtol = h_tol * (1.0 / h.min() + 2.0 / (1.0 - h.max())) + 64.0 * UNIT_ROUNDOFF
        np.testing.assert_allclose(metrics.cooks_distance, expected, rtol=rtol, atol=0)
        assert int(np.argmax(metrics.cooks_distance)) == int(np.argmax(expected))


# ── Active groups ─────────────────────────────────────────────────


class TestActiveGroups:
    def test_n_active_groups(self, metrics_obj):
        """With low lambda, both features should be active."""
        assert metrics_obj.n_active_groups == 2


# ── Summary ───────────────────────────────────────────────────────


class TestSummary:
    def test_summary_keys(self, metrics_obj):
        """Dict-like access still works via __contains__/__getitem__."""
        s = metrics_obj.summary()
        assert "information_criteria" in s
        assert "deviance" in s
        assert "fit" in s
        assert "aic" in s["information_criteria"]
        assert "bic" in s["information_criteria"]

    def test_summary_values_finite(self, metrics_obj):
        s = metrics_obj.summary()
        for key, section in s.items():
            if key in {"standard_errors", "diagnostic_contract"}:
                continue  # tested separately
            for v in section.values():
                assert np.isfinite(v), f"Non-finite value in summary: {v}"

    def test_summary_labels_weighted_residual_and_influence_contract(self, metrics_obj):
        contract = metrics_obj.summary()["diagnostic_contract"]
        assert contract == {
            "deviance_pearson_residuals": "compressed-row aggregate",
            "response_working_quantile_residuals": "per-row",
            "leverage_standardized_residuals_cooks_distance": ("compressed weighted-cell deletion"),
        }

    def test_summary_header_prints_the_likelihood_and_information_criteria(self, poisson_data):
        """The header numbers beside Log-Likelihood, Deviance, AIC, AICc and BIC equal
        their definitions at the printed precision, in text and HTML; a value printed in
        another's slot would pass a label check."""
        import re

        X, y, _ = poisson_data
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x1": Numeric(), "x2": Numeric()},
        ).fit(X, y)
        summary = model.metrics(X, y).summary()
        mu = np.asarray(model.predict(X), dtype=np.float64)
        n, k = len(y), 3  # unpenalised: intercept and two slopes
        ll = float(np.sum(poisson.logpmf(y, mu)))
        aic = -2.0 * ll + 2.0 * k
        expected = {
            "Log-Likelihood": ll,
            "Deviance": float(2.0 * np.sum(xlogy(y, y / mu) - (y - mu))),
            "AIC": aic,
            "AICc": aic + 2.0 * k * (k + 1) / (n - k - 1),
            "BIC": -2.0 * ll + k * np.log(n),
        }

        def assert_printed(label, token):
            decimals = len(token.split(".")[1]) if "." in token else 0
            # Half a unit in the last printed place, plus the value's own rounding.
            bound = 0.5 * 10.0**-decimals * (1.0 + 1e-9)
            assert abs(float(token) - expected[label]) <= bound, (label, token, expected[label])

        text = str(summary)
        html = summary._repr_html_()
        for label in expected:
            (token,) = re.findall(rf"(?<![A-Za-z]){re.escape(label)}:\s+(-?\d+(?:\.\d+)?)", text)
            assert_printed(label, token)
            (cell,) = re.findall(
                rf">{re.escape(label)}:</td>\s*<td[^>]*>(-?\d+(?:\.\d+)?)</td>", html
            )
            assert_printed(label, cell)

    def test_summary_returns_model_summary(self, metrics_obj):
        """summary() returns a ModelSummary object."""
        from superglm.inference.summary import ModelSummary

        s = metrics_obj.summary()
        assert isinstance(s, ModelSummary)

    def test_summary_to_dict(self, metrics_obj):
        """to_dict() returns the raw dict."""
        s = metrics_obj.summary()
        d = s.to_dict()
        assert isinstance(d, dict)
        assert "fit" in d

    def test_summary_str_contains_title(self, metrics_obj):
        """ASCII output contains 'SuperGLM Results'."""
        text = str(metrics_obj.summary())
        assert "SuperGLM Results" in text

    def test_summary_str_contains_family(self, metrics_obj):
        """ASCII output shows family name."""
        text = str(metrics_obj.summary())
        assert "Poisson" in text

    def test_summary_str_contains_intercept(self, metrics_obj):
        """ASCII output has an Intercept row."""
        text = str(metrics_obj.summary())
        assert "Intercept" in text

    def test_summary_str_contains_features(self, metrics_obj):
        """ASCII output lists fitted features."""
        text = str(metrics_obj.summary())
        assert "x1" in text
        assert "x2" in text

    def test_summary_str_contains_extended_ic(self, metrics_obj):
        """ASCII output shows AICc/BIC/EBIC in the header."""
        text = str(metrics_obj.summary())
        assert "AICc" in text
        assert "BIC" in text
        assert "EBIC" in text

    def test_summary_html_output(self, metrics_obj):
        """_repr_html_ produces valid-looking HTML."""
        html = metrics_obj.summary()._repr_html_()
        assert "<table" in html
        assert "SuperGLM Results" in html
        assert "</table>" in html

    def test_summary_repr_is_str(self, metrics_obj):
        """repr() returns the same as str()."""
        s = metrics_obj.summary()
        assert repr(s) == str(s)

    def test_summary_significance_stars(self, metrics_obj):
        """ASCII output contains significance stars and legend."""
        text = str(metrics_obj.summary())
        assert "***" in text
        assert "Signif. codes:" in text

    def test_summary_consistent_width(self, metrics_obj):
        """All box-framed lines should be the same width."""
        text = str(metrics_obj.summary())
        # Lines starting with box-drawing border chars
        box_lines = [
            line
            for line in text.split("\n")
            if line and line[0] in "\u2554\u2551\u2560\u255f\u255a"
        ]
        assert len(box_lines) >= 4
        widths = {len(line) for line in box_lines}
        assert len(widths) == 1, f"Inconsistent widths: {widths}"


class TestSummaryMixedFeatures:
    """Test summary with numeric, categorical, and spline features together."""

    @pytest.fixture
    def mixed_model(self):
        from superglm.features.categorical import Categorical

        rng = np.random.default_rng(42)
        n = 500
        x1 = rng.standard_normal(n)
        region = rng.choice(["A", "B", "C"], n)
        age = rng.uniform(0, 10, n)
        mu = np.exp(
            0.3 * x1 + np.where(region == "B", 0.5, np.where(region == "C", -0.3, 0)) + 0.05 * age
        )
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"x1": x1, "region": region, "age": age})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.001,
            features={
                "x1": Numeric(),
                "region": Categorical(),
                "age": Spline(n_knots=8, penalty="ssp"),
            },
        )
        model.fit(X, y)
        return model, X, y

    def test_mixed_summary_str(self, mixed_model):
        """Summary with all feature types produces valid output."""
        model, X, y = mixed_model
        m = model.metrics(X, y)
        text = str(m.summary())
        # Numeric feature
        assert "x1" in text
        # Categorical levels
        assert "region[" in text
        # Spline per-coefficient rows
        assert "spline" in text
        assert "chi2(" in text

    def test_mixed_summary_html(self, mixed_model):
        """HTML summary with all feature types."""
        model, X, y = mixed_model
        html = model.metrics(X, y).summary()._repr_html_()
        assert "x1" in html
        assert "region[" in html
        assert "spline" in html

    def test_intercept_se_positive(self, mixed_model):
        """Intercept SE should be positive."""
        model, X, y = mixed_model
        m = model.metrics(X, y)
        assert m.intercept_se > 0

    def test_intercept_se_reasonable(self, mixed_model):
        """Intercept SE should be much smaller than 1 for n=500."""
        model, X, y = mixed_model
        m = model.metrics(X, y)
        assert m.intercept_se < 1.0


# ── Integration: spline model ────────────────────────────────────


class TestSplineIntegration:
    def test_spline_model_metrics(self):
        """Smoke test: metrics work with spline features."""
        rng = np.random.default_rng(123)
        n = 300
        x = rng.uniform(0, 10, n)
        y = rng.poisson(np.exp(0.1 * x)).astype(float)
        X = pd.DataFrame({"x": x})
        w = np.ones(n)

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={"x": Spline(n_knots=8, penalty="ssp")},
        )
        model.fit(X, y, sample_weight=w)
        m = model.metrics(X, y, sample_weight=w)

        # All properties should be accessible without error
        assert np.isfinite(m.aic)
        assert np.isfinite(m.bic)
        assert np.isfinite(m.aicc)
        assert np.isfinite(m.log_likelihood)
        assert m.null_deviance > m.deviance
        assert 0 < m.explained_deviance < 1

        r = m.residuals("deviance")
        assert r.shape == (n,)

        h = m.leverage
        assert np.all(h >= 0)
        assert np.all(h <= 1.0 + 1e-10)

        assert np.all(m.cooks_distance >= 0)


# ── Convenience accessor ─────────────────────────────────────────


class TestConvenienceAccessor:
    def test_model_metrics_method(self, fitted_poisson):
        """SuperGLM.metrics() returns a ModelMetrics object."""
        model, X, y, w = fitted_poisson
        m = model.metrics(X, y, sample_weight=w)
        assert isinstance(m, ModelMetrics)


# ── Coefficient standard errors ──────────────────────────────────


class TestCoefficientSE:
    def test_se_keys_match_groups(self, metrics_obj):
        """SE dicts should have one entry per group."""
        se = metrics_obj.coefficient_se
        assert set(se.keys()) == {"x1", "x2"}

    def test_se_positive_for_active_groups(self, metrics_obj):
        """Active groups should have strictly positive SEs."""
        for name, se_arr in metrics_obj.coefficient_se.items():
            assert np.all(se_arr > 0), f"SE for {name} should be positive"

    def test_se_raw_positive(self, metrics_obj):
        """Raw SEs should also be positive for active groups."""
        for name, se_arr in metrics_obj.coefficient_se_raw.items():
            assert np.all(se_arr > 0), f"Raw SE for {name} should be positive"

    def test_se_raw_vs_corrected_poisson(self, metrics_obj):
        """For Poisson, corrected SE uses the Pearson quasi dispersion."""
        dispersion = metrics_obj.pearson_chi2 / max(
            metrics_obj.n_obs - metrics_obj.effective_df,
            1.0,
        )
        for name in metrics_obj.coefficient_se:
            se_corr = metrics_obj.coefficient_se[name]
            se_raw = metrics_obj.coefficient_se_raw[name]
            np.testing.assert_allclose(
                se_corr,
                np.sqrt(dispersion) * se_raw,
                rtol=1e-10,
            )

    def test_overdispersed_poisson_se_applies_documented_quasi_correction(self):
        rng = np.random.default_rng(5225)
        n = 1200
        x = rng.normal(size=n)
        mu = np.exp(0.3 + 0.4 * x)
        theta = 1.5
        y = rng.negative_binomial(theta, theta / (theta + mu)).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Numeric()},
        ).fit(X, y)
        metrics = model.metrics(X, y)

        dispersion = metrics.pearson_chi2 / max(
            metrics.n_obs - metrics.effective_df,
            1.0,
        )
        assert model.result.phi == 1.0
        assert dispersion > 1.5
        raw = metrics.coefficient_se_raw["x"]
        corrected = metrics.coefficient_se["x"]
        np.testing.assert_allclose(
            corrected,
            np.sqrt(dispersion) * raw,
            rtol=1e-12,
            atol=0.0,
        )
        assert not np.array_equal(corrected, raw)

        # Quasi SE accessors are deliberately separate from the default
        # fitted-family coefficient table, which retains phi=1 for Poisson.
        summary = metrics.summary()
        summary_row = next(row for row in summary._coef_rows if row.name == "x")
        assert summary_row.se == pytest.approx(raw[0])
        assert summary_row.se != pytest.approx(corrected[0])
        model_summary = model.summary()
        model_summary_row = next(row for row in model_summary._coef_rows if row.name == "x")
        assert model_summary_row.se == pytest.approx(raw[0])
        np.testing.assert_allclose(
            summary["standard_errors"]["coefficient_se"]["x"],
            corrected,
            rtol=0.0,
            atol=0.0,
        )
        assert summary["standard_errors"]["coefficient_se_scale"] == "quasi-likelihood"
        assert summary["standard_errors"]["rendered_coefficient_se_scale"] == "fitted-family"
        assert model_summary["standard_errors"]["coefficient_se_scale"] == "fitted-family"
        assert model_summary["standard_errors"]["rendered_coefficient_se_scale"] == "fitted-family"

    def test_quasi_se_respects_frequency_weight_row_replication(self):
        """Pearson residual df must follow the family's weight contract."""
        rng = np.random.default_rng(225_1)
        n = 120
        x = rng.normal(size=n)
        y = rng.poisson(np.exp(0.2 + 0.35 * x)).astype(float)
        weights = rng.integers(1, 5, size=n).astype(float)
        X = pd.DataFrame({"x": x})

        weighted_model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Numeric()},
            weight_semantics="frequency",
        ).fit(X, y, sample_weight=weights)
        repeated_rows = np.repeat(np.arange(n), weights.astype(int))
        repeated_X = X.iloc[repeated_rows].reset_index(drop=True)
        repeated_y = y[repeated_rows]
        repeated_model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Numeric()},
            weight_semantics="frequency",
        ).fit(repeated_X, repeated_y)

        weighted = weighted_model.metrics(X, y, sample_weight=weights)
        repeated = repeated_model.metrics(repeated_X, repeated_y)
        expected_residual_df = np.sum(weights) - weighted.effective_df
        assert weighted._coefficient_dispersion == pytest.approx(
            weighted.pearson_chi2 / expected_residual_df
        )
        assert weighted._coefficient_dispersion == pytest.approx(repeated._coefficient_dispersion)
        np.testing.assert_allclose(
            weighted.coefficient_se["x"],
            repeated.coefficient_se["x"],
            rtol=2e-11,
            atol=0.0,
        )
        assert weighted.intercept_se == pytest.approx(repeated.intercept_se, rel=2e-11)
        assert weighted.intercept_se == pytest.approx(
            np.sqrt(weighted._coefficient_dispersion) * weighted.intercept_se_raw,
            rel=2e-11,
        )
        assert weighted.intercept_se != pytest.approx(weighted.intercept_se_raw)
        assert weighted.feature_se("x")["se_coef"] == pytest.approx(
            weighted.coefficient_se["x"][0],
            rel=2e-11,
        )
        assert weighted.feature_se("x")["se_coef"] == pytest.approx(
            repeated.feature_se("x")["se_coef"],
            rel=2e-11,
        )

    def test_se_reasonable_magnitude(self, fitted_poisson):
        """SEs should be much smaller than coefficients for well-determined params."""
        model, X, y, w = fitted_poisson
        m = model.metrics(X, y, sample_weight=w)
        for name in ["x1", "x2"]:
            se = m.coefficient_se[name][0]
            coef = abs(model.result.beta[next(g for g in model._groups if g.name == name).sl][0])
            # SE should be < coefficient for n=500 with reasonable signal
            assert se < coef * 5, f"SE too large relative to coef for {name}"

    def test_inactive_group_gets_zero_se(self):
        """A zeroed-out group should have SE=0."""
        rng = np.random.default_rng(99)
        n = 200
        x1 = rng.standard_normal(n)
        x2 = rng.standard_normal(n)  # irrelevant feature
        y = rng.poisson(np.exp(0.5 * x1)).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.5,  # high penalty to zero out x2
            features={"x1": Numeric(), "x2": Numeric()},
        )
        model.fit(X, y)
        m = model.metrics(X, y)
        se = m.coefficient_se

        # x2 might be zeroed out with high lambda
        for name, se_arr in se.items():
            g = next(g for g in model._groups if g.name == name)
            coef_norm = np.linalg.norm(model.result.beta[g.sl])
            if coef_norm < 1e-12:
                np.testing.assert_array_equal(se_arr, 0.0)

    def test_summary_includes_standard_errors(self, metrics_obj):
        """Summary should include standard_errors section."""
        s = metrics_obj.summary()
        assert "standard_errors" in s
        assert "coefficient_se" in s["standard_errors"]
        assert "coefficient_se_raw" in s["standard_errors"]


class TestFeatureSE:
    def test_numeric_feature_se(self, fitted_poisson):
        """feature_se for numeric returns a scalar SE."""
        model, X, y, w = fitted_poisson
        m = model.metrics(X, y, sample_weight=w)
        result = m.feature_se("x1")
        assert "se_coef" in result
        assert result["se_coef"] > 0

    def test_spline_feature_se(self):
        """feature_se for spline returns grid-aligned SEs."""
        rng = np.random.default_rng(42)
        n = 500
        x = rng.uniform(0, 10, n)
        y = rng.poisson(np.exp(0.1 * x)).astype(float)
        X = pd.DataFrame({"x": x})
        w = np.ones(n)

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={"x": Spline(n_knots=8, penalty="ssp")},
        )
        model.fit(X, y, sample_weight=w)
        m = model.metrics(X, y, sample_weight=w)

        result = m.feature_se("x", n_points=100)
        assert "x" in result
        assert "se_log_relativity" in result
        assert len(result["x"]) == 100
        assert len(result["se_log_relativity"]) == 100
        assert np.all(result["se_log_relativity"] >= 0)
        assert np.any(result["se_log_relativity"] > 0)

    def test_categorical_feature_se(self):
        """feature_se for categorical returns per-level SEs."""
        from superglm.features.categorical import Categorical

        rng = np.random.default_rng(42)
        n = 500
        region = rng.choice(["A", "B", "C", "D"], n)
        mu = np.where(region == "A", 1.0, np.where(region == "B", 1.5, 2.0))
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"region": region})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.001,
            features={"region": Categorical()},
        )
        model.fit(X, y)
        m = model.metrics(X, y)

        result = m.feature_se("region")
        assert "levels" in result
        assert "se_log_relativity" in result
        # Non-base levels should have positive SEs
        assert np.any(result["se_log_relativity"] > 0)


class TestRelativitiesWithSE:
    def test_without_se_no_extra_column(self, fitted_poisson):
        """Default relativities() has no SE column."""
        model, X, y, w = fitted_poisson
        rels = model.relativities(with_se=False)
        for name, df in rels.items():
            assert "se_log_relativity" not in df.columns

    def test_with_se_adds_column(self, fitted_poisson):
        """relativities(with_se=True) adds se_log_relativity column."""
        model, X, y, w = fitted_poisson
        rels = model.relativities(with_se=True)
        for name, df in rels.items():
            assert "se_log_relativity" in df.columns
            assert np.all(np.isfinite(df["se_log_relativity"]))

    def test_spline_relativities_with_se(self):
        """SE column works for spline features in relativities()."""
        rng = np.random.default_rng(42)
        n = 500
        x = rng.uniform(0, 10, n)
        y = rng.poisson(np.exp(0.1 * x)).astype(float)
        X = pd.DataFrame({"x": x})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={"x": Spline(n_knots=8, penalty="ssp")},
        )
        model.fit(X, y)
        rels = model.relativities(with_se=True)
        df = rels["x"]
        assert "se_log_relativity" in df.columns
        assert len(df) == 200  # default n_points from reconstruct
        assert np.all(df["se_log_relativity"] >= 0)

    def test_categorical_relativities_with_se(self):
        """SE column works for categorical features."""
        from superglm.features.categorical import Categorical

        rng = np.random.default_rng(42)
        n = 500
        region = rng.choice(["A", "B", "C"], n)
        mu = np.where(region == "A", 1.0, 2.0)
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"region": region})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.001,
            features={"region": Categorical()},
        )
        model.fit(X, y)
        rels = model.relativities(with_se=True)
        df = rels["region"]
        assert "se_log_relativity" in df.columns
        # Base level should have SE=0
        base_idx = df["level"] == model._specs["region"]._base_level
        assert df.loc[base_idx, "se_log_relativity"].iloc[0] == 0.0

    def test_wood_bayesian_covariance_multi_spline(self):
        """Wood's Bayesian covariance produces finite positive SEs for multi-spline models."""
        rng = np.random.default_rng(42)
        n = 500
        x1 = rng.uniform(0, 10, n)
        x2 = rng.uniform(0, 5, n)
        mu = np.exp(0.1 * x1 - 0.2 * x2)
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.001,
            features={
                "x1": Spline(n_knots=8, penalty="ssp"),
                "x2": Spline(n_knots=6, penalty="ssp"),
            },
        )
        model.fit(X, y)
        m = model.metrics(X, y)

        # Active groups should have finite, positive SEs
        beta = model.result.beta
        for name, se_arr in m.coefficient_se.items():
            g = next(g for g in model._groups if g.name == name)
            if np.linalg.norm(beta[g.sl]) > 1e-12:
                assert np.all(np.isfinite(se_arr)), f"Non-finite SE for {name}"
                assert np.all(se_arr > 0), f"Zero SE for active group {name}"

        # Feature-level curve SEs should be finite and positive
        for name in ["x1", "x2"]:
            fse = m.feature_se(name)
            assert np.all(np.isfinite(fse["se_log_relativity"]))
            assert np.any(fse["se_log_relativity"] > 0)

        # Wald chi2 tests should be finite
        text = str(m.summary())
        assert "chi2(" in text
        assert np.isfinite(m.aic)

    def test_gamma_se_differs_from_raw(self):
        """For Gamma, phi != 1 so coefficient_se != coefficient_se_raw."""
        rng = np.random.default_rng(42)
        n = 500
        x = rng.uniform(1, 5, n)
        mu = np.exp(0.3 * x)
        y = rng.gamma(shape=2.0, scale=mu / 2.0)
        X = pd.DataFrame({"x": x})

        model = SuperGLM(
            family="gamma",
            selection_penalty=0.001,
            features={"x": Numeric()},
        )
        model.fit(X, y)
        m = model.metrics(X, y)

        se_corr = m.coefficient_se["x"][0]
        se_raw = m.coefficient_se_raw["x"][0]
        # phi != 1 for Gamma, so they should differ
        assert se_corr != se_raw
        # Corrected = sqrt(phi) * raw
        np.testing.assert_allclose(se_corr, np.sqrt(m.phi) * se_raw, rtol=1e-10)


# ── Offset SE consistency (model-level vs metrics-level) ───────


class TestOffsetSEConsistency:
    """Exact model SEs and explicit quasi metrics SEs share one covariance geometry."""

    def test_spline_se_agrees_with_offset(self):
        rng = np.random.default_rng(99)
        n = 1000
        x = rng.uniform(0, 1, n)
        offset = rng.standard_normal(n) * 0.3
        eta = 0.5 + np.sin(2 * np.pi * x) * 0.4 + offset
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"x": x})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={"x": Spline(n_knots=8)},
        )
        model.fit(X, y, offset=offset)

        # Model-level SE (from _coef_covariance via relativities)
        rels = model.relativities(with_se=True)
        model_se = rels["x"]["se_log_relativity"].values

        # Metrics-level SE (from _active_info via feature_se)
        m = model.metrics(X, y, offset=offset)
        fse = m.feature_se("x")
        metrics_se = fse["se_log_relativity"]

        np.testing.assert_allclose(
            metrics_se,
            np.sqrt(m._coefficient_dispersion) * model_se,
            rtol=2e-10,
            atol=1e-12,
        )

    def test_categorical_se_agrees_with_offset(self):
        rng = np.random.default_rng(77)
        n = 1000
        groups = rng.choice(["A", "B", "C", "D"], n)
        offset = rng.standard_normal(n) * 0.5
        effects = {"A": 0.0, "B": 0.3, "C": -0.2, "D": 0.5}
        eta = np.array([effects[g] for g in groups]) + offset
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"g": groups})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={"g": Categorical()},
        )
        model.fit(X, y, offset=offset)

        rels = model.relativities(with_se=True)
        # relativities includes base level (SE=0); filter to non-base
        rel_df = rels["g"]
        non_base = rel_df[rel_df["se_log_relativity"] > 0]
        model_se = non_base["se_log_relativity"].values

        m = model.metrics(X, y, offset=offset)
        fse = m.feature_se("g")
        metrics_se = fse["se_log_relativity"]

        np.testing.assert_allclose(
            metrics_se,
            np.sqrt(m._coefficient_dispersion) * model_se,
            rtol=2e-10,
            atol=1e-12,
        )


class TestWeightedSmoothInference:
    def test_estimated_scale_wood_p_value_matches_frequency_row_replication(self):
        rng = np.random.default_rng(2196)
        n = 110
        x = rng.uniform(-2.0, 2.0, size=n)
        y = 0.2 + 0.4 * np.sin(1.5 * x) + rng.normal(scale=1.2, size=n)
        weights = rng.integers(1, 5, size=n).astype(float)
        X = pd.DataFrame({"x": x})
        weighted_model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={
                "x": Spline(
                    n_knots=7,
                    knot_strategy="uniform",
                    penalty="ssp",
                )
            },
            weight_semantics="frequency",
        ).fit(X, y, sample_weight=weights)

        repeated_rows = np.repeat(np.arange(n), weights.astype(int))
        repeated_X = X.iloc[repeated_rows].reset_index(drop=True)
        repeated_y = y[repeated_rows]
        repeated_model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={
                "x": Spline(
                    n_knots=7,
                    knot_strategy="uniform",
                    penalty="ssp",
                )
            },
            weight_semantics="frequency",
        ).fit(repeated_X, repeated_y)

        weighted_row = next(row for row in weighted_model.summary()._coef_rows if row.is_spline)
        repeated_row = next(row for row in repeated_model.summary()._coef_rows if row.is_spline)

        assert weighted_row.wald_chi2 == pytest.approx(repeated_row.wald_chi2, rel=2e-10)
        assert weighted_row.ref_df == pytest.approx(repeated_row.ref_df, rel=2e-10)
        assert weighted_row.wald_p == pytest.approx(repeated_row.wald_p, rel=2e-10)


# ── Coverage gap tests ──────────────────────────────────────────


class TestNBProfileSummary:
    """NB2 profile result appears in ASCII and HTML summary."""

    def test_nb_profile_summary(self):
        from superglm.distributions import NegativeBinomial

        rng = np.random.default_rng(42)
        n = 1000
        true_theta = 5.0
        x = rng.standard_normal(n)
        mu = np.exp(0.5 + 0.3 * x)
        p_nb = true_theta / (mu + true_theta)
        y = rng.negative_binomial(true_theta, p_nb).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family=NegativeBinomial(theta=1.0),
            selection_penalty=0.001,
            features={"x": Numeric()},
        )
        model.estimate_theta(X, y)
        m = model.metrics(X, y)
        text = str(m.summary())
        assert "Theta" in text
        assert "[" in text  # CI brackets
        html = m.summary()._repr_html_()
        assert "Theta" in html


class TestTweedieProfileSummary:
    """Tweedie p profile result appears in ASCII and HTML summary."""

    @staticmethod
    def _profile_result(*, ci_cache=None):
        def unexpected_ci(*args, **kwargs):
            raise AssertionError("summary reporting must not evaluate a Tweedie profile CI")

        return SimpleNamespace(
            p_hat=1.55,
            phi_hat=0.8,
            nll=11.0,
            _ci_cache={} if ci_cache is None else dict(ci_cache),
            ci=unexpected_ci,
            interval=unexpected_ci,
        )

    def test_tweedie_profile_summary(self):
        rng = np.random.default_rng(42)
        n = 500
        x = rng.uniform(0, 5, n)
        mu = np.exp(1.0 + 0.2 * x)
        y = generate_tweedie_cpg(n, mu, phi=1.0, p=1.5, rng=rng)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family=Tweedie(p=1.5),
            selection_penalty=0.0,
            features={"x": Numeric()},
        )
        model.estimate_p(X, y, p_bounds=(1.1, 1.9))
        m = model.metrics(X, y)
        text = str(m.summary())
        assert "Tweedie p" in text
        html = m.summary()._repr_html_()
        assert "Tweedie p" in html
        assert "Profile NLL" in str(model.summary())

    def test_model_summary_reports_uncached_ci_without_computing_it(self, fitted_poisson):
        model, _, _, _ = fitted_poisson
        model._tweedie_profile_result = self._profile_result()
        model._summary_cache = None

        summary = model.summary()

        assert summary._info["tweedie_p_ci"] is None
        assert summary._info["tweedie_p_ci_status"] == "not computed"
        assert "tweedie_p_method" not in summary._info
        assert "CI not computed" in str(summary)
        assert "CI not computed" in summary._repr_html_()

    def test_metrics_summary_reports_uncached_ci_without_computing_it(self, fitted_poisson):
        model, X, y, weights = fitted_poisson
        model._tweedie_profile_result = self._profile_result()

        summary = model.metrics(X, y, sample_weight=weights).summary()

        assert summary._info["tweedie_p_ci"] is None
        assert summary._info["tweedie_p_ci_status"] == "not computed"
        assert "tweedie_p_method" not in summary._info

    @pytest.mark.parametrize(
        ("interval", "status", "rendered"),
        [
            (Interval(1.4, 1.7, False, False), "available", "1.550 [1.400, 1.700]"),
            (Interval(1.55, 1.7, True, False), "censored", "1.550 [1.550, 1.700] censored"),
        ],
    )
    def test_summaries_report_a_cached_interval_and_its_status(
        self, fitted_poisson, interval, status, rendered
    ):
        model, X, y, weights = fitted_poisson
        model._tweedie_profile_result = self._profile_result(ci_cache={0.05: interval})
        model._summary_cache = None

        for summary in (model.summary(), model.metrics(X, y, sample_weight=weights).summary()):
            assert summary._info["tweedie_p_ci"] == (interval.lower, interval.upper)
            assert summary._info["tweedie_p_ci_status"] == status
            assert rendered in str(summary)
            assert rendered in summary._repr_html_()

    def test_model_summary_refreshes_when_an_interval_is_computed_or_cleared(self, fitted_poisson):
        model, _, _, _ = fitted_poisson
        profile = self._profile_result()
        model._tweedie_profile_result = profile
        model._summary_cache = None

        uncached = model.summary()
        profile._ci_cache[0.05] = Interval(1.4, 1.7, False, False)
        cached = model.summary()

        assert cached is not uncached
        assert cached._info["tweedie_p_ci"] == (1.4, 1.7)
        assert model.summary() is cached

        profile._ci_cache.clear()
        cleared = model.summary()
        assert cleared is not cached
        assert cleared._info["tweedie_p_ci"] is None

        model._tweedie_profile_result = self._profile_result()
        assert model.summary() is not cleared

    @pytest.mark.parametrize(
        ("attribute", "new_value", "info_key"),
        [
            ("p_hat", 1.62, "tweedie_p"),
            ("phi_hat", 0.91, "tweedie_phi"),
            ("nll", 9.75, "tweedie_profile_nll"),
        ],
    )
    def test_model_summary_refreshes_when_rendered_profile_state_changes(
        self,
        fitted_poisson,
        attribute,
        new_value,
        info_key,
    ):
        model, _, _, _ = fitted_poisson
        profile = self._profile_result(ci_cache={0.05: Interval(1.4, 1.7, False, False)})
        model._tweedie_profile_result = profile
        model._summary_cache = None

        before = model.summary()
        setattr(profile, attribute, new_value)
        after = model.summary()

        assert after is not before
        assert after._info[info_key] == new_value
        assert after._info["tweedie_p_ci"] == (1.4, 1.7)


class TestInactiveSummaryRendering:
    """Inactive spline and coefficient rendering in summary."""

    def test_inactive_spline_summary_rendering(self):
        rng = np.random.default_rng(42)
        n = 300
        x = rng.uniform(0, 10, n)
        y = rng.poisson(1.0, n).astype(float)  # pure noise
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            selection_penalty=1e6,
            features={"x": Spline(n_knots=8)},
        )
        model.fit(X, y)
        m = model.metrics(X, y)
        text = str(m.summary())
        assert "inactive" in text
        html = m.summary()._repr_html_()
        assert "inactive" in html
        fse = m.feature_se("x")
        assert np.all(fse["se_log_relativity"] == 0)

    def test_inactive_coef_summary_rendering(self):
        rng = np.random.default_rng(42)
        n = 300
        x1 = rng.uniform(0, 5, n)
        x2 = rng.uniform(0, 5, n)  # noise feature
        y = rng.poisson(np.exp(0.5 + 0.3 * x1)).astype(float)
        X = pd.DataFrame({"x1": x1, "x2": x2})
        model = SuperGLM(
            family="poisson",
            selection_penalty=10.0,
            features={"x1": Numeric(), "x2": Numeric()},
        )
        model.fit(X, y)
        m = model.metrics(X, y)
        text = str(m.summary())
        html = m.summary()._repr_html_()
        # At least one feature should show "---" (inactive coef)
        assert "---" in text or "inactive" in text
        assert "---" in html or "inactive" in html


class TestPolynomialCategoricalSummary:
    """PolynomialCategorical interaction Wald test in summary."""

    def test_polynomial_categorical_summary(self):
        from superglm.features.polynomial import Polynomial

        rng = np.random.default_rng(42)
        n = 500
        x = rng.uniform(0, 5, n)
        cat = rng.choice(["A", "B", "C"], n)
        eta = 0.5 + 0.1 * x + 0.3 * (cat == "B")
        y = rng.poisson(np.exp(eta)).astype(float)
        X = pd.DataFrame({"x": x, "cat": cat})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Polynomial(degree=2), "cat": Categorical()},
            interactions=[("x", "cat")],
        )
        model.fit(X, y)
        m = model.metrics(X, y)
        text = str(m.summary())
        assert "x:cat" in text
        html = m.summary()._repr_html_()
        assert "x:cat" in html


class TestPolynomialSummary:
    """Plain polynomial terms should be rendered as degree components."""

    def test_polynomial_summary_split_by_degree(self):
        from superglm.features.polynomial import Polynomial

        rng = np.random.default_rng(123)
        n = 400
        age = rng.uniform(18, 90, n)
        sample_weight = rng.uniform(0.3, 1.0, n)
        age_s = (age - 50.0) / 20.0
        mu = np.exp(-1.8 + 0.35 * age_s - 0.25 * age_s**2 + 0.08 * age_s**3)
        y = rng.poisson(mu * sample_weight).astype(float)
        X = pd.DataFrame({"age": age})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.001,
            features={"age": Polynomial(degree=3)},
        )
        model.fit(X, y, sample_weight=sample_weight)

        text = str(model.summary())
        html = model.summary()._repr_html_()

        assert "age P(3)" in text
        assert "age[P1]" in text
        assert "age[P2]" in text
        assert "age[P3]" in text

        assert "age P(3)" in html
        assert "age[P1]" in html
        assert "age[P2]" in html
        assert "age[P3]" in html


class TestSummaryHelpers:
    """Edge cases in summary helper functions."""

    def test_summary_helpers_edge_cases(self):
        from superglm.inference.summary import _compute_coef_stats, _sig_stars

        z, p, lo, hi = _compute_coef_stats(1.0, 0.0)
        assert all(np.isnan(v) for v in (z, p, lo, hi))
        assert _sig_stars(None) == ""
        assert _sig_stars(np.nan) == ""


class TestNumericUnstandardizedSE:
    """feature_se with standardize=False Numeric."""

    def test_numeric_unstandardized_se(self):
        rng = np.random.default_rng(42)
        n = 500
        x = rng.uniform(0, 5, n)
        y = rng.poisson(np.exp(0.5 + 0.2 * x)).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Numeric()},
        )
        model.fit(X, y)
        m = model.metrics(X, y)
        fse = m.feature_se("x")
        assert "se_coef" in fse
        assert fse["se_coef"] > 0


# ── model.summary() / model.diagnostics() API ──────────────────


class TestModelSummaryAPI:
    """model.summary() returns ModelSummary; model.diagnostics() returns dict."""

    @pytest.fixture
    def fitted(self):
        rng = np.random.default_rng(42)
        n = 500
        x = rng.uniform(0, 10, n)
        mu = np.exp(0.5 + 0.1 * x)
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={"x": Spline(kind="ps", n_knots=8, penalty="ssp")},
        )
        model.fit(X, y)
        return model, X, y

    def test_summary_returns_model_summary(self, fitted):
        from superglm.inference.summary import ModelSummary

        model, _, _ = fitted
        s = model.summary()
        assert isinstance(s, ModelSummary)

    def test_summary_str(self, fitted):
        model, _, _ = fitted
        text = str(model.summary())
        assert "SuperGLM Results" in text
        assert "Poisson" in text
        assert "Intercept" in text

    def test_summary_repr_html(self, fitted):
        model, _, _ = fitted
        html = model.summary()._repr_html_()
        assert "<table" in html
        assert "SuperGLM Results" in html

    def test_print_summary(self, fitted, capsys):
        model, _, _ = fitted
        print(model.summary())
        out = capsys.readouterr().out
        assert "SuperGLM Results" in out

    def test_diagnostics_returns_dict(self, fitted):
        model, _, _ = fitted
        d = model.diagnostics()
        assert isinstance(d, dict)
        assert "_model" in d
        assert "x" in d

    def test_diagnostics_shape(self, fitted):
        model, _, _ = fitted
        d = model.diagnostics()
        assert "active" in d["x"]
        assert "group_norm" in d["x"]
        assert "n_params" in d["x"]

    def test_diagnostics_spline_metadata(self, fitted):
        model, _, _ = fitted
        d = model.diagnostics()
        assert "edf" in d["x"]
        assert "smoothing_lambda" in d["x"]
        assert "spline_kind" in d["x"]
        assert d["x"]["spline_kind"] == "PSpline"

    def test_summary_spline_edf_in_text(self, fitted):
        model, _, _ = fitted
        text = str(model.summary())
        assert "edf=" in text

    def test_summary_matches_metrics_summary(self, fitted):
        """model.summary() and model.metrics(X,y).summary() agree."""
        model, X, y = fitted
        s1 = model.summary()
        s2 = model.metrics(X, y).summary()
        # Both should have the same coefficient rows
        assert len(s1._coef_rows) == len(s2._coef_rows)
        for r1, r2 in zip(s1._coef_rows, s2._coef_rows):
            assert r1.name == r2.name
            if r1.coef is not None:
                assert abs(r1.coef - r2.coef) < 1e-10

    def test_metrics_summary_says_how_the_model_was_fitted(self, fitted):
        """``metrics().summary()`` would disagree with ``summary()`` on the fitting method, selection penalty, convergence or iteration count of a REML fit."""
        _, X, y = fitted
        smooth = SuperGLM(
            features={"x": Spline(kind="ps", n_knots=8)}, selection_penalty=0.0
        ).fit_reml(X, y)
        first, second = smooth.summary()._info, smooth.metrics(X, y).summary()._info
        for key in ("method", "penalty", "lambda1", "converged", "n_iter"):
            assert first[key] == second[key], key
        assert first["method"] == "REML" and first["penalty"] == "None"

    def test_summary_before_fit_raises(self):
        model = SuperGLM(family="poisson", features={"x": Numeric()})
        with pytest.raises(RuntimeError, match="No fit stats"):
            model.summary()

    def test_summary_immune_to_caller_mutation(self, fitted):
        """Mutating caller's y/sample_weight after fit must not change summary."""
        model, X, y = fitted
        ll_before = model.summary()["information_criteria"]["log_likelihood"]

        # Mutate the original arrays the caller passed to fit()
        y[:] = 999.0

        ll_after = model.summary()["information_criteria"]["log_likelihood"]
        assert ll_before == ll_after

    def test_no_train_y_or_train_mu_after_fit(self, fitted):
        """After refactor, model should not have _train_y or _train_mu."""
        model, _, _ = fitted
        assert not hasattr(model, "_train_y")
        assert not hasattr(model, "_train_mu")

    def test_summary_after_fit_reml(self):
        """model.summary() works after fit_reml()."""
        from superglm.inference.summary import ModelSummary

        rng = np.random.default_rng(42)
        n = 300
        x = rng.uniform(0, 10, n)
        mu = np.exp(0.5 + 0.1 * x)
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0,
            features={"x": Spline(n_knots=8, penalty="ssp")},
        )
        model.fit_reml(X, y)
        s = model.summary()
        assert isinstance(s, ModelSummary)
        assert "SuperGLM Results" in str(s)

    def test_summary_has_fit_stats(self, fitted):
        """model._fit_stats is populated after fit()."""
        from superglm.types import FitStats

        model, _, _ = fitted
        assert model._fit_stats is not None
        assert isinstance(model._fit_stats, FitStats)
        assert model._fit_stats.n_obs > 0
        assert np.isfinite(model._fit_stats.log_likelihood)
        assert np.isfinite(model._fit_stats.null_deviance)
        assert 0 <= model._fit_stats.explained_deviance <= 1

    def test_summary_standard_errors_key(self, fitted):
        """model.summary() includes standard_errors for backward compat."""
        model, _, _ = fitted
        s = model.summary()
        assert "standard_errors" in s
        assert "coefficient_se" in s["standard_errors"]
        assert "coefficient_se_raw" in s["standard_errors"]


class TestSummaryInferenceCache:
    """Tests for the shared fit-inference cache used by summary()."""

    def test_second_summary_does_not_recompute_gram(self, fitted_poisson):
        """Second summary() call should reuse cached inference info."""
        model, X, y, _ = fitted_poisson
        # First call populates caches
        s1 = model.summary()

        # Monkeypatch the gram path to raise if called again
        import unittest.mock

        with unittest.mock.patch(
            "superglm.model.state_ops.fit_inference_info",
            side_effect=AssertionError("inference recomputed"),
        ):
            s2 = model.summary()

        # Both summaries should have identical coef rows
        for r1, r2 in zip(s1._coef_rows, s2._coef_rows):
            assert r1.name == r2.name
            if r1.se is not None:
                assert r1.se == pytest.approx(r2.se)

    def test_group_edf_matches_inference_cache(self, fitted_poisson):
        """_group_edf should return the same values as _fit_inference_info."""
        model, _, _, _ = fitted_poisson
        gedf = model._group_edf
        inf = model._fit_inference_info
        assert gedf == inf["group_edf_map"]

    def test_cache_invalidated_after_refit(self, fitted_poisson):
        """Refitting should clear cached inference info."""
        model, X, y, _ = fitted_poisson
        _ = model._fit_inference_info  # populate cache
        assert "_fit_inference_info" in model.__dict__

        # Refit with different penalty
        model.fit(X, y, sample_weight=np.ones(len(y)))
        assert "_fit_inference_info" not in model.__dict__

    def test_summary_rank_deficient_active_system(self):
        """summary() must not crash when active columns are aliased."""
        rng = np.random.default_rng(77)
        n = 300
        x1 = rng.standard_normal(n)
        X = pd.DataFrame({"x1": x1, "x2": x1})  # exact duplicate
        y = rng.poisson(np.exp(0.5 + 0.3 * x1)).astype(float)

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x1": Numeric(), "x2": Numeric()},
        )
        model.fit(X, y)
        # Must not raise LinAlgError
        s = model.summary()
        assert len(s._coef_rows) > 0

        # EDF should sum to ~1 (one effective parameter, aliased)
        coef_edfs = [r.edf for r in s._coef_rows if r.edf is not None and r.name != "Intercept"]
        total_edf = sum(coef_edfs)
        assert total_edf < 1.5, f"Aliased columns should share ~1 EDF, got {total_edf}"

    def test_summary_rank_deficient_smooth_term(self):
        """The pseudo-R fallback forms the summary, and twin smooths carry no Wood test.

        Regression test for the path: singular XtWX → eigendecomposition pseudo-R
        (state_ops.py), which builds each smooth's test design. Two identical splines on
        the same data force XtWX to be rank-deficient in the active system, and moving
        the curve between them leaves the fit, so neither fitted function is determined:
        its Wood test is withheld, ``estimable=False`` (#740; b7e5b3d98 showed one).
        """
        rng = np.random.default_rng(99)
        n = 400
        x = rng.uniform(0, 10, n)
        X = pd.DataFrame({"x": x, "x_dup": x})
        y = rng.poisson(np.exp(0.5 + 0.3 * np.sin(x))).astype(float)

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Spline(n_knots=8), "x_dup": Spline(n_knots=8)},
        )
        model.fit(X, y)

        # Must not raise LinAlgError
        s = model.summary()
        smooth_rows = [r for r in s._coef_rows if r.is_spline and r.active]
        assert len(smooth_rows) >= 1

        assert {r.name for r in smooth_rows} == {"x", "x_dup"}
        for r in smooth_rows:
            assert r.wald_chi2 is None and r.wald_p is None and r.ref_df is None, r.name
            assert r.estimable is False, r.name

    def test_summary_near_aliased_edf_matches_metrics(self):
        """Near-aliased EDF from model.summary() should match model.metrics()."""
        rng = np.random.default_rng(88)
        n = 500
        x1 = rng.standard_normal(n)
        x2 = x1 + 1e-6 * rng.standard_normal(n)
        X = pd.DataFrame({"x1": x1, "x2": x2})
        y = rng.poisson(np.exp(0.5 + 0.3 * x1)).astype(float)

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x1": Numeric(), "x2": Numeric()},
        )
        model.fit(X, y)

        s = model.summary()
        met = model.metrics(X, y)
        met_rows = met._build_coef_rows()

        for sr, mr in zip(s._coef_rows, met_rows):
            if sr.edf is not None and mr.edf is not None:
                np.testing.assert_allclose(
                    sr.edf,
                    mr.edf,
                    atol=0.05,
                    err_msg=f"EDF mismatch for {sr.name}",
                )

    @pytest.mark.pins_behaviour
    def test_summary_sparse_categorical_se_matches_metrics(self):
        """Rare weakly-identified factor levels must keep large summary SEs.

        Control: pins master's agreement on a weak level's SE above 1.  J keeps one
        claim, so it is weak but not separated, and its Wald row is reported.
        """
        rng = np.random.default_rng(0)
        levels = list("ABCDEFGHIJ")
        n = 8000
        x = rng.choice(
            levels,
            size=n,
            p=[0.22, 0.18, 0.14, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04, 0.01],
        )
        w = np.ones(n)
        rare_mask = x == "J"
        w[rare_mask] = 1e-4

        coef = {
            lev: c for lev, c in zip(levels, [0.0, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.2, 0.5, -2.5])
        }
        eta = 1.5 + np.array([coef[v] for v in x])
        mu = np.exp(eta)
        counts = rng.poisson(mu * w).astype(float)
        counts[rare_mask] = 0.0
        counts[np.flatnonzero(rare_mask)[0]] = 1.0
        y = counts / np.maximum(w, 1e-300)
        X = pd.DataFrame({"cat": pd.Categorical(x, categories=levels)})

        model = SuperGLM(
            family=Tweedie(p=1.5),
            selection_penalty=0.0,
            features={"cat": Categorical(base="first")},
        )
        model.fit(X, y, sample_weight=w)

        s_model = model.summary()
        s_metrics = model.metrics(X, y, sample_weight=w).summary()

        row_model = next(r for r in s_model._coef_rows if r.name == "cat[J]")
        row_metrics = next(r for r in s_metrics._coef_rows if r.name == "cat[J]")

        assert row_metrics.se > 1.0
        assert np.isfinite(row_model.se)
        assert row_model.se == pytest.approx(row_metrics.se, rel=1e-6, abs=1e-8)
        assert row_model.p == pytest.approx(row_metrics.p, rel=1e-6, abs=1e-8)

    def test_metrics_summary_uses_own_edf_not_fit_cache(self):
        """ModelMetrics.summary() must compute EDF from its own weights, not fit cache."""
        rng = np.random.default_rng(123)
        n = 400
        x = rng.uniform(0, 10, n)
        y = rng.poisson(np.exp(0.5 + 0.3 * np.sin(x))).astype(float)
        X = pd.DataFrame({"x": x})

        model = SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            features={"x": Spline(n_knots=8, penalty="ssp")},
        )
        w_fit = np.ones(n)
        model.fit_reml(X, y, sample_weight=w_fit)

        # Different weights — EDF should differ from fit-time values
        w_alt = rng.uniform(0.5, 2.0, n)
        met = model.metrics(X, y, sample_weight=w_alt)

        # Get the spline EDF from metrics' own influence diagonal
        edf_met, _ = met._influence_edf
        _, _, _, _, active_groups_met = met._active_info
        ag = active_groups_met[0]
        met_edf = float(np.sum(edf_met[ag.sl]))

        # Get the spline EDF from the summary coef row
        coef_rows = met._build_coef_rows()
        spline_row = next(r for r in coef_rows if r.is_spline)
        summary_edf = spline_row.edf

        # Summary EDF must match metrics' own EDF, not fit-time _group_edf
        np.testing.assert_allclose(
            summary_edf, met_edf, rtol=1e-10, err_msg="ModelMetrics.summary() used fit-time EDF"
        )


# ── Basis Detail ─────────────────────────────────────────────────


class TestBasisDetail:
    """Tests for the detail='basis' spline coefficient disclosure."""

    @pytest.fixture
    def spline_model(self):
        rng = np.random.default_rng(42)
        n = 500
        x = rng.uniform(0, 10, n)
        mu = np.exp(0.5 + 0.1 * x)
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={"x": Spline(n_knots=8, penalty="ssp")},
        )
        model.fit(X, y)
        return model, X, y

    @pytest.fixture
    def numeric_model(self):
        rng = np.random.default_rng(42)
        n = 300
        x = rng.standard_normal(n)
        mu = np.exp(0.5 + 0.3 * x)
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            selection_penalty=0.01,
            features={"x": Numeric()},
        )
        model.fit(X, y)
        return model, X, y

    def test_default_summary_no_coef_detail_in_ascii(self, spline_model):
        model, _, _ = spline_model
        s = model.summary()
        text = str(s)
        # ASCII compact: no inline coef rows
        assert "Coef 1" not in text
        # But basis_detail is computed (for HTML closed disclosures)
        assert len(s._basis_detail) > 0

    def test_basis_detail_ascii(self, spline_model):
        model, _, _ = spline_model
        text = str(model.summary(detail="full"))
        assert "Coef 1" in text
        assert "Coef 2" in text

    def test_basis_detail_row_count(self, spline_model):
        model, _, _ = spline_model
        s = model.summary(detail="full")
        # Find the spline group
        spline_groups = [g for g in model._groups if g.feature_name == "x"]
        for g in spline_groups:
            if g.name in s._basis_detail:
                assert len(s._basis_detail[g.name]) == g.size

    def test_basis_detail_coef_stats_finite(self, spline_model):
        model, _, _ = spline_model
        s = model.summary(detail="full")
        for rows in s._basis_detail.values():
            for br in rows:
                assert np.isfinite(br.coef)
                assert br.se > 0
                assert np.isfinite(br.z)
                assert np.isfinite(br.p)
                assert np.isfinite(br.ci_low)
                assert np.isfinite(br.ci_high)

    def test_html_disclosure_closed_compact(self, spline_model):
        model, _, _ = spline_model
        html = model.summary(detail="compact")._repr_html_()
        # Compact: closed disclosure present
        assert "<details>" in html
        assert "<details open" not in html

    def test_html_disclosure_open_for_full(self, spline_model):
        model, _, _ = spline_model
        html = model.summary(detail="full")._repr_html_()
        assert "<details open>" in html

    def test_non_spline_no_disclosure(self, numeric_model):
        model, _, _ = numeric_model
        html = model.summary(detail="compact")._repr_html_()
        assert "<details>" not in html

    def test_inactive_spline_no_basis_detail(self):
        rng = np.random.default_rng(42)
        n = 100
        x = rng.standard_normal(n)
        y = rng.poisson(1.0, n).astype(float)  # x has no effect
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            selection_penalty=1000.0,  # very high penalty to zero out the spline
            features={"x": Spline(n_knots=5, penalty="ssp")},
        )
        model.fit(X, y)
        s = model.summary(detail="full")
        # inactive splines should not have basis detail
        for g in model._groups:
            if g.feature_name == "x":
                assert g.name not in s._basis_detail

    def test_invalid_detail_raises(self, spline_model):
        model, _, _ = spline_model
        with pytest.raises(ValueError, match="detail="):
            model.summary(detail="bogus")

    def test_select_true_both_subgroups(self):
        rng = np.random.default_rng(42)
        n = 500
        x = rng.uniform(0, 10, n)
        mu = np.exp(0.5 + 0.1 * x)
        y = rng.poisson(mu).astype(float)
        X = pd.DataFrame({"x": x})
        model = SuperGLM(
            family="poisson",
            features={"x": Spline(n_knots=8, penalty="ssp", select=True)},
        )
        model.fit_reml(X, y)
        s = model.summary(detail="full")
        # Single group with multi-penalty components (null + wiggle)
        subgroup_names = [g.name for g in model._groups if g.feature_name == "x"]
        assert len(subgroup_names) == 1  # single "x" group
        for name in subgroup_names:
            # Active subgroups should have basis detail
            g = next(g for g in model._groups if g.name == name)
            if np.linalg.norm(model.result.beta[g.sl]) > 1e-12:
                assert name in s._basis_detail
                assert len(s._basis_detail[name]) == g.size

    def test_model_and_metrics_summary_agree(self, spline_model):
        model, X, y = spline_model
        s1 = model.summary(detail="full")
        s2 = model.metrics(X, y).summary(detail="full")
        assert set(s1._basis_detail.keys()) == set(s2._basis_detail.keys())
        for key in s1._basis_detail:
            rows1 = s1._basis_detail[key]
            rows2 = s2._basis_detail[key]
            assert len(rows1) == len(rows2)
            for r1, r2 in zip(rows1, rows2):
                np.testing.assert_allclose(r1.coef, r2.coef, rtol=1e-10)
                np.testing.assert_allclose(r1.se, r2.se, rtol=1e-10)

    def test_basis_se_matches_main_summary_se(self, spline_model):
        """Basis SEs use the same known_scale-aware path as the main summary."""
        model, _, _ = spline_model
        s = model.summary(detail="full")
        # Get per-group SEs from the backward-compat dict
        se_dict = s["standard_errors"]["coefficient_se"]
        for g_name, basis_rows in s._basis_detail.items():
            main_se = se_dict[g_name]
            for br in basis_rows:
                np.testing.assert_allclose(
                    br.se,
                    main_se[br.basis_index],
                    rtol=1e-10,
                    err_msg=f"Basis SE mismatch for {g_name}[{br.basis_index}]",
                )


# ── Equal copies of the training rows ─────────────────────────────

UNIT_ROUNDOFF = np.finfo(np.float64).eps / 2


def _gamma(k: int) -> float:
    return k * UNIT_ROUNDOFF / (1.0 - k * UNIT_ROUNDOFF)


def _inverse_perturbation(H, spread: float, n: int) -> tuple[float, float]:
    """Relative backward error ``beta`` of an assembled and inverted ``H``, and ``kappa_2(H)``.

    ``n``-term weighted sums (weights within two roundings of each other) perturb
    ``H`` by at most ``3 gamma_{n+4} spread`` in norm, with ``spread = sum_k w_k
    ||x_k - a||^2`` about the anchor ``a`` of the centring (Higham 2002, Lemma 3.1;
    Cauchy-Schwarz bounds the profiled products), and a backward-stable inverse adds
    ``p gamma_{3p+1} ||H||`` (Thm 10.4 with ``trace H <= p ||H||``).
    """
    eigenvalues = np.linalg.eigvalsh(H)
    p = H.shape[0]
    beta = 3.0 * _gamma(n + 4) * spread / eigenvalues[-1] + p * _gamma(3 * p + 1)
    return beta, eigenvalues[-1] / eigenvalues[0]


def _hat_and_edf(design, W, penalty):
    """Influence diagonal ``w_i a_i' H_aug^-1 a_i`` (``a_i = [1, x_i]``, one-engine design
    §3.10) and edf ``tr((G + S)^-1 G)`` (``G`` the intercept-profiled Gram) by dense
    solves, with bounds on their gap to any other backward-stable evaluation of the same
    ``X``, ``W`` and ``S``.

    ``a' H_aug^-1 a = 1 / sum w + x~' (G + S)^-1 x~`` with ``x~`` centred on the
    weighted mean.  To first order an inverse moves by ``kappa beta`` relatively
    (Higham 2002, §14.1), so ``x~' (G + S)^-1 x~`` moves by ``kappa^2 beta`` of itself
    plus the row products' ``p gamma_{2p} kappa`` and the product with ``w_i``; a
    centre off by ``e`` moves it by at most ``2 sqrt(e' M e x~' M x~) + e' M e`` with
    ``e' M e <= ||e||^2 / lambda_min``, and ``||e||`` is at most ``gamma_{n+3}`` of the
    rows' weighted absolute spread plus one rounding of the centre and of each
    difference (Higham 2002, Lemma 3.1); ``w_i / sum w`` carries ``gamma_{n+1}``.
    The trace moves by ``2 p kappa^2 beta + p gamma_p kappa``.  Two evaluations
    double each bound.
    """
    n, p = design.shape
    total = np.sum(W)
    center = design.T @ W / total
    centred = design - center
    gram = centred.T @ (W[:, None] * centred)
    H = gram + penalty
    forms = np.sum(centred * np.linalg.solve(H, centred.T).T, axis=1)
    hat = W / total + W * forms
    spread = np.sum(W * np.sum((design - design[0]) ** 2, axis=1))
    beta, kappa = _inverse_perturbation(H, spread, n)
    reach = np.abs(design - design[0]).T @ W / total
    error = _gamma(n + 3) * reach + UNIT_ROUNDOFF * np.abs(center)
    shift = np.sum((error + UNIT_ROUNDOFF * np.abs(centred)) ** 2, axis=1)
    shift = shift / np.linalg.eigvalsh(H)[0]
    hat_gap = 2.0 * (
        (kappa**2 * beta + p * _gamma(2 * p) * kappa + _gamma(2)) * W * forms
        + W * (2.0 * np.sqrt(shift * forms) + shift)
        + _gamma(n + 1) * W / total
    )
    edf = np.trace(np.linalg.solve(H, gram))
    edf_gap = 2.0 * p * (2.0 * kappa**2 * beta + _gamma(p) * kappa)
    return hat, edf, hat_gap, edf_gap


def test_equal_copy_of_dense_discrete_rows_uses_one_exact_geometry():
    """A dense fit keeps no covariance for rows it did not fit, and an equal copy of
    the training rows is such a frame: leverage and edf come together from the exact
    public design, the Fisher weights of its exact means and the fitted penalty,
    never with the binned fit's working weights or edf.  The live frame keeps the fit
    geometry: the binned design, its working weights and its retained edf."""
    from superglm.inference.covariance import _active_penalty_matrix
    from superglm.model.fit_state import fitted_lambda2

    rng = np.random.default_rng(20260928)
    x = rng.uniform(-3.0, 3.0, 600)
    X = pd.DataFrame({"x": x})
    y = rng.poisson(np.exp(0.2 + 0.5 * np.sin(x))).astype(float)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        direct_solve="gram",
        discrete=True,
        n_bins=8,
        features={"x": Spline(n_knots=8)},
    ).fit_reml(X, y)
    penalty = _active_penalty_matrix(
        model._dm.group_matrices,
        model._groups,
        model._groups,
        fitted_lambda2(model),
        reml_penalties=model._reml_penalties,
    )
    tiny = np.finfo(np.float64).tiny

    # Poisson log link with unit weights: the Fisher weight is the mean.
    exact = np.asarray(model._specs["x"].transform(x), dtype=np.float64)
    exact_hat, exact_edf, exact_hat_gap, exact_edf_gap = _hat_and_edf(
        exact, model.predict(X), penalty
    )
    copy = model.metrics(X.copy(), y.copy())
    np.testing.assert_array_less(np.abs(copy.leverage - exact_hat), exact_hat_gap + tiny)
    assert abs(np.sum(copy._influence_edf[0]) - exact_edf) <= exact_edf_gap

    live = model.metrics(X, y)
    fit_hat, fit_edf, fit_hat_gap, fit_edf_gap = _hat_and_edf(
        model._dm.toarray(), live._active_info[1], penalty
    )
    np.testing.assert_array_less(np.abs(live.leverage - fit_hat), fit_hat_gap + tiny)
    assert abs(np.sum(live._influence_edf[0]) - fit_edf) <= fit_edf_gap
    np.testing.assert_array_equal(live._influence_edf[0], model._fit_inference_info["edf"])

    # The binned and exact geometries differ far beyond either evaluation's gap.
    assert np.any(np.abs(exact_hat - fit_hat) > exact_hat_gap + fit_hat_gap)
    assert abs(exact_edf - fit_edf) > exact_edf_gap + fit_edf_gap


def _face_restricted_leverage(evaluation, model, face):
    """``w_i a_i' Z_a (Z_a' H_a Z_a)^-1 Z_a' a_i`` formed explicitly on the evaluation rows.

    ``a_i = [1, x_i]``, ``H_a = A' W A + diag(0, S)`` on the rows passed and ``Z_a =
    diag(1, Z)``; ``Z = I`` without a face.  The design and working weights are the
    evaluation's (Poisson log link: ``W = mu``); the inverse is the test's own.
    """
    from superglm.inference.covariance import _active_penalty_matrix
    from superglm.model.fit_state import fitted_lambda2

    X_a, W, _, _, active_groups = evaluation._active_info
    design = np.column_stack([np.ones(X_a.shape[0]), X_a.toarray()])
    np.testing.assert_allclose(W, evaluation._mu, rtol=1e-14)
    S = np.asarray(
        _active_penalty_matrix(
            model._dm.group_matrices,
            model._groups,
            active_groups,
            fitted_lambda2(model),
            reml_penalties=getattr(model, "_reml_penalties", None),
        )
    )
    width = design.shape[1]
    hessian = design.T @ (W[:, None] * design)
    hessian[1:, 1:] += S
    face_a = np.eye(width)
    if face is not None:
        face_a = np.zeros((width, face.shape[1] + 1))
        face_a[0, 0] = 1.0
        face_a[1:, 1:] = face
    covariance = face_a @ np.linalg.solve(face_a.T @ hessian @ face_a, face_a.T)
    return W * np.einsum("ij,jk,ik->i", design, covariance, design)


def test_equal_copy_of_shape_constrained_rows_reads_the_fit_geometry():
    """A QP fit whose shape rows bind keeps its active face's leverage and degrees of
    freedom, so an equal copy of the training rows (recognised by content) reads them
    with the fit design and working weights, as the live frame does.  Zero prior weights
    centre the fit's columns on the positive-weight rows while the public design centres
    them on all rows, so the public design would not pair with the fit's record.  Other
    rows re-form the inverse on themselves, restricted to the fit's active face."""
    from scipy.linalg import null_space

    from superglm import Constraint
    from superglm.features.spline import PSpline

    rng = np.random.default_rng(20260928)
    x = np.sort(rng.uniform(size=500))
    X = pd.DataFrame({"x": x})
    # falls, then rises: an increasing fit must hold its left end flat
    y = rng.poisson(np.exp(0.2 + 1.3 * np.abs(x - 0.4))).astype(float)
    weights = rng.uniform(0.5, 1.5, len(x))
    weights[:30] = 0.0
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=1.7,
        features={"x": PSpline(n_knots=7, constraint=Constraint.fit.increasing)},
    ).fit(X, y, sample_weight=weights)
    rank_info = model.result.rank_info
    assert rank_info.face is not None

    live = model.metrics(X, y, sample_weight=weights)
    copy = model.metrics(X.copy(), y.copy(), sample_weight=weights.copy())
    # Both read equal retained state; only the order of an at most n-term
    # reduction can separate them.
    rtol = len(y) * np.finfo(np.float64).eps
    for actual, expected in (
        (copy.leverage, live.leverage),
        (copy.cooks_distance, live.cooks_distance),
        (copy._influence_edf[0], live._influence_edf[0]),
    ):
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=rtol * np.max(expected))

    # New rows: leverage re-formed on them and restricted to the face the binding
    # rows leave free, against the face formed here from the binding rows alone.
    face = null_space(rank_info.face_rows)
    new = pd.DataFrame({"x": np.linspace(0.05, 0.95, 31)})
    evaluation = model.metrics(new, model.predict(new))
    expected = _face_restricted_leverage(evaluation, model, face)
    unrestricted = _face_restricted_leverage(evaluation, model, None)
    # the face moves the leverage far beyond the comparison's tolerance
    assert np.max(np.abs(unrestricted - expected)) > 1e-3 * np.max(expected)
    np.testing.assert_allclose(evaluation.leverage, expected, rtol=1e-9, atol=1e-12)
    assert evaluation.leverage.sum() == pytest.approx(evaluation._influence_edf[0].sum() + 1.0)

    # Reversed, the training rows are no longer recognised, and the face re-formed
    # on them gives the fit's own leverage back.
    reverse = slice(None, None, -1)
    reversed_rows = model.metrics(
        X.iloc[reverse].reset_index(drop=True), y[reverse], sample_weight=weights[reverse]
    )
    assert not reversed_rows._fit_geometry_matches
    np.testing.assert_allclose(
        reversed_rows.leverage[reverse], live.leverage, rtol=1e-9, atol=1e-12
    )


def test_slack_shape_constraint_reforms_unrestricted_leverage_on_new_rows():
    """With no shape row binding there is no face: held-out leverage is the
    unconstrained inverse re-formed on the rows passed."""
    from superglm import Constraint
    from superglm.features.spline import PSpline

    rng = np.random.default_rng(20261102)
    x = np.sort(rng.uniform(size=500))
    # rises steeply: no increasing row binds
    y = rng.poisson(np.exp(0.2 + 3.0 * x)).astype(float)
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=1.7,
        features={"x": PSpline(n_knots=7, constraint=Constraint.fit.increasing)},
    ).fit(pd.DataFrame({"x": x}), y)
    assert model.result.rank_info.face is None

    new = pd.DataFrame({"x": np.linspace(0.05, 0.95, 31)})
    evaluation = model.metrics(new, model.predict(new))
    np.testing.assert_allclose(
        evaluation.leverage,
        _face_restricted_leverage(evaluation, model, None),
        rtol=1e-9,
        atol=1e-12,
    )


def _exact_face_leverage(rows, weights, penalties, face):
    """``w_i a_i' H^-1 a_i`` in exact rationals, ``a_i = [1, x_i' Z]``, ``H = sum w a a' + diag(0, Z'SZ)``.

    ``S = sum_k lam_k S_k`` over the ``(lam_k, S_k)`` in ``penalties``.  The
    test's own oracle: every float64 input is read as the rational it is, and
    the penalty's sum, the projection, the Hessian and its solve are exact.
    """
    from fractions import Fraction

    def exact(matrix):
        return [[Fraction(float(value)) for value in row] for row in np.atleast_2d(matrix)]

    Z = exact(face)
    S = [[Fraction(0)] * len(Z) for _ in Z]
    for scale, matrix in penalties:
        for i, row in enumerate(exact(matrix)):
            for j, value in enumerate(row):
                S[i][j] += Fraction(float(scale)) * value
    width = len(Z[0])
    projected = [
        [Fraction(1)] + [sum(x[j] * Z[j][k] for j in range(len(x))) for k in range(width)]
        for x in exact(rows)
    ]
    w = [Fraction(float(value)) for value in weights]
    size = width + 1
    hessian = [
        [sum(wi * a[r] * a[c] for wi, a in zip(w, projected)) for c in range(size)]
        for r in range(size)
    ]
    for r in range(width):
        for c in range(width):
            hessian[r + 1][c + 1] += sum(
                Z[i][r] * S[i][j] * Z[j][c] for i in range(len(Z)) for j in range(len(Z))
            )
    # Gauss-Jordan on [H | I]
    system = [row + [Fraction(int(r == c)) for c in range(size)] for r, row in enumerate(hessian)]
    for col in range(size):
        pivot = next(r for r in range(col, size) if system[r][col] != 0)
        system[col], system[pivot] = system[pivot], system[col]
        lead = system[col][col]
        system[col] = [value / lead for value in system[col]]
        for r in range(size):
            if r != col and system[r][col] != 0:
                factor = system[r][col]
                system[r] = [a - factor * b for a, b in zip(system[r], system[col])]
    inverse = [row[size:] for row in system]
    return np.array(
        [
            float(wi * sum(a[r] * inverse[r][c] * a[c] for r in range(size) for c in range(size)))
            for wi, a in zip(w, projected)
        ]
    )


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("heavy", [1e12, 1e20])
def test_face_leverage_and_edf_on_weights_far_apart_match_an_exact_reference(heavy):
    """A face covariance re-formed on rows whose weights are far apart is decomposed,
    and reads its leverage and EDF, on the rows projected on the face.  Mutation
    checks: in full coordinates the rounding of ``Z (Z'MZ)^+ Z'`` off the face meets
    curvature ``1e20`` times the face's, and the spline EDF came out in the
    thousands; ``Z'(D + S)Z`` formed from the full Gram still factors at a ratio of
    ``1e12``, and moves leverage by ``1e-5``.

    Pins that leverage on other rows or weights is computed on those rows.
    """
    from scipy.linalg import null_space

    from superglm import Constraint
    from superglm.features.spline import PSpline
    from superglm.inference.covariance import _active_penalty_matrix
    from superglm.model.fit_state import fitted_lambda2

    x = np.linspace(0.0, 1.0, 200)
    y = 1.0 + 8.0 * (x - 0.5) ** 2
    X = pd.DataFrame({"x": x})
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"x": PSpline(n_knots=6, constraint=Constraint.fit.increasing)},
    ).fit(X, y)
    rank_info = model.result.rank_info
    assert rank_info.face is not None

    weights = np.where(x < 0.1, heavy, 1.0)
    evaluation = model.metrics(X.copy(), y, sample_weight=weights)
    assert not evaluation._fit_geometry_matches
    X_a, W, _, _, active_groups = evaluation._active_info
    np.testing.assert_array_equal(W, weights)
    penalty = _active_penalty_matrix(
        model._dm.group_matrices,
        model._groups,
        active_groups,
        fitted_lambda2(model),
        reml_penalties=getattr(model, "_reml_penalties", None),
    )
    # the face from the binding rows alone, not the fit's own basis
    expected = _exact_face_leverage(
        X_a.toarray(), W, [(1.0, penalty)], null_space(rank_info.face_rows)
    )
    # three free slopes and the intercept
    assert 3.0 < expected.sum() < 4.0
    # Projected, a heavy row carries w (u |x| |Z|)^2 ||(Z'MZ)^+||, at most about
    # 1e-12; the bound is a sensible multiple of it, far below either failure.
    np.testing.assert_allclose(evaluation.leverage, expected, rtol=1e-8, atol=1e-10)
    assert evaluation._influence_edf[0].sum() == pytest.approx(expected.sum() - 1.0, rel=1e-8)


def test_face_leverage_at_tiny_weights_on_a_penalty_free_face_is_ols():
    """A convex fit whose second differences all bind sits on the affine face,
    where the penalty is exactly zero, so leverage re-formed there is
    intercept-plus-slope OLS whatever the weights' scale.  Mutation check: the
    face penalty formed directly, ``Z'SZ``, cancels to rounding of either sign
    (``-6e-19`` or ``-4e-17`` by BLAS build) that outweighs the data's
    curvature at weights ``1e-20``: leverage summed to 3.67, or the
    decomposition refused a materially negative diagonal."""
    from superglm import Constraint
    from superglm.features.spline import BSplineSmooth

    x = np.linspace(0.0, 1.0, 100)
    X = pd.DataFrame({"x": x})
    y = 2.0 + x - x * x + np.random.default_rng(0).normal(0.0, 0.1, 100)
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"x": BSplineSmooth(n_knots=4, constraint=Constraint.fit.convex)},
    ).fit(X, y)
    # one free direction on the spline: the line
    assert model.result.rank_info.face.shape[1] == 1

    evaluation = model.metrics(X.copy(), y, sample_weight=np.full(100, 1e-20))
    assert not evaluation._fit_geometry_matches
    q, _ = np.linalg.qr(np.column_stack((np.ones_like(x), x)))
    expected = np.sum(q * q, axis=1)
    # The factor form leaves the null-space penalty at the rounding of ``PZ``
    # squared, of order u^2 ||S|| (about 4e-27 here), against the data's
    # curvature w sum (x - mean x)^2, about 8e-20: a leverage error near 1e-9.
    np.testing.assert_allclose(evaluation.leverage, expected, rtol=0.0, atol=1e-7)
    assert evaluation.leverage.sum() == pytest.approx(2.0, abs=1e-6)


@pytest.mark.parametrize("declared_null", [False, True], ids=["mixed", "null-explicit"])
@pytest.mark.pins_behaviour
def test_face_leverage_keeps_a_penalty_term_dominated_beyond_one_over_eps(declared_null):
    """The face penalty is formed from each term's own root, scaled by its lambda,
    so a term ``eps`` times weaker than another survives where it is all the
    curvature the face has.  Here the binding convex rows leave the line free,
    which ``1e12 S_d2`` leaves unpenalized and ``1e-3 S_d1`` does not.
    Mutation checks: the root of the summed ``S`` (``penalty_factor(S)``) cuts
    the first-derivative term, and leverage summed to 2.0; the direct ``Z'SZ``
    adds the strong term's rounding, ``1e12 u ||S_d2||``, a quarter of the weak
    term's curvature, and moved leverage by up to ``5e-3`` of itself.
    The mixed basis forces that loss. The null-explicit basis keeps the same
    leverage and EDF, even when its summed penalty can resolve the line."""
    from scipy.linalg import null_space

    from superglm import Constraint, LambdaPolicy
    from superglm.features.spline import BSplineSmooth
    from superglm.inference.covariance import (
        _active_penalty_components,
        _active_penalty_matrix,
    )
    from superglm.model.fit_state import fitted_lambda2
    from superglm.solvers.centered_system import penalty_factor

    class MixedBasis(BSplineSmooth):
        """A custom basis retains its original penalty coordinates."""

    x = np.linspace(0.0, 1.0, 100)
    X = pd.DataFrame({"x": x})
    y = 2.0 + x - x * x + np.random.default_rng(0).normal(0.0, 0.1, 100)
    lambdas = {"d1": LambdaPolicy.fixed(1e-3), "d2": LambdaPolicy.fixed(1e12)}
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={
            "x": (BSplineSmooth if declared_null else MixedBasis)(
                n_knots=4, m=(1, 2), constraint=Constraint.fit.convex, lambda_policy=lambdas
            )
        },
    ).fit_reml(X, y)
    rank_info = model.result.rank_info
    assert rank_info.face is not None

    evaluation = model.metrics(X.copy(), y, sample_weight=np.full(100, 1e-4))
    assert not evaluation._fit_geometry_matches
    X_a, W, _, _, active_groups = evaluation._active_info
    terms = (model._dm.group_matrices, model._groups, active_groups, fitted_lambda2(model))
    reml_penalties = model._reml_penalties
    (_, weak, S_weak), (_, strong, S_strong) = sorted(
        _active_penalty_components(*terms, reml_penalties=reml_penalties),
        key=lambda term: term[1],
    )
    face = null_space(rank_info.face_rows)
    u = np.finfo(np.float64).eps / 2
    # The single free direction reproduces a line on the observed x values.
    # Its second derivative vanishes, so the reference below uses only d1.
    assert face.shape[1] == 1
    data = X_a.toarray()
    curve = (data @ face).ravel()
    assert curve[-1] != curve[0]
    np.testing.assert_allclose((curve - curve[0]) / (curve[-1] - curve[0]), x, atol=1e-9, rtol=0)
    weak_curvature = weak * (face.T @ S_weak @ face).item()
    if not declared_null:
        # The event: the root of the summed penalty has cut the weak term.
        summed_root = penalty_factor(_active_penalty_matrix(*terms, reml_penalties=reml_penalties))
        assert np.sum((summed_root @ face) ** 2) < 1e-9 * weak_curvature
        assert strong * u * np.linalg.norm(S_strong, 2) > 0.1 * weak_curvature

    expected = _exact_face_leverage(data, W, [(weak, S_weak)], face)
    # the intercept and a line shrunk by the first-derivative penalty
    assert 1.6 < expected.sum() < 1.9
    # The strong term's root leaks ``strong (u ||R_d2||)^2`` onto the face,
    # about 1e-12 of the weak curvature, through a two-column Hessian.
    np.testing.assert_allclose(evaluation.leverage, expected, rtol=1e-9, atol=1e-12)
    assert evaluation._influence_edf[0].sum() == pytest.approx(expected.sum() - 1.0, rel=1e-9)


def _exact_augmented_inverse(rows, weights, roots):
    """``H^-1`` in exact rationals, ``H = sum w a a' + diag(0, sum_k lam_k R_k' R_k)``, ``a = [1, x]``.

    ``roots`` are ``(lam_k, columns_k, R_k)``: each penalty term by its own root, so the
    oracle never forms the float sum of the terms.
    """
    from fractions import Fraction

    def exact(values):
        return [[Fraction(float(value)) for value in row] for row in np.atleast_2d(values)]

    a = [[Fraction(1)] + row for row in exact(rows)]
    w = [Fraction(float(value)) for value in weights]
    size = len(a[0])
    hessian = [
        [sum(wi * x[r] * x[c] for wi, x in zip(w, a)) for c in range(size)] for r in range(size)
    ]
    for scale, columns, root in roots:
        R, lam, offset = exact(root), Fraction(float(scale)), columns.start + 1
        for i in range(len(R[0])):
            for j in range(len(R[0])):
                hessian[offset + i][offset + j] += lam * sum(row[i] * row[j] for row in R)
    system = [row + [Fraction(int(r == c)) for c in range(size)] for r, row in enumerate(hessian)]
    for col in range(size):
        pivot = next(r for r in range(col, size) if system[r][col] != 0)
        system[col], system[pivot] = system[pivot], system[col]
        system[col] = [value / system[col][col] for value in system[col]]
        for r in range(size):
            if r != col and system[r][col] != 0:
                factor = system[r][col]
                system[r] = [left - factor * right for left, right in zip(system[r], system[col])]
    return np.array([[float(value) for value in row[size:]] for row in system])


def test_face_fit_covariance_keeps_a_penalty_term_dominated_beyond_one_over_eps():
    """Re-formed on other weights, the covariance of a fit whose rows bind holds no row and
    keeps each penalty term at its own scale: ``1e-3 S_d1`` is ``eps`` below ``1e12 S_d2``,
    and on the line, which ``S_d2`` leaves free, it is all the penalty there is.
    Against ``d4d43fed5``, which factored the summed ``S``, the variances were 1.52 times
    the exact ones (standard errors 23% high).
    """
    from superglm import Constraint, LambdaPolicy
    from superglm.features.spline import BSplineSmooth
    from superglm.inference.covariance import _active_penalty_components
    from superglm.model.fit_state import fitted_lambda2
    from superglm.solvers.centered_system import penalty_factor

    x = np.linspace(0.0, 1.0, 100)
    X = pd.DataFrame({"x": x})
    y = 2.0 + x - x * x + np.random.default_rng(0).normal(0.0, 0.1, 100)
    lambdas = {"d1": LambdaPolicy.fixed(1e-3), "d2": LambdaPolicy.fixed(1e12)}
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={
            "x": BSplineSmooth(
                n_knots=4, m=(1, 2), constraint=Constraint.fit.convex, lambda_policy=lambdas
            )
        },
    ).fit_reml(X, y)
    assert model.result.rank_info.face is not None

    evaluation = model.metrics(X.copy(), y, sample_weight=np.full(100, 1e-4))
    assert not evaluation._fit_geometry_matches
    X_a, W, _, augmented, active_groups = evaluation._active_info
    terms = (model._dm.group_matrices, model._groups, active_groups, fitted_lambda2(model))
    roots = [
        (lam, columns, penalty_factor(S_k))
        for columns, lam, S_k in _active_penalty_components(
            *terms, reml_penalties=model._reml_penalties
        )
    ]
    rows = X_a.toarray()
    expected = _exact_augmented_inverse(rows, W, roots)
    # The curve's variance on the training rows, the number bands read. The Hessian spans
    # weights of 1e-4 and a penalty of 1e12, and float64 meets the exact inverse to about 1e-9.
    design = np.column_stack((np.ones(len(rows)), rows))
    np.testing.assert_allclose(
        np.einsum("ij,jk,ik->i", design, np.asarray(augmented), design),
        np.einsum("ij,jk,ik->i", design, expected, design),
        rtol=1e-7,
    )
    np.testing.assert_allclose(np.diag(augmented), np.diag(expected), rtol=1e-7)


@pytest.mark.parametrize("fraction", [None, 0.0, 0.5])
def test_leverage_under_a_ridge_penalty_matches_the_closed_form(fraction):
    """Leverage under ``Ridge`` and ``GroupElasticNet`` matches the centred closed form.

    Checked on the training rows, a subset and scaled sample weights against
    ``1/n + w diag(X_c (w X_c'X_c + k I)^-1 X_c')``, where ``k`` is the ridge curvature on
    each one-column group (``fraction`` is the elastic net's group-L2 share).
    """
    from superglm.penalties.group_elastic_net import GroupElasticNet
    from superglm.penalties.ridge import Ridge

    rng = np.random.default_rng(0)
    values = rng.normal(size=(60, 8))
    X = pd.DataFrame(values, columns=list("abcdefgh"))
    y = values @ np.ones(8) + rng.normal(size=60)
    if fraction is None:
        penalty, curvature = Ridge(lambda1=20.0), 20.0
    else:
        penalty = GroupElasticNet(lambda1=20.0, alpha=fraction)
        curvature = 20.0 * (1.0 - fraction)
    terms = {name: Numeric() for name in X}
    model = SuperGLM(family="gaussian", features=terms, penalty=penalty).fit(X, y)
    assert np.all(model.result.beta != 0.0)
    for rows, weight in ((slice(None), 1.0), (slice(0, 40), 1.0), (slice(None), 2.0)):
        block = values[rows] - values[rows].mean(axis=0)
        inverse = np.linalg.inv(weight * block.T @ block + curvature * np.eye(8))
        expected = 1.0 / len(block) + weight * np.sum((block @ inverse) * block, axis=1)
        found = model.metrics(X.iloc[rows], y[rows], sample_weight=np.full(len(block), weight))
        np.testing.assert_allclose(found.leverage, expected, rtol=1e-9)
