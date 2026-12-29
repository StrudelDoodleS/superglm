"""Tests for the sklearn-compatible SuperGLMRegressor wrapper."""

import pickle
import warnings

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

import superglm.sklearn as sklearn_module
from superglm.sklearn import SuperGLMClassifier, SuperGLMRegressor


def _to_polars(frame: pd.DataFrame) -> pl.DataFrame:
    return pl.DataFrame({name: frame[name].to_numpy() for name in frame.columns})


@pytest.fixture
def sample_data():
    rng = np.random.default_rng(42)
    n = 500
    age = rng.uniform(18, 85, n)
    region = rng.choice(["A", "B", "C"], n, p=[0.3, 0.3, 0.4])
    density = rng.normal(5, 2, n)
    sample_weight = rng.uniform(0.3, 1.0, n)
    mu = np.exp(-2.0 + 0.01 * (age - 50) ** 2 / 100 + (region == "A") * 0.3)
    y = rng.poisson(mu * sample_weight).astype(float)
    X = pd.DataFrame({"age": age, "region": region, "density": density})
    return X, y, sample_weight


class TestFitPredict:
    def test_basic(self, sample_data):
        X, y, sample_weight = sample_data
        model = SuperGLMRegressor(spline_features=["age"], n_knots=10, selection_penalty=0.01)
        model.fit(X, y, sample_weight=sample_weight)
        preds = model.predict(X)
        assert preds.shape == (len(X),)
        assert np.all(preds > 0)

    @pytest.mark.parametrize("estimator_type", [SuperGLMRegressor, SuperGLMClassifier])
    def test_spline_features_warn_of_no_option_the_caller_did_not_type(
        self, sample_data, estimator_type
    ):
        """Passing ``spline_features=`` to scikit-learn wrappers emits no ``splines=`` warning."""
        X, y, _ = sample_data
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            model = estimator_type(spline_features=["age"]).fit(X, np.minimum(y, 1.0))
        assert model._model._splines == ["age"]

    def test_sklearn_attributes(self, sample_data):
        X, y, sample_weight = sample_data
        model = SuperGLMRegressor(spline_features=["age"], n_knots=10, selection_penalty=0.01)
        model.fit(X, y, sample_weight=sample_weight)
        assert hasattr(model, "coef_")
        assert hasattr(model, "intercept_")
        assert model.n_features_in_ == 3
        assert list(model.feature_names_in_) == ["age", "region", "density"]


class TestPolarsNamedFrame:
    def test_lazy_polars_requires_explicit_collection(self):
        X = pl.DataFrame({"x": [1.0, 2.0, 3.0]}).lazy()

        with pytest.raises(ValueError, match=r"eager.*collect\(\)"):
            SuperGLMRegressor().fit(X, np.array([1.0, 2.0, 3.0]))

    def test_other_narwhals_dataframe_backends_are_not_coerced_to_ndarray(self):
        X = nw.from_native(pd.DataFrame({"x": [1.0, 2.0, 3.0]}))

        with pytest.raises(ValueError, match="pandas or eager Polars DataFrame"):
            SuperGLMRegressor().fit(X, np.array([1.0, 2.0, 3.0]))

    @pytest.mark.parametrize(
        "offset",
        ["off1", ["off1", "off2"]],
        ids=["one_offset", "multiple_offsets"],
    )
    def test_polars_shorthand_fit_predict_matches_pandas(self, sample_data, offset):
        X, y, sample_weight = sample_data
        X = X.assign(
            off1=0.3 * np.log(sample_weight),
            off2=0.7 * np.log(sample_weight),
        )
        X_polars = _to_polars(X)
        kwargs = {
            "spline_features": ["age"],
            "categorical_features": ["region"],
            "offset": offset,
            "n_knots": 8,
            "selection_penalty": 0.0,
        }
        pandas_model = SuperGLMRegressor(**kwargs).fit(X, y, sample_weight=sample_weight)
        polars_model = SuperGLMRegressor(**kwargs).fit(
            X_polars,
            y,
            sample_weight=sample_weight,
        )

        assert isinstance(polars_model._model._fit_X_ref, pl.DataFrame)
        expected_features = 4 if offset == "off1" else 3
        assert polars_model.n_features_in_ == pandas_model.n_features_in_ == expected_features
        np.testing.assert_array_equal(
            polars_model.feature_names_in_,
            pandas_model.feature_names_in_,
        )
        np.testing.assert_allclose(polars_model.coef_, pandas_model.coef_, rtol=1e-9, atol=1e-12)
        assert polars_model.intercept_ == pytest.approx(
            pandas_model.intercept_, rel=1e-9, abs=1e-12
        )
        np.testing.assert_allclose(
            polars_model.predict(X_polars),
            pandas_model.predict(X),
            rtol=1e-9,
            atol=1e-12,
        )

    def test_polars_auto_detection_and_integer_shorthands_match_pandas(self, sample_data):
        X, y, _ = sample_data
        X_polars = _to_polars(X)
        auto_pandas = SuperGLMRegressor(
            spline_features=["age"],
            n_knots=7,
            selection_penalty=0.0,
        ).fit(X, y)
        auto_polars = SuperGLMRegressor(
            spline_features=["age"],
            n_knots=7,
            selection_penalty=0.0,
        ).fit(X_polars, y)
        integer_pandas = SuperGLMRegressor(
            spline_features=[0],
            categorical_features=[1],
            numeric_features=[2],
            n_knots=7,
            selection_penalty=0.0,
        ).fit(X, y)
        integer_polars = SuperGLMRegressor(
            spline_features=[0],
            categorical_features=[1],
            numeric_features=[2],
            n_knots=7,
            selection_penalty=0.0,
        ).fit(X_polars, y)

        assert auto_polars._feature_types == auto_pandas._feature_types
        assert integer_polars._feature_types == integer_pandas._feature_types
        np.testing.assert_allclose(auto_polars.predict(X_polars), auto_pandas.predict(X))
        np.testing.assert_allclose(integer_polars.predict(X_polars), integer_pandas.predict(X))

    def test_polars_explicit_features_and_offset_only_model_match_pandas(self, sample_data):
        from superglm import Categorical, Numeric, Spline

        X, y, _ = sample_data
        X_polars = _to_polars(X)
        features = {
            "age": Spline(kind="bs", k=7),
            "region": Categorical(base="first"),
            "density": Numeric(),
        }
        pandas_model = SuperGLMRegressor(features=features, selection_penalty=0.0).fit(X, y)
        polars_model = SuperGLMRegressor(features=features, selection_penalty=0.0).fit(X_polars, y)
        np.testing.assert_allclose(polars_model.predict(X_polars), pandas_model.predict(X))

        offset_X = pd.DataFrame(
            {
                "off1": np.linspace(-0.2, 0.2, len(y)),
                "off2": np.linspace(0.1, -0.1, len(y)),
            }
        )
        offset_polars = _to_polars(offset_X)
        pandas_offset_model = SuperGLMRegressor(
            family="poisson",
            offset=["off1", "off2"],
        ).fit(offset_X, y)
        polars_offset_model = SuperGLMRegressor(
            family="poisson",
            offset=["off1", "off2"],
        ).fit(offset_polars, y)

        assert polars_offset_model.n_features_in_ == 0
        assert polars_offset_model.feature_names_in_.size == 0
        np.testing.assert_allclose(
            polars_offset_model.predict(offset_polars),
            pandas_offset_model.predict(offset_X),
            rtol=1e-9,
            atol=1e-12,
        )


class TestAutoDetect:
    def test_categorical_from_dtype(self, sample_data):
        X, y, _ = sample_data
        model = SuperGLMRegressor(selection_penalty=0.01)
        model.fit(X, y)
        assert "Categorical" in model._feature_types["region"]

    def test_numeric_default(self, sample_data):
        X, y, _ = sample_data
        model = SuperGLMRegressor(selection_penalty=0.01)
        model.fit(X, y)
        assert "Numeric" in model._feature_types["density"]
        assert "Numeric" in model._feature_types["age"]

    def test_spline_override(self, sample_data):
        X, y, _ = sample_data
        model = SuperGLMRegressor(spline_features=["age"], n_knots=10, selection_penalty=0.01)
        model.fit(X, y)
        assert "Spline" in model._feature_types["age"]


class TestNKnots:
    def test_int_broadcast(self, sample_data):
        X, y, _ = sample_data
        model = SuperGLMRegressor(
            spline_features=["age", "density"], n_knots=12, selection_penalty=0.01
        )
        model.fit(X, y)
        assert "n_knots=12" in model._feature_types["age"]
        assert "n_knots=12" in model._feature_types["density"]

    def test_list_per_feature(self, sample_data):
        X, y, _ = sample_data
        model = SuperGLMRegressor(
            spline_features=["age", "density"],
            n_knots=[10, 20],
            selection_penalty=0.01,
        )
        model.fit(X, y)
        assert "n_knots=10" in model._feature_types["age"]
        assert "n_knots=20" in model._feature_types["density"]

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="n_knots has length"):
            model = SuperGLMRegressor(spline_features=["a", "b"], n_knots=[10])
            model.fit(
                pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}),
                np.array([1, 2, 3]),
            )


class TestOffset:
    def test_single_col(self, sample_data):
        X, y, sample_weight = sample_data
        X = X.copy()
        X["log_exp"] = np.log(sample_weight)
        model = SuperGLMRegressor(
            spline_features=["age"],
            n_knots=10,
            offset="log_exp",
            selection_penalty=0.01,
        )
        model.fit(X, y)
        assert "log_exp" not in model._feature_types
        assert model.n_features_in_ == 3
        preds = model.predict(X)
        assert preds.shape == (len(X),)

    def test_multi_col(self, sample_data):
        X, y, sample_weight = sample_data
        X = X.copy()
        X["off1"] = np.log(sample_weight) * 0.5
        X["off2"] = np.log(sample_weight) * 0.5
        model = SuperGLMRegressor(
            spline_features=["age"],
            n_knots=10,
            offset=["off1", "off2"],
            selection_penalty=0.01,
        )
        model.fit(X, y)
        assert "off1" not in model._feature_types
        assert "off2" not in model._feature_types
        assert model.n_features_in_ == 3

    def test_missing_offset_raises(self, sample_data):
        X, y, _ = sample_data
        model = SuperGLMRegressor(offset="nonexistent")
        with pytest.raises(ValueError, match="not found"):
            model.fit(X, y)


class TestSklearnContract:
    def test_get_set_params(self):
        model = SuperGLMRegressor(family="gamma", n_knots=20)
        params = model.get_params()
        assert params["family"] == "gamma"
        assert params["n_knots"] == 20
        model.set_params(family="poisson")
        assert model.family == "poisson"

    def test_check_is_fitted_before_fit(self):
        model = SuperGLMRegressor()
        with pytest.raises(NotFittedError, match="not fitted yet"):
            check_is_fitted(model)

    def test_sample_weight(self, sample_data):
        X, y, sample_weight = sample_data
        model = SuperGLMRegressor(selection_penalty=0.01)
        model.fit(X, y, sample_weight=sample_weight)
        # The weights the caller passed are the weights the fit used.
        np.testing.assert_array_equal(model._model._fit_weights, sample_weight)

    def test_no_sample_weight(self, sample_data):
        X, y, _ = sample_data
        model = SuperGLMRegressor(selection_penalty=0.01)
        model.fit(X, y)
        np.testing.assert_array_equal(model._model._fit_weights, np.ones(len(y)))


# ── ndarray input ─────────────────────────────────────────────────


class TestNdarrayInput:
    @pytest.fixture
    def array_data(self):
        rng = np.random.default_rng(42)
        n = 200
        X = rng.standard_normal((n, 3))
        y = rng.poisson(np.exp(0.5 * X[:, 0])).astype(float)
        return X, y

    def test_ndarray_with_feature_names(self, array_data):
        X, y = array_data
        m = SuperGLMRegressor(
            selection_penalty=0.01,
            feature_names=["a", "b", "c"],
            spline_features=["a"],
        )
        m.fit(X, y)
        preds = m.predict(X)
        assert preds.shape == (len(X),)
        assert list(m.feature_names_in_) == ["a", "b", "c"]

    def test_ndarray_synthetic_names(self, array_data):
        X, y = array_data
        m = SuperGLMRegressor(selection_penalty=0.01)
        m.fit(X, y)
        assert list(m.feature_names_in_) == ["x0", "x1", "x2"]

    def test_ndarray_normalization_bypasses_named_frame_probe(self, array_data, monkeypatch):
        X, y = array_data
        monkeypatch.setattr(
            sklearn_module,
            "is_supported_eager_frame",
            lambda _value: pytest.fail("ndarray normalization must bypass dataframe probing"),
        )
        monkeypatch.setattr(
            sklearn_module,
            "_is_polars_lazy_frame",
            lambda _value: pytest.fail("ndarray normalization must bypass Polars probing"),
        )
        monkeypatch.setattr(
            sklearn_module,
            "_is_recognized_dataframe",
            lambda _value: pytest.fail("ndarray normalization must bypass Narwhals probing"),
        )

        native, columns, synthetic = sklearn_module._normalize_X(
            X,
            feature_names=None,
            resolved_columns=None,
            fitting=True,
        )

        assert isinstance(native, pd.DataFrame)
        assert columns == ["x0", "x1", "x2"]
        assert synthetic is True

        model = SuperGLMRegressor(selection_penalty=0.0).fit(X, y)
        assert model.predict(X).shape == (len(X),)

    def test_ndarray_integer_spline_features(self, array_data):
        X, y = array_data
        m = SuperGLMRegressor(selection_penalty=0.01, spline_features=[0])
        m.fit(X, y)
        assert "Spline" in m._feature_types["x0"]
        preds = m.predict(X)
        assert preds.shape == (len(X),)

    def test_ndarray_string_ref_without_feature_names_raises(self, array_data):
        X, y = array_data
        m = SuperGLMRegressor(spline_features=["age"])
        with pytest.raises(ValueError, match="string ref.*ndarray"):
            m.fit(X, y)

    def test_ndarray_explicit_categorical_numeric(self):
        rng = np.random.default_rng(42)
        n = 200
        # col 0: numeric, col 1: category-like ints, col 2: numeric
        X = np.column_stack(
            [
                rng.standard_normal(n),
                rng.choice([1, 2, 3], n),
                rng.standard_normal(n),
            ]
        )
        y = rng.poisson(np.exp(0.3 * X[:, 0])).astype(float)
        m = SuperGLMRegressor(
            feature_names=["x", "cat", "z"],
            categorical_features=["cat"],
            numeric_features=["x"],
            # z is unspecified → defaults to numeric
        )
        m.fit(X, y)
        assert "Categorical" in m._feature_types["cat"]
        assert "Numeric" in m._feature_types["x"]
        assert "Numeric" in m._feature_types["z"]

    def test_named_ndarray_unspecified_stays_numeric(self):
        """Regression: named ndarray with categorical_features must not
        auto-detect unspecified columns from DataFrame dtype.

        When _normalize_X converts an ndarray to a DataFrame, the resulting
        dtypes are artefacts of the conversion (e.g. all-float → float64,
        mixed-type → object).  Only real DataFrames should use dtype
        inference for unspecified columns.
        """
        rng = np.random.default_rng(42)
        n = 200
        # All float — col 1 is integer-coded categorical
        X = np.column_stack(
            [
                rng.standard_normal(n),
                rng.choice([1.0, 2.0, 3.0], n),
                rng.standard_normal(n),
            ]
        )
        y = rng.poisson(1.0, n).astype(float)
        m = SuperGLMRegressor(
            feature_names=["x", "cat", "z"],
            categorical_features=["cat"],
            selection_penalty=0.01,
        )
        m.fit(X, y)
        assert "Categorical" in m._feature_types["cat"]
        # z is unspecified — must default to Numeric (ndarray contract)
        assert "Numeric" in m._feature_types["x"]
        assert "Numeric" in m._feature_types["z"]

    def test_ndarray_offset_by_index(self):
        rng = np.random.default_rng(42)
        n = 200
        X = np.column_stack(
            [
                rng.standard_normal(n),
                rng.standard_normal(n),
                rng.uniform(0.5, 1.5, n),  # offset col
            ]
        )
        y = rng.poisson(np.exp(0.3 * X[:, 0])).astype(float)
        m = SuperGLMRegressor(selection_penalty=0.01, offset=2)
        m.fit(X, y)
        assert m.n_features_in_ == 2  # offset excluded

    def test_ndarray_predict_shape_matches(self, array_data):
        X, y = array_data
        m = SuperGLMRegressor(selection_penalty=0.01)
        m.fit(X, y)
        preds = m.predict(X)
        assert preds.shape == y.shape

    def test_feature_names_length_mismatch_raises(self, array_data):
        X, y = array_data
        m = SuperGLMRegressor(feature_names=["a", "b"])
        with pytest.raises(ValueError, match="feature_names has 2.*3 columns"):
            m.fit(X, y)


# ── Penalty default behaviour ─────────────────────────────────────


class TestPenaltyDefault:
    def test_default_penalty_is_none(self):
        m = SuperGLMRegressor()
        assert m.penalty is None

    def test_no_penalty_fits(self, sample_data):
        """penalty=None with no selection_penalty → unpenalised fit."""
        X, y, w = sample_data
        m = SuperGLMRegressor()
        m.fit(X, y, sample_weight=w)
        assert m.coef_ is not None
        assert m.selection_penalty is None
        assert m._model.selection_penalty is None
        assert m._model.selection_penalty_ == 0.0

    def test_positive_selection_penalty_upgrades_to_group_lasso(self, sample_data):
        """Positive selection_penalty with penalty=None → group_lasso."""
        X, y, w = sample_data
        m = SuperGLMRegressor(selection_penalty=0.05)
        m.fit(X, y, sample_weight=w)
        assert type(m._model.penalty).__name__ == "GroupLasso"
        assert m._model.penalty.lambda1 == 0.05

    def test_explicit_auto_selection_penalty_upgrades_and_resolves(self, sample_data):
        X, y, w = sample_data
        m = SuperGLMRegressor(selection_penalty="auto")

        m.fit(X, y, sample_weight=w)

        assert type(m._model.penalty).__name__ == "GroupLasso"
        assert m._model.selection_penalty == "auto"
        assert m._model.selection_penalty_ > 0.0

    def test_invalid_selection_penalty_uses_core_validation(self, sample_data):
        X, y, w = sample_data
        m = SuperGLMRegressor(selection_penalty="automatic")

        with pytest.raises(
            ValueError,
            match="selection_penalty must be None, 'auto', or a finite non-negative number",
        ):
            m.fit(X, y, sample_weight=w)

    def test_explicit_penalty_respected(self, sample_data):
        X, y, w = sample_data
        m = SuperGLMRegressor(penalty="ridge", selection_penalty=0.05)
        m.fit(X, y, sample_weight=w)
        assert type(m._model.penalty).__name__ == "Ridge"


# ── Family validation ────────────────────────────────────────────


class TestRegressorFamilyGuard:
    def test_binomial_raises(self, sample_data):
        X, y, _ = sample_data
        m = SuperGLMRegressor(family="binomial")
        with pytest.raises(ValueError, match="use SuperGLMClassifier"):
            m.fit(X, y)

    def test_unknown_family_raises(self, sample_data):
        X, y, _ = sample_data
        m = SuperGLMRegressor(family="laplace")
        with pytest.raises(ValueError, match="Unknown family 'laplace'"):
            m.fit(X, y)

    def test_gaussian_fits(self, sample_data):
        X, y, _ = sample_data
        m = SuperGLMRegressor(family="gaussian")
        m.fit(X, y)
        assert type(m._model._distribution).__name__ == "Gaussian"
        assert type(m._model._link).__name__ == "IdentityLink"

    def test_clone_binomial_is_constructable(self):
        """clone() should work — error is deferred to fit()."""
        from sklearn.base import clone

        m = SuperGLMRegressor(family="binomial")
        m2 = clone(m)
        assert m2.family == "binomial"


# ── sklearn clone / get_params ────────────────────────────────────


class TestSklearnClone:
    def test_clone(self, sample_data):
        from sklearn.base import clone

        m = SuperGLMRegressor(
            selection_penalty=0.05,
            spline_features=["age"],
            feature_names=None,
        )
        m2 = clone(m)
        params1 = m.get_params()
        params2 = m2.get_params()
        assert params1 == params2

    def test_get_params_includes_new_fields(self):
        m = SuperGLMRegressor(
            categorical_features=["a"],
            numeric_features=["b"],
            feature_names=["a", "b", "c"],
        )
        p = m.get_params()
        assert p["categorical_features"] == ["a"]
        assert p["numeric_features"] == ["b"]
        assert p["feature_names"] == ["a", "b", "c"]


# ── Bug regression tests ────────────────────────────────────────


class TestDataFrameDtypeAutoDetect:
    """Regression: specifying categorical_features on a DataFrame must
    not disable dtype auto-detection for unspecified string columns."""

    def test_partial_categorical_preserves_auto_detect(self):
        rng = np.random.default_rng(42)
        n = 200
        X = pd.DataFrame(
            {
                "x": rng.standard_normal(n),
                "cat1": rng.choice(["A", "B"], n),
                "cat2": rng.choice(["X", "Y", "Z"], n),
            }
        )
        y = rng.poisson(1.0, n).astype(float)
        # Only declare cat1 explicitly — cat2 should still be auto-detected
        m = SuperGLMRegressor(categorical_features=["cat1"], selection_penalty=0.01)
        m.fit(X, y)
        assert "Categorical" in m._feature_types["cat1"]
        assert "Categorical" in m._feature_types["cat2"]
        assert "Numeric" in m._feature_types["x"]

    def test_partial_numeric_preserves_auto_detect(self):
        rng = np.random.default_rng(42)
        n = 200
        X = pd.DataFrame(
            {
                "x": rng.standard_normal(n),
                "region": rng.choice(["A", "B"], n),
                "z": rng.standard_normal(n),
            }
        )
        y = rng.poisson(1.0, n).astype(float)
        # Only declare x explicitly — region should still auto-detect as categorical
        m = SuperGLMRegressor(numeric_features=["x"], selection_penalty=0.01)
        m.fit(X, y)
        assert "Categorical" in m._feature_types["region"]
        assert "Numeric" in m._feature_types["x"]
        assert "Numeric" in m._feature_types["z"]


class TestSparseMatrixInput:
    """Regression: sparse matrix input should be densified, not crash."""

    def test_sparse_csr_fit_predict(self):
        import scipy.sparse

        rng = np.random.default_rng(42)
        n = 200
        X_dense = rng.standard_normal((n, 3))
        X_sparse = scipy.sparse.csr_matrix(X_dense)
        y = rng.poisson(np.exp(0.3 * X_dense[:, 0])).astype(float)
        m = SuperGLMRegressor(selection_penalty=0.01)
        m.fit(X_sparse, y)
        preds = m.predict(X_sparse)
        assert preds.shape == (n,)

    def test_sparse_csc_fit_predict(self):
        import scipy.sparse

        rng = np.random.default_rng(42)
        n = 200
        X_dense = rng.standard_normal((n, 3))
        X_sparse = scipy.sparse.csc_matrix(X_dense)
        y = rng.poisson(np.exp(0.3 * X_dense[:, 0])).astype(float)
        m = SuperGLMRegressor(selection_penalty=0.01)
        m.fit(X_sparse, y)
        preds = m.predict(X_sparse)
        assert preds.shape == (n,)

    @pytest.mark.parametrize("input_kind", ["ndarray", "csr", "csc"])
    def test_ndarray_and_sparse_modes_keep_synthetic_pandas_boundary(self, input_kind):
        import scipy.sparse

        rng = np.random.default_rng(20260720)
        X = rng.normal(size=(80, 3))
        y = rng.poisson(np.exp(0.2 * X[:, 0])).astype(np.float64)
        values = {
            "ndarray": X,
            "csr": scipy.sparse.csr_matrix(X),
            "csc": scipy.sparse.csc_matrix(X),
        }[input_kind]
        model = SuperGLMRegressor(selection_penalty=0.0).fit(values, y)

        assert isinstance(model._model._fit_X_ref, pd.DataFrame)
        assert model._model._fit_X_ref.columns.tolist() == ["x0", "x1", "x2"]
        with pytest.raises(ValueError, match="string ref.*ndarray"):
            SuperGLMRegressor(spline_features=["age"]).fit(values, y)


# ── Native features= API ────────────────────────────────────────


class TestNativeFeatures:
    """Tests for features= parameter on sklearn wrappers."""

    @pytest.fixture
    def sample_data(self):
        rng = np.random.default_rng(42)
        n = 500
        age = rng.uniform(18, 85, n)
        region = rng.choice(["A", "B", "C"], n, p=[0.3, 0.3, 0.4])
        density = rng.normal(5, 2, n)
        sample_weight = rng.uniform(0.3, 1.0, n)
        mu = np.exp(-2.0 + 0.01 * (age - 50) ** 2 / 100 + (region == "A") * 0.3)
        y = rng.poisson(mu * sample_weight).astype(float)
        X = pd.DataFrame({"age": age, "region": region, "density": density})
        return X, y, sample_weight

    def test_heterogeneous_spline_configs(self, sample_data):
        """Explicit features= with heterogeneous spline configs."""
        from superglm import Categorical, Numeric, Spline

        X, y, sample_weight = sample_data
        m = SuperGLMRegressor(
            features={
                "age": Spline(kind="bs", k=12),
                "region": Categorical(base="first"),
                "density": Numeric(),
            },
            selection_penalty=0.0,
        )
        m.fit(X, y, sample_weight=sample_weight)
        preds = m.predict(X)
        assert preds.shape == (len(X),)
        assert np.all(preds > 0)
        assert m.n_features_in_ == 3

    def test_features_with_offset(self, sample_data):
        """features= works alongside offset=."""
        from superglm import Categorical, Numeric, Spline

        X, y, sample_weight = sample_data
        X = X.copy()
        X["log_exp"] = np.log(sample_weight)
        m = SuperGLMRegressor(
            features={
                "age": Spline(kind="bs", k=10),
                "region": Categorical(base="first"),
                "density": Numeric(),
            },
            offset="log_exp",
            selection_penalty=0.0,
        )
        m.fit(X, y)
        assert m.n_features_in_ == 3
        assert "log_exp" not in m._feature_types

    def test_mutual_exclusion_spline_features(self, sample_data):
        """features= + spline_features= raises."""
        from superglm import Numeric

        X, y, _ = sample_data
        m = SuperGLMRegressor(
            features={"age": Numeric()},
            spline_features=["age"],
        )
        with pytest.raises(ValueError, match="Pass either features"):
            m.fit(X, y)

    def test_mutual_exclusion_categorical_features(self, sample_data):
        """features= + categorical_features= raises."""
        from superglm import Numeric

        X, y, _ = sample_data
        m = SuperGLMRegressor(
            features={"age": Numeric()},
            categorical_features=["region"],
        )
        with pytest.raises(ValueError, match="Pass either features"):
            m.fit(X, y)

    def test_mutual_exclusion_numeric_features(self, sample_data):
        """features= + numeric_features= raises."""
        from superglm import Numeric

        X, y, _ = sample_data
        m = SuperGLMRegressor(
            features={"age": Numeric()},
            numeric_features=["density"],
        )
        with pytest.raises(ValueError, match="Pass either features"):
            m.fit(X, y)

    def test_mutual_exclusion_n_knots(self, sample_data):
        """features= + non-default n_knots raises."""
        from superglm import Numeric

        X, y, _ = sample_data
        m = SuperGLMRegressor(
            features={"age": Numeric()},
            n_knots=20,
        )
        with pytest.raises(ValueError, match="Pass either features"):
            m.fit(X, y)

    def test_mutual_exclusion_degree(self, sample_data):
        """features= + non-default degree raises."""
        from superglm import Numeric

        X, y, _ = sample_data
        m = SuperGLMRegressor(
            features={"age": Numeric()},
            degree=5,
        )
        with pytest.raises(ValueError, match="Pass either features"):
            m.fit(X, y)

    def test_default_n_knots_degree_allowed(self, sample_data):
        """features= with default n_knots/degree does NOT raise."""
        from superglm import Numeric

        X, y, _ = sample_data
        m = SuperGLMRegressor(
            features={"age": Numeric(), "density": Numeric()},
            n_knots=10,
            degree=3,
        )
        m.fit(X, y)
        # The declared terms are used as they stand, not rebuilt from n_knots/degree.
        assert m._feature_types == {"age": "Numeric()", "density": "Numeric()"}

    def test_pickle_roundtrip(self, sample_data):
        """Pickle round-trip preserves predictions."""
        from superglm import Categorical, Numeric, Spline

        X, y, sample_weight = sample_data
        m = SuperGLMRegressor(
            features={
                "age": Spline(kind="bs", k=10),
                "region": Categorical(base="first"),
                "density": Numeric(),
            },
            selection_penalty=0.0,
        )
        m.fit(X, y, sample_weight=sample_weight)
        pred_before = m.predict(X)

        data = pickle.dumps(m)
        m2 = pickle.loads(data)
        pred_after = m2.predict(X)
        np.testing.assert_array_equal(pred_before, pred_after)

    def test_get_params_includes_features(self):
        """get_params() returns features= for clone compatibility."""
        from superglm import Numeric

        specs = {"a": Numeric(), "b": Numeric()}
        m = SuperGLMRegressor(features=specs)
        p = m.get_params()
        assert p["features"] is specs

    def test_clone_with_features(self):
        """sklearn clone works with features=."""
        from sklearn.base import clone

        from superglm import Numeric, Spline

        specs = {"a": Spline(kind="bs", k=10), "b": Numeric()}
        m = SuperGLMRegressor(features=specs, selection_penalty=0.0)
        m2 = clone(m)
        p2 = m2.get_params()
        assert set(p2["features"].keys()) == {"a", "b"}
        assert p2["selection_penalty"] == 0.0

    def test_extra_columns_ignored(self, sample_data):
        """Extra columns in X not in features= are ignored, not recorded."""
        from superglm import Numeric, Spline

        X, y, _ = sample_data
        # X has age, region, density — only use age and density
        m = SuperGLMRegressor(
            features={
                "age": Spline(kind="bs", k=10),
                "density": Numeric(),
            },
            selection_penalty=0.0,
        )
        m.fit(X, y)
        assert m.n_features_in_ == 2
        assert list(m.feature_names_in_) == ["age", "density"]
        # predict with same X (has extra "region") should work
        preds = m.predict(X)
        assert preds.shape == (len(X),)
        # predict with only the needed columns should also work
        X_slim = X[["age", "density"]]
        preds2 = m.predict(X_slim)
        np.testing.assert_array_equal(preds, preds2)

    def test_ndarray_without_feature_names_raises(self):
        """features= with ndarray and no feature_names gives clear error."""
        from superglm import Numeric

        rng = np.random.default_rng(42)
        X = rng.standard_normal((100, 2))
        y = rng.poisson(1.0, 100).astype(float)
        m = SuperGLMRegressor(features={"age": Numeric(), "density": Numeric()})
        with pytest.raises(ValueError, match="ndarray.*feature_names"):
            m.fit(X, y)

    def test_ndarray_with_feature_names_works(self):
        """features= with ndarray + matching feature_names works."""
        from superglm import Numeric

        rng = np.random.default_rng(42)
        X = rng.standard_normal((200, 2))
        y = rng.poisson(np.exp(0.3 * X[:, 0])).astype(float)
        m = SuperGLMRegressor(
            features={"a": Numeric(), "b": Numeric()},
            feature_names=["a", "b"],
            selection_penalty=0.0,
        )
        m.fit(X, y)
        assert m.n_features_in_ == 2
        preds = m.predict(X)
        assert preds.shape == (200,)

    def test_ndarray_with_extra_columns_fit_predict(self):
        """features= with ndarray + feature_names that include extra ignored columns."""
        from superglm import Numeric

        rng = np.random.default_rng(42)
        X = rng.standard_normal((200, 3))
        y = rng.poisson(np.exp(0.3 * X[:, 0])).astype(float)
        m = SuperGLMRegressor(
            features={"a": Numeric(), "b": Numeric()},
            feature_names=["a", "b", "junk"],
            selection_penalty=0.0,
        )
        m.fit(X, y)
        assert m.n_features_in_ == 2
        assert list(m.feature_names_in_) == ["a", "b"]
        # predict on same 3-column ndarray must work
        preds = m.predict(X)
        assert preds.shape == (200,)

    def test_missing_features_key_raises(self, sample_data):
        """features= key not in X columns raises clear error."""
        from superglm import Numeric

        X, y, _ = sample_data
        m = SuperGLMRegressor(
            features={"age": Numeric(), "nonexistent": Numeric()},
        )
        with pytest.raises(ValueError, match="features= keys.*not found"):
            m.fit(X, y)


class TestNativeTerms:
    """terms= on the wrappers, the list form of features=."""

    def test_terms_fit_matches_features(self, sample_data):
        from superglm import Categorical, Spline, cat, s

        X, y, sample_weight = sample_data
        features = {"age": Spline(k=6), "region": Categorical()}
        by_dict = SuperGLMRegressor(features=features).fit(X, y, sample_weight=sample_weight)
        by_list = SuperGLMRegressor(terms=[s("age", k=6), cat("region")])
        by_list.fit(X, y, sample_weight=sample_weight)
        np.testing.assert_array_equal(by_list.coef_, by_dict.coef_)
        np.testing.assert_array_equal(by_list.predict(X), by_dict.predict(X))
        assert list(by_list.feature_names_in_) == ["age", "region"]

    @pytest.mark.parametrize("estimator_type", [SuperGLMRegressor, SuperGLMClassifier])
    def test_get_set_params_and_clone_carry_terms(self, estimator_type):
        from sklearn.base import clone

        from superglm import cat, s

        terms = [s("age", k=6), cat("region")]
        model = estimator_type(terms=terms)
        assert model.get_params()["terms"] is terms
        cloned = clone(model).get_params()["terms"]
        assert cloned is not terms
        assert [term.column for term in cloned] == ["age", "region"]
        replacement = [s("age", k=8)]
        assert model.set_params(terms=replacement).terms is replacement

    @pytest.mark.parametrize(
        "conflict",
        [{"features": {"age": None}}, {"spline_features": ["age"]}, {"n_knots": 8}],
        ids=["features", "shorthand", "tuning"],
    )
    def test_terms_refuses_features_and_shorthand(self, sample_data, conflict):
        from superglm import s

        X, y, _ = sample_data
        with pytest.raises(ValueError, match=r"terms=\[\.\.\.\]"):
            SuperGLMRegressor(terms=[s("age")], **conflict).fit(X, y)

    def test_terms_reads_a_factor_smooth_group_it_does_not_declare(self, sample_data):
        """The wrapper passes the group column on, so the core's own refusal is the one raised."""
        from superglm import FactorSmooth, interaction, s

        X, y, _ = sample_data
        terms = [s("age", kind="ps", k=7), interaction(FactorSmooth("age", group="region"))]
        with pytest.raises(NotImplementedError, match=r"only supported with fit_reml"):
            SuperGLMRegressor(terms=terms).fit(X, y)

    def test_reml_smoothing_fits_as_superglm_fit_reml(self, sample_data):
        """smoothing="reml" routes to fit_reml: a factor smooth and a random effect fit.

        Master's wrappers had no such parameter and called fit() only.
        """
        from superglm import FactorSmooth, SuperGLM, interaction, re, s

        X, y, sample_weight = sample_data
        X = X.assign(broker=np.resize(["b0", "b1", "b2", "b3", "b4"], len(X)))
        terms = [
            s("age", kind="ps", k=7),
            re("broker"),
            interaction(FactorSmooth("age", group="region", k=6)),
        ]
        wrapper = SuperGLMRegressor(terms=terms, selection_penalty=0.0, smoothing="reml")
        wrapper.fit(X, y, sample_weight=sample_weight)
        core = SuperGLM(family="poisson", terms=terms, selection_penalty=0.0)
        core.fit_reml(X, y, sample_weight=sample_weight)
        np.testing.assert_array_equal(wrapper.coef_, core.result.beta)
        assert wrapper.intercept_ == core.result.intercept
        np.testing.assert_array_equal(wrapper.predict(X), core.predict(X))
        assert wrapper._model.reml_diagnostics()["lambdas"] == core.reml_diagnostics()["lambdas"]

    def test_reml_smoothing_survives_clone_pickle_and_cross_val_score(self, sample_data):
        import pickle

        from sklearn.base import clone
        from sklearn.model_selection import KFold, cross_val_score

        from superglm import cat, s

        X, y, _ = sample_data
        model = SuperGLMRegressor(
            terms=[s("age", k=6), cat("region")], selection_penalty=0.0, smoothing="reml"
        )
        assert clone(model).get_params()["smoothing"] == "reml"
        assert model.set_params(smoothing="fixed").smoothing == "fixed"
        model.set_params(smoothing="reml")
        scores = cross_val_score(model, X, y, cv=KFold(3, shuffle=True, random_state=0))
        assert np.all(np.isfinite(scores))
        fitted = model.fit(X, y)
        assert fitted._model.reml_diagnostics()["lambdas"]
        restored = pickle.loads(pickle.dumps(fitted))
        np.testing.assert_array_equal(restored.predict(X), fitted.predict(X))
        legacy = dict(fitted.__dict__)
        del legacy["smoothing"]
        old = SuperGLMRegressor.__new__(SuperGLMRegressor)
        old.__setstate__(legacy)
        assert old.get_params()["smoothing"] == "fixed"
        with pytest.raises(ValueError, match="smoothing must be one of"):
            SuperGLMRegressor(smoothing="REML").fit(X, y)

    def test_a_missing_column_among_mixed_labels_names_it(self, sample_data):
        """Integer and string labels together: the error lists them, not a sort TypeError."""
        from superglm import cat, s

        X, y, _ = sample_data
        X = X.rename(columns={"age": 0})
        with pytest.raises(ValueError, match=r"terms= keys \['nonexistent'\] not found"):
            SuperGLMRegressor(terms=[s(0), cat("region"), "nonexistent"]).fit(X, y)

    def test_mixed_int_and_str_labels_predict_as_the_core_model(self, sample_data):
        """feature_names_in_ kept [0, "region"] as strings on 19362389, so predict failed.

        A tuple label was unpacked into a second dimension on cf35b46d.
        """
        from sklearn.model_selection import KFold, cross_val_score

        from superglm import Numeric, SuperGLM, cat, s, term

        X, y, _ = sample_data
        X = X.rename(columns={"age": 0, "density": ("a", "b")})
        terms = [s(0, k=6), cat("region"), term(("a", "b"), Numeric())]
        wrapper = SuperGLMRegressor(terms=terms, selection_penalty=0.0).fit(X, y)
        core = SuperGLM(family="poisson", terms=terms, selection_penalty=0.0).fit(X, y)
        assert list(wrapper.feature_names_in_) == [0, "region", ("a", "b")]
        # Labels that are all tuples are where np.array added a dimension.
        tupled = SuperGLMRegressor(terms=[term(("a", "b"), Numeric())], selection_penalty=0.0)
        single = SuperGLM(
            family="poisson", terms=[term(("a", "b"), Numeric())], selection_penalty=0.0
        )
        np.testing.assert_array_equal(tupled.fit(X, y).predict(X), single.fit(X, y).predict(X))
        np.testing.assert_array_equal(wrapper.predict(X), core.predict(X))
        assert np.isfinite(wrapper.score(X, y))
        scores = cross_val_score(wrapper, X, y, cv=KFold(3, shuffle=True, random_state=0))
        assert np.all(np.isfinite(scores))

    def test_missing_terms_column_raises(self, sample_data):
        X, y, _ = sample_data
        with pytest.raises(ValueError, match="terms= keys.*not found"):
            SuperGLMRegressor(terms=["age", "nonexistent"]).fit(X, y)

    @pytest.mark.parametrize("features", ["terms", "mapping_inside"])
    def test_features_given_a_list_points_to_terms(self, sample_data, features):
        from superglm import Spline, s

        X, y, _ = sample_data
        declarations = [s("age")] if features == "terms" else [{"age": Spline()}]
        with pytest.raises(TypeError, match=r"as terms=\[\.\.\.\]"):
            SuperGLMRegressor(features=declarations).fit(X, y)

    @pytest.mark.parametrize("estimator_type", [SuperGLMRegressor, SuperGLMClassifier])
    def test_estimator_pickled_before_terms_existed_restores_none(self, estimator_type):
        model = estimator_type()
        del model.__dict__["terms"]
        restored = pickle.loads(pickle.dumps(model))
        assert restored.get_params()["terms"] is None


class TestNativeFeaturesClassifier:
    """Tests for features= on SuperGLMClassifier."""

    def test_classifier_with_features(self):
        from superglm import Numeric, Spline

        rng = np.random.default_rng(42)
        n = 300
        X = pd.DataFrame(
            {
                "x1": rng.standard_normal(n),
                "x2": rng.standard_normal(n),
            }
        )
        p = 1 / (1 + np.exp(-(0.5 * X["x1"] - 0.3 * X["x2"])))
        y = rng.binomial(1, p).astype(float)

        m = SuperGLMClassifier(
            features={
                "x1": Spline(kind="bs", k=8),
                "x2": Numeric(),
            },
            selection_penalty=0.0,
        )
        m.fit(X, y)
        proba = m.predict_proba(X)
        assert proba.shape == (n, 2)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_classifier_extra_columns_ignored(self):
        """Extra columns in X not in features= are ignored for classifier."""
        from superglm import Numeric

        rng = np.random.default_rng(42)
        n = 300
        X = pd.DataFrame(
            {
                "x1": rng.standard_normal(n),
                "x2": rng.standard_normal(n),
                "junk": rng.standard_normal(n),
            }
        )
        p = 1 / (1 + np.exp(-(0.5 * X["x1"])))
        y = rng.binomial(1, p).astype(float)

        m = SuperGLMClassifier(
            features={"x1": Numeric(), "x2": Numeric()},
            selection_penalty=0.0,
        )
        m.fit(X, y)
        assert m.n_features_in_ == 2
        assert list(m.feature_names_in_) == ["x1", "x2"]
        # predict without junk column should work
        preds = m.predict(X[["x1", "x2"]])
        assert preds.shape == (n,)

    def test_classifier_ndarray_with_extra_columns(self):
        """Classifier features= with ndarray + extra ignored columns."""
        from superglm import Numeric

        rng = np.random.default_rng(42)
        n = 200
        X = rng.standard_normal((n, 3))
        y = (X[:, 0] > 0).astype(float)
        m = SuperGLMClassifier(
            features={"a": Numeric(), "b": Numeric()},
            feature_names=["a", "b", "junk"],
            selection_penalty=0.0,
        )
        m.fit(X, y)
        assert m.n_features_in_ == 2
        assert list(m.feature_names_in_) == ["a", "b"]
        preds = m.predict(X)
        assert preds.shape == (n,)
        proba = m.predict_proba(X)
        assert proba.shape == (n, 2)

    def test_classifier_mutual_exclusion(self):
        from superglm import Numeric

        m = SuperGLMClassifier(
            features={"x": Numeric()},
            spline_features=["x"],
        )
        X = pd.DataFrame({"x": [0.0, 1.0, 0.0, 1.0]})
        y = np.array([0.0, 1.0, 0.0, 1.0])
        with pytest.raises(ValueError, match="Pass either features"):
            m.fit(X, y)


class TestNativeFeaturesPipeline:
    """Test features= works inside sklearn Pipeline."""

    def test_pipeline_with_column_transformer(self):
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        from superglm import Numeric, Spline

        rng = np.random.default_rng(42)
        n = 300
        df = pd.DataFrame(
            {
                "age": rng.uniform(18, 85, n),
                "density": rng.normal(5, 2, n),
                "log_exposure": rng.uniform(-1, 0, n),
            }
        )
        y = rng.poisson(np.exp(-1.0 + 0.01 * df["age"])).astype(float)

        pre = ColumnTransformer(
            [
                ("keep_age", "passthrough", ["age"]),
                ("scale_density", StandardScaler(), ["density"]),
                ("meta", "passthrough", ["log_exposure"]),
            ]
        ).set_output(transform="pandas")

        pipe = Pipeline(
            [
                ("pre", pre),
                (
                    "model",
                    SuperGLMRegressor(
                        features={
                            "keep_age__age": Spline(kind="bs", k=10),
                            "scale_density__density": Numeric(),
                        },
                        offset="meta__log_exposure",
                        selection_penalty=0.0,
                    ),
                ),
            ]
        )

        pipe.fit(df, y)
        preds = pipe.predict(df)
        assert preds.shape == (n,)
        assert np.all(preds > 0)


class TestMeanAndErrors:
    """Tests that scikit-learn wrappers delegate ``predict_link``, ``term_contributions``, and ``mean_interval`` cleanly."""

    @pytest.fixture
    def book(self, sample_data):
        X, y, exposure = sample_data
        return X.assign(log_exposure=np.log(exposure)), y

    @staticmethod
    def _terms():
        from superglm import cat, s

        return [s("age", k=8), cat("region"), "density"]

    def _regressor(self, book, terms=None):
        terms = self._terms() if terms is None else terms
        return SuperGLMRegressor(terms=terms, offset="log_exposure", smoothing="reml").fit(*book)

    def test_regressor_is_the_fitted_model_at_its_offset_column(self, book):
        """Regressor link, contribution, and interval outputs must match the underlying ``SuperGLM`` across pandas, Polars, dict, and offset references."""
        from superglm import SuperGLM

        X, y = book
        wrapped, offset = self._regressor(book), X.log_exposure.to_numpy()
        model = SuperGLM(family="poisson", terms=self._terms())
        model.fit_reml(X.drop(columns="log_exposure"), y, offset=offset)
        typical = pd.DataFrame({"age": [45.0], "region": ["B"], "density": [5.0]})
        for ours, asked in (
            (typical, {}),
            (typical.assign(log_exposure=0.3), {"reference_offset": 0.3}),
        ):
            asked |= {"reference": typical, "se_fit": True}
            for name in ("predict_link", "term_contributions"):
                want = getattr(model, name)(X, offset, **asked)
                for given, reference in (
                    (X, ours),
                    (X, ours.iloc[0].to_dict()),
                    (_to_polars(X), _to_polars(ours)),
                ):
                    found = getattr(wrapped, name)(given, reference=reference, se_fit=True)
                    for one, other in zip(found, want, strict=True):
                        np.testing.assert_allclose(one, other, rtol=1e-12, atol=1e-14)
                    assert name == "predict_link" or list(found[0]) == list(want[0])
        want = model.mean_interval(X, offset, level=0.8)
        for given in (X, _to_polars(X)):
            found = wrapped.mean_interval(given, level=0.8)
            np.testing.assert_allclose(found, want, rtol=1e-12)
            np.testing.assert_array_equal(found["mean"], wrapped.predict(given))
            np.testing.assert_allclose(wrapped.predict_link(given), model.predict_link(X, offset))

    def test_a_curve_of_the_exposure_changes_with_the_references_exposure(self, book):
        from superglm import offset_smooth

        X, _ = book
        wrapped = self._regressor(book, [*self._terms(), offset_smooth(k=5)])
        half = X.assign(log_exposure=np.log(0.5))
        change, error = wrapped.predict_link(X, reference=half, se_fit=True)
        np.testing.assert_allclose(
            change, wrapped.predict_link(X) - wrapped.predict_link(half), atol=1e-12
        )
        assert (error > 0.0).all()
        np.testing.assert_array_equal(
            wrapped.predict_link(X, reference=half.drop(columns="log_exposure")), 0.0
        )

    def test_the_classifiers_interval_is_for_its_second_class(self, book):
        X, y = book
        classifier = SuperGLMClassifier(terms=self._terms()).fit(X, (y > 0).astype(int))
        found = classifier.mean_interval(X)
        np.testing.assert_allclose(found["mean"], classifier.predict_proba(X)[:, 1], rtol=1e-14)
        assert (0.0 <= found.mean_lower).all() and (found.mean_lower < found["mean"]).all()
        assert (found["mean"] < found.mean_upper).all() and (found.mean_upper <= 1.0).all()
        np.testing.assert_allclose(classifier.predict_link(X), classifier.decision_function(X))

    def test_a_pipelines_last_step_reads_the_transformed_rows(self, book):
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import FunctionTransformer

        X, y = book
        halves = FunctionTransformer(lambda d: d.assign(density=d.density / 2.0))
        last = SuperGLMRegressor(terms=self._terms(), offset="log_exposure")
        pipe = make_pipeline(halves, last).fit(X, y)
        rows = pipe[:-1].transform(X)
        np.testing.assert_array_equal(pipe[-1].mean_interval(rows)["mean"], pipe.predict(X))

    def test_an_array_is_read_by_position(self, book):
        X, y = book
        values = X[["age", "density", "log_exposure"]].to_numpy()
        model = SuperGLMRegressor(spline_features=[0], offset=2).fit(values, y)
        change = model.predict_link(values, reference=values[:1])
        np.testing.assert_allclose(
            change, model.predict_link(values) - model.predict_link(values[:1]), atol=1e-12
        )
