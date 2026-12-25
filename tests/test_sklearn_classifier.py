"""Tests for SuperGLMClassifier sklearn contract."""

import numpy as np
import pandas as pd
import polars as pl
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from superglm.sklearn import SuperGLMClassifier


def _to_polars(frame: pd.DataFrame) -> pl.DataFrame:
    return pl.DataFrame({name: frame[name].to_numpy() for name in frame.columns})


@pytest.fixture
def binary_data():
    rng = np.random.default_rng(42)
    n = 500
    x1 = rng.standard_normal(n)
    x2 = rng.choice(["A", "B"], n)
    eta = -0.5 + 0.7 * x1 + (x2 == "B") * 0.4
    p = 1 / (1 + np.exp(-eta))
    y = rng.binomial(1, p).astype(float)
    X = pd.DataFrame({"x1": x1, "x2": x2})
    return X, y


class TestClassifierContract:
    def test_fit_returns_self(self, binary_data):
        X, y = binary_data
        clf = SuperGLMClassifier(selection_penalty=0)
        result = clf.fit(X, y)
        assert result is clf

    def test_classes_attribute(self, binary_data):
        X, y = binary_data
        clf = SuperGLMClassifier(selection_penalty=0)
        clf.fit(X, y)
        assert_allclose(clf.classes_, [0, 1])

    def test_predict_returns_binary(self, binary_data):
        X, y = binary_data
        clf = SuperGLMClassifier(selection_penalty=0)
        clf.fit(X, y)
        preds = clf.predict(X)
        assert set(np.unique(preds)).issubset({0, 1})
        assert preds.shape == y.shape

    @pytest.mark.parametrize("labels", [("claim", "none"), (1, 2), (-1.0, 1.0)])
    def test_any_two_labels_are_fitted_and_predicted(self, binary_data, labels):
        """Binary string or numeric labels are sorted into ``classes_`` and returned by ``predict``.

        If this fails, non-0/1 labels either fail to fit, reverse class ordering when the higher
        label appears first, or predict codes instead of the original labels.
        """
        X, y = binary_data
        X, y = X.iloc[3:], y[3:]
        assert y[0] == 1  # Ensure the label that sorts second appears first in y.
        words = np.where(y == 1, labels[1], labels[0])
        numbers = SuperGLMClassifier(selection_penalty=0).fit(X, y)
        clf = SuperGLMClassifier(selection_penalty=0).fit(X, words)
        assert clf.classes_.tolist() == list(labels)
        assert_array_equal(clf.predict_proba(X), numbers.predict_proba(X))
        assert numbers.predict(X).dtype.kind == "i"
        assert_array_equal(clf.predict(X), np.where(numbers.predict(X), labels[1], labels[0]))
        assert clf.score(X, words) == numbers.score(X, y) > 0.5

    def test_predict_proba_shape(self, binary_data):
        X, y = binary_data
        clf = SuperGLMClassifier(selection_penalty=0)
        clf.fit(X, y)
        proba = clf.predict_proba(X)
        assert proba.shape == (len(y), 2)
        assert_allclose(proba.sum(axis=1), 1.0, atol=1e-10)
        assert np.all(proba >= 0) and np.all(proba <= 1)

    def test_decision_function_shape(self, binary_data):
        X, y = binary_data
        clf = SuperGLMClassifier(selection_penalty=0)
        clf.fit(X, y)
        df = clf.decision_function(X)
        assert df.shape == (len(y),)
        # Decision function is log-odds, should span negative and positive
        assert df.min() < 0
        assert df.max() > 0

    def test_decision_function_preserves_raw_extreme_offset_log_odds(self):
        y = np.tile(np.array([0.0, 1.0]), 30)
        training = pd.DataFrame({"off": np.zeros(len(y))})
        clf = SuperGLMClassifier(
            selection_penalty=0.0,
            features={},
            offset="off",
        ).fit(training, y)
        scoring = pd.DataFrame({"off": [-100.0, 100.0]})

        decision = clf.decision_function(scoring)
        classes = clf.predict_proba(scoring)
        probability = classes[:, 1]

        assert decision[0] < -90.0
        assert decision[1] > 90.0
        assert decision[1] - decision[0] == pytest.approx(200.0)
        # Each row's own probability (#743): e^-100 at one end, and at the other a value
        # within e^-100 of 1, which float64 rounds to 1.  The unfixed pair was the solver's
        # clip, 1e-7 and 1 - 1e-7.
        assert_allclose(probability, 1.0 / (1.0 + np.exp(-decision)), rtol=1e-12)
        assert 0.0 < probability[0] < 1e-40
        assert probability[1] == 1.0
        # The other class is formed at the log-odds too: e^-100 where class 1 rounds to 1,
        # which the difference 1 - p returned as 0.
        assert_allclose(classes[:, 0], 1.0 / (1.0 + np.exp(decision)), rtol=1e-12)
        assert 0.0 < classes[1, 0] < 1e-40
        assert classes[0, 0] == 1.0

    def test_predict_proba_consistent_with_predict(self, binary_data):
        X, y = binary_data
        clf = SuperGLMClassifier(selection_penalty=0)
        clf.fit(X, y)
        proba = clf.predict_proba(X)
        preds = clf.predict(X)
        expected = (proba[:, 1] >= 0.5).astype(int)
        assert_allclose(preds, expected)

    def test_get_params(self, binary_data):
        clf = SuperGLMClassifier(selection_penalty=0.1, spline_penalty=0.5)
        params = clf.get_params()
        assert params["selection_penalty"] == 0.1
        assert params["spline_penalty"] == 0.5

    def test_set_params(self, binary_data):
        clf = SuperGLMClassifier()
        clf.set_params(selection_penalty=0.05)
        assert clf.selection_penalty == 0.05

    def test_feature_names_in(self, binary_data):
        X, y = binary_data
        clf = SuperGLMClassifier(selection_penalty=0)
        clf.fit(X, y)
        assert hasattr(clf, "feature_names_in_")
        assert list(clf.feature_names_in_) == ["x1", "x2"]

    def test_n_features_in(self, binary_data):
        X, y = binary_data
        clf = SuperGLMClassifier(selection_penalty=0)
        clf.fit(X, y)
        assert clf.n_features_in_ == 2


class TestPolarsClassifier:
    def test_polars_auto_detect_predict_proba_and_decision_match_pandas(self, binary_data):
        X, y = binary_data
        X_polars = _to_polars(X)
        pandas_model = SuperGLMClassifier(selection_penalty=0.0).fit(X, y)
        polars_model = SuperGLMClassifier(selection_penalty=0.0).fit(X_polars, y)

        assert isinstance(polars_model._model._fit_X_ref, pl.DataFrame)
        assert polars_model.n_features_in_ == pandas_model.n_features_in_ == 2
        np.testing.assert_array_equal(
            polars_model.feature_names_in_,
            pandas_model.feature_names_in_,
        )
        np.testing.assert_allclose(polars_model.coef_, pandas_model.coef_, rtol=0.0, atol=0.0)
        assert polars_model.intercept_ == pandas_model.intercept_
        np.testing.assert_array_equal(polars_model.predict(X_polars), pandas_model.predict(X))
        np.testing.assert_allclose(
            polars_model.predict_proba(X_polars),
            pandas_model.predict_proba(X),
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_allclose(
            polars_model.decision_function(X_polars),
            pandas_model.decision_function(X),
            rtol=0.0,
            atol=0.0,
        )

    def test_polars_classifier_explicit_features_integer_refs_and_offsets(self, binary_data):
        from superglm import Categorical, Numeric

        X, y = binary_data
        X = X.assign(
            off1=np.linspace(-0.1, 0.1, len(X)),
            off2=np.linspace(0.05, -0.05, len(X)),
        )
        X_polars = _to_polars(X)
        explicit = {
            "features": {"x1": Numeric(), "x2": Categorical(base="first")},
            "offset": ["off1", "off2"],
            "selection_penalty": 0.0,
        }
        shorthand = {
            "numeric_features": [0],
            "categorical_features": [1],
            "offset": [2, 3],
            "selection_penalty": 0.0,
        }

        for kwargs in (explicit, shorthand):
            pandas_model = SuperGLMClassifier(**kwargs).fit(X, y)
            polars_model = SuperGLMClassifier(**kwargs).fit(X_polars, y)
            np.testing.assert_array_equal(
                polars_model.feature_names_in_,
                np.array(["x1", "x2"]),
            )
            np.testing.assert_allclose(
                polars_model.predict_proba(X_polars),
                pandas_model.predict_proba(X),
                rtol=0.0,
                atol=0.0,
            )
            np.testing.assert_allclose(
                polars_model.decision_function(X_polars),
                pandas_model.decision_function(X),
                rtol=0.0,
                atol=0.0,
            )


class TestClassifierWithSampleWeight:
    def test_fit_with_weights(self, binary_data):
        X, y = binary_data
        weights = np.ones(len(y))
        weights[:100] = 2.0
        clf = SuperGLMClassifier(selection_penalty=0)
        clf.fit(X, y, sample_weight=weights)
        proba = clf.predict_proba(X)
        assert proba.shape == (len(y), 2)


class TestClassifierThreshold:
    def test_custom_threshold(self, binary_data):
        X, y = binary_data
        clf = SuperGLMClassifier(selection_penalty=0, threshold=0.8)
        clf.fit(X, y)
        preds = clf.predict(X)
        # With high threshold, fewer positives
        proba = clf.predict_proba(X)
        expected = (proba[:, 1] >= 0.8).astype(int)
        assert_allclose(preds, expected)


class TestClassifierEdgeCases:
    def test_one_class_raises(self, binary_data):
        X, _ = binary_data
        y_all_zero = np.zeros(len(X))
        clf = SuperGLMClassifier(selection_penalty=0)
        with pytest.raises(ValueError, match="requires both classes"):
            clf.fit(X, y_all_zero)
        with pytest.raises(
            ValueError, match=r"requires exactly two distinct classes.* got 3: \['a', 'b', 'c'"
        ):
            clf.fit(X, np.resize(["a", "b", "c"], len(X)))
        missing = np.resize(np.array(["claim", None, "none"], dtype=object), len(X))
        with pytest.raises(ValueError, match="only finite values"):
            clf.fit(X, missing)

    def test_classes_from_data(self, binary_data):
        X, y = binary_data
        clf = SuperGLMClassifier(selection_penalty=0)
        clf.fit(X, y)
        assert_allclose(clf.classes_, [0, 1])


class TestClassifierNdarrayInput:
    def test_ndarray_fit_predict(self, binary_data):
        X, y = binary_data
        X_arr = X[["x1"]].values  # numeric only
        clf = SuperGLMClassifier(selection_penalty=0)
        clf.fit(X_arr, y)
        preds = clf.predict(X_arr)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_ndarray_with_feature_names(self, binary_data):
        X, y = binary_data
        X_arr = X[["x1"]].values
        clf = SuperGLMClassifier(selection_penalty=0, feature_names=["signal"])
        clf.fit(X_arr, y)
        assert list(clf.feature_names_in_) == ["signal"]

    def test_penalty_default_is_none(self):
        clf = SuperGLMClassifier()
        assert clf.penalty is None
