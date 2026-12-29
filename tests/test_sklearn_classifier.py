"""Tests for SuperGLMClassifier sklearn contract."""

import numpy as np
import pandas as pd
import polars as pl
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.model_selection import PredefinedSplit, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

import superglm as sg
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

    @pytest.mark.parametrize("dtype", ["bool", "object", "boolean"])
    def test_a_fit_on_booleans_predicts_booleans(self, binary_data, dtype):
        """A classifier fitted on booleans would return numeric ``classes_`` and integer predictions,
        breaking boolean-mask indexing such as ``X[clf.predict(X)]``."""
        X, y = binary_data
        clf = SuperGLMClassifier(selection_penalty=0).fit(X, pd.Series(y == 1).astype(dtype))
        numbers = SuperGLMClassifier(selection_penalty=0).fit(X, y)
        assert clf.classes_.dtype == clf.predict(X).dtype == bool
        assert_array_equal(clf.predict(X), numbers.predict(X) == 1)

    @pytest.mark.parametrize("infinite", [np.inf, -np.inf])
    def test_infinity_is_not_a_label(self, binary_data, infinite):
        """Infinite values in ``y`` (including in an object column) would be fitted as a valid class label instead of raising ``ValueError``."""
        X, y = binary_data
        with pytest.raises(ValueError, match="Input y contains infinity"):
            SuperGLMClassifier(selection_penalty=0).fit(X, np.where(y == 1, infinite, 0.0))
        with pytest.raises(ValueError, match="Input y contains infinity"):
            SuperGLMClassifier(selection_penalty=0).fit(
                X, np.where(y == 1, infinite, np.array("no", object))
            )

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
        np.testing.assert_allclose(polars_model.coef_, pandas_model.coef_, rtol=1e-9, atol=1e-12)
        assert polars_model.intercept_ == pytest.approx(
            pandas_model.intercept_, rel=1e-9, abs=1e-12
        )
        np.testing.assert_array_equal(polars_model.predict(X_polars), pandas_model.predict(X))
        np.testing.assert_allclose(
            polars_model.predict_proba(X_polars),
            pandas_model.predict_proba(X),
            rtol=1e-9,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            polars_model.decision_function(X_polars),
            pandas_model.decision_function(X),
            rtol=1e-9,
            atol=1e-12,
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
                rtol=1e-9,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                polars_model.decision_function(X_polars),
                pandas_model.decision_function(X),
                rtol=1e-9,
                atol=1e-12,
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
        with pytest.raises(ValueError, match=r"at least two distinct classes.* got 1: \['a'\]"):
            clf.fit(X, np.resize(["a"], len(X)))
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


class TestThreeOrMoreClasses:
    """Multiclass behaviour of ``SuperGLMClassifier`` backed by ``MultinomialLSS``."""

    @pytest.fixture
    def cover_data(self):
        rng = np.random.default_rng(12)
        n = 600
        X = pd.DataFrame({"x1": rng.standard_normal(n), "x2": rng.choice(["A", "B"], n)})
        score = np.column_stack([np.zeros(n), 0.8 * X.x1, 0.5 * (X.x2 == "B") - 0.6 * X.x1])
        return X, np.array(["low", "mid", "top"])[(score + rng.gumbel(size=(n, 3))).argmax(1)]

    def test_probabilities_labels_and_scores_are_one_model(self, cover_data):
        """Probabilities, predicted labels, decision scores, zeroed reference coefficients and summary must stay consistent."""
        X, y = cover_data
        clf = SuperGLMClassifier(spline_features=["x1"]).fit(X, y)
        assert clf.classes_.tolist() == ["low", "mid", "top"]
        proba = clf.predict_proba(X)
        assert proba.shape == (len(y), 3)
        assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-14)
        assert_array_equal(clf.predict(X), clf.classes_[proba.argmax(axis=1)])
        assert clf.score(X, y) == np.mean(clf.predict(X) == y) > 0.45
        scores = clf.decision_function(X)
        assert_allclose(scores - scores[:, :1], np.log(proba / proba[:, :1]), atol=1e-12)
        most = np.unique(y, return_counts=True)[1].argmax()  # Reference class has zero log odds.
        assert not (scores[:, most].any() or clf.coef_[most].any() or clf.intercept_[most])
        assert clf.coef_.shape == (3, clf.coef_.shape[1]) and clf.intercept_.shape == (3,)
        assert set(clf.summary().parameter) == {"low", "mid", "top"} - {clf.classes_[most]}

    @pytest.mark.parametrize(
        "labels",
        [
            (0, 1, 2),
            (5.0, 7.0, 9.0),
            ("a", "b", "c"),
            np.array(["2024-01-01", "2025-01-01", "2026-01-01"], dtype="datetime64[ns]"),
        ],
        ids=["integers", "decimals", "text", "dates"],
    )
    def test_labels_of_any_kind_come_back(self, cover_data, labels):
        """Integer, float, string and nanosecond date class labels must yield identical probabilities, mapped labels and mean intervals."""
        X, y = cover_data
        codes = np.searchsorted(["low", "mid", "top"], y)
        named = SuperGLMClassifier().fit(X, y)
        clf = SuperGLMClassifier().fit(X, np.array(labels)[codes])
        assert_array_equal(clf.predict_proba(X), named.predict_proba(X))
        assert_array_equal(clf.predict(X), np.array(labels)[named.predict_proba(X).argmax(1)])
        assert clf.classes_.dtype == np.array(labels).dtype
        second = clf.mean_interval(X).xs("mean", axis=1, level=1).iloc[:, 1]
        assert_allclose(second, clf.predict_proba(X)[:, 1])

    def test_clone_pipeline_cross_validation_and_weights(self, cover_data):
        """Cloning, pipelines, stratified integer CV on sorted labels and sample weights must work for multiclass fits."""
        X, y = cover_data
        clf = SuperGLMClassifier(smoothing="reml", terms=[sg.s("x1"), sg.cat("x2")])
        by_label = np.argsort(
            y, kind="stable"
        )  # Stratified integer CV keeps every class in every fold.
        scores = cross_val_score(
            make_pipeline(FunctionTransformer(), clone(clf)),
            X.iloc[by_label],
            y[by_label],
            cv=3,
            scoring="neg_log_loss",
        )
        shares = pd.Series(y).value_counts(normalize=True)
        assert (
            scores.mean() > (shares * np.log(shares)).sum()
        )  # Outperforms predicting class shares alone.
        weight = np.arange(len(y)) % 3
        weighted = SuperGLMClassifier().fit(X, y, sample_weight=weight)
        at = np.repeat(np.arange(len(y)), weight)
        repeated = SuperGLMClassifier().fit(X.iloc[at].reset_index(drop=True), y[at])
        assert_allclose(weighted.predict_proba(X), repeated.predict_proba(X), rtol=1e-6)

    def test_a_weighted_row_counts_as_its_copies_in_the_choice_of_the_reference(self, cover_data):
        """A row with frequency weight w must pick the same reference class and fitted probabilities as w repeated rows."""
        X, y = cover_data
        weight = np.where(y == "mid", 4, 1)  # Largest total weight, not the largest raw row count.
        assert pd.Series(y).value_counts().idxmax() != "mid"
        options = {"spline_features": ["x1"], "weight_semantics": "frequency"}
        weighted = SuperGLMClassifier(**options).fit(X, y, sample_weight=weight)
        at = np.repeat(np.arange(len(y)), weight)
        repeated = SuperGLMClassifier(**options).fit(X.iloc[at].reset_index(drop=True), y[at])
        assert_allclose(weighted.predict_proba(X), repeated.predict_proba(X), rtol=1e-6)

    def test_a_fold_trained_without_a_class_gives_it_no_probability(self, cover_data):
        """cross_val_predict(method='predict_proba') with integer labels 0, 1, 2 must assign probability 0 to any class absent from a training fold instead of failing on float classes_."""
        X, y = cover_data
        codes = np.searchsorted(["low", "mid", "top"], y)
        split = PredefinedSplit(codes)  # Each fold leaves out one whole class.
        with pytest.warns(RuntimeWarning, match="Number of classes in training fold"):
            proba = cross_val_predict(
                SuperGLMClassifier(), X, codes, cv=split, method="predict_proba"
            )
        assert not proba[np.arange(len(y)), codes].any()
        assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-14)

    @pytest.mark.parametrize(
        "option",
        [
            {"penalty": "group_lasso"},
            {"selection_penalty": 0.1},
            {"offset": "x1"},
            {"threshold": 0.4},
            {"spline_penalty": {"x1": 1.0}},
        ],
    )
    def test_an_option_of_two_classes_is_refused_by_name(self, cover_data, option):
        """Passing any binary-only option with three or more classes must raise ValueError naming that option."""
        X, y = cover_data
        with pytest.raises(ValueError, match=f"{next(iter(option))}="):
            SuperGLMClassifier(**option).fit(X, y)

    def test_a_missing_label_and_a_continuous_response_are_refused(self, cover_data):
        """Missing class labels and continuous numeric responses must raise ValueError instead of fitting silently."""
        X, y = cover_data
        with pytest.raises(ValueError, match="no label in row 2"):
            SuperGLMClassifier().fit(X, pd.Series(y).where(np.arange(len(y)) != 2))
        with pytest.raises(ValueError, match="continuous"):
            SuperGLMClassifier().fit(X, X.x1)
