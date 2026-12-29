from __future__ import annotations

import warnings
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest

from superglm import FractionalFrequencyWeightWarning, Numeric, SuperGLM
from superglm.distributions import Gaussian, Tweedie
from superglm.editor import EditorSession
from superglm.editor.evaluation import EvaluationDataset, coerce_dataset
from superglm.editor.evaluation_cache import (
    EvaluationCache,
    EvaluationKey,
    model_metric_signature,
)
from superglm.editor.metrics import compute_dataset_metrics
from superglm.model import base as base_module

pytestmark = pytest.mark.usefixtures("stub_editor_server")


def _key(role: str, revision: int, *, split: str = "validation") -> EvaluationKey:
    return EvaluationKey(
        role=role,
        model_revision=revision,
        dataset_epoch=0,
        split=split,
        metric_signature=("gaussian", "identity", 1.0),
    )


def test_evaluation_key_is_frozen():
    key = _key("original", 0)

    with pytest.raises(FrozenInstanceError):
        key.split = "test"  # type: ignore[misc]


def test_polars_evaluation_dataset_keeps_native_frame_and_uses_its_row_count():
    X = pl.DataFrame({"x": [1.0, 2.0, 3.0]})
    dataset = coerce_dataset("validation", (X, np.array([1.0, 2.0, 3.0])), weight_semantics="prior")

    assert dataset is not None
    assert dataset.X is X
    assert dataset.n_obs == X.height

    class ArrayConversionForbidden:
        def __array__(self):
            raise AssertionError("n_obs must come from the native frame")

    assert (
        EvaluationDataset(
            "validation",
            "Validation",
            X,
            ArrayConversionForbidden(),
        ).n_obs
        == X.height
    )


@pytest.mark.parametrize(
    ("family", "weights", "match"),
    [
        (Gaussian(), np.array([1.0, -0.1, 2.0]), "nonnegative"),
        (Gaussian(), np.zeros(3), "all zero"),
        (Gaussian(), np.array([1.0, np.nan, 2.0]), "finite"),
        (Tweedie(p=1.5), np.array([1.0, 0.0, 2.0]), "strictly positive"),
        (Tweedie(p=1.5), np.array([1.0, -0.1, 2.0]), "strictly positive"),
        (Tweedie(p=1.5), np.array([1.0, np.inf, 2.0]), "strictly positive"),
    ],
)
def test_editor_metrics_reject_invalid_family_evaluation_weights(family, weights, match):
    dataset = EvaluationDataset(
        "validation",
        "Validation",
        pd.DataFrame({"x": [0.0, 1.0, 2.0]}),
        np.ones(3),
        sample_weight=weights,
    )
    model = SimpleNamespace(_distribution=family)

    with pytest.raises(ValueError, match=match):
        compute_dataset_metrics(model, dataset)


def test_coerce_dataset_normalizes_valid_zero_containing_frequency_weights():
    X = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    dataset = coerce_dataset(
        "validation",
        (X, np.ones(3), [0.0, 1.5, 2.0]),
        weight_semantics="frequency",
    )

    assert dataset is not None
    assert isinstance(dataset.sample_weight, np.ndarray)
    np.testing.assert_array_equal(dataset.sample_weight, np.array([0.0, 1.5, 2.0]))


def test_coerce_dataset_rejects_zero_tweedie_prior_weight_when_family_is_known():
    X = pd.DataFrame({"x": [0.0, 1.0, 2.0]})

    with pytest.raises(ValueError, match="strictly positive"):
        coerce_dataset(
            "validation",
            (X, np.ones(3), [1.0, 0.0, 2.0]),
            family=Tweedie(p=1.5),
            weight_semantics="prior",
        )


def test_evaluation_cache_preserves_original_and_bounds_current_revisions():
    cache = EvaluationCache()
    original = _key("original", 0)
    current_1 = _key("current", 1)
    current_2 = _key("current", 2)

    assert cache.put(original, {"deviance": 1.0, "aic": 2.0}) is True
    cache.advance_current_revision(1)
    assert cache.put(current_1, {"deviance": 1.0, "aic": 2.0}) is True
    cache.advance_current_revision(2)
    assert cache.put(current_2, {"deviance": 3.0, "aic": 4.0}) is True

    assert cache.get(original) == {"deviance": 1.0, "aic": 2.0}
    assert cache.get(current_1) is None
    assert cache.get(current_2) == {"deviance": 3.0, "aic": 4.0}


def test_evaluation_cache_scalarizes_values_and_returns_isolated_copies():
    cache = EvaluationCache()
    key = _key("original", 0, split="train")
    source = {"deviance": np.float32(1.25), "effective_df": np.int64(3)}

    assert cache.put(key, source) is True
    source["deviance"] = np.float32(9.0)
    first = cache.get(key)
    assert first == {"deviance": 1.25, "effective_df": 3.0}
    assert first is not None
    assert all(type(value) is float for value in first.values())

    first["deviance"] = -1.0
    assert cache.get(key) == {"deviance": 1.25, "effective_df": 3.0}
    retained = (*cache._original.values(), *cache._current.values())
    assert all(type(value) is float for payload in retained for value in payload.values())


def test_evaluation_cache_rejects_stale_current_revision_writes():
    cache = EvaluationCache()
    cache.advance_current_revision(4)

    assert cache.put(_key("current", 3), {"deviance": 1.0}) is False
    assert cache.get(_key("current", 3)) is None
    assert cache.put(_key("current", 4), {"deviance": 2.0}) is True
    assert cache.get(_key("current", 4)) == {"deviance": 2.0}


def test_model_metric_signature_tracks_metric_affecting_model_state():
    class Family:
        p = 1.45
        theta = 2.75
        scale_known = False

    class Link:
        pass

    model = SimpleNamespace(
        _distribution=Family(),
        _link=Link(),
        result=SimpleNamespace(
            phi=np.float64(0.8), phi_likelihood=np.float64(0.5), effective_df=np.float64(4.25)
        ),
    )

    signature = model_metric_signature(model)

    # The likelihood scale, which every cached scalar reads, not the standard errors' phi.
    assert signature == (
        Family.__module__,
        Family.__qualname__,
        1.45,
        2.75,
        Link.__module__,
        Link.__qualname__,
        0.5,
        4.25,
        5.25,  # AIC and BIC also count the estimated dispersion parameter.
        5.25,
    )


def test_a_changed_likelihood_scale_misses_the_cache():
    """o2h8's reproducer: equal ``phi`` and EDF, different ``phi_likelihood``, so a cached
    log-likelihood and AIC of the first model must not serve the second."""
    import pickle
    from dataclasses import replace

    from superglm import Spline
    from superglm.distributions import Gamma

    rng = np.random.default_rng(42)
    n = 400
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n), "z": rng.normal(size=n)})
    eta = 0.4 + np.sin(3.0 * X["x"].to_numpy()) + 0.25 * X["z"].to_numpy()
    y = np.exp(eta) * rng.lognormal(-0.75, np.sqrt(1.5), n)
    first = SuperGLM(
        family=Gamma(), selection_penalty=0.0, features={"x": Spline(n_knots=6), "z": Numeric()}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first.fit_reml(X, y)
    second = pickle.loads(pickle.dumps(first))
    second._result = replace(
        second._result, phi_likelihood=second._result.phi, phi_likelihood_method="pearson"
    )
    dataset = EvaluationDataset("train", "Train", X, y)
    cache = EvaluationCache()
    cache.advance_current_revision(1)
    key_first = EvaluationKey("current", 1, 0, "train", model_metric_signature(first))
    key_second = EvaluationKey("current", 1, 0, "train", model_metric_signature(second))
    cache.put(key_first, compute_dataset_metrics(first, dataset))

    assert cache.get(key_second) is None
    actual = compute_dataset_metrics(second, dataset)
    assert actual["log_likelihood"] != pytest.approx(
        cache.get(key_first)["log_likelihood"], rel=1e-3
    )


@pytest.fixture(scope="module")
def weighted_offset_fit():
    rng = np.random.default_rng(20260711)
    n = 120
    x = rng.normal(size=n)
    X = pd.DataFrame({"x": x})
    sample_weight = rng.integers(1, 4, size=n).astype(np.float64)
    offset = np.linspace(-0.7, 0.9, n)
    y = 0.9 + 0.35 * x + offset + rng.normal(0.0, 0.08, size=n)
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"x": Numeric()},
        # The hand-computed references below are written in the replication
        # contract throughout -- sum(w) as the likelihood size, and the
        # family's own sum(w * log f) -- so the fit declares that contract
        # rather than the references silently assuming it.
        weight_semantics="frequency",
    )
    model.fit(X, y, sample_weight=sample_weight, offset=offset)
    return model, X, y, sample_weight, offset


_METRIC_NAMES = (
    "deviance",
    "aic",
    "aicc",
    "bic",
    "log_likelihood",
    "explained_deviance",
    "pearson_chi2",
    "effective_df",
)


@pytest.mark.parametrize("use_retained_arrays", [False, True])
def test_training_split_metrics_score_the_model_like_metrics(
    weighted_offset_fit,
    monkeypatch,
    use_retained_arrays,
):
    """A dataset holding the fit's own objects is scored with predict, once (#441).

    The editor no longer returns the fit's own statistics for those objects:
    it evaluates the model's predictions, as ``model.metrics`` does.
    """
    model, X, y, sample_weight, offset = weighted_offset_fit
    dataset = EvaluationDataset(
        "train",
        "Train",
        X,
        y,
        sample_weight=model._fit_weights if use_retained_arrays else sample_weight,
        offset=model._fit_offset if use_retained_arrays else offset,
        source="retained_fit_data" if use_retained_arrays else "supplied",
    )
    calls = 0
    original_predict = base_module.predict_exact

    def counted_predict(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_predict(*args, **kwargs)

    monkeypatch.setattr(base_module, "predict_exact", counted_predict)
    metrics = compute_dataset_metrics(model, dataset)
    monkeypatch.undo()
    core = model.metrics(X, y, sample_weight=sample_weight, offset=offset)

    assert calls == 1
    assert set(metrics) == set(_METRIC_NAMES)
    # The same predictions through the same kernels as metrics().
    for name in _METRIC_NAMES:
        assert metrics[name] == getattr(core, name), name


@pytest.mark.parametrize("excluded_weight", [0.0, 1.0e-200], ids=["zero", "tiny"])
def test_training_split_pearson_uses_the_stable_kernel(excluded_weight):
    """A 1e200 response on a zero or tiny weight leaves the Pearson statistic finite.

    The editor's own residual square overflowed to NaN or inf here; the
    ``pearson_chi2`` kernel that ``metrics()`` uses does not.
    """
    y = np.r_[1.0e200, np.tile([1.0, 2.0, 3.0], 6), 2.0]
    weights = np.r_[excluded_weight, np.ones(19)]
    X = pd.DataFrame({"x": np.zeros(20)})
    model = SuperGLM(family="poisson", features={}, weight_semantics="prior")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, sample_weight=weights)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        metrics = compute_dataset_metrics(
            model, EvaluationDataset("train", "Train", X, y, sample_weight=weights)
        )
    core = model.metrics(X, y, sample_weight=weights).pearson_chi2

    assert np.isfinite(metrics["pearson_chi2"])
    assert metrics["pearson_chi2"] == core


@pytest.mark.pins_behaviour
@pytest.mark.usefixtures("amounts_keep_every_curve")
def test_verified_training_rows_score_without_prediction_warnings():
    """The fit's own rows score quietly, as ``metrics()`` does, with the same values.

    Structured REML reports the thin ``sz`` level during fitting and public
    ``predict`` warns again; verified training metrics stay quiet. Force that
    backend: ``auto`` chooses the dense solver for this small fixture, whose
    fit records the thin level without emitting the structured disclosure.
    """
    from superglm import FactorSmooth, Spline
    from superglm.types import LambdaPolicy

    x = np.r_[np.linspace(0.0, 1.0, 40), np.linspace(0.0, 1.0, 40), 0.37]
    X = pd.DataFrame({"x": x, "g": ["a"] * 40 + ["b"] * 40 + ["thin"]})
    y = 1.0 + np.sin(4.0 * x) + np.r_[np.zeros(40), np.full(40, 0.2), 0.5]
    model = SuperGLM(
        family="gaussian",
        features={"x": Spline(n_knots=6, lambda_policy=LambdaPolicy.fixed(1.0))},
        interactions=[
            FactorSmooth(
                "x", group="g", basis="sz", k=6, lambda_policy={"wiggle": LambdaPolicy.fixed(1.0)}
            )
        ],
        selection_penalty=0.0,
        direct_solve="structured",
    )
    with pytest.warns(UserWarning, match=r"basis='sz'.*no weight: thin\."):
        model.fit_reml(X, y)
    assert model.result.direct_backend == "structured"
    assert model._reml_profile["structured_thin_levels"] == ("thin",)
    with pytest.warns(UserWarning, match="sz"):
        model.predict(X)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        metrics = compute_dataset_metrics(model, EvaluationDataset("train", "Train", X, y))
        core = model.metrics(X, y)
        for name in _METRIC_NAMES:
            assert metrics[name] == getattr(core, name), name


@pytest.mark.parametrize("mutated", ["response", "weights"])
def test_training_arrays_mutated_in_place_are_checked_like_metrics(mutated):
    """The fit's own objects, changed in place, are new rows to the contract check.

    Identity still matches after an in-place change, so only the fit's data
    guard tells the editor the fit never checked these values.  The editor
    warns exactly as ``model.metrics`` does on the same objects.
    """
    rng = np.random.default_rng(452)
    n = 200
    X = pd.DataFrame({"x": rng.normal(size=n)})
    y = rng.poisson(np.exp(0.2 + 0.3 * X["x"].to_numpy())).astype(float)
    weights = rng.integers(1, 4, size=n).astype(float)
    model = SuperGLM(
        family="poisson",
        features={"x": Numeric()},
        selection_penalty=0.0,
        weight_semantics="frequency",
    ).fit(X, y, sample_weight=weights)
    if mutated == "response":
        y[0] = 2.5  # off the count lattice
    else:
        weights[0] = 0.5  # not a replication count

    def caught(evaluate) -> list[tuple[type[Warning], str]]:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            evaluate()
        return [(type(item.message), str(item.message)) for item in seen]

    core = caught(lambda: model.metrics(X, y, sample_weight=weights).log_likelihood)
    editor = caught(
        lambda: compute_dataset_metrics(
            model, EvaluationDataset("train", "Train", X, y, sample_weight=weights)
        )
    )

    assert core  # metrics() checks the changed rows
    assert editor == core


def test_training_split_metrics_on_a_discrete_fit_match_metrics():
    """#441: on a discrete fit the editor's training split is predict's, not the binned fit's."""
    from superglm import Spline

    rng = np.random.default_rng(441)
    n = 800
    X = pd.DataFrame({"a": rng.uniform(size=n), "b": rng.uniform(size=n)})
    exposure = rng.uniform(0.2, 1.0, n)
    offset = np.log(exposure)
    signal = -1.0 + np.sin(6.0 * X["a"].to_numpy()) + 0.5 * X["b"].to_numpy() ** 2
    y = rng.poisson(exposure * np.exp(signal)).astype(float)
    model = SuperGLM(
        family="poisson",
        features={"a": Spline(n_knots=12), "b": Spline(n_knots=12)},
        discrete=True,
    )
    model.fit_reml(X, y, offset=offset)
    dataset = EvaluationDataset("train", "Train", X, y, offset=offset)

    metrics = compute_dataset_metrics(model, dataset)
    core = model.metrics(X, y, offset=offset)

    assert metrics["deviance"] == core.deviance
    assert metrics["log_likelihood"] == core.log_likelihood
    assert metrics["deviance"] != model.result.deviance  # the binned fit's own deviance


@pytest.mark.parametrize(
    ("split", "row_slice"),
    [("validation", slice(0, 36)), ("test", slice(72, 108))],
)
def test_validation_and_test_datasets_use_exact_prediction_fallback(
    weighted_offset_fit,
    monkeypatch,
    split,
    row_slice,
):
    from superglm.model.fit_ops import _compute_null_mu

    model, X, y, sample_weight, offset = weighted_offset_fit
    X_eval = X.iloc[row_slice].copy()
    y_eval = y[row_slice].copy()
    weight_eval = sample_weight[row_slice].copy()
    offset_eval = offset[row_slice].copy()
    dataset = EvaluationDataset(
        split,
        split.title(),
        X_eval,
        y_eval,
        sample_weight=weight_eval,
        offset=offset_eval,
    )
    predict_calls = []
    original_predict = model.predict

    def counted_predict(X_arg, *, offset=None):
        predict_calls.append(X_arg)
        return original_predict(X_arg, offset=offset)

    monkeypatch.setattr(model, "predict", counted_predict)
    monkeypatch.setattr(
        model,
        "metrics",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("metrics called")),
    )

    metrics = compute_dataset_metrics(model, dataset)

    assert predict_calls == [X_eval]
    mu = np.asarray(original_predict(X_eval, offset=offset_eval), dtype=np.float64).ravel()
    deviance = float(np.sum(weight_eval * model._distribution.deviance_unit(y_eval, mu)))
    log_likelihood = float(
        model._distribution.log_likelihood(
            y_eval,
            mu,
            weight_eval,
            float(model.result.phi_likelihood),
        )
    )
    null_mu = _compute_null_mu(
        y_eval,
        weight_eval,
        offset_eval,
        model._distribution,
        model._link,
        weight_semantics="frequency",
    )
    null_deviance = float(np.sum(weight_eval * model._distribution.deviance_unit(y_eval, null_mu)))
    pearson = float(np.sum(weight_eval * (y_eval - mu) ** 2 / model._distribution.variance(mu)))
    edf = float(model.result.effective_df) + 1  # Include the estimated dispersion parameter.
    likelihood_size = float(np.sum(weight_eval))
    aic = -2.0 * log_likelihood + 2.0 * edf
    aicc_denom = likelihood_size - edf - 1.0
    assert metrics["deviance"] == pytest.approx(deviance)
    assert metrics["log_likelihood"] == pytest.approx(log_likelihood)
    assert metrics["bic"] == pytest.approx(-2.0 * log_likelihood + np.log(likelihood_size) * edf)
    assert metrics["aicc"] == pytest.approx(aic + 2.0 * edf * (edf + 1.0) / aicc_denom)
    assert metrics["explained_deviance"] == pytest.approx(1.0 - deviance / null_deviance)
    assert metrics["pearson_chi2"] == pytest.approx(pearson)


def test_editor_frequency_weighted_criteria_match_literal_row_replication():
    rng = np.random.default_rng(219)
    n = 48
    x = rng.normal(size=n)
    X = pd.DataFrame({"x": x})
    y = 0.5 + 0.6 * x + rng.normal(scale=0.9, size=n)
    weights = rng.integers(1, 5, size=n).astype(float)
    weighted_model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"x": Numeric()},
        weight_semantics="frequency",
    ).fit(X, y, sample_weight=weights)
    weighted_dataset = EvaluationDataset(
        "train",
        "Train",
        X,
        y,
        sample_weight=weights,
    )

    repeated_rows = np.repeat(np.arange(n), weights.astype(np.intp))
    repeated_X = X.iloc[repeated_rows].reset_index(drop=True)
    repeated_y = y[repeated_rows]
    repeated_model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"x": Numeric()},
        weight_semantics="frequency",
    ).fit(repeated_X, repeated_y)
    repeated_dataset = EvaluationDataset("train", "Train", repeated_X, repeated_y)

    weighted_metrics = compute_dataset_metrics(weighted_model, weighted_dataset)
    repeated_metrics = compute_dataset_metrics(repeated_model, repeated_dataset)

    assert weighted_metrics["bic"] == pytest.approx(repeated_metrics["bic"], rel=2.0e-12)
    assert weighted_metrics["aicc"] == pytest.approx(repeated_metrics["aicc"], rel=2.0e-12)


def test_editor_bic_preserves_fractional_frequency_likelihood_size():
    rng = np.random.default_rng(220)
    n = 36
    x = rng.normal(size=n)
    X = pd.DataFrame({"x": x})
    y = 0.2 + 0.4 * x + rng.normal(scale=0.7, size=n)
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"x": Numeric()},
        weight_semantics="frequency",
    ).fit(X, y)
    weights = np.full(n, 0.5 / n)
    dataset = EvaluationDataset(
        "validation",
        "Validation",
        X.copy(),
        y.copy(),
        sample_weight=weights,
    )

    with pytest.warns(FractionalFrequencyWeightWarning):
        editor_metrics = compute_dataset_metrics(model, dataset)
    with pytest.warns(FractionalFrequencyWeightWarning):
        core_metrics = model.metrics(dataset.X, dataset.y, sample_weight=weights)

    assert np.sum(weights) == pytest.approx(0.5)
    assert editor_metrics["bic"] == pytest.approx(core_metrics.bic)
    assert editor_metrics["bic"] == pytest.approx(
        -2.0 * core_metrics.log_likelihood
        + np.log(np.sum(weights)) * (core_metrics.effective_df + 1)
    )


def test_editor_tweedie_criteria_keep_physical_row_count():
    from superglm.links import LogLink

    n = 7
    X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, n)})
    y = np.linspace(0.0, 2.0, n)
    weights = np.linspace(0.25, 3.0, n)
    mu = np.linspace(0.5, 1.5, n)
    model = SimpleNamespace(
        _distribution=Tweedie(p=1.5),
        _link=LogLink(),
        predict=lambda _X, offset=None: mu,
        _fit_X_ref=X,
        _fit_y_ref=y,
        _fit_sample_weight_ref=weights,
        _fit_weights=weights,
        _fit_offset_ref=None,
        _fit_offset=None,
        result=SimpleNamespace(effective_df=2.25, phi=1.3),
    )
    dataset = EvaluationDataset(
        "train",
        "Train",
        X,
        y,
        sample_weight=weights,
    )

    metrics = compute_dataset_metrics(model, dataset)
    edf = model.result.effective_df + 1  # Include the estimated dispersion parameter.
    log_likelihood = metrics["log_likelihood"]
    aic = -2.0 * log_likelihood + 2.0 * edf

    # The prior-weight Tweedie likelihood counts the n rows, not sum(w).
    assert np.sum(weights) != n
    assert metrics["bic"] == pytest.approx(-2.0 * log_likelihood + np.log(n) * edf)
    assert metrics["aicc"] == pytest.approx(aic + 2.0 * edf * (edf + 1.0) / (n - edf - 1.0))


def test_equal_but_nonidentical_training_data_uses_prediction_fallback(
    weighted_offset_fit,
    monkeypatch,
):
    model, X, y, sample_weight, offset = weighted_offset_fit
    dataset = EvaluationDataset(
        "train",
        "Train",
        X.copy(),
        y.copy(),
        sample_weight=sample_weight.copy(),
        offset=offset.copy(),
    )
    calls = 0
    original_predict = model.predict

    def counted_predict(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_predict(*args, **kwargs)

    monkeypatch.setattr(model, "predict", counted_predict)

    metrics = compute_dataset_metrics(model, dataset)

    assert calls == 1
    assert metrics["deviance"] == pytest.approx(model.result.deviance)


def test_dataset_metric_fallback_rejects_column_vector_weights(
    weighted_offset_fit,
):
    model, X, y, sample_weight, offset = weighted_offset_fit
    rows = slice(36, 72)
    X_eval = X.iloc[rows].copy()
    y_eval = y[rows].copy()
    weight_eval = sample_weight[rows].copy()
    offset_eval = offset[rows].copy()
    flat = EvaluationDataset(
        "validation",
        "Validation",
        X_eval,
        y_eval,
        sample_weight=weight_eval,
        offset=offset_eval,
    )
    column = EvaluationDataset(
        "validation",
        "Validation",
        X_eval,
        y_eval.reshape(-1, 1),
        sample_weight=weight_eval.reshape(-1, 1),
        offset=offset_eval.reshape(-1, 1),
    )

    flat_metrics = compute_dataset_metrics(model, flat)

    assert np.isfinite(flat_metrics["deviance"])
    with pytest.raises(ValueError, match="sample_weight must be one-dimensional"):
        compute_dataset_metrics(model, column)


def test_the_original_is_scored_again_once_python_refits_it_in_place():
    """Validation keeps the old fit's score for the original model after Python refits it in place."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x": rng.uniform(-1.0, 1.0, 120)})
    y = rng.poisson(np.exp(0.6 + 0.7 * X["x"])).astype(float)
    turned = rng.poisson(np.exp(0.6 - 0.7 * X["x"])).astype(float)
    model = SuperGLM(family="poisson", selection_penalty=0, features={"x": Numeric()}).fit(X, y)
    widget = EditorSession.from_model(
        model, train_data=(X, y), validation_data=(X, turned)
    ).widget()
    try:
        first = widget._metrics("deviance", "in_force", dataset="validation")["original"]
        model.fit(X, turned)
        again = widget._metrics("deviance", "in_force", dataset="validation")["original"]
    finally:
        widget.close()
    assert again == pytest.approx(model.metrics(X, turned).deviance, rel=1e-9)
    assert again < first
