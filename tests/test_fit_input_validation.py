from __future__ import annotations

import datetime
import pickle
import sys

import numpy as np
import pandas as pd
import polars as pl
import pytest

from superglm import (
    Categorical,
    Constraint,
    LambdaPolicy,
    Numeric,
    PSpline,
    RandomEffect,
    Spline,
    SuperGLM,
)
from superglm._frame import EagerFrame, as_eager_frame
from superglm.distributions import (
    Binomial,
    Gamma,
    Gaussian,
    NegativeBinomial,
    Poisson,
    Tweedie,
    validate_response,
)
from superglm.model.input_validation import validate_fit_input, validate_x_columns

ENTRYPOINTS = ("fit", "fit_path", "fit_reml")


def _model(*, family="gaussian") -> SuperGLM:
    return SuperGLM(
        family=family,
        selection_penalty=0.0,
        features={"x": Numeric()},
    )


def _call_entrypoint(
    model: SuperGLM,
    entrypoint: str,
    X,
    y,
    *,
    sample_weight=None,
    offset=None,
):
    kwargs = {"sample_weight": sample_weight, "offset": offset}
    if entrypoint == "fit_path":
        return model.fit_path(X, y, n_lambda=2, **kwargs)
    if entrypoint == "fit_reml":
        return model.fit_reml(X, y, max_reml_iter=1, **kwargs)
    return model.fit(X, y, **kwargs)


def _fail_if_feature_builds(*args, **kwargs):
    pytest.fail("feature built before fit input validation")


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("y", np.array([]), "y must be non-empty"),
        ("y", np.array([[0.0], [1.0]]), "y must be one-dimensional"),
        ("y", np.array([0.0, np.nan]), "y must contain only finite"),
        ("y", np.array([0.0, np.inf]), "y must contain only finite"),
        ("y", np.array(["not", "numeric"]), "y must contain only real numeric"),
        (
            "y",
            np.array(["2025-01-01", "2025-01-02"], dtype="datetime64[D]"),
            "y must contain only real numeric",
        ),
        ("y", np.array([10**1000, 1], dtype=object), "y must contain only real numeric"),
        ("y", np.array([0.0]), "y must have length 2"),
        ("y", np.array([0.0 + 1.0j, 1.0]), "y must be real-valued"),
        ("sample_weight", np.array([1.0, -1.0]), "sample_weight must be nonnegative"),
        ("sample_weight", np.array([0.0, 0.0]), "sample_weight must not be all zero"),
        (
            "sample_weight",
            np.array([1.0, np.nan]),
            "sample_weight must contain only finite",
        ),
        (
            "sample_weight",
            np.array([1.0, np.inf]),
            "sample_weight must contain only finite",
        ),
        (
            "sample_weight",
            np.array(["not", "numeric"]),
            "sample_weight must contain only real numeric",
        ),
        (
            "sample_weight",
            np.array([1, 2], dtype="timedelta64[D]"),
            "sample_weight must contain only real numeric",
        ),
        (
            "sample_weight",
            np.array([[1.0], [1.0]]),
            "sample_weight must be one-dimensional",
        ),
        ("sample_weight", np.array([1.0]), "sample_weight must have length 2"),
        (
            "sample_weight",
            np.array([1.0 + 1.0j, 1.0]),
            "sample_weight must be real-valued",
        ),
        ("offset", np.array([0.0, np.inf]), "offset must contain only finite"),
        ("offset", np.array([0.0, np.nan]), "offset must contain only finite"),
        ("offset", np.array(["not", "numeric"]), "offset must contain only real numeric"),
        (
            "offset",
            np.array(["2025-01-01", "2025-01-02"], dtype="datetime64[D]"),
            "offset must contain only real numeric",
        ),
        ("offset", np.array([[0.0], [0.0]]), "offset must be one-dimensional"),
        ("offset", np.array([0.0]), "offset must have length 2"),
        ("offset", np.array([0.0 + 1.0j, 0.0]), "offset must be real-valued"),
    ],
)
def test_fit_entrypoints_validate_vectors_before_feature_build(
    entrypoint: str,
    field: str,
    value,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X = pd.DataFrame({"x": [0.0, 1.0]})
    arguments = {
        "y": np.array([0.0, 1.0]),
        "sample_weight": None,
        "offset": None,
    }
    arguments[field] = value
    monkeypatch.setattr(Numeric, "build", _fail_if_feature_builds)

    with pytest.raises(ValueError, match=message):
        _call_entrypoint(
            _model(),
            entrypoint,
            X,
            arguments["y"],
            sample_weight=arguments["sample_weight"],
            offset=arguments["offset"],
        )


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
@pytest.mark.parametrize(
    ("X", "message"),
    [
        (np.array([[0.0], [1.0]]), "X must be a pandas or eager Polars DataFrame"),
        (pd.DataFrame({"x": []}), "X must be non-empty"),
        (pd.DataFrame(index=[0, 1]), "X is missing required columns.*x"),
        (
            pd.DataFrame(np.ones((2, 2)), columns=["x", "x"]),
            "X columns must be unique",
        ),
        (pd.DataFrame({"z": [0.0, 1.0]}), "X is missing required columns.*x"),
        (
            pd.DataFrame({"x": np.array([0.0 + 1.0j, 1.0])}),
            "X column 'x' must be real-valued",
        ),
        (
            pd.DataFrame({"x": np.array([0.0 + 1.0j, 1.0], dtype=object)}),
            "X column 'x' must be real-valued",
        ),
    ],
)
def test_fit_entrypoints_validate_dataframe_before_feature_build(
    entrypoint: str,
    X,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Numeric, "build", _fail_if_feature_builds)

    with pytest.raises(ValueError, match=message):
        _call_entrypoint(_model(), entrypoint, X, np.array([0.0, 1.0]))


def test_intercept_only_fit_allows_zero_column_dataframe() -> None:
    X = pd.DataFrame(index=pd.RangeIndex(6))
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={},
    )

    model.fit(X, y)

    assert model._dm.shape == (len(X), 0)
    assert model.result.beta.shape == (0,)
    np.testing.assert_allclose(model.predict(X), np.mean(y))


def test_intercept_only_fit_ignores_unused_complex_column() -> None:
    X = pd.DataFrame({"unused": np.arange(6, dtype=float) + 1.0j})
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={},
    )

    model.fit(X, y)

    assert model._dm.shape == (len(X), 0)
    assert model.result.beta.shape == (0,)
    np.testing.assert_allclose(model.predict(X), np.mean(y))


def test_explicit_intercept_only_intent_survives_clone() -> None:
    X = pd.DataFrame({"unused": np.arange(6, dtype=float)})
    y = np.arange(1.0, 7.0)
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={},
    ).clone_unfitted()

    model.fit(X, y)

    assert model._config.features_explicit
    assert model._dm.shape == (len(X), 0)
    np.testing.assert_allclose(model.predict(X), np.mean(y))


def test_clone_preserves_omitted_versus_explicit_empty_feature_configuration() -> None:
    omitted = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
    ).clone_unfitted()
    explicit_empty = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={},
    ).clone_unfitted()

    assert not omitted._config.features_explicit
    assert omitted._config.constructor_kwargs()["features"] is None
    assert explicit_empty._config.features_explicit
    assert explicit_empty._config.constructor_kwargs()["features"] == {}

    X = pd.DataFrame({"unused": [0.0, 1.0]})
    y = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="no features were configured"):
        omitted.fit(X, y)
    explicit_empty.fit(X, y)
    np.testing.assert_allclose(explicit_empty.predict(X), np.mean(y))


@pytest.mark.parametrize("pickle_roundtrip", [False, True], ids=["live-state", "pickle"])
def test_legacy_model_config_without_features_explicit_clones_and_refits(
    pickle_roundtrip: bool,
) -> None:
    X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 20)})
    y = 1.0 + 0.4 * X["x"].to_numpy()
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"x": Numeric()},
    ).fit(X, y)

    object.__delattr__(model._config, "features_explicit")
    del model._features_explicit
    if pickle_roundtrip:
        model = pickle.loads(pickle.dumps(model))

    clone = model.clone_unfitted().fit(X, y)
    model.fit(X, y)

    np.testing.assert_allclose(clone.predict(X), y, atol=1e-12)
    np.testing.assert_allclose(model.predict(X), y, atol=1e-12)
    assert clone._config.features_explicit
    assert model._config.features_explicit


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_omitted_feature_configuration_rejects_nonempty_column_frame(
    entrypoint: str,
) -> None:
    X = pd.DataFrame({"ignored": np.linspace(-1.0, 1.0, 20)})
    y = 1.0 + X["ignored"].to_numpy()
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.1 if entrypoint == "fit_path" else 0.0,
    )

    with pytest.raises(ValueError, match="no features were configured.*features=\\{\\}"):
        _call_entrypoint(model, entrypoint, X, y)


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_fit_entrypoints_reject_nonfinite_numeric_x_before_feature_build(
    entrypoint: str,
    bad_value: float,
    backend: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = {"x": [0.0, bad_value]}
    X = pd.DataFrame(data) if backend == "pandas" else pl.DataFrame(data)
    monkeypatch.setattr(Numeric, "build", _fail_if_feature_builds)

    with pytest.raises(ValueError, match="X column 'x' must contain only finite values"):
        _call_entrypoint(_model(), entrypoint, X, np.array([0.0, 1.0]))


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("storage", ["object", "category"])
def test_fit_entrypoints_reject_nonfinite_numeric_like_pandas_columns(
    entrypoint: str,
    bad_value: float,
    storage: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = pd.Series([0.0, bad_value], dtype=storage)
    X = pd.DataFrame({"x": values})
    monkeypatch.setattr(Numeric, "build", _fail_if_feature_builds)

    with pytest.raises(ValueError, match="X column 'x' must contain only finite values"):
        _call_entrypoint(_model(), entrypoint, X, np.array([0.0, 1.0]))


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_fit_entrypoints_reject_array_valued_cells_before_feature_build(
    entrypoint: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X = pd.DataFrame(
        {
            "x": [
                np.array([0.0, 1.0]),
                np.array([2.0, 3.0]),
            ]
        }
    )
    monkeypatch.setattr(Numeric, "build", _fail_if_feature_builds)

    with pytest.raises(ValueError, match="X column 'x' must contain only scalar values"):
        _call_entrypoint(_model(), entrypoint, X, np.array([0.0, 1.0]))


class _UnhashableStr(str):
    """A `str` that cannot be a level, though pandas still infers the column as `string`."""

    __hash__ = None


class _UnhashableBytes(bytes):
    """A `bytes` that cannot be a level, though pandas still infers the column as `bytes`."""

    __hash__ = None


class _UnhashableDate(datetime.date):
    """A `date` that cannot be a level, though pandas still infers the column as `date`."""

    __hash__ = None


class _UnhashableInt(int):
    """An `int` that cannot be a level. `np.isscalar` calls it a scalar anyway."""

    __hash__ = None


def _object_column(*values) -> pd.DataFrame:
    """Build a one-column frame holding exactly the given objects."""
    column = np.empty(len(values), dtype=object)
    for position, value in enumerate(values):
        column[position] = value
    return pd.DataFrame({"x": column})


@pytest.mark.parametrize(
    "X",
    [
        _object_column("a", ["b"], "c"),
        _object_column("a", {"b": 1}, "c"),
        _object_column("a", {"b"}, "c"),
        _object_column("a", bytearray(b"b"), "c"),
        _object_column(1.0, np.array([2.0]), 3.0),
        _object_column(1, [2], 3),
        _object_column(1, 2.0, np.array([3.0])),
        _object_column(True, [False], True),
        _object_column(b"a", [b"b"], b"c"),
        _object_column(np.nan, ["b"], None),
        _object_column(1.0 + 1.0j, [2.0j], 3.0j),
        _object_column(("a", 1), ("b", [2])),
    ],
)
def test_x_columns_reject_containers_hidden_among_scalars(X: pd.DataFrame) -> None:
    """A container anywhere in an object column is rejected, whatever surrounds it.

    Every case mixes one unhashable value into a column whose other entries are
    scalars of a single type, which is the arrangement a column-wide shortcut
    would be most tempted to wave through. The last case is the one the error
    message names: a tuple of scalars is a legal level, a tuple nesting a list
    is not, and no amount of column-level inference can tell them apart.
    """
    with pytest.raises(ValueError, match="X column 'x' must contain only scalar values"):
        validate_x_columns(as_eager_frame(X), ("x",))


@pytest.mark.parametrize(
    "X",
    [
        _object_column("a", _UnhashableStr("b"), "c"),
        _object_column(_UnhashableStr("a"), _UnhashableStr("b")),
        _object_column(b"a", _UnhashableBytes(b"b")),
        _object_column(datetime.date(2020, 1, 1), _UnhashableDate(2020, 1, 2)),
    ],
)
def test_x_columns_neutralize_scalar_subclasses_that_refuse_to_hash(X: pd.DataFrame) -> None:
    """No unhashable subclass survives validation, however pandas labels it.

    `infer_dtype` classifies by `isinstance`, so each of these columns is
    labelled with a plain scalar type -- `string`, `bytes`, `date` -- while
    holding a subclass that sets `__hash__ = None`. A validator that trusted
    the label would pass them through to feature construction, where they die
    on set insertion with a bare `TypeError` instead of this module's message.

    The contract asserted here is the invariant, not the mechanism: pandas 3
    with pyarrow installed coerces `str` subclasses to plain `str` at
    DataFrame construction, so by the time validation sees such a column the
    unhashable value no longer exists and there is legitimately nothing to
    reject. Either the validator raises this module's message, or every value
    it waves through to feature construction must hash.
    """
    frame = as_eager_frame(X)
    try:
        validate_x_columns(frame, ("x",))
    except ValueError as exc:
        assert "X column 'x' must contain only scalar values" in str(exc)
    else:
        for value in frame.column_array("x"):
            hash(value)


@pytest.mark.parametrize(
    "X",
    [
        _object_column("a", None, "b"),
        _object_column("a", np.nan, "b"),
        _object_column("a", pd.NA, "b"),
        _object_column("a", pd.NaT, "b"),
        _object_column(("a", 1), ("b", 2)),
        _object_column(datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)),
    ],
)
def test_x_columns_accept_hashable_levels_and_missing_markers(X: pd.DataFrame) -> None:
    """Missing markers and tuple levels stay valid.

    The scan this replaced skipped `None` and `pd.NA` before testing anything,
    so the replacement has to hash them rather than skip them. All four missing
    markers are hashable, but that is a fact about them and not an assumption
    worth leaving untested on the path every categorical fit takes.
    """
    validate_x_columns(as_eager_frame(X), ("x",))


def test_x_columns_reject_unhashable_numbers_that_np_isscalar_calls_scalar() -> None:
    """A deliberate widening: `numbers.Number` no longer buys an exemption.

    The scan this replaced skipped anything `np.isscalar` accepted, and that
    includes every registered `numbers.Number` -- so an `int`, `Decimal` or
    `Fraction` subclass with `__hash__ = None` used to pass validation and then
    fail in the encoder. Testing hashability directly closes that, which is a
    strictly narrower accept set and the direction this module should err in.
    """
    X = _object_column(1, _UnhashableInt(2), 3)

    with pytest.raises(ValueError, match="X column 'x' must contain only scalar values"):
        validate_x_columns(as_eager_frame(X), ("x",))


def _python_calls_while_validating(n_rows: int) -> int:
    """Count Python-level calls made while validating one object column of n_rows."""
    frame = as_eager_frame(pd.DataFrame({"x": np.array(["a", "b"] * n_rows, dtype=object)}))
    frame.column_array("x")  # warm any per-frame materialization
    calls = 0

    def _record(_frame, event, _arg) -> None:
        nonlocal calls
        if event == "call":
            calls += 1

    previous = sys.getprofile()
    sys.setprofile(_record)
    try:
        validate_x_columns(frame, ("x",))
    finally:
        sys.setprofile(previous)
    return calls


def test_object_column_validation_runs_no_python_code_per_element() -> None:
    """Validation cost per object column is flat in the number of rows.

    Asserting the shape rather than naming a helper is what keeps this honest:
    any implementation that runs Python bytecode per element fails it however
    that element is examined, and no rename or local import can make it pass
    vacuously. On the power-search path this validator re-walks every
    configured column once per candidate fit, so per-row Python here is
    multiplied by the whole search.
    """
    small = _python_calls_while_validating(50)
    large = _python_calls_while_validating(5_000)

    # Guards the guard: a profiler that recorded nothing would make this vacuous.
    assert small > 0
    assert large == small


@pytest.mark.parametrize("entrypoint", ["fit", "fit_reml"])
def test_a_fit_makes_no_python_string_for_an_arrow_string_row(
    monkeypatch: pytest.MonkeyPatch, entrypoint: str
) -> None:
    """Validation, the design and the fit's digests all read Arrow strings where they lie."""
    x = np.linspace(0.0, 1.0, 60)
    X = pd.DataFrame({"x": x, "c": pd.Series(["a", "b", "c"] * 20, dtype="str")})
    if not isinstance(X["c"].array, pd.arrays.ArrowStringArray):
        pytest.skip("pandas holds these strings without pyarrow")
    extracted, real_extract = [], EagerFrame._extract_column

    def recorded(frame, name):
        extracted.append(name)
        return real_extract(frame, name)

    monkeypatch.setattr(EagerFrame, "_extract_column", recorded)
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"x": Spline(n_knots=4), "c": Categorical()},
    )
    _call_entrypoint(model, entrypoint, X, np.sin(6.0 * x) + 2.0 * (X["c"] == "b"))

    assert set(extracted) == {"x"}


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    ("feature", "message"),
    [(Categorical(), "missing values"), (Numeric(), "convertible to numbers")],
)
def test_an_arrow_string_column_a_term_cannot_read_is_still_refused(feature, message) -> None:
    """Pins the term's existing errors for missing categories and non-numeric strings."""
    X = pd.DataFrame({"x": pd.Series(["a", None, "b", "a"], dtype="str")})

    with pytest.raises(ValueError, match=message):
        SuperGLM(selection_penalty=0.0, features={"x": feature}).fit(X, np.arange(4.0))


def test_hashable_tuple_categorical_levels_fit_and_predict() -> None:
    levels = pd.Series(
        [("low", 1), ("high", 2)] * 20,
        dtype=object,
    )
    X = pd.DataFrame({"group": levels})
    y = np.tile(np.array([1.0, 3.0]), 20)
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"group": Categorical(base="first")},
    ).fit(X, y)

    np.testing.assert_allclose(model.predict(X), y, atol=1e-12)


@pytest.mark.parametrize("spec", [Numeric(), Spline(n_knots=4)])
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_predict_rejects_nonfinite_numeric_x_consistently(
    spec,
    bad_value: float,
    backend: str,
) -> None:
    x = np.linspace(-1.0, 1.0, 40)
    X = pd.DataFrame({"x": x})
    y = 1.0 + 0.4 * x
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"x": spec},
    ).fit(X, y)
    bad_x = x.copy()
    bad_x[5] = bad_value
    X_bad = pd.DataFrame({"x": bad_x}) if backend == "pandas" else pl.DataFrame({"x": bad_x})

    with pytest.raises(ValueError, match="X column 'x' must contain only finite values"):
        model.predict(X_bad)


@pytest.mark.parametrize("spec", [Numeric(), Spline(n_knots=4)])
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("storage", ["object", "category"])
def test_predict_rejects_nonfinite_numeric_like_pandas_columns(
    spec,
    bad_value: float,
    storage: str,
) -> None:
    x = np.linspace(-1.0, 1.0, 40)
    X = pd.DataFrame({"x": x})
    y = 1.0 + 0.4 * x
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"x": spec},
    ).fit(X, y)
    bad_x = x.astype(object)
    bad_x[5] = bad_value
    X_bad = pd.DataFrame({"x": pd.Series(bad_x, dtype=storage)})

    with pytest.raises(ValueError, match="X column 'x' must contain only finite values"):
        model.predict(X_bad)


def test_predict_rejects_numpy_matrix_at_dataframe_boundary() -> None:
    x = np.linspace(-1.0, 1.0, 20)
    X = pd.DataFrame({"x": x})
    model = _model().fit(X, 1.0 + 0.2 * x)

    with pytest.raises(ValueError, match="X must be a pandas or eager Polars DataFrame"):
        model.predict(x.reshape(-1, 1))


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_discretization_impact_reports_missing_x_columns_as_valueerror(backend: str) -> None:
    x = np.linspace(-1.0, 1.0, 40)
    y = 1.0 + 0.4 * x
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"x": PSpline(n_knots=6)},
    ).fit(pd.DataFrame({"x": x}), y)
    wrong_columns = (
        pd.DataFrame({"other": x}) if backend == "pandas" else pl.DataFrame({"other": x})
    )

    with pytest.raises(ValueError, match=r"X is missing required columns.*'x'"):
        model.discretization_impact(wrong_columns, y)


@pytest.mark.parametrize(
    ("offset", "message"),
    [
        (np.array([0.0, np.nan]), "offset must contain only finite values"),
        (np.array([0.0, np.inf]), "offset must contain only finite values"),
        (np.array([0.0, -np.inf]), "offset must contain only finite values"),
        (np.array([0.0]), "offset must have length 2, got 1"),
        (np.array(0.0), "offset must be one-dimensional"),
        (np.zeros((2, 1)), "offset must be one-dimensional"),
        (np.array([0.0 + 1.0j, 0.0]), "offset must be real-valued"),
    ],
)
def test_predict_validates_offset_before_broadcasting(offset, message) -> None:
    X = pd.DataFrame({"x": [0.0, 1.0]})
    model = _model().fit(X, np.array([1.0, 2.0]))

    with pytest.raises(ValueError, match=message):
        model.predict(X, offset=offset)


@pytest.mark.parametrize(
    "label",
    [0, 0.0, False, "", None, ("numeric", "column")],
    ids=["int-zero", "float-zero", "false", "empty-string", "none", "tuple"],
)
def test_hashable_numeric_column_label_fits_clones_and_predicts(label) -> None:
    x = np.linspace(-1.0, 1.0, 40)
    X = pd.DataFrame({label: x})
    y = 2.0 + 0.5 * x
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={label: Numeric()},
    ).fit(X, y)

    assert model._groups[0].feature_name == label
    np.testing.assert_allclose(model.predict(X), y, atol=1e-12)
    assert "Intercept" in str(model.summary())
    payload = model.plot_data(label, ci=None, show_density=False)
    assert payload["terms"][0]["name"] == label
    assert model.plot(label, ci=None, show_density=False) is not None
    clone = model.clone_unfitted().fit(X, y)
    assert clone._groups[0].feature_name == label
    np.testing.assert_allclose(clone.predict(X), y, atol=1e-12)


@pytest.mark.parametrize(
    "label",
    [0, 0.0, False, "", None, ("numeric", "column")],
    ids=["int-zero", "float-zero", "false", "empty-string", "none", "tuple"],
)
def test_hashable_numeric_column_label_auto_detects_and_predicts(label) -> None:
    x = np.linspace(-1.0, 1.0, 40)
    X = pd.DataFrame({label: x})
    y = 2.0 + 0.5 * x
    with pytest.warns(FutureWarning, match="auto-detection is deprecated"):
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            splines=[],
        )

    model.fit(X, y)

    assert model._feature_order == [label]
    assert model._groups[0].feature_name == label
    np.testing.assert_allclose(model.predict(X), y, atol=1e-12)


def test_omitted_plot_terms_and_explicit_none_label_are_distinct() -> None:
    columns = pd.Index([None, "z"], dtype=object)
    X = pd.DataFrame(
        np.column_stack(
            [
                np.linspace(-1.0, 1.0, 40),
                np.linspace(1.0, -1.0, 40),
            ]
        ),
        columns=columns,
    )
    y = 1.0 + 0.2 * X.iloc[:, 0].to_numpy() - 0.3 * X.iloc[:, 1].to_numpy()
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={None: Numeric(), "z": Numeric()},
    ).fit(X, y)

    all_terms = model.plot_data(ci=None, show_density=False)
    none_term = model.plot_data(None, ci=None, show_density=False)

    assert [term["name"] for term in all_terms["terms"]] == [None, "z"]
    assert [term["name"] for term in none_term["terms"]] == [None]
    assert model.plot(ci=None, show_density=False) is not None
    assert model.plot(None, ci=None, show_density=False) is not None


@pytest.mark.parametrize("label", [0, None], ids=["zero", "none"])
def test_fixed_shape_constrained_lambda_uses_falsey_feature_label(label) -> None:
    x = np.linspace(0.0, 1.0, 80)
    X = pd.DataFrame({label: x})
    y = x**2
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={
            label: PSpline(
                n_knots=6,
                constraint=Constraint.fit.increasing,
                lambda_policy=LambdaPolicy.fixed(1.7),
            )
        },
    ).fit_reml(X, y)
    group = next(group for group in model._groups if group.feature_name == label)

    assert model._reml_lambdas[f"{group.name}:wiggle"] == pytest.approx(1.7)


@pytest.mark.parametrize("label", [0, None], ids=["zero", "none"])
def test_random_effect_reporting_uses_falsey_feature_label(label) -> None:
    levels = np.repeat(np.array(["a", "b", "c"], dtype=object), 20)
    X = pd.DataFrame({label: levels})
    y = np.repeat(np.array([-0.5, 0.0, 0.5]), 20)
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={
            label: RandomEffect(lambda_policy=LambdaPolicy.fixed(1.2)),
        },
    ).fit_reml(X, y)

    report = model.random_effects(label)

    assert len(report.table) == 3
    assert set(report.table["level"]) == {"a", "b", "c"}


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_auto_detect_validates_complex_additional_column_before_build(
    entrypoint: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        splines=["s"],
    )
    X = pd.DataFrame(
        {
            "s": [0.0, 1.0],
            "z": np.array([0.0 + 1.0j, 1.0]),
        }
    )
    monkeypatch.setattr(Numeric, "build", _fail_if_feature_builds)

    with pytest.raises(ValueError, match="X column 'z' must be real-valued"):
        _call_entrypoint(model, entrypoint, X, np.array([0.0, 1.0]))


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_auto_detect_refit_validates_new_complex_column_from_constructor_intent(
    entrypoint: str,
) -> None:
    x = np.linspace(-1.0, 1.0, 40)
    X = pd.DataFrame({"x": x})
    y = 0.5 + 0.3 * x
    model = SuperGLM(family="gaussian", selection_penalty=0.0, splines=[]).fit(X, y)
    result_before = model.result
    revision_before = model._fit_revision
    config_before = model._config
    specs_before = model._specs
    prediction_before = model.predict(X)

    X_bad = X.copy()
    X_bad["new_complex"] = np.linspace(0.0, 1.0, len(X)) + 1.0j

    with pytest.raises(ValueError, match="X column 'new_complex' must be real-valued"):
        _call_entrypoint(model, entrypoint, X_bad, y)

    assert model.result is result_before
    assert model._fit_revision == revision_before
    assert model._config is config_before
    assert model._specs is specs_before
    np.testing.assert_array_equal(model.predict(X), prediction_before)


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
@pytest.mark.parametrize(
    ("family", "y", "message"),
    [
        (Binomial(), np.array([0.0, 0.5]), "Binomial family requires y in"),
        (Poisson(), np.array([0.0, -1.0]), "Poisson family requires nonnegative y"),
        (
            NegativeBinomial(theta=2.0),
            np.array([0.0, -1.0]),
            "NegativeBinomial family requires nonnegative y",
        ),
        (Gamma(), np.array([1.0, 0.0]), "Gamma family requires strictly positive y"),
        (Tweedie(p=1.5), np.array([0.0, -1.0]), "Tweedie family requires nonnegative y"),
    ],
)
def test_fit_entrypoints_validate_response_domain_before_feature_build(
    entrypoint: str,
    family,
    y: np.ndarray,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Numeric, "build", _fail_if_feature_builds)

    with pytest.raises(ValueError, match=message):
        _call_entrypoint(
            _model(family=family),
            entrypoint,
            pd.DataFrame({"x": [0.0, 1.0]}),
            y,
        )


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
@pytest.mark.parametrize(
    "weights",
    [
        np.array([1.0, 0.0]),
        np.array([1.0, -1.0]),
        np.array([0.0, 0.0]),
        np.array([10**1000, 1], dtype=object),
        np.array(["2025-01-01", "2025-01-02"], dtype="datetime64[D]"),
        np.array([1, 2], dtype="timedelta64[D]"),
    ],
)
def test_tweedie_entrypoints_require_strictly_positive_weights_before_build(
    entrypoint: str,
    weights: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Numeric, "build", _fail_if_feature_builds)

    with pytest.raises(ValueError, match="weights must be finite and strictly positive"):
        _call_entrypoint(
            _model(family=Tweedie(p=1.5)),
            entrypoint,
            pd.DataFrame({"x": [0.0, 1.0]}),
            np.array([0.0, 1.0]),
            sample_weight=weights,
        )


class HookedGaussian(Gaussian):
    def validate_response(self, y: np.ndarray) -> None:
        if np.any(y == 42.0):
            raise ValueError("custom response rule rejected 42")


class AliasHookGaussian(Gaussian):
    validate_response = staticmethod(validate_response)


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_custom_distribution_response_hook_runs_before_feature_build(
    entrypoint: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Numeric, "build", _fail_if_feature_builds)

    with pytest.raises(ValueError, match="custom response rule rejected 42"):
        _call_entrypoint(
            _model(family=HookedGaussian()),
            entrypoint,
            pd.DataFrame({"x": [0.0, 1.0]}),
            np.array([1.0, 42.0]),
        )


def test_module_validate_response_alias_is_not_called_recursively() -> None:
    validate_response(np.array([0.0, 1.0]), AliasHookGaussian())


@pytest.mark.parametrize(
    ("family", "valid_y"),
    [
        (Binomial(), np.array([0.0, 1.0])),
        (Poisson(), np.array([0.0, 1.5])),
        (NegativeBinomial(theta=2.0), np.array([0.0, 1.5])),
        (Gamma(), np.array([np.finfo(float).tiny, 1.0])),
        (Tweedie(p=1.5), np.array([0.0, 1.5])),
        (Gaussian(), np.array([-1.0, 1.0])),
    ],
)
def test_validate_response_accepts_documented_domain_boundaries(family, valid_y) -> None:
    validate_response(valid_y, family)


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_prevalidation_failure_preserves_previous_fit(
    entrypoint: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 20)})
    y = 0.5 + 0.3 * X["x"].to_numpy()
    model = _model()
    model.fit(X, y)
    result_before = model.result
    prediction_before = model.predict(X)
    state_before = model.__dict__.copy()
    monkeypatch.setattr(Numeric, "build", _fail_if_feature_builds)

    with pytest.raises(ValueError, match="y must contain only finite"):
        _call_entrypoint(model, entrypoint, X, np.full(len(X), np.nan))

    assert model.result is result_before
    assert model.__dict__.keys() == state_before.keys()
    assert all(model.__dict__[name] is value for name, value in state_before.items())
    np.testing.assert_array_equal(model.predict(X), prediction_before)


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_failed_first_fit_does_not_trigger_auto_detection(entrypoint: str) -> None:
    model = SuperGLM(family="gaussian", selection_penalty=0.0, splines=[])
    state_before = model.__dict__.copy()

    with pytest.raises(ValueError, match="y must contain only finite"):
        _call_entrypoint(
            model,
            entrypoint,
            pd.DataFrame({"x": [0.0, 1.0]}),
            np.array([0.0, np.nan]),
        )

    assert model.__dict__.keys() == state_before.keys()
    assert all(model.__dict__[name] is value for name, value in state_before.items())


def test_fit_path_auto_detects_valid_shorthand_configuration() -> None:
    X = pd.DataFrame({"x": np.linspace(-1.0, 1.0, 30)})
    y = 0.5 + 0.3 * X["x"].to_numpy()
    model = SuperGLM(family="gaussian", selection_penalty=0.1, splines=[])

    result = model.fit_path(X, y, n_lambda=2)

    assert "x" in model._specs
    assert result.coef_path.shape[0] == 2


def test_validate_fit_input_returns_float64_vectors_without_mutating_callers() -> None:
    X = pd.DataFrame({"x": [0, 1]})
    y = np.array([0, 1], dtype=np.int32)
    weights = np.array([1, 2], dtype=np.int32)
    offset = np.array([0, 1], dtype=np.int32)

    validated = validate_fit_input(
        X,
        y,
        weights,
        offset,
        family=Gaussian(),
        required_columns=("x",),
        weight_semantics="prior",
    )

    assert validated.X.native is X
    assert validated.X.backend == "pandas"
    assert validated.y.dtype == np.float64
    assert validated.sample_weight.dtype == np.float64
    assert validated.offset is not None and validated.offset.dtype == np.float64
    np.testing.assert_array_equal(y, [0, 1])
    np.testing.assert_array_equal(weights, [1, 2])
    np.testing.assert_array_equal(offset, [0, 1])


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_fit_entrypoints_accept_eager_polars_before_feature_build(entrypoint: str) -> None:
    X = pl.DataFrame({"x": np.linspace(-1.0, 1.0, 30)})
    y = 0.5 + 0.3 * X["x"].to_numpy()
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.1 if entrypoint == "fit_path" else 0.0,
        features={"x": Numeric()},
    )

    result = _call_entrypoint(model, entrypoint, X, y)

    assert result is not None
    assert model.result.converged


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_fit_entrypoints_reject_lazy_polars_before_feature_build(
    entrypoint: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X = pl.DataFrame({"x": [0.0, 1.0]}).lazy()
    monkeypatch.setattr(Numeric, "build", _fail_if_feature_builds)

    with pytest.raises(ValueError, match="eager.*collect"):
        _call_entrypoint(_model(), entrypoint, X, np.array([0.0, 1.0]))


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_fit_entrypoints_reject_missing_polars_columns_before_feature_build(
    entrypoint: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X = pl.DataFrame({"z": [0.0, 1.0]})
    monkeypatch.setattr(Numeric, "build", _fail_if_feature_builds)

    with pytest.raises(ValueError, match="X is missing required columns.*x"):
        _call_entrypoint(_model(), entrypoint, X, np.array([0.0, 1.0]))


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_fit_entrypoints_reject_polars_row_count_mismatch_before_feature_build(
    entrypoint: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X = pl.DataFrame({"x": [0.0, 1.0]})
    monkeypatch.setattr(Numeric, "build", _fail_if_feature_builds)

    with pytest.raises(ValueError, match="y must have length 2"):
        _call_entrypoint(_model(), entrypoint, X, np.array([0.0]))


@pytest.mark.parametrize(
    "X",
    [
        pd.DataFrame({"when": pd.date_range("2026-01-01", periods=3)}),
        pl.DataFrame({"when": pl.date_range(pl.date(2026, 1, 1), pl.date(2026, 1, 3), eager=True)}),
    ],
)
def test_auto_detection_rejects_unsupported_logical_dtype(X) -> None:
    model = SuperGLM(family="gaussian", selection_penalty=0.0, splines=[])

    with pytest.raises(ValueError, match="column 'when'.*unsupported.*[Dd]ate"):
        model.fit(X, np.array([1.0, 2.0, 3.0]))


def test_validate_fit_input_retains_the_native_frame_behind_the_adapter() -> None:
    X = pl.DataFrame({"x": [0.0, 1.0]})

    validated = validate_fit_input(
        X,
        np.array([0.0, 1.0]),
        None,
        None,
        family=Gaussian(),
        required_columns=("x",),
        weight_semantics="frequency",
    )

    assert validated.X.native is X
    assert validated.X.backend == "polars"


def test_intercept_only_fit_accepts_polars_with_unused_columns() -> None:
    X = pl.DataFrame({"unused": np.arange(6)})
    y = np.arange(1.0, 7.0)
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={},
    )

    model.fit(X, y)

    assert model._dm.shape == (len(X), 0)
    assert model.result.beta.shape == (0,)
