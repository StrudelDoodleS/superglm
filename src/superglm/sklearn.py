"""sklearn-compatible wrappers for SuperGLM.

Two wrappers are provided:

- ``SuperGLMRegressor`` — count / continuous regression (Poisson, Gamma, …).
  Rejects ``family="binomial"``; use the classifier for that.
- ``SuperGLMClassifier`` — binary classification (Binomial)

Both accept **pandas DataFrame**, **eager Polars DataFrame**, or **ndarray** input:

- **DataFrame mode** (preferred): feature types are auto-detected from dtype.
  Object/category columns become ``Categorical``, columns in
  ``spline_features`` become ``PSpline``, everything else becomes
  ``Numeric``.
- **ndarray mode**: pass ``feature_names`` for readable column names
  (otherwise synthetic ``x0, x1, …`` names are generated).  Categoricals
  are *not* inferred from values — specify ``categorical_features``
  explicitly.  Unspecified columns default to ``Numeric``.

**Penalty default**: ``penalty=None`` and ``selection_penalty=None`` mean no
feature-selection penalty. Set ``selection_penalty="auto"`` for explicit
calibration, or use a positive value for a fixed strength; either setting
auto-upgrades a missing penalty to ``"group_lasso"``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.spatial
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from superglm._frame import (
    EagerFrame,
    FrameLike,
    _is_polars_lazy_frame,
    _is_recognized_dataframe,
    as_eager_frame,
    is_supported_eager_frame,
)
from superglm._warn import quiet_warnings
from superglm.distributions import Distribution
from superglm.model import SuperGLM
from superglm.offset_input import OFFSET
from superglm.penalties.base import Penalty
from superglm.terms import TermInput, normalize_terms

# ── Family validation ─────────────────────────────────────────────

_REGRESSOR_FAMILIES = frozenset({"poisson", "gaussian", "gamma"})


def _validate_regressor_family(family) -> None:
    """Raise if *family* is not a valid regression family."""
    from superglm.distributions import (
        Binomial,
        Distribution,
        Gamma,
        Gaussian,
        NegativeBinomial,
        Poisson,
        Tweedie,
    )

    if isinstance(family, Distribution):
        if isinstance(family, Binomial):
            raise ValueError(
                "Binomial family is not supported in SuperGLMRegressor; "
                "use SuperGLMClassifier instead."
            )
        if isinstance(family, Poisson | Gaussian | Gamma | NegativeBinomial | Tweedie):
            return
        raise ValueError(
            f"Unknown distribution type {type(family).__name__} for SuperGLMRegressor."
        )
    # String path
    if family == "binomial":
        raise ValueError(
            "family='binomial' is not supported in SuperGLMRegressor; "
            "use SuperGLMClassifier instead."
        )
    if family not in _REGRESSOR_FAMILIES:
        allowed = ", ".join(sorted(_REGRESSOR_FAMILIES))
        raise ValueError(
            f"Unknown family '{family}' for SuperGLMRegressor. "
            f"String families: {allowed}. "
            f"For parameterized families use families.tweedie(p=...) or families.nb2(theta=...)."
        )


# ── Input normalisation helpers ───────────────────────────────────


def _normalize_X(
    X,
    *,
    feature_names: list[str] | None,
    resolved_columns: list[str] | None,
    fitting: bool,
) -> tuple[FrameLike, list[str], bool]:
    """Normalize *X* to a native eager frame.

    Returns ``(frame, column_names, synthetic_names)``.
    *synthetic_names* is True when column names were auto-generated.
    """
    frame = as_eager_frame(X) if isinstance(X, pd.DataFrame) else None
    if frame is None and not isinstance(X, np.ndarray):
        # Preserve the established ndarray/sparse route without paying native
        # dataframe dispatch on every sklearn fit and prediction.
        import scipy.sparse

        if scipy.sparse.issparse(X):
            X = X.toarray()
        elif _is_polars_lazy_frame(X):
            as_eager_frame(X)  # raises with explicit collection guidance
        elif not isinstance(X, np.ndarray):
            if is_supported_eager_frame(X):
                frame = as_eager_frame(X)
            elif _is_recognized_dataframe(X):
                as_eager_frame(X)  # rejects unsupported dataframe backends

    if frame is not None:
        if fitting and frame.backend == "pandas":
            native = cast(pd.DataFrame, frame.native).copy()
            frame = as_eager_frame(native)
        columns = cast(list[str], list(frame.columns))
        return frame.native, columns, False

    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    if fitting:
        if feature_names is not None:
            if len(feature_names) != arr.shape[1]:
                raise ValueError(
                    f"feature_names has {len(feature_names)} entries "
                    f"but X has {arr.shape[1]} columns."
                )
            cols = list(feature_names)
            synthetic = False
        else:
            cols = [f"x{i}" for i in range(arr.shape[1])]
            synthetic = True
    else:
        cols = cast(list[str], resolved_columns)
        if arr.shape[1] != len(cols):
            raise ValueError(f"X has {arr.shape[1]} columns but model was fit with {len(cols)}.")
        synthetic = False

    return pd.DataFrame(arr, columns=cols), cols, synthetic


def _resolve_refs(
    refs: list[str | int] | None,
    columns: list[str],
    synthetic: bool,
    param_name: str,
) -> list[str] | None:
    """Resolve string / integer feature references to column names."""
    if refs is None:
        return None
    resolved: list[str] = []
    for ref in refs:
        if isinstance(ref, int | np.integer):
            if ref < 0 or ref >= len(columns):
                raise IndexError(
                    f"{param_name}: index {ref} out of range for {len(columns)} columns."
                )
            resolved.append(columns[int(ref)])
        elif isinstance(ref, str):
            if ref not in columns:
                if synthetic:
                    raise ValueError(
                        f"{param_name}: string ref '{ref}' used with "
                        f"ndarray input.  Pass feature_names or use "
                        f"integer indices."
                    )
                raise ValueError(f"{param_name}: '{ref}' not found in columns.")
            resolved.append(ref)
        else:
            raise TypeError(f"{param_name}: expected str or int, got {type(ref).__name__}")
    return resolved


def _resolve_offset(
    offset_param,
    X: EagerFrame,
    columns: list[str],
    synthetic: bool,
    *,
    fitting: bool,
    stored_cols: list[str] | None = None,
) -> tuple[NDArray | None, list[str]]:
    """Extract offset array and resolved column names."""
    if not fitting:
        if not stored_cols:
            return None, []
        resolved = list(stored_cols)
    else:
        if offset_param is None:
            return None, []
        if isinstance(offset_param, str | int | np.integer):
            raw_refs = [offset_param]
        else:
            raw_refs = list(offset_param)
        resolved = cast(list[str], _resolve_refs(raw_refs, columns, synthetic, "offset"))

    missing = [c for c in resolved if c not in X.columns]
    if missing:
        raise ValueError(f"Offset column(s) not found in X: {missing}")

    arr = np.zeros(len(X), dtype=np.float64)
    for c in resolved:
        arr += X.column_array(c, dtype=np.float64)
    return arr, resolved


_SHORTHAND_TUNING_DEFAULTS = {"n_knots": 10, "degree": 3, "categorical_base": "most_exposed"}


def _validate_wrapper_feature_config(
    features,
    *,
    spline_features,
    categorical_features,
    numeric_features,
    n_knots,
    degree,
    categorical_base,
    terms=None,
) -> None:
    """Raise if ``features`` or ``terms`` is mixed with shorthand wrapper arguments."""
    if isinstance(features, list | tuple):
        raise TypeError(
            "features= takes a {column: spec} mapping. Pass a list of term "
            "declarations such as [s('age'), cat('region')] as terms=[...]."
        )
    if terms is not None and features is not None:
        raise ValueError("Pass either features=... or terms=[...], not both.")
    if terms is not None:
        argument, spec_owner = "terms=[...]", "terms"
    elif features is not None:
        argument, spec_owner = "features=...", "feature specs"
    else:
        return

    # Check shorthand feature lists
    set_lists = []
    if spline_features is not None:
        set_lists.append("spline_features")
    if categorical_features is not None:
        set_lists.append("categorical_features")
    if numeric_features is not None:
        set_lists.append("numeric_features")

    if set_lists:
        raise ValueError(
            f"Pass either {argument} or the wrapper shorthand feature "
            f"arguments ({', '.join(set_lists)}), not both."
        )

    # Check shorthand tuning params that differ from defaults
    changed = []
    if n_knots != _SHORTHAND_TUNING_DEFAULTS["n_knots"]:
        changed.append(f"n_knots={n_knots!r}")
    if degree != _SHORTHAND_TUNING_DEFAULTS["degree"]:
        changed.append(f"degree={degree!r}")
    if categorical_base != _SHORTHAND_TUNING_DEFAULTS["categorical_base"]:
        changed.append(f"categorical_base={categorical_base!r}")

    if changed:
        raise ValueError(
            f"Pass either {argument} or the wrapper shorthand feature "
            f"arguments ({', '.join(changed)}), not both. "
            f"With {argument}, configure spline/categorical options "
            f"directly on the {spec_owner}."
        )


def _resolve_native_feature_cols(
    features: dict,
    columns: list[str],
    offset_cols: list[str],
    synthetic: bool,
    argument: str = "features",
) -> list[str]:
    """Validate and return feature columns for the native ``features=`` path.

    Checks that every key in *features* exists in *columns* (after
    excluding offset columns) and returns the keys in their original
    dict order. ``argument`` names the constructor argument in errors.
    """
    available = set(columns) - set(offset_cols)
    missing = [k for k in features if k not in available]
    if missing:
        if synthetic:
            raise ValueError(
                f"{argument}= keys {missing} not found in columns. "
                f"X is an ndarray with auto-generated column names "
                f"({', '.join(columns[:3])}, …). Pass feature_names= "
                f"so column names match the {argument}= keys, or use "
                f"the synthetic names (x0, x1, …) as keys."
            )
        raise ValueError(
            f"{argument}= keys {missing} not found in X columns. "
            f"Available (non-offset) columns: "
            f"{sorted(available, key=repr)}."
        )
    return list(features.keys())


def _caller_columns(read: dict, offset_cols: list[str], argument: str) -> dict:
    """``read`` without :data:`~superglm.OFFSET`, the column the model builds from its offset.

    A smooth of the model's own offset reads the offset the wrapper resolves
    from ``offset=``, so a wrapper without one is refused.
    """
    if OFFSET not in read:
        return read
    if not offset_cols:
        raise ValueError(
            f"{argument}= has a term on the model's own offset ({OFFSET!r}), which reads the "
            'offset; name the offset column with offset=, as in offset="log_exposure"'
        )
    return {name: value for name, value in read.items() if name != OFFSET}


def _resolve_wrapper_penalty(
    penalty,
    selection_penalty,
    spline_penalty,
):
    """Select the wrapper's implicit penalty type without resolving strength.

    Strength normalization and validation belong to the shared core boundary.
    """
    if penalty is None:
        if isinstance(selection_penalty, str) and selection_penalty == "auto":
            penalty = "group_lasso"
        elif isinstance(selection_penalty, Real) and selection_penalty > 0:
            penalty = "group_lasso"

    return penalty, selection_penalty, spline_penalty


def _build_features_or_splines(
    feature_cols: list[str],
    spline_names: list[str] | None,
    categorical_names: list[str] | None,
    numeric_names: list[str] | None,
    n_knots: int | list[int],
    degree: int,
    cat_base: str,
    *,
    force_explicit: bool,
    X_frame: EagerFrame | None = None,
) -> tuple[dict | None, list[str] | None]:
    """Build an explicit ``features`` dict or fall back to auto-detect.

    Returns ``(features_dict, splines_list)``.  Exactly one is non-None.
    When *force_explicit* is True (ndarray input or user provided explicit
    ``categorical_features`` / ``numeric_features``), all columns are
    mapped to feature specs.  Unspecified columns in DataFrame mode are
    auto-detected from dtype; in ndarray mode they default to Numeric.
    """
    from superglm.features.categorical import Categorical
    from superglm.features.numeric import Numeric
    from superglm.features.spline import PSpline

    spline_list = spline_names or []
    cat_list = categorical_names or []
    num_list = numeric_names or []

    if not force_explicit:
        # DataFrame auto-detect mode
        return None, spline_list or None

    # Explicit mode ─ build full features dict
    specified = set(spline_list) | set(cat_list) | set(num_list)
    unspecified = [c for c in feature_cols if c not in specified]

    # Resolve n_knots
    if isinstance(n_knots, int):
        nk_list = [n_knots] * len(spline_list)
    else:
        nk_list = list(n_knots)
        if len(nk_list) != len(spline_list):
            raise ValueError(
                f"n_knots has length {len(nk_list)} but "
                f"spline_features has length {len(spline_list)}."
            )

    features: dict = {}
    for i, name in enumerate(spline_list):
        features[name] = PSpline(n_knots=nk_list[i], degree=degree)
    for name in cat_list:
        features[name] = Categorical(base=cat_base)
    for name in num_list:
        features[name] = Numeric()

    # Unspecified columns: auto-detect from dtype when DataFrame is
    # available, otherwise default to Numeric (ndarray mode).
    for name in unspecified:
        if X_frame is not None and X_frame.column_kind(name) == "categorical":
            features[name] = Categorical(base=cat_base)
        else:
            features[name] = Numeric()

    return features, None


def _select_feature_frame(X: EagerFrame, feature_cols: list[str]) -> FrameLike:
    """Select model features without losing rows for an intercept-only model."""
    if not feature_cols:
        return X.native
    return X.select_native(tuple(feature_cols))


# ── Shared fit / predict helpers ─────────────────────────────────


# Each ``smoothing=`` value and the SuperGLM method it fits with.
_SMOOTHING_METHODS = {"fixed": "fit", "reml": "fit_reml"}


@dataclass(frozen=True)
class _FittedWrapper:
    """Validated fit state ready for atomic installation on an sklearn wrapper."""

    model: SuperGLM
    resolved_columns: list[str]
    synthetic_names: bool
    offset_cols: list[str]
    n_features_in: int
    feature_names_in: NDArray
    intercept: float
    coef: NDArray


def _build_feature_types(model: SuperGLM) -> dict[str, str]:
    """Build backward-compatible feature type descriptions from a fitted model."""
    from superglm.features.spline import _SplineBase

    feature_types: dict[str, str] = {}
    for name in model._feature_order:
        spec = model._specs[name]
        if isinstance(spec, _SplineBase):
            cls_name = type(spec).__name__
            feature_types[name] = f"{cls_name}(n_knots={spec.n_knots}, degree={spec.degree})"
        elif type(spec).__name__ == "Categorical":
            feature_types[name] = f"Categorical(base={spec.base})"
        else:
            feature_types[name] = "Numeric()"
    return feature_types


def _publish_fit(wrapper, fitted: _FittedWrapper) -> None:
    """Install all shared fitted attributes on *wrapper* together."""
    wrapper._resolved_columns_ = fitted.resolved_columns
    wrapper._synthetic_names_ = fitted.synthetic_names
    wrapper._offset_cols_ = fitted.offset_cols
    wrapper._model = fitted.model
    wrapper.n_features_in_ = fitted.n_features_in
    wrapper.feature_names_in_ = fitted.feature_names_in
    wrapper.intercept_ = fitted.intercept
    wrapper.coef_ = fitted.coef


def _fit_common(
    wrapper,
    X,
    y: NDArray,
    sample_weight: NDArray | None,
    *,
    family: str | Distribution,
) -> _FittedWrapper:
    """Validate inputs, fit a fresh SuperGLM and return its state without mutating *wrapper*."""
    # ── Validate feature config ──────────────────────────────
    _validate_wrapper_feature_config(
        wrapper.features,
        spline_features=wrapper.spline_features,
        categorical_features=wrapper.categorical_features,
        numeric_features=wrapper.numeric_features,
        n_knots=wrapper.n_knots,
        degree=wrapper.degree,
        categorical_base=wrapper.categorical_base,
        terms=wrapper.terms,
    )

    # ── Normalise inputs ──────────────────────────────────────
    # ndarray is the established sklearn fast path.  Do not make it pay even
    # the optional-backend probe used to distinguish native named frames.
    input_is_named_frame = isinstance(X, pd.DataFrame) or (
        not isinstance(X, np.ndarray) and is_supported_eager_frame(X)
    )
    X_native, columns, synthetic = _normalize_X(
        X,
        feature_names=wrapper.feature_names,
        resolved_columns=None,
        fitting=True,
    )
    X_frame = as_eager_frame(X_native)

    y = np.asarray(y, dtype=np.float64)

    # Resolve offset
    offset_array, offset_cols = _resolve_offset(
        wrapper.offset,
        X_frame,
        columns,
        synthetic,
        fitting=True,
    )

    # Resolve penalty
    penalty, resolved_sel, resolved_spl = _resolve_wrapper_penalty(
        wrapper.penalty,
        wrapper.selection_penalty,
        wrapper.spline_penalty,
    )

    model_kwargs: dict[str, Any]
    if wrapper.terms is not None:
        # ── Native terms= path ───────────────────────────────
        # The model reads the declared main-term columns and every interaction
        # parent, which is one of them except a factor smooth's, read on its own.
        normalized = normalize_terms(wrapper.terms)
        read = dict.fromkeys(normalized.features)
        for spec in normalized.interaction_specs.values():
            read.update(dict.fromkeys(spec.parent_names))
        feature_cols = _resolve_native_feature_cols(
            _caller_columns(read, offset_cols, "terms"),
            columns,
            offset_cols,
            synthetic,
            argument="terms",
        )
        model_kwargs = dict(
            family=family,
            penalty=penalty,
            selection_penalty=resolved_sel,
            spline_penalty=resolved_spl,
            terms=wrapper.terms,
            weight_semantics=wrapper.weight_semantics,
        )
    elif wrapper.features is not None:
        # ── Native features= path ────────────────────────────
        feature_cols = _resolve_native_feature_cols(
            _caller_columns(dict.fromkeys(wrapper.features), offset_cols, "features"),
            columns,
            offset_cols,
            synthetic,
        )

        model_kwargs = dict(
            family=family,
            penalty=penalty,
            selection_penalty=resolved_sel,
            spline_penalty=resolved_spl,
            features=wrapper.features,
            weight_semantics=wrapper.weight_semantics,
        )
    else:
        # ── Shorthand wrapper path ────────────────────────────
        feature_cols = [c for c in columns if c not in offset_cols]

        spline_names = _resolve_refs(
            wrapper.spline_features,
            columns,
            synthetic,
            "spline_features",
        )
        cat_names = _resolve_refs(
            wrapper.categorical_features,
            columns,
            synthetic,
            "categorical_features",
        )
        num_names = _resolve_refs(
            wrapper.numeric_features,
            columns,
            synthetic,
            "numeric_features",
        )

        # Categorical base fallback
        cat_base = wrapper.categorical_base
        if cat_base == "most_exposed" and sample_weight is None:
            cat_base = "first"

        # Build features dict or use auto-detect
        force_explicit = synthetic or (
            wrapper.categorical_features is not None or wrapper.numeric_features is not None
        )
        features_dict, splines_list = _build_features_or_splines(
            feature_cols,
            spline_names,
            cat_names,
            num_names,
            wrapper.n_knots,
            wrapper.degree,
            cat_base,
            force_explicit=force_explicit,
            X_frame=X_frame if input_is_named_frame else None,
        )

        model_kwargs = dict(
            family=family,
            penalty=penalty,
            selection_penalty=resolved_sel,
            spline_penalty=resolved_spl,
            n_knots=wrapper.n_knots,
            degree=wrapper.degree,
            categorical_base=cat_base,
            weight_semantics=wrapper.weight_semantics,
        )
        if not feature_cols:
            # Every column is the offset: an intercept-only model.
            model_kwargs["features"] = {}
        elif features_dict is not None:
            model_kwargs["features"] = features_dict
        else:
            model_kwargs["splines"] = splines_list or []

    if wrapper.smoothing not in _SMOOTHING_METHODS:
        raise ValueError(
            f"smoothing must be one of {tuple(_SMOOTHING_METHODS)}, got {wrapper.smoothing!r}"
        )
    # The deprecation warning targets callers passing ``splines=`` directly, not ``spline_features``.
    with quiet_warnings(FutureWarning, "`splines=` auto-detection is deprecated"):
        model = SuperGLM(**model_kwargs)
    getattr(model, _SMOOTHING_METHODS[wrapper.smoothing])(
        _select_feature_frame(X_frame, feature_cols),
        y,
        sample_weight=sample_weight,
        offset=offset_array,
    )

    # Return the complete fitted bundle; callers compute any subclass-specific
    # metadata before calling _publish_fit so a failed fit never mutates wrapper.
    # A 1-D object array keeps each label as it is: np.array would turn [0, "z"]
    # into strings and unpack a tuple label into a second dimension.
    feature_names_in = np.fromiter(feature_cols, dtype=object, count=len(feature_cols))
    return _FittedWrapper(
        model=model,
        resolved_columns=columns,
        synthetic_names=synthetic,
        offset_cols=offset_cols,
        n_features_in=len(feature_cols),
        feature_names_in=feature_names_in,
        intercept=model.result.intercept,
        coef=model.result.beta,
    )


def _prepare_predict(
    wrapper,
    X,
) -> tuple[EagerFrame, list[str], NDArray | None]:
    """Normalize X and resolve offset for prediction.

    Returns ``(X_frame, feature_cols, offset_array)``.
    """
    check_is_fitted(wrapper)
    X_native, _, _ = _normalize_X(
        X,
        feature_names=wrapper.feature_names,
        resolved_columns=wrapper._resolved_columns_,
        fitting=False,
    )
    X_frame = as_eager_frame(X_native)
    offset_array, _ = _resolve_offset(
        wrapper.offset,
        X_frame,
        wrapper._resolved_columns_,
        False,
        fitting=False,
        stored_cols=wrapper._offset_cols_,
    )
    feature_cols = list(wrapper.feature_names_in_)
    return X_frame, feature_cols, offset_array


def _mean_and_errors(wrapper, name: str, X, reference: Any = None, **asked: Any) -> Any:
    """Delegate prediction-uncertainty method ``name`` to ``wrapper._model`` after normalising ``X`` and ``reference``.

    A reference without the estimator's offset columns reuses ``X``'s offset; one that
    includes them uses its own offset.
    """
    X_frame, feature_cols, offset_array = _prepare_predict(wrapper, X)
    if reference is not None:
        from superglm.inference.prediction_errors import reference_frame

        if not isinstance(reference, Mapping | pd.Series):
            columns = wrapper._resolved_columns_
            reference, _, _ = _normalize_X(
                reference, feature_names=None, resolved_columns=columns, fitting=False
            )
        # Defer per-column blank validation to the underlying model's own check.
        beside = reference_frame(reference, X_frame, feature_cols, blanks=feature_cols)
        if any(column in beside.columns for column in wrapper._offset_cols_):
            asked["reference_offset"], _ = _resolve_offset(
                None, beside, [], False, fitting=False, stored_cols=wrapper._offset_cols_
            )
        reference = beside.native
    if name != "mean_interval":
        asked["reference"] = reference
    frame = _select_feature_frame(X_frame, feature_cols)
    return getattr(wrapper._model, name)(frame, offset_array, **asked)


# ── Regressor ─────────────────────────────────────────────────────


class SuperGLMRegressor(BaseEstimator, RegressorMixin):
    """Penalised GLM for count / continuous regression.

    Accepts **DataFrame** or **ndarray** input.  See module docstring for
    details on ndarray mode and penalty defaults.

    Parameters
    ----------
    family : str or Distribution
        Distribution family.  Strings: ``"poisson"``, ``"gamma"``,
        ``"gaussian"``.  For parameterized families use objects:
        ``families.tweedie(p=1.5)``, ``families.nb2(theta=1.0)``.
        For binary classification use ``SuperGLMClassifier``.
    penalty : str, Penalty, or None
        Penalty type.  ``None`` (default) means no feature-selection
        penalty when ``selection_penalty`` is also ``None`` or zero.
        Explicit automatic or positive selection strength auto-upgrades to
        ``"group_lasso"``.
    selection_penalty : float, {"auto"}, or None
        Group penalty strength. ``None`` and zero disable feature selection;
        ``"auto"`` explicitly calibrates the strength from the fit data.
    spline_penalty : float, dict[str, float] or None
        How strongly each spline is smoothed.  Defaults to 0.1.  A float
        sets every term; a dict sets terms by name (``"x"``,
        ``"x:<penalty>"``, ``"x:c[a]"``) and leaves the terms it does not
        name unsmoothed.  See ``SuperGLM`` for the keys.
    features : dict[str, FeatureSpec] or None
        Native-style feature specs.  Mutually exclusive with the
        shorthand wrapper arguments (``spline_features``,
        ``categorical_features``, ``numeric_features``, non-default
        ``n_knots``/``degree``/``categorical_base``).
    spline_features : list of str or int, or None
        Columns to treat as spline features (by name or index).
    categorical_features : list of str or int, or None
        Columns to treat as categorical (by name or index).
        Required for ndarray input if any columns are categorical.
    numeric_features : list of str or int, or None
        Columns to treat as numeric (by name or index).
        Unspecified columns default to numeric.
    feature_names : list of str or None
        Column names for ndarray input.  Ignored for native DataFrames.
    n_knots : int or list of int, default 10
        Interior knots for spline features. A list gives one count per entry in
        ``spline_features``, in order.
    degree : int, default 3
        B-spline degree for ``spline_features``.
    categorical_base : str, default "most_exposed"
        Base-level strategy (``"most_exposed"``, ``"first"``, or a level name).
        Falls back to ``"first"`` when ``sample_weight`` is not provided.
    offset : str, int, list, or None
        Offset column(s) by name or index, summed and excluded from features.
    weight_semantics : {"prior", "frequency", "case"}
        What ``sample_weight`` says about a row. ``"prior"`` (default) reads it
        as a precision, ``Var(Y_i) = phi V(mu_i) / w_i``; ``"frequency"`` reads
        it as a replication count, where an integer weight is equivalent to a
        repeated row; ``"case"`` reads it as a nonnegative real observation
        weight in ``sum_i w_i log f_unit(y_i | x_i)`` (rescale positive case
        weights to mean 1 for REML or penalized fits). Passed through to
        :class:`~superglm.SuperGLM`.
    terms : list of term declarations or None
        Keyword only. The model's terms as one list, passed through to
        :class:`~superglm.SuperGLM` as ``terms=``. Mutually exclusive with
        ``features`` and with the shorthand wrapper arguments, as
        ``features`` is. The model reads the declared columns.
    smoothing : {"fixed", "reml"}, default="fixed"
        Keyword only. ``"fixed"`` fits with ``SuperGLM.fit`` at the
        ``spline_penalty`` smoothing; ``"reml"`` fits with
        ``SuperGLM.fit_reml``, which selects unfixed smoothing parameters by
        REML and is the fit random effects and factor smooths need.
    """

    def __init__(
        self,
        family: str | Distribution = "poisson",
        penalty: str | Penalty | None = None,
        selection_penalty: float | Literal["auto"] | None = None,
        spline_penalty: float | dict[str, float] | None = None,
        features: dict | None = None,
        spline_features: list[str | int] | None = None,
        categorical_features: list[str | int] | None = None,
        numeric_features: list[str | int] | None = None,
        feature_names: list[str] | None = None,
        n_knots: int | list[int] = 10,
        degree: int = 3,
        categorical_base: str = "most_exposed",
        offset: str | int | list[str | int] | None = None,
        weight_semantics: Literal["prior", "frequency", "case"] = "prior",
        *,
        terms: list[TermInput] | None = None,
        smoothing: Literal["fixed", "reml"] = "fixed",
    ):
        self.family = family
        self.penalty = penalty
        self.selection_penalty = selection_penalty
        self.spline_penalty = spline_penalty
        self.features = features
        self.spline_features = spline_features
        self.categorical_features = categorical_features
        self.numeric_features = numeric_features
        self.feature_names = feature_names
        self.n_knots = n_knots
        self.degree = degree
        self.categorical_base = categorical_base
        self.offset = offset
        self.weight_semantics = weight_semantics
        self.terms = terms
        self.smoothing = smoothing

    def __setstate__(self, state: dict) -> None:
        """Restore a pickled estimator, backfilling fields added in newer versions.

        scikit-learn reads every constructor parameter off the instance, so
        missing attributes break ``get_params``, ``clone``, and refitting.
        Missing ``terms`` restores as ``None``, missing ``smoothing`` as
        ``"fixed"``, and missing ``weight_semantics`` to the legacy
        family-specific default so restored estimators reproduce their saved
        contract.
        """
        self.__dict__.update(state)
        self.__dict__.setdefault("terms", None)
        self.__dict__.setdefault("smoothing", "fixed")
        if "weight_semantics" not in self.__dict__:
            from superglm.distributions import resolve_distribution
            from superglm.solvers.dispersion import family_default_weight_semantics

            family = self.__dict__.get("family")
            distribution = None
            if family is not None:
                try:
                    distribution = resolve_distribution(family)
                except ValueError:
                    distribution = None
            self.weight_semantics = family_default_weight_semantics(distribution)

    def fit(
        self,
        X,
        y: NDArray,
        sample_weight: NDArray | None = None,
    ) -> SuperGLMRegressor:
        """Fit the regression model to ``X`` and ``y`` and return ``self``."""
        _validate_regressor_family(self.family)
        fitted = _fit_common(self, X, y, sample_weight, family=self.family)
        feature_types = _build_feature_types(fitted.model)
        _publish_fit(self, fitted)
        self._feature_types = feature_types
        return self

    def predict(self, X) -> NDArray:
        """Predict response means for ``X``."""
        X_frame, feature_cols, offset_array = _prepare_predict(self, X)
        return self._model.predict(
            _select_feature_frame(X_frame, feature_cols),
            offset=offset_array,
        )

    def predict_link(self, X, *, se_fit: bool = False, reference: Any = None) -> Any:
        """Return each row's linear predictor, its standard error, or its difference from a reference.

        Accepts a mapping, ``Series``, DataFrame, or array for ``reference`` (one row for
        every row of ``X``, or one row per row of ``X``). If ``reference`` omits the
        estimator's offset columns, it uses ``X``'s offset; if it includes them, it uses
        its own. Set ``se_fit=True`` to return ``(link, se)``. See
        :meth:`SuperGLM.predict_link`.
        """
        return _mean_and_errors(self, "predict_link", X, reference, se_fit=se_fit)

    def term_contributions(self, X, *, reference: Any, se_fit: bool = False) -> Any:
        """Return each term's contribution to the linear predictor relative to ``reference``.

        Pass ``reference=None`` explicitly for rating-table contributions from each term's
        own base. Accepts ``reference`` and ``se_fit`` as in :meth:`predict_link`. See
        :meth:`SuperGLM.term_contributions`.
        """
        return _mean_and_errors(self, "term_contributions", X, reference, se_fit=se_fit)

    def mean_interval(self, X, *, level: float = 0.95) -> pd.DataFrame:
        """Return a DataFrame with ``mean``, ``mean_lower``, and ``mean_upper`` for each row.

        The interval is for the **average of many such risks**, never for one outcome. See
        :meth:`SuperGLM.mean_interval`.
        """
        return _mean_and_errors(self, "mean_interval", X, level=level)

    def score(self, X, y, sample_weight=None) -> float:
        """R² of ``predict`` on ``X``, as scikit-learn's ``RegressorMixin.score``.

        A row of positive weight with no predicted mean is refused with
        ``NoPredictedMeanError``, naming it; one of weight zero is left out.
        """
        from sklearn.metrics import r2_score

        from superglm.model.base import no_mean_warning_quiet, require_priced_rows, unpriced_rows

        # ``predict`` checks the fit first, so an unfitted estimator raises ``NotFittedError``.
        with no_mean_warning_quiet():
            mu = np.asarray(self.predict(X), dtype=np.float64)
        model = self._model
        require_priced_rows(model, mu, sample_weight, "the R² score")
        kept = ~unpriced_rows(model, mu)
        if np.all(kept):
            return float(r2_score(y, mu, sample_weight=sample_weight))
        weights = np.asarray(sample_weight, dtype=np.float64)[kept]
        return float(r2_score(np.asarray(y)[kept], mu[kept], sample_weight=weights))

    def diagnostics(self) -> dict[str, Any]:
        """Return per-group diagnostic statistics from the fitted model."""
        check_is_fitted(self)
        return self._model.diagnostics()

    def summary(
        self,
        alpha: float = 0.05,
        detail: str = "compact",
        level_display: str = "expanded",
    ):
        """Return the fitted model summary with categorical display control."""
        check_is_fitted(self)
        return self._model.summary(
            alpha=alpha,
            detail=detail,
            level_display=level_display,
        )

    def curve_check(self, *, k: int | None = None, cluster: Any = None) -> pd.DataFrame:
        """Delegate to the fitted model's :meth:`superglm.SuperGLM.curve_check`."""
        check_is_fitted(self)
        return cast(Any, self)._model.curve_check(k=k, cluster=cluster)

    def reconstruct_feature(self, name: str) -> dict[str, Any]:
        """Reconstruct a fitted feature's effect on its original scale."""
        check_is_fitted(self)
        return self._model.reconstruct_feature(name)


# ── Classifier ────────────────────────────────────────────────────


class SuperGLMClassifier(BaseEstimator, ClassifierMixin):
    """Penalised binomial GLM for binary classification.

    Uses ``SuperGLM(family="binomial")`` under the hood.  Implements the
    sklearn classifier contract: ``classes_``, ``predict``,
    ``predict_proba``, ``decision_function``.

    Accepts **DataFrame** or **ndarray** input.  See module docstring for
    details on ndarray mode and penalty defaults.

    Parameters
    ----------
    penalty : str, Penalty, or None
        Penalty type.  ``None`` (default) means no feature-selection
        penalty when ``selection_penalty`` is also ``None`` or zero.
        Explicit automatic or positive selection strength auto-upgrades to
        ``"group_lasso"``.
    selection_penalty : float, {"auto"}, or None
        Group penalty strength. ``None`` and zero disable feature selection;
        ``"auto"`` calibrates the strength from the fit data.
    spline_penalty : float, dict[str, float] or None
        How strongly each spline is smoothed (default 0.1). A float sets every
        term; a dict sets terms by name and leaves unnamed terms unsmoothed.
    features : dict[str, FeatureSpec] or None
        Explicit feature specs. Mutually exclusive with shorthand wrapper
        arguments (``spline_features``, ``categorical_features``,
        ``numeric_features``, and non-default ``n_knots``/``degree``/
        ``categorical_base``).
    spline_features : list of str or int, or None
        Columns to treat as P-spline features (by name or index).
    categorical_features : list of str or int, or None
        Columns to treat as categorical (by name or index). Required for
        ndarray input if any columns are categorical.
    numeric_features : list of str or int, or None
        Columns to treat as numeric (by name or index). Unspecified columns
        default to numeric in ndarray mode.
    feature_names : list of str or None
        Column names for ndarray input. Ignored for native DataFrames.
    n_knots : int or list of int, default 10
        Interior knots for ``spline_features``. A list gives one count per
        spline column, in order.
    degree : int, default 3
        B-spline degree for ``spline_features``.
    categorical_base : str, default "most_exposed"
        Base-level strategy (``"most_exposed"``, ``"first"``, or a level name).
        Falls back to ``"first"`` when ``sample_weight`` is not provided.
    offset : str, int, list, or None
        Offset column(s) by name or index, summed and excluded from features.
    threshold : float, default 0.5
        Classification probability threshold for ``predict()``.
    weight_semantics : {"prior", "frequency", "case"}
        What ``sample_weight`` says about a row. ``"prior"`` (default) reads it
        as a precision, ``Var(Y_i) = phi V(mu_i) / w_i``; ``"frequency"`` reads
        it as a replication count, where an integer weight is equivalent to a
        repeated row; ``"case"`` reads it as a nonnegative real observation
        weight in ``sum_i w_i log f_unit(y_i | x_i)`` (rescale positive case
        weights to mean 1 for REML or penalized fits). Passed through to
        :class:`~superglm.SuperGLM`.
    terms : list of term declarations or None
        Keyword only. The model's terms as one list, passed through to
        :class:`~superglm.SuperGLM` as ``terms=``. Mutually exclusive with
        ``features`` and with the shorthand wrapper arguments, as
        ``features`` is. The model reads the declared columns.
    smoothing : {"fixed", "reml"}, default="fixed"
        Keyword only. ``"fixed"`` fits with ``SuperGLM.fit`` at the
        ``spline_penalty`` smoothing; ``"reml"`` fits with
        ``SuperGLM.fit_reml``, which selects unfixed smoothing parameters by
        REML and is the fit random effects and factor smooths need.
    """

    def __init__(
        self,
        penalty: str | Penalty | None = None,
        selection_penalty: float | Literal["auto"] | None = None,
        spline_penalty: float | dict[str, float] | None = None,
        features: dict | None = None,
        spline_features: list[str | int] | None = None,
        categorical_features: list[str | int] | None = None,
        numeric_features: list[str | int] | None = None,
        feature_names: list[str] | None = None,
        n_knots: int | list[int] = 10,
        degree: int = 3,
        categorical_base: str = "most_exposed",
        offset: str | int | list[str | int] | None = None,
        threshold: float = 0.5,
        weight_semantics: Literal["prior", "frequency", "case"] = "prior",
        *,
        terms: list[TermInput] | None = None,
        smoothing: Literal["fixed", "reml"] = "fixed",
    ):
        self.penalty = penalty
        self.selection_penalty = selection_penalty
        self.spline_penalty = spline_penalty
        self.features = features
        self.spline_features = spline_features
        self.categorical_features = categorical_features
        self.numeric_features = numeric_features
        self.feature_names = feature_names
        self.n_knots = n_knots
        self.degree = degree
        self.categorical_base = categorical_base
        self.offset = offset
        self.threshold = threshold
        self.weight_semantics = weight_semantics
        self.terms = terms
        self.smoothing = smoothing

    def __setstate__(self, state: dict) -> None:
        """Restore a pickled estimator, backfilling fields added in newer versions.

        scikit-learn reads every constructor parameter off the instance, so
        missing attributes break ``get_params``, ``clone``, and refitting.
        Missing ``terms`` restores as ``None``, missing ``smoothing`` as
        ``"fixed"``, and missing ``weight_semantics`` to the legacy
        family-specific default so restored estimators reproduce their saved
        contract.
        """
        self.__dict__.update(state)
        self.__dict__.setdefault("terms", None)
        self.__dict__.setdefault("smoothing", "fixed")
        if "weight_semantics" not in self.__dict__:
            from superglm.distributions import resolve_distribution
            from superglm.solvers.dispersion import family_default_weight_semantics

            family = self.__dict__.get("family")
            distribution = None
            if family is not None:
                try:
                    distribution = resolve_distribution(family)
                except ValueError:
                    distribution = None
            self.weight_semantics = family_default_weight_semantics(distribution)

    def fit(
        self,
        X,
        y: NDArray,
        sample_weight: NDArray | None = None,
    ) -> SuperGLMClassifier:
        """Fit the binary binomial classifier to ``X`` and ``y`` and return ``self``.

        ``y`` may hold any two distinct labels (such as strings, dates, or two
        numbers). For numeric ``0`` and ``1`` or booleans, ``classes_`` is stored
        as ``[0.0, 1.0]`` and :meth:`predict` returns integer ``0`` and ``1``
        (not booleans, so do not use it as a boolean mask). For any other two
        labels, ``classes_`` stores them in sorted order, matching scikit-learn,
        and :meth:`predict` returns those labels. The model estimates the
        probability of ``classes_[1]``. Raises ``ValueError`` if ``y`` contains
        fewer or more than two distinct classes, or any missing value.
        """
        from superglm.distributions import Binomial, validate_response

        codes, classes = pd.factorize(np.ravel(y), sort=True)
        if set(classes.tolist()) <= {0, 1}:
            y, classes = np.asarray(y, dtype=np.float64), np.array([0.0, 1.0])
        elif len(classes) == 2:
            # Map missing labels (-1 from factorize) to NaN so validate_response rejects them.
            y = np.where(codes < 0, np.nan, codes)
        else:
            raise ValueError(
                f"SuperGLMClassifier requires exactly two distinct classes in y; "
                f"got {len(classes)}: {classes[:5].tolist()}."
            )
        validate_response(y, Binomial())
        if len(np.unique(y)) < 2:
            raise ValueError(
                f"SuperGLMClassifier requires both classes in y, but got only {np.unique(y)}."
            )

        fitted = _fit_common(self, X, y, sample_weight, family="binomial")
        _publish_fit(self, fitted)
        self.classes_ = classes
        return self

    def predict_proba(self, X) -> NDArray:
        """Return class probabilities, shape ``(n_samples, 2)``.

        Under the logit, probit and cloglog links each column is formed at the
        row's linear predictor with no floor or cap; scikit-learn's
        ``LogisticRegression`` has none either.  A class within 1e-16 of certain
        is returned as exactly 1.0 while the other column keeps its own small
        value; a probability below about 1e-308 can be returned as exactly 0.0.
        """
        X_frame, feature_cols, offset_array = _prepare_predict(self, X)
        p1, p0 = self._model._predict_with_complement(
            _select_feature_frame(X_frame, feature_cols),
            offset=offset_array,
        )
        return np.column_stack([p0, p1])

    def predict(self, X) -> NDArray:
        """Return predicted class labels, choosing ``classes_[1]`` at or above ``threshold``.

        Returns integer ``0`` and ``1`` when ``classes_`` is ``[0.0, 1.0]``, and
        values from ``classes_`` otherwise.
        """
        second = (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)
        return second if np.array_equal(self.classes_, (0, 1)) else self.classes_[second]

    def decision_function(self, X) -> NDArray:
        """Return log-odds (linear predictor)."""
        X_frame, feature_cols, offset_array = _prepare_predict(self, X)
        return self._model._predict_eta_raw_exact(
            _select_feature_frame(X_frame, feature_cols),
            offset=offset_array,
        )

    def predict_link(self, X, *, se_fit: bool = False, reference: Any = None) -> Any:
        """Return each row's linear predictor, its standard error, or its difference from a reference.

        With ``X`` alone, returns the same values as :meth:`decision_function`. Accepts
        ``reference`` and ``se_fit`` as in :meth:`SuperGLMRegressor.predict_link`.
        """
        return _mean_and_errors(self, "predict_link", X, reference, se_fit=se_fit)

    def term_contributions(self, X, *, reference: Any, se_fit: bool = False) -> Any:
        """Return each term's contribution to the linear predictor relative to ``reference``.

        Accepts ``reference`` and ``se_fit`` as in :meth:`SuperGLMRegressor.term_contributions`.
        """
        return _mean_and_errors(self, "term_contributions", X, reference, se_fit=se_fit)

    def mean_interval(self, X, *, level: float = 0.95) -> pd.DataFrame:
        """Return a DataFrame with ``mean``, ``mean_lower``, and ``mean_upper`` for the probability of ``classes_[1]``.

        The interval is for the **average rate across many such risks**, never for one
        outcome. See :meth:`SuperGLM.mean_interval`.
        """
        return _mean_and_errors(self, "mean_interval", X, level=level)

    def diagnostics(self) -> dict[str, Any]:
        """Return per-group diagnostic statistics from the fitted model."""
        check_is_fitted(self)
        return self._model.diagnostics()

    def summary(
        self,
        alpha: float = 0.05,
        detail: str = "compact",
        level_display: str = "expanded",
    ):
        """Return the fitted model summary with categorical display control."""
        check_is_fitted(self)
        return self._model.summary(
            alpha=alpha,
            detail=detail,
            level_display=level_display,
        )

    def curve_check(self, *, k: int | None = None, cluster: Any = None) -> pd.DataFrame:
        """Delegate to the fitted model's :meth:`superglm.SuperGLM.curve_check`."""
        check_is_fitted(self)
        return cast(Any, self)._model.curve_check(k=k, cluster=cluster)
