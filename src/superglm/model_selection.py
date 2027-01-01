"""Cross-validation with pluggable splitters and scorers."""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import logging
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import FrameLike, as_eager_frame
from superglm._row_arrays import as_numbers
from superglm._weight_units import unit_log_likelihood
from superglm.distributional.api import SuperLSS
from superglm.distributional.cross_validation import LSSFolds, parts_ratio
from superglm.distributional.observation import BoundPair, CensoredRows
from superglm.distributions import prior_weights_in_normalizer
from superglm.model.base import NoPredictedMeanError, unpriced_rows

# The full-frame binding pass lives in a neutral module so the public
# SuperGLM.bind_levels runs this exact resolution without importing this one.
from superglm.model.binding_ops import binding_frame
from superglm.model.binding_ops import resolve_level_bindings as _resolve_level_bindings
from superglm.model.fit_method import FIT_METHODS, FitMethod
from superglm.model.input_validation import rows_of
from superglm.model.reml_setup import live_reml_lambdas
from superglm.offset_input import OFFSET
from superglm.solvers.clip_rows import unheld_weights, weighted_deviance_sum
from superglm.solvers.dispersion import dispersion_likelihood_size, model_weight_semantics
from superglm.validation import _fold_gini
from superglm.walk_forward import DATE_COLUMNS, Updates, WalkForward, labels_given, on_table

logger = logging.getLogger(__name__)


@dataclass
class CrossValidationResult:
    """Structured result from :func:`superglm.cross_validate`.

    Attributes
    ----------
    fold_scores : DataFrame
        One row per fold with columns: ``fold``, ``n_train``, ``n_test``,
        ``fit_time_s``, ``score_time_s``, ``converged``, ``n_iter``,
        ``effective_df``, plus one column per requested metric. Under
        ``fit_mode="fit_reml"``, ``"fit_ncv"`` or ``"update"`` a fold is
        ``converged`` only when both its smoothing search and its final
        coefficient fit converged, and two more columns say how it got there:
        the search's accepted steps (``n_reml_iter`` under ``"fit_reml"`` and
        ``"update"``, ``n_ncv_iter`` under ``"fit_ncv"``) and ``warm_started``
        (replaced by ``updated`` under ``"update"``). ``updated`` is ``True``
        when ``update()`` built the fold from the previous fold and ``False``
        when the fold was fitted afresh (the first fold and any fold after a
        failed fold). With ``cv=WalkForward(...)``, four label columns follow
        ``n_test`` — ``trained from``, ``trained to``, ``tested from`` and
        ``tested to`` — giving the inclusive start and end labels of each fold. A
        ``"score refused"`` column appears when a fold's held-out rows of
        positive weight had no predicted mean: it holds the reason, naming
        the rows by their position in the frame (a custom scorer that reads
        other rows, or changes their offsets, has them named among the rows
        it read), and that fold's refused scores hold ``error_score``.
    mean_scores : dict
        Equal-weight mean of each per-fold metric across folds. Built-in
        deviance and negative log-likelihood are normalized within each fold
        by the likelihood size the model's declared ``weight_semantics``
        implies: ``sum(sample_weight)`` under ``"frequency"``, the count of
        positive-weight validation rows under ``"prior"``. A refused score
        (``"score refused"``) is not in it, whatever ``error_score`` it
        reads: the mean is of the folds scored, and ``cross_validate`` warns
        how many those are. The fold left out is one whose held-out rows have
        no predicted mean, so compare two runs' means only on the same folds.
    pooled_scores : dict
        Supported overall pooled metrics, computed as ratio-of-sums rather than
        mean-of-fold-ratios, with the same denominator. Like ``mean_scores``,
        they leave out the refused scores.
    std_scores : dict
        Standard deviation of each metric across folds, without the refused
        scores, as ``mean_scores``.
    fold_indices : list[tuple[ndarray, ndarray]] or None
        Per-fold ``(train_idx, test_idx)`` pairs from the CV splitter.
    curve_similarity : dict or None
        Fold-by-fold term similarity diagnostics for comparable main effects.
        A correlation is NaN where two curves share fewer than two finite
        points or either is flat there, as for a term a fold's penalty zeroes.
        A fold's distance to the fold mean is NaN where it shares no point
        with another fold: the mean is taken where two or more folds have a
        value. ``None`` for a SuperLSS, whose fold curves
        ``superglm.editor.edit(model, cv=result)`` draws.
    oof_predictions : ndarray or None
        Out-of-fold predictions (response scale; a SuperLSS's conditional
        mean, or median for ``BoxCoxTLSS``), same length as *y*. ``None`` unless ``return_oof=True``. A SuperLSS's
        held-out row of weight zero that cannot be predicted reads NaN, as does a
        held-out row with no predicted mean (a SuperLSS's: no value of a parameter).
        Vector means have shape ``(n, K)`` in the family's component order;
        a vector row with no prediction has NaN in all its components.
    estimators : list or None
        Fitted model per fold. ``None`` unless ``return_estimators=True``.
    n_rows : int or None
        Number of rows the folds index: the length of ``y``.
    data_fingerprint : str or None
        SHA-256 of the rows the folds index: the row count, the frame library
        and the columns of ``X`` the model reads (``fingerprint_columns``),
        then the response, sample weights and offsets as little-endian
        float64, with unit weights standing in for
        ``sample_weight=None`` and zeros for ``offset=None``. When any
        positive-weight row is truncated or censored, the effective truncation
        and censoring bounds enter the digest too. Equal
        fingerprints mean the same rows in the same order, which is what lets
        a later consumer, such as the editor's Run CV, replay
        ``fold_indices`` on data it holds. The recipe reads values, never a
        library's row hash or dtype text, so a pandas or polars upgrade does
        not change it.
    splitter : str or None
        Class name of the splitter that drew the folds.
    fingerprint_columns : tuple of str or None
        The columns of ``X`` the fingerprint covers: the model's declared
        features and interaction parents, or every column when the model
        takes its features from ``X``. Other columns may hold anything.
        ``data_fingerprint`` is ``None`` when these columns cannot be hashed.
    fit_mode : {"fit", "fit_reml", "fit_ncv", "update"} or None
        The fit method each fold was fitted with, and so what chose each
        fold's smoothing: nothing under ``"fit"``, which holds it fixed; REML
        under ``"fit_reml"``; held-out prediction on the fold's own training
        rows under ``"fit_ncv"``. Under ``"update"``, REML runs incrementally
        from fold to fold via ``update()``.
    fingerprint_version : int or None
        The version of the recipe ``data_fingerprint`` was made with. A
        fingerprint of another version cannot be compared with these rows.
        A version beside no ``data_fingerprint`` means the columns the model
        reads could not be fingerprinted, so no rows can be checked against
        the folds.
    builtin_scores : tuple of str or None
        The score columns the built-in scorers computed, in ``scoring``
        order. A column a callable wrote is not one of them, even one named
        ``"deviance"``, ``"nll"`` or ``"gini"``.
    warm_start : bool or None
        The ``warm_start`` the folds were fitted with.
    fit_kwargs : dict or None
        The ``fit_kwargs`` every fold's fit received, copied.
    refused_scores : tuple of (int, str) or None
        The ``(fold, score)`` cells whose score was refused (``"score
        refused"``), in fold order. A fold's other scores stand.
    ncv_groups : ndarray or None
        Copied ``groups`` labels (one per row the folds index) recorded under
        ``fit_mode="fit_ncv"`` and ``fit_mode="update"``, or ``None``
        otherwise. Replaying ``fold_indices`` passes them again so each
        ``"fit_ncv"`` fold holds out the same groups and each ``"update"`` fold
        identifies which rows are new from their label order.
    bounded : bool
        Whether ``truncation`` or ``censored`` leaves at least one
        positive-weight row truncated or censored, so each fold fits and
        scores under those bounds.

    ``n_rows`` through ``ncv_groups`` are ``None`` on a result made before
    they were recorded; such a result without ``warm_start`` and
    ``fit_kwargs`` was fitted cold, with no extra fit arguments.
    """

    fold_scores: pd.DataFrame
    mean_scores: dict[str, float]
    pooled_scores: dict[str, float]
    std_scores: dict[str, float]
    fold_indices: list[tuple[NDArray, NDArray]] | None = None
    curve_similarity: dict[str, Any] | None = None
    oof_predictions: NDArray | None = None
    estimators: list | None = None
    n_rows: int | None = None
    data_fingerprint: str | None = None
    splitter: str | None = None
    fingerprint_columns: tuple[str, ...] | None = None
    fit_mode: str | None = None
    fingerprint_version: int | None = None
    builtin_scores: tuple[str, ...] | None = None
    warm_start: bool | None = None
    fit_kwargs: dict[str, Any] | None = None
    refused_scores: tuple[tuple[int, str], ...] | None = None
    ncv_groups: NDArray | None = None
    bounded: bool = False

    def plot_terms_by_fold(
        self,
        X: FrameLike,
        *,
        y: NDArray | None = None,
        sample_weight: NDArray | None = None,
        offset: NDArray | None = None,
        terms: str | list[str] | None = None,
        engine: str = "plotly",
        **kwargs,
    ):
        """Plot fold-specific main effects using the shared comparison engine.

        The stored folds are replayed on ``X`` and ``sample_weight``, so they
        must be the data given to :func:`cross_validate`, in the same order.
        Their row count is always checked. Pass ``y`` (and ``offset``, if the
        cross-validation had one) to check the rows themselves against
        ``data_fingerprint``; without ``y`` a reordered ``X`` of the same
        length cannot be told apart.

        Raises
        ------
        ValueError
            If ``X`` or ``sample_weight`` has another row count than the folds
            index, or, when ``y`` is passed, the data differ from the data the
            folds were drawn on.
        """
        if self.estimators is None:
            raise RuntimeError("return_estimators=True is required for plot_terms_by_fold().")
        if any(isinstance(model, _law_models()) for model in self.estimators):
            raise ValueError(_NO_LSS_FOLD_PLOT)

        from superglm.plotting.comparison import plot_term_comparison

        models = {
            f"fold_{fold}": est for fold, est in enumerate(self.estimators) if est is not None
        }
        if not models:
            raise RuntimeError("No fitted fold estimators are available to plot.")
        frame = as_eager_frame(X)
        if offset is not None:
            from superglm.model.input_validation import check_offset_index

            check_offset_index(offset, frame)
        weight_arr = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        expected = _fold_row_count(self.n_rows, self.fold_indices or [])
        for name, rows in (("X", frame), ("sample_weight", weight_arr)):
            if expected is not None and rows is not None and len(rows) != expected:
                raise ValueError(_FOLD_ROWS.format(name=name, rows=len(rows), expected=expected))
        if y is not None and self.data_fingerprint is None and self.fingerprint_version:
            raise ValueError(_FOLD_UNFINGERPRINTED)
        if y is not None and self.data_fingerprint is not None:
            if self.fingerprint_version != FINGERPRINT_VERSION:
                raise ValueError(_FOLD_VERSION)
            try:
                read = rows_of(next(iter(models.values())), y, weight_arr)
                held = _data_fingerprint(frame, *read, offset, self.fingerprint_columns)
            except (KeyError, TypeError, ValueError):
                held = None
            if held != self.data_fingerprint:
                raise ValueError(_FOLD_DATA.format(rows=expected))
        support_by_label: dict[str, dict[str, Any]] = {}
        for fold, indices in enumerate(self.fold_indices or []):
            label = f"fold_{fold}"
            if label not in models:
                continue
            train_idx, _test_idx = indices
            support_by_label[label] = {
                "X": frame.take_rows(train_idx),
                "sample_weight": None if weight_arr is None else weight_arr[train_idx],
            }

        return plot_term_comparison(
            models=models,
            terms=terms,
            X=X,
            sample_weight=sample_weight,
            support_by_label=support_by_label,
            engine=engine,
            **kwargs,
        )


_NO_LSS_FOLD_PLOT = (
    "plot_terms_by_fold() draws SuperGLM folds only. To compare the terms of a SuperLSS or "
    "Splice across folds, pass this result to superglm.editor.edit(model, cv=result) and open "
    "Cross-validation, under Assess."
)
_FOLD_ROWS = (
    "{name} has {rows:,} rows, but the folds were drawn on {expected:,}; pass the data given "
    "to cross_validate."
)
_FOLD_VERSION = (
    "This result's data fingerprint predates this version of superglm or comes from another "
    "one, so these rows cannot be checked; run cross_validate again with this version, or pass "
    "no y."
)
_FOLD_UNFINGERPRINTED = (
    "The columns this result's model reads could not be fingerprinted (objects whose text is "
    "not their value, or values that cannot be hashed), so these rows cannot be checked against "
    "its folds; convert those values to text or numbers and run cross_validate again, or pass "
    "no y."
)
_FOLD_DATA = (
    "These {rows:,} rows are not the ones the folds were drawn on: the columns, dtypes, row "
    "order or values of X, y, sample_weight or offset differ (a pandas frame and a polars one "
    "differ too); pass the data given to cross_validate."
)


def _fold_row_count(n_rows: int | None, folds: Sequence[tuple[NDArray, NDArray]]) -> int | None:
    """The recorded row count, or one past the largest index an older result holds."""
    if n_rows is not None or not folds:
        return n_rows
    return 1 + max(int(np.max(np.concatenate(fold))) for fold in folds)


def _law_models() -> tuple[type, ...]:
    """Return whole-distribution model classes (``SuperLSS``, ``Splice``), importing ``Splice``
    lazily."""
    from superglm.distributional.splice import Splice

    return SuperLSS, Splice


def _fingerprint_columns(model, frame) -> tuple[str, ...]:
    """The columns a model reads: its declared features and interaction parents.

    A model that takes its features from ``X`` reads every column. Fold
    replay needs only the rows the model reads to be the same, so a column it
    never reads stays out of the fingerprint and may hold anything. A smooth
    of the model's own offset reads no column of ``X``: the offset enters the
    fingerprint as the offset.
    """
    return fold_adapter(model).read_columns(frame)


# The recipe of _data_fingerprint, recorded beside it; a fingerprint of another
# recipe is refused as such, never as other data.
FINGERPRINT_VERSION = 3


def _data_fingerprint(X, y, sample_weight=None, offset=None, columns=None, bounds=None) -> str:
    """SHA-256 of the recipe, the row count, the frame's columns, then y, weights and offsets.

    The frame enters as its library name and then ``columns`` (every column
    when ``None``) in name order, each as its name and :func:`_column_bytes`,
    so swapped features change it and reordered columns do not. Unit weights
    stand in for ``sample_weight=None`` and zeros for ``offset=None``, as every
    scorer reads them. Every variable-length part carries its length. Offsets
    by parameter (a SuperLSS's) follow as each parameter's name and values, in
    name order, leaving out any that are all zero, as no offset is. The digest
    of effective truncation and censoring bounds (``RowBounds``) comes last, so
    bounded rows never match complete ones.
    """
    frame = as_eager_frame(X)
    # Convert missing values in nullable columns to NaN, matching float64 columns.
    response = as_numbers(y)
    n = len(response)
    weights = np.ones(n) if sample_weight is None else sample_weight
    by_parameter = offset if isinstance(offset, Mapping) else {}
    offsets = np.zeros(n) if offset is None or isinstance(offset, Mapping) else offset
    names = sorted(frame.columns if columns is None else columns, key=repr)
    frame.require_columns(tuple(names))
    digest = hashlib.sha256(_framed(b"superglm.cv-fingerprint"))
    for count in (FINGERPRINT_VERSION, n, len(names)):
        digest.update(count.to_bytes(8, "little"))
    digest.update(_framed(frame.backend.encode("utf-8")))
    for name in names:
        digest.update(_framed(repr(name).encode("utf-8")))
        digest.update(_column_bytes(frame, name))
    if response.ndim > 1:
        digest.update(_framed(repr(response.shape[1:]).encode("utf-8")))
    for column in (response, weights, offsets):
        digest.update(np.ascontiguousarray(column, dtype="<f8").ravel().tobytes())
    for name in sorted(by_parameter):
        # Zero-weight rows never enter a fit or score and may hold missing offsets, so mask them
        # to 0.
        values = np.ascontiguousarray(as_numbers(by_parameter[name]), dtype="<f8").ravel()
        values = np.where(np.asarray(weights) == 0.0, 0.0, values)
        if np.any(values != 0.0):
            digest.update(_framed(repr(name).encode("utf-8")))
            digest.update(values.tobytes())
    if bounds is not None:
        digest.update(_framed(bounds.read.digest.encode("utf-8")))
    return digest.hexdigest()


def _column_bytes(frame, name) -> bytes:
    """One column as bytes no pandas or polars version changes: a type tag, then its values.

    The tag is the NumPy array's kind and width (``int32``, ``float64``),
    ``bool``, or ``values`` for anything else; a pandas categorical or polars
    Enum adds its declared categories. Numbers are written little-endian at a
    fixed width (64-bit integers, float64 with one NaN); anything else as codes
    in order of first appearance and each code's text (:func:`_value_codes`),
    so equal values that print differently (``-0.0`` and ``0.0``) stay apart.
    """
    values = frame.column_array(name)
    kind = values.dtype.kind
    if kind in "iu":
        tag = f"{'int' if kind == 'i' else 'uint'}{8 * values.dtype.itemsize}"
        data = np.ascontiguousarray(values, dtype="<i8" if kind == "i" else "<u8").tobytes()
    elif kind == "f":
        tag = f"float{8 * values.dtype.itemsize}"
        floats = np.array(values, dtype="<f8")
        floats[np.isnan(floats)] = np.nan
        data = floats.tobytes()
    elif kind == "b":
        tag, data = "bool", np.ascontiguousarray(values, dtype="<u1").tobytes()
    else:
        codes, uniques = _value_codes(values)
        tag = "values"
        data = np.ascontiguousarray(codes, dtype="<i8").tobytes() + _texts(uniques)
    categories = frame.column_declared_categories(name)
    declared = b"" if categories is None else _texts(categories)
    return _framed(tag.encode("utf-8")) + _framed(declared) + _framed(data)


def _value_codes(values) -> tuple[NDArray[np.intp], NDArray]:
    """``pandas.factorize`` codes, split where equal values differ in type or text.

    Equal text is the same text, so a column of ``str`` is coded as
    ``pandas.factorize`` codes it. Other equal values can print differently
    (``-0.0`` and ``0.0``, ``1``, ``1.0`` and ``True``), and each type and
    text then takes its own code. Codes follow first appearance, missing
    values are -1, and the second result holds each code's first value.
    Unequal values that print alike cannot be told apart by their text, so
    such a column is refused (ValueError), and the result has no fingerprint.
    """
    codes, uniques = pd.factorize(values, sort=False, use_na_sentinel=True)
    if all(type(value) is str for value in uniques):
        return codes, uniques
    # Another type's text need not be its value: an object that prints
    # "same" may read as another number through __float__, in another frame
    # as well as this one, so only values whose text is their identity are
    # written.
    for value in uniques:
        if not isinstance(value, _TEXT_IS_VALUE):
            raise ValueError(
                f"A {type(value).__name__} value in this column has no faithful text, so it "
                "cannot be fingerprinted."
            )
    present = codes >= 0
    kept = values[present]
    keys = [f"{code}:{_value_text(value)}" for code, value in zip(codes[present], kept)]
    split, _ = pd.factorize(np.asarray(keys, dtype=object), sort=False)
    codes[present] = split
    firsts = kept[np.unique(split, return_index=True)[1]]
    # Values the model tells apart but that print alike would write one text
    # for two codes, and a swap of them would leave the fingerprint as it was.
    if len({_value_text(value) for value in firsts}) < len(firsts):
        raise ValueError(
            "Distinct values of this column print alike, so it cannot be fingerprinted."
        )
    return codes, firsts


# The value types whose type name and text identify the value.
_TEXT_IS_VALUE = (
    str,
    bytes,
    bool,
    int,
    float,
    complex,
    Decimal,
    Fraction,
    np.generic,
    datetime.date,
    datetime.time,
    datetime.timedelta,
    pd.Timestamp,
    pd.Timedelta,
    # pd.cut's levels and periods: the text carries what equality compares
    # (closed side and endpoints, the period), and neither reads as a number.
    pd.Interval,
    pd.Period,
)


def _value_text(value) -> str:
    """A value's type name and text."""
    return f"{type(value).__name__}:{value}"


def _texts(values) -> bytes:
    """The count, then each value's type name and text, UTF-8 and length-prefixed."""
    items = [_value_text(value).encode("utf-8", "surrogatepass") for value in values]
    return len(items).to_bytes(8, "little") + b"".join(_framed(item) for item in items)


def _framed(data: bytes) -> bytes:
    """``data`` after its length, so where it ends is fixed."""
    return len(data).to_bytes(8, "little") + data


# ── Model cloning ────────────────────────────────────────────────


def _clone_model(model):
    """Create a fresh (unfitted) copy of *model* preserving constructor config."""
    return model.clone_unfitted()


# ── Built-in scorers ─────────────────────────────────────────────


def _scoring_weights(model, sample_weight, n_rows: int) -> tuple[NDArray, float]:
    """Return scoring weights and the family's validation likelihood size."""
    weights = (
        np.ones(n_rows, dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )
    denominator = dispersion_likelihood_size(
        weights,
        weight_semantics=model_weight_semantics(model),
    )
    if denominator <= 0.0:
        raise ValueError("validation sample_weight must have positive likelihood size")
    return weights, denominator


#: ``fold_scores``' column holding why a fold's score was refused. A scorer named by its
#: Python name cannot take it.
REFUSED_COLUMN = "score refused"


def _scored_mean(model, X_val, sample_weight, offset, what: str) -> NDArray:
    """``predict``'s means on the validation rows, refused if a scored row has none.

    ``base.predict_priced``: the named ``NoPredictedMeanError``, and no
    warning about those rows, which under ``-W error`` would be raised in its place.
    """
    from superglm.model.base import predict_priced

    return predict_priced(model, X_val, offset, sample_weight, what)


def _scored_rows(model, X_val, y_val, sample_weight, offset, what: str):
    """The validation rows as a deviance or likelihood reads them (``base.scored_rows``).

    ``_scored_mean`` as the score's sums read it, and the binomial rows past the
    solver's clip, which are read from the likelihood at their own predictor.
    """
    from superglm.model.base import score_rows

    mu = _scored_mean(model, X_val, sample_weight, offset, what)
    return score_rows(model, X_val, offset, y_val, sample_weight, mu)


def refusal_in_frame(
    refused: NoPredictedMeanError, model, X_val, offset, sample_weight, rows, n_rows: int, fold: int
) -> NoPredictedMeanError:
    """A scorer's refusal on fold ``fold``'s held-out ``rows``, naming them in the frame.

    The held-out frame's own rows with no predicted mean (a SuperLSS: no value
    of a parameter) are those of positive weight, or every one where the scorer
    weighed the rows itself. They are named in the frame only where the scorer
    read the held-out rows as given, refusing exactly those positions; a custom
    scorer that reorders, selects or repeats the rows, or changes their offsets,
    has its rows named among those it read, with the fold, since a count alone
    does not say which frame rows they are. Where the held-out frame has none,
    the scorer scored other rows, and its own error stands.
    """
    weights = None if sample_weight is None else np.asarray(sample_weight)
    missing = _held_out_without_value(model, X_val, offset, weights)
    if missing is None:
        return refused
    weighted = missing if weights is None else missing & (weights != 0.0)
    held = weighted if np.any(weighted) else missing
    if not np.any(held):
        return refused
    if refused.n_rows != len(rows) or not np.array_equal(np.flatnonzero(held), refused.positions):
        return refused.in_scorer(fold)
    return refused.in_frame(np.asarray(rows)[held], n_rows, fold, len(rows))


def _held_out_without_value(model, X_val, offset, weights) -> NDArray[np.bool_] | None:
    """Mask of held-out rows without a predicted mean, SuperLSS parameter, or Splice law.

    SuperLSS and Splice read only positive-weight rows, as their scores do, because a
    zero-weight row may hold an unseen level. Returns None when ``model`` has no link.
    """
    from superglm.model.base import _no_mean_rows, no_mean_warning_quiet, predict_eta_raw_exact

    if isinstance(model, _law_models()):
        kept = np.arange(len(X_val)) if weights is None else np.flatnonzero(weights > 0.0)
        frame = as_eager_frame(X_val).take_rows(kept)
        offsets = _take_offset(offset, kept)
        missing = np.zeros(len(X_val), dtype=bool)
        if isinstance(model, SuperLSS):
            fitted = model._require_fitted()
            with no_mean_warning_quiet():
                missing[kept] = fitted._predicted_parameters(frame, offsets)[1].any(axis=1)
        else:
            missing[kept] = np.isnan(model.predict(frame, offsets=offsets))
        return missing
    if getattr(model, "_link", None) is None:
        return None
    return _no_mean_rows(model, predict_eta_raw_exact(model, X_val, offset, warn=False))


def _score_deviance(model, X_val, y_val, *, sample_weight=None, offset=None):
    """Mean unit deviance under the family's sample-weight contract."""
    total, denominator = _pooled_deviance_parts(
        model, X_val, y_val, sample_weight=sample_weight, offset=offset
    )
    return total / denominator


def _score_nll(model, X_val, y_val, *, sample_weight=None, offset=None):
    """Mean negative log-likelihood under the family's weight contract."""
    total, denominator = _pooled_nll_parts(
        model, X_val, y_val, sample_weight=sample_weight, offset=offset
    )
    return float(total / denominator)


def _score_gini(model, X_val, y_val, *, sample_weight=None, offset=None):
    """Return tie-collapsed normalised Gini, or ``NaN`` when the fold's total response is not positive."""
    mu = _scored_mean(model, X_val, sample_weight, offset, "the Gini")
    return _fold_gini(y_val, mu, sample_weight)


def _pooled_deviance_parts(model, X_val, y_val, *, sample_weight=None, offset=None):
    """Return numerator and denominator for pooled deviance aggregation."""
    mu, held = _scored_rows(model, X_val, y_val, sample_weight, offset, "the deviance")
    weights, denominator = _scoring_weights(model, sample_weight, len(y_val))
    return weighted_deviance_sum(model._distribution, y_val, weights, mu, held), denominator


def _pooled_nll_parts(model, X_val, y_val, *, sample_weight=None, offset=None):
    """Return numerator and denominator for pooled negative log-likelihood."""
    mu, held = _scored_rows(
        model, X_val, y_val, sample_weight, offset, "the negative log-likelihood"
    )
    weights, denominator = _scoring_weights(model, sample_weight, len(y_val))
    # A predefined or custom split can put an off-lattice row only in
    # validation, so no fold's fit ever warns while both the per-fold and the
    # pooled NLL quietly use an interpolated pseudo-density.
    from superglm.model.input_validation import check_weight_contract

    check_weight_contract(
        np.asarray(y_val, dtype=np.float64),
        weights,
        model._distribution,
        model_weight_semantics(model),
    )
    ll = unit_log_likelihood(
        model._distribution,
        y_val,
        mu,
        unheld_weights(held, weights),
        model.result,
        weight_semantics=model_weight_semantics(model),
    )
    if held is not None:
        ll += held.log_likelihood_sum(weights)
    return float(-ll), denominator


_RESERVED_COLUMNS = frozenset(
    {
        "fold",
        "n_train",
        "n_test",
        "fit_time_s",
        "score_time_s",
        "converged",
        "n_iter",
        "effective_df",
        "n_reml_iter",
        "n_ncv_iter",
        "warm_started",
        "updated",
        *DATE_COLUMNS,
        REFUSED_COLUMN,
    }
)

_BUILTIN_SCORERS: dict[str, Callable] = {
    "deviance": _score_deviance,
    "nll": _score_nll,
    "gini": _score_gini,
}

_POOLED_PARTS: dict[str, Callable] = {
    "deviance": _pooled_deviance_parts,
    "nll": _pooled_nll_parts,
}


class _GLMFolds:
    """How ``cross_validate`` clones, fits, reads and scores a SuperGLM's folds."""

    offset_argument = "offset"
    warm_argument = "lambda2_init"
    default_warm_start = True
    drops_zero_weight_rows = False
    rows_by_label = False
    prediction_shape = ()

    @staticmethod
    def canonicalize_response(y, frame):
        return np.asarray(y, dtype=np.float64)

    @staticmethod
    def validate_scorers(scorers, bounds=None):
        pass

    @staticmethod
    def default_fit_mode(fit_kwargs: Mapping[str, Any]) -> str:
        return "fit"

    def refuse_fit(self, fit_mode: str, fit_kwargs: Mapping[str, Any]) -> None:
        """Refuse, once and before any fold, what ``fit_ncv`` refuses without reading rows.

        ``fit`` and ``fit_reml`` refuse nothing here: a SuperGLM holds its configured
        penalties fixed, so both can run. Under ``fit_ncv`` the controls, the model's
        settings and its declared terms are checked with ``fit_ncv``'s own checks and words;
        what depends on a fold's rows (its groups, its levels, its inner split) is refused by
        that fold's fit. The hold-out arguments that would not follow the fold are refused
        here: ``groups``, which ``cross_validate`` slices to each fold's training rows, and
        ``neighbours``, whose row positions refer to the whole frame.
        """
        if fit_mode != "fit_ncv":
            return
        if "groups" in fit_kwargs:
            raise ValueError(
                "fit_kwargs cannot set ['groups']: cross_validate slices groups to each fold's "
                "training rows and passes them to fit_ncv; pass them as its own groups argument"
            )
        if "neighbours" in fit_kwargs:
            raise ValueError(
                "fit_kwargs cannot set ['neighbours']: its row positions refer to the whole "
                "frame, not to a fold's training rows; pass groups to cross_validate to hold "
                "out each group in turn, or an inner splitter as fit_kwargs={'cv': ...}"
            )
        from superglm.model import ncv_ops
        from superglm.ncv.engine import DEFAULT_NCV_TOL
        from superglm.ncv.search import DEFAULT_MAX_NCV_ITER

        def control(name: str, default):
            value = fit_kwargs.get(name)
            return default if value is None else value

        ncv_ops._validate_controls(
            control("ncv_tol", DEFAULT_NCV_TOL),
            control("max_ncv_iter", DEFAULT_MAX_NCV_ITER),
            control("max_pirls_iter", self.model._max_iter),
            fit_kwargs.get("lambda2_init"),
        )
        ncv_ops._refuse_unsupported_model(self.model)
        ncv_ops._refuse_unsupported_terms(self.model)

    default_scoring = ("deviance",)
    scorers = _BUILTIN_SCORERS
    pooled_parts = _POOLED_PARTS
    row_cost_label = "Deviance"
    bounds_refusal = (
        "cross_validate takes no truncation= or censored= for a SuperGLM: a SuperGLM reads every "
        "row as complete. Use a SuperLSS for truncated or censored rows, or drop truncation= and "
        "censored= if every row is complete."
    )
    fold_fit_kwargs: Mapping[str, Any] = {}

    def __init__(self, model) -> None:
        self.model = model

    def read_columns(self, frame) -> tuple[str, ...]:
        """Declared feature and interaction-parent columns (excluding offset smooths), or all
        columns of ``frame`` when features are inferred from it."""
        if not getattr(self.model, "_features_explicit", False):
            return tuple(sorted(frame.columns, key=repr))
        names: list[Any] = [*self.model._specs]
        for spec in getattr(self.model, "_interaction_specs", {}).values():
            names.extend(spec.parent_names)
        if getattr(self.model, "_cluster", None) is not None:
            names.append(self.model._cluster)
        return tuple(sorted((name for name in dict.fromkeys(names) if name != OFFSET), key=repr))

    def weights_must_be_positive(self) -> bool:
        return prior_weights_in_normalizer(self.model._distribution) and (
            model_weight_semantics(self.model) == "prior"
        )

    def coerce_offset(self, offset, n: int) -> NDArray[np.float64]:
        offset = np.asarray(offset, dtype=np.float64)
        if len(offset) != n:
            raise ValueError(f"offset length {len(offset)} != y length {n}")
        return offset

    def prepare_offset(self, offset, frame, sample_weight):
        if offset is None:
            return None
        from superglm.model.input_validation import check_offset_index

        check_offset_index(offset, frame)
        return self.coerce_offset(offset, len(frame))

    def fit_offset_kwargs(self, offset) -> dict:
        return {"offset": offset}

    def level_bindings(self, frame, sample_weight, offset=None) -> dict[Any, Any]:
        """One level vocabulary for every fold; a ``bind_levels`` binding on a wider frame outranks it.

        A term on the model's own offset reads its levels from ``offset``; without one it is
        left unbound, as an absent column is, and its folds report under ``error_score``.
        """
        existing = dict(getattr(getattr(self.model, "_config", None), "level_bindings", None) or ())
        if offset is not None:
            frame = binding_frame(self.model, frame, offset)
        return {**_resolve_level_bindings(self.model, frame, sample_weight), **existing}

    def estimator(self, bindings: Mapping[Any, Any], *, rows=None):
        est = _clone_model(self.model)
        if bindings:
            est._config = est._config.with_value(level_bindings=tuple(bindings.items()))
        return est

    def fit_summary(self, est, fit_mode: str) -> dict[str, Any]:
        # Under a method that searches the smoothing (fit_reml, fit_ncv) the
        # fold's convergence is its search's as well as its final coefficient
        # fit's: PIRLS converging at lambdas the search never settled is not a
        # converged fold.
        column = search_iteration_column(fit_mode)
        search = None if column is None else getattr(est, "_reml_result", None)
        summary = {
            "converged": bool(est._result.converged) and (search is None or bool(search.converged)),
            "n_iter": est._result.n_iter,
            "effective_df": est._result.effective_df,
        }
        if column is not None:
            summary[column] = 0 if search is None else int(search.n_reml_iter)
        return summary

    def live_lambdas(self, est) -> dict[str, float] | None:
        # A model with no REML-eligible groups legitimately fits without
        # smoothing selection (``_reml_result`` is None): nothing to warm-start.
        return None if getattr(est, "_reml_result", None) is None else live_reml_lambdas(est)

    def row_costs(self, est, X, y, sample_weight, offset) -> NDArray[np.float64]:
        """Each row's weighted unit deviance; NaN for a row with no mean, which ranks it."""
        from superglm.model.base import predict_priced, score_rows

        mu, held = score_rows(est, X, offset, y, sample_weight, predict_priced(est, X, offset))
        unit = est._distribution.deviance_unit(np.asarray(y, dtype=np.float64), mu)
        costs = unit if sample_weight is None else np.asarray(sample_weight) * unit
        if held is None:
            return costs
        weights = np.ones(unit.shape) if sample_weight is None else sample_weight
        return held.patched(costs, held.weighted_deviance(weights))

    def predict(self, est, X, offset) -> NDArray[np.float64]:
        """``est.predict``, without its warning for rows with no mean: ``cross_validate`` names
        them once, by their position in the whole frame."""
        from superglm.model.base import predict_priced

        return predict_priced(est, X, offset)

    def no_value_rows(self, est, predictions) -> NDArray[np.bool_]:
        """The rows of ``predict``'s values that have no mean (``base.unpriced_rows``)."""
        return unpriced_rows(est, predictions)

    def curve_similarity(self, estimators, X, sample_weight, offset) -> dict[str, Any]:
        from superglm.plotting.curve_similarity import build_cv_curve_similarity

        return build_cv_curve_similarity(
            models=estimators,
            X=X,
            sample_weight=sample_weight,
            n_points=200,
            offset=offset,
        )


#: Fit method used when an incremental mode has no previous fold model to update.
_FITTED_BY = {"update": "fit_reml"}


def search_iteration_column(fit_mode: str) -> str | None:
    """Return the fold-table column for a fit method's smoothing-search steps, or ``None``.

    Derived from ``fit_method.FIT_METHODS``: ``n_reml_iter`` for ``fit_reml`` and ``update``,
    ``n_ncv_iter`` for ``fit_ncv``, and ``None`` for ``fit``.
    """
    criterion = FIT_METHODS[cast(FitMethod, _FITTED_BY.get(fit_mode, fit_mode))].criterion
    return None if criterion is None else f"n_{criterion}_iter"


def fold_adapter(model) -> _GLMFolds | LSSFolds:
    """What ``cross_validate`` and the editor's Run CV read of ``model``'s folds."""
    from superglm.distributional.splice import Splice

    if isinstance(model, Splice):
        from superglm.distributional.splice_folds import SpliceFolds

        return SpliceFolds(model, fold_adapter)
    return LSSFolds(model) if isinstance(model, SuperLSS) else _GLMFolds(model)


def _take_offset(offset, rows: NDArray):
    """``offset`` at ``rows``: an array, Series (sliced positionally), or arrays by parameter."""
    if offset is None:
        return None
    if isinstance(offset, Mapping):
        return {
            name: values.iloc[rows] if isinstance(values, pd.Series) else values[rows]
            for name, values in offset.items()
        }
    if isinstance(offset, pd.Series):
        return offset.iloc[rows]
    return offset[rows]


def _held_out_predictions(
    folds, est, frame, rows, offset, sample_weight
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """A fold's out-of-fold predictions, where a row its fit drops cannot fail the fold.

    Such a row can hold a label nothing was fitted on. It reads NaN when it alone cannot be
    priced, and the other rows it shares a fold with are unaffected; a row the fit keeps raises
    as ``predict`` does. Return the predictions and local indices of unpriceable dropped rows.
    """
    try:
        return (
            folds.predict(est, frame.take_rows(rows), _take_offset(offset, rows)),
            np.empty(0, dtype=np.intp),
        )
    except ValueError:
        kept = None if sample_weight is None else np.asarray(sample_weight) > 0.0
        if not folds.drops_zero_weight_rows or kept is None or kept.all():
            raise
    predictions = np.full((len(rows), *folds.prediction_shape), np.nan)
    positions = rows[kept]
    predictions[kept] = folds.predict(
        est, frame.take_rows(positions), _take_offset(offset, positions)
    )
    for local in np.flatnonzero(~kept):
        row = rows[local : local + 1]
        with contextlib.suppress(ValueError):
            predictions[local] = folds.predict(
                est, frame.take_rows(row), _take_offset(offset, row)
            )[0]
    missing_rows = np.isnan(predictions).reshape(len(rows), -1).any(axis=1)
    unpriced = np.flatnonzero(~kept & missing_rows)
    return predictions, unpriced


def _resolve_scorers(
    scoring: str | Callable | Sequence[str | Callable],
    builtin: Mapping[str, Callable] = _BUILTIN_SCORERS,
) -> dict[str, Callable]:
    """Normalize *scoring* into a {name: callable} dict, naming scorers from ``builtin``."""
    if isinstance(scoring, str):
        scoring = (scoring,)
    elif callable(scoring) and not isinstance(scoring, list | tuple):
        scoring = (scoring,)

    resolved: dict[str, Callable] = {}
    unnamed_count = 0
    for s in scoring:
        if isinstance(s, str):
            if s not in builtin:
                raise ValueError(
                    f"Unknown scorer {s!r}. Built-in scorers: {list(builtin)}. Or pass a callable."
                )
            resolved[s] = builtin[s]
        elif callable(s):
            name = getattr(s, "__name__", None) or f"scorer_{unnamed_count}"
            if name in resolved:
                unnamed_count += 1
                name = f"{name}_{unnamed_count}"
            resolved[name] = s
            unnamed_count += 1
        else:
            raise TypeError(f"Scorer must be a string or callable, got {type(s)}")

    if not resolved:
        raise ValueError("scoring must contain at least one scorer")
    return resolved


# ── Main function ─────────────────────────────────────────────────


def cross_validate(
    model,
    X: FrameLike,
    y: NDArray,
    *,
    cv,
    sample_weight: NDArray | None = None,
    offset: NDArray | Mapping[str, NDArray] | None = None,
    groups: NDArray | None = None,
    fit_mode: str | None = None,
    scoring: str | Callable | Sequence[str | Callable] | None = None,
    return_estimators: bool = False,
    return_oof: bool = False,
    error_score: float | str = np.nan,
    fit_kwargs: Mapping[str, Any] | None = None,
    warm_start: bool | None = None,
    truncation: BoundPair = None,
    censored: CensoredRows = None,
) -> CrossValidationResult:
    """Cross-validate a SuperGLM, SuperLSS or Splice model with a pluggable splitter.

    Parameters
    ----------
    model : SuperGLM, SuperLSS or Splice
        An unfitted (or fitted) model. A fresh clone is created for each fold;
        the input model is never mutated. For a ``Splice``, each fold refits
        the body, exceedance model (when ``method="split"``) and tail on its
        training rows at the declared threshold, tail family and method, then
        scores the whole spliced distribution on held-out rows. A splice built
        with ``Splice.from_models`` or edited in the editor is refitted from
        its declared piece templates without hand edits, and a splice fitted
        with censored rows is refused. For a ``Splice``, any pandas Series
        passed as ``y``, ``sample_weight`` or ``groups`` must match ``X``'s
        index in row order; arrays are read by position. A fold whose training
        rows leave a piece with nothing to fit (such as no rows above the
        threshold) fails under ``error_score``.
    X : pandas or eager Polars DataFrame
        Feature matrix.
    y : array-like
        Response variable.
    cv : splitter
        Object with a ``.split(X, y, groups)`` method yielding
        ``(train_idx, test_idx)`` tuples. Any sklearn splitter works.
        :class:`~superglm.WalkForward` trains on past dates and tests on later
        dates, reading them from the model's ``cluster=`` column or from
        ``groups``.
    sample_weight : array-like, optional
        Sliced per fold; splitters operate on the physical compact rows, and
        they are read under the model's declared ``weight_semantics``. Under
        ``"frequency"``, integer values are likelihood-equivalent to literal
        row replication
        within a fixed train/validation partition and fixed feature geometry.
        Under ``"prior"`` they state a precision,
        ``Var(Y_i) = phi * V(mu_i) / w_i``; a Tweedie fit additionally
        requires them finite and strictly positive.
    offset : array-like, optional
        SuperGLM offset term, sliced per fold. For SuperLSS, declare
        ``offset=`` on its predictor helpers; for Splice, declare offsets on
        its predictor helpers, with ``exceedance_offset=``, or with
        ``offsets=`` on ``Splice``. Passing ``offset=`` here is refused for
        both. The clones slice declared arrays for training and replace them
        with held-out values for scoring; column sources resolve from each
        fold's frame.
    groups : array-like, optional
        Group labels forwarded to ``cv.split()``. Under ``fit_mode="fit_ncv"``
        they are also sliced to each fold's training rows and passed to its
        ``fit_ncv`` as ``groups``, so each group of the fold is held out in
        turn, or forwarded to the inner splitter ``fit_kwargs`` gives as
        ``cv``.
    fit_mode : {"fit", "fit_reml", "fit_ncv", "update"}, optional
        Which fit method to call on each fold estimator. ``"fit"`` (default for
        a ``SuperGLM``) holds the smoothing parameters fixed; ``"fit_reml"``
        selects them again on each fold's training rows by REML; ``"fit_ncv"``
        (``SuperGLM`` only; raises ``ValueError`` for ``SuperLSS``, ``Splice``
        or unsupported model settings before any fold runs) runs a full
        :meth:`SuperGLM.fit_ncv <superglm.SuperGLM.fit_ncv>` smoothing search
        on each fold's training rows.
        Under ``"fit_ncv"``, outer ``groups`` are sliced to each fold's
        training rows so each training group is held out in turn by default,
        ``fit_kwargs={"cv": inner}`` holds out inner folds instead (with sliced
        ``groups`` forwarded to ``inner.split``), and omitting both holds out
        single rows; ``fit_kwargs`` cannot set ``groups`` or ``neighbours``.
        ``warm_start`` defaults to ``False`` under ``"fit_ncv"``,
        ``fold_scores`` adds ``n_ncv_iter`` and ``warm_started`` (with
        ``converged`` requiring both the search and the final coefficient fit
        to converge), and a refusal that depends on a fold's rows fails that
        fold only (setting its scores to ``error_score`` and logging the fold,
        or raising with a note naming the fold when ``error_score="raise"``).
        See :doc:`Choose smoothing by held-out prediction </how-to/choose-smoothing-by-holdout>`.
        ``"update"`` (``SuperGLM`` only) fits the first fold with ``fit_reml``
        and builds each later fold from the previous fold via
        :meth:`SuperGLM.update <superglm.SuperGLM.update>`, passing only the
        rows from newly added labels (and ``last=`` when earlier labels are
        dropped). This reproduces the nightly update workflow with the first
        fold's knots and ranges. The model must be compatible with ``update()``
        and the training folds must progress in whole labels — new labels added
        at the end and old ones dropped only from the start, as drawn by
        :class:`~superglm.WalkForward` — or ``ValueError`` is raised. After a
        failed fold, the next fold fits afresh with ``fit_reml``.
        ``fit_kwargs`` are passed to ``fit_reml`` and replayed on every update,
        while ``warm_start`` is ignored. See
        :doc:`Test a forecast over time </how-to/test-a-forecast-over-time>`.
        A ``SuperLSS`` has no configured smoothing to hold fixed, so its
        default is ``"fit_reml"``, or ``"fit"`` when ``fit_kwargs`` gives
        ``lambdas``. On an unfitted ``SuperLSS`` with smooth terms, ``"fit"``
        needs those ``lambdas``: without them every fold fails, and each
        failure is logged.
        A ``Splice`` follows the same rules, with ``lambdas`` keyed like
        ``splice.lambdas_`` (for example ``"body.mean:age"``,
        ``"exceedance.age"`` and ``"tail.scale:age"``).
    scoring : str, callable, or sequence thereof, optional
        Metrics to evaluate. Built-in for a SuperGLM: ``"deviance"``, ``"nll"``,
        ``"gini"``; ``"deviance"`` by default. Built-in for a SuperLSS:
        ``"nll"``, ``"crps"``, ``"gini"``, ``"actual_expected"``, all of them by
        default. A family with neither a closed-form CRPS nor a distribution
        function has no ``"crps"``, so it is left out by default and NaN if asked for. Vector families default
        to joint ``"nll"`` only and explicitly refuse scalar built-in scores;
        custom scalar callables receive the response in canonical component order.
        A SuperLSS has no single
        mean predictor to take a deviance of. Built-in
        deviance, NLL and CRPS divide their weighted totals by the likelihood
        size the declared contract implies: ``sum(sample_weight)`` under
        ``"frequency"``, the count of positive-weight rows under ``"prior"``, so
        the NLL of the two model types can be compared on the same folds.
        ``"actual_expected"`` is ``sum(w * y) / sum(w * mean)``. Gini remains a
        separately weighted ranking metric. For every model type, a fold whose total
        response is not positive has no Gini: it records NaN and the mean leaves
        it out, as it does a SuperLSS CRPS that cannot be resolved. Both are logged.
        A ``Splice`` uses the same four built-in metrics as ``SuperLSS``,
        evaluated on the whole spliced distribution, with ``sample_weight``
        read as whole-number counts.
        Callables must follow ``scorer(model, X, y, *, sample_weight, offset) -> float | dict``.
        A callable receives neither ``truncation`` nor ``censored``. Keep
        per-row bounds in extra columns of ``X`` that no term uses so the
        callable can read them from its ``X`` slice, for example
        ``model.scores(X, y, which=("log",), censored=X["capped"])["log"].mean()``.
    return_estimators : bool
        If True, keep the fitted model from each fold.
    return_oof : bool
        If True, collect out-of-fold predictions. For a SuperLSS, a held-out row of weight
        zero that cannot be predicted reads NaN, with a warning, and does not fail its fold.
        A held-out row with no predicted mean (``SuperGLM.predict``; for a SuperLSS, no
        value of a parameter) reads NaN, and one warning names every such row by its
        position in the frame.
    error_score : float or "raise"
        Value to assign when a fold fails. ``"raise"`` propagates the error. A score
        refused because held-out rows of positive weight have no predicted mean
        (``NoPredictedMeanError``) is assigned it too, with the reason in
        ``fold_scores``' ``"score refused"`` column; ``"raise"`` raises it, its
        ``positions`` those rows' positions in the frame (or, for a custom scorer
        that reads other rows, among the rows it read). That fold is not failed: it keeps its
        fit record, its estimator and its out-of-fold predictions, its other scores
        stand, and one warning says how many folds were scored.
    fit_kwargs : mapping, optional
        Extra keyword arguments for every fold's fit call, for example
        ``{"max_reml_iter": 100}``. ``sample_weight`` and ``offset`` come
        from the split and cannot be set here. ``truncation`` and ``censored``
        cannot be set here either; pass them as arguments to ``cross_validate``
        so they are sliced per fold.
        Under ``fit_mode="fit_ncv"``, ``cv`` is the inner splitter every fold
        reuses, and neither ``groups`` (pass it to ``cross_validate``, which
        slices it) nor ``neighbours`` (its positions refer to the whole frame)
        can be set.
    warm_start : bool, optional
        Under ``fit_mode="fit_reml"`` or ``"fit_ncv"``, start every fold after
        the first converged one from that fold's smoothing parameters
        (``lambda2_init``, or ``lambdas`` for a SuperLSS or Splice). Components frozen as
        flat start cold, with the rest of their penalty block. Each fold still
        searches to its own convergence test. ``True`` by default for a
        SuperGLM under ``"fit_reml"``, whose later folds then take fewer outer
        iterations. ``False`` by default under ``"fit_ncv"``: its held-out
        criterion can have more than one local minimum, and a fold started
        from another fold's smoothing need not reach the one its own rows
        choose from their own start. ``False`` by default for a SuperLSS or Splice: its
        Fellner-Schall search can take longer
        from another fold's parameters than from its own data-scaled start, and
        can reach its iteration limit. That argument in ``fit_kwargs`` takes
        precedence for every fold.
    truncation : (lower, upper), optional
        ``SuperLSS`` only. Truncation window ``(lower, upper]`` outside which
        each row could not have been recorded, read by position as in
        :meth:`SuperLSS.fit <superglm.SuperLSS.fit>`: each side may be
        ``None`` (open), a single number, or one number per row. Each fold is
        fitted on its training rows under their bounds and scored on its
        held-out rows under theirs. Refused for ``SuperGLM`` and ``Splice``.
    censored : bool, str, or array-like, optional
        ``SuperLSS`` only. Censoring flags per row (``True``/``"right"``,
        ``"left"``, or ``False``/``"none"``), read by position as in
        :meth:`SuperLSS.fit <superglm.SuperLSS.fit>` and sliced per fold with
        ``truncation``. When any positive-weight row is truncated or censored,
        ``"nll"`` is the default and the only built-in score: minus the log
        density or probability of what was observed, divided by the same
        likelihood size as for complete rows. The other built-in scores read a
        recorded limit as an observed outcome and are refused. Out-of-fold
        predictions describe the full, unbounded law via ``predict`` (the
        conditional mean, or the median for ``BoxCoxTLSS``). Bounds that
        exclude no mass on any positive-weight row count as absent — for
        example ``truncation=(None, None)``, ``censored=False``,
        ``truncation=(0, None)`` on a positive continuous family, or a lower
        bound below 0 on counts or ``TweedieLSS`` — leaving all built-in
        scores available. Malformed or mismatched bounds, responses outside
        their truncation window, rows assigned zero probability by the family,
        families that fit complete rows only, and folds whose training rows
        ``fit`` refuses for their bounds are all refused before the first fold
        is fitted. Refused for ``SuperGLM`` and ``Splice``.

    Returns
    -------
    CrossValidationResult
        Per-fold scores, mean/std aggregates, and optionally out-of-fold
        predictions and fitted estimators.

    Notes
    -----
    Everything a fit estimates is estimated inside its fold, and the scores
    read held-out rows only. ``std_scores`` describes how the folds spread; it
    is not a standard error of the mean, because folds share training rows
    (Bates, Hastie and Tibshirani, 2024).
    """
    # ── Validation ────────────────────────────────────────────────
    folds = fold_adapter(model)
    if not hasattr(cv, "split") or not callable(cv.split):
        raise TypeError("cv must be a splitter object with a .split() method")

    fit_kwargs = dict(fit_kwargs or {})
    if fit_mode is None:
        fit_mode = folds.default_fit_mode(fit_kwargs)
    if fit_mode not in ("fit", "fit_reml", "fit_ncv", "update"):
        raise ValueError(
            f"fit_mode must be 'fit', 'fit_reml', 'fit_ncv' or 'update', got {fit_mode!r}"
        )
    if fit_mode == "fit_ncv" and isinstance(model, _law_models()):
        raise ValueError(
            "fit_mode='fit_ncv' chooses a SuperGLM's smoothing by held-out prediction, and a "
            f"{type(model).__name__} has no fit_ncv; use fit_mode='fit_reml' to choose its "
            "smoothing in each fold"
        )
    folds.refuse_fit(fit_mode, fit_kwargs)
    misplaced = {"truncation", "censored"} & set(fit_kwargs)
    if folds.bounds_refusal and (misplaced or truncation is not None or censored is not None):
        raise ValueError(folds.bounds_refusal)
    reserved_fit_kwargs = misplaced or {"sample_weight", folds.offset_argument} & set(fit_kwargs)
    if reserved_fit_kwargs:
        sliced = "truncation and censored" if misplaced else "sample_weight and offset"
        raise ValueError(
            f"fit_kwargs cannot set {sorted(reserved_fit_kwargs)}: cross_validate slices "
            f"{sliced} per fold; pass them as its own arguments"
        )
    # The column of the smoothing search's steps; None under fit, which searches nothing.
    search_column = search_iteration_column(fit_mode)
    if warm_start is None:
        warm_start = folds.default_warm_start and fit_mode not in ("fit_ncv", "update")
    search_warm_start = (
        warm_start
        and search_column is not None
        and fit_mode != "update"
        and folds.warm_argument not in fit_kwargs
    )
    warm_lambdas: dict[str, float] | None = None

    frame = as_eager_frame(X)
    if folds.rows_by_label:
        from superglm.model.input_validation import check_offset_index

        for name, values in (("y", y), ("sample_weight", sample_weight), ("groups", groups)):
            check_offset_index(values, frame, name=name)
    y = folds.canonicalize_response(y, frame)
    n = len(y)

    if sample_weight is not None:
        try:
            raw_weight = np.asarray(sample_weight)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("sample_weight must be a numeric one-dimensional array") from exc
        if raw_weight.ndim != 1:
            raise ValueError("sample_weight must be one-dimensional")
        if len(raw_weight) != n:
            raise ValueError(f"sample_weight length {len(raw_weight)} != y length {n}")
        if np.iscomplexobj(raw_weight) or getattr(raw_weight.dtype, "kind", None) in {"M", "m"}:
            raise ValueError("sample_weight must contain only real numeric values")
        try:
            sample_weight = np.asarray(raw_weight, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("sample_weight must contain only real numeric values") from exc
        if not np.all(np.isfinite(sample_weight)):
            raise ValueError("sample_weight must contain only finite values")
        if folds.weights_must_be_positive():
            if np.any(sample_weight <= 0.0):
                raise ValueError("Tweedie sample_weight must be strictly positive")
        elif np.any(sample_weight < 0.0):
            raise ValueError("sample_weight must be nonnegative")

    if isinstance(folds, _GLMFolds):
        y, weights = rows_of(model, y, sample_weight)
        sample_weight = None if sample_weight is None else weights

    offset = folds.prepare_offset(offset, frame, sample_weight)

    if groups is not None:
        groups = labels_given(groups)
        if len(groups) != n:
            raise ValueError(f"groups length {len(groups)} != y length {n}")

    row_weights = np.ones(len(frame)) if sample_weight is None else sample_weight
    given = truncation, censored, y, row_weights
    bounds = folds.row_bounds(*given) if isinstance(folds, LSSFolds) else None
    default = folds.default_scoring if bounds is None else ("nll",)
    scorers = _resolve_scorers(default if scoring is None else scoring, folds.scorers)
    folds.validate_scorers(scorers, bounds)
    score_names = list(scorers.keys())

    walk = on_table(cv, model, frame, groups, row_weights) if isinstance(cv, WalkForward) else None
    # One level vocabulary for every fold, resolved before the split, so a level
    # missing from a training fold does not fail it at predict time.
    level_bindings = folds.level_bindings(
        frame, sample_weight if walk is None else walk.before_any_test(row_weights), offset
    )
    # A model that cannot be copied is refused here, not once per fold.
    folds.estimator(level_bindings)

    updates = (
        Updates(
            model,
            type(cv).__name__,
            frame,
            groups,
            row_weights,
            rolls=walk is not None and walk.rolls,
        )
        if fit_mode == "update"
        else None
    )
    # What says how a fold's fit began, under a method that searches the smoothing.
    began = "warm_started" if updates is None else "updated"

    # ── Fold loop ─────────────────────────────────────────────────
    fold_records: list[dict[str, Any]] = []
    fold_indices_list: list[tuple[NDArray, NDArray]] = []
    estimators_list: list | None = [] if return_estimators else None
    oof: NDArray | None = np.full((n, *folds.prediction_shape), np.nan) if return_oof else None
    unpriced_oof = np.zeros(n, dtype=bool) if return_oof else None
    # A SuperGLM's held-out row with no predicted mean reads NaN, named once below.
    no_mean_oof = np.zeros(n, dtype=bool) if return_oof else None
    pooled_numerators: dict[str, float] = {
        name: 0.0 for name in score_names if name in folds.pooled_parts
    }
    pooled_denominators: dict[str, float] = {
        name: 0.0 for name in score_names if name in folds.pooled_parts
    }
    # Score columns a callable wrote last in some scored fold are not built-in,
    # whatever their name; a fold that failed partway is left out.
    not_built_in = {
        name for name, scorer in scorers.items() if scorer is not folds.scorers.get(name)
    }
    # A fold whose estimator reaches no caller (none returned, every scorer built in) is
    # fitted for its scores alone: its fit names no kept near-copy (``reml_finalize``).
    scored_only = not return_estimators and not not_built_in

    n_failed = 0
    # (fold, score) pairs whose score was refused: they read ``error_score`` and leave the means.
    refused_cells: set[tuple[int, str]] = set()
    splits = (walk or cv).split(X, y, groups)
    if walk is None:  # Copy each fold's indices: a splitter may reuse one buffer.
        splits = ((np.array(train), np.array(test)) for train, test in splits)
    if bounds is not None:
        # Materialise folds to refuse bounded training rows that fit() rejects before any fit.
        splits = list(splits)
        bounds.refuse_training_rows(model, splits)
    for fold_i, (train_idx, test_idx) in enumerate(splits):
        # WalkForward folds are already read-only views of one shared index array; avoid copying.
        fold_indices_list.append((train_idx, test_idx))

        record: dict[str, Any] = {
            "fold": fold_i,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            **({} if walk is None else walk.ends(fold_i)),
        }
        # Kept outside the per-fold try block: sequence and compatibility refusals invalidate the
        # whole cross_validate call rather than failing a single fold.
        if updates is not None:
            train_idx = updates.rows_to_fit(fold_i, train_idx)

        # Slice data
        X_train = frame.take_rows(train_idx)
        X_test = frame.take_rows(test_idx)
        y_train = y[train_idx]
        y_test = y[test_idx]
        sw_train = sample_weight[train_idx] if sample_weight is not None else None
        sw_test = sample_weight[test_idx] if sample_weight is not None else None
        off_train = _take_offset(offset, train_idx)
        off_test = _take_offset(offset, test_idx)

        try:
            fold_unpriced = None
            # Clone and fit
            est = folds.estimator(level_bindings, rows=train_idx)
            if scored_only:
                est._scored_only = True
            t0 = time.perf_counter()
            fit_fn = getattr(est, _FITTED_BY.get(fit_mode, fit_mode))
            fold_kwargs = {**folds.fold_fit_kwargs, **fit_kwargs}
            updating = updates is not None and updates.model is not None
            if updates is not None and updating:
                est, fit_fn, fold_kwargs = updates.step()
            # An empty mapping starts nothing warm (every component of the
            # first converged fold was left on a flat plateau): those folds
            # keep the model's own configured start, and read cold.
            warm_this_fold = bool(search_warm_start and warm_lambdas)
            if warm_this_fold:
                fold_kwargs[folds.warm_argument] = warm_lambdas
            if fit_mode == "fit_ncv" and groups is not None:
                fold_kwargs["groups"] = groups[train_idx]
            fit_fn(
                X_train,
                y_train,
                sample_weight=sw_train,
                **folds.fit_offset_kwargs(off_train),
                **({} if bounds is None else bounds.at(train_idx)),
                **fold_kwargs,
            )
            record["fit_time_s"] = time.perf_counter() - t0
            record.update(folds.fit_summary(est, fit_mode))
            if search_column is not None:
                record[began] = warm_this_fold or updating
                if search_warm_start and warm_lambdas is None and record["converged"]:
                    warm_lambdas = folds.live_lambdas(est)

            # Score
            t1 = time.perf_counter()
            written_by_builtin: dict[str, bool] = {}
            fold_parts: dict[str, tuple[float, float]] = {}
            for sname, sfn in scorers.items():
                try:
                    pooled_fn = folds.pooled_parts.get(sname)
                    if pooled_fn is not None and sfn is folds.scorers.get(sname):
                        # One evaluation per fold: the per-fold score is the pooled
                        # parts' quotient. Only the built-in scorer itself takes
                        # this route, never a custom callable of the same name.
                        numerator, denominator = pooled_fn(
                            est,
                            X_test,
                            y_test,
                            sample_weight=sw_test,
                            offset=off_test,
                            **({} if bounds is None else bounds.at(test_idx)),
                        )
                        record[sname] = parts_ratio(numerator, denominator)
                        written_by_builtin[sname] = True
                        fold_parts[sname] = (numerator, denominator)
                        continue
                    result = sfn(
                        est,
                        X_test,
                        y_test,
                        sample_weight=sw_test,
                        offset=off_test,
                    )
                    if isinstance(result, dict):
                        for k, v in result.items():
                            if k in _RESERVED_COLUMNS:
                                raise ValueError(
                                    f"Scorer returned reserved column name {k!r}. "
                                    f"Reserved: {_RESERVED_COLUMNS}"
                                )
                            record[k] = v
                        written_by_builtin.update(dict.fromkeys(result, False))
                    else:
                        record[sname] = float(result)
                        written_by_builtin[sname] = sfn is folds.scorers.get(sname)
                        pooled_fn = folds.pooled_parts.get(sname)
                        if pooled_fn is not None and written_by_builtin[sname]:
                            fold_parts[sname] = pooled_fn(
                                est,
                                X_test,
                                y_test,
                                sample_weight=sw_test,
                                offset=off_test,
                            )
                except NoPredictedMeanError as refused:
                    # A score refused because held-out rows of positive weight have no mean
                    # is that score's failure, not the fold's: the fit, its estimator and its
                    # out-of-fold predictions stand. The rows are named in the whole frame.
                    exc = refusal_in_frame(
                        refused, est, X_test, off_test, sw_test, test_idx, n, fold_i
                    )
                    if error_score == "raise":
                        raise exc from refused
                    logger.warning(
                        f"Fold {fold_i}: {sname} refused: {exc} Setting it to {error_score}."
                    )
                    record[sname] = error_score
                    record.setdefault(REFUSED_COLUMN, str(exc))
                    refused_cells.add((fold_i, sname))
            record["score_time_s"] = time.perf_counter() - t1

            # OOF predictions
            if oof is not None:
                predictions, fold_unpriced = _held_out_predictions(
                    folds, est, frame, test_idx, offset, sw_test
                )
                oof[test_idx] = predictions
                if no_mean_oof is not None:
                    # As ``oof``: a row a later fold holds out again takes that fold's reading.
                    # A zero-weight row no fitted row prices is counted on its own, below.
                    without = folds.no_value_rows(est, predictions)
                    without[fold_unpriced] = False
                    no_mean_oof[test_idx] = without

            # Only a fold that scored completely joins the pooled totals.
            for sname, (numerator, denominator) in fold_parts.items():
                pooled_numerators[sname] += numerator
                pooled_denominators[sname] += denominator

            if estimators_list is not None:
                estimators_list.append(est)
            not_built_in.update(
                name for name, built_in in written_by_builtin.items() if not built_in
            )
            if unpriced_oof is not None and fold_unpriced is not None:
                unpriced_oof[test_idx[fold_unpriced]] = True
            if updates is not None:
                updates.model = est

        except Exception as exc:
            if error_score == "raise":
                if fit_mode == "fit_ncv":
                    exc.add_note(f"cross_validate: raised in fold {fold_i}.")
                raise
            logger.warning(f"Fold {fold_i} failed: {exc!r}. Setting scores to {error_score}.")
            # Discard partial scores (including dict-scorer keys) and refusals from the failed fold.
            kept = _RESERVED_COLUMNS - {REFUSED_COLUMN}
            record = {name: value for name, value in record.items() if name in kept}
            refused_cells = {cell for cell in refused_cells if cell[0] != fold_i}
            n_failed += 1
            if updates is not None:
                updates.model = None
            record["fit_time_s"] = np.nan
            record["score_time_s"] = np.nan
            record["converged"] = False
            record["n_iter"] = 0
            record["effective_df"] = np.nan
            if search_column is not None:
                record[search_column] = 0
                record[began] = False
            for sname in score_names:
                record[sname] = error_score
            if estimators_list is not None:
                estimators_list.append(None)

        fold_records.append(record)

    unpriced_count = (
        int(np.count_nonzero(unpriced_oof & np.isnan(oof).reshape(n, -1).any(axis=1)))
        if unpriced_oof is not None and oof is not None
        else 0
    )
    if unpriced_count:
        warnings.warn(
            f"{unpriced_count} held-out rows of weight zero could not be predicted, so their out-of-fold "
            "predictions are NaN. They hold a value no row the fold fitted has; give them a level "
            "the fit saw, or leave them out of the frame.",
            stacklevel=2,
        )
    if no_mean_oof is not None and np.any(no_mean_oof):
        from superglm.model.base import _shown_positions

        positions = np.flatnonzero(no_mean_oof)
        warnings.warn(
            f"{positions.size} held-out rows have no predicted mean under their fold's model, "
            f"so their out-of-fold predictions are NaN (row positions "
            f"{_shown_positions(positions)}). Check those rows' levels and values.",
            stacklevel=2,
        )
    refused = [record for record in fold_records if REFUSED_COLUMN in record]
    if refused:
        numbers = ", ".join(str(record["fold"]) for record in refused)
        warnings.warn(
            f"cross_validate scored {len(fold_records) - len(refused) - n_failed} of "
            f"{len(fold_records)} folds. Fold{'s' if len(refused) > 1 else ''} {numbers} "
            f"refused a score because held-out rows of positive weight have no predicted mean "
            f"({refused[0][REFUSED_COLUMN]}) Those scores read "
            f"error_score={error_score!r} and are left out of mean_scores, std_scores and "
            "pooled_scores: the folds left out are the ones the model cannot predict, so compare "
            "runs on the same folds. Each such fold keeps its fit, its estimator and its "
            f"out-of-fold predictions, and fold_scores' {REFUSED_COLUMN!r} column says why.",
            stacklevel=2,
        )

    # ── Assemble result ───────────────────────────────────────────
    fold_scores = pd.DataFrame(fold_records)

    # Compute mean/std only over score columns that are present
    present_score_cols = [c for c in fold_scores.columns if c in score_names]
    # Also include any extra keys from dict-returning scorers
    extra_cols = [
        c for c in fold_scores.columns if c not in _RESERVED_COLUMNS and c not in present_score_cols
    ]
    all_score_cols = present_score_cols + extra_cols
    if n_failed:
        fold_scores.loc[fold_scores["fit_time_s"].isna(), extra_cols] = error_score

    def scored(column: str) -> pd.Series:
        """The folds' values of ``column``, without the ones refused."""
        left_out = [fold for fold, name in refused_cells if name == column]
        return fold_scores[column].drop(index=left_out)

    mean_scores = {c: float(scored(c).mean()) for c in all_score_cols}
    pooled_scores = {
        name: pooled_numerators[name] / pooled_denominators[name]
        for name in pooled_numerators
        if pooled_denominators[name] != 0.0
    }
    std_scores = {c: float(scored(c).std(ddof=0)) for c in all_score_cols}

    curve_similarity = None
    if estimators_list is not None:
        curve_similarity = folds.curve_similarity(estimators_list, X, sample_weight, offset)

    columns = _fingerprint_columns(model, frame)
    try:
        fingerprint = _data_fingerprint(frame, y, sample_weight, offset, columns, bounds)
    except (TypeError, ValueError):
        # The recipe version beside no fingerprint tells a consumer the columns
        # could not be hashed, not that the result is older.
        fingerprint = None

    return CrossValidationResult(
        fold_scores=fold_scores,
        mean_scores=mean_scores,
        pooled_scores=pooled_scores,
        std_scores=std_scores,
        fold_indices=fold_indices_list,
        curve_similarity=curve_similarity,
        oof_predictions=oof,
        estimators=estimators_list,
        n_rows=n,
        data_fingerprint=fingerprint,
        splitter=type(cv).__name__,
        fingerprint_columns=columns,
        fit_mode=fit_mode,
        fingerprint_version=FINGERPRINT_VERSION,
        builtin_scores=tuple(name for name in score_names if name not in not_built_in),
        warm_start=bool(warm_start),
        # A mapping argument (a lambda2_init) is copied too: the record must
        # not change when the caller later edits what it passed.
        fit_kwargs={
            key: dict(value) if isinstance(value, Mapping) else value
            for key, value in fit_kwargs.items()
        },
        refused_scores=tuple(sorted(refused_cells)),
        ncv_groups=(
            groups.copy() if fit_mode in ("fit_ncv", "update") and groups is not None else None
        ),
        bounded=bounds is not None,
    )
