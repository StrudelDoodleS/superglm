"""Small helpers shared by the distributional records and their payloads.

Each helper here has one definition. Records freeze what they hold with the
read-only copies, and payloads write JSON with the leaf helpers, so that every
module encodes a number the same way.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike
from superglm._row_arrays import row_array


def readonly(values: NDArray, dtype: type | np.dtype | None = None) -> NDArray:
    """Return an owned, write-protected copy of ``values`` (``dtype=None`` keeps its dtype)."""
    array = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


def readonly_float(values: NDArray) -> NDArray[np.float64]:
    """Return an owned, write-protected float64 copy of ``values``."""
    return readonly(values, np.float64)


def readonly_finite(values: NDArray, *, name: str) -> NDArray[np.float64]:
    """Return a write-protected float64 copy of ``values``, refusing non-finite or non-numeric input."""
    try:
        source = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite numeric values") from exc
    if source.flags.c_contiguous:
        result = row_array(*source.shape)
        result[...] = source
    else:
        result = np.array(source, copy=True)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite numeric values")
    result.setflags(write=False)
    return result


def frozen_float_mapping(
    values: Mapping[str, float],
    *,
    name: str,
    nonnegative: bool = False,
) -> Mapping[str, float]:
    """Return a read-only mapping of non-empty names to finite floats (optionally non-negative)."""
    if not isinstance(values, Mapping):
        raise TypeError(f"{name} must be a mapping")
    result: dict[str, float] = {}
    for key, value in values.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{name} keys must be non-empty strings")
        if isinstance(value, bool):
            raise ValueError(f"{name} values must be numeric, not bool")
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} values must be finite numeric values") from exc
        if not math.isfinite(numeric) or (nonnegative and numeric < 0.0):
            qualification = " finite non-negative" if nonnegative else " finite"
            raise ValueError(f"{name} values must be{qualification}")
        result[key] = numeric
    return MappingProxyType(result)


def json_number(value: Any) -> float | None:
    """One number of a JSON payload: a float, or ``None`` where it is not finite."""
    number = float(value)
    return number if math.isfinite(number) else None


def json_floats(values: Any) -> list[Any]:
    """Return nested lists of floats in which every non-finite value is ``None``."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim > 1:
        return [json_floats(row) for row in array]
    return [None if not np.isfinite(value) else float(value) for value in array]


def row_index(X: FrameLike | EagerFrame, n_observations: int) -> pd.Index:
    """Name payload rows as the caller's frame does, or by position for any other input."""
    if isinstance(X, pd.DataFrame):
        return X.index.copy()
    if isinstance(X, EagerFrame) and isinstance(X.native, pd.DataFrame):
        return X.native.index.copy()
    return pd.RangeIndex(n_observations)


def no_law_rows(family: Any, theta: NDArray, outside: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return a boolean mask of rows whose parameters all have values but form no valid law.

    Emits one warning when any such row exists. Applies only when ``family`` sets
    ``mean_needs_law``; returns all ``False`` otherwise.
    """
    if not len(theta) or not getattr(family, "mean_needs_law", False):
        return np.zeros(len(theta), dtype=bool)
    from superglm.model.base import warn_no_law

    lost = outside.any(axis=1)
    if np.any(lost):
        theta = np.array(theta)
        if np.all(borrow_law(theta)):
            return np.zeros(len(theta), dtype=bool)
    missing = ~family.has_law(theta) & ~lost
    warn_no_law(missing, family.no_law_reason)
    return missing


def donors(gone: NDArray[np.bool_]) -> NDArray[np.intp]:
    """Return donor row indices for ``gone`` rows by cycling through kept rows in turn.

    Spreads borrowed evaluations evenly across valid rows so one slow law is not
    evaluated for every missing row.
    """
    kept = np.flatnonzero(~gone)
    return kept[np.arange(np.count_nonzero(gone)) % len(kept)]


def borrow_law(
    rows: NDArray, *beside: NDArray, gone: NDArray[np.bool_] | bool = False, axis: int = 0
) -> NDArray[np.bool_]:
    """Overwrite lawless rows of ``rows`` along ``axis`` in place from valid rows (``donors``).

    Called only when at least one value is missing; returns the boolean mask of
    lawless rows — those with any NaN parameter (float64 overflow or underflow) or
    where ``gone`` is true. Cycling through valid rows' whole laws (and ``beside``
    arrays such as prior weights) avoids unsafe made-up stand-ins while keeping
    every row in place for row-varying amounts before the caller blanks masked
    results. When every row is lawless, nothing is written and callers skip law
    evaluation.
    """
    each = np.moveaxis(rows, axis, 0)
    gone = np.isnan(each).any(axis=tuple(range(1, each.ndim))) | gone
    if np.any(gone) and not np.all(gone):
        whose = donors(gone)
        for own in (each, *beside):
            own[gone] = own[whose]
    return gone


def require_laws(family: Any, theta: NDArray, positions: NDArray, n_rows: int, what: str) -> None:
    """Raise ``NoPredictedMeanError`` for ``what`` if any retained row forms no valid law.

    ``positions`` maps retained rows back to their indices among ``n_rows`` input rows.
    """
    from superglm.model.base import _no_mean_error, no_mean_warning_quiet

    with no_mean_warning_quiet():
        missing = no_law_rows(family, theta, np.zeros(theta.shape, dtype=bool))
    if np.any(missing):
        advice = f". {family.no_law_reason}".rstrip(".")
        raise _no_mean_error(positions[missing], n_rows, type(family).__name__, what, advice)
