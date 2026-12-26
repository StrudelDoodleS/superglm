"""Arrays as long as a fit's rows, allocated without asking Linux for huge pages.

``as_numbers`` reads a column as float64 with blanks as ``NaN`` and dates or durations in
seconds; ``holds_dates`` reports whether a column holds dates or durations. Both import pandas
only for object-dtype columns.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

# The bytes from which NumPy asks Linux to back an array by huge pages.
_HUGE_PAGE_BYTES = 1 << 22
# Counts per second for each date and duration unit.
PER_SECOND = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}
# Seconds from 1970-01-01 to the end of year 9999 (the limit of Python's datetime).
LAST_SECOND = 253_402_300_800


def row_array(*shape: int, dtype: type | np.dtype = np.float64) -> NDArray[Any]:
    """An uninitialised C-ordered array, as long as the rows, for its owner to fill.

    NumPy asks Linux to back an array of 4 MB or more by huge pages, and where memory is
    fragmented every first write to one then waits for the kernel to look for a page, far
    longer than a pooled section takes to fill it. Compiled code's allocator does not ask.
    A row-length temporary is better not formed: a block of rows at a time needs no array
    that long, and stays in a core's cache.
    """
    kind, count = np.dtype(dtype), math.prod(shape)
    if count * kind.itemsize < _HUGE_PAGE_BYTES:
        return np.empty(shape, dtype=kind)
    from superglm._group_matrix._group_matrix_kernels import _uninitialised

    doubles = _uninitialised(-(-count * kind.itemsize // 8))
    if kind != np.float64:
        doubles = doubles.view(kind)[:count]
    return doubles.reshape(shape)


def frozen(values: NDArray) -> NDArray[Any]:
    """``values`` read-only, over a buffer no caller can make writable: for the array's only
    owner to hand over, where a copy into immutable bytes would keep it from change."""
    return np.asarray(memoryview(values).toreadonly())


def is_frozen(values: NDArray) -> bool:
    """Whether no caller can make ``values`` writable: :func:`frozen`, or over ``bytes``."""
    base: object = values
    while isinstance(base, np.ndarray):
        if base.flags.writeable:
            return False
        base = base.base
    return isinstance(base, bytes) or (isinstance(base, memoryview) and base.readonly)


def row_blocks(n_rows: int, size: int = 2**16) -> Iterator[slice]:
    """Consecutive blocks of rows, for a pass whose temporaries would be as long as the rows."""
    for start in range(0, n_rows, size):
        yield slice(start, min(start + size, n_rows))


def row_take(values: NDArray, index: NDArray[np.intp]) -> NDArray[Any]:
    """``values[index]`` for a vector and positions inside it, in a :func:`row_array`."""
    out = row_array(len(index), dtype=values.dtype)
    # NumPy buffers the result under its bounds-checking mode.
    return np.take(values, index, out=out, mode="clip")


def holds_dates(values: NDArray) -> bool:
    """Return whether ``values`` holds NumPy, Python, or pandas dates or durations."""
    if values.dtype != object:
        return values.dtype.kind in "mM"
    import pandas as pd

    kinds = ("date", "datetime", "datetime64", "timedelta", "timedelta64")
    return pd.api.types.infer_dtype(values, skipna=True) in kinds


def as_numbers(values: Any, unit: str | None = "s") -> NDArray[np.float64]:
    """Return ``values`` as float64 with blanks as ``NaN`` and dates or durations in ``unit``.

    Dates are measured since 1970-01-01 and produce the same float64 values regardless of the
    input unit or container. Pass ``unit=None`` to keep the column's own raw integer counts
    (matching models saved by 0.45.0 or earlier); raises ``TypeError`` if the column has no
    sub-day unit (whole days or date objects) or carries a time zone.
    """
    values = np.asarray(values)
    if not holds_dates(values):
        if values.dtype == object:
            import pandas as pd

            values = np.where(pd.isna(values), np.nan, values)
        return np.asarray(values, dtype=np.float64)
    if values.dtype == object or np.datetime_data(values.dtype)[0] not in PER_SECOND:
        if unit is None:
            raise TypeError(
                "the model has no record of the unit of its dates, and this column holds "
                "whole days or date objects; convert it to the fit's unit, such as "
                ".astype('datetime64[us]'), or refit the model"
            )
        values = _with_a_unit(values)
    own = np.datetime_data(values.dtype)[0]
    counts, have, want = values.astype(np.int64), PER_SECOND[own], PER_SECOND[unit or own]
    if want >= have:
        read = counts * float(want // have)
    else:
        whole, part = np.divmod(counts, have // want)
        read = whole + part / (have // want)
    return np.where(np.isnat(values), np.nan, read)


def label_values(values: Any, levels: Iterable[Any] = ()) -> Any:
    """Return ``values`` ready to read as categorical labels, converting nanosecond dates and durations to microseconds.

    Python has no nanosecond datetime, so NumPy boxes ``datetime64[ns]`` and
    ``timedelta64[ns]`` values as integers; converting to microseconds keeps them as
    ``datetime`` or ``timedelta`` scalars. When ``levels`` contains ``int`` entries
    (as in saved models fitted with integer nanosecond labels), returns an object
    array of integers so those levels still match.
    """
    if getattr(values, "dtype", None) not in ("datetime64[ns]", "timedelta64[ns]"):
        return values
    old = any(type(level) is int for level in levels)
    return values.astype(object if old else f"{values.dtype.kind}8[us]")


def typed_end(end: Any) -> float:
    """Convert a scalar term boundary or knot to float, reading dates in seconds since 1970-01-01."""
    given = np.asarray([end])
    return float(as_numbers(given)[0] if holds_dates(given) else end)


def _with_a_unit(dates: NDArray) -> NDArray:
    """Convert whole-day or object date and duration arrays to unit-bearing NumPy arrays; refuses time zones."""
    if dates.dtype != object:
        return dates.astype(f"{dates.dtype.kind}8[s]")
    import pandas as pd

    lengths = pd.api.types.infer_dtype(dates, skipna=True).startswith("timedelta")
    found = pd.to_timedelta(dates) if lengths else pd.to_datetime(dates)
    if getattr(found, "tz", None) is not None:
        raise TypeError(
            "dates carry a time zone; remove it first, for example with "
            ".dt.tz_convert('UTC').dt.tz_localize(None)"
        )
    return found.to_numpy()
