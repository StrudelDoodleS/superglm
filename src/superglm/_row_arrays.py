"""Arrays as long as a fit's rows, allocated without asking Linux for huge pages.

``as_numbers`` reads a column as float64 with blanks as ``NaN``, loading pandas only for an
object column.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

# The bytes from which NumPy asks Linux to back an array by huge pages.
_HUGE_PAGE_BYTES = 1 << 22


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


def as_numbers(values: Any) -> NDArray[np.float64]:
    """Convert ``values`` to float64 with every blank as ``NaN``.

    Direct float conversion fails on pandas ``NA`` and maps ``NaT`` to ``-2**63``.
    """
    values = np.asarray(values)
    if values.dtype == object:
        import pandas as pd

        values = np.where(pd.isna(values), np.nan, values)
    if values.dtype.kind in "mM":
        return np.where(np.isnat(values), np.nan, values.astype(np.float64))
    return np.asarray(values, dtype=np.float64)
