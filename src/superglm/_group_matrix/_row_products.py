"""``X beta`` of a grouped design, every block added to the same few rows at a time.

:func:`row_products` is ``(X - 1 center') beta`` by column type, on the fit's threads.
:func:`row_adder` is the piece it is made of, for a caller that has more to do to each stretch of
rows than sum them: one group's share of ``rows[lo:hi]``, for the caller's own blocks.

The sums are those of ``matrix.matvec(part) - centre' part`` added block after block, bit for bit:
an adder evaluates the same expression a row, and each row adds its groups in design order,
whichever thread has it.

Not here: a design's Grams (``_group_matrix_execution``) and ``X' w`` (``DesignMatrix.rmatvec``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from superglm._parallel import ROW_BLOCK, on_pool_thread, pooled_row_blocks
from superglm._row_arrays import row_array

from ._group_matrix_core import CategoricalGroupMatrix, DenseGroupMatrix, RandomEffectGroupMatrix
from ._group_matrix_discretized import (
    DiscretizedSplineCategoricalGroupMatrix,
    DiscretizedSSPGroupMatrix,
    DiscretizedTensorGroupMatrix,
    SupportCompressedSplineCategoricalGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)
from ._group_matrix_kernels import _add_centred_column, _add_level_rows, _add_levels, _native
from ._level_partition import has_ascending_rows

# Rows of a dense block centred at a time: the partition a dense product rounds by, so
# ``ROW_BLOCK`` is a whole number of them.
DENSE_ROWS = 8192

#: Adds rows ``lo`` to ``hi`` of one group's product into ``rows``, which holds those rows alone.
RowAdder = Callable[[NDArray, int, int], None]

# By exact type: a subclass may have its own product.
_LEVEL_TABLES = (
    CategoricalGroupMatrix,
    RandomEffectGroupMatrix,
    DiscretizedSSPGroupMatrix,
    SupportCompressedSSPGroupMatrix,
    DiscretizedTensorGroupMatrix,
)
_ONE_LEVEL_TABLES = (
    DiscretizedSplineCategoricalGroupMatrix,
    SupportCompressedSplineCategoricalGroupMatrix,
)


def _checked(inside: bool) -> None:
    if not inside:
        raise IndexError("a design column's row code lies outside its table of levels")


def _shifted(levels: NDArray, shift: float) -> NDArray:
    """A table less ``shift`` in its own dtype, as the product's rows would be, then float64."""
    return _native(np.asarray(levels - shift, dtype=np.float64))


def row_adder(matrix, part: NDArray, centre: NDArray | None) -> RowAdder | None:
    """What adds ``(X_g - 1 centre') part`` to a stretch of rows; ``None`` for a type that has none.

    ``centre=None`` is ``X_g part``. A code outside its table raises ``IndexError``.
    """
    kind = type(matrix)
    shift = 0.0 if centre is None else float(centre @ part)
    if kind in _LEVEL_TABLES:
        table = matrix.matvec_levels(part)
        if table is None or table[1].shape != (matrix.shape[0],):
            return None
        levels, codes = _shifted(table[0], shift), _native(table[1])

        def add_levels(rows: NDArray, lo: int, hi: int) -> None:
            _checked(_add_levels(rows, levels, codes, lo))

        return add_levels
    if (
        kind in _ONE_LEVEL_TABLES
        and has_ascending_rows(matrix)
        and matrix.bin_idx_level.shape == matrix.row_idx.shape
    ):
        levels = _shifted(matrix.B_unique @ (matrix.R_inv @ part), shift)
        level_rows, codes = _native(matrix.row_idx), _native(matrix.bin_idx_level)

        def add_level_rows(rows: NDArray, lo: int, hi: int) -> None:
            _checked(_add_level_rows(rows, levels, 0.0 - shift, level_rows, codes, lo))

        return add_level_rows
    if kind is DenseGroupMatrix and centre is not None:
        values = matrix.M
        if values.shape[1] == 1 and values.dtype == np.float64:
            column, offset, slope = _native(values[:, 0]), float(centre[0]), float(part[0])
            return lambda rows, lo, hi: _add_centred_column(rows, column, offset, slope, lo)

        def add_dense(rows: NDArray, lo: int, hi: int) -> None:
            for start in range(lo, hi, DENSE_ROWS):
                stop = min(start + DENSE_ROWS, hi)
                rows[start - lo : stop - lo] += np.dot(values[start:stop] - centre, part)

        return add_dense
    return None


def row_products(
    matrices: Sequence, n_rows: int, beta: NDArray, center: NDArray | None = None
) -> NDArray:
    """``(X - 1 center') beta``, or ``X beta`` with no ``center``."""
    result = row_array(n_rows)

    def clear(rows: NDArray, lo: int, hi: int) -> None:
        rows.fill(0.0)

    run: list[RowAdder] = [clear]
    first = 0
    for matrix in matrices:
        last = first + matrix.shape[1]
        part = beta[first:last]
        centre = None if center is None else center[first:last]
        first = last
        adder = row_adder(matrix, part, centre)
        if adder is not None:
            run.append(adder)
            continue
        # A whole product: the groups before it go in first, so that each row adds in design order.
        _add_run(result, run)
        run = []
        whole = matrix.matvec(part)
        result += whole if centre is None else whole - float(centre @ part)
    _add_run(result, run)
    return result


def _add_run(result: NDArray, run: list[RowAdder]) -> None:
    """Add consecutive groups' rows into ``result``, a block of rows to a thread."""
    if not run:
        return

    def add(lo: int, hi: int) -> None:
        rows = result[lo:hi]
        for adder in run:
            adder(rows, lo, hi)

    n_rows = len(result)
    if n_rows <= ROW_BLOCK or on_pool_thread():
        add(0, n_rows)
        return
    # Long blocks: a group's kernel then outlasts the call that hands it over under the GIL.
    pooled_row_blocks(add, n_rows, ROW_BLOCK, item_bytes=8 * ROW_BLOCK, kernels=(_add_levels,))
