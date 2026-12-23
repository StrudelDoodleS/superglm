"""Row quadratic forms of a nested factor on a grouped design.

Evaluates ``[1, x]' H^+ [1, x]`` for every active data row whose border levels
all carry prior weight, where ``H`` is the penalised Hessian with the intercept.
Multiplied by the working weight, this form is the row's leverage; multiplied by
the derivative of the working weight, it is needed by the REML gradient at every
outer iteration.

Only the entries of ``H^+`` on each row's non-zero columns enter the product
(the sparse inverse subset; Takahashi, Fagan and Chin 1973).  All rows of one
leaf share the columns of the eliminated chain, so each row is read as its
difference from one reference row of its leaf: the active row of largest
``|weights|``.  With ``k`` the reference's form, ``y`` its reduced border
entries (after the eliminated tree and intercept shares are removed), ``V`` the
border inverse for data rows and ``d`` the row's stored border entries less the
reference's, the form is ``k + 2 d' V y + d' V d``, a sum over the few entries
the two rows store.

In the seminorm ``V`` defines, ``d`` is the difference of two rows of the leaf.
By the triangle inequality each of the three terms, times the row's weight, is
at most four times the larger of the two rows' weighted forms, so no term is
much larger than the weighted forms themselves.  A border column that is
constant within the leaves drops out of ``d``; along such a column a nearly
unpenalised random effect makes ``V`` huge, and expanding about anything other
than a row of the leaf would have to cancel those huge terms.  Rounding in ``V``
itself still scales with the largest entry of ``V``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.random
from numba import njit  # type: ignore[import-untyped]
from numpy.typing import NDArray

from superglm._group_matrix._group_matrix_core import (
    CategoricalGroupMatrix,
    FactorSmoothGroupMatrix,
)
from superglm._group_matrix._group_matrix_discretized import DiscretizedSSPGroupMatrix
from superglm._parallel import pooled_map

if TYPE_CHECKING:
    from superglm.group_matrix import DesignMatrix
    from superglm.solvers._structured.nested import NestedSchurFactor

# Rows each pool job writes and reduces together, and the memory cap on per-leaf
# products held at once before rows are partitioned by blocks of leaves.
_CHUNK_ROWS = 1 << 13
_LEAF_BYTES = 64 << 20


@njit(cache=True, nogil=True)
def _row_forms(
    leaf, constant, linear, inverse, first, values, reference_first, reference_values, widths, out
):  # pragma: no cover - compiled
    """Write ``k + 2 d' g + d' V d`` per row into ``out``, with ``d`` relative to the reference.

    Each row stores ``len(widths)`` contiguous runs of border entries in ``values``,
    starting at columns ``first[i, g]``; ``reference_values`` and ``reference_first``
    hold the reference row of ``leaf[i]`` the same way.  ``constant`` holds ``k``,
    ``linear`` holds ``g = V y`` and ``inverse`` is ``V``.  Runs sharing a starting
    column are subtracted entry by entry, and any run left all zero is dropped.
    """
    runs = len(widths)
    start, length = np.empty(2 * runs, np.intp), np.empty(2 * runs, np.intp)
    entry = np.empty(2 * int(widths.sum()))
    for i in range(len(leaf)):
        mine = leaf[i]
        pieces = stored = before = 0
        for g in range(runs):
            width = widths[g]
            shared = first[i, g] == reference_first[mine, g]
            for own in range(1 if shared else 2):
                kept = False
                for k in range(width):
                    value = 0.0 if own else values[i, before + k]
                    if own or shared:
                        value -= reference_values[mine, before + k]
                    entry[stored + k] = value
                    kept |= value != 0.0
                if kept:
                    start[pieces] = reference_first[mine, g] if own else first[i, g]
                    length[pieces] = width
                    pieces += 1
                    stored += width
            before += width
        shift = linear[mine]
        total = constant[mine]
        at = 0
        for g in range(pieces):
            for k in range(length[g]):
                value = entry[at + k]
                if value == 0.0:
                    continue
                row = inverse[start[g] + k]
                inner = shift[start[g] + k]
                before = 0
                for h in range(g):
                    for j in range(length[h]):
                        inner += row[start[h] + j] * entry[before + j]
                    before += length[h]
                for j in range(k):
                    inner += row[start[g] + j] * entry[at + j]
                total += value * (2.0 * inner + row[start[g] + k] * value)
            at += length[g]
        out[i] = total


@njit(cache=True, nogil=True)
def _heaviest_rows(leaf, rows, weights, heaviest):  # pragma: no cover - compiled
    """Write each leaf's heaviest row from ``rows`` into ``heaviest``.

    Picks the row of largest ``|weights|`` per leaf, or ``-1`` for a leaf absent from ``rows``.
    """
    heaviest[:] = -1
    for row in rows:
        found = heaviest[leaf[row]]
        if found < 0 or abs(weights[row]) > abs(weights[found]):
            heaviest[leaf[row]] = row


class _Run:
    """Descriptor for how one border group writes its active entries for a row chunk.

    ``kind`` is ``"one_hot"`` (one indicator column from codes), ``"level"`` (a
    ``FactorSmooth``, placing its basis row in the block of the row's level, with
    ``starts`` holding each level's first column and ``_append_last_levels``
    setting the last level's column for ``basis="sz"``), ``"table"`` (a binned or
    repeated-value curve read from its support table), or ``"rows"`` (any other
    group, materialised per chunk).
    """

    def __init__(self, matrix: Any, column: int):
        self.matrix, self.column = matrix, column
        self.width = int(matrix.shape[1])
        self.table: NDArray | None = None
        if isinstance(matrix, CategoricalGroupMatrix):
            self.kind, self.width = "one_hot", 1
        elif isinstance(matrix, FactorSmoothGroupMatrix):
            self.kind, self.width = "level", matrix.block_size
            self.starts = column + matrix.block_size * np.arange(matrix.n_levels)
            if matrix.is_discrete:
                self.table = np.asarray(matrix.B_unique) @ matrix.natural_map
        elif (
            isinstance(matrix, DiscretizedSSPGroupMatrix)
            and type(matrix).toarray is DiscretizedSSPGroupMatrix.toarray
        ):
            self.kind, self.table = "table", matrix.B_unique @ matrix.R_inv
        else:
            self.kind = "rows"

    def write(self, rows: NDArray, first: NDArray, values: NDArray) -> None:
        """Write this group's starting columns into ``first`` and entries into ``values``."""
        matrix = self.matrix
        first[:] = self.column
        if self.kind == "one_hot":
            codes = matrix.codes[rows]
            present = codes < matrix.n_levels
            first += np.where(present, codes, 0)
            values[:, 0] = present
        elif self.kind == "level":
            first[:] = self.starts[matrix.codes[rows]]
            values[:] = (
                matrix.B[rows] @ matrix.natural_map
                if self.table is None
                else self.table[matrix.bin_idx[rows]]
            )
        elif self.table is not None:
            values[:] = self.table[matrix.bin_idx[rows]]
        else:
            values[:] = matrix.row_subset(rows).toarray()


def _append_last_levels(inverse: NDArray, runs: list[_Run]) -> NDArray:
    """Append a last-level block to the border inverse for every sum-to-zero curve.

    A ``FactorSmooth`` with ``basis="sz"`` stores no coefficients for its last
    level: they are minus the sum of the other levels', so a row of that level
    would otherwise fill every stored block.  With ``S`` holding minus those
    block sums as columns, ``[I, S]' V [I, S]`` adds one block per ``sz`` curve
    without approximation, and each curve's ``run.starts[-1]`` is updated to
    that block so a last-level row stores one block like any other level.
    """
    sums, width = [], len(inverse)
    for run in runs:
        if run.kind == "level" and run.matrix.factor_basis == "sz":
            k = run.width
            last = np.zeros((len(inverse), k))
            for start in run.starts[:-1]:
                last[start : start + k] = -np.eye(k)
            run.starts[-1] = width
            width += k
            sums.append(last)
    if not sums:
        return inverse
    last = np.hstack(sums)
    cross = inverse @ last
    return np.block([[inverse, cross], [cross.T, last.T @ cross]])


def nested_design_row_forms(
    factor: NestedSchurFactor, dm: DesignMatrix, weights: NDArray, active: NDArray | None = None
) -> NDArray:
    """Return ``[1, x_i] H^+ [1, x_i]'`` for each active row of a grouped design.

    ``weights`` are the numbers the caller multiplies the forms by; they only
    choose each leaf's reference row (the active row of largest ``|weights|``),
    and the returned forms are not multiplied by them.  Inactive rows (where
    ``active`` is false) are not formed and read zero.  On active rows whose
    border levels all carry prior weight, the result matches
    ``factor.row_quadratic_forms`` and equals ``[1, x_i] H^+ [1, x_i]'`` (a row
    of prior weight zero in a border level with no weighted row is not covered;
    every quantity a user reads multiplies it by zero).  Cost is one matrix
    product per leaf block (leaves times border width squared) plus the square
    of each row's stored border entries per row, rather than border width
    squared per row.  Chunks of ``_CHUNK_ROWS`` rows run on the worker pool.
    """
    from superglm.solvers.centered_system import augmented_rows

    chain = set(factor.chain_group_indices)
    runs, column = [], 1
    for index, matrix in enumerate(dm.group_matrices):
        if index not in chain and matrix.shape[1]:
            runs.append(_Run(matrix, factor.border_position(column)))
        column += int(matrix.shape[1])
    widths = np.array([run.width for run in runs], dtype=np.intp)
    leaf = cast(CategoricalGroupMatrix, dm.group_matrices[factor.chain_group_indices[-1]]).codes
    q = len(factor.border_inverse)
    inverse = np.ascontiguousarray(_append_last_levels(factor.border_inverse, runs))

    def write(rows: NDArray) -> tuple[NDArray, NDArray]:
        first = np.empty((len(rows), len(runs)), dtype=np.intp)
        values = np.empty((len(rows), int(widths.sum())))
        at = 0
        for g, run in enumerate(runs):
            run.write(rows, first[:, g], values[:, at : at + run.width])
            at += run.width
        return first, values

    result = np.zeros(dm.n, dtype=np.float64)
    rows = np.arange(dm.n) if active is None else np.flatnonzero(active)
    heaviest = np.empty(factor.n_leaves, dtype=np.intp)
    _heaviest_rows(leaf, rows, weights, heaviest)
    held = max(1, _LEAF_BYTES // (8 * max(1, len(inverse))))
    if factor.n_leaves > held:
        # Group rows by leaf blocks so the per-leaf products stay within _LEAF_BYTES.
        blocks = factor.n_leaves // held
        block = (leaf[rows] // held).astype(np.uint16 if blocks < 1 << 16 else np.intp)
        rows = rows[np.argsort(block, kind="stable")]
        bounds = np.concatenate(([0], np.cumsum(np.bincount(block, minlength=1))))
    else:
        bounds = np.array([0, len(rows)])

    for index in range(len(bounds) - 1):
        mine = rows[bounds[index] : bounds[index + 1]]
        if not mine.size:
            continue
        lowest = index * held
        reference = heaviest[lowest : lowest + held]
        position = np.cumsum(reference >= 0) - 1
        reference = reference[reference >= 0]
        constant, border = factor.reduced_rows(augmented_rows(dm, reference))
        linear = np.ascontiguousarray(border @ inverse[:q])
        constant = constant + np.einsum("ij,ij->i", linear[:, :q], border)
        reference_first, reference_values = write(reference)

        def job(start: int) -> None:
            chunk = mine[start : start + _CHUNK_ROWS]
            first, values = write(chunk)
            out = np.empty(len(chunk))
            _row_forms(
                position[leaf[chunk] - lowest],
                constant,
                linear,
                inverse,
                first,
                values,
                reference_first,
                reference_values,
                widths,
                out,
            )
            result[chunk] = out

        chunk_bytes = _CHUNK_ROWS * 8 * (2 * int(widths.sum()) + len(runs) + 3)
        for _ in pooled_map(job, list(range(0, len(mine), _CHUNK_ROWS)), chunk_bytes):
            pass
    return result


def _warmup_row_forms() -> None:
    """Compile ``_row_forms`` on empty arrays for ``superglm.warmup()``."""
    f1, f2 = np.zeros(0), np.zeros((0, 0))
    i1, i2 = np.zeros(0, dtype=np.intp), np.zeros((0, 0), dtype=np.intp)
    _row_forms(i1, f1, f2, f2, i2, f2, i2, f2, i1, f1)
    _heaviest_rows(np.zeros(0, dtype=np.int32), i1, f1, i1)
