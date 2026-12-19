"""A joint Gram's row passes: one per distinct pair of index columns.

Each block of ``X_k' diag(c) X_l`` between two binned groups is ``S_a' H S_b``,
``H`` the table of ``c`` over the groups' two index columns (Li and Wood 2020,
Algorithm 1). A location-scale model has several curvature channels and its
predictors usually share covariates, so many blocks ask for the same pair of
columns with different weights. One row pass over the two columns forms all of
them: a table cell holds one entry per channel, so the row's entries for every
channel share a cache line. This is the multi-output scan of an aggregate
engine (Schleich et al., *SIGMOD* 2019, sec. 3.5) over Li and Wood's tables.

A categorical's sink level is a table level like any other: rows at the base
level add to a cell the contraction never reads, and the row pass has no
branch to mispredict.

A one-hot column of many levels is wide, and a table of its levels by a support's bins would be
wider still: a row adds its channel times its row of the support onto its level's row of the
block itself, as mixed-model software forms ``Z'WX`` from a sparse ``Z`` (Bates, Alday and
Kokandakar, arXiv 2505.11674) and Li and Wood the block of two columns with more cells than
rows. A wide column's tables are each as large as the block they give, so they are one set, and
held rows reach them a table at a time, which keeps a table in the cache.

A dense column ``x`` (a straight-line or polynomial term) is a weight and no index: its
block with a binned group reads the level sums of ``c x``, and with another dense column
``z`` the total of ``c x z``. An intercept is the dense column of ones. So the rows gain
one derived row ``c x`` per channel and dense column, which a level table holds as it
holds a channel, and the totals gain the rows' products with the dense columns: the
covariance aggregates of Schleich et al. (sec. 2, eqs. 2 to 4), where a continuous feature
multiplies and a categorical one groups. Nothing is binned.

A level curve (one level of a spline by a categorical) reads its support on the level's
rows and is zero elsewhere. Curves on disjoint rows share one index column: a row's level
is its curve's bin, past the bins of the curves before it, and the first where no curve
has the row. So a curve covers a slice of its column's levels, and a row adds once to a
table however many levels the categorical has.

A tensor's index column is its cells, the pairs of its margins' bins that occur, and its
row over them is ``R' (B1[a] kron B2[b])``. So its level tables, its predictor, its own Gram
and its blocks with the groups that its cells determine read like any other group's. A table
of its cells against another group's levels would hold far more entries than there are rows:
the other blocks are a sparse tensor times a chain of matrices, contracted over the fibres
of its cells (Smith and Karypis, *Euro-Par* 2017). Rows in cell order add their channels
into one cell's sums per partner; the sums of a fibre's cells, weighted by the second
margin's basis, add into the fibre's, and the fibres, weighted by the first's, into the pass.
The few rows of a small cell add into the fibre's themselves.
A partner that is a tensor adds its row over one of its own margins' bins. The channels
that the passes read are held for a block of rows, as many as the allowance has room for.

Rows reach the tables in shards. A worker takes one shard and runs its rows
through every table, so a row stays in that worker's cache from its channels to
its last table; one task per table would stream every channel from memory once
per table, and memory bandwidth stops such a pass from scaling. Keeping each
vector in cache across a query's operators is vectorized execution (Boncz et
al., *CIDR* 2005, sec. 4), and constant-sized work units that workers claim at
run time and take through a whole pipeline are morsels (Leis et al., *SIGMOD*
2014, secs. 1 and 3.3). Each shard has its own tables, summed in row order, and
the shards merge in order; the partition depends on the rows and tables alone,
so the bits do not depend on the workers.

A shard's tables are one worker's own, so memory grows with the shards (thread-local
aggregation, Xue and Marcus, arXiv:2505.04153, table 2), and a design whose tables leave
too few shards cannot fill a pool that way. Its pass keeps one set of tables and
splits the work the other way, as Schleich et al. (sec. 1.2) pair domain with task
parallelism: morsels of rows form their channels on the pool in one bounded buffer,
a pipeline breaker in Leis et al.'s terms, and then each table is one task over that
buffer. Each table still sums its rows in row order, so again the bits do not depend
on the workers.

Owner of a :class:`JointTablePlan`: the fit session's ``PassFactors``. It holds
each support projection, one copy of the rows' index and dense columns, and for each
tensor its partners' columns in cell order; it reads no weight, penalty or coefficient,
and lives as long as the session's designs, so nothing invalidates it. Owner of the tables: one assembly.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.random
from numba import njit
from numpy.typing import NDArray

from superglm._group_matrix._block_queue import BlockTask
from superglm._group_matrix._group_matrix_algebra import _MAX_DISC_DISC_HIST_CELLS, PassFactors
from superglm._group_matrix._group_matrix_core import (
    CategoricalGroupMatrix,
    DenseGroupMatrix,
    RandomEffectGroupMatrix,
)
from superglm._group_matrix._group_matrix_discretized import (
    DiscretizedSplineCategoricalGroupMatrix,
    DiscretizedSSPGroupMatrix,
    DiscretizedTensorGroupMatrix,
    SupportCompressedSplineCategoricalGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)
from superglm._group_matrix._group_matrix_kernels import _native, _ssp_gram_needs_exact
from superglm._parallel import pooled_for, pooled_row_blocks, resolve_max_memory
from superglm._row_arrays import row_array
from superglm.distributional.layout import StackedLayout
from superglm.distributional.solver.packing import packed_pairs
from superglm.group_matrix import DesignMatrix
from superglm.solvers._structured.arrow import ArrowSum, add_block

_SUPPORTS = (DiscretizedSSPGroupMatrix, SupportCompressedSSPGroupMatrix)
_LEVELS = (CategoricalGroupMatrix, RandomEffectGroupMatrix)
_CURVES = (DiscretizedSplineCategoricalGroupMatrix, SupportCompressedSplineCategoricalGroupMatrix)
_TENSORS = (DiscretizedTensorGroupMatrix,)
# A book of fewer rows than the fewest shards of this many keeps one set of tables.
_SHARD_ROWS = 2**15
# Rows one shard task holds in its row stack at a time.
STACK_BLOCK_ROWS = 2**14
# The shards a pass may have, the most that the allowance admits. Each divides ``EVEN_ITEMS``, the
# stretches that their rows are evaluated in. Fewer cannot fill a pool's workers, so the pass keeps
# one set of tables. Fixed, as the bits must not depend on the workers.
_SHARD_COUNTS = (16, 12, 8)
# One-set pass. A morsel is one pool item, small enough that a buffer gives a pool's workers
# many, and its rows outweigh claiming it. A buffer holds the channels until the table tasks read
# them: short enough to stay in a shared cache, long enough that a table's lines are worth
# moving to the worker that next claims it.
MORSEL_ROWS = 2**12
TABLE_BLOCK_ROWS = 2**17
# Entries of an assembly's tables that one pool item zeroes.
_ZEROED = 2**16
# Rows a piece of a fibre pass aims to hold, and the share of the allowance that the pieces'
# sums may take and that the rows held for them may.
_PIECE_ROWS = 2**16
_FIBRE_SHARE = 4
# Entries of a cell's sums that a fibre takes up in the time a row takes to add to one entry.
_SUMS_PER_ADD = 8
# A one-hot column of as many levels, its sink beside them, is wide.
_WIDE_LEVELS = 500
# The largest size a dense column's values may have: no sum of their products with plain
# channels and plain factors can overflow. They need no floor, as no route gives a dense
# column exact arithmetic.
_MAX_DENSE = 2.0**128


# One kernel per table width, each channel's row vector its own operand, so a row reads its
# channels and writes one cell's entries with no lookup in between.
@njit(cache=True, nogil=True)
def _rows_1(table, left, right, n_right, a):
    for row in range(left.shape[0]):
        table[left[row] * n_right + right[row]] += a[row]


@njit(cache=True, nogil=True)
def _rows_2(table, left, right, n_right, a, b):
    for row in range(left.shape[0]):
        cell = (left[row] * n_right + right[row]) * 2
        table[cell] += a[row]
        table[cell + 1] += b[row]


@njit(cache=True, nogil=True)
def _rows_3(table, left, right, n_right, a, b, c):
    for row in range(left.shape[0]):
        cell = (left[row] * n_right + right[row]) * 3
        table[cell] += a[row]
        table[cell + 1] += b[row]
        table[cell + 2] += c[row]


@njit(cache=True, nogil=True)
def _rows_4(table, left, right, n_right, a, b, c, d):
    for row in range(left.shape[0]):
        cell = (left[row] * n_right + right[row]) * 4
        table[cell] += a[row]
        table[cell + 1] += b[row]
        table[cell + 2] += c[row]
        table[cell + 3] += d[row]


_MAX_TABLE_CHANNELS = 4


@njit(cache=True, nogil=True)
def _rows_onto(table, left, right, width, low, high, support, a):
    """Each row's ``a`` times its row of ``support``, onto the ``width`` columns of its left level.

    Right levels ``low`` to ``high`` are the support's rows, and a row of another adds nothing.
    """
    for row in range(left.shape[0]):
        level = right[row]
        if low <= level < high:
            into = left[row] * width
            read = (level - low) * width
            for j in range(width):
                table[into + j] += a[row] * support[read + j]


@njit(cache=True, nogil=True)
def _cells_scatter(support, sums, in_cells, low, limit):
    """Sum ``support[c] * sums[c]`` by level ``in_cells[c]`` for levels in ``[low, limit)``.

    Returns C-contiguous ``(support.shape[1], max(0, limit - low))``, visiting cells in order.
    """
    n_cells, width = support.shape
    n_out = limit - low if limit > low else 0
    buf = np.zeros((n_out, width), dtype=np.float64)
    for c in range(n_cells):
        level = np.intp(in_cells[c])
        if low <= level < limit:
            col = level - low
            s = sums[c]
            for j in range(width):
                buf[col, j] += support[c, j] * s
    out = np.empty((width, n_out), dtype=np.float64)
    for j in range(width):
        for col in range(n_out):
            out[j, col] = buf[col, j]
    return out


@njit(cache=True, nogil=True)
def _predictor_rows(
    stack, first, last, row_start, index, dense, columns, owners, tables, constants
):  # fmt: skip
    """Columns ``first..last`` of ``stack`` become each predictor's value on its rows.

    Each group's table at the row's level, the group's coefficients read through
    its levels once per pass (Lang et al. 2014), summed in the design's order and
    then the intercept, as the row route and prediction sum them. A column ``~d`` is
    dense column ``d``, times its table's one entry.
    """
    count = last - first
    for k in range(constants.shape[0]):
        stack[k, first:last] = 0.0
    for g in range(columns.shape[0]):
        table = tables[g]
        target = stack[owners[g], first:last]
        if columns[g] < 0:
            values = dense[~columns[g], row_start + first : row_start + last]
            for i in range(count):
                target[i] += values[i] * table[0]
            continue
        column = index[columns[g], row_start + first : row_start + last]
        for i in range(count):
            target[i] += table[column[i]]
    for k in range(constants.shape[0]):
        stack[k, first:last] += constants[k]


@njit(cache=True, error_model="numpy", nogil=True)
def _majorant_weights(stack, first, last, diagonal, cross_channel, cross_left, cross_right, base):
    """Columns ``first..last`` of rows ``base + k`` take ``channel_weights``'s weight of predictor k.

    ``w_k = |c_kk| + sum_l |c_kl| rho_kl`` with ``rho_kl = sqrt(|c_kk|) / sqrt(|c_ll|)`` where
    both diagonals are positive and 1 elsewhere, each row's terms added in that function's
    order. One channel at a time over the rows, with no branch, so the loops vectorize.
    """
    count = last - first
    roots = np.empty((diagonal.shape[0], count))
    for k in range(diagonal.shape[0]):
        size = stack[diagonal[k], first:last]
        total = stack[base + k, first:last]
        root = roots[k]
        for i in range(count):
            total[i] = abs(size[i])
            root[i] = math.sqrt(abs(size[i]))
    for at in range(cross_channel.shape[0]):
        k = cross_left[at]
        j = cross_right[at]
        size = stack[cross_channel[at], first:last]
        total_k = stack[base + k, first:last]
        total_j = stack[base + j, first:last]
        root_k = roots[k]
        root_j = roots[j]
        for i in range(count):
            term = abs(size[i])
            balance = root_k[i] / root_j[i]
            both = (root_k[i] > 0.0) & (root_j[i] > 0.0)
            total_k[i] += term * balance if both else term
            total_j[i] += term / balance if both else term


@njit(cache=True, nogil=True)
def _channels_in_range(stack, channels, first, last) -> bool:
    """Whether every value of columns ``first..last`` of the leading ``channels`` rows is plain.

    Zero or in ``[2**-128, 2**128]``, the range ``_ssp_gram_needs_exact`` admits;
    NaN and infinities are not. Inside it no sum of up to 2**63 rows or product
    with in-range factors can leave float64's normal range.
    """
    inside = True
    for channel in range(channels):
        values = stack[channel, first:last]
        for row in range(values.shape[0]):
            size = abs(values[row])
            inside &= (2.0**-128 <= size <= 2.0**128) or size == 0.0
    return inside


@njit(cache=True, nogil=True)
def _rows_finite(stack, rows, first, last) -> bool:
    """Whether the leading ``rows`` rows of columns ``first..last`` are finite: ``x - x`` is 0 then."""
    total = 0.0
    for row in range(rows):
        values = stack[row, first:last]
        for i in range(values.shape[0]):
            total += values[i] - values[i]
    return total == 0.0


@njit(cache=True, nogil=True)
def _prepare_rows(
    stack, first, last, checked, diagonal, cross_channel, cross_left, cross_right, base,
    row_start, dense, sources, factors,
) -> bool:  # fmt: skip
    """Test the leading ``checked`` rows of ``stack``, False if not plain; else form the rest.

    Rows ``base + k`` of columns ``first..last`` take the majorant weights, and the rows
    after them the derived rows, each row ``sources[d]`` times dense column ``factors[d]``.
    """
    if not _channels_in_range(stack, checked, first, last):
        return False
    _majorant_weights(stack, first, last, diagonal, cross_channel, cross_left, cross_right, base)
    derived = base + diagonal.shape[0]
    for d in range(sources.shape[0]):
        source = stack[sources[d], first:last]
        factor = dense[factors[d], row_start + first : row_start + last]
        target = stack[derived + d, first:last]
        for i in range(target.shape[0]):
            target[i] = source[i] * factor[i]
    return True


@njit(cache=True, nogil=True)
def _add_tables(
    flat, starts, widths, lefts, rights, seconds, picks, reads, supports,
    index, stack, first, last, row_start, from_table, to_table,
):  # fmt: skip
    """Add columns ``first..last`` of ``stack``, column ``i`` being row ``row_start + i``, to tables.

    ``reads[t]`` is a table on a support's columns' ``low`` and ``high`` (:func:`_rows_onto`) and
    the support's place in ``supports``; ``high`` is zero for a table of cells.
    """
    for t in range(from_table, to_table):
        left = index[lefts[t], row_start + first : row_start + last]
        right = index[rights[t], row_start + first : row_start + last]
        table = flat[starts[t] : starts[t + 1]]
        second = seconds[t]
        pick = picks[t]
        a = stack[pick[0], first:last]
        low, high, support = reads[t]
        if high:
            _rows_onto(table, left, right, second, low, high, supports[support:], a)
            continue
        if widths[t] == 1:
            _rows_1(table, left, right, second, a)
            continue
        b = stack[pick[1], first:last]
        if widths[t] == 2:
            _rows_2(table, left, right, second, a, b)
            continue
        c = stack[pick[2], first:last]
        if widths[t] == 3:
            _rows_3(table, left, right, second, a, b, c)
            continue
        _rows_4(table, left, right, second, a, b, c, stack[pick[3], first:last])


@njit(cache=True, nogil=True)
def _add_totals(totals, stack, first, last):
    for row in range(stack.shape[0]):
        totals[row] += np.sum(stack[row, first:last])


@njit(cache=True, nogil=True)
def _joint_rows(
    flat, totals, starts, widths, lefts, rights, seconds, picks, reads, supports,
    index, stack, first, last, row_start, checked,
    diagonal, cross_channel, cross_left, cross_right, base, dense, sources, factors,
):  # fmt: skip
    """Columns ``first..last`` of ``stack`` into one shard's tables; False, adding nothing, if not plain."""
    if not _prepare_rows(
        stack, first, last, checked, diagonal, cross_channel, cross_left, cross_right, base,
        row_start, dense, sources, factors,
    ):  # fmt: skip
        return False
    _add_tables(
        flat, starts, widths, lefts, rights, seconds, picks, reads, supports,
        index, stack, first, last, row_start, 0, widths.shape[0],
    )  # fmt: skip
    _add_totals(totals, stack, first, last)
    return True


@njit(cache=True, nogil=True)
def _add_scaled(out, scale, values):
    for i in range(out.shape[0]):
        out[i] += scale * values[i]


@njit(cache=True, nogil=True)
def _add_cell_rows(
    sums, scale, weights, codes, first, last, base, runs, entries, starts, partners, bases
):
    """``scale`` times rows ``first..last``, one cell's, into ``sums``; ``weights`` starts at row ``base``.

    Channel ``s`` adds to entry ``starts[s] + codes[row, entry]`` for each of its ``entries``,
    ``runs[s]..runs[s + 1]``. A row of ``partners`` is a partner tensor: its channel, its two code
    columns, where its sums start, where its basis does in ``bases``, and that basis's width.
    """
    for row in range(first, last):
        for s in range(runs.shape[0] - 1):
            weight = scale * weights[s, row - base]
            for e in range(runs[s], runs[s + 1]):
                sums[starts[s] + np.uint64(codes[row, entries[e]])] += weight
    for p in range(partners.shape[0]):
        values = weights[partners[p, 0]]
        at, beside = partners[p, 1], partners[p, 2]
        start, basis, width = partners[p, 3], partners[p, 4], partners[p, 5]
        for row in range(first, last):
            weight = scale * values[row - base]
            into = start + width * np.intp(codes[row, at])
            read = basis + width * np.intp(codes[row, beside])
            for j in range(width):
                sums[into + j] += weight * bases[read + j]


@njit(cache=True, nogil=True)
def _fibre_rows(
    out, first, last, held, reads, order, cells, codes, first_bins, second_bins,
    first_basis, second_basis, few_rows, runs, entries, starts, partners, bases,
):  # fmt: skip
    """The rows of cells ``first..last`` into ``out``, a row per pair of margin columns.

    ``out[k1 * K2 + k2]`` adds ``first_basis[a, k1] * second_basis[b, k2]`` times each cell's
    sums (:func:`_add_cell_rows`), a fibre, the cells of one ``a``, at a time. Cell ``c``'s rows
    are ``order[cells[c] : cells[c + 1]]``, columns of ``held``, and ``codes``' rows are in that order.
    A cell of at most ``few_rows`` adds each row to the fibre's sums, and forms none of its own.
    """
    base = cells[first]
    weights = np.empty((reads.shape[0], cells[last] - base))
    for s in range(reads.shape[0]):
        source = held[reads[s]]
        for row in range(weights.shape[1]):
            weights[s, row] = source[order[base + row]]
    n_second = second_basis.shape[1]
    sums = np.empty(out.shape[1])
    fibre = np.zeros((n_second, out.shape[1]))
    for cell in range(first, last):
        begin, end = cells[cell], cells[cell + 1]
        if end - begin > few_rows:
            sums[:] = 0.0
            _add_cell_rows(
                sums, 1.0, weights, codes, begin, end, base,
                runs, entries, starts, partners, bases,
            )  # fmt: skip
            for k2 in range(n_second):
                _add_scaled(fibre[k2], second_basis[second_bins[cell], k2], sums)
        elif begin < end:
            for k2 in range(n_second):
                _add_cell_rows(
                    fibre[k2], second_basis[second_bins[cell], k2], weights, codes, begin, end,
                    base, runs, entries, starts, partners, bases,
                )  # fmt: skip
        if cell + 1 == last or first_bins[cell + 1] != first_bins[cell]:
            for k in range(out.shape[0]):
                _add_scaled(
                    out[k], first_basis[first_bins[cell], k // n_second], fibre[k % n_second]
                )
            fibre[:] = 0.0


_POOLED_ROW_KERNELS = (
    _cells_scatter,
    _predictor_rows,
    _channels_in_range,
    _rows_finite,
    _prepare_rows,
    _add_tables,
    _add_totals,
    _joint_rows,
    _add_cell_rows,
    _add_scaled,
    _fibre_rows,
)


def _warmup_joint_tables() -> None:
    """Compile the row kernels for the operands a fit passes: a read-only index, one stack."""
    index = _native(np.zeros((1, 1), dtype=np.uint16))
    dense = _native(np.zeros((1, 1)))
    stack = np.zeros((5, 1))
    position = np.zeros(1, dtype=np.intp)
    _cells_scatter(np.zeros((1, 1)), np.zeros(1), position, 0, 1)
    _cells_scatter(np.zeros((2, 1)), np.zeros(4)[::2], np.zeros(2, dtype=np.intp), 0, 1)
    _predictor_rows(
        stack, 0, 1, 0, index, dense, position, position, np.zeros((1, 1)), np.zeros(1)
    )  # fmt: skip
    _rows_finite(stack, 1, 0, 1)
    table_layout = (
        np.array([0, 1], dtype=np.intp), np.ones(1, dtype=np.intp),
        position, position, position, np.zeros((1, 4), dtype=np.intp),
        np.zeros((1, 3), dtype=np.intp), np.zeros(0),
    )  # fmt: skip
    derived = (dense, position, position)
    _prepare_rows(stack, 0, 1, 1, position, position, position, position, 3, 0, *derived)
    _add_tables(np.zeros(1), *table_layout, index, stack, 0, 1, 0, 0, 1)
    _add_totals(np.zeros(5), stack, 0, 1)
    _joint_rows(
        np.zeros(1), np.zeros(5), *table_layout,
        index, stack, 0, 1, 0, 1, position, position, position, position, 3, *derived,
    )  # fmt: skip
    _fibre_rows(
        np.zeros((1, 1)), 0, 1, np.zeros((1, 1)), position, np.zeros(1, dtype=np.uint32),
        np.array([0, 1], dtype=np.intp), np.zeros((1, 2), dtype=np.uint16), position, position,
        np.zeros((1, 1)), np.zeros((1, 1)), 0, np.array([0, 1], dtype=np.intp), position,
        np.zeros(1, dtype=np.uint64), np.zeros((0, 6), dtype=np.intp), np.zeros(0),
    )  # fmt: skip


@dataclass(frozen=True, eq=False)
class _Margins:
    """A tensor's margins: its cells' column, each cell's bin on each margin, and their bases.

    ``number`` orders a plan's tensors: of two, the first's pass forms their blocks.
    """

    number: int
    column: int
    bins: tuple[NDArray[np.intp], NDArray[np.intp]]
    bases: tuple[NDArray[np.float64], NDArray[np.float64]]

    @property
    def shape(self) -> tuple[int, int]:
        """Each margin's bins."""
        return len(self.bases[0]), len(self.bases[1])

    @property
    def widths(self) -> tuple[int, int]:
        """Each margin's columns."""
        return self.bases[0].shape[1], self.bases[1].shape[1]

    @property
    def at(self) -> int:
        """The margin, 0 or 1, over whose bins another tensor's pass adds this one's rows."""
        (n_1, n_2), (k_1, k_2) = self.shape, self.widths
        return int(n_1 * k_2 > n_2 * k_1)

    @property
    def entries(self) -> int:
        """Entries those rows add to: a bin of margin ``at`` by a column of the other."""
        return self.shape[self.at] * self.widths[1 - self.at]


@dataclass(frozen=True)
class _Side:
    """One group: its index column, its matrix over the levels, its coefficients.

    ``support`` is ``B_unique @ R_inv``, which the tables contract; ``None`` is a
    categorical's one-hot levels, whose matrix is the identity without its sink level.
    ``factors`` are the group's own two arrays. A predictor multiplies them as every other
    route does, ``B_unique @ (R_inv @ beta)``, since the other association can cancel apart.
    ``group`` is the group's position in its predictor's design, and ``levels`` the column's
    levels that it covers: all of them, or a level curve's own. A tensor has ``margins``, and
    its levels are its cells.
    """

    column: int
    levels: slice
    support: NDArray[np.float64] | None
    width: int
    columns: slice
    factors: tuple[NDArray[np.float64], NDArray[np.float64]] | None
    group: int
    margins: _Margins | None = None

    @property
    def n_levels(self) -> int:
        return self.levels.stop - self.levels.start


@dataclass(frozen=True)
class _DenseColumn:
    """One column of a dense group: its row of the plan's ``dense`` and its coefficient."""

    row: int
    coefficient: int
    group: int


@dataclass(frozen=True)
class _Table:
    """One row pass: ``picks``, at most four rows of the stack, over one or two index columns.

    ``right`` None is a level table. A pair table runs from its smaller column to its larger.
    With a ``support``, the group whose column is ``right``, it runs from the levels of ``left``
    to that group's own columns (:func:`_rows_onto`).
    """

    left: int
    right: int | None
    picks: tuple[int, ...]
    cells: int
    support: _Side | None = None


@dataclass(frozen=True)
class _Block:
    """``X_a' diag(channel) X_b``, read from entry ``slot`` of each cell of table ``table``.

    ``flipped`` says the left group's column is the table's second. ``in_cells`` is for a tensor
    against a group whose level each of its cells determines, over the cells' level table; then
    ``flipped`` says the tensor is the right group.
    """

    left: _Side
    right: _Side
    channel_pair: tuple[int, int]
    table: int
    slot: int
    flipped: bool
    in_cells: NDArray[np.intp] | None = None


@dataclass(frozen=True)
class _FibreBlock:
    """``X_a' diag(channel) X_b``, read from ``entries`` of every row of fibre pass ``fibre``'s sums.

    ``flipped`` says the pass is over the right group's cells.
    """

    left: _Side
    right: _Side
    channel_pair: tuple[int, int]
    fibre: int
    entries: slice
    flipped: bool


def _plain_float(array) -> bool:
    return type(array) is np.ndarray and array.dtype == np.float64


def _is_wide(side: _Side, levels) -> bool:
    return side.support is None and levels[side.column] > _WIDE_LEVELS


def _onto_columns(left: _Side, right: _Side, levels) -> bool:
    """Whether one group is wide and the other a support, onto whose columns rows are added."""
    return any(
        _is_wide(side, levels) and beside.support is not None
        for side, beside in ((left, right), (right, left))
    )


def _rows_are_cheaper(left: _Side, right: _Side, levels: list[int], n: int) -> bool:
    """Whether a row-by-row product beats two supports' table, by ``_cross_gram``'s estimate."""
    if _onto_columns(left, right, levels):
        return False
    if levels[left.column] * levels[right.column] > _MAX_DISC_DISC_HIST_CELLS:
        return True
    if left.support is None or right.support is None:
        return False
    n_i, n_j = len(left.support), len(right.support)
    p_i, p_j = left.width, right.width
    hist_work = n_i * n_j * (1 + p_i) + n_j * p_i * p_j
    row_work = 128_000 + n * (512 + p_i + p_j + p_i * p_j)
    return 4 * row_work < 3 * hist_work


def _split_tables(left, right, channels, cells) -> list[_Table]:
    """A column pair's tables, each at most ``_MAX_TABLE_CHANNELS`` wide, in channel order."""
    ordered = sorted(channels)
    return [
        _Table(left, right, tuple(ordered[at : at + _MAX_TABLE_CHANNELS]), cells)
        for at in range(0, len(ordered), _MAX_TABLE_CHANNELS)
    ]


def _table_layout(tables, rows, levels) -> tuple[NDArray, ...]:
    """The row kernels' operands for ``tables`` (:func:`_add_tables`): ``rows`` are the stack's."""
    widths = np.array([len(table.picks) for table in tables], dtype=np.intp)
    cells = np.array([table.cells for table in tables], dtype=np.intp)
    starts = np.concatenate(([0], np.cumsum(widths * cells))).astype(np.intp)
    picks = np.zeros((len(tables), _MAX_TABLE_CHANNELS), dtype=np.intp)
    # Each table's support: the levels of its own, and its place among all of theirs.
    reads = np.zeros((len(tables), 3), dtype=np.intp)
    supports = [np.zeros(0)]
    for position, table in enumerate(tables):
        picks[position, : len(table.picks)] = [rows.index(row) for row in table.picks]
        if table.support is not None:
            own = table.support
            reads[position] = (own.levels.start, own.levels.stop, sum(map(len, supports)))
            supports.append(np.ravel(own.support))
    # A level table is a pair table with no second column: ``index, index, 0`` puts each
    # row at its own level.
    lefts, rights, seconds = (
        np.array(column, dtype=np.intp)
        for column in (
            [table.left for table in tables],
            [table.left if table.right is None else table.right for table in tables],
            [
                table.cells // levels[table.left] if table.right is not None else 0
                for table in tables
            ],
        )
    )
    return starts, widths, lefts, rights, seconds, picks, reads, np.concatenate(supports)


def _tensor_and_partner(left: _Side, right: _Side) -> tuple[_Margins, int | _Margins]:
    """Whose fibre pass forms two groups' block, the first's of two tensors, and its partner."""
    tensors = [side.margins for side in (left, right) if side.margins is not None]
    tensor = min(tensors, key=lambda margins: margins.number)
    beside = right if left.margins is tensor else left
    return tensor, beside.column if beside.margins is None else beside.margins


class _FibrePass:
    """One tensor's cells and the entries their rows add to: its partners, by channel.

    A partner is an index column or another tensor's margins. ``spans`` is which of a cell's
    sums are each ``(channel, partner)``'s.
    """

    __slots__ = (
        "channels",
        "columns",
        "entries",
        "layout",
        "margins",
        "offsets",
        "partners",
        "pieces",
        "products",
        "rows",
        "spans",
        "width",
    )

    def __init__(self, margins: _Margins, wanted, levels) -> None:
        self.margins = margins
        self.products = math.prod(margins.widths)
        self.channels = sorted({channel for channel, _partner in wanted})
        by_column = sorted(
            (self.channels.index(channel), partner)
            for channel, partner in wanted
            if not isinstance(partner, _Margins)
        )
        by_tensor = [(channel, p) for channel, p in wanted if isinstance(p, _Margins)]
        # One code per row and column: the row's level past the levels of the columns before it.
        self.columns = sorted({column for _s, column in by_column})
        self.offsets = np.cumsum([0] + [levels[column] for column in self.columns])
        self.entries = int(self.offsets[-1])
        self.spans = {}
        for s, column in by_column:
            start = s * self.entries + int(self.offsets[self.columns.index(column)])
            self.spans[self.channels[s], column] = slice(start, start + levels[column])
        self.partners = list(dict.fromkeys(p for _channel, p in by_tensor))
        self.width = len(self.channels) * self.entries
        bases = [np.ravel(p.bases[1 - p.at]) for p in self.partners]
        basis_start = np.cumsum([0] + [basis.size for basis in bases])
        rows = []
        for channel, partner in by_tensor:
            number = self.partners.index(partner)
            code = len(self.columns) + 2 * number
            rows.append(
                (
                    self.channels.index(channel), code, code + 1, self.width,
                    basis_start[number], partner.widths[1 - partner.at],
                )
            )  # fmt: skip
            self.spans[channel, partner] = slice(self.width, self.width + partner.entries)
            self.width += partner.entries
        runs = np.searchsorted([s for s, _column in by_column], range(len(self.channels) + 1))
        # The row kernel's operands that no row enters: :func:`_add_cell_rows` says what each is.
        row_entries = len(by_column) + sum(p.widths[1 - p.at] for _channel, p in by_tensor)
        self.layout = (
            int(self.width / (_SUMS_PER_ADD * row_entries)),
            runs.astype(np.intp),
            np.array([self.columns.index(column) for _s, column in by_column], dtype=np.intp),
            np.arange(len(self.channels), dtype=np.uint64) * np.uint64(self.entries),
            np.array(rows, dtype=np.intp).reshape(-1, 6),
            np.concatenate([*bases, np.zeros(0)]),
        )
        self.pieces: tuple[tuple[int, int], ...] = ()
        self.rows: tuple[NDArray, ...] = ()

    @property
    def sums_bytes(self) -> int:
        return 8 * self.products * self.width

    def copy_bytes(self, n: int, block_rows: int) -> int:
        """What :meth:`sort_rows` keeps: per row its place and codes, per cell its bins and its
        first row of each block."""
        n_cells = len(self.margins.bins[0])
        codes = len(self.columns) + 2 * len(self.partners)
        blocks = math.ceil(n / block_rows)
        return n * (4 + 2 * codes) + 8 * (blocks * (n_cells + 1) + 2 * n_cells)

    def sort_rows(self, index: NDArray, block_rows: int, n_pieces: int) -> None:
        """Put each block's rows in cell order, their codes beside them, and cut the cells in pieces.

        The pieces hold about as many rows each, so the bits depend on the rows alone.
        """
        n = index.shape[1]
        first, second = self.margins.bins
        in_order = np.lexsort((second, first))
        n_cells = len(in_order)
        place = np.empty(n_cells, dtype=np.uint16)
        place[in_order] = np.arange(n_cells)
        cell = place[index[self.margins.column]]
        rows = np.empty(n, dtype=np.intp)
        blocks = range(0, n, block_rows)
        cells = np.empty((len(blocks), n_cells + 1), dtype=np.intp)
        for block, start in enumerate(blocks):
            own = cell[start : start + block_rows]
            rows[start : start + block_rows] = start + np.argsort(own, kind="stable")
            cells[block] = start + np.cumsum([0, *np.bincount(own, minlength=n_cells)])
        codes = np.empty((n, len(self.columns) + 2 * len(self.partners)), dtype=np.uint16)
        for at, column in enumerate(self.columns):
            codes[:, at] = index[column][rows] + np.uint16(self.offsets[at])
        for number, partner in enumerate(self.partners):
            for part, margin in enumerate((partner.at, 1 - partner.at)):
                bins = partner.bins[margin].astype(np.uint16)
                codes[:, len(self.columns) + 2 * number + part] = bins[index[partner.column]][rows]
        ends = np.cumsum(np.bincount(cell, minlength=n_cells))
        cuts = np.searchsorted(ends, np.arange(1, n_pieces) * n / n_pieces, side="right")
        self.pieces = tuple(itertools.pairwise(sorted({0, *cuts.tolist(), n_cells})))
        order = (rows % block_rows).astype(np.uint32)
        self.rows = (order, cells, codes, first[in_order], second[in_order])

    def add_rows(self, sums: NDArray, piece: int, held: NDArray, reads, block: int) -> None:
        """Block ``block``'s rows, whose channels ``held`` has in rows ``reads``, for one piece."""
        order, cells, *codes = self.rows
        _fibre_rows(
            sums, *self.pieces[piece], held, reads, order, cells[block], *codes,
            *self.margins.bases, *self.layout,
        )  # fmt: skip


class JointTablePlan:
    """Which tables a layout's assemblies form, which channels each holds, and what reads them."""

    __slots__ = (
        "block_rows",
        "blocks",
        "copy_bytes",
        "cross",
        "dense",
        "derived",
        "derived_rows",
        "diagonal",
        "fibre_bytes",
        "fibres",
        "fills",
        "group_columns",
        "group_owners",
        "group_sizes",
        "held",
        "held_bytes",
        "held_layout",
        "held_rows",
        "index",
        "intercepts",
        "levels",
        "linear",
        "n_channels",
        "n_inputs",
        "n_sharded",
        "n_shards",
        "offsets",
        "one_table_set",
        "n_pieces",
        "shard_rows",
        "sides",
        "slot",
        "stack_rows",
        "table_bytes",
        "table_layout",
        "tables",
        "terms",
    )

    def __init__(self, layout: StackedLayout, terms, indices, levels, dense, budget: int) -> None:
        # Every predictor's sides and dense columns in one list, each predictor's in the design's
        # order.
        self.terms = tuple((k, term) for k, row in enumerate(terms) for term in row)
        self.sides = sides = tuple(
            tuple(term for term in row if isinstance(term, _Side)) for row in terms
        )
        # One narrow array of every distinct column, the rows' levels contiguous per column:
        # the row passes read two columns sequentially and need no wider index.
        self.index = row_array(len(indices), layout.predictors[0].design.n, dtype=np.uint16)
        for position, index in enumerate(indices):
            self.index[position] = index
        self.index.setflags(write=False)
        self.dense = row_array(len(dense), self.index.shape[1])
        for position, values in enumerate(dense):
            self.dense[position] = values
        self.dense.setflags(write=False)
        self.levels = levels
        self.intercepts = tuple(state.intercept_index for state in layout.predictors)
        # Each predictor's columns that index no table, ``(coefficient, dense column)``: the
        # intercept's, whose column is ones, has None.
        self.linear = tuple(
            tuple((at, None) for at in (intercept,) if at is not None)
            + tuple((term.coefficient, term.row) for term in row if isinstance(term, _DenseColumn))
            for intercept, row in zip(self.intercepts, terms, strict=True)
        )
        # The tables that a row's predictors add up, in the design's order: a term's own, or one
        # for a predictor's curves on one column, as a row is on one of them.
        fills: dict = {}
        for position, (k, term) in enumerate(self.terms):
            curve = isinstance(term, _Side) and term.levels.start
            fills.setdefault((k, term.column) if curve else position, []).append((k, term))
        self.fills = tuple(fills.values())
        self.group_columns = np.array(
            [~t.row if isinstance(t, _DenseColumn) else t.column for (_k, t), *_ in self.fills],
            dtype=np.intp,
        )
        self.group_owners = np.array([k for (k, _term), *_ in self.fills], dtype=np.intp)
        # What a row multiplies its table's entry by is at most this: a dense column's largest value.
        self.group_sizes = np.array(
            [
                1.0 if at >= 0 else np.max(np.abs(self.dense[~at]), initial=0.0)
                for at in self.group_columns
            ]
        )
        self.offsets = tuple(
            (k, state.offset) for k, state in enumerate(layout.predictors) if np.any(state.offset)
        )
        channels = packed_pairs(len(sides))
        self.n_channels = len(channels)
        # The channels and scores a row pass supplies, then each predictor's row weight
        # for the terminal certificate's majorant, formed from them.
        self.n_inputs = self.n_channels + len(sides)
        # Last the derived rows: a dense column times each channel of its predictor, and times its
        # row weight. ``derived`` finds one by its row of the stack and its dense column.
        weights = range(self.n_inputs, self.n_inputs + len(sides))
        self.derived = {
            key: weights.stop + position
            for position, key in enumerate(
                (row, term.row)
                for k, term in self.terms
                if isinstance(term, _DenseColumn)
                for row in (*(at for at, pair in enumerate(channels) if k in pair), weights[k])
            )
        }
        self.derived_rows = tuple(
            np.array([key[part] for key in self.derived], dtype=np.intp) for part in range(2)
        )
        self.stack_rows = weights.stop + len(self.derived)
        self.diagonal = np.array([channels.index((k, k)) for k in range(len(sides))], dtype=np.intp)
        off_diagonal = [
            (index, k, other) for index, (k, other) in enumerate(channels) if k != other
        ]
        self.cross = tuple(
            np.array([entry[part] for entry in off_diagonal], dtype=np.intp) for part in range(3)
        )
        pairs: dict[tuple[int, int | None], set[int]] = {}
        needs: list[tuple] = []
        # Each tensor's pass: the channels of each of its partners, an index column or a tensor.
        passes: dict[_Margins, dict[tuple[int, int | _Margins], None]] = {}
        fibre_needs: list[tuple] = []
        # The pairs whose rows are added onto a support's columns, each a table of its own.
        onto: list[tuple] = []
        in_cells: dict[tuple[int, int], NDArray | None] = {}

        def wants(left: int, right: int | None, channel: int) -> None:
            pairs.setdefault((left, right), set()).add(channel)

        def cells_level(tensor: _Side, other: _Side) -> NDArray | None:
            """The level of ``other``'s column that each of the tensor's cells has, if one each."""
            if tensor.margins is None:
                return None
            at = (tensor.column, other.column)
            if at not in in_cells:
                in_cells[at] = _level_per_cell(self.index[at[0]], levels[at[0]], self.index[at[1]])
            return in_cells[at]

        for channel, (k, other) in enumerate(channels):
            for i, left in enumerate(sides[k]):
                for j, right in enumerate(sides[other]):
                    if k == other and j < i:
                        continue
                    shared = _shared_levels(left, right)
                    if left.column == right.column and shared.stop <= shared.start:
                        # Two curves on disjoint rows: their block is zero.
                        continue
                    if left.column == right.column:
                        key, of_cell = (left.column, None), None
                    elif (of_cell := cells_level(left, right)) is not None:
                        key = (left.column, None)
                    elif (of_cell := cells_level(right, left)) is not None:
                        key = (right.column, None)
                    elif left.margins is None and right.margins is None:
                        if _onto_columns(left, right, levels):
                            onto.append((channel, (k, other), left, right))
                            continue
                        key = tuple(sorted((left.column, right.column)))
                    else:
                        tensor, partner = _tensor_and_partner(left, right)
                        passes.setdefault(tensor, {})[channel, partner] = None
                        fibre_needs.append((channel, (k, other), left, right, tensor, partner))
                        continue
                    wants(*key, channel)
                    needs.append((channel, (k, other), left, right, key, of_cell))
            for own, beside in dict.fromkeys(((k, other), (other, k))):
                for _at, dense_column in self.linear[own]:
                    for side in sides[beside]:
                        wants(side.column, None, self.weighted(channel, dense_column))
        for k, row in enumerate(sides):
            for side in row:
                wants(side.column, None, self.n_channels + k)
                wants(side.column, None, self.n_inputs + k)
        # A wide column's pairs last, whose rows are held.
        wide = {side.column for row in sides for side in row if _is_wide(side, levels)}

        def order(key: tuple[int, int | None]) -> tuple[bool, int, int]:
            left, right = key
            return (
                right is not None and not wide.isdisjoint(key),
                left,
                -1 if right is None else right,
            )

        self.tables = tuple(
            table
            for key in sorted(pairs, key=order)
            for table in _split_tables(
                key[0],
                key[1],
                pairs[key],
                levels[key[0]] * (1 if key[1] is None else levels[key[1]]),
            )
        )
        # (left column, right column or None, channel) -> (table, slot)
        self.slot = {
            (table.left, table.right, channel): (index, slot)
            for index, table in enumerate(self.tables)
            for slot, channel in enumerate(table.picks)
        }
        self.blocks: tuple[_Block | _FibreBlock, ...] = tuple(
            _Block(
                left,
                right,
                pair,
                *self.slot[(*key, channel)],
                left.column > right.column if of_cell is None else key[0] == right.column,
                of_cell,
            )
            for channel, pair, left, right, key, of_cell in needs
        )
        for channel, pair, left, right in onto:
            flipped = right.support is None
            one_hot, support = (right, left) if flipped else (left, right)
            self.blocks += (_Block(left, right, pair, len(self.tables), 0, flipped),)
            cells = levels[one_hot.column] * support.width
            self.tables += (_Table(one_hot.column, support.column, (channel,), cells, support),)
        self.n_sharded = sum(not order((table.left, table.right))[0] for table in self.tables)
        held_tables = self.tables[self.n_sharded :]
        rows = self.index.shape[1]
        self.fibres = tuple(
            _FibrePass(margins, passes[margins], levels)
            for margins in sorted(passes, key=lambda margins: margins.number)
        )
        number_of = {fibre.margins: number for number, fibre in enumerate(self.fibres)}
        self.blocks += tuple(
            _FibreBlock(
                left,
                right,
                pair,
                number_of[tensor],
                self.fibres[number_of[tensor]].spans[channel, partner],
                right.margins is tensor,
            )
            for channel, pair, left, right, tensor, partner in fibre_needs
        )
        # The channels the fibre passes and a wide column's tables read, the rows of them that a
        # block of rows holds, and the pieces of each pass's cells.
        read = [fibre.channels for fibre in self.fibres] + [table.picks for table in held_tables]
        self.held = sorted(set(itertools.chain.from_iterable(read)))
        share = budget // _FIBRE_SHARE
        self.held_rows = rows
        if self.held:
            self.held_rows = min(rows, max(MORSEL_ROWS, share // (8 * len(self.held))))
        sums_bytes = sum(fibre.sums_bytes for fibre in self.fibres)
        self.n_pieces = max(1, min(math.ceil(rows / _PIECE_ROWS), share // max(1, sums_bytes)))
        self.fibre_bytes = 8 * len(self.held) * self.held_rows + self.n_pieces * sums_bytes
        self.copy_bytes = sum(fibre.copy_bytes(rows, self.held_rows) for fibre in self.fibres)
        budget -= self.fibre_bytes
        every = range(self.stack_rows)
        self.table_layout = _table_layout(self.tables[: self.n_sharded], every, levels)
        self.held_layout = _table_layout(held_tables, self.held, levels)
        self.table_bytes, self.held_bytes = (
            8 * int(layout[0][-1]) for layout in (self.table_layout, self.held_layout)
        )
        # Several shards' tables take at most half the allowance, and the rows' stacks share
        # the rest. One set of tables may take more, and its buffer what they leave.
        allowed = budget // 2 // max(self.table_bytes, 1)
        if math.ceil(rows / _SHARD_ROWS) < _SHARD_COUNTS[-1]:
            allowed = 1
        self.n_shards = next((count for count in _SHARD_COUNTS if count <= allowed), 1)
        # Shards run at once, so only one set of tables hands a block's held rows over in order.
        self.one_table_set = self.n_shards == 1 or self.held_rows < rows
        if self.one_table_set:
            self.n_shards = 1
        self.shard_rows = max(1, math.ceil(rows / self.n_shards))
        left = (budget - self.table_bytes) // (8 * self.stack_rows)
        self.block_rows = max(MORSEL_ROWS, min(TABLE_BLOCK_ROWS, left))

    def weighted(self, row: int, dense_column: int | None) -> int:
        """The stack's row for ``row`` times a dense column, or times an intercept's ones."""
        return row if dense_column is None else self.derived[row, dense_column]

    @property
    def shard_bytes(self) -> int:
        """Bytes every shard's tables hold together, and the fibre passes' rows and sums."""
        return self.n_shards * self.table_bytes + self.fibre_bytes

    def predictor_tables(self, coefficients: NDArray) -> tuple[NDArray, NDArray]:
        """``(tables, constants)``: each group's value per level and each predictor's intercept."""
        tables = np.zeros((len(self.fills), max(self.levels, default=1)))
        for table, terms in zip(tables, self.fills, strict=True):
            for _k, side in terms:
                if isinstance(side, _DenseColumn):
                    table[0] = coefficients[side.coefficient]
                    continue
                beta = coefficients[side.columns]
                if side.factors is None:
                    table[: side.width] = beta
                else:
                    basis, transform = side.factors
                    table[side.levels] += basis @ (transform @ beta)
        constants = np.array(
            [0.0 if at is None else coefficients[at] for at in self.intercepts], dtype=np.float64
        )
        return tables, constants

    def predictor_reach(self, coefficients: NDArray) -> float:
        """A size that no row's predictors exceed, offsets aside: each term at its largest level."""
        tables, constants = self.predictor_tables(coefficients)
        reach = np.abs(constants)
        np.add.at(reach, self.group_owners, np.max(np.abs(tables), axis=1) * self.group_sizes)
        return float(np.max(reach))

    def fill_predictors(
        self, stack, first, last, row_start, tables, constants, *, offsets: bool = True
    ) -> None:
        """Columns ``first..last`` of ``stack`` take the predictors of rows from ``row_start``."""
        _predictor_rows(
            stack, first, last, row_start, self.index, self.dense, self.group_columns,
            self.group_owners, tables, constants,
        )  # fmt: skip
        if offsets:
            for k, offset in self.offsets:
                stack[k, first:last] += offset[row_start + first : row_start + last]

    def predictors_finite(self, stack, count: int) -> bool:
        """Whether the predictors in the first ``count`` columns of ``stack`` are finite."""
        return _rows_finite(stack, len(self.sides), 0, count)

    @property
    def shares_last_predictor(self) -> bool:
        """Whether the last predictor takes one value on every row: an intercept, no offset."""
        last = len(self.sides) - 1
        return all(k != last for k, _term in (*self.terms, *self.offsets))


def curve_columns(groups, n: int) -> dict[int, tuple[NDArray, int, slice]] | None:
    """``{position: (index column, its levels, the curve's own)}`` for the level curves of a design.

    A curve joins the column of the curve before it if no row is on both. None for a row or a
    bin out of its range.
    """
    columns: list[tuple[NDArray, dict[int, slice]]] = []
    used = 0
    for position, group in enumerate(groups):
        if type(group) not in _CURVES:
            continue
        rows, bins = group.row_idx, group.bin_idx_level
        if not (_inside(rows, n) and _inside(bins, group.n_bins)):
            return None
        if not columns or np.any(columns[-1][0][rows]):
            columns.append((np.zeros(n, dtype=np.intp), {}))
            used = 1
        index, curves = columns[-1]
        index[rows] = used + bins
        curves[position] = slice(used, used + int(group.n_bins))
        used += int(group.n_bins)
    return {
        position: (index, max(levels.stop for levels in curves.values()), own)
        for index, curves in columns
        for position, own in curves.items()
    }


def _level_per_cell(cell: NDArray, n_cells: int, level: NDArray) -> NDArray[np.intp] | None:
    """The ``level`` that each cell's rows have, or None for a cell with rows on two levels."""
    found = np.zeros(n_cells, dtype=np.intp)
    # Most columns differ within a cell, which a few rows show.
    for rows in (slice(0, MORSEL_ROWS), slice(None)):
        found[cell[rows]] = level[rows]
        if not np.array_equal(found[cell[rows]], level[rows]):
            return None
    return found


def _tensor_margins(group, column: int, tensors: list[_Margins]) -> _Margins | None:
    """The tensor's margins, an equal tensor's if ``tensors`` has one, which else gains them.

    None where a cell is not one pair of bins, a code cannot hold a bin, or the margins are not
    the tensor's factors.
    """
    bases = (group.B1_unique_t, group.B2_unique_t)
    n_cells = int(group.n_bins)
    first = _level_per_cell(group.bin_idx, n_cells, group.idx1)
    second = _level_per_cell(group.bin_idx, n_cells, group.idx2)
    if first is None or second is None:
        return None
    if not all(_plain_float(basis) for basis in bases) or _ssp_gram_needs_exact(*bases):
        return None
    bins = (first, second)
    if any(
        not _inside(own, len(basis)) or len(basis) > 1 << 16
        for own, basis in zip(bins, bases, strict=True)
    ):
        return None
    for held in tensors:
        if held.column == column and all(
            np.array_equal(old, new)
            for old, new in zip((*held.bins, *held.bases), (*bins, *bases), strict=True)
        ):
            return held
    margins = _Margins(
        len(tensors), column, bins, (np.array(bases[0], order="C"), np.array(bases[1], order="C"))
    )
    if math.prod(margins.widths) != len(group.R_inv):
        return None
    tensors.append(margins)
    return margins


def _inside(index: NDArray, count: int) -> bool:
    """Whether every entry of ``index`` is one of ``count`` items' positions."""
    return not index.size or (0 <= index.min() and index.max() < count)


def joint_table_plan(layout: StackedLayout, budget: int) -> JointTablePlan | None:
    """The layout's plan, or None where a group is neither one index column nor dense columns.

    None also for a support whose factors need the exact route or dense values past
    ``_MAX_DENSE``, for tables or a block's derived rows over ``budget`` bytes, for dense
    columns, tensors' partners and wide columns' tables past a quarter of ``max_memory``, and
    for a pair of supports whose row-by-row product is the cheaper (few rows against many bins).
    """
    n = layout.predictors[0].design.n
    terms: list[tuple[_Side | _DenseColumn, ...]] = []
    indices: list[NDArray] = []
    levels: list[int] = []
    one_hot: list[bool] = []
    dense: list[NDArray] = []
    tensors: list[_Margins] = []

    def column_of(index: NDArray, count: int, levels_are_one_hot: bool) -> int:
        for position, other in enumerate(indices):
            if (
                levels[position] == count
                and one_hot[position] == levels_are_one_hot
                and (other is index or np.array_equal(other, index))
            ):
                return position
        indices.append(index)
        levels.append(count)
        one_hot.append(levels_are_one_hot)
        return len(indices) - 1

    for state in layout.predictors:
        design = state.design
        if type(design) is not DesignMatrix or design.n != n:
            return None
        groups: tuple[Any, ...] = design.group_matrices
        curves = curve_columns(groups, n)
        if curves is None:
            return None
        cursor = state.coefficient_slice.start + int(state.intercept_index is not None)
        row: list[_Side | _DenseColumn] = []
        for position, group in enumerate(groups):
            width = int(group.shape[1])
            kind = type(group)
            if kind is DenseGroupMatrix:
                values = group.M
                if not _plain_float(values) or not (
                    values.size == 0
                    or (-_MAX_DENSE <= np.min(values) and np.max(values) <= _MAX_DENSE)
                ):
                    return None
                for at in range(width):
                    row.append(_DenseColumn(len(dense), cursor + at, position))
                    dense.append(values[:, at])
                cursor += width
                continue
            if kind in _SUPPORTS or kind in _CURVES or kind in _TENSORS:
                factors = (group.B_unique, group.R_inv)
                if not all(_plain_float(factor) for factor in factors) or _ssp_gram_needs_exact(
                    *factors
                ):
                    return None
                support = factors[0] @ factors[1]
                if kind in _CURVES:
                    index, count, covered = curves[position]
                else:
                    index, count = group.bin_idx, int(group.n_bins)
                    covered = slice(0, count)
            elif kind in _LEVELS:
                factors = None
                index, count, support = group.codes, int(group.n_levels) + 1, None
                covered = slice(0, count)
            else:
                return None
            # The row passes index their tables without bounds checks.
            if not _inside(index, count):
                return None
            column = column_of(index, count, support is None)
            margins = None
            if kind in _TENSORS:
                margins = _tensor_margins(group, column, tensors)
                if margins is None:
                    return None
            columns = slice(cursor, cursor + width)
            row.append(_Side(column, covered, support, width, columns, factors, position, margins))
            cursor += width
        terms.append(tuple(row))
    if max(levels, default=0) > 1 << 16:
        return None
    # A dense column times each channel of its predictor, and times its row weight.
    derived_bytes = 8 * len(dense) * (len(terms) + 1) * STACK_BLOCK_ROWS
    if derived_bytes > budget or 8 * n * len(dense) > resolve_max_memory() // 4:
        return None
    plan = JointTablePlan(layout, terms, tuple(indices), tuple(levels), dense, budget)
    if plan.fibre_bytes + max(plan.table_bytes, derived_bytes) > budget or any(
        _rows_are_cheaper(left, right, levels, n)
        for k, sides in enumerate(plan.sides)
        for left in sides
        for other in plan.sides[k:]
        for right in other
        if left.column != right.column and left.margins is None and right.margins is None
    ):
        return None
    if plan.dense.nbytes + plan.copy_bytes + plan.held_bytes > resolve_max_memory() // 4 or any(
        fibre.entries > 1 << 16 for fibre in plan.fibres
    ):
        return None
    if plan.fibres:
        pooled_for(
            lambda fibre: fibre.sort_rows(plan.index, plan.held_rows, plan.n_pieces),
            list(plan.fibres),
            plan.copy_bytes,
        )
    return plan


def stack_in_range(stack: NDArray[np.float64], rows: int) -> bool:
    """Whether every channel of a row block suits the tables' plain float64 route."""
    return bool(_channels_in_range(stack, stack.shape[0], 0, rows))


def _contract(left: _Side, right: _Side, table: NDArray) -> NDArray:
    """``S_a' table S_b``, in the association with the fewer multiply-adds; a one-hot side slices."""
    table = table[left.levels, right.levels]
    if left.support is None:
        kept = table[: left.width]
        return kept[:, : right.width] if right.support is None else kept @ right.support
    if right.support is None:
        return left.support.T @ table[:, : right.width]
    n_i, n_j = table.shape
    if left.width * n_i * n_j + left.width * n_j * right.width <= (
        n_i * n_j * right.width + left.width * n_i * right.width
    ):
        return np.dot(np.dot(left.support.T, table), right.support)
    return np.dot(left.support.T, np.dot(table, right.support))


def _shared_levels(left: _Side, right: _Side) -> slice:
    """The levels that two sides of one column both cover; no rows are on both where it is empty."""
    return slice(
        max(left.levels.start, right.levels.start), min(left.levels.stop, right.levels.stop)
    )


def _level_contract(left: _Side, right: _Side, sums: NDArray) -> NDArray:
    """``S_a' diag(sums) S_b`` for two groups on one column: its diagonal where both are one-hot."""
    shared = _shared_levels(left, right)
    sums = sums[shared]
    if left.support is None:
        return sums[: left.width]
    a, b = (
        side.support[shared.start - side.levels.start : shared.stop - side.levels.start]
        for side in (left, right)
    )
    return np.dot(a.T, b * sums[:, None])


def _cells_contract(tensor: _Side, side: _Side, sums: NDArray, in_cells: NDArray) -> NDArray:
    """``X_t' diag(c) X_side`` from ``c``'s sums over the tensor's cells, each on one ``side`` level."""
    support = tensor.support
    assert support is not None
    n_cells = support.shape[0]
    if len(sums) != n_cells or len(in_cells) != n_cells:
        raise ValueError(
            f"cell lengths must match support rows ({n_cells}), got sums={len(sums)}, in_cells={len(in_cells)}"
        )
    low, high = side.levels.start, side.levels.stop
    limit = min(high, low + side.width) if side.support is None else high
    by_level = _cells_scatter(support, sums, in_cells, low, limit)
    return by_level if side.support is None else np.dot(by_level, side.support)


def _margin_products(side: _Side) -> _Side:
    """A tensor over the products of its margins' columns, which its transform maps to its own."""
    assert side.factors is not None
    transform = side.factors[1]
    return replace(side, levels=slice(0, len(transform)), support=transform)


def _side_sums(side: _Side, sums: NDArray) -> NDArray:
    """``X_side' values`` from the values' sums over the levels of the side's column."""
    sums = sums[side.levels]
    return sums[: side.width] if side.support is None else side.support.T @ sums


def _added_pieces(pieces: NDArray) -> NDArray:
    """The pieces' sum, into the first."""
    for piece in pieces[1:]:
        pieces[0] += piece
    return pieces[0]


def _noop(_value) -> None:
    return None


class JointTables:
    """One assembly's tables: rows add into their shard's, the shards merge, and blocks read once.

    ``factors`` keep the tables between a fit's assemblies (``PassFactors.spare_tables``).
    """

    def __init__(self, plan: JointTablePlan, factors: PassFactors | None = None) -> None:
        self.plan = plan
        self._factors = factors
        shape = (plan.n_shards, plan.table_bytes // 8)
        shards = None
        if factors is not None:
            shards, factors.spare_tables = factors.spare_tables, None
        if shards is None or shards.shape != shape:
            shards = row_array(*shape)
        self._shards = shards
        # Several shards are each zeroed by the first task to add to one, so that the pages are in
        # its cache; the one set, which every task adds to, here.
        self._zeroed = [plan.one_table_set] * plan.n_shards
        if plan.one_table_set:
            pooled_row_blocks(
                lambda start, stop: shards[0, start:stop].fill(0.0), shards.shape[1], _ZEROED
            )
        self._shard_totals = np.zeros((plan.n_shards, plan.stack_rows))
        self._shard_products = np.zeros((plan.n_shards, plan.stack_rows, len(plan.dense)))
        # The channels that a block's rows hold, none for a row not added; the tables they are
        # added to, and each fibre pass's sums per piece.
        self._held = np.zeros((len(plan.held), plan.held_rows))
        self._held_tables = np.zeros(plan.held_bytes // 8)
        self._held_block: int | None = None
        self._fibres = [
            np.zeros((len(fibre.pieces), fibre.products, fibre.width)) for fibre in plan.fibres
        ]
        self._merged = np.empty(0)
        self._totals = np.empty(0)
        self._products = np.empty((0, 0))
        self._fibre_sums: list[NDArray] = []

    def add_block(self, shard, stack, first, last, row_start, checked) -> bool:
        """Columns ``first..last`` of ``stack`` into ``shard``; see :func:`_joint_rows`."""
        plan = self.plan
        if not self._zeroed[shard]:
            self._shards[shard].fill(0.0)
            self._zeroed[shard] = True
        plain = _joint_rows(
            self._shards[shard], self._shard_totals[shard], *plan.table_layout,
            plan.index, stack, first, last, row_start, checked,
            plan.diagonal, *plan.cross, plan.n_inputs, plan.dense, *plan.derived_rows,
        )  # fmt: skip
        if plain:
            self._add_products(shard, stack, first, last, row_start)
            if plan.held:
                self._hold_rows(stack, first, last, row_start)
        return plain

    def prepare_rows(self, stack, first, last, row_start, checked) -> bool:
        """Test and form one morsel for :meth:`add_by_table`; see :func:`_prepare_rows`."""
        plan = self.plan
        return _prepare_rows(
            stack, first, last, checked, plan.diagonal, *plan.cross, plan.n_inputs,
            row_start, plan.dense, *plan.derived_rows,
        )  # fmt: skip

    def _add_products(self, shard, stack, first, last, row_start) -> None:
        """Columns ``first..last`` of every row of ``stack``, against the dense columns."""
        dense = self.plan.dense
        if len(dense):
            rows = dense[:, row_start + first : row_start + last]
            self._shard_products[shard] += np.dot(stack[:, first:last], rows.T)

    def add_by_table(self, stack, first, last, row_start) -> None:
        """Columns ``first..last``, prepared, into the one set of tables: a task per table and one
        for the totals. Rows are held after them, as a full block of them takes the pool."""
        plan = self.plan
        flat, totals = self._shards[0], self._shard_totals[0]
        n_tables = plan.n_sharded

        def task(at: int) -> None:
            if at == n_tables:
                _add_totals(totals, stack, first, last)
                self._add_products(0, stack, first, last, row_start)
                return
            _add_tables(
                flat, *plan.table_layout, plan.index, stack, first, last, row_start, at, at + 1
            )

        pooled_for(task, list(range(n_tables + 1)), 1 << 12)
        if plan.held:
            self._hold_rows(stack, first, last, row_start)

    def _hold_rows(self, stack, first, last, row_start) -> None:
        """Columns ``first..last`` of ``stack``, held; a block of rows is added once full."""
        plan = self.plan
        size = plan.held_rows
        at, stop = row_start + first, row_start + last
        while at < stop:
            block = at // size
            before = self._held_block
            if before is not None and before != block:
                self._add_held(before)
                self._held[:] = 0.0
            self._held_block = block
            end = min(stop, (block + 1) * size)
            for target, channel in zip(self._held, plan.held, strict=True):
                values = stack[channel, at - row_start : end - row_start]
                target[at - block * size : end - block * size] = values
            at = end

    def _add_held(self, block: int) -> None:
        """Block ``block``'s held rows through each wide table, a task each, and every fibre pass, a
        task per piece of its cells."""
        plan = self.plan
        start = block * plan.held_rows
        count = min(plan.held_rows, plan.index.shape[1] - start)

        def task(item: tuple[int | None, int]) -> None:
            number, piece = item
            if number is None:
                _add_tables(
                    self._held_tables, *plan.held_layout, plan.index, self._held, 0, count, start,
                    piece, piece + 1,
                )  # fmt: skip
                return
            fibre = plan.fibres[number]
            reads = np.searchsorted(plan.held, fibre.channels)
            fibre.add_rows(self._fibres[number][piece], piece, self._held, reads, block)

        items: list = [(None, table) for table in range(len(plan.tables) - plan.n_sharded)]
        items += [(at, piece) for at, sums in enumerate(self._fibres) for piece in range(len(sums))]
        pooled_for(task, items, 8 * len(plan.held) * _PIECE_ROWS)

    def add_rows(self, start: int, stop: int, stack: NDArray[np.float64]) -> None:
        """Rows ``[start, stop)``, already found plain, whose channels are ``stack``'s columns."""
        size = self.plan.shard_rows
        if self.plan.one_table_set:
            filled = stop - start
            for first in range(0, filled, TABLE_BLOCK_ROWS):
                last = min(first + TABLE_BLOCK_ROWS, filled)

                def morsel(begin: int, end: int, first: int = first) -> None:
                    self.prepare_rows(stack, first + begin, first + end, start, 0)

                pooled_row_blocks(morsel, last - first, MORSEL_ROWS)
                self.add_by_table(stack, first, last, start)
            return

        def task(shard: int) -> None:
            first = max(start, shard * size) - start
            last = min(stop, (shard + 1) * size) - start
            self.add_block(shard, stack, first, last, start, 0)

        shards = list(range(start // size, (stop - 1) // size + 1))
        pooled_for(task, shards, 1 << 12, long_items=True)

    def merge(self) -> None:
        """Add the shards in order; what the blocks read from here on. One shard is the sum."""
        if self._held_block is not None:
            self._add_held(self._held_block)
        if self._fibres:
            self._fibre_sums = pooled_for(_added_pieces, self._fibres, 1 << 12)
        for tables, zeroed in zip(self._shards, self._zeroed, strict=True):
            if not zeroed:
                tables.fill(0.0)
        if len(self._shards) == 1:
            self._merged, self._totals = self._shards[0], self._shard_totals[0]
            self._products = self._shard_products[0]
        else:
            self._merged = np.sum(self._shards, axis=0)
            self._totals = np.sum(self._shard_totals, axis=0)
            self._products = np.sum(self._shard_products, axis=0)
        self._held = np.empty((0, 0))
        self._fibres = []

    def release(self) -> None:
        """Give the tables up, to the factors that keep them: once the blocks have read them, or
        where a pass declines, which holds none through its fallback."""
        if self._factors is not None:
            self._factors.spare_tables, self._factors = self._shards, None
        self._shards = self._shard_totals = self._shard_products = np.empty((0, 0))
        self._merged = self._held_tables = np.empty(0)
        self._held = np.empty((0, 0))
        self._fibres = []

    def _entries(self, table: int, slot: int) -> NDArray:
        """One channel's entries of a table, in cell order."""
        plan = self.plan
        width = len(plan.tables[table].picks)
        sums, (starts, *_), at = self._merged, plan.table_layout, table
        if table >= plan.n_sharded:
            sums, (starts, *_), at = self._held_tables, plan.held_layout, table - plan.n_sharded
        return sums[starts[at] + slot : starts[at + 1] : width]

    def _pair_table(self, block: _Block) -> NDArray:
        table = self.plan.tables[block.table]
        levels = self.plan.levels
        rows = self._entries(block.table, block.slot).reshape(
            levels[table.left], levels[table.right]
        )
        return rows.T if block.flipped else rows

    def _fibre_value(self, block: _FibreBlock) -> NDArray:
        table = self._fibre_sums[block.fibre][:, block.entries]
        tensor, beside = (block.right, block.left) if block.flipped else (block.left, block.right)
        partner = beside.margins
        if partner is not None:
            # Entry ``(i, j)`` is bin ``i`` of margin ``at`` and column ``j`` of the other.
            table = table.reshape(len(table), partner.shape[partner.at], -1)
            table = np.tensordot(table, partner.bases[partner.at], axes=(1, 0))
            if partner.at == 0:
                table = table.transpose(0, 2, 1)
            table = table.reshape(len(table), -1)
            beside = _margin_products(beside)
        value = _contract(_margin_products(tensor), beside, table)
        return value.T if block.flipped else value

    def _block_value(self, block: _Block | _FibreBlock) -> NDArray:
        if isinstance(block, _FibreBlock):
            return self._fibre_value(block)
        support = self.plan.tables[block.table].support
        if support is not None:
            one_hot = block.right if block.flipped else block.left
            value = self._entries(block.table, 0).reshape(-1, support.width)[: one_hot.width]
            return value.T if block.flipped else value
        if self.plan.tables[block.table].right is not None:
            return _contract(block.left, block.right, self._pair_table(block))
        sums = self._entries(block.table, block.slot)
        if block.in_cells is None:
            return _level_contract(block.left, block.right, sums)
        if block.flipped:
            return _cells_contract(block.right, block.left, sums, block.in_cells).T
        return _cells_contract(block.left, block.right, sums, block.in_cells)

    def contract_tasks(self, score: NDArray, curvature: NDArray | ArrowSum) -> list[BlockTask]:
        """One task per block, adding it and its transpose into ``curvature``, and then the score."""
        plan = self.plan
        tasks: list[BlockTask] = []

        def add(block: _Block | _FibreBlock, value: NDArray) -> None:
            if block.left is block.right and value.ndim == 2:
                # One triangle, so symmetry is bit-for-bit exact.
                value = np.triu(value) + np.triu(value, k=1).T
            add_block(curvature, block.left.columns, block.right.columns, value)

        for block in plan.blocks:

            def run(_cache, _profile, block=block):
                return self._block_value(block)

            cost = block.left.width * block.right.width
            if isinstance(block, _FibreBlock):
                cost *= self._fibre_sums[block.fibre][:, block.entries].size
            elif plan.tables[block.table].support is None:
                cost *= block.left.n_levels
                if plan.tables[block.table].right is not None:
                    cost *= block.right.n_levels

            def place(value, block=block):
                add(block, value)

            tasks.append(BlockTask(len(tasks), float(cost), 8 * cost, run, place))

        def linear(_cache, _profile):
            self._add_linear(score, curvature)

        tasks.append(BlockTask(len(tasks), float(curvature.shape[0]) ** 2, 8, linear, _noop))
        return tasks

    def _sums(self, column: int, channel: int) -> NDArray:
        return self._entries(*self.plan.slot[(column, None, channel)])

    def majorant_sums(self):
        """``(predictor k, position, k's row weight summed)`` per group: a side's over each of its
        levels, a dense group's times the square of each of its columns."""
        plan = self.plan
        for k, row in enumerate(plan.sides):
            for side in row:
                sums = self._sums(side.column, plan.n_inputs + k)[side.levels]
                if side.margins is not None:
                    # A tensor's statistic reads the whole grid of its margins' bins.
                    (first, second), (n_1, n_2) = side.margins.bins, side.margins.shape
                    sums = np.bincount(first * n_2 + second, weights=sums, minlength=n_1 * n_2)
                yield k, side.group, sums if side.support is not None else sums[: side.width]
        dense = [(k, term) for k, term in plan.terms if isinstance(term, _DenseColumn)]
        for (k, group), columns in itertools.groupby(dense, lambda held: (held[0], held[1].group)):
            weight = plan.n_inputs + k
            squares = [
                self._products[plan.weighted(weight, term.row), term.row] for _k, term in columns
            ]
            yield k, group, np.array(squares)

    def majorant_total(self, k: int) -> float:
        return float(self._totals[self.plan.n_inputs + k])

    def _total(self, row: int, dense_column: int | None) -> float:
        """A stack row's total, weighted by a dense column if one is given."""
        return self._totals[row] if dense_column is None else self._products[row, dense_column]

    def _add_linear(self, score: NDArray, curvature: NDArray | ArrowSum) -> None:
        """The score, and every block of an intercept or a dense column: sums and totals only."""
        plan = self.plan
        n_channels = plan.n_channels
        for k, row in enumerate(plan.sides):
            for side in row:
                score[side.columns] += _side_sums(side, self._sums(side.column, n_channels + k))
            for at, dense_column in plan.linear[k]:
                score[at] += self._total(n_channels + k, dense_column)
        for channel, (k, other) in enumerate(packed_pairs(len(plan.sides))):
            for own, beside in dict.fromkeys(((k, other), (other, k))):
                for at, dense_column in plan.linear[own]:
                    row = plan.weighted(channel, dense_column)
                    for side in plan.sides[beside]:
                        values = _side_sums(side, self._sums(side.column, row))
                        add_block(curvature, slice(at, at + 1), side.columns, values[None, :])
            for at, dense_column in plan.linear[k]:
                row = plan.weighted(channel, dense_column)
                for to, other_column in plan.linear[other]:
                    # Each pair of one predictor's columns once, so symmetry is bit-for-bit exact.
                    if k == other and to < at:
                        continue
                    total = np.full((1, 1), self._total(row, other_column))
                    add_block(curvature, slice(at, at + 1), slice(to, to + 1), total)
