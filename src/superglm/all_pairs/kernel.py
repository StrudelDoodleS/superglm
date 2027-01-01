"""Products with the all-pairs feature matrix ``Z``, which is never formed.

:class:`PairKernel` applies ``Z Z'`` to blocks of row vectors, ``Z`` to random signs and
``Z_new Z'`` to vectors for other rows, and lists the pairs' fitted tables. A product takes one
bundle of columns at a time (``row_keys``): rows are summed into its tables, the tables are
centred, and their values are added back onto the rows (``pair_tables``, run by ``passes``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs import passes
from superglm.all_pairs.block_ops import BLOCK, BLOCK_BYTES
from superglm.all_pairs.columns import PairColumns, checked_codes
from superglm.all_pairs.level_table import LevelTable, level_table
from superglm.all_pairs.passes import RowSums, Threads
from superglm.all_pairs.row_keys import RowKeys, choose_bundles, row_keys

# Allowance in :meth:`PairKernel.memory` for the small arrays it does not list one by one.
_SMALL = 1 << 20


class PairKernel:
    """Products with every pair's centred indicators for the rows of ``columns``.

    ``cells`` counts the coefficients of the pairs kept. ``entries`` counts the pairs of uncommon
    levels that rows have, over the pairs kept, and ``visited`` how many a product reads, twice
    each, once columns are read together. Results are the same bits for any number of ``threads``.
    """

    def __init__(self, columns: PairColumns, *, threads: int = 1):
        if threads < 1:
            raise ValueError(f"NEON: threads must be at least 1, got {threads}")
        self.columns, self._threads, self.threads = columns, Threads(int(threads)), int(threads)
        self.n = len(columns.codes)
        self.cells = int(columns.levels @ (columns.scale > 0) @ columns.levels)
        self.entries = _pairs_of_uncommon_levels(columns, columns.codes)
        self._unseen = (columns.codes < 0).any(0)
        self._bundles = choose_bundles(columns.codes, columns)
        self._keys, self._levels = self._listed(self._unseen)
        self.visited = len(self._keys.partners)

    def _listed(self, unseen: NDArray) -> tuple[RowKeys, LevelTable]:
        """The rows' keys, with a place for code -1 in the columns that ``unseen`` flags."""
        levels = level_table(self.columns, self._bundles, unseen)
        return row_keys(self.columns.codes, levels, self.columns.counted, self.threads), levels

    def work(self, counted: NDArray) -> tuple[int, int]:
        """NEON: ``entries`` and ``visited`` over the rows that ``counted`` flags alone."""
        if counted.all():
            return self.entries, self.visited
        entries = _pairs_of_uncommon_levels(self.columns, self.columns.codes[counted])
        visited = self._keys.partner_count[counted[self._keys.rows]].sum(dtype=np.int64)
        return entries, int(visited)

    def product(self, rows: NDArray) -> NDArray:
        """``Z Z' rows``, for ``rows`` of shape ``(n, vectors)`` or ``(n,)``."""
        rows, shape = self._checked_rows(rows)
        source = self._sums(rows, self._keys, self._levels)
        return self._add_up(source, rows.shape[1], self._keys, self._levels).reshape(shape)

    def signs(self, count: int, seed: int) -> NDArray:
        """``Z z`` for ``count`` columns ``z`` of random signs, one sign a coefficient.

        A sign depends on ``seed``, the probe, the pair's column numbers and the cell's level codes
        only: not on the rows, on the other pairs or on ``count``.
        """

        source = partial(passes.signs, seed, self.columns.commonest, self._levels)
        return self._add_up(source, count, self._keys, self._levels)

    def read(self, a: NDArray, codes: NDArray) -> NDArray:
        """``Z_new Z' a``: the pairs' values on rows coded ``codes`` (-1, unseen, adds nothing).

        ``a`` is one value or one row of values for each row of the kernel's own columns.
        """
        a, shape = self._checked_rows(a)
        codes = checked_codes(codes, self.columns.levels)
        unseen = self._unseen | (codes < 0).any(0)
        keys, levels = self._keys, self._levels
        if (unseen != self._unseen).any():
            keys, levels = self._listed(unseen)
        new = row_keys(codes, levels, np.ones(len(codes), bool), self.threads)
        out = self._add_up(self._sums(a, keys, levels), a.shape[1], new, levels)
        return out.reshape(len(codes), *shape[1:])

    def tables(self, a: NDArray) -> Iterator[tuple[int, int, NDArray]]:
        """Each pair kept as ``(first, second, table)``: its part of ``Z Z' a`` by the two columns' levels.

        ``first < second``, and the table has a last axis of vectors when ``a`` has. Pairs come in
        the kernel's working order, not sorted.
        """
        a, shape = self._checked_rows(a)
        levels, width = self._levels, a.shape[1]
        with self._threads.pool():
            parts = [*map(self._sums(a, self._keys, levels), range(0, width, BLOCK))]
        for bundle, (start, stop) in enumerate(pairwise(levels.tables)):
            filled = [passes.aligned_blocks(stop - start) for _ in parts]
            for part, tables in zip(parts, filled, strict=True):
                part(bundle, tables)
            listed = np.hstack(filled)[:, :width]
            first, last = levels.bundles[bundle : bundle + 2]
            for i, j in np.argwhere(levels.pairs[first:last] > 0.0) + [first, 0]:
                pair = int(levels.columns[i]), int(levels.columns[j])
                rows, cells = (
                    levels.numbers[slice(*levels.code_start[c : c + 2])][1:] for c in (i, j)
                )
                kept = np.ix_(rows >= 0, cells >= 0)
                place = levels.lead[rows[rows >= 0]] + levels.shift[i, j] - start
                table = np.zeros((len(rows), len(cells), width))
                table[kept] = listed[place[:, None] + cells[cells >= 0]]
                # These are less the commonest levels' values; the pair's own have means of zero.
                shares = (slice(*self.columns.offsets[c : c + 2]) for c in pair)
                p, q = (self.columns.shares[at] for at in shares)
                table -= np.tensordot(p, table, 1)
                table -= np.tensordot(table, q, (1, 0))[:, None]
                if pair[0] > pair[1]:
                    pair, table = pair[::-1], table.swapaxes(0, 1)
                yield *pair, table.reshape(*table.shape[:2], *shape[1:])

    def memory(self, block: int) -> int:
        """Bytes the kernel holds and a product of ``block`` vectors adds at its peak, result included."""
        keys, levels, threads = self._keys, self._levels, self._threads.count
        batches = passes.table_batches(levels, self._threads)
        most = max((stop - start for start, stop in batches), default=0)
        top, names = int(levels.first[-1]), int(levels.first[-1] + keys.joints[-1])
        work = passes.largest_run(levels.tables, batches) + int(keys.keys[-1]) + (most + 4) * top
        work += min(threads, most) * levels.largest + threads * names
        if threads > 1:
            values = min(passes.VALUE_BLOCKS, len(keys.rows))
            work += max(values, int(np.diff(keys.row_start).max(initial=0)))
        copies = self.n if block == BLOCK else 2 * self.n
        result = self.n * block * np.dtype(np.float64).itemsize
        held = sum(np.asarray(array).nbytes for array in (*keys, *levels))
        return int(held + (work + copies) * BLOCK_BYTES + result + _SMALL)

    def _checked_rows(self, rows) -> tuple[NDArray[np.float64], tuple[int, ...]]:
        """The rows as a matrix, and the shape they came in."""
        rows = np.asarray(rows, dtype=np.float64)
        if rows.ndim not in (1, 2) or len(rows) != self.n:
            raise ValueError(
                f"NEON: expected values for {self.n} rows, as (rows,) or (rows, vectors); got "
                f"shape {rows.shape}"
            )
        return (rows[:, None] if rows.ndim == 1 else rows), rows.shape

    def _sums(self, rows: NDArray, keys: RowKeys, levels: LevelTable) -> Callable[[int], RowSums]:
        return lambda first: RowSums(rows, first, keys, levels, self._threads)

    def _add_up(self, source: Callable, width: int, keys: RowKeys, levels: LevelTable) -> NDArray:
        """The pairs' values for the rows of ``keys``, 16 vectors at a time from ``source(first)``."""
        with self._threads.pool():
            if width == BLOCK:
                return passes.add_up(source(0), keys, levels, self._threads)
            out = np.empty((keys.edges[-1], width))
            for first in range(0, width, BLOCK):
                part = passes.add_up(source(first), keys, levels, self._threads)
                out[:, first : first + BLOCK] = part[:, : width - first]
            return out


def _pairs_of_uncommon_levels(columns: PairColumns, codes: NDArray) -> int:
    """Pairs of uncommon levels a row of ``codes`` has, over the pairs kept, summed over rows."""
    uncommon = codes != columns.commonest
    held = uncommon.sum(1, dtype=np.int64)
    left_out = np.argwhere(np.triu(columns.scale == 0, 1))
    pairs = int(held @ (held - 1)) // 2
    return pairs - sum(int(np.count_nonzero(uncommon[:, a] & uncommon[:, b])) for a, b in left_out)
