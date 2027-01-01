"""Products with the all-pairs feature matrix ``Z``, which is never formed.

:class:`PairKernel` applies ``Z Z'`` to blocks of row vectors, ``Z`` to random signs and
``Z_new Z'`` to vectors for other rows, and lists the pairs' fitted tables. A product takes one
bundle of columns at a time (``row_keys``): rows are summed into its tables, the tables are
centred, and their values are added back onto the rows (``pair_tables``, run by ``passes``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs import passes
from superglm.all_pairs.block_ops import BLOCK, BLOCK_BYTES
from superglm.all_pairs.columns import PairColumns, checked_codes
from superglm.all_pairs.level_table import level_table
from superglm.all_pairs.passes import Layout, RowBlocks, RowSums, Signs, Threads
from superglm.all_pairs.row_keys import choose_bundles, renumbered, row_keys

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
        levels = level_table(columns, self._bundles, self._unseen)
        order = levels.columns
        self._pairs = (columns.scale + columns.scale.T)[np.ix_(order, order)]
        self._layout = Layout(row_keys(columns.codes, levels, columns.counted), levels, self._pairs)
        self._blocks = RowBlocks(self._layout.keys, self.n, self._threads)
        self.visited = len(self._layout.keys.partners)

    def work(self, counted: NDArray) -> tuple[int, int]:
        """NEON: ``entries`` and ``visited`` over the rows that ``counted`` flags alone."""
        if counted.all():
            return self.entries, self.visited
        entries = _pairs_of_uncommon_levels(self.columns, self.columns.codes[counted])
        keys = self._layout.keys
        return entries, int(keys.partner_count[counted[keys.rows]].sum(dtype=np.int64))

    def product(self, rows: NDArray) -> NDArray:
        """``Z Z' rows``, for ``rows`` of shape ``(n, vectors)`` or ``(n,)``."""
        rows, shape = self._checked_rows(rows)
        sums = self._sums(rows, self._layout)
        return self._add_up(sums, rows.shape[1], self._layout, self._blocks).reshape(shape)

    def signs(self, count: int, seed: int) -> NDArray:
        """``Z z`` for ``count`` columns ``z`` of random signs, one sign a coefficient.

        A sign depends on ``seed``, the probe, the pair's column numbers and the cell's level codes
        only: not on the rows, on the other pairs or on ``count``.
        """

        def drawn(first):
            return Signs(seed, first, self.columns.commonest, self._layout)

        return self._add_up(drawn, count, self._layout, self._blocks)

    def read(self, a: NDArray, codes: NDArray) -> NDArray:
        """``Z_new Z' a``: the pairs' values on rows coded ``codes`` (-1, unseen, adds nothing).

        ``a`` is one value or one row of values for each row of the kernel's own columns.
        """
        a, shape = self._checked_rows(a)
        codes = checked_codes(codes, self.columns.levels)
        levels = level_table(self.columns, self._bundles, self._unseen | (codes < 0).any(0))
        own = Layout(
            renumbered(self._layout.keys, self._layout.levels, levels), levels, self._pairs
        )
        new = Layout(row_keys(codes, levels), levels, self._pairs)
        blocks = RowBlocks(new.keys, len(codes), self._threads)
        out = self._add_up(self._sums(a, own), a.shape[1], new, blocks)
        return out.reshape(len(codes), *shape[1:])

    def tables(self, a: NDArray) -> Iterator[tuple[int, int, NDArray]]:
        """Each pair kept as ``(first, second, table)``: its part of ``Z Z' a`` by the two columns' levels.

        ``first < second``, and the table has a last axis of vectors when ``a`` has. Pairs come in
        the kernel's working order, not sorted.
        """
        a, shape = self._checked_rows(a)
        levels, width = self._layout.levels, a.shape[1]
        parts = [self._sums(a, self._layout)(first) for first in range(0, width, BLOCK)]
        if not parts:
            return
        sums = np.hstack([part.sums for part in parts])[:, :width]
        total = np.hstack([part.total for part in parts])[0, :width]
        for bundle in range(len(self._bundles)):
            start, stop = levels.tables[bundle : bundle + 2]
            filled = [passes.aligned_blocks(stop - start) for _ in parts]
            for part, tables in zip(parts, filled, strict=True):
                part.fill(bundle, tables)
            listed = np.hstack(filled)[:, :width]
            for i in range(*levels.bundles[bundle : bundle + 2]):
                low, high = levels.first[i : i + 2]
                for j in np.flatnonzero(self._pairs[i, i + 1 :]) + i + 1:
                    here = slice(*levels.first[j : j + 2])
                    own = levels.lead[low:high, None] + levels.shift[i, j] - start
                    cells = listed[own + np.arange(here.start, here.stop)]
                    pair = int(levels.columns[i]), int(levels.columns[j])
                    table = _pair_values(
                        cells, sums[low:high], sums[here], total, self.columns, pair
                    )
                    table *= self._pairs[i, j]
                    if pair[0] > pair[1]:
                        pair, table = pair[::-1], table.swapaxes(0, 1)
                    yield *pair, table.reshape(*table.shape[:2], *shape[1:])

    def memory(self, block: int) -> int:
        """Bytes the kernel holds and a product of ``block`` vectors adds at its peak, result included."""
        keys, levels = self._layout.keys, self._layout.levels
        batches = passes.table_batches(levels, self._threads)
        top = int(levels.first[-1]) + 1
        most = max((stop - start for start, stop in batches), default=0)
        work = passes.largest_run(levels.tables, batches) + (most + 3) * top + int(keys.keys[-1])
        threads, names = self._threads.count, top + int(keys.joints[-1])
        work += max(min(threads, most) * int(levels.largest.max(initial=0)), threads * names)
        if threads > 1:
            values = min(passes.VALUE_BLOCKS, len(keys.rows))
            work += max(values, int(np.diff(keys.row_start).max(initial=0)))
        copies = self.n if block == BLOCK else 2 * self.n
        result = self.n * block * np.dtype(np.float64).itemsize
        held = keys.nbytes() + self._blocks.visit.nbytes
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

    def _sums(self, rows, layout: Layout) -> Callable[[int], RowSums]:
        return lambda first: RowSums(rows, first, layout, self._threads)

    def _add_up(self, source: Callable, width: int, layout: Layout, blocks: RowBlocks) -> NDArray:
        """The pairs' values for ``layout``'s rows, 16 vectors at a time from ``source(first)``."""
        with self._threads.pool():
            if width == BLOCK:
                return passes.add_up(source(0), layout, blocks, self._threads)
            out = np.empty((blocks.n, width))
            for first in range(0, width, BLOCK):
                part = passes.add_up(source(first), layout, blocks, self._threads)
                out[:, first : first + BLOCK] = part[:, : width - first]
            return out


def _pairs_of_uncommon_levels(columns: PairColumns, codes: NDArray) -> int:
    """Pairs of uncommon levels a row of ``codes`` has, over the pairs kept, summed over rows."""
    uncommon = codes != columns.commonest
    held = uncommon.sum(1, dtype=np.int64)
    left_out = np.argwhere(np.triu(columns.scale == 0, 1))
    pairs = int(held @ (held - 1)) // 2
    return pairs - sum(int(np.count_nonzero(uncommon[:, a] & uncommon[:, b])) for a, b in left_out)


def _pair_values(listed, sums_a, sums_b, total, columns: PairColumns, pair) -> NDArray:
    """One pair's values by level codes, from its uncommon cells and the row sums of each level.

    A list one longer than the uncommon levels ends with the level not seen.
    """
    codes, shares = [], []
    for column, count in zip(pair, (len(sums_a), len(sums_b)), strict=True):
        levels = columns.levels[column]
        codes.append(np.delete(np.arange(levels + 1), columns.commonest[column])[:count])
        shares.append(columns.shares[columns.offsets[column] : columns.offsets[column + 1]])
    common_a, common_b = columns.commonest[list(pair)]
    table = np.zeros((*(columns.levels[list(pair)] + 1), len(total)))
    table[np.ix_(*codes)] = listed
    table[codes[0], common_b] = sums_a - listed.sum(1)
    table[common_a, codes[1]] = sums_b - listed.sum(0)
    table[common_a, common_b] = total - table.sum((0, 1))
    table = table[:-1, :-1]
    shares_a, shares_b = shares[0][:, None, None], shares[1][:, None]
    table = table - shares_a * table.sum(0)
    table -= shares_b * table.sum(1, keepdims=True)
    table -= (shares_a * table).sum(0)
    table -= (shares_b * table).sum(1, keepdims=True)
    return table
