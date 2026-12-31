"""Products with the all-pairs feature matrix ``Z``, which is never formed.

:class:`PairKernel` applies ``Z Z'`` to blocks of row vectors, ``Z`` to random signs, and
``Z_new Z'`` to vectors for other rows, and lists the pairs' fitted tables. A product takes one
bundle of columns at a time (``row_keys``): rows are summed into its tables, the tables are
centred, and their values are added back onto the rows (``pair_tables``).

Threads share the work without sharing a sum. Each bundle's tables are filled and centred by one
thread, and each block of rows is read back by one thread that takes the bundles in order, so
every sum is formed in the same order whatever the number of threads.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs import pair_tables
from superglm.all_pairs.block_ops import BLOCK, BLOCK_BYTES
from superglm.all_pairs.columns import PairColumns, checked_codes
from superglm.all_pairs.row_keys import (
    LevelTable,
    RowKeys,
    choose_bundles,
    level_table,
    renumbered,
    row_keys,
)

# Tables that several threads hold at once, in bytes: enough bundles to keep them busy, and
# small beside the rows' own blocks. One bundle may need more; its tables are then alone.
_TABLE_BYTES = 128 << 20
_FLOAT = np.dtype(np.float64).itemsize
_LINE = 64  # bytes in a cache line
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
        self._columns, self._threads = columns, int(threads)
        self.n = len(columns.codes)
        self.cells = int(columns.levels @ (columns.scale > 0) @ columns.levels)
        self.entries = _pairs_of_uncommon_levels(columns)
        self._unseen = (columns.codes < 0).any(0)
        self._bundles = choose_bundles(columns.codes, columns)
        self._levels = level_table(columns, self._bundles, self._unseen)
        self._keys = row_keys(columns.codes, self._levels)
        self._split = _SplitRows(self._keys, self.n, self._threads)
        self.visited = len(self._keys.partners)

    def product(self, rows: NDArray) -> NDArray:
        """``Z Z' rows``, for ``rows`` of shape ``(n, vectors)`` or ``(n,)``."""
        rows = self._checked_rows(rows)
        fill = _RowSums(rows, self._keys, self._levels, self._pairs(), self._each)
        out = self._read(fill, _width(rows), self._keys, self._levels, self._split)
        return out.reshape(rows.shape)

    def signs(self, count: int, seed: int) -> NDArray:
        """``Z z`` for ``count`` columns ``z`` of random signs, one sign a coefficient.

        A sign depends on ``seed``, the probe, the pair's column numbers and the cell's level codes
        only: not on the rows, on the other pairs or on ``count``.
        """
        fill = _Signs(seed, self._columns, self._levels, self._pairs())
        return self._read(fill, count, self._keys, self._levels, self._split)

    def read(self, a: NDArray, codes: NDArray) -> NDArray:
        """``Z_new Z' a``: the pairs' values on rows coded ``codes`` (-1, unseen, adds nothing).

        ``a`` is one value or one row of values for each row of the kernel's own columns.
        """
        a = self._checked_rows(a)
        codes = checked_codes(codes, self._columns.levels)
        unseen = self._unseen | (codes < 0).any(0)
        levels = level_table(self._columns, self._bundles, unseen)
        keys, new = renumbered(self._keys, self._levels, levels), row_keys(codes, levels)
        fill = _RowSums(a, keys, levels, self._pairs(), self._each)
        split = _SplitRows(new, len(codes), self._threads)
        out = self._read(fill, _width(a), new, levels, split)
        return out.reshape(len(codes), *a.shape[1:])

    def tables(self, a: NDArray) -> Iterator[tuple[int, int, NDArray]]:
        """Each pair kept as ``(first, second, table)``: its part of ``Z Z' a`` by the two columns' levels.

        ``first < second``, and the table has a last axis of vectors when ``a`` has. Pairs come in
        the kernel's working order, not sorted.
        """
        a = self._checked_rows(a)
        fill = _RowSums(a, self._keys, self._levels, self._pairs(), self._each)
        for bundle in range(len(self._bundles)):
            for first, second, table in fill.pairs(bundle, _width(a), self._columns):
                yield first, second, table.reshape(*table.shape[:2], *a.shape[1:])

    def memory(self, block: int) -> int:
        """Bytes the kernel holds and a product of ``block`` vectors adds at its peak, result included."""
        levels, keys = int(self._levels.first[-1]), int(self._keys.keys[-1])
        batches = self._batches(self._levels)
        tables = max((_table_rows(self._levels, batch) for batch in batches), default=0)
        at_once = max(map(len, batches), default=0)
        work = tables + at_once * _largest_pair(self._levels) + (3 * at_once + 3) * (levels + 1)
        work += self._threads * (keys + levels + 1) + keys
        copies = self.n if block == BLOCK else 2 * self.n
        held = self._keys.nbytes() + self._split.nbytes()
        return int(held + (work + copies) * BLOCK_BYTES + self.n * block * _FLOAT + _SMALL)

    def _checked_rows(self, rows) -> NDArray[np.float64]:
        rows = np.asarray(rows, dtype=np.float64)
        if rows.ndim not in (1, 2) or len(rows) != self.n:
            raise ValueError(
                f"NEON: expected values for {self.n} rows, as (rows,) or (rows, vectors); got "
                f"shape {rows.shape}"
            )
        return rows

    def _pairs(self) -> NDArray[np.float64]:
        """Every pair's variance multiplier with the columns in working order, upper triangle filled."""
        order = self._levels.columns
        return (self._columns.scale + self._columns.scale.T)[np.ix_(order, order)]

    def _batches(self, levels: LevelTable) -> list[range]:
        """Consecutive bundles whose tables are held at once: one alone when one thread runs."""
        batches: list[range] = []
        for bundle in range(len(self._bundles)):
            if self._threads > 1 and batches:
                wider = range(batches[-1].start, bundle + 1)
                if _table_rows(levels, wider) * BLOCK_BYTES <= _TABLE_BYTES:
                    batches[-1] = wider
                    continue
            batches.append(range(bundle, bundle + 1))
        return batches

    def _each(self, job: Callable, items: list, item_bytes: int = 0) -> list:
        """``[job(item), ...]``, on the kernel's threads when it has more than one."""
        if self._threads == 1:
            return [job(item) for item in items]
        from superglm._parallel import fit_pool, parallel_config, pooled_for

        with parallel_config(n_jobs=self._threads), fit_pool():
            return pooled_for(job, items, item_bytes, long_items=True)

    def _read(self, fill, width: int, keys: RowKeys, levels: LevelTable, split) -> NDArray:
        """Fill and centre the tables, 16 vectors at a time, and add up what they give each row."""
        if width == BLOCK:
            return self._read_block(fill.start(0), keys, levels, split)
        out = np.empty((split.n, width))
        for start in range(0, width, BLOCK):
            part = self._read_block(fill.start(start), keys, levels, split)
            out[:, start : start + BLOCK] = part[:, : width - start]
        return out

    def _read_block(self, fill, keys: RowKeys, levels: LevelTable, split) -> NDArray:
        out = _aligned_blocks(split.n)
        out[:] = 0.0
        count = levels.first[-1]
        margins, constant = np.zeros((count, BLOCK)), np.zeros((1, BLOCK))
        batches = self._batches(levels)
        rows = max((_table_rows(levels, batch) for batch in batches), default=0)
        tables = _aligned_blocks(rows)

        def part(bundle: int, batch: range) -> tuple[int, NDArray]:
            shift = levels.cells[levels.bundles[batch.start]]
            start, stop = levels.cells[levels.bundles[[bundle, bundle + 1]]]
            return int(start), tables[start - shift : stop - shift]

        for batch in batches:

            def centred(bundle, batch=batch):
                return fill.centred(bundle, *part(bundle, batch))

            def read(block, batch=batch):
                work = _aligned_blocks(count + keys.joints[-1])
                for bundle in batch:
                    shift, own = part(bundle, batch)
                    pair_tables.read_tables(
                        out, margins, keys.keys, keys.level_start, keys.levels, keys.joints,
                        keys.joint_start, keys.joint_levels, keys.reach, split.visit, split.place,
                        keys.rows, keys.partner_count, keys.partners, levels.lead, bundle, block,
                        shift, own, work,
                    )  # fmt: skip

            for bundle_margins, bundle_constant in self._each(centred, list(batch)):
                margins += bundle_margins
                constant += bundle_constant
            self._each(read, list(range(split.blocks)))
        out += constant
        return out


class _RowSums:
    """Pair tables summed from row vectors: the coefficients ``Z' rows`` of a product."""

    def __init__(self, rows, keys: RowKeys, levels: LevelTable, pairs, each: Callable):
        self._rows, self._keys, self._levels = rows, keys, levels
        self._pairs, self._each = pairs, each

    def start(self, first: int) -> _RowSums:
        """Take up vectors ``first`` to ``first + 15`` and sum them over each key and level."""
        keys = self._keys
        self._blocks = blocks = _as_blocks(self._rows, first)
        self._key_sums = key_sums = np.empty((keys.keys[-1], BLOCK))

        def sum_bundle(bundle):
            first, last = keys.keys[bundle], keys.keys[bundle + 1]
            pair_tables.sum_rows(blocks, keys.row_start, keys.rows, first, last, key_sums)

        self._each(sum_bundle, list(range(len(keys.keys) - 1)))
        self._sums = np.empty((self._levels.first[-1], BLOCK))
        pair_tables.sum_levels(key_sums, keys.level_start, keys.levels, self._sums)
        self._total = pair_tables.sum_all(blocks)
        return self

    def filled(self, bundle: int, shift: int, tables) -> None:
        keys, levels = self._keys, self._levels
        pair_tables.fill_tables(
            self._blocks, self._key_sums, keys.keys, keys.level_start, keys.levels, keys.joints,
            keys.joint_start, keys.joint_levels, keys.reach, keys.row_start, keys.rows,
            keys.partner_start, keys.partner_count, keys.partners, levels.lead, bundle, shift,
            tables, _aligned_blocks(levels.first[-1] + keys.joints[-1]),
        )  # fmt: skip

    def centred(self, bundle: int, shift: int, tables) -> tuple[NDArray, NDArray]:
        """Fill the bundle's tables with values; returns the margins and the constant beside them."""
        levels = self._levels
        self.filled(bundle, shift, tables)
        margins, constant = np.zeros((levels.first[-1], BLOCK)), np.zeros((1, BLOCK))
        pair = _aligned_blocks(_largest_pair(levels))
        for column in range(*levels.bundles[[bundle, bundle + 1]]):
            pair_tables.centre_tables(
                levels.first, levels.unseen, levels.share, levels.lead,
                self._pairs, self._sums, self._total, column, shift, tables, margins, constant, pair,
            )  # fmt: skip
        return margins, constant

    def pairs(self, bundle: int, width: int, columns: PairColumns):
        """``(first, second, table)`` for each pair whose earlier column is in the bundle."""
        levels = self._levels
        shift, stop = levels.cells[levels.bundles[[bundle, bundle + 1]]]
        listed, sums, total = [], [], []
        for start in range(0, width, BLOCK):
            tables = _aligned_blocks(stop - shift)
            self.start(start).filled(bundle, int(shift), tables)
            listed.append(tables), sums.append(self._sums), total.append(self._total)
        cells, sums, total = (
            np.concatenate(x, axis=-1)[..., :width] for x in (listed, sums, total)
        )
        for a in range(*levels.bundles[[bundle, bundle + 1]]):
            low, high = levels.first[[a, a + 1]]
            own = cells[levels.cells[a] - shift : levels.cells[a + 1] - shift]
            own = own.reshape(high - low, len(sums) - high, width)
            for c in range(a + 1, len(levels.columns)):
                if self._pairs[a, c] == 0:
                    continue
                here = slice(*levels.first[[c, c + 1]])
                part = own[:, here.start - high : here.stop - high]
                first, second = int(levels.columns[a]), int(levels.columns[c])
                table = _pair_values(
                    part, sums[low:high], sums[here], total[0], columns, first, second
                )
                table *= self._pairs[a, c]
                if first < second:
                    yield first, second, table
                else:
                    yield second, first, table.swapaxes(0, 1)


class _Signs:
    """Pair tables of random signs: the coefficients ``z`` of :meth:`PairKernel.signs`."""

    def __init__(self, seed: int, columns: PairColumns, levels: LevelTable, pairs):
        self._seed, self._levels, self._pairs, self._probe = seed, levels, pairs, 0
        self._commonest = columns.commonest[levels.columns]

    def start(self, first: int) -> _Signs:
        self._probe = first
        return self

    def centred(self, bundle: int, shift: int, tables) -> tuple[NDArray, NDArray]:
        levels = self._levels
        margins, constant = np.zeros((levels.first[-1], BLOCK)), np.zeros((1, BLOCK))
        pair = _aligned_blocks(_largest_pair(levels))
        for column in range(*levels.bundles[[bundle, bundle + 1]]):
            pair_tables.sign_tables(
                levels.first, levels.unseen, levels.share, levels.lead,
                self._pairs, levels.columns, self._commonest, self._seed, self._probe, column,
                shift, tables, margins, constant, pair,
            )  # fmt: skip
        return margins, constant


class _SplitRows:
    """The rows in as many blocks as threads, and where each block starts in every key's lists."""

    def __init__(self, keys: RowKeys, n: int, blocks: int):
        self.n, self.blocks = n, min(blocks, max(n, 1))
        edges = np.linspace(0, n, self.blocks + 1).astype(np.int64)
        self.visit = np.empty((keys.keys[-1], self.blocks + 1), np.int64)
        self.place = np.empty_like(self.visit)
        pair_tables.split_visits(
            edges, keys.row_start, keys.rows, keys.partner_start, keys.partner_count, self.visit,
            self.place,
        )  # fmt: skip

    def nbytes(self) -> int:
        return self.visit.nbytes + self.place.nbytes


def _width(rows) -> int:
    return 1 if rows.ndim == 1 else rows.shape[1]


def _table_rows(levels: LevelTable, bundles: range) -> int:
    """Blocks in the tables of consecutive bundles."""
    start, stop = levels.cells[levels.bundles[[bundles.start, bundles.stop]]]
    return int(stop - start)


def _largest_pair(levels: LevelTable) -> int:
    """Blocks in the largest pair's table, its commonest levels included."""
    sizes = np.sort(np.diff(levels.first) + 1)
    return int(np.prod(sizes[-2:]))


def _aligned_blocks(count: int) -> NDArray[np.float64]:
    """``(count, 16)`` uninitialised numbers that start on a cache line.

    NumPy's own arrays start 16 bytes into one, so that a block would span three lines where two
    hold it, and the third, not fetched ahead, doubles the time of a product.
    """
    size = int(count) * BLOCK_BYTES
    raw = np.empty(size + _LINE, np.uint8)
    start = -raw.ctypes.data % _LINE
    return raw[start : start + size].view(np.float64).reshape(-1, BLOCK)


def _as_blocks(rows, first: int) -> NDArray[np.float64]:
    """Sixteen columns of ``rows`` from ``first`` on cache lines, zero past the last; a copy unless they are."""
    aligned = rows.ctypes.data % _LINE == 0 and rows.flags.c_contiguous and rows.flags.writeable
    if rows.shape[1:] == (BLOCK,) and aligned:
        return rows
    blocks = _aligned_blocks(len(rows))
    taken = rows.reshape(len(rows), -1)[:, first : first + BLOCK]
    blocks[:, : taken.shape[1]] = taken
    blocks[:, taken.shape[1] :] = 0.0
    return blocks


def _pairs_of_uncommon_levels(columns: PairColumns) -> int:
    """Pairs of uncommon levels a row has, over the pairs kept, summed over rows."""
    uncommon = columns.codes != columns.commonest
    held = uncommon.sum(1, dtype=np.int64)
    left_out = np.argwhere(np.triu(columns.scale == 0, 1))
    pairs = int(held @ (held - 1)) // 2
    return pairs - sum(int(np.count_nonzero(uncommon[:, a] & uncommon[:, b])) for a, b in left_out)


def _pair_values(listed, sums_a, sums_c, total, columns: PairColumns, a: int, c: int) -> NDArray:
    """One pair's values by level codes, from its uncommon cells and the sums over each level.

    A list one longer than the uncommon levels ends with the level not seen.
    """
    codes, shares = [], []
    for column, count in ((a, len(sums_a)), (c, len(sums_c))):
        levels = columns.levels[column]
        codes.append(np.delete(np.arange(levels + 1), columns.commonest[column])[:count])
        shares.append(columns.shares[columns.offsets[column] : columns.offsets[column + 1]])
    common_a, common_c = columns.commonest[[a, c]]
    table = np.zeros((columns.levels[a] + 1, columns.levels[c] + 1, len(total)))
    table[np.ix_(*codes)] = listed
    table[codes[0], common_c] = sums_a - listed.sum(1)
    table[common_a, codes[1]] = sums_c - listed.sum(0)
    table[common_a, common_c] = total - table.sum((0, 1))
    table = table[:-1, :-1]
    rows, cells = shares[0][:, None, None], shares[1][:, None]
    table = table - rows * table.sum(0)
    table -= cells * table.sum(1, keepdims=True)
    table -= (rows * table).sum(0)
    table -= (cells * table).sum(1, keepdims=True)
    return table
