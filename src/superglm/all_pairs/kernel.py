"""Products with the all-pairs feature matrix ``Z``, which is never formed.

:class:`PairKernel` applies ``Z Z'`` to blocks of row vectors, ``Z`` to random signs, and
``Z_new Z'`` to vectors for other rows, and lists the pairs' fitted tables. A product takes one
bundle of columns at a time (``row_keys``): rows are summed into its tables, the tables are
centred, and their values are added back onto the rows (``pair_tables``).

Threads share the work without splitting a sum. Each bundle's tables are filled and centred by
one thread. Each key's values are read by one thread, and added to a block of rows by one thread
that takes the keys in order. So every sum is formed in the same order whatever the number of
threads.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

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

# What several threads hold at once, in blocks: tables, enough bundles of them to keep every thread
# busy, and values read but not yet added to rows. A bundle or a key that needs more is taken alone.
_TABLE_BLOCKS, _VALUE_BLOCKS = 1 << 20, 1 << 19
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
        keys, top = self._keys, int(self._levels.first[-1]) + 1
        batches = self._batches(self._levels)
        starts = self._levels.cells[self._levels.bundles]
        tables = max((int(starts[b] - starts[a]) for a, b in batches), default=0)
        at_once = max((b - a for a, b in batches), default=0)
        each = max(_largest_pair(self._levels), top + int(keys.joints[-1]))
        work = tables + (at_once + 3) * top + self._threads * each + int(keys.keys[-1])
        if self._threads > 1:
            work += max(_VALUE_BLOCKS, int(np.diff(keys.row_start).max(initial=0)))
        copies = self.n if block == BLOCK else 2 * self.n
        held = keys.nbytes() + self._split.visit.nbytes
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

    def _batches(self, levels: LevelTable) -> list[tuple[int, int]]:
        """Consecutive bundles whose tables are held at once: one alone when one thread runs."""
        sizes = np.diff(levels.cells[levels.bundles])
        return _runs(sizes, _TABLE_BLOCKS if self._threads > 1 else 0)

    @contextmanager
    def _pool(self) -> Iterator[None]:
        """Keep the kernel's threads, when it has more than one, until the end of the block."""
        if self._threads == 1:
            yield
            return
        from superglm._parallel import fit_pool, parallel_config

        with parallel_config(n_jobs=self._threads), fit_pool():
            yield

    def _each(self, job: Callable, items: list) -> list:
        """``[job(item), ...]``, on the threads of :meth:`_pool`."""
        if self._threads == 1:
            return [job(item) for item in items]
        from superglm._parallel import pooled_for

        return pooled_for(job, items, 0, long_items=True)

    def _read(self, fill, width: int, keys: RowKeys, levels: LevelTable, split) -> NDArray:
        """Fill and centre the tables, 16 vectors at a time, and add up what they give each row."""
        with self._pool():
            if width == BLOCK:
                return self._read_block(fill.start(0), keys, levels, split)
            out = np.empty((split.n, width))
            for start in range(0, width, BLOCK):
                part = self._read_block(fill.start(start), keys, levels, split)
                out[:, start : start + BLOCK] = part[:, : width - start]
            return out

    def _read_block(self, fill, keys: RowKeys, levels: LevelTable, split) -> NDArray:
        out, top = _aligned_blocks(split.n), levels.first[-1]
        margins, constant = np.zeros((top, BLOCK)), np.zeros((1, BLOCK))
        starts = levels.cells[levels.bundles]
        batches = self._batches(levels)
        tables = _aligned_blocks(max((starts[b] - starts[a] for a, b in batches), default=0))
        split.each(self, lambda rows: out[rows].fill(0.0))
        for first, last in batches:

            def own(bundle, before=starts[first]):
                return int(starts[bundle]), tables[
                    starts[bundle] - before : starts[bundle + 1] - before
                ]

            heaviest = sorted(range(first, last), key=lambda b: -keys.work(b))
            centred = self._each(lambda bundle: fill.centred(bundle, *own(bundle)), heaviest)
            for bundle in range(first, last):
                bundle_margins, bundle_constant = centred[heaviest.index(bundle)]
                margins += bundle_margins
                constant += bundle_constant

            def read(piece, target=out, base=None):
                bundle, start, stop = piece
                if base is not None:
                    target = target[keys.row_start[start] - base : keys.row_start[stop] - base]
                pair_tables.read_tables(
                    target, base is None, margins, start, stop, keys.level_start, keys.levels,
                    keys.joints[bundle + 1], keys.joints[-1], keys.joint_start, keys.joint_levels,
                    keys.reach, keys.row_start, keys.rows, keys.partner_start, keys.partner_count,
                    keys.partners, levels.lead, *own(bundle), _aligned_blocks(top + keys.joints[-1]),
                )  # fmt: skip

            split.read(self, keys, first, last, read, out)
        split.each(self, lambda rows: np.add(out[rows], constant, out=out[rows]))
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
        pair = _aligned_blocks(_largest_pair(levels, levels.bundles[bundle]))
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
        pair = _aligned_blocks(_largest_pair(levels, levels.bundles[bundle]))
        for column in range(*levels.bundles[[bundle, bundle + 1]]):
            pair_tables.sign_tables(
                levels.first, levels.unseen, levels.share, levels.lead,
                self._pairs, levels.columns, self._commonest, self._seed, self._probe, column,
                shift, tables, margins, constant, pair,
            )  # fmt: skip
        return margins, constant


class _SplitRows:
    """The rows in as many blocks as threads, and where each block starts in every key's list of rows."""

    def __init__(self, keys: RowKeys, n: int, threads: int):
        self.n, self.threads = n, threads
        self.edges = np.linspace(0, n, threads + 1).astype(np.int64)
        self.visit = np.empty((keys.keys[-1] if threads > 1 else 0, threads + 1), np.int64)
        if threads > 1:
            pair_tables.split_visits(self.edges, keys.row_start, keys.rows, self.visit)

    def each(self, kernel: PairKernel, job: Callable) -> None:
        """``job(rows)`` for each block's slice of rows."""
        kernel._each(
            lambda block: job(slice(*self.edges[[block, block + 1]])), [*range(self.threads)]
        )

    def read(self, kernel: PairKernel, keys: RowKeys, first: int, last: int, read, out) -> None:
        """Read the tables of bundles ``first`` to ``last`` onto the rows of ``out``, in key order.

        One thread adds each value to its row at once. Several write the values down, a round of
        keys at a time, and then each adds one block of rows.
        """
        if self.threads == 1:
            for bundle in range(first, last):
                read((bundle, keys.keys[bundle], keys.keys[bundle + 1]))
            return
        pieces = keys.pieces(first, last, _VALUE_BLOCKS // (4 * self.threads))
        starts = keys.row_start[[start for _, start, _ in pieces] + [keys.keys[last]]]
        rounds = _runs(np.diff(starts), _VALUE_BLOCKS)
        values = _aligned_blocks(max((starts[b] - starts[a] for a, b in rounds), default=0))
        for start, stop in rounds:
            base = starts[start]
            kernel._each(lambda piece: read(piece, values, base), pieces[start:stop])
            low, high = pieces[start][1], pieces[stop - 1][2]
            kernel._each(
                lambda block: pair_tables.add_values(
                    out, values, keys.rows, keys.row_start, low, high, self.visit, block
                ),
                [*range(self.threads)],
            )


def _runs(sizes, most: int) -> list[tuple[int, int]]:
    """Split a list into runs ``(start, stop)`` whose sizes add to ``most`` or less, one item at least."""
    runs, start, total = [], 0, 0
    for i, size in enumerate(sizes):
        if i > start and total + size > most:
            runs.append((start, i))
            start, total = i, 0
        total += int(size)
    return [*runs, (start, len(sizes))] if len(sizes) else []


def _width(rows) -> int:
    return 1 if rows.ndim == 1 else rows.shape[1]


def _largest_pair(levels: LevelTable, column: int = 0) -> int:
    """Blocks in the largest table of a pair of columns from ``column`` on, commonest levels included."""
    sizes = np.sort(np.diff(levels.first[column:]) + 1)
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
