"""One product's passes over the bundles, and how threads share them.

:func:`add_up` takes a source of centred tables, :class:`RowSums` (``Z' rows``) or :class:`Signs`
(random coefficients), and adds what the tables give to every row.

Threads never split a sum. One thread fills and centres a bundle's tables, one reads a key's
values, and one adds them to a block of rows, taking the keys in order; so every sum is formed in
the same order whatever the number of threads.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs import pair_tables
from superglm.all_pairs.block_ops import BLOCK, BLOCK_BYTES
from superglm.all_pairs.row_keys import LevelTable, RowKeys

# What several threads hold at once, in blocks: tables, enough bundles of them to keep every thread
# busy, and values read but not yet added to rows. A bundle or a key that needs more is taken alone.
# With 100,000 rows, 530 uncommon levels and 8 threads a product took 70 ms at these values, 89 and
# 127 with a quarter and an eighth of the values, and about the same with fewer tables.
TABLE_BLOCKS, VALUE_BLOCKS = 1 << 20, 1 << 18
_LINE = 64  # bytes in a cache line
#: Rows in one thread's piece of a pass. The rounding of a sum follows it, so it is not a setting.
PIECE = 1 << 13
#: Rows of a matrix from which BLAS may use the threads. On 8 of them a factor and its triangular
#: inverse took 153 ms against 320 on one at 3,000 rows. At 1,200 they took 17 against 30 on their own,
#: but far longer than one thread beside other work, whose cores the waiting threads of BLAS take.
DENSE_SIZE = 2000


class Threads:
    """The threads a kernel runs its passes on."""

    def __init__(self, count: int):
        self.count = count

    @contextmanager
    def pool(self) -> Iterator[None]:
        """Keep the threads until the end of the block, and BLAS on one thread meanwhile."""
        from superglm._blas_threads import pooled_blas_threads

        if self.count == 1:
            with pooled_blas_threads():
                yield
            return
        from superglm._parallel import fit_pool, parallel_config

        # Each section holds BLAS at one thread; held here too, that costs them nothing.
        with parallel_config(n_jobs=self.count), fit_pool(), pooled_blas_threads():
            yield

    @contextmanager
    def dense(self, size: int) -> Iterator[None]:
        """Let BLAS use the threads for matrices of ``size`` rows, where that is quicker.

        Only inside :meth:`pool`, and while no other fit in the process needs BLAS on one thread.
        """
        if self.count == 1 or size < DENSE_SIZE:
            yield
            return
        from superglm._blas_threads import dense_blas_threads

        with dense_blas_threads(self.count):
            yield

    def each(self, job: Callable, items) -> list:
        """``[job(item), ...]``, the items started in order."""
        if self.count == 1:
            return [job(item) for item in items]
        from superglm._parallel import pooled_for

        return pooled_for(job, list(items), 0, long_items=True)


class WorkSpace:
    """An uninitialised array kept between products, which then find its memory mapped.

    A product that runs beside another finds none to spare and gets its own.
    """

    def __init__(self):
        self._spare: list[NDArray] = []

    @contextmanager
    def __call__(self, count: int) -> Iterator[NDArray]:
        """``count`` blocks, until the end of the ``with``."""
        try:
            kept = self._spare.pop()
        except IndexError:
            kept = None
        if kept is None or len(kept) < count:
            kept = aligned_blocks(count)
        yield kept[:count]
        self._spare[:] = [kept]


class RowBlocks:
    """The rows in one block a thread, and where each block starts in every key's list of rows."""

    def __init__(self, keys: RowKeys, n: int, threads: Threads):
        self.n, self.edges = n, np.linspace(0, n, threads.count + 1).astype(np.int64)
        shared = threads.count > 1
        self.visit = np.empty((keys.keys[-1] if shared else 0, threads.count + 1), np.int64)
        if shared:
            pair_tables.split_visits(self.edges, keys.row_start, keys.rows, self.visit)
        self.room, self.values = WorkSpace(), WorkSpace()

    def slices(self) -> list[slice]:
        return [slice(*ends) for ends in zip(self.edges[:-1], self.edges[1:], strict=True)]


@dataclass(frozen=True)
class Layout:
    """Rows as key lists, the level numbers the keys go by, and the pairs' variance multipliers."""

    keys: RowKeys
    levels: LevelTable
    pairs: NDArray[np.float64]


class RowSums:
    """Pair tables summed from sixteen row vectors, ``rows[:, first : first + 16]``: ``Z' rows``."""

    def __init__(self, rows, first: int, layout: Layout, threads: Threads):
        self._layout, keys = layout, layout.keys
        self._blocks = blocks = _on_lines(rows, first)
        self._key_sums = key_sums = np.empty((keys.keys[-1], BLOCK))

        def sum_bundle(bundle):
            ends = keys.keys[bundle], keys.keys[bundle + 1]
            pair_tables.sum_rows(blocks, keys.row_start, keys.rows, *ends, key_sums)

        threads.each(sum_bundle, range(len(keys.keys) - 1))
        self.sums = np.empty((layout.levels.first[-1], BLOCK))
        pair_tables.sum_levels(key_sums, keys.level_start, keys.levels, self.sums)
        self.total = pair_tables.sum_all(blocks)

    def fill(self, bundle: int, tables) -> None:
        """Sum the rows into the bundle's ``tables``, not centred."""
        keys, levels = self._layout.keys, self._layout.levels
        pair_tables.fill_tables(
            self._blocks, self._key_sums, keys.keys, keys.level_start, keys.levels, keys.joints,
            keys.joint_start, keys.joint_levels, keys.reach, keys.row_start, keys.rows,
            keys.partner_start, keys.partner_count, keys.partners, levels.lead, bundle,
            levels.tables[bundle], tables, aligned_blocks(levels.first[-1] + keys.joints[-1]),
        )  # fmt: skip

    def centred(self, bundle: int, tables) -> tuple[NDArray, NDArray]:
        """Fill ``tables`` with values; returns the margins and the constant that go with them."""
        self.fill(bundle, tables)
        levels = self._layout.levels
        margins, constant, pair = _work(levels, bundle)
        for column in range(*levels.bundles[[bundle, bundle + 1]]):
            pair_tables.centre_tables(
                levels.first, levels.unseen, levels.share, levels.lead, self._layout.pairs,
                self.sums, self.total, column, levels.tables[bundle], tables, margins, constant, pair,
            )  # fmt: skip
        return margins, constant


class Signs:
    """Pair tables of random signs for probes ``first`` to ``first + 15``."""

    def __init__(self, seed: int, first: int, commonest, layout: Layout):
        self._draw = (layout.levels.columns, commonest[layout.levels.columns], seed, first)
        self._layout = layout

    def centred(self, bundle: int, tables) -> tuple[NDArray, NDArray]:
        """As :meth:`RowSums.centred`."""
        levels = self._layout.levels
        margins, constant, pair = _work(levels, bundle)
        for column in range(*levels.bundles[[bundle, bundle + 1]]):
            pair_tables.sign_tables(
                levels.first, levels.unseen, levels.share, levels.lead, self._layout.pairs,
                *self._draw, column, levels.tables[bundle], tables, margins, constant, pair,
            )  # fmt: skip
        return margins, constant


def add_up(source, layout: Layout, blocks: RowBlocks, threads: Threads) -> NDArray[np.float64]:
    """``(rows, 16)``: the sum of all pairs' values for each row of ``layout``."""
    keys, levels = layout.keys, layout.levels
    out = aligned_blocks(blocks.n)
    margins, constant = np.zeros((levels.first[-1], BLOCK)), np.zeros((1, BLOCK))
    batches = table_batches(levels, threads)
    threads.each(lambda rows: out[rows].fill(0.0), blocks.slices())
    with blocks.room(largest_run(levels.tables, batches)) as room:
        for first, last in batches:
            starts = levels.tables[first : last + 1] - levels.tables[first]
            tables = {
                first + i: room[start:stop]
                for i, (start, stop) in enumerate(zip(starts[:-1], starts[1:], strict=True))
            }
            heaviest_first = sorted(tables, key=lambda bundle: -keys.work(bundle))
            found = threads.each(partial(_centred, source, tables), heaviest_first)
            centred = dict(zip(heaviest_first, found, strict=True))
            for bundle in tables:
                margins += centred[bundle][0]
                constant += centred[bundle][1]
            if threads.count > 1:
                _read_in_rounds(layout, margins, tables, out, blocks, threads)
                continue
            for bundle in tables:
                ends = keys.keys[bundle : bundle + 2]
                _read(layout, margins, tables, out, None, (bundle, *ends))
    threads.each(lambda rows: np.add(out[rows], constant, out=out[rows]), blocks.slices())
    return out


def _centred(source, tables: dict, bundle: int) -> tuple[NDArray, NDArray]:
    return source.centred(bundle, tables[bundle])


def _read(layout: Layout, margins, tables: dict, out, base, piece: tuple[int, int, int]) -> None:
    """Read the values of a piece ``(bundle, first key, last key)`` onto the rows of ``out``.

    Unless ``base`` is ``None``: then ``out`` lists values in the order the keys list their rows,
    from place ``base`` of those lists.
    """
    keys, levels = layout.keys, layout.levels
    bundle, first, last = piece
    if base is not None:
        out = out[keys.row_start[first] - base : keys.row_start[last] - base]
    pair_tables.read_tables(
        out, base is None, margins, first, last, keys.level_start, keys.levels,
        keys.joints[bundle + 1], keys.joints[-1], keys.joint_start, keys.joint_levels, keys.reach,
        keys.row_start, keys.rows, keys.partner_start, keys.partner_count, keys.partners,
        levels.lead, levels.tables[bundle], tables[bundle],
        aligned_blocks(levels.first[-1] + keys.joints[-1]),
    )  # fmt: skip


def _read_in_rounds(layout: Layout, margins, tables: dict, out, blocks: RowBlocks, threads) -> None:
    """:func:`_read` for several threads: they write values down, then each adds one block of rows.

    A round holds as many keys as :data:`VALUE_BLOCKS` has room for.
    """
    keys = layout.keys
    pieces = keys.pieces(min(tables), max(tables) + 1, VALUE_BLOCKS // (4 * threads.count))
    if not pieces:
        return  # every row is at the commonest level of all these columns
    starts = keys.row_start[[first for _, first, _ in pieces] + [pieces[-1][2]]]
    rounds = _runs(np.diff(starts), VALUE_BLOCKS)
    with blocks.values(largest_run(starts, rounds)) as values:
        for start, stop in rounds:
            first, last = pieces[start][1], pieces[stop - 1][2]
            write = partial(_read, layout, margins, tables, values, starts[start])
            threads.each(write, pieces[start:stop])
            lists = keys.rows, keys.row_start, first, last, blocks.visit
            threads.each(partial(pair_tables.add_values, out, values, *lists), range(threads.count))


def row_pieces(rows: int) -> list[slice]:
    """The rows cut into pieces of :data:`PIECE`."""
    return [slice(start, min(start + PIECE, rows)) for start in range(0, rows, PIECE)]


def table_batches(levels: LevelTable, threads: Threads) -> list[tuple[int, int]]:
    """Consecutive bundles whose tables are held at once: one alone when one thread runs."""
    return _runs(np.diff(levels.tables), TABLE_BLOCKS if threads.count > 1 else 0)


def _runs(sizes, most: int) -> list[tuple[int, int]]:
    """Split a list into runs ``(start, stop)`` whose sizes add to ``most`` or less, one item at least."""
    runs, start, total = [], 0, 0
    for i, size in enumerate(sizes):
        if i > start and total + size > most:
            runs.append((start, i))
            start, total = i, 0
        total += int(size)
    return [*runs, (start, len(sizes))] if len(sizes) else []


def largest_run(starts, runs: list[tuple[int, int]]) -> int:
    """The most places any run covers, where item ``i`` covers ``starts[i]`` to ``starts[i + 1]``."""
    return max((int(starts[stop] - starts[start]) for start, stop in runs), default=0)


def largest_pair(levels: LevelTable, column: int = 0) -> int:
    """Blocks in the largest table of a pair of columns from ``column`` on, commonest levels included."""
    sizes = np.sort(np.diff(levels.first[column:]) + 1)
    return int(np.prod(sizes[-2:]))


def _work(levels: LevelTable, bundle: int) -> tuple[NDArray, NDArray, NDArray]:
    """Zero margins and constant for one bundle, and work space for one pair's table."""
    pair = aligned_blocks(largest_pair(levels, levels.bundles[bundle]))
    return np.zeros((levels.first[-1], BLOCK)), np.zeros((1, BLOCK)), pair


def aligned_blocks(count: int) -> NDArray[np.float64]:
    """``(count, 16)`` uninitialised numbers that start on a cache line.

    NumPy's own arrays start 16 bytes into one, so that a block would span three lines where two
    hold it, and the third, not fetched ahead, doubles the time of a product.
    """
    size = int(count) * BLOCK_BYTES
    raw = np.empty(size + _LINE, np.uint8)
    start = -raw.ctypes.data % _LINE
    return raw[start : start + size].view(np.float64).reshape(-1, BLOCK)


def _on_lines(rows, first: int) -> NDArray[np.float64]:
    """Sixteen columns of ``rows`` from ``first`` on cache lines, zero past the last; a copy unless they are."""
    aligned = rows.ctypes.data % _LINE == 0 and rows.flags.c_contiguous and rows.flags.writeable
    if rows.shape[1] == BLOCK and aligned:
        return rows
    blocks = aligned_blocks(len(rows))
    taken = rows[:, first : first + BLOCK]
    blocks[:, : taken.shape[1]] = taken
    blocks[:, taken.shape[1] :] = 0.0
    return blocks
