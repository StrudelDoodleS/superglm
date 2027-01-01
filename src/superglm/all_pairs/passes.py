"""One product's passes over the bundles, and how threads share them.

:func:`add_up` takes a source of centred tables, :class:`RowSums` (``Z' rows``) or :func:`signs`
(random coefficients), and adds what the tables give to every row.

Threads never split a sum. One thread fills and centres a bundle's tables, one reads a key's
values, and one adds them to a block of rows, taking the keys in order; so every sum is formed in
the same order whatever the number of threads.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from superglm._blas_threads import pooled_blas_threads
from superglm._parallel import fit_pool, parallel_config, pooled_for
from superglm.all_pairs import pair_tables
from superglm.all_pairs.block_ops import BLOCK, BLOCK_BYTES
from superglm.all_pairs.level_table import LevelTable
from superglm.all_pairs.row_keys import RowKeys

# What several threads hold at once, in blocks: tables, enough bundles of them to keep every thread
# busy, and values read but not yet added to rows. A bundle or a key that needs more is taken alone.
# With 100,000 rows, 530 uncommon levels and 8 threads a product took 70 ms at these values, 89 and
# 127 with a quarter and an eighth of the values, and about the same with fewer tables.
TABLE_BLOCKS, VALUE_BLOCKS = 1 << 20, 1 << 18
_LINE = 64  # bytes in a cache line
#: Rows in one thread's piece of a pass. The rounding of a sum follows it, so it is not a setting.
PIECE = 1 << 13


class Threads:
    """The threads a kernel runs its passes on."""

    def __init__(self, count: int):
        self.count, self._kept = count, threading.local()

    def room(self, use: str, count: int) -> NDArray:
        """``count`` uninitialised blocks, which this thread's next product has again for the same ``use``.

        It then finds their memory mapped: on 2 threads a product took 34 ms and not 39.
        """
        kept = vars(self._kept)
        if use not in kept or len(kept[use]) < count:
            kept[use] = aligned_blocks(count)
        return kept[use][:count]

    @contextmanager
    def pool(self) -> Iterator[None]:
        """Keep the threads until the end of the block, and BLAS on one thread meanwhile."""
        # Each section holds BLAS at one thread; held here too, that costs them nothing.
        with parallel_config(n_jobs=self.count), fit_pool(), pooled_blas_threads():
            yield

    def each(self, job: Callable, items) -> list:
        """``[job(item), ...]``, the items started in order, inside :meth:`pool`."""
        if self.count == 1:  # a product has 60 of these sections, each 30 us in the pool's hands
            return [job(item) for item in items]
        return pooled_for(job, list(items), 0, long_items=True)

    def over_rows(self, job: Callable[[slice], tuple], rows: int, chunk: int) -> list:
        """The sums, in order, of the arrays that ``job`` gives for every ``chunk`` of the rows.

        Each thread takes :data:`PIECE` rows at a time, so the sums do not depend on their number.
        """

        def piece(start):
            stop = min(start + PIECE, rows)
            return _summed(job(slice(i, min(i + chunk, stop))) for i in range(start, stop, chunk))

        with self.pool():
            return _summed(self.each(piece, range(0, rows, PIECE)))


def _summed(parts) -> list:
    return [sum(arrays) for arrays in zip(*parts, strict=True)]


class RowSums:
    """A source of pair tables summed from sixteen row vectors, ``rows[:, first : first + 16]``."""

    def __init__(self, rows, first: int, keys: RowKeys, levels: LevelTable, threads: Threads):
        self._keys, self._levels = keys, levels
        self._blocks, self._key_sums = _on_lines(rows, first), np.empty((keys.keys[-1], BLOCK))
        sum_keys = partial(pair_tables.sum_rows, self._blocks, keys)
        threads.each(lambda ends: sum_keys(*ends, self._key_sums), pairwise(keys.keys))
        self._sums = np.empty((levels.first[-1], BLOCK))
        pair_tables.sum_levels(self._key_sums, keys, self._sums)
        self._total = np.ones((1, len(rows))) @ self._blocks

    def __call__(self, bundle: int, tables: NDArray) -> tuple[NDArray, NDArray]:
        """Fill ``tables`` with values; returns the margins and the constant that go with them."""
        work = aligned_blocks(self._levels.first[-1] + self._keys.joints[-1])
        pair_tables.fill_tables(
            self._blocks, self._key_sums, self._keys, self._levels, bundle, tables, work
        )
        given = self._levels, self._sums, self._total
        return _centred(pair_tables.centre_tables, given, bundle, tables)


def signs(seed: int, commonest: NDArray, levels: LevelTable, first: int) -> Callable:
    """A source, as :class:`RowSums`, of random signs for probes ``first`` to ``first + 15``."""
    return partial(_centred, pair_tables.sign_tables, (levels, commonest, seed, first))


def _centred(compiled, given: tuple, bundle: int, tables: NDArray) -> tuple[NDArray, NDArray]:
    levels = given[0]
    margins, constant = np.zeros((levels.first[-1], BLOCK)), np.zeros((1, BLOCK))
    compiled(*given, bundle, tables, margins, constant, aligned_blocks(levels.largest + 1))
    return margins, constant


def add_up(source, n: int, keys: RowKeys, levels: LevelTable, threads: Threads) -> NDArray:
    """``(n, 16)``: the sum of all pairs' values for each of the rows that ``keys`` lists."""
    out = aligned_blocks(n)
    blocks = [slice(*ends) for ends in pairwise(np.linspace(0, n, threads.count + 1).astype(int))]
    margins, constant = np.zeros((levels.first[-1], BLOCK)), np.zeros((1, BLOCK))
    batches = table_batches(levels, threads)
    room = threads.room("tables", largest_run(levels.tables, batches))
    threads.each(lambda rows: out[rows].fill(0.0), blocks)
    for first, last in batches:
        places = pairwise(levels.tables[first : last + 1] - levels.tables[first])
        tables = {first + i: room[slice(*ends)] for i, ends in enumerate(places)}
        for own in threads.each(lambda bundle: source(bundle, tables[bundle]), tables):  # noqa: B023
            margins += own[0]
            constant += own[1]
        read = partial(_read, keys, levels, margins, tables)
        if threads.count == 1:
            for bundle in tables:
                read(out, None, (bundle, *keys.keys[bundle : bundle + 2]))
        else:
            _read_in_rounds(read, keys, range(first, last), out, blocks, threads)
    threads.each(lambda rows: np.add(out[rows], constant, out=out[rows]), blocks)
    return out


def _read(keys, levels, margins, tables: dict, out, base, piece: tuple[int, int, int]) -> None:
    """Read the values of a piece ``(bundle, first key, last key)`` onto the rows of ``out``.

    Unless ``base`` is ``None``: then ``out`` lists values in the order the keys list their rows,
    from place ``base`` of those lists.
    """
    bundle, first, last = piece
    if base is not None:
        out = out[keys.row_start[first] - base :]
    work = aligned_blocks(levels.first[-1] + keys.joints[-1])
    pair_tables.read_tables(
        out, base is None, margins, first, last, keys, levels, bundle, tables[bundle], work
    )


def _read_in_rounds(read, keys: RowKeys, bundles, out, blocks: list[slice], threads) -> None:
    """:func:`_read` for several threads: they write values down, then each adds one block of rows.

    A round holds as many keys as :data:`VALUE_BLOCKS` has room for.
    """
    pieces = keys.pieces(bundles, VALUE_BLOCKS // (4 * threads.count))
    if not pieces:
        return  # every row is at the commonest level of all these columns
    starts = keys.row_start[[first for _, first, _ in pieces] + [pieces[-1][2]]]
    rounds = _runs(np.diff(starts), VALUE_BLOCKS)
    values = threads.room("values", largest_run(starts, rounds))
    for start, stop in rounds:
        ends = pieces[start][1], pieces[stop - 1][2]
        threads.each(partial(read, values, starts[start]), pieces[start:stop])
        add = partial(pair_tables.add_values, out, values, keys, *ends)
        threads.each(lambda rows: add(rows.start, rows.stop), blocks)  # noqa: B023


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
    if rows.shape[1] == BLOCK and rows.flags.c_contiguous and rows.ctypes.data % _LINE == 0:
        return rows
    blocks = aligned_blocks(len(rows))
    taken = rows[:, first : first + BLOCK]
    blocks[:, : taken.shape[1]] = taken
    blocks[:, taken.shape[1] :] = 0.0
    return blocks
