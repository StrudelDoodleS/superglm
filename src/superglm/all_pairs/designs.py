"""Named designs made for the all-pairs solver: every column's own level effects, dense columns, a stack.

:class:`LevelEffects` is ``X`` for one indicator a level of coded columns, :class:`DenseColumns`
for an explicit matrix such as a spline basis, and :class:`StackedDesign` puts designs side by
side. Each is a ``named.NamedDesign`` over the same rows.

Method: a row lists its uncommon levels only. A level is named by its *slot*: row ``i`` holds
``held[start[i] : start[i + 1]]``, ascending, so the slots of one column (``first[c]`` to
``first[c + 1]``) lie together. A column's commonest level is what its other levels leave of the
row's own total, so it costs nothing a row. Sums over rows are formed a piece of ``passes.PIECE``
rows at a time and added in order, so they do not depend on the number of threads.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise

import numpy as np
import numpy.random
from numba import njit
from numpy.typing import NDArray

from superglm.all_pairs import passes
from superglm.all_pairs.block_ops import BLOCK, add, clear, copy, gather, scatter
from superglm.all_pairs.columns import PairColumns
from superglm.all_pairs.level_table import level_table
from superglm.all_pairs.named import NamedDesign
from superglm.all_pairs.passes import Threads, aligned_blocks


@njit(cache=True, nogil=True)
def add_levels(table, start, held, first_row, last_row, out, first, width):
    """Add to ``out[:, first : first + width]`` each row's ``table[s]`` for its slots, and the last block."""
    block, every = np.empty((1, BLOCK)), table[-1:]
    for i in range(first_row, last_row):
        clear(block, 0, 1)
        gather(table, held, start[i], start[i + 1], every, block, 0)
        for k in range(width):
            out[i, first + k] += block[0, k]


@njit(cache=True, nogil=True)
def sum_levels(rows, first, width, start, held, first_row, last_row, table):
    """``table[s]``: the sum of ``rows[:, first : first + width]`` over the rows that hold slot ``s``.

    The block after the last slot is the sum over all rows.
    """
    clear(table, 0, len(table))
    block, total = np.zeros((1, BLOCK)), np.zeros((1, BLOCK))
    for i in range(first_row, last_row):
        for k in range(width):
            block[0, k] = rows[i, first + k]
        add(total, 0, block, 0)
        scatter(table, held, start[i], start[i + 1], block, 0)
    copy(table, len(table) - 1, total, 0)


@njit(cache=True, nogil=True)
def count_pairs(start, held, weights, first, first_column, last_column, gram):
    """``gram[s, t] += weight`` for the slots ``s <= t`` a row holds, ``s`` in the columns given.

    A column at a time, so that the additions stay in the rows of one column's slots.
    """
    place = np.empty(len(weights), np.int64)
    for i in range(len(weights)):
        at = start[i]
        while at < start[i + 1] and held[at] < first[first_column]:
            at += 1
        place[i] = at
    for c in range(first_column, last_column):
        end = first[c + 1]
        for i in range(len(weights)):
            at = place[i]
            if at < start[i + 1] and held[at] < end:
                row, weight = gram[held[at]], weights[i]
                for q in range(at, start[i + 1]):
                    row[held[q]] += weight
                place[i] = at + 1


class _Rows:
    """What the designs share: ``rows``, ``size``, ``threads``, and products a piece of the rows at a time."""

    rows: int
    size: int
    threads: Threads

    def adder(self, coefficients: NDArray) -> Callable[[slice, NDArray], None]:
        """A function that adds ``X B`` to an array on a slice of the rows."""
        raise NotImplementedError

    def multiply(self, coefficients: NDArray) -> NDArray:
        """NEON: ``X B``."""
        out, onto = np.empty((self.rows, coefficients.shape[1])), self.adder(coefficients)

        def fill(at):
            out[at] = 0.0
            onto(at, out)
            return ()

        self.threads.over_rows(fill, self.rows)
        return out


class LevelEffects(_Rows):
    """NEON: a named design with one 0/1 column for each level of coded columns.

    NEON facts: ``columns`` the ``PairColumns`` the kernel uses; ``chosen`` the numbers of the
    columns to give effects, all when ``None``; coefficients run column after column in that order,
    level after level; a row at an unseen level (code -1) gets nothing from that column;
    ``threads`` changes no bit of any result.
    """

    def __init__(
        self, columns: PairColumns, chosen: Sequence[int] | None = None, *, threads: int = 1
    ):
        which = np.arange(len(columns.levels)) if chosen is None else np.array(chosen, np.int64)
        offsets = np.concatenate(([0], np.cumsum(columns.levels[which])))
        self.size, self.rows, self.threads = int(offsets[-1]), len(columns.codes), Threads(threads)
        table = level_table(columns, [which.tolist()], (columns.codes < 0).any(axis=0))
        # A slot is a level's working number. By coefficient; a commonest level's is -1.
        self._slot = np.delete(table.numbers, table.code_start[:-1])
        self._common, self._first = offsets[:-1] + columns.commonest[which], table.first
        counts, held = [], []
        for start in range(0, self.rows, passes.PIECE):
            codes = columns.codes[start : start + passes.PIECE, which]
            slots = table.numbers[table.code_start[:-1] + codes + 1]
            counts.append((slots >= 0).sum(axis=1))
            held.append(slots[slots >= 0])
        self._start = np.cumsum(np.concatenate([[0], *counts]))
        self._held = np.concatenate(held).astype(
            np.uint16 if self._first[-1] < 1 << 16 else np.uint32
        )

    def adder(self, coefficients: NDArray) -> Callable[[slice, NDArray], None]:
        tables = []
        for first in range(0, coefficients.shape[1], BLOCK):
            part = np.zeros((self.size, BLOCK))
            width = coefficients[:, first : first + BLOCK].shape[1]
            part[:, :width] = coefficients[:, first : first + BLOCK]
            table = aligned_blocks(self._first[-1] + 1)  # the last block is for every row
            table[:] = 0.0
            table[self._slot] = part
            table[:-1] -= np.repeat(part[self._common], np.diff(self._first), axis=0)
            table[-1] = part[self._common].sum(axis=0)
            tables.append((table, first, width))

        def onto(at, out):
            for table, first, width in tables:
                add_levels(table, self._start, self._held, at.start, at.stop, out, first, width)

        return onto

    def gather(self, rows: NDArray) -> NDArray:
        """NEON: ``X' R``: the sum of the row values at each level."""
        rows = np.ascontiguousarray(rows, dtype=np.float64)
        out = np.empty((self.size, rows.shape[1]))
        for first in range(0, rows.shape[1], BLOCK):
            width = min(BLOCK, rows.shape[1] - first)

            def sums(at, first=first, width=width):
                table = aligned_blocks(self._first[-1] + 1)
                sum_levels(rows, first, width, self._start, self._held, at.start, at.stop, table)
                return (table,)

            (table,) = self.threads.over_rows(sums, self.rows)
            out[:, first : first + width] = self._by_level(table)[:, :width]
        return out

    def gram(self, weights: NDArray) -> NDArray:
        """NEON: ``X' W X``: the summed weight of the rows at each pair of levels."""
        raw = np.zeros((self._first[-1] + 1,) * 2)
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        # Every run of columns looks at all rows first, so one thread takes them in one.
        runs = 4 * self.threads.count if self.threads.count > 1 else 1
        edges = np.linspace(0, len(self._common), runs + 1).astype(int)

        def count(run):
            start, stop = run
            count_pairs(self._start, self._held, weights, self._first, start, stop, raw)

        with self.threads.pool():
            self.threads.each(count, pairwise(edges))
        raw += np.triu(raw, 1).T
        raw[-1] = raw[:, -1] = np.append(np.diagonal(raw)[:-1], weights.sum())
        gram = np.tril(self._by_level(self._by_level(raw).T))
        return gram + np.tril(gram, -1).T  # the same rounding on both sides

    def _by_level(self, table: NDArray) -> NDArray:
        """Sums by slot, and over all rows in the last block, turned into sums by level."""
        out = table[self._slot]
        others = np.add.reduceat(table, self._first, axis=0)[:-1]
        others[np.diff(self._first) == 0] = 0.0  # a column of one level has no slot
        out[self._common] -= others
        return out


class DenseColumns(_Rows):
    """NEON: a named design held as an explicit matrix, one row for each row of the table."""

    def __init__(self, matrix: NDArray, *, threads: int = 1):
        self._matrix, self.threads = np.asarray(matrix, dtype=np.float64), Threads(threads)
        self.rows, self.size = self._matrix.shape

    def gram(self, weights: NDArray) -> NDArray:
        gram = self._sum(lambda at: self._matrix[at].T @ (weights[at, None] * self._matrix[at]))
        return (gram + gram.T) / 2.0

    def adder(self, coefficients: NDArray) -> Callable[[slice, NDArray], None]:

        def onto(at, out):
            out[at] += self._matrix[at] @ coefficients

        return onto

    def gather(self, rows: NDArray) -> NDArray:
        rows = np.ascontiguousarray(rows)
        return self._sum(lambda at: self._matrix[at].T @ rows[at])

    def _sum(self, part: Callable[[slice], NDArray]) -> NDArray:
        return self.threads.over_rows(lambda at: (part(at),), self.rows)[0]


class StackedDesign(_Rows):
    """NEON: named designs side by side, their coefficients one after another."""

    def __init__(self, parts: Sequence):
        rows = {part.rows for part in parts}
        if len(rows) != 1:
            raise ValueError(
                f"NEON: the parts must have the same number of rows; they have {rows}."
            )
        (self.rows,) = rows
        self.threads = max((part.threads for part in parts), key=lambda threads: threads.count)
        self._parts = list(parts)
        ends = np.cumsum([0, *(part.size for part in parts)]).tolist()
        self.size, self._at = ends[-1], [slice(*at) for at in pairwise(ends)]

    def gram(self, weights: NDArray) -> NDArray:
        out = np.empty((self.size, self.size))
        for i, one in enumerate(self._at):
            out[one, one] = self._parts[i].gram(weights)
            for j in range(i):
                block = _cross(self._parts[i], self._parts[j], weights)
                out[one, self._at[j]], out[self._at[j], one] = block, block.T
        return out

    def adder(self, coefficients: NDArray) -> Callable[[slice, NDArray], None]:
        adders = [part.adder(coefficients[at]) for part, at in zip(self._parts, self._at)]

        def onto(at, out):
            for one in adders:
                one(at, out)

        return onto

    def gather(self, rows: NDArray) -> NDArray:
        return np.vstack([part.gather(rows) for part in self._parts])


def _cross(one: NamedDesign, two: NamedDesign, weights: NDArray) -> NDArray:
    """``X_1' W X_2``: the narrower design's columns formed 16 at a time and gathered by the other."""
    if one.size > two.size:
        return _cross(two, one, weights).T
    out = np.empty((one.size, two.size))
    for first in range(0, one.size, BLOCK):
        chosen = np.eye(one.size, min(BLOCK, one.size - first), -first)
        out[first : first + BLOCK] = two.gather(weights[:, None] * one.multiply(chosen)).T
    return out
