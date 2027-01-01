"""Named designs made for the all-pairs solver: every column's own level effects, dense columns, a stack.

:class:`LevelEffects` is ``X`` for one indicator a level of coded columns, :class:`DenseColumns`
for an explicit matrix such as a spline basis, and :class:`StackedDesign` puts designs side by
side. Each is a ``named.NamedDesign`` over the same rows.

Method: a row lists its uncommon levels only (``level_lists``). A column's commonest level is what
its other levels leave of the row's own total, so it costs nothing a row. Sums over rows are
formed a piece of :data:`PIECE` rows at a time and added in order, so they do not depend on the
number of threads.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs import level_lists
from superglm.all_pairs.block_ops import BLOCK
from superglm.all_pairs.columns import PairColumns
from superglm.all_pairs.named import NamedDesign
from superglm.all_pairs.passes import Threads, aligned_blocks

#: Rows in one thread's piece of a sum. The rounding of a sum follows it, so it is not a setting.
PIECE = 1 << 13


def _by_pieces(threads: Threads, job: Callable[[slice], object], rows: int) -> list:
    """``job`` for each piece of the rows, in order."""
    pieces = [slice(start, min(start + PIECE, rows)) for start in range(0, rows, PIECE)]
    with threads.pool():
        return threads.each(job, pieces)


class LevelEffects:
    """NEON: a named design with one 0/1 column for each level of coded columns.

    NEON facts: ``columns`` the ``PairColumns`` the kernel uses; ``chosen`` the numbers of the
    columns to give effects, all when ``None``; coefficients run column after column in that order,
    level after level; a row at an unseen level (code -1) gets nothing from that column;
    ``threads`` changes no bit of any result.
    """

    def __init__(
        self, columns: PairColumns, chosen: Sequence[int] | None = None, *, threads: int = 1
    ):
        every = range(len(columns.levels))
        which = np.asarray(every if chosen is None else chosen, dtype=np.int64)
        levels = columns.levels[which]
        offsets = np.concatenate(([0], np.cumsum(levels)))
        self.size, self.rows, self.threads = int(offsets[-1]), len(columns.codes), Threads(threads)
        self._common = offsets[:-1] + columns.commonest[which]
        # A slot for each uncommon level, column by column, and one for a column's unseen level.
        self._first, slots, held = np.zeros(len(which) + 1, np.int64), [], []
        for c, column in enumerate(which):
            unseen = bool((columns.codes[:, column] < 0).any())
            others = np.delete(np.arange(levels[c]), columns.commonest[column])
            slot = np.full(levels[c] + 1, -1, np.int32)  # by code plus one
            slot[others + 1] = self._first[c] + np.arange(len(others))
            slot[0] = self._first[c] + len(others) if unseen else -1
            slots.append(slot)
            held.append(np.append(offsets[c] + others, [-1] * unseen))
            self._first[c + 1] = self._first[c] + len(held[-1])
        self._level = np.concatenate([np.zeros(0), *held]).astype(np.int64)  # -1 where unseen
        self._seen = self._level >= 0
        self._start, self._held = self._lists(columns.codes, which, slots)

    def _lists(self, codes, chosen, slots) -> tuple[NDArray, NDArray]:
        """Each row's slots, ascending, and where its list starts."""
        counts = np.zeros(self.rows + 1, np.int64)
        for c, column in enumerate(chosen):
            level_lists.count_held(codes[:, column], slots[c], counts)
        start = np.cumsum(counts)
        held = np.empty(start[-1], np.uint16 if self._first[-1] <= 1 << 16 else np.uint32)
        place = start[:-1].copy()
        for c, column in enumerate(chosen):
            level_lists.list_held(codes[:, column], slots[c], place, held)
        return start, held

    def multiply(self, coefficients: NDArray) -> NDArray:
        """NEON: ``X B``: each row's sum of the coefficients of its levels."""
        return _multiplied([self.adder(coefficients)], self.rows, coefficients, self.threads)

    def adder(self, coefficients: NDArray) -> Callable[[slice, NDArray], None]:
        """A function that adds ``X B`` to an array on a slice of the rows."""
        coefficients = np.asarray(coefficients, dtype=np.float64)
        blocks = []
        for first in range(0, coefficients.shape[1], BLOCK):
            part = coefficients[:, first : first + BLOCK]
            width = part.shape[1]
            table, base = aligned_blocks(len(self._level)), aligned_blocks(1)
            table[:, width:] = base[:, width:] = 0.0
            table[:, :width] = np.where(self._seen[:, None], part[self._level], 0.0)
            table[:, :width] -= np.repeat(part[self._common], np.diff(self._first), axis=0)
            base[0, :width] = part[self._common].sum(axis=0)
            blocks.append((table, base, first, width))

        def add(at, out):
            for table, base, first, width in blocks:
                level_lists.add_levels(
                    table, base, self._start, self._held, at.start, at.stop, out, first, width
                )

        return add

    def gather(self, rows: NDArray) -> NDArray:
        """NEON: ``X' R``: the sum of the row values at each level."""
        rows = np.ascontiguousarray(rows, dtype=np.float64)
        out = np.empty((self.size, rows.shape[1]))
        for first in range(0, rows.shape[1], BLOCK):
            width = min(BLOCK, rows.shape[1] - first)

            def add(at, first=first, width=width):
                table = aligned_blocks(len(self._level) + 1)  # the last block is the total
                level_lists.sum_levels(
                    rows, first, width, self._start, self._held, at.start, at.stop, table
                )
                return table

            table = _added(_by_pieces(self.threads, add, self.rows), len(self._level) + 1)
            out[:, first : first + width] = self._with_commonest(table[:-1], table[-1])[:, :width]
        return out

    def gram(self, weights: NDArray) -> NDArray:
        """NEON: ``X' W X``: the summed weight of the rows at each pair of levels."""
        slots = len(self._level)
        raw = np.zeros((slots, slots))
        spans = level_lists.even_spans(self._start, self._held, self._first, self.threads.count)
        weights = np.ascontiguousarray(weights, dtype=np.float64)

        def count(span):
            first, last = span
            level_lists.count_pairs(self._start, self._held, weights, self._first, first, last, raw)

        with self.threads.pool():
            self.threads.each(count, spans)
        sizes = np.diagonal(raw).copy()
        raw += np.triu(raw, 1).T
        half = self._with_commonest(raw, sizes)  # levels by slots: the row totals are the sizes
        own = np.zeros(self.size)
        own[self._level[self._seen]] = sizes[self._seen]
        total = np.array([weights.sum()])
        own[self._common] = self._left(sizes[:, None], total)[:, 0]
        return self._symmetric(self._with_commonest(half.T, own))

    def _symmetric(self, gram: NDArray) -> NDArray:
        """The Gram with the same rounding on both sides of its diagonal."""
        gram = np.tril(gram)
        return gram + np.tril(gram, -1).T

    def _left(self, table: NDArray, total: NDArray) -> NDArray:
        """What each column's slots leave of ``total``: the commonest level's share."""
        held = np.zeros((len(self._common), table.shape[1]))
        some = np.diff(self._first) > 0
        if some.any():
            held[some] = np.add.reduceat(table, self._first[:-1][some], axis=0)
        return total - held

    def _with_commonest(self, table: NDArray, total: NDArray) -> NDArray:
        """Sums by slot turned into sums by level, given each vector's sum over all rows."""
        out = np.empty((self.size, table.shape[1]))
        out[self._level[self._seen]] = table[self._seen]
        out[self._common] = self._left(table, total)
        return out


class DenseColumns:
    """NEON: a named design held as an explicit matrix, one row for each row of the table."""

    def __init__(self, matrix: NDArray, *, threads: int = 1):
        self._matrix, self.threads = np.asarray(matrix, dtype=np.float64), Threads(threads)
        self.rows, self.size = self._matrix.shape

    def gram(self, weights: NDArray) -> NDArray:
        """NEON: ``X' W X``."""
        gram = self._sum(lambda at: self._matrix[at].T @ (weights[at, None] * self._matrix[at]))
        return (gram + gram.T) / 2.0

    def multiply(self, coefficients: NDArray) -> NDArray:
        """NEON: ``X B``."""
        return _multiplied([self.adder(coefficients)], self.rows, coefficients, self.threads)

    def adder(self, coefficients: NDArray) -> Callable[[slice, NDArray], None]:
        """A function that adds ``X B`` to an array on a slice of the rows."""

        def add(at, out):
            out[at] += self._matrix[at] @ coefficients

        return add

    def gather(self, rows: NDArray) -> NDArray:
        """NEON: ``X' R``."""
        rows = np.ascontiguousarray(rows)
        return self._sum(lambda at: self._matrix[at].T @ rows[at])

    def _sum(self, part: Callable[[slice], NDArray]) -> NDArray:
        return _added(_by_pieces(self.threads, part, self.rows), self.size)


class StackedDesign:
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
        self.size = ends[-1]
        self._at = [slice(*ends[i : i + 2]) for i in range(len(parts))]

    def gram(self, weights: NDArray) -> NDArray:
        """NEON: ``X' W X``."""
        out = np.empty((self.size, self.size))
        for i, one in enumerate(self._at):
            out[one, one] = self._parts[i].gram(weights)
            for j in range(i):
                block = _cross(self._parts[i], self._parts[j], weights)
                out[one, self._at[j]], out[self._at[j], one] = block, block.T
        return out

    def multiply(self, coefficients: NDArray) -> NDArray:
        """NEON: ``X B``."""
        adders = [part.adder(coefficients[at]) for part, at in zip(self._parts, self._at)]
        return _multiplied(adders, self.rows, coefficients, self.threads)

    def gather(self, rows: NDArray) -> NDArray:
        """NEON: ``X' R``."""
        return np.vstack([part.gather(rows) for part in self._parts])


def _multiplied(adders: list, rows: int, coefficients: NDArray, threads: Threads) -> NDArray:
    """``X B`` in one pass over the rows, to which every part of ``X`` adds its own."""
    out = np.empty((rows, coefficients.shape[1]))

    def fill(at):
        out[at] = 0.0
        for add in adders:
            add(at, out)

    _by_pieces(threads, fill, rows)
    return out


def _cross(one: NamedDesign, two: NamedDesign, weights: NDArray) -> NDArray:
    """``X_1' W X_2``: the narrower design's columns formed 16 at a time and gathered by the other."""
    if one.size > two.size:
        return _cross(two, one, weights).T
    out = np.empty((one.size, two.size))
    for first in range(0, one.size, BLOCK):
        chosen = np.eye(one.size, min(BLOCK, one.size - first), -first)
        out[first : first + BLOCK] = two.gather(weights[:, None] * one.multiply(chosen)).T
    return out


def _added(parts: list[NDArray], size: int) -> NDArray:
    """The sum of the pieces' sums, in order."""
    total = parts[0] if parts else np.zeros((size, BLOCK))
    for part in parts[1:]:
        total += part
    return total
