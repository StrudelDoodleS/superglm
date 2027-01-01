"""Compiled passes over each row's list of uncommon levels, for ``designs.LevelEffects``.

A level is named by its *slot*. Row ``i`` holds ``held[start[i] : start[i + 1]]``, ascending, so
the slots of one column (``first[c]`` to ``first[c + 1]``) lie together. Values come and go 16
vectors at a time (``block_ops``).
"""

from __future__ import annotations

import numpy as np
import numpy.random
from numba import njit
from numpy.typing import NDArray

from superglm.all_pairs.block_ops import BLOCK, add, clear, copy, gather, scatter


@njit(cache=True, nogil=True)
def count_held(codes, slot, counts):
    """Add one to ``counts[i + 1]`` where row ``i``'s code (-1 is unseen) has a slot."""
    for i in range(len(codes)):
        counts[i + 1] += slot[codes[i] + 1] >= 0


@njit(cache=True, nogil=True)
def list_held(codes, slot, place, held):
    """Write one column's slots at each row's ``place``, and move the place on."""
    for i in range(len(codes)):
        s = slot[codes[i] + 1]
        if s >= 0:
            held[place[i]] = s
            place[i] += 1


@njit(cache=True, nogil=True)
def add_levels(table, base, start, held, first_row, last_row, out, first, width):
    """Add to ``out[:, first : first + width]`` each row's ``base[0]`` and ``table[s]`` for its slots."""
    block = np.empty((1, BLOCK))
    for i in range(first_row, last_row):
        clear(block, 0, 1)
        gather(table, held, start[i], start[i + 1] - start[i], base, 0, block, 0)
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
        scatter(table, held, start[i], start[i + 1] - start[i], block, 0)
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


@njit(cache=True, nogil=True)
def _additions(start, held, column, work):
    """``work[c]``: the additions :func:`count_pairs` makes for column ``c``."""
    for i in range(len(start) - 1):
        for at in range(start[i], start[i + 1]):
            work[column[held[at]]] += start[i + 1] - at


def even_spans(start, held, first, count: int) -> list[tuple[int, int]]:
    """The columns cut into ``count`` runs that :func:`count_pairs` takes about as long over."""
    columns = len(first) - 1
    if count == 1 or columns < 2:
        return [(0, columns)]
    work: NDArray = np.full(columns, len(start), np.int64)  # a look at every row, whatever it holds
    _additions(start, held, np.repeat(np.arange(columns), np.diff(first)), work)
    done = np.cumsum(work)
    cuts = np.searchsorted(done, done[-1] * np.arange(1, count) / count) + 1
    ends = np.unique([0, *np.minimum(cuts, columns), columns]).tolist()
    return list(zip(ends[:-1], ends[1:], strict=True))
