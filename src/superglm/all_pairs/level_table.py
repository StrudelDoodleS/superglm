"""NEON: working numbers of the uncommon levels, and where each pair of them sits in the pair tables.

:func:`level_table` builds the :class:`LevelTable` that the lists of keys (``row_keys``) and the
passes over the tables (``pair_tables``) go by. Pairs left out take no room in the tables.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.columns import PairColumns


@dataclass(frozen=True)
class LevelTable:
    """Working numbers of the uncommon levels, and where a pair of them sits in the tables.

    Columns are in working order, bundle by bundle. ``numbers[c]`` maps a code plus one to its
    working number, -1 for the commonest level. NEON: level ``l`` of column ``c`` has one table row, over
    the levels of the later columns it is paired with: ``(l, k)``, ``k`` a level of column ``d``, is
    block ``lead[l] + shift[c, d] + k``, and column ``c``'s rows are blocks ``cells[c]`` to
    ``cells[c + 1]``; bundle ``b``'s start at ``tables[b]``. ``runs`` lists ``(first level, last
    level, shift)`` for each unbroken run of those columns, column ``c``'s from ``run_start[c]`` on:
    one run unless pairs are left out. ``largest[b]`` is the most blocks a pair of bundle ``b``
    fills with its commonest levels. ``unseen[c]`` is the number standing for code -1, or -1 when
    the column needs none. ``share`` lists column ``c``'s shares from place ``first[c] + c``, its
    commonest level's last.
    """

    columns: NDArray[np.int64]
    bundles: NDArray[np.int64]
    first: NDArray[np.int64]
    unseen: NDArray[np.int64]
    share: NDArray[np.float64]
    column: NDArray[np.int64]  # NEON: of each level
    lead: NDArray[np.int64]
    shift: NDArray[np.int64]
    run_start: NDArray[np.int64]
    runs: NDArray[np.int64]
    cells: NDArray[np.int64]
    tables: NDArray[np.int64]
    largest: NDArray[np.int64]
    numbers: list[NDArray[np.int32]]


def level_table(columns: PairColumns, bundles: list[list[int]], unseen) -> LevelTable:
    """Number the uncommon levels of the bundles' columns; ``unseen`` flags columns that need code -1."""
    order = np.array([c for bundle in bundles for c in bundle], np.int64)
    bundle_starts = np.cumsum([0, *(len(bundle) for bundle in bundles)], dtype=np.int64)
    sizes = columns.levels[order] - 1 + unseen[order]
    first = np.concatenate(([0], np.cumsum(sizes)))
    column = np.repeat(np.arange(len(order)), sizes)
    kept = np.triu((columns.scale + columns.scale.T)[np.ix_(order, order)] > 0.0, 1)
    widths = kept @ sizes  # NEON: of each column's table rows
    shift = np.cumsum(kept * sizes, axis=1) - kept * sizes - first[:-1]
    cells = np.concatenate(([0], np.cumsum(sizes * widths)))
    within = np.arange(first[-1]) - first[column]
    largest = (kept * np.outer(sizes + 1, sizes + 1)).max(axis=1, initial=0)
    # NEON: a run opens at a column kept after one that is not, and closes before the next that is not.
    step = np.diff(np.pad(kept.astype(np.int64), ((0, 0), (1, 1))), axis=1)
    (owner, opens), closes = np.nonzero(step > 0), np.nonzero(step < 0)[1]
    share, numbers = np.zeros(first[-1] + len(order)), []
    for c, original in enumerate(order):
        levels, commonest = columns.levels[original], columns.commonest[original]
        number = np.full(levels + 1, -1, np.int32)
        others = np.delete(np.arange(levels), commonest)
        number[others + 1] = first[c] + np.arange(levels - 1)
        share[number[others + 1] + c] = columns.shares[columns.offsets[original] + others]
        share[first[c + 1] + c] = columns.shares[columns.offsets[original] + commonest]
        if unseen[original]:
            number[0] = first[c + 1] - 1
        numbers.append(number)
    return LevelTable(
        columns=order,
        bundles=bundle_starts,
        first=first,
        unseen=np.where(unseen[order], first[1:] - 1, -1),
        share=share,
        column=column,
        lead=cells[column] + within * widths[column],
        shift=shift,
        run_start=np.searchsorted(owner, np.arange(len(order) + 1)),
        runs=np.column_stack([first[opens], first[closes], shift[owner, opens]]),
        cells=cells,
        tables=cells[bundle_starts],
        largest=np.maximum.reduceat(largest, bundle_starts[:-1]) if bundles else largest,
        numbers=numbers,
    )
