"""Working numbers of uncommon levels and their block offsets in the pair tables.

:func:`level_table` builds the :class:`LevelTable` shared by ``row_keys`` and ``pair_tables``.
Pairs omitted by ``PairColumns.scale`` occupy no table blocks.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.columns import PairColumns


class LevelTable(NamedTuple):
    """Working numbers of uncommon levels and block offsets for every kept pair table.

    Columns are ordered bundle by bundle in ``columns``. Raw code ``k`` of working column ``c``
    maps to working level ``numbers[code_start[c] + k + 1]``, or ``-1`` for the commonest level
    (and for ``-1`` when absent). Working level ``l`` belongs to column ``column[l]`` and owns a
    table row starting at block ``lead[l]``. Paired with level ``k`` of a later column ``d``, its
    block index is ``lead[l] + shift[c, d] + k``. Bundle ``b`` occupies blocks
    ``tables[b] : tables[b + 1]``. ``pairs`` holds each kept pair's strength (variance multiplier)
    in working column order, and ``largest`` is the maximum block count of any expanded pair table
    including its commonest levels. ``unseen[c]`` is the working level for code ``-1``, or ``-1``
    when none is needed. ``share`` stores column ``c``'s level shares from ``first[c] + c`` with
    the commonest level last.
    """

    columns: NDArray[np.int64]
    bundles: NDArray[np.int64]
    first: NDArray[np.int64]
    unseen: NDArray[np.int64]
    share: NDArray[np.float64]
    column: NDArray[np.int64]
    lead: NDArray[np.int64]
    shift: NDArray[np.int64]
    tables: NDArray[np.int64]
    pairs: NDArray[np.float64]
    largest: int
    numbers: NDArray[np.int32]
    code_start: NDArray[np.int64]


def level_table(columns: PairColumns, bundles: list[list[int]], unseen) -> LevelTable:
    """Assign working level numbers and pair-table offsets; ``unseen`` flags original columns needing code ``-1``."""
    order = np.array([c for bundle in bundles for c in bundle], np.int64)
    bundle_starts = np.cumsum([0, *(len(bundle) for bundle in bundles)], dtype=np.int64)
    sizes = columns.levels[order] - 1 + unseen[order]
    first = np.concatenate(([0], np.cumsum(sizes)))
    column = np.repeat(np.arange(len(order)), sizes)
    pairs = np.triu((columns.scale + columns.scale.T)[np.ix_(order, order)], 1)
    kept = pairs > 0.0
    rows = np.concatenate(([0], np.cumsum((kept @ sizes)[column])))
    shift = np.cumsum(kept * sizes, axis=1) - kept * sizes - first[:-1]
    code_start = np.concatenate(([0], np.cumsum(columns.levels[order] + 1)))
    share, numbers = np.zeros(first[-1] + len(order)), np.full(code_start[-1], -1, np.int32)
    for c, original in enumerate(order):
        own = columns.shares[columns.offsets[original] : columns.offsets[original + 1]]
        commonest = columns.commonest[original]
        others = np.delete(np.arange(len(own)), commonest)
        numbers[code_start[c] + 1 + others] = first[c] + np.arange(len(others))
        if unseen[original]:
            numbers[code_start[c]] = first[c + 1] - 1
        share[first[c] + c :][: len(others)] = own[others]
        share[first[c + 1] + c] = own[commonest]
    return LevelTable(
        columns=order,
        bundles=bundle_starts,
        first=first,
        unseen=np.where(unseen[order], first[1:] - 1, -1),
        share=share,
        column=column,
        lead=rows[:-1],
        shift=shift,
        tables=rows[first[bundle_starts]],
        pairs=pairs,
        largest=int((kept * np.outer(sizes + 1, sizes + 1)).max(initial=0)),
        numbers=numbers,
        code_start=code_start,
    )
