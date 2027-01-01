"""NEON: working numbers of the uncommon levels, and where each pair of them sits in the pair tables.

:func:`level_table` builds the :class:`LevelTable` that the lists of keys (``row_keys``) and the
passes over the tables (``pair_tables``) go by. Pairs left out take no room in the tables.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.columns import PairColumns


class LevelTable(NamedTuple):
    """Working numbers of the uncommon levels, and where a pair of them sits in the tables.

    Columns are in working order, bundle by bundle. NEON: code ``k`` of column ``c`` has working
    number ``numbers[code_start[c] + k + 1]``, -1 for the commonest level. Level ``l`` of column ``c``
    has one table row, over the levels of the later columns it is paired with: ``(l, k)``, ``k`` a
    level of column ``d``, is block ``lead[l] + shift[c, d] + k``, and bundle ``b``'s rows are blocks
    ``tables[b]`` to ``tables[b + 1]``. ``pairs`` has the variance multipliers of the pairs kept, and
    ``largest`` is the most blocks a pair fills with its commonest levels. ``unseen[c]`` is the
    number standing for code -1, or -1 when the column needs none. ``share`` lists column ``c``'s
    shares from place ``first[c] + c``, its commonest level's last.
    """

    columns: NDArray[np.int64]
    bundles: NDArray[np.int64]
    first: NDArray[np.int64]
    unseen: NDArray[np.int64]
    share: NDArray[np.float64]
    column: NDArray[np.int64]  # NEON: of each level
    lead: NDArray[np.int64]
    shift: NDArray[np.int64]
    tables: NDArray[np.int64]
    pairs: NDArray[np.float64]
    largest: int
    numbers: NDArray[np.int32]
    code_start: NDArray[np.int64]


def level_table(columns: PairColumns, bundles: list[list[int]], unseen) -> LevelTable:
    """Number the uncommon levels of the bundles' columns; ``unseen`` flags columns that need code -1."""
    order = np.array([c for bundle in bundles for c in bundle], np.int64)
    bundle_starts = np.cumsum([0, *(len(bundle) for bundle in bundles)], dtype=np.int64)
    sizes = columns.levels[order] - 1 + unseen[order]
    first = np.concatenate(([0], np.cumsum(sizes)))
    column = np.repeat(np.arange(len(order)), sizes)
    pairs = np.triu((columns.scale + columns.scale.T)[np.ix_(order, order)], 1)
    kept = pairs > 0.0
    rows = np.concatenate(
        ([0], np.cumsum((kept @ sizes)[column]))
    )  # NEON: where each table row starts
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
