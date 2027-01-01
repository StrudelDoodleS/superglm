"""Short lists of keys for rows, so that a product visits few pairs of them.

Only uncommon levels are listed: a column's commonest level follows from totals. A row with
``q`` uncommon levels has ``q (q - 1) / 2`` pairs of them, which is what a product costs. Columns
whose uncommon levels tend to fall on the same rows are read together as a *bundle*: a
combination of two or more of a bundle's levels that enough rows share becomes one *key*, and
every other uncommon level is a key of its own. A row then has fewer keys, hence far fewer
pairs, and the pair tables are unchanged because a key's entry is added to each level it holds.

:func:`choose_bundles` picks the bundles from a sample of rows, and :func:`row_keys` lists every
row's keys by the numbers that ``level_table`` gives the levels.

Method: column co-coding (Elgohary, Boehm, Haas, Reiss and Reinwald, *Compressed linear algebra
for large-scale machine learning*, PVLDB 9(12), 2016), which joins correlated columns greedily on
a sample of rows. Here the bundles are chosen by a product's predicted time, not by size, and
combinations few rows have stay apart. The choice affects time and rounding only.
"""

from __future__ import annotations

from itertools import pairwise
from typing import NamedTuple

import numpy as np
import numpy.random
from numba import njit
from numpy.typing import NDArray

from superglm.all_pairs.columns import PairColumns, used_columns
from superglm.all_pairs.level_table import LevelTable

# About the nanoseconds, on one core of an EPYC 9645, that a block of 16 costs one way: to read an
# entry of a partner list, to read a row's key, and to keep a place for a key beside another's.
# Of the five settings tried on two wide tables, from half to twice these, none was faster.
ENTRY_COST, VISIT_COST, PLACE_COST = 1.4, 5.0, 3.5
# Rows the bundles are chosen from: a product was no faster with four times as many.
SAMPLE_ROWS = 16_384
# Largest table of joint codes looked up directly; past it they are numbered by sorting.
LOOKUP_SIZE = 1 << 22


class RowKeys(NamedTuple):
    """Every row's keys, listed by key: its levels, its rows, and the later keys each row pairs it with.

    ``keys`` splits the keys by bundle; key ``j`` holds ``levels[level_start[j] : level_start[j + 1]]``.
    Its rows are ``rows[row_start[j] : row_start[j + 1]]``, ascending, and ``partners``, from
    ``partner_start[j]``, lists the later keys of each in turn (``partner_count``). A partner is
    named by its level when it holds one, else by the number of levels plus its joint number:
    ``joints`` splits those by bundle, and joint ``g`` holds ``joint_levels[joint_start[g] : ...]``.
    Partners of key ``j`` are joints of later bundles and levels from ``reach[j]`` on. The rows come
    in one block a thread, from ``edges[b]`` to ``edges[b + 1]``, and those of key ``j`` in block
    ``b`` start at place ``visit[b, j]`` of ``rows``.
    """

    keys: NDArray[np.int64]
    level_start: NDArray[np.int64]
    levels: NDArray[np.int32]
    joints: NDArray[np.int64]
    joint_start: NDArray[np.int64]
    joint_levels: NDArray[np.int32]
    reach: NDArray[np.int64]
    row_start: NDArray[np.int64]
    rows: NDArray[np.int32]
    partner_start: NDArray[np.int64]
    partner_count: NDArray[np.int32]
    partners: NDArray
    edges: NDArray[np.int64]
    visit: NDArray[np.int64]

    def pieces(self, bundles: range, rows: int) -> list[tuple[int, int, int]]:
        """The bundles cut into ``(bundle, first key, last key)`` of about ``rows`` rows."""
        pieces = []
        for bundle in bundles:
            start, stop = self.keys[bundle : bundle + 2]
            marks = np.arange(self.row_start[start] + rows, self.row_start[stop], rows)
            cuts = np.unique([start, *np.searchsorted(self.row_start, marks), stop]).tolist()
            pieces += [(bundle, *cut) for cut in pairwise(cuts)]
        return pieces


def row_keys(codes, table: LevelTable, counted, threads: int) -> RowKeys:
    """List the keys of every row of ``codes`` (original columns, -1 unseen) for the table's bundles.

    NEON: a bundle's keys are all its levels, then the combinations of them that enough of the rows
    ``counted`` have to save more time than places beside every level cost: one for the
    combination's own sums, and one to pass them to its levels.
    """
    joint = np.empty((len(codes), len(table.bundles) - 1), np.int64, order="F")
    found = [_combinations(codes, table, b, joint[:, b]) for b in range(joint.shape[1])]
    size = [(held >= 0).sum(axis=1) for held in found]
    counts = [np.bincount(joint[counted, b], minlength=len(f)) for b, f in enumerate(found)]
    others = sum(map(np.dot, counts, size)) / max(np.count_nonzero(counted), 1)
    fewest = 2.0 * PLACE_COST * table.first[-1] / (VISIT_COST + ENTRY_COST * others)

    keys, joints, of_code, key_of, names, sizes, levels, reach = [0], [0], [], [], [], [], [], []
    for b, held in enumerate(found):
        low, high = table.first[table.bundles[b : b + 2]]
        together = (size[b] > 1) & (counts[b] >= fewest)
        more = np.arange(np.count_nonzero(together))
        own = np.where(held >= 0, held + joints[b], -1)
        own[together] = -1
        own[together, 0] = high + joints[b] + more
        joint[:, b] += sum(map(len, of_code))
        of_code.append((own >= 0).sum(axis=1))
        key_of.append(own[own >= 0])
        names += [np.arange(low, high), table.first[-1] + joints[b] + more]
        sizes += [np.ones(high - low, np.int64), size[b][together]]
        levels += [np.arange(low, high), held[together][held[together] >= 0]]
        reach += [table.first[table.column[low:high] + 1], np.full(len(more), high)]
        joints.append(joints[b] + len(more))
        keys.append(high + joints[-1])
    code_start, owner, name = _starts(of_code), _joined(key_of), _joined(names)
    edges = np.linspace(0, len(codes), threads + 1).astype(np.int64)
    lists = _list_rows(joint, code_start, owner, edges, keys[-1])
    row_start, rows, partner_start, partner_count, visit = lists
    kind = np.uint16 if table.first[-1] + joints[-1] <= 1 << 16 else np.int32
    partners = np.empty(partner_start[-1], kind)
    _list_partners(joint, code_start, owner, name, partner_start, partners)
    return RowKeys(
        keys=np.array(keys),
        level_start=_starts(sizes),
        levels=_joined(levels),
        joints=np.array(joints),
        joint_start=_starts(sizes[1::2]),
        joint_levels=_joined(levels[1::2]),
        reach=_joined(reach, np.int64),
        row_start=row_start,
        rows=rows,
        partner_start=partner_start,
        partner_count=partner_count,
        partners=partners,
        edges=edges,
        visit=visit,
    )


def _joined(parts: list, kind=np.int32) -> NDArray:
    return np.concatenate([np.zeros(0, kind), *parts]).astype(kind)


def _starts(sizes: list) -> NDArray[np.int64]:
    """0 and the running totals of a list of arrays of sizes."""
    return np.cumsum(np.concatenate([[0], *sizes]), dtype=np.int64)


def _combinations(codes, table: LevelTable, b: int, joint) -> NDArray:
    """Number the combinations of bundle ``b``'s uncommon levels into ``joint``, one a row of ``codes``.

    Returns each combination's levels, a row of working numbers with -1 where a column is at its
    commonest level.
    """
    joint[:], held = 0, np.zeros((1, 0), np.int64)
    for c in range(table.bundles[b], table.bundles[b + 1]):
        below, size = table.first[c] - 1, table.first[c + 1] - table.first[c] + 1
        level = table.numbers[table.code_start[c] + codes[:, table.columns[c]] + 1]
        code = joint * size + np.maximum(level - below, 0)
        found, joint[:] = _numbered(code, len(held) * size)
        last = found % size
        held = np.column_stack([held[found // size], np.where(last > 0, below + last, -1)])
    return held


def _numbered(code, size: int) -> tuple[NDArray, NDArray]:
    """``np.unique(code, return_inverse=True)`` for codes below ``size``, without sorting when few."""
    if size > LOOKUP_SIZE:
        return np.unique(code, return_inverse=True)
    found = np.flatnonzero(np.bincount(code, minlength=size))
    number = np.empty(size, np.int64)
    number[found] = np.arange(len(found))
    return found, number[code]


@njit(cache=True, nogil=True)
def _list_rows(joint, code_start, key_of, edges, keys):
    """Each key's rows, ascending, how many later keys each has, and where the blocks of rows start."""
    n, bundles = joint.shape
    row_start = np.zeros(keys + 1, np.int64)
    left = np.zeros(n, np.int32)
    for b in range(bundles):
        for i in range(n):
            code = joint[i, b]
            left[i] += code_start[code + 1] - code_start[code]
            for p in range(code_start[code], code_start[code + 1]):
                row_start[key_of[p] + 1] += 1
    row_start = np.cumsum(row_start)
    place = row_start[:-1].copy()
    partner_start = np.zeros(keys + 1, np.int64)
    rows = np.empty(row_start[-1], np.int32)
    partner_count = np.empty(row_start[-1], np.int32)
    visit = np.empty((len(edges), keys), np.int64)
    for block in range(len(edges) - 1):
        visit[block] = place
        for b in range(bundles):
            for i in range(edges[block], edges[block + 1]):
                code = joint[i, b]
                for p in range(code_start[code], code_start[code + 1]):
                    j = key_of[p]
                    left[i] -= 1
                    rows[place[j]] = i
                    partner_count[place[j]] = left[i]
                    partner_start[j + 1] += left[i]
                    place[j] += 1
    visit[-1] = place
    return row_start, rows, np.cumsum(partner_start), partner_count, visit


@njit(cache=True, nogil=True)
def _list_partners(joint, code_start, key_of, names, partner_start, partners):
    """Write the names of each key's partners, row after row in the order of :func:`_list_rows`."""
    n, bundles = joint.shape
    place = partner_start[:-1].copy()
    listed = np.empty(len(names), np.int32)
    for i in range(n):
        count = 0
        for b in range(bundles):
            code = joint[i, b]
            for p in range(code_start[code], code_start[code + 1]):
                listed[count] = key_of[p]
                count += 1
        for first in range(count):
            j = listed[first]
            for second in range(first + 1, count):
                partners[place[j]] = names[listed[second]]
                place[j] += 1


def choose_bundles(codes, columns: PairColumns) -> list[list[int]]:
    """Columns to read together, by their original numbers; columns with no pair left are dropped.

    Starts with every column alone and keeps joining the two bundles that save most, by the
    predicted time of a product on evenly spaced rows. Bundles come out with the fewest levels
    first, which keeps the largest table a product holds small.
    """
    used = used_columns(columns)
    used = used[np.argsort(columns.levels[used], kind="stable")]
    rows = np.flatnonzero(columns.counted)
    step = max(len(rows) // SAMPLE_ROWS, 1)
    rows = rows[::step]
    # Each bundle's key, numbered from 1, or 0. The first row is made up, to keep 0 in every count.
    sample = np.zeros((len(rows) + 1, len(used)), np.int64, order="F")
    bundles, keys = [[c] for c in used.tolist()], np.zeros(len(used), np.int64)
    for i, c in enumerate(used):
        sample[1:, i] = np.where(codes[rows, c] == columns.commonest[c], 0, codes[rows, c] + 2)
        found, sample[:, i] = _numbered(sample[:, i], columns.levels[c] + 2)
        keys[i] = len(found) - 1
    on = (sample > 0).astype(np.float32)
    both = on.T @ on  # rows with a key in each of two bundles
    joint, counted = np.maximum.outer(keys, keys), np.zeros(both.shape, bool)

    def savings():
        """Nanoseconds saved by joining two bundles: the most it could be until ``joint`` is counted."""
        # A row that has a bundle's key has this many keys, on average over such rows.
        read = both.sum(axis=1) / np.maximum(np.diagonal(both), 1.0)
        visits = step * both * (VISIT_COST + ENTRY_COST * (read[:, None] - 1.0))
        places = (keys.sum() - np.add.outer(keys, keys) + joint) ** 2.0 - keys.sum() ** 2.0
        return np.triu(np.where(both > 0, 2.0 * visits - PLACE_COST * places, 0.0), 1)

    saved = savings()
    while saved.max(initial=0.0) > 0.0:
        a, b = np.unravel_index(saved.argmax(), saved.shape)
        size = (keys[a] + 1) * (keys[b] + 1)
        found, code = _numbered(sample[:, a] * (keys[b] + 1) + sample[:, b], size)
        count = len(found) - 1
        if not counted[a, b]:
            apart = keys.sum() - keys[a] - keys[b]
            saved[a, b] -= PLACE_COST * ((apart + count) ** 2.0 - (apart + joint[a, b]) ** 2.0)
            joint[a, b], counted[a, b] = count, True
            continue
        bundles[a], bundles[b] = bundles[a] + bundles[b], []
        sample[:, a], sample[:, b] = code, 0
        keys[a], keys[b] = count, 0
        for c in (a, b):
            on[:, c] = sample[:, c] > 0
            both[c] = both[:, c] = on[:, c] @ on
            joint[c] = joint[:, c] = np.maximum(keys, keys[c])
            counted[c] = counted[:, c] = False
        saved = savings()
    return sorted(filter(None, bundles), key=lambda bundle: int(columns.levels[bundle].sum()))
