"""Compressed per-row key lists that reduce the number of pairs visited in a kernel product.

Only uncommon levels are listed because each column's commonest level follows from totals. A row
with ``q`` uncommon levels visits ``q (q - 1) / 2`` pairs. Correlated columns are grouped into a
*bundle*: any combination of two or more uncommon levels in a bundle shared by enough rows becomes
one joint *key*, and each remaining uncommon level is a *key* of its own. Each row then carries
fewer keys and far fewer partner pairs, while pair tables stay unchanged because a joint key's sum
is distributed back to its levels.

:func:`choose_bundles` groups columns from a row sample, and :func:`row_keys` builds :class:`RowKeys`
in the working level numbering of ``level_table``.

Method: greedy column co-coding (Elgohary, Boehm, Haas, Reiss and Reinwald, *Compressed linear
algebra for large-scale machine learning*, PVLDB 9(12), 2016), guided here by predicted product
time rather than storage size and keeping rare combinations unmerged. Bundle choice affects speed
and floating-point rounding only.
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

# Per-operation nanoseconds (16-vector block, one way, EPYC 9645): reading a partner entry,
# visiting a row key, and holding a workspace slot beside another level.
ENTRY_COST, VISIT_COST, PLACE_COST = 1.4, 5.0, 3.5
# Evenly spaced rows sampled to choose bundles; larger samples gave no faster products.
SAMPLE_ROWS = 16_384
# Maximum joint-code cardinality numbered by direct table lookup; above this, fall back to sorting.
LOOKUP_SIZE = 1 << 22


class RowKeys(NamedTuple):
    """Row lists and later-partner lists indexed by key, partitioned by bundle and thread block.

    ``keys`` delimits each bundle's keys. Key ``j`` spans levels
    ``levels[level_start[j] : level_start[j + 1]]`` on ascending rows
    ``rows[row_start[j] : row_start[j + 1]]``. For each such row entry ``e``, ``partners`` holds
    ``partner_count[e]`` later keys in order from ``partner_start[j]``. A partner is encoded as
    its working level number for a single-level key, or as ``n_levels + g`` for joint key ``g``
    (delimited by ``joints`` and ``joint_start`` in ``joint_levels``). Every partner of key ``j``
    is either a joint key of a later bundle or a working level from ``reach[j]`` onwards. Rows are
    split into thread blocks ``edges[b] : edges[b + 1]``, with key ``j``'s slice in block ``b``
    starting at ``visit[b, j]`` in ``rows``.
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
    """Build :class:`RowKeys` for ``codes`` (original column order, ``-1`` unseen) and ``table``.

    Each bundle emits all its uncommon levels as keys, followed by multi-level combinations that
    occur on enough positive-weight rows (``counted``) for their saved visits to outweigh the two
    workspace sweeps across all levels: one for the joint key's own sums and one to pass partner
    sums back to its constituent levels.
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
    """Return column bundles (original indices) ordered by total level count, dropping unused columns.

    Starts with one column per bundle and greedily merges the pair that saves the most predicted
    product time on evenly spaced positive-weight rows. Smallest bundles come first to minimise the
    largest per-bundle table held during a pass.
    """
    used = used_columns(columns)
    used = used[np.argsort(columns.levels[used], kind="stable")]
    rows = np.flatnonzero(columns.counted)
    step = max(len(rows) // SAMPLE_ROWS, 1)
    rows = rows[::step]
    # Bundle keys start at 1 (0 means commonest); synthetic row 0 keeps 0 in every count.
    sample = np.zeros((len(rows) + 1, len(used)), np.int64, order="F")
    bundles, keys = [[c] for c in used.tolist()], np.zeros(len(used), np.int64)
    for i, c in enumerate(used):
        sample[1:, i] = np.where(codes[rows, c] == columns.commonest[c], 0, codes[rows, c] + 2)
        found, sample[:, i] = _numbered(sample[:, i], columns.levels[c] + 2)
        keys[i] = len(found) - 1
    on = (sample > 0).astype(np.float32)
    both = on.T @ on
    joint, counted = np.maximum.outer(keys, keys), np.zeros(both.shape, bool)

    def savings():
        """Predicted nanoseconds saved by merging two bundles (upper bound until ``joint`` is counted)."""
        # Mean active keys per row among rows active in each bundle.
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
