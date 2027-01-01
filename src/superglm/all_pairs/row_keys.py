"""Short lists of keys for rows, so that a product visits few pairs of them.

Only uncommon levels are listed: a column's commonest level follows from totals. A row with
``q`` uncommon levels has ``q (q - 1) / 2`` pairs of them, which is what a product costs. Columns
whose uncommon levels tend to fall on the same rows are read together as a *bundle*: a
combination of two or more of a bundle's levels that enough rows share becomes one *key*, and
every other uncommon level is a key of its own. A row then has fewer keys, hence far fewer
pairs, and the pair tables are unchanged because a key's entry is added to each level it holds.

:class:`LevelTable` numbers the uncommon levels and the tables' rows, :func:`choose_bundles`
picks the bundles from a sample of rows, and :func:`row_keys` lists every row's keys.

Method: column co-coding (Elgohary, Boehm, Haas, Reiss and Reinwald, *Compressed linear algebra
for large-scale machine learning*, PVLDB 9(12), 2016), which joins correlated columns greedily on
a sample of rows. Here the bundles are chosen by a product's predicted time, not by size, and
combinations few rows have stay apart. The choice affects time and rounding only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import numpy.random
from numba import njit
from numpy.typing import NDArray

from superglm.all_pairs.columns import PairColumns

# About the nanoseconds, on one core of an EPYC 9645, that a block of 16 costs one way: to read an
# entry of a partner list, to read a row's key, and to keep a place for a key beside another's.
# Of the five settings tried on two wide tables, from half to twice these, none was faster.
ENTRY_COST, VISIT_COST, PLACE_COST = 1.4, 5.0, 3.5
# Rows the bundles are chosen from: a product was no faster with four times as many.
SAMPLE_ROWS = 16_384
# Largest table of joint codes looked up directly; past it they are numbered by sorting.
LOOKUP_SIZE = 1 << 22


@dataclass(frozen=True)
class LevelTable:
    """Working numbers of the uncommon levels, and where a pair of them sits in the tables.

    Columns are in working order, bundle by bundle. ``numbers[c]`` maps a code plus one to its
    working number, -1 for the commonest level. Level ``l`` of a column has one table row, over the
    levels of all later columns: ``(l, k)`` is block ``lead[l] + k``, and column ``c``'s rows are
    blocks ``cells[c]`` to ``cells[c + 1]``; bundle ``b``'s start at ``tables[b]``. ``unseen[c]`` is
    the number standing for code -1, or -1 when the column needs none. ``share`` lists column ``c``'s
    shares from place ``first[c] + c``, its commonest level's last.
    """

    columns: NDArray[np.int64]
    bundles: NDArray[np.int64]
    first: NDArray[np.int64]
    unseen: NDArray[np.int64]
    share: NDArray[np.float64]
    lead: NDArray[np.int64]
    cells: NDArray[np.int64]
    tables: NDArray[np.int64]
    numbers: list[NDArray[np.int32]]


def level_table(columns: PairColumns, bundles: list[list[int]], unseen) -> LevelTable:
    """Number the uncommon levels of the bundles' columns; ``unseen`` flags columns that need code -1."""
    order = np.array([c for bundle in bundles for c in bundle], np.int64)
    bundle_starts = _starts([len(bundle) for bundle in bundles])
    sizes = columns.levels[order] - 1 + unseen[order]
    first = np.concatenate(([0], np.cumsum(sizes)))
    widths = first[-1] - first[1:]
    cells = np.concatenate(([0], np.cumsum(sizes * widths)))
    column_of = np.repeat(np.arange(len(order)), sizes)
    within = np.arange(first[-1]) - first[column_of]
    lead = cells[column_of] + within * widths[column_of] - first[column_of + 1]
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
        lead=lead,
        cells=cells,
        tables=cells[bundle_starts],
        numbers=numbers,
    )


@dataclass(frozen=True)
class RowKeys:
    """Every row's keys, listed by key: its levels, its rows, and the later keys each row pairs it with.

    ``keys`` splits the keys by bundle; key ``j`` holds ``levels[level_start[j] : level_start[j + 1]]``.
    Its rows are ``rows[row_start[j] : row_start[j + 1]]``, ascending, and ``partners``, from
    ``partner_start[j]``, lists the later keys of each in turn (``partner_count``). A partner is
    named by its level when it holds one, else by the number of levels plus its joint number:
    ``joints`` splits those by bundle, and joint ``g`` holds ``joint_levels[joint_start[g] : ...]``.
    Partners of key ``j`` are joints of later bundles and levels from ``reach[j]`` on.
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

    def nbytes(self) -> int:
        return sum(array.nbytes for array in vars(self).values())

    def work(self, bundle: int) -> int:
        """Rows and partners a pass over the bundle's keys reads."""
        ends = self.keys[[bundle, bundle + 1]]
        return int(np.diff(self.row_start[ends])[0] + np.diff(self.partner_start[ends])[0])

    def pieces(self, first: int, last: int, rows: int) -> list[tuple[int, int, int]]:
        """Bundles ``first`` to ``last`` cut into ``(bundle, first key, last key)`` of about ``rows`` rows."""
        pieces = []
        for bundle in range(first, last):
            start, stop = self.keys[[bundle, bundle + 1]]
            marks = np.arange(self.row_start[start] + rows, self.row_start[stop], rows)
            cuts = np.unique([start, *np.searchsorted(self.row_start, marks), stop]).tolist()
            pieces += [(bundle, *cut) for cut in zip(cuts[:-1], cuts[1:], strict=True)]
        return pieces


def row_keys(codes, table: LevelTable) -> RowKeys:
    """List the keys of every row of ``codes`` (original columns, -1 unseen) for the table's bundles."""
    joint = np.empty((len(codes), len(table.bundles) - 1), np.int32, order="F")
    held = [_joint_codes(codes, table, b, joint[:, b]) for b in range(joint.shape[1])]
    fewest = _fewest_rows(held, len(codes))
    parts = [_bundle_keys(*held[b], fewest, table, b) for b in range(len(held))]
    keys = _starts([len(part.reach) for part in parts])
    joints = _starts([len(part.joint_sizes) for part in parts])
    code_before = _starts([len(part.of_code) for part in parts])
    code_start = _starts([(part.of_code >= 0).sum(1) for part in parts])
    key_of = _joined([part.of_code[part.of_code >= 0] + keys[b] for b, part in enumerate(parts)])
    names, top = np.empty(keys[-1], np.int64), table.first[-1]
    for b, part in enumerate(parts):
        middle = keys[b] + len(part.single)
        names[keys[b] : middle] = part.single
        names[middle : keys[b + 1]] = top + np.arange(joints[b], joints[b + 1])
    row_start, rows, partner_start, partner_count = _list_rows(
        joint, code_before, code_start, key_of, keys[-1]
    )
    partners = np.empty(partner_start[-1], np.uint16 if top + joints[-1] <= 1 << 16 else np.int32)
    widest = len(table.columns)
    _list_partners(joint, code_before, code_start, key_of, names, partner_start, widest, partners)
    sizes = [x for part in parts for x in (np.ones(len(part.single), np.int64), part.joint_sizes)]
    levels = [x for part in parts for x in (part.single, part.joint_levels)]
    return RowKeys(
        keys=keys,
        level_start=_starts(sizes),
        levels=_joined(levels),
        joints=joints,
        joint_start=_starts(sizes[1::2]),
        joint_levels=_joined(levels[1::2]),
        reach=_joined([part.reach for part in parts], np.int64),
        row_start=row_start,
        rows=rows,
        partner_start=partner_start,
        partner_count=partner_count,
        partners=partners,
    )


def _starts(sizes: list) -> NDArray[np.int64]:
    """0 and the running totals of ``sizes``, a list of numbers or of arrays of them."""
    return np.cumsum(
        np.concatenate([[0], *(np.atleast_1d(size) for size in sizes)]), dtype=np.int64
    )


def _joined(parts: list, kind=np.int32) -> NDArray:
    return np.concatenate([np.zeros(0, np.int64), *parts]).astype(kind)


def renumbered(keys: RowKeys, old: LevelTable, new: LevelTable) -> RowKeys:
    """The same rows' keys by the numbers of ``new``, which gives more columns a place for code -1."""
    column = np.repeat(np.arange(len(old.columns)), np.diff(old.first))
    names = np.arange(old.first[-1]) + (new.first - old.first)[column]
    names = np.concatenate((names, new.first[-1] + np.arange(keys.joints[-1])))
    kind = np.uint16 if len(names) and names[-1] < 1 << 16 else np.int32
    return replace(
        keys,
        levels=names[keys.levels].astype(np.int32),
        joint_levels=names[keys.joint_levels].astype(np.int32),
        reach=new.first[np.searchsorted(old.first, keys.reach)],
        partners=names.astype(kind)[keys.partners],
    )


def _joint_codes(codes, table: LevelTable, b: int, joint) -> tuple[NDArray, NDArray]:
    """Number the combinations of bundle ``b``'s uncommon levels into ``joint``, one a row.

    Returns each combination's levels, a row of working numbers with -1 where the column is at
    its commonest level, and how many rows have it.
    """
    span = range(table.bundles[b], table.bundles[b + 1])
    levels = np.empty((len(codes), len(span)), np.int32, order="F")
    joint[:], count = 0, 1
    for i, c in enumerate(span):
        np.take(table.numbers[c], codes[:, table.columns[c]] + 1, out=levels[:, i])
        size = table.first[c + 1] - table.first[c] + 1
        count = _join(joint, levels[:, i], table.first[c] - 1, size, count)
    example = np.empty(count, np.int64)
    example[joint[::-1]] = np.arange(len(joint))[::-1]
    return levels[example], np.bincount(joint, minlength=count)


def _join(joint, levels, below: int, size: int, count: int) -> int:
    """Refine ``joint`` in place by one more column of ``size`` codes; returns how many there are now."""
    if count * size <= LOOKUP_SIZE:
        return _join_by_lookup(joint, levels, below, size, np.full(count * size, -1, np.int32))
    code = joint * np.int64(size) + np.maximum(levels - below, 0)
    found, joint[:] = np.unique(code, return_inverse=True)
    return len(found)


@njit(cache=True, nogil=True)
def _join_by_lookup(joint, levels, below, size, number):
    count = 0
    for i in range(len(joint)):
        code = joint[i] * size + max(levels[i] - below, 0)
        if number[code] < 0:
            number[code] = count
            count += 1
        joint[i] = number[code]
    return count


def _fewest_rows(held, n: int) -> int:
    """The number of rows from which a combination of levels earns a key: the cheapest predicted."""
    sizes = [(members >= 0).sum(1) for members, _ in held]
    single = sum(members.max(0, initial=-1).size and len(np.unique(members)) for members, _ in held)
    best, choice = np.inf, n + 1
    for fewest in [n + 1, *(2**power for power in range(2, 12))]:
        keys, visits = single, 0
        for size, (_, counts) in zip(sizes, held, strict=True):
            together = (size > 1) & (counts >= fewest)
            keys += np.count_nonzero(together)
            visits += np.dot(counts, np.where(together, 1, size))
        cost = predicted_cost(visits * visits / (2 * max(n, 1)), visits, keys)
        if cost < best:
            best, choice = cost, fewest
    return choice


def predicted_cost(entries, visits, keys):
    """Nanoseconds of a product, which goes through the lists and the pairs of keys twice."""
    return 2 * (ENTRY_COST * entries + VISIT_COST * visits + PLACE_COST * keys * keys / 2)


@dataclass(frozen=True)
class _BundleKeys:
    """One bundle's keys: its ``single`` levels, then its joint ones, and where their partners' levels start.

    ``of_code`` gives the keys, numbered from 0, of each joint code, with -1 in the places left over.
    """

    of_code: NDArray[np.int64]
    single: NDArray[np.int64]
    joint_sizes: NDArray[np.int64]
    joint_levels: NDArray[np.int64]
    reach: NDArray[np.int64]


def _bundle_keys(members, counts, fewest: int, table: LevelTable, b: int) -> _BundleKeys:
    """Give a joint code its own key if ``fewest`` rows have it, else a key for each of its levels."""
    size = (members >= 0).sum(1)
    together = (size > 1) & (counts >= fewest)
    apart, joint_levels = members[~together], members[together]
    single = np.unique(apart[apart >= 0])
    of_code = np.full(members.shape, -1, np.int64)
    of_code[~together] = np.where(apart >= 0, np.searchsorted(single, apart), -1)
    of_code[together, 0] = len(single) + np.arange(len(joint_levels))
    end_of_column = table.first[np.searchsorted(table.first, single, side="right")]
    end_of_bundle = np.full(len(joint_levels), table.first[table.bundles[b + 1]])
    return _BundleKeys(
        of_code=of_code,
        single=single,
        joint_sizes=size[together],
        joint_levels=joint_levels[joint_levels >= 0],
        reach=np.concatenate((end_of_column, end_of_bundle)),
    )


@njit(cache=True, nogil=True)
def _list_rows(joint, code_before, code_start, key_of, keys):
    """Each key's rows, ascending, and how many later keys each of those rows has."""
    n, bundles = joint.shape
    row_start = np.zeros(keys + 1, np.int64)
    left = np.zeros(n, np.int32)
    for b in range(bundles):
        for i in range(n):
            code = code_before[b] + joint[i, b]
            left[i] += code_start[code + 1] - code_start[code]
            for p in range(code_start[code], code_start[code + 1]):
                row_start[key_of[p] + 1] += 1
    for j in range(keys):
        row_start[j + 1] += row_start[j]
    place = row_start[:-1].copy()
    partner_start = np.zeros(keys + 1, np.int64)
    rows = np.empty(row_start[-1], np.int32)
    partner_count = np.empty(row_start[-1], np.int32)
    for b in range(bundles):
        for i in range(n):
            code = code_before[b] + joint[i, b]
            for p in range(code_start[code], code_start[code + 1]):
                j = key_of[p]
                left[i] -= 1
                rows[place[j]] = i
                partner_count[place[j]] = left[i]
                partner_start[j + 1] += left[i]
                place[j] += 1
    for j in range(keys):
        partner_start[j + 1] += partner_start[j]
    return row_start, rows, partner_start, partner_count


@njit(cache=True, nogil=True)
def _list_partners(joint, code_before, code_start, key_of, names, partner_start, widest, partners):
    """Write the names of each key's partners, row after row in the order of :func:`_list_rows`."""
    n, bundles = joint.shape
    place = partner_start[:-1].copy()
    listed = np.empty(widest, np.int32)
    for i in range(n):
        count = 0
        for b in range(bundles):
            code = code_before[b] + joint[i, b]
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

    Starts with every column alone and keeps joining the two bundles that save most, by
    :func:`predicted_cost` on evenly spaced rows. Bundles come out with the fewest levels first,
    which keeps the largest table a product holds small.
    """
    used = np.flatnonzero((columns.scale > 0).any(0) | (columns.scale > 0).any(1))
    used = used[np.argsort(columns.levels[used], kind="stable")]
    if len(used) == 0:
        return []
    step = max(len(codes) // SAMPLE_ROWS, 1)
    sample = np.empty((-(-len(codes) // step), len(used)), np.int32, order="F")
    for i, c in enumerate(used):
        column = codes[::step, c]
        sample[:, i] = np.where(column == columns.commonest[c], 0, column + 2)
    owner = _merge(sample, columns.levels[used] + 2, float(step), LOOKUP_SIZE)
    bundles = [used[owner == b].tolist() for b in np.unique(owner)]
    return sorted(bundles, key=lambda bundle: int(columns.levels[bundle].sum()))


@njit(cache=True, nogil=True)
def _merge(codes, sizes, rows_each, lookup_size):
    """The bundle of every column, named by its first column; ``codes`` is overwritten.

    ``codes[i, c]`` is 0 at the commonest level, and each sampled row stands for ``rows_each`` rows.
    """
    n, width = codes.shape
    owner, alive = np.arange(width), np.ones(width, np.bool_)
    seen = np.zeros(lookup_size, np.int32)
    keys, held = np.zeros(width, np.int64), np.zeros(n, np.int64)
    for c in range(width):
        keys[c] = _renumber(codes, c, sizes[c], seen)
        for i in range(n):
            held[i] += codes[i, c] > 0
    # For bundles a < b: rows with a key in both, and those rows' other keys, that joining would save.
    both, paired = np.zeros((width, width)), np.zeros((width, width))
    listed = np.empty(width, np.int64)
    for i in range(n):
        count = _list_held(codes, i, listed)
        for x in range(count):
            for y in range(x + 1, count):
                both[listed[x], listed[y]] += 1
                paired[listed[x], listed[y]] += held[i] - 1
    joint = np.full((width, width), -1)  # keys of two bundles read together, once counted
    partner, value = np.zeros(width, np.int64), np.full(width, -np.inf)
    while True:
        total = keys.sum()
        for a in range(width):
            _best_partner(a, alive, keys, total, both, paired, joint, rows_each, partner, value)
        while True:
            a = value.argmax()
            b = partner[a]
            if value[a] <= 0 or joint[a, b] >= 0:
                break
            joint[a, b] = _joint_count(codes, a, b, keys[a], keys[b], seen)
            _best_partner(a, alive, keys, total, both, paired, joint, rows_each, partner, value)
        if value[a] <= 0:
            return owner
        for i in range(n):
            if codes[i, a] > 0 and codes[i, b] > 0:
                held[i] -= 1
                count = _list_held(codes, i, listed)
                for x in range(count):
                    for y in range(x + 1, count):
                        paired[listed[x], listed[y]] -= 1
            codes[i, a] = codes[i, a] * (keys[b] + 1) + codes[i, b]
            codes[i, b] = 0
        size = (keys[a] + 1) * (keys[b] + 1)
        keys[a] = _renumber(codes, a, size, seen)
        keys[b] = 0
        alive[b] = False
        value[b] = -np.inf
        for c in range(width):
            if owner[c] == b:
                owner[c] = a
            joint[a, c] = joint[c, a] = -1
            both[a, c] = both[c, a] = paired[a, c] = paired[c, a] = 0.0
        for i in range(n):
            if codes[i, a] > 0:
                for c in range(width):
                    if codes[i, c] > 0 and c != a:
                        both[min(a, c), max(a, c)] += 1
                        paired[min(a, c), max(a, c)] += held[i] - 1


@njit(cache=True, nogil=True)
def _list_held(codes, i, listed):
    count = 0
    for c in range(codes.shape[1]):
        if codes[i, c] > 0:
            listed[count] = c
            count += 1
    return count


@njit(cache=True, nogil=True)
def _best_partner(a, alive, keys, total, both, paired, joint, rows_each, partner, value):
    """The later bundle that saves most with ``a``; one not counted yet has its most hopeful value."""
    value[a] = -np.inf
    if not alive[a]:
        return
    for b in range(a + 1, len(keys)):
        if alive[b] and both[a, b] > 0:
            together = joint[a, b] if joint[a, b] >= 0 else max(keys[a], keys[b])
            more = total - keys[a] - keys[b] + together
            saved = 2 * rows_each * (ENTRY_COST * paired[a, b] + VISIT_COST * both[a, b])
            saved -= PLACE_COST * (more * more - total * total)
            if saved > value[a]:
                partner[a], value[a] = b, saved


@njit(cache=True, nogil=True)
def _joint_count(codes, a, b, keys_a, keys_b, seen):
    """Distinct joint codes of two bundles, not counting rows at the commonest level of both."""
    size = (keys_a + 1) * (keys_b + 1)
    if size > len(seen):
        return np.iinfo(np.int32).max
    seen[:size] = 0
    count = 0
    for i in range(len(codes)):
        code = codes[i, a] * (keys_b + 1) + codes[i, b]
        if code > 0 and seen[code] == 0:
            seen[code] = 1
            count += 1
    return count


@njit(cache=True, nogil=True)
def _renumber(codes, c, size, seen):
    """Number a column's codes above 0 from 1 without gaps, in place; returns how many there are."""
    if size > len(seen):
        seen = np.zeros(size, np.int32)
    seen[:size] = 0
    count = 0
    for i in range(len(codes)):
        code = codes[i, c]
        if code > 0:
            if seen[code] == 0:
                count += 1
                seen[code] = count
            codes[i, c] = seen[code]
    return count
