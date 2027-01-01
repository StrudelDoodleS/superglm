"""Compiled passes over the pair tables of one bundle: fill, centre and read back.

A product runs them in order for one bundle at a time: :func:`sum_rows` once for the margins,
then :func:`fill_tables` (rows into tables), :func:`centre_tables` (to what each table adds to a
row) and :func:`read_tables` (tables onto rows). :func:`sign_tables` takes the place of
the first three for random coefficients.

Tables hold uncommon levels only. A row's fitted value is a constant, plus a margin for each of
its uncommon levels, plus an entry for each pair of them; the commonest level of either column
has entry and margin zero.

Method: with ``T`` a pair's table of row sums, ``p`` and ``q`` the two columns' shares and ``1`` a
vector of ones, the pair's coefficients are ``U = (I - p1') T (I - 1q')`` and the values it adds
to rows are ``F = (I - 1p') U (I - q1')``. Signs: SplitMix64 (Steele, Lea and Flood, *Fast
splittable pseudorandom number generators*, OOPSLA 2014).
"""

from __future__ import annotations

import numpy as np
import numpy.random
from numba import njit

from superglm.all_pairs.block_ops import (
    BLOCK,
    add,
    add_range,
    add_scaled,
    clear,
    copy,
    fetch,
    gather,
    scaled_difference,
    scatter,
)

# Rows ahead of the current one to fetch: 16 took a tenth less time than 8, and 32 no less than 16.
_AHEAD = 16

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX_1, _MIX_2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


@njit(cache=True, nogil=True)
def sum_rows(blocks, row_start, rows, first, last, sums):
    """``sums[j]``: the sum of the row blocks of each key ``j`` from ``first`` to ``last``."""
    zero = np.zeros((1, BLOCK))
    clear(sums, first, last)
    for j in range(first, last):
        gather(blocks, rows, row_start[j], row_start[j + 1] - row_start[j], zero, 0, sums, j)


@njit(cache=True, nogil=True)
def sum_all(blocks):
    """The sum of all blocks, itself a list of one block."""
    total = np.zeros((1, BLOCK))
    for i in range(len(blocks)):
        add(total, 0, blocks, i)
    return total


@njit(cache=True, nogil=True)
def sum_levels(key_sums, level_start, levels, sums):
    """``sums[l]``: the sum of the blocks of every key that holds level ``l``."""
    clear(sums, 0, len(sums))
    for j in range(len(level_start) - 1):
        held = level_start[j]
        scatter(sums, levels, held, level_start[j + 1] - held, key_sums, j)


@njit(cache=True, nogil=True)
def fill_tables(
    blocks, key_sums, keys, level_start, levels, joints, joint_start, joint_levels, reach, row_start,
    rows, partner_start, partner_count, partners, column, lead, run_start, runs, bundle, base,
    tables, work,
):  # fmt: skip
    """NEON: sum the row blocks into the tables of one bundle's levels with those of their later pairs.

    ``base`` is the table block that ``tables[0]`` stands for. ``work`` has a block for each
    level and then for each joint key, as ``partners`` names them.
    """
    clear(tables, 0, len(tables))
    top, later, every = len(lead), joints[bundle + 1], joints[-1]
    for j in range(keys[bundle], keys[bundle + 1]):
        held, end = level_start[j], level_start[j + 1]
        for p in range(held, end):
            level, last = levels[p], p + 1
            for r in range(run_start[column[level]], run_start[column[level] + 1]):
                place, last = _levels_in(levels, last, end, runs[r, 0], runs[r, 1])
                own = lead[level] + runs[r, 2] - base
                scatter(tables, levels, place, last - place, key_sums, j, own)
        if partner_start[j] == partner_start[j + 1]:
            continue
        start = reach[j]
        clear(work, start, top)
        clear(work, top + later, top + every)
        place = partner_start[j]
        for e in range(row_start[j], row_start[j + 1]):
            fetch(blocks, rows[min(e + _AHEAD, len(rows) - 1)])
            scatter(work, partners, place, partner_count[e], blocks, rows[e])
            place += partner_count[e]
        for g in range(later, every):
            count = joint_start[g + 1] - joint_start[g]
            scatter(work, joint_levels, joint_start[g], count, work, top + g)
        for p in range(held, end):
            level = levels[p]
            for r in range(run_start[column[level]], run_start[column[level] + 1]):
                low, own = max(start, runs[r, 0]), lead[level] + runs[r, 2] - base
                add_range(tables, own + low, work, low, runs[r, 1] - low)


@njit(cache=True, nogil=True)
def _levels_in(levels, place, end, low, high):
    """NEON: where the levels from ``low`` up to ``high`` stand in the ascending ``levels[place:end]``."""
    while place < end and levels[place] < low:
        place += 1
    last = place
    while last < end and levels[last] < high:
        last += 1
    return place, last


@njit(cache=True, nogil=True)
def read_tables(
    out, onto_rows, margins, first, last, level_start, levels, later, every, joint_start,
    joint_levels, reach, row_start, rows, partner_start, partner_count, partners, column, lead,
    run_start, runs, base, tables, work,
):  # fmt: skip
    """What one bundle's tables and margins give each row of its keys ``first`` to ``last``.

    Added to ``out`` by row if ``onto_rows``; else written to it in the order the keys list their
    rows, for :func:`add_values`. The bundle's partners are joint keys ``later`` to ``every`` and
    the levels after its own; ``work`` is as in :func:`fill_tables`.
    """
    top, before = len(lead), row_start[first]
    own, zero = np.zeros((1, BLOCK)), np.zeros((1, BLOCK))
    for j in range(first, last):
        held, end, place = level_start[j], level_start[j + 1], partner_start[j]
        clear(own, 0, 1)
        for p in range(held, end):
            level, stop = levels[p], p + 1
            add(own, 0, margins, level)
            for r in range(run_start[column[level]], run_start[column[level] + 1]):
                at, stop = _levels_in(levels, stop, end, runs[r, 0], runs[r, 1])
                row = lead[level] + runs[r, 2] - base
                gather(tables, levels, at, stop - at, zero, 0, own, 0, row)
        if place < partner_start[j + 1]:
            start = reach[j]
            clear(work, start, top)
            for p in range(held, end):
                level = levels[p]
                for r in range(run_start[column[level]], run_start[column[level] + 1]):
                    low, row = max(start, runs[r, 0]), lead[level] + runs[r, 2] - base
                    add_range(work, low, tables, row + low, runs[r, 1] - low)
            clear(work, top + later, top + every)
            for g in range(later, every):
                count = joint_start[g + 1] - joint_start[g]
                gather(work, joint_levels, joint_start[g], count, zero, 0, work, top + g)
        for e in range(row_start[j], row_start[j + 1]):
            if onto_rows:
                fetch(out, rows[min(e + _AHEAD, len(rows) - 1)])
                gather(work, partners, place, partner_count[e], own, 0, out, rows[e])
            else:
                clear(out, e - before, e - before + 1)
                gather(work, partners, place, partner_count[e], own, 0, out, e - before)
            place += partner_count[e]


@njit(cache=True, nogil=True)
def add_values(out, values, rows, row_start, first, last, visit, block):
    """Add to one block of rows the ``values`` that :func:`read_tables` wrote for keys ``first`` to ``last``.

    ``visit[j, block]`` is where the block's rows of key ``j`` start in ``rows``.
    """
    before = row_start[first]
    for j in range(first, last):
        for e in range(visit[j, block], visit[j, block + 1]):
            fetch(out, rows[min(e + _AHEAD, len(rows) - 1)])
            add(out, rows[e], values, e - before)


@njit(cache=True, nogil=True)
def split_visits(edges, row_start, rows, visit):
    """Where each block of rows, ``edges[b]`` to ``edges[b + 1]``, starts in every key's list of rows."""
    for j in range(len(row_start) - 1):
        b = 0
        for e in range(row_start[j], row_start[j + 1] + 1):
            while b < len(edges) and (e == row_start[j + 1] or rows[e] >= edges[b]):
                visit[j, b] = e
                b += 1


@njit(cache=True, nogil=True)
def centre_tables(
    first, unseen, share, lead, shift, scale, sums, total, a, base, tables, margins, constant, pair
):  # fmt: skip
    """Turn the tables of column ``a`` from sums of rows into what each entry adds to a row.

    ``sums`` holds every level's row sum and ``total`` that of all rows. What the column's pairs
    add through one level alone goes to ``margins``, and what they add to every row to ``constant``.
    ``pair`` is work space for one pair's table with its commonest levels.
    """
    rows, work = first[a + 1] - first[a], np.empty((1, BLOCK))
    for c in range(a + 1, len(first) - 1):
        if scale[a, c] == 0.0:
            continue
        low, cells, here = first[c], first[c + 1] - first[c], base - shift[a, c]
        # The commonest level comes last in the rows and in the columns of ``pair``.
        wide = cells + 1
        corner = rows * wide + cells
        copy(pair, corner, total, 0)
        for k in range(cells):
            copy(pair, rows * wide + k, sums, low + k)
        for i in range(rows):
            own, last = lead[first[a] + i] - here + low, i * wide + cells
            copy(pair, last, sums, first[a] + i)
            add_scaled(pair, corner, -1.0, sums, first[a] + i)
            for k in range(cells):
                copy(pair, i * wide + k, tables, own + k)
                add_scaled(pair, last, -1.0, tables, own + k)
                add_scaled(pair, rows * wide + k, -1.0, tables, own + k)
        for k in range(cells):
            add_scaled(pair, corner, -1.0, pair, rows * wide + k)
        p = share[first[a] + a : first[a + 1] + a + 1]
        q = share[low + c : low + c + wide]
        _drop_unseen(pair, unseen[a] - first[a], unseen[c] - low, rows, cells)
        # The coefficients: the table less its margins, spread by the shares.
        for k in range(wide):
            clear(work, 0, 1)
            for i in range(rows + 1):
                add(work, 0, pair, i * wide + k)
            for i in range(rows + 1):
                add_scaled(pair, i * wide + k, -p[i], work, 0)
        for i in range(rows + 1):
            clear(work, 0, 1)
            for k in range(wide):
                add(work, 0, pair, i * wide + k)
            for k in range(wide):
                add_scaled(pair, i * wide + k, -q[k], work, 0)
        _split_values(
            first, unseen, lead, a, c, here, scale[a, c], p, q, pair, tables, margins, constant
        )


@njit(cache=True, nogil=True)
def _drop_unseen(pair, row, column, rows, cells):
    """Clear the row and the column of ``pair`` for a level not seen; a negative number means none."""
    if row >= 0:
        clear(pair, row * (cells + 1), (row + 1) * (cells + 1))
    if column >= 0:
        for i in range(rows + 1):
            clear(pair, i * (cells + 1) + column, i * (cells + 1) + column + 1)


@njit(cache=True, nogil=True)
def _split_values(
    first, unseen, lead, a, c, base, scale, p, q, pair, tables, margins, constant
):  # fmt: skip
    """Values of a pair's coefficients ``pair``, split into constant, margins and table entries.

    NEON: level ``k`` of column ``c`` stands at ``lead[l] - base + k`` in the table row of level ``l``.
    """
    low, rows, cells = first[c], first[a + 1] - first[a], first[c + 1] - first[c]
    wide, work = cells + 1, np.empty((1, BLOCK))
    # Less the share-weighted mean of every column, then of every row.
    for k in range(wide):
        clear(work, 0, 1)
        for i in range(rows + 1):
            add_scaled(work, 0, p[i], pair, i * wide + k)
        for i in range(rows + 1):
            add_scaled(pair, i * wide + k, -1.0, work, 0)
    for i in range(rows + 1):
        clear(work, 0, 1)
        for k in range(wide):
            add_scaled(work, 0, q[k], pair, i * wide + k)
        for k in range(wide):
            add_scaled(pair, i * wide + k, -1.0, work, 0)
    _drop_unseen(pair, unseen[a] - first[a], unseen[c] - low, rows, cells)
    corner = rows * wide + cells
    add_scaled(constant, 0, scale, pair, corner)
    for k in range(cells):
        add_scaled(margins, low + k, scale, pair, rows * wide + k)
        add_scaled(margins, low + k, -scale, pair, corner)
    for i in range(rows):
        own, last = lead[first[a] + i] - base + low, i * wide + cells
        add_scaled(pair, last, -1.0, pair, corner)
        add_scaled(margins, first[a] + i, scale, pair, last)
        for k in range(cells):
            scaled_difference(tables, own + k, scale, pair, i * wide + k, last, rows * wide + k)


@njit(cache=True, nogil=True)
def sign_tables(
    first, unseen, share, lead, shift, scale, columns, commonest, seed, probe, a, base, tables,
    margins, constant, pair,
):  # fmt: skip
    """:func:`centre_tables` for coefficients of +1 or -1 in place of sums of rows.

    The signs of probes ``probe`` to ``probe + 15`` are bits of a hash of the seed, the pair's
    two ``columns`` and the cell's two level codes, whatever the order the columns are read in.
    """
    rows = first[a + 1] - first[a]
    root = _mix(np.uint64(seed) + _GOLDEN)
    word, bits = _GOLDEN * np.uint64(probe // 64 + 1), np.uint64(probe % 64)
    for c in range(a + 1, len(first) - 1):
        if scale[a, c] == 0.0:
            continue
        low, cells, here = first[c], first[c + 1] - first[c], base - shift[a, c]
        swapped = columns[a] > columns[c]
        key = _mix(root ^ _join(columns[a], columns[c], swapped))
        for i in range(rows + 1):
            code = _code(i, rows, commonest[a])
            for k in range(cells + 1):
                cell = _mix(key ^ _join(code, _code(k, cells, commonest[c]), swapped))
                drawn = _mix(cell + word) >> bits
                for t in range(BLOCK):
                    sign = (drawn >> np.uint64(t)) & np.uint64(1)
                    pair[i * (cells + 1) + k, t] = 2.0 * np.float64(sign) - 1.0
        _drop_unseen(pair, unseen[a] - first[a], unseen[c] - low, rows, cells)
        p = share[first[a] + a : first[a + 1] + a + 1]
        q = share[low + c : low + c + cells + 1]
        _split_values(
            first, unseen, lead, a, c, here, np.sqrt(scale[a, c]), p, q, pair, tables, margins,
            constant,
        )  # fmt: skip


@njit(cache=True, nogil=True)
def _mix(z):
    """SplitMix64's finaliser: a one-to-one scramble of 64 bits."""
    z = (z ^ (z >> np.uint64(30))) * _MIX_1
    z = (z ^ (z >> np.uint64(27))) * _MIX_2
    return z ^ (z >> np.uint64(31))


@njit(cache=True, nogil=True)
def _join(left, right, swapped):
    if swapped:
        left, right = right, left
    return np.uint64(left) << np.uint64(32) | np.uint64(right)


@njit(cache=True, nogil=True)
def _code(i, listed, commonest):
    """The level code of the ``i``-th level of a column's list, whose last place is the commonest's."""
    if i == listed:
        return commonest
    return i + (i >= commonest)
