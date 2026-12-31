"""Compiled passes over the pair tables of one bundle: fill, centre and read back.

A product runs them in order for one bundle at a time: :func:`sum_rows` once for the margins,
then :func:`fill_tables` (rows into tables), :func:`centre_tables` (to what each table adds to a
row) and :func:`read_tables` (tables onto rows). :func:`draw_signs` takes the place of the first
two for random coefficients.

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
from numba import njit

from superglm.all_pairs.block_ops import (
    BLOCK,
    add,
    add_range,
    add_scaled,
    clear,
    fetch,
    gather,
    scatter,
)

# Rows ahead of the current one to fetch. Without it the row blocks' cache misses double the time.
_AHEAD = 8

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
    blocks, key_sums, keys, level_start, levels, near, reach, row_start, rows, partner_start,
    partner_count, partners, lead, bundle, shift, tables, by_key, by_level,
):  # fmt: skip
    """Sum the row blocks into the tables of one bundle's levels with every later column's.

    ``shift`` is the table row block that ``tables[0]`` stands for; ``by_key`` and ``by_level`` are
    work space, a block a key and a block a level.
    """
    clear(tables, 0, len(tables))
    later, every = keys[bundle + 1], keys[-1]
    top = len(lead)
    for j in range(keys[bundle], later):
        within = level_start[j + 1]
        for p in range(level_start[j], within):
            scatter(tables, levels, p + 1, within - p - 1, key_sums, j, lead[levels[p]] - shift)
        start = reach[j]
        if partner_start[j] == partner_start[j + 1]:
            continue
        clear(by_key, near[j, 0], near[j, 1])
        clear(by_key, later, every)
        place = partner_start[j]
        for e in range(row_start[j], row_start[j + 1]):
            fetch(blocks, rows[min(e + _AHEAD, len(rows) - 1)])
            scatter(by_key, partners, place, partner_count[e], blocks, rows[e])
            place += partner_count[e]
        clear(by_level, start, top)
        for low, high in ((near[j, 0], near[j, 1]), (later, every)):
            for other in range(low, high):
                held = level_start[other]
                scatter(by_level, levels, held, level_start[other + 1] - held, by_key, other)
        for p in range(level_start[j], within):
            add_range(tables, lead[levels[p]] - shift + start, by_level, start, top - start)


@njit(cache=True, nogil=True)
def read_tables(
    out, margins, keys, level_start, levels, near, reach, visit, place, rows,
    partner_count, partners, lead, bundle, block, shift, tables, by_key, by_level,
):  # fmt: skip
    """Add to one block of rows what one bundle's tables and margins give them.

    ``visit[j, block]`` and ``place[j, block]`` are where the block's rows of key ``j`` start in
    ``rows`` and ``partners``.
    """
    later, every = keys[bundle + 1], keys[-1]
    top = len(lead)
    own, zero = np.zeros((1, BLOCK)), np.zeros((1, BLOCK))
    for j in range(keys[bundle], later):
        if visit[j, block] == visit[j, block + 1]:
            continue
        start, within = reach[j], level_start[j + 1]
        clear(own, 0, 1)
        for p in range(level_start[j], within):
            row = lead[levels[p]] - shift
            gather(tables, levels, p + 1, within - p - 1, margins, levels[p], own, 0, row)
        if place[j, block] < place[j, block + 1]:
            clear(by_level, start, top)
            for p in range(level_start[j], within):
                add_range(by_level, start, tables, lead[levels[p]] - shift + start, top - start)
            for low, high in ((near[j, 0], near[j, 1]), (later, every)):
                for other in range(low, high):
                    held = level_start[other]
                    clear(by_key, other, other + 1)
                    gather(
                        by_level,
                        levels,
                        held,
                        level_start[other + 1] - held,
                        zero,
                        0,
                        by_key,
                        other,
                    )
        at = place[j, block]
        for e in range(visit[j, block], visit[j, block + 1]):
            fetch(out, rows[min(e + _AHEAD, len(rows) - 1)])
            gather(by_key, partners, at, partner_count[e], own, 0, out, rows[e])
            at += partner_count[e]


@njit(cache=True, nogil=True)
def split_visits(edges, row_start, rows, partner_start, partner_count, visit, place):
    """Where each block of rows, ``edges[b]`` to ``edges[b + 1]``, starts in every key's lists."""
    for j in range(len(row_start) - 1):
        at, b = partner_start[j], 0
        for e in range(row_start[j], row_start[j + 1] + 1):
            while b < len(edges) and (e == row_start[j + 1] or rows[e] >= edges[b]):
                visit[j, b], place[j, b] = e, at
                b += 1
            if e < row_start[j + 1]:
                at += partner_count[e]


@njit(cache=True, nogil=True)
def centre_tables(
    first, unseen, share, lead, scale, sums, total, a, shift, tables, margins, constant, pair
):  # fmt: skip
    """Turn the tables of column ``a`` from sums of rows into what each entry adds to a row.

    ``sums`` holds every level's row sum and ``total`` that of all rows. What the column's pairs
    add through one level alone goes to ``margins``, and what they add to every row to ``constant``.
    ``pair`` is work space for one pair's table with its commonest levels.
    """
    rows, work = first[a + 1] - first[a], np.empty((1, BLOCK))
    for c in range(a + 1, len(first) - 1):
        if scale[a, c] == 0.0:
            _clear_pair(tables, first, lead, a, c, shift)
            continue
        low, cells = first[c], first[c + 1] - first[c]
        wide = (
            cells + 1
        )  # the commonest level comes last in the rows and in the columns of ``pair``
        clear(pair, 0, (rows + 1) * wide)
        corner = rows * wide + cells
        add(pair, corner, total, 0)
        for i in range(rows):
            own, last = lead[first[a] + i] - shift + low, i * wide + cells
            add(pair, last, sums, first[a] + i)
            add_scaled(pair, corner, -1.0, sums, first[a] + i)
            for k in range(cells):
                add(pair, i * wide + k, tables, own + k)
                add_scaled(pair, last, -1.0, tables, own + k)
                add_scaled(pair, rows * wide + k, -1.0, tables, own + k)
        for k in range(cells):
            add(pair, rows * wide + k, sums, low + k)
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
            first, unseen, lead, a, c, shift, scale[a, c], p, q, pair, tables, margins, constant
        )


@njit(cache=True, nogil=True)
def _clear_pair(tables, first, lead, a, c, shift):
    for level in range(first[a], first[a + 1]):
        own = lead[level] - shift
        clear(tables, own + first[c], own + first[c + 1])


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
    first, unseen, lead, a, c, shift, scale, p, q, pair, tables, margins, constant
):  # fmt: skip
    """Values of a pair's coefficients ``pair``, split into constant, margins and table entries."""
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
        own, last = lead[first[a] + i] - shift + low, i * wide + cells
        add_scaled(pair, last, -1.0, pair, corner)
        add_scaled(margins, first[a] + i, scale, pair, last)
        for k in range(cells):
            clear(tables, own + k, own + k + 1)
            add_scaled(tables, own + k, scale, pair, i * wide + k)
            add_scaled(tables, own + k, -scale, pair, last)
            add_scaled(tables, own + k, -scale, pair, rows * wide + k)


@njit(cache=True, nogil=True)
def sign_tables(
    first, unseen, share, lead, scale, columns, commonest, seed, probe, a, shift, tables, margins,
    constant, pair,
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
            _clear_pair(tables, first, lead, a, c, shift)
            continue
        low, cells = first[c], first[c + 1] - first[c]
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
            first, unseen, lead, a, c, shift, np.sqrt(scale[a, c]), p, q, pair, tables, margins,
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
