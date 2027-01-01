"""Compiled per-bundle passes over pair tables: fill, centre and read back.

A product runs :func:`sum_rows` and :func:`sum_levels` once for the margins, then per bundle runs
:func:`fill_tables`, :func:`centre_tables` and :func:`read_tables` (with :func:`add_values`
combining buffered values on multiple threads). :func:`sign_tables` replaces the first three passes
for random Rademacher coefficients. ``tables`` starts at block ``levels.tables[bundle]``; ``work``
holds one block per working level followed by one per joint key, matching ``keys.partners``.

Tables store uncommon levels only. Each row's value is a constant plus one margin per uncommon
level plus one entry per pair of uncommon levels; the commonest level has zero margin and entry.

Method: for a pair's raw row-sum table ``T`` and column level shares ``p``, ``q``, the centred
coefficients are ``U = (I - p1') T (I - 1q')`` and the row contributions are
``F = (I - 1p') U (I - q1')``. Probe signs use SplitMix64 (Steele, Lea and Flood, *Fast
splittable pseudorandom number generators*, OOPSLA 2014).
"""

from __future__ import annotations

from typing import NamedTuple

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
    scatter,
)

# Prefetch lookahead in rows: 16 beat 8 by ~10%, while 32 gave no further gain.
_AHEAD = 16
# Unpack tuple fields before tight loops: Numba refcounts every tuple field read.

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX_1, _MIX_2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


@njit(cache=True, nogil=True)
def sum_rows(blocks, keys, first, last, sums):
    """``sums[j]``: the sum of the row blocks of each key ``j`` from ``first`` to ``last``."""
    zero = np.zeros((1, BLOCK))
    clear(sums, first, last)
    for j in range(first, last):
        gather(blocks, keys.rows, keys.row_start[j], keys.row_start[j + 1], zero, sums, j)


@njit(cache=True, nogil=True)
def sum_levels(key_sums, keys, sums):
    """``sums[l]``: the sum of the blocks of every key that holds level ``l``."""
    clear(sums, 0, len(sums))
    for j in range(len(key_sums)):
        scatter(sums, keys.levels, keys.level_start[j], keys.level_start[j + 1], key_sums, j)


@njit(cache=True, nogil=True)
def fill_tables(blocks, key_sums, keys, levels, bundle, tables, work):
    """Sum row blocks into ``tables`` for every kept pair of ``bundle`` against later columns."""
    clear(tables, 0, len(tables))
    top, base = len(levels.lead), levels.tables[bundle]
    rows, partners, count = keys.rows, keys.partners, keys.partner_count
    joint_start, joint_levels = keys.joint_start, keys.joint_levels
    for j in range(keys.keys[bundle], keys.keys[bundle + 1]):
        for p in range(keys.level_start[j], keys.level_start[j + 1]):
            for q in range(p + 1, keys.level_start[j + 1]):
                place = _entry(levels, keys.levels[p], keys.levels[q])
                if place >= 0:
                    add(tables, place - base, key_sums, j)
        place = keys.partner_start[j]
        if place == keys.partner_start[j + 1]:
            continue
        clear(work, keys.reach[j], top)
        clear(work, top + keys.joints[bundle + 1], len(work))
        for e in range(keys.row_start[j], keys.row_start[j + 1]):
            fetch(blocks, rows[min(e + _AHEAD, len(rows) - 1)])
            scatter(work, partners, place, place + count[e], blocks, rows[e])
            place += count[e]
        for g in range(keys.joints[bundle + 1], keys.joints[-1]):
            scatter(work, joint_levels, joint_start[g], joint_start[g + 1], work, top + g)
        _exchange(keys, levels, j, base, tables, work, True)


@njit(cache=True, nogil=True, inline="always")
def _entry(levels, one, two):
    """The table block of two levels, the first in an earlier column; -1 if their pair is left out."""
    a, c = levels.column[one], levels.column[two]
    return levels.lead[one] + levels.shift[a, c] + two if levels.pairs[a, c] > 0.0 else -1


@njit(cache=True, nogil=True)
def _exchange(keys, levels, j, base, tables, work, fill):
    """Add ``work`` to the table rows of key ``j``'s levels, or those rows to ``work``, from ``reach[j]`` on."""
    first, pairs, shift, reach = levels.first, levels.pairs, levels.shift, keys.reach[j]
    for p in range(keys.level_start[j], keys.level_start[j + 1]):
        a, row = levels.column[keys.levels[p]], levels.lead[keys.levels[p]] - base
        for c in range(len(first) - 2, -1, -1):
            low, count = first[c], first[c + 1] - first[c]
            if low < reach:
                break
            if pairs[a, c] > 0.0:
                if fill:
                    add_range(tables, row + shift[a, c] + low, work, low, count)
                else:
                    add_range(work, low, tables, row + shift[a, c] + low, count)


@njit(cache=True, nogil=True)
def read_tables(out, onto_rows, margins, first, last, keys, levels, bundle, tables, work):
    """Accumulate one bundle's margins and pair tables for keys ``first`` to ``last``.

    Adds directly onto rows of ``out`` when ``onto_rows`` is true; otherwise writes values in
    key-row order for :func:`add_values`.
    """
    top, base, before = len(levels.lead), levels.tables[bundle], keys.row_start[first]
    own, zero = np.zeros((1, BLOCK)), np.zeros((1, BLOCK))
    rows, partners, count = keys.rows, keys.partners, keys.partner_count
    joint_start, joint_levels = keys.joint_start, keys.joint_levels
    for j in range(first, last):
        clear(own, 0, 1)
        for p in range(keys.level_start[j], keys.level_start[j + 1]):
            add(own, 0, margins, keys.levels[p])
            for q in range(p + 1, keys.level_start[j + 1]):
                place = _entry(levels, keys.levels[p], keys.levels[q])
                if place >= 0:
                    add(own, 0, tables, place - base)
        place = keys.partner_start[j]
        if place < keys.partner_start[j + 1]:
            clear(work, keys.reach[j], top)
            _exchange(keys, levels, j, base, tables, work, False)
            clear(work, top + keys.joints[bundle + 1], len(work))
            for g in range(keys.joints[bundle + 1], keys.joints[-1]):
                gather(work, joint_levels, joint_start[g], joint_start[g + 1], zero, work, top + g)
        for e in range(keys.row_start[j], keys.row_start[j + 1]):
            if onto_rows:
                fetch(out, rows[min(e + _AHEAD, len(rows) - 1)])
                gather(work, partners, place, place + count[e], own, out, rows[e])
            else:  # its own call, so that the compiler sees what it adds to
                clear(out, e - before, e - before + 1)
                gather(work, partners, place, place + count[e], own, out, e - before)
            place += count[e]


@njit(cache=True, nogil=True)
def add_values(out, values, keys, first, last, block):
    """Add to one block of rows the ``values`` that :func:`read_tables` wrote for keys ``first`` to ``last``."""
    rows, visit, before = keys.rows, keys.visit, keys.row_start[first]
    for j in range(first, last):
        for e in range(visit[block, j], visit[block + 1, j]):
            fetch(out, rows[min(e + _AHEAD, len(rows) - 1)])
            add(out, rows[e], values, e - before)


class _Place(NamedTuple):
    """Location of one pair's table in its bundle (``rows`` by ``cells``, stride ``apart``); negative ``row``/``column`` means no unseen slot."""

    low: int
    rows: int
    right: int
    cells: int
    start: int
    apart: int
    row: int
    column: int


@njit(cache=True, nogil=True, inline="always")
def _place(levels, a, c, bundle):
    """A pair's place in its bundle's tables, and the shares of its levels, the commonest's last."""
    low, high = levels.first[a], levels.first[a + 1]
    right, end = levels.first[c], levels.first[c + 1]
    start = levels.lead[low] + levels.shift[a, c] + right - levels.tables[bundle]
    apart = levels.lead[low + 1] - levels.lead[low] if high - low > 1 else 0
    row, column = levels.unseen[a] - low, levels.unseen[c] - right
    at = _Place(low, high - low, right, end - right, start, apart, row, column)
    return at, levels.share[low + a : high + a + 1], levels.share[right + c : end + c + 1]


@njit(cache=True, nogil=True)
def centre_tables(levels, sums, total, bundle, tables, margins, constant, pair):
    """Convert raw pair-table row sums for ``bundle`` into centred row contributions.

    Updates ``tables``, ``margins`` and ``constant`` using level totals ``sums`` and overall
    ``total``. ``pair`` is scratch space of ``levels.largest + 1`` blocks.
    """
    ones = np.ones_like(levels.share)
    for a in range(levels.bundles[bundle], levels.bundles[bundle + 1]):
        for c in range(a + 1, len(levels.columns)):
            scale = levels.pairs[a, c]
            if scale > 0.0:
                at, p, q = _place(levels, a, c, bundle)
                _copy_whole(at, sums, total, tables, pair)
                _drop_unseen(at, pair)
                _take_off(at, pair, ones, ones, p, q)
                _split_values(at, scale, p, q, ones, pair, tables, margins, constant)


@njit(cache=True, nogil=True)
def _copy_whole(at, sums, total, tables, pair):
    """Copy a pair's table to ``pair`` and add its commonest levels, last in the rows and the columns."""
    wide, corner = at.cells + 1, at.rows * (at.cells + 1) + at.cells
    copy(pair, corner, total, 0)
    for k in range(at.cells):
        copy(pair, corner - at.cells + k, sums, at.right + k)
    for i in range(at.rows):
        last = i * wide + at.cells
        copy(pair, last, sums, at.low + i)
        add_scaled(pair, corner, -1.0, sums, at.low + i)
        for k in range(at.cells):
            entry = at.start + i * at.apart + k
            copy(pair, i * wide + k, tables, entry)
            add_scaled(pair, last, -1.0, tables, entry)
            add_scaled(pair, corner - at.cells + k, -1.0, tables, entry)
    for k in range(at.cells):
        add_scaled(pair, corner, -1.0, pair, corner - at.cells + k)


@njit(cache=True, nogil=True)
def _drop_unseen(at, pair):
    """Clear the row and the column of ``pair`` for levels not seen."""
    wide = at.cells + 1
    if at.row >= 0:
        clear(pair, at.row * wide, (at.row + 1) * wide)
    if at.column >= 0:
        for i in range(at.rows + 1):
            clear(pair, i * wide + at.column, i * wide + at.column + 1)


@njit(cache=True, nogil=True)
def _take_off(at, pair, p, q, back_p, back_q):
    """``(I - back_p p') pair (I - q back_q')``."""
    wide, total = at.cells + 1, len(pair) - 1
    for k in range(wide):
        clear(pair, total, total + 1)
        for i in range(at.rows + 1):
            add_scaled(pair, total, p[i], pair, i * wide + k)
        for i in range(at.rows + 1):
            add_scaled(pair, i * wide + k, -back_p[i], pair, total)
    for i in range(at.rows + 1):
        clear(pair, total, total + 1)
        for k in range(wide):
            add_scaled(pair, total, q[k], pair, i * wide + k)
        for k in range(wide):
            add_scaled(pair, i * wide + k, -back_q[k], pair, total)


@njit(cache=True, nogil=True)
def _split_values(at, scale, p, q, ones, pair, tables, margins, constant):
    """Values of a pair's coefficients ``pair``, split into constant, margins and table entries."""
    wide, corner = at.cells + 1, at.rows * (at.cells + 1) + at.cells
    _take_off(at, pair, p, q, ones, ones)
    _drop_unseen(at, pair)
    add_scaled(constant, 0, scale, pair, corner)
    for k in range(at.cells):
        add_scaled(margins, at.right + k, scale, pair, corner - at.cells + k)
        add_scaled(margins, at.right + k, -scale, pair, corner)
    for i in range(at.rows):
        entry, here, last = at.start + i * at.apart, i * wide, i * wide + at.cells
        add_scaled(pair, last, -1.0, pair, corner)
        add_scaled(margins, at.low + i, scale, pair, last)
        for k in range(at.cells):
            below = corner - at.cells + k
            add_scaled(pair, here + k, -1.0, pair, last)
            add_scaled(pair, here + k, -1.0, pair, below)
            clear(tables, entry + k, entry + k + 1)
            add_scaled(tables, entry + k, scale, pair, here + k)


@njit(cache=True, nogil=True)
def sign_tables(levels, commonest, seed, probe, bundle, tables, margins, constant, pair):
    """Build centred pair tables from Rademacher (+1/-1) cell signs for probes ``probe : probe + 16``.

    ``probe`` must be a multiple of 16. Each sign is a SplitMix64 hash bit of ``seed``, the pair's
    original column numbers and the cell's level codes, independent of column working order.
    """
    root, ones = _mix(np.uint64(seed) + _GOLDEN), np.ones_like(levels.share)
    word, bits = _GOLDEN * np.uint64(probe // 64 + 1), np.uint64(probe % 64)
    for a in range(levels.bundles[bundle], levels.bundles[bundle + 1]):
        for c in range(a + 1, len(levels.columns)):
            scale, one, two = np.sqrt(levels.pairs[a, c]), levels.columns[a], levels.columns[c]
            if scale == 0.0:
                continue
            at, p, q = _place(levels, a, c, bundle)
            key = _mix(root ^ _join(one, two, one > two))
            for i in range(at.rows + 1):
                code = _code(i, at.rows, commonest[one])
                for k in range(at.cells + 1):
                    other = _code(k, at.cells, commonest[two])
                    drawn = _mix(_mix(key ^ _join(code, other, one > two)) + word) >> bits
                    for t in range(BLOCK):
                        sign = (drawn >> np.uint64(t)) & np.uint64(1)
                        pair[i * (at.cells + 1) + k, t] = 2.0 * np.float64(sign) - 1.0
            _drop_unseen(at, pair)
            _split_values(at, scale, p, q, ones, pair, tables, margins, constant)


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
