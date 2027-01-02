"""Construction-time certificates for disjoint categorical row supports.

Levels may also share one trailing set of rows as a whole (their tail), such as
averaged blank rows that read every level.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np


def _level_types():
    from ._group_matrix_core import SplineCategoricalGroupMatrix
    from ._group_matrix_discretized import (
        DiscretizedSplineCategoricalGroupMatrix,
        SupportCompressedSplineCategoricalGroupMatrix,
    )

    return (
        SplineCategoricalGroupMatrix,
        DiscretizedSplineCategoricalGroupMatrix,
        SupportCompressedSplineCategoricalGroupMatrix,
    )


class SharedRows(NamedTuple):
    """Trailing rows shared across levels, evaluated as ``scale * basis[codes]``.

    These rows alone read the group's row support from ``start`` to the end. Groups
    sharing identical index assignments reuse one ``codes`` array, and groups with
    proportional tail rows reuse one ``basis``.
    """

    rows: np.ndarray
    start: int
    codes: np.ndarray
    basis: np.ndarray
    scale: float


@dataclass(frozen=True)
class _LevelSupport:
    partition: object
    level: int
    rows: np.ndarray
    backing: bytes
    n: int
    tail: SharedRows | None = None

    def matches(self, group) -> bool:
        rows = group.row_idx
        return (
            type(group) in _level_types()
            and type(rows) is np.ndarray
            and rows is self.rows
            and rows.base is self.backing
            and rows.dtype == np.dtype(np.intp)
            and rows.shape == (len(self.backing) // np.dtype(np.intp).itemsize,)
            and rows.strides == (np.dtype(np.intp).itemsize,)
            and not rows.flags.writeable
            and group.shape[0] == group.n_rows == self.n
        )


def certify_level_partitions(groups, n: int, *, shared_only: bool = False) -> None:
    """Certify actual supports once, at the scalar design builder boundary.

    Labels only propose partitions. Equal labels must have equal rows; different
    labels must have disjoint rows, tested against one transient n-byte bitmap, except
    for one shared tail of rows read as a whole by multiple levels (such as averaged
    blank rows); with ``shared_only=True``, only partitions that share a tail are certified.
    On refusal the entire candidate keeps its ordinary intersection path. On
    acceptance equal supports share immutable bytes-backed indices, whose
    identity, backing, shape and dtype can subsequently be checked in O(1).
    Nothing depends on weights, basis, penalty, transforms or float precision.
    Subsets, row reorders and pickle restores do not inherit the certificate.
    """
    candidates = {}
    for group in groups:
        if type(group) not in _level_types():
            continue
        parent, level = group.spline_cat_feature, group.spline_cat_level
        if parent is not None and level is not None:
            candidates.setdefault(parent, {}).setdefault(level, []).append(group)
    for levels in candidates.values():
        if len(levels) < 2:
            continue
        seen, twice = np.zeros((2, n), dtype=bool)
        members = []
        for same_level in levels.values():
            rows = same_level[0].row_idx
            if (
                rows.dtype != np.dtype(np.intp)
                or rows.ndim != 1
                or (rows.size and (rows[0] < 0 or rows[-1] >= n))
                or np.any(rows[1:] <= rows[:-1])
                or any(group.shape[0] != n for group in same_level)
                or any(not np.array_equal(rows, group.row_idx) for group in same_level[1:])
            ):
                break
            twice[rows] |= seen[rows]
            seen[rows] = True
            members.append((same_level, rows))
        else:
            tails = _shared_tails(members, twice)
            if tails is None or (shared_only and not tails):
                continue
            partition = object()
            for level, (same_level, rows) in enumerate(members):
                backing = rows.tobytes()
                owned = np.frombuffer(backing, dtype=np.intp)
                support = _LevelSupport(partition, level, owned, backing, n)
                for group in same_level:
                    group.row_idx = owned
                    group._level_support = replace(support, tail=tails.get(id(group)))


def _shared_tails(members, twice) -> dict[int, SharedRows] | None:
    """Return ``SharedRows`` keyed by ``id(group)``, or ``None`` if shared tails are invalid."""
    shared, tails = np.flatnonzero(twice), {}
    places = ((group, twice[rows]) for same_level, rows in members for group in same_level)
    for group, at in places if len(shared) else ():
        if not at.any():
            continue
        if np.count_nonzero(at) < len(shared) or not hasattr(group, "B_unique"):
            return None
        codes, own = group.bin_idx_level[at], group.bin_idx_level[~at]
        first = int(codes.min())
        if codes.max() + 1 != group.n_bins or np.any(own >= first):
            return None
        codes, basis = codes - first, group.B_unique[first:]
        codes = next((t.codes for t in tails.values() if np.array_equal(t.codes, codes)), codes)
        # Two scaled copies of one basis, each divided by its largest entry, agree within 8u.
        scale = float(basis.flat[np.argmax(np.abs(basis))]) or 1.0
        basis = basis / scale
        basis = next((t.basis for t in tails.values() if _alike(t.basis, basis)), basis)
        tails[id(group)] = SharedRows(shared, first, codes, basis, scale)
    return tails


def _alike(one: np.ndarray, two: np.ndarray) -> bool:
    return one.shape == two.shape and np.allclose(one, two, rtol=2.0**-50, atol=0.0)


def carry_level_support(source, target) -> None:
    """Carry only at a builder's basis-only rebuild using source.row_idx verbatim.

    The target constructor just copied those exact rows. Replacing that copy
    with the certified immutable storage saves another retained row array.
    """
    support = getattr(source, "_level_support", None)
    if type(support) is _LevelSupport and support.matches(source):
        target.row_idx = source.row_idx
        target._level_support = support


def has_ascending_rows(group) -> bool:
    """Whether ``group.row_idx`` is certified strictly ascending and within the design's rows."""
    support = getattr(group, "_level_support", None)
    return type(support) is _LevelSupport and support.matches(group)


def level_tail(group) -> SharedRows | None:
    """Return the shared trailing rows of a certified level group, or ``None``."""
    return group._level_support.tail if has_ascending_rows(group) else None


def certified_disjoint(left, right) -> bool:
    """A zero RAW cross block; centered mean/intercept corrections still apply."""
    tails = level_tails(left, right)
    return tails is not None and None in tails


def level_tails(left, right) -> tuple | None:
    """Return both shared tails for two distinct levels in one certified partition, or ``None``."""
    a: Any = getattr(left, "_level_support", None)
    b: Any = getattr(right, "_level_support", None)
    if (
        type(a) is _LevelSupport
        and type(b) is _LevelSupport
        and a.partition is b.partition
        and a.level != b.level
        and a.matches(left)
        and b.matches(right)
    ):
        return a.tail, b.tail
    return None
