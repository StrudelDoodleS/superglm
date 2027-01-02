"""Construction-time certificates for disjoint categorical row supports.

NEON: Levels may also share one set of rows whole, their tail, as blank rows that read every level.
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
    """NEON: The rows a level shares with others, as its group reads them: ``scale * basis[codes]``.

    NEON: They alone read the group's support at ``at``, its last rows. Groups that read them by the
    same codes hold one ``codes`` array, and those whose rows there are proportional one ``basis``.
    """

    rows: np.ndarray
    at: slice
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
    labels must have disjoint rows, tested against one transient n-byte bitmap. NEON: Except
    for one set of rows that several levels may share whole, as blank rows that read every level;
    with ``shared_only``, only levels that do share one are certified.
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
    """NEON: Return each group's ``SharedRows`` by id, ``None`` unless the shared rows are one set."""
    shared, tails, known, bases = np.flatnonzero(twice), {}, [], []
    for same_level, rows in members if len(shared) else ():
        at = np.flatnonzero(twice[rows])
        if not len(at):
            continue
        if len(at) < len(shared) or not all(hasattr(group, "B_unique") for group in same_level):
            return None
        for group in same_level:
            codes = group.bin_idx_level[at]
            first = int(codes.min())
            if codes.max() + 1 != group.n_bins or np.any(
                np.delete(group.bin_idx_level, at) >= first
            ):
                return None
            codes = codes - first
            codes = next((each for each in known if np.array_equal(each, codes)), codes)
            basis, scale = _proportional(group.B_unique[first:], bases)
            tails[id(group)] = SharedRows(
                shared, slice(first, int(group.n_bins)), codes, basis, scale
            )
            known.append(codes)
            bases.append(basis)
    return tails


def _proportional(rows: np.ndarray, bases: list) -> tuple[np.ndarray, float]:
    """NEON: Return one of ``bases`` and its multiple that is ``rows``, or ``rows`` and 1."""
    at = np.unravel_index(np.argmax(np.abs(rows)), rows.shape)
    for basis in bases:
        if basis.shape == rows.shape and basis[at] != 0.0:
            scale = rows[at] / basis[at]
            # NEON: Two shares of one basis are six roundings from a multiple, of eps / 2 at most.
            if np.allclose(rows, scale * basis, rtol=4.0 * np.finfo(np.float64).eps, atol=0.0):
                return basis, float(scale)
    return rows, 1.0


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
    """NEON: The rows a certified level shares with others, or ``None``."""
    return group._level_support.tail if has_ascending_rows(group) else None


def certified_disjoint(left, right) -> bool:
    """A zero RAW cross block; centered mean/intercept corrections still apply."""
    tails = level_tails(left, right)
    return tails is not None and None in tails


def level_tails(left, right) -> tuple | None:
    """NEON: Return both tails of two different levels certified in one partition, or ``None``."""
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
