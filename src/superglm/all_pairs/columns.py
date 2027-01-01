"""Coded columns of an all-pairs term: levels, their shares and which pairs are kept.

:func:`pair_columns` checks integer codes and returns a :class:`PairColumns`, which fixes the
term's features: for columns ``a`` and ``b``, ``sqrt(scale[a, b])`` times the row-wise product
of the two level indicators, each less its level's share of the rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PairColumns:
    """The coded columns of an all-pairs term and what centres and scales their pairs.

    A code of -1 is a level not seen when the columns were coded: the row adds nothing to that
    column's pairs. ``shares`` and ``commonest`` are indexed by level, column after column
    from ``offsets``; ``scale`` is upper triangular, and 0 leaves a pair out. NEON: ``counted``
    flags the rows of positive weight.
    """

    codes: NDArray[np.int32]
    levels: NDArray[np.int64]
    offsets: NDArray[np.int64]
    shares: NDArray[np.float64]
    commonest: NDArray[np.int64]
    scale: NDArray[np.float64]
    counted: NDArray[np.bool_]


def pair_columns(codes, levels, *, weights=None, scale=None) -> PairColumns:
    """The coded columns with their weighted level shares; pairs that carry no interaction get scale 0.

    ``codes`` is ``(rows, columns)`` of integers from -1 (unseen) to ``levels[c] - 1``, and
    ``scale`` multiplies each pair's variance (its upper triangle is read; 1 when ``None``).
    Two columns equal up to the names of their levels make a pair that is wholly a one-column
    effect, and a column with a single level makes pairs that are zero; both are left out.
    Rows of zero weight take no part in the shares, in either test or in the choice of what a
    product reads together.
    """
    levels = _checked_levels(levels)
    codes = checked_codes(codes, levels)
    rows, width = codes.shape
    weights = _checked_weights(weights, rows)
    counted = weights > 0
    scale = _checked_scale(scale, width)
    offsets = np.concatenate(([0], np.cumsum(levels)))
    shares = np.zeros(offsets[-1])
    commonest = np.zeros(width, np.int64)
    alike: dict[bytes, list[int]] = {}
    for c in range(width):
        place = codes[:, c] + 1  # 0 is unseen
        mass = np.bincount(place, weights, levels[c] + 1)[1:]
        shares[offsets[c] : offsets[c + 1]] = mass / (mass.sum() or 1.0)
        counts = np.bincount(place[counted], minlength=levels[c] + 1)[1:]
        commonest[c] = counts.argmax()
        if np.count_nonzero(counts) < 2:
            scale[c] = scale[:, c] = 0.0
        copies = alike.setdefault(_partition(place[counted], levels[c]), [])
        scale[copies, c] = 0.0
        copies.append(c)
    return PairColumns(codes, levels, offsets, shares, commonest, scale, counted)


def used_columns(columns) -> NDArray[np.int64]:
    """The columns that are in some pair kept, ascending."""
    return np.flatnonzero((columns.scale > 0.0).any(axis=0) | (columns.scale > 0.0).any(axis=1))


def _checked_levels(levels) -> NDArray[np.int64]:
    levels = np.asarray(levels)
    if levels.ndim != 1 or not np.issubdtype(levels.dtype, np.integer) or (levels < 1).any():
        raise ValueError("NEON: levels must be a list of whole numbers from 1, one a column")
    return levels.astype(np.int64)


def checked_codes(codes, levels: NDArray[np.int64]) -> NDArray[np.int32]:
    """The codes as a column-ordered copy, refused unless each lies in -1 to its column's levels less 1."""
    codes = np.asarray(codes)
    if codes.ndim != 2 or not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("NEON: codes must be a two-dimensional array of integer level numbers")
    if codes.shape[1] != len(levels):
        raise ValueError(
            f"NEON: codes has {codes.shape[1]} columns and levels gives the number of levels of "
            f"{len(levels)} columns"
        )
    bad = np.flatnonzero((codes.min(0, initial=0) < -1) | (codes.max(0, initial=0) >= levels))
    if len(bad):
        column = codes[:, bad[0]]
        raise ValueError(
            f"NEON: column {bad[0]} has level numbers from {column.min()} to {column.max()}; they "
            f"must run from -1 (unseen) to {levels[bad[0]] - 1}, one less than its number of levels"
        )
    return np.array(codes, dtype=np.int32, order="F")  # read by column


def _checked_weights(weights, rows: int) -> NDArray[np.float64]:
    if weights is None:
        return np.ones(rows)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (rows,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError(f"NEON: weights must be {rows} finite numbers, one a row, none below zero")
    if not weights.any():
        raise ValueError("NEON: every row has weight zero")
    return weights


def _checked_scale(scale, width: int) -> NDArray[np.float64]:
    if scale is None:
        return np.triu(np.ones((width, width)), 1)
    scale = np.asarray(scale, dtype=np.float64)
    if scale.shape != (width, width) or not np.isfinite(scale).all() or (scale < 0).any():
        raise ValueError(
            f"NEON: scale must be a {width} by {width} array of finite numbers, none below zero"
        )
    return np.triu(scale, 1)


def _partition(place, levels: int) -> bytes:
    """A digest of how a column splits the rows: the same for columns equal up to their levels' names."""
    row = np.arange(len(place), dtype=np.int32)
    first = np.empty(levels + 1, np.int32)
    first[place[::-1]] = row[::-1]  # the last assignment to a repeated index stands
    first[0] = -1
    return blake2b(first[place], digest_size=16).digest()
