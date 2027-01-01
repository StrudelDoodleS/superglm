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
    offsets = np.concatenate(([0], np.cumsum(levels)))
    shares = np.zeros(offsets[-1])
    commonest = np.zeros(width, np.int64)
    constant = np.zeros(width, bool)
    for c in range(width):
        column, own = codes[:, c], weights
        seen = counted & (column >= 0)
        if not seen.all():
            column, own = column[seen], own[seen]
        mass = np.bincount(column, weights=own, minlength=levels[c])
        if len(column):
            shares[offsets[c] : offsets[c + 1]] = mass / mass.sum()
        counts = np.bincount(column, minlength=levels[c])
        commonest[c] = counts.argmax()
        constant[c] = np.count_nonzero(counts) < 2
    scale = _checked_scale(scale, width)
    scale[constant] = scale[:, constant] = 0.0
    _leave_out_copies(codes if counted.all() else codes[counted], levels, scale)
    columns = PairColumns(codes, levels, offsets, shares, commonest, scale, counted)
    for array in vars(columns).values():
        array.flags.writeable = False
    return columns


def _checked_levels(levels) -> NDArray[np.int64]:
    levels = np.asarray(levels)
    whole = levels.size == 0 or np.issubdtype(levels.dtype, np.integer)
    if levels.ndim != 1 or not whole or (levels < 1).any():
        raise ValueError("NEON: levels must be a list of whole numbers from 1, one a column")
    return levels.astype(np.int64)


def checked_codes(codes, levels: NDArray[np.int64]) -> NDArray[np.int32]:
    """The codes as a column-ordered copy, refused unless each lies in -1 to its column's levels less 1."""
    codes = np.asarray(codes)
    if codes.ndim != 2 or not (codes.size == 0 or np.issubdtype(codes.dtype, np.integer)):
        raise ValueError("NEON: codes must be a two-dimensional array of integer level numbers")
    if codes.shape[1] != len(levels):
        raise ValueError(
            f"NEON: codes has {codes.shape[1]} columns and levels gives the number of levels of "
            f"{len(levels)} columns"
        )
    wide = codes.size and (codes.min() < -1 or codes.max() > np.iinfo(np.int32).max)
    codes = np.array(codes, dtype=np.int64 if wide else np.int32, order="F")  # read by column
    for c in range(codes.shape[1] if len(codes) else 0):
        low, high = codes[:, c].min(), codes[:, c].max()
        if low < -1 or high >= levels[c]:
            raise ValueError(
                f"NEON: column {c} has level numbers from {low} to {high}; they must run from "
                f"-1 (unseen) to {levels[c] - 1}, one less than its number of levels"
            )
    return codes.astype(np.int32, copy=False)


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


def _leave_out_copies(codes, levels, scale) -> None:
    """Set ``scale`` to 0 in place for pairs of columns equal up to the names of their levels."""
    alike: dict[bytes, list[int]] = {}
    for c in range(codes.shape[1]):
        renamed = _by_first_row(codes[:, c], levels[c])
        same = alike.setdefault(blake2b(renamed, digest_size=16).digest(), [])
        for other in same:
            if np.array_equal(renamed, _by_first_row(codes[:, other], levels[other])):
                scale[other, c] = 0.0
        same.append(c)


def _by_first_row(column, levels: int) -> NDArray[np.int32]:
    """The column with each level renamed to the row it first appears in, so copies become equal."""
    row = np.arange(len(column), dtype=np.int32)
    first = np.empty(levels + 1, np.int32)
    first[column[::-1]] = row[::-1]  # the last assignment to a repeated index stands
    first[-1] = -1
    return first[column]
