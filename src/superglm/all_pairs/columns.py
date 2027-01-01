"""Coded columns of an all-pairs term: level shares, commonest levels and kept pairs.

:func:`pair_columns` validates integer level codes and returns a :class:`PairColumns`. Each kept
pair ``(a, b)`` of columns contributes a table of features: ``sqrt(scale[a, b])`` times the
row-wise product of their two centred level indicators, where ``scale[a, b]`` is the *strength*
(prior variance multiplier) of that pair.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PairColumns:
    """Coded columns of an all-pairs term with centring shares and pair strengths.

    Code ``-1`` marks an unseen level and contributes zero to every pair involving that column.
    ``shares`` stores each column's weighted level shares consecutively from ``offsets``.
    ``commonest`` holds one level code per column: the most frequent seen level on positive-weight
    rows. ``scale`` is strictly upper triangular, holding each pair's strength (variance
    multiplier), with ``0`` omitting a pair. ``counted`` flags the positive-weight rows.
    """

    codes: NDArray[np.int32]
    levels: NDArray[np.int64]
    offsets: NDArray[np.int64]
    shares: NDArray[np.float64]
    commonest: NDArray[np.int64]
    scale: NDArray[np.float64]
    counted: NDArray[np.bool_]


def pair_columns(codes, levels, *, weights=None, scale=None) -> PairColumns:
    """Validate coded columns and compute weighted level shares and kept pair strengths.

    ``codes`` has shape ``(rows, columns)`` with integer codes in ``-1`` (unseen) to
    ``levels[c] - 1``. ``weights`` are non-negative precision weights (default ones). ``scale``
    sets each pair's strength (prior variance multiplier; strictly upper triangle read, ones when
    ``None``). Pairs of columns that induce the same partition of positive-weight rows, and all
    pairs of any column with fewer than two seen levels on those rows, receive strength ``0``.
    Zero-weight rows take no part in shares, level counts, partition checks or bundle selection.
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
    """Return original column indices belonging to at least one kept pair, ascending."""
    return np.flatnonzero((columns.scale > 0.0).any(axis=0) | (columns.scale > 0.0).any(axis=1))


def _checked_levels(levels) -> NDArray[np.int64]:
    levels = np.asarray(levels)
    if levels.ndim != 1 or not np.issubdtype(levels.dtype, np.integer) or (levels < 1).any():
        raise ValueError(
            "levels must be a 1D integer array of positive counts, one per column. "
            "Pass one integer >= 1 for each column."
        )
    return levels.astype(np.int64)


def checked_codes(codes, levels: NDArray[np.int64]) -> NDArray[np.int32]:
    """Return ``codes`` as a Fortran-ordered ``int32`` copy after checking shape and level range."""
    codes = np.asarray(codes)
    if codes.ndim != 2 or not np.issubdtype(codes.dtype, np.integer):
        raise ValueError(
            "codes must be a 2D integer array of level codes. "
            "Pass an integer array of shape (rows, columns)."
        )
    if codes.shape[1] != len(levels):
        raise ValueError(
            f"codes has {codes.shape[1]} columns, but levels gives counts for {len(levels)} "
            "columns. Pass one level count per column of codes."
        )
    bad = np.flatnonzero((codes.min(0, initial=0) < -1) | (codes.max(0, initial=0) >= levels))
    if len(bad):
        column = codes[:, bad[0]]
        raise ValueError(
            f"Column {bad[0]} of codes has level codes from {column.min()} to {column.max()}. "
            f"Codes must lie between -1 (unseen) and {levels[bad[0]] - 1}."
        )
    return np.array(codes, dtype=np.int32, order="F")  # read by column


def _checked_weights(weights, rows: int) -> NDArray[np.float64]:
    if weights is None:
        return np.ones(rows)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (rows,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError(
            f"weights must be a 1D array of {rows} finite non-negative numbers, one per row."
        )
    if not weights.any():
        raise ValueError("weights must include at least one positive weight; every row is zero.")
    return weights


def _checked_scale(scale, width: int) -> NDArray[np.float64]:
    if scale is None:
        return np.triu(np.ones((width, width)), 1)
    scale = np.asarray(scale, dtype=np.float64)
    if scale.shape != (width, width) or not np.isfinite(scale).all() or (scale < 0).any():
        raise ValueError(
            f"scale must be a {width} by {width} array of finite non-negative pair strengths."
        )
    return np.triu(scale, 1)


def _partition(place, levels: int) -> bytes:
    """Return a digest of how a column partitions its rows, invariant to renaming seen levels."""
    row = np.arange(len(place), dtype=np.int32)
    first = np.empty(levels + 1, np.int32)
    first[place[::-1]] = row[::-1]  # the last assignment to a repeated index stands
    first[0] = -1
    return blake2b(first[place], digest_size=16).digest()
