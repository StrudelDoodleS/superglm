"""Per-label squeezed rows carrying the weighted cross-products kept between updates.

A Gaussian identity-link fit reads the real rows of one label (a value of ``cluster=``, or all
rows when unset) only through the weighted sums ``T = sum_i w_i (1, b_i, z_i)' (1, b_i, z_i)``
of its ``q`` raw columns ``b`` and response less offset ``z``. ``squeeze`` replaces a label's
real rows by at most ``q + 2`` squeezed rows with the same ``T``; ``by_label``, ``pieces`` and
``summed`` compress batched inputs; ``level_rows`` recovers per-level curve rows; and
``SqueezedRows`` and ``joined`` store, combine, drop and window labels without subtraction so
rounding error never accumulates.

Not here: raw term columns (``model.raw_rows``), the squeezed-row design matrix
(``model.squeezed_design``) and update checks and fitting (``model.update_ops``).

Method: the upper-triangular factor of a QR decomposition reproduces the cross-products of the
rows it was formed from (Wood, Goude and Shaw, *JRSS C* 64, 2015). One Householder reflection
then spreads its first column evenly so every squeezed row has intercept ``1`` and equal
weight, with weights summing to the real rows' total. Synthetic rows matching a group's
sufficient sums yield the same mixed model (Limpoco, Faes and Hens, *Statistics in Medicine*
43, 2024).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Sequence
from dataclasses import dataclass, fields, replace

import numpy as np
import pandas as pd
import scipy.linalg
from numpy.typing import NDArray

# Rows whose raw columns are held at once while they are squeezed: about 20 MB of 40 columns.
ROWS_AT_ONCE = 65_536


def squeeze(
    rows: NDArray[np.float64], response: NDArray[np.float64], weights: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Replace ``rows``, ``response`` and positive ``weights`` by at most ``q + 2`` squeezed rows.

    Preserves ``sum_i weight_i * (1, row_i, response_i)' (1, row_i, response_i)`` for ``q =
    rows.shape[1]``; returns the inputs unchanged when ``len(rows) <= q + 2``.
    """
    most = rows.shape[1] + 2
    if len(rows) <= most:
        return rows, response, weights
    whole = np.column_stack([np.ones(len(rows)), rows, response])
    first = np.array(whole[0, 1:])
    same = np.all(whole[:, 1:] == first, axis=0)
    whole *= np.sqrt(weights)[:, None]
    factor = scipy.linalg.qr(whole, mode="r", overwrite_a=True, check_finite=False)[0][:most]
    even, w = _evened(factor)
    # Pin constant columns verbatim so rounding cannot turn a constant into apparent variation.
    even[:, same] = first[same]
    return even[:, :-1], even[:, -1], w


def _evened(factor: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reflect ``factor`` so every row has intercept ``1`` and equal weight, returning ``(r, w)``.

    Requires ``factor[1:, 0] == 0``; satisfies ``sum_i w_i (1, r_i)' (1, r_i) = factor' factor``.
    """
    most = len(factor)
    # The reflection that takes the first axis to the even direction (1, ..., 1) / sqrt(most).
    turn = np.full(most, 1.0 / np.sqrt(most))
    turn[0] += 1.0
    turn /= np.linalg.norm(turn)
    factor = factor - 2.0 * np.outer(turn, turn @ factor)
    first = factor[:, 0]
    return factor[:, 1:] / first[:, None], first**2


def level_rows(
    columns: NDArray[np.float64], weights: NDArray[np.float64], distinct: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Recover squeezed rows and weights matching the weighted sums of one level's real rows.

    ``columns`` holds a basis summing to ``1`` on the level's real rows and ``0`` on other levels,
    mixed across squeezed rows of all levels. ``distinct`` caps the level's distinct value count at
    ``3``: returns ``0`` rows when the level has only blanks, ``1`` or ``2`` rows when it takes one
    or two values, and a full-rank set otherwise.
    """
    if not distinct:
        return columns[:0], weights[:0]
    share = weights * columns.sum(axis=1)
    mass = float(share @ columns.sum(axis=1))
    middle = share @ columns / mass
    apart = np.sqrt(weights)[:, None] * (columns - np.outer(columns.sum(axis=1), middle))
    factor, order = scipy.linalg.qr(apart, mode="r", pivoting=True, check_finite=False)
    spread = np.zeros((min(len(factor), columns.shape[1]), columns.shape[1]))
    spread[:, order] = factor[: len(spread)]
    spread = spread[: distinct - 1] if distinct < 3 else spread
    factor = np.zeros((1 + len(spread), 1 + columns.shape[1]))
    factor[0, 0], factor[0, 1:], factor[1:, 1:] = 1.0, middle, spread / np.sqrt(mass)
    rows, w = _evened(factor)
    return rows, mass * w


@dataclass(frozen=True)
class SqueezedRows:
    """Per-label squeezed rows and real-row summaries retained between updates.

    ``basis``, ``response`` and ``weights`` store the squeezed rows concatenated in ``labels``
    order, with ``sizes`` giving each label's squeezed-row count; all remaining arrays are indexed
    by label. ``given`` holds each label's total real-row count followed by zero-weight row sums
    of the raw columns (used to count levels); ``counts`` counts positive-weight real rows.
    ``plain`` and ``heavy`` hold unweighted and weighted sums over positive-weight real rows of the
    raw and averaged columns; ``mass`` and ``logs`` sum their weights and log-weights. ``ends``
    holds ``(min, max)`` per tracked value column (``NaN`` when unobserved) and ``between`` flags
    whether any value fell strictly between them. ``changed`` flags any weight differing from ``1``
    (including ``0``) and ``shifted`` flags whether the label arrived with an offset.
    """

    labels: pd.Index
    basis: NDArray[np.float64]
    response: NDArray[np.float64]
    weights: NDArray[np.float64]
    sizes: NDArray[np.intp]
    given: NDArray[np.float64]
    counts: NDArray[np.intp]
    plain: NDArray[np.float64]
    heavy: NDArray[np.float64]
    mass: NDArray[np.float64]
    logs: NDArray[np.float64]
    ends: NDArray[np.float64]
    between: NDArray[np.bool_]
    changed: NDArray[np.bool_]
    shifted: NDArray[np.bool_]

    @property
    def label_of(self) -> NDArray[np.intp]:
        """Return the index into ``labels`` for each squeezed row."""
        return np.repeat(np.arange(len(self.labels)), self.sizes)

    def taken(self, kept: NDArray[np.intp]) -> SqueezedRows:
        """Return a subset containing the labels at positions ``kept``, in that order."""
        starts = np.cumsum(self.sizes) - self.sizes
        sizes = self.sizes[kept]
        rows = np.repeat(starts[kept] - (np.cumsum(sizes) - sizes), sizes) + np.arange(sizes.sum())
        found = {each.name: getattr(self, each.name)[kept] for each in fields(self)[4:]}
        return replace(
            self,
            labels=self.labels[kept],
            basis=self.basis[rows],
            response=self.response[rows],
            weights=self.weights[rows],
            **found,
        )

    def distinct(self, j: int) -> int:
        """Return the distinct-value count of tracked column ``j`` across labels, capped at 3."""
        ends = self.ends[:, j]
        values = np.unique(ends[~np.isnan(ends)])
        return 3 if self.between[:, j].any() else min(len(values), 3)

    def only(self, j: int) -> float | None:
        """Return the single value of tracked column ``j`` if it is constant, else ``None``."""
        return float(np.nanmin(self.ends[:, j])) if self.distinct(j) == 1 else None

    def joined(self, more: SqueezedRows) -> SqueezedRows:
        """Combine these labels with ``more`` in sorted order, re-squeezing any shared label."""
        return joined([self, more])

    def without(self, labels: pd.Index) -> SqueezedRows:
        """Return a copy omitting every label present in ``labels``."""
        return self.taken(np.flatnonzero(~self.labels.isin(labels)))

    def latest(self, last: int) -> SqueezedRows:
        """Return the newest ``last`` labels, or all labels if fewer than ``last`` are held."""
        return self.taken(np.arange(max(len(self.labels) - last, 0), len(self.labels)))


def joined(parts: Sequence[SqueezedRows]) -> SqueezedRows:
    """Merge ``parts`` in sorted label order, re-squeezing any label appearing more than once."""
    first, *rest = parts
    labels = first.labels.append([part.labels for part in rest])
    merged = {
        each.name: np.concatenate([getattr(part, each.name) for part in parts])
        for each in fields(first)[1:]
    }
    codes, found = pd.factorize(labels, sort=True)
    whole = SqueezedRows(labels, **merged).taken(np.argsort(codes, kind="stable"))
    return whole if len(found) == len(labels) else _merged(whole, np.sort(codes), pd.Index(found))


def _merged(whole: SqueezedRows, codes: NDArray, labels: pd.Index) -> SqueezedRows:
    """Collapse contiguous duplicate ``codes`` in ``whole`` into one entry per ``labels`` item."""
    starts = np.flatnonzero(np.diff(codes, prepend=-1))
    rows = np.repeat(codes, whole.sizes)
    basis, response, weights, sizes = by_label(whole.basis, whole.response, whole.weights, rows)
    summed = {
        name: np.add.reduceat(getattr(whole, name), starts, axis=0)
        for name in ("given", "counts", "plain", "heavy", "mass", "logs")
    }
    low = np.fmin.reduceat(whole.ends[:, :, 0], starts, axis=0)
    high = np.fmax.reduceat(whole.ends[:, :, 1], starts, axis=0)
    inner = (whole.ends > low[codes][:, :, None]) & (whole.ends < high[codes][:, :, None])
    return SqueezedRows(
        labels,
        basis,
        response,
        weights,
        sizes,
        **summed,
        ends=np.stack([low, high], axis=2),
        between=np.logical_or.reduceat(whole.between | inner.any(axis=2), starts, axis=0),
        changed=np.logical_or.reduceat(whole.changed, starts),
        shifted=np.logical_or.reduceat(whole.shifted, starts),
    )


def by_label(
    rows: NDArray, response: NDArray, weights: NDArray, codes: NDArray
) -> tuple[NDArray, NDArray, NDArray, NDArray[np.intp]]:
    """Squeeze ``rows``, ``response`` and ``weights`` per label, returning ``(..., sizes)``.

    ``codes`` must be contiguous ``0..k-1`` indices sorted in non-decreasing row order.
    """
    held = np.bincount(codes)
    sizes = np.minimum(held, rows.shape[1] + 2)
    few = (sizes == held)[codes]
    into, start = np.cumsum(sizes) - sizes, np.cumsum(held) - held
    found = np.empty((sizes.sum(), rows.shape[1])), np.empty(sizes.sum()), np.empty(sizes.sum())
    at = np.arange(len(rows)) - start[codes] + into[codes]
    for made, whole in zip(found, (rows, response, weights), strict=True):
        made[at[few]] = whole[few]
    for label in np.flatnonzero(sizes < held):
        its = slice(start[label], start[label] + held[label])
        there = slice(into[label], into[label] + sizes[label])
        found[0][there], found[1][there], found[2][there] = squeeze(
            rows[its], response[its], weights[its]
        )
    return *found, sizes


def pieces(codes: NDArray[np.intp]) -> Iterator[NDArray[np.intp]]:
    """Yield row-index chunks sorted by ``codes``, sized near ``ROWS_AT_ONCE``.

    Chunks break on label boundaries unless a single label exceeds ``ROWS_AT_ONCE``. Rows with
    code ``-1`` are excluded.
    """
    order = np.argsort(codes, kind="stable")[np.count_nonzero(codes < 0) :]
    ends = np.append(np.flatnonzero(np.diff(codes[order])) + 1, len(order))
    start = 0
    while start < len(order):
        whole = ends[(ends > start) & (ends <= start + ROWS_AT_ONCE)]
        stop = whole[-1] if len(whole) else min(start + ROWS_AT_ONCE, len(order))
        yield order[start:stop]
        start = stop


def summed(
    labels: Sequence[Hashable] | pd.Index,
    codes: NDArray[np.intp],
    basis: NDArray[np.float64],
    averaged: NDArray[np.float64],
    singles: NDArray[np.float64],
    response: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> SqueezedRows:
    """Build ``SqueezedRows`` from positive-weight real rows sorted by ``codes`` into ``labels``.

    ``singles`` supplies the columns whose value range is tracked in ``SqueezedRows.ends``.
    """
    present, own = np.unique(codes, return_inverse=True)
    starts = np.flatnonzero(np.diff(own, prepend=-1))
    columns = np.column_stack([basis, averaged])
    low, high = (each.reduceat(singles, starts, axis=0) for each in (np.fmin, np.fmax))
    inner = (singles > low[own]) & (singles < high[own])
    squeezed, z, w, sizes = by_label(basis, response, weights, own)
    counts = np.bincount(own)
    return SqueezedRows(
        labels=pd.Index(labels)[present],
        basis=squeezed,
        response=z,
        weights=w,
        sizes=sizes,
        given=np.column_stack([counts, np.zeros((len(counts), basis.shape[1]))]),
        counts=counts,
        plain=np.add.reduceat(columns, starts, axis=0),
        heavy=np.add.reduceat(weights[:, None] * columns, starts, axis=0),
        mass=np.add.reduceat(weights, starts),
        logs=np.add.reduceat(np.log(weights), starts),
        ends=np.stack([low, high], axis=2),
        between=np.logical_or.reduceat(inner, starts, axis=0),
        changed=np.logical_or.reduceat(weights != 1.0, starts),
        shifted=np.zeros(len(present), dtype=bool),
    )
