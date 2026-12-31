"""NEON: The rows of each label squeezed into a few rows with the same sums, kept between updates.

A Gaussian fit with the identity link reads the rows of one label (of the ``cluster=`` column, or
all rows without one) only through the weighted sums ``T = sum_i w_i (1, b_i, z_i)' (1, b_i, z_i)``
of its raw columns ``b`` and response less offset ``z``. ``squeeze`` replaces them by at most
``q + 2`` rows with the same ``T``. ``SqueezedRows`` holds every label's rows, how many real rows
they stand for and the averages terms are centred on, and joins, drops and replaces labels.
Nothing is ever subtracted, so rounding does not build up.

Not here: which columns a term has (``model.raw_rows``), the design made from these rows
(``model.squeezed_design``) and the checks and the fit (``model.update_ops``).

Method: the triangular factor of a QR stands for the rows it came from (Wood, Goude and Shaw,
JRSS C 64, 2015). One reflection then spreads its first column evenly, so that every new row has
an intercept of one and the same weight and the weights still add up to the real ones. Rows made
up to share a group's sums give the same mixed model (Limpoco, Faes and Hens, Statistics in
Medicine 43, 2024).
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
    """NEON: Return at most ``rows.shape[1] + 2`` rows with the same sums, or the given rows if fewer.

    The sums are those of ``weight * (1, row, response)' (1, row, response)``. The weights are
    positive.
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
    # NEON: A fit tells a column of one value from the intercept only while it is exactly constant.
    even[:, same] = first[same]
    return even[:, :-1], even[:, -1], w


def _evened(factor: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """NEON: Return rows ``r`` and one weight ``w`` with ``factor``'s sums ``sum w (1, r)' (1, r)``.

    ``factor`` is zero below the first entry of its first column.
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
    """NEON: Return a few rows, and their weights, with the sums of the real rows of one level.

    ``columns`` is a basis that adds up to one on the level's rows and is zero on all others, held
    on squeezed rows of all levels. ``distinct`` counts the values the level's rows are at, any
    number above two as three: rows at one or two values are given back as one or two, and none
    where the level has only blanks.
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
    """NEON: Each label's squeezed rows and what they stand for; every array but ``basis`` is a label's.

    ``basis``, ``response`` and ``weights`` hold the squeezed rows, label after label, and
    ``sizes`` how many each label has. ``given`` counts the real rows, and then those of weight zero
    at each raw column that marks a level; ``counts`` counts those with a positive weight. ``plain`` and ``heavy`` are sums over the latter of the raw and the averaged
    columns, unweighted and weighted. ``mass`` and ``logs`` sum the weights and their logarithms. ``ends`` holds the lowest and
    the highest value of each column whose values are counted, blank where no row counts, and
    ``between`` whether a value lies between them. ``changed`` says whether a weight differs from
    one, a weight of zero included, and ``shifted`` whether the rows came with an offset.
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
        """NEON: Return the position in ``labels`` of each squeezed row's label."""
        return np.repeat(np.arange(len(self.labels)), self.sizes)

    def taken(self, kept: NDArray[np.intp]) -> SqueezedRows:
        """NEON: Return the labels at positions ``kept``, in that order."""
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
        """NEON: Return how many values column ``j`` of ``ends`` takes, any number above two as 3."""
        ends = self.ends[:, j]
        values = np.unique(ends[~np.isnan(ends)])
        return 3 if self.between[:, j].any() else min(len(values), 3)

    def only(self, j: int) -> float | None:
        """NEON: Return the value of column ``j`` of ``ends`` if it takes a single one."""
        return float(np.nanmin(self.ends[:, j])) if self.distinct(j) == 1 else None

    def joined(self, more: SqueezedRows) -> SqueezedRows:
        """NEON: Return these labels and ``more``, in order; a label in both keeps all its rows."""
        return joined([self, more])

    def without(self, labels: pd.Index) -> SqueezedRows:
        """NEON: Return the labels that are not in ``labels``."""
        return self.taken(np.flatnonzero(~self.labels.isin(labels)))

    def latest(self, last: int) -> SqueezedRows:
        """NEON: Return the ``last`` labels, or all of them if there are fewer."""
        return self.taken(np.arange(max(len(self.labels) - last, 0), len(self.labels)))


def joined(parts: Sequence[SqueezedRows]) -> SqueezedRows:
    """NEON: Return every label of ``parts`` in sorted order; rows of one label are squeezed together."""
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
    """NEON: Return ``whole`` with neighbouring entries of one label (equal ``codes``) made one."""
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
    """NEON: Return the rows with those of each label squeezed, and how many each label has left.

    ``codes`` numbers the labels from zero without a gap, in row order.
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
    """NEON: Yield the positions of the rows, sorted by label, in pieces of ``ROWS_AT_ONCE`` or so.

    A piece ends with a label unless the label alone has more rows. A row of code -1 is left out.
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
    """NEON: Return rows of positive weight, sorted by label (``codes`` into ``labels``), squeezed.

    ``singles`` holds the columns whose values are counted (``SqueezedRows.ends``).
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
