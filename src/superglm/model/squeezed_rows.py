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
    whole = np.sqrt(weights)[:, None] * np.column_stack([np.ones(len(rows)), rows, response])
    factor = scipy.linalg.qr(whole, mode="r", overwrite_a=True, check_finite=False)[0][:most]
    # The reflection that takes the first axis to the even direction (1, ..., 1) / sqrt(most).
    turn = np.full(most, -1.0 / np.sqrt(most))
    turn[0] += 1.0
    turn /= np.linalg.norm(turn)
    factor = factor - 2.0 * np.outer(turn, turn @ factor)
    first = factor[:, 0]
    return factor[:, 1:-1] / first[:, None], factor[:, -1] / first, first**2


@dataclass(frozen=True)
class SqueezedRows:
    """NEON: Each label's squeezed rows and what they stand for; every array but ``basis`` is a label's.

    ``basis``, ``response`` and ``weights`` hold the squeezed rows, label after label, and
    ``sizes`` how many each label has. ``given`` counts the real rows and ``counts`` those with a
    positive weight. ``plain`` and ``heavy`` are sums over the latter of the raw and the averaged
    columns, unweighted and weighted. ``logs`` sums the log weights. ``ends`` holds, for each
    column a prediction reads as a two-valued number, its lowest and highest value, and ``between``
    whether a value lies between them. ``changed`` says whether a weight differs from one.
    """

    labels: pd.Index
    basis: NDArray[np.float64]
    response: NDArray[np.float64]
    weights: NDArray[np.float64]
    sizes: NDArray[np.intp]
    given: NDArray[np.intp]
    counts: NDArray[np.intp]
    plain: NDArray[np.float64]
    heavy: NDArray[np.float64]
    logs: NDArray[np.float64]
    ends: NDArray[np.float64]
    between: NDArray[np.bool_]
    changed: NDArray[np.bool_]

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
        for name in ("given", "counts", "plain", "heavy", "logs")
    }
    low = np.minimum.reduceat(whole.ends[:, :, 0], starts, axis=0)
    high = np.maximum.reduceat(whole.ends[:, :, 1], starts, axis=0)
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

    ``singles`` holds the columns whose two-valued ones are told apart (``SqueezedRows.ends``).
    """
    present, own = np.unique(codes, return_inverse=True)
    starts = np.flatnonzero(np.diff(own, prepend=-1))
    columns = np.column_stack([basis, averaged])
    low, high = (each.reduceat(singles, starts, axis=0) for each in (np.minimum, np.maximum))
    inner = (singles > low[own]) & (singles < high[own])
    squeezed, z, w, sizes = by_label(basis, response, weights, own)
    counts = np.bincount(own)
    return SqueezedRows(
        labels=pd.Index(labels)[present],
        basis=squeezed,
        response=z,
        weights=w,
        sizes=sizes,
        given=counts,
        counts=counts,
        plain=np.add.reduceat(columns, starts, axis=0),
        heavy=np.add.reduceat(weights[:, None] * columns, starts, axis=0),
        logs=np.add.reduceat(np.log(weights), starts),
        ends=np.stack([low, high], axis=2),
        between=np.logical_or.reduceat(inner, starts, axis=0),
        changed=np.logical_or.reduceat(weights != 1.0, starts),
    )
