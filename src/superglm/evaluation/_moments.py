"""Weighted means of per-row score differences and their robust covariance.

A weighted mean ``D = sum v d / sum v`` is the intercept of the weighted least-squares
regression of ``d`` on a constant with weights ``v``, so its variance is the sandwich of that
regression. Without clusters it is HC1 (MacKinnon and White 1985): ``N / (N - 1)`` times
``sum v_i^2 (d_i - D)^2 / (sum v)^2``, with ``N`` the rows counted with their frequency weights
(a row of frequency weight ``m`` is ``m`` identical rows, so its term is ``v^2 / m``). With
clusters it is CV1 (MacKinnon, Nielsen and Webb 2022, arXiv 2205.03285, eq. 8 and section 4.2;
Cameron and Miller 2015, *J. Hum. Resour.* 50(2)): ``G / (G - 1)`` times ``sum_g S_g^2 / (sum v)^2``
with ``S_g = sum_{i in g} v_i (d_i - D)``, read against ``t`` on ``G - 1`` degrees of freedom.
A row of weight zero is not counted in ``N``, and a cluster of such rows not in ``G``.
For a vector of differences (one per Murphy cut-off) the same sandwich is a covariance matrix.

Rows are read in blocks that never split a cluster, so a long book never forms one dense
rows-by-cut-offs matrix.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

#: Row blocks hold about this many (row, column) cells.
_BLOCK_CELLS = 4_000_000

#: ``block(rows)`` returns the differences of those rows (rows by columns) and optional extra
#: columns whose weighted means are wanted but not their covariance.
BlockValues = Callable[[NDArray[np.intp]], tuple[NDArray[np.float64], NDArray[np.float64] | None]]


@dataclass(frozen=True)
class Moments:
    """Weighted means, their covariance, and what the covariance was counted over."""

    mean: NDArray[np.float64]
    covariance: NDArray[np.float64]
    extra: NDArray[np.float64] | None
    n_rows: int
    groups: int | None
    df: int


class PairedUnits:
    """The rows' weights, frequency masses and clusters, sorted so no block splits a cluster."""

    def __init__(
        self,
        weight: NDArray[np.float64],
        mass: NDArray[np.float64],
        clusters: NDArray | None = None,
    ) -> None:
        self.weight = np.asarray(weight, dtype=np.float64)
        self.mass = np.asarray(mass, dtype=np.float64)
        self.total = float(np.sum(self.weight))
        # A row of weight zero is no row: it adds nothing to a mean, a count or a cluster.
        live = self.weight > 0.0
        self.n_rows = int(round(float(np.sum(self.mass[live]))))
        # Each row's term of the HC1 sum is ``v^2 / m``; a row of weight zero has none.
        self.scale = np.divide(
            self.weight,
            np.sqrt(np.where(live, self.mass, 1.0)),
            where=live,
            out=np.zeros(len(live)),
        )
        n = len(self.weight)
        if clusters is None:
            self.order = np.arange(n, dtype=np.intp)
            self.unit_starts = self.order
            self.groups = None
            self.factor = self.n_rows / (self.n_rows - 1) if self.n_rows > 1 else np.nan
            self.df = self.n_rows - 1
        else:
            _, codes = np.unique(np.asarray(clusters), return_inverse=True)
            self.order = np.argsort(codes, kind="stable").astype(np.intp)
            sorted_codes = codes[self.order]
            self.unit_starts = np.flatnonzero(
                np.concatenate(([True], sorted_codes[1:] != sorted_codes[:-1]))
            ).astype(np.intp)
            self.groups = len(np.unique(codes[live]))
            self.factor = self.groups / (self.groups - 1) if self.groups > 1 else np.nan
            self.df = self.groups - 1

    def _bounds(self, columns: int) -> NDArray[np.intp]:
        """Block edges in sorted row order, each at a unit start."""
        n = len(self.order)
        per_block = max(1, _BLOCK_CELLS // max(columns, 1))
        targets = np.arange(per_block, n, per_block)
        starts = np.append(self.unit_starts, n)
        edges = starts[np.searchsorted(starts, targets)]
        return np.unique(np.concatenate(([0], np.asarray(edges, dtype=np.intp), [n])))

    def moments(self, block: BlockValues, columns: int) -> Moments:
        """Two passes over the blocks: the weighted means, then the sandwich about them."""
        bounds = self._bounds(columns)
        spans = list(zip(bounds[:-1], bounds[1:], strict=True))
        total = np.zeros(columns, dtype=np.float64)
        extra_total = None
        for start, stop in spans:
            rows = self.order[start:stop]
            values, extra = block(rows)
            total += self.weight[rows] @ values
            if extra is not None:
                part = self.weight[rows] @ extra
                extra_total = part if extra_total is None else extra_total + part
        mean = total / self.total
        covariance = np.zeros((columns, columns), dtype=np.float64)
        for start, stop in spans:
            rows = self.order[start:stop]
            values, _ = block(rows)
            centred = values - mean
            if self.groups is None:
                scores = self.scale[rows][:, None] * centred
            else:
                local = (
                    self.unit_starts[(self.unit_starts >= start) & (self.unit_starts < stop)]
                    - start
                )
                scores = np.add.reduceat(self.weight[rows][:, None] * centred, local, axis=0)
            covariance += scores.T @ scores
        covariance *= self.factor / (self.total * self.total)
        return Moments(
            mean=mean,
            covariance=covariance,
            extra=None if extra_total is None else extra_total / self.total,
            n_rows=self.n_rows,
            groups=self.groups,
            df=self.df,
        )

    def moments_once(self, block: BlockValues, columns: int) -> Moments:
        """:meth:`moments` in one pass over the blocks, for blocks that cost more to form than
        to sum: each block's sandwich is taken about its own centre, and the blocks are merged
        about the overall mean (Chan, Golub and LeVeque 1983, *Amer. Statist.* 37(3); weighted,
        Schubert and Gertz 2018, SSDBM). The means are summed as :meth:`moments` sums them."""
        bounds = self._bounds(columns)
        total = np.zeros(columns, dtype=np.float64)
        extra_total = None
        covariance = np.zeros((columns, columns), dtype=np.float64)
        centres = []
        for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
            rows = self.order[start:stop]
            values, extra = block(rows)
            total += self.weight[rows] @ values
            if extra is not None:
                part = self.weight[rows] @ extra
                extra_total = part if extra_total is None else extra_total + part
            # A row's (or cluster's) term of the sandwich is ``z - f D``: ``z = f d`` and
            # ``f = v / sqrt(m)`` for a row, ``z = sum v d`` and ``f = sum v`` for a cluster.
            if self.groups is None:
                f = self.scale[rows]
                z = f[:, None] * values
            else:
                local = (
                    self.unit_starts[(self.unit_starts >= start) & (self.unit_starts < stop)]
                    - start
                )
                f = np.add.reduceat(self.weight[rows], local)
                z = np.add.reduceat(self.weight[rows][:, None] * values, local, axis=0)
            mass = float(f @ f)
            if mass == 0.0:
                continue
            # About ``c = sum f z / sum f^2`` the terms ``z - f c`` sum to zero against ``f``,
            # so the sandwich about ``D`` is theirs plus ``sum f^2 (c - D)(c - D)^T``.
            centre = (f @ z) / mass
            centred = z - f[:, None] * centre
            covariance += centred.T @ centred
            centres.append((mass, centre))
        mean = total / self.total
        for mass, centre in centres:
            gap = centre - mean
            covariance += mass * np.outer(gap, gap)
        covariance *= self.factor / (self.total * self.total)
        return Moments(
            mean=mean,
            covariance=covariance,
            extra=None if extra_total is None else extra_total / self.total,
            n_rows=self.n_rows,
            groups=self.groups,
            df=self.df,
        )


def one_pass_moments(
    units: PairedUnits, block: BlockValues, columns: int, *, width: int | None = None
) -> Moments:
    """:meth:`PairedUnits.moments` in one pass over the blocks, for blocks that cost more to
    form than to sum.

    Each block's sandwich is taken about its own centre and the blocks are merged about the
    overall mean ``D`` (Chan, Golub and LeVeque 1983, *Amer. Statist.* 37(3); weighted,
    Schubert and Gertz 2018, SSDBM): a unit's term (a row's ``f d`` with ``f = v / sqrt(m)``, or
    a cluster's ``sum v d`` with ``f = sum v``) is ``z - f D``, and about the block's centre
    ``c = sum f z / sum f^2`` the terms ``z - f c`` sum to zero against ``f``, so the block adds
    ``sum (z - f c)(z - f c)' + sum f^2 (c - D)(c - D)'``. Every difference is first shifted by
    the first row's (Chan et al.'s shifted data), so a column no row moves along is exactly 0
    and has no standard error. ``columns`` is the width of the differences; ``width``, by
    default the same, is the cells a block holds per row, which sizes the blocks.
    """
    bounds = units._bounds(columns if width is None else width)
    total = np.zeros(columns, dtype=np.float64)
    covariance = np.zeros((columns, columns), dtype=np.float64)
    extra_total = None
    shift: NDArray[np.float64] | None = None
    masses, centres = [], []
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        rows = units.order[start:stop]
        values, extra = block(rows)
        weight = units.weight[rows]
        if extra is not None:
            part = weight @ extra
            extra_total = part if extra_total is None else extra_total + part
        if shift is None:
            shift = np.array(values[0], dtype=np.float64)
        shifted = values - shift
        total += weight @ shifted
        if units.groups is None:
            f = weight / np.sqrt(units.mass[rows])
            z = shifted
            z *= f[:, None]
        else:
            local = units.unit_starts[(units.unit_starts >= start) & (units.unit_starts < stop)]
            f = np.add.reduceat(weight, local - start)
            z = np.add.reduceat(weight[:, None] * shifted, local - start, axis=0)
        mass = float(f @ f)
        if mass == 0.0:
            continue
        centre = (f @ z) / mass
        z -= f[:, None] * centre
        covariance += z.T @ z
        masses.append(mass)
        centres.append(centre)
    mean = total / units.total
    if centres:
        gaps = np.asarray(centres) - mean
        covariance += gaps.T @ (np.asarray(masses)[:, None] * gaps)
    covariance *= units.factor / (units.total * units.total)
    return Moments(
        mean=mean if shift is None else shift + mean,
        covariance=covariance,
        extra=None if extra_total is None else extra_total / units.total,
        n_rows=units.n_rows,
        groups=units.groups,
        df=units.df,
    )


def paired_summary(differences: NDArray[np.float64], units: PairedUnits) -> dict[str, Any]:
    """Mean difference per unit of weight, its HC1 or CV1 standard error, ``t``, df and p.

    A difference every counted row shares is that difference, with standard error 0 and
    ``t`` undefined, as the complete comparison of two laws reads it: a weighted mean
    rounded away from it would give a spread no row has. One row or one cluster gives no
    standard error at all.
    """
    import scipy.spatial
    from scipy import stats

    values = np.asarray(differences, dtype=np.float64)
    counted = values[units.weight > 0.0]
    if np.isfinite(units.factor) and np.all(counted == counted[0]):
        return {
            "mean_diff": float(counted[0]),
            "se": 0.0,
            "t": float("nan"),
            "n": units.n_rows,
            "df": units.df,
            "p": None,
        }
    result = units.moments(lambda rows: (values[rows][:, None], None), 1)
    mean = float(result.mean[0])
    se = float(np.sqrt(result.covariance[0, 0]))
    t = mean / se if se > 0.0 else float("nan")
    p = float(2.0 * stats.t.sf(abs(t), result.df)) if np.isfinite(t) and result.df > 0 else None
    return {"mean_diff": mean, "se": se, "t": t, "n": result.n_rows, "df": result.df, "p": p}


def tail_shape(values: NDArray[np.float64], copies: NDArray[np.float64]) -> float | None:
    """Hill's (1975, *Ann. Statist.* 3(5)) estimate of the tail shape of ``|values|`` from its
    top ``sqrt(n)``.

    Read on each row's weighted contribution ``w (d - D)`` (or one observation's contribution
    counted ``copies`` times under frequency weights).
    A shape of 1/2 or more means a variance that may not be finite, where a paired ``t`` and
    its bands are unreliable (Frederiksen, Matsui and Pedersen 2026, arXiv 2605.16866).
    ``None`` with fewer than 100 nonzero values.
    """
    magnitude = np.abs(np.asarray(values, dtype=np.float64))
    order = np.argsort(-magnitude)
    order = order[magnitude[order] > 0.0]
    magnitude, reached = magnitude[order], np.cumsum(copies[order])
    if not len(order) or reached[-1] < 100:
        return None
    k = int(np.sqrt(reached[-1]))
    last = int(np.searchsorted(reached, k + 1))  # the row holding the (k + 1)-st largest
    counted = np.diff(np.minimum(reached[: last + 1], k), prepend=0.0)
    return float(counted @ np.log(magnitude[: last + 1] / magnitude[last]) / k)


__all__ = ["Moments", "PairedUnits", "one_pass_moments", "paired_summary", "tail_shape"]
