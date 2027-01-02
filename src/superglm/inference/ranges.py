"""Group ranges for ``report()`` that hold together across every listed group.

``Ranges.averages`` and ``Ranges.shares`` split ``level`` (default 5%) evenly across groups,
reading uncertainty from how the rows vary rather than the model's assumed law. On rows like
these, all ranges of a call aim to hold together at ``1 - level`` only when ``cluster`` names
which rows belong together (or rows are unrelated); groups with too little data get no range.

Method: Bell–McCaffrey / Pustejovsky–Tipton (2018) and Pan–Wall (2002) degrees of freedom,
Fay–Feuer (1997) gamma ends, and Korn–Graubard (1998) / Kish (1965) Clopper–Pearson ends.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import scipy.linalg  # noqa: F401  Before scipy.special (test_import_compat.py).
import scipy.spatial  # noqa: F401  Before scipy.stats.
from numpy.typing import NDArray
from scipy import special, stats

#: Found, low end and high end, one value per group.
type Found = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]

#: Below 4 degrees of freedom the t law no longer describes an estimated error (Tipton 2015).
#: Less a rounding: five equal rows have exactly 4, which sums to 4 or just under.
_LEAST_FREEDOM = 4.0 - 1e-9
#: From this gamma shape SciPy's ``gammaincinv`` loses its tail, and the t limits differ by 1e-4.
_LARGE = 1e8


class Ranges:
    """Group layout and cluster labels for ``report()``'s averages and shares ranges.

    ``codes`` are 0-based group codes per cut (``shares()`` needs all rows first); ``cluster`` is
    ``None`` if rows are unrelated. Each row stands for ``copies`` equal rows written out.
    """

    def __init__(
        self,
        codes: Sequence[NDArray],
        cluster: NDArray | None = None,
        copies: NDArray | None = None,
        level: float = 0.05,
    ) -> None:
        self.codes = [np.asarray(code, dtype=np.int64) for code in codes]
        alone, ones = cluster is None, np.ones(len(self.codes[0]))
        self.copies = ones if copies is None else np.asarray(copies, dtype=np.float64)
        self.times = self.copies if alone else ones  # Weight per cell: copies alone, 1 per cluster.
        self.cluster = np.asarray(np.arange(len(ones)) if alone else cluster, dtype=np.int64)
        self.clusters, self.level = int(self.cluster.max()) + 1, level
        self.related = not alone and self.clusters < self.copies.sum()
        self.rows = self.total(self.copies)
        self.sharing = len(self.rows)  # Groups that split ``level`` in the latest averages().

    def total(self, values: NDArray) -> NDArray[np.float64]:
        """Return the sum of ``values`` in every group."""
        return np.concatenate([np.bincount(code, values) for code in self.codes])

    def _cells(self) -> Iterator[tuple[NDArray, NDArray, NDArray]]:
        """Yield ``(group_code, cell_code, cell_group)`` per cut, one cell per cluster-in-group."""
        for code in self.codes:
            if self.clusters == len(code):
                yield code, self.cluster, code[np.argsort(self.cluster)]
                continue
            width = int(code.max()) + 1
            cells, cell = np.unique(self.cluster * width + code, return_inverse=True)
            yield code, cell, cells % width

    def averages(self, actual: NDArray, expected: NDArray, *, never_below_zero: bool) -> Found:
        """Return ``(ratio, low, high)`` of ``actual / expected`` per group; ``NaN`` means no range.

        Inputs are totals over each row's copies; ``never_below_zero=True`` uses gamma ends.
        """
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            parts = [self._average(*cells, actual, expected) for cells in self._cells()]
            ratio, error, freedom, known = (np.concatenate(part) for part in zip(*parts))
            self.sharing = int(known.sum())
            tail = self.level / (2 * max(self.sharing, 1))
            t = stats.t.isf(tail, np.maximum(freedom, 1.0))
            if never_below_zero:
                # A gamma law with the ratio's mean and variance, read from both sides.
                worth = (ratio / error) ** 2
                factor = special.gammaincinv(worth, stats.norm.sf(t)) / worth
                plain, step = worth > _LARGE, t * error
                low = np.where(plain, ratio - step, ratio * factor)
                high = np.where(plain, ratio + step, ratio / factor)
            else:
                low, high = ratio - t * error, ratio + t * error
            known &= np.isfinite(high)
        return ratio, np.where(known, low, np.nan), np.where(known, high, np.nan)

    def _average(
        self, code: NDArray, cell: NDArray, of: NDArray, actual: NDArray, expected: NDArray
    ) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        """Return one cut's ratios, standard errors, degrees of freedom and usable-range mask."""
        total, times = np.bincount(code, expected), self.times[: len(of)]
        ratio = np.bincount(code, actual) / total
        share = np.bincount(cell, expected) / total[of] / times
        # Clip share at 1/2: past it, degrees of freedom fall below _LEAST_FREEDOM anyway.
        free = 1.0 / (1.0 - np.minimum(share, 0.5))
        miss = np.bincount(cell, actual - ratio[code] * expected) / times
        size = len(total)

        def add(values: NDArray) -> NDArray:
            return np.bincount(of, times * values, size)

        variance = add(free * miss**2)
        shared = add(share**2) + add(free * share**2) ** 2 - add(free**2 * share**4)
        freedom, error = 1.0 / shared, np.sqrt(variance) / np.abs(total)
        # Scatter at summation rounding level is treated as zero.
        varies = error > len(code) * np.finfo(np.float64).eps * np.abs(ratio)
        known = (freedom >= _LEAST_FREEDOM) & varies
        # Pan and Wall (2002) small-sample adjustment when a few clusters dominate variance.
        scatter = add((free * miss**2 - variance[of] * share) ** 2)
        return ratio, error, np.fmin(freedom, 2.0 * variance**2 / scatter), known

    def shares(self, hits: NDArray) -> Found:
        """Return ``(share, low, high)`` of rows hit, scaled to the unrelated rows a group is worth.

        ``hits`` counts hits among each row's copies; empty groups and one-cluster ends are ``NaN``.
        Within-cluster likeness takes the larger of all-row and within-cut estimates.
        """
        n, tail = self.copies.sum(), self.level / (2 * len(self.rows))
        found, worth = self.total(hits) / self.rows, self.rows
        if self.related:
            if self.clusters < 2:  # Nothing to compare the one cluster with.
                return found, found * np.nan, found * np.nan
            own = [self._alike(*cells, hits) for cells in self._cells()]
            least = own[0][1]  # First: all rows.
            effect = [1.0 + (beside - 1.0) * max(alike, least) for beside, alike in own]
            shrink = (stats.t.isf(tail, n - 1) / stats.t.isf(tail, self.clusters - 1)) ** 2
            worth = np.minimum(self.rows, self.rows / np.concatenate(effect) * shrink)
        count = found * worth
        missed = np.maximum(worth - count, 1e-9)  # Kept off 0, where the end is set below.
        low = stats.beta.ppf(tail, np.maximum(count, 1e-9), worth - count + 1.0)
        high = stats.beta.isf(tail, count + 1.0, missed)
        low, high = np.where(count > 0.0, low, 0.0), np.where(count < worth, high, 1.0)
        return found, low + 0.0 * found, high + 0.0 * found

    def _alike(
        self, code: NDArray, cell: NDArray, of: NDArray, hits: NDArray
    ) -> tuple[NDArray[np.float64], float]:
        """Return each group's mean cluster size and how alike rows in a cluster are, in [0, 1]."""
        group = np.maximum(np.bincount(code, self.copies), 1.0)
        rows, share = np.bincount(cell, self.copies), np.bincount(code, hits) / group
        due = self.copies * share[code]
        squares = hits * (1.0 - 2.0 * share[code]) + due * share[code]
        pairs = np.bincount(cell, hits - due) ** 2 - np.bincount(cell, squares)
        spread = np.sum(rows * (rows - 1.0) * (share * (1.0 - share))[of])
        alike = float(np.clip(pairs.sum() / spread, 0.0, 1.0)) if spread > 0.0 else 0.0
        return np.bincount(of, rows**2.0) / group, alike
