"""Weighted isotonic regression of outcomes on a fixed forecast, ties pooled first.

The CORP recalibration (Dimitriadis, Gneiting and Jordan 2021; Gneiting and Resin 2023,
Algorithm 1) is the weighted least-squares isotonic regression of the outcome on the forecast.
Rows that share a forecast value share its recalibrated value, so they are pooled into one
point first: its weight is theirs summed and its value their weighted mean. Under exposure
weights this is Wuthrich's (2026) estimator (4.12), the exposure-weighted isotonic regression.

The pooled points go to :func:`scipy.optimize.isotonic_regression` (SciPy's pool adjacent
violators, BSD-3-Clause, called and not copied), which also returns the blocks it pooled.
Nothing here depends on the score: the isotonic fit is optimal under every consistent score
for the mean at once (Gneiting and Resin 2023, Theorem 3.1, from which their Theorem 3.3's
decomposition follows), so one staircase serves every score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import isotonic_regression


@dataclass(frozen=True)
class PooledFit:
    """One isotonic fit: a value per tie group, and the blocks it pooled the groups into."""

    groups: NDArray[np.float64]
    block_starts: NDArray[np.intp]
    block_weight: NDArray[np.float64]

    @property
    def block_values(self) -> NDArray[np.float64]:
        """The recalibrated value of each block."""
        return self.groups[self.block_starts]


class PooledIsotonic:
    """The isotonic regression of outcomes on one fixed forecast, refitted cheaply.

    The sort and the tie groups depend on the forecast and the weights alone, so they are
    formed once and every fit of new outcomes (the observed ones, or a redraw) costs one
    gather, one grouped sum and one SciPy call.
    """

    def __init__(
        self,
        forecast: NDArray[np.float64],
        weight: NDArray[np.float64],
        hint: NDArray[np.intp] | None = None,
    ) -> None:
        # A hint, such as a nearby forecast's order, leaves the stable sort a few runs to merge.
        self.order = (
            np.argsort(forecast, kind="stable")
            if hint is None
            else hint[np.argsort(forecast[hint], kind="stable")]
        )
        sorted_forecast = forecast[self.order]
        boundary = np.empty(len(sorted_forecast), dtype=bool)
        boundary[0] = True
        np.greater(sorted_forecast[1:], sorted_forecast[:-1], out=boundary[1:])
        self.starts = np.flatnonzero(boundary)
        self.levels = sorted_forecast[self.starts]
        self.sorted_weight = weight[self.order]
        # Without ties every group is one row, and a grouped sum is the rows themselves.
        self.untied = len(self.starts) == len(sorted_forecast)
        self.group_weight = (
            self.sorted_weight if self.untied else np.add.reduceat(self.sorted_weight, self.starts)
        )
        self.group_of_sorted = np.cumsum(boundary) - 1

    def group_totals(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """``sum w * value`` per tie group of ``values`` given in input row order."""
        weighted = self.sorted_weight * values[self.order]
        return weighted if self.untied else np.add.reduceat(weighted, self.starts)

    def fit_totals(self, totals: NDArray[np.float64]) -> PooledFit:
        """The isotonic fit of the groups whose weighted outcome sums are ``totals``."""
        result = isotonic_regression(totals / self.group_weight, weights=self.group_weight)
        return PooledFit(
            groups=np.asarray(result.x, dtype=np.float64),
            block_starts=np.asarray(result.blocks[:-1], dtype=np.intp),
            block_weight=np.asarray(result.weights, dtype=np.float64),
        )

    def fit(self, outcome: NDArray[np.float64]) -> PooledFit:
        """The isotonic fit of ``outcome``, one value per input row."""
        return self.fit_totals(self.group_totals(outcome))

    def rows(self, fit: PooledFit) -> NDArray[np.float64]:
        """Each input row's recalibrated value."""
        out = np.empty(len(self.order), dtype=np.float64)
        out[self.order] = fit.groups[self.group_of_sorted]
        return out


def isotonic_fit(
    forecast: NDArray, outcome: NDArray, weight: NDArray | None = None
) -> NDArray[np.float64]:
    """Each row's recalibrated value: the weighted isotonic regression of ``outcome`` on
    ``forecast``, ties in ``forecast`` pooled first."""
    x = np.asarray(forecast, dtype=np.float64)
    w = np.ones(len(x)) if weight is None else np.asarray(weight, dtype=np.float64)
    pooled = PooledIsotonic(x, w)
    return pooled.rows(pooled.fit(np.asarray(outcome, dtype=np.float64)))


__all__ = ["PooledFit", "PooledIsotonic", "isotonic_fit"]
