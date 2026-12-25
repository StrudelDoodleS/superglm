"""Binned residual checks against a covariate.

Quantile residuals binned by a covariate, with per-bin moments and seeded
percentile bootstrap bands (Fasiolo, Nedellec, Goude and Wood 2020, *JCGS*
29(1)). Three moments name the predictor at fault: a **mean** band excluding
zero flags location, a **standard deviation** band excluding one flags scale,
and a **skewness** band excluding zero flags shape. Means are plain row means,
weighted only by replication (frequency rows are expanded by
:func:`~superglm.distributional.residuals.replication_sample`; prior weights
are already inside each row's law).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple, cast

import numpy as np
import pandas as pd
import scipy.spatial
from numpy.typing import NDArray

from superglm._warn import quiet_warnings
from superglm.distributional._common import readonly
from superglm.distributional.residuals import ResidualSet, _residual_rng, _sample_residuals

# One JSON convention and one schema version for every payload in the suite;
# restating them here is how two payloads drift into two encodings.
from superglm.distributional.surfaces import (
    SCHEMA_VERSION,
    _json_matrix,
    _json_vector,
)
from superglm.features.missing import LEVEL, blanks_last

#: Percentiles of the bootstrap distribution reported as a band.
_BAND_PERCENTILES = (0.025, 0.975)
#: A bin below this many rows has no second or third moment worth reporting.
_MINIMUM_BIN_ROWS = 3


class _Binning(NamedTuple):
    """One group code per row, with the edges or levels that produced them."""

    codes: NDArray[np.intp]
    n_groups: int
    edges: NDArray[np.float64] | None
    levels: tuple[str, ...] | None
    centers: NDArray[np.float64]
    #: Each level's identity, its type and its text, so levels that print alike, such as ``1``
    #: and ``"1"``, stay apart; the missing group's is ``missing``.
    keys: tuple[str, ...] | None = None


def _level_key(level: Any) -> str:
    """``level``'s type and text. A NumPy scalar reads as its Python value, so a level that holds
    both has one identity whichever comes first."""
    value = level.item() if isinstance(level, np.generic) else level
    return f"{type(value).__name__}:{value}"


def _covariate_bins(
    values: Any, n_bins: int, *, name: str = "covariate", missing: str = LEVEL
) -> _Binning:
    """Split rows into equal-count bins of a numeric covariate, or one bin per level.

    Numeric quantile edges are deduplicated, so ties give fewer non-empty
    bins. Other types group by sorted level, or by their text where the levels
    have no common order. Blank rows form a final bin labelled ``missing``, and
    numeric bins are then labelled by range as well.
    """
    bins = int(n_bins)
    if bins < 1:
        raise ValueError("n_bins must be at least one bin")
    array = np.asarray(values)
    if array.ndim != 1 or len(array) < 1:
        raise ValueError(f"{name} must be a one-dimensional array with at least one row")

    if not np.issubdtype(array.dtype, np.number) or array.dtype.kind == "b":
        try:
            codes, uniques = pd.factorize(array, sort=True)
        except TypeError:
            codes, uniques = pd.factorize(array)
            order = np.argsort([str(level) for level in uniques], kind="stable")
            codes = np.where(codes < 0, codes, np.argsort(order)[codes])
            uniques = uniques[order]
        levels = tuple(str(level) for level in uniques)
        keys = tuple(_level_key(level) for level in uniques)
        if np.any(codes < 0):
            codes = np.where(codes < 0, len(levels), codes)
            levels += (missing,)
            keys += ("missing",)
        return _Binning(
            codes=np.asarray(codes, dtype=np.intp),
            n_groups=len(levels),
            edges=None,
            levels=levels,
            centers=np.arange(len(levels), dtype=np.float64),
            keys=keys,
        )

    numeric = array.astype(np.float64, copy=False)
    if (gap := np.isnan(numeric)).any():
        codes, ends = np.empty(0), []
        if not gap.all():
            some = _covariate_bins(numeric[~gap], bins, name=name)
            edges = cast(NDArray[np.float64], some.edges).tolist()
            codes, ends = some.codes, list(zip(edges[:-1], edges[1:], strict=True))
        codes, labels = blanks_last(gap, codes, [f"[{a:.6g}, {b:.6g})" for a, b in ends])
        return _Binning(
            codes=codes,
            n_groups=len(labels),
            edges=None,
            levels=(*labels[:-1], missing),
            centers=np.arange(len(labels), dtype=np.float64),
            keys=(*(f"band:{a!r}:{b!r}" for a, b in ends), "missing"),
        )
    if not np.all(np.isfinite(numeric)):
        raise ValueError(f"{name} must be finite")
    edges = np.unique(np.quantile(numeric, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size < 2:
        # A constant covariate is one bin; a degenerate edge pair keeps the
        # payload's shape contract (one more edge than centre) intact.
        value = float(edges[0])
        return _Binning(
            codes=np.zeros(len(numeric), dtype=np.intp),
            n_groups=1,
            edges=np.array([value, value], dtype=np.float64),
            levels=None,
            centers=np.array([value], dtype=np.float64),
        )
    codes = np.searchsorted(edges[1:-1], numeric, side="right").astype(np.intp)
    return _Binning(
        codes=codes,
        n_groups=len(edges) - 1,
        edges=edges,
        levels=None,
        centers=0.5 * (edges[:-1] + edges[1:]),
    )


@dataclass(frozen=True)
class BinnedCheck:
    """Mean, standard deviation and skewness of the residuals per bin, with bands.

    Exactly one of ``edges`` (numeric covariate) and ``levels`` (categorical)
    is set; ``centers`` is the plotting coordinate (bin midpoint, or
    ``0 .. L-1``). Bins with fewer than three rows report ``nan``.
    """

    covariate: str
    edges: NDArray[np.float64] | None
    levels: tuple[str, ...] | None
    centers: NDArray[np.float64]
    n: NDArray[np.int64]
    mean: NDArray[np.float64]
    mean_lower: NDArray[np.float64]
    mean_upper: NDArray[np.float64]
    sd: NDArray[np.float64]
    sd_lower: NDArray[np.float64]
    sd_upper: NDArray[np.float64]
    skew: NDArray[np.float64]
    skew_lower: NDArray[np.float64]
    skew_upper: NDArray[np.float64]
    n_boot: int
    seed: int
    kind: str = "binned"
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": int(self.schema_version),
            "covariate": str(self.covariate),
            "edges": None if self.edges is None else _json_vector(self.edges),
            "levels": None if self.levels is None else [str(level) for level in self.levels],
            "centers": _json_vector(self.centers),
            "n": _json_vector(self.n),
            "mean": _json_vector(self.mean),
            "mean_lower": _json_vector(self.mean_lower),
            "mean_upper": _json_vector(self.mean_upper),
            "sd": _json_vector(self.sd),
            "sd_lower": _json_vector(self.sd_lower),
            "sd_upper": _json_vector(self.sd_upper),
            "skew": _json_vector(self.skew),
            "skew_lower": _json_vector(self.skew_lower),
            "skew_upper": _json_vector(self.skew_upper),
            "n_boot": int(self.n_boot),
            "seed": int(self.seed),
        }


@dataclass(frozen=True)
class BinnedCheck2D:
    """The binned mean residual over a grid of two covariates, with cell counts.

    Each axis is numeric, with its bin edges in ``x_edges`` or ``y_edges`` and its levels
    ``None``, or read by level, with its sorted levels in ``x_levels`` or ``y_levels`` and its
    edges ``None``. Row ``i`` and column ``j`` of ``mean`` and ``count`` are the ``i``-th bin of
    the first covariate and the ``j``-th of the second.
    """

    covariates: tuple[str, str]
    x_edges: NDArray[np.float64] | None
    y_edges: NDArray[np.float64] | None
    mean: NDArray[np.float64]
    count: NDArray[np.int64]
    x_levels: tuple[str, ...] | None = None
    y_levels: tuple[str, ...] | None = None
    kind: str = "binned2d"
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "schema_version": int(self.schema_version),
            "covariates": [str(name) for name in self.covariates],
            "x_edges": None if self.x_edges is None else _json_vector(self.x_edges),
            "y_edges": None if self.y_edges is None else _json_vector(self.y_edges),
            "mean": _json_matrix(self.mean),
            "count": _json_matrix(self.count),
            "x_levels": None if self.x_levels is None else [str(level) for level in self.x_levels],
            "y_levels": None if self.y_levels is None else [str(level) for level in self.y_levels],
        }


def _replicated(residuals: Any, covariates: tuple[NDArray, ...]) -> tuple[NDArray, ...]:
    """Return the residual values and covariates expanded by the replication weights."""
    if not isinstance(residuals, ResidualSet):
        raise TypeError("residuals must be a ResidualSet")
    rows = residuals.n_rows
    for values in covariates:
        array = np.asarray(values)
        if array.ndim != 1 or len(array) != rows:
            raise ValueError("a binned check needs one value per residual row")
    sample = _sample_residuals(residuals)
    return (sample.quantile, *(np.asarray(v)[sample.rows] for v in covariates))


def binned_check(
    residuals: ResidualSet,
    covariate: NDArray,
    *,
    name: str,
    n_bins: int = 20,
    n_boot: int = 200,
    seed: int = 42,
) -> BinnedCheck:
    """Return the first three residual moments per bin of ``covariate`` with bands.

    ``covariate`` gives one value per row of ``residuals``.  The bands are
    ``n_boot`` seeded resamples of the rows within each bin, read at the 2.5th
    and 97.5th percentiles (Fasiolo et al. 2020, extended from the mean to the
    second and third moments).
    """
    from scipy import stats

    boot = int(n_boot)
    if boot < 1:
        raise ValueError("n_boot must be at least one resample")
    values, grouped = _replicated(residuals, (covariate,))
    binning = _covariate_bins(grouped, n_bins, name="covariate")

    width = binning.n_groups
    counts = np.zeros(width, dtype=np.int64)
    moments = {key: np.full(width, np.nan) for key in ("mean", "sd", "skew")}
    bands = {key: np.full((width, 2), np.nan) for key in ("mean", "sd", "skew")}
    generator = _residual_rng(seed, 4)
    for index in range(width):
        rows = np.flatnonzero(binning.codes == index)
        counts[index] = len(rows)
        if len(rows) < _MINIMUM_BIN_ROWS:
            continue
        sample = values[rows]
        resampled = sample[generator.integers(0, len(rows), size=(boot, len(rows)))]
        # A degenerate replicate (one row drawn throughout, no skewness) leaves
        # the band rather than voiding it; all-degenerate bins get no band.
        with (
            np.errstate(invalid="ignore", divide="ignore"),
            quiet_warnings(RuntimeWarning, "Precision loss occurred"),
            quiet_warnings(RuntimeWarning, "All-NaN slice encountered"),
        ):
            statistics = {
                "mean": (float(sample.mean()), resampled.mean(axis=1)),
                "sd": (float(sample.std(ddof=1)), resampled.std(axis=1, ddof=1)),
                "skew": (float(stats.skew(sample)), np.asarray(stats.skew(resampled, axis=1))),
            }
            for key, (point, replicates) in statistics.items():
                moments[key][index] = point
                bands[key][index] = np.nanquantile(replicates, _BAND_PERCENTILES)

    return BinnedCheck(
        covariate=str(name),
        edges=None if binning.edges is None else readonly(binning.edges),
        levels=binning.levels,
        centers=readonly(binning.centers),
        n=readonly(counts),
        mean=readonly(moments["mean"]),
        mean_lower=readonly(bands["mean"][:, 0]),
        mean_upper=readonly(bands["mean"][:, 1]),
        sd=readonly(moments["sd"]),
        sd_lower=readonly(bands["sd"][:, 0]),
        sd_upper=readonly(bands["sd"][:, 1]),
        skew=readonly(moments["skew"]),
        skew_lower=readonly(bands["skew"][:, 0]),
        skew_upper=readonly(bands["skew"][:, 1]),
        n_boot=boot,
        seed=int(seed),
    )


def _cell_means(
    values: NDArray[np.float64], x_bins: _Binning, y_bins: _Binning
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """The mean of ``values`` and their count in each cell of the two binnings' grid, a cell no
    value falls into ``nan`` beside a zero count; both ``(x groups, y groups)``."""
    cells = x_bins.codes * y_bins.n_groups + y_bins.codes
    size = x_bins.n_groups * y_bins.n_groups
    count = np.bincount(cells, minlength=size).astype(np.int64)
    total = np.bincount(cells, weights=values, minlength=size)
    mean = np.full(size, np.nan)
    np.divide(total, count, out=mean, where=count > 0)
    shape = (x_bins.n_groups, y_bins.n_groups)
    return mean.reshape(shape), count.reshape(shape)


def binned_check_2d(
    residuals: ResidualSet,
    x: NDArray,
    y_cov: NDArray,
    *,
    names: tuple[str, str],
    n_bins: tuple[int, int] = (12, 12),
) -> BinnedCheck2D:
    """Return the mean residual and the row count over a grid of two covariates.

    A numeric axis is cut into equal-count bins, so the grid is dense where the
    data are; any other axis has one bin per level, sorted as ``binned_check``
    sorts them, and its ``n_bins`` entry is not read. A cell no row falls into
    reports a ``nan`` mean beside a zero count rather than a zero, which on a
    heatmap would read as a well-fitting cell.
    """
    x_count, y_count = (int(value) for value in n_bins)
    values, x_values, y_values = _replicated(residuals, (x, y_cov))
    x_bins = _covariate_bins(x_values, x_count, name="x")
    y_bins = _covariate_bins(y_values, y_count, name="y_cov")
    mean, count = _cell_means(values, x_bins, y_bins)
    return BinnedCheck2D(
        covariates=(str(names[0]), str(names[1])),
        x_edges=None if x_bins.edges is None else readonly(x_bins.edges),
        y_edges=None if y_bins.edges is None else readonly(y_bins.edges),
        mean=readonly(mean),
        count=readonly(count),
        x_levels=x_bins.levels,
        y_levels=y_bins.levels,
    )


__all__ = [
    "BinnedCheck",
    "BinnedCheck2D",
    "binned_check",
    "binned_check_2d",
]
