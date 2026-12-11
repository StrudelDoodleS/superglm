"""One grouped aggregation for every table in the suite.

A grouped mean of a rate is a **ratio of sums**, ``sum(w y) / sum(w)``, never
the mean of per-row ratios, which would give a one-day policy the say of a
one-year one. Every table mean in the inference suite goes through
:func:`grouped_ratio`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _weighted_quantiles(
    values: NDArray[np.float64],
    weights: NDArray[np.float64],
    probabilities: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Scale-invariant float64 weighted quantiles for continuous positive weights."""
    data = np.asarray(values, dtype=np.float64)
    mass = np.asarray(weights, dtype=np.float64)
    if data.shape != mass.shape:
        raise ValueError("aggregation mass must give one weight per value")
    positive = mass > 0.0
    if not np.any(positive):
        raise ValueError("weighted quantiles require at least one positive weight")
    data = data[positive]
    mass = mass[positive]
    order = np.argsort(data, kind="stable")
    ordered = data[order]
    w_ord = mass[order]
    # Scale by max weight before accumulating so cumsum never overflows or underflows.
    w_scaled = w_ord / float(np.max(w_ord))
    cumulative = np.cumsum(w_scaled, dtype=np.float64)
    total = float(cumulative[-1])
    probs = np.asarray(probabilities, dtype=np.float64)
    idx = np.minimum(np.searchsorted(cumulative, probs * total, side="left"), len(ordered) - 1)
    return np.asarray(ordered[idx], dtype=np.float64)


def _replicated_quantiles(
    values: NDArray[np.float64],
    aggregation_mass: NDArray[np.float64],
    probabilities: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Match ``np.quantile(np.repeat(values, mass), probabilities)`` without expansion."""
    data = np.asarray(values, dtype=np.float64)
    mass = np.asarray(aggregation_mass, dtype=np.float64)
    if data.shape != mass.shape:
        raise ValueError("aggregation mass must give one weight per value")
    if np.all(mass == 1.0):
        return np.asarray(np.quantile(data, probabilities), dtype=np.float64)
    if not np.array_equal(mass, np.rint(mass)) or float(np.sum(mass, dtype=np.float64)) < 1.0:
        return _weighted_quantiles(data, mass, probabilities)

    order = np.argsort(data)
    ordered = data[order]
    cumulative = np.cumsum(mass[order].astype(np.int64), dtype=np.int64)
    count = int(cumulative[-1])
    ranks = (count - 1) * np.asarray(probabilities, dtype=np.float64)
    lower_ranks = np.floor(ranks).astype(np.int64)
    upper_ranks = np.ceil(ranks).astype(np.int64)
    lower = ordered[np.searchsorted(cumulative, lower_ranks, side="right")]
    upper = ordered[np.searchsorted(cumulative, upper_ranks, side="right")]
    fraction = ranks - lower_ranks
    difference = upper - lower
    return np.where(
        fraction >= 0.5,
        upper - difference * (1.0 - fraction),
        lower + difference * fraction,
    )


def _weight_vector(values: NDArray, *, name: str) -> NDArray[np.float64]:
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array of row contributions")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be finite")
    return vector


def grouped_ratio(
    numerator: NDArray,
    denominator: NDArray,
    groups: NDArray,
    *,
    n_groups: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(sum_numerator, sum_denominator, ratio)`` per group.

    ``numerator`` and ``denominator`` are the already-weighted row
    contributions -- ``w * y`` and ``w`` for a weighted mean of ``y``, or
    ``w * y`` and ``w * mu_hat`` for an actual-over-expected ratio.  ``groups``
    holds non-negative integer codes; ``n_groups`` fixes the result width when
    some groups are empty. The ratio is ``NaN`` where the summed denominator
    is zero.
    """
    values = _weight_vector(numerator, name="numerator")
    weights = _weight_vector(denominator, name="denominator")
    codes = np.asarray(groups)
    if codes.ndim != 1:
        raise ValueError("groups must be a one-dimensional array of group codes")
    if not (values.shape == weights.shape == codes.shape):
        raise ValueError("numerator, denominator and groups must have the same number of rows")
    if not np.issubdtype(codes.dtype, np.integer) or (codes.size and int(codes.min()) < 0):
        raise ValueError("groups must be non-negative integer codes")

    minimum = int(codes.max()) + 1 if codes.size else 0
    if n_groups is None:
        width = minimum
    else:
        width = int(n_groups)
        if width < minimum:
            raise ValueError(f"n_groups must be at least {minimum} to hold every group code")

    total = np.bincount(codes, weights=values, minlength=width).astype(np.float64, copy=False)
    exposure = np.bincount(codes, weights=weights, minlength=width).astype(np.float64, copy=False)
    ratio = np.full(width, np.nan, dtype=np.float64)
    np.divide(total, exposure, out=ratio, where=exposure != 0.0)
    return total, exposure, ratio


__all__ = ["grouped_ratio"]
