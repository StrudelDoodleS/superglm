"""Tail exceedance probabilities ``P(Y > amount)`` and ``P(Y >= threshold)`` per row.

Subtracting a distribution function from 1 rounds to zero once the upper tail falls below
``2**-53``. Exceedance tables, calibration tail totals, posterior exceedance bounds, and
the editor's exceedance reliability (the CORP diagram of Dimitriadis, Gneiting and Jordan
2021) all read upper-tail probabilities here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from superglm.distributional.family import (
    ResponseWindowFamily,
    SurvivalFunctionFamily,
    point_masses,
)
from superglm.distributional.residuals import _NEAR_ONE, _log_windows


def row_chance_above(
    family: Any,
    cdf: Callable[[NDArray, NDArray], NDArray],
    amount: ArrayLike,
    theta: NDArray,
    prior_law: NDArray | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``P(Y > amount)`` and ``log P(Y > amount)`` per row.

    ``amount`` is a scalar or one value per row; ``prior_law`` holds non-unit prior weights
    (or ``None``) and ``cdf`` is the matching distribution function. Uses
    ``family.survival`` when implemented; otherwise uses ``1 - cdf`` and recomputes rows
    below ``2**-26`` via ``log_window_probability`` on ``(amount, inf]`` where available
    (falling back to ``1 - cdf`` for any row the window refuses).
    """
    t = np.full(len(theta), amount, dtype=np.float64)
    direct = isinstance(family, SurvivalFunctionFamily)
    if direct:
        chance = np.asarray(family.survival(t, theta, prior_law), dtype=np.float64)
    else:
        chance = 1.0 - np.asarray(cdf(t, theta), dtype=np.float64)
    with np.errstate(divide="ignore", under="ignore"):
        log_chance = np.log(chance)
        far = np.flatnonzero(chance < _NEAR_ONE)
        if far.size and not direct and isinstance(family, ResponseWindowFamily):
            law = None if prior_law is None else prior_law[far]
            window = _log_windows(family, t[far], np.full(far.size, np.inf), theta[far], law)
            read = ~np.isnan(window)
            log_chance[far[read]], chance[far[read]] = window[read], np.exp(window[read])
    return chance, log_chance


def exceedance_probability(
    family: Any, theta: NDArray, threshold: float, prior_law: NDArray | None
) -> NDArray[np.float64]:
    """Return ``P(Y >= threshold)`` per row via :func:`row_chance_above` just below ``threshold``.

    Evaluating at ``nextafter(threshold, -inf)`` includes any point mass or recorded count
    at ``threshold``. At a positive point mass, reads ``1 - family.cdf_left_limit`` instead
    so continuous probability just below ``threshold`` is not counted with the mass.
    """
    from superglm.distributional.checks.calibration import _row_law

    if threshold > 0.0 and threshold in point_masses(family):
        at = np.full(len(theta), float(threshold))
        return 1.0 - np.asarray(family.cdf_left_limit(at, theta, weights=prior_law))
    cdf, _ = _row_law(family, prior_law)
    below = np.nextafter(float(threshold), -np.inf)
    return row_chance_above(family, cdf, below, theta, prior_law)[0]


__all__ = ["row_chance_above", "exceedance_probability"]
