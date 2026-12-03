"""The chance a row's outcome is at least a threshold, read from its family's upper tail.

``P(Y >= t)`` is read from the family's tail-safe window probability ``log P(lower < Y <= inf)``
(``ResponseWindowFamily``), where the upper tail is formed directly; one minus a distribution
function rounds to zero far in the tail. Exceedance reliability (the editor's CORP diagram of the
event "at least t", Dimitriadis, Gneiting and Jordan 2021) reads every row's chance here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def counts(family: Any) -> bool:
    """Whether ``family``'s outcomes are whole numbers of events (a negative binomial's)."""
    from superglm.distributional.families.negative_binomial import NegativeBinomialLS

    return isinstance(family, NegativeBinomialLS)


def exceedance_probability(
    family: Any, theta: NDArray, threshold: float, prior_law: NDArray | None
) -> NDArray[np.float64]:
    """``P(Y >= t)`` per row, in ``[0, 1]``, from the family's tail-safe window probability.

    The window ``log P(lower < Y <= inf)`` is read where the law's upper tail is formed
    directly, never as one minus a distribution function, which rounds to zero far in the tail.
    A count law reads ``N / w >= t`` as ``N > k - 1/2`` with ``k`` the least count whose
    recorded rate ``k / w`` is at least ``t``, read as a recorded outcome's rate is, in float64:
    the rounded ``ceil(t w)`` is moved down while ``(k - 1) / w`` reaches ``t`` and up while
    ``k / w`` falls short of it; a Tweedie law has its one atom at zero, so every
    value is at least a threshold at or below it; any other law is continuous, so ``P(Y >= t)``
    is ``P(Y > t)``. ``prior_law`` is each row's non-unit prior weight, or ``None``.
    """
    from superglm.distributional.families.tweedie import TweedieLSS

    values = np.asarray(theta, dtype=np.float64)
    n = len(values)
    t = float(threshold)
    if counts(family):
        w = np.ones(n) if prior_law is None else np.asarray(prior_law, dtype=np.float64)
        least = np.ceil(t * w)
        least = np.where((least - 1.0) / w >= t, least - 1.0, least)
        least = np.where(least / w < t, least + 1.0, least)
        lower = (np.maximum(least, 0.0) - 0.5) / w
    elif isinstance(family, TweedieLSS) and t <= 0.0:
        return np.ones(n)
    else:
        lower = np.full(n, t)
    log_chance = family.log_window_probability(lower, np.full(n, np.inf), values, prior_law)
    with np.errstate(over="ignore", under="ignore"):
        return np.clip(np.exp(np.asarray(log_chance, dtype=np.float64)), 0.0, 1.0)


__all__ = ["counts", "exceedance_probability"]
