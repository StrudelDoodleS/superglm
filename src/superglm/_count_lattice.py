"""Shared count-lattice checks and negative-binomial tail probabilities.

Entry points: ``_not_a_whole_number`` flags non-integer counts, ``recorded_count`` maps a
float64 rate to its underlying count, ``between_counts`` and ``refuse_broken_counts``
place thresholds between counts and reject non-integer outcomes, and
``negative_binomial_tail`` evaluates the NB2 distribution function and survival function.
NEON: ``row_trials`` gives the number of yes/no trials a binomial row stands for and
``recorded_share`` the whole count its share was typed from.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg  # noqa: F401  (scipy.special enters it; tests/test_import_compat.py)
from numpy.typing import ArrayLike, NDArray
from scipy import special

#: Guidance appended when a count model refuses non-integer outcomes.
COUNT_OUTCOMES = (
    "Pass rates y = count / weight in float64 with sample_weight=weight, or raw counts "
    "with the log of that weight as an offset on the mean and on the size (and no "
    "sample_weight); under frequency or case weights, pass raw counts with "
    "sample_weight=weight."
)


#: NEON: Absolute slack when testing a weight for a whole number of trials: a count that came
#: through arithmetic, such as ``0.1 * 30``.
WHOLE_TRIALS_TOLERANCE = 1e-9
#: NEON: A share lies less than this from a whole count over its trials when it was typed with
#: three decimals, rounded or cut off (0.667 or 0.666 of 3). R's ``glm`` allows 0.001 on the count
#: instead, and warns at 37 yeses in 300 typed as 0.123 (36.9).
SHARE_TOLERANCE = 1e-3


def row_trials(weights: NDArray, weight_semantics: str) -> NDArray[np.float64]:
    """NEON: Return each binomial row's number of trials: its prior weight where that is whole, else 1.

    NEON: A frequency or case weight says how often a row occurred, so the row is one trial. A
    fractional prior weight has no binomial law, and its row is read as one trial too.
    """
    trials = np.maximum(np.rint(weights), 1.0)
    whole = np.abs(weights - trials) <= WHOLE_TRIALS_TOLERANCE
    return np.where(whole & (weight_semantics == "prior"), trials, 1.0)


def recorded_share(y: NDArray, weights: NDArray, weight_semantics: str) -> NDArray[np.float64]:
    """NEON: Return each share as the whole count out of its trials it was typed from, 0.333 of 3 as 1 / 3.

    NEON: A share ``SHARE_TOLERANCE`` or more from every such count comes back as it is, as does
    any response of a row of one trial.
    """
    trials = row_trials(weights, weight_semantics)
    nearest = np.rint(trials * y) / trials
    return np.where((trials > 1.0) & (np.abs(nearest - y) < SHARE_TOLERANCE), nearest, y)


def _not_a_whole_number(values: NDArray) -> NDArray:
    """Which entries of a supplied count array are not exactly whole numbers.

    For declared replication counts and counting responses: the caller hands
    them over as counts, so there is no round-off to forgive. The test is
    exact because at ``2**49`` a ulp is already ``0.125`` of a count, so any
    allowance would admit fractional counts at large magnitudes.
    """

    return values != np.rint(values)


def recorded_count(values: ArrayLike, weights: ArrayLike) -> NDArray[np.float64]:
    """Return the largest whole count ``k`` whose float64 rate ``k / w`` is at most ``values``.

    Returns a negative value wherever ``values < 0``. Because ``values * w`` can round onto
    an adjacent integer, the floor is checked one step up and one step down against ``k / w``;
    one step each way suffices for counts up to ``2**52``, where each product and quotient
    rounds once.
    """
    count = np.floor(np.multiply(values, weights))
    count = np.where((count + 1.0) / weights <= values, count + 1.0, count)
    return np.where(count / weights <= values, count, count - 1.0)


def _counts_held(values: NDArray, weights: NDArray) -> tuple[NDArray, NDArray]:
    """Return ``weights * values`` and the integer-rounding tolerance for each row.

    The tolerance is ``1e-6 * max(|count|, weight)`` capped at ``0.499``, absorbing float32
    or rounded rates while keeping half-integer thresholds midway between counts.
    """
    count = np.multiply(values, weights)
    return count, np.minimum(1e-6 * np.maximum(np.abs(count), weights), 0.499)


def between_counts(amounts: NDArray, weights: NDArray) -> NDArray[np.float64]:
    """Shift each threshold halfway from its count to the next, divided by ``weights``.

    Placing thresholds strictly between adjacent counts avoids boundary ties, so empirical
    exceedances ``y > a`` and model survival probabilities refer to the same whole count.
    """
    count, slack = _counts_held(amounts, weights)
    return (np.floor(count + slack) + 0.5) / weights


def refuse_broken_counts(outcomes: NDArray, weights: NDArray, positions: NDArray) -> None:
    """Raise ``ValueError`` if any row's ``weights * outcomes`` is negative or not a whole count.

    ``positions`` gives each row's index in the caller's input, reported in the error message.
    """
    count, slack = _counts_held(outcomes, weights)
    broken = np.flatnonzero((count < -slack) | (np.abs(count - np.rint(count)) > slack))
    if broken.size:
        i = broken[0]
        raise ValueError(
            f"{broken.size} of {len(count)} rows have an outcome that is not a whole count "
            f"(row {positions[i]}: y = {outcomes[i]:.10g} at weight {weights[i]:.10g} gives "
            f"{count[i]:.10g}). {COUNT_OUTCOMES} Use the same convention here as in the fit."
        )


def negative_binomial_tail(
    count: NDArray, size: NDArray, success: NDArray, failure: NDArray, *, above: bool = False
) -> NDArray[np.float64]:
    """Return ``P(N <= count)`` for NB2 counts, or ``P(N > count)`` when ``above=True``.

    Returns 0 (or 1 when ``above=True``) wherever ``count < 0``. Callers form
    ``success = size / (size + mean)`` and ``failure = mean / (size + mean)`` directly so
    neither probability suffers cancellation when tiny.

    Uses ``P(N <= k) = I_success(size, k + 1) = 1 - I_failure(k + 1, size)`` via the
    regularised incomplete beta function (valid for any positive ``size``), branching on
    ``success <= failure`` so the smaller argument is passed directly (DiDonato and Morris
    1992, *ACM Trans. Math. Softw.* 18(3)); near the Poisson limit ``success`` rounds to 1
    while ``failure`` retains precision.
    """
    upper = np.maximum(count, 0.0) + 1.0
    lower, complement = special.betainc, special.betaincc
    if above:
        lower, complement = complement, lower
    tail = np.empty(count.shape)
    near = success <= failure
    tail[near] = lower(size[near], upper[near], success[near])
    tail[~near] = complement(upper[~near], size[~near], failure[~near])
    return np.where(count < 0.0, 1.0 if above else 0.0, tail)


__all__ = [
    "COUNT_OUTCOMES",
    "_not_a_whole_number",
    "between_counts",
    "negative_binomial_tail",
    "recorded_count",
    "recorded_share",
    "refuse_broken_counts",
    "row_trials",
]
