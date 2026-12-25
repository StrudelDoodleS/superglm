"""Numeric feature: single column, group of size 1."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from superglm.types import GroupInfo


def _numeric_values(x: NDArray) -> NDArray[np.float64]:
    try:
        return np.asarray(x, dtype=np.float64).ravel()
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Numeric features require values convertible to numbers; "
            'use cat("column") or Categorical() for categorical encoding.'
        ) from error


class NumberScale(NamedTuple):
    """Summary of a numeric column over positive-weight rows for slope terms."""

    lo: float
    hi: float
    centre: float
    spread: float  # Standard deviation; 0.0 when the column has one distinct value.
    step: float  # Step size used when reporting slopes for this column.


def number_scale(z: NDArray, weight: NDArray | None) -> NumberScale:
    """Return the range, centre, spread and display step of numeric column ``z``.

    ``centre`` is the mean of ``z`` over positive-weight rows (plain when
    ``weight`` is ``None``, as under prior weights; weighted by ``weight`` under
    frequency weights), rounded to nine decimals below the leading digit of
    ``spread`` so calendar years print cleanly. ``step`` is the largest power of
    ten not exceeding ``spread``, and at least 1 for whole-number data.
    """
    if weight is not None:
        z, weight = z[weight > 0], weight[weight > 0]
    lo, hi = float(z.min()), float(z.max())
    if lo == hi:
        return NumberScale(lo, hi, lo, 0.0, 1.0)
    centre = float(np.average(z, weights=weight))
    spread = math.sqrt(np.average((z - centre) ** 2, weights=weight))
    digit = math.floor(round(math.log10(spread), 9))
    step = float(f"1e{digit}")
    if np.array_equal(z, np.rint(z)):
        step = max(step, 1.0)
    return NumberScale(lo, hi, round(centre, 9 - digit), spread, step)


class Numeric:
    """A single continuous feature used as-is.

    Group lasso on a size-1 group = standard L1 soft-thresholding.
    The column is passed through without any transformation.

    Parameters
    ----------
    boundary : tuple of (float, float) or None, default None
        Explicit ``(lo, hi)`` range covering values to be predicted beyond
        training, such as ``(2019, 2025)``. Fit-time rules on interactions
        with this term (``.with_interactions``, relativity caps or step limits)
        hold from the lower of the two lower ends to the higher of the two
        upper ends of ``boundary`` and the training range; exact rating bands
        check both ends of ``boundary``, both training ends and the training
        average (not intermediate values). Because an interaction with a number
        grows linearly away from its average, extending ``boundary`` further
        out tightens a relativity cap at earlier values and flattens the
        difference between values unnecessarily if set past the values you will
        predict. Without such a rule or exact rating bands, ``boundary`` has no
        effect on fitting or prediction.
    """

    # What the term is.
    _term_kind = "numeric"
    # Class default so terms unpickled from saves without ``boundary`` still read ``None``.
    boundary: tuple[float, float] | None = None

    def __init__(self, *, boundary: tuple[float, float] | None = None) -> None:
        # Leave ``boundary`` off ``__dict__`` when None so saved covariance digests stay unchanged.
        if boundary is None:
            return
        try:
            lo, hi = map(float, boundary)
        except (TypeError, ValueError):
            lo = hi = math.nan
        if not -math.inf < lo < hi < math.inf:
            raise ValueError(
                "boundary= must be two finite numbers in ascending order, such as (2019, 2025); "
                f"got {boundary!r}."
            )
        self.boundary = lo, hi

    def __repr__(self) -> str:
        return "Numeric()" if self.boundary is None else f"Numeric(boundary={self.boundary})"

    def held_range(self, lo: float, hi: float) -> tuple[float, float]:
        """Return the span covering both ``boundary`` and ``(lo, hi)`` (min of lower ends, max of upper ends)."""
        least, most = self.boundary or (lo, hi)
        return min(lo, least), max(hi, most)

    def build(
        self,
        x: NDArray[np.floating],
        sample_weight: NDArray[np.floating] | None = None,
    ) -> GroupInfo:
        """Build a single-column design matrix."""
        x = _numeric_values(x)
        return GroupInfo(columns=x.reshape(-1, 1), n_cols=1)

    def transform(self, x: NDArray) -> NDArray:
        """Transform new data (pass-through)."""
        x = _numeric_values(x)
        return x.reshape(-1, 1)

    def score(self, x: NDArray, beta: NDArray[np.floating]) -> NDArray[np.floating]:
        """Score the fitted numeric contribution directly on new data."""
        x = _numeric_values(x)
        return x * float(beta[0])

    def _predicted_levels(self, x: NDArray) -> set:
        """Return the distinct numeric values present in ``x`` for separation checks."""
        return set(np.unique(_numeric_values(x)).tolist())

    def _centred_values(self, x: NDArray) -> NDArray[np.float64]:
        """The column ``_score_centred`` differences about its centre."""
        return _numeric_values(x)

    def _score_centred(
        self, x: NDArray, beta: NDArray[np.floating], centre: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        """``(x - c) beta``: the contribution about the fit's column centre, differenced first."""
        return (self._centred_values(x) - float(centre[0])) * float(beta[0])

    def reconstruct(self, beta: NDArray[np.floating]) -> dict[str, Any]:
        """Reconstruct the coefficient on the original scale.

        ``relativity_per_unit`` is ``exp(coef)``, as every term reports the
        exponential of its contribution whatever the link, rounded as ``exp``
        rounds and without a warning: ``inf`` above float64's range, ``0.0``
        below it. ``coef`` is the log relativity.
        """
        b = float(beta[0])
        with np.errstate(over="ignore", under="ignore"):
            relativity = float(np.exp(b))
        return {"coef": b, "relativity_per_unit": relativity}
