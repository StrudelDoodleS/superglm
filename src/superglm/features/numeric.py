"""Numeric feature: single column, group of size 1."""

from __future__ import annotations

from typing import Any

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


class Numeric:
    """A single continuous feature used as-is.

    Group lasso on a size-1 group = standard L1 soft-thresholding.
    The column is passed through without any transformation.
    """

    # What the term is.
    _term_kind = "numeric"

    def __repr__(self) -> str:
        return "Numeric()"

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
