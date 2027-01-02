"""Persisted shared-noise state for ``SuperLSS`` models fitted with ``cluster=``.

``JointNoise`` stores the joint covariances over all parameters' stacked coefficients alongside one
``SharedNoise`` per parameter. ``OwnNoise`` adapts one parameter's ``SharedNoise`` to rows in its
own layout slice, and ``shared_of`` retrieves ``JointNoise`` from a fitted model unless a
caller-supplied covariance overrides it.

Not here: cluster measurement and publication (``distributional.cluster_fit``), draw-stretching
multipliers (``distributional.link_predictors.draw_stretch``), and per-predictor degree-of-freedom
formulas (``model.shared_noise``).
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.family import family_label

if TYPE_CHECKING:
    from superglm.distributional.prediction_design import DesignRows
    from superglm.model.shared_noise import SharedNoise


@dataclass(frozen=True)
class JointNoise:
    """Persisted shared-noise covariances and metadata across all parameters of a ``SuperLSS`` fit.

    ``errors`` is the joint covariance for standard errors, bands and draws. ``tests`` omits the
    smoothing-estimation allowance for term tests, and ``scatter`` is the pure cluster-jackknife
    null covariance. ``parameters`` holds one ``SharedNoise`` per parameter over its local
    ``(intercept, slopes)``, and ``places`` pairs each parameter's global ``coefficient_slice``
    with whether it has an intercept. ``steps`` counts search refits and ``settled`` is ``None``
    when smoothing was fixed. ``root`` is as in ``SharedNoise``, but
    over all stacked coefficients.
    """

    column: Hashable
    horizon: int | None
    labels: int
    errors: NDArray[np.float64]
    tests: NDArray[np.float64]
    scatter: NDArray[np.float64]
    parameters: tuple[SharedNoise, ...]
    places: tuple[tuple[slice, bool], ...]
    steps: int = 0
    settled: bool | None = None
    root: NDArray[np.float64] | None = None

    @property
    def warning(self) -> str | None:
        """Return the few-clusters or single-cluster warning text, or ``None`` if none applies."""
        from superglm.model.cluster_ops import few_clusters_note

        carried = {name: n for own in self.parameters for name, n in own.carried.items()}
        return few_clusters_note(self, carried, self.silent)

    @property
    def silent(self) -> NDArray[np.bool_]:
        """Flag stacked coefficients moving along a direction settled by a single cluster."""
        return np.concatenate([self.of(k).silent for k in range(len(self.parameters))])

    def facts(self, names: Sequence[str]) -> dict[str, Any]:
        """Return the ``summary()["clusters"]`` dictionary keyed by parameter names ``names``."""
        pairs = list(zip(names, self.parameters, strict=True))
        return {
            "column": self.column,
            "labels": self.labels,
            "horizon": self.horizon,
            "noise": {name: dict(own.factors) for name, own in pairs},
            "equal_clusters": {name: dict(own.carried) for name, own in pairs},
        }

    def of(self, k: int) -> OwnNoise:
        """Return the ``OwnNoise`` view for parameter ``k``."""
        return OwnNoise(self.parameters[k], *self.places[k])

    def freedom(self, columns: Any) -> float:
        """Return the minimum Student's t degrees of freedom across stacked ``columns``."""
        return float(np.min(self.each_freedom(columns), initial=np.inf))

    def each_freedom(self, columns: Any) -> NDArray[np.float64]:
        """Return Student's t degrees of freedom for each coefficient in stacked ``columns``."""
        found = [
            shared.each_freedom(np.arange(int(not own), len(shared.clusters)))
            for shared, (_, own) in zip(self.parameters, self.places, strict=True)
        ]
        return np.concatenate(found)[np.asarray(columns, dtype=np.intp)]

    def scatter_test(self, beta: NDArray[np.float64], at: slice) -> tuple[float, float]:
        """Return ``(statistic, p_value)`` for a fully penalised term on slice ``at``.

        Evaluates the Wald statistic on ``tests`` against the mixture of scaled chi-square terms
        implied by null covariance ``scatter`` (Wood, *Biometrika* 100, 2013, sec. 2.4), calibrated
        on the term's cluster degrees of freedom.
        """
        from superglm.stats.wood_pvalue import shrunk_tail

        whole, null = self.tests[at, at], self.scatter[at, at]
        values, axes = np.linalg.eigh(whole)
        seen = values > len(values) * np.finfo(np.float64).eps * values[-1]
        root = axes[:, seen] / np.sqrt(values[seen])
        statistic = float(np.sum((root.T @ beta) ** 2))
        shares = np.maximum(np.linalg.eigvalsh(root.T @ null @ root), 0.0)
        return statistic, shrunk_tail(statistic, shares, self.freedom(np.arange(at.start, at.stop)))

    def tail(self, statistic: float, size: float, columns: Any) -> float:
        """Return Hotelling's F p-value for a Wald ``statistic`` of rank ``size`` on ``columns``."""
        from superglm.inference.coef_tables import _block_tail

        return _block_tail(statistic, size, self.freedom(columns))

    def unjudged(self, rows: DesignRows) -> NDArray[np.bool_]:
        """Flag full-layout contrasts in ``rows`` settled by a single cluster."""
        found = np.zeros(rows.shape[0], dtype=np.bool_)
        for k, (at, _) in enumerate(self.places):
            found |= self.of(k).unjudged(rows.part(at))
        return found


@dataclass(frozen=True)
class OwnNoise:
    """Single-parameter adapter around ``SharedNoise`` for design rows on layout slice ``at``."""

    shared: SharedNoise
    at: slice
    intercept: bool

    def _rows(self, rows: DesignRows) -> DesignRows:
        """Prepend an empty intercept column to ``rows`` when ``self.intercept`` is false."""
        if self.intercept:
            return rows
        levels = tuple(np.where(level >= 0, level + 1, -1) for level in rows.levels)
        return replace(rows, columns=rows.columns + 1, levels=levels, width=rows.width + 1)

    @property
    def silent(self) -> NDArray[np.bool_]:
        """Flag this parameter's coefficients moving along a single-cluster direction."""
        return self.shared.silent[int(not self.intercept) :]

    def mean_freedom(self, row: NDArray[np.float64]) -> float:
        """Return Student's t df for a predicted mean at local design vector ``row``."""
        return self.shared.mean_freedom(row[int(self.intercept) :])

    def reach(self, rows: DesignRows, alpha: float) -> NDArray[np.float64]:
        """Return two-sided Student's t quantiles at ``1 - alpha`` for each row in ``rows``."""
        return self.shared.reach(self._rows(rows), alpha)

    def unjudged(self, rows: DesignRows) -> NDArray[np.bool_]:
        """Flag rows in ``rows`` settled by a single cluster."""
        return self.shared.unjudged(self._rows(rows))


def second_maximum_note(family: object, truncated: int) -> str | None:
    """Return a warning when ``family``'s likelihood can have more than one maximum, or ``None``.

    Clustered standard errors linearise each leave-one-cluster-out change around the full-fit
    maximum. ``ZIT`` can trade extra zeros against the Tweedie zero mass, and truncated
    ``TweedieLSS`` can trade unobserved zeros against its power; dropping one cluster can shift
    the fit to a different maximum, which those errors do not capture.
    """
    law = family_label(family)
    if law.startswith("ZIT"):
        rows, which = "", "the dispersion and the power"
    elif law == "TweedieLSS" and truncated:
        rows, which = " on truncated rows", "every parameter"
    else:
        return None
    return (
        f"cluster=: the likelihood of {law}{rows} can have more than one maximum, so dropping one "
        f"cluster can shift the fit to another. The standard errors of {which} do not account for "
        "that and can be several times too small. To check, refit without a large cluster's rows "
        "and compare the estimates."
    )


def shared_of(fitted: Any, covariance: Any = "fixed") -> JointNoise | None:
    """Return ``fitted``'s ``JointNoise``, or ``None`` without ``cluster=``.

    Also returns ``None`` when ``covariance`` is a caller-supplied matrix such as
    ``sandwich_covariance()``.
    """
    if not isinstance(covariance, str):
        return None
    return getattr(getattr(fitted, "fit_state", None), "shared_noise", None)
