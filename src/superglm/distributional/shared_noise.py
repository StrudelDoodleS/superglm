"""NEON: what a ``SuperLSS`` fitted with ``cluster=`` keeps, and what its readers ask of it.

``JointNoise`` holds the covariances over the coefficients of every parameter at once and one
``SharedNoise`` a parameter. A reader takes ``errors`` for standard errors, bands and draws,
``tests`` for tests of a term, and Student's t from ``reach`` (a row's predictor), ``stretch`` (its
draws) or ``freedom`` (coefficients); ``unjudged`` says where a single cluster settles the number.

Not here: how they are measured (``distributional.cluster_fit``) and the formulas behind each
parameter's degrees of freedom (``model.shared_noise``).
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from superglm.distributional.prediction_design import DesignRows
    from superglm.model.shared_noise import SharedNoise


@dataclass(frozen=True)
class JointNoise:
    """NEON: the shared noise of a finished fit, over the stacked coefficients of its layout.

    ``errors`` is the covariance for errors, bands and draws; ``tests`` leaves out the allowance for
    not knowing the smoothing; ``scatter`` is the clusters' own part, a term's covariance when it
    has no effect. ``parameters`` holds each parameter's ``SharedNoise`` over its own ``(intercept,
    slopes)`` and ``places`` its coefficients, less its intercept's place where it has none.
    ``steps`` counts the refits of the search and ``settled`` is ``None`` without a search.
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

    @property
    def warning(self) -> str | None:
        """NEON: what a fit on few clusters says once, as ``SuperGLM`` says it, or ``None``."""
        from superglm.model.cluster_ops import few_clusters_note

        carried = {name: n for own in self.parameters for name, n in own.carried.items()}
        return few_clusters_note(self, carried, self.silent)

    @property
    def silent(self) -> NDArray[np.bool_]:
        """NEON: Flag the coefficients that move along a direction one cluster settles."""
        return np.concatenate([self.of(k).silent for k in range(len(self.parameters))])

    def facts(self, names: Sequence[str]) -> dict[str, Any]:
        """NEON: Return what ``SuperGLM.summary()["clusters"]`` holds, its noise factors and equal
        clusters under each parameter of ``names``."""
        pairs = list(zip(names, self.parameters, strict=True))
        return {
            "column": self.column,
            "labels": self.labels,
            "horizon": self.horizon,
            "noise": {name: dict(own.factors) for name, own in pairs},
            "equal_clusters": {name: dict(own.carried) for name, own in pairs},
        }

    def of(self, k: int) -> OwnNoise:
        """NEON: Return what parameter ``k``'s design rows ask."""
        return OwnNoise(self.parameters[k], *self.places[k])

    def freedom(self, columns: Any) -> float:
        """NEON: Return the degrees of freedom behind the coefficients ``columns``, the fewest."""
        return float(np.min(self.each_freedom(columns), initial=np.inf))

    def each_freedom(self, columns: Any) -> NDArray[np.float64]:
        """NEON: Return the degrees of freedom behind each of the coefficients ``columns``."""
        found = [
            shared.each_freedom(np.arange(int(not own), len(shared.clusters)))
            for shared, (_, own) in zip(self.parameters, self.places, strict=True)
        ]
        return np.concatenate(found)[np.asarray(columns, dtype=np.intp)]

    def scatter_test(self, beta: NDArray[np.float64], at: slice) -> tuple[float, float]:
        """NEON: Return ``(statistic, p_value)`` of a term every direction of which is penalised.

        The Wald statistic on ``tests`` against the mixture its own null covariance ``scatter``
        implies (Wood, *Biometrika* 100, 2013, section 2.4), on the degrees of freedom behind it.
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
        """NEON: Return the p-value of a Wald statistic on ``size`` of the coefficients ``columns``,
        Hotelling's F on the degrees of freedom behind them."""
        from superglm.inference.coef_tables import _block_tail

        return _block_tail(statistic, size, self.freedom(columns))

    def unjudged(self, rows: DesignRows) -> NDArray[np.bool_]:
        """NEON: Flag contrasts over every coefficient that a single cluster settles."""
        found = np.zeros(rows.shape[0], dtype=np.bool_)
        for k, (at, _) in enumerate(self.places):
            found |= self.of(k).unjudged(rows.part(at))
        return found


@dataclass(frozen=True)
class OwnNoise:
    """NEON: one parameter's ``SharedNoise``, asked with rows over its own coefficients ``at``."""

    shared: SharedNoise
    at: slice
    intercept: bool

    def _rows(self, rows: DesignRows) -> DesignRows:
        """NEON: ``rows`` with an empty column in the place of an intercept the parameter lacks."""
        if self.intercept:
            return rows
        levels = tuple(np.where(level >= 0, level + 1, -1) for level in rows.levels)
        return replace(rows, columns=rows.columns + 1, levels=levels, width=rows.width + 1)

    @property
    def silent(self) -> NDArray[np.bool_]:
        """NEON: Flag its coefficients that move along a direction one cluster settles."""
        return self.shared.silent[int(not self.intercept) :]

    def mean_freedom(self, row: NDArray[np.float64]) -> float:
        """NEON: Return the degrees of freedom of the intercept plus ``row`` on the slopes."""
        return self.shared.mean_freedom(row[int(self.intercept) :])

    def reach(self, rows: DesignRows, alpha: float) -> NDArray[np.float64]:
        """NEON: Return each row's two-sided Student's t quantile at level ``1 - alpha``."""
        return self.shared.reach(self._rows(rows), alpha)

    def unjudged(self, rows: DesignRows) -> NDArray[np.bool_]:
        """NEON: Flag the rows that a single cluster settles."""
        return self.shared.unjudged(self._rows(rows))


def shared_of(fitted: Any, covariance: Any = "fixed") -> JointNoise | None:
    """NEON: Return the fit's ``JointNoise``, or ``None`` without ``cluster=`` or where the caller
    brings a covariance of its own (``sandwich_covariance()``)."""
    if not isinstance(covariance, str):
        return None
    return getattr(getattr(fitted, "fit_state", None), "shared_noise", None)


def refuse_shared(model: Any, what: str) -> None:
    """NEON: Raise ``NotImplementedError`` where a ``SuperLSS`` was made with ``cluster=`` and ``what``
    does not read it yet, rather than show numbers for rows that share nothing."""
    column = getattr(model, "_cluster", None)
    if column is not None and hasattr(model, "_weight_contract"):
        raise NotImplementedError(
            f"NEON: {what} does not yet read a SuperLSS with cluster= (cluster={column!r}): its "
            "errors would be those of rows that share nothing."
        )
