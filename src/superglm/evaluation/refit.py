"""How much of an edit a refit undid.

An edit moves some rows' predictions, ``delta = log mu_edited - log mu_original``. Refitting
the other terms with the edited curves held fixed (the editor's "Refit offsets") moves them
again, ``r = log mu_refit - log mu_edited``. To first order the refit is one weighted
least-squares step of the other terms on the edit's change, so ``r`` is minus the projection
of ``delta`` onto the other terms, in the fit's own metric: the omitted-variable projection.
The share of the edit the refit undid is therefore minus the weighted slope of ``r`` on
``delta`` through the origin,

    share = - sum W delta r / sum W delta^2,

0 when the refit leaves the edit alone, 1 when it undoes it (the refit modelled the edit's
effect back through the other terms). The weights are the Fisher information of each row's
log mean at the original fit, ``W = w mu^2 / V(mu)``: the metric a log-scale refit projects
in (``w mu`` for a Poisson model, ``w`` for a Gamma model, ``w mu^(2 - p)`` for a Tweedie
model). The standard error is that of the weighted regression's slope, which says how far a
single share describes every row. A model fitted under frequency weights reads each row as
that many identical rows, so its slope's degrees of freedom count them, as the expanded rows'
regression does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm.evaluation.forecast import _retained_glm_rows
from superglm.solvers.dispersion import model_weight_semantics


@dataclass(frozen=True, eq=False)
class RefitUndo:
    """The share of an edit a refit undid.

    ``share`` is minus the weighted slope of the refit's change in log prediction on the
    edit's change (0: the refit left the edit alone; 1: it undid it), ``se`` the slope's
    weighted least-squares standard error, ``weights`` the weight of each row used, and
    ``n_rows`` the rows read, frequency weights counted. ``to_json`` carries every field but
    the weights.
    """

    share: float
    se: float
    weights: NDArray[np.float64]
    n_rows: int
    kind: str = "refit_undo"
    schema_version: int = 1

    def to_json(self) -> dict[str, Any]:
        """The share, its standard error and the rows read, as plain JSON values."""
        return {
            "kind": self.kind,
            "schema_version": int(self.schema_version),
            "share": float(self.share) if np.isfinite(self.share) else None,
            "se": float(self.se) if np.isfinite(self.se) else None,
            "n_rows": int(self.n_rows),
        }


def _row_count(candidates: tuple[Any, ...], X: Any) -> int:
    """The input rows: those of ``X``, or of the first candidate given as predictions."""
    if X is not None:
        return len(X)
    for candidate in candidates:
        if not hasattr(candidate, "predict"):
            return len(np.asarray(candidate))
    raise ValueError("X is required to predict from a model")


def _predicted(model: Any, X: Any, offset: Any, positions: NDArray[np.intp], n: int) -> NDArray:
    """A model's predictions on the rows ``positions`` (``X`` and ``offset`` already cut to
    them); anything without ``predict`` is predictions already, one per input row."""
    if not hasattr(model, "predict"):
        values = np.asarray(model, dtype=np.float64)
        if values.shape != (n,):
            raise ValueError("the three models must predict the same rows")
        return values[positions]
    if X is None:
        raise ValueError("X is required to predict from a model")
    return np.asarray(model.predict(X, offset), dtype=np.float64)


def refit_undo(
    original: Any,
    edited: Any,
    refit: Any,
    X: Any = None,
    *,
    sample_weight: Any = None,
    offset: Any = None,
    power: float | None = None,
) -> RefitUndo:
    """Return the share of an edit that a refit of the other terms undid.

    Parameters
    ----------
    original, edited, refit : SuperGLM or array-like
        The model as fitted, the model as edited, and the edited model refitted with the
        edited curves held fixed; or each one's predicted means on the rows.
    X : DataFrame, optional
        The rows, required when any of the three is a model.
    sample_weight : array-like, optional
        The rows' weights, read as ``original`` reads them: prior weights (exposure), or under
        a model fitted with ``weight_semantics="frequency"`` that many identical rows each;
        predictions given as arrays read prior weights. Rows of weight zero are left out.
    offset : array-like, optional
        A prediction offset shared by the three models.
    power : float, optional
        The variance power ``p`` of ``V(mu) = mu^p`` when ``original`` is an array; read from
        the model's family otherwise.

    Returns
    -------
    RefitUndo
        ``share`` (0 to 1 in the usual case), ``se``, ``weights`` and ``n_rows``.

    Raises
    ------
    ValueError
        When the edit changes no prediction, so there is no share to read, or a prediction on
        a row of positive weight is not positive and finite.

    Examples
    --------
    >>> import numpy as np
    >>> from superglm.evaluation import refit_undo
    >>> original = np.array([0.1, 0.2, 0.4, 0.8])
    >>> edited = original * np.array([1.0, 1.0, 1.5, 1.5])
    >>> refit = edited * np.array([1.0, 1.0, 1.5, 1.5]) ** -0.5
    >>> round(refit_undo(original, edited, refit, power=1.0).share, 12)
    0.5
    """
    n = _row_count((original, edited, refit), X)
    weight = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if weight.shape != (n,) or not np.all(np.isfinite(weight) & (weight >= 0.0)):
        raise ValueError("sample_weight must give one finite nonnegative weight per row")
    # A row of weight zero carries no mass, so it is never predicted: its unseen level or
    # missing value cannot stop the share.
    weighted = np.flatnonzero(weight > 0.0)
    if X is not None:
        X, offset = _retained_glm_rows(X, offset, n, weighted)
    base = _predicted(original, X, offset, weighted, n)
    changed = _predicted(edited, X, offset, weighted, n)
    moved = _predicted(refit, X, offset, weighted, n)
    if base.shape != changed.shape or base.shape != moved.shape:
        raise ValueError("the three models must predict the same rows")
    for name, values in (("original", base), ("edited", changed), ("refit", moved)):
        if not np.all(np.isfinite(values) & (values > 0.0)):
            raise ValueError(
                f"the {name} model's predictions must be positive and finite on every row of "
                "positive weight: a share is read on the log scale"
            )
    if power is not None:
        variance = np.power(base, float(power))
    elif not hasattr(original, "predict"):
        raise ValueError("pass power=, the variance power of V(mu) = mu^p, with predicted means")
    else:
        variance = np.asarray(original._distribution.variance(base), dtype=np.float64)
    information = np.zeros(n)
    information[weighted] = weight[weighted] * base**2 / variance
    kept = information[weighted] > 0.0
    delta = np.log(changed[kept]) - np.log(base[kept])
    response = np.log(moved[kept]) - np.log(changed[kept])
    w = information[weighted][kept]
    spread = float(np.dot(w, delta * delta))
    if not spread > 0.0:
        raise ValueError("the edit changes no prediction on these rows, so nothing was undone")
    slope = float(np.dot(w, delta * response)) / spread
    residual = response - slope * delta
    rows = float(np.count_nonzero(kept))
    if hasattr(original, "predict") and model_weight_semantics(original) == "frequency":
        rows = float(np.sum(weight[weighted][kept]))
    se = (
        float(np.sqrt(np.dot(w, residual * residual) / (rows - 1.0) / spread))
        if rows > 1.0
        else float("nan")
    )
    return RefitUndo(share=-slope, se=se, weights=information, n_rows=int(round(rows)))


__all__ = ["RefitUndo", "refit_undo"]
