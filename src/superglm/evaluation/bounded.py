"""Log scores of rows recorded under truncation or censoring, paired across models.

A row observed only inside a window ``(lower, upper]`` has the truncated law
``f(y) / P(lower < Y <= upper)`` as its predictive law, and a censored row the
probability of the interval it was recorded in. Both are laws, so the
logarithmic score of either is strictly proper (Good 1952; Gneiting and Raftery
2007, *JASA* 102(477), section 4.1), and its mean difference between two models
estimates the difference of their Kullback-Leibler divergences from the rows'
law. :func:`superglm.compare` pairs two models' scores row by row and
:func:`superglm.score_ladder` ranks several (Diebold and Mariano 1995, *JBES*
13(3); on held-out rows Vuong's 1989 *Econometrica* 57(2) statistic for
non-nested models, taken out of sample). Rows are assumed independent.

The bounds belong to the rows, not to the model: each row is scored under the
window it was recorded in, whatever the model was fitted on. A model fitted on
truncated or censored rows is therefore refused rows given without bounds,
rather than reading every one of them as complete.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm.distributional.checks.scores import (
    _retained_log_score,
    _scoring_rows,
    _ScoringRows,
)
from superglm.distributional.model import DenseDistributionalModel
from superglm.distributional.observation import (
    BoundPair,
    CensoredRows,
    bounds_left_open,
    resolve_response_bounds,
    unvalidated_bound_arrays,
)
from superglm.distributional.weights import UnsupportedLikelihoodContractError


@dataclass(frozen=True)
class BoundedScores:
    """One model's log score per retained row, read under the rows' bounds.

    ``values`` is the score of one replicated observation of each retained row;
    ``rows.aggregation_mass`` is how many observations a row stands for (its
    frequency weight, or one under prior weights).
    """

    values: NDArray[np.float64]
    rows: _ScoringRows

    @property
    def positions(self) -> NDArray[np.intp]:
        """The retained rows' places among the rows given."""
        return np.asarray(self.rows.positions, dtype=np.intp)

    @property
    def observation_mass(self) -> NDArray[np.float64]:
        """Independent-observation multiplicity per row: frequency counts, else ones."""
        if self.rows.resolved.provenance.contract.semantics == "frequency":
            return self.rows.aggregation_mass
        return np.ones(len(self.rows.positions), dtype=np.float64)

    @property
    def n_input(self) -> int:
        """The rows given, retained or not."""
        return int(self.rows.n_observations)


def fitted_model(model: Any, label: str) -> DenseDistributionalModel:
    """The fitted revision of a ``SuperLSS``, or the internal model itself."""
    from superglm.distributional.api import SuperLSS

    if isinstance(model, SuperLSS):
        return model._require_fitted()
    if isinstance(model, DenseDistributionalModel):
        return model
    raise TypeError(
        f"{label} is a {type(model).__name__}; the log score under truncation= and censored= "
        "reads a SuperLSS, so pass one fitted with .fit() or .fit_reml()"
    )


def support_floor(families: Sequence[Any]) -> float:
    """Return the largest lower truncation bound below which none of ``families`` places mass."""
    from superglm.distributional.family import point_masses
    from superglm.evaluation._law import _lss_support_lower

    floor = np.inf
    for family in families:
        lower = _lss_support_lower(family)
        atom = lower in point_masses(family)
        floor = min(floor, np.nextafter(lower, -np.inf) if atom else lower)
    return floor


def rows_bounded(
    truncation: BoundPair,
    censored: CensoredRows,
    n_rows: int,
    scored: NDArray[np.bool_] | None,
    floor: float,
    y: Any,
) -> bool:
    """Whether the bounds given for ``n_rows`` rows may leave a scored row truncated or censored.

    They are read by the parser ``SuperLSS.fit`` and ``SuperLSS.scores`` use, which refuses
    a malformed pair in its own words. Rows whose every truncation side is open and every
    flag uncensored are complete: ``truncation=(None, None)``, ``(-inf, inf)`` and
    ``censored=False`` each say so. ``scored`` marks the rows a score reads (those of
    positive weight); a row it leaves out, as the scorer leaves it out, does not make the
    rows bounded. A lower truncation bound at or below ``floor`` (the scoring laws' lower
    support end) cuts off no probability mass once every ``y`` lies inside the given bounds.
    Any other bounds are read row by row where the rows are scored.
    """
    arrays = unvalidated_bound_arrays(truncation, censored, n_rows)
    if arrays is not None and scored is not None:
        arrays = (arrays[0][scored], arrays[1][scored], arrays[2][scored])
    if floor == -np.inf or bounds_left_open(arrays):
        return not bounds_left_open(arrays)
    rows = np.arange(n_rows) if scored is None else np.flatnonzero(scored)
    outcomes = np.broadcast_to(np.asarray(y, dtype=np.float64), (n_rows,))[rows]
    bounds = resolve_response_bounds(outcomes, arrays, rows)
    bounds = None if bounds is None else bounds.on_support(floor)
    return bounds is not None and bool(len(bounds.truncated_rows()) + len(bounds.censored_rows()))


def require_bounds(
    fitted: DenseDistributionalModel,
    label: str,
    truncation: BoundPair,
    censored: CensoredRows,
) -> None:
    """Refuse a model fitted on bounded rows when the call gives its rows no bounds."""
    if truncation is not None or censored is not None:
        return
    state = fitted.fit_state
    truncated, censored_rows = state.truncated_row_count, state.censored_row_count
    if truncated + censored_rows == 0:
        return
    raise ValueError(
        f"{label} was fitted with {truncated} truncated and {censored_rows} censored rows, so "
        "its log score depends on the bounds each scored row was recorded under, and none were "
        "given; pass truncation= and censored= for these rows as at fit time, or "
        "truncation=(None, None) for rows from a complete source"
    )


def bounded_log_scores(
    model: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    truncation: BoundPair = None,
    censored: CensoredRows = None,
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    label: str = "the model",
) -> BoundedScores:
    """Score each row by ``-log`` of its predictive law under the rows' bounds.

    ``truncation`` and ``censored`` are read as ``SuperLSS.fit`` reads them; a
    truncated row scores ``-log f(y) + log P(window)`` and a censored row
    ``-log P(interval)``. Weights follow the model's declared contract, and a
    zero-weight row is left out. A model fitted on bounded rows needs bounds
    here (see :func:`require_bounds`).
    """
    fitted = fitted_model(model, label)
    require_bounds(fitted, label, truncation, censored)
    rows = _scoring_rows(
        fitted,
        as_eager_frame(X),
        y,
        sample_weight=sample_weight,
        offsets=offsets,
        truncation=truncation,
        censored=censored,
    )
    # The likelihood reports count x unit score under frequency weights; one
    # replicated observation's score is that over the count.
    values = _retained_log_score(fitted, rows) / rows.aggregation_mass
    unusable = int(np.count_nonzero(~np.isfinite(values)))
    if unusable:
        raise ValueError(
            f"{label} scored {unusable} of {len(values)} rows non-finite under the log score; a "
            "mean over those rows would compare nothing"
        )
    return BoundedScores(values=values, rows=rows)


def paired_bounded_scores(
    models: Sequence[tuple[str, Any, Mapping[str, NDArray] | None]],
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    truncation: BoundPair,
    censored: CensoredRows,
    sample_weight: NDArray | None,
) -> tuple[list[BoundedScores], NDArray[np.float64]]:
    """Score several models on the same retained rows; return the scores and their mass.

    Each entry is ``(label, model, offsets)``. Models whose declared weight
    semantics differ are paired only on unit weights, where both readings agree.
    """
    frame = as_eager_frame(X)
    scored = [
        bounded_log_scores(
            model,
            frame,
            y,
            truncation=truncation,
            censored=censored,
            sample_weight=sample_weight,
            offsets=model_offsets,
            label=label,
        )
        for label, model, model_offsets in models
    ]
    semantics = {score.rows.resolved.provenance.contract.semantics for score in scored}
    if len(semantics) > 1 and not all(s.rows.resolved.provenance.all_unit for s in scored):
        raise UnsupportedLikelihoodContractError(
            "these models read sample_weight differently (prior weights scale a row's law, "
            "frequency weights replicate it), so non-unit weights pair no common rows; fit them "
            "under one weight semantics or compare on unit weights"
        )
    first = scored[0].rows
    for score in scored[1:]:  # pragma: no cover - one contract keeps the same rows and mass
        if not (
            np.array_equal(first.positions, score.rows.positions)
            and np.array_equal(first.aggregation_mass, score.rows.aggregation_mass)
        ):
            raise RuntimeError("weight resolution retained different rows for two models")
    return scored, first.aggregation_mass


__all__ = ["BoundedScores", "bounded_log_scores", "paired_bounded_scores", "rows_bounded"]
