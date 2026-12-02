"""Log scores of rows recorded under truncation or censoring, and their paired comparison.

A row observed only inside a window ``(lower, upper]`` has the truncated law
``f(y) / P(lower < Y <= upper)`` as its predictive law, and a censored row the
probability of the interval it was recorded in. Both are laws, so the
logarithmic score of either is strictly proper (Good 1952; Gneiting and Raftery
2007, *JASA* 102(477), section 4.1), and its mean difference between two models
estimates the difference of their Kullback-Leibler divergences from the rows'
law. Two models are compared by the paired mean of their per-row differences
and the standard error of that mean (Diebold and Mariano 1995, *JBES* 13(3)):
on held-out rows this is Vuong's (1989, *Econometrica* 57(2)) statistic for
non-nested models, taken out of sample. Rows are assumed independent.

The bounds belong to the rows, not to the model: each row is scored under the
window it was recorded in, whatever the model was fitted on. A model fitted on
truncated or censored rows is therefore refused rows given without bounds,
rather than reading every one of them as complete.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import EagerFrame, FrameLike, as_eager_frame
from superglm.distributional.checks.compare import (
    Comparison,
    _paired_summary,
    _segment_labels,
    _segment_table,
    compare_models,
)
from superglm.distributional.checks.scores import (
    _retained_log_score,
    _scoring_rows,
    _ScoringRows,
)
from superglm.distributional.model import DenseDistributionalModel
from superglm.distributional.observation import BoundPair, CensoredRows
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


def fitted_model(model: Any, label: str) -> DenseDistributionalModel:
    """The fitted revision of a ``SuperLSS``, or the internal model itself."""
    from superglm.distributional.api import SuperLSS

    if isinstance(model, SuperLSS):
        return model._require_fitted()
    if isinstance(model, DenseDistributionalModel):
        return model
    raise TypeError(
        f"{label} is a {type(model).__name__}; these scores read a fitted SuperLSS, so fit one "
        "with .fit() or .fit_reml() and pass it"
    )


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


def compare(
    a: Any,
    b: Any,
    X: FrameLike | EagerFrame,
    y: NDArray,
    *,
    which: Literal["log", "crps"] = "log",
    by: str | Sequence[Any] | NDArray | None = None,
    truncation: BoundPair = None,
    censored: CensoredRows = None,
    sample_weight: NDArray | None = None,
    offsets: Mapping[str, NDArray] | None = None,
    a_offsets: Mapping[str, NDArray] | None = None,
    b_offsets: Mapping[str, NDArray] | None = None,
) -> Comparison:
    """Compare two fitted models on the same rows by their paired score differences.

    The difference is ``score(a) - score(b)`` per row, so a negative mean favours
    ``a``. Its standard error is that of the paired mean (Diebold and Mariano
    1995), and ``t`` is their ratio; on held-out rows under the log score this is
    Vuong's (1989) statistic taken out of sample. The models' families may differ.

    Rows recorded under truncation or censoring are scored by the log score of
    their bounded law: a truncated row by its density over the probability of
    its window, a censored row by the probability of its interval, read as
    ``SuperLSS.fit`` reads ``truncation=`` and ``censored=``. A model fitted on
    bounded rows is refused rows given without bounds; pass
    ``truncation=(None, None)`` for rows from a complete source.

    Parameters
    ----------
    a, b : SuperLSS
        Fitted models, compared on the same rows.
    X : DataFrame
        The rows, with every column either model reads.
    y : array
        The response of each row.
    which : {"log", "crps"}, default="log"
        The proper score. The CRPS is for complete rows only.
    by : str or array, optional
        A column of ``X``, or one label per row, to split the comparison by.
    truncation : (lower, upper), optional
        The window each row was recorded in; ``None`` for an open side.
    censored : array, optional
        Per-row censoring flags, as in ``SuperLSS.fit``.
    sample_weight : array, optional
        Read under the models' declared weight semantics.
    offsets, a_offsets, b_offsets : mapping, optional
        Predictor offsets shared by both models, or each model's own; the two
        forms cannot be mixed.

    Returns
    -------
    Comparison
        ``overall`` holds ``mean_diff`` (per row, or per replicated row under
        frequency weights), ``se``, ``t`` and ``n``; ``by_segment`` the same per
        segment.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import superglm as sg
    >>> rng = np.random.default_rng(0)
    >>> claims = rng.lognormal(7.5, 0.9, 4000)
    >>> claims = claims[claims <= 25_000]
    >>> X = pd.DataFrame({"one": np.zeros(len(claims))})
    >>> train, test = slice(0, 2000), slice(2000, None)
    >>> fits = {}
    >>> for name, family in {"lognormal": sg.LogNormalLS(), "gamma": sg.GammaLS()}.items():
    ...     model = sg.SuperLSS(family, family.mean(), family.scale())
    ...     fits[name] = model.fit(X[train], claims[train], truncation=(None, 25_000))
    >>> result = sg.compare(
    ...     fits["lognormal"], fits["gamma"], X[test], claims[test], truncation=(None, 25_000)
    ... )
    >>> bool(result.overall["mean_diff"] < 0)  # the log-normal truth scores better
    True
    """
    if which not in ("log", "crps"):
        raise ValueError(f"unknown score {which!r}; compare scores 'log' or 'crps'")
    if offsets is not None and (a_offsets is not None or b_offsets is not None):
        raise ValueError("cannot mix shared offsets with model-specific a_offsets or b_offsets")
    a_fit, b_fit = fitted_model(a, "model a"), fitted_model(b, "model b")
    if which == "crps":
        for label, fitted in (("model a", a_fit), ("model b", b_fit)):
            require_bounds(fitted, label, truncation, censored)
        if truncation is not None or censored is not None:
            raise NotImplementedError(
                "the CRPS is defined here for complete rows only; compare truncated or censored "
                "rows with which='log'"
            )
        return compare_models(
            a_fit,
            b_fit,
            X,
            y,
            which="crps",
            by=by,
            sample_weight=sample_weight,
            offsets=offsets,
            a_offsets=a_offsets,
            b_offsets=b_offsets,
        )
    shared = offsets is not None
    scored, mass = paired_bounded_scores(
        (
            ("model a", a_fit, offsets if shared else a_offsets),
            ("model b", b_fit, offsets if shared else b_offsets),
        ),
        X,
        y,
        truncation=truncation,
        censored=censored,
        sample_weight=sample_weight,
    )
    differences = scored[0].values - scored[1].values
    segments = None
    if by is not None:
        rows = scored[0].rows
        labels = _segment_labels(by, as_eager_frame(X), rows.n_observations)[rows.positions]
        if np.any(pd.isna(labels)):
            raise ValueError("segment labels must not be missing")
        segments = _segment_table(labels, differences, mass)
    return Comparison(
        score="log",
        overall=_paired_summary(differences, mass),
        by_segment=segments,
        murphy=None,
    )


__all__ = ["BoundedScores", "bounded_log_scores", "compare", "paired_bounded_scores"]
