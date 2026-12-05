"""What a fitted splice reads of a split's rows: its pieces' terms, and whether it can score them.

:func:`splice_rows_reason` is a splice's :func:`~superglm.editor.lss.validation.lss_rows_reason`,
the one refusal every check gives a split before reading it. :func:`splice_predictors` lists the
terms of every piece under the splice's own predictor names, so the checks find the inputs they
group by, and the inputs read by level, across the body, the chance above and the tail.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from superglm.distributional.weights import LikelihoodWeightError, resolve_likelihood_weights
from superglm.editor.lss.validation import labels_reason
from superglm.editor.splice.view import SpliceModelView

COUNTS = (
    "The {split} split cannot be scored with its counts: a splice reads each row's count as a "
    "whole number of rows, zero or more, with at least one row counted. Pass whole counts, as "
    "the splice was fitted with, or the split without counts."
)
AMOUNTS = (
    "The {split} split cannot be scored: {rows:,} of its counted rows hold an amount that is not "
    "a positive number, and a splice reads only positive amounts. Remove those rows from the "
    "split, or give them a count of zero, to score it."
)


class _Compiled(NamedTuple):
    """The chance above's terms, as a SuperLSS's compiled predictor holds its own."""

    specs: Mapping[str, Any]
    interaction_specs: Mapping[str, Any]
    feature_order: Sequence[str]


class SplicePredictor(NamedTuple):
    """One predictor of a splice's pieces: ``name`` is the splice's ``offsets=`` key for it
    (``body.mean``, ``exceedance``, ``tail.scale``), ``compiled`` its terms (``specs``,
    ``interaction_specs`` and ``feature_order``)."""

    name: str
    compiled: Any


def splice_predictors(fitted: Any) -> tuple[SplicePredictor, ...]:
    """Every predictor of the pieces of ``fitted``, a splice's reading
    (:class:`~superglm.distributional.splice_law.SplicedFit`), in piece order: the body's and the
    tail's compiled predictors as they are, the chance above as one predictor of its own terms.
    Tail shape terms are listed too: they read the rows, though the editor never opens them."""
    splice = fitted.splice

    def modelled(piece: str) -> list[SplicePredictor]:
        model = getattr(splice, f"{piece}_")._require_fitted()
        return [SplicePredictor(f"{piece}.{p.name}", p.compiled) for p in model.compiled_predictors]

    glm = splice.exceedance_
    chance = (
        []
        if glm is None
        else [
            SplicePredictor(
                "exceedance",
                _Compiled(glm._specs, glm._interaction_specs, tuple(glm._feature_order)),
            )
        ]
    )
    return (*modelled("body"), *chance, *modelled("tail"))


def splice_rows_reason(model: Any, dataset: Any, fitted: Any = None) -> str | None:
    """Why a splice (or the editor's view of one) cannot read ``dataset``'s rows as fitted; None
    if it can.

    A splice reads whole counts and a positive amount on every row of positive count, as
    :meth:`~superglm.Splice.scores` refuses otherwise. Then a term of any piece that reads its
    column as labels may refuse a value when it predicts, a missing one or a level its fit never
    saw: each is asked by its own prediction rule (:func:`labels_reason`), over the pieces of
    ``fitted``, the splice's reading as a caller captured it (the splice's own by default).
    """
    from superglm.distributional.splice_law import SplicedFit  # loaded with any splice

    splice = model.splice if isinstance(model, SpliceModelView) else model
    fitted = SplicedFit.of(splice) if fitted is None else fitted
    contract = fitted.fit_state.weight_contract
    y = np.asarray(dataset.y, dtype=np.float64).ravel()
    try:
        counted = resolve_likelihood_weights(
            dataset.sample_weight, n_observations=y.size, contract=contract
        ).input_positions
    except LikelihoodWeightError:
        return COUNTS.format(split=dataset.label)
    amounts = y[counted]
    with np.errstate(invalid="ignore"):
        refused = int(np.count_nonzero(~(np.isfinite(amounts) & (amounts > 0.0))))
    if refused:
        return AMOUNTS.format(split=dataset.label, rows=refused)
    return labels_reason(splice_predictors(fitted), contract, dataset)


__all__ = ["AMOUNTS", "COUNTS", "SplicePredictor", "splice_predictors", "splice_rows_reason"]
