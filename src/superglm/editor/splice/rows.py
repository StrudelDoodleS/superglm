"""What a fitted splice reads of a split's rows: its pieces' terms, and whether it can score them.

:func:`splice_rows_reason` is a splice's :func:`~superglm.editor.lss.validation.lss_rows_reason`,
the one refusal every check gives a split before reading it, and :func:`splice_outcomes` the
split's amounts as the checks then hand them to the library. Both read the rows as
:meth:`~superglm.Splice.scores` reads them: labels and row order first, then the rows of
positive count, and only then those rows' amounts, inputs and offsets, so a row of count zero
may hold anything. :func:`splice_predictors` lists the terms of every piece under the splice's
own predictor names, so the checks find the inputs they group by, and the inputs read by level,
across the body, the chance above and the tail.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm.distributional.offsets import offset_columns, prediction_offsets
from superglm.distributional.prediction_design import _required_columns
from superglm.distributional.response import unvalidated_response
from superglm.distributional.weights import LikelihoodWeightError, resolve_likelihood_weights
from superglm.editor.evaluation import _SPLIT_LABELS, NO_ROWS
from superglm.editor.lss.validation import _label_readers, labels_reason
from superglm.editor.splice.summary import piece_words
from superglm.editor.splice.view import SpliceModelView
from superglm.model.input_validation import validate_x_columns
from superglm.offset_input import OFFSET as OFFSET_COLUMN

COUNTS = (
    "The {split} split cannot be scored with its counts: a splice reads each row's count as a "
    "whole number of rows, zero or more, with at least one row counted. Pass whole counts, as "
    "the splice was fitted with, or the split without counts."
)
CASE_WEIGHTS = (
    "The {split} split cannot be scored with its weights: case weights must be finite and "
    "nonnegative, with at least one positive weight. Pass valid case weights, or the split "
    "without weights."
)
PRIOR_WEIGHTS = (
    "The {split} split cannot be scored with its weights: a splice under prior weight semantics "
    "admits unit weights (0 or 1) only, with at least one row of weight 1. Pass unit weights, "
    "or fit under case or replication weight semantics."
)
AMOUNTS = (
    "The {split} split cannot be scored: {rows:,} of its counted rows hold an amount that is not "
    "a positive number, and a splice reads only positive amounts. Remove those rows from the "
    "split, or give them a count of zero, to score it."
)
NOT_NUMBERS = (
    "The {split} split cannot be scored: some of its counted rows hold an amount that is not a "
    "number, and a splice reads only positive amounts. Remove those rows from the split, or "
    "give them a count of zero, to score it."
)
ORDER = (
    "The {split} split cannot be scored: its {what} are labelled in another order than its "
    "rows. Pass them in the rows' order, or without labels."
)
MISSING_INPUT = (
    "The {split} split cannot be scored: it has no column {column!r}, which the model for the "
    "{piece} reads. "
    "Pass a split that holds it."
)
NOT_FINITE_INPUT = (
    "The {split} split cannot be scored: its column {column!r}, which the model for the "
    "{piece} reads as a number, holds a value on some counted rows that is missing, infinite "
    "or not a number. "
    "Fill those values in, or give those rows a count of zero, to score it."
)
OFFSET = (
    "The {split} split cannot be scored: the splice cannot read its offset {name!r} on the "
    "counted rows, which needs one finite number for each row, in the rows' order. Pass the "
    "offset in that form to score it."
)


class _Compiled(NamedTuple):
    """The chance above's terms, as a SuperLSS's compiled predictor holds its own. Its own
    offset column (``OFFSET``) is not among them: SuperGLM builds it from the offset."""

    specs: Mapping[str, Any]
    interaction_specs: Mapping[str, Any]
    feature_order: Sequence[str]
    interaction_order: Sequence[str]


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
                _Compiled(
                    {name: spec for name, spec in glm._specs.items() if name != OFFSET_COLUMN},
                    glm._interaction_specs,
                    tuple(name for name in glm._feature_order if name != OFFSET_COLUMN),
                    tuple(glm._interaction_specs),
                ),
            )
        ]
    )
    return (*modelled("body"), *chance, *modelled("tail"))


def splice_rows_reason(model: Any, dataset: Any, fitted: Any = None) -> str | None:
    """Why a splice (or the editor's view of one) cannot read ``dataset``'s rows as fitted; None
    if it can.

    The rows are read as :meth:`~superglm.Splice.scores` reads them, each problem in its own
    sentence, in this order: amounts and counts labelled in the rows' order (``ORDER``); whole
    counts (``COUNTS``); then on the rows of positive count alone, an amount that is a positive
    number (``NOT_NUMBERS``, ``AMOUNTS``), every column a piece reads (``MISSING_INPUT``), a
    finite value of every column a piece reads as a number (``NOT_FINITE_INPUT``, by the rule a
    fitted SuperGLM's prediction checks its columns with), and every offset as prediction
    resolves it (``OFFSET``). Last, a term of any piece that reads its column as labels may
    refuse a value, a missing one or a level its fit never saw: each is asked by its own
    prediction rule (:func:`labels_reason`). The pieces are those of ``fitted``, the splice's
    reading as a caller captured it (the splice's own by default).
    """
    from superglm.distributional.splice import _aligned  # loaded with any splice
    from superglm.distributional.splice_law import SplicedFit

    splice = model.splice if isinstance(model, SpliceModelView) else model
    fitted = SplicedFit.of(splice) if fitted is None else fitted
    split = dataset.label
    frame = as_eager_frame(dataset.X)
    if not len(frame):
        return NO_ROWS
    for what, values in (("amounts", dataset.y), ("counts", dataset.sample_weight)):
        try:
            _aligned(frame, values, what)
        except ValueError:
            return ORDER.format(split=split, what=what)
    contract = fitted.fit_state.weight_contract
    try:
        resolved = resolve_likelihood_weights(
            dataset.sample_weight, n_observations=len(frame), contract=contract
        )
    except LikelihoodWeightError:
        left_out = getattr(dataset, "left_out", None)
        # Every counted row left out as one some piece cannot read (``levels.readable_split``).
        if left_out is not None and not np.any(np.asarray(dataset.sample_weight) > 0):
            return left_out
        if contract.semantics == "case":
            return CASE_WEIGHTS.format(split=split)
        if contract.semantics == "prior":
            return PRIOR_WEIGHTS.format(split=split)
        return COUNTS.format(split=split)
    if contract.semantics == "prior" and not resolved.provenance.all_unit:
        return PRIOR_WEIGHTS.format(split=split)
    counted = resolved.input_positions
    try:
        amounts = _counted_amounts(splice, dataset, counted)
    except (TypeError, ValueError, OverflowError):
        return NOT_NUMBERS.format(split=split)
    with np.errstate(invalid="ignore"):
        refused = int(np.count_nonzero(~(np.isfinite(amounts) & (amounts > 0.0))))
    if refused:
        return AMOUNTS.format(split=split, rows=refused)
    predictors = splice_predictors(fitted)
    kept = frame if len(counted) == len(frame) else as_eager_frame(frame.take_rows(counted))
    return (
        _inputs_reason(splice, predictors, frame, kept, split)
        or _offsets_reason(splice, dataset, frame, kept, counted)
        or labels_reason(predictors, contract, dataset)
    )


def counts_order_reason(name: str, data: Any) -> str | None:
    """``ORDER`` for the split tuple ``data`` of the editor's ``{name}_data`` whose counts are
    labelled in another order than its rows; None otherwise. Asked of the counts as the caller
    passed them, before the editor reads them as an array and drops their labels."""
    from superglm.distributional.splice import _aligned  # loaded with any splice

    if not isinstance(data, tuple | list) or len(data) < 3 or data[2] is None:
        return None
    try:
        _aligned(as_eager_frame(data[0]), data[2], "counts")
    except ValueError:
        return ORDER.format(split=_SPLIT_LABELS.get(name, name.title()), what="counts")
    return None


def _counted_amounts(splice: Any, dataset: Any, counted: NDArray) -> NDArray[np.float64]:
    """The amounts of ``dataset``'s rows of positive count, ``counted``, read as
    :meth:`~superglm.Splice.scores` reads them: the response's shape is checked over every
    row, and only the counted rows' values are converted to numbers."""
    family = splice._config.body.family
    raw = np.asarray(unvalidated_response(dataset.y, family=family, n_rows=dataset.n_obs))
    return np.asarray(raw[counted], dtype=np.float64)


def splice_outcomes(fitted: Any, dataset: Any) -> NDArray[np.float64]:
    """``dataset``'s amounts, one per row, as the checks hand them to the library once
    :func:`splice_rows_reason` takes the split: each counted row's amount, read as
    :meth:`~superglm.Splice.scores` reads it, and ``NaN`` on every row of count zero, which no
    reader keeps. ``fitted`` is the splice's reading
    (:class:`~superglm.distributional.splice_law.SplicedFit`)."""
    counted = resolve_likelihood_weights(
        dataset.sample_weight,
        n_observations=dataset.n_obs,
        contract=fitted.fit_state.weight_contract,
    ).input_positions
    outcomes = np.full(dataset.n_obs, np.nan)
    outcomes[counted] = _counted_amounts(fitted.splice, dataset, counted)
    return outcomes


def _inputs_reason(
    splice: Any, predictors: Sequence[SplicePredictor], frame: Any, kept: Any, split: str
) -> str | None:
    """A column a piece reads that the split lacks, then one it reads as a number whose value
    on a counted row (``kept``) is not a finite number: by a fitted SuperGLM's own rule for its
    columns (``validate_x_columns``), and as a number whatever the column's type, since what a
    term reads decides it. A column read as labels is left to :func:`labels_reason`."""
    readers: dict[Any, str] = {}
    for predictor in predictors:
        piece = piece_words(predictor.name.partition(".")[0])
        # A splice predictor holds ``compiled`` as a compiled predictor does: all it reads.
        for column in _required_columns((predictor,)):  # ty: ignore[invalid-argument-type]
            readers.setdefault(column, piece)
    for column, piece in _offset_columns(splice):
        readers.setdefault(column, piece_words(piece))
    present = set(frame.columns)
    missing = next((column for column in readers if column not in present), None)
    if missing is not None:
        return MISSING_INPUT.format(split=split, column=missing, piece=readers[missing])
    labelled = {column for column, _ in _label_readers(predictors)}
    for column, piece in readers.items():
        if column in labelled:
            continue
        try:
            validate_x_columns(kept, (column,))
            numbers = kept.column_array(column, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return NOT_FINITE_INPUT.format(split=split, column=column, piece=piece)
        if not np.all(np.isfinite(numbers)):
            return NOT_FINITE_INPUT.format(split=split, column=column, piece=piece)
    return None


def _offset_columns(splice: Any) -> list[tuple[str, str]]:
    """Each column a piece's declared offsets read, with the piece."""
    declared = {
        piece: getattr(splice, f"{piece}_")._require_fitted().fit_state.predictor_templates
        for piece in ("body", "tail")
    }
    if splice.exceedance_ is not None:
        declared["exceedance"] = (splice._config.exceedance_offset,)
    return [
        (column, piece)
        for piece, templates in declared.items()
        for column in offset_columns(templates)
    ]


def _offsets_reason(
    splice: Any, dataset: Any, frame: Any, kept: Any, counted: NDArray
) -> str | None:
    """The first offset, by the splice's ``offsets=`` key, that prediction cannot resolve on
    the counted rows (``kept``): each supplied one read over every row as
    :meth:`~superglm.Splice.scores` reads it (``_kept_offset``), then each piece's predictors
    resolved from their declared columns and those values (``prediction_offsets``), and the
    chance above's as the splice resolves it."""
    from superglm.distributional.splice import _kept_offset

    kept_offsets: dict[str, Any] = {}
    for name, value in (dataset.offset or {}).items():
        try:
            kept_offsets[name] = _kept_offset(frame, name, value, counted)
        except ValueError:
            return OFFSET.format(split=dataset.label, name=name)
    for piece in ("body", "tail"):
        state = getattr(splice, f"{piece}_")._require_fitted().fit_state
        for template in state.predictor_templates:
            name = f"{piece}.{template.name}"
            replacement = {template.name: kept_offsets[name]} if name in kept_offsets else None
            try:
                prediction_offsets((template,), kept, replacement)
            except ValueError:
                return OFFSET.format(split=dataset.label, name=name)
    if splice.exceedance_ is not None:
        try:
            splice._exceedance_offset(kept, kept_offsets)
        except ValueError:
            return OFFSET.format(split=dataset.label, name="exceedance")
    return None


__all__ = [
    "AMOUNTS",
    "COUNTS",
    "MISSING_INPUT",
    "NOT_FINITE_INPUT",
    "NOT_NUMBERS",
    "OFFSET",
    "ORDER",
    "SplicePredictor",
    "counts_order_reason",
    "splice_outcomes",
    "splice_predictors",
    "splice_rows_reason",
]
