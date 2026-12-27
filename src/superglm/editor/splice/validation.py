"""Validation scores and the Smoothing search of a splice.

A splice is scored as a SuperLSS is (``lss.validation``): by the log score and the CRPS
(Gneiting and Raftery, 2007), each the count-weighted mean over the split's rows of positive
count, both lower-is-better, and by actual over expected, the total amount over the total
expected amount. Each reads the whole spliced law over the rows :meth:`Splice.scores` reads.

The Smoothing search shows each piece's own search, one trace each: a splice fits its pieces
apart, so there is no search of the whole.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from superglm.editor.display import FoldTermDisplay, fold_chart_display
from superglm.editor.splice.payloads import weight_label
from superglm.editor.splice.rows import splice_rows_reason
from superglm.editor.splice.summary import piece_label
from superglm.editor.splice.view import SpliceModelView, global_key

NOT_SCORED = (
    "The {label} split cannot be scored by the splice: some of its counted rows have no "
    "predicted law, because a column the splice reads is missing there or a piece's prediction "
    "is not finite. Check the split's columns and offsets, or leave those rows out."
)


def _splice(model: Any) -> Any:
    return model.splice if isinstance(model, SpliceModelView) else model


def splice_dataset_scores(model: Any, dataset) -> dict[str, Any]:
    """``dataset``'s log score, CRPS and actual over expected under the splice ``model`` (the
    editor's view of one, or an edited splice); ``{"error": reason}`` for rows it cannot read.

    Every metric reads the positive-count rows that :meth:`Splice.scores` reads, with their
    offsets, so zero-count rows are never predicted. The ratios come from :func:`score_totals`,
    matching ``cross_validate``: count-weighted mean log score and CRPS, and total observed
    amount over total expected amount. A split refused by :func:`splice_rows_reason` (fractional
    counts, non-positive amounts or unreadable labels) returns its error sentence.
    """
    splice = _splice(model)
    reason = splice_rows_reason(splice, dataset)
    if reason is not None:
        return {"error": reason}
    from superglm.distributional.cross_validation import parts_ratio
    from superglm.distributional.splice_folds import score_totals

    try:
        totals = score_totals(
            splice, dataset.X, dataset.y, sample_weight=dataset.sample_weight, offset=dataset.offset
        )
    except ValueError:
        return {"error": NOT_SCORED.format(label=dataset.label)}
    scores = {name: parts_ratio(*parts) for name, parts in totals.items()}
    return {"log_score": scores.pop("nll"), **scores}


def splice_paired_metrics(edited: Any, reference: Any, dataset) -> dict[str, dict[str, Any]]:
    """Each Validation metric's change from ``reference`` to ``edited`` on a held-out split,
    with its paired standard error (:func:`superglm.compare`), per row as the table's are."""
    from superglm.editor.metrics import _paired
    from superglm.evaluation.paired import compare

    found = {}
    for metric, which in (("log_score", "log"), ("crps", "crps")):
        overall = compare(
            _splice(edited),
            _splice(reference),
            dataset.X,
            dataset.y,
            which=which,
            sample_weight=dataset.sample_weight,
            offsets=dataset.offset,
        ).overall
        found[metric] = _paired(overall, None)
    return found


def splice_metric_signature(model: Any) -> tuple[Any, ...]:
    """The fitted state that can change a splice's scores: its law, its pieces' fits and
    edits, and their coefficients (``SplicedFit.signature``)."""
    from superglm.distributional.splice_law import SplicedFit

    return ("splice", *SplicedFit.of(_splice(model)).signature())


def splice_traces(view: SpliceModelView) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Each piece's smoothing search as the Smoothing search tab draws it, labelled by the
    piece, with its terms under splice keys; and how each splice key is shown."""
    from superglm.editor.diagnose import _name_terms, fit_trace

    fits = []
    for piece in view.pieces:
        model = view.piece_model(piece)
        trace = fit_trace(model, fit_id=piece, label=piece_label(view, piece))
        keys = {local: global_key(piece, local) for local in trace["terms"]}
        trace["terms"] = {keys[local]: cell for local, cell in trace["terms"].items()}
        for found in trace["findings"]:
            for field in ("headline", "observed", "question"):
                found[field] = _name_terms(found[field], keys)
        fits.append(trace)
    shown = {key: splice_term_display(key, view) for fit in fits for key in fit["terms"]}
    return fits, shown


def splice_term_display(key: str, view: SpliceModelView) -> FoldTermDisplay:
    """Return how a splice term is labelled and grouped in Cross-validation and Smoothing search.

    Prefixes the piece label so shared columns stay distinct, sets ``role`` to the piece name
    for sidebar colouring, and leaves ``group_order`` at 0 so groups keep piece order.
    """
    shown = fold_chart_display(key, view)
    piece_id = view.piece_of(key)
    piece = piece_label(view, piece_id)
    group = piece if shown.group is None else f"{piece} · {shown.group}"
    group_key = piece_id if shown.group_key is None else f"{piece_id}:{shown.group_key}"
    return replace(
        shown,
        label=f"{view.column_of(key)} · {group}",
        group=group,
        group_key=group_key,
        group_order=0,
        role=piece_id,
        weight=weight_label(view),
    )


def splice_diagnose_payload(
    view: SpliceModelView, *, model_revision: int, request_sequence: int | None = None
) -> dict[str, Any]:
    """Build the Smoothing search payload for a splice, with one trace per fitted piece.

    Shows the all-rows fit only (fold curves and scores live in Cross-validation) and omits
    the table of costly rows.
    """
    from superglm.editor.diagnose import _name_terms

    fits, shown = splice_traces(view)
    label_of = {key: item.label for key, item in shown.items()}
    for fit in fits:
        for found in fit["findings"]:
            for field in ("headline", "observed", "question"):
                found[field] = _name_terms(found[field], label_of)
    terms = [
        {
            "name": key,
            "label": item.label,
            "short": item.short,
            "group": item.group,
            "group_key": item.group_key,
            "role": item.role,
        }
        for key, item in shown.items()
    ]
    payload: dict[str, Any] = {
        "report": "diagnose",
        "title": "Diagnose",
        "available": True,
        "note": "Each part has its own smoothing search, because a splice fits its parts separately.",
        "model_revision": model_revision,
        "fits": fits,
        "terms": terms,
        "cost_label": "Log score",
    }
    if request_sequence is not None:
        payload["request_sequence"] = request_sequence
    return payload


__all__ = [
    "splice_dataset_scores",
    "splice_diagnose_payload",
    "splice_metric_signature",
    "splice_paired_metrics",
    "splice_term_display",
]
