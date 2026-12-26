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

import numpy as np

from superglm.editor.display import fold_chart_display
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

    Every metric reads the rows :meth:`Splice.scores` reads, those of positive count with their
    offsets, so a row of count zero is never predicted. The log score and the CRPS are
    ``Splice.scores``' columns, which hold each row's count times its score, summed and divided
    by the total count: the count-weighted mean. A split :func:`splice_rows_reason` refuses
    (counts that are not whole, an amount that is not positive, a label a piece cannot read)
    has its sentence.
    """
    splice = _splice(model)
    reason = splice_rows_reason(splice, dataset)
    if reason is not None:
        return {"error": reason}
    try:
        rows = splice._scored_rows(
            dataset.X, dataset.y, dataset.sample_weight, None, dataset.offset, "scores"
        )
        table = splice.scores(
            dataset.X,
            dataset.y,
            which=("log", "crps"),
            sample_weight=dataset.sample_weight,
            offsets=dataset.offset,
        )
    except ValueError:
        return {"error": NOT_SCORED.format(label=dataset.label)}
    total = float(rows.counts.sum())
    mean = np.asarray(splice._mean(rows.law), dtype=np.float64)
    return {
        "log_score": float(np.sum(table["log"].to_numpy()[rows.positions]) / total),
        "crps": float(np.sum(table["crps"].to_numpy()[rows.positions]) / total),
        "actual_expected": float(np.sum(rows.counts * rows.response) / np.sum(rows.counts * mean)),
    }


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
    shown = {key: _shown(view, key) for fit in fits for key in fit["terms"]}
    return fits, shown


def _shown(view: SpliceModelView, key: str) -> Any:
    """How a splice term is named in the tab: as its piece shows it, with the piece named,
    since two pieces can hold a term on one column."""
    shown = fold_chart_display(key, view)
    piece_id = view.piece_of(key)
    piece = piece_label(view, piece_id)
    group = piece if shown.group is None else f"{piece} · {shown.group}"
    group_key = piece_id if shown.group_key is None else f"{piece_id}:{shown.group_key}"
    return replace(
        shown, label=f"{view.column_of(key)} · {group}", group=group, group_key=group_key
    )


def splice_diagnose_payload(
    view: SpliceModelView, *, model_revision: int, request_sequence: int | None = None
) -> dict[str, Any]:
    """The Smoothing search tab for a splice: the three pieces' searches, one trace each. It
    has no folds, since cross-validation is not offered for a splice yet, and no table of
    costly rows."""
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
            "role": view.piece_of(key),  # Colour terms by their splice part.
        }
        for key, item in sorted(shown.items(), key=lambda pair: pair[1].role == "spread")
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
]


def splice_cv_payload(
    *, model_revision: int, request_sequence: int | None, has_test_split: bool
) -> dict[str, Any]:
    """The Cross-validation tab for a splice, in the tab's own shape: no result, Run CV and
    Final fit each off with its sentence."""
    from superglm.editor.splice.availability import SPLICE_UNAVAILABLE

    return {
        "available": True,
        "report": "cv",
        "title": "Cross-validation",
        "note": SPLICE_UNAVAILABLE["cv"],
        "model_revision": model_revision,
        "request_sequence": request_sequence,
        "header": {"supplied": False, "n_folds": 0, "splitter": None, "n_rows": None},
        "pending": 0,
        "run_cv": {"available": False, "reason": SPLICE_UNAVAILABLE["cv"], "note": None},
        "final_fit": {
            "available": False,
            "reason": SPLICE_UNAVAILABLE["final_fit"],
            "note": None,
            "done": False,
            "stale": False,
            "n_rows": None,
            "has_test_split": has_test_split,
        },
        "metrics": [],
        "results": [],
        "relativities": {
            "available": False,
            "origin": None,
            "stale": False,
            "note": SPLICE_UNAVAILABLE["cv"],
            "terms": [],
        },
        "jobs": {"cv": None, "final_fit": None},
    }
