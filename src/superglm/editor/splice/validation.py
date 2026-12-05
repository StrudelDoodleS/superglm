"""Validation scores and the Smoothing search of a splice.

A splice is scored as a SuperLSS is (``lss.validation``): by the log score and the CRPS
(Gneiting and Raftery, 2007), each the count-weighted mean over the split's rows of positive
count, both lower-is-better, and by actual over expected, the total amount over the total
expected amount. Each reads the whole spliced law (:meth:`Splice.scores`, :meth:`Splice.predict`).

The Smoothing search shows each piece's own search, one trace each: a splice fits its pieces
apart, so there is no search of the whole.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from superglm.editor.display import fold_chart_display
from superglm.editor.splice.summary import PIECE_LABELS
from superglm.editor.splice.view import SpliceModelView, global_key

NOT_SCORED = (
    "The {label} split cannot be scored by the splice: {reason} Pass rows the splice can read, "
    "or leave those rows out."
)


def _splice(model: Any) -> Any:
    return model.splice if isinstance(model, SpliceModelView) else model


def _counts(dataset) -> np.ndarray:
    if dataset.sample_weight is None:
        return np.ones(dataset.n_obs, dtype=np.float64)
    return np.asarray(dataset.sample_weight, dtype=np.float64).reshape(-1)


def _sentence(dataset, error: Exception) -> str:
    reason = str(error).strip()
    if reason and reason[-1] not in ".!?":
        reason += "."
    return NOT_SCORED.format(label=dataset.label, reason=reason)


def splice_rows_reason(splice: Any, dataset) -> str | None:
    """Why the splice cannot read ``dataset``'s rows as it scores them; None if it can.

    The rows are read as :meth:`Splice.scores` reads them, every row of positive count with
    its predicted law, and the first refusal gives the sentence.
    """
    splice = _splice(splice)
    try:
        splice._scored_rows(
            dataset.X, dataset.y, dataset.sample_weight, None, dataset.offset, "scores"
        )
    except ValueError as error:
        return _sentence(dataset, error)
    return None


def splice_dataset_scores(model: Any, dataset) -> dict[str, Any]:
    """``dataset``'s log score, CRPS and actual over expected under the splice ``model`` (the
    editor's view of one, or an edited splice); ``{"error": reason}`` for rows it cannot read.

    The log score and the CRPS are ``Splice.scores``' columns, which hold each row's count
    times its score, summed and divided by the total count: the count-weighted mean.
    """
    splice = _splice(model)
    try:
        table = splice.scores(
            dataset.X,
            dataset.y,
            which=("log", "crps"),
            sample_weight=dataset.sample_weight,
            offsets=dataset.offset,
        )
        mean = np.asarray(splice.predict(dataset.X, offsets=dataset.offset), dtype=np.float64)
    except ValueError as error:
        return {"error": _sentence(dataset, error)}
    counts = _counts(dataset)
    kept = counts > 0
    total = float(counts[kept].sum())
    y = np.asarray(dataset.y, dtype=np.float64).reshape(-1)
    return {
        "log_score": float(np.sum(table["log"].to_numpy()[kept]) / total),
        "crps": float(np.sum(table["crps"].to_numpy()[kept]) / total),
        "actual_expected": float(
            np.sum(counts[kept] * y[kept]) / np.sum(counts[kept] * mean[kept])
        ),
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
        trace = fit_trace(model, fit_id=piece, label=PIECE_LABELS[piece])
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
    piece = PIECE_LABELS[view.piece_of(key)]
    group = piece if shown.group is None else f"{piece} · {shown.group}"
    return replace(shown, label=f"{view.column_of(key)} · {group}", group=group)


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
            "role": item.role,
        }
        for key, item in sorted(shown.items(), key=lambda pair: pair[1].role == "spread")
    ]
    payload: dict[str, Any] = {
        "report": "diagnose",
        "title": "Diagnose",
        "available": True,
        "note": "Each piece's own smoothing search: a splice fits its pieces apart.",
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
    "splice_rows_reason",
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
