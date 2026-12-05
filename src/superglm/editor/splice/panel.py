"""The distribution panel under a splice term's chart (stage 5b plan §6.4).

Until the panel draws the spliced law, :func:`panel_payload` answers ``kind: "unavailable"``
with the sentence that says so. It still names the term's column and the predictor the term
moves (``slot``), which the drag preview reads.
"""

from __future__ import annotations

from typing import Any

from superglm.editor.errors import EditorKeyError
from superglm.editor.splice.risk import _view
from superglm.editor.splice.view import piece_key

NOT_DRAWN = "The distribution panel does not draw a splice yet."


def _slot(view: Any, key: str) -> dict[str, Any]:
    """The predictor ``key``'s term moves: its piece, and its parameter's place in the piece."""
    piece, local = piece_key(key)
    if piece == "exceedance":
        return {"piece": piece, "index": 0}
    parameter = local.partition(":")[0]
    names = [state.name for state in view.piece_model(piece)._fitted.layout.predictors]
    return {"piece": piece, "index": names.index(parameter)}


def panel_payload(session: Any, key: str, *, edited: Any) -> dict[str, Any]:
    """The panel's data for the splice term ``key``: not drawn yet."""
    view = _view(session)
    if key not in session.terms:
        raise EditorKeyError(f"Unknown editable term: {key!r}")
    empty = {"rows": [], "columns": []}
    return {
        "kind": "unavailable",
        "feature": view.column_of(key),
        "empty_reason": NOT_DRAWN,
        "rows": [],
        "columns": [],
        "parameters": [],
        "term_keys": {key.partition(":")[0]: key},
        "pieces": {"fitted": dict(empty), "edited": dict(empty)},
        "slot": _slot(view, key),
        "amount_axis": None,
        "amount_unit": view.amount_unit,
        "reference": [],
        "cap_note": None,
    }


__all__ = ["NOT_DRAWN", "panel_payload"]
