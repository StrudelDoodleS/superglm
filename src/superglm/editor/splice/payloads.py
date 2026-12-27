"""The editor state of a splice session: each piece's terms as that piece shows them, under
splice keys, with the fields that name the piece (stage 5b plan §6.1).

A splice term is its piece's own term (``SpliceSession`` forwards every per-term call), so its
payload is the piece session's own ``session_payload`` entry, re-keyed, with the piece named
and the tools that refit switched off. History entries name the piece the same way.
"""

from __future__ import annotations

import functools
from typing import Any

from superglm.editor.display import display_for
from superglm.editor.splice.availability import STRUCTURAL, term_availability
from superglm.editor.splice.summary import piece_label, piece_note
from superglm.editor.splice.view import SpliceModelView, global_key, piece_key

# The Knots tool of a splice term: off, with no knots or basis to show (``knots_payload``'s
# fields for a term without the tool, and ``basis_payload``'s).
_KNOTS_OFF: dict[str, Any] = {
    **dict.fromkeys(
        (
            "positions",
            "count",
            "strategy",
            "alpha",
            "lo",
            "hi",
            "min_gap",
            "basis",
            "waiting_basis",
            "difference_penalty",
            "max_count",
            "even_only",
            "kind",
            "select",
            "select_reason",
        )
    ),
    "available": False,
    "reason": STRUCTURAL,
    "from_editor": False,
    "resettable": False,
    "kinds": [],
    "select_available": False,
}

#: What a splice term's weights are: counts of identical rows, so its weight layer is "rows".
WEIGHT_LABEL = "rows"


def weight_label(view: SpliceModelView) -> str:
    """Return the label the page uses for the weights of ``view``'s terms."""
    return "weight" if view.splice.weight_semantics == "case" else WEIGHT_LABEL


def _rows_labelled(term: dict[str, Any], label: str = WEIGHT_LABEL) -> dict[str, Any]:
    """Return a copy of ``term`` with its weight layer (and grouped view) labelled ``label``."""
    if term.get("exposure") is not None:
        term = {**term, "exposure": {**term["exposure"], "label": label}}
    grouped = term.get("group_display") or {}
    if grouped.get("collapsed"):
        shown = _rows_labelled(grouped["collapsed"], label)
        term = {**term, "group_display": {**grouped, "collapsed": shown}}
    return term


def splice_term_fields(view: SpliceModelView, key: str) -> dict[str, Any]:
    """The fields a splice term carries beyond its piece's own payload, and those it replaces."""
    piece, _ = piece_key(key)
    predictor = key.partition(":")[0]
    column = view.column_of(key)
    shown = display_for(view, key)
    fields: dict[str, Any] = {
        "piece": piece,
        "piece_label": piece_label(view, piece),
        "piece_note": piece_note(view, piece),
        "parameter": predictor,
        "term_label": column,
        "title": column,
        "x_label": column,
        "display": shown.to_payload(),
        "unavailable": term_availability(),
        "knots": dict(_KNOTS_OFF),
        "smoothing": [],
        "pending": None,
        "unseen": None,
        "unsmoothed": False,
    }
    if piece == "exceedance":
        # The chance above has one parameter, which its heading names.
        fields.update(
            parameter_label=None,
            parameter_note=None,
            parameter_role="average",
            parameter_raising=None,
        )
    return fields


def splice_session_payload(
    session, control_counts: dict[str, int] | None = None, kept=None
) -> dict:
    """Return every splice term's payload in piece order, re-keyed from its piece session.

    Reuses unchanged piece and splice payloads through ``kept`` (a ``KeptTerms`` instance).
    """
    from superglm.editor.payloads import KeptTerms, session_payload

    kept = KeptTerms() if kept is None else kept
    session._follow_fit_in_place()
    view = session.model
    # The handle counts the page chose, by splice key, given to each piece by its own key.
    by_piece: dict[str, dict[str, int]] = {piece: {} for piece in session.pieces}
    known = session.terms
    for key, count in (control_counts or {}).items():
        if key in known:
            piece, local = piece_key(key)
            by_piece[piece][local] = count
    payload: dict[str, dict[str, Any]] = {}
    for piece, piece_session in session.pieces.items():
        own = session_payload(piece_session, by_piece[piece], kept.pieces[piece])
        for local, term in own.items():
            key = global_key(piece, local)
            build = functools.partial(_splice_term_payload, view, key, term)
            payload[key] = kept.payload(
                key, (term, view, view.fit_in_force), (view.amount_unit,), build
            )
    return payload


def _splice_term_payload(view: SpliceModelView, key: str, term: dict[str, Any]) -> dict[str, Any]:
    """Wrap a piece payload with splice metadata, read-only shape state and its weight label."""
    # The palette's ranges in force are shown; no new one can be drawn.
    shape = {**term["shape"], "available": False, "reason": STRUCTURAL}
    fields = splice_term_fields(view, key)
    return _rows_labelled({**term, **fields, "shape": shape}, weight_label(view))


def splice_history_fields(view: SpliceModelView, key: str | None) -> dict[str, Any]:
    """The piece, its name, the splice predictor and the chip a history entry carries.

    A revert reaches every piece, so it names none.
    """
    if key is None:
        return {"piece": None, "piece_label": None, "predictor": None, "predictor_label": None}
    piece, local = piece_key(key)
    predictor = key.partition(":")[0]
    fields: dict[str, Any] = {
        "piece": piece,
        "piece_label": piece_label(view, piece),
        "term_label": view.column_of(key),
    }
    if piece == "exceedance":
        fields.update(predictor=predictor, predictor_label=None, predictor_role="average")
        fields["display_decreasing"] = not display_for(view, key).increasing
        return fields
    from superglm.editor.lss.display import lss_history_fields

    fields.update(lss_history_fields(view.piece_model(piece), local))
    fields.update(predictor=predictor, term_label=view.column_of(key))
    return fields


def splice_state_fields(session) -> dict[str, Any]:
    """What a splice session's editor state adds to a session's (§6.1): the tools it does not
    offer, the threshold card's facts, and what the checks read, as for a SuperLSS."""
    from superglm.editor.evaluation import default_metrics_dataset
    from superglm.editor.mean_checks import split_columns
    from superglm.editor.splice.availability import splice_availability
    from superglm.editor.splice.summary import splice_state

    return {
        "unavailable": splice_availability(session),
        "splice": splice_state(session.model),
        "spread_parameters": [],
        "response_kind": "amount",
        "split_columns": split_columns(default_metrics_dataset(session)),
    }


def splice_notice(session, notice: str | None) -> str | None:
    """``notice``, the composite's own, with each piece session's notice after it, once: a
    piece can leave one when it opens (as a chance-above model that kept no rows does) or when
    it follows its fit, and the page shows the session's notices in one alert."""
    found = [notice, *(piece._take_notice() for piece in session.pieces.values())]
    return " ".join(text for text in found if text) or None


__all__ = [
    "splice_history_fields",
    "splice_notice",
    "splice_session_payload",
    "splice_state_fields",
    "splice_term_fields",
]
