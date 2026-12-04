"""An edited splice: the opened splice with each piece's edited curves written into that piece.

The body and the tail are written as any SuperLSS edit is (``lss_model_with_edits``) and the
chance above as any SuperGLM edit is, then joined by ``Splice._with_edited_pieces``, which keeps
the opened splice's configuration, smoothing and rows. A piece with no edited curve is the
opened piece itself, and a splice with none is the opened splice.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from superglm.editor.errors import EditorValueError
from superglm.editor.splice.view import SpliceModelView, piece_key


def _pieces_of(view: SpliceModelView, terms: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """``terms``, keyed by splice key, grouped by piece under each piece's own key."""
    grouped: dict[str, dict[str, Any]] = {piece: {} for piece in view.pieces}
    for key, term in terms.items():
        view.piece_of(key)
        piece, local = piece_key(key)
        grouped[piece][local] = term
    return grouped


def _edited_exceedance(
    view: SpliceModelView, terms: dict[str, Any], *, statistics: bool, keep_pinned: bool
) -> Any:
    """The chance-above model with its edited curves, or ``None`` with none. With
    ``statistics`` the edit is scored on the rows that model was fitted on, so the splice's
    summary shows its fit statistics; otherwise it only predicts."""
    from superglm.editor.apply import (
        _changed_terms,
        apply_edits_to_model_copy_with_data,
        model_for_split_scoring,
    )

    model = view.piece_model("exceedance")
    if not terms or not _changed_terms(model, terms):
        return None
    if not statistics:
        return model_for_split_scoring(model, terms)
    train = view.piece_train("exceedance")
    return apply_edits_to_model_copy_with_data(
        model,
        terms,
        X=train.X,
        y=train.y,
        sample_weight=train.sample_weight,
        offset=train.offset,
        keep_pinned=keep_pinned,
    )


def splice_with_edits(
    view: SpliceModelView,
    terms: Mapping[str, Any],
    *,
    statistics: bool,
    keep_pinned: bool = False,
) -> Any:
    """The splice with the edited curves of ``terms`` (keyed by splice key, each a piece
    session's own term) written into their pieces; ``view.splice`` itself when no curve
    differs from its fitted one.

    ``statistics`` builds a splice whose summary shows each piece's fit statistics for the
    edit; without it the splice only predicts and scores, and costs less to build.
    """
    from superglm.editor.lss.apply import lss_model_with_edits

    grouped = _pieces_of(view, terms)
    edited: dict[str, Any] = {}
    for piece in ("body", "tail"):
        piece_view = view.piece_model(piece)
        model = lss_model_with_edits(
            piece_view,
            grouped[piece],
            keep_pinned=keep_pinned,
            refresh_training_rows=statistics,
        )
        if model is not piece_view.lss:
            edited[piece] = model
    if "exceedance" in grouped:
        model = _edited_exceedance(
            view, grouped["exceedance"], statistics=statistics, keep_pinned=keep_pinned
        )
        if model is not None:
            edited["exceedance"] = model
    if not edited:
        return view.splice
    train = view._train
    try:
        return view.splice._with_edited_pieces(
            train.X, train.sample_weight, train.offset, statistics=statistics, **edited
        )
    except ValueError as error:
        raise EditorValueError(str(error)) from error


__all__ = ["splice_with_edits"]
