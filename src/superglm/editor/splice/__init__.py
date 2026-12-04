"""Editing a fitted Splice: its pieces' terms keyed ``<predictor>:<term>``, one session each."""

import typing as _typing

from superglm._lazy import attach

if _typing.TYPE_CHECKING:
    from superglm.editor.splice.apply import splice_with_edits
    from superglm.editor.splice.open import open_splice_pieces
    from superglm.editor.splice.view import (
        SpliceModelView,
        global_key,
        is_splice,
        piece_key,
        splice_key,
    )

# Each name is read from its module on first access (``superglm._lazy``), as in
# ``superglm.editor.lss``.
_LAZY_EXPORTS: dict[str, tuple[str, ...]] = {
    "superglm.editor.splice.apply": ("splice_with_edits",),
    "superglm.editor.splice.open": ("open_splice_pieces",),
    "superglm.editor.splice.view": (
        "SpliceModelView",
        "global_key",
        "is_splice",
        "piece_key",
        "splice_key",
    ),
}

__getattr__, __dir__ = attach(__name__, __path__, _LAZY_EXPORTS)

__all__ = [
    "SpliceModelView",
    "global_key",
    "is_splice",
    "open_splice_pieces",
    "piece_key",
    "splice_key",
    "splice_with_edits",
]
