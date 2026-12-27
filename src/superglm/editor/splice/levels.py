"""Which rows a splice's pieces can read: the one rule every route of the splice editor keeps.

A piece reads a column by levels through its terms' fitted levels. A value at which no such term
of a piece fitted rows is one that piece cannot read, whatever the term's ``unseen=`` routes
(``_strict``): it would refuse the value, or read it as another level. A split splice fits its
body only to the rows up to the threshold and its tail only to those above, so a level can be
one piece's and not another's, and a column one piece reads as a number another may read by
levels.

NEON: a level some other row of the splice's fit has is one the piece can read: the fit gave it
a reading there (``distributional.splice_levels``), and predict and this editor use that one.

:func:`unread` says which rows of a frame some piece cannot read. Explain and the distribution
panel offer only the values every piece reads; every computation over a split's rows reads
those rows alone (:func:`readable_split`), and says how many it left out (``ROWS_LEFT_OUT``).
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Collection, Mapping
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from superglm._frame import as_eager_frame

#: The sentence a computation over a split's rows gives for the counted rows it left out.
ROWS_LEFT_OUT = (
    "{rows} of these rows are left out: no rows were fitted at {levels} for the {pieces}, so "
    "the splice cannot read them."
)
#: Levels a sentence names before it says "and others".
_NAMED = 5


def _strict(spec: Any) -> Any:
    """``spec`` reading a level it never fitted as no level, whatever its ``unseen=`` routes."""
    if getattr(spec, "unseen", "error") == "error":
        return spec
    strict = copy.copy(spec)
    strict.unseen = "error"
    return strict


class Unread(NamedTuple):
    """The rows of a frame some piece cannot read: ``rows`` marks them, ``by_piece`` each
    piece's, and ``levels`` names, by column, each value met there and the pieces that cannot
    read it."""

    rows: np.ndarray
    by_piece: Mapping[str, np.ndarray]
    levels: Mapping[Any, Mapping[Any, frozenset[str]]]

    def pieces(self) -> str:
        """The pieces that cannot read some row, as a sentence names them."""
        from superglm.editor.splice.summary import PIECE_NAMES, piece_words

        named = [
            piece_words(p) for p in PIECE_NAMES if p in self.by_piece and self.by_piece[p].any()
        ]
        return " and the ".join(named)


def unread(models: Mapping[str, Any], frame: Any, pieces: Collection[str] | None = None) -> Unread:
    """Which rows of ``frame`` each piece of ``models`` (those in ``pieces``, by default every
    one) cannot read: those at a value of a column the piece reads by levels at which none of
    its terms fitted rows. A missing value is left to the pieces' own refusals."""
    from superglm.distributional.terms import _fitted_level_specs, _read_by_all
    from superglm.editor.splice.view import _every_piece_terms

    frame = as_eager_frame(frame)
    by_piece: dict[str, np.ndarray] = {}
    levels: dict[Any, dict[Any, set[str]]] = {}
    for piece, model in models.items():
        if pieces is not None and piece not in pieces:
            continue
        terms = _every_piece_terms({piece: model})
        missing = np.zeros(len(frame), dtype=bool)
        for column in frame.columns:
            specs = _fitted_level_specs(terms, column)
            if not specs:
                continue
            codes, labels = pd.factorize(frame.column_array(column))
            read = np.ones(len(labels), dtype=bool)
            for spec in specs:
                trained = getattr(spec, "_levels_elsewhere", ())
                read &= _read_by_all([_strict(spec)], list(labels)) | np.array(
                    [label in trained for label in labels], dtype=bool
                )
            # A missing value (code -1) is the split's own refusal to make, not a level here.
            present = codes >= 0
            missing[present] |= ~read[codes[present]]
            for label in labels[~read]:
                levels.setdefault(column, {}).setdefault(label, set()).add(piece)
        by_piece[piece] = missing
    named = {c: {v: frozenset(p) for v, p in found.items()} for c, found in levels.items()}
    rows = np.logical_or.reduce([np.zeros(len(frame), dtype=bool), *by_piece.values()])
    return Unread(rows, by_piece, named)


def readable_split(view: Any, dataset: Any) -> Any:
    """``dataset`` as every computation over its rows reads it under the splice ``view``
    reads: each counted row some piece cannot read given a count of zero, which no reader
    keeps, and ``left_out`` saying so (``ROWS_LEFT_OUT``); ``dataset`` itself when no row is.
    Read once per split for each fit the view reads."""
    reading = view._reading
    found = reading.readable.get(dataset.name)
    if found is not None and found[0] is dataset:
        return found[1]
    frame = as_eager_frame(dataset.X)
    counts = (
        np.ones(dataset.n_obs)
        if dataset.sample_weight is None
        else np.asarray(dataset.sample_weight, dtype=np.float64)
    )
    counted = np.flatnonzero(counts > 0)
    met = unread(reading.models, frame.take_rows(counted))
    left = met.rows
    readable = dataset
    if left.any():
        counts = counts.copy()
        counts[counted[left]] = 0.0
        named = [f"{column} {value}" for column, found in met.levels.items() for value in found]
        levels = ", ".join(named[:_NAMED]) + (" and others" if len(named) > _NAMED else "")
        note = ROWS_LEFT_OUT.format(rows=f"{int(left.sum()):,}", pieces=met.pieces(), levels=levels)
        readable = dataclasses.replace(dataset, sample_weight=counts, left_out=note)
    reading.readable[dataset.name] = (dataset, readable)
    return readable


__all__ = ["ROWS_LEFT_OUT", "Unread", "readable_split", "unread"]
