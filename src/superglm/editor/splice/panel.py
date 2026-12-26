"""The distribution panel under a splice term's chart (stage 5b plan §6.4).

The panel shows, for each row of the term's column, the whole spliced law with every other
column at the splice's reference row (``SpliceModelView.reference_row``) and every offset at zero,
as the SuperLSS panel does (:mod:`superglm.editor.lss.panel`, whose sweep sizes it shares). Each
row carries every piece's link-scale predictors (``SplicePredictors``): the body's and the tail's
in their parameters' order, and the chance above's, null in the layer method. The browser
rebuilds each row's law from them with ``distribution/splice.js``'s ``splicedLaw``, the splice's
facts and links (``splice``) beside them, so a dragged curve redraws without a request: ``slot``
names the predictor the term moves, its piece and its place in that piece.

The edited predictors are those of the pieces in force, each piece with its own edited curves
written in, as the in-force splice holds them (``splice_with_edits``); the fitted ones are the
opened splice's. The amount axis spans the 0.001 to 0.999 quantiles of the fitted and the edited
rows, read from the library's own spliced law at those predictors, in whole decades and at most
``MAX_AXIS_DECADES`` wide. A level term draws only the levels every piece fitted rows at; the
caption names the others, which a piece would read as no level or as another one. A number some
piece reads by levels is swept the same way, over its values every piece fitted rows at.

The panel draws a gamma or a mean-parametrised log-normal body on the links the browser reads
(another body family, or one of those on another link, each says so in its own sentence),
a generalized Pareto tail on its log scale and bounded-logit shape, and a chance above on any
link ``exceedanceChance`` inverts. Any other splice answers ``kind: "unavailable"`` with the
sentence that says what is not drawn.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from superglm._frame import as_eager_frame
from superglm.distributional.predictor import on_fitted_axis
from superglm.distributional.terms import _fitted_level_specs
from superglm.editor.errors import EditorKeyError, EditorValueError
from superglm.editor.lss.apply import _native_levels
from superglm.editor.lss.panel import (
    AXIS_QUANTILES,
    MAX_AXIS_DECADES,
    MAX_LEVELS,
    N_COLUMNS,
    N_ROWS,
    NO_SWEEP,
    _eta_of_frame,
    _kind,
    _reference,
    fast_path,
)
from superglm.editor.splice.risk import LEVELS_NOT_DRAWN, _left_out, _view, splice_facts
from superglm.editor.splice.summary import piece_words
from superglm.editor.splice.view import SpliceModelView, _current, _every_piece_terms, piece_key

BODY_NOT_DRAWN = (
    "The distribution panel does not draw a splice with {family} up to the threshold yet; "
    "the rest of the editor works for it."
)
BODY_LINK_NOT_DRAWN = (
    "The distribution panel does not draw values up to the threshold fitted on these links "
    "yet; the rest of the editor works for it."
)
TAIL_NOT_DRAWN = (
    "The distribution panel does not draw values above the threshold fitted on these links "
    "yet; the rest of the editor works for it."
)
LINK_NOT_DRAWN = (
    "The distribution panel does not draw a chance of passing the threshold fitted on this link "
    "yet; the rest of the editor works for it."
)
AMOUNTS_OUT_OF_RANGE = (
    "The distribution panel cannot draw this term: a row's amounts leave the range of float64. "
    "Check the edited curves of the CV up to the threshold and the scale above it."
)
VALUES_SWEPT = (
    "Drawn only at the values of {column} every part fitted rows at: the {pieces} cannot read "
    "the values between them."
)
#: The tail's links the browser's ``gpdLaw`` reads: a log scale and a bounded-logit shape.
_TAIL_LINKS = ("log", "bounded_logit")


def _slot(view: SpliceModelView, key: str) -> dict[str, Any]:
    """The predictor ``key``'s term moves: its piece, and its parameter's place in the piece."""
    piece, local = piece_key(key)
    if piece == "exceedance":
        return {"piece": piece, "index": 0}
    parameter = local.partition(":")[0]
    names = [state.name for state in view.piece_model(piece)._fitted.layout.predictors]
    return {"piece": piece, "index": names.index(parameter)}


def _not_drawn(view: SpliceModelView, facts: dict[str, Any]) -> str | None:
    """Why the browser cannot draw this splice's law, or ``None`` when it can."""
    state = _current(view.splice)
    body = state.body._require_fitted()
    if fast_path(body.family) is None:
        return BODY_NOT_DRAWN.format(family=type(body.family).__name__)
    if fast_path(body.family, [s.link for s in body.layout.predictors]) is None:
        return BODY_LINK_NOT_DRAWN
    if tuple(spec["kind"] for spec in facts["tail_links"]) != _TAIL_LINKS:
        return TAIL_NOT_DRAWN
    if state.exceedance is not None and facts["exceedance_link"] is None:
        return LINK_NOT_DRAWN
    return None


def _counted_values(view: SpliceModelView, column: str) -> np.ndarray:
    """``column``'s values on the training rows of positive count, which the splice read."""
    train = view._train
    frame = as_eager_frame(train.X)
    values = np.asarray(frame.column_array(column))
    if train.sample_weight is None:
        return values
    return values[np.asarray(train.sample_weight, dtype=np.float64) > 0]


def _numeric_sweep(view: SpliceModelView, column: str) -> dict[str, Any]:
    """``N_ROWS`` ridge rows and ``N_COLUMNS`` fan columns evenly over the column's range; where
    some piece reads the column by levels, its values every piece fitted rows at instead."""
    readers = [
        piece_words(piece)
        for piece, model in view._reading.models.items()
        if _fitted_level_specs(_every_piece_terms({piece: model}), column)
    ]
    if readers:
        return _value_sweep(view, column, readers)
    terms = _every_piece_terms(view._reading.models).compiled_predictors
    values = on_fitted_axis(terms, column, _counted_values(view, column))
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    rows = np.linspace(low, high, N_ROWS).tolist()
    columns = np.linspace(low, high, N_COLUMNS).tolist()
    return {
        "rows": [{"label": f"{x:.4g}", "x": x, "level": None} for x in rows],
        "columns": [{"x": x, "level": None} for x in columns],
        "values": rows + columns,
        "cap_note": None,
    }


def _value_sweep(view: SpliceModelView, column: str, readers: list[str]) -> dict[str, Any]:
    """At most ``N_ROWS`` of the column's training values every piece reads, evenly by rank,
    each a ridge row and a fan column: a value between them some piece (``readers``) would
    read as no level, or as another one. ``cap_note`` says so, and names the values left out."""
    present = sorted(v for v in pd.unique(_counted_values(view, column)) if pd.notna(v))
    labels = [f"{float(v):.4g}" for v in present]
    left_out, unread = _left_out(view, column, labels, present)
    dropped = set(left_out)
    kept = [v for i, v in enumerate(present) if i not in dropped]
    if len(kept) > N_ROWS:
        kept = [
            kept[i] for i in sorted(set(np.linspace(0, len(kept) - 1, N_ROWS).round().astype(int)))
        ]
    note = VALUES_SWEPT.format(column=column, pieces=" and the ".join(readers))
    return {
        "rows": [{"label": f"{float(v):.4g}", "x": float(v), "level": None} for v in kept],
        "columns": [{"x": float(v), "level": None} for v in kept],
        "values": kept + kept,
        "cap_note": " ".join(note for note in (note, unread) if note),
    }


def _level_sweep(view: SpliceModelView, key: str, term: Any) -> dict[str, Any]:
    """The term's ``MAX_LEVELS`` levels with the most weight that every piece reads, in its own
    order; a level is a fan column too. A label reads the training value it is the text of, or a
    declared level. A level some piece fitted no rows at is left out and named in ``cap_note``: the
    piece would read it as no level, or as another one."""
    present = {
        **_native_levels(view._specs[key]),
        **{str(v): v for v in pd.unique(_counted_values(view, view.column_of(key)))},
    }
    values = [present.get(level, level) for level in term.levels]
    left_out, unread = _left_out(view, view.column_of(key), term.levels, values)
    drawn = sorted(set(range(len(values))) - set(left_out))
    kept = sorted(sorted(drawn, key=lambda i: -term.weights[i])[:MAX_LEVELS])
    notes = [
        f"Showing the {MAX_LEVELS} most common levels of {len(drawn)}."
        if len(drawn) > MAX_LEVELS
        else None,
        unread,
    ]
    return {
        "rows": [{"label": term.levels[i], "x": None, "level": term.levels[i]} for i in kept],
        "columns": [{"x": None, "level": term.levels[i]} for i in kept],
        "values": [values[i] for i in kept],
        "cap_note": " ".join(note for note in notes if note) or None,
    }


def _pieces_in_force(session: Any, view: SpliceModelView, edited: Any) -> dict[str, Any]:
    """Each piece's model in force: ``edited``'s pieces when given (a splice or its view), else
    each piece with its own session's edited curves written in, as ``splice_with_edits`` writes
    them for the in-force splice; an unedited piece is the opened one."""
    if edited is not None:
        splice = edited.splice if isinstance(edited, SpliceModelView) else edited
        state = _current(splice)
        return {piece: getattr(state, piece) for piece in view.pieces}
    from superglm.editor.apply import model_for_split_scoring
    from superglm.editor.lss.apply import lss_model_with_edits

    models: dict[str, Any] = {}
    for piece in view.pieces:
        model, terms = view.piece_model(piece), session.pieces[piece].terms
        models[piece] = (
            model_for_split_scoring(model, terms)
            if piece == "exceedance"
            else lss_model_with_edits(model, terms, refresh_training_rows=False)
        )
    return models


def _predictors(models: dict[str, Any], frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each piece's link-scale predictors at the rows of ``frame``, every offset at zero."""
    from superglm.model.base import predict_eta_raw_exact

    found = {piece: _eta_of_frame(models[piece], frame) for piece in ("body", "tail")}
    exceedance = models.get("exceedance")
    if exceedance is not None:
        found["exceedance"] = predict_eta_raw_exact(
            exceedance, frame, np.zeros(len(frame)), warn=False
        )
    return found


def _as_rows(found: dict[str, np.ndarray], span: slice) -> list[dict[str, Any]]:
    """The predictors on ``span``'s rows as ``SplicePredictors``, one per row."""
    exceedance = found.get("exceedance")
    return [
        {
            "body": found["body"][i].tolist(),
            "tail": found["tail"][i].tolist(),
            "exceedance": None if exceedance is None else float(exceedance[i]),
        }
        for i in range(*span.indices(len(found["body"])))
    ]


def _theta(
    view: SpliceModelView, models: dict[str, Any], frame: pd.DataFrame, found: dict[str, Any]
) -> np.ndarray:
    """The spliced law's stacked parameters at the rows of ``frame`` (``SplicedLaw``'s ``theta``:
    body, tail scale and shape, chance above, body mass), from the pieces in force."""
    from superglm.distributional.splice_law import layer_chance
    from superglm.model.base import predict_with_complement

    body = view.piece_model("body")._fitted.parameters_from_eta(found["body"])
    tail = view.piece_model("tail")._fitted.parameters_from_eta(found["tail"])
    exceedance = models.get("exceedance")
    if exceedance is not None:
        q, mass = predict_with_complement(exceedance, frame, np.zeros(len(frame)))
    else:
        family = view.fit_in_force.family.body
        q = layer_chance(family, view.threshold, body)
        ends = np.full(len(body), view.threshold)
        with np.errstate(under="ignore"):
            log_mass = family.log_window_probability(np.zeros(len(body)), ends, body)
            mass = np.exp(np.minimum(log_mass, 0.0))
    return np.column_stack([body, tail, q, mass])


def _amount_axis(view: SpliceModelView, theta: np.ndarray) -> dict[str, Any]:
    """Whole decades around the rows' ``AXIS_QUANTILES`` and the threshold, at most
    ``MAX_AXIS_DECADES`` wide below the threshold's decade: the threshold always lies inside, so
    its mark is drawn even where the tail is rare enough to sit beyond the top quantile."""
    law = view.fit_in_force.family
    low, high = (np.asarray(law.quantile(p, theta), dtype=np.float64) for p in AXIS_QUANTILES)
    if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high)) and np.all(high > 0)):
        raise EditorValueError(AMOUNTS_OUT_OF_RANGE)
    mark = math.floor(math.log10(view.threshold))
    top = max(math.ceil(math.log10(float(high.max()))), mark + 1)
    lowest = float(low.min())
    wanted = min(math.floor(math.log10(lowest)) if lowest > 0.0 else -math.inf, mark)
    floor = min(top - MAX_AXIS_DECADES, mark)
    return {
        "scale": "log10",
        "min": max(wanted, floor),
        "max": top,
        "clipped_below": wanted < floor,
    }


def _unavailable(head: dict[str, Any], reason: str) -> dict[str, Any]:
    """The panel that draws nothing and says ``reason``."""
    empty = {"rows": [], "columns": []}
    return {
        **head,
        "kind": "unavailable",
        "empty_reason": reason,
        "sweep": None,
        "rows": [],
        "columns": [],
        "pieces": {"fitted": dict(empty), "edited": dict(empty)},
        "amount_axis": None,
        "reference": [],
        "cap_note": None,
    }


def panel_payload(session: Any, key: str, *, edited: Any = None) -> dict[str, Any]:
    """The panel's rows, fan columns, per-piece predictors and amount axis for the splice term
    ``key``. ``edited`` is the splice in force when the caller holds it; ``None`` reads each
    piece's in-force model from its session."""
    view = _view(session)
    if key not in session.terms:
        raise EditorKeyError(f"Unknown editable term: {key!r}")
    term = session.terms[key]
    column = view.column_of(key)
    facts = splice_facts(view)
    head = {
        "feature": column,
        "parameters": [],
        "term_keys": {key.partition(":")[0]: key},
        "slot": _slot(view, key),
        "splice": facts,
        "amount_unit": view.amount_unit,
    }
    sweep_kind = _kind([term])
    reason = _not_drawn(view, facts) or (NO_SWEEP if sweep_kind is None else None)
    if reason is not None:
        return _unavailable(head, reason)
    sweep = (
        _numeric_sweep(view, column) if sweep_kind == "numeric" else _level_sweep(view, key, term)
    )
    if not sweep["rows"]:
        # No level every piece reads: the sentence naming the levels left out is the reason.
        return _unavailable(head, sweep["cap_note"])
    frame = view.reference_row().loc[np.zeros(len(sweep["values"]), dtype=np.intp)]
    frame = frame.reset_index(drop=True)
    frame[column] = sweep["values"]
    opened = {piece: view.piece_model(piece) for piece in view.pieces}
    opened = {piece: getattr(model, "lss", model) for piece, model in opened.items()}
    in_force = _pieces_in_force(session, view, edited)
    fitted = _predictors(opened, frame)
    moved = any(in_force[piece] is not opened[piece] for piece in opened)
    revised = _predictors(in_force, frame) if moved else fitted
    n_rows = len(sweep["rows"])
    # A level is a ridge row and a fan column; a number's rows come before its columns.
    rows, columns = slice(0, n_rows), slice(n_rows if sweep_kind == "numeric" else 0, None)
    shown = slice(0, n_rows)
    theta = np.vstack(
        [
            _theta(view, opened, frame.iloc[shown], {p: v[shown] for p, v in fitted.items()}),
            _theta(view, in_force, frame.iloc[shown], {p: v[shown] for p, v in revised.items()}),
        ]
    )
    return {
        **head,
        "kind": "splice",
        "empty_reason": None,
        "sweep": sweep_kind,
        "rows": sweep["rows"],
        "columns": sweep["columns"],
        "pieces": {
            name: {"rows": _as_rows(found, rows), "columns": _as_rows(found, columns)}
            for name, found in (("fitted", fitted), ("edited", revised))
        },
        "amount_axis": _amount_axis(view, theta),
        "reference": _reference(view, column),
        "cap_note": sweep["cap_note"],
    }


__all__ = [
    "AMOUNTS_OUT_OF_RANGE",
    "BODY_LINK_NOT_DRAWN",
    "BODY_NOT_DRAWN",
    "LEVELS_NOT_DRAWN",
    "LINK_NOT_DRAWN",
    "TAIL_NOT_DRAWN",
    "VALUES_SWEPT",
    "panel_payload",
]
