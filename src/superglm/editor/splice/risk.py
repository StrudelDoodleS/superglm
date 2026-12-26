"""What Explain draws for a splice: each risk's spliced law (stage 5b plan §6.3).

A risk is a value for each column a piece reads; the columns it does not name take the reference
row's value (``SpliceModelView.reference_row``). The payload carries each risk's link-scale
predictors per piece, under the opened splice (``fitted``) and the splice in force (``edited``),
with every offset at zero: the body's and the tail's in their parameters' order, and the chance
above's (null in the layer method). The browser rebuilds the spliced law from them and the
splice's facts (``splice``): the threshold, the method, the body family and every piece's link,
the chance above's as the browser's ``exceedanceChance`` reads it (``exceedance_link_spec``).

A splice whose body or links the browser has no maths for is ``unavailable``, with the reason,
and still carries every risk's predictors.

A column of levels offers only the levels every piece fitted rows at, as the distribution panel
draws them; its ``note`` names the others (``LEVELS_NOT_DRAWN``), and a risk or a training row at
one is refused in that sentence, since such a piece would read it as no level or as another one.

A request may name a layer, from ``attachment`` to ``end``. ``layer_check`` then gives, over the
default split (Validation when the session has one, else Train), the observed amount inside the
layer, ``sum w min(max(y - a, 0), b - a)`` over the rows of positive count, against the expected
``sum w E[min(max(Y - a, 0), b - a)]`` from :meth:`Splice.predict_layer` under the splice in
force, and how many rows reach the layer's start, ``sum w 1(y > a)``. It reads only the rows
every piece can read (``levels.readable_split``), and a split it cannot read gives its reason
in place of the figures while the risks still draw.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from superglm._frame import as_eager_frame
from superglm.distributional.prediction_design import _required_columns
from superglm.distributional.predictor import on_fitted_axis
from superglm.distributional.terms import _held_as_number
from superglm.editor.errors import EditorValueError
from superglm.editor.evaluation import default_metrics_dataset
from superglm.editor.lss.apply import _native_levels
from superglm.editor.lss.panel import (
    AXIS_QUANTILES,
    MAX_AXIS_DECADES,
    _eta_of_frame,
    fast_path,
    link_spec,
)
from superglm.editor.lss.risk import MAX_RISKS, _complete
from superglm.editor.lss.view import lss_key
from superglm.editor.splice.levels import Unread, unread
from superglm.editor.splice.summary import piece_words
from superglm.editor.splice.view import (
    LSS_PIECES,
    SpliceModelView,
    _current,
    _every_piece_terms,
    exceedance_columns,
    global_key,
    splice_key,
)

NOT_SPLICE = "This view reads a splice session."
NOT_DRAWN = (
    "Explain does not draw a splice with {family} up to the threshold yet; the rest of the editor "
    "works for it."
)
LINKS_NOT_DRAWN = (
    "Explain does not draw this splice: the model for its {piece} uses a link this page does "
    "not draw. The rest of the editor works for it."
)
LAYER_NOT_NUMBERS = (
    "A layer takes two numbers, where it starts and where it ends; got {attachment!r} and "
    "{end!r}. Enter a number in each box."
)
LAYER_BELOW_ZERO = "A layer starts at 0 or above; got {attachment}. Enter a start of 0 or more."
LAYER_EMPTY = (
    "A layer ends above where it starts; got {attachment} to {end}. Enter an end above the start."
)
LAYER_NO_ROWS = "Observed against expected inside the layer needs rows: this session has no split."
LEVELS_NOT_DRAWN = (
    "Not drawn: {levels}. No rows were fitted at these levels for the {pieces}, so the splice "
    "cannot read them; refit with rows at these levels for each named part to draw them."
)
#: The binomial links a split splice's chance above is fitted under, as the browser names them.
_EXCEEDANCE_LINKS = {
    "LogitLink": "logit",
    "ProbitLink": "probit",
    "CloglogLink": "cloglog",
    "CauchitLink": "cauchit",
    "LogLink": "log",
    "IdentityLink": "identity",
    "SqrtLink": "sqrt",
    "InverseLink": "inverse",
    "InverseSquaredLink": "inverse_squared",
}
#: The body families the browser draws, by the name it reads them under.
_BODY_FAMILIES = ("gamma", "lognormal_mean")


def _view(session: Any) -> SpliceModelView:
    if not isinstance(session.model, SpliceModelView):
        raise EditorValueError(NOT_SPLICE)
    return session.model


def exceedance_link_spec(link: Any) -> dict[str, Any] | None:
    """The chance above's link as the browser reads it (``SpliceExceedanceLink``); None for
    a link it does not invert."""
    from superglm._family_link import _has_instance_override
    from superglm.links import SHIPPED_LINKS, NegativeBinomialLink, PowerLink

    if _has_instance_override(link) or type(link) not in SHIPPED_LINKS:
        return None
    if type(link) is PowerLink:
        return {"kind": "power", "power": float(link.power)}
    if type(link) is NegativeBinomialLink:
        return {"kind": "negative_binomial", "theta": float(link.theta)}
    kind = _EXCEEDANCE_LINKS.get(type(link).__name__)
    return None if kind is None else {"kind": kind}


def piece_link_specs(lss: Any) -> list[dict[str, Any]]:
    """A body's or tail's links, in its parameters' order, as the browser reads them."""
    return [link_spec(state.link) for state in lss._require_fitted().layout.predictors]


def splice_facts(view: SpliceModelView) -> dict[str, Any]:
    """The splice's facts Explain reads: threshold, method, body family and links. The body
    family is null where the browser has no maths for the body on its links."""
    state = _current(view.splice)
    body = state.body._require_fitted()
    return {
        "threshold": float(view.threshold),
        "method": view.method,
        "body_family": fast_path(body.family, [p.link for p in body.layout.predictors]),
        "body_links": piece_link_specs(state.body),
        "tail_links": piece_link_specs(state.tail),
        "exceedance_link": None
        if state.exceedance is None
        else exceedance_link_spec(state.exceedance._link),
    }


def _not_drawn(view: SpliceModelView, facts: Mapping[str, Any]) -> str | None:
    """Why the browser cannot draw this splice's law, or None where it can."""
    if facts["body_family"] not in _BODY_FAMILIES:
        family = type(_current(view.splice).body._require_fitted().family).__name__
        known = family in ("GammaLS", "LogNormalLS")
        return (
            LINKS_NOT_DRAWN.format(piece=piece_words("body"))
            if known
            else NOT_DRAWN.format(family=family)
        )
    if [link["kind"] for link in facts["tail_links"]] != ["log", "bounded_logit"]:
        return LINKS_NOT_DRAWN.format(piece=piece_words("tail"))
    if view.method == "split" and facts["exceedance_link"] is None:
        return LINKS_NOT_DRAWN.format(piece=piece_words("exceedance"))
    return None


# --------------------------------------------------------------------------- the levels


def _not_read(met: Unread) -> str:
    """``LEVELS_NOT_DRAWN`` naming the values ``met`` holds and the pieces that cannot read them."""
    levels = ", ".join(str(value) for found in met.levels.values() for value in found)
    return LEVELS_NOT_DRAWN.format(levels=levels, pieces=met.pieces())


def _left_out(
    view: SpliceModelView, column: str, labels: list[Any], values: list[Any]
) -> tuple[list[int], str | None]:
    """The indices of ``labels`` (whose raw values of ``column`` are ``values``) some piece fitted
    no rows at, and ``LEVELS_NOT_DRAWN`` naming them and those pieces; ``None`` when none is. The
    distribution panel and Explain offer only the others: such a piece would read the level as
    no level, or as another one."""
    frame = pd.DataFrame({column: pd.Series(values, dtype=object)})
    met = unread(view._reading.models, frame)
    left_out = np.flatnonzero(met.rows).tolist()
    if not left_out:
        return [], None
    levels = ", ".join(str(labels[i]) for i in left_out)
    return left_out, LEVELS_NOT_DRAWN.format(levels=levels, pieces=met.pieces())


# --------------------------------------------------------------------------- the risks


def _feature_columns(view: SpliceModelView) -> tuple[str, ...]:
    """The columns a fitted piece reads as a term: its features and its interactions' parents.
    An offset column is not among them, unless a term reads it too: offsets sit at zero."""
    names: list[str] = []
    for piece in view.pieces:
        model = view.piece_model(piece)
        if piece in LSS_PIECES:
            names.extend(_required_columns(model._fitted.compiled_predictors))
        else:
            names.extend(exceedance_columns(model))
    return tuple(dict.fromkeys(names))


def _counted_frame(view: SpliceModelView) -> Any:
    """The training rows of positive count, those the splice was fitted on."""
    train = view._train
    frame = as_eager_frame(train.X)
    if train.sample_weight is None:
        return frame
    counts = np.asarray(train.sample_weight, dtype=np.float64)
    return as_eager_frame(frame.take_rows(np.flatnonzero(counts > 0)))


def _terms_reading(view: SpliceModelView, column: str) -> dict[str, str]:
    """Per splice predictor, the key of the term that reads ``column``: its main effect, else
    an interaction reading it; whether or not it was opened for editing."""
    found: dict[str, str] = {}
    for piece in view.pieces:
        model = view.piece_model(piece)
        if piece in LSS_PIECES:
            for predictor in model._fitted.compiled_predictors:
                compiled = predictor.compiled
                local = next(
                    (
                        name
                        for name in (*compiled.feature_order, *compiled.interaction_order)
                        if name == column
                        or (
                            name in compiled.interaction_specs
                            and column in compiled.interaction_specs[name].parent_names
                        )
                    ),
                    None,
                )
                if local is not None:
                    found[f"{piece}.{predictor.name}"] = global_key(
                        piece, lss_key(predictor.name, local)
                    )
        else:
            local = next(
                (
                    name
                    for name in (*model._specs, *model._interaction_specs)
                    if name == column
                    or (
                        name in model._interaction_specs
                        and column in model._interaction_specs[name].parent_names
                    )
                ),
                None,
            )
            if local is not None:
                found[piece] = splice_key(piece, local)
    return found


def _describe(
    session: Any, view: SpliceModelView, frame: Any, fitted: Any, reference: Any, column: str
) -> tuple[dict[str, Any], dict[str, Any], set[str]]:
    """The column's entry of ``features``, each label's training value, and the labels some
    piece fitted no rows at (``_left_out``); read as ``lss.risk`` reads a SuperLSS's, over the
    rows of positive count and every piece's terms. The entry offers only the levels every piece
    reads, and its ``note`` names the others."""
    terms = _terms_reading(view, column)
    head = {"column": column, "terms": terms}
    values = frame.column_array(column)
    if frame.column_kind(column) == "numeric" or _held_as_number(fitted, frame, column):
        present = values[~pd.isna(values)]
        numbers = on_fitted_axis(fitted.compiled_predictors, column, present)
        return (
            {
                **head,
                "kind": "numeric",
                "min": float(np.nanmin(numbers)),
                "max": float(np.nanmax(numbers)),
                "reference": float(reference),
                "levels": None,
                "note": None,
            },
            {},
            set(),
        )
    seen = {str(v): v for v in pd.unique(values) if pd.notna(v)}
    native = {
        **{
            label: level
            for key in terms.values()
            if key in view._specs
            for label, level in _native_levels(view._specs[key]).items()
        },
        **seen,
    }
    opened = next(
        (
            session.terms[key].levels
            for key in terms.values()
            if key in session.terms and session.terms[key].levels
        ),
        None,
    )
    ordered = [str(level) for level in pd.factorize(values, sort=True)[1]]
    labels = [str(level) for level in opened] if opened else ordered
    candidates = list(dict.fromkeys([*labels, *native]))
    left_out, note = _left_out(view, column, candidates, [native.get(c, c) for c in candidates])
    unread = {candidates[i] for i in left_out}
    return (
        {
            **head,
            "kind": "levels",
            "min": None,
            "max": None,
            "reference": str(reference),
            "levels": [label for label in labels if label not in unread],
            "note": note,
        },
        {label: level for label, level in native.items() if label not in unread},
        unread,
    )


def _pieces_of(splice: Any, frame: pd.DataFrame) -> dict[str, np.ndarray | None]:
    """Each piece's link-scale predictors at the rows of ``frame``, every offset at zero."""
    from superglm.model.base import predict_eta_raw_exact

    state = _current(splice)
    exceedance = None
    if state.exceedance is not None:
        exceedance = np.asarray(
            predict_eta_raw_exact(state.exceedance, frame, np.zeros(len(frame)), warn=False),
            dtype=np.float64,
        )
    return {
        "body": _eta_of_frame(state.body, frame),
        "tail": _eta_of_frame(state.tail, frame),
        "exceedance": exceedance,
    }


def _theta(splice: Any, pieces: Mapping[str, Any], frame: pd.DataFrame) -> np.ndarray:
    """The stacked law ``[body | tail scale | tail shape | q | body mass]`` of each row from its
    predictors ``pieces``, as :meth:`Splice._law` forms it, every offset at zero."""
    from superglm.distributional.splice_law import SplicedFit
    from superglm.model.base import predict_with_complement

    state = _current(splice)
    body = state.body._require_fitted().parameters_from_eta(pieces["body"])
    tail = state.tail._require_fitted().parameters_from_eta(pieces["tail"])
    if state.exceedance is None:
        q, mass = SplicedFit.of(splice)._layer_chances(body)
    else:
        q, mass = predict_with_complement(
            state.exceedance, as_eager_frame(frame), np.zeros(len(frame))
        )
    return np.column_stack([body, tail, q, mass]).astype(np.float64)


def _amount_axis(laws: list[tuple[Any, np.ndarray]]) -> dict[str, Any]:
    """Whole decades around the rows' 0.001 and 0.999 quantiles, at most ``MAX_AXIS_DECADES``
    wide, as the SuperLSS panel's axis (``lss.panel.amount_axis``)."""
    from superglm.distributional.splice_law import SplicedLaw

    lows, highs = [], []
    for splice, theta in laws:
        law = SplicedLaw(splice)
        for p, out in zip(AXIS_QUANTILES, (lows, highs), strict=True):
            out.append(np.asarray(law.quantile(np.full(len(theta), p), theta), dtype=np.float64))
    low, high = np.concatenate(lows), np.concatenate(highs)
    if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
        raise EditorValueError(
            "Explain cannot draw these risks: a risk's amounts leave the range of float64. "
            "Check the edited curves of the CV up to the threshold and the scale above it."
        )
    top = math.ceil(math.log10(float(high.max())))
    lowest = float(low.min())
    wanted = math.floor(math.log10(lowest)) if lowest > 0.0 else -math.inf
    floor = top - MAX_AXIS_DECADES
    return {
        "scale": "log10",
        "min": max(wanted, floor),
        "max": top,
        "clipped_below": wanted < floor,
    }


def _row_pieces(pieces: Mapping[str, Any], i: int) -> dict[str, Any]:
    exceedance = pieces["exceedance"]
    return {
        "body": pieces["body"][i].tolist(),
        "tail": pieces["tail"][i].tolist(),
        "exceedance": None if exceedance is None else float(exceedance[i]),
    }


# --------------------------------------------------------------------------- the layer


def _layer_ends(layer: Any) -> tuple[float, float]:
    """The layer's start and end, refused in a sentence that says what to enter."""
    attachment = layer.get("attachment") if isinstance(layer, Mapping) else None
    end = layer.get("end") if isinstance(layer, Mapping) else None
    for value in (attachment, end):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise EditorValueError(LAYER_NOT_NUMBERS.format(attachment=attachment, end=end))
    if attachment < 0.0:
        raise EditorValueError(LAYER_BELOW_ZERO.format(attachment=attachment))
    if not end > attachment:
        raise EditorValueError(LAYER_EMPTY.format(attachment=attachment, end=end))
    return float(attachment), float(end)


def _layer_check(session: Any, splice: Any, layer: Any) -> dict[str, Any] | None:
    """Observed against expected inside the layer over the default split, under ``splice``;
    None when no layer was asked. It reads the rows every piece can read, ``left_out`` saying
    how many it left out; a split it cannot read has its ``reason`` and no figures, and the
    risks still draw."""
    if layer is None:
        return None
    attachment, end = _layer_ends(layer)
    dataset = default_metrics_dataset(session)
    if dataset is None:
        raise EditorValueError(LAYER_NO_ROWS)
    from superglm.distributional.splice import _kept_offset
    from superglm.editor.splice.validation import NOT_SCORED, splice_rows_reason

    head = {
        "split": dataset.name,
        "label": dataset.label,
        "attachment": attachment,
        "end": end,
        "left_out": dataset.left_out,
    }
    unavailable = {**head, "observed": None, "expected": None, "rows_reaching": None}
    reason = splice_rows_reason(splice, dataset)
    if reason is not None:
        return {**unavailable, "reason": reason}
    frame = as_eager_frame(dataset.X)
    width = end - attachment
    try:
        rows = splice._scored_rows(
            dataset.X, dataset.y, dataset.sample_weight, None, dataset.offset, "Explain's layer"
        )
        offsets = (
            None
            if dataset.offset is None
            else {
                key: _kept_offset(frame, key, value, rows.positions)
                for key, value in dataset.offset.items()
            }
        )
        kept = frame.take_rows(rows.positions)
        expected = splice.predict_layer(kept, attachment, width, offsets=offsets)
    except ValueError:
        return {**unavailable, "reason": NOT_SCORED.format(label=dataset.label)}
    observed = np.minimum(np.maximum(rows.response - attachment, 0.0), width)
    return {
        **head,
        "reason": None,
        "observed": float(np.sum(rows.counts * observed)),
        "expected": float(np.sum(rows.counts * expected)),
        "rows_reaching": float(np.sum(rows.counts[rows.response > attachment])),
    }


# --------------------------------------------------------------------------- the payload


def risk_payload(
    session: Any, risks: list[Any], *, edited: Any, layer: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The one-risk view's features, completed risks and per-piece link-scale predictors.

    ``edited`` is the splice in force: the session's view (nothing edited), an edited splice, or
    None for the opened one. Each splice is asked once for all risks, in one frame, and the
    opened splice's answer is reused when nothing is edited.
    """
    view = _view(session)
    if not isinstance(risks, list) or not 1 <= len(risks) <= MAX_RISKS:
        raise EditorValueError(f"Give between 1 and {MAX_RISKS} risks to compare.")
    facts = splice_facts(view)
    frame = _counted_frame(view)
    fitted_terms = _every_piece_terms({p: view.piece_model(p) for p in view.pieces})
    reference_row = view.reference_row()
    described = {
        column: _describe(session, view, frame, fitted_terms, reference_row[column].iloc[0], column)
        for column in _feature_columns(view)
    }
    features = {column: feature for column, (feature, _, _) in described.items()}
    native = {column: levels for column, (_, levels, _) in described.items()}
    for risk in risks:
        for column, value in risk.items() if isinstance(risk, Mapping) else ():
            if column in described and str(value) in described[column][2]:
                raise EditorValueError(features[column]["note"])
    completed = [_complete(features, native, risk) for risk in risks]

    # One frame: the reference risk, then each risk.
    reference = {column: feature["reference"] for column, feature in features.items()}
    rows = [reference, *completed]
    asked = reference_row.loc[np.zeros(len(rows), dtype=np.intp)].reset_index(drop=True)
    for column in features:
        asked[column] = [native[column].get(row[column], row[column]) for row in rows]
    # A number some piece reads by levels is read only at a level that piece fitted.
    met = unread(view._reading.models, asked)
    if met.rows.any():
        raise EditorValueError(_not_read(met))

    opened = view.splice
    revised = edited.splice if isinstance(edited, SpliceModelView) else edited
    in_force = opened if revised is None else revised
    fitted = _pieces_of(opened, asked)
    moved = in_force is not opened
    edited_pieces = _pieces_of(in_force, asked) if moved else fitted
    reason = _not_drawn(view, facts)
    own = np.arange(1, 1 + len(completed))
    axis = None
    if reason is None:
        sides = [(opened, fitted), *([(in_force, edited_pieces)] if moved else [])]
        laws = [
            (splice, _theta(splice, {k: _take(v, own) for k, v in pieces.items()}, asked.iloc[own]))
            for splice, pieces in sides
        ]
        axis = _amount_axis(laws)
    return {
        "kind": "splice" if reason is None else "unavailable",
        "reason": reason,
        "features": list(features.values()),
        "reference": {"fitted": _row_pieces(fitted, 0), "edited": _row_pieces(edited_pieces, 0)},
        "risks": [
            {
                "values": values,
                "pieces": {
                    "fitted": _row_pieces(fitted, i),
                    "edited": _row_pieces(edited_pieces, i),
                },
            }
            for values, i in zip(completed, own.tolist(), strict=True)
        ],
        "splice": facts,
        "amount_axis": axis,
        "amount_unit": view.amount_unit,
        "layer_check": _layer_check(session, in_force, layer) if reason is None else None,
    }


def _take(values: np.ndarray | None, rows: np.ndarray) -> np.ndarray | None:
    return None if values is None else values[rows]


def risk_row(session: Any, index: int | None = None) -> dict[str, Any]:
    """One training row's values of every column a piece's term reads; ``index=None`` draws a
    row of positive count at random."""
    view = _view(session)
    train = view._train
    frame = as_eager_frame(train.X)
    columns = [column for column in _feature_columns(view) if column in frame.columns]
    arrays = {column: frame.column_array(column) for column in columns}
    counts = (
        np.ones(len(frame))
        if train.sample_weight is None
        else np.asarray(train.sample_weight, dtype=np.float64)
    )
    complete = counts > 0
    for array in arrays.values():
        complete &= np.asarray(pd.notna(array))
    fitted = _every_piece_terms({p: view.piece_model(p) for p in view.pieces})
    counted = _counted_frame(view)
    numeric = {
        column: frame.column_kind(column) == "numeric" or _held_as_number(fitted, counted, column)
        for column in columns
    }
    # A row some piece cannot read is never drawn, and asking for it is refused.
    models = view._reading.models
    if index is None:
        drawable = complete & ~unread(models, frame).rows
        index = int(np.random.default_rng().choice(np.flatnonzero(drawable)))
    elif isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(complete):
        raise EditorValueError(
            f"Row {index!r} is not a training row; choose 0 to {len(complete) - 1}."
        )
    elif not complete[index]:
        raise EditorValueError(f"Row {index} has a missing value or no count; choose another row.")
    elif (met := unread(models, frame.take_rows(np.array([index])))).rows.any():
        raise EditorValueError(_not_read(met))
    terms, at = fitted.compiled_predictors, slice(index, index + 1)
    values = {
        column: float(on_fitted_axis(terms, column, array[at])[0])
        if numeric[column]
        else str(array[index])
        for column, array in arrays.items()
    }
    return {"values": values, "index": index}


__all__ = [
    "LEVELS_NOT_DRAWN",
    "LINKS_NOT_DRAWN",
    "NOT_DRAWN",
    "exceedance_link_spec",
    "risk_payload",
    "risk_row",
    "splice_facts",
]
