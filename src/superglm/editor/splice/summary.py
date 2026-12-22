"""What the threshold card and the Summary tab say of a splice: its threshold, its shares above
the threshold, its pieces and its tail shape.

The card's fixed facts (``splice_state``) are read from the opened fit and sent with the editor
state. The Summary tab's payload (``splice_summary_payload``, ``kind: "splice"``) adds the share
above the threshold of the splice in force, which an edit to the piece that sets the chance
above moves: the chance above's own model in the split method, the body in the layer method.

Every figure is read from the fit itself, never refitted. The tail shape and its band are those
:func:`superglm.threshold_stability` reports at the splice's own threshold, read from the fitted
tail with the same estimator (``thresholds._estimates``). Where the fit left the shape at a limit
of its range, the payload says so and withholds a band that would say nothing (``shape_limit``).
"""

from __future__ import annotations

import threading
import weakref
from typing import TYPE_CHECKING, Any

import numpy as np

from superglm._frame import as_eager_frame
from superglm.editor.display import parameter_display_for
from superglm.editor.splice.view import SpliceModelView, _current

if TYPE_CHECKING:
    from superglm.distributional.results.fit import WallDecision

#: Each piece's name and the note its heading carries, in the editor's order.
PIECE_LABELS = {"body": "Body", "exceedance": "Chance above threshold", "tail": "Tail"}
_PIECE_NOTES = {"body": "up to the threshold", "tail": "above the threshold"}
#: The body families by name, as the Summary tab's header gives them.
_FAMILY_NAMES = {
    "GammaLS": "Gamma",
    "LogNormalLS": "Log-normal",
    "GeneralizedGammaLSS": "Generalized gamma",
}
#: What a piece's parameter with no term shows in its terms.
ONE_VALUE = "one value"
#: The level of the tail shape's band, as ``threshold_stability``'s default.
SHAPE_LEVEL = 0.95
#: Where the tail cannot read some training rows (a level it never fitted, a missing input), the
#: shape is read over the others, and the card says so.
SHAPE_SCOPE = "at the threshold, over the {rows} rows whose inputs the tail can read"

# The tail shape of each published fit, read once: the fit is fixed while it lives.
_TAIL_SHAPES: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()
_TAIL_SHAPES_LOCK = threading.Lock()


def piece_note(view: SpliceModelView, piece: str) -> str:
    """The note under a piece's heading. The chance above is a binomial model, whose curves
    read as odds only on a logit link."""
    if piece != "exceedance":
        return _PIECE_NOTES[piece]
    from superglm.editor.display import display_for

    model = view.piece_model("exceedance")
    shown = display_for(model, next(iter(model._specs), ""))
    return "odds" if shown.link == "logit" else ""


def piece_headings(view: SpliceModelView) -> list[dict[str, str]]:
    """Each piece's heading, in the editor's order: its key, its name and its note."""
    return [
        {"piece": piece, "label": PIECE_LABELS[piece], "note": piece_note(view, piece)}
        for piece in view.pieces
    ]


def share_source(view: SpliceModelView) -> str:
    """The piece the chance above the threshold comes from."""
    return "exceedance" if view.method == "split" else "body"


def tail_shape(view: SpliceModelView) -> dict[str, Any]:
    """The fitted tail's shape at the threshold and its 95% band, as ``threshold_stability``
    reports them there; ``varies`` names the columns a declared shape term reads and ``limit``
    says where the shape is at a limit of its range (``shape_limit``).

    A shape that varies by row is its count-weighted mean over the training rows of positive
    count, with the delta-method band of that mean.
    """
    state = _current(view.splice)
    with _TAIL_SHAPES_LOCK:
        found = _TAIL_SHAPES.get(state)
    if found is None:
        found = _read_tail_shape(view, state)
        with _TAIL_SHAPES_LOCK:
            _TAIL_SHAPES[state] = found
    return {**found, "varies": list(found["varies"])}


def shape_limit(
    wall: WallDecision | None, lower: float, upper: float, *, converged: bool
) -> tuple[str | None, bool]:
    """Return the warning for the fitted tail shape and whether to show its band.

    The fit records which rows reached a limit. An interior shape can round to the same
    displayed value. When some rows remain inside, the band for the mean still uses all
    rows but can be unreliable near the limit. ``converged`` is the whole tail fit's:
    ``wall.settled`` leaves out a smoothing search that stopped early.
    """
    if wall is None or wall.side is None:
        return None, True
    # Keep a custom upper limit just below one distinct from one.
    low = f"its lower limit {lower}".removesuffix(".0")
    high = f"its upper limit {upper}".removesuffix(".0")
    where = {"lower": low, "upper": high, "both": f"{low} or {high}"}[wall.side]
    at = sum(wall.pressed) + sum(wall.clipped)
    some = at < wall.n_rows
    if some:
        where += f" on {at:,} of the {wall.n_rows:,} rows above the threshold"
    elif wall.side == "both":
        where += " on every row above the threshold"
    if not converged:
        place = "At" if wall.settled else "Near"
        return f"{place} {where}. The tail fit did not converge, so no band is given.", False
    if some:
        return f"At {where}. The band may be unreliable.", True
    return f"At {where}, so no band is given.", False


def _read_tail_shape(view: SpliceModelView, state: Any) -> dict[str, Any]:
    from superglm.distributional.thresholds import (
        _Book,
        _estimates,
        _is_one_number,
        _normal_quantile,
    )

    tail = state.tail
    shape = next(predictor for predictor in tail._predictors if predictor.name == "shape")
    book, scope = None, None
    if not _is_one_number(shape):
        train = view._train
        counts = (
            np.ones(train.n_obs)
            if train.sample_weight is None
            else np.asarray(train.sample_weight, dtype=np.float64)
        )
        read = _tail_reads(view, train.X, train.offset)
        rows = np.flatnonzero((counts > 0) & read)
        if not read[counts > 0].all():
            scope = SHAPE_SCOPE.format(rows=f"{rows.size:,}")
        offsets = {
            key.removeprefix("tail."): np.asarray(values, dtype=np.float64)[rows]
            for key, values in (train.offset or {}).items()
            if key.startswith("tail.")
        }
        book = _Book(
            as_eager_frame(as_eager_frame(train.X).take_rows(rows)), counts[rows], offsets or None
        )
    fit = _estimates(tail, view.threshold, _normal_quantile(SHAPE_LEVEL), book)
    fitted_shape = next(p for p in tail.predictors_ if p.name == "shape")
    varies = [*map(str, fitted_shape.features), *map(str, fitted_shape.interaction_specs)]
    limit, banded = shape_limit(
        tail.result_.wall, *tail.family.walls()[1:], converged=fit["converged"]
    )
    return {
        "value": _number(fit["shape"]),
        "lower": _number(fit["shape_lower"]) if banded else None,
        "upper": _number(fit["shape_upper"]) if banded else None,
        "level": SHAPE_LEVEL,
        "varies": tuple(varies),
        "scope": scope,
        "limit": limit,
    }


def _tail_reads(view: SpliceModelView, frame: Any, offsets: Any) -> np.ndarray:
    """Which training rows the tail can read: none at a level it never fitted
    (``levels.unread``), none missing a column it reads, none with a tail offset not finite. A
    field recorded only above the threshold is missing on every other row."""
    import pandas as pd

    from superglm.distributional.prediction_design import _required_columns
    from superglm.editor.splice.levels import unread

    frame = as_eager_frame(frame)
    read = ~unread(view._reading.models, frame, pieces=("tail",)).rows
    tail = view.piece_model("tail")
    for column in _required_columns(tail._fitted.compiled_predictors):
        if column in frame.columns:
            read &= np.asarray(pd.notna(frame.column_array(column)), dtype=bool)
    for key, values in (offsets or {}).items():
        if key.startswith("tail."):
            read &= np.isfinite(np.asarray(values, dtype=np.float64))
    return read


def splice_state(view: SpliceModelView) -> dict[str, Any]:
    """``EditorSnapshot.splice``: the threshold card's facts, read from the opened fit."""
    record = _current(view.splice).record
    return {
        "threshold": float(view.threshold),
        "method": view.method,
        "unit": view.amount_unit,
        "observed_share": _number(record.observed_share),
        "fitted_share": _number(record.fitted_share),
        "share_source": share_source(view),
        "pieces": piece_headings(view),
        "tail_shape": tail_shape(view),
    }


def _number(value: Any) -> float | None:
    number = float(value)
    return number if np.isfinite(number) else None


def body_family_name(view: SpliceModelView) -> str:
    """The body family's name, as the Summary tab's header gives it."""
    name = type(view.splice.body_.family).__name__
    return _FAMILY_NAMES.get(name, name)


def header(view: SpliceModelView) -> str:
    """The line the Summary tab heads with: "Splice · Gamma body · split"."""
    return f"Splice · {body_family_name(view)} body · {view.method}"


def piece_terms(view: SpliceModelView, piece: str) -> str:
    """A piece's terms as the Summary tab lists them: by parameter for the body and the tail
    ("Mean: age, group · CV: group"), the columns alone for the chance above."""
    model = getattr(_current(view.splice), piece)
    if piece == "exceedance":
        names = [*map(str, model._specs), *map(str, model._interaction_specs)]
        return ", ".join(names) or ONE_VALUE
    parts = []
    for predictor in model.predictors_:
        shape = piece == "tail" and predictor.name == "shape"
        # The tail's shape is the card's and the locked row's "Shape".
        label = "Shape" if shape else parameter_display_for(model, predictor.name).label
        names = [*map(str, predictor.features), *map(str, predictor.interaction_specs)]
        parts.append(f"{label}: {', '.join(names) or ONE_VALUE}")
    return " · ".join(parts)


def piece_rows(view: SpliceModelView) -> list[dict[str, Any]]:
    """The Summary tab's piece table: each piece's training rows of positive count, whether it
    converged and its terms, read from the opened fit."""
    from superglm.distributional.splice import _converged

    state = _current(view.splice)
    return [
        {
            "piece": piece,
            "label": PIECE_LABELS[piece],
            "rows": int(state.record.counts[piece][0]),
            "converged": bool(_converged(getattr(state, piece))),
            "terms": piece_terms(view, piece),
        }
        for piece in view.pieces
    ]


def in_force_share(in_force: Any) -> float | None:
    """The share above the threshold of the splice in force: the opened splice's, or the
    edited splice's, which ``Splice._with_edited_pieces`` counts again over the training rows."""
    splice = in_force.splice if isinstance(in_force, SpliceModelView) else in_force
    return _number(splice._current().record.fitted_share)


def splice_summary_payload(view: SpliceModelView, in_force: Any) -> dict[str, Any]:
    """The Summary tab's payload for a splice (``kind: "splice"``), and the card's share in
    force. ``in_force`` is the splice in force: the view while nothing is edited, else the
    edited splice."""
    state = splice_state(view)
    record = _current(view.splice).record
    positive = record.piece_rows(share_source(view))
    return {
        "kind": "splice",
        "available": True,
        "header": header(view),
        "threshold": state["threshold"],
        "unit": state["unit"],
        "rows": int(positive.size),
        "observed_share": state["observed_share"],
        "fitted_share": state["fitted_share"],
        "in_force_share": in_force_share(in_force),
        "share_source": state["share_source"],
        "pieces": piece_rows(view),
        "tail_shape": state["tail_shape"],
    }


__all__ = [
    "PIECE_LABELS",
    "body_family_name",
    "header",
    "piece_headings",
    "piece_note",
    "piece_rows",
    "splice_state",
    "splice_summary_payload",
    "tail_shape",
]
