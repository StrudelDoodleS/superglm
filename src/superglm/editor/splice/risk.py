"""What Explain draws for a splice: each risk's spliced law (stage 5b plan §6.3).

Until Explain draws a splice, :func:`risk_payload` answers ``kind: "unavailable"`` with the
sentence that says so, and with the splice's own facts the browser reads (``splice``): the
threshold, the method, the body family and every piece's link, the chance above's as the
browser's ``exceedanceChance`` reads it (``exceedance_link_spec``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from superglm._frame import as_eager_frame
from superglm.editor.errors import EditorValueError
from superglm.editor.lss.panel import link_spec
from superglm.editor.splice.view import SpliceModelView, _current

NOT_DRAWN = "Explain does not draw a splice yet."
NOT_SPLICE = "This view reads a splice session."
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
_BODY_FAMILIES = {"GammaLS": "gamma", "LogNormalLS": "lognormal_mean"}
#: The tail's shape link as the browser reads it, beyond ``link_spec``'s.
_BOUNDED_LOGIT = "BoundedLogitLink"


def _view(session: Any) -> SpliceModelView:
    if not isinstance(session.model, SpliceModelView):
        raise EditorValueError(NOT_SPLICE)
    return session.model


def exceedance_link_spec(link: Any) -> dict[str, Any] | None:
    """The chance above's link as the browser reads it (``SpliceExceedanceLink``); None for
    a link it does not invert."""
    from superglm.links import PowerLink

    if type(link) is PowerLink:
        return {"kind": "power", "power": float(link.power)}
    kind = _EXCEEDANCE_LINKS.get(type(link).__name__)
    return None if kind is None else {"kind": kind}


def piece_link_specs(lss: Any) -> list[dict[str, Any]]:
    """A body's or tail's links, in its parameters' order, as the browser reads them."""
    return [link_spec(state.link) for state in lss._require_fitted().layout.predictors]


def splice_facts(view: SpliceModelView) -> dict[str, Any]:
    """The splice's facts Explain reads: threshold, method, body family and links."""
    state = _current(view.splice)
    body = type(state.body.family).__name__
    return {
        "threshold": float(view.threshold),
        "method": view.method,
        "body_family": _BODY_FAMILIES.get(body),
        "body_links": piece_link_specs(state.body),
        "tail_links": piece_link_specs(state.tail),
        "exceedance_link": None
        if state.exceedance is None
        else exceedance_link_spec(state.exceedance._link),
    }


def risk_payload(
    session: Any, risks: list[Any], *, edited: Any, layer: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The one-risk view's data for a splice: not drawn yet, with the splice's facts."""
    view = _view(session)
    return {
        "kind": "unavailable",
        "reason": NOT_DRAWN,
        "features": [],
        "reference": None,
        "risks": [],
        "splice": splice_facts(view),
        "amount_axis": None,
        "amount_unit": view.amount_unit,
        "layer_check": None,
    }


def risk_row(session: Any, index: int | None = None) -> dict[str, Any]:
    """One training row's values of every column the splice reads; ``index=None`` draws a
    row of positive count at random."""
    view = _view(session)
    train = view._train
    frame = as_eager_frame(train.X)
    columns = [column for column in view.data_columns() if column in frame.columns]
    arrays = {column: frame.column_array(column) for column in columns}
    counts = (
        np.ones(len(frame))
        if train.sample_weight is None
        else np.asarray(train.sample_weight, dtype=np.float64)
    )
    complete = counts > 0
    for array in arrays.values():
        complete &= np.asarray(pd.notna(array))
    if index is None:
        index = int(np.random.default_rng().choice(np.flatnonzero(complete)))
    elif isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(complete):
        raise EditorValueError(
            f"Row {index!r} is not a training row; choose 0 to {len(complete) - 1}."
        )
    elif not complete[index]:
        raise EditorValueError(f"Row {index} has a missing value or no count; choose another row.")
    values = {
        column: float(array[index]) if frame.column_kind(column) == "numeric" else str(array[index])
        for column, array in arrays.items()
    }
    return {"values": values, "index": index}


__all__ = ["NOT_DRAWN", "exceedance_link_spec", "risk_payload", "risk_row", "splice_facts"]
