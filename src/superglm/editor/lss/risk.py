"""SuperLSS Explain payload: distributions, moments, predictors and steps for up to eight rows.

``risk_payload`` completes rows via ``explain.Inputs``, builds steps via ``explain.walks``, and
adds each row's link-scale predictors, natural parameters and moments (``laws.law_moments``)
under ``session.reference_model`` (keyed ``fitted``, shown as "original") and ``edited``, with
every offset at zero. Families without browser maths (``panel.fast_path``) carry ``law`` tables
(``laws.law_tables`` or ``laws.count_tables``); high counts are grouped (``laws.count_groups``);
families without a distribution function return ``kind="unavailable"`` with ``reason``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.family import point_masses
from superglm.editor.errors import EditorValueError
from superglm.editor.explain import Inputs, explained, walks
from superglm.editor.lss.laws import (
    TOLERANCE,
    Scale,
    amount_scale,
    count_groups,
    count_tables,
    draws_counts,
    law_moments,
)
from superglm.editor.lss.panel import (
    FAR_AMOUNTS,
    FAR_FROM_TRAINING,
    NOT_SUPERLSS,
    _eta_of_frame,
    _parameters,
    _view_fast_path,
    accuracy_note,
    drawn_axis,
    draws_amount_laws,
    natural_rows,
    no_distribution,
    tabulate,
)
from superglm.editor.lss.view import LSSModelView


def risk_payload(session: Any, risks: list[Mapping], *, edited: Any) -> dict[str, Any]:
    """Return the SuperLSS Explain payload, comparing ``edited`` against ``session.reference_model``."""
    view, opened = session.model, session.reference_model
    if not isinstance(view, LSSModelView):
        raise EditorValueError(NOT_SUPERLSS)
    features, completed, frame = Inputs.of(session).rows(session, risks)
    revised = edited.lss if isinstance(edited, LSSModelView) else edited
    steps = walks(explained(opened.lss, revised, frame), completed)
    rows = frame.iloc[1:].reset_index(drop=True)
    fitted = _eta_of_frame(opened.lss, rows)
    edited_eta = fitted if revised is opened.lss else _eta_of_frame(revised, rows)
    n = len(completed)

    family = view.family
    path = _view_fast_path(view)
    counts = draws_counts(family)
    amounts = not counts and draws_amount_laws(family)
    kind = "counts" if counts else "risk" if amounts else "unavailable"
    scale = amount_scale(family)
    # A row whose parameters cannot be formed is null.
    theta, formed = natural_rows(opened, fitted)
    edited_theta, shown_formed = None, formed
    if edited_eta is not fitted:
        edited_theta, shown_formed = natural_rows(view, edited_eta)
    shown = theta if edited_theta is None else edited_theta
    moments = law_moments(family, theta, scale=scale)
    shown_moments = moments if edited_theta is None else law_moments(family, shown, scale=scale)
    laws: list[dict | None] = [None] * n
    tables = None
    note = None
    if path is None and (amounts or counts):
        laws, tables, note = _risk_laws(family, theta, edited_theta, amounts=amounts, scale=scale)
        for index, law in enumerate(laws):
            if law is not None and not formed[index]:
                law["fitted"] = None
            if law is not None and law["edited"] is not None and not shown_formed[index]:
                law["edited"] = None
    groups = None
    if counts:
        both = theta if edited_theta is None else np.vstack([theta, edited_theta])
        groups = count_groups(family, both)
    axis = None
    if amounts:
        axis = drawn_axis(
            family,
            theta,
            edited_theta,
            tables=tables,
            parameters=FAR_FROM_TRAINING,
            amounts=FAR_AMOUNTS,
        )

    def side(values: Any, row: int, ok: NDArray) -> Any:
        return values if ok[row] else None

    return {
        "family": None if path is None else path.name,
        "parameters": _parameters(view),
        "amount_unit": view.amount_unit,
        "kind": kind,
        "reason": None if amounts or counts else no_distribution(view),
        "atom": amounts and bool(point_masses(family)),
        "features": features,
        "risks": [
            {
                "values": values,
                "eta": {"fitted": fitted_row.tolist(), "edited": edited_row.tolist()},
                "walks": steps[index],
                "natural": {
                    "fitted": side(theta[index].tolist(), index, formed),
                    "edited": side(shown[index].tolist(), index, shown_formed),
                },
                "moments": {
                    "fitted": side(moments[index], index, formed),
                    "edited": side(shown_moments[index], index, shown_formed),
                },
                "law": laws[index],
            }
            for index, (values, fitted_row, edited_row) in enumerate(
                zip(completed, fitted, edited_eta, strict=True)
            )
        ],
        "amount_axis": axis,
        "count_groups": None
        if groups is None
        else {
            "edges": groups[0].tolist(),
            "fitted": groups[1][:n].tolist(),
            "edited": None if edited_theta is None else groups[1][n:].tolist(),
        },
        "accuracy_note": note,
    }


def _risk_laws(
    family: Any, theta: np.ndarray, edited: np.ndarray | None, *, amounts: bool, scale: Scale
) -> tuple[list[dict | None], list[dict], str | None]:
    """Return per-row ``{"fitted", "edited"}`` law tables, the flat table list and any accuracy note."""
    if amounts:
        fitted, revised = tabulate(family, theta, edited, scale=scale, tolerance=TOLERANCE)
    else:
        fitted = count_tables(family, theta)
        revised = None if edited is None else count_tables(family, edited)
    laws: list[dict | None] = [
        {"fitted": table, "edited": None if revised is None else revised[index]}
        for index, table in enumerate(fitted)
    ]
    tables = [*fitted, *(revised or [])]
    return laws, tables, accuracy_note(tables) if amounts else None
