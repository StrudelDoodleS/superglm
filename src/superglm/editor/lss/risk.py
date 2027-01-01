"""What the one-risk view draws: a few named risks, each predicted by the opened and edited model.

A risk is a value for each feature column of the model. The browser names the
columns it changes and the rest take the reference row's value
(``LSSModelView.reference_row``). The payload carries each risk's link-scale
predictors for both the opened model (keyed as ``fitted`` from
``session.reference_model``, shown as "original" in the browser rather than the
latest Refit) and the model in force (``edited``), in ``parameter_names_`` order
with every offset at zero, so the browser rebuilds the risk's distribution from
them, as it does for the distribution panel.

Each risk, and the reference risk, also carries its natural parameters and its
mean and spread (``laws.law_moments``), fitted and edited. A family the browser
has no maths for (``panel.fast_path``) gives each risk its ``law``: a table of
its amounts (``laws.law_tables``) or of its counts (``laws.count_tables``).
Counts too high for a bar each come in groups, whatever the family
(``laws.count_groups``). A family with no distribution function is
``unavailable``, with the reason, and still carries every risk's predictors,
values and moves. A tabulated risk the
family refuses, or whose amounts float64 cannot tell apart, has an empty table, and
one whose parameters cannot be formed has none; the browser draws the others. A
model of amounts with no risk to draw is refused, saying whether an edit or a value
far from the training data is the cause (``panel.drawn_axis``).

It also carries what explains each risk: the predictors of the reference risk,
and how far each feature moves them when it alone takes the risk's value
(Baseline Shapley with the reference row as baseline: Sundararajan and Najmi,
*The many Shapley values for model explanation*, ICML 2020). In a model of
main effects those moves add up to the risk's own; what an interaction adds is
the difference, which the browser shows as its own row, as a break-down plot
does (Gosiewska and Biecek, *Do not trust additive explanations*, 2019).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm.distributional.family import point_masses
from superglm.distributional.prediction_design import _required_columns
from superglm.distributional.predictor import on_fitted_axis
from superglm.distributional.terms import _held_as_number
from superglm.editor.errors import EditorKeyError, EditorValueError
from superglm.editor.lss.apply import _native_levels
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
from superglm.editor.lss.view import LSSModelView, lss_key

MAX_RISKS = 8
# A refusal names this many of a column's levels.
SHOWN_LEVELS = 5


def _lss_view(session: Any) -> LSSModelView:
    if not isinstance(session.model, LSSModelView):
        raise EditorValueError(NOT_SUPERLSS)
    return session.model


def _takes_numbers(view: LSSModelView, frame: Any, column: str) -> bool:
    """Whether ``column`` is stored as numbers, or held as one (:func:`_held_as_number`)."""
    return frame.column_kind(column) == "numeric" or _held_as_number(view._fitted, frame, column)


def _scan(view: LSSModelView, column: str) -> tuple:
    """What the training rows hold in ``column``: its range, or its values by label and in order.

    A column that takes numbers (:func:`_takes_numbers`) has a range, whatever its
    storage. Read once per view and kept on it: a view's training rows do not change.
    """
    if column not in view._column_scans:
        frame = as_eager_frame(view.X_train)
        values = frame.column_array(column)
        if _takes_numbers(view, frame, column):
            present = values[~pd.isna(values)]
            numbers = on_fitted_axis(view._fitted.compiled_predictors, column, present)
            view._column_scans[column] = (float(np.nanmin(numbers)), float(np.nanmax(numbers)))
        else:
            seen = {str(v): v for v in pd.unique(values) if pd.notna(v)}
            ordered = [str(level) for level in pd.factorize(values, sort=True)[1]]
            view._column_scans[column] = (seen, ordered)
    return view._column_scans[column]


def _term_reading(predictor: Any, column: str) -> str | None:
    """The key of ``predictor``'s main effect on ``column``, else of an interaction reading it."""
    compiled = predictor.compiled
    if column in compiled.feature_order:
        return lss_key(predictor.name, column)
    return next(
        (
            lss_key(predictor.name, name)
            for name in compiled.interaction_order
            if column in compiled.interaction_specs[name].parent_names
        ),
        None,
    )


def _describe(session: Any, view: LSSModelView, column: str) -> tuple[dict, dict[str, Any]]:
    """The column's entry of ``features`` and, for levels, each label's training value."""
    reference = view.reference_row()[column].iloc[0]
    # Every fitted term that reads the column moves the risk, main effect or interaction, whether or
    # not it was opened for editing.
    terms = {
        predictor.name: key
        for predictor in view._fitted.compiled_predictors
        if (key := _term_reading(predictor, column)) is not None
    }
    head = {"column": column, "terms": terms}
    first, second = _scan(view, column)
    if isinstance(first, float):
        return {
            **head,
            "kind": "numeric",
            "min": first,
            "max": second,
            "reference": float(reference),
            "levels": None,
        }, {}
    # A label is the text of a training value, or of a level a term declares that no row holds.
    native = {
        **{
            k: v
            for key in terms.values()
            if key in view._specs
            for k, v in _native_levels(view._specs[key]).items()
        },
        **first,
    }
    opened = next(
        (
            session.terms[key].levels
            for key in terms.values()
            if key in session.terms and session.terms[key].levels
        ),
        None,
    )
    return {
        **head,
        "kind": "levels",
        "min": None,
        "max": None,
        "reference": str(reference),
        "levels": [str(level) for level in opened] if opened else second,
    }, native


def _complete(features: dict[str, dict], native: dict[str, dict], risk: Mapping) -> dict[str, Any]:
    """``risk`` with every feature column given a value; a refusal names what to change."""
    if not isinstance(risk, Mapping):
        raise EditorValueError("Each risk is a mapping from a data column to its value.")
    unknown = next((column for column in risk if column not in features), None)
    if unknown is not None:
        raise EditorKeyError(
            f"No feature of this model reads {unknown!r}; choose one of: {', '.join(features)}."
        )
    values = {column: feature["reference"] for column, feature in features.items()}
    for column, value in risk.items():
        if features[column]["kind"] == "numeric":
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise EditorValueError(
                    f"{column!r} takes a finite number; got {value!r}. Enter a number."
                )
            values[column] = float(value)
        else:
            if str(value) not in native[column]:
                known = features[column]["levels"]
                more = " and others" if len(known) > SHOWN_LEVELS else ""
                raise EditorValueError(
                    f"{value!r} is not a level of {column!r}, which holds "
                    f"{', '.join(known[:SHOWN_LEVELS])}{more}. Choose one of its levels."
                )
            values[column] = str(value)
    return values


def risk_payload(session: Any, risks: list[Mapping], *, edited: Any) -> dict[str, Any]:
    """The one-risk view's features, completed risks and link-scale predictors.

    ``edited`` is the model in force, as in ``distribution_panel_payload``. The
    opened and the edited model are each asked once for all risks, in one
    frame, and the opened model's answer is reused while it is the one in force.
    """
    view, opened = _lss_view(session), session.reference_model
    if not isinstance(risks, list) or not 1 <= len(risks) <= MAX_RISKS:
        raise EditorValueError(f"Give between 1 and {MAX_RISKS} risks to compare.")
    columns = _required_columns(view._fitted.compiled_predictors)
    described = {column: _describe(session, view, column) for column in columns}
    features = {column: feature for column, (feature, _) in described.items()}
    native = {column: levels for column, (_, levels) in described.items()}
    completed = [_complete(features, native, risk) for risk in risks]

    # One frame: the reference risk, each risk, then each risk's features moved one at a time.
    reference = {column: feature["reference"] for column, feature in features.items()}
    alone = [{**reference, column: risk[column]} for risk in completed for column in columns]
    rows = [reference, *completed, *alone]
    frame = view.reference_row().loc[np.zeros(len(rows), dtype=np.intp)].reset_index(drop=True)
    for column in columns:
        frame[column] = [native[column].get(row[column], row[column]) for row in rows]
    fitted = _eta_of_frame(opened.lss, frame)
    revised = edited.lss if isinstance(edited, LSSModelView) else edited
    edited_eta = fitted if revised is opened.lss else _eta_of_frame(revised, frame)
    n = len(completed)
    own = slice(1, 1 + n)

    def effects(eta: np.ndarray) -> np.ndarray:
        return (eta[1 + n :] - eta[0]).reshape(n, len(columns), eta.shape[1])

    family = view.family
    path = _view_fast_path(view)
    counts = draws_counts(family)
    amounts = not counts and draws_amount_laws(family)
    kind = "counts" if counts else "risk" if amounts else "unavailable"
    scale = amount_scale(family)
    # The reference risk, then each risk. A row whose parameters cannot be formed is null.
    theta, formed = natural_rows(opened, fitted[: 1 + n])
    edited_theta, shown_formed = None, formed
    if edited_eta is not fitted:
        edited_theta, shown_formed = natural_rows(view, edited_eta[: 1 + n])
    shown = theta if edited_theta is None else edited_theta
    moments = law_moments(family, theta, scale=scale)
    shown_moments = moments if edited_theta is None else law_moments(family, shown, scale=scale)
    laws: list[dict | None] = [None] * n
    tables = None
    note = None
    if path is None and (amounts or counts):
        laws, tables, note = _risk_laws(
            family,
            theta[own],
            None if edited_theta is None else edited_theta[own],
            amounts=amounts,
            scale=scale,
        )
        for index, law in enumerate(laws):
            if law is not None and not formed[1 + index]:
                law["fitted"] = None
            if law is not None and law["edited"] is not None and not shown_formed[1 + index]:
                law["edited"] = None
    groups = None
    if counts:
        both = theta[own] if edited_theta is None else np.vstack([theta[own], edited_theta[own]])
        groups = count_groups(family, both)
    axis = None
    if amounts:
        axis = drawn_axis(
            family,
            theta[own],
            None if edited_theta is None else edited_theta[own],
            tables=tables,
            parameters=FAR_FROM_TRAINING,
            amounts=FAR_AMOUNTS,
        )

    def side(values: Any, row: int, ok: NDArray) -> Any:
        return values if ok[row] else None

    def described(index: int) -> dict[str, Any]:
        """Row ``index``'s natural parameters and moments, fitted and edited; null where the
        model's parameters cannot be formed for it."""
        return {
            "natural": {
                "fitted": side(theta[index].tolist(), index, formed),
                "edited": side(shown[index].tolist(), index, shown_formed),
            },
            "moments": {
                "fitted": side(moments[index], index, formed),
                "edited": side(shown_moments[index], index, shown_formed),
            },
        }

    return {
        "family": None if path is None else path.name,
        "parameters": _parameters(view),
        "amount_unit": view.amount_unit,
        "kind": kind,
        "reason": None if amounts or counts else no_distribution(view),
        "atom": amounts and bool(point_masses(family)),
        "features": list(features.values()),
        "reference": {
            "fitted": fitted[0].tolist(),
            "edited": edited_eta[0].tolist(),
            **described(0),
        },
        "risks": [
            {
                "values": values,
                "eta": {"fitted": fitted_row.tolist(), "edited": edited_row.tolist()},
                "effects": {"fitted": fitted_alone.tolist(), "edited": edited_alone.tolist()},
                **described(1 + index),
                "law": laws[index],
            }
            for index, (values, fitted_row, edited_row, fitted_alone, edited_alone) in enumerate(
                zip(
                    completed,
                    fitted[own],
                    edited_eta[own],
                    effects(fitted),
                    effects(edited_eta),
                    strict=True,
                )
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
    """Each risk's ``{"fitted", "edited"}`` table of its amounts or counts, every table, the
    fitted ones and then the edited ones, and the accuracy note.

    ``edited`` is ``None`` when the model in force is the fitted one, and so is each risk's
    edited table.
    """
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


def risk_row(session: Any, index: int | None = None) -> dict[str, Any]:
    """One training row's feature values; ``index=None`` draws a row at random."""
    view = _lss_view(session)
    frame = as_eager_frame(view.X_train)
    columns = _required_columns(view._fitted.compiled_predictors)
    arrays = {column: frame.column_array(column) for column in columns}
    # A model that reads no column has every row complete.
    complete = (
        np.logical_and.reduce([pd.notna(array) for array in arrays.values()])
        if arrays
        else np.ones(len(frame), dtype=bool)
    )
    if index is None:
        index = int(np.random.default_rng().choice(np.flatnonzero(complete)))
    elif isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(complete):
        raise EditorValueError(
            f"Row {index!r} is not a training row; choose 0 to {len(complete) - 1}."
        )
    elif not complete[index]:
        raise EditorValueError(f"Row {index} has a missing value; choose another row.")
    terms, at = view._fitted.compiled_predictors, slice(index, index + 1)
    values = {
        column: float(on_fitted_axis(terms, column, array[at])[0])
        if _takes_numbers(view, frame, column)
        else str(array[index])
        for column, array in arrays.items()
    }
    return {"values": values, "index": index}
