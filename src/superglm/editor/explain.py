"""Explain-tab rows and steps for a SuperGLM or SuperLSS, built from ``model.explain()``.

``Inputs`` describes the model's feature columns and completes browser rows from
``model.reference_row()``. ``explained`` calls ``explain()`` once per model (opened and in force)
with every offset at zero, from both the reference row and the first row; ``walks`` formats the
steps. ``glm_payload`` builds the SuperGLM response and ``risk_row`` returns one training row.

Not here: a SuperLSS's distributions (``lss.risk``) or a splice's rows (``splice.risk``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from numbers import Real
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm._warn import quiet_warnings
from superglm.distributional.api import SuperLSS
from superglm.distributional.prediction_design import _required_columns
from superglm.distributional.predictor import on_fitted_axis
from superglm.distributional.surfaces import _json_vector
from superglm.distributional.terms import _held_as_number
from superglm.editor.cv import _fit_in_force
from superglm.editor.errors import EditorKeyError, EditorValueError
from superglm.editor.evaluation import evaluation_datasets
from superglm.editor.lss.apply import _native_levels
from superglm.editor.lss.view import LSSModelView, lss_key
from superglm.inference.explanation import (
    Explanation,
    ParameterMoves,
    axis_marks,
    label,
    lss_explanation,
    reference_row,
)
from superglm.inference.prediction_errors import _glm_predictor
from superglm.offset_input import OFFSET

MAX_RISKS = 8
# A refusal names this many of a column's levels.
SHOWN_LEVELS = 5
NO_TRAINING_ROWS = (
    "Explain builds its reference row from the training rows, and this session holds none. "
    "Open the editor with train_data=(X, y)."
)


@dataclass(eq=False)
class Inputs:
    """Training-data column metadata and reference row, cached per fit and training frame."""

    fit: Any
    X: Any
    view: Any
    read: SimpleNamespace

    @classmethod
    def of(cls, session: Any) -> Inputs:
        view, fit, held = session.model, _fit_in_force(session.model), session._explain_inputs
        lss = isinstance(view, LSSModelView)
        splits = () if lss else evaluation_datasets(session)
        X = view.X_train if lss else next((d.X for d in splits if d.name == "train"), None)
        if X is None:
            raise EditorValueError(NO_TRAINING_ROWS)
        if held is None or held.fit is not fit or held.X is not X:
            read = view._fitted.compiled_predictors if lss else [_glm_predictor(view).predictor]
            held = cls(fit, X, view, SimpleNamespace(compiled_predictors=read))
            session._explain_inputs = held
        return held

    @cached_property
    def reference(self) -> pd.DataFrame:
        return reference_row(self.read.compiled_predictors, self.X)

    @cached_property
    def columns(self) -> list[str]:
        return [c for c in _required_columns(self.read.compiled_predictors) if c != OFFSET]

    def takes_numbers(self, column: str) -> bool:
        """Return whether ``column`` has a number box: ``False`` if any term reads it as levels."""
        return _held_as_number(self.read, as_eager_frame(self.X), column)

    def numbers(self, column: str, values: NDArray) -> NDArray[np.float64]:
        return on_fitted_axis(self.read.compiled_predictors, column, values)

    def names(self, column: str) -> dict[Any, str]:
        """Return the label of every level the terms on ``column`` have: 1.0 finds that of 1."""
        return {level: label for label, level in self._levels(column)}

    def labels(self, column: str, shown: Any) -> list[str]:
        """Return ``shown`` with each level's one label in ``names``: a term may write 1 as 1.0."""
        names, levels = self.names(column), dict(self._levels(column))
        return [names.get(levels.get(str(level)), str(level)) for level in shown]

    def _levels(self, column: str) -> list[tuple[str, Any]]:
        specs = (self.view._specs.get(key) for key in self._terms(column).values())
        return [pair for spec in specs if spec for pair in _native_levels(spec).items()]

    @cached_property
    def features(self) -> dict[str, tuple[dict, dict]]:
        """Return each column's feature entry and, for levels, a map from label to training value."""
        return {column: self._scan(column) for column in self.columns}

    def _scan(self, column: str) -> tuple[dict[str, Any], dict[str, Any]]:
        values = as_eager_frame(self.X).column_array(column)
        usual = as_eager_frame(self.reference).column_array(column)
        head = {"column": column, "terms": self._terms(column)}
        if self.takes_numbers(column):
            numbers = self.numbers(column, values[~pd.isna(values)])
            ends = {"min": float(np.nanmin(numbers)), "max": float(np.nanmax(numbers))}
            head["reference"] = float(self.numbers(column, usual)[0])
            return {**head, "kind": "numeric", **ends, "levels": None}, {}
        names = self.names(column)
        native = {name: level for level, name in names.items()}  # Levels no row holds included.
        native |= {names.get(v, str(v)): v for v in pd.factorize(values, sort=True)[1]}
        head["reference"] = names.get(usual[0], str(usual[0]))
        return {**head, "kind": "levels", "min": None, "max": None, "levels": [*native]}, native

    def _terms(self, column: str) -> dict[str, str]:
        """Map each parameter to its main-effect key on ``column``, else an interaction key."""
        found, lss = {}, isinstance(self.view, LSSModelView)
        for own in self.read.compiled_predictors:
            crossed = own.compiled.interaction_specs.items()
            reading = [name for name, spec in crossed if column in spec.parent_names]
            if name := column if column in own.compiled.specs else next(iter(reading), None):
                found[own.name if lss else "mean"] = lss_key(own.name, name) if lss else name
        return found

    def rows(self, session: Any, asked: Any) -> tuple[list[dict], list[dict], pd.DataFrame]:
        """Validate and complete ``asked``, returning ``(features, completed, frame)``."""
        if not isinstance(asked, list) or not 1 <= len(asked) <= MAX_RISKS:
            raise EditorValueError(f"Give between 1 and {MAX_RISKS} rows to compare.")
        features = {column: feature for column, (feature, _) in self.features.items()}
        native = {column: levels for column, (_, levels) in self.features.items()}
        for column, feature in features.items():  # An open term's levels keep its order.
            keys = [key for key in feature["terms"].values() if key in session.terms]
            shown = next(filter(None, (session.terms[key].levels for key in keys)), None)
            if native[column] and shown:
                features[column] = {**feature, "levels": self.labels(column, shown)}
        completed = [_complete(features, native, row) for row in asked]
        every = [{c: feature["reference"] for c, feature in features.items()}, *completed]
        frame = self.reference.loc[np.zeros(len(every), dtype=np.intp)].reset_index(drop=True)
        for column in self.columns:
            frame[column] = [native[column].get(row[column], row[column]) for row in every]
        return [*features.values()], completed, frame


def _complete(features: dict[str, dict], native: dict[str, dict], risk: Mapping) -> dict[str, Any]:
    """Complete ``risk`` with reference values for omitted columns."""
    if not isinstance(risk, Mapping):
        raise EditorValueError("Each row is a mapping from a data column to its value.")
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


def explained(opened: Any, edited: Any, frame: pd.DataFrame) -> tuple[Explanation, Explanation]:
    """Return ``(opened, edited)`` explanations from the reference row (0) and the first row (1)."""
    n = len(frame) - 1
    rows = frame.iloc[[*range(1, n + 1), *range(2, n + 1)]].reset_index(drop=True)
    reference = frame.iloc[[0] * n + [1] * (n - 1)].reset_index(drop=True)
    none = np.zeros(len(rows))

    def of(model: Any) -> Explanation:
        if not isinstance(model, SuperLSS):
            return model.explain(rows, offset=none, reference=reference)
        its = {"reference": reference, "reference_offsets": None}
        return lss_explanation(model, rows, {"offsets": None}, its, no_offset=True)

    with quiet_warnings():  # Unsettled steps are marked on the step itself.
        first = of(opened)
        return first, first if edited is opened else of(edited)


def _steps(found: Explanation, part: ParameterMoves, row: int, keys: list) -> dict[str, Any]:
    """Return one parameter's walk figures; entries are ``None`` where unused or non-finite."""
    moves = np.array([part.moves[key][row] if key in part.moves else np.nan for key in keys])
    with np.errstate(over="ignore"):
        effects = part.shown.to_display(moves)
    return {
        "start": float(part.start[row]),
        "amounts": _json_vector(found._amounts(part, row, np.nan_to_num(moves))),
        "moves": _json_vector(moves),
        "effects": _json_vector(effects),
        "settled": [not (k in part.moves and part.unsettled[k][row]) for k in keys],
        "held": [part.held.get(key, "") for key in keys],
    }


def walks(found: tuple[Explanation, Explanation], completed: list[dict]) -> list[dict[str, Any]]:
    """Return each row's walks from the reference row and from the first row (``None`` for row 0).

    Orders steps by the model in force (largest first, each pair after its later input), keeping
    any differing single input even at zero move and any pair that moves in either model.
    """
    n = len(completed)
    opened, edited = found

    def walk(row: int) -> dict[str, Any]:
        its, own = edited.reference.iloc[row], edited.rows.iloc[row]
        differs = {(column,) for column in own.index if own[column] != its[column]}

        def taken(one: Explanation) -> list:
            ranked = one._ranked(lambda part, key: abs(part.moves[key][row]))
            return [key for key in ranked if key in differs or one._moved(key)[row]]

        keys = taken(edited)
        for key in taken(opened):
            if key not in keys:
                after = [at for at, one in enumerate(keys) if one[0] in key and len(one) == 1]
                keys.insert(after[-1] + 1 if after else len(keys), key)
        return {
            "steps": [
                {"label": str(label(key)), "column": key[0] if len(key) == 1 else None}
                for key in keys
            ],
            "fitted": [_steps(opened, part, row, keys) for part in opened.parameters],
            "edited": [_steps(edited, part, row, keys) for part in edited.parameters],
        }

    return [{"reference": walk(i), "first": walk(n + i - 1) if i else None} for i in range(n)]


def _axis(part: ParameterMoves, walk: dict[str, Any]) -> dict[str, Any]:
    """Return the link-scale axis bounds and round display marks for a waterfall walk."""
    steps = walk["edited"][0]
    at = steps["start"] + np.cumsum([0.0, *(move or 0.0 for move in steps["moves"])])
    room = 0.07 * (float(np.ptp(at)) or 1.0)
    low, high = float(at.min() - room), float(at.max() + room)
    marks = [{"at": place, "text": text} for place, text in axis_marks(part.amount, low, high)]
    return {"low": low, "high": high, "marks": marks}


def _mean_ranges(model: Any, found: Explanation, rows: pd.DataFrame) -> list[list[float] | None]:
    """Return each row's 95% mean interval, or ``None`` where non-finite."""
    interval = found.interval  # explain() computes a single row's.
    if len(rows) > 1:
        with quiet_warnings():
            interval = model.mean_interval(rows, offset=np.zeros(len(rows)))
    ends = [[math.nan] * 2] if interval is None else interval.iloc[:, 1:].to_numpy().tolist()
    return [pair if all(map(math.isfinite, pair)) else None for pair in ends]


def glm_payload(session: Any, risks: list[Mapping], *, edited: Any) -> dict[str, Any]:
    """Return the SuperGLM Explain payload, comparing ``edited`` against ``session.reference_model``."""
    features, completed, frame = Inputs.of(session).rows(session, risks)
    opened, rows = session.reference_model, frame.iloc[1:].reset_index(drop=True)
    found = explained(opened, edited, frame)
    before = _mean_ranges(opened, found[0], rows)
    after = before if edited is opened else _mean_ranges(edited, found[1], rows)
    part, answered = found[1].parameters[0], walks(found, completed)
    for walk in (one for own in answered for one in own.values() if one):
        walk["axis"] = _axis(part, walk)
    shown = {"name": part.name, "label": part.label, "role": "average", "rule": part._rule[0]}
    return {
        "kind": "mean",
        "parameters": [{**shown, "display": part.shown.to_payload()}],
        "amount_unit": None,
        "features": features,
        "risks": [
            {"values": values, "walks": own, "range": {"fitted": its, "edited": now}}
            for values, own, its, now in zip(completed, answered, before, after, strict=True)
        ],
    }


def risk_row(session: Any, index: int | None = None) -> dict[str, Any]:
    """Return one complete training row's feature values (random when ``index`` is ``None``)."""
    inputs = Inputs.of(session)
    frame = as_eager_frame(inputs.X)
    arrays = {column: frame.column_array(column) for column in inputs.columns}
    complete = np.ones(len(frame), dtype=bool)
    for array in arrays.values():
        complete &= pd.notna(array)
    if index is None:
        index = int(np.random.default_rng().choice(np.flatnonzero(complete)))
    elif isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(complete):
        raise EditorValueError(
            f"Row {index!r} is not a training row; choose 0 to {len(complete) - 1}."
        )
    elif not complete[index]:
        raise EditorValueError(f"Row {index} has a missing value; choose another row.")
    at = slice(index, index + 1)
    values = {
        column: float(inputs.numbers(column, array[at])[0])
        if inputs.takes_numbers(column)
        else inputs.names(column).get(array[index], str(array[index]))
        for column, array in arrays.items()
    }
    return {"values": values, "index": index}
