"""Per-input prediction explanations against a reference row, on the link scale.

``glm_explanation`` and ``lss_explanation`` build an ``Explanation``; ``reference_row`` builds a
reference row from data. Each input moves alone and each pair gets its excess over both single
moves, so moves sum to the link difference regardless of base levels.

Method: baseline row (Sundararajan & Najmi, ICML 2020); pair (Gosiewska & Biecek, 2019, eq. 3).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._frame import EagerFrame, as_eager_frame
from superglm._link_display import DisplayTransform, shown_on, transform_for_link
from superglm._row_arrays import holds_dates
from superglm._warn import quiet_warnings
from superglm.distributional import link_predictors as links
from superglm.distributional._common import row_index
from superglm.distributional.family import ClassFamily, DefaultPredictionFamily
from superglm.distributional.offsets import offset_columns, prediction_offsets
from superglm.distributional.posterior import _single_parameter
from superglm.distributional.prediction_design import _required_columns
from superglm.distributional.predictor import on_fitted_axis
from superglm.distributional.response import response_spec
from superglm.distributional.surfaces import _json_vector
from superglm.distributional.terms import _fitted_levels, _held_as_number, centre_row
from superglm.features.constraint import rules_of
from superglm.inference.prediction_errors import _glm_predictor, _glm_rows, fill, reference_frame
from superglm.inference.undetermined import Side, rows_differ, warn_of
from superglm.model.base import predicted_mean
from superglm.offset_input import OFFSET

#: One input column name, or a pair of column names joined by an interaction.
type Key = tuple[Hashable, ...]

#: What a step does on each link, and what its figure is.
_RULES = {
    "log": ("each bar multiplies", "factor"),
    "floored_log": (
        "each bar multiplies the part above the floor",
        "factor of the part above the floor",
    ),
    "logit": ("each bar multiplies the odds", "factor of the odds"),
    "identity": ("each bar adds", "amount added"),
}


@dataclass(frozen=True, eq=False)
class ParameterMoves:
    """Link-scale moves for one parameter, one entry per row per key.

    ``start`` varies with the offset; ``unsettled`` marks undetermined moves and ``held`` maps
    each held key to its reason (``"offset"``, ``"edited by hand"`` or ``"shape rule"``).
    """

    name: str
    label: str
    shown: DisplayTransform
    natural: Callable[[NDArray], NDArray]
    start: NDArray[np.float64]
    moves: Mapping[Key, NDArray[np.float64]]
    unsettled: Mapping[Key, NDArray[np.bool_]]
    held: Mapping[Key, str]

    def amount(self, eta: NDArray) -> NDArray[np.float64]:
        """Return ``eta`` on the parameter's display scale (``1 / theta`` for overdispersion)."""
        values = np.asarray(self.natural(np.asarray(eta)), dtype=np.float64)
        return values if self.shown.increasing else 1.0 / values

    @property
    def _rule(self) -> tuple[str, str]:
        """Return ``(bar_rule, effect_label)`` describing steps on this parameter's link."""
        scale = f"on the {self.shown.link} scale"
        return _RULES.get(self.shown.link, (f"each bar adds {scale}", f"amount added {scale}"))

    def middle(self, key: Key) -> NDArray[np.float64]:
        """Return the ends of the middle 90% of ``key``'s settled moves (zeros if none)."""
        settled = self.moves[key][~self.unsettled[key]]
        return np.percentile(settled, [5, 95]) if len(settled) else np.zeros(2)


@dataclass(frozen=True, eq=False)
class Explanation:
    """Per-input explanation of how rows differ from a reference row.

    Attributes
    ----------
    rows, reference : DataFrame
        Model input columns for the explained rows and reference row(s).
    parameters : tuple
        One ``ParameterMoves`` per parameter (a single ``"mean"`` entry for ``SuperGLM``).
    interval : DataFrame or None
        ``mean_interval()`` for a single explained row when all non-NA; ``None`` otherwise.
    average : str or None
        Parameter name matching the mean, or ``None`` when no single parameter does.
    edited : tuple of str
        Terms edited by hand; the model is explained as it stands.
    """

    rows: pd.DataFrame
    reference: pd.DataFrame
    parameters: tuple[ParameterMoves, ...]
    interval: pd.DataFrame | None
    average: str | None
    edited: tuple[str, ...]
    _numbers: Mapping[Any, NDArray[np.float64]]
    _predicted: Callable[..., tuple[NDArray, NDArray]] | None = None

    @np.errstate(over="ignore")
    def table(self, row: int = 0, parameter: str | None = None) -> pd.DataFrame:
        """Return one row's steps for ``parameter`` (first if ``None``), at position ``row``.

        Ordered largest first by the first parameter (ties by later ones), each pair (``"a × b"``)
        after its later input. ``move`` is on the link scale; ``effect`` is a factor (log or
        floored log), odds ratio (logit) or link-scale move; ``before``/``after`` are parameter
        values (``1 / theta`` for overdispersion, ``NaN`` if undefined); ``settled`` is ``False``
        if undetermined; ``held`` is ``"offset"``, ``"edited by hand"``, ``"shape rule"`` or ``""``.
        """
        parts = {part.name: part for part in self.parameters}
        if (part := parts.get(parameter or self.parameters[0].name)) is None:
            raise ValueError(f"parameter must be one of {list(parts)}, not {parameter!r}.")
        ranked = self._ranked(lambda part, key: abs(part.moves[key][row]))
        keys = [key for key in ranked if key in part.moves]
        moves = np.array([part.moves[key][row] for key in keys], dtype=np.float64)
        running = self._amounts(part, row, moves)
        its, own = self.reference.iloc[row if len(self.reference) > 1 else 0], self.rows.iloc[row]
        table = {
            "input": [label(key) for key in keys],
            "from": pd.Series([its.get(k[0]) if len(k) == 1 else None for k in keys], dtype=object),
            "to": pd.Series([own.get(k[0]) if len(k) == 1 else None for k in keys], dtype=object),
            "move": moves,
            "effect": part.shown.to_display(moves),
            "before": running[:-1],
            "after": running[1:],
            "settled": [not part.unsettled[key][row] for key in keys],
            "held": [part.held.get(key, "") for key in keys],
        }
        return pd.DataFrame(table)

    @quiet_warnings()
    def _amounts(self, part: ParameterMoves, row: int, moves: NDArray) -> NDArray[np.float64]:
        """Return ``part`` at the reference and after each of its ``moves``.

        An end whose parameters form no distribution is ``NaN``, as in ``predict_parameters()``.
        """
        values = part.amount(part.start[row] + np.cumsum(np.r_[0.0, moves]))
        if self._predicted is not None:
            every = [[p.start[row], sum(m[row] for m in p.moves.values())] for p in self.parameters]
            empty = self._predicted(eta=np.cumsum(every, axis=1).T)[1]
            for end in np.flatnonzero(empty[:, self.parameters.index(part)]):
                values[-end] = np.nan
        return values

    def plot(
        self, *, unit: str | None = None, start: str = "Reference", end: str = "This row"
    ) -> Any:
        """Return a waterfall (one row) or strips (many), one panel per parameter with inputs.

        ``unit`` labels the average; ``start`` and ``end`` name the rows (``end`` for one row).
        """
        from superglm.plotting.explanation import draw_overview, draw_row

        if not len(self.rows):
            raise ValueError("explain() was given no rows, so there is nothing to draw.")
        if len(self.rows) == 1:
            return draw_row(self, unit=unit, start=start, end=end)
        return draw_overview(self, start=start)

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict of link-scale moves, with ``None`` for blanks."""

        def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
            text = frame.to_json(orient="records", date_format="iso", double_precision=15)
            return json.loads(str(text)) or [{} for _ in frame.index]  # No columns.

        return {
            "schema_version": 1,
            "rows": records(self.rows),
            "reference": records(self.reference),
            "interval": None if self.interval is None else records(self.interval),
            "edited": list(self.edited),
            "parameters": [
                {"name": p.name, "label": p.label, "start": _json_vector(p.start)}
                | p.shown.to_payload()
                for p in self.parameters
            ],
            "moves": [
                {
                    "parameter": part.name,
                    "inputs": [str(label((name,))) for name in key],
                    "move": _json_vector(part.moves[key]),
                    "settled": _json_vector(~part.unsettled[key]),
                    "held": part.held.get(key, ""),
                }
                for part in self.parameters
                for key in part.moves
            ],
        }

    def _ranked(self, size: Callable[[ParameterMoves, Key], float]) -> list[Key]:
        """Return keys by descending ``size`` across parameters, each pair after its later input."""
        sizes = {
            key: [-size(part, key) if key in part.moves else 0.0 for part in self.parameters]
            for key in dict.fromkeys(key for part in self.parameters for key in part.moves)
        }
        singles = sorted((key for key in sizes if len(key) == 1), key=sizes.__getitem__)
        place = {name: at for at, (name,) in enumerate(singles)}
        return sorted(sizes, key=lambda key: (max(place[c] for c in key), len(key), sizes[key]))

    def _moved(self, key: Key) -> NDArray[np.bool_]:
        """Return a mask of rows where ``key`` has a non-zero or unsettled move in any parameter."""
        parts = [part for part in self.parameters if key in part.moves]
        return np.any([(p.moves[key] != 0.0) | p.unsettled[key] for p in parts], axis=0)


def label(key: Key) -> Any:
    """Return the step label: column name, ``"Offset"`` for ``OFFSET``, or ``"a × b"``."""
    names = ["Offset" if name == OFFSET else name for name in key]
    return names[0] if len(names) == 1 else " × ".join(map(str, names))


def axis_marks(
    amount: Callable[[NDArray], NDArray], low: float, high: float
) -> list[tuple[float, str]]:
    """Return up to five round values of ``amount`` on ``[low, high]`` with their axis positions.

    Each mark has the fewest figures that keep it between the midpoints to its neighbours, and is
    left out where ten cannot; returns ``[]`` when no monotonic values exist.
    """
    at = np.linspace(low, high, 2001)
    with np.errstate(all="ignore"):
        seen = amount(at)
        seen[~np.isfinite(seen)] = np.nan
        ways = np.sign(np.diff(seen, append=np.nan))
    # Mark one monotonic range: on a square-root link the mean turns round at 0.
    one_way = ways == np.sign(np.nansum(ways))
    if not one_way.any():
        return []
    at, seen = at[one_way], seen[one_way]
    near = np.sort(seen[len(seen) // 10 :: len(seen) // 5 + 1])
    edges = [seen.min(), *(near[:-1] + np.diff(near) / 2), seen.max()]
    marks = []
    for value, lowest, highest in zip(near.tolist(), edges, edges[1:], strict=False):
        places = -math.floor(math.log10(abs(value) or 1.0)) - 1
        tries = (round(value, places + more) + 0.0 for more in range(11))  # + 0.0: no "-0".
        marks += [mark for mark in tries if lowest < mark < highest][:1]
    order = np.argsort(seen, kind="stable")
    places = np.interp(marks, seen[order], at[order])
    said = [f"{mark:,.10g}".replace("-", "−") for mark in marks]
    return list(zip(places.tolist(), said, strict=True))


@quiet_warnings()  # _explanation says it once.
def _moves(
    predictor: Any, sides: Any, offset: Any, edited: Any, pairs: dict, causes: Counter, whole=True
) -> tuple[NDArray, dict[Key, NDArray], dict[Key, NDArray], dict[Key, str]]:
    """Return ``(start, moves, unsettled, held)`` for one predictor; mutates ``pairs``, ``causes``.

    ``offset`` is ``(values, change, column)``; ``change`` is ``None`` for no offset step and joins
    ``column``'s step if it is an input. ``edited`` names hand-edited terms (``"mean:age"`` on
    ``SuperLSS``).
    """
    offset, added, its_column = offset
    (frame, beside), inputs = sides, _required_columns((predictor.predictor,))
    at = np.zeros(len(frame), dtype=np.intp) if len(beside) == 1 else np.arange(len(frame))
    base = {name: beside.column_array(name)[at] for name in inputs}
    own: dict[Hashable, Any] = {name: frame.column_array(name) for name in inputs}
    compared = [Side(cast(Any, SimpleNamespace(columns=c)), slice(None)) for c in (own, base)]

    def moved(*names: Hashable) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        rows = pd.DataFrame({**base, **{name: own[name] for name in names}})
        values, target = np.empty((len(frame), 1)), as_eager_frame(rows)
        said, unsettled = fill([(predictor, values, None)], target, beside, population=not whole)
        causes.update(said - causes)  # The most rows of any one move.
        return values[:, 0], unsettled

    at_reference = np.empty((len(beside), 1))
    fill([(predictor, at_reference, None)], beside, population=not whole)
    start = at_reference[at, 0] + (0.0 if offset is None else np.asarray(offset, dtype=float))
    moves, unsettled = {}, {}
    for name in inputs:
        moves[(name,)], unsettled[(name,)] = moved(name)
    terms = held_terms(predictor.predictor, edited, None if added is None else its_column, pairs)
    for pair in (key for key in terms if len(key) > 1):
        one, two = ((name,) for name in pair)
        both, unclear = moved(*pair)
        # With one input at the reference's value the joint move is the other's own: no extra.
        apart = np.all([rows_differ(compared, key, len(frame)) for key in (one, two)], axis=0)
        unsettled[pair] = apart & (unclear | unsettled[one] | unsettled[two])
        extra = both - moves[one] - moves[two]
        size = np.abs(both) + np.abs(moves[one]) + np.abs(moves[two])
        extra[np.abs(extra) <= 64.0 * np.finfo(np.float64).eps * size] = 0.0  # Rounding alone.
        moves[pair] = extra
    if added is not None:
        key = (its_column if its_column in inputs else OFFSET,)
        if key not in moves:
            moves[key], unsettled[key] = 0.0, np.zeros(len(frame), dtype=np.bool_)
        moves[key], start = moves[key] + added, start - added
    return start, moves, unsettled, {key: why for key, why in terms.items() if why}


def held_terms(predictor: Any, edited: Any, offset: Hashable | None, pairs: dict) -> dict[Key, str]:
    """Return why each term's inputs are held (``""`` if free), and the offset unless a term fits it.

    ``offset`` is the column it is read from, ``OFFSET`` beside the rows, or ``None`` without one.
    """
    compiled, held = predictor.compiled, {}
    for name, spec in {**compiled.specs, **compiled.interaction_specs}.items():
        its = tuple(getattr(spec, "parent_names", (name,)))
        key = pairs.setdefault(frozenset(its), its)
        by_hand = name in edited or f"{predictor.name}:{name}" in edited
        why = "edited by hand" if by_hand else "shape rule" if rules_of(spec) else ""
        held[key] = why if by_hand else held.get(key) or why
    if offset is not None and offset not in _required_columns((predictor,)):
        held[(OFFSET,)] = "offset"
    return held


def described(model: Any) -> list[tuple[Any, ...]]:
    """Return each parameter's name, label, scale, offset column (or ``OFFSET``) and predictor."""
    if hasattr(model, "_distribution"):
        return [("mean", "Mean", shown_on(model), OFFSET, _glm_predictor(model).predictor)]
    fitted, parts = model._require_fitted(), []
    read = fitted.fit_state.predictor_templates, fitted.layout.predictors
    read = zip(fitted.family.parameters, *read, fitted.compiled_predictors, strict=True)
    for spec, template, state, predictor in read:
        size, columns = spec.role == "size", offset_columns([template])
        shown = transform_for_link(state.link, reciprocal=size)
        said = spec.name if size and shown.increasing else spec.label or spec.name
        column = columns[0] if len(columns) == 1 else OFFSET
        parts.append((spec.name, said, shown, column, predictor))
    return parts


def as_number(read: Sequence[Any], frame: EagerFrame, name: Hashable) -> bool:
    """Return whether ``read`` treats ``name`` as numbers or dates rather than levels."""
    fitted = SimpleNamespace(compiled_predictors=read)
    dates = holds_dates(frame.column_array(name)) and _fitted_levels(fitted, name) is None
    return dates or _held_as_number(fitted, frame, name)


def reference_row(read: Sequence[Any], X: Any, offsets: Sequence[str] = ()) -> pd.DataFrame:
    """Return a one-row reference: median of numbers, dates and offsets; commonest fitted level."""
    frame = as_eager_frame(X)
    names = [c for c in dict.fromkeys((*_required_columns(read), *offsets)) if c != OFFSET]
    frame.require_columns(tuple(names))
    row = centre_row(SimpleNamespace(compiled_predictors=read), frame, names)
    for name in names:
        values = frame.column_array(name)
        if name in offsets:
            row[name] = np.nanmedian(on_fitted_axis(read, name, values))
        elif holds_dates(values) and row[name].notna()[0] and as_number(read, frame, name):
            values = np.sort(values[~pd.isna(values)])
            row[name] = values[(len(values) - 1) // 2]
    return row


def _explanation(
    model: Any, X: Any, own: dict, sides: Any, read: Any, causes: Any, averaged: Any, **about: Any
) -> Explanation:
    """Assemble an ``Explanation``, warning once; keeps one row's ``mean_interval()`` if non-NA."""
    names, frame = _required_columns(read), sides[0]
    marks = [mark for part in about["parameters"] for mark in part.unsettled.values()]
    warn_of(causes, np.flatnonzero(np.any(marks, 0)), named="_predicted" in about, errors=False)
    with quiet_warnings(message="" if causes else "Blank |Every row |X column "):  # Said already.
        interval = model.mean_interval(X, **own) if averaged and len(frame) == 1 else None
    rows, its = ({name: side.column_array(name) for name in names} for side in sides)
    numbers = {c: on_fitted_axis(read, c, rows[c]) for c in names if as_number(read, frame, c)}
    return Explanation(
        pd.DataFrame(rows, index=row_index(X, len(frame))),
        pd.DataFrame(its, index=range(len(sides[1]))),
        interval=interval if interval is not None and interval.notna().all(axis=None) else None,
        _numbers=numbers,
        **about,
    )


def glm_explanation(model: Any, X: Any, own: dict[str, Any], its: dict[str, Any]) -> Explanation:
    """Build an ``Explanation`` for ``SuperGLM.explain`` from row and reference keyword dicts."""
    reference_frame(its["reference"], as_eager_frame(X), ())  # Refuses None by name.
    asked, causes = _glm_rows(model, X, **own, **its, errors=False), Counter()
    sides, whole = (asked.frame, asked.reference), own["random_effects"] != "population"
    offset, read = (own["offset"], asked.offset, OFFSET), [asked.predictor.predictor]
    edited = (getattr(model, "_editor_edits", None) or {}).get("terms", ())
    found = _moves(asked.predictor, sides, offset, edited, {}, causes, whole)
    mean = partial(predicted_mean, model, warn=False)
    parameters = (ParameterMoves("mean", "Mean", shown_on(model), mean, *found),)
    about = {"parameters": parameters, "average": "mean", "edited": tuple(map(str, edited))}
    return _explanation(model, X, own, sides, read, causes, True, **about)


def _parameter_values(fitted: Any, index: int, eta: NDArray) -> NDArray[np.float64]:
    """Return parameter ``index`` at ``eta`` on its natural scale, ``NaN`` outside its domain."""
    values, outside = fitted.values_or_gaps(eta, index)
    return np.where(outside, np.nan, values)


def lss_explanation(
    model: Any, X: Any, own: dict[str, Any], its: dict[str, Any], *, no_offset: bool = False
) -> Explanation:
    """Build an ``Explanation`` for ``SuperLSS.explain`` from row and reference keyword dicts.

    ``no_offset`` drops every declared offset, a column that is also an input keeping its value as
    an input, and leaves ``interval`` out.
    """
    fitted, frame = model._require_fitted(), as_eager_frame(X)
    family, read = fitted.family, fitted.compiled_predictors
    templates, by_hand = fitted.fit_state.predictor_templates, its["reference_offsets"]
    if no_offset:
        templates = [SimpleNamespace(name=template.name) for template in templates]
    beside, added = links._reference(
        fitted, frame, its["reference"], own["offsets"], by_hand, templates
    )
    offsets = prediction_offsets(templates, frame, own["offsets"])
    predictors = links._with_directions(fitted, links.link_predictors(fitted), errors=False)
    sides, edited = (frame, beside), model._hand_edited_terms
    pairs, causes, parameters = {}, Counter(), []
    for (name, said, shown, column, _), predictor in zip(described(model), predictors, strict=True):
        offset = offsets[name], added[name], OFFSET if name in (by_hand or {}) else column
        found = _moves(predictor, sides, offset, edited, pairs, causes)
        natural = partial(_parameter_values, fitted, predictor.state.parameter_index)
        parameters.append(ParameterMoves(name, said, shown, natural, *found))
    several = isinstance(family, ClassFamily) or response_spec(family).shape
    averaged = isinstance(family, DefaultPredictionFamily) and not (several or no_offset)
    at = _single_parameter(family, "mean")
    average = None if at is None else family.parameters[at].name
    about = {"parameters": tuple(parameters), "average": average, "edited": edited}
    about["_predicted"] = partial(fitted._predicted_parameters, None, None)
    return _explanation(model, X, own, sides, read, causes, averaged, **about)
