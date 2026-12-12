"""What the editor draws of an interaction, and of the slices a term's reaching rules hold.

An interaction ``f(x, z)`` adds to one linear predictor. Its view draws ``f`` alone along its
first input ``x``, one curve per band of the second input ``z``: each level of a factor, each
level of an ordered term, or for a number its weighted 10th, 30th, 50th, 70th and 90th
percentiles. That is what the interaction's own rules hold.

The gap strip under it draws each band against the reference band, every other input held:
``f(x, b) - f(x, r) + h(b) - h(r)``, with ``h`` the main term of ``z``, on the display scale
(a difference on an additive display, its ``exp`` on a log link, the odds ratio on a logit).
A differences rule compares a higher band with a lower one, in a factor's listed order when it
has two levels, so the reference is the lowest band there; a factor of more levels, which takes
no such rule, keeps its base. Every number is read from the terms' own scorers, the ones
``predict`` adds, never from a ratio of predictions, which another interaction on ``z`` moves.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from superglm.editor.display import display_for, term_y_label
from superglm.editor.lss import is_lss, lss_term_fields
from superglm.editor.lss.rules import _held_payload, drawn_text
from superglm.editor.lss.view import column_of, interaction_users, lss_key, split_key
from superglm.editor.splice.view import is_splice
from superglm.features.constraint import reaches_interactions, rules_of
from superglm.features.ordered_categorical import resolve_interaction_parent_of
from superglm.plotting.comparison import _feature_beta

# The second input's weighted percentiles a number is sliced at.
SLICES = (0.1, 0.3, 0.5, 0.7, 0.9)
# The points along an input that no term draws: a factor smooth's variable alone.
_GRID = 200
_KINDS = {
    "SplineCategorical": "curve per level",
    "NumericCategorical": "slope per level",
    "PolynomialCategorical": "polynomial per level",
    "CategoricalInteraction": "levels × levels",
    "TensorInteraction": "tensor",
    "NumericInteraction": "product",
    "PolynomialInteraction": "polynomial surface",
    "FactorSmooth": "factor smooth",
}


class Bands(NamedTuple):
    """The second input's bands: their labels (a number's slices are numbers), the values its
    column holds there, and which is the reference."""

    labels: list[str] | list[float]
    values: NDArray
    reference: int


def interaction_views(session: Any) -> dict[str, dict[str, Any]]:
    """Each interaction's view, keyed as the model keys it; a splice shows none."""
    if is_splice(session.model):
        return {}
    return {str(key): _view(session, key) for key in session.model._interaction_specs}


def reached_payload(session: Any, name: str) -> list[dict[str, Any]] | None:
    """The slices term ``name``'s reaching rules hold, one list of curves per interaction.

    A slice is the term's curve plus every interaction the rules reach, the others at their
    reference band, on the term's display: what a cap or a shape rule holds, so it stays
    inside the term's cap. None when the term's rules reach no interaction.
    """
    model = session.model
    keys = interaction_users(model, name) if reaches_interactions(model._specs[name]) else []
    if not keys:
        return None
    term, column = session.terms[name], column_of(model, name)
    along = term.x if term.levels is None else np.array(term.levels, dtype=object)
    pieces = []
    for key in keys:
        partner = next(str(p) for p in model._interaction_specs[key].parent_names if p != column)
        bands = _bands(session, key, partner)
        pieces.append((key, partner, bands, _table(model, key, column, along, partner, bands)))
    held = term.edited_log_effect + sum(table[bands.reference] for *_, bands, table in pieces)
    display = display_for(model, name)
    return [
        {
            "interaction": key,
            "partner": partner,
            "bands": bands.labels,
            "series": [_shown(display, held - table[bands.reference] + row) for row in table],
        }
        for key, partner, bands, table in pieces
    ]


def _view(session: Any, key: str) -> dict[str, Any]:
    model = session.model
    spec = model._interaction_specs[key]
    along, across = map(str, spec.parent_names)
    x, values, levels = _grid(session, key, along)
    bands = _bands(session, key, across)
    table = _table(model, key, along, values, across, bands)
    main = _main(model, key, across, bands.values)
    r, display = bands.reference, display_for(model, key)
    gap = table - table[r] + (main - main[r])[:, None]
    rules = rules_of(spec)
    held = _held_payload(model, key)
    said = [drawn_text(model, key, rules)] if rules else []
    if held["from"]:
        said.append(held["text"])
    view = {
        "title": f"{along} × {across}",
        "kind": _KINDS.get(type(spec).__name__, "interaction"),
        "x": [float(v) for v in x],
        "levels": levels,
        "x_label": along,
        "y_label": term_y_label(model, key),
        "bands": bands.labels,
        "band_label": across,
        "reference": bands.labels[r],
        "series": [_shown(display, row) for row in table],
        "gap": [None if b == r else _shown(display, row) for b, row in enumerate(gap)],
        "rules": {"text": "; ".join(said), "fit": True, "kept": False} if said else None,
        "display": display.to_payload(),
    }
    if is_lss(model):
        fields = lss_term_fields(model, key)
        view.update({k: fields[k] for k in ("parameter", "parameter_label", "parameter_role")})
    return view


def _grid(session: Any, key: str, column: str) -> tuple[NDArray, NDArray, list[str] | None]:
    """Where ``column`` is drawn along the axis, what its column holds there, and its levels.

    The term on ``column`` gives its own grid or levels; a factor smooth's variable, which no
    term declares, is drawn evenly over its fitted range.
    """
    term = session.terms.get(_term_key(session.model, key, column))
    if term is None:
        spline = session.model._interaction_specs[key]._spline
        values = np.linspace(spline._lo, spline._hi, _GRID)
        return values, values, None
    if term.levels is None:
        return term.x, term.x, None
    return (
        np.arange(len(term.levels), dtype=float),
        np.array(term.levels, dtype=object),
        list(term.levels),
    )


def _bands(session: Any, key: str, column: str) -> Bands:
    """``column``'s bands across an interaction: a factor's or an ordered term's levels in
    their listed order, else the weighted percentiles of its term's rows (``SLICES``), read
    from the term's weights on the editor's grid. A factor smooth's group has no term."""
    model = session.model
    name = _term_key(model, key, column)
    spec, term = model._specs.get(name), session.terms.get(name)
    levels = model._interaction_specs[key]._levels if term is None else term.levels
    if levels is not None:
        levels = list(getattr(spec, "_levels", None) or levels)
        base = getattr(spec, "_base_level", None)
        first = base is None or len(levels) == 2 or spec._term_kind == "ordered"
        reference = 0 if first else levels.index(base)
        return Bands([str(level) for level in levels], np.array(levels, dtype=object), reference)
    share = np.cumsum(term.weights) / np.sum(term.weights)
    at = np.unique(term.x[np.minimum(np.searchsorted(share, SLICES), term.x.size - 1)])
    return Bands([float(value) for value in at], at, 0)


def _table(model: Any, key: str, along: str, x: NDArray, across: str, bands: Bands) -> NDArray:
    """``f`` on the link scale at every ``x`` of ``along`` and band of ``across``: a row per band.

    Each column enters as the fit read it (``resolve_interaction_parent_of``) and is scored by
    the interaction's own ``score``, the one ``predict`` adds.
    """
    spec = model._interaction_specs[key]
    n, m = len(x), len(bands.values)
    columns = {along: np.tile(x, m), across: np.repeat(bands.values, n)}
    parents = [str(p) for p in spec.parent_names]
    specs = [model._specs.get(_term_key(model, key, p)) for p in parents]
    left, right = (
        resolve_interaction_parent_of(spec, parent, columns[p])[1]
        for p, parent in zip(parents, specs, strict=True)
    )
    return np.asarray(spec.score(left, right, _coefficients(model, key)), float).reshape(m, n)


def _main(model: Any, key: str, column: str, values: NDArray) -> NDArray:
    """The main term of ``column`` at ``values`` on the link scale; zero where it has none."""
    name = _term_key(model, key, column)
    spec = model._specs.get(name)
    if spec is None:
        return np.zeros(len(values))
    return np.asarray(spec.score(values, _coefficients(model, name)), dtype=np.float64)


def _coefficients(model: Any, key: str) -> NDArray:
    return model.term_coefficients(key) if is_lss(model) else _feature_beta(model, key)


def _term_key(model: Any, key: str, column: str) -> str:
    """The editor's key of the term on ``column`` in the predictor interaction ``key`` is in."""
    return lss_key(split_key(key)[0], column) if is_lss(model) else column


def _shown(display: Any, effect: NDArray) -> list[float]:
    return [float(v) for v in display.to_bounded_display(effect)]


__all__ = ["SLICES", "interaction_views", "reached_payload"]
