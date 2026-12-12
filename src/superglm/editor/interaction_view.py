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
``predict`` adds, never from a ratio of predictions, which another interaction on ``z`` moves;
``h`` is the main term as edited, which ``to_model`` carries.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm.distributional.prediction_design import _score_interaction
from superglm.editor.display import display_for, term_y_label
from superglm.editor.lss import is_lss, lss_term_fields
from superglm.editor.lss.rules import _held_payload, drawn_text
from superglm.editor.lss.view import column_of, interaction_users, lss_key, split_key
from superglm.editor.splice.view import is_splice
from superglm.editor.terms import grid_edges, native_log_effect_values, term_offset_values
from superglm.features.constraint import reaches_interactions, rules_of
from superglm.features.factor_smooth import group_term_level_values
from superglm.features.ordered_categorical import resolve_interaction_parent_of
from superglm.plotting.comparison import _feature_beta

# The second input's weighted percentiles a number is sliced at.
SLICES = (0.1, 0.3, 0.5, 0.7, 0.9)
# The points along an input that no term draws.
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


class Axis(NamedTuple):
    """An input as a view reads it: where each place is drawn, what its column holds there (a
    group's level as one of its members, as ``predict`` scores it), its levels' labels, None for a
    number, and the rows' weight at each place."""

    x: NDArray
    values: NDArray
    levels: list[str] | None
    weights: NDArray | None


class Bands(NamedTuple):
    """The second input's bands: their labels (a number's slices are numbers), the values its
    column holds there, and which is the reference."""

    labels: list[str] | list[float]
    values: NDArray
    reference: int


def interaction_views(session: Any) -> dict[str, dict[str, Any]]:
    """Each interaction's view, keyed as the model keys it; a splice shows none, and nor does an
    interaction on a number when the session holds no rows to read it from."""
    if is_splice(session.model):
        return {}
    views = {str(key): _view(session, key) for key in session.model._interaction_specs}
    return {key: view for key, view in views.items() if view is not None}


def reached_payload(session: Any, name: str) -> list[dict[str, Any]] | None:
    """The slices term ``name``'s reaching rules hold, one list of curves per partner.

    A slice is the term's curve plus every interaction the rules reach: those on one partner at
    the same band, the others at their reference band, on the term's display. It is read as the
    rule reads it, the native curve, and for levels against the base level, so it stays inside the
    term's cap. None when the term's rules reach no interaction.
    """
    model = session.model
    keys = interaction_users(model, name) if reaches_interactions(model._specs[name]) else []
    if not keys:
        return None
    term, column = session.terms[name], column_of(model, name)
    own = term.metadata.get("native_levels", term.levels)
    along = (
        Axis(term.x, term.x, None, None)
        if own is None
        else Axis(term.x, np.array(own, object), term.levels, None)
    )
    partners: dict[str, tuple[Bands, NDArray]] = {}
    for key in keys:
        partner = next(str(p) for p in model._interaction_specs[key].parent_names if p != column)
        bands = partners[partner][0] if partner in partners else _bands(session, key, partner)
        if bands is None:
            return None
        table = _table(model, key, column, along.values, partner, bands)
        partners[partner] = (bands, table + partners[partner][1] if partner in partners else table)
    held = native_log_effect_values(term)
    held = held + sum(table[bands.reference] for bands, table in partners.values())
    base = str(getattr(model._specs[name], "_base_level", None))
    at = along.levels.index(base) if along.levels and base in along.levels else None
    display = display_for(model, name)

    def read(curve: NDArray) -> list[float]:
        return _shown(display, curve if at is None else curve - curve[at])

    return [
        {
            "partner": partner,
            "bands": bands.labels,
            "series": [read(held - table[bands.reference] + row) for row in table],
        }
        for partner, (bands, table) in partners.items()
    ]


def _view(session: Any, key: str) -> dict[str, Any] | None:
    model = session.model
    spec = model._interaction_specs[key]
    along, across = map(str, spec.parent_names)
    axis, bands = _axis(session, key, along), _bands(session, key, across)
    if axis is None or bands is None:
        return None
    table = _table(model, key, along, axis.values, across, bands)
    main = _main(session, key, across, bands)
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
        "x": [float(v) for v in axis.x],
        "levels": axis.levels,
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


def _axis(session: Any, key: str, column: str) -> Axis | None:
    """``column`` across interaction ``key``: its levels as the fit holds them (a grouped
    factor's groups, each scored as its first member), or its term's grid, or its rows read
    once (``_column``)."""
    model = session.model
    name = _term_key(model, key, column)
    spec, term, ispec = (
        model._specs.get(name),
        session.terms.get(name),
        model._interaction_specs[key],
    )
    levels = getattr(spec, "_levels", None) or getattr(spec, "_smooth_levels", None)
    if spec is None and column == getattr(ispec, "group", None):  # a factor smooth's group
        levels = ispec._levels
    if levels is not None:
        members = getattr(getattr(spec, "_grouping", None), "group_to_originals", {})
        values = [members[str(level)][0] if str(level) in members else level for level in levels]
        x = np.arange(len(levels), dtype=float)
        return Axis(x, np.array(values, dtype=object), [str(level) for level in levels], None)
    if term is not None and term.x is not None:
        return Axis(term.x, term.x, None, term.weights)
    read = _column(session, column)
    return None if read is None else Axis(read[0], read[0], None, read[1])


def _column(session: Any, column: str) -> tuple[NDArray, NDArray] | None:
    """An input no term grids, read from the session's rows once (the session keeps it): an even
    grid over its range and the rows' weight at each point, as a term's grid and weights are.
    None without rows."""
    grids = session._interaction_grids
    if column not in grids:
        train = session._evaluation_data.get("train")
        X, weights = (
            (train.X, train.sample_weight)
            if train is not None
            else (
                getattr(session.model, "_fit_X_ref", None),
                getattr(session.model, "_fit_weights", None),
            )
        )
        grids[column] = None
        if X is not None:
            values = np.asarray(as_eager_frame(X).column_array(column), dtype=np.float64)
            grid = np.linspace(values.min(), values.max(), _GRID)
            grids[column] = (grid, np.histogram(values, grid_edges(grid), weights=weights)[0])
    return grids[column]


def _bands(session: Any, key: str, column: str) -> Bands | None:
    """``column``'s bands across an interaction: its levels in their listed order, else the
    weighted percentiles of its rows (``SLICES``), read from its weights on its grid."""
    axis = _axis(session, key, column)
    if axis is None:
        return None
    if axis.levels is not None:
        spec = session.model._specs.get(_term_key(session.model, key, column))
        base = getattr(spec, "_base_level", None)
        first = base is None or len(axis.levels) == 2 or spec._term_kind == "ordered"
        return Bands(axis.levels, axis.values, 0 if first else axis.levels.index(str(base)))
    share = np.cumsum(axis.weights) / np.sum(axis.weights)
    at = np.unique(axis.x[np.minimum(np.searchsorted(share, SLICES), axis.x.size - 1)])
    return Bands([float(value) for value in at], at, 0)


def _table(model: Any, key: str, along: str, x: NDArray, across: str, bands: Bands) -> NDArray:
    """``f`` on the link scale at every ``x`` of ``along`` and band of ``across``: a row per band.

    Each column enters as the fit read it (``resolve_interaction_parent_of``) and is scored as
    ``predict`` scores it, an ``sz`` term's thin levels included.
    """
    spec = model._interaction_specs[key]
    n, m = len(x), len(bands.values)
    columns = {along: np.tile(x, m), across: np.repeat(bands.values, n)}
    left, right = (
        resolve_interaction_parent_of(spec, model._specs.get(_term_key(model, key, p)), columns[p])[
            1
        ]
        for p in map(str, spec.parent_names)
    )
    beta, folded = _coefficients(model, key), _folded(model, key, spec)
    return _score_interaction(spec, left, right, beta, level_constants=folded).reshape(m, n)


def _folded(model: Any, key: str, spec: Any) -> NDArray | None:
    """The group term an ``sz`` term folds, at each of its levels (``group_term_level_values``)."""
    name = _term_key(model, key, str(getattr(spec, "group", "")))
    group = model._specs.get(name) if getattr(spec, "_folds_group_term", False) else None
    if group is None:
        return None
    beta = _coefficients(model, name)
    return group_term_level_values(
        lambda labels: group.score(np.asarray(labels, object), beta), spec._levels
    )


def _main(session: Any, key: str, column: str, bands: Bands) -> NDArray:
    """The main term of ``column`` at each band on the link scale, as edited; zero where it has none."""
    model = session.model
    name = _term_key(model, key, column)
    term, spec = session.terms.get(name), model._specs.get(name)
    if term is not None:
        return term_offset_values(term, bands.values)
    if spec is None:
        return np.zeros(len(bands.values))
    return np.asarray(spec.score(bands.values, _coefficients(model, name)), dtype=np.float64)


def _coefficients(model: Any, key: str) -> NDArray:
    return model.term_coefficients(key) if is_lss(model) else _feature_beta(model, key)


def _term_key(model: Any, key: str, column: str) -> str:
    """The editor's key of the term on ``column`` in the predictor interaction ``key`` is in."""
    return lss_key(split_key(key)[0], column) if is_lss(model) else column


def _shown(display: Any, effect: NDArray) -> list[float]:
    return [float(v) for v in display.to_bounded_display(effect)]


__all__ = ["SLICES", "interaction_views", "reached_payload"]
