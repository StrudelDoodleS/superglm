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
from superglm.distributional.checks._aggregate import _weighted_quantiles
from superglm.distributional.prediction_design import _score_feature, _score_interaction
from superglm.editor.apply import _apply_term_edit
from superglm.editor.controls import _term_coefficients, point_sizes
from superglm.editor.display import display_for, is_edited, term_y_label
from superglm.editor.lss import is_lss, lss_term_fields
from superglm.editor.lss.apply import _native_levels, _term_block
from superglm.editor.lss.rules import _held_payload, drawn_text
from superglm.editor.lss.view import column_of, interaction_users, lss_key, split_key
from superglm.editor.splice.view import is_splice
from superglm.editor.terms import grid_edges, native_log_effect_values
from superglm.features.constraint import reaches_interactions, rules_of
from superglm.features.factor_smooth import (
    FactorSmooth,
    group_term_level_values,
    population_curve_terms,
)
from superglm.features.interaction import SplineCategorical, SplineNumeric
from superglm.features.missing import numbers_of
from superglm.features.ordered_categorical import resolve_interaction_parent_of
from superglm.features.points import points_of
from superglm.model.fit_state import FittedStateRevision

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
    "SplineNumeric": "slope along a curve",
}


class Axis(NamedTuple):
    """An input's places: where each is drawn, what its column holds there as ``predict`` scores
    it, its levels' labels (None for a number) and the weight at each (one for each level)."""

    x: NDArray
    values: NDArray
    levels: list[str] | None
    weights: NDArray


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
    spec, along = model._specs[name], term.x
    if term.levels is not None:
        # Level effects follow the user's display order. Keep the original value of each label.
        native = _native_levels(spec)
        along = np.array([native.get(label, label) for label in term.levels], object)
    mean = getattr(spec, "_training_basis_mean", None)
    partners: dict[str, tuple[Bands, NDArray]] = {}
    for key in keys:
        partner = next(str(p) for p in model._interaction_specs[key].parent_names if p != column)
        bands = partners[partner][0] if partner in partners else _bands(session, key, partner)
        if bands is None:
            return None
        table = _table(model, key, column, along, bands, mean)
        partners[partner] = (bands, table + partners[partner][1] if partner in partners else table)
    held = native_log_effect_values(term)
    held = held + sum(table[bands.reference] for bands, table in partners.values())
    at = _base_index(spec, along) if term.levels else None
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
    main = _main(session, key, across, bands)
    constants = main if getattr(spec, "_folds_group_term", False) else None
    table = _table(model, key, along, axis.values, bands, level_constants=constants)
    if axis.levels is None:
        table -= sz_parts(model, _term_key(model, key, along), axis.values).get(key, 0.0)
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
    spec, term = model._specs.get(name), session.terms.get(name)
    levels = getattr(spec, "_levels", None) or getattr(spec, "_smooth_levels", None)
    ispec = model._interaction_specs[key]
    if isinstance(ispec, FactorSmooth) and column == ispec.group:
        # FactorSmooth reads the raw labels even when the main effect groups them.
        levels, spec = ispec._levels, None
    if levels is not None:
        members = getattr(getattr(spec, "_grouping", None), "group_to_originals", {})
        values = [members[str(level)][0] if str(level) in members else level for level in levels]
        x = np.arange(len(levels), dtype=float)
        return Axis(
            x,
            np.array(values, dtype=object),
            [str(level) for level in levels],
            np.ones(len(levels)),
        )
    if term is not None and term.x is not None:
        return Axis(term.x, term.x, None, term.weights)
    if (spline := getattr(ispec, "_spline", None)) is not None:
        # A standalone factor smooth keeps its fitted range even after releasing the rows.
        grid = np.linspace(spline._lo, spline._hi, _GRID)
        return Axis(grid, grid, None, np.ones(_GRID))
    read = _column(session, key, column)
    return None if read is None else Axis(read[0], read[0], None, read[1])


def _column(session: Any, key: str, column: str) -> tuple[NDArray, NDArray, NDArray] | None:
    """Cache and return an even grid, histogram weights, and ``SLICES`` quantiles for ``column``.

    Used for interaction inputs with no main-effect grid; converts date columns using the
    main-effect spec on ``column`` or else interaction ``key``. Returns ``None`` without rows.
    """
    grids = session._interaction_grids
    if column not in grids:
        train = session._evaluation_data.get("train")
        if train is not None:
            X = train.X
            if not is_lss(session.model) and train.offset is not None:
                from superglm.offset_input import offset_frame

                X = offset_frame(session.model, X, train.offset)
            weights = train.sample_weight
        else:
            X = getattr(session.model, "_fit_X_ref", None)
            weights = getattr(session.model, "_fit_weights", None)
        grids[column] = None
        if X is not None:
            frame = as_eager_frame(X)
            if column in frame.columns:
                model = session.model
                spec = model._specs.get(_term_key(model, key, column))
                spec = model._interaction_specs[key] if spec is None else spec
                values = numbers_of(spec, frame.column_array(column))
                grid = np.linspace(values.min(), values.max(), _GRID)
                share = np.histogram(values, grid_edges(grid), weights=weights)[0]
                mass = np.ones(len(values)) if weights is None else weights
                held = np.unique(_weighted_quantiles(values, mass, np.array(SLICES)))
                grids[column] = (grid, share, held)
    return grids[column]


def _base_index(spec: Any, values: NDArray) -> int | None:
    """Where the fitted base occurs among the raw values, in the order drawn."""
    base = getattr(spec, "_base_level", None)
    group = getattr(getattr(spec, "_grouping", None), "original_to_group", {})
    return next((i for i, v in enumerate(values) if group.get(v, v) == base), None)


def _bands(session: Any, key: str, column: str) -> Bands | None:
    """``column``'s bands across an interaction: its levels in their listed order, else the
    weighted percentiles of its rows (``SLICES``), read from its weights on its grid."""
    axis = _axis(session, key, column)
    if axis is None:
        return None
    if axis.levels is not None:
        spec = session.model._specs.get(_term_key(session.model, key, column))
        first = len(axis.levels) == 2 or getattr(spec, "_term_kind", None) == "ordered"
        return Bands(axis.levels, axis.values, 0 if first else _base_index(spec, axis.values) or 0)
    slope = isinstance(session.model._interaction_specs[key], SplineNumeric)
    if slope and (read := _column(session, key, column)) is not None:
        at = read[2]  # Slice at observed numeric values (e.g. actual years), not grid nodes.
    else:
        share = np.cumsum(axis.weights) / np.sum(axis.weights)
        at = np.unique(axis.x[np.minimum(np.searchsorted(share, SLICES), axis.x.size - 1)])
    return Bands([float(value) for value in at], at, 0)


def _table(
    model: Any,
    key: str,
    along: str,
    x: NDArray,
    bands: Bands,
    mean: NDArray | None = None,
    *,
    level_constants: NDArray | None = None,
) -> NDArray:
    """``f`` on the link scale at every ``x`` of ``along``, one row per partner band.

    Each column enters as the fit read it (``resolve_interaction_parent_of``) and is scored as
    ``predict`` scores it, an ``sz`` term's thin levels included.
    """
    spec = model._interaction_specs[key]
    n, m = len(x), len(bands.values)
    # A tensor can use the same column twice. Its two margins still vary independently.
    columns = (np.tile(x, m), np.repeat(bands.values, n))
    if along != str(spec.parent_names[0]):
        columns = columns[::-1]
    left, right = (
        resolve_interaction_parent_of(spec, model._specs.get(_term_key(model, key, p)), values)[1]
        for p, values in zip(map(str, spec.parent_names), columns, strict=True)
    )
    beta = _term_coefficients(model, key)
    table = _score_interaction(spec, left, right, beta, level_constants=level_constants).reshape(
        m, n
    )
    if mean is not None:
        values = right if along == spec.parent_names[0] else left
        table -= _slice_means(spec, beta, along, values[::n], mean)[:, None]
    return table


def sz_parts(model: Any, name: str, x: NDArray) -> dict[str, NDArray]:
    """Return the ``sz`` population-offset contribution at ``x`` for main curve ``name``, keyed by term.

    Includes the intercept's constant share (unlike ``population_curve_shift``),
    covering every active ``sz`` interaction whose levels were left out of the population.
    """
    users = {key: model._interaction_specs[key] for key in interaction_users(model, name)}
    parts = {}
    for key, spec in population_curve_terms(column_of(model, name), users):
        blocks = spec._level_blocks(_term_coefficients(model, key))
        parts[key] = spec.marginal_basis(x) @ spec._population_offset(blocks)
    return parts


def _slice_means(spec: Any, beta: NDArray, along: str, values: NDArray, mean: NDArray) -> NDArray:
    """A spline cap measures each slice against its own training average. The main curve is
    already centred. The interaction can have a nonzero average on the cap's rows, especially
    on a stretch. Use the same raw basis means as the fit, including a held level's own mean.
    """
    if isinstance(spec, SplineCategorical):
        if spec._stretch[0] is not None:
            mean = spec._spline_spec._training_basis_mean
        held = getattr(spec, "_held_means", {})
        averages = [
            held.get(level, mean)[: raw.size] @ raw
            for level, raw in spec._level_raw_coefficients(beta)
        ]
        return np.array([*averages, 0.0])[spec.level_index(values)]  # base is -1

    # A tensor slice averages one margin and evaluates the other at the band's value.
    own, other = spec._marginal1, spec._marginal2
    coefficients = beta if spec._R_inv is None else spec._R_inv @ beta
    surface = coefficients.reshape(spec._p1, spec._p2)
    if along == spec.feat2_name:
        own, other, surface = other, own, surface.T
    if own.inside is not None:
        mean = own.raw_basis_eval.__self__._training_basis_mean
    average = mean[: own.projection.shape[0]] @ own.projection @ surface
    return spec._centered_marginal_dense(values, other) @ average


def _main(session: Any, key: str, column: str, bands: Bands) -> NDArray:
    """The main term of ``column`` at each band on the link scale, as edited; zero where it has none."""
    model = session.model
    name = _term_key(model, key, column)
    term, spec = session.terms.get(name), model._specs.get(name)
    if spec is None:
        return np.zeros(len(bands.values))
    # A hand edit is a target on the grid. Read the coefficients that to_model writes,
    # without rescoring the training rows. The intercept cancels in the contrast.
    if term is None or not is_edited(
        display_for(model, name), term.original_log_effect, term.edited_log_effect
    ):
        beta = _term_coefficients(model, name)
    elif is_lss(model):
        _, _, beta, _ = _term_block(model, term, keep_pinned=False)
        if points_of(spec):
            beta = np.append(beta, point_sizes(model, term))
    else:
        revision = FittedStateRevision.start(model).model
        _apply_term_edit(revision, term)
        beta = _term_coefficients(revision, name)
    if isinstance(model._interaction_specs[key], FactorSmooth):
        return group_term_level_values(
            lambda labels: _score_feature(spec, labels, beta), bands.values
        )
    return _score_feature(spec, bands.values, beta)


def _term_key(model: Any, key: str, column: str) -> str:
    """The editor's key of the term on ``column`` in the predictor interaction ``key`` is in."""
    return lss_key(split_key(key)[0], column) if is_lss(model) else column


def _shown(display: Any, effect: NDArray) -> list[float]:
    return [float(v) for v in display.to_bounded_display(effect)]


__all__ = ["SLICES", "interaction_views", "reached_payload"]
