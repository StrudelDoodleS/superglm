"""Turn edited SuperLSS curves into a revised model.

An edited curve lives on the term's grid, on the link scale of its parameter.
A categorical term takes each non-base level's coefficient straight from the
edited curve. A random effect's levels, and the special levels of an ordered
term, each have their own coefficient: each takes its level's shift directly
without moving the intercept (edits to the ordered levels beside specials are
carried beside the fitted coefficients). Every other term is projected onto its
basis by weighted least
squares, as ``editor.apply`` projects a SuperGLM spline; where the basis cannot
hold the drawn curve, the fitted coefficients stay unchanged and the term carries
the change beside them (``features/hand_drawn.py``). The term's design
comes from the compiled spec at the reference row, so a select-centred basis is
projected through the columns the model predicts with. What a curve cannot
carry, its level, moves the intercept of its parameter.

A term with fit-time shape rules is projected under its rows ``A b >= c``
(``lss.rules``): onto the nearest curve, in the same weighted least squares,
that the term's basis draws with coefficients meeting them. With the intercept
free that is the convex QP ``min x' H x / 2 - g' x`` subject to ``[0 A] x >= c``,
``H = D' W D`` and ``g = D' W t`` for ``D`` the design beside a column of ones,
solved by the repository's active-set QP (``solvers/constrained_qp.py``). A
categorical term with a cap is projected the same way, through its level design.
An edit of some levels leaves the base where it is, and on a term that gives each
level its own coefficient the other levels it leaves as well (``_holds``). The
session keeps every edit of such a term on that curve
(``kept_inside_rules``), so the curve it shows is the curve the model takes, and
writing that curve into the model returns it unchanged.

Only terms whose curve differs from the fitted one are touched; every other
coefficient keeps its fitted value exactly.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from superglm._roundoff import gamma
from superglm.distributional.api import SuperLSS
from superglm.distributional.terms import (
    _block_beside,
    _free_level_slice,
    _level_domain,
    _population_columns,
    _resolve_term,
    _term_design,
    _term_kind,
    average_slopes,
)
from superglm.editor import apply as editor_apply
from superglm.editor._types import EditableTerm
from superglm.editor.controls import point_sizes
from superglm.editor.display import display_for, is_edited
from superglm.editor.errors import EditorValueError
from superglm.editor.lss.rules import TermRows, holds_rules, term_rows
from superglm.editor.lss.terms import levels_without_rows_here
from superglm.editor.lss.view import LSSModelView, lss_key, split_key
from superglm.editor.terms import native_log_effect_values
from superglm.features.categorical import Categorical
from superglm.features.given_curve import GivenCurve
from superglm.features.hand_drawn import drawn_part
from superglm.features.points import columns, points_of
from superglm.features.random_effect import RandomEffect
from superglm.model.separated_levels import separated_labels
from superglm.solvers.irls_direct._qp import (
    _QP_FEASIBILITY_TOL,
    _solve_constrained_qp_with_cold_retry,
)


def lss_model_with_edits(
    view: LSSModelView,
    terms: Mapping[str, EditableTerm],
    *,
    keep_pinned: bool = False,
    refresh_training_rows: bool = True,
) -> SuperLSS:
    """The fitted model with the edited curves of ``terms`` written into its coefficients.

    Returns ``view.lss`` itself when no curve differs from its fitted one. The
    rows come from ``view.X_train``. ``keep_pinned`` is for carrying edits onto
    another fit, where a level that fit never saw keeps its pin and the rest of
    the term is edited.
    """
    changed = [term for name, term in terms.items() if _is_edited(view, name, term)]
    if not changed:
        return view.lss
    curves = editor_apply.with_kept_edits(view, changed)
    marks = (vars(view._specs[term.name]).get("_separated_sets_at_fit") for term in changed)
    if any(marks) or any(separated_labels(view._specs[term.name]) for term in changed):
        view = _released(view, {term.name: term for term in changed})
    coefficients = np.array(view._fitted.coefficients, dtype=np.float64)
    drawn: dict[str, GivenCurve] = {}
    for term in changed:
        _write_term(view, term, coefficients, drawn, keep_pinned=keep_pinned)
    edited = [term.name for term in changed]
    points = [_block_beside(view._fitted, *split_key(name)) for name in edited]
    revised = view.lss._with_revised_coefficients(
        coefficients,
        edited_terms=[*edited, *filter(None, points)],
        X_train=view.X_train if refresh_training_rows else None,
        drawn=drawn,
        refresh_training_rows=refresh_training_rows,
    )
    revised._editor_curves = (revised._model, curves)
    return revised


def _released(view: LSSModelView, changed: Mapping[str, EditableTerm]) -> LSSModelView:
    """Return a view over a model copy whose separation records omit any hand-edited values."""
    fitted, predictors = view._fitted, []
    for predictor in fitted.compiled_predictors:
        specs = dict(predictor.compiled.specs)
        for name in specs:
            if (term := changed.get(lss_key(predictor.name, name))) is not None:
                specs[name] = copy.copy(specs[name])
                editor_apply._release_hand_set(specs[name], term, name, predictor.compiled.groups)
        predictors.append(replace(predictor, compiled=replace(predictor.compiled, specs=specs)))
    view, state = copy.copy(view), replace(fitted.fit_state, compiled_predictors=tuple(predictors))
    view.lss = copy.copy(view.lss)
    view.lss._model = replace(fitted, _fit_state=state)
    return view


def _is_edited(view: LSSModelView, name: str, term: EditableTerm) -> bool:
    return is_edited(display_for(view, name), term.original_log_effect, term.edited_log_effect)


def _write_term(
    view: LSSModelView,
    term: EditableTerm,
    coefficients: NDArray[np.float64],
    drawn: dict[str, GivenCurve],
    *,
    keep_pinned: bool,
) -> None:
    """Write the drawn curve into ``coefficients`` in place, or into ``drawn`` when the basis cannot hold it."""
    label, state, term_slice = _editable_slice(view, term)
    spec = view._specs[term.name]
    rows = term_rows(view, term.name)
    if isinstance(spec, RandomEffect):
        coefficients[term_slice] += editor_apply.level_moves(spec, term)
        return
    without_rows = set(map(str, getattr(spec, "_pinned_specials", ())))
    if (moved := sorted(without_rows & editor_apply.hand_set(term))) and not keep_pinned:
        raise EditorValueError(
            f"Special level(s) {moved} of {term.name!r} had no positive-weight training rows in "
            "this fit, so they have no fitted coefficient to edit. Undo the edit to them, or refit "
            "on data that includes them."
        )
    special = None if points_of(spec) else _free_level_slice(view._fitted, *split_key(term.name))
    if special is not None:
        _write_beside_specials(view, term, coefficients, drawn, special)
        return
    if isinstance(spec, Categorical):
        _require_unpinned(term, spec, keep_pinned=keep_pinned)
    if isinstance(spec, Categorical) and rows is None:
        block, shift = _level_block(term, spec)
        for average, slopes in average_slopes(view._fitted, *split_key(term.name)):
            # Subtract per-level numeric slopes at their training averages to match drawn levels.
            block = block - average * coefficients[slopes]
    else:
        design, centre = _grid_design(view, term, label, state, term_slice)
        target = native_log_effect_values(term) + centre
        # The fitted curve meets the term's rules: the QP starts from it.
        inside = term.original_log_effect + centre
        shift, block = _projection(
            design, target, editor_apply._term_weights(term), rows, term.name, inside=inside
        )
        if not (
            holds_rules(view, term.name) or editor_apply._as_drawn(design, shift, block, target)
        ):
            beta = view.term_coefficients(term.name)
            drawn[term.name] = editor_apply.drawn_beside_fit(spec, term, beta, _grid(view, term))
            return
    if block.size != term_slice.stop - term_slice.start:
        raise EditorValueError(
            f"The edit to {term.name!r} has {block.size} coefficients, but the term holds "
            f"{term_slice.stop - term_slice.start}. Reopen the editor on this model."
        )
    coefficients[term_slice] = block
    coefficients[state.intercept_index] += shift
    if points_of(spec):  # as large as they are drawn
        block = _block_beside(view._fitted, *split_key(term.name))
        coefficients[view._fitted.layout.term_slices[block]] = point_sizes(view, term)


def _write_beside_specials(
    view: LSSModelView,
    term: EditableTerm,
    coefficients: NDArray[np.float64],
    drawn: dict[str, GivenCurve],
    special: slice,
) -> None:
    """Apply edits to an ordered term that has active special levels.

    Adds each special level's shift to ``coefficients[special]`` in place without
    moving the intercept, and records any change to the ordered levels in ``drawn``.
    """
    label, state, _ = _editable_slice(view, term)
    change = term.edited_log_effect - term.original_log_effect
    own, _ = _grid_design(view, term, label, state, special)  # One indicator per special level.
    coefficients[special] += own.T @ change / own.sum(axis=0)
    if np.any(change[~own.any(axis=1)]):
        spec, beta = view._specs[term.name], view.term_coefficients(term.name)
        drawn[term.name] = editor_apply.drawn_beside_fit(spec, term, beta, _grid(view, term))


def _editable_slice(view: LSSModelView, term: EditableTerm) -> tuple[str, Any, slice]:
    """The term's column, predictor state and coefficient slice, refusing a term none is written to."""
    parameter, label = split_key(term.name)
    fitted = view._fitted
    _, state, term_slice = _resolve_term(fitted, parameter, label)
    beside = _free_level_slice(fitted, parameter, label)
    if (
        beside is not None
        and not points_of(view._specs[term.name])
        and holds_rules(view, term.name)
    ):
        raise EditorValueError(
            f"Cannot edit {term.name!r} by hand: it combines special levels with a "
            "fit-time shape rule, which the editor cannot enforce together yet. "
            "Remove either the special levels or the fit-time shape rule and refit to edit it."
        )
    if state.intercept_index is None:
        raise EditorValueError(
            f"The {parameter!r} parameter is fitted without an intercept, so an edit to "
            f"{term.name!r} has nowhere to put its level. Refit with an intercept to edit it."
        )
    return label, state, term_slice


def _require_unpinned(term: EditableTerm, spec: Categorical, *, keep_pinned: bool) -> None:
    """Refuse an edit of a categorical term with pinned levels.

    Allowed when ``keep_pinned`` holds the pin or the pinned levels come from
    other pieces of a splice and are hidden from the term.
    """
    pinned = sorted(getattr(spec, "_pinned_levels", ()), key=str)
    if pinned and not keep_pinned and not levels_without_rows_here(spec):
        raise EditorValueError(
            f"Editable term {term.name!r} cannot be edited: level(s) {pinned} had no effective "
            "training rows in this fit and are pinned to the base level, so they have no fitted "
            "coefficient to edit. Refit on data carrying those level(s) with weight, or remove "
            "them from the term's level universe (levels=)."
        )


def _level_block(term: EditableTerm, spec: Categorical) -> tuple[NDArray[np.float64], float]:
    """Each non-base level's coefficient, and the base level's edit for the intercept.

    The reference level owns no design column, so its fitted effect is exactly
    zero and its edit is the whole shift of the intercept.
    """
    target = editor_apply._level_target_map(term, spec)
    base = target[str(spec._base_level)]
    block = np.array([target[str(level)] - base for level in spec._non_base], dtype=np.float64)
    return block, base


def _grid(view: LSSModelView, term: EditableTerm) -> Any:
    """Return the term's charted covariate values, mapping categorical labels to native levels."""
    if term.levels is not None:
        native = _native_levels(view._specs[term.name])
        return [native[str(level)] for level in term.levels]
    if term.x is None:
        raise EditorValueError(f"{term.name!r} has no grid to project an edit from.")
    return np.asarray(term.x)


def _grid_design(
    view: LSSModelView, term: EditableTerm, label: str, state: Any, term_slice: slice
) -> tuple[NDArray[np.float64], float | NDArray[np.float64]]:
    """The term's design on the editor's grid, and the shown curve's distance from its own.

    A term with levels is read at its levels, each from the value the term was
    fitted on, in the order the editor shows them; any other term at ``term.x``.
    A reordered level term carries display positions in ``term.x``, which are
    not values the term reads. The shown curve is measured from
    the reference level, so the term's own effect is the shown curve plus the
    returned constant, less its jumps and kinks (whose sizes the edit keeps),
    any earlier hand edit carried beside the coefficients, and any ``sz``
    population-curve shift (``_population_columns``).
    """
    grid = _grid(view, term)
    rows = view.reference_row()
    at = rows[label].to_numpy()
    rows = rows.iloc[np.zeros(len(grid), dtype=np.intp)].reset_index(drop=True)
    rows[label] = grid
    design = _term_design(view._fitted, rows, state, term_slice)
    spec = view._specs[term.name]
    centre: Any = view.reference_log_effect(term.name) - drawn_part(spec, grid)
    if points_of(spec):
        beside = columns(spec, grid) - spec._point_means
        centre = centre - beside @ point_sizes(view, term)
    if term.levels is None:
        population = _population_columns(view._fitted, state.name, label, grid)
        if population is not None:
            added, parts = population
            if _term_kind(spec) == "numeric":  # Measure against the column's training centre.
                at_centre = _population_columns(view._fitted, state.name, label, at)
                added = added - cast(tuple, at_centre)[0]
            centre = centre - added @ (parts.T @ view._fitted.coefficients)
    for average, slopes in average_slopes(view._fitted, state.name, label):  # Match drawn levels.
        centre = centre - design @ (average * view._fitted.coefficients[slopes])
    return design, centre


_OUTSIDE_RULES = (
    "The edit to {term!r} could not be kept inside its rules ({rules}): the nearest curve they "
    "allow could not be confirmed, so the edit was not made. Undo it, or make a smaller edit."
)

_ABSORBED = (
    "The edit to {term!r} changed nothing: its rules ({rules}) already hold the values it "
    "moves as far as they can go{held}. Edit values the rules leave room for, or remove the "
    "term's shape constraint and refit to go past them."
)


_NO_ROWS = (
    "The edit to {term!r} changed nothing: no training rows sit at the values it moves, so the "
    "curve there is set by the values around them. Edit values that have training rows, or a "
    "range that takes some in."
)


def absorbed_message(model: Any, term: EditableTerm, asked: NDArray[np.float64]) -> str:
    """Why an edit of ``term`` to ``asked`` that the projection took back entirely changed nothing.

    The projection weighs each grid value by its training rows, so an edit of
    values with none is taken back whatever the rules say; the rules are blamed
    only for an edit that moves a value with rows.
    """
    if moves_only_empty_values(term, asked):
        return _NO_ROWS.format(term=term.name)
    rows = term_rows(model, term.name)
    held = ", with the levels the edit leaves held where they are" if term.levels else ""
    return _ABSORBED.format(term=term.name, rules="" if rows is None else rows.text, held=held)


def moves_only_empty_values(term: EditableTerm, asked: NDArray[np.float64]) -> bool:
    """Whether every value ``asked`` changes on ``term`` has no training rows.

    A ruled edit is kept by a projection weighed by training rows, so it keeps
    nothing of such an edit, whatever the rules say.
    """
    if term.weights is None:
        return False
    moved = np.asarray(asked) != term.edited_log_effect
    return bool(moved.any()) and not np.any(np.asarray(term.weights)[moved] > 0.0)


# A kept curve that moves no value by more than this fraction of the change asked for, or of
# the curve's own size, leaves the curve where it was: a billionth of a log-relativity is
# nothing a chart or a price shows.
_NO_MOVE = 1e-9


def kept_inside_rules(
    model: Any, term: EditableTerm, curve: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Return ``curve`` projected onto the nearest curve the term can hold on its grid.

    Returns ``None`` when ``model`` is not a SuperLSS view or the term is neither linear nor
    under a fit-time rule. A linear term has one slope, so its nearest line is the curve kept.
    The returned curve is the one written into the model's coefficients, so it is drawn and
    recorded in place of ``curve``.

    On a term with levels, the base stays where it is unless the edit moves it.
    On a term that gives each level its own coefficient, an unordered
    categorical, so do the other levels the edit leaves: a level pushed past its
    cap stops at it. An edit of the base moves the rest only where their rules,
    read from the base, make them give way, and then as little as the nearest
    curve needs. On an ordered term the curve through the levels is smooth, so
    the levels the edit leaves follow the nearest curve, as on an unruled term.
    The current curve meets the rules and every hold, and the QP starts from it.
    """
    if not holds_rules(model, term.name):
        return None
    rows = term_rows(model, term.name)
    label, state, term_slice = _editable_slice(model, term)
    design, centre = _grid_design(model, term, label, state, term_slice)
    # A SuperLSS term opens on its native scale (``NATIVE_ONLY``), so the curve is the effect.
    curve = np.asarray(curve, dtype=np.float64)
    held = base = None
    if term.levels is not None:
        held = curve == term.edited_log_effect
        base = _base_mask(model._specs[term.name], term.levels)
    weights = editor_apply._term_weights(term)
    shift, block = _projection(
        design,
        curve + centre,
        weights,
        rows,
        term.name,
        held=held,
        base=base,
        inside=term.edited_log_effect + centre,
    )
    return design @ block + (shift - centre)


def prepare_ruled_edit(model: Any, key: str) -> None:
    """Precompute the reference row and term design read when editing a ruled or linear term.

    Does nothing outside a SuperLSS view or on a term that neither carries fit-time rules
    nor is linear. Opening a session skips this work so only inspected terms pay for it.
    """
    if holds_rules(model, key):
        model.reference_row()
        model.reference_design(key)


def leaves_curve(
    kept: NDArray[np.float64], current: NDArray[np.float64], asked: NDArray[np.float64]
) -> bool:
    """Whether the rules absorbed the edit ``asked`` entirely, leaving ``current`` as ``kept``."""
    scale = max(float(np.max(np.abs(asked - current))), float(np.max(np.abs(current))))
    return bool(np.max(np.abs(kept - current)) <= _NO_MOVE * scale)


def _native_levels(spec: Any) -> dict[str, Any]:
    """Each level label the editor shows, mapped to the value the term reads it from."""
    grouping = getattr(spec, "_grouping", None)
    levels = _level_domain(spec) if grouping is None else grouping.all_original_levels
    return {str(level): level for level in levels or ()}


def _base_mask(spec: Any, shown: list[str]) -> NDArray[np.bool_] | None:
    """Which of the ``shown`` levels read the term's base level, or None for a term without one.

    A grouped term's base is a group, so each of its members reads it.
    """
    base = getattr(spec, "_base_level", None)
    if base is None:
        return None
    grouping = getattr(spec, "_grouping", None)
    if grouping is None:
        fitted = {level: level for level in shown}
    else:
        fitted = {
            str(level): str(grouping.original_to_group[level])
            for level in grouping.all_original_levels
        }
    mask = np.array([fitted.get(str(level)) == str(base) for level in shown], dtype=bool)
    return mask if mask.any() else None


def _projection(
    design: NDArray[np.float64],
    target: NDArray[np.float64],
    weights: NDArray[np.float64],
    rows: TermRows | None = None,
    name: str = "",
    *,
    held: NDArray[np.bool_] | None = None,
    base: NDArray[np.bool_] | None = None,
    inside: NDArray[np.float64] | None = None,
) -> tuple[float, NDArray[np.float64]]:
    """The weighted least-squares fit of ``target`` by an intercept and ``design``, under ``rows``.

    The rank is decided on columns scaled to unit weighted norm and centred, under
    weights that sum to one, so neither a covariate's units and origin nor the
    weights' scale decide which directions are kept; the intercept takes the
    centring back. Rows on the coefficients are rescaled with their columns.

    ``held`` marks the levels of a level design the edit leaves, and ``base`` the
    levels that read its base level; ``_holds`` says which of them the fit keeps
    at ``target``, written on the coefficients themselves. ``inside`` is a curve
    on the same grid that meets the rows, which the QP starts from.
    """
    weights = weights / weights.sum()
    ruled = rows is not None and rows.A.shape[0] > 0
    # A rule the basis holds, a flat stretch, has no rows, and the base is held all the same.
    hold = None if rows is None else _holds(design, target, held, base)
    if rows is not None and hold is not None:
        with_intercept = np.column_stack([np.ones(design.shape[0]), design])
        A = np.column_stack([np.zeros(rows.A.shape[0]), rows.A])
        x = _ruled_fit(with_intercept, A, target, weights, rows, name, *hold, inside=inside)
        return float(x[0]), np.asarray(x[1:], dtype=np.float64)
    norm = np.sqrt(weights @ np.square(design))
    norm[norm == 0.0] = 1.0
    scaled = design / norm
    centre = weights @ scaled
    if rows is None or not ruled:
        shift, coefficients = editor_apply._solve_with_intercept(scaled - centre, target, weights)
    else:
        with_intercept = np.column_stack([np.ones(design.shape[0]), scaled - centre])
        A = np.column_stack([np.zeros(rows.A.shape[0]), rows.A / norm])
        width = with_intercept.shape[1]
        x = _ruled_fit(
            with_intercept,
            A,
            target,
            weights,
            rows,
            name,
            np.zeros(width),
            np.eye(width),
            inside=inside,
        )
        shift, coefficients = float(x[0]), np.asarray(x[1:], dtype=np.float64)
    return shift - float(centre @ coefficients), coefficients / norm


# In ``[intercept, coefficients]`` the base reads the intercept and its own
# columns. None, nothing held, when the edit moves the base or the term has
# none: every level then follows the nearest curve, and on a design with one
# coefficient per level a level the edit leaves moves only where a row on its
# coefficient, read from the moved base, makes it.
#
# With the base held, a design that gives each other level its own coefficient,
# an indicator per level with the base reading none, holds every level the edit
# leaves: a held level's coefficient is fixed and the free directions are unit
# vectors, so a row on held coefficients alone is exactly zero along them, and
# an edited level stops where its rows bind. Any other design, an ordered term's
# smooth curve through its levels, cannot move one level alone, so only the
# base is held, by its own row: the intercept moves against the columns.
def _holds(
    design: NDArray[np.float64],
    target: NDArray[np.float64],
    held: NDArray[np.bool_] | None,
    base: NDArray[np.bool_] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """The fits of a level design that keep the levels an edit leaves where they are: ``start + free z``.

    The comment above gives which designs hold which levels, and why.
    """
    if held is None or base is None or not np.all(held[base]):
        return None
    width = design.shape[1] + 1
    start = np.zeros(width)
    start[0] = target[base][0]
    indicator = design == 1.0
    one_each = np.all(indicator | (design == 0.0)) and not np.any(indicator.sum(axis=1) > 1)
    level = np.where(indicator.any(axis=1), indicator.argmax(axis=1), -1)
    if not (one_each and np.array_equal(level < 0, base)):
        row = design[np.flatnonzero(base)[0]]
        return start, np.vstack([-row[None, :], np.eye(design.shape[1])])
    own = held & (level >= 0)
    start[1 + level[own]] = target[own] - start[0]
    pinned = np.zeros(width, dtype=bool)
    pinned[0] = True
    pinned[1 + level[own]] = True
    return start, np.eye(width)[:, ~pinned]


# ``design`` and ``A`` carry the intercept as their first column. When the
# unconstrained nearest fit meets the rows it is the answer, as the QP would
# return it, so a curve already inside the rules is kept as drawn, and writing
# it into the model again returns it unchanged. Otherwise the QP finds the
# nearest fit that meets them, over the rows the free directions move; a row
# they do not move keeps the slack it has at ``start``, checked with the rest.
#
# The QP starts from the fit of ``inside``, a curve that meets the rows, when
# its coefficients do: the active-set method needs a feasible start, and its
# own repair of the unconstrained fit need not reach one. The rows that fit
# breaks are its first working rows when they are linearly independent; on a
# capped level design they are the rows the answer binds. Dependent rows, an
# ordered term's caps and steps (a cap row less the next is a step row), are
# not seeded at all: the solver would keep the first independent ones, which
# need not bind, so the outcome would hang on the order the rules are written.
def _ruled_fit(
    design: NDArray[np.float64],
    A: NDArray[np.float64],
    target: NDArray[np.float64],
    weights: NDArray[np.float64],
    rows: TermRows,
    name: str,
    start: NDArray[np.float64],
    free: NDArray[np.float64],
    *,
    inside: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """The coefficients ``x`` nearest ``target`` with ``A x >= rows.c``, among ``start + free z``.

    The comment above gives the solve and its fallbacks.
    """
    reduced = design @ free
    rest = target - design @ start
    root = np.sqrt(weights)
    weighted = reduced * root[:, None]
    z = np.zeros(free.shape[1])
    if free.shape[1]:
        z = np.linalg.lstsq(weighted, rest * root, rcond=None)[0]
    x = start + free @ z
    magnitude = max(float(np.max(np.abs(target))), float(np.max(np.abs(x))))
    if _meets_rows(A, x, rows.c, magnitude):
        return x
    moving = A @ free
    moved = np.any(moving != 0.0, axis=1)
    if free.shape[1] and np.any(moved):
        H = reduced.T @ (weights[:, None] * reduced)
        g = reduced.T @ (weights * rest)
        bound = rows.c[moved] - A[moved] @ start
        z0 = None
        if inside is not None:
            z0 = np.linalg.lstsq(weighted, (inside - design @ start) * root, rcond=None)[0]
            if not _meets_rows(A, start + free @ z0, rows.c, magnitude):
                z0 = None
        broken = _independent(moving[moved], np.flatnonzero(moving[moved] @ z < bound))
        z = _nearest_inside(H, g, moving[moved], bound, rows, name, start=z0, active=broken)
        x = start + free @ z
    if not _meets_rows(A, x, rows.c, max(magnitude, float(np.max(np.abs(x))))):
        raise EditorValueError(_OUTSIDE_RULES.format(term=name, rules=rows.text))
    return x


def _meets_rows(
    A: NDArray[np.float64], x: NDArray[np.float64], c: NDArray[np.float64], magnitude: float
) -> bool:
    """Whether ``A x >= c`` holds to the QP's own feasibility tolerance, on the fit's scale.

    Each row is read against ``max(|c_i|, |A_i| 1 magnitude)``, its action on
    coefficients the size of the fit (``magnitude``, the largest of the target and
    the coefficients, in the fit's own columns), not against its own action: on a
    flat curve every coefficient is rounding of the solve, a row's own action is
    that same rounding, and reading one by the other turns noise of either sign
    into a violation. ``_QP_FEASIBILITY_TOL`` is the relative tolerance the QP
    accepts its own answers at, and ``gamma`` covers the rounding of each row's
    dot product (Higham 2002, section 3.1). ``irls_direct._qp._binding_rows``
    reads a term the constraint holds flat on the same kind of scale.
    """
    scale = np.maximum(np.abs(c), np.abs(A).sum(axis=1) * magnitude)
    bar = (_QP_FEASIBILITY_TOL + gamma(A.shape[1] + 2)) * scale
    return bool(np.all(A @ x - c >= -bar))


def _independent(A: NDArray[np.float64], seeds: NDArray[np.intp]) -> NDArray[np.intp]:
    """``seeds`` when those rows of ``A`` are linearly independent, else none of them.

    The rows are read at unit norm, so a row's scale does not decide its rank;
    the rank is NumPy's, at its SVD tolerance.
    """
    if seeds.size < 2:
        return seeds
    unit = A[seeds] / np.linalg.norm(A[seeds], axis=1)[:, None]
    return seeds if np.linalg.matrix_rank(unit) == seeds.size else seeds[:0]


def _nearest_inside(
    H: NDArray[np.float64],
    g: NDArray[np.float64],
    A: NDArray[np.float64],
    c: NDArray[np.float64],
    rows: TermRows,
    name: str,
    *,
    start: NDArray[np.float64] | None,
    active: NDArray[np.intp],
) -> NDArray[np.float64]:
    """The minimiser of ``z' H z / 2 - g' z`` subject to ``A z >= c``, by the repository's QP.

    ``start`` meets the rows, or is None; ``active`` are the first working rows.
    An active-set step adds or drops one row, so the solve gets the room to visit
    every row twice beyond the solver's default. A seeded solve that stops short
    of its KKT certificate is retried from ``start`` without them, as the fits
    retry; one that still stops short refuses the edit, rather than keep a curve
    whose nearness is unproven.
    """
    steps = max(200, 2 * (A.shape[0] + H.shape[0]))
    result = _solve_constrained_qp_with_cold_retry(
        H, g, A, c, active.tolist(), max_iter=steps, beta_start=start
    )
    if not result.converged:
        raise EditorValueError(_OUTSIDE_RULES.format(term=name, rules=rows.text))
    return np.asarray(result.beta, dtype=np.float64)


__all__ = [
    "absorbed_message",
    "kept_inside_rules",
    "leaves_curve",
    "moves_only_empty_values",
    "lss_model_with_edits",
    "prepare_ruled_edit",
]
