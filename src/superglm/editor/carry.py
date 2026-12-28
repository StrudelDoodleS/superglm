"""Carry hand-edited curves onto a refitted model.

A Refit re-specifies some terms and refits all of them. A term it left alone
keeps its rows and ``n_points``, so its display grid and level labels are the
same, and its hand-edited curve can go back onto the refitted model exactly
(:func:`carried_curve`).

Run CV refits the in-force structure on each fold and Final fit refits it on
train and validation rows together; both then put the hand edits back as
set. Each of those refits draws its own grid: a fold's numeric range is
its own training range and its level universe is its own.
:func:`model_with_edited_curves` carries every edited curve onto that grid
(evaluating numeric curves carried beside the fit at their original chart
points inside the refit's range) and patches the refit with the same code
an editor export uses (:func:`apply.apply_edits_to_model_copy_with_data`). A level that refit never
saw (one only other folds' rows hold) is pinned there, so it keeps its pin
and the rest of the edit lands.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from superglm.editor import apply
from superglm.editor._types import EditableTerm
from superglm.editor.controls import _term_coefficients
from superglm.editor.terms import native_log_effect_values, term_offset_values
from superglm.features.polynomial import Polynomial
from superglm.features.spline import _SplineBase


def carried_curve(edited: EditableTerm, refitted: EditableTerm) -> NDArray | None:
    """``edited``'s curve as ``refitted`` would display it, or None when their grids differ.

    The curve kept is the one the model scores, the native one. Shown natively
    it is ``edited``'s own values; shown mean-centred it moves by the refit's
    own centring constant, so that the scored curve does not. A SuperLSS linear
    term is shown against its column's training centre, leaving out the
    constant its metadata holds as ``anchor_log_effect``: the carry puts
    ``edited``'s back and takes the refit's out, so the scored curve lands as
    edited and the refit's change of slope does not move the term's level.
    """
    if edited.size != refitted.size or edited.levels != refitted.levels:
        return None
    if (edited.x is None) != (refitted.x is None):
        return None
    if edited.x is not None and refitted.x is not None and not np.array_equal(edited.x, refitted.x):
        return None
    anchors = _anchor_log_effect(edited) - _anchor_log_effect(refitted)
    return native_log_effect_values(edited) + anchors - _centring_offset(refitted)


def _anchor_log_effect(term: EditableTerm) -> float:
    """The scored contribution ``term``'s shown curve leaves out: zero unless it is anchored."""
    return float(term.metadata.get("anchor_log_effect", 0.0))


def _centring_offset(term: EditableTerm) -> NDArray | float:
    """``term``'s native curve less its displayed one: zero unless it is centred for display."""
    native = term.metadata.get("native_original_log_effect")
    if native is None:
        return 0.0
    native = np.asarray(native, dtype=np.float64).ravel()
    if native.shape != term.original_log_effect.shape:
        return 0.0
    return native - np.asarray(term.original_log_effect, dtype=np.float64)


def standing_edits(session) -> dict[str, EditableTerm]:
    """Return copies of all hand edits active in ``session``, keyed by term.

    Combines curves saved on the opened model with edits made in the current session, so
    each term's original curve remains the fit the first edit was made on.
    """
    edits = apply.kept_edits(session.model)
    for name in session.edited_terms():
        edits[name] = apply.on_kept_edit(edits.get(name), session.terms[name]).copy()
    return edits


def model_with_edited_curves(
    model,
    edited: dict[str, EditableTerm],
    X,
    y,
    sample_weight=None,
    offset=None,
    *,
    n_points=200,
    drawn_on=None,
):
    """Return a copy of fitted ``model`` with each ``edited`` curve put back as set.

    ``edited`` maps term names to the editor's terms, each a main effect of
    ``model``. A numeric curve is carried by ``np.interp`` on ``x``, held at
    its end values past either end of the editor's grid (a piecewise term
    follows its own extrapolation, as its offset does). When ``drawn_on`` is
    given (the model the curves were drawn on), spline and polynomial terms
    with ``extrapolation="extend"`` continue past the editor grid using that
    model's own extension. A level curve is
    carried by label; a level the editor never showed takes the carried value
    of the group ``model`` places it in, else keeps its refit value, and a
    level ``model`` holds pinned (no training rows) keeps its pin.

    The carried curve keeps the edited shape exactly and moves by one
    constant: the exposure-weighted mean of the refit curve minus the
    editor's original curve, the two fits' centring difference. It does not
    move predictions; an edit that shifted the whole curve keeps its shift.

    ``X``, ``y``, ``sample_weight`` and ``offset`` are the rows ``model`` was
    fitted on. They refresh the copy's fit statistics. ``model`` itself is not changed.
    """
    from superglm.editor.session import EditorSession
    from superglm.editor.splice.session import SpliceSession

    if not edited:
        return model
    session = EditorSession.from_model(
        model,
        list(edited),
        n_points=n_points,
        centering="native",
        with_se=False,
        train_data=(X, y, sample_weight, offset),
    )
    for name, source in edited.items():
        # Each splice term is held and written by its piece's own session.
        holder, key = session, name
        if isinstance(session, SpliceSession):
            piece, key = session._owner(name)
            holder = session.pieces[piece]
        target = holder.terms[key]
        if drawn_on is not None:
            fit = drawn_on.piece_model(piece) if holder is not session else drawn_on
            source = _past_its_ends(source, target.x, fit, key)
        grouping = getattr(holder.model._specs[key], "_grouping", None)
        target.edited_log_effect = _carried_values(source, target, grouping)
        target.metadata["hand_set"] = apply.hand_set(source)
        if target.levels is None and not apply.written_whole(holder.model, key):
            holder.terms[key] = _where_it_was_drawn(source, target, holder.model)
    return apply.apply_edits_to_model_copy_with_data(
        session.model,
        session.terms,
        X=X,
        y=y,
        sample_weight=sample_weight,
        offset=offset,
        keep_pinned=True,
    )


def _carried_values(
    source: EditableTerm, target: EditableTerm, grouping=None
) -> NDArray[np.float64]:
    """``source``'s edited curve on ``target``'s grid, in ``target``'s centring.

    ``grouping`` is the target fit's grouping of ``target``'s levels, if any.
    """
    refit = np.asarray(target.edited_log_effect, dtype=np.float64)
    edited = native_log_effect_values(source)
    if source.size == 1:
        # A linear term's one value is its slope, which carries no centring.
        return edited.copy()
    original = _original_curve(source)
    weights = _weights(target)
    if target.levels is not None:
        position = {label: index for index, label in enumerate(source.levels or ())}
        shared = np.array([label in position for label in target.levels], dtype=bool)
        index = [position[label] for label in target.levels if label in position]
        values = refit.copy()
        moved = refit[shared] - native_log_effect_values(original)[index]
        values[shared] = edited[index] + weighted_mean(moved, weights[shared])
        if grouping is not None:
            _join_their_groups(values, target.levels, shared, weights, grouping)
        return values
    x = np.asarray(target.x, dtype=np.float64)
    moved = refit - term_offset_values(original, x)
    return term_offset_values(source, x) + weighted_mean(moved, weights)


def _past_its_ends(source: EditableTerm, x, model, name: str) -> EditableTerm:
    """Return ``source`` extended to any points of ``x`` outside its grid when ``model`` extends the term.

    Beyond either end of ``source``'s grid, adds ``model``'s own extrapolation while keeping
    the boundary edit shift constant.
    """
    spec = model._specs[name]
    curved = isinstance(spec, _SplineBase | Polynomial)
    if not curved or getattr(spec, "extrapolation", "extend") != "extend":
        return source
    own = np.asarray(source.x)
    past = x[(x < own[0]) | (x > own[-1])]
    if not past.size:
        return source
    ends = np.clip(past, own[0], own[-1])
    beyond = apply.scored_curve(model, name, past) - apply.scored_curve(model, name, ends)
    height = np.interp(past, own, source.edited_log_effect) + beyond
    return apply.with_points(source, past, height)


def _where_it_was_drawn(source: EditableTerm, target: EditableTerm, model) -> EditableTerm:
    """Return ``target`` charted at ``source``'s interior points plus ``target``'s endpoints.

    Keeps edit corners at the covariate values where they were drawn instead of shifting
    them onto the refit's grid spacing.
    """
    x = np.asarray(target.x, dtype=np.float64)
    own = np.asarray(source.x, dtype=np.float64)
    places = np.concatenate([x[:1], own[(own > x[0]) & (own < x[-1])], x[-1:]])
    spec, beta = model._specs[target.name], _term_coefficients(model, target.name)
    beside = target.original_log_effect - spec.score(x, beta)  # Any sz population-curve share.
    constant = target.edited_log_effect[0] - term_offset_values(source, x[:1])[0]
    return replace(
        target,
        x=places,
        weights=None,
        original_log_effect=spec.score(places, beta) + np.interp(places, x, beside),
        edited_log_effect=term_offset_values(source, places) + constant,
    )


def _join_their_groups(values, levels, shared, weights, grouping) -> None:
    """Give each level ``source`` did not show its group's carried value, in place.

    Run CV and Final fit place a level only their rows hold in a group, and
    the group's coefficient is its members' exposure-weighted mean, so a
    member left at its refit value would dilute the group's edit.
    """
    group_of = np.array([grouping.original_to_group.get(label) for label in levels], dtype=object)
    for group in set(group_of[~shared].tolist()) - {None}:
        members = group_of == group
        known = members & shared
        if known.any():
            values[members & ~shared] = weighted_mean(values[known], weights[known])


def _original_curve(term: EditableTerm) -> EditableTerm:
    """``term`` with its edits undone, so the offset helpers read the original curve."""
    unedited = term.copy()
    unedited.edited_log_effect = unedited.original_log_effect.copy()
    return unedited


def _weights(term: EditableTerm) -> NDArray[np.float64]:
    if term.weights is None:
        return np.ones(term.size, dtype=np.float64)
    return np.asarray(term.weights, dtype=np.float64)


def weighted_mean(values: NDArray, weights: NDArray) -> float:
    """Exposure-weighted mean of ``values``; unweighted when no row backs them, 0 when empty."""
    if values.size == 0:
        return 0.0
    if not float(np.sum(weights)) > 0.0:
        weights = np.ones_like(values)
    return float(np.average(values, weights=weights))


__all__ = ["carried_curve", "model_with_edited_curves", "standing_edits", "weighted_mean"]
