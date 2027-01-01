"""Where the rules binding at a fit hold a numeric spline's curve, for the marks on its chart.

``binding_marks`` gives each rule's places and stretches, or the reason there are none to show, and
``binding_current`` says whether a model's coefficients are still its fit's.

Method: a binding row sits on coefficients and names no place. A place is marked where the curve's
value, slope or curvature, as a row on the coefficients, is in the span of the rows binding at the
fit and is at the rule's bound. A stretch is marked between two breakpoints only where enough
places inside it pass to fix the polynomial there, so two marks never speak for what lies between
them. A place left unmarked may bind too.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from superglm.constraints import (
    _has_natural_curvature_boundaries,
    _shape_breakpoints,
    shape_derivative_matrix,
)
from superglm.distributional.results.shape import ShapeFace
from superglm.editor._types import EditableTerm
from superglm.editor.lss.display import display_for
from superglm.editor.lss.view import LSSModelView, split_key
from superglm.features.constraint import ConstraintSpec
from superglm.features.spline import _SplineBase
from superglm.solvers.irls_direct._qp import _QP_FEASIBILITY_TOL

_NOTE = (
    "Dots mark places where the rule binds, and a bar a stretch it holds throughout. Other rules "
    "can hold the same place, and an unmarked place may bind too."
)
_HAND_EDITED = "This model has hand edits; refit it to see where its rules bind."
_NOT_NUMERIC = "Where the rule binds is shown on a numeric spline without jumps or kinks."
_REACHES = "Where a rule binds across interactions is not shown on this curve."
_FLAT_BASIS = "Where the rule binds is not shown on a curve with a fixed flat stretch."
_NO_RECORD = "This fit kept no record of where its rules bind."
_NO_PLACES = "Where this rule binds is not shown."

# The derivative of the curve each rule bounds.
_ORDERS = {"cap": 0, "increasing": 1, "decreasing": 1, "max_step": 1, "convex": 2, "concave": 2}
# A bound of an overdispersion's theta, as it reads on the curve drawn, 1/theta.
_INVERTED = {"floor": "ceiling", "ceiling": "floor", "up": "down", "down": "up"}


def _unavailable(note: str) -> dict[str, Any]:
    return {"available": False, "points": [], "spans": [], "note": note}


def binding_current(model: Any, name: str) -> bool:
    """Whether the coefficients of term ``name`` are the fit's, and not a saved hand edit's."""
    if isinstance(model, LSSModelView):
        edit = model._fitted.fit_state.hand_edit
        return edit is None or name not in edit.revised_terms
    return not getattr(model, "_editor_inference_stale", False)


def binding_marks(
    model: Any, term: EditableTerm, rules: Sequence[tuple[int, ConstraintSpec]]
) -> dict[int, dict[str, Any]]:
    """Where each of ``rules``, by its index, binds on the curve of ``term``.

    ``points`` are places, each ``x`` with the ``boundary`` met there, ``spans`` stretches ``lo``
    to ``hi`` held throughout, and ``note`` says what they mean or why there are none.
    """
    if not rules:
        return {}
    spec = model._specs[term.name]
    refused = _refusal(model, term, spec, rules)
    face = None if refused else _face(model, term.name)
    if face is None:
        return {index: _unavailable(refused or _NO_RECORD) for index, _ in rules}
    inverted = not display_for(model, term.name).increasing
    return {index: _contacts(spec, rule, *face, inverted) for index, rule in rules}


def _refusal(model: Any, term: EditableTerm, spec: Any, rules: Any) -> str | None:
    """Why no place of ``term`` is marked, or None."""
    if not binding_current(model, term.name):
        return _HAND_EDITED
    if not isinstance(spec, _SplineBase) or term.levels is not None or term.metadata.get("points"):
        return _NOT_NUMERIC
    if any(rule.interactions for _, rule in rules):
        return _REACHES
    # A flat stretch is part of the basis, so no row of the fit says it holds there.
    if spec._flat_rows is not None and spec._flat_rows.size:
        return _FLAT_BASIS
    return None


def _contacts(
    spec: _SplineBase,
    rule: ConstraintSpec,
    beta: NDArray[np.float64],
    held: NDArray[np.float64],
    by_rules: NDArray[np.float64],
    inverted: bool,
) -> dict[str, Any]:
    """One rule's places and stretches; ``held`` and ``by_rules`` are ``_face``'s bases."""
    order = _ORDERS.get(rule.kind)
    if order is None or rule.mode != "fit" or rule.against is not None or spec.degree < order:
        return _unavailable(_NO_PLACES)
    lo, hi = float(spec._lo), float(spec._hi)
    ends = cast(tuple[float | None, float | None], rule.stretch)  # placed, on a numeric axis
    start = lo if ends[0] is None else max(lo, ends[0])
    stop = hi if ends[1] is None else min(hi, ends[1])
    breaks = _shape_breakpoints(spec)
    edges = np.unique(np.r_[start, breaks[(breaks > start) & (breaks < stop)], stop])
    places = np.unique(np.r_[edges, (edges[:-1] + edges[1:]) / 2])
    # Between two edges the bounded derivative is a polynomial of degree ``degree - order``,
    # which one more place than that, at Chebyshev's nodes inside, fixes.
    count = spec.degree - order + 1
    nodes = (1 - np.cos(np.pi * (np.arange(count) + 0.5) / count)) / 2
    inside = edges[:-1, None] * (1 - nodes) + edges[1:, None] * nodes
    rows = shape_derivative_matrix(spec, np.r_[places, inside.ravel()], order)
    size = np.linalg.norm(rows, axis=1)
    rounding = 128 * np.finfo(np.float64).eps * max(rows.shape) * size
    # In the span of what holds the curve, and not of the smoothing alone.
    on_face = (
        (size > 0)
        & (np.linalg.norm(rows - (rows @ held) @ held.T, axis=1) <= rounding)
        & (np.linalg.norm(rows @ by_rules, axis=1) > rounding)
    )
    if _has_natural_curvature_boundaries(spec, rule.kind):  # no curvature at the ends to bound
        on_face[: places.size] &= (places != lo) & (places != hi)
    points, spans = [], []
    for side, bound in _bounds(rule, order):
        boundary = _INVERTED.get(side, side) if inverted else side
        # The rows binding are the fit's decision; this tells one bound from the other.
        scale = np.maximum(abs(bound), size * max(1.0, float(np.linalg.norm(beta))))
        contact = on_face & (np.abs(rows @ beta - bound) <= _QP_FEASIBILITY_TOL * scale)
        points += [{"x": float(x), "boundary": boundary} for x in places[contact[: places.size]]]
        whole = contact[places.size :].reshape(inside.shape).all(axis=1)
        for i in np.flatnonzero(whole):
            if i and whole[i - 1]:
                spans[-1]["hi"] = float(edges[i + 1])
            else:
                spans.append(
                    {"lo": float(edges[i]), "hi": float(edges[i + 1]), "boundary": boundary}
                )
    return {"available": True, "points": points, "spans": spans, "note": _NOTE}


def _bounds(rule: ConstraintSpec, order: int) -> list[tuple[str, float]]:
    """The bounds of a rule on the derivative it bounds, each with the name of its side."""
    if rule.kind == "cap":
        sides = zip(("floor", "ceiling"), rule._predictor_bounds, strict=True)
        return [(side, float(bound)) for side, bound in sides if np.isfinite(bound)]
    if rule.kind == "max_step":
        down, up = rule._slope
        return [("down", down), ("up", up)]
    return [("slope" if order == 1 else "curvature", 0.0)]


def _face(model: Any, name: str) -> tuple[NDArray, NDArray, NDArray] | None:
    """The coefficients of term ``name``, a basis of the rows that hold them, and of the rules' own.

    Both bases are orthonormal columns on the term's coefficients. They differ where a SuperLSS's
    smoothing holds a coefficient too. None where the fit kept no rows, or the term's coefficients
    are not one group with rules of its own.
    """
    if isinstance(model, LSSModelView):
        parameter, label = split_key(name)
        fitted = model._fitted
        state, shape = fitted.layout.predictor(parameter), fitted.fit_state.shape_fit
        groups = state.groups
        if shape is None or shape.unruled:
            return None
        start = state.coefficient_slice.start + int(state.intercept_index is not None)
        beta = np.asarray(fitted.coefficients, dtype=np.float64)
        held = by_rules = np.zeros((0, beta.size))  # no rule binds where none was applied
        if shape.applied:
            face = fitted.fit_state.solver_result.coefficient_face
            if not isinstance(face, ShapeFace):
                return None
            held = np.asarray(face.constraint_basis).T
            by_rules = held[0 if face.base is None else face.base.constraint_rank :]
    else:
        label, groups, start, fit = name, model._groups, 0, model._solver_pirls_result()
        beta = np.asarray(fit.beta, dtype=np.float64)
        rows = getattr(fit.rank_info, "face_rows", None)
        if rows is None:
            return None
        held = by_rules = rows
    own = [group for group in groups if group.feature_name == label]
    if len(own) != 1 or own[0].constraints is None or own[0].constraints.linked:
        return None
    columns = slice(start + own[0].start, start + own[0].end)
    return beta[columns], _span(held[:, columns]), _span(by_rules[:, columns])


def _span(rows: NDArray) -> NDArray[np.float64]:
    """Orthonormal columns that span ``rows``."""
    if not rows.any():
        return np.zeros((rows.shape[1], 0))
    _, singular, vt = np.linalg.svd(rows, full_matrices=False)
    cutoff = 128 * np.finfo(np.float64).eps * max(rows.shape) * singular[0]
    return vt[: np.count_nonzero(singular > cutoff)].T
