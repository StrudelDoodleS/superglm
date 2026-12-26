"""A term's shape rules, as the editor names them, and a SuperLSS term's rows ``A b >= c``.

A ``Constraint.fit`` rule reaches a SuperLSS fit as linear rows ``A b >= c`` on its term's
coefficients (``GroupSlice.constraints``), which the fit enforces
(``distributional/solver/shape.py``). The editor keeps a hand edit of such a term inside the same
rows (``lss.apply.kept_inside_rules``), so a curve the editor shows, and the model it writes, meet
every rule the fit met. A flat stretch is part of the term's basis rather than a row, and holds on
any curve the basis draws. A rule that reaches the term's interactions (``.with_interactions``) has
rows on their coefficients too, which the editor leaves where they are: what remains is rows on the
term's own, each with the bound the interactions leave it.

A SuperGLM term's rules are only named: its hand edits are not held to them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.terms import _resolve_term, found_change_points
from superglm.editor._types import EditableTerm
from superglm.editor.display import DisplayTransform
from superglm.editor.knots import _ordered_axis
from superglm.editor.lss.binding import binding_current, binding_marks
from superglm.editor.lss.display import INVERSE_THETA, display_for
from superglm.editor.lss.view import LSSModelView, column_of, interaction_users, split_key
from superglm.editor.terms import _level_texts
from superglm.features import constraint
from superglm.features.constraint import (
    ConstraintRules,
    ConstraintSpec,
    declared_rules,
    reaches_interactions,
    rules_data,
    rules_of,
)
from superglm.features.numeric import Numeric
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.points import TermPoint
from superglm.model.change_point_ops import reports
from superglm.types import LinearConstraintSet


@dataclass(frozen=True)
class TermRows:
    """A SuperLSS term's rules as written, and its rows ``A b >= c`` on the term's coefficients.

    ``A`` has one column per coefficient of the term's slice, in its order, and no rows when
    every rule is held by the basis.
    """

    text: str
    A: NDArray[np.float64]
    c: NDArray[np.float64]


def term_rows(view: LSSModelView, key: str) -> TermRows | None:
    """The rows of the SuperLSS term ``key`` names, or None when it has no fit-time rule.

    Read once per fit: the rows belong to the fitted model, and the view's reading of a fit
    (``_FitReading``) holds them until a refit or repair in place replaces it.
    """
    if key not in view._term_rows:
        view._term_rows[key] = _read_rows(view, key)
    return view._term_rows[key]


def _fitted_rules(model: Any, name: str) -> ConstraintRules:
    """The rules of term ``name`` as its fit holds them, each change point where it landed."""
    return _placed(model, declared_rules(model._specs[name]))


def _placed(model: Any, rules: ConstraintRules) -> ConstraintRules:
    if isinstance(model, LSSModelView):
        placements = model._fitted.fit_state.change_points
    else:
        placements = getattr(model, "_change_points", None)
    return rules if placements is None else placements.read(rules)


def _read_rows(view: LSSModelView, key: str) -> TermRows | None:
    rules = _fitted_rules(view, key)
    if not rules or any(rule.mode != "fit" for rule in rules):
        return None
    parameter, label = split_key(key)
    _qualified, state, term_slice = _resolve_term(view._fitted, parameter, label)
    width = term_slice.stop - term_slice.start
    slope_start = state.coefficient_slice.start + int(state.intercept_index is not None)
    slopes = np.asarray(view._fitted.coefficients, dtype=np.float64)[slope_start:]
    fitted = {group.name: slopes[group.sl] for group in state.groups}
    blocks: list[NDArray[np.float64]] = []
    bounds: list[NDArray[np.float64]] = []
    for group in state.groups:
        start = slope_start + group.start - term_slice.start
        if group.constraints is None or not 0 <= start < width:
            continue
        local, bound = _on_the_term(group.constraints, fitted)
        block = np.zeros((local.shape[0], width), dtype=np.float64)
        block[:, start : start + local.shape[1]] = local
        blocks.append(block)
        bounds.append(bound)
    A = np.vstack(blocks) if blocks else np.zeros((0, width), dtype=np.float64)
    c = np.concatenate(bounds) if bounds else np.zeros(0, dtype=np.float64)
    return TermRows(rules.describe(), A, c)


def _on_the_term(
    rows: LinearConstraintSet, fitted: Mapping[str, NDArray[np.float64]]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``A`` and ``c`` of ``rows`` on their term's coefficients, the interactions' held at ``fitted``.

    A rule that reaches states the term's rows once for each combination of its
    interactions' corners, so one row of ``A`` comes back with many bounds: the
    largest implies the rest. A row on the interactions alone holds whatever
    the term's coefficients are.
    """
    A, c = np.asarray(rows.A, dtype=np.float64), np.asarray(rows.b, dtype=np.float64)
    if not rows.linked:
        return A, c
    c = c - sum(part @ fitted[name] for name, part in rows.linked)
    distinct, which = np.unique(A, axis=0, return_inverse=True)
    largest = np.full(len(distinct), -np.inf)
    np.maximum.at(largest, which.ravel(), c)
    on_term = np.any(distinct != 0.0, axis=1)
    return distinct[on_term], largest[on_term]


def holds_rules(model: Any, name: str) -> bool:
    """Return whether edits to term ``name`` stay on a curve the fitted basis can hold.

    True for a SuperLSS term carrying fit-time rules (projected inside those rules)
    and for a SuperLSS linear term (projected onto a single slope).
    """
    return isinstance(model, LSSModelView) and (
        isinstance(model._specs[name], Numeric) or term_rows(model, name) is not None
    )


def rule_payload(model: Any, name: str) -> dict[str, Any] | None:
    """The rules term ``name`` carries, as the context bar names them, or None when it has none.

    ``fit`` says the fit enforces them, rather than repairing the curve after it;
    ``kept`` that hand edits are kept inside them, which a SuperLSS term's are.
    ``text`` names them on the curve drawn: on a theta term, the overdispersion 1/θ.
    Rules that reach (``.with_interactions``) add ``reaches``: each interaction they hold
    with the term, by its name in the predictor, and that interaction's own such payload,
    whose ``from`` names every term whose rules hold it. The editor edits no interaction.
    """
    rules = _fitted_rules(model, name)
    if not rules:
        return None
    payload: dict[str, Any] = {
        "text": drawn_text(model, name, rules),
        "fit": all(rule.mode == "fit" for rule in rules),
        "kept": holds_rules(model, name),
    }
    reached = interaction_users(model, name) if reaches_interactions(model._specs[name]) else []
    if reached:
        payload["reaches"] = {column_of(model, key): _held_payload(model, key) for key in reached}
    return payload


def marks_payload(model: Any, term: EditableTerm, *, as_fitted: bool = True) -> dict[str, Any]:
    """What the chart draws of a term's rules and of the places its fit found.

    Each of ``rules`` is a ``_marks`` entry with its ``binding`` (``binding_marks``). ``held`` says
    whether the fit holds the curve to them anywhere, None where it keeps no record. ``found`` is
    the search for each change point with a place. ``declared`` is the rules and points as a
    ``"rules"`` change takes them. Where the curve drawn is not the fit's (``as_fitted`` False: a
    hand edit, or a change waiting for Refit), ``held`` is None and no rule has a ``binding``.
    """
    name = term.name
    if isinstance(model, LSSModelView):
        found = found_change_points(model._fitted)
    else:
        found = reports(model)
    placed = [
        (i, rule)
        for i, declared in enumerate(declared_rules(model._specs[name]))
        for rule in _placed(model, ConstraintRules((declared,)))
        if not rule.change_points  # a path fit searches for no change point
    ]
    rules = _marks(model, term, placed)
    if as_fitted:
        binding = binding_marks(model, term, placed)
        rules = [{**mark, "binding": binding[mark["index"]]} for mark in rules]
    return {
        "rules": rules,
        "held": _held(model, name) if as_fitted and binding_current(model, name) else None,
        "found": [
            report.to_dict()
            for report in found
            if report.position is not None and name in map(str, report.terms)
        ],
        "declared": declared_data(model, term, model._specs[name]),
    }


def waiting_marks(
    model: Any, term: EditableTerm, draft: Any, shown: Mapping[str, Any]
) -> dict[str, Any]:
    """The ``marks`` and ``points`` of ``shown``, the term's payload, as ``draft`` changes them.

    A rule or a point that is not in force is ``waiting``, and its place may be one to find.
    Empty where the draft changes none.
    """
    marks = shown["marks"]
    in_force, asked = marks["declared"], declared_data(model, term, draft)
    if asked == in_force:
        return {}
    rules: list[dict[str, Any]] = []
    for i, (rule, data) in enumerate(zip(declared_rules(draft), asked["rules"], strict=True)):
        if data in in_force["rules"]:
            rules += _marks(model, term, ((i, r) for r in _placed(model, ConstraintRules((rule,)))))
        else:
            rules += ({**mark, "waiting": True} for mark in _marks(model, term, [(i, rule)]))
    landed = {search["key"]: search["position"] for search in marks["found"]}
    drawn = {(point["kind"], point["at"]): point for point in shown.get("points", ())}
    points = []
    for i, data in enumerate(asked["points"]):
        at = data["at"]
        kept = drawn.get((data["kind"], landed.get(at["name"]) if isinstance(at, dict) else at))
        mark = kept if kept and data in in_force["points"] else {**data, "waiting": True}
        points.append({**mark, "index": i})
    ends = [end for item in (*asked["rules"], *asked["points"]) for end in item.values()]
    names = {end["name"] for end in ends if isinstance(end, dict)}
    found = [search for search in marks["found"] if search["key"] in names]
    return {"marks": {**marks, "rules": rules, "found": found, "declared": asked}, "points": points}


def _marks(
    model: Any, term: EditableTerm, rules: Iterable[tuple[int, ConstraintSpec]]
) -> list[dict[str, Any]]:
    """Each rule's bracket: its ``text``, as the context bar's, the ``label``, which is the text
    without the stretch, the stretch's ends (``end_data``) and the ``index`` of the rule it
    draws among those the term declares.

    An anchor has no stretch: its point is ``at``, and ``value`` its relativity as drawn. A rule
    on a stretch is left out where the term's levels are not drawn in its order.
    """

    def text(rule: ConstraintSpec) -> str:
        return drawn_text(model, term.name, ConstraintRules((rule,)))

    spec = model._specs.get(term.name)
    in_order = not isinstance(spec, OrderedCategorical) or _ordered_axis(spec, term) is not None
    return [
        {
            "text": text(rule),
            "label": text(replace(rule, lo=None, hi=None)),
            "lo": end_data(rule.lo, term),
            "hi": end_data(rule.hi, term),
            "index": index,
            **_anchored(as_drawn(model, term.name, rule)),
        }
        for index, rule in rules
        if in_order or rule.lo is None is rule.hi
    ]


def _anchored(rule: ConstraintSpec) -> dict[str, float | None]:
    return {"at": rule.at, "value": rule.value} if rule.kind == "anchor" else {}


def point_index(marks: Mapping[str, Any], kind: str, at: Any) -> int | None:
    """Which of the points ``marks`` declares the fit placed as a ``kind`` at ``at``."""
    landed = {search["key"]: search["position"] for search in marks["found"]}
    for i, point in enumerate(marks["declared"]["points"]):
        end = point["at"]
        if (
            point["kind"] == kind
            and (landed.get(end["name"]) if isinstance(end, dict) else end) == at
        ):
            return i
    return None


def end_data(x: Any, term: EditableTerm) -> float | str | dict[str, Any] | None:
    """A stretch's end or a point's place as plain data (``staging.stage_structural``)."""
    if term.levels is None:
        return constraint.end_data(x, float)
    return constraint.end_data(x, lambda level: str(_level_texts([level], term.levels)[0]))


def declared_data(model: Any, term: EditableTerm, spec: Any) -> dict[str, list[dict[str, Any]]]:
    """The rules and points ``spec`` declares, as a ``"rules"`` change takes them."""
    return rules_data(
        spec, lambda x: end_data(x, term), lambda rule: as_drawn(model, term.name, rule)
    )


def _held(model: Any, name: str) -> bool | None:
    """Whether the fit holds term ``name`` to its rules anywhere, None where it keeps no record."""
    if isinstance(model, LSSModelView):
        shape = model._fitted.fit_state.shape_fit
        held = [] if shape is None else [r.n_binding for r in shape.terms if r.term == name]
        return shape.applied and any(held) if held else None
    rows = getattr(model._solver_pirls_result().rank_info, "face_rows", None)
    groups = [g for g in model._groups if g.feature_name == name and g.constraints is not None]
    if rows is None or not groups:
        return None
    return bool(any(np.any(rows[:, group.sl]) for group in groups))


def point_payload(point: TermPoint, display: DisplayTransform) -> dict[str, Any]:
    """A jump or a kink as the chart draws it: its size in a label and, as the summary has it,
    in a sentence."""
    if not display.increasing:  # an overdispersion's curve is its theta's upside down
        point = replace(point, size=-point.size)
    if point.kind == "jump" and display.kind != "additive":
        size = f"×{np.exp(point.size):.3g}"
    else:
        size = f"{point.size:+.3g}" + (" per unit" if point.kind == "kink" else "")
    return {
        "kind": point.kind,
        "at": point.at,
        "title": str(point),
        "label": f"{point.kind} {size}",
        "sentence": point.sentence(display.link == "log"),
    }


def _held_payload(model: Any, interaction: str) -> dict[str, Any]:
    """The rules that hold ``interaction``: its parents', those that reach it."""
    owners = [
        name
        for name, spec in model._specs.items()
        if reaches_interactions(spec) and interaction in interaction_users(model, name)
    ]
    clauses = [
        f"held with {column_of(model, name)}: "
        + drawn_text(model, name, rules_of(model._specs[name])._alone())
        for name in owners
    ]
    return {
        "text": "; ".join(clauses),
        "fit": True,
        "kept": False,
        "from": [column_of(model, name) for name in owners],
    }


def drawn_text(model: Any, name: str, rules: ConstraintRules) -> str:
    """``rules`` as they read on the curve term ``name`` draws."""
    if display_for(model, name) is not INVERSE_THETA:
        return rules.describe()
    return " & ".join(_on_overdispersion(rule) for rule in rules)


def as_drawn(model: Any, name: str, rule: ConstraintSpec) -> ConstraintSpec:
    """A rule of term ``name`` on the curve it draws; or, of one on that curve, the term's own."""
    return _inverted(rule) if display_for(model, name) is INVERSE_THETA else rule


_MIRRORED = {
    "increasing": "decreasing",
    "decreasing": "increasing",
    "convex": "concave",
    "concave": "convex",
}


def _on_overdispersion(rule: ConstraintSpec) -> str:
    """A rule on θ as it reads on the curve a theta term draws, the overdispersion 1/θ."""
    rule = _inverted(rule)
    rounded = rule.bounds and tuple(x and float(f"{x:.3g}") for x in rule.bounds)
    return replace(rule, bounds=rounded).describe()


def _inverted(rule: ConstraintSpec) -> ConstraintSpec:
    """The rule on 1/θ that one on θ is, or the other way.

    A rule holds on the linear predictor, log θ, and log(1/θ) = -log θ. So a
    direction swaps, and so does a curvature, as it reads on the log scale the
    rule holds on; a cap's bounds invert and swap, and a step's largest rise and
    fall trade places, each inverted: adjacent θ ratios in [1 - down, 1 + up] are
    1/θ ratios in [1/(1 + up), 1/(1 - down)]. An anchor's value inverts, to the 15
    figures that give back the number typed. A step's distance and stretch, and a
    rule's reach, read the same on either curve.
    """
    if rule.kind == "anchor":
        return replace(rule, value=float(f"{1.0 / cast(float, rule.value):.15g}"))
    bounds = rule.bounds
    if rule.kind == "cap" and bounds is not None:
        bounds = tuple(side and 1.0 / side for side in bounds[::-1])
    if rule.kind == "max_step" and bounds is not None:
        up, down = bounds
        bounds = down / (1.0 - down), up / (1.0 + up)
    return replace(rule, kind=_MIRRORED.get(rule.kind, rule.kind), bounds=bounds)


__all__ = ["TermRows", "holds_rules", "marks_payload", "point_payload", "rule_payload", "term_rows"]
