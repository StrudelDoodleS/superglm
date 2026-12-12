"""A term's shape rules, jumps and kinks, changed together.

A rules change waits for Refit like a knot change. It gives all of the term's rules and points
as plain data (``staging.stage_structural``) and rebuilds the term with them, keeping the rest
of its declaration. The library makes each one, so its own sentence refuses what the term
cannot take.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

import numpy as np

from superglm._frame import as_eager_frame
from superglm.editor._types import EditableTerm
from superglm.editor.display import display_for
from superglm.editor.errors import EditorValueError
from superglm.editor.knots import _hosted, _numeric_declaration
from superglm.editor.lss.rules import as_drawn, declared_data, drawn_text, end_data
from superglm.editor.lss.view import column_of, interaction_users
from superglm.features._shape_rule_rows import (
    _CAP_INTERVALS,
    _slope_operator,
    inside_coefficients,
    refined_derivative_rows,
)
from superglm.features.categorical import Categorical
from superglm.features.change_point import ChangePoint, change_point
from superglm.features.constraint import (
    Constraint,
    ConstraintRules,
    declared_rules,
    place_key,
    read_end,
    read_rule,
)
from superglm.features.ordered_categorical import OrderedCategorical, _spline_kind_name
from superglm.features.points import columns, points_of, with_point
from superglm.features.rebuild import (
    base_names_level,
    pristine_basis,
    rebased_spline,
    rebuilt_categorical,
    source_spline,
)
from superglm.model_code import term_block
from superglm.terms import declaration_text

_NOT_RULED = (
    "Rules, jumps and kinks are for spline terms, ordered terms with a spline basis, and sets "
    "of levels."
)
_FORM = "Give each rule its kind and numbers, and each jump or kink its place."
_AGAINST = "A cap against another curve is set in code."
_RANGES = "{term!r} has shaped ranges, which take no rule, jump or kink; undo the ranges first."
_SHRUNK = "{term!r} shrinks (Shrink, in the Knots tool), which takes no rule, jump or kink; turn Shrink off first."
_ADDS = (
    "{term!r} adds to the prediction rather than multiplying it, so a cap or step limit has no "
    "relativity to hold; fit the model with a log link to set one."
)
_KIND = "{term!r} is a {kind} spline, which takes no rule, jump or kink; choose another Kind in the Knots tool first."
# The spline kinds a fit-time rule is not built for.
_NO_RULES = ("ns", "cr_cardinal")
_REFIT = (
    "Refit first: a cap or step limit starts at numbers the fit meets, and {term!r} was fitted "
    "as a {kind} spline."
)
_FLAT_AT_ONE = "The curve is flat at 1; a cap would hold nothing."
_STRETCH_KINDS = ("increasing", "decreasing", "convex", "concave", "flat")
# A log relativity this close to 0 is a relativity of 1 but for rounding.
_FLAT = 1e-9


def rules_feature_spec(
    model, term: EditableTerm, params: Mapping[str, Any], *, X, draft_spec=None
) -> tuple[Any, dict[str, Any]]:
    """A fresh spec for ``term`` with the rules and points of ``params``, and no others.

    Also returns the waiting change's metadata. ``draft_spec`` is the term's spec as waiting
    changes leave it, and ``X`` the refit's frame.
    """
    name, column = term.name, column_of(model, term.name)
    spec = model._specs[name] if draft_spec is None else draft_spec
    if not isinstance(spec, Categorical) and source_spline(spec) is None:
        raise EditorValueError(_NOT_RULED)
    try:
        rules, points = _read(model, term, spec, params)
    except (KeyError, TypeError, AttributeError) as exc:
        raise EditorValueError(_FORM) from exc
    if isinstance(spec, Categorical):
        replacement = rebuilt_categorical(
            spec,
            model._specs[name],
            base=spec.base,
            grouping=spec._grouping,
            data=as_eager_frame(X).column_array(column),
            level=base_names_level(spec),
            rules=rules,
        )
    else:
        ordered = isinstance(spec, OrderedCategorical)
        source = pristine_basis(spec) if ordered else _numeric_declaration(model, name, draft_spec)
        if source.polynomial_ranges and (rules or points):
            raise EditorValueError(_RANGES.format(term=name))
        kind = _spline_kind_name(source)
        replacement = rebased_spline(source, kind=kind, select=source.select, rules=rules)
        replacement._points = ()
        if ordered:
            replacement = _hosted(spec, replacement, column, X)
    for kind, at in points:
        reads = declaration_text(column, replacement)
        replacement = with_point(replacement, kind, at, column=column, term=reads)
    was, now = _texts(model, name, spec), _texts(model, name, replacement)
    new, gone = [x for x in now if x not in was], [x for x in was if x not in now]
    said = [f"{verb} {' & '.join(x)}" for verb, x in (("set", new), ("take off", gone)) if x]
    return replacement, {
        "format": "superglm.editor.rules.v1",
        "term": name,
        **declared_data(model, term, replacement),
        "label": f"{'; '.join(said) or 'the same rules'} in {name}",
        "message": f"The rules of {name} were changed in the editor and the full model was refit.",
    }


def rule_tools(model, term: EditableTerm, draft_spec=None) -> dict[str, Any] | None:
    """What the palette's Rules row offers on ``term`` as its waiting changes leave it.

    None for a term that takes no rule. ``kinds`` are the rules it takes and ``refused`` why
    one of them is off; ``points`` whether it takes a jump or a kink; ``reaches`` whether an
    interaction uses it. ``defaults`` are a cap and a step limit its fit already meets
    (``_defaults``), ``say`` the sentences for a selection an icon cannot use, and ``python``
    the term's declaration.
    """
    name, spec = term.name, model._specs[term.name] if draft_spec is None else draft_spec
    source = None if isinstance(spec, Categorical) else source_spline(spec)
    if source is None and not isinstance(spec, Categorical):
        return None
    kind = source and _spline_kind_name(source)
    if source is not None and (source.polynomial_ranges or source.select or kind in _NO_RULES):
        said = _RANGES if source.polynomial_ranges else _SHRUNK if source.select else _KIND
        return {"available": False, "reason": said.format(term=name, kind=kind)}
    stretch, fitted = not isinstance(spec, Categorical), model._specs[name]
    fitted_kind = source_spline(fitted) and _spline_kind_name(source_spline(fitted))
    # The defaults are read off the fit in force, on its own basis.
    off = _ADDS if display_for(model, name).link not in ("log", "floored_log") else None
    off = off or (_REFIT if fitted_kind in _NO_RULES else None)
    defaults = {"cap": None} if off else _defaults(model, term, fitted, stretch)
    refused = {} if defaults["cap"] else {"cap": _FLAT_AT_ONE}
    if off:
        refused = dict.fromkeys(("cap", "max_step"), off.format(term=name, kind=fitted_kind))
    return {
        "available": True,
        "kinds": [*(_STRETCH_KINDS if stretch else ()), "cap", *(("max_step",) if stretch else ())],
        "refused": refused,
        "points": stretch and term.levels is None,
        "reaches": bool(interaction_users(model, name)),
        "defaults": defaults,
        "say": _SAY,
        "python": term_block(column_of(model, name), spec),
    }


def _found_refusal() -> str:
    """The library's sentence for a step limit that ends at a place the fit finds."""
    try:
        Constraint.fit.max_step(0.1, per=1).below(change_point())
    except ValueError as exc:
        said = str(exc).split(": ", 1)[-1]
        return said[0].upper() + said[1:] + "."
    raise AssertionError("the library takes a step limit that ends at a change point")


# The palette's sentences for a selection or a pick an icon cannot use, and for a copy refused.
_SAY = {
    "flat": "Select the stretch to hold flat.",
    "found": _found_refusal(),
    "reach": "Set a rule first; this switch makes all of the term's rules hold with its interactions.",
    "copy": "Copying was blocked here; select the text in the popover and copy it.",
}


def _defaults(model, term: EditableTerm, spec, stretch: bool) -> dict[str, Any]:
    """The tightest cap and step limit the fit meets, rounded outward, on the curve drawn.

    Each is measured by the rows the library holds it with: a spline's on its coefficients
    (``inside_coefficients`` for a cap, ``refined_derivative_rows`` for a step, the curve
    itself beside them), a level's on its relativity, which is 1 at the base, an ordered term's
    step on neighbouring bands. A side the curve never leaves 1 on is open, and a step it never
    takes is 0.01; ``per`` is one unit of the input, shorter where the curve rises tenfold in one.
    """
    curve = np.asarray(term.original_log_effect, dtype=np.float64)
    if term.levels is not None:
        heights, order = curve, getattr(spec, "_level_to_value", {})
        specials = set(getattr(spec, "_special_raw", None) or ())
        smooth = sorted(
            (order.get(level, i), h)
            for i, (level, h) in enumerate(zip(term.levels, curve, strict=True))
            if level not in specials
        )
        slopes, per = np.diff([h for _, h in smooth]), None
    else:
        x = np.asarray(term.x, dtype=np.float64)
        basis = np.asarray(spec._raw_basis_matrix(x))
        drawn = np.column_stack([basis, columns(spec, x)]) if points_of(spec) else basis
        c = np.linalg.lstsq(drawn, curve, rcond=None)[0][: basis.shape[1]]
        ends = spec._knots, spec.degree, spec._lo, spec._hi
        heights = np.append(inside_coefficients(*ends, intervals=_CAP_INTERVALS)[0] @ c, curve)
        # A degree-1 spline's slope is its value on each knot span; a column of one value has none.
        if spec._lo == spec._hi:
            slopes = np.zeros(0)
        elif spec.degree == 1:
            slopes = _slope_operator(spec._knots, 1) @ c
        else:
            slopes = refined_derivative_rows(*ends[:2], 1, *ends[2:]) @ c
        steep = float(np.max(np.abs(slopes), initial=0.0))
        per = 1.0 if steep <= math.log(10) else _outward(math.log(10) / steep, up=False)
    sides = [None if abs(side) <= _FLAT else math.exp(side) for side in _extremes(heights)]
    cap = None if sides == [None, None] else _drawn_bounds(model, term, Constraint.fit.cap(*sides))
    data = {"cap": cap and [side and _outward(side, up=i == 1) for i, side in enumerate(cap)]}
    if stretch:
        bottom, top = (side * (per or 1.0) for side in _extremes(slopes))
        rule = Constraint.fit.max_step(
            np.expm1(top) if top > 0 else 0.01, -np.expm1(bottom) if bottom < 0 else 0.01, per=per
        )
        up, down = _drawn_bounds(model, term, rule)
        data["max_step"] = {"bounds": [_outward(up, up=True), _below_one(down)], "per": per}
    return data


def _drawn_bounds(model, term: EditableTerm, rule) -> tuple[Any, Any]:
    """A cap's or a step limit's two numbers on the curve ``term`` draws."""
    return cast(tuple, as_drawn(model, term.name, rule).bounds)


def _extremes(values) -> tuple[float, float]:
    """The least and greatest of ``values`` and 0."""
    return float(np.min(values, initial=0.0)), float(np.max(values, initial=0.0))


def _outward(x: float, *, up: bool) -> float:
    """``x``, positive, to two significant figures, rounded up or down."""
    step = 10.0 ** (math.floor(math.log10(x)) - 1)
    return float(f"{(math.ceil if up else math.floor)(x / step) * step:.2g}")


def _below_one(down: float) -> float:
    """A fall ``down`` < 1 rounded up and kept below 1: ``1 - down`` to two figures, down."""
    kept = _outward(1.0 - down, up=False)
    return round(1.0 - kept, 1 - math.floor(math.log10(kept)))


def _texts(model, name: str, spec) -> list[str]:
    rules = [drawn_text(model, name, ConstraintRules((rule,))) for rule in declared_rules(spec)]
    return [*rules, *map(str, getattr(spec, "_points", ()))]


def _read(
    model, term: EditableTerm, spec, params: Mapping[str, Any]
) -> tuple[ConstraintRules, list[tuple[str, Any]]]:
    """The rules and points of ``params``. A rule ``spec`` has already stays the one it is."""

    def rule(data):
        if data.get("against") is not None:
            raise EditorValueError(_AGAINST)
        return as_drawn(model, term.name, read_rule(places, **data))

    rules = declared_rules(spec)
    ends = [*rules.change_points, *(point.at for point in getattr(spec, "_points", ()))]
    places = {place_key(end_data(x, term)): x for x in ends if isinstance(x, ChangePoint)}
    has = list(zip(declared_data(model, term, spec)["rules"], rules, strict=True))
    made = [
        next((kept for had, kept in has if had == data), None) or rule(data)
        for data in params["rules"]
    ]
    points = [(point["kind"], read_end(point["at"], places)) for point in params["points"]]
    return ConstraintRules(tuple(made)), points
