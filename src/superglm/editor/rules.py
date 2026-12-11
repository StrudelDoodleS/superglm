"""A term's shape rules, jumps and kinks, changed together.

A rules change waits for Refit like a knot change. It gives all of the term's rules and points
as plain data (``staging.stage_structural``) and rebuilds the term with them, keeping the rest
of its declaration. The library makes each one, so its own sentence refuses what the term
cannot take.
"""

from __future__ import annotations

import inspect
from collections import Counter
from collections.abc import Mapping
from typing import Any

from superglm._frame import as_eager_frame
from superglm.editor._types import EditableTerm
from superglm.editor.errors import EditorValueError
from superglm.editor.knots import _hosted, _numeric_declaration
from superglm.editor.lss.rules import as_drawn, declared_data, drawn_text, end_data
from superglm.editor.lss.view import column_of
from superglm.features.categorical import Categorical
from superglm.features.change_point import ChangePoint, change_point
from superglm.features.constraint import (
    Constraint,
    ConstraintRules,
    ConstraintSpec,
    _fmt,
    declared_rules,
)
from superglm.features.ordered_categorical import OrderedCategorical, _spline_kind_name
from superglm.features.points import with_point
from superglm.features.rebuild import (
    base_names_level,
    freed_levels,
    pristine_basis,
    rebased_spline,
    rebuilt_categorical,
    source_spline,
)
from superglm.terms import cat, declaration_text, s

_NOT_RULED = (
    "Rules, jumps and kinks are for spline terms, ordered terms with a spline basis, and sets "
    "of levels."
)
_FORM = "Give each rule its kind and numbers, and each jump or kink its place."
_AGAINST = "A cap against another curve is set in code."
_RANGES = "{term!r} has shaped ranges, which take no rule, jump or kink; undo the ranges first."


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
        "python": python_line(column, replacement),
        "label": f"{'; '.join(said) or 'the same rules'} in {name}",
        "message": f"The rules of {name} were changed in the editor and the full model was refit.",
    }


def _texts(model, name: str, spec) -> list[str]:
    rules = [drawn_text(model, name, ConstraintRules((rule,))) for rule in declared_rules(spec)]
    return [*rules, *map(str, getattr(spec, "_points", ()))]


def _read(
    model, term: EditableTerm, spec, params: Mapping[str, Any]
) -> tuple[ConstraintRules, list[tuple[str, Any]]]:
    """The rules and points of ``params``. A rule ``spec`` has already stays the one it is."""

    def key(end: Any) -> tuple:
        return end.get("name"), end["find"] and tuple(end["find"])

    def place(end: Any) -> Any:
        if not isinstance(end, Mapping):
            return end
        name, within = key(end)
        found = change_point(within)
        return found if name is None else places.setdefault((name, within), found)

    def rule(kind, lo=None, hi=None, bounds=(), per=None, interactions=False, against=None):
        if against is not None:
            raise EditorValueError(_AGAINST)
        if kind == "cap":
            made = Constraint.fit.cap(*bounds)
        elif kind == "max_step":
            made = Constraint.fit.max_step(*bounds, per=per)
        else:
            made = ConstraintSpec("fit", kind)
        if lo is not None or hi is not None:
            made = made.within(place(lo), place(hi))
        return as_drawn(model, term.name, made.with_interactions if interactions else made)

    rules = declared_rules(spec)
    ends = [*rules.change_points, *(point.at for point in getattr(spec, "_points", ()))]
    places = {key(end_data(end, term)): end for end in ends if isinstance(end, ChangePoint)}
    has = list(zip(declared_data(model, term, spec)["rules"], rules, strict=True))
    made = [
        next((kept for had, kept in has if had == data), None) or rule(**data)
        for data in params["rules"]
    ]
    points = [(point["kind"], place(point["at"])) for point in params["points"]]
    return ConstraintRules(tuple(made)), points


class _Code(str):
    """Python, printed as it stands."""

    __repr__ = str.__str__


def python_line(column: Any, spec) -> str:
    """The declaration of the term ``spec`` on ``column``, as one line of Python to paste."""
    rules, points = declared_rules(spec), getattr(spec, "_points", ())
    uses = Counter([*(x for rule in rules for x in rule.change_points), *(p.at for p in points)])
    find = {x: f"sg.{x!r}" for x in uses if isinstance(x, ChangePoint)}
    # A place in two rules is named where the line first reads it.
    names = {x: f"place{i}" for i, x in enumerate((x for x in find if uses[x] > 1), 1)}
    code = {x: _Code(names.get(x, find[x])) for x in find}
    constraint = " & ".join(f"sg.{rule!r}" for rule in rules.at(code))
    for x, name in names.items():
        constraint = constraint.replace(name, f"{name} := {find[x]}", 1)
    ruled = {"constraint": _Code(constraint) if constraint else None}
    if isinstance(spec, Categorical):
        levels = spec._declared_levels if spec._level_source == "declared" else None
        settings = {"base": spec.base, "levels": levels, "unseen": spec.unseen}
        settings["grouping"] = _grouping(spec)
        return _call("sg.cat", cat, repr(column), **settings, **ruled)
    if isinstance(spec, OrderedCategorical):
        basis = _Code(_call("sg.Spline", s, **_spline(pristine_basis(spec)), **ruled))
        values = spec._original_level_to_value or spec._level_to_value
        levels = {level: values[level] for level in spec._declared_smooth_levels}
        by_order = spec._spaced_by_order and not freed_levels(spec)
        settings = {
            "order": list(levels) if by_order else None,
            "values": None if by_order else levels,
            "base": spec.base,
            "specials": spec._special_raw or None,
            "grouping": _grouping(spec),
            "basis": basis,
        }
        return f"sg.term({column!r}, {_call('sg.OrderedCategorical', type(spec), **settings)})"
    line = _call("sg.s", s, repr(column), **_spline(spec), **ruled)
    return line + "".join(f".{p.kind}(at={_fmt(code.get(p.at, p.at))})" for p in points)


def _call(name: str, function, *given: str, **settings: Any) -> str:
    """A call of ``name``, with each setting that ``function`` does not take by default."""
    default = inspect.signature(function).parameters
    said = [f"{key}={x!r}" for key, x in settings.items() if x != default[key].default]
    return f"{name}({', '.join([*given, *said])})"


def _spline(spline) -> dict[str, Any]:
    """The settings of ``s`` that declare ``spline``, less its rules."""
    orders, knots = spline._m_orders, spline._named_knots
    if spline._explicit_knots is not None:
        knots = spline._explicit_knots.tolist()
    same = "degree knot_strategy penalty select discrete n_bins extrapolation knot_alpha"
    return {
        "kind": _spline_kind_name(spline),
        **({"n_knots": spline.n_knots} if knots is None else {"knots": knots}),
        **{key: getattr(spline, key) for key in same.split()},
        "boundary": spline._explicit_boundary,
        "m": orders[0] if len(orders) == 1 else orders,
        "lambda_policy": spline._lambda_policy,
    }


def _grouping(spec) -> _Code | None:
    if spec._grouping is None:
        return None
    levels, held = spec._grouping.all_original_levels, spec._grouping.group_to_originals
    groups = {label: members for label, members in held.items() if members != [label]}
    return _Code(f"sg.collapse_levels({levels!r}, groups={groups!r}, order={levels!r})")
