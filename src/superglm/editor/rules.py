"""A term's shape rules, jumps and kinks, changed together.

A rules change waits for Refit like a knot change. It gives all of the term's rules and points
as plain data (``staging.stage_structural``) and rebuilds the term with them, keeping the rest
of its declaration. The library makes each one, so its own sentence refuses what the term
cannot take.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from superglm._frame import as_eager_frame
from superglm.editor._types import EditableTerm
from superglm.editor.errors import EditorValueError
from superglm.editor.knots import _hosted, _numeric_declaration
from superglm.editor.lss.rules import as_drawn, declared_data, drawn_text, end_data
from superglm.editor.lss.view import column_of
from superglm.features.categorical import Categorical
from superglm.features.change_point import ChangePoint
from superglm.features.constraint import (
    ConstraintRules,
    declared_rules,
    place_key,
    read_end,
    read_rule,
)
from superglm.features.ordered_categorical import OrderedCategorical, _spline_kind_name
from superglm.features.points import with_point
from superglm.features.rebuild import (
    base_names_level,
    pristine_basis,
    rebased_spline,
    rebuilt_categorical,
    source_spline,
)
from superglm.terms import declaration_text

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
