"""A term's shape rules, jumps and kinks, changed together.

A rules change waits for Refit like a knot change. It gives all of the term's rules and points
as plain data (``staging.stage_structural``) and rebuilds the term with them, keeping the rest
of its declaration. The library makes each one, so its own sentence refuses what the term
cannot take.
"""

from __future__ import annotations

import copy
import math
import weakref
from collections.abc import Mapping
from dataclasses import replace
from itertools import pairwise
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from superglm._frame import as_eager_frame
from superglm._warn import quiet_warnings
from superglm.distributional.terms import _compiled_predictor
from superglm.dm_builder import knot_geometry_weight
from superglm.editor._types import EditableTerm
from superglm.editor.display import display_for
from superglm.editor.errors import EditorValueError
from superglm.editor.knots import _hosted, _numeric_declaration
from superglm.editor.lss.rules import as_drawn, declared_data, drawn_text, end_data
from superglm.editor.lss.view import (
    LSSModelView,
    column_of,
    fitted_weights,
    interaction_users,
    split_key,
)
from superglm.features._reach import attach_reaching_rows
from superglm.features._spline_build import average_row, counted_rows
from superglm.features._spline_config import _normalize_constraint
from superglm.features._spline_runtime import period_of
from superglm.features._spline_subclass_ops import prepare_shape_rules
from superglm.features.categorical import Categorical
from superglm.features.change_point import ChangePoint, change_point
from superglm.features.constraint import (
    Constraint,
    ConstraintRules,
    declared_rules,
    place_key,
    read_end,
    read_rule,
    rules_of,
)
from superglm.features.interaction import SplineNumeric
from superglm.features.missing import numbers_of
from superglm.features.ordered_categorical import OrderedCategorical, _spline_kind_name
from superglm.features.points import of_term, points_of, with_point
from superglm.features.rebuild import (
    base_names_level,
    pristine_basis,
    rebased_spline,
    rebuilt_categorical,
    source_spline,
)
from superglm.model.fit_state import given_weights, without_rows
from superglm.model.runtime_canonicalize import recentred_by_a_refit
from superglm.model_code import term_block
from superglm.solvers.dispersion import model_weight_semantics
from superglm.terms import declaration_text
from superglm.types import stack_group_constraints

_NOT_RULED = (
    "Rules, jumps and kinks are for spline terms, ordered terms with a spline basis, and sets "
    "of levels."
)
_FORM = "Give each rule its kind and numbers, and each jump or kink its place."
_AGAINST = "A cap against another curve is set in code."
_RANGES = "{term!r} has shaped ranges, which take no rule, jump or kink; undo the ranges first."
_SHRUNK = "{term!r} shrinks (Shrink, in the Knots tool), which takes no rule, jump or kink; turn Shrink off first."
_ADDS = (
    "{term!r} adds to the prediction rather than multiplying it, so a cap, step limit or point "
    "anchor has no relativity to hold; fit the model with a log link to set one."
)
_NOT_LOG = (
    "A cap, step limit or point anchor holds relativities, which need a log link, and {term!r} is "
    "fitted on a {link} link; fit the model with a log link to set one."
)
_KIND = "{term!r} is a {kind} spline, which takes no rule, jump or kink; choose another Kind in the Knots tool first."
# The spline kinds a fit-time rule is not built for.
_NO_RULES = ("ns", "cr_cardinal")
_REFIT = (
    "Refit first: a cap or step limit starts at numbers the fit meets, and {term!r} was fitted "
    "in a form that takes no rule."
)
_ANCHORED = (
    "{term!r} is held at a point, which needs a curve without jumps or kinks and the main effect "
    "alone; take its anchors off first."
)
_FLAT_AT_ONE = "The curve is flat at 1; a cap would hold nothing."
_RAN_OFF = (
    "The curve for {term!r} exceeds roughly 9 million or falls below 1 in 9 million, so a cap "
    "or step limit has no usable starting values here (for example in a model saved by 0.45.0 "
    "or earlier with sparse FactorSmooth groups). Refit the model, or set the rule in code."
)
_RELEASED = (
    "A cap or step limit that holds with {term!r}'s interactions starts at numbers read off the "
    "fit's design, which {cause} released; {remedy}, or "
    "set the rule in code."
)
_STRETCH_KINDS = ("increasing", "decreasing", "convex", "concave", "flat")
# A log relativity this close to 0 is a relativity of 1 but for rounding.
_FLAT = 1e-9
# Log-relativity threshold (exp(16) ~ 8.9e6) beyond which a curve is treated as diverged.
_FAR = 16.0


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
    one of them is off; ``points`` whether it takes a jump or a kink (False for closed curves);
    ``reaches`` whether an interaction uses it. ``defaults`` are a cap and a step limit its fit
    already meets (``_defaults``), ``say`` the sentences for a selection an icon cannot use,
    ``python`` the term's declaration, and ``cap_handles`` whether the curve is drawn on the
    scale a cap holds on, where its bounds can be dragged on the chart: not where it is shown
    mean-centred.
    """
    name, spec = term.name, model._specs[term.name] if draft_spec is None else draft_spec
    source = None if isinstance(spec, Categorical) else source_spline(spec)
    if source is None and not isinstance(spec, Categorical):
        return None
    kind = source and _spline_kind_name(source)
    stretch, fitted = not isinstance(spec, Categorical), model._specs[name]
    numeric = stretch and term.levels is None
    shown = {
        "points": numeric and period_of(source) is None,
        "reaches": bool(interaction_users(model, name)),
        # An ordered term's levels in its own order as a stretch end names them: a group by its
        # label, and none of the special levels, which are off its curve.
        "axis": [
            str(level) for level in sorted(fitted._smooth_levels, key=fitted._level_to_value.get)
        ]
        if isinstance(fitted, OrderedCategorical)
        else None,
        "cap_handles": term.metadata.get("centering_mode") != "mean",
    }
    if source is not None and (source.polynomial_ranges or source.select or kind in _NO_RULES):
        said = _RANGES if source.polynomial_ranges else _SHRUNK if source.select else _KIND
        return {"available": False, "reason": said.format(term=name, kind=kind), **shown}
    # The defaults are read off the fit in force, on its own basis.
    was = source_spline(fitted)
    unruled = was is not None and (
        was.select or was.polynomial_ranges or _spline_kind_name(was) in _NO_RULES
    )
    link = display_for(model, name).link
    additive = None if link in ("log", "floored_log") else _ADDS if link == "identity" else _NOT_LOG
    off = additive or (_REFIT if unruled else None)
    if off:
        defaults = {"cap": None}
        refused = dict.fromkeys(("cap", "max_step"), off.format(term=name, link=link))
    else:
        reach = rules_of(spec).reaches_interactions
        defaults, refused = _kept_defaults(model, term, fitted, stretch, reach)
    if numeric and (why := additive or _anchor_refusal(spec, source)):
        refused["anchor"] = why.format(term=name, link=link)
    if any(rule.kind == "anchor" for rule in rules_of(spec)):
        refused |= dict.fromkeys(("jump", "kink", "reach"), _ANCHORED.format(term=name))
    return {
        "available": True,
        "kinds": [
            *(_STRETCH_KINDS if stretch else ()),
            "cap",
            *(("max_step",) if stretch else ()),
            *(("anchor",) if numeric else ()),
        ],
        "refused": refused,
        **shown,
        "defaults": defaults,
        "say": _SAY,
        "python": term_block(column_of(model, name), spec),
    }


def _anchor_refusal(spec, source) -> str | None:
    """Why a numeric term takes no point anchor as its waiting changes leave ``spec``."""
    if spec._points:
        return "{term!r} has a jump or a kink, and a point anchor needs a curve without one."
    if rules_of(spec).reaches_interactions:
        return (
            "The rules of {term!r} hold with its interactions, and a point anchor holds the main "
            "effect alone; turn With interactions off first."
        )
    if source.degree == 0:
        return "{term!r} is a step curve, and a point anchor needs a continuous one."
    return None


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
    "anchor": "Select one point to anchor.",
    "flat": "Select the stretch to hold flat.",
    "found": _found_refusal(),
    "reach": "Set a rule first; this switch makes all of the term's rules hold with its interactions.",
    "copy": "Copying was blocked here; select the text in the popover and copy it.",
    "order": "The chart shows these levels out of the term's own order, so a stretch here is not "
    "one on the term; set this rule in code.",
}


# The defaults read only the fit in force. A Refit, Undo or Redo puts another model in force,
# and a refit or post-fit repair in place replaces the model's fit object (``cv._fit_in_force``);
# a hand edit changes neither. Each model keeps the defaults of its current fit object.
_DEFAULTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _kept_defaults(model, term, spec, stretch, reach):
    """``_defaults`` for the fit in force, worked out once per fit object, term and reach."""
    from superglm.editor.cv import _fit_in_force

    fit = _fit_in_force(model)
    held = _DEFAULTS.get(model)
    if held is None or held[0] is not fit:
        held = _DEFAULTS[model] = (fit, {})
    kept = held[1]
    if (term.name, stretch, reach) not in kept:
        kept[term.name, stretch, reach] = _defaults(model, term, spec, stretch, reach)
    return copy.deepcopy(kept[term.name, stretch, reach])


def _defaults(
    model, term: EditableTerm, spec, stretch: bool, reach: bool
) -> tuple[dict[str, Any], dict[str, str]]:
    """The tightest cap and step limit the fit in force meets, rounded outward, on the curve drawn.

    Each is read off the rows the library holds it with, at the term's fitted coefficients
    (``_reach``). A cap side the curve never leaves 1 on is open. A spline's step limit holds on
    each side of its jumps, as the library holds one, with ``per`` one unit of the input, shorter
    where the curve rises tenfold in one; an ordered term's is between neighbouring levels. A step
    the curve never takes is 0.01. With ``reach`` both hold with the term's interactions, as its
    rules do once its waiting changes are made, and are read on every slice those rows hold.
    Also returns the sentence for a rule the term refuses.
    """
    data: dict[str, Any] = {"cap": None}

    def held(*rules):
        made = ConstraintRules(rules)
        return made.with_interactions if reach else made

    def cap(t):
        return held(Constraint.fit.cap(*np.exp(t)))

    try:
        floor, ceiling = _reach(
            model, term.name, spec, cap, _kept_mean(model, term.name, spec, reach)
        )
    except ValueError as exc:
        refused = {"cap": _refusal(exc, cap, "a cap")}
    else:
        if max(ceiling, -floor) > _FAR:
            return data, dict.fromkeys(("cap", "max_step"), _RAN_OFF.format(term=term.name))
        sides = [None if abs(s) <= _FLAT else math.exp(s) for s in (min(floor, 0), max(ceiling, 0))]
        if sides != [None, None]:
            drawn = _drawn_bounds(model, term, Constraint.fit.cap(*sides))
            data["cap"] = [side and _outward(side, up=i == 1) for i, side in enumerate(drawn)]
        refused = {} if data["cap"] else {"cap": _FLAT_AT_ONE}
    if not stretch:
        return data, refused
    per = None if term.levels is not None else 1.0
    jumps = sorted(p.at for p in points_of(spec) if p.kind == "jump")

    def steps(t):
        step = Constraint.fit.max_step(np.expm1(t[1]), -np.expm1(t[0]), per=per)
        if not jumps:
            return held(step)
        inside = (step.within(a, b) for a, b in pairwise(jumps))
        # A jump at the top of the range leaves no stretch above it.
        above = (step.above(jumps[-1]),) if jumps[-1] < spec._hi else ()
        return held(step.below(jumps[0]), *inside, *above)

    try:
        falls, rises = _reach(model, term.name, spec, steps)
    except ValueError as exc:
        return data, {**refused, "max_step": _refusal(exc, steps, "a step limit")}
    if per is not None:
        steep = max(rises, -falls)
        per = 1.0 if steep <= math.log(10) else _outward(math.log(10) / steep, up=False)
        falls, rises = falls * per, rises * per
    up, down = math.expm1(rises) if rises > 0 else 0.01, -math.expm1(falls) if falls < 0 else 0.01
    up, down = _drawn_bounds(model, term, Constraint.fit.max_step(up, down, per=per))
    data["max_step"] = {"bounds": [_outward(up, up=True), _below_one(down)], "per": per}
    return data, refused


# The floor and ceiling, on the log scale, a rule's rows are first read at, and how far both are
# moved to tell the rows apart: a floor's bound rises with it, a ceiling's falls.
_PROBE, _NUDGE = np.log([0.5, 2.0]), 0.1


def _kept_mean(model, name: str, spec, reach: bool) -> NDArray | None:
    """Return the training basis mean (including point columns) for evaluating a relativity cap.

    Uses geometry weights: frequency counts under frequency semantics, or 1 per positive-weight
    row otherwise. A reaching spline's ``R_inv`` already centres the curve and its ordinary
    interactions, so the explicit mean is needed only for a varying slope (``SplineNumeric``)
    or a saved ``SuperGLM`` that a refit will recentre (``recentred_by_a_refit``). Returns
    ``None`` when unneeded or when training rows were released; raises on mismatched rows.
    """
    curve = not isinstance(spec, (Categorical, OrderedCategorical))
    old = not isinstance(model, LSSModelView) and recentred_by_a_refit(model)
    if not (curve and (old or (reach and spec._training_basis_mean is None))):
        return None
    users = interaction_users(model, name)
    slope = any(isinstance(model._interaction_specs[user], SplineNumeric) for user in users)
    if slope and isinstance(model, LSSModelView):
        kept = as_eager_frame(model.X_train)
        column = kept.column_array(column_of(model, name))
        weight = fitted_weights(model._fitted.fit_state, model._train).geometry_values
        return average_row(spec, *counted_rows(numbers_of(spec, column), weight))
    rows = getattr(model, "_fit_X_ref", None)
    if rows is None or not (slope or model_weight_semantics(model) == "frequency"):
        return None
    fitted, offset, guard = model._fit_weights, model._fit_offset, model._fit_geometry_guard
    if guard is None or not guard.matches(
        rows, fitted, np.zeros(len(fitted)) if offset is None else offset, own_frame=True
    ):
        raise ValueError(
            "A cap that reaches an interaction reads the averages of the rows the model was "
            "fitted on, and this model now holds other rows; refit it, or declare the cap in "
            "code and refit."
        )
    x = numbers_of(spec, as_eager_frame(rows).column_array(name))
    weight = knot_geometry_weight(given_weights(model), model_weight_semantics(model))
    return average_row(spec, *counted_rows(x, weight))


def _reach(model, name: str, spec, make, mean: NDArray | None = None) -> tuple[float, float]:
    """The least floor and the greatest ceiling, on the log scale, the fit in force meets in the
    rows of ``make(t)``, the rule with floor and ceiling ``t``, a cap read against ``mean``.

    The rows are the fit's (``_fit_rows``), ``A @ beta >= b`` with ``b`` affine in ``t``; rows that
    ``t`` does not move are another rule's. Infinite on a side no row holds.
    """
    A, b, beta = _fit_rows(model, name, spec, make(_PROBE), mean)
    slope = (_fit_rows(model, name, spec, make(_PROBE + _NUDGE), mean)[1] - b) / _NUDGE
    held = slope != 0.0
    rising = slope[held] > 0.0
    reach = _PROBE[(~rising).astype(int)] + (A[held] @ beta - b[held]) / slope[held]
    return float(np.min(reach[rising], initial=np.inf)), float(
        np.max(reach[~rising], initial=-np.inf)
    )


def _refusal(exc: ValueError, make, kind: str) -> str:
    """The library's refusal of a probe rule, which names it by ``kind`` and not its numbers."""
    said = str(exc)
    for rule in make(_PROBE):
        said = said.replace(rule.describe(), kind)
    return said[:1].upper() + said[1:]


def _fit_rows(model, name: str, spec, rules, mean=None) -> tuple[NDArray, NDArray, NDArray]:
    """The rows ``A @ beta >= b`` the fit holds term ``name`` to with ``rules`` in place of its
    rules of their kinds, a cap read against ``mean``, and ``beta``, the fit's coefficients.

    The rows are the built term's own (``_ruled``), taken to the fit's coefficients as the
    design compiler takes them: through the term's ``R_inv``, onto its points' blocks by name.
    Rules that reach add the library's rows at every corner of the term's interactions.
    """
    if isinstance(model, LSSModelView):
        parameter, label = split_key(name)
        state = model._fitted.layout.predictor(parameter)
        groups, beta = state.groups, np.asarray(model._fitted.coefficients, dtype=np.float64)
        start = state.coefficient_slice.start + int(state.intercept_index is not None)
        built = _compiled_predictor(model._fitted, parameter).compiled
        specs, interactions, design = built.specs, built.interaction_specs, state.design
    else:
        label, groups, beta, start = name, model._groups, np.asarray(model.result.beta), 0
        specs, interactions, design = model._specs, model._interaction_specs, model._dm
    found = sum(g.size for g in groups if g.feature_name == label and g.subgroup_type == "found")
    probe = _ruled(spec, rules, mean)
    rows = of_term(probe._build_monotone_constraints_raw(), label, found)
    r_inv = getattr(getattr(spec, "_basis_spline", spec), "_R_inv", None)
    rows = rows if r_inv is None else rows.compose(r_inv)
    held = [replace(g, constraints=rows if g.name == str(label) else None) for g in groups]
    if rules.reaches_interactions:
        if design is None:
            cause, remedy = without_rows(model)
            raise ValueError(_RELEASED.format(term=name, cause=cause, remedy=remedy))
        specs = {**specs, label: probe}
        attach_reaching_rows(
            specs, interactions, held, design.group_matrices, terms=[label], warn=False
        )
    A, b, _ = stack_group_constraints(held, beta.size, offset=start)
    return A, b, beta


def _ruled(spec, rules: ConstraintRules, mean: NDArray | None = None):
    """A copy of the built term ``spec`` with ``rules`` in place of its rules of their kinds,
    placed as its build places them, a cap read against the curve's training basis ``mean``."""
    probe = copy.copy(spec)
    if isinstance(spec, Categorical):
        probe._constraint_rules = rules
        return probe
    if isinstance(spec, OrderedCategorical):
        probe._spline = copy.copy(spec._basis_spline)
        if getattr(spec, "_spline_obj", None) is not None:
            probe._spline_obj = copy.copy(spec._spline_obj)
        _hold(probe._declared_basis, rules)
        with quiet_warnings():
            probe._place_basis_rules()
        return probe
    _hold(probe, rules)
    if mean is not None:
        probe._training_basis_mean = mean
    elif probe._training_basis_mean is None:
        # The fit's R_inv centres the curve by its training basis mean m (m @ R_inv = 0) and the
        # points by their means, so without ``mean`` a cap's rows read the same with m at 0.
        points = np.zeros(0) if spec._point_means is None else spec._point_means
        probe._training_basis_mean = np.append(np.zeros(spec._R_inv.shape[0]), points)
    with quiet_warnings():
        prepare_shape_rules(probe)
    return probe


def _hold(spec, rules: ConstraintRules) -> None:
    """Give a copied spline ``rules`` in place of its rules of their kinds, and their reach."""
    # An anchor bounds none of the rules' rows, and could not reach with them.
    placed = frozenset(rule.kind for rule in rules) | {"anchor"}
    kept = rules_of(spec)._split(placed)[1]._alone()
    kept = kept.with_interactions if rules.reaches_interactions else kept
    rules, kind, mode = _normalize_constraint(kept & rules)
    spec.constraint_rules, spec.constraint_kind, spec.constraint_mode = rules, kind, mode
    spec.monotone, spec.monotone_mode = kind, mode
    if getattr(spec, "_found", None) is not None:
        spec._found = spec._found._replace(rules=rules)


def _drawn_bounds(model, term: EditableTerm, rule) -> tuple[Any, Any]:
    """A cap's or a step limit's two numbers on the curve ``term`` draws."""
    return cast(tuple, as_drawn(model, term.name, rule).bounds)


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
