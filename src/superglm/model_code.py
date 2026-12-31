"""A model as Python: text that, run on the rows the model was fitted on, fits it again.

The text declares what the editor's Refit with no changes fits. For a SuperGLM that is the
clone ``clone_with_replaced_features`` builds (the fitted family, penalty and level universes,
and the fitted smoothing a ``fit`` holds), fitted by the method the Refit replays
(``fit_method.traits_of(model).refit_as``), carrying over any non-default arguments from the
model's fit call (``fit_method.refit_arguments``). For a SuperLSS it is the predictors, constructor
settings and recorded fit settings that ``distributional.rebuild.replay_fit`` replays. A setting
is printed only where it differs from its default, as scikit-learn's ``print_changed_only``
prints an estimator. A column is named once: each term is one variable, and each place the fit
finds is one ``placeN`` variable, numbered in the order the text reads them. The first head line
names the data the fit reads: ``X`` and ``y``, and ``sample_weight`` and ``offset`` where the
model's fit read them. Whatever the text cannot carry is a ``#`` line after it, one sentence
each. A model never fitted is written as declared, fitted by ``fit``, or by ``fit_reml`` where
``fit`` refuses a term (a SuperLSS always).
"""

from __future__ import annotations

import builtins
import inspect
import keyword
import math
import re
from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from datetime import date, timedelta
from typing import Any

import numpy as np

import superglm
from superglm._row_arrays import label_values
from superglm.distributional.binding import _helper_names
from superglm.distributional.families.zeros import _ZeroInflated
from superglm.distributional.predictor import Predictor
from superglm.distributional.shared_noise import refuse_shared
from superglm.distributions import DISTRIBUTION_SHORTCUTS, resolve_distribution
from superglm.features._spline_runtime import period_of
from superglm.features.categorical import _BASE_POLICIES, Categorical
from superglm.features.change_point import ChangePoint
from superglm.features.constraint import ConstraintRules, declared_rules
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.grouping import LevelGrouping
from superglm.features.interaction import interaction_class
from superglm.features.ordered_categorical import OrderedCategorical, _spline_kind_name
from superglm.features.polynomial import Polynomial
from superglm.features.random_effect import RandomEffect
from superglm.features.rebuild import clone_with_replaced_features, freed_levels, pristine_basis
from superglm.features.spline import _SplineBase
from superglm.inference.information import counted_parameters
from superglm.links import resolve_link
from superglm.model import fit_method
from superglm.model.fit_state import configured_lambda2
from superglm.offset_input import OFFSET
from superglm.penalties import GroupLasso
from superglm.terms import cat, s
from superglm.terms import re as random_effect

_UNWRITTEN = "Term {term!r} is a kind the text cannot write yet; declare it by hand."
_AGAINST = (
    "The cap of {term!r} against another curve is not in this text: it reads a fitted model "
    "the text cannot hold. Add against= by hand."
)
_BASE_NAMED = (
    "The base of {term!r} is its level named {base!r}, which base= reads as a rule, so the text "
    "leaves the base to the default rule: predictions can differ where a rule, a penalty or new "
    "levels read it. Rename the level to keep it as the base."
)
_BOUNDED = (
    "The model was fitted with truncated or censored rows, which the text leaves out: give its "
    "fit call the same truncation= and censored=."
)
_ROW_OFFSET = (
    "The offset of {name} holds row values, which this script cannot write: add them to its "
    "declaration as sg.offset(...), or as offset= where a family helper is used."
)
_DETECTED = (
    "The model finds its terms in the rows when it is fitted (splines=), so this text declares "
    "none. Fit the model first, then call to_python()."
)
_POINTS_DROPPED = (
    "The jump or kink of {term!r} is not in this text: a declared spline with shaped ranges "
    "takes none. Declare the point, then add the ranges with sg.Structure.apply, to keep both."
)
_HAND_EDITS = (
    "Hand edits to {terms} are not in this text: they change the fitted curves, not the "
    "declaration. Save the edited model to keep them."
)
_CALL_UNKNOWN = (
    "This saved model does not record the arguments of its fit call, so the call below uses the "
    "defaults. Pass any non-default fit arguments by hand."
)
_COUNTED = (
    "This model's AIC counts {df:.4g} df for values estimated on the data and written below as "
    "fixed inputs (smoothing, a family size or power, or terms held in the offset). Running "
    "this script on the same data reproduces the fit with a lower AIC."
)
_UPDATED = (
    "This model was updated with update(): running fit_reml() on the rows kept places fresh "
    "knots wherever knots= was not given explicitly, and does not replay any last=, half_life= "
    "or replace= arguments from past updates."
)
_SEARCHED = (
    "This model's standard errors allow for selecting the smoothing with cluster=. This script "
    "fixes the smoothing parameters instead, so running it reproduces the fitted curves but not "
    "their standard errors, which usually come out smaller."
)
# Names the text itself uses, which a term's variable must not take.
_TAKEN = frozenset({"sg", "pd", "model", "y", "sample_weight", "offset", "family"})
_GLM_SETTINGS = (
    "active_set direct_solve discrete n_bins tol max_iter convergence retain_fit_state "
    "separation group_pricing weight_semantics cluster horizon"
).split()


class _Code(str):
    """Python, printed as it stands."""

    __repr__ = str.__str__


class _UnwrittenError(Exception):
    """A value the text has no form for."""


def python_text(
    model,
    *,
    reads: tuple[bool, bool] | None = None,
    edited: Sequence[str] = (),
    head: Sequence[str] = (),
) -> str:
    """``model`` as Python, with ``head`` among its head lines.

    ``reads`` says whether its fit reads ``sample_weight`` and ``offset``, as the model's own fit
    did when it is not given. ``edited`` names hand-edited terms beyond those the model records.
    """
    text = _Text({found.point: found.position for found in model.change_points})
    lss = hasattr(model, "_predictors")
    weighted, offset = reads or _reads(model)
    data = {"sample_weight": weighted, "offset": offset and not lss}
    data = {name: _Code(name) for name, given in data.items() if given}
    if lss:
        saved = () if model._model is None else model._hand_edited_terms
    else:
        saved = (getattr(model, "_editor_edits", None) or {}).get("terms", ())
    if edited := list(dict.fromkeys([*saved, *edited])):
        head = [_HAND_EDITS.format(terms=", ".join(map(repr, edited))), *head]
    lines, fit = (_lss if lss else _glm)(model, text, data)
    rows = ["X", "y", *data]
    said = f"{', '.join(rows[:-1])} and {rows[-1]}"
    return "\n".join(
        [
            f"# {said} hold the data the model is fitted on.",
            *(f"# {line}" for line in [*head, *text.head]),
            *text.imports,
            "import superglm as sg",
            "",
            *text.preamble(),
            *lines,
            "",
            fit,
            "",
        ]
    )


def term_block(column: Hashable, spec) -> str:
    """The lines declaring ``spec`` on ``column``: its places, then its variable."""
    text = _Text()
    lines, _ = text.declare([("", {column: spec})])
    return "\n".join(
        [*(f"# {line}" for line in text.head), *text.imports, *text.preamble(), *lines]
    )


def _reads(model) -> tuple[bool, bool]:
    """Whether the fit of ``model`` read weights, rows weighted 0 included, and an offset."""
    if hasattr(model, "_predictors"):
        if model._model is None:
            return False, False
        weights = model._model.fit_state.weight_provenance
        return not weights.all_unit or weights.dropped_count > 0, False
    # A Refit reads the retained inputs; the fit's own record only once its rows are released.
    retained = model._fit_X_ref is not None
    weighted = model._fit_sample_weight_ref is not None if retained else model._fit_used_weights
    offset = model._fit_offset_ref is not None if retained else model._fit_used_offset
    # A smooth of the offset reads one even before the model is fitted.
    return weighted, offset or OFFSET in model._specs


def _reml_only(spec) -> bool:
    """Whether ``fit`` refuses ``spec``: a random effect, a factor smooth, a lambda policy."""
    smooth = spec._basis_spline if isinstance(spec, OrderedCategorical) else spec
    policy = getattr(smooth, "_lambda_policy", None)
    return isinstance(spec, RandomEffect | FactorSmooth) or policy is not None


def _compared(terms: Sequence[tuple[str, Any, Any]]) -> bool | _Code:
    """Return the ``compare_free_levels`` argument reproduced from ``terms``.

    Each entry of ``terms`` is ``(code, spec, free_spec)``. Returns the freed
    ordered term's variable code when only one of several ordered terms was
    freed, and ``True`` otherwise.
    """
    ordered = [(code, free) for code, spec, free in terms if isinstance(spec, OrderedCategorical)]
    freed = [code for code, free in ordered if isinstance(free, Categorical)]
    return _Code(freed[0]) if len(freed) == 1 < len(ordered) else True


def _glm(model, text: _Text, data: dict[str, _Code]) -> tuple[list[str], str]:
    method = fit_method.traits_of(model).refit_as
    declared = [*model._specs.values(), *model._interaction_specs.values()]
    if fit_method.method_of(model) is None and any(map(_reml_only, declared)):
        method = "fit_reml"
    # A fitted model's refit by fit holds its smoothing under the keys the clone accepts.
    held = method == "fit" and fit_method.method_of(model) is not None
    clone = clone_with_replaced_features(model, {}, smoothing_resolved=held)
    lines, (variables,) = text.declare([("", clone._specs)])
    pairs = [(name, clone._interaction_specs[name]) for name in clone._interaction_order]
    pairs += [(getattr(x, "name", x), x) for x in clone._pending_interactions]
    terms = [*variables.values(), *text.interactions(pairs, clone._specs, variables)]
    given = clone._config.constructor_kwargs()
    if model._splines is not None and not clone._specs:
        text.head.append(_DETECTED)
    settings: dict[str, Any] = {key: given[key] for key in _GLM_SETTINGS}
    family = resolve_distribution(given["family"])
    named = [name for name, kind in DISTRIBUTION_SHORTCUTS.items() if type(family) is kind]
    settings["family"] = named[0] if named else family
    link = resolve_link(given["link"], family)
    if text.lit(link) != text.lit(resolve_link(None, family)):
        settings["link"] = link
    penalty = given["penalty"]
    if type(penalty) is GroupLasso and penalty.flavor is None and penalty.features is None:
        settings["selection_penalty"] = penalty.lambda1 or None  # 0.0 selects nothing too
    else:
        settings["penalty"] = penalty
    if method == "fit":  # a fit_reml refit searches its smoothing again
        settings["spline_penalty"] = configured_lambda2(clone)
    settings["terms"] = _Code(f"[{', '.join(terms)}]")
    lines += ["", _wrapped("model = sg.SuperGLM", text.arguments(superglm.SuperGLM, **settings))]
    arguments = fit_method.refit_arguments(model)
    if fit_method.arguments_unrecorded(model):
        text.head.append(_CALL_UNKNOWN)
    if model._result is not None:
        counted = counted_parameters(model)
        shares = counted.smoothing  # A ``fit_reml`` script re-searches all but carried holds.
        if method != "fit":
            shares = fit_method.carried_estimates(model).get("smoothing")
        df = math.fsum((shares or {}).values()) + (counted.held or 0.0)
        df += len([name for name in counted.family if name != "dispersion"])
        if df > 0.005:
            text.head.append(_COUNTED.format(df=df))
        if held and model._reml_result is not None and model._shared_noise is not None:
            text.head.append(_SEARCHED)
        if getattr(model, "_squeezed_rows", None) is not None:
            text.head.append(_UPDATED)
    if (beside := model.free_levels_model_) is not None:
        written = [(name, model._specs[c], beside._specs[c]) for c, name in variables.items()]
        arguments["compare_free_levels"] = _compared(written)
    fit = getattr(superglm.SuperGLM, method)
    return lines, text.call(f"model.{method}", fit, "X", "y", **data, **arguments)


def _lss(model, text: _Text, data: dict[str, _Code]) -> tuple[list[str], str]:
    refuse_shared(model, "to_python()")
    settings: dict[str, Any] = dict(model._fit_settings or {"method": "fit_reml"})
    method = settings.pop("method")
    state = None if model._model is None else model._model.fit_state
    if state is not None and (state.truncated_row_count or state.censored_row_count):
        text.head.append(_BOUNDED)
    family, predictors = model._family, model.predictors
    lines, variables = text.declare([(p.name, p.features) for p in predictors])
    built = {
        "weight_semantics": model._weight_contract.semantics,
        "discrete": model._discrete,
        "n_bins": model._n_bins_config(),
        "separation": model._separation,
        "coefficient_curvature": model._coefficient_curvature,
    }
    helpers, helped = _helper_names(family), False
    bound: list[str] = []
    keywords: dict[str, str] = {}
    for p, mine in zip(predictors, variables, strict=True):
        if p == Predictor(p.name, {}):
            continue  # Omitted parameters default to an intercept-only predictor.
        pairs = [(name, p.interaction_specs[name]) for name in p.interaction_order]
        pairs += [(pair, pair) for pair in p.interactions]
        terms = [*mine.values(), *text.interactions(pairs, p.features, mine)]
        sources = p.offset or ()
        if any(not isinstance(source, str) for source in sources):
            text.head.append(_ROW_OFFSET.format(name=p.name))
        columns = [source for source in sources if isinstance(source, str)]
        offset = None if not columns else columns[0] if len(columns) == 1 else columns
        if p.intercept and p.link is None and p.name not in built:
            if offset is not None:
                terms.append(f"sg.offset({text.lit(offset)})")
            keywords[p.name] = f"[{', '.join(terms)}]"
            continue
        options = {"intercept": p.intercept, "link": p.link, "offset": offset}
        helper = helpers.get(p.name)  # a parameter without a helper is bound by its name
        if helper is None:
            given = ["family", text.lit(p.name), *terms]
            call = text.call("sg.bind_predictor", superglm.bind_predictor, *given, **options)
        else:
            call = text.call(f"family.{helper}", getattr(family, helper), *terms, **options)
        helped = True
        if p.name in built:  # Passing this parameter as a keyword would shadow the SuperLSS option.
            bound.append(call)
        else:
            keywords[p.name] = call
    if not bound and not keywords:  # SuperLSS requires at least one declared parameter.
        first = predictors[0].name
        if helped := first in built:
            bound.append(f"sg.bind_predictor(family, {text.lit(first)})")
        else:
            keywords[first] = "[]"
    if (beside := model.free_levels_model_) is not None:
        written = []
        for p, q, mine in zip(predictors, beside.predictors, variables, strict=True):
            owner = f"sg.bind_predictor(family, {text.lit(p.name)})"
            owner = f"family.{helpers[p.name]}" if p.name in helpers else owner
            written += [(f"({owner}, {x})", p.features[c], q.features[c]) for c, x in mine.items()]
        settings["compare_free_levels"] = _compared(written)
    named = helped or isinstance(settings.get("compare_free_levels"), _Code)
    given = ["family" if named else text.object(family), *bound]
    given += [f"{name}={code}" for name, code in keywords.items()]
    lss = _wrapped("model = sg.SuperLSS", [*given, *text.arguments(superglm.SuperLSS, **built)])
    if named:
        lines.insert(0, f"family = {text.object(family)}")
    lines = [*lines, "", lss] if lines else [lss]
    fit = getattr(superglm.SuperLSS, method)
    return lines, text.call(f"model.{method}", fit, "X", "y", **data, **settings)


class _Text:
    """One printing: the places, named in the order the text reads them, and the head lines."""

    def __init__(self, positions: Mapping[ChangePoint, Any] | None = None) -> None:
        self.positions = positions or {}
        self.places: dict[ChangePoint, str] = {}
        self.place_lines: list[str] = []
        self.head: list[str] = []
        self.ruled = False
        self.imports: list[str] = []
        self.unnamed = 0

    def preamble(self) -> list[str]:
        """``C`` where a rule is printed, then the places, then a blank line."""
        lines = [*(["C = sg.Constraint.fit"] if self.ruled else []), *self.place_lines]
        return [*lines, ""] if lines else []

    def declare(
        self, predictors: Sequence[tuple[str, Mapping[Hashable, Any]]]
    ) -> tuple[list[str], list[dict[Hashable, str]]]:
        """One variable per term of each ``(name, specs)``, and each predictor's variables.

        A term declared alike in two predictors is one variable; a column declared two ways
        gets the predictor's name as a suffix.
        """
        written = [
            (name, column, expression)
            for name, specs in predictors
            for column, expression in self._terms(specs)
        ]
        ways = Counter(column for column, _ in {(c, e) for _, c, e in written})
        lines, named, variables = [], {}, {name: {} for name, _ in predictors}
        for name, column, expression in written:
            if (column, expression) not in named:
                suffix = f"_{name}" if ways[column] > 1 else ""
                named[column, expression] = self._variable(column, suffix, set(named.values()))
                lines.append(f"{named[column, expression]} = {expression}")
            variables[name][column] = named[column, expression]
        return lines, list(variables.values())

    def _terms(self, specs: Mapping[Hashable, Any]):
        for column, spec in specs.items():
            expression = self._attempt(column, lambda: self.term(column, spec))
            if expression is not None:
                yield column, expression

    def _attempt(self, term: Hashable, write: Callable[[], str]) -> str | None:
        try:
            return write()
        except _UnwrittenError:
            self.head.append(_UNWRITTEN.format(term=term))
            return None

    def _variable(self, column: Hashable, suffix: str, taken: set[str]) -> str:
        """A variable named from ``column``: CamelCase split at its capitals and lowered."""
        name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(column)).lower()
        if column == OFFSET:
            name = "offset_smooth"
        elif not name.isidentifier():
            self.unnamed += 1
            name = f"term_{self.unnamed}"
        name += suffix
        clash = keyword.iskeyword(name) or hasattr(builtins, name) or name in _TAKEN
        if clash or re.fullmatch(r"place\d+", name):
            name += "_term"
        found, count = name, 1
        while found in taken:
            count += 1
            found = f"{name}_{count}"
        return found

    def term(self, column: Hashable, spec) -> str:
        """The declaration of ``spec`` on ``column``, as one expression."""
        col = "sg.OFFSET" if column == OFFSET else self.lit(column)
        ruled = {"constraint": self.rules(spec, column)}
        if isinstance(spec, Categorical):
            pinned = spec._pinned_base  # the level bind_levels chose
            base = spec.base if pinned is None else pinned
            base = self._base(column, base, spec._base_is_level or pinned is not None)
            settings = {"base": base, "levels": _declared(spec), "unseen": spec.unseen}
            settings |= {"grouping": spec._grouping, "missing": spec.missing}
            return self.call("sg.cat", cat, col, **settings, **ruled)
        if isinstance(spec, OrderedCategorical):
            return f"sg.term({col}, {self._ordered(column, spec, ruled)})"
        if isinstance(spec, RandomEffect):
            return self.build("sg.re", random_effect, spec, col, levels=_declared(spec))
        if not isinstance(spec, _SplineBase):
            return f"sg.term({col}, {self.object(spec, **ruled)})"
        settings = {**_spline(spec), **ruled}
        points = getattr(spec, "_points", ())
        said = "".join(f".{point.kind}(at={self.lit(point.at)})" for point in points)
        if column == OFFSET and settings["select"] and not points:
            settings.pop("select")  # offset_smooth always selects
            return self.call("sg.offset_smooth", superglm.Spline, **settings)
        if ranges := settings.pop("polynomial_ranges"):
            if points:
                self.head.append(_POINTS_DROPPED.format(term=column))
            spline = self.call("sg.Spline", superglm.Spline, **settings, polynomial_ranges=ranges)
            return f"sg.term({col}, {spline})"
        return self.call("sg.s", s, col, **settings) + said

    def _base(self, column: Hashable, base: Any, named: bool) -> Any:
        """``base`` as ``base=`` takes it; a level ``named`` like a rule is left to the default."""
        if named and base in _BASE_POLICIES:
            self.head.append(_BASE_NAMED.format(term=column, base=base))
            return "most_exposed"
        return base

    def _ordered(self, column: Hashable, spec: OrderedCategorical, ruled: dict[str, Any]) -> str:
        basis = pristine_basis(spec)
        if isinstance(basis, _SplineBase):
            # A smoothing a search resolved is held by the clone on the basis in force.
            policy = spec._basis_spline._lambda_policy
            settings = {**_spline(basis), "lambda_policy": policy, **ruled}
            basis = _Code(self.call("sg.Spline", superglm.Spline, **settings))
        else:
            basis = _Code(self.object(basis, **ruled))
        # Grouped levels are keyed by their text.
        values = spec._original_level_to_value or spec._level_to_value
        values = {str(level): value for level, value in values.items()}
        levels = {level: values[str(level)] for level in spec._declared_smooth_levels}
        by_order = spec._spaced_by_order and not freed_levels(spec)
        if period_of(spec) is not None:  # order= counts 1..n along the current cut
            by_order &= list(levels.values()) == [*range(1, len(levels) + 1)]
        settings = {
            "order": list(levels) if by_order else None,
            "values": None if by_order else levels,
            "base": self._base(column, spec.base, spec._base_is_level),
            "specials": spec._special_raw or None,
            "grouping": spec._grouping,
            "basis": basis,
            "missing": spec.missing,
        }
        return self.call("sg.OrderedCategorical", OrderedCategorical, **settings)

    def interactions(
        self, pairs: Sequence[tuple[str, Any]], specs: Mapping, variables: Mapping
    ) -> list[str]:
        """Each interaction as ``sg.interaction`` of its terms' variables, where that builds it."""
        written = [
            self._attempt(name, lambda: self._interaction(name, spec, specs, variables))
            for name, spec in pairs
        ]
        return [line for line in written if line is not None]

    def _interaction(self, name: str, spec, specs: Mapping, variables: Mapping) -> str:
        if isinstance(spec, FactorSmooth):
            declared = self.object(spec, levels=_declared(spec))
            renamed = None if name == spec.name else name
            return self.call("sg.interaction", superglm.interaction, declared, name=renamed)
        parents = spec if isinstance(spec, tuple) else spec.parent_names
        if any(parent not in variables for parent in parents):
            raise _UnwrittenError(name)  # a term the text could not write
        if isinstance(spec, tuple):  # an interactions= pair, of the class its kinds pick
            return f"sg.interaction({variables[spec[0]]}, {variables[spec[1]]})"
        ruled = self.rules(spec, name)
        kind, swapped = interaction_class(*(specs[parent] for parent in parents))
        options = getattr(spec, "_n_knots", None) or getattr(spec, "_decompose", False)
        default = ":".join(map(str, parents))
        named = {"name": None if name == default else name, "constraint": ruled}
        if kind is not type(spec) or swapped or options:
            declared = self.object(spec, constraint=ruled)
            return self.call("sg.interaction", superglm.interaction, declared, name=named["name"])
        stretch = getattr(spec, "_stretch", (None, None))
        terms = [
            self._stretch(variables[p], ends) for p, ends in zip(parents, stretch, strict=True)
        ]
        return self.call("sg.interaction", superglm.interaction, *terms, **named)

    def _stretch(self, variable: str, ends) -> str:
        """``variable``, or its stretch from ``ends``, as ``interaction`` takes it."""
        if ends is None:
            return variable
        lo, hi = ends
        if lo is None:
            return f"{variable}.below({self.lit(hi)})"
        if hi is None:
            return f"{variable}.above({self.lit(lo)})"
        return f"{variable}.within({self.lit(lo)}, {self.lit(hi)})"

    def rules(self, spec, term: Hashable) -> _Code | None:
        """``spec``'s rules as ``C`` calls, or None; a cap against another curve is left out."""
        rules = declared_rules(spec)
        kept = tuple(rule for rule in rules.rules if rule.against is None)
        if len(kept) < len(rules.rules):
            self.head.append(_AGAINST.format(term=term))
        if not kept:
            return None
        self.ruled = True
        code = {x: _Code(self.place(x)) for rule in kept for x in rule.change_points}
        placed = ConstraintRules(kept).at(code).rules
        return _Code(
            " & ".join(f"C.{r.describe()}" if r.mode == "fit" else f"sg.{r!r}" for r in placed)
        )

    def place(self, x: ChangePoint) -> str:
        """The variable of the place ``x``, declared where the text first reads it."""
        if x not in self.places:
            name = self.places[x] = f"place{len(self.places) + 1}"
            within = "" if x.within is None else f"within={self.lit(x.within)}"
            at = self.positions.get(x)
            at = at if at is None or isinstance(at, str) else f"{float(at):.4g}"
            said = "" if at is None else f"  # the last fit put it at {at}"
            self.place_lines.append(f"{name} = sg.change_point({within}){said}")
        return self.places[x]

    def lit(self, x: Any) -> str:
        """``x`` as Python source: numbers and texts as Python writes them, objects as calls."""
        if isinstance(x, _Code):
            return x
        if isinstance(x, np.ndarray | np.generic):
            x = label_values(x).tolist()
        if isinstance(x, date | timedelta):
            self.imports = ["import pandas as pd"]
            kind = "Timedelta" if isinstance(x, timedelta) else "Timestamp"
            return f"pd.{kind}({str(x)!r})" + ".date()" * (type(x) is date)
        if x is None or isinstance(x, bool | int | float | str):
            return repr(x)
        if isinstance(x, ChangePoint):
            return self.place(x)
        if isinstance(x, Mapping):
            return "{" + ", ".join(f"{self.lit(k)}: {self.lit(v)}" for k, v in x.items()) + "}"
        if isinstance(x, list):
            return f"[{', '.join(map(self.lit, x))}]"
        if isinstance(x, tuple):
            return f"({', '.join(map(self.lit, x))}{',' * (len(x) == 1)})"
        if isinstance(x, set | frozenset):
            return self.lit(sorted(x, key=str))
        if isinstance(x, LevelGrouping):
            levels, held = x.all_original_levels, x.group_to_originals
            groups = {label: members for label, members in held.items() if members != [label]}
            return self.call(
                "sg.collapse_levels",
                superglm.collapse_levels,
                self.lit(levels),
                groups=groups,
                order=levels,
            )
        if isinstance(x, _SplineBase):
            return self.call("sg.Spline", superglm.Spline, **_spline(x))
        return self.object(x)

    def object(self, x: Any, **known: Any) -> str:
        """``x`` as a call of its public class."""
        if isinstance(x, _ZeroInflated):
            return f"sg.{x!r}"
        kind = type(x)
        if getattr(superglm, kind.__name__, None) is not kind:
            raise _UnwrittenError(kind.__name__)
        if isinstance(x, Polynomial):  # degree= is short for the powers 1 to degree
            whole = x.powers == tuple(range(1, x.degree + 1))
            known |= {"powers": None} if whole else {"degree": None}
        return self.build(f"sg.{kind.__name__}", kind, x, **known)

    def build(self, callee: str, function: Any, x: Any, *given: str, **known: Any) -> str:
        """A call of ``function`` that declares ``x``.

        After the arguments ``given``, each keyword is read from ``known``, else from ``x``'s
        attribute of that name, bare or with a leading underscore.
        """
        settings = {}
        for p in list(inspect.signature(function).parameters.values())[len(given) :]:
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            held = [getattr(x, a) for a in (p.name, f"_{p.name}") if hasattr(x, a)]
            if p.name not in known and not held:
                raise _UnwrittenError(p.name)
            settings[p.name] = known[p.name] if p.name in known else held[0]
        return self.call(callee, function, *given, **settings)

    def call(self, callee: str, function: Any, *given: str, **settings: Any) -> str:
        """A call of ``callee`` on one line; see ``arguments``."""
        return f"{callee}({', '.join(self.arguments(function, *given, **settings))})"

    def arguments(self, function: Any, *given: str, **settings: Any) -> list[str]:
        """``given``, then each setting ``function`` does not take by default."""
        default = inspect.signature(function).parameters
        changed = [(k, x) for k, x in settings.items() if _changed(x, default[k].default)]
        return [*given, *(f"{k}={self.lit(x)}" for k, x in changed)]


def _wrapped(call: str, arguments: list[str]) -> str:
    return f"{call}(\n" + "".join(f"    {argument},\n" for argument in arguments) + ")"


def _changed(value: Any, default: Any) -> bool:
    if default is inspect.Parameter.empty or isinstance(value, np.ndarray):
        return True
    return bool(value != default)


def _declared(spec) -> list | None:
    """The level universe a term declared or ``bind_levels`` bound; None where its rows give it."""
    return spec._declared_levels if spec._level_source in ("declared", "full-frame") else None


def _spline(spline) -> dict[str, Any]:
    """The settings of ``Spline`` that declare ``spline``, less its rules."""
    orders, knots = spline._m_orders, spline._named_knots
    if spline._explicit_knots is not None:
        knots = spline._explicit_knots.tolist()
    same = "degree knot_strategy penalty select discrete n_bins extrapolation knot_alpha missing"
    boundary, kind = spline._explicit_boundary, _spline_kind_name(spline)
    if spline.period is not None:  # period= implies kind='cr' and default boundary (0, period)
        kind, boundary = None, None if boundary == (0.0, spline.period) else boundary
    return {
        "period": spline.period,
        "kind": kind,
        **({"n_knots": spline.n_knots} if knots is None else {"knots": knots}),
        **{key: getattr(spline, key) for key in same.split()},
        "boundary": boundary,
        "m": orders[0] if len(orders) == 1 else orders,
        "lambda_policy": spline._lambda_policy,
        "polynomial_ranges": list(spline.polynomial_ranges) or None,
    }
