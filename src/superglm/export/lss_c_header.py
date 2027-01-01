"""NEON: C99 header of a fitted ``SuperLSS``, one function for each parameter (``SuperLSS.to_c``).

``lss_c_text`` shows each parameter to ``_c_parts.parts_of`` with the attributes of a ``SuperGLM``
(``_one_parameter``) and puts what ``c_header.text_of`` writes for each into one file, behind one
include guard, so that two files with a function of the same name do not compile together.
``value_lines`` is the step a ``SuperLSS`` has of its own: from the linear predictor to a
parameter that stays inside its support.

Not here: the terms (``_c_parts``), the C of curves and levels (``c_header``) and look-up tables
(``c_tables``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np

from superglm import links
from superglm._family_link import _has_arithmetic_override
from superglm.distributional.families._links import BoundedLogitLink, ZeroCloglogLink
from superglm.distributional.families.gaussian import LowerBoundedLogLink
from superglm.distributional.families.tweedie import BoundedPowerLink
from superglm.distributional.family import ParameterSupport, family_label
from superglm.distributional.offsets import sources_of
from superglm.distributional.posterior import _single_parameter
from superglm.export._c_parts import Names, parts_of
from superglm.export.c_header import (
    _MEANS,
    NAN,
    Answer,
    check,
    guarded,
    no_c_for,
    number,
    said,
    text_of,
)


def _logistic(link: Any) -> str:
    return f"{number(link.lower)} + {number(link.upper - link.lower)} / (1.0 + exp(-eta))"


def _between(value: str, lower: float, upper: float) -> str:
    """NEON: ``value`` held one float inside both walls, as the two links that use it do."""
    least, most = np.nextafter(lower, upper), np.nextafter(upper, lower)
    return f"fmin(fmax({value}, {number(least)}), {number(most)})"


_VALUES: dict[type, Callable[[Any], str]] = {
    **_MEANS,
    LowerBoundedLogLink: lambda link: f"{number(link.floor)} + exp(eta)",
    BoundedPowerLink: _logistic,
    BoundedLogitLink: lambda link: _between(_logistic(link), link.lower, link.upper),
    ZeroCloglogLink: lambda link: _between("exp(-exp(eta))", 0.0, 1.0),
}


def value_lines(link: Any, support: ParameterSupport) -> list[str]:
    """NEON: Return the C statements that turn ``eta`` into the parameter, or into ``NAN``.

    The order is that of ``model.values_or_gaps``: ``NAN`` outside the link's domain, the inverse
    link, a value rounded onto an open end other than 0 moved one float inside, ``NAN`` outside the
    support.
    """
    if type(link) not in _VALUES or _has_arithmetic_override(link):
        raise no_c_for(link)
    lines, value = [], _VALUES[type(link)](link)
    if value != "eta":
        low, high = links.declared_eta_domain(link) or (-math.inf, math.inf)
        lines.append(f"if (!(eta > {number(low)} && eta < {number(high)})) return {NAN};")
        lines.append(f"eta = {value};")
    elif support == ParameterSupport():
        return ["return eta;"]
    tests = []
    for bound, closed, way, sign in (
        (support.lower, support.lower_inclusive, math.inf, ">"),
        (support.upper, support.upper_inclusive, -math.inf, "<"),
    ):
        if bound and not closed:
            inside = np.nextafter(bound, way)
            lines.append(f"if (eta == {number(bound)}) eta = {number(inside)};")
        end = -way if bound is None else bound
        tests.append(f"eta {sign}{'=' * closed} {number(end)}")
    return [*lines, f"return {' && '.join(tests)} ? eta : {NAN};"]


def _one_parameter(fitted: Any, k: int) -> SimpleNamespace:
    """NEON: Parameter ``k`` of a fit with the attributes ``parts_of`` reads of a ``SuperGLM``."""
    state, compiled = fitted.layout.predictors[k], fitted.compiled_predictors[k].compiled
    own, first = fitted.prediction_coefficients[state.coefficient_slice], state.intercept_index
    intercept, beta = (0.0, own) if first is None else (own[0], own[1:])
    return SimpleNamespace(
        result=SimpleNamespace(intercept=intercept, beta=beta),
        _specs=compiled.specs,
        _feature_order=compiled.feature_order,
        _interaction_specs=compiled.interaction_specs,
        _interaction_order=compiled.interaction_order,
        _groups=compiled.groups,
        _dm=compiled.design,
        _prediction_plan=None,
    )


def _offset_said(template: Any) -> str:
    """NEON: What a parameter's ``offset`` argument is the sum of; empty without an offset."""
    sources = sources_of(template)
    terms = [f'"{said(source)}"' for source in sources if isinstance(source, str)]
    if len(terms) < len(sources):  # NEON: a row array, given with each prediction
        terms.append(f'offsets["{said(template.name)}"]')
    return f"{' + '.join(terms)} of predict_parameters()" if terms else ""


def lss_c_text(model: Any, within: float | None, name: str) -> str:
    """NEON: Return the C99 header string for ``SuperLSS.to_c``."""
    check(within, name)
    fitted = model._require_fitted()
    family, allocated = fitted.family, Names(name)
    title, mean = f"{said(family_label(family))} family", _single_parameter(family, "mean")
    # NEON: A mean that exists only where the other parameters allow it (``has_law``).
    tied = getattr(family, "mean_needs_law", False)
    functions = [allocated.own(parameter) for parameter in fitted.parameter_names]
    head, texts = [f"Fitted superglm model: {title}, one function for each parameter."], []
    others = set(functions)  # NEON: no two functions share a name; arguments may
    for k, (function, template) in enumerate(
        zip(functions, fitted.fit_state.predictor_templates, strict=True)
    ):
        link, column = fitted.layout.predictors[k].link, f'"{said(template.name)}"'
        told = ", which is what model.predict() returns" * (k == mean)
        head.append(f"  {function}(): {column}{told}.")
        names = Names(function, others)
        parts = parts_of(_one_parameter(fitted, k), names, _offset_said(template))
        answer = Answer(
            f"{title}, parameter {column}, {type(link).__name__}",
            f"model.predict_parameters()[{column}]",
            link,
            value_lines(link, family.parameters[k].support),
            ", except one whose parameters together form no distribution" * (tied and k == 0),
        )
        texts.append("\n" + "".join(text_of(answer, parts, within)))
        others |= names.taken - {given.name for given in parts.inputs}
    head += ["No function here returns what model.predict() does."] * (mean is None)
    if tied:
        head.append("Some rows have no distribution: their parameters do not fit together. There")
        head.append("model.predict_parameters() and model.predict() give NaN, and a function here,")
        head.append("which reads the columns of one parameter, still returns its number.")
    return guarded(name, "/* " + "\n * ".join(head) + "\n */\n", "".join(texts))
