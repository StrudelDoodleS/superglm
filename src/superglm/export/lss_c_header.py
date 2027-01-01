"""NEON: C99 header of a fitted ``SuperLSS``, one function for each parameter (``SuperLSS.to_c``).

``parameters_text`` shows each parameter to ``_c_parts.parts_of`` with the attributes of a
``SuperGLM`` (``_as_glm``) and joins what ``c_header.text_of`` writes for each under one head;
``c_header.c_text`` makes a file of it.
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

from superglm.distributional.families._links import BoundedLogitLink, ZeroCloglogLink
from superglm.distributional.families.gaussian import LowerBoundedLogLink
from superglm.distributional.families.tweedie import BoundedPowerLink
from superglm.distributional.family import ParameterSupport, family_label
from superglm.distributional.offsets import sources_of
from superglm.distributional.posterior import _single_parameter
from superglm.export._c_parts import Answer, Names, parts_of
from superglm.export.c_header import _MEANS, NAN, inverse_of, number, said, text_of


def _logistic(link: Any) -> str:
    return f"{number(link.lower)} + {number(link.upper - link.lower)} / (1.0 + exp(-eta))"


def _between(value: str, lower: float, upper: float) -> str:
    """NEON: ``value`` held one float inside both walls, as the two links that use it do."""
    least, most = math.nextafter(lower, upper), math.nextafter(upper, lower)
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
    lines, value = inverse_of(link, _VALUES, (-math.inf, math.inf))
    if value != "eta":
        lines.append(f"eta = {value};")
    elif support == ParameterSupport():
        return [*lines, "return eta;"]
    tests = []
    for bound, closed, way, sign in (
        (support.lower, support.lower_inclusive, math.inf, ">"),
        (support.upper, support.upper_inclusive, -math.inf, "<"),
    ):
        if bound and not closed:
            lines.append(f"if (eta == {number(bound)}) eta = {number(math.nextafter(bound, way))};")
        tests.append(f"eta {sign}{'=' * closed} {number(-way if bound is None else bound)}")
    return [*lines, f"return {' && '.join(tests)} ? eta : {NAN};"]


def _as_glm(fitted: Any, k: int) -> SimpleNamespace:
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
    # NEON: a row array, given with each prediction
    terms += [f'offsets["{said(template.name)}"]'] * (len(terms) < len(sources))
    return f"{' + '.join(terms)} of predict_parameters()" if terms else ""


def parameters_text(model: Any, within: float | None, name: str) -> str:
    """NEON: The head of a fitted ``SuperLSS`` and the scorer of each parameter, for ``c_text``."""
    fitted = model._require_fitted()
    family, allocated = fitted.family, Names(name)
    title, mean = f"{said(family_label(family))} family", _single_parameter(family, "mean")
    # NEON: A mean that exists only where the other parameters allow it (``has_law``).
    tied = getattr(family, "mean_needs_law", False)
    functions = [allocated.own(parameter) for parameter in fitted.parameter_names]
    head, texts = [f"Fitted superglm model: {title}, one function for each parameter."], []
    others = set(functions)  # NEON: no two functions share a name; arguments may
    for k, template in enumerate(fitted.fit_state.predictor_templates):
        link, column = fitted.layout.predictors[k].link, f'"{said(template.name)}"'
        told = ", which is what model.predict() returns" * (k == mean)
        head.append(f"  {functions[k]}(): {column}{told}.")
        parts = parts_of(_as_glm(fitted, k), Names(functions[k], others), _offset_said(template))
        answer = Answer(
            f"{title}, parameter {column}, {type(link).__name__}",
            f"model.predict_parameters()[{column}]",
            link,
            value_lines(link, family.parameters[k].support),
            ", except one whose parameters together form no distribution" * (tied and k == 0),
        )
        texts.append("\n" + text_of(answer, parts, within))
        others |= parts.names.taken - {given.name for given in parts.inputs}
    head += ["No function here returns what model.predict() does."] * (mean is None)
    if tied:
        head.append("Some rows have no distribution: their parameters do not fit together. There")
        head.append("model.predict_parameters() and model.predict() give NaN, and a function here,")
        head.append("which reads the columns of one parameter, still returns its number.")
    return "/* " + "\n * ".join(head) + "\n */\n" + "".join(texts)
