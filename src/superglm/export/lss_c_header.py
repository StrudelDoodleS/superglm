"""C99 header exporter for single-row scoring of a fitted ``SuperLSS`` (``SuperLSS.to_c``).

``parameters_text`` adapts each fitted predictor into the attributes ``_c_parts.parts_of`` reads
from a ``SuperGLM`` and emits one scoring function per parameter via ``c_header.text_of`` under
a file-level summary comment, for ``c_header.c_text`` to wrap behind one include guard.
``value_lines`` emits the C statements that map a linear predictor through its inverse link and
enforce its parameter support.

Not here: term extraction (``_c_parts``), shared C formatting and ``SuperGLM`` export
(``c_header``), and whole-number look-up tables for ``within=`` (``c_tables``).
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
    """Return a C expression clamping ``value`` one float strictly inside ``(lower, upper)``."""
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
    """Return C statements that map ``eta`` through ``link`` into ``support``, or return ``NAN``.

    Follows ``model.values_or_gaps``: return ``NAN`` outside the link's ``eta`` domain, apply
    the inverse link, move a value that rounded onto a non-zero open support endpoint one float
    inside, and return ``NAN`` outside ``support`` (including overflow and underflow).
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
    """Return a ``SuperGLM``-like adapter exposing predictor ``k`` for ``_c_parts.parts_of``."""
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
    """Return the header description of a predictor's ``offset`` sum, or ``""`` without one."""
    sources = sources_of(template)
    terms = [f'"{said(source)}"' for source in sources if isinstance(source, str)]
    # Any array offset source is supplied as one combined entry in predict_parameters(offsets=).
    terms += [f'offsets["{said(template.name)}"]'] * (len(terms) < len(sources))
    return f"{' + '.join(terms)} of predict_parameters()" if terms else ""


def parameters_text(model: Any, within: float | None, name: str) -> str:
    """Return the file-level summary comment and C scorers for every parameter of ``model``.

    Intended as the ``write`` callback for ``c_header.c_text``. Names are allocated across all
    parameters so no two functions, helpers or ``enum`` constants collide in the combined header.
    """
    fitted = model._require_fitted()
    family, allocated = fitted.family, Names(name)
    title, mean = f"{said(family_label(family))} family", _single_parameter(family, "mean")
    # True when the mean exists only on rows whose parameters jointly satisfy family.has_law().
    tied = getattr(family, "mean_needs_law", False)
    functions = [allocated.own(parameter) for parameter in fitted.parameter_names]
    head, texts = [f"Fitted superglm model: {title}, one function for each parameter."], []
    others = set(functions)  # Reserve function, helper and enum names; arguments may repeat.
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
    head.append(
        "No function here returns what model.predict() does."
        if mean is None
        else "model.predict() is NaN on every row where any function here is."
    )
    if tied:
        head.append("Some rows have no distribution: their parameters do not fit together. There")
        head.append("model.predict() and the mean in model.predict_parameters() are NaN. The")
        head.append("functions here each read the columns of one parameter, and return its number.")
    return "/* " + "\n * ".join(head) + "\n */\n" + "".join(texts)
