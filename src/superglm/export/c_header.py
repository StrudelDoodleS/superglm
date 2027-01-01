"""C99 header exporter for single-row scoring of a fitted ``SuperGLM`` (``SuperGLM.to_c``).

``c_text`` validates ``name`` and ``within`` and wraps the emitted scorers behind one include
guard. ``text_of`` writes one scorer, as piecewise-cubic C or via ``c_tables.fixed_text``, from
``_c_parts.parts_of`` and an ``Answer``, allowing ``lss_c_header`` to emit each parameter of a
``SuperLSS`` through the same path. Both routes share ``inverse_of``, ``whole_text``,
``reading``, ``function``, ``table``, ``number`` and ``said``. Text derived from user data
reaches the header only through ``said`` and ``_c_parts.Names``.

Not here: whole-number look-up tables for ``within=`` (``c_tables``) and per-parameter
``SuperLSS`` export (``lss_c_header``).

Method: floating-point constants use Python's shortest round-trip decimal representation (at
most 17 significant digits), reading back to the identical binary64 value (Goldberg 1991,
*ACM Comput. Surv.* 23(1)).
"""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Callable, Sequence
from numbers import Real
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm import links
from superglm._family_link import _has_arithmetic_override, pair_of, working_mean_band
from superglm.export._c_parts import Answer, Input, Names, Part, Parts, is_free, parts_of, refuse
from superglm.export._ppform import _EXACTNESS_TOLERANCE


def number(value: float) -> str:
    """Format ``value`` as a C ``double`` literal that reads back as the same float64."""
    value = float(value)
    if math.isfinite(value):
        return repr(value)
    # C has the two as float, and some compilers warn where one turns to double unsaid.
    return "(double)NAN" if math.isnan(value) else f"{'-' if value < 0 else ''}(double)INFINITY"


NAN = number(math.nan)


def said(value: Any) -> str:
    """Sanitise ``value`` into single-line plain ASCII safe inside a C block comment.

    Replaces non-printable or non-ASCII characters, comment delimiters (``/*``, ``*/``), trigraph
    starts (``??``) and backslashes with ``<U+XXXX>`` escapes.
    """
    return re.sub(
        r"[^ -~]|\*(?=/)|/(?=\*)|\?(?=\?)|\\", lambda at: f"<U+{ord(at[0]):04X}>", str(value)
    )


_PI = "3.141592653589793"
_MEANS: dict[type, Callable[[Any], str]] = {
    links.IdentityLink: lambda link: "eta",
    links.LogLink: lambda link: "exp(eta)",
    links.LogitLink: lambda link: "1.0 / (1.0 + exp(-eta))",
    links.ProbitLink: lambda link: "0.5 * erfc(-eta * 0.7071067811865476)",
    links.CloglogLink: lambda link: "-expm1(-exp(eta))",
    links.CauchitLink: lambda link: (
        f"eta < -1.0 ? atan(-1.0 / eta) / {_PI} : eta > 1.0 ? 1.0 - atan(1.0 / eta) / {_PI} "
        f": 0.5 + atan(eta) / {_PI}"
    ),
    links.InverseLink: lambda link: "1.0 / eta",
    links.InverseSquaredLink: lambda link: "1.0 / sqrt(eta)",
    links.SqrtLink: lambda link: "eta * eta",
    links.PowerLink: lambda link: (
        "eta" if link.power == 1.0 else f"pow(eta, {number(1.0 / link.power)})"
    ),
    links.NegativeBinomialLink: lambda link: f"{number(link.theta)} * exp(eta) / -expm1(eta)",
}


def inverse_of(link: Any, means: dict, everywhere: tuple | None) -> tuple[list[str], str]:
    """Return ``(guard_lines, inverse_expr)`` for ``link`` from the mapping ``means``.

    ``means`` maps supported link classes to builders returning the C inverse-link expression.
    When ``link`` declares no ``eta`` domain and its inverse is not ``eta``, ``everywhere``
    supplies the fallback open interval to guard against (``None`` omits the guard).
    """
    if type(link) not in means or _has_arithmetic_override(link):
        raise refuse(
            f"the link {type(link).__name__}, which is not one of superglm's own",
            f"Refit with one of {', '.join(map(repr, links._LINK_SHORTCUTS))}.",
        )
    mean = means[type(link)](link)
    domain = links.declared_eta_domain(link) or (None if mean == "eta" else everywhere)
    if domain is None:
        return [], mean
    low, high = map(number, domain)
    return [f"if (!(eta > {low} && eta < {high})) return {NAN};"], mean


def mean_lines(model: Any) -> list[str]:
    """Return C statements that map ``eta`` through the inverse link and return the predicted mean.

    Follows ``base.predicted_mean``: return ``NAN`` outside the declared ``eta`` domain, clamp
    ``eta`` to the link's stabilising limits, apply the inverse link, and clamp to the family's
    working mean range.
    """
    family, link = model._distribution, model._link
    lines, mean = inverse_of(link, _MEANS, None)
    if pair_of(family, link).tail_rows:
        return [*lines, f"return {mean};"]
    least, most = links.stabilize_eta(np.array([-math.inf, math.inf]), link)
    if math.isfinite(least):
        lines.append(f"if (eta < {number(least)}) eta = {number(least)};")
        lines.append(f"if (eta > {number(most)}) eta = {number(most)};")
    band = working_mean_band(family, link)
    if band is None:
        return [*lines, f"return {mean};"]
    if mean != "eta":
        lines.append(f"eta = {mean};")
    low, high = map(number, band)
    return [*lines, f"return eta < {low} ? {low} : eta > {high} ? {high} : eta;"]


def table(kind: str, name: str, values: Sequence[str]) -> str:
    """Format ``values`` as a ``static const`` C array declaration wrapped to 100 characters."""
    each = 92 // (max(map(len, values)) + 2)
    lines = [", ".join(values[k : k + each]) for k in range(0, len(values), each)]
    body = ",\n        ".join(lines)
    return f"static const {kind} {name}[{len(values)}] = {{\n        {body}\n    }};"


def function(kind: str, name: str, given: str, lines: Sequence[str]) -> str:
    """Format a ``static inline`` C function with signature ``given`` and body ``lines``."""
    return f"\nstatic inline {kind} {name}({given}) {{\n    " + "\n    ".join(lines) + "\n}\n"


def whole_text(answer: Answer, parts: Parts, gap: list[str], before: str, body: list[str]) -> str:
    """Assemble one C scorer from its header comment, ``enum`` definitions, helpers and body.

    ``gap`` supplies the comment lines stating accuracy against ``answer.reader``, ``before``
    holds helper definitions emitted ahead of the scorer, and ``body`` computes ``eta`` before
    ``answer.lines`` converts and returns it.
    """
    names, f, count = parts.names, parts.names.function, len(parts.parts)
    lines = [
        f"Fitted superglm model: {answer.title}, {count} term{'s' * (count != 1)}.",
        *gap,
        f"Returns NAN for any row that {answer.reader} refuses{answer.but}.",
        "Inputs, in order:",
        *(f'  {i.name}: "{said(i.column)}", {i.about}.' for i in parts.inputs),
    ]
    text = "/* " + "\n * ".join(lines) + "\n */\n"
    for given in parts.inputs:
        if given.names:
            shown = [*(f'"{said(label)}"' for label in given.labels), "any other level"]
            each = [
                f"    {constant} = {k}{'' if constant == given.names[-1] else ','} /* {label} */\n"
                for k, (constant, label) in enumerate(zip(given.names, shown))
            ]
            text += f"\nenum {names.own(f'{given.name}_level')} {{\n{''.join(each)}}};\n"
    arguments = [f"{'int' if i.names else 'double'} {i.name}" for i in parts.inputs]
    last = function("double", f, ", ".join(arguments) or "void", [*body, *answer.lines])
    return f"{text}{before}{last}"


def reading(parts: Parts) -> tuple[str, list[str], dict[str, str]]:
    """Return ``(turn_helper, guard_lines, read_exprs)`` for numeric inputs in ``parts``.

    ``turn_helper`` defines the period-wrapping helper when any input is closed, ``guard_lines``
    rejects non-finite and out-of-range inputs with ``NAN``, and ``read_exprs`` maps each numeric
    input name to its C expression.
    """
    numbers, turn = [i for i in parts.inputs if not i.names], parts.names.own("turn")
    bad, read = [], {}
    for i in numbers:
        # Do not use isinf(). MinGW's macro passes a double to a function taking a float.
        # That causes a conversion warning, which stops a strict build.
        bad.append(f"fabs({i.name}) > {number(min(i.most, sys.float_info.max))}")
        if i.stops is not None:
            bad += [f"{i.name} < {number(i.stops[0])}", f"{i.name} > {number(i.stops[1])}"]
        ends = ", ".join(map(number, i.turn or ()))
        read[i.name] = f"{turn}({i.name}, {ends})" if ends else i.name
    lines = [f"if ({' || '.join(bad)}) return {NAN};"] if bad else []
    helper = f"""
/* Wrap x into (lo, hi] by whole periods of (hi - lo). */
static inline double {turn}(double x, double lo, double hi) {{
    double back;
    if (x > lo && x <= hi) return x;
    back = fmod(hi - x, hi - lo);
    if (back < 0.0) back += hi - lo;
    x = hi - back;
    return x <= lo ? hi : x;
}}
"""
    return helper if any(i.turn for i in numbers) else "", lines, read


def _curve(name: str, rows: NDArray, blank: float, piece: str) -> str:
    """Emit a C helper evaluating one curve as piecewise cubics or a single straight line."""
    lines = [f"if (isnan(x)) return {number(blank)};"]
    if len(rows) == 1:
        start, level, slope = map(number, rows[0, :3])
        lines.append(f"return {level} + {slope} * (x - {start});")
    else:
        each = ",\n".join(f"        {{{', '.join(map(number, row))}}}" for row in rows)
        lines.insert(0, f"static const double p[{len(rows)}][5] = {{\n{each}\n    }};")
        lines.append(f"return {piece}(p, {len(rows)}, x);")
    return function("double", name, "double x", lines)


def _by_factor(part: Part, by: Input, own: str, names: Names, piece: str) -> str:
    """Emit per-level curve helpers and a ``switch`` dispatcher for a curve-by-factor term."""
    each = [names.of(k, f"{own[:55]}_") for k in range(1, len(part.curves) + 1)]
    text = "".join(_curve(name, r, part.blank, piece) for name, r in zip(each, part.curves))
    *reads, other = ["0.0" if k < 0 else f"{each[k]}(x)" for k in part.values]
    cases = [
        f"case {constant}: return {read};"
        for constant, read in zip(by.names, reads)
        if read != other
    ]
    lines = ["switch (level) {", *cases, f"default: return {other};", "}"]
    return text + function("double", own, "double x, int level", lines)


def _exact_text(answer: Answer, parts: Parts) -> str:
    """Emit the scorer evaluating each curve directly as piecewise cubic polynomials."""
    names = parts.names
    says = [
        f"{names.function}() returns the single-row prediction of {answer.reader}, to rounding.",
        f"The linear predictor agrees within {_EXACTNESS_TOLERANCE:g} of summed term magnitudes.",
    ]
    text, refused, read = reading(parts)
    piece = names.own("piece")
    if any(len(rows) > 1 for part in parts.parts for rows in part.curves):
        text += f"""
/* Find the piece in p containing x and evaluate c0 + t*(c1 + t*(c2 + t*c3)), t = x - start. */
static inline double {piece}(const double (*p)[5], int n, double x) {{
    int low = 0, half;
    double t;
    for (; n > 1; n -= half) {{ /* branchless binary search to avoid branch mispredictions */
        half = n / 2;
        low = x < p[low + half][0] ? low : low + half;
    }}
    t = x - p[low][0];
    return p[low][1] + t * (p[low][2] + t * (p[low][3] + t * p[low][4]));
}}
"""
    added = [number(parts.intercept)]
    for part in parts.parts:
        own, reads = names.own(part.name), read.get(part.read.name, part.read.name)
        if part.by is not None:
            text += _by_factor(part, part.by, own, names, piece)
            reads += f", {part.by.name}"
        elif part.curves:
            text += _curve(own, part.curves[0], part.blank, piece)
        else:
            n = len(part.values) - 1
            body = [
                table("double", "add", [number(value) for value in part.values]),
                f"return level < 0 ? {NAN} : add[level < {n} ? level : {n}];",
            ]
            text += function("double", own, "int level", body)
        added.append(f"{own}({reads})")
    added += ["offset"] if parts.offset else []
    body = ["double eta;", *refused, "eta = " + "\n        + ".join(added) + ";"]
    return whole_text(answer, parts, says, text, body)


def text_of(answer: Answer, parts: Parts, within: float | None) -> str:
    """Return one C scorer as piecewise cubics, or as look-up tables when ``within`` is set."""
    if within is None:
        return _exact_text(answer, parts)
    from superglm.export.c_tables import fixed_text

    return fixed_text(answer, parts, float(within))


def _mean_text(model: Any, within: float | None, name: str) -> str:
    """Return the C scorer for a fitted ``SuperGLM`` matching ``model.predict()``."""
    from superglm.export.rating_tables import _fit_used_offset

    parts = parts_of(model, Names(name), "as in predict(offset=)" * _fit_used_offset(model))
    title = f"{said(type(model._distribution).__name__)} family, {type(model._link).__name__}"
    answer = Answer(title, "model.predict()", model._link, mean_lines(model))
    return text_of(answer, parts, within)


def c_text(model: Any, within: float | None, name: str, write: Callable = _mean_text) -> str:
    """Return the complete C99 header string for ``to_c``.

    Validates ``name`` and ``within``, calls ``write(model, within, name)`` for the leading
    comment and scorer text, and wraps all scorers behind one header-level include guard
    (``SUPERGLM_<name>_H``) so that including two different headers with a colliding function
    name fails to compile rather than silently dropping one definition.
    """
    if not isinstance(name, str) or len(name) > 31 or not is_free(name):
        raise ValueError(
            "name= must be a C identifier of at most 31 ASCII letters, digits and single "
            "underscores, starting with a letter, not ending with an underscore, and not "
            f"reserved in C, C++ or their standard headers; got {name!r}. Pass a plain name "
            "such as 'score'."
        )
    if within is not None and not (
        isinstance(within, Real) and not isinstance(within, bool) and 0.0 < within < math.inf
    ):
        raise ValueError(
            "within= takes a number above 0 (the maximum gap from predict() on the scale of the "
            f"linear predictor); got {within!r}. Pass a positive finite float, or omit within=."
        )
    comment, end, scorers = write(model, within, name).partition("*/\n")
    return f"""{comment}{end}#ifndef SUPERGLM_{name}_H
#define SUPERGLM_{name}_H

#include <math.h>
#include <stdint.h>

#ifdef __FAST_MATH__
#error "Compile this header without -ffast-math: it uses NAN for blank and refused inputs."
#endif
{scorers}
#endif
"""
