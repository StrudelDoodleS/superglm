"""NEON: A fitted ``SuperGLM`` as a C99 header that scores one row (``SuperGLM.to_c``).

NEON: ``c_text`` writes the header from the parts ``_c_parts.parts_of`` walked: each curve as the
cubic pieces it is, a number as a line, a factor as a table by level. The functions both kinds of
header share are ``top_text``, ``reading``, ``mean_lines``, ``table`` and ``function``. Text from a
user's data reaches the file through ``said`` and ``_c_parts.Names`` alone.

Not here: the tables of ``within=`` (``c_tables``).

Method: every number is written with the fewest digits, 17 at most, that read back as the same
float64 (Goldberg 1991, *ACM Comput. Surv.* 23(1), on binary to decimal conversion).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from numbers import Real
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm import links
from superglm._family_link import pair_of, working_mean_band
from superglm.export._c_parts import Input, Names, Part, Parts, is_free, parts_of, refuse
from superglm.export._ppform import _EXACTNESS_TOLERANCE
from superglm.offset_input import OFFSET


def number(value: float) -> str:
    """NEON: ``value`` as a C constant that reads back as the same float64."""
    value = float(value)
    if math.isfinite(value):
        return repr(value)
    # C has the two as float, and some compilers warn where one turns to double unsaid.
    return "(double)NAN" if math.isnan(value) else f"{'-' if value < 0 else ''}(double)INFINITY"


def said(value: Any) -> str:
    """NEON: ``value`` as text that can stand in a C comment, whatever it holds.

    NEON: plain ASCII on one line; every other character, and each that would open or close a
    comment, start a trigraph or join two lines, is written ``<U+002A>``.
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


def mean_lines(model: Any) -> list[str]:
    """NEON: The C that turns ``eta`` into ``predict``'s mean and returns it.

    NEON: in ``base.predicted_mean``'s order: NAN outside the link's domain, the link's own limits
    on ``eta``, the inverse, then the family's band for means.
    """
    family, link = model._distribution, model._link
    pair = pair_of(family, link)
    if not pair.link_is_shipped:
        raise refuse(
            f"the link {type(link).__name__}, which is not one of superglm's own",
            f"Refit with one of {', '.join(map(repr, links._LINK_SHORTCUTS))}.",
        )
    lines, domain = [], links.declared_eta_domain(link)
    if domain is not None:
        lines.append(f"if (!(eta > {number(domain[0])} && eta < {number(domain[1])})) return NAN;")
    mean = _MEANS[type(link)](link)
    if pair.tail_rows:
        return [*lines, f"return {mean};"]
    least, most = links.stabilize_eta(np.array([-math.inf, math.inf]), link)
    if math.isfinite(least):
        lines.append(f"if (eta < {number(least)}) eta = {number(least)};")
        lines.append(f"if (eta > {number(most)}) eta = {number(most)};")
    band = working_mean_band(family, link)
    if band is None:
        return [*lines, f"return {mean};"]
    low, high = map(number, band)
    return [*lines, f"eta = {mean};", f"return eta < {low} ? {low} : eta > {high} ? {high} : eta;"]


def table(kind: str, name: str, values: Sequence[str]) -> str:
    """NEON: A C table of ``values``, in lines of at most 100 characters."""
    each = 92 // (max(map(len, values)) + 2)
    lines = [", ".join(values[k : k + each]) for k in range(0, len(values), each)]
    body = ",\n        ".join(lines)
    return f"static const {kind} {name}[{len(values)}] = {{\n        {body}\n    }};"


def function(kind: str, name: str, given: str, lines: Sequence[str]) -> str:
    """NEON: A C function: ``given`` its arguments, ``lines`` its body."""
    return f"\nstatic inline {kind} {name}({given}) {{\n    " + "\n    ".join(lines) + "\n}\n"


def top_text(model: Any, parts: Parts, gap: Sequence[str]) -> str:
    """NEON: The head of the file: what the model is, how close it is, its inputs and the levels' names."""
    names = parts.names
    lines = [
        f"NEON: A model fitted with superglm: {said(type(model._distribution).__name__)} family, "
        f"{type(model._link).__name__}, {len(parts.parts)} terms.",
        *gap,
        "NEON: It returns NAN for a row predict() refuses.",
        "NEON: Its inputs, in order:",
        *(f'  {i.name}: "{said(i.column)}". {i.about}.' for i in parts.inputs),
    ]
    if parts.offset is not None:
        lines.append(f"  {parts.offset}: NEON: added to the linear predictor, as predict(offset=).")
    guard = f"SUPERGLM_{names.function}_H"
    text = "/* " + "\n * ".join(lines) + "\n */\n"
    text += f"#ifndef {guard}\n#define {guard}\n\n#include <math.h>\n#include <stdint.h>\n"
    text += """
#ifdef __FAST_MATH__
#error "NEON: compile this file without -ffast-math: it tells blank and refused numbers by NAN"
#endif
"""
    for given in parts.inputs:
        if given.names:
            shown = [*(f'"{said(label)}"' for label in given.labels), "NEON: any other level"]
            each = [
                f"    {constant} = {k}{'' if constant == given.names[-1] else ','} /* {label} */\n"
                for k, (constant, label) in enumerate(zip(given.names, shown))
            ]
            text += f"\nenum {names.own(f'{given.name}_level')} {{\n{''.join(each)}}};\n"
    return text


def arguments(parts: Parts) -> str:
    """NEON: The C arguments of the function, the offset last."""
    given = [
        f"{'int' if i.names else 'double'} {i.name}" for i in parts.inputs if i.column != OFFSET
    ]
    return (
        ", ".join([*given, *([] if parts.offset is None else [f"double {parts.offset}"])]) or "void"
    )


def reading(parts: Parts) -> tuple[str, list[str], dict[str, str]]:
    """NEON: A helper, the lines that refuse a row's numbers, and the C each number is read as."""
    numbers = [i for i in parts.inputs if not i.names]
    bad = [] if parts.offset is None else [f"!isfinite({parts.offset})"]
    turn = parts.names.own("turn")
    read = {}
    for i in numbers:
        if i.column != OFFSET:
            finite = math.isinf(i.most)
            bad.append(f"isinf({i.name})" if finite else f"fabs({i.name}) > {number(i.most)}")
        if i.stops is not None:
            bad += [f"{i.name} < {number(i.stops[0])}", f"{i.name} > {number(i.stops[1])}"]
        ends = ", ".join(map(number, i.turn or ()))
        read[i.name] = f"{turn}({i.name}, {ends})" if ends else i.name
    lines = [f"if ({' || '.join(bad)}) return NAN;"] if bad else []
    helper = f"""
/* NEON: x read round a circle that runs from lo to hi. */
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
    """NEON: The function of one curve: its table of cubic pieces, or a line written out."""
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
    """NEON: The functions of a curve by factor: one a level that has a curve, and one that chooses."""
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


def _exact_text(model: Any, parts: Parts) -> str:
    """NEON: The header with each curve as its own cubic pieces."""
    names, f = parts.names, parts.names.function
    says = [
        f"NEON: {f}() gives what model.predict() gives for one row, to rounding: the two differ by",
        f"NEON: less than {_EXACTNESS_TOLERANCE:g} of the size of the terms added up.",
    ]
    text = top_text(model, parts, says)
    helper, lines, read = reading(parts)
    piece = names.own("piece")
    text += helper
    if any(len(rows) > 1 for part in parts.parts for rows in part.curves):
        text += f"""
/* NEON: The row of p that holds x, worked out: a start, then the powers of x less the start. */
static inline double {piece}(const double (*p)[5], int n, double x) {{
    int low = 0, half;
    double t;
    for (; n > 1; n -= half) {{ /* NEON: halved without a branch, which a processor would guess wrong */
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
                f"return level < 0 ? (double)NAN : add[level < {n} ? level : {n}];",
            ]
            text += function("double", own, "int level", body)
        added.append(f"{own}({reads})")
    if parts.offset is not None:
        added.append(parts.offset)
    lines = ["double eta;", *lines, "eta = " + "\n        + ".join(added) + ";"]
    text += function("double", f, arguments(parts), [*lines, *mean_lines(model)])
    return text + "\n#endif\n"


def c_text(model: Any, within: float | None = None, name: str = "score") -> str:
    """NEON: The header of ``SuperGLM.to_c``."""
    if not isinstance(name, str) or len(name) > 31 or not is_free(name):
        raise ValueError(
            "NEON: name= must be a C identifier of at most 31 letters, digits and single underscores "
            "that starts with a letter, does not end with an underscore and has no meaning of its "
            f"own in C; got {name!r}"
        )
    if within is not None and not (
        isinstance(within, Real) and not isinstance(within, bool) and 0.0 < within < math.inf
    ):
        raise ValueError(
            "NEON: within= takes a number above 0, the furthest score() may be from predict() on the "
            f"scale of the linear predictor; got {within!r}"
        )
    parts = parts_of(model, name)
    if within is None:
        return _exact_text(model, parts)
    from superglm.export.c_tables import fixed_text

    return fixed_text(model, parts, float(within))
