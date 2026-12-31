"""Whole-number look-up tables for ``SuperGLM.to_c(within=)`` with a guaranteed maximum gap.

``fixed_text`` builds the C99 header from ``_c_parts.Parts``, allocating the error budget across
curves via ``share``, quantising each curve into a ``Table`` via ``tabulate`` and ``spread``,
and emitting both the floating-point wrapper and the whole-number core. Each numeric input is
indexed as the whole number of power-of-two cells above an origin, and each cell stores the
midpoint of its curve's values on that interval so the cell error is half the spread.

Not here: piecewise-cubic export and shared header assembly (``c_header``).

Method: cell spreads are computed analytically, not sampled; a cubic attains its extrema on an
interval at the endpoints or at a root of its quadratic derivative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from decimal import ROUND_CEILING, Context
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm import links
from superglm.export._c_parts import Part, Parts, at, power_over, refuse
from superglm.export._ppform import _EXACTNESS_TOLERANCE
from superglm.export.c_header import NAN, function, number, reading, table, whole_text

_WORD = 2**31 - 1  # the largest whole number of 32 bits
# The most cells one header may hold. This many are 8 MB of text that gcc 14 reads in 2 s; four times
# as many are 33 MB and take it 10 s.
_MOST_CELLS = 2**20


@dataclass(frozen=True)
class Table:
    """Quantised look-up representation of one numeric term on cells of width ``2**-bits``.

    Cell index ``k`` covers ``[origin + k * 2**-bits, origin + (k + 1) * 2**-bits)`` for
    ``first <= k <= last``. ``past`` gives the constant values added below ``first`` and above
    ``last`` (``None`` where the term has no answer). ``middle`` holds each cell's midpoint value
    and ``gap`` is the maximum error across all cells; a ``Numeric`` term leaves ``middle`` empty
    and stores its whole-number linear expression in ``line``.
    """

    bits: int
    origin: float
    first: int
    last: int
    past: tuple[float | None, float | None]
    middle: NDArray
    gap: float
    line: str = ""


def spread(rows: NDArray, edges: NDArray) -> tuple[NDArray, NDArray]:
    """Return ``(low, high)`` extrema of piecewise cubic ``rows`` on each cell of ``edges``.

    Cells are half-open ``[edges[i], edges[i + 1])`` so a jump starting at an upper edge belongs
    only to the following cell; each polynomial piece is evaluated up to its own right endpoint.
    """
    starts = rows[1:, 0]
    cuts = np.union1d(edges, starts[(starts > edges[0]) & (starts < edges[-1])])
    row = rows[np.searchsorted(starts, cuts[:-1], side="right")]
    low, high = cuts[:-1] - row[:, 0], cuts[1:] - row[:, 0]
    a, b, c = 3.0 * row[:, 4], row[:, 3], row[:, 2]  # the derivative is a t^2 + 2 b t + c
    with np.errstate(all="ignore"):
        q = -(b + np.copysign(np.sqrt(np.maximum(b * b - a * c, 0.0)), b))
        roots = np.stack([q / a, c / q])
    t = np.stack([low, high, *np.where((roots > low) & (roots < high), roots, low)])
    values = row[:, 1] + t * (row[:, 2] + t * (row[:, 3] + t * row[:, 4]))
    cell = np.searchsorted(cuts, edges[:-1])
    return np.minimum.reduceat(values.min(0), cell), np.maximum.reduceat(values.max(0), cell)


def tabulate(part: Part, bits: int) -> Table:
    """Quantise ``part``'s curve onto a ``Table`` of cells of width ``2**-bits``."""
    rows, width = part.curves[0], 2.0**-bits
    ends = np.array(part.read.stops or rows[[0, -1], 0])
    origin = 0.0 if np.max(np.abs(ends)) / width < 2**30 else math.floor(ends[0] / width) * width
    first, last = (math.floor(end / width) for end in ends - origin)
    rows = rows - np.array([origin, 0.0, 0.0, 0.0, 0.0])
    low, high = spread(rows, np.arange(first, last + 2) * width)
    middle, gap = (low + high) / 2, float(np.max(high - low)) / 2
    past = (middle[0], middle[-1]) if part.level else (None, None)
    return Table(bits, origin, first, last, past, middle, gap)


def share(parts: list[Part], allowed: float) -> list[Table]:
    """Build one ``Table`` per curve in ``parts`` whose gaps sum to at most ``allowed``.

    Greedily halves the cell width of whichever curve has the largest ``gap / n_cells`` ratio
    until the total gap fits within ``allowed``, raising ``ValueError`` above ``_MOST_CELLS``.
    """
    spans = [part.curves[0][-1, 0] - part.curves[0][0, 0] or 1.0 for part in parts]
    tables = [tabulate(part, -math.ceil(math.log2(span))) for part, span in zip(parts, spans)]
    while sum(each.gap for each in tables) > allowed:
        k = max(range(len(tables)), key=lambda k: tables[k].gap / len(tables[k].middle))
        tables[k] = tabulate(parts[k], tables[k].bits + 1)
        if sum(len(each.middle) for each in tables) > _MOST_CELLS:
            raise ValueError(_too_many(parts[k], tables[k]))
    return tables


def _too_many(part: Part, table: Table) -> str:
    """Explain why ``part`` exceeded ``_MOST_CELLS`` cells and what the caller can change."""
    starts, values = part.curves[0][1:, :2].T
    jumps = np.abs(values - at(part.curves[0], np.nextafter(starts, -np.inf)))
    jumps[np.ldexp(starts - table.origin, table.bits) % 1.0 == 0.0] = 0.0  # between two cells
    text = f"to_c(within=) needs more than {_MOST_CELLS:,} cells for {part.name!r}"
    if jumps.max() <= table.gap:
        return f"{text}. Pass a larger within=, or omit within= to write piecewise cubic curves."
    return (
        f"{text}: its curve jumps at {starts[np.argmax(jumps)]:.12g}, and a cell can end there "
        "only if that is a whole number, a half, a quarter and so on. Refit with the jump at "
        "such a value, or omit within= to write piecewise cubic curves."
    )


def _peak(part: Part) -> float:
    """Return the maximum absolute contribution of ``part`` across its levels, blank and curves."""
    values = [part.blank, *part.values]
    for rows in part.curves:
        values += rows[:, 1].tolist()
        if rows[0, 0] < rows[-1, 0]:
            values += [float(end[0]) for end in spread(rows, rows[[0, -1], 0])]
    return max((abs(value) for value in values if not math.isnan(value)), default=0.0)


def _unit(
    peaks: list[float], lines: list[float], total: float, halves: int, within: float
) -> tuple[int, str]:
    """Choose binary fractional places and C storage type (``int16_t`` or ``int32_t``) for tables.

    Targets rounding error at most ``within / 16`` (keeping tables compact), but keeps ``int16_t``
    whenever its rounding error stays below ``within / 2`` (at most twice the cells for half the
    bytes). ``total`` is the predictor's summed term magnitude and ``lines`` gives each
    ``Numeric`` term's slope-weighted reach.
    """
    top = max(peaks, default=0.0)
    # A line's input is counted in power-of-two steps from its start (``_line``). Both the input
    # and the start are rounded down to a step, so the count can be one higher than the distance.
    # Of the 2**30 steps each way that have an answer, leave one spare.
    room = math.floor(math.log2((2**30 - 1) / max(top, within, *lines)))
    least = max(8.0 * halves * 2.0**-room, 4.0 * _EXACTNESS_TOLERANCE * total)
    if within < least:
        raise ValueError(
            f"within={within:g} is finer than whole numbers of 32 bits can hold for predictions of "
            f"this size. Give {_rounded_up(least)} or more, or omit within= to write piecewise "
            "cubic curves."
        )
    places = math.ceil(math.log2(8.0 * halves / within))
    # A cell at an end holds some of the curve past it, so its middle may top the peak by ``within``.
    short = math.floor(math.log2(32767.0 / (top + within)))
    if places > short and halves * 2.0**-short < within:
        places = short
    return places, "int16_t" if places <= short else "int32_t"


def _rounded_up(value: float) -> str:
    """Format ``value`` rounded up to six significant decimal digits."""
    return repr(float(Context(prec=6, rounding=ROUND_CEILING).create_decimal(value)))


def _line(part: Part, unit: float) -> Table:
    """Represent a ``Numeric`` term as a whole-number line with input steps worth at most ``unit``.

    Quantises the slope as a 31-bit integer over ``2**30`` (at most half a unit of rounding across
    ``2**30`` cells), so the 31-bit slope and 31-bit cell offset multiply without 64-bit overflow.
    """
    rows = part.curves[0]
    start, level, slope = rows[np.argmax(np.abs(rows[:, 2])), :3].tolist()
    bits = power_over(abs(slope) / unit) if slope else 0
    cell = math.floor(math.ldexp(start, bits))
    origin = 0.0 if abs(cell) < 2**30 - 1 else math.ldexp(cell, -bits)
    cell = 0 if origin else cell
    step = slope * 2.0**-bits / unit  # one at most
    value = round((level + (origin - start + (cell + 0.5) * 2.0**-bits) * slope) / unit)
    far = f"(int64_t){part.read.name} - {cell}".replace("- -", "+ ")
    line = f"{value} + {round(math.ldexp(step, 30))} * ({far}) / {2**30}"
    ends, past = [cell - 2**30, cell + 2**30], [None, None]
    for k in (0, 1):
        if not rows[-k, 2]:  # the number is held at this value
            ends[k] = math.floor(math.ldexp(rows[-k, 0] - origin, bits))
            past[k] = rows[-k, 1]
    return Table(bits, origin, ends[0], ends[1], (past[0], past[1]), np.empty(0), 0.0, line)


def _adding(part: Part, each: Table, name: str, unit: float, blank: str) -> str:
    """Emit the C ``if/else`` chain adding one numeric term's whole-number value to ``sum``."""
    x, held = part.read.name, None if math.isnan(part.blank) else part.blank
    tests = f"== {blank}", f"< {each.first}", f"> {each.last}"
    chain = [
        f"if ({x} {test}) {{ {'*no_answer = 1' if v is None else f'sum += {round(v / unit)}'}; }}"
        for test, v in zip(tests, (held, *each.past))
    ]
    add = each.line or f"{name}[{x} - {each.first}]".replace("- -", "+ ")
    return "\n    else ".join([*chain, f"{{ sum += {add}; }}"])


def fixed_text(model: Any, parts: Parts, within: float) -> str:
    """Emit the C99 header with whole-number look-up tables within ``within`` of ``predict()``."""
    names, f = parts.names, parts.names.function
    for part in parts.parts:
        if part.by is not None:
            what = f"the curve by factor {part.name!r} as a look-up table"
            raise refuse(
                what, "Leave within= out to write piecewise cubic curves, or refit without it."
            )
    curves = [part for part in parts.parts if part.curves and part.line is None]
    lines = [part.line for part in parts.parts if part.line is not None]
    peaks = [_peak(part) for part in parts.parts]
    total = abs(parts.intercept) + sum(peaks) + sum(lines)
    # Halves of a unit that rounding can cost: one for the sum's start and one for each term; four
    # more for a line, whose slope costs one, whose division two and whose input's step one.
    halves = 1 + len(parts.parts) + 4 * len(lines)
    places, kind = _unit(peaks, lines, total, halves, within)
    unit = 2.0**-places
    # Beside rounding, what float64 and the pieces' own check (``_c_parts._pieces``) leave open.
    spare = halves * unit / 2 + _EXACTNESS_TOLERANCE * total
    tables = share(curves, within - spare)
    bound = min(float(_rounded_up(sum(each.gap for each in tables) + spare)), within)

    text, refused, read = reading(parts)
    core, cells, blank = names.own("core"), names.own("cells"), names.own("blank")
    start = round(parts.intercept / unit)
    first = [f"int64_t sum = {start}{'LL' if abs(start) > _WORD else ''};"]
    steps, given, inputs = [], {}, {i.column: i for i in parts.inputs}
    for part in parts.parts:
        own, i = names.own(part.name), part.read
        if part.curves:
            each = tables.pop(0) if part.line is None else _line(part, unit)
            values, scale = each.middle.tolist(), number(2.0**each.bits)
            steps.append(_adding(part, each, own, unit, blank))
            less = f"({{}} - {number(each.origin)})" if each.origin else "{}"
            given[i.column] = f"{cells}({less.format(read[i.name])}, {scale})"
            says = (
                f"{inputs[i.column].about}; {core}() takes floor({less.format(i.name)} * {scale})"
            )
            if None in each.past:
                low, high = (
                    each.origin + cell * 2.0**-each.bits if held is None else way
                    for cell, held, way in zip(
                        (each.first, each.last + 1), each.past, (-math.inf, math.inf)
                    )
                )
                who = core if i.stops or i.turn else f  # the function stops or turns a value first
                if who == f:
                    low, high = max(low, -i.most), min(high, i.most)
                says += (
                    f"; {who}() answers from {low!r} up to {high!r}, that end not included, and "
                )
                says += "beyond has none"
            inputs[i.column] = replace(i, about=says)
        else:
            values, n = [value for value in part.values if not math.isnan(value)], len(i.labels)
            test, row = f"{i.name} >= 0", f"{i.name} < {n} ? {i.name} : {n}"
            if len(values) == n:  # no value for a level the model never saw
                test, row = f"{test} && {i.name} < {n}", i.name
            steps.append(f"if ({test}) {{ sum += {own}[{row}]; }}\n    else {{ *no_answer = 1; }}")
            given[i.column] = f"(int32_t){i.name}"
        if values:
            first.append(table(kind, own, [str(round(value / unit)) for value in values]))
    order = [i for i in parts.inputs if i.column in given]
    whole = "".join(f"int32_t {i.name}, " for i in order)
    body = [*first, "*no_answer = 0;", *steps, "return sum;"]
    text += f"""
static const int32_t {blank} = INT32_MIN; /* blank input for {core}() */
{function("int64_t", core, f"{whole}int *no_answer", body)}
/* Cell index floor(x * scale), clamped to [-2147483647, 2147483647]; NAN maps to blank. */
static inline int32_t {cells}(double x, double scale) {{
    double y = x * scale;
    int32_t k;
    if (isnan(x)) return {blank};
    if (y <= -{_WORD}.0) return -{_WORD};
    if (y >= {_WORD}.0) return {_WORD};
    k = (int32_t)y;
    /* Any x < 0 belongs to cell -1 or below, even when x * scale rounds to 0. */
    return k - ((y < k) | ((x < 0.0) & (k == 0)));
}}
"""
    body = ["double eta;", "int64_t sum;", "int no_answer;", *refused]
    body.append(f"sum = {core}({', '.join([*(given[i.column] for i in order), '&no_answer'])});")
    body.append(f"if (no_answer) return {NAN};")
    body.append(f"eta = (double)sum * {number(unit)}{' + offset' if parts.offset else ''};")

    means, link = "the prediction before the inverse link", type(model._link)
    if link is links.IdentityLink:
        means = "the prediction itself"
    elif link is links.LogLink:
        with np.errstate(over="ignore"):
            means = f"{100 * np.expm1(bound):.3g} per cent of the prediction"
    before = ", before the offset is added" if parts.offset else ""
    says = [
        f"{f}() is never further than {bound!r} from model.predict() on the scale of",
        f"the linear predictor ({means}){before}; proved for every input, not sampled.",
        f"{core}() is the same model in whole numbers only.",
        f"It returns the linear predictor in units of {number(unit)}, or sets *no_answer to 1.",
        f"Before calling {core}(), {f}() returns NAN for infinities and refused inputs,",
        "wraps closed curves into their period, and maps NAN to the blank sentinel",
        f"{blank}; other cell indices are clamped to [-{_WORD}, {_WORD}].",
    ]
    if parts.offset:
        says.append(f"The offset is added after {core}() and is not included in its sum.")
    return whole_text(model, replace(parts, inputs=tuple(inputs.values())), says, text, body)
