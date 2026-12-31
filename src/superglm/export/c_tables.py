"""NEON: The look-up tables of ``SuperGLM.to_c(within=)``: whole numbers, with a proven largest gap.

NEON: ``fixed_text`` writes the header from the parts ``_c_parts.parts_of`` walked. A number comes
in as the whole number of cells it lies above zero, so its cell is the top bits of any finer whole
number, and each cell holds the middle of the values its curve takes there: no constant is nearer
to all of them, and the gap is half their spread.

Method: the spread is worked out, not sampled. A cubic has its largest and smallest value on an
interval at an end or at a root of its derivative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from decimal import ROUND_CEILING, Context
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm import links
from superglm.export._c_parts import Part, Parts, at, refuse
from superglm.export._ppform import _EXACTNESS_TOLERANCE
from superglm.export.c_header import function, number, reading, table, whole_text

_WORD = 2**31 - 1  # the largest whole number of 32 bits
# The most cells one header may hold. This many are 8 MB of text that gcc 14 reads in 2 s; four times
# as many are 33 MB and take it 10 s.
_MOST_CELLS = 2**20


@dataclass(frozen=True)
class Table:
    """NEON: What one term on a number adds, by the cell ``2**-bits`` wide it is in from ``origin``.

    ``first`` and ``last`` are the cells with an answer of their own, and ``past`` what is added
    below and above them, None where there is no answer. ``middle`` is the middle of a curve's
    values on each cell, and ``gap`` the furthest it is from any of them; a plain number has no
    cells, and ``line`` is the C of its line.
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
    """NEON: The smallest and largest value of the curve ``rows`` between neighbours in ``edges``.

    A cell holds its lower edge and not its upper one, where a jump may start: each piece is read up
    to its own end.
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
    """NEON: The curve of ``part`` as a table of cells ``2**-bits`` wide."""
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
    """NEON: The curves' tables, whose gaps add to ``allowed`` or less.

    The curve whose gap is largest for its number of cells has its cells halved until they do.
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
    """NEON: Why ``part`` needs more cells than those of ``table``, too many already, and what to do."""
    starts, values = part.curves[0][1:, :2].T
    jumps = np.abs(values - at(part.curves[0], np.nextafter(starts, -np.inf)))
    jumps[np.ldexp(starts - table.origin, table.bits) % 1.0 == 0.0] = 0.0  # between two cells
    text = f"NEON: to_c(within=) needs more than {_MOST_CELLS:,} cells for {part.name!r}"
    if jumps.max() <= table.gap:
        return f"{text}. Give a larger within=, or leave it out for the exact curves."
    return (
        f"{text}: its curve jumps at {starts[np.argmax(jumps)]:.12g}, and a cell can end there only "
        "if that is a whole number, a half, a quarter and so on. Refit it with the jump at such a "
        "value, or leave within= out for the exact curves."
    )


def _peak(part: Part) -> float:
    """NEON: The largest size of what ``part`` adds between its ends."""
    values = [part.blank, *part.values]
    for rows in part.curves:
        values += rows[:, 1].tolist()
        if rows[0, 0] < rows[-1, 0]:
            values += [float(end[0]) for end in spread(rows, rows[[0, -1], 0])]
    return max((abs(value) for value in values if not math.isnan(value)), default=0.0)


def _unit(
    peaks: list[float], lines: list[float], total: float, halves: int, within: float
) -> tuple[int, str]:
    """NEON: How many binary places the whole numbers have, and the C type of the tables.

    NEON: rounding takes a sixteenth of ``within`` at most, which adds a fifteenth to the cells, and
    keeps the numbers short. Where 16 bits cannot do that they are still taken while rounding is
    under half of ``within``: up to twice the cells, at half the bytes. ``total`` is the size of
    the whole predictor, and ``lines`` how far each plain number's line has to reach.
    """
    top = max(peaks, default=0.0)
    # A line's input is counted in steps of a power of two (``_line``), and 2**30 have an answer.
    room = math.floor(30 - math.log2(max(top, within, *lines)))
    least = max(8.0 * halves * 2.0**-room, 4.0 * _EXACTNESS_TOLERANCE * total)
    if within < least:
        raise ValueError(
            f"NEON: within={within:g} is finer than whole numbers of 32 bits hold for predictions of "
            f"this size. Give {_rounded_up(least)} or more, or leave within= out for the exact curves."
        )
    places = math.ceil(math.log2(8.0 * halves / within))
    # A cell at an end holds some of the curve past it, so its middle may top the peak by ``within``.
    short = math.floor(math.log2(32767.0 / (top + within)))
    if places > short and halves * 2.0**-short < within:
        places = short
    return places, "int16_t" if places <= short else "int32_t"


def _rounded_up(value: float) -> str:
    """NEON: ``value`` in six digits, rounded up."""
    return repr(float(Context(prec=6, rounding=ROUND_CEILING).create_decimal(value)))


def _line(part: Part, unit: float) -> Table:
    """NEON: A plain number: a line in whole numbers, its input in steps worth ``unit`` at most.

    The slope is a whole number over a power of two, rounded by half at most, so that many cells
    away it costs half a unit; and the slope and the cells are 31 bits each, so 64 hold the product.
    """
    rows = part.curves[0]
    start, level, slope = rows[np.argmax(np.abs(rows[:, 2])), :3].tolist()
    bits = math.ceil(math.log2(abs(slope) / unit)) if slope else 0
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
    """NEON: The C that adds one number's part to the sum."""
    x, held = part.read.name, None if math.isnan(part.blank) else part.blank
    tests = f"== {blank}", f"< {each.first}", f"> {each.last}"
    chain = [
        f"if ({x} {test}) {{ {'*no_answer = 1' if v is None else f'sum += {round(v / unit)}'}; }}"
        for test, v in zip(tests, (held, *each.past))
    ]
    add = each.line or f"{name}[{x} - {each.first}]".replace("- -", "+ ")
    return "\n    else ".join([*chain, f"{{ sum += {add}; }}"])


def fixed_text(model: Any, parts: Parts, within: float) -> str:
    """NEON: The header with each curve as a table of whole numbers, at most ``within`` from ``predict``."""
    names, f = parts.names, parts.names.function
    for part in parts.parts:
        if part.by is not None:
            what = f"the curve by factor {part.name!r} as a look-up table"
            raise refuse(what, "Leave within= out for the exact curves, or refit without it.")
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
static const int32_t {blank} = INT32_MIN; /* NEON: a blank number, as {core}() takes it */
{function("int64_t", core, f"{whole}int *no_answer", body)}
/* NEON: The cell x is in: x times scale, rounded down, or the nearest whole number there is. */
static inline int32_t {cells}(double x, double scale) {{
    double y = x * scale;
    int32_t k;
    if (isnan(x)) return {blank};
    if (y <= -{_WORD}.0) return -{_WORD};
    if (y >= {_WORD}.0) return {_WORD};
    k = (int32_t)y;
    /* NEON: a value just below 0 is in the cell below it, even where the product rounds to 0. */
    return k - ((y < k) | ((x < 0.0) & (k == 0)));
}}
"""
    body = ["double eta;", "int64_t sum;", "int no_answer;", *refused]
    body.append(f"sum = {core}({', '.join([*(given[i.column] for i in order), '&no_answer'])});")
    body.append("if (no_answer) return NAN;")
    body.append(f"eta = (double)sum * {number(unit)}{' + offset' if parts.offset else ''};")

    means, link = "the prediction before the inverse link", type(model._link)
    if link is links.IdentityLink:
        means = "the prediction itself"
    elif link is links.LogLink:
        with np.errstate(over="ignore"):
            means = f"{100 * np.expm1(bound):.3g} per cent of the prediction"
    before = ", before the offset is added" if parts.offset else ""
    says = [
        f"NEON: {f}() is never further than {bound!r} from model.predict() on the scale of the linear",
        f"NEON: predictor ({means}){before}: worked out for every input, not sampled.",
        f"NEON: {core}() is the same model in whole numbers only: it returns the linear predictor in",
        f"NEON: units of {number(unit)}, and sets no_answer to 1 where there is none.",
        f"NEON: Before it calls {core}(), {f}() returns NAN for an infinite number or one outside",
        "NEON: ends that say so, reads a closed curve's number round its circle, gives a blank number",
        f"NEON: as {blank}, and holds the cell of any other between -{_WORD} and {_WORD}.",
    ]
    if parts.offset:
        says.append(f"NEON: The offset is added after {core}(), whose sum does not hold it.")
    return whole_text(model, replace(parts, inputs=tuple(inputs.values())), says, text, body)
