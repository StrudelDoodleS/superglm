"""NEON: The look-up tables of ``SuperGLM.to_c(within=)``: whole numbers, with a proven largest gap.

NEON: ``fixed_text`` writes the header from the parts ``_c_parts.parts_of`` walked. A number comes
in as the whole number of cells it lies above zero, so its cell is the top bits of any finer whole
number, and each cell holds the middle of the values its curve takes there: no constant is nearer
to all of them, and the gap is half their spread.

Method: the spread is worked out, not sampled. A cubic has its largest and smallest value on an
interval at an end or at a root of its derivative. The error allowed is shared so that
the cells are fewest: with cells of any width the errors are then in proportion to the square roots
of ``range x steepest slope``, by Lagrange's rule, and with widths that are powers of two ``share``
finds the least by dynamic programming (Bellman 1957), from a start by marginal analysis (Fox 1966,
*Management Science* 13(3)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from decimal import ROUND_CEILING, Context
from functools import cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm import links
from superglm.export._c_parts import Part, Parts, at, refuse
from superglm.export._ppform import _EXACTNESS_TOLERANCE
from superglm.export.c_header import (
    arguments,
    function,
    mean_lines,
    number,
    reading,
    table,
    top_text,
)

_WORD = 2**31 - 1  # the largest whole number of 32 bits
# The most cells one header may hold. This many are 8 MB of text that gcc 14 reads in 2 s; four times
# as many are 33 MB and take it 10 s.
_MOST_CELLS = 2**20


@dataclass(frozen=True)
class Table:
    """NEON: One curve in cells ``2**-bits`` wide, the first of them ``first`` cells above ``origin``.

    ``middle`` is the middle of the curve's values on each cell, and ``gap`` the furthest it is from
    any of them, or the curve from its value in the middle of a cell where it carries on straight.
    ``rows`` is the curve counted from ``origin``. A number's slope has no cells.
    """

    part: Part
    rows: NDArray
    bits: int
    first: int
    middle: NDArray
    gap: float
    origin: float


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


def past(part: Part) -> tuple[str, str]:
    """NEON: Below a curve's cells and above them: ``"level"``, ``"line"``, or ``"none"`` for no answer."""
    if part.read.stops is not None or part.read.turn is not None:
        return "none", "none"
    ends = part.curves[0][[0, -1]]
    below, above = ("none" if row[3:].any() else "line" if row[2] else "level" for row in ends)
    return below, above


def tabulate(part: Part, bits: int) -> Table:
    """NEON: The curve of ``part`` as a table of cells ``2**-bits`` wide."""
    rows, width = part.curves[0], 2.0**-bits
    ends = np.array(part.read.stops or (rows[1, 0], rows[-1, 0]))
    origin = 0.0 if np.max(np.abs(ends)) / width < 2**30 else math.floor(ends[0] / width) * width
    rows = rows - np.array([origin, 0.0, 0.0, 0.0, 0.0])
    first, last = (math.floor(end / width) for end in ends - origin)
    low, high = spread(rows, np.arange(first, last + 2) * width)
    lines = [
        abs(row[2]) * width / 2 for row, way in zip(rows[[0, -1]], past(part)) if way == "line"
    ]
    gap = max(float(np.max(high - low)) / 2, *lines, 0.0)
    return Table(part, rows, bits, first, (low + high) / 2, gap, origin)


def _slope(part: Part, unit: float) -> Table:
    """NEON: A number's slope as a table of no cells, its input in steps worth ``unit`` at most."""
    (start, _, slope, *_), *_ = part.curves[0]
    bits = math.ceil(math.log2(abs(slope) / unit)) if slope else 0
    first = math.floor(math.ldexp(start, bits))
    origin = 0.0 if abs(first) < 2**30 else math.ldexp(first, -bits)
    rows = part.curves[0] - np.array([origin, 0.0, 0.0, 0.0, 0.0])
    return Table(part, rows, bits, 0 if origin else first, np.empty(0), 0.0, origin)


def share(parts: list[Part], allowed: float) -> list[Table]:
    """NEON: The curves' tables with the fewest cells in all whose gaps add to ``allowed`` or less.

    First a plan that fits: the curve whose gap is largest for its number of cells has its cells
    halved until it does. Then the best plan, curve by curve: of the plans for the curves so far,
    one stays only while no other has both fewer cells and a smaller gap, and no table larger than
    the whole of the first plan is worth trying.
    """
    made = cache(lambda k, bits: tabulate(parts[k], bits))
    spans = [part.curves[0][-1, 0] - part.curves[0][0, 0] or 1.0 for part in parts]
    widest = [-math.ceil(math.log2(span)) for span in spans]
    tables = [made(k, bits) for k, bits in enumerate(widest)]
    while sum(each.gap for each in tables) > allowed:
        k = max(range(len(tables)), key=lambda k: tables[k].gap / len(tables[k].middle))
        if sum(len(each.middle) for each in tables) > _MOST_CELLS:
            raise ValueError(_too_many(tables[k]))
        tables[k] = made(k, tables[k].bits + 1)
    most = sum(len(each.middle) for each in tables)
    plans: list[tuple[int, float, tuple[int, ...]]] = [(0, 0.0, ())]
    for k, bits in enumerate(widest):
        ways = [made(k, bits)]
        # A gap below a thousandth of what is allowed leaves the other curves no more worth having.
        while ways[-1].gap > allowed / 1024 and len(made(k, bits + 1).middle) <= most:
            bits += 1
            ways.append(made(k, bits))
        every = sorted(
            (cells + len(way.middle), gap + way.gap, (*chosen, way.bits))
            for cells, gap, chosen in plans
            for way in ways
        )
        plans, least = [], math.inf
        for cells, gap, chosen in every:
            if cells <= most and gap <= allowed and gap < least:
                plans.append((cells, gap, chosen))
                least = gap
    return [made(k, bits) for k, bits in enumerate(plans[0][2])]


def _too_many(stuck: Table) -> str:
    """NEON: Why ``stuck`` needs more cells than a header may hold, and what to do."""
    starts, values = stuck.part.curves[0][1:, :2].T
    jumps = np.abs(values - at(stuck.part.curves[0], np.nextafter(starts, -np.inf)))
    text = f"NEON: to_c(within=) needs more than {_MOST_CELLS:,} cells for {stuck.part.name!r}"
    if jumps.max() <= stuck.gap:
        return f"{text}. Give a larger within=, or leave it out for the exact curves."
    return (
        f"{text}: its curve jumps at {starts[np.argmax(jumps)]:.12g}, and a cell can end there only "
        "if that is a whole number, a half, a quarter and so on. Refit it with the jump at such a "
        "value, or leave within= out for the exact curves."
    )


def _unit(parts: Parts, peaks: list[float], halves: int, within: float) -> tuple[int, str]:
    """NEON: How many binary places the whole numbers have, and the C type of the tables.

    NEON: rounding takes a sixteenth of ``within`` at most, which adds a fifteenth to the cells, and
    keeps the numbers short. Where 16 bits cannot do that they are still taken while rounding is
    under half of ``within``: up to twice the cells, at half the bytes.
    """
    places, kind = math.ceil(math.log2(8.0 * halves / within)), "int16_t"
    # A cell at an end holds some of the curve past it, so its middle may top the peak by ``within``.
    short = math.floor(math.log2(32767.0 / (max(peaks, default=0.0) + within)))
    if places > short and halves * 2.0**-short < within:
        places = short
    elif places > short:
        kind = "int32_t"
    total = abs(parts.intercept) + sum(peaks)
    room = math.floor(30 - math.log2(total)) if total else places
    least = max(8.0 * halves * 2.0**-room, 4.0 * _EXACTNESS_TOLERANCE * parts.size)
    if places > room or within < least:
        raise ValueError(
            f"NEON: within={within:g} is finer than whole numbers of 32 bits hold for predictions of "
            f"this size. Give {_rounded_up(least)} or more, or leave within= out for the exact curves."
        )
    return places, kind


def _rounded_up(value: float) -> str:
    """NEON: ``value`` in six digits, rounded up."""
    return repr(float(Context(prec=6, rounding=ROUND_CEILING).create_decimal(value)))


def _less(x: str, by: int) -> str:
    """NEON: The C for ``x`` less a whole number."""
    return f"{x} {'-' if by >= 0 else '+'} {abs(by)}"


def _line(each: Table, side: int, cell: int, unit: float) -> tuple[str, int]:
    """NEON: A straight side of a curve in whole numbers, counted from ``cell``, and its last cell.

    The slope is a whole number over a power of two, rounded by half at most, so that many cells
    away it costs half a unit; and the slope and the cells are 31 bits each, so 64 hold the product.
    """
    x, (start, level, slope) = each.part.read.name, each.rows[-side, :3].tolist()
    step = slope * 2.0**-each.bits / unit
    shift = min(30 - math.frexp(step)[1], 31)
    value = round((level + ((cell + 0.5) * 2.0**-each.bits - start) * slope) / unit)
    text = f"{value} + {round(math.ldexp(step, shift))} * ((int64_t){_less(x, cell)}) / {2**shift}"
    furthest = cell + 2**shift * (2 * side - 1)
    return f"sum += {text};", max(1 - _WORD, min(_WORD - 1, furthest))


def _adding(each: Table, name: str, unit: float, blank: str) -> tuple[list[str], list[float]]:
    """NEON: The C that adds one curve to the sum, and where its input has an answer."""
    x, count, none = each.part.read.name, len(each.middle), "*no_answer = 1;"
    held = each.part.blank
    tests = [(f"{x} == {blank}", none if math.isnan(held) else f"sum += {round(held / unit)};")]
    add, reach = f"sum += {name}[{_less(x, each.first)}];", [-math.inf, math.inf]
    for side, way in enumerate(past(each.part) if count else ("line", "line")):
        cell, beyond = each.first + side * max(count - 1, 0), f"{x} {'<>'[side]}"
        if way == "level":
            tests.append((f"{beyond} {cell}", f"sum += {name}[{side * (count - 1)}];"))
            continue
        line, last = _line(each, side, cell, unit) if way == "line" else (none, cell)
        tests.append((f"{beyond} {last}", none))
        if way == "line" and count:
            tests.append((f"{beyond} {cell}", line))
        add = add if count else line
        reach[side] = each.origin + (last + side) * 2.0**-each.bits
    chain = [*(f"if ({test}) {{ {do} }}" for test, do in tests), f"{{ {add} }}"]
    return ["\n    else ".join(chain)], reach


def fixed_text(model: Any, parts: Parts, within: float) -> str:
    """NEON: The header with each curve as a table of whole numbers, at most ``within`` from ``predict``."""
    names, f = parts.names, parts.names.function
    curves, slopes, peaks = [], 0, []
    for part in parts.parts:
        if part.by is not None:
            what = f"the curve by factor {part.name!r} as a look-up table"
            raise refuse(what, "Leave within= out for the exact curves, or refit without it.")
        held = [part.blank] if part.curves else [*part.values]
        if part.curves and len(part.curves[0]) == 1:
            slopes += 1
        elif part.curves:
            curves.append(part)
            rows = part.curves[0]
            held += rows[:, 1].tolist()  # a number held at one place has no other values
            if rows[0, 0] < rows[-1, 0]:
                held += [float(end[0]) for end in spread(rows, rows[[0, -1], 0])]
        peaks.append(max((abs(value) for value in held if not math.isnan(value)), default=0.0))
    # Halves of a unit that rounding can cost: one for the sum's start and one for each term; three
    # more for a line, whose slope costs one and whose division two; and one for a number's step.
    lines_too = sum("line" in past(part) for part in curves)
    halves = 1 + len(parts.parts) + 3 * lines_too + 4 * slopes
    places, kind = _unit(parts, peaks, halves, within)
    unit = 2.0**-places
    # Beside rounding, what float64 and the pieces' own check (``_c_parts._pieces``) leave open.
    spare = halves * unit / 2 + _EXACTNESS_TOLERANCE * parts.size
    tables = {each.part.name: each for each in share(curves, within - spare)}
    bound = min(float(_rounded_up(sum(each.gap for each in tables.values()) + spare)), within)

    core, cells, blank = names.own("core"), names.own("cells"), names.own("blank")
    total = "int64_t" if lines_too or slopes else "int32_t"
    lines, given, inputs = [f"{total} sum = {round(parts.intercept / unit)};"], [], []
    lines.append("*no_answer = 0;")
    for part in parts.parts:
        own, i = names.own(part.name), part.read
        if part.curves:
            each = tables.get(part.name) or _slope(part, unit)
            values = each.middle.tolist()
            more, reach = _adding(each, own, unit, blank)
            less = f"({i.name} - {number(each.origin)})" if each.origin else i.name
            scale = number(2.0**each.bits)
            given.append(f"{cells}({less}, {scale})")
            says = f"{i.about}; {core}() takes floor({less} * {scale})"
            if not all(map(math.isinf, reach)):  # the function itself stops or turns a value first
                who = core if i.stops or i.turn else f
                says += (
                    f"; {who}() answers from {reach[0]:.6g} to {reach[1]:.6g}, and beyond has none"
                )
            inputs.append(replace(i, about=says))
        else:
            values, n = [value for value in part.values if not math.isnan(value)], len(i.labels)
            most, row = (
                (f" && {i.name} < {n}", i.name)
                if len(values) == n
                else ("", f"{i.name} < {n} ? {i.name} : {n}")
            )
            more = [
                f"if ({i.name} >= 0{most}) {{ sum += {own}[{row}]; }}",
                "else { *no_answer = 1; }",
            ]
            given.append(f"(int32_t){i.name}")
            inputs.append(i)
        if values:
            lines.append(table(kind, own, [str(round(value / unit)) for value in values]))
        lines += more
    means = {
        links.IdentityLink: "the prediction itself",
        links.LogLink: f"{100 * math.expm1(within):.3g} per cent of the prediction",
    }.get(type(model._link), "the prediction before the inverse link")
    says_top = [
        f"NEON: {f}() is never further than {bound!r} from model.predict() on the scale of the linear",
        f"NEON: predictor ({means}): worked out for every input, not sampled.",
        f"NEON: {core}() is the same model in whole numbers only: it returns the linear predictor in",
        f"NEON: units of {number(unit)}, and sets no_answer to 1 where there is none.",
    ]
    text = top_text(model, replace(parts, inputs=tuple(inputs)), says_top)
    helper, read = reading(parts)
    whole = "".join(f"int32_t {part.read.name}, " for part in parts.parts)
    text += (
        helper
        + f"""
enum {{ {blank} = -{_WORD} - 1 }}; /* NEON: a blank number, as {core}() takes it */
"""
    )
    text += function(total, core, f"{whole}int *no_answer", [*lines, "return sum;"])
    text += f"""
/* NEON: The cell x is in: x times scale, rounded down, or the nearest whole number there is. */
static inline int32_t {cells}(double x, double scale) {{
    double y = x * scale;
    int32_t k;
    if (isnan(x)) return {blank};
    if (y <= -{_WORD}.0) return -{_WORD};
    if (y >= {_WORD}.0) return {_WORD};
    k = (int32_t)y;
    /* NEON: a value just below 0 is in the cell below it, even where the product rounds to 0. */
    return y < k || (x < 0.0 && k == 0) ? k - 1 : k;
}}
"""
    body = ["double eta;", f"{total} sum;", "int no_answer;", *read]
    body.append(f"sum = {core}({', '.join([*given, '&no_answer'])});")
    body.append("if (no_answer) return NAN;")
    body.append(
        f"eta = (double)sum * {number(unit)}{f' + {parts.offset}' if parts.offset else ''};"
    )
    text += function("double", f, arguments(parts), [*body, *mean_lines(model)])
    return text + "\n#endif\n"
