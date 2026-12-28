"""What a fit says of a change point: its positions as they print, and its paragraph."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

from superglm.features._change_point_rows import (
    Nesting,
    _strong_and_weak,
    ended_rules,
    holds_throughout,
)
from superglm.features.change_point import Wording
from superglm.features.constraint import (
    CONSTRAINT_KINDS,
    ConstraintSpec,
    _fmt,
    rules_of,
)
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.solvers.change_point_search import MAX_COMBINATIONS

if TYPE_CHECKING:
    from superglm.features.change_point import ChangePoint, FoundChangePoint

_ASKS = {
    "increasing": "rise",
    "decreasing": "fall",
    "convex": "be convex",
    "concave": "be concave",
}
_KINDS = {
    "flat": "level",
    "increasing": "rising",
    "decreasing": "falling",
    "convex": "convex",
    "concave": "concave",
}
_DOES = {
    "increasing": "rises",
    "decreasing": "falls",
    "convex": "is convex",
    "concave": "is concave",
}
_GOES_ON = {
    "increasing": "keep rising",
    "decreasing": "keep falling",
    "convex": "stay convex",
    "concave": "stay concave",
}


def figures_apart(positions: Iterable[float]) -> int:
    """The fewest significant figures, four or more, that print ``positions`` differently."""
    apart = set(positions)
    return next((n for n in range(4, 17) if len({f"{x:.{n}g}" for x in apart}) == len(apart)), 17)


def _joined(words: Iterable[str]) -> str:
    *first, last = words
    return f"{', '.join(first)} and {last}" if first else last


def _where(rule: ConstraintSpec) -> str:
    if None not in rule.stretch:
        return " between two points"
    return " up to a point" if rule.lo is None else " from a point on"


def _requirement(strong: list[ConstraintSpec]) -> tuple[str, str]:
    """What the rules of the stronger side ask, and what that makes of their stretch."""
    flat = strong[0]
    if flat.kind == "flat":
        asks = "start level" if flat.lo is None else "become level"
        return asks if None in flat.stretch else "be level between two points", _KINDS["flat"]
    asked: dict[str, list[str]] = {}
    for rule in strong:
        asked.setdefault(_where(rule), []).append(_ASKS[rule.kind])
    requirement = _joined(_joined(verbs) + where for where, verbs in asked.items())
    return requirement, _joined(_KINDS[rule.kind] for rule in strong)


def throughout(spec: Any, point: ChangePoint, positions: Mapping[ChangePoint, Any]) -> str | None:
    """What the rules ending at ``point`` make of the term's curve on all of its range, if any do."""
    kinds = holds_throughout(spec, point, positions)
    return _joined(_DOES[kind] for kind in kinds) if kinds else None


def wording(
    spec: Any, point: ChangePoint, side: Nesting, positions: Mapping[ChangePoint, Any]
) -> Wording:
    """The words for a nested ``point`` of the term ``spec``, its stronger rule on ``side``.

    Without that rule its stretch takes the other side's, and keeps any other rule of the term
    that holds on all of it with the change points at ``positions``. The shortest stretch is the
    rule's there.
    """
    rules = rules_of(spec)
    strong, weak = _strong_and_weak(ended_rules(spec), point, side)
    if strong[0] not in rules:  # the end of an interaction
        return Wording(None, "interaction-free", None)
    axis = spec._stretch_end_value if isinstance(spec, OrderedCategorical) else float

    def span(rule: ConstraintSpec) -> tuple[float, float]:
        lo, hi = (positions.get(end, end) for end in rule.stretch)
        return -math.inf if lo is None else axis(lo), math.inf if hi is None else axis(hi)

    start, stop = span(strong[0])

    def covers(rule: ConstraintSpec) -> bool:
        lo, hi = span(rule)
        return rule.kind in CONSTRAINT_KINDS and lo <= start and stop <= hi

    there = [*weak, *(rule for rule in rules if rule not in strong and covers(rule))]
    kinds = dict.fromkeys(rule.kind for rule in there)
    if not kinds:
        alternative = "with no rule there"
    elif side == "stronger_above":
        alternative = f"allowed to {_joined(_GOES_ON[kind] for kind in kinds)}"
    else:
        alternative = f"allowed to {_joined(_ASKS[kind] for kind in kinds)} there"
    lo, hi = (None if end is None else _fmt(positions.get(end, end)) for end in strong[0].stretch)
    if lo is None:
        shortest = f"below {hi}"
    else:
        shortest = f"above {lo}" if hi is None else f"from {lo} to {hi}"
    return Wording(*_requirement(strong), alternative, shortest)


def sentences(found: FoundChangePoint) -> Iterator[str]:
    """The paragraph on a change point that a summary prints, a sentence at a time."""

    def at(x: Any) -> str:
        return _fmt(found.shown(x))

    on = f"Change point on {_joined(map(str, found.terms))}"
    n = len(found.candidates)
    span = f"from {at(found.candidates[0])} to {at(found.candidates[-1])}"
    if found.position is None:
        tried = f"{n} searched, {span}"
        if found.combinations > n:
            tried = f"{found.combinations} combinations of positions searched"
        yield f"{on}: no position could be fitted."
        kept = ""
        if found.held_level is not None:
            kept = f", but holds the curve level on {found.held_level.held}, as every position does"
        yield (
            f"No fit could be obtained at any of the {tried}, so this fit leaves out "
            f"{found.rules}{kept}."
        )
        yield from _missed(found)
        return

    words, position = found.wording, at(found.position)
    near = f"within {found.cutoff:g}"
    held = "with the other change points at the positions found"
    others = f", {held}" if found.others else ""
    if n == 1:
        yield f"{on}: {position}, the one position that can be placed {held}."
    elif not found.located:
        every = "Both" if n == 2 else f"All {n}"
        yield f"{on}: the data do not locate it."
        yield f"{every} positions searched, {span}, fit {near} of the best{others}."
    elif words:
        yield f"{on}: {position}, of the {n} positions searched, {span}."
    else:
        yield f"{on}: {position}, the position that fits best of the {n} searched, {span}."
    if words and not found.no_stretch:
        among = f"Among fits required to {words.requirement}, " if words.requirement else ""
        yield f"{among}{position} gives the longest {words.kind} stretch {near} of the best."
    elif words:
        yield _unused(found, words)
    elif not found.located:
        yield f"{position} is the position that fits best."

    if found.range_end and not found.no_stretch:
        where = f"The data put the change point at the end of the range ({position})"
        if not found.located:
            where = "That is the end of the range"
        so = f", so the curve {found.throughout} throughout" if found.throughout else ""
        yield f"{where}{so}."
    elif found.at_end and not found.range_end:
        beyond = found.outside[found.at_end == "highest"]
        further = "; widen within= to search further" if beyond else ""
        yield f"It is the {found.at_end} position searched{further}."
    if found.better_end is not None:
        end = found.better_end
        there = f" with a curve that {end.throughout} throughout" if end.throughout else ""
        yield (
            f"The end of the range ({at(end.position)}), which within= leaves out, fits better by "
            f"{_amount(end.by)}{there}."
        )
    if found.tied:
        tied = _joined(map(at, found.tied))
        yield f"{tied} fit equally well, to the fit's tolerance; the lowest is used."
    if found.changes_nothing:
        yield "The curve has this shape without the rules, so they change nothing."
    if words and words.alternative and not found.no_stretch:
        yield _cost(found.cost, words)
    if found.located:
        listed = ", ".join(map(at, found.about_as_well))
        yield f"Positions that fit about as well ({near}){others}: {listed}."
    yield from _troubles(found, at)
    yield from _missed(found)
    if found.edited_after_fit:
        yield "The search ran before the changes made after the fit."
    yield "Standard errors take the position as given and do not account for the search."


def _amount(cost: float) -> str:
    shown = float(f"{round(cost, 2):.3g}")
    return _fmt(shown) if shown else "nothing"


def _cost(cost: float | None, words: Wording) -> str:
    asked = f"he {words.kind} stretch costs"
    if cost is None:
        return (
            f"What t{asked} is not known: the same curve {words.alternative} could not be fitted."
        )
    return f"T{asked} {_amount(cost)}, against the same curve {words.alternative}."


def _unused(found: FoundChangePoint, words: Wording) -> str:
    """The sentence on a change point that leaves its stronger rule no stretch."""
    said = f"No {words.kind} stretch is used"
    if found.cost is None or words.shortest is None:
        return f"{said}."
    over = f", more than the {found.cutoff:g} allowed" if found.cost > found.cutoff else ""
    return f"{said}: the shortest on offer, {words.shortest}, costs {_amount(found.cost)}{over}."


def _missed(found: FoundChangePoint) -> Iterator[str]:
    """Yield a note when the search evaluated only a subset of all candidate combinations."""
    if found.possible is not None and found.possible > found.combinations:
        yield (
            f"{found.combinations:,} of the {found.possible:,} combinations of positions were "
            "fitted, so a better combination may have been missed; narrow the search with "
            f"within= to {MAX_COMBINATIONS} or fewer to fit every combination."
        )


def _troubles(found: FoundChangePoint, at: Any) -> Iterator[str]:
    """What a fit could not do at some of the positions, or did differently from the rules."""
    ended: dict[str, list[str]] = {}
    for x, state in zip(found.candidates, found.state, strict=True):
        ended.setdefault(state, []).append(at(x))
    if "failed" in ended:
        yield f"No fit could be obtained at {_joined(ended['failed'])}."
    short = ended.get("not_converged", ())
    if len(short) == 1:
        yield f"The fit at {short[0]} did not converge and counts at the value it reached."
    elif short:
        yield (
            f"The fits at {_joined(short)} did not converge and count at the values they reached."
        )
    if found.unplaced:
        reason, _, _ = found.unplaced[0][1].partition("; ")  # past it, advice on a typed position
        first, *more = (at(x) for x, _ in found.unplaced)
        if more:
            yield (
                f"{_joined([first, *more])} could not be placed and were not searched; at {first}, "
                f"{reason}."
            )
        else:
            yield f"{first} could not be placed and was not searched: {reason}."
    never = {x for x, _ in found.unplaced}
    there = [x[found.point] for x, _ in found.left_out if found.point in x]
    apart = sum(position not in never for position in there)
    if apart:
        some, was = ("combination", "was") if apart == 1 else ("combinations", "were")
        yield f"{apart} {some} of positions could not be placed and {was} not searched."
    if found.held_level is not None:
        wide = found.held_level
        ground = f"on {wide.held}"
        if found.figures is not None:
            ground = f"from {at(wide.lo)} to {at(wide.hi)}"
        yield f"The curve is held level {ground}, more than {wide.said} says: {wide.reason}."
    if not found.scaled:
        yield "The fit without these rules has no dispersion, so fits are compared unscaled."


__all__ = ["figures_apart", "sentences", "throughout", "wording"]
