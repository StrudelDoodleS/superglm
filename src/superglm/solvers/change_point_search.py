"""Where a fit's change points land: every combination of positions refitted, and one chosen.

A combination holds one position per change point, in the order they are declared. A position is
a number that grows from the lowest up: a value of the input, or a level's place in its order.
A change point is nested when its rule on one side, the stronger, implies its rule on the other.
A curve that meets the stronger rule over a long stretch meets it over a shorter one too, so the
best fit cannot place such a point, and the longest stretch that fits about as well does. Where
no stretch does, the point takes the position that leaves that rule none.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

type Combination = tuple[float, ...]

#: Told before each refit how many the search has come to, and of how many; raising ends the search.
on_refit: ContextVar[Callable[[int, int], None] | None] = ContextVar("on_refit", default=None)

#: Two stretches this close, relative to their length, are the same length: equally spaced
#: knots differ in the last bit, which must not choose between them.
_SAME_LENGTH = 1e-9


@dataclass(frozen=True)
class Refit:
    """One combination's fit.

    ``rise`` is its criterion less the base fit's. A ``"failed"`` fit does not meet its rules and
    has none; a ``"not_converged"`` one meets them and counts at the value it reached. ``fit`` is
    what the engine needs to publish it; a search holds one per combination.
    """

    state: Literal["converged", "not_converged", "failed"]
    rise: float = math.nan
    fit: Any = None


class Cost(NamedTuple):
    """What a nested change point's stronger rule costs at the combination ``at``.

    ``amount`` is the criterion there above the same fit with the rule given no stretch, in
    the units of ``Outcome.excess``, or None when that fit failed. ``at`` is the combination
    chosen or, where it gives the rule none, the one of the shortest stretch searched.
    """

    at: Combination
    amount: float | None


@dataclass(frozen=True)
class Outcome:
    """What a search found; ``chosen`` and ``reference`` are None when every refit failed.

    Combinations are listed lowest positions first. ``excess`` is the criterion above the best
    in units of the dispersion (``scaled``) or as it is, for every refit that did not fail.
    ``reference`` fits best, and ``tied`` tie with ``chosen``, itself included. ``profiles``
    holds, per change point, the combinations with every other one where it was found.
    ``costs`` is keyed by nested change point, and leaves out one no stretch was fitted for.
    """

    refits: Mapping[Combination, Refit]
    scaled: bool
    reference: Combination | None = None
    chosen: Combination | None = None
    excess: Mapping[Combination, float] = field(default_factory=dict)
    about_as_well: tuple[Combination, ...] = ()
    tied: tuple[Combination, ...] = ()
    profiles: tuple[tuple[Combination, ...], ...] = ()
    costs: Mapping[int, Cost] = field(default_factory=dict)


def search(
    combinations: Collection[Combination],
    refit: Callable[[Combination], Refit],
    *,
    stretches: Mapping[int, Callable[[Combination], float]],
    unasked: Callable[[Combination, int], Refit],
    cutoff: float,
    scale: float,
    tolerance: float,
) -> Outcome:
    """Refit every combination and choose one.

    Among the combinations within ``cutoff`` of the best, each nested change point, in the order
    of ``stretches``, takes its longest stretch; what is left goes to the best criterion among
    those left, and ties (within ``tolerance`` of the cut-off) to the lowest positions.
    ``unasked(combination, point)`` is the fit there with ``point`` where its stronger rule has
    no stretch, for a cost when that is not among the positions searched. ``scale`` is the
    dispersion.
    """
    tell, refits = on_refit.get(), {}
    for i, combination in enumerate(sorted(combinations), 1):
        if tell is not None:
            tell(i, len(combinations))
        refits[combination] = refit(combination)
    scaled = scale > 0.0
    unit = scale if scaled else 1.0
    rises = {c: r.rise for c, r in refits.items() if r.state != "failed"}
    if not rises:
        return Outcome(refits, scaled)

    least = min(rises.values())
    excess = {c: (rise - least) / unit for c, rise in rises.items()}

    def tied_for_best(among: Collection[Combination]) -> list[Combination]:
        bar = min(excess[c] for c in among) + tolerance * cutoff
        return [c for c in among if excess[c] <= bar]

    reference = tied_for_best(excess)[0]
    about_as_well = [c for c in excess if excess[c] <= cutoff]

    left = about_as_well
    for length in stretches.values():
        longest = max(length(c) for c in left)
        left = [c for c in left if math.isclose(length(c), longest, rel_tol=_SAME_LENGTH)]
    tied = tied_for_best(left)
    chosen = tied[0]

    def profile(point: int) -> tuple[Combination, ...]:
        held = chosen[:point] + chosen[point + 1 :]
        return tuple(c for c in refits if c[:point] + c[point + 1 :] == held)

    profiles = tuple(profile(point) for point in range(len(chosen)))
    costs = {}
    for point, length in stretches.items():
        asked = [c for c in profiles[point] if c in excess and length(c) > 0.0]
        if not asked:
            continue
        at = chosen if chosen in asked else min(asked, key=length)
        none = next((c for c in profiles[point] if not length(c) > 0.0), None)
        free = unasked(chosen, point) if none is None else refits[none]
        # Every curve allowed at ``at`` is allowed there, so a fit above it stopped short.
        rise = max(0.0, (rises[at] - free.rise) / unit)
        costs[point] = Cost(at, None if free.state == "failed" else rise)
    return Outcome(
        refits,
        scaled,
        reference=reference,
        chosen=chosen,
        excess=excess,
        about_as_well=tuple(about_as_well),
        tied=tuple(tied),
        profiles=profiles,
        costs=costs,
    )
