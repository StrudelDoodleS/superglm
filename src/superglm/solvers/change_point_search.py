"""Where a fit's change points land: combinations of positions refitted, and one chosen.

A combination holds one position per change point, in the order they are declared. A position is
a number that grows from the lowest up: a value of the input, or a level's place in its order.
A change point is nested when its rule on one side, the stronger, implies its rule on the other.
A curve that meets the stronger rule over a long stretch meets it over a shorter one too, so the
best fit cannot place such a point, and the longest stretch that fits about as well does. Where
no stretch does, the point takes the position that leaves that rule none.

Method: block coordinate descent over coupled change-point blocks (all change points on one term
or shared across terms). Every combination up to ``MAX_COMBINATIONS`` is fitted in full. Above
that limit, the search moves one block at a time and also moves pairs of blocks together or
apart (local combinatorial search: Hazimeh, Mazumder and Radchenko, arXiv:2104.07084), then
restarts from the best fitted combination away from earlier centres. This search can still
miss the best combination.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Collection, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Literal, NamedTuple

type Combination = tuple[float, ...]

#: Callback receiving ``(current, planned_total)`` before each refit (the total can grow during
#: a search over more than ``MAX_COMBINATIONS`` combinations); raising stops the search.
on_refit: ContextVar[Callable[[int, int], None] | None] = ContextVar("on_refit", default=None)

#: Two stretches this close, relative to their length, are the same length: equally spaced
#: knots differ in the last bit, which must not choose between them.
_SAME_LENGTH = 1e-9

#: Exhaustive-search limit: every combination up to this count is fitted, a single coupled block
#: may not exceed it, and a heuristic search starts no new centre once this many fits are done.
MAX_COMBINATIONS = 500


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
    blocks: Mapping[tuple[int, ...], Collection[Combination]],
    refit: Callable[[Combination], Refit],
    *,
    stretches: Mapping[int, Callable[[Combination], float]],
    unasked: Callable[[Combination, int], Refit],
    cutoff: float,
    scale: float,
    tolerance: float,
) -> Outcome:
    """Evaluate candidate combinations across ``blocks`` and select one.

    ``blocks`` maps each tuple of coupled change-point indices to its valid position tuples;
    combinations are Cartesian products across blocks. Up to ``MAX_COMBINATIONS`` total
    combinations are fitted exhaustively; larger grids use :func:`_descend`, so every
    single-block move from ``chosen`` and ``reference`` is fitted.

    Among the combinations within ``cutoff`` of the best, each nested change point, in the order
    of ``stretches``, takes its longest stretch; what is left goes to the best criterion among
    those left, and ties (within ``tolerance`` of the cut-off) to the lowest positions.
    ``unasked(combination, point)`` is the fit there with ``point`` where its stronger rule has
    no stretch, for a cost when that is not among the positions searched. ``scale`` is the
    dispersion.
    """
    tell = on_refit.get()
    refits: dict[Combination, Refit] = {}
    scaled = scale > 0.0
    unit = scale if scaled else 1.0

    def look(combinations: Iterable[Combination]) -> Outcome:
        """Fit any unseen combinations and return the current outcome without profiles or costs."""
        new = sorted(set(combinations).difference(refits))
        known = len(refits) + len(new)
        for i, combination in enumerate(new, len(refits) + 1):
            if tell is not None:
                tell(i, known)
            refits[combination] = refit(combination)
        fitted = dict(sorted(refits.items()))
        rises = {c: r.rise for c, r in fitted.items() if r.state != "failed"}
        if not rises:
            return Outcome(fitted, scaled)

        least = min(rises.values())
        excess = {c: (rise - least) / unit for c, rise in rises.items()}

        def tied_for_best(among: Collection[Combination]) -> list[Combination]:
            bar = min(excess[c] for c in among) + tolerance * cutoff
            return [c for c in among if excess[c] <= bar]

        left = about_as_well = [c for c in excess if excess[c] <= cutoff]
        for length in stretches.values():
            longest = max(length(c) for c in left)
            left = [c for c in left if math.isclose(length(c), longest, rel_tol=_SAME_LENGTH)]
        tied = tied_for_best(left)
        return Outcome(
            fitted,
            scaled,
            reference=tied_for_best(excess)[0],
            chosen=tied[0],
            excess=excess,
            about_as_well=tuple(about_as_well),
            tied=tuple(tied),
        )

    whole = math.prod(map(len, blocks.values())) <= MAX_COMBINATIONS
    out = look(_every(blocks)) if whole else _descend(blocks, look)
    chosen, excess = out.chosen, out.excess
    if chosen is None:
        return out

    def profile(point: int) -> tuple[Combination, ...]:
        held = chosen[:point] + chosen[point + 1 :]
        return tuple(c for c in out.refits if c[:point] + c[point + 1 :] == held)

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
        rise = max(0.0, (refits[at].rise - free.rise) / unit)
        costs[point] = Cost(at, None if free.state == "failed" else rise)
    return replace(out, profiles=profiles, costs=costs)


def _joined(blocks: Iterable[tuple[int, ...]], parts: Iterable[Combination]) -> Combination:
    """Assemble one full combination from each block's selected tuple."""
    at = {i: x for points, part in zip(blocks, parts) for i, x in zip(points, part)}
    return tuple(at[i] for i in range(len(at)))


def _every(blocks: Mapping[tuple[int, ...], Collection[Combination]]) -> Iterable[Combination]:
    return (_joined(blocks, parts) for parts in itertools.product(*blocks.values()))


def _descend(
    blocks: Mapping[tuple[int, ...], Collection[Combination]],
    look: Callable[[Iterable[Combination]], Outcome],
) -> Outcome:
    """Search large block products by moving from successive centres up to ``MAX_COMBINATIONS`` fits.

    Starts at the middle combination, then expands every new ``chosen`` and ``reference``. When
    exhausted below ``MAX_COMBINATIONS`` fits, restarts from the best fitted combination at
    distance at least 2 from all earlier centres, or the next unseen combination if all failed.
    """
    places = {i: sorted({at[k] for at in b}) for ps, b in blocks.items() for k, i in enumerate(ps)}
    go = {_joined(blocks, (sorted(block)[len(block) // 2] for block in blocks.values()))}
    centres: set[Combination] = set()
    while go:
        centres |= go
        out = look(near for c in go for near in _one_move(c, blocks, places))
        go = {c for c in (out.chosen, out.reference) if c is not None} - centres
        if not go and len(out.refits) < MAX_COMBINATIONS:
            away = (c for c in out.excess if all(math.dist(c, x) >= 2.0 for x in centres))
            rest = (c for c in _every(blocks) if c not in out.refits)
            best = min(away, key=out.excess.__getitem__, default=None)
            start = best if out.excess else next(rest, None)
            go = set() if start is None else {start}
    return out


def _one_move(
    centre: Combination,
    blocks: Mapping[tuple[int, ...], Collection[Combination]],
    places: Mapping[int, list[float]],
) -> Iterable[Combination]:
    """Yield all single-block moves from ``centre`` and paired diagonal moves across two blocks.

    Paired moves step one point in each of two blocks in the same or opposite direction by the
    same fraction of each point's candidate range, keeping only valid block tuples.
    """
    for points, block in blocks.items():
        for at in block:
            moved = dict(zip(points, at))
            yield tuple(moved.get(i, x) for i, x in enumerate(centre))
    for one, two in itertools.permutations(blocks, 2):
        for i, j, sign in itertools.product(one, two, (1, -1)):
            ours, theirs = places[i], places[j]
            share = sign * (len(theirs) - 1) / max(1, len(ours) - 1)
            for k, x in enumerate(ours, -ours.index(centre[i])):
                to = theirs.index(centre[j]) + round(share * k)
                if 0 <= to < len(theirs):
                    moved = {i: x, j: theirs[to]}
                    near = tuple(moved.get(n, at) for n, at in enumerate(centre))
                    if all(tuple(near[n] for n in b) in blocks[b] for b in (one, two)):
                        yield near
