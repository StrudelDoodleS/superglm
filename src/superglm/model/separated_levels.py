"""A fit's separated categorical levels and crossed cells: its disclosure and its record.

A level, or crossed cell, whose rows' responses all sit on the response boundary has no
finite maximum-likelihood effect (``diagnostics.separation``); the build-time scan records
it on the term (``Categorical._separated_levels_at_fit``,
``CategoricalInteraction._separated_cells_at_fit``). The fit keeps every such level and its
coefficient is where the fit stopped. This module reads that one record: it states the
disclosure a fit call makes before it publishes, decides which reported contrasts every
reader leaves blank (one rule, below), and names the coefficients and terms the record
covers for the notices that must not report them twice.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._row_arrays import label_values
from superglm._warn import warn_caller
from superglm.diagnostics.separation import (
    _HELD,
    SeparatedCurve,
    SeparatedLevels,
    SeparatedLine,
    SeparatedSet,
    SeparatedTerm,
    SeparationWarning,
    _cut,
    _unseen_directions,
    dense_directions,
    format_driven_curves,
    format_separated_levels,
    held_lines,
    remedies,
    remedy_kind,
    response_boundaries,
    separated_sets_of,
    take_held_levels,
)
from superglm.distributions import Binomial
from superglm.features.constraint import reaches_interactions
from superglm.features.missing import (
    LEVEL,
    averaged_cells,
    averaged_codes,
    centred_on,
    numbers_of,
    without_level,
)
from superglm.features.numeric import Numeric
from superglm.features.ordered_categorical import OrderedCategorical, resolve_interaction_parent
from superglm.links import LogLink
from superglm.model import fit_method


def separated_labels(spec: Any) -> tuple:
    """The levels, or crossed cells, the build-time scan recorded on ``spec``."""
    return tuple(getattr(spec, "_separated_levels_at_fit", ()) or ()) or tuple(
        getattr(spec, "_separated_cells_at_fit", ()) or ()
    )


def cap_pins(first: Any, second: Any) -> tuple[bool, bool, bool]:
    """Return whether relativity caps bound both crossed factors and their cells on both sides."""
    both = first._held_both_ways(), second._held_both_ways()
    reach = any(own and reaches_interactions(spec) for own, spec in zip(both, (first, second)))
    return *both, reach


def reads_stopped(specs: Mapping[str, Any], name: str) -> bool:
    """Return whether term ``name`` is a numeric term with a separation record or reads one."""
    parents = [specs[parent] for parent in getattr(specs[name], "parent_names", (name,))]
    return any(isinstance(spec, Numeric) and bool(separated_labels(spec)) for spec in parents)


def record_separated_levels(spec: Any, findings=()) -> None:
    """Replace the categorical fit record with the typed labels from this build."""
    spec._separated_levels_at_fit = tuple(label for finding in findings for label in finding.labels)


def record_separated_cells(spec: Any, findings=()) -> None:
    """Replace an interaction spec's separated-cell and occupied-cell records from this build."""
    spec._separated_cells_at_fit = tuple(label for finding in findings for label in finding.labels)
    spec._occupied_cells_at_fit = findings[0].occupied if findings else None


def record_separated_slopes(
    found, specs: Mapping[str, Any], interaction_specs: Mapping[str, Any], frame
) -> list[SeparatedTerm]:
    """Record directions of recession from ``separated_slopes`` on specs and return findings.

    A standalone ``Numeric`` stores its separated value ranges as open intervals; a
    per-level slope stores the observed numeric range and ``[intercept, beta]`` direction
    on the interaction spec. Terms already covered by a level or numeric record are
    omitted from the returned findings.

    An unpenalised curve records each separated end or level individually (``_record_ends``).
    """
    known = {name for name, spec in specs.items() if separated_labels(spec)}
    findings: list[SeparatedTerm] = []
    for item in found:
        if item.place is None:
            name, *more = dict.fromkeys(name for terms in item.terms for name in terms)
            if more or isinstance(specs.get(name), Numeric | None):
                findings += _number_findings(item, specs, interaction_specs, known, frame)
            else:
                findings += _record_ends(item, name, specs[name], frame)
            continue
        for term in {name for terms in item.terms for name in terms}:
            spec = interaction_specs[term]
            number, factor = spec.parent_names
            level = [*spec._non_base, spec._base_level][item.place]
            if level not in spec._separated_ranges:
                x = resolve_interaction_parent(specs[number], frame.column_array(number))[1]
                spec._separated_ranges[level] = float(x[item.read].min()), float(x[item.read].max())
            way = zip(item.at.tolist(), item.directions[:, -1].tolist())
            spec._separated_places.setdefault(level, {}).update(way)
        if level in separated_labels(specs[factor]):
            continue
        for terms, boundary, rows in _carried(item):
            name, kind, label = terms[0], "slopes", level
            if len(terms) > 1:
                kind = "sets"
                name = label = " with ".join(f"'{t}'" for t in terms) + f" at level {level!r}"
            elif separated_labels(specs[interaction_specs[name].parent_names[0]]):
                continue
            findings.append(
                SeparatedTerm(name, kind, boundary, [label], 1, rows=(item.rows[rows],))
            )
    for pair in interaction_specs.values():
        number = specs.get(pair.parent_names[0])
        if isinstance(number, Numeric) and separated_labels(number):
            pair._separated_ranges = {}  # The parent numeric record already bounds every level.
    return findings


def hold_blanks(specs: Mapping, pairs: Mapping, groups: Sequence, design: Any, frame) -> None:
    """NEON: Give blank rows that share a held slope the row ``predict`` reads, in place.

    NEON: The blocks are built before the scan finds the ranges a level's slope is held to.
    """
    for name, pair in pairs.items():
        if not (getattr(pair, "_separated_ranges", None) and pair._blank_shares):
            continue
        number, factor = (
            resolve_interaction_parent(specs[parent], frame.column_array(parent))[1]
            for parent in pair.parent_names
        )
        blank = np.flatnonzero(factor == LEVEL)
        rows = pair.transform(number[blank], factor[blank])
        own = [(g, m) for g, m in zip(groups, design.group_matrices) if g.feature_name == name]
        for group, matrix in own:
            matrix.M[blank] = rows[:, group.start - own[0][0].start : group.end - own[0][0].start]


def set_findings(found, specs, interaction_specs, groups) -> list[SeparatedTerm]:
    """Convert ``separated_sets`` output into one ``SeparatedTerm`` per driven cell, labelled as in REML."""
    from superglm.reml.identified import separated_set_labels

    if found is None:
        return []
    item, sets = found
    every = {**specs, **interaction_specs}
    labels = separated_set_labels(groups, [named for named, _ in sets], every)
    sides = item.moves[np.searchsorted(item.rows, [rows[0] for _, rows in sets]), -1]
    return [
        SeparatedTerm(label, "sets", "one" if side > 0.0 else "zero", [label], len(sets), (rows,))
        for label, (_, rows), side in zip(labels, sets, sides, strict=True)
    ]


def record_separated_sets(
    found, specs: Mapping[str, Any], interaction_specs: Mapping[str, Any], groups
) -> list[SeparatedTerm]:
    """Add ``found`` to its terms' ``_separated_sets_at_fit`` records and return its findings."""
    findings = set_findings(found, specs, interaction_specs, groups)
    if not findings:
        return []
    every = {**specs, **interaction_specs}

    def owner(pin):
        return every[next(g.feature_name for g in groups if g.start <= pin < g.end)]

    item, _ = found
    moves = _record_ways(item, findings, owner)
    # A set moved only by the intercept leaves every row driven; record the constant direction alone.
    still = ~moves[:, :-1].any(axis=1)
    if alone := tuple(f.term for f, by in zip(findings, still, strict=True) if by):
        owner(item.pins[-1])._separated_sets_at_fit += (SeparatedSet(alone, (), {0: 1.0}),)
    return findings


def _record_ways(item, findings, owner) -> NDArray:
    """Record each direction of ``item`` on its pin's owning term and return first-row moves.

    Each recorded direction carries the labels from ``findings`` whose rows it moves; ``owner``
    maps each pinned column index to its spec.
    """
    moves = item.moves[np.searchsorted(item.rows, [f.rows[0][0] for f in findings]).astype(np.intp)]
    for way, (pin, terms) in enumerate(zip(item.pins, item.terms, strict=True)):
        own = tuple(f.term for f, by in zip(findings, moves[:, way], strict=True) if by)
        _record_way(owner(pin), own, terms, item.at, item.directions[:, way])
    return moves


def _record_way(spec, labels, terms, at: NDArray, direction: NDArray) -> None:
    used = np.flatnonzero(direction)
    places = dict(zip(at[used].tolist(), direction[used].tolist(), strict=True))
    record = getattr(spec, "_separated_sets_at_fit", ())
    spec._separated_sets_at_fit = (*record, SeparatedSet(tuple(labels), terms, places))


def _record_ends(item, name, spec, frame) -> list[SeparatedTerm]:
    """Record each separated end or level of an unpenalised curve ``spec`` with its directions.

    An end is a contiguous run of driven values separated by non-driven values and heading towards
    one boundary (all 0 or all 1). Directions are rotated so each moves a single end where
    possible. Returns findings not previously recorded, recording nothing if none are new.
    """
    values, ordered = frame.column_array(name), isinstance(spec, OrderedCategorical)
    if ordered:
        codes, seen = pd.factorize(values[item.rows], use_na_sentinel=False)
        met = np.array([spec._rows_at(seen, [level]) for level in spec._ordered_levels])
        end, known = np.argmax(met, axis=0)[codes], separated_labels(spec)
    else:
        x = numbers_of(spec, values)
        stays = np.unique(x[np.setdiff1d(item.read, item.rows)])
        end = np.searchsorted(stays[~np.isnan(stays)], x[item.rows])
        end[np.isnan(x[item.rows])] = -1  # Blank rows are an end of their own.
        end = 2 * end + (item.moves[:, -1] > 0.0)
        known = [label for its in separated_sets_of({name: spec}, {}) for label in its.labels]
    ends, at = np.unique(end, return_inverse=True)
    findings, labels = [], [[] for _ in ends]
    for _, boundary, rows in _carried(item):
        for i in np.unique(at[rows]):
            own = item.rows[rows & (at == i)]
            label = spec._ordered_levels[ends[i]] if ordered else _span(x[own])
            labels[i].append(label)
            if label not in known:
                kind = _level_kind(spec, [label]) if ordered else "ranges"
                size = len(spec._ordered_levels) if ordered else 1
                findings.append(SeparatedTerm(name, kind, boundary, [label], size, rows=(own,)))
    if not findings:
        return findings
    if ordered:
        record_separated_levels(spec, [SimpleNamespace(labels=known), *findings])
    none = np.zeros((0, len(item.pins)))
    moves = [np.linalg.qr(item.moves[at == i, :-1], mode="r") for i in range(len(ends))]
    rest = [np.vstack([none, *moves[:i], *moves[i + 1 :]]) for i in range(len(ends))]
    turn = np.hstack([_unseen_directions(others) for others in rest])
    turn = np.hstack([turn, _unseen_directions(turn.T)])
    directions = item.directions[:, :-1] @ turn
    size = np.max(np.abs(directions), axis=0)
    far = np.array([np.linalg.norm(own @ turn, axis=0) for own in moves])
    far = _cut(far, np.max(far, axis=0))
    for way, direction in enumerate(_cut(directions / size, 1.0).T):
        told = (
            [] if ordered else [label for i in np.flatnonzero(far[:, way]) for label in labels[i]]
        )
        _record_way(spec, told, (name,), item.at, direction)
    return findings


def clear_separated_sets(specs: Mapping[str, Any], interaction_specs: Mapping[str, Any]) -> None:
    """Clear every separated-set direction recorded on ``specs`` and ``interaction_specs``."""
    for spec in (*specs.values(), *interaction_specs.values()):
        if getattr(spec, "_separated_sets_at_fit", ()):
            spec._separated_sets_at_fit = ()


def _carried(item) -> Iterator[tuple[tuple[str, ...], str, NDArray]]:
    """Yield ``(terms, boundary, row_mask)`` for rows ``item`` drives towards each response boundary."""
    for terms, side in product(dict.fromkeys(item.terms), (-1.0, 1.0)):
        own = [mine == terms for mine in item.terms] + [False]
        rows = item.leaves & item.moves[:, own].any(axis=1) & (side * item.moves[:, -1] > 0.0)
        if rows.any():
            yield terms, "zero" if side < 0.0 else "one", rows


def _number_findings(
    item, specs: Mapping[str, Any], interaction_specs: Mapping[str, Any], known, frame
) -> Iterator[SeparatedTerm]:
    """Build findings for numeric terms, recording open intervals on standalone ``Numeric`` specs.

    Terms already in ``known`` and products of recorded numeric terms are skipped.
    """
    for terms, boundary, rows in _carried(item):
        leaves, spec = item.rows[rows], specs.get(terms[0]) if len(terms) == 1 else None
        name = label = " with ".join(f"'{term}'" for term in terms)
        if not isinstance(spec, Numeric):  # Joint set of numbers or a numeric interaction.
            pair = interaction_specs.get(terms[0]) if len(terms) == 1 else None
            parents = getattr(pair, "parent_names", ())
            if not any(separated_labels(specs[parent]) for parent in parents):
                yield SeparatedTerm(name, "sets", boundary, [label], 1, rows=(leaves,))
            continue
        if terms[0] in known:
            continue
        whole = numbers_of(spec, frame.column_array(terms[0]))
        label = _span(whole[leaves])
        if len(item.terms) > 1:
            yield SeparatedTerm(name, "sets", boundary, [f"{name} {label}"], 1, rows=(leaves,))
            continue
        edge = -float(item.directions[0, 0]) if item.at[0] == 0 else 0.0
        up = (item.directions[-1, -1] > 0.0) == (boundary == "one")
        record = vars(spec).setdefault("_separated_levels_at_fit", {})
        record[label] = (edge, np.inf) if up else (-np.inf, edge)
        rest = whole[np.setdiff1d(item.read, leaves)]
        occupied = 1 + np.unique(rest[~np.isnan(rest)]).size
        yield SeparatedTerm(terms[0], "values", boundary, [label], occupied, rows=(leaves,))


def _span(values: NDArray) -> str:
    """Format the min-to-max range of ``values``, or ``LEVEL`` when all entries are missing."""
    if np.isnan(values).all():
        return LEVEL
    low, high = (f"{end.reduce(values):.12g}" for end in (np.fmin, np.fmax))
    return low if low == high else f"{low} to {high}"


def unnamed_curves(curves, specs: Mapping[str, Any]) -> list[SeparatedCurve]:
    """Return ``curves`` excluding levels already recorded on their parent factor."""

    def named(curve) -> bool:
        factor = curve.term.removeprefix(f"{curve.covariate}:")
        return factor in specs and curve.level in separated_labels(specs[factor])

    return [curve for curve in curves if not named(curve)]


def _level_kind(spec, labels=()) -> str:
    """Return the ``diagnostics.separation.NOUNS`` key of a main effect's separated ``labels``.

    Ordered levels on a curve map to ``"levels"`` like a factor's; off-curve specials map to
    ``"specials"``.
    """
    if spec._term_kind == "ordered":
        return "specials" if set(labels) <= set(spec._special_display) else "levels"
    return "values" if spec._term_kind == "numeric" else "levels"


def predicted_separated_levels(name, spec, values: NDArray) -> tuple[str, str] | None:
    """Return ``(kind, label_text)`` for recorded separated labels reached by ``values``, or ``None``."""
    met = spec._predicted_levels(values)
    named = [label for label in separated_labels(spec) if label in met]
    kind = _level_kind(spec, named)
    noun = "values" if kind == "values" else "levels"
    text = f"{name!r} {noun} {', '.join(map(str, named))}"
    return (remedy_kind(kind, spec), text) if named else None


def _has_ranges(spec) -> bool:
    """Return whether ``spec`` records separated numeric ranges rather than discrete levels."""
    return getattr(spec, "_term_kind", "") in ("piecewise", "polynomial")


def _own_ways(groups, name, spec, values) -> tuple[list[SeparatedSet], NDArray]:
    """Return single-term recorded directions for curve ``name`` and their row-movement mask.

    Evaluates ``spec`` on raw ``values`` and flags rows each direction moves past
    ``PREDICTION_TOLERANCE``.
    """
    from superglm.model.estimability_ops import PREDICTION_TOLERANCE

    ways = [its for its in getattr(spec, "_separated_sets_at_fit", ()) if its.terms == (name,)]
    if not ways:
        return ways, np.zeros((len(values), 0), dtype=bool)
    at = [0, *(1 + j for g in groups if g.feature_name == name for j in range(g.start, g.end))]
    rows = np.pad(spec.transform(values), ((0, 0), (1, 0)), constant_values=1.0)
    size = PREDICTION_TOLERANCE * (1.0 + np.linalg.norm(rows, axis=1))
    moves = rows @ np.array([[its.places.get(j, 0.0) for its in ways] for j in at])
    return ways, np.abs(moves) > size[:, None]


def predicted_ranges(groups, name, spec, values: NDArray) -> dict[str, NDArray]:
    """Return each recorded range of an unpenalised curve mapped to the rows of ``values`` it moves.

    Ranges reached by no row of ``values`` are omitted.
    """
    if not _has_ranges(spec):
        return {}
    ways, moved = _own_ways(groups, name, spec, values)
    found: dict[str, NDArray] = {}
    for its, rows in zip(ways, moved.T, strict=True):
        for label in its.labels if rows.any() else ():
            found[label] = rows | found.get(label, False)
    return found


def release_hand_set(groups, name, spec, values: NDArray, levels: Collection[str]) -> None:
    """Remove hand-edited values or levels from ``spec``'s separation records, keeping the rest.

    Drops both recorded labels and single-term directions moved by the edited numeric ``values``
    or data-spelled ``levels``.
    """
    from superglm.features.grouping import read_at

    if isinstance(spec, Numeric):
        vars(spec).pop("_separated_levels_at_fit", None)
        return
    grouping = getattr(spec, "_grouping", None)
    members = {} if grouping is None else grouping.group_to_originals

    def settled(level) -> bool:
        return any(str(own) in levels for own in members.get(level, [level]))

    if held := separated_labels(spec):
        record_separated_levels(
            spec, [SimpleNamespace(labels=[label for label in held if not settled(label)])]
        )
    if isinstance(spec, OrderedCategorical):
        values = read_at(spec, [level for level in spec._ordered_levels if settled(level)])
    if len(values) and getattr(spec, "_separated_sets_at_fit", ()):
        ways, moved = _own_ways(groups, name, spec, values)
        gone = [its for its, by in zip(ways, moved.any(axis=0), strict=True) if by]
        spec._separated_sets_at_fit = tuple(
            its for its in spec._separated_sets_at_fit if its not in gone
        )


def predicted_beyond(name, spec, values: NDArray) -> str | None:
    """Return a count string for ``values`` clamped to the last off-boundary value, or ``None``."""
    if not isinstance(spec, Numeric):
        return None
    x, read = numbers_of(spec, values), spec._centred_values(values)
    rows = np.flatnonzero((x < read) | (x > read))
    side = "" if not rows.size else "above" if x[rows[0]] > read[rows[0]] else "below"
    return f"{name!r}: {rows.size} {side} {read[rows[0]]:.12g}" if rows.size else None


def warn_separated_predictions(
    hits, beyond: list[str], driven: Sequence[str] = (), *, caps: bool = False
) -> None:
    """Emit one ``SeparationWarning`` for a prediction call naming separated hits, clamped rows, and driven ranges.

    ``hits`` holds ``(kind, text)`` pairs per term; ``beyond`` lists clamped-value counts;
    ``driven`` lists counts of rows landing on boundary-driven curve ranges;
    ``caps`` controls whether fit-time cap remedies are included.
    """
    said = []
    if hits:
        kinds, named = zip(*hits)
        said.append(
            "These rows reach levels, values or crossed cells whose training rows all had "
            "a response of 0, or all of 1, or none of 0, so the data give their effect no finite estimate: "
            + "; ".join(named)
            + ". Their predictions use the fitted value, which is where the fit stopped, not "
            "an estimate. " + remedies(kinds, caps=caps)
        )
    if beyond:
        said.append(
            "Rows past the last value with responses off the boundary are read at that value: "
            + "; ".join(beyond)
            + "."
        )
    if driven:
        said.append(
            "Rows fall on a range where the fit drove the curve to a boundary; smoothing, not the "
            "data, sets their predictions: " + "; ".join(driven) + "."
        )
    if said and _HELD.get() is None:
        warn_caller(" ".join(said), SeparationWarning)


def separated_terms(model) -> set[str]:
    """Return the term names (including parents) carrying a recorded level, cell or slope."""
    terms = {name for name, spec in model._specs.items() if separated_labels(spec)}
    for name, spec in model._interaction_specs.items():
        if separated_labels(spec) or getattr(spec, "_separated_places", ()):
            terms.update({name, *spec.parent_names})
    sets = separated_sets_of(model._specs, model._interaction_specs)
    return terms.union(*(its.terms for its in sets))


# ── which reported contrasts the healthy rows leave undetermined ─────────────
#
# A separated level's rows sit on the response boundary, and the likelihood rises
# without bound along any direction that moves those rows' predictor toward it and
# leaves every other row's alone.  A reported contrast ``c' beta`` is determined by
# the fit only when no such direction moves it: when ``c`` lies in the row space of
# the design restricted to the healthy rows (positive weight, in no recorded level or
# cell).  That is Lenth's estimability test (``model.estimability_ops``, R's
# ``predict.lm``) on those rows: ``||c' N|| > tol ||c||`` flags ``c``, with ``N`` an
# orthonormal basis of the restricted design's null space and ``tol`` the same
# ``PREDICTION_TOLERANCE``.  Healthy contrasts keep their numbers.
#
# Each recorded term gives one block, the coordinates a separating direction can
# reach: the term, its categorical parents (a crossed term's), and the intercept.
# ``Categorical`` and ``CategoricalInteraction`` columns carry no quadratic penalty,
# and a term a selection penalty targets is exempt from the scan, so a block's penalty
# adds no rows.  Coordinates run over ``[beta, intercept]``: the intercept is index
# ``p``.  A treatment-coded level's block is read from its labels: beside a healthy
# base, each separated level's own column is a direction on its own; a separated base
# adds the one direction that moves the intercept against every healthy level.  A
# crossed term's block is read from its healthy occupied cells' treatment-coded
# structure, a bipartite graph of its levels (``_cross_null``).  A reader builds the blocks once
# (``separation_flags``) and tests only the terms a block holds; no other term's
# levels are read.


@dataclass(frozen=True)
class _Record:
    """The separated labels a fit's readers test against, by term.

    ``occupied`` holds a crossed term's occupied cells, base row and column included.  A
    model saved before the build recorded them holds ``None`` there, and its separated
    cells give no flags: the readers keep the figures they had until it is refitted.
    """

    levels: dict[str, frozenset]
    cells: dict[str, frozenset]
    occupied: dict[str, frozenset | None]
    bounded: dict[str, tuple[bool, bool, bool]]


def _spec_record(specs: dict, interaction_specs: dict) -> _Record:
    """What the build-time scan recorded on the specs."""
    levels = {
        name: frozenset(getattr(spec, "_separated_levels_at_fit", ()) or ())
        for name, spec in specs.items()
    }
    occupied = {}
    for name, spec in interaction_specs.items():
        held = getattr(spec, "_occupied_cells_at_fit", None)
        occupied[name] = None if held is None else frozenset(map(tuple, held))
    cells = {
        name: frozenset(map(tuple, getattr(spec, "_separated_cells_at_fit", ()) or ()))
        for name, spec in interaction_specs.items()
        if occupied[name] is not None
    }
    bounded = {
        name: tuple(getattr(spec, "_bounded_groups_at_fit", (False, False, False)))
        for name, spec in interaction_specs.items()
    }
    return _Record(
        levels={name: held for name, held in levels.items() if held},
        cells={name: held for name, held in cells.items() if held},
        occupied=occupied,
        bounded=bounded,
    )


@dataclass(frozen=True)
class _Block:
    """One recorded term's separating directions over ``[beta, intercept]``.

    Each coordinate in ``free`` is one on its own; ``null`` is an orthonormal basis of
    the rest over the coordinates ``columns``.  ``terms`` names the terms it holds.
    """

    terms: frozenset
    free: NDArray
    columns: NDArray
    null: NDArray


@dataclass(frozen=True)
class SeparationFlags:
    """A fit's blocks (module comment above), built once for one reader call."""

    record: _Record
    blocks: tuple[_Block, ...]
    width: int  # the coordinates ``[beta, intercept]``

    def of(self, name: str) -> list[_Block]:
        """The blocks that hold term ``name``'s columns."""
        return [block for block in self.blocks if name in block.terms]

    def coefficients(self) -> NDArray:
        """Over ``[beta, intercept]``: each coefficient a separating direction moves."""
        from superglm.model.estimability_ops import PREDICTION_TOLERANCE

        flags = np.zeros(self.width, dtype=bool)
        for block in self.blocks:
            flags[block.free] = True
            flags[block.columns] |= np.linalg.norm(block.null, axis=1) > PREDICTION_TOLERANCE
        return flags


def _term_group(groups, name: str, width: int):
    """``name``'s one group, its blank-row level aside, when it is ``width`` columns wide, else ``None``."""
    found = [group for group in without_level(groups) if group.feature_name == name]
    return found[0] if len(found) == 1 and found[0].size == width else None


def own_columns(groups, name: str, spec) -> dict:
    """Return ``{level: beta_index}`` for levels of ``name`` that have their own coefficient.

    Covers non-base levels of a ``Categorical`` and active special levels of an
    ``OrderedCategorical``; levels with no fitted column are omitted.
    """
    if isinstance(spec, OrderedCategorical):
        levels = spec._fitted_specials
        found = [g for g in groups if g.feature_name == name and g.subgroup_type == "special"]
        group = found[0] if found else None
    else:
        levels, group = spec._non_base, _term_group(groups, name, len(spec._non_base))
    return {} if group is None else {level: group.start + j for j, level in enumerate(levels)}


_NONE = np.zeros(0, dtype=np.intp)


def _level_block(name: str, spec, at: dict, held: frozenset, intercept: int) -> _Block | None:
    """Build a treatment-coded term's separation block from its recorded labels and ``own_columns`` map ``at``."""
    free = np.array([at[level] for level in held if level in at], dtype=np.intp)
    columns, null = _NONE, np.zeros((0, 1))
    if spec._base_level in held and not isinstance(spec, OrderedCategorical):
        # no base row: the intercept less every healthy level's column moves no healthy row
        healthy = [at[level] for level in spec._non_base if level not in held]
        columns = np.array([intercept, *healthy], dtype=np.intp)
        null = np.full((len(columns), 1), -1.0 / np.sqrt(len(columns)))
        null[0, 0] = -null[0, 0]
    return _Block(frozenset({name}), free, columns, null) if free.size or columns.size else None


def _slopes(interaction_specs: Mapping[str, Any], groups=(), factor: str = "") -> list[tuple]:
    """Return ``(term, level, places)`` for recorded per-level slopes.

    When ``factor`` is given, filter to slopes sharing at least one column of ``factor``
    in ``groups``.
    """
    own = {1 + j for g in groups if g.feature_name == factor for j in range(g.start, g.end)}
    return [
        (name, level, places)
        for name, spec in interaction_specs.items()
        for level, places in (getattr(spec, "_separated_places", None) or {}).items()
        if not factor or own.intersection(places)
    ]


def _free_block(terms, places, intercept: int) -> _Block:
    """Build a ``_Block`` whose ``[intercept, beta]`` indices in ``places`` all vary freely."""
    free = np.array([place - 1 if place else intercept for place in places], dtype=np.intp)
    return _Block(frozenset(terms), free, _NONE, np.zeros((0, 1)))


def _cross_null(
    node_row: NDArray,
    node_col: NDArray,
    cross: NDArray,
    n1: int,
    n2: int,
    width: int,
    bounded: tuple[bool, bool, bool] = (False, False, False),
    sep_row: NDArray | None = None,
    sep_col: NDArray | None = None,
):
    """``(free, kept, N)``: the null space of a crossed block's healthy indicator rows.

    Coordinates: ``0`` the intercept, ``1..n1`` and the next ``n2`` the parents', then the
    cross's. A healthy cell has ones at ``0``, ``node_row`` (``0`` on the base row),
    ``node_col`` (``1 + n1 + n2`` on the base column) and its column ``cross`` (``-1``:
    none). ``bounded = (pin_a, pin_b, pin_c)`` merges pinned parent nodes to their base
    and ignores cross columns under ``pin_c``. With ``sep_row`` and ``sep_col``, keeps
    only components touched by a separated cell across distinct components, excluding
    ``ker X_all`` collinearities.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from superglm.diagnostics.separation import _pinning_edges

    offset = 1 + n1 + n2  # the first cross column, and the base column's node
    pin_c = bounded[2]
    edge = np.ones(len(cross), dtype=bool) if pin_c else (cross < 0)
    pin_r, pin_col = _pinning_edges(n1, n2, bounded)
    rows = np.concatenate([pin_r, node_row[edge]])
    cols = np.concatenate([pin_col, node_col[edge]])
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(offset + 1, offset + 1))
    _, label = connected_components(graph, directed=False)
    if pin_c:
        free = _NONE
    else:
        held = np.zeros(width, dtype=bool)
        held[cross[~edge]] = True
        free = np.flatnonzero(~held[offset:]) + offset
    if sep_row is not None and sep_col is not None:
        sr, sc = label[sep_row], label[sep_col]
        diff = sr != sc
        components = np.setdiff1d(np.union1d(sr[diff], sc[diff]), label[offset])
    else:
        components = np.setdiff1d(np.unique(label), label[offset])
    if not components.size:
        return free, _NONE, np.zeros((0, 0))
    on = label[:, None] == components[None, :]  # node x component
    x, y = on[: n1 + 1].astype(float), -on[n1 + 1 : offset].astype(float)
    directions = np.zeros((width, components.size))
    directions[0] = x[0]
    directions[1 : n1 + 1] = x[1:] - x[0]
    directions[n1 + 1 : offset] = y
    cells = ~edge
    if cells.any():
        y_at = np.vstack([y, np.zeros((1, components.size))])  # the base column's y is 0
        directions[cross[cells]] = -(x[node_row[cells]] + y_at[node_col[cells] - n1 - 1])
    kept = np.flatnonzero(np.any(directions != 0.0, axis=1))
    return free, kept, np.linalg.qr(directions[kept])[0]


def _cross_block(name: str, spec, specs: dict, groups, record: _Record, intercept: int):
    """A crossed term's block, from its healthy occupied cells (``_cross_null``)."""
    from superglm.features.categorical import Categorical

    first, second = (specs.get(parent) for parent in spec.parent_names)
    if not (isinstance(first, Categorical) and isinstance(second, Categorical)):
        return None
    parts = [
        _term_group(groups, parent, len(parent_spec._non_base))
        for parent, parent_spec in zip(spec.parent_names, (first, second), strict=True)
    ]
    cross = _term_group(groups, name, len(spec._pairs))
    if any(group is None for group in parts) or cross is None:
        return None
    group1, group2 = parts
    offset = 1 + group1.size + group2.size
    at1 = {level: 1 + j for j, level in enumerate(first._non_base)}
    at2 = {level: 1 + group1.size + j for j, level in enumerate(second._non_base)}
    index1 = {level: i for i, level in enumerate(first._levels)}
    index2 = {level: j for j, level in enumerate(second._levels)}
    occupied = record.occupied[name]
    if occupied is None:  # saved before the build recorded them: no flags (``_Record``)
        return None
    held = record.cells[name]
    # a row of a separated parent level is not a healthy row of the cross either
    out1, out2 = (
        {*record.levels.get(spec.parent_names[0], ()), *first._pinned_levels},
        {*record.levels.get(spec.parent_names[1], ()), *second._pinned_levels},
    )

    def mask(cells) -> NDArray:
        found = np.zeros((len(index1), len(index2)), dtype=bool)
        for a, b in cells:
            if a in index1 and b in index2:
                found[index1[a], index2[b]] = True
        return found

    # NEON: A model saved by an earlier release lists averaged blank rows among its cells.
    occ = mask(occupied) & ~averaged_cells(first, second, (len(index1), len(index2)))
    healthy = occ & ~mask(held)
    healthy[[index1[a] for a in out1 if a in index1]] = False
    healthy[:, [index2[b] for b in out2 if b in index2]] = False
    column = np.full(healthy.shape, -1, dtype=np.intp)
    grid = spec._all_pairs or spec._pairs
    emitted = np.arange(len(grid)) if spec._grid_to_col is None else spec._grid_to_col
    for (a, b), g in zip(grid, emitted, strict=True):
        if g >= 0:
            column[index1[a], index2[b]] = offset + g
    row_nodes = np.array([at1.get(a, 0) for a in first._levels], dtype=np.intp)
    col_nodes = np.array([at2.get(b, offset) for b in second._levels], dtype=np.intp)
    i, j = np.nonzero(healthy)
    si, sj = np.nonzero(occ & ~healthy)
    columns = np.array(
        [
            intercept,
            *range(group1.start, group1.end),
            *range(group2.start, group2.end),
            *range(cross.start, cross.end),
        ],
        dtype=np.intp,
    )
    bounded = record.bounded.get(name, (False, False, False))
    free, kept, null = _cross_null(
        row_nodes[i],
        col_nodes[j],
        column[i, j],
        group1.size,
        group2.size,
        len(columns),
        bounded,
        row_nodes[si],
        col_nodes[sj],
    )
    if not (free.size or kept.size):
        return None
    return _Block(frozenset({name, *spec.parent_names}), columns[free], columns[kept], null)


def separation_flags(
    groups, specs: dict, interaction_specs: dict, record: _Record | None = None
) -> SeparationFlags | None:
    """The blocks a fit's record gives its readers; ``None`` when nothing is recorded.

    A reader that tests several terms, or one term twice, builds this once and passes it.
    """
    from superglm.features.interaction import CategoricalInteraction
    from superglm.features.random_effect import is_free_factor

    record = _spec_record(specs, interaction_specs) if record is None else record
    intercept = max((group.end for group in groups), default=0)
    blocks = [
        _free_block({name, *interaction_specs[name].parent_names}, places, intercept)
        for name, _, places in _slopes(interaction_specs)
    ]
    for its in separated_sets_of(specs, interaction_specs):
        columns = np.array([place - 1 if place else intercept for place in its.places])
        null = np.array(list(its.places.values()))[:, None]
        blocks.append(_Block(frozenset(its.terms), _NONE, columns, null / np.linalg.norm(null)))
    if not (record.levels or record.cells or blocks):
        return None
    for name, held in record.levels.items():
        spec = specs.get(name)
        coded = isinstance(spec, OrderedCategorical) or is_free_factor(spec)
        at = own_columns(groups, name, spec) if coded else {}
        block = _level_block(name, spec, at, held, intercept) if at else None
        if isinstance(sides := getattr(spec, "_separated_levels_at_fit", ()), dict):
            # Numeric slope always separates; intercept moves too unless 0 lies in the separated range.
            at_zero = all(0.0 in interval for interval in sides.values())
            place = 1 + _term_group(groups, name, 1).start
            block = _free_block({name}, [place] if at_zero else [0, place], intercept)
        if block is not None:
            blocks.append(block)
    for name in record.cells:
        spec = interaction_specs.get(name)
        block = (
            _cross_block(name, spec, specs, groups, record, intercept)
            if isinstance(spec, CategoricalInteraction)
            else None
        )
        if block is not None:
            blocks.append(block)
    return SeparationFlags(record, tuple(blocks), intercept + 1)


def _moved(blocks: list[_Block], column: NDArray, weight: NDArray | None = None) -> NDArray:
    """Which of a term's reported contrasts a block's separating directions move.

    Row ``i``'s contrast is its coefficient ``e_column[i]`` (zero for ``-1``, no column),
    less ``sum_k weight[k] e_column[k]`` when ``weight`` is given (a centred report's
    mean).  Lenth's test per block, read from the block's rows at the term's columns, so
    no contrast matrix is formed.
    """
    from superglm.model.estimability_ops import PREDICTION_TOLERANCE

    has = column >= 0
    weight = np.zeros(len(column)) if weight is None else np.where(has, weight, 0.0)
    square = float(np.sum(weight**2))
    size = np.sqrt(np.maximum(has * (1.0 - 2.0 * weight) + square, 0.0))
    moved = np.zeros(len(column), dtype=bool)
    for block in blocks:
        free = has & np.isin(column, block.free)
        share = free * (1.0 - 2.0 * weight) + float(np.sum(weight[free] ** 2))
        if block.columns.size:
            position = np.full(max(block.columns.max(), column.max(initial=-1)) + 1, -1)
            position[block.columns] = np.arange(block.columns.size)
            at = np.where(has, position[np.maximum(column, 0)], -1)
            reach = np.where((at >= 0)[:, None], block.null[np.maximum(at, 0)], 0.0)
            share = share + np.sum((reach - weight @ reach) ** 2, axis=1)
        moved |= np.sqrt(np.maximum(share, 0.0)) > PREDICTION_TOLERANCE * size
    return moved


def separated_coefficients(
    groups, specs: dict, interaction_specs: dict, *, flags: SeparationFlags | None = None, held=None
) -> NDArray | None:
    """Which coefficients' Wald statistics a recorded separated level or cell voids.

    Over ``[beta, intercept]`` (the intercept last); ``None`` when nothing is recorded.
    A coefficient is its own contrast ``e_j``: a separated level's own, every
    contrast against a separated base, a parent's main effect beside a separated cell
    in its base row or column, the intercept when it moves. ``held`` supplies the
    directions held by REML (``PIRLSResult.held_directions``), covering joint sets
    across multiple terms.
    """
    flags = separation_flags(groups, specs, interaction_specs) if flags is None else flags
    voids = None if flags is None else flags.coefficients()
    if held is None:
        return voids
    moved = np.roll(np.asarray(abs(held).sum(axis=1)).ravel() > 0.0, -1)
    return moved if voids is None else voids | moved


def _moved_rows(blocks: list[_Block], columns: NDArray, rows: NDArray) -> NDArray:
    """Return which contrast ``rows`` over ``columns`` are moved by any block in ``blocks``."""
    from superglm.model.estimability_ops import PREDICTION_TOLERANCE

    size, moved = np.linalg.norm(rows, axis=1), np.zeros(len(rows), dtype=bool)
    for block in blocks:
        width = 1 + max(columns.max(), block.columns.max(initial=0))
        null = np.zeros((width, block.null.shape[1]))
        null[block.columns] = block.null
        along = np.hstack([rows[:, np.isin(columns, block.free)], rows @ null[columns]])
        moved |= np.linalg.norm(along, axis=1) > PREDICTION_TOLERANCE * size
    return moved


def intercept_moves(flags: SeparationFlags | None, contrast: NDArray) -> bool:
    """Return whether a recorded direction moves the intercept at the ordered terms' base levels.

    ``contrast`` gives the coefficient weights from ``ordered_reference_beta_contrast``.
    """
    if flags is None:
        return False
    row = np.append(contrast, 1.0)[None]
    return bool(_moved_rows(list(flags.blocks), np.arange(flags.width), row)[0])


def level_flags(
    groups,
    specs: dict,
    interaction_specs: dict,
    name: Any,
    levels,
    *,
    centering: str = "native",
    flags: SeparationFlags | None = None,
) -> tuple[NDArray | None, NDArray | None]:
    """Return ``(flags, centre)`` for a free factor or ``OrderedCategorical`` term's levels, each ``None`` when moot.

    Covers ``Categorical``, ``RandomEffect`` with smoothing fixed at zero,
    ``OrderedCategorical`` (where only off-curve special levels carry separate coefficients), and
    ``Piecewise`` (whose ``levels`` are its knots). ``flags`` marks levels reported blank:
    recorded separated levels and levels whose reported contrast a separating direction moves
    (against the base, or against the mean under ``centering="mean"``). ``centre`` marks the
    levels a mean-centred report centres on: the largest group whose pairwise contrasts are
    determined, breaking ties in favour of the base's group. Every centred contrast is reported
    blank where the base is recorded: their covariance is a difference of entries that drift to
    about ``1e14``. ``flags=`` takes the reader's ``separation_flags``.
    """
    from superglm.features.grouping import read_at
    from superglm.features.piecewise import Piecewise
    from superglm.features.random_effect import is_free_factor
    from superglm.inference._term_covariance import knot_map

    spec = specs.get(name)
    on_curve = isinstance(spec, OrderedCategorical | Piecewise)
    if not (on_curve or is_free_factor(spec)):
        return None, None
    levels = list(levels)
    valued = None if isinstance(spec, Piecewise) else centred_on(spec, len(levels))
    flags = separation_flags(groups, specs, interaction_specs) if flags is None else flags
    held = frozenset() if flags is None else flags.record.levels.get(name, frozenset())
    held |= {level for _, level, _ in _slopes(interaction_specs, groups, name)}
    blocks = [] if flags is None else flags.of(name)
    if not (blocks or (held and not on_curve)):
        return None, valued
    if on_curve and flags is not None:
        # A level on a curve has no column of its own: it is read from its row of the design.
        ordered = isinstance(spec, OrderedCategorical)
        rows = spec.transform(read_at(spec, levels)) if ordered else knot_map(spec)
        its = [g for g in (groups if ordered else without_level(groups)) if g.feature_name == name]
        columns = np.concatenate([np.arange(g.start, g.end) for g in its])
        base = levels.index(spec._base_level) if ordered else spec._base_index
        # It runs off where the term's own directions move it with the intercept.
        alone = [block for block in blocks if block.terms == {name}]
        whole = np.pad(rows, ((0, 0), (0, 1)), constant_values=1.0)
        recorded = _moved_rows(alone, np.append(columns, flags.width - 1), whole)
        base_held = recorded[base]

        def moved(weight=None, by=blocks):
            centre = rows[base] if weight is None else weight @ rows
            return _moved_rows(by, columns, rows - centre)

    else:
        at = own_columns(groups, name, spec)
        recorded = np.fromiter((level in held for level in levels), dtype=bool, count=len(levels))
        column = np.fromiter(
            (at.get(level, -1) for level in levels), dtype=np.intp, count=len(levels)
        )
        base_held = spec._base_level in held

        def moved(weight=None, by=blocks):
            return _moved(by, column, weight)

    against_base = recorded | moved()
    valued = np.ones(len(levels), dtype=bool) if valued is None else valued
    centre, left = valued & ~against_base, valued & against_base & ~recorded
    # Levels with determined pairwise contrasts form one group; centre on the largest such group.
    # Unrecorded levels stay free in a block only when the base's slope shifts all others equally.
    ways = [replace(block, free=_NONE) for block in blocks]
    while np.count_nonzero(left) > np.count_nonzero(centre):
        own = left & ~moved(1.0 * (np.arange(len(levels)) == np.argmax(left)), ways)
        centre = own if np.count_nonzero(own) > np.count_nonzero(centre) else centre
        left &= ~own
    centre_on = centre if centre.any() and not centre.all() else None
    if centering != "mean":
        out = against_base
    elif base_held:
        out = np.ones(len(levels), dtype=bool)
    else:
        mean_over = centre if centre_on is not None else np.ones(len(levels), dtype=bool)
        out = recorded | moved(mean_over / np.count_nonzero(mean_over))
    return (out if out.any() else None), centre_on


def pair_flags(
    groups,
    specs: dict,
    interaction_specs: dict,
    name: str,
    pairs,
    *,
    flags: SeparationFlags | None = None,
) -> NDArray | None:
    """Which of a crossed term's reported cells (``pairs``, the full non-base grid) are blank.

    A recorded cell, and a cell whose interaction coefficient a separating direction
    moves; a pruned cell's coefficient is zero by construction.  ``None`` when none is.
    """
    from superglm.features.interaction import CategoricalInteraction

    spec = interaction_specs.get(name)
    if not isinstance(spec, CategoricalInteraction):
        return None
    flags = separation_flags(groups, specs, interaction_specs) if flags is None else flags
    held = frozenset() if flags is None else flags.record.cells.get(name, frozenset())
    blocks = [] if flags is None else flags.of(name)
    if not (held or blocks):
        return None
    pairs = [tuple(pair) for pair in pairs]
    recorded = np.array([pair in held for pair in pairs], dtype=bool)
    group = _term_group(groups, name, len(spec._pairs))
    if blocks and group is not None:
        position = {pair: group.start + j for j, pair in enumerate(spec._pairs)}
        column = np.fromiter((position.get(pair, -1) for pair in pairs), np.intp, len(pairs))
        recorded |= _moved(blocks, column)
    return recorded if recorded.any() else None


def marked_cells(model, name: str) -> list[str]:
    """Crossed term ``name``'s cells, as ``"a x b"``, whose own coefficient ``pair_flags`` flags.

    A cell with no coefficient (base row or column, pruned) reads 1 and is never marked.
    """
    pairs = [tuple(pair) for pair in model._interaction_specs[name]._pairs]
    flags = pair_flags(model._groups, model._specs, model._interaction_specs, name, pairs)
    if flags is None:
        return []
    return [f"{a} x {b}" for (a, b), flag in zip(pairs, flags, strict=True) if flag]


def separated_sources(model, name: str) -> list[tuple[str, str]]:
    """The recorded separated levels and cells whose directions reach term ``name``'s factors.

    A main effect's own levels and the cells of every crossed term it is a parent of; a
    crossed term's own cells and, beside them, its parents' levels (``_cross_block``).
    Also includes numeric terms or per-level slopes that move the factor, and joint sets
    held by REML that include a numeric term. Each entry is ``(kind, label)`` keyed by
    ``diagnostics.separation.NOUNS``.
    """
    record = _spec_record(model._specs, model._interaction_specs)

    def levels(term: str, of: str = "") -> list[tuple[str, str]]:
        held, spec = record.levels.get(term, ()), model._specs[term]
        noun = "value" if isinstance(spec, Numeric) else "level"
        named = [level for level in separated_labels(spec) if level in held]
        kinds = [remedy_kind(_level_kind(spec, [level]), spec) for level in named]
        return [(kind, f"{noun} {level}{of}") for kind, level in zip(kinds, named, strict=True)]

    def cells(term: str, of: str = "") -> list[tuple[str, str]]:
        held = record.cells.get(term, ())
        labels = separated_labels(model._interaction_specs[term])
        return [("cells", f"cell {a} x {b}{of}") for a, b in map(tuple, labels) if (a, b) in held]

    if name in model._interaction_specs:
        if name not in record.cells:
            return []
        parents = model._interaction_specs[name].parent_names
        return cells(name) + [
            label for parent in parents for label in levels(parent, f" of {parent!r}")
        ]
    crossed = [
        label
        for term, spec in model._interaction_specs.items()
        if name in getattr(spec, "parent_names", ()) and term in record.cells
        for label in cells(term, f" of {term!r}")
    ]
    carried = []
    for term, level, _ in _slopes(model._interaction_specs, model._groups, name):
        number = model._interaction_specs[term].parent_names[0]
        if named := levels(number, f" of {number!r}"):
            carried += named
        elif level not in record.levels.get(name, ()):
            carried.append(("slopes", f"level {level} of {term!r} beyond its non-boundary values"))
    sets = (getattr(model, "_reml_profile", None) or {}).get("reml_held_separated_labels", ())
    joint = [("sets", label) for label in sets if f"'{name}'" in label]
    recorded = separated_sets_of(model._specs, model._interaction_specs)
    for its in recorded:
        if its.terms == (name,) and _has_ranges(model._specs[name]):
            joint += [("ranges", f"{name!r} {label}") for label in its.labels]
        elif name in its.terms:
            joint += [("sets", label) for label in its.labels]
    joint = list(dict.fromkeys(joint))
    return levels(name) + crossed + list(dict.fromkeys(carried)) + joint


def _design_record(model, y: NDArray, sample_weight: NDArray) -> _Record:
    """The scan's rule applied to the design's own level codes (``separation="ignore"``).

    The scan does not run under ``"ignore"``, so there is no record; a categorical
    group's codes name each row's level, the base's rows in the sink bin past the last
    column, and two parents' codes name a crossed term's cell, base row and column
    included.
    """
    from superglm.diagnostics.separation import (
        _crossed_boundary_flags,
        response_boundaries,
        scan_levels,
    )
    from superglm.features.interaction import CategoricalInteraction
    from superglm.features.random_effect import is_free_factor
    from superglm.model.fit_state import fitted_penalty
    from superglm.penalties.base import selection_shrunk_group_names

    boundaries = response_boundaries(model._distribution, model._link)
    weights = np.asarray(sample_weight, dtype=np.float64)
    response = np.asarray(y, dtype=np.float64)
    caps_enforced = fit_method.traits_of(model).enforces_caps
    shrunk = selection_shrunk_group_names(fitted_penalty(model), model._groups)

    def penalised(term: str) -> bool:
        return any(g.name in shrunk for g in model._groups if g.feature_name == term)

    coded: dict[str, tuple[NDArray, list]] = {}
    for group, matrix in zip(model._groups, model._dm.group_matrices, strict=True):
        spec = model._specs.get(group.feature_name)
        codes = getattr(matrix, "codes", None)
        codes = averaged_codes(matrix, spec) if codes is None else codes
        if (
            is_free_factor(spec)
            and group.size == len(spec._non_base)
            and codes is not None
            and len(codes) == len(response)
        ):
            coded[group.feature_name] = (np.asarray(codes), [*spec._non_base, spec._base_level])

    levels = {}
    for name, (codes, labels) in coded.items():
        if penalised(name):
            continue
        held = model._specs[name]._bounded_levels if caps_enforced else ()
        found = scan_levels(name, labels, codes, response, weights, boundaries, bounded=held)
        if found:
            levels[name] = frozenset(label for each in found for label in each.labels)
    cells, occupied, bounded = {}, {}, {}
    for name, spec in model._interaction_specs.items():
        if not isinstance(spec, CategoricalInteraction):
            continue
        parents = [coded.get(parent) for parent in spec.parent_names]
        if any(parent is None for parent in parents):
            continue
        p1, p2 = spec.parent_names
        spec1, spec2 = model._specs[p1], model._specs[p2]
        pins = cap_pins(spec1, spec2) if caps_enforced else (False,) * 3
        b = cast(Any, tuple(pin or penalised(t) for pin, t in zip(pins, (p1, p2, name))))
        bounded[name] = b
        (codes1, labels1), (codes2, labels2) = cast(list, parents)
        n2 = len(labels2)
        # NEON: Blank rows that read an average are coded -1 and are in no cell.
        crossed = np.where((codes1 < 0) | (codes2 < 0), -1, codes1 * n2 + codes2)
        live, by_boundary = _crossed_boundary_flags(
            crossed,
            labels1,
            labels2,
            spec1,
            spec2,
            response,
            weights,
            boundaries,
            spec,
            b,
        )
        held = (
            np.logical_or.reduce(list(by_boundary.values()))
            if by_boundary
            else np.zeros(len(live), dtype=bool)
        )
        if held.any():
            cells[name] = frozenset(
                (labels1[i // n2], labels2[i % n2]) for i in np.flatnonzero(held)
            )
        occupied[name] = frozenset(
            (labels1[i // n2], labels2[i % n2]) for i in np.flatnonzero(live)
        )
    return _Record(levels=levels, cells=cells, occupied=occupied, bounded=bounded)


def separated_columns(model, y: NDArray, sample_weight: NDArray) -> set[int]:
    """The coefficients a separated level or cell moves, which its own disclosure covers.

    Read from the scan's record by the readers' rule (``separated_coefficients``).
    Under ``separation="ignore"`` there is no record, so the scan's rule is applied to
    the design's level codes (``_design_record``), base levels and a crossed term's
    base row and column included; their notices are silenced there.
    """
    ignore = getattr(model, "_separation", "warn") == "ignore"
    record = (
        _design_record(model, y, sample_weight)
        if ignore
        else _spec_record(model._specs, model._interaction_specs)
    )
    flags = separation_flags(model._groups, model._specs, model._interaction_specs, record)
    if flags is None:
        return set()
    return {int(j) for j in np.flatnonzero(flags.coefficients()[:-1])}


def _cell_codes(model, term: str, columns: dict[str, NDArray]) -> NDArray:
    """Each row's cell of crossed term ``term`` as one code, ``-1`` off its grid.

    Each parent's raw values resolve as its main effect prices them (grouping, then
    the unseen policy, a pinned or ``unseen="base"`` label at the base level:
    ``Categorical._scored_codes``).
    """
    first, second = model._interaction_specs[term].parent_names
    codes1 = model._specs[first]._scored_codes(columns[first])
    codes2 = model._specs[second]._scored_codes(columns[second])
    on_grid = (codes1 >= 0) & (codes2 >= 0)
    return np.where(on_grid, codes1 * len(model._specs[second]._levels) + codes2, -1)


def predicted_cells(model, term: str, frame) -> set[tuple]:
    """The cells of crossed term ``term`` the rows of ``frame`` are scored at (``_cell_codes``).

    ``predict`` has already reported unseen labels.
    """
    parents = model._interaction_specs[term].parent_names
    codes = _cell_codes(model, term, {parent: frame.column_array(parent) for parent in parents})
    levels1, levels2 = (model._specs[parent]._levels for parent in parents)
    n2 = len(levels2)
    return {(levels1[code // n2], levels2[code % n2]) for code in np.unique(codes[codes >= 0])}


def _separated_codes(model, term: str) -> list[int]:
    """Return ``_cell_codes`` indices for the separated cells recorded on ``term``."""
    spec = model._interaction_specs[term]
    first, second = (list(model._specs[parent]._levels) for parent in spec.parent_names)
    cells = [(a, b) for a, b in separated_labels(spec) if a in first and b in second]
    return [first.index(a) * len(second) + second.index(b) for a, b in cells]


def named_rows(model, frame) -> NDArray:
    """Return a boolean mask of rows in ``frame`` reaching any recorded separated level, value or cell."""
    named = np.zeros(len(frame), dtype=bool)
    for name, spec in (*model._specs.items(), *model._interaction_specs.items()):
        held = separated_labels(spec)
        if name in model._specs and getattr(spec, "_separated_sets_at_fit", ()):
            its = predicted_ranges(model._groups, name, spec, frame.column_array(name))
            named |= np.any([named, *its.values()], axis=0)
        if held and isinstance(spec, Numeric):
            for rows in spec._separated_rows(frame.column_array(name)).values():
                named |= rows
        elif held and isinstance(spec, OrderedCategorical):
            named |= spec._rows_at(frame.column_array(name), held)
        elif held and name in model._specs:
            codes = [spec._levels.index(level) for level in held]
            named |= np.isin(spec._scored_codes(frame.column_array(name)), codes)
        elif held:
            columns = {parent: frame.column_array(parent) for parent in spec.parent_names}
            named |= np.isin(_cell_codes(model, name, columns), _separated_codes(model, name))
    return named


def unnamed_directions(model) -> NDArray | None:
    """Return dense held directions not named by a term record (``held_unnamed``), or ``None``.

    Includes single-term curve directions from ``_separated_sets_at_fit``, which hand edits clear
    via ``release_hand_set``.
    """
    result = getattr(model, "_result", None)
    held, unnamed = (getattr(result, f"held_{name}", None) for name in ("directions", "unnamed"))
    if held is not None and unnamed is None:
        return held  # Model saved when only unnamed directions were stored.
    sets = separated_sets_of(model._specs, model._interaction_specs)
    width = 1 + max((group.end for group in model._groups), default=0)
    own = [its.places for its in sets if held is None or len(its.terms) == 1]
    found = dense_directions(own, width)
    if held is None or not unnamed:
        return found
    rest = held[:, list(unnamed)].toarray()
    return rest if found is None else np.hstack([rest, found])


def _raw_base(spec) -> Any | None:
    """A raw value ``spec`` scores at its base level: the base, or a member of the base group."""
    grouping = getattr(spec, "_grouping", None)
    if grouping is None:
        return spec._base_level
    members = grouping.original_to_group.items()
    return next((raw for raw, group in members if group == spec._base_level), None)


def _at_base(line: SeparatedLine, specs: dict[str, Any]) -> dict[str, Any] | None:
    """The raw values that score ``line``'s rows at its base, by column; ``None`` if unpriced.

    A level is moved to its term's base level, a crossed cell to the base cell (both
    parents at their base levels). There is no base rate to state when the base is
    itself separated. A numeric term moves to its single off-boundary value.
    """
    if line.kind == "values" and line.base is not None:
        return {line.term: line.base}
    if line.kind not in ("levels", "cells"):
        return None
    spec = specs[line.term]
    if line.is_base or line.base in separated_labels(spec):
        return None
    names = [line.term] if line.kind == "levels" else list(spec.parent_names)
    values = {name: _raw_base(specs[name]) for name in names}
    return None if any(value is None for value in values.values()) else values


def _reaches_unpriced_cell(
    model, found: SeparatedLevels, moved: dict, span: slice, names: set, cache: dict
) -> bool:
    """Whether ``moved``'s rows in ``span`` meet an empty or separated crossed cell.

    Moving the columns ``names`` to their base can take a row into an unoccupied or
    separated cell, whose rate the data do not determine.
    """
    from superglm.features.categorical import Categorical
    from superglm.features.interaction import CategoricalInteraction

    for term, spec in model._interaction_specs.items():
        if not (
            isinstance(spec, CategoricalInteraction)
            and names & set(spec.parent_names)
            and all(isinstance(model._specs.get(name), Categorical) for name in spec.parent_names)
        ):
            continue
        if term not in cache:
            live = found.sample_weight > 0
            held = {parent: found.frame.column_array(parent)[live] for parent in spec.parent_names}
            cache[term] = np.setdiff1d(
                _cell_codes(model, term, held), _separated_codes(model, term)
            )
        reached = _cell_codes(model, term, {name: moved[name][span] for name in spec.parent_names})
        if not np.isin(reached, cache[term]).all():
            return True
    return False


def _factor(model, line: SeparatedLine) -> float | None:
    """A separated level's fitted factor against its base, ``exp`` of its contrast, guarded.

    Stated on a log link for a level no crossed term involves: a cell, or a level an
    interaction also prices, has no one factor.
    """
    from superglm.inference._term_types import _safe_exp
    from superglm.links import is_multiplicative

    ordered = isinstance(model._specs.get(line.term), OrderedCategorical)
    if line.kind != "levels" or ordered or not is_multiplicative(model._link):
        return None
    crossed = (getattr(spec, "parent_names", ()) for spec in model._interaction_specs.values())
    if any(line.term in parents for parents in crossed):
        return None
    spec = model._specs[line.term]
    group = _term_group(model._groups, line.term, len(spec._non_base))
    if group is None or line.base is None or line.label not in spec._non_base:
        return None
    return float(_safe_exp(model.result.beta[group.start + list(spec._non_base).index(line.label)]))


def _priced(
    model, entries: list[tuple[SeparatedLine, NDArray]], found: SeparatedLevels
) -> list[SeparatedLine]:
    """Return ``entries``' lines with fitted and base-rate response totals over their rows.

    Each line's rows are predicted through the fit's own path with offsets and
    other terms kept: as observed for the fitted total, and with separated
    terms set to their base (``_at_base``) for the base-rate total. A row
    shared by separated lines of multiple non-cell terms is moved to every such
    term's base. Totals are weighted by ``sample_weight``; the base-rate total
    is omitted when the move enters an empty or separated crossed cell, and
    overflowing totals are reported without stopping the fit.
    """
    import pandas as pd

    from superglm._frame import as_eager_frame
    from superglm.model.base import _eta_to_mu, _predict_eta, _prediction_plan

    specs = {**model._specs, **model._interaction_specs}
    rows = np.concatenate([part for _, part in entries])
    distinct, row = np.unique(rows, return_inverse=True)
    plan = _prediction_plan(model)
    names = dict.fromkeys(
        [term["name"] for term in plan["features"]]
        + [parent for term in plan["interactions"] for parent in term["parent_names"]]
    )
    columns = {name: found.frame.column_array(name)[rows] for name in names}
    offset = None if found.offset is None else found.offset[rows]

    def mean(frame: dict[str, NDArray]) -> NDArray:
        # The library's own frame: a term on ``OFFSET`` reads its column as moved here.
        eta = _predict_eta(
            model,
            as_eager_frame(pd.DataFrame(frame)),
            offset,
            random_effects="conditional",
            fitted=True,
            warn=False,
        )
        return np.asarray(_eta_to_mu(model, eta), dtype=np.float64)

    spans, end = [], 0
    moved = dict(columns)
    for line, part in entries:
        start, end = end, end + len(part)
        span, values = slice(start, end), _at_base(line, specs)
        alone = line.kind == "cells" or len(distinct) == len(rows)
        at = span if alone else np.isin(row, row[span])
        for name, value in (values or {}).items():
            if moved[name] is columns[name]:
                spec, own = specs[name], columns[name]
                # Copy as float64 (converting date columns to seconds) before overwriting base values.
                number = numbers_of(spec, own) + 0.0 if isinstance(spec, Numeric) else None
                moved[name] = label_values(own).astype(object) if number is None else number
            base = np.empty(len(row[at]), dtype=object)
            base.fill(value)  # one value per row, a tuple-valued level among them
            moved[name][at] = base
        spans.append((span, values))
    changed = {name for name, column in moved.items() if column is not columns[name]}
    cache: dict[str, NDArray] = {}
    priced = [
        values is not None and not _reaches_unpriced_cell(model, found, moved, span, changed, cache)
        for span, values in spans
    ]
    weight = found.sample_weight[rows]
    with np.errstate(over="ignore", under="ignore"):
        fitted = weight * mean(columns)
        expected = weight * mean(moved) if any(priced) else None
        return [
            replace(
                line,
                fitted=float(np.sum(fitted[span])),
                expected=float(np.sum(expected[span])) if expected is not None and at else None,
                factor=_factor(model, line),
            )
            for (line, _), (span, _), at in zip(entries, spans, priced, strict=True)
        ]


def separated_levels_message(held: list[SeparatedLevels], model) -> str | None:
    """The one disclosure of a fit call whose builds found ``held``, with ``model``'s values.

    ``model`` is the fit the call publishes.  The latest build's rows stand for each
    label, and only the labels ``model``'s own record holds are named: ``None`` when it
    holds none of them.
    """
    specs = {**model._specs, **model._interaction_specs}
    sets = {*(getattr(model, "_reml_profile", None) or {}).get("reml_held_separated_labels", ())}
    for its in separated_sets_of(model._specs, model._interaction_specs):
        sets.update(its.labels)
    by_build: dict[int, tuple[SeparatedLevels, list[tuple[SeparatedLine, NDArray]]]] = {}
    for line, found, rows in held_lines(held):
        spec = specs.get(line.term)
        slopes = getattr(spec, "_separated_ranges", ())
        recorded = {"sets": sets, "ranges": sets, "slopes": slopes}
        if line.label in recorded.get(line.kind, separated_labels(spec)):
            by_build.setdefault(id(found), (found, []))[1].append((line, rows))
    priced = [
        line for found, entries in by_build.values() for line in _priced(model, entries, found)
    ]
    if not priced:
        return None
    return format_separated_levels(priced, held[-1], family=model._distribution)


def disclose_held_levels(model) -> None:
    """Warn, with ``model``'s values, of the separated levels and cells this fit call's builds found.

    ``model`` is the candidate a fit call is about to publish: the warning is formed
    and emitted before it is installed, so a warning raised as an error leaves the
    model's previous fit in place (``diagnostics.separation.disclosure_scope``).
    Inside ``held_warnings()``, appends the raw build findings for the caller instead of emitting.
    """
    held, later = take_held_levels(), _HELD.get()
    if later is not None:
        later += held
    elif held and (message := separated_levels_message(held, model)) is not None:
        warn_caller(message, SeparationWarning)


def disclose_driven_curves(model, inputs: tuple) -> set[str]:
    """Warn about boundary-driven ranges on ``model``'s fitted curves and return their group names.

    Checks ``SplineCategorical`` terms (``SplineCategorical._name_driven_ranges``) and, using
    training ``inputs`` ``(X, y, sample_weight, ...)``, all plain, ordered, ``fs``, and ``sz``
    curves (``features.driven_curves``).
    """
    from superglm._frame import as_eager_frame
    from superglm.features import driven_curves, interaction

    odds = isinstance(model._distribution, Binomial) and not isinstance(model._link, LogLink)
    link = model._link if odds else None
    of = model._interaction_specs, model._groups, model._result.beta
    found = interaction.driven_curves(*of, link=link)
    if getattr(model, "_separation", "warn") != "ignore":
        X, y, weights = inputs[:3]
        rows = y, weights, response_boundaries(model._distribution, model._link)
        found += driven_curves.driven_curves(model._specs, *of, as_eager_frame(X), rows, link=link)
    if found:
        warn_caller(format_driven_curves(found), SeparationWarning)
    # Match level-keyed groups (SplineCategorical) and term-keyed groups (plain splines, FactorSmooth).
    driven = {(curve.term, level) for curve in found for level in (curve.level, None)}
    return {g.name for g in model._groups if (g.feature_name, g.level) in driven}


__all__ = [
    "disclose_driven_curves",
    "disclose_held_levels",
    "level_flags",
    "marked_cells",
    "named_rows",
    "pair_flags",
    "predicted_cells",
    "separated_coefficients",
    "separated_columns",
    "separated_labels",
    "separated_levels_message",
    "separated_sets_of",
    "separated_sources",
    "separated_terms",
    "separation_flags",
    "unnamed_curves",
    "unnamed_directions",
]
