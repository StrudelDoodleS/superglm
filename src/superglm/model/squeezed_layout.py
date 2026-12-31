"""NEON: What the first fit settles for every later update: its terms and their raw columns.

``first_rows`` reads a fitted model into a ``Layout`` and its rows squeezed. ``Layout.squeezed``
squeezes new rows the same way, and ``facts_of`` averages what the rows kept say of each term.
``Kept`` is the state a model holds between updates. The layout keeps what belongs to the first
fit: knots, ranges, the levels it has a column for, their base and each term's options. Which of
those levels, blanks and pairs still have rows is read from the rows kept (``learned_terms``).

Not here: the sums (``model.squeezed_rows``), raw columns (``model.raw_rows``), and the design of
a fit (``model.squeezed_design``).
"""

from __future__ import annotations

import copy
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from superglm._parallel import resolve_max_memory
from superglm.features.categorical import Categorical
from superglm.features.interaction import (
    CategoricalInteraction,
    SplineCategorical,
    SplineNumeric,
    TensorInteraction,
)
from superglm.features.missing import BLOCK as BLANK
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.spline import _SplineBase
from superglm.group_matrix import CategoricalGroupMatrix, DenseGroupMatrix
from superglm.model.learned_terms import TermFacts, polynomial_behind
from superglm.model.raw_rows import (
    averaged_rows,
    numbers_by_level,
    numbers_read,
    places,
    raw_rows,
    slope_rows,
    term_inputs,
)
from superglm.model.squeezed_rows import SqueezedRows, joined, pieces, summed
from superglm.solvers.dispersion import FREQUENCY_WEIGHTS, model_weight_semantics
from superglm.types import GroupSlice


@dataclass(frozen=True)
class Block:
    """NEON: One group of the first fit: its slice, its raw columns' number and what they are.

    ``kind`` is ``"curve"`` for a spline's basis, ``"levels"`` for columns marking levels and
    ``"plain"`` for the rest, which enter as they are.
    """

    group: GroupSlice
    width: int
    kind: Literal["curve", "levels", "plain"]

    @classmethod
    def of(cls, group: GroupSlice, matrix: Any, spec: Any) -> Block:
        """NEON: Return the block of a term's fitted group and its matrix."""
        if isinstance(spec, CategoricalInteraction):
            return cls(group, len(spec._pairs), "levels")
        marks = isinstance(matrix, CategoricalGroupMatrix) or group.subgroup_type == "special"
        if marks or isinstance(spec, Categorical):
            return cls(group, group.size, "levels")
        inner = spec._basis_spline if isinstance(spec, OrderedCategorical) else spec
        curve = isinstance(inner, _SplineBase | SplineCategorical | TensorInteraction)
        if not curve or group.subgroup_type == "points" or type(matrix) is DenseGroupMatrix:
            return cls(group, group.size, "plain")
        return cls(group, len(matrix.R_inv), "curve")


@dataclass(frozen=True)
class Layout:
    """NEON: The first fit's terms, their raw columns' places and their groups.

    ``at`` and ``beside`` give each term's slice of the raw columns and, after them, of the
    averaged ones, which go on with what ``lines`` in each number add (``raw_rows.slope_rows``, in
    ``sloped``) and end with the offset on the blank rows each column in ``blanks`` marks.
    ``singles`` gives, by term and place among its blocks, each plain block of one column: its raw
    column, and the one marking the term's blank rows or -1. In ``SqueezedRows.ends`` they come
    first, then the number each level reads of the terms in ``by_level``, and then what the terms in
    ``numbers`` read (``raw_rows.numbers_read``).
    """

    terms: Mapping[Hashable, Any]
    interactions: Mapping[Hashable, Any]
    at: Mapping[Hashable, slice]
    beside: Mapping[Hashable, slice]
    blocks: Mapping[Hashable, tuple[Block, ...]]
    singles: Mapping[tuple[Hashable, int], tuple[int, int]]
    by_level: Mapping[Hashable, slice]
    numbers: Mapping[Hashable, slice]
    lines: Mapping[Hashable, Mapping[Hashable, Any]]
    sloped: Mapping[Hashable, slice]
    blanks: Mapping[Hashable, int]

    @property
    def width(self) -> int:
        """NEON: Return the number of raw columns."""
        return max((each.stop for each in self.at.values()), default=0)

    def first(self, name: Hashable) -> Any:
        """NEON: Return a term as the first fit left it."""
        return self.terms[name] if name in self.terms else self.interactions[name]

    def squeezed(
        self,
        frame,
        response: NDArray[np.float64],
        weights: NDArray[np.float64],
        offset: NDArray[np.float64] | None,
        codes: NDArray[np.intp],
        labels: pd.Index,
    ) -> SqueezedRows:
        """NEON: Return ``frame``'s rows of positive weight squeezed by label, ``codes`` into ``labels``.

        A row without a label has the code -1 and a weight of zero. Raises ``ValueError`` where the
        labels are so small that nearly every row would be held, past ``max_memory``.
        """
        used, shift = np.where(weights > 0.0, codes, -1), np.zeros(len(codes))
        self._require_memory(np.bincount(used[used >= 0]))
        shift = shift if offset is None else offset
        z = response - shift
        rows = joined(
            [
                summed(labels, used[at], *self.rows_of(frame, at, shift[at]), z[at], weights[at])
                for at in pieces(used)
            ]
        )
        own, there = labels.get_indexer(rows.labels), np.flatnonzero(codes >= 0)
        idle = there[weights[there] <= 0.0]
        given = np.zeros((len(labels), 1 + self.width))
        given[:, 0] = np.bincount(codes[there], minlength=len(labels))
        if len(idle):
            np.add.at(given[:, 1:], codes[idle], self.rows_of(frame, idle, shift[idle])[0])
        changed = np.bincount(codes[there], weights[there] != 1.0, len(labels)) > 0.0
        shifted = np.full(len(own), offset is not None)
        return replace(rows, given=given[own], changed=changed[own], shifted=shifted)

    def _require_memory(self, held: NDArray[np.intp]) -> None:
        """NEON: Raise ``ValueError`` if squeezing labels of ``held`` rows would pass ``max_memory``."""
        rows, limit = int(np.minimum(held, self.width + 2).sum()), resolve_max_memory()
        # Eight arrays of what is held at the peak: measured on 300,000 rows in labels of three.
        needed = 8 * 8 * rows * (self.width + 2)
        if needed > limit:
            raise ValueError(
                f"NEON: update() would hold {rows:,} of {int(held.sum()):,} rows and need "
                f"{needed / 1e9:.1f} GB (max_memory is {limit / 1e9:.1f} GB): the labels have too few "
                "rows each for sums to stand for them. Call fit_reml() on all the rows to keep "
                "instead, or raise max_memory."
            )

    def rows_of(
        self, frame, rows: NDArray[np.intp], offset: NDArray[np.float64]
    ) -> tuple[NDArray, NDArray, NDArray]:
        """NEON: Return ``rows`` of ``frame``: raw columns, averaged ones and those whose values count."""
        every, none = {**self.terms, **self.interactions}, np.empty((len(rows), 0))
        raw, read = _raw_and_read(self.terms, every, frame, rows)
        basis = np.hstack([none, *raw.values()])
        averaged = [averaged_rows(every[name], given) for name, given in read.items()]
        averaged += [slope_rows(lines, z, read) for z, lines in self.lines.items()]
        singles = [
            np.where(basis[:, gap] == 1.0, np.nan, basis[:, own]) if gap >= 0 else basis[:, own]
            for own, gap in self.singles.values()
        ]
        for name in self.by_level:
            singles += numbers_by_level(every[name], read[name])
        for name in self.numbers:
            singles += numbers_read(every[name], read[name])
        shifts = basis[:, list(self.blanks.values())] * offset[:, None]
        return basis, np.hstack([none, *averaged, shifts]), np.column_stack([none, *singles])


def _raw_and_read(
    terms: Mapping[Hashable, Any], every: Mapping[Hashable, Any], frame, rows: NDArray[np.intp]
) -> tuple[dict[Hashable, NDArray], dict[Hashable, list[NDArray]]]:
    """NEON: Return each term's raw rows, and its inputs with a crossed factor as its ``places``."""
    inputs = {name: term_inputs(frame, name, spec, terms, rows) for name, spec in every.items()}
    raw = {name: raw_rows(spec, inputs[name]) for name, spec in every.items()}
    at = {name: places(raw[name]) for name, spec in terms.items() if isinstance(spec, Categorical)}
    for name in [name for name in every if name not in terms]:
        parents = zip(every[name].parent_names, inputs[name], strict=True)
        inputs[name] = [at.get(parent, column) for parent, column in parents]
    return raw, inputs


@dataclass(frozen=True)
class Kept:
    """NEON: What a model holds between updates: the first fit's layout and the rows squeezed so far."""

    layout: Layout
    rows: SqueezedRows


def replicates(model) -> bool:
    """NEON: Return whether ``model``'s weights are copies of a row, which a build centres on."""
    return model_weight_semantics(model) == FREQUENCY_WEIGHTS


def facts_of(
    layout: Layout, rows: SqueezedRows, fade: NDArray[np.float64], copies: bool
) -> dict[Hashable, TermFacts]:
    """NEON: Return what ``rows`` say of each term, a label counted ``fade`` times.

    ``copies`` centres terms on the weighted rows, and otherwise every row counts once.
    """
    weighted, counts = fade @ rows.heavy / (fade @ rows.mass), rows.plain.sum(axis=0)
    average = weighted if copies else fade @ rows.plain / (fade @ rows.counts)
    weights = fade[rows.label_of] * rows.weights
    shifts = dict(
        zip(layout.blanks, fade @ rows.heavy[:, rows.heavy.shape[1] - len(layout.blanks) :])
    )
    facts = {}
    for name, at in layout.at.items():
        its, levels = layout.beside[name], layout.by_level.get(name, slice(0, 0))
        read = layout.numbers.get(name, slice(0, 0))
        beside = slice(layout.width + its.start, layout.width + its.stop)
        facts[name] = TermFacts(
            average[at],
            weighted[at],
            average[beside],
            weighted[beside],
            counts[at],
            counts[beside],
            int(rows.counts.sum()),
            tuple(rows.distinct(j) for j in range(levels.start, levels.stop)),
            tuple(rows.only(j) for j in range(read.start, read.stop)),
            float(shifts.get(name, 0.0)),
            rows.basis[:, at],
            weights,
        )
    return facts


# ── reading the first fit ─────────────────────────────────────────────────────


def first_rows(
    model,
    frame,
    response: NDArray,
    weights: NDArray,
    offset: NDArray | None,
    codes: NDArray[np.intp],
    labels: pd.Index,
) -> tuple[Layout, SqueezedRows]:
    """NEON: Return a fitted ``model``'s layout and the rows it was fitted on, squeezed."""
    terms = {name: copy.deepcopy(model._specs[name]) for name in model._feature_order}
    interactions = {
        name: copy.deepcopy(model._interaction_specs[name]) for name in model._interaction_order
    }
    every, one = {**terms, **interactions}, np.zeros(1, dtype=np.intp)
    for spec in interactions.values():
        if isinstance(spec, CategoricalInteraction):
            _give_every_pair_a_column(spec)
    raw, given = _raw_and_read(terms, every, frame, one)
    at = _slices({name: rows.shape[1] for name, rows in raw.items()})
    lines: dict[Hashable, dict[Hashable, Any]] = {
        spec.feat2_name: {name: interactions[name] for name in spec._beside}
        for spec in interactions.values()
        if isinstance(spec, SplineNumeric)
    }
    beside = _slices(
        {("term", name): averaged_rows(every[name], x).shape[1] for name, x in given.items()}
        | {("slopes", z): slope_rows(those, z, given).shape[1] for z, those in lines.items()}
    )
    blocks = {
        name: tuple(
            Block.of(group, matrix, every[name])
            for group, matrix in zip(model._groups, model._dm.group_matrices, strict=True)
            if group.feature_name == name
        )
        for name in every
    }
    singles = {
        (name, j): found
        for name, its in blocks.items()
        for j, found in _singles(every[name], at[name], its)
    }
    levels = {name: len(numbers_by_level(every[name], x)) for name, x in given.items()}
    by_level = _slices({name: n for name, n in levels.items() if n}, len(singles))
    read = {name: len(numbers_read(every[name], x)) for name, x in given.items()}
    numbers = _slices(
        {name: n for name, n in read.items() if n}, len(singles) + sum(levels.values())
    )
    layout = Layout(
        terms,
        interactions,
        at,
        {name: beside["term", name] for name in every},
        blocks,
        singles,
        by_level,
        numbers,
        lines,
        {z: beside["slopes", z] for z in lines},
        {name: at[name].stop - 1 for name in terms if _marks_blanks(terms[name])},
    )
    return layout, layout.squeezed(frame, response, weights, offset, codes, labels)


def _give_every_pair_a_column(spec: CategoricalInteraction) -> None:
    """NEON: Give each pair of non-base levels with a row a column, also where it only repeats others.

    Which pairs repeat others depends on the rows kept (``CategoricalInteraction._place_cells``).
    """
    seen = np.zeros((len(spec._non_base1) + 1, len(spec._non_base2) + 1), dtype=bool)
    seen.ravel()[spec._seen_cells_at_fit] = True
    kept = np.flatnonzero(seen[1:, 1:])
    spec._pairs = [spec._all_pairs[i] for i in kept]
    spec._grid_to_col = np.full(len(spec._all_pairs), -1, dtype=np.intp)
    spec._grid_to_col[kept] = np.arange(len(kept))


def _marks_blanks(spec: Any) -> bool:
    """NEON: Return whether a term's raw columns end with one marking its blank rows."""
    return getattr(spec, "_blank", None) is not None


def _slices(widths: Mapping[Any, int], start: int = 0) -> dict[Any, slice]:
    ends = np.cumsum([start, *widths.values()])
    return {name: slice(int(ends[j]), int(ends[j + 1])) for j, name in enumerate(widths)}


def _singles(spec: Any, at: slice, blocks: Sequence[Block]) -> Iterator[tuple[int, tuple]]:
    """NEON: Yield a term's plain blocks of one column that is a raw one up to a straight line.

    Each comes as its place among ``blocks`` and its entry in ``Layout.singles``.
    """
    gap = at.stop - 1 if _marks_blanks(spec) else -1
    own = at.stop - at.start - _marks_blanks(spec)
    widths = [0 if block.group.subgroup_type == BLANK else block.width for block in blocks]
    # A polynomial's components mix its raw columns, but for the first degree's.
    line = own == 2 and sum(widths) == 1 and polynomial_behind(spec) is not None
    if own != sum(widths) and not line:
        return
    places = at.start + int(line) + np.cumsum(widths) - widths
    for j, block in enumerate(blocks):
        if widths[j] == 1 and block.kind == "plain":
            yield j, (int(places[j]), gap)
