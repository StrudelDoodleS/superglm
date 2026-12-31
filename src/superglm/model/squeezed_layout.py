"""Fixed layout from the first fit mapping terms to their raw columns across updates.

``first_rows`` extracts a ``Layout`` and initial ``SqueezedRows`` from a fitted model;
``Layout.squeezed`` squeezes new rows under the same column map; ``facts_of`` aggregates
per-term ``TermFacts`` from the rows kept; ``replicates`` reports whether weights are frequency
counts; and ``Kept`` pairs the layout with the squeezed rows stored on the model. The layout
fixes what belongs to the first fit (knots, boundaries, known levels, bases and term options),
while active levels, blanks and pairs are learned again from the rows kept.

Not here: per-label squeezed rows (``model.squeezed_rows``), raw column evaluation
(``model.raw_rows``), re-learning terms (``model.learned_terms``) and design assembly
(``model.squeezed_design``).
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
from superglm.group_matrix import DenseGroupMatrix
from superglm.model.cluster_ops import marks_levels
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
    """One fitted group from the first fit: its ``GroupSlice``, raw column width and kind.

    ``kind`` is ``"curve"`` for a penalised spline basis, ``"levels"`` for level-indicator columns,
    and ``"plain"`` for columns entering directly.
    """

    group: GroupSlice
    width: int
    kind: Literal["curve", "levels", "plain"]

    @classmethod
    def of(cls, group: GroupSlice, matrix: Any, spec: Any) -> Block:
        """Build the ``Block`` describing one fitted ``group``, its ``matrix`` and term ``spec``."""
        if isinstance(spec, CategoricalInteraction):
            return cls(group, len(spec._pairs), "levels")
        if marks_levels(group, matrix, spec):
            return cls(group, group.size, "levels")
        inner = spec._basis_spline if isinstance(spec, OrderedCategorical) else spec
        curve = isinstance(inner, _SplineBase | SplineCategorical | TensorInteraction)
        if not curve or group.subgroup_type == "points" or type(matrix) is DenseGroupMatrix:
            return cls(group, group.size, "plain")
        return cls(group, len(matrix.R_inv), "curve")


@dataclass(frozen=True)
class Layout:
    """Column layout of the first fit's terms, raw columns, averaged auxiliaries and groups.

    ``at`` and ``beside`` slice each term's raw columns and averaged auxiliary columns (the latter
    stored after the raw columns in ``SqueezedRows.plain`` and ``heavy``), followed by per-number
    linear-slope sums (``lines`` / ``sloped``, via ``raw_rows.slope_rows``) and offset totals on
    the blank-indicator columns in ``blanks``. ``singles`` maps ``(term, block_index)`` for each
    single-column plain block to ``(raw_col, (special_cols, blank_cols))``, keeping special-level
    and blank indicators separate because each present group can add a distinct value on real
    rows. ``SqueezedRows.ends`` tracks columns in order: ``singles``, then ``by_level`` numeric
    values, then ``numbers`` (``raw_rows.numbers_read``).
    """

    terms: Mapping[Hashable, Any]
    interactions: Mapping[Hashable, Any]
    at: Mapping[Hashable, slice]
    beside: Mapping[Hashable, slice]
    blocks: Mapping[Hashable, tuple[Block, ...]]
    singles: Mapping[tuple[Hashable, int], tuple[int, tuple[list[int], list[int]]]]
    by_level: Mapping[Hashable, slice]
    numbers: Mapping[Hashable, slice]
    lines: Mapping[Hashable, Mapping[Hashable, Any]]
    sloped: Mapping[Hashable, slice]
    blanks: Mapping[Hashable, int]

    @property
    def width(self) -> int:
        """Return the total number of raw columns across all terms."""
        return max((each.stop for each in self.at.values()), default=0)

    def first(self, name: Hashable) -> Any:
        """Return the term or interaction specification as left by the first fit."""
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
        """Squeeze positive-weight real rows of ``frame`` by label (``codes`` into ``labels``).

        Rows without a label must carry code ``-1`` and weight ``0``. Raises ``ValueError`` if
        labels hold so few rows each that squeezed storage would exceed ``max_memory``.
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
        """Raise ``ValueError`` if squeezing label counts ``held`` would exceed ``max_memory``."""
        rows, limit = int(np.minimum(held, self.width + 2).sum()), resolve_max_memory()
        # Eight arrays of what is held at the peak: measured on 300,000 rows in labels of three.
        needed = 8 * 8 * rows * (self.width + 2)
        if needed > limit:
            raise ValueError(
                f"update() would hold {rows:,} of {int(held.sum()):,} rows, needing "
                f"{needed / 1e9:.1f} GB above max_memory ({limit / 1e9:.1f} GB): labels have too "
                "few rows each for squeezed rows to save memory. Call fit_reml() on all the rows "
                "to keep instead, or increase max_memory."
            )

    def rows_of(
        self, frame, rows: NDArray[np.intp], offset: NDArray[np.float64]
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Return raw columns, averaged auxiliary columns and tracked value columns for ``rows``."""
        every, none = {**self.terms, **self.interactions}, np.empty((len(rows), 0))
        raw, read = _raw_and_read(self.terms, every, frame, rows)
        basis = np.hstack([none, *raw.values()])
        averaged = [averaged_rows(every[name], given) for name, given in read.items()]
        averaged += [slope_rows(lines, z, read) for z, lines in self.lines.items()]
        singles = [
            np.where(basis[:, special + blank].any(axis=1), np.nan, basis[:, own])
            for own, (special, blank) in self.singles.values()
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
    """Return each term's raw columns and inputs, with crossed factors encoded via ``places``."""
    inputs = {name: term_inputs(frame, name, spec, terms, rows) for name, spec in every.items()}
    raw = {name: raw_rows(spec, inputs[name]) for name, spec in every.items()}
    at = {name: places(raw[name]) for name, spec in terms.items() if isinstance(spec, Categorical)}
    for name in [name for name in every if name not in terms]:
        parents = zip(every[name].parent_names, inputs[name], strict=True)
        inputs[name] = [at.get(parent, column) for parent, column in parents]
    return raw, inputs


@dataclass(frozen=True)
class Kept:
    """State retained between updates: the first fit's ``Layout`` and held ``SqueezedRows``."""

    layout: Layout
    rows: SqueezedRows


def replicates(model) -> bool:
    """Return whether ``model`` uses frequency weights, which term centring weights by."""
    return model_weight_semantics(model) == FREQUENCY_WEIGHTS


def facts_of(
    layout: Layout, rows: SqueezedRows, fade: NDArray[np.float64], copies: bool
) -> dict[Hashable, TermFacts]:
    """Compute each term's ``TermFacts`` from ``rows`` with per-label weights ``fade``.

    When ``copies`` is true (frequency weights), term centring uses weighted averages; otherwise
    each positive-weight real row counts equally.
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
    """Extract ``(Layout, SqueezedRows)`` from a fitted ``model`` and its training rows."""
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
    """Restore a raw column for every observed non-base pair, including aliased cells.

    Which pairs are aliased depends on the rows kept (``CategoricalInteraction._place_cells``).
    """
    seen = np.zeros((len(spec._non_base1) + 1, len(spec._non_base2) + 1), dtype=bool)
    seen.ravel()[spec._seen_cells_at_fit] = True
    kept = np.flatnonzero(seen[1:, 1:])
    spec._pairs = [spec._all_pairs[i] for i in kept]
    spec._grid_to_col = np.full(len(spec._all_pairs), -1, dtype=np.intp)
    spec._grid_to_col[kept] = np.arange(len(kept))


def _marks_blanks(spec: Any) -> bool:
    """Return whether ``spec``'s raw columns end with a blank-row indicator column."""
    return getattr(spec, "_blank", None) is not None


def _slices(widths: Mapping[Any, int], start: int = 0) -> dict[Any, slice]:
    ends = np.cumsum([start, *widths.values()])
    return {name: slice(int(ends[j]), int(ends[j + 1])) for j, name in enumerate(widths)}


def _singles(spec: Any, at: slice, blocks: Sequence[Block]) -> Iterator[tuple[int, tuple]]:
    """Yield ``(block_index, (raw_col, (special_cols, blank_cols)))`` for 1-column plain blocks.

    Includes affine transforms of one raw column (such as a degree-1 polynomial) and pairs each
    with its term's special-level and blank-indicator raw columns for ``Layout.singles``.
    """
    own = at.stop - at.start - _marks_blanks(spec)
    widths = [0 if block.group.subgroup_type == BLANK else block.width for block in blocks]
    # A polynomial's components mix its raw columns, but for the first degree's.
    line = getattr(polynomial_behind(spec), "degree", None) == 1
    if own != sum(widths) + line:
        return
    ends = (at.start + int(line) + np.cumsum(widths)).tolist()
    special, blank = [], [at.stop - 1] if _marks_blanks(spec) else []
    for block, end in zip(blocks, ends, strict=True):
        if block.group.subgroup_type == "special":
            special += range(end - block.width, end)
    for j, block in enumerate(blocks):
        if widths[j] == 1 and block.kind == "plain":
            yield j, (ends[j] - 1, (special, blank))
