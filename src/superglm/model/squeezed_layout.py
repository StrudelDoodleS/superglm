"""NEON: What the first fit settles for every later update: its terms, raw columns and penalties.

``first_rows`` reads a fitted model into a ``Layout`` and its rows squeezed. ``Layout.squeezed``
squeezes new rows the same way, and ``told_of`` averages what the rows kept say of each term.
``Kept`` is the state a model holds between updates.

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

from superglm.features.interaction import SplineCategorical, TensorInteraction
from superglm.features.missing import BLOCK as BLANK
from superglm.features.ordered_categorical import OrderedCategorical
from superglm.features.spline import _SplineBase
from superglm.group_matrix import CategoricalGroupMatrix, DenseGroupMatrix
from superglm.model.learned_terms import Told, polynomial_behind
from superglm.model.raw_rows import averaged_rows, raw_rows, term_inputs
from superglm.model.squeezed_rows import SqueezedRows, joined, pieces, summed
from superglm.solvers.dispersion import FREQUENCY_WEIGHTS, model_weight_semantics
from superglm.types import GroupSlice


@dataclass(frozen=True)
class Block:
    """NEON: One group of the first fit: its slice, its raw columns' number and what they are.

    ``kind`` is ``"curve"`` for a spline's basis, ``"levels"`` for columns marking levels,
    ``"plain"`` for dense ones and ``"sparse"`` for the rest, all of which enter as they are.
    """

    group: GroupSlice
    width: int
    kind: Literal["curve", "levels", "plain", "sparse"]

    @classmethod
    def of(cls, group: GroupSlice, matrix: Any, spec: Any) -> Block:
        """NEON: Return the block of a term's fitted group and its matrix."""
        if isinstance(matrix, CategoricalGroupMatrix):
            return cls(group, group.size, "levels")
        if type(matrix) is DenseGroupMatrix:
            return cls(group, group.size, "plain")
        inner = spec._basis_spline if isinstance(spec, OrderedCategorical) else spec
        curve = isinstance(inner, _SplineBase | SplineCategorical | TensorInteraction)
        if not curve or group.subgroup_type in ("points", "special"):
            return cls(group, group.size, "sparse")
        return cls(group, len(matrix.R_inv), "curve")


@dataclass(frozen=True)
class Layout:
    """NEON: The first fit's terms, their raw columns' places and their groups.

    ``at`` and ``beside`` give each term's slice of the raw columns and, after them, of the
    averaged ones, which end with the offset on the blank rows each column in ``blanks`` marks.
    ``singles`` gives, by term and place among its blocks, each plain block of one column: its raw
    column, and the one marking the term's blank rows or -1.
    """

    terms: Mapping[Hashable, Any]
    interactions: Mapping[Hashable, Any]
    at: Mapping[Hashable, slice]
    beside: Mapping[Hashable, slice]
    blocks: Mapping[Hashable, tuple[Block, ...]]
    singles: Mapping[tuple[Hashable, int], tuple[int, int]]
    blanks: Mapping[Hashable, int]

    @property
    def width(self) -> int:
        """NEON: Return the number of raw columns."""
        return max((each.stop for each in self.at.values()), default=0)

    def squeezed(
        self,
        frame,
        response: NDArray[np.float64],
        weights: NDArray[np.float64],
        offset: NDArray[np.float64],
        column: Hashable | None,
    ) -> SqueezedRows:
        """NEON: Return ``frame``'s rows squeezed by the labels in ``column``, or all together."""
        labels = np.zeros(len(weights)) if column is None else frame.column_array(column)
        codes, found = pd.factorize(pd.Index(labels), sort=True)
        whole = pd.Index(found)
        used = np.where(weights > 0.0, codes, -1)
        z = response - offset
        parts = [
            summed(
                whole, used[rows], *self.rows_of(frame, rows, offset[rows]), z[rows], weights[rows]
            )
            for rows in pieces(used)
        ]
        rows = joined(parts)
        given = np.bincount(codes, minlength=len(whole))
        return replace(rows, given=given[whole.get_indexer(rows.labels)])

    def rows_of(
        self, frame, rows: NDArray[np.intp], offset: NDArray[np.float64]
    ) -> tuple[NDArray, NDArray, NDArray]:
        """NEON: Return the raw, the averaged and the single columns of ``rows`` of ``frame``."""
        every = {**self.terms, **self.interactions}
        inputs = {
            name: term_inputs(frame, name, spec, self.terms, rows) for name, spec in every.items()
        }
        none = np.empty((len(rows), 0))
        basis = np.hstack([none, *(raw_rows(every[name], given) for name, given in inputs.items())])
        averaged = [averaged_rows(every[name], given) for name, given in inputs.items()]
        singles = [
            np.where(basis[:, gap] == 1.0, np.inf, basis[:, own]) if gap >= 0 else basis[:, own]
            for own, gap in self.singles.values()
        ]
        shifts = basis[:, list(self.blanks.values())] * offset[:, None]
        return basis, np.hstack([none, *averaged, shifts]), np.column_stack([none, *singles])


@dataclass(frozen=True)
class Kept:
    """NEON: What a model holds between updates: the first fit's layout and the rows squeezed so far.

    ``offset`` says whether any of the rows came with an offset.
    """

    layout: Layout
    rows: SqueezedRows
    offset: bool


def replicates(model) -> bool:
    """NEON: Return whether ``model``'s weights are copies of a row, which a build centres on."""
    return model_weight_semantics(model) == FREQUENCY_WEIGHTS


def told_of(
    layout: Layout, rows: SqueezedRows, fade: NDArray[np.float64], copies: bool
) -> dict[Hashable, Told]:
    """NEON: Return what ``rows`` say of each term, a label counted ``fade`` times.

    ``copies`` centres terms on the weighted rows, and otherwise every row counts once.
    """
    mass = np.bincount(rows.label_of, rows.weights, len(rows.labels))
    average = (
        fade @ (rows.heavy if copies else rows.plain) / (fade @ (mass if copies else rows.counts))
    )
    weighted, counts = fade @ rows.heavy / (fade @ mass), rows.plain.sum(axis=0)
    weights = fade[rows.label_of] * rows.weights
    shifts = dict(
        zip(layout.blanks, fade @ rows.heavy[:, rows.heavy.shape[1] - len(layout.blanks) :])
    )
    told = {}
    for name, at in layout.at.items():
        its = layout.beside[name]
        beside = slice(layout.width + its.start, layout.width + its.stop)
        told[name] = Told(
            average[at],
            weighted[at],
            average[beside],
            weighted[beside],
            counts[at],
            float(shifts.get(name, 0.0)),
            rows.basis[:, at],
            weights,
        )
    return told


# ── reading the first fit ─────────────────────────────────────────────────────


def first_rows(
    model, frame, response: NDArray, weights: NDArray, offset: NDArray, column: Hashable | None
) -> tuple[Layout, SqueezedRows]:
    """NEON: Return a fitted ``model``'s layout and the rows it was fitted on, squeezed."""
    terms = {name: copy.deepcopy(model._specs[name]) for name in model._feature_order}
    interactions = {
        name: copy.deepcopy(model._interaction_specs[name]) for name in model._interaction_order
    }
    every, one = {**terms, **interactions}, np.zeros(1, dtype=np.intp)
    given = {name: term_inputs(frame, name, spec, terms, one) for name, spec in every.items()}
    at = _slices({name: raw_rows(every[name], each).shape[1] for name, each in given.items()})
    beside = _slices(
        {name: averaged_rows(every[name], each).shape[1] for name, each in given.items()}
    )
    blocks = {
        name: tuple(
            Block.of(group, matrix, every[name])
            for group, matrix in zip(model._groups, model._dm.group_matrices, strict=True)
            if group.feature_name == name
        )
        for name in every
    }
    blanks = {name: at[name].stop - 1 for name in terms if _marks_blanks(terms[name])}
    singles = {
        (name, j): found
        for name, its in blocks.items()
        for j, found in _singles(every[name], at[name], its)
    }
    layout = Layout(terms, interactions, at, beside, blocks, singles, blanks)
    rows = layout.squeezed(frame, response, weights, offset, column)
    return layout, rows


def _marks_blanks(spec: Any) -> bool:
    """NEON: Return whether a term's raw columns end with one marking its blank rows."""
    return getattr(spec, "_blank", None) is not None


def _slices(widths: Mapping[Hashable, int]) -> dict[Hashable, slice]:
    ends = np.cumsum([0, *widths.values()])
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
