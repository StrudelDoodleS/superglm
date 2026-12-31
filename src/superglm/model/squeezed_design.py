"""NEON: The design of a fit on squeezed rows, in the coordinates those rows give each term.

``prepared`` turns the rows kept into ``PreparedRows``, which ``fit_ops._fit_reml_in_workspace``
takes in place of building a design from a frame.

Not here: the first fit's layout (``model.squeezed_layout``), the learned maps
(``model.learned_terms``), and the checks, the fit and its publication (``model.update_ops``).
"""

from __future__ import annotations

import copy
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from superglm._group_matrix._group_matrix_discretized import SqueezedLevelCurveMatrix
from superglm._predictor_compiler import BinnedRows, _term_test_basis
from superglm.dm_builder import _CARRIED, _process_info
from superglm.features.categorical import Categorical
from superglm.features.interaction import (
    SplineCategorical,
    TensorInteraction,
)
from superglm.features.missing import has_level
from superglm.group_matrix import DenseGroupMatrix, DesignMatrix, DiscretizedSSPGroupMatrix
from superglm.inference.coef_tables import is_thin
from superglm.model.learned_terms import (
    TermFacts,
    columns_left,
    curve_info_of,
    keep_slope_averages,
    learned,
    own_columns,
    tensor_infos,
)
from superglm.model.reml_state import update_reml_r_inv
from superglm.model.squeezed_layout import Block, Layout, facts_of
from superglm.model.squeezed_rows import SqueezedRows, squeeze
from superglm.types import GroupInfo, GroupSlice


@dataclass(frozen=True)
class PreparedRows:
    """NEON: A design on squeezed rows and the terms it was made for, ready for one REML fit.

    ``total`` holds the design, response and weights of all labels squeezed together: REML reads
    no more than their sums, and only the noise shared inside a label needs the labels' own rows,
    whose ``columns`` go in the same blocks. ``marks`` names the groups whose columns mark levels,
    or a number's two values, on the real rows, which squeezed rows no longer show. ``experience``
    is what the coefficient table says of each level: its rows, share of the weight, and whether it
    is thin.
    """

    columns: Sequence[NDArray[np.float64]]
    groups: list[GroupSlice]
    terms: dict[Hashable, Any]
    interactions: dict[Hashable, Any]
    facts: Mapping[Hashable, TermFacts]
    response: NDArray[np.float64]
    weights: NDArray[np.float64]
    total: tuple[DesignMatrix, NDArray[np.float64], NDArray[np.float64]]
    marks: frozenset[str]
    experience: Mapping[str, dict[int, tuple[int, float, bool]]]

    def install(self, model) -> tuple[NDArray, NDArray, None]:
        """NEON: Give a fit's private ``model`` the design and its terms; return its rows' vectors."""
        from superglm.distributions import resolve_distribution
        from superglm.links import resolve_link
        from superglm.model.fit_state import configured_family, configured_link

        model._distribution = resolve_distribution(configured_family(model))
        model._link = resolve_link(configured_link(model), model._distribution)
        model._dm, model._groups = self._on_labels(self.total[0]), self.groups
        model._specs, model._feature_order = self.terms, list(self.terms)
        model._interaction_specs, model._interaction_order = (
            self.interactions,
            list(self.interactions),
        )
        model._pending_interactions = ()
        every = [(j, group) for j, group in enumerate(self.groups)]
        update_reml_r_inv(model, every, {group.name: 1.0 for group in self.groups})
        return self.response, self.weights, None

    def begin_search(self, model) -> tuple[NDArray, NDArray, NDArray]:
        """NEON: Give ``model`` the total for REML's search; return its response, weights and offset."""
        model._dm, response, weights = self.total
        return response, weights, np.zeros(len(response))

    def end_search(self, model) -> None:
        """NEON: Give ``model`` the labels' own rows back, in the coordinates the search ended in."""
        model._dm = self._on_labels(model._dm)

    def _on_labels(self, total: DesignMatrix) -> DesignMatrix:
        matrices = [
            _on_rows(matrix, columns)
            for matrix, columns in zip(total.group_matrices, self.columns, strict=True)
        ]
        return DesignMatrix(matrices, len(self.weights), total.p)

    def record_blanks(self, mean: NDArray[np.float64]) -> None:
        """NEON: Record the real blank rows' response and fitted totals (``missing.record_claims``)."""
        for name, spec in self.terms.items():
            blank, facts = getattr(spec, "_blank", None), self.facts[name]
            if blank is not None and blank.n_rows and not blank.fitted:
                on = self.weights * facts.rows[:, -1]
                seen, expected = (float(on @ each) + facts.shift for each in (self.response, mean))
                spec._blank = replace(blank, claims=(seen, expected))

    def column_means(self, name: Hashable, spec: Any) -> NDArray[np.float64]:
        """NEON: Return the average of a curve's fitted columns over the real rows with a value."""
        facts = self.facts[name]
        own = facts.average
        if getattr(spec, "_blank", None) is not None:
            own = own[:-1] / facts.averaged[0]
        width = len(spec._R_inv)
        return np.concatenate([own[:width] @ spec._R_inv, own[width:]])


def prepared(
    layout: Layout,
    rows: SqueezedRows,
    fade: NDArray[np.float64],
    copies: bool,
    lambda2: float | Mapping[str, float],
) -> PreparedRows:
    """NEON: Return the design a build on the rows kept would make, at the starting ``lambda2``.

    A label counts ``fade`` times, and ``copies`` is as for ``facts_of``.
    """
    facts = facts_of(layout, rows, fade, copies)
    terms: dict[Hashable, Any] = {}
    for name, spec in layout.terms.items():
        terms[name] = learned(name, spec, facts, terms)
    interactions = {
        name: learned(name, spec, facts, terms) for name, spec in layout.interactions.items()
    }
    for number, at in layout.sloped.items():
        sums = fade @ rows.heavy[:, layout.width + at.start : layout.width + at.stop]
        keep_slope_averages(layout.lines[number], number, interactions, facts, sums)
    every, weights = {**terms, **interactions}, fade[rows.label_of] * rows.weights
    basis, response, one = squeeze(rows.basis, rows.response, weights)
    parts = [*_parts(layout, every, facts, basis)]
    made = [_block(layout, facts, every, each, one, lambda2) for each in parts]
    marks = [each for each in parts if _marks_values(layout, rows, facts, every, each)]
    ends = np.cumsum([0, *(matrix.shape[1] for matrix, _ in made)])
    groups = [
        replace(group, start=int(ends[j]), end=int(ends[j + 1]))
        for j, (_, group) in enumerate(made)
    ]
    design = DesignMatrix([matrix for matrix, _ in made], len(one), int(ends[-1]))
    return PreparedRows(
        [part.columns for part in _parts(layout, every, facts, rows.basis)],
        groups,
        terms,
        interactions,
        facts,
        rows.response,
        weights,
        (design, response, one),
        frozenset(each.block.group.name for each in marks),
        _experience(layout, rows, fade, every, facts, copies),
    )


class _Part(NamedTuple):
    """NEON: A block of the first fit on some rows: the columns it keeps, and its place in its term."""

    name: Hashable
    place: int
    block: Block
    columns: NDArray[np.float64]


def _parts(
    layout: Layout, every: Mapping, facts: Mapping[Hashable, TermFacts], basis: NDArray[np.float64]
) -> Iterator[_Part]:
    """NEON: Yield each block that still has columns, with them on raw ``basis`` rows."""
    for name, found in every.items():
        first = layout.first(name)
        own, start = own_columns(first, found, facts[name], basis[:, layout.at[name]]), 0
        for place, block in enumerate(layout.blocks[name]):
            # NEON: The groups of a decomposed tensor share its columns.
            whole = isinstance(first, TensorInteraction)
            columns = own if whole else own[:, start : start + block.width]
            columns, start = (
                columns[:, columns_left(first, found, block.group)],
                start + block.width,
            )
            if columns.shape[1]:
                yield _Part(name, place, block, columns)


def _block(
    layout: Layout,
    facts: Mapping[Hashable, TermFacts],
    every: Mapping[Hashable, Any],
    part: _Part,
    weights: NDArray[np.float64],
    lambda2: float | Mapping[str, float],
) -> tuple[Any, GroupSlice]:
    """NEON: Return the group matrix of a ``part`` on rows of ``weights``, and its slice."""
    name, place, block, columns = part
    first, spec, its = layout.first(name), every[name], facts[name]
    if isinstance(spec, TensorInteraction):
        split = any(each.group.subgroup_type == "bilinear" for each in layout.blocks[name])
        return _penalised(tensor_infos(spec, split)[place], block.group, columns, weights, lambda2)
    if block.kind == "curve":
        info = curve_info_of(first, spec, its, block.group, columns, weights)
        # A row's basis sums to one, and to zero where the row is not the level's.
        level = isinstance(spec, SplineCategorical)
        share = float(weights @ columns.sum(axis=1) / weights.sum()) if level else None
        return _penalised(info, block.group, columns, weights, lambda2, share)
    return DenseGroupMatrix(columns), block.group


def _mixes_blanks(spec: Any) -> bool:
    """NEON: Return whether blank rows read a term's average, so its levels' columns mark them no more."""
    blank = getattr(spec, "_blank", None)
    return blank is not None and blank.n_rows > 0 and not blank.fitted


def _marks_values(
    layout: Layout,
    rows: SqueezedRows,
    facts: Mapping[Hashable, TermFacts],
    every: Mapping[Hashable, Any],
    part: _Part,
) -> bool:
    """NEON: Return whether a part marks levels, or is one column of at most two values, on real rows."""
    first, found, level = layout.first(part.name), every[part.name], part.block.group.level
    its = facts[part.name]
    if part.block.kind == "levels":
        return not _mixes_blanks(found)
    if part.columns.shape[1] > 1 or part.block.kind != "plain":
        return False
    if part.name in layout.by_level:
        # NEON: A level's own line is zero on the other levels' rows, which is a value of its own.
        j = first._non_base.index(found._non_base[0] if level is None else level)
        j += layout.by_level[part.name].start + 1
        return rows.distinct(j) + (level is not None or 0.0 not in rows.ends[:, j]) <= 2
    if (part.name, part.place) not in layout.singles:
        return False
    gaps = layout.singles[part.name, part.place][1] >= 0 and its.met[0] < its.total
    return rows.distinct([*layout.singles].index((part.name, part.place))) + gaps <= 2


def _experience(
    layout: Layout,
    rows: SqueezedRows,
    fade: NDArray[np.float64],
    every: Mapping[Hashable, Any],
    facts: Mapping[Hashable, TermFacts],
    copies: bool,
) -> dict[str, dict[int, tuple[int, float, bool]]]:
    """NEON: Return each level's rows, share of the weight and thinness, by group and column.

    It is what ``inference.coef_tables._level_diagnostics`` reads off the design of real rows.
    """
    mass = fade @ rows.mass
    table = np.stack([rows.plain.sum(axis=0), fade @ rows.plain, fade @ rows.heavy])
    table = table[:, : layout.width]
    table[0] += rows.given[:, 1:].sum(axis=0)
    averaging = [at for name, at in layout.blanks.items() if not has_level(layout.first(name))]
    table[:, averaging] = 0.0  # NEON: A blank row that reads the average is no level's.
    size, found = mass if copies else fade @ rows.counts, {}
    for part in _parts(layout, every, facts, table):
        spec = every[part.name]
        if part.block.kind == "levels" and (
            isinstance(spec, Categorical) or not _mixes_blanks(spec)
        ):
            count, faded, weight = part.columns
            thin = is_thin(weight if copies else faded, weight * (size / mass))
            share = (weight / mass).tolist()
            each = zip(count.astype(int).tolist(), share, thin.tolist(), strict=True)
            found[part.block.group.name] = dict(enumerate(each))
    return found


def _penalised(
    info: GroupInfo, group: GroupSlice, columns, weights, lambda2, share: float | None = None
) -> tuple[Any, GroupSlice]:
    """NEON: Return a penalised group's matrix on squeezed ``columns``, whitened as a build does it.

    ``share`` is a level's share of the weight, for the curve of one level.
    """
    each = np.arange(len(columns))
    whole = SqueezedLevelCurveMatrix(columns, np.eye(columns.shape[1]), each, share or 1.0)
    built = _process_info(
        info,
        group_name=group.name,
        sample_weight=weights,
        lambda2=lambda2,
        binned=BinnedRows(whole.whitened_rows(), each, weights),
        term_coordinates=True,
    )
    matrix, r_inv = cast(DiscretizedSSPGroupMatrix, built[0]), built[1]
    matrix.reparametrize = info.reparametrize
    group = replace(group, term_test_basis=_term_test_basis(info, matrix, r_inv))
    if share is None:
        return matrix, group
    level = SqueezedLevelCurveMatrix(columns, matrix.R_inv, each, share)
    for name in (*_CARRIED, "R_inv_local", "term_roots", "structural_ranks", "reparametrize"):
        setattr(level, name, getattr(matrix, name))
    return level, group


def _on_rows(matrix: Any, columns: NDArray[np.float64]) -> Any:
    """NEON: Return a group ``matrix`` with other rows of the same raw columns."""
    found = copy.copy(matrix)
    if isinstance(matrix, DenseGroupMatrix):
        found.M, found.shape = columns, columns.shape
        return found
    found.B_unique, found.bin_idx, found.n_bins = columns, np.arange(len(columns)), len(columns)
    found.shape = len(columns), matrix.shape[1]
    return found
