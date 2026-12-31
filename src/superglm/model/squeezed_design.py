"""NEON: The design of a fit on squeezed rows, in the coordinates those rows give each term.

``prepared`` turns the rows kept into ``PreparedRows``, which ``fit_ops._fit_reml_in_workspace``
takes in place of building a design from a frame.

Not here: the first fit's layout (``model.squeezed_layout``), the learned maps
(``model.learned_terms``), and the checks, the fit and its publication (``model.update_ops``).
"""

from __future__ import annotations

import copy
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from superglm._group_matrix._group_matrix_core import SqueezedLevelsMatrix
from superglm._group_matrix._group_matrix_discretized import SqueezedLevelCurveMatrix
from superglm._predictor_compiler import BinnedRows, _term_test_basis
from superglm.dm_builder import _CARRIED, _process_info
from superglm.features.interaction import SplineCategorical, TensorInteraction
from superglm.group_matrix import DenseGroupMatrix, DesignMatrix, DiscretizedSSPGroupMatrix
from superglm.model.learned_terms import (
    Told,
    curve_info_of,
    keep_slope_averages,
    learned,
    own_columns,
    tensor_infos,
)
from superglm.model.reml_state import update_reml_r_inv
from superglm.model.squeezed_layout import Layout, told_of
from superglm.model.squeezed_rows import SqueezedRows, squeeze
from superglm.types import GroupInfo, GroupSlice


@dataclass(frozen=True)
class PreparedRows:
    """NEON: A design on squeezed rows and the terms it was made for, ready for one REML fit.

    ``total`` holds the design, response and weights of all labels squeezed together: REML reads
    no more than their sums, and only the noise shared inside a label needs the labels' own rows.
    """

    design: DesignMatrix
    groups: list[GroupSlice]
    terms: dict[Hashable, Any]
    interactions: dict[Hashable, Any]
    told: Mapping[Hashable, Told]
    response: NDArray[np.float64]
    weights: NDArray[np.float64]
    total: tuple[DesignMatrix, NDArray[np.float64], NDArray[np.float64]]

    def install(self, model) -> tuple[NDArray, NDArray, None]:
        """NEON: Give a fit's private ``model`` the design and its terms; return its rows' vectors."""
        from superglm.distributions import resolve_distribution
        from superglm.links import resolve_link
        from superglm.model.fit_state import configured_family, configured_link

        model._distribution = resolve_distribution(configured_family(model))
        model._link = resolve_link(configured_link(model), model._distribution)
        model._dm, model._groups = self.design, self.groups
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
        ended = zip(self.design.group_matrices, model._dm.group_matrices, strict=True)
        matrices = [_in_coordinates_of(matrix, other) for matrix, other in ended]
        model._dm = DesignMatrix(matrices, self.design.n, self.design.p)

    def record_blanks(self, mean: NDArray[np.float64]) -> None:
        """NEON: Record the real blank rows' response and fitted totals (``missing.record_claims``)."""
        for name, spec in self.terms.items():
            blank, told = getattr(spec, "_blank", None), self.told[name]
            if blank is not None and blank.n_rows and not blank.fitted:
                on = self.weights * told.rows[:, -1]
                seen, expected = (float(on @ each) + told.shift for each in (self.response, mean))
                spec._blank = replace(blank, claims=(seen, expected))

    def column_means(self, name: Hashable, spec: Any) -> NDArray[np.float64]:
        """NEON: Return the average of a curve's fitted columns over the real rows with a value."""
        own = self.told[name].average
        if getattr(spec, "_blank", None) is not None:
            own = own[:-1] / (1.0 - own[-1])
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

    A label counts ``fade`` times, and ``copies`` is as for ``told_of``.
    """
    told = told_of(layout, rows, fade, copies)
    terms: dict[Hashable, Any] = {}
    for name, spec in layout.terms.items():
        terms[name] = learned(spec, told[name], terms)
    interactions = {
        name: learned(spec, told[name], terms) for name, spec in layout.interactions.items()
    }
    keep_slope_averages(interactions, told)
    weights = fade[rows.label_of] * rows.weights
    every = {**terms, **interactions}
    design, groups = _design(layout, rows, every, told, (rows.basis, weights), lambda2)
    basis, response, one = squeeze(rows.basis, rows.response, weights)
    whole = _design(layout, rows, every, told, (basis, one), lambda2)[0]
    return PreparedRows(
        design,
        groups,
        terms,
        interactions,
        told,
        rows.response,
        weights,
        (whole, response, one),
    )


def _design(
    layout: Layout, rows: SqueezedRows, every: Mapping, told: Mapping, on: tuple, lambda2
) -> tuple[DesignMatrix, list[GroupSlice]]:
    """NEON: Return the design and groups of learned terms on squeezed ``(basis, weights)``."""
    basis, weights = on
    made = [
        each
        for name, spec in every.items()
        for each in _blocks(layout, rows, name, spec, told[name], basis, weights, lambda2)
    ]
    matrices = [matrix for matrix, _ in made]
    ends = np.cumsum([0, *(matrix.shape[1] for matrix in matrices)])
    groups = [
        replace(group, start=int(ends[j]), end=int(ends[j + 1]))
        for j, (_, group) in enumerate(made)
    ]
    return DesignMatrix(matrices, len(weights), int(ends[-1])), groups


def _in_coordinates_of(matrix: Any, other: Any) -> Any:
    """NEON: Return ``matrix`` with the smoothing transform of ``other``, the same group's block."""
    if not isinstance(matrix, DiscretizedSSPGroupMatrix):
        return matrix
    found = copy.copy(matrix)
    found.R_inv, found.R_inv_local = other.R_inv, other.R_inv_local
    return found


def _blocks(layout, rows, name, spec, told, basis, weights, lambda2) -> list[tuple]:
    """NEON: Return a learned term's group matrices on ``basis`` rows, each with its slice."""
    own, blocks = own_columns(spec, basis[:, layout.at[name]]), layout.blocks[name]
    if isinstance(spec, TensorInteraction):
        split = any(block.group.subgroup_type == "bilinear" for block in blocks)
        infos = tensor_infos(spec, split)
        return [
            _penalised(info, block.group, own, weights, lambda2)
            for info, block in zip(infos, blocks, strict=True)
        ]
    ends = np.cumsum([0, *(block.width for block in blocks)])
    found = []
    for j, block in enumerate(blocks):
        columns = own[:, ends[j] : ends[j + 1]]
        if block.kind == "curve":
            info = curve_info_of(spec, told, block.group, columns, weights)
            level = isinstance(spec, SplineCategorical)
            # A row's basis sums to one, and to zero where the row is not the level's.
            share = float(told.weighted[ends[j] : ends[j + 1]].sum()) if level else None
            found.append(_penalised(info, block.group, columns, weights, lambda2, share))
        elif block.kind == "levels" or _two_valued(layout, rows, (name, j)):
            found.append((SqueezedLevelsMatrix(columns), block.group))
        elif block.kind == "sparse":
            whole = np.eye(block.width), np.arange(len(columns))
            found.append((DiscretizedSSPGroupMatrix(columns, *whole), block.group))
        else:
            found.append((DenseGroupMatrix(columns), block.group))
    return found


def _two_valued(layout: Layout, rows: SqueezedRows, block: tuple[Hashable, int]) -> bool:
    """NEON: Return whether a term's block is one column with at most two values on the real rows."""
    if block not in layout.singles:
        return False
    j = list(layout.singles).index(block)
    return not (rows.between[:, j].any() or len(np.unique(rows.ends[:, j])) > 2)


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
