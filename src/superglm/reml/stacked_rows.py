"""NEON: The rows of a model with several link predictors, as one design a ``Mode`` can read.

``row_factor`` splits each row's ``K`` by ``K`` curvature; ``StackedRows`` holds the ``n K``
pseudo-rows it gives, over the stacked coefficients of a ``StackedLayout``; ``stacked_mode`` is the
``Mode`` on them.

Not here: which curvature a row brings (``distributional.solver.derivatives``), the sums over
clusters (``reml.cluster_noise``) and the fits (``model.cluster_search`` asks for them).

Method: row ``i`` has the score ``u_i`` (one entry a predictor), the curvature ``W_i`` and the
``K``-row block ``Z_i`` of the design, whose line ``k`` holds predictor ``k``'s own columns. With
``W_i = C_i C_i'`` the pseudo-rows ``C_i' Z_i``, of curvature 1 and score ``r_i = C_i^-1 u_i``, give
``sum Z_i' W_i Z_i`` and ``sum Z_i' u_i`` over any set of rows, so sums over a cluster's rows need
nothing else for ``K`` predictors. Scheipl (arXiv 2610.04677, appendix A.4) writes the rows of a
Gaussian location-scale model so; the factor carries predictors whose curvatures are coupled too.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
from superglm.reml.cluster_mode import Mode, _inverse, _pieces

if TYPE_CHECKING:
    from superglm.distributional.layout import PredictorState, StackedLayout

# NEON: least eigenvalue of a row's curvature once every predictor's own is 1. The factor divides the
# score by its root and the row multiplies by it, so a direction without curvature keeps its score
# while its curvature stays nothing beside the others'. The size decides nothing: with 1e-300 the
# sums over clusters are the same.
_LEAST = 1e-12


def row_factor(
    score: NDArray[np.float64], curvature: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """NEON: Return ``(C, r)`` with ``C_i C_i' = W_i`` and ``C_i r_i = u_i`` for every row.

    ``score`` has a row's ``u_i`` (row, predictor) and ``curvature`` its packed ``W_i``
    (``packed_pairs``), never negative. ``C`` is (row, predictor, pseudo-row). A row without any
    curvature, as one of zero weight, gets ``C_i = 0``.
    """
    from superglm.distributional.solver.packing import packed_pairs

    count, width = score.shape
    blocks = np.empty((count, width, width))
    for at, (a, b) in enumerate(packed_pairs(width)):
        blocks[:, a, b] = blocks[:, b, a] = curvature[:, at]
    # Every predictor in its own unit, so that the response's unit decides nothing.
    size = np.sqrt(np.maximum(np.diagonal(blocks, axis1=1, axis2=2), 0.0))
    size = np.where(size > 0.0, size, np.max(size, axis=1, keepdims=True))
    unit = np.where(size > 0.0, size, 1.0)
    values, axes = np.linalg.eigh(blocks / unit[:, :, None] / unit[:, None])
    root = np.sqrt(np.maximum(values, _LEAST))
    residual = np.einsum("iab,ia->ib", axes, score / unit) / root
    return size[:, :, None] * axes * root[:, None], residual


class StackedRows(DesignMatrix):
    """NEON: ``n K`` pseudo-rows over every predictor's coefficients, formed when they are read.

    Pseudo-row ``i K + m`` is ``sum_k C_i[k, m] (1, x_ik - middle_k)`` on predictor ``k``'s columns,
    ``middle_k`` its columns' means weighted by its own curvature: a ``Mode`` centres about one
    intercept, and a column such as a year would lose digits to its own. A predictor without an
    intercept is not centred. ``group_matrices`` are the terms' own, over the ``n`` rows, for the
    readers of penalties; only ``row_subset``, ``toarray`` and ``rmatvec`` are the pseudo-rows'.
    """

    def __init__(self, layout: StackedLayout, factor: NDArray[np.float64]) -> None:
        self.states, self.factor = layout.predictors, factor
        matrices = (matrix for state in self.states for matrix in state.design.group_matrices)
        self.group_matrices = tuple(matrices)
        self.n, self.p = factor.shape[0] * factor.shape[1], layout.n_coefficients
        self.shape = self.n, self.p

    @staticmethod
    def slopes(state: PredictorState) -> slice:
        """NEON: a predictor's slopes among the stacked coefficients."""
        stop = state.coefficient_slice.stop
        return slice(stop - state.design.p, stop)

    def own_curvature(self, k: int) -> NDArray[np.float64]:
        """NEON: predictor ``k``'s curvature on each of the ``n`` rows."""
        return np.sum(self.factor[:, k] ** 2, axis=1)

    def weight(self, k: int) -> NDArray[np.float64]:
        """NEON: how far each pseudo-row moves when predictor ``k`` moves by one on every row, what
        ``cluster_noise.shares`` takes for it."""
        return self.factor[:, k].ravel()

    @cached_property
    def middles(self) -> list[NDArray[np.float64]]:
        """NEON: each predictor's column means, weighted by its own curvature."""
        found = []
        for k, state in enumerate(self.states):
            own = self.own_curvature(k) * (state.intercept_index is not None)
            total = float(np.sum(own))
            found.append(state.design.rmatvec(own) / (total if total > 0.0 else 1.0))
        return found

    @cached_property
    def _leaves(self) -> list[tuple]:
        from superglm.solvers.centered_system import _design_leaf_parts

        return [_design_leaf_parts(state.design).parts for state in self.states]

    def row_subset(self, idx: NDArray) -> DesignMatrix:
        """NEON: Return the pseudo-rows ``idx`` as a dense design."""
        from superglm.inference.sandwich import _fill_centred

        row, m = np.divmod(np.asarray(idx, dtype=np.intp), len(self.states))
        found = np.empty((len(row), self.p))
        for k, (state, leaves) in enumerate(zip(self.states, self._leaves, strict=True)):
            scale, slopes = self.factor[row, k, m], self.slopes(state)
            found[:, state.coefficient_slice.start : slopes.start] = scale[:, None]
            about = {"center": self.middles[k], "center_lo": None, "row_scale": scale}
            _fill_centred(leaves, row, state.design.p, **about, out=found[:, slopes])
        return DesignMatrix([DenseGroupMatrix(found)], len(found), self.p)

    def toarray(self) -> NDArray[np.float64]:
        """NEON: Return every pseudo-row (``n K`` by coefficients)."""
        return self.row_subset(np.arange(self.n)).toarray()

    def pieces(self) -> Iterator[NDArray[np.float64]]:
        """NEON: Yield every pseudo-row in dense blocks of bounded size."""
        for piece in _pieces(0, self.n, self.p):
            yield self.row_subset(np.arange(piece.start, piece.stop)).toarray()

    def rmatvec(self, w: NDArray) -> NDArray[np.float64]:
        """NEON: Return the sum of the pseudo-rows, each times its entry of ``w``."""
        each, found = w.reshape(-1, len(self.states)), np.zeros(self.p)
        for k, state in enumerate(self.states):
            own, slopes = np.sum(self.factor[:, k] * each, axis=1), self.slopes(state)
            total = np.sum(own)
            found[state.coefficient_slice.start : slopes.start] = total
            found[slopes] = state.design.rmatvec(own) - self.middles[k] * total
        return found


def stacked_mode(
    layout: StackedLayout,
    score: NDArray[np.float64],
    curvature: NDArray[np.float64],
    beta: NDArray[np.float64],
    penalty: NDArray[np.float64],
) -> Mode:
    """NEON: Return the ``Mode`` of all predictors at ``beta``, a fit at the penalty ``penalty``.

    ``score`` and ``curvature`` are as ``row_factor`` takes them, ``beta`` and ``penalty`` (its
    smoothing parameters multiplied in, ``StackedLayout.penalty_matrix``) over the layout's
    coefficients. A ``Mode`` has an intercept of its own, column 0: here it is empty, has no
    variance and no covariance, and a layout's column ``j`` is the mode's ``1 + j``. Every
    predictor's intercept is the one of its centred columns (``StackedRows.middles``). The
    likelihood is complete, so ``phi`` is 1. ``Mode.beta`` holds 0 for the intercepts, as for a
    response of mean zero: no error depends on them.
    """
    factor, residual = row_factor(score, curvature)
    design = StackedRows(layout, factor)
    data, bordered, inverse = np.zeros((3, 1 + design.p, 1 + design.p))
    data[0, 0], bordered[1:, 1:] = design.n, penalty
    for rows in design.pieces():
        data[1:, 1:] += rows.T @ rows
    inverse[1:, 1:] = _inverse(data[1:, 1:] + penalty)
    slopes = np.array(beta, dtype=np.float64)
    slopes[[s.intercept_index for s in layout.predictors if s.intercept_index is not None]] = 0.0
    centre, ones = (np.zeros(design.p), None), np.ones(design.n)
    return Mode.solved(design, centre, residual.ravel(), ones, slopes, inverse, data, bordered, 1.0)
