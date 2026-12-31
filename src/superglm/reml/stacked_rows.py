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
from dataclasses import replace
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
from superglm.reml.cluster_mode import Mode, _inverse, _pieces, summed_rows

if TYPE_CHECKING:
    from superglm._group_matrix._group_matrix_algebra import PassFactors
    from superglm.distributional.layout import PredictorState, StackedLayout

# NEON: most that a column's sum of squares may exceed the one about its mean for the second to be
# read off the first, which keeps four digits fewer than sixteen: a year around 2020 gives 1e5.
_CENTRED_AFTER = 1e4


def row_factor(
    score: NDArray[np.float64], curvature: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """NEON: Return ``(C, r)`` with ``C_i C_i' = W_i`` and ``C_i r_i = u_i`` for every row.

    ``score`` has a row's ``u_i`` (row, predictor) and ``curvature`` its packed ``W_i``
    (``packed_pairs``), never negative. ``C`` is (row, predictor, pseudo-row). A row without any
    curvature, as one of zero weight, gets ``C_i = 0``. Any ``C`` serves; this one is lower
    triangular (``row_cholesky``).
    """
    from superglm.distributional.solver.packing import row_cholesky

    size, factor, _ = row_cholesky(curvature)
    residual = score / np.where(size > 0.0, size, 1.0)
    for m in range(score.shape[1]):
        residual[:, m] -= np.einsum("ij,ij->i", factor[:, m, :m], residual[:, :m])
        residual[:, m] /= factor[:, m, m]
    return size[:, :, None] * factor, residual


class StackedRows(DesignMatrix):
    """NEON: ``n K`` pseudo-rows over every predictor's coefficients, formed when they are read.

    Pseudo-row ``i K + m`` is ``sum_k C_i[k, m] (1, x_ik - middle_k)`` on predictor ``k``'s columns,
    ``middle_k`` its columns' means weighted by its own curvature: a ``Mode`` centres about one
    intercept, and a column such as a year would lose digits to its own. A predictor without an
    intercept is not centred. ``group_matrices`` are the terms' own, over the ``n`` rows, for the
    readers of penalties; only ``row_subset``, ``toarray`` and ``rmatvec`` are the pseudo-rows'.
    ``fill``, ``summed`` and ``gram`` are what a ``Mode`` reads: rows, sums over clusters and the
    products of all rows, the last two from the terms' bins and levels.
    """

    def __init__(self, layout: StackedLayout, factor: NDArray[np.float64]) -> None:
        self.layout, self.states, self.factor = layout, layout.predictors, factor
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
        return np.einsum("im,im->i", self.factor[:, k], self.factor[:, k])

    def weight(self, k: int) -> NDArray[np.float64]:
        """NEON: how far each pseudo-row moves when predictor ``k`` moves by one on every row, what
        ``cluster_noise.shares`` takes for it."""
        return self.factor[:, k].ravel()

    @cached_property
    def averages(self) -> list[NDArray[np.float64]]:
        """NEON: each predictor's column means, weighted by its own curvature."""
        found = []
        for k, state in enumerate(self.states):
            own = self.own_curvature(k)
            total = float(np.sum(own))
            found.append(state.design.rmatvec(own) / (total if total > 0.0 else 1.0))
        return found

    @cached_property
    def middles(self) -> list[NDArray[np.float64]]:
        """NEON: what each predictor's columns are centred by: their means, beside an intercept."""
        return [
            average * (state.intercept_index is not None)
            for average, state in zip(self.averages, self.states, strict=True)
        ]

    @cached_property
    def turn(self) -> NDArray[np.float64]:
        """NEON: the map from coefficients of the centred columns to those of the columns."""
        turn = np.eye(self.p)
        for middle, state in zip(self.middles, self.states, strict=True):
            if state.intercept_index is not None:
                turn[state.intercept_index, self.slopes(state)] = -middle
        return turn

    @cached_property
    def _leaves(self) -> list[tuple]:
        from superglm.solvers.centered_system import _design_leaf_parts

        return [_design_leaf_parts(state.design).parts for state in self.states]

    def row_subset(self, idx: NDArray) -> DesignMatrix:
        """NEON: Return the pseudo-rows ``idx`` as a dense design."""
        found = np.empty((len(idx), self.p))
        self.fill(np.asarray(idx, dtype=np.intp), np.ones(len(idx)), found)
        return DesignMatrix([DenseGroupMatrix(found)], len(found), self.p)

    def fill(self, at: NDArray[np.intp], scale: NDArray, out: NDArray[np.float64]) -> None:
        """NEON: Write the pseudo-rows ``at``, each times its ``scale``, into ``out``."""
        from superglm.inference.sandwich import _fill_centred

        row, m = np.divmod(at, len(self.states))
        # A term without bins or levels gives its rows once for all the pseudo-rows of a row.
        new = np.diff(row, prepend=-1) != 0
        once, place = row[new], np.cumsum(new) - 1
        for k, (state, leaves) in enumerate(zip(self.states, self._leaves, strict=True)):
            each, slopes = self.factor[row, k, m] * scale, self.slopes(state)
            out[:, state.coefficient_slice.start : slopes.start] = each[:, None]
            about = {"center": self.middles[k], "center_lo": None, "row_scale": each}
            compact = tuple(leaf for leaf in leaves if leaf[1] != "rows")
            dense = tuple(
                (at, "gather", first.row_subset(once).toarray(), np.arange(len(once)))
                for at, kind, first, _ in leaves
                if kind == "rows"
            )
            _fill_centred(compact, row, state.design.p, **about, out=out[:, slopes])
            _fill_centred(dense, place, state.design.p, **about, out=out[:, slopes])

    def summed(self, values: NDArray, rows: NDArray[np.intp], start: NDArray) -> NDArray:
        """NEON: Sum the pseudo-rows ``rows``, each times its entry of ``values``, over the ranges
        ``start`` marks, behind an empty column for the ``Mode``'s own intercept. Every row comes
        with all of its pseudo-rows, running, as in ``Clusters.order``."""
        count = len(self.states)
        row, total = rows[::count] // count, np.zeros((len(start) - 1, 1 + self.p))
        each = np.einsum("ikm,im->ik", self.factor[row], values.reshape(-1, count))
        for k, (state, leaves) in enumerate(zip(self.states, self._leaves, strict=True)):
            own = summed_rows(
                state.design, leaves, self.middles[k], each[:, k], row, start // count
            )
            at = state.coefficient_slice
            total[:, 1 + at.start : 1 + at.stop] = own[:, int(state.intercept_index is None) :]
        return total

    def gram(self, curvature: NDArray, factors: PassFactors | None = None) -> NDArray[np.float64]:
        """NEON: Return the sum over all pseudo-rows of their products with themselves.

        ``curvature`` is the packed one that ``factor`` splits. The products come from the terms'
        bins and levels, about 0, and are centred after; where that would cost a column its digits
        (``_CENTRED_AFTER``) the pseudo-rows are formed instead.
        """
        from superglm.distributional.solver.assembly import grouped_curvature

        whole = grouped_curvature(self.layout, curvature.T, factors=factors)
        found = self.turn.T @ whole @ self.turn
        if np.any(np.diag(whole) > _CENTRED_AFTER * np.diag(found)):
            found = sum((rows.T @ rows for rows in self.pieces()), np.zeros_like(whole))
        return 0.5 * (found + found.T)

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
    factors: PassFactors | None = None,
    tilt: NDArray[np.float64] | None = None,
) -> Mode:
    """NEON: Return the ``Mode`` of all predictors at ``beta``, a fit at the penalty ``penalty``.

    ``score`` and ``curvature`` are as ``row_factor`` takes them, ``beta`` and ``penalty`` (its
    smoothing parameters multiplied in, ``StackedLayout.penalty_matrix``) over the layout's
    coefficients. A ``Mode`` has an intercept of its own, column 0: here it is empty, has no
    variance and no covariance, and a layout's column ``j`` is the mode's ``1 + j``. Every
    predictor's intercept is the one of its centred columns (``StackedRows.middles``). The
    likelihood is complete, so ``phi`` is 1. ``Mode.beta`` holds 0 for the intercepts, as for a
    response of mean zero: no error depends on them. ``factors`` keeps the terms' weight-free
    products between the modes of one search. ``tilt`` is what the fit's criterion adds to the score
    of each coefficient beside the rows and the penalty.
    """
    factor, residual = row_factor(score, curvature)
    design = StackedRows(layout, factor)
    data, bordered, inverse = np.zeros((3, 1 + design.p, 1 + design.p))
    data[0, 0], bordered[1:, 1:] = design.n, penalty
    data[1:, 1:] = design.gram(curvature, factors)
    inverse[1:, 1:] = _inverse(data[1:, 1:] + penalty)
    slopes = np.array(beta, dtype=np.float64)
    slopes[[s.intercept_index for s in layout.predictors if s.intercept_index is not None]] = 0.0
    centre, ones = (np.zeros(design.p), None), np.ones(design.n)
    solved = design, centre, residual.ravel(), ones, slopes, inverse, data, bordered, 1.0
    own = None if tilt is None else np.append(0.0, design.turn.T @ tilt)
    return replace(Mode.solved(*solved), tilt=own)
