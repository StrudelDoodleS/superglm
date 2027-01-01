"""Multi-predictor design rows packed as one ``DesignMatrix`` for ``Mode``.

``row_factor`` splits each observation's ``K x K`` curvature block into pseudo-row factors and
residuals. ``StackedRows`` represents the resulting ``n * K`` pseudo-rows over the stacked
coefficients of a ``StackedLayout``, and ``stacked_mode`` builds the corresponding ``Mode``.

Not here: per-row curvature selection (``distributional.solver.derivatives``), cluster sums and
jackknife covariances (``reml.cluster_noise``), and the fixed-smoothing refits requested by the
search (``model.cluster_search``).

Method: observation ``i`` carries score vector ``u_i`` (one entry per parameter), positive
semidefinite curvature ``W_i``, and the ``K``-row design block ``Z_i`` whose row ``k`` holds
predictor ``k``'s columns. Factoring ``W_i = C_i C_i'`` gives ``K`` pseudo-rows ``C_i' Z_i`` with
unit curvature and residuals ``r_i = C_i^-1 u_i``, preserving ``sum Z_i' W_i Z_i`` and
``sum Z_i' u_i`` over any subset of observations so cluster sums run unchanged across ``K``
predictors. Scheipl (arXiv:2610.04677, appendix A.4) writes uncoupled Gaussian location-scale rows
the same way; ``C_i`` extends this to coupled parameter curvatures.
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

# Maximum ratio of uncentred to centred diagonal sum of squares allowed before ``gram`` falls back
# to accumulating centred pseudo-rows directly to avoid cancellation. At this ratio four of sixteen
# digits are lost; a column of years near 2020 reaches 1e5.
_CENTRED_AFTER = 1e4


def row_factor(
    score: NDArray[np.float64], curvature: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return lower-triangular ``(C, r)`` satisfying ``C_i C_i' = W_i`` and ``C_i r_i = u_i``.

    ``score`` has shape ``(n, K)`` and ``curvature`` holds each row's packed positive semidefinite
    ``W_i`` (``packed_pairs``). ``C`` has shape ``(n, K, K)`` indexed by
    ``(row, parameter, pseudo-row)`` via ``row_cholesky``. A zero-curvature row gets ``C_i = 0``.
    """
    from superglm.distributional.solver.packing import row_cholesky

    size, factor, _ = row_cholesky(curvature)
    residual = score / np.where(size > 0.0, size, 1.0)
    for m in range(score.shape[1]):
        residual[:, m] -= np.einsum("ij,ij->i", factor[:, m, :m], residual[:, :m])
        residual[:, m] /= factor[:, m, m]
    return size[:, :, None] * factor, residual


class StackedRows(DesignMatrix):
    """Virtual ``n * K`` pseudo-row design over a ``StackedLayout``, materialised on demand.

    Pseudo-row ``i * K + m`` places ``C_i[k, m] * (1, x_ik - middle_k)`` on predictor ``k``'s
    columns, where ``middle_k`` is predictor ``k``'s curvature-weighted column mean when it has an
    intercept and zero otherwise. Centring each predictor around its own mean prevents cancellation
    on large-origin columns because ``Mode`` centres around a single intercept only.

    ``group_matrices`` exposes the underlying ``n``-row term blocks for penalty inspection, while
    ``row_subset``, ``toarray``, ``rmatvec``, ``fill``, ``summed``, ``gram`` and ``pieces`` operate
    on the ``n * K`` pseudo-rows.
    """

    def __init__(self, layout: StackedLayout, factor: NDArray[np.float64]) -> None:
        self.layout, self.states, self.factor = layout, layout.predictors, factor
        matrices = (matrix for state in self.states for matrix in state.design.group_matrices)
        self.group_matrices = tuple(matrices)
        self.n, self.p = factor.shape[0] * factor.shape[1], layout.n_coefficients
        self.shape = self.n, self.p

    @staticmethod
    def slopes(state: PredictorState) -> slice:
        """Return the slice of ``state``'s non-intercept columns in the stacked layout."""
        stop = state.coefficient_slice.stop
        return slice(stop - state.design.p, stop)

    def own_curvature(self, k: int) -> NDArray[np.float64]:
        """Return parameter ``k``'s diagonal curvature on each of the ``n`` observations."""
        return np.einsum("im,im->i", self.factor[:, k], self.factor[:, k])

    def weight(self, k: int) -> NDArray[np.float64]:
        """Return per-pseudo-row intercept weights for parameter ``k``, as passed to ``shares``."""
        return self.factor[:, k].ravel()

    @cached_property
    def averages(self) -> list[NDArray[np.float64]]:
        """Return each predictor's column means weighted by its own diagonal curvature."""
        found = []
        for k, state in enumerate(self.states):
            own = self.own_curvature(k)
            total = float(np.sum(own))
            found.append(state.design.rmatvec(own) / (total if total > 0.0 else 1.0))
        return found

    @cached_property
    def middles(self) -> list[NDArray[np.float64]]:
        """Return each predictor's centring vector: ``averages`` with an intercept, else zeros."""
        return [
            average * (state.intercept_index is not None)
            for average, state in zip(self.averages, self.states, strict=True)
        ]

    @cached_property
    def turn(self) -> NDArray[np.float64]:
        """Return the map from centred-column coefficients to uncentred layout coefficients."""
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
        """Return the selected pseudo-rows ``idx`` as a dense ``DesignMatrix``."""
        found = np.empty((len(idx), self.p))
        self.fill(np.asarray(idx, dtype=np.intp), np.ones(len(idx)), found)
        return DesignMatrix([DenseGroupMatrix(found)], len(found), self.p)

    def fill(self, at: NDArray[np.intp], scale: NDArray, out: NDArray[np.float64]) -> None:
        """Write pseudo-rows ``at``, each scaled by ``scale``, into ``out``."""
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
        """Sum ``values``-weighted pseudo-rows ``rows`` over the segments delimited by ``start``.

        Prepends a zero column for ``Mode``'s unused leading intercept. Expects all ``K``
        consecutive pseudo-rows of each observation together, as produced by ``Clusters.order``.
        """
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
        """Return the centred Gram matrix summed over all pseudo-rows.

        ``curvature`` is the packed curvature factored by ``self.factor``. Uses compact term
        summaries and transforms them with ``turn``, falling back to block-wise pseudo-row products
        when uncentred diagonal entries exceed ``_CENTRED_AFTER`` times their centred counterparts.
        """
        from superglm.distributional.solver.assembly import grouped_curvature

        whole = grouped_curvature(self.layout, curvature.T, factors=factors)
        found = self.turn.T @ whole @ self.turn
        if np.any(np.diag(whole) > _CENTRED_AFTER * np.diag(found)):
            found = sum((rows.T @ rows for rows in self.pieces()), np.zeros_like(whole))
        return 0.5 * (found + found.T)

    def toarray(self) -> NDArray[np.float64]:
        """Return all ``n * K`` pseudo-rows as a dense array of shape ``(n * K, p)``."""
        return self.row_subset(np.arange(self.n)).toarray()

    def pieces(self) -> Iterator[NDArray[np.float64]]:
        """Yield dense pseudo-row blocks within the ``cluster_mode`` batch memory limit."""
        for piece in _pieces(0, self.n, self.p):
            yield self.row_subset(np.arange(piece.start, piece.stop)).toarray()

    def rmatvec(self, w: NDArray) -> NDArray[np.float64]:
        """Return the transpose product of all pseudo-rows with weight vector ``w``."""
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
    """Build a joint ``Mode`` across all predictors at ``beta`` and scaled smoothing ``penalty``.

    ``score`` and ``curvature`` follow ``row_factor``; ``beta`` and the scaled smoothing penalty
    ``penalty`` (``StackedLayout.penalty_matrix``) lie in layout coordinates. Column 0 of the
    returned ``Mode`` is an unused placeholder intercept with zero inverse block, so layout column
    ``j`` sits at index ``1 + j`` and each predictor's intercept sits in its centred coordinates
    (``StackedRows.middles``). Because the distributional likelihood is complete, ``phi`` is ``1``.
    Intercept entries in ``Mode.beta`` are zeroed as for a zero-mean response. ``factors`` reuses
    weight-independent term products across search refits, and ``tilt`` supplies any extra
    first-order score from the outer LAML criterion on held columns.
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
