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

from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from functools import cached_property
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from superglm.group_matrix import DenseGroupMatrix, DesignMatrix, RandomEffectGroupMatrix
from superglm.reml.cluster_levels import Levels, repeated, term_taken_out, wide_terms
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
    ``(row, parameter, pseudo-row)`` via ``row_cholesky``. A row with neither curvature nor score
    gets ``C_i = 0``.
    """
    from superglm.distributional.solver.packing import row_cholesky

    size, factor, _ = row_cholesky(curvature)
    # A zero-curvature row with a non-zero score (e.g. negative curvature projected to zero) takes
    # the root-mean-square row scale so ``LEAST_PIVOT`` pivots carry its score.
    cut = ~np.any(size > 0.0, axis=1) & np.any(score != 0.0, axis=1)
    size[cut] = np.sqrt(np.mean(size**2, axis=0))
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
    ``row_subset``, ``toarray``, ``matvec``, ``rmatvec``, ``fill``, ``summed``, ``gram`` and
    ``pieces`` operate on the ``n * K`` pseudo-rows.
    """

    def __init__(self, layout: StackedLayout, factor: NDArray[np.float64]) -> None:
        self.layout, self.states, self.factor = layout, layout.predictors, factor
        matrices = (matrix for state in self.states for matrix in state.design.group_matrices)
        self.group_matrices = tuple(matrices)
        self.n, self.p = factor.shape[0] * factor.shape[1], layout.n_coefficients
        self.shape = self.n, self.p
        #: Rows over every term, for a view from ``without``.
        self.whole: StackedRows | None = None

    @staticmethod
    def slopes(state: PredictorState) -> slice:
        """Return the slice of ``state``'s non-intercept columns in the stacked layout."""
        stop = state.coefficient_slice.stop
        return slice(stop - state.design.p, stop)

    def widest(self) -> dict[int, int]:
        """Return ``{predictor: term}`` for the widest eligible factor or random effect.

        Includes every predictor whose widest eligible term (at least ``_WIDE`` columns) shares
        the same width and row level codes. Returns an empty dict if no term qualifies.
        """
        alike: dict[tuple[int, bytes], dict[int, int]] = {}
        for k, state in enumerate(self.states):
            if wide := wide_terms(state.design, any_effect=False):
                at, code, _ = term_taken_out(state.design, wide[0])
                alike.setdefault((at.stop - at.start, code.tobytes()), {})[k] = wide[0]
        return alike[max(alike, key=lambda its: its[0])] if alike else {}

    def without(self, terms: Mapping[int, int]) -> StackedRows:
        """Return a ``StackedRows`` view omitting term ``terms[k]`` from each predictor ``k``.

        Records ``self`` in ``whole`` and keeps the remaining columns' ``middles``.
        """
        states, middles, start = [], list(self.middles), 0
        for k, state in enumerate(self.states):
            lead, design = int(state.intercept_index is not None), state.design
            if k in terms:
                own, _, design = term_taken_out(design, terms[k])
                middles[k] = np.delete(middles[k], own)
            at = slice(start, start + lead + design.p)
            place = {"coefficient_slice": at, "intercept_index": start if lead else None}
            states.append(replace(state, design=design, **place))
            start = at.stop
        layout: Any = SimpleNamespace(predictors=tuple(states), n_coefficients=start)
        found = StackedRows(layout, self.factor)
        found.whole, found.middles = self, middles
        return found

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
        # ``turn`` differs from the identity only in the rows of the intercepts.
        at = [s.intercept_index for s in self.states if s.intercept_index is not None]
        less = self.turn[at] - np.eye(self.p)[at]
        found = whole + less.T @ whole[at]
        found += found[:, at] @ less
        if np.any(np.diag(whole) > _CENTRED_AFTER * np.diag(found)):
            found = sum((rows.T @ rows for rows in self.pieces()), np.zeros_like(whole))
        # Zero out columns with no real centred information: a constant column's weighted mean is
        # off by up to ``n * eps`` (leaving spurious curvature that inflates the intercept error),
        # and a level whose rows carry zero curvature (``size <= 0``, e.g. positive amounts for an
        # all-zero hurdle level) keeps only its non-zero centring shift from ``LEAST_PIVOT``, which
        # otherwise biases the other levels' standard errors.
        size, least = np.diag(whole), (self.n * np.finfo(np.float64).eps) ** 2
        still = (size <= 0.0) | (np.diag(found) <= least * size)
        found[still], found[:, still] = 0.0, 0.0
        return 0.5 * (found + found.T)

    def toarray(self) -> NDArray[np.float64]:
        """Return all ``n * K`` pseudo-rows as a dense array of shape ``(n * K, p)``."""
        return self.row_subset(np.arange(self.n)).toarray()

    def pieces(self) -> Iterator[NDArray[np.float64]]:
        """Yield dense pseudo-row blocks within the ``cluster_mode`` batch memory limit."""
        for piece in _pieces(0, self.n, self.p):
            yield self.row_subset(np.arange(piece.start, piece.stop)).toarray()

    def matvec(self, beta: NDArray) -> NDArray[np.float64]:
        """Return the product of all pseudo-rows with centred coefficients ``beta``."""
        from superglm.distributional.layout import predictor_values

        raw = self.turn @ beta
        each = [predictor_values(its, raw[its.coefficient_slice]) for its in self.states]
        return np.einsum("ikm,ki->im", self.factor, np.array(each)).ravel()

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
    solve: Callable | None = None,
) -> Mode:
    """Build a joint ``Mode`` across all predictors at ``beta`` and scaled smoothing ``penalty``.

    ``score`` and ``curvature`` follow ``row_factor``; ``beta`` and the scaled smoothing penalty
    ``penalty`` (``StackedLayout.penalty_matrix``) lie in layout coordinates. Column 0 of the
    returned ``Mode`` is an unused placeholder intercept, so layout column ``j`` sits at index
    ``1 + j`` and each predictor's intercept sits in its centred coordinates
    (``StackedRows.middles``). Because the distributional likelihood is complete, ``phi`` is ``1``.
    Intercept entries in ``Mode.beta`` are zeroed as for a zero-mean response. ``factors`` reuses
    weight-independent term products across search refits, and ``tilt`` supplies any extra
    first-order score from the outer LAML criterion on held columns. ``solve`` is the fit's
    ``solve_terminal`` callback, mapped to centred columns via the inverse of ``design.turn``
    when no term is solved out and rounding drops a direction.
    """
    factor, residual = row_factor(score, curvature)
    design = StackedRows(layout, factor)
    data, bordered = np.zeros((2, 1 + design.p, 1 + design.p))
    data[0, 0], bordered[1:, 1:] = design.n, penalty
    data[1:, 1:] = design.gram(curvature, factors)
    slopes = np.array(beta, dtype=np.float64)
    slopes[[s.intercept_index for s in layout.predictors if s.intercept_index is not None]] = 0.0
    rows = residual.ravel(), np.ones(design.n), slopes
    found = _beside_levels(design, rows, data, bordered)
    if found is None:
        centre, back = (np.zeros(design.p), None), 2.0 * np.eye(design.p) - design.turn
        inverse = _inverse(data + bordered, solve and (lambda: back @ solve(back.T)))
        found = Mode.solved(design, centre, *rows, inverse, data, bordered, 1.0)
    own = None if tilt is None else np.append(0.0, design.turn.T @ tilt)
    return replace(found, tilt=own)


def _beside_levels(
    design: StackedRows,
    rows: tuple[NDArray, NDArray, NDArray],
    data: NDArray,
    penalty: NDArray,
) -> Mode | None:
    """Return a ``Mode`` solving out ``design.widest()``, or ``None`` to carry all columns.

    Returns ``None`` when no term is wide enough or ``repeated`` flags collinearity in the
    reduced system. ``data`` and ``penalty`` cover ``(0, layout_coefficients)`` with ``data``
    centred on each predictor's intercept. Uncentres the level blocks so each pseudo-row carries
    one entry per predictor (``lever``), recording the centring shifts in ``Levels.centring``.
    """
    chosen = design.widest()
    if not chosen:
        return None
    left, at, means, effect = design.without(chosen), [], [], True
    for k, i in chosen.items():
        state, intercept = design.states[k], left.states[k].intercept_index
        effect &= type(state.design.group_matrices[i]) is RandomEffectGroupMatrix
        own, code, _ = term_taken_out(state.design, i)
        start = 1 + design.slopes(state).start
        at.append(slice(start + own.start, start + own.stop))
        means.append(np.zeros((own.stop - own.start, 1 + left.p)))
        if intercept is not None:
            means[-1][:, 1 + intercept] = design.middles[k][own]
    columns = np.stack([np.arange(its.start, its.stop) for its in at], axis=1)
    centring, o = np.stack(means, axis=1), np.delete(np.arange(len(data)), columns)
    among, across = data[columns[:, :, None], columns[:, None]], data[columns[..., None], o]
    data, penalty, held = data[np.ix_(o, o)], penalty[np.ix_(o, o)], np.diag(penalty)[columns]
    moved = centring @ data
    beside = (across + 0.5 * moved) @ centring.transpose(0, 2, 1)
    levels = Levels(
        tuple(at),
        np.repeat(code, len(design.states)),
        among + beside + beside.transpose(0, 2, 1),
        held,
        across + moved,
        centring.reshape(-1, len(o)),
        np.stack([design.weight(k) for k in chosen], axis=1),
        effect,
    )
    found = Mode(left, (np.zeros(left.p), None), *rows, data, data, penalty, 1.0, levels)
    whole = found.told + penalty
    if repeated(whole, np.diag(data) + np.diag(penalty)):
        return None
    return replace(found, inverse=_inverse(whole))
